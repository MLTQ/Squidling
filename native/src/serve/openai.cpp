#include "serve/openai.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>

namespace ingine::serve {
namespace {

struct Bound {
  double value;
  const char* text;  // Python's str() of the bound, as printed in the error message
};

const Json* get(const Json& body, const char* key) {
  auto it = body.find(key);
  return it == body.end() || it->is_null() ? nullptr : &*it;
}

std::string range_message(const char* key, const std::optional<Bound>& lo, const std::optional<Bound>& hi) {
  return std::string("'") + key + "' must be in [" + (lo ? lo->text : "None") + ", " + (hi ? hi->text : "None") +
         "]";
}

int64_t saturate(double v) {
  if (v >= 9.2233720368547758e18) return std::numeric_limits<int64_t>::max();
  if (v <= -9.2233720368547758e18) return std::numeric_limits<int64_t>::min();
  return static_cast<int64_t>(v);
}

// server._num(body, key, int, lo, hi)
std::optional<int64_t> num_int(const Json& body, const char* key, std::optional<Bound> lo = std::nullopt,
                               std::optional<Bound> hi = std::nullopt) {
  const Json* v = get(body, key);
  if (!v) return std::nullopt;
  if (v->is_boolean() || !v->is_number() ||
      (v->is_number_float() && std::trunc(v->get<double>()) != v->get<double>())) {
    throw BadRequest(std::string("'") + key + "' must be an integer", key);
  }
  int64_t value;
  if (v->is_number_unsigned()) {
    value = int64_t(std::min<uint64_t>(v->get<uint64_t>(), uint64_t(std::numeric_limits<int64_t>::max())));
  } else if (v->is_number_integer()) {
    value = v->get<int64_t>();
  } else {
    value = saturate(v->get<double>());
  }
  if ((lo && double(value) < lo->value) || (hi && double(value) > hi->value)) {
    throw BadRequest(range_message(key, lo, hi), key);
  }
  return value;
}

// server._num(body, key, float, lo, hi)
std::optional<double> num_float(const Json& body, const char* key, std::optional<Bound> lo, std::optional<Bound> hi) {
  const Json* v = get(body, key);
  if (!v) return std::nullopt;
  if (v->is_boolean() || !v->is_number()) throw BadRequest(std::string("'") + key + "' must be a number", key);
  const double value = v->get<double>();
  if ((lo && value < lo->value) || (hi && value > hi->value)) throw BadRequest(range_message(key, lo, hi), key);
  return value;
}

int clamp_int(int64_t v) { return int(std::clamp<int64_t>(v, INT_MIN, INT_MAX)); }

// An image content part: its place in the request (for messages) and its data, a data: URI or bare base64.
struct ImagePart {
  std::string where;         // "messages[i].content[j]"
  const std::string* uri = nullptr;
  const std::string* base64 = nullptr;
};

const std::string* string_at(const Json& object, const char* key) {
  const auto it = object.find(key);
  return it != object.end() && it->is_string() ? &it->get_ref<const std::string&>() : nullptr;
}

// The image parts of the request in the order the chat template renders them: messages in order, the parts
// of a message in order. Shapes the template would reject anyway (non-array messages, ...) are skipped here.
std::vector<ImagePart> collect_images(const Json& messages) {
  std::vector<ImagePart> parts;
  if (!messages.is_array()) return parts;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const Json& message = messages[i];
    if (!message.is_object()) continue;
    const auto content = message.find("content");
    if (content == message.end() || !content->is_array()) continue;
    for (std::size_t j = 0; j < content->size(); ++j) {
      const Json& part = (*content)[j];
      if (!part.is_object()) continue;
      const std::string* type = string_at(part, "type");
      if (!type || (*type != "image_url" && *type != "input_image" && *type != "image")) continue;
      ImagePart found;
      found.where = "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "]";
      if (const auto url = part.find("image_url"); url != part.end() && url->is_object()) {
        found.uri = string_at(*url, "url");
      } else {
        found.uri = string_at(part, "image_url");
      }
      if (!found.uri) found.uri = string_at(part, "image");
      if (!found.uri) found.uri = string_at(part, "url");
      if (!found.uri) {
        if (const auto source = part.find("source"); source != part.end() && source->is_object()) {
          const std::string* kind = string_at(*source, "type");
          if (kind && *kind == "base64") found.base64 = string_at(*source, "data");
          if (kind && *kind == "url") found.uri = string_at(*source, "url");
        }
      }
      if (!found.uri && !found.base64) {
        throw BadRequest(found.where + ": an image part needs a base64 data: URI (image_url.url)", "messages");
      }
      parts.push_back(std::move(found));
    }
  }
  return parts;
}

// Decodes the request's images and replaces the template's placeholder tokens by the images' tokens.
void expand_images(const std::vector<ImagePart>& parts, const ImageOptions& options, std::vector<int32_t>& ids,
                   std::vector<model::PromptImage>& images) {
  if (int64_t(parts.size()) > options.max_images) {
    throw BadRequest("the request has " + std::to_string(parts.size()) + " images; at most " +
                         std::to_string(options.max_images) + " are accepted",
                     "messages");
  }
  // The template renders exactly one placeholder per image part, in order. More placeholders than images
  // means message text spells the placeholder token, and no pairing of the two is right.
  const auto placeholders = std::count(ids.begin(), ids.end(), model::IMAGE_PLACEHOLDER_ID);
  if (placeholders != std::ptrdiff_t(parts.size())) {
    throw BadRequest("message text must not contain the image placeholder token <|unused_200054|> in a request "
                     "with images",
                     "messages");
  }
  std::vector<image::Image> decoded;
  decoded.reserve(parts.size());
  int64_t total = 0;
  for (const ImagePart& part : parts) {
    try {
      if (part.uri) {
        decoded.push_back(image::decode_data_uri(*part.uri, options.limits));
      } else {
        const std::string bytes = image::decode_base64(*part.base64);
        decoded.push_back(image::decode(
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()),
            options.limits));
      }
    } catch (const image::Error& e) {
      throw BadRequest(part.where + ": " + e.what(), "messages");
    }
    total += decoded.back().tokens();
  }
  if (total > options.max_total_tokens) {
    throw BadRequest("the images of the request take " + std::to_string(total) + " tokens; at most " +
                         std::to_string(options.max_total_tokens) + " are accepted",
                     "messages");
  }
  std::vector<int32_t> expanded;
  expanded.reserve(ids.size() + std::size_t(total));
  std::size_t next = 0;
  for (const int32_t id : ids) {
    if (id != model::IMAGE_PLACEHOLDER_ID) {
      expanded.push_back(id);
      continue;
    }
    image::Image& img = decoded[next++];
    model::PromptImage entry;
    entry.pos = int(expanded.size());
    entry.height = img.height;
    entry.width = img.width;
    const int tokens = img.tokens();
    for (int k = 0; k < tokens; ++k) expanded.push_back(image::token_id(img.hash, k));
    entry.rgb = std::make_shared<const std::vector<std::uint8_t>>(std::move(img.rgb));
    images.push_back(std::move(entry));
  }
  ids = std::move(expanded);
}

std::uint16_t f32_to_bf16_bits_srv(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

// Parses a raw latent_patch JSON object into a PromptPatch (without pos yet).
model::PromptPatch parse_raw_latent_patch(const Json& item, const std::string& where) {
  if (!item.is_object()) throw BadRequest(where + ": latent_patch must be an object", "messages");
  model::PromptPatch pp;
  pp.layer = item.value("layer", 5);
  const std::string pt = item.value("point", std::string("post"));
  pp.point = (pt == "pre") ? model::PatchPoint::PreLayer : model::PatchPoint::PostLayer;
  const std::string dtype = item.value("dtype", std::string("bf16"));
  const std::string* b64 = string_at(item, "data_b64");
  if (!b64) b64 = string_at(item, "data");
  if (!b64 || b64->empty()) throw BadRequest(where + ": latent_patch requires base64 'data_b64'", "messages");
  std::string raw;
  try {
    raw = image::decode_base64(*b64);
  } catch (const image::Error& e) {
    throw BadRequest(where + ": invalid base64 in latent_patch: " + e.what(), "messages");
  }
  constexpr std::size_t H = 2304;
  auto vec = std::make_shared<std::vector<std::uint16_t>>();
  if (dtype == "bf16") {
    if (raw.size() % (H * 2) != 0 || raw.empty()) {
      throw BadRequest(where + ": bf16 latent_patch byte size must be a positive multiple of 4608", "messages");
    }
    const std::size_t n_u16 = raw.size() / 2;
    vec->resize(n_u16);
    std::memcpy(vec->data(), raw.data(), raw.size());
    pp.count = int(n_u16 / H);
  } else if (dtype == "f32" || dtype == "float32") {
    if (raw.size() % (H * 4) != 0 || raw.empty()) {
      throw BadRequest(where + ": f32 latent_patch byte size must be a positive multiple of 9216", "messages");
    }
    const std::size_t n_f32 = raw.size() / 4;
    vec->resize(n_f32);
    for (std::size_t i = 0; i < n_f32; ++i) {
      float f;
      std::memcpy(&f, raw.data() + i * 4, 4);
      (*vec)[i] = f32_to_bf16_bits_srv(f);
    }
    pp.count = int(n_f32 / H);
  } else {
    throw BadRequest(where + ": unsupported latent_patch dtype '" + dtype + "' (expected bf16 or f32)", "messages");
  }
  if (auto it = item.find("slots"); it != item.end() && it->is_number_integer() && it->get<int>() != pp.count) {
    throw BadRequest(where + ": latent_patch 'slots' does not match data length", "messages");
  }
  pp.bf16 = std::move(vec);
  return pp;
}

// Encodes an `input_audio` / `audio` content part via the generator's native L5 Modality Bus.
model::PromptPatch parse_audio_part(const Json& part, const std::string& where, int default_chunks,
                                    bool default_placebo, model::Generator* generator) {
  if (!generator || !generator->supports_bus() || !generator->get_bus_adapter().loaded) {
    throw BadRequest(
        where + ": text and images only — load or fit an L5 audio adapter via POST /v1/bus/adapter to enable audio",
        "messages");
  }
  const int chunks = part.value("chunks", default_chunks);
  const bool placebo = part.value("placebo", default_placebo);
  std::string format = "wav";
  std::string bytes;
  const Json* ia = get(part, "input_audio");
  if (ia && ia->is_object()) {
    if (const std::string* fmt_s = string_at(*ia, "format")) format = *fmt_s;
    if (const std::string* b64 = string_at(*ia, "data")) {
      try {
        bytes = image::decode_base64(*b64);
      } catch (const image::Error& e) {
        throw BadRequest(where + ": invalid base64 in input_audio.data: " + e.what(), "messages");
      }
    } else if (const std::string* path = string_at(*ia, "path")) {
      std::ifstream f(*path, std::ios::binary);
      if (!f) throw BadRequest(where + ": cannot open audio path: " + *path, "messages");
      bytes.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    }
  } else if (const std::string* preset = string_at(part, "test_preset")) {
    const auto wav = generator->make_bus_test_wav(*preset);
    bytes.assign(reinterpret_cast<const char*>(wav.data()), wav.size());
  } else if (const std::string* path = string_at(part, "path")) {
    std::ifstream f(*path, std::ios::binary);
    if (!f) throw BadRequest(where + ": cannot open audio path: " + *path, "messages");
    bytes.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  } else if (const std::string* b64 = string_at(part, "data")) {
    try {
      bytes = image::decode_base64(*b64);
    } catch (const image::Error& e) {
      throw BadRequest(where + ": invalid base64 in audio data: " + e.what(), "messages");
    }
  }
  if (bytes.empty()) {
    throw BadRequest(where + ": audio part requires input_audio.data (base64), input_audio.path, or test_preset",
                     "messages");
  }
  const auto enc = generator->encode_bus_audio_bytes(
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()), format, chunks,
      placebo);
  if (!enc.ok) throw BadRequest(where + ": " + enc.error, "messages");
  return enc.patch;
}

// Rewrites messages containing `input_audio`/`audio`/`latent_patch` content parts into `<|unused_200055|>`
// text placeholders so the upstream chat_template.jinja never rejects them, collecting the ordered patches.
bool extract_bus_patches(const Json& messages_in, const Json& body, model::Generator* generator, Json& messages_out,
                         std::vector<model::PromptPatch>& patches) {
  const int def_chunks = std::clamp(body.value("audio_chunks", 1), 1, 8);
  const bool def_placebo = body.value("audio_placebo", false);

  bool modified = false;
  if (messages_in.is_array()) {
    for (std::size_t i = 0; i < messages_in.size(); ++i) {
      const Json& msg = messages_in[i];
      if (!msg.is_object()) continue;
      const auto cit = msg.find("content");
      if (cit == msg.end() || !cit->is_array()) continue;
      bool has_bus = false;
      for (const Json& part : *cit) {
        if (!part.is_object()) continue;
        const std::string* type = string_at(part, "type");
        if (type && (*type == "input_audio" || *type == "audio" || *type == "audio_url" || *type == "latent_patch" ||
                     *type == "input_latent")) {
          has_bus = true;
          break;
        }
      }
      if (!has_bus) continue;
      if (!modified) {
        messages_out = messages_in;
        modified = true;
      }
      // Collapse inline text + bus placeholders in this message into a single string when no images are mixed,
      // or rewrite each bus part to a text part carrying `<|unused_200055|>`.
      bool has_img = false;
      for (const Json& part : *cit) {
        if (part.is_object()) {
          const std::string* type = string_at(part, "type");
          if (type && (*type == "image" || *type == "input_image" || *type == "image_url")) has_img = true;
        }
      }
      if (!has_img) {
        std::string merged;
        for (std::size_t j = 0; j < cit->size(); ++j) {
          const Json& part = (*cit)[j];
          const std::string where = "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "]";
          if (part.is_string()) {
            merged += part.get_ref<const std::string&>();
          } else if (part.is_object()) {
            const std::string* type = string_at(part, "type");
            if (!type || *type == "text" || *type == "input_text") {
              if (const std::string* txt = string_at(part, "text")) merged += *txt;
            } else if (*type == "input_audio" || *type == "audio" || *type == "audio_url") {
              patches.push_back(parse_audio_part(part, where, def_chunks, def_placebo, generator));
              merged += "<|unused_200055|>";
            } else if (*type == "latent_patch" || *type == "input_latent") {
              patches.push_back(parse_raw_latent_patch(part, where));
              merged += "<|unused_200055|>";
            }
          }
        }
        messages_out[i]["content"] = std::move(merged);
      } else {
        Json new_parts = Json::array();
        for (std::size_t j = 0; j < cit->size(); ++j) {
          const Json& part = (*cit)[j];
          const std::string where = "messages[" + std::to_string(i) + "].content[" + std::to_string(j) + "]";
          if (part.is_object()) {
            const std::string* type = string_at(part, "type");
            if (type && (*type == "input_audio" || *type == "audio" || *type == "audio_url")) {
              patches.push_back(parse_audio_part(part, where, def_chunks, def_placebo, generator));
              new_parts.push_back(Json{{"type", "text"}, {"text", "<|unused_200055|>"}});
              continue;
            }
            if (type && (*type == "latent_patch" || *type == "input_latent")) {
              patches.push_back(parse_raw_latent_patch(part, where));
              new_parts.push_back(Json{{"type", "text"}, {"text", "<|unused_200055|>"}});
              continue;
            }
          }
          new_parts.push_back(part);
        }
        messages_out[i]["content"] = std::move(new_parts);
      }
    }
  }

  // Also accept top-level `latent_patches: [...]` paired with `<|unused_200055|>` tokens in message text.
  if (const Json* lp = get(body, "latent_patches")) {
    if (!lp->is_array()) throw BadRequest("'latent_patches' must be an array", "latent_patches");
    for (std::size_t i = 0; i < lp->size(); ++i) {
      patches.push_back(parse_raw_latent_patch((*lp)[i], "latent_patches[" + std::to_string(i) + "]"));
    }
  }
  return modified;
}

void expand_latent_patches(std::vector<int32_t>& ids, std::vector<model::PromptImage>& images,
                           std::vector<model::PromptPatch>& patches) {
  if (patches.empty()) return;
  const auto placeholders = std::count(ids.begin(), ids.end(), model::LATENT_PLACEHOLDER_ID);
  if (placeholders != std::ptrdiff_t(patches.size())) {
    throw BadRequest("found " + std::to_string(placeholders) + " <|unused_200055|> placeholders for " +
                         std::to_string(patches.size()) + " audio/latent patches",
                     "messages");
  }
  std::vector<int32_t> expanded;
  std::size_t extra = 0;
  for (const auto& p : patches) extra += std::size_t(p.count);
  expanded.reserve(ids.size() + extra);
  std::size_t next_patch = 0;
  std::size_t img_idx = 0;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    // Keep any already-expanded image positions aligned if an image follows a latent patch.
    while (img_idx < images.size() && std::size_t(images[img_idx].pos) == i) {
      images[img_idx].pos = int(expanded.size());
      ++img_idx;
    }
    if (ids[i] != model::LATENT_PLACEHOLDER_ID) {
      expanded.push_back(ids[i]);
      continue;
    }
    model::PromptPatch& pp = patches[next_patch++];
    pp.pos = int(expanded.size());
    const std::uint64_t h = model::hash_prompt_patch(pp);
    for (int k = 0; k < pp.count; ++k) expanded.push_back(model::latent_patch_token_id(h, k));
  }
  ids = std::move(expanded);
}

}  // namespace

bool truthy(const Json& value) {
  switch (value.type()) {
    case Json::value_t::null: return false;
    case Json::value_t::boolean: return value.get<bool>();
    case Json::value_t::number_integer: return value.get<int64_t>() != 0;
    case Json::value_t::number_unsigned: return value.get<uint64_t>() != 0;
    case Json::value_t::number_float: return value.get<double>() != 0.0;
    case Json::value_t::string: return !value.get_ref<const std::string&>().empty();
    case Json::value_t::array:
    case Json::value_t::object: return !value.empty();
    default: return true;
  }
}

ChatRequest parse_request(const Json& body, const text::ChatFormat& fmt, int max_model_len,
                          const model::Sampling& defaults, const ImageOptions& image_options,
                          model::Generator* generator) {
  if (num_int(body, "n", Bound{1, "1"}, Bound{1, "1"}).value_or(1) != 1) {
    throw BadRequest("only n=1 is supported", "n");
  }
  Json kwargs = Json::object();
  if (auto it = body.find("chat_template_kwargs"); it != body.end() && truthy(*it)) {
    if (!it->is_object()) {
      throw BadRequest("'chat_template_kwargs' must be an object", "chat_template_kwargs");
    }
    kwargs = *it;
  }
  // body.get("reasoning_effort", kwargs.pop("reasoning_effort", None))
  Json effort = kwargs.contains("reasoning_effort") ? kwargs["reasoning_effort"] : Json();
  kwargs.erase("reasoning_effort");
  if (auto it = body.find("reasoning_effort"); it != body.end()) effort = *it;
  // kwargs.pop("enable_thinking", body.get("enable_thinking", True))
  Json enable_thinking = true;
  if (auto it = body.find("enable_thinking"); it != body.end()) enable_thinking = *it;
  if (kwargs.contains("enable_thinking")) {
    enable_thinking = kwargs["enable_thinking"];
    kwargs.erase("enable_thinking");
  }
  if (!enable_thinking.is_boolean()) throw BadRequest("'enable_thinking' must be a boolean", "enable_thinking");

  text::ChatOptions options;
  options.reasoning_effort = std::move(effort);
  options.enable_thinking = enable_thinking.get<bool>();
  options.template_kwargs = std::move(kwargs);
  const auto messages = body.find("messages");
  const auto tools = body.find("tools");
  static const Json kAbsent;  // null: no messages/tools key (passed by reference, not a deep copy of the body)
  const Json& raw_messages = messages == body.end() ? kAbsent : *messages;
  Json rewritten_messages;
  std::vector<model::PromptPatch> bus_patches;
  const bool bus_rewritten = extract_bus_patches(raw_messages, body, generator, rewritten_messages, bus_patches);
  const Json& effective_messages = bus_rewritten ? rewritten_messages : raw_messages;

  const std::vector<ImagePart> image_parts = collect_images(effective_messages);
  if (!image_parts.empty() && !image_options.enabled) {
    throw BadRequest("this server does not take images (it runs without the vision tower)", "messages");
  }
  text::RenderedPrompt prompt = fmt.render(effective_messages, tools == body.end() ? kAbsent : *tools, options);
  ChatRequest req;
  if (!image_parts.empty()) expand_images(image_parts, image_options, prompt.ids, req.images);
  if (!bus_patches.empty()) {
    expand_latent_patches(prompt.ids, req.images, bus_patches);
    req.patches = std::move(bus_patches);
  }

  const int64_t room = int64_t(max_model_len) - int64_t(prompt.ids.size());
  if (room <= 0) {
    throw BadRequest("prompt has " + std::to_string(prompt.ids.size()) + " tokens; the model context is " +
                         std::to_string(max_model_len),
                     "messages");
  }
  std::optional<int64_t> max_tokens = num_int(body, "max_completion_tokens", Bound{1, "1"});
  if (!max_tokens) max_tokens = num_int(body, "max_tokens", Bound{1, "1"});

  req.sampling.temperature =
      float(num_float(body, "temperature", Bound{0.0, "0.0"}, Bound{2.0, "2.0"}).value_or(defaults.temperature));
  req.sampling.top_p = float(num_float(body, "top_p", Bound{0.0, "0.0"}, Bound{1.0, "1.0"}).value_or(defaults.top_p));
  req.sampling.top_k =
      clamp_int(std::max<int64_t>(0, num_int(body, "top_k", Bound{-1, "-1"}).value_or(defaults.top_k)));
  if (auto seed = num_int(body, "seed")) req.sampling.seed = static_cast<uint64_t>(*seed);
  if (req.sampling.top_p <= 0.0f) throw BadRequest("'top_p' must be in (0, 1]", "top_p");

  req.sampling.repetition_penalty =
      float(num_float(body, "repetition_penalty", Bound{0.0, "0.0"}, Bound{2.0, "2.0"}).value_or(defaults.repetition_penalty));
  if (req.sampling.repetition_penalty <= 0.0f) {
    throw BadRequest("'repetition_penalty' must be in (0, 2]", "repetition_penalty");
  }
  req.sampling.frequency_penalty =
      float(num_float(body, "frequency_penalty", Bound{-2.0, "-2.0"}, Bound{2.0, "2.0"}).value_or(defaults.frequency_penalty));
  req.sampling.presence_penalty =
      float(num_float(body, "presence_penalty", Bound{-2.0, "-2.0"}, Bound{2.0, "2.0"}).value_or(defaults.presence_penalty));
  req.sampling.penalty_window =
      clamp_int(num_int(body, "penalty_window", Bound{1, "1"}, Bound{1024, "1024"}).value_or(defaults.penalty_window));
  req.sampling.dry_multiplier =
      float(num_float(body, "dry_multiplier", Bound{0.0, "0.0"}, Bound{10.0, "10.0"}).value_or(defaults.dry_multiplier));
  req.sampling.dry_base =
      float(num_float(body, "dry_base", Bound{1.0, "1.0"}, Bound{4.0, "4.0"}).value_or(defaults.dry_base));
  req.sampling.dry_allowed_length =
      clamp_int(num_int(body, "dry_allowed_length", Bound{1, "1"}, Bound{64, "64"}).value_or(defaults.dry_allowed_length));
  req.sampling.dry_penalty_last_n =
      clamp_int(num_int(body, "dry_penalty_last_n", Bound{0, "0"}, Bound{4096, "4096"}).value_or(defaults.dry_penalty_last_n));
  req.sampling.repeat_guard = defaults.repeat_guard;
  if (auto it = body.find("repeat_guard"); it != body.end() && !it->is_null()) {
    if (!it->is_boolean()) throw BadRequest("'repeat_guard' must be a boolean", "repeat_guard");
    req.sampling.repeat_guard = it->get<bool>();
  }

  if (const Json* stop = get(body, "stop")) {
    if (stop->is_string()) {
      req.stop.push_back(stop->get<std::string>());
    } else if (stop->is_array() &&
               std::all_of(stop->begin(), stop->end(), [](const Json& s) { return s.is_string(); })) {
      for (const Json& s : *stop) req.stop.push_back(s.get<std::string>());
    } else {
      throw BadRequest("'stop' must be a string or a list of strings", "stop");
    }
  }
  if (auto it = body.find("stream"); it != body.end()) {
    if (!it->is_boolean()) throw BadRequest("'stream' must be a boolean", "stream");
    req.stream = it->get<bool>();
  }
  if (auto it = body.find("stream_options"); it != body.end() && truthy(*it)) {
    if (!it->is_object()) throw BadRequest("'stream_options' must be an object", "stream_options");
    if (auto u = it->find("include_usage"); u != it->end()) req.include_usage = truthy(*u);
  }
  if (auto it = body.find("load"); it != body.end() && !it->is_null()) {
    if (!it->is_boolean()) throw BadRequest("'load' must be a boolean", "load");
    req.load = it->get<bool>();
  }
  if (auto it = body.find("unload"); it != body.end() && !it->is_null()) {
    if (!it->is_boolean()) throw BadRequest("'unload' must be a boolean", "unload");
    req.unload = it->get<bool>();
  }
  req.max_new_tokens = int(std::min(max_tokens.value_or(room), room));
  req.prompt_ids = std::move(prompt.ids);
  req.prefill_ids = std::move(prompt.prefill_ids);
  return req;
}

Json error_body(int status, std::string_view message, const std::optional<std::string>& param) {
  const char* kind = status == 400 ? "invalid_request_error"
                     : status == 404 ? "not_found_error"
                     : status == 503 ? "server_busy"
                                     : "server_error";
  return Json{{"error",
               {{"message", message}, {"type", kind}, {"param", param ? Json(*param) : Json()}, {"code", status}}}};
}

Json delta_json(const text::Delta& d) {
  if (!d.reasoning_content.empty()) return Json{{"reasoning_content", d.reasoning_content}};
  if (!d.content.empty()) return Json{{"content", d.content}};
  const text::ToolCallDelta& tc = *d.tool_call;
  if (tc.id) {
    return Json{{"tool_calls",
                 Json::array({Json{{"index", tc.index},
                                   {"id", *tc.id},
                                   {"type", "function"},
                                   {"function", {{"name", tc.name ? Json(*tc.name) : Json()},
                                                 {"arguments", tc.arguments}}}}})}};
  }
  return Json{{"tool_calls", Json::array({Json{{"index", tc.index}, {"function", {{"arguments", tc.arguments}}}}})}};
}

std::string dump(const Json& value) { return value.dump(-1, ' ', false, Json::error_handler_t::replace); }

}  // namespace ingine::serve
