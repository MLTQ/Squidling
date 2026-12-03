#include "serve/chat_server.h"

#include "engine/log.h"
#include "serve/http_transport.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ingine::serve {
namespace {

using engine::Clock;

constexpr auto kPollInterval = std::chrono::milliseconds(50);  // between client-disconnect checks

// self.path.split("?", 1)[0].rstrip("/")
std::string route_path(const httplib::Request& req) {
  std::string path = req.target.substr(0, req.target.find('?'));
  while (!path.empty() && path.back() == '/') path.pop_back();
  return path;
}

void send_json(httplib::Response& res, int status, const Json& body) {
  res.status = status;
  res.set_content(dump(body), "application/json");
}

void send_error(httplib::Response& res, int status, std::string_view message,
                const std::optional<std::string>& param = std::nullopt) {
  send_json(res, status, error_body(status, message, param));
}

std::string sse(std::string_view payload) {
  std::string out;
  out.reserve(payload.size() + 8);
  out.append("data: ").append(payload).append("\n\n");
  return out;
}

double seconds(Clock::duration d) { return std::chrono::duration<double>(d).count(); }

// One request's state on its request thread.
struct Exchange {
  Exchange(std::shared_ptr<engine::Job> job_, text::StreamParser parser_, ChatRequest req_)
      : job(std::move(job_)), parser(std::move(parser_)), req(std::move(req_)), created(std::time(nullptr)) {}

  std::shared_ptr<engine::Job> job;
  text::StreamParser parser;
  ChatRequest req;
  int64_t created;
  std::optional<std::string> failure;
  std::optional<Clock::time_point> t_first;
};

// Drains the job's output into the parser until it reports a finish reason; `gone()` is polled every
// kPollInterval and ends the exchange with ClientDisconnected. `emit` receives every batch's deltas.
void pump(Exchange& x, const std::function<bool()>& gone, const std::function<void(std::vector<text::Delta>&)>& emit) {
  Clock::time_point last_check = Clock::now();
  for (;;) {
    engine::JobBatch batch = x.job->take(kPollInterval);
    const Clock::time_point now = Clock::now();
    if (now - last_check >= kPollInterval) {
      last_check = now;
      if (gone()) throw ClientDisconnected();
    }
    if (batch.empty()) continue;
    std::vector<text::Delta> deltas;
    for (int32_t tok : batch.tokens) {
      if (x.parser.finished()) continue;
      if (!x.t_first) x.t_first = Clock::now();
      std::vector<text::Delta> d = x.parser.feed(tok);
      deltas.insert(deltas.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
      if (x.parser.finished()) x.job->cancel();  // stop string / stop token: nothing more to generate
    }
    if (batch.failure) x.failure = std::move(batch.failure);
    if (x.parser.finished() || batch.end) {
      std::vector<text::Delta> d = x.parser.finish();
      deltas.insert(deltas.end(), std::make_move_iterator(d.begin()), std::make_move_iterator(d.end()));
    }
    if (!deltas.empty()) emit(deltas);
    if (x.parser.finish_reason()) break;
  }
}

Json usage(const Exchange& x) {
  const int prompt = int(x.job->prompt_ids.size());
  const int completion = x.parser.num_tokens();
  return Json{{"prompt_tokens", prompt}, {"completion_tokens", completion}, {"total_tokens", prompt + completion}};
}

void log_done(const Exchange& x) {
  const Clock::time_point now = Clock::now();
  const engine::Job& job = *x.job;
  const double queued = seconds(job.t_start().value_or(now) - job.t_submit);
  const int n = x.parser.num_tokens();
  const std::string rate =
      x.t_first && n > 1 ? fmt::format("{:.1f} tok/s", (n - 1) / std::max(seconds(now - *x.t_first), 1e-9)) : "-";
  const std::string ttft = x.t_first ? fmt::format("{:.3f}s", seconds(*x.t_first - job.t_submit)) : "-";
  const auto& finish = x.parser.finish_reason();
  engine::server_log().info("{}: prompt={} completion={} finish={} queued={:.3f}s ttft={} decode={}{}", job.id,
                            job.prompt_ids.size(), n, finish ? *finish : std::string("None"), queued, ttft, rate,
                            x.failure ? " error=" + *x.failure : std::string());
}

void log_disconnected(const Exchange& x) {
  engine::server_log().info("{}: client disconnected after {} tokens; cancelled", x.job->id, x.parser.num_tokens());
}

Json chunk(const Exchange& x, const std::string& model_id, Json delta, const std::optional<std::string>& finish) {
  Json c{{"id", x.job->id},
         {"object", "chat.completion.chunk"},
         {"created", x.created},
         {"model", model_id},
         {"system_fingerprint", nullptr},
         {"choices", Json::array({Json{{"index", 0},
                                       {"delta", std::move(delta)},
                                       {"logprobs", nullptr},
                                       {"finish_reason", finish ? Json(*finish) : Json()}}})}};
  if (x.req.include_usage) c["usage"] = nullptr;
  return c;
}

struct StreamState {
  explicit StreamState(std::shared_ptr<Exchange> x_) : x(std::move(x_)) {}
  std::shared_ptr<Exchange> x;
  std::atomic<bool> cancelled{false};
  std::atomic<bool> started{false};
};

std::string encode_base64(const void* data, std::size_t len) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const std::uint32_t v = (std::uint32_t(p[i]) << 16) |
                            (i + 1 < len ? std::uint32_t(p[i + 1]) << 8 : 0u) |
                            (i + 2 < len ? std::uint32_t(p[i + 2]) : 0u);
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back(i + 1 < len ? kTab[(v >> 6) & 63] : '=');
    out.push_back(i + 2 < len ? kTab[v & 63] : '=');
  }
  return out;
}

std::uint16_t f32_to_bf16_srv(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

float bf16_to_f32_srv(std::uint16_t b) {
  std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

Json adapter_info_json(const model::BusAdapterInfo& info, const std::string& default_enc) {
  return Json{{"ok", info.error.empty()},
              {"loaded", info.loaded},
              {"encoder_loaded", info.encoder_loaded},
              {"adapter_path", info.adapter_path},
              {"encoder_path", info.encoder_path},
              {"default_encoder_path", default_enc},
              {"encoder_kind", info.encoder_kind},
              {"label", info.label},
              {"layer", info.layer},
              {"point", info.point == model::PatchPoint::PreLayer ? "pre" : "post"},
              {"slots", info.slots},
              {"d_in", info.d_in},
              {"d_out", info.d_out},
              {"ridge_alpha", info.ridge_alpha},
              {"n_train", info.n_train},
              {"val_cos", info.val_cos},
              {"val_r2", info.val_r2},
              {"load_ms", info.load_ms},
              {"error", info.error}};
}

// Adaptive temporal pooling of [rows, 2304] BF16 states into [K, 2304] BF16 slots.
std::vector<std::uint16_t> pool_bf16_rows(const std::vector<std::uint16_t>& src, int rows, int K) {
  constexpr int H = 2304;
  std::vector<std::uint16_t> out(std::size_t(K) * H, 0);
  if (rows <= 0 || K <= 0) return out;
  for (int k = 0; k < K; ++k) {
    const int r0 = (k * rows) / K;
    const int r1 = std::max(r0 + 1, ((k + 1) * rows) / K);
    const float inv = 1.0f / float(r1 - r0);
    for (int h = 0; h < H; ++h) {
      float acc = 0.0f;
      for (int r = r0; r < r1; ++r) acc += bf16_to_f32_srv(src[std::size_t(r) * H + h]);
      out[std::size_t(k) * H + h] = f32_to_bf16_srv(acc * inv);
    }
  }
  return out;
}

}  // namespace

ChatServer::ChatServer(model::Generator& generator, const text::ChatFormat& fmt, ServerOptions options)
    : fmt_(fmt),
      model_id_(options.model_id.empty() ? generator.model_id() : options.model_id),
      max_model_len_(options.max_model_len ? options.max_model_len : generator.max_model_len()),
      sampling_defaults_(options.sampling),
      image_options_([&] {
        ImageOptions images = options.images;
        images.enabled = images.enabled && generator.supports_images();
        return images;
      }()),
      auto_load_(options.auto_load),
      created_(std::time(nullptr)),
      scheduler_(generator, fmt.stop_ids(), options.max_queue) {
  // A pool thread per connection, as ThreadingHTTPServer: the running request, the waiting ones, the ones
  // rejected with 503 and /health probes must all be served concurrently.
  server_.new_task_queue = [] { return new httplib::ThreadPool(8, 1024); };
  server_.set_socket_options(configure_http_server_socket);
  register_routes();
}

ChatServer::~ChatServer() { stop(); }

void ChatServer::register_routes() {
  server_.set_logger([](const httplib::Request& req, const httplib::Response& res) {
    engine::server_log().debug("{} \"{} {} {}\" {} -", req.remote_addr, req.method, req.target, req.version,
                               res.status);
  });
  server_.Get(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_get(req, res); });
  server_.Post(R"(.*)", [this](const httplib::Request& req, httplib::Response& res) { handle_post(req, res); });
}

Json ChatServer::model_card() const {
  const bool loaded = scheduler_.stats().state == engine::ModelState::Loaded;
  const bool bus_loaded = scheduler_.generator().get_bus_adapter().loaded;
  Json mods = Json::array({"text"});
  if (image_options_.enabled) mods.push_back("image");
  if (bus_loaded) mods.push_back("audio");
  return Json{{"id", model_id_},
              {"object", "model"},
              {"created", created_},
              {"owned_by", "ingine"},
              {"max_model_len", max_model_len_},
              {"loaded", loaded},
              {"bus", scheduler_.generator().supports_bus()},
              {"input_modalities", std::move(mods)}};
}

void ChatServer::handle_get(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  if (path == "/health") {
    const engine::SchedulerStats st = scheduler_.stats();
    const auto binfo = scheduler_.generator().get_bus_adapter();
    send_json(res, 200,
              Json{{"status", "ok"},
                   {"model", model_id_},
                   {"loaded", st.state == engine::ModelState::Loaded},
                   {"state", engine::to_string(st.state)},
                   {"waiting", st.waiting},
                   {"running", st.running},
                   {"max_queue", st.max_queue},
                   {"bus_supported", scheduler_.generator().supports_bus()},
                   {"bus_adapter_loaded", binfo.loaded}});
  } else if (path == "/v1/bus/adapter") {
    const auto info = scheduler_.generator().get_bus_adapter();
    send_json(res, 200, adapter_info_json(info, scheduler_.generator().default_bus_encoder_path()));
  } else if (path == "/v1/bus/test-clip") {
    std::string preset = "bursts_3";
    if (req.has_param("preset")) preset = req.get_param_value("preset");
    const auto wav = scheduler_.generator().make_bus_test_wav(preset);
    if (wav.empty()) {
      send_error(res, 400, "test clip synthesis not supported by this generator");
      return;
    }
    send_json(res, 200,
              Json{{"ok", true},
                   {"preset", preset},
                   {"format", "wav"},
                   {"bytes", wav.size()},
                   {"data_b64", encode_base64(wav.data(), wav.size())}});
  } else if (path == "/v1/models") {
    send_json(res, 200, Json{{"object", "list"}, {"data", Json::array({model_card()})}});
  } else if (path == "/v1/models/" + model_id_) {
    send_json(res, 200, model_card());
  } else if (path == "/v1/steering") {
    const model::SteeringConfig sc = scheduler_.generator().get_steering();
    Json arr = Json::array();
    for (const auto& l : sc.layers) {
      arr.push_back(Json{{"path", l.path},
                         {"strength", l.strength},
                         {"mode", l.mode},
                         {"top_k", l.top_k},
                         {"visit_min", l.visit_min},
                         {"visit_max", l.visit_max}});
    }
    send_json(res, 200, Json{{"ok", true}, {"layers", std::move(arr)}});
  } else if (path == "/v1/lexotomy") {
    const model::LexotomyConfig lc = scheduler_.generator().get_lexotomy();
    const model::LexotomyStats st = scheduler_.generator().get_lexotomy_stats();
    Json ops = Json::array();
    for (const auto& op : lc.ops) {
      ops.push_back(Json{{"kind", op.kind},
                         {"label", op.label},
                         {"ids", op.ids},
                         {"src", op.src},
                         {"dst", op.dst},
                         {"alpha", op.alpha},
                         {"beta", op.beta}});
    }
    send_json(res, 200,
              Json{{"ok", true},
                   {"cot_alpha", lc.cot_alpha},
                   {"cot_think_blend", lc.cot_think_blend},
                   {"ops", std::move(ops)},
                   {"wu_rows_modified", st.wu_rows_modified},
                   {"we_rows_modified", st.we_rows_modified},
                   {"apply_ms", st.apply_ms},
                   {"pending", st.pending}});
  } else {
    send_error(res, 404, "no route for GET " + path);
  }
}

void ChatServer::handle_post(const httplib::Request& req, httplib::Response& res) {
  const std::string path = route_path(req);
  if (path == "/v1/load") {
    const engine::ControlResult r = scheduler_.load();
    if (!r.ok) {
      send_error(res, 503, "model load failed: " + r.error);
      return;
    }
    send_json(res, 200,
              Json{{"ok", true},
                   {"model", model_id_},
                   {"loaded", r.loaded},
                   {"already_loaded", r.already},
                   {"load_ms", r.duration_ms}});
    return;
  }
  if (path == "/v1/unload") {
    bool force = false;
    if (!req.body.empty()) {
      try {
        const Json body = Json::parse(req.body);
        if (!body.is_object()) {
          send_error(res, 400, "request body must be a JSON object");
          return;
        }
        if (auto it = body.find("force"); it != body.end() && !it->is_null()) {
          if (!it->is_boolean()) {
            send_error(res, 400, "'force' must be a boolean", "force");
            return;
          }
          force = it->get<bool>();
        }
      } catch (const Json::parse_error& e) {
        send_error(res, 400, std::string("invalid JSON body: ") + e.what());
        return;
      }
    }
    const engine::ControlResult r = scheduler_.unload(force);
    if (!r.ok) {
      send_error(res, 500, "model unload failed: " + r.error);
      return;
    }
    send_json(res, 200,
              Json{{"ok", true},
                   {"model", model_id_},
                   {"loaded", r.loaded},
                   {"already_unloaded", r.already},
                   {"unload_ms", r.duration_ms}});
    return;
  }
  if (path == "/v1/lexotomy") {
    try {
      const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
      model::LexotomyConfig cfg;
      if (!body.value("reset", false) && !body.value("clear", false)) {
        cfg.cot_alpha = body.value("cot_alpha", 1.0f);
        cfg.cot_think_blend = body.value("cot_think_blend", 0.0f);
        const auto& tok = fmt_.tokenizer();

        // Helper: resolve a string into a single token ID (tries added special token first, then BPE single-token).
        auto resolve_single = [&](const std::string& s) -> std::int32_t {
          if (s.empty()) return -1;
          if (auto sid = tok.token_id(s)) return *sid;
          const auto enc = tok.encode(s, false);
          return enc.size() == 1 ? enc[0] : -1;
        };

        auto expand_word = [&](const std::string& word, bool expand_variants, std::vector<std::int32_t>& out) {
          std::vector<std::string> cands;
          cands.push_back(word);
          if (expand_variants && !word.empty() && word[0] != '<') {
            std::string trimmed = word;
            while (!trimmed.empty() && trimmed.front() == ' ') trimmed.erase(trimmed.begin());
            if (!trimmed.empty()) {
              std::string low = trimmed;
              for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
              std::string cap = low;
              cap[0] = char(std::toupper(static_cast<unsigned char>(cap[0])));
              std::string up = low;
              for (char& c : up) c = char(std::toupper(static_cast<unsigned char>(c)));
              for (const auto& base : {low, cap, up}) {
                cands.push_back(base);
                cands.push_back(" " + base);
              }
            }
          }
          for (const auto& c : cands) {
            const std::int32_t id = resolve_single(c);
            if (id >= 0 && std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
          }
        };

        if (body.contains("ops") && body.at("ops").is_array()) {
          for (const auto& item : body.at("ops")) {
            const std::string kind = item.value("kind", std::string());
            const std::string label = item.value("label", std::string());
            const float alpha = item.value("alpha", 1.0f);
            const float beta = item.value("beta", 0.0f);
            const bool expand = item.value("expand_variants", true);

            if (kind == "wu_firewall_ascii") {
              model::LexotomyOp op;
              op.kind = "wu_scale";
              op.label = label.empty() ? "Read-Any / Speak-ASCII Firewall" : label;
              op.alpha = item.value("alpha", 0.0f);
              const std::size_t V = std::min<std::size_t>(tok.vocab_size(), 200058);
              for (std::size_t id = 0; id < V; ++id) {
                if (tok.is_special(static_cast<std::int32_t>(id)) || id >= 200000) continue;
                const std::string bytes = tok.token_bytes(static_cast<std::int32_t>(id));
                bool non_ascii = false;
                for (unsigned char ch : bytes) {
                  if (ch >= 0x80u) {
                    non_ascii = true;
                    break;
                  }
                }
                if (non_ascii) op.ids.push_back(static_cast<std::int32_t>(id));
              }
              if (!op.ids.empty()) cfg.ops.push_back(std::move(op));
            } else if (kind == "wu_scale" || kind == "we_scale") {
              model::LexotomyOp op;
              op.kind = kind;
              op.label = label;
              op.alpha = alpha;
              if (item.contains("ids") && item.at("ids").is_array()) {
                for (const auto& idv : item.at("ids")) op.ids.push_back(idv.get<std::int32_t>());
              }
              if (item.contains("tokens") && item.at("tokens").is_array()) {
                for (const auto& tv : item.at("tokens")) expand_word(tv.get<std::string>(), expand, op.ids);
              }
              if (!op.ids.empty()) cfg.ops.push_back(std::move(op));
            } else if (kind == "wu_graft" || kind == "we_blend") {
              // Supports single (src/dst or src_token/dst_token) OR batch "pairs": [["color","colour"], ...]
              auto push_pair = [&](std::int32_t src_id, std::int32_t dst_id) {
                if (src_id < 0 || dst_id < 0 || src_id == dst_id) return;
                model::LexotomyOp op;
                op.kind = kind;
                op.label = label;
                op.src = src_id;
                op.dst = dst_id;
                op.alpha = alpha;
                op.beta = beta;
                cfg.ops.push_back(std::move(op));
              };
              auto resolve_pair_variants = [&](const std::string& s_word, const std::string& d_word) {
                if (!expand || s_word.empty() || d_word.empty() || s_word[0] == '<' || d_word[0] == '<') {
                  push_pair(resolve_single(s_word), resolve_single(d_word));
                  return;
                }
                std::string sw = s_word, dw = d_word;
                while (!sw.empty() && sw.front() == ' ') sw.erase(sw.begin());
                while (!dw.empty() && dw.front() == ' ') dw.erase(dw.begin());
                auto make_forms = [](const std::string& w) {
                  std::string low = w;
                  for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
                  std::string cap = low;
                  if (!cap.empty()) cap[0] = char(std::toupper(static_cast<unsigned char>(cap[0])));
                  return std::array<std::string, 4>{low, " " + low, cap, " " + cap};
                };
                const auto sf = make_forms(sw);
                const auto df = make_forms(dw);
                bool any = false;
                for (int i = 0; i < 4; ++i) {
                  const std::int32_t sid = resolve_single(sf[i]);
                  const std::int32_t did = resolve_single(df[i]);
                  if (sid >= 0 && did >= 0 && sid != did) {
                    push_pair(sid, did);
                    any = true;
                  }
                }
                if (!any) push_pair(resolve_single(s_word), resolve_single(d_word));
              };
              if (item.contains("pairs") && item.at("pairs").is_array()) {
                for (const auto& pr : item.at("pairs")) {
                  if (pr.is_array() && pr.size() == 2) {
                    if (pr[0].is_number_integer() && pr[1].is_number_integer())
                      push_pair(pr[0].get<std::int32_t>(), pr[1].get<std::int32_t>());
                    else
                      resolve_pair_variants(pr[0].get<std::string>(), pr[1].get<std::string>());
                  }
                }
              } else if (item.contains("src") && item.contains("dst")) {
                push_pair(item.at("src").get<std::int32_t>(), item.at("dst").get<std::int32_t>());
              } else if (item.contains("src_token") && item.contains("dst_token")) {
                resolve_pair_variants(item.at("src_token").get<std::string>(), item.at("dst_token").get<std::string>());
              }
            }
          }
        }
      }
      const model::LexotomyStats st = scheduler_.generator().set_lexotomy(cfg);
      send_json(res, 200,
                Json{{"ok", true},
                     {"cot_alpha", cfg.cot_alpha},
                     {"cot_think_blend", cfg.cot_think_blend},
                     {"active_ops", cfg.ops.size()},
                     {"wu_rows_modified", st.wu_rows_modified},
                     {"we_rows_modified", st.we_rows_modified},
                     {"apply_ms", st.apply_ms},
                     {"pending", st.pending}});
    } catch (const std::exception& e) {
      send_error(res, 400, std::string("lexotomy error: ") + e.what());
    }
    return;
  }
  if (path == "/v1/steering") {
    try {
      const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
      model::SteeringConfig cfg;
      if (!body.value("clear", false) && body.contains("layers") && body.at("layers").is_array()) {
        for (const auto& item : body.at("layers")) {
          model::SteeringLayerSpec sp;
          sp.path = item.value("path", std::string());
          sp.strength = item.value("strength", 0.0f);
          sp.mode = item.value("mode", std::string("both"));
          sp.top_k = item.value("top_k", 512);
          sp.visit_min = item.value("visit_min", 0);
          sp.visit_max = item.value("visit_max", 71);
          if (!sp.path.empty() && std::abs(sp.strength) > 1e-6f) cfg.layers.push_back(std::move(sp));
        }
      }
      scheduler_.generator().set_steering(cfg);
      send_json(res, 200, Json{{"ok", true}, {"active_layers", cfg.layers.size()}});
    } catch (const std::exception& e) {
      send_error(res, 400, std::string("steering error: ") + e.what());
    }
    return;
  }
  if (path == "/v1/bus/adapter") {
    try {
      const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
      const bool clear = body.value("clear", false) || body.value("unload", false);
      const std::string adapter_path = clear ? std::string() : body.value("adapter_path", std::string());
      const std::string encoder_path = clear ? std::string() : body.value("encoder_path", std::string());
      model::BusAdapterInfo info;
      if (!scheduler_.run_exclusive([&] {
            info = scheduler_.generator().set_bus_adapter(adapter_path, encoder_path);
          })) {
        send_error(res, 503, "server shutting down");
        return;
      }
      if (!info.error.empty()) {
        send_error(res, 400, "bus adapter error: " + info.error);
        return;
      }
      send_json(res, 200, adapter_info_json(info, scheduler_.generator().default_bus_encoder_path()));
    } catch (const std::exception& e) {
      send_error(res, 400, std::string("bus adapter error: ") + e.what());
    }
    return;
  }
  if (path == "/v1/bus/capture") {
    try {
      const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
      model::BusCaptureRequest creq;
      creq.layer = body.value("layer", 5);
      creq.point = body.value("point", std::string("post")) == "pre" ? model::PatchPoint::PreLayer
                                                                     : model::PatchPoint::PostLayer;
      if (body.contains("token_ids") && body.at("token_ids").is_array()) {
        for (const auto& id : body.at("token_ids")) creq.prompt_ids.push_back(id.get<std::int32_t>());
      } else if (body.contains("messages") && body.at("messages").is_array()) {
        ChatRequest parsed = parse_request(body, fmt_, max_model_len_, sampling_defaults_, image_options_,
                                           &scheduler_.generator());
        creq.prompt_ids = std::move(parsed.prompt_ids);
        creq.patches = std::move(parsed.patches);
      } else if (body.contains("text") && body.at("text").is_string()) {
        creq.prompt_ids = fmt_.tokenizer().encode(body.at("text").get<std::string>(), true);
      } else {
        send_error(res, 400, "capture requires 'messages', 'text', or 'token_ids'");
        return;
      }
      if (body.contains("positions") && body.at("positions").is_array()) {
        for (const auto& p : body.at("positions")) creq.positions.push_back(p.get<int>());
      }
      if (body.contains("logit_tokens") && body.at("logit_tokens").is_array()) {
        for (const auto& lt : body.at("logit_tokens")) {
          if (lt.is_number_integer()) {
            creq.logit_ids.push_back(lt.get<std::int32_t>());
          } else if (lt.is_string()) {
            const auto enc = fmt_.tokenizer().encode(lt.get<std::string>(), false);
            creq.logit_ids.push_back(enc.empty() ? -1 : enc[0]);
          }
        }
      }
      model::BusCaptureResult cres;
      if (!scheduler_.run_exclusive([&] { cres = scheduler_.generator().capture_bus(creq); })) {
        send_error(res, 503, "server shutting down");
        return;
      }
      if (!cres.ok) {
        send_error(res, 400, "bus capture failed: " + cres.error);
        return;
      }
      Json top = Json::array();
      for (std::size_t i = 0; i < cres.top_ids.size(); ++i) {
        top.push_back(Json{{"id", cres.top_ids[i]},
                           {"text", fmt_.tokenizer().token_bytes(cres.top_ids[i])},
                           {"logit", cres.top_logits[i]}});
      }
      send_json(res, 200,
                Json{{"ok", true},
                     {"layer", cres.layer},
                     {"point", cres.point == model::PatchPoint::PreLayer ? "pre" : "post"},
                     {"rows", cres.rows},
                     {"hidden", cres.hidden},
                     {"prompt_tokens", creq.prompt_ids.size()},
                     {"data_bf16_b64", encode_base64(cres.bf16.data(), cres.bf16.size() * sizeof(std::uint16_t))},
                     {"logit_values", cres.logit_values},
                     {"top_tokens", std::move(top)},
                     {"capture_ms", cres.capture_ms}});
    } catch (const std::exception& e) {
      send_error(res, 400, std::string("bus capture error: ") + e.what());
    }
    return;
  }
  if (path == "/v1/bus/oracle") {
    // Reproduces the exact Inkling-2-Mini mid-layer text-oracle logit-margin sweep:
    // Post-L5 (B1) K=4, K=8, K=1; Pre-L5 K=4; Post-Loop L18 K=4.
    const auto t0 = Clock::now();
    try {
      struct OraclePair {
        const char* text_a;
        const char* text_b;
        const char* question;
      };
      const OraclePair pairs[] = {
          {"A dog barking loudly in a backyard.",
           "A loud metal emergency siren wailing down a city street.",
           "Is the sound an animal (A) or a machine siren (B)? Answer with just A or B."},
          {"Three sharp high-pitched beep bursts in rapid succession.",
           "One single low-pitched steady bass tone.",
           "Were there multiple high beeps (A) or one low tone (B)? Answer with just A or B."},
          {"Recorded indoors inside a huge echoey reverberant concrete hall.",
           "Recorded dry outdoors in a quiet open grassy field with zero echo.",
           "Was this recorded indoors with reverb (A) or dry outdoors (B)? Answer with just A or B."},
          {"First a deep bass drum hit, followed second by a bright whistle.",
           "First a bright whistle, followed second by a deep bass drum hit.",
           "Did the low bass happen first (A) or did the high whistle happen first (B)? Answer with just A or B."},
          {"Steady pouring rain falling onto pavement outside.",
           "A human voice speaking a clear English question.",
           "Is this weather rain noise (A) or human speech (B)? Answer with just A or B."},
          {"A car engine revving loudly on an asphalt road.",
           "A songbird chirping gently in morning trees.",
           "Is this a mechanical engine (A) or a bird in nature (B)? Answer with just A or B."},
      };
      const auto tok_a_vec = fmt_.tokenizer().encode("A", false);
      const auto tok_b_vec = fmt_.tokenizer().encode("B", false);
      if (tok_a_vec.empty() || tok_b_vec.empty()) {
        send_error(res, 500, "tokenizer could not encode A/B");
        return;
      }
      const std::int32_t id_a = tok_a_vec[0];
      const std::int32_t id_b = tok_b_vec[0];

      auto render_no_think = [&](const std::string& user_text) {
        text::ChatOptions opt;
        opt.enable_thinking = false;
        opt.reasoning_effort = "none";
        Json msgs = Json::array({Json{{"role", "user"}, {"content", user_text}}});
        return fmt_.render(msgs, Json(), opt).ids;
      };
      // Find token span of `needle` inside rendered prompt by comparing prefix before needle.
      auto render_with_span = [&](const std::string& desc, const std::string& suffix, int& sb, int& se) {
        const std::string marker = "<<<BUS_SPAN>>>";
        const auto m_ids = render_no_think(marker + suffix);
        const auto full_ids = render_no_think(desc + suffix);
        int pref = 0;
        while (pref < int(m_ids.size()) && pref < int(full_ids.size()) && m_ids[pref] == full_ids[pref]) ++pref;
        int suf = 0;
        while (suf < int(m_ids.size()) - pref && suf < int(full_ids.size()) - pref &&
               m_ids[m_ids.size() - 1 - suf] == full_ids[full_ids.size() - 1 - suf]) {
          ++suf;
        }
        sb = pref;
        se = std::max(sb + 1, int(full_ids.size()) - suf);
        return full_ids;
      };

      struct ProbeSpec {
        const char* name;
        int layer;
        model::PatchPoint point;
        int slots;
      };
      const ProbeSpec specs[] = {
          {"Post-L5 (B1) · K=4", 5, model::PatchPoint::PostLayer, 4},
          {"Post-L5 (B1) · K=8", 5, model::PatchPoint::PostLayer, 8},
          {"Post-L5 (B1) · K=1", 5, model::PatchPoint::PostLayer, 1},
          {"Pre-L5 · K=4", 5, model::PatchPoint::PreLayer, 4},
          {"Post-Loop (L18) · K=4", 17, model::PatchPoint::PostLayer, 4},
      };

      std::vector<model::BusOracleProbe> results;
      std::string err_msg;
      if (!scheduler_.run_exclusive([&] {
            for (const auto& sp : specs) {
              double sum_oracle = 0.0, sum_patched = 0.0, sum_null = 0.0;
              int flips_ok = 0;
              int total_evals = 0;
              for (const auto& pr : pairs) {
                const std::string suffix = std::string("\n") + pr.question;
                int sba = 0, sea = 0, sbb = 0, seb = 0;
                const auto ids_a = render_with_span(pr.text_a, suffix, sba, sea);
                const auto ids_b = render_with_span(pr.text_b, suffix, sbb, seb);

                // Null baseline: placeholder tokens with NO patch
                auto null_ids = render_no_think(std::string("<|unused_200055|>") + suffix);
                int ph_pos = -1;
                for (int i = 0; i < int(null_ids.size()); ++i) {
                  if (null_ids[i] == model::LATENT_PLACEHOLDER_ID) {
                    ph_pos = i;
                    break;
                  }
                }
                if (ph_pos < 0) {
                  err_msg = "failed to locate placeholder token";
                  return;
                }
                std::vector<std::int32_t> slot_prompt;
                slot_prompt.reserve(null_ids.size() + sp.slots);
                for (int i = 0; i < ph_pos; ++i) slot_prompt.push_back(null_ids[i]);
                for (int k = 0; k < sp.slots; ++k) slot_prompt.push_back(model::LATENT_PLACEHOLDER_ID);
                for (int i = ph_pos + 1; i < int(null_ids.size()); ++i) slot_prompt.push_back(null_ids[i]);

                model::BusCaptureRequest r_null;
                r_null.prompt_ids = slot_prompt;
                r_null.layer = sp.layer;
                r_null.point = sp.point;
                r_null.positions = {0};
                r_null.logit_ids = {id_a, id_b};
                const auto c_null = scheduler_.generator().capture_bus(r_null);
                if (!c_null.ok) {
                  err_msg = c_null.error;
                  return;
                }
                const double null_ab = double(c_null.logit_values[0]) - double(c_null.logit_values[1]);

                auto eval_side = [&](const std::vector<std::int32_t>& full_ids, int sb, int se, double sign) {
                  model::BusCaptureRequest r_orc;
                  r_orc.prompt_ids = full_ids;
                  r_orc.layer = sp.layer;
                  r_orc.point = sp.point;
                  for (int p = sb; p < se; ++p) r_orc.positions.push_back(p);
                  r_orc.logit_ids = {id_a, id_b};
                  const auto c_orc = scheduler_.generator().capture_bus(r_orc);
                  if (!c_orc.ok) {
                    err_msg = c_orc.error;
                    return;
                  }
                  const double orc_m = sign * (double(c_orc.logit_values[0]) - double(c_orc.logit_values[1]));
                  const double nul_m = sign * null_ab;

                  auto pooled = pool_bf16_rows(c_orc.bf16, c_orc.rows, sp.slots);
                  model::PromptPatch pp;
                  pp.pos = ph_pos;
                  pp.count = sp.slots;
                  pp.layer = sp.layer;
                  pp.point = sp.point;
                  pp.bf16 = std::make_shared<std::vector<std::uint16_t>>(std::move(pooled));

                  model::BusCaptureRequest r_pat;
                  r_pat.prompt_ids = slot_prompt;
                  const std::uint64_t h = model::hash_prompt_patch(pp);
                  for (int k = 0; k < sp.slots; ++k) r_pat.prompt_ids[ph_pos + k] = model::latent_patch_token_id(h, k);
                  r_pat.patches.push_back(pp);
                  r_pat.layer = sp.layer;
                  r_pat.point = sp.point;
                  r_pat.positions = {0};
                  r_pat.logit_ids = {id_a, id_b};
                  const auto c_pat = scheduler_.generator().capture_bus(r_pat);
                  if (!c_pat.ok) {
                    err_msg = c_pat.error;
                    return;
                  }
                  const double pat_m = sign * (double(c_pat.logit_values[0]) - double(c_pat.logit_values[1]));
                  sum_oracle += orc_m;
                  sum_patched += pat_m;
                  sum_null += nul_m;
                  if (pat_m > 0.0) ++flips_ok;
                  ++total_evals;
                };

                eval_side(ids_a, sba, sea, +1.0);
                if (!err_msg.empty()) return;
                eval_side(ids_b, sbb, seb, -1.0);
                if (!err_msg.empty()) return;
              }
              model::BusOracleProbe out;
              out.name = sp.name;
              out.layer = sp.layer;
              out.point = sp.point;
              out.slots = sp.slots;
              if (total_evals > 0) {
                out.oracle_margin = sum_oracle / double(total_evals);
                out.patched_margin = sum_patched / double(total_evals);
                out.null_margin = sum_null / double(total_evals);
                const double denom = out.oracle_margin - out.null_margin;
                out.recovery = std::abs(denom) > 1e-6 ? (out.patched_margin - out.null_margin) / denom : 0.0;
                out.flip_acc = double(flips_ok) / double(total_evals);
              }
              results.push_back(std::move(out));
            }
          })) {
        send_error(res, 503, "server shutting down");
        return;
      }
      if (!err_msg.empty()) {
        send_error(res, 400, "bus oracle failed: " + err_msg);
        return;
      }
      Json arr = Json::array();
      for (const auto& p : results) {
        arr.push_back(Json{{"name", p.name},
                           {"layer", p.layer},
                           {"point", p.point == model::PatchPoint::PreLayer ? "pre" : "post"},
                           {"slots", p.slots},
                           {"oracle_margin", p.oracle_margin},
                           {"patched_margin", p.patched_margin},
                           {"null_margin", p.null_margin},
                           {"recovery", p.recovery},
                           {"flip_acc", p.flip_acc}});
      }
      send_json(res, 200,
                Json{{"ok", true},
                     {"n_pairs", 6},
                     {"elapsed_ms", seconds(Clock::now() - t0) * 1000.0},
                     {"probes", std::move(arr)}});
    } catch (const std::exception& e) {
      send_error(res, 400, std::string("bus oracle error: ") + e.what());
    }
    return;
  }
  if (path == "/v1/bus/fit") {
    try {
      const Json body = req.body.empty() ? Json::object() : Json::parse(req.body);
      model::BusFitRequest freq;
      freq.label = body.value("label", std::string("whisper_acoustic_l5"));
      freq.encoder_path = body.value("encoder_path", std::string());
      freq.out_path = body.value("out_path", std::string("adapters/" + freq.label + ".safetensors"));
      freq.layer = body.value("layer", 5);
      freq.point = body.value("point", std::string("post")) == "pre" ? model::PatchPoint::PreLayer
                                                                     : model::PatchPoint::PostLayer;
      freq.slots = std::clamp(body.value("slots", 4), 1, 16);
      freq.ridge_alpha = body.value("ridge_alpha", 0.0f);
      freq.auto_load = body.value("auto_load", true);
      const std::string dataset = body.value("dataset", std::string("builtin"));

      auto tokenize_desc = [&](const std::string& desc, int& sb, int& se) {
        text::ChatOptions opt;
        opt.enable_thinking = false;
        opt.reasoning_effort = "none";
        const std::string marker = "<<<BUS_SPAN>>>";
        const auto m_ids = fmt_.render(Json::array({Json{{"role", "user"}, {"content", marker}}}), Json(), opt).ids;
        const auto full_ids = fmt_.render(Json::array({Json{{"role", "user"}, {"content", desc}}}), Json(), opt).ids;
        int pref = 0;
        while (pref < int(m_ids.size()) && pref < int(full_ids.size()) && m_ids[pref] == full_ids[pref]) ++pref;
        int suf = 0;
        while (suf < int(m_ids.size()) - pref && suf < int(full_ids.size()) - pref &&
               m_ids[m_ids.size() - 1 - suf] == full_ids[full_ids.size() - 1 - suf]) {
          ++suf;
        }
        sb = pref;
        se = std::max(sb + 1, int(full_ids.size()) - suf);
        return full_ids;
      };

      if (dataset.empty() || dataset == "builtin") {
        auto corpus = scheduler_.generator().make_bus_builtin_corpus(body.value("seed", 42));
        if (corpus.empty()) {
          send_error(res, 400, "built-in acoustic corpus not supported by this generator");
          return;
        }
        freq.samples.reserve(corpus.size());
        for (auto& [text, pcm] : corpus) {
          model::BusFitSample s;
          s.text = text;
          s.prompt_ids = tokenize_desc(text, s.span_begin, s.span_end);
          s.pcm16k = std::move(pcm);
          freq.samples.push_back(std::move(s));
        }
      } else {
        // Load custom JSONL manifest or directory containing manifest.jsonl or paired *.wav + *.txt files.
        namespace fs = std::filesystem;
        fs::path dp(dataset);
        fs::path manifest = fs::is_directory(dp) ? (dp / "manifest.jsonl") : dp;
        if (fs::exists(manifest) && fs::is_regular_file(manifest)) {
          std::ifstream in(manifest);
          std::string line;
          while (std::getline(in, line)) {
            if (line.empty()) continue;
            const Json row = Json::parse(line);
            const std::string text = row.value("text", row.value("caption", std::string()));
            std::string ap = row.value("audio", row.value("audio_path", std::string()));
            if (text.empty() || ap.empty()) continue;
            fs::path p(ap);
            if (p.is_relative()) p = manifest.parent_path() / p;
            model::BusFitSample s;
            s.text = text;
            s.audio_path = p.string();
            s.prompt_ids = tokenize_desc(text, s.span_begin, s.span_end);
            freq.samples.push_back(std::move(s));
          }
        } else if (fs::is_directory(dp)) {
          for (const auto& ent : fs::directory_iterator(dp)) {
            if (!ent.is_regular_file()) continue;
            const auto ext = ent.path().extension().string();
            if (ext != ".wav" && ext != ".mp3" && ext != ".flac" && ext != ".ogg") continue;
            fs::path txtp = ent.path();
            txtp.replace_extension(".txt");
            if (!fs::exists(txtp)) continue;
            std::ifstream tf(txtp);
            std::ostringstream ss;
            ss << tf.rdbuf();
            std::string text = ss.str();
            while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ')) text.pop_back();
            if (text.empty()) continue;
            model::BusFitSample s;
            s.text = text;
            s.audio_path = ent.path().string();
            s.prompt_ids = tokenize_desc(text, s.span_begin, s.span_end);
            freq.samples.push_back(std::move(s));
          }
        } else {
          send_error(res, 400, "dataset path not found: " + dataset);
          return;
        }
      }

      model::BusFitResult fres;
      if (!scheduler_.run_exclusive([&] { fres = scheduler_.generator().fit_bus_adapter(freq); })) {
        send_error(res, 503, "server shutting down");
        return;
      }
      if (!fres.ok) {
        send_error(res, 400, "bus fit failed: " + fres.error);
        return;
      }
      send_json(res, 200,
                Json{{"ok", true},
                     {"adapter_path", fres.adapter_path},
                     {"encoder_path", fres.encoder_path},
                     {"label", fres.label},
                     {"layer", fres.layer},
                     {"point", fres.point == model::PatchPoint::PreLayer ? "pre" : "post"},
                     {"slots", fres.slots},
                     {"n_train", fres.n_train},
                     {"n_val", fres.n_val},
                     {"ridge_alpha", fres.ridge_alpha},
                     {"val_cos", fres.val_cos},
                     {"val_r2", fres.val_r2},
                     {"encode_ms", fres.encode_ms},
                     {"capture_ms", fres.capture_ms},
                     {"solve_ms", fres.solve_ms},
                     {"total_ms", fres.total_ms}});
    } catch (const std::exception& e) {
      send_error(res, 400, std::string("bus fit error: ") + e.what());
    }
    return;
  }
  if (path != "/v1/chat/completions") {
    send_error(res, 404, "no route for POST " + path);
    return;
  }
  if (!req.has_header("Content-Length")) {
    res.set_header("Connection", "close");
    send_error(res, 411, "Content-Length required");
    return;
  }
  ChatRequest request;
  try {
    Json body;
    try {
      body = Json::parse(req.body);
    } catch (const Json::parse_error& e) {
      send_error(res, 400, std::string("invalid JSON body: ") + e.what());
      return;
    }
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    request = parse_request(body, fmt_, max_model_len_, sampling_defaults_, image_options_, &scheduler_.generator());
  } catch (const BadRequest& e) {
    send_error(res, e.status, e.what(), e.param);
    return;
  } catch (const text::ChatError& e) {
    send_error(res, 400, e.what(), e.param);
    return;
  }
  complete(req, res, std::move(request));
}

void ChatServer::complete(const httplib::Request& req, httplib::Response& res, ChatRequest request) {
  const bool allow_load = request.load.value_or(auto_load_);
  auto job = std::make_shared<engine::Job>(request.prompt_ids, request.max_new_tokens, request.sampling,
                                           std::move(request.images), allow_load, request.unload,
                                           std::move(request.patches));
  const engine::SubmitStatus sub = scheduler_.submit_checked(job);
  if (sub == engine::SubmitStatus::Busy) {
    res.set_header("Retry-After", "1");
    send_error(res, 503, "server busy: request queue is full");
    return;
  }
  if (sub == engine::SubmitStatus::Unloaded) {
    send_error(res, 503, "model is unloaded; POST /v1/load or pass \"load\": true");
    return;
  }
  text::StreamParser parser = fmt_.parser(request.prefill_ids, request.stop);
  auto x = std::make_shared<Exchange>(std::move(job), std::move(parser), std::move(request));

  if (!x->req.stream) {
    try {
      pump(*x, [&req] { return req.is_connection_closed(); }, [](std::vector<text::Delta>&) {});
    } catch (const ClientDisconnected&) {
      scheduler_.withdraw(x->job);
      log_disconnected(*x);
      res.set_header("Connection", "close");
      send_error(res, 500, "client disconnected");
      return;
    }
    if (x->req.unload) x->job->wait_done();
    log_done(*x);
    if (x->failure) {
      send_error(res, 500, *x->failure);
      return;
    }
    const text::Completion result = x->parser.result();
    Json message{{"role", "assistant"},
                 {"content", !result.content.empty() || result.tool_calls.empty() ? Json(result.content) : Json()},
                 {"reasoning_content", result.reasoning_content.empty() ? Json() : Json(result.reasoning_content)},
                 {"refusal", nullptr}};
    if (!result.tool_calls.empty()) {
      Json calls = Json::array();
      for (const text::ToolCall& tc : result.tool_calls) {
        calls.push_back(Json{{"id", tc.id},
                             {"type", "function"},
                             {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
      }
      message["tool_calls"] = std::move(calls);
    }
    send_json(res, 200,
              Json{{"id", x->job->id},
                   {"object", "chat.completion"},
                   {"created", x->created},
                   {"model", model_id_},
                   {"system_fingerprint", nullptr},
                   {"choices", Json::array({Json{{"index", 0},
                                                 {"message", std::move(message)},
                                                 {"logprobs", nullptr},
                                                 {"finish_reason", result.finish_reason ? Json(*result.finish_reason)
                                                                                        : Json()}}})},
                   {"usage", usage(*x)}});
    return;
  }

  auto state = std::make_shared<StreamState>(std::move(x));
  res.set_header("Cache-Control", "no-cache");
  res.set_chunked_content_provider(
      "text/event-stream",
      [this, state](size_t, httplib::DataSink& sink) -> bool {
        if (state->started.exchange(true, std::memory_order_acq_rel)) {
          sink.done();
          return true;
        }
        Exchange& x = *state->x;
        SseTransport transport(sink, state->cancelled);
        try {
          transport.write(sse(dump(chunk(x, model_id_, Json{{"role", "assistant"}, {"content", ""}}, std::nullopt))));
          pump(x, [&] { return transport.poll(); },
               [&](std::vector<text::Delta>& deltas) {
                 for (const text::Delta& d : text::merge_deltas(deltas)) {
                   transport.write(sse(dump(chunk(x, model_id_, delta_json(d), std::nullopt))));
                 }
               });
        } catch (const ClientDisconnected&) {
          scheduler_.withdraw(x.job);
          log_disconnected(x);
          return false;
        }
        log_done(x);
        try {
          if (x.failure) {
            transport.write(sse(dump(error_body(500, *x.failure))));
          } else {
            transport.write(sse(dump(chunk(x, model_id_, Json::object(), x.parser.finish_reason()))));
            if (x.req.include_usage) {
              transport.write(sse(dump(Json{{"id", x.job->id},
                                            {"object", "chat.completion.chunk"},
                                            {"created", x.created},
                                            {"model", model_id_},
                                            {"system_fingerprint", nullptr},
                                            {"choices", Json::array()},
                                            {"usage", usage(x)}})));
            }
          }
          if (x.req.unload) x.job->wait_done();
          transport.write(sse("[DONE]"));
        } catch (const ClientDisconnected&) {
          return false;
        }
        sink.done();
        return true;
      },
      [this, state](bool success) {
        // The client left before or while streaming: the job must not keep (or start) generating.
        if (!success || !state->started.load(std::memory_order_acquire)) scheduler_.withdraw(state->x->job);
      });
}

bool ChatServer::bind(const std::string& host, int port) {
  if (port == 0) {
    port_ = server_.bind_to_any_port(host);
    return port_ > 0;
  }
  port_ = port;
  return server_.bind_to_port(host, port);
}

bool ChatServer::listen() { return server_.listen_after_bind(); }

void ChatServer::start() {
  thread_ = std::thread([this] { server_.listen_after_bind(); });
  server_.wait_until_ready();
}

void ChatServer::stop() {
  scheduler_.close();
  server_.stop();
  if (thread_.joinable()) thread_.join();
}

}  // namespace ingine::serve
