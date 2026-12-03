// ingine-serve: the OpenAI-compatible chat completions server (flags and defaults of `python -m ingine.server`).
#include "engine/fake_generator.h"
#include "engine/log.h"
#include "image/image.h"
#include "ingine/generator.h"
#include "serve/chat_server.h"
#include "serve/cli.h"
#include "text/chat.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace {

int g_stop_pipe[2] = {-1, -1};

void handle_signal(int) {
  const char c = 's';
  (void)!::write(g_stop_pipe[1], &c, 1);
}

// tokenizer_config.json "model_max_length" (the Python server's fallback context limit), else 1 << 20.
int tokenizer_max_length(const std::filesystem::path& model_dir) {
  std::ifstream in(model_dir / "tokenizer_config.json");
  if (!in) return 1 << 20;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("model_max_length"); it != cfg.end() && it->is_number()) {
      return int(std::min<double>(it->get<double>(), 2147483647.0));
    }
  } catch (const nlohmann::json::exception&) {
  }
  return 1 << 20;
}

// Sampling of requests that omit temperature / top_p / top_k: generation_config.json's values where present,
// else ingine's defaults (temperature 1, no top-p, no top-k).
ingine::model::Sampling generation_defaults(const std::filesystem::path& model_dir) {
  ingine::model::Sampling s;
  std::ifstream in(model_dir / "generation_config.json");
  if (!in) return s;
  try {
    const auto cfg = nlohmann::json::parse(in);
    if (auto it = cfg.find("temperature"); it != cfg.end() && it->is_number()) s.temperature = it->get<float>();
    if (auto it = cfg.find("top_p"); it != cfg.end() && it->is_number()) s.top_p = it->get<float>();
    if (auto it = cfg.find("top_k"); it != cfg.end() && it->is_number_integer()) s.top_k = std::max(0, it->get<int>());
  } catch (const nlohmann::json::exception&) {
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir, host = "127.0.0.1", ablation, es_weights, experts_quant, backend = "fast", model_id,
              log_level = "INFO", tap_socket, steering, audio_adapter, audio_encoder;
  double steering_strength = 0.0;
  int port = 8003, max_ctx = 65536, max_queue = 4, max_model_len = 0, park_mb = -1, prefill_chunk = 3072,
      draft_ctx = 65536, experts_fp4 = 0, loop_passes = 3;
  bool engine = false, fake = false, dense_fp8 = false, kv_fp8 = false, kv_tq4 = false, kv_loopdelta = false,
       kv_sidecar = false, embed_cpu = false, spec = false, spec_tree = false, no_vision = false,
       start_unloaded = false, auto_load = false, no_repeat_guard = false;
  int image_max_tokens = 4096, max_images = 16, max_image_tokens = 32768;
  double spec_threshold = 0.8, fake_delay = 0.02;
  // sampling defaults; negative: from generation_config.json
  double temperature = -1, top_p = -1;
  int top_k = -1;
  double repetition_penalty = 1.0, frequency_penalty = 0.0, presence_penalty = 0.0;
  double dry_multiplier = 0.0, dry_base = 1.75;
  int dry_allowed_length = 2;

  ingine::serve::ArgParser ap("ingine-serve", "OpenAI-compatible chat completions server for ingine.");
  ap.option("--model-dir", "", "checkpoint dir (tokenizer + chat template)", &model_dir, {}, true);
  ap.option("--host", "", "", &host);
  ap.option("--port", "", "", &port);
  ap.flag("--engine", "serve the model with ingine", &engine);
  ap.flag("--fake", "serve canned outputs (FakeGenerator)", &fake);
  ap.exclusive({"--engine", "--fake"}, true);
  ap.option("--ablation", "", "ablation file (safetensors) applied at every visit", &ablation);
  ap.option("--es-weights", "", "evolved ES weights overlay (.safetensors created by squidling-es)", &es_weights);
  ap.option("--loop-passes", "", "mid-stack loop passes for L6..17 (3 default, 4 or 5 with FP-Solve/RSI)",
            &loop_passes);
  ap.option("--tap-socket", "", "AF_UNIX SOCK_DGRAM path to stream live 4-depth residual taps (off when empty)",
            &tap_socket);
  ap.option("--steering", "", "optional initial affect/concept steering vector (.safetensors)", &steering);
  ap.option("--steering-strength", "", "initial signed steering strength (0 = off; live hot-swap via POST /v1/steering)",
            &steering_strength);
  ap.option("--audio-adapter", "", "optional initial L5 Modality Bus Ridge adapter (.safetensors)", &audio_adapter);
  ap.option("--audio-encoder", "", "optional frozen Whisper encoder (.safetensors; auto-discovered from HF cache)",
            &audio_encoder);
  ap.option("--max-ctx", "", "positions held by the full-attention caches", &max_ctx);
  ap.option("--backend", "{fast}", "decode step implementation", &backend, {"fast"});
  ap.flag("--dense-fp8", "FP8 E4M3 dense projections and head (row scales)", &dense_fp8);
  ap.flag("--spec", "DSpark speculative decoding (mtp.safetensors drafter)", &spec);
  ap.flag("--spec-tree", "Adaptive best-first Markov tree speculation (with --spec)", &spec_tree);
  ap.flag("--kv-fp8", "FP8 E4M3 full-attention KV caches (half the memory; needed for 262144 positions on 32 GB)",
          &kv_fp8);
  ap.flag("--kv-tq4", "TurboQuant 4-bit FWHT full-attention KV caches (8.25 KiB/token; 256K-384K on 24 GB)",
          &kv_tq4);
  ap.flag("--kv-loopdelta", "LoopDelta-TQ: 4-bit anchors + 2-bit cross-pass deltas (6.38 KiB/token; 1.59 GiB @ 256K)",
          &kv_loopdelta);
  ap.flag("--kv-sidecar",
          "Host full-attention KV caches on a secondary GPU via split-attention coprocessor (0 B full KV on primary)",
          &kv_sidecar);
  ap.flag("--embed-cpu", "Keep embed.weight (0.93 GB BF16) in pinned CPU RAM via zero-copy reads (lossless)",
          &embed_cpu);
  ap.option("--experts-fp4", "", "Requantize N of the 4 MXFP8 MoE layers (L20..23) to NVFP4 on load (0..4; saves up to 1.91 GB)",
            &experts_fp4);
  ap.option("--experts-quant", "", "Compressed MoE experts pack (.safetensors with VQ2/OQ3/NVFP4 per-layer overrides)",
            &experts_quant);
  ap.option("--prefill-chunk", "", "Tokens per prefill chunk (default 3072; 1024 saves ~0.75 GB VRAM)", &prefill_chunk);
  ap.option("--draft-ctx", "", "Max global ring slots for DSpark drafter (default 65536; 8192 saves ~0.24 GB)",
            &draft_ctx);
  ap.option("--spec-threshold", "", "verify the leading drafts whose draft probability exceeds this (0 = always all 7)",
            &spec_threshold);
  ap.option("--park-mb", "",
            "device memory (MiB) for conversations displaced by another one, released when memory runs short, "
            "0 = off (default: min(3072, free memory after start-up - 4096))",
            &park_mb);
  ap.flag("--no-vision", "text only: do not load the vision tower (saves 0.6 GB) and reject requests with images",
          &no_vision);
  ap.flag("--start-unloaded",
          "start the HTTP server with 0 B GPU VRAM allocated; summon on demand via POST /v1/load or \"load\": true",
          &start_unloaded);
  ap.flag("--auto-load",
          "automatically load the model when POST /v1/chat/completions arrives while unloaded",
          &auto_load);
  ap.option("--image-max-tokens", "",
            "tokens of one image (one per 40x40 pixels); a larger image is reduced to fit (at most 10609)",
            &image_max_tokens);
  ap.option("--max-images", "", "images accepted in one request", &max_images);
  ap.option("--max-image-tokens", "", "image tokens accepted in one request", &max_image_tokens);
  ap.option("--fake-delay", "", "seconds per fake token", &fake_delay);
  ap.option("--model-id", "", "model name reported by the API (default: generator.model_id)", &model_id);
  ap.option("--max-queue", "", "requests allowed to wait behind the running one", &max_queue);
  ap.option("--max-model-len", "",
            "context limit (default: generator.max_model_len or tokenizer model_max_length)", &max_model_len);
  ap.option("--log-level", "", "", &log_level);
  ap.option("--temperature", "", "temperature of requests that omit it (default: generation_config.json, else 1)",
            &temperature);
  ap.option("--top-p", "", "top_p of requests that omit it (default: generation_config.json, else 1)", &top_p);
  ap.option("--top-k", "", "top_k of requests that omit it, 0 = off (default: generation_config.json, else 0)",
            &top_k);
  ap.option("--repetition-penalty", "", "default repetition_penalty in (0, 2] (1.0 = off)", &repetition_penalty);
  ap.option("--frequency-penalty", "", "default OpenAI frequency_penalty in [-2, 2] (0.0 = off)", &frequency_penalty);
  ap.option("--presence-penalty", "", "default OpenAI presence_penalty in [-2, 2] (0.0 = off)", &presence_penalty);
  ap.option("--dry-multiplier", "", "default DRY sequence anti-repetition multiplier in [0, 10] (0.0 = off)",
            &dry_multiplier);
  ap.option("--dry-base", "", "default DRY exponential base in [1, 4] (default 1.75)", &dry_base);
  ap.option("--dry-allowed-length", "", "default DRY allowed repeat length >= 1 (default 2)", &dry_allowed_length);
  ap.flag("--no-repeat-guard", "disable automatic repetition-loop detection, DRY escape, and hard-stop failsafe",
          &no_repeat_guard);
  ap.parse(argc, argv);
  if (image_max_tokens < 1 || image_max_tokens > ingine::image::MAX_TOKENS || max_images < 0 || max_image_tokens < 0) {
    std::cerr << "ingine-serve: error: --image-max-tokens must be in [1, " << ingine::image::MAX_TOKENS
              << "] and --max-images, --max-image-tokens at least 0\n";
    return 2;
  }
  if (temperature > 2 || top_p == 0 || top_p > 1) {
    std::cerr << "ingine-serve: error: --temperature must be in [0, 2] and --top-p in (0, 1]\n";
    return 2;
  }
  if (repetition_penalty <= 0 || repetition_penalty > 2 || frequency_penalty < -2 || frequency_penalty > 2 ||
      presence_penalty < -2 || presence_penalty > 2 || dry_multiplier < 0 || dry_multiplier > 10 || dry_base < 1 ||
      dry_base > 4 || dry_allowed_length < 1 || dry_allowed_length > 64) {
    std::cerr << "ingine-serve: error: invalid penalty or DRY default parameter range\n";
    return 2;
  }

  auto& log = ingine::engine::server_log();
  if (!ingine::engine::set_log_level(log_level)) {
    std::cerr << "ingine-serve: error: unknown level: '" << log_level << "'\n";
    return 2;
  }
  std::signal(SIGPIPE, SIG_IGN);

  try {
    const ingine::text::ChatFormat fmt = ingine::text::ChatFormat::load(model_dir);
    std::unique_ptr<ingine::model::Generator> generator;
    if (fake) {
      generator = std::make_unique<ingine::engine::FakeGenerator>(
          fmt.tokenizer(), "Inkling-2-Mini-fake", tokenizer_max_length(model_dir), ingine::engine::FakeGenerator::Responder{},
          fake_delay, start_unloaded);
    } else {
#ifdef INGINE_WITH_MODEL
      ingine::model::RuntimeOptions options;
      options.model_dir = model_dir;
      options.ablation = ablation;
      options.es_weights = es_weights;
      options.loop_passes = loop_passes;
      options.max_ctx = max_ctx;
      options.prefill_chunk = prefill_chunk;
      options.draft_ctx = draft_ctx;
      options.dense_fp8 = dense_fp8;
      options.kv_fp8 = kv_fp8;
      options.kv_tq4 = kv_tq4;
      options.kv_loopdelta = kv_loopdelta;
      options.kv_sidecar = kv_sidecar;
      options.embed_cpu = embed_cpu;
      options.experts_fp4 = experts_fp4;
      options.experts_quant = experts_quant;
      options.spec = spec;
      options.spec_tree = spec_tree;
      options.spec_threshold = float(spec_threshold);
      options.park_mb = park_mb;
      options.vision = !no_vision;
      options.tap_socket = tap_socket;
      options.steering = steering;
      options.steering_strength = float(steering_strength);
      options.audio_adapter = audio_adapter;
      options.audio_encoder = audio_encoder;
      options.start_unloaded = start_unloaded;
      generator = ingine::model::make_generator(options);
#else
      log.critical("--engine: this ingine-serve was built without ingine_model (src/model)");
      return 1;
#endif
    }

    ingine::serve::ServerOptions server_options;
    server_options.max_queue = max_queue;
    server_options.max_model_len = max_model_len;
    server_options.model_id = model_id;
    server_options.sampling = generation_defaults(model_dir);
    if (temperature >= 0) server_options.sampling.temperature = float(temperature);
    if (top_p >= 0) server_options.sampling.top_p = float(top_p);
    if (top_k >= 0) server_options.sampling.top_k = top_k;
    server_options.sampling.repetition_penalty = float(repetition_penalty);
    server_options.sampling.frequency_penalty = float(frequency_penalty);
    server_options.sampling.presence_penalty = float(presence_penalty);
    server_options.sampling.dry_multiplier = float(dry_multiplier);
    server_options.sampling.dry_base = float(dry_base);
    server_options.sampling.dry_allowed_length = dry_allowed_length;
    server_options.sampling.repeat_guard = !no_repeat_guard;
    server_options.images.enabled = !no_vision;
    server_options.images.limits.max_tokens = image_max_tokens;
    server_options.images.max_images = max_images;
    server_options.images.max_total_tokens = max_image_tokens;
    server_options.auto_load = auto_load;
    log.info("default sampling: temperature {} top_p {} top_k {} rep_pen {} dry {} repeat_guard {}",
             server_options.sampling.temperature, server_options.sampling.top_p, server_options.sampling.top_k,
             server_options.sampling.repetition_penalty, server_options.sampling.dry_multiplier,
             server_options.sampling.repeat_guard ? "on" : "off");
    ingine::serve::ChatServer server(*generator, fmt, server_options);
    if (!server.bind(host, port)) {
      log.critical("cannot bind {}:{}", host, port);
      return 1;
    }

    if (::pipe(g_stop_pipe) != 0) throw std::runtime_error("pipe() failed");
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    log.info("image input: {}", !no_vision && generator->supports_images()
                                    ? fmt::format("on (at most {} tokens per image, {} images and {} image tokens per request)",
                                                  image_max_tokens, max_images, max_image_tokens)
                                    : std::string("off"));
    if (!tap_socket.empty()) log.info("tap stream: {}", tap_socket);
    if (start_unloaded) {
      log.info("model state: unloaded (0 B VRAM; POST /v1/load or pass \"load\": true to summon{})",
               auto_load ? "; --auto-load enabled" : "");
    }
    log.info("serving {} on http://{}:{}/v1", server.model_id(), host, server.port());
    bool listened = true;
    std::thread listener([&] {
      listened = server.listen();
      handle_signal(0);  // the accept loop ended on its own: wake the main thread
    });
    char c;
    while (::read(g_stop_pipe[0], &c, 1) < 0 && errno == EINTR) {
    }
    server.stop();
    listener.join();
    if (!listened) {
      log.critical("listen failed on {}:{}", host, server.port());
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    log.critical("{}", e.what());
    return 1;
  }
}
