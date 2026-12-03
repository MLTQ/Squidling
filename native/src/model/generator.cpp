// The Generator (engine.Engine): one resident model, one request at a time. Prefill runs in chunks through
// the Prefiller; plain decoding replays the width-1 graph per token, pipelined (each step's input token
// stays on the device, the host launches the next step before it reads the current token); with
// options.spec the speculative loop (SpecLoop) drafts with DSpark and verifies with the width-2/4/8 graphs.
// A prompt that extends the tokens already in the state only prefills the new suffix; any other prompt
// starts from an empty state.
#include "ingine/generator.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"
#include "kernels/head/head.h"
#include "kernels/sidecar/sidecar.h"
#include "model/drafter.h"
#include "model/es_engine.h"
#include "model/fp_solve.h"
#include "model/modality_bus.h"
#include "model/model_kernels.h"
#include "model/prefill.h"
#include "model/repeat_guard.h"
#include "model/runtime.h"
#include "model/spec.h"
#include "model/tap_stream.h"
#include "model/vision.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace ingine::model {
namespace {

namespace head = kernels::head;

double seconds_since(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

inline float lex_bf16_to_f32(std::uint16_t b) {
  const std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

inline std::uint16_t lex_f32_to_bf16(float f) {
  std::uint32_t w;
  std::memcpy(&w, &f, 4);
  if ((w & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((w >> 16) | 0x40);
  return std::uint16_t((w + 0x7fffu + ((w >> 16) & 1u)) >> 16);
}

constexpr std::int32_t kCotEndMsgId = 200010;  // <|end_message|>
constexpr std::int32_t kCotThinkId = 200008;   // <|content_thinking|>
constexpr std::int32_t kCotTextId = 200004;    // <|content_text|>

const RuntimeOptions& without_spec(const RuntimeOptions& options) {
  if (options.spec) throw std::invalid_argument("make_generator over given weights: spec needs the model directory");
  return options;
}

class EngineGenerator final : public Generator {
 public:
  explicit EngineGenerator(const RuntimeOptions& options)
      : EngineGenerator(options, std::make_unique<Runtime>(options)) {}
  EngineGenerator(const RuntimeOptions& options, Weights weights, Ablation ablation)
      : EngineGenerator(without_spec(options),
                        std::make_unique<Runtime>(options, std::move(weights), std::move(ablation))) {}

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override { return options_.max_ctx; }

  bool supports_images() const override { return vision_ != nullptr; }
  bool supports_bus() const override { return true; }

  std::vector<std::uint8_t> make_bus_test_wav(std::string_view preset) const override {
    return encode_wav_16k(synthesize_test_clip(preset));
  }

  std::string default_bus_encoder_path() const override { return discover_default_whisper_path(); }

  std::vector<std::pair<std::string, std::vector<float>>> make_bus_builtin_corpus(int seed = 42) const override {
    auto items = synthesize_acoustic_corpus(seed);
    std::vector<std::pair<std::string, std::vector<float>>> out;
    out.reserve(items.size());
    for (auto& it : items) out.emplace_back(std::move(it.text), std::move(it.pcm16k));
    return out;
  }

  BusAdapterInfo set_bus_adapter(const std::string& adapter_path, const std::string& encoder_path = {}) override {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(bus_mutex_);
    BusAdapterInfo info;
    if (adapter_path.empty()) {
      bus_adapter_.reset();
      if (encoder_path.empty()) bus_encoder_.reset();
      info.loaded = false;
      info.encoder_loaded = bus_encoder_ != nullptr;
      if (bus_encoder_) info.encoder_path = bus_encoder_->path();
      info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return info;
    }
    try {
      RidgeAdapter loaded = load_ridge_adapter(adapter_path);
      std::string enc = !encoder_path.empty() ? encoder_path : loaded.info.encoder_path;
      if (enc.empty() || !std::filesystem::exists(enc)) enc = discover_default_whisper_path();
      if (!enc.empty()) {
        if (!bus_encoder_ || bus_encoder_->path() != enc) {
          const int pref = sidecar_device() >= 0 ? sidecar_device() : -1;
          bus_encoder_ = std::make_unique<WhisperEncoder>(enc, pref);
        }
        loaded.info.encoder_path = bus_encoder_->path();
        loaded.info.encoder_loaded = true;
      } else {
        loaded.info.encoder_loaded = (bus_encoder_ != nullptr);
      }
      loaded.info.load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      info = loaded.info;
      bus_adapter_ = std::make_unique<RidgeAdapter>(std::move(loaded));
      return info;
    } catch (const std::exception& e) {
      info.loaded = false;
      info.error = e.what();
      return info;
    }
  }

  BusAdapterInfo get_bus_adapter() const override {
    std::lock_guard<std::mutex> lk(bus_mutex_);
    if (bus_adapter_) {
      BusAdapterInfo info = bus_adapter_->info;
      info.encoder_loaded = bus_encoder_ != nullptr;
      if (bus_encoder_) info.encoder_path = bus_encoder_->path();
      return info;
    }
    BusAdapterInfo info;
    info.encoder_loaded = bus_encoder_ != nullptr;
    if (bus_encoder_) info.encoder_path = bus_encoder_->path();
    else info.encoder_path = discover_default_whisper_path();
    return info;
  }

  BusAudioEncodeResult encode_bus_audio(std::span<const float> pcm16k, int chunks = 1, bool placebo = false) override {
    const auto t0 = std::chrono::steady_clock::now();
    BusAudioEncodeResult res;
    res.chunks = std::clamp(chunks, 1, 8);
    res.placebo = placebo;
    res.duration_sec = double(pcm16k.size()) / 16000.0;
    if (pcm16k.empty()) {
      res.error = "audio buffer is empty";
      return res;
    }
    std::lock_guard<std::mutex> lk(bus_mutex_);
    if (!bus_adapter_) {
      res.error = "no L5 audio Ridge adapter loaded (POST /v1/bus/adapter or fit one first)";
      return res;
    }
    if (!bus_encoder_) {
      std::string enc = bus_adapter_->info.encoder_path;
      if (enc.empty() || !std::filesystem::exists(enc)) enc = discover_default_whisper_path();
      if (enc.empty()) {
        res.error = "no Whisper safetensors encoder found on disk";
        return res;
      }
      const int pref = sidecar_device() >= 0 ? sidecar_device() : -1;
      bus_encoder_ = std::make_unique<WhisperEncoder>(enc, pref);
    }
    try {
      const int slots = bus_adapter_->info.slots;
      const int d_in = bus_encoder_->d_model();
      if (d_in != bus_adapter_->info.d_in) {
        res.error = "encoder dim (" + std::to_string(d_in) + ") != adapter d_in (" +
                    std::to_string(bus_adapter_->info.d_in) + ")";
        return res;
      }
      std::vector<float> all_x;
      all_x.reserve(std::size_t(res.chunks) * slots * d_in);
      for (int c = 0; c < res.chunks; ++c) {
        const std::size_t s0 = (std::size_t(c) * pcm16k.size()) / std::size_t(res.chunks);
        const std::size_t s1 = std::max(s0 + 1, ((std::size_t(c + 1) * pcm16k.size()) / std::size_t(res.chunks)));
        const std::size_t len = std::min(pcm16k.size() - s0, s1 - s0);
        auto x_chunk = bus_encoder_->encode_slots(pcm16k.subspan(s0, len), slots);
        all_x.insert(all_x.end(), x_chunk.begin(), x_chunk.end());
      }
      const int total_slots = res.chunks * slots;
      float rms = 0.0f;
      auto bf16 = bus_adapter_->project_bf16(all_x, total_slots, placebo, &rms);
      res.patch.pos = 0;
      res.patch.count = total_slots;
      res.patch.layer = bus_adapter_->info.layer;
      res.patch.point = bus_adapter_->info.point;
      res.patch.bf16 = std::make_shared<std::vector<std::uint16_t>>(std::move(bf16));
      res.l5_rms = rms;
      res.ok = true;
      res.encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    } catch (const std::exception& e) {
      res.error = e.what();
      return res;
    }
  }

  BusAudioEncodeResult encode_bus_audio_bytes(std::span<const std::uint8_t> bytes, std::string_view format,
                                              int chunks = 1, bool placebo = false) override {
    std::string err;
    std::vector<float> pcm = decode_audio_16k(bytes, format, err);
    if (pcm.empty()) {
      BusAudioEncodeResult r;
      r.error = err.empty() ? "failed to decode audio bytes" : err;
      return r;
    }
    return encode_bus_audio(pcm, chunks, placebo);
  }

  BusCaptureResult capture_bus(const BusCaptureRequest& req) override {
    const auto t0 = std::chrono::steady_clock::now();
    BusCaptureResult res;
    res.layer = req.layer;
    res.point = req.point;
    res.hidden = HIDDEN;
    if (req.prompt_ids.empty()) {
      res.error = "capture_bus: prompt_ids is empty";
      return res;
    }
    const int target_layer = (req.point == PatchPoint::PostLayer) ? (req.layer + 1) : req.layer;
    if (target_layer < 0 || target_layer >= LAYERS) {
      res.error = "capture_bus: layer/point out of range (valid: layer 0..23 pre, 0..22 post)";
      return res;
    }
    std::vector<int> positions = req.positions;
    if (positions.empty()) {
      positions.resize(req.prompt_ids.size());
      for (std::size_t i = 0; i < positions.size(); ++i) positions[i] = int(i);
    }
    for (int p : positions) {
      if (p < 0 || p >= int(req.prompt_ids.size())) {
        res.error = "capture_bus: position out of range";
        return res;
      }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();
    forget_state();
    parked_.clear();

    try {
      State& st = rt_.state();
      const cudaStream_t s = rt_.stream();
      reset_state(st, s);
      st.length = 0;

      // Upload any patches attached to this capture request (supports oracle logit-margin probes!).
      std::vector<DeviceBuffer> patch_bufs;
      patch_bufs.reserve(req.patches.size());
      for (const PromptPatch& pp : req.patches) {
        if (!pp.bf16 || pp.count < 1 || pp.bf16->size() != std::size_t(pp.count) * HIDDEN) {
          throw std::invalid_argument("capture_bus: invalid patch payload");
        }
        DeviceBuffer buf(pp.bf16->size() * sizeof(std::uint16_t));
        buf.copy_from_host(pp.bf16->data(), buf.bytes);
        patch_bufs.push_back(std::move(buf));
      }

      std::vector<float> all_captured(req.prompt_ids.size() * HIDDEN, 0.0f);
      std::size_t cur_chunk_start = 0;
      PrefillHook hook;
      hook.on_layer_in = [&](int /*visit*/, int l, int p, const float* hid, int T, int H, cudaStream_t stream) {
        if (l == target_layer && p == 0) {
          CUDA_CHECK(cudaMemcpyAsync(all_captured.data() + cur_chunk_start * std::size_t(H), hid,
                                     std::size_t(T) * std::size_t(H) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
      };

      const std::size_t chunk = std::size_t(options_.prefill_chunk);
      std::vector<LayerPatch> chunk_patches;
      for (std::size_t pos = 0; pos < req.prompt_ids.size(); pos += chunk) {
        cur_chunk_start = pos;
        const int T = int(std::min(chunk, req.prompt_ids.size() - pos));
        chunk_patches.clear();
        for (std::size_t pi = 0; pi < req.patches.size(); ++pi) {
          const PromptPatch& pp = req.patches[pi];
          const std::int64_t first = std::max<std::int64_t>(pp.pos, std::int64_t(pos));
          const std::int64_t last = std::min<std::int64_t>(std::int64_t(pp.pos) + pp.count, std::int64_t(pos) + T);
          if (first < last) {
            chunk_patches.push_back(LayerPatch{
                pp.layer, static_cast<int>(pp.point), int(first - std::int64_t(pos)), int(last - first),
                static_cast<const __nv_bfloat16*>(patch_bufs[pi].p) + std::size_t(first - pp.pos) * HIDDEN});
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, req.prompt_ids.data() + pos,
                                   std::size_t(T) * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
        prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(pos),
                       static_cast<float*>(logits_.p), nullptr, {}, &hook, chunk_patches);
      }

      std::vector<float> host_logits;
      if (!req.logit_ids.empty() || true) {
        host_logits.resize(UNPADDED_VOCAB);
        CUDA_CHECK(cudaMemcpyAsync(host_logits.data(), logits_.p, std::size_t(UNPADDED_VOCAB) * sizeof(float),
                                   cudaMemcpyDeviceToHost, s));
      }
      CUDA_CHECK(cudaStreamSynchronize(s));
      forget_state();

      res.rows = int(positions.size());
      res.bf16.resize(std::size_t(res.rows) * HIDDEN);
      for (std::size_t i = 0; i < positions.size(); ++i) {
        const float* src = all_captured.data() + std::size_t(positions[i]) * HIDDEN;
        std::uint16_t* dst = res.bf16.data() + i * HIDDEN;
        for (int h = 0; h < HIDDEN; ++h) dst[h] = lex_f32_to_bf16(src[h]);
      }

      res.logit_values.reserve(req.logit_ids.size());
      for (std::int32_t id : req.logit_ids) {
        res.logit_values.push_back((id >= 0 && id < UNPADDED_VOCAB) ? host_logits[std::size_t(id)] : 0.0f);
      }
      // Top-8 next tokens
      std::array<std::pair<float, std::int32_t>, 8> top;
      top.fill({-1e30f, -1});
      for (std::int32_t id = 0; id < UNPADDED_VOCAB; ++id) {
        const float v = host_logits[std::size_t(id)];
        if (v > top[7].first) {
          top[7] = {v, id};
          for (int k = 7; k > 0 && top[k].first > top[k - 1].first; --k) std::swap(top[k], top[k - 1]);
        }
      }
      for (const auto& [v, id] : top) {
        if (id >= 0) {
          res.top_ids.push_back(id);
          res.top_logits.push_back(v);
        }
      }
      res.ok = true;
      res.capture_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    } catch (const std::exception& e) {
      forget_state();
      res.error = e.what();
      return res;
    }
  }

  BusFitResult fit_bus_adapter(const BusFitRequest& req) override {
    const auto t0 = std::chrono::steady_clock::now();
    BusFitResult res;
    res.layer = req.layer;
    res.point = req.point;
    res.slots = std::max(1, req.slots);
    res.label = req.label.empty() ? "whisper_l5_bus" : req.label;
    res.adapter_path = req.out_path.empty() ? ("adapters/" + res.label + ".safetensors") : req.out_path;
    if (req.samples.size() < 4) {
      res.error = "fit_bus_adapter requires at least 4 paired samples";
      return res;
    }

    try {
      std::string enc = req.encoder_path;
      if (enc.empty() || !std::filesystem::exists(enc)) enc = discover_default_whisper_path();
      if (enc.empty()) {
        res.error = "no Whisper model.safetensors found (cache openai/whisper-small.en or specify encoder_path)";
        return res;
      }
      res.encoder_path = enc;

      // Ensure encoder is loaded
      int d_in = 0;
      {
        std::lock_guard<std::mutex> lk(bus_mutex_);
        if (!bus_encoder_ || bus_encoder_->path() != enc) {
          const int pref = sidecar_device() >= 0 ? sidecar_device() : -1;
          bus_encoder_ = std::make_unique<WhisperEncoder>(enc, pref);
        }
        d_in = bus_encoder_->d_model();
      }

      const int n_clips = int(req.samples.size());
      const int K = res.slots;
      std::vector<float> X_all;
      std::vector<float> Y_all;
      X_all.reserve(std::size_t(n_clips) * K * d_in);
      Y_all.reserve(std::size_t(n_clips) * K * HIDDEN);

      double enc_ms = 0.0;
      double cap_ms = 0.0;
      for (const BusFitSample& s : req.samples) {
        // 1) Audio -> frozen Whisper encoder -> [K, d_in]
        const auto te0 = std::chrono::steady_clock::now();
        std::vector<float> pcm;
        if (!s.pcm16k.empty()) {
          pcm = s.pcm16k;
        } else if (!s.audio_path.empty()) {
          std::ifstream f(s.audio_path, std::ios::binary);
          if (!f) throw std::runtime_error("cannot read audio file: " + s.audio_path);
          std::vector<std::uint8_t> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
          std::string derr;
          pcm = decode_audio_16k(raw, "", derr);
          if (pcm.empty()) throw std::runtime_error(s.audio_path + ": " + derr);
        } else {
          throw std::invalid_argument("fit sample has neither pcm16k nor audio_path");
        }
        std::vector<float> x_slots;
        {
          std::lock_guard<std::mutex> lk(bus_mutex_);
          x_slots = bus_encoder_->encode_slots(pcm, K);
        }
        enc_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
        X_all.insert(X_all.end(), x_slots.begin(), x_slots.end());

        // 2) Text prompt -> exact L5 target states -> adaptive pool span [span_begin, span_end) into [K, 2304]
        const auto tc0 = std::chrono::steady_clock::now();
        BusCaptureRequest creq;
        creq.prompt_ids = s.prompt_ids;
        creq.layer = req.layer;
        creq.point = req.point;
        const int sb = std::clamp(s.span_begin, 0, int(s.prompt_ids.size()) - 1);
        const int se = std::clamp(s.span_end > sb ? s.span_end : int(s.prompt_ids.size()), sb + 1,
                                  int(s.prompt_ids.size()));
        creq.positions.reserve(std::size_t(se - sb));
        for (int p = sb; p < se; ++p) creq.positions.push_back(p);
        BusCaptureResult cres = capture_bus(creq);
        if (!cres.ok) throw std::runtime_error("L5 capture failed: " + cres.error);
        cap_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

        const int span_len = cres.rows;
        std::vector<float> y_slots(std::size_t(K) * HIDDEN, 0.0f);
        for (int k = 0; k < K; ++k) {
          const int r0 = (k * span_len) / K;
          const int r1 = std::max(r0 + 1, ((k + 1) * span_len) / K);
          const float inv = 1.0f / float(r1 - r0);
          float* dst = y_slots.data() + std::size_t(k) * HIDDEN;
          for (int r = r0; r < r1; ++r) {
            const std::uint16_t* src = cres.bf16.data() + std::size_t(r) * HIDDEN;
            for (int h = 0; h < HIDDEN; ++h) dst[h] += lex_bf16_to_f32(src[h]);
          }
          for (int h = 0; h < HIDDEN; ++h) dst[h] *= inv;
        }
        Y_all.insert(Y_all.end(), y_slots.begin(), y_slots.end());
      }

      auto fit = fit_and_save_ridge_adapter(X_all, Y_all, n_clips, K, d_in, req.layer, req.point, req.ridge_alpha,
                                            res.label, enc, res.adapter_path);
      if (req.auto_load) {
        std::lock_guard<std::mutex> lk(bus_mutex_);
        fit.adapter.info.encoder_loaded = (bus_encoder_ != nullptr);
        bus_adapter_ = std::make_unique<RidgeAdapter>(std::move(fit.adapter));
      }
      res.ok = true;
      res.n_train = fit.n_train;
      res.n_val = fit.n_val;
      res.ridge_alpha = fit.alpha;
      res.val_cos = fit.val_cos;
      res.val_r2 = fit.val_r2;
      res.encode_ms = enc_ms;
      res.capture_ms = cap_ms;
      res.solve_ms = fit.solve_ms;
      res.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    } catch (const std::exception& e) {
      res.error = e.what();
      return res;
    }
  }

  Runtime& runtime() { return rt_; }
  int device() const { return device_; }
  int sidecar_device() const { return rt_.state().sidecar ? rt_.state().sidecar->sidecar_device() : -1; }

  void invalidate_state() {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
  }

  void set_loop_passes(int passes) {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    if (passes == rt_.loop_passes()) return;
    rt_.set_loop_passes(passes);
    if (spec_) spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
  }

  int loop_passes() const { return rt_.loop_passes(); }

  void set_steering(const SteeringConfig& cfg) override {
    std::vector<float> bias(std::size_t(MAX_VISITS) * HIDDEN, 0.0f);
    std::vector<float> gain(std::size_t(MAX_VISITS) * HIDDEN, 0.0f);
    bool any_nonzero = false;

    const LoopPlan& rt_plan = rt_.state().plan;
    const int rt_nv = rt_plan.num_visits;
    constexpr int kLoopLen = LOOP_END - LOOP_START;

    for (const auto& spec : cfg.layers) {
      if (spec.path.empty() || std::abs(spec.strength) < 1e-6f) continue;
      SafetensorsFile sf(spec.path);
      const bool use_bias = (spec.mode == "both" || spec.mode == "bias");
      const bool use_neurons = (spec.mode == "both" || spec.mode == "neurons");
      const int v_lo = std::max(0, spec.visit_min);
      const int v_hi = std::min(rt_nv - 1, spec.visit_max);

      // Detect calibrated loop_passes from safetensors metadata (default 3) so 3-pass vectors
      // automatically align prelude, loop passes (mirroring final pass onto pass 4/5), and postlude
      // onto any active runtime loop-pass count without leaving pass 4+ or postlude unsteered!
      int file_passes = PASSES;
      if (auto it = sf.metadata().find("loop_passes"); it != sf.metadata().end()) {
        try {
          const int parsed = std::stoi(it->second);
          if (parsed >= 1 && parsed <= MAX_PASSES) file_passes = parsed;
        } catch (...) {
        }
      }
      // Preserve total loop-pass residual energy when expanding a 3P vector onto 4P/5P:
      // scale all loop visits by sqrt(file_passes / rt_passes) (~0.866x on 4P) and gently damp
      // late postlude visits (0.65x when rt_passes > file_passes) so Pass 4+ stays expressive
      // without destabilizing logits or arithmetic/JSON integrity.
      const float extra_pass_ratio =
          (rt_plan.num_passes > file_passes)
              ? std::sqrt(float(file_passes) / float(rt_plan.num_passes)) * 0.88f
              : 1.0f;
      const float postlude_ratio = (rt_plan.num_passes > file_passes) ? 0.65f : 1.0f;
      auto map_visit = [&](int rt_v, float& pass_scale) -> int {
        pass_scale = 1.0f;
        const Visit& vis = rt_plan.visits[rt_v];
        if (vis.layer < LOOP_START) return vis.layer;
        if (vis.layer < LOOP_END) {
          const int src_p = vis.pass < file_passes ? vis.pass : (file_passes - 1);
          pass_scale = extra_pass_ratio;
          return LOOP_START + src_p * kLoopLen + (vis.layer - LOOP_START);
        }
        pass_scale = postlude_ratio;
        return LOOP_START + file_passes * kLoopLen + (vis.layer - LOOP_END);
      };

      std::vector<float> file_bias;
      int bias_visits = 0;
      if (const auto* t = sf.find("steer.bias")) {
        if (t->shape.size() == 2 && t->shape[1] == HIDDEN && t->dtype == "F32") {
          bias_visits = std::min(MAX_VISITS, int(t->shape[0]));
          file_bias.resize(std::size_t(t->shape[0]) * HIDDEN);
          sf.read(*t, file_bias.data());
        }
      }

      std::vector<float> file_d;
      int d_visits = 0;
      if (const auto* t = sf.find("steer.cohen_d")) {
        if (t->shape.size() == 2 && t->shape[1] == HIDDEN && t->dtype == "F32") {
          d_visits = std::min(MAX_VISITS, int(t->shape[0]));
          file_d.resize(std::size_t(t->shape[0]) * HIDDEN);
          sf.read(*t, file_d.data());
        }
      }

      if (use_bias && !file_bias.empty()) {
        for (int v = v_lo; v <= v_hi; ++v) {
          float ps = 1.0f;
          const int src_v = map_visit(v, ps);
          if (src_v < 0 || src_v >= bias_visits) continue;
          const float scale = spec.strength * ps;
          for (int c = 0; c < HIDDEN; ++c) {
            const float val = scale * file_bias[std::size_t(src_v) * HIDDEN + c];
            if (val != 0.0f) {
              bias[std::size_t(v) * HIDDEN + c] += val;
              any_nonzero = true;
            }
          }
        }
      }

      if (use_neurons && !file_d.empty()) {
        struct Cand {
          float abs_d;
          float d;
          int v;
          int src_v;
          float ps;
          int c;
        };
        std::vector<Cand> cands;
        cands.reserve(std::size_t(std::max(0, v_hi - v_lo + 1)) * HIDDEN);
        for (int v = v_lo; v <= v_hi; ++v) {
          float ps = 1.0f;
          const int src_v = map_visit(v, ps);
          if (src_v < 0 || src_v >= d_visits) continue;
          for (int c = 0; c < HIDDEN; ++c) {
            const float dv = file_d[std::size_t(src_v) * HIDDEN + c];
            const float ad = std::abs(dv);
            if (ad > 0.25f) cands.push_back({ad, dv, v, src_v, ps, c});
          }
        }
        // Scale effective K proportionally when expanded onto 4P/5P so every pass retains full neuron density
        const int scaled_k = std::max(1, (spec.top_k * rt_plan.num_passes) / std::max(1, file_passes));
        const int k = std::max(1, std::min(scaled_k, int(cands.size())));
        if (k < int(cands.size())) {
          std::nth_element(cands.begin(), cands.begin() + k, cands.end(),
                           [](const Cand& a, const Cand& b) { return a.abs_d > b.abs_d; });
          cands.resize(k);
        }
        float max_d = 1e-6f;
        for (const auto& cd : cands) max_d = std::max(max_d, cd.abs_d);
        // When running in pure sparse "neurons" mode, rescale the selected top-K neurons' additive bias
        // to preserve causal subspace energy (clamped to 4.2x for stability) so modulating only the top
        // affect channels produces unmistakable causal leverage without touching unrelated neurons.
        float sparse_renorm = 1.0f;
        if (!use_bias && !file_bias.empty()) {
          double tot_sq = 0.0, sel_sq = 0.0;
          for (int v = v_lo; v <= v_hi; ++v) {
            float ps = 1.0f;
            const int src_v = map_visit(v, ps);
            if (src_v < 0 || src_v >= bias_visits) continue;
            for (int c = 0; c < HIDDEN; ++c) {
              const float bv = ps * file_bias[std::size_t(src_v) * HIDDEN + c];
              tot_sq += double(bv) * double(bv);
            }
          }
          for (const auto& cd : cands) {
            if (cd.src_v < bias_visits) {
              const float bv = cd.ps * file_bias[std::size_t(cd.src_v) * HIDDEN + cd.c];
              sel_sq += double(bv) * double(bv);
            }
          }
          if (sel_sq > 1e-12 && tot_sq > sel_sq) {
            sparse_renorm = float(std::min(4.0, std::sqrt(tot_sq / sel_sq)));
          }
        }
        for (const auto& cd : cands) {
          const std::size_t dst_off = std::size_t(cd.v) * HIDDEN + cd.c;
          const std::size_t src_off = std::size_t(cd.src_v) * HIDDEN + cd.c;
          const float norm_d = cd.abs_d / max_d;
          const float sgn = cd.d >= 0.0f ? 1.0f : -1.0f;
          // Targeted multiplicative neuron modulation (amplify positive affect neurons / suppress negative)
          gain[dst_off] += spec.strength * cd.ps * (use_bias ? 0.26f : 0.85f) * sgn * norm_d;
          // In pure "neurons" mode, also apply energy-compensated sparse shift ONLY on the top-K neurons!
          if (!use_bias && cd.src_v < bias_visits && !file_bias.empty()) {
            bias[dst_off] += spec.strength * cd.ps * sparse_renorm * file_bias[src_off];
          }
          any_nonzero = true;
        }
      }
    }

    // Clamp multiplicative gains to safe stability band [-0.85, +1.50]
    for (float& g : gain) g = std::max(-0.85f, std::min(1.50f, g));

    std::lock_guard<std::mutex> sl(steer_mutex_);
    steer_cfg_ = cfg;
    steer_bias_host_ = std::move(bias);
    steer_gain_host_ = std::move(gain);
    steer_active_host_ = any_nonzero ? 1 : 0;
    steer_dirty_ = true;
  }

  SteeringConfig get_steering() const override {
    std::lock_guard<std::mutex> sl(steer_mutex_);
    return steer_cfg_;
  }

  LexotomyStats set_lexotomy(const LexotomyConfig& cfg) override {
    {
      std::lock_guard<std::mutex> ll(lex_mutex_);
      lex_cfg_ = cfg;
      lex_dirty_ = true;
    }
    // If no generation is currently holding mutex_, apply immediately for sub-millisecond feedback.
    if (mutex_.try_lock()) {
      std::lock_guard<std::mutex> lk(mutex_, std::adopt_lock);
      CUDA_CHECK(cudaSetDevice(device_));
      sync_lexotomy_if_dirty();
      std::lock_guard<std::mutex> ll(lex_mutex_);
      return lex_stats_;
    }
    std::lock_guard<std::mutex> ll(lex_mutex_);
    LexotomyStats st = lex_stats_;
    st.pending = true;
    return st;
  }

  LexotomyConfig get_lexotomy() const override {
    std::lock_guard<std::mutex> ll(lex_mutex_);
    return lex_cfg_;
  }

  LexotomyStats get_lexotomy_stats() const override {
    std::lock_guard<std::mutex> ll(lex_mutex_);
    return lex_stats_;
  }

  void prefill_with_hook(std::span<const std::int32_t> ids, const PrefillHook* hook, int* out_chunk_pos = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    reset_state(st, s);
    st.length = 0;
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    for (std::size_t pos = 0; pos < ids.size(); pos += chunk) {
      const int T = int(std::min(chunk, ids.size() - pos));
      if (out_chunk_pos) *out_chunk_pos = int(pos);
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(pos),
                     static_cast<float*>(logits_.p), nullptr, {}, hook);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    forget_state();
  }

  // Runs Prefiller over `ids` (resetting state first) and invokes `on_chunk_taps(chunk_start, T, taps_ptr)`
  // for every chunk. `taps_ptr` is device bf16 [T, NUM_TAPS, HIDDEN].
  void prefill_with_taps(std::span<const std::int32_t> ids,
                         const std::function<void(int, int, const __nv_bfloat16*)>& on_chunk_taps) {
    std::lock_guard<std::mutex> lock(mutex_);
    CUDA_CHECK(cudaSetDevice(device_));
    forget_state();
    parked_.clear();
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    reset_state(st, s);
    st.length = 0;
    if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options_.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    for (std::size_t pos = 0; pos < ids.size(); pos += chunk) {
      const int T = int(std::min(chunk, ids.size() - pos));
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + pos, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, s));
      Tensor taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(pos),
                     static_cast<float*>(logits_.p), &taps, {});
      on_chunk_taps(int(pos), T, static_cast<const __nv_bfloat16*>(taps_.p));
    }
    forget_state();
  }

 private:
  EngineGenerator(const RuntimeOptions& options, std::unique_ptr<Runtime> runtime)
      : options_(options),
        runtime_(std::move(runtime)),
        rt_(*runtime_),
        prefiller_(rt_.weights(), rt_.ablation(), options.prefill_chunk, rt_.stream()),
        chunk_tokens_(std::size_t(options.prefill_chunk) * sizeof(std::int32_t)),
        logits_(std::size_t(UNPADDED_VOCAB) * sizeof(float)),
        token_(sizeof(std::int32_t)),
        pen_history_(1024 * sizeof(std::int32_t)),
        bias_ids_(1024 * sizeof(std::int32_t)),
        bias_vals_(1024 * sizeof(float)),
        host_token_(sizeof(std::int32_t)) {
    if (options.prefill_chunk < 1) throw std::invalid_argument("prefill_chunk must be positive");
    CUDA_CHECK(cudaGetDevice(&device_));
    if (options.spec) {
      const int dctx = std::min(options.max_ctx, std::max(16, options.draft_ctx));
      drafter_ = std::make_unique<Drafter>(options.model_dir, rt_.weights(), dctx, rt_.stream(),
                                           Drafter::SHORTLIST_ROWS, options.spec_tree);
      drafter_->capture();
      taps_ = DeviceBuffer(std::size_t(options.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
      spec_ = std::make_unique<SpecLoop>(rt_, *drafter_);
    }
    if (!options.tap_socket.empty()) {
      tap_streamer_ = std::make_unique<TapStreamer>(options.tap_socket);
      if (!taps_.p) taps_ = DeviceBuffer(std::size_t(options.prefill_chunk) * NUM_TAPS * HIDDEN * 2);
    }
    // checkpoint layout: target state | drafter context | last prompt logits
    checkpoint_drafter_ = carved(rt_.checkpoint_bytes());
    checkpoint_logits_ = checkpoint_drafter_ + (drafter_ ? carved(drafter_->checkpoint_bytes()) : 0);
    checkpoint_ = DeviceBuffer(checkpoint_logits_ + logits_.bytes);
    // the vision tower's weights are resident: loaded before the park budget below is measured
    if (options.vision) vision_ = std::make_unique<VisionEncoder>(options.model_dir, rt_.stream());
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    if (options.park_mb < 0) {  // leave room for the workspaces a long prefill adds later
      std::size_t free = 0, total = 0;
      CUDA_CHECK(cudaMemGetInfo(&free, &total));
      park_budget_ = std::min<std::size_t>(3072, std::max<std::size_t>(free >> 20, 4096) - 4096) << 20;
    } else {
      park_budget_ = std::size_t(options.park_mb) << 20;
    }
    if (!options.steering.empty() && std::abs(options.steering_strength) > 1e-6f) {
      SteeringConfig sc;
      SteeringLayerSpec sp;
      sp.path = options.steering.string();
      sp.strength = options.steering_strength;
      sc.layers.push_back(std::move(sp));
      set_steering(sc);
      sync_steering_if_dirty();
    }
    if (!options.audio_adapter.empty()) {
      set_bus_adapter(options.audio_adapter.string(), options.audio_encoder.string());
    }
    // parked conversations are best-effort: a device allocation that fails releases them and retries
    release_hook_ = add_release_hook([this] { return release_parked(); });
  }

 public:
  GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const Prompt& full_prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    const std::span<const std::int32_t> prompt = full_prompt.ids;
    if (prompt.empty()) throw std::invalid_argument("prompt is empty");
    const int n = int(prompt.size());
    const int image_tokens = check_images(full_prompt);
    if (!sampling.forced.empty()) max_new_tokens = std::min(max_new_tokens, int(sampling.forced.size()));
    // a verify call writes up to max(verify widths) positions
    const int reserve = drafter_ ? *std::max_element(rt_.verify_widths().begin(), rt_.verify_widths().end()) : 0;
    if (n + std::int64_t(max_new_tokens) + reserve > options_.max_ctx) {
      max_new_tokens = options_.max_ctx - n - reserve;
      if (max_new_tokens <= 0)
        throw std::invalid_argument("prompt of " + std::to_string(n) + " tokens does not fit max_ctx " +
                                    std::to_string(options_.max_ctx));
    }
    GenerateStats stats;
    head::SamplerRng rng;
    rng.seed = sampling.seed ? *sampling.seed : (std::uint64_t(std::random_device{}()) << 32) ^ std::random_device{}();
    std::lock_guard<std::mutex> lock(mutex_);
    // Scheduler calls generate() on a worker thread whose default CUDA device is 0 (which may be the sidecar GPU
    // when CUDA_DEVICE_ORDER=PCI_BUS_ID). Always bind the thread to the primary GPU where Runtime lives!
    CUDA_CHECK(cudaSetDevice(device_));
    sync_steering_if_dirty();
    sync_lexotomy_if_dirty();

    auto t = std::chrono::steady_clock::now();
    try {
      if (tap_streamer_ && !prompt.empty()) {
        const std::size_t tail = prompt.size() > 64 ? 64 : prompt.size();
        tap_streamer_->emit_tokens(TapPhase::Prefill, n, prompt.subspan(prompt.size() - tail, tail));
      }
      prefill(prompt, full_prompt.images, full_prompt.patches, stats);
      stats.prompt_tokens = n;
      stats.image_tokens = image_tokens;
      std::function<bool(std::span<const std::int32_t>)> tap_on_tokens =
          tap_streamer_
              ? std::function<bool(std::span<const std::int32_t>)>([&](std::span<const std::int32_t> toks) {
                  if (!toks.empty()) tap_streamer_->emit_tokens(TapPhase::Decode, int(tokens_in_state_.size()), toks);
                  return on_tokens(toks);
                })
              : on_tokens;
      const bool explicit_penalties =
          sampling.forced.empty() &&
          (sampling.repetition_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
           sampling.presence_penalty != 0.0f || sampling.dry_multiplier > 0.0f);
      if (explicit_penalties) {
        std::vector<std::int32_t> gen_tokens;
        decode_penalized(false, 0, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, t, gen_tokens, false);
      } else if (spec_) {
        std::int32_t token = sample(static_cast<const float*>(logits_.p), sampling, rng);
        if (!sampling.forced.empty()) token = sampling.forced[0];
        stats.prefill_seconds = seconds_since(t);
        t = std::chrono::steady_clock::now();
        if (max_new_tokens > 0) {
          drafter_->set_seed(rng.seed);
          SpecLoop::EscapeState escape;
          spec_->generate(token, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, tokens_in_state_,
                          tap_streamer_.get(), &escape);
          if (escape.triggered && stats.generated_tokens < max_new_tokens) {
            decode_penalized(true, escape.anchor, max_new_tokens - stats.generated_tokens, sampling, rng, stop_ids,
                             tap_on_tokens, stats, t, escape.generated, true);
          }
        }
      } else {
        decode(n, max_new_tokens, sampling, rng, stop_ids, tap_on_tokens, stats, t);
      }
      CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
      if (tap_streamer_) tap_streamer_->emit_idle(int(tokens_in_state_.size()));
    } catch (...) {
      forget_state();
      throw;
    }
    stats.decode_seconds = seconds_since(t);
    return stats;
  }

  ~EngineGenerator() override {
    cudaSetDevice(device_);
    remove_release_hook(release_hook_);
    // nothing queued may outlive the graphs and buffers of the members destroyed below
    if (rt_.stream()) cudaStreamSynchronize(rt_.stream());
  }

 private:
  // The images and latent patches of a prompt lie inside it, in order and without overlap, and together cover
  // exactly its negative ids. Returns the image token count.
  int check_images(const Prompt& prompt) const {
    if (!prompt.images.empty() && !vision_) {
      throw std::invalid_argument("the prompt has images but the vision tower is not loaded (RuntimeOptions::vision)");
    }
    const std::int64_t n = std::int64_t(prompt.ids.size());
    std::int64_t end = 0, img_tokens = 0, patch_tokens = 0;
    std::vector<std::pair<std::int64_t, std::int64_t>> spans;
    spans.reserve(prompt.images.size() + prompt.patches.size());
    for (const PromptImage& image : prompt.images) {
      if (!image.rgb || image.height < 1 || image.width < 1 ||
          image.rgb->size() != std::size_t(image.height) * std::size_t(image.width) * 3) {
        throw std::invalid_argument("a prompt image has no pixels or pixels of another size");
      }
      if (image.pos < end || std::int64_t(image.pos) + image.tokens() > n) {
        throw std::invalid_argument("the prompt's images overlap, are out of order or lie outside the prompt");
      }
      end = std::int64_t(image.pos) + image.tokens();
      img_tokens += image.tokens();
      spans.emplace_back(image.pos, end);
    }
    std::int64_t pend = 0;
    for (const PromptPatch& pp : prompt.patches) {
      if (!pp.bf16 || pp.count < 1 || pp.bf16->size() != std::size_t(pp.count) * HIDDEN) {
        throw std::invalid_argument("a prompt latent patch has invalid payload size");
      }
      if (pp.layer < 0 || pp.layer >= LAYERS ||
          (pp.point == PatchPoint::PostLayer && pp.layer >= LAYERS - 1)) {
        throw std::invalid_argument("a prompt latent patch targets an out-of-range layer");
      }
      if (pp.pos < pend || std::int64_t(pp.pos) + pp.count > n) {
        throw std::invalid_argument("the prompt's latent patches overlap, are out of order or lie outside the prompt");
      }
      pend = std::int64_t(pp.pos) + pp.count;
      patch_tokens += pp.count;
      spans.emplace_back(pp.pos, pend);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) {
      if (spans[i].first < spans[i - 1].second) {
        throw std::invalid_argument("prompt images and latent patches overlap");
      }
    }
    const std::int64_t negative = std::count_if(prompt.ids.begin(), prompt.ids.end(), [](std::int32_t id) { return id < 0; });
    bool covered = negative == (img_tokens + patch_tokens);
    for (const auto& [b, e] : spans) {
      for (std::int64_t p = b; covered && p < e; ++p) covered = prompt.ids[std::size_t(p)] < 0;
    }
    if (!covered) throw std::invalid_argument("negative token ids of the prompt are not exactly its image/latent tokens");
    return int(img_tokens);
  }

  // After a failure anywhere in a request the device state may be ahead of or behind tokens_in_state_ (a step
  // in flight, a partial prefill, a round between launch and bookkeeping): wait for the stream and forget
  // everything reusable, so the next request starts from an empty state.
  void forget_state() noexcept {
    cudaStreamSynchronize(rt_.stream());
    tokens_in_state_.clear();
    checkpoint_ids_.clear();
    if (drafter_) drafter_->reset();  // stream-ordered; CUDA failures abort (CUDA_CHECK)
  }

  // Plain decoding after the prefill of n tokens (logits in logits_): the token at position p is sampled on
  // the device, chain_advance makes it the width-1 step's input, and the step at p is launched before the
  // host reads that token, so the GPU never waits for the host. A step launched for a token that ends the
  // generation (stop token, cancel) is undone, leaving the state at tokens_in_state_. Sets prefill_seconds
  // (until the first token is known) and restarts `t` for the decode time.
  void decode(int n, int max_new_tokens, const Sampling& sampling, head::SamplerRng& rng,
              std::span<const std::int32_t> stop_ids,
              const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
              std::chrono::steady_clock::time_point& t) {
    const cudaStream_t stream = rt_.stream();
    const head::SamplingParams params{sampling.temperature, sampling.top_k, sampling.top_p};
    auto* sampled = static_cast<std::int32_t*>(token_.p);
    // forced replay: the forced tokens on the device; each sampled token is replaced by its forced one
    DeviceBuffer forced;
    if (!sampling.forced.empty()) {
      forced = DeviceBuffer(sampling.forced.size_bytes());
      CUDA_CHECK(cudaMemcpyAsync(forced.p, sampling.forced.data(), sampling.forced.size_bytes(),
                                 cudaMemcpyHostToDevice, stream));
    }
    // engine._sample of the logits into `sampled`, then the inputs of the step at `position`
    auto sample_for = [&](const float* logits, int position) {
      head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, params, rng, sampled, stream);
      if (forced.p)
        CUDA_CHECK(cudaMemcpyAsync(sampled, static_cast<const std::int32_t*>(forced.p) + (position - n),
                                   sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
      rt_.chain_advance(sampled, position);
    };
    // the step at `position` (its input token is on the device), then the next token
    auto launch = [&](int position) { sample_for(rt_.run_step(1), position + 1); };
    auto is_stop = [&](std::int32_t tok) { return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end(); };

    sample_for(static_cast<const float*>(logits_.p), n);
    if (max_new_tokens > 1) launch(n);
    std::int32_t token = rt_.chain_token(n);
    stats.prefill_seconds = seconds_since(t);
    t = std::chrono::steady_clock::now();
    std::vector<std::int32_t> gen_tokens;
    const bool watch_loops = sampling.repeat_guard && sampling.forced.empty();
    if (watch_loops) gen_tokens.reserve(std::size_t(std::min(max_new_tokens, 2048)));
    for (int i = 0; i < max_new_tokens; ++i) {
      // `token` is at position n + i; its step is in flight unless it is the budget's last token
      const bool last = i + 1 == max_new_tokens;
      stats.generated_tokens = i + 1;
      const std::int32_t out[1] = {token};
      const bool go_on = on_tokens(out);
      if (watch_loops) gen_tokens.push_back(token);
      if (last || is_stop(token) || !go_on) {
        if (!last) rt_.chain_undo(n + i);
        break;
      }
      if (watch_loops) {
        const CycleMatch cm = detect_trailing_cycle(gen_tokens);
        if (should_hard_stop(cm)) {
          std::fprintf(stderr, "repeat_guard: hard-stopping degenerate loop (period=%d, repeats=%d)\n", cm.period,
                       cm.repeats);
          rt_.chain_undo(n + i);
          break;
        }
        if (should_engage_escape(cm)) {
          std::fprintf(stderr, "repeat_guard: cycle detected in decode (period=%d, repeats=%d); engaging DRY escape\n",
                       cm.period, cm.repeats);
          rt_.chain_undo(n + i);
          decode_penalized(true, token, max_new_tokens - (i + 1), sampling, rng, stop_ids, on_tokens, stats, t,
                           gen_tokens, true);
          return;
        }
      }
      tokens_in_state_.push_back(token);
      if (i + 2 < max_new_tokens) launch(n + i + 1);
      const std::int32_t next_tok = rt_.chain_token(n + i + 1);
      if (tap_streamer_) {
        tap_streamer_->emit_device(rt_.buffers(1).taps.data, 0, nullptr, TapPhase::Decode, token, n + i);
      }
      token = next_tok;
    }
  }

  // Applies standard repetition/frequency/presence penalties and DRY/cycle-escape logit biases on GPU.
  void apply_penalties_and_dry(float* logits_dev, const Sampling& sampling,
                               const std::vector<std::int32_t>& gen_tokens, bool escape_mode) {
    if (gen_tokens.empty()) return;
    const cudaStream_t stream = rt_.stream();
    if (sampling.repetition_penalty != 1.0f || sampling.frequency_penalty != 0.0f ||
        sampling.presence_penalty != 0.0f) {
      const int win = std::min<int>({int(gen_tokens.size()), std::max(1, sampling.penalty_window), 1024});
      const std::int32_t* src = gen_tokens.data() + (gen_tokens.size() - std::size_t(win));
      CUDA_CHECK(cudaMemcpyAsync(pen_history_.p, src, std::size_t(win) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      head::apply_penalties(logits_dev, UNPADDED_VOCAB, static_cast<const std::int32_t*>(pen_history_.p), win,
                            sampling.repetition_penalty, sampling.frequency_penalty, sampling.presence_penalty,
                            stream);
    }
    if (sampling.dry_multiplier > 0.0f || escape_mode) {
      const LogitBiasList biases = compute_dry_biases(gen_tokens, sampling, escape_mode, 1024);
      if (!biases.ids.empty()) {
        const int count = int(biases.ids.size());
        CUDA_CHECK(cudaMemcpyAsync(bias_ids_.p, biases.ids.data(), std::size_t(count) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(bias_vals_.p, biases.vals.data(), std::size_t(count) * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        head::apply_logit_bias(logits_dev, UNPADDED_VOCAB, static_cast<const std::int32_t*>(bias_ids_.p),
                               static_cast<const float*>(bias_vals_.p), count, stream);
      }
    }
  }

  // Width-1 CUDA-graph decode with exact GPU repetition/frequency/presence/DRY penalties and loop-guard escape.
  // When `has_anchor` is true, resumes seamlessly after `SpecLoop` or pipelined `decode()` where `anchor` was
  // already emitted to `on_tokens` and `gen_tokens` but has not yet been fed into `rt_`.
  void decode_penalized(bool has_anchor, std::int32_t anchor, int remaining_tokens, const Sampling& sampling,
                        head::SamplerRng& rng, std::span<const std::int32_t> stop_ids,
                        const std::function<bool(std::span<const std::int32_t>)>& on_tokens, GenerateStats& stats,
                        std::chrono::steady_clock::time_point& t, std::vector<std::int32_t>& gen_tokens,
                        bool escape_mode) {
    if (remaining_tokens <= 0) return;
    auto is_stop = [&](std::int32_t tok) { return std::find(stop_ids.begin(), stop_ids.end(), tok) != stop_ids.end(); };
    std::int32_t cur = anchor;
    if (!has_anchor) {
      float* init_logits = static_cast<float*>(logits_.p);
      apply_penalties_and_dry(init_logits, sampling, gen_tokens, escape_mode);
      cur = sample(init_logits, sampling, rng);
      stats.prefill_seconds = seconds_since(t);
      t = std::chrono::steady_clock::now();
      stats.generated_tokens += 1;
      gen_tokens.push_back(cur);
      const std::int32_t out[1] = {cur};
      const bool go_on = on_tokens(out);
      --remaining_tokens;
      if (remaining_tokens <= 0 || is_stop(cur) || !go_on) return;
    }

    while (remaining_tokens > 0) {
      const int pos = int(tokens_in_state_.size());
      const std::int32_t in_tok[1] = {cur};
      rt_.set_inputs(in_tok, pos);
      (void)rt_.run_step(1);
      tokens_in_state_.push_back(cur);
      if (tap_streamer_) {
        tap_streamer_->emit_device(rt_.buffers(1).taps.data, 0, nullptr, TapPhase::Decode, cur, pos);
      }

      if (sampling.repeat_guard && !escape_mode) {
        const CycleMatch cm = detect_trailing_cycle(gen_tokens);
        if (should_engage_escape(cm)) {
          std::fprintf(stderr, "repeat_guard: cycle detected (period=%d, repeats=%d); engaging DRY escape\n",
                       cm.period, cm.repeats);
          escape_mode = true;
        }
      }

      float* step_logits = static_cast<float*>(rt_.buffers(1).logits.data);
      apply_penalties_and_dry(step_logits, sampling, gen_tokens, escape_mode);
      const std::int32_t next_tok = sample(step_logits, sampling, rng);

      stats.generated_tokens += 1;
      gen_tokens.push_back(next_tok);
      const std::int32_t out[1] = {next_tok};
      const bool go_on = on_tokens(out);
      --remaining_tokens;
      if (remaining_tokens <= 0 || is_stop(next_tok) || !go_on) break;
      if (sampling.repeat_guard) {
        const CycleMatch cm = detect_trailing_cycle(gen_tokens);
        if (should_hard_stop(cm)) {
          std::fprintf(stderr, "repeat_guard: hard-stopping persistent loop (period=%d, repeats=%d)\n", cm.period,
                       cm.repeats);
          break;
        }
      }
      cur = next_tok;
    }
  }

  // engine._prefill with prompt checkpoints: brings the state to `ids` (last logits in logits_) and sets
  // stats.reused_tokens and stats.reuse.
  // * Extend: `ids` extends tokens_in_state_ (the previous prompt and the generated tokens processed since):
  //   prefill the new suffix.
  // * Checkpoint: the prompt of the request that saved the checkpoint (the state right after its prefill) is a
  //   prefix of `ids`: restore it and prefill the rest. This is the agent-loop case: the next prompt
  //   re-renders the previous answer differently from the tokens the model generated.
  // * Parked: a parked conversation's prompt is a longer prefix of `ids` than the live state offers: park the
  //   live conversation, restore the parked one's checkpoint and prefill the rest.
  // * None: park the live conversation, reset and prefill everything.
  // After a prefill the checkpoint moves to the end of `ids`.
  //
  // Images: an image token's id is a function of the image's content, so the comparisons above tell images
  // apart. The vision tower encodes an image when the first chunk that holds some of its tokens is reached
  // (images inside the reused prefix are not encoded again), and the Prefiller writes its rows over the
  // embeddings of its tokens; an image may span chunks.
  void prefill(std::span<const std::int32_t> ids, std::span<const PromptImage> images,
               std::span<const PromptPatch> patches, GenerateStats& stats) {
    const std::vector<std::int32_t>& prev = tokens_in_state_;
    const std::size_t n = ids.size();
    const bool drafter_in_step = !drafter_ || drafter_->length() == int(prev.size());  // else a row is missing
    State& st = rt_.state();
    const cudaStream_t stream = rt_.stream();
    const bool extend =
        drafter_in_step && !prev.empty() && prev.size() < n && std::equal(prev.begin(), prev.end(), ids.begin());
    const bool checkpoint = !extend && !checkpoint_ids_.empty() && checkpoint_ids_.size() <= n &&
                            std::equal(checkpoint_ids_.begin(), checkpoint_ids_.end(), ids.begin());
    Parked* parked = find_parked(ids, extend ? prev.size() : checkpoint ? checkpoint_ids_.size() : 0);
    std::size_t start = 0;
    if (parked) {
      // parking the live conversation may move the parked list (never evicting the one to restore)
      const std::vector<std::int32_t> keep = parked->ids;
      park_live(&keep);
      unpark(*std::find_if(parked_.begin(), parked_.end(), [&](const Parked& p) { return p.ids == keep; }));
      restore_checkpoint();
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Parked;
    } else if (extend) {
      start = prev.size();
      stats.reuse = Reuse::Extend;
    } else if (checkpoint) {
      restore_checkpoint();
      start = checkpoint_ids_.size();
      stats.reuse = Reuse::Checkpoint;
    } else {
      park_live();
      reset_state(st, stream);
      if (drafter_) drafter_->reset();
      tokens_in_state_.clear();
      checkpoint_ids_.clear();
      stats.reuse = Reuse::None;
    }
    st.length = int(start);  // decode steps advance the state without its host-side length
    const std::size_t chunk = std::size_t(options_.prefill_chunk);
    struct Encoded {
      const PromptImage* image;
      DeviceBuffer rows;  // bf16 [>= tokens, HIDDEN]
    };
    std::deque<Encoded> encoded;  // images whose rows the chunks still need (or were queued to read)
    std::size_t next_image = 0;
    while (next_image < images.size() &&
           std::size_t(images[next_image].pos) + std::size_t(images[next_image].tokens()) <= start) {
      ++next_image;  // inside the reused prefix
    }
    // Upload active mid-layer latent patches intersecting [start, n) (typically ~18 KiB for K=4).
    struct UploadedPatch {
      const PromptPatch* patch;
      DeviceBuffer rows;  // bf16 [count, HIDDEN]
    };
    std::vector<UploadedPatch> uploaded_patches;
    for (const PromptPatch& pp : patches) {
      if (std::size_t(pp.pos) + std::size_t(pp.count) <= start) continue;
      DeviceBuffer buf(pp.bf16->size() * sizeof(std::uint16_t));
      buf.copy_from_host(pp.bf16->data(), buf.bytes);
      uploaded_patches.push_back(UploadedPatch{&pp, std::move(buf)});
    }
    std::vector<EmbedRows> rows;
    std::vector<LayerPatch> layer_patches;
    for (std::size_t s = start; s < n; s += chunk) {
      const int T = int(std::min(chunk, n - s));
      for (; next_image < images.size() && std::size_t(images[next_image].pos) < s + std::size_t(T); ++next_image) {
        const PromptImage& image = images[next_image];
        const auto t = std::chrono::steady_clock::now();
        DeviceBuffer out = vision_->encode(image.rgb->data(), image.height, image.width);
        // encode() returns with the stream idle: the rows of images that ended before this chunk have been read
        while (!encoded.empty() && std::size_t(encoded.front().image->pos + encoded.front().image->tokens()) <= s) {
          encoded.pop_front();
        }
        encoded.push_back(Encoded{&image, std::move(out)});
        stats.vision_seconds += seconds_since(t);
        ++stats.images_encoded;
      }
      rows.clear();
      for (const Encoded& e : encoded) {
        const std::int64_t first = std::max<std::int64_t>(e.image->pos, std::int64_t(s));
        const std::int64_t last = std::min<std::int64_t>(std::int64_t(e.image->pos) + e.image->tokens(), std::int64_t(s) + T);
        if (first < last) {
          rows.push_back(EmbedRows{int(first - std::int64_t(s)), int(last - first),
                                   static_cast<const __nv_bfloat16*>(e.rows.p) + std::size_t(first - e.image->pos) * HIDDEN});
        }
      }
      layer_patches.clear();
      for (const UploadedPatch& up : uploaded_patches) {
        const std::int64_t first = std::max<std::int64_t>(up.patch->pos, std::int64_t(s));
        const std::int64_t last = std::min<std::int64_t>(std::int64_t(up.patch->pos) + up.patch->count, std::int64_t(s) + T);
        if (first < last) {
          layer_patches.push_back(LayerPatch{
              up.patch->layer, static_cast<int>(up.patch->point), int(first - std::int64_t(s)), int(last - first),
              static_cast<const __nv_bfloat16*>(up.rows.p) + std::size_t(first - up.patch->pos) * HIDDEN});
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(chunk_tokens_.p, ids.data() + s, std::size_t(T) * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream));
      Tensor taps;
      const bool need_taps = drafter_ != nullptr || tap_streamer_ != nullptr;
      if (need_taps) taps = rm(taps_.p, DType::BF16, {T, NUM_TAPS, HIDDEN});
      prefiller_.run(st, static_cast<const std::int32_t*>(chunk_tokens_.p), T, int(s), static_cast<float*>(logits_.p),
                     need_taps ? &taps : nullptr, rows, nullptr, layer_patches);
      if (drafter_) {
        drafter_->note_tokens(ids.subspan(s, std::size_t(T)));  // the prompt's tokens join the drafter's shortlist
        drafter_->commit(taps, int(s));
      }
      if (tap_streamer_ && T > 0) {
        tap_streamer_->emit_device(taps_.p, T - 1, stream, TapPhase::Prefill, ids[s + std::size_t(T - 1)],
                                   int(s) + T - 1);
      }
    }
    if (!encoded.empty() || !uploaded_patches.empty()) CUDA_CHECK(cudaStreamSynchronize(stream));  // queued chunks read the rows freed here
    tokens_in_state_.assign(ids.begin(), ids.end());
    if (start < n) save_checkpoint();
    stats.reused_tokens = int(start);
  }

  // Conversation parking. A parked conversation is a packed copy of a prompt checkpoint (target state |
  // drafter checkpoint regions | last logits) plus the target's full-attention rows [0, n) of its n prompt
  // tokens, in device memory within park_budget_ (least recently used evicted), and the drafter's context
  // tokens of the checkpoint (its shortlist rows).
  struct Parked {
    std::vector<std::int32_t> ids, context;
    DeviceBuffer data;
    std::uint64_t used = 0;
  };
  static constexpr std::size_t kMinParked = 256;  // shorter prompts are cheaper to prefill than to keep

  // the layout of a parked copy of n tokens: {offset, bytes} of each drafter region, logits, full rows
  struct ParkLayout {
    std::array<Drafter::Region, 3> drafter{};
    std::size_t drafter_off[3] = {}, logits = 0, rows = 0, bytes = 0;
  };
  ParkLayout park_layout(int n) const {
    ParkLayout l;
    std::size_t off = checkpoint_drafter_;
    if (drafter_) {
      l.drafter = drafter_->checkpoint_regions(n);
      for (int i = 0; i < 3; ++i) l.drafter_off[i] = off, off += carved(l.drafter[i].bytes);
    }
    l.logits = off;
    l.rows = off + carved(logits_.bytes);
    l.bytes = l.rows + rt_.full_rows_bytes(n);
    return l;
  }

  // the parked conversation whose prompt is the longest prefix of `ids`, if longer than `live` (and kMinParked)
  Parked* find_parked(std::span<const std::int32_t> ids, std::size_t live) {
    Parked* best = nullptr;
    for (Parked& p : parked_)
      if (p.ids.size() >= kMinParked && p.ids.size() > live && p.ids.size() <= ids.size() &&
          (!best || p.ids.size() > best->ids.size()) && std::equal(p.ids.begin(), p.ids.end(), ids.begin()))
        best = &p;
    return best;
  }

  // The release hook (core/arena.h): a device allocation failed; drop every parked conversation so that it can
  // be retried. Runs on the allocating thread, i.e. inside a request (the Generator allocates nothing else).
  bool release_parked() {
    if (parking_ || parked_.empty()) return false;
    cudaStreamSynchronize(rt_.stream());  // copies from or into parked buffers may be queued
    std::fprintf(stderr, "device memory low: released %zu parked conversation(s)\n", parked_.size());
    parked_.clear();
    return true;
  }

  // Parks the live conversation's checkpoint (the state after its last prompt; the full rows [0, n) are still
  // in the caches) unless it is short, already parked or larger than the budget; the parked conversation with
  // prompt `keep` (if given) stays. Never fails the request: a failed allocation disables parking.
  void park_live(const std::vector<std::int32_t>* keep = nullptr) {
    const std::size_t n = checkpoint_ids_.size();
    if (park_budget_ == 0 || n < kMinParked) return;
    for (Parked& p : parked_)
      if (p.ids == checkpoint_ids_) {
        p.used = ++clock_;
        return;
      }
    auto kept = [&](const Parked& p) { return keep && p.ids == *keep; };
    // a parked prefix of this conversation is superseded by it
    std::erase_if(parked_, [&](const Parked& p) {
      return !kept(p) && p.ids.size() < n && std::equal(p.ids.begin(), p.ids.end(), checkpoint_ids_.begin());
    });
    const ParkLayout l = park_layout(int(n));
    std::size_t used = 0, kept_bytes = 0;
    for (const Parked& p : parked_) used += p.data.bytes, kept_bytes += kept(p) ? p.data.bytes : 0;
    if (kept_bytes + l.bytes > park_budget_) return;
    while (used + l.bytes > park_budget_) {  // least recently used first
      auto lru = parked_.end();
      for (auto it = parked_.begin(); it != parked_.end(); ++it)
        if (!kept(*it) && (lru == parked_.end() || it->used < lru->used)) lru = it;
      used -= lru->data.bytes;
      parked_.erase(lru);
    }
    Parked p;
    try {
      parking_ = true;  // a failure here must not release the parked conversations through the hook
      p.data = DeviceBuffer(l.bytes);
      parking_ = false;
    } catch (const std::exception& e) {
      parking_ = false;
      std::fprintf(stderr, "conversation parking disabled: %s\n", e.what());
      cudaGetLastError();  // the failed allocation is not a sticky error
      park_budget_ = 0;
      std::erase_if(parked_, [&](const Parked& q) { return !kept(q); });
      return;
    }
    char* d = static_cast<char*>(p.data.p);
    const char* c = static_cast<const char*>(checkpoint_.p);
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(d, c, checkpoint_drafter_, cudaMemcpyDeviceToDevice, s));
    for (int i = 0; i < 3 && drafter_; ++i)
      CUDA_CHECK(cudaMemcpyAsync(d + l.drafter_off[i], c + checkpoint_drafter_ + l.drafter[i].offset,
                                 l.drafter[i].bytes, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(d + l.logits, c + checkpoint_logits_, logits_.bytes, cudaMemcpyDeviceToDevice, s));
    rt_.save_full_rows(d + l.rows, int(n));
    p.ids = checkpoint_ids_;
    if (drafter_) p.context = drafter_->checkpoint_context();
    p.used = ++clock_;
    parked_.push_back(std::move(p));
  }

  // Puts a parked conversation back as the prompt checkpoint (restore_checkpoint() then restores it) and its
  // full rows into the caches. It stays parked.
  void unpark(Parked& p) {
    const int n = int(p.ids.size());
    const ParkLayout l = park_layout(n);
    const char* d = static_cast<const char*>(p.data.p);
    char* c = static_cast<char*>(checkpoint_.p);
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(c, d, checkpoint_drafter_, cudaMemcpyDeviceToDevice, s));
    for (int i = 0; i < 3 && drafter_; ++i)
      CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_drafter_ + l.drafter[i].offset, d + l.drafter_off[i],
                                 l.drafter[i].bytes, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(c + checkpoint_logits_, d + l.logits, logits_.bytes, cudaMemcpyDeviceToDevice, s));
    rt_.restore_full_rows(d + l.rows, n);
    if (drafter_) drafter_->adopt_checkpoint(c + checkpoint_drafter_, n, p.context);
    checkpoint_ids_ = p.ids;
    p.used = ++clock_;
  }

  // The checkpoint (on the device): target state (Runtime::save_checkpoint) | drafter context
  // (Drafter::save_checkpoint) | logits of the last prompt token.
  void save_checkpoint() {
    char* p = static_cast<char*>(checkpoint_.p);
    rt_.save_checkpoint(p);
    if (drafter_) drafter_->save_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(p + checkpoint_logits_, logits_.p, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    checkpoint_ids_ = tokens_in_state_;
  }

  void restore_checkpoint() {
    const char* p = static_cast<const char*>(checkpoint_.p);
    rt_.restore_checkpoint(p);
    if (drafter_) drafter_->restore_checkpoint(p + checkpoint_drafter_);
    CUDA_CHECK(cudaMemcpyAsync(logits_.p, p + checkpoint_logits_, logits_.bytes, cudaMemcpyDeviceToDevice,
                               rt_.stream()));
    tokens_in_state_ = checkpoint_ids_;
  }

  static std::size_t carved(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

  // engine._sample with a host synchronisation (the speculative loop's first anchor): argmax at
  // temperature <= 0, else one draw from engine._probs.
  std::int32_t sample(const float* logits, const Sampling& sampling, head::SamplerRng& rng) {
    head::SamplingParams p;
    p.temperature = sampling.temperature;
    p.top_k = sampling.top_k;
    p.top_p = sampling.top_p;
    head::sample(logits, 1, UNPADDED_VOCAB, UNPADDED_VOCAB, p, rng, static_cast<std::int32_t*>(token_.p),
                 rt_.stream());
    CUDA_CHECK(cudaMemcpyAsync(host_token_.data(), token_.p, sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                               rt_.stream()));
    CUDA_CHECK(cudaStreamSynchronize(rt_.stream()));
    return *static_cast<const std::int32_t*>(host_token_.data());
  }

  void sync_steering_if_dirty() {
    std::vector<float> b, g;
    std::int32_t flag = 0;
    {
      std::lock_guard<std::mutex> sl(steer_mutex_);
      if (!steer_dirty_) return;
      b = steer_bias_host_;
      g = steer_gain_host_;
      flag = steer_active_host_;
      steer_dirty_ = false;
    }
    State& st = rt_.state();
    const cudaStream_t s = rt_.stream();
    CUDA_CHECK(cudaMemcpyAsync(st.steer_bias.data, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(st.steer_gain.data, g.data(), g.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaMemcpyAsync(st.steer_flag.data, &flag, sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    // Re-prefill prompt suffix under the newly updated steering profile so cached turns reflect changes immediately.
    forget_state();
    parked_.clear();
  }

  void sync_lexotomy_if_dirty() {
    LexotomyConfig cfg;
    {
      std::lock_guard<std::mutex> ll(lex_mutex_);
      if (!lex_dirty_) return;
      cfg = lex_cfg_;
      lex_dirty_ = false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    Weights& w = rt_.mutable_weights();
    const cudaStream_t s = rt_.stream();
    const bool wu_fp8 = w.unembed.fp8();
    const std::size_t wu_row_bytes = std::size_t(HIDDEN) * (wu_fp8 ? 1 : 2);
    const std::size_t we_row_bytes = std::size_t(HIDDEN) * 2;
    auto valid_wu = [](std::int32_t id) { return id >= 0 && id < UNPADDED_VOCAB; };
    auto valid_we = [](std::int32_t id) { return id >= 0 && id < VOCAB; };

    // 1) Snapshot clean W_U FP8 scales once (800 KB host RAM)
    if (wu_fp8 && orig_wu_scales_.empty()) {
      orig_wu_scales_.resize(std::size_t(UNPADDED_VOCAB));
      CUDA_CHECK(cudaMemcpyAsync(orig_wu_scales_.data(), w.unembed.scale.data,
                                 orig_wu_scales_.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
    }

    auto read_wu_raw = [&](std::int32_t id, std::uint8_t* dst) {
      CUDA_CHECK(cudaMemcpy(dst, static_cast<const std::uint8_t*>(w.unembed.w.data) + std::size_t(id) * wu_row_bytes,
                            wu_row_bytes, cudaMemcpyDeviceToHost));
    };
    auto write_wu_raw = [&](std::int32_t id, const std::uint8_t* src) {
      CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(w.unembed.w.data) + std::size_t(id) * wu_row_bytes, src,
                                 wu_row_bytes, cudaMemcpyHostToDevice, s));
    };
    auto backup_wu_row = [&](std::int32_t id) -> const std::vector<std::uint8_t>& {
      auto it = orig_wu_rows_.find(id);
      if (it == orig_wu_rows_.end()) {
        std::vector<std::uint8_t> buf(wu_row_bytes);
        read_wu_raw(id, buf.data());
        it = orig_wu_rows_.emplace(id, std::move(buf)).first;
      }
      return it->second;
    };

    auto read_we_row = [&](std::int32_t id, std::uint16_t* dst) {
      if (w.embed_host.data()) {
        std::memcpy(dst, w.embed_host.data() + std::size_t(id) * we_row_bytes, we_row_bytes);
      } else {
        CUDA_CHECK(cudaMemcpy(dst, static_cast<const std::uint8_t*>(w.embed.data) + std::size_t(id) * we_row_bytes,
                              we_row_bytes, cudaMemcpyDeviceToHost));
      }
    };
    auto write_we_row = [&](std::int32_t id, const std::uint16_t* src) {
      if (w.embed_host.data()) {
        std::memcpy(w.embed_host.data() + std::size_t(id) * we_row_bytes, src, we_row_bytes);
      } else {
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(w.embed.data) + std::size_t(id) * we_row_bytes, src,
                                   we_row_bytes, cudaMemcpyHostToDevice, s));
      }
    };
    auto backup_we_row = [&](std::int32_t id) -> const std::vector<std::uint16_t>& {
      auto it = orig_we_rows_.find(id);
      if (it == orig_we_rows_.end()) {
        std::vector<std::uint16_t> buf(HIDDEN);
        read_we_row(id, buf.data());
        it = orig_we_rows_.emplace(id, std::move(buf)).first;
      }
      return it->second;
    };

    // 2) Restore any previously modified W_U and W_E raw rows so edits are always exact & drift-free
    for (std::int32_t id : active_wu_raw_ids_) {
      auto it = orig_wu_rows_.find(id);
      if (it != orig_wu_rows_.end()) write_wu_raw(id, it->second.data());
    }
    active_wu_raw_ids_.clear();

    for (std::int32_t id : active_we_ids_) {
      auto it = orig_we_rows_.find(id);
      if (it != orig_we_rows_.end()) write_we_row(id, it->second.data());
    }
    active_we_ids_.clear();

    std::unordered_set<std::int32_t> wu_touched, we_touched;
    std::vector<float> cur_scales;
    if (wu_fp8) cur_scales = orig_wu_scales_;

    // Track BF16 W_U working rows when dense_fp8 is off
    std::unordered_map<std::int32_t, std::vector<float>> bf16_wu_work;
    auto get_bf16_wu = [&](std::int32_t id) -> std::vector<float>& {
      auto it = bf16_wu_work.find(id);
      if (it != bf16_wu_work.end()) return it->second;
      const auto& raw = backup_wu_row(id);
      const auto* b16 = reinterpret_cast<const std::uint16_t*>(raw.data());
      std::vector<float> f(HIDDEN);
      for (int i = 0; i < HIDDEN; ++i) f[i] = lex_bf16_to_f32(b16[i]);
      return bf16_wu_work.emplace(id, std::move(f)).first->second;
    };

    std::unordered_map<std::int32_t, std::vector<float>> we_work;
    auto get_we_f32 = [&](std::int32_t id) -> std::vector<float>& {
      auto it = we_work.find(id);
      if (it != we_work.end()) return it->second;
      const auto& raw = backup_we_row(id);
      std::vector<float> f(HIDDEN);
      for (int i = 0; i < HIDDEN; ++i) f[i] = lex_bf16_to_f32(raw[i]);
      return we_work.emplace(id, std::move(f)).first->second;
    };

    auto apply_wu_scale = [&](std::int32_t id, float alpha) {
      if (!valid_wu(id)) return;
      if (wu_fp8) {
        cur_scales[std::size_t(id)] *= alpha;
      } else {
        auto& v = get_bf16_wu(id);
        for (float& x : v) x *= alpha;
      }
      wu_touched.insert(id);
    };

    // 3) Apply 1-Row CoT Compute Dial on W_U[200010] (<|end_message|>)
    if (std::abs(cfg.cot_alpha - 1.0f) > 1e-5f) {
      apply_wu_scale(kCotEndMsgId, cfg.cot_alpha);
    }

    // 4) Apply 2-Row Dual-Interface CoT blend on W_E[200008] <- (1-b)*W_E[200008] + b*W_E[200004]
    if (std::abs(cfg.cot_think_blend) > 1e-5f) {
      const float b = std::clamp(cfg.cot_think_blend, 0.0f, 1.0f);
      const std::vector<float> src_copy = get_we_f32(kCotTextId);
      auto& dst = get_we_f32(kCotThinkId);
      for (int i = 0; i < HIDDEN; ++i) dst[i] = (1.0f - b) * dst[i] + b * src_copy[i];
      we_touched.insert(kCotThinkId);
    }

    // 5) Apply custom ops in order
    for (const LexotomyOp& op : cfg.ops) {
      if (op.kind == "wu_scale") {
        for (std::int32_t id : op.ids) apply_wu_scale(id, op.alpha);
      } else if (op.kind == "wu_graft") {
        if (!valid_wu(op.src) || !valid_wu(op.dst)) continue;
        if (wu_fp8) {
          const auto& src_raw = backup_wu_row(op.src);
          (void)backup_wu_row(op.dst);
          write_wu_raw(op.dst, src_raw.data());
          active_wu_raw_ids_.insert(op.dst);
          const float src_sc = orig_wu_scales_[std::size_t(op.src)];
          cur_scales[std::size_t(op.dst)] = src_sc * op.alpha;
          cur_scales[std::size_t(op.src)] = src_sc * op.beta;
        } else {
          const std::vector<float> src_copy = get_bf16_wu(op.src);
          auto& dst_v = get_bf16_wu(op.dst);
          auto& src_v = get_bf16_wu(op.src);
          for (int i = 0; i < HIDDEN; ++i) {
            dst_v[i] = src_copy[i] * op.alpha;
            src_v[i] = src_copy[i] * op.beta;
          }
        }
        wu_touched.insert(op.src);
        wu_touched.insert(op.dst);
      } else if (op.kind == "we_scale") {
        for (std::int32_t id : op.ids) {
          if (!valid_we(id)) continue;
          auto& v = get_we_f32(id);
          for (float& x : v) x *= op.alpha;
          we_touched.insert(id);
        }
      } else if (op.kind == "we_blend") {
        if (!valid_we(op.src) || !valid_we(op.dst)) continue;
        const float b = std::clamp(op.alpha, 0.0f, 1.0f);
        const std::vector<float> src_copy = get_we_f32(op.src);
        auto& dst_v = get_we_f32(op.dst);
        for (int i = 0; i < HIDDEN; ++i) dst_v[i] = (1.0f - b) * dst_v[i] + b * src_copy[i];
        we_touched.insert(op.dst);
      }
    }

    // 6) Flush modified W_U and W_E rows to device/host memory
    if (wu_fp8) {
      CUDA_CHECK(cudaMemcpyAsync(w.unembed.scale.data, cur_scales.data(),
                                 cur_scales.size() * sizeof(float), cudaMemcpyHostToDevice, s));
    } else {
      std::vector<std::uint16_t> row16(HIDDEN);
      for (std::int32_t id : wu_touched) {
        const auto& v = bf16_wu_work.at(id);
        for (int i = 0; i < HIDDEN; ++i) row16[i] = lex_f32_to_bf16(v[i]);
        write_wu_raw(id, reinterpret_cast<const std::uint8_t*>(row16.data()));
        active_wu_raw_ids_.insert(id);
      }
    }

    if (!we_touched.empty()) {
      std::vector<std::uint16_t> row16(HIDDEN);
      for (std::int32_t id : we_touched) {
        const auto& v = we_work.at(id);
        for (int i = 0; i < HIDDEN; ++i) row16[i] = lex_f32_to_bf16(v[i]);
        write_we_row(id, row16.data());
        active_we_ids_.insert(id);
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(s));
    forget_state();
    parked_.clear();

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> ll(lex_mutex_);
    lex_stats_.wu_rows_modified = int(wu_touched.size());
    lex_stats_.we_rows_modified = int(we_touched.size());
    lex_stats_.apply_ms = ms;
    lex_stats_.pending = false;
  }

  RuntimeOptions options_;
  mutable std::mutex steer_mutex_;
  SteeringConfig steer_cfg_;
  std::vector<float> steer_bias_host_;
  std::vector<float> steer_gain_host_;
  std::int32_t steer_active_host_ = 0;
  bool steer_dirty_ = false;
  mutable std::mutex lex_mutex_;
  LexotomyConfig lex_cfg_;
  LexotomyStats lex_stats_;
  bool lex_dirty_ = false;
  std::vector<float> orig_wu_scales_;
  std::unordered_map<std::int32_t, std::vector<std::uint8_t>> orig_wu_rows_;
  std::unordered_map<std::int32_t, std::vector<std::uint16_t>> orig_we_rows_;
  std::unordered_set<std::int32_t> active_wu_raw_ids_;
  std::unordered_set<std::int32_t> active_we_ids_;
  std::unique_ptr<Runtime> runtime_;
  Runtime& rt_;
  Prefiller prefiller_;
  std::unique_ptr<Drafter> drafter_;
  std::unique_ptr<SpecLoop> spec_;
  std::unique_ptr<TapStreamer> tap_streamer_;
  std::unique_ptr<VisionEncoder> vision_;  // image input (RuntimeOptions::vision)
  mutable std::mutex bus_mutex_;
  std::unique_ptr<WhisperEncoder> bus_encoder_;
  std::unique_ptr<RidgeAdapter> bus_adapter_;
  DeviceBuffer chunk_tokens_, logits_, token_, taps_;
  DeviceBuffer pen_history_, bias_ids_, bias_vals_;
  PinnedHostBuffer host_token_;
  // prompt checkpoint (save_checkpoint) and the prompt it holds (empty: none)
  DeviceBuffer checkpoint_;
  std::size_t checkpoint_drafter_ = 0, checkpoint_logits_ = 0;  // byte offsets in checkpoint_
  std::vector<std::int32_t> checkpoint_ids_;
  std::vector<std::int32_t> tokens_in_state_;
  std::vector<Parked> parked_;
  std::size_t park_budget_ = 0;  // bytes
  std::uint64_t clock_ = 0;      // last use of a parked conversation
  bool parking_ = false;         // park_live is allocating
  int device_ = 0;
  int release_hook_ = -1;
  std::mutex mutex_;
};

class EsSessionImpl final : public EsSession {
 public:
  EsSessionImpl(const RuntimeOptions& options, EsTargetMask targets, EsMode mode, int eggroll_rank) {
    RuntimeOptions opt = options;
    opt.park_mb = 0;  // never cache KV states across ES weight perturbations
    gen_ = std::make_unique<EngineGenerator>(opt);
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    es_ = std::make_unique<EsEngine>(gen_->runtime().mutable_weights(), targets, mode, eggroll_rank,
                                     gen_->runtime().stream());
    xf_batch_ = DeviceBuffer(std::size_t(kBatch) * HIDDEN * sizeof(__nv_bfloat16));
    logits_batch_ = DeviceBuffer(std::size_t(kBatch) * UNPADDED_VOCAB * sizeof(float));
    base_logits_buf_ = DeviceBuffer(std::size_t(kAnchorRows) * UNPADDED_VOCAB * sizeof(float));
    targets_batch_ = DeviceBuffer(std::size_t(kBatch) * sizeof(std::int32_t));
    nll_accum_ = DeviceBuffer(sizeof(double));
  }

  Generator& generator() override { return *gen_; }
  EsStats stats() const override { return es_->stats(); }

  void perturb(std::uint64_t seed, float sigma, float sign) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    gen_->invalidate_state();
    es_->perturb(seed, sigma, sign, gen_->runtime().stream());
    CUDA_CHECK(cudaStreamSynchronize(gen_->runtime().stream()));
  }

  double update(const std::vector<EsWeightedSeed>& updates) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    gen_->invalidate_state();
    return es_->update(updates, gen_->runtime().stream());
  }

  void save_safetensors(const std::filesystem::path& path) const override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    es_->save_safetensors(path, gen_->runtime().stream());
  }

  void load_safetensors(const std::filesystem::path& path) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    gen_->invalidate_state();
    es_->load_safetensors(path, gen_->runtime().stream());
  }

  void snapshot_ram() override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    es_->snapshot_ram(gen_->runtime().stream());
  }

  void restore_ram() override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    gen_->invalidate_state();
    es_->restore_ram(gen_->runtime().stream());
  }

  void set_loop_passes(int passes) override { gen_->set_loop_passes(passes); }
  int loop_passes() const override { return gen_->loop_passes(); }

  ReadoutResult fit_unembed_skill(const std::vector<ReadoutItem>& items,
                                  const std::vector<std::vector<std::int32_t>>& anchor_prompts,
                                  const std::vector<std::int32_t>& allowed_token_ids, int steps, float lr,
                                  float kl_beta, float l2_reg) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const cudaStream_t s = gen_->runtime().stream();
    const Dense& unembed = gen_->runtime().weights().unembed;
    const kernels::dense::Matrix head_mat{unembed.w.data,
                                          unembed.fp8() ? static_cast<const float*>(unembed.scale.data) : nullptr,
                                          UNPADDED_VOCAB};

    // 1. Collect sorted unique skill token IDs (union with any prior continual-learning rows)
    std::set<std::int32_t> id_set(es_->sparse_unembed_ids().begin(), es_->sparse_unembed_ids().end());
    if (!allowed_token_ids.empty()) {
      for (std::int32_t tid : allowed_token_ids) {
        if (tid >= 0 && tid < UNPADDED_VOCAB) id_set.insert(tid);
      }
    } else {
      for (const auto& it : items) {
        for (std::int32_t tid : it.target_ids) {
          if (tid >= 0 && tid < UNPADDED_VOCAB) id_set.insert(tid);
        }
      }
    }
    std::vector<std::int32_t> skill_ids(id_set.begin(), id_set.end());
    const int K = int(skill_ids.size());
    std::unordered_map<std::int32_t, int> id_to_k;
    for (int k = 0; k < K; ++k) id_to_k[skill_ids[k]] = k;

    ReadoutResult res;
    res.num_skill_tokens = K;
    if (K == 0 || items.empty()) return res;

    // 2. Read base FP32 rows for skill_ids
    std::vector<float> W_base = read_sparse_unembed_rows(gen_->runtime().weights(), skill_ids, s);
    std::vector<float> W = W_base;

    struct TrainRow {
      std::vector<float> h;  // [HIDDEN]
      int target_k = -1;
      double log_z_rest = 0.0;
      float weight = 1.0f;
    };
    struct AnchorRow {
      std::vector<float> h;  // [HIDDEN]
      double log_z_rest = 0.0;
      double lse_base = 0.0;
      std::vector<double> p_base;  // [K]
      std::vector<double> z_base;  // [K]
    };

    std::vector<TrainRow> train_rows;
    std::vector<AnchorRow> anchor_rows;
    std::vector<__nv_bfloat16> h_xf_bf16(std::size_t(kBatch) * HIDDEN);
    std::vector<float> h_logits(std::size_t(kBatch) * UNPADDED_VOCAB);

    auto extract_batch = [&](const __nv_bfloat16* src_taps, int M,
                             const std::function<void(int, const float*, const float*)>& on_row) {
      CUDA_CHECK(cudaMemcpy2DAsync(xf_batch_.p, std::size_t(HIDDEN) * 2, src_taps,
                                   std::size_t(NUM_TAPS) * HIDDEN * 2, std::size_t(HIDDEN) * 2, M,
                                   cudaMemcpyDeviceToDevice, s));
      kernels::dense::head(static_cast<const __nv_bfloat16*>(xf_batch_.p), M, head_mat,
                           static_cast<float*>(logits_batch_.p), false, s);
      CUDA_CHECK(cudaMemcpyAsync(h_xf_bf16.data(), xf_batch_.p, std::size_t(M) * HIDDEN * 2, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), logits_batch_.p, std::size_t(M) * UNPADDED_VOCAB * 4,
                                 cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      std::vector<float> hf(HIDDEN);
      for (int m = 0; m < M; ++m) {
        for (int j = 0; j < HIDDEN; ++j) hf[j] = __bfloat162float(h_xf_bf16[std::size_t(m) * HIDDEN + j]);
        on_row(m, hf.data(), h_logits.data() + std::size_t(m) * UNPADDED_VOCAB);
      }
    };

    auto compute_stats = [&](const float* logits, double& log_z_rest, double& lse_base, std::vector<double>* p_base,
                             std::vector<double>* z_base) {
      float mx = -1e30f;
      for (int v = 0; v < UNPADDED_VOCAB; ++v) mx = std::max(mx, logits[v]);
      double sum_all = 0.0;
      for (int v = 0; v < UNPADDED_VOCAB; ++v) sum_all += std::exp(double(logits[v] - mx));
      double sum_s = 0.0;
      for (int k = 0; k < K; ++k) sum_s += std::exp(double(logits[skill_ids[k]] - mx));
      const double sum_rest = std::max(1e-30, sum_all - sum_s);
      log_z_rest = double(mx) + std::log(sum_rest);
      lse_base = double(mx) + std::log(sum_all);
      if (p_base && z_base) {
        p_base->resize(K);
        z_base->resize(K);
        for (int k = 0; k < K; ++k) {
          const double zv = double(logits[skill_ids[k]]);
          (*z_base)[k] = zv;
          (*p_base)[k] = std::exp(zv - lse_base);
        }
      }
    };

    // 3a. Extract training hidden states & exact Z_rest
    for (const auto& it : items) {
      if (it.prompt_ids.empty() || it.target_ids.empty()) continue;
      const int P = int(it.prompt_ids.size());
      const int T_tgt = int(it.target_ids.size());
      std::vector<std::int32_t> seq;
      seq.reserve(std::size_t(P + T_tgt - 1));
      seq.insert(seq.end(), it.prompt_ids.begin(), it.prompt_ids.end());
      seq.insert(seq.end(), it.target_ids.begin(), it.target_ids.end() - 1);
      gen_->prefill_with_taps(seq, [&](int chunk_start, int T, const __nv_bfloat16* taps) {
        const int g_lo = std::max(chunk_start, P - 1);
        const int g_hi = std::min(chunk_start + T, P + T_tgt - 1);
        for (int g = g_lo; g < g_hi; g += kBatch) {
          const int M = std::min(kBatch, g_hi - g);
          const int local_start = g - chunk_start;
          const __nv_bfloat16* src = taps + (std::size_t(local_start) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
          extract_batch(src, M, [&](int m, const float* hf, const float* logits) {
            const std::int32_t tid = it.target_ids[std::size_t(g + m - (P - 1))];
            auto f = id_to_k.find(tid);
            if (f == id_to_k.end()) return;
            TrainRow tr;
            tr.h.assign(hf, hf + HIDDEN);
            tr.target_k = f->second;
            tr.weight = it.weight;
            double lse = 0.0;
            compute_stats(logits, tr.log_z_rest, lse, nullptr, nullptr);
            train_rows.push_back(std::move(tr));
          });
        }
      });
    }

    // 3b. Extract anchor hidden states & exact base probabilities across the FULL anchor sequence
    // (including assistant completions such as Python code & standard bash commands so sparse readout
    // rows like `vz` are strictly KL-clamped inside code blocks as well as user prompts).
    for (const auto& ids : anchor_prompts) {
      if (ids.empty()) continue;
      const int n = int(ids.size());
      const int max_keep = 64;
      const int stride = std::max(1, (n + max_keep - 1) / max_keep);
      gen_->prefill_with_taps(ids, [&](int chunk_start, int T, const __nv_bfloat16* taps) {
        std::vector<int> local_sel;
        local_sel.reserve(64);
        for (int local = 0; local < T; ++local) {
          const int g = chunk_start + local;
          if ((g % stride == 0) || (g >= n - 12)) local_sel.push_back(local);
        }
        for (std::size_t off = 0; off < local_sel.size(); off += std::size_t(kBatch)) {
          const int M = int(std::min(std::size_t(kBatch), local_sel.size() - off));
          for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* src =
                taps + (std::size_t(local_sel[off + std::size_t(m)]) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
            CUDA_CHECK(cudaMemcpyAsync(static_cast<__nv_bfloat16*>(xf_batch_.p) + std::size_t(m) * HIDDEN, src,
                                       std::size_t(HIDDEN) * 2, cudaMemcpyDeviceToDevice, s));
          }
          kernels::dense::head(static_cast<const __nv_bfloat16*>(xf_batch_.p), M, head_mat,
                               static_cast<float*>(logits_batch_.p), false, s);
          CUDA_CHECK(
              cudaMemcpyAsync(h_xf_bf16.data(), xf_batch_.p, std::size_t(M) * HIDDEN * 2, cudaMemcpyDeviceToHost, s));
          CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), logits_batch_.p, std::size_t(M) * UNPADDED_VOCAB * 4,
                                     cudaMemcpyDeviceToHost, s));
          CUDA_CHECK(cudaStreamSynchronize(s));
          std::vector<float> hf(HIDDEN);
          for (int m = 0; m < M; ++m) {
            for (int j = 0; j < HIDDEN; ++j) hf[j] = __bfloat162float(h_xf_bf16[std::size_t(m) * HIDDEN + j]);
            AnchorRow ar;
            ar.h.assign(hf.begin(), hf.end());
            compute_stats(h_logits.data() + std::size_t(m) * UNPADDED_VOCAB, ar.log_z_rest, ar.lse_base, &ar.p_base,
                          &ar.z_base);
            anchor_rows.push_back(std::move(ar));
          }
        }
      });
    }

    res.num_train_positions = int(train_rows.size());
    res.num_anchor_positions = int(anchor_rows.size());
    if (train_rows.empty()) return res;

    double sum_w = 0.0;
    for (const auto& tr : train_rows) sum_w += double(tr.weight);

    // 4. Exact final-readout Adam optimization (zero backprop through the 24-layer transformer!)
    std::vector<float> grad(std::size_t(K) * HIDDEN, 0.f);
    std::vector<float> m1(std::size_t(K) * HIDDEN, 0.f);
    std::vector<float> m2(std::size_t(K) * HIDDEN, 0.f);
    std::vector<double> u_buf(K), z_buf(K), dth_buf(K), p_buf(K);

    auto eval_step = [&](bool compute_grad, double& out_nll, double& out_kl) {
      if (compute_grad) std::fill(grad.begin(), grad.end(), 0.f);
      double nll_acc = 0.0;
      for (const auto& tr : train_rows) {
        double mx = tr.log_z_rest;
        for (int k = 0; k < K; ++k) {
          const float* wk = W.data() + std::size_t(k) * HIDDEN;
          double dot = 0.0;
          for (int j = 0; j < HIDDEN; ++j) dot += double(wk[j]) * double(tr.h[j]);
          const double th = std::tanh(dot / 30.0);
          const double zv = 30.0 * th;
          u_buf[k] = dot;
          z_buf[k] = zv;
          dth_buf[k] = 1.0 - th * th;
          if (zv > mx) mx = zv;
        }
        double zsum = std::exp(tr.log_z_rest - mx);
        for (int k = 0; k < K; ++k) zsum += std::exp(z_buf[k] - mx);
        const double lse = mx + std::log(zsum);
        nll_acc += double(tr.weight) * (lse - z_buf[tr.target_k]);
        if (compute_grad) {
          const double sc = double(tr.weight) / sum_w;
          for (int k = 0; k < K; ++k) {
            const double pk = std::exp(z_buf[k] - lse);
            const float coeff = float(sc * (pk - (k == tr.target_k ? 1.0 : 0.0)) * dth_buf[k]);
            float* gk = grad.data() + std::size_t(k) * HIDDEN;
            for (int j = 0; j < HIDDEN; ++j) gk[j] += coeff * tr.h[j];
          }
        }
      }
      out_nll = nll_acc / sum_w;

      double kl_acc = 0.0;
      if (!anchor_rows.empty()) {
        const double inv_a = 1.0 / double(anchor_rows.size());
        for (const auto& ar : anchor_rows) {
          double mx = ar.log_z_rest;
          for (int k = 0; k < K; ++k) {
            const float* wk = W.data() + std::size_t(k) * HIDDEN;
            double dot = 0.0;
            for (int j = 0; j < HIDDEN; ++j) dot += double(wk[j]) * double(ar.h[j]);
            const double th = std::tanh(dot / 30.0);
            const double zv = 30.0 * th;
            z_buf[k] = zv;
            dth_buf[k] = 1.0 - th * th;
            if (zv > mx) mx = zv;
          }
          double zsum = std::exp(ar.log_z_rest - mx);
          for (int k = 0; k < K; ++k) zsum += std::exp(z_buf[k] - mx);
          const double lse = mx + std::log(zsum);
          double row_kl = lse - ar.lse_base;
          for (int k = 0; k < K; ++k) row_kl += ar.p_base[k] * (ar.z_base[k] - z_buf[k]);
          kl_acc += std::max(0.0, row_kl);
          if (compute_grad && kl_beta > 0.f) {
            const double sc = double(kl_beta) * inv_a;
            for (int k = 0; k < K; ++k) {
              const double pk = std::exp(z_buf[k] - lse);
              const float coeff = float(sc * (pk - ar.p_base[k]) * dth_buf[k]);
              float* gk = grad.data() + std::size_t(k) * HIDDEN;
              for (int j = 0; j < HIDDEN; ++j) gk[j] += coeff * ar.h[j];
            }
          }
        }
        out_kl = kl_acc * inv_a;
      } else {
        out_kl = 0.0;
      }
      if (compute_grad && l2_reg > 0.f) {
        const std::size_t n = W.size();
        for (std::size_t i = 0; i < n; ++i) grad[i] += l2_reg * (W[i] - W_base[i]);
      }
    };

    double init_kl = 0.0;
    eval_step(false, res.init_nll, init_kl);

    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    double cur_nll = res.init_nll, cur_kl = init_kl;
    for (int st = 1; st <= steps; ++st) {
      eval_step(true, cur_nll, cur_kl);
      const float prog = float(st - 1) / float(std::max(1, steps));
      const float step_lr = lr * (0.1f + 0.9f * 0.5f * (1.0f + std::cos(3.14159265f * prog)));
      const float bc1 = 1.0f - std::pow(b1, float(st));
      const float bc2 = 1.0f - std::pow(b2, float(st));
      const std::size_t n = W.size();
      for (std::size_t i = 0; i < n; ++i) {
        const float g = grad[i];
        m1[i] = b1 * m1[i] + (1.0f - b1) * g;
        m2[i] = b2 * m2[i] + (1.0f - b2) * g * g;
        const float mh = m1[i] / bc1;
        const float vh = m2[i] / bc2;
        W[i] -= step_lr * mh / (std::sqrt(vh) + eps);
      }
    }
    eval_step(false, res.final_nll, res.final_anchor_kl);
    double dsq = 0.0;
    for (std::size_t i = 0; i < W.size(); ++i) {
      const double d = double(W[i]) - double(W_base[i]);
      dsq += d * d;
    }
    res.delta_l2 = std::sqrt(dsq);

    // 5. Commit evolved sparse rows directly into live GPU weights.unembed!
    gen_->invalidate_state();
    es_->set_sparse_unembed_rows(skill_ids, W, s);
    return res;
  }

  // ---- Closed-Form Null-Space Cholesky Editing (FP-Solve, SKILL.md Teleportation & Pass4->3 RSI) ----

  struct MatSpec {
    HookMatrix hm;
    std::string es_name;
    int row_off = 0, rows = 0, cols = 0;
    bool is_gate = false;
  };

  static std::vector<std::vector<MatSpec>> layer_stages(int l) {
    const std::string p = "es.layer." + std::to_string(l) + ".";
    const bool loop = is_loop_layer(l);
    std::vector<std::vector<MatSpec>> stages;
    if (loop) {
      // Solve each 4608x4608 gate_down individually so peak Cholesky VRAM stays <300 MB.
      stages.push_back({{HookMatrix::QkvGateDown0, p + "qkv_gate_down", 0 * GATE_RANK, GATE_RANK, 2 * HIDDEN, true}});
      stages.push_back({{HookMatrix::QkvGateDown1, p + "qkv_gate_down", 1 * GATE_RANK, GATE_RANK, 2 * HIDDEN, true}});
      stages.push_back({{HookMatrix::QkvGateDown2, p + "qkv_gate_down", 2 * GATE_RANK, GATE_RANK, 2 * HIDDEN, true}});
      stages.push_back({
          {HookMatrix::QkvGateForget0, p + "qkv_gate_forget", 0 * HIDDEN, HIDDEN, GATE_RANK, true},
          {HookMatrix::QkvGateForget1, p + "qkv_gate_forget", 1 * HIDDEN, HIDDEN, GATE_RANK, true},
          {HookMatrix::QkvGateForget2, p + "qkv_gate_forget", 2 * HIDDEN, HIDDEN, GATE_RANK, true},
          {HookMatrix::QkvGateGain0, p + "qkv_gate_gain", 0 * HIDDEN, HIDDEN, GATE_RANK, true},
          {HookMatrix::QkvGateGain1, p + "qkv_gate_gain", 1 * HIDDEN, HIDDEN, GATE_RANK, true},
          {HookMatrix::QkvGateGain2, p + "qkv_gate_gain", 2 * HIDDEN, HIDDEN, GATE_RANK, true},
      });
    }
    stages.push_back({{HookMatrix::Wo, p + "wo", 0, HIDDEN, HEADS * HEAD_DIM, false}});
    if (loop) {
      stages.push_back({{HookMatrix::MlpGateDown, p + "mlp1_gate_down", 0, GATE_RANK, 2 * HIDDEN, true}});
      stages.push_back({
          {HookMatrix::MlpGateForget, p + "mlp1_gate_forget", 0, HIDDEN, GATE_RANK, true},
          {HookMatrix::MlpGateGain, p + "mlp1_gate_gain", 0, HIDDEN, GATE_RANK, true},
      });
    }
    stages.push_back({{HookMatrix::Router, p + "router", 0, EXPERTS, HIDDEN, false}});
    return stages;
  }

  FpSolveStats fp_solve_loop(const std::vector<std::vector<std::int32_t>>& cal_prompts, float lam_keep,
                             float ridge_frac, float max_rel, int layer_lo, int layer_hi) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const auto t0 = std::chrono::steady_clock::now();
    const int saved_passes = gen_->loop_passes();
    gen_->set_loop_passes(4);
    const cudaStream_t s = gen_->runtime().stream();
    layer_lo = std::max(LOOP_START, layer_lo);
    layer_hi = std::min(LOOP_END, layer_hi);

    // 1. Capture Pass-3 (p == 2) healthy targets Y3 across all calibration prompts in one sweep
    // Key: (l, int(hm), prompt_idx) -> vector<float> [n_sel * d_out]
    const int stride = 2;
    std::map<std::tuple<int, int, int>, std::vector<float>> clean_y3;
    int cur_prompt = 0;
    PrefillHook cap_hook;
    cap_hook.on_linear = [&](int l, int p, HookMatrix hm, const void*, bool, const void* y, bool y_f32, int T, int,
                             int d_out, cudaStream_t st) {
      if (l < layer_lo || l >= layer_hi || p != 2) return;
      const int n_sel = (T > 0) ? ((T - 1) / stride + 1) : 0;
      if (n_sel <= 0) return;
      auto& vec = clean_y3[{l, int(hm), cur_prompt}];
      const std::size_t prev = vec.size();
      vec.resize(prev + std::size_t(n_sel) * d_out);
      capture_rows_to_host(y, y_f32, T, d_out, 0, stride, vec.data() + prev, st);
    };
    for (int i = 0; i < int(cal_prompts.size()); ++i) {
      cur_prompt = i;
      gen_->prefill_with_hook(cal_prompts[i], &cap_hook);
    }

    // 2. Layer-by-layer stage cascade (L6 -> L17): align Pass 4 (p==3) -> Pass 3 while keeping Passes 0..2 fixed
    FpSolveStats stats;
    double sum_rel = 0.0;
    for (int l = layer_lo; l < layer_hi; ++l) {
      for (const auto& stage : layer_stages(l)) {
        std::vector<std::unique_ptr<NullspaceRidgeSolver>> solvers;
        solvers.reserve(stage.size());
        for (const auto& ms : stage) {
          auto sv = std::make_unique<NullspaceRidgeSolver>();
          sv->reset(ms.cols, ms.rows, s);
          solvers.push_back(std::move(sv));
        }
        std::vector<std::size_t> y_offsets(stage.size(), 0);
        PrefillHook solve_hook;
        solve_hook.on_linear = [&](int hl, int hp, HookMatrix hm, const void* x, bool x_f32, const void* y, bool y_f32,
                                   int T, int, int d_out, cudaStream_t st) {
          if (hl != l) return;
          for (std::size_t si = 0; si < stage.size(); ++si) {
            if (stage[si].hm != hm) continue;
            if (hp < 3) {
              solvers[si]->add_keep(x, x_f32, T, 0, stride, st);
            } else if (hp == 3) {
              const auto it = clean_y3.find({l, int(hm), cur_prompt});
              if (it == clean_y3.end()) continue;
              const int n_sel = (T > 0) ? ((T - 1) / stride + 1) : 0;
              if (y_offsets[si] + std::size_t(n_sel) * d_out <= it->second.size()) {
                solvers[si]->add_edit(x, x_f32, y, y_f32, it->second.data() + y_offsets[si], T, 0, stride, st);
                y_offsets[si] += std::size_t(n_sel) * d_out;
              }
            }
          }
        };
        for (int i = 0; i < int(cal_prompts.size()); ++i) {
          cur_prompt = i;
          std::fill(y_offsets.begin(), y_offsets.end(), 0);
          gen_->prefill_with_hook(cal_prompts[i], &solve_hook);
        }
        for (std::size_t si = 0; si < stage.size(); ++si) {
          const auto& ms = stage[si];
          const float lk = ms.is_gate ? lam_keep * 0.7f : lam_keep;
          const float* dW = solvers[si]->solve(lk, ridge_frac, s);
          if (dW) {
            const double rel = es_->apply_delta_slice(ms.es_name, ms.row_off, ms.rows, ms.cols, dW, max_rel, s);
            ++stats.n_matrices;
            sum_rel += rel;
            stats.max_rel = std::max(stats.max_rel, rel);
          }
        }
      }
    }

    gen_->set_loop_passes(saved_passes);
    stats.mean_rel = stats.n_matrices > 0 ? sum_rel / double(stats.n_matrices) : 0.0;
    stats.sec = seconds_since(t0);
    return stats;
  }

  FpSolveStats fp_distill_context(const std::vector<ContextDistillPair>& pairs,
                                  const std::vector<std::vector<std::int32_t>>& keep_prompts, float lam_keep,
                                  float ridge_frac, float max_rel, int layer_lo, int layer_hi) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const auto t0 = std::chrono::steady_clock::now();
    const int saved_passes = gen_->loop_passes();
    gen_->set_loop_passes(3);
    const cudaStream_t s = gen_->runtime().stream();
    layer_lo = std::max(LOOP_START, layer_lo);
    layer_hi = std::min(LAYERS, layer_hi);

    // 1. Capture teacher activations on the aligned trailing `tail_tokens` across all layers & passes
    // Key: (l, p, int(hm), pair_idx) -> vector<float> [tail_tokens * d_out]
    std::map<std::tuple<int, int, int, int>, std::vector<float>> teacher_y;
    int cur_pair = 0, chunk_pos = 0, cur_tail_start = 0;
    PrefillHook cap_hook;
    cap_hook.on_linear = [&](int l, int p, HookMatrix hm, const void*, bool, const void* y, bool y_f32, int T, int,
                             int d_out, cudaStream_t st) {
      if (l < layer_lo || l >= layer_hi) return;
      const int g_lo = std::max(chunk_pos, cur_tail_start);
      const int g_hi = chunk_pos + T;
      if (g_lo >= g_hi) return;
      const int local_start = g_lo - chunk_pos;
      const int cnt = g_hi - g_lo;
      auto& vec = teacher_y[{l, p, int(hm), cur_pair}];
      const std::size_t prev = vec.size();
      vec.resize(prev + std::size_t(cnt) * d_out);
      capture_rows_to_host(y, y_f32, T, d_out, local_start, 1, vec.data() + prev, st);
    };
    for (int i = 0; i < int(pairs.size()); ++i) {
      cur_pair = i;
      cur_tail_start = std::max(0, int(pairs[i].teacher_ids.size()) - pairs[i].tail_tokens);
      gen_->prefill_with_hook(pairs[i].teacher_ids, &cap_hook, &chunk_pos);
    }

    // 2. Layer-by-layer null-space Cholesky cascade: match student (NO SKILL.md) -> teacher (WITH SKILL.md)
    //    while keeping general `keep_prompts` activations orthogonal to every weight update!
    FpSolveStats stats;
    double sum_rel = 0.0;
    for (int l = layer_lo; l < layer_hi; ++l) {
      for (const auto& stage : layer_stages(l)) {
        std::vector<std::unique_ptr<NullspaceRidgeSolver>> solvers;
        solvers.reserve(stage.size());
        for (const auto& ms : stage) {
          auto sv = std::make_unique<NullspaceRidgeSolver>();
          sv->reset(ms.cols, ms.rows, s);
          solvers.push_back(std::move(sv));
        }
        // Accumulate null-space G_keep on general anchor prompts
        PrefillHook keep_hook;
        keep_hook.on_linear = [&](int hl, int, HookMatrix hm, const void* x, bool x_f32, const void*, bool, int T, int,
                                  int, cudaStream_t st) {
          if (hl != l) return;
          for (std::size_t si = 0; si < stage.size(); ++si) {
            if (stage[si].hm == hm) solvers[si]->add_keep(x, x_f32, T, 0, 1, st);
          }
        };
        for (const auto& kp : keep_prompts) gen_->prefill_with_hook(kp, &keep_hook, &chunk_pos);

        // Accumulate G_edit and B = X_student^T (Y_teacher - Y_student) on aligned tail_tokens
        std::map<std::pair<std::size_t, int>, std::size_t> y_offsets;
        PrefillHook edit_hook;
        edit_hook.on_linear = [&](int hl, int hp, HookMatrix hm, const void* x, bool x_f32, const void* y, bool y_f32,
                                  int T, int, int d_out, cudaStream_t st) {
          if (hl != l) return;
          const int g_lo = std::max(chunk_pos, cur_tail_start);
          const int g_hi = chunk_pos + T;
          if (g_lo >= g_hi) return;
          const int local_start = g_lo - chunk_pos;
          const int cnt = g_hi - g_lo;
          for (std::size_t si = 0; si < stage.size(); ++si) {
            if (stage[si].hm != hm) continue;
            const auto it = teacher_y.find({l, hp, int(hm), cur_pair});
            if (it == teacher_y.end()) continue;
            std::size_t& off = y_offsets[{si, hp}];
            if (off + std::size_t(cnt) * d_out <= it->second.size()) {
              solvers[si]->add_edit(x, x_f32, y, y_f32, it->second.data() + off, T, local_start, 1, st);
              off += std::size_t(cnt) * d_out;
            }
          }
        };
        for (int i = 0; i < int(pairs.size()); ++i) {
          cur_pair = i;
          cur_tail_start = std::max(0, int(pairs[i].student_ids.size()) - pairs[i].tail_tokens);
          y_offsets.clear();
          gen_->prefill_with_hook(pairs[i].student_ids, &edit_hook, &chunk_pos);
        }

        for (std::size_t si = 0; si < stage.size(); ++si) {
          const auto& ms = stage[si];
          const float lk = ms.is_gate ? lam_keep * 0.7f : lam_keep;
          const float* dW = solvers[si]->solve(lk, ridge_frac, s);
          if (dW) {
            const double rel = es_->apply_delta_slice(ms.es_name, ms.row_off, ms.rows, ms.cols, dW, max_rel, s);
            ++stats.n_matrices;
            sum_rel += rel;
            stats.max_rel = std::max(stats.max_rel, rel);
          }
        }
      }
    }

    gen_->set_loop_passes(saved_passes);
    stats.mean_rel = stats.n_matrices > 0 ? sum_rel / double(stats.n_matrices) : 0.0;
    stats.sec = seconds_since(t0);
    return stats;
  }

  FpSolveStats fp_distill_pass4_to_3(const std::vector<std::vector<std::int32_t>>& verified_seqs,
                                     const std::vector<std::vector<std::int32_t>>& keep_prompts, float lam_keep,
                                     float ridge_frac, float max_rel, int layer_lo, int layer_hi) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const auto t0 = std::chrono::steady_clock::now();
    const int saved_passes = gen_->loop_passes();
    const cudaStream_t s = gen_->runtime().stream();
    layer_lo = std::max(LOOP_START, layer_lo);
    layer_hi = std::min(LAYERS, layer_hi);

    // 1. Capture 4-pass final-pass outputs (p == 3 in loop layers, p == 0 in L18..23) on verified sequences
    gen_->set_loop_passes(4);
    const int stride = 2;
    std::map<std::tuple<int, int, int>, std::vector<float>> target_y4;
    int cur_seq = 0;
    PrefillHook cap_hook;
    cap_hook.on_linear = [&](int l, int p, HookMatrix hm, const void*, bool, const void* y, bool y_f32, int T, int,
                             int d_out, cudaStream_t st) {
      if (l < layer_lo || l >= layer_hi) return;
      const int want_p = is_loop_layer(l) ? 3 : 0;
      if (p != want_p) return;
      const int n_sel = (T > 0) ? ((T - 1) / stride + 1) : 0;
      if (n_sel <= 0) return;
      auto& vec = target_y4[{l, int(hm), cur_seq}];
      const std::size_t prev = vec.size();
      vec.resize(prev + std::size_t(n_sel) * d_out);
      capture_rows_to_host(y, y_f32, T, d_out, 0, stride, vec.data() + prev, st);
    };
    for (int i = 0; i < int(verified_seqs.size()); ++i) {
      cur_seq = i;
      gen_->prefill_with_hook(verified_seqs[i], &cap_hook);
    }

    // 2. Switch to 3-pass and align Pass-3 outputs -> captured Pass-4 targets while protecting keep_prompts
    gen_->set_loop_passes(3);
    FpSolveStats stats;
    double sum_rel = 0.0;
    for (int l = layer_lo; l < layer_hi; ++l) {
      const int edit_p = is_loop_layer(l) ? 2 : 0;
      for (const auto& stage : layer_stages(l)) {
        std::vector<std::unique_ptr<NullspaceRidgeSolver>> solvers;
        solvers.reserve(stage.size());
        for (const auto& ms : stage) {
          auto sv = std::make_unique<NullspaceRidgeSolver>();
          sv->reset(ms.cols, ms.rows, s);
          solvers.push_back(std::move(sv));
        }
        PrefillHook keep_hook;
        keep_hook.on_linear = [&](int hl, int, HookMatrix hm, const void* x, bool x_f32, const void*, bool, int T, int,
                                  int, cudaStream_t st) {
          if (hl != l) return;
          for (std::size_t si = 0; si < stage.size(); ++si) {
            if (stage[si].hm == hm) solvers[si]->add_keep(x, x_f32, T, 0, stride, st);
          }
        };
        for (const auto& kp : keep_prompts) gen_->prefill_with_hook(kp, &keep_hook);

        std::vector<std::size_t> y_offsets(stage.size(), 0);
        PrefillHook edit_hook;
        edit_hook.on_linear = [&](int hl, int hp, HookMatrix hm, const void* x, bool x_f32, const void* y, bool y_f32,
                                  int T, int, int d_out, cudaStream_t st) {
          if (hl != l || hp != edit_p) return;
          for (std::size_t si = 0; si < stage.size(); ++si) {
            if (stage[si].hm != hm) continue;
            const auto it = target_y4.find({l, int(hm), cur_seq});
            if (it == target_y4.end()) continue;
            const int n_sel = (T > 0) ? ((T - 1) / stride + 1) : 0;
            if (y_offsets[si] + std::size_t(n_sel) * d_out <= it->second.size()) {
              solvers[si]->add_edit(x, x_f32, y, y_f32, it->second.data() + y_offsets[si], T, 0, stride, st);
              y_offsets[si] += std::size_t(n_sel) * d_out;
            }
          }
        };
        for (int i = 0; i < int(verified_seqs.size()); ++i) {
          cur_seq = i;
          std::fill(y_offsets.begin(), y_offsets.end(), 0);
          gen_->prefill_with_hook(verified_seqs[i], &edit_hook);
        }

        for (std::size_t si = 0; si < stage.size(); ++si) {
          const auto& ms = stage[si];
          const float lk = ms.is_gate ? lam_keep * 0.7f : lam_keep;
          const float* dW = solvers[si]->solve(lk, ridge_frac, s);
          if (dW) {
            const double rel = es_->apply_delta_slice(ms.es_name, ms.row_off, ms.rows, ms.cols, dW, max_rel, s);
            ++stats.n_matrices;
            sum_rel += rel;
            stats.max_rel = std::max(stats.max_rel, rel);
          }
        }
      }
    }

    gen_->set_loop_passes(saved_passes);
    stats.mean_rel = stats.n_matrices > 0 ? sum_rel / double(stats.n_matrices) : 0.0;
    stats.sec = seconds_since(t0);
    return stats;
  }

  VisitCaptureResult capture_visit_means(const std::vector<VisitCaptureItem>& items) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const auto t0 = std::chrono::steady_clock::now();
    const cudaStream_t s = gen_->runtime().stream();
    const int nv = gen_->runtime().state().plan.num_visits;
    const int N = int(items.size());
    VisitCaptureResult res;
    res.num_items = N;
    res.num_visits = nv;
    res.hidden_dim = HIDDEN;
    res.means.assign(std::size_t(N) * nv * HIDDEN, 0.0f);
    if (N == 0) return res;

    DeviceBuffer d_sums(std::size_t(nv) * HIDDEN * sizeof(float));
    std::vector<float> h_sums(std::size_t(nv) * HIDDEN);
    int cur_start = 0, chunk_pos = 0, tok_count = 0;
    PrefillHook hook;
    hook.on_visit_out = [&](int visit, int, int, const float* y2, int T, int H, cudaStream_t st) {
      if (visit < 0 || visit >= nv) return;
      const int g_lo = std::max(chunk_pos, cur_start);
      const int g_hi = chunk_pos + T;
      if (g_lo >= g_hi) return;
      const int local_start = g_lo - chunk_pos;
      const int cnt = g_hi - g_lo;
      if (visit == 0) tok_count += cnt;
      accum_rows_sum(y2, local_start, cnt, H, static_cast<float*>(d_sums.p) + std::size_t(visit) * HIDDEN, st);
    };

    for (int i = 0; i < N; ++i) {
      if (items[i].ids.empty()) continue;
      cur_start = std::max(0, std::min(items[i].start_pos, int(items[i].ids.size()) - 1));
      tok_count = 0;
      CUDA_CHECK(cudaMemsetAsync(d_sums.p, 0, d_sums.bytes, s));
      gen_->prefill_with_hook(items[i].ids, &hook, &chunk_pos);
      CUDA_CHECK(cudaMemcpyAsync(h_sums.data(), d_sums.p, d_sums.bytes, cudaMemcpyDeviceToHost, s));
      CUDA_CHECK(cudaStreamSynchronize(s));
      const float inv = tok_count > 0 ? (1.0f / float(tok_count)) : 0.0f;
      float* dst = res.means.data() + std::size_t(i) * nv * HIDDEN;
      for (std::size_t j = 0; j < h_sums.size(); ++j) dst[j] = h_sums[j] * inv;
    }
    res.sec = seconds_since(t0);
    return res;
  }

  double score_nll(std::span<const std::int32_t> prompt_ids, std::span<const std::int32_t> target_ids) override {
    if (prompt_ids.empty() || target_ids.empty()) return 0.0;
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const int P = int(prompt_ids.size());
    const int T_tgt = int(target_ids.size());
    std::vector<std::int32_t> seq;
    seq.reserve(std::size_t(P + T_tgt - 1));
    seq.insert(seq.end(), prompt_ids.begin(), prompt_ids.end());
    seq.insert(seq.end(), target_ids.begin(), target_ids.end() - 1);

    const cudaStream_t s = gen_->runtime().stream();
    const Dense& unembed = gen_->runtime().weights().unembed;
    const kernels::dense::Matrix head_mat{unembed.w.data,
                                          unembed.fp8() ? static_cast<const float*>(unembed.scale.data) : nullptr,
                                          UNPADDED_VOCAB};
    CUDA_CHECK(cudaMemsetAsync(nll_accum_.p, 0, sizeof(double), s));
    gen_->prefill_with_taps(seq, [&](int chunk_start, int T, const __nv_bfloat16* taps) {
      const int g_lo = std::max(chunk_start, P - 1);
      const int g_hi = std::min(chunk_start + T, P + T_tgt - 1);
      for (int g = g_lo; g < g_hi; g += kBatch) {
        const int M = std::min(kBatch, g_hi - g);
        const int local_start = g - chunk_start;
        const __nv_bfloat16* src = taps + (std::size_t(local_start) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
        CUDA_CHECK(cudaMemcpy2DAsync(xf_batch_.p, std::size_t(HIDDEN) * 2, src,
                                     std::size_t(NUM_TAPS) * HIDDEN * 2, std::size_t(HIDDEN) * 2, M,
                                     cudaMemcpyDeviceToDevice, s));
        kernels::dense::head(static_cast<const __nv_bfloat16*>(xf_batch_.p), M, head_mat,
                             static_cast<float*>(logits_batch_.p), false, s);
        CUDA_CHECK(cudaMemcpyAsync(targets_batch_.p, target_ids.data() + (g - (P - 1)),
                                   std::size_t(M) * sizeof(std::int32_t), cudaMemcpyHostToDevice, s));
        accum_nll_from_logits(static_cast<const float*>(logits_batch_.p),
                              static_cast<const std::int32_t*>(targets_batch_.p), M, UNPADDED_VOCAB,
                              static_cast<double*>(nll_accum_.p), s);
      }
    });
    double total_nll = 0.0;
    CUDA_CHECK(cudaMemcpyAsync(&total_nll, nll_accum_.p, sizeof(double), cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaStreamSynchronize(s));
    return total_nll / double(T_tgt);
  }

  int set_kl_anchors(const std::vector<std::vector<std::int32_t>>& prompts) override {
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    anchor_prompts_ = prompts;
    anchor_base_logits_.clear();
    int total_rows = 0;
    for (const auto& ids : anchor_prompts_) {
      if (ids.empty()) continue;
      std::vector<float> rows = compute_trailing_logits(ids, kAnchorRows);
      total_rows += int(rows.size() / UNPADDED_VOCAB);
      anchor_base_logits_.push_back(std::move(rows));
    }
    return total_rows;
  }

  double eval_kl_anchors() override {
    if (anchor_prompts_.empty()) return 0.0;
    CUDA_CHECK(cudaSetDevice(gen_->device()));
    const cudaStream_t s = gen_->runtime().stream();
    double kl_sum = 0.0;
    int total_rows = 0;
    std::size_t idx = 0;
    for (const auto& ids : anchor_prompts_) {
      if (ids.empty()) continue;
      const auto& base = anchor_base_logits_[idx++];
      const int k = int(base.size() / UNPADDED_VOCAB);
      if (k <= 0) continue;
      compute_trailing_logits_dev(ids, k);
      CUDA_CHECK(cudaMemcpyAsync(base_logits_buf_.p, base.data(), base.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, s));
      const double kl = mean_kl_from_logits(static_cast<const float*>(base_logits_buf_.p),
                                            static_cast<const float*>(logits_batch_.p), k, UNPADDED_VOCAB, s);
      kl_sum += kl * double(k);
      total_rows += k;
    }
    return total_rows > 0 ? kl_sum / double(total_rows) : 0.0;
  }

 private:
  static constexpr int kBatch = 8;
  static constexpr int kAnchorRows = 4;

  // Leaves trailing `k` rows of softcapped logits [k, UNPADDED_VOCAB] in logits_batch_.
  void compute_trailing_logits_dev(const std::vector<std::int32_t>& ids, int k) {
    const cudaStream_t s = gen_->runtime().stream();
    const Dense& unembed = gen_->runtime().weights().unembed;
    const kernels::dense::Matrix head_mat{unembed.w.data,
                                          unembed.fp8() ? static_cast<const float*>(unembed.scale.data) : nullptr,
                                          UNPADDED_VOCAB};
    const int n = int(ids.size());
    const int start_pos = std::max(0, n - k);
    int written = 0;
    gen_->prefill_with_taps(ids, [&](int chunk_start, int T, const __nv_bfloat16* taps) {
      const int g_lo = std::max(chunk_start, start_pos);
      const int g_hi = chunk_start + T;
      if (g_lo >= g_hi) return;
      const int cnt = g_hi - g_lo;
      const int local_start = g_lo - chunk_start;
      const __nv_bfloat16* src = taps + (std::size_t(local_start) * NUM_TAPS + (NUM_TAPS - 1)) * HIDDEN;
      __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(xf_batch_.p) + std::size_t(written) * HIDDEN;
      CUDA_CHECK(cudaMemcpy2DAsync(dst, std::size_t(HIDDEN) * 2, src, std::size_t(NUM_TAPS) * HIDDEN * 2,
                                   std::size_t(HIDDEN) * 2, cnt, cudaMemcpyDeviceToDevice, s));
      written += cnt;
    });
    kernels::dense::head(static_cast<const __nv_bfloat16*>(xf_batch_.p), written, head_mat,
                         static_cast<float*>(logits_batch_.p), false, s);
  }

  std::vector<float> compute_trailing_logits(const std::vector<std::int32_t>& ids, int max_k) {
    const int k = std::min(max_k, int(ids.size()));
    compute_trailing_logits_dev(ids, k);
    std::vector<float> host(std::size_t(k) * UNPADDED_VOCAB);
    CUDA_CHECK(cudaMemcpyAsync(host.data(), logits_batch_.p, host.size() * sizeof(float), cudaMemcpyDeviceToHost,
                               gen_->runtime().stream()));
    CUDA_CHECK(cudaStreamSynchronize(gen_->runtime().stream()));
    return host;
  }

  std::unique_ptr<EngineGenerator> gen_;
  std::unique_ptr<EsEngine> es_;
  DeviceBuffer xf_batch_, logits_batch_, base_logits_buf_, targets_batch_, nll_accum_;
  std::vector<std::vector<std::int32_t>> anchor_prompts_;
  std::vector<std::vector<float>> anchor_base_logits_;
};

class ManagedEngineGenerator final : public Generator {
 public:
  explicit ManagedEngineGenerator(const RuntimeOptions& options) : options_(options) {
    if (!options_.steering.empty() && std::abs(options_.steering_strength) > 1e-6f) {
      SteeringLayerSpec sp;
      sp.path = options_.steering.string();
      sp.strength = options_.steering_strength;
      steering_cfg_.layers.push_back(std::move(sp));
    }
    if (!options_.start_unloaded) load();
  }

  ~ManagedEngineGenerator() override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    loaded_.store(false, std::memory_order_release);
    inner_.reset();
  }

  std::string model_id() const override {
    return options_.ablation.empty() ? "inkling-2-mini" : "inkling-2-mini-abliterated";
  }

  int max_model_len() const override { return options_.max_ctx; }

  bool supports_images() const override { return options_.vision; }
  bool supports_bus() const override { return true; }

  std::vector<std::uint8_t> make_bus_test_wav(std::string_view preset) const override {
    return encode_wav_16k(synthesize_test_clip(preset));
  }

  std::string default_bus_encoder_path() const override { return discover_default_whisper_path(); }

  std::vector<std::pair<std::string, std::vector<float>>> make_bus_builtin_corpus(int seed = 42) const override {
    auto items = synthesize_acoustic_corpus(seed);
    std::vector<std::pair<std::string, std::vector<float>>> out;
    out.reserve(items.size());
    for (auto& it : items) out.emplace_back(std::move(it.text), std::move(it.pcm16k));
    return out;
  }

  BusAdapterInfo set_bus_adapter(const std::string& adapter_path, const std::string& encoder_path = {}) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    bus_adapter_path_ = adapter_path;
    bus_encoder_path_ = encoder_path;
    has_bus_override_ = true;
    if (inner_) return inner_->set_bus_adapter(adapter_path, encoder_path);
    BusAdapterInfo info;
    info.adapter_path = adapter_path;
    info.encoder_path = encoder_path.empty() ? discover_default_whisper_path() : encoder_path;
    info.loaded = false;
    return info;
  }

  BusAdapterInfo get_bus_adapter() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_bus_adapter();
    BusAdapterInfo info;
    info.adapter_path = bus_adapter_path_;
    info.encoder_path = bus_encoder_path_.empty() ? discover_default_whisper_path() : bus_encoder_path_;
    return info;
  }

  BusAudioEncodeResult encode_bus_audio(std::span<const float> pcm16k, int chunks = 1, bool placebo = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusAudioEncodeResult r;
      r.error = "model is unloaded";
      return r;
    }
    return g->encode_bus_audio(pcm16k, chunks, placebo);
  }

  BusAudioEncodeResult encode_bus_audio_bytes(std::span<const std::uint8_t> bytes, std::string_view format,
                                              int chunks = 1, bool placebo = false) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusAudioEncodeResult r;
      r.error = "model is unloaded";
      return r;
    }
    return g->encode_bus_audio_bytes(bytes, format, chunks, placebo);
  }

  BusCaptureResult capture_bus(const BusCaptureRequest& req) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusCaptureResult r;
      r.error = "model is unloaded";
      return r;
    }
    return g->capture_bus(req);
  }

  BusFitResult fit_bus_adapter(const BusFitRequest& req) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) {
      BusFitResult r;
      r.error = "model is unloaded";
      return r;
    }
    BusFitResult out = g->fit_bus_adapter(req);
    if (out.ok && req.auto_load) {
      std::lock_guard<std::mutex> lock(api_mutex_);
      bus_adapter_path_ = out.adapter_path;
      bus_encoder_path_ = out.encoder_path;
      has_bus_override_ = true;
    }
    return out;
  }

  bool is_loaded() const override { return loaded_.load(std::memory_order_acquire); }

  void load() override {
    if (loaded_.load(std::memory_order_acquire)) return;
    std::unique_ptr<EngineGenerator> fresh;
    try {
      fresh = std::make_unique<EngineGenerator>(options_);
    } catch (...) {
      // Clean up any partial CUDA context left behind by a failed load (e.g. OOM) so VRAM stays free.
      int count = 0;
      if (cudaGetDeviceCount(&count) == cudaSuccess && count > 0) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) (void)cudaDeviceReset();
        if (options_.kv_sidecar && count > 1) {
          for (int d = 0; d < count; ++d) {
            if (d != cur_dev && cudaSetDevice(d) == cudaSuccess) (void)cudaDeviceReset();
          }
        }
        ingine::bump_cuda_device_epoch();
      }
      throw;
    }
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (has_steering_override_) fresh->set_steering(steering_cfg_);
    if (has_lexotomy_override_) lexotomy_stats_ = fresh->set_lexotomy(lexotomy_cfg_);
    if (has_bus_override_) fresh->set_bus_adapter(bus_adapter_path_, bus_encoder_path_);
    primary_device_ = fresh->device();
    sidecar_device_ = fresh->sidecar_device();
    inner_ = std::move(fresh);
    loaded_.store(true, std::memory_order_release);
  }

  void unload() override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (!inner_) {
      loaded_.store(false, std::memory_order_release);
      return;
    }
    const int pri = primary_device_;
    const int sc = sidecar_device_;
    loaded_.store(false, std::memory_order_release);
    inner_.reset();
    primary_device_ = -1;
    sidecar_device_ = -1;
    // Destroy this process's CUDA primary context(s) so 100% of VRAM (0 MiB) is returned to the driver.
    if (pri >= 0 && cudaSetDevice(pri) == cudaSuccess) (void)cudaDeviceReset();
    if (sc >= 0 && sc != pri && cudaSetDevice(sc) == cudaSuccess) (void)cudaDeviceReset();
    ingine::bump_cuda_device_epoch();
  }

  GenerateStats generate(std::span<const std::int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    return generate(Prompt{prompt, {}}, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                         std::span<const std::int32_t> stop_ids,
                         const std::function<bool(std::span<const std::int32_t>)>& on_tokens) override {
    EngineGenerator* g = nullptr;
    {
      std::lock_guard<std::mutex> lock(api_mutex_);
      g = inner_.get();
    }
    if (!g) throw std::runtime_error("model is unloaded");
    return g->generate(prompt, max_new_tokens, sampling, stop_ids, on_tokens);
  }

  void set_steering(const SteeringConfig& cfg) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    steering_cfg_ = cfg;
    has_steering_override_ = true;
    if (inner_) inner_->set_steering(cfg);
  }

  SteeringConfig get_steering() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_steering();
    return steering_cfg_;
  }

  LexotomyStats set_lexotomy(const LexotomyConfig& cfg) override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    lexotomy_cfg_ = cfg;
    has_lexotomy_override_ = true;
    if (inner_) {
      lexotomy_stats_ = inner_->set_lexotomy(cfg);
      return lexotomy_stats_;
    }
    LexotomyStats pending;
    pending.pending = true;
    lexotomy_stats_ = pending;
    return pending;
  }

  LexotomyConfig get_lexotomy() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_lexotomy();
    return lexotomy_cfg_;
  }

  LexotomyStats get_lexotomy_stats() const override {
    std::lock_guard<std::mutex> lock(api_mutex_);
    if (inner_) return inner_->get_lexotomy_stats();
    return lexotomy_stats_;
  }

 private:
  RuntimeOptions options_;
  mutable std::mutex api_mutex_;
  std::unique_ptr<EngineGenerator> inner_;
  std::atomic<bool> loaded_{false};
  int primary_device_ = -1;
  int sidecar_device_ = -1;
  bool has_steering_override_ = false;
  SteeringConfig steering_cfg_;
  bool has_lexotomy_override_ = false;
  LexotomyConfig lexotomy_cfg_;
  LexotomyStats lexotomy_stats_;
  bool has_bus_override_ = false;
  std::string bus_adapter_path_;
  std::string bus_encoder_path_;
};

}  // namespace

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options) {
  return std::make_unique<ManagedEngineGenerator>(options);
}

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options, Weights weights, Ablation ablation) {
  return std::make_unique<EngineGenerator>(options, std::move(weights), std::move(ablation));
}

std::unique_ptr<EsSession> make_es_session(const RuntimeOptions& options, EsTargetMask targets, EsMode mode,
                                           int eggroll_rank) {
  return std::make_unique<EsSessionImpl>(options, targets, mode, eggroll_rank);
}

}  // namespace ingine::model
