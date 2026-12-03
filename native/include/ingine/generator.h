// The token generator interface the server drives (mirror of engine.Engine.generate). CUDA-free so the
// scheduler, the HTTP layer and their tests build without the model; ingine_model implements make_generator.
#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ingine::model {

struct Sampling {
  float temperature = 1.0f;  // 0 => greedy
  float top_p = 1.0f;
  int top_k = 0;  // 0 => disabled
  std::optional<uint64_t> seed;
  // Standard anti-repetition penalties (1.0 / 0.0 / 0.0 => disabled, 0% overhead on fast path).
  float repetition_penalty = 1.0f;  // (0, 2.0]; >1 penalizes repeated tokens
  float frequency_penalty = 0.0f;   // [-2.0, 2.0]; subtracts frequency_penalty * count
  float presence_penalty = 0.0f;    // [-2.0, 2.0]; subtracts presence_penalty if token appeared
  int penalty_window = 512;         // trailing generated tokens considered (1..1024)
  // DRY (Don't Repeat Yourself) sequence-continuation penalty (0 => off unless repeat_guard engages).
  float dry_multiplier = 0.0f;      // [0, 10.0]
  float dry_base = 1.75f;           // [1.0, 4.0]
  int dry_allowed_length = 2;       // >= 1
  int dry_penalty_last_n = 512;     // >= 0
  // Automatic repetition-loop guard: watches for contiguous cycles, escapes with DRY + cycle-token bans,
  // and hard-stops if a degenerate cycle still persists (automatically off during forced replay).
  bool repeat_guard = true;
  // Teacher-forced replay (test/benchmark only; empty = off): generate() emits exactly these tokens
  // (max_new_tokens is capped at their count), running its real loop along them: plain decoding samples as
  // usual and then takes the forced token; speculative decoding accepts a draft iff it equals the forced token
  // and continues with the forced token after the accepted run. Fills GenerateStats::spec_trace.
  std::span<const int32_t> forced;
};

// The token whose embedding an image token replaces (<|unused_200054|>, the chat template's image placeholder).
inline constexpr std::int32_t IMAGE_PLACEHOLDER_ID = 200054;
// Placeholder token for mid-layer latent bus injections (<|unused_200055|>).
inline constexpr std::int32_t LATENT_PLACEHOLDER_ID = 200055;

// Where along a layer a mid-layer latent patch is scattered or captured.
// For Inkling-2-Mini (6 pre-loop layers L0..5, recurrent loop L6..17):
//   - (layer=5, PostLayer) is the B1 block state entering L6 across all loop passes and read by L7..23 + head.
//   - (layer=5, PreLayer)  is the residual state entering L5 (also populates L5's full-attention KV cache).
enum class PatchPoint : std::int32_t {
  PreLayer = 0,
  PostLayer = 1,
};

// One mid-layer latent injection spanning `count` consecutive placeholder tokens starting at `pos`.
// `bf16` holds `count * 2304` raw bfloat16 values in row-major [count, 2304] order.
struct PromptPatch {
  int pos = 0;
  int count = 0;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  std::shared_ptr<const std::vector<std::uint16_t>> bf16;
};

// Deterministic FNV-1a content hash & negative token id for a PromptPatch slot (for KV prefix caching).
inline std::uint64_t hash_prompt_patch(const PromptPatch& patch) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix = [&](std::uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(0x4C35425553504154ull);
  mix(static_cast<std::uint64_t>(patch.layer));
  mix(static_cast<std::uint64_t>(patch.point));
  mix(static_cast<std::uint64_t>(patch.count));
  if (patch.bf16) {
    for (std::uint16_t b : *patch.bf16) mix(b);
  }
  return h;
}

inline std::int32_t latent_patch_token_id(std::uint64_t hash, int slot_index) {
  std::uint64_t h = hash ^ (std::uint64_t(slot_index) * 0x9e3779b97f4a7c15ull) ^ 0x517cc1b727220a95ull;
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdull;
  h ^= h >> 33;
  const std::uint32_t mag = static_cast<std::uint32_t>(h & 0x7ffffffeu) | 1u;
  return -static_cast<std::int32_t>(mag);
}

// One image of a prompt. The chat template marks an image with one placeholder token; the prompt holds
// tokens() ids in its place, one per 40x40-pixel tile in raster order, whose embeddings the vision tower
// computes from the pixels. These ids are negative (never a vocabulary id) and a function of the image
// content and the tile index (image::token_id), so prompts compare equal exactly when their images do.
struct PromptImage {
  int pos = 0;                                           // prompt position of the image's first token
  int height = 0, width = 0;                             // pixels
  std::shared_ptr<const std::vector<std::uint8_t>> rgb;  // [height, width, 3]
  [[nodiscard]] int rows() const { return (height + 39) / 40; }
  [[nodiscard]] int cols() const { return (width + 39) / 40; }
  [[nodiscard]] int tokens() const { return rows() * cols(); }
};

// A prompt: token ids, images, and mid-layer latent patches, each in position order without overlap.
struct Prompt {
  std::span<const std::int32_t> ids;
  std::span<const PromptImage> images = {};
  std::span<const PromptPatch> patches = {};
};

// How the prompt reused the state of earlier requests (reused_tokens were not prefilled again).
enum class Reuse {
  None,        // empty state, the whole prompt prefilled
  Extend,      // the prompt extends the tokens in the state (previous prompt + processed generated tokens)
  Checkpoint,  // restored the checkpoint taken after the previous prompt's prefill (a prefix of this prompt)
  Parked,      // restored a parked conversation's checkpoint (a prefix of this prompt; RuntimeOptions::park_mb)
};
inline const char* to_string(Reuse reuse) {
  switch (reuse) {
    case Reuse::Extend: return "extend";
    case Reuse::Checkpoint: return "checkpoint";
    case Reuse::Parked: return "parked";
    default: return "none";
  }
}

// One speculative round of a forced replay: verify width, accepted drafts, the drafts that would have been
// accepted had all 7 been verified, and GPU time of the round's verify (+ acceptance) and of its draft.
struct SpecRoundRecord {
  int width = 0, accepted = 0, accepted_all = 0;
  float verify_ms = 0, draft_ms = 0;
};

struct GenerateStats {
  int prompt_tokens = 0, reused_tokens = 0, generated_tokens = 0;
  Reuse reuse = Reuse::None;
  double prefill_seconds = 0, decode_seconds = 0;
  int spec_rounds = 0, spec_accepted = 0;
  std::vector<SpecRoundRecord> spec_trace;  // forced replay only
  // Images: tokens of the prompt's images, how many images the vision tower encoded for this request (those
  // not inside the reused prefix) and its time (part of prefill_seconds).
  int image_tokens = 0, images_encoded = 0;
  double vision_seconds = 0;
};

struct RuntimeOptions {
  std::filesystem::path model_dir, ablation;  // empty ablation: original model
  std::filesystem::path es_weights;           // optional ES evolved weights overlay (.safetensors)
  int loop_passes = 3;                        // mid-stack loop passes for L6..17 (3 default, 4 or 5 for deeper thinking)
  int max_ctx = 65536;
  // Tokens per prefill chunk. 3072 (the largest the sliding attention takes) reads a long prompt 6-10% faster
  // than 2048 for 0.38 GB more scratch; 1024 saves ~0.75 GB of primary GPU scratch.
  int prefill_chunk = 3072;
  // Max global ring slots for the DSpark speculative drafter (<= 65536; 8192 saves ~0.24 GB with zero target loss).
  int draft_ctx = 65536;
  bool dense_fp8 = true, kv_fp8 = false, kv_tq4 = false, kv_loopdelta = false, kv_sidecar = false, spec = false,
       spec_tree = false;
  // Keep embed.weight (0.93 GB BF16) in pinned CPU RAM via zero-copy PCIe reads (bit-exact, <2 us/step).
  bool embed_cpu = false;
  // Requantize up to N of the 4 MXFP8 MoE layers (L20..23) to NVFP4 on load (0 = off, 3 = L20..22, 4 = L20..23).
  int experts_fp4 = 0;
  // Optional compressed MoE expert pack (.safetensors with VQ2/OQ3/NVFP4 per-layer expert overrides + codebooks).
  std::filesystem::path experts_quant;
  float spec_threshold = 0.8f;
  // Conversation parking: device memory (MiB) for the checkpoints of conversations displaced by another
  // one, least recently used evicted, all released when a device allocation fails; 0 disables; negative:
  // min(3072, free memory after start-up - 4096), at least 0.
  int park_mb = -1;
  // Image input: load the vision tower (636 MB of the checkpoint, resident) and accept prompts with images.
  bool vision = false;
  // Opt-in AF_UNIX SOCK_DGRAM socket path to stream 4-depth residual taps (bf16 [4, H]) per step; empty = off.
  std::string tap_socket;
  // Optional initial affect/concept steering vector (.safetensors) & signed strength.
  std::filesystem::path steering;
  float steering_strength = 0.0f;
  // Optional initial L5 Modality Bus Ridge adapter (.safetensors) and frozen Whisper encoder (.safetensors).
  std::filesystem::path audio_adapter;
  std::filesystem::path audio_encoder;
  // Start unloaded (0 B GPU VRAM allocated until Generator::load() is called).
  bool start_unloaded = false;
};

struct SteeringLayerSpec {
  std::string path;           // .safetensors with steer.bias [V, H] and/or steer.cohen_d [V, H]
  float strength = 0.0f;      // signed multiplier (-3.0 .. +3.0); 0 = off
  std::string mode = "both";  // "both" | "bias" | "neurons"
  int top_k = 512;            // top-K |cohen_d| neurons per concept when mode uses sparse neurons
  int visit_min = 0;          // inclusive visit range filter
  int visit_max = 71;         // inclusive visit range filter
};

struct SteeringConfig {
  std::vector<SteeringLayerSpec> layers;
};

// Live zero-restart Vocab Surgery ("Lexotomy") on W_U (unembed, "Mouth") and W_E (embed, "Ears").
// Supports multiplicative 1-row/2-row CoT compute control, tail-lexicon scaling, W_U row-grafting,
// W_E semantic aliasing / unused-slot implants, and asymmetric language firewalls (< 1 ms, reversible).
struct LexotomyOp {
  std::string kind;               // "wu_scale" | "wu_graft" | "we_scale" | "we_blend"
  std::string label;              // optional human-readable tag (e.g. "De-Slopify", "US->UK")
  std::vector<std::int32_t> ids;  // target token ids for wu_scale / we_scale
  std::int32_t src = -1;          // source token id for wu_graft / we_blend
  std::int32_t dst = -1;          // destination token id for wu_graft / we_blend
  float alpha = 1.0f;             // scale multiplier (wu_scale/we_scale), dst gain (wu_graft), blend weight (we_blend)
  float beta = 0.0f;              // residual source scale for wu_graft (0 = exact substitution)
};

struct LexotomyConfig {
  float cot_alpha = 1.0f;        // 1-Row CoT exit knob on W_U[200010] (<|end_message|>): 0.6 Deep .. 3.2 Turbo
  float cot_think_blend = 0.0f;  // 2-Row Dual-Interface knob: W_E[200008] <- (1-b)*W_E[200008] + b*W_E[200004]
  std::vector<LexotomyOp> ops;
};

struct LexotomyStats {
  int wu_rows_modified = 0;
  int we_rows_modified = 0;
  double apply_ms = 0.0;
  bool pending = false;
};

// --------------------------------------------------------------------------------------- L5 Modality Bus

struct BusAdapterInfo {
  bool loaded = false;
  bool encoder_loaded = false;
  std::string adapter_path;
  std::string encoder_path;
  std::string encoder_kind;  // e.g. "whisper"
  std::string label;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  int d_in = 0;
  int d_out = 2304;
  float ridge_alpha = 0.0f;
  int n_train = 0;
  float val_cos = 0.0f;
  float val_r2 = 0.0f;
  double load_ms = 0.0;
  std::string error;
};

struct BusCaptureRequest {
  std::vector<std::int32_t> prompt_ids;
  std::vector<PromptPatch> patches;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  std::vector<int> positions;           // empty => capture all prompt positions
  std::vector<std::int32_t> logit_ids;  // optional token ids whose next-token logits to return
};

struct BusCaptureResult {
  bool ok = false;
  std::string error;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int rows = 0;
  int hidden = 2304;
  std::vector<std::uint16_t> bf16;      // [rows * hidden]
  std::vector<float> logit_values;      // matching request.logit_ids
  std::vector<std::int32_t> top_ids;    // top-8 next-token ids
  std::vector<float> top_logits;        // top-8 next-token logits
  double capture_ms = 0.0;
};

struct BusOracleProbe {
  std::string name;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  double oracle_margin = 0.0;
  double patched_margin = 0.0;
  double null_margin = 0.0;
  double recovery = 0.0;  // (patched - null) / (oracle - null)
  double flip_acc = 0.0;  // fraction of symmetric pairs correctly flipped
};

struct BusOracleResult {
  bool ok = false;
  std::string error;
  int n_pairs = 0;
  double elapsed_ms = 0.0;
  std::vector<BusOracleProbe> probes;
};

struct BusFitSample {
  std::string text;
  std::vector<std::int32_t> prompt_ids;  // tokenized text prompt; target span is [span_begin, span_end)
  int span_begin = 0;
  int span_end = 0;
  std::string audio_path;                // optional WAV path
  std::vector<float> pcm16k;             // optional in-memory 16kHz mono PCM [-1, 1]
};

struct BusFitRequest {
  std::string encoder_path;
  std::string out_path;
  std::string label;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  float ridge_alpha = 0.0f;  // <= 0 => automatic GCV / validation grid search
  bool auto_load = true;
  std::vector<BusFitSample> samples;
};

struct BusFitResult {
  bool ok = false;
  std::string error;
  std::string adapter_path;
  std::string encoder_path;
  std::string label;
  int layer = 5;
  PatchPoint point = PatchPoint::PostLayer;
  int slots = 4;
  int n_train = 0;
  int n_val = 0;
  float ridge_alpha = 0.0f;
  float val_cos = 0.0f;
  float val_r2 = 0.0f;
  double encode_ms = 0.0;
  double capture_ms = 0.0;
  double solve_ms = 0.0;
  double total_ms = 0.0;
};

struct BusAudioEncodeResult {
  bool ok = false;
  std::string error;
  PromptPatch patch;
  int chunks = 1;
  bool placebo = false;
  double duration_sec = 0.0;
  double encode_ms = 0.0;
  float l5_rms = 0.0f;
};

class Generator {
 public:
  virtual ~Generator() = default;
  virtual std::string model_id() const = 0;  // "inkling-2-mini-abliterated" with an ablation, else "inkling-2-mini"
  virtual int max_model_len() const = 0;     // = max_ctx
  // One request at a time. Emits sampled tokens in order through on_tokens (a speculative round emits several);
  // stops after a token in stop_ids, after max_new_tokens, or when on_tokens returns false (cancel).
  // Throws std::invalid_argument when the prompt does not fit max_ctx (reserve as engine.py does).
  virtual GenerateStats generate(std::span<const int32_t> prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;
  // The same for a prompt with images and/or mid-layer latent patches.
  virtual GenerateStats generate(const Prompt& prompt, int max_new_tokens, const Sampling& sampling,
                                 std::span<const int32_t> stop_ids,
                                 const std::function<bool(std::span<const int32_t>)>& on_tokens) {
    if (!prompt.images.empty()) throw std::invalid_argument("this generator does not take images");
    if (!prompt.patches.empty()) throw std::invalid_argument("this generator does not take latent patches");
    return generate(prompt.ids, max_new_tokens, sampling, stop_ids, on_tokens);
  }
  virtual bool supports_images() const { return false; }
  virtual bool supports_bus() const { return false; }
  // Hot-swap live affect/concept steering vectors & sparse neuron gains (<0.1ms GPU upload, zero restart).
  virtual void set_steering(const SteeringConfig& cfg) { (void)cfg; }
  virtual SteeringConfig get_steering() const { return {}; }
  // Hot-swap live Vocab Surgery ("Lexotomy") on W_U and W_E (<1ms, 100% reversible, CUDA-graph safe).
  virtual LexotomyStats set_lexotomy(const LexotomyConfig& cfg) { (void)cfg; return {}; }
  virtual LexotomyConfig get_lexotomy() const { return {}; }
  virtual LexotomyStats get_lexotomy_stats() const { return {}; }
  // L5 Modality Bus: adapter hot-swap, native audio encoding, layer activation capture, and closed-form Ridge fitting.
  virtual BusAdapterInfo set_bus_adapter(const std::string& adapter_path, const std::string& encoder_path = {}) {
    (void)adapter_path;
    (void)encoder_path;
    BusAdapterInfo info;
    info.error = "modality bus not supported by this generator";
    return info;
  }
  virtual BusAdapterInfo get_bus_adapter() const { return {}; }
  virtual BusAudioEncodeResult encode_bus_audio(std::span<const float> pcm16k, int chunks = 1, bool placebo = false) {
    (void)pcm16k;
    (void)chunks;
    (void)placebo;
    BusAudioEncodeResult r;
    r.error = "modality bus not supported by this generator";
    return r;
  }
  virtual BusAudioEncodeResult encode_bus_audio_bytes(std::span<const std::uint8_t> bytes, std::string_view format,
                                                      int chunks = 1, bool placebo = false) {
    (void)bytes;
    (void)format;
    (void)chunks;
    (void)placebo;
    BusAudioEncodeResult r;
    r.error = "modality bus not supported by this generator";
    return r;
  }
  virtual std::vector<std::uint8_t> make_bus_test_wav(std::string_view preset) const {
    (void)preset;
    return {};
  }
  virtual std::string default_bus_encoder_path() const { return {}; }
  virtual std::vector<std::pair<std::string, std::vector<float>>> make_bus_builtin_corpus(int seed = 42) const {
    (void)seed;
    return {};
  }
  virtual BusCaptureResult capture_bus(const BusCaptureRequest& req) {
    (void)req;
    BusCaptureResult r;
    r.error = "modality bus capture not supported by this generator";
    return r;
  }
  virtual BusFitResult fit_bus_adapter(const BusFitRequest& req) {
    (void)req;
    BusFitResult r;
    r.error = "modality bus fitting not supported by this generator";
    return r;
  }
  // GPU residency lifecycle (serialized with generate() by Scheduler; default: always resident).
  virtual bool is_loaded() const { return true; }
  virtual void load() {}
  virtual void unload() {}
};

std::unique_ptr<Generator> make_generator(const RuntimeOptions& options);  // the model (ingine_model)

}  // namespace ingine::model
