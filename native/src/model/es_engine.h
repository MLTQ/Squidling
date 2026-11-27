// Evolution Strategies (arXiv:2509.24372 + EGGROLL low-rank full-rank accumulation) engine for Squidling.
//
// Operates directly in-place on Squidling's live GPU Weights buffers (routers, looped cross-pass message
// gates, and/or attention dense projections wproj/wo) with FP32 master weights, so ALL captured CUDA graphs
// and --spec kernels run at 100% full speed (230-310 tok/s) with zero re-capture and zero inference penalty!
#pragma once

#include "core/arena.h"
#include "ingine/generator.h"
#include "model/model_data.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ingine::model {

enum class EsMode {
  Gaussian,  // Exact arXiv:2509.24372 full-rank Philox Gaussian perturbations
  Eggroll,   // Low-rank E = (1/sqrt(r)) A B^T perturbations accumulating into full-rank FP32 master weights
};

struct EsTargetMask {
  bool routers = true;   // 24x (router [128, H] + router_bias [128]): ~7.1M params, 28 MB FP32
  bool gates = true;     // 12x looped message gates + queries: ~28.3M params, 114 MB FP32
  bool attn_wo = false;  // 24x attention output projections wo [H, 3072]: ~170M params, 679 MB FP32
  bool attn_wo_top = false;  // Top 8 layers (L16..23) attention wo [H, 3072]: ~56.6M params, 226 MB FP32
  bool attn_wproj = false;   // 24x attention input projections wproj [R, H]: ~476M params, 1.91 GB FP32
};

struct EsWeightedSeed {
  std::uint64_t seed = 0;
  float weight = 0.f;  // e.g. lr * z_score / N (or lr * (R+ - R-) / (2 * N_pairs))
};

struct EsStats {
  std::size_t num_tensors = 0;
  std::size_t num_params = 0;
  std::size_t master_bytes = 0;
};

class EsEngine {
 public:
  EsEngine(Weights& weights, EsTargetMask targets, EsMode mode, int eggroll_rank, cudaStream_t stream);
  ~EsEngine();

  EsEngine(const EsEngine&) = delete;
  EsEngine& operator=(const EsEngine&) = delete;

  EsStats stats() const;

  // Perturbs live GPU Weights in-place from FP32 master: active = master + (sign * sigma) * E(seed).
  // Passing sign == 0.0f restores exact unperturbed master weights into active GPU buffers.
  void perturb(std::uint64_t seed, float sigma, float sign, cudaStream_t stream);

  // Applies the ES update directly to FP32 master weights: master += sum_k weight_k * E(seed_k),
  // then syncs the updated clean master weights into active GPU Weights. Returns L2 norm of delta.
  double update(const std::vector<EsWeightedSeed>& updates, cudaStream_t stream);

  // Saves current FP32 master weights as a portable Safetensors overlay (loadable via --es-weights).
  void save_safetensors(const std::filesystem::path& path, cudaStream_t stream) const;

  // Loads a Safetensors overlay into both FP32 master weights and live GPU Weights.
  void load_safetensors(const std::filesystem::path& path, cudaStream_t stream);

  // Adds a closed-form delta `dW_dev` (device FP32 [rows, cols]) to row slice [row_off .. row_off+rows)
  // of master entry `name` (clamped to ||dW||_F <= max_rel * ||W_orig||_F) and syncs live GPU Weights.
  // Returns the applied relative Frobenius norm ||dW||_F / ||W_orig||_F.
  double apply_delta_slice(const std::string& name, int row_off, int rows, int cols, const float* dW_dev,
                           float max_rel, cudaStream_t stream);

  // Instant host-RAM snapshot / restore of FP32 master weights (zero disk I/O for KL-guard rollback!).
  void snapshot_ram(cudaStream_t stream);
  void restore_ram(cudaStream_t stream);

  // Sparse skill-token readout rows in weights.unembed (FP32 master [K, HIDDEN] synced in-place into unembed).
  void set_sparse_unembed_rows(const std::vector<std::int32_t>& row_ids, const std::vector<float>& rows_f32,
                               cudaStream_t stream);
  const std::vector<std::int32_t>& sparse_unembed_ids() const { return sparse_unembed_ids_; }
  const std::vector<float>& sparse_unembed_rows() const { return sparse_unembed_rows_; }

 private:
  struct Entry {
    std::string name;
    int rows = 0;
    int cols = 0;  // total elements = rows * cols
    std::uint32_t tensor_id = 0;
    DeviceBuffer master_f32;  // FP32 [rows * cols]

    // Active GPU destinations (non-owning pointers into Weights)
    float* dst_f32 = nullptr;
    __nv_bfloat16* dst_bf16 = nullptr;
    void* dst_fp8_w = nullptr;
    float* dst_fp8_scale = nullptr;
  };

  void sync_entry(const Entry& e, std::uint64_t seed, float scale, cudaStream_t stream);
  void gen_eggroll_ab(std::uint64_t seed, std::uint32_t tid, int rows, int cols, cudaStream_t stream);

  Weights& weights_;
  EsMode mode_;
  int rank_;
  std::vector<Entry> entries_;
  DeviceBuffer wscratch_bf16_;  // [max_fp8_rows * max_fp8_cols] BF16 for fast fp8_rows re-quantization
  DeviceBuffer egg_a_, egg_b_;  // [max_rows * rank], [max_cols * rank] FP32 for EGGROLL
  DeviceBuffer norm_accum_;     // [1] FP32 for update L2 norm
  std::vector<std::vector<float>> ram_snapshot_;
  std::vector<std::int32_t> sparse_unembed_ids_;
  std::vector<float> sparse_unembed_rows_;  // [K * HIDDEN] FP32 host master
};

// Writes K sparse FP32 rows [K, HIDDEN] directly into weights.unembed (BF16 or per-row FP8 E4M3).
void write_sparse_unembed_rows(Weights& weights, const std::vector<std::int32_t>& row_ids,
                               const std::vector<float>& rows_f32, cudaStream_t stream);
// Reads K sparse FP32 rows [K, HIDDEN] from weights.unembed (dequantizing per-row FP8 or BF16).
std::vector<float> read_sparse_unembed_rows(const Weights& weights, const std::vector<std::int32_t>& row_ids,
                                            cudaStream_t stream);

// Loads an ES checkpoint (.safetensors created by EsEngine::save_safetensors) on top of base Weights
// and re-syncs all derived BF16/FP8 GPU buffers. Used by --es-weights in ingine-serve / bench / validate.
void apply_es_weights(Weights& weights, const std::filesystem::path& path, cudaStream_t stream);

// Accumulates exact per-token negative log-likelihood (-log softmax(logits[r])[targets[r]]) asynchronously
// into a single device double `*accum_nll` (zero host sync, zero alloc).
void accum_nll_from_logits(const float* logits, const std::int32_t* targets, int R, int V, double* accum_nll,
                           cudaStream_t stream);

// Computes exact per-token negative log-likelihood (-log softmax(logits[r])[targets[r]]) summed over R rows.
// logits: device fp32 [R, V], targets: device int32 [R]. Returns sum of NLLs on host.
double sum_nll_from_logits(const float* logits, const std::int32_t* targets, int R, int V, cudaStream_t stream);

// Computes exact mean KL(P_base || P_cur) across R rows of logits [R, V].
double mean_kl_from_logits(const float* base_logits, const float* cur_logits, int R, int V, cudaStream_t stream);

// High-level ES training session wrapping EngineGenerator + EsEngine + exact NLL / KL anchor scoring.
class EsSession {
 public:
  virtual ~EsSession() = default;
  virtual Generator& generator() = 0;
  virtual EsStats stats() const = 0;
  virtual void perturb(std::uint64_t seed, float sigma, float sign) = 0;
  virtual double update(const std::vector<EsWeightedSeed>& updates) = 0;
  virtual void save_safetensors(const std::filesystem::path& path) const = 0;
  virtual void load_safetensors(const std::filesystem::path& path) = 0;
  virtual void snapshot_ram() = 0;
  virtual void restore_ram() = 0;
  virtual void set_loop_passes(int passes) = 0;
  virtual int loop_passes() const = 0;
  // Exact zero-backprop sparse readout alignment on the unique target token rows of `weights.unembed`,
  // regularized by exact full-200K-vocab KL on anchor prompts + L2 tether to base weights.
  struct ReadoutItem {
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::int32_t> target_ids;
    float weight = 1.0f;
  };
  struct ReadoutResult {
    int num_skill_tokens = 0;
    int num_train_positions = 0;
    int num_anchor_positions = 0;
    double init_nll = 0.0;
    double final_nll = 0.0;
    double final_anchor_kl = 0.0;
    double delta_l2 = 0.0;
  };
  virtual ReadoutResult fit_unembed_skill(const std::vector<ReadoutItem>& items,
                                          const std::vector<std::vector<std::int32_t>>& anchor_prompts,
                                          const std::vector<std::int32_t>& allowed_token_ids, int steps, float lr,
                                          float kl_beta, float l2_reg) = 0;

  // Closed-form null-space Cholesky editing (FP-Solve & Null-Space Context Distillation, zero backprop!).
  struct FpSolveStats {
    int n_matrices = 0;
    double mean_rel = 0.0;
    double max_rel = 0.0;
    double sec = 0.0;
  };
  struct ContextDistillPair {
    std::vector<std::int32_t> teacher_ids;  // [system + SKILL.md + user + assistant]
    std::vector<std::int32_t> student_ids;  // [system (NO manual) + user + assistant]
    int tail_tokens = 0;                    // aligned trailing token count (user + assistant)
  };
  // Mode 1: Label-free 4-pass Banach fixed-point stabilization (contracts Pass 4 -> Pass 3, protects Passes 1..3).
  virtual FpSolveStats fp_solve_loop(const std::vector<std::vector<std::int32_t>>& cal_prompts, float lam_keep,
                                     float ridge_frac, float max_rel, int layer_lo, int layer_hi) = 0;
  // Mode 2: Closed-form null-space SKILL.md context distillation (teacher_ids -> student_ids, protects keep_prompts).
  virtual FpSolveStats fp_distill_context(const std::vector<ContextDistillPair>& pairs,
                                          const std::vector<std::vector<std::int32_t>>& keep_prompts, float lam_keep,
                                          float ridge_frac, float max_rel, int layer_lo, int layer_hi) = 0;
  // Mode 3: Analytic self-distillation of verified 4-pass activations back into native 3-pass weights.
  virtual FpSolveStats fp_distill_pass4_to_3(const std::vector<std::vector<std::int32_t>>& verified_seqs,
                                             const std::vector<std::vector<std::int32_t>>& keep_prompts,
                                             float lam_keep, float ridge_frac, float max_rel, int layer_lo,
                                             int layer_hi) = 0;
  // GPU activation capture for Affect Neuron & Concept Vector Discovery:
  // Pools post-MLP write y2 across response tokens [start_pos .. len-1] at every visit v.
  struct VisitCaptureItem {
    std::vector<std::int32_t> ids;
    int start_pos = 0;
  };
  struct VisitCaptureResult {
    int num_items = 0;
    int num_visits = 0;
    int hidden_dim = 0;
    std::vector<float> means;  // flat [num_items, num_visits, hidden_dim]
    double sec = 0.0;
  };
  virtual VisitCaptureResult capture_visit_means(const std::vector<VisitCaptureItem>& items) = 0;
  // Exact forward-pass mean NLL of target_ids given prompt_ids (no decode steps needed).
  virtual double score_nll(std::span<const std::int32_t> prompt_ids, std::span<const std::int32_t> target_ids) = 0;
  // Captures base-model logits on trailing positions of each prompt (stored in host RAM, 0 permanent VRAM).
  virtual int set_kl_anchors(const std::vector<std::vector<std::int32_t>>& prompts) = 0;
  // Computes exact mean KL(P_base || P_cur) over all captured anchor positions.
  virtual double eval_kl_anchors() = 0;
};

std::unique_ptr<EsSession> make_es_session(const RuntimeOptions& options, EsTargetMask targets, EsMode mode,
                                           int eggroll_rank);

}  // namespace ingine::model
