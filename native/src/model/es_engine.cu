// Evolution Strategies (Philox-4x32-10 Gaussian + EGGROLL low-rank) GPU kernels and Safetensors overlay I/O.
#include "model/es_engine.h"

#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/dense/dense.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>

namespace ingine::model {
namespace {

// ---- Philox-4x32-10 counter-based PRNG (Salmon et al. 2011) + Box-Muller exact N(0, 1) ----

__device__ __forceinline__ uint4 philox4x32_10(std::uint32_t c0, std::uint32_t c1, std::uint32_t c2, std::uint32_t c3,
                                               std::uint32_t k0, std::uint32_t k1) {
  constexpr std::uint32_t M0 = 0xD2511F53u;
  constexpr std::uint32_t M1 = 0xCD9E8D57u;
  constexpr std::uint32_t W0 = 0x9E3779B9u;
  constexpr std::uint32_t W1 = 0xBB67AE85u;
#pragma unroll
  for (int r = 0; r < 10; ++r) {
    const std::uint32_t lo0 = c0 * M0;
    const std::uint32_t hi0 = __umulhi(c0, M0);
    const std::uint32_t lo1 = c2 * M1;
    const std::uint32_t hi1 = __umulhi(c2, M1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ float2 box_muller(std::uint32_t u0, std::uint32_t u1) {
  // Map uint32 -> (0, 1] strictly positive for logf
  const float f0 = (float(u0) + 1.0f) * (1.0f / 4294967296.0f);
  const float f1 = (float(u1) + 0.5f) * (1.0f / 4294967296.0f);
  const float r = sqrtf(-2.0f * logf(f0));
  float s, c;
  __sincosf(6.2831853071795864769f * f1, &s, &c);
  return make_float2(r * c, r * s);
}

// ---- Initialization kernels (copy active Weights into FP32 master) ----

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void fp8_rows_to_f32_kernel(const std::uint8_t* __restrict__ w, const float* __restrict__ scale, int rows,
                                       int cols, float* __restrict__ dst) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(rows) * cols;
  if (i < n) {
    const int r = static_cast<int>(i / cols);
    const float v = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(w[i]), __NV_E4M3)));
    dst[i] = v * scale[r];
  }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void scatter_fp8_rows_kernel(const std::uint8_t* __restrict__ src_w, const float* __restrict__ src_scale,
                                        const std::int32_t* __restrict__ row_ids, int K, int cols,
                                        std::uint8_t* __restrict__ dst_w, float* __restrict__ dst_scale) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(K) * cols;
  if (i >= n) return;
  const int k = static_cast<int>(i / cols);
  const int c = static_cast<int>(i - std::size_t(k) * cols);
  const int r = row_ids[k];
  dst_w[std::size_t(r) * cols + c] = src_w[i];
  if (c == 0) dst_scale[r] = src_scale[k];
}

__global__ void scatter_bf16_rows_kernel(const __nv_bfloat16* __restrict__ src_w,
                                         const std::int32_t* __restrict__ row_ids, int K, int cols,
                                         __nv_bfloat16* __restrict__ dst_w) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(K) * cols;
  if (i >= n) return;
  const int k = static_cast<int>(i / cols);
  const int c = static_cast<int>(i - std::size_t(k) * cols);
  dst_w[std::size_t(row_ids[k]) * cols + c] = src_w[i];
}

__global__ void gather_unembed_f32_kernel(const void* __restrict__ w, const float* __restrict__ scale, bool is_fp8,
                                          const std::int32_t* __restrict__ row_ids, int K, int cols,
                                          float* __restrict__ dst) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(K) * cols;
  if (i >= n) return;
  const int k = static_cast<int>(i / cols);
  const int c = static_cast<int>(i - std::size_t(k) * cols);
  const int r = row_ids[k];
  const std::size_t idx = std::size_t(r) * cols + c;
  if (is_fp8) {
    const std::uint8_t byte = static_cast<const std::uint8_t*>(w)[idx];
    const float v = __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(byte), __NV_E4M3)));
    dst[i] = v * scale[r];
  } else {
    dst[i] = __bfloat162float(static_cast<const __nv_bfloat16*>(w)[idx]);
  }
}

// ---- EGGROLL A/B factor generation ----

__global__ void gen_gaussian_f32_kernel(float* __restrict__ out, std::size_t n, std::uint64_t seed,
                                        std::uint32_t tag0, std::uint32_t tag1) {
  const std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i0 = pair * 2;
  if (i0 >= n) return;
  const uint4 r = philox4x32_10(static_cast<std::uint32_t>(pair), static_cast<std::uint32_t>(pair >> 32), tag0, tag1,
                                static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
  const float2 g = box_muller(r.x, r.y);
  out[i0] = g.x;
  if (i0 + 1 < n) out[i0 + 1] = g.y;
}

// ---- Perturb / sync master FP32 -> active FP32 and/or BF16 ----

__global__ void perturb_gaussian_kernel(const float* __restrict__ master, float* __restrict__ dst_f32,
                                        __nv_bfloat16* __restrict__ dst_bf16, std::size_t n, std::uint64_t seed,
                                        std::uint32_t tid, float scale) {
  const std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i0 = pair * 2;
  if (i0 >= n) return;
  float v0 = master[i0];
  float v1 = (i0 + 1 < n) ? master[i0 + 1] : 0.f;
  if (scale != 0.f) {
    const uint4 r = philox4x32_10(static_cast<std::uint32_t>(pair), static_cast<std::uint32_t>(pair >> 32), tid, 0u,
                                  static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
    const float2 g = box_muller(r.x, r.y);
    v0 = fmaf(scale, g.x, v0);
    v1 = fmaf(scale, g.y, v1);
  }
  if (dst_f32) {
    dst_f32[i0] = v0;
    if (i0 + 1 < n) dst_f32[i0 + 1] = v1;
  }
  if (dst_bf16) {
    dst_bf16[i0] = __float2bfloat16_rn(v0);
    if (i0 + 1 < n) dst_bf16[i0 + 1] = __float2bfloat16_rn(v1);
  }
}

__global__ void perturb_eggroll_kernel(const float* __restrict__ master, float* __restrict__ dst_f32,
                                       __nv_bfloat16* __restrict__ dst_bf16, const float* __restrict__ A,
                                       const float* __restrict__ B, int rows, int cols, int rank, float scale) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(rows) * cols;
  if (idx >= n) return;
  float v = master[idx];
  if (scale != 0.f) {
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx - std::size_t(r) * cols);
    const float* ar = A + std::size_t(r) * rank;
    const float* bc = B + std::size_t(c) * rank;
    float dot = 0.f;
    for (int k = 0; k < rank; ++k) dot = fmaf(ar[k], bc[k], dot);
    v = fmaf(scale, dot, v);
  }
  if (dst_f32) dst_f32[idx] = v;
  if (dst_bf16) dst_bf16[idx] = __float2bfloat16_rn(v);
}

// ---- Accumulate ES updates directly into FP32 master weights ----

__global__ void accum_gaussian_kernel(float* __restrict__ master, std::size_t n, std::uint64_t seed,
                                      std::uint32_t tid, float weight, float* __restrict__ sq_sum) {
  const std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t i0 = pair * 2;
  float local_sq = 0.f;
  if (i0 < n) {
    const uint4 r = philox4x32_10(static_cast<std::uint32_t>(pair), static_cast<std::uint32_t>(pair >> 32), tid, 0u,
                                  static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(seed >> 32));
    const float2 g = box_muller(r.x, r.y);
    const float d0 = weight * g.x;
    master[i0] += d0;
    local_sq += d0 * d0;
    if (i0 + 1 < n) {
      const float d1 = weight * g.y;
      master[i0 + 1] += d1;
      local_sq += d1 * d1;
    }
  }
  if (sq_sum) {
    for (int o = 16; o > 0; o >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, o);
    if ((threadIdx.x & 31) == 0 && local_sq != 0.f) atomicAdd(sq_sum, local_sq);
  }
}

__global__ void accum_eggroll_kernel(float* __restrict__ master, const float* __restrict__ A,
                                     const float* __restrict__ B, int rows, int cols, int rank, float weight,
                                     float* __restrict__ sq_sum) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = std::size_t(rows) * cols;
  float local_sq = 0.f;
  if (idx < n) {
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx - std::size_t(r) * cols);
    const float* ar = A + std::size_t(r) * rank;
    const float* bc = B + std::size_t(c) * rank;
    float dot = 0.f;
    for (int k = 0; k < rank; ++k) dot = fmaf(ar[k], bc[k], dot);
    const float d = weight * dot;
    master[idx] += d;
    local_sq = d * d;
  }
  if (sq_sum) {
    for (int o = 16; o > 0; o >>= 1) local_sq += __shfl_xor_sync(0xffffffffu, local_sq, o);
    if ((threadIdx.x & 31) == 0 && local_sq != 0.f) atomicAdd(sq_sum, local_sq);
  }
}

__global__ void slice_norm_sq_kernel(const float* __restrict__ w, const float* __restrict__ dw, std::size_t n,
                                     float* __restrict__ out_w_sq, float* __restrict__ out_dw_sq) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  float ws = 0.f, ds = 0.f;
  if (i < n) {
    const float a = w[i], b = dw[i];
    ws = a * a;
    ds = b * b;
  }
  for (int o = 16; o > 0; o >>= 1) {
    ws += __shfl_xor_sync(0xffffffffu, ws, o);
    ds += __shfl_xor_sync(0xffffffffu, ds, o);
  }
  if ((threadIdx.x & 31) == 0) {
    if (ws != 0.f) atomicAdd(out_w_sq, ws);
    if (ds != 0.f) atomicAdd(out_dw_sq, ds);
  }
}

__global__ void add_scaled_slice_kernel(float* __restrict__ w, const float* __restrict__ dw, float scale,
                                        std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) w[i] += scale * dw[i];
}

// ---- Exact per-row NLL and KL kernels (1 block of 256 threads per row) ----

__global__ void row_nll_kernel(const float* __restrict__ logits, const std::int32_t* __restrict__ targets, int V,
                               double* __restrict__ out_nll, bool atomic_accum) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + std::size_t(r) * V;

  float mx = -1e30f;
  for (int i = tid; i < V; i += 256) mx = fmaxf(mx, row[i]);
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm_mx[8];
  if ((tid & 31) == 0) sm_mx[tid >> 5] = mx;
  __syncthreads();
  if (tid < 8) {
    float v = sm_mx[tid];
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
    if (tid == 0) sm_mx[0] = v;
  }
  __syncthreads();
  const float row_max = sm_mx[0];

  double sum = 0.0;
  for (int i = tid; i < V; i += 256) sum += exp(double(row[i] - row_max));
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  __shared__ double sm_sum[8];
  if ((tid & 31) == 0) sm_sum[tid >> 5] = sum;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    for (int w = 0; w < 8; ++w) tot += sm_sum[w];
    const int tgt = targets[r];
    const double lse = double(row_max) + log(tot);
    const double val = (tgt >= 0 && tgt < V) ? (lse - double(row[tgt])) : 0.0;
    if (atomic_accum) {
      atomicAdd(out_nll, val);
    } else {
      out_nll[r] = val;
    }
  }
}

__global__ void row_kl_kernel(const float* __restrict__ p_logits, const float* __restrict__ q_logits, int V,
                              double* __restrict__ out_kl) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const float* pr = p_logits + std::size_t(r) * V;
  const float* qr = q_logits + std::size_t(r) * V;

  float mp = -1e30f, mq = -1e30f;
  for (int i = tid; i < V; i += 256) {
    mp = fmaxf(mp, pr[i]);
    mq = fmaxf(mq, qr[i]);
  }
  for (int o = 16; o > 0; o >>= 1) {
    mp = fmaxf(mp, __shfl_xor_sync(0xffffffffu, mp, o));
    mq = fmaxf(mq, __shfl_xor_sync(0xffffffffu, mq, o));
  }
  __shared__ float sm_p[8], sm_q[8];
  if ((tid & 31) == 0) {
    sm_p[tid >> 5] = mp;
    sm_q[tid >> 5] = mq;
  }
  __syncthreads();
  if (tid == 0) {
    float a = sm_p[0], b = sm_q[0];
    for (int w = 1; w < 8; ++w) {
      a = fmaxf(a, sm_p[w]);
      b = fmaxf(b, sm_q[w]);
    }
    sm_p[0] = a;
    sm_q[0] = b;
  }
  __syncthreads();
  const float max_p = sm_p[0], max_q = sm_q[0];

  double sp = 0.0, sq = 0.0, p_diff = 0.0;
  for (int i = tid; i < V; i += 256) {
    const double ep = exp(double(pr[i] - max_p));
    const double eq = exp(double(qr[i] - max_q));
    sp += ep;
    sq += eq;
    p_diff += ep * (double(pr[i] - max_p) - double(qr[i] - max_q));
  }
  for (int o = 16; o > 0; o >>= 1) {
    sp += __shfl_xor_sync(0xffffffffu, sp, o);
    sq += __shfl_xor_sync(0xffffffffu, sq, o);
    p_diff += __shfl_xor_sync(0xffffffffu, p_diff, o);
  }
  __shared__ double s_sp[8], s_sq[8], s_pd[8];
  if ((tid & 31) == 0) {
    s_sp[tid >> 5] = sp;
    s_sq[tid >> 5] = sq;
    s_pd[tid >> 5] = p_diff;
  }
  __syncthreads();
  if (tid == 0) {
    double tsp = 0.0, tsq = 0.0, tpd = 0.0;
    for (int w = 0; w < 8; ++w) {
      tsp += s_sp[w];
      tsq += s_sq[w];
      tpd += s_pd[w];
    }
    // KL(P || Q) = sum_i P_i * (log P_i - log Q_i) = (tpd / tsp) + log(tsq) - log(tsp)
    out_kl[r] = (tpd / tsp) + log(tsq) - log(tsp);
  }
}

unsigned grid_of(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }

}  // namespace

EsEngine::EsEngine(Weights& weights, EsTargetMask targets, EsMode mode, int eggroll_rank, cudaStream_t stream)
    : weights_(weights), mode_(mode), rank_(std::max(1, eggroll_rank)), norm_accum_(sizeof(float)) {
  std::uint32_t next_tid = 1;
  std::size_t max_fp8_elems = 0;
  int max_rows = 0, max_cols = 0;

  auto add_f32_bf16 = [&](const std::string& name, int rows, int cols, Tensor* tf32, Tensor* tbf16) {
    Entry e;
    e.name = name;
    e.rows = rows;
    e.cols = cols;
    e.tensor_id = next_tid++;
    const std::size_t n = std::size_t(rows) * cols;
    e.master_f32 = DeviceBuffer(n * sizeof(float));
    e.dst_f32 = tf32 ? static_cast<float*>(tf32->data) : nullptr;
    e.dst_bf16 = tbf16 ? static_cast<__nv_bfloat16*>(tbf16->data) : nullptr;
    if (e.dst_f32) {
      CUDA_CHECK(cudaMemcpyAsync(e.master_f32.p, e.dst_f32, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else if (e.dst_bf16) {
      bf16_to_f32_kernel<<<grid_of(n), 256, 0, stream>>>(e.dst_bf16, static_cast<float*>(e.master_f32.p), n);
    }
    max_rows = std::max(max_rows, rows);
    max_cols = std::max(max_cols, cols);
    entries_.push_back(std::move(e));
  };

  auto add_dense = [&](const std::string& name, Dense& d) {
    Entry e;
    e.name = name;
    e.rows = d.rows();
    e.cols = d.cols();
    e.tensor_id = next_tid++;
    const std::size_t n = std::size_t(e.rows) * e.cols;
    e.master_f32 = DeviceBuffer(n * sizeof(float));
    if (d.fp8()) {
      e.dst_fp8_w = d.w.data;
      e.dst_fp8_scale = static_cast<float*>(d.scale.data);
      fp8_rows_to_f32_kernel<<<grid_of(n), 256, 0, stream>>>(
          static_cast<const std::uint8_t*>(d.w.data), e.dst_fp8_scale, e.rows, e.cols,
          static_cast<float*>(e.master_f32.p));
      max_fp8_elems = std::max(max_fp8_elems, n);
    } else {
      e.dst_bf16 = static_cast<__nv_bfloat16*>(d.w.data);
      bf16_to_f32_kernel<<<grid_of(n), 256, 0, stream>>>(e.dst_bf16, static_cast<float*>(e.master_f32.p), n);
    }
    max_rows = std::max(max_rows, e.rows);
    max_cols = std::max(max_cols, e.cols);
    entries_.push_back(std::move(e));
  };

  for (int l = 0; l < LAYERS; ++l) {
    Layer& layer = weights_.layers[l];
    const std::string p = "es.layer." + std::to_string(l) + ".";
    if (targets.routers) {
      add_f32_bf16(p + "router", EXPERTS, HIDDEN, &layer.router, &layer.router_bf16);
      add_f32_bf16(p + "router_bias", 1, EXPERTS, &layer.router_bias, nullptr);
    }
    if (targets.gates && layer.loop) {
      add_f32_bf16(p + "qkv_gate_down", 3 * GATE_RANK, 2 * HIDDEN, nullptr, &layer.qkv_gate_down);
      add_f32_bf16(p + "qkv_gate_forget", 3 * HIDDEN, GATE_RANK, &layer.qkv_gate_forget, &layer.qkv_gate_forget16);
      add_f32_bf16(p + "qkv_gate_gain", 3 * HIDDEN, GATE_RANK, &layer.qkv_gate_gain, &layer.qkv_gate_gain16);
      add_f32_bf16(p + "mlp1_gate_down", GATE_RANK, 2 * HIDDEN, nullptr, &layer.mlp1_gate_down);
      add_f32_bf16(p + "mlp1_gate_forget", HIDDEN, GATE_RANK, &layer.mlp1_gate_forget, &layer.mlp1_gate_forget16);
      add_f32_bf16(p + "mlp1_gate_gain", HIDDEN, GATE_RANK, &layer.mlp1_gate_gain, &layer.mlp1_gate_gain16);
    }
    if (targets.attn_wo || (targets.attn_wo_top && l >= 16)) add_dense(p + "wo", layer.wo);
    if (targets.attn_wproj) add_dense(p + "wproj", layer.wproj);
  }
  if (targets.gates) {
    add_f32_bf16("es.message_queries", 12 * 4, HIDDEN, &weights_.message_queries, nullptr);
  }

  if (max_fp8_elems > 0) wscratch_bf16_ = DeviceBuffer(max_fp8_elems * sizeof(__nv_bfloat16));
  if (mode_ == EsMode::Eggroll && max_rows > 0 && max_cols > 0) {
    egg_a_ = DeviceBuffer(std::size_t(max_rows) * rank_ * sizeof(float));
    egg_b_ = DeviceBuffer(std::size_t(max_cols) * rank_ * sizeof(float));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

EsEngine::~EsEngine() = default;

EsStats EsEngine::stats() const {
  EsStats s;
  s.num_tensors = entries_.size();
  for (const Entry& e : entries_) {
    const std::size_t n = std::size_t(e.rows) * e.cols;
    s.num_params += n;
    s.master_bytes += n * sizeof(float);
  }
  return s;
}

void EsEngine::gen_eggroll_ab(std::uint64_t seed, std::uint32_t tid, int rows, int cols, cudaStream_t stream) {
  const std::size_t na = std::size_t(rows) * rank_;
  const std::size_t nb = std::size_t(cols) * rank_;
  gen_gaussian_f32_kernel<<<grid_of((na + 1) / 2), 256, 0, stream>>>(static_cast<float*>(egg_a_.p), na, seed, tid, 1u);
  gen_gaussian_f32_kernel<<<grid_of((nb + 1) / 2), 256, 0, stream>>>(static_cast<float*>(egg_b_.p), nb, seed, tid, 2u);
}

void EsEngine::sync_entry(const Entry& e, std::uint64_t seed, float scale, cudaStream_t stream) {
  const std::size_t n = std::size_t(e.rows) * e.cols;
  __nv_bfloat16* bf_dst = e.dst_fp8_w ? static_cast<__nv_bfloat16*>(wscratch_bf16_.p) : e.dst_bf16;
  const bool use_egg = (mode_ == EsMode::Eggroll && scale != 0.f && e.rows >= 16 && e.cols >= 16);
  if (use_egg) {
    gen_eggroll_ab(seed, e.tensor_id, e.rows, e.cols, stream);
    const float eff_scale = scale / std::sqrt(float(rank_));
    perturb_eggroll_kernel<<<grid_of(n), 256, 0, stream>>>(
        static_cast<const float*>(e.master_f32.p), e.dst_f32, bf_dst, static_cast<const float*>(egg_a_.p),
        static_cast<const float*>(egg_b_.p), e.rows, e.cols, rank_, eff_scale);
  } else {
    perturb_gaussian_kernel<<<grid_of((n + 1) / 2), 256, 0, stream>>>(
        static_cast<const float*>(e.master_f32.p), e.dst_f32, bf_dst, n, seed, e.tensor_id, scale);
  }
  if (e.dst_fp8_w) {
    kernels::dense::fp8_rows(bf_dst, e.rows, e.cols, e.dst_fp8_w, e.dst_fp8_scale, stream);
  }
}

void EsEngine::perturb(std::uint64_t seed, float sigma, float sign, cudaStream_t stream) {
  const float scale = sign * sigma;
  for (const Entry& e : entries_) sync_entry(e, seed, scale, stream);
  CUDA_CHECK(cudaGetLastError());
}

double EsEngine::update(const std::vector<EsWeightedSeed>& updates, cudaStream_t stream) {
  CUDA_CHECK(cudaMemsetAsync(norm_accum_.p, 0, sizeof(float), stream));
  float* sq = static_cast<float*>(norm_accum_.p);
  for (Entry& e : entries_) {
    const std::size_t n = std::size_t(e.rows) * e.cols;
    const bool use_egg = (mode_ == EsMode::Eggroll && e.rows >= 16 && e.cols >= 16);
    for (const EsWeightedSeed& u : updates) {
      if (u.weight == 0.f) continue;
      if (use_egg) {
        gen_eggroll_ab(u.seed, e.tensor_id, e.rows, e.cols, stream);
        const float eff_w = u.weight / std::sqrt(float(rank_));
        accum_eggroll_kernel<<<grid_of(n), 256, 0, stream>>>(
            static_cast<float*>(e.master_f32.p), static_cast<const float*>(egg_a_.p),
            static_cast<const float*>(egg_b_.p), e.rows, e.cols, rank_, eff_w, sq);
      } else {
        accum_gaussian_kernel<<<grid_of((n + 1) / 2), 256, 0, stream>>>(
            static_cast<float*>(e.master_f32.p), n, u.seed, e.tensor_id, u.weight, sq);
      }
    }
    sync_entry(e, 0, 0.f, stream);
  }
  float h_sq = 0.f;
  CUDA_CHECK(cudaMemcpyAsync(&h_sq, sq, sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return std::sqrt(double(h_sq));
}

void EsEngine::save_safetensors(const std::filesystem::path& path, cudaStream_t stream) const {
  CUDA_CHECK(cudaStreamSynchronize(stream));
  nlohmann::ordered_json hdr;
  hdr["__metadata__"] = {{"format", "squidling-es-v1"}, {"dtype", "F32"}};
  std::uint64_t off = 0;
  for (const Entry& e : entries_) {
    const std::uint64_t bytes = std::uint64_t(e.rows) * std::uint64_t(e.cols) * 4ull;
    hdr[e.name] = {{"dtype", "F32"}, {"shape", {e.rows, e.cols}}, {"data_offsets", {off, off + bytes}}};
    off += bytes;
  }
  if (!sparse_unembed_ids_.empty()) {
    const std::uint64_t id_bytes = std::uint64_t(sparse_unembed_ids_.size()) * 4ull;
    hdr["es.unembed.row_ids"] = {{"dtype", "I32"},
                                 {"shape", {int(sparse_unembed_ids_.size())}},
                                 {"data_offsets", {off, off + id_bytes}}};
    off += id_bytes;
    const std::uint64_t row_bytes = std::uint64_t(sparse_unembed_ids_.size()) * std::uint64_t(HIDDEN) * 4ull;
    hdr["es.unembed.rows"] = {{"dtype", "F32"},
                              {"shape", {int(sparse_unembed_ids_.size()), HIDDEN}},
                              {"data_offsets", {off, off + row_bytes}}};
    off += row_bytes;
  }
  std::string hdr_str = hdr.dump();
  while (hdr_str.size() % 8 != 0) hdr_str.push_back(' ');
  const std::uint64_t hdr_len = hdr_str.size();

  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  const std::filesystem::path tmp = path.string() + ".tmp";
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("EsEngine::save_safetensors: cannot open " + tmp.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr_str.data(), std::streamsize(hdr_str.size()));

  std::vector<float> buf;
  for (const Entry& e : entries_) {
    const std::size_t n = std::size_t(e.rows) * e.cols;
    buf.resize(n);
    CUDA_CHECK(cudaMemcpy(buf.data(), e.master_f32.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(n * sizeof(float)));
  }
  if (!sparse_unembed_ids_.empty()) {
    out.write(reinterpret_cast<const char*>(sparse_unembed_ids_.data()),
              std::streamsize(sparse_unembed_ids_.size() * sizeof(std::int32_t)));
    out.write(reinterpret_cast<const char*>(sparse_unembed_rows_.data()),
              std::streamsize(sparse_unembed_rows_.size() * sizeof(float)));
  }
  out.close();
  if (!out) throw std::runtime_error("EsEngine::save_safetensors: write failed for " + tmp.string());
  std::filesystem::rename(tmp, path);
}

void EsEngine::load_safetensors(const std::filesystem::path& path, cudaStream_t stream) {
  SafetensorsFile sf(path);
  std::vector<float> buf;
  for (Entry& e : entries_) {
    const SafetensorsTensor* t = sf.find(e.name);
    if (!t) continue;
    const std::size_t n = std::size_t(e.rows) * e.cols;
    if (t->dtype != "F32" || std::size_t(t->numel()) != n) {
      throw std::runtime_error("EsEngine::load_safetensors: shape/dtype mismatch for " + e.name);
    }
    buf.resize(n);
    sf.read(*t, buf.data());
    CUDA_CHECK(cudaMemcpyAsync(e.master_f32.p, buf.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
    sync_entry(e, 0, 0.f, stream);
  }
  const SafetensorsTensor* t_ids = sf.find("es.unembed.row_ids");
  const SafetensorsTensor* t_rows = sf.find("es.unembed.rows");
  if (t_ids && t_rows) {
    const std::size_t K = static_cast<std::size_t>(t_ids->numel());
    if (t_ids->dtype != "I32" || t_rows->dtype != "F32" || static_cast<std::size_t>(t_rows->numel()) != K * HIDDEN) {
      throw std::runtime_error("EsEngine::load_safetensors: invalid es.unembed.* tensors");
    }
    std::vector<std::int32_t> rids(K);
    std::vector<float> rows(K * HIDDEN);
    sf.read(*t_ids, rids.data());
    sf.read(*t_rows, rows.data());
    set_sparse_unembed_rows(rids, rows, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

double EsEngine::apply_delta_slice(const std::string& name, int row_off, int rows, int cols, const float* dW_dev,
                                   float max_rel, cudaStream_t stream) {
  Entry* target = nullptr;
  for (Entry& e : entries_) {
    if (e.name == name) {
      target = &e;
      break;
    }
  }
  if (!target) return 0.0;
  if (target->cols != cols || row_off < 0 || row_off + rows > target->rows) {
    throw std::invalid_argument("apply_delta_slice: shape mismatch for " + name);
  }
  const std::size_t n = std::size_t(rows) * cols;
  float* w_ptr = static_cast<float*>(target->master_f32.p) + std::size_t(row_off) * cols;
  DeviceBuffer norms(2 * sizeof(float));
  CUDA_CHECK(cudaMemsetAsync(norms.p, 0, 2 * sizeof(float), stream));
  float* d_norms = static_cast<float*>(norms.p);
  slice_norm_sq_kernel<<<grid_of(n), 256, 0, stream>>>(w_ptr, dW_dev, n, d_norms, d_norms + 1);
  float h_norms[2] = {0.f, 0.f};
  CUDA_CHECK(cudaMemcpyAsync(h_norms, d_norms, 2 * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const double w_norm = std::sqrt(double(h_norms[0])) + 1e-12;
  const double dw_norm = std::sqrt(double(h_norms[1]));
  if (!std::isfinite(dw_norm) || dw_norm == 0.0) return 0.0;
  const double rel = dw_norm / w_norm;
  const float scale = (max_rel > 0.f && rel > double(max_rel)) ? float(double(max_rel) / rel) : 1.0f;
  add_scaled_slice_kernel<<<grid_of(n), 256, 0, stream>>>(w_ptr, dW_dev, scale, n);
  sync_entry(*target, 0, 0.f, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return std::min(rel, max_rel > 0.f ? double(max_rel) : rel);
}

void EsEngine::set_sparse_unembed_rows(const std::vector<std::int32_t>& row_ids, const std::vector<float>& rows_f32,
                                       cudaStream_t stream) {
  if (rows_f32.size() != row_ids.size() * std::size_t(HIDDEN)) {
    throw std::invalid_argument("set_sparse_unembed_rows: rows_f32 size mismatch");
  }
  sparse_unembed_ids_ = row_ids;
  sparse_unembed_rows_ = rows_f32;
  write_sparse_unembed_rows(weights_, row_ids, rows_f32, stream);
}

void write_sparse_unembed_rows(Weights& weights, const std::vector<std::int32_t>& row_ids,
                               const std::vector<float>& rows_f32, cudaStream_t stream) {
  if (row_ids.empty()) return;
  const int K = int(row_ids.size());
  const std::size_t n = std::size_t(K) * HIDDEN;
  DeviceBuffer d_ids(std::size_t(K) * sizeof(std::int32_t));
  DeviceBuffer d_f32(n * sizeof(float));
  DeviceBuffer d_bf16(n * sizeof(__nv_bfloat16));
  CUDA_CHECK(cudaMemcpyAsync(d_ids.p, row_ids.data(), std::size_t(K) * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(d_f32.p, rows_f32.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  f32_to_bf16_kernel<<<grid_of(n), 256, 0, stream>>>(static_cast<const float*>(d_f32.p),
                                                     static_cast<__nv_bfloat16*>(d_bf16.p), n);
  if (weights.unembed.fp8()) {
    DeviceBuffer d_fp8(n);
    DeviceBuffer d_sc(std::size_t(K) * sizeof(float));
    kernels::dense::fp8_rows(static_cast<const __nv_bfloat16*>(d_bf16.p), K, HIDDEN, d_fp8.p,
                             static_cast<float*>(d_sc.p), stream);
    scatter_fp8_rows_kernel<<<grid_of(n), 256, 0, stream>>>(
        static_cast<const std::uint8_t*>(d_fp8.p), static_cast<const float*>(d_sc.p),
        static_cast<const std::int32_t*>(d_ids.p), K, HIDDEN, static_cast<std::uint8_t*>(weights.unembed.w.data),
        static_cast<float*>(weights.unembed.scale.data));
  } else {
    scatter_bf16_rows_kernel<<<grid_of(n), 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(d_bf16.p), static_cast<const std::int32_t*>(d_ids.p), K, HIDDEN,
        static_cast<__nv_bfloat16*>(weights.unembed.w.data));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<float> read_sparse_unembed_rows(const Weights& weights, const std::vector<std::int32_t>& row_ids,
                                            cudaStream_t stream) {
  if (row_ids.empty()) return {};
  const int K = int(row_ids.size());
  const std::size_t n = std::size_t(K) * HIDDEN;
  DeviceBuffer d_ids(std::size_t(K) * sizeof(std::int32_t));
  DeviceBuffer d_f32(n * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(d_ids.p, row_ids.data(), std::size_t(K) * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                             stream));
  gather_unembed_f32_kernel<<<grid_of(n), 256, 0, stream>>>(
      weights.unembed.w.data, weights.unembed.fp8() ? static_cast<const float*>(weights.unembed.scale.data) : nullptr,
      weights.unembed.fp8(), static_cast<const std::int32_t*>(d_ids.p), K, HIDDEN, static_cast<float*>(d_f32.p));
  std::vector<float> host(n);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), d_f32.p, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return host;
}

void EsEngine::snapshot_ram(cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(stream));
  ram_snapshot_.resize(entries_.size());
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const std::size_t n = std::size_t(entries_[i].rows) * entries_[i].cols;
    ram_snapshot_[i].resize(n);
    CUDA_CHECK(cudaMemcpy(ram_snapshot_[i].data(), entries_[i].master_f32.p, n * sizeof(float), cudaMemcpyDeviceToHost));
  }
}

void EsEngine::restore_ram(cudaStream_t stream) {
  if (ram_snapshot_.size() != entries_.size()) {
    throw std::runtime_error("EsEngine::restore_ram: no RAM snapshot taken");
  }
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const std::size_t n = std::size_t(entries_[i].rows) * entries_[i].cols;
    CUDA_CHECK(cudaMemcpyAsync(entries_[i].master_f32.p, ram_snapshot_[i].data(), n * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    sync_entry(entries_[i], 0, 0.f, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void apply_es_weights(Weights& weights, const std::filesystem::path& path, cudaStream_t stream) {
  if (path.empty()) return;
  SafetensorsFile sf(path);
  // Determine which target groups exist in the file so we only allocate needed scratch
  EsTargetMask mask{false, false, false, false, false};
  bool has_unembed = false;
  for (const std::string& name : sf.names()) {
    if (name.find(".router") != std::string::npos) mask.routers = true;
    else if (name.find("gate") != std::string::npos || name.find("message_queries") != std::string::npos)
      mask.gates = true;
    else if (name.find(".wo") != std::string::npos) mask.attn_wo = true;
    else if (name.find(".wproj") != std::string::npos) mask.attn_wproj = true;
    else if (name == "es.unembed.row_ids") has_unembed = true;
  }
  EsEngine es(weights, mask, EsMode::Gaussian, 1, stream);
  es.load_safetensors(path, stream);
  std::fprintf(stderr,
               "[es] loaded evolved weights overlay from %s (%zu dense tensors, %.1fM params, %zu sparse unembed rows)\n",
               path.c_str(), es.stats().num_tensors, double(es.stats().num_params) / 1e6,
               has_unembed ? es.sparse_unembed_ids().size() : std::size_t(0));
}

void accum_nll_from_logits(const float* logits, const std::int32_t* targets, int R, int V, double* accum_nll,
                           cudaStream_t stream) {
  if (R <= 0) return;
  row_nll_kernel<<<R, 256, 0, stream>>>(logits, targets, V, accum_nll, true);
  CUDA_CHECK(cudaGetLastError());
}

double sum_nll_from_logits(const float* logits, const std::int32_t* targets, int R, int V, cudaStream_t stream) {
  if (R <= 0) return 0.0;
  DeviceBuffer out(std::size_t(R) * sizeof(double));
  row_nll_kernel<<<R, 256, 0, stream>>>(logits, targets, V, static_cast<double*>(out.p), false);
  CUDA_CHECK(cudaGetLastError());
  std::vector<double> host(static_cast<std::size_t>(R));
  CUDA_CHECK(cudaMemcpyAsync(host.data(), out.p, std::size_t(R) * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  double tot = 0.0;
  for (double v : host) tot += v;
  return tot;
}

double mean_kl_from_logits(const float* base_logits, const float* cur_logits, int R, int V, cudaStream_t stream) {
  if (R <= 0) return 0.0;
  DeviceBuffer out(std::size_t(R) * sizeof(double));
  row_kl_kernel<<<R, 256, 0, stream>>>(base_logits, cur_logits, V, static_cast<double*>(out.p));
  CUDA_CHECK(cudaGetLastError());
  std::vector<double> host(static_cast<std::size_t>(R));
  CUDA_CHECK(cudaMemcpyAsync(host.data(), out.p, std::size_t(R) * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  double tot = 0.0;
  for (double v : host) tot += v;
  return tot / double(R);
}

}  // namespace ingine::model
