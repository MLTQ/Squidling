#include "model/model_kernels.h"

#include "core/device.h"

#include <cuda_fp8.h>
#include <cuda_fp16.h>

#include <stdexcept>

namespace ingine::model {
namespace {

__global__ void f32_to_bf16_rows_kernel(const float* __restrict__ src, int rows, int cols,
                                        __nv_bfloat16* __restrict__ dst, long long dst_stride) {
  const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
  if (i >= (long long)rows * cols) return;
  const long long r = i / cols, c = i % cols;
  dst[r * dst_stride + c] = __float2bfloat16_rn(src[i]);
}

constexpr int kThreads = 256;
constexpr int kMaxRows = 8;                      // widest decode call
constexpr int kRowVec = CONV_ROW_FLOATS / 4;     // float4 per visit across the four conv states (1664)
constexpr int kRingVec = KV_DIM * 2 / 16;        // uint4 per ring slot row (128)

// float4 q of [visit][k | v | attn | mlp] -> (tensor, visit, float4 column, float4 per row of the tensor)
struct ConvAt {
  int t, v, c, cols;
};
__device__ __forceinline__ ConvAt conv_at(int q) {
  const int v = q / kRowVec, c = q % kRowVec;
  constexpr int k4 = KV_DIM / 4, h4 = HIDDEN / 4;
  if (c < k4) return {0, v, c, k4};
  if (c < 2 * k4) return {1, v, c - k4, k4};
  if (c < 2 * k4 + h4) return {2, v, c - 2 * k4, h4};
  return {3, v, c - 2 * k4 - h4, h4};
}

__device__ __forceinline__ float4* conv_row(float* const* conv, const ConvAt& a, int row) {
  return reinterpret_cast<float4*>(conv[a.t]) + (std::size_t(a.v) * 3 + row) * a.cols + a.c;
}

__device__ __forceinline__ uint4* ring_row(__nv_bfloat16* ring, int r, int slot) {
  return reinterpret_cast<uint4*>(ring + (std::size_t(r) * WINDOW + slot) * KV_DIM);
}

unsigned blocks_for(long long items) { return unsigned((items + kThreads - 1) / kThreads); }

struct StepInputs {
  long long tokens[kMaxRows];
  long long pos;
  int m;
};

__global__ void set_step_inputs_kernel(StepInputs in, long long* __restrict__ token, long long* __restrict__ pos) {
  const int i = threadIdx.x;
  if (i < in.m) token[i] = in.tokens[i];
  if (i == 0) *pos = in.pos;
}

// items: conv row 0 (conv_vecs float4), ring k and v slots (ns * 2 * kRingVec uint4), ring positions (ns)
__global__ void chain_advance_kernel(const int* __restrict__ sampled, long long* __restrict__ token,
                                     long long* __restrict__ pos, int position, volatile int* host_token,
                                     StatePtrs st, StepUndo undo) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int ns = st.num_sliding;
  if (i == 0) {
    const int t = *sampled;
    *token = t;
    *pos = position;
    *host_token = t;
  }
  const int slot = position % WINDOW;
  if (i < conv_vecs) {
    const ConvAt a = conv_at(i);
    reinterpret_cast<float4*>(undo.conv)[i] = *conv_row(st.conv, a, 0);
    return;
  }
  int j = i - conv_vecs;
  if (j < ns * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      reinterpret_cast<uint4*>(undo.k)[r * kRingVec + k] = ring_row(st.k_ring, r, slot)[k];
    else
      reinterpret_cast<uint4*>(undo.v)[r * kRingVec + k - kRingVec] = ring_row(st.v_ring, r, slot)[k - kRingVec];
    return;
  }
  j -= ns * 2 * kRingVec;
  if (j < ns) undo.pos[j] = st.ring_pos[std::size_t(j) * WINDOW + slot];
}

__global__ void chain_undo_kernel(StatePtrs st, StepUndo undo, int position) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int ns = st.num_sliding;
  const int slot = position % WINDOW;
  if (i < conv_vecs) {
    const ConvAt a = conv_at(i);
    float4* r0 = conv_row(st.conv, a, 0);
    float4* r1 = conv_row(st.conv, a, 1);
    float4* r2 = conv_row(st.conv, a, 2);
    const float4 x0 = *r0, x1 = *r1;
    *r2 = x1;
    *r1 = x0;
    *r0 = reinterpret_cast<const float4*>(undo.conv)[i];
    return;
  }
  int j = i - conv_vecs;
  if (j < ns * 2 * kRingVec) {
    const int r = j / (2 * kRingVec), k = j % (2 * kRingVec);
    if (k < kRingVec)
      ring_row(st.k_ring, r, slot)[k] = reinterpret_cast<const uint4*>(undo.k)[r * kRingVec + k];
    else
      ring_row(st.v_ring, r, slot)[k - kRingVec] = reinterpret_cast<const uint4*>(undo.v)[r * kRingVec + k - kRingVec];
    return;
  }
  j -= ns * 2 * kRingVec;
  if (j < ns) st.ring_pos[std::size_t(j) * WINDOW + slot] = undo.pos[j];
}

// items: conv rows 1, 2 (2 * conv_vecs), ring k/v rows r < m (ns * m * 2 * kRingVec), positions (ns * m)
__global__ void verify_save_kernel(StatePtrs st, VerifyBackup bk, const long long* __restrict__ pos_dev,
                                   int pos_host, int m) {
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int ns = st.num_sliding;
  if (i < 2 * conv_vecs) {
    const int row = 1 + i / conv_vecs;
    const ConvAt a = conv_at(i % conv_vecs);
    *conv_row(bk.conv, a, row) = *conv_row(st.conv, a, row);
    return;
  }
  const int P = pos_dev ? int(*pos_dev) : pos_host;
  int j = i - 2 * conv_vecs;
  const int per_ring = m * 2 * kRingVec;
  if (j < ns * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * kRingVec), c = k % (2 * kRingVec);
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * kMaxRows + row) * kRingVec;
    if (c < kRingVec)
      reinterpret_cast<uint4*>(bk.k)[b + c] = ring_row(st.k_ring, r, slot)[c];
    else
      reinterpret_cast<uint4*>(bk.v)[b + c - kRingVec] = ring_row(st.v_ring, r, slot)[c - kRingVec];
    return;
  }
  j -= ns * per_ring;
  if (j < ns * m) {
    const int r = j / m, row = j % m;
    bk.pos[r * kMaxRows + row] = st.ring_pos[std::size_t(r) * WINDOW + (P + row) % WINDOW];
  }
}

struct Hist {
  const float* p[4];
};

// items: conv rows 0..2 (3 * conv_vecs), ring k/v rows r < m (only r >= commit restored), positions (ns * m)
__global__ void verify_rollback_kernel(StatePtrs st, VerifyBackup bk, Hist hist, const long long* __restrict__ pos_dev,
                                       int pos_host, const int* __restrict__ accepted_dev, int commit_host, int m) {
  const int commit = accepted_dev ? *accepted_dev + 1 : commit_host;
  if (commit >= m) return;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const int conv_vecs = st.num_visits * kRowVec;
  const int ns = st.num_sliding;
  if (i < 3 * conv_vecs) {
    const int j = i / conv_vecs, src = commit + j;
    const ConvAt a = conv_at(i % conv_vecs);
    const float4 x = src < 3 ? *conv_row(bk.conv, a, src)
                             : reinterpret_cast<const float4*>(hist.p[a.t])[(std::size_t(a.v) * m + src - 3) * a.cols + a.c];
    *conv_row(st.conv, a, j) = x;
    return;
  }
  const int P = pos_dev ? int(*pos_dev) : pos_host;
  int j = i - 3 * conv_vecs;
  const int per_ring = m * 2 * kRingVec;
  if (j < ns * per_ring) {
    const int r = j / per_ring, k = j % per_ring;
    const int row = k / (2 * kRingVec), c = k % (2 * kRingVec);
    if (row < commit) return;
    const int slot = (P + row) % WINDOW;
    const std::size_t b = (std::size_t(r) * kMaxRows + row) * kRingVec;
    if (c < kRingVec)
      ring_row(st.k_ring, r, slot)[c] = reinterpret_cast<const uint4*>(bk.k)[b + c];
    else
      ring_row(st.v_ring, r, slot)[c - kRingVec] = reinterpret_cast<const uint4*>(bk.v)[b + c - kRingVec];
    return;
  }
  j -= ns * per_ring;
  if (j < ns * m) {
    const int r = j / m, row = j % m;
    if (row >= commit) st.ring_pos[std::size_t(r) * WINDOW + (P + row) % WINDOW] = bk.pos[r * kMaxRows + row];
  }
}

__device__ __forceinline__ unsigned width_index(const Widths& widths, int m) {
  unsigned idx = 0;
  while (int(idx) < widths.n && widths.w[idx] != m) ++idx;
  return idx;  // widths.n (no body) if m is not a width
}

__global__ void verify_select_kernel(const float* __restrict__ conf, const int* __restrict__ drafts, float threshold,
                                     Widths widths, long long* __restrict__ token, int* __restrict__ m_out,
                                     cudaGraphConditionalHandle handle) {
  const int i = threadIdx.x;
  if (i < 7) token[1 + i] = drafts[i];
  if (i == 0) {
    int lead = 0;
    while (lead < 7 && conf[lead] > threshold) ++lead;
    int m = widths.w[widths.n - 1];
    for (int k = widths.n - 1; k >= 0; --k)
      if (widths.w[k] >= lead + 1) m = widths.w[k];
    *m_out = m;
    cudaGraphSetConditional(handle, width_index(widths, m));
  }
}

__global__ void width_select_kernel(const int* __restrict__ m, Widths widths, cudaGraphConditionalHandle handle) {
  cudaGraphSetConditional(handle, width_index(widths, *m));
}

__global__ void verify_publish_kernel(const int* __restrict__ m, const int* __restrict__ accepted,
                                      const int* __restrict__ next, const long long* __restrict__ token,
                                      volatile VerifyRecord* rec) {
  const int i = threadIdx.x;
  if (i < 7) rec->drafts[i] = int(token[1 + i]);
  if (i == 0) {
    rec->m = *m;
    rec->accepted = *accepted;
    if (next) rec->next = *next;
  }
}

StatePtrs checked(const StatePtrs& st) {
  for (float* c : st.conv)
    if (!c) throw std::invalid_argument("model kernels: null conv state");
  if (!st.k_ring || !st.v_ring || !st.ring_pos) throw std::invalid_argument("model kernels: null ring");
  return st;
}

}  // namespace

void f32_to_bf16_rows(const float* src, int rows, int cols, __nv_bfloat16* dst, std::int64_t dst_stride,
                      cudaStream_t stream) {
  const long long n = (long long)rows * cols;
  if (n == 0) return;
  f32_to_bf16_rows_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, rows, cols, dst, dst_stride);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__device__ __forceinline__ float e4m3_to_f32(std::uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

__device__ __forceinline__ float e8m0_to_f32(std::uint8_t s) {
  return s ? __uint_as_float(static_cast<std::uint32_t>(s) << 23) : __uint_as_float(0x00400000u);
}

__device__ __forceinline__ std::uint8_t quant_e2m1(float x) {
  const std::uint8_t sgn = (x < 0.f) ? 8u : 0u;
  const float a = fabsf(x);
  std::uint8_t mag;
  if (a < 1.75f) {
    if (a < 0.75f) mag = (a < 0.25f) ? 0u : 1u;
    else mag = (a < 1.25f) ? 2u : 3u;
  } else {
    if (a < 3.5f) mag = (a < 2.5f) ? 4u : 5u;
    else mag = (a < 5.0f) ? 6u : 7u;
  }
  return static_cast<std::uint8_t>(sgn | mag);
}

// Pass 1: 1 block (256 threads) per expert -> per-expert global amax -> outer factor = amax / (6 * 448).
__global__ void mxfp8_expert_amax_kernel(const std::uint8_t* __restrict__ mx_w,
                                         const std::uint8_t* __restrict__ mx_scale, int R, int K,
                                         float* __restrict__ nv_factor) {
  const int e = blockIdx.x;
  const int tid = threadIdx.x;
  const int blocks32 = R * (K / 32);
  const std::uint8_t* ew = mx_w + std::size_t(e) * R * K;
  const std::uint8_t* es = mx_scale + std::size_t(e) * blocks32;

  float mx = 0.f;
  for (int b = tid; b < blocks32; b += 256) {
    const float sc = e8m0_to_f32(es[b]);
    const std::uint8_t* wp = ew + std::size_t(b) * 32;
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) bmax = fmaxf(bmax, fabsf(e4m3_to_f32(wp[i])));
    mx = fmaxf(mx, bmax * sc);
  }
  // Block reduction
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = mx;
  __syncthreads();
  if (tid < 8) {
    float v = sm[tid];
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffu, v, o));
    if (tid == 0) nv_factor[e] = (v > 0.f) ? (v / (6.0f * 448.0f)) : 1.0f;
  }
}

// Pass 2: 1 thread per 16-element NVFP4 block -> E4M3 block scale + 8 packed E2M1 bytes.
__global__ void mxfp8_to_nvfp4_pack_kernel(const std::uint8_t* __restrict__ mx_w,
                                           const std::uint8_t* __restrict__ mx_scale, const float* __restrict__ factor,
                                           int E, int R, int K, std::uint8_t* __restrict__ nv_w,
                                           std::uint8_t* __restrict__ nv_scale) {
  const std::size_t total_blocks16 = std::size_t(E) * R * (K / 16);
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_blocks16) return;

  const std::size_t blocks16_per_e = std::size_t(R) * (K / 16);
  const int e = static_cast<int>(idx / blocks16_per_e);
  const float fac = factor[e];
  const float mx_sc = e8m0_to_f32(mx_scale[idx >> 1]);
  const std::uint8_t* src = mx_w + idx * 16;

  float v[16];
  float bmax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    v[i] = e4m3_to_f32(src[i]) * mx_sc;
    bmax = fmaxf(bmax, fabsf(v[i]));
  }
  const float raw_sc = (fac > 0.f) ? fminf(448.0f, bmax / (6.0f * fac)) : 0.f;
  const __nv_fp8_storage_t sc_fp8 = __nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3);
  nv_scale[idx] = static_cast<std::uint8_t>(sc_fp8);
  const float eff_sc = e4m3_to_f32(static_cast<std::uint8_t>(sc_fp8)) * fac;
  const float inv_sc = (eff_sc > 0.f) ? (1.0f / eff_sc) : 0.f;

  std::uint8_t* dst = nv_w + idx * 8;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint8_t c0 = quant_e2m1(v[2 * i] * inv_sc);
    const std::uint8_t c1 = quant_e2m1(v[2 * i + 1] * inv_sc);
    dst[i] = static_cast<std::uint8_t>(c0 | (c1 << 4));
  }
}

}  // namespace

void mxfp8_to_nvfp4(const void* mx_w, const void* mx_scale, int E, int R, int K, void* nv_w, void* nv_scale,
                    float* nv_factor, cudaStream_t stream) {
  mxfp8_expert_amax_kernel<<<E, 256, 0, stream>>>(static_cast<const std::uint8_t*>(mx_w),
                                                 static_cast<const std::uint8_t*>(mx_scale), R, K, nv_factor);
  const std::size_t total_blocks16 = std::size_t(E) * R * (K / 16);
  const unsigned grid = static_cast<unsigned>((total_blocks16 + 255) / 256);
  mxfp8_to_nvfp4_pack_kernel<<<grid, 256, 0, stream>>>(
      static_cast<const std::uint8_t*>(mx_w), static_cast<const std::uint8_t*>(mx_scale), nv_factor, E, R, K,
      static_cast<std::uint8_t*>(nv_w), static_cast<std::uint8_t*>(nv_scale));
  CUDA_CHECK(cudaGetLastError());
}

void set_step_inputs(const std::int32_t* tokens, int m, int position, std::int64_t* token, std::int64_t* pos,
                     cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("set_step_inputs: width out of range");
  StepInputs in{};
  for (int i = 0; i < m; ++i) in.tokens[i] = tokens[i];
  in.pos = position;
  in.m = m;
  set_step_inputs_kernel<<<1, 32, 0, stream>>>(in, reinterpret_cast<long long*>(token),
                                               reinterpret_cast<long long*>(pos));
  CUDA_CHECK(cudaGetLastError());
}

void chain_advance(const std::int32_t* sampled, std::int64_t* token, std::int64_t* pos, int position,
                   std::int32_t* host_token, const StatePtrs& st, const StepUndo& undo, cudaStream_t stream) {
  const long long conv_vecs = static_cast<long long>(st.num_visits) * kRowVec;
  const long long items = conv_vecs + static_cast<long long>(st.num_sliding) * (2 * kRingVec + 1);
  chain_advance_kernel<<<blocks_for(items), kThreads, 0, stream>>>(sampled, reinterpret_cast<long long*>(token),
                                                                   reinterpret_cast<long long*>(pos), position,
                                                                   host_token, checked(st), undo);
  CUDA_CHECK(cudaGetLastError());
}

void chain_undo(const StatePtrs& st, const StepUndo& undo, int position, cudaStream_t stream) {
  const long long conv_vecs = static_cast<long long>(st.num_visits) * kRowVec;
  const long long items = conv_vecs + static_cast<long long>(st.num_sliding) * (2 * kRingVec + 1);
  chain_undo_kernel<<<blocks_for(items), kThreads, 0, stream>>>(checked(st), undo, position);
  CUDA_CHECK(cudaGetLastError());
}

void verify_save(const StatePtrs& st, const VerifyBackup& bk, const std::int64_t* pos_dev, int pos_host, int m,
                 cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("verify_save: width out of range");
  const long long conv_vecs = static_cast<long long>(st.num_visits) * kRowVec;
  const long long items = 2LL * conv_vecs + static_cast<long long>(st.num_sliding) * m * (2 * kRingVec + 1);
  verify_save_kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      checked(st), bk, reinterpret_cast<const long long*>(pos_dev), pos_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_rollback(const StatePtrs& st, const VerifyBackup& bk, const float* const hist[4],
                     const std::int64_t* pos_dev, int pos_host, const std::int32_t* accepted_dev, int commit_host,
                     int m, cudaStream_t stream) {
  if (m < 1 || m > kMaxRows) throw std::invalid_argument("verify_rollback: width out of range");
  if (!accepted_dev && (commit_host < 1 || commit_host > m))
    throw std::invalid_argument("verify_rollback: commit out of range");
  const long long conv_vecs = static_cast<long long>(st.num_visits) * kRowVec;
  const long long items = 3LL * conv_vecs + static_cast<long long>(st.num_sliding) * m * (2 * kRingVec + 1);
  const Hist h{{hist[0], hist[1], hist[2], hist[3]}};
  verify_rollback_kernel<<<blocks_for(items), kThreads, 0, stream>>>(
      checked(st), bk, h, reinterpret_cast<const long long*>(pos_dev), pos_host, accepted_dev, commit_host, m);
  CUDA_CHECK(cudaGetLastError());
}

void verify_select(const float* conf, const std::int32_t* drafts, float threshold, const Widths& widths,
                   std::int64_t* token, std::int32_t* m_out, cudaGraphConditionalHandle handle, cudaStream_t stream) {
  if (widths.n < 1 || widths.n > 3) throw std::invalid_argument("verify_select: 1 to 3 widths");
  verify_select_kernel<<<1, 32, 0, stream>>>(conf, drafts, threshold, widths, reinterpret_cast<long long*>(token),
                                             m_out, handle);
  CUDA_CHECK(cudaGetLastError());
}

void width_select(const std::int32_t* m, const Widths& widths, cudaGraphConditionalHandle handle,
                  cudaStream_t stream) {
  width_select_kernel<<<1, 1, 0, stream>>>(m, widths, handle);
  CUDA_CHECK(cudaGetLastError());
}

void verify_publish(const std::int32_t* m, const std::int32_t* accepted, const std::int32_t* next,
                    const std::int64_t* token, VerifyRecord* rec, cudaStream_t stream) {
  verify_publish_kernel<<<1, 32, 0, stream>>>(m, accepted, next, reinterpret_cast<const long long*>(token), rec);
  CUDA_CHECK(cudaGetLastError());
}

namespace {

__global__ void apply_steering_kernel(float* __restrict__ y, int rows, int cols, const float* __restrict__ bias,
                                      const float* __restrict__ gain, const std::int32_t* __restrict__ active_flag) {
  if (*active_flag == 0) return;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % cols);
  y[idx] = fmaf(y[idx], 1.0f + gain[c], bias[c]);
}

__global__ void accum_rows_sum_kernel(const float* __restrict__ y, int start_row, int count, int cols,
                                      float* __restrict__ out_sum) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= cols) return;
  float acc = 0.0f;
  for (int r = 0; r < count; ++r) {
    acc += y[std::size_t(start_row + r) * cols + c];
  }
  out_sum[c] += acc;
}

}  // namespace

void apply_steering(float* y, int rows, int cols, const float* bias, const float* gain,
                    const std::int32_t* active_flag, cudaStream_t stream) {
  if (!bias || !gain || !active_flag || rows <= 0 || cols <= 0) return;
  const long long total = static_cast<long long>(rows) * cols;
  apply_steering_kernel<<<blocks_for(total), kThreads, 0, stream>>>(y, rows, cols, bias, gain, active_flag);
  CUDA_CHECK(cudaGetLastError());
}

void accum_rows_sum(const float* y, int start_row, int count, int cols, float* out_sum, cudaStream_t stream) {
  if (count <= 0 || cols <= 0) return;
  accum_rows_sum_kernel<<<blocks_for(cols), kThreads, 0, stream>>>(y, start_row, count, cols, out_sum);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace ingine::model
