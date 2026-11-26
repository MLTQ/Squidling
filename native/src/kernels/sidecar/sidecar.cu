// Split-Attention Multi-GPU Sidecar implementation (compiled for sm_75 + primary arch).
#include "kernels/sidecar/sidecar.h"

#include "core/device.h"
#include "kernels/common/loopdelta.cuh"
#include "kernels/common/tq4.cuh"

#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define SIDECAR_CPU_PAUSE() _mm_pause()
#else
#define SIDECAR_CPU_PAUSE() ((void)0)
#endif

namespace ingine::kernels::sidecar {
namespace {

using namespace nvcuda;

constexpr int HQ = 24;
constexpr int HKV = 8;
constexpr int GQA = HQ / HKV;  // 3
constexpr int D = 128;
constexpr int KV_DIM = HKV * D;  // 1024
constexpr int DREL = 16;
constexpr int EXT = 1024;
constexpr int MAX_M = 8;
constexpr int NUM_FULL = 8;
constexpr int MAX_SPLITS = 64;

constexpr int R_FULL = 8664;
constexpr int OFF_Q = 0;
constexpr int OFF_GATE = 3072;
constexpr int OFF_REL = 6144;
constexpr int OFF_SINK = 6528;
constexpr int OFF_K = 6552;
constexpr int OFF_V = 7576;
constexpr int OFF_KDYN = 8600;
constexpr int OFF_VDYN = 8632;

constexpr float CLIP_QK = 22.627416997969522f;
constexpr float CLIP_REL = 8.0f;
constexpr float INV_3 = 1.f / 3.f;
constexpr float LOG2E = 1.4426950408889634f;
constexpr float QSCALE = 0.08838834764831845f * LOG2E;  // (1 / sqrt(128)) * log2(e)
constexpr float NEG_INIT = -1e30f;

// Pass-0 anchors for LoopDelta-TQ (same as model::FULL_ANCHOR)
constexpr std::array<int, NUM_FULL> kFullAnchor = {-1, -1, -1, 1, 2, 1, 2, -1};

// ---- Architecture-neutral BF16 bit helpers (work identically on sm_75, sm_89, sm_120) ----

__device__ __forceinline__ std::uint16_t float_to_bf16_bits(float x) {
  std::uint32_t u = __float_as_uint(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float bf16_bits_to_float(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

__device__ __forceinline__ float bf16r_soft(float x) { return bf16_bits_to_float(float_to_bf16_bits(x)); }

__device__ __forceinline__ float clip_factor(float ss, float t) {
  const float norm = ss > 0.f ? ss * rsqrtf(ss) : 0.f;
  return fminf(1.f, __fdividef(t, norm + 1e-6f));
}

__device__ __forceinline__ float wsum(float x) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

__device__ __forceinline__ float wmax(float x) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
  return x;
}

__device__ __forceinline__ float hsum16(float x) {
#pragma unroll
  for (int o = 1; o < 16; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}

__device__ __forceinline__ long long ld_s64(const long long* ptr) {
  long long v;
  asm volatile("ld.global.s64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys(std::uint32_t* ptr, std::uint32_t val) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ std::uint32_t ld_acquire_sys(const std::uint32_t* ptr) {
  std::uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float half_bits_to_float(std::uint16_t raw) {
  return __half2float(*reinterpret_cast<const __half*>(&raw));
}

__device__ __forceinline__ float2 half2_bits_to_float2(std::uint32_t raw) {
  return __half22float2(*reinterpret_cast<const __half2*>(&raw));
}

// ---- Shared PCIe mapped pinned staging structs (coherent between 4090, CPU worker, and 2070S) ----

struct alignas(64) DecodeMailbox {
  std::uint32_t req_seq;
  std::uint32_t done_seq;
  std::int32_t visit;
  std::int32_t M;
  std::int64_t pos0;
  std::int32_t status;  // 0 = ok, else cudaError_t
  std::int32_t pad;
};

struct alignas(64) DecodePayloadIn {
  float q_rot[MAX_M * HQ * D];       // 96 KiB max (12 KiB at M=1)
  float rel[MAX_M * HQ * DREL];      // 12 KiB max (1.5 KiB at M=1)
  float sink[MAX_M * HQ];            // 768 B max  (96 B at M=1)
  float kv_new[2 * MAX_M * KV_DIM];  // 64 KiB max (8 KiB at M=1)
};

struct alignas(64) DecodePayloadOut {
  float o[MAX_M * HQ * D];  // 96 KiB max (12 KiB at M=1)
};

// ============================================================================================
// PRIMARY GPU (RTX 4090) KERNELS
// ============================================================================================

// Single-block (256-thread) decode bridge:
//   1. Prepares rotated Q, rel, sink, and post-conv clipped/normed K/V into mapped pinned memory
//      and updates conv_k_state / conv_v_state in place.
//   2. Rings the PCIe atomic doorbell and waits for the sidecar worker to write O_orig.
//   3. Applies sigmoid(gate) and writes BF16 attn_out.
// Zero cudaLaunchHostFunc -> 100% capturable in CUDA Graphs and cudaGraphCondTypeSwitch!
template <int M>
__global__ void sidecar_decode_bridge_kernel(const float* __restrict__ proj, const float* __restrict__ q_scale,
                                             const float* __restrict__ r_scale, const float* __restrict__ k_conv,
                                             const float* __restrict__ v_conv, float* __restrict__ conv_k_state,
                                             float* __restrict__ conv_v_state, const long long* __restrict__ pos_ptr,
                                             std::uint16_t* __restrict__ out_bf16, int full_visit,
                                             DecodeMailbox* __restrict__ mb, DecodePayloadIn* __restrict__ in_buf,
                                             const DecodePayloadOut* __restrict__ out_buf) {
  constexpr int NT = 256;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int half = lane >> 4;
  const int c = lane & 15;

  __shared__ float sm_kv[M][KV_DIM];  // up to 32 KiB for M=8
  __shared__ long long s_p0;
  if (tid == 0) s_p0 = ld_s64(pos_ptr);
  __syncthreads();
  const int p0 = static_cast<int>(s_p0);

  auto tau_of = [&](int m) -> float { return 1.f + 0.1f * logf(fmaxf(float(p0 + m + 1) / 8192.f, 1.f)); };

  // 1. Q prep + FWHT forward rotation -> in_buf->q_rot[m, h, d]
  for (int row = warp; row < M * HQ; row += NT / 32) {
    const int m = row / HQ;
    const int h = row % HQ;
    const float tau = tau_of(m);
    const float4 a = reinterpret_cast<const float4*>(proj + std::size_t(m) * R_FULL + OFF_Q + h * D)[lane];
    const float4 s = reinterpret_cast<const float4*>(q_scale + h * D)[lane];
    float x[4] = {a.x * s.x, a.y * s.y, a.z * s.z, a.w * s.w};
    const float f = clip_factor(wsum(x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]), CLIP_QK);
#pragma unroll
    for (int e = 0; e < 4; ++e) x[e] = bf16r_soft(bf16r_soft(x[e] * f) * tau);
    tq4::fwht128_warp32_fwd(x, lane);
    reinterpret_cast<float4*>(in_buf->q_rot + std::size_t(row) * D)[lane] = make_float4(x[0], x[1], x[2], x[3]);
  }

  // 2. Rel prep -> in_buf->rel[m, h, 0..15]
  for (int row = warp * 2 + half; row < M * HQ; row += (NT / 32) * 2) {
    const int m = row / HQ;
    const int h = row % HQ;
    const float r = proj[std::size_t(m) * R_FULL + OFF_REL + h * DREL + c] * r_scale[h * DREL + c];
    const float y = bf16r_soft(bf16r_soft(r * clip_factor(hsum16(r * r), CLIP_REL)) * tau_of(m));
    in_buf->rel[row * DREL + c] = y;
  }

  // 3. Sink copy -> in_buf->sink[m, h]
  if (tid < M * HQ) {
    const int m = tid / HQ;
    const int h = tid % HQ;
    in_buf->sink[tid] = proj[std::size_t(m) * R_FULL + OFF_SINK + h];
  }

  // 4. Dynamic K & V conv + clip/rms_norm -> in_buf->kv_new[kv, m, ch], updating conv_*_state
  for (int kv = 0; kv < 2; ++kv) {
    const float* wt = kv ? v_conv : k_conv;
    float* st = kv ? conv_v_state : conv_k_state;
    const int off = kv ? OFF_V : OFF_K;
    const int dyn_off = kv ? OFF_VDYN : OFF_KDYN;
    for (int ch = tid; ch < KV_DIM; ch += NT) {
      const int g = ch >> 7;
      float e[3 + M];
#pragma unroll
      for (int j = 0; j < 3; ++j) e[j] = st[j * KV_DIM + ch];
#pragma unroll
      for (int m = 0; m < M; ++m) e[3 + m] = proj[std::size_t(m) * R_FULL + off + ch];
#pragma unroll
      for (int m = 0; m < M; ++m) {
        float o = 0.f;
#pragma unroll
        for (int lag = 0; lag < 4; ++lag) {
          const float w = __fadd_rn(wt[lag * KV_DIM + ch], proj[std::size_t(m) * R_FULL + dyn_off + g * 4 + lag]);
          o = __fadd_rn(o, __fmul_rn(w, e[m + 3 - lag]));
        }
        sm_kv[m][ch] = bf16r_soft(__fmul_rn(__fadd_rn(o, e[m + 3]), INV_3));
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) st[i * KV_DIM + ch] = e[M + i];
    }
    __syncthreads();
    for (int mh = warp; mh < M * HKV; mh += NT / 32) {
      const int m = mh / HKV;
      const int g = mh % HKV;
      const float4 x = reinterpret_cast<const float4*>(&sm_kv[m][g * D])[lane];
      const float ss = wsum(x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w);
      const float f = (kv == 0) ? clip_factor(ss, CLIP_QK) : rsqrtf(ss / float(D) + 1e-6f);
      float y[4] = {bf16r_soft(x.x * f), bf16r_soft(x.y * f), bf16r_soft(x.z * f), bf16r_soft(x.w * f)};
      reinterpret_cast<float4*>(in_buf->kv_new + (std::size_t(kv * M + m) * KV_DIM + g * D))[lane] =
          make_float4(y[0], y[1], y[2], y[3]);
    }
    __syncthreads();
  }

  // 5. Flush PCIe writes and ring doorbell
  __threadfence_system();
  if (tid == 0) {
    const std::uint32_t seq = mb->req_seq + 1u;
    mb->visit = full_visit;
    mb->M = M;
    mb->pos0 = s_p0;
    __threadfence_system();
    st_release_sys(&mb->req_seq, seq);
    while (ld_acquire_sys(&mb->done_seq) != seq) {
      __nanosleep(500);
    }
  }
  __syncthreads();

  // 6. Epilogue: read O_orig from mapped host memory, apply sigmoid(gate), write BF16 attn_out
  const int total = M * HQ * D;
  for (int idx = tid; idx < total; idx += NT) {
    const int m = idx / (HQ * D);
    const int rem = idx - m * (HQ * D);
    const float o = bf16r_soft(out_buf->o[idx]);
    const float g = proj[std::size_t(m) * R_FULL + OFF_GATE + rem];
    const float gate = __fdividef(1.f, 1.f + __expf(-g));
    out_bf16[idx] = float_to_bf16_bits(o * gate);
  }
}

__global__ void sidecar_extract_sink_kernel(const std::uint16_t* __restrict__ proj_bf16, int ld, int T,
                                            float* __restrict__ sink_out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < T * HQ) {
    const int t = idx / HQ;
    const int h = idx % HQ;
    sink_out[idx] = bf16_bits_to_float(proj_bf16[std::size_t(t) * ld + OFF_SINK + h]);
  }
}

__global__ void sidecar_prefill_gate_kernel(const std::uint16_t* __restrict__ o_bf16,
                                            const std::uint16_t* __restrict__ proj_bf16, int ld, int T,
                                            std::uint16_t* __restrict__ out_bf16) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * HQ * D;
  if (idx < total) {
    const int t = idx / (HQ * D);
    const int rem = idx - t * (HQ * D);
    const float o = bf16_bits_to_float(o_bf16[idx]);
    const float g = bf16_bits_to_float(proj_bf16[std::size_t(t) * ld + OFF_GATE + rem]);
    const float gate = __fdividef(1.f, 1.f + __expf(-g));
    out_bf16[idx] = float_to_bf16_bits(o * gate);
  }
}

// ============================================================================================
// SIDECAR GPU (RTX 2070 SUPER, sm_75+) KERNELS
// ============================================================================================

// Quantize M newly decoded K & V rows into sidecar VRAM (TQ4 or closed-loop LD2).
// Grid: (2 * M), Block: 256 (8 warps = 8 KV heads).
template <bool IS_LD2>
__global__ void sidecar_append_kv_kernel(const float* __restrict__ kv_new, int p0, int M,
                                         std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
                                         const std::uint8_t* __restrict__ k_anchor,
                                         const std::uint8_t* __restrict__ v_anchor) {
  const int kv = blockIdx.x / M;
  const int m = blockIdx.x % M;
  const int g = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = p0 + m;

  const float4 x = reinterpret_cast<const float4*>(kv_new + (std::size_t(kv * M + m) * KV_DIM + g * D))[lane];
  float v[4] = {x.x, x.y, x.z, x.w};

  std::uint8_t* dst_base = (kv ? v_cache : k_cache);
  if constexpr (IS_LD2) {
    const std::uint8_t* arow = (kv ? v_anchor : k_anchor) + std::size_t(row) * tq4::kRowBytes;
    std::uint8_t* drow = dst_base + std::size_t(row) * ld2::kRowBytes;
    ld2::quant_store_warp32(v, lane, arow + g * tq4::kHeadCodeBytes,
                            reinterpret_cast<const __half*>(arow + tq4::kScaleOffset) + g,
                            drow + g * ld2::kHeadCodeBytes,
                            reinterpret_cast<__half2*>(drow + ld2::kMetaOffset) + g);
  } else {
    std::uint8_t* drow = dst_base + std::size_t(row) * tq4::kRowBytes;
    tq4::quant_store_warp32(v, lane, drow + g * tq4::kHeadCodeBytes,
                            reinterpret_cast<__half*>(drow + tq4::kScaleOffset) + g);
  }
}

// Split-K Decode FlashAttention on sidecar GPU (TQ4 or LD2).
// Grid: (num_splits, HKV=8, (M + M_SLICE - 1) / M_SLICE), Block: 256 (16 half-warps).
// Uses U=2 double-buffered KV prefetch to saturate Turing GDDR6 (~300+ GB/s) and reads Q from
// shared memory for M_SLICE > 1 to avoid register spilling.
template <bool IS_LD2, int M_SLICE>
__global__ void __launch_bounds__(256, M_SLICE <= 2 ? 2 : 1)
sidecar_decode_attn_kernel(const float* __restrict__ q_rot, const float* __restrict__ rel,
                           const float* __restrict__ rel_proj, const std::uint8_t* __restrict__ k_cache,
                           const std::uint8_t* __restrict__ v_cache, const std::uint8_t* __restrict__ k_anchor,
                           const std::uint8_t* __restrict__ v_anchor, int p0, int M, int num_splits,
                           float* __restrict__ part) {
  constexpr int R_MAX = M_SLICE * GQA;
  const int split = blockIdx.x;
  const int g = blockIdx.y;
  const int m0 = blockIdx.z * M_SLICE;
  const int m_cnt = min(M_SLICE, M - m0);
  const int L = p0 + M;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int hw = tid >> 4;  // 0..15
  const int c = lane & 15;  // 0..15 (8 dims per thread)

  __shared__ float s_q[R_MAX][D];
  __shared__ float s_rel[R_MAX][DREL];
  __shared__ float s_red_o[8][D];
  __shared__ float2 s_red_ml[8];

  for (int idx = tid; idx < m_cnt * GQA * D; idx += 256) {
    const int r = idx / D;
    const int d = idx - r * D;
    const int m = m0 + r / GQA;
    const int h = g * GQA + r % GQA;
    s_q[r][d] = q_rot[(std::size_t(m) * HQ + h) * D + d] * QSCALE;
  }
  for (int idx = tid; idx < m_cnt * GQA * DREL; idx += 256) {
    const int r = idx / DREL;
    const int d = idx - r * DREL;
    const int m = m0 + r / GQA;
    const int h = g * GQA + r % GQA;
    s_rel[r][d] = rel[(std::size_t(m) * HQ + h) * DREL + d];
  }
  __syncthreads();

  float qv[R_MAX][8];
  float relv[R_MAX];
  float mrun[R_MAX], lrun[R_MAX], acc[R_MAX][8];
#pragma unroll
  for (int r = 0; r < R_MAX; ++r) {
    mrun[r] = NEG_INIT;
    lrun[r] = 0.f;
    relv[r] = (r < m_cnt * GQA) ? s_rel[r][c] : 0.f;
    const float4 a0 = (r < m_cnt * GQA) ? reinterpret_cast<const float4*>(&s_q[r][c * 8])[0] : make_float4(0, 0, 0, 0);
    const float4 a1 =
        (r < m_cnt * GQA) ? reinterpret_cast<const float4*>(&s_q[r][c * 8 + 4])[0] : make_float4(0, 0, 0, 0);
    qv[r][0] = a0.x; qv[r][1] = a0.y; qv[r][2] = a0.z; qv[r][3] = a0.w;
    qv[r][4] = a1.x; qv[r][5] = a1.y; qv[r][6] = a1.z; qv[r][7] = a1.w;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[r][e] = 0.f;
  }

  const float tq4_lut = tq4::load_lut(lane);
  const int keys_per_split = ((L + num_splits - 1) / num_splits + 15) & ~15;
  const int j_begin = split * keys_per_split;
  const int j_end = min(L, j_begin + keys_per_split);

  const std::uint8_t* k_anc_base = IS_LD2 ? k_anchor : k_cache;
  const std::uint8_t* v_anc_base = IS_LD2 ? v_anchor : v_cache;

  struct RawKey {
    int j;
    bool valid;
    std::uint32_t ak, av;
    std::uint16_t ask, asv;
    std::uint16_t dk, dv;
    std::uint32_t mk, mv;
  };

  auto fetch_raw = [&](int j0) -> RawKey {
    RawKey rk;
    rk.j = j0 + hw;
    rk.valid = (rk.j < j_end);
    const int js = rk.valid ? rk.j : 0;
    const std::uint8_t* karow = k_anc_base + std::size_t(js) * tq4::kRowBytes;
    const std::uint8_t* varow = v_anc_base + std::size_t(js) * tq4::kRowBytes;
    rk.ak = __ldg(reinterpret_cast<const std::uint32_t*>(karow + g * tq4::kHeadCodeBytes) + c);
    rk.ask = __ldg(reinterpret_cast<const std::uint16_t*>(karow + tq4::kScaleOffset) + g);
    rk.av = __ldg(reinterpret_cast<const std::uint32_t*>(varow + g * tq4::kHeadCodeBytes) + c);
    rk.asv = __ldg(reinterpret_cast<const std::uint16_t*>(varow + tq4::kScaleOffset) + g);
    if constexpr (IS_LD2) {
      const std::uint8_t* kdrow = k_cache + std::size_t(js) * ld2::kRowBytes;
      const std::uint8_t* vdrow = v_cache + std::size_t(js) * ld2::kRowBytes;
      rk.dk = __ldg(reinterpret_cast<const std::uint16_t*>(kdrow + g * ld2::kHeadCodeBytes) + c);
      rk.mk = __ldg(reinterpret_cast<const std::uint32_t*>(kdrow + ld2::kMetaOffset) + g);
      rk.dv = __ldg(reinterpret_cast<const std::uint16_t*>(vdrow + g * ld2::kHeadCodeBytes) + c);
      rk.mv = __ldg(reinterpret_cast<const std::uint32_t*>(vdrow + ld2::kMetaOffset) + g);
    } else {
      rk.dk = rk.dv = 0;
      rk.mk = rk.mv = 0;
    }
    return rk;
  };

  auto consume_raw = [&](const RawKey& rk) {
    float kf[8];
    float k_sc = 1.f;
    if constexpr (IS_LD2) {
      const float2 km = half2_bits_to_float2(rk.mk);
      const float a_eff = km.x * half_bits_to_float(rk.ask);
      ld2::unpack8_f32(rk.ak, a_eff, rk.dk, km.y, tq4_lut, kf);
    } else {
      tq4::unpack8_unit(rk.ak, tq4_lut, kf);
      k_sc = half_bits_to_float(rk.ask);
    }

    float sc[R_MAX];
#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      float dot = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) dot = fmaf(qv[r][e], kf[e], dot);
      sc[r] = hsum16(dot);
      if constexpr (!IS_LD2) sc[r] *= k_sc;
    }

#pragma unroll
    for (int ms = 0; ms < M_SLICE; ++ms) {
      const int dist = (p0 + m0 + ms) - rk.j;
      const bool ok = rk.valid && (ms < m_cnt) && (dist >= 0);
      const bool need_rel = ok && (dist < EXT);
      if (__any_sync(0xffffffffu, need_rel)) {
        const float rp = need_rel ? __ldg(rel_proj + c * EXT + dist) : 0.f;
#pragma unroll
        for (int i = 0; i < GQA; ++i) {
          const float bias = hsum16(relv[ms * GQA + i] * rp);
          if (need_rel) sc[ms * GQA + i] = fmaf(bf16r_soft(bias), LOG2E, sc[ms * GQA + i]);
        }
      }
#pragma unroll
      for (int i = 0; i < GQA; ++i) {
        if (!ok) sc[ms * GQA + i] = -INFINITY;
      }
    }

    float vf[8];
    float v_sc = 1.f;
    if constexpr (IS_LD2) {
      const float2 vm = rk.valid ? half2_bits_to_float2(rk.mv) : make_float2(0.f, 0.f);
      const float a_eff = rk.valid ? (vm.x * half_bits_to_float(rk.asv)) : 0.f;
      ld2::unpack8_f32(rk.valid ? rk.av : 0u, a_eff, rk.valid ? rk.dv : std::uint16_t(0), vm.y, tq4_lut, vf);
    } else {
      tq4::unpack8_unit(rk.valid ? rk.av : 0u, tq4_lut, vf);
      v_sc = rk.valid ? half_bits_to_float(rk.asv) : 0.f;
    }

#pragma unroll
    for (int r = 0; r < R_MAX; ++r) {
      const float mx = fmaxf(mrun[r], sc[r]);
      const float alpha = exp2f(mrun[r] - mx);
      const float p = exp2f(sc[r] - mx);
      mrun[r] = mx;
      lrun[r] = lrun[r] * alpha + p;
      const float pw = IS_LD2 ? p : (p * v_sc);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[r][e] = fmaf(pw, vf[e], acc[r][e] * alpha);
    }
  };

  if (j_begin < j_end) {
    RawKey cur = fetch_raw(j_begin);
    for (int j0 = j_begin; j0 < j_end; j0 += 16) {
      RawKey nxt;
      if (j0 + 16 < j_end) nxt = fetch_raw(j0 + 16);
      consume_raw(cur);
      if (j0 + 16 < j_end) cur = nxt;
    }
  }

  // Block reduction: merge the 16 half-warps one row at a time (only 4 KiB shared memory)
  constexpr int PSTR = D + 4;  // 132 floats = 528 B (16-byte aligned for float4 loads)
  for (int r = 0; r < m_cnt * GQA; ++r) {
    // Merge pair of half-warps within each warp
    const float mo = __shfl_xor_sync(0xffffffffu, mrun[r], 16);
    const float lo = __shfl_xor_sync(0xffffffffu, lrun[r], 16);
    const float mx = fmaxf(mrun[r], mo);
    const float f1 = exp2f(mrun[r] - mx);
    const float f2 = exp2f(mo - mx);
    const float l_merged = lrun[r] * f1 + lo * f2;
    float o_merged[8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
      o_merged[e] = acc[r][e] * f1 + __shfl_xor_sync(0xffffffffu, acc[r][e], 16) * f2;

    if ((lane >> 4) == 0) {
      reinterpret_cast<float4*>(&s_red_o[warp][c * 8])[0] =
          make_float4(o_merged[0], o_merged[1], o_merged[2], o_merged[3]);
      reinterpret_cast<float4*>(&s_red_o[warp][c * 8 + 4])[0] =
          make_float4(o_merged[4], o_merged[5], o_merged[6], o_merged[7]);
      if (c == 0) s_red_ml[warp] = make_float2(mx, l_merged);
    }
    __syncthreads();

    if (tid < D) {
      float bmx = NEG_INIT;
#pragma unroll
      for (int w = 0; w < 8; ++w) bmx = fmaxf(bmx, s_red_ml[w].x);
      float bl = 0.f;
      float bo = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float fw = exp2f(s_red_ml[w].x - bmx);
        bl += s_red_ml[w].y * fw;
        bo += s_red_o[w][tid] * fw;
      }
      const int m = m0 + r / GQA;
      const int h = g * GQA + r % GQA;
      float* dst = part + (std::size_t(split) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
      dst[tid] = bo;
      if (tid == 0) {
        dst[D] = bmx;
        dst[D + 1] = bl;
      }
    }
    __syncthreads();
  }
}

// Merge split-K partials, fold attention sink, normalize, inverse-FWHT -> dev_out[m, h, d].
// Grid: (HQ=24, M), Block: 32 (1 warp per (h, m)).
__global__ void sidecar_decode_reduce_kernel(const float* __restrict__ part, const float* __restrict__ sink, int M,
                                             int num_splits, float* __restrict__ out) {
  constexpr int PSTR = D + 4;
  const int h = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;

  float mx = sink[m * HQ + h] * LOG2E;
  for (int sp = 0; sp < num_splits; ++sp) {
    const float* p = part + (std::size_t(sp) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
    mx = fmaxf(mx, p[D]);
  }
  float l = exp2f(sink[m * HQ + h] * LOG2E - mx);
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int sp = 0; sp < num_splits; ++sp) {
    const float* p = part + (std::size_t(sp) * M * HQ + std::size_t(m) * HQ + h) * PSTR;
    const float f = exp2f(p[D] - mx);
    l += p[D + 1] * f;
    const float4 a = reinterpret_cast<const float4*>(p)[lane];
    v[0] += a.x * f;
    v[1] += a.y * f;
    v[2] += a.z * f;
    v[3] += a.w * f;
  }
  const float inv_l = l > 0.f ? __fdividef(1.f, l) : 0.f;
#pragma unroll
  for (int e = 0; e < 4; ++e) v[e] *= inv_l;

  tq4::fwht128_warp32_inv(v, lane);
  reinterpret_cast<float4*>(out + (std::size_t(m) * HQ + h) * D)[lane] = make_float4(v[0], v[1], v[2], v[3]);
}

// ---- Prefill kernels on sidecar GPU (sm_75+) ----

// Quantize T chunk K/V rows from raw BF16 bits into sidecar VRAM (TQ4 or closed-loop LD2).
// Grid: (2 * T), Block: 256 (8 warps = 8 KV heads).
template <bool IS_LD2>
__global__ void sidecar_prefill_quant_kv_kernel(const std::uint16_t* __restrict__ k_bf16,
                                                const std::uint16_t* __restrict__ v_bf16, int pos0, int T,
                                                std::uint8_t* __restrict__ k_cache, std::uint8_t* __restrict__ v_cache,
                                                const std::uint8_t* __restrict__ k_anchor,
                                                const std::uint8_t* __restrict__ v_anchor) {
  const int kv = blockIdx.x / T;
  const int t = blockIdx.x % T;
  const int g = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = pos0 + t;

  const std::uint16_t* src = (kv ? v_bf16 : k_bf16) + (std::size_t(t) * KV_DIM + g * D) + lane * 4;
  float v[4] = {bf16_bits_to_float(src[0]), bf16_bits_to_float(src[1]), bf16_bits_to_float(src[2]),
                bf16_bits_to_float(src[3])};

  std::uint8_t* dst_base = (kv ? v_cache : k_cache);
  if constexpr (IS_LD2) {
    const std::uint8_t* arow = (kv ? v_anchor : k_anchor) + std::size_t(row) * tq4::kRowBytes;
    std::uint8_t* drow = dst_base + std::size_t(row) * ld2::kRowBytes;
    ld2::quant_store_warp32(v, lane, arow + g * tq4::kHeadCodeBytes,
                            reinterpret_cast<const __half*>(arow + tq4::kScaleOffset) + g,
                            drow + g * ld2::kHeadCodeBytes,
                            reinterpret_cast<__half2*>(drow + ld2::kMetaOffset) + g);
  } else {
    std::uint8_t* drow = dst_base + std::size_t(row) * tq4::kRowBytes;
    tq4::quant_store_warp32(v, lane, drow + g * tq4::kHeadCodeBytes,
                            reinterpret_cast<__half*>(drow + tq4::kScaleOffset) + g);
  }
}

// Rotate prefill Q from raw BF16 bits into signed-FWHT FP16 (for Turing Tensor Cores).
// Grid: (T * 3), Block: 256 (8 warps = 8 Q heads per block).
__global__ void sidecar_prefill_rot_q_kernel(const std::uint16_t* __restrict__ q_bf16, int T,
                                             __half* __restrict__ q_rot_f16) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= T * HQ) return;
  const std::uint16_t* src = q_bf16 + std::size_t(row) * D + lane * 4;
  float v[4] = {bf16_bits_to_float(src[0]), bf16_bits_to_float(src[1]), bf16_bits_to_float(src[2]),
                bf16_bits_to_float(src[3])};
  tq4::fwht128_warp32_fwd(v, lane);
  __half2* dst = reinterpret_cast<__half2*>(q_rot_f16 + std::size_t(row) * D) + lane * 2;
  dst[0] = __floats2half2_rn(v[0], v[1]);
  dst[1] = __floats2half2_rn(v[2], v[3]);
}

// Turing/Ada WMMA FP16->FP32 FlashAttention for prefill on sidecar GPU (TQ4 or LD2).
// Block: 128 threads (4 warps x 16 rows = BR=64 query rows), BK=32 keys/tile.
// Dynamic shared memory layout (~52 KiB):
//   s_O   [64][132] float  = 33,792 B (aliases s_Q [64][128] __half during prologue)
//   s_KV  [32][136] __half =  8,704 B
//   s_S   [64][32]  float  =  8,192 B (aliases s_P [64][32] __half = 4,096 B)
//   s_rel [64][16]  float  =  4,096 B
//   Total                  = 54,784 B (fits in 64 KiB on sm_75 and 100 KiB on sm_89!)
constexpr int PF_BR = 64;
constexpr int PF_BK = 32;
constexpr int PF_O_STRIDE = 132;
constexpr int PF_KV_STRIDE = 136;
constexpr std::size_t kPrefillSmemBytes =
    sizeof(float) * PF_BR * PF_O_STRIDE + sizeof(__half) * PF_BK * PF_KV_STRIDE +
    sizeof(float) * PF_BR * PF_BK + sizeof(__half) * PF_BR * PF_BK + sizeof(float) * PF_BR * DREL;

template <bool IS_LD2>
__global__ void sidecar_prefill_attn_kernel(const __half* __restrict__ q_rot, const std::uint16_t* __restrict__ rel16,
                                            const float* __restrict__ rel_proj, const float* __restrict__ sink,
                                            const std::uint8_t* __restrict__ k_cache,
                                            const std::uint8_t* __restrict__ v_cache,
                                            const std::uint8_t* __restrict__ k_anchor,
                                            const std::uint8_t* __restrict__ v_anchor, int pos0, int T,
                                            std::uint16_t* __restrict__ out_bf16) {
  extern __shared__ unsigned char smem[];
  float* s_O = reinterpret_cast<float*>(smem);
  __half* s_KV = reinterpret_cast<__half*>(s_O + PF_BR * PF_O_STRIDE);
  float* s_S = reinterpret_cast<float*>(s_KV + PF_BK * PF_KV_STRIDE);
  __half* s_P = reinterpret_cast<__half*>(s_S + PF_BR * PF_BK);
  float* s_rel = reinterpret_cast<float*>(s_P + PF_BR * PF_BK);

  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;    // 0..3
  const int lane = tid & 31;    // 0..31
  const int g = blockIdx.y;     // 0..7
  const int rows = GQA * T;
  const int R0 = blockIdx.x * PF_BR;
  const int L = pos0 + T;
  const int qmax = pos0 + min(R0 + PF_BR - 1, rows - 1) / GQA;

  // 1. Load Q into s_O (aliased as __half[64][128]) and rel16 into s_rel[64][16]
  __half* s_Q = reinterpret_cast<__half*>(s_O);
  for (int idx = tid; idx < PF_BR * D; idx += 128) {
    const int r = idx / D;
    const int d = idx - r * D;
    const int R = min(R0 + r, rows - 1);
    const int t = R / GQA;
    const int h = g * GQA + R % GQA;
    s_Q[r * D + d] = q_rot[(std::size_t(t) * HQ + h) * D + d];
  }
  for (int idx = tid; idx < PF_BR * DREL; idx += 128) {
    const int r = idx / DREL;
    const int d = idx - r * DREL;
    const int R = min(R0 + r, rows - 1);
    const int t = R / GQA;
    const int h = g * GQA + R % GQA;
    s_rel[r * DREL + d] = bf16_bits_to_float(rel16[(std::size_t(t) * HQ + h) * DREL + d]);
  }
  __syncthreads();

  // Load this warp's 16x128 Q tile into 8 WMMA matrix_a fragments (stays in registers!)
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> q_frag[D / 16];
#pragma unroll
  for (int kk = 0; kk < D / 16; ++kk) {
    wmma::load_matrix_sync(q_frag[kk], s_Q + (warp * 16) * D + kk * 16, D);
  }
  __syncthreads();

  // Zero s_O[64][PF_O_STRIDE]
  for (int idx = tid; idx < PF_BR * PF_O_STRIDE; idx += 128) s_O[idx] = 0.f;
  __syncthreads();

  // Per-row softmax state for this warp's 16 rows
  float m_row[16], l_row[16];
  int qpos_row[16];
#pragma unroll
  for (int rr = 0; rr < 16; ++rr) {
    m_row[rr] = NEG_INIT;
    l_row[rr] = 0.f;
    const int R = min(R0 + warp * 16 + rr, rows - 1);
    qpos_row[rr] = pos0 + R / GQA;
  }

  const float tq4_lut = tq4::load_lut(lane);
  const std::uint8_t* k_anc_base = IS_LD2 ? k_anchor : k_cache;
  const std::uint8_t* v_anc_base = IS_LD2 ? v_anchor : v_cache;
  const int j_limit = min(qmax + 1, L);

  for (int j0 = 0; j0 < j_limit; j0 += PF_BK) {
    // 2. Decode 32 keys of K into s_KV[32][PF_KV_STRIDE] (128 threads: 4 chunks of 8 dims per thread)
    // Thread mapping: k_idx = tid >> 2 (0..31), c4 = tid & 3 (0..3 -> 32 dims = 4 x 8 dims)
    {
      const int k_idx = tid >> 2;
      const int c4 = tid & 3;
      const int j = min(j0 + k_idx, L - 1);
      const std::uint8_t* arow = k_anc_base + std::size_t(j) * tq4::kRowBytes;
      const uint4 ac = *reinterpret_cast<const uint4*>(arow + g * tq4::kHeadCodeBytes + c4 * 16);
      const float sc0 = half_bits_to_float(__ldg(reinterpret_cast<const std::uint16_t*>(arow + tq4::kScaleOffset) + g));
      const std::uint32_t aw[4] = {ac.x, ac.y, ac.z, ac.w};
      if constexpr (IS_LD2) {
        const std::uint8_t* drow = k_cache + std::size_t(j) * ld2::kRowBytes;
        const uint2 dc = *reinterpret_cast<const uint2*>(drow + g * ld2::kHeadCodeBytes + c4 * 8);
        const float2 km = half2_bits_to_float2(__ldg(reinterpret_cast<const std::uint32_t*>(drow + ld2::kMetaOffset) + g));
        const float a_eff = km.x * sc0;
        const std::uint16_t dw[4] = {std::uint16_t(dc.x & 0xffffu), std::uint16_t(dc.x >> 16),
                                     std::uint16_t(dc.y & 0xffffu), std::uint16_t(dc.y >> 16)};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          *reinterpret_cast<uint4*>(s_KV + k_idx * PF_KV_STRIDE + (4 * c4 + q) * 8) =
              ld2::unpack8_half(aw[q], a_eff, dw[q], km.y, tq4_lut);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          *reinterpret_cast<uint4*>(s_KV + k_idx * PF_KV_STRIDE + (4 * c4 + q) * 8) =
              tq4::unpack8_half(aw[q], tq4_lut, sc0);
        }
      }
    }
    __syncthreads();

    // 3. WMMA S = Q_warp (16x128) x K^T (128x32)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc[2];
    wmma::fill_fragment(s_acc[0], 0.f);
    wmma::fill_fragment(s_acc[1], 0.f);
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> kb0, kb1;
      wmma::load_matrix_sync(kb0, s_KV + 0 * PF_KV_STRIDE + kk * 16, PF_KV_STRIDE);
      wmma::load_matrix_sync(kb1, s_KV + 16 * PF_KV_STRIDE + kk * 16, PF_KV_STRIDE);
      wmma::mma_sync(s_acc[0], q_frag[kk], kb0, s_acc[0]);
      wmma::mma_sync(s_acc[1], q_frag[kk], kb1, s_acc[1]);
    }
    wmma::store_matrix_sync(s_S + (warp * 16) * PF_BK + 0, s_acc[0], PF_BK, wmma::mem_row_major);
    wmma::store_matrix_sync(s_S + (warp * 16) * PF_BK + 16, s_acc[1], PF_BK, wmma::mem_row_major);
    __syncwarp();

    // 4. Online softmax + relative bias over the 16 rows of this warp (lane = key 0..31)
    float scale_old[16];
    const int j_key = j0 + lane;
    for (int rr = 0; rr < 16; ++rr) {
      const int r = warp * 16 + rr;
      const int dist = qpos_row[rr] - j_key;
      const bool ok = (j_key < L) && (dist >= 0);
      float val = -INFINITY;
      if (ok) {
        val = s_S[r * PF_BK + lane] * QSCALE;
        if (dist < EXT) {
          float b = 0.f;
          const float* rl = s_rel + r * DREL;
#pragma unroll
          for (int k = 0; k < DREL; ++k) b = fmaf(rl[k], __ldg(rel_proj + k * EXT + dist), b);
          val = fmaf(bf16r_soft(b), LOG2E, val);
        }
      }
      const float tile_mx = wmax(val);
      const float new_mx = fmaxf(m_row[rr], tile_mx);
      const float sc_old = exp2f(m_row[rr] - new_mx);
      const float p = ok ? exp2f(val - new_mx) : 0.f;
      l_row[rr] = l_row[rr] * sc_old + wsum(p);
      m_row[rr] = new_mx;
      scale_old[rr] = sc_old;
      s_P[r * PF_BK + lane] = __float2half_rn(p);
    }
    __syncwarp();

    // Rescale this warp's s_O[warp*16..+15][0..127] by scale_old[rr]
    for (int rr = 0; rr < 16; ++rr) {
      const float sc = scale_old[rr];
      float* orow = s_O + (warp * 16 + rr) * PF_O_STRIDE;
      float4 a = reinterpret_cast<float4*>(orow)[lane];
      a.x *= sc;
      a.y *= sc;
      a.z *= sc;
      a.w *= sc;
      reinterpret_cast<float4*>(orow)[lane] = a;
    }
    __syncthreads();  // all warps finished reading s_KV (K) before overwriting with V

    // 5. Decode 32 keys of V into s_KV[32][PF_KV_STRIDE]
    {
      const int k_idx = tid >> 2;
      const int c4 = tid & 3;
      const int j = min(j0 + k_idx, L - 1);
      const std::uint8_t* arow = v_anc_base + std::size_t(j) * tq4::kRowBytes;
      const uint4 ac = *reinterpret_cast<const uint4*>(arow + g * tq4::kHeadCodeBytes + c4 * 16);
      const float sc0 = half_bits_to_float(__ldg(reinterpret_cast<const std::uint16_t*>(arow + tq4::kScaleOffset) + g));
      const std::uint32_t aw[4] = {ac.x, ac.y, ac.z, ac.w};
      if constexpr (IS_LD2) {
        const std::uint8_t* drow = v_cache + std::size_t(j) * ld2::kRowBytes;
        const uint2 dc = *reinterpret_cast<const uint2*>(drow + g * ld2::kHeadCodeBytes + c4 * 8);
        const float2 vm = half2_bits_to_float2(__ldg(reinterpret_cast<const std::uint32_t*>(drow + ld2::kMetaOffset) + g));
        const float a_eff = vm.x * sc0;
        const std::uint16_t dw[4] = {std::uint16_t(dc.x & 0xffffu), std::uint16_t(dc.x >> 16),
                                     std::uint16_t(dc.y & 0xffffu), std::uint16_t(dc.y >> 16)};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          *reinterpret_cast<uint4*>(s_KV + k_idx * PF_KV_STRIDE + (4 * c4 + q) * 8) =
              ld2::unpack8_half(aw[q], a_eff, dw[q], vm.y, tq4_lut);
        }
      } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          *reinterpret_cast<uint4*>(s_KV + k_idx * PF_KV_STRIDE + (4 * c4 + q) * 8) =
              tq4::unpack8_half(aw[q], tq4_lut, sc0);
        }
      }
    }
    __syncthreads();

    // 6. WMMA O += P_warp (16x32) x V (32x128)
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> pf0, pf1;
    wmma::load_matrix_sync(pf0, s_P + (warp * 16) * PF_BK + 0, PF_BK);
    wmma::load_matrix_sync(pf1, s_P + (warp * 16) * PF_BK + 16, PF_BK);
#pragma unroll
    for (int dd = 0; dd < D / 16; ++dd) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
      wmma::load_matrix_sync(o_acc, s_O + (warp * 16) * PF_O_STRIDE + dd * 16, PF_O_STRIDE, wmma::mem_row_major);
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb0, vb1;
      wmma::load_matrix_sync(vb0, s_KV + 0 * PF_KV_STRIDE + dd * 16, PF_KV_STRIDE);
      wmma::load_matrix_sync(vb1, s_KV + 16 * PF_KV_STRIDE + dd * 16, PF_KV_STRIDE);
      wmma::mma_sync(o_acc, pf0, vb0, o_acc);
      wmma::mma_sync(o_acc, pf1, vb1, o_acc);
      wmma::store_matrix_sync(s_O + (warp * 16) * PF_O_STRIDE + dd * 16, o_acc, PF_O_STRIDE, wmma::mem_row_major);
    }
    __syncthreads();
  }

  // 7. Epilogue: fold sink, normalize, inverse-FWHT, write raw BF16 to out_bf16[t, h, d]
  for (int rr = 0; rr < 16; ++rr) {
    const int R = R0 + warp * 16 + rr;
    if (R >= rows) continue;
    const int t = R / GQA;
    const int h = g * GQA + R % GQA;
    const float sk = sink[std::size_t(t) * HQ + h] * LOG2E;
    const float mx_f = fmaxf(m_row[rr], sk);
    const float w_o = exp2f(m_row[rr] - mx_f);
    const float den = l_row[rr] * w_o + exp2f(sk - mx_f);
    const float inv = den > 0.f ? __fdividef(w_o, den) : 0.f;

    const float4 a = reinterpret_cast<const float4*>(s_O + (warp * 16 + rr) * PF_O_STRIDE)[lane];
    float v[4] = {a.x * inv, a.y * inv, a.z * inv, a.w * inv};
    tq4::fwht128_warp32_inv(v, lane);

    std::uint16_t* dst = out_bf16 + (std::size_t(t) * HQ + h) * D + lane * 4;
    dst[0] = float_to_bf16_bits(v[0]);
    dst[1] = float_to_bf16_bits(v[1]);
    dst[2] = float_to_bf16_bits(v[2]);
    dst[3] = float_to_bf16_bits(v[3]);
  }
}

// ============================================================================================
// SIDECAR HOST RUNTIME + DEDICATED WORKER THREAD
// ============================================================================================

struct ScopedDevice {
  int prev = 0;
  explicit ScopedDevice(int dev) {
    CUDA_CHECK(cudaGetDevice(&prev));
    if (prev != dev) CUDA_CHECK(cudaSetDevice(dev));
  }
  ~ScopedDevice() {
    if (prev >= 0) cudaSetDevice(prev);
  }
};

struct PrefillJob {
  int full_visit = 0;
  int pos0 = 0;
  int T = 0;
};

struct RowsTransferJob {
  bool is_save = false;
  void* host_ptr = nullptr;
  int n = 0;
};

}  // namespace

int select_primary_device() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count <= 0) throw std::runtime_error("no CUDA devices found");
  int best = 0;
  int best_cc = -1;
  std::size_t best_mem = 0;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, i));
    const int cc = p.major * 10 + p.minor;
    if (cc > best_cc || (cc == best_cc && p.totalGlobalMem > best_mem)) {
      best = i;
      best_cc = cc;
      best_mem = p.totalGlobalMem;
    }
  }
  CUDA_CHECK(cudaSetDevice(best));
  return best;
}

struct Sidecar::Impl {
  int primary_dev = 0;
  int sidecar_dev = -1;
  int max_ctx = 0;
  int max_chunk = 0;
  bool use_loopdelta = false;

  std::array<std::size_t, NUM_FULL> full_off{};
  std::array<std::size_t, NUM_FULL> full_row_bytes{};
  std::size_t total_kv_half_bytes = 0;  // bytes for K (same for V)

  // Sidecar GPU resources (allocated & used exclusively on sidecar_dev)
  cudaStream_t sc_stream = nullptr;
  std::uint8_t* k_full = nullptr;
  std::uint8_t* v_full = nullptr;
  float* rel_proj = nullptr;  // [NUM_FULL, 16, 1024]
  DecodePayloadIn* dev_in = nullptr;
  DecodePayloadOut* dev_out = nullptr;
  float* dec_part = nullptr;  // [MAX_SPLITS, MAX_M, HQ, D+2]

  // Prefill buffers on sidecar GPU
  std::uint16_t* pf_q_in = nullptr;     // [max_chunk, HQ, D] raw BF16 (also holds pf_out!)
  __half* pf_q_rot = nullptr;           // [max_chunk, HQ, D] FP16
  std::uint16_t* pf_k_in = nullptr;     // [max_chunk, KV_DIM] raw BF16
  std::uint16_t* pf_v_in = nullptr;     // [max_chunk, KV_DIM] raw BF16
  std::uint16_t* pf_rel16_in = nullptr; // [max_chunk, HQ, DREL] raw BF16
  float* pf_sink_in = nullptr;          // [max_chunk, HQ] FP32

  // Primary GPU scratch for prefill sink/output
  float* pri_pf_sink = nullptr;        // [max_chunk, HQ] FP32
  std::uint16_t* pri_pf_out = nullptr; // [max_chunk, HQ, D] raw BF16

  // Mapped pinned host staging (accessible from 4090, CPU worker, and 2070S)
  DecodeMailbox* mb = nullptr;
  DecodePayloadIn* host_in = nullptr;
  DecodePayloadOut* host_out = nullptr;

  // Pinned host staging for prefill chunks
  std::uint16_t* h_pf_q = nullptr;
  std::uint16_t* h_pf_k = nullptr;
  std::uint16_t* h_pf_v = nullptr;
  std::uint16_t* h_pf_rel16 = nullptr;
  float* h_pf_sink = nullptr;

  // Worker thread synchronization
  std::atomic<bool> stop{false};
  std::atomic<int> ctrl_cmd{0};  // 0 = none, 1 = prefill, 2 = rows_transfer
  std::atomic<int> ctrl_status{0};
  PrefillJob pf_job{};
  RowsTransferJob rows_job{};
  std::thread worker;

  Impl(int pri_dev, int ctx, int chunk, bool ld2, const std::array<const float*, 8>& rel_proj_pri,
       cudaStream_t pri_stream)
      : primary_dev(pri_dev), max_ctx(ctx), max_chunk(std::max(chunk, 1)), use_loopdelta(ld2) {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count < 2) {
      throw std::runtime_error("--kv-sidecar requires at least 2 CUDA GPUs (found " + std::to_string(count) + ")");
    }
    // Pick best secondary device != primary_dev by free VRAM
    std::size_t best_free = 0;
    for (int i = 0; i < count; ++i) {
      if (i == primary_dev) continue;
      ScopedDevice sd(i);
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > best_free) {
        best_free = free_b;
        sidecar_dev = i;
      }
    }
    if (sidecar_dev < 0) throw std::runtime_error("--kv-sidecar: no usable secondary GPU found");

    // Layout for the 8 full-attention KV visits
    total_kv_half_bytes = 0;
    for (int fi = 0; fi < NUM_FULL; ++fi) {
      full_off[fi] = total_kv_half_bytes;
      full_row_bytes[fi] = (use_loopdelta && kFullAnchor[fi] >= 0) ? ld2::kRowBytes : tq4::kRowBytes;
      total_kv_half_bytes += std::size_t(max_ctx) * full_row_bytes[fi];
    }

    cudaDeviceProp p_pri{}, p_sc{};
    CUDA_CHECK(cudaGetDeviceProperties(&p_pri, primary_dev));
    CUDA_CHECK(cudaGetDeviceProperties(&p_sc, sidecar_dev));
    std::fprintf(stderr,
                 "[sidecar] primary=GPU%d (%s, sm_%d%d) | sidecar=GPU%d (%s, sm_%d%d, %.2f GiB free) | "
                 "kv=%s | max_ctx=%d (%.2f GiB KV on sidecar, 0.00 GiB on primary)\n",
                 primary_dev, p_pri.name, p_pri.major, p_pri.minor, sidecar_dev, p_sc.name, p_sc.major, p_sc.minor,
                 double(best_free) / (1024.0 * 1024.0 * 1024.0), use_loopdelta ? "LoopDelta-TQ" : "TQ4", max_ctx,
                 double(2 * total_kv_half_bytes) / (1024.0 * 1024.0 * 1024.0));

    // Allocate mapped pinned host buffers
    const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
    CUDA_CHECK(cudaHostAlloc(&mb, sizeof(DecodeMailbox), flags));
    CUDA_CHECK(cudaHostAlloc(&host_in, sizeof(DecodePayloadIn), flags));
    CUDA_CHECK(cudaHostAlloc(&host_out, sizeof(DecodePayloadOut), flags));
    std::memset(mb, 0, sizeof(DecodeMailbox));

    CUDA_CHECK(cudaHostAlloc(&h_pf_q, std::size_t(max_chunk) * HQ * D * sizeof(std::uint16_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_k, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_v, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t), cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_rel16, std::size_t(max_chunk) * HQ * DREL * sizeof(std::uint16_t),
                             cudaHostAllocPortable));
    CUDA_CHECK(cudaHostAlloc(&h_pf_sink, std::size_t(max_chunk) * HQ * sizeof(float), cudaHostAllocPortable));

    // Primary GPU tiny prefill scratch
    {
      ScopedDevice sd(primary_dev);
      CUDA_CHECK(cudaMalloc(&pri_pf_sink, std::size_t(max_chunk) * HQ * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&pri_pf_out, std::size_t(max_chunk) * HQ * D * sizeof(std::uint16_t)));
    }

    // Download rel_proj from primary GPU to temporary host buffer
    std::vector<float> h_rel_proj(std::size_t(NUM_FULL) * DREL * EXT);
    {
      ScopedDevice sd(primary_dev);
      for (int fi = 0; fi < NUM_FULL; ++fi) {
        CUDA_CHECK(cudaMemcpyAsync(h_rel_proj.data() + std::size_t(fi) * DREL * EXT, rel_proj_pri[fi],
                                   std::size_t(DREL) * EXT * sizeof(float), cudaMemcpyDeviceToHost, pri_stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(pri_stream));
    }

    // Allocate all KV caches + staging buffers on sidecar GPU
    {
      ScopedDevice sd(sidecar_dev);
      CUDA_CHECK(cudaStreamCreateWithFlags(&sc_stream, cudaStreamNonBlocking));
      CUDA_CHECK(cudaMalloc(&k_full, total_kv_half_bytes));
      CUDA_CHECK(cudaMalloc(&v_full, total_kv_half_bytes));
      CUDA_CHECK(cudaMemsetAsync(k_full, 0, total_kv_half_bytes, sc_stream));
      CUDA_CHECK(cudaMemsetAsync(v_full, 0, total_kv_half_bytes, sc_stream));

      CUDA_CHECK(cudaMalloc(&rel_proj, h_rel_proj.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpyAsync(rel_proj, h_rel_proj.data(), h_rel_proj.size() * sizeof(float),
                                 cudaMemcpyHostToDevice, sc_stream));

      CUDA_CHECK(cudaMalloc(&dev_in, sizeof(DecodePayloadIn)));
      CUDA_CHECK(cudaMalloc(&dev_out, sizeof(DecodePayloadOut)));
      CUDA_CHECK(cudaMalloc(&dec_part, std::size_t(MAX_SPLITS) * MAX_M * HQ * (D + 4) * sizeof(float)));

      CUDA_CHECK(cudaMalloc(&pf_q_in, std::size_t(max_chunk) * HQ * D * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_q_rot, std::size_t(max_chunk) * HQ * D * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&pf_k_in, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_v_in, std::size_t(max_chunk) * KV_DIM * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_rel16_in, std::size_t(max_chunk) * HQ * DREL * sizeof(std::uint16_t)));
      CUDA_CHECK(cudaMalloc(&pf_sink_in, std::size_t(max_chunk) * HQ * sizeof(float)));

      // Allow >48 KiB dynamic shared memory for prefill WMMA FlashAttention kernel on sm_75/sm_89
      CUDA_CHECK(cudaFuncSetAttribute(sidecar_prefill_attn_kernel<false>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, int(kPrefillSmemBytes)));
      CUDA_CHECK(cudaFuncSetAttribute(sidecar_prefill_attn_kernel<true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, int(kPrefillSmemBytes)));
      CUDA_CHECK(cudaStreamSynchronize(sc_stream));
    }

    worker = std::thread([this] { worker_loop(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_release);
    if (worker.joinable()) worker.join();

    if (sidecar_dev >= 0) {
      ScopedDevice sd(sidecar_dev);
      if (sc_stream) cudaStreamDestroy(sc_stream);
      cudaFree(k_full);
      cudaFree(v_full);
      cudaFree(rel_proj);
      cudaFree(dev_in);
      cudaFree(dev_out);
      cudaFree(dec_part);
      cudaFree(pf_q_in);
      cudaFree(pf_q_rot);
      cudaFree(pf_k_in);
      cudaFree(pf_v_in);
      cudaFree(pf_rel16_in);
      cudaFree(pf_sink_in);
    }
    {
      ScopedDevice sd(primary_dev);
      cudaFree(pri_pf_sink);
      cudaFree(pri_pf_out);
    }
    cudaFreeHost(mb);
    cudaFreeHost(host_in);
    cudaFreeHost(host_out);
    cudaFreeHost(h_pf_q);
    cudaFreeHost(h_pf_k);
    cudaFreeHost(h_pf_v);
    cudaFreeHost(h_pf_rel16);
    cudaFreeHost(h_pf_sink);
  }

  cudaError_t run_decode_on_sidecar(int fi, int M, int p0) {
    const int anc = use_loopdelta ? kFullAnchor[fi] : -1;
    const bool is_ld2 = (anc >= 0);

    // Copy only the active slices of DecodePayloadIn (4 tiny async copies, or 1 if M==MAX_M)
    cudaError_t err = cudaSuccess;
    const std::size_t q_bytes = std::size_t(M) * HQ * D * sizeof(float);
    const std::size_t rel_bytes = std::size_t(M) * HQ * DREL * sizeof(float);
    const std::size_t sink_bytes = std::size_t(M) * HQ * sizeof(float);
    const std::size_t kv_bytes = std::size_t(2 * M) * KV_DIM * sizeof(float);
    if ((err = cudaMemcpyAsync(dev_in->q_rot, host_in->q_rot, q_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(dev_in->rel, host_in->rel, rel_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(dev_in->sink, host_in->sink, sink_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(dev_in->kv_new, host_in->kv_new, kv_bytes, cudaMemcpyHostToDevice, sc_stream)))
      return err;

    std::uint8_t* kc = k_full + full_off[fi];
    std::uint8_t* vc = v_full + full_off[fi];
    const std::uint8_t* akc = is_ld2 ? (k_full + full_off[anc]) : nullptr;
    const std::uint8_t* avc = is_ld2 ? (v_full + full_off[anc]) : nullptr;

    if (is_ld2) {
      sidecar_append_kv_kernel<true><<<2 * M, 256, 0, sc_stream>>>(dev_in->kv_new, p0, M, kc, vc, akc, avc);
    } else {
      sidecar_append_kv_kernel<false><<<2 * M, 256, 0, sc_stream>>>(dev_in->kv_new, p0, M, kc, vc, nullptr, nullptr);
    }

    const int L = p0 + M;
    const int num_splits = std::max(1, std::min(MAX_SPLITS, (L + 255) / 256));
    const float* rp = rel_proj + std::size_t(fi) * DREL * EXT;

    auto launch_attn = [&](auto ld2_tag) {
      constexpr bool LD = decltype(ld2_tag)::value;
      if (M == 1) {
        sidecar_decode_attn_kernel<LD, 1><<<dim3(num_splits, HKV, 1), 256, 0, sc_stream>>>(
            dev_in->q_rot, dev_in->rel, rp, kc, vc, akc, avc, p0, M, num_splits, dec_part);
      } else if (M <= 2) {
        sidecar_decode_attn_kernel<LD, 2><<<dim3(num_splits, HKV, 1), 256, 0, sc_stream>>>(
            dev_in->q_rot, dev_in->rel, rp, kc, vc, akc, avc, p0, M, num_splits, dec_part);
      } else {
        const int z = (M + 3) / 4;
        sidecar_decode_attn_kernel<LD, 4><<<dim3(num_splits, HKV, z), 256, 0, sc_stream>>>(
            dev_in->q_rot, dev_in->rel, rp, kc, vc, akc, avc, p0, M, num_splits, dec_part);
      }
    };
    if (is_ld2) launch_attn(std::true_type{});
    else launch_attn(std::false_type{});

    sidecar_decode_reduce_kernel<<<dim3(HQ, M), 32, 0, sc_stream>>>(dec_part, dev_in->sink, M, num_splits, dev_out->o);
    if ((err = cudaMemcpyAsync(host_out->o, dev_out->o, q_bytes, cudaMemcpyDeviceToHost, sc_stream))) return err;
    return cudaStreamSynchronize(sc_stream);
  }

  cudaError_t run_prefill_on_sidecar(const PrefillJob& job) {
    const int fi = job.full_visit;
    const int pos0 = job.pos0;
    const int T = job.T;
    const int anc = use_loopdelta ? kFullAnchor[fi] : -1;
    const bool is_ld2 = (anc >= 0);

    cudaError_t err = cudaSuccess;
    const std::size_t q_bytes = std::size_t(T) * HQ * D * sizeof(std::uint16_t);
    const std::size_t kv_bytes = std::size_t(T) * KV_DIM * sizeof(std::uint16_t);
    const std::size_t rel_bytes = std::size_t(T) * HQ * DREL * sizeof(std::uint16_t);
    const std::size_t sink_bytes = std::size_t(T) * HQ * sizeof(float);

    if ((err = cudaMemcpyAsync(pf_q_in, h_pf_q, q_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_k_in, h_pf_k, kv_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_v_in, h_pf_v, kv_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_rel16_in, h_pf_rel16, rel_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;
    if ((err = cudaMemcpyAsync(pf_sink_in, h_pf_sink, sink_bytes, cudaMemcpyHostToDevice, sc_stream))) return err;

    std::uint8_t* kc = k_full + full_off[fi];
    std::uint8_t* vc = v_full + full_off[fi];
    const std::uint8_t* akc = is_ld2 ? (k_full + full_off[anc]) : nullptr;
    const std::uint8_t* avc = is_ld2 ? (v_full + full_off[anc]) : nullptr;

    if (is_ld2) {
      sidecar_prefill_quant_kv_kernel<true><<<2 * T, 256, 0, sc_stream>>>(pf_k_in, pf_v_in, pos0, T, kc, vc, akc, avc);
    } else {
      sidecar_prefill_quant_kv_kernel<false><<<2 * T, 256, 0, sc_stream>>>(pf_k_in, pf_v_in, pos0, T, kc, vc, nullptr,
                                                                           nullptr);
    }

    sidecar_prefill_rot_q_kernel<<<(T * HQ + 7) / 8, 256, 0, sc_stream>>>(pf_q_in, T, pf_q_rot);

    const float* rp = rel_proj + std::size_t(fi) * DREL * EXT;
    const dim3 grid((GQA * T + PF_BR - 1) / PF_BR, HKV);
    if (is_ld2) {
      sidecar_prefill_attn_kernel<true><<<grid, 128, kPrefillSmemBytes, sc_stream>>>(
          pf_q_rot, pf_rel16_in, rp, pf_sink_in, kc, vc, akc, avc, pos0, T, pf_q_in);
    } else {
      sidecar_prefill_attn_kernel<false><<<grid, 128, kPrefillSmemBytes, sc_stream>>>(
          pf_q_rot, pf_rel16_in, rp, pf_sink_in, kc, vc, nullptr, nullptr, pos0, T, pf_q_in);
    }

    if ((err = cudaMemcpyAsync(h_pf_q, pf_q_in, q_bytes, cudaMemcpyDeviceToHost, sc_stream))) return err;
    return cudaStreamSynchronize(sc_stream);
  }

  cudaError_t run_rows_transfer(const RowsTransferJob& job) {
    if (job.n <= 0) return cudaSuccess;
    char* p = static_cast<char*>(job.host_ptr);
    cudaError_t err = cudaSuccess;
    for (std::uint8_t* base : {k_full, v_full}) {
      for (int fi = 0; fi < NUM_FULL; ++fi) {
        const std::size_t w = std::size_t(job.n) * full_row_bytes[fi];
        if (job.is_save) {
          err = cudaMemcpyAsync(p, base + full_off[fi], w, cudaMemcpyDefault, sc_stream);
        } else {
          err = cudaMemcpyAsync(base + full_off[fi], p, w, cudaMemcpyDefault, sc_stream);
        }
        if (err != cudaSuccess) return err;
        p += w;
      }
    }
    return cudaStreamSynchronize(sc_stream);
  }

  void worker_loop() {
    cudaSetDevice(sidecar_dev);
    std::uint32_t last_seq = 0;
    int idle_spins = 0;
    while (!stop.load(std::memory_order_acquire)) {
      // Fast-path: check GPU doorbell first (zero lock, sub-microsecond latency)
      const std::uint32_t req = __atomic_load_n(&mb->req_seq, __ATOMIC_ACQUIRE);
      if (req != last_seq) {
        idle_spins = 0;
        const int fi = mb->visit;
        const int M = mb->M;
        const int p0 = static_cast<int>(mb->pos0);
        const cudaError_t err = run_decode_on_sidecar(fi, M, p0);
        mb->status = static_cast<std::int32_t>(err);
        last_seq = req;
        __atomic_store_n(&mb->done_seq, req, __ATOMIC_RELEASE);
        continue;
      }
      // Control-path: prefill or checkpoint row transfer
      const int cmd = ctrl_cmd.load(std::memory_order_acquire);
      if (cmd != 0) {
        idle_spins = 0;
        cudaError_t err = cudaSuccess;
        if (cmd == 1) err = run_prefill_on_sidecar(pf_job);
        else if (cmd == 2) err = run_rows_transfer(rows_job);
        ctrl_status.store(static_cast<int>(err), std::memory_order_release);
        ctrl_cmd.store(0, std::memory_order_release);
        continue;
      }
      if (idle_spins < 20000) {
        ++idle_spins;
        SIDECAR_CPU_PAUSE();
      } else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }
  }
};

Sidecar::Sidecar(int primary_dev, int max_ctx, int max_prefill_chunk, bool use_loopdelta,
                 const std::array<const float*, 8>& rel_proj_primary, cudaStream_t primary_stream)
    : impl_(std::make_unique<Impl>(primary_dev, max_ctx, max_prefill_chunk, use_loopdelta, rel_proj_primary,
                                   primary_stream)) {}

Sidecar::~Sidecar() = default;

int Sidecar::primary_device() const { return impl_->primary_dev; }
int Sidecar::sidecar_device() const { return impl_->sidecar_dev; }
int Sidecar::max_ctx() const { return impl_->max_ctx; }
bool Sidecar::use_loopdelta() const { return impl_->use_loopdelta; }
std::size_t Sidecar::kv_bytes_total() const { return 2 * impl_->total_kv_half_bytes; }

void Sidecar::decode(const DecodeArgs& a, cudaStream_t primary_stream) {
  auto* out_u16 = reinterpret_cast<std::uint16_t*>(a.out);
  const auto* pos_ll = reinterpret_cast<const long long*>(a.pos);
  auto launch = [&](auto m_tag) {
    constexpr int M = decltype(m_tag)::value;
    sidecar_decode_bridge_kernel<M><<<1, 256, 0, primary_stream>>>(
        a.proj, a.q_scale, a.r_scale, a.k_conv, a.v_conv, a.conv_k_state, a.conv_v_state, pos_ll, out_u16,
        a.full_visit, impl_->mb, impl_->host_in, impl_->host_out);
  };
  switch (a.M) {
    case 1: launch(std::integral_constant<int, 1>{}); break;
    case 2: launch(std::integral_constant<int, 2>{}); break;
    case 3: launch(std::integral_constant<int, 3>{}); break;
    case 4: launch(std::integral_constant<int, 4>{}); break;
    case 5: launch(std::integral_constant<int, 5>{}); break;
    case 6: launch(std::integral_constant<int, 6>{}); break;
    case 7: launch(std::integral_constant<int, 7>{}); break;
    case 8: launch(std::integral_constant<int, 8>{}); break;
    default: throw std::invalid_argument("Sidecar::decode: M must be in 1..8");
  }
  CUDA_CHECK(cudaGetLastError());
}

void Sidecar::prefill(const PrefillArgs& a, cudaStream_t primary_stream) {
  if (a.T <= 0) return;
  if (a.T > impl_->max_chunk) {
    throw std::invalid_argument("Sidecar::prefill: T exceeds max_prefill_chunk");
  }
  const int T = a.T;
  const auto* proj_u16 = reinterpret_cast<const std::uint16_t*>(a.proj);
  const int sink_n = T * HQ;
  sidecar_extract_sink_kernel<<<(sink_n + 255) / 256, 256, 0, primary_stream>>>(proj_u16, a.ld, T, impl_->pri_pf_sink);

  const std::size_t q_bytes = std::size_t(T) * HQ * D * sizeof(std::uint16_t);
  const std::size_t kv_bytes = std::size_t(T) * KV_DIM * sizeof(std::uint16_t);
  const std::size_t rel_bytes = std::size_t(T) * HQ * DREL * sizeof(std::uint16_t);
  const std::size_t sink_bytes = std::size_t(T) * HQ * sizeof(float);

  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_q, a.q, q_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_k, a.k, kv_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_v, a.v, kv_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_rel16, a.rel16, rel_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaMemcpyAsync(impl_->h_pf_sink, impl_->pri_pf_sink, sink_bytes, cudaMemcpyDeviceToHost, primary_stream));
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));

  impl_->pf_job = PrefillJob{a.full_visit, a.pos0, T};
  impl_->ctrl_cmd.store(1, std::memory_order_release);
  while (impl_->ctrl_cmd.load(std::memory_order_acquire) != 0) SIDECAR_CPU_PAUSE();
  const int st = impl_->ctrl_status.load(std::memory_order_acquire);
  if (st != 0) CUDA_CHECK(static_cast<cudaError_t>(st));

  CUDA_CHECK(cudaMemcpyAsync(impl_->pri_pf_out, impl_->h_pf_q, q_bytes, cudaMemcpyHostToDevice, primary_stream));
  const int total = T * HQ * D;
  sidecar_prefill_gate_kernel<<<(total + 255) / 256, 256, 0, primary_stream>>>(
      impl_->pri_pf_out, proj_u16, a.ld, T, reinterpret_cast<std::uint16_t*>(a.out));
  CUDA_CHECK(cudaGetLastError());
}

void Sidecar::save_full_rows(void* dst, int n, cudaStream_t primary_stream) {
  if (n <= 0) return;
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));
  impl_->rows_job = RowsTransferJob{true, dst, n};
  impl_->ctrl_cmd.store(2, std::memory_order_release);
  while (impl_->ctrl_cmd.load(std::memory_order_acquire) != 0) SIDECAR_CPU_PAUSE();
  const int st = impl_->ctrl_status.load(std::memory_order_acquire);
  if (st != 0) CUDA_CHECK(static_cast<cudaError_t>(st));
}

void Sidecar::restore_full_rows(const void* src, int n, cudaStream_t primary_stream) {
  if (n <= 0) return;
  CUDA_CHECK(cudaStreamSynchronize(primary_stream));
  impl_->rows_job = RowsTransferJob{false, const_cast<void*>(src), n};
  impl_->ctrl_cmd.store(2, std::memory_order_release);
  while (impl_->ctrl_cmd.load(std::memory_order_acquire) != 0) SIDECAR_CPU_PAUSE();
  const int st = impl_->ctrl_status.load(std::memory_order_acquire);
  if (st != 0) CUDA_CHECK(static_cast<cudaError_t>(st));
}

}  // namespace ingine::kernels::sidecar
