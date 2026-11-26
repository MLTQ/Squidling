// TurboQuant 4-bit (TQ4) KV cache oracle tests + RTX 4090 long-context decode microbenchmark.
// Tests:
//   1. prefill::attn_prep (out_tq4=true) exact TQ4 encoding against host FP64 reference.
//   2. prefill::attention (kv_tq4=true) against FP64 attention oracle over TQ4-reconstructed K/V.
//   3. attn::attn_decode (cache_tq4=true) for M = 1, 2, 4, 8 against FP64 oracle (output + new cache rows).
//   4. Long-context decode attention latency benchmark: FP8 vs TQ4 at 64K, 131K, and 262K keys (M = 1 and M = 4).
#include "kernels/oracle.h"

#include "kernels/attn/attn.h"
#include "kernels/common/loopdelta.cuh"
#include "kernels/common/tq4.cuh"
#include "kernels/prefill/prefill.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace ingine::test;
namespace attn = ingine::kernels::attn;
namespace prefill = ingine::kernels::prefill;
namespace tq4 = ingine::kernels::tq4;
namespace ld2 = ingine::kernels::ld2;

namespace {

constexpr int HQ = 24, HKV = 8, D = 128, DREL = 16, EXT = 1024, C = HKV * D;
constexpr int OFF_GATE = 3072, OFF_REL = 6144, OFF_SINK = 6528, OFF_K = 6552, OFF_V = 7576, OFF_KDYN = 8600,
              OFF_VDYN = 8632;
constexpr int R_FULL = 8664;
constexpr double QK_CLIP = 22.627416997969522, REL_CLIP = 8.0;
cudaStream_t g_stream = nullptr;

void clip_rows(std::vector<double>& x, int rows, int n, double t) {
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[size_t(r) * n + i] * x[size_t(r) * n + i];
    const double f = std::min(1.0, t / (std::sqrt(ss) + 1e-6));
    for (int i = 0; i < n; ++i) x[size_t(r) * n + i] *= f;
  }
}

struct Tq4Cache {
  std::vector<double> k_orig, v_orig;    // [rows, 8, 128] unquantized values
  std::vector<double> k_recon, v_recon;  // [rows, 8, 128] TQ4-reconstructed values in original space
  std::vector<uint8_t> kb, vb;           // [rows, 528] packed TQ4 bytes
};

Tq4Cache make_tq4_cache(Rng& rng, int rows) {
  Tq4Cache c;
  c.k_orig.resize(size_t(rows) * C);
  c.v_orig.resize(size_t(rows) * C);
  c.k_recon.resize(size_t(rows) * C);
  c.v_recon.resize(size_t(rows) * C);
  c.kb.assign(size_t(rows) * tq4::kRowBytes, 0);
  c.vb.assign(size_t(rows) * tq4::kRowBytes, 0);
  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < HKV; ++g) {
      double k[D], v[D];
      const double scale = rng.uniform(0.5, 3.5);
      double ss = 0, sv = 0;
      for (int d = 0; d < D; ++d) k[d] = rng.normal() * scale, ss += k[d] * k[d];
      const double f = std::min(1.0, QK_CLIP / (std::sqrt(ss) + 1e-6));
      for (int d = 0; d < D; ++d) v[d] = rng.normal(), sv += v[d] * v[d];
      const double rv = 1.0 / std::sqrt(sv / D + 1e-6);
      for (int d = 0; d < D; ++d) {
        k[d] = round_bf16(float(k[d] * f));
        v[d] = round_bf16(float(v[d] * rv));
        c.k_orig[(size_t(r) * HKV + g) * D + d] = k[d];
        c.v_orig[(size_t(r) * HKV + g) * D + d] = v[d];
      }
      uint8_t* kr = &c.kb[size_t(r) * tq4::kRowBytes];
      uint8_t* vr = &c.vb[size_t(r) * tq4::kRowBytes];
      __half ksc{}, vsc{};
      tq4::host_encode_head(k, kr + g * tq4::kHeadCodeBytes, &ksc, &c.k_recon[(size_t(r) * HKV + g) * D]);
      tq4::host_encode_head(v, vr + g * tq4::kHeadCodeBytes, &vsc, &c.v_recon[(size_t(r) * HKV + g) * D]);
      std::memcpy(kr + tq4::kScaleOffset + g * 2, &ksc, 2);
      std::memcpy(vr + tq4::kScaleOffset + g * 2, &vsc, 2);
    }
  }
  return c;
}

bool test_decode_tq4(Rng& rng, int M, int p0, const char* tag) {
  const int CAP = p0 + M + 64;
  std::vector<float> proj(size_t(M) * R_FULL);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < R_FULL; ++r) {
      double s = 1.0;
      if (r >= OFF_REL && r < OFF_SINK) s = 3.0;
      else if (r >= OFF_SINK && r < OFF_K) s = 2.0;
      else if (r >= OFF_KDYN) s = 0.3;
      proj[size_t(m) * R_FULL + r] = round_bf16(float(rng.normal() * s));
    }
  std::vector<float> q_scale = randn(rng, HQ * D, 0.3), r_scale = randn(rng, HQ * DREL, 0.3);
  for (auto& v : q_scale) v = round_bf16(v + 1.f);
  for (auto& v : r_scale) v = round_bf16(v + 1.f);
  std::vector<float> rel_proj = randn_bf16(rng, size_t(DREL) * EXT, 0.2);
  std::vector<float> kc = randn_bf16(rng, 4 * C, 0.3), vc = randn_bf16(rng, 4 * C, 0.3);
  std::vector<float> ck0 = randn(rng, 3 * C, 1.0), cv0 = randn(rng, 3 * C, 1.0);
  Tq4Cache cache = make_tq4_cache(rng, CAP);

  DeviceArray<float> dproj(proj), dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kc), dvc(vc), dck(ck0), dcv(cv0);
  DeviceArray<uint8_t> dk(cache.kb), dv(cache.vb);
  DeviceArray<int64_t> dpos(std::vector<int64_t>{p0});
  DeviceArray<uint8_t> ws(attn::workspace_bytes(8));
  INGINE_TEST_CUDA(cudaMemset(ws.get(), 0, attn::workspace_bytes(8)));
  DeviceArray<__nv_bfloat16> out(size_t(M) * HQ * D);

  attn::DecodeArgs a;
  a.proj = dproj.get(); a.M = M; a.q_scale = dqs.get(); a.r_scale = drs.get(); a.rel_proj = drp.get();
  a.k_conv = dkc.get(); a.v_conv = dvc.get(); a.conv_k_state = dck.get(); a.conv_v_state = dcv.get();
  a.k_cache = dk.get(); a.v_cache = dv.get(); a.cache_tq4 = true; a.cache_rows = CAP;
  a.pos = dpos.get(); a.window = 0; a.log_scaling = true;
  a.workspace = ws.get(); a.workspace_size = attn::workspace_bytes(8); a.out = out.get();

  attn::attn_decode(a, g_stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream));

  // ---- FP64 Oracle over TQ4-reconstructed K/V (exact match to rotated-domain math)
  std::vector<double> q(size_t(M) * HQ * D), rel(size_t(M) * HQ * DREL);
  for (int m = 0; m < M; ++m) {
    const double tau = 1.0 + 0.1 * std::log(std::max(double(p0 + m + 1) / 8192.0, 1.0));
    std::vector<double> qm(HQ * D), rm(HQ * DREL);
    for (int i = 0; i < HQ * D; ++i) qm[i] = double(proj[size_t(m) * R_FULL + i]) * q_scale[i];
    for (int i = 0; i < HQ * DREL; ++i) rm[i] = double(proj[size_t(m) * R_FULL + OFF_REL + i]) * r_scale[i];
    clip_rows(qm, HQ, D, QK_CLIP);
    clip_rows(rm, HQ, DREL, REL_CLIP);
    for (int i = 0; i < HQ * D; ++i) q[size_t(m) * HQ * D + i] = rbf(rbf(qm[i]) * tau);
    for (int i = 0; i < HQ * DREL; ++i) rel[size_t(m) * HQ * DREL + i] = rbf(rbf(rm[i]) * tau);
  }
  std::vector<double> rl(size_t(M) * HQ * EXT, 0.0);
  for (int m = 0; m < M; ++m)
    for (int h = 0; h < HQ; ++h)
      for (int d = 0; d < EXT; ++d) {
        double s = 0;
        for (int j = 0; j < DREL; ++j) s += rel[(size_t(m) * HQ + h) * DREL + j] * rel_proj[size_t(j) * EXT + d];
        rl[(size_t(m) * HQ + h) * EXT + d] = rbf(s);
      }

  // New K/V through dynamic conv -> clip / rms_norm -> TQ4 quant+dequant
  std::vector<double> nk_recon(size_t(M) * C), nv_recon(size_t(M) * C);
  for (int kv = 0; kv < 2; ++kv) {
    const auto& st = kv ? cv0 : ck0;
    const auto& wt = kv ? vc : kc;
    const int off = kv ? OFF_V : OFF_K, dyn_off = kv ? OFF_VDYN : OFF_KDYN;
    std::vector<double> ext(size_t(3 + M) * C);
    for (int i = 0; i < 3 * C; ++i) ext[i] = st[i];
    for (int m = 0; m < M; ++m)
      for (int c = 0; c < C; ++c) ext[size_t(3 + m) * C + c] = proj[size_t(m) * R_FULL + off + c];
    for (int m = 0; m < M; ++m) {
      for (int g = 0; g < HKV; ++g) {
        double v[D];
        double ss = 0;
        for (int d = 0; d < D; ++d) {
          const int ch = g * D + d;
          double acc = 0;
          for (int lag = 0; lag < 4; ++lag) {
            const double w = double(wt[lag * C + ch]) + double(proj[size_t(m) * R_FULL + dyn_off + g * 4 + lag]);
            acc += w * ext[size_t(m + 3 - lag) * C + ch];
          }
          v[d] = rbf((acc + ext[size_t(m + 3) * C + ch]) / 3.0);
          ss += v[d] * v[d];
        }
        const double f = kv == 0 ? std::min(1.0, QK_CLIP / (std::sqrt(ss) + 1e-6)) : 1.0 / std::sqrt(ss / D + 1e-6);
        for (int d = 0; d < D; ++d) v[d] = rbf(v[d] * f);
        uint8_t dummy[tq4::kHeadCodeBytes];
        __half sc{};
        double* dst = (kv ? nv_recon.data() : nk_recon.data()) + (size_t(m) * HKV + g) * D;
        tq4::host_encode_head(v, dummy, &sc, dst);
      }
    }
  }

  std::vector<double> exact(size_t(M) * HQ * D), spec(exact.size());
  for (int m = 0; m < M; ++m) {
    const int P = p0 + m;
    for (int h = 0; h < HQ; ++h) {
      const int g = h / 3;
      const double* qh = &q[(size_t(m) * HQ + h) * D];
      const int L = p0 + m + 1;
      std::vector<double> s(L);
      double mx = proj[size_t(m) * R_FULL + OFF_SINK + h];
      for (int j = 0; j < L; ++j) {
        const double* kj = j < p0 ? &cache.k_recon[(size_t(j) * HKV + g) * D]
                                  : &nk_recon[(size_t(j - p0) * HKV + g) * D];
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += qh[d] * kj[d];
        const int dist = P - j;
        s[j] = dot / std::sqrt(128.0) + (dist < EXT ? rl[(size_t(m) * HQ + h) * EXT + dist] : 0.0);
        mx = std::max(mx, s[j]);
      }
      double den = std::exp(proj[size_t(m) * R_FULL + OFF_SINK + h] - mx);
      double o[D] = {};
      for (int j = 0; j < L; ++j) {
        const double* vj = j < p0 ? &cache.v_recon[(size_t(j) * HKV + g) * D]
                                  : &nv_recon[(size_t(j - p0) * HKV + g) * D];
        const double e = std::exp(s[j] - mx);
        den += e;
        for (int d = 0; d < D; ++d) o[d] += e * vj[d];
      }
      for (int d = 0; d < D; ++d) {
        const size_t i = (size_t(m) * HQ + h) * D + d;
        const double gate = 1.0 / (1.0 + std::exp(-double(proj[size_t(m) * R_FULL + OFF_GATE + h * D + d])));
        exact[i] = o[d] / den * gate;
        spec[i] = rbf(rbf(o[d] / den) * gate);
      }
    }
  }

  // Verify output matches FP64 TQ4 oracle (rotated Q'/K' BF16 rounding in MMA / s_nkv shifts by <= 1-2 BF16 ULPs)
  bool ok = Check{(std::string(tag) + " out").c_str(), 1.0 / 64, 5e-3, 1.0}(bf16_download(out), exact);

  // Verify newly written TQ4 cache rows decode to match nk_recon / nv_recon
  const auto got_kb = dk.download(), got_vb = dv.download();
  std::vector<float> got_k, got_v;
  std::vector<double> want_k, want_v;
  for (int m = 0; m < M; ++m) {
    const int row = p0 + m;
    for (int g = 0; g < HKV; ++g) {
      double dk_out[D], dv_out[D];
      __half ksc{}, vsc{};
      std::memcpy(&ksc, &got_kb[size_t(row) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      std::memcpy(&vsc, &got_vb[size_t(row) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      tq4::host_decode_head(&got_kb[size_t(row) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], ksc, dk_out);
      tq4::host_decode_head(&got_vb[size_t(row) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], vsc, dv_out);
      for (int d = 0; d < D; ++d) {
        got_k.push_back(float(dk_out[d]));
        got_v.push_back(float(dv_out[d]));
        want_k.push_back(nk_recon[(size_t(m) * HKV + g) * D + d]);
        want_v.push_back(nv_recon[(size_t(m) * HKV + g) * D + d]);
      }
    }
  }
  ok &= Check{(std::string(tag) + " new K").c_str(), 1.0 / 16, 2e-2, 0.02}(got_k, want_k);
  ok &= Check{(std::string(tag) + " new V").c_str(), 1.0 / 16, 2e-2, 0.02}(got_v, want_v);
  return ok;
}

bool test_prefill_tq4(Rng& rng, int pos0, int T, const char* tag) {
  const int L = pos0 + T;
  std::vector<float> proj_f = randn_bf16(rng, size_t(T) * R_FULL, 0.7);
  std::vector<float> q_scale = randn(rng, HQ * D, 0.3), r_scale = randn(rng, HQ * DREL, 0.3);
  for (auto& v : q_scale) v = round_bf16(v + 1.f);
  for (auto& v : r_scale) v = round_bf16(v + 1.f);
  std::vector<float> rel_proj = randn_bf16(rng, size_t(DREL) * EXT, 0.2);
  std::vector<float> kw = randn_bf16(rng, 4 * C, 0.3), vw = randn_bf16(rng, 4 * C, 0.3);
  std::vector<float> ck = randn(rng, 3 * C, 1.0), cv = randn(rng, 3 * C, 1.0);
  Tq4Cache cache = make_tq4_cache(rng, L);

  DeviceArray<__nv_bfloat16> dproj(to_bf16(proj_f));
  DeviceArray<float> dqs(q_scale), drs(r_scale), drp(rel_proj), dkw(kw), dvw(vw), dck(ck), dcv(cv);
  DeviceArray<__nv_bfloat16> dq(size_t(T) * HQ * D), drel16(size_t(T) * HQ * DREL), drel(size_t(T) * HQ * EXT);
  DeviceArray<__nv_bfloat16> dout(size_t(T) * HQ * D);
  DeviceArray<uint8_t> dk(cache.kb), dv(cache.vb);

  prefill::AttnPrepParams ap;
  ap.proj = dproj.get(); ap.ld = R_FULL; ap.T = T; ap.pos0 = pos0; ap.full = true;
  ap.q_scale = dqs.get(); ap.r_scale = drs.get(); ap.k_w = dkw.get(); ap.v_w = dvw.get();
  ap.conv_k = dck.get(); ap.conv_v = dcv.get(); ap.q = dq.get(); ap.rel = drel16.get();
  ap.k_out = dk.get() + size_t(pos0) * tq4::kRowBytes;
  ap.v_out = dv.get() + size_t(pos0) * tq4::kRowBytes;
  ap.out_tq4 = true;
  prefill::attn_prep(ap, g_stream);
  prefill::rel_logits(drel16.get(), drp.get(), T, drel.get(), g_stream);

  prefill::AttnParams at;
  at.q = dq.get(); at.k = dk.get(); at.v = dv.get(); at.kv_tq4 = true;
  at.L = L; at.T = T; at.pos0 = pos0; at.window = 0;
  at.rel = drel.get(); at.proj = dproj.get(); at.ld = R_FULL; at.out = dout.get();
  prefill::attention(at, g_stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream));

  // Decode the actual written cache rows [0, L) into FP64 and compute exact reference attention
  const auto got_kb = dk.download(), got_vb = dv.download();
  const auto got_q = bf16_download(dq), got_rel = bf16_download(drel);
  std::vector<double> kd(size_t(L) * C), vd(size_t(L) * C);
  for (int j = 0; j < L; ++j)
    for (int g = 0; g < HKV; ++g) {
      __half ksc{}, vsc{};
      std::memcpy(&ksc, &got_kb[size_t(j) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      std::memcpy(&vsc, &got_vb[size_t(j) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      tq4::host_decode_head(&got_kb[size_t(j) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], ksc,
                            &kd[(size_t(j) * HKV + g) * D]);
      tq4::host_decode_head(&got_vb[size_t(j) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], vsc,
                            &vd[(size_t(j) * HKV + g) * D]);
    }

  std::vector<double> exact(size_t(T) * HQ * D), spec(exact.size());
  for (int t = 0; t < T; ++t) {
    const int P = pos0 + t;
    for (int h = 0; h < HQ; ++h) {
      const int g = h / 3;
      double mx = -1e300;
      std::vector<double> s(P + 1);
      for (int j = 0; j <= P; ++j) {
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += double(got_q[(size_t(t) * HQ + h) * D + d]) * kd[(size_t(j) * HKV + g) * D + d];
        const int dist = P - j;
        s[j] = dot / std::sqrt(128.0) + (dist < EXT ? double(got_rel[(size_t(t) * HQ + h) * EXT + dist]) : 0.0);
        mx = std::max(mx, s[j]);
      }
      double den = 0;
      double o[D] = {};
      for (int j = 0; j <= P; ++j) {
        const double e = std::exp(s[j] - mx);
        den += e;
        for (int d = 0; d < D; ++d) o[d] += e * vd[(size_t(j) * HKV + g) * D + d];
      }
      const double lse = mx + std::log(den);
      const double sink = double(proj_f[size_t(t) * R_FULL + OFF_SINK + h]);
      const double fac = 1.0 / (1.0 + std::exp(-(lse - sink)));
      for (int d = 0; d < D; ++d) {
        const size_t i = (size_t(t) * HQ + h) * D + d;
        const double gate = 1.0 / (1.0 + std::exp(-double(proj_f[size_t(t) * R_FULL + OFF_GATE + h * D + d])));
        exact[i] = (o[d] / den) * fac * gate;
        spec[i] = rbf(rbf((o[d] / den) * fac) * gate);
      }
    }
  }
  return Check{(std::string(tag) + " prefill out").c_str(), 1.0 / 64, 5e-3, 1.0}(bf16_download(dout), exact);
}

struct Ld2Cache {
  Tq4Cache anc;
  std::vector<double> k_recon, v_recon;  // [rows, 8, 128] LD2-reconstructed values in original space
  std::vector<uint8_t> kb, vb;           // [rows, 288] packed LD2 bytes
};

Ld2Cache make_ld2_cache(Rng& rng, int rows) {
  Ld2Cache c;
  c.anc = make_tq4_cache(rng, rows);
  c.k_recon.resize(size_t(rows) * C);
  c.v_recon.resize(size_t(rows) * C);
  c.kb.assign(size_t(rows) * ld2::kRowBytes, 0);
  c.vb.assign(size_t(rows) * ld2::kRowBytes, 0);
  for (int r = 0; r < rows; ++r) {
    for (int g = 0; g < HKV; ++g) {
      double k[D], v[D];
      // Correlated pass-1/2 K & V (~0.9 cosine similarity with pass-0 anchor)
      for (int d = 0; d < D; ++d) {
        k[d] = 0.9 * c.anc.k_orig[(size_t(r) * HKV + g) * D + d] + rng.normal() * 0.4;
        v[d] = 0.8 * c.anc.v_orig[(size_t(r) * HKV + g) * D + d] + rng.normal() * 0.5;
      }
      const uint8_t* akr = &c.anc.kb[size_t(r) * tq4::kRowBytes];
      const uint8_t* avr = &c.anc.vb[size_t(r) * tq4::kRowBytes];
      __half aksc{}, avsc{};
      std::memcpy(&aksc, akr + tq4::kScaleOffset + g * 2, 2);
      std::memcpy(&avsc, avr + tq4::kScaleOffset + g * 2, 2);
      uint8_t* kr = &c.kb[size_t(r) * ld2::kRowBytes];
      uint8_t* vr = &c.vb[size_t(r) * ld2::kRowBytes];
      __half2 km{}, vm{};
      ld2::host_encode_head(k, akr + g * tq4::kHeadCodeBytes, aksc, kr + g * ld2::kHeadCodeBytes, &km,
                            &c.k_recon[(size_t(r) * HKV + g) * D]);
      ld2::host_encode_head(v, avr + g * tq4::kHeadCodeBytes, avsc, vr + g * ld2::kHeadCodeBytes, &vm,
                            &c.v_recon[(size_t(r) * HKV + g) * D]);
      std::memcpy(kr + ld2::kMetaOffset + g * 4, &km, 4);
      std::memcpy(vr + ld2::kMetaOffset + g * 4, &vm, 4);
    }
  }
  return c;
}

bool test_decode_ld2(Rng& rng, int M, int p0, const char* tag) {
  const int CAP = p0 + M + 64;
  std::vector<float> proj(size_t(M) * R_FULL);
  for (int m = 0; m < M; ++m)
    for (int r = 0; r < R_FULL; ++r) {
      double s = 1.0;
      if (r >= OFF_REL && r < OFF_SINK) s = 3.0;
      else if (r >= OFF_SINK && r < OFF_K) s = 2.0;
      else if (r >= OFF_KDYN) s = 0.3;
      proj[size_t(m) * R_FULL + r] = round_bf16(float(rng.normal() * s));
    }
  std::vector<float> q_scale = randn(rng, HQ * D, 0.3), r_scale = randn(rng, HQ * DREL, 0.3);
  for (auto& v : q_scale) v = round_bf16(v + 1.f);
  for (auto& v : r_scale) v = round_bf16(v + 1.f);
  std::vector<float> rel_proj = randn_bf16(rng, size_t(DREL) * EXT, 0.2);
  std::vector<float> kc = randn_bf16(rng, 4 * C, 0.3), vc = randn_bf16(rng, 4 * C, 0.3);
  std::vector<float> ck0 = randn(rng, 3 * C, 1.0), cv0 = randn(rng, 3 * C, 1.0);
  Ld2Cache cache = make_ld2_cache(rng, CAP);

  DeviceArray<float> dproj(proj), dqs(q_scale), drs(r_scale), drp(rel_proj), dkc(kc), dvc(vc), dck(ck0), dcv(cv0);
  DeviceArray<uint8_t> dak(cache.anc.kb), dav(cache.anc.vb);
  DeviceArray<uint8_t> dk(cache.kb), dv(cache.vb);
  DeviceArray<int64_t> dpos(std::vector<int64_t>{p0});
  DeviceArray<uint8_t> ws(attn::workspace_bytes(8));
  INGINE_TEST_CUDA(cudaMemset(ws.get(), 0, attn::workspace_bytes(8)));
  DeviceArray<__nv_bfloat16> out(size_t(M) * HQ * D);

  attn::DecodeArgs a;
  a.proj = dproj.get(); a.M = M; a.q_scale = dqs.get(); a.r_scale = drs.get(); a.rel_proj = drp.get();
  a.k_conv = dkc.get(); a.v_conv = dvc.get(); a.conv_k_state = dck.get(); a.conv_v_state = dcv.get();
  a.k_cache = dk.get(); a.v_cache = dv.get(); a.k_anchor = dak.get(); a.v_anchor = dav.get();
  a.cache_ld2 = true; a.cache_rows = CAP;
  a.pos = dpos.get(); a.window = 0; a.log_scaling = true;
  a.workspace = ws.get(); a.workspace_size = attn::workspace_bytes(8); a.out = out.get();

  attn::attn_decode(a, g_stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream));

  // FP64 oracle over LD2-reconstructed K/V
  std::vector<double> q(size_t(M) * HQ * D), rel(size_t(M) * HQ * DREL);
  for (int m = 0; m < M; ++m) {
    const double tau = 1.0 + 0.1 * std::log(std::max(double(p0 + m + 1) / 8192.0, 1.0));
    std::vector<double> qm(HQ * D), rm(HQ * DREL);
    for (int i = 0; i < HQ * D; ++i) qm[i] = double(proj[size_t(m) * R_FULL + i]) * q_scale[i];
    for (int i = 0; i < HQ * DREL; ++i) rm[i] = double(proj[size_t(m) * R_FULL + OFF_REL + i]) * r_scale[i];
    clip_rows(qm, HQ, D, QK_CLIP);
    clip_rows(rm, HQ, DREL, REL_CLIP);
    for (int i = 0; i < HQ * D; ++i) q[size_t(m) * HQ * D + i] = rbf(rbf(qm[i]) * tau);
    for (int i = 0; i < HQ * DREL; ++i) rel[size_t(m) * HQ * DREL + i] = rbf(rbf(rm[i]) * tau);
  }
  std::vector<double> rl(size_t(M) * HQ * EXT, 0.0);
  for (int m = 0; m < M; ++m)
    for (int h = 0; h < HQ; ++h)
      for (int d = 0; d < EXT; ++d) {
        double s = 0;
        for (int j = 0; j < DREL; ++j) s += rel[(size_t(m) * HQ + h) * DREL + j] * rel_proj[size_t(j) * EXT + d];
        rl[(size_t(m) * HQ + h) * EXT + d] = rbf(s);
      }

  std::vector<double> nk_recon(size_t(M) * C), nv_recon(size_t(M) * C);
  for (int kv = 0; kv < 2; ++kv) {
    const auto& st = kv ? cv0 : ck0;
    const auto& wt = kv ? vc : kc;
    const auto& abuf = kv ? cache.anc.vb : cache.anc.kb;
    const int off = kv ? OFF_V : OFF_K, dyn_off = kv ? OFF_VDYN : OFF_KDYN;
    std::vector<double> ext(size_t(3 + M) * C);
    for (int i = 0; i < 3 * C; ++i) ext[i] = st[i];
    for (int m = 0; m < M; ++m)
      for (int c = 0; c < C; ++c) ext[size_t(3 + m) * C + c] = proj[size_t(m) * R_FULL + off + c];
    for (int m = 0; m < M; ++m) {
      const uint8_t* arow = &abuf[size_t(p0 + m) * tq4::kRowBytes];
      for (int g = 0; g < HKV; ++g) {
        double v[D];
        double ss = 0;
        for (int d = 0; d < D; ++d) {
          const int ch = g * D + d;
          double acc = 0;
          for (int lag = 0; lag < 4; ++lag) {
            const double w = double(wt[lag * C + ch]) + double(proj[size_t(m) * R_FULL + dyn_off + g * 4 + lag]);
            acc += w * ext[size_t(m + 3 - lag) * C + ch];
          }
          v[d] = rbf((acc + ext[size_t(m + 3) * C + ch]) / 3.0);
          ss += v[d] * v[d];
        }
        const double f = kv == 0 ? std::min(1.0, QK_CLIP / (std::sqrt(ss) + 1e-6)) : 1.0 / std::sqrt(ss / D + 1e-6);
        for (int d = 0; d < D; ++d) v[d] = rbf(v[d] * f);
        __half asc{};
        std::memcpy(&asc, arow + tq4::kScaleOffset + g * 2, 2);
        uint8_t dummy[ld2::kHeadCodeBytes];
        __half2 dm{};
        double* dst = (kv ? nv_recon.data() : nk_recon.data()) + (size_t(m) * HKV + g) * D;
        ld2::host_encode_head(v, arow + g * tq4::kHeadCodeBytes, asc, dummy, &dm, dst);
      }
    }
  }

  std::vector<double> exact(size_t(M) * HQ * D);
  for (int m = 0; m < M; ++m) {
    const int P = p0 + m;
    for (int h = 0; h < HQ; ++h) {
      const int g = h / 3;
      const double* qh = &q[(size_t(m) * HQ + h) * D];
      const int L = p0 + m + 1;
      std::vector<double> s(L);
      double mx = proj[size_t(m) * R_FULL + OFF_SINK + h];
      for (int j = 0; j < L; ++j) {
        const double* kj = j < p0 ? &cache.k_recon[(size_t(j) * HKV + g) * D]
                                  : &nk_recon[(size_t(j - p0) * HKV + g) * D];
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += qh[d] * kj[d];
        const int dist = P - j;
        s[j] = dot / std::sqrt(128.0) + (dist < EXT ? rl[(size_t(m) * HQ + h) * EXT + dist] : 0.0);
        mx = std::max(mx, s[j]);
      }
      double den = std::exp(proj[size_t(m) * R_FULL + OFF_SINK + h] - mx);
      double o[D] = {};
      for (int j = 0; j < L; ++j) {
        const double* vj = j < p0 ? &cache.v_recon[(size_t(j) * HKV + g) * D]
                                  : &nv_recon[(size_t(j - p0) * HKV + g) * D];
        const double e = std::exp(s[j] - mx);
        den += e;
        for (int d = 0; d < D; ++d) o[d] += e * vj[d];
      }
      for (int d = 0; d < D; ++d) {
        const size_t i = (size_t(m) * HQ + h) * D + d;
        const double gate = 1.0 / (1.0 + std::exp(-double(proj[size_t(m) * R_FULL + OFF_GATE + h * D + d])));
        exact[i] = o[d] / den * gate;
      }
    }
  }

  bool ok = Check{(std::string(tag) + " out").c_str(), 1.0 / 64, 5e-3, 1.0}(bf16_download(out), exact);
  const auto got_kb = dk.download(), got_vb = dv.download();
  std::vector<float> got_k, got_v;
  std::vector<double> want_k, want_v;
  for (int m = 0; m < M; ++m) {
    const int row = p0 + m;
    for (int g = 0; g < HKV; ++g) {
      double dk_out[D], dv_out[D];
      __half aksc{}, avsc{};
      __half2 km{}, vm{};
      std::memcpy(&aksc, &cache.anc.kb[size_t(row) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      std::memcpy(&avsc, &cache.anc.vb[size_t(row) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      std::memcpy(&km, &got_kb[size_t(row) * ld2::kRowBytes + ld2::kMetaOffset + g * 4], 4);
      std::memcpy(&vm, &got_vb[size_t(row) * ld2::kRowBytes + ld2::kMetaOffset + g * 4], 4);
      ld2::host_decode_head(&cache.anc.kb[size_t(row) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], aksc,
                            &got_kb[size_t(row) * ld2::kRowBytes + g * ld2::kHeadCodeBytes], km, dk_out);
      ld2::host_decode_head(&cache.anc.vb[size_t(row) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], avsc,
                            &got_vb[size_t(row) * ld2::kRowBytes + g * ld2::kHeadCodeBytes], vm, dv_out);
      for (int d = 0; d < D; ++d) {
        got_k.push_back(float(dk_out[d]));
        got_v.push_back(float(dv_out[d]));
        want_k.push_back(nk_recon[(size_t(m) * HKV + g) * D + d]);
        want_v.push_back(nv_recon[(size_t(m) * HKV + g) * D + d]);
      }
    }
  }
  ok &= Check{(std::string(tag) + " new K").c_str(), 1.0 / 16, 2e-2, 0.02}(got_k, want_k);
  ok &= Check{(std::string(tag) + " new V").c_str(), 1.0 / 16, 2e-2, 0.02}(got_v, want_v);
  return ok;
}

bool test_prefill_ld2(Rng& rng, int pos0, int T, const char* tag) {
  const int L = pos0 + T;
  std::vector<float> proj_f = randn_bf16(rng, size_t(T) * R_FULL, 0.7);
  std::vector<float> q_scale = randn(rng, HQ * D, 0.3), r_scale = randn(rng, HQ * DREL, 0.3);
  for (auto& v : q_scale) v = round_bf16(v + 1.f);
  for (auto& v : r_scale) v = round_bf16(v + 1.f);
  std::vector<float> rel_proj = randn_bf16(rng, size_t(DREL) * EXT, 0.2);
  std::vector<float> kw = randn_bf16(rng, 4 * C, 0.3), vw = randn_bf16(rng, 4 * C, 0.3);
  std::vector<float> ck = randn(rng, 3 * C, 1.0), cv = randn(rng, 3 * C, 1.0);
  Ld2Cache cache = make_ld2_cache(rng, L);

  DeviceArray<__nv_bfloat16> dproj(to_bf16(proj_f));
  DeviceArray<float> dqs(q_scale), drs(r_scale), drp(rel_proj), dkw(kw), dvw(vw), dck(ck), dcv(cv);
  DeviceArray<__nv_bfloat16> dq(size_t(T) * HQ * D), drel16(size_t(T) * HQ * DREL), drel(size_t(T) * HQ * EXT);
  DeviceArray<__nv_bfloat16> dout(size_t(T) * HQ * D);
  DeviceArray<uint8_t> dak(cache.anc.kb), dav(cache.anc.vb), dk(cache.kb), dv(cache.vb);

  prefill::AttnPrepParams ap;
  ap.proj = dproj.get(); ap.ld = R_FULL; ap.T = T; ap.pos0 = pos0; ap.full = true;
  ap.q_scale = dqs.get(); ap.r_scale = drs.get(); ap.k_w = dkw.get(); ap.v_w = dvw.get();
  ap.conv_k = dck.get(); ap.conv_v = dcv.get(); ap.q = dq.get(); ap.rel = drel16.get();
  ap.k_out = dk.get() + size_t(pos0) * ld2::kRowBytes;
  ap.v_out = dv.get() + size_t(pos0) * ld2::kRowBytes;
  ap.k_anchor = dak.get() + size_t(pos0) * tq4::kRowBytes;
  ap.v_anchor = dav.get() + size_t(pos0) * tq4::kRowBytes;
  ap.out_ld2 = true;
  prefill::attn_prep(ap, g_stream);
  prefill::rel_logits(drel16.get(), drp.get(), T, drel.get(), g_stream);

  prefill::AttnParams at;
  at.q = dq.get(); at.k = dk.get(); at.v = dv.get();
  at.k_anchor = dak.get(); at.v_anchor = dav.get();
  at.kv_ld2 = true;
  at.L = L; at.T = T; at.pos0 = pos0; at.window = 0;
  at.rel = drel.get(); at.proj = dproj.get(); at.ld = R_FULL; at.out = dout.get();
  prefill::attention(at, g_stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream));

  const auto got_kb = dk.download(), got_vb = dv.download();
  const auto got_q = bf16_download(dq), got_rel = bf16_download(drel);
  std::vector<double> kd(size_t(L) * C), vd(size_t(L) * C);
  for (int j = 0; j < L; ++j)
    for (int g = 0; g < HKV; ++g) {
      __half aksc{}, avsc{};
      __half2 km{}, vm{};
      std::memcpy(&aksc, &cache.anc.kb[size_t(j) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      std::memcpy(&avsc, &cache.anc.vb[size_t(j) * tq4::kRowBytes + tq4::kScaleOffset + g * 2], 2);
      std::memcpy(&km, &got_kb[size_t(j) * ld2::kRowBytes + ld2::kMetaOffset + g * 4], 4);
      std::memcpy(&vm, &got_vb[size_t(j) * ld2::kRowBytes + ld2::kMetaOffset + g * 4], 4);
      ld2::host_decode_head(&cache.anc.kb[size_t(j) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], aksc,
                            &got_kb[size_t(j) * ld2::kRowBytes + g * ld2::kHeadCodeBytes], km,
                            &kd[(size_t(j) * HKV + g) * D]);
      ld2::host_decode_head(&cache.anc.vb[size_t(j) * tq4::kRowBytes + g * tq4::kHeadCodeBytes], avsc,
                            &got_vb[size_t(j) * ld2::kRowBytes + g * ld2::kHeadCodeBytes], vm,
                            &vd[(size_t(j) * HKV + g) * D]);
    }

  std::vector<double> exact(size_t(T) * HQ * D);
  for (int t = 0; t < T; ++t) {
    const int P = pos0 + t;
    for (int h = 0; h < HQ; ++h) {
      const int g = h / 3;
      double mx = -1e300;
      std::vector<double> s(P + 1);
      for (int j = 0; j <= P; ++j) {
        double dot = 0;
        for (int d = 0; d < D; ++d) dot += double(got_q[(size_t(t) * HQ + h) * D + d]) * kd[(size_t(j) * HKV + g) * D + d];
        const int dist = P - j;
        s[j] = dot / std::sqrt(128.0) + (dist < EXT ? double(got_rel[(size_t(t) * HQ + h) * EXT + dist]) : 0.0);
        mx = std::max(mx, s[j]);
      }
      double den = 0;
      double o[D] = {};
      for (int j = 0; j <= P; ++j) {
        const double e = std::exp(s[j] - mx);
        den += e;
        for (int d = 0; d < D; ++d) o[d] += e * vd[(size_t(j) * HKV + g) * D + d];
      }
      const double lse = mx + std::log(den);
      const double sink = double(proj_f[size_t(t) * R_FULL + OFF_SINK + h]);
      const double fac = 1.0 / (1.0 + std::exp(-(lse - sink)));
      for (int d = 0; d < D; ++d) {
        const size_t i = (size_t(t) * HQ + h) * D + d;
        const double gate = 1.0 / (1.0 + std::exp(-double(proj_f[size_t(t) * R_FULL + OFF_GATE + h * D + d])));
        exact[i] = (o[d] / den) * fac * gate;
      }
    }
  }
  return Check{(std::string(tag) + " prefill out").c_str(), 1.0 / 64, 5e-3, 1.0}(bf16_download(dout), exact);
}

void bench_long_ctx() {
  std::printf("\n=== RTX 4090 Full-Attention Decode Microbenchmark (1 full visit: FP8 vs TQ4 vs LD2) ===\n");
  constexpr int MAX_CTX = 262144;
  // Allocate one full-visit FP8 cache (512 MiB), one TQ4 anchor cache (264 MiB), and one LD2 delta cache (144 MiB)
  DeviceArray<uint8_t> k_fp8(size_t(MAX_CTX) * C), v_fp8(size_t(MAX_CTX) * C);
  DeviceArray<uint8_t> k_tq4(size_t(MAX_CTX) * tq4::kRowBytes), v_tq4(size_t(MAX_CTX) * tq4::kRowBytes);
  DeviceArray<uint8_t> k_ld2(size_t(MAX_CTX) * ld2::kRowBytes), v_ld2(size_t(MAX_CTX) * ld2::kRowBytes);
  INGINE_TEST_CUDA(cudaMemset(k_fp8.get(), 0x38, size_t(MAX_CTX) * C));
  INGINE_TEST_CUDA(cudaMemset(v_fp8.get(), 0x38, size_t(MAX_CTX) * C));
  INGINE_TEST_CUDA(cudaMemset(k_tq4.get(), 0x22, size_t(MAX_CTX) * tq4::kRowBytes));
  INGINE_TEST_CUDA(cudaMemset(v_tq4.get(), 0x22, size_t(MAX_CTX) * tq4::kRowBytes));
  INGINE_TEST_CUDA(cudaMemset(k_ld2.get(), 0x11, size_t(MAX_CTX) * ld2::kRowBytes));
  INGINE_TEST_CUDA(cudaMemset(v_ld2.get(), 0x11, size_t(MAX_CTX) * ld2::kRowBytes));

  DeviceArray<float> dproj(8 * R_FULL), dqs(HQ * D), drs(HQ * DREL), drp(DREL * EXT), dkc(4 * C), dvc(4 * C);
  DeviceArray<float> dck(3 * C), dcv(3 * C);
  DeviceArray<uint8_t> ws(attn::workspace_bytes(8));
  INGINE_TEST_CUDA(cudaMemset(ws.get(), 0, attn::workspace_bytes(8)));
  DeviceArray<__nv_bfloat16> out(8 * HQ * D);

  cudaEvent_t ev0, ev1;
  INGINE_TEST_CUDA(cudaEventCreate(&ev0));
  INGINE_TEST_CUDA(cudaEventCreate(&ev1));

  for (int ctx : {65536, 131072, 262144 - 16}) {
    DeviceArray<int64_t> dpos(std::vector<int64_t>{ctx});
    for (int M : {1, 4}) {
      float us[3] = {};
      for (int mode = 0; mode < 3; ++mode) {
        attn::DecodeArgs a;
        a.proj = dproj.get(); a.M = M; a.q_scale = dqs.get(); a.r_scale = drs.get(); a.rel_proj = drp.get();
        a.k_conv = dkc.get(); a.v_conv = dvc.get(); a.conv_k_state = dck.get(); a.conv_v_state = dcv.get();
        a.k_cache = mode == 0 ? k_fp8.get() : (mode == 1 ? k_tq4.get() : k_ld2.get());
        a.v_cache = mode == 0 ? v_fp8.get() : (mode == 1 ? v_tq4.get() : v_ld2.get());
        a.k_anchor = mode == 2 ? k_tq4.get() : nullptr;
        a.v_anchor = mode == 2 ? v_tq4.get() : nullptr;
        a.cache_fp8 = mode == 0;
        a.cache_tq4 = mode == 1;
        a.cache_ld2 = mode == 2;
        a.cache_rows = MAX_CTX; a.pos = dpos.get(); a.window = 0; a.log_scaling = true;
        a.workspace = ws.get(); a.workspace_size = attn::workspace_bytes(8); a.out = out.get();
        for (int w = 0; w < 5; ++w) attn::attn_decode(a, g_stream);
        INGINE_TEST_CUDA(cudaStreamSynchronize(g_stream));
        constexpr int ITERS = 20;
        INGINE_TEST_CUDA(cudaEventRecord(ev0, g_stream));
        for (int it = 0; it < ITERS; ++it) attn::attn_decode(a, g_stream);
        INGINE_TEST_CUDA(cudaEventRecord(ev1, g_stream));
        INGINE_TEST_CUDA(cudaEventSynchronize(ev1));
        float ms = 0;
        INGINE_TEST_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        us[mode] = ms * 1000.f / ITERS;
      }
      const double bw_fp8 = double(ctx) * 2.0 * C / (us[0] * 1e-6) / 1e9;
      const double bw_tq4 = double(ctx) * 2.0 * tq4::kRowBytes / (us[1] * 1e-6) / 1e9;
      const double bw_ld2 = double(ctx) * 2.0 * (tq4::kRowBytes + ld2::kRowBytes) / (us[2] * 1e-6) / 1e9;
      const double total_8v_ld = (4.0 * us[1] + 4.0 * us[2]) / 1000.0;
      const double total_8v_fp8 = (8.0 * us[0]) / 1000.0;
      std::printf(
          "  ctx=%6d M=%d | FP8: %6.1f us (%4.0f GB/s) | TQ4: %6.1f us (%4.0f GB/s) | LD2: %6.1f us (%4.0f GB/s) | "
          "8v: FP8 %.2fms vs LD-TQ %.2fms\n",
          ctx, M, us[0], bw_fp8, us[1], bw_tq4, us[2], bw_ld2, total_8v_fp8, total_8v_ld);
    }
  }
  INGINE_TEST_CUDA(cudaEventDestroy(ev0));
  INGINE_TEST_CUDA(cudaEventDestroy(ev1));
}

}  // namespace

int main() {
  if (skip_without_gpu()) return kSkip;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
  Rng rng(20261125);
  bool ok = true;
  ok &= test_decode_tq4(rng, 1, 0, "decode_tq4 M=1 p0=0");
  ok &= test_decode_tq4(rng, 1, 513, "decode_tq4 M=1 p0=513");
  ok &= test_decode_tq4(rng, 1, 4637, "decode_tq4 M=1 p0=4637");
  ok &= test_decode_tq4(rng, 2, 1025, "decode_tq4 M=2 p0=1025");
  ok &= test_decode_tq4(rng, 4, 2051, "decode_tq4 M=4 p0=2051");
  ok &= test_decode_tq4(rng, 8, 3077, "decode_tq4 M=8 p0=3077");
  ok &= test_prefill_tq4(rng, 0, 129, "prefill_tq4 pos0=0 T=129");
  ok &= test_prefill_tq4(rng, 300, 193, "prefill_tq4 pos0=300 T=193");
  ok &= test_decode_ld2(rng, 1, 0, "decode_ld2 M=1 p0=0");
  ok &= test_decode_ld2(rng, 1, 513, "decode_ld2 M=1 p0=513");
  ok &= test_decode_ld2(rng, 1, 4637, "decode_ld2 M=1 p0=4637");
  ok &= test_decode_ld2(rng, 2, 1025, "decode_ld2 M=2 p0=1025");
  ok &= test_decode_ld2(rng, 4, 2051, "decode_ld2 M=4 p0=2051");
  ok &= test_decode_ld2(rng, 8, 3077, "decode_ld2 M=8 p0=3077");
  ok &= test_prefill_ld2(rng, 0, 129, "prefill_ld2 pos0=0 T=129");
  ok &= test_prefill_ld2(rng, 300, 193, "prefill_ld2 pos0=300 T=193");
  if (ok) bench_long_ctx();
  INGINE_TEST_CUDA(cudaStreamDestroy(g_stream));
  std::printf("%s\n", ok ? "ALL PASS" : "SOME FAILED");
  return ok ? 0 : 1;
}
