// Unit & GPU verification for the native C++/CUDA L5 Modality Bus:
//   1. Native 16 kHz WAV encode/decode round-trip.
//   2. Closed-form Cholesky Ridge solver + .safetensors write/reload + norm-matched shuffled placebo.
//   3. Real CUDA WhisperEncoder forward pass on cached HuggingFace whisper-*.safetensors (if present).
#include "model/modality_bus.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++g_fail;
  }
}

float bf16_to_f32(std::uint16_t b) {
  std::uint32_t w = std::uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return dot / std::max(1e-12, std::sqrt(na * nb));
}

void test_wav_roundtrip() {
  auto pcm = ingine::model::synthesize_test_clip("bursts_3");
  check(pcm.size() == 48000, "test clip length == 3s @ 16kHz");
  auto wav = ingine::model::encode_wav_16k(pcm);
  check(wav.size() == 44 + pcm.size() * 2, "WAV size exact");
  std::string err;
  auto dec = ingine::model::decode_wav_16k(wav, err);
  check(err.empty() && dec.size() == pcm.size(), "WAV decode matches length");
  float max_err = 0.0f;
  for (std::size_t i = 0; i < pcm.size(); ++i) max_err = std::max(max_err, std::abs(pcm[i] - dec[i]));
  check(max_err < 1e-4f, "WAV round-trip error < 1e-4");
  std::cout << "PASS wav_roundtrip (max_err=" << max_err << ")\n";
}

void test_ridge_and_safetensors() {
  constexpr int N_CLIPS = 32;
  constexpr int SLOTS = 4;
  constexpr int D_IN = 64;
  constexpr int D_OUT = 2304;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 1.0f);

  std::vector<float> W_true(std::size_t(D_OUT) * D_IN);
  for (float& v : W_true) v = nd(rng) * 0.1f;
  std::vector<float> b_true(D_OUT);
  for (float& v : b_true) v = nd(rng) * 0.2f;

  std::vector<float> X(std::size_t(N_CLIPS * SLOTS) * D_IN);
  std::vector<float> Y(std::size_t(N_CLIPS * SLOTS) * D_OUT);
  for (int r = 0; r < N_CLIPS * SLOTS; ++r) {
    for (int i = 0; i < D_IN; ++i) X[std::size_t(r) * D_IN + i] = nd(rng);
    for (int o = 0; o < D_OUT; ++o) {
      float acc = b_true[o];
      for (int i = 0; i < D_IN; ++i) acc += W_true[std::size_t(o) * D_IN + i] * X[std::size_t(r) * D_IN + i];
      Y[std::size_t(r) * D_OUT + o] = acc + nd(rng) * 0.02f;
    }
  }

  const std::filesystem::path tmp = "/tmp/squidling_test_ridge.safetensors";
  auto fit = ingine::model::fit_and_save_ridge_adapter(X, Y, N_CLIPS, SLOTS, D_IN, 5, ingine::model::PatchPoint::PostLayer,
                                                       0.0f, "unit_test", "", tmp);
  check(fit.val_cos > 0.99f, "Ridge val_cos > 0.99 on synthetic linear ground truth");
  check(fit.val_r2 > 0.98f, "Ridge val_r2 > 0.98 on synthetic linear ground truth");

  auto reloaded = ingine::model::load_ridge_adapter(tmp);
  check(reloaded.info.layer == 5 && reloaded.info.point == ingine::model::PatchPoint::PostLayer, "reloaded layer/point");
  check(reloaded.info.slots == SLOTS && reloaded.info.d_in == D_IN && reloaded.info.d_out == D_OUT, "reloaded dims");

  float rms_real = 0.0f, rms_placebo = 0.0f;
  auto p_real = reloaded.project_bf16(std::span<const float>(X.data(), SLOTS * D_IN), SLOTS, false, &rms_real);
  auto p_plac = reloaded.project_bf16(std::span<const float>(X.data(), SLOTS * D_IN), SLOTS, true, &rms_placebo);
  check(std::abs(rms_real - rms_placebo) < 1e-3f, "placebo preserves exact RMS norm");

  std::vector<float> f_real(D_OUT), f_plac(D_OUT);
  for (int i = 0; i < D_OUT; ++i) {
    f_real[i] = bf16_to_f32(p_real[i]);
    f_plac[i] = bf16_to_f32(p_plac[i]);
  }
  const double c_rp = cosine(f_real, f_plac);
  check(std::abs(c_rp) < 0.15, "channel-shuffled placebo is orthogonal to real latent");

  std::error_code ec;
  std::filesystem::remove(tmp, ec);
  std::filesystem::remove("/tmp/squidling_test_ridge.json", ec);
  std::cout << "PASS ridge_and_safetensors (val_cos=" << fit.val_cos << " val_r2=" << fit.val_r2
            << " alpha=" << fit.alpha << " solve_ms=" << fit.solve_ms << " cos_placebo=" << c_rp << ")\n";
}

void test_whisper_gpu() {
  const std::string path = ingine::model::discover_default_whisper_path();
  if (path.empty()) {
    std::cout << "SKIP whisper_gpu (no cached Whisper model.safetensors)\n";
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  ingine::model::WhisperEncoder enc(path, 0);
  const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  const auto c_bursts = ingine::model::synthesize_test_clip("bursts_3");
  const auto c_siren = ingine::model::synthesize_test_clip("alarm_siren");
  const auto c_rain = ingine::model::synthesize_test_clip("rain_noise");
  const auto c_lh = ingine::model::synthesize_test_clip("order_low_high");
  const auto c_hl = ingine::model::synthesize_test_clip("order_high_low");

  const auto te0 = std::chrono::steady_clock::now();
  auto e_bursts = enc.encode_slots(c_bursts, 4);
  const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te0).count();
  auto e_siren = enc.encode_slots(c_siren, 4);
  auto e_rain = enc.encode_slots(c_rain, 4);
  auto e_lh = enc.encode_slots(c_lh, 4);
  auto e_hl = enc.encode_slots(c_hl, 4);

  check(int(e_bursts.size()) == 4 * enc.d_model(), "Whisper output shape == [4, d_model]");
  bool all_finite = true;
  double norm_sq = 0.0;
  for (float v : e_bursts) {
    if (!std::isfinite(v)) all_finite = false;
    norm_sq += double(v) * double(v);
  }
  check(all_finite && norm_sq > 1.0, "Whisper output finite and non-zero");

  const double cos_br = cosine(e_bursts, e_rain);
  const double cos_bs = cosine(e_bursts, e_siren);
  const double cos_ord = cosine(e_lh, e_hl);
  check(cos_br < 0.98 && cos_bs < 0.98, "Whisper clearly separates bursts vs rain vs siren");
  check(cos_ord < 0.995, "Whisper temporal K=4 slots distinguish low->high vs high->low");

  std::cout << "PASS whisper_gpu (gpu=" << enc.device() << " d=" << enc.d_model() << " L=" << enc.n_layers()
            << " load_ms=" << load_ms << " enc_ms=" << enc_ms
            << " cos(bursts,rain)=" << cos_br << " cos(bursts,siren)=" << cos_bs
            << " cos(low->high,high->low)=" << cos_ord << ")\n";
}

}  // namespace

int main() {
  test_wav_roundtrip();
  test_ridge_and_safetensors();
  test_whisper_gpu();
  if (g_fail > 0) {
    std::cerr << g_fail << " check(s) failed.\n";
    return 1;
  }
  std::cout << "ALL MODALITY BUS CHECKS PASSED\n";
  return 0;
}
