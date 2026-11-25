// Measure PCIe P2P capability, bulk transfer BW, and 6 KiB Split-Attention round-trip latency
// between RTX 4090 (sm_89) and RTX 2070 SUPER (sm_75).
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>

#define CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  std::printf("CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
  int n = 0;
  CHECK(cudaGetDeviceCount(&n));
  std::printf("Found %d CUDA devices:\n", n);
  int dev4090 = -1, dev2070 = -1;
  for (int i = 0; i < n; ++i) {
    cudaDeviceProp p{};
    CHECK(cudaGetDeviceProperties(&p, i));
    size_t f = 0, t = 0;
    CHECK(cudaSetDevice(i));
    CHECK(cudaMemGetInfo(&f, &t));
    std::printf("  [%d] %s (sm_%d%d, %.1f GiB total, %.1f GiB free, bus %02x)\n",
                i, p.name, p.major, p.minor, t / 1073741824.0, f / 1073741824.0, p.pciBusID);
    if (p.major == 8 && p.minor == 9) dev4090 = i;
    if (p.major == 7 && p.minor == 5) dev2070 = i;
  }
  if (dev4090 < 0 || dev2070 < 0) {
    std::printf("Need both 4090 and 2070S.\n");
    return 0;
  }
  int p2p_4_2 = 0, p2p_2_4 = 0;
  CHECK(cudaDeviceCanAccessPeer(&p2p_4_2, dev4090, dev2070));
  CHECK(cudaDeviceCanAccessPeer(&p2p_2_4, dev2070, dev4090));
  std::printf("\nP2P access: 4090->2070S=%d, 2070S->4090=%d\n", p2p_4_2, p2p_2_4);

  // Allocate tiny buffers (16 MiB for BW test, 12 KiB for Q/O Split-Attention ping-pong)
  constexpr size_t kBulk = 16 * 1024 * 1024;
  constexpr size_t kMsg = 12 * 1024;  // 6 KiB Q (bf16) or 12 KiB partial O (fp32) + m,l
  void *d4 = nullptr, *d2 = nullptr, *hpin = nullptr;
  CHECK(cudaHostAlloc(&hpin, kBulk, cudaHostAllocPortable));
  CHECK(cudaSetDevice(dev4090));
  cudaStream_t s4; CHECK(cudaStreamCreate(&s4));
  CHECK(cudaMalloc(&d4, kBulk));
  CHECK(cudaSetDevice(dev2070));
  cudaStream_t s2; CHECK(cudaStreamCreate(&s2));
  CHECK(cudaMalloc(&d2, kBulk));

  // 1. Bulk 2070S -> host -> 4090 bandwidth (naive KV streaming)
  for (int w = 0; w < 3; ++w) {
    CHECK(cudaSetDevice(dev2070)); CHECK(cudaMemcpyAsync(hpin, d2, kBulk, cudaMemcpyDeviceToHost, s2)); CHECK(cudaStreamSynchronize(s2));
    CHECK(cudaSetDevice(dev4090)); CHECK(cudaMemcpyAsync(d4, hpin, kBulk, cudaMemcpyHostToDevice, s4)); CHECK(cudaStreamSynchronize(s4));
  }
  auto t0 = std::chrono::steady_clock::now();
  constexpr int kBulkIters = 20;
  for (int i = 0; i < kBulkIters; ++i) {
    CHECK(cudaSetDevice(dev2070)); CHECK(cudaMemcpyAsync(hpin, d2, kBulk, cudaMemcpyDeviceToHost, s2)); CHECK(cudaStreamSynchronize(s2));
    CHECK(cudaSetDevice(dev4090)); CHECK(cudaMemcpyAsync(d4, hpin, kBulk, cudaMemcpyHostToDevice, s4)); CHECK(cudaStreamSynchronize(s4));
  }
  double bulk_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / kBulkIters;
  double bulk_gbs = (kBulk / 1e9) / bulk_s;
  std::printf("Naive bulk stream (2070S -> RAM -> 4090): %.2f GB/s (shipping 2.06 GiB TQ4 256K KV = %.1f ms/step!)\n",
              bulk_gbs, 2.21459 / bulk_gbs * 1000.0);

  // 2. Sidecar Split-Attention round-trip: 6 KiB Q (4090 -> RAM -> 2070S) + 12 KiB (O,m,l) (2070S -> RAM -> 4090)
  for (int w = 0; w < 20; ++w) {
    CHECK(cudaSetDevice(dev4090)); CHECK(cudaMemcpyAsync(hpin, d4, 6144, cudaMemcpyDeviceToHost, s4)); CHECK(cudaStreamSynchronize(s4));
    CHECK(cudaSetDevice(dev2070)); CHECK(cudaMemcpyAsync(d2, hpin, 6144, cudaMemcpyHostToDevice, s2)); CHECK(cudaStreamSynchronize(s2));
    CHECK(cudaMemcpyAsync(hpin, d2, kMsg, cudaMemcpyDeviceToHost, s2)); CHECK(cudaStreamSynchronize(s2));
    CHECK(cudaSetDevice(dev4090)); CHECK(cudaMemcpyAsync(d4, hpin, kMsg, cudaMemcpyHostToDevice, s4)); CHECK(cudaStreamSynchronize(s4));
  }
  t0 = std::chrono::steady_clock::now();
  constexpr int kPingIters = 500;
  for (int i = 0; i < kPingIters; ++i) {
    CHECK(cudaSetDevice(dev4090)); CHECK(cudaMemcpyAsync(hpin, d4, 6144, cudaMemcpyDeviceToHost, s4)); CHECK(cudaStreamSynchronize(s4));
    CHECK(cudaSetDevice(dev2070)); CHECK(cudaMemcpyAsync(d2, hpin, 6144, cudaMemcpyHostToDevice, s2)); CHECK(cudaStreamSynchronize(s2));
    CHECK(cudaMemcpyAsync(hpin, d2, kMsg, cudaMemcpyDeviceToHost, s2)); CHECK(cudaStreamSynchronize(s2));
    CHECK(cudaSetDevice(dev4090)); CHECK(cudaMemcpyAsync(d4, hpin, kMsg, cudaMemcpyHostToDevice, s4)); CHECK(cudaStreamSynchronize(s4));
  }
  double rt_us = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e6 / kPingIters;
  std::printf("Sidecar Split-Attention round-trip (6 KiB Q + 12 KiB O,m,l via pinned RAM): %.1f us/visit (%.2f ms for 8 visits)\n",
              rt_us, rt_us * 8.0 / 1000.0);

  // 3. Measure 2070S local VRAM copy BW (upper bound for 2070S cold-KV attention scan!)
  CHECK(cudaSetDevice(dev2070));
  void* d2b = nullptr; CHECK(cudaMalloc(&d2b, kBulk));
  cudaEvent_t e0, e1; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
  for (int w = 0; w < 5; ++w) CHECK(cudaMemcpyAsync(d2b, d2, kBulk, cudaMemcpyDeviceToDevice, s2));
  CHECK(cudaEventRecord(e0, s2));
  for (int i = 0; i < 50; ++i) CHECK(cudaMemcpyAsync(d2b, d2, kBulk, cudaMemcpyDeviceToDevice, s2));
  CHECK(cudaEventRecord(e1, s2));
  CHECK(cudaEventSynchronize(e1));
  float ms2 = 0; CHECK(cudaEventElapsedTime(&ms2, e0, e1));
  double bw2070 = (2.0 * kBulk * 50 / 1e9) / (ms2 * 1e-3);
  std::printf("2070S local VRAM bandwidth: %.0f GB/s (scanning 512K cold TQ4 KV = %.2f ms/visit -> %.1f ms for 8 visits)\n",
              bw2070, (4.429 / 8.0) / bw2070 * 1000.0, 4.429 / bw2070 * 1000.0);
  return 0;
}
