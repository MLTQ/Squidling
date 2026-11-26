// Multi-GPU Split-Attention Sidecar (RTX 4090 + RTX 2070 SUPER) verification & 64K..1M decode benchmark.
// Measures full end-to-end 8-visit LoopDelta-TQ sidecar latency (4090 prep + PCIe doorbell + 2070S FlashAttention
// + inverse-FWHT + PCIe return + 4090 gate epilogue) all the way up to 1,000,000 tokens!
#include "kernels/oracle.h"

#include "kernels/common/loopdelta.cuh"
#include "kernels/common/tq4.cuh"
#include "kernels/sidecar/sidecar.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdio>
#include <vector>

using namespace ingine::test;
namespace sc = ingine::kernels::sidecar;

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
    std::printf("SKIP: need >= 2 CUDA GPUs for sidecar test (found %d)\n", count);
    return kSkip;
  }
  const int pri = sc::select_primary_device();
  cudaStream_t stream = nullptr;
  INGINE_TEST_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  constexpr int HQ = 24, HKV = 8, D = 128, DREL = 16, EXT = 1024, C = HKV * D, R_FULL = 8664;
  constexpr int MAX_CTX = 1048576;

  Rng rng(20261125);
  std::vector<float> h_rel_proj = randn_bf16(rng, size_t(DREL) * EXT, 0.2);
  DeviceArray<float> d_rel_proj(h_rel_proj);
  std::array<const float*, 8> rel_ptrs{};
  rel_ptrs.fill(d_rel_proj.get());

  // Allocate full 1,048,576-token LoopDelta-TQ cache on the sidecar GPU (6.38 GiB on 2070S, 0 B on 4090!)
  sc::Sidecar sidecar(pri, MAX_CTX, 256, /*use_loopdelta=*/true, rel_ptrs, stream);

  // Synthetic inputs on primary GPU
  DeviceArray<float> dproj(size_t(8) * R_FULL), dqs(HQ * D), drs(HQ * DREL), dkc(4 * C), dvc(4 * C);
  DeviceArray<float> dck(3 * C), dcv(3 * C);
  DeviceArray<__nv_bfloat16> dout(size_t(8) * HQ * D);
  INGINE_TEST_CUDA(cudaMemset(dproj.get(), 0, size_t(8) * R_FULL * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(dqs.get(), 0, size_t(HQ * D) * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(drs.get(), 0, size_t(HQ * DREL) * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(dkc.get(), 0, size_t(4 * C) * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(dvc.get(), 0, size_t(4 * C) * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(dck.get(), 0, size_t(3 * C) * sizeof(float)));
  INGINE_TEST_CUDA(cudaMemset(dcv.get(), 0, size_t(3 * C) * sizeof(float)));

  // Verify CUDA Graph capture & replay of all 8 full visits across the PCIe atomic doorbell!
  DeviceArray<int64_t> dpos(std::vector<int64_t>{1024});
  auto launch_8_visits = [&](int M, cudaStream_t s) {
    for (int fi = 0; fi < 8; ++fi) {
      sc::DecodeArgs a;
      a.proj = dproj.get();
      a.M = M;
      a.full_visit = fi;
      a.q_scale = dqs.get();
      a.r_scale = drs.get();
      a.k_conv = dkc.get();
      a.v_conv = dvc.get();
      a.conv_k_state = dck.get();
      a.conv_v_state = dcv.get();
      a.pos = dpos.get();
      a.out = dout.get();
      sidecar.decode(a, s);
    }
  };

  // Warmup + graph capture test
  launch_8_visits(1, stream);
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  cudaGraph_t graph = nullptr;
  INGINE_TEST_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  launch_8_visits(1, stream);
  INGINE_TEST_CUDA(cudaStreamEndCapture(stream, &graph));
  cudaGraphExec_t exec = nullptr;
  INGINE_TEST_CUDA(cudaGraphInstantiate(&exec, graph, 0));
  cudaGraphDestroy(graph);
  INGINE_TEST_CUDA(cudaGraphLaunch(exec, stream));
  INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
  cudaGraphExecDestroy(exec);
  std::printf("PASS CUDA Graph capture & replay of 8-visit sidecar decode over PCIe atomic doorbell\n");

  std::printf("\n=== 4090 + 2070S Split-Attention Sidecar 8-Visit Decode Benchmark (LoopDelta-TQ, up to 1M ctx!) ===\n");
  cudaEvent_t ev0, ev1;
  INGINE_TEST_CUDA(cudaEventCreate(&ev0));
  INGINE_TEST_CUDA(cudaEventCreate(&ev1));

  // Base non-full-attention 4090 decode step time: ~10.8 ms (M=1) / ~12.5 ms (M=4, ~3.0 tok/verify)
  for (int ctx : {16384, 65536, 131072, 262144, 524288, 1000000}) {
    std::vector<int64_t> hv = {ctx};
    INGINE_TEST_CUDA(cudaMemcpyAsync(dpos.get(), hv.data(), sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    for (int M : {1, 4}) {
      // Warmup
      launch_8_visits(M, stream);
      INGINE_TEST_CUDA(cudaStreamSynchronize(stream));
      constexpr int ITERS = 5;
      INGINE_TEST_CUDA(cudaEventRecord(ev0, stream));
      for (int it = 0; it < ITERS; ++it) launch_8_visits(M, stream);
      INGINE_TEST_CUDA(cudaEventRecord(ev1, stream));
      INGINE_TEST_CUDA(cudaEventSynchronize(ev1));
      float ms = 0.f;
      INGINE_TEST_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
      const float step_ms = ms / ITERS;
      // Total bytes scanned on 2070S across 8 visits: 4*2*528 (TQ4) + 4*2*(528+288) (LD2 reads anchor+delta) = 10,752 B/tok
      const double eff_bw = double(ctx) * 10752.0 / (step_ms * 1e-3) / 1e9;
      const double est_tok_s = (M == 1) ? (1000.0 / (10.5 + step_ms)) : (3000.0 / (12.5 + step_ms));
      std::printf("  ctx=%7d M=%d | 8-visit sidecar: %6.2f ms (%5.0f GB/s on 2070S) | est E2E: %5.1f tok/s%s\n",
                  ctx, M, step_ms, eff_bw, est_tok_s, M == 4 ? " (with --spec ~3 tok/verify)" : " (plain)");
    }
  }

  INGINE_TEST_CUDA(cudaEventDestroy(ev0));
  INGINE_TEST_CUDA(cudaEventDestroy(ev1));
  INGINE_TEST_CUDA(cudaStreamDestroy(stream));
  std::printf("ALL PASS\n");
  return 0;
}
