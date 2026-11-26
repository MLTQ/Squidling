# Squidling

RTX 4090 (`sm_89`) port of [ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) with **TurboQuant-4 (`--kv-tq4`)**, our novel **LoopDelta-TQ (`--kv-loopdelta`)** 3-bit looped-transformer KV cache compression, and an **RTX 2070 SUPER Split-Attention Sidecar (`--kv-sidecar`)** unlocking up to **1,048,576-token (1M) context** across two consumer GPUs with zero P2P.

## What's Built & Verified

### 1. RTX 4090 (`sm_89`) Port
Preserves `sm_120a` compatibility while adding full Ada Lovelace (`sm_89`) support:
- **NVFP4 unpack (`native/src/kernels/moe/moe.cu`)**: Bit-exact register-only `PRMT` (`__byte_perm`) E2M1→FP16x2 decoder replacing Blackwell's `cvt.rn.f16x2.e2m1x2`.
- **FP8→BF16 (`dense/gemv.cu`, `draft/draft_device.cuh`)**: Lossless Ada-native `cvt.rn.f16x2.e4m3x2` → `bf16x2`.
- **Clusters & DSMEM (`dense/router.cu`, `dense/gates.cu`, `attn/attn.cu`)**: Replaced Hopper/Blackwell thread-block clusters and DSMEM with race-free monotonic GPU-scope L2 barriers (`atom.release.gpu` / `ld.acquire.gpu`).
- **PDL (`core/pdl.cuh`, `common/pdl.cuh`, `dense/cluster.cuh`, `moe.cu`, `attn.cu`)**: Cleanly compiled out on `sm_89`.
- **Verification**: All 20 runnable unit/FP64-oracle/CUDA-graph/spec/prefill/vision tests pass on RTX 4090; full-model `ingine-validate` passes (`330 stages, top1 0.979, KL mean 2.91e-3`).

### 2. TurboQuant-4 (`--kv-tq4`) — 8.25 KiB/token (4-bit FWHT Lloyd-Max)
Implemented in `native/src/kernels/common/tq4.cuh`, `native/src/kernels/attn/attn.cu`, and `native/src/kernels/prefill/{rows,attention}.cu`:
- **Format**: Self-contained 16-byte-aligned 528-byte token rows (`8 heads × 64 B` 4-bit Lloyd-Max codes in signed-FWHT space + `8 × 2 B` FP16 RMS scales) = **8.25 KiB/token** (**2.06 GiB @ 256K**).
- **Zero-loop-transform attention**: `Q` is rotated once via 7-stage register/warp-shuffle FWHT; attention runs directly in rotated space using a 1-cycle warp-shuffle register LUT (`__shfl_sync`); output is inverse-rotated once before writing partials.
- **Real-model validation (`ingine-validate --kv-tq4`)**: **PASS** (`132 stages, top1 0.962, KL mean 5.63e-3, max 5.18e-2`).
- **Real-model speed (`ingine-bench --dense-fp8 --kv-tq4 --spec --max-ctx 32768`)**: **271.1 tok/s** chat, **246.6 tok/s** code, **7,808 tok/s** 16K prefill.

### 3. LoopDelta-TQ (`--kv-loopdelta`) — 6.375 KiB/token (3.0 bits/elem avg, 5.02× smaller than BF16)
Our novel looped-transformer KV cache compression (`native/src/kernels/common/loopdelta.cuh`):
- **Insight**: Inkling-2-Mini loops full-attention layers 11 and 17 three times (6 of its 8 full-attention KV caches). Probing real activations across 2,100 tokens showed `+0.86..+0.94` cross-pass Key cosine similarity (`+6.0..+9.2 dB` prediction gain).
- **Method**: Anchor visits (`L5, L11-p0, L17-p0, L23`) use 4-bit TQ4 (`528 B/row`). Looped passes 1 & 2 (`L11-p1/p2, L17-p1/p2`) predict from their already-quantized pass-0 TQ4 anchor in signed-FWHT space (`y_hat = alpha * y_hat_anchor + delta_scale * ld2_centroid(code_2bit)`) and store closed-loop 2-bit Lloyd-Max residuals (`288 B/row`), cancelling anchor quantization error inside the residual.
- **Footprint**: **6.375 KiB/token** — **1.59 GiB @ 256K**, **3.19 GiB @ 512K**, **6.38 GiB @ 1,048,576 (1M) tokens**.
- **Verification**:
  - `kernels_tq4` FP64 oracle (all 40 checks, `M=1,2,4,8` + prefill): **ALL PASS (`out-of-tol=0`)**.
  - `ingine-validate --kv-loopdelta`: **PASS** (`132 stages, top1 0.962, KL mean 6.70e-3, max 5.56e-2`).
  - `ingine-bench --dense-fp8 --kv-loopdelta --spec --max-ctx 32768`: **273.7 tok/s** chat, **310.4 tok/s** code (`3.65 tok/verify`), **7,854 tok/s** 16K prefill.

### 4. RTX 2070 SUPER Split-Attention Sidecar (`--kv-sidecar`) — Up to 1,048,576 Tokens!
Implemented in `native/src/kernels/sidecar/{sidecar.h,sidecar.cu}` (natively compiled for `sm_75;89`):
- **Zero-copy PCIe atomic doorbell**: Instead of shipping gigabytes of KV cache over PCIe (`1.53 GB/s` without P2P) or breaking CUDA Graphs with `cudaLaunchHostFunc`, each full-attention decode visit runs a single 4090 kernel that writes ~21 KiB of rotated `Q/rel/new K,V` to mapped pinned host memory, rings a `.sys`-scope atomic doorbell to a dedicated sidecar worker thread pinned to the RTX 2070 SUPER, runs TQ4/LoopDelta-TQ FlashAttention locally in 2070S VRAM, and receives back only the 12 KiB inverse-rotated output `O`.
- **100% CUDA Graph & `--spec` (`cudaGraphCondTypeSwitch`) compatible**, leaving **0.00 GiB** of full-attention KV cache on the RTX 4090 (fitting `1,048,576` tokens in `6.38 GiB` on the 2070 SUPER even while desktop apps use ~3.3 GiB on the 4090!).
- **Turing Tensor Core prefill**: `sm_75` WMMA FP16→FP32 FlashAttention runs directly on the 2070 SUPER.
- **Verification & Measured Benchmarks (RTX 4090 + RTX 2070 SUPER, `--kv-loopdelta --kv-sidecar`)**:
  - `ingine-validate --kv-loopdelta --kv-sidecar`: **PASS — 97.7% top-1**, mean KL `5.94e-3`, max KL `6.82e-2`.
  - `ingine-bench --dense-fp8 --kv-loopdelta --kv-sidecar --spec --max-ctx 1048576`: **225.2 tok/s** chat, **193.3 tok/s** code, **2,392 tok/s** 16K prefill, `20.75 GB` on 4090 / `6.38 GiB` KV on 2070S.
  - **Real 70,642-token Needle-in-a-Haystack** (`--max-ctx 1048576 --needle 65536`): **PASS** (exact verbatim passphrase retrieved from 35% depth), **132.2 tok/s decode at 70,642 context**!
  - **Measured 8-visit sidecar decode latency (`kernels_sidecar`, LoopDelta-TQ up to 1M ctx)**:

| Context Length | 8-Visit Sidecar (`M=1`) | Est. E2E Plain (`M=1`) | 8-Visit Sidecar (`M=4`) | Est. E2E `--spec` (~3 tok/verify) |
|---:|---:|---:|---:|---:|
| 16K | 2.22 ms | ~78.6 tok/s | 8.47 ms | ~143.1 tok/s |
| 64K | 5.79 ms | ~61.4 tok/s | 19.59 ms | ~93.5 tok/s *(132.2 tok/s measured @ 70.6K)* |
| 128K | 10.07 ms | ~48.6 tok/s | 28.18 ms | ~73.7 tok/s |
| 256K | 19.42 ms | ~33.4 tok/s | 51.99 ms | ~46.5 tok/s |
| 512K | 38.11 ms | ~20.6 tok/s | 100.08 ms | ~26.6 tok/s |
| **1,000,000 (1M)** | **72.61 ms** | **~12.0 tok/s** | **186.83 ms** | **~15.1 tok/s** |

## Building & Running

```bash
cd ~/Code/Squidling/native
cmake --preset dev
cmake --build --preset dev
```

### Run OpenAI-Compatible Server with 1M Context (RTX 4090 + RTX 2070 SUPER Sidecar)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation ablation/inkling-2-mini-abliterated.safetensors \
  --engine --dense-fp8 --kv-loopdelta --kv-sidecar --spec --max-ctx 1048576
```

### Run Single-GPU on RTX 4090 (LoopDelta-TQ, no sidecar)
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation ablation/inkling-2-mini-abliterated.safetensors \
  --engine --dense-fp8 --kv-loopdelta --spec --max-ctx 32768
```

### Run Tests & Needle-in-a-Haystack
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ctest --test-dir native/build -LE model --output-on-failure
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/tests/kernels/kernels_sidecar
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/bench/ingine-bench \
  --model-dir models/Inkling-2-Mini --dense-fp8 --kv-loopdelta --kv-sidecar --spec --max-ctx 1048576 --needle 65536
```
