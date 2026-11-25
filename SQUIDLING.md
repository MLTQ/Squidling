# Squidling

RTX 4090 (`sm_89`) port of [ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) with **TurboQuant-4 (`TQ4`)** long-context KV cache compression and dual-GPU sidecar research.

## What's Built & Verified

### 1. RTX 4090 (`sm_89`) Port
Preserves `sm_120a` compatibility while adding full Ada Lovelace (`sm_89`) support:
- **NVFP4 unpack (`native/src/kernels/moe/moe.cu`)**: Bit-exact register-only `PRMT` (`__byte_perm`) E2M1→FP16x2 decoder replacing Blackwell's `cvt.rn.f16x2.e2m1x2`.
- **FP8→BF16 (`dense/gemv.cu`, `draft/draft_device.cuh`)**: Lossless Ada-native `cvt.rn.f16x2.e4m3x2` → `bf16x2`.
- **Clusters & DSMEM (`dense/router.cu`, `dense/gates.cu`, `attn/attn.cu`)**: Replaced Hopper/Blackwell thread-block clusters and DSMEM with race-free monotonic GPU-scope L2 barriers (`atom.release.gpu` / `ld.acquire.gpu`).
- **PDL (`core/pdl.cuh`, `common/pdl.cuh`, `dense/cluster.cuh`, `moe.cu`, `attn.cu`)**: Cleanly compiled out on `sm_89`.
- **Verification**: All 20 runnable unit/FP64-oracle/CUDA-graph/spec/prefill/vision tests pass on RTX 4090.

### 2. TurboQuant-4 (`--kv-tq4`) KV Cache Compression
Implemented in `native/src/kernels/common/tq4.cuh`, `native/src/kernels/attn/attn.cu`, `native/src/kernels/prefill/{rows,attention}.cu`, and wired through `ingine-serve` and `ingine-bench`:
- **Format**: Self-contained 16-byte-aligned 528-byte token rows (`8 heads × 64 B` 4-bit Lloyd-Max codes in signed-FWHT space + `8 × 2 B` FP16 RMS scales) = **8.25 KiB/token** across all 8 full-attention visits (**2.06 GiB at 256K context**, **3.09 GiB at 384K**).
- **Zero-loop-transform attention**: `Q` is rotated once via 7-stage register/warp-shuffle FWHT; attention runs directly in rotated space using a 1-cycle warp-shuffle register LUT (`__shfl_sync`); output is inverse-rotated once before writing partials.
- **Measured RTX 4090 full-attention decode latency (1 full visit, FP8 vs TQ4)**:
  - `64K, M=1`: `147.8 µs` (FP8) → **`93.6 µs` (TQ4)** — **1.58× faster**
  - `128K, M=1`: `305.4 µs` (FP8) → **`194.5 µs` (TQ4)** — **1.57× faster**
  - `256K, M=1`: `621.1 µs` (FP8) → **`355.2 µs` (TQ4)** — **1.75× faster** (saves +2.13 ms/step across 8 visits)
  - `256K, M=4` (spec verify): `632.8 µs` (FP8) → **`626.7 µs` (TQ4)** — **1.01× faster**

### 3. RTX 2070 SUPER Sidecar Evaluation (`tools/bench_sidecar.cu`)
Measured on this machine (`RTX 4090` + `RTX 2070 SUPER`, `PHB` topology, P2P=0):
- **Naive KV streaming over PCIe/RAM**: `1.53 GB/s` (~1,450 ms/step for 256K TQ4 — unusable).
- **Sidecar Split-Attention Coprocessor** (ship only 6 KiB `Q` → run cold-KV attention locally on 2070S at `376 GB/s` → return 12 KiB `(O, max, lse)`):
  - **PCIe round-trip**: **`42.7 µs/visit`** (`0.34 ms` total across all 8 visits; ~4,200× less PCIe overhead than naive streaming).
  - **2070S local VRAM**: `7.5 GiB` free — holds **~768K TQ4** or **~1M TQ3** cold tokens while keeping the 4090 free for weights + DSpark + hot tokens.

## Building & Testing

```bash
cd ~/Code/Squidling/native
cmake --preset dev
cmake --build --preset dev
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ctest --test-dir build -LE model --output-on-failure
```

Run server with 256K context on a 24 GB RTX 4090:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini --ablation ablation/inkling-2-mini-abliterated.safetensors \
  --engine --dense-fp8 --kv-tq4 --spec --max-ctx 262144
```
