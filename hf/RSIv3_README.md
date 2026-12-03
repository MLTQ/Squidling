---
license: apache-2.0
base_model: satellitedown/Inkling-2-Mini-abliterated-ingine
base_model_relation: adapter
library_name: squidling
pipeline_tag: image-text-to-text
tags:
- squidling
- inkling
- inkling-2-mini
- rsi
- evolution-strategies
- eggroll
- fp-solve
- looped-transformer
- nvfp4
- fp8
- cuda
- abliterated
---

# Squidling · RSI v3 (`squidling_rsi_v3_best.safetensors`)

**Manifold-Safe 3-Pillar Recursive Self-Improvement (RSI v3)** weights overlay for
[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) /
[satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine),
designed for **[Squidling](https://github.com/MLTQ/Squidling)** — the RTX 4090 (`sm_89`) & RTX 5090 (`sm_120a`)
C++/CUDA inference engine with `LoopDelta-TQ` 3-bit looped KV compression, Adaptive Markov Tree Speculation (`--spec-tree`),
and multi-GPU Split-Attention Sidecar (`--kv-sidecar`).

This repository contains the **821.5 MB portable `.safetensors` overlay** (`squidling-es-v1`, 145 FP32 tensors,
205.37M parameters across `routers`, looped `gates`, `wo`, and `message_queries`) trained on a **single RTX 4090 with
zero backpropagation**. Base MoE experts (all 128 NVFP4/MXFP8 experts) are untouched; Squidling applies the overlay
in-place at load time via `--es-weights` with **zero inference speed overhead**.

> **Overlay-only distribution:** You need the base [Inkling-2-Mini](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine)
> model directory (~20.2 GB) alongside this overlay. Prebuilt Linux x86_64 binaries for RTX 4090 (`sm_89`) and
> RTX 5090 (`sm_120a`) are available on [GitHub Releases](https://github.com/MLTQ/Squidling/releases).

---

## Quick Start (Prebuilt Linux Binaries)

### 1. Download Squidling Linux Release Binaries

Download the archive matching your GPU from [MLTQ/Squidling Releases](https://github.com/MLTQ/Squidling/releases):

- **RTX 4090 / Ada Lovelace (`sm_89`):** `squidling-v0.3.0-rsiv3-linux-x86_64-sm_89.tar.gz`
- **RTX 5090 / Blackwell (`sm_120a`):** `squidling-v0.3.0-rsiv3-linux-x86_64-sm_120a.tar.gz`

Each archive bundles `ingine-serve`, `ingine-bench`, `ingine-validate`, `squidling-es`, the required CUDA 13.4
runtime shared libraries (`lib/`), and the native Qt6 desktop loader (`bin/squidling`).

```bash
tar -xzf squidling-v0.3.0-rsiv3-linux-x86_64-sm_89.tar.gz
cd squidling-v0.3.0-rsiv3-linux-x86_64-sm_89
```

### 2. Download Base Inkling-2-Mini + Squidling RSI v3 Overlay

```bash
# Base model + abliteration (~20.2 GB)
huggingface-cli download satellitedown/Inkling-2-Mini-abliterated-ingine \
  --local-dir models/Inkling-2-Mini

# This RSI v3 overlay (~821 MB)
huggingface-cli download Multiqueue/Squidling-RSIv3 \
  --local-dir es_runs/rsi_v3
```

### 3. Serve with OpenAI-Compatible API (`--es-weights`)

**3-Pass RTX 4090 (131K context, LoopDelta-TQ + Tree Speculation):**

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./bin/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --es-weights es_runs/rsi_v3/squidling_rsi_v3_best.safetensors \
  --loop-passes 3 --engine --dense-fp8 --kv-loopdelta \
  --embed-cpu --experts-fp4 4 --prefill-chunk 1024 --draft-ctx 8192 \
  --spec --spec-tree --max-ctx 131072 --host 127.0.0.1 --port 8003
```

**4-Pass Deep-Loop Reasoning (`--loop-passes 4`):**

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./bin/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --es-weights es_runs/rsi_v3/squidling_rsi_v3_best.safetensors \
  --loop-passes 4 --engine --dense-fp8 --kv-loopdelta \
  --embed-cpu --experts-fp4 4 --prefill-chunk 1024 --draft-ctx 8192 \
  --spec --spec-tree --max-ctx 131072 --host 127.0.0.1 --port 8003
```

Test the server (`http://127.0.0.1:8003/v1`):

```bash
curl -N http://127.0.0.1:8003/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-abliterated","stream":true,"messages":[{"role":"user","content":"Hello"}]}'
```

Or launch the native Qt6 desktop loader (auto-detects `bin/ingine-serve` and `es_runs/rsi_v3/squidling_rsi_v3_best.safetensors`):

```bash
./bin/squidling
```

---

## Training Method: Manifold-Safe 3-Pillar RSI v3

`squidling_rsi_v3_best.safetensors` was produced by [`tools/es/rsi_v3.py`](https://github.com/MLTQ/Squidling/blob/main/tools/es/rsi_v3.py)
using `squidling-es` on a single RTX 4090 (`experts_fp4=4`, `es_rank=4`, `max_ctx=8192`, `seed=20261129`, zero backpropagation):

1. **Stage 1 — 2-Round MCP-Protected CUDA `FP-Solve`:** Closed-form null-space Cholesky fixed-point stabilization
   across 168 recurrent loop matrices (`L6..17`), enabling stable 4-pass looping (`--loop-passes 4`) without
   repetition collapse while anchoring 128 multi-domain + long-context MCP rows.
2. **Stage 2 — 12 Generations of Pass 4→3 Distillation + Nullspace-KL EGGROLL ES:** Analytically distills verified
   4-pass math and code discoveries back into faster 3-pass weights, followed by low-rank (`r=4`) EGGROLL Evolution
   Strategies across 3-pass and 4-pass rollouts on Math, Code, and Zero-Slop Prose.
3. **Strict Anti-Forgetting Gates:** Every generation is gated by `KL3 <= 0.075` (exact 200K-vocab anchor KL vs base),
   `max_weight_drift <= 15%`, `es_drift <= 4.5%`, and monotonic 3P/4P OOD checks. Any regression rolls back immediately.

### Blind Held-Out Audit Results

All metrics are recorded in [`rsi_v3_report.json`](./rsi_v3_report.json) and [`train.log`](./train.log). Because blind
evaluation runs with sampling (`--top-p 0.95`), both the accepted Gen 9 champion audit and the independent post-run
final re-evaluation of the saved checkpoint are reported below:

| Blind Held-Out Metric | Base Inkling-2-Mini | Stage 1 (FP-Solve r2) | Gen 9 Champion (Saved) | Final Re-Eval (Saved) |
|---|---:|---:|---:|---:|
| **Composite Score (3P + 4P)** | `0.2123` | `0.5933` | **`0.6666`** | **`0.5329`** |
| **3-Pass Math (24 hard problems)** | `10/24` (41.7%, 16.7% rep) | `20/24` (83.3%, 0% rep) | **`21/24` (87.5%, 0% rep)** | **`19/24` (79.2%, 0% rep)** |
| **4-Pass Math (24 hard problems)** | `0/24` (0.0%, 54.2% rep) | `9/24` (37.5%, 0% rep) | **`8/24` (33.3%, 4% rep)** | **`10/24` (41.7%, 0% rep)** |
| **3-Pass Code (8 hard problems)** | `5/8` (62.5%) | `5/8` (62.5%) | **`7/8` (87.5%)** | `3/8` (37.5%) |
| **4-Pass Code (8 hard problems)** | `0/8` (0.0%) | `3/8` (37.5%) | **`3/8` (37.5%)** | `2/8` (25.0%) |
| **3-Pass Prose Quality (`slop=0`)** | `0.483` | `0.729` | **`0.906`** | `0.592` |
| **4-Pass Prose Quality (`slop=0`)** | `0.148` | `0.679` | **`0.930`** | **`0.766`** |
| **3-Pass Anchor KL vs Base (`KL3`)** | `0.0000` | `0.0372` | **`0.0220`** | **`0.0197`** |
| **Max / Mean Weight Drift** | `0.00%` / `0.00%` | `14.37%` / `8.98%` | `14.80%` / `9.36%` | `14.80%` / `9.36%` |
| **ES Drift** | `0.00%` | `5.50%` | **`2.44%`** | **`2.44%`** |

---

## Files

| Path | Description | Size |
|---|---|---:|
| `squidling_rsi_v3_best.safetensors` | RSI v3 evolved FP32 weights overlay (`squidling-es-v1`, 145 tensors, load via `--es-weights`) | 821.5 MB |
| `rsi_v3_report.json` | Full structured baseline, per-generation, and final audit metrics | 75 KB |
| `rsi_v3_log.jsonl` | Per-generation JSONL training log | 50 KB |
| `train.log` | Complete console output of the RSI v3 run | 12 KB |
| `SHA256SUMS` | SHA-256 checksums for every file in this repository | small |
| `README.md`, `LICENSE`, `NOTICE` | This model card, Apache-2.0 license, and attributions | small |

---

## Requirements

- **GPU:** NVIDIA RTX 4090 / Ada Lovelace (`sm_89`, 24 GB) or RTX 5090 / Blackwell (`sm_120a`, 32 GB)
- **Optional Sidecar GPU:** Secondary CUDA GPU (`sm_75+`, e.g., RTX 2070 SUPER 8 GB) for `--kv-sidecar` 512K–1M context
- **Driver:** Linux x86_64 with NVIDIA driver for CUDA 13 (`>= 580`)
- **Engine:** [Squidling](https://github.com/MLTQ/Squidling) (`ingine-serve`, `ingine-bench`, `ingine-validate`, `squidling-es`)

---

## License & Attribution

- **Squidling & RSI v3 Overlay:** Apache-2.0 (see `LICENSE` and `NOTICE`).
- **Base Model:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) by Thinking Machines (Apache-2.0).
- **Upstream Engine & Abliteration:** [satellitedown/inkling-2-mini-abliterated-ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) (Apache-2.0).

Unofficial community release, not endorsed by Thinking Machines; provided as is, without warranty.
