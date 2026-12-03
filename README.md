# Squidling

**Ultra-fast RTX 4090 (`sm_89`) CUDA inference engine for Inkling-2-Mini — with TurboQuant-4 (`--kv-tq4`), our novel `LoopDelta-TQ` (`--kv-loopdelta`) 3-bit looped KV cache compression, and a multi-GPU Split-Attention Sidecar (`--kv-sidecar`) unlocking 1,048,576-token (1M) context across an RTX 4090 + RTX 2070 SUPER with zero P2P.**

Forked from and built on top of [satellitedown/inkling-2-mini-abliterated-ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) (which originally required a 32 GB RTX 5090 / `sm_120a`). `sm_120a` support is preserved alongside full Ada Lovelace (`sm_89`) and Turing (`sm_75` sidecar) support.

---

## Highlights

| Mode | Full-KV Footprint | Context on 24 GB 4090 (+ 8 GB 2070S) | `ingine-validate` vs BF16 Goldens | Measured Decode Speed (`--spec`) |
|---|---:|---:|---|---|
| **Upstream FP8 (`--kv-fp8`)** | 16.00 KiB/tok | ~16K–32K (single 4090) | 97.9% top-1, KL `2.91e-3` | — |
| **TurboQuant-4 (`--kv-tq4`)** | **8.25 KiB/tok** (3.88× vs BF16) | up to **256K–384K** (single 4090) | **PASS** — 96.2% top-1, KL `5.63e-3` | **271.1 tok/s** chat, **7,808 tok/s** 16K prefill |
| **LoopDelta-TQ (`--kv-loopdelta`)** | **6.375 KiB/tok** (5.02× vs BF16) | up to **384K–512K** (single 4090) | **PASS** — 96.2% top-1, KL `6.70e-3` | **273.7 tok/s** chat, **310.4 tok/s** code, **7,854 tok/s** 16K prefill |
| **LoopDelta-TQ + Sidecar (`--kv-loopdelta --kv-sidecar`)** | **0.00 GiB on 4090** / **6.38 GiB on 2070S** (1M) | **1,048,576 tokens (1M)** *(even with ~3.3 GiB desktop VRAM used on 4090)* | **PASS** — **97.7% top-1**, KL `5.94e-3` | **225.2 tok/s** chat, **132.2 tok/s @ 70.6K ctx** |
| **Slim + Fast Pack (`--embed-cpu --experts-fp4 4 --prefill-chunk 1024 --draft-ctx 8192`)** | **`16.89 GB` total on 4090** (**-3.86 GB!**) + `3.19 GiB` on 2070S (512K) | **512K–1M tokens** + **`8.6+ GiB` combined free VRAM** for co-resident TTS/STT! | **PASS** — **97.7% top-1**, KL `7.31e-3` | **231.5 tok/s** chat, **224.5 tok/s** code, **142.1 tok/s @ 70.6K ctx**, **2,540 tok/s** 70.6K prefill (Needle PASS!) |

---

## Architecture & Innovations

### 1. RTX 4090 (`sm_89`) Port
Preserves `sm_120a` (Blackwell) builds while adding full Ada Lovelace (`sm_89`) support:
- **NVFP4 expert unpack** ([moe.cu](native/src/kernels/moe/moe.cu)): Bit-exact register-only `PRMT` (`__byte_perm`) E2M1 → FP16x2 decoder replacing Blackwell's `cvt.rn.f16x2.e2m1x2`.
- **FP8 → BF16** ([gemv.cu](native/src/kernels/dense/gemv.cu), [draft_device.cuh](native/src/kernels/draft/draft_device.cuh)): Lossless Ada-native `cvt.rn.f16x2.e4m3x2` → `bf16x2`.
- **Thread-block clusters & DSMEM** ([router.cu](native/src/kernels/dense/router.cu), [gates.cu](native/src/kernels/dense/gates.cu), [attn.cu](native/src/kernels/attn/attn.cu)): Replaced Hopper/Blackwell cluster DSMEM with monotonic GPU-scope L2 barriers (`atom.release.gpu` / `ld.acquire.gpu`).
- **PDL** ([pdl.cuh](native/src/core/pdl.cuh)): Compiled out cleanly when `__CUDA_ARCH__ < 900`.
- **Verification:** All 20 runnable unit/FP64-oracle/CUDA-graph/spec/prefill/vision tests pass on RTX 4090.

### 2. TurboQuant-4 (`--kv-tq4`) — Zero-Loop-Transform FWHT + Lloyd-Max
Implemented in [tq4.cuh](native/src/kernels/common/tq4.cuh), [attn.cu](native/src/kernels/attn/attn.cu), and [prefill/{rows,attention}.cu](native/src/kernels/prefill/attention.cu):
- Self-contained 16-byte-aligned **528 B/token** rows (`8 heads × 64 B` 4-bit Lloyd-Max codes in signed-FWHT space + `8 × 2 B` FP16 RMS scales) = **8.25 KiB/token** across all 8 full-attention visits.
- Because the 128-dim signed Walsh–Hadamard transform $R = H D$ is orthogonal ($R^T R = I$), `Q` is rotated **once** before the key loop, attention runs entirely in rotated space via a **1-cycle warp-shuffle register LUT** (`__shfl_sync(..., 16)`), and `O` is inverse-rotated **once** after accumulation — zero transforms in the long-context inner loop.
- **1.57×–1.75× faster than FP8** on `M=1` long-context full attention (`256K M=1`: `621.1 µs` FP8 → **`355.2 µs`** TQ4 on RTX 4090).

### 3. LoopDelta-TQ (`--kv-loopdelta`) — Novel 3-Bit Looped-Transformer KV Compression
Implemented in [loopdelta.cuh](native/src/kernels/common/loopdelta.cuh):
- **Key observation:** Inkling-2-Mini loops full-attention layers 11 and 17 three times (6 of its 8 full-attention KV caches). Probing real activations across 2,100 tokens (`ingine-validate --probe-loop-delta`) revealed **+0.86 to +0.94** cross-pass Key cosine similarity (**+6.0 to +9.2 dB** prediction gain!).
- **Closed-loop rotated delta coding:**
  - Anchor visits (`L5, L11-p0, L17-p0, L23`) store 4-bit TQ4 (`528 B/row`).
  - Delta visits (`L11-p1/p2, L17-p1/p2`) predict directly from their **already-quantized** pass-0 TQ4 anchor in signed-FWHT space:
    $$\hat{y}_p = \alpha \cdot \hat{y}_{\text{anchor}} + s_\Delta \cdot c_{\text{2-bit}}$$
    storing packed 2-bit Lloyd-Max codes + `__half2(alpha, delta_scale)` in **288 B/row**, cancelling anchor quantization error inside the residual.
- **Footprint:** **6.375 KiB/token** (3.0 bits/elem average) — **1.59 GiB @ 256K**, **3.19 GiB @ 512K**, **6.38 GiB @ 1,048,576 (1M) tokens**.
- **Accuracy:** All 40 FP64 oracle tests pass (`out-of-tol=0`); real-model `ingine-validate --kv-loopdelta` passes with **96.2% top-1** and `6.70e-3` mean KL.

### 4. Multi-GPU Split-Attention Sidecar (`--kv-sidecar`) — 1M Context Over Consumer PCIe
Implemented in [sidecar.h](native/src/kernels/sidecar/sidecar.h) and [sidecar.cu](native/src/kernels/sidecar/sidecar.cu) (compiled for `sm_75;89`):
- **Why naive offload fails:** On consumer dual-GPU boards without PCIe P2P (`PHB`, P2P=0), bulk streaming KV caches between an RTX 2070 SUPER and RTX 4090 hits only **1.53 GB/s** (`~1,450 ms/step` at 256K — unusable; see [tools/bench_sidecar.cu](tools/bench_sidecar.cu)).
- **16-Token Head-Major Tiled KV Layout:** Packs 16 consecutive tokens per KV head into contiguous tiles (`1024 B codes + 32 B FP16 scales` = 1 exact GDDR6 sector for TQ4; `512 B codes + 64 B __half2 metas` = 2 exact sectors for LD2), eliminating 1.57× GDDR6 sector amplification with zero extra VRAM.
- **Split-Attention Coprocessor over a Zero-Copy PCIe Atomic Doorbell:**
  - All 8 full-attention KV caches live **100% on the secondary GPU** (0 bytes on the 4090).
  - Each full-attention decode visit launches **one single 4090 kernel** that writes ~21 KiB of rotated `Q/rel/new K,V` to mapped pinned host memory, rings a `.sys`-scope PCIe atomic doorbell (`st.release.sys` / `ld.acquire.sys`) to a dedicated worker thread pinned to the secondary GPU, executes tiled FlashAttention locally in secondary VRAM (`U=2` prefetch for `M=1`, **Turing/Ada PTX `mma.sync.aligned.m16n8k8` Tensor Cores** for `M=2..8`), and reads back only the 12 KiB inverse-rotated output `O`.
  - **Zero `cudaLaunchHostFunc`:** 100% compatible with CUDA Graphs and **`--spec` `cudaGraphCondTypeSwitch`** speculative decoding!
  - **Register-Resident FlashAttention-2 Prefill:** Keeps `Q`, `S`, `P`, and `O` 100% in registers using PTX `mma.sync.aligned.m16n8k8` (only `12.8 KiB` shared memory vs `58.8 KiB`, **2.69× faster** at 70.6K context!).

### 5. Co-Resident VRAM Slim Pack (Run Alongside TTS / STT Models)
Free **`3.86 GB`** on the RTX 4090 (`20.75 GB → 16.89 GB`) with **zero loss in top-1 agreement (`97.7%`)**:
- `--embed-cpu`: Pins `embed.weight` (`0.93 GB` BF16) in hugepage mapped host RAM via zero-copy PCIe row lookups (**bit-exact**, `< 2 µs/step`).
- `--experts-fp4 4`: Requantizes the 4 MXFP8 MoE layers (L20–23, `4.20 GB`) to Inkling's native NVFP4 (`2.29 GB`) on GPU at load time (**-1.91 GB** + faster decode!).
- `--prefill-chunk 1024`: Shrinks persistent prefill scratch from `1.12 GB → 0.37 GB` (**-0.75 GB**, lossless).
- `--draft-ctx 8192`: Caps the DSpark drafter global ring (**-0.24 GB**, lossless).
- Combined with `--kv-sidecar --max-ctx 524288` (3.19 GiB KV on 2070S), leaves **~4.3 GiB free on the RTX 4090 AND ~4.3 GiB free on the RTX 2070 SUPER** (or **~5.9 GiB free on 2070S** at 256K) to run co-resident TTS/STT models (e.g. Scuttle, ReverbTTS) simultaneously!

### 6. `squidling-es` — Inference-Only Evolution Strategies (+ EGGROLL) & Continual Tool Internalization
Implemented in [es_engine.h](native/src/model/es_engine.h), [es_engine.cu](native/src/model/es_engine.cu), [apps/es/main.cpp](native/apps/es/main.cpp), and [tools/es/train_es.py](tools/es/train_es.py):
- **Zero-Backprop In-Place GPU Evolution:** Maintains FP32 master weights on selectable BF16/FP32 control subsets (`routers`, looped `gates`, `wo_top`, `wo`, `wproj`) plus sparse skill-surface `unembed` rows, syncing live GPU buffers in-place with Philox-4x32-10 Gaussian (arXiv:2509.24372) or low-rank **EGGROLL** perturbations so **100% of captured CUDA graphs and `--spec` decode at full speed (~205–230+ tok/s)** with zero re-capture.
- **Anti-Forgetting Stack:**
  - All 128 quantized MoE experts remain frozen.
  - **In-Loop Nullspace KL Projection (`--kl-beta`)** scores exact full-200K-vocabulary `KL(P_base || P_cur)` on general-purpose anchors inside every perturbation, plus instant host-RAM rollback if `--max-kl` is ever crossed.
  - **Portable `.safetensors` Overlays (`--es-weights`):** Base weights are never modified. Load evolved overlays directly in `ingine-serve`, `ingine-bench`, or `ingine-validate` with zero inference overhead.
- **Live Proof-of-Learning (`vz` / Vizier zero-prompt tool internalization on RTX 4090):**
  - Stage 1A (29 surgical `vz` tool-surface readout rows, `3.6s`): NLL `8.55 → 0.197`, **`anchor_KL = 0.0010`**, negative discipline **`100.0%`**.
  - Stage 2 (Pure RLVR ES on `routers,gates` at `227 tok/s`): held-out zero-prompt reward **`0.286 → 0.720`** (positive `vz` instinct `0.000 → 0.608`, negative discipline **`100.0%`** on unseen `chmod`/`git diff`/`math`/`ssh-keygen`), verified on unseen `ingine-validate` goldens at **`93.9%` top-1 agreement** and **`0.0650` mean KL** (`abl_kv16_chat` prefill KL `2.92e-9`).

```bash
# Teach Squidling any CLI tool (zero-prompt skill internalization + RLVR + KL guard)
python3 tools/es/train_es.py --task tool --skill tools/es/skills/vizier.json \
  --es-targets routers,gates --es-mode eggroll --es-rank 1

# Or run the arXiv:2509.24372 Countdown RLVR benchmark
python3 tools/es/train_es.py --task countdown --es-targets routers,gates --es-mode eggroll --es-rank 1

# Serve Squidling with your evolved overlay (0% speed penalty!)
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --es-weights es_runs/vizier_surgical/vizier_evolved.safetensors \
  --engine --dense-fp8 --kv-loopdelta --kv-sidecar --embed-cpu --experts-fp4 4 \
  --prefill-chunk 1024 --draft-ctx 8192 --spec --max-ctx 524288
```

### 7. Hybrid Recursive Self-Improvement (RSI), Dynamic `--loop-passes 3|4|5` & Native CUDA `FP-Solve`
Implemented in [fp_solve.h](native/src/model/fp_solve.h), [fp_solve.cu](native/src/model/fp_solve.cu), [tools/es/overnight_rsi.py](tools/es/overnight_rsi.py), [tools/es/verifiers/hard_suite.py](tools/es/verifiers/hard_suite.py), and [tools/es/verifiers/prose_rlvr.py](tools/es/verifiers/prose_rlvr.py):
- **Dynamic Runtime Loop Depth (`--loop-passes 3|4|5`):** Generalizes Squidling's mid-stack recurrent loop (`L6..17`) in `ingine-serve`, `ingine-bench`, and `squidling-es` (with live `<0.4s` pass-count switching and automatic LoopDelta-TQ 2-bit delta compression on Pass 3 & 4 — only `+120 MB` VRAM for 4-pass!).
- **Native CUDA Null-Space Cholesky Editing (`fp_solve.cu`, `<285 MB` peak scratch, ZERO backprop):**
  - `fp_solve_loop`: Closed-form fixed-point stabilization solving $(G_{\text{edit}} + \lambda G_{\text{keep}} + \alpha I)\,\Delta W^T = B$ via `cuBLAS` + `cuSOLVER` (`cusolverDnSpotrf`/`Spotrs`) across 168 loop matrices so 4-pass looping works out-of-the-box without repetition collapse.
  - `fp_distill_context`: Teleports a `SKILL.md` manual out of system-prompt context directly into layer weights orthogonally to multi-domain code/math/prose null-space anchors, paired with full-completion-anchored surgical sparse readout (`15` Python-safe CLI tokens, `anc_kl = 0.00093`).
  - `fp_distill_pass4_to_3`: Analytically distills verified 4-pass breakthroughs back into faster 3-pass weights on `L6..18`, followed by joint 4-pillar Nullspace-KL **EGGROLL ES**.
- **Measured Overnight 4-Pillar Blind Held-Out Results (1× RTX 4090, ZERO backprop, strict anti-forgetting gate):**

| Blind Held-Out Pillar | Base Inkling-2-Mini | Hybrid RSI Overlay (`--es-weights`) | Delta |
|---|---:|---:|---:|
| **Composite (4-Pillar, 3p + 4p)** | `0.4855` | **`0.7460`** | **`+0.2605`** |
| **Hard AIME/Olympiad Math (3-pass)** | `16/24 (66.7%)` | **`21/24 (87.5%)`** | **`+20.8 pp`** |
| **Hard AIME/Olympiad Math (4-pass)** | `0/24 (0.0%, 38% rep)` | **`8/24 (33.3%, 0% rep)`** *(12/24 in FP-Solve)* | **`+33.3 pp`** |
| **Hard Python & 3D Lenia/NCA Code (3-pass)** | `7/8 (87.5%)` | **`7/8 (87.5%)`** | **0 forgetting** |
| **Hard Python & 3D Lenia/NCA Code (4-pass)** | `0/8 (0.0%)` | **`6/8 (75.0%)`** | **`+75.0 pp`** |
| **Crisp Zero-Slop Prose (3-pass)** | `0.930 (slop=1, cv=0.50)` | **`0.936 (slop=0, cv=0.53)`** | **`slop → 0`** |
| **Zero-Prompt `vz` CLI Mastery (3-pass)** | `0.286 (pos=0.000, neg=1.000)` | **`0.712 (pos=0.597, neg=1.000)`** | **`+0.426` (`100%` neg)** |
| **Base-Model Anchor KL / `ingine-validate`** | `0.0000` | **`KL = 0.0586`** (`abl_kv16_chat` `30/32 = 93.8%` top-1, prefill KL `3.49e-9`) | guarded |
| **`ingine-bench --spec` Decode Speed** | `196 tok/s` (3p) | **`196.3 tok/s` chat / `268.8 tok/s` code (3p)** • **`159.1 / 182.9 tok/s` (4p, `17.29 GB`)** | **0% overhead** |

```bash
# Run the full 4-pillar Hybrid RSI campaign on a single RTX 4090
python3 tools/es/overnight_rsi.py --out-dir es_runs/overnight_rsi_v2 \
  --eval-math-n 24 --train-math-n 48 --rsi-gens 5 --es-gens-per-rsi 3 --es-pairs 6 --max-kl 0.13

# Serve the evolved overlay in 3-pass (196-269 tok/s) or 4-pass (159-183 tok/s, --loop-passes 4)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --es-weights es_runs/overnight_rsi_v2/squidling_overnight_best.safetensors \
  --loop-passes 3 --engine --dense-fp8 --kv-loopdelta --embed-cpu --experts-fp4 4 \
  --prefill-chunk 1024 --draft-ctx 8192 --spec --max-ctx 131072
```

### 8. Squidling Control Deck UI (`./squidling-deck`)
A self-hosted, FOSS web control deck ([deck/backend/](deck/backend/app.py) FastAPI + WebSocket + [deck/frontend/](deck/frontend/src/App.tsx) React/Vite) for running, inspecting, and evolving Squidling locally or over Tailscale/SSH:
- **Chat & Thinking Lab:** Streams `/v1/chat/completions` with collapsible reasoning traces, effort pills (`none..high`), vision image attachments, TTFT / `tok/s` / DSpark acceptance readouts, and a docked live 3D Surprisal Sphere.
- **Engine Deck:** One-click hardware presets (`Evolved 3-Pass 4090`, `Deep-Loop 4-Pass`, `Slim + 512K Sidecar`, `1M Sidecar`, `Base Clean`), live VRAM budget estimator vs `nvidia-smi` free VRAM, interactive switches for `--loop-passes 3|4|5`, `--es-weights`, KV compression, `--kv-sidecar`, `--tap-socket`, copyable CLI preview, and live `ingine-serve` console.
- **Neural Scope (3D Surprisal & Latent Sphere + 4-Depth Oscilloscope):** Inspired by Ponderer's 3D wireframe Surprisal Monitor (`token_monitor.rs`) and supercharged with live `ingine-serve --tap-socket` 4-depth `bf16 [4, 2304]` residual activation taps — interactive orbit/zoom/hover-inspect 3D latent trajectories, 4-depth RMS waveform oscilloscope, cross-depth loop convergence meters, 32-band activation spectrum, DSpark 7-slot acceptance bar, and dual-GPU thermal/power/VRAM gauges.
- **RSI & Overlays Studio:** Auto-discovers all `es_runs/**/*.safetensors` overlays with before→after 4-pillar audit cards, SVG learning-curve charts, one-click **"Load in Engine"**, and a launcher for 4-pillar Hybrid RSI & `SKILL.md` tool-internalization runs.

```bash
# Single-command FOSS launcher (auto-creates .venv-deck, builds frontend, opens on :7474)
./squidling-deck                     # http://127.0.0.1:7474
./squidling-deck --host 0.0.0.0      # accessible over Tailscale / LAN
```

#### Measured Multi-GPU Benchmarks (RTX 4090 + RTX 2070 SUPER, LoopDelta-TQ, 16-Token Tiled + `m16n8k8` Tensor Cores)

- **Needle-in-a-Haystack (70,642 tokens, passphrase buried at 35% depth, full Slim+Fast stack):**
  - **Retrieval:** **PASS** (verbatim recovery of `SQUIDLING-ALPHA-7392-NEON`)
  - **Prefill (70,642 tokens):** **2,540 tok/s** (`27.81 s`, up from `945 tok/s / 74.74 s`!)
  - **Decode at 70,642 context (`--spec`):** **142.1 tok/s**
  - **RTX 4090 footprint:** **`16.89 GB`**
- **8-visit sidecar decode scaling (`kernels_sidecar`, full 4090 doorbell → 2070S Tensor Core FlashAttention → 4090 epilogue):**

| Context Length | 8-Visit Sidecar (`M=1`) | Est. E2E Plain (`M=1`) | 8-Visit Sidecar (`M=4`, `m16n8k8` TC) | Est. E2E `--spec` (~3 tok/verify) |
|---:|---:|---:|---:|---:|
| 16K | 2.04 ms | ~79.8 tok/s | **3.05 ms** | **~192.9 tok/s** |
| 64K | 4.87 ms | ~65.1 tok/s | **6.38 ms** | **~158.9 tok/s** *(142.1 tok/s measured @ 70.6K)* |
| 128K | 7.80 ms | ~54.6 tok/s | **10.26 ms** | **~131.8 tok/s** |
| 256K | 13.94 ms | ~40.9 tok/s | **15.37 ms** | **~107.6 tok/s** |
| 524K (512K) | 24.57 ms | ~28.5 tok/s | **28.72 ms** | **~72.8 tok/s** |
| **1,000,000 (1M)** | **46.70 ms** (`230 GB/s`) | **~17.5 tok/s** | **52.83 ms** (`204 GB/s`, **3.54× faster!**) | **~45.9 tok/s** |

---

## Mechanistic Affect & Concept Neuron Lab (Zero-Restart CUDA Steering)

Squidling includes an end-to-end GPU-accelerated **Affect & Concept Neuron Discovery + Live Steering** engine baked directly into `ingine-serve`, `squidling-es`, and the **Affect Lab** tab of Squidling Control Deck:

- **Response-Pooled Paired Contrastive Capture (`capture_visits`):** Pools post-MLP residual writes across *all* response tokens across all 48/60 recurrent loop visits (never a single trailing function word) on 12–16 topic-invariant matched pairs (`~1.2–1.8s` per concept on RTX 4090).
- **Per-Neuron Paired Cohen's d & LOPO Cross-Validation:** Scores every individual `(visit, channel)` neuron (`48 × 2,304 = 110,592` neurons) with paired Cohen's d and runs Leave-One-Pair-Out cross-validation per visit to surgically isolate the causal loop visits while protecting early embedding and final formatting layers.
- **Neutral Capability Subspace Orthogonalization + Auto-Calibration:** Projects out top SVD components of Math/Code/JSON activations and automatically calibrates strength below the coherence/JSON cliff — keeping `17*23=391` and exact JSON formatting at **100% pass rate** across `-1.0`, `0.0`, `+1.0`, sparse top-512 neurons (`0.46%` of stream), and a **norm-matched channel-shuffled placebo control**.
- **CUDA-Graph-Safe Zero-Restart Live Hot-Swap (`<10 ms`):** Persistent GPU steering buffers (`State::steer_bias`, `steer_gain`, `steer_flag`) hot-swap live via `GET/POST /v1/steering` with zero server restart, zero CUDA-graph re-capture, and full compatibility with 3/4/5-pass looping, `--kv-sidecar`, `--spec`, and `--es-weights`.

| Concept | Capture | Peak LOPO Acc | Top Neuron (`|Cohen's d|`) | Polarity Δ (`+1` vs `-1`) | Top-512 Neurons Only (`0.46%`) | Norm-Matched Placebo | Math + JSON Integrity |
| --- | ---: | ---: | --- | ---: | ---: | ---: | :---: |
| **Melodramatic** | `1.55 s` | **100.0%** | `v25 (L13·p1) ch 24` (`-5.84`) | **94%** | **72%** | 66% | **100%** (5/5) |
| **Contentment** | `1.52 s` | **100.0%** | `v34 (L10·p2) ch 1790` (`+4.34`) | **92%** | **70%** | 67% | **100%** (5/5) |
| **Concise / Surgical** | `1.30 s` | **100.0%** | `v40 (L16·p2) ch 2294` (`+4.04`) | **91%** | **76%** | 58% | **100%** (5/5) |
| **Warmth / Empathy** | `1.25 s` | **100.0%** | `v41 (L17·p2) ch 2095` (`+3.87`) | **87%** | **62%** | 62% | **100%** (5/5) |
| **Curiosity** | `1.85 s` | **100.0%** | `v24 (L12·p1) ch 407` (`+3.27`) | **87%** | **66%** | 59% | **100%** (5/5) |

```bash
# Discover & verify all 5 starter affects (or any custom concept!) on GPU in ~45s:
python tools/es/affect_lab.py --concepts curiosity,melodramatic,contentment,concise,warmth
python tools/es/affect_lab.py --custom-label "Socratic" --custom-description "Guides via concise probing questions"

# Hot-swap steering live on a running ingine-serve (zero restart, <10 ms):
curl -X POST http://127.0.0.1:8003/v1/steering \
  -H 'Content-Type: application/json' \
  -d '{"layers":[{"path":"steering/contentment.safetensors","strength":1.0,"mode":"both","top_k":512}]}'
```

---

## Adaptive Best-First Markov Tree Speculation (`--spec-tree`)

Squidling extends Inkling-2-Mini's DSpark Markov drafter with **CUDA-Graph Adaptive Tree Speculation** (`--spec --spec-tree`):
- **Zero-Extra-Pass Best-First Tree Expansion:** Reuses the 7-depth parallel DFLARE hidden states and top-1024 candidate banks, expanding a rooted 8-node best-first Markov tree in the exact same 7 RNN steps (using zero-atomic warp-shuffle `block_argmax`).
- **Register-Resident Tree Convolutions & Tree Causal Attention:** Passes a 52-byte device `TreePlan` (`parent`, `depth`, `conv_src`, `anc_mask`) into all 4 kernel families (`attn_decode`, `proj_conv`, `moe_down`, and multi-GPU `Sidecar`), with single-kernel in-place path compaction across conv states, sliding rings, LoopDelta-TQ full KV caches, sidecar tiles, and drafter taps.
- **Exact Lossless Verification (`T=0` & `T>0`):** Greedy tree prefix walk + interval-partitioning without-replacement multi-child rejection sampling (provably exact target distribution with optimal $\sum p(x_j)$ acceptance).
- **MoE Expected-Throughput Width Selection (`{2, 3, 4, 6, 8}`):** Picks the optimal subtree width maximizing $(1 + \alpha \sum \text{joint}_k) / T_{\text{MoE}}(w)$ on device.

| Workload (RTX 4090, Evolved Overlay, `--kv-loopdelta`) | Linear `--spec` (best `thr=0.75`) | **Tree `--spec --spec-tree`** | Gain |
| --- | ---: | ---: | ---: |
| **3-Pass Code (`T=0`)** | `298.6 tok/s` (`3.71` tok/v) | **`316.0–329.1 tok/s`** (`4.05–4.11` tok/v) | **+5.8% to +10.2%** |
| **3-Pass Code (`T=0.7`)** | `226.2 tok/s` (`2.45` tok/v) | **`250.3 tok/s`** (`2.64` tok/v, peak `284.2`) | **+10.7%** |
| **4-Pass Code (`T=0`)** | `195.9 tok/s` (`2.44` tok/v) | **`246.4–256.9 tok/s`** (`3.85` tok/v) | **+25.8% to +31.1%** |
| **3-Pass Chat (`T=0`)** | `222.6 tok/s` (`2.33` tok/v) | **`221.4 tok/s`** (`2.41` tok/v) | Parity (`+3.4%` tok/v) |

---

## Native Desktop Loader (`desktop/` — C++20 + Qt6 Quick, `231 KB`)

For a concise, zero-browser, instrument-grade local daemon loader, Squidling ships a native C++20 + Qt6 Quick desktop application (`desktop/build/squidling`, ~231 KB binary, zero Python/Electron overhead) that follows Omarchy themes and Hyprland corner rounding live:

- **Engine Loader:** One-click profiles (`3P/4P 4090`, `3P/4P Sidecar 512K`), Loop Passes (`3|4|5`), Speculator (`Off|Linear|Tree`), KV Cache (`LD-TQ|TQ4|FP8|BF16`), Context (`32K..1M`), ES Overlay auto-scanner, VRAM budget estimator, live GPU chips, and exact CLI preview.
- **Native 60 FPS Telemetry Oscilloscope (`TapScopeItem`):** Binds directly to `/tmp/squidling-taps.sock` (`AF_UNIX SOCK_DGRAM`) in C++ to render live 4-depth residual RMS traces, 64-bin activation spectrum, and 3D latent phase attractor.
- **Live Zero-Restart Affect Steering (`<1 ms`):** Native HTTP hot-swap directly to `ingine-serve`'s `/v1/steering` (`Hybrid | Top-K Neurons | Vector`) + instant `-1 / 0 / +1` live probe.
- **Keyboard-First:** `Space` Launch/Stop · `R` Restart · `1/2/3` Telemetry/Affect/Logs · `0` Reset Affects · `C` Copy CLI · `?` Shortcuts · `Q` Quit.

```bash
./desktop/bin/build        # compiles desktop/build/squidling (~231 KB)
./desktop/bin/install      # Arch/Omarchy package install (adds launcher entry & icon)
```

---

## Quick Start

### Prebuilt Linux Binaries & Squidling RSI v3 Weights

Prebuilt Linux x86_64 release archives (bundling `ingine-serve`, `ingine-bench`, `ingine-validate`, `squidling-es`, the portable Qt6 `squidling` desktop app, and CUDA 13.4 runtime shared libraries — no local CUDA toolkit required) are built automatically on [GitHub Releases](https://github.com/MLTQ/Squidling/releases):

- **RTX 4090 / Ada Lovelace (`sm_89`):** `squidling-<tag>-linux-x86_64-sm_89.tar.gz`
- **RTX 5090 / Blackwell (`sm_120a`):** `squidling-<tag>-linux-x86_64-sm_120a.tar.gz`

The latest **Manifold-Safe RSI v3** overlay (`squidling_rsi_v3_best.safetensors`, 821.5 MB) is published on Hugging Face at **[Multiqueue/Squidling-RSIv3](https://huggingface.co/Multiqueue/Squidling-RSIv3)**:

```bash
# 1. Extract the release tarball matching your GPU (sm_89 or sm_120a)
tar -xzf squidling-v0.3.0-rsiv3-linux-x86_64-sm_89.tar.gz
cd squidling-v0.3.0-rsiv3-linux-x86_64-sm_89

# 2. Download base Inkling-2-Mini (~20.2 GB) and the RSI v3 overlay (~821 MB)
huggingface-cli download satellitedown/Inkling-2-Mini-abliterated-ingine --local-dir models/Inkling-2-Mini
huggingface-cli download Multiqueue/Squidling-RSIv3 --local-dir es_runs/rsi_v3

# 3. Serve with RSI v3 overlay (3-pass; pass --loop-passes 4 for deep-loop reasoning)
CUDA_DEVICE_ORDER=PCI_BUS_ID ./bin/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --es-weights es_runs/rsi_v3/squidling_rsi_v3_best.safetensors \
  --loop-passes 3 --engine --dense-fp8 --kv-loopdelta \
  --embed-cpu --experts-fp4 4 --prefill-chunk 1024 --draft-ctx 8192 \
  --spec --spec-tree --max-ctx 131072 --host 127.0.0.1 --port 8003
```

### Requirements (Building from Source)
- Linux x86_64, NVIDIA driver for CUDA 13+, CUDA Toolkit 13.x (`nvcc`), CMake 3.28+, Ninja, GCC 12–16 (C++20).
- **Primary GPU:** RTX 4090 (`sm_89`, 24 GB) or RTX 5090 (`sm_120a`, 32 GB).
- **Optional Sidecar GPU (`--kv-sidecar`):** Any secondary CUDA GPU with `sm_75+` (tested on RTX 2070 SUPER 8 GB).
- **Model weights:** Download [satellitedown/Inkling-2-Mini-abliterated-ingine](https://huggingface.co/satellitedown/Inkling-2-Mini-abliterated-ingine) (~20.2 GB) into `models/Inkling-2-Mini/` (e.g., via `scripts/download_model.py`), plus optional RSI v3 overlay from [Multiqueue/Squidling-RSIv3](https://huggingface.co/Multiqueue/Squidling-RSIv3).

### Build
```bash
git clone https://github.com/MLTQ/Squidling
cd Squidling/native
cmake --preset dev          # defaults to CMAKE_CUDA_ARCHITECTURES=89 (pass -DCMAKE_CUDA_ARCHITECTURES=120a for 5090)
cmake --build --preset dev
```

### Run Server (OpenAI-Compatible API)

**Co-Resident Slim + Fast (512K Context, `16.89 GB` on 4090, `~4.3 GiB` free on BOTH GPUs for TTS/STT):**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --engine --dense-fp8 --kv-loopdelta --kv-sidecar --embed-cpu --experts-fp4 4 \
  --prefill-chunk 1024 --draft-ctx 8192 --no-vision --spec --max-ctx 524288
```

**1M Context across RTX 4090 + secondary `sm_75+` GPU (`--kv-loopdelta --kv-sidecar`):**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --engine --dense-fp8 --kv-loopdelta --kv-sidecar --embed-cpu --experts-fp4 4 \
  --prefill-chunk 1024 --draft-ctx 8192 --spec --max-ctx 1048576
```

**Single RTX 4090 (`--kv-loopdelta` or `--kv-tq4`):**
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./native/build/apps/serve/ingine-serve \
  --model-dir models/Inkling-2-Mini \
  --ablation models/Inkling-2-Mini/inkling-2-mini-abliterated.safetensors \
  --engine --dense-fp8 --kv-loopdelta --spec --max-ctx 262144
```
*(Lower `--max-ctx` if desktop applications are using VRAM on your 4090, or omit `--spec` to save ~1.2 GiB.)*

### Tests, Validation & Benchmarks
```bash
# Unit + FP64 oracle tests (single 4090)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
  ctest --test-dir native/build -LE model --output-on-failure

# Multi-GPU sidecar CUDA Graph + 16K..1M latency benchmark
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/tests/kernels/kernels_sidecar

# Real-model KL divergence validation against BF16 goldens
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/validate/ingine-validate \
  --model-dir models/Inkling-2-Mini --kv-loopdelta --kv-sidecar --cases abl_kv16

# Real Needle-in-a-Haystack retrieval + long-context decode benchmark
CUDA_DEVICE_ORDER=PCI_BUS_ID ./native/build/apps/bench/ingine-bench \
  --model-dir models/Inkling-2-Mini --dense-fp8 --kv-loopdelta --kv-sidecar --spec \
  --max-ctx 1048576 --needle 65536 --tokens 64
```

See [SQUIDLING.md](SQUIDLING.md) for concise technical notes and [tools/bench_sidecar.cu](tools/bench_sidecar.cu) for the standalone PCIe / split-attention microbenchmark.

---

## License & Credits

- Licensed under **Apache-2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- Built on [satellitedown/inkling-2-mini-abliterated-ingine](https://github.com/satellitedown/inkling-2-mini-abliterated-ingine) (`ingine`).
- Base model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0); weights are not included in this repository. CUDA components retain NVIDIA's license terms.
- This is an unofficial community project, not endorsed by Thinking Machines.
