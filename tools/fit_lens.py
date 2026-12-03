#!/usr/bin/env python3
"""Fit the 4-depth Looped Lens + Causal Fisher Basis for Squidling (Inkling-2-Mini).

Captures live exact 4-depth ITAP residual taps (bf16 [N, 4, 2304]) from `ingine-serve`:
  D0 = Visit  5 (L5, pre-loop trunk)
  D1 = Visit 23 (L11 pass 1, mid-loop)
  D2 = Visit 41 (L17 pass 2, end-of-loop)
  D3 = Final normed hidden state entering `model.llm.unembed.weight`

Then fits:
  1. KL-optimal affine lenses (J_d, b_d) mapping D0, D1, D2 -> D3 (Ridge init + exact
     softcapped KL refinement against D3's distribution).
  2. Exact output Fisher metric F_3 = E[W_eff^T (diag(p) - p p^T) W_eff] (with exact
     softcapping derivative sech^2(z/30)) and causal spectrum Sigma_3^{1/2} F_3 Sigma_3^{1/2}:
       - Top-3 causal filters -> live 3D Surprisal Sphere basis (replaces random QR)
       - Top-32 causal filters + per-depth readability nu_{d,i} -> live Causal Oscilloscope
       - Top-64 Fisher eigen-factors U_F -> 0.05 ms real-time Fisher KL surprisal
  3. Compact top-8192 readout head for 30 Hz CPU decoding of all 4 depths in both
     Squidling Control Deck (NumPy) and Squidling Desktop (Qt C++).
  4. Fisher-KL & Direct Logit Attribution audit of all `steering/*.safetensors` profiles.

Outputs in `lenses/`:
  - inkling2-lens.npz   (for deck/backend/tap_listener.py — pure NumPy, zero torch dep)
  - inkling2-lens.bin   (for desktop/src/tap_scope.cpp — flat binary, magic "SLNS")
  - inkling2-lens.json  (metrics, per-depth KL/agreement, top-32 causal DLA labels)

Run from ~/Code/Squidling (using a PyTorch + CUDA venv such as ~/Code/Lens/.venv/bin/python):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
      ~/Code/Lens/.venv/bin/python tools/fit_lens.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import PreTrainedTokenizerFast

REPO_DIR = Path(__file__).resolve().parent.parent
TAP_MAGIC = 0x50415449  # "ITAP"
HEADER_STRUCT = struct.Struct("<IHHHHIiiHHH2xQ")
SOFTCAP = 30.0
UNPADDED_VOCAB = 200058
HIDDEN_DIM = 2304

# Diverse prompt suite covering code, math, science, prose, reasoning, dialogue, and multilingual
CALIBRATION_PROMPTS = [
    "Write a concise Python implementation of an LRU cache with O(1) get and put, then explain its invariants.",
    "Explain the physical intuition behind the Fisher information metric and why it measures KL divergence locally.",
    "Write a short story about a lighthouse keeper who hears an unexpected radio broadcast during a winter storm.",
    "Derive the closed-form solution to Ridge regression and explain how regularization alters the singular spectrum.",
    "Implement a lock-free ring buffer in Rust and discuss the exact memory ordering constraints required.",
    "Compare Gated DeltaNet recurrent memory updates with standard softmax attention in hybrid transformers.",
    "Explain how photosynthesis converts light energy into chemical bonds inside the thylakoid membrane.",
    "Debug this SQL query that double-counts user sessions when joining events with payments, and show the fix.",
    "Write a crisp, friendly email declining a conference invitation while suggesting a qualified colleague.",
    "Explain the difference between eigenvalues of a covariance matrix and generalized eigenvalues of a pencil (A, B).",
    "Summarize the causes and long-term economic consequences of the Bronze Age collapse around 1200 BCE.",
    "Write a CUDA kernel sketch for block-level parallel prefix sum (Blelloch scan) and note bank-conflict avoidance.",
    "Describe the culinary chemistry of browning onions: Maillard reaction vs caramelization and pH effects.",
    "Solve step by step: A train leaves Chicago at 60 mph; 45 minutes later an express train leaves at 85 mph.",
    "Explain how bfloat16 rounding affects tiny perturbations in deep neural networks with outlier activations.",
    "Write a dialogue between a skeptical astronomer and an excited engineer reviewing an anomalous exoplanet transit.",
    "Explain how HTTP/3 over QUIC eliminates head-of-line blocking compared to TCP and HTTP/2.",
    "Translate into natural French, Spanish, and Japanese: 'The bridge held through the flood, though the road washed out.'",
    "Outline a weekly strength and mobility training plan for a beginner with only dumbbells and 35 minutes a day.",
    "Explain how sparse autoencoders decompose polysemantic activations into monosemantic features, and where they fail.",
    "Write a bash script that safely archives log files older than 14 days while verifying checksums before deletion.",
    "Explain why ocean currents like the AMOC regulate European climate and what measurements monitor them.",
    "Compare B-trees and LSM-trees for write-heavy time-series workloads, covering write amplification and compaction.",
    "Write a clear explanation of Bayes' theorem using a medical screening test with 1% prevalence and 95% sensitivity.",
    "Describe the architectural innovations of Gothic cathedrals: flying buttresses, pointed arches, and ribbed vaults.",
    "Write a TypeScript React hook for debounced WebSocket state synchronization with automatic exponential backoff.",
    "Explain the difference between Type I and Type II errors, statistical power, and multiple-testing corrections.",
    "Compose a vivid paragraph describing a busy morning fish market in Tokyo using sensory details.",
    "Explain how JPEG compression uses the 2D discrete cosine transform, chroma subsampling, and quantization tables.",
    "List five common pitfalls when benchmarking GPU kernels and how to avoid measuring launch or clock-boost artifacts.",
    "Explain how CRISPR-Cas9 locates a specific DNA sequence and what happens during non-homologous end joining.",
    "Write a short technical design review for migrating a monolithic FastAPI service to event-driven workers.",
    "Explain the intuition behind Poincaré hyperbolic disks for visualizing exponential hierarchies and attention weights.",
    "Solve this logic puzzle: Three boxes are mislabeled Apples, Oranges, and Mixed. You may draw one fruit.",
    "Describe how modern espresso extraction depends on grind distribution, water chemistry, temperature, and pressure.",
    "Write a C++20 RAII wrapper around a POSIX Unix domain socket with non-blocking datagram send and receive.",
    "Explain the difference between momentum, Adam, and natural gradient descent on an ill-conditioned quadratic bowl.",
    "Write a brief historical overview of how submarine telegraph cables transformed nineteenth-century finance and news.",
    "Explain how Fourier analysis relates time-domain convolution to frequency-domain multiplication.",
    "Give three concrete debugging strategies when a distributed system exhibits rare tail-latency spikes under load.",
    "Describe the lifecycle of a medium-mass star like the Sun from main sequence through white dwarf.",
    "Write a clean JSON schema for a telemetry stream carrying token probabilities, layer norms, and latency histograms.",
    "Explain why random orthogonal projections preserve pairwise distances via the Johnson-Lindenstrauss lemma.",
    "Write a thoughtful reflection on why simple, inspectable scientific instruments often outlast opaque black boxes.",
    "Explain how rotary positional embeddings (RoPE) encode relative token distances in dot-product attention.",
    "Summarize key principles of colorblind-safe scientific visualization and perceptually uniform colormaps like OKLCH.",
    "Write a Python generator that streams chunks of a multi-gigabyte binary file without exceeding 64 MB of RAM.",
    "Explain the ecological role of mycorrhizal fungal networks in temperate forest nutrient exchange.",
]


def capture_taps_via_serve(
    repo_dir: Path,
    out_npz: Path,
    max_tokens_per_prompt: int = 180,
    port: int = 18799,
    prompts: list[str] = CALIBRATION_PROMPTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spin up ingine-serve transiently (no --spec so every token emits ITAP) and capture exact taps."""
    sock_path = Path(f"/tmp/squidling-fit-lens-{os.getpid()}.sock")
    if sock_path.exists():
        sock_path.unlink()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
    sock.bind(str(sock_path))
    sock.settimeout(0.2)

    taps_buf: list[np.ndarray] = []
    toks_buf: list[int] = []
    prompt_idx_buf: list[int] = []
    cur_prompt = [0]
    stop_evt = threading.Event()

    def reader():
        while not stop_evt.is_set():
            try:
                data = sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(data) < HEADER_STRUCT.size:
                continue
            magic, ver, phase, ntaps, hdim, _seq, tok_id, _pos, *_ = HEADER_STRUCT.unpack_from(data, 0)
            if magic != TAP_MAGIC or ver != 1 or phase != 1 or ntaps != 4 or hdim != HIDDEN_DIM:
                continue
            expected = HEADER_STRUCT.size + 4 * HIDDEN_DIM * 2
            if len(data) < expected:
                continue
            u16 = np.frombuffer(data, dtype=np.uint16, count=4 * HIDDEN_DIM, offset=HEADER_STRUCT.size).copy()
            taps_buf.append(u16.reshape(4, HIDDEN_DIM))
            toks_buf.append(int(tok_id))
            prompt_idx_buf.append(cur_prompt[0])

    th = threading.Thread(target=reader, daemon=True)
    th.start()

    serve_bin = repo_dir / "native/build/apps/serve/ingine-serve"
    model_dir = repo_dir / "models/Inkling-2-Mini"
    ablation = model_dir / "inkling-2-mini-abliterated.safetensors"
    cmd = [
        str(serve_bin),
        "--model-dir", str(model_dir),
        "--ablation", str(ablation),
        "--engine", "--dense-fp8", "--kv-loopdelta", "--embed-cpu",
        "--experts-fp4", "4", "--no-vision",
        "--max-ctx", "4096", "--prefill-chunk", "1024",
        "--host", "127.0.0.1", "--port", str(port),
        "--tap-socket", str(sock_path),
    ]
    print(f"[stage 1] launching transient ingine-serve on :{port} (no --spec, exact per-token ITAP)...", flush=True)
    log_f = open("/tmp/squidling-fit-serve.log", "w")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(repo_dir))

    try:
        # Wait for health
        base_url = f"http://127.0.0.1:{port}"
        t0 = time.time()
        with httpx.Client(timeout=120.0) as client:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"ingine-serve exited early (rc={proc.returncode}); see /tmp/squidling-fit-serve.log")
                try:
                    r = client.get(f"{base_url}/v1/models")
                    if r.status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("ingine-serve failed to become healthy within 90s")
            print(f"[stage 1] ingine-serve ready in {time.time() - t0:.1f}s; capturing {len(prompts)} prompts...", flush=True)

            t1 = time.time()
            for pi, pr in enumerate(prompts):
                cur_prompt[0] = pi
                r = client.post(
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": "Inkling-2-Mini",
                        "messages": [{"role": "user", "content": pr}],
                        "temperature": 0.0,
                        "max_tokens": max_tokens_per_prompt,
                        "stream": False,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                if r.status_code != 200:
                    print(f"  prompt {pi} HTTP {r.status_code}: {r.text[:120]}", flush=True)
                if (pi + 1) % 8 == 0 or pi + 1 == len(prompts):
                    print(f"  prompt {pi + 1}/{len(prompts)}  taps={len(taps_buf)}  ({time.time() - t1:.1f}s)", flush=True)
            time.sleep(0.3)
    finally:
        stop_evt.set()
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
        th.join(timeout=2)
        sock.close()
        log_f.close()
        if sock_path.exists():
            sock_path.unlink()

    taps_u16 = np.stack(taps_buf, axis=0)            # [N, 4, 2304] uint16 (raw bf16)
    toks = np.array(toks_buf, dtype=np.int32)         # [N]
    pidx = np.array(prompt_idx_buf, dtype=np.int32)   # [N]
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, taps_bf16=taps_u16, token_ids=toks, prompt_idx=pidx)
    print(f"[stage 1] saved {len(taps_u16)} exact 4-depth taps to {out_npz}", flush=True)
    return taps_u16, toks, pidx


def bf16_u16_to_tensor(u16: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(u16.view(np.int16)).view(torch.bfloat16).to(device)


def softcap_logits(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    raw = F.linear(x, W)
    return SOFTCAP * torch.tanh(raw / SOFTCAP)


def _clean_dla_tokens(
    logits: torch.Tensor,
    active_ids: torch.Tensor,
    tok: PreTrainedTokenizerFast,
    k: int = 8,
    neg: bool = False,
) -> list[str]:
    """Top-k readable promoted/suppressed tokens over the active vocabulary."""
    scores = (-logits if neg else logits)[active_ids]
    cand = scores.topk(min(k * 8, len(active_ids))).indices.tolist()
    out: list[str] = []
    seen: set[str] = set()
    for pos in cand:
        tid = int(active_ids[pos].item())
        s = tok.decode([tid])
        if not s or "\ufffd" in s or not s.strip():
            continue
        if not all(32 <= ord(ch) < 127 for ch in s):
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= k:
            break
    return out


def audit_steering_profiles(
    repo_dir: Path,
    W: torch.Tensor,
    F3: torch.Tensor,
    filt32: torch.Tensor,
    active_ids: torch.Tensor,
    tok: PreTrainedTokenizerFast,
) -> list[dict[str, Any]]:
    """Score every steering/*.safetensors profile with Fisher KL, readability share, and DLA."""
    sdir = repo_dir / "steering"
    if not sdir.exists():
        return []
    dev = W.device
    W32 = W.float()
    F3_32 = F3.float()
    f_iso = float(F3.trace().item()) / float(F3.shape[0])
    Q_causal, _ = torch.linalg.qr(filt32.float().T)  # [H, 32]
    audited = []
    for jp in sorted(sdir.glob("*.json")):
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
            sf = Path(meta.get("safetensors_path", ""))
            if not sf.exists():
                sf = jp.with_suffix(".safetensors")
            if not sf.exists():
                continue
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                bias = f.get_tensor("steer.bias").float()           # [72, H]
                vw = f.get_tensor("steer.visit_weight").float()     # [72]
            active = vw > 0
            if not active.any():
                continue
            v_agg = (bias[active] * vw[active, None]).sum(0).to(dev)
            v_norm = float(v_agg.norm())
            if v_norm < 1e-8:
                continue
            v_unit = v_agg / v_norm
            cal_scale = float(meta.get("calibrated_scale", 1.0))
            mean_v = v_agg / vw[active].sum().clamp_min(1e-6)
            f_unit = float(v_unit @ F3_32 @ v_unit)
            fisher_alignment = f_unit / max(f_iso, 1e-12)
            eff_norm = float(mean_v.norm()) * max(1.0, cal_scale / max(float(active.sum()), 1.0))
            kl_1x = 0.5 * (eff_norm ** 2) * f_unit
            kl_matched_scale = math.sqrt(0.05 / max(kl_1x, 1e-9)) if kl_1x > 0 else 1.0
            causal_share = float(((v_unit @ Q_causal) ** 2).sum())

            with torch.no_grad():
                logits = W32 @ v_unit
                lc = logits - logits.mean()
                sd = lc.std().clamp_min(1e-8)
                kurt = float(((lc / sd) ** 4).mean() - 3.0)
                up_toks = _clean_dla_tokens(logits, active_ids, tok, k=10, neg=False)
                dn_toks = _clean_dla_tokens(logits, active_ids, tok, k=10, neg=True)

            audit = {
                "fisher_per_unit_l2": round(f_unit, 7),
                "fisher_alignment": round(fisher_alignment, 2),
                "kl_at_1x": round(kl_1x, 5),
                "kl_matched_scale": round(kl_matched_scale, 3),
                "causal_top32_share": round(causal_share, 4),
                "dla_kurt": round(kurt, 2),
                "dla_up": up_toks,
                "dla_dn": dn_toks,
            }
            meta["lens_audit"] = audit
            jp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            audited.append({"slug": meta.get("slug", jp.stem), **audit})
            print(f"  [steer] {jp.stem:14s} F/iso={fisher_alignment:4.2f}x  KL@1x={kl_1x:.4f}  causal32={causal_share*100:4.1f}%  "
                  f"kurt={kurt:5.1f}  +{' '.join(repr(x) for x in up_toks[:5])}", flush=True)
        except Exception as e:
            print(f"  [steer] skipped {jp.name}: {e}", flush=True)
    return audited


def write_cpp_binary(
    path: Path,
    J: np.ndarray,           # [3, H, H] fp32
    b: np.ndarray,           # [3, H] fp32
    mu3: np.ndarray,         # [H] fp32
    filt32: np.ndarray,      # [32, H] fp32
    lam32: np.ndarray,       # [32] fp32
    nu: np.ndarray,          # [4, 32] fp32
    fisher_u: np.ndarray,    # [64, H] fp32
    top_ids: np.ndarray,     # [V_top] int32
    W_top: np.ndarray,       # [V_top, H] fp16
) -> None:
    """Flat little-endian binary (magic 'SLNS', v1) for zero-dependency Qt C++ loading."""
    H = int(mu3.shape[0])
    V_top = int(top_ids.shape[0])
    n_comp = int(filt32.shape[0])
    n_f = int(fisher_u.shape[0])
    # Header: magic(4) version(4) H(4) n_comp(4) n_fisher(4) V_top(4) softcap(f32) reserved(4) = 32 bytes
    hdr = struct.pack("<4sIIIIIfI", b"SLNS", 1, H, n_comp, n_f, V_top, float(SOFTCAP), 0)
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(np.ascontiguousarray(J, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(b, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(mu3, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(filt32, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(lam32, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(nu, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(fisher_u, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(top_ids, dtype=np.int32).tobytes())
        f.write(np.ascontiguousarray(W_top, dtype=np.float16).tobytes())
    print(f"[export] wrote {path} ({path.stat().st_size / (1024*1024):.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--taps", default="lenses/inkling2_taps.npz", help="cached tap npz (reused if exists)")
    ap.add_argument("--recapture", action="store_true", help="force fresh tap capture from ingine-serve")
    ap.add_argument("--max-tokens", type=int, default=180)
    ap.add_argument("--top-vocab", type=int, default=8192)
    ap.add_argument("--kl-steps", type=int, default=240)
    ap.add_argument("--out-dir", default="lenses")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = REPO_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    taps_path = REPO_DIR / args.taps

    if taps_path.exists() and not args.recapture:
        z = np.load(taps_path)
        taps_u16, toks, pidx = z["taps_bf16"], z["token_ids"], z["prompt_idx"]
        print(f"[stage 1] loaded cached {len(taps_u16)} taps from {taps_path}", flush=True)
    else:
        taps_u16, toks, pidx = capture_taps_via_serve(REPO_DIR, taps_path, max_tokens_per_prompt=args.max_tokens)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # Load exact unembedding weight & tokenizer
    model_dir = REPO_DIR / "models/Inkling-2-Mini"
    tok = PreTrainedTokenizerFast(tokenizer_file=str(model_dir / "tokenizer.json"))
    with safe_open(str(model_dir / "model-00001-of-00001.safetensors"), framework="pt", device=dev) as f:
        W = f.get_tensor("model.llm.unembed.weight")[:UNPADDED_VOCAB].to(torch.bfloat16)  # [200058, 2304]
    W32 = W.float()
    print(f"[stage 2] loaded unembed {tuple(W.shape)} on {dev}", flush=True)

    # Train/val split by prompt index (last 15% of prompts held out)
    taps = bf16_u16_to_tensor(taps_u16, dev).float()  # [N, 4, 2304]
    tok_t = torch.from_numpy(toks).to(dev)
    pidx_t = torch.from_numpy(pidx).to(dev)
    n_prompts = int(pidx_t.max().item()) + 1
    val_cut = max(1, int(n_prompts * 0.85))
    tr_mask = pidx_t < val_cut
    va_mask = ~tr_mask
    N_tr, N_va = int(tr_mask.sum()), int(va_mask.sum())
    print(f"[stage 2] split: {N_tr} train tokens ({val_cut} prompts), {N_va} held-out val tokens", flush=True)

    # Verify D3 alignment with ingine-serve's next emitted token_id & accumulate exact F3 + top-vocab counts
    H = HIDDEN_DIM
    D3_all = taps[:, 3, :]  # [N, H]
    F3 = torch.zeros(H, H, device=dev, dtype=torch.float64)
    vocab_mass = torch.zeros(UNPADDED_VOCAB, device=dev, dtype=torch.float64)
    pred_all = torch.empty(len(taps), dtype=torch.int32, device=dev)
    top_targets_idx = torch.empty((len(taps), 128), dtype=torch.int32, device=dev)
    top_targets_p = torch.empty((len(taps), 128), dtype=torch.float32, device=dev)

    with torch.no_grad():
        for a in range(0, len(taps), 128):
            b_ = min(a + 128, len(taps))
            x = D3_all[a:b_]
            raw = F.linear(x, W32)                              # [B, V]
            logits = SOFTCAP * torch.tanh(raw / SOFTCAP)
            probs = torch.softmax(logits, dim=-1)
            pred_all[a:b_] = logits.argmax(-1).to(torch.int32)
            vocab_mass += probs.double().sum(0)

            tp, ti = probs.topk(128, dim=-1)
            tp = tp / tp.sum(-1, keepdim=True)
            top_targets_idx[a:b_] = ti.to(torch.int32)
            top_targets_p[a:b_] = tp

            # Exact Fisher including softcapping derivative: d(30 tanh(r/30))/dr = sech^2(r/30)
            raw_top = raw.gather(1, ti)
            sech2 = 1.0 - torch.tanh(raw_top / SOFTCAP) ** 2    # [B, 128]
            W_eff = W32[ti] * sech2.unsqueeze(-1)               # [B, 128, H]
            mu_eff = (tp.unsqueeze(-1) * W_eff).sum(1, keepdim=True)
            Wc = ((W_eff - mu_eff) * tp.sqrt().unsqueeze(-1)).reshape(-1, H).double()
            F3.addmm_(Wc.T, Wc)

    F3 /= len(taps)
    # ITAP header carries the input token_id of step i, while D3 predicts the NEXT token (step i+1)
    same_p = pidx_t[:-1] == pidx_t[1:]
    d3_align = float((pred_all[:-1][same_p] == tok_t[1:][same_p]).float().mean().item())
    print(f"[stage 2] D3 argmax vs live ingine-serve next-token agreement: {d3_align * 100:.2f}%", flush=True)

    # Active top-16384 vocab for crisp Direct Logit Attribution labels
    active_ids = vocab_mass.topk(min(16384, UNPADDED_VOCAB)).indices.long()

    # Causal spectrum of D3: Sigma_3^{1/2} F_3 Sigma_3^{1/2}
    D3_64 = D3_all.double()
    mu3 = D3_64.mean(0)
    Xc = D3_64 - mu3
    Sig3 = (Xc.T @ Xc) / len(D3_64)
    sv, V_s = torch.linalg.eigh(Sig3)
    sv = sv.clamp_min(0)
    Sh = (V_s * sv.sqrt()) @ V_s.T
    lam, W_c = torch.linalg.eigh(Sh @ F3 @ Sh)
    lam, W_c = lam.flip(0).clamp_min(0), W_c.flip(1)
    P_c = Sh @ W_c                                               # [H, H] patterns
    filt32 = ((F3 @ P_c[:, :32]) / lam[:32].clamp_min(1e-30)).T.float()  # [32, H]
    lam32 = lam[:32].float()
    pr_causal = float(lam.sum() ** 2 / (lam ** 2).sum())
    pr_var = float(sv.sum() ** 2 / (sv ** 2).sum())
    resample_kl = float((F3 * Sig3).sum())

    # Top-64 eigenvectors of F3 scaled by sqrt(eval) for fast 0.05ms real-time Fisher KL surprisal
    fev, fV = torch.linalg.eigh(F3)
    fev, fV = fev[-64:].flip(0).clamp_min(0), fV[:, -64:].flip(1)
    fisher_u = (fV * fev.sqrt()).T.float()                       # [64, H]
    f_cov = float(fev.sum() / F3.trace())
    print(f"[stage 2] D3 Fisher census: resample_KL={resample_kl:.3f} nats  PR_causal={pr_causal:.1f}  "
          f"PR_var={pr_var:.1f}  top64_F_coverage={f_cov * 100:.1f}%", flush=True)

    # Direct Logit Attribution for top-32 causal patterns (labels for the live oscilloscope!)
    causal_labels = []
    with torch.no_grad():
        P32 = P_c[:, :32].float()
        P32_u = P32 / P32.norm(dim=0, keepdim=True).clamp_min(1e-8)
        L32 = W32 @ P32_u                                        # [V, 32]
        for i in range(32):
            col = L32[:, i]
            up = _clean_dla_tokens(col, active_ids, tok, k=5, neg=False)
            dn = _clean_dla_tokens(col, active_ids, tok, k=5, neg=True)
            causal_labels.append({
                "rank": i + 1,
                "share": round(float(lam32[i] / lam.sum()), 4),
                "promotes": up,
                "suppresses": dn,
            })

    # Fit 4-depth KL-optimal affine lenses D0, D1, D2 -> D3
    J_list, b_list = [], []
    depth_metrics = {}
    nu_matrix = np.ones((4, 32), dtype=np.float32)

    X3_tr, X3_va = D3_all[tr_mask], D3_all[va_mask]
    va_ti, va_tp = top_targets_idx[va_mask], top_targets_p[va_mask]
    tr_ti, tr_tp = top_targets_idx[tr_mask], top_targets_p[tr_mask]

    @torch.no_grad()
    def eval_pred(X_hat: torch.Tensor, ti: torch.Tensor, tp: torch.Tensor) -> tuple[float, float, float]:
        kls, t1, t5 = [], 0, 0
        for a in range(0, len(X_hat), 128):
            b_ = min(a + 128, len(X_hat))
            lg = softcap_logits(X_hat[a:b_], W32)
            logq = torch.log_softmax(lg, dim=-1)
            p_t, i_t = tp[a:b_], ti[a:b_].long()
            kl = (p_t * (p_t.clamp_min(1e-12).log() - logq.gather(1, i_t))).sum(-1)
            kls.append(kl)
            top5 = lg.topk(5, dim=-1).indices
            tgt = i_t[:, 0]
            t1 += int((top5[:, 0] == tgt).sum().item())
            t5 += int((top5 == tgt[:, None]).any(-1).sum().item())
        return float(torch.cat(kls).mean()), t1 / len(X_hat), t5 / len(X_hat)

    # Also measure raw logit lens (D_d -> unembed directly, rescaled to D3's RMS)
    d3_rms = float(X3_va.norm(dim=-1).mean())
    for d in range(3):
        Xd_tr, Xd_va = taps[tr_mask, d, :], taps[va_mask, d, :]
        # Raw logit lens baseline (just RMS-matched to D3)
        raw_hat = Xd_va * (d3_rms / Xd_va.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        kl_raw, t1_raw, t5_raw = eval_pred(raw_hat, va_ti, va_tp)

        # Stage 2a: Exact fp64 Ridge initialization (n_t ~ J_d h_d + b_d)
        mx_d, mx_3 = Xd_tr.double().mean(0), X3_tr.double().mean(0)
        A_tr = Xd_tr.double() - mx_d
        Y_tr = X3_tr.double() - mx_3
        G_tr = (A_tr.T @ A_tr) / len(A_tr)
        C_tr = (A_tr.T @ Y_tr) / len(A_tr)
        tr_mean = float(G_tr.trace()) / H
        best_lam, best_mse, best_J = 0.05, 1e30, None
        eye = torch.eye(H, device=dev, dtype=torch.float64)
        A_va = Xd_va.double() - mx_d
        Y_va = X3_va.double() - mx_3
        for reg in (0.01, 0.03, 0.1, 0.3, 1.0):
            # J_T = (G + reg*I)^{-1} C  =>  hat_Y = A @ J_T
            J_T = torch.linalg.solve(G_tr + (reg * tr_mean) * eye, C_tr)
            mse = float(((A_va @ J_T - Y_va) ** 2).mean())
            if mse < best_mse:
                best_mse, best_lam, best_J = mse, reg, J_T.T.float()
        b_init = (mx_3 - best_J.double() @ mx_d).float()
        kl_ridge, t1_ridge, t5_ridge = eval_pred(F.linear(Xd_va, best_J, b_init), va_ti, va_tp)

        # Stage 2b: KL-divergence refinement directly against softcapped D3 distribution
        Jp = torch.nn.Parameter(best_J.clone())
        bp = torch.nn.Parameter(b_init.clone())
        opt = torch.optim.AdamW([Jp, bp], lr=3.5e-4, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.kl_steps)
        bsz = 256
        best_kl, best_pair = kl_ridge, (best_J.clone(), b_init.clone())
        for step in range(args.kl_steps):
            idx = torch.randint(0, N_tr, (bsz,), device=dev)
            xh = F.linear(Xd_tr[idx], Jp, bp)
            lg = softcap_logits(xh, W32)
            logq = torch.log_softmax(lg, dim=-1)
            p_t, i_t = tr_tp[idx], tr_ti[idx].long()
            loss = -(p_t * logq.gather(1, i_t)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([Jp, bp], 1.0)
            opt.step()
            sched.step()
            if (step + 1) % 30 == 0 or step + 1 == args.kl_steps:
                kl_now, _, _ = eval_pred(F.linear(Xd_va, Jp.detach(), bp.detach()), va_ti, va_tp)
                if kl_now < best_kl:
                    best_kl = kl_now
                    best_pair = (Jp.detach().clone(), bp.detach().clone())

        J_d, b_d = best_pair
        X_va_hat = F.linear(Xd_va, J_d, b_d)
        kl_kl, t1_kl, t5_kl = eval_pred(X_va_hat, va_ti, va_tp)
        J_list.append(J_d.cpu().numpy())
        b_list.append(b_d.cpu().numpy())

        # Per-component readability nu_{d,i} = Corr(c_hat_i, c_true_i)^2 on held-out val
        c_true = (X3_va - mu3.float()) @ filt32.T                # [N_va, 32]
        c_hat = (X_va_hat - mu3.float()) @ filt32.T              # [N_va, 32]
        ct = c_true - c_true.mean(0)
        ch = c_hat - c_hat.mean(0)
        r = (ct * ch).sum(0) / (ct.norm(dim=0) * ch.norm(dim=0)).clamp_min(1e-8)
        nu_d = (r.clamp(-1, 1) ** 2).cpu().numpy()
        nu_matrix[d] = nu_d
        nu_weighted = float((torch.from_numpy(nu_d).to(dev) * lam32).sum() / lam32.sum())

        depth_metrics[f"D{d}"] = {
            "visit": [5, 23, 41][d],
            "label": ["L5 (pre-loop)", "L11·p1 (mid-loop)", "L17·p2 (end-loop)"][d],
            "raw_logit_lens": {"kl": round(kl_raw, 3), "top1": round(t1_raw, 4), "top5": round(t5_raw, 4)},
            "ridge_lens": {"kl": round(kl_ridge, 3), "top1": round(t1_ridge, 4), "top5": round(t5_ridge, 4), "reg": best_lam},
            "kl_lens": {"kl": round(kl_kl, 3), "top1": round(t1_kl, 4), "top5": round(t5_kl, 4)},
            "nu_weighted_mean": round(nu_weighted, 4),
        }
        print(f"  [D{d}] raw KL={kl_raw:.2f} (top1 {t1_raw*100:4.1f}%) -> ridge KL={kl_ridge:.2f} (top1 {t1_ridge*100:4.1f}%) "
              f"-> KL-lens KL={kl_kl:.2f} (top1 {t1_kl*100:4.1f}%, top5 {t5_kl*100:4.1f}%)  nu={nu_weighted:.3f}", flush=True)

    # Compact top-V_top readout head (ranked by cumulative model probability mass over corpus)
    V_top = min(args.top_vocab, UNPADDED_VOCAB)
    top_ids = vocab_mass.topk(V_top).indices.cpu().numpy().astype(np.int32)
    top_set = set(top_ids.tolist())
    va_top1_ids = va_ti[:, 0].cpu().numpy().tolist()
    vocab_cov = sum(1 for i in va_top1_ids if i in top_set) / max(len(va_top1_ids), 1)
    W_top = W[torch.from_numpy(top_ids).to(dev)].to(torch.float16).cpu().numpy()  # [V_top, H]
    print(f"[stage 2] compact readout head V_top={V_top}: covers {vocab_cov * 100:.2f}% of held-out D3 top-1 predictions", flush=True)

    # Stage 3: Audit all steering profiles
    print("[stage 3] auditing steering/*.safetensors profiles with F_3 and direct logit attribution...", flush=True)
    steer_audits = audit_steering_profiles(REPO_DIR, W, F3, filt32, active_ids, tok)

    # Export artifacts
    J_arr = np.stack(J_list, axis=0).astype(np.float32)          # [3, H, H]
    b_arr = np.stack(b_list, axis=0).astype(np.float32)          # [3, H]
    mu3_arr = mu3.float().cpu().numpy().astype(np.float32)
    filt32_arr = filt32.cpu().numpy().astype(np.float32)
    lam32_arr = lam32.cpu().numpy().astype(np.float32)
    fisher_u_arr = fisher_u.cpu().numpy().astype(np.float32)
    top_tok_strs = [tok.decode([int(i)]) for i in top_ids]

    npz_path = out_dir / "inkling2-lens.npz"
    np.savez(
        npz_path,
        J=J_arr.astype(np.float16),
        b=b_arr,
        mu3=mu3_arr,
        filt32=filt32_arr,
        lam32=lam32_arr,
        nu=nu_matrix,
        fisher_u=fisher_u_arr,
        top_ids=top_ids,
        W_top=W_top,
        softcap=np.array([SOFTCAP], dtype=np.float32),
    )
    print(f"[export] wrote {npz_path} ({npz_path.stat().st_size / (1024*1024):.1f} MB)", flush=True)

    bin_path = out_dir / "inkling2-lens.bin"
    write_cpp_binary(bin_path, J_arr, b_arr, mu3_arr, filt32_arr, lam32_arr, nu_matrix, fisher_u_arr, top_ids, W_top)

    meta_out = {
        "model": "Inkling-2-Mini",
        "hidden_dim": H,
        "softcap": SOFTCAP,
        "tap_visits": [5, 23, 41, "final_norm"],
        "n_train_tokens": N_tr,
        "n_val_tokens": N_va,
        "d3_token_alignment": round(d3_align, 4),
        "top_vocab_size": V_top,
        "top_vocab_val_coverage": round(vocab_cov, 4),
        "fisher": {
            "resample_kl": round(resample_kl, 4),
            "pr_causal": round(pr_causal, 1),
            "pr_variance": round(pr_var, 1),
            "top64_coverage": round(f_cov, 4),
        },
        "depths": depth_metrics,
        "causal_components": causal_labels,
        "top_tokens": top_tok_strs,
        "steering_audits": steer_audits,
        "fit_sec": round(time.time() - t0, 1),
    }
    json_path = out_dir / "inkling2-lens.json"
    json_path.write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")
    print(f"[export] wrote {json_path} ({json_path.stat().st_size // 1024} kB) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
