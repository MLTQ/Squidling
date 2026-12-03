#!/usr/bin/env python3
"""
Native Inkling-2-Mini / RSI-v3 MoE Expert Compressor (VQ2 2.50 bpw + OQ3 3.50 bpw).

Produces hardware-aligned .safetensors packs consumed directly by ingine-serve, squidling-es,
and ingine-bench via `--experts-quant <pack.safetensors>`:
  - Stage 1: Fit universal optimal OQ3 [8] and scale-aware VQ2 [256, 4] codebooks across all 24 layers.
  - Stage 2: Activation-weighted (mlp_norm) + multi-scale LS alternating PTQ of every layer to VQ2 and OQ3.
  - Stage 3: Measure exact per-layer KL/NLL sensitivity on live 4-pass RSI-v3 teacher rollouts.
  - Stage 4: Assemble sensitivity-allocated mixed-precision packs:
      * inkling2_oq26.safetensors (20 VQ2 + 4 OQ3 = 8.15 GB experts, ~9.6 GB total VRAM)
      * inkling2_oq28.safetensors (16 VQ2 + 8 OQ3 = 8.66 GB experts, ~10.1 GB total VRAM)
      * inkling2_oq35.safetensors (24 OQ3         = 10.70 GB experts, ~12.2 GB total VRAM)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

REPO = Path("/home/m/Code/Squidling")
DEFAULT_MODEL = REPO / "models/Inkling-2-Mini"
DEFAULT_ES = REPO / "es_runs/rsi_v3/squidling_rsi_v3_best.safetensors"
DEFAULT_OUT = REPO / "es_runs/quant"
ES_BIN = REPO / "native/build/apps/es/squidling-es"

E2M1_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
             -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

CALIB_PROMPTS = [
    "Solve step by step: A train leaves City A at 60 mph and another leaves City B (300 miles away) 1 hour later at 80 mph heading toward each other. How many hours after the first train leaves do they meet?",
    "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals and explain its time complexity.",
    "Return a valid JSON object representing a tool call to `search_docs` with arguments `query='CUDA graph capture'`, `limit=5`, `include_archived=false`.",
    "Explain why B-trees are preferred over binary search trees for on-disk database indexes in one concise paragraph.",
    "Compute the exact value of (17 * 23) + (19 * 14) - 87. Show brief arithmetic.",
    "You have 3 boxes labeled Apples, Oranges, and Mixed. All labels are wrong. You pick one fruit from Mixed and get an Apple. What is in each box?",
    "Write a short SQL query to find the top 3 customers by total order value in 2025 from tables `customers(id, name)` and `orders(id, customer_id, amount, created_at)`.",
    "Briefly compare TCP and UDP across ordering, reliability, and typical use cases.",
]


def load_weight_map(model_dir: Path) -> Dict[str, str]:
    return json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]


def load_layer_experts_fp32(
    model_dir: Path, wmap: Dict[str, str], layer: int, device: str = "cuda"
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize base checkpoint experts for layer `l` into FP32: (w13, w2, mlp_norm)."""
    pfx = f"model.llm.layers.{layer}."
    epfx = pfx + "mlp.experts."
    lut = torch.tensor(E2M1_VALS, dtype=torch.float32, device=device)

    with safe_open(model_dir / wmap[pfx + "mlp_norm.weight"], framework="pt", device=device) as f:
        mlp_norm = f.get_tensor(pfx + "mlp_norm.weight").float()

    mats = {}
    for wname in ("w13", "w2"):
        shard = model_dir / wmap[epfx + f"{wname}_weight"]
        with safe_open(shard, framework="pt", device=device) as f:
            codes = f.get_tensor(epfx + f"{wname}_weight")
            scales = f.get_tensor(epfx + f"{wname}_weight_scale")
            if codes.dtype == torch.uint8:
                amax = f.get_tensor(epfx + f"{wname}_weight_amax").float()
                den = f.get_tensor(epfx + f"{wname}_weight_outer_scale_denominator").float()
                fac = (amax / (den if den.numel() > 1 else den.expand_as(amax))).view(-1, 1, 1)
                lo = lut[(codes & 0xF).long()]
                hi = lut[((codes >> 4) & 0xF).long()]
                E, R, K2 = codes.shape
                vals = torch.stack([lo, hi], dim=-1).view(E, R, K2 * 2)
                w = (vals * scales.float().repeat_interleave(16, dim=-1)) * fac
            else:
                sc = torch.pow(2.0, scales.float() - 127.0).repeat_interleave(32, dim=-1)
                w = codes.float() * sc
        mats[wname] = w
    return mats["w13"], mats["w2"], mlp_norm


def fit_codebooks(model_dir: Path, wmap: Dict[str, str], out_path: Path, device: str = "cuda"):
    """Fit universal OQ3 [8] and scale-aware VQ2 [256, 4] codebooks across all 24 layers."""
    if out_path.exists():
        cb = load_file(str(out_path))
        print(f"[codebooks] Reusing cached {out_path}")
        return cb["oq3.codebook"], cb["vq2.codebook"]

    t0 = time.time()
    torch.manual_seed(42)
    blks = []
    # Sample 10,000 16-elem blocks from every layer (both w13 and w2) = 240,000 blocks (960K 4D vectors)
    for l in range(24):
        w13, w2, _ = load_layer_experts_fp32(model_dir, wmap, l, device=device)
        for w, n_samp in ((w13, 6000), (w2, 4000)):
            b = w.reshape(-1, 16)
            perm = torch.randint(0, b.shape[0], (n_samp,), device=device)
            blks.append(b[perm].clone())
        del w13, w2
        torch.cuda.empty_cache()

    B = torch.cat(blks, dim=0)  # [240000, 16]
    del blks
    print(f"[codebooks] Sampled {B.shape[0]} blocks across 24 layers in {time.time() - t0:.1f}s")

    # 1) Fit optimal symmetric 8-level OQ3 codebook
    cb3 = torch.tensor([-1.0, -0.589, -0.308, -0.100, 0.100, 0.308, 0.589, 1.0], device=device)
    s3 = B.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    for _ in range(16):
        mids = 0.5 * (cb3[:-1] + cb3[1:])
        q = torch.bucketize(B / s3, mids)
        c = cb3[q]
        s3 = ((B * c).sum(dim=-1, keepdim=True) / (c * c).sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-8)
        new_cb = cb3.clone()
        s3_exp = s3.expand_as(B)
        for k in range(4):
            mp = q == (7 - k)
            mn = q == k
            num = (B[mp] * s3_exp[mp]).sum() - (B[mn] * s3_exp[mn]).sum()
            den = s3_exp[mp].pow(2).sum() + s3_exp[mn].pow(2).sum()
            if den > 0:
                v = (num / den).item()
                new_cb[7 - k] = v
                new_cb[k] = -v
        cb3 = new_cb / new_cb[-1].abs().clamp(min=1e-8)
    sqnr3 = 10.0 * torch.log10(B.pow(2).sum() / (B - cb3[q] * s3).pow(2).sum()).item()
    print(f"[codebooks] OQ3 [8]: {[round(x, 4) for x in cb3.tolist()]} | SQNR = {sqnr3:.2f} dB")

    # 2) Fit scale-aware 256x4 VQ2 codebook (unit-RMS normalized + alternating block LS scale)
    s2 = B.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
    x4 = (B / s2).reshape(-1, 4)
    perm = torch.randperm(x4.shape[0], device=device)[:256]
    C = x4[perm].clone()
    for outer in range(8):
        x4 = (B / s2).reshape(-1, 4)
        for _ in range(8):
            c2 = C.pow(2).sum(dim=-1).unsqueeze(0)
            assign = torch.empty((x4.shape[0],), dtype=torch.long, device=device)
            for s0 in range(0, x4.shape[0], 262_144):
                s1 = min(x4.shape[0], s0 + 262_144)
                assign[s0:s1] = (c2 - 2.0 * (x4[s0:s1] @ C.T)).argmin(dim=-1)
            new_C = torch.zeros_like(C)
            cnt = torch.zeros(256, device=device)
            new_C.index_add_(0, assign, x4)
            cnt.index_add_(0, assign, torch.ones(x4.shape[0], device=device))
            C = torch.where((cnt < 1).unsqueeze(-1), C, new_C / cnt.clamp(min=1).unsqueeze(-1))
        C = C / C.pow(2).mean().sqrt().clamp(min=1e-8)
        for _ in range(2):
            x4 = (B / s2).reshape(-1, 4)
            c2 = C.pow(2).sum(dim=-1).unsqueeze(0)
            assign = torch.empty((x4.shape[0],), dtype=torch.long, device=device)
            for s0 in range(0, x4.shape[0], 262_144):
                s1 = min(x4.shape[0], s0 + 262_144)
                assign[s0:s1] = (c2 - 2.0 * (x4[s0:s1] @ C.T)).argmin(dim=-1)
            cblk = C[assign].view(-1, 16)
            s2 = ((B * cblk).sum(dim=-1, keepdim=True) / (cblk * cblk).sum(dim=-1, keepdim=True).clamp(min=1e-12)).clamp(min=1e-8)
    sqnr2 = 10.0 * torch.log10(B.pow(2).sum() / (B - C[assign].view(-1, 16) * s2).pow(2).sum()).item()
    print(f"[codebooks] VQ2 [256, 4]: SQNR = {sqnr2:.2f} dB (trained in {time.time() - t0:.1f}s)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"oq3.codebook": cb3.cpu().contiguous(), "vq2.codebook": C.cpu().contiguous()}, str(out_path))
    return cb3, C


def quantize_oq3_matrix(
    w: torch.Tensor, cb: torch.Tensor, col_weight: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantize [E, R, K] FP32 -> OQ3 packed u8 [E, R, K*3/8], e4m3 scales [E, R, K/16], factor [E]."""
    device = w.device
    E, R, K = w.shape
    cb = cb.to(device)
    mids = 0.5 * (cb[:-1] + cb[1:])
    shifts_lo = (torch.arange(16, device=device, dtype=torch.int32) * 2).view(1, 1, 1, 16)
    shifts_hi = torch.arange(32, device=device, dtype=torch.int32).view(1, 1, 1, 32)
    h2 = col_weight.view(1, 1, K // 16, 16).pow(2) if col_weight is not None else None

    packed_out = torch.empty((E, R, K * 3 // 8), dtype=torch.uint8, device="cpu")
    scales_out = torch.empty((E, R, K // 16), dtype=torch.float8_e4m3fn, device="cpu")
    factor_out = torch.empty((E,), dtype=torch.float32, device="cpu")
    err_sum, sig_sum = 0.0, 0.0

    for e0 in range(0, E, 16):
        e1 = min(E, e0 + 16)
        we = w[e0:e1].view(e1 - e0, R, K // 16, 16)
        blk_amax = we.abs().amax(dim=-1)
        exp_amax = blk_amax.amax(dim=(1, 2)).clamp(min=1e-12)
        # Keep max E4M3 scale <= 320 (headroom up to 448 for LS scale expansion)
        fe = (exp_amax / 320.0).to(torch.float32)
        factor_out[e0:e1] = fe.cpu()
        fe3 = fe.view(e1 - e0, 1, 1)

        # 3-point scale search + 3 alternating weighted-LS iterations
        best_err = torch.full((e1 - e0, R, K // 16), 1e30, device=device)
        best_q = torch.zeros((e1 - e0, R, K // 16, 16), dtype=torch.uint8, device=device)
        best_se = torch.zeros((e1 - e0, R, K // 16), dtype=torch.float8_e4m3fn, device=device)

        for alpha in (0.85, 1.0, 1.15):
            se = ((blk_amax * alpha) / fe3).clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
            sv = se.float() * fe3
            for it in range(3):
                inv_s = torch.where(sv > 1e-12, 1.0 / sv, torch.zeros_like(sv))
                q = torch.bucketize(we * inv_s.unsqueeze(-1), mids).to(torch.uint8)
                cval = cb[q.long()]
                if it < 2:
                    if h2 is not None:
                        num = (h2 * we * cval).sum(dim=-1)
                        den = (h2 * cval * cval).sum(dim=-1).clamp(min=1e-12)
                    else:
                        num = (we * cval).sum(dim=-1)
                        den = (cval * cval).sum(dim=-1).clamp(min=1e-12)
                    opt_s = (num / den).clamp(min=0.0)
                    se = (opt_s / fe3).clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
                    sv = se.float() * fe3
            diff2 = (we - cval * sv.unsqueeze(-1)).pow(2)
            err = (h2 * diff2).sum(dim=-1) if h2 is not None else diff2.sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_se = torch.where(better, se, best_se)
            best_q = torch.where(better.unsqueeze(-1), q, best_q)

        recon = cb[best_q.long()] * (best_se.float() * fe3).unsqueeze(-1)
        err_sum += (we - recon).pow(2).sum().item()
        sig_sum += we.pow(2).sum().item()

        q32 = best_q.view(e1 - e0, R, K // 32, 32).to(torch.int32)
        lo_bits = q32 & 3
        hi_bits = (q32 >> 2) & 1
        lo0 = (lo_bits[..., :16] << shifts_lo).sum(dim=-1).to(torch.uint32)
        lo1 = (lo_bits[..., 16:] << shifts_lo).sum(dim=-1).to(torch.uint32)
        hi = (hi_bits << shifts_hi).sum(dim=-1).to(torch.uint32)
        packed_u32 = torch.stack([lo0, lo1, hi], dim=-1).contiguous()
        packed_out[e0:e1] = packed_u32.view(torch.uint8).view(e1 - e0, R, K * 3 // 8).cpu()
        scales_out[e0:e1] = best_se.cpu()

    sqnr = 10.0 * np.log10(sig_sum / max(err_sum, 1e-20))
    return packed_out, scales_out, factor_out, float(sqnr)


def quantize_vq2_matrix(
    w: torch.Tensor, cb: torch.Tensor, col_weight: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Quantize [E, R, K] FP32 -> VQ2 codes u8 [E, R, K/4], e4m3 scales [E, R, K/16], factor [E]."""
    device = w.device
    E, R, K = w.shape
    cb = cb.to(device)
    cb_T = cb.T.contiguous()  # [4, 256]
    cb2_T = cb.pow(2).T.contiguous()  # [4, 256]
    cb_norm2 = cb.pow(2).sum(dim=-1).unsqueeze(0)  # [1, 256]

    h2_blk = col_weight.view(1, 1, K // 16, 16).pow(2) if col_weight is not None else None
    h2_4 = col_weight.view(1, 1, K // 4, 4).pow(2) if col_weight is not None else None

    codes_out = torch.empty((E, R, K // 4), dtype=torch.uint8, device="cpu")
    scales_out = torch.empty((E, R, K // 16), dtype=torch.float8_e4m3fn, device="cpu")
    factor_out = torch.empty((E,), dtype=torch.float32, device="cpu")
    err_sum, sig_sum = 0.0, 0.0

    for e0 in range(0, E, 4):
        e1 = min(E, e0 + 4)
        ec = e1 - e0
        we = w[e0:e1].view(ec, R, K // 16, 16)
        blk_rms = we.pow(2).mean(dim=-1).sqrt()
        exp_max_rms = blk_rms.amax(dim=(1, 2)).clamp(min=1e-12)
        # Keep typical E4M3 block scale well below 448 with headroom for outlier blocks
        fe = (exp_max_rms / 256.0).to(torch.float32)
        factor_out[e0:e1] = fe.cpu()
        fe3 = fe.view(ec, 1, 1)

        h2_e4 = h2_4.expand(ec, R, K // 4, 4).reshape(-1, 4) if h2_4 is not None else None

        best_err = torch.full((ec, R, K // 16), 1e30, device=device)
        best_idx = torch.zeros((ec, R, K // 4), dtype=torch.uint8, device=device)
        best_se = torch.zeros((ec, R, K // 16), dtype=torch.float8_e4m3fn, device=device)

        # 3-point scale search + 3 alternating weighted-LS iterations
        for alpha in (0.85, 1.0, 1.18):
            se = ((blk_rms * alpha) / fe3).clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
            sv = se.float() * fe3
            for it in range(3):
                inv_s = torch.where(sv > 1e-12, 1.0 / sv, torch.zeros_like(sv))
                x4 = (we * inv_s.unsqueeze(-1)).reshape(-1, 4)
                idx = torch.empty((x4.shape[0],), dtype=torch.uint8, device=device)
                for s0 in range(0, x4.shape[0], 1_048_576):
                    s1 = min(x4.shape[0], s0 + 1_048_576)
                    if h2_e4 is not None:
                        hw = h2_e4[s0:s1]
                        score = (hw @ cb2_T) - 2.0 * ((hw * x4[s0:s1]) @ cb_T)
                    else:
                        score = cb_norm2 - 2.0 * (x4[s0:s1] @ cb_T)
                    idx[s0:s1] = score.argmin(dim=-1).to(torch.uint8)
                cval = cb[idx.long()].view(ec, R, K // 16, 16)
                if it < 2:
                    if h2_blk is not None:
                        num = (h2_blk * we * cval).sum(dim=-1)
                        den = (h2_blk * cval * cval).sum(dim=-1).clamp(min=1e-12)
                    else:
                        num = (we * cval).sum(dim=-1)
                        den = (cval * cval).sum(dim=-1).clamp(min=1e-12)
                    opt_s = (num / den).clamp(min=0.0)
                    se = (opt_s / fe3).clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
                    sv = se.float() * fe3
            diff2 = (we - cval * sv.unsqueeze(-1)).pow(2)
            err = (h2_blk * diff2).sum(dim=-1) if h2_blk is not None else diff2.sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_se = torch.where(better, se, best_se)
            best_idx = torch.where(better.repeat_interleave(4, dim=-1), idx.view(ec, R, K // 4), best_idx)

        recon = cb[best_idx.long()].view(ec, R, K // 16, 16) * (best_se.float() * fe3).unsqueeze(-1)
        err_sum += (we - recon).pow(2).sum().item()
        sig_sum += we.pow(2).sum().item()
        codes_out[e0:e1] = best_idx.cpu()
        scales_out[e0:e1] = best_se.cpu()

    sqnr = 10.0 * np.log10(sig_sum / max(err_sum, 1e-20))
    return codes_out, scales_out, factor_out, float(sqnr)


def quantize_layers_subset(
    model_dir: Path,
    wmap: Dict[str, str],
    cb3: torch.Tensor,
    cb2: torch.Tensor,
    cache_dir: Path,
    layers: List[int],
    fmt: str,
):
    """Quantize specified layers to `fmt` ('vq2' or 'oq3') and cache per-layer safetensors."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stats_path = cache_dir / "layer_sqnr.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}

    t_all = time.time()
    for l in layers:
        out_p = cache_dir / f"l{l:02d}_{fmt}.safetensors"
        if out_p.exists() and f"{fmt}_w13_db" in stats.get(str(l), {}):
            continue
        t0 = time.time()
        w13, w2, mlp_norm = load_layer_experts_fp32(model_dir, wmap, l, device="cuda")
        w13_col = mlp_norm.abs().clamp(min=0.1)
        w13_col = (w13_col / w13_col.mean()).pow(0.5)
        epfx = f"model.llm.layers.{l}.mlp.experts."

        if fmt == "oq3":
            q13, s13, f13, sq13 = quantize_oq3_matrix(w13, cb3, w13_col)
            q2, s2, f2, sq2 = quantize_oq3_matrix(w2, cb3, None)
            cb_key, cb_val = "oq3.codebook", cb3.cpu().contiguous()
        else:
            q13, s13, f13, sq13 = quantize_vq2_matrix(w13, cb2, w13_col)
            q2, s2, f2, sq2 = quantize_vq2_matrix(w2, cb2, None)
            cb_key, cb_val = "vq2.codebook", cb2.cpu().contiguous()

        save_file({
            cb_key: cb_val,
            epfx + "w13_weight": q13,
            epfx + "w13_weight_scale": s13,
            epfx + "w13_weight_factor": f13,
            epfx + "w2_weight": q2,
            epfx + "w2_weight_scale": s2,
            epfx + "w2_weight_factor": f2,
        }, str(out_p))

        entry = stats.get(str(l), {})
        entry[f"{fmt}_w13_db"] = round(sq13, 3)
        entry[f"{fmt}_w2_db"] = round(sq2, 3)
        stats[str(l)] = entry
        stats_path.write_text(json.dumps(stats, indent=2))
        del w13, w2, mlp_norm
        torch.cuda.empty_cache()
        print(
            f"[quant] L{l:02d} {fmt.upper()} done in {time.time() - t0:.1f}s | "
            f"w13={sq13:.2f} dB, w2={sq2:.2f} dB",
            flush=True,
        )
    print(f"[quant] {len(layers)} {fmt.upper()} layers ready in {time.time() - t_all:.1f}s")
    return stats


def run_es_worker(
    model_dir: Path, es_weights: Path | None, loop_passes: int, quant_path: Path | None, reqs: List[dict]
) -> Tuple[dict, List[dict]]:
    cmd = [
        str(ES_BIN),
        "--model-dir", str(model_dir),
        "--loop-passes", str(loop_passes),
        "--dense-fp8", "--embed-cpu", "--experts-fp4", "4",
        "--kv-loopdelta", "--max-ctx", "2048", "--prefill-chunk", "1024",
    ]
    if es_weights is not None and es_weights.exists():
        cmd += ["--es-weights", str(es_weights)]
    if quant_path is not None:
        cmd += ["--experts-quant", str(quant_path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ready = json.loads(p.stdout.readline())
    if not ready.get("ok"):
        raise RuntimeError(f"squidling-es failed: {ready}\n{p.stderr.read()}")
    outs = []
    for r in reqs:
        p.stdin.write(json.dumps(r) + "\n")
        p.stdin.flush()
        outs.append(json.loads(p.stdout.readline()))
    p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
    p.stdin.flush()
    p.wait(timeout=20)
    return ready, outs


def measure_layer_sensitivity(
    model_dir: Path, es_weights: Path | None, loop_passes: int, cache_dir: Path, out_json: Path
) -> dict:
    """Measure exact per-layer KL (= delta NLL on teacher rollouts) for all 24 layers in VQ2."""
    if out_json.exists():
        data = json.loads(out_json.read_text())
        if len(data.get("vq2_delta_nll", {})) == 24:
            print(f"[sensitivity] Reusing cached {out_json}")
            return data

    # Step 1: Generate teacher rollouts from uncompressed RSI-v3 + measure baseline NLL
    print(f"[sensitivity] Generating teacher rollouts on uncompressed RSI-v3 ({loop_passes}P)...", flush=True)
    _, outs = run_es_worker(model_dir, es_weights, loop_passes, None, [{
        "cmd": "generate",
        "enable_thinking": False,
        "effort": "none",
        "temperature": 0.0,
        "max_tokens": 128,
        "prompts": CALIB_PROMPTS,
    }])
    rollouts = outs[0]["results"]
    items = [{"prompt": p, "content": r["content"]} for p, r in zip(CALIB_PROMPTS, rollouts)]
    score_req = {"cmd": "score_nll", "enable_thinking": False, "effort": "none", "items": items}
    _, base_out = run_es_worker(model_dir, es_weights, loop_passes, None, [score_req])
    base_nll = base_out[0]["mean_nll"]
    print(f"[sensitivity] Uncompressed RSI-v3 baseline mean_nll = {base_nll:.5f}", flush=True)

    # Step 2: Single-layer VQ2 sensitivity sweep across L0..L23
    vq2_delta = {}
    for l in range(24):
        p_vq2 = cache_dir / f"l{l:02d}_vq2.safetensors"
        t0 = time.time()
        _, o = run_es_worker(model_dir, es_weights, loop_passes, p_vq2, [score_req])
        nll = o[0]["mean_nll"]
        dnll = nll - base_nll
        vq2_delta[str(l)] = round(dnll, 6)
        tag = "LOOP" if 6 <= l < 18 else ("TOP" if l >= 20 else "BASE")
        print(f"  L{l:02d} [{tag:4s}] VQ2: nll={nll:.5f}  ΔNLL={dnll:+.5f}  ({time.time() - t0:.1f}s)", flush=True)

    ranked = sorted(range(24), key=lambda l: vq2_delta[str(l)], reverse=True)
    print("\n[sensitivity] Layer ranking (most sensitive to VQ2 first):")
    for rank, l in enumerate(ranked, 1):
        print(f"  #{rank:2d}  L{l:02d}  ΔNLL = {vq2_delta[str(l)]:+.5f}")

    # Step 3: Save sensitivity ranking (OQ3 probes run after top-8 OQ3 layers are quantized)
    res = {
        "loop_passes": loop_passes,
        "base_nll": base_nll,
        "vq2_delta_nll": vq2_delta,
        "ranked_layers": ranked,
        "calib_items": items,
    }
    out_json.write_text(json.dumps(res, indent=2))
    return res


def assemble_pack(
    name: str,
    layer_formats: Dict[int, str],
    cb_path: Path,
    cache_dir: Path,
    out_dir: Path,
    sensitivity: dict,
) -> Path:
    """Pack selected per-layer formats ('vq2' or 'oq3') into one self-contained .safetensors file."""
    cb = load_file(str(cb_path))
    tensors = {
        "vq2.codebook": cb["vq2.codebook"].contiguous(),
        "oq3.codebook": cb["oq3.codebook"].contiguous(),
    }
    n_vq2 = sum(1 for v in layer_formats.values() if v == "vq2")
    n_oq3 = sum(1 for v in layer_formats.values() if v == "oq3")
    for l in range(24):
        fmt = layer_formats[l]
        if fmt not in ("vq2", "oq3"):
            continue  # omit -> falls back to base NVFP4/MXFP8
        lt = load_file(str(cache_dir / f"l{l:02d}_{fmt}.safetensors"))
        for k, v in lt.items():
            if k.startswith("model.llm.layers."):
                tensors[k] = v.contiguous()

    out_path = out_dir / f"{name}.safetensors"
    meta = {
        "format": "squidling-experts-quant-v1",
        "profile": name,
        "vq2_layers": str(n_vq2),
        "oq3_layers": str(n_oq3),
        "layer_map": json.dumps({str(k): v for k, v in sorted(layer_formats.items())}),
    }
    t0 = time.time()
    save_file(tensors, str(out_path), metadata=meta)
    size_gb = out_path.stat().st_size / 1e9
    print(f"[pack] Saved {out_path.name}: {size_gb:.2f} GB ({n_vq2} VQ2 + {n_oq3} OQ3) in {time.time() - t0:.1f}s", flush=True)

    # Measure full-pack NLL delta on the exact teacher rollouts
    items = sensitivity["calib_items"]
    score_req = {"cmd": "score_nll", "enable_thinking": False, "effort": "none", "items": items}
    es_path = DEFAULT_ES if DEFAULT_ES.exists() else None
    ready, out = run_es_worker(DEFAULT_MODEL, es_path, sensitivity["loop_passes"], out_path, [score_req])
    nll = out[0]["mean_nll"]
    dnll = nll - sensitivity["base_nll"]
    print(
        f"[pack] {out_path.name} LIVE CHECK ({sensitivity['loop_passes']}P): "
        f"GPU = {ready['gpu_gb']:.2f} GB | mean_nll = {nll:.5f} (ΔNLL = {dnll:+.5f})",
        flush=True,
    )
    meta_json = out_dir / f"{name}.json"
    meta_json.write_text(json.dumps({
        "name": name,
        "path": str(out_path),
        "file_gb": round(size_gb, 3),
        "gpu_gb": round(ready["gpu_gb"], 3),
        "vq2_layers": n_vq2,
        "oq3_layers": n_oq3,
        "nvfp4_layers": 24 - n_vq2 - n_oq3,
        "avg_bpw": round((n_vq2 * 2.5 + n_oq3 * 3.5 + (24 - n_vq2 - n_oq3) * 4.5) / 24.0, 3),
        "base_nll": round(sensitivity["base_nll"], 5),
        "pack_nll": round(nll, 5),
        "delta_nll": round(dnll, 5),
        "layer_map": {str(k): v for k, v in sorted(layer_formats.items())},
    }, indent=2))
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--es-weights", type=Path, default=DEFAULT_ES)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--loop-passes", type=int, default=4)
    ap.add_argument("--profiles", type=str, default="oq26,oq28",
                    help="Comma-separated profiles to build: oq26, oq28, oq35")
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    profiles = [p.strip().lower() for p in args.profiles.split(",") if p.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "cache_layers"
    cb_path = args.out_dir / "codebooks.safetensors"
    sens_path = args.out_dir / "sensitivity.json"

    wmap = load_weight_map(args.model_dir)
    cb3, cb2 = fit_codebooks(args.model_dir, wmap, cb_path, device="cuda")

    # Phase 1: Quantize all 24 layers to VQ2 (7.64 GB on disk)
    quantize_layers_subset(args.model_dir, wmap, cb3, cb2, cache_dir, list(range(24)), "vq2")

    # Free PyTorch GPU memory before launching squidling-es sensitivity sweep
    del cb3, cb2
    torch.cuda.empty_cache()

    # Phase 2: Exact 24-layer sensitivity ranking on live 4P RSI-v3
    es_w = args.es_weights if args.es_weights and args.es_weights.exists() else None
    sens = measure_layer_sensitivity(args.model_dir, es_w, args.loop_passes, cache_dir, sens_path)
    ranked = sens["ranked_layers"]

    # Determine which layers need OQ3 cached
    need_oq3 = set()
    if "oq26" in profiles:
        need_oq3.update(ranked[:4])
    if "oq28" in profiles:
        need_oq3.update(ranked[:8])
    if "oq35" in profiles:
        need_oq3.update(range(24))

    if need_oq3:
        cb = load_file(str(cb_path))
        cb3_g, cb2_g = cb["oq3.codebook"].cuda(), cb["vq2.codebook"].cuda()
        quantize_layers_subset(args.model_dir, wmap, cb3_g, cb2_g, cache_dir, sorted(need_oq3), "oq3")
        del cb3_g, cb2_g
        torch.cuda.empty_cache()

    if "oq26" in profiles:
        map_26 = {l: ("oq3" if l in ranked[:4] else "vq2") for l in range(24)}
        assemble_pack("inkling2_oq26", map_26, cb_path, cache_dir, args.out_dir, sens)

    if "oq28" in profiles:
        map_28 = {l: ("oq3" if l in ranked[:8] else "vq2") for l in range(24)}
        assemble_pack("inkling2_oq28", map_28, cb_path, cache_dir, args.out_dir, sens)

    if "oq35" in profiles:
        map_35 = {l: "oq3" for l in range(24)}
        assemble_pack("inkling2_oq35", map_35, cb_path, cache_dir, args.out_dir, sens)

    if not args.keep_cache and cache_dir.exists():
        import shutil
        shutil.rmtree(cache_dir)
        print(f"[cleanup] Removed temporary {cache_dir}")


if __name__ == "__main__":
    main()
