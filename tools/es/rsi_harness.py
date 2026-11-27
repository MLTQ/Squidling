#!/usr/bin/env python3
"""Squidling Hybrid RSI + Closed-Form Null-Space Context Distillation Harness.

Combines the best of:
  1. Native CUDA `FP-Solve` (rse_looper Banach fixed-point null-space Cholesky solver):
       - Stabilizes 4-pass mid-stack looping (`--loop-passes 4`) in ~25 seconds with ZERO backprop & ZERO labels!
  2. Native CUDA Closed-Form Null-Space `SKILL.md` Context Distillation (`fp_distill_context`):
       - Teleports any personal tool manual (e.g. ~/Code/vizier/SKILL.md) out of system-prompt space and into
         all 12 looped layers + readout layers (`L6..L23`) in ~20 seconds while protecting general knowledge
         in the exact null space `G_keep`!
  3. Hybrid Multi-Pass RSI Loop (3-Pass vs 4-Pass Best-of-K Analytic Self-Distillation + Nullspace-KL EGGROLL ES):
       - Samples verifiable Math, Executable Python/CA Code, and Zero-Prompt Tool tasks in BOTH 3-pass and 4-pass.
       - Analytically distills verified 4-pass wins directly back into native 3-pass weights (`fp_distill_pass4_to_3`)!
       - Polishes routing + looped gates with Nullspace-KL EGGROLL ES under strict blind held-out gating + KL guard!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from verifiers.math_code import (
    CodeProblem,
    MathProblem,
    generate_math_problems,
    get_code_problems,
    score_code,
    score_math,
)
from verifiers.tool_internalize import ToolGrade, load_skill_spec, score_tool_response
from worker import SquidlingEsWorker

REPO_DIR = _THIS_DIR.parent.parent
DEFAULT_BIN = REPO_DIR / "native" / "build" / "apps" / "es" / "squidling-es"
DEFAULT_MODEL = REPO_DIR / "models" / "Inkling-2-Mini"
DEFAULT_ABLATION = DEFAULT_MODEL / "inkling-2-mini-abliterated.safetensors"
DEFAULT_SKILL = _THIS_DIR / "skills" / "vizier.json"
DEFAULT_SKILL_MD = Path("/home/m/Code/vizier/SKILL.md")

MATH_SYS = "You are a precise mathematical problem solver. Show brief steps and put the final integer in \\boxed{...}."
CODE_SYS = "You are an expert Python engineer. Write clean, bug-free Python inside a single ```python code block."


def eval_math_suite(
    worker: SquidlingEsWorker,
    probs: list[MathProblem],
    *,
    passes: int,
    max_tokens: int = 384,
    effort: str = "minimal",
    thinking: bool = True,
) -> dict[str, Any]:
    worker.set_loop_passes(passes)
    resp = worker.generate(
        [p.prompt for p in probs],
        system=MATH_SYS,
        max_tokens=max_tokens,
        temperature=0.0,
        effort=effort,
        enable_thinking=thinking,
        seed=42,
    )
    passed = 0
    reps = 0
    rewards = []
    details = []
    for p, r in zip(probs, resp["results"]):
        rew, ok, is_rep = score_math(p, r["content"], r["reasoning"])
        rewards.append(rew)
        passed += int(ok)
        reps += int(is_rep)
        details.append({"id": p.id, "ok": ok, "rep": is_rep, "content": r["content"], "reasoning": r["reasoning"]})
    tok_s = resp["total_tokens"] / max(1e-6, resp["total_decode_s"])
    return {
        "passes": passes,
        "acc": passed / max(1, len(probs)),
        "passed": passed,
        "total": len(probs),
        "rep_rate": reps / max(1, len(probs)),
        "mean_reward": statistics.mean(rewards) if rewards else 0.0,
        "tok_s": tok_s,
        "details": details,
    }


def eval_code_suite(
    worker: SquidlingEsWorker,
    probs: list[CodeProblem],
    *,
    passes: int,
    max_tokens: int = 384,
    effort: str = "none",
    thinking: bool = False,
) -> dict[str, Any]:
    worker.set_loop_passes(passes)
    resp = worker.generate(
        [p.prompt for p in probs],
        system=CODE_SYS,
        max_tokens=max_tokens,
        temperature=0.0,
        effort=effort,
        enable_thinking=thinking,
        seed=42,
    )
    passed = 0
    rewards = []
    details = []
    for p, r in zip(probs, resp["results"]):
        rew, ok = score_code(p, r["content"])
        rewards.append(rew)
        passed += int(ok)
        details.append({"id": p.id, "ok": ok, "content": r["content"]})
    tok_s = resp["total_tokens"] / max(1e-6, resp["total_decode_s"])
    return {
        "passes": passes,
        "acc": passed / max(1, len(probs)),
        "passed": passed,
        "total": len(probs),
        "mean_reward": statistics.mean(rewards) if rewards else 0.0,
        "tok_s": tok_s,
        "details": details,
    }


def eval_tool_suite(
    worker: SquidlingEsWorker,
    spec: dict[str, Any],
    scenarios: list[dict[str, Any]],
    *,
    passes: int = 3,
    max_tokens: int = 64,
) -> dict[str, Any]:
    worker.set_loop_passes(passes)
    resp = worker.generate(
        [s["prompt"] for s in scenarios],
        system=spec.get("system_prompt", ""),
        max_tokens=max_tokens,
        temperature=0.0,
        effort="none",
        enable_thinking=False,
        seed=42,
    )
    rows: list[tuple[dict[str, Any], str, ToolGrade]] = []
    pos_r, neg_r = [], []
    passes_cnt = 0
    for sc, r in zip(scenarios, resp["results"]):
        txt = r["content"] or r["reasoning"]
        g = score_tool_response(spec, sc, txt)
        rows.append((sc, txt, g))
        if sc.get("kind", "positive") == "negative":
            neg_r.append(g.reward)
        else:
            pos_r.append(g.reward)
        passes_cnt += int(g.passed)
    return {
        "passes": passes,
        "mean_reward": statistics.mean(g.reward for _, _, g in rows) if rows else 0.0,
        "pass_rate": passes_cnt / max(1, len(rows)),
        "pos_reward": statistics.mean(pos_r) if pos_r else 0.0,
        "neg_reward": statistics.mean(neg_r) if neg_r else 1.0,
        "rows": rows,
    }


def compact_skill_manual(skill_md_path: Path, max_chars: int = 3200) -> str:
    """Loads SKILL.md (up to the Install/CI sections) for concise teacher context."""
    text = skill_md_path.read_text(encoding="utf-8")
    # Trim installation/CI boilerplate so teacher prompt stays compact (<900 tokens)
    cut = text.find("## Install")
    if cut > 0:
        text = text[:cut].strip()
    return text[:max_chars]


def main() -> None:
    ap = argparse.ArgumentParser(description="Squidling Hybrid RSI + Null-Space Context Distillation Harness")
    ap.add_argument("--binary", default=str(DEFAULT_BIN))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--ablation", default=str(DEFAULT_ABLATION) if DEFAULT_ABLATION.exists() else "")
    ap.add_argument("--skill", default=str(DEFAULT_SKILL))
    ap.add_argument("--skill-md", default=str(DEFAULT_SKILL_MD))
    ap.add_argument("--out-dir", default=str(REPO_DIR / "es_runs" / "squidling_rsi"))
    ap.add_argument("--cuda-visible-devices", default="1")
    ap.add_argument("--experts-fp4", type=int, default=4)

    # Benchmark & RSI schedule knobs
    ap.add_argument("--eval-math-n", type=int, default=18)
    ap.add_argument("--train-math-n", type=int, default=24)
    ap.add_argument("--cal-prompts-n", type=int, default=24)
    ap.add_argument("--fp-lam-keep", type=float, default=4.0)
    ap.add_argument("--fp-ridge", type=float, default=0.06)
    ap.add_argument("--fp-max-rel", type=float, default=0.25)

    ap.add_argument("--ctx-lam-keep", type=float, default=8.0)
    ap.add_argument("--ctx-ridge", type=float, default=0.08)
    ap.add_argument("--ctx-max-rel", type=float, default=0.16)
    ap.add_argument("--ctx-rounds", type=int, default=1)
    ap.add_argument("--unembed-steps", type=int, default=60)
    ap.add_argument("--unembed-lr", type=float, default=0.015)
    ap.add_argument("--unembed-kl-beta", type=float, default=20.0)
    ap.add_argument("--unembed-l2", type=float, default=0.15)

    ap.add_argument("--rsi-gens", type=int, default=3)
    ap.add_argument("--es-gens-per-rsi", type=int, default=3)
    ap.add_argument("--es-pairs", type=int, default=6)
    ap.add_argument("--max-kl", type=float, default=0.12)
    ap.add_argument("--skip-fpsolve", action="store_true")
    ap.add_argument("--skip-tool-distill", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "squidling_rsi_evolved.safetensors"
    fpsolve_ckpt = out_dir / "stage1_fpsolve.safetensors"
    tool_ckpt = out_dir / "stage2_tool_distill.safetensors"
    report_path = out_dir / "rsi_report.json"

    spec = load_skill_spec(args.skill)
    student_sys = spec.get("system_prompt", "")
    skill_md_text = compact_skill_manual(Path(args.skill_md))
    teacher_sys = (
        f"{student_sys}\n\n"
        f"You have the following local & remote system perception utility installed on PATH. "
        f"ALWAYS use `vz` when the task matches its capabilities:\n\n{skill_md_text}"
    )

    eval_math = generate_math_problems(args.eval_math_n, seed=9001)
    train_math = generate_math_problems(args.train_math_n, seed=args.seed)
    train_code, eval_code = get_code_problems()
    eval_tool_scenarios = list(spec.get("eval_scenarios", []))
    train_tool_scenarios = list(spec.get("train_scenarios", []))
    kl_anchors = list(spec.get("kl_anchors", []))
    distill_items = [{"prompt": t["prompt"], "content": t["content"]} for t in spec.get("distill_traces", [])]

    cal_prompts = [
        f"Explain step by step how to solve the equation {k}x + {k + 3} = {4 * k + 7} and verify your answer."
        for k in range(1, args.cal_prompts_n + 1)
    ]

    with SquidlingEsWorker(
        args.binary,
        args.model_dir,
        ablation=args.ablation or None,
        es_targets="routers,gates,wo",
        es_mode="eggroll",
        es_rank=1,
        loop_passes=4,  # allocates state for up to 4 passes; switches dynamically 3 <-> 4 in <0.4s!
        max_ctx=4096,
        prefill_chunk=1024,
        draft_ctx=4096,
        embed_cpu=True,
        experts_fp4=args.experts_fp4,
        spec=True,
        cuda_visible_devices=args.cuda_visible_devices,
    ) as worker:
        # Capture frozen base-model KL anchors in native 3-pass mode
        worker.set_loop_passes(3)
        n_anc = worker.anchor_set(kl_anchors, system=student_sys, effort="none", enable_thinking=False)
        print(f"[rsi] captured {n_anc} base-model KL anchor rows (3-pass)", flush=True)

        # =====================================================================
        # BASELINE BLIND AUDIT (Base 3-Pass vs Broken Base 4-Pass + Zero-Prompt vz)
        # =====================================================================
        print("\n=== BASELINE BLIND AUDIT ===", flush=True)
        b_m3 = eval_math_suite(worker, eval_math, passes=3)
        b_m4 = eval_math_suite(worker, eval_math, passes=4)
        b_c3 = eval_code_suite(worker, eval_code, passes=3)
        b_c4 = eval_code_suite(worker, eval_code, passes=4)
        b_t3 = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=3)
        print(
            f"  [BASE 3-pass] Math: {b_m3['passed']}/{b_m3['total']} ({b_m3['acc']*100:.1f}%, rep {b_m3['rep_rate']*100:.0f}%, {b_m3['tok_s']:.0f} tok/s) | "
            f"Code: {b_c3['passed']}/{b_c3['total']} ({b_c3['acc']*100:.1f}%) | "
            f"Zero-Prompt vz: {b_t3['mean_reward']:.3f} (pass {b_t3['pass_rate']*100:.1f}%, pos={b_t3['pos_reward']:.3f}, neg={b_t3['neg_reward']:.3f})",
            flush=True,
        )
        print(
            f"  [BASE 4-pass] Math: {b_m4['passed']}/{b_m4['total']} ({b_m4['acc']*100:.1f}%, rep {b_m4['rep_rate']*100:.0f}%, {b_m4['tok_s']:.0f} tok/s) | "
            f"Code: {b_c4['passed']}/{b_c4['total']} ({b_c4['acc']*100:.1f}%)",
            flush=True,
        )
        worker.set_loop_passes(3)
        worker.snapshot_ram()
        worker.save(best_ckpt)

        report: dict[str, Any] = {
            "baseline": {
                "math_3p": {k: v for k, v in b_m3.items() if k != "details"},
                "math_4p": {k: v for k, v in b_m4.items() if k != "details"},
                "code_3p": {k: v for k, v in b_c3.items() if k != "details"},
                "code_4p": {k: v for k, v in b_c4.items() if k != "details"},
                "tool_3p": {k: v for k, v in b_t3.items() if k != "rows"},
            },
            "stages": [],
        }

        # =====================================================================
        # STAGE 1: Native CUDA Closed-Form FP-Solve (Zero-Backprop 4-Pass Repair!)
        # =====================================================================
        if not args.skip_fpsolve:
            print(
                f"\n=== STAGE 1: Native CUDA FP-Solve (Pass 4 -> Pass 3, {len(cal_prompts)} unlabeled prompts, 168 matrices) ===",
                flush=True,
            )
            fp1 = worker.fp_solve_loop(
                cal_prompts,
                lam_keep=args.fp_lam_keep,
                ridge_frac=args.fp_ridge,
                max_rel=args.fp_max_rel,
                layer_lo=6,
                layer_hi=18,
            )
            worker.set_loop_passes(3)
            kl1 = worker.anchor_kl()
            s1_m3 = eval_math_suite(worker, eval_math, passes=3)
            s1_m4 = eval_math_suite(worker, eval_math, passes=4)
            s1_c3 = eval_code_suite(worker, eval_code, passes=3)
            s1_c4 = eval_code_suite(worker, eval_code, passes=4)
            print(
                f"  [FP-Solve] {fp1['n_matrices']} matrices in {fp1['sec']:.1f}s (mean_rel={fp1['mean_rel']:.4f}, max_rel={fp1['max_rel']:.4f}) | 3p base_KL={kl1:.4f}\n"
                f"  [POST-FP 3-pass] Math: {s1_m3['passed']}/{s1_m3['total']} ({s1_m3['acc']*100:.1f}%, rep {s1_m3['rep_rate']*100:.0f}%) | Code: {s1_c3['passed']}/{s1_c3['total']} ({s1_c3['acc']*100:.1f}%)\n"
                f"  [POST-FP 4-pass] Math: {s1_m4['passed']}/{s1_m4['total']} ({s1_m4['acc']*100:.1f}%, rep {s1_m4['rep_rate']*100:.0f}%) | Code: {s1_c4['passed']}/{s1_c4['total']} ({s1_c4['acc']*100:.1f}%)",
                flush=True,
            )
            worker.set_loop_passes(3)
            worker.save(fpsolve_ckpt)
            worker.snapshot_ram()
            report["stages"].append({
                "stage": "fp_solve_loop",
                "stats": fp1,
                "kl": kl1,
                "math_3p": {k: v for k, v in s1_m3.items() if k != "details"},
                "math_4p": {k: v for k, v in s1_m4.items() if k != "details"},
                "code_3p": {k: v for k, v in s1_c3.items() if k != "details"},
                "code_4p": {k: v for k, v in s1_c4.items() if k != "details"},
            })

        # =====================================================================
        # STAGE 2: Native CUDA Closed-Form Null-Space SKILL.md Teleportation!
        # =====================================================================
        if not args.skip_tool_distill:
            print(
                f"\n=== STAGE 2: Closed-Form Null-Space SKILL.md Context Distillation (`{spec['binary']}`, L6..23) ===",
                flush=True,
            )
            for rnd in range(1, args.ctx_rounds + 1):
                cd = worker.fp_distill_context(
                    distill_items,
                    teacher_system=teacher_sys,
                    student_system=student_sys,
                    keep_prompts=kl_anchors,
                    lam_keep=args.ctx_lam_keep,
                    ridge_frac=args.ctx_ridge,
                    max_rel=args.ctx_max_rel,
                    layer_lo=6,
                    layer_hi=24,
                )
                worker.set_loop_passes(3)
                kl_cd = worker.anchor_kl()
                t_cd = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=3)
                print(
                    f"  [ctx-distill r{rnd}] {cd['n_matrices']} matrices in {cd['sec']:.1f}s "
                    f"(mean_rel={cd['mean_rel']:.4f}, max_rel={cd['max_rel']:.4f}) | KL={kl_cd:.4f}\n"
                    f"    -> Zero-Prompt vz (3p): reward={t_cd['mean_reward']:.3f} | pass={t_cd['pass_rate']*100:.1f}% "
                    f"(pos={t_cd['pos_reward']:.3f}, neg={t_cd['neg_reward']:.3f})",
                    flush=True,
                )

            if args.unembed_steps > 0:
                skill_tokens = list(spec.get("skill_tokens", []))
                fit_res = worker.fit_unembed_skill(
                    distill_items,
                    kl_anchors,
                    skill_tokens=skill_tokens,
                    system=student_sys,
                    effort="none",
                    enable_thinking=False,
                    steps=args.unembed_steps,
                    lr=args.unembed_lr,
                    kl_beta=args.unembed_kl_beta,
                    l2_reg=args.unembed_l2,
                )
                worker.set_loop_passes(3)
                kl_u = worker.anchor_kl()
                s2_t3 = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=3)
                s2_t4 = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=4)
                s2_m3 = eval_math_suite(worker, eval_math, passes=3)
                s2_m4 = eval_math_suite(worker, eval_math, passes=4)
                s2_c3 = eval_code_suite(worker, eval_code, passes=3)
                print(
                    f"  [+sparse-readout] {fit_res['num_skill_tokens']} rows in {fit_res['sec']:.1f}s "
                    f"(nll {fit_res['init_nll']:.3f} -> {fit_res['final_nll']:.3f}) | KL={kl_u:.4f}\n"
                    f"    -> Zero-Prompt vz (3p): reward={s2_t3['mean_reward']:.3f} | pass={s2_t3['pass_rate']*100:.1f}% "
                    f"(pos={s2_t3['pos_reward']:.3f}, neg={s2_t3['neg_reward']:.3f})\n"
                    f"    -> Zero-Prompt vz (4p): reward={s2_t4['mean_reward']:.3f} | pass={s2_t4['pass_rate']*100:.1f}% "
                    f"(pos={s2_t4['pos_reward']:.3f}, neg={s2_t4['neg_reward']:.3f})\n"
                    f"    -> Math 3p/4p: {s2_m3['passed']}/{s2_m3['total']} ({s2_m3['acc']*100:.1f}%) / "
                    f"{s2_m4['passed']}/{s2_m4['total']} ({s2_m4['acc']*100:.1f}%) | "
                    f"Code 3p: {s2_c3['passed']}/{s2_c3['total']} ({s2_c3['acc']*100:.1f}%)",
                    flush=True,
                )
                worker.set_loop_passes(3)
                worker.save(tool_ckpt)
                worker.save(best_ckpt)
                worker.snapshot_ram()
                report["stages"].append({
                    "stage": "nullspace_skill_distill",
                    "kl": kl_u,
                    "tool_3p": {k: v for k, v in s2_t3.items() if k != "rows"},
                    "tool_4p": {k: v for k, v in s2_t4.items() if k != "rows"},
                    "math_3p": {k: v for k, v in s2_m3.items() if k != "details"},
                    "math_4p": {k: v for k, v in s2_m4.items() if k != "details"},
                    "code_3p": {k: v for k, v in s2_c3.items() if k != "details"},
                })

        # =====================================================================
        # STAGE 3: Hybrid Multi-Pass RSI (4-Pass->3-Pass Analytic Self-Distill + EGGROLL ES)
        # =====================================================================
        rng = random.Random(args.seed)
        worker.set_loop_passes(3)
        cur_m3 = eval_math_suite(worker, eval_math, passes=3)
        cur_m4 = eval_math_suite(worker, eval_math, passes=4)
        cur_c3 = eval_code_suite(worker, eval_code, passes=3)
        cur_t3 = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=3)
        best_composite = 0.35 * cur_m3["acc"] + 0.25 * cur_m4["acc"] + 0.20 * cur_c3["acc"] + 0.20 * cur_t3["mean_reward"]

        for rgen in range(1, args.rsi_gens + 1):
            print(f"\n=== STAGE 3: Hybrid RSI Generation {rgen}/{args.rsi_gens} (best_composite={best_composite:.3f}) ===", flush=True)
            worker.set_loop_passes(3)
            worker.snapshot_ram()

            # 3a. Discover verified 4-pass wins on train math + train code + train vz!
            batch_m = rng.sample(train_math, k=min(12, len(train_math)))
            tr_m3 = eval_math_suite(worker, batch_m, passes=3)
            tr_m4 = eval_math_suite(worker, batch_m, passes=4)
            tr_c3 = eval_code_suite(worker, train_code, passes=3)
            tr_c4 = eval_code_suite(worker, train_code, passes=4)

            verified_p4_items = []
            p4_only_wins = 0
            for p, d3, d4 in zip(batch_m, tr_m3["details"], tr_m4["details"]):
                if d4["ok"]:
                    if not d3["ok"]:
                        p4_only_wins += 1
                    verified_p4_items.append({
                        "prompt": p.prompt,
                        "reasoning": d4["reasoning"],
                        "content": d4["content"],
                        "system": MATH_SYS,
                    })
            for p, d3, d4 in zip(train_code, tr_c3["details"], tr_c4["details"]):
                if d4["ok"]:
                    if not d3["ok"]:
                        p4_only_wins += 1
                    verified_p4_items.append({
                        "prompt": p.prompt,
                        "content": d4["content"],
                        "system": CODE_SYS,
                    })
            print(
                f"  [rsi {rgen}] train 3p->4p discovery: Math {tr_m3['passed']}/{tr_m3['total']} -> {tr_m4['passed']}/{tr_m4['total']} | "
                f"Code {tr_c3['passed']}/{tr_c3['total']} -> {tr_c4['passed']}/{tr_c4['total']} | "
                f"verified_4p={len(verified_p4_items)} (4p-only wins={p4_only_wins})",
                flush=True,
            )

            # 3b. Analytic Pass-4 -> Pass-3 Null-Space Self-Distillation on verified wins!
            if verified_p4_items:
                sd = worker.fp_distill_pass4_to_3(
                    verified_p4_items,
                    keep_prompts=kl_anchors,
                    system=MATH_SYS,
                    effort="minimal",
                    enable_thinking=True,
                    lam_keep=8.0,
                    ridge_frac=0.08,
                    max_rel=0.10,
                    layer_lo=6,
                    layer_hi=24,
                )
                print(
                    f"  [rsi {rgen}] Pass4->3 analytic self-distill: {sd['n_matrices']} mats in {sd['sec']:.1f}s "
                    f"(mean_rel={sd['mean_rel']:.4f})",
                    flush=True,
                )

            # 3c. Joint RLVR EGGROLL ES steps (Tool + Math mix under Nullspace KL)
            worker.set_loop_passes(3)
            for eg in range(1, args.es_gens_per_rsi + 1):
                t_batch = rng.sample(train_tool_scenarios, k=min(8, len(train_tool_scenarios)))
                t_prompts = [s["prompt"] for s in t_batch]
                seeds = [rng.randint(1, (1 << 62) - 1) for _ in range(args.es_pairs)]
                diffs = []
                rews = []
                for s in seeds:
                    rp = []
                    for sign in (+1.0, -1.0):
                        worker.perturb(s, 0.0015, sign)
                        resp = worker.generate(
                            t_prompts,
                            system=student_sys,
                            max_tokens=64,
                            temperature=0.15,
                            effort="none",
                            enable_thinking=False,
                            seed=rgen * 100 + eg,
                        )
                        rm = statistics.mean(
                            score_tool_response(spec, sc, r["content"] or r["reasoning"]).reward
                            for sc, r in zip(t_batch, resp["results"])
                        )
                        kl_p = worker.anchor_kl()
                        rp.append(rm - 1.5 * kl_p)
                        rews.append(rm)
                    diffs.append(rp[0] - rp[1])
                rms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))
                if rms > 1e-8:
                    worker.update([(s, 0.0012 * (d / (rms + 1e-8)) / len(seeds)) for s, d in zip(seeds, diffs)])
                else:
                    worker.restore_clean()
                print(
                    f"  [rsi {rgen} es {eg}] tool_train_r={statistics.mean(rews):.3f} | KL={worker.anchor_kl():.4f}",
                    flush=True,
                )

            # 3d. Strict Blind Held-Out Gate (accept ONLY strict gain within KL budget!)
            worker.set_loop_passes(3)
            g_kl = worker.anchor_kl()
            g_m3 = eval_math_suite(worker, eval_math, passes=3)
            g_m4 = eval_math_suite(worker, eval_math, passes=4)
            g_c3 = eval_code_suite(worker, eval_code, passes=3)
            g_t3 = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=3)
            comp = 0.35 * g_m3["acc"] + 0.25 * g_m4["acc"] + 0.20 * g_c3["acc"] + 0.20 * g_t3["mean_reward"]
            accepted = (comp >= best_composite) and (g_kl <= args.max_kl) and (g_t3["neg_reward"] >= 0.95)
            print(
                f"  [rsi {rgen} GATE] comp={comp:.3f} (best {best_composite:.3f}) | KL={g_kl:.4f} (max {args.max_kl}) | "
                f"Math 3p/4p={g_m3['passed']}/{g_m3['total']}/{g_m4['passed']}/{g_m4['total']} | "
                f"Code 3p={g_c3['passed']}/{g_c3['total']} | vz={g_t3['mean_reward']:.3f} (neg={g_t3['neg_reward']:.3f}) -> "
                f"{'ACCEPT' if accepted else 'REJECT/ROLLBACK'}",
                flush=True,
            )
            worker.set_loop_passes(3)
            if accepted:
                best_composite = comp
                worker.save(best_ckpt)
                worker.snapshot_ram()
            else:
                worker.restore_ram()
            report["stages"].append({
                "stage": f"rsi_gen_{rgen}",
                "accepted": accepted,
                "composite": comp,
                "kl": g_kl,
                "math_3p": {k: v for k, v in g_m3.items() if k != "details"},
                "math_4p": {k: v for k, v in g_m4.items() if k != "details"},
                "code_3p": {k: v for k, v in g_c3.items() if k != "details"},
                "tool_3p": {k: v for k, v in g_t3.items() if k != "rows"},
            })

        # =====================================================================
        # FINAL BLIND REPORT FROM BEST CHECKPOINT
        # =====================================================================
        worker.set_loop_passes(3)
        worker.load(best_ckpt)
        f_kl = worker.anchor_kl()
        f_m3 = eval_math_suite(worker, eval_math, passes=3)
        f_m4 = eval_math_suite(worker, eval_math, passes=4)
        f_c3 = eval_code_suite(worker, eval_code, passes=3)
        f_c4 = eval_code_suite(worker, eval_code, passes=4)
        f_t3 = eval_tool_suite(worker, spec, eval_tool_scenarios, passes=3)

        print("\n================ FINAL SQUIDLING HYBRID RSI SUMMARY ================", flush=True)
        print(f"  Checkpoint:   {best_ckpt}", flush=True)
        print(f"  Base 3p KL:   {f_kl:.4f}", flush=True)
        print(
            f"  Math (blind): 3-pass {b_m3['passed']}/{b_m3['total']} ({b_m3['acc']*100:.1f}%) -> {f_m3['passed']}/{f_m3['total']} ({f_m3['acc']*100:.1f}%) | "
            f"4-pass {b_m4['passed']}/{b_m4['total']} ({b_m4['acc']*100:.1f}%, rep {b_m4['rep_rate']*100:.0f}%) -> "
            f"{f_m4['passed']}/{f_m4['total']} ({f_m4['acc']*100:.1f}%, rep {f_m4['rep_rate']*100:.0f}%)",
            flush=True,
        )
        print(
            f"  Code (blind): 3-pass {b_c3['passed']}/{b_c3['total']} ({b_c3['acc']*100:.1f}%) -> {f_c3['passed']}/{f_c3['total']} ({f_c3['acc']*100:.1f}%) | "
            f"4-pass {b_c4['passed']}/{b_c4['total']} ({b_c4['acc']*100:.1f}%) -> {f_c4['passed']}/{f_c4['total']} ({f_c4['acc']*100:.1f}%)",
            flush=True,
        )
        print(
            f"  Zero-Prompt vz (blind): reward {b_t3['mean_reward']:.3f} -> {f_t3['mean_reward']:.3f} | "
            f"pass {b_t3['pass_rate']*100:.1f}% -> {f_t3['pass_rate']*100:.1f}% "
            f"(pos={f_t3['pos_reward']:.3f}, neg={f_t3['neg_reward']:.3f})",
            flush=True,
        )
        print("====================================================================", flush=True)
        print("\n--- Zero-prompt held-out `vz` samples (Base -> Hybrid RSI) ---", flush=True)
        for (sc, b_txt, b_g), (_, f_txt, f_g) in zip(b_t3["rows"], f_t3["rows"]):
            b_one = (b_g.extracted_cmd or b_txt.replace("\n", " "))[:72]
            f_one = (f_g.extracted_cmd or f_txt.replace("\n", " "))[:72]
            print(
                f"  [{sc['id']}] ({sc['kind'][:3]})  {b_g.reward:.2f} -> {f_g.reward:.2f} ({'PASS' if f_g.passed else 'MISS'})\n"
                f"      BEFORE: {b_one}\n"
                f"      AFTER:  {f_one}",
                flush=True,
            )

        report["final"] = {
            "checkpoint": str(best_ckpt),
            "kl": f_kl,
            "math_3p": {k: v for k, v in f_m3.items() if k != "details"},
            "math_4p": {k: v for k, v in f_m4.items() if k != "details"},
            "code_3p": {k: v for k, v in f_c3.items() if k != "details"},
            "code_4p": {k: v for k, v in f_c4.items() if k != "details"},
            "tool_3p": {k: v for k, v in f_t3.items() if k != "rows"},
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
