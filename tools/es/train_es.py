#!/usr/bin/env python3
"""Squidling-ES: Inference-Only Evolution Strategies (+ EGGROLL) Continual Learner.

Implements:
  1. Continual Tool Internalization (`--task tool --skill tools/es/skills/vizier.json`):
       - Stage 1: Context-Distillation ES via exact forward-pass `score_nll` (zero tool manual in prompt!)
                  breaks the cold-start barrier and installs tool syntax/flags into weights in minutes.
       - Stage 2: Pure RLVR ES (`generate` + deterministic CLI verifier, zero tool manual in prompt!)
                  sharpens instinctive tool selection, flag accuracy, and negative-prompt discipline.
       - Built-in Base-Model KL Anchor Guard (`--max-kl`): prevents catastrophic forgetting!
  2. Countdown RLVR Benchmark (`--task countdown`) from arXiv:2509.24372.

Outputs portable `.safetensors` overlays loadable directly via `ingine-serve --es-weights FILE.safetensors`.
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

# Allow running directly as `python tools/es/train_es.py`
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from verifiers.countdown import generate_countdown_dataset, score_countdown
from verifiers.tool_internalize import ToolGrade, load_skill_spec, score_tool_response
from worker import SquidlingEsWorker

REPO_DIR = _THIS_DIR.parent.parent
DEFAULT_BIN = REPO_DIR / "native" / "build" / "apps" / "es" / "squidling-es"
DEFAULT_MODEL = REPO_DIR / "models" / "Inkling-2-Mini"
DEFAULT_ABLATION = DEFAULT_MODEL / "inkling-2-mini-abliterated.safetensors"


def evaluate_tool_suite(
    worker: SquidlingEsWorker,
    spec: dict[str, Any],
    scenarios: list[dict[str, Any]],
    *,
    max_tokens: int,
    effort: str,
    enable_thinking: bool,
) -> tuple[float, float, float, float, list[tuple[dict[str, Any], str, ToolGrade]]]:
    prompts = [s["prompt"] for s in scenarios]
    resp = worker.generate(
        prompts,
        system=spec.get("system_prompt", ""),
        max_tokens=max_tokens,
        temperature=0.0,
        effort=effort,
        enable_thinking=enable_thinking,
        seed=100,
    )
    rows: list[tuple[dict[str, Any], str, ToolGrade]] = []
    pos_scores, neg_scores = [], []
    passes = 0
    for sc, res in zip(scenarios, resp["results"]):
        content = res["content"] or res["reasoning"]
        g = score_tool_response(spec, sc, content)
        rows.append((sc, content, g))
        if sc.get("kind", "positive") == "negative":
            neg_scores.append(g.reward)
        else:
            pos_scores.append(g.reward)
        if g.passed:
            passes += 1
    mean_r = statistics.mean(g.reward for _, _, g in rows) if rows else 0.0
    pass_rate = passes / max(1, len(rows))
    pos_r = statistics.mean(pos_scores) if pos_scores else 0.0
    neg_r = statistics.mean(neg_scores) if neg_scores else 1.0
    return mean_r, pass_rate, pos_r, neg_r, rows


def run_tool_internalization(args: argparse.Namespace, worker: SquidlingEsWorker) -> None:
    spec = load_skill_spec(args.skill)
    replay_specs = [load_skill_spec(p) for p in (args.replay or [])]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_ckpt = out_dir / "last_safe.safetensors"
    best_ckpt = out_dir / f"{spec['name']}_evolved.safetensors"
    log_path = out_dir / "train_log.jsonl"

    sys_prompt = spec.get("system_prompt", "")
    distill_items = [
        {"prompt": t["prompt"], "content": t["content"], "system": sys_prompt}
        for t in spec.get("distill_traces", [])
    ]
    for rs in replay_specs:
        rsys = rs.get("system_prompt", "")
        for t in rs.get("distill_traces", []):
            distill_items.append({"prompt": t["prompt"], "content": t["content"], "system": rsys})

    train_scenarios = list(spec.get("train_scenarios", []))
    for rs in replay_specs:
        train_scenarios.extend(rs.get("train_scenarios", []))
    eval_scenarios = list(spec.get("eval_scenarios", []))

    # 1. Capture base-model KL anchors BEFORE any updates!
    anchors = spec.get("kl_anchors", [])
    n_anchor_rows = worker.anchor_set(anchors, system=sys_prompt, effort="none", enable_thinking=False)
    print(f"[es] captured {n_anchor_rows} base-model KL anchor rows across {len(anchors)} general prompts", flush=True)

    # 2. Baseline evaluation (zero-prompt!)
    base_nll = worker.score_nll(distill_items, system=sys_prompt, effort="none", enable_thinking=False)["mean_nll"]
    base_r, base_pass, base_pos, base_neg, base_rows = evaluate_tool_suite(
        worker, spec, eval_scenarios, max_tokens=args.max_tokens, effort=args.effort, enable_thinking=args.thinking
    )
    print(
        f"\n=== BASELINE (zero-prompt, before learning `{spec['binary']}`) ===\n"
        f"  distill_nll={base_nll:.4f} | heldout_reward={base_r:.3f} | heldout_pass={base_pass*100:.1f}% "
        f"(pos={base_pos:.3f}, neg={base_neg:.3f}) | base_KL=0.0000",
        flush=True,
    )
    worker.snapshot_ram()
    worker.save(best_ckpt)
    best_eval_reward = base_r
    best_eval_nll = base_nll

    rng = random.Random(args.seed)
    lr_distill = args.distill_lr
    lr_rlvr = args.lr

    def log_event(ev: dict[str, Any]) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    log_event({
        "phase": "baseline",
        "gen": 0,
        "distill_nll": base_nll,
        "eval_reward": base_r,
        "eval_pass": base_pass,
        "eval_pos": base_pos,
        "eval_neg": base_neg,
        "kl": 0.0,
    })

    # =========================================================================
    # STAGE 1A: Zero-Backprop Sparse Unembed Skill-Row Alignment (sub-second!)
    # =========================================================================
    cur_nll = base_nll
    if args.unembed_steps > 0 and distill_items:
        print(
            f"\n=== STAGE 1A: Sparse Unembed Skill-Row Alignment "
            f"(steps={args.unembed_steps}, lr={args.unembed_lr}, kl_beta={args.unembed_kl_beta}, l2={args.unembed_l2}) ===",
            flush=True,
        )
        # Auto-derive the exact tool-surface token strings (never touches digits, punctuation, bash, hostnames!)
        skill_tokens = list(spec.get("skill_tokens", []))
        if not skill_tokens:
            b = spec.get("binary", "")
            if b:
                skill_tokens.extend([b, f" {b}"])
            for sub in spec.get("valid_subcommands", []):
                if sub:
                    skill_tokens.append(f" {sub}")
            for fl in spec.get("valid_flags", []):
                if fl and fl not in ("-h", "--help", "-V", "--version"):
                    skill_tokens.append(f" {fl}")
        fit_res = worker.fit_unembed_skill(
            distill_items,
            anchors,
            skill_tokens=skill_tokens,
            system=sys_prompt,
            effort="none",
            enable_thinking=False,
            steps=args.unembed_steps,
            lr=args.unembed_lr,
            kl_beta=args.unembed_kl_beta,
            l2_reg=args.unembed_l2,
        )
        kl = worker.anchor_kl()
        cur_nll = fit_res["final_nll"]
        er, ep, epos, eneg, _ = evaluate_tool_suite(
            worker, spec, eval_scenarios, max_tokens=args.max_tokens, effort=args.effort, enable_thinking=args.thinking
        )
        print(
            f"  [unembed] {fit_res['num_skill_tokens']} skill rows ({fit_res['num_train_positions']} train pos, "
            f"{fit_res['num_anchor_positions']} anchor pos) in {fit_res['sec']:.1f}s\n"
            f"  [unembed] nll: {fit_res['init_nll']:.4f} -> {fit_res['final_nll']:.4f} | "
            f"anchor_KL={kl:.4f} (opt {fit_res['final_anchor_kl']:.4f}) | dW_L2={fit_res['delta_l2']:.3f}\n"
            f"    -> HELDOUT EVAL (zero-prompt): reward={er:.3f} | pass={ep*100:.1f}% "
            f"(pos={epos:.3f}, neg={eneg:.3f}) | KL={kl:.4f}",
            flush=True,
        )
        worker.snapshot_ram()
        if (er > best_eval_reward or (er == best_eval_reward and cur_nll < best_eval_nll)) and kl <= args.max_kl:
            best_eval_reward = er
            best_eval_nll = cur_nll
            worker.save(best_ckpt)
        log_event({
            "phase": "unembed",
            "gen": 0,
            "init_nll": fit_res["init_nll"],
            "final_nll": fit_res["final_nll"],
            "eval_reward": er,
            "eval_pass": ep,
            "eval_pos": epos,
            "eval_neg": eneg,
            "kl": kl,
            "sec": fit_res["sec"],
        })

    # =========================================================================
    # STAGE 1B: Context-Distillation ES via exact forward-pass score_nll
    # =========================================================================
    if args.distill_gens > 0 and distill_items:
        print(
            f"\n=== STAGE 1B: Context-Distillation ES ({args.distill_gens} gens, "
            f"{args.distill_pairs} antithetic pairs, sigma={args.distill_sigma}, lr={lr_distill}) ===",
            flush=True,
        )
        for gen in range(1, args.distill_gens + 1):
            t0 = time.perf_counter()
            # Optional minibatch of distillation items for speed
            batch = (
                rng.sample(distill_items, k=min(args.distill_batch, len(distill_items)))
                if args.distill_batch < len(distill_items)
                else distill_items
            )
            seeds = [rng.randint(1, (1 << 62) - 1) for _ in range(args.distill_pairs)]
            diffs: list[float] = []
            pair_nlls: list[float] = []
            for s in seeds:
                worker.perturb(s, args.distill_sigma, +1.0)
                nll_pos = worker.score_nll(batch, system=sys_prompt, effort="none", enable_thinking=False)["mean_nll"]
                kl_pos = worker.anchor_kl() if args.kl_beta > 0.0 else 0.0
                worker.perturb(s, args.distill_sigma, -1.0)
                nll_neg = worker.score_nll(batch, system=sys_prompt, effort="none", enable_thinking=False)["mean_nll"]
                kl_neg = worker.anchor_kl() if args.kl_beta > 0.0 else 0.0
                # Nullspace-projected ES reward: R = -NLL - kl_beta * KL_anchor
                r_pos = -nll_pos - args.kl_beta * kl_pos
                r_neg = -nll_neg - args.kl_beta * kl_neg
                diffs.append(r_pos - r_neg)
                pair_nlls.extend([nll_pos, nll_neg])

            # Z-normalize antithetic reward differences (robust to scale shifts across generations)
            rms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs))) + 1e-8
            updates = [(s, lr_distill * (d / rms) / len(seeds)) for s, d in zip(seeds, diffs)]
            delta_l2, upd_ms = worker.update(updates)
            new_nll = worker.score_nll(distill_items, system=sys_prompt, effort="none", enable_thinking=False)["mean_nll"]
            kl = worker.anchor_kl()
            dt = time.perf_counter() - t0

            rolled_back = False
            if kl > args.max_kl:
                worker.restore_ram()
                lr_distill *= 0.5
                rolled_back = True
                print(
                    f"  [distill gen {gen:02d}] KL={kl:.4f} > max_kl={args.max_kl:.4f} -> ROLLBACK & lr={lr_distill:.2e}",
                    flush=True,
                )
            else:
                cur_nll = new_nll
                worker.snapshot_ram()
                print(
                    f"  [distill gen {gen:02d}] nll={new_nll:.4f} (base {base_nll:.4f}) | "
                    f"KL={kl:.4f} | dW_L2={delta_l2:.4f} | {dt:.1f}s",
                    flush=True,
                )

            ev: dict[str, Any] = {
                "phase": "distill",
                "gen": gen,
                "distill_nll": new_nll,
                "kl": kl,
                "delta_l2": delta_l2,
                "lr": lr_distill,
                "rolled_back": rolled_back,
                "sec": dt,
            }
            if gen % args.eval_every == 0 or gen == args.distill_gens:
                er, ep, epos, eneg, _ = evaluate_tool_suite(
                    worker, spec, eval_scenarios, max_tokens=args.max_tokens, effort=args.effort, enable_thinking=args.thinking
                )
                print(
                    f"    -> HELDOUT EVAL (zero-prompt): reward={er:.3f} | pass={ep*100:.1f}% "
                    f"(pos={epos:.3f}, neg={eneg:.3f}) | KL={kl:.4f}",
                    flush=True,
                )
                ev.update({"eval_reward": er, "eval_pass": ep, "eval_pos": epos, "eval_neg": eneg})
                if (er > best_eval_reward or (er == best_eval_reward and cur_nll < best_eval_nll)) and kl <= args.max_kl:
                    best_eval_reward = er
                    best_eval_nll = cur_nll
                    worker.save(best_ckpt)
            log_event(ev)

    # =========================================================================
    # STAGE 2: Pure RLVR Refinement ES (generate + deterministic verifier)
    # =========================================================================
    if args.rlvr_gens > 0 and train_scenarios:
        print(
            f"\n=== STAGE 2: Pure RLVR ES ({args.rlvr_gens} gens, "
            f"{args.pairs} antithetic pairs, batch={args.batch_size}, sigma={args.sigma}, lr={lr_rlvr}) ===",
            flush=True,
        )
        for gen in range(1, args.rlvr_gens + 1):
            t0 = time.perf_counter()
            batch = (
                rng.sample(train_scenarios, k=min(args.batch_size, len(train_scenarios)))
                if args.batch_size < len(train_scenarios)
                else train_scenarios
            )
            prompts = [s["prompt"] for s in batch]
            seeds = [rng.randint(1, (1 << 62) - 1) for _ in range(args.pairs)]

            diffs = []
            all_rewards = []
            tot_tokens = 0
            tot_dec_s = 0.0

            for s in seeds:
                r_pair = []
                for sign in (+1.0, -1.0):
                    worker.perturb(s, args.sigma, sign)
                    resp = worker.generate(
                        prompts,
                        system=sys_prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.rlvr_temp,
                        effort=args.effort,
                        enable_thinking=args.thinking,
                        seed=gen * 1000 + 7,
                    )
                    tot_tokens += resp["total_tokens"]
                    tot_dec_s += resp["total_decode_s"]
                    sc_rewards = []
                    for sc, res in zip(batch, resp["results"]):
                        txt = res["content"] or res["reasoning"]
                        sc_rewards.append(score_tool_response(spec, sc, txt).reward)
                    r_mean = statistics.mean(sc_rewards)
                    if args.kl_beta > 0.0:
                        r_mean -= 0.25 * args.kl_beta * worker.anchor_kl()
                    r_pair.append(r_mean)
                    all_rewards.append(r_mean)
                diffs.append(r_pair[0] - r_pair[1])

            rms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))
            tok_s = tot_tokens / max(1e-6, tot_dec_s)
            if rms < 1e-8:
                worker.restore_clean()
                delta_l2 = 0.0
                kl = worker.anchor_kl()
                dt = time.perf_counter() - t0
                print(
                    f"  [rlvr gen {gen:02d}] train_r={statistics.mean(all_rewards):.3f} | "
                    f"zero_grad (all tied) | KL={kl:.4f} | {tok_s:.0f} tok/s | {dt:.1f}s",
                    flush=True,
                )
            else:
                updates = [(s, lr_rlvr * (d / (rms + 1e-8)) / len(seeds)) for s, d in zip(seeds, diffs)]
                delta_l2, _ = worker.update(updates)
                kl = worker.anchor_kl()
                dt = time.perf_counter() - t0
                if kl > args.max_kl:
                    worker.restore_ram()
                    lr_rlvr *= 0.5
                    print(
                        f"  [rlvr gen {gen:02d}] KL={kl:.4f} > max_kl={args.max_kl:.4f} -> ROLLBACK & lr={lr_rlvr:.2e}",
                        flush=True,
                    )
                else:
                    worker.snapshot_ram()
                    print(
                        f"  [rlvr gen {gen:02d}] train_r={statistics.mean(all_rewards):.3f} "
                        f"(max {max(all_rewards):.3f}) | KL={kl:.4f} | dW_L2={delta_l2:.4f} | "
                        f"{tok_s:.0f} tok/s | {dt:.1f}s",
                        flush=True,
                    )

            ev = {
                "phase": "rlvr",
                "gen": gen,
                "train_reward": statistics.mean(all_rewards),
                "kl": kl,
                "delta_l2": delta_l2,
                "tok_s": tok_s,
                "sec": dt,
            }
            if gen % args.eval_every == 0 or gen == args.rlvr_gens:
                er, ep, epos, eneg, _ = evaluate_tool_suite(
                    worker, spec, eval_scenarios, max_tokens=args.max_tokens, effort=args.effort, enable_thinking=args.thinking
                )
                print(
                    f"    -> HELDOUT EVAL (zero-prompt): reward={er:.3f} | pass={ep*100:.1f}% "
                    f"(pos={epos:.3f}, neg={eneg:.3f}) | KL={kl:.4f}",
                    flush=True,
                )
                ev.update({"eval_reward": er, "eval_pass": ep, "eval_pos": epos, "eval_neg": eneg})
                if (er > best_eval_reward or (er == best_eval_reward and cur_nll < best_eval_nll)) and kl <= args.max_kl:
                    best_eval_reward = er
                    best_eval_nll = cur_nll
                    worker.save(best_ckpt)
            log_event(ev)

    # =========================================================================
    # FINAL SIDE-BY-SIDE HELD-OUT REPORT (BEST CHECKPOINT)
    # =========================================================================
    worker.load(best_ckpt)
    final_kl = worker.anchor_kl()
    fin_r, fin_pass, fin_pos, fin_neg, fin_rows = evaluate_tool_suite(
        worker, spec, eval_scenarios, max_tokens=args.max_tokens, effort=args.effort, enable_thinking=args.thinking
    )
    print(
        f"\n================ FINAL HELD-OUT SUMMARY (ZERO-PROMPT `{spec['binary']}`) ================\n"
        f"  Checkpoint:   {best_ckpt}\n"
        f"  Reward:       {base_r:.3f} -> {fin_r:.3f}  (delta {fin_r - base_r:+.3f})\n"
        f"  Pass Rate:    {base_pass*100:.1f}% -> {fin_pass*100:.1f}%  (pos={fin_pos:.3f}, neg={fin_neg:.3f})\n"
        f"  Base KL:      {final_kl:.4f}  (limit {args.max_kl:.4f})\n"
        f"=========================================================================",
        flush=True,
    )
    print("\n--- Side-by-side held-out zero-prompt samples (Before -> After) ---", flush=True)
    for (sc, b_txt, b_g), (_, f_txt, f_g) in zip(base_rows, fin_rows):
        b_one = (b_g.extracted_cmd or b_txt.replace("\n", " "))[:72]
        f_one = (f_g.extracted_cmd or f_txt.replace("\n", " "))[:72]
        print(
            f"  [{sc['id']}] ({sc['kind'][:3]})  {b_g.reward:.2f} -> {f_g.reward:.2f} "
            f"({'PASS' if f_g.passed else 'MISS'})\n"
            f"      BEFORE: {b_one}\n"
            f"      AFTER:  {f_one}",
            flush=True,
        )


def run_countdown(args: argparse.Namespace, worker: SquidlingEsWorker) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "countdown_evolved.safetensors"
    safe_ckpt = out_dir / "last_safe.safetensors"

    train_probs = generate_countdown_dataset(64, seed=args.seed)
    eval_probs = generate_countdown_dataset(16, seed=args.seed + 9999)
    sys_prompt = "You are a concise math solver. Solve the Countdown puzzle and place only the final expression in <answer>...</answer>."

    anchors = [
        "Explain how a hash map handles collisions.",
        "Write a Python function to reverse a linked list.",
        "What is the capital of France?",
        "Explain TCP congestion control briefly.",
    ]
    worker.anchor_set(anchors, system="", effort="none", enable_thinking=False)

    def eval_split(probs):
        resp = worker.generate(
            [p.prompt() for p in probs],
            system=sys_prompt,
            max_tokens=args.max_tokens,
            temperature=0.0,
            effort=args.effort,
            enable_thinking=args.thinking,
            seed=42,
        )
        scores, exacts = [], 0
        for p, r in zip(probs, resp["results"]):
            sc, ex = score_countdown(p, r["content"] or r["reasoning"])
            scores.append(sc)
            exacts += int(ex)
        return statistics.mean(scores), exacts / len(probs)

    base_r, base_ex = eval_split(eval_probs)
    print(f"=== COUNTDOWN BASELINE: reward={base_r:.3f} | exact={base_ex*100:.1f}% ===", flush=True)
    worker.save(safe_ckpt)
    worker.save(best_ckpt)
    best_r = base_r

    rng = random.Random(args.seed)
    lr = args.lr
    for gen in range(1, args.rlvr_gens + 1):
        t0 = time.perf_counter()
        batch = rng.sample(train_probs, k=min(args.batch_size, len(train_probs)))
        prompts = [p.prompt() for p in batch]
        seeds = [rng.randint(1, (1 << 62) - 1) for _ in range(args.pairs)]
        diffs, rewards = [], []
        tot_tok, tot_s = 0, 0.0
        for s in seeds:
            rp = []
            for sign in (+1.0, -1.0):
                worker.perturb(s, args.sigma, sign)
                resp = worker.generate(
                    prompts,
                    system=sys_prompt,
                    max_tokens=args.max_tokens,
                    temperature=0.0,
                    effort=args.effort,
                    enable_thinking=args.thinking,
                    seed=gen * 100 + 1,
                )
                tot_tok += resp["total_tokens"]
                tot_s += resp["total_decode_s"]
                rs = [score_countdown(p, r["content"] or r["reasoning"])[0] for p, r in zip(batch, resp["results"])]
                m = statistics.mean(rs)
                rp.append(m)
                rewards.append(m)
            diffs.append(rp[0] - rp[1])

        rms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))
        if rms < 1e-8:
            worker.restore_clean()
            d_l2 = 0.0
        else:
            d_l2, _ = worker.update([(s, lr * (d / (rms + 1e-8)) / len(seeds)) for s, d in zip(seeds, diffs)])
        kl = worker.anchor_kl()
        dt = time.perf_counter() - t0
        if kl > args.max_kl:
            worker.load(safe_ckpt)
            lr *= 0.5
            print(f"  [gen {gen:02d}] KL={kl:.4f} > {args.max_kl} -> ROLLBACK & lr={lr:.2e}", flush=True)
        else:
            worker.save(safe_ckpt)
            print(
                f"  [gen {gen:02d}] train_r={statistics.mean(rewards):.3f} | KL={kl:.4f} | "
                f"dW_L2={d_l2:.4f} | {tot_tok/max(1e-6,tot_s):.0f} tok/s | {dt:.1f}s",
                flush=True,
            )
        if gen % args.eval_every == 0 or gen == args.rlvr_gens:
            er, ex = eval_split(eval_probs)
            print(f"    -> EVAL: reward={er:.3f} | exact={ex*100:.1f}% | KL={kl:.4f}", flush=True)
            if er >= best_r and kl <= args.max_kl:
                best_r = er
                worker.save(best_ckpt)


def main() -> None:
    p = argparse.ArgumentParser(description="Squidling-ES Continual Tool Internalization & RLVR Trainer")
    p.add_argument("--task", choices=["tool", "countdown"], default="tool")
    p.add_argument("--skill", default=str(_THIS_DIR / "skills" / "vizier.json"))
    p.add_argument("--replay", nargs="*", default=[], help="Additional prior skill JSONs for continual replay")
    p.add_argument("--binary", default=str(DEFAULT_BIN))
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    p.add_argument("--ablation", default=str(DEFAULT_ABLATION) if DEFAULT_ABLATION.exists() else "")
    p.add_argument("--es-weights", default="", help="Resume from an existing evolved .safetensors overlay")
    p.add_argument("--out-dir", default=str(REPO_DIR / "es_runs" / "vizier"))

    # ES & EGGROLL knobs
    p.add_argument("--es-targets", default="routers,gates", help="Subset of routers,gates,wo,wo_top,wproj")
    p.add_argument("--es-mode", choices=["eggroll", "gaussian"], default="eggroll")
    p.add_argument("--es-rank", type=int, default=1)
    p.add_argument("--unembed-steps", type=int, default=120, help="Stage 1A sparse unembed skill-row alignment steps (0 = off)")
    p.add_argument("--unembed-lr", type=float, default=0.025)
    p.add_argument("--unembed-kl-beta", type=float, default=5.0)
    p.add_argument("--unembed-l2", type=float, default=0.02)
    p.add_argument("--distill-gens", type=int, default=0)
    p.add_argument("--distill-pairs", type=int, default=12)
    p.add_argument("--distill-batch", type=int, default=28)
    p.add_argument("--distill-sigma", type=float, default=4e-3)
    p.add_argument("--distill-lr", type=float, default=6e-3)

    p.add_argument("--rlvr-gens", type=int, default=12)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--sigma", type=float, default=3e-3)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--rlvr-temp", type=float, default=0.25, help="Sampling temp during Stage 2 RLVR rollouts (eval is always greedy)")
    p.add_argument("--kl-beta", type=float, default=1.5, help="In-loop Nullspace KL penalty weight inside ES reward (0 = off)")
    p.add_argument("--max-kl", type=float, default=0.45, help="Base-model KL divergence guard limit")
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)

    # Inference worker knobs
    p.add_argument("--max-tokens", type=int, default=96)
    p.add_argument("--effort", default="none")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--max-ctx", type=int, default=4096)
    p.add_argument("--experts-fp4", type=int, default=4)
    p.add_argument("--no-embed-cpu", action="store_true")
    p.add_argument("--no-spec", action="store_true")
    p.add_argument("--cuda-visible-devices", default="1", help="GPU index under PCI_BUS_ID (default: 1 = RTX 4090)")
    args = p.parse_args()

    with SquidlingEsWorker(
        args.binary,
        args.model_dir,
        ablation=args.ablation or None,
        es_weights=args.es_weights or None,
        es_targets=args.es_targets,
        es_mode=args.es_mode,
        es_rank=args.es_rank,
        max_ctx=args.max_ctx,
        embed_cpu=not args.no_embed_cpu,
        experts_fp4=args.experts_fp4,
        spec=not args.no_spec,
        cuda_visible_devices=args.cuda_visible_devices,
    ) as worker:
        if args.task == "tool":
            run_tool_internalization(args, worker)
        else:
            run_countdown(args, worker)


if __name__ == "__main__":
    main()
