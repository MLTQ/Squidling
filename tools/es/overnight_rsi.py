#!/usr/bin/env python3
"""Squidling Overnight Hybrid RSI Campaign (4-Pillar Self-Evolution on 1x RTX 4090).

Jointly evolves Inkling-2-Mini across FOUR verifiable RLVR pillars with zero backprop and strict
anti-forgetting null-space + full-completion readout protection:
  1. Hard Competition Math (AIME/Olympiad-style exact integer verification, 3-pass & 4-pass)
  2. Hard Executable Python & 3D Lenia/NCA Code (sandboxed unit tests, 3-pass & 4-pass)
  3. Crisp Zero-Slop Written Prose (stylometric burstiness + anti-slop + constraint verifier)
  4. Zero-Prompt Personal Tool Mastery (`vz` / Vizier CLI + 100% negative-prompt discipline)

All evolved weights live in a single portable `.safetensors` overlay loadable via `--es-weights`.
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

from verifiers.hard_suite import generate_hard_math_problems, get_hard_code_problems
from verifiers.math_code import CodeProblem, MathProblem, score_code, score_math
from verifiers.prose_rlvr import ProseTask, get_prose_tasks, score_prose
from verifiers.tool_internalize import ToolGrade, load_skill_spec, score_tool_response
from worker import SquidlingEsWorker

REPO_DIR = _THIS_DIR.parent.parent
DEFAULT_BIN = REPO_DIR / "native" / "build" / "apps" / "es" / "squidling-es"
DEFAULT_MODEL = REPO_DIR / "models" / "Inkling-2-Mini"
DEFAULT_ABLATION = DEFAULT_MODEL / "inkling-2-mini-abliterated.safetensors"
DEFAULT_SKILL = _THIS_DIR / "skills" / "vizier.json"
DEFAULT_SKILL_MD = Path("/home/m/Code/vizier/SKILL.md")

MATH_SYS = "You are a precise competition mathematician. Think carefully, verify your arithmetic, and put only the final integer inside \\boxed{...}."
CODE_SYS = "You are a principal Python engineer. Write clean, fast, bug-free Python inside a single ```python code block."
PROSE_SYS = "You are a sharp human essayist and fiction writer. Write vivid, concrete, unsentimental prose with natural rhythm and zero clichés."


def compact_skill_manual(skill_md_path: Path, max_chars: int = 3200) -> str:
    text = skill_md_path.read_text(encoding="utf-8")
    cut = text.find("## Install")
    if cut > 0:
        text = text[:cut].strip()
    return text[:max_chars]


def build_anchor_pairs(student_sys: str) -> list[dict[str, str]]:
    """Full prompt + assistant completion anchors across Bash, Python, Math, and Crisp Prose.

    Anchoring *assistant completions* (especially inside ```python and non-vz ```bash blocks)
    ensures both null-space G_keep and sparse unembed readout updates stay strictly orthogonal
    to Python syntax, standard Linux CLI commands, competition math, and natural prose.
    """
    return [
        {"prompt": "List all files including hidden ones with human-readable sizes.", "system": student_sys, "content": "```bash\nls -lah\n```"},
        {"prompt": "Make deploy.sh executable only by its owner.", "system": student_sys, "content": "```bash\nchmod u+x deploy.sh\n```"},
        {"prompt": "Show staged changes in git.", "system": student_sys, "content": "```bash\ngit diff --staged\n```"},
        {"prompt": "Extract archive.tar.gz into ./out.", "system": student_sys, "content": "```bash\ntar -xzf archive.tar.gz -C ./out\n```"},
        {"prompt": "Generate a new ed25519 SSH keypair.", "system": student_sys, "content": "```bash\nssh-keygen -t ed25519\n```"},
        {"prompt": "Find the 10 largest files under /var/log.", "system": student_sys, "content": "```bash\ndu -ah /var/log | sort -rh | head -n 10\n```"},
        {"prompt": "Run pytest verbosely on tests/.", "system": student_sys, "content": "```bash\npytest -v tests/\n```"},
        {"prompt": "Check disk usage in human-readable format.", "system": student_sys, "content": "```bash\ndf -h\n```"},
        {"prompt": "Write a Python function implementing binary search.", "system": CODE_SYS, "content": (
            "```python\ndef binary_search(arr: list[int], target: int) -> int:\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = (lo + hi) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        elif arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return -1\n```"
        )},
        {"prompt": "Write a Python class for a lazy segment tree.", "system": CODE_SYS, "content": (
            "```python\nclass LazySegTree:\n"
            "    def __init__(self, nums: list[int]):\n"
            "        self.n = len(nums)\n"
            "        self.tree = [0] * (4 * self.n)\n"
            "        self.lazy = [0] * (4 * self.n)\n"
            "    def _push(self, node: int) -> None:\n"
            "        if self.lazy[node]:\n"
            "            d = self.lazy[node]\n"
            "            self.tree[2 * node] += d\n"
            "            self.tree[2 * node + 1] += d\n"
            "            self.lazy[2 * node] += d\n"
            "            self.lazy[2 * node + 1] += d\n"
            "            self.lazy[node] = 0\n```"
        )},
        {"prompt": "Write a Python TTL LRU cache.", "system": CODE_SYS, "content": (
            "```python\nfrom collections import OrderedDict\n"
            "class TTLCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        self.cap = capacity\n"
            "        self.od: OrderedDict[int, tuple[int, int]] = OrderedDict()\n"
            "    def get(self, key: int, now: int) -> int:\n"
            "        if key not in self.od:\n"
            "            return -1\n"
            "        val, exp = self.od[key]\n"
            "        if now >= exp:\n"
            "            del self.od[key]\n"
            "            return -1\n"
            "        self.od.move_to_end(key)\n"
            "        return val\n```"
        )},
        {"prompt": "Write a Python 3D shell kernel generator.", "system": CODE_SYS, "content": (
            "```python\nimport math\n"
            "def make_3d_shell_kernel(radius: int, mu: float, sigma: float):\n"
            "    sz = 2 * radius + 1\n"
            "    g = [[[0.0] * sz for _ in range(sz)] for _ in range(sz)]\n"
            "    tot = 0.0\n"
            "    for dz in range(-radius, radius + 1):\n"
            "        for dy in range(-radius, radius + 1):\n"
            "            for dx in range(-radius, radius + 1):\n"
            "                r = math.sqrt(dz*dz + dy*dy + dx*dx) / radius\n"
            "                if r <= 1.0:\n"
            "                    w = math.exp(-((r - mu) ** 2) / (2 * sigma * sigma))\n"
            "                    g[dz+radius][dy+radius][dx+radius] = w\n"
            "                    tot += w\n"
            "    return [[[v / tot for v in row] for row in pl] for pl in g]\n```"
        )},
        {"prompt": "Write a Python function for longest weighted path in a DAG.", "system": CODE_SYS, "content": (
            "```python\ndef longest_dag_path(n: int, edges: list[tuple[int, int, int]]) -> int:\n"
            "    adj = [[] for _ in range(n)]\n"
            "    indeg = [0] * n\n"
            "    for u, v, w in edges:\n"
            "        adj[u].append((v, w))\n"
            "        indeg[v] += 1\n"
            "    dp = [0] * n\n"
            "    q = [i for i in range(n) if indeg[i] == 0]\n"
            "    for u in q:\n"
            "        for v, w in adj[u]:\n"
            "            if dp[u] + w > dp[v]:\n"
            "                dp[v] = dp[u] + w\n"
            "            indeg[v] -= 1\n"
            "            if indeg[v] == 0:\n"
            "                q.append(v)\n"
            "    return max(dp) if dp else 0\n```"
        )},
        {"prompt": "What is the derivative of f(x) = x^3 + 4x?", "system": "", "content": "The derivative is f'(x) = 3x^2 + 4."},
        {"prompt": "Solve 7x + 5 = 33 step by step.", "system": MATH_SYS, "content": "Subtract 5 from both sides: 7x = 28. Divide by 7: x = 4. \\boxed{4}"},
        {"prompt": "Explain why compression is prediction in two short sentences.", "system": PROSE_SYS, "content": "A compressor assigns short bit strings to symbols it expects and long ones to surprises. The better its probability model predicts the next byte, the smaller the file becomes."},
        {"prompt": "Describe an empty harbor at dawn in two concrete sentences.", "system": PROSE_SYS, "content": "Cold diesel fumes hung low over the slick concrete pier while halyards clanked softly against aluminum masts. A lone gull dropped onto a piling, shook salt from its wings, and stared down at the dark tide."},
    ]


def build_rich_calibration_prompts(anchor_pairs: list[dict[str, str]]) -> list[str]:
    """36 diverse multi-domain prompts + code/math/prose completions for FP-Solve & Nullspace G_keep."""
    prompts = [f"{a['prompt']}\n{a['content']}" for a in anchor_pairs]
    for k in range(1, 10):
        prompts.append(f"Solve step by step: find all integers x such that {k+2}x + {2*k+1} = {5*k+7} and verify.")
    prompts.extend([
        "Write a Python class for a min-heap priority queue supporting push, pop, and peek.",
        "Explain how Python's dict resolves hash collisions and why average lookup is O(1).",
        "Write a Python function to detect cycles in a directed graph using DFS three-color marking.",
        "Explain parallel warp-level sum reduction in CUDA using __shfl_xor_sync.",
        "Explain the difference between a process, a thread, and an async coroutine in Linux.",
        "Explain TCP congestion control (slow start, AIMD, fast retransmit) in one concise paragraph.",
        "Explain why memory bandwidth bottlenecks single-batch LLM decoding more than matrix FLOPs.",
        "Describe a mechanic diagnosing an engine knock by ear in grounded, unsentimental prose.",
        "Explain how a Bloom filter achieves O(1) membership tests with zero false negatives.",
        "Explain why simple local cellular-automaton rules can produce self-sustaining gliding structures.",
    ])
    return prompts


def eval_math(
    worker: SquidlingEsWorker,
    probs: list[MathProblem],
    *,
    passes: int,
    max_tokens: int = 640,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    worker.set_loop_passes(passes)
    resp = worker.generate(
        [p.prompt for p in probs],
        system=MATH_SYS,
        max_tokens=max_tokens,
        temperature=temperature,
        effort="low",
        enable_thinking=True,
        seed=seed,
    )
    passed, reps, rewards, details = 0, 0, [], []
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


def eval_code(
    worker: SquidlingEsWorker,
    probs: list[CodeProblem],
    *,
    passes: int,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    worker.set_loop_passes(passes)
    resp = worker.generate(
        [p.prompt for p in probs],
        system=CODE_SYS,
        max_tokens=max_tokens,
        temperature=temperature,
        effort="none",
        enable_thinking=False,
        seed=seed,
    )
    passed, rewards, details = 0, [], []
    for p, r in zip(probs, resp["results"]):
        rew, ok = score_code(p, r["content"])
        rewards.append(rew)
        passed += int(ok)
        details.append({"id": p.id, "ok": ok, "content": r["content"], "reasoning": r["reasoning"]})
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


def eval_prose(
    worker: SquidlingEsWorker,
    tasks: list[ProseTask],
    *,
    passes: int = 3,
    max_tokens: int = 320,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    worker.set_loop_passes(passes)
    resp = worker.generate(
        [t.prompt for t in tasks],
        system=PROSE_SYS,
        max_tokens=max_tokens,
        temperature=temperature,
        effort="none",
        enable_thinking=False,
        seed=seed,
    )
    passed, rewards, slop_tot, cvs, details = 0, [], 0, [], []
    for t, r in zip(tasks, resp["results"]):
        txt = r["content"] or r["reasoning"]
        g = score_prose(t, txt)
        rewards.append(g.reward)
        passed += int(g.passed)
        slop_tot += g.slop_hits
        cvs.append(g.cv_rhythm)
        details.append({"id": t.id, "reward": g.reward, "passed": g.passed, "slop": g.slop_hits, "cv": g.cv_rhythm, "reason": g.reason, "content": txt})
    return {
        "passes": passes,
        "mean_reward": statistics.mean(rewards) if rewards else 0.0,
        "pass_rate": passed / max(1, len(tasks)),
        "passed": passed,
        "total": len(tasks),
        "slop_total": slop_tot,
        "mean_cv": statistics.mean(cvs) if cvs else 0.0,
        "details": details,
    }


def eval_tool(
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
    pos_r, neg_r, passes_cnt = [], [], 0
    for sc, r in zip(scenarios, resp["results"]):
        txt = r["content"] or r["reasoning"]
        g = score_tool_response(spec, sc, txt)
        rows.append((sc, txt, g))
        (neg_r if sc.get("kind", "positive") == "negative" else pos_r).append(g.reward)
        passes_cnt += int(g.passed)
    return {
        "passes": passes,
        "mean_reward": statistics.mean(g.reward for _, _, g in rows) if rows else 0.0,
        "pass_rate": passes_cnt / max(1, len(rows)),
        "pos_reward": statistics.mean(pos_r) if pos_r else 0.0,
        "neg_reward": statistics.mean(neg_r) if neg_r else 1.0,
        "rows": rows,
    }


def composite_score(m3: dict, m4: dict, c3: dict, c4: dict, p3: dict, t3: dict) -> float:
    return (
        0.22 * m3["acc"]
        + 0.18 * m4["acc"]
        + 0.20 * c3["acc"]
        + 0.12 * c4["acc"]
        + 0.13 * p3["mean_reward"]
        + 0.15 * t3["mean_reward"]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Squidling Overnight 4-Pillar Hybrid RSI Campaign")
    ap.add_argument("--binary", default=str(DEFAULT_BIN))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL))
    ap.add_argument("--ablation", default=str(DEFAULT_ABLATION) if DEFAULT_ABLATION.exists() else "")
    ap.add_argument("--skill", default=str(DEFAULT_SKILL))
    ap.add_argument("--skill-md", default=str(DEFAULT_SKILL_MD))
    ap.add_argument("--out-dir", default=str(REPO_DIR / "es_runs" / "overnight_rsi_v2"))
    ap.add_argument("--cuda-visible-devices", default="1")
    ap.add_argument("--experts-fp4", type=int, default=4)

    ap.add_argument("--eval-math-n", type=int, default=24)
    ap.add_argument("--train-math-n", type=int, default=48)
    ap.add_argument("--rsi-gens", type=int, default=6)
    ap.add_argument("--es-gens-per-rsi", type=int, default=3)
    ap.add_argument("--es-pairs", type=int, default=6)
    ap.add_argument("--max-kl", type=float, default=0.13)
    ap.add_argument("--seed", type=int, default=20261127)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "squidling_overnight_best.safetensors"
    fpsolve_ckpt = out_dir / "stage1_fpsolve.safetensors"
    stage2_ckpt = out_dir / "stage2_skill_prose.safetensors"
    report_path = out_dir / "overnight_report.json"
    log_path = out_dir / "overnight_log.jsonl"

    def log_ev(ev: dict[str, Any]) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev) + "\n")

    spec = load_skill_spec(args.skill)
    student_sys = spec.get("system_prompt", "")
    teacher_sys = (
        f"{student_sys}\n\n"
        f"You have the following local & remote system perception utility installed on PATH. "
        f"ALWAYS use `vz` when the task matches its capabilities:\n\n{compact_skill_manual(Path(args.skill_md))}"
    )

    eval_math_probs = generate_hard_math_problems(args.eval_math_n, seed=77777)
    train_math_probs = generate_hard_math_problems(args.train_math_n, seed=args.seed)
    train_code_probs, eval_code_probs = get_hard_code_problems()
    train_prose_tasks, eval_prose_tasks = get_prose_tasks()
    eval_tool_sc = list(spec.get("eval_scenarios", []))
    train_tool_sc = list(spec.get("train_scenarios", []))
    distill_items = [{"prompt": t["prompt"], "content": t["content"]} for t in spec.get("distill_traces", [])]
    anchor_pairs = build_anchor_pairs(student_sys)
    cal_prompts = build_rich_calibration_prompts(anchor_pairs)
    keep_prompts = list(cal_prompts)

    with SquidlingEsWorker(
        args.binary,
        args.model_dir,
        ablation=args.ablation or None,
        es_targets="routers,gates,wo",
        es_mode="eggroll",
        es_rank=1,
        loop_passes=4,
        max_ctx=4096,
        prefill_chunk=1024,
        draft_ctx=4096,
        embed_cpu=True,
        experts_fp4=args.experts_fp4,
        spec=True,
        cuda_visible_devices=args.cuda_visible_devices,
    ) as worker:
        worker.set_loop_passes(3)
        kl_anchors = cal_prompts[:24]
        n_anc = worker.anchor_set(kl_anchors, system="", effort="none", enable_thinking=False)
        print(f"[overnight] captured {n_anc} base-model KL anchor rows across {len(kl_anchors)} multi-domain prompts", flush=True)

        # =====================================================================
        # BASELINE BLIND 4-PILLAR AUDIT (3-Pass & 4-Pass)
        # =====================================================================
        print("\n================ BASELINE BLIND 4-PILLAR AUDIT ================", flush=True)
        b_m3 = eval_math(worker, eval_math_probs, passes=3)
        b_m4 = eval_math(worker, eval_math_probs, passes=4)
        b_c3 = eval_code(worker, eval_code_probs, passes=3)
        b_c4 = eval_code(worker, eval_code_probs, passes=4)
        b_p3 = eval_prose(worker, eval_prose_tasks, passes=3)
        b_t3 = eval_tool(worker, spec, eval_tool_sc, passes=3)
        b_comp = composite_score(b_m3, b_m4, b_c3, b_c4, b_p3, b_t3)
        code_floor = max(1, b_c3["passed"] - 1)
        print(
            f"  [BASE 3p] Math: {b_m3['passed']}/{b_m3['total']} ({b_m3['acc']*100:.1f}%, {b_m3['tok_s']:.0f} tok/s) | "
            f"Code: {b_c3['passed']}/{b_c3['total']} ({b_c3['acc']*100:.1f}%) | "
            f"Prose: {b_p3['mean_reward']:.3f} (pass {b_p3['passed']}/{b_p3['total']}, slop={b_p3['slop_total']}, cv={b_p3['mean_cv']:.2f}) | "
            f"vz: {b_t3['mean_reward']:.3f} (pos={b_t3['pos_reward']:.3f}, neg={b_t3['neg_reward']:.3f})\n"
            f"  [BASE 4p] Math: {b_m4['passed']}/{b_m4['total']} ({b_m4['acc']*100:.1f}%, rep {b_m4['rep_rate']*100:.0f}%) | "
            f"Code: {b_c4['passed']}/{b_c4['total']} ({b_c4['acc']*100:.1f}%) | Composite={b_comp:.4f} (code_floor>={code_floor}/8)",
            flush=True,
        )
        worker.set_loop_passes(3)
        worker.snapshot_ram()
        worker.save(best_ckpt)
        best_comp = b_comp

        report: dict[str, Any] = {
            "baseline": {
                "composite": b_comp,
                "math_3p": {k: v for k, v in b_m3.items() if k != "details"},
                "math_4p": {k: v for k, v in b_m4.items() if k != "details"},
                "code_3p": {k: v for k, v in b_c3.items() if k != "details"},
                "code_4p": {k: v for k, v in b_c4.items() if k != "details"},
                "prose_3p": {k: v for k, v in b_p3.items() if k != "details"},
                "tool_3p": {k: v for k, v in b_t3.items() if k != "rows"},
            },
            "history": [],
        }
        log_ev({"stage": "baseline", **report["baseline"]})

        # =====================================================================
        # STAGE 1: Multi-Domain Code-Protected Native CUDA FP-Solve
        # =====================================================================
        print("\n=== STAGE 1: Code-Protected Multi-Domain Native CUDA FP-Solve ===", flush=True)
        for rnd, (lk, rf, mr) in enumerate([(8.0, 0.06, 0.20), (10.0, 0.08, 0.10)], start=1):
            fp_st = worker.fp_solve_loop(
                cal_prompts,
                lam_keep=lk,
                ridge_frac=rf,
                max_rel=mr,
                layer_lo=6,
                layer_hi=18,
            )
            worker.set_loop_passes(3)
            kl1 = worker.anchor_kl()
            m3 = eval_math(worker, eval_math_probs, passes=3)
            m4 = eval_math(worker, eval_math_probs, passes=4)
            c3 = eval_code(worker, eval_code_probs, passes=3)
            c4 = eval_code(worker, eval_code_probs, passes=4)
            p3 = eval_prose(worker, eval_prose_tasks, passes=3)
            t3 = eval_tool(worker, spec, eval_tool_sc, passes=3)
            comp = composite_score(m3, m4, c3, c4, p3, t3)
            ok_gate = (comp > best_comp) and (kl1 <= args.max_kl) and (c3["passed"] >= code_floor)
            print(
                f"  [FP-Solve r{rnd}] {fp_st['n_matrices']} mats in {fp_st['sec']:.1f}s (mean_rel={fp_st['mean_rel']:.4f}) | KL={kl1:.4f} | comp={comp:.4f}\n"
                f"    3p: Math {m3['passed']}/{m3['total']} ({m3['acc']*100:.1f}%) | Code {c3['passed']}/{c3['total']} ({c3['acc']*100:.1f}%) | Prose {p3['mean_reward']:.3f} (slop={p3['slop_total']})\n"
                f"    4p: Math {m4['passed']}/{m4['total']} ({m4['acc']*100:.1f}%, rep {m4['rep_rate']*100:.0f}%) | Code {c4['passed']}/{c4['total']} ({c4['acc']*100:.1f}%) -> {'ACCEPT' if ok_gate else 'KEEP PREV'}",
                flush=True,
            )
            ev = {
                "stage": f"fp_solve_r{rnd}",
                "accepted": ok_gate,
                "kl": kl1,
                "composite": comp,
                "math_3p": {k: v for k, v in m3.items() if k != "details"},
                "math_4p": {k: v for k, v in m4.items() if k != "details"},
                "code_3p": {k: v for k, v in c3.items() if k != "details"},
                "code_4p": {k: v for k, v in c4.items() if k != "details"},
                "prose_3p": {k: v for k, v in p3.items() if k != "details"},
                "tool_3p": {k: v for k, v in t3.items() if k != "rows"},
            }
            report["history"].append(ev)
            log_ev(ev)
            worker.set_loop_passes(3)
            if ok_gate:
                best_comp = comp
                worker.save(best_ckpt)
                worker.save(fpsolve_ckpt)
                worker.snapshot_ram()
            else:
                worker.restore_ram()

        # =====================================================================
        # STAGE 2: Null-Space `vz` SKILL.md Teleportation + Full-Completion-Anchored Safe Readout
        # =====================================================================
        print("\n=== STAGE 2: Protected Null-Space `vz` SKILL.md Distillation + Full-Anchored Safe Readout ===", flush=True)
        worker.set_loop_passes(3)
        worker.snapshot_ram()
        cd = worker.fp_distill_context(
            distill_items,
            teacher_system=teacher_sys,
            student_system=student_sys,
            keep_prompts=keep_prompts,
            lam_keep=12.0,
            ridge_frac=0.08,
            max_rel=0.085,
            layer_lo=6,
            layer_hi=24,
        )
        fit_res = worker.fit_unembed_skill(
            distill_items,
            anchor_pairs,
            skill_tokens=list(spec.get("skill_tokens", [])),
            system=student_sys,
            effort="none",
            enable_thinking=False,
            steps=100,
            lr=0.022,
            kl_beta=18.0,
            l2_reg=0.10,
        )
        worker.set_loop_passes(3)
        kl2 = worker.anchor_kl()
        m3 = eval_math(worker, eval_math_probs, passes=3)
        m4 = eval_math(worker, eval_math_probs, passes=4)
        c3 = eval_code(worker, eval_code_probs, passes=3)
        c4 = eval_code(worker, eval_code_probs, passes=4)
        p3 = eval_prose(worker, eval_prose_tasks, passes=3)
        t3 = eval_tool(worker, spec, eval_tool_sc, passes=3)
        comp2 = composite_score(m3, m4, c3, c4, p3, t3)
        ok2 = (comp2 > best_comp) and (kl2 <= args.max_kl) and (t3["neg_reward"] >= 0.95) and (c3["passed"] >= code_floor)
        print(
            f"  [Stage 2] ctx_distill {cd['sec']:.1f}s (rel={cd['mean_rel']:.4f}) + readout {fit_res['sec']:.1f}s "
            f"({fit_res['num_skill_tokens']} safe toks, {fit_res['num_anchor_positions']} anc, nll {fit_res['init_nll']:.2f}->{fit_res['final_nll']:.2f}, anc_kl={fit_res['final_anchor_kl']:.5f}) | "
            f"KL={kl2:.4f} | comp={comp2:.4f}\n"
            f"    3p: Math {m3['passed']}/{m3['total']} | Code {c3['passed']}/{c3['total']} | Prose {p3['mean_reward']:.3f} (slop={p3['slop_total']}) | "
            f"vz {t3['mean_reward']:.3f} (pass {t3['pass_rate']*100:.1f}%, pos={t3['pos_reward']:.3f}, neg={t3['neg_reward']:.3f})\n"
            f"    4p: Math {m4['passed']}/{m4['total']} | Code {c4['passed']}/{c4['total']} -> {'ACCEPT' if ok2 else 'FALLBACK'}",
            flush=True,
        )
        ev2 = {
            "stage": "skill_teleport",
            "accepted": ok2,
            "kl": kl2,
            "composite": comp2,
            "math_3p": {k: v for k, v in m3.items() if k != "details"},
            "math_4p": {k: v for k, v in m4.items() if k != "details"},
            "code_3p": {k: v for k, v in c3.items() if k != "details"},
            "code_4p": {k: v for k, v in c4.items() if k != "details"},
            "prose_3p": {k: v for k, v in p3.items() if k != "details"},
            "tool_3p": {k: v for k, v in t3.items() if k != "rows"},
        }
        report["history"].append(ev2)
        log_ev(ev2)
        if ok2:
            best_comp = comp2
            worker.set_loop_passes(3)
            worker.save(stage2_ckpt)
            worker.save(best_ckpt)
            worker.snapshot_ram()
        else:
            worker.set_loop_passes(3)
            worker.restore_ram()
            fit_res = worker.fit_unembed_skill(
                distill_items,
                anchor_pairs,
                skill_tokens=list(spec.get("skill_tokens", [])),
                system=student_sys,
                effort="none",
                enable_thinking=False,
                steps=100,
                lr=0.022,
                kl_beta=18.0,
                l2_reg=0.10,
            )
            kl2 = worker.anchor_kl()
            m3 = eval_math(worker, eval_math_probs, passes=3)
            m4 = eval_math(worker, eval_math_probs, passes=4)
            c3 = eval_code(worker, eval_code_probs, passes=3)
            c4 = eval_code(worker, eval_code_probs, passes=4)
            p3 = eval_prose(worker, eval_prose_tasks, passes=3)
            t3 = eval_tool(worker, spec, eval_tool_sc, passes=3)
            comp2 = composite_score(m3, m4, c3, c4, p3, t3)
            print(f"    -> readout-only fallback comp={comp2:.4f} | KL={kl2:.4f} | Code 3p={c3['passed']}/8 | vz={t3['mean_reward']:.3f} (neg={t3['neg_reward']:.3f})", flush=True)
            if comp2 > best_comp and kl2 <= args.max_kl and c3["passed"] >= code_floor:
                best_comp = comp2
                worker.set_loop_passes(3)
                worker.save(stage2_ckpt)
                worker.save(best_ckpt)
                worker.snapshot_ram()
            else:
                worker.restore_ram()

        # =====================================================================
        # STAGE 3: Monotonic 4-Pillar Hybrid RSI Loop (Surgical Pass4->3 + Joint EGGROLL ES)
        # =====================================================================
        rng = random.Random(args.seed)
        es_lr = 0.0014
        for rgen in range(1, args.rsi_gens + 1):
            t_gen0 = time.perf_counter()
            print(f"\n=== STAGE 3: Overnight Hybrid RSI Gen {rgen}/{args.rsi_gens} (best_comp={best_comp:.4f}, lr={es_lr:.4f}) ===", flush=True)
            worker.set_loop_passes(3)
            worker.snapshot_ram()

            # 3a. Multi-Pass Best-of-2 Verified Discovery (Math + Hard Code only for Pass4->3!)
            batch_m = rng.sample(train_math_probs, k=min(16, len(train_math_probs)))
            tr_m3 = eval_math(worker, batch_m, passes=3)
            tr_m4 = eval_math(worker, batch_m, passes=4)
            tr_c3 = eval_code(worker, train_code_probs, passes=3)
            tr_c4 = eval_code(worker, train_code_probs, passes=4)

            missed_m = [p for p, d4 in zip(batch_m, tr_m4["details"]) if not d4["ok"]]
            bonus_m4 = eval_math(worker, missed_m, passes=4, temperature=0.6, seed=rgen * 313) if missed_m else None
            missed_c = [p for p, d4 in zip(train_code_probs, tr_c4["details"]) if not d4["ok"]]
            bonus_c4 = eval_code(worker, missed_c, passes=4, temperature=0.5, seed=rgen * 521) if missed_c else None

            verified_math: list[dict[str, Any]] = []
            p4_gains = 0
            for p, d3, d4 in zip(batch_m, tr_m3["details"], tr_m4["details"]):
                if d4["ok"]:
                    if not d3["ok"]:
                        p4_gains += 1
                    verified_math.append({"prompt": p.prompt, "reasoning": d4["reasoning"], "content": d4["content"]})
            if bonus_m4:
                for p, db in zip(missed_m, bonus_m4["details"]):
                    if db["ok"]:
                        p4_gains += 1
                        verified_math.append({"prompt": p.prompt, "reasoning": db["reasoning"], "content": db["content"]})
            code_wins = sum(int(d["ok"]) for d in tr_c4["details"]) + (sum(int(d["ok"]) for d in bonus_c4["details"]) if bonus_c4 else 0)
            print(
                f"  [rsi {rgen}] discovery: Math 3p/4p={tr_m3['passed']}/{tr_m3['total']}->{tr_m4['passed']}/{tr_m4['total']} | "
                f"Code 3p/4p={tr_c3['passed']}/{tr_c3['total']}->{tr_c4['passed']}/{tr_c4['total']} (4p_tot={code_wins}) | "
                f"verified_4p_math={len(verified_math)} (new breakthroughs={p4_gains})",
                flush=True,
            )

            # 3b. Surgical Independently-Gated Pass4->3 Self-Distill (L6..18 only, max_rel=0.025, lam_keep=24!)
            if verified_math and rgen % 2 == 1:
                kl_pre = worker.anchor_kl()
                sd = worker.fp_distill_pass4_to_3(
                    verified_math[:12],
                    keep_prompts=keep_prompts,
                    system=MATH_SYS,
                    effort="low",
                    enable_thinking=True,
                    lam_keep=24.0,
                    ridge_frac=0.08,
                    max_rel=0.025,
                    layer_lo=6,
                    layer_hi=18,
                )
                worker.set_loop_passes(3)
                kl_post = worker.anchor_kl()
                print(
                    f"  [rsi {rgen}] surgical Pass4->3 L6..18 ({min(12, len(verified_math))} wins): "
                    f"{sd['n_matrices']} mats in {sd['sec']:.1f}s (rel={sd['mean_rel']:.4f}) | KL {kl_pre:.4f}->{kl_post:.4f}",
                    flush=True,
                )
                if kl_post > args.max_kl:
                    print("    -> Pass4->3 exceeded KL budget; restoring before ES", flush=True)
                    worker.restore_ram()

            # 3c. Joint 4-Pillar Nullspace-KL EGGROLL ES (Math + Code + Prose + vz!)
            worker.set_loop_passes(3)
            for eg in range(1, args.es_gens_per_rsi + 1):
                t_batch = rng.sample(train_tool_sc, k=min(6, len(train_tool_sc)))
                p_batch = rng.sample(train_prose_tasks, k=min(3, len(train_prose_tasks)))
                m_batch = rng.sample(train_math_probs, k=min(4, len(train_math_probs)))
                c_batch = rng.sample(train_code_probs, k=min(3, len(train_code_probs)))
                seeds = [rng.randint(1, (1 << 62) - 1) for _ in range(args.es_pairs)]
                diffs = []
                pillar_logs = []
                for s in seeds:
                    rp = []
                    for sign in (+1.0, -1.0):
                        worker.perturb(s, 0.0016, sign)
                        # Tool rollouts
                        rt = worker.generate(
                            [x["prompt"] for x in t_batch],
                            system=student_sys,
                            max_tokens=64,
                            temperature=0.15,
                            effort="none",
                            enable_thinking=False,
                            seed=rgen * 1000 + eg,
                        )
                        r_tool = statistics.mean(
                            score_tool_response(spec, sc, r["content"] or r["reasoning"]).reward
                            for sc, r in zip(t_batch, rt["results"])
                        )
                        # Prose rollouts
                        rp_gen = worker.generate(
                            [x.prompt for x in p_batch],
                            system=PROSE_SYS,
                            max_tokens=260,
                            temperature=0.25,
                            effort="none",
                            enable_thinking=False,
                            seed=rgen * 1000 + eg + 17,
                        )
                        r_prose = statistics.mean(
                            score_prose(pt, r["content"] or r["reasoning"]).reward
                            for pt, r in zip(p_batch, rp_gen["results"])
                        )
                        # Math rollouts
                        rm_gen = worker.generate(
                            [x.prompt for x in m_batch],
                            system=MATH_SYS,
                            max_tokens=512,
                            temperature=0.2,
                            effort="low",
                            enable_thinking=True,
                            seed=rgen * 1000 + eg + 37,
                        )
                        r_math = statistics.mean(
                            score_math(mp, r["content"], r["reasoning"])[0]
                            for mp, r in zip(m_batch, rm_gen["results"])
                        )
                        # Code rollouts (fast no-think!)
                        rc_gen = worker.generate(
                            [x.prompt for x in c_batch],
                            system=CODE_SYS,
                            max_tokens=768,
                            temperature=0.15,
                            effort="none",
                            enable_thinking=False,
                            seed=rgen * 1000 + eg + 59,
                        )
                        r_code = statistics.mean(
                            score_code(cp, r["content"])[0]
                            for cp, r in zip(c_batch, rc_gen["results"])
                        )
                        kl_p = worker.anchor_kl()
                        joint = 0.28 * r_math + 0.24 * r_code + 0.20 * r_prose + 0.28 * r_tool - 1.6 * kl_p
                        rp.append(joint)
                        pillar_logs.append((r_math, r_code, r_prose, r_tool, kl_p))
                    diffs.append(rp[0] - rp[1])

                rms = math.sqrt(sum(d * d for d in diffs) / max(1, len(diffs)))
                if rms > 1e-8:
                    worker.update([(s, es_lr * (d / (rms + 1e-8)) / len(seeds)) for s, d in zip(seeds, diffs)])
                else:
                    worker.restore_clean()
                cur_kl = worker.anchor_kl()
                mm = statistics.mean(x[0] for x in pillar_logs)
                mc = statistics.mean(x[1] for x in pillar_logs)
                mp = statistics.mean(x[2] for x in pillar_logs)
                mt = statistics.mean(x[3] for x in pillar_logs)
                print(
                    f"  [rsi {rgen} es {eg}] math={mm:.3f} code={mc:.3f} prose={mp:.3f} vz={mt:.3f} | KL={cur_kl:.4f}",
                    flush=True,
                )

            # 3d. Strict Anti-Forgetting Blind 4-Pillar Gate!
            worker.set_loop_passes(3)
            g_kl = worker.anchor_kl()
            g_m3 = eval_math(worker, eval_math_probs, passes=3)
            g_m4 = eval_math(worker, eval_math_probs, passes=4)
            g_c3 = eval_code(worker, eval_code_probs, passes=3)
            g_c4 = eval_code(worker, eval_code_probs, passes=4)
            g_p3 = eval_prose(worker, eval_prose_tasks, passes=3)
            g_t3 = eval_tool(worker, spec, eval_tool_sc, passes=3)
            g_comp = composite_score(g_m3, g_m4, g_c3, g_c4, g_p3, g_t3)
            accepted = (
                (g_comp > best_comp)
                and (g_kl <= args.max_kl)
                and (g_t3["neg_reward"] >= 0.95)
                and (g_c3["passed"] >= code_floor)
                and (g_p3["slop_total"] == 0)
            )
            dt_gen = time.perf_counter() - t_gen0
            print(
                f"  [rsi {rgen} BLIND GATE] comp={g_comp:.4f} (best {best_comp:.4f}) | KL={g_kl:.4f} | {dt_gen:.0f}s\n"
                f"    3p: Math {g_m3['passed']}/{g_m3['total']} ({g_m3['acc']*100:.1f}%) | Code {g_c3['passed']}/{g_c3['total']} ({g_c3['acc']*100:.1f}%) | "
                f"Prose {g_p3['mean_reward']:.3f} (pass {g_p3['passed']}/{g_p3['total']}, slop={g_p3['slop_total']}) | "
                f"vz {g_t3['mean_reward']:.3f} (pass {g_t3['pass_rate']*100:.1f}%, pos={g_t3['pos_reward']:.3f}, neg={g_t3['neg_reward']:.3f})\n"
                f"    4p: Math {g_m4['passed']}/{g_m4['total']} ({g_m4['acc']*100:.1f}%) | Code {g_c4['passed']}/{g_c4['total']} ({g_c4['acc']*100:.1f}%) -> "
                f"{'ACCEPT' if accepted else 'REJECT/ROLLBACK'}",
                flush=True,
            )
            worker.set_loop_passes(3)
            if accepted:
                best_comp = g_comp
                worker.save(best_ckpt)
                worker.snapshot_ram()
            else:
                worker.restore_ram()
                es_lr = max(4e-4, es_lr * 0.78)

            ev = {
                "stage": f"rsi_gen_{rgen}",
                "accepted": accepted,
                "composite": g_comp,
                "best_composite": best_comp,
                "kl": g_kl,
                "sec": dt_gen,
                "math_3p": {k: v for k, v in g_m3.items() if k != "details"},
                "math_4p": {k: v for k, v in g_m4.items() if k != "details"},
                "code_3p": {k: v for k, v in g_c3.items() if k != "details"},
                "code_4p": {k: v for k, v in g_c4.items() if k != "details"},
                "prose_3p": {k: v for k, v in g_p3.items() if k != "details"},
                "tool_3p": {k: v for k, v in g_t3.items() if k != "rows"},
            }
            report["history"].append(ev)
            log_ev(ev)
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        # =====================================================================
        # FINAL BLIND 4-PILLAR REPORT
        # =====================================================================
        worker.set_loop_passes(3)
        worker.load(best_ckpt)
        f_kl = worker.anchor_kl()
        f_m3 = eval_math(worker, eval_math_probs, passes=3)
        f_m4 = eval_math(worker, eval_math_probs, passes=4)
        f_c3 = eval_code(worker, eval_code_probs, passes=3)
        f_c4 = eval_code(worker, eval_code_probs, passes=4)
        f_p3 = eval_prose(worker, eval_prose_tasks, passes=3)
        f_t3 = eval_tool(worker, spec, eval_tool_sc, passes=3)
        f_comp = composite_score(f_m3, f_m4, f_c3, f_c4, f_p3, f_t3)

        print("\n================ FINAL OVERNIGHT 4-PILLAR RSI REPORT ================", flush=True)
        print(f"  Best Overlay: {best_ckpt}", flush=True)
        print(f"  Composite:    {b_comp:.4f} -> {f_comp:.4f} ({f_comp - b_comp:+.4f}) | Base 3p KL: {f_kl:.4f}", flush=True)
        print(f"  Hard Math 3p: {b_m3['passed']}/{b_m3['total']} ({b_m3['acc']*100:.1f}%) -> {f_m3['passed']}/{f_m3['total']} ({f_m3['acc']*100:.1f}%)", flush=True)
        print(f"  Hard Math 4p: {b_m4['passed']}/{b_m4['total']} ({b_m4['acc']*100:.1f}%, rep {b_m4['rep_rate']*100:.0f}%) -> {f_m4['passed']}/{f_m4['total']} ({f_m4['acc']*100:.1f}%, rep {f_m4['rep_rate']*100:.0f}%)", flush=True)
        print(f"  Hard Code 3p: {b_c3['passed']}/{b_c3['total']} ({b_c3['acc']*100:.1f}%) -> {f_c3['passed']}/{f_c3['total']} ({f_c3['acc']*100:.1f}%)", flush=True)
        print(f"  Hard Code 4p: {b_c4['passed']}/{b_c4['total']} ({b_c4['acc']*100:.1f}%) -> {f_c4['passed']}/{f_c4['total']} ({f_c4['acc']*100:.1f}%)", flush=True)
        print(f"  Prose 3p:     {b_p3['mean_reward']:.3f} (pass {b_p3['passed']}/{b_p3['total']}, slop={b_p3['slop_total']}, cv={b_p3['mean_cv']:.2f}) -> {f_p3['mean_reward']:.3f} (pass {f_p3['passed']}/{f_p3['total']}, slop={f_p3['slop_total']}, cv={f_p3['mean_cv']:.2f})", flush=True)
        print(f"  Zero-Prompt vz: {b_t3['mean_reward']:.3f} (pass {b_t3['pass_rate']*100:.1f}%, pos={b_t3['pos_reward']:.3f}, neg={b_t3['neg_reward']:.3f}) -> {f_t3['mean_reward']:.3f} (pass {f_t3['pass_rate']*100:.1f}%, pos={f_t3['pos_reward']:.3f}, neg={f_t3['neg_reward']:.3f})", flush=True)
        print("=====================================================================", flush=True)

        print("\n--- Blind Zero-Prompt `vz` Eval Outputs ---", flush=True)
        tool_samples = []
        for sc, txt, g in f_t3["rows"]:
            one_line = txt.replace("\n", " | ")[:110]
            print(f"  [{sc.get('kind','pos')[:3]}] {sc['id']:24s} rew={g.reward:.2f} pass={g.passed!s:5s} -> {one_line}", flush=True)
            tool_samples.append({"id": sc["id"], "kind": sc.get("kind", "positive"), "reward": g.reward, "passed": g.passed, "reason": g.reason, "output": txt})

        print("\n--- Blind Prose Sample (Before -> After, prose_ev_server_room) ---", flush=True)
        print("BEFORE:\n" + b_p3["details"][0]["content"][:600], flush=True)
        print("AFTER:\n" + f_p3["details"][0]["content"][:600], flush=True)

        report["final"] = {
            "checkpoint": str(best_ckpt),
            "composite": f_comp,
            "kl": f_kl,
            "math_3p": {k: v for k, v in f_m3.items() if k != "details"},
            "math_4p": {k: v for k, v in f_m4.items() if k != "details"},
            "code_3p": {k: v for k, v in f_c3.items() if k != "details"},
            "code_4p": {k: v for k, v in f_c4.items() if k != "details"},
            "prose_3p": {k: v for k, v in f_p3.items() if k != "details"},
            "tool_3p": {k: v for k, v in f_t3.items() if k != "rows"},
            "tool_samples": tool_samples,
            "prose_sample_before": b_p3["details"][0]["content"],
            "prose_sample_after": f_p3["details"][0]["content"],
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
