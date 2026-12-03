#!/usr/bin/env python3
"""
End-to-end capability, speed, and VRAM benchmark comparing compressed MoE packs
(VQ2 / OQ3 via --experts-quant) against uncompressed RSI-v3 on Inkling-2-Mini.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path("/home/m/Code/Squidling")
MODEL_DIR = REPO / "models/Inkling-2-Mini"
ES_WEIGHTS = REPO / "es_runs/rsi_v3/squidling_rsi_v3_best.safetensors"
ES_BIN = REPO / "native/build/apps/es/squidling-es"
BENCH_BIN = REPO / "native/build/apps/bench/ingine-bench"

# Held-out Math Reasoning (12 items, never seen during calibration)
MATH_SUITE = [
    ("Compute 37 * 48. Reply with the final integer inside \\boxed{}.", "1776"),
    ("A rectangle has perimeter 62 cm and length 19 cm. What is its area in square cm? Put the final integer inside \\boxed{}.", "228"),
    ("If 3x + 7 = 40, what is 5x - 9? Put the final integer inside \\boxed{}.", "46"),
    ("A store discounts a $180 jacket by 25%, then applies 10% tax to the discounted price. What is the final price in dollars (exact decimal)? Put it inside \\boxed{}.", "148.5"),
    ("How many integers between 1 and 200 inclusive are divisible by 7? Put the final integer inside \\boxed{}.", "28"),
    ("Three consecutive odd integers sum to 117. What is the largest of the three? Put the final integer inside \\boxed{}.", "41"),
    ("A car drives 150 miles at 50 mph and then 180 miles at 60 mph. What is the total travel time in hours? Put the final integer inside \\boxed{}.", "6"),
    ("What is the remainder when 2^10 is divided by 7? Put the final integer inside \\boxed{}.", "2"),
    ("A jar has 5 red, 7 blue, and 8 green marbles. What percentage of the marbles are blue? Put the integer percentage inside \\boxed{}.", "35"),
    ("Compute 1 + 2 + 3 + ... + 50. Put the final integer inside \\boxed{}.", "1275"),
    ("If f(x) = 2x^2 - 3x + 1, what is f(6)? Put the final integer inside \\boxed{}.", "55"),
    ("A worker earns $24/hour for the first 40 hours and 1.5x for overtime. How much do they earn for 46 hours? Put the integer dollar amount inside \\boxed{}.", "1176"),
]

# Held-out Executable Python Coding (8 items)
CODE_SUITE = [
    (
        "Write a Python function `is_palindrome(s: str) -> bool` that returns True if `s` is a palindrome ignoring case and non-alphanumeric characters. Output only a ```python``` code block.",
        "assert is_palindrome('A man, a plan, a canal: Panama') is True\n"
        "assert is_palindrome('race a car') is False\n"
        "assert is_palindrome('') is True\n",
    ),
    (
        "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` returning the two 0-based indices whose values sum to target. Output only a ```python``` code block.",
        "r = two_sum([2, 7, 11, 15], 9)\nassert sorted(r) == [0, 1]\n"
        "r2 = two_sum([3, 2, 4], 6)\nassert sorted(r2) == [1, 2]\n",
    ),
    (
        "Write a Python function `flatten(nested)` that recursively flattens arbitrarily nested lists into a single flat list. Output only a ```python``` code block.",
        "assert flatten([1, [2, [3, 4], 5], [], 6]) == [1, 2, 3, 4, 5, 6]\n"
        "assert flatten([]) == []\n",
    ),
    (
        "Write a Python function `rle_encode(s: str) -> str` performing run-length encoding (e.g., 'aaabbc' -> 'a3b2c1', '' -> ''). Output only a ```python``` code block.",
        "assert rle_encode('aaabbc') == 'a3b2c1'\n"
        "assert rle_encode('') == ''\n"
        "assert rle_encode('xyz') == 'x1y1z1'\n",
    ),
    (
        "Write a Python function `gcd_list(nums: list[int]) -> int` returning the greatest common divisor of a non-empty list of positive integers. Output only a ```python``` code block.",
        "assert gcd_list([24, 36, 60]) == 12\n"
        "assert gcd_list([7, 13]) == 1\n"
        "assert gcd_list([42]) == 42\n",
    ),
    (
        "Write a Python function `valid_parens(s: str) -> bool` that checks if a string of (), [], {} is validly balanced. Output only a ```python``` code block.",
        "assert valid_parens('({[]})') is True\n"
        "assert valid_parens('([)]') is False\n"
        "assert valid_parens('(((') is False\n"
        "assert valid_parens('') is True\n",
    ),
    (
        "Write a Python function `fib(n: int) -> int` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1) in O(n) time. Output only a ```python``` code block.",
        "assert fib(0) == 0 and fib(1) == 1 and fib(10) == 55 and fib(30) == 832040\n",
    ),
    (
        "Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` grouping anagrams together. Output only a ```python``` code block.",
        "res = group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat'])\n"
        "norm = sorted(sorted(g) for g in res)\n"
        "assert norm == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]\n",
    ),
]

# Held-out Structured JSON / Tool-Call Suite (6 items)
JSON_SUITE = [
    (
        "Output ONLY a valid JSON object (no markdown fences) with keys `tool`='get_weather', `city`='Tokyo', `units`='celsius'.",
        lambda o: o.get("tool") == "get_weather" and o.get("city") == "Tokyo" and o.get("units") == "celsius",
    ),
    (
        "Output ONLY a valid JSON object with keys `action`='create_ticket', `priority`=2, `tags`=['cuda', 'moe'].",
        lambda o: o.get("action") == "create_ticket" and o.get("priority") == 2 and o.get("tags") == ["cuda", "moe"],
    ),
    (
        "Output ONLY a valid JSON array of the first 5 prime numbers in ascending order.",
        lambda o: o == [2, 3, 5, 7, 11],
    ),
    (
        "Output ONLY a valid JSON object mapping 'a'->1, 'b'->2, 'c'->3 with an extra key 'sum' equal to their sum.",
        lambda o: o.get("a") == 1 and o.get("b") == 2 and o.get("c") == 3 and o.get("sum") == 6,
    ),
    (
        "Output ONLY a valid JSON object with `ok`: true, `count`: 0, `items`: [].",
        lambda o: o.get("ok") is True and o.get("count") == 0 and o.get("items") == [],
    ),
    (
        "Output ONLY a valid JSON object representing a SQL query call: `tool`='run_sql', `read_only`=true, `limit`=25.",
        lambda o: o.get("tool") == "run_sql" and o.get("read_only") is True and o.get("limit") == 25,
    ),
]

# Held-out NLL items (disjoint from CALIB_PROMPTS)
HELDOUT_NLL_PROMPTS = [
    "Explain the difference between L1 and L2 regularization in machine learning in three concise sentences.",
    "Derive the closed-form solution for ordinary least squares linear regression in matrix notation.",
    "Describe how flash attention reduces HBM memory reads compared to standard scaled dot-product attention.",
    "Write a short haiku about a submarine gliding beneath Arctic ice.",
]


def check_math(output: str, expected: str) -> bool:
    m = re.findall(r"\\boxed\{([^{}]+)\}", output)
    cand = m[-1].strip() if m else ""
    if not cand:
        nums = re.findall(r"-?\d+(?:\.\d+)?", output)
        cand = nums[-1] if nums else ""
    cand = cand.replace("$", "").replace("%", "").replace(",", "").strip()
    try:
        return abs(float(cand) - float(expected)) < 1e-4
    except Exception:
        return cand == expected


def check_code(output: str, test_code: str) -> bool:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", output, re.S)
    code = m.group(1) if m else output
    full = code + "\n\n" + test_code + "\nprint('PASS')\n"
    try:
        res = subprocess.run([sys.executable, "-c", full], capture_output=True, text=True, timeout=5)
        return res.returncode == 0 and "PASS" in res.stdout
    except Exception:
        return False


def check_json(output: str, validator) -> bool:
    s = output.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return bool(validator(obj))
    except Exception:
        return False


def run_es_eval(label: str, quant_path: Path | None, loop_passes: int, teacher_items=None, enable_thinking: bool = True):
    cmd = [
        str(ES_BIN),
        "--model-dir", str(MODEL_DIR),
        "--es-weights", str(ES_WEIGHTS),
        "--loop-passes", str(loop_passes),
        "--dense-fp8", "--embed-cpu", "--experts-fp4", "4",
        "--kv-loopdelta", "--max-ctx", "4096", "--prefill-chunk", "1024",
    ]
    if quant_path is not None:
        cmd += ["--experts-quant", str(quant_path)]

    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    ready = json.loads(p.stdout.readline())
    assert ready.get("ok"), ready

    def send(req):
        p.stdin.write(json.dumps(req) + "\n")
        p.stdin.flush()
        return json.loads(p.stdout.readline())

    effort = "low" if enable_thinking else "none"
    # 1) Math
    m_res = send({
        "cmd": "generate",
        "enable_thinking": enable_thinking,
        "effort": effort,
        "temperature": 0.0,
        "max_tokens": 512 if enable_thinking else 192,
        "prompts": [q for q, _ in MATH_SUITE],
    })
    m_pass = sum(check_math(r["content"], ans) for r, (_, ans) in zip(m_res["results"], MATH_SUITE))

    # 2) Code
    c_res = send({
        "cmd": "generate",
        "enable_thinking": False,
        "effort": "none",
        "temperature": 0.0,
        "max_tokens": 256,
        "prompts": [q for q, _ in CODE_SUITE],
    })
    c_pass = sum(check_code(r["content"], tst) for r, (_, tst) in zip(c_res["results"], CODE_SUITE))

    # 3) JSON / Tool Calling
    j_res = send({
        "cmd": "generate",
        "enable_thinking": False,
        "effort": "none",
        "temperature": 0.0,
        "max_tokens": 128,
        "prompts": [q for q, _ in JSON_SUITE],
    })
    j_pass = sum(check_json(r["content"], fn) for r, (_, fn) in zip(j_res["results"], JSON_SUITE))

    # 4) Held-out teacher rollouts / NLL (KL divergence vs teacher)
    if teacher_items is None:
        t_gen = send({
            "cmd": "generate",
            "enable_thinking": False,
            "effort": "none",
            "temperature": 0.0,
            "max_tokens": 128,
            "prompts": HELDOUT_NLL_PROMPTS,
        })
        teacher_items = [{"prompt": pr, "content": r["content"]} for pr, r in zip(HELDOUT_NLL_PROMPTS, t_gen["results"])]
    nll_res = send({
        "cmd": "score_nll",
        "enable_thinking": False,
        "effort": "none",
        "items": teacher_items,
    })

    # Speed from generation totals
    tot_tok = m_res["total_tokens"] + c_res["total_tokens"] + j_res["total_tokens"]
    tot_dec = m_res["total_decode_s"] + c_res["total_decode_s"] + j_res["total_decode_s"]
    tps = tot_tok / max(tot_dec, 1e-6)

    send({"cmd": "quit"})
    p.wait(timeout=20)

    total_pass = m_pass + c_pass + j_pass
    total_n = len(MATH_SUITE) + len(CODE_SUITE) + len(JSON_SUITE)
    summary = {
        "label": label,
        "gpu_gb": round(ready["gpu_gb"], 2),
        "math": f"{m_pass}/{len(MATH_SUITE)}",
        "code": f"{c_pass}/{len(CODE_SUITE)}",
        "json": f"{j_pass}/{len(JSON_SUITE)}",
        "total": f"{total_pass}/{total_n}",
        "total_pct": round(100.0 * total_pass / total_n, 1),
        "heldout_nll": round(nll_res["mean_nll"], 5),
        "m1_tok_s": round(tps, 1),
    }
    print(f"\n[{label}] GPU={summary['gpu_gb']:.2f} GB | Math={summary['math']} | Code={summary['code']} | "
          f"JSON={summary['json']} | Total={summary['total']} ({summary['total_pct']}%) | "
          f"Heldout NLL={summary['heldout_nll']:.5f} | M1={summary['m1_tok_s']} tok/s", flush=True)
    return summary, teacher_items


def run_speed_bench(label: str, quant_path: Path | None, loop_passes: int, spec: bool):
    cmd = [
        str(BENCH_BIN),
        "--model-dir", str(MODEL_DIR),
        "--es-weights", str(ES_WEIGHTS),
        "--loop-passes", str(loop_passes),
        "--dense-fp8", "--embed-cpu", "--experts-fp4", "4",
        "--kv-loopdelta", "--max-ctx", "131072",
        "--prefill-chunk", "1024", "--draft-ctx", "8192",
        "--tokens", "256", "--runs", "2",
    ]
    if spec:
        cmd += ["--spec", "--spec-tree", "--spec-threshold", "0.65"]
    if quant_path is not None:
        cmd += ["--experts-quant", str(quant_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    print(f"\n--- ingine-bench [{label}] ({'TREE-SPEC' if spec else 'M1'}) ---")
    print(res.stdout.strip())
    if res.returncode != 0:
        print("STDERR:", res.stderr.strip())
    return res.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop-passes", type=int, default=4)
    ap.add_argument("--packs", type=str, default="inkling2_oq28,inkling2_oq26")
    ap.add_argument("--skip-speed", action="store_true")
    args = ap.parse_args()

    qdir = REPO / "es_runs/quant"
    results = []

    base_sum, teacher_items = run_es_eval(f"UNCOMPRESSED RSI-v3 ({args.loop_passes}P)", None, args.loop_passes)
    results.append(base_sum)

    for name in [p.strip() for p in args.packs.split(",") if p.strip()]:
        qp = qdir / f"{name}.safetensors"
        if not qp.exists():
            print(f"[skip] {qp} not found")
            continue
        s, _ = run_es_eval(f"{name} ({args.loop_passes}P)", qp, args.loop_passes, teacher_items=teacher_items)
        s["delta_nll"] = round(s["heldout_nll"] - base_sum["heldout_nll"], 5)
        s["retention_pct"] = round(100.0 * s["total_pct"] / max(base_sum["total_pct"], 1e-6), 1)
        results.append(s)

    if not args.skip_speed:
        run_speed_bench("UNCOMPRESSED RSI-v3", None, args.loop_passes, spec=True)
        for name in [p.strip() for p in args.packs.split(",") if p.strip()]:
            qp = qdir / f"{name}.safetensors"
            if qp.exists():
                run_speed_bench(name, qp, args.loop_passes, spec=True)

    out_p = qdir / f"bench_report_{args.loop_passes}p.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved benchmark report -> {out_p}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
