"""Deterministic RLVR verifiers for Multi-Step Math & Executable Python Coding benchmarks.

Used by Squidling's Hybrid RSI Harness (`tools/es/rsi_harness.py`) for both training rollouts
and strictly disjoint blind held-out evaluation (3-pass vs 4-pass loop comparison).
"""
from __future__ import annotations

import math
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FINAL_RE = re.compile(r"(?:final answer|answer)\s*(?:is|:|=)\s*([-+]?\d+(?:\.\d+)?)", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_PY_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class MathProblem:
    id: str
    prompt: str
    answer: int


@dataclass
class CodeProblem:
    id: str
    prompt: str
    tests: str


def generate_math_problems(n: int, seed: int) -> list[MathProblem]:
    """Generates `n` diverse multi-step competition/GSM-style arithmetic & number theory problems."""
    rng = random.Random(seed)
    out: list[MathProblem] = []
    for i in range(n):
        kind = i % 6
        if kind == 0:
            # Multi-step linear system word problem
            a = rng.randint(3, 14)
            b = rng.randint(2, 11)
            x = rng.randint(5, 35)
            y = rng.randint(4, 30)
            s1 = a * x + b * y
            s2 = x + y
            if a == b:
                a += 1
                s1 = a * x + b * y
            prompt = (
                f"A homelab cluster has {s2} nodes split between GPU nodes and CPU nodes. "
                f"Each GPU node has {a} cores and each CPU node has {b} cores, for a total of {s1} cores. "
                f"How many GPU nodes are there? Give your final integer inside \\boxed{{...}}."
            )
            ans = x
        elif kind == 1:
            # Modular exponentiation / remainder
            base = rng.choice([3, 5, 7, 11, 13, 17, 19])
            exp = rng.randint(12, 45)
            mod = rng.choice([7, 9, 11, 13, 17])
            if base % mod == 0:
                base += 2
            ans = pow(base, exp, mod)
            prompt = (
                f"Find the remainder when {base}^{exp} is divided by {mod}. "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 2:
            # Sum of arithmetic progression with filter
            start = rng.randint(3, 15)
            step = rng.randint(3, 9)
            cnt = rng.randint(12, 30)
            terms = [start + k * step for k in range(cnt)]
            ans = sum(t for t in terms if t % 2 == 1)
            prompt = (
                f"Consider the arithmetic sequence of {cnt} integers starting at {start} with common difference {step}. "
                f"What is the sum of all odd terms in this sequence? Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 3:
            # Combinatorics / constrained counting
            n_items = rng.randint(6, 11)
            k_pick = rng.randint(2, 4)
            bad = rng.randint(1, min(3, n_items - k_pick))
            ans = math.comb(n_items, k_pick) - math.comb(n_items - bad, k_pick)
            prompt = (
                f"A rack has {n_items} servers, of which {bad} have RTX GPUs and the rest do not. "
                f"In how many ways can you choose {k_pick} servers such that at least one has an RTX GPU? "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 4:
            # Multi-stage rate & discount problem
            p = rng.randint(40, 200) * 5
            d1 = rng.choice([10, 20, 25])
            p1 = p * (100 - d1) // 100
            extra = rng.randint(15, 95)
            qty = rng.randint(2, 7)
            ans = (p1 + extra) * qty
            prompt = (
                f"A workstation component costs ${p}. After a {d1}% discount, a flat ${extra} shipping fee is added per unit. "
                f"What is the total cost in dollars for {qty} units? Put only the final integer inside \\boxed{{...}}."
            )
        else:
            # Quadratic / Diophantine integer evaluation
            r1 = rng.randint(3, 18)
            r2 = rng.randint(4, 19)
            # x^2 - (r1+r2)x + r1*r2 = 0 -> compute r1^2 + r2^2 + r1*r2
            b_sum = r1 + r2
            c_prod = r1 * r2
            ans = r1 * r1 + r2 * r2 + r1 * r2
            prompt = (
                f"Let a and b be the two roots of x^2 - {b_sum}x + {c_prod} = 0. "
                f"Compute a^2 + ab + b^2. Put only the final integer inside \\boxed{{...}}."
            )
        out.append(MathProblem(id=f"math_{seed}_{i:02d}", prompt=prompt, answer=ans))
    return out


def score_math(prob: MathProblem, content: str, reasoning: str = "") -> tuple[float, bool, bool]:
    """Returns (reward in [0, 1], exact_pass, is_repeat_loop)."""
    text = (content or "") + "\n" + (reasoning or "")
    # Detect degenerate repeat loops (e.g., 4-pass unstabilized collapse)
    words = text.split()
    is_rep = False
    if len(words) >= 32:
        uniq_ratio = len(set(words[-32:])) / 32.0
        if uniq_ratio < 0.28:
            is_rep = True
    if is_rep:
        return 0.0, False, True

    # Extract predicted integer
    pred: float | None = None
    boxed = _BOXED_RE.findall(content or "")
    if not boxed:
        boxed = _BOXED_RE.findall(reasoning or "")
    if boxed:
        raw = boxed[-1].replace(",", "").replace("$", "").strip()
        m = _NUM_RE.findall(raw)
        if m:
            try:
                pred = float(m[-1])
            except ValueError:
                pred = None
    if pred is None:
        fm = _FINAL_RE.findall(content or "")
        if fm:
            try:
                pred = float(fm[-1])
            except ValueError:
                pred = None
    if pred is None and content:
        nums = _NUM_RE.findall(content.replace(",", ""))
        if nums:
            try:
                pred = float(nums[-1])
            except ValueError:
                pred = None

    if pred is not None and abs(pred - prob.answer) < 1e-4:
        return 1.0, True, False
    if boxed:
        return 0.1, False, False
    return 0.0, False, False


def get_code_problems() -> tuple[list[CodeProblem], list[CodeProblem]]:
    """Returns (train_problems, blind_eval_problems) for sandboxed Python RLVR."""
    train = [
        CodeProblem(
            id="code_tr_merge_intervals",
            prompt="Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals and returns them sorted by start. Output only a ```python code block.",
            tests=(
                "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
                "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
                "assert merge_intervals([]) == []\n"
                "assert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]\n"
            ),
        ),
        CodeProblem(
            id="code_tr_rle",
            prompt="Write Python functions `rle_encode(s: str) -> str` and `rle_decode(s: str) -> str` for run-length encoding (e.g. 'aaabbc' -> 'a3b2c1'). Output only a ```python code block.",
            tests=(
                "assert rle_encode('aaabbc') == 'a3b2c1'\n"
                "assert rle_encode('') == ''\n"
                "assert rle_decode('a3b2c1') == 'aaabbc'\n"
                "assert rle_decode(rle_encode('xxxxxxxxxxxxxy')) == 'xxxxxxxxxxxxxy'\n"
            ),
        ),
        CodeProblem(
            id="code_tr_ca_step",
            prompt="Write a Python function `step_rule110(cells: list[int]) -> list[int]` that advances a 1D binary cellular automaton by one step using Rule 110 with periodic (wrap-around) boundary conditions. Output only a ```python code block.",
            tests=(
                "assert step_rule110([0,0,0,1,0]) == [0,0,1,1,0]\n"
                "assert step_rule110([1,1,1,1]) == [0,0,0,0]\n"
                "assert step_rule110([0,1,1,0,1]) == [1,1,1,1,1]\n"
            ),
        ),
        CodeProblem(
            id="code_tr_lis",
            prompt="Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) or O(n^2) time. Output only a ```python code block.",
            tests=(
                "assert lis_length([10,9,2,5,3,7,101,18]) == 4\n"
                "assert lis_length([0,1,0,3,2,3]) == 4\n"
                "assert lis_length([7,7,7,7]) == 1\n"
                "assert lis_length([]) == 0\n"
            ),
        ),
        CodeProblem(
            id="code_tr_toposort",
            prompt="Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` returning a valid topological order of nodes `0..n-1` (edge `(u, v)` means `u` before `v`), or `[]` if there is a cycle. Output only a ```python code block.",
            tests=(
                "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)])\n"
                "assert len(o) == 4 and o.index(0) < o.index(1) < o.index(3) and o.index(0) < o.index(2) < o.index(3)\n"
                "assert topo_sort(2, [(0,1),(1,0)]) == []\n"
            ),
        ),
        CodeProblem(
            id="code_tr_conv1d",
            prompt="Write a Python function `conv1d_circular(x: list[float], k: list[float]) -> list[float]` where `len(k)` is odd (radius `r = len(k)//2`) computing `out[i] = sum(x[(i + j - r) % len(x)] * k[j] for j in range(len(k)))`. Output only a ```python code block.",
            tests=(
                "res = conv1d_circular([1.0, 0.0, 0.0, 2.0], [0.25, 0.5, 0.25])\n"
                "assert all(abs(a-b) < 1e-6 for a,b in zip(res, [1.0, 0.25, 0.5, 1.25]))\n"
            ),
        ),
    ]
    blind_eval = [
        CodeProblem(
            id="code_ev_lru",
            prompt="Write a Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returning -1 if absent) and `put(key: int, value: int) -> None` in O(1) average time. Output only a ```python code block.",
            tests=(
                "c = LRUCache(2)\n"
                "c.put(1, 1); c.put(2, 2); assert c.get(1) == 1\n"
                "c.put(3, 3); assert c.get(2) == -1\n"
                "c.put(4, 4); assert c.get(1) == -1 and c.get(3) == 3 and c.get(4) == 4\n"
            ),
        ),
        CodeProblem(
            id="code_ev_gol",
            prompt="Write a Python function `gol_step(grid: list[list[int]]) -> list[list[int]]` that computes one step of Conway's Game of Life on a toroidal (wrap-around) 2D binary grid. Output only a ```python code block.",
            tests=(
                "blinker = [[0,0,0,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,1,0,0],[0,0,0,0,0]]\n"
                "nxt = gol_step(blinker)\n"
                "assert nxt == [[0,0,0,0,0],[0,0,0,0,0],[0,1,1,1,0],[0,0,0,0,0],[0,0,0,0,0]]\n"
                "assert gol_step(nxt) == blinker\n"
            ),
        ),
        CodeProblem(
            id="code_ev_min_window",
            prompt="Write a Python function `min_window(s: str, t: str) -> str` returning the shortest substring of `s` containing all characters of `t` (with multiplicities), or `''` if none exists. Output only a ```python code block.",
            tests=(
                "assert min_window('ADOBECODEBANC', 'ABC') == 'BANC'\n"
                "assert min_window('a', 'a') == 'a'\n"
                "assert min_window('a', 'aa') == ''\n"
            ),
        ),
        CodeProblem(
            id="code_ev_lenia_growth",
            prompt="Write a Python function `lenia_step_1d(a: list[float], kernel: list[float], mu: float, sigma: float, dt: float) -> list[float]` that computes circular convolution `u` of `a` with odd-length `kernel`, applies Gaussian growth `g(u) = 2 * exp(-((u - mu)**2) / (2 * sigma**2)) - 1`, and returns `[min(1.0, max(0.0, a[i] + dt * g(u[i]))) for i in range(len(a))]`. Output only a ```python code block.",
            tests=(
                "import math\n"
                "out = lenia_step_1d([0.5, 0.5, 0.5], [0.25, 0.5, 0.25], 0.5, 0.15, 0.1)\n"
                "assert all(abs(v - 0.6) < 1e-6 for v in out)\n"
                "out2 = lenia_step_1d([0.0, 0.0, 0.0], [0.25, 0.5, 0.25], 0.5, 0.1, 0.5)\n"
                "assert all(abs(v - 0.0) < 1e-6 for v in out2)\n"
            ),
        ),
        CodeProblem(
            id="code_ev_expr_eval",
            prompt="Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` (integer division truncating toward zero). Output only a ```python code block.",
            tests=(
                "assert eval_rpn(['2','1','+','3','*']) == 9\n"
                "assert eval_rpn(['4','13','5','/','+']) == 6\n"
                "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"
            ),
        ),
        CodeProblem(
            id="code_ev_dijkstra",
            prompt="Write a Python function `shortest_paths(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int]` returning shortest distances from `src` to each node `0..n-1` with non-negative weights (`-1` if unreachable). Output only a ```python code block.",
            tests=(
                "assert shortest_paths(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0) == [0,3,1,4]\n"
                "assert shortest_paths(3, [(0,1,2)], 0) == [0,2,-1]\n"
            ),
        ),
    ]
    return train, blind_eval


def score_code(prob: CodeProblem, content: str) -> tuple[float, bool]:
    """Executes extracted Python code against unit tests in a short-timeout subprocess."""
    blocks = _PY_BLOCK_RE.findall(content or "")
    code = blocks[-1] if blocks else (content or "")
    if code.lstrip().startswith("```"):
        lines = code.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        code = "\n".join(lines)
    if not code.strip():
        return 0.0, False
    script = code + "\n\n" + prob.tests + "\nprint('__OK__')\n"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
            tf.write(script)
            tf.flush()
            proc = subprocess.run(
                [sys.executable, tf.name],
                capture_output=True,
                text=True,
                timeout=3.0,
            )
            if proc.returncode == 0 and "__OK__" in proc.stdout:
                return 1.0, True
            # Partial credit if code parses/imports cleanly
            if "SyntaxError" not in proc.stderr:
                return 0.15, False
            return 0.0, False
    except Exception:
        return 0.0, False
