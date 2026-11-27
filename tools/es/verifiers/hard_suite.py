"""Hard Competition Math & Hard Algorithmic/Scientific Python RLVR Suite for Overnight Squidling RSI.

Designed so base 3-pass Inkling-2-Mini sits in the ~45-75% range with real room for 4-pass looping,
FP-Solve, analytic self-distillation, and Nullspace-KL EGGROLL ES to produce measurable blind gains.
"""
from __future__ import annotations

import math
import random
from verifiers.math_code import CodeProblem, MathProblem


def _crt2(a1: int, m1: int, a2: int, m2: int) -> int:
    for x in range(m1 * m2):
        if x % m1 == a1 and x % m2 == a2:
            return x
    raise ValueError("no crt solution")


def generate_hard_math_problems(n: int, seed: int) -> list[MathProblem]:
    """Generates `n` AIME/Olympiad-style multi-step competition math problems with exact integer answers."""
    rng = random.Random(seed)
    out: list[MathProblem] = []
    for i in range(n):
        kind = i % 8
        if kind == 0:
            # 3-modulus Chinese Remainder Theorem + sum
            m1, m2, m3 = rng.choice([(7, 11, 13), (5, 9, 11), (7, 9, 13), (5, 7, 13)])
            a1 = rng.randint(1, m1 - 1)
            a2 = rng.randint(1, m2 - 1)
            a3 = rng.randint(1, m3 - 1)
            M = m1 * m2 * m3
            ans = None
            for x in range(1, M + 1):
                if x % m1 == a1 and x % m2 == a2 and x % m3 == a3:
                    ans = x
                    break
            assert ans is not None
            prompt = (
                f"Find the smallest positive integer N that leaves remainder {a1} when divided by {m1}, "
                f"remainder {a2} when divided by {m2}, and remainder {a3} when divided by {m3}. "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 1:
            # Second-order linear recurrence mod M
            c1 = rng.randint(2, 5)
            c2 = rng.randint(1, 4)
            mod = rng.choice([97, 101, 103, 127, 131])
            steps = rng.randint(9, 14)
            u0 = rng.randint(1, 5)
            u1 = rng.randint(2, 7)
            a, b = u0, u1
            for _ in range(steps - 1):
                a, b = b, (c1 * b + c2 * a) % mod
            ans = b
            prompt = (
                f"A sequence is defined by a_0 = {u0}, a_1 = {u1}, and a_n = {c1}*a_{{n-1}} + {c2}*a_{{n-2}} for n >= 2. "
                f"Find the remainder when a_{steps} is divided by {mod}. "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 2:
            # Inclusion-exclusion count with 3 divisors
            limit = rng.randint(250, 900)
            p1, p2, p3 = rng.choice([(3, 5, 7), (2, 5, 9), (3, 4, 7), (4, 5, 7), (3, 7, 11)])
            ans = sum(1 for x in range(1, limit + 1) if (x % p1 != 0 and x % p2 != 0 and x % p3 != 0))
            prompt = (
                f"How many integers from 1 to {limit} inclusive are divisible by NONE of {p1}, {p2}, or {p3}? "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 3:
            # Restricted grid paths avoiding a blocked cell
            W = rng.randint(5, 8)
            H = rng.randint(4, 7)
            bx = rng.randint(2, W - 2)
            by = rng.randint(1, H - 2)
            ans = math.comb(W + H, W) - math.comb(bx + by, bx) * math.comb((W - bx) + (H - by), W - bx)
            prompt = (
                f"A robot starts at (0, 0) and moves only right (+1, 0) or up (0, +1) to reach ({W}, {H}). "
                f"How many distinct paths avoid the damaged tile at ({bx}, {by})? "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 4:
            # Legendre / p-adic valuation of binomial coefficient or factorial product
            N = rng.randint(45, 130)
            p = rng.choice([3, 5, 7])
            def vp(n: int, prime: int) -> int:
                s, d = 0, prime
                while d <= n:
                    s += n // d
                    d *= prime
                return s
            K = rng.randint(15, N - 15)
            ans = vp(N, p) - vp(K, p) - vp(N - K, p)
            prompt = (
                f"What is the largest integer e such that {p}^e divides the binomial coefficient C({N}, {K}) = {N}! / ({K}! * {N - K}!)? "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 5:
            # Divisor-sum / count of positive divisors of a composite power
            e2 = rng.randint(3, 6)
            e3 = rng.randint(2, 5)
            e5 = rng.randint(1, 4)
            # N = 2^e2 * 3^e3 * 5^e5 -> count of even divisors not divisible by 9
            ans = e2 * min(2, e3 + 1) * (e5 + 1)
            prompt = (
                f"Let N = 2^{e2} * 3^{e3} * 5^{e5}. How many positive divisors of N are even and NOT divisible by 9? "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        elif kind == 6:
            # Nested sum of floor(k * a / b)
            M = rng.randint(20, 45)
            a = rng.randint(3, 11)
            b = rng.randint(4, 13)
            if math.gcd(a, b) != 1:
                b += 1
            ans = sum((k * a) // b for k in range(1, M + 1))
            prompt = (
                f"Compute the exact integer sum: sum_{{k=1}}^{{{M}}} floor({a}*k / {b}). "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        else:
            # Diophantine non-negative integer solutions with upper bound (stars & bars + IE)
            S = rng.randint(12, 22)
            U = rng.randint(4, 7)
            ans = 0
            for x in range(U + 1):
                for y in range(U + 1):
                    z = S - x - y
                    if 0 <= z <= U:
                        ans += 1
            prompt = (
                f"How many ordered triples of integers (x, y, z) satisfy x + y + z = {S} with 0 <= x, y, z <= {U}? "
                f"Put only the final integer inside \\boxed{{...}}."
            )
        out.append(MathProblem(id=f"hmath_{seed}_{i:02d}", prompt=prompt, answer=ans))
    return out


def get_hard_code_problems() -> tuple[list[CodeProblem], list[CodeProblem]]:
    """Returns (train_hard_code, blind_eval_hard_code) — genuinely challenging algorithmic + CA/Lenia tasks."""
    train = [
        CodeProblem(
            id="hcode_tr_expr_parser",
            prompt=(
                "Write a Python function `eval_expr(s: str) -> int` that evaluates an arithmetic expression string "
                "containing non-negative integers, `+`, `-`, `*`, `/` (integer division truncating toward zero), "
                "unary minus (e.g. `-(3+2)` or `-4*5`), parentheses, and spaces — WITHOUT using `eval` or `exec`. "
                "Output only a ```python code block."
            ),
            tests=(
                "assert eval_expr('3 + 2 * 2') == 7\n"
                "assert eval_expr(' (1+(4+5+2)-3)+(6+8) ') == 23\n"
                "assert eval_expr('-(3 + 2) * -4 + 7 / -2') == 17\n"
                "assert eval_expr('14 - 3/2') == 13\n"
                "assert eval_expr('-(-5)') == 5\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_regex",
            prompt=(
                "Write a Python function `is_match(s: str, p: str) -> bool` implementing full-string regex matching "
                "supporting `.` (matches any single char) and `*` (matches zero or more of the preceding element), "
                "WITHOUT importing `re`. Must handle overlapping `*` efficiently via DP. Output only a ```python code block."
            ),
            tests=(
                "assert is_match('aa', 'a') is False\n"
                "assert is_match('aa', 'a*') is True\n"
                "assert is_match('ab', '.*') is True\n"
                "assert is_match('aab', 'c*a*b') is True\n"
                "assert is_match('mississippi', 'mis*is*p*.') is False\n"
                "assert is_match('a' * 25 + 'b', 'a*a*a*a*a*a*c') is False\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_fenwick",
            prompt=(
                "Write a Python class `FenwickTree(nums: list[int])` supporting `update(idx: int, val: int) -> None` "
                "(sets `nums[idx] = val`) and `range_sum(left: int, right: int) -> int` (inclusive `[left, right]`) "
                "in O(log n) time. Output only a ```python code block."
            ),
            tests=(
                "ft = FenwickTree([1, 3, 5, 7, 9])\n"
                "assert ft.range_sum(0, 2) == 9\n"
                "ft.update(1, 10)\n"
                "assert ft.range_sum(0, 2) == 16 and ft.range_sum(1, 4) == 31\n"
                "ft.update(4, -5)\n"
                "assert ft.range_sum(3, 4) == 2\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_edit_path",
            prompt=(
                "Write a Python function `min_edit_ops(a: str, b: str) -> tuple[int, list[str]]` returning `(dist, ops)` "
                "where `dist` is the Levenshtein edit distance between `a` and `b` and `ops` is a list of length `dist` "
                "with strings `'ins'`, `'del'`, or `'sub'` describing a valid minimal edit sequence. Output only a ```python code block."
            ),
            tests=(
                "d, ops = min_edit_ops('horse', 'ros')\n"
                "assert d == 3 and len(ops) == 3 and set(ops) <= {'ins','del','sub'}\n"
                "d2, ops2 = min_edit_ops('intention', 'execution')\n"
                "assert d2 == 5 and len(ops2) == 5\n"
                "assert min_edit_ops('abc', 'abc') == (0, [])\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_matpow",
            prompt=(
                "Write a Python function `fib_mod(n: int, mod: int) -> int` computing the n-th Fibonacci number "
                "(`F(0)=0, F(1)=1`) modulo `mod` for `n` up to `10**18` in O(log n) time using matrix exponentiation "
                "or fast doubling. Output only a ```python code block."
            ),
            tests=(
                "assert fib_mod(0, 1000) == 0 and fib_mod(1, 1000) == 1 and fib_mod(10, 1000) == 55\n"
                "assert fib_mod(100, 1000000007) == 687995182\n"
                "assert fib_mod(10**18, 1000000007) == 209783453\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_bellman",
            prompt=(
                "Write a Python function `shortest_or_neg_cycle(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int] | None` "
                "using Bellman-Ford. Return shortest distances from `src` (`10**18` for unreachable nodes), OR return `None` "
                "if a negative-weight cycle is reachable from `src`. (Ignore negative cycles unreachable from `src`.) "
                "Output only a ```python code block."
            ),
            tests=(
                "assert shortest_or_neg_cycle(4, [(0,1,4),(0,2,5),(2,1,-3),(1,3,2)], 0) == [0, 2, 5, 4]\n"
                "assert shortest_or_neg_cycle(3, [(0,1,1),(1,2,-1),(2,0,-1)], 0) is None\n"
                "assert shortest_or_neg_cycle(4, [(0,1,2),(2,3,-1),(3,2,-1)], 0) == [0, 2, 10**18, 10**18]\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_lenia_2d",
            prompt=(
                "Write a Python function `lenia_2d_potential(grid: list[list[float]], kernel: list[list[float]]) -> list[list[float]]` "
                "that computes the 2D toroidal (wrap-around) circular convolution of `grid` (H x W) with odd-sized `kernel` (KH x KW), "
                "where kernel center `(KH//2, KW//2)` aligns with `(r, c)`. Output only a ```python code block."
            ),
            tests=(
                "g = [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]\n"
                "k = [[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]]\n"
                "out = lenia_2d_potential(g, k)\n"
                "assert abs(out[0][1] - 0.25) < 1e-6 and abs(out[0][2] - 0.25) < 1e-6 and abs(out[1][0] - 0.25) < 1e-6 and abs(out[2][0] - 0.25) < 1e-6 and abs(out[0][0]) < 1e-6\n"
            ),
        ),
        CodeProblem(
            id="hcode_tr_nca_transfer",
            prompt=(
                "Write a Python function `genetic_blend(state_a: list[float], state_b: list[float], genome_a: list[float], genome_b: list[float], alpha: float) -> tuple[list[float], list[float]]` "
                "for an NCA lifeform interaction: compute cosine similarity `sim` between `state_a` and `state_b` (0.0 if either norm is 0); "
                "if `sim <= 0`, return copies of `(genome_a, genome_b)` unchanged; else let `w = alpha * sim`, and return "
                "`new_a[i] = (1-w)*genome_a[i] + w*genome_b[i]` and `new_b[i] = (1-w)*genome_b[i] + w*genome_a[i]`. Output only a ```python code block."
            ),
            tests=(
                "na, nb = genetic_blend([1.0, 0.0], [1.0, 0.0], [0.0, 2.0], [4.0, 0.0], 0.25)\n"
                "assert all(abs(x-y)<1e-6 for x,y in zip(na, [1.0, 1.5]))\n"
                "assert all(abs(x-y)<1e-6 for x,y in zip(nb, [3.0, 0.5]))\n"
                "na2, nb2 = genetic_blend([1.0, 0.0], [-1.0, 0.0], [1.0], [5.0], 0.5)\n"
                "assert na2 == [1.0] and nb2 == [5.0]\n"
            ),
        ),
    ]

    blind_eval = [
        CodeProblem(
            id="hcode_ev_sliding_median",
            prompt=(
                "Write a Python function `sliding_median(nums: list[int], k: int) -> list[float]` returning the median "
                "of every contiguous window of length `k` in `nums`. Must run in O(n log k) or fast enough for n=2000, k=50. "
                "Output only a ```python code block."
            ),
            tests=(
                "assert sliding_median([1,3,-1,-3,5,3,6,7], 3) == [1.0,-1.0,-1.0,3.0,5.0,6.0]\n"
                "assert sliding_median([1,2,3,4], 2) == [1.5, 2.5, 3.5]\n"
                "res = sliding_median(list(range(2000)), 51)\n"
                "assert len(res) == 1950 and res[0] == 25.0 and res[-1] == 1974.0\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_2sat",
            prompt=(
                "Write a Python function `solve_2sat(n: int, clauses: list[tuple[int, int]]) -> list[bool] | None` where "
                "variables are 1..n, positive `k` means `x_k` and negative `-k` means `not x_k`, and each clause `(a, b)` means `a OR b`. "
                "Return a 0-indexed list of `n` booleans satisfying all clauses, or `None` if unsatisfiable. Output only a ```python code block."
            ),
            tests=(
                "sol = solve_2sat(3, [(1, 2), (-1, 3), (-2, -3), (1, 3)])\n"
                "assert sol is not None and len(sol) == 3\n"
                "def chk(s, cl): return all((s[a-1] if a>0 else not s[-a-1]) or (s[b-1] if b>0 else not s[-b-1]) for a,b in cl)\n"
                "assert chk(sol, [(1, 2), (-1, 3), (-2, -3), (1, 3)])\n"
                "assert solve_2sat(2, [(1, 2), (1, -2), (-1, 2), (-1, -2)]) is None\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_dag_longest",
            prompt=(
                "Write a Python function `longest_dag_path(n: int, edges: list[tuple[int, int, int]]) -> int` returning "
                "the maximum total weight of any directed path in a weighted DAG on nodes `0..n-1` (edge weights may be negative; "
                "a single-node path has weight 0). Output only a ```python code block."
            ),
            tests=(
                "assert longest_dag_path(5, [(0,1,3),(0,2,2),(1,3,4),(2,3,6),(3,4,-1)]) == 8\n"
                "assert longest_dag_path(3, [(0,1,-5),(1,2,-2)]) == 0\n"
                "assert longest_dag_path(4, [(0,1,1),(1,2,2),(2,3,3),(0,3,5)]) == 6\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_wildcard_trie",
            prompt=(
                "Write a Python class `WildcardDict` with `add(word: str) -> None` and `search(pattern: str) -> bool` "
                "where `.` in `pattern` matches any single character. Output only a ```python code block."
            ),
            tests=(
                "d = WildcardDict()\n"
                "for w in ['bad', 'dad', 'mad', 'pad']: d.add(w)\n"
                "assert d.search('pad') is True and d.search('.ad') is True and d.search('b..') is True\n"
                "assert d.search('b.') is False and d.search('b...') is False\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_lenia_3d_ring",
            prompt=(
                "Write a Python function `make_3d_shell_kernel(radius: int, mu: float, sigma: float) -> list[list[list[float]]]` "
                "building a `(2*radius+1)^3` normalized 3D Lenia shell kernel: for offset `(dz, dy, dx)` in `[-radius, radius]`, "
                "`r = sqrt(dz^2 + dy^2 + dx^2) / radius`; if `r > 1.0`, weight is `0.0`, else `exp(-((r - mu)**2) / (2 * sigma**2))`. "
                "Normalize all weights so their total sum is `1.0`. Output only a ```python code block."
            ),
            tests=(
                "k = make_3d_shell_kernel(2, 0.5, 0.15)\n"
                "assert len(k) == 5 and len(k[0]) == 5 and len(k[0][0]) == 5\n"
                "tot = sum(k[z][y][x] for z in range(5) for y in range(5) for x in range(5))\n"
                "assert abs(tot - 1.0) < 1e-6\n"
                "assert k[0][0][0] == 0.0\n"
                "assert k[2][2][3] > k[2][2][2]\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_segtree",
            prompt=(
                "Write a Python class `LazySegTree(nums: list[int])` supporting `range_add(l: int, r: int, delta: int) -> None` "
                "(adds `delta` to all indices in `[l, r]` inclusive) and `range_max(l: int, r: int) -> int` in O(log n) time. "
                "Output only a ```python code block."
            ),
            tests=(
                "st = LazySegTree([2, 1, 5, 3, 4])\n"
                "assert st.range_max(0, 4) == 5\n"
                "st.range_add(1, 3, 4)\n"
                "assert st.range_max(0, 4) == 9 and st.range_max(0, 1) == 5 and st.range_max(3, 4) == 7\n"
                "st.range_add(0, 4, -3)\n"
                "assert st.range_max(2, 4) == 6\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_interval_union",
            prompt=(
                "Write a Python function `rect_union_area(rects: list[tuple[int, int, int, int]]) -> int` returning "
                "the exact total area covered by axis-aligned rectangles `(x1, y1, x2, y2)` with `x1 < x2, y1 < y2`. "
                "Output only a ```python code block."
            ),
            tests=(
                "assert rect_union_area([(0,0,2,2),(1,0,2,3),(1,0,3,1)]) == 6\n"
                "assert rect_union_area([(0,0,10,10),(2,2,8,8)]) == 100\n"
                "assert rect_union_area([]) == 0\n"
            ),
        ),
        CodeProblem(
            id="hcode_ev_lru_ttl",
            prompt=(
                "Write a Python class `TTLCache(capacity: int)` with `put(key: int, val: int, now: int, ttl: int) -> None` "
                "(expires at `now + ttl`, inclusive: expired if `query_now >= expiry`) and `get(key: int, now: int) -> int` "
                "(returns -1 if missing or expired; otherwise marks as most-recently-used and returns value). "
                "When inserting a new key at full capacity, first evict any expired keys at `now`; if still full, evict the LRU live key. "
                "Output only a ```python code block."
            ),
            tests=(
                "c = TTLCache(2)\n"
                "c.put(1, 10, now=0, ttl=5); c.put(2, 20, now=1, ttl=10)\n"
                "assert c.get(1, now=4) == 10 and c.get(1, now=5) == -1\n"
                "c.put(3, 30, now=5, ttl=10)\n"
                "assert c.get(2, now=6) == 20 and c.get(3, now=6) == 30\n"
                "c.put(4, 40, now=7, ttl=10)\n"
                "assert c.get(2, now=7) == -1 and c.get(3, now=7) == 30 and c.get(4, now=7) == 40\n"
            ),
        ),
    ]
    return train, blind_eval
