"""Countdown arithmetic RLVR benchmark (from arXiv:2509.24372).

Given 4 integers and a target integer, construct an arithmetic expression using +, -, *, /
and each given number at most once (actually exactly once) that evaluates to the target.
"""
from __future__ import annotations

import ast
import operator
import random
import re
from dataclasses import dataclass

_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@dataclass
class CountdownProblem:
    nums: list[int]
    target: int

    def prompt(self) -> str:
        return (
            f"Using the numbers {self.nums}, create an arithmetic expression using only +, -, *, / "
            f"and parentheses that equals {self.target}. Use each number exactly once.\n"
            f"Put your final expression inside <answer>...</answer> tags, e.g. <answer>(10 + 5) * 2</answer>."
        )


def _solve_random(nums: list[int], rng: random.Random) -> int | None:
    vals = list(nums)
    rng.shuffle(vals)
    acc = float(vals[0])
    for x in vals[1:]:
        op = rng.choice(["+", "-", "*", "/"])
        if op == "+":
            acc = acc + x
        elif op == "-":
            acc = acc - x
        elif op == "*":
            acc = acc * x
        elif op == "/":
            if x == 0 or abs(acc % x) > 1e-9:
                return None
            acc = acc / x
    if abs(acc - round(acc)) < 1e-9 and 10 <= round(acc) <= 150:
        return int(round(acc))
    return None


def generate_countdown_dataset(n: int, seed: int = 1337) -> list[CountdownProblem]:
    rng = random.Random(seed)
    out: list[CountdownProblem] = []
    seen: set[tuple[tuple[int, ...], int]] = set()
    while len(out) < n:
        nums = [rng.randint(1, 25) for _ in range(4)]
        target = _solve_random(nums, rng)
        if target is None:
            continue
        key = (tuple(sorted(nums)), target)
        if key in seen:
            continue
        seen.add(key)
        out.append(CountdownProblem(nums=nums, target=target))
    return out


def _safe_eval(expr: str) -> tuple[float, list[int]] | None:
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return None
    used: list[int] = []

    def _visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, bool):
                raise ValueError("bool")
            used.append(int(node.value))
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            l = _visit(node.left)
            r = _visit(node.right)
            if isinstance(node.op, ast.Div) and abs(r) < 1e-12:
                raise ZeroDivisionError
            return float(_OPS[type(node.op)](l, r))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = _visit(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        raise ValueError("unsupported")

    try:
        val = _visit(tree)
    except Exception:
        return None
    return val, used


def score_countdown(prob: CountdownProblem, content: str) -> tuple[float, bool]:
    """Returns (reward in [0, 1], exact_pass)."""
    m = _ANSWER_RE.findall(content)
    if not m:
        return 0.0, False
    expr = m[-1].strip()
    if "=" in expr:
        expr = expr.split("=", 1)[0].strip()
    parsed = _safe_eval(expr)
    if parsed is None:
        return 0.1, False  # format tag present, invalid math
    val, used = parsed
    if sorted(used) != sorted(prob.nums):
        return 0.15, False  # wrong number multiset
    err = abs(val - prob.target)
    if err < 1e-6:
        return 1.0, True
    # Smooth closeness partial credit so ES gets clean signal even before exact match
    closeness = max(0.0, 1.0 - err / max(10.0, float(prob.target)))
    return 0.25 + 0.50 * closeness, False
