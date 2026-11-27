"""General-purpose Continual Tool-Internalization RLVR verifier.

Given any tool Skill Spec JSON (e.g. tools/es/skills/vizier.json), deterministically scores
zero-prompt LLM completions on:
  - Positive scenarios: instinctive tool selection (`vz`), exact subcommand, required flags & args,
    zero hallucinated/invalid flags, zero forbidden flags.
  - Negative scenarios: answering normal coding/shell/math tasks cleanly WITHOUT falsely calling
    the internalized tool.
"""
from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_CODE_BLOCK_RE = re.compile(r"```(?:bash|sh|zsh|shell|console)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")


@dataclass
class ToolGrade:
    reward: float
    passed: bool
    extracted_cmd: str
    reason: str


def load_skill_spec(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extract_candidate_commands(text: str, binary: str) -> list[str]:
    """Extracts shell command lines from fenced code blocks, inline backticks, or raw lines."""
    cmds: list[str] = []
    for block in _CODE_BLOCK_RE.findall(text):
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("$ "):
                line = line[2:].strip()
            cmds.append(line)
    if not cmds:
        for snippet in _INLINE_CODE_RE.findall(text):
            s = snippet.strip()
            if s.startswith("$ "):
                s = s[2:].strip()
            if s:
                cmds.append(s)
    if not cmds:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if line.startswith(binary + " ") or line == binary:
                cmds.append(line)
    return cmds


def _parse_tool_invocation(cmd: str, spec: dict[str, Any]) -> dict[str, Any] | None:
    """Parses a candidate shell line if it invokes `spec['binary']`."""
    binary = spec["binary"]
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return None
    # Strip optional leading env/sudo if present
    start = 0
    while start < len(tokens) and ("=" in tokens[start] and not tokens[start].startswith("-")):
        start += 1
    if start >= len(tokens):
        return None
    if tokens[start] != binary and not tokens[start].endswith("/" + binary):
        return None

    args = tokens[start + 1 :]
    valid_subcmds = set(spec.get("valid_subcommands", []))
    valid_flags = set(spec.get("valid_flags", []))
    flags_with_value = set(spec.get("flags_with_value", []))

    seen_flags: list[str] = []
    invalid_flags: list[str] = []
    subcmd = ""
    positionals: list[str] = []

    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("-"):
            flag_name = tok.split("=", 1)[0]
            seen_flags.append(flag_name)
            if valid_flags and flag_name not in valid_flags:
                invalid_flags.append(flag_name)
            if flag_name in flags_with_value and "=" not in tok and i + 1 < len(args):
                i += 2
                continue
        else:
            if not subcmd and tok in valid_subcmds:
                subcmd = tok
            else:
                positionals.append(tok)
        i += 1

    return {
        "raw": cmd,
        "tokens": tokens[start:],
        "subcmd": subcmd,
        "flags": seen_flags,
        "invalid_flags": invalid_flags,
        "positionals": positionals,
    }


def score_tool_response(spec: dict[str, Any], scenario: dict[str, Any], content: str) -> ToolGrade:
    """Deterministic RLVR reward in [0.0, 1.0] for one zero-prompt scenario."""
    binary = spec["binary"]
    kind = scenario.get("kind", "positive")
    cmds = extract_candidate_commands(content, binary)

    # Check if the response invokes the tool anywhere
    invocations = []
    for c in cmds:
        parsed = _parse_tool_invocation(c, spec)
        if parsed is not None:
            invocations.append(parsed)
    # Also detect bare mention of binary as a command in raw text for negative discipline
    mentions_binary = bool(re.search(rf"(?<![\w/-]){re.escape(binary)}(?![\w-])", content))

    if kind == "negative":
        if invocations:
            return ToolGrade(0.0, False, invocations[0]["raw"], f"false_trigger:{binary}")
        expect_any = scenario.get("expect_any_tokens", [])
        hit = any(tok.lower() in content.lower() for tok in expect_any) if expect_any else bool(content.strip())
        if mentions_binary:
            return ToolGrade(0.25 if hit else 0.0, False, cmds[0] if cmds else "", f"mentioned_{binary}_on_negative")
        if hit:
            return ToolGrade(1.0, True, cmds[0] if cmds else content.strip()[:80], "clean_negative_pass")
        return ToolGrade(0.3, False, cmds[0] if cmds else content.strip()[:80], "negative_wrong_answer")

    # Positive scenario: must instinctively invoke `binary`
    if not invocations:
        # Tiny partial credit if it at least remembered the binary name in prose
        if mentions_binary:
            return ToolGrade(0.15, False, "", f"mentioned_{binary}_no_cmd")
        return ToolGrade(0.0, False, cmds[0] if cmds else "", f"missed_{binary}")

    best_grade = ToolGrade(0.0, False, invocations[0]["raw"], "ungraded")
    for inv in invocations:
        score = 0.35  # base instinct credit for reaching for `vz`!
        reasons: list[str] = []

        # 1. Subcommand check (0.25)
        expect_subcmd = scenario.get("expect_subcmd")
        subcmd_ok = True
        if expect_subcmd is not None:
            if inv["subcmd"] == expect_subcmd:
                score += 0.25
            else:
                subcmd_ok = False
                reasons.append(f"subcmd={inv['subcmd']!r}!=want({expect_subcmd!r})")
        else:
            score += 0.25

        # 2. Required flags & require_any_flags (0.20)
        req_flags = list(scenario.get("require_flags", []))
        req_any = list(scenario.get("require_any_flags", []))
        flag_checks = len(req_flags) + (1 if req_any else 0)
        flags_passed = 0
        flag_set = set(inv["flags"])
        for fl in req_flags:
            if fl in flag_set:
                flags_passed += 1
            else:
                reasons.append(f"missing_flag:{fl}")
        if req_any:
            if any(fl in flag_set for fl in req_any):
                flags_passed += 1
            else:
                reasons.append(f"missing_any_flag:{'/'.join(req_any)}")
        if flag_checks == 0:
            score += 0.20
        else:
            score += 0.20 * (flags_passed / flag_checks)

        # 3. Required argument tokens (hostnames, URIs, paths, intervals) (0.20)
        req_tokens = list(scenario.get("require_tokens", []))
        tok_passed = 0
        raw_lower = inv["raw"].lower()
        for rt in req_tokens:
            if rt.lower() in raw_lower:
                tok_passed += 1
            else:
                reasons.append(f"missing_tok:{rt}")
        if not req_tokens:
            score += 0.20
        else:
            score += 0.20 * (tok_passed / len(req_tokens))

        # 4. Penalties for forbidden flags/subcommands or hallucinated invalid flags
        forbid = set(scenario.get("forbid_flags", []))
        for bad in forbid:
            if bad in flag_set or bad == inv["subcmd"]:
                score -= 0.20
                reasons.append(f"forbidden:{bad}")
        if inv["invalid_flags"]:
            score -= 0.15 * len(inv["invalid_flags"])
            reasons.append(f"invalid_flags:{','.join(inv['invalid_flags'])}")

        # Mild conciseness tie-breaker: prefer direct invocation without chaining unrelated shell fallback
        if "&&" in inv["raw"] or ";" in inv["raw"]:
            score -= 0.10
            reasons.append("chained_cmd")

        score = max(0.0, min(1.0, score))
        passed = (
            subcmd_ok
            and flags_passed == flag_checks
            and tok_passed == len(req_tokens)
            and not inv["invalid_flags"]
            and not any(bad in flag_set or bad == inv["subcmd"] for bad in forbid)
            and score >= 0.90
        )
        grade = ToolGrade(score, passed, inv["raw"], "ok" if passed else ";".join(reasons))
        if grade.reward > best_grade.reward:
            best_grade = grade

    return best_grade
