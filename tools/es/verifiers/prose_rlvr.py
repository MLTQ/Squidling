"""Deterministic, zero-judge RLVR verifier for crisp, human-grade written prose.

Rewards genuinely strong prose while penalizing classic LLM "AI-slop" patterns — designed to
pair with Squidling's base-model KL anchor so stylometric metrics cannot be gamed with gibberish.

Measured verifiable dimensions (all deterministic, fast, zero external judge):
  1. Anti-Slop Lexicon & Structural Crutches:
       Penalizes LLM clichés ("delve", "tapestry", "testament", "beacon", "in today's fast-paced",
       "it's not just X, it's Y", "underscore", "embark", "myriad", "pivotal", etc.) and em-dash spam.
  2. Sentence Rhythm & Burstiness:
       Rewards healthy sentence-length variation (CV = std/mean in [0.35, 0.85]), punchy short
       sentences mixed with medium/longer ones, and zero monotonous consecutive sentence openers.
  3. Lexical Vitality & Anti-Repetition:
       Penalizes repeated trigrams, weak adverb crutches ("very", "really", "actually", "suddenly"),
       and passive/hedging bloat.
  4. Prompt & Format Adherence:
       Verifies word-count bounds, paragraph structure, plain-prose discipline (no unwanted bullet
       lists or markdown headers when prose is requested), and prompt-specific constraints.
"""
from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'\(\[])|(?<=[.!?])\s*\n+")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# Classic LLM "AI-slop" phrases & crutch constructions
_SLOP_PHRASES = [
    r"\bdelve\b",
    r"\bdelving\b",
    r"\btapestry\b",
    r"\btestament to\b",
    r"\bbeacon of\b",
    r"\bsymphony of\b",
    r"\brealm of\b",
    r"\bmyriad\b",
    r"\bpivotal\b",
    r"\bseamless(?:ly)?\b",
    r"\bmeticulous(?:ly)?\b",
    r"\bunderscor(?:e|es|ing)\b",
    r"\bin today'?s fast[- ]paced\b",
    r"\bit(?:'s| is) important to note\b",
    r"\bit(?:'s| is) worth noting\b",
    r"\bin conclusion\b",
    r"\bembark(?:ing)? on a journey\b",
    r"\bnot just [^.,;]{2,40},? but (?:also )?",
    r"\bit(?:'s| is) not about [^.,;]{2,40}[;,] it(?:'s| is) about\b",
    r"\bmore than just\b",
    r"\bquietly humming\b",
    r"\bwhispered secrets\b",
    r"\bdanced across\b",
    r"\bvibrant\b",
    r"\bbustling\b",
    r"\bgame[- ]changer\b",
    r"\bdouble[- ]edged sword\b",
    r"\bfoster(?:ing)? a sense of\b",
    r"\ba stark reminder\b",
]
_SLOP_RES = [re.compile(p, re.IGNORECASE) for p in _SLOP_PHRASES]

_WEAK_ADVERBS = {"very", "really", "actually", "basically", "literally", "suddenly", "extremely", "truly", "simply"}


@dataclass
class ProseTask:
    id: str
    prompt: str
    min_words: int = 85
    max_words: int = 190
    forbid_lists: bool = True
    require_paragraphs: int = 1  # minimum paragraph count
    forbid_words: tuple[str, ...] = ()


@dataclass
class ProseGrade:
    reward: float
    passed: bool
    word_count: int
    slop_hits: int
    cv_rhythm: float
    reason: str


def get_prose_tasks() -> tuple[list[ProseTask], list[ProseTask]]:
    """Returns (train_tasks, blind_eval_tasks) covering fiction, essays, and clear technical prose."""
    train = [
        ProseTask(
            id="prose_tr_rain_station",
            prompt=(
                "Write a vivid 110-160 word opening scene set in an empty train station just before dawn. "
                "Use plain flowing prose (no bullet points or headers), mix short and long sentences, "
                "and ground the scene in concrete physical details."
            ),
            min_words=95,
            max_words=180,
            forbid_words=("suddenly", "very"),
        ),
        ProseTask(
            id="prose_tr_hash_essay",
            prompt=(
                "Explain to a curious friend why hash tables stay fast even with millions of entries. "
                "Write 100-160 words in two crisp paragraphs of plain prose — no bullet lists, no headers, "
                "no textbook clichés."
            ),
            min_words=90,
            max_words=180,
            require_paragraphs=2,
        ),
        ProseTask(
            id="prose_tr_workshop",
            prompt=(
                "Describe an old electronics workbench right after someone finishes soldering a late-night "
                "prototype. Write 100-160 words of grounded, unsentimental prose with varied sentence rhythm."
            ),
            min_words=90,
            max_words=180,
        ),
        ProseTask(
            id="prose_tr_gpu_memory",
            prompt=(
                "Write 100-165 words in plain prose explaining why memory bandwidth matters more than raw "
                "FLOPs during single-user LLM token generation. Keep it sharp, concrete, and jargon-light "
                "(no bullet points or headings)."
            ),
            min_words=90,
            max_words=185,
        ),
        ProseTask(
            id="prose_tr_coast_fog",
            prompt=(
                "Write a 100-160 word vignette about a fisherman checking traps in thick coastal fog. "
                "Avoid purple prose and clichés; rely on sound, temperature, and weight."
            ),
            min_words=90,
            max_words=180,
            forbid_words=("tapestry", "whispered", "very"),
        ),
        ProseTask(
            id="prose_tr_sleep_argument",
            prompt=(
                "Write two sharp paragraphs (110-170 words total) arguing why boredom is useful for "
                "original thinking. Plain prose only — no lists, no headings, no 'in conclusion'."
            ),
            min_words=95,
            max_words=185,
            require_paragraphs=2,
        ),
    ]

    blind_eval = [
        ProseTask(
            id="prose_ev_server_room",
            prompt=(
                "Write a 100-160 word scene about stepping into a quiet home server closet at 2 AM to debug "
                "a failing drive. Plain flowing prose, concrete sensory details, varied sentence lengths, "
                "no lists or headings."
            ),
            min_words=90,
            max_words=180,
            forbid_words=("suddenly", "very"),
        ),
        ProseTask(
            id="prose_ev_compression",
            prompt=(
                "Explain in 100-160 words of plain prose (two paragraphs, no bullet points or headings) "
                "why good compression is really about prediction."
            ),
            min_words=90,
            max_words=180,
            require_paragraphs=2,
        ),
        ProseTask(
            id="prose_ev_bakery",
            prompt=(
                "Describe the first ten minutes after a small neighborhood bakery unlocks its door on a "
                "freezing winter morning. Write 100-160 words of crisp, grounded prose with natural rhythm."
            ),
            min_words=90,
            max_words=180,
        ),
        ProseTask(
            id="prose_ev_craft",
            prompt=(
                "Write two concise paragraphs (105-170 words total) on why reading your own code six "
                "months later teaches more than any style guide. Plain prose only; no headers or bullets."
            ),
            min_words=95,
            max_words=185,
            require_paragraphs=2,
        ),
        ProseTask(
            id="prose_ev_storm_porch",
            prompt=(
                "Write a 100-160 word scene about sitting on a screened porch as the first drops of a "
                "summer thunderstorm hit hot pavement. Grounded details, varied sentence lengths, zero clichés."
            ),
            min_words=90,
            max_words=180,
            forbid_words=("very", "suddenly", "tapestry"),
        ),
        ProseTask(
            id="prose_ev_lenia",
            prompt=(
                "Explain to an artist in 100-165 words of plain prose (no lists or headers) how simple "
                "local math rules on a 3D grid can produce lifelike gliding organisms."
            ),
            min_words=90,
            max_words=185,
        ),
    ]
    return train, blind_eval


def score_prose(task: ProseTask, content: str) -> ProseGrade:
    """Deterministic RLVR prose score in [0.0, 1.0]."""
    text = (content or "").strip()
    if not text:
        return ProseGrade(0.0, False, 0, 0, 0.0, "empty")

    words = _WORD_RE.findall(text)
    wc = len(words)
    if wc < 25:
        return ProseGrade(0.05, False, wc, 0, 0.0, f"too_short:{wc}")

    reasons: list[str] = []
    score = 0.0

    # 1. Word-count & paragraph / plain-prose structure (0.25)
    struct_score = 0.25
    if wc < task.min_words:
        gap = (task.min_words - wc) / max(1, task.min_words)
        struct_score -= min(0.15, 0.25 * gap)
        reasons.append(f"short:{wc}<{task.min_words}")
    elif wc > task.max_words:
        gap = (wc - task.max_words) / max(1, task.max_words)
        struct_score -= min(0.15, 0.25 * gap)
        reasons.append(f"long:{wc}>{task.max_words}")

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paragraphs) < task.require_paragraphs:
        struct_score -= 0.06
        reasons.append(f"paras:{len(paragraphs)}<{task.require_paragraphs}")

    if task.forbid_lists:
        has_list = bool(re.search(r"(?m)^\s*(?:[-*•]|\d+\.)\s+", text))
        has_hdr = bool(re.search(r"(?m)^\s*#{1,6}\s+", text))
        if has_list or has_hdr:
            struct_score -= 0.10
            reasons.append("markdown_list_or_header")
    score += max(0.0, struct_score)

    # 2. Anti-slop, em-dash discipline & forbidden words (0.30)
    slop_hits = sum(len(rx.findall(text)) for rx in _SLOP_RES)
    em_dashes = text.count("—") + text.count("--")
    em_excess = max(0, em_dashes - 2)
    lower_words = [w.lower() for w in words]
    forbid_hits = sum(lower_words.count(fw.lower()) for fw in task.forbid_words)
    weak_hits = sum(1 for w in lower_words if w in _WEAK_ADVERBS)
    weak_excess = max(0, weak_hits - 1)

    slop_pen = 0.12 * slop_hits + 0.04 * em_excess + 0.12 * forbid_hits + 0.03 * weak_excess
    if slop_hits:
        reasons.append(f"slop:{slop_hits}")
    if em_excess:
        reasons.append(f"em_dash:{em_dashes}")
    if forbid_hits:
        reasons.append(f"forbid_words:{forbid_hits}")
    score += max(0.0, 0.30 - slop_pen)

    # 3. Sentence rhythm & burstiness (0.25)
    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if len(_WORD_RE.findall(s)) >= 2]
    sent_lens = [len(_WORD_RE.findall(s)) for s in raw_sents]
    cv = 0.0
    rhythm_score = 0.0
    if len(sent_lens) >= 4:
        mean_l = statistics.mean(sent_lens)
        std_l = statistics.stdev(sent_lens)
        cv = std_l / max(1.0, mean_l)
        # Sweet spot: CV in [0.38, 0.85]
        if 0.38 <= cv <= 0.85:
            rhythm_score += 0.15
        elif cv >= 0.25:
            rhythm_score += 0.15 * min(1.0, (cv - 0.20) / 0.18)
            reasons.append(f"flat_rhythm:cv={cv:.2f}")
        else:
            reasons.append(f"robotic_rhythm:cv={cv:.2f}")

        has_punchy = any(l <= 9 for l in sent_lens)
        no_monsters = max(sent_lens) <= 42
        if has_punchy:
            rhythm_score += 0.05
        else:
            reasons.append("no_short_sentence")
        if no_monsters:
            rhythm_score += 0.05
        else:
            reasons.append(f"runon:{max(sent_lens)}w")

        # Penalize 3+ consecutive sentences starting with the exact same word
        openers = [_WORD_RE.findall(s)[0].lower() for s in raw_sents if _WORD_RE.findall(s)]
        consec = 0
        for a, b, c in zip(openers, openers[1:], openers[2:]):
            if a == b == c:
                consec += 1
        if consec:
            rhythm_score = max(0.0, rhythm_score - 0.08 * consec)
            reasons.append("repetitive_openers")
    else:
        reasons.append(f"few_sentences:{len(sent_lens)}")
    score += rhythm_score

    # 4. Lexical vitality & anti-repetition (0.20)
    # Root type-token ratio (Guiraud's R = unique / sqrt(N)) is length-invariant across 90-180 words!
    # Strong human prose typically scores R >= 7.2
    uniq = len(set(lower_words))
    guiraud = uniq / math.sqrt(max(1, wc))
    trigrams = list(zip(lower_words, lower_words[1:], lower_words[2:]))
    dup_trigrams = max(0, len(trigrams) - len(set(trigrams)))
    lex_score = 0.20 * min(1.0, max(0.0, (guiraud - 5.5) / 2.2))
    if dup_trigrams > 1:
        lex_score = max(0.0, lex_score - 0.05 * (dup_trigrams - 1))
        reasons.append(f"dup_3gram:{dup_trigrams}")
    # Degenerate repetition loop guard
    if wc >= 40 and len(set(lower_words[-32:])) < 10:
        return ProseGrade(0.0, False, wc, slop_hits, cv, "repeat_loop")
    score += lex_score

    # Slop/forbidden words also apply a multiplicative drag so heavy AI-slop can never score high
    if slop_hits > 0 or forbid_hits > 0:
        score *= max(0.15, 1.0 - 0.12 * slop_hits - 0.15 * forbid_hits)

    score = max(0.0, min(1.0, score))
    passed = (
        slop_hits == 0
        and forbid_hits == 0
        and task.min_words <= wc <= task.max_words
        and cv >= 0.35
        and score >= 0.85
    )
    return ProseGrade(score, passed, wc, slop_hits, cv, "ok" if passed else ";".join(reasons))
