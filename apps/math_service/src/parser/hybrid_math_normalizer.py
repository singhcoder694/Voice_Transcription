from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

from apps.math_service.src.parser.spoken_math_parser import ParsedMathExpression, parse_spoken_math

_WS = re.compile(r"\s+")
_WORD_NUMBERS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


@dataclass(slots=True)
class NormalizedMathResult:
    rewritten_text: str
    latex: str
    confidence: float
    source: str
    fallback_text: str
    start_token: int
    end_token: int


def _normalize(text: str) -> str:
    return _WS.sub(" ", text.strip().lower())


def _idx_range_for_phrase(tokens: list[str], phrase_tokens: list[str]) -> tuple[int, int]:
    if not phrase_tokens:
        return 0, max(0, len(tokens) - 1)
    for i in range(len(tokens) - len(phrase_tokens) + 1):
        if tokens[i : i + len(phrase_tokens)] == phrase_tokens:
            return i, i + len(phrase_tokens) - 1
    return 0, max(0, len(tokens) - 1)


def _normalize_symbol(token: str) -> str:
    return _WORD_NUMBERS.get(token, token)


def _from_spoken_parser(parsed: ParsedMathExpression, rewritten_text: str) -> NormalizedMathResult:
    return NormalizedMathResult(
        rewritten_text=rewritten_text,
        latex=parsed.latex,
        confidence=parsed.confidence,
        source="rule-calculus-v1",
        fallback_text=parsed.fallback_text,
        start_token=parsed.start_token,
        end_token=parsed.end_token,
    )


def _rule_equation_notation(normalized: str, tokens: list[str]) -> Optional[NormalizedMathResult]:
    m = re.search(r"([a-z]) is equal to ([a-z]) of ([a-z])", normalized)
    if m:
        lhs, func, arg = m.groups()
        spoken = m.group(0)
        latex = rf"{lhs}={func}({arg})"
        s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
        return NormalizedMathResult(
            rewritten_text=normalized.replace(spoken, latex),
            latex=latex,
            confidence=0.93,
            source="rule-function-notation-v1",
            fallback_text=spoken,
            start_token=s,
            end_token=e,
        )

    m = re.search(r"([a-z]) is equal to ([^,.;]+?) and ([a-z]) is equal to ([^,.;]+)", normalized)
    if m:
        left_var, left_val, right_var, right_val = m.groups()
        left_val = _normalize_symbol(left_val.strip())
        right_val = _normalize_symbol(right_val.strip())
        spoken = m.group(0)
        latex = rf"{left_var}={left_val},\ {right_var}={right_val}"
        s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
        return NormalizedMathResult(
            rewritten_text=normalized.replace(spoken, latex),
            latex=latex,
            confidence=0.9,
            source="rule-chained-equals-v1",
            fallback_text=spoken,
            start_token=s,
            end_token=e,
        )

    m = re.search(r"([a-z]) is equal to ([a-z0-9]+) to ([a-z]) is equal to ([a-z0-9]+)", normalized)
    if m:
        left_var, left_val, right_var, right_val = m.groups()
        left_val = _normalize_symbol(left_val.strip())
        right_val = _normalize_symbol(right_val.strip())
        spoken = m.group(0)
        latex = rf"{left_var}={left_val}\to {right_var}={right_val}"
        s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
        return NormalizedMathResult(
            rewritten_text=normalized.replace(spoken, latex),
            latex=latex,
            confidence=0.84,
            source="rule-equals-range-v1",
            fallback_text=spoken,
            start_token=s,
            end_token=e,
        )

    m = re.search(r"([a-z]) is equal to ([^,.;]+)", normalized)
    if m:
        lhs, rhs = m.groups()
        rhs = _normalize_symbol(rhs.strip())
        spoken = m.group(0)
        latex = rf"{lhs}={rhs}"
        s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
        return NormalizedMathResult(
            rewritten_text=normalized.replace(spoken, latex),
            latex=latex,
            confidence=0.72,
            source="rule-equals-v1",
            fallback_text=spoken,
            start_token=s,
            end_token=e,
        )

    return None


def _rule_delta(normalized: str, tokens: list[str]) -> Optional[NormalizedMathResult]:
    m = re.search(r"delta (x|y|z|t)", normalized)
    if not m:
        return None
    spoken = m.group(0)
    var = m.group(1)
    latex = rf"\Delta {var}"
    s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
    return NormalizedMathResult(
        rewritten_text=normalized.replace(spoken, latex),
        latex=latex,
        confidence=0.88,
        source="rule-delta-v1",
        fallback_text=spoken,
        start_token=s,
        end_token=e,
    )


def _rule_limit(normalized: str, tokens: list[str]) -> Optional[NormalizedMathResult]:
    m = re.search(r"limit as ([a-z]) approaches ([a-z0-9]+) of (.+)", normalized)
    if not m:
        return None
    var, target, body = m.groups()
    target = _normalize_symbol(target)
    spoken = m.group(0)
    latex = rf"\lim_{{{var}\to {target}}} {body.strip()}"
    s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
    return NormalizedMathResult(
        rewritten_text=normalized.replace(spoken, latex),
        latex=latex,
        confidence=0.9,
        source="rule-limit-v2",
        fallback_text=spoken,
        start_token=s,
        end_token=e,
    )


def _rule_sigma(normalized: str, tokens: list[str]) -> Optional[NormalizedMathResult]:
    m = re.search(
        r"sum from ([a-z]) equals ([a-z0-9]+) to ([a-z0-9]+) of (.+)",
        normalized,
    )
    if not m:
        return None
    idx_var, lower, upper, body = m.groups()
    lower = _normalize_symbol(lower)
    upper = _normalize_symbol(upper)
    body = re.sub(r"\b([a-z]) sub ([a-z0-9]+)\b", r"\1_\2", body.strip())
    spoken = m.group(0)
    latex = rf"\sum_{{{idx_var}={lower}}}^{{{upper}}} {body.strip()}"
    s, e = _idx_range_for_phrase(tokens, spoken.split(" "))
    return NormalizedMathResult(
        rewritten_text=normalized.replace(spoken, latex),
        latex=latex,
        confidence=0.9,
        source="rule-sigma-v1",
        fallback_text=spoken,
        start_token=s,
        end_token=e,
    )


def _call_llm_normalizer(text: str) -> Optional[NormalizedMathResult]:
    """
    Optional fallback for ambiguous phrases.
    Expected endpoint behavior:
      - POST to LLM_MATH_ENDPOINT
      - returns JSON object with keys:
        contains_math, rewritten_text, latex, confidence, fallback_text
    """

    endpoint = os.getenv("LLM_MATH_ENDPOINT", "").strip()
    if not endpoint:
        return None

    payload = {
        "task": "spoken_math_normalization",
        "text": text,
        "instructions": (
            "Return strict JSON. If math exists, normalize spoken math into concise equation text and LaTeX."
        ),
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=6) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    if not isinstance(data, dict):
        return None
    if not data.get("contains_math"):
        return None

    rewritten = str(data.get("rewritten_text", text)).strip()
    latex = str(data.get("latex", "")).strip()
    confidence = float(data.get("confidence", 0.0))
    fallback = str(data.get("fallback_text", text)).strip()

    if not latex or confidence <= 0:
        return None

    tokens = _normalize(text).split(" ")
    s, e = _idx_range_for_phrase(tokens, _normalize(fallback).split(" "))
    return NormalizedMathResult(
        rewritten_text=rewritten,
        latex=latex,
        confidence=max(0.0, min(confidence, 1.0)),
        source="llm-fallback-v1",
        fallback_text=fallback,
        start_token=s,
        end_token=e,
    )


def normalize_spoken_math(text: str, allow_llm_fallback: bool = False) -> Optional[NormalizedMathResult]:
    normalized = _normalize(text)
    tokens = normalized.split(" ")

    parsed = parse_spoken_math(normalized)
    if parsed:
        return _from_spoken_parser(parsed, rewritten_text=normalized)

    for rule in (_rule_equation_notation, _rule_delta, _rule_limit, _rule_sigma):
        result = rule(normalized, tokens)
        if result:
            return result

    if allow_llm_fallback:
        return _call_llm_normalizer(text)

    return None
