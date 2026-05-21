from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


_WS = re.compile(r"\s+")


@dataclass(slots=True)
class ParsedMathExpression:
    latex: str
    fallback_text: str
    start_token: int
    end_token: int
    confidence: float


def _normalize(text: str) -> str:
    return _WS.sub(" ", text.lower().strip())


def _as_math_symbol(token: str) -> str:
    mapping = {
        "x": "x",
        "y": "y",
        "z": "z",
        "theta": r"\theta",
        "infinity": r"\infty",
        "zero": "0",
        "one": "1",
        "two": "2",
        "pi": r"\pi",
    }
    return mapping.get(token, token)


def parse_spoken_math(text: str) -> Optional[ParsedMathExpression]:
    normalized = _normalize(text)
    tokens = normalized.split(" ")

    m = re.search(r"integral from (\w+) to (\w+) of (.+?) d (x|y|z)", normalized)
    if m:
        lower, upper, body, var = m.groups()
        latex = rf"\int_{{{_as_math_symbol(lower)}}}^{{{_as_math_symbol(upper)}}} {body}\,d{var}"
        return ParsedMathExpression(
            latex=latex,
            fallback_text=m.group(0),
            start_token=normalized.split(" ").index("integral"),
            end_token=len(tokens) - 1,
            confidence=0.9,
        )

    m = re.search(r"integral of (.+?) d (x|y|z)", normalized)
    if m:
        body, var = m.groups()
        latex = rf"\int {body}\,d{var}"
        return ParsedMathExpression(
            latex=latex,
            fallback_text=m.group(0),
            start_token=normalized.split(" ").index("integral"),
            end_token=len(tokens) - 1,
            confidence=0.84,
        )

    m = re.search(r"derivative of (.+?) with respect to (x|y|z)", normalized)
    if m:
        body, var = m.groups()
        latex = rf"\frac{{d}}{{d{var}}}{body}"
        return ParsedMathExpression(
            latex=latex,
            fallback_text=m.group(0),
            start_token=normalized.split(" ").index("derivative"),
            end_token=len(tokens) - 1,
            confidence=0.86,
        )

    m = re.search(r"limit as (x|y|z) approaches (\w+) of (.+)", normalized)
    if m:
        var, target, body = m.groups()
        latex = rf"\lim_{{{var}\to {_as_math_symbol(target)}}} {body}"
        return ParsedMathExpression(
            latex=latex,
            fallback_text=m.group(0),
            start_token=normalized.split(" ").index("limit"),
            end_token=len(tokens) - 1,
            confidence=0.85,
        )

    m = re.search(r"(\w+) squared", normalized)
    if m:
        base = _as_math_symbol(m.group(1))
        latex = rf"{base}^2"
        index = tokens.index(m.group(1))
        return ParsedMathExpression(
            latex=latex,
            fallback_text=m.group(0),
            start_token=index,
            end_token=index + 1,
            confidence=0.7,
        )

    return None
