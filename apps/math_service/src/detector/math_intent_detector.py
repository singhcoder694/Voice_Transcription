from __future__ import annotations

from dataclasses import dataclass


MATH_LEXICON = {
    "integral",
    "derivative",
    "limit",
    "approaches",
    "equals",
    "equal to",
    "f of",
    "delta",
    "sigma",
    "sum from",
    "squared",
    "cubed",
    "fraction",
    "numerator",
    "denominator",
}


@dataclass(slots=True)
class MathIntentResult:
    contains_math: bool
    score: float


def detect_math_intent(text: str) -> MathIntentResult:
    lowered = text.lower()
    hits = sum(1 for token in MATH_LEXICON if token in lowered)
    if hits == 0:
        return MathIntentResult(contains_math=False, score=0.1)
    score = min(0.55 + 0.12 * hits, 0.96)
    return MathIntentResult(contains_math=True, score=score)
