from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional, Union


class ConfidenceTier(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(slots=True)
class ConfidenceBundle:
    asr: float
    math: Optional[float] = None
    tier: ConfidenceTier = ConfidenceTier.MEDIUM

    def validate(self) -> None:
        if not 0.0 <= self.asr <= 1.0:
            raise ValueError("asr confidence must be in [0, 1]")
        if self.math is not None and not 0.0 <= self.math <= 1.0:
            raise ValueError("math confidence must be in [0, 1]")


@dataclass(slots=True)
class EventMeta:
    session_id: str
    event_id: str
    seq: int
    emitted_at_ms: int
    source: Literal[
        "edge-local-asr",
        "cloud-asr",
        "orchestrator",
        "math-service",
        "caption-web",
    ]


@dataclass(slots=True)
class TranscriptToken:
    token: str
    start_ms: int
    end_ms: int


@dataclass(slots=True)
class TranscriptInterim:
    meta: EventMeta = field()
    segment_id: str = field()
    text: str = field()
    confidence: ConfidenceBundle = field()
    tokens: list[TranscriptToken] = field(default_factory=list)
    is_revision: bool = False
    type: Literal["TranscriptInterim"] = field(default="TranscriptInterim", init=False)


@dataclass(slots=True)
class TranscriptFinal:
    meta: EventMeta = field()
    segment_id: str = field()
    text: str = field()
    confidence: ConfidenceBundle = field()
    finalized_at_ms: int = 0
    start_ms: int = 0
    end_ms: int = 0
    tokens: list[TranscriptToken] = field(default_factory=list)
    supersedes_segment_id: Optional[str] = None
    type: Literal["TranscriptFinal"] = field(default="TranscriptFinal", init=False)


@dataclass(slots=True)
class ReplaceSpanPatch:
    operation: Literal["replace_span"] = "replace_span"
    patch_id: str = ""
    segment_id: str = ""
    start_token: int = 0
    end_token: int = 0
    replacement_latex: str = ""
    replacement_mathml: Optional[str] = None
    fallback_text: str = ""


@dataclass(slots=True)
class RollbackPatch:
    operation: Literal["rollback_to_text"] = "rollback_to_text"
    patch_id: str = ""
    segment_id: str = ""
    span_id: str = ""
    fallback_text: str = ""
    reason: Literal["low_confidence", "invalid_parse", "manual_override"] = "low_confidence"


MathPatchOperation = Union[ReplaceSpanPatch, RollbackPatch]


@dataclass(slots=True)
class MathPatchProposed:
    meta: EventMeta = field()
    segment_id: str = field()
    confidence: ConfidenceBundle = field()
    operation: MathPatchOperation = field(default_factory=ReplaceSpanPatch)
    parser_version: str = "math-v1"
    type: Literal["MathPatchProposed"] = field(default="MathPatchProposed", init=False)


@dataclass(slots=True)
class MathPatchApplied:
    meta: EventMeta = field()
    segment_id: str = field()
    patch_id: str = field()
    applied: bool = True
    reason: Optional[str] = None
    type: Literal["MathPatchApplied"] = field(default="MathPatchApplied", init=False)


@dataclass(slots=True)
class TranscriptCorrected:
    meta: EventMeta = field()
    segment_id: str = field()
    previous_text: str = field()
    corrected_text: str = field()
    confidence: ConfidenceBundle = field()
    type: Literal["TranscriptCorrected"] = field(default="TranscriptCorrected", init=False)


LectureEvent = Union[
    TranscriptInterim,
    TranscriptFinal,
    MathPatchProposed,
    MathPatchApplied,
    TranscriptCorrected,
]


def confidence_tier(score: float) -> ConfidenceTier:
    if score >= 0.8:
        return ConfidenceTier.HIGH
    if score >= 0.5:
        return ConfidenceTier.MEDIUM
    return ConfidenceTier.LOW
