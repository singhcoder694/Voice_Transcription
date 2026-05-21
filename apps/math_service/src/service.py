from __future__ import annotations

import asyncio
import os
import uuid

from apps.math_service.src.detector.math_intent_detector import detect_math_intent
from apps.math_service.src.parser.hybrid_math_normalizer import normalize_spoken_math
from apps.transcript_orchestrator.src.session_manager import SessionManager
from packages.contracts.src.events import (
    ConfidenceBundle,
    MathPatchProposed,
    ReplaceSpanPatch,
    TranscriptFinal,
    confidence_tier,
)


class BalancedMathService:
    """
    Balanced mode:
    - Show stable plain text first.
    - Apply math patch shortly after, only when confidence is high enough.
    """

    def __init__(self, orchestrator: SessionManager, patch_delay_seconds: float = 0.8) -> None:
        self._orchestrator = orchestrator
        self._patch_delay_seconds = patch_delay_seconds
        self._allow_llm_fallback = os.getenv("MATH_LLM_FALLBACK_ENABLED", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }

    async def process_final_segment(self, event: TranscriptFinal) -> None:
        intent = detect_math_intent(event.text)
        if not intent.contains_math:
            return

        normalized = normalize_spoken_math(event.text, allow_llm_fallback=self._allow_llm_fallback)
        if not normalized:
            return

        math_conf = min(normalized.confidence, intent.score)
        if math_conf < 0.65:
            return

        await asyncio.sleep(self._patch_delay_seconds)
        operation = ReplaceSpanPatch(
            patch_id=str(uuid.uuid4()),
            segment_id=event.segment_id,
            start_token=normalized.start_token,
            end_token=normalized.end_token,
            replacement_latex=normalized.latex,
            fallback_text=normalized.fallback_text,
        )
        confidence = ConfidenceBundle(
            asr=event.confidence.asr,
            math=math_conf,
            tier=confidence_tier(min(event.confidence.asr, math_conf)),
        )
        patch = MathPatchProposed(
            meta=self._orchestrator.build_meta("math-service"),
            segment_id=event.segment_id,
            operation=operation,
            confidence=confidence,
            parser_version=normalized.source,
        )
        await self._orchestrator.publish_math_patch(patch)
