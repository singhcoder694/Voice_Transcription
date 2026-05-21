from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import AsyncIterator

from apps.transcript_orchestrator.src.session_manager import SessionManager
from packages.contracts.src.events import TranscriptFinal


@dataclass(slots=True)
class ASRSegment:
    segment_id: str
    text: str
    start_ms: int
    end_ms: int
    confidence: float


class LocalASRClient:
    """
    Prototype ASR client:
    - accepts already-chunked spoken text frames (from mic or stdin),
    - emits interim revisions token-by-token,
    - emits one finalized segment.
    """

    def __init__(self, orchestrator: SessionManager, interim_delay_seconds: float = 0.15) -> None:
        self._orchestrator = orchestrator
        self._interim_delay_seconds = interim_delay_seconds

    async def stream_text_chunk(self, chunk: str) -> TranscriptFinal:
        now_ms = int(time.time() * 1000)
        segment_id = str(uuid.uuid4())
        words = chunk.strip().split()

        partial: list[str] = []
        for idx, word in enumerate(words):
            partial.append(word)
            is_revision = idx > 0
            confidence = min(0.55 + 0.04 * idx, 0.88)
            await self._orchestrator.publish_interim(
                segment_id=segment_id,
                text=" ".join(partial),
                asr_confidence=confidence,
                is_revision=is_revision,
            )
            await asyncio.sleep(self._interim_delay_seconds)

        final_confidence = min(0.72 + 0.01 * len(words), 0.93)
        return await self._orchestrator.publish_final(
            segment_id=segment_id,
            text=" ".join(words),
            start_ms=now_ms,
            end_ms=int(time.time() * 1000),
            asr_confidence=final_confidence,
        )


async def stdin_text_source() -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, input, "speak> ")
        value = line.strip()
        if not value:
            continue
        if value.lower() in {"quit", "exit"}:
            break
        yield value
