from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import AsyncIterator, Literal

from packages.contracts.src.events import (
    ConfidenceBundle,
    LectureEvent,
    MathPatchApplied,
    MathPatchProposed,
    TranscriptFinal,
    TranscriptInterim,
    confidence_tier,
    EventMeta,
)


@dataclass(slots=True)
class SessionConfig:
    session_id: str


class SessionManager:
    def __init__(self, config: SessionConfig) -> None:
        self._config = config
        self._seq = 0
        self._subscribers: list[asyncio.Queue[LectureEvent]] = []

    def subscribe(self) -> asyncio.Queue[LectureEvent]:
        queue: asyncio.Queue[LectureEvent] = asyncio.Queue()
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[LectureEvent]) -> None:
        if queue in self._subscribers:
            self._subscribers.remove(queue)

    def build_meta(
        self,
        source: Literal["edge-local-asr", "cloud-asr", "orchestrator", "math-service", "caption-web"],
    ) -> EventMeta:
        self._seq += 1
        return EventMeta(
            session_id=self._config.session_id,
            event_id=str(uuid.uuid4()),
            seq=self._seq,
            emitted_at_ms=int(time.time() * 1000),
            source=source,
        )

    async def publish(self, event: LectureEvent) -> None:
        for subscriber in self._subscribers:
            await subscriber.put(event)

    async def publish_interim(
        self,
        segment_id: str,
        text: str,
        asr_confidence: float,
        is_revision: bool,
    ) -> TranscriptInterim:
        confidence = ConfidenceBundle(asr=asr_confidence, tier=confidence_tier(asr_confidence))
        confidence.validate()
        event = TranscriptInterim(
            meta=self.build_meta("edge-local-asr"),
            segment_id=segment_id,
            text=text,
            confidence=confidence,
            is_revision=is_revision,
        )
        await self.publish(event)
        return event

    async def publish_final(
        self,
        segment_id: str,
        text: str,
        start_ms: int,
        end_ms: int,
        asr_confidence: float,
    ) -> TranscriptFinal:
        confidence = ConfidenceBundle(asr=asr_confidence, tier=confidence_tier(asr_confidence))
        confidence.validate()
        now_ms = int(time.time() * 1000)
        event = TranscriptFinal(
            meta=self.build_meta("edge-local-asr"),
            segment_id=segment_id,
            text=text,
            finalized_at_ms=now_ms,
            start_ms=start_ms,
            end_ms=end_ms,
            confidence=confidence,
        )
        await self.publish(event)
        return event

    async def publish_math_patch(self, proposed: MathPatchProposed) -> None:
        await self.publish(proposed)
        applied = MathPatchApplied(
            meta=self.build_meta("caption-web"),
            segment_id=proposed.segment_id,
            patch_id=proposed.operation.patch_id,
            applied=True,
        )
        await self.publish(applied)


async def iter_events(queue: asyncio.Queue[LectureEvent]) -> AsyncIterator[LectureEvent]:
    while True:
        yield await queue.get()
