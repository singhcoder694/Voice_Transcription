from __future__ import annotations

import asyncio
from dataclasses import dataclass

from packages.contracts.src.events import (
    LectureEvent,
    MathPatchProposed,
    TranscriptFinal,
    TranscriptInterim,
)


@dataclass(slots=True)
class CaptionSegment:
    interim_text: str = ""
    final_text: str = ""
    rendered_latex: str | None = None


class ProjectorCaptionUI:
    def __init__(self) -> None:
        self._segments: dict[str, CaptionSegment] = {}
        self._segment_order: list[str] = []

    def _ensure_segment(self, segment_id: str) -> CaptionSegment:
        if segment_id not in self._segments:
            self._segments[segment_id] = CaptionSegment()
            self._segment_order.append(segment_id)
        return self._segments[segment_id]

    def handle_event(self, event: LectureEvent) -> None:
        if isinstance(event, TranscriptInterim):
            segment = self._ensure_segment(event.segment_id)
            segment.interim_text = event.text
        elif isinstance(event, TranscriptFinal):
            segment = self._ensure_segment(event.segment_id)
            segment.final_text = event.text
            segment.interim_text = ""
        elif isinstance(event, MathPatchProposed) and event.operation.operation == "replace_span":
            segment = self._ensure_segment(event.segment_id)
            segment.rendered_latex = event.operation.replacement_latex

        self.render()

    def render(self) -> None:
        print("\x1b[2J\x1b[H", end="")
        print("=== Live Lecture Captions (Projector) ===")
        for segment_id in self._segment_order[-8:]:
            segment = self._segments[segment_id]
            if segment.final_text:
                print(f"[final] {segment.final_text}")
                if segment.rendered_latex:
                    print(f"  [math ] ${segment.rendered_latex}$")
            elif segment.interim_text:
                print(f"[live ] {segment.interim_text}")
        print("\nType new speech line in edge terminal. 'exit' to stop.")


async def run_projector(queue: asyncio.Queue[LectureEvent], ui: ProjectorCaptionUI) -> None:
    while True:
        event = await queue.get()
        ui.handle_event(event)
