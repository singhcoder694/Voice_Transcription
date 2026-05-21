from __future__ import annotations

import asyncio
import pathlib
import sys
import uuid

# Allow direct execution via `python3 apps/edge_capture/src/main.py`.
ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from apps.caption_web.src.projector_ui import ProjectorCaptionUI, run_projector
from apps.edge_capture.src.asr.local_asr_client import LocalASRClient, stdin_text_source
from apps.math_service.src.service import BalancedMathService
from apps.transcript_orchestrator.src.session_manager import SessionConfig, SessionManager


async def run_demo() -> None:
    orchestrator = SessionManager(SessionConfig(session_id=str(uuid.uuid4())))
    local_asr = LocalASRClient(orchestrator)
    math_service = BalancedMathService(orchestrator)
    ui = ProjectorCaptionUI()

    queue_for_ui = orchestrator.subscribe()
    queue_for_math = orchestrator.subscribe()

    async def math_worker() -> None:
        while True:
            event = await queue_for_math.get()
            # Balanced mode only patches finalized segments.
            if event.type == "TranscriptFinal":
                await math_service.process_final_segment(event)

    ui_task = asyncio.create_task(run_projector(queue_for_ui, ui))
    math_task = asyncio.create_task(math_worker())

    try:
        async for spoken_line in stdin_text_source():
            await local_asr.stream_text_chunk(spoken_line)
    finally:
        ui_task.cancel()
        math_task.cancel()
        await asyncio.gather(ui_task, math_task, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(run_demo())
