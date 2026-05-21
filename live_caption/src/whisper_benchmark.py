"""Plain Whisper benchmark pipeline (ground-truth reference).

This pipeline taps the same microphone audio as the live caption but
runs **only** Whisper, on simple fixed-size windows, with no Vosk and no
live partials. It's intentionally slower and not streaming - the point
is to show what Whisper alone hears so you can compare it against the
live (Vosk-driven) captions and see whether mistakes come from Vosk's
small model or from something deeper in the audio.

Frames are only consumed when ``enabled`` is True, so the pipeline can
sit idle (essentially free) while the user has the comparison panel
hidden, and start fresh the moment they toggle it on.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import (
    DEFAULT_STT_MODEL,
    WHISPER_TARGET_SAMPLE_RATE,
)
from .stt_engine import STTEngineUnavailable, normalize_audio, transcribe_chunk


logger = logging.getLogger(__name__)


DEFAULT_BENCHMARK_WINDOW_SECONDS = 5.0
DEFAULT_BENCHMARK_OVERLAP_SECONDS = 0.5
MAX_BENCHMARK_SEGMENTS = 40


@dataclass
class BenchmarkSegment:
    index: int
    start_seconds: float
    end_seconds: float
    text: str


@dataclass
class BenchmarkSnapshot:
    enabled: bool
    segments: list[BenchmarkSegment]
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class _BenchmarkJob:
    index: int
    start_seconds: float
    end_seconds: float
    audio_16k_mono_f32: np.ndarray


class _BenchmarkWorker:
    """Background thread that pops windows and runs Whisper on them."""

    def __init__(
        self,
        model_name: str,
        *,
        on_segment,
        on_error,
    ) -> None:
        self.model_name = model_name
        self.on_segment = on_segment
        self.on_error = on_error
        self.jobs: "queue.Queue[_BenchmarkJob | None]" = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run, daemon=True, name="WhisperBenchmark"
        )
        self.jobs_done = 0

    @property
    def is_alive(self) -> bool:
        return self.thread.is_alive()

    def start(self) -> "_BenchmarkWorker":
        if not self.thread.is_alive():
            self.thread.start()
        return self

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            pass

    def enqueue(self, job: _BenchmarkJob) -> None:
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            try:
                self.jobs.get_nowait()
            except queue.Empty:
                pass
            try:
                self.jobs.put_nowait(job)
            except queue.Full:
                pass

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                job = self.jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            if job is None:
                continue

            try:
                text = transcribe_chunk(
                    job.audio_16k_mono_f32,
                    sample_rate=WHISPER_TARGET_SAMPLE_RATE,
                    model_name=self.model_name,
                )
            except STTEngineUnavailable as exc:
                self.on_error(str(exc))
                self.stop_event.set()
                continue
            except Exception as exc:  # pragma: no cover - runtime dependent
                self.on_error(f"Whisper benchmark transcription failed: {exc}")
                continue

            self.jobs_done += 1
            text = text.strip()
            if text:
                self.on_segment(
                    BenchmarkSegment(
                        index=job.index,
                        start_seconds=job.start_seconds,
                        end_seconds=job.end_seconds,
                        text=text,
                    )
                )


class WhisperBenchmarkPipeline:
    """Plain-Whisper baseline pipeline.

    Mirrors :class:`WhisperLivePipeline`'s API surface (``add_frame``,
    ``snapshot``, ``reset``, ``stop``) so the same WebRTC callback can
    route frames to both. While ``enabled`` is False the pipeline drops
    frames immediately and the worker idles.
    """

    def __init__(
        self,
        *,
        whisper_model_name: str = DEFAULT_STT_MODEL,
        window_seconds: float = DEFAULT_BENCHMARK_WINDOW_SECONDS,
        overlap_seconds: float = DEFAULT_BENCHMARK_OVERLAP_SECONDS,
        max_segments: int = MAX_BENCHMARK_SEGMENTS,
        enabled: bool = False,
    ) -> None:
        self.whisper_model_name = whisper_model_name
        self.window_seconds = float(window_seconds)
        self.overlap_seconds = max(0.0, min(float(overlap_seconds), self.window_seconds * 0.5))
        self.max_segments = max_segments

        self._lock = threading.Lock()
        self._enabled = bool(enabled)
        self._chunks: list[np.ndarray] = []
        self._sample_count = 0
        self._segments: list[BenchmarkSegment] = []
        self._next_window_index = 1
        self._enabled_at: float | None = time.monotonic() if enabled else None
        self._samples_streamed = 0
        self._frames_seen = 0
        self._frames_dropped = 0
        self._error_log: list[str] = []

        self._worker = _BenchmarkWorker(
            whisper_model_name,
            on_segment=self._append_segment,
            on_error=self._record_error,
        ).start()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool, *, reset_on_enable: bool = True) -> None:
        with self._lock:
            now_enabled = bool(enabled)
            was_enabled = self._enabled
            self._enabled = now_enabled

            if now_enabled and not was_enabled:
                if reset_on_enable:
                    self._reset_locked()
                self._enabled_at = time.monotonic()
            elif not now_enabled and was_enabled:
                self._chunks.clear()
                self._sample_count = 0

    def add_frame(self, frame: Any) -> None:
        if not self._enabled:
            return

        sample_rate = int(getattr(frame, "sample_rate", 48_000) or 48_000)
        from .audio_capture import _frame_to_mono_float32

        mono = _frame_to_mono_float32(frame)
        if mono.size == 0:
            with self._lock:
                self._frames_dropped += 1
            return

        mono_16k = normalize_audio(mono, sample_rate=sample_rate)
        if mono_16k.size == 0:
            with self._lock:
                self._frames_dropped += 1
            return

        target_samples = int(WHISPER_TARGET_SAMPLE_RATE * self.window_seconds)

        with self._lock:
            self._frames_seen += 1
            self._samples_streamed += int(mono_16k.size)
            self._chunks.append(mono_16k)
            self._sample_count += int(mono_16k.size)

            if self._sample_count < target_samples:
                return

            window = np.concatenate(self._chunks, axis=0).astype(np.float32, copy=False)

            overlap_samples = int(WHISPER_TARGET_SAMPLE_RATE * self.overlap_seconds)
            if overlap_samples > 0 and window.shape[0] > overlap_samples:
                tail = window[-overlap_samples:]
                self._chunks = [tail]
                self._sample_count = int(tail.shape[0])
            else:
                self._chunks = []
                self._sample_count = 0

            window_index = self._next_window_index
            self._next_window_index += 1

            stream_end = self._samples_streamed / WHISPER_TARGET_SAMPLE_RATE
            stream_start = max(0.0, stream_end - self.window_seconds)

        self._worker.enqueue(
            _BenchmarkJob(
                index=window_index,
                start_seconds=stream_start,
                end_seconds=stream_end,
                audio_16k_mono_f32=window,
            )
        )

    def reset(self) -> None:
        with self._lock:
            self._reset_locked()

    def _reset_locked(self) -> None:
        self._chunks.clear()
        self._sample_count = 0
        self._segments.clear()
        self._next_window_index = 1
        self._samples_streamed = 0

    def stop(self) -> None:
        self._worker.stop()

    def _append_segment(self, segment: BenchmarkSegment) -> None:
        with self._lock:
            self._segments.append(segment)
            if len(self._segments) > self.max_segments:
                del self._segments[: -self.max_segments]

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._error_log.append(message)
            if len(self._error_log) > 16:
                del self._error_log[:-16]

    def drain_errors(self) -> list[str]:
        with self._lock:
            errors = self._error_log
            self._error_log = []
            return errors

    def snapshot(self) -> BenchmarkSnapshot:
        with self._lock:
            return BenchmarkSnapshot(
                enabled=self._enabled,
                segments=[
                    BenchmarkSegment(
                        index=s.index,
                        start_seconds=s.start_seconds,
                        end_seconds=s.end_seconds,
                        text=s.text,
                    )
                    for s in self._segments
                ],
                stats={
                    "enabled": self._enabled,
                    "frames_seen": self._frames_seen,
                    "frames_dropped": self._frames_dropped,
                    "segments_done": len(self._segments),
                    "worker_jobs_done": self._worker.jobs_done,
                    "pending_jobs": self._worker.jobs.qsize(),
                    "worker_alive": self._worker.is_alive,
                    "buffered_seconds": self._sample_count / WHISPER_TARGET_SAMPLE_RATE,
                    "window_seconds": self.window_seconds,
                    "streamed_seconds": (
                        self._samples_streamed / WHISPER_TARGET_SAMPLE_RATE if self._samples_streamed else 0.0
                    ),
                },
            )
