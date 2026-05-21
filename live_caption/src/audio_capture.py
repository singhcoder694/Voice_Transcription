"""Whisper-only live caption pipeline with energy-based VAD.

The pipeline watches the mic stream for speech vs silence using a simple
RMS gate with hysteresis. While the user is speaking we accumulate audio
into a phrase buffer; once a silence boundary is detected (or the
phrase grows past a safety cap) we hand the buffer to a background
Whisper worker. Whisper's output becomes the next caption line.

There are two independent signals the UI cares about:

- ``voice_active`` - the user is speaking right now (the energy gate is
  open). Used to drive the "Listening..." indicator.
- ``pending_jobs`` - one or more phrases are queued / being transcribed.
  Used to drive the "Transcribing..." indicator.

These can overlap (you start a new phrase before Whisper finished the
previous one) and the UI composes them in priority order.
"""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np

from .config import (
    DEFAULT_STT_MODEL,
    MAX_CONFIRMED_LINES,
    STT_PROMPT_HISTORY_LINES,
    STT_PROMPT_MAX_CHARS,
    VAD_HIGH_THRESHOLD,
    VAD_INTERIM_INTERVAL_SECONDS,
    VAD_INTERIM_MIN_PHRASE_SECONDS,
    VAD_LOW_THRESHOLD,
    VAD_MAX_PHRASE_SECONDS,
    VAD_MIN_PHRASE_SECONDS,
    VAD_PREROLL_SECONDS,
    VAD_SILENCE_DURATION_SECONDS,
    WHISPER_TARGET_SAMPLE_RATE,
)
from .stt_engine import STTEngineUnavailable, normalize_audio, transcribe_chunk


logger = logging.getLogger(__name__)


try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    WEBRTC_AVAILABLE = True
    WEBRTC_ERROR = ""
except Exception as exc:  # pragma: no cover - depends on local environment
    WebRtcMode = None  # type: ignore[assignment]
    webrtc_streamer = None  # type: ignore[assignment]
    WEBRTC_AVAILABLE = False
    WEBRTC_ERROR = str(exc)


class PipelineStatus(str, Enum):
    """High-level state the UI uses to pick a status indicator label."""

    IDLE = "idle"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"


@dataclass
class ConfirmedLine:
    phrase_id: int
    text: str
    is_final: bool = False


@dataclass
class PipelineSnapshot:
    voice_active: bool
    pending_jobs: int
    listening_seconds: float
    confirmed: list[ConfirmedLine]
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> PipelineStatus:
        if self.voice_active:
            return PipelineStatus.LISTENING
        if self.pending_jobs > 0:
            return PipelineStatus.TRANSCRIBING
        return PipelineStatus.IDLE


@dataclass
class _TranscribeJob:
    phrase_id: int
    audio_16k_mono_f32: np.ndarray
    is_final: bool
    initial_prompt: str | None = None


def _frame_to_mono_float32(frame: Any) -> np.ndarray:
    """Convert a PyAV audio frame into a mono float32 waveform in [-1, 1].

    Browsers usually send packed s16 stereo at 48 kHz; PyAV exposes this
    as interleaved data with shape ``(1, nb_samples * channels)``, so we
    deinterleave + downmix to keep the sample count and pitch correct.
    """

    layout = getattr(frame, "layout", None)
    channels = 1
    try:
        if layout is not None:
            channels = max(1, len(layout.channels))
    except Exception:
        channels = 1

    fmt = getattr(frame, "format", None)
    is_planar = bool(getattr(fmt, "is_planar", False)) if fmt is not None else False

    raw = frame.to_ndarray()

    if raw.ndim == 1:
        flat = raw
        if channels > 1 and flat.size % channels == 0:
            mono = flat.reshape(-1, channels).mean(axis=1)
        else:
            mono = flat
    elif raw.ndim == 2:
        if is_planar or (raw.shape[0] == channels and raw.shape[0] > 1):
            mono = raw.mean(axis=0) if raw.shape[0] > 1 else raw[0]
        elif raw.shape[0] == 1:
            flat = raw.reshape(-1)
            if channels > 1 and flat.size % channels == 0:
                mono = flat.reshape(-1, channels).mean(axis=1)
            else:
                mono = flat
        else:
            mono = raw.mean(axis=1) if raw.shape[1] in (1, 2, 4, 6, 8) else raw[:, 0]
    else:
        mono = raw.reshape(-1)

    mono = np.asarray(mono)
    if np.issubdtype(mono.dtype, np.integer):
        info = np.iinfo(mono.dtype)
        denom = float(max(abs(int(info.min)), int(info.max))) or 1.0
        mono = mono.astype(np.float32) / denom
    else:
        mono = mono.astype(np.float32, copy=False)
    return mono


class _WhisperTranscribeWorker:
    """Background thread that runs Whisper on queued phrase buffers.

    Tracks finals and interims separately so the pipeline can decide
    whether to skip an interim (a new one isn't needed if the previous
    is still running) without blocking finals.
    """

    def __init__(
        self,
        model_name: str,
        *,
        on_done: Callable[[int, str, bool], None],
        on_error: Callable[[str], None],
    ) -> None:
        self.model_name = model_name
        self.on_done = on_done
        self.on_error = on_error
        self.jobs: "queue.Queue[_TranscribeJob | None]" = queue.Queue(maxsize=32)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="WhisperLive")
        self.jobs_done = 0
        self._in_flight = 0
        self._interim_in_flight = 0
        self._lock = threading.Lock()

    @property
    def is_alive(self) -> bool:
        return self.thread.is_alive()

    @property
    def pending(self) -> int:
        with self._lock:
            return self.jobs.qsize() + self._in_flight

    @property
    def interim_pending(self) -> int:
        with self._lock:
            return self._interim_in_flight

    def start(self) -> "_WhisperTranscribeWorker":
        if not self.thread.is_alive():
            self.thread.start()
        return self

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.jobs.put_nowait(None)
        except queue.Full:
            pass

    def enqueue(self, job: _TranscribeJob) -> None:
        with self._lock:
            if not job.is_final:
                self._interim_in_flight += 1
        try:
            self.jobs.put_nowait(job)
        except queue.Full:
            # Drop the oldest job to make room. Final jobs are preferred,
            # so if the dropped job was a final we put it back at the head.
            dropped: _TranscribeJob | None = None
            try:
                dropped = self.jobs.get_nowait()
            except queue.Empty:
                pass
            try:
                self.jobs.put_nowait(job)
            except queue.Full:
                pass
            if dropped is not None and dropped.is_final:
                try:
                    self.jobs.put_nowait(dropped)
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

            with self._lock:
                self._in_flight += 1

            try:
                text = transcribe_chunk(
                    job.audio_16k_mono_f32,
                    sample_rate=WHISPER_TARGET_SAMPLE_RATE,
                    model_name=self.model_name,
                    is_final=job.is_final,
                    initial_prompt=job.initial_prompt,
                )
            except STTEngineUnavailable as exc:
                self.on_error(str(exc))
                self.stop_event.set()
                with self._lock:
                    self._in_flight -= 1
                    if not job.is_final and self._interim_in_flight > 0:
                        self._interim_in_flight -= 1
                continue
            except Exception as exc:  # pragma: no cover - runtime dependent
                self.on_error(f"Whisper transcription failed: {exc}")
                with self._lock:
                    self._in_flight -= 1
                    if not job.is_final and self._interim_in_flight > 0:
                        self._interim_in_flight -= 1
                continue

            self.jobs_done += 1
            with self._lock:
                self._in_flight -= 1
                if not job.is_final and self._interim_in_flight > 0:
                    self._interim_in_flight -= 1

            polished = text.strip()
            if polished:
                try:
                    self.on_done(job.phrase_id, polished, job.is_final)
                except Exception as exc:  # pragma: no cover - defensive
                    self.on_error(f"on_done callback failed: {exc}")


class WhisperLivePipeline:
    """Live caption pipeline driven entirely by Whisper.

    Audio from WebRTC frames passes through an energy-based VAD that
    segments the stream into phrases. Each phrase is transcribed in a
    background thread; results land in the ``confirmed`` list keyed by
    a monotonically incrementing ``phrase_id``.

    While a phrase is still being spoken we also dispatch periodic
    *interim* transcriptions of the buffer-so-far so the band keeps
    updating during long monologues instead of going silent until the
    user pauses. The interim text fills the in-flight line; the final
    transcription (after silence or the max-phrase guard) replaces it
    and marks the line ``is_final=True``.
    """

    def __init__(
        self,
        *,
        whisper_model_name: str = DEFAULT_STT_MODEL,
        high_threshold: float = VAD_HIGH_THRESHOLD,
        low_threshold: float = VAD_LOW_THRESHOLD,
        silence_duration: float = VAD_SILENCE_DURATION_SECONDS,
        min_phrase_seconds: float = VAD_MIN_PHRASE_SECONDS,
        max_phrase_seconds: float = VAD_MAX_PHRASE_SECONDS,
        preroll_seconds: float = VAD_PREROLL_SECONDS,
        interim_interval_seconds: float = VAD_INTERIM_INTERVAL_SECONDS,
        interim_min_phrase_seconds: float = VAD_INTERIM_MIN_PHRASE_SECONDS,
        max_confirmed_lines: int = MAX_CONFIRMED_LINES,
    ) -> None:
        self.whisper_model_name = whisper_model_name
        self.high_threshold = float(high_threshold)
        self.low_threshold = float(low_threshold)
        self.silence_duration = float(silence_duration)
        self.min_phrase_seconds = float(min_phrase_seconds)
        self.max_phrase_seconds = float(max_phrase_seconds)
        self.preroll_seconds = float(preroll_seconds)
        self.interim_interval_seconds = float(interim_interval_seconds)
        self.interim_min_phrase_seconds = float(interim_min_phrase_seconds)
        self.max_confirmed_lines = max_confirmed_lines

        self._lock = threading.Lock()
        self._voice_active = False
        self._phrase_samples: list[np.ndarray] = []
        self._phrase_length = 0
        self._silence_samples = 0
        self._preroll: list[np.ndarray] = []
        self._preroll_length = 0

        self._confirmed: list[ConfirmedLine] = []
        self._active_line: ConfirmedLine | None = None
        self._next_phrase_id = 1
        self._last_interim_dispatch_length = 0

        self._frames_seen = 0
        self._frames_dropped = 0
        self._last_peak = 0.0
        self._last_rms = 0.0
        self._last_input_sample_rate = 0
        self._dropped_short_phrases = 0
        self._interim_jobs_dispatched = 0
        self._error_log: list[str] = []

        self._worker = _WhisperTranscribeWorker(
            whisper_model_name,
            on_done=self._apply_transcription,
            on_error=self._record_error,
        ).start()

    # ----- audio ingestion ---------------------------------------------------

    def add_frame(self, frame: Any) -> None:
        sample_rate = int(getattr(frame, "sample_rate", 48_000) or 48_000)
        mono = _frame_to_mono_float32(frame)
        if mono.size == 0:
            with self._lock:
                self._frames_dropped += 1
            return

        peak = float(np.max(np.abs(mono)))
        mono_16k = normalize_audio(mono, sample_rate=sample_rate)
        if mono_16k.size == 0:
            with self._lock:
                self._frames_dropped += 1
            return
        rms = float(np.sqrt(np.mean(mono_16k.astype(np.float32) ** 2)))

        flush_now: np.ndarray | None = None
        flush_was_max_length = False
        flush_phrase_id: int | None = None
        interim_audio: np.ndarray | None = None
        interim_phrase_id: int | None = None

        with self._lock:
            self._frames_seen += 1
            self._last_peak = peak
            self._last_rms = rms
            self._last_input_sample_rate = sample_rate

            preroll_cap = int(WHISPER_TARGET_SAMPLE_RATE * self.preroll_seconds)
            max_samples = int(WHISPER_TARGET_SAMPLE_RATE * self.max_phrase_seconds)
            silence_samples_needed = int(
                WHISPER_TARGET_SAMPLE_RATE * self.silence_duration
            )
            interim_interval_samples = int(
                WHISPER_TARGET_SAMPLE_RATE * self.interim_interval_seconds
            )
            interim_min_samples = int(
                WHISPER_TARGET_SAMPLE_RATE * self.interim_min_phrase_seconds
            )

            if not self._voice_active:
                # Idle: track recent audio so we can stitch in a pre-roll
                # when speech starts.
                self._preroll.append(mono_16k)
                self._preroll_length += int(mono_16k.size)
                while self._preroll_length > preroll_cap and self._preroll:
                    head = self._preroll[0]
                    drop = self._preroll_length - preroll_cap
                    if head.size <= drop:
                        self._preroll_length -= int(head.size)
                        self._preroll.pop(0)
                    else:
                        self._preroll[0] = head[drop:]
                        self._preroll_length -= drop
                        break

                if rms >= self.high_threshold:
                    # Speech onset. Seed the phrase buffer with the
                    # pre-roll so we don't clip the first syllable,
                    # then allocate a placeholder line in the confirmed
                    # list that interim/final results will fill.
                    self._voice_active = True
                    self._silence_samples = 0
                    self._last_interim_dispatch_length = 0
                    if self._preroll:
                        self._phrase_samples = list(self._preroll)
                        self._phrase_length = self._preroll_length
                    else:
                        self._phrase_samples = []
                        self._phrase_length = 0
                    self._preroll = []
                    self._preroll_length = 0

                    phrase_id = self._next_phrase_id
                    self._next_phrase_id += 1
                    self._active_line = ConfirmedLine(
                        phrase_id=phrase_id, text="", is_final=False
                    )
                    self._confirmed.append(self._active_line)
                    if len(self._confirmed) > self.max_confirmed_lines:
                        del self._confirmed[: -self.max_confirmed_lines]
                return

            # Voice currently active: keep buffering.
            self._phrase_samples.append(mono_16k)
            self._phrase_length += int(mono_16k.size)

            if rms < self.low_threshold:
                self._silence_samples += int(mono_16k.size)
            else:
                # Anything above the low threshold resets the silence
                # counter (treat it as continued speech / mid-word
                # quiet zone).
                self._silence_samples = 0

            phrase_active_id = self._active_line.phrase_id if self._active_line else None

            if (
                self._silence_samples >= silence_samples_needed
                or self._phrase_length >= max_samples
            ):
                flush_was_max_length = self._phrase_length >= max_samples
                flush_now = np.concatenate(self._phrase_samples, axis=0).astype(
                    np.float32, copy=False
                )
                flush_phrase_id = phrase_active_id
                self._voice_active = False
                self._phrase_samples = []
                self._phrase_length = 0
                self._silence_samples = 0
                self._last_interim_dispatch_length = 0
                # Reset the pre-roll so the next phrase starts clean.
                self._preroll = []
                self._preroll_length = 0
            elif (
                self._phrase_length >= interim_min_samples
                and (
                    self._phrase_length - self._last_interim_dispatch_length
                    >= interim_interval_samples
                )
                and self._worker.interim_pending == 0
                and phrase_active_id is not None
            ):
                # Time for an interim transcription. We copy the buffer
                # so the audio thread can keep appending while Whisper
                # works on the snapshot.
                interim_audio = np.concatenate(self._phrase_samples, axis=0).astype(
                    np.float32, copy=False
                )
                interim_phrase_id = phrase_active_id
                self._last_interim_dispatch_length = self._phrase_length
                self._interim_jobs_dispatched += 1

        if interim_audio is not None and interim_phrase_id is not None:
            self._worker.enqueue(
                _TranscribeJob(
                    phrase_id=interim_phrase_id,
                    audio_16k_mono_f32=interim_audio,
                    is_final=False,
                    initial_prompt=self._build_initial_prompt(),
                )
            )

        if flush_now is not None and flush_phrase_id is not None:
            self._dispatch_phrase(
                flush_now,
                phrase_id=flush_phrase_id,
                was_max_length=flush_was_max_length,
            )

    # ----- internals ---------------------------------------------------------

    def _dispatch_phrase(
        self,
        audio: np.ndarray,
        *,
        phrase_id: int,
        was_max_length: bool,
    ) -> None:
        seconds = audio.size / WHISPER_TARGET_SAMPLE_RATE
        if not was_max_length and seconds < self.min_phrase_seconds:
            # Phrase was too short to be real speech (likely noise).
            # Drop the placeholder line we allocated at voice onset so
            # the UI doesn't show an empty "..." caption forever.
            with self._lock:
                self._dropped_short_phrases += 1
                self._confirmed = [
                    line for line in self._confirmed if line.phrase_id != phrase_id
                ]
                if self._active_line and self._active_line.phrase_id == phrase_id:
                    self._active_line = None
            return

        self._worker.enqueue(
            _TranscribeJob(
                phrase_id=phrase_id,
                audio_16k_mono_f32=audio,
                is_final=True,
                initial_prompt=self._build_initial_prompt(),
            )
        )

    def _build_initial_prompt(self) -> str | None:
        """Stitch the last few finalised lines into an ``initial_prompt``
        for Whisper so it has context for cross-phrase word boundaries,
        proper nouns, and recurring jargon.
        """

        with self._lock:
            finals = [line.text for line in self._confirmed if line.is_final]
        if not finals:
            return None
        prompt = " ".join(finals[-STT_PROMPT_HISTORY_LINES:]).strip()
        if not prompt:
            return None
        if len(prompt) > STT_PROMPT_MAX_CHARS:
            prompt = prompt[-STT_PROMPT_MAX_CHARS:]
        return prompt

    def _apply_transcription(
        self,
        phrase_id: int,
        text: str,
        is_final: bool,
    ) -> None:
        with self._lock:
            target: ConfirmedLine | None = None
            for line in self._confirmed:
                if line.phrase_id == phrase_id:
                    target = line
                    break

            if target is None:
                # Pipeline was reset between dispatch and completion;
                # only resurrect on a final result so we don't litter
                # stale interim text after a clear.
                if is_final:
                    self._confirmed.append(
                        ConfirmedLine(phrase_id=phrase_id, text=text, is_final=True)
                    )
                    if len(self._confirmed) > self.max_confirmed_lines:
                        del self._confirmed[: -self.max_confirmed_lines]
                return

            # If a final has already landed, ignore any late interim
            # result that would overwrite the canonical text.
            if target.is_final and not is_final:
                return

            target.text = text
            if is_final:
                target.is_final = True
                if self._active_line and self._active_line.phrase_id == phrase_id:
                    self._active_line = None

    def _record_error(self, message: str) -> None:
        with self._lock:
            self._error_log.append(message)
            if len(self._error_log) > 32:
                del self._error_log[:-32]

    # ----- public surface ---------------------------------------------------

    def drain_errors(self) -> list[str]:
        with self._lock:
            errors = self._error_log
            self._error_log = []
            return errors

    def reset(self) -> None:
        with self._lock:
            self._voice_active = False
            self._phrase_samples.clear()
            self._phrase_length = 0
            self._silence_samples = 0
            self._preroll.clear()
            self._preroll_length = 0
            self._confirmed.clear()
            self._active_line = None
            self._last_interim_dispatch_length = 0

    def stop(self) -> None:
        self._worker.stop()

    def snapshot(self) -> PipelineSnapshot:
        with self._lock:
            # Surface every confirmed line, including the in-flight one
            # (which may have empty text until the first interim lands).
            # The renderer treats an empty in-flight line as the
            # "Listening..." placeholder slot.
            confirmed = [
                ConfirmedLine(
                    phrase_id=line.phrase_id,
                    text=line.text,
                    is_final=line.is_final,
                )
                for line in self._confirmed
            ]
            listening_seconds = (
                self._phrase_length / WHISPER_TARGET_SAMPLE_RATE
                if self._voice_active
                else 0.0
            )
            confirmed_count = sum(1 for line in confirmed if line.is_final)
            stats = {
                "frames_seen": self._frames_seen,
                "frames_dropped": self._frames_dropped,
                "last_peak": self._last_peak,
                "last_rms": self._last_rms,
                "input_sample_rate": self._last_input_sample_rate,
                "confirmed_count": confirmed_count,
                "in_flight_lines": len(confirmed) - confirmed_count,
                "pending_jobs": self._worker.pending,
                "interim_pending": self._worker.interim_pending,
                "jobs_done": self._worker.jobs_done,
                "interim_jobs_dispatched": self._interim_jobs_dispatched,
                "worker_alive": self._worker.is_alive,
                "dropped_short_phrases": self._dropped_short_phrases,
                "voice_active": self._voice_active,
                "listening_seconds": listening_seconds,
                "high_threshold": self.high_threshold,
                "low_threshold": self.low_threshold,
                "interim_interval_seconds": self.interim_interval_seconds,
                "max_phrase_seconds": self.max_phrase_seconds,
            }
            return PipelineSnapshot(
                voice_active=self._voice_active,
                pending_jobs=self._worker.pending,
                listening_seconds=listening_seconds,
                confirmed=confirmed,
                stats=stats,
            )


def make_queued_audio_callback(
    pipeline: WhisperLivePipeline,
) -> Callable[[list[Any]], Any]:
    """Single-sink async callback for streamlit-webrtc."""

    async def queued_audio_callback(frames: list[Any]) -> list[Any]:
        for frame in frames:
            try:
                pipeline.add_frame(frame)
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("WhisperLivePipeline.add_frame failed: %s", exc)
        return frames

    return queued_audio_callback


def make_multi_sink_callback(
    *sinks: Any,
) -> Callable[[list[Any]], Any]:
    """Fan audio frames out to many sinks.

    Each sink only needs an ``add_frame(frame)`` method. Sinks that
    raise are isolated so one misbehaving pipeline can't break the
    others. ``None`` entries are tolerated so callers can pass an
    optional benchmark pipeline that may not exist yet.
    """

    sink_list = [s for s in sinks if s is not None]

    async def multi_sink_callback(frames: list[Any]) -> list[Any]:
        for frame in frames:
            for sink in sink_list:
                try:
                    sink.add_frame(frame)
                except Exception as exc:  # pragma: no cover - defensive
                    logger.exception(
                        "Audio sink %s.add_frame failed: %s",
                        type(sink).__name__,
                        exc,
                    )
        return frames

    return multi_sink_callback
