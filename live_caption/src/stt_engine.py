from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    AUDIO_PEAK_NORMALIZATION_FLOOR,
    AUDIO_PEAK_NORMALIZATION_TARGET,
    DEFAULT_STT_MODEL,
    LOCAL_MODELS_DIR,
    STT_COMPUTE_TYPE,
    STT_FINAL_BEAM_SIZE,
    STT_FINAL_BEST_OF,
    STT_FINAL_LENGTH_PENALTY,
    STT_FINAL_PATIENCE,
    STT_INTERIM_BEAM_SIZE,
)


TARGET_SAMPLE_RATE = 16_000
_MODEL_CACHE: dict[tuple[str, str], object] = {}
_MODEL_LOCK = threading.Lock()


def _resolve_compute_type() -> str:
    """Pick the faster-whisper compute_type, honoring an env override."""

    override = os.environ.get("LIVE_CAPTION_COMPUTE_TYPE", "").strip()
    return override or STT_COMPUTE_TYPE


def local_model_dir(model_name: str) -> Path:
    """Path the app would load ``model_name`` from when pre-downloaded."""

    return LOCAL_MODELS_DIR / model_name


def model_is_local(model_name: str) -> bool:
    """True iff the model has been pre-downloaded into LOCAL_MODELS_DIR.

    We check for ``model.bin`` (the weights file) rather than just the
    directory, because an interrupted download often leaves the dir
    with metadata files but no weights.
    """

    return (local_model_dir(model_name) / "model.bin").is_file()


def resolve_model_source(model_name: str) -> str:
    """Return what to pass to ``WhisperModel(...)``.

    If the model has been pre-downloaded into ``LOCAL_MODELS_DIR``, we
    point faster-whisper at that directory (no network access, instant
    load). Otherwise we hand back the bare model name and let
    faster-whisper's built-in HuggingFace download kick in on first use.
    """

    if model_is_local(model_name):
        return str(local_model_dir(model_name))
    return model_name


class STTEngineUnavailable(RuntimeError):
    """Raised when faster-whisper cannot be loaded or used."""


@dataclass(frozen=True)
class STTStatus:
    available: bool
    message: str


def get_stt_status(model_name: str | None = None) -> STTStatus:
    """Report whether the speech engine and (optionally) a given model
    are ready.

    Passing ``model_name`` upgrades the message from a generic "library
    installed" check to a per-model "downloaded yet?" status. The
    sidebar uses this so users see at a glance whether picking
    ``medium.en`` will hit the network on first use.
    """

    try:
        import faster_whisper  # noqa: F401
    except Exception as exc:  # pragma: no cover - env dependent
        return STTStatus(
            available=False,
            message=(
                "faster-whisper is not installed. Run "
                f"`pip install -r live_caption/requirements.txt`. Details: {exc}"
            ),
        )

    if model_name is None:
        return STTStatus(
            available=True,
            message="faster-whisper is installed.",
        )

    if model_is_local(model_name):
        return STTStatus(
            available=True,
            message=(
                f"Model '{model_name}' is downloaded locally "
                f"({local_model_dir(model_name)})."
            ),
        )

    return STTStatus(
        available=True,
        message=(
            f"Model '{model_name}' has not been pre-downloaded. "
            "It will be fetched on first transcription "
            "(blocking until the download completes). "
            "Pre-download with: "
            f"`python scripts/download_whisper_models.py {model_name}`"
        ),
    )


def load_model(model_name: str = DEFAULT_STT_MODEL):
    """Load and cache a faster-whisper model in the current process.

    Caching lives outside Streamlit so the background audio thread can call
    it without poking Streamlit's session-scoped caches. We key on
    ``(model_name, compute_type)`` so switching the env override at
    runtime picks up a freshly-loaded model rather than reusing an old
    quantisation. Local pre-downloads from ``LOCAL_MODELS_DIR`` are
    preferred over hitting HuggingFace Hub.
    """

    compute_type = _resolve_compute_type()
    cache_key = (model_name, compute_type)
    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        try:
            from faster_whisper import WhisperModel
        except Exception as exc:  # pragma: no cover - env dependent
            raise STTEngineUnavailable(
                "faster-whisper could not be imported. Install the requirements first."
            ) from exc

        model_source = resolve_model_source(model_name)
        try:
            model = WhisperModel(
                model_source, device="cpu", compute_type=compute_type
            )
        except Exception as exc:  # pragma: no cover - download/runtime dependent
            raise STTEngineUnavailable(
                f"Could not load faster-whisper model '{model_name}' "
                f"(source={model_source}, compute_type={compute_type}): {exc}"
            ) from exc

        _MODEL_CACHE[cache_key] = model
        return model


def transcribe_chunk(
    audio: np.ndarray,
    *,
    sample_rate: int,
    model_name: str = DEFAULT_STT_MODEL,
    is_final: bool = True,
    initial_prompt: str | None = None,
) -> str:
    """Transcribe a short PCM window with the cached local model.

    Final transcriptions use beam search (``STT_FINAL_BEAM_SIZE``) plus
    multiple candidate hypotheses (``STT_FINAL_BEST_OF``) for accuracy;
    interims use greedy decoding to stay fast since they're throwaway
    drafts. ``initial_prompt`` should be the recent transcript so the
    model has context for names, jargon, and word boundaries across
    phrases.
    """

    if audio.size == 0:
        return ""

    waveform = normalize_audio(audio, sample_rate=sample_rate)
    if waveform.size == 0:
        return ""

    waveform = _apply_peak_normalization(waveform)

    model = load_model(model_name)

    if is_final:
        beam_size = STT_FINAL_BEAM_SIZE
        best_of = STT_FINAL_BEST_OF
        patience = STT_FINAL_PATIENCE
        length_penalty = STT_FINAL_LENGTH_PENALTY
    else:
        beam_size = STT_INTERIM_BEAM_SIZE
        best_of = 1
        patience = 1.0
        length_penalty = 1.0

    # faster-whisper retries with progressively higher temperature when
    # a decode trips the confidence guardrails (``log_prob_threshold``
    # / ``compression_ratio_threshold``). The full 0.0 -> 1.0 ladder is
    # what OpenAI's reference Whisper uses; we run it on finals only,
    # since interims are throwaway drafts.
    temperature: tuple[float, ...] | float = (
        (0.0, 0.2, 0.4, 0.6, 0.8, 1.0) if is_final else 0.0
    )

    segments, _ = model.transcribe(
        waveform,
        language="en",
        task="transcribe",
        beam_size=beam_size,
        best_of=best_of,
        patience=patience,
        length_penalty=length_penalty,
        temperature=temperature,
        # Our energy VAD already segments phrases tightly. Layering
        # Silero on top tends to clip word edges, so we keep it off
        # here and rely on ``no_speech_threshold`` /
        # ``compression_ratio_threshold`` to catch hallucinations.
        vad_filter=False,
        condition_on_previous_text=is_final,
        initial_prompt=initial_prompt,
        # The `no_speech_threshold` cutoff makes Whisper return nothing
        # when the segment is judged to be non-speech. 0.6 is OpenAI's
        # default; we keep it for hallucination resistance.
        no_speech_threshold=0.6,
        # `log_prob_threshold` rejects segments where the average
        # token log-probability is below this; pairs with the
        # temperature ladder so low-confidence decodes get re-tried.
        log_prob_threshold=-1.0,
        # `compression_ratio_threshold` rejects segments whose token
        # output is suspiciously repetitive (gzip ratio > 2.4) - the
        # classic Whisper failure mode where it gets stuck looping.
        compression_ratio_threshold=2.4,
        # Disallow trigram repeats in the output - extra belt-and-braces
        # against repetition hallucinations on noisy audio.
        repetition_penalty=1.05,
        no_repeat_ngram_size=3,
        word_timestamps=False,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def _apply_peak_normalization(waveform: np.ndarray) -> np.ndarray:
    """Software AGC: scale the per-phrase peak up to a target level.

    Replaces the browser's automatic gain control - which we disable in
    `media_stream_constraints` because it distorts the spectrum
    Whisper was trained on. Applied per phrase rather than per frame
    so it doesn't compress dynamics.

    No-op for clips whose peak is below ``AUDIO_PEAK_NORMALIZATION_FLOOR``
    (room noise / breath / a stray click - amplifying that just
    encourages hallucinations).
    """

    if waveform.size == 0:
        return waveform
    peak = float(np.max(np.abs(waveform)))
    if peak <= AUDIO_PEAK_NORMALIZATION_FLOOR:
        return waveform
    gain = AUDIO_PEAK_NORMALIZATION_TARGET / peak
    if gain <= 1.0:
        return waveform
    return np.clip(waveform * gain, -1.0, 1.0).astype(np.float32, copy=False)


def normalize_audio(audio: np.ndarray, *, sample_rate: int) -> np.ndarray:
    """Convert arbitrary PCM data into 16 kHz mono float32 in [-1, 1]."""

    arr = np.asarray(audio)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)

    arr = arr.astype(np.float32, copy=False)
    max_abs = float(np.max(np.abs(arr))) if arr.size else 0.0
    if max_abs > 1.5:
        # Integer PCM that slipped through as float; normalise from int16 scale.
        arr = arr / 32768.0

    if sample_rate != TARGET_SAMPLE_RATE and sample_rate > 0 and arr.size:
        if sample_rate % TARGET_SAMPLE_RATE == 0:
            # Cheap anti-aliased decimation, e.g. 48 kHz -> 16 kHz.
            factor = sample_rate // TARGET_SAMPLE_RATE
            usable = (arr.size // factor) * factor
            if usable > 0:
                arr = arr[:usable].reshape(-1, factor).mean(axis=1)
            else:
                arr = arr[:0]
        else:
            duration = arr.size / sample_rate
            target_size = max(1, int(duration * TARGET_SAMPLE_RATE))
            source_x = np.linspace(0.0, duration, num=arr.size, endpoint=False)
            target_x = np.linspace(0.0, duration, num=target_size, endpoint=False)
            arr = np.interp(target_x, source_x, arr).astype(np.float32)

    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False)
