from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


_REPO_ROOT = Path(__file__).resolve().parents[2]

# Where the app looks for pre-downloaded faster-whisper models before
# falling back to HuggingFace Hub. Each model lives in its own
# subdirectory, e.g. ``models/medium.en/model.bin``. Override per
# install or in Docker by exporting ``LIVE_CAPTION_MODELS_DIR``.
_models_env = os.environ.get("LIVE_CAPTION_MODELS_DIR", "").strip()
LOCAL_MODELS_DIR: Path = (
    Path(_models_env).expanduser().resolve()
    if _models_env
    else (_REPO_ROOT / "models").resolve()
)


CaptionPosition = Literal["bottom", "top"]


@dataclass(frozen=True)
class SubtitleStyle:
    """Visual settings for the DHH-style subtitle band.

    Defaults match the look in `dhh-assistive-subtitles-ui` so the live
    caption preview is visually consistent with the existing prototype.
    """

    font_size: int = 44
    font_family: str = (
        "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
    )
    text_color: str = "#ffffff"
    background_color: str = "#000000"
    background_opacity: float = 0.72
    position: CaptionPosition = "bottom"
    max_lines: int = 3
    width_percent: int = 92
    vertical_offset: int = 32
    border_radius: int = 18
    line_height: float = 1.22


DEFAULT_STT_MODEL = "base.en"
SUPPORTED_STT_MODELS = ("tiny.en", "base.en", "small.en", "medium.en")

WHISPER_TARGET_SAMPLE_RATE = 16_000

# Quantisation used when loading the faster-whisper model. ``int8_float32``
# keeps weights in int8 but does activations in float32, which is the
# best practical accuracy/latency point on CPU - virtually
# indistinguishable from full float32 on speech but a few times faster.
# Override with the LIVE_CAPTION_COMPUTE_TYPE env var if you have a
# GPU (``float16``) or want max speed (``int8``).
STT_COMPUTE_TYPE = "int8_float32"

# Beam search settings. Interim transcriptions need to be fast (they're
# throwaway drafts shown while the user is still speaking), so we
# greedy-decode. Finals are the canonical text - we spend extra CPU
# on beam search + multiple candidate hypotheses to pick the best one.
STT_INTERIM_BEAM_SIZE = 1
STT_FINAL_BEAM_SIZE = 8
STT_FINAL_BEST_OF = 8

# Patience > 1 lets beam search keep exploring even after it found
# what looks like a complete hypothesis - useful for tricky audio.
STT_FINAL_PATIENCE = 1.5
# Length penalty < 1 slightly biases toward longer outputs so Whisper
# doesn't truncate trailing words on ambiguous endings.
STT_FINAL_LENGTH_PENALTY = 1.0

# How many recent final lines to feed back to Whisper as
# ``initial_prompt`` for the next phrase. Gives the model context for
# names, jargon, and natural word boundaries across phrases.
STT_PROMPT_HISTORY_LINES = 4
STT_PROMPT_MAX_CHARS = 480

# Target peak amplitude after software gain. Replaces the browser's
# automatic gain control (which we disable below for cleaner audio).
# 0.9 leaves headroom for the transient peaks Whisper's mel filterbank
# is sensitive to.
AUDIO_PEAK_NORMALIZATION_TARGET = 0.9
# Don't apply gain if the recorded peak is already below this - it's
# either silence/noise and amplifying it just makes Whisper hallucinate.
AUDIO_PEAK_NORMALIZATION_FLOOR = 0.02

# Energy-based VAD: a rolling RMS gate decides when the user is speaking
# vs silent. Two thresholds with hysteresis prevent the gate from
# chattering on borderline frames.
VAD_HIGH_THRESHOLD = 0.018  # RMS above this opens the gate. Lowered from
                            # 0.025 so soft consonants at the start of a
                            # phrase trigger speech-on instead of being
                            # treated as silence.
VAD_LOW_THRESHOLD = 0.009   # RMS below this for `silence_duration` closes it.
VAD_SILENCE_DURATION_SECONDS = 0.9  # silence required to finalise a phrase.
                                    # Longer than feels natural because
                                    # Whisper accuracy improves a lot when
                                    # the phrase boundary lines up with a
                                    # real sentence boundary instead of a
                                    # short breath pause mid-sentence.
VAD_MIN_PHRASE_SECONDS = 0.5        # ignore phrases shorter than this. Bumped
                                    # from 0.35s - sub-half-second utterances
                                    # rarely have enough context for Whisper
                                    # to be reliable.
VAD_MAX_PHRASE_SECONDS = 18.0       # hard upper bound: a phrase that runs this
                                    # long is force-flushed even without silence,
                                    # so long monologues still keep producing
                                    # captions on screen. Whisper does its
                                    # best work on 10-20s windows.
VAD_PREROLL_SECONDS = 0.6           # audio kept before voice trigger so the
                                    # first syllable isn't clipped. Whisper
                                    # needs ~0.5s of audio context to lock
                                    # onto the first word reliably.

# While a phrase is still being spoken, re-transcribe the buffer-so-far at
# this cadence so an in-progress caption shows up on screen instead of a
# blank band. Lower = more responsive but more CPU; higher = less work.
VAD_INTERIM_INTERVAL_SECONDS = 2.5
# Skip interim transcription until the phrase has at least this much audio
# in it - shorter than this and Whisper has too little context to produce
# anything readable.
VAD_INTERIM_MIN_PHRASE_SECONDS = 1.4

# How many confirmed lines to keep in memory / show.
MAX_CONFIRMED_LINES = 6

# Streamlit fragment refresh cadence. Drives how often the caption band
# repaints without rerunning the whole script.
FRAGMENT_REFRESH_SECONDS = 0.15

# Cadence used by the caption fragment so the server-driven typewriter
# reveal animates smoothly. Set high enough to look like typing but
# slow enough that Streamlit's websocket delta reconciler can keep up.
# Through Cloudflare Tunnel / Hugging Face Spaces / any reverse proxy
# this needs to be substantially larger than the localhost-only value
# (~0.1s) because per-frame round-trip latency stacks. 0.25s = 4 fps
# is the sweet spot for tunnelled deployments.
CAPTION_REFRESH_SECONDS = 0.25

# Typing speed for the progressive caption reveal. Each fragment refresh
# computes ``elapsed * CAPTION_TYPING_CHARS_PER_SECOND`` characters to
# show for the current phrase, so the caption types itself out instead
# of appearing all at once. Set high enough to keep up with natural
# speech (~12-15 chars/sec) so we never visibly lag the speaker.
CAPTION_TYPING_CHARS_PER_SECOND = 32.0


def hex_to_rgba(hex_color: str, opacity: float) -> str:
    """Convert a `#RRGGBB` color and opacity into a CSS `rgba()` string."""

    normalized = hex_color.strip().lstrip("#")
    if len(normalized) != 6:
        return f"rgba(0, 0, 0, {opacity:.2f})"

    red = int(normalized[0:2], 16)
    green = int(normalized[2:4], 16)
    blue = int(normalized[4:6], 16)
    bounded_opacity = min(1.0, max(0.0, opacity))
    return f"rgba({red}, {green}, {blue}, {bounded_opacity:.2f})"
