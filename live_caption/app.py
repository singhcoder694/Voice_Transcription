"""Live caption Streamlit app (Whisper-only).

Run from the project root:

    streamlit run live_caption/app.py

Whisper drives the live caption end-to-end. An energy-based VAD watches
the mic stream, buffers each spoken phrase, and hands it to a
background Whisper worker the moment it detects a pause. The UI shows a
clear status indicator so you always know whether the system is
listening to you, transcribing your last phrase, or idle.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path


_STALE_FRAGMENT_NEEDLE = (
    "does not exist anymore - it might have been removed during a "
    "preceding full-app rerun"
)


class _DropStaleFragmentWarnings(logging.Filter):
    """Silence Streamlit's noisy 'fragment with id ... does not exist
    anymore' warnings.

    These fire whenever a ``run_every`` tick for a fragment lands during
    a full-app rerun (very common when streamlit-webrtc re-runs the
    script). The warning is harmless - the fragment just retries on its
    next tick - but at ~10Hz it floods the terminal and hides real
    errors. We drop only that one message and leave every other log
    record untouched.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        try:
            return _STALE_FRAGMENT_NEEDLE not in record.getMessage()
        except Exception:  # pragma: no cover - defensive against odd records
            return True


def _install_log_filters() -> None:
    log_filter = _DropStaleFragmentWarnings()
    for name in (
        "streamlit",
        "streamlit.runtime",
        "streamlit.runtime.fragment",
        "streamlit.runtime.scriptrunner",
        "streamlit.runtime.scriptrunner.exec_code",
    ):
        logging.getLogger(name).addFilter(log_filter)


_install_log_filters()

# Allow `streamlit run live_caption/app.py` from the repo root.
ROOT = Path(__file__).resolve().parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

import streamlit as st

from live_caption.src.audio_capture import (  # noqa: E402
    WEBRTC_AVAILABLE,
    WEBRTC_ERROR,
    ConfirmedLine,
    WebRtcMode,
    WhisperLivePipeline,
    make_multi_sink_callback,
    webrtc_streamer,
)
from live_caption.src.config import (  # noqa: E402
    CAPTION_REFRESH_SECONDS,
    CAPTION_TYPING_CHARS_PER_SECOND,
    DEFAULT_STT_MODEL,
    FRAGMENT_REFRESH_SECONDS,
    SUPPORTED_STT_MODELS,
    VAD_HIGH_THRESHOLD,
    VAD_INTERIM_INTERVAL_SECONDS,
    VAD_LOW_THRESHOLD,
    VAD_MAX_PHRASE_SECONDS,
    VAD_SILENCE_DURATION_SECONDS,
    SubtitleStyle,
)
from live_caption.src.stt_engine import get_stt_status  # noqa: E402
from live_caption.src.subtitle_renderer import (  # noqa: E402
    CaptionLineView,
    render_band,
)
from live_caption.src.whisper_benchmark import (  # noqa: E402
    DEFAULT_BENCHMARK_WINDOW_SECONDS,
    WhisperBenchmarkPipeline,
)


def main() -> None:
    st.set_page_config(
        page_title="Live Caption",
        page_icon="CC",
        layout="wide",
    )
    _ensure_state()

    st.title("Live Caption")
    st.caption(
        "Whisper transcribes each phrase you speak. The status badge in the "
        "caption band tells you when the system is listening to you and when "
        "it is transcribing what you just said."
    )

    (
        style,
        whisper_model_name,
        vad_settings,
        show_benchmark,
        benchmark_window_seconds,
    ) = _sidebar()

    _render_mic_controls(
        whisper_model_name=whisper_model_name,
        vad_settings=vad_settings,
        benchmark_window_seconds=benchmark_window_seconds,
        benchmark_enabled=show_benchmark,
    )

    _render_caption_fragment(style=style)
    _render_diagnostics_fragment()

    if show_benchmark:
        _render_benchmark_fragment()


def _sidebar() -> tuple[SubtitleStyle, str, dict[str, float], bool, float]:
    st.sidebar.header("Subtitle controls")

    with st.sidebar.expander("Style", expanded=True):
        font_size = st.slider("Font size", 24, 72, 44, step=2)
        text_color = st.color_picker("Text color", "#ffffff")
        background_color = st.color_picker("Band background", "#000000")
        background_opacity = st.slider("Background opacity", 0, 100, 72) / 100
        position = st.radio("Position", ("bottom", "top"), horizontal=True)
        max_lines = st.slider("Max visible lines", 1, 5, 3)
        vertical_offset = st.slider("Vertical offset", 12, 96, 32, step=4)

    style = SubtitleStyle(
        font_size=font_size,
        text_color=text_color,
        background_color=background_color,
        background_opacity=background_opacity,
        position=position,  # type: ignore[arg-type]
        max_lines=max_lines,
        vertical_offset=vertical_offset,
    )

    with st.sidebar.expander("Whisper engine", expanded=True):
        whisper_model_name = st.selectbox(
            "Whisper model",
            SUPPORTED_STT_MODELS,
            index=SUPPORTED_STT_MODELS.index(DEFAULT_STT_MODEL),
            help=(
                "Whisper model size. `tiny.en` is fastest, `small.en` is "
                "the most accurate but slower on CPU."
            ),
        )
        whisper_status = get_stt_status(model_name=str(whisper_model_name))
        if not whisper_status.available:
            st.warning(whisper_status.message)
        elif "downloaded locally" in whisper_status.message:
            st.success(whisper_status.message)
        else:
            st.info(whisper_status.message)

        if st.button("Clear captions", use_container_width=True):
            pipeline = st.session_state.get("pipeline")
            if pipeline is not None:
                pipeline.reset()
            st.session_state["caption_typing_state"] = {}

    with st.sidebar.expander("Speech detection (advanced)", expanded=False):
        st.caption(
            "Energy-based VAD. Raise the thresholds if quiet background "
            "noise keeps triggering 'Listening', lower them if the system "
            "misses soft speech."
        )
        high_threshold = st.slider(
            "Speech-on RMS threshold",
            0.005,
            0.10,
            float(VAD_HIGH_THRESHOLD),
            step=0.005,
            format="%.3f",
        )
        low_threshold = st.slider(
            "Silence RMS threshold",
            0.001,
            float(high_threshold),
            min(float(VAD_LOW_THRESHOLD), float(high_threshold)),
            step=0.001,
            format="%.3f",
        )
        silence_duration = st.slider(
            "Silence to end phrase (seconds)",
            0.2,
            2.0,
            float(VAD_SILENCE_DURATION_SECONDS),
            step=0.1,
        )
        st.caption(
            "Long-monologue settings: how often to update the live "
            "caption while you keep talking, and the hard ceiling that "
            "force-flushes a phrase if no silence ever arrives."
        )
        interim_interval = st.slider(
            "Update interval while speaking (seconds)",
            1.0,
            6.0,
            float(VAD_INTERIM_INTERVAL_SECONDS),
            step=0.5,
        )
        max_phrase_seconds = st.slider(
            "Max phrase length (seconds)",
            3.0,
            20.0,
            float(VAD_MAX_PHRASE_SECONDS),
            step=1.0,
        )

    vad_settings = {
        "high_threshold": float(high_threshold),
        "low_threshold": float(low_threshold),
        "silence_duration": float(silence_duration),
        "interim_interval": float(interim_interval),
        "max_phrase_seconds": float(max_phrase_seconds),
    }

    with st.sidebar.expander("Comparison", expanded=False):
        show_benchmark = st.checkbox(
            "Show Whisper benchmark",
            value=False,
            key="show_benchmark",
            help=(
                "Hidden by default. When enabled, the same microphone audio "
                "also feeds a Whisper pipeline that uses fixed-size windows "
                "instead of VAD. Useful for spotting whether VAD is chopping "
                "phrases."
            ),
        )
        benchmark_window_seconds = st.slider(
            "Benchmark window (seconds)",
            2.0,
            10.0,
            float(DEFAULT_BENCHMARK_WINDOW_SECONDS),
            step=0.5,
            disabled=not show_benchmark,
        )
        if show_benchmark and st.button(
            "Clear benchmark", use_container_width=True
        ):
            benchmark = st.session_state.get("benchmark_pipeline")
            if benchmark is not None:
                benchmark.reset()

    return (
        style,
        str(whisper_model_name),
        vad_settings,
        bool(show_benchmark),
        float(benchmark_window_seconds),
    )


def _render_mic_controls(
    *,
    whisper_model_name: str,
    vad_settings: dict[str, float],
    benchmark_window_seconds: float,
    benchmark_enabled: bool,
) -> None:
    st.subheader("Microphone")

    if not WEBRTC_AVAILABLE or webrtc_streamer is None or WebRtcMode is None:
        st.error(
            "streamlit-webrtc is not installed, so the browser microphone "
            f"cannot be captured. Install requirements and restart Streamlit. "
            f"Details: {WEBRTC_ERROR}"
        )
        return

    st.caption(
        "Click START, allow browser mic permission, then speak. Whisper "
        "transcribes each phrase as soon as you pause."
    )

    pipeline = _get_or_build_pipeline(
        whisper_model_name=whisper_model_name,
        vad_settings=vad_settings,
    )
    if pipeline is None:
        return

    benchmark = _get_or_build_benchmark_pipeline(
        whisper_model_name=whisper_model_name,
        window_seconds=benchmark_window_seconds,
    )
    if benchmark is not None:
        benchmark.set_enabled(benchmark_enabled)

    webrtc_ctx = webrtc_streamer(
        key="live-caption-mic-whisper",
        mode=WebRtcMode.SENDONLY,
        queued_audio_frames_callback=make_multi_sink_callback(pipeline, benchmark),
        # Public STUN servers so the user's browser can negotiate a peer
        # connection through NAT when the app is hosted somewhere other
        # than localhost. Without these, audio never reaches us from
        # any network outside the server's LAN. For deployments behind
        # strict corporate firewalls you'll additionally want a TURN
        # server (e.g. metered.ca / coturn) - add it as another entry
        # in ``iceServers``.
        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]},
                {"urls": ["stun:stun1.l.google.com:19302"]},
                {"urls": ["stun:stun.cloudflare.com:3478"]},
            ]
        },
        # Chrome's default audio constraints turn on echoCancellation /
        # noiseSuppression / autoGainControl, which are tuned for VoIP
        # and visibly distort the spectrum Whisper was trained on. We
        # disable them and do a clean software peak normalization in
        # `_apply_peak_normalization` instead, which is the single
        # biggest accuracy win short of a bigger model.
        media_stream_constraints={
            "audio": {
                "echoCancellation": False,
                "noiseSuppression": False,
                "autoGainControl": False,
                "channelCount": 1,
            },
            "video": False,
        },
        async_processing=True,
        sendback_audio=False,
    )

    if not webrtc_ctx.state.playing:
        st.info("Microphone stream is stopped. Press START and allow mic access.")
        return

    st.session_state["mic_active"] = True


def _get_or_build_pipeline(
    *,
    whisper_model_name: str,
    vad_settings: dict[str, float],
) -> WhisperLivePipeline | None:
    """Build (or rebuild) the pipeline if the configuration changed."""

    signature = (
        whisper_model_name,
        round(vad_settings["high_threshold"], 4),
        round(vad_settings["low_threshold"], 4),
        round(vad_settings["silence_duration"], 3),
        round(vad_settings["interim_interval"], 3),
        round(vad_settings["max_phrase_seconds"], 2),
    )
    pipeline = st.session_state.get("pipeline")
    current_signature = st.session_state.get("pipeline_signature")

    if pipeline is not None and current_signature == signature:
        return pipeline

    if pipeline is not None:
        pipeline.stop()
        st.session_state["pipeline"] = None
        st.session_state["pipeline_signature"] = None

    try:
        pipeline = WhisperLivePipeline(
            whisper_model_name=whisper_model_name,
            high_threshold=vad_settings["high_threshold"],
            low_threshold=vad_settings["low_threshold"],
            silence_duration=vad_settings["silence_duration"],
            interim_interval_seconds=vad_settings["interim_interval"],
            max_phrase_seconds=vad_settings["max_phrase_seconds"],
        )
    except Exception as exc:  # pragma: no cover - defensive
        st.error(f"Could not initialise live caption pipeline: {exc}")
        return None

    st.session_state["pipeline"] = pipeline
    st.session_state["pipeline_signature"] = signature
    return pipeline


def _get_or_build_benchmark_pipeline(
    *,
    whisper_model_name: str,
    window_seconds: float,
) -> WhisperBenchmarkPipeline | None:
    """Build the benchmark pipeline once and reuse it across reruns.

    We always construct it (cheaply - it's idle until ``set_enabled(True)``
    flips the gate) so the toggle can switch on/off without recreating
    the WebRTC widget.
    """

    signature = (whisper_model_name, round(window_seconds, 2))
    benchmark = st.session_state.get("benchmark_pipeline")
    current_signature = st.session_state.get("benchmark_pipeline_signature")

    if benchmark is not None and current_signature == signature:
        return benchmark

    if benchmark is not None:
        benchmark.stop()
        st.session_state["benchmark_pipeline"] = None
        st.session_state["benchmark_pipeline_signature"] = None

    try:
        benchmark = WhisperBenchmarkPipeline(
            whisper_model_name=whisper_model_name,
            window_seconds=window_seconds,
            enabled=False,
        )
    except Exception as exc:  # pragma: no cover - defensive
        st.warning(f"Could not initialise Whisper benchmark pipeline: {exc}")
        return None

    st.session_state["benchmark_pipeline"] = benchmark
    st.session_state["benchmark_pipeline_signature"] = signature
    return benchmark


@st.fragment(run_every=CAPTION_REFRESH_SECONDS)
def _render_caption_fragment(*, style: SubtitleStyle) -> None:
    """Repaint only the caption band on a tight schedule.

    Streamlit dedupes identical element output across runs at the
    websocket layer, so emitting the same ``render_band(...)`` HTML on
    consecutive ticks is cheap - no fresh delta is sent. The 250 ms
    cadence above is what keeps the protocol calm through reverse
    proxies (Cloudflare Tunnel etc.).
    """

    st.subheader("Subtitle preview")

    pipeline = st.session_state.get("pipeline")
    if pipeline is None:
        st.markdown(
            render_band(style, confirmed_lines=(), status="idle"),
            unsafe_allow_html=True,
        )
        st.caption("Start the microphone to see live captions.")
        return

    snapshot = pipeline.snapshot()
    confirmed_lines = _apply_typing_reveal(snapshot.confirmed)

    st.markdown(
        render_band(
            style,
            confirmed_lines=confirmed_lines,
            status=snapshot.status.value,
            listening_seconds=snapshot.listening_seconds,
            pending_jobs=snapshot.pending_jobs,
        ),
        unsafe_allow_html=True,
    )

    for error in pipeline.drain_errors():
        st.warning(error)


def _apply_typing_reveal(
    confirmed: list[ConfirmedLine],
) -> list[CaptionLineView]:
    """Progressively reveal each confirmed line's text so the caption
    band looks like a real-time typewriter instead of dumping the full
    phrase the moment Whisper returns it.

    State is kept in ``st.session_state`` keyed by ``phrase_id`` so the
    reveal survives Streamlit fragment refreshes. Each refresh advances
    the visible character count by ``elapsed * CAPTION_TYPING_CHARS_PER_SECOND``
    and stops once the full text is on screen.
    """

    started_at_by_phrase: dict[int, float] = st.session_state.setdefault(
        "caption_typing_state", {}
    )
    now = time.monotonic()

    active_ids: set[int] = set()
    views: list[CaptionLineView] = []
    for line in confirmed:
        text = line.text
        active_ids.add(line.phrase_id)
        if not text:
            continue

        started_at = started_at_by_phrase.get(line.phrase_id)
        if started_at is None:
            started_at = now
            started_at_by_phrase[line.phrase_id] = started_at

        elapsed = max(0.0, now - started_at)
        chars_to_show = int(elapsed * CAPTION_TYPING_CHARS_PER_SECOND)

        if chars_to_show >= len(text):
            views.append(CaptionLineView(text=text, is_final=line.is_final))
        else:
            partial = text[: max(chars_to_show, 1)]
            views.append(CaptionLineView(text=partial, is_final=False))

    for phrase_id in list(started_at_by_phrase.keys()):
        if phrase_id not in active_ids:
            started_at_by_phrase.pop(phrase_id, None)

    return views


@st.fragment(run_every=FRAGMENT_REFRESH_SECONDS * 12)
def _render_diagnostics_fragment() -> None:
    """Lighter-touch refresh for the stats row."""

    st.subheader("Diagnostics")
    pipeline = st.session_state.get("pipeline")
    if pipeline is None:
        st.caption("No active pipeline. Start the microphone to see live stats.")
        return

    snapshot = pipeline.snapshot()
    stats = snapshot.stats

    cols = st.columns(4)
    cols[0].metric("Audio frames", int(stats.get("frames_seen", 0) or 0))
    cols[1].metric("Phrases transcribed", int(stats.get("jobs_done", 0) or 0))
    cols[2].metric("Pending jobs", int(stats.get("pending_jobs", 0) or 0))
    cols[3].metric(
        "Status",
        snapshot.status.value.title(),
    )

    peak = float(stats.get("last_peak", 0.0) or 0.0)
    rms = float(stats.get("last_rms", 0.0) or 0.0)
    sample_rate = int(stats.get("input_sample_rate", 0) or 0)
    high = float(stats.get("high_threshold", 0.0) or 0.0)
    low = float(stats.get("low_threshold", 0.0) or 0.0)
    st.progress(
        min(1.0, peak),
        text=(
            f"Mic level - peak {peak:.3f}, rms {rms:.3f}, {sample_rate} Hz "
            f"(speech-on >= {high:.3f}, silence < {low:.3f})"
        ),
    )

    if int(stats.get("frames_seen", 0) or 0) == 0:
        st.info(
            "No audio frames yet. Check the browser mic permission and your "
            "OS sound input device."
        )
    elif peak < 0.01:
        st.warning(
            "Mic is connected but the signal is very quiet. Speak closer "
            "or raise input volume; Whisper needs audible speech."
        )
    elif int(stats.get("jobs_done", 0) or 0) == 0 and not snapshot.voice_active:
        st.info(
            "Listening for speech. Say a few words and pause briefly - the "
            "phrase appears once Whisper finishes transcribing it."
        )


@st.fragment(run_every=FRAGMENT_REFRESH_SECONDS * 12)
def _render_benchmark_fragment() -> None:
    """Render the Whisper benchmark comparison panel.

    Only invoked when the user enables the toggle in the sidebar. The
    benchmark pipeline is created lazily by ``_get_or_build_benchmark_pipeline``;
    if the mic hasn't been started yet there's nothing to show.
    """

    st.divider()
    header_col, status_col = st.columns([3, 1])
    with header_col:
        st.subheader("Whisper benchmark (fixed-window reference)")
        st.caption(
            "Same Whisper model, fixed-size windows instead of VAD-based "
            "segmentation. Use this if you want to check whether the live "
            "VAD is chopping your phrases."
        )

    benchmark = st.session_state.get("benchmark_pipeline")
    if benchmark is None:
        with status_col:
            st.info("Start the mic to populate the benchmark.")
        return

    snapshot = benchmark.snapshot()
    stats = snapshot.stats

    with status_col:
        if not snapshot.enabled:
            st.caption("Toggle is on, but pipeline reports disabled.")
        elif int(stats.get("frames_seen", 0) or 0) == 0:
            st.caption("Waiting for audio...")
        elif int(stats.get("segments_done", 0) or 0) == 0:
            pending = float(stats.get("buffered_seconds", 0.0) or 0.0)
            window = float(stats.get("window_seconds", 0.0) or 0.0)
            st.caption(f"Buffering {pending:.1f}s / {window:.1f}s ...")
        else:
            st.caption(f"{int(stats.get('segments_done', 0))} segments transcribed.")

    cols = st.columns(3)
    cols[0].metric("Segments", int(stats.get("segments_done", 0) or 0))
    cols[1].metric("Pending jobs", int(stats.get("pending_jobs", 0) or 0))
    cols[2].metric(
        "Streamed audio",
        f"{float(stats.get('streamed_seconds', 0.0) or 0.0):.1f}s",
    )

    if not snapshot.segments:
        st.info(
            "No benchmark segments yet. Each segment appears after Whisper "
            f"transcribes a {float(stats.get('window_seconds', 0.0) or 0.0):.1f}s window."
        )
    else:
        joined = " ".join(seg.text for seg in snapshot.segments).strip()
        st.text_area(
            "Benchmark transcript",
            value=joined,
            height=180,
            disabled=True,
            label_visibility="collapsed",
        )

        with st.expander("Segment-by-segment", expanded=False):
            for seg in snapshot.segments[-12:]:
                st.markdown(
                    f"**{seg.start_seconds:6.1f}s -> {seg.end_seconds:6.1f}s**  "
                    f"{seg.text}"
                )

    for error in benchmark.drain_errors():
        st.warning(error)


def _ensure_state() -> None:
    st.session_state.setdefault("pipeline", None)
    st.session_state.setdefault("pipeline_signature", None)
    st.session_state.setdefault("benchmark_pipeline", None)
    st.session_state.setdefault("benchmark_pipeline_signature", None)
    st.session_state.setdefault("mic_active", False)


if __name__ == "__main__":
    main()
