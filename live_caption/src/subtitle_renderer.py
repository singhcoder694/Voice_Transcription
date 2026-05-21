"""DHH-style subtitle band renderer.

Wired for the Whisper-only pipeline. The band shows only finalised /
in-progress caption text - the previous "Listening..." and
"Transcribing..." status indicators have been removed so the surface
stays calm while you speak.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Iterable

from .config import SubtitleStyle, hex_to_rgba


EMPTY_CAPTION = "Captions will appear here when you speak"


@dataclass
class CaptionLineView:
    text: str
    is_final: bool = True


@dataclass
class _VisibleSlot:
    text: str
    role: str          # "is-current" | "is-previous" | "is-history" | "is-leaving"
    is_final: bool


def render_band(
    style: SubtitleStyle,
    *,
    confirmed_lines: Iterable[CaptionLineView] = (),
    status: str = "idle",
    listening_seconds: float = 0.0,
    pending_jobs: int = 0,
) -> str:
    """Render the DHH-style subtitle band.

    ``status``, ``listening_seconds`` and ``pending_jobs`` are accepted
    for backwards compatibility with callers but no longer rendered -
    the status badge and "Listening..." / "Transcribing..." placeholder
    lines have been removed. ``CaptionLineView`` entries flagged
    ``is_final=False`` still render in italic with a typing cursor so
    users can tell an in-progress line from a finalised one.
    """

    del status, listening_seconds, pending_jobs  # status indicators removed

    lines = list(confirmed_lines)

    # Build the visible slot list from the bottom (newest) upward. The
    # newest line takes the "current" slot; older lines fade above.
    # In-flight lines without text yet are skipped so the band shows
    # only real caption text (no "Listening..." / "Transcribing..."
    # placeholder slots).
    slots: list[_VisibleSlot] = []
    for line in lines[-style.max_lines :]:
        text = line.text.strip()
        if not text:
            continue
        slots.append(
            _VisibleSlot(
                text=text,
                role="is-current",
                is_final=line.is_final,
            )
        )

    # Assign role classes from bottom (newest) to top (older).
    if slots:
        for offset, slot in enumerate(reversed(slots)):
            if offset == 0:
                slot.role = "is-current"
            elif offset == 1:
                slot.role = "is-previous"
            else:
                slot.role = "is-history"

    is_empty = not slots
    muted_class = " is-empty" if is_empty else ""

    anchor_rule = _anchor_rule(style)
    background = hex_to_rgba(style.background_color, style.background_opacity)
    stack_html = _stack_html(slots)

    return f"""
<style>
    .caption-preview-frame {{
        position: relative;
        min-height: 320px;
        overflow: hidden;
        border-radius: 22px;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background:
            radial-gradient(circle at 20% 18%, rgba(59, 130, 246, 0.24), transparent 26%),
            linear-gradient(135deg, #111827 0%, #1f2937 45%, #020617 100%);
        box-shadow: inset 0 0 0 1px rgba(255,255,255,0.04);
    }}
    .caption-preview-title {{
        position: absolute;
        top: 24px;
        left: 32px;
        max-width: 58%;
        color: rgba(226, 232, 240, 0.78);
        font-family: {style.font_family};
        font-size: 22px;
        line-height: 1.35;
    }}
    .caption-status-badge {{
        position: absolute;
        top: 26px;
        right: 28px;
        display: inline-flex;
        align-items: center;
        gap: 10px;
        padding: 7px 14px 7px 12px;
        border-radius: 999px;
        background: rgba(15, 23, 42, 0.78);
        color: rgba(248, 250, 252, 0.94);
        font: 600 12px {style.font_family};
        letter-spacing: 0.08em;
        text-transform: uppercase;
        border: 1px solid rgba(255,255,255,0.12);
    }}
    .caption-status-dot {{
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #64748b;
    }}
    .caption-status-badge.is-listening .caption-status-dot {{
        background: #ef4444;
        animation: caption-listening-pulse 1.1s ease-in-out infinite;
    }}
    .caption-status-badge.is-transcribing .caption-status-dot {{
        background: transparent;
        border: 2px solid rgba(248, 250, 252, 0.85);
        border-top-color: transparent;
        animation: caption-transcribing-spin 0.85s linear infinite;
    }}
    @keyframes caption-listening-pulse {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }}
        50%      {{ box-shadow: 0 0 0 7px rgba(239, 68, 68, 0); }}
    }}
    @keyframes caption-transcribing-spin {{
        to {{ transform: rotate(360deg); }}
    }}
    .subtitle-band {{
        position: absolute;
        {anchor_rule}
        left: 50%;
        transform: translateX(-50%);
        width: {style.width_percent}%;
        box-sizing: border-box;
        padding: 16px 26px;
        border-radius: {style.border_radius}px;
        background: {background};
        color: {style.text_color};
        font-family: {style.font_family};
        font-size: {style.font_size}px;
        font-weight: 700;
        line-height: {style.line_height};
        letter-spacing: 0.01em;
        text-align: center;
        text-shadow: 0 2px 6px rgba(0,0,0,0.72);
        box-shadow: 0 18px 56px rgba(0, 0, 0, 0.28);
        backdrop-filter: blur(10px);
    }}
    {_caption_stack_css(style)}
    .subtitle-band.is-empty {{
        color: rgba(255,255,255,0.62);
        font-style: italic;
        font-weight: 500;
    }}
</style>
<div class="caption-preview-frame">
    <div class="caption-preview-title">
        Live subtitle band<br>
        Whisper transcribes each phrase end-to-end.
    </div>
    <div class="subtitle-band{muted_class}">
        <div class="subtitle-text">{stack_html}</div>
    </div>
</div>
"""


def _stack_html(slots: list[_VisibleSlot]) -> str:
    if not slots:
        return (
            '<span class="caption-line is-current is-empty-placeholder">'
            f"{html.escape(EMPTY_CAPTION)}</span>"
        )

    pieces: list[str] = []
    for slot in slots:
        modifier = " is-in-flight" if not slot.is_final else ""
        cursor = (
            '<span class="caption-cursor"></span>' if not slot.is_final else ""
        )
        class_attr = f"caption-line {slot.role}{modifier}"
        pieces.append(
            f'<span class="{class_attr}">{html.escape(slot.text)}{cursor}</span>'
        )
    return "".join(pieces)


def _caption_stack_css(style: SubtitleStyle) -> str:
    height_rule = f"calc({style.max_lines} * {style.line_height}em)"
    line_rule = f"{style.line_height}em"
    return f"""
    .subtitle-text {{
        position: relative;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        min-height: {height_rule};
        max-height: {height_rule};
        overflow: hidden;
        text-align: center;
    }}
    .subtitle-text .caption-line {{
        display: block;
        width: 100%;
        word-break: break-word;
        will-change: transform, opacity, filter;
        transform-origin: center bottom;
    }}
    .subtitle-text .caption-line.is-current:not(.is-in-flight) {{
        opacity: 1;
        animation: caption-rise-in 320ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .subtitle-text .caption-line.is-current.is-in-flight {{
        opacity: 1;
    }}
    .subtitle-text .caption-line.is-previous {{
        opacity: 0.5;
        animation: caption-rise-in 360ms cubic-bezier(0.22, 1, 0.36, 1) both;
    }}
    .subtitle-text .caption-line.is-history {{
        opacity: 0.55;
    }}
    .subtitle-text .caption-line.is-leaving {{
        position: absolute;
        left: 0;
        right: 0;
        bottom: {line_rule};
        opacity: 0;
        pointer-events: none;
        animation: caption-rise-out 480ms cubic-bezier(0.4, 0, 0.2, 1) forwards;
    }}
    .subtitle-text .caption-line.is-in-flight {{
        font-style: italic;
        opacity: 0.9;
    }}
    .subtitle-text .caption-line.is-in-flight.is-previous,
    .subtitle-text .caption-line.is-in-flight.is-history {{
        opacity: 0.55;
    }}
    .subtitle-text .caption-cursor {{
        display: inline-block;
        width: 0.08em;
        height: 0.92em;
        margin-left: 0.18em;
        vertical-align: -0.1em;
        background: currentColor;
        opacity: 0.75;
        animation: caption-cursor-blink 0.95s steps(1, end) infinite;
    }}
    @keyframes caption-cursor-blink {{
        0%, 49%  {{ opacity: 0.85; }}
        50%, 100% {{ opacity: 0; }}
    }}
    .subtitle-text .is-empty-placeholder {{
        color: rgba(255,255,255,0.6);
        font-style: italic;
        font-weight: 500;
    }}
    .subtitle-text .caption-status-line {{
        display: inline-flex;
        align-items: baseline;
        justify-content: center;
        gap: 14px;
        font-style: italic;
        font-weight: 500;
        opacity: 0.85;
    }}
    .subtitle-text .caption-status-line .status-label {{
        letter-spacing: 0.02em;
    }}
    .subtitle-text .status-bars {{
        display: inline-flex;
        align-items: flex-end;
        gap: 4px;
        height: 0.85em;
    }}
    .subtitle-text .status-bars .status-bar {{
        display: inline-block;
        width: 0.16em;
        height: 100%;
        background: currentColor;
        border-radius: 2px;
        opacity: 0.85;
        transform-origin: bottom;
        animation: caption-listening-bars 0.9s ease-in-out infinite;
        animation-delay: calc(var(--i, 0) * 90ms);
    }}
    .subtitle-text .status-dots {{
        display: inline-flex;
        gap: 6px;
    }}
    .subtitle-text .status-dots .status-dot {{
        display: inline-block;
        width: 0.32em;
        height: 0.32em;
        background: currentColor;
        border-radius: 50%;
        opacity: 0.85;
        animation: caption-transcribing-dots 1.2s ease-in-out infinite;
        animation-delay: calc(var(--i, 0) * 180ms);
    }}
    @keyframes caption-rise-in {{
        0%   {{ opacity: 0; transform: translateY(95%); filter: blur(2px); }}
        55%  {{ filter: blur(0); }}
        100% {{ transform: translateY(0); filter: blur(0); }}
    }}
    @keyframes caption-rise-out {{
        0%   {{ opacity: 0.5; transform: translateY(0); filter: blur(0); }}
        100% {{ opacity: 0; transform: translateY(-110%); filter: blur(3px); }}
    }}
    @keyframes caption-listening-bars {{
        0%, 100% {{ transform: scaleY(0.35); }}
        50%      {{ transform: scaleY(1); }}
    }}
    @keyframes caption-transcribing-dots {{
        0%, 80%, 100% {{ transform: translateY(0); opacity: 0.4; }}
        40%           {{ transform: translateY(-30%); opacity: 1; }}
    }}
    """


def _anchor_rule(style: SubtitleStyle) -> str:
    return f"{style.position}: {style.vertical_offset}px;"
