"""Generate a committee-ready, slide-style architecture overview PDF.

Produces `outputs/architecture_overview.pdf` using ReportLab. Each page is a
self-contained "slide" with one major idea, large title, supporting visuals
(box-and-arrow diagrams drawn as native ReportLab shapes), and concise text.

Run:
    .venv/bin/python scripts/generate_architecture_pdf.py
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, List, Tuple

from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import landscape
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.pdfbase.pdfmetrics import stringWidth


# ---------------------------------------------------------------------------
# Page geometry & palette
# ---------------------------------------------------------------------------

PAGE_SIZE = landscape((13.333 * inch, 7.5 * inch))  # 16:9 widescreen
PAGE_W, PAGE_H = PAGE_SIZE

MARGIN_X = 0.6 * inch
MARGIN_TOP = 0.5 * inch
MARGIN_BOTTOM = 0.55 * inch

# Palette: clean, technical, presentation-friendly.
COLOR_BG = HexColor("#FFFFFF")
COLOR_TITLE = HexColor("#0F172A")        # slate-900
COLOR_ACCENT = HexColor("#2563EB")       # blue-600
COLOR_ACCENT_SOFT = HexColor("#DBEAFE")  # blue-100
COLOR_TEXT = HexColor("#1F2937")         # gray-800
COLOR_MUTED = HexColor("#64748B")        # slate-500
COLOR_RULE = HexColor("#E2E8F0")         # slate-200
COLOR_BOX_FILL = HexColor("#F1F5F9")     # slate-100
COLOR_BOX_STROKE = HexColor("#334155")   # slate-700
COLOR_TIER_A = HexColor("#DCFCE7")       # green-100
COLOR_TIER_A_S = HexColor("#15803D")     # green-700
COLOR_TIER_B = HexColor("#FEF3C7")       # amber-100
COLOR_TIER_B_S = HexColor("#B45309")     # amber-700
COLOR_TIER_C = HexColor("#FEE2E2")       # red-100
COLOR_TIER_C_S = HexColor("#B91C1C")     # red-700
COLOR_GOOD = HexColor("#16A34A")
COLOR_WARN = HexColor("#DC2626")


# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PATCHES_FILE = (
    OUTPUTS_DIR
    / "Introduction to integral calculus  Accumulation and Riemann sums"
    "  AP Calculus AB  Khan Academy_math_patches.txt"
)
OUTPUT_PDF = OUTPUTS_DIR / "architecture_overview.pdf"


# ---------------------------------------------------------------------------
# Sample patch parsing
# ---------------------------------------------------------------------------


@dataclass
class MathPatch:
    segment: int
    time_start: float
    time_end: float
    spoken: str
    latex: str
    source: str
    score: float


def parse_math_patches(path: Path) -> List[MathPatch]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    patches: List[MathPatch] = []
    for block in blocks:
        header = re.match(r"segment=(\d+)\s+time=([\d.]+)-([\d.]+)s", block)
        if not header:
            continue
        spoken = re.search(r"spoken:\s*(.*)", block)
        latex = re.search(r"latex\s*:\s*(.*)", block)
        source = re.search(r"source:\s*(.*)", block)
        score = re.search(r"score\s*:\s*([\d.]+)", block)
        patches.append(
            MathPatch(
                segment=int(header.group(1)),
                time_start=float(header.group(2)),
                time_end=float(header.group(3)),
                spoken=(spoken.group(1).strip() if spoken else ""),
                latex=(latex.group(1).strip() if latex else ""),
                source=(source.group(1).strip() if source else ""),
                score=float(score.group(1)) if score else 0.0,
            )
        )
    return patches


def pick_sample_patches(all_patches: List[MathPatch], limit: int = 8) -> List[MathPatch]:
    """Pick a diverse, representative set: prefer unique (spoken -> latex) pairs."""
    seen: set[Tuple[str, str]] = set()
    chosen: List[MathPatch] = []
    for p in all_patches:
        key = (p.spoken, p.latex)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(p)
        if len(chosen) >= limit:
            break
    # If we still have room and only one unique pair, fall back to raw order.
    if len(chosen) < limit:
        for p in all_patches:
            if p not in chosen:
                chosen.append(p)
                if len(chosen) >= limit:
                    break
    return chosen


# ---------------------------------------------------------------------------
# Low-level drawing helpers
# ---------------------------------------------------------------------------


def draw_slide_chrome(c: pdfcanvas.Canvas, title: str, slide_no: int, total: int) -> None:
    """Draw the common slide chrome: title, underline, footer, slide number."""
    # Background.
    c.setFillColor(COLOR_BG)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    # Top accent stripe.
    c.setFillColor(COLOR_ACCENT)
    c.rect(0, PAGE_H - 0.18 * inch, PAGE_W, 0.18 * inch, stroke=0, fill=1)

    # Title.
    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica-Bold", 26)
    c.drawString(MARGIN_X, PAGE_H - 0.7 * inch, title)

    # Title underline.
    c.setStrokeColor(COLOR_RULE)
    c.setLineWidth(0.7)
    c.line(
        MARGIN_X,
        PAGE_H - 0.82 * inch,
        PAGE_W - MARGIN_X,
        PAGE_H - 0.82 * inch,
    )

    # Footer.
    c.setFillColor(COLOR_MUTED)
    c.setFont("Helvetica", 8.5)
    c.drawString(
        MARGIN_X,
        0.3 * inch,
        "Voice Transcription -- Architecture Overview",
    )
    c.drawRightString(
        PAGE_W - MARGIN_X,
        0.3 * inch,
        f"Slide {slide_no} / {total}",
    )


def content_top() -> float:
    """Y-coordinate where slide content starts (under title underline)."""
    return PAGE_H - 1.05 * inch


def draw_wrapped_text(
    c: pdfcanvas.Canvas,
    x: float,
    y_top: float,
    width: float,
    text: str,
    font_name: str = "Helvetica",
    font_size: float = 13,
    leading: float = 17,
    color: colors.Color = COLOR_TEXT,
) -> float:
    """Word-wrap and draw text. Returns the y position after the last line."""
    c.setFont(font_name, font_size)
    c.setFillColor(color)
    words = text.split()
    line: List[str] = []
    y = y_top
    for word in words:
        candidate = " ".join(line + [word])
        if stringWidth(candidate, font_name, font_size) <= width:
            line.append(word)
        else:
            c.drawString(x, y, " ".join(line))
            y -= leading
            line = [word]
    if line:
        c.drawString(x, y, " ".join(line))
        y -= leading
    return y


def draw_bullets(
    c: pdfcanvas.Canvas,
    x: float,
    y_top: float,
    width: float,
    items: List[str],
    font_size: float = 13,
    leading: float = 19,
    bullet: str = "\u2022",
    color: colors.Color = COLOR_TEXT,
) -> float:
    """Draw bullet items. Returns y after the last bullet."""
    y = y_top
    for item in items:
        c.setFont("Helvetica-Bold", font_size)
        c.setFillColor(COLOR_ACCENT)
        c.drawString(x, y, bullet)
        y_after = draw_wrapped_text(
            c,
            x + 0.22 * inch,
            y,
            width - 0.22 * inch,
            item,
            font_name="Helvetica",
            font_size=font_size,
            leading=leading - 2,
            color=color,
        )
        # Move down: at least one line gap.
        y = min(y_after, y - leading)
    return y


def draw_box(
    c: pdfcanvas.Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    sub: str = "",
    fill: colors.Color = COLOR_BOX_FILL,
    stroke: colors.Color = COLOR_BOX_STROKE,
    text_color: colors.Color = COLOR_TITLE,
    sub_color: colors.Color = COLOR_MUTED,
    radius: float = 8,
    title_size: float = 12,
    sub_size: float = 9,
) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(stroke)
    c.setLineWidth(1.2)
    c.roundRect(x, y, w, h, radius, stroke=1, fill=1)

    c.setFillColor(text_color)
    c.setFont("Helvetica-Bold", title_size)
    label_y = y + h / 2 + (2 if sub else -title_size / 3)
    # Center label horizontally.
    label_w = stringWidth(label, "Helvetica-Bold", title_size)
    c.drawString(x + (w - label_w) / 2, label_y, label)

    if sub:
        c.setFillColor(sub_color)
        c.setFont("Helvetica", sub_size)
        sub_w = stringWidth(sub, "Helvetica", sub_size)
        c.drawString(x + (w - sub_w) / 2, y + h / 2 - sub_size - 1, sub)


def draw_arrow(
    c: pdfcanvas.Canvas,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: colors.Color = COLOR_BOX_STROKE,
    width: float = 1.4,
    head: float = 7,
    label: str = "",
    label_color: colors.Color = COLOR_MUTED,
    label_size: float = 9,
    dashed: bool = False,
) -> None:
    c.setStrokeColor(color)
    c.setFillColor(color)
    c.setLineWidth(width)
    if dashed:
        c.setDash(3, 3)
    c.line(x1, y1, x2, y2)
    if dashed:
        c.setDash()  # reset

    # Arrow head.
    import math

    angle = math.atan2(y2 - y1, x2 - x1)
    left_x = x2 - head * math.cos(angle - math.pi / 6)
    left_y = y2 - head * math.sin(angle - math.pi / 6)
    right_x = x2 - head * math.cos(angle + math.pi / 6)
    right_y = y2 - head * math.sin(angle + math.pi / 6)
    p = c.beginPath()
    p.moveTo(x2, y2)
    p.lineTo(left_x, left_y)
    p.lineTo(right_x, right_y)
    p.close()
    c.drawPath(p, stroke=0, fill=1)

    if label:
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2 + 4
        c.setFillColor(label_color)
        c.setFont("Helvetica-Oblique", label_size)
        label_w = stringWidth(label, "Helvetica-Oblique", label_size)
        c.drawString(mid_x - label_w / 2, mid_y, label)


def draw_checklist(
    c: pdfcanvas.Canvas,
    x: float,
    y_top: float,
    width: float,
    items: List[Tuple[bool, str]],
    font_size: float = 13,
    leading: float = 22,
) -> float:
    y = y_top
    for done, text in items:
        mark = "\u2713" if done else "\u25CB"  # check or open circle
        mark_color = COLOR_GOOD if done else COLOR_MUTED
        c.setFillColor(mark_color)
        c.setFont("Helvetica-Bold", font_size + 1)
        c.drawString(x, y, mark)
        y_after = draw_wrapped_text(
            c,
            x + 0.28 * inch,
            y,
            width - 0.28 * inch,
            text,
            font_name="Helvetica",
            font_size=font_size,
            leading=leading - 4,
            color=COLOR_TEXT,
        )
        y = min(y_after, y - leading)
    return y


def draw_table(
    c: pdfcanvas.Canvas,
    x: float,
    y_top: float,
    col_widths: List[float],
    headers: List[str],
    rows: List[List[str]],
    header_fill: colors.Color = COLOR_ACCENT,
    header_text: colors.Color = HexColor("#FFFFFF"),
    row_fill_alt: colors.Color = HexColor("#F8FAFC"),
    cell_text: colors.Color = COLOR_TEXT,
    font_size: float = 10.5,
    row_height: float = 0.32 * inch,
    header_height: float = 0.36 * inch,
) -> float:
    total_w = sum(col_widths)

    # Header.
    c.setFillColor(header_fill)
    c.rect(x, y_top - header_height, total_w, header_height, stroke=0, fill=1)
    c.setFillColor(header_text)
    c.setFont("Helvetica-Bold", font_size + 0.5)
    cx = x
    for h, w in zip(headers, col_widths):
        c.drawString(cx + 6, y_top - header_height + 10, h)
        cx += w

    # Rows.
    y = y_top - header_height
    for i, row in enumerate(rows):
        if i % 2 == 1:
            c.setFillColor(row_fill_alt)
            c.rect(x, y - row_height, total_w, row_height, stroke=0, fill=1)
        c.setFillColor(cell_text)
        cx = x
        for cell, w in zip(row, col_widths):
            # Truncate gracefully if too wide.
            text = cell
            while stringWidth(text, "Helvetica", font_size) > w - 12 and len(text) > 4:
                text = text[:-2]
            if text != cell:
                text = text.rstrip() + "..."
            font = "Helvetica"
            if "$" in cell or "\\" in cell:
                font = "Courier"
            c.setFont(font, font_size)
            c.drawString(cx + 6, y - row_height + 10, text)
            cx += w
        y -= row_height

    # Outer border.
    c.setStrokeColor(COLOR_RULE)
    c.setLineWidth(0.5)
    c.rect(x, y, total_w, y_top - y, stroke=1, fill=0)
    return y


# ---------------------------------------------------------------------------
# Slide implementations
# ---------------------------------------------------------------------------


def slide_title(c: pdfcanvas.Canvas) -> None:
    # Solid accent background banner.
    c.setFillColor(COLOR_BG)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    c.setFillColor(COLOR_ACCENT)
    c.rect(0, PAGE_H * 0.62, PAGE_W, PAGE_H * 0.38, stroke=0, fill=1)

    c.setFillColor(HexColor("#FFFFFF"))
    c.setFont("Helvetica-Bold", 44)
    c.drawString(MARGIN_X, PAGE_H * 0.78, "Voice Transcription")
    c.setFont("Helvetica", 22)
    c.drawString(
        MARGIN_X,
        PAGE_H * 0.78 - 38,
        "Live lecture captions with math-aware rendering",
    )

    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(MARGIN_X, PAGE_H * 0.52, "Architecture Overview")

    c.setFillColor(COLOR_TEXT)
    c.setFont("Helvetica", 13)
    c.drawString(MARGIN_X, PAGE_H * 0.52 - 22, "Target audience: IITs first, then other engineering colleges")
    c.drawString(MARGIN_X, PAGE_H * 0.52 - 42, f"Prepared: {date.today().isoformat()}")

    # Tech stack pills along the bottom.
    pills = [
        "Python 3.12",
        "faster-whisper",
        "Async pub/sub",
        "ReportLab",
        "Local-first",
        "Hybrid math pipeline",
    ]
    pill_y = 1.0 * inch
    pill_x = MARGIN_X
    c.setFont("Helvetica-Bold", 10)
    for label in pills:
        w = stringWidth(label, "Helvetica-Bold", 10) + 16
        c.setFillColor(COLOR_ACCENT_SOFT)
        c.setStrokeColor(COLOR_ACCENT)
        c.roundRect(pill_x, pill_y, w, 22, 11, stroke=1, fill=1)
        c.setFillColor(COLOR_ACCENT)
        c.drawString(pill_x + 8, pill_y + 7, label)
        pill_x += w + 8


def slide_problem_goal(c: pdfcanvas.Canvas) -> None:
    y = content_top() - 0.1 * inch
    draw_wrapped_text(
        c,
        MARGIN_X,
        y,
        PAGE_W - 2 * MARGIN_X,
        "Lecture audio -> readable captions, in real time, with proper math notation, "
        "running on the institution's own hardware.",
        font_name="Helvetica-Oblique",
        font_size=15,
        leading=20,
        color=COLOR_MUTED,
    )

    # Three goal cards.
    card_w = (PAGE_W - 2 * MARGIN_X - 0.6 * inch) / 3
    card_h = 2.4 * inch
    card_y = content_top() - 0.9 * inch - card_h
    titles = ["Latency", "Math notation", "Local-first"]
    bodies = [
        "Interim captions in under ~1.5s; finalized text and math patches stream in shortly after.",
        "Spoken math (\"sum from i equals 1 to n\") rendered as LaTeX so students see correct symbols.",
        "Runs on classroom / department hardware. Optional, gated LLM calls. No mandatory cloud.",
    ]
    icons = ["t < 1.5s", "\u03A3  \u222B", "On-prem"]
    accents = [COLOR_ACCENT, HexColor("#7C3AED"), HexColor("#059669")]
    for i in range(3):
        x = MARGIN_X + i * (card_w + 0.3 * inch)
        c.setFillColor(COLOR_BOX_FILL)
        c.setStrokeColor(accents[i])
        c.setLineWidth(1.6)
        c.roundRect(x, card_y, card_w, card_h, 14, stroke=1, fill=1)

        c.setFillColor(accents[i])
        c.setFont("Helvetica-Bold", 22)
        c.drawString(x + 0.25 * inch, card_y + card_h - 0.5 * inch, icons[i])

        c.setFillColor(COLOR_TITLE)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(x + 0.25 * inch, card_y + card_h - 0.95 * inch, titles[i])

        draw_wrapped_text(
            c,
            x + 0.25 * inch,
            card_y + card_h - 1.25 * inch,
            card_w - 0.5 * inch,
            bodies[i],
            font_size=11.5,
            leading=15,
            color=COLOR_TEXT,
        )


def slide_high_level(c: pdfcanvas.Canvas) -> None:
    # Pipeline boxes left -> right.
    y_top = content_top()
    box_h = 1.4 * inch
    box_y = y_top - 2.6 * inch

    labels = [
        ("Mic", "Lecture hall input"),
        ("Edge Capture", "VAD + framing"),
        ("ASR\n(Whisper)", "interim + final"),
        ("Orchestrator", "session + state"),
        ("Math Service", "spoken -> LaTeX"),
        ("Projector UI", "captions + math"),
    ]
    n = len(labels)
    total_w = PAGE_W - 2 * MARGIN_X
    gap = 0.25 * inch
    box_w = (total_w - gap * (n - 1)) / n
    xs: List[float] = []
    for i, (label, sub) in enumerate(labels):
        x = MARGIN_X + i * (box_w + gap)
        xs.append(x)
        # Allow simple two-line labels.
        main_label = label.replace("\n", " ")
        draw_box(
            c,
            x,
            box_y,
            box_w,
            box_h,
            main_label,
            sub,
            fill=COLOR_ACCENT_SOFT if i in (2, 4) else COLOR_BOX_FILL,
            stroke=COLOR_ACCENT if i in (2, 4) else COLOR_BOX_STROKE,
            text_color=COLOR_TITLE,
            sub_color=COLOR_MUTED,
        )

    # Arrows between boxes.
    arrow_y = box_y + box_h / 2
    for i in range(n - 1):
        x1 = xs[i] + box_w + 2
        x2 = xs[i + 1] - 2
        draw_arrow(c, x1, arrow_y, x2, arrow_y, color=COLOR_ACCENT, width=1.6)

    # Top legend / contracts band.
    legend_y = box_y - 0.55 * inch
    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(MARGIN_X, legend_y, "Event flow:")

    flow_items = [
        "audio chunks",
        "TranscriptInterim",
        "TranscriptFinal",
        "MathPatchProposed",
        "MathPatchApplied / TranscriptCorrected",
    ]
    c.setFillColor(COLOR_TEXT)
    c.setFont("Courier", 10.5)
    item_x = MARGIN_X + 0.95 * inch
    for item in flow_items:
        c.drawString(item_x, legend_y, item)
        item_x += stringWidth(item, "Courier", 10.5) + 18
        c.setFillColor(COLOR_MUTED)
        c.drawString(item_x - 14, legend_y, "->")
        c.setFillColor(COLOR_TEXT)

    # Bottom callout.
    note_y = legend_y - 0.55 * inch
    c.setFillColor(COLOR_MUTED)
    c.setFont("Helvetica-Oblique", 11)
    c.drawString(
        MARGIN_X,
        note_y,
        "All stages communicate via typed events (packages/contracts/src/events.py); each can be swapped or scaled independently.",
    )


def slide_build_status(c: pdfcanvas.Canvas) -> None:
    items = [
        (True, "Edge audio capture + segmentation"),
        (True, "ASR via faster-whisper (Khan Academy MP3 validated end-to-end)"),
        (True, "Typed event contracts (TranscriptInterim/Final, MathPatchProposed, ...)"),
        (True, "Transcript orchestrator with session manager + confidence gating"),
        (True, "Deterministic calculus parser (Tier A)"),
        (True, "Hybrid lecture-phrase normalizer (Tier B) -- jumped from 0 -> 16 math matches"),
        (False, "LLM fallback (Tier C) -- contract defined, runtime gated, default off"),
        (False, "Projector UI polish + per-classroom calibration profiles"),
        (False, "Multi-institution deployment automation"),
    ]
    y = content_top() - 0.2 * inch
    draw_wrapped_text(
        c,
        MARGIN_X,
        y,
        PAGE_W - 2 * MARGIN_X,
        "What is built today (checked) vs. what is next (open).",
        font_name="Helvetica-Oblique",
        font_size=13,
        leading=18,
        color=COLOR_MUTED,
    )

    # Two-column layout.
    half_w = (PAGE_W - 2 * MARGIN_X - 0.5 * inch) / 2
    left = items[: len(items) // 2 + len(items) % 2]
    right = items[len(items) // 2 + len(items) % 2 :]
    draw_checklist(c, MARGIN_X, content_top() - 0.7 * inch, half_w, left)
    draw_checklist(
        c,
        MARGIN_X + half_w + 0.5 * inch,
        content_top() - 0.7 * inch,
        half_w,
        right,
    )


def slide_event_contracts(c: pdfcanvas.Canvas) -> None:
    # Five event boxes in a row, with a confidence-model band underneath.
    y_top = content_top() - 0.15 * inch
    events = [
        ("TranscriptInterim", "in-flight ASR text"),
        ("TranscriptFinal", "stable utterance"),
        ("MathPatchProposed", "spoken -> LaTeX (rule/LLM)"),
        ("MathPatchApplied", "patch accepted by orchestrator"),
        ("TranscriptCorrected", "post-hoc edit / rollback"),
    ]
    n = len(events)
    box_h = 1.6 * inch
    total_w = PAGE_W - 2 * MARGIN_X
    gap = 0.2 * inch
    box_w = (total_w - gap * (n - 1)) / n
    box_y = y_top - box_h
    fills = [
        COLOR_ACCENT_SOFT,
        COLOR_ACCENT_SOFT,
        COLOR_TIER_B,
        HexColor("#E0F2FE"),
        HexColor("#F1F5F9"),
    ]
    strokes = [
        COLOR_ACCENT,
        COLOR_ACCENT,
        COLOR_TIER_B_S,
        HexColor("#0284C7"),
        COLOR_BOX_STROKE,
    ]
    for i, (label, sub) in enumerate(events):
        x = MARGIN_X + i * (box_w + gap)
        draw_box(
            c,
            x,
            box_y,
            box_w,
            box_h,
            label,
            sub,
            fill=fills[i],
            stroke=strokes[i],
            title_size=11.5,
            sub_size=9,
        )

    # Confidence model band.
    band_y = box_y - 1.6 * inch
    band_h = 1.3 * inch
    c.setFillColor(COLOR_BOX_FILL)
    c.setStrokeColor(COLOR_RULE)
    c.roundRect(MARGIN_X, band_y, PAGE_W - 2 * MARGIN_X, band_h, 10, stroke=1, fill=1)
    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(MARGIN_X + 14, band_y + band_h - 22, "Confidence model carried on every event")
    bullets = [
        "asr_confidence: 0..1 from Whisper segment logprob",
        "math_confidence: 0..1 from parser / normalizer / LLM with source tag",
        "intent_score: how strongly the utterance looks like math (gates Tier C)",
        "Threshold-gated promotions: interim -> final -> patch applied",
    ]
    draw_bullets(
        c,
        MARGIN_X + 18,
        band_y + band_h - 44,
        PAGE_W - 2 * MARGIN_X - 36,
        bullets,
        font_size=11,
        leading=16,
    )

    # File reference.
    c.setFillColor(COLOR_MUTED)
    c.setFont("Helvetica-Oblique", 10)
    c.drawString(
        MARGIN_X,
        band_y - 18,
        "Source of truth: packages/contracts/src/events.py",
    )


def slide_edge_orchestrator(c: pdfcanvas.Canvas) -> None:
    # Three lifelines with messages flowing right.
    actors = ["Edge Capture", "Orchestrator", "Math Service"]
    actor_x = [MARGIN_X + 1.4 * inch, PAGE_W / 2, PAGE_W - MARGIN_X - 1.4 * inch]
    top_y = content_top() - 0.4 * inch
    bottom_y = MARGIN_BOTTOM + 0.6 * inch

    # Actor headers + lifelines.
    for name, x in zip(actors, actor_x):
        c.setFillColor(COLOR_ACCENT_SOFT)
        c.setStrokeColor(COLOR_ACCENT)
        c.roundRect(x - 1.1 * inch, top_y - 0.4 * inch, 2.2 * inch, 0.4 * inch, 8, stroke=1, fill=1)
        c.setFillColor(COLOR_TITLE)
        c.setFont("Helvetica-Bold", 13)
        label_w = stringWidth(name, "Helvetica-Bold", 13)
        c.drawString(x - label_w / 2, top_y - 0.27 * inch, name)
        c.setStrokeColor(COLOR_RULE)
        c.setDash(2, 3)
        c.setLineWidth(0.8)
        c.line(x, top_y - 0.4 * inch, x, bottom_y)
        c.setDash()

    # Messages.
    messages = [
        (0, 1, "TranscriptInterim", False),
        (0, 1, "TranscriptInterim (updated)", False),
        (0, 1, "TranscriptFinal", False),
        (1, 2, "request normalize(spoken)", False),
        (2, 1, "MathPatchProposed (latex, conf)", False),
        (1, 1, "if conf >= threshold -> MathPatchApplied", True),
        (1, 0, "TranscriptCorrected (broadcast)", False),
    ]

    msg_top = top_y - 0.7 * inch
    msg_gap = (msg_top - bottom_y - 0.2 * inch) / max(1, len(messages))
    for i, (src, dst, label, self_msg) in enumerate(messages):
        y = msg_top - i * msg_gap
        if self_msg:
            # Self-message arc.
            x = actor_x[src]
            c.setStrokeColor(COLOR_TIER_B_S)
            c.setLineWidth(1.4)
            c.line(x, y, x + 0.7 * inch, y)
            c.line(x + 0.7 * inch, y, x + 0.7 * inch, y - 14)
            draw_arrow(
                c,
                x + 0.7 * inch,
                y - 14,
                x + 0.05 * inch,
                y - 14,
                color=COLOR_TIER_B_S,
            )
            c.setFillColor(COLOR_TIER_B_S)
            c.setFont("Helvetica-Oblique", 10)
            c.drawString(x + 0.8 * inch, y - 4, label)
        else:
            x1 = actor_x[src]
            x2 = actor_x[dst]
            color = COLOR_ACCENT if dst > src else HexColor("#0284C7")
            draw_arrow(c, x1, y, x2, y, color=color, label=label, label_color=color)

    # Note.
    c.setFillColor(COLOR_MUTED)
    c.setFont("Helvetica-Oblique", 10.5)
    c.drawString(
        MARGIN_X,
        bottom_y - 8,
        "Promotion rules live in apps/transcript_orchestrator/src/session_manager.py.",
    )


def slide_math_pipeline(c: pdfcanvas.Canvas) -> None:
    # Three tiers stacked horizontally with arrows showing fallback.
    tier_y = content_top() - 2.6 * inch
    tier_h = 2.1 * inch
    total_w = PAGE_W - 2 * MARGIN_X
    gap = 0.35 * inch
    tier_w = (total_w - 2 * gap) / 3

    tiers = [
        (
            "Tier A -- Deterministic",
            "Calculus parser",
            "Handles canonical patterns: integrals, sums, deltas, derivatives.",
            "apps/math_service/src/parser/spoken_math_parser.py",
            COLOR_TIER_A,
            COLOR_TIER_A_S,
        ),
        (
            "Tier B -- Hybrid normalizer",
            "Lecture-phrase rules",
            "Function notation, equality chains, ranges, common spoken idioms.",
            "apps/math_service/src/parser/hybrid_math_normalizer.py",
            COLOR_TIER_B,
            COLOR_TIER_B_S,
        ),
        (
            "Tier C -- LLM fallback",
            "Gated, off by default",
            "Used only when intent is high AND deterministic confidence is low.",
            "(future) apps/math_service/src/llm_normalizer.py",
            COLOR_TIER_C,
            COLOR_TIER_C_S,
        ),
    ]
    for i, (title, subtitle, body, code_path, fill, stroke) in enumerate(tiers):
        x = MARGIN_X + i * (tier_w + gap)
        c.setFillColor(fill)
        c.setStrokeColor(stroke)
        c.setLineWidth(1.6)
        c.roundRect(x, tier_y, tier_w, tier_h, 12, stroke=1, fill=1)

        c.setFillColor(stroke)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(x + 14, tier_y + tier_h - 24, title)
        c.setFillColor(COLOR_TITLE)
        c.setFont("Helvetica-Bold", 12)
        c.drawString(x + 14, tier_y + tier_h - 44, subtitle)
        draw_wrapped_text(
            c,
            x + 14,
            tier_y + tier_h - 64,
            tier_w - 28,
            body,
            font_size=11,
            leading=15,
            color=COLOR_TEXT,
        )
        c.setFillColor(COLOR_MUTED)
        c.setFont("Courier", 8.5)
        # Wrap long paths.
        max_chars = int((tier_w - 28) / 5.3)
        if len(code_path) > max_chars:
            split = code_path.rfind("/", 0, max_chars)
            if split > 0:
                c.drawString(x + 14, tier_y + 26, code_path[: split + 1])
                c.drawString(x + 14, tier_y + 14, code_path[split + 1 :])
            else:
                c.drawString(x + 14, tier_y + 14, code_path)
        else:
            c.drawString(x + 14, tier_y + 14, code_path)

    # Fallback arrows from A -> B -> C.
    for i in range(2):
        x1 = MARGIN_X + (i + 1) * tier_w + i * gap
        x2 = x1 + gap
        y = tier_y + tier_h / 2
        draw_arrow(c, x1 + 2, y, x2 - 2, y, color=COLOR_MUTED, label="fallback", dashed=True)

    # Top headline.
    draw_wrapped_text(
        c,
        MARGIN_X,
        content_top() - 0.05 * inch,
        PAGE_W - 2 * MARGIN_X,
        "Spoken math is converted to LaTeX in three escalating tiers. "
        "We always try the cheap, deterministic path first.",
        font_name="Helvetica-Oblique",
        font_size=13,
        leading=18,
        color=COLOR_MUTED,
    )


def slide_cost_gating(c: pdfcanvas.Canvas) -> None:
    # Decision diamond + branches.
    cx = PAGE_W / 2
    top = content_top() - 0.3 * inch

    # Step boxes flowing down.
    steps_x = MARGIN_X + 0.5 * inch
    step_w = 2.4 * inch
    step_h = 0.55 * inch
    step_gap = 0.32 * inch
    steps = [
        "Utterance arrives",
        "Intent score >= 0.6 ?",
        "Det. confidence < 0.7 ?",
        "Token budget under cap?",
        "Cache miss?",
        "Call LLM (Tier C)",
    ]
    step_y = top - step_h
    for i, step in enumerate(steps):
        y = top - (i + 1) * (step_h + step_gap)
        is_decision = step.endswith("?")
        fill = COLOR_TIER_B if is_decision else COLOR_BOX_FILL
        stroke = COLOR_TIER_B_S if is_decision else COLOR_BOX_STROKE
        if step.startswith("Call LLM"):
            fill = COLOR_TIER_C
            stroke = COLOR_TIER_C_S
        draw_box(c, steps_x, y, step_w, step_h, step, "", fill=fill, stroke=stroke, title_size=11.5)
        if i < len(steps) - 1:
            draw_arrow(
                c,
                steps_x + step_w / 2,
                y - 2,
                steps_x + step_w / 2,
                y - step_gap + 2,
                color=COLOR_BOX_STROKE,
            )

    # On the right: the "rules" and what we do when checks fail.
    right_x = steps_x + step_w + 1.0 * inch
    right_w = PAGE_W - MARGIN_X - right_x
    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica-Bold", 15)
    c.drawString(right_x, top - 0.1 * inch, "Why this saves money")
    bullets = [
        "Most utterances never reach Tier C -- deterministic rules cover the high-frequency lecture patterns.",
        "Per-session and per-normalized-phrase caches collapse duplicate LLM calls (e.g. 'delta x' is computed once).",
        "Hard token cap per call; batched requests when several patches are in flight.",
        "Any 'no' answer drops back to the best deterministic guess + low math_confidence -- user still gets text.",
        "Operators can flip Tier C off entirely; pipeline degrades gracefully to Tier A + B.",
    ]
    draw_bullets(c, right_x, top - 0.45 * inch, right_w, bullets, font_size=11.5, leading=18)


def slide_validation(c: pdfcanvas.Canvas) -> None:
    # KPI cards along the top.
    kpis = [
        ("122", "segments transcribed", COLOR_ACCENT),
        ("English", "language detected (prob 1.000)", HexColor("#059669")),
        ("16", "math matches (was 0 before hybrid)", COLOR_TIER_B_S),
    ]
    kpi_w = (PAGE_W - 2 * MARGIN_X - 0.6 * inch) / 3
    kpi_h = 1.4 * inch
    kpi_y = content_top() - kpi_h - 0.2 * inch
    for i, (big, small, col) in enumerate(kpis):
        x = MARGIN_X + i * (kpi_w + 0.3 * inch)
        c.setFillColor(HexColor("#F8FAFC"))
        c.setStrokeColor(col)
        c.setLineWidth(1.6)
        c.roundRect(x, kpi_y, kpi_w, kpi_h, 12, stroke=1, fill=1)
        c.setFillColor(col)
        c.setFont("Helvetica-Bold", 36)
        c.drawString(x + 18, kpi_y + kpi_h - 50, big)
        c.setFillColor(COLOR_TEXT)
        c.setFont("Helvetica", 12.5)
        draw_wrapped_text(
            c,
            x + 18,
            kpi_y + kpi_h - 70,
            kpi_w - 36,
            small,
            font_size=12,
            leading=15,
            color=COLOR_TEXT,
        )

    # Two highlighted example conversions.
    ex_y = kpi_y - 0.4 * inch
    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(MARGIN_X, ex_y, "Highlight conversions from the Khan Academy run")

    examples = [
        ("y is equal to f of x", "y=f(x)"),
        ("sum from i equals one to n of x sub i", r"\sum_{i=1}^{n} x_i"),
    ]
    row_h = 0.7 * inch
    for i, (spoken, latex) in enumerate(examples):
        ry = ex_y - 0.3 * inch - i * (row_h + 0.18 * inch)
        # Spoken side.
        c.setFillColor(COLOR_BOX_FILL)
        c.setStrokeColor(COLOR_RULE)
        c.roundRect(MARGIN_X, ry - row_h, 4.6 * inch, row_h, 8, stroke=1, fill=1)
        c.setFillColor(COLOR_MUTED)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(MARGIN_X + 10, ry - 18, "SPOKEN")
        c.setFillColor(COLOR_TEXT)
        c.setFont("Helvetica", 13)
        c.drawString(MARGIN_X + 10, ry - 40, spoken)

        # Arrow.
        ax1 = MARGIN_X + 4.6 * inch + 6
        ax2 = ax1 + 0.55 * inch
        draw_arrow(c, ax1, ry - row_h / 2, ax2, ry - row_h / 2, color=COLOR_ACCENT, width=2, head=9)

        # LaTeX side.
        latex_x = ax2 + 6
        c.setFillColor(COLOR_ACCENT_SOFT)
        c.setStrokeColor(COLOR_ACCENT)
        c.roundRect(latex_x, ry - row_h, PAGE_W - MARGIN_X - latex_x, row_h, 8, stroke=1, fill=1)
        c.setFillColor(COLOR_ACCENT)
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(latex_x + 10, ry - 18, "LATEX")
        c.setFillColor(COLOR_TITLE)
        c.setFont("Courier-Bold", 14)
        c.drawString(latex_x + 10, ry - 40, latex)


def slide_sample_patches(c: pdfcanvas.Canvas, patches: List[MathPatch]) -> None:
    draw_wrapped_text(
        c,
        MARGIN_X,
        content_top() - 0.05 * inch,
        PAGE_W - 2 * MARGIN_X,
        "Real conversions captured during the Khan Academy validation run "
        "(spoken -> LaTeX, with the rule that fired and its score).",
        font_name="Helvetica-Oblique",
        font_size=12.5,
        leading=17,
        color=COLOR_MUTED,
    )

    headers = ["Seg", "Time (s)", "Spoken", "LaTeX", "Source rule", "Score"]
    col_widths = [
        0.55 * inch,
        1.1 * inch,
        3.5 * inch,
        2.5 * inch,
        3.0 * inch,
        0.7 * inch,
    ]
    rows: List[List[str]] = []
    for p in patches:
        rows.append(
            [
                str(p.segment),
                f"{p.time_start:.1f}-{p.time_end:.1f}",
                p.spoken,
                p.latex,
                p.source,
                f"{p.score:.2f}",
            ]
        )

    if not rows:
        rows = [["--", "--", "(no sample patches found)", "--", "--", "--"]]

    table_top = content_top() - 0.55 * inch
    draw_table(
        c,
        MARGIN_X,
        table_top,
        col_widths,
        headers,
        rows,
        font_size=10.5,
        row_height=0.34 * inch,
    )

    # Source note.
    c.setFillColor(COLOR_MUTED)
    c.setFont("Helvetica-Oblique", 9.5)
    c.drawString(
        MARGIN_X,
        MARGIN_BOTTOM + 0.05 * inch,
        f"Sampled from {PATCHES_FILE.name}",
    )


def slide_roadmap_math_v2(c: pdfcanvas.Canvas) -> None:
    items = [
        "Function application -- f prime of x, g of x plus h",
        "Fractions -- 'a over b' -> \\frac{a}{b}; nested fractions",
        "Powers & subscripts beyond simple cases (x sub i squared)",
        "Vectors & matrices -- 'row vector x y z', 'matrix A B C D'",
        "Post-parse symbolic validator -- catch unbalanced delimiters & nonsense",
        "Confidence calibration from real classroom audio",
    ]
    y = content_top() - 0.2 * inch
    draw_wrapped_text(
        c,
        MARGIN_X,
        y,
        PAGE_W - 2 * MARGIN_X,
        "Math v2: expand the deterministic + hybrid coverage so the LLM is reached even less often.",
        font_name="Helvetica-Oblique",
        font_size=13,
        leading=18,
        color=COLOR_MUTED,
    )
    draw_bullets(
        c,
        MARGIN_X,
        content_top() - 0.7 * inch,
        PAGE_W - 2 * MARGIN_X,
        items,
        font_size=14,
        leading=24,
    )


def slide_roadmap_llm(c: pdfcanvas.Canvas) -> None:
    # Two-column comparison.
    col_w = (PAGE_W - 2 * MARGIN_X - 0.5 * inch) / 2
    col_h = 3.6 * inch
    col_y = content_top() - col_h - 0.3 * inch
    for i, (title, items, fill, stroke) in enumerate(
        [
            (
                "Primary: Local 7B/8B instruct",
                [
                    "Runs on department GPU; institution keeps full control of data.",
                    "Quantized weights; ~100-300ms per gated call.",
                    "Tuned on lecture-style prompts (single-utterance normalization).",
                    "Audit log of every prompt + response stays on-prem.",
                ],
                HexColor("#ECFDF5"),
                HexColor("#059669"),
            ),
            (
                "Fallback: Cloud reasoning model",
                [
                    "Only when local model also low-confidence AND institution policy allows.",
                    "Stricter rate limits and per-classroom token budgets.",
                    "Outbound payloads contain only the normalized spoken phrase -- never raw audio.",
                    "Defaults to OFF; opt-in per institution.",
                ],
                HexColor("#EFF6FF"),
                COLOR_ACCENT,
            ),
        ]
    ):
        x = MARGIN_X + i * (col_w + 0.5 * inch)
        c.setFillColor(fill)
        c.setStrokeColor(stroke)
        c.setLineWidth(1.6)
        c.roundRect(x, col_y, col_w, col_h, 14, stroke=1, fill=1)
        c.setFillColor(stroke)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(x + 18, col_y + col_h - 32, title)
        draw_bullets(
            c,
            x + 18,
            col_y + col_h - 60,
            col_w - 36,
            items,
            font_size=12,
            leading=18,
            color=COLOR_TEXT,
        )

    # Top tagline.
    draw_wrapped_text(
        c,
        MARGIN_X,
        content_top() - 0.05 * inch,
        PAGE_W - 2 * MARGIN_X,
        "Privacy-first LLM strategy: local model is the default; cloud is only an explicit opt-in.",
        font_name="Helvetica-Oblique",
        font_size=13,
        leading=18,
        color=COLOR_MUTED,
    )


def slide_roadmap_deployment(c: pdfcanvas.Canvas) -> None:
    phases = [
        ("Phase 1", "IIT pilot", "Single department\nClose monitoring, weekly calibration", HexColor("#DBEAFE"), COLOR_ACCENT),
        ("Phase 2", "Multi-department IIT", "Shared infra per institute\nPer-department math profile", HexColor("#FCE7F3"), HexColor("#BE185D")),
        ("Phase 3", "Other colleges", "Calculus / Linear Algebra /\nEE Signals / Mechanics profiles", HexColor("#DCFCE7"), COLOR_TIER_A_S),
    ]
    n = len(phases)
    total_w = PAGE_W - 2 * MARGIN_X
    gap = 0.4 * inch
    box_w = (total_w - gap * (n - 1)) / n
    box_h = 2.6 * inch
    box_y = content_top() - box_h - 0.6 * inch

    for i, (phase, name, body, fill, stroke) in enumerate(phases):
        x = MARGIN_X + i * (box_w + gap)
        c.setFillColor(fill)
        c.setStrokeColor(stroke)
        c.setLineWidth(1.8)
        c.roundRect(x, box_y, box_w, box_h, 14, stroke=1, fill=1)

        c.setFillColor(stroke)
        c.setFont("Helvetica-Bold", 13)
        c.drawString(x + 16, box_y + box_h - 28, phase.upper())
        c.setFillColor(COLOR_TITLE)
        c.setFont("Helvetica-Bold", 20)
        c.drawString(x + 16, box_y + box_h - 58, name)
        # Body, potentially multi-line by explicit \n.
        c.setFillColor(COLOR_TEXT)
        c.setFont("Helvetica", 12.5)
        body_y = box_y + box_h - 86
        for line in body.split("\n"):
            c.drawString(x + 16, body_y, line)
            body_y -= 18

        # Per-institution math profiles in the last card -- pills.
        if i == n - 1:
            profiles = ["Calculus", "Linear Algebra", "EE Signals", "Mechanics"]
            py = box_y + 24
            px = x + 16
            c.setFont("Helvetica-Bold", 9.5)
            for label in profiles:
                w = stringWidth(label, "Helvetica-Bold", 9.5) + 14
                if px + w > x + box_w - 16:
                    py -= 22
                    px = x + 16
                c.setFillColor(HexColor("#FFFFFF"))
                c.setStrokeColor(stroke)
                c.roundRect(px, py, w, 18, 9, stroke=1, fill=1)
                c.setFillColor(stroke)
                c.drawString(px + 7, py + 5, label)
                px += w + 6

    # Connecting arrows.
    arrow_y = box_y + box_h / 2
    for i in range(n - 1):
        x1 = MARGIN_X + (i + 1) * box_w + i * gap + 2
        x2 = x1 + gap - 4
        draw_arrow(c, x1, arrow_y, x2, arrow_y, color=COLOR_MUTED)


def slide_risks(c: pdfcanvas.Canvas) -> None:
    risks = [
        ("Accent / classroom noise", "Per-classroom calibration profile + noise-suppressed mic preset."),
        ("Correction flicker (text jumping)", "Cap patch frequency per second; require N consecutive supporting frames."),
        ("LLM cost runaway", "Hard gating (intent + confidence + token cap) and per-session caches."),
        ("Ambiguous parse", "Rollback patches via TranscriptCorrected; keep last good text."),
        ("Operator trust", "Audit log of every patch (rule id, score, before/after)."),
        ("Model drift across institutions", "Per-institution math profile + offline eval set."),
    ]
    headers = ["Risk", "Mitigation"]
    rows = [[r, m] for r, m in risks]
    col_widths = [4.0 * inch, PAGE_W - 2 * MARGIN_X - 4.0 * inch]
    draw_wrapped_text(
        c,
        MARGIN_X,
        content_top() - 0.05 * inch,
        PAGE_W - 2 * MARGIN_X,
        "Each risk has a concrete, already-designed mitigation.",
        font_name="Helvetica-Oblique",
        font_size=13,
        leading=18,
        color=COLOR_MUTED,
    )
    draw_table(
        c,
        MARGIN_X,
        content_top() - 0.6 * inch,
        col_widths,
        headers,
        rows,
        font_size=11.5,
        row_height=0.55 * inch,
        header_height=0.4 * inch,
    )


def slide_closing(c: pdfcanvas.Canvas) -> None:
    # Banner.
    c.setFillColor(COLOR_ACCENT)
    c.rect(0, PAGE_H - 1.8 * inch, PAGE_W, 1.8 * inch, stroke=0, fill=1)
    c.setFillColor(HexColor("#FFFFFF"))
    c.setFont("Helvetica-Bold", 30)
    c.drawString(MARGIN_X, PAGE_H - 1.05 * inch, "Tech stack & next step")
    c.setFont("Helvetica", 16)
    c.drawString(MARGIN_X, PAGE_H - 1.45 * inch, "Built from boring, dependable parts -- ready for an IIT pilot.")

    # Stack list.
    stack_items = [
        ("Runtime", "Python 3.12, asyncio, in-proc pub/sub (swappable for Redis/NATS)"),
        ("ASR", "faster-whisper (CTranslate2 backend) -- runs on CPU or GPU"),
        ("Math pipeline", "Deterministic parser + hybrid normalizer; optional local 7B/8B LLM"),
        ("Reporting / docs", "ReportLab-based PDF generator (this document)"),
        ("Contracts", "Typed pydantic events (TranscriptInterim/Final, MathPatch*, TranscriptCorrected)"),
        ("Deployment", "Single-host first, then per-department, then multi-institution profiles"),
    ]
    y = PAGE_H - 2.3 * inch
    for k, v in stack_items:
        c.setFillColor(COLOR_ACCENT)
        c.setFont("Helvetica-Bold", 13)
        c.drawString(MARGIN_X, y, k)
        c.setFillColor(COLOR_TEXT)
        c.setFont("Helvetica", 13)
        c.drawString(MARGIN_X + 1.6 * inch, y, v)
        y -= 24

    # Footer / next step callout.
    c.setFillColor(COLOR_ACCENT_SOFT)
    c.setStrokeColor(COLOR_ACCENT)
    c.setLineWidth(1.4)
    cy = MARGIN_BOTTOM + 0.1 * inch
    ch = 0.9 * inch
    c.roundRect(MARGIN_X, cy, PAGE_W - 2 * MARGIN_X, ch, 12, stroke=1, fill=1)
    c.setFillColor(COLOR_ACCENT)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(MARGIN_X + 16, cy + ch - 28, "Ask of the committee")
    c.setFillColor(COLOR_TITLE)
    c.setFont("Helvetica", 13)
    c.drawString(
        MARGIN_X + 16,
        cy + ch - 50,
        "Greenlight a 1-classroom IIT pilot for next semester; we ship hardware + on-prem stack and report weekly accuracy.",
    )


# ---------------------------------------------------------------------------
# Document assembly
# ---------------------------------------------------------------------------


def build_pdf(output_path: Path) -> None:
    patches = parse_math_patches(PATCHES_FILE)
    samples = pick_sample_patches(patches, limit=8)

    # Each slide gets a (title, render_fn) so the chrome is shared.
    slides: List[Tuple[str, Callable[[pdfcanvas.Canvas], None]]] = [
        ("",                                    slide_title),
        ("Problem & goal",                      slide_problem_goal),
        ("High-level architecture",             slide_high_level),
        ("Current build status",                slide_build_status),
        ("Event contracts",                     slide_event_contracts),
        ("Edge -> Orchestrator -> Math",        slide_edge_orchestrator),
        ("Math pipeline (hybrid, 3 tiers)",     slide_math_pipeline),
        ("Cost-control gating",                 slide_cost_gating),
        ("Validation -- Khan Academy run",      slide_validation),
        ("Sample patches (real conversions)",   lambda c: slide_sample_patches(c, samples)),
        ("Roadmap -- Math v2",                  slide_roadmap_math_v2),
        ("Roadmap -- LLM strategy",             slide_roadmap_llm),
        ("Roadmap -- Deployment",               slide_roadmap_deployment),
        ("Risks & mitigations",                 slide_risks),
        ("",                                    slide_closing),
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = pdfcanvas.Canvas(str(output_path), pagesize=PAGE_SIZE)
    c.setTitle("Voice Transcription -- Architecture Overview")
    c.setAuthor("Voice Transcription team")
    c.setSubject("Slide-style architecture overview for committee review")

    total = len(slides)
    for i, (title, render_fn) in enumerate(slides, start=1):
        if title:
            draw_slide_chrome(c, title, i, total)
        else:
            # Title and closing slides paint their own full backgrounds, but we
            # still want the slide-number footer.
            c.setFillColor(COLOR_MUTED)
            c.setFont("Helvetica", 8.5)
            c.drawRightString(PAGE_W - MARGIN_X, 0.3 * inch, f"Slide {i} / {total}")
        render_fn(c)
        c.showPage()
    c.save()


def main() -> None:
    build_pdf(OUTPUT_PDF)
    size = OUTPUT_PDF.stat().st_size if OUTPUT_PDF.exists() else 0
    print(f"Wrote {OUTPUT_PDF} ({size:,} bytes)")


if __name__ == "__main__":
    main()
