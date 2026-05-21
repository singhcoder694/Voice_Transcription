from __future__ import annotations

import argparse
import pathlib
import re
import sys

from faster_whisper import WhisperModel

# Allow direct execution via:
#   python3 scripts/transcribe_final_symbols.py <audio-file>
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from apps.math_service.src.parser.hybrid_math_normalizer import normalize_spoken_math


SUBSCRIPT_MAP = {
    "0": "₀",
    "1": "₁",
    "2": "₂",
    "3": "₃",
    "4": "₄",
    "5": "₅",
    "6": "₆",
    "7": "₇",
    "8": "₈",
    "9": "₉",
    "+": "₊",
    "-": "₋",
    "=": "₌",
    "(": "₍",
    ")": "₎",
    "a": "ₐ",
    "e": "ₑ",
    "h": "ₕ",
    "i": "ᵢ",
    "j": "ⱼ",
    "k": "ₖ",
    "l": "ₗ",
    "m": "ₘ",
    "n": "ₙ",
    "o": "ₒ",
    "p": "ₚ",
    "r": "ᵣ",
    "s": "ₛ",
    "t": "ₜ",
    "u": "ᵤ",
    "v": "ᵥ",
    "x": "ₓ",
}

SUPERSCRIPT_MAP = {
    "0": "⁰",
    "1": "¹",
    "2": "²",
    "3": "³",
    "4": "⁴",
    "5": "⁵",
    "6": "⁶",
    "7": "⁷",
    "8": "⁸",
    "9": "⁹",
    "+": "⁺",
    "-": "⁻",
    "=": "⁼",
    "(": "⁽",
    ")": "⁾",
    "a": "ᵃ",
    "b": "ᵇ",
    "c": "ᶜ",
    "d": "ᵈ",
    "e": "ᵉ",
    "f": "ᶠ",
    "g": "ᵍ",
    "h": "ʰ",
    "i": "ⁱ",
    "j": "ʲ",
    "k": "ᵏ",
    "l": "ˡ",
    "m": "ᵐ",
    "n": "ⁿ",
    "o": "ᵒ",
    "p": "ᵖ",
    "r": "ʳ",
    "s": "ˢ",
    "t": "ᵗ",
    "u": "ᵘ",
    "v": "ᵛ",
    "w": "ʷ",
    "x": "ˣ",
    "y": "ʸ",
    "z": "ᶻ",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe an audio file and write final transcript with Unicode math symbols "
            "(not raw LaTeX syntax)."
        )
    )
    parser.add_argument("audio_path", type=pathlib.Path, help="Path to input audio file.")
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=None,
        help="Optional output text file path. Default: outputs/<audio_stem>_final_transcript_symbols.txt",
    )
    parser.add_argument(
        "--model",
        default="small.en",
        help="Whisper model name, e.g. tiny.en/base.en/small.en/medium.en.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda", "auto"],
        help="Inference device for faster-whisper.",
    )
    parser.add_argument(
        "--compute-type",
        default="int8",
        help="Compute type for faster-whisper, e.g. int8, float16, int8_float16.",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="Include segment timestamps in final output.",
    )
    parser.add_argument(
        "--enable-llm-fallback",
        action="store_true",
        help="Enable optional LLM fallback in math normalization if configured.",
    )
    return parser.parse_args()


def _unicode_script(text: str, mapping: dict[str, str]) -> str:
    result: list[str] = []
    for ch in text:
        lower = ch.lower()
        result.append(mapping.get(lower, ch))
    return "".join(result)


def latex_to_unicode_math(latex: str) -> str:
    """Best-effort conversion from project LaTeX snippets into readable Unicode math."""
    text = latex.strip()
    text = text.replace(r"\,", "")

    # Core symbols first.
    replacements = {
        r"\Delta": "Δ",
        r"\sum": "∑",
        r"\int": "∫",
        r"\lim": "lim",
        r"\to": "→",
        r"\infty": "∞",
        r"\theta": "θ",
        r"\pi": "π",
        r"\alpha": "α",
        r"\beta": "β",
        r"\gamma": "γ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    # \frac{a}{b} -> a⁄b (with slash that looks math-like)
    frac_pattern = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    while True:
        updated = frac_pattern.sub(lambda m: f"({m.group(1)})⁄({m.group(2)})", text)
        if updated == text:
            break
        text = updated

    # base_{sub}^{sup}
    both_pattern = re.compile(r"([A-Za-z0-9Δ∑∫πθ∞])_\{([^{}]+)\}\^\{([^{}]+)\}")
    while True:
        updated = both_pattern.sub(
            lambda m: f"{m.group(1)}{_unicode_script(m.group(2), SUBSCRIPT_MAP)}{_unicode_script(m.group(3), SUPERSCRIPT_MAP)}",
            text,
        )
        if updated == text:
            break
        text = updated

    # base_{sub}
    sub_braced = re.compile(r"([A-Za-z0-9Δ∑∫πθ∞])_\{([^{}]+)\}")
    text = sub_braced.sub(
        lambda m: f"{m.group(1)}{_unicode_script(m.group(2), SUBSCRIPT_MAP)}",
        text,
    )

    # base_sub
    sub_plain = re.compile(r"([A-Za-z0-9Δ∑∫πθ∞])_([A-Za-z0-9+\-=()]+)")
    text = sub_plain.sub(
        lambda m: f"{m.group(1)}{_unicode_script(m.group(2), SUBSCRIPT_MAP)}",
        text,
    )

    # base^{sup}
    sup_braced = re.compile(r"([A-Za-z0-9Δ∑∫πθ∞])\^\{([^{}]+)\}")
    text = sup_braced.sub(
        lambda m: f"{m.group(1)}{_unicode_script(m.group(2), SUPERSCRIPT_MAP)}",
        text,
    )

    # base^sup
    sup_plain = re.compile(r"([A-Za-z0-9Δ∑∫πθ∞])\^([A-Za-z0-9+\-=()]+)")
    text = sup_plain.sub(
        lambda m: f"{m.group(1)}{_unicode_script(m.group(2), SUPERSCRIPT_MAP)}",
        text,
    )

    # Remove leftover grouping braces if any.
    text = text.replace("{", "").replace("}", "")
    text = text.replace("\\ ", " ")
    text = text.replace("\\", "")

    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text).strip()
    return text


def apply_math_to_segment(text: str, fallback_text: str, latex_expr: str) -> str:
    unicode_expr = latex_to_unicode_math(latex_expr)
    pattern = re.compile(re.escape(fallback_text), re.IGNORECASE)
    if pattern.search(text):
        return pattern.sub(unicode_expr, text, count=1)
    # Fallback when phrase boundaries differ slightly.
    return f"{text} [{unicode_expr}]"


def normalize_plain_spoken_math(text: str) -> str:
    """Lightweight pass for common spoken forms not caught by parser rules."""
    # x sub i -> xᵢ
    text = re.sub(
        r"\b([A-Za-z])\s+sub\s+([A-Za-z0-9+\-=()]+)\b",
        lambda m: f"{m.group(1)}{_unicode_script(m.group(2), SUBSCRIPT_MAP)}",
        text,
        flags=re.IGNORECASE,
    )
    # delta x -> Δx
    text = re.sub(
        r"\bdelta\s+([xyztn])\b",
        lambda m: f"Δ{m.group(1)}",
        text,
        flags=re.IGNORECASE,
    )
    return text


def main() -> int:
    args = parse_args()
    audio_path = args.audio_path.expanduser().resolve()
    if not audio_path.exists():
        print(f"Audio file not found: {audio_path}")
        return 1

    outputs_dir = ROOT / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        args.output.expanduser().resolve()
        if args.output is not None
        else outputs_dir / f"{audio_path.stem}_final_transcript_symbols.txt"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        vad_filter=True,
        beam_size=1,
        word_timestamps=False,
    )

    lines: list[str] = []
    math_converted = 0
    for segment in segments:
        segment_text = segment.text.strip()
        if not segment_text:
            continue

        normalized = normalize_spoken_math(
            segment_text,
            allow_llm_fallback=args.enable_llm_fallback,
        )
        if normalized:
            segment_text = apply_math_to_segment(
                segment_text,
                normalized.fallback_text,
                normalized.latex,
            )
            math_converted += 1

        segment_text = normalize_plain_spoken_math(segment_text)

        if args.timestamps:
            lines.append(f"[{segment.start:8.2f}s -> {segment.end:8.2f}s] {segment_text}")
        else:
            lines.append(segment_text)

    output_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Language: {info.language} (prob={info.language_probability:.3f})")
    print(f"Segments written: {len(lines)}")
    print(f"Math segments converted: {math_converted}")
    print(f"Final transcript: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# python3 scripts/transcribe_final_symbols.py "Introduction to integral calculus  Accumulation and Riemann sums  AP Calculus AB  Khan Academy.mp3" -o outputs/presentation_final_transcript.txt
