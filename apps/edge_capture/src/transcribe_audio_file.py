from __future__ import annotations

import argparse
import os
import pathlib
import sys

from faster_whisper import WhisperModel

# Allow direct execution via `python3 apps/edge_capture/src/transcribe_audio_file.py`.
ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from apps.math_service.src.parser.hybrid_math_normalizer import normalize_spoken_math


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe an audio file and extract math candidates.")
    parser.add_argument("audio_path", type=pathlib.Path, help="Path to input audio file (mp3/wav/m4a).")
    parser.add_argument(
        "--model",
        default="small.en",
        help="Whisper model size/name (tiny.en/base.en/small.en/...).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=ROOT / "outputs",
        help="Directory for output files.",
    )
    parser.add_argument(
        "--enable-llm-fallback",
        action="store_true",
        help="Enable optional LLM fallback for unresolved math segments.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    audio_path = args.audio_path.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if not audio_path.exists():
        print(f"Audio file not found: {audio_path}")
        return 1

    if args.enable_llm_fallback:
        os.environ["MATH_LLM_FALLBACK_ENABLED"] = "true"

    transcript_file = out_dir / f"{audio_path.stem}_transcript.txt"
    math_file = out_dir / f"{audio_path.stem}_math_patches.txt"

    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        str(audio_path),
        language="en",
        vad_filter=True,
        beam_size=1,
        word_timestamps=False,
    )

    transcript_lines: list[str] = []
    math_lines: list[str] = []
    for idx, segment in enumerate(segments, start=1):
        text = segment.text.strip()
        if not text:
            continue
        transcript_lines.append(f"[{segment.start:8.2f}s -> {segment.end:8.2f}s] {text}")
        normalized = normalize_spoken_math(
            text,
            allow_llm_fallback=args.enable_llm_fallback,
        )
        if normalized:
            math_lines.append(
                f"segment={idx} time={segment.start:.2f}-{segment.end:.2f}s\n"
                f"spoken: {normalized.fallback_text}\n"
                f"latex : {normalized.latex}\n"
                f"source: {normalized.source}\n"
                f"score : {normalized.confidence:.2f}\n"
            )

    transcript_file.write_text("\n".join(transcript_lines), encoding="utf-8")
    math_file.write_text("\n".join(math_lines) if math_lines else "No parser matches found.", encoding="utf-8")

    print(f"Language: {info.language} (prob={info.language_probability:.3f})")
    print(f"Segments: {len(transcript_lines)}")
    print(f"Math matches: {len(math_lines)}")
    print(f"Transcript: {transcript_file}")
    print(f"Math patches: {math_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
