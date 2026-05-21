"""Pre-download faster-whisper models into the repo-local ``models/`` folder.

The live caption app prefers this local copy over hitting HuggingFace Hub
at first transcription, so running this once after install (or in a
Docker build step) gives you a deterministic startup with no surprise
network wait. The location can be overridden with the
``LIVE_CAPTION_MODELS_DIR`` env var; see :mod:`live_caption.src.config`.

Examples
--------
    # Single model (default destination = ``<repo>/models/``)
    python scripts/download_whisper_models.py medium.en

    # Multiple models at once
    python scripts/download_whisper_models.py tiny.en base.en small.en

    # Custom destination (e.g. baking into a Docker image layer)
    LIVE_CAPTION_MODELS_DIR=/opt/whisper-models \
        python scripts/download_whisper_models.py medium.en

    # Or pass --target explicitly
    python scripts/download_whisper_models.py --target /opt/whisper-models medium.en
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from live_caption.src.config import LOCAL_MODELS_DIR  # noqa: E402


# Canonical HuggingFace repo IDs for faster-whisper builds. These are
# the same repos faster-whisper picks up by default when you pass a
# size string like ``"medium.en"``; we just call them out explicitly so
# we can pre-fetch into our own directory.
HF_REPO_BY_MODEL: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
}


def _human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} PB"


def _directory_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pre-download faster-whisper models so the live caption app "
            "doesn't have to fetch them on first transcription."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Known models:\n  " + "\n  ".join(sorted(HF_REPO_BY_MODEL))
        ),
    )
    parser.add_argument(
        "models",
        nargs="+",
        help="One or more model names (e.g. tiny.en, base.en, small.en, medium.en).",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=LOCAL_MODELS_DIR,
        help=(
            "Directory to download into. Default: %(default)s "
            "(override via LIVE_CAPTION_MODELS_DIR)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the model directory already has model.bin.",
    )
    return parser.parse_args()


def download_model(
    model_name: str,
    target_root: Path,
    *,
    force: bool,
) -> Path:
    if model_name not in HF_REPO_BY_MODEL:
        known = ", ".join(sorted(HF_REPO_BY_MODEL))
        raise SystemExit(f"Unknown model '{model_name}'. Known: {known}")

    dest = (target_root / model_name).resolve()
    weights = dest / "model.bin"
    if weights.is_file() and not force:
        size = _directory_size(dest)
        print(
            f"[skip] {model_name} already present at {dest} "
            f"({_human_size(size)}). Use --force to redownload."
        )
        return dest

    dest.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # pragma: no cover - env dependent
        raise SystemExit(
            "huggingface_hub is required to download models. "
            f"Install with `pip install huggingface_hub`. Details: {exc}"
        )

    repo_id = HF_REPO_BY_MODEL[model_name]
    print(f"[download] {repo_id} -> {dest}")
    snapshot_download(repo_id=repo_id, local_dir=str(dest))

    if not weights.is_file():
        raise SystemExit(
            f"Download finished but model.bin is missing in {dest}. "
            "The model directory may be corrupted; delete it and re-run."
        )
    return dest


def main() -> int:
    args = parse_args()
    target_root: Path = args.target.expanduser().resolve()
    target_root.mkdir(parents=True, exist_ok=True)

    print(f"Target directory: {target_root}")
    print(f"Models requested:  {', '.join(args.models)}")
    print()

    for model_name in args.models:
        try:
            dest = download_model(model_name, target_root, force=args.force)
        except SystemExit:
            raise
        except Exception as exc:
            print(f"[fail] {model_name}: {exc}", file=sys.stderr)
            return 1
        size = _directory_size(dest)
        print(f"[ready] {model_name}  {_human_size(size)}  ({dest})")

    print()
    print(
        "Done. The live caption app will now load these from disk on "
        "startup with no network access."
    )
    print(
        f"If you move the project, set LIVE_CAPTION_MODELS_DIR to the "
        f"new location of {target_root.name}/."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
