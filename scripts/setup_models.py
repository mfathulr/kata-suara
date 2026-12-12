"""Download Supertonic 3 ONNX models and preset voice styles into local models/ directory."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "models"
REPO_ID = "Supertone/supertonic-3"
REVISION = "724fb5abbf5502583fb520898d45929e62f02c0b"

REQUIRED_FILES: tuple[str, ...] = (
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    "onnx/vector_estimator.onnx",
    "onnx/vocoder.onnx",
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    "voice_styles/M1.json",
    "voice_styles/M2.json",
    "voice_styles/M3.json",
    "voice_styles/M4.json",
    "voice_styles/M5.json",
    "voice_styles/F1.json",
    "voice_styles/F2.json",
    "voice_styles/F3.json",
    "voice_styles/F4.json",
    "voice_styles/F5.json",
)


def setup_supertonic3(
    models_dir: Path = DEFAULT_MODELS_DIR,
    files: Iterable[str] = REQUIRED_FILES,
    force: bool = False,
) -> dict[str, int]:
    """Download Supertonic 3 ONNX assets and preset styles to models_dir, skipping existing files."""
    models_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0

    for rel_path in files:
        target = models_dir / rel_path
        if target.is_file() and target.stat().st_size > 0 and not force:
            skipped += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {rel_path} ...", flush=True)
        hf_hub_download(
            repo_id=REPO_ID,
            filename=rel_path,
            revision=REVISION,
            local_dir=str(models_dir),
            force_download=force,
        )
        downloaded += 1

    print(
        f"Supertonic 3 ready in {models_dir} "
        f"(downloaded={downloaded}, skipped={skipped}, total={downloaded + skipped})"
    )
    return {"downloaded": downloaded, "skipped": skipped}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()
    setup_supertonic3(models_dir=args.models_dir, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
