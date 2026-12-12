"""Convert an authorized MP3 or M4A reference recording to PCM WAV."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


def convert(source: Path, output: Path, ffmpeg: str, overwrite: bool) -> None:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()

    if source.suffix.lower() not in {".mp3", ".m4a"}:
        raise ValueError("Input must be an .mp3 or .m4a file")
    if output.suffix.lower() != ".wav":
        raise ValueError("Output must end in .wav")
    if not source.is_file():
        raise FileNotFoundError(f"Input not found: {source}")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {output} (use --overwrite)")

    executable = shutil.which(ffmpeg)
    if executable is None:
        raise FileNotFoundError(
            "FFmpeg was not found. Install FFmpeg or pass its executable with --ffmpeg."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        prefix=".voice-", suffix=".wav", dir=output.parent, delete=False
    )
    temporary_path = Path(temporary.name)
    temporary.close()
    try:
        result = subprocess.run(
            [
                executable,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                "-f",
                "wav",
                "-y",
                str(temporary_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "FFmpeg conversion failed")
        with wave.open(str(temporary_path), "rb") as audio:
            if (
                audio.getnchannels() != 1
                or audio.getsampwidth() != 2
                or audio.getframerate() != 48000
                or audio.getnframes() == 0
            ):
                raise RuntimeError("Converted WAV failed format validation")
            duration = audio.getnframes() / audio.getframerate()
        os.replace(temporary_path, output)
        print(f"Wrote {output} ({duration:.2f} s, mono PCM16, 48000 Hz)")
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Authorized local MP3 or M4A recording")
    parser.add_argument("output", type=Path, help="Destination WAV file")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable or path")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing WAV")
    args = parser.parse_args()
    try:
        convert(args.input, args.output, args.ffmpeg, args.overwrite)
    except (OSError, RuntimeError, ValueError, wave.Error) as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
