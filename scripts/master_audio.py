"""Create a separate 48 kHz PCM24 mastered copy without changing raw TTS audio."""

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def ffmpeg(command: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "FFmpeg failed")
    return result


def analyze(path: Path, target_lufs: float, true_peak: float, prefilter: str = "") -> dict:
    result = ffmpeg(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0",
                     "-af", prefilter + f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11:print_format=json",
                     "-f", "null", "NUL"])
    match = re.search(r'\{\s*"input_i".*?\}', result.stderr, re.S)
    if not match:
        raise RuntimeError("FFmpeg did not return loudness measurements")
    return json.loads(match.group())


def master(source: Path, destination: Path, target_lufs: float = -16.0,
           true_peak: float = -1.0, mp3: Path | None = None, overwrite: bool = False,
           fade_ms: int = 10, highpass_hz: int = 0, compress: bool = False,
           trim_start_ms: int = 0, trim_end_ms: int = 0) -> dict:
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == destination:
        raise ValueError("Mastered output must differ from raw input")
    if destination.suffix.lower() != ".wav":
        raise ValueError("Mastered output must be a WAV file")
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    if not (-30 <= target_lufs <= -10 and -6 <= true_peak <= -0.1):
        raise ValueError("Loudness or true-peak target is outside the supported range")
    if not (0 <= fade_ms <= 100) or not (highpass_hz == 0 or 40 <= highpass_hz <= 200):
        raise ValueError("Invalid fade or highpass setting")
    if not (0 <= trim_start_ms <= 5000 and 0 <= trim_end_ms <= 5000):
        raise ValueError("Edge trim must be between 0 and 5000 ms")
    if mp3 is not None:
        mp3 = mp3.expanduser().resolve()
        if mp3.suffix.lower() != ".mp3" or mp3 == source:
            raise ValueError("MP3 destination must be a separate .mp3 file")
        if mp3.exists() and not overwrite:
            raise FileExistsError(mp3)

    duration = float(ffmpeg(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                             "-of", "default=noprint_wrappers=1:nokey=1", str(source)]).stdout.strip())
    kept_duration = duration - (trim_start_ms + trim_end_ms) / 1000
    if kept_duration <= 2 * fade_ms / 1000:
        raise ValueError("Audio is shorter than edge trims and fades")
    filters = []
    if trim_start_ms or trim_end_ms:
        filters.append(f"atrim=start={trim_start_ms/1000}:end={duration-trim_end_ms/1000:.6f}")
        filters.append("asetpts=PTS-STARTPTS")
    if highpass_hz:
        filters.append(f"highpass=f={highpass_hz}")
    if compress:
        filters.append("acompressor=threshold=0.06:ratio=1.5:attack=15:release=150:makeup=1")
    if fade_ms:
        seconds = fade_ms / 1000
        filters.extend([f"afade=t=in:d={seconds}",
                        f"afade=t=out:st={kept_duration-seconds:.6f}:d={seconds}"])
    prefilter = ",".join(filters) + ("," if filters else "")
    before = analyze(source, target_lufs, true_peak, prefilter)
    filter_spec = (
        f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11:"
        f"measured_I={before['input_i']}:measured_TP={before['input_tp']}:"
        f"measured_LRA={before['input_lra']}:measured_thresh={before['input_thresh']}:"
        f"offset={before['target_offset']}:linear=true:print_format=json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        temp_wav = Path(temporary) / "master.wav"
        ffmpeg(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(source),
                "-map", "0:a:0", "-af", prefilter + filter_spec, "-ar", "48000", "-ac", "1",
                "-c:a", "pcm_s24le", "-y", str(temp_wav)])
        after = analyze(temp_wav, target_lufs, true_peak)
        if float(after["input_tp"]) > true_peak + 0.2:
            raise RuntimeError(f"Master true peak exceeds ceiling: {after['input_tp']} dBTP")
        temp_wav.replace(destination)

    if mp3 is not None:
        mp3.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i",
                str(destination), "-map", "0:a:0", "-codec:a", "libmp3lame", "-b:a", "192k",
                "-y", str(mp3)])
    return {"raw": str(source), "mastered": str(destination), "mp3": str(mp3) if mp3 else None,
            "target_lufs": target_lufs, "target_true_peak_dbtp": true_peak,
            "fade_ms": fade_ms, "highpass_hz": highpass_hz, "compress": compress,
            "trim_start_ms": trim_start_ms, "trim_end_ms": trim_end_ms,
            "raw_lufs": float(before["input_i"]), "raw_true_peak_dbtp": float(before["input_tp"]),
            "mastered_lufs": float(after["input_i"]),
            "mastered_true_peak_dbtp": float(after["input_tp"])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-lufs", type=float, default=-16.0)
    parser.add_argument("--true-peak", type=float, default=-1.0)
    parser.add_argument("--fade-ms", type=int, default=10)
    parser.add_argument("--highpass-hz", type=int, default=0)
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--trim-start-ms", type=int, default=0)
    parser.add_argument("--trim-end-ms", type=int, default=0)
    parser.add_argument("--mp3", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(master(args.input, args.output, args.target_lufs,
                                args.true_peak, args.mp3, args.overwrite,
                                args.fade_ms, args.highpass_hz, args.compress,
                                args.trim_start_ms, args.trim_end_ms), indent=2))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Mastering failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
