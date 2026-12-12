"""Configurable per-scene quality gate, audio timing helpers, and explicit approval states."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import wave

import numpy as np
from scipy.signal import fftconvolve, welch

from eval_lexical import evaluate_item

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class QualityGateConfig:
    max_wer: float = 0.15
    max_deletions: int = 1
    require_end_complete: bool = True
    require_critical_terms: bool = True
    min_wpm: float = 95.0
    max_wpm: float = 240.0
    max_silence_fraction: float = 0.55
    max_internal_pause_s: float = 2.0
    max_clipped_samples: int = 0
    target_lufs: float = -16.0
    lufs_tolerance: float = 1.0
    true_peak_ceiling_dbtp: float = -1.0
    true_peak_tolerance: float = 0.2


RETRYABLE_FLAGS = {
    "invalid_audio",
    "clipping",
    "unexpected_silence",
    "extreme_speech_rate",
    "premature_termination",
    "suspected_missing_words",
}


def frame_db(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    frame = max(1, sample_rate // 50)
    padded = np.pad(audio, (0, (-len(audio)) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame).astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(np.maximum(rms, 1e-9))


def estimate_pitch(audio: np.ndarray, sample_rate: int, activity_db: float) -> dict:
    window = int(sample_rate * 0.05)
    stride = int(sample_rate * 0.1)
    lo, hi = int(sample_rate / 350), int(sample_rate / 70)
    values = []
    for start in range(0, len(audio) - window, stride):
        chunk = audio[start:start + window].astype(np.float64)
        if 20 * math.log10(max(float(np.sqrt(np.mean(chunk ** 2))), 1e-9)) < activity_db:
            continue
        chunk -= chunk.mean()
        chunk *= np.hanning(len(chunk))
        corr = fftconvolve(chunk, chunk[::-1], mode="full")[len(chunk) - 1:]
        if corr[0] <= 1e-8:
            continue
        lag = lo + int(np.argmax(corr[lo:hi]))
        if corr[lag] / corr[0] >= 0.45:
            values.append(sample_rate / lag)
    if not values:
        return {"median_hz": None, "p10_hz": None, "p90_hz": None, "voiced_frames": 0}
    return {
        "median_hz": round(float(np.median(values)), 1),
        "p10_hz": round(float(np.percentile(values, 10)), 1),
        "p90_hz": round(float(np.percentile(values, 90)), 1),
        "voiced_frames": len(values),
    }


def audio_quality(audio: np.ndarray, sample_rate: int) -> dict:
    levels = frame_db(audio, sample_rate)
    floor = float(np.percentile(levels, 10))
    active_db = max(-42.0, floor + 10)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    freqs, power = welch(audio, sample_rate, nperseg=min(4096, len(audio)))
    cumulative = np.cumsum(power)
    bandwidth = float(freqs[min(len(freqs) - 1, np.searchsorted(cumulative, cumulative[-1] * 0.99))])
    return {
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 2),
        "sample_peak_dbfs": round(20 * math.log10(max(float(np.max(np.abs(audio))), 1e-9)), 2),
        "clipped_samples": int(np.count_nonzero(np.abs(audio) >= 0.999)),
        "silence_fraction": round(float(np.mean(levels < active_db)), 3),
        "speech_activity_fraction": round(float(np.mean(levels >= active_db)), 3),
        "energy_99pct_hz": round(bandwidth),
    }


def audio_timing(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 WAV: {path}")
        rate = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    samples = pcm.astype(np.float32) / 32768.0
    levels = frame_db(samples, rate)
    active_db = max(-48.0, float(np.percentile(levels, 10)) + 10.0)
    active = levels >= active_db
    runs = []
    start = None
    for i, on in enumerate(active):
        if not on and start is None:
            start = i
        if on and start is not None:
            runs.append((i - start) * 0.02)
            start = None
    if start is not None:
        runs.append((len(active) - start) * 0.02)
    internal = [v for v in runs[1:-1] if v >= 0.12]
    return {
        "leading_silence_s": round(next((i for i, on in enumerate(active) if on), len(active)) * 0.02, 3),
        "trailing_silence_s": round(next((i for i, on in enumerate(active[::-1]) if on), len(active)) * 0.02, 3),
        "internal_pause_count": len(internal),
        "internal_pause_total_s": round(sum(internal), 3),
        "longest_internal_pause_s": round(max(internal, default=0.0), 3),
        "pitch_measurement": estimate_pitch(samples, rate, active_db),
    }


def evaluate_scene_audio(
    wav_path: Path,
    expected_text: str,
    recognized_text: str | None = None,
    config: QualityGateConfig | None = None,
    dictionary: dict[str, str] | None = None,
) -> dict:
    """Audit a single generated scene WAV against acoustic and optional ASR lexical checks."""
    cfg = config or QualityGateConfig()
    flags: list[str] = []

    if not wav_path.is_file():
        return {
            "passed": False,
            "review_required": True,
            "approval_state": "REJECTED",
            "flags": ["invalid_audio"],
            "retryable_flags": ["invalid_audio"],
            "metrics": {"error": f"Missing file: {wav_path}"},
        }

    try:
        with wave.open(str(wav_path), "rb") as w:
            rate = w.getframerate()
            channels = w.getnchannels()
            width = w.getsampwidth()
            frames = w.getnframes()
            raw_bytes = w.readframes(frames)
    except (wave.Error, OSError) as exc:
        return {
            "passed": False,
            "review_required": True,
            "approval_state": "REJECTED",
            "flags": ["invalid_audio"],
            "retryable_flags": ["invalid_audio"],
            "metrics": {"error": str(exc)},
        }

    if rate != 24000 or channels != 1 or width != 2 or frames == 0:
        return {
            "passed": False,
            "review_required": True,
            "approval_state": "REJECTED",
            "flags": ["invalid_audio"],
            "retryable_flags": ["invalid_audio"],
            "metrics": {"sample_rate_hz": rate, "channels": channels, "sample_width": width, "frames": frames},
        }

    pcm = np.frombuffer(raw_bytes, dtype=np.int16)
    if not np.any(pcm):
        return {
            "passed": False,
            "review_required": True,
            "approval_state": "REJECTED",
            "flags": ["invalid_audio"],
            "retryable_flags": ["invalid_audio"],
            "metrics": {"duration_seconds": 0.0},
        }

    duration_s = len(pcm) / rate
    samples_f = pcm.astype(np.float32) / 32768.0
    q = audio_quality(samples_f, rate)
    t = audio_timing(wav_path)

    if q["clipped_samples"] > cfg.max_clipped_samples:
        flags.append("clipping")
    if q["silence_fraction"] > cfg.max_silence_fraction or t["longest_internal_pause_s"] > cfg.max_internal_pause_s:
        flags.append("unexpected_silence")

    expected_words = len(expected_text.split())
    script_wpm = round(expected_words / duration_s * 60.0, 1) if duration_s > 0 else 0.0
    if expected_words >= 4 and (script_wpm < cfg.min_wpm or script_wpm > cfg.max_wpm):
        flags.append("extreme_speech_rate")

    lexical = None
    if recognized_text is not None:
        lexical = evaluate_item(expected_text, recognized_text, duration_s=duration_s, dictionary=dictionary)
        if lexical["normalized_deletions"] > cfg.max_deletions or (
            lexical["normalized_wer"] is not None and lexical["normalized_wer"] > cfg.max_wer
        ):
            flags.append("suspected_missing_words")
        if cfg.require_end_complete and not lexical["end_of_utterance_complete"]:
            flags.append("premature_termination")
        if cfg.require_critical_terms and lexical["critical_term_accuracy"] < 1.0:
            flags.append("critical_numeric_or_term_error")
        if lexical["recognized_wpm"] is not None and expected_words >= 4:
            if lexical["recognized_wpm"] < cfg.min_wpm or lexical["recognized_wpm"] > cfg.max_wpm:
                if "extreme_speech_rate" not in flags:
                    flags.append("extreme_speech_rate")

    dedup_flags = list(dict.fromkeys(flags))
    retryable = [f for f in dedup_flags if f in RETRYABLE_FLAGS]

    if "invalid_audio" in dedup_flags or "clipping" in dedup_flags:
        approval_state = "REJECTED"
    elif dedup_flags:
        approval_state = "HUMAN_REVIEW_REQUIRED"
    else:
        approval_state = "AUTOMATED_CHECKS_PASSED"

    return {
        "passed": len(dedup_flags) == 0,
        "review_required": len(dedup_flags) > 0,
        "approval_state": approval_state,
        "flags": dedup_flags,
        "retryable_flags": retryable,
        "config": asdict(cfg),
        "metrics": {
            "duration_seconds": round(duration_s, 3),
            "script_wpm": script_wpm,
            "clipped_samples": q["clipped_samples"],
            "silence_fraction": q["silence_fraction"],
            "longest_internal_pause_s": t["longest_internal_pause_s"],
            "internal_pause_count": t["internal_pause_count"],
            "lexical": lexical,
        },
    }


def evaluate_mastering(master_metrics: dict, config: QualityGateConfig | None = None) -> dict:
    """Check mastered LUFS and true peak against configured limits."""
    cfg = config or QualityGateConfig()
    flags: list[str] = []
    lufs = float(master_metrics["mastered_lufs"])
    tp = float(master_metrics["mastered_true_peak_dbtp"])
    if abs(lufs - cfg.target_lufs) > cfg.lufs_tolerance:
        flags.append("mastering_loudness_out_of_limits")
    if tp > cfg.true_peak_ceiling_dbtp + cfg.true_peak_tolerance:
        flags.append("mastering_true_peak_out_of_limits")
    return {
        "passed": len(flags) == 0,
        "flags": flags,
        "mastered_lufs": lufs,
        "mastered_true_peak_dbtp": tp,
    }
