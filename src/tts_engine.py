"""CPU-only Supertonic 3 ONNX inference engine and Raka audio mastering."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from math import gcd
from pathlib import Path
from typing import Iterable

os.environ.setdefault("ONNX_PROVIDER", "CPUExecutionProvider")

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from supertonic import TTS
from supertonic.core import Style

from voice_blender import blend_all_profiles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = ROOT / "models"
_LOCAL_CONFIG_PATH = ROOT / "config" / "raka_voices.json"
DEFAULT_CONFIG_PATH = _LOCAL_CONFIG_PATH if _LOCAL_CONFIG_PATH.is_file() else ROOT / "config" / "raka_voices.example.json"


def _ffmpeg_cmd(command: list[str]) -> subprocess.CompletedProcess:
    res = subprocess.run(command, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or "FFmpeg command failed")
    return res


def analyze_loudness(path: Path, target_lufs: float = -16.0, true_peak_dbtp: float = -1.0) -> dict:
    """Measure integrated LUFS and true peak via FFmpeg loudnorm filter."""
    res = _ffmpeg_cmd([
        "ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0",
        "-af", f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA=11:print_format=json",
        "-f", "null", "NUL",
    ])
    match = re.search(r'\{\s*"input_i".*?\}', res.stderr, re.S)
    if not match:
        raise RuntimeError("FFmpeg did not return loudness measurements")
    return json.loads(match.group())


def build_dsp_filters(
    pitch_semitones: float = 0.0,
    formant: str = "preserved",
    emphasis: str = "natural",
    mood: str = "normal",
    vo: bool = False,
    reverb: bool = False,
) -> list[str]:
    """Build FFmpeg audio filter steps for pitch, emphasis, mood, VO, and reverb."""
    filters: list[str] = []
    if abs(pitch_semitones) > 1e-3:
        pitch_ratio = 2.0 ** (float(pitch_semitones) / 12.0)
        formant_mode = "shifted" if formant == "shifted" else "preserved"
        filters.append(
            f"rubberband=pitch={pitch_ratio:.6f}:formant={formant_mode}:pitchq=quality:smoothing=on"
        )

    emphasis_key = (emphasis or "natural").lower()
    if emphasis_key == "soft":
        filters.extend([
            "equalizer=f=220:t=q:w=1.2:g=1.5",
            "equalizer=f=3200:t=q:w=1.4:g=-2.5",
            "acompressor=threshold=-22dB:ratio=1.6:attack=15:release=140",
        ])
    elif emphasis_key == "medium":
        filters.extend([
            "equalizer=f=3000:t=q:w=1.4:g=1.2",
            "acompressor=threshold=-20dB:ratio=2.0:attack=10:release=100",
        ])
    elif emphasis_key == "strong":
        filters.extend([
            "equalizer=f=2800:t=q:w=1.3:g=2.5",
            "equalizer=f=5500:t=q:w=1.6:g=1.5",
            "acompressor=threshold=-20dB:ratio=3.0:attack=6:release=80",
        ])

    mood_key = (mood or "normal").lower()
    if mood_key == "calm":
        filters.append("lowpass=f=7500")
    elif mood_key in ("excited", "surprised"):
        filters.append("equalizer=f=4200:t=q:w=1.5:g=1.5")
    elif mood_key == "fear":
        filters.extend([
            "highpass=f=110",
            "equalizer=f=3600:t=q:w=1.2:g=2.2",
        ])
    elif mood_key in ("confident", "curious", "sassy"):
        filters.append("equalizer=f=250:t=q:w=1.2:g=0.8")
    elif mood_key in ("serious", "firm", "tense"):
        filters.extend([
            "equalizer=f=180:t=q:w=1.1:g=1.5",
            "equalizer=f=2500:t=q:w=1.4:g=1.0",
        ])
    elif mood_key in ("whisper", "somatic", "intense"):
        filters.extend([
            "highpass=f=85",
            "equalizer=f=150:t=q:w=1.0:g=2.8",
            "equalizer=f=2400:t=q:w=1.4:g=1.2",
            "lowpass=f=6200",
        ])
    elif mood_key == "tired":
        filters.extend([
            "highpass=f=75",
            "equalizer=f=140:t=q:w=1.0:g=3.0",
            "lowpass=f=5200",
        ])

    if vo:
        filters.extend([
            "equalizer=f=180:t=q:w=1.2:g=1.8",
            "acompressor=threshold=-21dB:ratio=2.4:attack=8:release=110",
        ])

    if reverb:
        filters.append("aecho=0.8:0.85:55|110:0.32|0.20")
    return filters


def postprocess_raka_wav(
    source_wav: Path,
    destination_wav: Path,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.0,
    target_sr: int = 48000,
    pitch_semitones: float = 0.0,
    formant: str = "preserved",
    emphasis: str = "natural",
    mood: str = "normal",
    vo: bool = False,
    reverb: bool = False,
) -> dict:
    """Apply optional pitch/emphasis/mood/VO/reverb DSP and master WAV to 48 kHz, Mono, 24-bit, -16 LUFS."""
    source_wav = source_wav.resolve()
    destination_wav = destination_wav.resolve()
    destination_wav.parent.mkdir(parents=True, exist_ok=True)

    if shutil.which("ffmpeg"):
        dsp_filters = build_dsp_filters(
            pitch_semitones=pitch_semitones,
            formant=formant,
            emphasis=emphasis,
            mood=mood,
            vo=vo,
            reverb=reverb,
        )
        tp_filter = min(true_peak_dbtp - 0.1, -1.1) if true_peak_dbtp <= -1.0 else true_peak_dbtp
        with tempfile.TemporaryDirectory(dir=destination_wav.parent) as tmp_dir:
            dsp_wav = source_wav
            if dsp_filters:
                dsp_wav = Path(tmp_dir) / "dsp.wav"
                _ffmpeg_cmd([
                    "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-i", str(source_wav), "-map", "0:a:0",
                    "-af", ",".join(dsp_filters),
                    "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_f32le",
                    "-y", str(dsp_wav),
                ])
            measured = analyze_loudness(dsp_wav, target_lufs, tp_filter)
            loudnorm_pass2 = (
                f"loudnorm=I={target_lufs}:TP={tp_filter}:LRA=11:"
                f"measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:"
                f"measured_LRA={measured['input_lra']}:measured_thresh={measured['input_thresh']}:"
                f"offset={measured['target_offset']}:linear=true"
            )
            tmp_out = Path(tmp_dir) / "master.wav"
            _ffmpeg_cmd([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", str(dsp_wav), "-map", "0:a:0",
                "-af", loudnorm_pass2,
                "-ar", str(target_sr), "-ac", "1", "-c:a", "pcm_s24le",
                "-y", str(tmp_out),
            ])
            after = analyze_loudness(tmp_out, target_lufs, true_peak_dbtp)
            tmp_out.replace(destination_wav)
        return {
            "method": "ffmpeg_loudnorm_2pass",
            "sample_rate_hz": target_sr,
            "channels": 1,
            "bit_depth": 24,
            "mastered_lufs": float(after["input_i"]),
            "mastered_true_peak_dbtp": float(after["input_tp"]),
            "dsp_filters": dsp_filters,
        }

    audio, sr = sf.read(str(source_wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != target_sr:
        factor = gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // factor, sr // factor).astype(np.float32)
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    target_rms = 10 ** (target_lufs / 20.0)
    gain = (target_rms / max(rms, 1e-9)) if rms > 0 else 1.0
    scaled = audio * gain
    peak_ceiling = 10 ** (true_peak_dbtp / 20.0)
    max_abs = float(np.max(np.abs(scaled)))
    if max_abs > peak_ceiling:
        scaled = scaled * (peak_ceiling / max_abs)
    sf.write(str(destination_wav), scaled, target_sr, subtype="PCM_24")
    return {
        "method": "scipy_fallback",
        "sample_rate_hz": target_sr,
        "channels": 1,
        "bit_depth": 24,
        "mastered_lufs": None,
        "mastered_true_peak_dbtp": round(20 * np.log10(max(float(np.max(np.abs(scaled))), 1e-9)), 2),
    }


class RakaSupertonicEngine:
    """CPU-only Supertonic 3 synthesis wrapper supporting Raka blended profiles."""

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        config_path: Path = DEFAULT_CONFIG_PATH,
        default_lang: str = "id",
        intra_op_num_threads: int = 4,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.config_path = Path(config_path)
        self.default_lang = default_lang

        if not (self.models_dir / "onnx" / "vocoder.onnx").is_file():
            raise FileNotFoundError(
                f"Supertonic 3 ONNX files not found under {self.models_dir}. "
                "Run `uv run --extra studio python scripts/setup_models.py` first."
            )

        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        blend_all_profiles(self.config_path, self.models_dir, force=False)

        self.tts = TTS(
            model="supertonic-3",
            model_dir=self.models_dir,
            auto_download=False,
            intra_op_num_threads=intra_op_num_threads,
        )
        self.sample_rate: int = int(self.tts.sample_rate)
        self._style_cache: dict[str, Style] = {}

    def get_profile_style(self, profile_id: str) -> Style:
        if profile_id not in self._style_cache:
            if profile_id in self.config["profiles"]:
                rel = Path(self.config["profiles"][profile_id]["style_file"])
                style_path = rel if rel.is_absolute() else ROOT / rel
                self._style_cache[profile_id] = self.tts.get_voice_style_from_path(style_path)
            else:
                self._style_cache[profile_id] = self.tts.get_voice_style(profile_id)
        return self._style_cache[profile_id]

    def synthesize_segment(
        self,
        text: str,
        profile_id: str = "NV-V01",
        lang: str | None = None,
        speed: float | None = None,
        pause_ms: int | None = None,
        total_steps: int | None = None,
        silence_duration: float | None = None,
        append_pause: bool = True,
    ) -> tuple[np.ndarray, dict]:
        profile = self.config["profiles"].get(profile_id, {})
        eff_lang = lang or self.config.get("default_lang", self.default_lang)
        eff_speed = float(speed if speed is not None else profile.get("speed", 1.0))
        eff_pause = int(pause_ms if pause_ms is not None else profile.get("pause_ms", 0))
        eff_steps = int(total_steps if total_steps is not None else profile.get("total_steps", 8))
        eff_silence = float(silence_duration if silence_duration is not None else profile.get("silence_duration", 0.3))

        style = self.get_profile_style(profile_id)
        wav, _dur = self.tts.synthesize(
            text=text,
            voice_style=style,
            total_steps=eff_steps,
            speed=eff_speed,
            silence_duration=eff_silence,
            lang=eff_lang,
        )
        mono = np.asarray(wav, dtype=np.float32).reshape(-1)
        speech_seconds = len(mono) / self.sample_rate

        if append_pause and eff_pause > 0:
            silence = np.zeros(round(self.sample_rate * eff_pause / 1000.0), dtype=np.float32)
            audio = np.concatenate([mono, silence])
        else:
            audio = mono

        meta = {
            "profile_id": profile_id,
            "profile_name": profile.get("name", profile_id),
            "lang": eff_lang,
            "speed": eff_speed,
            "total_steps": eff_steps,
            "silence_duration": eff_silence,
            "pause_ms": eff_pause if append_pause else 0,
            "speech_seconds": round(speech_seconds, 3),
            "total_seconds": round(len(audio) / self.sample_rate, 3),
        }
        return audio, meta

    def synthesize_segments(
        self,
        segments: Iterable[dict],
        lang: str | None = None,
    ) -> tuple[np.ndarray, list[dict]]:
        """Synthesize and concatenate multiple profile segments with trailing pauses."""
        chunks: list[np.ndarray] = []
        metadata: list[dict] = []
        for idx, seg in enumerate(segments, 1):
            audio, meta = self.synthesize_segment(
                text=seg["text"],
                profile_id=seg["profile"],
                lang=lang or seg.get("lang"),
                speed=seg.get("speed"),
                pause_ms=seg.get("pause_ms"),
                total_steps=seg.get("total_steps"),
                silence_duration=seg.get("silence_duration"),
                append_pause=True,
            )
            chunks.append(audio)
            metadata.append({"index": idx, **meta})
        combined = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        return combined, metadata

    def export_wav(
        self,
        audio: np.ndarray,
        output_path: Path,
        master_raka: bool = True,
        pitch_semitones: float = 0.0,
        formant: str = "preserved",
        emphasis: str = "natural",
        mood: str = "normal",
        vo: bool = False,
        reverb: bool = False,
    ) -> dict:
        """Write raw 44.1 kHz WAV or apply DSP & master to 48 kHz 24-bit -16 LUFS Mono WAV."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not master_raka:
            sf.write(str(output_path), audio, self.sample_rate, subtype="PCM_16")
            return {
                "output": str(output_path),
                "sample_rate_hz": self.sample_rate,
                "channels": 1,
                "bit_depth": 16,
                "duration_seconds": round(len(audio) / self.sample_rate, 3),
            }

        std = self.config.get("audio_standard", {})
        target_lufs = float(std.get("target_lufs", -16.0))
        true_peak = float(std.get("max_true_peak_dbtp", -1.0))
        target_sr = int(std.get("sample_rate_hz", 48000))

        with tempfile.TemporaryDirectory(dir=output_path.parent) as tmp_dir:
            raw_tmp = Path(tmp_dir) / "raw.wav"
            sf.write(str(raw_tmp), audio, self.sample_rate, subtype="FLOAT")
            stats = postprocess_raka_wav(
                raw_tmp,
                output_path,
                target_lufs=target_lufs,
                true_peak_dbtp=true_peak,
                target_sr=target_sr,
                pitch_semitones=pitch_semitones,
                formant=formant,
                emphasis=emphasis,
                mood=mood,
                vo=vo,
                reverb=reverb,
            )
        return {
            "output": str(output_path),
            "duration_seconds": round(len(audio) / self.sample_rate, 3),
            **stats,
        }
