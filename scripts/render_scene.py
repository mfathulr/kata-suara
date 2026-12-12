"""Render a narrated scene audio file from a project's config.json and scene text file."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from generate_kokoro import DEFAULT_MODEL_PATH, DEFAULT_VOICES_PATH, blend_voices
from kokoro_dictionary import DEFAULT_DICTIONARY_PATH, to_original, to_phonetic_with_report
from tts_engine import postprocess_raka_wav


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


def render_scene(
    project_dir: Path,
    episode_dir: Path,
    scene_name: str = "scene1",
    dictionary_path: Path | None = DEFAULT_DICTIONARY_PATH,
) -> dict:
    cfg = json.loads((project_dir / "config.json").read_text(encoding="utf-8"))
    script_path = episode_dir / f"{scene_name}.txt"
    if not script_path.is_file():
        raise FileNotFoundError(f"Scene script not found: {script_path}")

    paragraphs = split_paragraphs(script_path.read_text(encoding="utf-8"))
    if not paragraphs:
        raise ValueError(f"No text paragraphs found in {script_path}")

    kokoro = Kokoro(str(DEFAULT_MODEL_PATH), str(DEFAULT_VOICES_PATH))
    voice = blend_voices(kokoro, cfg["blend"])
    speed = float(cfg.get("speed", 0.90))
    lang = str(cfg.get("lang", "en-gb"))
    pause_ms = int(cfg.get("paragraph_pause_ms", 650))
    pitch_st = round(float(cfg.get("pitch_ui", 0)) / 10.0, 2)
    formant = str(cfg.get("formant", "preserved"))
    emphasis = str(cfg.get("emphasis", "soft"))
    std = cfg.get("audio_standard", {})
    target_sr = int(std.get("sample_rate_hz", 48000))
    target_lufs = float(std.get("target_lufs", -16.0))
    true_peak = float(std.get("max_true_peak_dbtp", -1.0))

    beats_dir = episode_dir / f"{scene_name}_beats"
    beats_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    raw_chunks: list[np.ndarray] = []
    beat_reports: list[dict] = []
    native_sr = 24000

    for idx, para in enumerate(paragraphs, 1):
        t_beat = time.perf_counter()
        spoken_para, dict_changes = (
            to_phonetic_with_report(para, dictionary_path)
            if dictionary_path is not None
            else (para, [])
        )
        display_para = to_original(para, dictionary_path) if dictionary_path is not None else para
        samples, native_sr = kokoro.create(spoken_para, voice=voice, speed=speed, lang=lang)
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        beat_pause = pause_ms + (200 if idx in (3, 4) else 0)
        silence = np.zeros(round(native_sr * beat_pause / 1000.0), dtype=np.float32)
        chunk = np.concatenate([mono, silence])
        raw_chunks.append(chunk)

        beat_wav = beats_dir / f"{idx:02d}_beat.wav"
        with tempfile.TemporaryDirectory(dir=beats_dir) as tmp_dir:
            raw_tmp = Path(tmp_dir) / "raw.wav"
            sf.write(str(raw_tmp), chunk, native_sr, subtype="FLOAT")
            stats = postprocess_raka_wav(
                raw_tmp,
                beat_wav,
                target_lufs=target_lufs,
                true_peak_dbtp=true_peak,
                target_sr=target_sr,
                pitch_semitones=pitch_st,
                formant=formant,
                emphasis=emphasis,
                mood="normal",
            )
        dur = round(len(chunk) / native_sr, 3)
        report = {
            "index": idx,
            "text": display_para,
            "pause_ms": beat_pause,
            "duration_seconds": dur,
            "synth_seconds": round(time.perf_counter() - t_beat, 3),
            "output": str(beat_wav),
            **stats,
        }
        if dict_changes:
            report["spoken_text"] = spoken_para
            report["dictionary_changes"] = dict_changes
        beat_reports.append(report)
        print(f"[beat {idx:02d}] dur={dur}s | LUFS={stats.get('mastered_lufs')} -> {beat_wav.name}", flush=True)

    full_raw = np.concatenate(raw_chunks)
    full_wav = episode_dir / f"{scene_name}.wav"
    with tempfile.TemporaryDirectory(dir=episode_dir) as tmp_dir:
        raw_tmp = Path(tmp_dir) / "full_raw.wav"
        sf.write(str(raw_tmp), full_raw, native_sr, subtype="FLOAT")
        full_stats = postprocess_raka_wav(
            raw_tmp,
            full_wav,
            target_lufs=target_lufs,
            true_peak_dbtp=true_peak,
            target_sr=target_sr,
            pitch_semitones=pitch_st,
            formant=formant,
            emphasis=emphasis,
            mood="normal",
        )

    wall = round(time.perf_counter() - t0, 3)
    full_dur = round(len(full_raw) / native_sr, 3)
    manifest = {
        "project": cfg["project"],
        "episode": episode_dir.name,
        "scene": scene_name,
        "main_voice": cfg["main_voice"],
        "lang": lang,
        "speed": speed,
        "duration_seconds": full_dur,
        "wall_seconds": wall,
        "rtf": round(wall / max(full_dur, 1e-6), 3),
        "output": str(full_wav),
        **full_stats,
        "beats": beat_reports,
    }
    manifest_path = episode_dir / f"{scene_name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{scene_name}] FULL dur={full_dur}s | sr={full_stats['sample_rate_hz']}Hz {full_stats['bit_depth']}-bit | "
        f"LUFS={full_stats.get('mastered_lufs')} dBTP={full_stats.get('mastered_true_peak_dbtp')} -> {full_wav}",
        flush=True,
    )
    return manifest


def stitch_episode(
    project_dir: Path,
    episode_dir: Path,
    output_name: str = "full_episode",
    scene_pause_ms: int = 1200,
) -> dict:
    """Combine ordered scene*.wav files in episode_dir into one mastered full_episode.wav."""
    import re

    cfg = json.loads((project_dir / "config.json").read_text(encoding="utf-8"))
    std = cfg.get("audio_standard", {})
    target_sr = int(std.get("sample_rate_hz", 48000))
    target_lufs = float(std.get("target_lufs", -16.0))

    scene_files = sorted(
        (p for p in episode_dir.glob("scene*.wav") if re.match(r"^scene\d+\.wav$", p.name)),
        key=lambda p: int(re.search(r"\d+", p.stem).group()),
    )
    if not scene_files:
        raise FileNotFoundError(f"No scene*.wav files found under {episode_dir}")

    chunks: list[np.ndarray] = []
    scenes_meta: list[dict] = []
    silence = np.zeros(round(target_sr * scene_pause_ms / 1000.0), dtype=np.float32)

    cursor = 0.0
    for idx, sf_path in enumerate(scene_files):
        audio, sr = sf.read(str(sf_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != target_sr:
            raise ValueError(f"Sample rate mismatch in {sf_path.name}: {sr} != {target_sr}")
        dur = len(audio) / target_sr
        scenes_meta.append({
            "scene": sf_path.stem,
            "start_seconds": round(cursor, 3),
            "duration_seconds": round(dur, 3),
            "file": sf_path.name,
        })
        chunks.append(audio)
        cursor += dur
        if idx < len(scene_files) - 1 and scene_pause_ms > 0:
            chunks.append(silence)
            cursor += scene_pause_ms / 1000.0

    combined = np.concatenate(chunks)
    out_wav = episode_dir / f"{output_name}.wav"
    with tempfile.TemporaryDirectory(dir=episode_dir) as tmp_dir:
        raw_tmp = Path(tmp_dir) / "combined_raw.wav"
        sf.write(str(raw_tmp), combined, target_sr, subtype="FLOAT")
        stats = postprocess_raka_wav(
            raw_tmp,
            out_wav,
            target_lufs=target_lufs,
            true_peak_dbtp=-1.15,
            target_sr=target_sr,
        )

    total_dur = round(len(combined) / target_sr, 3)
    manifest = {
        "project": cfg["project"],
        "episode": episode_dir.name,
        "main_voice": cfg["main_voice"],
        "scene_pause_ms": scene_pause_ms,
        "duration_seconds": total_dur,
        "output": str(out_wav),
        **stats,
        "scenes": scenes_meta,
    }
    manifest_path = episode_dir / f"{output_name}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{output_name}] {len(scene_files)} scenes | dur={total_dur}s | "
        f"sr={stats['sample_rate_hz']}Hz {stats['bit_depth']}-bit | "
        f"LUFS={stats.get('mastered_lufs')} dBTP={stats.get('mastered_true_peak_dbtp')} -> {out_wav}",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, help="Project folder name under projects/")
    parser.add_argument("--episode", required=True, help="Episode folder name under project/")
    parser.add_argument("--scene", default="scene1", help="Scene script stem (without .txt)")
    parser.add_argument("--stitch", action="store_true", help="Combine scene*.wav into full_episode.wav")
    parser.add_argument("--scene-pause-ms", type=int, default=1200, help="Silence gap between scenes when stitching")
    parser.add_argument("--dict", type=Path, default=DEFAULT_DICTIONARY_PATH, help="Kokoro phonetic dictionary JSON")
    parser.add_argument("--no-dict", action="store_true", help="Disable Kokoro phonetic dictionary replacement")
    args = parser.parse_args()
    project_dir = ROOT / "projects" / args.project
    episode_dir = project_dir / args.episode
    if args.stitch:
        stitch_episode(project_dir, episode_dir, scene_pause_ms=args.scene_pause_ms)
    else:
        render_scene(
            project_dir,
            episode_dir,
            args.scene,
            dictionary_path=None if args.no_dict else args.dict,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
