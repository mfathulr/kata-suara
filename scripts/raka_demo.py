"""Demo and preset-audit runner for the Raka Supertonic 3 pipeline."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from tts_engine import RakaSupertonicEngine
from voice_blender import blend_all_profiles

AUDIT_SENTENCE = (
    "Tanpa kita sadari, setiap detik kita bergerak bersama Bumi dengan kecepatan "
    "lebih dari seribu enam ratus kilometer per jam."
)

DEMO_SEGMENTS = [
    {
        "id": "01_curiosity",
        "profile": "NV-V03",
        "pause_ms": 600,
        "text": "Bayangkan... jika tiba-tiba, Bumi berhenti berputar. Apa yang akan terjadi pada kita?",
    },
    {
        "id": "02_educator",
        "profile": "NV-V02",
        "pause_ms": 500,
        "text": "Tanpa kita sadari, setiap detik kita bergerak bersama Bumi. Di sekitar garis khatulistiwa, kecepatannya mencapai lebih dari seribu enam ratus kilometer per jam.",
    },
    {
        "id": "03_documentary",
        "profile": "NV-V04",
        "pause_ms": 800,
        "text": "Namun, jika rotasi itu berhenti secara mendadak... benda-benda di permukaan Bumi masih memiliki momentum untuk terus bergerak.",
    },
    {
        "id": "04_neutral",
        "profile": "NV-V01",
        "pause_ms": 400,
        "text": "Ternyata, sesuatu yang bahkan tidak bisa kita rasakan setiap hari, memiliki peran yang sangat besar dalam kehidupan kita.",
    },
]


def run_raw_audit(engine: RakaSupertonicEngine, master_output: bool = False) -> list[dict]:
    """Render identical sentence with all raw Supertonic presets into preset_samples/supertonic/{male,female}/."""
    styles_dir = engine.models_dir / "voice_styles"
    preset_files = sorted(styles_dir.glob("*.json"))
    results = []
    for style_file in preset_files:
        preset = style_file.stem
        if preset.upper().startswith("M"):
            gender = "male"
        elif preset.upper().startswith("F"):
            gender = "female"
        else:
            continue

        t0 = time.perf_counter()
        audio, meta = engine.synthesize_segment(
            text=AUDIT_SENTENCE,
            profile_id=preset,
            lang="id",
            speed=1.0,
            pause_ms=0,
            total_steps=8,
            append_pause=False,
        )
        synth_s = time.perf_counter() - t0
        out_path = ROOT / "preset_samples" / "supertonic" / gender / f"{preset}.wav"
        export_info = engine.export_wav(audio, out_path, master_raka=master_output)
        row = {
            "preset": preset,
            "gender": gender,
            "synth_seconds": round(synth_s, 3),
            "rtf": round(synth_s / max(meta["speech_seconds"], 1e-6), 3),
            **meta,
            **export_info,
        }
        results.append(row)
        print(
            f"[raw_supertonic:{gender}] {preset}: dur={meta['speech_seconds']}s, synth={synth_s:.2f}s "
            f"(RTF={row['rtf']:.3f}) -> {out_path}",
            flush=True,
        )
    return results


def run_demo(engine: RakaSupertonicEngine, master_output: bool = True) -> dict:
    """Render each Raka segment separately and combine into voices/raka/raka_demo_full.wav."""
    persona_dir = ROOT / "voices" / "raka"
    seg_dir = persona_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    combined_chunks = []
    segment_reports = []
    for seg in DEMO_SEGMENTS:
        t0 = time.perf_counter()
        audio, meta = engine.synthesize_segment(
            text=seg["text"],
            profile_id=seg["profile"],
            lang="id",
            pause_ms=seg["pause_ms"],
            append_pause=True,
        )
        synth_s = time.perf_counter() - t0
        seg_path = seg_dir / f"{seg['id']}_{seg['profile']}.wav"
        seg_export = engine.export_wav(audio, seg_path, master_raka=master_output)
        combined_chunks.append(audio)
        segment_reports.append({
            "id": seg["id"],
            "synth_seconds": round(synth_s, 3),
            "rtf": round(synth_s / max(meta["total_seconds"], 1e-6), 3),
            **meta,
            **seg_export,
        })
        print(
            f"[demo] {seg['id']} ({seg['profile']}): speech={meta['speech_seconds']}s + "
            f"pause={seg['pause_ms']}ms, synth={synth_s:.2f}s -> {seg_path.name}",
            flush=True,
        )

    import numpy as np

    full_audio = np.concatenate(combined_chunks)
    full_path = persona_dir / "raka_demo_full.wav"
    full_export = engine.export_wav(full_audio, full_path, master_raka=master_output)
    total_wall = time.perf_counter() - t_all
    report = {
        "persona": "Raka (NV-Raka-v1)",
        "full_output": str(full_path),
        "total_wall_seconds": round(total_wall, 3),
        **full_export,
        "segments": segment_reports,
    }
    manifest_path = persona_dir / "raka_demo_manifest.json"
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[demo] FULL: dur={full_export['duration_seconds']}s | "
        f"sr={full_export['sample_rate_hz']}Hz {full_export['bit_depth']}-bit | "
        f"LUFS={full_export.get('mastered_lufs')} dBTP={full_export.get('mastered_true_peak_dbtp')} | "
        f"wall={total_wall:.2f}s -> {full_path}",
        flush=True,
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("demo", "raw_audit", "all"),
        default="demo",
        help="Run multi-profile Raka demo (voices/raka/), all raw preset audit (preset_samples/supertonic/), or both",
    )
    parser.add_argument("--no-master", action="store_true", help="Skip 48 kHz 24-bit -16 LUFS mastering for demo")
    parser.add_argument("--threads", type=int, default=4, help="ONNX Runtime intra-op CPU threads")
    parser.add_argument("--reblend", action="store_true", help="Force regenerate blended voice JSONs")
    args = parser.parse_args()

    if args.reblend:
        blend_all_profiles(force=True)

    engine = RakaSupertonicEngine(intra_op_num_threads=args.threads)
    master_output = not args.no_master

    if args.mode in ("raw_audit", "all"):
        run_raw_audit(engine, master_output=False)
    if args.mode in ("demo", "all"):
        run_demo(engine, master_output=master_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
