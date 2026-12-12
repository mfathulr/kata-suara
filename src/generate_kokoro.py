import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("ONNX_PROVIDER", "CPUExecutionProvider")

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

try:
    from kokoro_dictionary import DEFAULT_DICTIONARY_PATH, to_phonetic_with_report
except ImportError:
    from src.kokoro_dictionary import DEFAULT_DICTIONARY_PATH, to_phonetic_with_report

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "kokoro" / "kokoro-v1.0.onnx"
DEFAULT_VOICES_PATH = ROOT / "models" / "kokoro" / "voices-v1.0.bin"

RAW_AUDIT_TEXT = (
    "In eighteen sixteen, snow fell in parts of North America in June. "
    "Thousands of miles away, a volcano in what is now Indonesia had helped change the world's climate."
)

DEFAULT_TEXT = (
    "In eighteen sixteen, snow fell in parts of North America in June. "
    "Thousands of miles away, a volcano in what is now Indonesia had helped change the world's climate. "
    "But that is only one chapter in the extraordinary story of this archipelago. "
    "From the maritime kingdoms of Srivijaya and Majapahit to the remarkable coral reefs of Raja Ampat, "
    "Indonesia is a nation shaped by history, nature, and diversity. "
    "Its spices once attracted merchants from across the world, bringing prosperity, "
    "but also generations of colonial exploitation and suffering. "
    "Today, more than seventeen thousand islands are connected by a shared national identity. "
    "Bhinneka Tunggal Ika. Unity in Diversity. And there is still so much more to discover. "
    "Indoniverse. One nation. Endless stories."
)

PERSONAS: dict[str, dict] = {
    "julian_mercer": {
        "id": "IND-VOICE-01",
        "name": "Julian Mercer",
        "role": "Documentary Narrator",
        "description": "Balanced US documentary narrator (0.65 am_michael + 0.35 am_fenrir)",
        "blend": {"am_michael": 0.65, "am_fenrir": 0.35},
        "speed": 0.92,
        "lang": "en-us",
    },
    "alistair_vance": {
        "id": "EN-VOICE-02",
        "name": "Alistair Vance",
        "role": "The Dark Archivist",
        "description": "Authoritative British calm + deep US bass (0.60 bm_george + 0.40 am_onyx)",
        "blend": {"bm_george": 0.60, "am_onyx": 0.40},
        "speed": 0.90,
        "lang": "en-gb",
    },
    "nathaniel_brooks": {
        "id": "EN-VOICE-03",
        "name": "Nathaniel Brooks",
        "role": "The Cinematic Storyteller",
        "description": "Warm, smooth late-night storyteller (0.70 am_michael + 0.30 bm_lewis)",
        "blend": {"am_michael": 0.70, "bm_lewis": 0.30},
        "speed": 0.92,
        "lang": "en-us",
    },
    "selena_blackwood": {
        "id": "EN-VOICE-04",
        "name": "Selena Blackwood",
        "role": "The Eerie Mystic",
        "description": "Elegant, cold breathy mystery narrator (0.60 bf_isabella + 0.40 af_nicole)",
        "blend": {"bf_isabella": 0.60, "af_nicole": 0.40},
        "speed": 0.88,
        "lang": "en-gb",
    },
}


def blend_voices(kokoro: Kokoro, weights: dict[str, float]) -> np.ndarray:
    if not weights:
        raise ValueError("Voice blend weights cannot be empty")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Sum of voice blend weights must be positive")
    blended = None
    for name, weight in weights.items():
        style = np.asarray(kokoro.get_voice_style(name), dtype=np.float32)
        scaled = style * (float(weight) / float(total))
        blended = scaled if blended is None else blended + scaled
    return blended.astype(np.float32)


def synthesize(
    persona_name: str,
    text: str,
    file_name: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    voices_path: Path = DEFAULT_VOICES_PATH,
    speed: float | None = None,
    lang: str | None = None,
    dictionary_path: Path | None = DEFAULT_DICTIONARY_PATH,
) -> Path:
    if persona_name not in PERSONAS:
        raise ValueError(f"Unknown persona: {persona_name}. Available: {', '.join(PERSONAS)}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not voices_path.is_file():
        raise FileNotFoundError(f"Voices file not found: {voices_path}")
    if not text.strip():
        raise ValueError("Input text cannot be empty")

    cfg = PERSONAS[persona_name]
    eff_speed = cfg["speed"] if speed is None else speed
    eff_lang = cfg["lang"] if lang is None else lang
    spoken_text, dict_changes = (
        to_phonetic_with_report(text, dictionary_path)
        if dictionary_path is not None
        else (text, [])
    )

    t0 = time.perf_counter()
    kokoro = Kokoro(str(model_path), str(voices_path))
    voice = blend_voices(kokoro, cfg["blend"])
    samples, sample_rate = kokoro.create(spoken_text, voice=voice, speed=eff_speed, lang=eff_lang)
    elapsed = time.perf_counter() - t0

    stem = Path(file_name).stem
    out_path = ROOT / "voices" / persona_name / f"{stem}.wav"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), samples, sample_rate, subtype="PCM_16")

    duration = len(samples) / sample_rate
    dict_note = f" | dict={len(dict_changes)}" if dict_changes else ""
    print(
        f"persona={persona_name} ({cfg['id']}) | duration={duration:.2f}s | "
        f"wall={elapsed:.2f}s | rtf={elapsed / duration:.3f} | sr={sample_rate}Hz{dict_note} | "
        f"output={out_path}"
    )
    return out_path


def audit_raw_presets(
    text: str = RAW_AUDIT_TEXT,
    model_path: Path = DEFAULT_MODEL_PATH,
    voices_path: Path = DEFAULT_VOICES_PATH,
) -> dict[str, list[Path]]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not voices_path.is_file():
        raise FileNotFoundError(f"Voices file not found: {voices_path}")

    kokoro = Kokoro(str(model_path), str(voices_path))
    voices = sorted(kokoro.get_voices())
    created: dict[str, list[Path]] = {"male": [], "female": []}

    for preset in voices:
        gender_tag = preset[1] if len(preset) > 1 else ""
        if gender_tag == "m":
            gender = "male"
        elif gender_tag == "f":
            gender = "female"
        else:
            continue

        lang = "en-gb" if preset.startswith("b") else "en-us"
        t0 = time.perf_counter()
        samples, sample_rate = kokoro.create(text, voice=preset, speed=1.0, lang=lang)
        elapsed = time.perf_counter() - t0

        out_path = ROOT / "preset_samples" / "kokoro" / gender / f"{preset}.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), samples, sample_rate, subtype="PCM_16")
        created[gender].append(out_path)
        duration = len(samples) / sample_rate
        print(
            f"[raw_kokoro:{gender}] {preset} ({lang}): dur={duration:.2f}s | "
            f"synth={elapsed:.2f}s | output={out_path}",
            flush=True,
        )
    return created


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local CPU Kokoro ONNX TTS with voice blending")
    parser.add_argument("--persona", default="julian_mercer", choices=sorted(PERSONAS.keys()))
    parser.add_argument("--audit-raw", action="store_true", help="Render all raw Kokoro presets to preset_samples/kokoro/{male,female}/")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--text", help="Text to synthesize")
    source.add_argument("--text-file", type=Path, help="UTF-8 text file to synthesize")
    parser.add_argument("--name", default="benchmark_v1", help="Output filename stem (without .wav)")
    parser.add_argument("--speed", type=float, default=None, help="Override persona speed")
    parser.add_argument("--lang", default=None, help="Override persona language")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--voices", type=Path, default=DEFAULT_VOICES_PATH)
    parser.add_argument("--dict", type=Path, default=DEFAULT_DICTIONARY_PATH, help="Kokoro phonetic dictionary JSON")
    parser.add_argument("--no-dict", action="store_true", help="Disable Kokoro phonetic dictionary replacement")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.audit_raw:
        text = (
            args.text_file.read_text(encoding="utf-8")
            if args.text_file is not None
            else (args.text if args.text is not None else RAW_AUDIT_TEXT)
        )
        audit_raw_presets(text=text, model_path=args.model, voices_path=args.voices)
        return 0

    text = (
        args.text_file.read_text(encoding="utf-8")
        if args.text_file is not None
        else (args.text if args.text is not None else DEFAULT_TEXT)
    )
    synthesize(
        persona_name=args.persona,
        text=text,
        file_name=args.name,
        model_path=args.model,
        voices_path=args.voices,
        speed=args.speed,
        lang=args.lang,
        dictionary_path=None if args.no_dict else args.dict,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
