"""Generate local Indonesian speech with the pinned Pocket TTS model."""

import argparse
import ctypes
import json
import re
import sys
import time
from pathlib import Path


DEFAULT_CONFIG = (
    "hf://anak10thn/pocket-tts-indonesian/indonesian_6l.yaml"
    "@17257664e384561c957b02ac92edd1a24807f0e5"
)
DEFAULT_VOICE = "hf://kyutai/tts-voices/alba-mackenna/casual.wav"


def peak_working_set_bytes():
    """Return Windows process peak working set, or None when unavailable."""
    if sys.platform != "win32":
        return None

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    get_memory_info.restype = ctypes.c_int
    ok = get_memory_info(handle, ctypes.byref(counters), counters.cb)
    return int(counters.PeakWorkingSetSize) if ok else None


def generate(text: str, output: Path, voice: str, config: str, paragraph_pause_ms: int = 0,
             temperature: float = 0.3, eos_threshold: float = -6.0) -> dict:
    if not text.strip():
        raise ValueError("--text must contain non-whitespace characters")
    if not config.strip():
        raise ValueError("--config must not be empty")
    if paragraph_pause_ms < 0:
        raise ValueError("--paragraph-pause-ms must be nonnegative")
    if voice != DEFAULT_VOICE:
        reference = Path(voice).expanduser()
        if not reference.is_file():
            raise FileNotFoundError(f"Reference voice not found: {reference}")
        voice = str(reference.resolve())

    from pocket_tts import TTSModel
    from scipy.io import wavfile
    import torch

    started = time.perf_counter()
    model = TTSModel.load_model(config=config, temp=temperature, eos_threshold=eos_threshold)
    loaded = time.perf_counter()
    if str(model.device) != "cpu":
        raise RuntimeError(f"Expected CPU inference, got {model.device}")

    voice_state = model.get_state_for_audio_prompt(voice)
    conditioned = time.perf_counter()
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    parts = []
    paragraph_durations = []
    for index, paragraph in enumerate(paragraphs):
        part = model.generate_audio(voice_state, paragraph)
        if part.numel() == 0:
            raise RuntimeError(f"Model returned empty audio for paragraph {index + 1}")
        paragraph_durations.append(round(part.numel() / model.sample_rate, 3))
        parts.append(part)
        if paragraph_pause_ms and index + 1 < len(paragraphs):
            parts.append(torch.zeros(round(model.sample_rate * paragraph_pause_ms / 1000)))
    audio = torch.cat(parts)
    generated = time.perf_counter()

    output.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = audio.detach().cpu().clamp(-1.0, 1.0).mul(32767).short().numpy()
    wavfile.write(str(output), model.sample_rate, pcm16)
    sample_rate, saved_audio = wavfile.read(str(output))
    duration = saved_audio.shape[0] / sample_rate
    if saved_audio.ndim != 1 or duration <= 0:
        raise RuntimeError("Generated WAV failed validity checks")

    generation_seconds = generated - conditioned
    return {
        "output": str(output.resolve()),
        "config": config,
        "temperature": temperature,
        "eos_threshold": eos_threshold,
        "voice": voice,
        "device": str(model.device),
        "model_load_seconds": round(loaded - started, 3),
        "voice_prepare_seconds": round(conditioned - loaded, 3),
        "generation_seconds": round(generation_seconds, 3),
        "audio_duration_seconds": round(duration, 3),
        "paragraph_durations_seconds": paragraph_durations,
        "real_time_factor": round(generation_seconds / duration, 3),
        "sample_rate_hz": sample_rate,
        "sample_format": "PCM16",
        "output_bytes": output.stat().st_size,
        "peak_process_working_set_bytes": peak_working_set_bytes(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Indonesian text; write numbers as words")
    source.add_argument("--text-file", type=Path, help="UTF-8 text with blank lines between paragraphs")
    parser.add_argument("--output", type=Path, default=Path("renders/test.wav"))
    parser.add_argument("--output-dir", type=Path, help="Directory for the WAV file")
    parser.add_argument("--voice", help="Published Kyutai preset or authorized local WAV/state")
    parser.add_argument("--config", help="Pocket TTS model config path or hf:// URL")
    parser.add_argument("--profile", help="Registered voice profile ID from config/voice_profiles.json")
    parser.add_argument("--paragraph-pause-ms", type=int, default=0, help="Silence between paragraphs")
    args = parser.parse_args()
    output = args.output_dir / args.output.name if args.output_dir else args.output
    if output.suffix.lower() != ".wav":
        parser.error("--output must end in .wav")
    try:
        voice = args.voice or DEFAULT_VOICE
        config = args.config or DEFAULT_CONFIG
        temperature = 0.3
        eos_threshold = -6.0
        if args.profile:
            if args.config:
                raise ValueError("--config cannot be combined with --profile")
            registry_path = Path(__file__).resolve().parents[1] / "config" / "voice_profiles.json"
            registry = json.loads(registry_path.read_text(encoding="utf-8"))["profiles"]
            profile = next((p for p in registry if p["voice_id"] == args.profile), None)
            if profile is None:
                raise ValueError(f"Unknown profile: {args.profile}")
            config = profile["model_config"]
            voice = args.voice or str(Path(__file__).resolve().parents[1] / profile["cached_voice_state"])
            temperature = profile["inference"]["temperature"]
            eos_threshold = profile["inference"]["eos_threshold"]
        text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
        result = generate(text, output, voice, config, args.paragraph_pause_ms,
                          temperature, eos_threshold)
        print(json.dumps(result, indent=2))
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f"Generation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
