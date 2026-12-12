"""Run local offline Indonesian ASR (openai/whisper-small CPU INT8) on a batch of audio files."""

import argparse
import json
import os
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "openai/whisper-small"
MODEL_REVISION = "973afd24965f72e36ca33b3055d56a652f456b4d"


def load_audio_16k(path: Path) -> tuple[np.ndarray, float]:
    """Load mono/stereo audio and resample to 16 kHz float32."""
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    duration = len(wav) / sr
    if sr != 16000:
        factor = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // factor, sr // factor).astype(np.float32)
    return wav, duration


def load_whisper_int8(threads: int | None = None):
    """Load local openai/whisper-small with CPU INT8 dynamic quantization."""
    if threads is not None and threads > 0:
        torch.set_num_threads(threads)
    t0 = time.perf_counter()
    processor = WhisperProcessor.from_pretrained(MODEL_ID, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID, local_files_only=True)
    qmodel = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    qmodel.eval()
    pipe = pipeline(
        "automatic-speech-recognition",
        model=qmodel,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=25,
        stride_length_s=4,
        device="cpu",
    )
    load_s = time.perf_counter() - t0
    return processor, qmodel, pipe, load_s


def transcribe_one(processor, qmodel, pipe, audio_path: Path, num_beams: int = 2) -> dict:
    """Transcribe a single audio file in Indonesian, handling both short and >28s clips."""
    wav16, duration = load_audio_16k(audio_path)
    t0 = time.perf_counter()
    gen_kwargs = {
        "language": "indonesian",
        "task": "transcribe",
        "num_beams": num_beams,
    }
    if duration <= 29.8:
        inputs = processor(wav16, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            ids = qmodel.generate(inputs.input_features, **gen_kwargs)
        text = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
        chunks = [{"text": text, "timestamp": [0.0, round(duration, 3)]}]
    else:
        res = pipe(wav16, generate_kwargs=gen_kwargs, return_timestamps=True)
        text = res["text"].strip()
        chunks = res.get("chunks", [])
    infer_s = time.perf_counter() - t0
    return {
        "audio_path": str(audio_path),
        "audio_seconds": round(duration, 3),
        "asr_seconds": round(infer_s, 3),
        "asr_rtf": round(infer_s / duration, 3) if duration > 0 else None,
        "text": text,
        "chunks": chunks,
    }


def main() -> int:
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON list of {id, path, ...}")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path")
    parser.add_argument("--num-beams", type=int, default=2)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    items = json.loads(args.manifest.read_text(encoding="utf-8"))
    processor, qmodel, pipe, load_s = load_whisper_int8(args.threads)
    results = []
    for idx, item in enumerate(items, 1):
        p = Path(item["path"])
        if not p.is_absolute():
            p = ROOT / p
        if not p.is_file():
            results.append({**item, "error": f"File not found: {p}"})
            continue
        res = transcribe_one(processor, qmodel, pipe, p, num_beams=args.num_beams)
        results.append({**item, **res, "audio_path": item["path"]})
        print(f"[{idx}/{len(items)}] {item.get('id', p.name)}: {res['audio_seconds']}s in {res['asr_seconds']}s -> {res['text'][:80]}", flush=True)

    payload = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "quantization": "pytorch_dynamic_int8",
        "language": "indonesian",
        "num_beams": args.num_beams,
        "model_load_seconds": round(load_s, 3),
        "count": len(results),
        "items": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
