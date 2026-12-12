"""Compute local SpeechBrain ECAPA-TDNN speaker embeddings and cosine similarities."""

import argparse
import json
import os
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]

from speechbrain.inference.speaker import EncoderClassifier
from speechbrain.utils.fetching import LocalStrategy

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "speechbrain/spkrec-ecapa-voxceleb"
MODEL_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"


def load_audio_16k(path: Path, start_s: float | None = None, end_s: float | None = None) -> tuple[np.ndarray, float]:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if start_s is not None or end_s is not None:
        i0 = int((start_s or 0.0) * sr)
        i1 = int(end_s * sr) if end_s is not None else len(wav)
        wav = wav[max(0, i0):min(len(wav), i1)]
    duration = len(wav) / sr
    if sr != 16000 and len(wav) > 0:
        factor = gcd(sr, 16000)
        wav = resample_poly(wav, 16000 // factor, sr // factor).astype(np.float32)
    return wav, duration


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def main() -> int:
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="JSON {items: [{id, path, start_s?, end_s?}], pairs: [{a, b, group?}]}")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    payload = json.loads(args.manifest.read_text(encoding="utf-8"))
    items = payload["items"]
    pairs = payload.get("pairs", [])

    savedir = Path(os.environ["HF_HOME"]) / "speechbrain_ecapa"
    t0 = time.perf_counter()
    classifier = EncoderClassifier.from_hparams(
        source=str(savedir),
        savedir=str(savedir),
        local_strategy=LocalStrategy.COPY,
        run_opts={"device": "cpu"},
    )
    load_s = time.perf_counter() - t0

    embeddings = {}
    item_meta = {}
    t_emb = time.perf_counter()
    for item in items:
        p = Path(item["path"])
        if not p.is_absolute():
            p = ROOT / p
        wav16, dur = load_audio_16k(p, item.get("start_s"), item.get("end_s"))
        if len(wav16) < 1600:
            item_meta[item["id"]] = {**item, "audio_seconds": round(dur, 3), "error": "Audio too short (<0.1s)"}
            continue
        tensor = torch.from_numpy(wav16).unsqueeze(0)
        with torch.no_grad():
            emb = classifier.encode_batch(tensor).squeeze().cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        embeddings[item["id"]] = emb
        item_meta[item["id"]] = {**item, "audio_seconds": round(dur, 3)}
    embed_s = time.perf_counter() - t_emb

    pair_results = []
    for pair in pairs:
        a_id, b_id = pair["a"], pair["b"]
        if a_id not in embeddings or b_id not in embeddings:
            pair_results.append({**pair, "cosine_similarity": None, "error": "Missing embedding"})
            continue
        sim = round(cosine(embeddings[a_id], embeddings[b_id]), 4)
        pair_results.append({**pair, "cosine_similarity": sim})

    out_payload = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "training_language_note": "VoxCeleb (primarily English); calibrate similarity against held-out same-speaker Indonesian recordings.",
        "model_load_seconds": round(load_s, 3),
        "embedding_seconds": round(embed_s, 3),
        "item_count": len(item_meta),
        "pair_count": len(pair_results),
        "items": list(item_meta.values()),
        "pairs": pair_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"items": len(item_meta), "pairs": len(pair_results), "embed_seconds": round(embed_s, 3)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
