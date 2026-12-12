"""Generate CapCut-compatible SRT captions aligned to rendered beat waveforms."""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    from kokoro_dictionary import DEFAULT_DICTIONARY_PATH, to_original
except ImportError:
    from src.kokoro_dictionary import DEFAULT_DICTIONARY_PATH, to_original

ROOT = Path(__file__).resolve().parents[1]


def format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def detect_speech_segments(wav_path: Path, hop_s: float = 0.01, rms_thresh: float = 0.008) -> tuple[float, float, list[tuple[float, float]]]:
    """Return (speech_start, speech_end, internal_silence_valleys) in seconds."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hop = max(1, int(sr * hop_s))
    n_frames = len(audio) // hop
    if n_frames == 0:
        return 0.0, len(audio) / max(sr, 1), []

    frames = audio[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.where(rms > rms_thresh)[0]
    if len(active) == 0:
        return 0.0, len(audio) / sr, []

    start_idx = int(active[0])
    end_idx = int(active[-1]) + 1
    speech_start = max(0.0, start_idx * hop_s - 0.02)
    speech_end = min(len(audio) / sr, end_idx * hop_s + 0.04)

    silent = rms <= rms_thresh
    valleys: list[tuple[float, float]] = []
    run_start: int | None = None
    for idx in range(start_idx, end_idx):
        if silent[idx] and run_start is None:
            run_start = idx
        elif not silent[idx] and run_start is not None:
            dur = (idx - run_start) * hop_s
            if dur >= 0.14:
                valleys.append((run_start * hop_s, idx * hop_s))
            run_start = None
    return speech_start, speech_end, valleys


def clean_display_text(text: str, dictionary_path: Path | None = DEFAULT_DICTIONARY_PATH) -> str:
    restored = to_original(text, dictionary_path) if dictionary_path is not None else text
    return re.sub(r"\s+--\s+", " — ", restored.strip())


def split_sentences(text: str, dictionary_path: Path | None = DEFAULT_DICTIONARY_PATH) -> list[str]:
    cleaned = clean_display_text(text, dictionary_path=dictionary_path)
    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    return [p.strip() for p in parts if p.strip()]


def _weight_text(text: str) -> float:
    return float(len(text) + text.count(",") * 3 + text.count("—") * 4 + text.count("...") * 6)


def align_segments_to_beat(
    segments: list[str],
    speech_start: float,
    speech_end: float,
    valleys: list[tuple[float, float]],
) -> list[tuple[float, float, str]]:
    """Align ordered sentences inside [speech_start, speech_end] snapping to real acoustic pauses."""
    if not segments:
        return []
    if len(segments) == 1:
        return [(speech_start, speech_end, segments[0])]

    weights = [_weight_text(s) for s in segments]
    total_w = sum(weights) or 1.0
    cum_fracs = []
    acc = 0.0
    for w in weights[:-1]:
        acc += w
        cum_fracs.append(acc / total_w)

    span = max(0.05, speech_end - speech_start)
    # Match split points to detected internal valleys greedily in order when close
    split_points: list[float] = []
    min_valley_idx = 0
    for frac in cum_fracs:
        est_t = speech_start + frac * span
        best_idx = None
        best_dist = span * 0.18
        for v_idx in range(min_valley_idx, len(valleys)):
            v_mid = 0.5 * (valleys[v_idx][0] + valleys[v_idx][1])
            dist = abs(v_mid - est_t)
            if dist < best_dist:
                best_dist = dist
                best_idx = v_idx
        if best_idx is not None:
            v_s, v_e = valleys[best_idx]
            split_points.append((v_s, v_e))
            min_valley_idx = best_idx + 1
        else:
            split_points.append((est_t, est_t))

    out: list[tuple[float, float, str]] = []
    cur_start = speech_start
    for idx, seg in enumerate(segments):
        if idx < len(split_points):
            seg_end, next_start = split_points[idx]
        else:
            seg_end, next_start = speech_end, speech_end
        seg_end = max(cur_start + 0.12, seg_end)
        out.append((cur_start, seg_end, seg))
        cur_start = max(seg_end, next_start)
    return out


def wrap_caption_cards(
    start: float,
    end: float,
    sentence: str,
    max_chars_per_line: int = 42,
    max_lines: int = 2,
) -> list[tuple[float, float, str]]:
    """Split a long sentence into readable <=2-line CapCut caption cards."""
    max_card_chars = max_chars_per_line * max_lines
    if len(sentence) <= max_card_chars:
        lines = textwrap.wrap(sentence, width=max_chars_per_line, break_long_words=False)
        return [(start, end, "\n".join(lines[:max_lines]))]

    # Split at clause punctuation or word boundaries into balanced chunks
    clauses = [c.strip() for c in re.split(r"(?<=[,;—])\s+|(?<=\.\.\.)\s+", sentence) if c.strip()]
    cards: list[str] = []
    buf = ""
    for clause in clauses:
        candidate = f"{buf} {clause}".strip() if buf else clause
        if len(candidate) <= max_card_chars:
            buf = candidate
        else:
            if buf:
                cards.append(buf)
            if len(clause) <= max_card_chars:
                buf = clause
            else:
                # Hard-wrap long clause cleanly across 2-line cards
                words = clause.split()
                sub = ""
                for w in words:
                    cand = f"{sub} {w}".strip() if sub else w
                    if len(cand) <= max_card_chars:
                        sub = cand
                    else:
                        if sub:
                            cards.append(sub)
                        sub = w
                buf = sub
    if buf:
        cards.append(buf)

    weights = [_weight_text(c) for c in cards]
    total_w = sum(weights) or 1.0
    span = max(0.2, end - start)
    t = start
    result: list[tuple[float, float, str]] = []
    for i, card in enumerate(cards):
        dur = span * (weights[i] / total_w)
        c_end = end if i == len(cards) - 1 else min(end, t + dur)
        wrapped = "\n".join(textwrap.wrap(card, width=max_chars_per_line, break_long_words=False)[:max_lines])
        result.append((t, max(t + 0.1, c_end), wrapped))
        t = c_end
    return result


def generate_episode_srt(
    episode_dir: Path,
    manifest_name: str = "full_episode_manifest.json",
    output_name: str = "full_episode.srt",
    max_chars_per_line: int = 42,
) -> tuple[Path, list[dict]]:
    full_manifest = json.loads((episode_dir / manifest_name).read_text(encoding="utf-8"))
    cues: list[dict] = []

    for scene_entry in full_manifest["scenes"]:
        scene_name = scene_entry["scene"]
        scene_offset = float(scene_entry["start_seconds"])
        scene_manifest = json.loads((episode_dir / f"{scene_name}_manifest.json").read_text(encoding="utf-8"))

        beat_cursor = 0.0
        for beat in scene_manifest["beats"]:
            beat_wav = Path(beat["output"])
            beat_dur = float(beat["duration_seconds"])
            s_start, s_end, valleys = detect_speech_segments(beat_wav)
            sentences = split_sentences(beat["text"])
            aligned = align_segments_to_beat(sentences, s_start, s_end, valleys)
            for seg_s, seg_e, seg_text in aligned:
                cards = wrap_caption_cards(
                    scene_offset + beat_cursor + seg_s,
                    scene_offset + beat_cursor + seg_e,
                    seg_text,
                    max_chars_per_line=max_chars_per_line,
                )
                for c_s, c_e, c_text in cards:
                    if cues and c_s < cues[-1]["end"]:
                        c_s = cues[-1]["end"]
                    c_e = max(c_s + 0.12, c_e)
                    cues.append({
                        "index": len(cues) + 1,
                        "start": round(c_s, 3),
                        "end": round(c_e, 3),
                        "text": c_text,
                    })
            beat_cursor += beat_dur

    srt_blocks = [
        f"{c['index']}\n{format_srt_ts(c['start'])} --> {format_srt_ts(c['end'])}\n{c['text']}"
        for c in cues
    ]
    srt_path = episode_dir / output_name
    srt_path.write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    return srt_path, cues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--output", default="full_episode.srt")
    parser.add_argument("--max-chars", type=int, default=42)
    args = parser.parse_args()

    ep_dir = ROOT / "projects" / args.project / args.episode
    srt_path, cues = generate_episode_srt(ep_dir, output_name=args.output, max_chars_per_line=args.max_chars)
    print(f"Generated {len(cues)} SRT cues -> {srt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
