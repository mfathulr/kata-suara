"""Build local scene-based voiceover with quality gates, retries, subtitles, and mastering."""

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from pocket_tts import TTSModel
from scipy.io import wavfile

from generate import DEFAULT_CONFIG
from master_audio import master
from pronunciation import expand
from quality_gate import QualityGateConfig, ROOT, evaluate_mastering, evaluate_scene_audio


def normalize(text: str, dictionary: dict[str, str]) -> str:
    return expand(text, dictionary)["spoken_text"]


def safe_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError(f"Use letters, digits, underscore or dash for scene/project IDs: {value}")
    return value


def read_pcm(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as audio:
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16 WAV: {path}")
        return audio.getframerate(), np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.int16).copy()


def srt_time(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3600000)
    minutes, remainder = divmod(remainder, 60000)
    whole, milli = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d},{milli:03d}"


def scene_cache_key(spoken_text: str, state_sha256: str, profile: dict, seed: int = 42) -> str:
    payload = {
        "text": spoken_text, "voice_state_sha256": state_sha256,
        "config": profile["model_config"],
        "temperature": profile["inference"]["temperature"],
        "eos": profile["inference"]["eos_threshold"], "seed": seed,
        "engine": profile["engine"], "pronunciation_version": 1,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts or [text.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_scene_voice(scene: dict, profiles: dict[str, dict]) -> tuple[str, Path, dict]:
    """Resolve either a registered profile ID or a direct local WAV/safetensors voice path."""
    if scene.get("voice"):
        voice_path = Path(scene["voice"])
        if not voice_path.is_absolute():
            voice_path = ROOT / voice_path
        if not voice_path.is_file():
            raise FileNotFoundError(f"Scene voice file not found: {voice_path}")
        cfg = {
            "model_config": scene.get("model_config", DEFAULT_CONFIG),
            "engine": "pocket-tts==4.0.1",
            "inference": {
                "temperature": float(scene.get("temperature", 0.3)),
                "eos_threshold": float(scene.get("eos_threshold", -6.0)),
            },
        }
        return str(scene["voice"]), voice_path, cfg

    voice_id = scene.get("profile")
    if not voice_id:
        raise ValueError(f"Scene {scene.get('id')} must specify 'voice' or 'profile'")
    if voice_id not in profiles:
        raise ValueError(f"Unknown voice profile: {voice_id}")
    profile = profiles[voice_id]
    state_path = ROOT / profile["cached_voice_state"]
    if not state_path.is_file():
        raise FileNotFoundError(state_path)
    return voice_id, state_path, profile


def produce(project: str, scenes_path: Path, selected_scene: str | None, force: bool,
            mp3: bool, dictionary_path: Path, max_retries: int = 2,
            strict_gate: bool = False, recognition_map: dict[str, str] | None = None,
            gate_config: QualityGateConfig | None = None,
            subtitles_mode: str = "scene", sentence_pause_ms: int = 280,
            profiles_path: Path | None = None) -> dict:
    project = safe_id(project)
    payload = json.loads(scenes_path.read_text(encoding="utf-8"))
    scenes = payload["scenes"]
    if not scenes:
        raise ValueError("Scenes list is empty")
    ids = [safe_id(scene["id"]) for scene in scenes]
    if len(set(ids)) != len(ids):
        raise ValueError("Scene IDs must be unique")
    if selected_scene and selected_scene not in ids:
        raise ValueError(f"Unknown scene: {selected_scene}")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    if subtitles_mode not in {"scene", "sentence"}:
        raise ValueError("subtitles_mode must be 'scene' or 'sentence'")

    cfg = gate_config or QualityGateConfig()
    dictionary = json.loads(dictionary_path.read_text(encoding="utf-8"))
    prof_file = profiles_path or (ROOT / "config" / "voice_profiles.json")
    profiles = (
        {row["voice_id"]: row for row in json.loads(prof_file.read_text(encoding="utf-8"))["profiles"]}
        if prof_file.is_file() else {}
    )
    output = ROOT / "renders" / "production" / project
    cache = ROOT / ".cache" / "production"
    scene_dir = output / "scenes"
    attempts_dir = output / "attempts"
    scene_dir.mkdir(parents=True, exist_ok=True)
    attempts_dir.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    _, _, first_cfg = resolve_scene_voice(scenes[0], profiles)
    config = first_cfg["model_config"]
    temperature = first_cfg["inference"]["temperature"]
    eos_threshold = first_cfg["inference"]["eos_threshold"]
    previous_scenes = {}
    if selected_scene:
        previous_path = output / "manifest.json"
        if not previous_path.is_file():
            raise FileNotFoundError("Render all scenes before regenerating one scene")
        previous_scenes = {row["id"]: row for row in json.loads(
            previous_path.read_text(encoding="utf-8"))["scenes"]}

    model = None
    states = {}
    details = []
    full = []
    cursor = 0.0
    subtitles = []
    sentence_subtitles = []
    sub_idx = 0
    sent_idx = 0
    generation_log = []

    for index, scene in enumerate(scenes, 1):
        voice_label, voice_file, profile = resolve_scene_voice(scene, profiles)
        if (profile["model_config"] != config or
                profile["inference"]["temperature"] != temperature or
                profile["inference"]["eos_threshold"] != eos_threshold):
            raise ValueError("Production scenes currently require one model configuration")
        pause_ms = int(scene.get("pause_ms", 0))
        if pause_ms < 0:
            raise ValueError("Scene pause cannot be negative")
        pronunciation = expand(scene["text"], dictionary)
        text = pronunciation["spoken_text"]
        if any(item["kind"] in {"ambiguous_number", "ambiguous_date", "unexpanded_digit"}
               for item in pronunciation["warnings"]):
            raise ValueError(f"Resolve ambiguous pronunciation in scene {scene['id']}: {pronunciation['warnings']}")
        if selected_scene and scene["id"] != selected_scene:
            prior = previous_scenes.get(scene["id"])
            if (prior is None or prior["voice"] != voice_label or prior["text"] != scene["text"]
                    or prior["spoken_text"] != text or prior["pause_ms"] != pause_ms):
                raise ValueError(f"Scene {scene['id']} changed; render all scenes again")

        state_sha = sha256_file(voice_file)
        cache_mode_tag = text if subtitles_mode == "scene" else f"sent:{sentence_pause_ms}:{text}"
        cache_key = scene_cache_key(cache_mode_tag, state_sha, profile)
        cached = cache / f"{cache_key}.wav"
        scene_wav = scene_dir / f"{scene['id']}.wav"
        should_generate = (selected_scene is None or selected_scene == scene["id"])
        cache_hit = not should_generate
        attempts_meta = []
        measured_sentence_spans = []
        recognized = (recognition_map or {}).get(scene["id"])

        if should_generate:
            if cached.is_file() and not force:
                cache_hit = True
                shutil.copyfile(cached, scene_wav)
                gate = evaluate_scene_audio(scene_wav, text, recognized_text=recognized, config=cfg, dictionary=dictionary)
                attempts_meta.append({
                    "attempt": 0, "seed": 42, "source": "cache",
                    "wav": str(scene_wav.relative_to(ROOT)),
                    "passed": gate["passed"], "flags": gate["flags"],
                    "approval_state": gate["approval_state"],
                })
                if not gate["passed"] and gate["retryable_flags"]:
                    cache_hit = False
            if not cache_hit:
                if model is None:
                    model = TTSModel.load_model(config=config, temp=temperature, eos_threshold=eos_threshold)
                    if str(model.device) != "cpu":
                        raise RuntimeError("Expected CPU inference")
                if voice_label not in states:
                    states[voice_label] = model.get_state_for_audio_prompt(str(voice_file))

                best_attempt = None
                for attempt in range(max_retries + 1):
                    seed = 42 + attempt
                    attempt_wav = attempts_dir / f"{scene['id']}_attempt_{attempt + 1}_seed{seed}.wav"
                    t0 = time.perf_counter()
                    torch.manual_seed(seed)
                    np.random.seed(seed)
                    local_spans = []
                    try:
                        if subtitles_mode == "sentence":
                            orig_sents = split_sentences(scene["text"])
                            pcm_chunks = []
                            local_cursor = 0.0
                            for s_i, orig_sent in enumerate(orig_sents):
                                spk_sent = expand(orig_sent, dictionary)["spoken_text"]
                                audio = model.generate_audio(states[voice_label], spk_sent)
                                if audio.numel() == 0:
                                    raise RuntimeError(f"Empty audio for scene {scene['id']} sentence {s_i + 1}")
                                seg_pcm = audio.detach().cpu().clamp(-1, 1).mul(32767).short().numpy()
                                seg_dur = len(seg_pcm) / model.sample_rate
                                local_spans.append({
                                    "text": orig_sent,
                                    "spoken_text": spk_sent,
                                    "offset_start_s": round(local_cursor, 3),
                                    "offset_end_s": round(local_cursor + seg_dur, 3),
                                })
                                pcm_chunks.append(seg_pcm)
                                local_cursor += seg_dur
                                if sentence_pause_ms > 0 and s_i + 1 < len(orig_sents):
                                    pcm_chunks.append(np.zeros(round(model.sample_rate * sentence_pause_ms / 1000), dtype=np.int16))
                                    local_cursor += sentence_pause_ms / 1000.0
                            pcm = np.concatenate(pcm_chunks)
                        else:
                            audio = model.generate_audio(states[voice_label], text)
                            if audio.numel() == 0:
                                raise RuntimeError(f"Empty audio for scene {scene['id']}")
                            pcm = audio.detach().cpu().clamp(-1, 1).mul(32767).short().numpy()
                        wavfile.write(str(attempt_wav), model.sample_rate, pcm)
                        gen_s = time.perf_counter() - t0
                        gate = evaluate_scene_audio(attempt_wav, text, recognized_text=recognized, config=cfg, dictionary=dictionary)
                        attempt_info = {
                            "attempt": attempt + 1, "seed": seed, "source": "generated",
                            "generation_seconds": round(gen_s, 3),
                            "wav": str(attempt_wav.relative_to(ROOT)),
                            "passed": gate["passed"], "flags": gate["flags"],
                            "retryable_flags": gate["retryable_flags"],
                            "approval_state": gate["approval_state"],
                            "duration_seconds": gate["metrics"].get("duration_seconds"),
                            "script_wpm": gate["metrics"].get("script_wpm"),
                            "sentence_spans": local_spans if local_spans else None,
                        }
                    except Exception as exc:
                        gen_s = time.perf_counter() - t0
                        gate = {
                            "passed": False, "review_required": True, "approval_state": "REJECTED",
                            "flags": ["generation_exception"], "retryable_flags": ["generation_exception"],
                            "metrics": {"error": str(exc)},
                        }
                        attempt_info = {
                            "attempt": attempt + 1, "seed": seed, "source": "generated",
                            "generation_seconds": round(gen_s, 3), "wav": None,
                            "passed": False, "flags": ["generation_exception"],
                            "approval_state": "REJECTED", "error": str(exc),
                        }
                    attempts_meta.append(attempt_info)
                    if attempt_info.get("wav"):
                        best_attempt = (attempt_wav, gate, local_spans)
                    if gate["passed"] or not gate["retryable_flags"]:
                        break

                if best_attempt is None:
                    raise RuntimeError(f"All generation attempts failed for scene {scene['id']}")
                best_wav, gate, measured_sentence_spans = best_attempt
                if strict_gate and not gate["passed"]:
                    raise RuntimeError(f"Scene {scene['id']} failed quality gate after {len(attempts_meta)} attempts: {gate['flags']}")
                shutil.copyfile(best_wav, scene_wav)
                if gate["passed"]:
                    shutil.copyfile(best_wav, cached)
        else:
            if not scene_wav.is_file():
                raise FileNotFoundError(f"Render all scenes before regenerating only {selected_scene}")
            gate = evaluate_scene_audio(scene_wav, text, recognized_text=recognized, config=cfg, dictionary=dictionary)
            attempts_meta.append({
                "attempt": 0, "seed": 42, "source": "preserved_scene",
                "wav": str(scene_wav.relative_to(ROOT)),
                "passed": gate["passed"], "flags": gate["flags"],
                "approval_state": gate["approval_state"],
            })

        rate, pcm = read_pcm(scene_wav)
        if rate != 24000 or not np.any(pcm):
            raise RuntimeError(f"Invalid scene audio: {scene_wav}")
        speech_seconds = len(pcm) / rate
        sub_idx += 1
        subtitles.append(f"{sub_idx}\n{srt_time(cursor)} --> {srt_time(cursor + speech_seconds)}\n{scene['text']}\n")
        if measured_sentence_spans:
            for span in measured_sentence_spans:
                sent_idx += 1
                sentence_subtitles.append(
                    f"{sent_idx}\n{srt_time(cursor + span['offset_start_s'])} --> {srt_time(cursor + span['offset_end_s'])}\n{span['text']}\n"
                )
        else:
            sent_idx += 1
            sentence_subtitles.append(f"{sent_idx}\n{srt_time(cursor)} --> {srt_time(cursor + speech_seconds)}\n{scene['text']}\n")

        full.append(pcm)
        if pause_ms:
            full.append(np.zeros(round(rate * pause_ms / 1000), dtype=np.int16))

        detail = {
            "id": scene["id"], "voice": voice_label, "text": scene["text"],
            "spoken_text": text, "pronunciation_changes": pronunciation["changes"],
            "pronunciation_warnings": pronunciation["warnings"],
            "raw_wav": str(scene_wav.relative_to(ROOT)),
            "speech_seconds": round(speech_seconds, 3), "pause_ms": pause_ms,
            "start_seconds": round(cursor, 3), "cache_hit": cache_hit,
            "approval_state": gate["approval_state"],
            "quality_flags": gate["flags"],
            "quality_metrics": gate["metrics"],
            "generation_attempts": attempts_meta,
        }
        details.append(detail)
        generation_log.append({"scene_id": scene["id"], "voice": voice_label, "attempts": attempts_meta})
        cursor += speech_seconds + pause_ms / 1000

    raw = output / "voiceover_raw.wav"
    wavfile.write(str(raw), 24000, np.concatenate(full))
    mastered = output / "voiceover_mastered.wav"
    mp3_path = output / "voiceover_mastered.mp3" if mp3 else None
    mastering = master(raw, mastered, mp3=mp3_path, overwrite=True)
    mastering_gate = evaluate_mastering(mastering, cfg)
    if strict_gate and not mastering_gate["passed"]:
        raise RuntimeError(f"Mastering failed quality gate: {mastering_gate['flags']}")

    (output / "captions_scene.srt").write_text("\n".join(subtitles), encoding="utf-8")
    sentence_srt = None
    if subtitles_mode == "sentence":
        sentence_srt = output / "captions_sentence.srt"
        sentence_srt.write_text("\n".join(sentence_subtitles), encoding="utf-8")

    (output / "generation_log.json").write_text(json.dumps(generation_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    overall_state = (
        "REJECTED" if any(d["approval_state"] == "REJECTED" for d in details)
        else "HUMAN_REVIEW_REQUIRED" if (any(d["approval_state"] != "AUTOMATED_CHECKS_PASSED" for d in details) or not mastering_gate["passed"])
        else "AUTOMATED_CHECKS_PASSED"
    )
    subtitle_meta = {
        "scene_srt": str((output / "captions_scene.srt").relative_to(ROOT)),
        "sentence_srt": str(sentence_srt.relative_to(ROOT)) if sentence_srt else None,
        "granularity": "sentence_level_alignment" if subtitles_mode == "sentence" else "scene_level_duration_alignment",
        "is_verified_word_level": False,
        "note": (
            "Sentence SRT timings reflect measured per-sentence WAV durations plus configured intra-scene pauses; not word-level ASR timestamps."
            if subtitles_mode == "sentence"
            else "Scene SRT timings reflect measured scene WAV durations plus configured inter-scene pauses; not sentence-level or word-level timestamps."
        ),
    }

    manifest = {
        "project": project, "scenes_source": str(scenes_path),
        "raw": str(raw.relative_to(ROOT)), "mastered": str(mastered.relative_to(ROOT)),
        "mp3": str(mp3_path.relative_to(ROOT)) if mp3_path else None,
        "subtitle": str((output / "captions_scene.srt").relative_to(ROOT)),
        "subtitle_alignment": subtitle_meta,
        "generation_log": str((output / "generation_log.json").relative_to(ROOT)),
        "duration_seconds": round(cursor, 3),
        "mastering": mastering,
        "mastering_gate": mastering_gate,
        "approval_state": overall_state,
        "scenes": details,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--scenes", required=True, type=Path)
    parser.add_argument("--scene", help="Regenerate one scene and rebuild the full export")
    parser.add_argument("--force", action="store_true", help="Ignore cached audio for selected scenes")
    parser.add_argument("--mp3", action="store_true", help="Also export mastered MP3")
    parser.add_argument("--pronunciation", type=Path, default=ROOT / "config" / "pronunciation.json")
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--strict-gate", action="store_true")
    parser.add_argument("--subtitles-mode", choices=["scene", "sentence"], default="scene")
    parser.add_argument("--recognition-json", type=Path, help="Optional JSON mapping scene_id to ASR text for lexical gate")
    args = parser.parse_args()
    try:
        rec_map = json.loads(args.recognition_json.read_text(encoding="utf-8")) if args.recognition_json else None
        result = produce(
            args.project, args.scenes, args.scene, args.force, args.mp3,
            args.pronunciation, max_retries=args.max_retries,
            strict_gate=args.strict_gate, recognition_map=rec_map,
            subtitles_mode=args.subtitles_mode,
        )
        print(json.dumps({
            "raw": result["raw"], "mastered": result["mastered"],
            "duration_seconds": result["duration_seconds"],
            "approval_state": result["approval_state"],
            "subtitle_alignment": result["subtitle_alignment"]["granularity"],
            "scenes": [{"id": row["id"], "voice": row["voice"], "cache_hit": row["cache_hit"],
                        "approval_state": row["approval_state"], "flags": row["quality_flags"]}
                       for row in result["scenes"]],
        }, indent=2))
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"Production failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
