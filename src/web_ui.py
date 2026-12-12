"""Local Web UI (FastAPI) for KataSuara — Playground, Library & Configuration."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import quote

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from kokoro_onnx import Kokoro
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from generate_kokoro import (
    DEFAULT_MODEL_PATH as KOKORO_MODEL,
    DEFAULT_VOICES_PATH as KOKORO_VOICES,
    PERSONAS as KOKORO_PERSONAS,
    blend_voices as kokoro_blend_voices,
)
from generate_srt import (
    align_segments_to_beat,
    detect_speech_segments,
    format_srt_ts,
    split_sentences,
    wrap_caption_cards,
)
from kokoro_dictionary import (
    DEFAULT_DICTIONARY_PATH as KOKORO_DICT_PATH,
    to_phonetic as kokoro_to_phonetic,
)
from tts_engine import RakaSupertonicEngine, postprocess_raka_wav
from voice_blender import blend_all_profiles, blend_voice_styles

RAKA_LOCAL_CFG_PATH = ROOT / "config" / "raka_voices.json"
RAKA_CFG_PATH = RAKA_LOCAL_CFG_PATH if RAKA_LOCAL_CFG_PATH.is_file() else ROOT / "config" / "raka_voices.example.json"
CUSTOM_PERSONAS_PATH = ROOT / "config" / "custom_personas.json"
UI_SETTINGS_PATH = ROOT / "config" / "ui_settings.json"
VOICES_DIR = ROOT / "voices"
PROJECTS_DIR = ROOT / "projects"
PRESET_SAMPLES_DIR = ROOT / "preset_samples"
RENDERS_DIR = ROOT / "renders"
BLENDED_DIR = ROOT / "models" / "blended"
PREVIEW_DIR = ROOT / ".cache" / "ui_previews"
SHOWCASE_DIR = ROOT / ".cache" / "ui_showcase"
EXPORT_DIR = ROOT / ".cache" / "ui_exports"
POCKET_REFS_DIR = VOICES_DIR / "references"
STATIC_INDEX = ROOT / "src" / "static" / "index.html"

POCKET_DEFAULT_CONFIG = (
    "hf://anak10thn/pocket-tts-indonesian/indonesian_6l.yaml"
    "@17257664e384561c957b02ac92edd1a24807f0e5"
)
POCKET_DEFAULT_VOICE = "hf://kyutai/tts-voices/alba-mackenna/casual.wav"

app = FastAPI(title="KataSuara", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(ROOT / "src" / "static")), name="static")

_ENGINE_LOCK = threading.Lock()
_RAKA_ENGINE: RakaSupertonicEngine | None = None
_KOKORO: Kokoro | None = None
_POCKET_MODEL = None
_POCKET_MODEL_KEY: tuple[str, float, float] | None = None

DEFAULT_UI_SETTINGS = {
    "sample_rate_hz": 48000,
    "bit_depth": 24,
    "target_lufs": -16.0,
    "max_true_peak_dbtp": -1.1,
    "default_export_format": "wav_master",
    "default_save_root": "projects",
    "cpu_threads": 4,
}

SUPERTONIC_LANGUAGES = [
    {"code": "id", "label": "Indonesian (id)"},
    {"code": "en", "label": "English (en)"},
    {"code": "ko", "label": "Korean (ko)"},
    {"code": "ja", "label": "Japanese (ja)"},
    {"code": "ar", "label": "Arabic (ar)"},
    {"code": "de", "label": "German (de)"},
    {"code": "es", "label": "Spanish (es)"},
    {"code": "fr", "label": "French (fr)"},
    {"code": "hi", "label": "Hindi (hi)"},
    {"code": "it", "label": "Italian (it)"},
    {"code": "nl", "label": "Dutch (nl)"},
    {"code": "pt", "label": "Portuguese (pt)"},
    {"code": "ru", "label": "Russian (ru)"},
    {"code": "tr", "label": "Turkish (tr)"},
    {"code": "vi", "label": "Vietnamese (vi)"},
    {"code": "bg", "label": "Bulgarian (bg)"},
    {"code": "cs", "label": "Czech (cs)"},
    {"code": "da", "label": "Danish (da)"},
    {"code": "el", "label": "Greek (el)"},
    {"code": "et", "label": "Estonian (et)"},
    {"code": "fi", "label": "Finnish (fi)"},
    {"code": "hr", "label": "Croatian (hr)"},
    {"code": "hu", "label": "Hungarian (hu)"},
    {"code": "lt", "label": "Lithuanian (lt)"},
    {"code": "lv", "label": "Latvian (lv)"},
    {"code": "pl", "label": "Polish (pl)"},
    {"code": "ro", "label": "Romanian (ro)"},
    {"code": "sk", "label": "Slovak (sk)"},
    {"code": "sl", "label": "Slovenian (sl)"},
    {"code": "sv", "label": "Swedish (sv)"},
    {"code": "uk", "label": "Ukrainian (uk)"},
]

KOKORO_LANGUAGES = [
    {"code": "en-us", "label": "English US (en-us)"},
    {"code": "en-gb", "label": "English UK (en-gb)"},
    {"code": "es", "label": "Spanish (es)"},
    {"code": "fr-fr", "label": "French (fr-fr)"},
    {"code": "it", "label": "Italian (it)"},
    {"code": "pt-br", "label": "Portuguese BR (pt-br)"},
    {"code": "hi", "label": "Hindi (hi)"},
]

POCKET_LANGUAGES = [
    {"code": "id", "label": "Indonesian (id)"},
]

BASE_LANGUAGE_CATALOG = [
    {"code": "id", "label": "Indonesian", "characters": ["raka"]},
    {
        "code": "en-us",
        "label": "English (US)",
        "characters": ["alistair_vance", "nathaniel_brooks", "selena_blackwood", "julian_mercer"],
    },
    {
        "code": "en-gb",
        "label": "English (UK)",
        "characters": ["alistair_vance", "selena_blackwood", "nathaniel_brooks", "julian_mercer"],
    },
]

EXPORT_FORMATS = {
    "wav_master": {
        "label": "WAV Master Studio (48 kHz · 24-bit · -16 LUFS)",
        "ext": "wav",
        "media_type": "audio/wav",
        "ffmpeg_args": ["-ar", "48000", "-ac", "1", "-c:a", "pcm_s24le"],
    },
    "wav_16": {
        "label": "WAV Universal (44.1 kHz · 16-bit · PCM)",
        "ext": "wav",
        "media_type": "audio/wav",
        "ffmpeg_args": ["-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le"],
    },
    "mp3_320": {
        "label": "MP3 High Quality (320 kbps · 48 kHz)",
        "ext": "mp3",
        "media_type": "audio/mpeg",
        "ffmpeg_args": ["-ar", "48000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "320k"],
    },
    "mp3_192": {
        "label": "MP3 Web / Podcast (192 kbps · 48 kHz)",
        "ext": "mp3",
        "media_type": "audio/mpeg",
        "ffmpeg_args": ["-ar", "48000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "192k"],
    },
    "m4a_256": {
        "label": "M4A / AAC (256 kbps · 48 kHz)",
        "ext": "m4a",
        "media_type": "audio/mp4",
        "ffmpeg_args": ["-ar", "48000", "-ac", "1", "-c:a", "aac", "-b:a", "256k"],
    },
    "srt": {
        "label": "SRT Caption (CapCut)",
        "ext": "srt",
        "media_type": "application/x-subrip",
        "ffmpeg_args": [],
    },
}


def _load_ui_settings() -> dict:
    if UI_SETTINGS_PATH.is_file():
        saved = json.loads(UI_SETTINGS_PATH.read_text(encoding="utf-8"))
        return {**DEFAULT_UI_SETTINGS, **saved}
    return dict(DEFAULT_UI_SETTINGS)


def _save_ui_settings(data: dict) -> dict:
    merged = {**DEFAULT_UI_SETTINGS, **data}
    UI_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    UI_SETTINGS_PATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    return merged


def _load_custom_personas() -> dict[str, dict]:
    if CUSTOM_PERSONAS_PATH.is_file():
        return json.loads(CUSTOM_PERSONAS_PATH.read_text(encoding="utf-8"))
    return {}


def _save_custom_personas(personas: dict[str, dict]) -> None:
    CUSTOM_PERSONAS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CUSTOM_PERSONAS_PATH.write_text(json.dumps(personas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _estimate_f0_median(wav_path: Path) -> float | None:
    """Estimate voiced median fundamental frequency (Hz) via short-time autocorrelation."""
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    hop = int(sr * 0.02)
    win = int(sr * 0.05)
    lo, hi = int(sr / 350), int(sr / 45)
    f0s: list[float] = []
    for idx in range(0, max(0, len(audio) - win), hop):
        frame = audio[idx : idx + win]
        if float(np.sqrt(np.mean(frame ** 2))) < 0.02:
            continue
        ac = np.correlate(frame, frame, mode="full")[win - 1 :]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi]
        if len(seg) == 0:
            continue
        lag = int(np.argmax(seg)) + lo
        if ac[lag] / ac[0] > 0.35:
            f0s.append(sr / lag)
    return round(float(np.median(f0s)), 1) if f0s else None


def _sanitize_stem(name: str, fallback: str = "tts_output") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", (name or "").strip()).strip(". ")
    return cleaned or fallback


def _slugify_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (name or "").lower()).strip("_")
    return slug[:32] or f"persona_{uuid.uuid4().hex[:6]}"


def _resolve_allowed_file(rel_path: str) -> Path:
    target = (ROOT / rel_path).resolve()
    allowed_roots = (
        VOICES_DIR.resolve(),
        PROJECTS_DIR.resolve(),
        PRESET_SAMPLES_DIR.resolve(),
        RENDERS_DIR.resolve(),
        PREVIEW_DIR.resolve(),
        SHOWCASE_DIR.resolve(),
    )
    if not any(r in target.parents for r in allowed_roots) or not target.is_file():
        raise HTTPException(status_code=404, detail="Audio file not found.")
    return target


def _resolve_save_dir(save_dir: str, default_rel: str) -> Path:
    raw = (save_dir or default_rel).strip().replace("\\", "/").strip("/")
    if not raw:
        raw = default_rel.strip("/")
    top = raw.split("/", 1)[0].lower()
    if top not in ("voices", "projects", "renders"):
        settings = _load_ui_settings()
        root_name = settings.get("default_save_root", "projects").strip("/") or "projects"
        raw = f"{root_name}/{raw}"
    candidate = (ROOT / raw).resolve()
    allowed_roots = (VOICES_DIR.resolve(), PROJECTS_DIR.resolve(), RENDERS_DIR.resolve())
    if not any(candidate == r or r in candidate.parents for r in allowed_roots):
        raise HTTPException(
            status_code=400,
            detail="Save path must stay inside voices/, projects/, or renders/.",
        )
    return candidate


def _list_workspace_folders() -> list[str]:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    folders: list[str] = ["projects/"]
    for sub in sorted(p for p in PROJECTS_DIR.rglob("*") if p.is_dir()):
        folders.append(sub.resolve().relative_to(ROOT.resolve()).as_posix() + "/")
    return folders


def _resolve_projects_subpath(rel_path: str) -> Path:
    PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = (rel_path or "projects").strip().replace("\\", "/").strip("/")
    if not raw:
        raw = "projects"
    if raw != "projects" and not raw.startswith("projects/"):
        raw = f"projects/{raw}"
    candidate = (ROOT / raw).resolve()
    proj_root = PROJECTS_DIR.resolve()
    if candidate != proj_root and proj_root not in candidate.parents:
        raise HTTPException(status_code=400, detail="Browse is restricted to projects/ and its subfolders.")
    return candidate


def _list_project_tree(rel_path: str = "projects") -> dict:
    cur = _resolve_projects_subpath(rel_path)
    proj_root = PROJECTS_DIR.resolve()
    while not cur.is_dir() and cur != proj_root and proj_root in cur.parents:
        cur = cur.parent
    if not cur.is_dir():
        cur = proj_root
    cur_rel = cur.relative_to(ROOT.resolve()).as_posix()
    parts = cur_rel.split("/")
    breadcrumbs = []
    for idx in range(len(parts)):
        breadcrumbs.append({"label": parts[idx], "path": "/".join(parts[: idx + 1])})
    parent_path = cur.parent.relative_to(ROOT.resolve()).as_posix() if cur != proj_root else None
    children = []
    for sub in sorted((p for p in cur.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        has_children = any(c.is_dir() for c in sub.iterdir())
        children.append({
            "name": sub.name,
            "path": sub.relative_to(ROOT.resolve()).as_posix(),
            "has_children": has_children,
        })
    return {
        "current_path": cur_rel,
        "parent_path": parent_path,
        "breadcrumbs": breadcrumbs,
        "children": children,
    }


def _audio_url(path: Path) -> str:
    rel = path.resolve().relative_to(ROOT.resolve()).as_posix()
    return f"/api/audio?path={quote(rel)}"


def _prune_cache_dir(cache_dir: Path, keep: int = 20) -> None:
    if not cache_dir.exists():
        return
    files = sorted((p for p in cache_dir.iterdir() if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[keep:]:
        old.unlink(missing_ok=True)


def _get_raka_engine() -> RakaSupertonicEngine:
    global _RAKA_ENGINE
    if _RAKA_ENGINE is None:
        blend_all_profiles(config_path=RAKA_CFG_PATH, force=False)
        threads = int(_load_ui_settings().get("cpu_threads", 4))
        _RAKA_ENGINE = RakaSupertonicEngine(config_path=RAKA_CFG_PATH, intra_op_num_threads=threads)
    return _RAKA_ENGINE


def _get_kokoro() -> Kokoro:
    global _KOKORO
    if _KOKORO is None:
        _KOKORO = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
    return _KOKORO


def _get_pocket_model(temperature: float = 0.3, eos_threshold: float = -6.0):
    global _POCKET_MODEL, _POCKET_MODEL_KEY
    key = (POCKET_DEFAULT_CONFIG, round(float(temperature), 2), round(float(eos_threshold), 2))
    if _POCKET_MODEL is None or _POCKET_MODEL_KEY != key:
        from pocket_tts import TTSModel

        model = TTSModel.load_model(
            config=POCKET_DEFAULT_CONFIG,
            temp=key[1],
            eos_threshold=key[2],
        )
        if str(model.device) != "cpu":
            raise RuntimeError(f"Expected CPU inference for Pocket TTS, got {model.device}")
        _POCKET_MODEL = model
        _POCKET_MODEL_KEY = key
    return _POCKET_MODEL


def _list_pocket_references() -> list[dict]:
    """List authorized local reference WAVs under voices/references/ and voices/."""
    refs: list[dict] = []
    seen: set[str] = set()
    for base in (POCKET_REFS_DIR, VOICES_DIR):
        if not base.exists():
            continue
        for wav in sorted(base.rglob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True):
            if wav.name.startswith("sample_v"):
                continue
            rel = wav.resolve().relative_to(ROOT.resolve()).as_posix()
            if rel in seen:
                continue
            seen.add(rel)
            refs.append({
                "id": rel,
                "label": wav.stem.replace("_", " "),
                "relative_path": rel,
                "audio_url": _audio_url(wav),
            })
    return refs[:40]


def _resolve_pocket_voice(voice_ref: str | None) -> str:
    raw = (voice_ref or "").strip()
    if not raw or raw in ("alba_casual", "preset:alba_casual", POCKET_DEFAULT_VOICE):
        return POCKET_DEFAULT_VOICE
    candidate = (ROOT / raw).resolve() if not Path(raw).is_absolute() else Path(raw).resolve()
    allowed = (VOICES_DIR.resolve(), PRESET_SAMPLES_DIR.resolve(), PROJECTS_DIR.resolve())
    if not any(r in candidate.parents for r in allowed) or not candidate.is_file():
        raise HTTPException(status_code=400, detail=f"Reference voice not found or outside allowed folders: {raw}")
    return str(candidate)


def _first_sentence(text: str) -> str:
    parts = split_sentences(text)
    return parts[0] if parts else text.strip()


def _list_saved_wavs() -> list[dict]:
    items: list[dict] = []
    for base_name, base in (("voices", VOICES_DIR), ("projects", PROJECTS_DIR), ("renders", RENDERS_DIR)):
        if not base.exists():
            continue
        for wav in sorted(base.rglob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)[:40]:
            rel = wav.resolve().relative_to(ROOT.resolve()).as_posix()
            items.append({
                "scope": base_name,
                "folder": Path(rel).parent.as_posix(),
                "relative_path": rel,
                "name": wav.name,
                "size_kb": round(wav.stat().st_size / 1024, 1),
                "has_text": wav.with_suffix(".txt").is_file() or wav.with_suffix(".srt").is_file(),
                "audio_url": _audio_url(wav),
            })
    items.sort(key=lambda x: (ROOT / x["relative_path"]).stat().st_mtime, reverse=True)
    return items[:50]


def _list_raw_presets() -> dict[str, list[dict]]:
    """List Supertonic & Kokoro base presets along with existing raw audition WAV URLs."""
    supertonic_list: list[dict] = []
    base_presets = json.loads((ROOT / "config" / "base_presets.json").read_text(encoding="utf-8"))
    for preset in base_presets["supertonic-3"]:
        pid, gender = preset["id"], preset["gender"]
        raw_wav = PRESET_SAMPLES_DIR / "supertonic" / gender / f"{pid}.wav"
        supertonic_list.append({
            "id": pid,
            "gender": gender,
            "label": f"{pid} ({gender.title()})",
            "audio_url": _audio_url(raw_wav) if raw_wav.is_file() else None,
        })

    kokoro_list: list[dict] = []
    for gender in ("male", "female"):
        for wav in sorted((PRESET_SAMPLES_DIR / "kokoro" / gender).glob("*.wav")):
            kokoro_list.append({
                "id": wav.stem,
                "gender": gender,
                "label": f"{wav.stem} ({gender.title()})",
                "audio_url": _audio_url(wav),
            })
    return {"supertonic": supertonic_list, "kokoro": kokoro_list}


def _build_srt_for_wav(wav_path: Path, text: str) -> str:
    s_start, s_end, valleys = detect_speech_segments(wav_path)
    sentences = split_sentences(text)
    aligned = align_segments_to_beat(sentences, s_start, s_end, valleys)
    cues: list[dict] = []
    for seg_s, seg_e, seg_text in aligned:
        for c_s, c_e, c_text in wrap_caption_cards(seg_s, seg_e, seg_text, max_chars_per_line=42):
            if cues and c_s < cues[-1]["end"]:
                c_s = cues[-1]["end"]
            c_e = max(c_s + 0.12, c_e)
            cues.append({"index": len(cues) + 1, "start": round(c_s, 3), "end": round(c_e, 3), "text": c_text})
    return "\n\n".join(
        f"{c['index']}\n{format_srt_ts(c['start'])} --> {format_srt_ts(c['end'])}\n{c['text']}"
        for c in cues
    ) + "\n"


def _effective_language_catalog(custom_personas: dict[str, dict]) -> list[dict]:
    catalog = [{**item, "characters": list(item["characters"])} for item in BASE_LANGUAGE_CATALOG]
    lang_map = {item["code"]: item["characters"] for item in catalog}
    for cid, c in custom_personas.items():
        langs = c.get("languages") or (["id"] if c.get("engine") == "supertonic-3" else ["en-us", "en-gb"])
        for lc in langs:
            if lc in lang_map and cid not in lang_map[lc]:
                lang_map[lc].append(cid)
    return catalog


def _synthesize_with_engine(
    *,
    engine_type: str,
    text: str,
    lang: str,
    speed: float,
    pitch_ui: int,
    emphasis: str,
    formant: str,
    pause_ms: int,
    total_steps: int,
    vo: bool,
    reverb: bool,
    master: bool,
    out_path: Path,
    silence_duration: float = 0.3,
    supertonic_profile_id: str | None = None,
    supertonic_style_path: Path | None = None,
    kokoro_blend: dict[str, float] | None = None,
    pocket_voice: str | None = None,
    temperature: float = 0.3,
    eos_threshold: float = -6.0,
) -> tuple[dict, float]:
    settings = _load_ui_settings()
    target_sr = int(settings.get("sample_rate_hz", 48000))
    target_lufs = float(settings.get("target_lufs", -16.0))
    true_peak = float(settings.get("max_true_peak_dbtp", -1.1))
    pitch_st = round(float(pitch_ui) / 10.0, 2)

    if engine_type == "pocket-tts":
        import torch

        resolved_voice = _resolve_pocket_voice(pocket_voice)
        with _ENGINE_LOCK:
            model = _get_pocket_model(temperature=temperature, eos_threshold=eos_threshold)
            voice_state = model.get_state_for_audio_prompt(resolved_voice)
            paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
            sent_pause_s = max(0.0, float(silence_duration))
            clause_pause_s = min(0.18, sent_pause_s * 0.5) if sent_pause_s > 0 else 0.14
            parts = []
            for p_idx, paragraph in enumerate(paragraphs):
                sentences = split_sentences(paragraph) or [paragraph]
                for s_idx, sentence in enumerate(sentences):
                    # Split long sentences on commas/semicolons so Pocket TTS breathes naturally
                    raw_clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sentence) if c.strip()]
                    clauses: list[str] = []
                    for c in raw_clauses:
                        if clauses and (len(clauses[-1]) < 18 or len(c) < 18):
                            clauses[-1] = f"{clauses[-1]} {c}"
                        else:
                            clauses.append(c)
                    for c_idx, clause in enumerate(clauses):
                        part = model.generate_audio(voice_state, clause)
                        if part.numel() == 0:
                            raise RuntimeError(f"Pocket TTS returned empty audio for segment {p_idx + 1}.{s_idx + 1}")
                        parts.append(part)
                        if clause_pause_s > 0 and c_idx + 1 < len(clauses):
                            parts.append(torch.zeros(round(model.sample_rate * clause_pause_s)))
                    if sent_pause_s > 0 and s_idx + 1 < len(sentences):
                        parts.append(torch.zeros(round(model.sample_rate * sent_pause_s)))
                if p_idx + 1 < len(paragraphs):
                    para_pause_s = max(pause_ms / 1000.0, sent_pause_s + 0.18)
                    if para_pause_s > 0:
                        parts.append(torch.zeros(round(model.sample_rate * para_pause_s)))
            if pause_ms > 0:
                parts.append(torch.zeros(round(model.sample_rate * pause_ms / 1000.0)))
            audio = torch.cat(parts)
            mono = audio.detach().cpu().clamp(-1.0, 1.0).numpy().astype(np.float32).reshape(-1)
            sr = int(model.sample_rate)
            out_path.parent.mkdir(parents=True, exist_ok=True)

            if master or abs(pitch_st) > 1e-3 or emphasis != "natural" or vo or reverb:
                with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp_dir:
                    raw_tmp = Path(tmp_dir) / "raw.wav"
                    sf.write(str(raw_tmp), mono, sr, subtype="FLOAT")
                    export_info = postprocess_raka_wav(
                        raw_tmp,
                        out_path,
                        target_lufs=target_lufs,
                        true_peak_dbtp=true_peak,
                        target_sr=target_sr if master else sr,
                        pitch_semitones=pitch_st,
                        formant=formant,
                        emphasis=emphasis,
                        mood="normal",
                        vo=vo,
                        reverb=reverb,
                    )
            else:
                sf.write(str(out_path), mono, sr, subtype="PCM_16")
                export_info = {"method": "pocket_raw", "sample_rate_hz": sr, "channels": 1, "bit_depth": 16}
        return export_info, round(len(mono) / sr, 3)

    if engine_type == "supertonic-3":
        with _ENGINE_LOCK:
            engine = _get_raka_engine()
            if supertonic_style_path is not None:
                style = engine.tts.get_voice_style_from_path(supertonic_style_path)
            else:
                style = engine.get_profile_style(supertonic_profile_id or "NV-V01")

            wav, _dur = engine.tts.synthesize(
                text=text,
                voice_style=style,
                total_steps=int(total_steps),
                speed=float(speed),
                silence_duration=max(0.0, float(silence_duration)),
                lang=lang or "id",
            )
            mono = np.asarray(wav, dtype=np.float32).reshape(-1)
            if pause_ms > 0:
                silence = np.zeros(round(engine.sample_rate * pause_ms / 1000.0), dtype=np.float32)
                mono = np.concatenate([mono, silence])

            out_path.parent.mkdir(parents=True, exist_ok=True)
            if master or abs(pitch_st) > 1e-3 or emphasis != "natural" or vo or reverb:
                with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp_dir:
                    raw_tmp = Path(tmp_dir) / "raw.wav"
                    sf.write(str(raw_tmp), mono, engine.sample_rate, subtype="FLOAT")
                    export_info = postprocess_raka_wav(
                        raw_tmp,
                        out_path,
                        target_lufs=target_lufs,
                        true_peak_dbtp=true_peak,
                        target_sr=target_sr if master else engine.sample_rate,
                        pitch_semitones=pitch_st,
                        formant=formant,
                        emphasis=emphasis,
                        mood="normal",
                        vo=vo,
                        reverb=reverb,
                    )
            else:
                sf.write(str(out_path), mono, engine.sample_rate, subtype="PCM_16")
                export_info = {"method": "supertonic_raw", "sample_rate_hz": engine.sample_rate, "channels": 1, "bit_depth": 16}
        return export_info, round(len(mono) / engine.sample_rate, 3)

    # kokoro-onnx
    if not kokoro_blend:
        raise HTTPException(status_code=400, detail="Kokoro blend weights cannot be empty.")
    spoken_text = kokoro_to_phonetic(text, KOKORO_DICT_PATH)
    with _ENGINE_LOCK:
        kokoro = _get_kokoro()
        voice = kokoro_blend_voices(kokoro, kokoro_blend)
        samples, sr = kokoro.create(spoken_text, voice=voice, speed=float(speed), lang=lang)
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        if pause_ms > 0:
            silence = np.zeros(round(sr * pause_ms / 1000.0), dtype=np.float32)
            mono = np.concatenate([mono, silence])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        if master or abs(pitch_st) > 1e-3 or emphasis != "natural" or vo or reverb:
            with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp_dir:
                raw_tmp = Path(tmp_dir) / "raw.wav"
                sf.write(str(raw_tmp), mono, sr, subtype="FLOAT")
                export_info = postprocess_raka_wav(
                    raw_tmp,
                    out_path,
                    target_lufs=target_lufs,
                    true_peak_dbtp=true_peak,
                    target_sr=target_sr if master else sr,
                    pitch_semitones=pitch_st,
                    formant=formant,
                    emphasis=emphasis,
                    mood="normal",
                    vo=vo,
                    reverb=reverb,
                )
        else:
            sf.write(str(out_path), mono, sr, subtype="PCM_16")
            export_info = {"method": "kokoro_raw", "sample_rate_hz": sr, "channels": 1, "bit_depth": 16}
    return export_info, round(len(mono) / sr, 3)


class SynthesizeReq(BaseModel):
    text: str
    lang: str = "id"
    character: str = "raka"
    profile: str = "NV-V01"
    # Model-first Playground fields (optional; when engine is set, overrides character routing)
    engine: str | None = None  # "pocket-tts" | "supertonic-3" | "kokoro-onnx"
    source_type: str = "preset"  # "preset" | "blend" | "clone" | "profile"
    preset_id: str = ""
    blend: dict[str, float] = Field(default_factory=dict)
    reference_voice: str = ""
    temperature: float = 0.3
    eos_threshold: float = -6.0
    pitch_ui: int = 0
    speed: float = 1.0
    emphasis: str = "natural"
    formant: str = "preserved"
    pause_ms: int = 400
    total_steps: int = 8
    silence_duration: float = 0.3
    vo: bool = False
    reverb: bool = False
    master: bool = True
    save_dir: str = ""
    filename: str = ""
    mode: str = "preview"  # "preview" | "preview_quick" | "save"


class SavePreviewReq(BaseModel):
    preview_path: str
    text: str = ""
    character: str = "raka"
    save_dir: str = ""
    filename: str = ""


class PersonaCreateReq(BaseModel):
    name: str
    role: str = "Voice Profile"
    engine: str = "supertonic-3"  # "pocket-tts" | "supertonic-3" | "kokoro-onnx"
    lang: str = "id"
    source_type: str = "blend"  # "preset" | "blend" | "clone"
    preset_id: str = ""
    blend: dict[str, float] = Field(default_factory=dict)
    reference_voice: str = ""
    temperature: float = 0.3
    eos_threshold: float = -6.0
    speed: float = 1.0
    pitch_ui: int = 0
    emphasis: str = "natural"
    formant: str = "preserved"
    pause_ms: int = 400
    total_steps: int = 8
    silence_duration: float = 0.3
    vo: bool = False
    reverb: bool = False
    master: bool = True
    sample_text: str = ""
    preview_only: bool = False


class SettingsUpdateReq(BaseModel):
    sample_rate_hz: int = 48000
    bit_depth: int = 24
    target_lufs: float = -16.0
    max_true_peak_dbtp: float = -1.1
    default_export_format: str = "wav_master"
    default_save_root: str = "voices"
    cpu_threads: int = 4


@app.get("/", response_class=HTMLResponse)
@app.get("/playground", response_class=HTMLResponse)
@app.get("/library", response_class=HTMLResponse)
@app.get("/configuration", response_class=HTMLResponse)
@app.get("/documentation", response_class=HTMLResponse)
@app.get("/help", response_class=HTMLResponse)
@app.get("/about", response_class=HTMLResponse)
@app.get("/feedback", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/api/config")
def get_config() -> dict:
    raka_cfg = json.loads(RAKA_CFG_PATH.read_text(encoding="utf-8"))
    custom_personas = _load_custom_personas()
    languages = _effective_language_catalog(custom_personas)
    settings = _load_ui_settings()

    characters: dict[str, dict] = {
        "raka": {
            "id": "raka",
            "name": "Raka",
            "engine": "supertonic-3",
            "languages": ["id"],
            "default_profile": "NV-V01",
            "default_save_dir": f"{settings['default_save_root']}/raka",
            "sample_text": (
                "Tanpa kita sadari, setiap detik kita bergerak bersama Bumi dengan kecepatan "
                "lebih dari seribu enam ratus kilometer per jam. Namun jika rotasi itu berhenti, "
                "segalanya akan berubah dalam sekejap."
            ),
            "profiles": raka_cfg["profiles"],
            "is_custom": False,
        },
    }
    if not raka_cfg["profiles"]:
        characters.pop("raka")

    en_sample = (
        "At two in the morning, the archive corridor fell completely silent. "
        "Yet behind the locked mahogany door, someone—or something—kept turning the pages."
    )

    def _delivery_styles(role_name: str, base_speed: float, base_pitch: int = 0, base_emph: str = "natural", base_pause: int = 0, base_steps: int = 8, base_silence: float = 0.3) -> dict:
        return {
            "signature": {
                "name": role_name,
                "speed": base_speed,
                "pitch_ui": base_pitch,
                "emphasis": base_emph,
                "vo": False,
                "reverb": False,
                "pause_ms": base_pause,
                "total_steps": base_steps,
                "silence_duration": base_silence,
            },
            "natural": {
                "name": "Natural",
                "speed": base_speed,
                "pitch_ui": 0,
                "emphasis": "natural",
                "vo": False,
                "reverb": False,
                "pause_ms": base_pause,
                "total_steps": base_steps,
                "silence_duration": base_silence,
            },
            "documentary": {
                "name": "Documentary",
                "speed": round(max(0.82, base_speed - 0.02), 2),
                "pitch_ui": -4,
                "emphasis": "medium",
                "vo": True,
                "reverb": False,
                "pause_ms": base_pause,
                "total_steps": base_steps,
                "silence_duration": base_silence,
            },
            "mystery": {
                "name": "Mystery",
                "speed": round(max(0.80, base_speed - 0.04), 2),
                "pitch_ui": -10,
                "emphasis": "soft",
                "vo": True,
                "reverb": False,
                "pause_ms": base_pause,
                "total_steps": base_steps,
                "silence_duration": base_silence,
            },
            "whisper": {
                "name": "Whisper",
                "speed": round(max(0.78, base_speed - 0.06), 2),
                "pitch_ui": -15,
                "emphasis": "soft",
                "vo": True,
                "reverb": True,
                "pause_ms": base_pause,
                "total_steps": base_steps,
                "silence_duration": base_silence,
            },
        }

    for kid, kcfg in KOKORO_PERSONAS.items():
        display = kcfg.get("name", kid.replace("_", " ").title())
        role = kcfg.get("role", "Narrator").replace("The ", "")
        emph = "soft" if kid == "selena_blackwood" else "natural"
        characters[kid] = {
            "id": kid,
            "name": display,
            "engine": "kokoro-onnx",
            "languages": ["en-us", "en-gb"],
            "default_profile": "signature",
            "default_save_dir": f"{settings['default_save_root']}/{kid}",
            "sample_text": en_sample,
            "profiles": _delivery_styles(role, kcfg["speed"], 0, emph, 0, 8),
            "is_custom": False,
        }

    for cid, ccfg in custom_personas.items():
        is_st = ccfg.get("engine") == "supertonic-3"
        is_pocket = ccfg.get("engine") == "pocket-tts"
        langs = ccfg.get("languages") or (["id"] if (is_st or is_pocket) else ["en-us", "en-gb"])
        characters[cid] = {
            "id": cid,
            "name": ccfg["name"],
            "role": ccfg.get("role", "Voice Profile"),
            "engine": ccfg["engine"],
            "languages": langs,
            "default_profile": "signature",
            "default_save_dir": f"{settings['default_save_root']}/{cid}",
            "sample_text": ccfg.get("sample_text") or (
                "Halo, ini suara voice profile yang siap digunakan." if (is_st or is_pocket) else en_sample
            ),
            "profiles": _delivery_styles(
                ccfg.get("role", "Signature"),
                ccfg.get("speed", 1.0),
                ccfg.get("pitch_ui", 0),
                ccfg.get("emphasis", "natural"),
                ccfg.get("pause_ms", 0 if is_pocket else (400 if is_st else 0)),
                ccfg.get("total_steps", 8),
                ccfg.get("silence_duration", 0.3),
            ),
            "blend": ccfg.get("blend", {}),
            "source_type": ccfg.get("source_type", "blend"),
            "preset_id": ccfg.get("preset_id", ""),
            "reference_voice": ccfg.get("reference_voice", ""),
            "temperature": ccfg.get("temperature", 0.3),
            "eos_threshold": ccfg.get("eos_threshold", -6.0),
            "vo": ccfg.get("vo", False),
            "reverb": ccfg.get("reverb", False),
            "master": ccfg.get("master", True),
            "is_custom": True,
        }

    raw_presets = _list_raw_presets()
    pocket_refs = _list_pocket_references()
    raka_presets = [
        {
            "id": pid,
            "name": f"Raka {p.get('name', pid)}",
            "description": p.get("description", ""),
            "kind": "style",
            "speed": p.get("speed", 1.0),
            "pause_ms": p.get("pause_ms", 400),
            "total_steps": p.get("total_steps", 8),
        }
        for pid, p in raka_cfg.get("profiles", {}).items()
    ]
    st_raw_presets = [
        {"id": item["id"], "name": item["label"], "gender": item["gender"], "kind": "raw", "audio_url": item["audio_url"]}
        for item in raw_presets["supertonic"]
    ]
    kokoro_persona_presets = [
        {
            "id": kid,
            "name": kcfg["name"],
            "kind": "persona",
            "blend": kcfg["blend"],
            "speed": kcfg.get("speed", 1.0),
        }
        for kid, kcfg in KOKORO_PERSONAS.items()
    ]
    curated_profiles = [
        {
            "id": item["id"],
            "name": item["name"],
            "engine": "supertonic-3",
            "source_type": "preset",
            "preset_id": item["id"],
            "blend": raka_cfg["profiles"][item["id"]]["blend"],
            "speed": item["speed"],
            "pause_ms": item["pause_ms"],
            "total_steps": item["total_steps"],
        }
        for item in raka_presets
    ]
    curated_profiles += [
        {
            "id": item["id"],
            "name": item["name"],
            "engine": "kokoro-onnx",
            "source_type": "preset",
            "preset_id": item["id"],
            "blend": item["blend"],
            "speed": item["speed"],
            "pause_ms": 0,
        }
        for item in kokoro_persona_presets
    ]
    kokoro_raw_presets = [
        {"id": item["id"], "name": item["label"], "gender": item["gender"], "kind": "raw", "audio_url": item["audio_url"]}
        for item in raw_presets["kokoro"]
    ]
    supertonic_assets = (
        "onnx/duration_predictor.onnx", "onnx/text_encoder.onnx",
        "onnx/vector_estimator.onnx", "onnx/vocoder.onnx",
        "onnx/tts.json", "onnx/unicode_indexer.json",
        *(f"voice_styles/{voice}.json" for voice in ("M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5")),
    )
    supertonic_ready = all(
        (asset := ROOT / "models" / rel).is_file() and asset.stat().st_size > 0
        for rel in supertonic_assets
    )
    kokoro_ready = all(
        asset.is_file() and asset.stat().st_size > 0
        for asset in (KOKORO_MODEL, KOKORO_VOICES)
    )
    models_catalog = [
        {
            "id": "pocket-tts",
            "available": True,
            "name": "Pocket TTS",
            "badge": "CPU · Clone",
            "description": "Local CPU Indonesian TTS with Kyutai preset or zero-shot voice cloning from WAV.",
            "languages": POCKET_LANGUAGES,
            "supports_blend": False,
            "supports_clone": True,
            "presets": [
                {
                    "id": "alba_casual",
                    "name": "Alba Casual (Kyutai Preset)",
                    "kind": "preset",
                    "voice": POCKET_DEFAULT_VOICE,
                },
            ],
            "defaults": {
                "temperature": 0.3,
                "eos_threshold": -6.0,
                "silence_duration": 0.38,
                "pause_ms": 200,
                "speed": 1.0,
                "pitch_ui": 0,
                "emphasis": "natural",
                "formant": "preserved",
                "vo": False,
                "reverb": False,
                "master": True,
            },
            "params": ["temperature", "eos_threshold", "pause_ms", "pitch", "emphasis", "formant", "vo", "reverb", "master"],
        },
        {
            "id": "supertonic-3",
            "available": supertonic_ready,
            "name": "Supertonic 3",
            "badge": "Multilingual · Neural Blend",
            "description": "Fast ONNX multilingual model (31 languages) with M1–M5 & F1–F5 presets and blending.",
            "languages": SUPERTONIC_LANGUAGES,
            "supports_blend": True,
            "supports_clone": False,
            "presets": st_raw_presets,
            "defaults": {
                "speed": 1.0,
                "total_steps": 8,
                "silence_duration": 0.3,
                "pause_ms": 400,
                "pitch_ui": 0,
                "emphasis": "natural",
                "formant": "preserved",
                "vo": False,
                "reverb": False,
                "master": True,
            },
            "params": ["speed", "total_steps", "silence_duration", "pause_ms", "pitch", "emphasis", "formant", "vo", "reverb", "master"],
        },
        {
            "id": "kokoro-onnx",
            "available": kokoro_ready,
            "name": "Kokoro ONNX",
            "badge": "Multilingual · 54 Voices",
            "description": "Neural ONNX model with US/UK & multilingual phonemizer support and voice blending.",
            "languages": KOKORO_LANGUAGES,
            "supports_blend": True,
            "supports_clone": False,
            "presets": kokoro_raw_presets,
            "defaults": {
                "speed": 1.0,
                "silence_duration": 0.3,
                "pause_ms": 0,
                "pitch_ui": 0,
                "emphasis": "natural",
                "formant": "preserved",
                "vo": False,
                "reverb": False,
                "master": True,
            },
            "params": ["speed", "silence_duration", "pause_ms", "pitch", "emphasis", "formant", "vo", "reverb", "master"],
        },
    ]

    return {
        "models": models_catalog,
        "pocket_references": pocket_refs,
        "voice_profiles": list(custom_personas.values()),
        "curated_profiles": curated_profiles,
        "languages": languages,
        "characters": characters,
        "custom_personas": list(custom_personas.values()),
        "raw_presets": raw_presets,
        "sample_texts": {
            "id": (
                "Selamat datang di KataSuara. Studio suara lokal berbasis CPU yang membantu Anda "
                "menghasilkan narasi jernih, ekspresif, dan siap produksi dalam hitungan detik. "
                "Putar pratinjau suara sekarang sebelum menyimpan atau mengunduh audio Anda."
            ),
            "en": (
                "Welcome to KataSuara. A local CPU-powered voice studio built to craft clear, expressive, "
                "studio-grade narration in seconds. Preview this voice right in your browser before saving "
                "or exporting your audio."
            ),
            "en-us": (
                "Welcome to KataSuara. A local CPU-powered voice studio built to craft clear, expressive, "
                "studio-grade narration in seconds. Preview this voice right in your browser before saving "
                "or exporting your audio."
            ),
            "en-gb": (
                "Welcome to KataSuara. A local voice studio designed to produce crisp, natural, "
                "broadcast-ready narration directly from your workstation. Preview this voice now before "
                "saving or exporting your audio."
            ),
            "ko": (
                "카타수아라에 오신 것을 환영합니다. 로컬 CPU 환경에서 자연스럽고 또렷한 내레이션을 "
                "빠르게 제작할 수 있는 음성 스튜디오입니다. 저장하거나 다운로드하기 전에 미리 들어보세요."
            ),
            "ja": (
                "カタスアラへようこそ。ローカルのCPU環境で、自然でクリアなナレーションを数秒で作成できる"
                "音声スタジオです。保存やダウンロードの前に、まずはプレビューで声のトーンを確認してみましょう。"
            ),
            "ar": (
                "مرحباً بك في كاتا سوارا. استوديو صوتي محلي يعمل على المعالج لإنتاج تعليق صوتي واضح ومعبّر "
                "خلال ثوانٍ. استمع إلى المعاينة أولاً قبل حفظ الصوت أو تنزيله."
            ),
            "de": (
                "Willkommen bei KataSuara. Ein lokales, CPU-basiertes Sprachstudio für klare, natürliche "
                "und produktionsreife Vertonungen in wenigen Sekunden. Hören Sie sich zuerst die Vorschau an."
            ),
            "es": (
                "Bienvenido a KataSuara. Un estudio de voz local basado en CPU diseñado para crear "
                "narraciones claras y expresivas en segundos. Escucha una vista previa antes de guardar tu audio."
            ),
            "fr": (
                "Bienvenue sur KataSuara. Un studio vocal local sur CPU conçu pour créer des narrations "
                "claires, naturelles et prêtes pour la production en quelques secondes. Écoutez l'aperçu avant d'enregistrer."
            ),
            "fr-fr": (
                "Bienvenue sur KataSuara. Un studio vocal local sur CPU conçu pour créer des narrations "
                "claires, naturelles et prêtes pour la production en quelques secondes. Écoutez l'aperçu avant d'enregistrer."
            ),
            "hi": (
                "काटासुआरा में आपका स्वागत है। यह एक लोकल सीपीयू आधारित वॉइस स्टूडियो है जो कुछ ही सेकंड में "
                "स्पष्ट और स्वाभाविक नैरेशन तैयार करता है। सेव या डाउनलोड करने से पहले प्रीव्यू सुनें।"
            ),
            "it": (
                "Benvenuto su KataSuara. Uno studio vocale locale basato su CPU pensato per creare narrazioni "
                "chiare, naturali e pronte per la produzione in pochi secondi. Ascolta l'anteprima prima di salvare."
            ),
            "nl": (
                "Welkom bij KataSuara. Een lokale CPU-spraakstudio waarmee je binnen enkele seconden heldere "
                "en natuurlijke voice-overs maakt. Luister eerst naar het voorbeeld voordat je het bestand opslaat."
            ),
            "pt": (
                "Bem-vindo ao KataSuara. Um estúdio de voz local baseado em CPU criado para produzir narrações "
                "claras e expressivas em segundos. Ouça a prévia antes de salvar ou baixar o áudio."
            ),
            "pt-br": (
                "Bem-vindo ao KataSuara. Um estúdio de voz local baseado em CPU feito para criar narrações "
                "claras, naturais e prontas para produção em segundos. Ouça a prévia antes de salvar ou baixar."
            ),
            "ru": (
                "Добро пожаловать в KataSuara. Локальная голосовая студия на базе процессора для создания "
                "чистой и выразительной озвучки за секунды. Прослушайте предпросмотр перед сохранением файла."
            ),
            "tr": (
                "KataSuara'ya hoş geldiniz. Saniyeler içinde net, doğal ve yayına hazır seslendirmeler "
                "üretmek için tasarlanmış yerel bir CPU ses stüdyosu. Kaydetmeden önce önizlemeyi dinleyin."
            ),
            "vi": (
                "Chào mừng bạn đến với KataSuara. Phòng thu giọng nói cục bộ chạy trên CPU giúp tạo lời thoại "
                "rõ ràng, tự nhiên chỉ trong vài giây. Hãy nghe bản xem trước trước khi lưu hoặc tải xuống."
            ),
            "bg": (
                "Добре дошли в KataSuara. Локално гласово студио на процесор, създадено за ясни и естествени "
                "озвучавания за секунди. Чуйте прегледа, преди да запазите или изтеглите аудиото."
            ),
            "cs": (
                "Vítejte v KataSuara. Lokální hlasové studio na CPU pro tvorbu čistého a přirozeného komentáře "
                "během několika sekund. Před uložením nebo stažením si nejprve poslechněte náhled."
            ),
            "da": (
                "Velkommen til KataSuara. Et lokalt CPU-baseret stemmestudie til klar og naturlig indtaling "
                "på få sekunder. Lyt til forhåndsvisningen, før du gemmer eller downloader lyden."
            ),
            "el": (
                "Καλώς ήρθατε στο KataSuara. Ένα τοπικό στούντιο φωνής σε CPU για καθαρή και φυσική αφήγηση "
                "μέσα σε λίγα δευτερόλεπτα. Ακούστε πρώτα την προεπισκόπηση πριν αποθηκεύσετε το αρχείο."
            ),
            "et": (
                "Tere tulemast KataSuarasse. Kohalik CPU-põhine häälestuudio selge ja loomuliku pealelugemise "
                "loomiseks sekunditega. Kuula eelvaadet enne heli salvestamist või allalaadimist."
            ),
            "fi": (
                "Tervetuloa KataSuaraan. Paikallinen CPU-pohjainen äänistudio selkeän ja luonnollisen kerronnan "
                "tuottamiseen sekunneissa. Kuuntele esikatselu ennen äänen tallentamista tai lataamista."
            ),
            "hr": (
                "Dobrodošli u KataSuaru. Lokalni CPU glasovni studio za izradu jasne i prirodne naracije "
                "u nekoliko sekundi. Poslušajte pretpregled prije spremanja ili preuzimanja zvuka."
            ),
            "hu": (
                "Üdvözöljük a KataSuarában. Helyi, CPU-alapú hangstúdió tiszta és természetes narrációk "
                "gyors elkészítéséhez. Mentés vagy letöltés előtt hallgassa meg az előnézetet."
            ),
            "lt": (
                "Sveiki atvykę į KataSuara. Vietinė CPU pagrįsta balso studija, leidžianti per kelias sekundes "
                "sukurti aiškų ir natūralų įgarsinimą. Prieš išsaugodami pirmiausia perklausykite peržiūrą."
            ),
            "lv": (
                "Laipni lūdzam KataSuara. Vietējā CPU balss studija skaidrai un dabiskai ierunāšanai dažu "
                "sekunžu laikā. Pirms saglabāšanas vai lejupielādes noklausieties priekšskatījumu."
            ),
            "pl": (
                "Witamy w KataSuara. Lokalne studio głosowe oparte na CPU do tworzenia czystej i naturalnej "
                "narracji w kilka sekund. Posłuchaj podglądu przed zapisaniem lub pobraniem pliku audio."
            ),
            "ro": (
                "Bine ai venit la KataSuara. Un studio vocal local pe CPU creat pentru a genera narațiuni "
                "clare și naturale în câteva secunde. Ascultă previzualizarea înainte de a salva audio."
            ),
            "sk": (
                "Vitajte v KataSuara. Lokálne hlasové štúdio na CPU na tvorbu čistého a prirodzeného komentára "
                "za pár sekúnd. Pred uložením alebo stiahnutím si najprv vypočujte ukážku."
            ),
            "sl": (
                "Dobrodošli v KataSuara. Lokalni CPU glasovni studio za ustvarjanje jasne in naravne naracije "
                "v nekaj sekundah. Pred shranjevanjem ali prenosom najprej poslušajte predogled."
            ),
            "sv": (
                "Välkommen till KataSuara. En lokal CPU-baserad röststudio för tydlig och naturlig berättarröst "
                "på några sekunder. Lyssna på förhandsvisningen innan du sparar eller laddar ner ljudet."
            ),
            "uk": (
                "Ласкаво просимо до KataSuara. Локальна голосова студія на базі процесора для створення "
                "чистої та природної озвучки за лічені секунди. Прослухайте попередній перегляд перед збереженням."
            ),
        },
        "export_formats": [{"id": k, "label": v["label"], "ext": v["ext"]} for k, v in EXPORT_FORMATS.items()],
        "settings": settings,
        "folders": _list_workspace_folders(),
        "recent_files": _list_saved_wavs(),
    }


class FolderCreateReq(BaseModel):
    parent_path: str = "projects"
    folder_name: str


@app.get("/api/folders")
def get_folders(path: str = Query("projects")) -> dict:
    return {**_list_project_tree(path), "folders": _list_workspace_folders()}


@app.post("/api/folders")
def create_folder(req: FolderCreateReq) -> dict:
    parent = _resolve_projects_subpath(req.parent_path)
    if not parent.is_dir():
        parent.mkdir(parents=True, exist_ok=True)
    raw_parts = re.split(r"[\\/]+", (req.folder_name or "").strip())
    clean_parts = [_sanitize_stem(p, "") for p in raw_parts]
    clean_parts = [p for p in clean_parts if p and p not in (".", "..")]
    if not clean_parts:
        clean_parts = ["new_folder"]
    new_dir = parent.joinpath(*clean_parts).resolve()
    proj_root = PROJECTS_DIR.resolve()
    if proj_root not in new_dir.parents:
        raise HTTPException(status_code=400, detail="Invalid folder name.")
    new_dir.mkdir(parents=True, exist_ok=True)
    tree = _list_project_tree(parent.relative_to(ROOT.resolve()).as_posix())
    return {
        **tree,
        "created_path": new_dir.relative_to(ROOT.resolve()).as_posix(),
        "folders": _list_workspace_folders(),
    }


@app.post("/api/pocket/upload-reference")
async def api_upload_pocket_reference(file: UploadFile = File(...)) -> dict:
    """Upload an authorized reference audio file into voices/references/ for Pocket TTS cloning."""
    raw_name = Path(file.filename or "reference.wav").stem
    ext = Path(file.filename or "reference.wav").suffix.lower()
    if ext not in (".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm"):
        raise HTTPException(status_code=400, detail="Unsupported audio format. Use WAV, MP3, M4A, FLAC, OGG, OPUS, or WEBM.")
    stem = _sanitize_stem(raw_name, f"ref_{uuid.uuid4().hex[:6]}")
    POCKET_REFS_DIR.mkdir(parents=True, exist_ok=True)
    target_wav = POCKET_REFS_DIR / f"{stem}.wav"
    if target_wav.exists():
        target_wav = POCKET_REFS_DIR / f"{stem}_{uuid.uuid4().hex[:4]}.wav"

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if ext == ".wav":
        target_wav.write_bytes(data)
        try:
            info = sf.info(str(target_wav))
            if info.frames <= 0:
                raise ValueError("Empty WAV")
        except Exception as exc:
            target_wav.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid WAV file: {exc}") from exc
    else:
        with tempfile.TemporaryDirectory(dir=POCKET_REFS_DIR) as tmp_dir:
            raw_tmp = Path(tmp_dir) / f"upload{ext}"
            raw_tmp.write_bytes(data)
            proc = subprocess.run(
                ["ffmpeg", "-y", "-i", str(raw_tmp), "-ac", "1", "-ar", "24000", str(target_wav)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not target_wav.is_file():
                raise HTTPException(status_code=400, detail="Failed to convert uploaded audio to WAV via FFmpeg.")

    rel = target_wav.resolve().relative_to(ROOT.resolve()).as_posix()
    return {
        "relative_path": rel,
        "label": target_wav.stem.replace("_", " "),
        "audio_url": _audio_url(target_wav),
        "pocket_references": _list_pocket_references(),
    }


def _resolve_supertonic_preset_style(preset_id: str, tmp_dir: Path) -> tuple[str | None, Path | None, bool]:
    """Return (profile_id, style_path, should_unlink) for a Supertonic preset."""
    if preset_id.startswith("NV-"):
        return preset_id, None, False
    tmp_style = tmp_dir / f"preset_{_slugify_id(preset_id)}_{uuid.uuid4().hex[:6]}.json"
    blend_voice_styles({preset_id: 1.0}, tmp_style, persona=preset_id, profile_id=preset_id)
    return None, tmp_style, True


@app.post("/api/synthesize")
def api_synthesize(req: SynthesizeReq) -> dict:
    raw_text = (req.text or "").strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Script text cannot be empty.")

    custom_personas = _load_custom_personas()
    is_preview = req.mode in ("preview", "preview_quick")
    eff_text = _first_sentence(raw_text) if req.mode == "preview_quick" else raw_text
    if not is_preview and not (req.filename or "").strip():
        raise HTTPException(status_code=400, detail="Filename is required when saving.")

    ts = time.strftime("%Y%m%d_%H%M%S")
    label_id = req.engine or req.character
    style_slug = _slugify_id(req.preset_id or req.profile or req.source_type)
    stem = _sanitize_stem(Path(req.filename).stem, f"{label_id}_{style_slug}_{ts}")

    if is_preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        _prune_cache_dir(PREVIEW_DIR, keep=20)
        out_path = PREVIEW_DIR / f"preview_{_slugify_id(label_id)}_{uuid.uuid4().hex[:8]}.wav"
    else:
        target_dir = _resolve_save_dir(req.save_dir, f"projects/{_slugify_id(label_id)}")
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{stem}.wav"

    t0 = time.perf_counter()
    if req.engine:
        if req.engine == "pocket-tts":
            voice_arg = req.reference_voice if req.source_type == "clone" else (req.preset_id or "alba_casual")
            if req.source_type == "profile" and req.character in custom_personas:
                ccfg = custom_personas[req.character]
                voice_arg = ccfg.get("reference_voice") or ccfg.get("preset_id") or "alba_casual"
            export_info, dur = _synthesize_with_engine(
                engine_type="pocket-tts",
                text=eff_text,
                lang="id",
                speed=req.speed,
                pitch_ui=req.pitch_ui,
                emphasis=req.emphasis,
                formant=req.formant,
                pause_ms=req.pause_ms,
                total_steps=req.total_steps,
                vo=req.vo,
                reverb=req.reverb,
                master=req.master,
                out_path=out_path,
                silence_duration=req.silence_duration,
                pocket_voice=voice_arg,
                temperature=req.temperature,
                eos_threshold=req.eos_threshold,
            )
        elif req.engine == "supertonic-3":
            tmp_style_to_clean: Path | None = None
            try:
                sup_pid: str | None = None
                sup_style: Path | None = None
                if req.source_type == "profile" and req.character in custom_personas:
                    ccfg = custom_personas[req.character]
                    if ccfg.get("style_file"):
                        sup_style = ROOT / ccfg["style_file"]
                    elif ccfg.get("preset_id"):
                        sup_pid, sup_style, clean = _resolve_supertonic_preset_style(ccfg["preset_id"], PREVIEW_DIR)
                        if clean:
                            tmp_style_to_clean = sup_style
                elif req.source_type == "blend":
                    clean_blend = {k: float(v) for k, v in req.blend.items() if float(v) > 0}
                    if not clean_blend:
                        raise HTTPException(status_code=400, detail="Select at least one base voice for blending.")
                    total_w = sum(clean_blend.values())
                    norm_blend = {k: round(v / total_w, 4) for k, v in clean_blend.items()}
                    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
                    tmp_style_to_clean = PREVIEW_DIR / f"blend_{uuid.uuid4().hex[:8]}.json"
                    blend_voice_styles(norm_blend, tmp_style_to_clean, persona="Playground Blend", profile_id="blend")
                    sup_style = tmp_style_to_clean
                else:
                    preset = req.preset_id or "NV-V01"
                    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
                    sup_pid, sup_style, clean = _resolve_supertonic_preset_style(preset, PREVIEW_DIR)
                    if clean:
                        tmp_style_to_clean = sup_style

                export_info, dur = _synthesize_with_engine(
                    engine_type="supertonic-3",
                    text=eff_text,
                    lang=req.lang or "id",
                    speed=req.speed,
                    pitch_ui=req.pitch_ui,
                    emphasis=req.emphasis,
                    formant=req.formant,
                    pause_ms=req.pause_ms,
                    total_steps=req.total_steps,
                    vo=req.vo,
                    reverb=req.reverb,
                    master=req.master,
                    out_path=out_path,
                    silence_duration=req.silence_duration,
                    supertonic_profile_id=sup_pid,
                    supertonic_style_path=sup_style,
                )
            finally:
                if tmp_style_to_clean is not None:
                    tmp_style_to_clean.unlink(missing_ok=True)
        elif req.engine == "kokoro-onnx":
            if req.source_type == "profile" and req.character in custom_personas:
                k_blend = custom_personas[req.character].get("blend") or {}
            elif req.source_type == "blend":
                clean_blend = {k: float(v) for k, v in req.blend.items() if float(v) > 0}
                if not clean_blend:
                    raise HTTPException(status_code=400, detail="Select at least one base voice for blending.")
                total_w = sum(clean_blend.values())
                k_blend = {k: round(v / total_w, 4) for k, v in clean_blend.items()}
            else:
                preset = req.preset_id or "alistair_vance"
                k_blend = KOKORO_PERSONAS[preset]["blend"] if preset in KOKORO_PERSONAS else {preset: 1.0}
            export_info, dur = _synthesize_with_engine(
                engine_type="kokoro-onnx",
                text=eff_text,
                lang=req.lang or "en-us",
                speed=req.speed,
                pitch_ui=req.pitch_ui,
                emphasis=req.emphasis,
                formant=req.formant,
                pause_ms=req.pause_ms,
                total_steps=req.total_steps,
                vo=req.vo,
                reverb=req.reverb,
                master=req.master,
                out_path=out_path,
                kokoro_blend=k_blend,
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported model engine: {req.engine}")
    else:
        valid_langs = {item["code"]: item["characters"] for item in _effective_language_catalog(custom_personas)}
        if req.lang not in valid_langs:
            raise HTTPException(status_code=400, detail=f"Unsupported language: {req.lang}")
        if req.character not in valid_langs[req.lang]:
            raise HTTPException(status_code=400, detail=f"Voice '{req.character}' is not configured for '{req.lang}'.")

        if req.character == "raka":
            export_info, dur = _synthesize_with_engine(
                engine_type="supertonic-3",
                text=eff_text,
                lang="id",
                speed=req.speed,
                pitch_ui=req.pitch_ui,
                emphasis=req.emphasis,
                formant=req.formant,
                pause_ms=req.pause_ms,
                total_steps=req.total_steps,
                vo=req.vo,
                reverb=req.reverb,
                master=req.master,
                out_path=out_path,
                silence_duration=req.silence_duration,
                supertonic_profile_id=req.profile,
            )
        elif req.character in KOKORO_PERSONAS:
            export_info, dur = _synthesize_with_engine(
                engine_type="kokoro-onnx",
                text=eff_text,
                lang=req.lang,
                speed=req.speed,
                pitch_ui=req.pitch_ui,
                emphasis=req.emphasis,
                formant=req.formant,
                pause_ms=req.pause_ms,
                total_steps=req.total_steps,
                vo=req.vo,
                reverb=req.reverb,
                master=req.master,
                out_path=out_path,
                kokoro_blend=KOKORO_PERSONAS[req.character]["blend"],
            )
        elif req.character in custom_personas:
            ccfg = custom_personas[req.character]
            if ccfg["engine"] == "pocket-tts":
                export_info, dur = _synthesize_with_engine(
                    engine_type="pocket-tts",
                    text=eff_text,
                    lang="id",
                    speed=req.speed,
                    pitch_ui=req.pitch_ui,
                    emphasis=req.emphasis,
                    formant=req.formant,
                    pause_ms=req.pause_ms,
                    total_steps=req.total_steps,
                    vo=req.vo,
                    reverb=req.reverb,
                    master=req.master,
                    out_path=out_path,
                    pocket_voice=ccfg.get("reference_voice") or ccfg.get("preset_id") or "alba_casual",
                    temperature=float(ccfg.get("temperature", req.temperature)),
                    eos_threshold=float(ccfg.get("eos_threshold", req.eos_threshold)),
                )
            elif ccfg["engine"] == "supertonic-3":
                style_path = ROOT / ccfg["style_file"]
                export_info, dur = _synthesize_with_engine(
                    engine_type="supertonic-3",
                    text=eff_text,
                    lang=req.lang or "id",
                    speed=req.speed,
                    pitch_ui=req.pitch_ui,
                    emphasis=req.emphasis,
                    formant=req.formant,
                    pause_ms=req.pause_ms,
                    total_steps=req.total_steps,
                    vo=req.vo,
                    reverb=req.reverb,
                    master=req.master,
                    out_path=out_path,
                    silence_duration=req.silence_duration,
                    supertonic_style_path=style_path,
                )
            else:
                export_info, dur = _synthesize_with_engine(
                    engine_type="kokoro-onnx",
                    text=eff_text,
                    lang=req.lang,
                    speed=req.speed,
                    pitch_ui=req.pitch_ui,
                    emphasis=req.emphasis,
                    formant=req.formant,
                    pause_ms=req.pause_ms,
                    total_steps=req.total_steps,
                    vo=req.vo,
                    reverb=req.reverb,
                    master=req.master,
                    out_path=out_path,
                    kokoro_blend=ccfg["blend"],
                )
        else:
            raise HTTPException(status_code=404, detail=f"Voice not found: {req.character}")

    out_path.with_suffix(".txt").write_text(eff_text, encoding="utf-8")
    wall = round(time.perf_counter() - t0, 3)
    rel_out = out_path.resolve().relative_to(ROOT.resolve()).as_posix()
    return {
        **export_info,
        "is_preview": is_preview,
        "preview_mode": req.mode,
        "rendered_text": eff_text,
        "character": req.character,
        "profile_id": req.profile,
        "lang": req.lang,
        "duration_seconds": dur,
        "wall_seconds": wall,
        "rtf": round(wall / max(dur, 1e-6), 3),
        "f0_median_hz": _estimate_f0_median(out_path),
        "audio_url": _audio_url(out_path),
        "relative_output": rel_out,
        "saved_folder": (out_path.parent.resolve().relative_to(ROOT.resolve()).as_posix() + "/") if not is_preview else None,
        "suggested_filename": stem,
        "folders": _list_workspace_folders(),
        "recent_files": _list_saved_wavs(),
    }


@app.post("/api/personas")
@app.post("/api/voice-profiles")
def api_create_or_preview_persona(req: PersonaCreateReq) -> dict:
    if req.engine not in ("pocket-tts", "supertonic-3", "kokoro-onnx"):
        raise HTTPException(status_code=400, detail="Model must be 'pocket-tts', 'supertonic-3', or 'kokoro-onnx'.")

    pid = _slugify_id(req.name)
    if pid in ("raka", *KOKORO_PERSONAS.keys()):
        pid = f"{pid}_profile"

    is_id_engine = req.engine in ("supertonic-3", "pocket-tts")
    default_text = (
        "Halo, ini adalah pratinjau voice profile baru yang diracik secara lokal."
        if is_id_engine
        else "Hello, this is a preview of your newly configured voice profile."
    )
    sample_text = req.sample_text.strip() or default_text

    # Resolve source configuration for the selected engine
    norm_blend: dict[str, float] = {}
    preset_id = (req.preset_id or "").strip()
    ref_voice = (req.reference_voice or "").strip()
    source_type = req.source_type or ("clone" if (req.engine == "pocket-tts" and ref_voice) else "blend")

    if req.engine == "pocket-tts":
        if source_type == "clone":
            if not ref_voice:
                raise HTTPException(status_code=400, detail="Select or upload a reference WAV for Pocket TTS cloning.")
            _resolve_pocket_voice(ref_voice)
        else:
            source_type = "preset"
            preset_id = preset_id or "alba_casual"
    else:
        clean_blend = {k: float(v) for k, v in req.blend.items() if float(v) > 0}
        if source_type == "blend":
            if not clean_blend:
                raise HTTPException(status_code=400, detail="Select at least one base voice with positive weight.")
            total_w = sum(clean_blend.values())
            norm_blend = {k: round(v / total_w, 4) for k, v in clean_blend.items()}
        else:
            source_type = "preset"
            if req.engine == "supertonic-3":
                preset_id = preset_id or "NV-V01"
                if preset_id.startswith("NV-"):
                    raka_cfg = json.loads(RAKA_CFG_PATH.read_text(encoding="utf-8"))
                    p_cfg = raka_cfg.get("profiles", {}).get(preset_id)
                    if not p_cfg:
                        raise HTTPException(status_code=400, detail=f"Unknown Supertonic preset: {preset_id}")
                    norm_blend = dict(p_cfg.get("blend", {}))
                else:
                    norm_blend = {preset_id: 1.0}
            else:
                preset_id = preset_id or "alistair_vance"
                if preset_id in KOKORO_PERSONAS:
                    norm_blend = dict(KOKORO_PERSONAS[preset_id]["blend"])
                else:
                    norm_blend = {preset_id: 1.0}

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    _prune_cache_dir(PREVIEW_DIR, keep=20)
    preview_wav = PREVIEW_DIR / f"lab_{pid}_{uuid.uuid4().hex[:8]}.wav"

    t0 = time.perf_counter()
    style_file: Path | None = None
    if req.engine == "pocket-tts":
        export_info, dur = _synthesize_with_engine(
            engine_type="pocket-tts",
            text=sample_text,
            lang="id",
            speed=req.speed,
            pitch_ui=req.pitch_ui,
            emphasis=req.emphasis,
            formant=req.formant,
            pause_ms=req.pause_ms,
            total_steps=req.total_steps,
            vo=req.vo,
            reverb=req.reverb,
            master=req.master,
            out_path=preview_wav,
            pocket_voice=ref_voice if source_type == "clone" else preset_id,
            temperature=req.temperature,
            eos_threshold=req.eos_threshold,
        )
    elif req.engine == "supertonic-3":
        if req.preview_only:
            tmp_style = PREVIEW_DIR / f"lab_{pid}_{uuid.uuid4().hex[:6]}.json"
            blend_voice_styles(norm_blend, tmp_style, persona=req.name, profile_id=pid)
            export_info, dur = _synthesize_with_engine(
                engine_type="supertonic-3",
                text=sample_text,
                lang="id",
                speed=req.speed,
                pitch_ui=req.pitch_ui,
                emphasis=req.emphasis,
                formant=req.formant,
                pause_ms=req.pause_ms,
                total_steps=req.total_steps,
                vo=req.vo,
                reverb=req.reverb,
                master=req.master,
                out_path=preview_wav,
                silence_duration=req.silence_duration,
                supertonic_style_path=tmp_style,
            )
            tmp_style.unlink(missing_ok=True)
        else:
            style_file = BLENDED_DIR / f"{pid}.json"
            blend_voice_styles(norm_blend, style_file, persona=req.name, profile_id=pid)
            export_info, dur = _synthesize_with_engine(
                engine_type="supertonic-3",
                text=sample_text,
                lang="id",
                speed=req.speed,
                pitch_ui=req.pitch_ui,
                emphasis=req.emphasis,
                formant=req.formant,
                pause_ms=req.pause_ms,
                total_steps=req.total_steps,
                vo=req.vo,
                reverb=req.reverb,
                master=req.master,
                out_path=preview_wav,
                silence_duration=req.silence_duration,
                supertonic_style_path=style_file,
            )
    else:
        export_info, dur = _synthesize_with_engine(
            engine_type="kokoro-onnx",
            text=sample_text,
            lang=req.lang if req.lang in ("en-us", "en-gb") else "en-us",
            speed=req.speed,
            pitch_ui=req.pitch_ui,
            emphasis=req.emphasis,
            formant=req.formant,
            pause_ms=req.pause_ms,
            total_steps=8,
            vo=req.vo,
            reverb=req.reverb,
            master=req.master,
            out_path=preview_wav,
            kokoro_blend=norm_blend,
        )

    wall = round(time.perf_counter() - t0, 3)
    if req.preview_only:
        return {
            "preview_only": True,
            "duration_seconds": dur,
            "wall_seconds": wall,
            "f0_median_hz": _estimate_f0_median(preview_wav),
            "audio_url": _audio_url(preview_wav),
            **export_info,
        }

    # Save permanently to custom_personas.json and voices/<pid>/
    personas = _load_custom_personas()
    persona_dir = VOICES_DIR / pid
    persona_dir.mkdir(parents=True, exist_ok=True)
    saved_sample = persona_dir / "sample_v1.wav"
    shutil.copy2(str(preview_wav), str(saved_sample))
    saved_sample.with_suffix(".txt").write_text(sample_text, encoding="utf-8")

    entry = {
        "id": pid,
        "name": req.name.strip(),
        "role": req.role.strip() or "Voice Profile",
        "engine": req.engine,
        "source_type": source_type,
        "preset_id": preset_id,
        "reference_voice": ref_voice,
        "languages": ["id"] if is_id_engine else ["en-us", "en-gb"],
        "blend": norm_blend,
        "temperature": float(req.temperature),
        "eos_threshold": float(req.eos_threshold),
        "speed": float(req.speed),
        "pitch_ui": int(req.pitch_ui),
        "emphasis": req.emphasis,
        "formant": req.formant,
        "pause_ms": int(req.pause_ms),
        "total_steps": int(req.total_steps),
        "silence_duration": float(req.silence_duration),
        "vo": bool(req.vo),
        "reverb": bool(req.reverb),
        "master": bool(req.master),
        "sample_text": sample_text,
    }
    if req.engine == "supertonic-3" and style_file is not None:
        entry["style_file"] = f"models/blended/{pid}.json"

    personas[pid] = entry
    _save_custom_personas(personas)

    return {
        "preview_only": False,
        "persona": entry,
        "voice_profile": entry,
        "duration_seconds": dur,
        "wall_seconds": wall,
        "f0_median_hz": _estimate_f0_median(saved_sample),
        "audio_url": _audio_url(saved_sample),
        "config": get_config(),
    }


@app.delete("/api/personas/{persona_id}")
@app.delete("/api/voice-profiles/{persona_id}")
def api_delete_persona(persona_id: str) -> dict:
    personas = _load_custom_personas()
    if persona_id not in personas:
        raise HTTPException(status_code=404, detail="Voice profile not found.")
    entry = personas.pop(persona_id)
    _save_custom_personas(personas)
    if entry.get("style_file"):
        (ROOT / entry["style_file"]).unlink(missing_ok=True)
    return {"deleted": persona_id, "config": get_config()}


@app.post("/api/settings")
def api_update_settings(req: SettingsUpdateReq) -> dict:
    global _RAKA_ENGINE
    if req.default_save_root not in ("voices", "projects", "renders"):
        raise HTTPException(status_code=400, detail="Default save root must be voices, projects, or renders.")
    saved = _save_ui_settings(req.model_dump())
    _RAKA_ENGINE = None  # reload threads if changed
    return {"settings": saved, "config": get_config()}


@app.post("/api/cache/clear")
def api_clear_cache() -> dict:
    removed = 0
    for d in (PREVIEW_DIR, EXPORT_DIR):
        if d.exists():
            for f in d.iterdir():
                if f.is_file():
                    f.unlink(missing_ok=True)
                    removed += 1
    return {"removed_files": removed}


@app.post("/api/save-preview")
def api_save_preview(req: SavePreviewReq) -> dict:
    if not (req.filename or "").strip():
        raise HTTPException(status_code=400, detail="Filename is required when saving.")
    src = _resolve_allowed_file(req.preview_path)
    target_dir = _resolve_save_dir(req.save_dir, f"voices/{req.character}")
    target_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    stem = _sanitize_stem(Path(req.filename).stem, f"{req.character}_{ts}")
    dst = target_dir / f"{stem}.wav"
    shutil.copy2(str(src), str(dst))
    src_txt = src.with_suffix(".txt")
    if req.text.strip():
        dst.with_suffix(".txt").write_text(req.text.strip(), encoding="utf-8")
    elif src_txt.is_file():
        shutil.copy2(str(src_txt), str(dst.with_suffix(".txt")))

    rel_out = dst.resolve().relative_to(ROOT.resolve()).as_posix()
    return {
        "relative_output": rel_out,
        "saved_folder": target_dir.resolve().relative_to(ROOT.resolve()).as_posix() + "/",
        "audio_url": _audio_url(dst),
        "folders": _list_workspace_folders(),
        "recent_files": _list_saved_wavs(),
    }


@app.get("/api/showcase-sample")
def api_showcase_sample(
    engine: str = Query("supertonic-3"),
    ui_lang: str = Query("id"),
) -> dict:
    """Return a cached (or freshly generated) Home showcase sample for the given engine and UI language."""
    if engine not in ("pocket-tts", "supertonic-3", "kokoro-onnx"):
        raise HTTPException(status_code=400, detail="Unsupported showcase engine.")
    eff_ui_lang = "en" if ui_lang.lower().startswith("en") else "id"
    sample_text = (
        "Selamat datang di KataSuara. Studio suara lokal berbasis CPU yang membantu Anda "
        "menghasilkan narasi jernih, ekspresif, dan siap produksi dalam hitungan detik. "
        "Putar pratinjau suara sekarang sebelum menyimpan atau mengunduh audio Anda."
        if eff_ui_lang == "id"
        else (
            "Welcome to KataSuara. A local CPU-powered voice studio built to craft clear, expressive, "
            "studio-grade narration in seconds. Preview this voice right in your browser before saving "
            "or exporting your audio."
        )
    )

    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SHOWCASE_DIR / f"showcase_{_slugify_id(engine)}_{eff_ui_lang}.wav"
    cached = out_path.is_file() and out_path.stat().st_size > 1024

    if not cached:
        if engine == "pocket-tts":
            # Female preset (Alba Casual)
            _synthesize_with_engine(
                engine_type="pocket-tts",
                text=sample_text,
                lang=eff_ui_lang,
                speed=1.0,
                pitch_ui=0,
                emphasis="natural",
                formant="preserved",
                pause_ms=0,
                total_steps=8,
                vo=False,
                reverb=False,
                master=True,
                out_path=out_path,
                silence_duration=0.38,
                pocket_voice="alba_casual",
                temperature=0.3,
                eos_threshold=-6.0,
            )
        elif engine == "supertonic-3":
            # Male preset (M2)
            tmp_style = SHOWCASE_DIR / f"tmp_st_{uuid.uuid4().hex[:6]}.json"
            try:
                blend_voice_styles({"M2": 1.0}, tmp_style, persona="Showcase", profile_id="showcase_m2")
                _synthesize_with_engine(
                    engine_type="supertonic-3",
                    text=sample_text,
                    lang="id" if eff_ui_lang == "id" else "en",
                    speed=1.0,
                    pitch_ui=0,
                    emphasis="natural",
                    formant="preserved",
                    pause_ms=200,
                    total_steps=8,
                    vo=False,
                    reverb=False,
                    master=True,
                    out_path=out_path,
                    silence_duration=0.3,
                    supertonic_style_path=tmp_style,
                )
            finally:
                tmp_style.unlink(missing_ok=True)
        else:
            # Kokoro ONNX: Female preset (af_heart)
            _synthesize_with_engine(
                engine_type="kokoro-onnx",
                text=sample_text,
                lang="id" if eff_ui_lang == "id" else "en-us",
                speed=1.0,
                pitch_ui=0,
                emphasis="natural",
                formant="preserved",
                pause_ms=0,
                total_steps=8,
                vo=False,
                reverb=False,
                master=True,
                out_path=out_path,
                kokoro_blend={"af_heart": 1.0},
            )

    return {
        "engine": engine,
        "ui_lang": eff_ui_lang,
        "cached": cached,
        "audio_url": _audio_url(out_path),
    }


@app.get("/api/audio")
def get_audio(path: str = Query(...)) -> FileResponse:
    target = _resolve_allowed_file(path)
    return FileResponse(path=str(target), media_type="audio/wav", filename=target.name)


@app.get("/api/download")
def download_audio(
    path: str = Query(...),
    fmt: str = Query("wav_master"),
    name: str = Query(""),
    require_name: bool = Query(False),
):
    if fmt not in EXPORT_FORMATS:
        raise HTTPException(status_code=400, detail=f"Unsupported format: {fmt}")
    if require_name and not (name or "").strip():
        raise HTTPException(status_code=400, detail="Filename is required before downloading.")
    src = _resolve_allowed_file(path)
    spec = EXPORT_FORMATS[fmt]
    stem = _sanitize_stem(Path(name).stem if name else src.stem, src.stem)

    if fmt == "srt":
        existing_srt = src.with_suffix(".srt")
        if existing_srt.is_file():
            return PlainTextResponse(
                content=existing_srt.read_text(encoding="utf-8"),
                media_type=spec["media_type"],
                headers={"Content-Disposition": f'attachment; filename="{stem}.srt"'},
            )
        txt_path = src.with_suffix(".txt")
        if not txt_path.is_file():
            raise HTTPException(status_code=400, detail="Source text not found for SRT.")
        srt_text = _build_srt_for_wav(src, txt_path.read_text(encoding="utf-8"))
        return PlainTextResponse(
            content=srt_text,
            media_type=spec["media_type"],
            headers={"Content-Disposition": f'attachment; filename="{stem}.srt"'},
        )

    if fmt == "wav_master":
        info = sf.info(str(src))
        if info.samplerate == 48000 and info.subtype == "PCM_24":
            return FileResponse(path=str(src), media_type="audio/wav", filename=f"{stem}.wav")

    if not shutil.which("ffmpeg"):
        if fmt in ("wav_master", "wav_16"):
            return FileResponse(path=str(src), media_type="audio/wav", filename=f"{stem}.wav")
        raise HTTPException(status_code=500, detail="FFmpeg is required for MP3/M4A export.")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    _prune_cache_dir(EXPORT_DIR, keep=20)
    out_file = EXPORT_DIR / f"{stem}_{fmt}_{uuid.uuid4().hex[:6]}.{spec['ext']}"
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:a:0", *spec["ffmpeg_args"], "-y", str(out_file)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_file.is_file():
        raise HTTPException(status_code=500, detail=f"Audio export failed: {res.stderr.strip()}")
    return FileResponse(path=str(out_file), media_type=spec["media_type"], filename=f"{stem}.{spec['ext']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
