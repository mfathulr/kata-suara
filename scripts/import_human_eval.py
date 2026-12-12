"""Validate and import human listening ratings, evaluation JSON, and verified reference transcripts."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VALID_STATES = {
    "EXPERIMENTAL",
    "AUTOMATED_CHECKS_PASSED",
    "HUMAN_REVIEW_REQUIRED",
    "APPROVED",
    "REJECTED",
}

SCORE_COLUMNS = [
    "naturalness_1_5",
    "speaker_similarity_1_5",
    "articulation_1_5",
    "pronunciation_1_5",
    "emotional_delivery_1_5",
    "style_fit_1_5",
    "listening_comfort_1_5",
    "production_suitability_1_5",
]


def parse_score(raw: str, field: str, clip: str) -> float | None:
    val = raw.strip()
    if not val:
        return None
    try:
        num = float(val)
    except ValueError as exc:
        raise ValueError(f"Invalid score for {clip}.{field}: {raw!r}") from exc
    if not (1.0 <= num <= 5.0):
        raise ValueError(f"Score out of 1..5 range for {clip}.{field}: {num}")
    return num


def parse_yes_no(raw: str, clip: str) -> bool | None:
    val = raw.strip().casefold()
    if not val:
        return None
    if val in {"yes", "y", "ya", "true", "1"}:
        return True
    if val in {"no", "n", "tidak", "false", "0"}:
        return False
    raise ValueError(f"Invalid truncated_yes_no value for {clip}: {raw!r}")


def import_ratings_csv(csv_path: Path, key_path: Path) -> dict:
    key_rows = json.loads(key_path.read_text(encoding="utf-8"))
    key_by_clip = {row["clip"]: row for row in key_rows}
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    imported = []
    seen = set()
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            clip = (row.get("clip") or "").strip()
            if not clip:
                continue
            if clip not in key_by_clip:
                raise ValueError(f"Clip ID {clip!r} not found in listening package key {key_path}")
            if clip in seen:
                raise ValueError(f"Duplicate clip ID {clip!r} in {csv_path}")
            seen.add(clip)
            scores = {col: parse_score(row.get(col, ""), col, clip) for col in SCORE_COLUMNS}
            truncated = parse_yes_no(row.get("truncated_yes_no", ""), clip)
            notes = (row.get("notes") or "").strip()
            rated = any(v is not None for v in scores.values()) or truncated is not None
            meta = key_by_clip[clip]
            imported.append({
                "clip": clip,
                "voice_id": meta.get("voice_id"),
                "case": meta.get("case"),
                "category": meta.get("category"),
                "candidate": meta.get("candidate"),
                "rated": rated,
                "scores": scores,
                "truncated": truncated,
                "notes": notes,
            })

    missing = sorted(set(key_by_clip.keys()) - seen)
    rated_rows = [r for r in imported if r["rated"]]
    return {
        "source_csv": str(csv_path),
        "listening_key": str(key_path),
        "total_clips_in_key": len(key_by_clip),
        "rows_in_csv": len(imported),
        "rated_count": len(rated_rows),
        "missing_from_csv": missing,
        "items": imported,
    }


def import_eval_json(eval_json_path: Path, key_path: Path) -> dict:
    key_by_clip = {row["clip"]: row for row in json.loads(key_path.read_text(encoding="utf-8"))}
    payload = json.loads(eval_json_path.read_text(encoding="utf-8"))
    items = payload["items"] if isinstance(payload, dict) and "items" in payload else payload
    if not isinstance(items, list):
        raise ValueError("Evaluation JSON must be a list or contain an 'items' list")
    validated = []
    seen = set()
    for item in items:
        clip = item.get("clip")
        if clip not in key_by_clip:
            raise ValueError(f"Clip ID {clip!r} not found in listening package key {key_path}")
        if clip in seen:
            raise ValueError(f"Duplicate clip ID {clip!r} in {eval_json_path}")
        seen.add(clip)
        meta = key_by_clip[clip]
        scores = item.get("scores", {})
        for k, v in scores.items():
            if v is not None and not (1.0 <= float(v) <= 5.0):
                raise ValueError(f"Score out of 1..5 range for {clip}.{k}: {v}")
        validated.append({
            "clip": clip,
            "voice_id": meta.get("voice_id"),
            "case": meta.get("case"),
            "candidate": meta.get("candidate"),
            "rated": bool(scores) or item.get("truncated") is not None,
            "scores": scores,
            "truncated": item.get("truncated"),
            "notes": item.get("notes", ""),
        })
    return {
        "source_json": str(eval_json_path),
        "listening_key": str(key_path),
        "total_clips_in_key": len(key_by_clip),
        "rated_count": sum(1 for r in validated if r["rated"]),
        "items": validated,
    }


def import_verified_transcripts(transcripts_json_path: Path, template_path: Path) -> dict:
    template = json.loads(template_path.read_text(encoding="utf-8"))
    valid_ids = {row["id"]: row for row in template["items"]}
    incoming = json.loads(transcripts_json_path.read_text(encoding="utf-8"))
    incoming_items = incoming["items"] if isinstance(incoming, dict) and "items" in incoming else incoming
    if not isinstance(incoming_items, list):
        raise ValueError("Transcripts JSON must be a list or contain an 'items' list")

    updated = []
    confirmed_count = 0
    for item in incoming_items:
        tid = item.get("id")
        if tid not in valid_ids:
            raise ValueError(f"Unknown reference transcript ID: {tid!r}")
        human_verified = bool(item.get("human_verified", False))
        text = (item.get("verified_transcript") or "").strip()
        if human_verified and not text:
            raise ValueError(f"Transcript {tid} marked human_verified=True but verified_transcript is empty")
        if human_verified:
            confirmed_count += 1
        updated.append({
            **valid_ids[tid],
            "verified_transcript": text if human_verified else None,
            "human_verified": human_verified,
            "notes": item.get("notes", ""),
        })
    return {
        "schema_version": "1.2",
        "status": "human_verified" if confirmed_count == len(valid_ids) else "partially_verified" if confirmed_count > 0 else "pending_human_verification",
        "confirmed_count": confirmed_count,
        "total_count": len(valid_ids),
        "items": updated,
    }


def determine_profile_approval(rated_items: list[dict], automated_passed: bool) -> str:
    """Only explicit human confirmation can assign APPROVED; automated checks alone cannot."""
    if not rated_items:
        return "AUTOMATED_CHECKS_PASSED" if automated_passed else "HUMAN_REVIEW_REQUIRED"
    if any(r.get("truncated") is True for r in rated_items):
        return "REJECTED"
    nat = [r["scores"].get("naturalness_1_5") for r in rated_items if r["scores"].get("naturalness_1_5") is not None]
    comf = [r["scores"].get("listening_comfort_1_5") for r in rated_items if r["scores"].get("listening_comfort_1_5") is not None]
    style = [r["scores"].get("style_fit_1_5") for r in rated_items if r["scores"].get("style_fit_1_5") is not None]
    if not (nat and comf and style):
        return "HUMAN_REVIEW_REQUIRED"
    if min(sum(nat) / len(nat), sum(comf) / len(comf), sum(style) / len(style)) >= 4.0 and automated_passed:
        return "APPROVED"
    if (sum(nat) / len(nat)) < 2.5 or (sum(comf) / len(comf)) < 2.5:
        return "REJECTED"
    return "HUMAN_REVIEW_REQUIRED"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listening-dir", type=Path, default=ROOT / "renders/listening")
    parser.add_argument("--rating-csv", type=Path)
    parser.add_argument("--eval-json", type=Path)
    parser.add_argument("--transcripts-json", type=Path)
    parser.add_argument("--transcripts-template", type=Path,
                        default=ROOT / "voices/transcripts/reference_transcripts_verified.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    key_path = args.listening_dir / "private_key.json"
    if args.rating_csv and args.eval_json:
        parser.error("Supply either --rating-csv or --eval-json")

    result = {}
    if args.rating_csv:
        result["ratings"] = import_ratings_csv(args.rating_csv, key_path)
    if args.eval_json:
        result["ratings"] = import_eval_json(args.eval_json, key_path)
    if args.transcripts_json:
        result["transcripts"] = import_verified_transcripts(args.transcripts_json, args.transcripts_template)

    if not result:
        parser.error("Specify at least one of --rating-csv, --eval-json, or --transcripts-json")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {sk: sv for sk, sv in v.items() if sk != "items"} for k, v in result.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
