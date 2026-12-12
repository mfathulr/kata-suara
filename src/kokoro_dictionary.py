"""Extensible phonetic dictionary for Kokoro TTS (.txt/.wav) and SRT restoration."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DICTIONARY_PATH = ROOT / "config" / "kokoro_dictionary.json"


@dataclass(frozen=True)
class DictionaryEntry:
    """Single original <-> phonetic mapping rule."""

    original: str
    phonetic: str
    case_sensitive: bool = False
    note: str = ""


def _parse_entry(original: str, raw_value: str | dict) -> DictionaryEntry:
    orig = (original or "").strip()
    if not orig:
        raise ValueError("Dictionary entry key cannot be empty")
    if isinstance(raw_value, str):
        phonetic = raw_value.strip()
        if not phonetic:
            raise ValueError(f"Phonetic spelling cannot be empty for '{orig}'")
        return DictionaryEntry(original=orig, phonetic=phonetic)
    if isinstance(raw_value, dict):
        phonetic = str(raw_value.get("phonetic", "")).strip()
        if not phonetic:
            raise ValueError(f"Phonetic spelling cannot be empty for '{orig}'")
        return DictionaryEntry(
            original=orig,
            phonetic=phonetic,
            case_sensitive=bool(raw_value.get("case_sensitive", False)),
            note=str(raw_value.get("note", "")).strip(),
        )
    raise ValueError(f"Unsupported dictionary entry value for '{orig}'")


def load_dictionary(path: Path = DEFAULT_DICTIONARY_PATH) -> list[DictionaryEntry]:
    """Load Kokoro phonetic dictionary entries from JSON."""
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_entries = payload.get("entries", payload.get("dictionary", payload))
    if not isinstance(raw_entries, dict):
        raise ValueError(f"Kokoro dictionary must map original terms to phonetic spellings: {path}")
    return [_parse_entry(k, v) for k, v in raw_entries.items()]


def _save_payload(path: Path, entries: list[DictionaryEntry], existing: dict | None = None) -> None:
    raw_entries: dict[str, str | dict] = {}
    for entry in entries:
        if entry.case_sensitive or entry.note:
            item: dict[str, object] = {"phonetic": entry.phonetic}
            if entry.case_sensitive:
                item["case_sensitive"] = True
            if entry.note:
                item["note"] = entry.note
            raw_entries[entry.original] = item
        else:
            raw_entries[entry.original] = entry.phonetic

    payload = {
        "version": (existing or {}).get("version", 1),
        "description": (existing or {}).get(
            "description",
            "Kokoro TTS phonetic dictionary. Replace original terms with phonetic spellings when generating .wav/.txt for Kokoro, and keep or restore original spellings in .srt subtitles and graphics.",
        ),
        "entries": raw_entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def add_entry(
    original: str,
    phonetic: str,
    *,
    case_sensitive: bool = False,
    note: str = "",
    path: Path = DEFAULT_DICTIONARY_PATH,
) -> DictionaryEntry:
    """Add or update an entry in the Kokoro phonetic dictionary JSON."""
    new_entry = DictionaryEntry(
        original=original.strip(),
        phonetic=phonetic.strip(),
        case_sensitive=case_sensitive,
        note=note.strip(),
    )
    if not new_entry.original or not new_entry.phonetic:
        raise ValueError("Both original and phonetic spellings are required.")

    existing_payload = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    entries = load_dictionary(path)
    updated: list[DictionaryEntry] = []
    replaced = False
    for entry in entries:
        if entry.original.lower() == new_entry.original.lower():
            updated.append(new_entry)
            replaced = True
        else:
            updated.append(entry)
    if not replaced:
        updated.append(new_entry)
    _save_payload(path, updated, existing=existing_payload)
    return new_entry


def remove_entry(original: str, path: Path = DEFAULT_DICTIONARY_PATH) -> bool:
    """Remove an entry by original spelling (case-insensitive). Returns True if removed."""
    target = (original or "").strip().lower()
    if not target or not path.is_file():
        return False
    existing_payload = json.loads(path.read_text(encoding="utf-8"))
    entries = load_dictionary(path)
    kept = [e for e in entries if e.original.lower() != target]
    if len(kept) == len(entries):
        return False
    _save_payload(path, kept, existing=existing_payload)
    return True


def _term_pattern(term: str) -> str:
    """Build a word-boundary regex fragment that tolerates flexible whitespace across line wraps."""
    parts = [re.escape(part) for part in term.split()]
    return r"\s+".join(parts)


def _apply_rules(
    text: str,
    rules: list[tuple[str, str, bool]],
) -> tuple[str, list[dict[str, str]]]:
    """Apply longest-first single-pass term substitutions without re-matching replacements."""
    if not text or not rules:
        return text, []

    ordered = sorted(rules, key=lambda r: len(r[0]), reverse=True)
    changes: list[dict[str, str]] = []
    group_targets: dict[str, tuple[str, bool]] = {}
    branches: list[str] = []

    for idx, (source, target, case_sensitive) in enumerate(ordered):
        gname = f"g{idx}"
        group_targets[gname] = (target, case_sensitive)
        branches.append(f"(?P<{gname}>{_term_pattern(source)})")

    # Match case-insensitively at the outer level and enforce case_sensitive entries in callback.
    pattern = re.compile(rf"(?<!\w)(?:{'|'.join(branches)})(?!\w)", flags=re.IGNORECASE)

    def _replace(match: re.Match[str]) -> str:
        gname = match.lastgroup
        assert gname is not None
        matched = match.group(0)
        target, case_sensitive = group_targets[gname]
        if case_sensitive:
            # Find original source string for exact/all-caps comparison.
            source_text = ordered[int(gname[1:])][0]
            normalized_match = re.sub(r"\s+", " ", matched)
            if normalized_match != source_text and normalized_match != source_text.upper():
                return matched
        if matched != target:
            changes.append({"from": matched, "to": target})
        return target

    return pattern.sub(_replace, text), changes


def to_phonetic(
    text: str,
    dictionary_path: Path = DEFAULT_DICTIONARY_PATH,
    *,
    entries: list[DictionaryEntry] | None = None,
) -> str:
    """Convert original Indonesian/Balinese terms into Kokoro phonetic spellings for TTS."""
    return to_phonetic_with_report(text, dictionary_path, entries=entries)[0]


def to_phonetic_with_report(
    text: str,
    dictionary_path: Path = DEFAULT_DICTIONARY_PATH,
    *,
    entries: list[DictionaryEntry] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Convert original terms to Kokoro phonetic spellings and return the applied change list."""
    loaded = load_dictionary(dictionary_path) if entries is None else entries
    rules = [(e.original, e.phonetic, e.case_sensitive) for e in loaded]
    return _apply_rules(text, rules)


def to_original(
    text: str,
    dictionary_path: Path = DEFAULT_DICTIONARY_PATH,
    *,
    entries: list[DictionaryEntry] | None = None,
) -> str:
    """Restore Kokoro phonetic spellings back to canonical original spellings for .srt/graphics."""
    return to_original_with_report(text, dictionary_path, entries=entries)[0]


def to_original_with_report(
    text: str,
    dictionary_path: Path = DEFAULT_DICTIONARY_PATH,
    *,
    entries: list[DictionaryEntry] | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Restore phonetic spellings to original spellings and return the applied change list."""
    loaded = load_dictionary(dictionary_path) if entries is None else entries
    rules = [(e.phonetic, e.original, False) for e in loaded]
    return _apply_rules(text, rules)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dict", type=Path, default=DEFAULT_DICTIONARY_PATH, help="Path to kokoro_dictionary.json")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all dictionary entries")

    p_add = sub.add_parser("add", help="Add or update a dictionary entry")
    p_add.add_argument("original", help="Original spelling (used in .srt and graphics)")
    p_add.add_argument("phonetic", help="Phonetic spelling (used in .txt for Kokoro .wav)")
    p_add.add_argument("--case-sensitive", action="store_true", help="Require matching letter case")
    p_add.add_argument("--note", default="", help="Optional note")

    p_rm = sub.add_parser("remove", help="Remove a dictionary entry by original spelling")
    p_rm.add_argument("original", help="Original spelling to remove")

    for cmd_name in ("to-phonetic", "to-original"):
        p_conv = sub.add_parser(cmd_name, help=f"Convert text/file using {cmd_name}")
        group = p_conv.add_mutually_exclusive_group(required=True)
        group.add_argument("--text", help="Inline text to convert")
        group.add_argument("--input", type=Path, help="Input .txt or .srt file")
        p_conv.add_argument("--output", type=Path, help="Optional output file path (defaults to stdout)")

    args = parser.parse_args()

    if args.command == "list":
        entries = load_dictionary(args.dict)
        print(json.dumps(
            [
                {
                    "original": e.original,
                    "phonetic": e.phonetic,
                    "case_sensitive": e.case_sensitive,
                    **({"note": e.note} if e.note else {}),
                }
                for e in entries
            ],
            ensure_ascii=False,
            indent=2,
        ))
        return 0

    if args.command == "add":
        entry = add_entry(
            args.original,
            args.phonetic,
            case_sensitive=args.case_sensitive,
            note=args.note,
            path=args.dict,
        )
        print(f"Saved: {entry.original} -> {entry.phonetic}")
        return 0

    if args.command == "remove":
        if not remove_entry(args.original, path=args.dict):
            print(f"Entry not found: {args.original}", file=sys.stderr)
            return 1
        print(f"Removed: {args.original}")
        return 0

    raw_text = args.input.read_text(encoding="utf-8") if args.input is not None else args.text
    converted, changes = (
        to_phonetic_with_report(raw_text, args.dict)
        if args.command == "to-phonetic"
        else to_original_with_report(raw_text, args.dict)
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(converted, encoding="utf-8")
        print(f"Wrote {len(changes)} replacement(s) -> {args.output}")
    else:
        print(converted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
