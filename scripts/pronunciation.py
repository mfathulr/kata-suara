"""Conservative Indonesian spoken-text expansion with an auditable change log."""

import argparse
import json
import re
import unicodedata
from pathlib import Path


ONES = ("nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan")
MONTHS = ("", "Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli", "Agustus", "September", "Oktober", "November", "Desember")
UNITS = {"km": "kilometer", "m": "meter", "cm": "sentimeter", "mm": "milimeter", "kg": "kilogram", "g": "gram", "l": "liter", "ml": "mililiter", "°C": "derajat Celsius"}


def integer_words(value: int) -> str:
    if value < 0:
        return "minus " + integer_words(-value)
    if value < 10:
        return ONES[value]
    if value < 20:
        return "sepuluh" if value == 10 else "sebelas" if value == 11 else integer_words(value - 10) + " belas"
    if value < 100:
        return integer_words(value // 10) + " puluh" + (" " + integer_words(value % 10) if value % 10 else "")
    if value < 200:
        return "seratus" + (" " + integer_words(value - 100) if value > 100 else "")
    if value < 1000:
        return integer_words(value // 100) + " ratus" + (" " + integer_words(value % 100) if value % 100 else "")
    for size, name in ((1_000_000_000_000, "triliun"), (1_000_000_000, "miliar"), (1_000_000, "juta"), (1000, "ribu")):
        if value >= size:
            head = "seribu" if size == 1000 and value // size == 1 else integer_words(value // size) + " " + name
            return head + (" " + integer_words(value % size) if value % size else "")
    raise ValueError("Number exceeds supported range")


def expand(text: str, config: dict | None = None) -> dict:
    config = config or {}
    if not isinstance(config, dict):
        raise ValueError("Pronunciation configuration must be an object")
    dictionary = config.get("dictionary", config)
    if not isinstance(dictionary, dict):
        raise ValueError("Pronunciation dictionary must be an object")
    spoken = unicodedata.normalize("NFKC", text).replace("\u2014", ", ")
    changes = []
    warnings = []

    def substitute(pattern: str, kind: str, convert, flags=0):
        nonlocal spoken
        def replacement(match):
            source = match.group()
            result = convert(match)
            if result != source:
                changes.append({"kind": kind, "source": source, "spoken": result})
            return result
        spoken = re.sub(pattern, replacement, spoken, flags=flags)

    for source, replacement in dictionary.items():
        if not isinstance(source, str) or not isinstance(replacement, str) or not source or not replacement:
            raise ValueError("Pronunciation entries require nonempty string keys and values")
        substitute(rf"(?<!\w){re.escape(source)}(?!\w)", "dictionary", lambda _m, r=replacement: r, re.I)

    def date_words(match):
        day, month, year = map(int, match.groups())
        if not (1 <= day <= 31 and 1 <= month <= 12 and 1 <= year <= 9999):
            warnings.append({"kind": "ambiguous_date", "source": match.group()})
            return match.group()
        return f"{integer_words(day)} {MONTHS[month]} {integer_words(year)}"
    substitute(r"(?<!\w)(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?!\w)", "date_dmy", date_words)

    protected = []
    def protect(match):
        protected.append(match.group())
        warnings.append({"kind": "ambiguous_number", "source": match.group()})
        return chr(0xE000 + len(protected) - 1)
    spoken = re.sub(r"(?<!\w)\d+(?:\.\d{1,2}|/\d+)(?!\w)", protect, spoken)

    def number_words(match):
        raw = match.group()
        currency = bool(re.match(r"Rp\s*", raw, re.I))
        body = re.sub(r"^Rp\s*", "", raw, flags=re.I)
        unit_match = re.search(r"\s*(%|°C|km|cm|mm|kg|ml|m|g|l)$", body, re.I)
        unit = unit_match.group(1) if unit_match else None
        if unit_match:
            body = body[:unit_match.start()]
        # Dots group thousands; commas mark decimals. Ambiguous dot decimals stay unchanged.
        if not re.fullmatch(r"\d{1,3}(?:\.\d{3})*(?:,\d+)?|\d+(?:,\d+)?", body):
            warnings.append({"kind": "ambiguous_number", "source": raw})
            return raw
        whole, _, fraction = body.partition(",")
        value = int(whole.replace(".", ""))
        words = integer_words(value)
        if fraction:
            words += " koma " + " ".join(ONES[int(digit)] for digit in fraction)
        if currency:
            words += " rupiah"
        if unit:
            words += " " + ("persen" if unit == "%" else UNITS[unit.lower()] if unit.lower() in UNITS else UNITS[unit])
        return words
    substitute(r"(?<!\w)(?:Rp\s*)?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?(?:\s*(?:%|°C|km|cm|mm|kg|ml|m|g|l))?(?!\w)", "number", number_words, re.I)
    for index, original in enumerate(protected):
        spoken = spoken.replace(chr(0xE000 + index), original)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    if not spoken:
        raise ValueError("Text is empty")
    for token in re.findall(r"\b[A-Z]{2,}\b", spoken):
        warnings.append({"kind": "unexpanded_acronym", "source": token})
    for token in re.findall(r"\b\w*\d\w*\b", spoken):
        warnings.append({"kind": "unexpanded_digit", "source": token})
    return {"original_text": text, "spoken_text": spoken, "changes": changes, "warnings": warnings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config" / "pronunciation.json")
    args = parser.parse_args()
    print(json.dumps(expand(args.text, json.loads(args.config.read_text(encoding="utf-8"))), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
