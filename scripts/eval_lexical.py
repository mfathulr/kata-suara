"""Lexical completeness, WER/CER, alignment, and omission-queue analysis from local ASR transcripts."""

import argparse
import csv
import json
import re
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path

from pronunciation import expand, integer_words

ROOT = Path(__file__).resolve().parents[1]

# Transparent Indonesian/loanword/ASR orthographic equivalences used ONLY for normalized scoring.
EQUIVALENCES = {
    "dibalik": "di balik",
    "disadari": "di sadari",
    "antarkata": "antar kata",
    "linier": "linear",
    "a pe i": "api",
    "a p i": "api",
    "apei": "api",
    "ei ai": "ai",
    "si pi yu": "cpu",
    "ji pi yu": "gpu",
    "el el em": "llm",
    "ti ti es": "tts",
    "a es er": "asr",
    "celsius": "celcius",
    "milyar": "miliar",
    "juta rupiah": "juta rupiah",
}

CRITICAL_TERMS = {
    "nol", "satu", "dua", "tiga", "empat", "lima", "enam", "tujuh", "delapan", "sembilan",
    "sepuluh", "sebelas", "belas", "puluh", "seratus", "ratus", "seribu", "ribu", "juta",
    "miliar", "triliun", "koma", "persen", "rupiah", "kilometer", "kilogram", "meter",
    "celsius", "celcius", "derajat", "desember", "januari", "tahun", "menit", "detik",
    "api", "ai", "cpu", "ram", "gpu", "machine", "learning", "linear",
    "regression", "transformer", "neural", "network", "pipeline", "inference",
    "fotosintesis", "glukosa", "oksigen", "kloroplas", "foton", "matahari", "bumi",
    "satelit", "galaksi", "cahaya", "otak",
}


def tokenize_raw(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def normalize_text(text: str, dictionary: dict[str, str] | None = None) -> str:
    """Normalize Indonesian text, expanding digits/units safely and unifying known ASR spellings."""
    cleaned = unicodedata.normalize("NFKC", text)
    # Handle Whisper outputs with dot decimals or spaced percentages safely before expand().
    cleaned = re.sub(r"(\d+)\s+%", r"\1%", cleaned)
    # Expand common standalone integers/decimals/years if expand() raises or leaves ambiguous numbers.
    try:
        expanded = expand(cleaned, dictionary or {})["spoken_text"]
    except ValueError:
        expanded = cleaned
    # Expand any remaining bare integer tokens (e.g., 150, 2026) that had surrounding punctuation/ambiguous context.
    def _expand_bare_int(match: re.Match) -> str:
        val = int(match.group(0))
        if val <= 1_000_000_000_000:
            return integer_words(val)
        return match.group(0)
    expanded = re.sub(r"\b\d{1,9}\b", _expand_bare_int, expanded)
    norm = " ".join(re.findall(r"\w+", expanded.casefold()))
    for src, dst in EQUIVALENCES.items():
        norm = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, norm)
    return re.sub(r"\s+", " ", norm).strip()


def align_tokens(ref: list[str], hyp: list[str]) -> dict:
    """Exact Levenshtein backtrace returning ops, substitutions, deletions, insertions, and rates."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = "delete"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = "insert"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                back[i][j] = "equal"
            else:
                choices = (
                    (dp[i - 1][j - 1] + 1, "substitute"),
                    (dp[i - 1][j] + 1, "delete"),
                    (dp[i][j - 1] + 1, "insert"),
                )
                dp[i][j], back[i][j] = min(choices, key=lambda x: x[0])

    ops = []
    subs = dels = ins = eq = 0
    i, j = n, m
    while i > 0 or j > 0:
        action = back[i][j]
        if action == "equal":
            ops.append({"op": "equal", "ref": ref[i - 1], "hyp": hyp[j - 1]})
            eq += 1
            i -= 1
            j -= 1
        elif action == "substitute":
            ops.append({"op": "substitute", "ref": ref[i - 1], "hyp": hyp[j - 1]})
            subs += 1
            i -= 1
            j -= 1
        elif action == "delete":
            ops.append({"op": "delete", "ref": ref[i - 1], "hyp": None})
            dels += 1
            i -= 1
        else:
            ops.append({"op": "insert", "ref": None, "hyp": hyp[j - 1]})
            ins += 1
            j -= 1
    ops.reverse()
    dist = subs + dels + ins
    wer = round(dist / n, 4) if n else None
    return {
        "ref_words": n,
        "hyp_words": m,
        "equal": eq,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "edit_distance": dist,
        "wer": wer,
        "ops": ops,
    }


def char_error_rate(ref_str: str, hyp_str: str) -> float | None:
    if not ref_str:
        return None
    r = list(ref_str)
    h = list(hyp_str)
    prev = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        curr = [i]
        for j, hc in enumerate(h, 1):
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (rc != hc)))
        prev = curr
    return round(prev[-1] / len(r), 4)


def char_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    cer = char_error_rate(a, b) or 0.0
    return max(0.0, 1.0 - cer)


def evaluate_item(expected: str, recognized: str, duration_s: float | None = None,
                  same_text_median_s: float | None = None,
                  dictionary: dict[str, str] | None = None) -> dict:
    raw_ref = tokenize_raw(expected)
    raw_hyp = tokenize_raw(recognized)
    raw_align = align_tokens(raw_ref, raw_hyp)
    raw_cer = char_error_rate(" ".join(raw_ref), " ".join(raw_hyp))

    norm_ref_str = normalize_text(expected, dictionary)
    norm_hyp_str = normalize_text(recognized, dictionary)
    norm_ref = norm_ref_str.split()
    norm_hyp = norm_hyp_str.split()
    norm_align = align_tokens(norm_ref, norm_hyp)
    norm_cer = char_error_rate(norm_ref_str, norm_hyp_str)

    # End-of-utterance completeness: check last up to 3 expected tokens in last window of hypothesis.
    tail_n = min(3, len(norm_ref))
    tail_ref = norm_ref[-tail_n:] if tail_n else []
    tail_window = norm_hyp[-max(5, tail_n + 3):] if norm_hyp else []
    tail_hits = sum(1 for tok in tail_ref if tok in tail_window)
    tail_match_ratio = round(tail_hits / tail_n, 3) if tail_n else 1.0
    end_complete = tail_match_ratio >= (2 / 3 if tail_n >= 3 else 1.0)
    # Also check trailing deletions at the end of alignment ops.
    trailing_deletions = 0
    for op in reversed(norm_align["ops"]):
        if op["op"] == "delete":
            trailing_deletions += 1
        elif op["op"] == "equal":
            break
    if trailing_deletions >= 2:
        end_complete = False

    # Critical numeric & terminology accuracy.
    expected_critical = [t for t in norm_ref if t in CRITICAL_TERMS]
    # Count token multiset matches via alignment ops so duplicates are handled accurately.
    critical_misses = []
    for op in norm_align["ops"]:
        if op["op"] in {"delete", "substitute"} and op["ref"] in CRITICAL_TERMS:
            if op["op"] == "substitute" and op["hyp"] and char_similarity(op["ref"], op["hyp"]) >= 0.65:
                continue
            critical_misses.append(op)
    critical_accuracy = round(
        (len(expected_critical) - len(critical_misses)) / len(expected_critical), 4
    ) if expected_critical else 1.0

    # Distinguish likely TTS error vs probable ASR error.
    diffs = [op for op in norm_align["ops"] if op["op"] != "equal"]
    near_asr_subs = sum(
        1 for op in diffs
        if op["op"] == "substitute" and op["hyp"] and char_similarity(op["ref"], op["hyp"]) >= 0.5
    )
    is_duration_outlier = (
        duration_s is not None and same_text_median_s is not None
        and same_text_median_s > 0 and duration_s < 0.5 * same_text_median_s
    )
    del_ratio = norm_align["deletions"] / len(norm_ref) if norm_ref else 0.0
    if is_duration_outlier or del_ratio >= 0.2 or trailing_deletions >= 3:
        diagnosis = "likely_tts_truncation_or_omission"
    elif norm_align["deletions"] > 0 or not end_complete:
        diagnosis = "possible_tts_omission_needs_listening"
    elif (norm_align["wer"] or 0.0) <= 0.05 and not critical_misses:
        diagnosis = "pass_complete"
    elif norm_align["substitutions"] > 0 and near_asr_subs == norm_align["substitutions"] and norm_align["deletions"] == 0:
        diagnosis = "probable_asr_orthography_or_loanword_mismatch"
    else:
        diagnosis = "review_substitutions_needs_listening"

    needs_human_listening = diagnosis in {
        "likely_tts_truncation_or_omission",
        "possible_tts_omission_needs_listening",
        "review_substitutions_needs_listening",
    } or bool(critical_misses)

    recognized_wpm = round(len(norm_hyp) / duration_s * 60, 1) if duration_s and duration_s > 0 else None

    return {
        "expected_text": expected,
        "recognized_text": recognized,
        "expected_normalized": norm_ref_str,
        "recognized_normalized": norm_hyp_str,
        "raw_wer": raw_align["wer"],
        "raw_cer": raw_cer,
        "raw_substitutions": raw_align["substitutions"],
        "raw_deletions": raw_align["deletions"],
        "raw_insertions": raw_align["insertions"],
        "normalized_wer": norm_align["wer"],
        "normalized_cer": norm_cer,
        "normalized_ref_words": norm_align["ref_words"],
        "normalized_hyp_words": norm_align["hyp_words"],
        "normalized_substitutions": norm_align["substitutions"],
        "normalized_deletions": norm_align["deletions"],
        "normalized_insertions": norm_align["insertions"],
        "trailing_deletions": trailing_deletions,
        "tail_match_ratio": tail_match_ratio,
        "end_of_utterance_complete": end_complete,
        "critical_term_count": len(expected_critical),
        "critical_term_misses": critical_misses,
        "critical_term_accuracy": critical_accuracy,
        "recognized_wpm": recognized_wpm,
        "diagnosis": diagnosis,
        "needs_human_listening": needs_human_listening,
        "alignment_diffs": diffs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", default="lexical")
    args = parser.parse_args()

    dictionary = json.loads((ROOT / "config" / "pronunciation.json").read_text(encoding="utf-8"))
    asr_payload = json.loads(args.asr_json.read_text(encoding="utf-8"))
    items = asr_payload["items"]

    by_expected = defaultdict(list)
    for row in items:
        if row.get("audio_seconds"):
            by_expected[row.get("expected_text", "")].append(row["audio_seconds"])

    evaluated = []
    omission_queue = []
    for row in items:
        expected = row.get("expected_text", "")
        median_s = statistics.median(by_expected[expected]) if by_expected[expected] else None
        metrics = evaluate_item(
            expected=expected,
            recognized=row.get("text", ""),
            duration_s=row.get("audio_seconds"),
            same_text_median_s=median_s,
            dictionary=dictionary,
        )
        merged = {
            "id": row.get("id"),
            "source": row.get("source"),
            "stage": row.get("stage"),
            "case": row.get("case"),
            "voice_id": row.get("voice_id"),
            "path": row.get("path") or row.get("audio_path"),
            "audio_seconds": row.get("audio_seconds"),
            "asr_seconds": row.get("asr_seconds"),
            **metrics,
        }
        evaluated.append(merged)
        if merged["needs_human_listening"]:
            omission_queue.append({
                "id": merged["id"],
                "voice_id": merged["voice_id"],
                "path": merged["path"],
                "audio_seconds": merged["audio_seconds"],
                "diagnosis": merged["diagnosis"],
                "normalized_wer": merged["normalized_wer"],
                "normalized_deletions": merged["normalized_deletions"],
                "trailing_deletions": merged["trailing_deletions"],
                "end_of_utterance_complete": merged["end_of_utterance_complete"],
                "critical_term_misses": merged["critical_term_misses"],
                "alignment_diffs": merged["alignment_diffs"],
            })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{args.prefix}_results.json"
    csv_path = args.output_dir / f"{args.prefix}_results.csv"
    queue_path = args.output_dir / f"{args.prefix}_omission_queue.json"

    json_path.write_text(json.dumps({
        "schema_version": "1.2",
        "asr_model": asr_payload.get("model_id"),
        "asr_revision": asr_payload.get("model_revision"),
        "count": len(evaluated),
        "omission_queue_count": len(omission_queue),
        "items": evaluated,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "id", "source", "stage", "case", "voice_id", "path", "audio_seconds",
        "raw_wer", "raw_cer", "normalized_wer", "normalized_cer",
        "normalized_ref_words", "normalized_hyp_words",
        "normalized_substitutions", "normalized_deletions", "normalized_insertions",
        "trailing_deletions", "end_of_utterance_complete", "critical_term_accuracy",
        "recognized_wpm", "diagnosis", "needs_human_listening",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(evaluated)

    queue_path.write_text(json.dumps({
        "count": len(omission_queue),
        "items": omission_queue,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "evaluated": len(evaluated),
        "omission_queue": len(omission_queue),
        "json": str(json_path),
        "queue": str(queue_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
