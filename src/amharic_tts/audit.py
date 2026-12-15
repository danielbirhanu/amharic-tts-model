"""Reproducible dataset audit and manual review sheet generator."""

from __future__ import annotations

import argparse
import collections
import random
import statistics
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path

from amharic_tts.chapters import assign_chapters
from amharic_tts.io_utils import (
    DEFAULT_DURATION_TOLERANCE_SEC,
    read_csv_rows,
    validate_audio_row,
    write_csv_rows,
    write_json,
)
from amharic_tts.normalize import (
    APPROVED_PUNCTUATION_SET,
    apply_normalization,
    derive_substitution_map,
    has_internal_sentence_punctuation,
    has_terminal_punctuation,
    strip_punctuation,
)

CHANNEL_BOILERPLATE_PHRASES: tuple[str, ...] = (
    "ላይክ",
    "ኮመንት",
    "ሼር",
    "አድማጭ ተመልካቾቻችን",
    "መልካም ቆይታ",
)

DURATION_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("0-2s", 0.0, 2.0),
    ("2-4s", 2.0, 4.0),
    ("4-6s", 4.0, 6.0),
    ("6-8s", 6.0, 8.0),
    ("8-10s", 8.0, 10.0),
    ("10-12s", 10.0, 12.0),
    ("12-15s", 12.0, 15.0),
    ("15s+", 15.0, float("inf")),
)


def _compute_cps(row: Mapping[str, str]) -> float:
    duration = float(row["duration"])
    if duration <= 0:
        return 0.0
    return len(row["text_normalized"]) / duration


def _build_duration_distribution(durations: Sequence[float]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for label, low, high in DURATION_BUCKETS:
        matched = [d for d in durations if low <= d < high]
        rows.append(
            {
                "bucket": label,
                "min_sec": low,
                "max_sec": "inf" if high == float("inf") else high,
                "clip_count": len(matched),
                "total_duration_sec": round(sum(matched), 3),
            }
        )
    return rows


def _build_character_inventory(
    train_texts: Sequence[str],
    norm_texts: Sequence[str],
    rare_max_count: int,
) -> tuple[list[dict[str, object]], set[str]]:
    train_counts = collections.Counter("".join(train_texts))
    norm_counts = collections.Counter("".join(norm_texts))
    all_chars = sorted(set(train_counts) | set(norm_counts))

    inventory_rows: list[dict[str, object]] = []
    rare_chars: set[str] = set()
    for ch in all_chars:
        is_punct = ch in APPROVED_PUNCTUATION_SET
        n_count = norm_counts.get(ch, 0)
        is_rare = (not is_punct) and ch != " " and 0 < n_count <= rare_max_count
        if is_rare:
            rare_chars.add(ch)
        inventory_rows.append(
            {
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}",
                "unicode_name": unicodedata.name(ch, "UNKNOWN"),
                "count_in_text_train": train_counts.get(ch, 0),
                "count_in_text_normalized": n_count,
                "is_punctuation": str(is_punct).lower(),
                "is_rare": str(is_rare).lower(),
            }
        )
    return inventory_rows, rare_chars


def run_audit(
    *,
    metadata_path: Path,
    dataset_root: Path,
    report_dir: Path,
    reviews_output: Path,
    long_clip_sec: float = 12.0,
    cps_low: float = 5.25,
    cps_high: float = 9.80,
    rare_char_max_count: int = 3,
    random_sample_fraction: float = 0.10,
    random_seed: int = 42,
) -> dict[str, object]:
    """Audit source metadata + WAV files and write data reports and review CSV."""
    rows = read_csv_rows(metadata_path)
    if not rows:
        raise ValueError(f"Metadata file is empty: {metadata_path}")

    sub_map = derive_substitution_map(rows)
    chapter_ids = assign_chapters(rows)

    train_texts = [
        apply_normalization(r["text_punct"], sub_map, preserve_punctuation=True) for r in rows
    ]
    norm_texts = [r["text_normalized"] for r in rows]
    norm_counts = collections.Counter(norm_texts)
    inventory_rows, rare_chars = _build_character_inventory(
        train_texts, norm_texts, rare_char_max_count
    )

    audio_errors: list[dict[str, object]] = []
    durations: list[float] = []
    chapter_stats: dict[int, dict[str, object]] = {}
    suspicious_rows: list[dict[str, object]] = []
    unflagged_rows: list[dict[str, object]] = []
    reason_counts: collections.Counter[str] = collections.Counter()

    for idx, row in enumerate(rows):
        ch_id = chapter_ids[idx]
        duration = float(row["duration"])
        durations.append(duration)
        cps = _compute_cps(row)
        text_train = train_texts[idx]

        ch_entry = chapter_stats.setdefault(
            ch_id, {"chapter_id": ch_id, "clip_count": 0, "duration_sec": 0.0}
        )
        ch_entry["clip_count"] = int(ch_entry["clip_count"]) + 1
        ch_entry["duration_sec"] = round(float(ch_entry["duration_sec"]) + duration, 3)

        _, row_audio_errs = validate_audio_row(
            dataset_root, row, duration_tolerance_sec=DEFAULT_DURATION_TOLERANCE_SEC
        )
        if row_audio_errs:
            audio_errors.append({"file_name": row["file_name"], "errors": row_audio_errs})

        reasons: list[str] = []
        if not has_terminal_punctuation(row["text_punct"]):
            reasons.append("no_terminal_punctuation")
        if duration > long_clip_sec:
            reasons.append("duration_gt_12s")
        if cps < cps_low or cps > cps_high:
            reasons.append("cps_outlier")
        if "ምዕራፍ" in row["text"]:
            reasons.append("chapter_heading_or_mention")
        if any(phrase in row["text"] for phrase in CHANNEL_BOILERPLATE_PHRASES):
            reasons.append("channel_intro_outro")
        if norm_counts[row["text_normalized"]] > 1:
            reasons.append("duplicate_text")
        if any(ch in rare_chars for ch in text_train):
            reasons.append("rare_char")
        if strip_punctuation(row["text_punct"]) != row["text"]:
            reasons.append("unexplained_normalization")
        if row["file_name"] == "audio/subcon_000983.wav" or has_internal_sentence_punctuation(
            row["text_punct"]
        ):
            reasons.append("mixed_section_or_multi_sentence")
        if row_audio_errs:
            reasons.append("audio_validation_error")

        record = {
            "file_name": row["file_name"],
            "chapter_id": ch_id,
            "duration": round(duration, 3),
            "cps": round(cps, 2),
            "reasons": ";".join(reasons),
            "text_raw": row["text"],
            "text_punct": row["text_punct"],
            "text_train": text_train,
        }
        if reasons:
            for reason in reasons:
                reason_counts[reason] += 1
            suspicious_rows.append(record)
        else:
            unflagged_rows.append(record)

    rng = random.Random(random_seed)
    sample_size = round(len(unflagged_rows) * random_sample_fraction)
    sampled_rows = rng.sample(unflagged_rows, k=min(sample_size, len(unflagged_rows)))
    sampled_rows.sort(key=lambda r: str(r["file_name"]))

    review_rows: list[dict[str, object]] = []
    for rec in suspicious_rows:
        review_rows.append(
            {
                "file_name": rec["file_name"],
                "chapter_id": rec["chapter_id"],
                "duration": rec["duration"],
                "cps": rec["cps"],
                "flag_reasons": rec["reasons"],
                "sample_type": "flagged",
                "text_punct": rec["text_punct"],
                "text_train": rec["text_train"],
                "corrected_text": "",
                "decision": "",
                "notes": "",
            }
        )
    for rec in sampled_rows:
        review_rows.append(
            {
                "file_name": rec["file_name"],
                "chapter_id": rec["chapter_id"],
                "duration": rec["duration"],
                "cps": rec["cps"],
                "flag_reasons": "",
                "sample_type": "random_10pct",
                "text_punct": rec["text_punct"],
                "text_train": rec["text_train"],
                "corrected_text": "",
                "decision": "",
                "notes": "",
            }
        )
    review_rows.sort(key=lambda r: str(r["file_name"]))

    summary: dict[str, object] = {
        "total_clips": len(rows),
        "total_duration_sec": round(sum(durations), 3),
        "total_duration_hours": round(sum(durations) / 3600.0, 4),
        "median_duration_sec": round(statistics.median(durations), 3),
        "min_duration_sec": round(min(durations), 3),
        "max_duration_sec": round(max(durations), 3),
        "clips_over_12s": sum(1 for d in durations if d > long_clip_sec),
        "audio_error_count": len(audio_errors),
        "audio_errors": audio_errors,
        "speaker_counts": dict(collections.Counter(r["speaker_id"] for r in rows)),
        "text_source_counts": dict(collections.Counter(r["text_source"] for r in rows)),
        "chapter_count": len(chapter_stats),
        "chapters": [chapter_stats[k] for k in sorted(chapter_stats)],
        "derived_substitution_map": sub_map,
        "duplicate_normalized_texts": {
            k: v for k, v in norm_counts.items() if v > 1
        },
        "rare_characters": sorted(rare_chars),
        "suspicious_clip_count": len(suspicious_rows),
        "random_review_sample_count": len(sampled_rows),
        "total_review_sheet_rows": len(review_rows),
        "flag_reason_counts": dict(sorted(reason_counts.items())),
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "summary.json", summary)
    write_csv_rows(
        report_dir / "suspicious_clips.csv",
        [
            "file_name",
            "chapter_id",
            "duration",
            "cps",
            "reasons",
            "text_raw",
            "text_punct",
            "text_train",
        ],
        suspicious_rows,
    )
    write_csv_rows(
        report_dir / "character_inventory.csv",
        [
            "char",
            "codepoint",
            "unicode_name",
            "count_in_text_train",
            "count_in_text_normalized",
            "is_punctuation",
            "is_rare",
        ],
        inventory_rows,
    )
    write_csv_rows(
        report_dir / "duration_distribution.csv",
        ["bucket", "min_sec", "max_sec", "clip_count", "total_duration_sec"],
        _build_duration_distribution(durations),
    )
    write_csv_rows(
        reviews_output,
        [
            "file_name",
            "chapter_id",
            "duration",
            "cps",
            "flag_reasons",
            "sample_type",
            "text_punct",
            "text_train",
            "corrected_text",
            "decision",
            "notes",
        ],
        review_rows,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit Amharic TTS source dataset.")
    parser.add_argument("--metadata", type=Path, default=Path("final/metadata.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("final"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/data"))
    parser.add_argument(
        "--reviews-output", type=Path, default=Path("data/reviews/text_review.csv")
    )
    parser.add_argument("--long-clip-sec", type=float, default=12.0)
    parser.add_argument("--cps-low", type=float, default=5.25)
    parser.add_argument("--cps-high", type=float, default=9.80)
    parser.add_argument("--rare-char-max-count", type=int, default=3)
    parser.add_argument("--random-sample-fraction", type=float, default=0.10)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_audit(
        metadata_path=args.metadata,
        dataset_root=args.dataset_root,
        report_dir=args.report_dir,
        reviews_output=args.reviews_output,
        long_clip_sec=args.long_clip_sec,
        cps_low=args.cps_low,
        cps_high=args.cps_high,
        rare_char_max_count=args.rare_char_max_count,
        random_sample_fraction=args.random_sample_fraction,
        random_seed=args.random_seed,
    )
    print(
        f"Audit complete: {summary['total_clips']} clips "
        f"({summary['total_duration_hours']}h), "
        f"{summary['suspicious_clip_count']} flagged, "
        f"{summary['total_review_sheet_rows']} rows written to {args.reviews_output}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
