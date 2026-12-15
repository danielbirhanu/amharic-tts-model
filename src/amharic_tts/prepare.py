"""Build the master manifest from immutable source metadata and optional review overrides."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from amharic_tts.chapters import assign_chapters
from amharic_tts.io_utils import (
    DEFAULT_DURATION_TOLERANCE_SEC,
    read_csv_rows,
    validate_audio_row,
    write_csv_rows,
)
from amharic_tts.normalize import (
    APPROVED_PUNCTUATION_SET,
    apply_normalization,
    derive_substitution_map,
    strip_punctuation,
)

MASTER_MANIFEST_COLUMNS: tuple[str, ...] = (
    "file_name",
    "text_raw",
    "text_punct",
    "text_normalized",
    "text_train",
    "speaker_id",
    "source_id",
    "chapter_id",
    "start",
    "end",
    "duration",
    "split",
    "review_status",
    "text_source",
)

KEEP_DECISIONS = frozenset({"", "keep", "approve", "approved"})
DROP_DECISIONS = frozenset({"drop", "exclude", "reject", "rejected", "remove"})
EDIT_DECISIONS = frozenset({"edit", "correct", "corrected", "replace"})


def _ensure_outside_dataset_root(output_path: Path, dataset_root: Path) -> None:
    resolved_out = output_path.resolve()
    resolved_root = dataset_root.resolve()
    if resolved_out == resolved_root or resolved_root in resolved_out.parents:
        raise ValueError(
            f"Refusing to write inside immutable dataset root {dataset_root}: {output_path}"
        )


def load_review_overrides(
    reviews_path: Path | None,
    valid_file_names: set[str],
) -> dict[str, dict[str, str]]:
    """Load manual review overrides and validate all referenced file names."""
    if reviews_path is None or not reviews_path.exists():
        return {}

    override_rows = read_csv_rows(reviews_path)
    overrides: dict[str, dict[str, str]] = {}
    for row in override_rows:
        file_name = (row.get("file_name") or "").strip()
        if not file_name:
            continue
        if file_name not in valid_file_names:
            raise ValueError(
                f"Review override references unknown file_name: {file_name!r}"
            )
        if file_name in overrides:
            raise ValueError(
                f"Duplicate review override entry for file_name: {file_name!r}"
            )
        decision = (row.get("decision") or "").strip().lower()
        valid_decisions = KEEP_DECISIONS | DROP_DECISIONS | EDIT_DECISIONS
        if decision not in valid_decisions:
            raise ValueError(
                f"Unsupported review decision {decision!r} for {file_name!r}"
            )
        overrides[file_name] = {
            "decision": decision,
            "corrected_text": (row.get("corrected_text") or "").strip(),
            "notes": (row.get("notes") or "").strip(),
        }
    return overrides


def build_approved_inventory(
    rows: Sequence[Mapping[str, str]],
    sub_map: Mapping[str, str],
) -> set[str]:
    """Build the approved character inventory from normalized text and approved punctuation."""
    chars: set[str] = set(APPROVED_PUNCTUATION_SET) | {" "}
    for row in rows:
        normalized = apply_normalization(
            row["text_normalized"], sub_map, preserve_punctuation=False
        )
        chars.update(normalized)
    return chars


def prepare_master_manifest(
    *,
    metadata_path: Path,
    dataset_root: Path,
    reviews_path: Path | None,
    output_path: Path,
    validate_audio: bool = True,
    duration_tolerance_sec: float = DEFAULT_DURATION_TOLERANCE_SEC,
) -> list[dict[str, object]]:
    """Generate `manifests/master.csv` from `final/metadata.csv` and review overrides."""
    _ensure_outside_dataset_root(output_path, dataset_root)

    source_rows = read_csv_rows(metadata_path)
    if not source_rows:
        raise ValueError(f"Metadata file is empty: {metadata_path}")

    sub_map = derive_substitution_map(source_rows)
    approved_inventory = build_approved_inventory(source_rows, sub_map)
    chapter_ids = assign_chapters(source_rows)

    valid_files = {row["file_name"] for row in source_rows}
    overrides = load_review_overrides(reviews_path, valid_files)

    master_rows: list[dict[str, object]] = []
    for idx, row in enumerate(source_rows):
        file_name = row["file_name"]
        chapter_id = chapter_ids[idx]
        override = overrides.get(file_name)

        if override and override["decision"] in DROP_DECISIONS:
            continue

        if validate_audio:
            _, audio_errors = validate_audio_row(
                dataset_root, row, duration_tolerance_sec=duration_tolerance_sec
            )
            if audio_errors:
                raise ValueError(
                    f"Audio validation failed for {file_name}: {', '.join(audio_errors)}"
                )

        if override and override["corrected_text"]:
            corrected_raw = override["corrected_text"]
            text_train = apply_normalization(
                corrected_raw, sub_map, preserve_punctuation=True
            )
            text_norm = strip_punctuation(text_train)
            review_status = "corrected"
        elif override and override["decision"] in EDIT_DECISIONS:
            raise ValueError(
                f"Review decision {override['decision']!r} requires non-empty corrected_text "
                f"for {file_name!r}"
            )
        else:
            text_train = apply_normalization(
                row["text_punct"], sub_map, preserve_punctuation=True
            )
            text_norm = row["text_normalized"]
            review_status = (
                "approved"
                if override and override["decision"] in {"keep", "approve", "approved"}
                else "unreviewed"
            )

        if not text_train.strip():
            raise ValueError(f"Empty text_train generated for {file_name}")

        disallowed = sorted(set(text_train) - approved_inventory)
        if disallowed:
            raise ValueError(
                f"Disallowed characters in text_train for {file_name}: {disallowed}"
            )

        master_rows.append(
            {
                "file_name": file_name,
                "text_raw": row["text"],
                "text_punct": row["text_punct"],
                "text_normalized": text_norm,
                "text_train": text_train,
                "speaker_id": row["speaker_id"],
                "source_id": row["source_id"],
                "chapter_id": chapter_id,
                "start": row["start"],
                "end": row["end"],
                "duration": row["duration"],
                "split": "unassigned",
                "review_status": review_status,
                "text_source": row["text_source"],
            }
        )

    write_csv_rows(output_path, MASTER_MANIFEST_COLUMNS, master_rows)
    return master_rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare master Amharic TTS manifest.")
    parser.add_argument("--metadata", type=Path, default=Path("final/metadata.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("final"))
    parser.add_argument(
        "--reviews", type=Path, default=Path("data/reviews/review_overrides.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("manifests/master.csv"))
    parser.add_argument(
        "--skip-audio-validation",
        action="store_true",
        help="Skip WAV header and duration checks (not recommended for production).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = prepare_master_manifest(
        metadata_path=args.metadata,
        dataset_root=args.dataset_root,
        reviews_path=args.reviews,
        output_path=args.output,
        validate_audio=not args.skip_audio_validation,
    )
    print(f"Prepared {len(rows)} rows in {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
