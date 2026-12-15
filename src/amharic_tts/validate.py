"""Automated dataset and split integrity checks (Milestone 2 completion gate)."""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sequence
from pathlib import Path

from amharic_tts.io_utils import read_csv_rows, validate_audio_row
from amharic_tts.normalize import derive_substitution_map
from amharic_tts.prepare import build_approved_inventory, load_review_overrides


def validate_manifests(
    *,
    metadata_path: Path,
    dataset_root: Path,
    manifests_dir: Path,
    reviews_path: Path | None,
    validation_chapter: int = 6,
    test_chapter: int = 18,
) -> list[str]:
    """Run all automated checks on generated manifests and return any error messages."""
    errors: list[str] = []

    source_rows = read_csv_rows(metadata_path)
    sub_map = derive_substitution_map(source_rows)
    approved_inventory = build_approved_inventory(source_rows, sub_map)
    valid_source_files = {row["file_name"] for row in source_rows}

    if reviews_path is not None:
        try:
            load_review_overrides(reviews_path, valid_source_files)
        except ValueError as exc:
            errors.append(str(exc))

    split_files: dict[str, set[str]] = {}
    norm_to_splits: dict[str, set[str]] = collections.defaultdict(set)

    for split_name in ("train", "validation", "test"):
        split_path = manifests_dir / f"{split_name}.csv"
        if not split_path.is_file():
            errors.append(f"Missing split manifest: {split_path}")
            continue

        rows = read_csv_rows(split_path)
        split_files[split_name] = set()

        for row in rows:
            file_name = row["file_name"]
            if file_name in split_files[split_name]:
                errors.append(f"Duplicate file_name inside {split_name}: {file_name}")
            split_files[split_name].add(file_name)

            _, audio_errs = validate_audio_row(dataset_root, row)
            for err in audio_errs:
                errors.append(f"{split_name}:{file_name}:{err}")

            text_train = row["text_train"]
            if not text_train.strip():
                errors.append(f"Empty text_train in {split_name}: {file_name}")

            bad_chars = sorted(set(text_train) - approved_inventory)
            if bad_chars:
                errors.append(
                    f"Unapproved chars in {split_name}:{file_name}: {bad_chars}"
                )

            norm_to_splits[row["text_normalized"]].add(split_name)

            ch_id = int(row["chapter_id"])
            if split_name == "train" and ch_id in {validation_chapter, test_chapter}:
                errors.append(
                    f"Held-out chapter {ch_id} present in train: {file_name}"
                )
            elif split_name == "validation" and ch_id != validation_chapter:
                errors.append(
                    f"Unexpected chapter {ch_id} in validation: {file_name}"
                )
            elif split_name == "test" and ch_id != test_chapter:
                errors.append(f"Unexpected chapter {ch_id} in test: {file_name}")

    for s1, s2 in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = split_files.get(s1, set()) & split_files.get(s2, set())
        if overlap:
            errors.append(f"Files shared between {s1} and {s2}: {sorted(overlap)}")

    for text_norm, splits in norm_to_splits.items():
        if len(splits) > 1:
            errors.append(
                f"Normalized text crosses splits {sorted(splits)}: {text_norm!r}"
            )

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate generated TTS manifests.")
    parser.add_argument("--metadata", type=Path, default=Path("final/metadata.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("final"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    parser.add_argument(
        "--reviews", type=Path, default=Path("data/reviews/review_overrides.csv")
    )
    parser.add_argument("--validation-chapter", type=int, default=6)
    parser.add_argument("--test-chapter", type=int, default=18)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    errors = validate_manifests(
        metadata_path=args.metadata,
        dataset_root=args.dataset_root,
        manifests_dir=args.manifests_dir,
        reviews_path=args.reviews,
        validation_chapter=args.validation_chapter,
        test_chapter=args.test_chapter,
    )
    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return 1
    print("All manifest validation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
