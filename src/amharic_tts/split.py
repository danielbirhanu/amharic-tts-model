"""Deterministic chapter-based dataset splitting with leakage checks."""

from __future__ import annotations

import argparse
import collections
from collections.abc import Sequence
from pathlib import Path

from amharic_tts.io_utils import read_csv_rows, write_csv_rows
from amharic_tts.prepare import MASTER_MANIFEST_COLUMNS


def split_manifest(
    *,
    manifest_path: Path,
    validation_chapter: int,
    test_chapter: int,
    output_dir: Path,
) -> dict[str, list[dict[str, object]]]:
    """Split `master.csv` deterministically by chapter into train/validation/test CSVs."""
    if validation_chapter == test_chapter:
        raise ValueError("validation_chapter and test_chapter must be distinct.")

    rows = read_csv_rows(manifest_path)
    if not rows:
        raise ValueError(f"Master manifest is empty: {manifest_path}")

    available_chapters = {int(row["chapter_id"]) for row in rows}
    for target_name, target_ch in (
        ("validation", validation_chapter),
        ("test", test_chapter),
    ):
        if target_ch not in available_chapters:
            raise ValueError(
                f"Configured {target_name} chapter {target_ch} not found in manifest "
                f"(available: {sorted(available_chapters)})"
            )

    splits: dict[str, list[dict[str, object]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }
    seen_files: set[str] = set()
    norm_to_splits: dict[str, set[str]] = collections.defaultdict(set)

    for row in rows:
        file_name = row["file_name"]
        if file_name in seen_files:
            raise ValueError(f"Duplicate file_name in master manifest: {file_name}")
        seen_files.add(file_name)

        chapter_id = int(row["chapter_id"])
        if chapter_id == validation_chapter:
            split_name = "validation"
        elif chapter_id == test_chapter:
            split_name = "test"
        else:
            split_name = "train"

        norm_to_splits[row["text_normalized"]].add(split_name)
        updated = dict(row)
        updated["split"] = split_name
        splits[split_name].append(updated)

    cross_split_dups = {
        text: sorted(sp) for text, sp in norm_to_splits.items() if len(sp) > 1
    }
    if cross_split_dups:
        raise ValueError(
            "Normalized duplicate text crosses split boundaries: "
            f"{cross_split_dups}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "validation", "test"):
        write_csv_rows(
            output_dir / f"{split_name}.csv",
            MASTER_MANIFEST_COLUMNS,
            splits[split_name],
        )

    return splits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Split master manifest by chapter.")
    parser.add_argument("--manifest", type=Path, default=Path("manifests/master.csv"))
    parser.add_argument("--validation-chapter", type=int, default=6)
    parser.add_argument("--test-chapter", type=int, default=18)
    parser.add_argument("--output-dir", type=Path, default=Path("manifests"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    splits = split_manifest(
        manifest_path=args.manifest,
        validation_chapter=args.validation_chapter,
        test_chapter=args.test_chapter,
        output_dir=args.output_dir,
    )
    summary_parts = []
    for name in ("train", "validation", "test"):
        dur_min = sum(float(r["duration"]) for r in splits[name]) / 60.0
        summary_parts.append(f"{name}={len(splits[name])} ({dur_min:.2f}m)")
    print("Split complete: " + ", ".join(summary_parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
