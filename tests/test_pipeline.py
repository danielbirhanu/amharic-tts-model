"""End-to-end tests for audit, prepare, split, and validation."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from amharic_tts.audit import run_audit
from amharic_tts.io_utils import read_csv_rows, write_csv_rows
from amharic_tts.prepare import prepare_master_manifest
from amharic_tts.split import split_manifest
from amharic_tts.validate import validate_manifests


def _write_silence_wav(path: Path, duration_sec: float, sr: int = 24_000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(round(duration_sec * sr))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_frames)


def _create_synthetic_dataset(root: Path) -> Path:
    rows = [
        {
            "file_name": "audio/c1_01.wav",
            "text": "መጽሐፍ አንድ",
            "text_punct": "መጽሐፍ አንድ።",
            "text_normalized": "መጽሀፍ አንድ",
            "speaker_id": "narrator_01",
            "source_id": "subcon",
            "start": "0.0",
            "end": "2.0",
            "duration": "2.0",
            "text_source": "asr_only",
        },
        {
            "file_name": "audio/c1_02.wav",
            "text": "ሁለተኛ ዓረፍተ ነገር",
            "text_punct": "ሁለተኛ ዓረፍተ ነገር",
            "text_normalized": "ሁለተኛ ኣረፍተ ነገር",
            "speaker_id": "narrator_01",
            "source_id": "subcon",
            "start": "2.0",
            "end": "4.0",
            "duration": "2.0",
            "text_source": "asr_only",
        },
        {
            "file_name": "audio/c2_01.wav",
            "text": "ምዕራፍ ሁለት",
            "text_punct": "ምዕራፍ ሁለት፦",
            "text_normalized": "ምእራፍ ሁለት",
            "speaker_id": "narrator_01",
            "source_id": "subcon",
            "start": "4.0",
            "end": "6.5",
            "duration": "2.5",
            "text_source": "asr_only",
        },
        {
            "file_name": "audio/c3_01.wav",
            "text": "ምዕራፍ ሶስት",
            "text_punct": "ምዕራፍ ሶስት።",
            "text_normalized": "ምእራፍ ሶስት",
            "speaker_id": "narrator_01",
            "source_id": "subcon",
            "start": "6.5",
            "end": "9.0",
            "duration": "2.5",
            "text_source": "asr_only",
        },
    ]
    for row in rows:
        _write_silence_wav(root / row["file_name"], float(row["duration"]))

    meta_path = root / "metadata.csv"
    write_csv_rows(
        meta_path,
        [
            "file_name",
            "text",
            "text_punct",
            "text_normalized",
            "speaker_id",
            "source_id",
            "start",
            "end",
            "duration",
            "text_source",
        ],
        rows,
    )
    return meta_path


def test_full_pipeline_deterministic_and_overrides(tmp_path: Path) -> None:
    dataset_root = tmp_path / "final"
    metadata_path = _create_synthetic_dataset(dataset_root)

    reviews_override = tmp_path / "reviews" / "review_overrides.csv"
    write_csv_rows(
        reviews_override,
        ["file_name", "decision", "corrected_text", "notes"],
        [
            {
                "file_name": "audio/c1_02.wav",
                "decision": "edit",
                "corrected_text": "ሁለተኛ ዓረፍተ ነገር።",
                "notes": "added period",
            }
        ],
    )

    report_dir = tmp_path / "reports"
    review_sheet = tmp_path / "reviews" / "text_review.csv"
    summary = run_audit(
        metadata_path=metadata_path,
        dataset_root=dataset_root,
        report_dir=report_dir,
        reviews_output=review_sheet,
    )
    assert summary["total_clips"] == 4
    assert summary["chapter_count"] == 3
    assert (report_dir / "summary.json").is_file()
    assert (report_dir / "suspicious_clips.csv").is_file()
    assert (report_dir / "character_inventory.csv").is_file()
    assert (report_dir / "duration_distribution.csv").is_file()
    assert review_sheet.is_file()

    manifests_dir = tmp_path / "manifests"
    master_path = manifests_dir / "master.csv"
    prepare_master_manifest(
        metadata_path=metadata_path,
        dataset_root=dataset_root,
        reviews_path=reviews_override,
        output_path=master_path,
    )
    split_manifest(
        manifest_path=master_path,
        validation_chapter=2,
        test_chapter=3,
        output_dir=manifests_dir,
    )
    first_train = (manifests_dir / "train.csv").read_text(encoding="utf-8")

    # Regenerate identically.
    prepare_master_manifest(
        metadata_path=metadata_path,
        dataset_root=dataset_root,
        reviews_path=reviews_override,
        output_path=master_path,
    )
    split_manifest(
        manifest_path=master_path,
        validation_chapter=2,
        test_chapter=3,
        output_dir=manifests_dir,
    )
    assert (manifests_dir / "train.csv").read_text(encoding="utf-8") == first_train

    errors = validate_manifests(
        metadata_path=metadata_path,
        dataset_root=dataset_root,
        manifests_dir=manifests_dir,
        reviews_path=reviews_override,
        validation_chapter=2,
        test_chapter=3,
    )
    assert errors == []

    train_rows = read_csv_rows(manifests_dir / "train.csv")
    assert len(train_rows) == 2
    edited = [r for r in train_rows if r["file_name"] == "audio/c1_02.wav"][0]
    assert edited["review_status"] == "corrected"
    assert edited["text_train"] == "ሁለተኛ ኣረፍተ ነገር።"


def test_prepare_refuses_writing_inside_dataset_root(tmp_path: Path) -> None:
    dataset_root = tmp_path / "final"
    metadata_path = _create_synthetic_dataset(dataset_root)
    with pytest.raises(ValueError, match="Refusing to write inside immutable dataset root"):
        prepare_master_manifest(
            metadata_path=metadata_path,
            dataset_root=dataset_root,
            reviews_path=None,
            output_path=dataset_root / "master.csv",
        )


def test_prepare_rejects_unknown_override_file(tmp_path: Path) -> None:
    dataset_root = tmp_path / "final"
    metadata_path = _create_synthetic_dataset(dataset_root)
    bad_override = tmp_path / "overrides.csv"
    write_csv_rows(
        bad_override,
        ["file_name", "decision", "corrected_text", "notes"],
        [{"file_name": "audio/missing.wav", "decision": "drop", "corrected_text": "", "notes": ""}],
    )
    with pytest.raises(ValueError, match="unknown file_name"):
        prepare_master_manifest(
            metadata_path=metadata_path,
            dataset_root=dataset_root,
            reviews_path=bad_override,
            output_path=tmp_path / "master.csv",
        )


def test_split_rejects_cross_split_duplicate(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    master_path = manifests_dir / "master.csv"
    write_csv_rows(
        master_path,
        [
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
        ],
        [
            {
                "file_name": "audio/a.wav",
                "text_raw": "ሰላም",
                "text_punct": "ሰላም።",
                "text_normalized": "ሰላም",
                "text_train": "ሰላም።",
                "speaker_id": "narrator_01",
                "source_id": "subcon",
                "chapter_id": "1",
                "start": "0",
                "end": "2",
                "duration": "2.0",
                "split": "unassigned",
                "review_status": "unreviewed",
                "text_source": "asr_only",
            },
            {
                "file_name": "audio/b.wav",
                "text_raw": "ሰላም",
                "text_punct": "ሰላም።",
                "text_normalized": "ሰላም",
                "text_train": "ሰላም።",
                "speaker_id": "narrator_01",
                "source_id": "subcon",
                "chapter_id": "6",
                "start": "2",
                "end": "4",
                "duration": "2.0",
                "split": "unassigned",
                "review_status": "unreviewed",
                "text_source": "asr_only",
            },
            {
                "file_name": "audio/c.wav",
                "text_raw": "ሌላ",
                "text_punct": "ሌላ።",
                "text_normalized": "ሌላ",
                "text_train": "ሌላ።",
                "speaker_id": "narrator_01",
                "source_id": "subcon",
                "chapter_id": "18",
                "start": "4",
                "end": "6",
                "duration": "2.0",
                "split": "unassigned",
                "review_status": "unreviewed",
                "text_source": "asr_only",
            },
        ],
    )
    with pytest.raises(ValueError, match="crosses split boundaries"):
        split_manifest(
            manifest_path=master_path,
            validation_chapter=6,
            test_chapter=18,
            output_dir=manifests_dir,
        )
