"""Tests for Track A fine-tuning config, HF dataset exporter, and training notebook."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import pytest
import yaml

from amharic_tts.export_hf_dataset import export_audiofolder
from amharic_tts.io_utils import read_csv_rows, write_csv_rows


def _write_wav_24k(path: Path, duration_sec: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 24_000
    n_frames = int(round(duration_sec * sr))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_frames)


def test_mms_finetune_config_valid() -> None:
    cfg = yaml.safe_load(Path("configs/mms_finetune.yaml").read_text(encoding="utf-8"))
    assert cfg["framework"]["commit"] == "6f3f51f4d667f5c3eef89484d151ffd39d2c2b89"
    assert cfg["data"]["sample_rate"] == 16000
    assert cfg["training"]["learning_rate"] == pytest.approx(2.0e-5)
    assert cfg["evaluation"]["asr_model"] == "agkphysics/wav2vec2-large-xlsr-53-amharic"


def test_train_notebook_valid_json() -> None:
    nb = json.loads(Path("notebooks/train_mms.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 8


def test_export_audiofolder_resamples_to_16k(tmp_path: Path) -> None:
    dataset_root = tmp_path / "final"
    manifests_dir = tmp_path / "manifests"
    out_dir = tmp_path / "mms_16k"

    columns = [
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
    ]
    for split in ("train", "validation", "test"):
        rel = f"audio/{split}_01.wav"
        _write_wav_24k(dataset_root / rel, duration_sec=1.5)
        write_csv_rows(
            manifests_dir / f"{split}.csv",
            columns,
            [
                {
                    "file_name": rel,
                    "text_raw": "ሰላም",
                    "text_punct": "ሰላም።",
                    "text_normalized": "ሰላም",
                    "text_train": "ሰላም።",
                    "speaker_id": "narrator_01",
                    "source_id": "subcon",
                    "chapter_id": "1",
                    "start": "0",
                    "end": "1.5",
                    "duration": "1.5",
                    "split": split,
                    "review_status": "unreviewed",
                    "text_source": "asr_only",
                }
            ],
        )

    summary = export_audiofolder(
        manifests_dir=manifests_dir,
        dataset_root=dataset_root,
        output_dir=out_dir,
        resample_16k=True,
    )
    assert summary["sample_rate"] == 16000
    assert summary["splits"] == {"train": 1, "validation": 1, "test": 1}
    assert (out_dir / "dataset_info.json").is_file()

    train_meta = read_csv_rows(out_dir / "train" / "metadata.csv")
    assert len(train_meta) == 1
    assert train_meta[0]["file_name"] == "audio/train_01.wav"
    assert train_meta[0]["text"] == "ሰላም።"

    with wave.open(str(out_dir / "train" / "audio" / "train_01.wav"), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 16_000)
