"""Tests for Milestone 3 challenge texts, synthesis helpers, and evaluation logic."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from amharic_tts.evaluate import compute_cer_wer, evaluate_directory, normalize_for_asr
from amharic_tts.io_utils import read_csv_rows, write_csv_rows
from amharic_tts.synthesize import load_texts_file, preprocess_text, save_pcm16_wav


def test_challenge_texts_manifest_coverage() -> None:
    chal_path = Path("manifests/challenge_texts.csv")
    assert chal_path.is_file()
    rows = read_csv_rows(chal_path)
    assert len(rows) >= 60

    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))

    all_text = "".join(r["text"] for r in rows)
    for punct in ("።", "፣", "፤", "፦", "?"):
        assert punct in all_text

    rare_chars = ("ሿ", "ቫ", "ቬ", "ኟ", "ኡ", "ዠ", "ዡ", "ዤ", "ጇ", "ጬ", "ጯ", "ጳ", "ጴ", "ፑ", "ፔ")
    for ch in rare_chars:
        assert ch in all_text

    meta_path = Path("final/metadata.csv")
    if meta_path.is_file():
        meta_texts = {r["text"] for r in read_csv_rows(meta_path)}
        assert not any(r["text"] in meta_texts for r in rows)


def test_preprocess_text_and_load_texts(tmp_path: Path) -> None:
    assert preprocess_text("መጽሐፍ።", punct_mode="preserve", apply_normalizer=True) == "መጽሀፍ።"
    assert preprocess_text("ሰላም፣ ዓለም።", punct_mode="ascii", apply_normalizer=True) == "ሰላም, ኣለም."
    assert preprocess_text("ሰላም።", punct_mode="strip") == "ሰላም"

    txt_file = tmp_path / "prompts.txt"
    txt_file.write_text("አንድ።\n\nሁለት?\n", encoding="utf-8")
    loaded_txt = load_texts_file(txt_file)
    assert [x["text"] for x in loaded_txt] == ["አንድ።", "ሁለት?"]

    csv_file = tmp_path / "prompts.csv"
    write_csv_rows(
        csv_file,
        ["file_name", "text_train", "category"],
        [{"file_name": "audio/x.wav", "text_train": "ሦስት።", "category": "test"}],
    )
    loaded_csv = load_texts_file(csv_file)
    assert loaded_csv == [{"id": "x", "category": "test", "text": "ሦስት።"}]


def test_save_pcm16_wav_and_evaluate_skip_asr(tmp_path: Path) -> None:
    texts_csv = tmp_path / "texts.csv"
    write_csv_rows(
        texts_csv,
        ["id", "category", "text"],
        [
            {"id": "ok_clip", "category": "short", "text": "ሰላም ነህ?"},
            {"id": "short_clip", "category": "short", "text": "አዎ።"},
            {"id": "silent_clip", "category": "short", "text": "እሺ።"},
            {"id": "missing_clip", "category": "short", "text": "ሌላ።"},
        ],
    )

    wavs_dir = tmp_path / "wavs"
    t = np.linspace(0, 1.0, 16_000, endpoint=False, dtype=np.float32)
    tone = 0.25 * np.sin(2 * np.pi * 220.0 * t)
    save_pcm16_wav(wavs_dir / "ok_clip.wav", tone, 16_000)
    save_pcm16_wav(wavs_dir / "short_clip.wav", tone[:1600], 16_000)  # 0.1s
    save_pcm16_wav(wavs_dir / "silent_clip.wav", np.zeros(16_000, dtype=np.float32), 16_000)

    with wave.open(str(wavs_dir / "ok_clip.wav"), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, 16_000)

    out_dir = tmp_path / "eval_out"
    summary = evaluate_directory(
        texts_path=texts_csv,
        wavs_dir=wavs_dir,
        output_dir=out_dir,
        asr_model_id=None,
    )
    assert summary["total_items"] == 4
    assert summary["failed_count"] == 3
    assert summary["failed_ids"] == ["short_clip", "silent_clip", "missing_clip"]
    assert (out_dir / "eval_per_utterance.csv").is_file()
    assert (out_dir / "eval_summary.json").is_file()


def test_normalize_for_asr_and_cer_wer() -> None:
    assert normalize_for_asr("መጽሐፍ፣   ዓለም።") == "መጽሀፍ ኣለም"
    cer, wer = compute_cer_wer(["ሰላም ኣለም"], ["ሰላም ኣለም"])
    assert cer == 0.0
    assert wer == 0.0

    cer2, wer2 = compute_cer_wer(["ሰላም ኣለም"], ["ሰላም ሀለም"])
    assert 0.0 < cer2 < 0.2
    assert wer2 == 0.5


def test_colab_notebook_valid_json() -> None:
    nb_path = Path("notebooks/baseline_spike.ipynb")
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
