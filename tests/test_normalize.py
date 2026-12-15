"""Tests for orthographic normalization derivation and punctuation handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from amharic_tts.io_utils import read_csv_rows
from amharic_tts.normalize import (
    apply_normalization,
    derive_substitution_map,
    has_internal_sentence_punctuation,
    has_terminal_punctuation,
    strip_punctuation,
)


def test_derive_substitution_map_and_apply_synthetic() -> None:
    rows = [
        {
            "file_name": "audio/a.wav",
            "text": "መጽሐፍ ኃይል ዓለም",
            "text_normalized": "መጽሀፍ ሃይል ኣለም",
        },
        {
            "file_name": "audio/b.wav",
            "text": "ፀሐይ ምዕራፍ ፃፈ",
            "text_normalized": "ጸሀይ ምእራፍ ጻፈ",
        },
    ]
    sub_map = derive_substitution_map(rows)
    assert sub_map == {
        "ሐ": "ሀ",
        "ኃ": "ሃ",
        "ዓ": "ኣ",
        "ዕ": "እ",
        "ፀ": "ጸ",
        "ፃ": "ጻ",
    }

    punct_text = "መጽሐፍ ኃይል፣ ዓለም።"
    train_text = apply_normalization(punct_text, sub_map, preserve_punctuation=True)
    assert train_text == "መጽሀፍ ሃይል፣ ኣለም።"
    assert strip_punctuation(train_text) == "መጽሀፍ ሃይል ኣለም"


def test_derive_substitution_map_rejects_conflict() -> None:
    rows = [
        {"file_name": "a.wav", "text": "ሐ", "text_normalized": "ሀ"},
        {"file_name": "b.wav", "text": "ሐ", "text_normalized": "ሃ"},
    ]
    with pytest.raises(ValueError, match="Conflicting substitution"):
        derive_substitution_map(rows)


def test_punctuation_helpers() -> None:
    assert has_terminal_punctuation("ሰላም።")
    assert has_terminal_punctuation("እንዴት?")
    assert has_terminal_punctuation("ሰላም፣")
    assert not has_terminal_punctuation("ሰላም")
    assert has_internal_sentence_punctuation("የመጀመሪያ። ሁለተኛ።")
    assert not has_internal_sentence_punctuation("የመጀመሪያ፣ ሁለተኛ።")


def test_real_dataset_normalization_invariants() -> None:
    meta_path = Path("final/metadata.csv")
    if not meta_path.is_file():
        pytest.skip("final/metadata.csv not present")
    rows = read_csv_rows(meta_path)
    sub_map = derive_substitution_map(rows)
    assert len(sub_map) == 9
    for row in rows:
        train = apply_normalization(row["text_punct"], sub_map, preserve_punctuation=True)
        assert strip_punctuation(train) == row["text_normalized"]
