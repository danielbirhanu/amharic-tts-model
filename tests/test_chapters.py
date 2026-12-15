"""Tests for deterministic audiobook chapter assignment."""

from __future__ import annotations

import collections
from pathlib import Path

import pytest

from amharic_tts.chapters import assign_chapters
from amharic_tts.io_utils import read_csv_rows


def test_assign_chapters_synthetic_boundaries() -> None:
    rows = [
        {"file_name": "audio/01.wav", "text": "መግቢያ"},
        {"file_name": "audio/02.wav", "text": "ምዕራፍ ሁለት"},
        {"file_name": "audio/03.wav", "text": "በዚህ ምዕራፍ ውስጥ"},
        {"file_name": "audio/subcon_000983.wav", "text": "መጨረሻ ምዕራፍ አስራ አንድ"},
        {"file_name": "audio/05.wav", "text": "ቀጣይ ዓረፍተ ነገር"},
    ]
    assert assign_chapters(rows) == [1, 2, 2, 3, 3]


def test_real_dataset_chapters_1_to_20() -> None:
    meta_path = Path("final/metadata.csv")
    if not meta_path.is_file():
        pytest.skip("final/metadata.csv not present")
    rows = read_csv_rows(meta_path)
    chapters = assign_chapters(rows)
    assert chapters == sorted(chapters)
    assert min(chapters) == 1
    assert max(chapters) == 20
    counts = collections.Counter(chapters)
    assert counts[6] == 136
    assert counts[18] == 175
