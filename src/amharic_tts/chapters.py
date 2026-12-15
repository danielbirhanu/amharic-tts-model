"""Deterministic chapter boundary detection for the prepared audiobook metadata."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

CHAPTER_BOUNDARY_PREFIX = "ምዕራፍ "
EXPLICIT_CHAPTER_BOUNDARY_FILES = frozenset({"audio/subcon_000983.wav"})


def is_chapter_boundary(row: Mapping[str, str], index: int) -> bool:
    """Return True if row at `index` starts a new chapter (chapters 2..N)."""
    if index <= 0:
        return False
    raw_text = (row.get("text") or row.get("text_raw") or "").strip()
    return raw_text.startswith(CHAPTER_BOUNDARY_PREFIX) or (
        row["file_name"] in EXPLICIT_CHAPTER_BOUNDARY_FILES
    )


def assign_chapters(rows: Sequence[Mapping[str, str]]) -> list[int]:
    """Assign sequential 1-based chapter IDs across ordered audiobook metadata rows."""
    if not rows:
        return []
    chapter_ids: list[int] = []
    current_chapter = 1
    for index, row in enumerate(rows):
        if is_chapter_boundary(row, index):
            current_chapter += 1
        chapter_ids.append(current_chapter)
    return chapter_ids
