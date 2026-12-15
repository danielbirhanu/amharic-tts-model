"""Shared CSV, JSON, and WAV inspection utilities for dataset preparation."""

from __future__ import annotations

import csv
import json
import wave
from collections.abc import Mapping, Sequence
from pathlib import Path

EXPECTED_AUDIO_CHANNELS = 1
EXPECTED_AUDIO_SAMPLE_RATE = 24_000
EXPECTED_AUDIO_SAMPLE_WIDTH_BYTES = 2
DEFAULT_DURATION_TOLERANCE_SEC = 0.05


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read all rows from a UTF-8 CSV file into a list of dictionaries."""
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, object]],
) -> None:
    """Write rows deterministically to a UTF-8 CSV file using LF line endings."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_json(path: Path, payload: Mapping[str, object]) -> None:
    """Write a JSON report deterministically with readable UTF-8 formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def inspect_wav(path: Path) -> tuple[int, int, int, float]:
    """Return (channels, sample_width_bytes, sample_rate_hz, duration_sec) for a WAV file."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
    duration = n_frames / float(sample_rate) if sample_rate > 0 else 0.0
    return channels, sample_width, sample_rate, duration


def validate_audio_row(
    dataset_root: Path,
    row: Mapping[str, str],
    *,
    expected_channels: int = EXPECTED_AUDIO_CHANNELS,
    expected_sample_rate: int = EXPECTED_AUDIO_SAMPLE_RATE,
    expected_sample_width: int = EXPECTED_AUDIO_SAMPLE_WIDTH_BYTES,
    duration_tolerance_sec: float = DEFAULT_DURATION_TOLERANCE_SEC,
) -> tuple[float | None, list[str]]:
    """Verify a manifest row's WAV exists, matches expected PCM specs, and matches duration."""
    rel_path = row["file_name"]
    wav_path = dataset_root / rel_path
    if not wav_path.is_file():
        return None, [f"missing_audio:{rel_path}"]

    errors: list[str] = []
    channels, sample_width, sample_rate, wav_duration = inspect_wav(wav_path)
    if (channels, sample_width, sample_rate) != (
        expected_channels,
        expected_sample_width,
        expected_sample_rate,
    ):
        errors.append(
            f"format_mismatch:ch={channels},sw={sample_width},sr={sample_rate}"
        )

    csv_duration = float(row["duration"])
    if abs(wav_duration - csv_duration) > duration_tolerance_sec:
        errors.append(
            f"duration_mismatch:csv={csv_duration:.3f},wav={wav_duration:.3f}"
        )
    return wav_duration, errors
