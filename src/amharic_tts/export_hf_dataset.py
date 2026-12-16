"""Export split manifests into a Hugging Face audiofolder dataset (16 kHz for MMS)."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from amharic_tts.io_utils import (
    DEFAULT_DURATION_TOLERANCE_SEC,
    inspect_wav,
    read_csv_rows,
    write_csv_rows,
    write_json,
)

HF_AUDIOFOLDER_COLUMNS: tuple[str, ...] = (
    "file_name",
    "text",
    "text_raw",
    "chapter_id",
    "speaker_id",
    "duration",
)


def _resample_wav_16k(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-sample_fmt",
                "s16",
                str(dst),
            ],
            check=True,
        )
        return

    from math import gcd

    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(src), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16_000:
        g = gcd(int(sr), 16_000)
        audio = resample_poly(audio, 16_000 // g, int(sr) // g)
    sf.write(str(dst), audio, 16_000, subtype="PCM_16")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_audiofolder(
    *,
    manifests_dir: Path,
    dataset_root: Path,
    output_dir: Path,
    resample_16k: bool = True,
    duration_tolerance_sec: float = DEFAULT_DURATION_TOLERANCE_SEC,
) -> dict[str, object]:
    """Export `train.csv`, `validation.csv`, and `test.csv` as an HF `audiofolder` tree."""
    resolved_out = output_dir.resolve()
    resolved_root = dataset_root.resolve()
    if resolved_out == resolved_root or resolved_root in resolved_out.parents:
        raise ValueError(
            f"Refusing to write inside immutable dataset root {dataset_root}: {output_dir}"
        )

    split_counts: dict[str, int] = {}
    manifest_hashes: dict[str, str] = {}

    for split_name in ("train", "validation", "test"):
        manifest_path = manifests_dir / f"{split_name}.csv"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing split manifest: {manifest_path}")
        manifest_hashes[manifest_path.name] = _sha256_file(manifest_path)

        rows = read_csv_rows(manifest_path)
        split_dir = output_dir / split_name
        audio_dir = split_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        hf_rows: list[dict[str, object]] = []
        for row in rows:
            src_wav = dataset_root / row["file_name"]
            if not src_wav.is_file():
                raise FileNotFoundError(f"Missing source audio: {src_wav}")

            dst_rel = Path("audio") / Path(row["file_name"]).name
            dst_wav = split_dir / dst_rel

            if resample_16k:
                _resample_wav_16k(src_wav, dst_wav)
                ch, sw, sr, wav_dur = inspect_wav(dst_wav)
                if (ch, sw, sr) != (1, 2, 16_000):
                    raise ValueError(
                        f"Resampled WAV format mismatch for {dst_wav}: ch={ch}, sw={sw}, sr={sr}"
                    )
                expected_dur = float(row["duration"])
                if abs(wav_dur - expected_dur) > duration_tolerance_sec:
                    raise ValueError(
                        f"Resampled duration mismatch for {dst_wav}: "
                        f"{wav_dur:.3f}s vs {expected_dur:.3f}s"
                    )
            else:
                shutil.copy2(src_wav, dst_wav)

            hf_rows.append(
                {
                    "file_name": dst_rel.as_posix(),
                    "text": row["text_train"],
                    "text_raw": row["text_raw"],
                    "chapter_id": row["chapter_id"],
                    "speaker_id": row["speaker_id"],
                    "duration": row["duration"],
                }
            )

        write_csv_rows(split_dir / "metadata.csv", HF_AUDIOFOLDER_COLUMNS, hf_rows)
        split_counts[split_name] = len(hf_rows)

    summary: dict[str, object] = {
        "sample_rate": 16000 if resample_16k else 24000,
        "splits": split_counts,
        "manifest_sha256": manifest_hashes,
    }
    write_json(output_dir / "dataset_info.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Amharic TTS splits to Hugging Face audiofolder format."
    )
    parser.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--dataset-root", type=Path, default=Path("final"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed/mms_16k")
    )
    parser.add_argument(
        "--no-resample",
        action="store_true",
        help="Copy source 24 kHz WAVs instead of resampling to 16 kHz.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = export_audiofolder(
        manifests_dir=args.manifests_dir,
        dataset_root=args.dataset_root,
        output_dir=args.output_dir,
        resample_16k=not args.no_resample,
    )
    print(f"Exported HF dataset to {args.output_dir}: {summary['splits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
