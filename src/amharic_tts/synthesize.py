"""MMS/VITS synthesis and text-frontend probing (intended for Colab/GPU execution)."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
import wave
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from amharic_tts.io_utils import read_csv_rows, write_csv_rows, write_json
from amharic_tts.normalize import APPROVED_PUNCTUATION, apply_normalization, strip_punctuation

DEFAULT_ETHIOPIC_SUB_MAP: dict[str, str] = {
    "ሐ": "ሀ",
    "ሔ": "ሄ",
    "ኃ": "ሃ",
    "ዑ": "ኡ",
    "ዓ": "ኣ",
    "ዕ": "እ",
    "ፀ": "ጸ",
    "ፁ": "ጹ",
    "ፃ": "ጻ",
}

ETHIOPIC_TO_ASCII_PUNCT: dict[str, str] = {
    "።": ".",
    "፣": ",",
    "፤": ";",
    "፦": ":",
    "?": "?",
}


def load_texts_file(path: Path) -> list[dict[str, str]]:
    """Load synthesis prompts from a CSV manifest or plain newline-delimited text file."""
    if path.suffix.lower() == ".csv":
        rows = read_csv_rows(path)
        items: list[dict[str, str]] = []
        for idx, row in enumerate(rows, start=1):
            text = (
                row.get("text_train")
                or row.get("text_punct")
                or row.get("text")
                or row.get("text_raw")
                or ""
            ).strip()
            if not text:
                continue
            item_id = row.get("id") or (
                Path(row["file_name"]).stem
                if row.get("file_name")
                else f"utt_{idx:04d}"
            )
            items.append(
                {
                    "id": item_id,
                    "category": row.get("category", ""),
                    "text": text,
                }
            )
        return items

    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        {"id": f"utt_{idx:04d}", "category": "", "text": line.strip()}
        for idx, line in enumerate(lines, start=1)
        if line.strip()
    ]


def preprocess_text(
    text: str,
    *,
    punct_mode: str = "preserve",
    apply_normalizer: bool = False,
    sub_map: Mapping[str, str] = DEFAULT_ETHIOPIC_SUB_MAP,
) -> str:
    """Apply optional orthographic normalization and punctuation mode transform."""
    processed = text.strip()
    if apply_normalizer:
        processed = apply_normalization(processed, sub_map, preserve_punctuation=True)

    if punct_mode == "preserve":
        return processed
    if punct_mode == "ascii":
        return "".join(ETHIOPIC_TO_ASCII_PUNCT.get(ch, ch) for ch in processed)
    if punct_mode == "strip":
        return strip_punctuation(processed)
    raise ValueError(f"Unsupported punct_mode: {punct_mode!r}")


def create_romanizer() -> tuple[Callable[[str], str], str]:
    """Return a `(romanize_fn, backend_description)` tuple using `uroman`."""
    try:
        import uroman as ur  # type: ignore[import-not-found]

        inst = ur.Uroman()
        version = getattr(ur, "__version__", "unknown")
        return (lambda s: inst.romanize_string(s).strip()), f"python-uroman:{version}"
    except ImportError:
        pass

    uroman_dir = os.environ.get("UROMAN")
    if uroman_dir:
        script_path = Path(uroman_dir) / "bin" / "uroman.pl"
        if script_path.is_file():
            def _perl_romanize(text: str) -> str:
                proc = subprocess.run(
                    ["perl", str(script_path)],
                    input=text,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return proc.stdout.strip()

            return _perl_romanize, f"perl-uroman:{script_path}"

    raise RuntimeError(
        "uroman is required for facebook/mms-tts-amh synthesis. "
        "Install Colab/GPU dependencies (`pip install -r requirements-gpu.txt`) "
        "or set UROMAN to an isi-nlp/uroman checkout."
    )


def save_pcm16_wav(path: Path, waveform: Any, sample_rate: int) -> float:
    """Write a float [-1, 1] 1D waveform array as mono 16-bit PCM WAV and return duration."""
    import numpy as np

    arr = np.asarray(waveform, dtype=np.float32).squeeze()
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D waveform, got shape {arr.shape}")
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return len(pcm16) / float(sample_rate) if sample_rate > 0 else 0.0


def probe_frontend(tokenizer: Any, romanize_fn: Callable[[str], str]) -> dict[str, object]:
    """Probe how Ethiopic punctuation and normalized chars behave in uroman + tokenizer."""
    unk_id = getattr(tokenizer, "unk_token_id", None)

    def _inspect_sample(sample: str) -> dict[str, object]:
        rom = romanize_fn(sample)
        encoded = tokenizer(rom)
        ids = list(encoded["input_ids"])
        tokens = tokenizer.convert_ids_to_tokens(ids)
        return {
            "input": sample,
            "romanized": rom,
            "token_ids": ids,
            "tokens": tokens,
            "has_unk": unk_id in ids if unk_id is not None else False,
        }

    punct_probe = {
        mark: _inspect_sample(f"ሰላም{mark} ዓለም") for mark in APPROVED_PUNCTUATION
    }
    ascii_probe = {
        mark: _inspect_sample(f"ሰላም{ascii_mark} ዓለም")
        for mark, ascii_mark in ETHIOPIC_TO_ASCII_PUNCT.items()
    }
    norm_pair_probe = {
        f"{src}->{dst}": {
            "raw_romanized": romanize_fn(src),
            "norm_romanized": romanize_fn(dst),
            "identical_after_uroman": romanize_fn(src) == romanize_fn(dst),
        }
        for src, dst in sorted(DEFAULT_ETHIOPIC_SUB_MAP.items())
    }
    return {
        "punctuation_ethiopic": punct_probe,
        "punctuation_ascii_mapped": ascii_probe,
        "normalization_pairs": norm_pair_probe,
    }


def _resolve_device(requested: str) -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def run_synthesis(
    *,
    model_id: str,
    items: Sequence[Mapping[str, str]],
    output_dir: Path,
    device: str = "auto",
    seed: int = 42,
    punct_mode: str = "preserve",
    apply_normalizer: bool = False,
    noise_scale: float | None = None,
    noise_scale_w: float | None = None,
    speaking_rate: float | None = None,
) -> dict[str, object]:
    """Synthesize `items` using a Hugging Face VitsModel + uroman and log metrics."""
    try:
        import torch
        import transformers
        from transformers import AutoTokenizer, VitsModel, set_seed
    except ImportError as exc:
        raise RuntimeError(
            "torch and transformers are required for synthesis. "
            "Run on Google Colab/remote GPU with `pip install -r requirements-gpu.txt`."
        ) from exc

    resolved_device = _resolve_device(device)
    set_seed(seed)
    torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = VitsModel.from_pretrained(model_id).to(resolved_device)
    model.eval()

    if noise_scale is not None:
        model.config.noise_scale = noise_scale
    if noise_scale_w is not None:
        model.config.noise_scale_w = noise_scale_w
    if speaking_rate is not None:
        model.config.speaking_rate = speaking_rate

    is_uroman = bool(getattr(tokenizer, "is_uroman", False))
    if is_uroman:
        romanize_fn, romanizer_backend = create_romanizer()
    else:
        romanize_fn = lambda s: s  # noqa: E731
        romanizer_backend = "none"

    if resolved_device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    sample_rate = int(model.config.sampling_rate)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    wavs_dir = output_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    probe_rows: list[dict[str, object]] = []
    total_audio_sec = 0.0
    total_infer_sec = 0.0

    for item in items:
        item_id = item["id"]
        input_text = preprocess_text(
            item["text"],
            punct_mode=punct_mode,
            apply_normalizer=apply_normalizer,
        )
        romanized = romanize_fn(input_text)
        inputs = tokenizer(romanized, return_tensors="pt")
        input_ids = inputs["input_ids"][0].tolist()
        unk_count = sum(1 for tid in input_ids if unk_id is not None and tid == unk_id)

        inputs_dev = {k: v.to(resolved_device) for k, v in inputs.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            waveform = model(**inputs_dev).waveform[0].detach().cpu().numpy()
        if resolved_device.startswith("cuda"):
            torch.cuda.synchronize()
        infer_sec = time.perf_counter() - t0

        wav_path = wavs_dir / f"{item_id}.wav"
        dur_sec = save_pcm16_wav(wav_path, waveform, sample_rate)
        rtf = infer_sec / dur_sec if dur_sec > 0 else 0.0

        total_audio_sec += dur_sec
        total_infer_sec += infer_sec

        probe_rows.append(
            {
                "id": item_id,
                "category": item.get("category", ""),
                "input_text": input_text,
                "romanized_text": romanized,
                "num_tokens": len(input_ids),
                "unk_count": unk_count,
                "duration_sec": round(dur_sec, 3),
                "infer_sec": round(infer_sec, 4),
                "rtf": round(rtf, 4),
                "wav_path": str(wav_path),
            }
        )

    peak_mem_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if resolved_device.startswith("cuda")
        else 0.0
    )

    frontend_probe = probe_frontend(tokenizer, romanize_fn) if is_uroman else {}
    run_summary: dict[str, object] = {
        "model_id": model_id,
        "device": resolved_device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "tokenizer_class": type(tokenizer).__name__,
        "is_uroman": is_uroman,
        "romanizer_backend": romanizer_backend,
        "sampling_rate": sample_rate,
        "punct_mode": punct_mode,
        "apply_normalizer": apply_normalizer,
        "seed": seed,
        "noise_scale": float(getattr(model.config, "noise_scale", 0.0)),
        "noise_scale_w": float(getattr(model.config, "noise_scale_w", 0.0)),
        "speaking_rate": float(getattr(model.config, "speaking_rate", 1.0)),
        "num_utterances": len(probe_rows),
        "total_audio_sec": round(total_audio_sec, 3),
        "total_infer_sec": round(total_infer_sec, 3),
        "overall_rtf": round(
            total_infer_sec / total_audio_sec if total_audio_sec > 0 else 0.0, 4
        ),
        "peak_gpu_memory_mb": peak_mem_mb,
        "utterances_with_unk": sum(1 for r in probe_rows if int(r["unk_count"]) > 0),
        "frontend_probe": frontend_probe,
    }

    write_csv_rows(
        output_dir / "frontend_probe.csv",
        [
            "id",
            "category",
            "input_text",
            "romanized_text",
            "num_tokens",
            "unk_count",
            "duration_sec",
            "infer_sec",
            "rtf",
            "wav_path",
        ],
        probe_rows,
    )
    write_json(output_dir / "baseline_run.json", run_summary)
    return run_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthesize Amharic text with MMS-TTS.")
    parser.add_argument("--model", default="facebook/mms-tts-amh")
    parser.add_argument("--texts", type=Path, default=Path("manifests/challenge_texts.csv"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/baselines/mms_amh")
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--punct-mode", default="preserve", choices=("preserve", "ascii", "strip")
    )
    parser.add_argument("--apply-normalizer", action="store_true")
    parser.add_argument("--noise-scale", type=float, default=None)
    parser.add_argument("--noise-scale-w", type=float, default=None)
    parser.add_argument("--speaking-rate", type=float, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    items = load_texts_file(args.texts)
    if args.max_items is not None:
        items = items[: args.max_items]
    summary = run_synthesis(
        model_id=args.model,
        items=items,
        output_dir=args.output_dir,
        device=args.device,
        seed=args.seed,
        punct_mode=args.punct_mode,
        apply_normalizer=args.apply_normalizer,
        noise_scale=args.noise_scale,
        noise_scale_w=args.noise_scale_w,
        speaking_rate=args.speaking_rate,
    )
    print(
        f"Synthesized {summary['num_utterances']} utterances "
        f"({summary['total_audio_sec']}s audio, RTF={summary['overall_rtf']}, "
        f"peak_gpu_mb={summary['peak_gpu_memory_mb']}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
