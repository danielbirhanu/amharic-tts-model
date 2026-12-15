"""Automatic evaluation for synthesized Amharic TTS audio (sanity checks + ASR CER/WER)."""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from amharic_tts.io_utils import read_csv_rows, write_csv_rows, write_json
from amharic_tts.normalize import apply_normalization
from amharic_tts.synthesize import DEFAULT_ETHIOPIC_SUB_MAP, load_texts_file

DEFAULT_ASR_MODEL = "drmeeseeks/whisper-medium-v2-amet"
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[።፣፤፦?!.,;:\"'()\[\]«»]+")


def normalize_for_asr(text: str) -> str:
    """Normalize Amharic text for fair CER/WER comparison against ASR hypotheses."""
    normalized = apply_normalization(text, DEFAULT_ETHIOPIC_SUB_MAP, preserve_punctuation=True)
    normalized = _PUNCT_STRIP_RE.sub(" ", normalized)
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def _edit_distance(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> int:
    if not ref_seq:
        return len(hyp_seq)
    if not hyp_seq:
        return len(ref_seq)
    prev = list(range(len(hyp_seq) + 1))
    for r_item in ref_seq:
        curr = [prev[0] + 1]
        for j, h_item in enumerate(hyp_seq, start=1):
            cost = 0 if r_item == h_item else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer_wer(references: Sequence[str], hypotheses: Sequence[str]) -> tuple[float, float]:
    """Compute corpus-level CER and WER across normalized reference/hypothesis pairs."""
    try:
        import jiwer  # type: ignore[import-not-found]

        cer = float(jiwer.cer(list(references), list(hypotheses)))
        wer = float(jiwer.wer(list(references), list(hypotheses)))
        return cer, wer
    except ImportError:
        char_edits = 0
        char_total = 0
        word_edits = 0
        word_total = 0
        for ref, hyp in zip(references, hypotheses, strict=True):
            r_chars = list(ref)
            h_chars = list(hyp)
            char_edits += _edit_distance(r_chars, h_chars)
            char_total += len(r_chars)

            r_words = ref.split()
            h_words = hyp.split()
            word_edits += _edit_distance(r_words, h_words)
            word_total += len(r_words)
        cer = char_edits / char_total if char_total > 0 else 0.0
        wer = word_edits / word_total if word_total > 0 else 0.0
        return cer, wer


def _load_audio_16k(wav_path: Path) -> tuple[np.ndarray, float, float]:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    duration = len(audio) / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) > 0 else 0.0
    if sr != 16_000 and len(audio) > 0:
        from math import gcd

        g = gcd(int(sr), 16_000)
        audio = resample_poly(audio, 16_000 // g, int(sr) // g).astype(np.float32)
    return audio, duration, rms


def _run_whisper_asr(
    audio_arrays: Sequence[np.ndarray],
    asr_model_id: str,
    device: str,
) -> list[str]:
    try:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
    except ImportError as exc:
        raise RuntimeError(
            "torch and transformers are required for ASR evaluation. "
            "Run on Google Colab/GPU or pass --skip-asr for local audio sanity checks."
        ) from exc

    resolved_device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    processor = WhisperProcessor.from_pretrained(asr_model_id)
    model = WhisperForConditionalGeneration.from_pretrained(asr_model_id).to(resolved_device)
    model.eval()

    try:
        forced_ids = processor.get_decoder_prompt_ids(language="amharic", task="transcribe")
    except Exception:
        forced_ids = None

    transcripts: list[str] = []
    for audio in audio_arrays:
        if len(audio) == 0:
            transcripts.append("")
            continue
        feats = processor(audio, sampling_rate=16_000, return_tensors="pt").input_features.to(
            resolved_device
        )
        gen_kwargs = {"forced_decoder_ids": forced_ids} if forced_ids is not None else {}
        with torch.no_grad():
            pred_ids = model.generate(feats, **gen_kwargs)
        text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0]
        transcripts.append(text.strip())
    return transcripts


def evaluate_directory(
    *,
    texts_path: Path,
    wavs_dir: Path,
    output_dir: Path,
    asr_model_id: str | None = DEFAULT_ASR_MODEL,
    device: str = "auto",
    min_duration_sec: float = 0.4,
    min_rms: float = 1e-4,
) -> dict[str, object]:
    """Evaluate generated WAVs against reference texts and write CSV/JSON reports."""
    items = load_texts_file(texts_path)
    probe_path = output_dir / "frontend_probe.csv"
    probe_by_id: dict[str, dict[str, str]] = {}
    if probe_path.is_file():
        probe_by_id = {r["id"]: r for r in read_csv_rows(probe_path)}

    records: list[dict[str, object]] = []
    audio_arrays: list[np.ndarray] = []
    failed_ids: list[str] = []

    for item in items:
        item_id = item["id"]
        wav_path = wavs_dir / f"{item_id}.wav"
        if not wav_path.is_file() and item_id in probe_by_id:
            candidate = Path(probe_by_id[item_id]["wav_path"])
            if candidate.is_file():
                wav_path = candidate

        if not wav_path.is_file():
            failed_ids.append(item_id)
            audio_arrays.append(np.zeros(0, dtype=np.float32))
            records.append(
                {
                    "id": item_id,
                    "category": item.get("category", ""),
                    "status": "missing_wav",
                    "duration_sec": 0.0,
                    "rms": 0.0,
                    "sec_per_char": 0.0,
                    "reference": item["text"],
                    "reference_norm": normalize_for_asr(item["text"]),
                    "asr_hypothesis": "",
                    "asr_hypothesis_norm": "",
                    "cer": "",
                    "wer": "",
                }
            )
            continue

        audio_16k, dur_sec, rms = _load_audio_16k(wav_path)
        audio_arrays.append(audio_16k)
        ref_norm = normalize_for_asr(item["text"])
        char_len = max(len(ref_norm), 1)
        sec_per_char = dur_sec / char_len

        status = "ok"
        if dur_sec < min_duration_sec:
            status = "too_short"
            failed_ids.append(item_id)
        elif rms < min_rms:
            status = "silent"
            failed_ids.append(item_id)

        records.append(
            {
                "id": item_id,
                "category": item.get("category", ""),
                "status": status,
                "duration_sec": round(dur_sec, 3),
                "rms": round(rms, 6),
                "sec_per_char": round(sec_per_char, 4),
                "reference": item["text"],
                "reference_norm": ref_norm,
                "asr_hypothesis": "",
                "asr_hypothesis_norm": "",
                "cer": "",
                "wer": "",
            }
        )

    corpus_cer: float | None = None
    corpus_wer: float | None = None
    if asr_model_id:
        hyps = _run_whisper_asr(audio_arrays, asr_model_id, device)
        refs_norm: list[str] = []
        hyps_norm: list[str] = []
        for rec, hyp in zip(records, hyps, strict=True):
            hyp_norm = normalize_for_asr(hyp)
            rec["asr_hypothesis"] = hyp
            rec["asr_hypothesis_norm"] = hyp_norm
            ref_norm = str(rec["reference_norm"])
            utt_cer, utt_wer = compute_cer_wer([ref_norm], [hyp_norm])
            rec["cer"] = round(utt_cer, 4)
            rec["wer"] = round(utt_wer, 4)
            refs_norm.append(ref_norm)
            hyps_norm.append(hyp_norm)
        corpus_cer, corpus_wer = compute_cer_wer(refs_norm, hyps_norm)

    valid_durs = [float(r["duration_sec"]) for r in records if float(r["duration_sec"]) > 0]
    valid_spc = [float(r["sec_per_char"]) for r in records if float(r["sec_per_char"]) > 0]

    summary: dict[str, object] = {
        "total_items": len(records),
        "failed_count": len(failed_ids),
        "failed_ids": failed_ids,
        "mean_duration_sec": round(sum(valid_durs) / len(valid_durs), 3) if valid_durs else 0.0,
        "mean_sec_per_char": round(sum(valid_spc) / len(valid_spc), 4) if valid_spc else 0.0,
        "asr_model": asr_model_id,
        "corpus_cer": round(corpus_cer, 4) if corpus_cer is not None else None,
        "corpus_wer": round(corpus_wer, 4) if corpus_wer is not None else None,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv_rows(
        output_dir / "eval_per_utterance.csv",
        [
            "id",
            "category",
            "status",
            "duration_sec",
            "rms",
            "sec_per_char",
            "reference",
            "reference_norm",
            "asr_hypothesis",
            "asr_hypothesis_norm",
            "cer",
            "wer",
        ],
        records,
    )
    write_json(output_dir / "eval_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate synthesized Amharic TTS audio.")
    parser.add_argument("--texts", type=Path, default=Path("manifests/challenge_texts.csv"))
    parser.add_argument(
        "--wavs-dir", type=Path, default=Path("outputs/baselines/mms_amh/wavs")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/baselines/mms_amh")
    )
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    parser.add_argument("--skip-asr", action="store_true")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = evaluate_directory(
        texts_path=args.texts,
        wavs_dir=args.wavs_dir,
        output_dir=args.output_dir,
        asr_model_id=None if args.skip_asr else args.asr_model,
        device=args.device,
    )
    print(
        f"Evaluated {summary['total_items']} items "
        f"(failed={summary['failed_count']}, "
        f"CER={summary['corpus_cer']}, WER={summary['corpus_wer']}) -> {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
