#!/usr/bin/env python3
"""Отбирает высказывания с наибольшим WER и сохраняет разбор ошибок и их записи."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import decode_audio, item_id, load_fleurs_test
from benchmark.metrics import select_error_cases, write_error_cases
from benchmark.report import load_run


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    command.add_argument("--language", choices=("en", "ru"), required=True)
    command.add_argument("--run-dir", type=Path, action="append", required=True, help="каталог с manifest.json и predictions.jsonl; повторите параметр для каждой модели")
    command.add_argument("--target", choices=("whisper", "nemotron", "gigaam"), default="whisper", help="система, по WER которой отбираются примеры")
    command.add_argument("--top", type=int, default=5)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--audio-dir", type=Path, help="куда сохранить wav выбранных записей; по умолчанию <output-dir>/wav")
    return command


def audio_stats(audio, sample_rate: int) -> dict[str, float]:
    """Считает простые акустические признаки записи для разбора ошибок."""
    import numpy as np

    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    frame = max(1, int(0.025 * sample_rate))
    hop = max(1, int(0.010 * sample_rate))
    if samples.size < frame:
        frames = samples.reshape(1, -1)
    else:
        count = 1 + (samples.size - frame) // hop
        frames = np.stack([samples[index * hop : index * hop + frame] for index in range(count)])
    energy_db = 10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    speech_db = float(np.percentile(energy_db, 95))
    noise_db = float(np.percentile(energy_db, 10))
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    return {
        "duration_s": samples.size / sample_rate,
        "peak_dbfs": round(20.0 * float(np.log10(peak + 1e-12)), 2),
        "level_range_db": round(speech_db - noise_db, 2),
        "clipping_fraction": round(float(np.mean(np.abs(samples) >= 0.999)), 6),
        "silence_fraction": round(float(np.mean(energy_db <= noise_db + 3.0)), 4),
    }


def extract_audio(language: str, item_ids: set[str], audio_dir: Path) -> dict[str, dict[str, float]]:
    """Сохраняет записи выбранных высказываний в wav-файлы и собирает их признаки."""
    import soundfile as sf

    audio_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for index, row in enumerate(load_fleurs_test(language)):
        current = item_id(row, index)
        if current not in item_ids:
            continue
        audio, sample_rate = decode_audio(row["audio"])
        sf.write(audio_dir / f"{current}.wav", audio, sample_rate)
        stats[current] = audio_stats(audio, sample_rate)
        if len(stats) == len(item_ids):
            break
    return stats


def main() -> int:
    args = parser().parse_args()
    runs = [load_run(path) for path in args.run_dir]
    model_names = [name for name in ("whisper", "nemotron", "gigaam") if any(run.descriptor.model_name == name and run.descriptor.language == args.language for run in runs)]
    cases = select_error_cases(args.language, runs, args.target, args.top)
    markdown, csv_path = write_error_cases(cases, model_names, args.output_dir, args.language, args.target)
    print(markdown)
    print(csv_path)
    audio_dir = args.audio_dir or args.output_dir / "wav"
    stats = extract_audio(args.language, {case.item_id for case in cases}, audio_dir)
    diagnostics_path = args.output_dir / f"diagnostics_{args.language}.csv"
    with diagnostics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("item_id", "duration_s", "peak_dbfs", "level_range_db", "clipping_fraction", "silence_fraction"))
        writer.writeheader()
        for item_id, values in stats.items():
            writer.writerow({"item_id": item_id, **values})
    print(diagnostics_path)
    print(audio_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
