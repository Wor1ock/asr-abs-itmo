#!/usr/bin/env python3
"""Запускает бенчмарк лабораторной работы 05 без неявного скачивания моделей и набора данных."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.adapters import AdapterSettings, build_adapter
from benchmark.dataset import AudioItem, FLEURS_CONFIGS, decode_audio, fleurs_fingerprint, item_id, load_fleurs_test
from benchmark.metrics import METRICS_FILENAME, write_prediction_metrics
from benchmark.report import load_run, write_reports
from benchmark.runner import run_benchmark


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(description=__doc__)
    subcommands = command.add_subparsers(dest="command", required=True)
    preflight = subcommands.add_parser("preflight", help="показать зафиксированные настройки моделей и набора данных без скачивания")
    preflight.add_argument("--language", choices=("en", "ru"), required=True)
    run = subcommands.add_parser("run", help="явно скачать компоненты и запустить бенчмарк для одной пары «модель—язык»")
    run.add_argument("--model", choices=("whisper", "nemotron", "gigaam"), required=True)
    run.add_argument("--language", choices=("en", "ru"), required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--allow-download", action="store_true")
    run.add_argument("--acknowledge-model-terms", action="store_true")
    run.add_argument("--device", default="cuda")
    run.add_argument("--precision", default="float16")
    report = subcommands.add_parser("report", help="собрать завершённые запуски моделей в канонические сравнительные таблицы")
    report.add_argument("--language", choices=("en", "ru"), required=True)
    report.add_argument("--run-dir", type=Path, action="append", required=True, help="каталог с manifest.json и predictions.jsonl; повторите параметр для каждой модели")
    report.add_argument("--output-dir", type=Path, required=True)
    metrics = subcommands.add_parser("metrics", help="пересчитать predictions_metrics.jsonl по сохранённым предсказаниям")
    metrics.add_argument("--run-dir", type=Path, action="append", required=True, help="каталог с predictions.jsonl; повторите параметр для каждого запуска")
    return command


def main() -> int:
    args = parser().parse_args()
    if args.command == "preflight":
        print(f"FLEURS: google/fleurs / {FLEURS_CONFIGS[args.language]} / test")
        for name in ("whisper", "nemotron", "gigaam"):
            adapter = build_adapter(name, AdapterSettings(language=args.language))
            print(f"{name}: {adapter.descriptor().model_id} revision={adapter.descriptor().model_revision or 'default'}")
        return 0
    if args.command == "report":
        paths = write_reports(args.language, [load_run(path) for path in args.run_dir], args.output_dir)
        print("\n".join(str(path) for path in paths))
        return 0
    if args.command == "metrics":
        for run_dir in args.run_dir:
            result = load_run(run_dir)
            print(write_prediction_metrics(result.predictions, run_dir / METRICS_FILENAME))
        return 0
    if not (args.allow_download and args.acknowledge_model_terms):
        raise SystemExit("Для реального запуска требуются оба флага: --allow-download и --acknowledge-model-terms.")
    adapter = build_adapter(args.model, AdapterSettings(args.language, args.device, args.precision))
    adapter.preflight()
    dataset = load_fleurs_test(args.language)
    items = []
    for index, row in enumerate(dataset):
        audio, sample_rate = decode_audio(row["audio"])
        duration = len(audio) / sample_rate
        items.append(AudioItem(item_id(row, index), row["transcription"], audio, duration, sample_rate))
    fingerprint = fleurs_fingerprint(args.language)
    result = run_benchmark(adapter, items, fingerprint, args.output_dir)
    for path in write_reports(args.language, [result], args.output_dir):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
