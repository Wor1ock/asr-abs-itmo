#!/usr/bin/env python3
"""Проверяет один адаптер на нескольких высказываниях без полного прогона."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.adapters import AdapterSettings, build_adapter
from benchmark.dataset import AudioItem, decode_audio, item_id, load_fleurs_test
from benchmark.runner import run_benchmark


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("whisper", "nemotron", "gigaam"), required=True)
    parser.add_argument("--language", choices=("en", "ru"), required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="float16")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    adapter = build_adapter(args.model, AdapterSettings(args.language, args.device, args.precision))
    adapter.preflight()
    dataset = load_fleurs_test(args.language)
    items = []
    for index, row in enumerate(dataset):
        if index >= args.limit:
            break
        audio, sample_rate = decode_audio(row["audio"])
        items.append(AudioItem(item_id(row, index), row["transcription"], audio, len(audio) / sample_rate, sample_rate))
    result = run_benchmark(adapter, items, "smoke", args.output_dir)
    for record in result.predictions:
        print(f"{record.item_id}\t{record.audio_seconds:.2f}s\t{record.inference_seconds:.2f}s\t{record.hypothesis[:120]!r}")
    print(f"items={result.completed_items} rtf={result.rtf:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
