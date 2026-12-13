#!/usr/bin/env python3
"""Печатает метаданные окружения для отчёта по лабораторной работе 05."""

from __future__ import annotations

import importlib.metadata
import platform
import sys


def package_versions() -> dict[str, str]:
    names = ("torch", "transformers", "faster-whisper", "ctranslate2", "datasets", "soundfile")
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "не установлен"
    return versions


def main() -> int:
    print(f"python: {sys.version.split()[0]}")
    print(f"os: {platform.platform()}")
    print(f"cpu: {platform.processor() or 'unknown'}")
    try:
        import psutil

        print(f"ram_gib: {psutil.virtual_memory().total / 2**30:.1f}")
    except ImportError:
        print("ram_gib: установите psutil для значения")
    try:
        import torch

        print(f"torch_cuda: {torch.version.cuda}")
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            print(f"gpu[{index}]: {props.name} / {props.total_memory / 2**30:.1f} GiB / sm_{props.major}{props.minor}")
        if torch.cuda.device_count() == 0:
            print("gpu: нет доступного CUDA-устройства")
    except ImportError:
        print("torch: не установлен")
    for name, version in package_versions().items():
        print(f"{name}: {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
