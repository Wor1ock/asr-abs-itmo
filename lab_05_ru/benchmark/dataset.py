"""Метаданные тестового разбиения FLEURS и явная загрузка набора данных."""

from __future__ import annotations

import os
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

FLEURS_CONFIGS = {"en": "en_us", "ru": "ru_ru"}
PARQUET_REVISION = "refs/convert/parquet"
PARQUET_PATHS = {"en": "en_us/test/0000.parquet", "ru": "ru_ru/test/0000.parquet"}


def allow_insecure_tls() -> None:
    """Отключает проверку TLS для загрузки данных при LAB_05_INSECURE_TLS=1.

    Нужно на машинах с перехватом TLS, где цепочка сертификатов не проверяется.
    Сначала попробуйте задать REQUESTS_CA_BUNDLE и SSL_CERT_FILE.
    """
    if os.environ.get("LAB_05_INSECURE_TLS") != "1":
        return
    import requests
    from huggingface_hub import configure_http_backend

    def backend_factory() -> requests.Session:
        session = requests.Session()
        session.verify = False
        return session

    configure_http_backend(backend_factory=backend_factory)


allow_insecure_tls()


@dataclass(frozen=True)
class AudioItem:
    item_id: str
    reference: str
    audio: Any
    audio_seconds: float
    sample_rate: int = 16000


def item_id(row: dict[str, Any], index: int = 0) -> str:
    """Строит уникальный идентификатор высказывания.

    Столбец id в FLEURS повторяется у разных дикторов, поэтому основа — имя файла.
    """
    audio = row.get("audio")
    path = (audio or {}).get("path") or row.get("path")
    if path:
        return Path(path).stem
    return str(row.get("id", index))


def _load_parquet(language: str, revision: str) -> Any:
    """Загружает тестовое разбиение из одного parquet-файла с локальным кэшем."""
    from datasets import Audio, load_dataset
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("google/fleurs", PARQUET_PATHS[language], repo_type="dataset", revision=revision)
    dataset = load_dataset("parquet", data_files={"test": path}, split="test")
    return dataset.cast_column("audio", Audio(decode=False))


def _load_streaming(language: str, revision: str | None) -> Any:
    from datasets import Audio, load_dataset

    kwargs = {"split": "test", "streaming": True}
    if revision:
        kwargs["revision"] = revision
    return load_dataset("google/fleurs", FLEURS_CONFIGS[language], **kwargs).cast_column("audio", Audio(decode=False))


def _snapshot_commit(path: str) -> str:
    """Достаёт хеш коммита из пути загруженного файла в кэше Hub."""
    parts = Path(path).parts
    if "snapshots" in parts:
        index = parts.index("snapshots")
        if index + 1 < len(parts):
            return parts[index + 1]
    return "unknown"


def fleurs_fingerprint(language: str, revision: str | None = None) -> str:
    """Возвращает отпечаток набора данных, одинаковый для любых версий datasets."""
    if language not in FLEURS_CONFIGS:
        raise ValueError("язык должен быть 'en' или 'ru'")
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("google/fleurs", PARQUET_PATHS[language], repo_type="dataset", revision=revision or PARQUET_REVISION)
    return f"google/fleurs/{FLEURS_CONFIGS[language]}/test/{_snapshot_commit(path)}"


def load_fleurs_test(language: str, revision: str | None = None):
    """Загружает полное тестовое разбиение FLEURS для языка."""
    if language not in FLEURS_CONFIGS:
        raise ValueError("язык должен быть 'en' или 'ru'")
    try:
        import datasets  # noqa: F401
        import huggingface_hub  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Установите datasets и huggingface_hub, чтобы скачать FLEURS.") from exc
    if os.environ.get("LAB_05_FLEURS_STREAMING") == "1":
        return _load_streaming(language, revision)
    return _load_parquet(language, revision or PARQUET_REVISION)


def decode_audio(audio: dict[str, Any]) -> tuple[Any, int]:
    """Декодирует запись FLEURS через SoundFile вместо TorchCodec."""
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Установите soundfile для декодирования аудио FLEURS.") from exc
    source = BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
    samples, sample_rate = sf.read(source, dtype="float32")
    return samples, sample_rate
