from __future__ import annotations

import time

from benchmark.dataset import AudioItem
from benchmark.schema import PredictionRecord
from .base import ASRAdapter


class NemotronAdapter(ASRAdapter):
    model_name = "nemotron"
    model_id = "nvidia/nemotron-3.5-asr-streaming-0.6b"

    def decode_settings(self):
        return {"target_lang": {"en": "en-US", "ru": "ru-RU"}[self.settings.language], "mode": "offline", **self.settings.decoding}

    def _dtype(self):
        import torch

        if self._device.type == "cuda" and self.settings.precision in {"float16", "fp16"}:
            return torch.float16
        if self._device.type == "cuda" and self.settings.precision in {"bfloat16", "bf16"}:
            return torch.bfloat16
        return torch.float32

    def prepare(self) -> None:
        if hasattr(self, "_model"):
            return
        try:
            import torch
            from transformers import AutoModelForRNNT, AutoProcessor
        except ImportError as exc:
            raise RuntimeError("Установите transformers>=5.13 и torch для запуска Nemotron.") from exc
        self._torch = torch
        self._device = torch.device(self.settings.device)
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForRNNT.from_pretrained(self.model_id).to(device=self._device, dtype=self._dtype()).eval()

    def transcribe(self, item: AudioItem) -> PredictionRecord:
        self.prepare()
        started = time.perf_counter()
        inputs = self._processor(item.audio, sampling_rate=item.sample_rate, language=self.decode_settings()["target_lang"], return_tensors="pt")
        inputs = inputs.to(self._device, dtype=self._dtype())
        with self._torch.inference_mode():
            output = self._model.generate(**inputs, **self.settings.decoding)
        decoded = self._processor.decode(output.sequences, skip_special_tokens=True)
        text = decoded[0] if isinstance(decoded, list) else decoded
        return PredictionRecord(item.item_id, self.settings.language, item.reference, text, text, item.audio_seconds, time.perf_counter() - started)
