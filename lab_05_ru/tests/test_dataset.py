import os
import sys
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.dataset import FLEURS_CONFIGS, PARQUET_PATHS, _snapshot_commit, decode_audio, fleurs_fingerprint, item_id, load_fleurs_test


class DatasetTests(unittest.TestCase):
    def test_supported_languages_map_to_required_fleurs_configs(self):
        self.assertEqual(FLEURS_CONFIGS, {"en": "en_us", "ru": "ru_ru"})
        self.assertEqual(PARQUET_PATHS, {"en": "en_us/test/0000.parquet", "ru": "ru_ru/test/0000.parquet"})

    def test_load_fleurs_reads_cached_parquet_and_disables_audio_decoding(self):
        dataset = Mock()
        audio = Mock()
        download = Mock(return_value="/cache/0000.parquet")
        load_dataset = Mock(return_value=dataset)
        fake_datasets = SimpleNamespace(Audio=lambda *, decode: (audio, decode), load_dataset=load_dataset)
        fake_hub = SimpleNamespace(hf_hub_download=download)
        with patch.dict(sys.modules, {"datasets": fake_datasets, "huggingface_hub": fake_hub}):
            result = load_fleurs_test("ru")
        self.assertIs(result, dataset.cast_column.return_value)
        download.assert_called_once_with("google/fleurs", "ru_ru/test/0000.parquet", repo_type="dataset", revision="refs/convert/parquet")
        load_dataset.assert_called_once_with("parquet", data_files={"test": "/cache/0000.parquet"}, split="test")
        dataset.cast_column.assert_called_once_with("audio", (audio, False))

    def test_streaming_mode_is_opt_in(self):
        dataset = Mock()
        audio = Mock()
        load_dataset = Mock(return_value=dataset)
        fake_datasets = SimpleNamespace(Audio=lambda *, decode: (audio, decode), load_dataset=load_dataset)
        fake_hub = SimpleNamespace(hf_hub_download=Mock())
        with patch.dict(sys.modules, {"datasets": fake_datasets, "huggingface_hub": fake_hub}), patch.dict(os.environ, {"LAB_05_FLEURS_STREAMING": "1"}):
            load_fleurs_test("ru")
        load_dataset.assert_called_once_with("google/fleurs", "ru_ru", split="test", streaming=True)

    def test_item_id_uses_file_name_because_fleurs_ids_repeat(self):
        first = item_id({"id": 1953, "audio": {"path": "10000611681338527501.wav"}})
        second = item_id({"id": 1953, "audio": {"path": "10002861505982796062.wav"}})
        self.assertEqual(first, "10000611681338527501")
        self.assertNotEqual(first, second)

    def test_snapshot_commit_is_extracted_from_hub_cache_path(self):
        path = "/cache/hub/datasets--google--fleurs/snapshots/abc123/ru_ru/test/0000.parquet"
        self.assertEqual(_snapshot_commit(path), "abc123")

    def test_fingerprint_does_not_depend_on_the_datasets_version(self):
        fake_hub = SimpleNamespace(hf_hub_download=Mock(return_value="/cache/hub/datasets--google--fleurs/snapshots/deadbeef/ru_ru/test/0000.parquet"))
        with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
            self.assertEqual(fleurs_fingerprint("ru"), "google/fleurs/ru_ru/test/deadbeef")

    def test_decode_audio_reads_bytes_with_soundfile(self):
        read = Mock(return_value=([0.25, -0.5], 16000))
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(read=read)}):
            samples, sample_rate = decode_audio({"path": None, "bytes": b"wave"})
        self.assertEqual(samples, [0.25, -0.5])
        self.assertEqual(sample_rate, 16000)
        self.assertIsInstance(read.call_args.args[0], BytesIO)

    def test_decode_audio_prefers_embedded_bytes_over_a_relative_path(self):
        read = Mock(return_value=([0.0], 16000))
        with patch.dict(sys.modules, {"soundfile": SimpleNamespace(read=read)}):
            decode_audio({"path": "relative.wav", "bytes": b"wave"})
        self.assertIsInstance(read.call_args.args[0], BytesIO)


if __name__ == "__main__":
    unittest.main()
