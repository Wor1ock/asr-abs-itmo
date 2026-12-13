import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.metrics import (
    METRICS_FILENAME,
    load_prediction_metrics,
    prediction_metrics,
    render_error_cases_markdown,
    select_error_cases,
    write_prediction_metrics,
)
from benchmark.runner import RunResult
from benchmark.schema import PredictionRecord, RunDescriptor


def make_run(model: str, rows: list[tuple[str, str, str]], language: str = "en") -> RunResult:
    predictions = [PredictionRecord(item_id, language, reference, hypothesis, hypothesis, 1.0, 0.5) for item_id, reference, hypothesis in rows]
    return RunResult(RunDescriptor(model, f"{model}/id", language, "f", "1", {}), predictions, len(predictions), float(len(predictions)), 0.5 * len(predictions))


class MetricsTests(unittest.TestCase):
    def test_single_utterance_wer_counts_insertions(self):
        record = PredictionRecord("one", "en", "alpha", "alpha beta gamma", "alpha beta gamma", 1.0, 0.1)
        metrics = prediction_metrics(record)
        self.assertEqual(metrics["word_errors"], 2)
        self.assertAlmostEqual(metrics["wer"], 2.0)
        self.assertFalse(metrics["empty_hypothesis"])

    def test_single_utterance_flags_empty_hypothesis(self):
        record = PredictionRecord("two", "ru", "привет мир", "...", "...", 1.0, 0.1)
        metrics = prediction_metrics(record)
        self.assertTrue(metrics["empty_hypothesis"])
        self.assertAlmostEqual(metrics["wer"], 1.0)

    def test_metrics_file_has_one_row_per_utterance(self):
        predictions = [
            PredictionRecord("one", "en", "alpha beta", "alpha beta", "alpha beta", 1.0, 0.1),
            PredictionRecord("two", "en", "alpha beta", "alpha", "alpha", 1.0, 0.1),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = write_prediction_metrics(predictions, Path(directory) / METRICS_FILENAME)
            rows = load_prediction_metrics(path)
        self.assertEqual([row["item_id"] for row in rows], ["one", "two"])
        self.assertAlmostEqual(rows[1]["wer"], 0.5)

    def test_worst_cases_skip_empty_hypotheses_and_sort_by_wer(self):
        target = make_run("whisper", [("a", "one two three", "one two three"), ("b", "four five six", "four"), ("c", "seven eight nine", ""), ("d", "ten eleven twelve", "x y z")])
        cases = select_error_cases("en", [target], "whisper", 2)
        self.assertEqual([case.item_id for case in cases], ["d", "b"])

    def test_worst_cases_skip_repeated_reference_text(self):
        target = make_run("whisper", [("a", "one two", "x"), ("b", "one two", "y"), ("c", "three four", "z")])
        cases = select_error_cases("en", [target], "whisper", 5)
        self.assertEqual([case.item_id for case in cases], ["a", "c"])

    def test_worst_cases_collect_every_model_and_render_markdown(self):
        whisper = make_run("whisper", [("a", "one two", "one")])
        nemotron = make_run("nemotron", [("a", "one two", "one two")])
        cases = select_error_cases("en", [whisper, nemotron], "whisper", 1)
        self.assertEqual(set(cases[0].hypothesis_by_model), {"whisper", "nemotron"})
        table = render_error_cases_markdown(cases, ["whisper", "nemotron"], "whisper")
        self.assertIn("| a | 0.5000 | 1.00 | 2.00 | one two |", table)
        self.assertIn("| a | nemotron | 0.0000 | one two |", table)


if __name__ == "__main__":
    unittest.main()
