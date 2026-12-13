"""Построчные метрики распознавания и отбор худших по WER высказываний."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from benchmark.normalize import normalize_for_scoring, score_one
from benchmark.schema import PredictionRecord

if TYPE_CHECKING:
    from benchmark.runner import RunResult

METRICS_FILENAME = "predictions_metrics.jsonl"


def prediction_metrics(record: PredictionRecord) -> dict[str, object]:
    """Возвращает метрики одного высказывания в виде плоской записи."""
    metrics = score_one(record.reference, record.hypothesis, record.language)
    return {
        "item_id": record.item_id,
        "language": record.language,
        "wer": round(metrics.wer, 6),
        "cer": round(metrics.cer, 6),
        "word_errors": metrics.word_errors,
        "word_reference_length": metrics.word_reference_length,
        "character_errors": metrics.character_errors,
        "character_reference_length": metrics.character_reference_length,
        "empty_hypothesis": not normalize_for_scoring(record.hypothesis, record.language),
    }


def write_prediction_metrics(predictions: Iterable[PredictionRecord], path: Path) -> Path:
    """Записывает WER и CER каждого высказывания в JSONL-файл."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [prediction_metrics(record) for record in predictions]
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(text + "\n" if rows else "", encoding="utf-8")
    return path


def load_prediction_metrics(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


@dataclass(frozen=True)
class ErrorCase:
    item_id: str
    language: str
    reference: str
    audio_seconds: float
    wer_by_model: dict[str, float]
    hypothesis_by_model: dict[str, str]


def _by_model(runs: Iterable["RunResult"], language: str) -> dict[str, "RunResult"]:
    return {run.descriptor.model_name: run for run in runs if run.descriptor.language == language}


def select_error_cases(language: str, runs: list["RunResult"], target: str, top: int) -> list[ErrorCase]:
    """Отбирает высказывания с наибольшим WER целевой системы и непустой гипотезой.

    В FLEURS один и тот же текст читают разные дикторы, поэтому повторяющиеся
    эталонные тексты пропускаются: в разбор попадают разные предложения.
    """
    runs_by_model = _by_model(runs, language)
    if target not in runs_by_model:
        raise ValueError(f"нет запуска {target} для языка {language}")
    ranked = []
    for record in runs_by_model[target].predictions:
        metrics = prediction_metrics(record)
        if metrics["empty_hypothesis"]:
            continue
        ranked.append((record, metrics["wer"]))
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    cases, seen = [], set()
    for record, _ in ranked:
        text = normalize_for_scoring(record.reference, language)
        if text in seen:
            continue
        seen.add(text)
        wer_by_model, hypothesis_by_model = {}, {}
        for name, run in runs_by_model.items():
            other = next((item for item in run.predictions if item.item_id == record.item_id), None)
            if other is None:
                continue
            wer_by_model[name] = prediction_metrics(other)["wer"]
            hypothesis_by_model[name] = other.hypothesis
        cases.append(ErrorCase(record.item_id, language, record.reference, record.audio_seconds, wer_by_model, hypothesis_by_model))
        if len(cases) == top:
            break
    return cases


def render_error_cases_markdown(cases: list[ErrorCase], model_names: list[str], target: str) -> str:
    """Собирает две таблицы: эталоны с WER и гипотезы всех систем."""
    references = ["| ID | WER целевой системы | Длительность, с | Слов в секунду | Эталонная транскрипция |", "|---|---:|---:|---:|---|"]
    for case in cases:
        words = len(normalize_for_scoring(case.reference, case.language).split())
        rate = words / case.audio_seconds if case.audio_seconds else 0.0
        reference = case.reference.replace("|", "\\|")
        references.append(f"| {case.item_id} | {case.wer_by_model[target]:.4f} | {case.audio_seconds:.2f} | {rate:.2f} | {reference} |")
    hypotheses = ["| ID | Модель | WER | Гипотеза |", "|---|---|---:|---|"]
    for case in cases:
        for name in model_names:
            if name not in case.hypothesis_by_model:
                continue
            text = case.hypothesis_by_model[name].replace("|", "\\|") or "—"
            hypotheses.append(f"| {case.item_id} | {name} | {case.wer_by_model[name]:.4f} | {text} |")
    return "\n".join(references + [""] + hypotheses) + "\n"


def write_error_cases(cases: list[ErrorCase], model_names: list[str], output_dir: Path, language: str, target: str) -> tuple[Path, Path]:
    """Сохраняет разбор ошибок в Markdown и CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / f"error_cases_{language}.md"
    markdown_path.write_text(render_error_cases_markdown(cases, model_names, target), encoding="utf-8")
    csv_path = output_dir / f"error_cases_{language}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("item_id", "language", "reference", "audio_seconds", "words_per_second", "model", "wer", "hypothesis"))
        writer.writeheader()
        for case in cases:
            words = len(normalize_for_scoring(case.reference, case.language).split())
            rate = words / case.audio_seconds if case.audio_seconds else 0.0
            for name in model_names:
                if name not in case.hypothesis_by_model:
                    continue
                writer.writerow({"item_id": case.item_id, "language": case.language, "reference": case.reference, "audio_seconds": f"{case.audio_seconds:.2f}", "words_per_second": f"{rate:.2f}", "model": name, "wer": f"{case.wer_by_model[name]:.4f}", "hypothesis": case.hypothesis_by_model[name]})
    return markdown_path, csv_path
