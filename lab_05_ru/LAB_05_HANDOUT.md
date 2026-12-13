# Памятка по лабораторной работе 05

Краткая справка к `LAB_05_DESCRIPTION.md`. Используйте её для запуска и сдачи.

## Что сравниваем

- Whisper `large-v3-turbo` через `faster-whisper`;
- Nemotron 3.5 ASR Streaming: `nvidia/nemotron-3.5-asr-streaming-0.6b`;
- GigaAM-v4 RNN-T: `ai-sage/GigaAM-v4`, ревизия `rnnt`.

## Данные

Набор `google/fleurs`, сплит `test`, конфигурации `ru_ru` и `en_us`. Полное разбиение, без фильтрации и перемешивания:

| Язык | Конфигурация | Строк в `test` |
|---|---|---:|
| русский | `ru_ru` | 775 |
| английский | `en_us` | 647 |

## Окружения

GigaAM и Nemotron требуют разных версий `transformers`, поэтому нужны два окружения. Whisper работает в окружении GigaAM.

```bash
uv venv --python 3.11 .venv-giga-whisper
uv pip install --python .venv-giga-whisper/bin/python torch torchaudio transformers==4.46.3 faster-whisper datasets soundfile omegaconf sentencepiece

uv venv --python 3.11 .venv-nemotron
uv pip install --python .venv-nemotron/bin/python torch transformers>=5.13 datasets soundfile
```

## Запуск

Запускайте каждую модель из своего окружения. Всегда указывайте `--device` и `--precision`: значения по умолчанию — `cuda` и `float16`.

```bash
python scripts/run_lab_05.py preflight --language ru
# окружение GigaAM и Whisper
python scripts/run_lab_05.py run --model whisper --language ru --device cuda --precision float32 --output-dir outputs/whisper_ru --allow-download --acknowledge-model-terms
python scripts/run_lab_05.py run --model gigaam --language ru --device cuda --precision float16 --output-dir outputs/gigaam_ru --allow-download --acknowledge-model-terms
# окружение Nemotron
python scripts/run_lab_05.py run --model nemotron --language ru --device cuda --precision float16 --output-dir outputs/nemotron_ru --allow-download --acknowledge-model-terms
```

На GTX 1080 Ti используйте для Whisper `--precision float32`: `ctranslate2` не принимает fp16 на этой карте. На CPU используйте `--device cpu --precision float32`.

На каждом запуске скрипт пишет `manifest.json`, `predictions.jsonl` и `predictions_metrics.jsonl`. Повторный запуск продолжает работу с того места, где остановился.

## Оценка

- `python scripts/run_lab_05.py report --language ru --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/tables`;
- `python scripts/run_lab_05.py metrics --run-dir outputs/whisper_ru` пересчитывает построчные метрики;
- `python scripts/analyze_errors.py --language ru --target whisper --top 5 --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/errors/ru` отбирает худшие высказывания и сохраняет их wav-файлы.

WER и CER считаются на нормализованном тексте: нижний регистр, Unicode NFKC, без пунктуации и лишних пробелов. Исходный вывод сохраняется в `raw_hypothesis`.
