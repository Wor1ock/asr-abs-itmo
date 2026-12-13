# Лабораторная работа 05 — сравнение многоязычных ASR с открытым исходным кодом

Работа сравнивает три системы на полных тестовых разбиениях `google/fleurs` для русского и английского языков. Подробное задание находится в `LAB_05_DESCRIPTION.md`, краткая справка — в `LAB_05_HANDOUT.md`, готовый отчёт — в `report.md`.

## Требования

- Python 3.11;
- `uv` для окружений;
- `ffmpeg` в `PATH` (нужен GigaAM);
- около 20 ГБ свободного места на диске;
- GPU с 8 ГБ VRAM для быстрого прогона; CPU тоже работает, но медленно.

## Окружения

Нужны два окружения: версии `transformers` несовместимы. Один `uv`-лок не подходит, поэтому версии зафиксированы в двух файлах требований. Оба файла ставятся через `uv pip install -r`.

Linux и macOS:

```bash
uv venv --python 3.11 .venv-giga-whisper
uv pip install --python .venv-giga-whisper/bin/python -r requirements_giga_and_whisper.txt
uv venv --python 3.11 .venv-nemotron
uv pip install --python .venv-nemotron/bin/python -r requirements_nemotron.txt
```

Windows (PowerShell):

```powershell
uv venv --python 3.11 .venv-giga-whisper
uv pip install --python .venv-giga-whisper\Scripts\python.exe -r requirements_giga_and_whisper.txt
uv venv --python 3.11 .venv-nemotron
uv pip install --python .venv-nemotron\Scripts\python.exe -r requirements_nemotron.txt
```

Файлы фиксируют CUDA-сборки. Для CPU поставьте torch заново с CPU-индексом после установки требований:

```bash
uv pip install --python .venv-giga-whisper/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchaudio
uv pip install --python .venv-nemotron/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchaudio
```

Файл Nemotron ставит `torch==2.6.0+cu124`: `transformers` 5.x требует torch не ниже 2.6. На GTX 1080 Ti эта сборка работает.

## Если сертификаты не проверяются

Корпоративный прокси может подменять TLS-сертификат. Сначала добавьте корневой сертификат в переменные окружения:

```bash
export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
```

Если скачивание всё равно падает с `SSLError`, разрешите отключить проверку явно:

```bash
export LAB_05_INSECURE_TLS=1
```

Флаг отключает проверку TLS только в текущем процессе. Не используйте его на машинах без перехвата TLS.

## Шаги

1. Убедитесь, что модели и набор данных доступны:

   ```bash
   .venv-giga-whisper/bin/python scripts/run_lab_05.py preflight --language ru
   ```

2. Запустите шесть пар «модель—язык». Каждый запуск пишет `manifest.json`, `predictions.jsonl` и `predictions_metrics.jsonl`:

   ```bash
   # окружение .venv-giga-whisper
   .venv-giga-whisper/bin/python scripts/run_lab_05.py run --model whisper --language ru --device cuda --precision float32 --output-dir outputs/whisper_ru --allow-download --acknowledge-model-terms
   .venv-giga-whisper/bin/python scripts/run_lab_05.py run --model gigaam --language ru --device cuda --precision float16 --output-dir outputs/gigaam_ru --allow-download --acknowledge-model-terms
   # окружение .venv-nemotron
   .venv-nemotron/bin/python scripts/run_lab_05.py run --model nemotron --language ru --device cuda --precision float16 --output-dir outputs/nemotron_ru --allow-download --acknowledge-model-terms
   ```

   Повторите три команды с `--language en` и каталогами `outputs/*_en`.

   Указывайте `--device` и `--precision` всегда. Значения по умолчанию — `cuda` и `float16`. На видеокартах без быстрой поддержки fp16 (например, GTX 1080 Ti) запускайте Whisper с `--precision float32`, иначе `ctranslate2` падает с ошибкой compute type. На CPU используйте `--device cpu --precision float32`.

3. Соберите сравнительные таблицы:

   ```bash
   .venv-giga-whisper/bin/python scripts/run_lab_05.py report --language ru --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/tables
   ```

   Скрипт пишет `comparison_ru.md` и `comparison_ru.csv`. Повторите шаг для `en`.

4. Пересчитайте построчные метрики, если нужно:

   ```bash
   .venv-giga-whisper/bin/python scripts/run_lab_05.py metrics --run-dir outputs/whisper_ru
   ```

5. Отберите худшие высказывания и сохраните их записи для прослушивания:

   ```bash
   .venv-giga-whisper/bin/python scripts/analyze_errors.py --language ru --target whisper --top 5 --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/errors/ru
   ```

   Скрипт пишет `error_cases_ru.md`, `error_cases_ru.csv` и wav-файлы в `outputs/errors/ru/wav`.

6. Заполните отчёт `report.md`: окружение, две таблицы, по пять примеров на язык с разбором и одно ограничение бенчмарка. Готовый отчёт уже лежит в этом файле.

## Проверка

```bash
python -m unittest discover -s tests -v
```

Не добавляйте в Git `outputs/`, каталоги кэша, наборы данных и веса моделей.
