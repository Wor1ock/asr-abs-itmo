# Отчёт по лабораторной работе 05

## Аппаратное и программное окружение

| Параметр | Значение |
|---|---|
| GPU | NVIDIA GeForce GTX 1080 Ti, 11 GiB, sm_61 |
| CPU | Intel Core i5-3450, 4 ядра |
| RAM | 15 GiB |
| ОС | Ubuntu, ядро 5.15.0-139 |
| Драйвер NVIDIA | 570.133.07, CUDA 12.8 |
| Python | 3.11.7 |

| Компонент | Окружение GigaAM и Whisper | Окружение Nemotron |
|---|---|---|
| torch | 2.5.1+cu124 | 2.6.0+cu124 |
| transformers | 4.46.3 | 5.13.0 |
| datasets | 2.21.0 | 5.2.0 |
| faster-whisper / ctranslate2 | 1.2.1 / 4.9.3 | — |
| soundfile | 0.14.0 | 0.14.0 |

Нужны два окружения: Nemotron требует `transformers>=5.13`, GigaAM работает на `transformers` 4.x. Whisper запускается в окружении GigaAM.

## Методика

- Набор данных: `google/fleurs`, сплит `test`, конфигурации `ru_ru` и `en_us`. Загрузка идёт из parquet-конвертации, ревизия `refs/convert/parquet`, коммит `d5f215a4`. Это полное разбиение, без фильтрации и перемешивания.
- Строк: `ru_ru` — 775, `en_us` — 647.
- Идентификатор высказывания — имя wav-файла. Столбец `id` в FLEURS повторяется у разных дикторов.
- Whisper: `large-v3-turbo` через `faster-whisper`, луч шириной 5. Точность `float32`: `ctranslate2` не принимает `float16` на этой видеокарте.
- Nemotron: `nvidia/nemotron-3.5-asr-streaming-0.6b`, оффлайн-режим, язык задан подсказкой (`ru-RU`, `en-US`), `float16`.
- GigaAM: `ai-sage/GigaAM-v4`, ревизия `rnnt`, выход головы `raw`, `float16`.
- Нормализация перед оценкой: Unicode NFKC, нижний регистр, удаление пунктуации, схлопывание пробелов. Исходный вывод хранится в `raw_hypothesis`.
- WER и CER считаются на нормализованном тексте. Корпусная метрика суммирует ошибки и длины по всем высказываниям.
- Для каждого высказывания посчитан отдельный WER; результаты лежат в `predictions_metrics.jsonl` каждого запуска.
- RTF — сумма времени инференса, делённая на сумму длительности аудио.
- Худшие примеры: пять высказываний с наибольшим WER для Whisper. Высказывания с пустой гипотезой и повторяющимся эталонным текстом пропущены.

## Русский (`ru_ru`)

| Модель / ревизия | WER | CER | Аудио, с | Инференс, с | RTF | Устройство / точность | Параметры декодирования | Статус |
|---|---:|---:|---:|---:|---:|---|---|---|
| large-v3-turbo / default | 0.0528 | 0.0145 | 8993.82 | 571.33 | 0.0635 | cuda / float32 | `{"beam_size": 5, "language": "ru"}` | завершён |
| nvidia/nemotron-3.5-asr-streaming-0.6b / default | 0.1376 | 0.0562 | 8993.82 | 321.46 | 0.0357 | cuda / float16 | `{"mode": "offline", "target_lang": "ru-RU"}` | завершён |
| ai-sage/GigaAM-v4 / rnnt | 0.0803 | 0.0441 | 8993.82 | 298.52 | 0.0332 | cuda / float16 | `{"language": "ru", "revision": "rnnt"}` | завершён |

## Английский (`en_us`)

| Модель / ревизия | WER | CER | Аудио, с | Инференс, с | RTF | Устройство / точность | Параметры декодирования | Статус |
|---|---:|---:|---:|---:|---:|---|---|---|
| large-v3-turbo / default | 0.0518 | 0.0220 | 6387.90 | 425.72 | 0.0666 | cuda / float32 | `{"beam_size": 5, "language": "en"}` | завершён |
| nvidia/nemotron-3.5-asr-streaming-0.6b / default | 0.1140 | 0.0637 | 6387.90 | 224.49 | 0.0351 | cuda / float16 | `{"mode": "offline", "target_lang": "en-US"}` | завершён |
| ai-sage/GigaAM-v4 / rnnt | 0.0839 | 0.0481 | 6387.90 | 228.61 | 0.0358 | cuda / float16 | `{"language": "en", "revision": "rnnt"}` | завершён |

## Худшие примеры: русский

Записи сохранены в `outputs/errors/ru/wav`. Признаки ниже измерены скриптом `scripts/analyze_errors.py`.

| ID | WER Whisper | Длительность, с | Пик, dBFS | Разброс уровня, дБ |
|---|---:|---:|---:|---:|
| `11105320946375128409` | 0.4000 | 5.46 | -22.18 | 46.33 |
| `10270509144878549012` | 0.3846 | 8.88 | -12.43 | 33.52 |
| `6038928987840633402` | 0.3846 | 18.06 | -9.49 | 63.51 |
| `13965123696937300119` | 0.3750 | 12.66 | -10.31 | 61.17 |
| `2565689010640068339` | 0.3529 | 11.04 | -9.78 | 37.35 |

Эталоны и гипотезы:

| ID | Модель | WER | Гипотеза |
|---|---|---:|---|
| 11105320946375128409 | whisper | 0.4000 | Впоследствии он был перемещен в госпиталь Оденбрук в Кембридже. |
| 11105320946375128409 | nemotron | 0.4000 | Впоследствии он был перемещен в госпиталь Оденбруг в Кембридже. |
| 11105320946375128409 | gigaam | 0.4000 | впоследствии он был перемещен в госпиталь аденбрук в кембридже |
| 10270509144878549012 | whisper | 0.3846 | Лакха Сингх исполнил Чхапанпхо Пхаджан. Певец Раджу Ханделвал пел вместе с ним. |
| 10270509144878549012 | nemotron | 0.4615 | Лакха Синг исполнил Чаппанпхоп Хаджан, певец Раджу Ханделвал пел вместе с ним |
| 10270509144878549012 | gigaam | 0.3846 | лакхасингх исполнил чхаппанджан певец раджу кханделвал пел вместе с ним |
| 6038928987840633402 | whisper | 0.3846 | автобусы отправляются межрайонной автостанции за рекой в течение всего дня хотя большая часть особенно направляющийся на восток и в джекар бумтанга отбывает 6 30 до 7 30 утра |
| 6038928987840633402 | nemotron | 0.3846 | Автобусы отправляются межрайонной автостанцией за рекой в течение всего дня, хотя большая часть, особенно направляющаяся на восток и в Джакар Бумтанг, отбывает шеститридцати до семи тридцать утра. |
| 6038928987840633402 | gigaam | 0.4615 | автобусы отправляются межрайонной автостанцией за рекой в течение всего дня хотя большая часть особенно направляющихся на восток и в джакар бум танг отбывает с шести тридцати до семи тридцати утра |
| 13965123696937300119 | whisper | 0.3750 | вы можете погома на бода-бода мото такси обычно местная цена 500 ганглецких франков за короткую поездку |
| 13965123696937300119 | nemotron | 0.2500 | Вы можете по гома на бода бода мототакси обычная местная цена пятьсот гонглесских франков за короткую поездку. |
| 13965123696937300119 | gigaam | 0.3750 | вы можете pagoma на бодо бода мототакси обычная местная цена пятьсот генглесских франков за короткую поездку |
| 2565689010640068339 | whisper | 0.3529 | Султан Марокко перестроил город под названием Эддар Эльбейда, а испанские торговцы, создавшие ту торговую базу, назвали его Касабланко. |
| 2565689010640068339 | nemotron | 0.4706 | Султан Марокко перестроил город под названием Эд Дар Эльбейда, а испанский торговц, создавшие ту торговой базы, назвали его Касабланко. |
| 2565689010640068339 | gigaam | 0.1176 | султан марокко перестроил город под названием эддар эльбейда а испанские торговцы создавшие тут торговые базы назвали его касабланка |

Эталоны:

| ID | Эталон |
|---|---|
| 11105320946375128409 | в последствие он был перемещён в госпиталь адденбрук в кембридже |
| 10270509144878549012 | лаккха сингх исполнил чхаппан бхог бхаджан певец раджу кханделвал пел вместе с ним |
| 6038928987840633402 | автобусы отправляются с межрайонной автостанции за рекой в течение всего дня хотя большая часть особенно направляющиеся на восток и в джакар/бумтанг отбывают с 06:30 до 07:30 |
| 13965123696937300119 | вы можете по гома на бода-бода мототакси. обычная местная цена 500 конголезских франков за короткую поездку |
| 2565689010640068339 | султан марокко перестроил город под названием эд-дар-эль-бейда а испанские торговцы создавшие тут торговые базы назвали его касабланка |

Предположения о причинах низкой точности:

- `11105320946375128409`: в эталоне наречие записано раздельно, «в последствие», а системы пишут слитно. Это даёт две ошибки на пять слов эталона. Второй источник — передача имени «адденбрук»: Оденбрук, Оденбруг, аденбрук. Запись тихая, пик -22 dBFS.
- `10270509144878549012`: редкие имена и термины на хинди: «лаккха сингх», «чхаппан бхог бхаджан», «кханделвал». Транслитерация у всех систем своя. Все системы ошибаются на одном и том же участке.
- `6038928987840633402`: в эталоне слэш и время цифрами, «джакар/бумтанг», «06:30». Системы пишут время словами и делят топоним по-разному. Запись длинная, 18 с, темп 1.4 слова в секунду, разброс уровня 63 дБ.
- `13965123696937300119`: заимствования «бода-бода» и «конголезских» переданы как «бода бода», «банглецких», «гонглесских», «генглесских». GigaAM выдала латиницу внутри русского текста, «pagoma».
- `2565689010640068339`: дефисный топоним «эд-дар-эль-бейда» системы разбивают по-разному, а «касабланка» превращается в «Касабланко». GigaAM дала наименьший WER, остальные две системы ошиблись и в согласовании.

## Худшие примеры: английский

Записи сохранены в `outputs/errors/en/wav`.

| ID | WER Whisper | Длительность, с | Пик, dBFS | Разброс уровня, дБ |
|---|---:|---:|---:|---:|
| `14993919225529607964` | 0.4762 | 15.60 | -10.65 | 34.38 |
| `17390731724222522492` | 0.4444 | 4.02 | -47.87 | 24.47 |
| `16847628585853049714` | 0.4091 | 13.34 | -6.11 | 45.68 |
| `14693330690944350091` | 0.3571 | 8.94 | -43.22 | 30.18 |
| `4439398069046383836` | 0.3333 | 14.74 | -5.45 | 45.95 |

| ID | Модель | WER | Гипотеза |
|---|---|---:|---|
| 14993919225529607964 | whisper | 0.4762 | Australia's Mitchell Gowry finished 11th in the men's standing Super G. Chet's competitor Ulrich Joklin finished 16th in the men's sitting Super G. |
| 14993919225529607964 | nemotron | 0.3810 | Australia's Mitchell Gowry finished the eleventh in the men's standing Super Ghet's competitor Ulrick Jucklyn finished sixteenth in the men's sitting Super G. |
| 14993919225529607964 | gigaam | 0.3810 | australia's mitchell gowrie finished eleventh in the men's standing super g chets competitor ulrich juklin finished sixteenth in the men's sitting super g |
| 17390731724222522492 | whisper | 0.4444 | For the spring box, it ended a five match losing streak. |
| 17390731724222522492 | nemotron | 0.4444 | For the spring box, it ended a five match losing streak. |
| 17390731724222522492 | gigaam | 0.2222 | for the springboks it ended a five match losing streak |
| 16847628585853049714 | whisper | 0.4091 | You can use Bota Bota, Morris Cycle Taxi, to get around Goma. The normal local price is $500, it can go these francs for the short ride. |
| 16847628585853049714 | nemotron | 0.3636 | You can use both of boda more cycle taxi to get around Gomo, the normal local price is five hundred Congolese francs for the short ride. |
| 16847628585853049714 | gigaam | 0.1818 | you can use boda boda motorcycle taxi to get around goma the normal local price is five hundred congolese francs for the short ride |
| 14693330690944350091 | whisper | 0.3571 | Between 10 to 11 p.m. mountain time, a fire was started by the inmates in the yard. |
| 14693330690944350091 | nemotron | 0.2857 | Between ten to eleven PM Mountain, a fire was started by the inmates in the yard. |
| 14693330690944350091 | gigaam | 0.4286 | between ten to eleven p mountain time a fire was started by the inmates in the yard |
| 4439398069046383836 | whisper | 0.3333 | Lak Ha Singh presented the Chapan Bajan as well. Singer Raju Khandelwal was accompanying him. |
| 4439398069046383836 | nemotron | 0.2667 | Lakha Singh presented the Shapan Black Bhajan as well singer Raju Kandewal was accompanying him. |
| 4439398069046383836 | gigaam | 0.3333 | lach singh presented the chapan bajan as well singer raju kandel was accompanying him |

Эталоны:

| ID | Эталон |
|---|---|
| 14993919225529607964 | australia's mitchell gourley finished eleventh in the men's standing super-g czech competitor oldrich jelinek finished sixteenth in the men's sitting super-g |
| 17390731724222522492 | for the springboks it ended a five-match losing streak |
| 16847628585853049714 | you can use boda-boda motorcycle taxi to get around goma. the normal local price is ~500 congolese francs for the short ride |
| 14693330690944350091 | between 10:00-11:00 pm mdt a fire was started by the inmates in the yard |
| 4439398069046383836 | lakkha singh presented the chhappan bhog bhajan as well singer raju khandelwal was accompanying him |

Предположения о причинах низкой точности:

- `14993919225529607964`: спортивные имена и термины: «gourley», «oldrich jelinek», «super-g», «super-g». Whisper дал «Gowry» и «Joklin», Nemotron — «Jucklyn». Все системы теряют дефис в «super-g».
- `17390731724222522492`: редкое слово «springboks» Whisper и Nemotron слышат как «spring box». GigaAM угадала слово. Запись очень тихая, пик -47.87 dBFS, и короткая, 4 с.
- `16847628585853049714`: заимствование «boda-boda» распознано как «Bota Bota», «both of boda». Символ «~» в эталоне сбивает форматы чисел. GigaAM распознала фразу почти точно.
- `14693330690944350091`: время «10:00-11:00 pm mdt» системы передают словами и заменяют аббревиатуру часового пояса. Запись тихая, пик -43.22 dBFS. Nemotron справился лучше всех.
- `4439398069046383836`: индийские имена и термин «chhappan bhog bhajan». Ни одна система не воспроизвела транслитерацию эталона точно. Nemotron вставил лишнее слово «Black».

## Ограничение бенчмарка

FLEURS — чтение предложений из FLoRes: один диктор, студийная запись, без спонтанной речи и перекрытий. Поэтому метрики не переносятся на телефонные разговоры и шум.

Корпусный WER взвешен по длине высказываний. Одно длинное высказывание с редкими именами даёт больше ошибок, чем короткая фраза.

Нормализация убирает пунктуацию, но не приводит к единому виду числа, латиницу и дефисные топонимы. Поэтому различие «06:30» и «6 30» считается ошибкой, хотя смысл сохранён.

Один прогон на модель и язык не даёт доверительного интервала. Разница в сотые доли WER между языками и моделями лежит в пределах изменчивости набора.

## Воспроизведение

```bash
# окружение GigaAM и Whisper
python scripts/run_lab_05.py run --model whisper --language ru --device cuda --precision float32 --output-dir outputs/whisper_ru --allow-download --acknowledge-model-terms
python scripts/run_lab_05.py run --model gigaam --language ru --device cuda --precision float16 --output-dir outputs/gigaam_ru --allow-download --acknowledge-model-terms
# окружение Nemotron
python scripts/run_lab_05.py run --model nemotron --language ru --device cuda --precision float16 --output-dir outputs/nemotron_ru --allow-download --acknowledge-model-terms
# таблицы и разбор ошибок
python scripts/run_lab_05.py report --language ru --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/tables
python scripts/analyze_errors.py --language ru --target whisper --top 5 --run-dir outputs/whisper_ru --run-dir outputs/nemotron_ru --run-dir outputs/gigaam_ru --output-dir outputs/errors/ru
```

Проверка тестов: `python -m unittest discover -s tests -v`. Все 30 тестов проходят.
