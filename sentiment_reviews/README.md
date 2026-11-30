# Классификация отзывов RuReviews

Полный эксперимент выполнен; результаты сохранены в `sentiment_reviews.executed.ipynb` и
`runs/run_01/results/`. Для повторного полного запуска измените `RUN_NAME` на `run_02`.

Рабочая папка: `/Users/anvarvaleev/prog/avito/ml/sentiment_reviews`.

Основной файл — `sentiment_reviews.ipynb`. Он содержит все семь разделов задания:
аудит данных, два варианта TF-IDF, подбор порога, обучение ruBERT, zero/few-shot
генерацию, сравнение на test, повторную загрузку, замеры времени и prompt injection.

## Запуск локально

Используйте Python 3.11–3.13. Системный Python менять не нужно.

```bash
cd /Users/anvarvaleev/prog/avito/ml
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab sentiment_reviews.ipynb
```

Выберите ядро созданного окружения и выполняйте ячейки сверху вниз. Можно выполнить
весь ноутбук без интерфейса, с сохранением результатов после каждой ячейки:

```bash
python run_notebook.py
```

Получится `sentiment_reviews.executed.ipynb`. При ошибке уже полученные выводы
сохраняются в этом файле. Наличие такого файла само по себе не означает завершённый
эксперимент: итоговый `runs/run_01/results/manifest.json` создаётся после всех проверок.

Исходный `requirements.txt` преподавателя сохранён в `source_materials/`.
Рабочий список дополняет его пакетами для таблиц, графиков и запуска Jupyter.
Проверенный набор версий каждого запуска сохраняется в `artifacts/pip_freeze.txt`.

## Данные

`prepare_data.py` и `split_ids.json` — неизменённые материалы преподавателя.
JSONL уже подготовлены из исходного RuReviews. Если папки `data/` нет, ноутбук
вызовет скрипт автоматически. Для отдельного запуска:

```bash
python prepare_data.py
```

Скрипт проверяет контрольные суммы исходного CSV и разбиения. Не заменяйте списки
ID случайным train/test split. Скачивание моделей при первом запуске требует сети;
дальше используются кеш и закреплённые ревизии из `model_revisions.json`.

## Модели и протокол

- TF-IDF: word (1, 2) и char_wb (3, 5), до 60 000 признаков, `min_df=2`,
  `sublinear_tf=True`; LogisticRegression, C=1, max_iter=1500.
- ruBERT: `cointegrated/rubert-tiny2`, 2 эпохи, LR=5e-5, batch size=32,
  max_length=128, динамический padding, AdamW, float32; выбор эпохи по полному validation.
- Генератор: `Qwen/Qwen2.5-0.5B-Instruct`, закреплённый commit SHA, greedy decoding,
  максимум 64 новых токена. Три few-shot примера берутся строго из протокола.
- Seed=42. По умолчанию используется CUDA при доступности, иначе CPU. На Apple Silicon
  выбран CPU; MPS не включён автоматически. CPU ограничен четырьмя потоками.
- У генератора сохраняются исходный текст ответа, сообщения, токены продолжения,
  ID отзыва, модель, ревизия и параметры. Парсер отвергает повторы ключа и лишний текст.
- Решения фиксируются в `selection.json` до test. Прогнозы для 150 общих ID выбираются
  из полных test-прогнозов по ID с сохранением порядка.

Первые загрузки моделей занимают место на диске; генератор работает локально без API.
Полный CPU-прогон может быть длительным. Прогнозы генератора журналируются после каждого
отзыва. До начала test прерванный запуск можно повторить с тем же RUN_NAME:
совпадающие ответы берутся из журнала, а несовместимые настройки вызывают ошибку.
Если test уже начат, не запускайте заново подбор в том же RUN_NAME. Для отдельного
воспроизводимого прогона задайте новое имя; не меняйте гиперпараметры по результатам test.

## Colab

Загрузите в одну папку ноутбук, `experiment_utils.py`, `reload_benchmark.py`,
`prepare_data.py`, `split_ids.json` и `requirements.txt`. Перейдите в эту папку,
раскомментируйте `%pip install -r requirements.txt`, установите зависимости и
перезапустите ядро. Затем выполните ноутбук сверху вниз. `answers.md` храните рядом.
Перед завершением Colab скачайте папку `runs/` и выполненный ноутбук.

## Результаты

Все результаты одного запуска находятся в `runs/<RUN_NAME>/`:

| Файл/папка | Содержание |
| --- | --- |
| `results/metrics.csv`, `metrics.md` | Общая таблица validation и test |
| `results/threshold_validation.csv` | Все 19 порогов, TP/FP/FN, precision/recall |
| `results/manual_review_test.json` | Проверка выбранного порога на test |
| `results/tfidf_test.jsonl`, `rubert_test.jsonl` | Прогнозы с ID и вероятностями |
| `results/comparison_150.jsonl` | Три метода на одних 150 test-отзывах |
| `results/generator_raw/validation_*.jsonl` | 60 исходных ответов validation |
| `results/generator_raw/test_selected.jsonl` | 150 исходных ответов test |
| `results/injection_raw_12.jsonl` | 12 исходных ответов prompt injection |
| `results/injection_summary.csv` | Валидность и изменения меток в парах |
| `results/error_analysis.md` | Числа, конкретные ошибки и расхождения |
| `results/recommendation.md` | Рекомендация с вычисленными метриками |
| `results/reload_check.json` | Проверка совпадения после загрузки в новом процессе |
| `results/latency.csv` | Три замера и медиана для каждого размера батча |
| `tensorboard/` | Loss, validation macro-F1 и Text с ошибкой |
| `artifacts/selection.json` | Решения, зафиксированные до test |
| `artifacts/rubert_best/` | Локальные модель и токенизатор, не для сдачи |

```bash
python -m tensorboard.main --logdir runs/run_01/tensorboard
python check_logic.py
```

## Перед сдачей

1. Проверьте, что все ячейки выполнены без ошибок и создан `results/manifest.json`.
2. Проверьте разбор конкретных отзывов и результаты экспериментов.
3. Заполните `answers.md` ответами на контрольные вопросы.
4. Приложите ноутбук, код, инструкции, таблицы, предсказания, исходные ответы и TensorBoard.
5. Не прикладывайте `.venv`, `.cache`, модельные веса и ключи.

Материалы: https://drive.google.com/drive/folders/1Ps1KyfudoA8-yN4hV956W7KMnLz2kLKB
