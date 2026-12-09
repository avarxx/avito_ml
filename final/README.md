# Avito CTR

Предсказываем вероятность клика по показанной карточке. Модель: **PLE + контентный encoder + attention по истории + iALS**.

Валеев Анвар, Степан Пертраков, Алексей Ляпин.

Сохранённая модель: **ROC-AUC 0.654207**, logloss **0.302754** на validation. Метки test недоступны.

## Что внутри

- [Прогнозы для test](outputs/test_predictions.csv) — готовый CSV для сдачи: `row_id,click_probability`.
- [Обученная модель](models/history_s42.pt) — веса нейроранкера, PLE и факторы iALS.
- [EDA](notebooks/01_eda.ipynb) — данные, графики и выводы.
- [Архитектура и выбор модели](docs/architecture.md) — решение и результаты гипотез.
- [Презентация](presentation/avito_ctr.pptx) — 10 слайдов.
- `src/avito_ctr/` — признаки, обучение, инференс; `configs/` — настройки; `tests/` — проверки.
- `reports/` — метрики и результаты экспериментов.

## Установка

Python 3.12. Команды выполняются из корня проекта.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

В `data/` нужны `train.parquet`, `val.parquet`, `test.parquet`, `item_embeddings.parquet` и `sample_submission.csv`. Готовые веса находятся в `models/history_s42.pt`. Checkpoint включает нейроранкер, PLE, факторы iALS и нормировку признаков.

Датасет не публикуется. Test-прогнозы и обученная модель включены в репозиторий и архив для сдачи.

## Прогнозы и оценка

```bash
python run.py prepare --data-dir data --cache cache
python run.py predict --data-dir data --cache cache --checkpoint models/history_s42.pt --split val --output outputs/val_predictions.csv
python run.py evaluate --predictions outputs/val_predictions.csv --labels data/val.parquet --output reports/validation.json
python run.py predict --data-dir data --cache cache --checkpoint models/history_s42.pt --split test --output outputs/test_predictions.csv
```

Ответ: `row_id,click_probability`, 200 000 строк в порядке `sample_submission.csv`.

## Обучение и проверки

```bash
python run.py train --data-dir data --cache cache --config configs/train.json --output runs/history_s42
python run.py train --data-dir data --cache cache --config configs/control.json --base-checkpoint runs/history_s42/ple.pt --output runs/control_s42
python run.py train-lgbm --data-dir data --cache cache --output runs/lightgbm
python -m unittest discover -s tests -v
```

Новые веса: `runs/history_s42/history.pt`. iALS обучается на просмотрах до train. Затем контентный encoder, attention и MLP обучаются совместно 5 эпох при фиксированных PLE и iALS. Контроль получает нулевые iALS-признаки. Настройки и seed задаются в JSON. Существующий каталог запуска не перезаписывается; при изменении данных или признаков нужен новый cache.

Сравнение с прежней моделью: `reports/ials_comparison.json`.

Notebook запускается из корня проекта или `notebooks/`. Путь к данным можно задать через `AVITO_DATA_DIR`; графики качества используют `outputs/val_predictions.csv`. В исходном workspace для команд можно указать `--data-dir ../data`.

Проверено на CPU, macOS arm64. Повторное обучение может немного отличаться численно. Validation многократно использовалась для выбора гипотез; её AUC не является оценкой на новом независимом holdout.
