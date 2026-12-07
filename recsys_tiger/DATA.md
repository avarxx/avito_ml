# Данные MovieLens 100K

```sh
python3 -B prepare.py
python3 -B -m unittest discover -s tests -p test_data.py -v
```

`prepare.py` скачивает [ml-100k](https://grouplens.org/datasets/movielens/100k/), сверяет SHA-256 и пишет JSON в `data/`. Повторный запуск берёт архив из `data/`; свой архив — `python3 -B prepare.py --zip /path/to/ml-100k.zip`.

## Выборки

Сохраняются все 100 000 оценок (включая однозвёздные) по времени; при равном времени первым идёт меньший `item_id`. `s` — фильмы пользователя по порядку. `s[-2]` — цель val, `s[-1]` — цель test; в историю test входит `s[-2]`.

| Файл | Содержимое | Размер |
|---|---|---:|
| `train.json` | `s[:-2]` | 943 пользователя, 98 114 событий |
| `val.json` | `[s[:-2], s[-2]]` | 943 запроса |
| `test.json` | `[s[:-1], s[-1]]` | 943 запроса |
| `catalog.json` | 35 признаков на фильм | 1682 фильма |

Ключи в `train.json` и `catalog.json` — строки, ID внутри — числа. Запросы отсортированы по ID пользователя.

Пары для TIGER — каждый непустой префикс с продолжением, 97 171:

```python
for seq in train.values():
    for i in range(1, len(seq)):
        history, target = seq[:i], seq[i]
```

## Признаки фильма

Первые 19 — жанры из `u.item` (включая `unknown`). Последние 16 — из названия: байты в нижний регистр, фрагменты по `[a-z0-9]+` (годы тоже), для каждого `sha256(token).digest()[0] % 16` → `1.0` в ячейку. Оценки, даты и популярность не используются.

## Источник

GroupLens, University of Minnesota. Цитировать: F. Maxwell Harper, Joseph A. Konstan, *The MovieLens Datasets: History and Context* (2015). Условия — в `ml-100k/README` в архиве. Исходные записи и готовые JSON в репозиторий не выкладывать; для распространения и коммерции нужно разрешение.
