# Запуск и API

Данные — по [DATA.md](DATA.md). Из каталога задания:

```sh
python3.11 -m pip install -r requirements.txt
python3.11 -m pytest -q tests/test_public.py
python3.11 run.py --model baseline
python3.11 run.py --model bert4rec
python3.11 run.py --model tiger --seed 42 --epochs 1
```

`run.py` берёт `data/` рядом со скриптом и считает метрики на `val` (`test.json` не нужен). Другая папка — `--data-dir`, выборка — `--split test|both`.

| `--model` | Что делает |
|---|---|
| `baseline` | Частоты фильмов в `train` (с повторами) по убыванию; при равенстве — меньший ID. |
| `tiger` | Один вызов `fit` с каталогом, историями и числом эпох. |
| `bert4rec` | Готовые веса из `checkpoints/` (или `--checkpoint-dir`). |

## Входные файлы

| Файл | Формат |
|---|---|
| `catalog.json` | `{"item_id": [35 чисел]}`; ключи — строки, ID могут идти с пропусками. |
| `train.json` | `{"user": [item_id, ...]}` по порядку событий; в `fit` идут только списки. |
| `val.json`, `test.json` | `[[history, target], ...]`; `history` может быть пустым. |

## Метрики

На каждый запрос — один вызов `recommend(history, k=10)`. Нужно `min(10, len(catalog))` разных ID по убыванию оценки, включая фильмы из истории; иначе скрипт падает. @5 — первые пять позиций той же выдачи. Попадание на позицию `r <= k`: Recall@k = 1, NDCG@k = 1/log2(r+1). Метрики усредняются, JSON печатается без округления.

## Что реализовать в `submission.py`

`residual_quantize(x, codebooks) -> (codes, quantized)` — `x[N,D]`, `codebooks[L,K,D]`, CPU. На каждом уровне взять ближайший по L2 вектор к остатку и вычесть; при равенстве — меньший индекс. Вернуть индексы `[N,L]` (`torch.long`) и сумму выбранных векторов `[N,D]`.

`make_semantic_ids(item_codes)` — сгруппировать фильмы по коду, отсортировать по числовому ID, дописать номер в группе с нуля (`0` и для одиночного фильма).

`beam_search(step, valid_ids, beam_size, k)` — `valid_ids`: уникальные непустые кортежи одной длины. Старт: `()` и счёт 0. `step(prefix)` даёт логиты по всему словарю следующей позиции; `log_softmax` по всему словарю, затем только допустимые токены каталога, без перенормировки. Счёт — сумма лог-вероятностей. Оставить `beam_size` лучших; при равенстве — лексикографически меньший. Вернуть до `min(k, beam_size, len(valid_ids))` кодов.

`TIGER.fit(catalog, histories, epochs=1) -> self` — `TIGER(seed=42)`. На CPU обучить токенизатор на признаках и Transformer на историях, сохранить отображения код ↔ фильм, вернуть `self`. Классы сетей можно менять.

`TIGER.recommend(history, k) -> list[int]` — ровно `min(k, len(catalog))` разных ID по убыванию оценки для любого `k >= 0`, включая пустую историю. Фильмы из истории остаются кандидатами. Если результатов мало — расширить луч до размера каталога.

## Примеры

```python
import torch
from submission import TIGER, beam_search, make_semantic_ids, residual_quantize

x = torch.tensor([[1.0], [3.0]])
books = torch.tensor([[[0.0], [2.0]], [[0.0], [1.0]]])
codes, q = residual_quantize(x, books)
assert codes.tolist() == [[0, 1], [1, 1]]
assert q.tolist() == [[1.0], [3.0]]
assert make_semantic_ids({9: (4,), 2: (4,), 5: (1,)}) == {2: (4, 0), 9: (4, 1), 5: (1, 0)}

logits = {(): [0., 0.], (0,): [0., 8.], (1,): [0., 0.]}
assert beam_search(lambda p: torch.tensor(logits[p]), [(0, 0), (1, 0)], 2, 2) == [(1, 0), (0, 0)]

model = TIGER().fit({2: [0.0], 9: [1.0]}, [[2, 9], [9, 2]])
assert sorted(model.recommend([], 10)) == [2, 9]
```
