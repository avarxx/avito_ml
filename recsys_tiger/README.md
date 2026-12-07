# ДЗ 7. TIGER на MovieLens 100K

Сравниваем TIGER с BERT4Rec и популярностью по Recall@5, NDCG@5, Recall@10 и NDCG@10.

## Как устроен TIGER

RQ-VAE переводит признаки фильма в вектор и квантует его по частям: на каждом уровне берётся ближайший вектор к остатку и вычитается. Индексы этих векторов образуют базовый код; последний токен различает фильмы с одинаковым базовым кодом.

Transformer получает коды фильмов из истории и предсказывает код следующего фильма по одному токену. Поиск перебирает только продолжения, ведущие к полному коду из каталога; по коду возвращаем `item_id`. [Статья](https://proceedings.neurips.cc/paper_files/paper/2023/file/20dcab0f14046a5c6b02b61da9f13229-Paper-Conference.pdf)

## Запуск

Нужны Python 3.11 и CPU. Из корня проекта:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python -m pytest -q
python run.py --model baseline --split val
python run.py --model bert4rec --split val
```

Последние две команды дают метрики бейзлайнов на val. Веса BERT4Rec лежат в `checkpoints/bert4rec.pt`.
