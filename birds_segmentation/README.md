# Сегментация птиц

U-Net с энкодером ResNet-18 (ImageNet) и собственным декодером. На входе изображение, на выходе бинарная маска птицы. Все команды ниже выполняются из папки `birds_segmentation`.

## Установка

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Данные

Архив распаковать в корень проекта:

```text
data/train/images/<птица>/<имя>.jpg
data/train/gt/<птица>/<имя>.png
data/val/images/...
data/val/gt/...
```

Пара находится по относительному пути. Маска читается по первому каналу и бинаризуется порогом 127. Одноканальные изображения приводятся к RGB.

## Обучение

```bash
python train.py --config configs/exp3_final.yaml --data-root data --runs-dir runs
```

Параметры лежат в `configs/*.yaml` (OmegaConf). В `runs/<имя>` пишутся `metrics.jsonl`, `summary.json`, конфиг, `checkpoints/best.pt` и логи TensorBoard:

```bash
tensorboard --logdir runs
```

## Оценка на val

```bash
python evaluate.py --checkpoint weights/unet_best.pt --data-root data --split val --output runs/eval_val.json
```

Средний IoU: 0.8901 на исходном разрешении при пороге 0.5.

## Маски для новой папки

```bash
python predict.py --checkpoint weights/unet_best.pt --images-dir <папка> --output-dir <куда>
```

На входе папка с изображениями: либо с подкаталогом `images/`, либо сразу с подпапками птиц. На выходе PNG 0/255 в исходном разрешении, относительные пути сохраняются. Маски для предсказания не нужны.

## Ускоренный инференс

```bash
python export_onnx.py --checkpoint weights/unet_best.pt --output weights/unet.onnx
python quantize_onnx.py --input weights/unet.onnx --output weights/unet_int8.onnx
python benchmark.py --checkpoint weights/unet_best.pt --onnx weights/unet.onnx --quantized weights/unet_int8.onnx --data-root data --output runs/benchmark.json
```

На CPU: 44.2 мс на изображение у PyTorch, 37.6 мс у int8 ONNX. Ускорение 1.15-1.17x в зависимости от запуска. IoU на val отличается не больше чем на 0.0006.

## Веса

`weights/unet_best.pt` — лучший чекпоинт (val IoU 0.8908 на 256 px, 0.8901 на исходном разрешении). Конфиг сохранён внутри чекпоинта и в `configs/exp3_final.yaml`. Рядом лежит `weights/unet_int8.onnx`.

## Эксперименты

| запуск | разрешение | эпохи | лосс | аугментации | val IoU |
|---|---|---|---|---|---|
| exp1_baseline | 160 | 3 | BCE | нет | 0.8609 |
| exp2_aug_dice | 192 | 4 | BCE + Dice | да | 0.8619 |
| exp3_final | 256 | 10 | BCE + Dice | да | 0.8908 |

IoU в таблице на разрешении обучения, на исходном разрешении: 0.8513, 0.8639, 0.8901. Подробнее в `report.md`.

## Файлы

`train.py`, `predict.py`, `evaluate.py` — обучение, предсказание, метрика.
`export_onnx.py`, `quantize_onnx.py`, `benchmark.py` — ONNX и замер скорости.
`src/birds/` — данные, модель, лоссы, метрики, обучение, инференс.
`configs/` — конфиги, `weights/` — веса, `runs/` — логи, `report_assets/` — графики.
