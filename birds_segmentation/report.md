# Отчёт

## Данные

8382 пары в train, 1406 в val, 200 классов. Маски на диске с антиалиасингом (0, 51, ..., 255), поэтому бинаризуются порогом 127. Многоканальная маска читается по первому каналу. Изображения разного размера, все `.jpg`, фон и птица есть на каждом. Валидация только на выданном val, закрытый test не использовался.

![примеры](report_assets/data_samples.png)

## Модель

U-Net. Энкодер ResNet-18 с весами ImageNet, отдаёт признаки после stem и layer1-layer4 (1/2, 1/4, 1/8, 1/16, 1/32). Декодер свой: upsample, конкатенация skip-признака, две свёртки 3x3 с BatchNorm и ReLU на каждом уровне. Последний слой 1x1 с одним каналом, на выходе логиты. Параметров 14.3M: 11.2M в энкодере, 3.15M в декодере.

## Обучение

BCEWithLogits + Dice. AdamW: 1e-3 для декодера, 1e-4 для энкодера, weight decay 1e-4. Одна эпоха warmup, потом cosine. Батч 16, 256 px, 10 эпох. Аугментации: случайный кроп 0.7-1.0, отражение, поворот ±10°, color jitter, blur. Чекпоинт выбирается по val IoU, seed 42. Обучение на MacBook Air M3 (MPS), 39 минут.

## Эксперименты

| запуск | разрешение | эпохи | лосс | аугментации | val IoU | val IoU, исходное |
|---|---|---|---|---|---|---|
| exp1_baseline | 160 | 3 | BCE | нет | 0.8609 | 0.8513 |
| exp2_aug_dice | 192 | 4 | BCE + Dice | да | 0.8619 | 0.8639 |
| exp3_final | 256 | 10 | BCE + Dice | да | 0.8908 | 0.8901 |

В exp1 нет аугментаций и Dice. В exp2 они добавлены, в exp3 разрешение поднято до 256 и увеличено число эпох.

![сравнение](report_assets/experiments.png)
![кривые exp3](report_assets/exp3_final_curves.png)

## Результат

Лучшая модель exp3_final: 0.8908 на разрешении обучения и 0.8901 на исходном. Ниже распределение IoU по изображениям и примеры предсказаний.

![гистограмма](report_assets/val_iou_hist.png)
![предсказания](report_assets/predictions.png)

## Ускоренный инференс

ONNX (opset 17), затем динамическое квантование весов в int8. Замер на CPU: батч 8, 8 потоков, 3 прогрева, 20 итераций, только прямой проход модели.

| вариант | мс / изображение | изображений / с |
|---|---|---|
| PyTorch, fp32 | 44.2 | 22.6 |
| ONNX Runtime, fp32 | 44.2 | 22.6 |
| ONNX Runtime, int8 | 37.6 | 26.6 |

Ускорение int8 относительно PyTorch: 1.15-1.17x в зависимости от запуска. IoU на 300 изображениях val: 0.8946 у PyTorch и 0.8949 у int8, разница 0.0003. Размер модели 55 МБ -> 14 МБ. Сравнение честное: одинаковый вход и батч, одна машина, одинаковое число потоков, одинаковые прогрев и число итераций, GPU не используется.

## Воспроизведение

```bash
pip install -r requirements.txt
python train.py --config configs/exp3_final.yaml --data-root data --runs-dir runs
python evaluate.py --checkpoint weights/unet_best.pt --data-root data --split val
python predict.py --checkpoint weights/unet_best.pt --images-dir <папка> --output-dir <куда>
```

Ускоренный инференс:

```bash
python export_onnx.py --checkpoint weights/unet_best.pt --output weights/unet.onnx
python quantize_onnx.py --input weights/unet.onnx --output weights/unet_int8.onnx
python benchmark.py --checkpoint weights/unet_best.pt --onnx weights/unet.onnx --quantized weights/unet_int8.onnx --data-root data
```

Ограничения: закрытый test недоступен, TTA и ансамбли не используются, квантование немного меняет вероятности. Время обучения зависит от железа, метрика воспроизводится за счёт seed и конфигов.
