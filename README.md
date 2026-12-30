# LagWM v7.0 и PhaseWM v8.3

Обе модели прогнозируют координаты и скорости частиц и размеры периодической ячейки. На вход подают **17 последовательных кадров молекулярной динамики (МД)**. История охватывает 16 интервалов по 0,1 пс, то есть 1,6 пс. Стандартный длинный прогноз содержит 960 новых кадров и охватывает 96,0 пс.

| Модель | Как строится прогноз | Обучение |
| --- | --- | --- |
| [LagWM v7.0](lagwm/) | Модель переносит скрытую память вместе с частицами и обновляет её по локальному окружению. | `python -m lagwm.train` |
| [PhaseWM v8.3](phasewm/) | Модель интегрирует движение в фазовом пространстве с учётом внешних условий. В режиме `multi_law` она определяет код взаимодействия по истории. | `python -m phasewm.train` |

При обучении и свободной симуляции оператор делает один шаг за 0,1 пс. Для прогноза на 1,6 пс в функцию потерь входят все 16 шагов. При подготовке архивов проверяйте разности сохранённых временных меток, включая стыки сегментов. Веса и результаты хранят шаг оператора. При сравнении экспериментов сохраняйте физический горизонт и запускайте архивные модели с исходным шагом.

## Быстрая проверка

Запускайте команды из корня репозитория. Для тестов на CPU нужны Python 3.11+, PyTorch, NumPy, SciPy, pandas и pytest. Для запуска нативных движков МД нужны Linux, компилятор C++, NVIDIA GPU, CUDA и NVRTC. Ускоренные ядра моделей используют Triton при его наличии.

```sh
python -m pytest -ra tests/test_v70_lagrangian.py tests/test_v83_phasewm.py tests/test_eam_alloy.py tests/test_tersoff_gpu.py tests/test_vashishta_gpu.py
python -m lagwm.train --help
python -m phasewm.train --help
python -m tools.liquid.v70_eval --help
```

## Обучение на готовых данных

В примерах замените пути в `input/` на свои и выберите новые каталоги для результатов. Обе команды выполняют одно обновление на CPU с горизонтом 16 кадров (1,6 пс).

**LagWM** читает архивы `.npy` и `.npz` через [lagwm/data.py](lagwm/data.py). Для одного окна нужны как минимум 33 последовательных кадра. Обучение сохраняет веса в `tmp/lag/latest.pt`.

```sh
python -m lagwm.train --archives input/trajectories --out tmp/lag --horizons 16 --updates 1 --batch 1 --device cpu
```

**PhaseWM** использует [сценарии экспериментов](tools/liquid/v83_experiment.py). Команда `build-multitemp` создаёт банк траекторий на GPU. Если банк уже есть, достаточно второй команды. Параметр `--fork-every 0` отключает дополнительные запуски МД при обучении. Веса попадут в `tmp/phase/checkpoint.pt`.

```sh
python -m phasewm.train build-multitemp --material Al --out tmp/al.pt --gpu 0
python -m phasewm.train run-multitemp --bank tmp/al.pt --out tmp/phase --gpu -1 --fork-every 0 --updates 1 --batch 1 --max-h 16
```

## Общая симуляция и оценка

[Модуль оценки](tools/liquid/v70_eval.py) выбирает симулятор по полю `version` в файле весов. Для обеих моделей `stream` выдаёт блоки координат, скоростей и размеров ячейки. В этом примере из одной истории получаются две траектории по 16 кадров.

```python
from lagwm.data import read_archive
from tools.liquid.v70_eval import load_any_simulator

model, sim = load_any_simulator("tmp/phase/checkpoint.pt", "cpu")
prefix = read_archive("input/trajectory.npz").window(0, 0)
q, v, box = (x[None] for x in prefix[:3])
for positions, velocities, boxes in sim.stream(q, v, box, 16, draws=2, types=prefix.types, chunk=8):
    print(positions.shape, velocities.shape, boxes.shape)
```

Для PhaseWM можно передать `protocol=ProtocolControl(...)` в `stream`. Если протокол сохранён в весах, симулятор применяет его по умолчанию. При оценке модели без фиксированного протокола `law-eval` и `ttt40` берут температуру и параметры материала из соответствующего опыта.

[Движки МД](tools/md/) поддерживают EAM/FS, EAM-alloy, Tersoff и Vashishta. [Модуль разметки](tools/liquid/gpu_labels.py) определяет кристаллические группы по локальному порядку. Для сравнения моделей используйте одинаковые исходные истории и эталоны МД.

| Команда оценки | Назначение |
| --- | --- |
| `cache-raw` | Подготовить на GPU начальные истории для выбранных материалов. |
| `law-eval` | Сопоставить прогнозы с эталонными полями МД для зародышей разных размеров и форм и для плоского фронта. |
| `ttt40` | Оценить время достижения заданной доли кристаллических атомов. |
| `scale-stress` | Проверить устойчивость прогноза при заданном числе частиц. |

Пример короткой проверки на архиве с 2048 частицами и подсказки по входным файлам для остальных режимов.

```sh
python -m tools.liquid.v70_eval scale-stress --weights tmp/lag/latest.pt --archive input/trajectory.npz --n 2048 --steps 16 --device cpu --out tmp/stress.csv
python -m tools.liquid.v70_eval cache-raw --help
python -m tools.liquid.v70_eval law-eval --help
python -m tools.liquid.v70_eval ttt40 --help
```
