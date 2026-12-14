# FIB-WM · карта проекта

[Liquid v2](research/liquid_v2.md) описывает GPU-генерацию на work-pc, расширенную сетку TTT Ni и Al на 2 048 и 8 192 атомах, новые очереди обучения H200 и пути журналов.

## Зарождение из жидкости · Ni и Al

[Протокол liquid_v1](research/liquid.md) описывает независимые расплавы, длинные горизонты и проверку формы TTT. В `runs/liquid_v1` на gpu-gw хранятся размеченные пакеты, на H200 работают две очереди без W&B (GPU 0 и 2). В Windows лежат [таблицы и графики](runs/liquid_v1/launch.md). На время передачи проверенных пакетов через `tools/liquid/relay.py` нужны оба подключения VPN.

Основной Git-репозиторий расположен на work-pc в `/home/tehbek/code/PointCloudMaterials/tri_ib_world_model`. Рабочий каталог Windows — `C:/Users/Legion/Documents/ChatGPT/PCM_local`. Сверяйте исходники до публикации с помощью PowerShell 7.3+ и SSH.

```powershell
./tools/project.ps1
./tools/project.ps1 -Pack
./tools/project.ps1 -Runs
```

Первая команда сравнивает основные файлы на Windows и work-pc по SHA-256. Вторая создаёт локальный архив `runs/releases/fibwm-<id>.tar.gz` из проверенного дерева и списка SHA256SUMS. Третья проверяет три каталога серии, включая неизменность всех модулей, протоколов и тестов. Передача на серверы выполняется отдельно.

## Текущая серия

На всех машинах каталог серии относительно указанного корня — `runs/sphere_ib_v1`. Кластеры доступны через VPN. Для истории изменений используйте Git на work-pc, для точного воспроизведения — файлы серии и её манифест.

| Машина | Корень | Назначение |
|---|---|---|
| Windows | `C:/Users/Legion/Documents/ChatGPT/PCM_local` | Код, архивы, локальные таблицы и рисунки в `summary` и `comparison`, веса локальных и медленных моделей |
| work-pc | `/home/tehbek/code/PointCloudMaterials/tri_ib_world_model` | Git и отдельный каталог для проверки кода на CPU |
| H200 | `/data/materials_rev_20261209` | Обучение, все прогнозы и метрики. GPU 0 и 2. Журналы хранятся рядом с каталогами серии. W&B отключён |
| gpu-gw | `/home/ids/vmorozov/ml_world_models_20261207` | Исходные траектории в `datasets`, сбор полей и атомных эталонов через Slurm на CPU |

В каталоге H200 `study` хранит первые 20 обучений и независимые измерители. Данные `panel` относятся к начальным окнам. Непрерывные локальные поля лежат в `dense`, 12 новых локальных обучений в `kinetics`. Из `continuous/train` используются только статистики, `prefix/train` содержит начальные истории. Проверки находятся в `continuous/dev` и `continuous/blind`, эталоны обучения в `audit`. Медленные веса и ансамбли находятся в `slow`. Путь к основному варианту для первого сида — `kinetics/dense/weights.pt` вместе с `slow/coupled-42/weights.pt`. Файлы `comparison/ttt.csv` и `comparison/scores.csv` относятся к итоговому сравнению. [Подробности](research/sphere_ib.md).

## Новая серия

После передачи проверенного архива в `releases` сервера распакуйте его в новый каталог. Сравнение версий не зависит от времени изменения файлов.

```sh
set -eu
archive="$PWD/releases/fibwm-ID.tar.gz"
mkdir runs/new_series
cd runs/new_series
tar xzf "$archive"
sha256sum --quiet -c SHA256SUMS
export PYTHONPATH="$PWD" WANDB_MODE=disabled
```

## Управление битрейтом

Серия [rate_v1](research/adaptive_rate.md) выполняется в отдельном каталоге `/data/materials_rev_20261209/runs/rate_v1` на H200. В нём `rate/fits` содержит веса и прогнозы, `rate/report` — сводки, `rate/logs` — журналы заданий. Исходный набор `sphere_ib_v1` используется только для чтения ранее обученных моделей и данных. На gpu-gw в `runs/sphere_ib_v1/rate_data` готовятся проверочные поля и атомные эталоны. В Windows в `runs/rate_v1/rate/report` хранится снимок результатов на момент выгрузки.

## Расширение температур

На gpu-gw в `runs/flanks_v1` запущены траектории для склонов TTT и LJ. Сводки лежат в `rate/edges/report` и `lj_data`, исходные координаты в `datasets/thermal_ttt_slopes_010ps`, `datasets/lj_spheres_010tau` и `datasets/lj_arrest_010tau` относительно корня проекта сервера. Для 248 расплавов физических материалов передача на H200 идёт через `tools/deliver_slopes.ps1`. Для этого на рабочем компьютере нужен доступ к обоим кластерам. [Температуры и протокол](research/temperature_edges.md).

## Кинетика зародышей

[Проверка появления, выживания и роста](research/nucleation.md) использует только замороженные модели. На gpu-gw каталог `runs/flanks_v1/fate` содержит разметку по атомам, реальные поля для измерителей и начальные истории. На H200 каталог `runs/rate_v1/fate` содержит копию данных для оценки, свободные продолжения и `report`. В Windows снимок таблиц, рисунков и разбор находятся в `runs/rate_v1/fate/report`.

## Архивы

Предыдущий код с фиксированной сеткой находится в `fibwm-0621010c8216.tar.gz`. Старые каталоги запусков сохраняют собственный код и исходный шаг. На H200 это `ttt_v2`, `ttt_hyp_v1`, `ttt_jk_v1`, `ttt_drift_v1`, `ttt_spatial_v1`. На gpu-gw — `fib_ttt_v2`, `gle_v2`, `paired_ttt` и `ttt_spatial_v1`. На work-pc — `ttt_fi_v1` и `diagnose_v2`. Протоколы старых серий читаются с их снимками. Папки `research/landscape`, `research/hypotheses/evidence`, `thermal_ttt` и архивы данных в состав релиза исходников не входят.

## Условная динамика и прекурсор

В [новой серии](research/conditional.md) H200 хранит парные веса и независимые проверки в `runs/conditional_v1/dynamics`. Подкаталог `report` содержит графики и сводки. На gpu-gw разметка и срезы находятся в `runs/flanks_v1/fate`. Снимок таблиц, рисунков и новых весов есть в Windows в `runs/conditional_v1/dynamics`. Код старой серии `rate_v1` сохранён с её весами.

## Потери информации и память

[Проверка Ni, Al и LJ](research/information.md) хранится на H200 в `runs/conditional_v1/information`. Контрольные таблицы, графики, прогнозы и новые веса также лежат в Windows по тому же относительному пути. На gpu-gw исходная МД остаётся в `datasets`, временные результаты LJ и проверки измерителей вынесены в `/scratch/PERSO/vmorozov/fibwm_20261212_transit`. Туда же перемещены четыре дублирующих архива передачи `md-fate-{starts,groups,interruptions,mobility}-1.tar`. Для повторного запуска используйте код из актуального выпуска и отдельный рабочий каталог.

## Память движения

[Серия без лимита KL](research/motion.md) запускается на H200 в `runs/motion_v2`. Веса и журнал переобучения хранятся в `motion/twelve`, медленные модели в `motion/modes`, контрольные таблицы в `motion/report`. `runs/motion_v1` содержит короткие прогоны и прерванную серию с прежним расписанием. Для ночной очереди с 12 на 13 декабря доступ к GPU 1 выделен только до 08:00 по Парижу.

## Совместное обучение и смешанные горизонты

[Протокол и распределение заданий](research/mixed.md) размещены в каталоге `runs/motion_v3` на H200, gpu-gw и work-pc. Общие веса и таблицы собираются на H200. На GPU-gw большие входные данные вынесены в `/scratch/PERSO/vmorozov/fibwm_20261212_transit/motion_v3`. На work-pc используется RTX 5090. В Windows передача результатов проходит через `tools/motion_return.ps1`, её состояние хранится в `runs/motion_v3/return/status.log`. Веса прошлой серии и их расписание остаются в `runs/motion_v2` на H200.
