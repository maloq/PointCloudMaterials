# Измерение TTT и воспроизведение серии

[Итоги и ограничения](../research/sphere_ib.md) · [Машины](../MACHINES.md)

## Событие и цензурирование

Для Ni, Al и Fe [внешний измеритель](observations.py) использует атомные метки OVITO PTM. Группы определяются связностью при периодических границах. В локальных полях разметки сохраняются массы в группах из 2–3 атомов, от 4 атомов, от 30 атомов и при устойчивом членстве в группах от 4 атомов. Последнее означает пять кадров для того же атома. Исчезновение и слияние группы с сохранением идентификаторов отдельно не моделируются.

Для TTT берём долю атомов в группах от 4 атомов. [Пороговые времена](evaluate.py) отсчитываются от конца истории до первого из пяти последовательных кадров с долей не ниже 1, 5, 10, 20 или 50 %. Пять кадров охватывают 0,4 пс. Уровень 10 % выбран для сопоставления серий. Это операционное определение степени превращения. Размер критического зародыша по нему установить нельзя.

Пустое время означает отсутствие подтверждения. При расчёте ограниченного среднего в него входит последняя проверяемая дата начала. Если после истории осталось N шагов, граница равна (N − 4) × 0,1 пс. Доля состоявшихся событий публикуется отдельно. Эталон МД и модель имеют одинаковый горизонт для каждого материала. Сначала усредняются повторы одного расплава, затем независимые расплавы и обучения с равным весом.

Измеритель [Meter](meter.py) обучается отдельно на полях и атомных массах обучающих расплавов. Для всех сравнений с `dense` сохранён один `study/meter-joint.pt`. При обучении любых частей симулятора метки, группы, номер расплава, материал, температура и результат TTT отсутствуют в признаках и функции потерь.

## Исходные данные

Команды выполняются из нового каталога серии с `PYTHONPATH=$PWD` в отдельном окружении. Для пересчёта данных на gpu-gw используйте `sbatch tools/pilot/build.sbatch`, `sbatch tools/kinetics/panel.sbatch` и `sbatch tools/kinetics/truth.sbatch`. Первый скрипт собирает 18 обучающих расплавов и 16 тестов, включая 4 проверки масштаба. Второй обрабатывает 116 полных траекторий и разделяет статистики обучения и проверочные данные. Третий независимо измеряет эталон МД для обучающей части. Пути сырой МД заданы относительно `../../datasets`. Проверки масштаба читают файлы из соседней серии `ttt_spatial_v1/memory/size`.

Перенесите каталог `panel`, содержимое архивов `stats.tar`, `prefix.tar`, `dev.tar`, `blind.tar`, `truth.tar` и исходники 18 расплавов со значением `pilot=True` из [списка](../tools/kinetics/panel.py) вместе с манифестом Ni в `raw18` на H200. Для повторного расчёта полей вместо `raw18` можно скопировать соответствующие непрерывные файлы `fields.npz` из `continuous/train/<материал>/<расплав>` в `dense/<материал>/train/<расплав>`. Сравните контрольные суммы. Локальные команды ниже подразумевают один видимый H200 и не запускают W&B.

## Новое обучение в чистом каталоге

```bash
export PYTHONPATH="$PWD" WANDB_MODE=disabled
python tools/kinetics/full.py
pilot=(joint zero high fast softenv conditional)
local=(dense moments context mobile)
tags=(Ni Al)
fits=()
for suffix in "" -137 -777
do
  for tag in "${pilot[@]}"; do tags+=("$tag$suffix"); done
  for tag in "${local[@]}"; do fits+=("$tag$suffix"); done
done
python tools/pilot/train.py "${tags[@]}"
python tools/pilot/eval.py "${tags[@]}"
python tools/pilot/free.py "${tags[@]}"
python tools/pilot/rescore.py
python tools/kinetics/replay.py
python tools/kinetics/simulate.py study/{joint,conditional,fast}{,-137,-777} --group train
FIBWM_CUDA_GRAPHS=on python tools/kinetics/train.py "${fits[@]}"
python tools/kinetics/simulate.py kinetics/dense{,-137,-777} study/conditional{,-137,-777} --group blind
for name in matched expanded scalar resample
do
  python tools/kinetics/modes.py "$name" 42 137 777
done
python tools/kinetics/couple.py 42 137 777
for i in 42 137 777
do
  suffix="-$i"
  if test "$i" = 42; then suffix=""; fi
  for name in matched expanded resample scalar coupled
  do
    groups=(train pilot dev)
    if test "$name" = scalar || test "$name" = coupled; then groups+=(alltrain blind); fi
    python tools/kinetics/simulate.py "kinetics/dense$suffix" --slow "slow/$name-$i" --group "${groups[@]}"
  done
done
python tools/kinetics/frozen.py
python tools/kinetics/short.py
python tools/kinetics/report.py
python tools/kinetics/figure.py
python tools/kinetics/uncertainty.py
```

Эти имена каталогов используются только инструментами серии. Веса `slow/coupled-<seed>` хранят хеш локальной модели. Общая история равна 16 полям по 0,1 пс. При подсчёте локальных полей требуется 17 исходных кадров. Разбиения `train` и `pilot` вложены в `alltrain` и `dev`. Складывать их размеры нельзя.

Для дополнительного воспроизведения первичной серии скопируйте `study/meter-joint.pt` в корень серии на gpu-gw как `meter-joint.pt`, запустите `sbatch tools/pilot/tail_md.sbatch`, верните каталог `reference` на H200. Затем выполните `python tools/pilot/report.py` и `python tools/pilot/figure.py`. Итоги первого этапа попадают в `summary`, второго в `comparison`. Оба используют исходные интервалы времени с проверкой на стыках. Для повторного анализа уже рассчитанных ансамблей достаточно двух последних команд соответствующей серии.
