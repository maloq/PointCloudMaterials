"""Generate the Russian scorecard and its machine-readable summaries in the audit run."""

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

V3 = ["v3_full96-777-s9", "v3_full96-137-s9"]
V2 = ["combined96-777", "combined96-137"]
TAGS = V3 + V2
OUT = Path("summary")
OUT.mkdir(exist_ok=True)


def load(tag, file):
    return pd.read_csv(Path("tables") / tag / (file + ".csv"))


def direct(tag, file):
    return pd.concat(
        [pd.read_csv(x) for x in Path("direct", tag).glob(f"*/{file}.csv")], ignore_index=True
    )


def emit(name, data):
    pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.8g")


def avg(a, k, b):
    return (a[k] * a[b]).sum() / a[b].sum()


def gain_ci(df):
    # Exchangeable labels under the same (T, material, ramp). Permute the
    # predictions identically for both seeds by averaging the paired gains.
    grouped = (
        df.groupby(["parent", "material", "T", "cool"])
        .agg({"y": "first", "p": "mean", "gain": "mean"})
        .reset_index()
    )
    rng = np.random.default_rng(42)
    null = np.zeros(4999)
    for _, g in grouped.groupby(["material", "T", "cool"]):
        y, p = g.y.values, g.p.values
        x = p[np.argsort(rng.random((len(null), len(p))), axis=1)]
        null += 2 * ((x - x.mean(1, keepdims=True)) * y).sum(1)
    null /= len(grouped)
    return (1 + (np.abs(null) >= abs(grouped.gain.mean()) - 1e-10).sum()) / (1 + len(null))


def calc():
    meta = {k: json.loads(Path("tables", k, "metadata.json").read_text()) for k in TAGS + ["MD"]}
    if any(v["partial"] or v["parents"] != 340 for v in meta.values()):
        raise ValueError("Incomplete panel")
    test = {
        r["parent"]
        for r in json.loads(Path("audit_split.json").read_text())
        if r["split"] == "test"
    }
    events = []
    kin = []
    place = []
    fields = []
    price = []
    equiv = []
    gains = []
    pieces = []
    tracks = []
    for tag in TAGS + ["MD"]:
        parents = load(tag, "coverage")
        if set(parents.parent) != test:
            raise ValueError("Panel mismatch")
        e = load(tag, "per_melt").merge(
            parents[["parent", "strict"]], on="parent", validate="many_to_one"
        )
        if len(e) != 340 * 5 * 14:
            raise ValueError((tag, len(e)))
        pieces.append(e)
        for k, g in e.groupby(["event", "steps"]):
            events.append(
                dict(
                    tag=tag,
                    event=k[0],
                    steps=k[1],
                    **g[["p", "y", "bs", "baseline", "fair", "shuffled", "gain", "bits"]]
                    .mean()
                    .to_dict(),
                )
            )
        a = load(tag, "kinetics")
        for kind, g in a.groupby("kind"):
            if tag != "MD" and kind == "md":
                continue
            val = dict(
                tag=tag if kind != "md" else "PTM",
                **g[["tiny", "small", "life_ps", "failed", "return8"]].mean().to_dict(),
            )
            for key in ("8_30", "30_100", "1_5", "5_10", "10_50"):
                val[key] = avg(g, key + "_grow", key + "_at_risk")
                val[key + "_risk"] = g[key + "_at_risk"].mean()
            kin.append(val)
        loc = load(tag, "spacetime")
        for horizon, grp in loc.groupby("steps"):
            for name, g in (("all", grp), ("strict", grp[grp.strict]), ("other", grp[~grp.strict])):
                place.append(
                    dict(
                        tag=tag,
                        steps=horizon,
                        subset=name,
                        n=len(g),
                        hits=g.hit.sum(),
                        **g[
                            [
                                "location5",
                                "location10",
                                "location20",
                                "q610",
                                "slow10",
                                "pred_dist",
                                "random_dist",
                                "space_bs",
                                "uniform_bs",
                                "near_all",
                                "loc_rate",
                            ]
                        ]
                        .mean()
                        .to_dict(),
                    )
                )
        if tag == "MD":
            continue
        info = direct(tag, "info")
        for key, g in info.groupby(["anchor", "prior", "lag", "block"]):
            price.append(
                {
                    "tag": tag,
                    "anchor": key[0],
                    "prior": key[1],
                    "lag": key[2],
                    "block": key[3],
                    "n": len(g),
                    "near": g.near.mean(),
                    "far": g.far.mean(),
                    "box": g.box.mean(),
                }
            )
        st = direct(tag, "static")
        if st.parent.nunique() != 45:
            raise ValueError("Field sample incomplete")
        for k, g in st.groupby(["scale", "window", "metric"]):
            fields.append(
                dict(
                    tag=tag,
                    scale=k[0],
                    period=k[1],
                    metric=k[2],
                    n=len(g),
                    **g[["md", "model", "w1", "mmd2"]].mean().to_dict(),
                )
            )
        for name, keys in (
            ("temporal", ["scale", "metric", "lag", "r"]),
            ("spectra", ["scale", "metric", "k"]),
            ("increments", ["kind", "metric", "q", "mob"]),
            ("maps", ["scale", "metric", "lag"]),
            ("region", ["metric", "kind", "phase", "lag", "r"]),
        ):
            obj = direct(tag, name)
            if name == "region":
                # Earlier cached raw runs also reported closed-body sphericity for wrapped domains.
                obj.loc[obj.rg.isna(), "sphericity"] = np.nan
                obj = (
                    obj.groupby(["parent"] + keys, dropna=False)
                    .mean(numeric_only=True)
                    .reset_index()
                )
            reduced = obj.groupby(keys, dropna=False).mean(numeric_only=True).reset_index()
            reduced = reduced.drop(columns=["parent", "T", "cool"], errors="ignore")
            emit(tag + "_" + name, reduced)
        if tag in V3:
            x = load(tag, "short_maps")
            assert set(x.parent) == test
            for key, g in x.groupby(["metric", "method", "lag"]):
                equiv.append(
                    {
                        "tag": tag,
                        "metric": key[0],
                        "method": key[1],
                        "lag": key[2],
                        "spearman": g.spearman.mean(),
                        "mse": g.mse.mean(),
                    }
                )
    for name in TAGS + ["PTM", "MD"]:
        if len(list(Path("tracks").glob(f"*/{name}.done"))) != 45:
            raise ValueError("Incomplete lineages " + name)
        df = pd.concat(pd.read_csv(p) for p in Path("tracks").glob(f"*/{name}.csv"))
        for k, g in df.groupby("bin"):
            # Conditional on an entry. Each melt contributes one mean.
            row = {
                "source": name,
                "bin": k,
                "parents": g.parent.nunique(),
                "entries": len(g),
                "peak": g.peak.mean(),
            }
            for lag in (1, 16, 80):
                for key in ("gone", "increase"):
                    col = key + str(lag)
                    row[col] = g.groupby("parent")[col].mean().mean()
            tracks.append(row)
    allp = pd.concat(pieces)
    for name, tags in (("v3", V3), ("v2", V2)):
        for event in ("p5", "core30", "graph30"):
            for n in (80, 240, 480, 960):
                v = allp[allp.tag.isin(tags) & (allp.event == event) & (allp.steps == n)]
                gains.append(
                    dict(
                        model=name,
                        event=event,
                        steps=n,
                        p_perm=gain_ci(v),
                        **v[["y", "p", "bs", "shuffled", "baseline", "gain", "bits"]]
                        .mean()
                        .to_dict(),
                    )
                )
    for n, z in (
        ("events", events),
        ("kinetics", kin),
        ("location", place),
        ("fields", fields),
        ("price", price),
        ("map", equiv),
        ("lineages", tracks),
        ("gain", gains),
    ):
        emit(n, z)
    bygroup = (
        allp.groupby(["tag", "material", "cool", "event", "steps"])[
            ["p", "y", "bs", "gain", "baseline"]
        ]
        .mean()
        .reset_index()
    )
    emit("protocols", bygroup)
    for tag in V3:
        if not (load(tag, "effect_mean").n == 340).all():
            raise ValueError("Missing intervention starts")


def fmt(x, percent=False):
    if not np.isfinite(x):
        return "—"
    return (f"{100 * x:.1f}%" if percent else f"{x:.3f}").replace(".", ",")


def show(*values, pc=False):
    return [fmt(x, pc) for x in values]


def read(n):
    return pd.read_csv(OUT / (n + ".csv"))


class Page:
    def __init__(self):
        self.html = []
        self.md = []

    def title(self, s):
        self.html.append("<h2>" + escape(s) + "</h2>")
        self.md.append("## " + s + "\n")

    def p(self, s):
        self.html.append("<p>" + escape(s) + "</p>")
        self.md.append(s + "\n")

    def table(self, labels, rows):
        self.md.extend(["| " + " | ".join(labels) + " |", "|" + "---|" * len(labels)])
        html = (
            '<div class="scroll"><table><thead><tr>'
            + "".join("<th>" + escape(x) + "</th>" for x in labels)
            + "</tr></thead><tbody>"
        )
        for row in rows:
            assert len(row) == len(labels), (labels, row)
            self.md.append("| " + " | ".join(row) + " |")
            html += "<tr>"
            for x in row:
                cls = (
                    "bad"
                    if x.startswith(("Плохо", "Хуже", "Слаб", "Потеря", "Мало", "Избыток", "Рано"))
                    else "ok"
                    if x.startswith(("Хорош", "Близко", "Лучше"))
                    else ""
                )
                html += '<td class="' + cls + '">' + escape(x) + "</td>"
            html += "</tr>"
        self.html.append(html + "</tbody></table></div>")
        self.md.append("")

    def save(self):
        title = "Что воспроизводит liquid_v3"
        head = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Аудит liquid_v3</title><style>
body{font:16px/1.53 system-ui;background:#f6f7fa;color:#172939;margin:auto;max-width:1070px;padding:4vw}
h1{font-size:clamp(28px,4vw,47px);letter-spacing:-.04em;margin:.2em 0}h2{font-size:24px;margin-top:1.75em}
p{max-width:94ch}small{color:#17665e;font-weight:700;letter-spacing:.12em}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;font-size:14px;background:white;font-variant-numeric:tabular-nums}
th,td{padding:10px 12px;border-bottom:1px solid #dfe4ea;text-align:right}th{background:#1b3347;color:white}th:first-child,td:first-child{text-align:left}
tbody tr:hover{background:#e8f4fa}.bad{background:#ffede7;color:#9e361b;font-weight:600}.ok{background:#dbf4ea;color:#175943;font-weight:600}
@media print{body{padding:0;background:white}tr{break-inside:avoid}h2{break-after:avoid}.scroll{overflow:visible}}
</style><small>FIB-WM &nbsp; / &nbsp; Ni + Al &nbsp; / &nbsp; 14.12.2026</small>"""
        Path("report.html").write_text(
            head + "<h1>" + title + "</h1>" + "".join(self.html) + "</html>", encoding="utf-8"
        )
        Path("report.md").write_text("# " + title + "\n\n" + "\n".join(self.md), encoding="utf-8")


def report():
    p = Page()
    e = read("events")

    def event(tag, key, n=960, col="p"):
        z = e[(e.event == key) & (e.steps == n)]
        return z[z.tag.isin(tag if isinstance(tag, list) else [tag])][col].mean()

    loc = read("location")
    g = read("gain")
    kin = read("kinetics").set_index("tag")
    short = read("map").query("lag==16").groupby(["metric", "method"]).mean(numeric_only=True)
    loc = loc[loc.steps == 960]

    def place(tags, subset="all"):
        return loc[(loc.subset == subset) & loc.tag.isin(tags)].mean(numeric_only=True)

    p.p(
        "На 340 общих тестовых расплавах v3 хорошо приближает среднюю частоту достижения 5% к концу 96 пс. В начале прогноза эта доля растёт слишком быстро. Модель недооценивает образование устойчивого ядра, а место его появления точнее указывает исходная структура жидкости."
    )
    p.p(
        "Сравниваем два сида 777 и 137. Для каждого расплава и сида сгенерировано 16 продолжений по 960 шагов. В таблицах показано среднее по сидам, если они не вынесены отдельно. Горизонт обучения v3 составляет 48 пс, v2 — 96 пс. Поэтому это сравнение конкретных весов, вклад одного архитектурного изменения из него выделить нельзя."
    )
    p.table(
        ["Проверка", "Оценка v3", "Что видно в данных"],
        [
            ["Структура жидкости", "Лучше v2", "Плотность и распределения Q₄, Q₆ ближе к МД."],
            ["Флуктуации", "Слабые", "Оба сида недооценивают разброс шага q₆."],
            [
                "Память ориентации",
                "Потеря на длинных лагах",
                "Через 16 пс сохраняется около 60% корреляции МД.",
            ],
            [
                "Переход 8 → 30",
                "Мало переходов",
                "В течение 8 пс проходят 4–13% против 17% на полях МД.",
            ],
            ["Место первого ядра", "Плохо", "В чистых стартах почти случайный выбор."],
            [
                "Различия расплавов",
                "Слабые к 96 пс",
                "Перестановка прогнозов почти не меняет точность.",
            ],
            [
                "Суммарная доля 5%",
                "Близко к 96 пс",
                "К 24 пс модель достигает порога слишком часто.",
            ],
        ],
    )
    p.title("1. Успевает ли образоваться кристалл")
    ev = []
    for key, n, label, verdict in [
        ("core8", 960, "Устойчивое ядро ≥8 к 96 пс", "Ранняя стадия"),
        ("core30", 240, "Ядро ≥30 к 24 пс", "Зависит от сида"),
        ("core30", 960, "Ядро ≥30 к 96 пс", "Мало ядер"),
        ("graph30", 960, "Ядро ≥30, графовый метод", "Контроль связности"),
        ("p5", 240, "5% к 24 пс", "Рано"),
        ("p5", 960, "5% к 96 пс", "Близко в среднем"),
        ("p20", 960, "20% к 96 пс", "Поздний рост"),
        ("p50", 960, "50% к 96 пс", "Поздний рост"),
    ]:
        ev.append(
            [
                label,
                *show(
                    event("MD", key, n, "y"),
                    event("MD", key, n),
                    event(V2, key, n),
                    event(V3[0], key, n),
                    event(V3[1], key, n),
                    pc=True,
                ),
                verdict,
            ]
        )
    p.table(["Событие", "Атомы МД", "Поля МД", "v2", "v3 · 777", "v3 · 137", "Вывод"], ev)
    p.p(
        "Атомы МД дают эталон PTM. Столбец «Поля МД» показывает, что увидел тот же замороженный измеритель на реальных полях. Для сравнения симуляций берём структурный измеритель, для графового контроля — отдельный измеритель связности. Расхождение первых двух столбцов характеризует потери при огрублении и считывании."
    )
    p.p(
        "В МД ядро требует общих атомов в компоненте на пяти последовательных кадрах. Для модели это оценка по пяти кадрам. Время указано по кадру подтверждения. Для доли кристалла порог должен держаться пять кадров. Пропуски до 96 пс остаются отдельным исходом. Число 30 задаёт проверяемое событие, физический критический размер из него не следует."
    )
    rows = []
    for event_id, title in (
        ("core8", "Ядро ≥8"),
        ("core30", "Ядро ≥30"),
        ("p5", "5%"),
        ("p20", "20%"),
        ("p50", "50%"),
    ):
        values = []
        for tag in ["MD", *V2, *V3]:
            d = load(tag, "distribution")
            q = d[d.event == event_id]
            values.append(np.average(q.w1_ps, weights=q.n))
        rows.append([title, *show(values[0], np.mean(values[1:3]), *values[3:])])
    p.table(["Время события · W₁, пс", "Поля МД", "v2", "v3 · 777", "v3 · 137"], rows)
    p.p(
        "Здесь сопоставлены полные распределения времён с ограничением на 96 пс. W₁ — среднее расстояние между их квантилями в пикосекундах. Ноль означает совпадение. Усредняем четыре сочетания материала и протокола с весом по числу стартов. Сроки сверх конца окна по этим данным восстановить нельзя."
    )
    p.title("2. Различает ли модель расплавы одной температуры")
    rows = []
    for key, h in (
        ("core30", 80),
        ("core30", 240),
        ("core30", 480),
        ("core30", 960),
        ("p5", 240),
        ("p5", 960),
    ):
        r = g[(g.model == "v3") & (g.event == key) & (g.steps == h)].iloc[0]
        rows.append(
            [
                ("Ядро ≥30" if key == "core30" else "5%") + f" · {h // 10} пс",
                *show(r.baseline, r.bs, r.shuffled, r.gain),
                f"{r.p_perm:.4f}".replace(".", ","),
                fmt(r.bits),
            ]
        )
    p.table(["Цель", "По T", "v3", "Перестановка", "Выигрыш", "p перест.", "Бит/старт"], rows)
    p.p(
        "Ошибка Брайера равна среднему квадрату ошибки вероятности. Меньше — лучше. По T означает частоту среди остальных расплавов того же материала, температуры и охлаждения со сглаживанием ½. Это диагностический ориентир на тестовой группе, а не обученный предиктор. Перестановка случайно меняет местами прогнозы внутри группы. Положительный выигрыш означает пользу индивидуального состояния."
    )
    p.p(
        "Показано среднее ошибок двух сидов. Двусторонняя перестановочная проверка использует 4 999 перемешиваний с одинаковыми перестановками для обоих сидов. Значения p поисковые, без коррекции за множественные сравнения. Биты — выигрыш сглаженного логарифмического прогноза относительно ориентира по T. Это другая величина, чем KL оператора."
    )
    p.p(
        "К 24 пс перестановка заметно портит прогноз ядра, но общий результат v3 при этом мало отличается от простого ориентира по температуре. К 96 пс перестановка почти ничего не меняет и ориентир по температуре выигрывает. Это ограничивает выводы об индивидуальной предсказуемости по текущей модели."
    )
    p.title("3. Где появляется устойчивое ядро")
    rows = []
    for subset, title in (
        ("all", "Все"),
        ("strict", "Без групп ≥4"),
        ("other", "С ранней структурой"),
    ):
        v = place(V3, subset)
        rows.append(
            [
                title,
                str(int(v.hits)) + " / " + str(int(v.n)),
                *show(
                    51 / 512, v.slow10, v.q610, place(V2, subset).location10, v.location10, pc=True
                ),
            ]
        )
    p.table(
        ["Старт", "Ядер / стартов", "Случайно", "Малая подвижность", "Начальный Q₆", "v2", "v3"],
        rows,
    )
    p.p(
        "Доля попаданий в 51 наиболее перспективную ячейку из 512 среди расплавов с событием в МД. Прогноз строится от начала выдержки после 1,6 пс истории. Равные оценки делят места поровну, пустой прогноз даёт случайный уровень. За позицию в МД принята самая плотная ячейка с сохраняющимися атомами при подтверждении, в модели — пик компоненты графового измерителя. Это пространственные приближения. Строгий старт исключает группы от четырёх атомов при охлаждении и в истории, допускает более мелкие структуры."
    )
    p.p(
        "На строгих стартах модель почти не локализует ядро. Карта Q₆ оценивает амплитуду исходного локального порядка. Она сильнее обеих моделей даже без зарегистрированного крупного порядка. Отдельная многоклассовая оценка с исходом «нет события» и все горизонты сохранены в spacetime.csv."
    )
    p.title("4. Сохраняет ли симуляция географию жидкости")
    rows = []
    for key, title in (
        ("order", "Амплитуда q₆"),
        ("align", "Согласованность q₆"),
        ("rho", "Плотность"),
        ("move", "Подвижность"),
    ):
        z = short.loc[key]
        rows.append(
            [
                title,
                *show(*z.loc[["copy", "draw", "ensemble"], "spearman"]),
                fmt(1 - z.loc["ensemble", "mse"] / z.loc["copy", "mse"], True),
            ]
        )
    p.table(["Карта через 1,6 пс", "Копия", "Один прогноз", "Среднее 16", "Снижение MSE"], rows)
    p.p(
        "На каждом из 340 стартов сравниваем пространственный ранг ячеек с будущей МД по Спирмену. Выше — лучше. MSE измеряет амплитуду ошибок. Усреднение 16 симуляций уменьшает MSE, однако для амплитуды q₆ ранжирование мест уступает простой копии начала. Для подвижности ранжирование почти случайно и у копии."
    )
    p.title("5. Малые структуры, исчезновения и рост")
    rows = []
    for key, label, pc in (
        ("tiny", "Атомов в группах 2–3", False),
        ("small", "Атомов в группах 4–29", False),
        ("failed", "Исчезновений до ядра", False),
        ("life_ps", "Длина завершённого эпизода, пс", False),
        ("8_30", "8 → 30 за 8 пс", True),
        ("30_100", "30 → 100 за 8 пс", True),
        ("1_5", "1% → 5% за 8 пс", True),
        ("5_10", "5% → 10% за 8 пс", True),
        ("10_50", "10% → 50% за 8 пс", True),
    ):
        u = kin[key]
        rows.append([label, *show(u.PTM, u.MD, u[V2].mean(), u[V3[0]], u[V3[1]], pc=pc)])
    p.table(["Показатель", "Атомы МД", "Поля МД", "v2", "v3 · 777", "v3 · 137"], rows)
    p.p(
        "Верхние две строки показывают среднюю суммарную массу во всех группах указанных размеров. Эпизод длится, пока в боксе есть хотя бы одна группа ≥4. Подсчитаны завершённые эпизоды до первого ядра ≥30 или конца наблюдения. Это характеристика системы, отдельные группы могут сменять друг друга. Сам измеритель недосчитывает исчезновения даже на МД."
    )
    p.p(
        "Переходы считаются среди продолжений, у которых после первого подтверждения нижней границы доступно полное окно 80 шагов. Используется крупнейшая группа в системе или общая доля. При вычислении вероятностей учитывается число подходящих траекторий. Рост до 30 и дальнейший рост могут иметь ошибки противоположного знака."
    )
    p.title("6. Насколько совпадает физика полей")
    p.p(
        "Для детального анализа заранее выбран один тестовый расплав на каждое сочетание материала, температуры и охлаждения. Это 45 расплавов и первая реализация каждого сида. Спектры и корреляции измеряются на равных периодических решётках. Для временных характеристик ниже используется вся траектория, для распределений — общий отрезок до первого подтверждения ядра ≥8 по МД."
    )
    fields = read("fields").query("scale==0 and period=='precore'")
    fieldrows = []
    for k, label in (
        ("rho", "Плотность"),
        ("Q4", "Q₄"),
        ("Q6", "Q₆"),
        ("move", "Квадрат смещения"),
        ("align", "Согласованность q₆"),
        ("W6", "W₆"),
    ):
        d = fields[fields.metric == k].set_index("tag").w1
        fieldrows.append(
            [
                label,
                *show(d[V2].mean(), d[V3[0]], d[V3[1]]),
                "Лучше v2" if d[V3].mean() < d[V2].mean() else "Хуже v2",
            ]
        )
    p.table(["Расстояние W₁ / σ МД", "v2", "v3 · 777", "v3 · 137", "Сравнение"], fieldrows)
    p.p(
        "Ноль означает совпадение одномерных распределений. Расстояние 1 соответствует расхождению на одно стандартное отклонение поля МД. Показаны компактные сферы. Сохранены также широкие сферы, совместные распределения и MMD. Q и W считаются по усреднённым гармоникам, подвижность — по смещению за 0,1 пс."
    )
    rows = []
    for lag in (1, 4, 16, 40, 80, 160, 320, 640):
        a = []
        for tag in TAGS:
            z = (
                read(tag + "_temporal")
                .query("scale==0 and metric=='q6' and r==0 and lag==@lag")
                .iloc[0]
            )
            a.append(z.model)
        rows.append([fmt(lag / 10), *show(z.md, np.mean(a[2:]), *a[:2])])
    p.table(["Лаг, пс", "C₆ МД", "v2", "v3 · 777", "v3 · 137"], rows)
    p.p(
        "C₆ — корреляция компонент поля q₆ в тех же ячейках после вычитания среднего по объёму каждого кадра. На коротких лагах v3 сохраняет ориентацию слишком долго, к 8 пс она уже ослаблена сильнее МД. При больших лагах точек отсчёта меньше."
    )

    p.title("7. Какие входы использует оператор")
    eff = [load(t, "effect_mean").set_index("arm") for t in V3]
    rows = []
    for arm, label in (
        ("no_motion", "Без информации о движении"),
        ("swap_env", "Чужой e при той же T"),
        ("mean_env", "Средний e в группе"),
        ("no_l6", "Без ℓ=6 в z₀"),
        ("no_l4", "Без ℓ=4 в z₀"),
        ("rotate", "Повороты в разных ячейках"),
        ("tiles", "Перестановка кубов 2³"),
        ("reverse", "Обратный порядок истории"),
        ("patch", "Замена области максимума Q₆"),
    ):
        a, b = [f.loc[arm] for f in eff]
        rows.append([label, *show(a.change, b.change, pc=True), *show(a.delta_bs, b.delta_bs)])
    p.table(["Изменение", "Абс. Δp · 777", "Абс. Δp · 137", "ΔBS · 777", "ΔBS · 137"], rows)
    p.p(
        "Исход — устойчивое ядро ≥30 к 24 пс, 240 шагов. Восемь парных реализаций на расплав и вариант с общим случайным шумом. |Δp| — среднее абсолютное изменение вероятности. Положительное ΔBS означает ухудшение после вмешательства. Состояние e меняли внутри одной температуры, материала и скорости охлаждения. Подвижность заменяли обучающим средним, векторы смещения обнуляли."
    )
    p.p(
        "Движение и глобальное окружение сильно меняют прогноз. Перестановка e почти не меняет среднюю точность, поэтому чувствительность нельзя отождествлять с полезностью. Локальные повороты вокруг одной оси, перемешивание кубов и обнуление блоков могут вывести модель за пределы привычных состояний. Это тесты модели, без вывода о причинности в МД."
    )
    p.title("8. Где искать причину расхождений")
    tr = read("lineages")
    rr = []
    for k in (4, 8, 16, 30):
        z = tr[tr.bin == k].set_index("source")
        names = ["PTM", "MD", *V3]
        val = z.gone16.reindex(names)
        rr.append([str(k), *show(*val, pc=True)])
    p.table(["Вход в интервал от", "PTM по ID", "Поля МД", "v3 · 777", "v3 · 137"], rr)
    p.p(
        "Вероятность исчезновения линии за 1,6 пс при первом входе в интервал размеров 4–7, 8–15, 16–29 или 30–63. Нужен полный интервал наблюдения. Среднее по расплавам с такими линиями. Группы, присутствовавшие уже в первом кадре, исключены. На атомах используются общие ID, на полях — перекрытие занятых ячеек и 26 соседей. Смена места может завершить линию на сетке. Размеры 2–3 на сетке особенно ненадёжны."
    )
    p.p(
        "Кинетика малых групп расходится с эталоном ещё до устойчивого ядра. Следующий контроль — предсказывать судьбу конкретной группы при равном размере и температуре по истории подвижности и ориентациям её окружения. Проверить калибровку измерителя малых групп на МД следует до настройки оператора."
    )
    p.title("9. Материалы и протокол охлаждения")
    z = read("protocols")
    rows = []
    for mat in ("Ni", "Al"):
        for cool in (20, 2):
            u = z[
                (z.material == mat) & (z.cool == cool) & (z.event == "core30") & (z.steps == 960)
            ].set_index("tag")
            rows.append(
                [
                    mat + " · " + str(cool) + " пс",
                    *show(u.y.iloc[0], u.p.MD, u.p[V2].mean(), u.p[V3].mean(), pc=True),
                ]
            )
    p.table(["Вероятность ядра к 96 пс", "Атомы МД", "Поля МД", "v2", "v3"], rows)
    p.p(
        "Для быстрых охлаждений это проверка переноса. Основные веса обучались на стандартном охлаждении. Различия между протоколами также зависят от сетки температур. Строки нельзя интерпретировать как чистый эффект скорости охлаждения."
    )
    p.title("10. Спектр, флуктуации и геометрия доменов")
    metrics = [
        ("spectra", "metric=='q6' and scale==0 and k==1", "Длинные волны q₆, k≈1", "power"),
        ("spectra", "metric=='q6' and scale==0 and k==4", "Короткие волны q₆, k≈4", "power"),
        ("increments", "metric=='q6'", "Отклонение приращений q₆", "sd"),
        ("increments", "metric=='q6'", "Память приращения, 0,1 пс", "lag1"),
        ("region", "metric=='morph'", "Число доменов в кадре", "n_components"),
        ("region", "metric=='morph'", "Объём максимального домена", "volume"),
        ("region", "metric=='morph'", "Площадь / объём", "av"),
        ("region", "metric=='shell' and r==1", "Порядок в первом слое", "align"),
        ("region", "metric=='shell' and r==1", "Присоединение за 1,6 пс", "attachment"),
        ("region", "metric=='return'", "Возврат после четырёх кадров", "p"),
    ]
    rows = []
    for src, condition, title, key in metrics:
        pred = []
        for tag in TAGS:
            z = read(tag + "_" + src).query(condition)
            if key == "power":
                a, b = z.md.iloc[0], z.model.iloc[0]
            else:
                pair = z.set_index("kind")[key]
                a, b = pair["md"], pair["model"]
            pred.append(b)
        rows.append([title, *show(a, np.mean(pred[2:]), *pred[:2])])
    p.table(["Показатель", "Поля МД", "v2", "v3 · 777", "v3 · 137"], rows)
    p.p(
        "Спектр показывает мощность поля по оболочкам волновых чисел периодического бокса. Отклонение приращений — стандартное отклонение изменений за шаг. Домены выделены по занятости на решётке с шестью соседями. Объём и поверхность измеряются в ячейках и их гранях. Площадь на единицу объёма усреднена по кадрам с доменом. Сферичность вычисляется только для малых доменов с доступным радиусом инерции."
    )
    p.p(
        "Первый слой — пустые ячейки ближе двух шагов сетки к занятой. Присоединение означает занятость через 16 шагов. Возврат означает повторную занятость ячейки через 1,6 пс после четырёх пустых кадров. Приписать это тем же атомам по полю нельзя."
    )
    p.title("11. Где оператор расходует информационный бюджет")
    z = read("price").query("anchor=='model' and lag==0")
    rows = []
    for key, label in (
        ("s", "Скаляры"),
        ("low", "ℓ=1,2,3"),
        ("l4", "ℓ=4"),
        ("l6", "ℓ=6"),
        ("motion", "Смещения"),
    ):
        v = z[(z.tag.isin(V3)) & (z.block == key)].groupby("prior")[["near", "far"]].mean()
        rows.append([label, *show(*v.loc["adaptive"], *v.loc["fixed"])])
    p.table(["Бит / ячейку / шаг", "Рядом", "Вдали", "Рядом · фикс.", "Вдали · фикс."], rows)
    p.p(
        "В первой реализации v3 выбран первый момент с суммарной оценкой сохраняющейся массы от 30 атомов. Рядом означает расстояние до пика ≤1,75 шага сетки, вдали — от трёх. Это ориентир по суммарной массе, он может включать несколько областей. Сравнение проведено для "
        + " и ".join(str(int(z[z.tag == t].n.iloc[0])) for t in V3)
        + " стартов из 45 соответственно. Усреднены два сида. KL относительно адаптивного и общего фиксированного процесса измеряет цену поправок к ним. Блок ℓ=6 самый дорогой и самый широкий. По абсолютному числу бит судить о причинной важности нельзя."
    )
    p.title("12. Что именно проверено")
    p.p(
        "Два набора по 2 048 атомов объединены в один манифест из 1 134 разных стартов Ni и Al. Train 794 (423 Ni, 371 Al), test 340 (181 Ni, 159 Al). Третьей выборки нет. Все ранее использованные для обучения старты остались в train. Проверялись уже существующие веса v3_full96, этап 9, 606 обучающих стартов, и combined96 из v2, 270 стартов. Нового обучения на 794 здесь не проводилось."
    )
    p.p(
        "Шаг исходных и прогнозируемых полей 0,1 пс. 17 атомных кадров дают 16 полей истории за 1,6 пс. Предсказываются 96 пс, или 960 шагов. Все 340 тестовых расплавов проверены на пересечение с обучением оператора и измерителей. Всего 21 760 свободных продолжений четырёх моделей. Оценки по отдельным траекториям одного расплава зависимы."
    )
    big = pd.read_csv("tables/large/events8192.csv")
    p.p(
        "В блоке 8 192 атома выделены 126 train и 54 test. На 54 тестовых расплавах МД ядро ≥30 подтвердилось в "
        + str((big.core30 > 0).sum())
        + " случаях. Модель фиксирует массу 2 048 атомов, поэтому большие боксы не вошли в сравнительную оценку. Для коммиттора нужны независимые продолжения из одного состояния при согласованных начальных условиях. В текущих данных по одному продолжению МД на старт. Индивидуальный коммиттор не оценивался."
    )
    p.p(
        "В каталоге summary находятся сводные CSV. В tables — метрики для каждого сида и расплава, распределения и калибровка. В direct — корреляции C(r,τ), пространственные спектры, приращения, локальное возвращение порядка, морфология, окружение, KL по блокам. В tracks — отдельные линии кластеров. Подробные определения и ограничения приведены в протоколе."
    )
    p.save()


if __name__ == "__main__":
    calc()
    report()
