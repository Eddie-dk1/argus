# №20. Устойчивость сохранённых результатов development

8 декабря 2026 года. По компактным сводкам подтверждены три результата. Экономия ложных тревог у CERT сосредоточена в одном фолде. Для HGB100 CICIDS2017 доступен один день оценки после калибровки. Замороженный RF A IDS2018 выдержал оба дневных лимита, а полнота на 28 февраля упала до 0,115%.

## CERT r4.2 · профили A и B №11

Единица — день аккаунта, которым заканчивается окно. Каждая строка таблицы одинакова для seeds **7, 21 и 42**. Внутри пары используется одна оценка HGB и один лимит на соответствующем внешнем development-фолде.

| Фолд, вариант | Положительных / фоновых дней | TP A → B | FN A → B | FP A → B | Лимит FP |
|---|---:|---:|---:|---:|---:|
| 1, Q1 | 222 / 65 357 | 180 → 180 | 42 → 42 | 32 → 32 | 65 |
| 2, Q3 | 221 / 65 378 | 198 → 198 | 23 → 23 | 14 → 14 | 65 |
| 3, Q1 | 203 / 65 384 | 177 → 176 | 26 → 27 | 72 → 59 | 65 |

При цели полноты ≥50% и соблюдении лимита A проходит **2/3**, B — **3/3** у каждого seed. Все **13 сэкономленных FP** и **один потерянный TP** приходятся на фолд 3. В единственной группе сценария 3 из фолда 1 оба профиля сохранили **8/32**, до половины недостаёт 8 TP. [Сводка №11](../results/cert_stratified_threshold_v1/summary.json)

Девять записей содержат **9 уникальных хешей моделей**, **3 хеша упорядоченных ID** и **3 хеша архивов с оценками и решениями A/B**. В каждом фолде хеш архива одинаков у трёх seeds. Хеш относится к файлу, включающему также ID и метки. Отдельных хешей массивов оценок и решений по фолдам сводка не даёт. Три seeds повторяют те же три популяции, поэтому девять записей нельзя считать девятью независимыми проверками. AP между фолдами не объединялась. [Состав архива в исполнителе №11](../tools/cert_stratified_threshold.py)

## CICIDS2017 · сравнение внутри четверга

На **2 215** атакующих и **391 902** фоновых потоках 6 июля 2017 года лимит составляет **391 FP**. Контролируемое изменение минимального размера листа **HGB20 → HGB100** при seed 42 дало **60 → 1 798 TP**, **2 155 → 417 FN** и **85 → 125 FP**. Для каждого варианта порог выбран на среде одним и тем же правилом. Исторический **HGB7/B** на том же четверге дал **1 800 TP**, **415 FN** и **225 FP**. Это описательное сравнение, поскольку различаются также seed, число итераций и L2. У всех трёх Infiltration остаётся **0/35**. [Счётчики №16](plan-fix-16/results.json) · [Исторический №10](../results/cicids2017_threshold_trial_v1/summary.json) · [Сопоставимость](plan-fix-cicids2017-hgb-comparability.md)

В №16 сводка HGB100 содержит train, калибровку среды и один день оценки — четверг. В отдельной сводке перехода по дням HGB имеет другой хеш модели и другой порог. Второй development-день оценки с идентичной моделью, порогом и путём входов не подтверждён. Историческая пятница исключена из сверки. [Сводка перехода](../results/cicids2017_day_transition_v1/summary.json)

## CSE-CIC-IDS2018 · один RF A на двух изученных днях

У RF A seed 42 в №9 и Q4 совпадают SHA-256 модели `8c8759e1df8c…`, порог `score >= 0.6125539750275961` и хеш оценок калибровки. Матрицы RF A по дням совпадают в обеих сводках. Единица — завершённый поток. Порог закреплён на 22 февраля. [Сводка №9](../results/ids2018_deviation_v1/summary.json) · [Сводка Q4](../results/quality_q4_v1/summary.json)

| День development | TP / положительных | FN | Полнота | FP / фон | FP на 1 000 фоновых | Лимит FP |
|---|---:|---:|---:|---:|---:|---:|
| 23 февраля | 2 / 521 | 519 | 0,384% | 269 / 696 624 | 0,386 | 696 |
| 28 февраля | 50 / 43 515 | 43 465 | 0,115% | 312 / 343 415 | 0,909 | 343 |

Разница в полноте описывает две разные популяции при одной рабочей точке. Эффект изменения правила измерен отдельно на тех же потоках 28 февраля. **RF A OR LR** дал **305/43 515**, **43 210 FN** и **1 259 FP**, превысив лимит на **916 FP**. Кандидат отклонён. **25,20%** — достижимый потолок **10 964/43 515 при 343 FP** при известных прежних метках и решении, одинаковом для совпадающих 76-мерных входов внутри 28 февраля. Это характеристика указанного набора входов и меток. [Отклонённая попытка](plan-fix-ids2018-rf-a-lr-gate.md) · [Гистограмма](plan-fix-16/input-bound.json) · [Область потолка](plan-fix-ids2018-bounds.md)

Связи сетевых потоков с независимыми эпизодами здесь не установлены. Калибровка и train служили выбору порога и обучению соответственно. Сопоставимых по ролям сводок train для единого сравнения устойчивости всех трёх направлений нет. Расчёт ниже использует только JSON. Ни исходные данные, ни массивы прогнозов, ни финальные результаты для этой проверки не открывались.

## Повторение из корня Argus

~~~sh
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

def load(name, sha=None):
    data = Path(name).read_bytes()
    if sha is not None:
        assert hashlib.sha256(data).hexdigest() == sha, name
    return json.loads(data)

def cm(metrics):
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    return tp, fn, fp, tn + fp

cert = load("results/cert_stratified_threshold_v1/summary.json")["trials"]
assert set(cert) == {"7", "21", "42"}
baseline = None
for seed, trial in cert.items():
    rows = []
    for f in trial["folds"]:
        a, b = [cm(f[k]["metrics"]) for k in ("A", "B")]
        cap = b[3] // 1000
        assert a[3] == b[3] and sum(a[:2]) == sum(b[:2])
        assert f["A"]["budget"] == f["B"]["budget"] == cap
        pair = f["paired"]
        assert b[0] - a[0] == pair["recovered"] - pair["new_fn"]
        assert a[2] - b[2] == pair["removed_fp"] - pair["new_fp"]
        rows.append((a, b, cap, f["ordered_ids"], f["decisions_sha256"]))
    print("CERT", seed, [(a[:3], b[:3], cap) for a, b, cap, *_ in rows])
    assert tuple(sum(r[i][0] >= r[i][1] and r[i][2] <= r[2] for r in rows) for i in (0, 1)) == (2, 3)
    assert baseline is None or rows == baseline
    baseline = rows
    for profile in ("A", "B"):
        assert trial["folds"][0][profile]["scenarios"]["3"] == {"tp": 8, "support": 32}
print("CERT unique IDs / paired archives / models",
      len({r[3] for r in baseline}), len({r[4] for r in baseline}),
      len({f["freeze"]["model_sha256"] for t in cert.values() for f in t["folds"]}))

registration = load("configs/ids2018_rf_a_lr_gate_v1.json")["bindings"]
cic = load("docs/plan-fix-16/results.json", registration["step16_results"])["CICIDS2017"]
arms = cic["arms"]
for name in ("HGB20", "HGB100"):
    row = arms[name]["curve"]["Thursday"]
    print(name, row["tp"], row["p"] - row["tp"], row["fp"], row["n"] // 1000)
    weak = arms[name]["curve"]["Thursday/Infiltration"]
    assert (weak["tp"], weak["p"]) == (0, 35)
assert cic["pairs"]["HGB20-HGB100"]["Thursday"] == [1738, 0, 85, 45]
old = load("results/cicids2017_threshold_trial_v1/summary.json")["trials"]["7"]["B"]
assert old["families"]["Infiltration"] == {"tp": 0, "support": 35}
print("HGB7/B", cm(old["metrics"]), old["fp_limit"])
transition = load("results/cicids2017_day_transition_v1/summary.json")["models"]["hgb"]
assert transition["model_sha256"] != arms["HGB100"]["model"]
assert transition["threshold"] != arms["HGB100"]["threshold"]
assert {k.split("/")[0] for k in arms["HGB100"]["curve"]} - {"cal", "train"} == {"Thursday"}

step9 = load("results/ids2018_deviation_v1/summary.json", registration["step9_summary"])["results"]["42"]
q4_summary = load("results/quality_q4_v1/summary.json", registration["q4_summary"])
q4 = q4_summary["trials"]["42"]
cohort = load("results/ids2018_deviation_v1/cohorts.json", registration["step9_cohort"])
assert q4_summary["inputs"]["roles"]["assessment"]["indices_sha256"] == cohort["files"]["assessment-indices.npy"]
a, b = step9["arms"]["A"], q4["arms"]["A"]
assert (a["model_sha256"], a["threshold"], a["operator"], a["calibration_scores_sha256"]) == (
    b["model"], b["threshold"], b["operator"], b["cal_scores"])
for day, row in q4["days"].items():
    tp, fn, fp, n = cm(row["A"])
    assert cm(step9["days"][day]["A"]) == (tp, fn, fp, n)
    assert row["fp_limit"] == n // 1000
    print(day, tp, tp + fn, fn, f"{100 * tp / (tp + fn):.3f}%", fp, n, round(1000 * fp / n, 3), n // 1000)
bound = load("docs/plan-fix-16/input-bound.json",
             "f77c8348d9efa5f0d7be7a8c34a30ed3ae70c89230c401b837b338f02216c251")["2018-02-28"]
bins, cap = bound["histogram"], bound["budget"]
assert [(p, n, m) for p, n, m in bins if 0 < n < p] == [(4, 1, 1)]
assert next(m for p, n, m in bins if (p, n) == (1, 1)) >= cap - 1
ceiling = sum(p * m for p, n, m in bins if n == 0) + 4 + cap - 1
assert (ceiling, cap) == (bound["tp"], bound["fp"])
print("IDS2018 bound", ceiling, bound["positives"], cap, f'{100 * ceiling / bound["positives"]:.2f}%')
path = Path("output/ids2018-rf-a-lr-gate-v1/assessment.json")
if path.is_file():
    row = load(path, "36eaefb7d5b71436671fb6beb1dac918c2d5ec882e67e19887d68d778f809034")["days"]["2018-02-28"]
    tp, fn, fp, n = cm(q4["days"]["2018-02-28"]["A"])
    assert row["before"] == {"tp": tp, "fn": fn, "fp": fp} and row["budget"] == n // 1000 == cap
    print("IDS2018 OR", row["after"], "excess FP", row["after"]["fp"] - row["budget"])
else:
    print("IDS2018 OR: локальная сводка попытки отсутствует, см. связанный отчёт")
PY
~~~
