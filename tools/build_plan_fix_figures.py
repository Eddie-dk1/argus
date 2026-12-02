"""Build article figures using saved aggregate scores and confusion matrices."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/plan-fix-14"
BLUE, RUST, INK, GREY = "#146481", "#a34526", "#172d38", "#d9e3e7"


def read(path):
    return json.loads((ROOT / path).read_text())


def number(n):
    return f"{int(n):,}".replace(",", " ")


def groups_from_archive(path):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream)
                if (r["left"], r["right"]) == ("HGB H0", "HGB S6")]
    if len({(r["fold"], r["group"]) for r in rows}) != 592 or len(rows) != 592:
        raise ValueError("Incomplete S7 group comparison")
    return sorted(tuple(int(r[key]) for key in ("fold", "positive", "background", "tp_right", "fp_right"))
                  for r in rows)


def finish(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=200, facecolor="white")
    plt.close(fig)


def ties(out):
    with (ROOT / "results/ids2018_score_diagnosis_v1/exact-ties.csv").open() as stream:
        pairs = list(csv.DictReader(stream))
    fig, ax = plt.subplots(figsize=(10.7, 4.8))
    fig.subplots_adjust(left=.20, right=.67, top=.79, bottom=.16)
    fig.suptitle("Одинаковые оценки атак и фона", x=.055, y=.96, ha="left", weight="bold")
    ax.set_title("Доля потоков своего класса на общих значениях оценки", loc="left", fontsize=11, pad=12)
    order = sorted(pairs, key=lambda r: (r["day"], r["model"] != "random_forest"))
    for i, row in enumerate(order):
        for offset, label, total, color in [(-.16, "attacks_at_mixed_scores", "attacks", RUST),
                                            (.16, "benign_at_mixed_scores", "benign", BLUE)]:
            n, d = int(row[label]), int(row[total])
            ax.barh(i + offset, 100*n/d, height=.24, color=color)
            ax.text(103, i + offset, f"{100*n/d:.1f}%   ·   {number(n)} / {number(d)}",
                    va="center", color=color, clip_on=False, fontsize=9)
    ax.set(yticks=range(4), yticklabels=[r["day"][-2:] + " фев  ·  " +
           ("RF" if r["model"] == "random_forest" else "HGB") for r in order],
           xlim=(0, 100), ylim=(3.55, -.55), xlabel="Доля потоков, %")
    ax.legend(["Атаки", "Фон"], loc="lower right", bbox_to_anchor=(1, 1.10), ncol=2)
    finish(fig, out, "2018-exact-ties")


def shift(out):
    models = read("results/cicids2017_day_transition_v1/summary.json")["models"]
    quantiles = read("configs/cicids2017_day_transition_v1.json")["quantiles"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), sharey=True)
    fig.subplots_adjust(left=.12, right=.97, top=.72, bottom=.23, wspace=.16)
    fig.suptitle("Оценки потоков при переходе со среды на четверг", x=.04, ha="left", weight="bold")
    for ax, model in zip(axes, ("hgb", "rf")):
        data = models[model]
        if data["operator"] != ">=":
            raise ValueError("Unexpected decision rule")
        for y, (role, label) in enumerate((("calibration", "attack"), ("assessment", "attack"),
                                            ("calibration", "benign"), ("assessment", "benign"))):
            values = data[role]["quantiles"][label]
            median, q99 = [values[quantiles.index(q)] for q in (.5, .99)]
            color = RUST if label == "attack" else BLUE
            ax.plot([median, q99], [y, y], color=color, linewidth=2)
            ax.scatter(median, y, color=color, s=48, zorder=3)
            ax.scatter(q99, y, marker="D", color="white", edgecolor=color, s=42, zorder=3)
        threshold = data["threshold"]
        ax.axvline(threshold, ls="--", color=INK)
        ax.set_title(f"{model.upper()}   ·   порог {threshold:.6g}".replace(".", ","), loc="left")
        ax.set_xscale("symlog", linthresh=1e-6)
        ax.set(xlim=(-2e-7, 1.15), ylim=(3.55, -.55), xticks=[0, 1e-6, 1e-4, .01, 1],
               xticklabels=["0", "10⁻⁶", "10⁻⁴", "10⁻²", "1"], yticks=range(4),
               yticklabels=["Атаки  ·  ср", "Атаки  ·  чт", "Фон  ·  ср", "Фон  ·  чт"])
    fig.legend(handles=[Line2D([], [], marker="o", color=INK, ls="", label="Медиана"),
                        Line2D([], [], marker="D", mfc="white", color=INK, ls="", label="99-й процентиль"),
                        Line2D([], [], color=INK, ls="--", label="Порог среды")],
               loc="upper left", bbox_to_anchor=(.035, .91), ncol=3)
    support = models["hgb"]
    for i, (role, day) in enumerate((("calibration", "Среда, калибровка"), ("assessment", "Четверг, оценка"))):
        counts = support[role]["metrics"]["support"]
        assert counts == models["rf"][role]["metrics"]["support"]
        fig.text(.05 + i*.49, .08, f"{day}   ·   атаки {number(counts['anomaly'])}   /   фон {number(counts['normal'])}", fontsize=10)
    finish(fig, out, "2017-score-shift")


def historical_shift(out):
    data = read("results/cicids2017_s8_comparison_v1/results.json")
    thursday = data["validation"]["hgb42"]
    friday = next(row for row in data["final"]["seeds"] if row["seed"] == 42)
    if thursday["threshold"] != friday["threshold"]:
        raise ValueError("Historical threshold changed")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    fig.subplots_adjust(left=.095, right=.95, top=.7, bottom=.18, wspace=.28)
    fig.suptitle("Исторический HGB   ·   переход с четверга на пятницу", x=.04, ha="left", weight="bold")
    fig.text(.04,.81, f"Seed 42. Тревога при оценке ≥ {thursday['threshold']:.8f}")
    for ax, label, color in zip(axes, ("Атаки", "Фон"), (RUST, BLUE)):
        for y, row in enumerate((thursday, friday)):
            (tn, fp), (fn, tp) = row["metrics"]["confusion_matrix"]
            n, d = (tp, fn+tp) if label == "Атаки" else (fp, fp+tn)
            rate = 100*n/d
            ax.barh(y, rate, height=.42, color=color)
            ax.text(rate, y, f"  {rate:.3f}%  ·  {number(n)} / {number(d)}", va="center", fontsize=9)
        ax.set_title(label + " с оценкой ≥ порога", loc="left")
        ax.set(yticks=[0,1], yticklabels=["Чт","Пт"], ylim=(1.5,-.5),
               xlim=(0, 130 if label == "Атаки" else .13), xlabel="Доля своего класса, %")
        ax.set_xticks([0,25,50,75,100] if label == "Атаки" else [0,.025,.05,.075,.1])
    finish(fig, out, "2017-historical-threshold")


def cert(out, groups):
    folds = read("results/cert_stratified_threshold_v1/summary.json")["trials"]["42"]["folds"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    fig.subplots_adjust(left=.11, right=.95, top=.84, bottom=.09, wspace=.32, hspace=.65)
    fig.suptitle("CERT r4.2   ·   обнаружения и ложные тревоги HGB S6", x=.035, ha="left", weight="bold")
    fig.text(.035, .90, "Внешние development-фолды, seed 42. Единица решения — день аккаунта.", fontsize=11)
    tp_ax, fp_ax, group_ax, concentration_ax = axes.flat
    for i, fold in enumerate(folds):
        idx = fold["freeze"]["fold"]
        subset = [r for r in groups if r[0] == idx]
        (tn, fp), (fn, tp) = fold["A"]["metrics"]["confusion_matrix"]
        if tuple(sum(r[c] for r in subset) for c in range(1,5)) != (tp+fn, tn+fp, tp, fp):
            raise ValueError("Group counts do not reproduce the control fold")
        for shift_y, arm, color in [(-.17, "A", BLUE), (.17, "B", RUST)]:
            metrics = fold[arm]["metrics"]
            (tn, fp), (fn, tp) = metrics["confusion_matrix"]
            for ax, value, text in [(tp_ax, tp, f"{tp} / {tp+fn}"), (fp_ax, fp, f"{fp} / {number(fp+tn)}")]:
                ax.barh(i+shift_y, value, height=.25, color=color)
                ax.text(value+2, i+shift_y, text, va="center", fontsize=9, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none", pad=.5))
        limit = fold["A"]["budget"]
        fp_ax.plot([limit,limit], [i-.34,i+.34], color=INK, ls="--")
        leaders = sorted(subset, key=lambda r:r[4], reverse=True)[:3]
        top_fp = sum(r[4] for r in leaders)
        total = sum(r[4] for r in subset)
        concentration_ax.barh(i, total, color=GREY, height=.5)
        concentration_ax.barh(i, top_fp, color=BLUE, height=.5)
        concentration_ax.text(total+1, i, f"{top_fp} / {total}", va="center", fontsize=9)
    # Highest absolute number of missed positive days; preserve all groups as denominator.
    worst = sorted((r for r in groups if r[1]), key=lambda r:r[1]-r[3], reverse=True)[:3]
    for i, (_, pos, _, tp, _) in enumerate(worst):
        group_ax.barh(i, pos, color=GREY, height=.5)
        group_ax.barh(i, tp, color=BLUE, height=.5)
        group_ax.text(pos+.6, i, f"{tp} / {pos}", va="center", fontsize=9)
    titles = ["Обнаружено / положительных дней", "Ложные тревоги / фоновые дни",
              "Три группы с наибольшим числом пропусков", "Три группы с наибольшим числом FP в фолде"]
    for ax, title, xmax in zip(axes.flat, titles, (257, 99, 45, 93)):
        ax.set_title(title, fontsize=12, loc="left", weight="bold")
        ax.set(xlim=(0, xmax), ylim=(2.55,-.55), yticks=range(3), yticklabels=["Фолд 1","Фолд 2","Фолд 3"])
    group_ax.set_yticklabels([f"Гр. {i+1} · фолд {r[0]}" for i,r in enumerate(worst)])
    group_ax.set_xlabel("Контроль: обнаружено / все положительные дни группы", fontsize=9)
    concentration_ax.set_xlabel("Контроль: FP трёх групп / все FP фолда", fontsize=9)
    tp_ax.legend(["Контроль", "Новый порог"], loc="upper left", bbox_to_anchor=(0,-.15), ncol=2, fontsize=9)
    fp_ax.set_xlabel("Пунктир — лимит ложных тревог", fontsize=9)
    finish(fig, out, "cert-folds-groups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--s7-groups", type=Path, help="Verify anonymous aggregate against archived S7 groups.csv")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (OUT / "group-counts.csv").open() as stream:
        groups = [tuple(map(int, row)) for row in list(csv.reader(stream))[1:]]
    if args.s7_groups and groups != groups_from_archive(args.s7_groups):
        raise ValueError("Anonymous group counts differ from archive")
    plt.rcParams.update({"font.family":"DejaVu Sans", "axes.spines.top":False, "axes.spines.right":False,
                         "legend.frameon":False, "axes.labelcolor":INK, "text.color":INK})
    ties(args.out)
    shift(args.out)
    historical_shift(args.out)
    cert(args.out, groups)
