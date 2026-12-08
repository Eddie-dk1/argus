"""Build the thesis development TSV from pinned, repository-relative summaries."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from tools.build_plan_fix_tables import CERT, CIC, CSE, observation

ROOT = Path(__file__).resolve().parents[1]
CERT11 = "results/cert_stratified_threshold_v1/summary.json"
CIC16 = "docs/plan-fix-16/results.json"
CIC10 = "results/cicids2017_threshold_trial_v1/summary.json"
IDS9 = "results/ids2018_deviation_v1/summary.json"
Q4 = "results/quality_q4_v1/summary.json"
COHORT = "results/ids2018_deviation_v1/cohorts.json"
PINS = {
    CERT11: "3e0f03aa504336c08bb1dcad70deff507bf8c4b49e7d7ddc7a335eedab245ad8",
    CIC16: "4cddf804f793a525a37ce911ec07b7057a144c8bb83347e475299f177d66c213",
    CIC10: "afe15464bd4570fb00b3976976672e461857bbd37f739ff8ff7240da2a2c650d",
    IDS9: "11221c4686a43e1d2f75fff98395d54f2c35f6fe3ebbe128a00013b84ac52e94",
    Q4: "c1f523efbf6ed23e9339c11d57e6892f56856be8b5b2cb417c8b4ca3b66219e8",
    COHORT: "72ede47be9b2796666d1bcb98a61cd7f76d3aa1f44095dd141c4a1bf36b0a64c",
}
DAYS = ("2018-02-23", "2018-02-28")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(root):
    data = {}
    for path, digest in PINS.items():
        raw = (root / path).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch: {path}")
        data[path] = json.loads(raw)
    return data


def point(dataset, unit, role, cohort, model, profile, threshold, metrics, budget, comparison, source):
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    require(all(type(x) is int and x >= 0 for x in (tn, fp, fn, tp)), "Invalid confusion matrix")
    pos, bg = tp + fn, tn + fp
    require(bg > 0 and pos > 0 and metrics["support"] == dict(normal=bg, anomaly=pos, total=bg + pos),
            "Inconsistent denominators")
    require(budget == bg // 1000, "Inconsistent FP budget")
    ap = metrics.get("pr_auc")
    require(ap is None or 0 <= ap <= 1, "Invalid AP")
    row = observation(dataset, role, cohort, 42, source, model, profile, threshold,
                      dict(metrics, pr_auc="NA" if ap is None else ap))
    return dict(dataset=dataset, unit=unit, role=role, cohort=cohort, seed=42, model=model,
                profile=profile, threshold_ge=threshold, n_pos=pos, n_bg=bg, TP=tp, FP=fp, FN=fn, TN=tn,
                fp_budget=budget, budget_met=fp <= budget, precision=row["precision"], recall=row["recall"],
                F1=row["F1"], FP1000=row["FP_per_1000"], AP=row["AP"], comparison=comparison, source=source)


def check_pair(a, b, changes):
    gained, lost, added, removed = changes
    require((a["n_pos"], a["n_bg"]) == (b["n_pos"], b["n_bg"])
            and all(0 <= count <= a[key] for count, key in zip(changes, ("FN", "TP", "TN", "FP")))
            and b["TP"] - a["TP"] == gained - lost and b["FP"] - a["FP"] == added - removed,
            "Inconsistent paired counts")


def cert_rows(trials):
    folds = trials["42"]["folds"]
    require(len(folds) == 3, "Expected three CERT folds")
    for number, fold in enumerate(folds, 1):
        frozen = fold["freeze"]
        require((frozen["seed"], frozen["fold"], frozen["operator"]) == (42, number, ">="),
                "Wrong CERT control")
        pair = []
        for arm in ("A", "B"):
            metrics = fold[arm]["metrics"]
            require(metrics["support"]["total"] == frozen["input_seals"]["assessment"]["matrix_rows"],
                    "Wrong CERT assessment size")
            for seed in ("7", "21"):
                other = trials[seed]["folds"][number - 1]
                require(other["ordered_ids"] == fold["ordered_ids"] and other[arm]["metrics"] == metrics,
                        "CERT replay disagreement")
            pair.append(point(CERT, "account-day", "development/outer_assessment", f"fold-{number}",
                              "S6 HGB " + frozen["variant"], arm, frozen[arm], metrics, fold[arm]["budget"],
                              "paired calibration rules", CERT11 + f"#/trials/42/folds/{number-1}/{arm}"))
        changes = fold["paired"]
        check_pair(*pair, [changes[k] for k in ("recovered", "new_fn", "new_fp", "removed_fp")])
        yield from pair


def cic_rows(study, historical):
    control = historical["trials"]["7"]["B"]
    pair = []
    for arm in ("HGB20", "HGB100"):
        record = study["arms"][arm]
        counts = record["curve"]["Thursday"]
        p, n, tp, fp = (counts[k] for k in ("p", "n", "tp", "fp"))
        metrics = dict(confusion_matrix=[[n - fp, fp], [p - tp, tp]], pr_auc=counts["ap"],
                       support=control["metrics"]["support"])
        pair.append(point(CIC, "bidirectional flow", "development/validation", "2017-07-06",
                          arm, "NA", record["threshold"], metrics, control["fp_limit"],
                          "paired leaf size", CIC16 + f"#/CICIDS2017/arms/{arm}/curve/Thursday"))
    check_pair(*pair, study["pairs"]["HGB20-HGB100"]["Thursday"])
    yield from pair


def ids_rows(step9, q4, cohort):
    trial = q4["trials"]["42"]
    role = cohort["counts"]["assessment"]
    require(role["source"] == "validation" and set(step9["days"]) == set(trial["days"]) == set(DAYS)
            and q4["inputs"]["roles"]["assessment"]["indices_sha256"] == cohort["files"]["assessment-indices.npy"],
            "Unexpected IDS2018 assessment role or membership")
    a, b = step9["arms"]["A"], trial["arms"]["A"]
    require((a["model_sha256"], a["threshold"], a["operator"], a["calibration_scores_sha256"])
            == (b["model"], b["threshold"], ">=", b["cal_scores"]) and b["operator"] == ">=",
            "Different RF A controls")
    for day in DAYS:
        row, other = step9["days"][day], trial["days"][day]
        require(row["A"] == other["A"] and row["fp_limit"] == other["fp_limit"], "RF A disagreement")
        total = sum(v for k, v in role["used"].items() if k.startswith(day + "/"))
        support = row["A"]["support"]
        require(total == support["total"] and role["used"][day + "/Benign"] == support["normal"],
                "Unexpected daily denominators")
        yield point(CSE, "flow", "development/validation/assessment", day, "RF", "A", a["threshold"],
                    row["A"], row["fp_limit"], "different days, no causal estimate; OR=NA (untracked summary)",
                    IDS9 + f"#/results/42/days/{day}/A")


def build(root, output):
    data = load(root)
    rows = [*cert_rows(data[CERT11]["trials"]), *cic_rows(data[CIC16]["CICIDS2017"], data[CIC10]),
            *ids_rows(data[IDS9]["results"]["42"], data[Q4], data[COHORT])]
    require(not any(output.iterdir()), "Choose an empty output directory")
    path = output / "development-points.tsv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Existing empty directory")
    try:
        print(build(ROOT, parser.parse_args().output))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
