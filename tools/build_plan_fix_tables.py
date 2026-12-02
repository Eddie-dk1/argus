"""Reproduce the two publication tables from aggregate results (standard library)."""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "docs/plan-fix-13"
CERT = "CERT r4.2"
CIC = "CICIDS2017"
CSE = "CSE-CIC-IDS2018"


def read(path):
    return json.loads((ROOT / path).read_text())


def ratio(a, b):
    return round(a / b, 8) if b else "NA"


def observation(dataset, role, cohort, seed, source, model, profile, threshold, metrics):
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    positives, benign = tp + fn, tn + fp
    support = metrics.get("support")
    if support and (positives, benign) != (support["anomaly"], support["normal"]):
        raise ValueError(f"Support mismatch in {source}")
    return dict(dataset=dataset, role=role, cohort=cohort, seed=seed,
                run=Path(source).parent.name, source=source, model=model,
                profile=profile, threshold=threshold, positive=positives, benign=benign,
                TP=tp, FP=fp, FN=fn, TN=tn, precision=ratio(tp, tp + fp),
                recall=ratio(tp, positives), F1=ratio(2 * tp, 2 * tp + fp + fn),
                AP=metrics["pr_auc"], FP_per_1000=ratio(fp * 1000, benign), reason="")


def effect(a, b, paired=None):
    keys = ("dataset", "role", "cohort", "seed", "run", "source", "positive", "benign")
    if any(a[k] != b[k] for k in keys):
        raise ValueError("Incompatible paired rows")
    row = {k: a[k] for k in keys}
    for side, item in (("control", a), ("candidate", b)):
        for k in ("model", "profile", "threshold", "TP", "FP"):
            row[f"{side}_{k}"] = item[k]
    for k in ("TP", "FP", "recall", "F1", "AP", "FP_per_1000"):
        row[f"delta_{k}"] = round(b[k] - a[k], 8)
    for key in ("recovered_TP", "lost_TP", "removed_FP", "new_FP"):
        row[key] = "NA"
    if paired is not None:
        row.update(recovered_TP=paired["recovered"], lost_TP=paired.get("lost", paired.get("new_fn")),
                   removed_FP=paired["removed_fp"], new_FP=paired["new_fp"])
        if (row["recovered_TP"] - row["lost_TP"], row["new_FP"] - row["removed_FP"]) != (
            row["delta_TP"], row["delta_FP"]
        ):
            raise ValueError(f"Paired transitions disagree with confusion matrices: {row}")
    return row


def historical_cert(template):
    source = "docs/cert-r4.2-final-evaluation.md"
    report = (ROOT / source).read_text()
    table = report.split("### Test F1 всех seed", 1)[1].split("###", 1)[0]
    rows = []
    for line in table.splitlines():
        if not line.startswith(("| v1 /", "| global-only /")):
            continue
        model, *scores = [cell.strip() for cell in line.strip("|").split("|")]
        for seed, score in zip((7, 21, 42, 84, 168), scores, strict=True):
            row = dict.fromkeys(template, "NA")
            row.update(dataset=CERT, role="historical test", cohort="shared endpoint days",
                       seed=seed, run="cert_r4_2_frozen_final_v1", source=source,
                       model=model, profile="frozen validation F1", positive=160, benign=65273,
                       F1=float(score.replace(",", ".")),
                       reason="Published per-seed F1. Full counters, AP and cutoffs in SSD archive.")
            if seed == 42 and model in ("global-only / RF", "global-only / LSTM"):
                excerpt = report.split("Контрольный seed 42, global-only:", 1)[1]
                name = model.split(" / ")[1]
                match = re.search(name + r" TP=([\d ]+), FP=([\d ]+), FN=([\d ]+), TN=([\d ]+)", excerpt)
                tp, fp, fn, tn = (int(value.replace(" ", "")) for value in match.groups())
                metrics = {"confusion_matrix": [[tn, fp], [fn, tp]], "pr_auc": "NA"}
                calculated = observation(CERT, row["role"], row["cohort"], seed, source,
                                         model, row["profile"], "NA", metrics)
                if (calculated["positive"], calculated["benign"]) != (160, 65273):
                    raise ValueError("Historical test support mismatch")
                row.update(calculated, run="cert_r4_2_frozen_final_v1",
                           reason="Individual AP and cutoff in SSD archive.")
            rows.append(row)
    if len(rows) != 30:
        raise ValueError("Expected all 30 historical CERT configurations")
    return rows


def build():
    observations, effects = [], []

    def add(context, model, profile, threshold, metrics):
        row = observation(*context, model, profile, threshold, metrics)
        observations.append(row)
        return row

    def pair(context, variants, paired):
        a, b = [add(context, *variant) for variant in variants]
        effects.append(effect(a, b, paired))

    source = "results/cert_stratified_threshold_v1/summary.json"
    for seed, trial in read(source)["trials"].items():
        for fold in trial["folds"]:
            freeze = fold["freeze"]
            context = CERT, "outer development", f"fold {freeze['fold']}", seed, source
            pair(context, [("HGB S6", profile, freeze[arm], fold[arm]["metrics"])
                           for arm, profile in (("A", "FP1"), ("B", "FP1 two strata"))], fold["paired"])

    source = "results/cicids2017_threshold_trial_v1/summary.json"
    data = read(source)
    context = CIC, "next-day development", "2017-07-06", 42, source
    rf = data["rf42"]
    add(context, "RF", "FP1 Wednesday", rf["threshold"], rf["metrics"])
    for seed, trial in data["trials"].items():
        context = CIC, "next-day development", "2017-07-06", seed, source
        pair(context, [("HGB", profile, trial[arm]["threshold"], trial[arm]["metrics"])
                       for arm, profile in (("A", "FP1 Wednesday"), ("B", "FP1 Wednesday benign"))], trial["paired"])

    source = "results/ids2018_deviation_v1/summary.json"
    for seed, trial in read(source)["results"].items():
        for day, scores in trial["days"].items():
            context = CSE, "held-out development", day, seed, source
            pair(context, [(model, "FP1 Feb 22", trial["arms"][arm]["threshold"], scores[arm])
                           for arm, model in (("A", "RF 76"), ("B", "RF 76 + deviation"))], scores["paired"])

    # Exact copies of aggregate-only historical files bundled for offline reproduction.
    sources = "docs/plan-fix-13/sources"
    source = f"{sources}/folds.csv"
    cert_rows = {}
    with (ROOT / source).open() as stream:
        for record in csv.DictReader(stream):
            tn, fp, fn, tp = (int(record[k]) for k in ("tn", "fp", "fn", "tp"))
            context = CERT, "outer development", "fold " + record["fold"], 42, source
            row = add(context, record["model"], "FP1", record["threshold"],
                      {"confusion_matrix": [[tn, fp], [fn, tp]], "pr_auc": float(record["ap"])})
            row["run"] = "s7_paired_groups_v1"
            cert_rows[record["fold"], record["model"]] = row
    for fold in ("1", "2", "3"):
        for control, candidate in (("HGB H0", "HGB S6"), ("RF A", "RF B")):
            effects.append(effect(cert_rows[fold, control], cert_rows[fold, candidate]))

    source = f"{sources}/verified_rows.json"
    rotations = {}
    for record in read(source):
        cohort = f"fold {record['f']} rotation {record['j']}"
        fp, tp, fn = (record[k] for k in ("fp", "tp", "fn"))
        context = CERT, "inner selection", cohort, 42, source
        model = {"A": "IF rolling75", "B": "IF rolling75 + personal27"}[record["v"]]
        row = add(context, model, "FP1", record["freeze"], {
            "confusion_matrix": [[record["bg"] - fp, fp], [fn, tp]], "pr_auc": record["ap"]})
        row["run"] = "s6_if_experiment_v1"
        rotations.setdefault(cohort, {})[record["v"]] = row
    for arms in rotations.values():
        effects.append(effect(arms["A"], arms["B"]))

    for fold in range(1, 4):
        source = f"{sources}/fold{fold}_metrics.json"
        data = read(source)
        context = CERT, "reused calibration", f"fold {fold}", 42, source
        arms = []
        for arm, channels in (("A", 75), ("B", 70)):
            row = add(context, f"LSTM-AE {channels} score channels", "FP1", data[arm]["threshold"],
                      data[arm]["metrics"])
            row["run"] = "s6_lstm_score_run_v2"
            arms.append(row)
        effects.append(effect(*arms))

    source = "results/cicids2017_s8_comparison_v1/results.json"
    data = read(source)
    for name, result in data["validation"].items():
        model = name.rstrip("0123456789").upper()
        context = CIC, "threshold/model selection", "2017-07-06", result["seed"], source
        add(context, model, "max F1 Thursday", result["threshold"], result["metrics"])
    for result in data["final"]["seeds"]:
        context = CIC, "historical test", "2017-07-07", result["seed"], source
        add(context, "HGB", "max F1 Thursday", result["threshold"], result["metrics"])

    source = "results/cse_cic_ids2018_development_v1/results.json"
    for model, result in read(source)["results"].items():
        for day, metrics in result["by_day"].items():
            context = CSE, "threshold/model selection", day, 42, source
            add(context, model, "max F1 February", result["threshold"], metrics)

    native = read("results/cse_cic_ids2018_development_v1/freeze.json")["threshold"]
    transfer = data["validation"]["hgb42"]["threshold"]
    source = "results/cse_cic_ids2018_final_v1/results.json"
    final = read(source)
    for cohort, model, threshold, profile in (
        ("native_full", "RF 2018", native, "max F1 February"),
        ("native_paired", "RF 2018", native, "max F1 February"),
        ("transfer_paired", "HGB 2017", transfer, "max F1 Thursday"),
    ):
        for day, metrics in final[cohort]["by_day"].items():
            population = "full" if cohort == "native_full" else "shared"
            context = CSE, "historical test", f"{day} {population}", 42, source
            add(context, model, profile, threshold, metrics)

    observations.extend(historical_cert(observations[0]))

    # Unmeasured cells remain explicit and cannot enter numerical comparisons.
    for dataset, model, role, reason, source in (
        (CIC, "LSTM-AE", "network windows", "Unknown entity membership and order", "docs/s8-cicids2017-protocol.md"),
        (CSE, "LSTM-AE", "network windows", "No verified entity/window contract", "docs/plan-fix-05-input-leakage.md"),
        (CSE, "IF", "network development", "Only RF and HGB registered", "docs/s8-cse-cic-ids2018-development.md"),
        (CERT, "IF personal27", "outer development", "Stopped at inner selection", "docs/s6-if-experiment.md"),
        (CERT, "LSTM-AE 70 score channels", "outer development", "Stopped at calibration", "docs/s6-lstm-score-comparison.md"),
        (CIC, "RF and IF", "S8 historical test", "Only winner HGB opened", "docs/s8-cicids2017-comparison.md"),
        (CSE, "RF 76 + deviation", "reserve seeds 7 and 21", "Stopped after primary seed", "docs/plan-fix-09-ids2018-deviation.md"),
    ):
        row = dict.fromkeys(observations[0], "NA")
        row.update(dataset=dataset, model=model, role=role, reason=reason, source=source,
                   run=Path(source).stem)
        observations.append(row)
    return observations, effects


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=TABLES)
    out = parser.parse_args().out
    tables = build()
    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in zip(("model-quality.csv", "paired-changes.csv"), tables):
        with (out / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
