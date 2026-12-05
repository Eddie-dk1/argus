"""One registered saved-score gate for fixed RF A OR step 16 LR."""

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from tools.check_ids2018_or_bounds import control_truth, scores_at
from tools.check_ids2018_step16_bounds import ARCHIVE, DOC, ROOT, assessment, checked, read


REGISTRATION = ROOT / "configs/ids2018_rf_a_lr_gate_v1.json"
PIN = "551db9978ec6f08787481d3d75ec0d1d747fd30e0228a9bc42071ca51fbf8257"
LEDGER = ROOT / "output/ids2018-rf-a-lr-gate-v1"


def counts(y, alarm):
    return dict(tp=int((y & alarm).sum()), fp=int((~y & alarm).sum()), fn=int((y & ~alarm).sum()))


def choose(y, rf, lr, budget):
    baseline = counts(y, rf)
    if baseline["fp"] > budget:
        return None, "control_over_budget"
    use = ~rf
    thresholds, level = np.unique(lr[use], return_inverse=True)
    tp = np.bincount(level[y[use]], minlength=len(thresholds))[::-1].cumsum()
    fp = np.bincount(level[~y[use]], minlength=len(thresholds))[::-1].cumsum()
    allowed = np.flatnonzero(fp <= budget - baseline["fp"])
    if not len(allowed) or tp[allowed[-1]] == 0:
        return None, "no_additional_tp"
    # Prefix cost is nondecreasing. The first occurrence of maximal TP
    # minimizes joint FP and gives the highest inclusive threshold.
    best = allowed[tp[allowed].argmax()]
    return float(thresholds[::-1][best]), "passed"


def verify_choice(y, rf, lr, budget, choice):
    spare = budget - int((rf & ~y).sum())
    if spare < 0:
        expected = (None, "control_over_budget")
    else:
        background = np.sort(lr[~rf & ~y])
        missed = lr[~rf & y]
        cost = len(background) - background.searchsorted(missed, side="left")
        affordable = missed[cost <= spare]
        expected = ((float(affordable.min()), "passed") if len(affordable)
                    else (None, "no_additional_tp"))
    if choice != expected:
        raise ValueError("Independent calibration check differs")


def calibration(data, run, registration, prior, step16, step9, q4):
    pins = registration["bindings"]
    prep = data / "cse-cic-ids2018/s8-6-v1-prepared"
    cohort = read(run / "cohort.json")
    lr_arm, rf_arm = step16["arms"]["LR"], step9["results"]["42"]["arms"]["A"]
    rf_q4 = q4["trials"]["42"]["arms"]["A"]
    if (cohort != step16["cohort"] or pins["calibration_inputs"] != cohort["x"][1] or
            pins["calibration_labels"] != cohort["y"][1] or pins["lr_model"] != lr_arm["model"] or
            pins["lr_calibration_scores"] != lr_arm["scores"][1] or
            pins["calibration_indices"] != prior["files"]["calibration-indices.npy"]):
        raise ValueError("Registration, model or role bindings differ")
    member = "train/membership.csv"
    rows = pd.read_csv(checked(prep / member, prior["sources"][member]), usecols=["day", "family"])
    index = np.load(checked(ARCHIVE / "calibration-indices.npy", pins["calibration_indices"]), allow_pickle=False)
    if (index.ndim != 1 or index.dtype.kind not in "iu" or not len(index) or
            index[0] < 0 or index[-1] >= len(rows) or not (index[1:] > index[:-1]).all()):
        raise ValueError("Invalid calibration index")
    selected = rows.iloc[index]
    classes = {f"{d}/{f}": int(n) for (d, f), n in selected.groupby(["day", "family"]).size().items()}
    if set(selected.day) != {registration["selection_day"]} or classes != prior["counts"]["calibration"]["used"]:
        raise ValueError("Selection contains rows outside registered calibration")
    y = selected.family.ne("Benign").to_numpy()
    if hashlib.sha256(y).hexdigest() != pins["calibration_labels"]:
        raise ValueError("Ordered calibration labels differ")
    matrix = np.load(checked(ARCHIVE / "calibration-77.npy", prior["files"]["calibration-77.npy"]),
                     mmap_mode="r", allow_pickle=False)
    digest = hashlib.sha256()
    if matrix.shape != (len(y), 77) or matrix.dtype != np.dtype("<f4"):
        raise ValueError("Unexpected calibration input format")
    for offset in range(0, len(y), 32768):
        digest.update(np.ascontiguousarray(matrix[offset:offset + 32768, :76]))
    if digest.hexdigest() != pins["calibration_inputs"]:
        raise ValueError("Ordered calibration inputs differ")
    rf_dir = ARCHIVE / "42-A"
    q4_dir = ROOT / "output/quality-q4/study/42-A"
    rf_freeze = read(checked(rf_dir / "frozen.json", read(ARCHIVE / "42-barrier.json")["A"]))
    lr_freeze = read(run / "LR/freeze.json")
    if (rf_freeze != {k: v for k, v in rf_arm.items() if k != "assessment_scores_sha256"} or
            read(q4_dir / "frozen.json") != rf_q4 or not rf_q4["reused"] or
            any(arm["threshold"] != pins["rf_threshold"] or arm["operator"] != ">=" for arm in (rf_arm, rf_q4)) or
            rf_arm["model_sha256"] != pins["rf_model"] or rf_q4["model"] != pins["rf_model"] or
            rf_arm["calibration_scores_sha256"] != pins["rf_calibration_scores"] or
            rf_q4["cal_scores"] != pins["rf_calibration_scores"] or lr_freeze["model"] != pins["lr_model"]):
        raise ValueError("Frozen RF A or LR binding differs")
    rf_scores = scores_at(rf_dir / "cal-scores.npy", pins["rf_calibration_scores"], y)
    checked(q4_dir / "cal-scores.npy", pins["rf_calibration_scores"])
    lr = scores_at(run / "LR/1.npy", pins["lr_calibration_scores"], y)
    rf = rf_scores >= pins["rf_threshold"]
    baseline = np.bincount(2 * y + rf, minlength=4).reshape(2, 2).tolist()
    if baseline != rf_arm["calibration"]["confusion_matrix"]:
        raise ValueError("Saved RF A calibration decisions differ")
    return y, rf, lr


def evaluate(data, run, registration, prior, step16, step9, threshold):
    _, y, day = assessment(data, prior, step16["cohort"])
    if set(day) != set(registration["assessment_days_if_gate_passes"]):
        raise ValueError("Assessment dates differ from registration")
    rf, old, q4, _ = control_truth(step9, y)
    lr = scores_at(run / "LR/2.npy", step16["arms"]["LR"]["scores"][2], y)
    union = rf | (lr >= threshold)
    result, changes = {}, []
    for date in registration["assessment_days_if_gate_passes"]:
        mask = day == date
        labels, a, b = y[mask], rf[mask], union[mask]
        baseline = np.bincount(2 * labels + a, minlength=4).reshape(2, 2).tolist()
        if baseline != old[date]["A"]["confusion_matrix"] or baseline != q4[date]["A"]["confusion_matrix"]:
            raise ValueError(f"Historical control differs on {date}")
        before, after = counts(labels, a), counts(labels, b)
        positives = int(labels.sum())
        changes.append(Fraction(after["tp"] - before["tp"], positives))
        result[date] = dict(before=before, after=after, budget=int((~labels).sum()) // 1000,
                            positives=positives, lost_control_tp=int((labels & a & ~b).sum()))
    delta = sum(changes) / len(changes)
    return dict(days=result, mean_daily_recall_delta_pp=float(delta * 100),
                practical_screen=delta >= Fraction(1, 100) and
                all(r["after"]["fp"] <= r["budget"] and not r["lost_control_tp"] for r in result.values()))


def record(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def finish_gate(ledger, registration, calibrate, assess):
    ledger.mkdir()
    record(ledger / "attempt.json", dict(protocol_sha256=PIN, attempts=registration["attempts"]))
    y, rf, lr = calibrate()
    budget = int((~y).sum()) // 1000
    choice = choose(y, rf, lr, budget)
    verify_choice(y, rf, lr, budget, choice)
    threshold, status = choice
    alarm = rf if threshold is None else rf | (lr >= threshold)
    gate = dict(protocol_sha256=PIN, day=registration["selection_day"], status=status,
                rf_threshold=registration["bindings"]["rf_threshold"], lr_threshold=threshold,
                background=int((~y).sum()), budget=budget, before=counts(y, rf), after=counts(y, alarm))
    record(ledger / "gate.json", gate)
    if status != "passed":
        return dict(gate=gate, assessment=None)
    result = assess(threshold)
    record(ledger / "assessment.json", result)
    return dict(gate=gate, assessment=result)


def execute(data, run):
    registration = read(checked(REGISTRATION, PIN))
    pins = registration["bindings"]
    dir9 = ROOT / "results/ids2018_deviation_v1"
    step9 = read(checked(dir9 / "summary.json", pins["step9_summary"]))
    prior = read(checked(dir9 / "cohorts.json", pins["step9_cohort"]))
    q4 = read(checked(ROOT / "results/quality_q4_v1/summary.json", pins["q4_summary"]))
    step16 = read(checked(DOC / "results.json", pins["step16_results"]))["IDS2018"]
    return finish_gate(LEDGER, registration,
                       lambda: calibration(data, run, registration, prior, step16, step9, q4),
                       lambda threshold: evaluate(data, run, registration, prior, step16, step9, threshold))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(execute(args.data, args.run), indent=2))
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"IDS2018 gate stopped: {error}") from None
