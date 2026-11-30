"""Run the registered development-only CICIDS2017 cross-day diagnosis."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cert_operating_point import threshold_table
from cicids2017_control import load_role, state_for
from cicids2017_preparation import MEMBERSHIP, require
from experiment_tracking import file_sha256
from utils import compute_classification_metrics


def write(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def describe(y, scores, threshold, quantiles):
    m = compute_classification_metrics(y, scores >= threshold, scores)
    tn, fp = m["confusion_matrix"][0]
    fn, tp = m["confusion_matrix"][1]
    if not tp + fp:
        m["precision"] = None
    return dict(metrics=m, fp_per_1000=1000 * fp / (fp + tn), fp_limit=(fp + tn) // 1000,
                quantiles={label: np.quantile(scores[y == value], quantiles).tolist()
                           for label, value in [("benign", 0), ("attack", 1)]})


def retained_groups(prep, role):
    rows = np.fromfile(prep / role / "membership.bin", dtype=MEMBERSHIP)
    return rows["group"][rows["status"] == 0]


def scores(model, x):
    return np.concatenate([model.predict_proba(x[i:i+8192])[:, 1] for i in range(0, len(x), 8192)])


def run(prep, out):
    registration = ROOT / "configs/cicids2017_day_transition_v1.json"
    plan = json.loads(registration.read_text())
    reference = ROOT / "results/cicids2017_s8_control_v1/preparation-files.json"
    require(json.loads((prep / "complete.json").read_text()) == json.loads(reference.read_text()),
            "Unknown S8 preparation seal")
    cfg, state = state_for(prep)
    x, y, ids, _ = load_role(prep, "train", state)
    days = np.array([m["day"] for m in state["members"]])
    day = days[ids["member"]]
    fit = np.isin(day, plan["train_days"])
    wed = day == plan["calibration_day"]
    require(np.all(fit ^ wed), "Unexpected day in S8 train")
    groups = retained_groups(prep, "train")
    cal = wed & ~np.isin(groups, groups[fit])
    require(set(y[fit]) == set(y[cal]) == {0, 1}, "Missing fit or calibration class")
    x_fit, x_cal, y_cal = x[fit], x[cal], y[cal]
    classes = {"hgb": HistGradientBoostingClassifier, "rf": RandomForestClassifier}
    out.mkdir(exist_ok=False)
    reg_hash = file_sha256(registration)
    summary = dict(protocol_sha256=reg_hash, preparation_seal_sha256=file_sha256(prep / "complete.json"),
                   fit_rows=int(fit.sum()), fit_attacks=int(y[fit].sum()),
                   calibration_overlap_removed=int((wed & ~cal).sum()), models={})
    for name in plan["models"]:
        params = cfg["models"][name]["parameters"]
        require(params["random_state"] == plan["seed"], "Unexpected seed")
        write(out / f"{name}-reservation.json", dict(protocol_sha256=reg_hash, attempt=1))
        model = classes[name](**params).fit(x_fit, y[fit])
        path = out / f"{name}.joblib"
        joblib.dump(model, path)
        s = scores(model, x_cal)
        table = threshold_table(s, y_cal)
        allowed = table[table.fp <= int((y_cal == 0).sum()) // 1000]
        threshold = float(allowed.sort_values(["tp", "fp", "threshold"], ascending=[False, True, False]).iloc[0].threshold)
        np.save(out / f"{name}-wednesday.npy", s)
        freeze = dict(threshold=threshold, operator=">=", model_sha256=file_sha256(path),
                      calibration=describe(y_cal, s, threshold, plan["quantiles"]))
        write(out / f"{name}-freeze.json", freeze)
        summary["models"][name] = freeze.copy()
    del x_fit, x_cal
    xv, yv, iv, _ = load_role(prep, "validation", state)
    require(set(days[iv["member"]]) == {plan["assessment_day"]}, "Wrong assessment day")
    require(not np.isin(retained_groups(prep, "validation"), groups).any(), "Assessment overlap")
    for name, item in summary["models"].items():
        path = out / f"{name}.joblib"
        require(file_sha256(path) == item["model_sha256"], "Model changed")
        s = scores(joblib.load(path), xv)
        item["assessment"] = describe(yv, s, item["threshold"], plan["quantiles"])
        np.save(out / f"{name}-thursday.npy", s)
    write(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("new_output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.prepared, args.new_output)
