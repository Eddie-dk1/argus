"""Measure errors on pinned development decisions. Emit aggregate JSON to stdout."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cicids2017_control import load_role, state_for
from datasets.cert_reporting import evidence_index


def read(path):
    return json.loads(path.read_text())


def verified(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Hash mismatch: {path}")
    return path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_matrix(y, alarms, expected):
    counts = np.bincount(2 * y.astype(int) + alarms, minlength=4)
    require(np.array_equal(counts.reshape(2, 2), expected), "Confusion matrix mismatch")


def ids2018(data):
    folder = ROOT / "output/plan-fix-09/study"
    result = read(ROOT / "results/ids2018_deviation_v1/summary.json")["results"]["42"]
    seal = read(ROOT / "results/ids2018_deviation_v1/cohorts.json")
    prep = data / "cse-cic-ids2018/s8-6-v1-prepared/validation"
    meta = pd.read_csv(verified(prep / "membership.csv", seal["sources"]["validation/membership.csv"]),
                       usecols=["day", "family"])
    def array(name):
        return np.load(verified(folder / name, seal["files"][name]), mmap_mode="r")
    indices = array("assessment-indices.npy")
    meta = meta.iloc[indices].reset_index(drop=True)
    require(np.all(np.diff(indices) > 0), "Non-unique or unordered source rows")
    augmented = array("assessment-77.npy")
    raw = np.memmap(verified(prep / "X.bin", seal["sources"]["validation/X.bin"]),
                    dtype="<f4", mode="r").reshape(-1, 76)
    arm = result["arms"]["A"]
    scores = np.load(verified(folder / "42-A/assessment-scores.npy", arm["assessment_scores_sha256"]))
    require(len(scores) == len(meta) == len(augmented), "Assessment lengths differ")
    report = {}
    for day, rows in meta.groupby("day").indices.items():
        y = meta.family.iloc[rows].ne("Benign").to_numpy()
        s = scores[rows]
        flag = s >= arm["threshold"]
        verify_matrix(y, flag, result["days"][day]["A"]["confusion_matrix"])
        attack_keys = []
        background = Counter()
        for start in range(0, len(rows), 8192):
            pos = rows[start:start + 8192]
            x = raw[indices[pos]]
            require(np.array_equal(x, augmented[pos, :76]) and np.isfinite(x).all(), "RF inputs differ")
            x[x == 0] = 0  # Canonicalize signed zero before exact byte comparison.
            local_y = y[start:start + len(pos)]
            attack_keys.extend(row.tobytes() for row in x[local_y])
            background.update(row.tobytes() for row in x[~local_y])
        shared_input = np.array([key in background for key in attack_keys])
        shared_score = np.isin(s[y], s[~y])
        require(np.all(~shared_input | shared_score), "Identical input has a unique attack score")
        masks = {"shared_input": shared_input, "shared_score_only": shared_score & ~shared_input,
                 "distinct_score": ~shared_score}
        report[day] = {k: {"TP": int((m & flag[y]).sum()), "FN": int((m & ~flag[y]).sum())}
                       for k, m in masks.items()}
        budget = result["days"][day]["fp_limit"]
        report[day]["attacks_with_more_background_twins_than_fp_budget"] = sum(
            background[key] > budget for key in attack_keys
        )
    return report


def cic2017(data):
    prep = data / "cicids2017/processed/s8-v1/preparation"
    ref = read(ROOT / "results/cicids2017_threshold_trial_v1/summary.json")
    verified(prep / "complete.json", ref["cohort"]["preparation"])
    _, state = state_for(prep)
    _, y, ids, family = load_role(prep, "validation", state)
    require(len(np.unique(ids)) == len(ids) and
            hashlib.sha256(ids.tobytes()).hexdigest() == ref["cohort"]["assessment_ids"], "Thursday keys differ")
    report = {}
    for arm in ("A", "B"):
        mask = np.zeros(len(y), dtype="u1")
        for bit, seed in enumerate(("42", "7", "21")):
            trial = ref["trials"][seed]
            scores = np.load(ROOT / f"output/plan-fix-10/study/{seed}/thursday.npy")
            require(hashlib.sha256(scores.tobytes()).hexdigest() == trial["assessment_scores"], "Scores differ")
            flag = scores >= trial[arm]["threshold"]
            verify_matrix(y, flag, trial[arm]["metrics"]["confusion_matrix"])
            mask += flag.astype("u1") << bit
        report[arm] = {name: np.bincount(mask[family == code], minlength=8).tolist()
                       for name, code in state["family_codes"].items() if np.any(family == code)}
    return report


def cert(data):
    prep = data / "cert_r4_2/processed"
    bindings = read(ROOT / "configs/cert_s4_control_bindings_v1.json")
    daily = bindings["daily"]
    folder = prep / daily["path"]
    seals = read(verified(folder / "complete.json", daily["manifest_sha256"]))["files"]
    ref = read(ROOT / "results/cert_stratified_threshold_v1/summary.json")["trials"]["42"]["folds"]
    fold, = [f for f in ref if f["B"]["scenarios"]["3"]["support"]]
    number = fold["freeze"]["fold"]
    pairs = ROOT / f"output/plan-fix-11/study/42/{number}/paired.npz"
    with np.load(verified(pairs, fold["decisions_sha256"])) as z:
        ids, y, scores, alarms = (z[k] for k in ("item_ids", "y", "scores", "B"))
    threshold = fold["freeze"]["B"]
    require(np.array_equal(scores >= threshold, alarms), "CERT threshold mismatch")
    verify_matrix(y, alarms, fold["B"]["metrics"]["confusion_matrix"])
    evidence = evidence_index(verified(folder / "positive_evidence.jsonl", seals["positive_evidence.jsonl"]))
    chosen = np.array(["3" in evidence.get(k.split(":", 1)[1], {}).get("scenarios", ()) for k in ids])
    require(np.all(y[chosen] == 1) and (chosen.sum(), alarms[chosen].sum()) == (32, 8), "Scenario mismatch")
    run, = [r for r in bindings["runs"] if r["series"] == "operating_points" and
            r["job_id"] == f"hgb_rolling_seed42_fold{number}"]
    windows = prep / run["assessment"]["path"] / "assessment_inputs.npz"
    with np.load(verified(windows, fold["freeze"]["input_seals"]["assessment"]["input_sha256"])) as z:
        require(np.array_equal(z["item_ids"], ids), "Window order mismatch")
        members = z["member_ids"][chosen]
    cols = ["item_id", "group", "account_id", "date", "split", "off_hours_events"]
    chunks = pd.read_csv(verified(folder / "account_days.csv", seals["account_days.csv"]),
                         usecols=cols, chunksize=50000)
    days = pd.concat([part.loc[part.split.eq("train")] for part in chunks]).sort_values(["account_id", "date"])
    require(days.item_id.is_unique, "Duplicate account-day ID")
    days = days.set_index("item_id")
    positions = pd.Series(np.arange(len(days)), index=days.index)
    records = []
    for endpoint, window, s, flag in zip(ids[chosen], members, scores[chosen], alarms[chosen]):
        i = positions[endpoint]
        previous = days.iloc[i-4:i+1]
        require(previous.account_id.nunique() == 1 and np.array_equal(previous.index, window)
                and len(window) == 5, "Window does not match last five active days")
        row = days.iloc[i]
        account = days.loc[days.account_id.eq(row.account_id), "date"].to_numpy(dtype="datetime64[D]")
        date = np.datetime64(row.date)
        history = [int(((account >= date - n) & (account < date)).sum()) for n in (7, 30)]
        records.append(dict(flag=bool(flag), group=row.group, prior7=history[0], prior30=history[1],
                            margin=float(s-threshold), off_hours=row.off_hours_events))
    frame = pd.DataFrame(records)
    require(frame.group.nunique() == 1, "Expected one scenario group")
    return {key: {"n": len(rows), "short_history": int(((rows.prior7 < 2) | (rows.prior30 < 5)).sum()),
                  "median": rows[["prior7","prior30","margin","off_hours"]].median().to_dict(),
                  "margin_range": [float(rows.margin.min()), float(rows.margin.max())]}
            for key, rows in (("TP", frame[frame.flag]), ("FN", frame[~frame.flag]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    root = parser.parse_args().data_root
    print(json.dumps({"ids2018": ids2018(root), "cic2017": cic2017(root), "cert": cert(root)},
                     ensure_ascii=False, indent=2, allow_nan=False))
