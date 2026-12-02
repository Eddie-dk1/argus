"""Reproduce the registered IDS2018 feasibility check without fitting a model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/ids2018_max_deviation_q3_v1.json"
PIN = "aa1c59cf55e3ee6fb105189802cf301b5ebda129679457518e7ca22e76462a6e"


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Hash mismatch: {path}")
    return path


def read(path):
    return json.loads(path.read_text())


def components(x, state):
    if (x.ndim != 2 or x.shape[1] != 76 or state.shape != (3, 76)
            or not np.isfinite(x).all() or not np.isfinite(state).all()
            or (np.diff(state, axis=0) < 0).any()):
        raise ValueError("Invalid completed-flow inputs or reference quartiles")
    return np.minimum(20, np.abs(x.astype(np.float64) - state[1])
                      / np.maximum(state[2] - state[0], 1e-6))


def scalar(row, state):
    return np.float32(max(min(20, abs(float(value) - median) / max(high - low, 1e-6))
                          for value, (low, median, high) in zip(row, state.T, strict=True)))


def check_synthetic():
    state = np.zeros((3, 76))
    x = np.zeros((3, 76), dtype="f4")
    x[1, 0] = 1e-6
    x[2, 1] = -1e20
    feature = components(x, state).max(axis=1).astype("f4")
    np.testing.assert_array_equal(feature, [scalar(r, state) for r in x])
    np.testing.assert_array_equal(feature, [0, 1, 20])
    for invalid in [np.nan, np.inf]:
        x[0, 0] = invalid
        try:
            components(x, state)
        except ValueError:
            continue
        raise AssertionError("Nonfinite input accepted")


def audit_role(x, state, sentinel_columns, benign):
    zero = state[2] == state[0]
    values = np.empty(len(x), dtype="f4")
    supported = np.empty(len(x), dtype=bool)
    counters = {"benign": Counter(), "attack": Counter()}
    for i in range(0, len(x), 8192):
        chunk = slice(i, i + 8192)
        batch = x[chunk, :76]
        c = components(batch, state)
        maximum = c.max(axis=1)
        values[chunk] = maximum
        maxima = c == maximum[:, None]
        sentinel = (batch == -1) & sentinel_columns
        supported[chunk] = (maxima & ~zero & ~sentinel).any(axis=1)
        np.testing.assert_equal(values[i], scalar(batch[0], state))
        for name, mask in (("benign", benign[chunk]), ("attack", ~benign[chunk])):
            count = counters[name]
            count["rows"] += int(mask.sum())
            count["cap"] += int(((maximum == 20) & mask).sum())
            count["cap_only_zero_iqr"] += int(((maximum == 20) & ~(maxima & ~zero).any(axis=1) & mask).sum())
            count["has_initial_window_minus_one"] += int((sentinel.any(axis=1) & mask).sum())
            count["maximum_only_initial_window_minus_one"] += int((~(maxima & ~sentinel).any(axis=1) & mask).sum())
    for name, mask in (("benign", benign), ("attack", ~benign)):
        subset = values[mask]
        counters[name].update(distinct=len(np.unique(subset)))
        counters[name]["q0_q50_q95_q100"] = np.quantile(subset, [0,.5,.95,1]).tolist()
    return values, supported, counters


def input_key(row):
    x = row[:76].copy()
    x[x == 0] = 0
    return x.tobytes()


def mechanism(x, benign, scores, threshold, feature, supported):
    misses = np.flatnonzero(~benign & (scores < threshold))
    mixed = misses[np.isin(scores[misses], scores[benign])]
    peers = np.flatnonzero(benign & np.isin(scores, scores[mixed]))
    keys = {input_key(x[i]) for i in mixed}
    twins = set()
    all_values, clean_values = {}, {}
    for i in peers:
        key = input_key(x[i])
        if key in keys:
            twins.add(key)
        all_values.setdefault(scores[i], set()).add(feature[i])
        if supported[i]:
            clean_values.setdefault(scores[i], set()).add(feature[i])
    distinct = [i for i in mixed if input_key(x[i]) not in twins]
    differing = absent = clean = 0
    for i in distinct:
        value = feature[i]
        pool = all_values[scores[i]]
        differing += int(len(pool) > int(value in pool))
        absent += int(value not in pool)
        supported_pool = clean_values.get(scores[i], set())
        clean += int(supported[i] and len(supported_pool) > int(value in supported_pool))
    return dict(missed=len(misses), shared_score=len(mixed), exact_input=len(mixed)-len(distinct),
                distinct_input=len(distinct), different_from_some=differing,
                absent_from_peers=absent, different_with_supported_maxima=clean)


def run(data):
    config = read(verify(CONFIG, PIN))
    for path, digest in config["sha256"].items():
        verify(ROOT / path, digest)
    study = ROOT / "output/plan-fix-09/study"
    seal = read(ROOT / "results/ids2018_deviation_v1/cohorts.json")
    arm = read(ROOT / "results/ids2018_deviation_v1/summary.json")["results"]["42"]["arms"]["A"]
    def array(name):
        return np.load(verify(study / name, seal["files"][name]), mmap_mode="r")
    membership = data / "cse-cic-ids2018/s8-6-v1-prepared/train/membership.csv"
    meta = pd.read_csv(verify(membership, seal["sources"]["train/membership.csv"]),
                       usecols=["day", "family"], dtype="category")
    state = array("reference-state.npy")
    names = np.array(seal["features"])
    sentinel = np.isin(names, ["Init Fwd Win Byts", "Init Bwd Win Byts"])
    if sentinel.sum() != 2:
        raise ValueError("Initial window schema mismatch")
    report = {"registration_sha256": PIN, "zero_iqr_fields": names[state[2] == state[0]].tolist(), "roles": {}}
    constant = False
    for role in ("fit", "calibration"):
        x = array(role + "-77.npy")
        indices = array(role + "-indices.npy")
        rows = meta.iloc[indices]
        counts = rows.groupby(["day","family"], observed=True).size()
        if (x.shape != (len(indices), 77) or x.dtype != np.dtype("<f4")
                or not np.all(np.diff(indices) > 0) or
                {f"{d}/{f}": int(n) for (d,f),n in counts.items()} != seal["counts"][role]["used"]):
            raise ValueError(f"Invalid {role} cohort")
        benign = rows.family.eq("Benign").to_numpy()
        values, supported, counters = audit_role(x, state, sentinel, benign)
        report["roles"][role] = counters
        constant |= bool(values.min() == values.max())
        if role == "calibration":
            scores = np.load(verify(study / "42-A/cal-scores.npy", arm["calibration_scores_sha256"]))
            flags = scores >= arm["threshold"]
            matrix = np.bincount(2*(~benign).astype(int) + flags, minlength=4).reshape(2, 2)
            np.testing.assert_array_equal(matrix, arm["calibration"]["confusion_matrix"])
            report["calibration_control_matrix"] = matrix.tolist()
            report["mechanism"] = mechanism(x, benign, scores, arm["threshold"], values, supported)
    report["decision"] = ("stop" if constant or report["mechanism"]["different_with_supported_maxima"] == 0
                          else "admit_q4")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    check_synthetic()
    print(json.dumps(run(args.data_root), indent=2, allow_nan=False))
