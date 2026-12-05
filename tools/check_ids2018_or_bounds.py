"""Compute retrospective two-score OR ceilings on the sealed IDS2018 development days."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from tools.check_ids2018_step16_bounds import ARCHIVE, DAYS, DOC, ROOT, assessment, checked, read


def frontier(y, scores, budget):
    """Encode the first retained inclusive prefix containing each observation."""
    values, inverse = np.unique(scores, return_inverse=True)
    levels = len(values) - 1 - inverse
    fp = np.r_[0, np.bincount(levels[~y], minlength=len(values)).cumsum()]
    feasible = fp[:fp.searchsorted(budget, side="right")]
    prefixes = np.flatnonzero(np.r_[feasible[:-1] != feasible[1:], True])
    return np.searchsorted(prefixes, levels + 1), len(prefixes)


def union_counts(left, right, mask):
    lx, a = left
    rx, b = right
    # The last row/column contains observations outside every admissible
    # prefix. Joint cumulative counts give intersections for all prefix pairs.
    joint = np.bincount(lx[mask] * (b + 1) + rx[mask], minlength=(a + 1) * (b + 1))
    joint = joint.reshape(a + 1, b + 1)
    both = joint.cumsum(axis=0).cumsum(axis=1)[:-1, :-1]
    return joint.sum(axis=1).cumsum()[:-1, None] + joint.sum(axis=0).cumsum()[None, :-1] - both


def pair_bounds(left, right, y, required, budget):
    fp = union_counts(left, right, ~y)
    tp = union_counts(left, right, y)
    allowed = fp <= budget
    coverage = union_counts(left, right, required) == required.sum()
    result = {}
    for label, valid in (("unrestricted", allowed), ("keep_rf_a_tp", allowed & coverage)):
        if valid.any():
            maximum = tp[valid].max()
            best_fp = fp[valid & (tp == maximum)].min()
            result[label] = dict(tp=int(maximum), min_fp=int(best_fp))
        else:
            result[label] = None
    return result


def scores_at(path, expected, truth):
    scores = np.load(checked(path, expected), allow_pickle=False)
    if scores.shape != truth.shape or scores.dtype != np.dtype("<f8") or not np.isfinite(scores).all():
        raise ValueError(f"Invalid assessment array: {path}")
    return scores


def control_truth(summary, y):
    nine = summary["results"]["42"]
    q4 = read(ROOT / "results/quality_q4_v1/summary.json")["trials"]["42"]
    a = nine["arms"]["A"]
    b = q4["arms"]["A"]
    local = ARCHIVE / "42-A"
    q4_root = ROOT / "output/quality-q4/study/42-A"
    frozen = read(checked(local / "frozen.json", read(ARCHIVE / "42-barrier.json")["A"]))
    if (frozen != {k: v for k, v in a.items() if k != "assessment_scores_sha256"} or
            read(q4_root / "frozen.json") != b or
            (b["model"], b["threshold"], b["operator"], b["reused"]) !=
            (a["model_sha256"], a["threshold"], ">=", True) or a["operator"] != ">="):
        raise ValueError("Historical RF A freeze differs")
    digest = a["assessment_scores_sha256"]
    scores = scores_at(local / "assessment-scores.npy", digest, y)
    checked(q4_root / "assessment-scores.npy", digest)
    return scores >= a["threshold"], nine["days"], q4["days"], digest


def verify(data, run):
    published = read(DOC / "results.json")["IDS2018"]
    cohort = read(run / "cohort.json")
    if cohort != published["cohort"]:
        raise ValueError("Step 16 cohort differs")
    checked(ROOT / "configs/plan_fix_16_v1.json", cohort["config"])
    checked(ROOT / "output/plan-fix-16/v1", cohort["script"])
    dir9 = ROOT / "results/ids2018_deviation_v1"
    summary = read(dir9 / "summary.json")
    prior = read(checked(dir9 / "cohorts.json", summary["cohorts_sha256"]))
    matrix, y, days = assessment(data, prior, cohort)
    digest = hashlib.sha256()
    for offset in range(0, len(y), 32768):
        digest.update(np.ascontiguousarray(matrix[offset:offset + 32768]))
    if digest.hexdigest() != cohort["x"][2] or set(days) != DAYS.keys():
        raise ValueError("Ordered 76-column development matrix differs")
    arms = published["arms"]
    if set(arms) != {"RF2", "RF32", "HGB20", "HGB100", "LR"}:
        raise ValueError("Unexpected step 16 models")
    scores = {}
    for name, arm in arms.items():
        freeze = read(run / name / "freeze.json")
        if any(freeze[k] != arm[k] for k in ("threshold", "model")):
            raise ValueError(f"Step 16 freeze differs: {name}")
        scores[name] = scores_at(run / name / "2.npy", arm["scores"][2], y)
    control, day9, dayq4, control_digest = control_truth(summary, y)
    result = {}
    for day, budget in DAYS.items():
        mask = days == day
        labels, alarms = y[mask], control[mask]
        required = labels & alarms
        counts = np.bincount(2 * labels + alarms, minlength=4).reshape(2, 2).tolist()
        if (counts != day9[day]["A"]["confusion_matrix"] or
                counts != dayq4[day]["A"]["confusion_matrix"] or int((~labels).sum()) // 1000 != budget):
            raise ValueError(f"Historical control or FP budget differs: {day}")
        fronts = {name: frontier(labels, value[mask], budget) for name, value in scores.items()}
        result[day] = dict(positives=int(labels.sum()), background=int((~labels).sum()), budget=budget,
                           control=dict(tp=counts[1][1], fp=counts[0][1]),
                           fronts={name: width for name, (_, width) in fronts.items()},
                           pairs={f"{a}+{b}": pair_bounds(fronts[a], fronts[b], labels, required, budget)
                                  for a, b in combinations(fronts, 2)})
    return dict(control_scores_sha256=control_digest, ordered_labels_sha256=cohort["y"][2], days=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    try:
        print(json.dumps(verify(args.data, args.run), indent=2))
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"IDS2018 OR bound check failed: {error}") from None
