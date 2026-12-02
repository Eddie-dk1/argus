"""Verify the IDS2018 step 16 bounds from saved development artifacts."""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/plan-fix-16"
ARCHIVE = ROOT / "output/plan-fix-09/study"
DAYS = {"2018-02-23": 696, "2018-02-28": 343}


def read(path):
    return json.loads(path.read_text())


def checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def best_threshold(y, scores, limit):
    """Scan all inclusive score groups, preferring fewer FP among TP ties."""
    values, groups = np.unique(scores, return_inverse=True)
    tp = np.r_[0, np.bincount(groups[y], minlength=len(values))[::-1].cumsum()]
    fp = np.r_[0, np.bincount(groups[~y], minlength=len(values))[::-1].cumsum()]
    feasible = np.searchsorted(fp, limit, side="right")
    best = int(tp[:feasible].argmax())
    return int(tp[best]), int(fp[best]), float(values[-best]) if best else None


def input_certificate(histogram, limit):
    """Bound by fractional knapsack and build a whole-group witness."""
    free = sum(tp * count for (tp, fp), count in histogram.items() if not fp)
    mixed = sorted(
        ((tp, fp, count) for (tp, fp), count in histogram.items() if fp),
        key=lambda item: Fraction(item[0], item[1]),
        reverse=True,
    )
    remaining = limit
    witness = []
    for tp, fp, count in mixed:
        take = min(count, remaining // fp)
        if take:
            witness.append((tp, fp, take))
            remaining -= fp * take
    capacity = limit
    relaxed = Fraction(free)
    for tp, fp, count in mixed:
        spent = min(capacity, fp * count)
        relaxed += Fraction(spent * tp, fp)
        capacity -= spent
        if not capacity:
            break
    reached = free + sum(tp * count for tp, _, count in witness)
    return int(relaxed), reached, limit - remaining, free, witness


def assessment(data, prior, cohort):
    prep = data / "cse-cic-ids2018/s8-6-v1-prepared"
    member = "validation/membership.csv"
    order = "assessment-indices.npy"
    indices = np.load(checked(ARCHIVE / order, prior["files"][order]), allow_pickle=False)
    if not np.all(np.diff(indices) > 0):
        raise ValueError("Unordered assessment")
    frame = pd.read_csv(checked(prep / member, prior["sources"][member]),
                        usecols=["day", "family"]).iloc[indices]
    counts = {f"{day}/{family}": int(count)
              for (day, family), count in frame.groupby(["day", "family"]).size().items()}
    if counts != prior["counts"]["assessment"]["used"]:
        raise ValueError("Assessment census differs")
    y = frame.family.ne("Benign").to_numpy()
    day = frame.day.to_numpy()
    if hashlib.sha256(y).hexdigest() != cohort["y"][2]:
        raise ValueError("Ordered assessment labels differ")
    name = "assessment-77.npy"
    archive = np.load(checked(ARCHIVE / name, prior["files"][name]),
                      mmap_mode="r", allow_pickle=False)
    if archive.shape != (len(y), 77) or archive.dtype != np.dtype("<f4"):
        raise ValueError("Unexpected archived input format")
    return archive[:, :76], y, day


def checked_histograms(matrix, y, day, cohort):
    """Check matrix bytes and rebuild exact groups only on prepared assessment."""
    def blocks():
        for start in range(0, len(y), 32768):
            part = slice(start, start + 32768)
            yield np.array(matrix[part], order="C", copy=True), y[part], day[part]

    attacks = {date: Counter() for date in DAYS}
    background = {date: Counter() for date in DAYS}
    fingerprint = hashlib.sha256()
    for block, truth, dates in blocks():
        fingerprint.update(block)
        block[block == 0] = 0
        for date in DAYS:
            attacks[date].update(row.tobytes() for row in block[(dates == date) & truth])
    if fingerprint.hexdigest() != cohort["x"][2]:
        raise ValueError("Ordered assessment matrix differs")
    for block, truth, dates in blocks():
        block[block == 0] = 0
        for date in DAYS:
            keys = map(np.ndarray.tobytes, block[(dates == date) & ~truth])
            background[date].update(key for key in keys if key in attacks[date])
    return {date: Counter((count, background[date][key])
                          for key, count in attacks[date].items())
            for date in DAYS}


def verify(data, run):
    published = read(DOC / "results.json")["IDS2018"]
    cohort = read(run / "cohort.json")
    if cohort != published["cohort"]:
        raise ValueError("Run cohort differs")
    checked(ROOT / "configs/plan_fix_16_v1.json", cohort["config"])
    checked(ROOT / "output/plan-fix-16/v1", cohort["script"])
    prior = read(ROOT / "results/ids2018_deviation_v1/cohorts.json")
    matrix, y, day = assessment(data, prior, cohort)
    histograms = checked_histograms(matrix, y, day, cohort)
    report = read(DOC / "input-bound.json")
    results = {}
    for date, limit in DAYS.items():
        mask = day == date
        positives = int(np.count_nonzero(y & mask))
        negatives = int(np.count_nonzero(~y & mask))
        saved = report[date]
        saved_hist = Counter({(tp, fp): count for tp, fp, count in saved["histogram"]})
        if histograms[date] != saved_hist or positives != saved["positives"]:
            raise ValueError(f"Histogram differs: {date}")
        upper, tp, fp, free, witness = input_certificate(saved_hist, limit)
        if (upper, tp, fp, limit) != (saved["tp"], saved["tp"], saved["fp"], saved["budget"]):
            raise ValueError(f"Input certificate differs: {date}")
        if negatives // 1000 != limit:
            raise ValueError(f"FP budget differs: {date}")
        results[date] = dict(positives=positives, negatives=negatives, budget=limit,
                             inputs=dict(tp=tp, fp=fp, free_tp=free, mixed=witness), models={})
    for name, arm in published["arms"].items():
        freeze = read(run / name / "freeze.json")
        if any(freeze[key] != arm[key] for key in ("threshold", "model")):
            raise ValueError(f"Freeze differs: {name}")
        path = checked(run / name / "2.npy", arm["scores"][2])
        scores = np.load(path, allow_pickle=False)
        if scores.shape != y.shape or scores.dtype != np.dtype("<f8") or not np.isfinite(scores).all():
            raise ValueError(f"Invalid assessment scores: {name}")
        for date, limit in DAYS.items():
            mask = day == date
            labels, values = y[mask], scores[mask]
            alarms = values >= freeze["threshold"]
            working = dict(p=int(labels.sum()), n=int((~labels).sum()),
                           tp=int((alarms & labels).sum()), fp=int((alarms & ~labels).sum()))
            if any(working[key] != arm["curve"][date][key] for key in working):
                raise ValueError(f"Working point differs: {name} {date}")
            tp, fp, cutoff = best_threshold(labels, values, limit)
            if tp != arm["rank_bound"][date]["tp"]:
                raise ValueError(f"Score ceiling differs: {name} {date}")
            results[date]["models"][name] = dict(working=[working["tp"], working["fp"]],
                                               ceiling=[tp, fp], cutoff=cutoff)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Argus data root")
    parser.add_argument("run", type=Path, help="Step 16 IDS2018 artifact folder")
    args = parser.parse_args()
    print(json.dumps(verify(args.data, args.run), indent=2))
