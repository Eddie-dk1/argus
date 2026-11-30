"""Describe frozen S8.6 development evidence. All inputs are opened read-only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REFERENCE = Path(__file__).resolve().parents[1] / "results/cse_cic_ids2018_development_v1"
BINS = [-np.inf, 0, 0.0001, 0.001, 0.01, 0.1, 1]
BIN_NAMES = ["zero", "(0,1e-4]", "(1e-4,1e-3]", "(1e-3,.01]", "(.01,.1]", "(.1,1]"]


def checked(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Hash mismatch for {path}")
    return path


def diagnose(root, out):
    load = lambda name: json.loads((REFERENCE / name).read_text())
    verified = load("verified.json")
    result = load("results.json")
    features = load("preparation.json")["features"]
    seals = verified["seals"]
    dev = root / "development"
    indices = np.load(checked(dev / "train_indices.npy", result["sample_sha256"]))
    train = np.memmap(checked(root / "train/X.bin", seals["train/X.bin"]),
                      dtype="<f4", mode="r").reshape(-1, len(features))
    meta = checked(root / "train/membership.csv", seals["train/membership.csv"])
    selected, counts = [], []
    keys = ["day", "family"]
    for chunk in pd.read_csv(meta, usecols=keys, chunksize=200000):
        counts.append(chunk.groupby(keys).size())
        lo, hi = indices.searchsorted([chunk.index[0], chunk.index[-1] + 1])
        selected.append(chunk.loc[indices[lo:hi]])
    sample = pd.concat(selected)
    if not np.array_equal(sample.index, indices):
        raise ValueError("Sample alignment failed")
    census = pd.concat(counts).groupby(level=keys).sum().rename("available")
    coverage = census.to_frame().join(sample.groupby(keys).size().rename("selected")).fillna(0)
    x = train[indices]
    ranges = []
    for (day, family), rows in sample.groupby(keys).indices.items():
        quantiles = np.quantile(x[rows], [0, .05, .5, .95, 1], axis=0)
        frame = pd.DataFrame(quantiles.T, columns=["min", "p05", "median", "p95", "max"])
        ranges.append(frame.assign(day=day, family=family, feature=features))
    val = pd.read_csv(checked(root / "validation/membership.csv", seals["validation/membership.csv"]),
                      usecols=keys)
    tables, ties = [], []
    for model, record in result["results"].items():
        score = np.load(checked(dev / f"{model}-scores.npy", record["scores_sha256"]))
        if score.shape != (len(val),) or not ((score >= 0) & (score <= 1)).all():
            raise ValueError("Invalid validation scores")
        bins = pd.cut(score, BINS, labels=BIN_NAMES)
        table = val.assign(band=bins).groupby([*keys, "band"], observed=False).size()
        tables.append(table.rename("rows").reset_index().assign(model=model)
                      .merge(val[keys].drop_duplicates(), on=keys))
        for day, rows in val.groupby("day").indices.items():
            values, inv = np.unique(score[rows], return_inverse=True)
            attack = val.family.iloc[rows].ne("Benign").to_numpy()
            a = np.bincount(inv[attack], minlength=len(values))
            b = np.bincount(inv[~attack], minlength=len(values))
            mixed = (a > 0) & (b > 0)
            ties.append(dict(model=model, day=day, mixed_scores=int(mixed.sum()),
                             attacks_at_mixed_scores=int(a[mixed].sum()),
                             benign_at_mixed_scores=int(b[mixed].sum()),
                             attacks=int(a.sum()), benign=int(b.sum())))
    out.mkdir(parents=True, exist_ok=False)
    coverage.astype(int).to_csv(out / "train-support.csv")
    pd.concat(ranges).to_csv(out / "sample-feature-ranges.csv", index=False)
    pd.concat(tables).to_csv(out / "score-bands.csv", index=False)
    pd.DataFrame(ties).to_csv(out / "exact-ties.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    diagnose(args.prepared, args.output)
