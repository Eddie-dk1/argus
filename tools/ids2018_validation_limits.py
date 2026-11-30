"""Describe attainable recall and false alarms on the existing validation ranking."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Validation artifact changed: {path.name}")


def limits(y, scores):
    # Include complete score ties because frozen classifiers use score >= threshold.
    order = np.argsort(scores)[::-1]
    ends = np.flatnonzero(np.r_[np.diff(scores[order]) != 0, True])
    tp = np.r_[0, np.cumsum(y[order])[ends]]
    fp = np.r_[0, ends + 1 - tp[1:]]
    positives, negatives = int(tp[-1]), int(fp[-1])
    budget = negatives // 1000
    return dict(attacks=positives, benign=negatives, fp_budget=budget,
                zero_score_attacks=int((y & (scores == 0)).sum()),
                zero_score_benign=int((~y & (scores == 0)).sum()),
                max_tp_at_budget=int(tp[fp <= budget].max()),
                min_fp_at_half_recall=int(fp[2*tp >= positives].min()))


def main(folder):
    ref = Path("results/cse_cic_ids2018_development_v1")
    result = json.loads((ref/"results.json").read_text())["results"]
    member = folder/"validation/membership.csv"
    verify(member, json.loads((ref/"verified.json").read_text())["seals"]["validation/membership.csv"])
    meta = pd.read_csv(member, usecols=["day","family"])
    y = meta.family.ne("Benign").to_numpy()
    output = {}
    for name, run in result.items():
        path = folder/"development"/(name+"-scores.npy")
        verify(path, run["scores_sha256"])
        s = np.load(path, allow_pickle=False)
        if len(y) != len(s) or not np.isfinite(s).all():
            raise ValueError("Invalid scores")
        output[name] = {"both_days":limits(y,s)}
        for day, idx in meta.groupby("day").indices.items():
            output[name][day] = limits(y[idx],s[idx])
    print(json.dumps(output,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preparation",type=Path)
    main(parser.parse_args().preparation)
