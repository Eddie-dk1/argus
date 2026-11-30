"""Shared threshold search and binary metrics for network scenarios."""
import csv
from fractions import Fraction

import numpy as np

from utils import compute_classification_metrics


def calibrate(path, y, scores, max_grid):
    values, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    grid = np.append(values, np.nextafter(values[-1], np.inf))
    if not np.isfinite(grid).all() or len(grid) > max_grid:
        raise ValueError("Threshold grid outside budget")
    positives = np.bincount(inv[y == 1], minlength=len(values))
    tp = int(y.sum())
    fp = len(y)-tp
    P, N = tp, fp
    if P <= 0 or N <= 0:
        raise ValueError("Both validation classes required")
    best = None
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("threshold","tp","fp","fn","tn","precision","recall","f1","fpr"))
        for i, threshold in enumerate(grid):
            fn, tn = P-tp, N-fp
            f1 = Fraction(2*tp, 2*tp+fp+fn)
            rank = (f1, tp, -fp, -threshold)
            writer.writerow((threshold,tp,fp,fn,tn,tp/(tp+fp) if tp+fp else "",tp/P,float(f1),fp/N))
            if best is None or rank > best:
                best = rank
                selected = float(threshold)
            if i < len(values):
                tp -= int(positives[i])
                fp -= int(counts[i]-positives[i])
    return selected, len(grid)


def network_metrics(y, flags, scores, *, fp_rate_key):
    metrics = compute_classification_metrics(y, flags, scores)
    tn, fp = metrics["confusion_matrix"][0]
    metrics[fp_rate_key] = 1000*fp/(tn+fp) if tn+fp else None
    return metrics
