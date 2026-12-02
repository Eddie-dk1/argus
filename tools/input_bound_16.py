"""Exact retrospective TP ceiling for deterministic decisions on IDS2018 inputs."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

import plan_fix_16 as p


def maximum(hist, limit):
    # dp[b] = largest TP at cost <= b. Binary splitting preserves all counts.
    dp = np.zeros(limit+1, dtype=np.int64)
    for (tp,fp),count in sorted(hist.items()):
        if not fp:
            dp += tp*count
            continue
        left = min(count,limit//fp)
        size = 1
        while left:
            take = min(left,size)
            cost = take*fp
            dp[cost:] = np.maximum(dp[cost:],dp[:-cost]+take*tp)
            left -= take
            size *= 2
    return int(dp[-1]), int(np.argmax(dp))


def bound(x,y):
    def key(row):
        row = row.copy()
        row[row==0] = 0
        return row.tobytes()

    attacks = Counter(map(key,x[y]))
    background = Counter(k for k in map(key,x[~y]) if k in attacks)
    hist = Counter((n,background[k]) for k,n in attacks.items())
    budget = int((~y).sum())//1000
    tp,fp = maximum(hist,budget)
    return dict(positives=int(y.sum()),budget=budget,tp=tp,fp=fp,
                histogram=[[a,b,c] for (a,b),c in sorted(hist.items())])


if __name__=='__main__':
    data,dest = map(Path,sys.argv[1:])
    x,y,days,_ = list(p.ids(data))[-1]
    p.save(dest,{str(d):bound(x[days==d],y[days==d]) for d in np.unique(days)})
