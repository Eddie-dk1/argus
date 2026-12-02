"""Run one registered CICIDS2017 comparison and the IDS2018 threshold diagnostic."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from quality_q3 import ROOT, read, verify
from cicids2017_threshold_trial import cutoff_background, digest, family_counts, record
from cicids2017_day_transition import load_role, retained_groups, state_for
from ids2018_deviation_trial import metrics

REG = ROOT / "configs/cicids2017_score_union_q5_v1.json"
PIN = "3660a9e4d761cd465e035461734ec9f21edbf5bac9aa7065e1de494efa5fb3a9"
OUT = ROOT / "output/quality-q5/study"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cic(data, config):
    src = ROOT / config["source"]
    ref = read(src)
    prep = data / "cicids2017/processed/s8-v1/preparation"
    cohort = ref["cohort"]
    verify(prep/"complete.json",cohort["preparation"])
    _,state = state_for(prep)
    _,y,ids,_ = load_role(prep,"train",state)
    days = np.array([m["day"] for m in state["members"]])[ids["member"]]
    fit = np.isin(days,["Monday","Tuesday"])
    groups = retained_groups(prep,"train")
    cal = (days=="Wednesday") & ~np.isin(groups,groups[fit])
    check(digest(ids[fit])==cohort["fit_ids"] and digest(ids[cal])==cohort["calibration_ids"],"Cal IDs")
    def arrays(day):
        result = {}
        for seed in config["seeds"]:
            t = ref["trials"][str(seed)]
            arr = np.load(ROOT/f"output/plan-fix-10/study/{seed}/{day}.npy")
            pin = t["freeze"]["calibration_scores"] if day=="wednesday" else t["assessment_scores"]
            check(digest(arr)==pin and np.isfinite(arr).all(), "Archived score mismatch")
            result[str(seed)] = arr
        return result
    cv = arrays("wednesday")
    combined = np.maximum.reduce(list(cv.values()))
    yc = y[cal]
    cutoff = cutoff_background(combined[yc==0])
    frozen = dict(threshold=cutoff,operator=">=",registration=PIN,
                  source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),cohort=cohort["calibration_ids"],
                  model_sha256={s:ref["trials"][s]["freeze"]["model"] for s in cv},
                  calibration=metrics(yc,combined,cutoff))
    record(OUT/"frozen.json",frozen)
    _,y,ids,family = load_role(prep,"validation",state)
    check(digest(ids)==cohort["assessment_ids"] and len(np.unique(ids))==len(ids),"Thursday IDs")
    sv = arrays("thursday")
    combined = np.maximum.reduce(list(sv.values()))
    candidates = combined>=cutoff
    labels = y.astype(bool)
    families = family_counts(candidates,family,state["family_codes"])
    comparisons = {}
    for seed,score in sv.items():
        control = ref["trials"][seed]["B"]
        a = score>=control["threshold"]
        check(metrics(y,score,control["threshold"])["confusion_matrix"]==control["metrics"]["confusion_matrix"],"Control mismatch")
        comparisons[seed] = dict(recovered=int((~a & candidates & labels).sum()),
                                 lost=int((a & ~candidates & labels).sum()),
                                 new_fp=int((~a & candidates & ~labels).sum()),
                                 removed_fp=int((a & ~candidates & ~labels).sum()))
    result = metrics(y,combined,cutoff)
    primary = comparisons["42"]
    guard = all(v["tp"]>=ref["trials"]["42"]["B"]["families"][f]["tp"] for f,v in families.items())
    budget = result["confusion_matrix"][0][1]<=391
    return dict(frozen=frozen, metrics=result, families=families, paired=comparisons,
                primary_pass=bool(primary["recovered"]-primary["lost"]>=111 and budget and guard),
                all_components_pass=bool(budget and all(v["recovered"]>v["lost"] for v in comparisons.values())))


def diagnostic(data):
    study = ROOT/"output/quality-q4/study"
    ref = read(ROOT/"results/quality_q4_v1/summary.json")["trials"]["42"]
    seals = read(ROOT/"results/ids2018_deviation_v1/cohorts.json")
    indices = np.load(verify(ROOT/"output/plan-fix-09/study/assessment-indices.npy",seals["files"]["assessment-indices.npy"]))
    path = data/"cse-cic-ids2018/s8-6-v1-prepared/validation/membership.csv"
    meta = pd.read_csv(verify(path,seals["sources"]["validation/membership.csv"]),usecols=["day","family"]).iloc[indices]
    report = {}
    for arm in ("A","B"):
        values = np.load(study/f"42-{arm}/assessment-scores.npy")
        for day,idx in meta.groupby("day").indices.items():
            y = meta.family.iloc[idx].ne("Benign").to_numpy()
            s = values[idx]
            check(metrics(y,s,ref["arms"][arm]["threshold"])==ref["days"][day][arm],"Q4 parity")
            # All distinct score boundaries, including the empty decision at the top.
            cuts = np.r_[np.unique(s),np.nextafter(s.max(),np.inf)]
            pos,neg = np.sort(s[y]),np.sort(s[~y])
            tp = len(pos)-np.searchsorted(pos,cuts)
            fp = len(neg)-np.searchsorted(neg,cuts)
            eligible = fp<=len(neg)//1000
            best = tp[eligible].max()
            fewest = fp[eligible & (tp==best)].min()
            # Independent check at the first prohibited benign score, ties excluded.
            check(best==np.count_nonzero(pos>neg[-(len(neg)//1000+1)]),"Oracle TP mismatch")
            report.setdefault(day,{})[arm] = dict(tp_upper=int(best),fp_at_best=int(fewest),
                                                   positive=len(pos),benign=len(neg))
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root",type=Path)
    args = parser.parse_args()
    cfg = read(verify(REG,PIN))
    OUT.mkdir()
    record(OUT/"started.json",dict(registration=PIN))
    try:
        comp = cic(args.data_root,cfg)
        record(OUT/"cic2017.json",comp)
        record(OUT/"ids2018.json",diagnostic(args.data_root))
    except BaseException as exc:
        record(OUT/"failed.json",dict(error=repr(exc)))
        raise
