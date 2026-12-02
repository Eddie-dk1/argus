"""One-shot execution of the registered IDS2018 maximum-deviation comparison."""
import argparse
from fractions import Fraction
from pathlib import Path
import os
import platform
import resource
import shutil
import sys
import threading
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from quality_q3 import CONFIG, PIN, ROOT, components, read, verify
from ids2018_deviation_trial import metrics, row_hashes, save, scores, sha, threshold_table

OLD = ROOT / "output/plan-fix-09/study"
OUT = ROOT / "output/quality-q4/study"
RESULTS = ROOT / "results/ids2018_deviation_v1"
ROLES = ("reference", "fit", "calibration", "assessment")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(seal):
    state = np.load(verify(OLD/"reference-state.npy", seal["files"]["reference-state.npy"]))
    matrices = {}
    manifest = {}
    for role in ROLES:
        name = f"{role}-77.npy"
        old = np.load(verify(OLD/name, seal["files"][name]), mmap_mode="r")
        require(old.dtype == "<f4" and old.shape[1] == 77, "Unexpected archived inputs")
        dest = OUT/name
        started = time.monotonic()
        new = np.lib.format.open_memmap(dest, mode="w+", dtype="<f4", shape=old.shape)
        for i in range(0, len(old), 8192):
            rows = slice(i,i+8192)
            x = old[rows,:76]
            new[rows,:76] = x
            new[rows,76] = components(x,state).max(axis=1)
        new.flush()
        del new
        matrices[role] = np.load(dest, mmap_mode="r")
        manifest[role] = dict(input_sha256=sha(dest), indices_sha256=seal["files"][f"{role}-indices.npy"],
                              rows=len(old),prepare_seconds=time.monotonic()-started)
    for width in (76,77):
        seen = set()
        for role in ROLES:
            keys = row_hashes(matrices[role][:,:width])
            require(seen.isdisjoint(keys), f"Overlap at width {width}, role {role}")
            seen.update(keys)
    save(OUT/"inputs.json", dict(roles=manifest, cross_role_matches={"76":0,"77":0},
                                 features=seal["features"]+["max_reference_deviation"],
                                 state=seal["files"]["reference-state.npy"], protocol=PIN))
    return matrices


def metadata(root, seal, source, roles):
    name = source+"/membership.csv"
    meta = pd.read_csv(verify(root/name, seal["sources"][name]), usecols=["day","family"],dtype="category")
    result = {}
    for role in roles:
        name = f"{role}-indices.npy"
        indices = np.load(verify(OLD/name,seal["files"][name]))
        require(np.all(np.diff(indices)>0), "Unordered cohort")
        rows = meta.iloc[indices].reset_index(drop=True)
        counts = rows.groupby(["day","family"],observed=True).size()
        require({f"{d}/{f}":int(n) for (d,f),n in counts.items()} == seal["counts"][role]["used"],
                f"Cohort mismatch: {role}")
        result[role] = rows
    return result


def freeze(seed,arm,mats,labels,params,old):
    folder = OUT/f"{seed}-{arm}"
    folder.mkdir()
    width = 76 if arm=="A" else 77
    reuse = seed==42 and arm=="A"
    if reuse:
        path = verify(OLD/"42-A/rf.joblib", old["model_sha256"])
    else:
        save(folder/"fit-started.json",dict(seed=seed,width=width,inputs=sha(OUT/"inputs.json")))
        model = RandomForestClassifier(random_state=seed, **params)
        start = time.monotonic()
        model.fit(mats["fit"][:,:width],labels["fit"])
        save(folder/"fit-complete.json",dict(seconds=time.monotonic()-start))
        path = folder/"rf.joblib"
        joblib.dump(model,path)
    model = joblib.load(path)
    y = labels["calibration"]
    if not reuse:
        save(folder/"calibration-started.json",dict(model=sha(path)))
    sc = scores(model,mats["calibration"][:,:width],"random_forest",8192)
    if reuse:
        prev = np.load(verify(OLD/"42-A/cal-scores.npy",old["calibration_scores_sha256"]))
        require(np.array_equal(sc,prev),"Calibration score parity failed")
        threshold = old["threshold"]
    else:
        grid = threshold_table(sc,y)
        valid = grid[grid.fp <= int((~y).sum())//1000]
        threshold = float(valid.sort_values(["tp","fp","threshold"],ascending=[False,True,False]).iloc[0].threshold)
    m = metrics(y,sc,threshold)
    if reuse:
        require(m == old["calibration"],"Calibration control mismatch")
    np.save(folder/"cal-scores.npy",sc)
    frozen = dict(seed=seed,arm=arm,width=width,model=sha(path),inputs=sha(OUT/"inputs.json"),
                  operator=">=",threshold=threshold,calibration=m,cal_scores=sha(folder/"cal-scores.npy"),reused=reuse)
    save(folder/"frozen.json",frozen)
    return path,frozen


def pairs(idx,y,a,b):
    truth,left,right = y[idx],a[idx],b[idx]
    return dict(recovered=int((truth & ~left & right).sum()),lost=int((truth & left & ~right).sum()),
                new_fp=int((~truth & ~left & right).sum()),removed_fp=int((~truth & left & ~right).sum()))


def twin_mask(x, truth):
    def key(row):
        v = row.copy()
        v[v==0] = 0
        return v.tobytes()
    attacks = {key(v) for v in x[truth]}
    both = set()
    for v in x[~truth]:
        k = key(v)
        if k in attacks:
            both.add(k)
    return np.fromiter((key(v) in both for v in x),bool,count=len(x))


def assess(seed,root,seal,mats,arms,old):
    meta = metadata(root,seal,"validation",["assessment"])["assessment"]
    y = meta.family.ne("Benign").to_numpy()
    values, flags, times = {},{},{}
    for arm,(path,f) in arms.items():
        model = joblib.load(verify(path,f["model"]))
        start = time.monotonic()
        s = scores(model,mats["assessment"][:,:f["width"]],"random_forest",8192)
        times[arm] = time.monotonic()-start
        values[arm],flags[arm] = s,s>=f["threshold"]
        if f["reused"]:
            prev = np.load(verify(OLD/"42-A/assessment-scores.npy",old["assessment_scores_sha256"]))
            require(np.array_equal(s,prev),"Assessment control parity failed")
        np.save(OUT/f"{seed}-{arm}/assessment-scores.npy",s)
    def compare(idx):
        return {arm:metrics(y[idx],v[idx],arms[arm][1]["threshold"]) for arm,v in values.items()} | {
            "paired":pairs(idx,y,flags["A"],flags["B"])}
    days = {}
    gain = Fraction()
    passed = True
    for d,idx in meta.groupby("day",observed=True).indices.items():
        record = compare(idx)
        tr = y[idx]
        scores_a = values["A"][idx]
        twin = twin_mask(mats["assessment"][idx,:76],tr)
        mixed = np.where(tr,np.isin(scores_a,scores_a[~tr]),np.isin(scores_a,scores_a[tr]))
        require(np.all(~twin | mixed),"Exact twins have different control scores")
        groups = {}
        for name,mask in (("shared_input",twin),("shared_score_only",mixed & ~twin),("distinct_score",~mixed)):
            sub = idx[mask]
            groups[name] = dict(positive=int(y[sub].sum()), benign=int((~y[sub]).sum()),
                                paired=pairs(sub,y,flags["A"],flags["B"]))
        family = meta.family.iloc[idx].to_numpy()
        families = {f:compare(idx[(family==f) | ~tr]) for f in np.unique(family[tr])}
        delta = Fraction(record["paired"]["recovered"]-record["paired"]["lost"],int(tr.sum()))
        limit = int((~tr).sum())//1000
        guard = record["B"]["confusion_matrix"][0][1] <= limit and delta > 0
        days[d] = dict(**record,fp_limit=limit,day_pass=bool(guard),groups=groups,
                       family_vs_day_background=families)
        gain += delta
        passed &= guard
    require(set(days)=={"2018-02-23","2018-02-28"},"Unexpected assessment days")
    return dict(seed=seed,days=days,macro_recall_delta=float(gain/2),passed=bool(passed and gain/2>=Fraction(1,100)),
                arms={k:v[1] for k,v in arms.items()},assessment_score_seconds=times)


def run(root):
    cfg = read(verify(CONFIG,PIN))
    for p,h in cfg["sha256"].items():
        verify(ROOT/p,h)
    gate = read(ROOT/"results/quality_q3_v1/summary.json")
    require(gate["decision"]=="admit_q4" and gate["registration_sha256"]==PIN,"Q3 gate closed")
    require(shutil.disk_usage(OUT.parent).free>=16*2**30,"Insufficient disk space")
    OUT.mkdir()
    start = time.monotonic()
    def usage():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(seconds=time.monotonic()-start,peak_rss_bytes=peak if sys.platform=="darwin" else peak*1024,
                    disk_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))
    def monitor():
        while True:
            u = usage()
            if u["seconds"]>14400 or u["peak_rss_bytes"]>8*2**30 or u["disk_bytes"]>16*2**30:
                save(OUT/"resource-stop.json",u)
                os._exit(2)
            time.sleep(.5)
    save(OUT/"start.json",dict(protocol=PIN,script=sha(Path(__file__)),python=platform.python_version(),
                               sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__))
    threading.Thread(target=monitor,daemon=True).start()
    try:
        seal = read(RESULTS/"cohorts.json")
        old = read(RESULTS/"summary.json")["results"]["42"]["arms"]["A"]
        params = read(ROOT/"configs/cse_cic_ids2018_development_v1.json")["random_forest"]
        mats = prepare(seal)
        train = metadata(root,seal,"train",["fit","calibration"])
        labels = {r:frame.family.ne("Benign").to_numpy() for r,frame in train.items()}
        results = {}
        for seed in cfg["q4"]["seeds"]:
            arms = {arm:freeze(seed,arm,mats,labels,params,old) for arm in ("A","B")}
            save(OUT/f"{seed}-barrier.json",{a:sha(OUT/f"{seed}-{a}/frozen.json") for a in arms})
            result = assess(seed,root,seal,mats,arms,old)
            save(OUT/f"{seed}-result.json",result)
            results[str(seed)] = result
            if seed==42 and not result["passed"]:
                break
        save(OUT/"summary.json",dict(protocol=PIN,inputs=read(OUT/"inputs.json"),trials=results,resources=usage()))
    except BaseException as exc:
        save(OUT/"failed.json",dict(error=repr(exc),resources=usage()))
        raise


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared",type=Path)
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.prepared)
