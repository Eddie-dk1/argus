"""S8.3 single RF control, Thursday calibration and read-only frozen replay."""
import csv
from fractions import Fraction
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

from cicids2017_preparation import CONFIG, CONFIG_SHA, ID, MEMBERSHIP, protocol, require, seal
from experiment import score, verify
from experiment_tracking import environment_metadata, file_sha256
from utils import compute_classification_metrics, load_json, save_json


def load_role(root, role, state):
    require(role in ("train", "validation"), "Development roles only")
    names = ["X","y","ids","membership"]
    verify(root, [role+"/"+name+".bin" for name in names])
    data = root/role
    y = np.fromfile(data/"y.bin", dtype="u1")
    ncol = len(state["inputs"]["positions"])
    x = np.memmap(data/"X.bin", dtype="<f4", mode="r").reshape(-1,ncol)
    ids = np.fromfile(data/"ids.bin", dtype=ID)
    meta = np.fromfile(data/"membership.bin", dtype=MEMBERSHIP)
    kept = meta[meta["status"] == 0]
    require(len(x) == len(y) == len(ids) == len(kept) and
            all(np.array_equal(ids[k], kept[k]) for k in ID.names) and
            np.array_equal(y, kept["family"] != state["family_codes"]["BENIGN"]), "Role alignment")
    return x, y, ids, kept["family"]


def batched_score(model, x):
    result = np.concatenate([score(model,x[i:i+8192],"random_forest") for i in range(0,len(x),8192)])
    require(result.shape == (len(x),) and np.isfinite(result).all(), "Invalid RF scores")
    return result


def calibrate(path, y, scores, max_grid):
    values, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    grid = np.append(values, np.nextafter(values[-1], np.inf))
    require(np.isfinite(grid).all() and len(grid) <= max_grid, "Threshold grid outside budget")
    positives = np.bincount(inv[y == 1], minlength=len(values))
    tp = int(y.sum())
    fp = len(y)-tp
    P, N = tp, fp
    require(P > 0 and N > 0, "Both validation classes required")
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


def state_for(prep):
    cfg, _ = protocol()
    verify(prep, ["preparation.json"])
    state = load_json(prep/"preparation.json")
    require(state["inputs"] == cfg["inputs"] and state["protocol_sha256"] == CONFIG_SHA and
            not any(state["retained_overlap"].values()), "Incompatible preparation")
    return cfg, state


def train(base):
    prep = base/"preparation"
    cfg, state = state_for(prep)
    require(load_json(base/"prepare-resources.json")["status"] == "complete", "Incomplete preparation")
    x,y,_,_ = load_role(prep,"train",state)
    xv,yv,ids,families = load_role(prep,"validation",state)
    slot = base/"rf42"
    slot.mkdir()  # Exclusive, never reuse a spent slot.
    parameters = cfg["models"]["rf"]["parameters"]
    with (slot/"reservation.json").open("x") as receipt:
        receipt.write('{"stage":"S8.3","job":"rf/42","attempt":1}\n')
        receipt.flush()
        os.fsync(receipt.fileno())
    model = RandomForestClassifier(**parameters)
    start = time.monotonic()
    with threadpool_limits(limits=1):
        model.fit(x,y)
        fit_seconds = time.monotonic()-start
        del x
        scores = batched_score(model,xv)
        times = []
        for _ in range(5):
            begin = time.perf_counter_ns()
            timed = batched_score(model,xv)
            times.append(time.perf_counter_ns()-begin)
            require(np.array_equal(timed,scores), "Unstable repeated score")
    threshold, gridsize = calibrate(slot/"threshold_search.csv",yv,scores,cfg["selection"]["max_grid_size"])
    flags = scores >= threshold
    metrics = compute_classification_metrics(yv,flags,scores)
    tn,fp = metrics["confusion_matrix"][0]
    metrics["fp_per_1000_benign"] = 1000*fp/(tn+fp)
    by_family = {}
    for name,code in state["family_codes"].items():
        if name == "BENIGN":
            continue
        subset = families == code
        n = int(subset.sum())
        tp = int(flags[subset].sum())
        by_family[name] = dict(support=n, tp=tp, fn=n-tp, recall=tp/n if n else None)
    joblib.dump(model,slot/"model.joblib")
    np.savez(slot/"validation_predictions.npz", ids=ids, y=yv, family=families, scores=scores, prediction=flags)
    shutil.copy2(CONFIG,slot/"resolved_config.json")
    save_json(environment_metadata(),slot/"environment.json")
    source = slot/"source"
    source.mkdir()
    for name in ("cicids2017_control","cicids2017_preparation","run_cicids2017","audit_cicids2017",
                 "experiment","experiment_tracking","utils"):
        shutil.copy2(Path(__file__).with_name(name+".py"),source)
    save_json(dict(job="rf/42",protocol_sha256=CONFIG_SHA,preparation_sha256=file_sha256(prep/"complete.json"),
        threshold=threshold, operator=">=", score="P(attack)",seed=42,grid_size=gridsize,metrics=metrics,
        by_family=by_family,fit_seconds=fit_seconds,score_ns=times,median_score_ns=int(np.median(times)),
        model_bytes=(slot/"model.joblib").stat().st_size,test_scored=False),slot/"validation.json")
    seal(slot)
    del model,xv
    child = subprocess.run([sys.executable,__file__,str(base)],check=True,capture_output=True,text=True)
    (base/"rf42-replay.json").write_text(child.stdout)
    print("Frozen validation replay passed",flush=True)


def replay(base):
    import json
    slot, prep = base/"rf42", base/"preparation"
    verify(slot)
    result = load_json(slot/"validation.json")
    require(file_sha256(prep/"complete.json") == result["preparation_sha256"], "Changed preparation seal")
    _,state = state_for(prep)
    x,y,ids,family = load_role(prep,"validation",state)
    with threadpool_limits(limits=1):
        scores = batched_score(joblib.load(slot/"model.joblib"),x)
    with np.load(slot/"validation_predictions.npz",allow_pickle=False) as saved:
        err = float(np.max(np.abs(scores-saved["scores"])))
        require(np.array_equal(ids,saved["ids"]) and np.array_equal(y,saved["y"]) and
                np.array_equal(family,saved["family"]) and err <= 1e-12 and
                np.array_equal(scores >= result["threshold"],saved["prediction"]), "Frozen replay mismatch")
    print(json.dumps(dict(validation_rows=len(y),max_abs_score_difference=err,ids_equal=True,
        decisions_equal=True,run_sha256=file_sha256(slot/"complete.json"))))


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
