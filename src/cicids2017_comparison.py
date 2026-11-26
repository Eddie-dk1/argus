"""Registered S8.4 comparison. Run from the SSD study supervisor."""
import json
import os
import shutil
import sys
import time
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier

from cicids2017_control import calibrate, load_role, state_for
from cicids2017_preparation import ID, MEMBERSHIP, CONFIG, protocol, require, seal
from experiment import verify
from experiment_tracking import file_sha256, environment_metadata
from utils import compute_classification_metrics, load_json, save_json

MODELS = {"hgb":HistGradientBoostingClassifier, "if":IsolationForest,"rf":RandomForestClassifier}
RF_SEAL = "35c8c9b95d9b1cc635e33ee4fcd234108fef10e11f1b9d0bc943280125e5520a"


def reserve(path, data):
    with path.open("x") as stream:
        json.dump(data,stream)
        stream.flush()
        os.fsync(stream.fileno())


def folder(base, name, seed):
    return base/"rf42" if (name,seed)==("rf",42) else base/"comparison"/f"{name}{seed}"


def predict(model, name, x):
    parts = []
    for i in range(0,len(x),8192):
        batch = x[i:i+8192]
        parts.append(-model.score_samples(batch) if name=="if" else
                     model.predict_proba(batch)[:,list(model.classes_).index(1)])
    scores = np.concatenate(parts)
    require(np.isfinite(scores).all(), "Nonfinite score")
    return scores


def timed(model,name,x):
    scores = predict(model,name,x)
    ns = []
    for _ in range(5):
        start = time.perf_counter_ns()
        other = predict(model,name,x)
        ns.append(time.perf_counter_ns()-start)
        require(np.array_equal(scores,other),"Unstable timing replay")
    return scores,ns


def describe(y,scores,flags,families,state):
    metrics = compute_classification_metrics(y,flags,scores)
    if not flags.any():
        metrics["precision"] = None
    cm = metrics["confusion_matrix"]
    metrics["fp_per_1000_benign"] = 1000*cm[0][1]/sum(cm[0]) if sum(cm[0]) else None
    by_family = {}
    for label,code in state["family_codes"].items():
        if label=="BENIGN":
            continue
        mask = families==code
        n = int(mask.sum())
        tp = int(flags[mask].sum())
        by_family[label]=dict(support=n,tp=tp,fn=n-tp,recall=tp/n if n else None)
    return metrics,by_family


def fit(base,name,seed):
    prep=base/"preparation"
    cfg,state=state_for(prep)
    x,y,_,_=load_role(prep,"train",state)
    xv,yv,ids,family=load_role(prep,"validation",state)
    out=folder(base,name,seed)
    out.mkdir()
    params=dict(cfg["models"][name]["parameters"],random_state=seed)
    model=MODELS[name](**params)
    if name=="if":
        x=x[y==0]
    reserve(out/"reservation.json",dict(name=name,seed=seed,parameters=params))
    start=time.monotonic()
    if name=="if":
        model.fit(x)
    else:
        model.fit(x,y)
    seconds=time.monotonic()-start
    del x
    scores,ns=timed(model,name,xv)
    threshold,n=calibrate(out/"grid.csv",yv,scores,cfg["selection"]["max_grid_size"])
    flags=scores>=threshold
    metrics,by_family=describe(yv,scores,flags,family,state)
    with np.load(base/"rf42/validation_predictions.npz") as rf:
        require(np.array_equal(rf["ids"],ids) and np.array_equal(rf["y"],yv),"RF cohort mismatch")
        paired={label:int(mask.sum()) for label,mask in dict(
            corrected_fp=(yv==0)&rf["prediction"]&~flags,new_fp=(yv==0)&~rf["prediction"]&flags,
            corrected_fn=(yv==1)&~rf["prediction"]&flags,new_fn=(yv==1)&rf["prediction"]&~flags).items()}
    joblib.dump(model,out/"model.joblib")
    np.savez(out/"validation_predictions.npz",ids=ids,y=yv,scores=scores,prediction=flags,family=family)
    save_json(dict(metrics=metrics,by_family=by_family,paired_vs_rf=paired,seed=seed,threshold=threshold,
                   grid_size=n,fit_seconds=seconds,score_ns=ns,median_score_ns=int(np.median(ns)),
                   model_bytes=(out/"model.joblib").stat().st_size),out/"validation.json")
    seal(out)


def rank(item):
    name,r=item
    (tn,fp),(fn,tp)=r["metrics"]["confusion_matrix"]
    return (Fraction(2*tp,2*tp+fp+fn),Fraction(tp,tp+fn),-Fraction(fp,tn+fp),
            -r["median_score_ns"],-r["threshold"],-["rf","hgb","if"].index(name))


def final(base):
    study=base/"comparison"
    frozen=load_json(study/"freeze.json")
    prep=base/"preparation"
    require(frozen["preparation"]==file_sha256(prep/"complete.json"),"Changed preparation")
    _,state=state_for(prep)
    name=frozen["winner"]
    _,yv,idsv,_=load_role(prep,"validation",state)
    xv=np.memmap(prep/"validation/X.bin",dtype="<f4",mode="r").reshape(len(yv),76)
    loaded=[]
    for entry in frozen["runs"]:
        run=folder(base,name,entry["seed"])
        require(file_sha256(run/"complete.json")==entry["seal"],"Changed frozen run")
        verify(run)
        model=joblib.load(run/"model.joblib")
        replay=predict(model,name,xv)
        with np.load(run/"validation_predictions.npz") as ref:
            require(np.array_equal(idsv,ref["ids"]) and np.array_equal(yv,ref["y"]) and
                    np.max(abs(replay-ref["scores"]))<=1e-12 and
                    np.array_equal(replay>=entry["threshold"],ref["prediction"]),"Frozen replay failed")
        loaded.append(model)
    reserve(study/"test-opened.json",dict(freeze=file_sha256(study/"freeze.json"),utc=time.time()))
    verify(prep,["test/"+n+".bin" for n in ("X","ids","membership","y")])
    y=np.fromfile(prep/"test/y.bin",dtype="u1")
    ids=np.fromfile(prep/"test/ids.bin",dtype=ID)
    meta=np.fromfile(prep/"test/membership.bin",dtype=MEMBERSHIP)
    kept=meta[meta["status"]==0]
    family=kept["family"]
    require(all(np.array_equal(ids[k],kept[k]) for k in ID.names) and
            np.array_equal(y,family!=state["family_codes"]["BENIGN"]),"Test alignment")
    x=np.memmap(prep/"test/X.bin",dtype="<f4",mode="r").reshape(len(y),76)
    out=study/"final"
    out.mkdir()
    records=[]
    for entry,model in zip(frozen["runs"],loaded):
        scores,ns=timed(model,name,x)
        flags=scores>=entry["threshold"]
        metrics,families=describe(y,scores,flags,family,state)
        records.append(dict(**entry,metrics=metrics,by_family=families,score_ns=ns))
        np.savez(out/f"seed{entry['seed']}.npz",ids=ids,y=y,family=family,scores=scores,prediction=flags)
    variation={}
    for key in ("precision","recall","f1_score","pr_auc","roc_auc","false_positive_rate","fp_per_1000_benign","accuracy"):
        v=[r["metrics"][key] for r in records if r["metrics"][key] is not None]
        variation[key]=dict(n=len(v),mean=float(np.mean(v)) if v else None,sd=float(np.std(v,ddof=1)) if len(v)>1 else None,
                            min=min(v,default=None),max=max(v,default=None))
    save_json(dict(winner=name,seeds=records,seed_variation=variation),out/"results.json")
    seal(out)
