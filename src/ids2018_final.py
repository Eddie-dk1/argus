"""S8.7 frozen evaluation. The receipt precedes the first test-label read."""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_cicids2017 import DISCRETE_TOTALS
from ids2018_development import metrics, scores
from ids2018_preparation import INTAKE, MANIFEST, ROLES, save, sha

PROTOCOL = Path("configs/ids2018_final_v1.json")
REFERENCE = Path("results/cse_cic_ids2018_development_v1")


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sealed(path, digest):
    check(sha(path) == digest, f"Seal mismatch: {path.name}")


def keys(rows):
    return [hashlib.sha256(row).digest() for row in rows]


def domain(frame, mapping):
    port = frame["Dst Port"].to_numpy()
    ok = np.isfinite(port) & (port >= 0) & (port <= 65535) & (port == np.trunc(port))
    for name, alias in mapping.items():
        v = frame[alias].to_numpy()
        ok &= np.isfinite(v) & ((v >= 0) | ((name in ("Init_Win_bytes_forward","Init_Win_bytes_backward")) & (v == -1)))
        if name in DISCRETE_TOTALS:
            ok &= v == np.trunc(v)
        high = name.replace("Min","Max")
        if high != name and high in mapping:
            ok &= v <= frame[mapping[high]].to_numpy()
    return ok


def selected(records, raw, meta, columns, numeric):
    for day, group in meta.groupby("day",sort=False):
        stamp = datetime.fromisoformat(day).strftime("%d-%m-%Y")
        record, = [r for r in records if stamp in r["file"] and r["role"] == "test"]
        check(group.row.is_monotonic_increasing and group.row.is_unique, "Invalid row order")
        ids = group.row.to_numpy() - 2
        path = raw/record["file"]
        sealed(path,record["sha256"])
        for chunk in pd.read_csv(path,usecols=columns,chunksize=32768,
                                 dtype={f:"float64" for f in numeric},na_values={f:[f] for f in numeric}):
            left,right = np.searchsorted(ids,[chunk.index[0],chunk.index[-1]+1])
            if right > left:
                yield group.index[left:right],chunk.loc[ids[left:right]]


def summarize(meta, labels, values, threshold):
    y = labels != "Benign"
    return dict(metrics=metrics(y,values,threshold),
                by_day={d:metrics(y[i],values[i],threshold) for d,i in meta.reset_index(drop=True).groupby("day").indices.items()},
                families={str(f):dict(rows=int((labels==f).sum()), flagged=int(((labels==f)&(values>=threshold)).sum()),
                                     days=int(meta.loc[labels==f,"day"].nunique())) for f in np.unique(labels)})


def run(base):
    cfg = read(PROTOCOL)
    local = base/"cse-cic-ids2018/s8-6-v1-prepared"
    old = base/"cicids2017/processed/s8-v1"
    out = local.parent/"s8-7-final-v1"
    out.mkdir(exist_ok=False)
    native = read(REFERENCE/"freeze.json")
    verified = read(REFERENCE/"verified.json")
    sealed(local/"source-replay.json",sha(REFERENCE/"source-replay.json"))
    check(read(local/"source-replay.json")["verified_sha256"]==sha(REFERENCE/"verified.json"),"Replay seal")
    sealed(local/"development/freeze.json",sha(REFERENCE/"freeze.json"))
    sealed(INTAKE,read(REFERENCE/"preparation.json")["intake_sha256"])
    sealed(MANIFEST,read(REFERENCE/"preparation.json")["source_manifest_sha256"])
    for key in ("test/X.bin","test/membership.csv"):
        sealed(local/key,verified["seals"][key])
    comp = read(Path("results/cicids2017_s8_comparison_v1/results.json"))["freeze"]
    sealed(old/"preparation/complete.json",comp["preparation"])
    old_hash = read(old/"preparation/complete.json")["files"]
    sealed(old/"preparation/preparation.json",old_hash["preparation.json"])
    mapping = read(INTAKE)["candidate_feature_mapping_2017_to_2018"]
    features = list(mapping.values())
    check(list(mapping)==read(old/"preparation/preparation.json")["inputs"]["feature_names"] and
          features==native["features"] and len(set(features))==76,"Ordered feature contract")
    primary, = [r for r in comp["runs"] if r["seed"]==42]
    bundle = old/"comparison/hgb42"
    sealed(bundle/"complete.json",primary["seal"])
    old_model = bundle/"model.joblib"
    new_model = local/"development/random_forest.joblib"
    sealed(old_model,read(bundle/"complete.json")["files"]["model.joblib"])
    sealed(new_model,native["model_sha256"])
    check(primary["threshold"]==cfg["transfer"]["threshold"] and native["threshold"]==cfg["native"]["threshold"]
          and comp["winner"]=="hgb" and native["model"]=="random_forest","Frozen operating points")
    x = np.memmap(local/"test/X.bin",dtype="<f4",mode="r").reshape(-1,76)
    meta = pd.read_csv(local/"test/membership.csv")
    check(len(x)==len(meta)==verified["comparisons"]["test"]["rows"],"Population mismatch")
    old_keys = set()
    for role in ROLES:
        file = old/"preparation"/role/"X.bin"
        sealed(file,old_hash[role+"/X.bin"])
        data = np.memmap(file,dtype="<f4",mode="r").reshape(-1,76)
        for start in range(0,len(data),32768):
            a = data[start:start+32768].copy()
            a[a==0] = 0
            old_keys.update(keys(a))
    overlap = np.fromiter((hashlib.sha256(row).digest() in old_keys for row in x),bool,count=len(x))
    good = np.zeros(len(x),bool)
    covered = np.zeros(len(x),bool)
    records = read(MANIFEST)["files"]
    nums = features+["Dst Port"]
    for idx,frame in selected(records,local.parent/"raw",meta,nums,nums):
        check(np.array_equal(frame[features].to_numpy(dtype="<f4"),x[idx]),"Source/model input alignment")
        good[idx] = domain(frame,mapping)
        covered[idx] = True
    check(covered.all(),"Missing membership")
    pair = good & ~overlap
    check(pair.any(),"No paired population")
    timings = {}
    def predict(path, data, role):
        model = joblib.load(path)
        start = time.monotonic()
        s = scores(model,data,cfg[role]["name"],8192)
        timings[role] = time.monotonic()-start
        check(np.isfinite(s).all() and np.array_equal(s,scores(model,data,cfg[role]["name"],4096)),"Frozen replay mismatch")
        return s
    rf = predict(new_model,x,"native")
    hgb = predict(old_model,x[pair],"transfer")
    for name,arr in dict(native=rf,transfer=hgb,paired=pair).items():
        np.save(out/(name+".npy"),arr)
    opening = dict(opened=datetime.now(timezone.utc).isoformat(),protocol=sha(PROTOCOL),
                   native_sha256=sha(new_model),transfer_sha256=sha(old_model),
                   membership_sha256=verified["seals"]["test/membership.csv"],
                   sealed={p.name:sha(p) for p in out.glob("*.npy")})
    save(out/"test-opened.json",opening)
    labels = np.empty(len(x),object)
    for idx,frame in selected(records,local.parent/"raw",meta,["Label"],[]):
        labels[idx] = frame.Label.to_numpy()
    check(pd.notna(labels).all() and not (labels=="Label").any(),"Invalid joined labels")
    rt,ht = native["threshold"],primary["threshold"]
    results = dict(opening=opening, total=len(x),paired=int(pair.sum()),overlap=int(overlap.sum()),
                   outside_domain=int((~good).sum()),both_exclusions=int((overlap & ~good).sum()),
                   score_seconds=timings, native_full=summarize(meta,labels,rf,rt),
                   native_paired=summarize(meta[pair],labels[pair],rf[pair],rt),
                   transfer_paired=summarize(meta[pair],labels[pair],hgb,ht))
    save(out/"results.json",results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))
