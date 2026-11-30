"""S8.6 bounded development run on a verified, immutable 2018 preparation."""
import json
import resource
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from threadpoolctl import threadpool_limits

from network_evaluation import calibrate, network_metrics
from experiment import configured_score
from ids2018_preparation import CONFIG, INTAKE, MANIFEST, save, sha


def scores(model, x, name, batch):
    return np.concatenate([configured_score(model,x[i:i+batch],name,{}) for i in range(0,len(x),batch)])


def metrics(y, scores, threshold):
    pred = scores >= threshold
    m = network_metrics(y, pred, scores, fp_rate_key="fp_per_1000")
    tn, fp = m["confusion_matrix"][0]
    fn, tp = m["confusion_matrix"][1]
    if not tp+fp:
        m["precision"] = None
    if not tp+fn:
        m["recall"] = None
    if not (2*tp+fp+fn):
        m["f1_score"] = None
    return m


def run(root):
    cfg = json.loads(CONFIG.read_text())
    state = json.loads((root/"preparation.json").read_text())
    audit = json.loads((root/"verified.json").read_text())
    if (sha(CONFIG), sha(INTAKE), sha(MANIFEST), sha(root/"preparation.json")) != (
        state["protocol_sha256"], state["intake_sha256"],state["source_manifest_sha256"], audit["preparation_sha256"]
    ):
        raise ValueError("Preparation contract changed")
    if any(audit["comparisons"][r]["overlap_with_earlier"] for r in ("train","validation","test")):
        raise ValueError("Cross-role overlap")
    for path, digest in audit["seals"].items():
        if sha(root/path) != digest:
            raise ValueError(f"Sealed file changed: {path}")
    replay = json.loads((root/"source-replay.json").read_text())
    if replay["verified_sha256"] != sha(root/"verified.json"):
        raise ValueError("Independent source replay does not match the verified tensors")
    out = root/"development"
    out.mkdir(exist_ok=False)
    def inputs(role):
        return np.memmap(root/role/"X.bin",dtype="<f4",mode="r").reshape(-1,len(state["features"]))
    x = inputs("train")
    v = inputs("validation")
    indices = np.sort(np.random.default_rng(cfg["seed"]).choice(len(x),min(len(x),cfg["max_train_rows"]),replace=False))
    np.save(out/"train_indices.npy",indices)
    train_meta = pd.concat([chunk.iloc[indices[(indices>=chunk.index[0]) & (indices<=chunk.index[-1])]-chunk.index[0]]
                            for chunk in pd.read_csv(root/"train/membership.csv",chunksize=65536)])
    x_train = x[indices]
    y_train = train_meta.family.ne("Benign").to_numpy()
    meta = pd.read_csv(root/"validation/membership.csv")
    y = meta.family.ne("Benign").to_numpy()
    results = {}
    models = {"random_forest":RandomForestClassifier, "hist_gradient_boosting":HistGradientBoostingClassifier}
    for name, cls in models.items():
        save(out/(name+"-started.json"),dict(seed=cfg["seed"],protocol_sha256=sha(CONFIG)))
        start = time.monotonic()
        model = cls(random_state=cfg["seed"],**cfg[name]).fit(x_train,y_train)
        fit_seconds = time.monotonic()-start
        path = out/(name+".joblib")
        joblib.dump(model,path)
        start = time.monotonic()
        s = scores(model,v,name,8192)
        score_seconds = time.monotonic()-start
        t, n = calibrate(out/(name+"-thresholds.csv"), y,s,len(y)+1)
        if not np.array_equal(s,scores(joblib.load(path),v,name,4096)):
            raise ValueError("Frozen scores changed after reload or rechunking")
        np.save(out/(name+"-scores.npy"),s)
        m = metrics(y,s,t)
        by_day = {str(day):metrics(y[idx],s[idx],t) for day,idx in meta.groupby("day").indices.items()}
        by_family = {family:dict(days=int(meta.day.iloc[idx].nunique()),rows=len(idx),
                                  flagged=int((s[idx]>=t).sum())) for family,idx in meta.groupby("family").indices.items()}
        results[name] = dict(threshold=t,thresholds_tried=n,metrics=m,by_day=by_day,by_family=by_family,
                             fit_seconds=fit_seconds,score_seconds=score_seconds,model_bytes=path.stat().st_size,
                             model_sha256=sha(path), scores_sha256=sha(out/(name+"-scores.npy")),
                             targets_met=m["recall"]>=cfg["targets"]["recall_min"] and
                                         m["fp_per_1000"]<=cfg["targets"]["fp_per_1000_max"])
        save(out/(name+"-result.json"),results[name])
    def rank(name):
        m = results[name]["metrics"]
        return m["f1_score"], m["recall"], -m["confusion_matrix"][0][1], -results[name]["threshold"]
    winner = max(models,key=rank)
    save(out/"freeze.json",dict(model=winner, model_sha256=results[winner]["model_sha256"],
                                threshold=results[winner]["threshold"],score="predict_proba(class=1)",
                                operator=">=", protocol_sha256=sha(CONFIG), preparation_sha256=sha(root/"preparation.json"),
                                validation_scores_sha256=results[winner]["scores_sha256"],features=state["features"],
                                dtype="<f4",preprocessing="identity; finite; signed zero normalized",
                                sklearn=sklearn.__version__,test_scored=False))
    save(out/"results.json",dict(results=results,winner=winner,train_rows=len(indices),train_attacks=int(y_train.sum()),
                                 train_days=train_meta.groupby("day").family.value_counts().unstack(fill_value=0).to_dict(),
                                 sample_sha256=sha(out/"train_indices.npy"),episodes=None,
                                 peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run(Path(sys.argv[1]))
