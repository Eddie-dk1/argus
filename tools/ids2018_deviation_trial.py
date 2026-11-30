"""Execute registered CSE-CIC-IDS2018 paired RF trials once per study."""
import argparse
import hashlib
import json
import os
import platform
import resource
import shutil
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from cert_operating_point import threshold_table
from ids2018_development import metrics, scores
from ids2018_preparation import sha
from check_input_overlap import row_hashes

PROTOCOL = PROJECT / "configs/plan_fix_first_series_v1.json"
PIN = "6c42967a2d9768c3238758c9fbc9e2f7289a419c19de8c437b3631cb7297f28a"
REFERENCE = PROJECT / "results/cse_cic_ids2018_development_v1"
COMMON = PROJECT / "configs/cse_cic_ids2018_development_v1.json"
OUT = PROJECT / "output/plan-fix-09/study"
BLOCK = 32768


def save(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Changed input: {path}")


def sample(pool, cap):
    positions = np.random.default_rng(42).choice(len(pool), min(len(pool), cap), replace=False)
    return pool[np.sort(positions)]


def deviation(x, state):
    distance = np.abs(x.astype(np.float64) - state[1]) / np.maximum(state[2] - state[0], 1e-6)
    return np.minimum(distance, 20).mean(axis=1).astype("<f4")


def census(meta):
    return {f"{day}/{family}": int(n) for (day, family), n in
            meta.groupby(["day", "family"], observed=True).size().items()}


def prepare(root, plan):
    for path, digest in plan["source_sha256"].items():
        checked(PROJECT / path, digest)
    seals = json.loads((REFERENCE / "verified.json").read_text())["seals"]
    features = json.loads((REFERENCE / "preparation.json").read_text())["features"]
    if len(features) != 76:
        raise ValueError("Unexpected input schema")
    tables, sources = {}, {}
    for src in ("train", "validation"):
        for name in ("membership.csv", "X.bin"):
            checked(root/src/name, seals[f"{src}/{name}"])
        tables[src] = pd.read_csv(root/src/"membership.csv", dtype={"day":"category", "family":"category"})
        sources[src] = np.memmap(root/src/"X.bin", mode="r", dtype="<f4").reshape(-1,76)
        if len(tables[src]) != len(sources[src]):
            raise ValueError("Unaligned membership")

    earlier = set()
    census_report = {}
    cohorts = {}
    for role, days in plan["roles"].items():
        src = "validation" if role == "assessment" else "train"
        meta = tables[src]
        rows = np.flatnonzero(meta.day.isin(days))
        keep = np.empty(len(rows), dtype=bool)
        local = set()
        for i in range(0, len(rows), BLOCK):
            block = sources[src][rows[i:i+BLOCK]]
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite vector")
            block[block == 0] = 0
            keys = [hashlib.sha256(row).digest() for row in block]
            keep[i:i+len(keys)] = [key not in earlier for key in keys]
            local.update(keys)
        if role != "assessment":
            earlier.update(local)
        del local
        retained = rows[keep]
        pool = retained
        if role == "reference":
            pool = retained[meta.family.iloc[retained].eq("Benign").to_numpy()]
            pool = sample(pool, 65536)
        if role == "fit":
            pool = sample(pool, 250000)
        census_report[role] = dict(source=src, before=census(meta.iloc[rows]),
                                   retained=census(meta.iloc[retained]), used=census(meta.iloc[pool]))
        np.save(OUT/f"{role}-indices.npy", pool)
        cohorts[role] = (src, pool)
        print(role, len(rows), len(retained), len(pool), flush=True)
    del earlier
    # The mappings used in the full scan can be unmapped before materializing sampled inputs.
    sources.clear()
    data = {}
    for role, (src, pool) in cohorts.items():
        matrix = np.memmap(root/src/"X.bin", mode="r", dtype="<f4").reshape(-1,76)
        x = matrix[pool]
        del matrix
        meta = tables[src].iloc[pool].reset_index(drop=True)
        if role == "reference":
            save(OUT/"reference-started.json", dict(protocol=PIN, rows=len(pool)))
            state = np.quantile(x.astype(np.float64), [.25,.5,.75], axis=0, method="linear")
            np.save(OUT/"reference-state.npy", state)
        elif meta.family.eq("Benign").nunique() != 2:
            raise ValueError(f"Missing class in {role}")
        augmented = np.lib.format.open_memmap(OUT/f"{role}-77.npy", mode="w+", dtype="<f4",
                                               shape=(len(pool),77))
        for i in range(0,len(pool),BLOCK):
            batch = x[i:i+BLOCK]
            augmented[i:i+len(batch),:76] = batch
            augmented[i:i+len(batch),76] = deviation(batch,state)
        augmented.flush()
        del augmented
        data[role] = (x, np.load(OUT/f"{role}-77.npy", mmap_mode="r"), meta)
    for width, ix in ((76,0),(77,1)):
        seen = set()
        for role, batch in data.items():
            keys = row_hashes(batch[ix])
            if not seen.isdisjoint(keys):
                raise ValueError(f"Overlapping {width}-field {role} inputs")
            seen.update(keys)
        del seen, keys
    seal = {p.name:sha(p) for p in OUT.glob("*.npy")}
    save(OUT/"cohorts.json", dict(protocol=PIN, sources=seals_for_roles(seals), features=features,
         counts=census_report, files=seal, cross_role_hash_matches={"76":0,"77":0}))
    return data, census_report


def seals_for_roles(seals):
    return {p:h for p,h in seals.items() if p.split("/")[0] in ("train","validation")}


def trial(seed, data, params):
    freezes = {}
    yfit = data["fit"][2].family.ne("Benign").to_numpy()
    ycal = data["calibration"][2].family.ne("Benign").to_numpy()
    for ix, arm in enumerate(("A","B")):
        folder = OUT/f"{seed}-{arm}"
        folder.mkdir()
        save(folder/"fit-started.json", dict(seed=seed, arm=arm, cohort=sha(OUT/"cohorts.json")))
        start = time.monotonic()
        model = RandomForestClassifier(random_state=seed, **params).fit(data["fit"][ix],yfit)
        fit_seconds = time.monotonic()-start
        joblib.dump(model, folder/"rf.joblib")
        save(folder/"calibration-started.json", dict(model=sha(folder/"rf.joblib")))
        s = scores(model,data["calibration"][ix],"random_forest",8192)
        table = threshold_table(s,ycal)
        allowed = table[table.fp <= int((~ycal).sum())//1000]
        best = allowed.sort_values(["tp","fp","threshold"],ascending=[False,True,False]).iloc[0]
        t = float(best.threshold)
        np.save(folder/"cal-scores.npy",s)
        if not np.array_equal(s,scores(joblib.load(folder/"rf.joblib"),data["calibration"][ix],"random_forest",4096)):
            raise ValueError("Calibration score replay mismatch")
        freezes[arm] = dict(threshold=t, operator=">=", fit_seconds=fit_seconds,
                             model_sha256=sha(folder/"rf.joblib"), calibration=metrics(ycal,s,t),
                             calibration_scores_sha256=sha(folder/"cal-scores.npy"))
        save(folder/"frozen.json",freezes[arm])
    save(OUT/f"{seed}-barrier.json", {arm:sha(OUT/f"{seed}-{arm}/frozen.json") for arm in freezes})
    meta = data["assessment"][2]
    y = meta.family.ne("Benign").to_numpy()
    score = {}
    pred = {}
    for ix,arm in enumerate(freezes):
        folder = OUT/f"{seed}-{arm}"
        checked(folder/"rf.joblib",freezes[arm]["model_sha256"])
        score[arm] = scores(joblib.load(folder/"rf.joblib"),data["assessment"][ix],"random_forest",8192)
        pred[arm] = score[arm] >= freezes[arm]["threshold"]
        np.save(folder/"assessment-scores.npy",score[arm])
        freezes[arm]["assessment_scores_sha256"] = sha(folder/"assessment-scores.npy")
    def paired(idx):
        a,b = pred["A"][idx],pred["B"][idx]
        truth = y[idx]
        return dict(recovered=int((~a & b & truth).sum()),lost=int((a & ~b & truth).sum()),
                    new_fp=int((~a & b & ~truth).sum()),removed_fp=int((a & ~b & ~truth).sum()))
    days = {}
    gain = Fraction()
    guards = True
    for day, idx in meta.groupby("day",observed=True).indices.items():
        if set(y[idx]) != {False,True}:
            raise ValueError("Missing assessment day class")
        record = {arm:metrics(y[idx],s[idx],freezes[arm]["threshold"]) for arm,s in score.items()}
        pairs = paired(idx)
        delta = Fraction(pairs["recovered"]-pairs["lost"],int(y[idx].sum()))
        allowed = int((~y[idx]).sum())//1000
        ok = record["B"]["confusion_matrix"][0][1] <= allowed and delta >= Fraction(-2,100)
        days[day] = dict(**record,paired=pairs,fp_limit=allowed,guards_pass=ok)
        gain += delta
        guards &= ok
    if len(days) != 2:
        raise ValueError("Expected two assessment days")
    families = {f"{d}/{f}":paired(idx) for (d,f),idx in meta.groupby(["day","family"],observed=True).indices.items()}
    result = dict(seed=seed,arms=freezes,days=days,families=families,macro_recall_delta=float(gain/2),
                  passed=bool(gain>0 and guards))
    save(OUT/f"{seed}-result.json",result)
    return result


def run(root):
    checked(PROTOCOL,PIN)
    plan = json.loads(PROTOCOL.read_text())["scenarios"]["ids2018"]
    caps = plan["resources"]
    if shutil.disk_usage(OUT.parent).free < caps["additional_ssd_gib"]*2**30:
        raise ValueError("Insufficient SSD space")
    OUT.mkdir()
    start = time.monotonic()
    def usage():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(wall_seconds=time.monotonic()-start,peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                    ssd_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))
    def monitor():
        while True:
            u = usage()
            if (u["wall_seconds"]>caps["active_minutes"]*60 or u["peak_rss_bytes"]>caps["peak_rss_gib"]*2**30
                    or u["ssd_bytes"]>caps["additional_ssd_gib"]*2**30):
                save(OUT/"resource-stop.json",u)
                os._exit(2)
            time.sleep(.25)
    threading.Thread(target=monitor,daemon=True).start()
    save(OUT/"started.json",dict(protocol=PIN, implementation=sha(Path(__file__)), python=platform.python_version(),
         numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__))
    try:
        with threadpool_limits(1):
            data, counts = prepare(root,plan)
            params = json.loads(COMMON.read_text())["random_forest"]
            results = {}
            for seed in (42,7,21):
                results[str(seed)] = trial(seed,data,params)
                if seed == 42 and not results["42"]["passed"]:
                    break
        save(OUT/"summary.json",dict(protocol=PIN,cohorts_sha256=sha(OUT/"cohorts.json"),
             census=counts,results=results,resources=usage()))
    except BaseException as exc:
        save(OUT/"failed.json",dict(error=repr(exc),resources=usage()))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared",type=Path)
    run(parser.parse_args().prepared)
