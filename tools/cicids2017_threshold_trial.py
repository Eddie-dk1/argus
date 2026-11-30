"""Registered paired Wednesday cutoff comparison on the historical Thursday cohort."""
import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import threading
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from cicids2017_day_transition import (ROOT, describe, file_sha256, load_role, require,
                                      retained_groups, scores, state_for, threshold_table)

PROTOCOL = ROOT / "configs/plan_fix_first_series_v1.json"
PIN = "6c42967a2d9768c3238758c9fbc9e2f7289a419c19de8c437b3631cb7297f28a"
OUT = ROOT / "output/plan-fix-10/study"


def record(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def checked(path, digest):
    require(file_sha256(path) == digest, f"Changed source: {path}")
    return path


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def cutoff_background(background):
    require(len(background) > 0 and np.isfinite(background).all(), "Invalid calibration background")
    k = len(background) // 1000
    return float(np.nextafter(np.sort(background.astype("float64"))[::-1][k], np.inf))


def cutoff_control(y, values):
    table = threshold_table(values, y)
    allowed = table[table.fp <= int((y == 0).sum()) // 1000]
    return float(allowed.sort_values(["tp", "fp", "threshold"], ascending=[False, True, False]).iloc[0].threshold)


def family_counts(flags, family, codes):
    counts = {}
    for name, code in codes.items():
        mask = family == code
        if name != "BENIGN" and mask.any():
            counts[name] = dict(support=int(mask.sum()), tp=int(flags[mask].sum()))
    return counts


def result(y, values, threshold, family, state, quantiles):
    return dict(threshold=threshold, **describe(y,values,threshold,quantiles),
                families=family_counts(values >= threshold, family, state["family_codes"]))


def run(processed, plan, usage):
    for name, sha in plan["source_sha256"].items():
        checked(ROOT/name, sha)
    prior = json.loads((ROOT/"results/cicids2017_day_transition_v1/summary.json").read_text())
    source = processed/"day-transition-v1"
    prep = processed/"s8-v1/preparation"
    checked(prep/"complete.json", prior["preparation_seal_sha256"])
    cfg,state = state_for(prep)
    settings = json.loads((ROOT/"configs/cicids2017_day_transition_v1.json").read_text())
    quantiles = settings["quantiles"]
    x,y,ids,_ = load_role(prep,"train",state)
    days = np.array([m["day"] for m in state["members"]])
    day = days[ids["member"]]
    fit = np.isin(day, settings["train_days"])
    wed = day == settings["calibration_day"]
    groups = retained_groups(prep,"train")
    cal = wed & ~np.isin(groups,groups[fit])
    require(np.all(fit ^ wed) and fit.sum() == prior["fit_rows"] and
            y[fit].sum() == prior["fit_attacks"] and (wed & ~cal).sum() == prior["calibration_overlap_removed"]
            and set(y[cal]) == {0,1}, "Historical cohort mismatch")
    xf,yf,xc,yc = x[fit],y[fit],x[cal],y[cal]
    xv,yv,iv,family = load_role(prep,"validation",state)
    require(set(days[iv["member"]]) == {settings["assessment_day"]} and
            not np.isin(retained_groups(prep,"validation"),groups).any(), "Thursday cohort mismatch")
    cohort = dict(preparation=prior["preparation_seal_sha256"], fit_ids=digest(ids[fit]),
                  calibration_ids=digest(ids[cal]), assessment_ids=digest(iv),
                  fit_rows=len(xf), calibration_rows=len(xc), assessment_rows=len(xv),
                  earlier_rows_excluded=int((wed & ~cal).sum()), features=state["inputs"])
    record(OUT/"cohort.json",cohort)
    del x,ids,groups
    archive = {}
    for name,old in prior["models"].items():
        model = joblib.load(checked(source/(name+".joblib"),old["model_sha256"]))
        sc = scores(model,xc)
        require(np.array_equal(sc,np.load(source/(name+"-wednesday.npy"))) and
                describe(yc,sc,old["threshold"],quantiles) == old["calibration"], "Wednesday parity failed")
        archive[name] = model, sc
    trials = {}
    rf_report = None
    for seed in (42,7,21):
        folder = OUT/str(seed)
        folder.mkdir()
        begin = time.monotonic()
        if seed == 42:
            model,sc = archive["hgb"]
            model_hash = prior["models"]["hgb"]["model_sha256"]
            a = prior["models"]["hgb"]["threshold"]
        else:
            record(folder/"fit-started.json",dict(seed=seed, role="Monday+Tuesday",cohort=file_sha256(OUT/"cohort.json")))
            params = dict(cfg["models"]["hgb"]["parameters"],random_state=seed)
            model = HistGradientBoostingClassifier(**params).fit(xf,yf)
            joblib.dump(model,folder/"model.joblib")
            model_hash = file_sha256(folder/"model.joblib")
            sc = scores(model,xc)
            record(folder/"A-started.json",dict(seed=seed,role="Wednesday",model=model_hash))
            a = cutoff_control(yc,sc)
        record(folder/"B-started.json",dict(seed=seed,role="Wednesday",model=model_hash))
        b = cutoff_background(sc[yc==0])
        cal_metrics = {arm:describe(yc,sc,t,quantiles) for arm,t in (("A",a),("B",b))}
        require(cal_metrics["B"]["metrics"]["confusion_matrix"][0][1] <= cal_metrics["B"]["fp_limit"],
                "Background cutoff exceeded calibration budget")
        freeze = dict(A=a,B=b,operator=">=",seed=seed,model=model_hash,cohort=file_sha256(OUT/"cohort.json"),
                      calibration=cal_metrics,calibration_scores=digest(sc))
        record(folder/"frozen.json",freeze)
        sv = scores(model,xv)
        if seed == 42:
            for name,values in (("hgb",sv),("rf",scores(archive["rf"][0],xv))):
                old = prior["models"][name]
                require(np.array_equal(values,np.load(source/(name+"-thursday.npy"))) and
                        describe(yv,values,old["threshold"],quantiles)==old["assessment"], "Thursday parity failed")
                if name=="rf":
                    rf_report = result(yv,values,old["threshold"],family,state,quantiles)
        np.save(folder/"thursday.npy",sv)
        np.save(folder/"wednesday.npy",sc)
        A,B = (result(yv,sv,t,family,state,quantiles) for t in (a,b))
        fa,fb = sv>=a,sv>=b
        improved = fb & ~fa
        removed = fa & ~fb
        paired = dict(recovered=int(yv[improved].sum()), lost=int(yv[removed].sum()),
                      new_fp=int((yv[improved]==0).sum()), removed_fp=int((yv[removed]==0).sum()))
        guards = all(50*(B["families"][k]["tp"]-v["tp"]) >= -v["support"] for k,v in A["families"].items())
        passed = (paired["recovered"]>paired["lost"] and guards and
                  B["metrics"]["confusion_matrix"][0][1]<=B["fp_limit"])
        trials[str(seed)] = dict(freeze=freeze,A=A,B=B,paired=paired,passed=passed,
                                 family_guard=guards,assessment_scores=digest(sv),
                                 seconds=time.monotonic()-begin,resources=usage())
        record(folder/"result.json",trials[str(seed)])
        print(seed,paired,passed,flush=True)
        if seed==42 and not passed:
            break
    record(OUT/"summary.json",dict(protocol=PIN,cohort=cohort,rf42=rf_report,trials=trials,resources=usage()))


def main(processed):
    checked(PROTOCOL,PIN)
    plan = json.loads(PROTOCOL.read_text())["scenarios"]["cicids2017"]
    cap = plan["resources"]
    OUT.parent.mkdir(exist_ok=True,parents=True)
    require(shutil.disk_usage(OUT.parent).free >= cap["additional_ssd_gib"]*2**30,"Insufficient SSD")
    OUT.mkdir()
    start = time.monotonic()
    def usage():
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(seconds=time.monotonic()-start,peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                    ssd_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))
    def monitor():
        while True:
            u = usage()
            if (u["seconds"]>60*cap["active_minutes"] or u["peak_rss_bytes"]>2**30*cap["peak_rss_gib"]
                    or u["ssd_bytes"]>2**30*cap["additional_ssd_gib"]):
                record(OUT/"resource-stop.json",u)
                os._exit(2)
            time.sleep(.25)
    record(OUT/"start.json",dict(protocol=PIN,script=file_sha256(Path(__file__)),python=sys.version))
    threading.Thread(target=monitor,daemon=True).start()
    try:
        with threadpool_limits(1):
            run(processed,plan,usage)
    except BaseException as exc:
        record(OUT/"failed.json",dict(error=repr(exc),resources=usage()))
        raise


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed",type=Path)
    main(parser.parse_args().processed)
