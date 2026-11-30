"""Compare the registered S6 FP1 cutoff with simultaneous two-stratum FP1."""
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
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from cert_operating_point import PRIMARY_PROFILE, threshold_table
from datasets.cert_reporting import evidence_index
from run_cert_s6 import (check, context, extra, file_sha256, fit_args, inputs, locations,
                         matrix, read, train_variant)
from utils import compute_classification_metrics
from experiment_tracking import payload_sha256

OUT = ROOT/"output/plan-fix-11/study"
CONFIG = ROOT/"configs/plan_fix_first_series_v1.json"
PIN = "6c42967a2d9768c3238758c9fbc9e2f7289a419c19de8c437b3631cb7297f28a"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def identities(ids, accounts):
    users = np.array([s.split(":")[1] for s in ids])
    require(all(accounts[u]["split"]=="train" for u in set(users)), "Outside original primary train")
    return users, np.array([accounts[u]["group"] for u in users])


def validate_windows(z, ids):
    members = z["member_ids"]
    require(members.shape==(len(ids),5) and np.array_equal(members[:,-1],ids),"Invalid window endpoints")
    for row, endpoint in zip(members, ids):
        prefix = endpoint.rsplit(":",1)[0]+":"
        require(all(item.startswith(prefix) for item in row) and all(row[:-1]<row[1:]),
                "Foreign account or noncausal window")


def choose(y, scores, groups):
    names = sorted(set(groups),key=lambda g:(hashlib.sha256(g.encode()).digest(),g.encode()))
    assignment = {name:i%2 for i,name in enumerate(names)}
    strata = np.array([assignment[g] for g in groups])
    grid = threshold_table(scores,y)
    ok = np.ones(len(grid),dtype=bool)
    cuts = grid.threshold.to_numpy()
    counts = []
    for i in (0,1):
        background = np.sort(scores[(strata==i)&(y==0)])
        require(len(background)>0,"No background in calibration stratum")
        fp = len(background)-background.searchsorted(cuts,side="left")
        budget = len(background)//1000
        ok &= fp<=budget
        counts.append((background,budget))
    def best(rows):
        return float(rows.sort_values(["tp","fp","threshold"],ascending=[False,True,False]).iloc[0].threshold)
    a = best(grid[grid.fp<=int((y==0).sum())//1000])
    b = best(grid[ok])
    audit = [dict(groups=int((len(names)+1-i)//2),background=len(bg),budget=k,
                  fp_A=int((bg>=a).sum()),fp_B=int((bg>=b).sum())) for i,(bg,k) in enumerate(counts)]
    return a,b,audit


def freeze(fold,seed,env,folder):
    key=f"hgb_rolling_seed42_fold{fold}"
    root,proto,processed=env["root"],env["proto"],env["processed"]
    rec=env["runtime"]["controls"][key]
    job=root/"jobs"/(key+"_inner_winner")
    historical=read(check(job/"frozen.json",env["barrier"][key+":inner_winner"]))
    v=historical["variant"]
    require(v==env["plan"]["roles"]["variants"][fold-1],"Unexpected S6 winner")
    candidate,_,outer,_=locations(root,processed,key,proto)
    binding=env["bindings"][key]
    check(root/key/"state.json",rec["files"]["state.json"])
    with inputs(candidate,rec,"train") as z:
        fit_ids=z["item_ids"]
        _,gfit=identities(fit_ids,env["accounts"])
        args=fit_args(v,z,gfit,extra(root/key,rec,"train",v),binding)
        if seed==42:
            path=check(job/"model.joblib",historical["model_sha256"])
            model=joblib.load(path)
        else:
            save(folder/"fit-started.json",dict(seed=seed,fold=fold,variant=v))
            model=train_variant(v,args,{**proto,"models":{**proto["models"],"model_seed":seed}})
            path=folder/"model.joblib"
            joblib.dump(model,path)
        del args
    with inputs(candidate,rec,"validation") as z:
        ids,y=z["item_ids"],z["y"]
        validate_windows(z,ids)
        _,groups=identities(ids,env["accounts"])
        require(set(gfit).isdisjoint(groups),"Fit and calibration share a group")
        sc=model.predict_proba(matrix(v,z["X"],extra(root/key,rec,"validation",v)))[:,1]
    if seed==42:
        with np.load(job/"calibration.npz",allow_pickle=False) as old:
            require(all(np.array_equal(old[k],value) for k,value in
                        (("scores",sc),("y",y),("item_ids",ids))),"Calibration replay mismatch")
    else:
        save(folder/"A-started.json",dict(seed=seed,fold=fold))
    save(folder/"B-started.json",dict(seed=seed,fold=fold))
    a,b,audit=choose(y,sc,groups)
    if seed==42:
        profile=historical["profiles"][PRIMARY_PROFILE]
        require(a==profile["threshold"] and compute_classification_metrics(y,sc>=a,sc)==profile["calibration_metrics"],
                "Historical FP1 mismatch")
    freeze=dict(seed=seed,fold=fold,variant=v,A=a,B=b,strata=audit,operator=">=",
                model_sha256=file_sha256(path),input_seals=rec["roles"],personal_seals=rec["files"],
                fit_order=binding["fit_ids_sha256"],calibration_order=payload_sha256(ids.tolist()),
                calibration={arm:compute_classification_metrics(y,sc>=t,sc) for arm,t in (("A",a),("B",b))})
    save(folder/"frozen.json",freeze)
    return key,model,outer,set(gfit)|set(groups),freeze


def recall_guard(recovered, new_fn, positives):
    require(positives > 0, "Missing positive assessment class")
    return 50*(recovered-new_fn) >= -positives


def assess(job,seed,env,folder,seen):
    key,model,outer,prior,f=job
    fold=f["fold"];rec=env["runtime"]["controls"][key]; v=f["variant"]
    with inputs(outer,rec,"assessment") as z:
        ids,y=z["item_ids"],z["y"]
        validate_windows(z,ids)
        users,groups=identities(ids,env["accounts"])
        require(prior.isdisjoint(groups) and seen.isdisjoint(groups) and len(set(ids))==len(ids),
                "Group/window overlap in assessment")
        seen.update(groups)
        s=model.predict_proba(matrix(v,z["X"],extra(env["root"]/key,rec,"assessment",v)))[:,1]
    if seed==42:
        source=env["root"]/"jobs"/(key+"_inner_winner")/"decisions.npz"
        with np.load(check(source,env["pins"][str(fold)]["HGB S6"])) as old:
            require(all(np.array_equal(old[k],value) for k,value in
                        (("scores",s),("y",y),("item_ids",ids))),"Historical outer replay mismatch")
    a,b=s>=f["A"],s>=f["B"]
    pos=y==1
    budget=int((~pos).sum())//1000
    evidence=env["evidence"]
    attributed=[evidence.get(item.split(":",1)[1],{}).get("scenarios",set()) for item in ids]
    require(np.array_equal(pos,[bool(scenarios) for scenarios in attributed]),"Scenario provenance mismatch")
    result={}
    for name,flags in (("A",a),("B",b)):
        metrics=compute_classification_metrics(y,flags,s)
        if not flags.any():
            metrics["precision"]=None
        (tn,fp),(fn,tp)=metrics["confusion_matrix"]
        result[name]=dict(metrics=metrics,budget=budget,passed=(fp<=budget and tp>=fn),
                fp_per_1000=1000*fp/(tn+fp),affected_accounts=len(set(users[flags&~pos])),
                detected_groups=len(set(groups[flags&pos])),
                scenarios={k:dict(support=int(mask.sum()),tp=int(flags[mask].sum())) for k in ("1","2","3")
                           for mask in [np.array([k in scenarios for scenarios in attributed])]})
    if seed==42:
        hist=env["public"]["outer"][fold-1]
        require(result["A"]["metrics"]["confusion_matrix"]==[[hist["tn"],hist["fp"]],[hist["fn"],hist["tp"]]],
                "Control decision parity failed")
    gained=b&~a; lost=a&~b
    accounts_a=set(users[a&~pos]); accounts_b=set(users[b&~pos])
    pairs=dict(recovered=int((gained&pos).sum()),new_fn=int((lost&pos).sum()),
               removed_fp=int((lost&~pos).sum()),new_fp=int((gained&~pos).sum()),
               relieved_accounts=len(accounts_a-accounts_b),new_accounts=len(accounts_b-accounts_a),
               lost_groups=len(set(groups[a&pos])-set(groups[b&pos])))
    np.savez_compressed(folder/"paired.npz",item_ids=ids,y=y,scores=s,A=a,B=b)
    return dict(**result,paired=pairs,recall_guard=recall_guard(pairs["recovered"],pairs["new_fn"],int(pos.sum())),
                ordered_ids=payload_sha256(ids.tolist()),decisions_sha256=file_sha256(folder/"paired.npz"),
                freeze=f)


def run(processed,plan,usage):
    for path,digest in plan["source_sha256"].items():
        check(ROOT/path,digest)
    configs=ROOT/"configs"
    lock=read(configs/"cert_s6_runtime_v2.json");root=ROOT/"results/experiments"/lock["study_id"]/lock["directory"]
    public=read(ROOT/"docs/s6-factorial-results.json")
    proto=read(configs/"cert_s6_personal_context_v2.json")
    daily=proto["sources"]["daily"]; days=processed/daily["id"]
    manifest=read(check(days/"complete.json",daily["manifest_sha256"]))["files"]
    accounts=read(check(days/"account_split.json",manifest["account_split.json"]))["accounts"]
    env=dict(processed=processed,plan=plan,root=root,runtime=context(root),public=public,proto=proto,
             bindings=read(configs/"cert_s6_fit_bindings_v2.json")["controls"],accounts=accounts,
             barrier=read(check(root/"outer_barrier.json",public["outer_barrier_sha256"])),
             pins=read(configs/"cert_s7_paired_sources_v1.json")["predictions"])
    trials={}
    for seed in (42,7,21):
        stage=OUT/str(seed);stage.mkdir()
        jobs=[]
        for fold in (1,2,3):
            folder=stage/str(fold);folder.mkdir()
            jobs.append(freeze(fold,seed,env,folder))
        save(stage/"barrier.json",{str(i):file_sha256(stage/str(i)/"frozen.json") for i in (1,2,3)})
        if "evidence" not in env:
            env["evidence"]=evidence_index(check(days/"positive_evidence.jsonl",manifest["positive_evidence.jsonl"]))
        seen=set()
        folds=[assess(job,seed,env,stage/str(i),seen) for i,job in enumerate(jobs,1)]
        counts={arm:sum(row[arm]["passed"] for row in folds) for arm in ("A","B")}
        passed=(counts["B"]==3 and counts["B"]>counts["A"] and
                all(row["recall_guard"] and not row["paired"]["lost_groups"] for row in folds))
        trials[str(seed)]=dict(folds=folds,joint_passes=counts,passed=passed,resources=usage())
        save(stage/"result.json",trials[str(seed)])
        print(seed,counts,passed,flush=True)
        if seed==42 and not passed:
            break
    save(OUT/"summary.json",dict(protocol=PIN,trials=trials,resources=usage()))


def main(processed):
    plan=read(check(CONFIG,PIN))["scenarios"]["cert"]
    limits=plan["resources"]
    OUT.parent.mkdir(exist_ok=True,parents=True)
    require(shutil.disk_usage(OUT.parent).free>=limits["additional_ssd_gib"]*2**30,"Insufficient space")
    OUT.mkdir()
    start=time.monotonic()
    def usage():
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(seconds=time.monotonic()-start,peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,
                    ssd_bytes=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()))
    def monitor():
        while True:
            u=usage()
            if (u["seconds"]>60*limits["active_minutes"] or u["peak_rss_bytes"]>2**30*limits["peak_rss_gib"]
                    or u["ssd_bytes"]>2**30*limits["additional_ssd_gib"]):
                save(OUT/"resource-stop.json",u)
                os._exit(2)
            time.sleep(.25)
    save(OUT/"start.json",dict(protocol=PIN,script=file_sha256(Path(__file__)),python=sys.version))
    threading.Thread(target=monitor,daemon=True).start()
    try:
        with threadpool_limits(1):
            run(processed,plan,usage)
    except BaseException as exc:
        save(OUT/"failed.json",dict(error=repr(exc),resources=usage()))
        raise


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed",type=Path)
    main(parser.parse_args().processed)
