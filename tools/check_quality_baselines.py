"""Read-only replay of the three selected development baselines on sealed inputs."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ids2018_development import scores
from run_cert_s6 import PROJECT, check, context, extra, inputs, locations, matrix, read


def replay(path, features, name, reference):
    result = scores(joblib.load(path), features, name, 8192)
    if not np.array_equal(result, reference):
        raise ValueError(f"Frozen scores changed: {path}")
    return len(result)


def cert(data):
    lock = read(PROJECT/"configs/cert_s6_runtime_v2.json")
    root = PROJECT/"results/experiments"/lock["study_id"]/lock["directory"]
    runtime = context(root)
    protocol = read(PROJECT/"configs/cert_s6_personal_context_v2.json")
    pins = read(PROJECT/"configs/cert_s7_paired_sources_v1.json")["predictions"]
    public = read(PROJECT/"docs/s6-factorial-results.json")
    barrier = read(check(root/"outer_barrier.json",public["outer_barrier_sha256"]))
    for fold in range(1,4):
        key = f"hgb_rolling_seed42_fold{fold}"
        job = root/"jobs"/(key+"_inner_winner")
        frozen = read(check(job/"frozen.json",barrier[key+":inner_winner"]))
        record = runtime["controls"][key]
        assessment = locations(root,data/"cert_r4_2/processed",key,protocol)[2]
        with inputs(assessment,record,"assessment") as z, np.load(check(job/"decisions.npz",pins[str(fold)]["HGB S6"])) as prior:
            if not np.array_equal(z["item_ids"],prior["item_ids"]):
                raise ValueError("CERT row order changed")
            v = frozen["variant"]
            x = matrix(v,z["X"],extra(root/key,record,"assessment",v))
            n = replay(check(job/"model.joblib",frozen["model_sha256"]),x,"hist_gradient_boosting",prior["scores"])
            print(f"CERT fold {fold}: {n} matching scores")


def network(data):
    old = data/"cicids2017/processed/s8-v1"
    spec = read(PROJECT/"results/cicids2017_s8_comparison_v1/results.json")["freeze"]
    primary, = [r for r in spec["runs"] if r["seed"]==42]
    bundle = old/"comparison/hgb42"
    files = read(check(bundle/"complete.json",primary["seal"]))["files"]
    prep = old/"preparation"
    seals = read(check(prep/"complete.json",spec["preparation"]))["files"]
    x = np.memmap(check(prep/"validation/X.bin",seals["validation/X.bin"]),dtype="<f4",mode="r").reshape(-1,76)
    with np.load(check(bundle/"validation_predictions.npz",files["validation_predictions.npz"])) as prior:
        n = replay(check(bundle/"model.joblib",files["model.joblib"]),x,"hist_gradient_boosting",prior["scores"])
        if not np.array_equal(prior["scores"]>=primary["threshold"],prior["prediction"]):
            raise ValueError("CICIDS2017 decisions changed")
        print(f"CICIDS2017: {n} matching scores")
    ref = PROJECT/"results/cse_cic_ids2018_development_v1"
    native = read(ref/"freeze.json")
    folder = data/"cse-cic-ids2018/s8-6-v1-prepared"
    from experiment_tracking import file_sha256
    check(folder/"development/freeze.json",file_sha256(ref/"freeze.json"))
    seals = read(ref/"verified.json")["seals"]
    x = np.memmap(check(folder/"validation/X.bin",seals["validation/X.bin"]),dtype="<f4",mode="r").reshape(-1,len(native["features"]))
    run = folder/"development"
    name = native["model"]
    n = replay(check(run/(name+".joblib"),native["model_sha256"]),x,name,
               np.load(check(run/(name+"-scores.npy"),native["validation_scores_sha256"])))
    print(f"CSE-CIC-IDS2018: {n} matching scores")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root",type=Path)
    data = parser.parse_args().data_root
    with threadpool_limits(limits=1):
        cert(data)
        network(data)
