"""Replay registered development alternatives. No fits, calibration or test arrays."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT/"src"))
from tools.cicids2017_day_transition import scores as day_scores
from cicids2017_comparison import folder, predict
from cicids2017_control import batched_score, load_role, state_for
from experiment_tracking import payload_sha256
from frozen_runtime import load_saved_inputs
from ids2018_development import scores
from inference import load_frozen_run
from run_cert_s6 import check, context, extra, inputs, locations, matrix, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_weights(path, digest):
    return joblib.load(check(path, digest))


def window_contract(members, expected, other_days):
    require(np.array_equal(members, expected), "Window membership or order differs")
    require(other_days.isdisjoint(members.ravel()), "Window crosses data roles")


def receipt(scenario, model, profile, threshold, actual, reference, flags, direction, **metadata):
    require(np.isfinite(threshold) and np.isfinite(actual).all() and
            np.array_equal(actual, reference), "Frozen score mismatch")
    decisions = actual >= threshold
    require(np.array_equal(decisions, flags), "Frozen decision mismatch")
    return dict(scenario=scenario, model=model, profile=profile, threshold=float(threshold),
                operator=">=", direction=direction, rows=len(actual), alerts=int(decisions.sum()),
                ties=int((actual == threshold).sum()), **metadata)


def network(data):
    ref = PROJECT/"results"
    old = data/"cicids2017/processed/s8-v1"
    study = read(ref/"cicids2017_s8_comparison_v1/results.json")
    prep = old/"preparation"
    check(prep/"complete.json",study["preparation_sha256"])
    cfg,state = state_for(prep)
    require(cfg["scenario"]=="cicids2017","Wrong scenario")
    x,y,ids,_ = load_role(prep,"validation",state)
    output = []
    for job, spec in study["validation"].items():
        name = job.rstrip("0123456789")
        run = folder(old,name,int(job[len(name):]))
        files = read(check(run/"complete.json",spec["seal_sha256"]))["files"]
        weights = load_weights(run/"model.joblib",files["model.joblib"])
        t = spec["threshold"]
        require(read(check(run/"validation.json",files["validation.json"]))["threshold"] == t, "Threshold")
        actual = batched_score(weights,x) if name=="rf" else predict(weights,name,x)
        with np.load(check(run/"validation_predictions.npz",files["validation_predictions.npz"])) as z:
            require(np.array_equal(ids,z["ids"]) and np.array_equal(y,z["y"]), "2017 object order")
            output.append(receipt("cicids2017",job,"legacy_f1",t,actual,z["scores"],z["prediction"],
                                  "negative score_samples" if name=="if" else "P(attack)",
                                  weights=files["model.joblib"],schema=payload_sha256(state["inputs"]["feature_names"])))
    transition = read(ref/"cicids2017_day_transition_v1/summary.json")
    check(prep/"complete.json",transition["preparation_seal_sha256"])
    check(PROJECT/"configs/cicids2017_day_transition_v1.json",transition["protocol_sha256"])
    day_run = old.parent/"day-transition-v1"
    for name, spec in transition["models"].items():
        t = spec["threshold"]
        frozen = read(day_run/(name+"-freeze.json"))
        require(frozen["threshold"]==t and frozen["operator"]==spec["operator"]==">=", "Day profile")
        actual = day_scores(load_weights(day_run/(name+".joblib"),spec["model_sha256"]),x)
        reference = np.load(day_run/(name+"-thursday.npy"))
        flags = reference >= t
        require(np.bincount(2*y.astype(int)+flags,minlength=4).reshape(2,2).tolist()
                == spec["assessment"]["metrics"]["confusion_matrix"],"Day transition decisions")
        output.append(receipt("cicids2017",name,"wednesday_fp1",t,actual,reference,flags,"P(attack)",
                              weights=spec["model_sha256"],schema=payload_sha256(state["inputs"]["feature_names"])))
    stage = ref/"cse_cic_ids2018_development_v1"
    frozen = read(stage/"freeze.json")
    new = data/"cse-cic-ids2018/s8-6-v1-prepared"
    prepared = read(check(new/"preparation.json",frozen["preparation_sha256"]))
    mapping = read(PROJECT/"configs/cse_cic_ids2018_intake_v1.json")["candidate_feature_mapping_2017_to_2018"]
    require(list(mapping.values()) == frozen["features"] == prepared["features"], "2018 feature order")
    seals = read(stage/"verified.json")["seals"]
    x = np.memmap(check(new/"validation/X.bin",seals["validation/X.bin"]),dtype="<f4",mode="r").reshape(-1,76)
    meta = pd.read_csv(check(new/"validation/membership.csv",seals["validation/membership.csv"]))
    require(len(meta)==len(x) and not meta.duplicated(["day","row"]).any(), "2018 membership")
    y = meta.family.ne("Benign").to_numpy()
    run = new/"development"
    for name,spec in read(stage/"results.json")["results"].items():
        require(read(run/(name+"-result.json"))==spec,"Wrong 2018 result")
        model = load_weights(run/(name+".joblib"),spec["model_sha256"])
        actual = scores(model,x,name,8192)
        reference = np.load(check(run/(name+"-scores.npy"),spec["scores_sha256"]))
        t = spec["threshold"]
        flags = reference >= t
        counts = np.bincount(2*y.astype(int)+flags,minlength=4).reshape(2,2)
        require(counts.tolist()==spec["metrics"]["confusion_matrix"], "2018 threshold decisions")
        output.append(receipt("cse_cic_ids2018",name,"legacy_f1",t,actual,reference,flags,"P(attack)",
                              weights=spec["model_sha256"],schema=payload_sha256(frozen["features"])))
    return output


def cert(data):
    processed = data/"cert_r4_2/processed"
    registry = read(PROJECT/"configs/cert_s4_control_bindings_v1.json")
    output = []
    for fold in (1,2,3):
        rows = [r for r in registry["runs"] if r["fold"]==fold and r["seed"]==42
                and r["policy"]=="file_usb_rolling_v4"]
        require(len(rows)==7 and len({r["preparation"] for r in rows})==1, "CERT alternative coverage")
        prep = registry["preparations"][rows[0]["preparation"]]
        directory = processed/prep["path"]
        def days(role, columns):
            filename = role+".csv"
            return pd.read_csv(check(directory/filename,prep["files"][filename]),usecols=columns)
        other = set(days("train",["event_id"]).event_id) | set(days("validation",["event_id"]).event_id)
        assessment = days("assessment",["event_id","user_id","timestamp"]).sort_values(["user_id","timestamp"])
        windows = np.concatenate([np.lib.stride_tricks.sliding_window_view(group.event_id.to_numpy(),5)
                                  for _,group in assessment.groupby("user_id") if len(group)>=5])
        for row in rows:
            binding = row["operating_bundle"] or row["trained"]
            for profile, spec in row["profiles"].items():
                run = load_frozen_run(processed/binding["path"],profile=profile,
                                      expected_manifest_sha256=binding["manifest_sha256"])
                s = run.spec
                model = "lstm_autoencoder" if row["method"]=="lstm_endpoint" else row["method"]
                kind = "sequence" if model=="lstm_autoencoder" else "tabular"
                schema = payload_sha256(list(s.feature_columns))
                require(s.scenario=="cert_r4_2" and s.model==model and s.profile==profile
                        and s.feature_policy==prep["feature_policy"] and s.score_policy==row["score_policy"]
                        and s.score_direction==row["score_direction"] and s.decision_operator==row["operator"]==">="
                        and s.threshold==spec["threshold"] and schema==prep[kind+"_feature_order_sha256"],
                        "CERT frozen contract mismatch")
                saved = load_saved_inputs(run,processed/row["assessment"]["path"],"assessment",
                                          row["assessment"]["manifest_sha256"])
                window_contract(saved.batch.member_ids,windows,other)
                actual = run.score(saved.batch)
                require(np.array_equal(run.predict(saved.batch),saved.decisions),"CERT predict mismatch")
                weight = "model.pt" if kind=="sequence" else "model.joblib"
                output.append(receipt(s.scenario,row["method"],profile,s.threshold,actual,saved.scores,
                                      saved.decisions,s.score_policy,fold=fold,schema=schema,
                                      weights=run.artifact_hashes[weight],bundle=binding["manifest_sha256"]))
                print(fold,row["job_id"],profile,flush=True)
    return output


def personal(data):
    """S6 job format uses the registered feature builder and sklearn classifier."""
    lock = read(PROJECT/"configs/cert_s6_runtime_v2.json")
    root = PROJECT/"results/experiments"/lock["study_id"]/lock["directory"]
    runtime = context(root)
    protocol = read(PROJECT/"configs/cert_s6_personal_context_v2.json")
    pins = read(PROJECT/"configs/cert_s7_paired_sources_v1.json")
    public = read(PROJECT/"docs/s6-factorial-results.json")
    hbar = read(check(root/"outer_barrier.json",public["outer_barrier_sha256"]))
    rf = PROJECT/"results/experiments"/read(PROJECT/"configs/cert_rf_personal_runtime_v1.json")["study"]
    rbar = read(check(rf/"outer_barrier.json",pins["rf_barrier_sha256"]))
    output = []
    for fold in (1,2,3):
        key = f"hgb_rolling_seed42_fold{fold}"
        rec = runtime["controls"][key]
        assessment = locations(root,data/"cert_r4_2/processed",key,protocol)[2]
        for name, variant in [("HGB S6",None),("RF A","Q0"),("RF B","Q1")]:
            if name=="HGB S6":
                folder = root/"jobs"/(key+"_inner_winner")
                digest = hbar[key+":inner_winner"]
                frozen = read(check(folder/"frozen.json",digest))
                weight, path = frozen["model_sha256"], folder/"model.joblib"
                variant = frozen["variant"]
                profiles = frozen["profiles"]
                result = read(folder/"result.json")["profiles"]
                require(variant==public["outer"][fold-1]["variant"],"S6 variant")
            else:
                slot = key+"_"+name[-1]
                folder = rf/"jobs"/slot
                digest = rbar[slot]
                frozen = read(check(folder/"frozen.json",digest))
                weight, path = frozen["digest"],Path(frozen["path"])
                profiles = {"fp1_per_1000":frozen["profile"]}
                result = {"fp1_per_1000":read(folder/"result.json")}
            with inputs(assessment,rec,"assessment") as z, np.load(check(folder/"decisions.npz",
                    pins["predictions"][str(fold)][name])) as reference:
                require(np.array_equal(reference["item_ids"],z["item_ids"]) and np.array_equal(reference["y"],z["y"]),
                        "Personal assessment membership")
                x = matrix(variant,z["X"],extra(root/key,rec,"assessment",variant))
                actual = load_weights(path,weight).predict_proba(x)[:,1]
                for profile, spec in profiles.items():
                    t = spec["threshold"]
                    flags = reference["scores"] >= t
                    require(np.bincount(2*z["y"].astype(int)+flags,minlength=4).reshape(2,2).tolist()
                            == result[profile]["confusion_matrix"],"Personal decision mismatch")
                    output.append(receipt("cert_r4_2",name,profile,t,actual,reference["scores"],flags,
                                          "P(attack)",fold=fold,variant=variant,columns=x.shape[1],
                                          weights=weight,bundle=digest))
    return output


def internal(data):
    """Replay the retained IF selection runs and LSTM calibration ablation at their original roles."""
    experiments = PROJECT/"results/experiments"
    lock = read(PROJECT/"configs/cert_if_personal_runtime_v1.json")
    root = experiments/lock["study"]
    controls = read(check(root/"plan.json",lock["plan_sha256"]))["controls"]
    cache_lock = read(PROJECT/"configs/cert_s6_runtime_v2.json")
    cache = experiments/cache_lock["study_id"]/cache_lock["directory"]
    runtime = context(cache)
    output = []
    for key, entry in controls.items():
        if not entry["rotation"]:
            continue
        rec = runtime["controls"][key]
        for variant, policy in (("A","Q0"),("B","Q1")):
            folder = root/"jobs"/(key+"_"+variant)
            frozen = read(folder/"frozen.json")
            model = load_weights(folder/"model.joblib",frozen["sha256"])
            with inputs(Path(entry["assessment"]),rec,"assessment") as z, np.load(folder/"decisions.npz") as old:
                x = matrix(policy,z["X"],extra(cache/key,rec,"assessment",policy))
                require(np.array_equal(z["item_ids"],old["item_ids"]) and np.array_equal(z["y"],old["y"]),
                        "IF selection order")
                output.append(receipt("cert_r4_2","IF "+variant,"fp1_per_1000",frozen["profile"]["threshold"],
                                      -model.score_samples(x),old["scores"],old["flags"],"negative score_samples",
                                      fold=entry["fold"],rotation=entry["rotation"],weights=frozen["sha256"],
                                      columns=x.shape[1],role="selection"))
    plan = read(PROJECT/"configs/cert_s6_lstm_score_protocol_v2.json")
    archived = experiments/"s6_lstm_score_run_v2/run"
    for entry in plan["bindings"]:
        fold = entry["fold"]
        run = load_frozen_run(PROJECT/entry["bundle"],profile="fp1_per_1000",
                              expected_manifest_sha256=entry["manifest_sha256"])
        saved = load_saved_inputs(run)
        mask = np.isin(run.spec.feature_columns,plan["scores"]["excluded_from_B_only"])
        require((len(mask),int(mask.sum()),run.spec.sequence_length)==(75,5,5), "LSTM channel schema")
        reconstructed = torch.from_numpy(run.reconstruct(saved.batch))
        errors = (reconstructed[:,-1] - torch.from_numpy(saved.batch.X[:,-1])).square()
        report = read(archived/f"fold{fold}_metrics.json")
        with np.load(archived/f"fold{fold}.npz") as old:
            require(np.array_equal(old["item_ids"],saved.batch.item_ids) and np.array_equal(old["y"],saved.labels),
                    "LSTM calibration order")
            for variant in ("A","B"):
                t = report[variant]["threshold"]
                if variant=="A":
                    actual = errors.mean(dim=1).numpy()
                    require(t==run.spec.threshold and np.array_equal(actual,saved.scores), "LSTM historical FP1")
                    expected = saved.decisions
                else:
                    actual = errors[:,~mask].mean(dim=1).numpy().astype(np.float64)
                    require(t==read(archived/f"fold{fold}_threshold.json")["threshold"],"LSTM B threshold")
                    expected = old["B"].astype(np.float64) >= t
                require(np.bincount(2*saved.labels.astype(int)+expected,minlength=4).reshape(2,2).tolist()
                        == report[variant]["metrics"]["confusion_matrix"], "LSTM archived decisions")
                output.append(receipt("cert_r4_2","LSTM "+variant,"fp1_per_1000",t,actual,old[variant],
                                      expected,"endpoint MSE",fold=fold,role="calibration",
                                      comparison_dtype=str(actual.dtype),weights=entry["files"]["model.pt"]))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope",choices=["cert","network","personal","internal"])
    parser.add_argument("data_root",type=Path)
    parser.add_argument("new_json",type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        rows = {"cert":cert,"network":network,"personal":personal,"internal":internal}[args.scope](args.data_root)
    with args.new_json.open("x") as stream:
        json.dump(rows,stream,indent=2)
        stream.write("\n")
