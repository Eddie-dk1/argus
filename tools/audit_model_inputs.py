"""Audit saved model inputs and role boundaries without loading estimators or outcomes."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from check_input_overlap import intersections, row_hashes
from cert_s6_worker import COLUMNS, matrix
from datasets.cert_days import FEATURES
from datasets.cert_experiments import HISTORY_COLUMNS
from datasets.cert_file_usb import COLUMNS as USB_COLUMNS
from cicids2017_preparation import MEMBERSHIP
from run_cert_s6 import check, context, extra, inputs, locations, read


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rates(x):
    # Four algebraic identities on all positive-duration train flows, in stored precision.
    failures = np.zeros(4, dtype=np.int64)
    total = 0
    max_relative_bytes_error = 0.0
    for offset in range(0, len(x), 32768):
        part = x[offset:offset+32768]
        part = part[part[:, 0] > 0].astype("float64")
        duration = part[:, 0] / 1e6
        total += len(part)
        for i, (count, pos) in enumerate([(part[:, 3]+part[:, 4], 13),
                                          (part[:, 1]+part[:, 2], 14),
                                          (part[:, 1], 35), (part[:, 2], 36)]):
            expected = count/duration
            failures[i] += np.count_nonzero(~np.isclose(part[:, pos], expected, rtol=1e-5, atol=1e-5))
            if i == 0 and np.any(expected > 0):
                ok = expected > 0
                max_relative_bytes_error = max(max_relative_bytes_error,
                                               float(np.max(abs(part[ok,pos]/expected[ok] - 1))))
    return dict(positive_duration_rows=total, mismatches=failures.tolist(),
                max_relative_bytes_error=max_relative_bytes_error)


def network(data):
    ref = PROJECT / "results"
    old = ref / "cicids2017_s8_control_v1"
    new = ref / "cse_cic_ids2018_development_v1"
    state = read(old / "preparation.json")
    cfg = read(PROJECT / "configs/cse_cic_ids2018_intake_v1.json")
    mapping = cfg["candidate_feature_mapping_2017_to_2018"]
    manifest = read(ref / "cse_cic_ids2018_intake_v1/manifest.json")
    names = state["inputs"]["feature_names"]
    require(list(mapping) == names and list(mapping.values()) == read(new / "preparation.json")["features"]
            and len(set(mapping.values())) == len(names) == 76, "Feature mapping/order")
    raw = read(ref / "cicids2017_intake_v1/manifest.json")["columns_in_order"]
    require([raw[i-1].strip() for i in state["inputs"]["positions"]] == names, "2017 input positions")
    excluded = {"label", "timestamp", "src port", "dst port", "destination port", "protocol",
                "source ip", "destination ip", "src ip", "dst ip", "flow id"}
    require(not excluded.intersection(s.lower() for s in [*names, *mapping.values()]), "Provenance input")
    for file in manifest["files"]:
        require(all(file["header"].count(n) == 1 for n in mapping.values()), "2018 source schema")
    egress = [("Flow Bytes/s","Flow Byts/s"),("Flow Packets/s","Flow Pkts/s"),
              ("Fwd Packets/s","Fwd Pkts/s"),("Bwd Packets/s","Bwd Pkts/s")]
    require([tuple(list(mapping.items())[i]) for i in (13,14,35,36)] == egress, "Rate columns")
    output = {}
    old_prep = data / "cicids2017/processed/s8-v1/preparation"
    new_prep = data / "cse-cic-ids2018/s8-6-v1-prepared"
    for dataset, prep, seals in [
        ("2017", old_prep, read(old / "preparation-files.json")["files"]),
        ("2018", new_prep, read(new / "verified.json")["seals"])]:
        hashes, sizes = {}, {}
        details = {}
        for role in ("train", "validation", "test"):
            name = f"{role}/X.bin"
            x = np.memmap(check(prep/name, seals[name]), dtype="<f4", mode="r").reshape(-1,76)
            hashes[role] = row_hashes(x)
            sizes[role] = [len(x), len(hashes[role])]
            if dataset == "2018" and role == "test":
                pin = read(ref/"cse_cic_ids2018_final_v1/test-opened.json")["sealed"]["paired.npy"]
                mask = np.load(check(new_prep.parent/"s8-7-final-v1/paired.npy", pin))
                repeated = np.fromiter((hashlib.sha256(row).digest() in old_keys for row in x),
                                       dtype=bool, count=len(x))
                require(mask.dtype == bool and mask.shape == repeated.shape, "Transfer mask alignment")
                details["transfer"] = dict(shared_rows=int(repeated.sum()), paired_rows=int(mask.sum()),
                                           shared_paired_rows=int((repeated & mask).sum()))
            if role != "train":
                continue
            details["rate_check"] = rates(x)
            details["train_ranges"] = {n:[float(lo), float(hi)] for n,lo,hi in
                                       zip(mapping if dataset=="2017" else mapping.values(),
                                           x.min(axis=0),x.max(axis=0),strict=True)}
            if dataset == "2018":
                digest = read(new / "results.json")["sample_sha256"]
                idx = np.load(check(prep/"development/train_indices.npy", digest))
                hashes["fit_sample"] = row_hashes(x[idx])
                sizes["fit_sample"] = [len(idx), len(hashes["fit_sample"])]
            else:
                path = "train/membership.bin"
                records = np.fromfile(check(prep/path, seals[path]), dtype=MEMBERSHIP)
                kept = records[records["status"] == 0]
                fit = kept["member"] < 2
                cal = (kept["member"] == 2) & ~np.isin(kept["group"], kept["group"][fit])
                fit_keys, cal_keys = row_hashes(x[fit]), row_hashes(x[cal])
                details["day_transition"] = dict(fit=len(fit_keys), calibration=len(cal_keys),
                                                     fit_calibration_shared=len(fit_keys & cal_keys))
        if dataset == "2017":
            old_keys = set.union(*hashes.values())
            details["day_transition"].update(fit_thursday_shared=len(fit_keys & hashes["validation"]),
                                              calibration_thursday_shared=len(cal_keys & hashes["validation"]))
        pairs = intersections(hashes)
        pairs.pop("train/fit_sample", None)  # Intentional subset of train.
        output[dataset] = dict(rows_distinct=sizes, shared=pairs, **details)
    return output


def cert(data):
    lock = read(PROJECT/"configs/cert_s6_runtime_v2.json")
    root = PROJECT/"results/experiments"/lock["study_id"]/lock["directory"]
    runtime = context(root)
    protocol = read(PROJECT/"configs/cert_s6_personal_context_v2.json")
    processed = data/"cert_r4_2/processed"
    daily = processed/protocol["sources"]["daily"]["id"]
    seals = read(check(daily/"complete.json", protocol["sources"]["daily"]["manifest_sha256"]))["files"]
    split = read(check(daily/"account_split.json", seals["account_split.json"]))
    accounts = split["accounts"]
    incident_groups = {}
    with check(daily/"positive_evidence.jsonl", seals["positive_evidence.jsonl"]).open() as stream:
        for line in stream:
            event = json.loads(line)
            owner = accounts[event["day_key"].split(":")[0]]
            for attr in event["attributions"]:
                incident = attr["incident_id"]
                require(accounts[attr["incident_user"]] == owner and owner["split"] == split["incidents"][incident]
                        and incident_groups.setdefault(incident, owner["group"]) == owner["group"],
                        "Incident spans groups or primary roles")
    require(incident_groups.keys() == split["incidents"].keys(), "Missing observable incident evidence")
    group_roles = {}
    for account in accounts.values():
        require(group_roles.setdefault(account["group"], account["split"]) == account["split"],
                "Primary group crosses splits")
    daily_ids = pd.concat([c.loc[c.split == "train", ["item_id", "account_id", "date"]]
                           for c in pd.read_csv(check(daily/"account_days.csv", seals["account_days.csv"]),
                                                usecols=["split","item_id","account_id","date"], chunksize=50000)])
    ordered = daily_ids.sort_values(["account_id","date"])
    require(ordered.item_id.is_unique and not ordered.duplicated(["account_id","date"]).any(), "Day identity")
    blocks = {a:g.item_id.to_numpy(dtype="S") for a,g in ordered.groupby("account_id")}
    base_names = []
    for name in FEATURES:
        base_names.extend([name+"_sin", name+"_cos"] if name in ("first_second","last_second") else [name])
    schema = base_names + HISTORY_COLUMNS + USB_COLUMNS
    reference = read(PROJECT/protocol["fit_population"]["reference"]["path"])["controls"]
    cycle = PROJECT/"results/experiments"/protocol["fit_population"]["s4_study"]/"cycles/A"
    cycle_files = read(check(cycle/"complete.json",protocol["fit_population"]["cycle_a_manifest_sha256"]))["files"]
    inner = read(check(cycle/"summary.json",cycle_files["summary.json"]))["results"]
    preparations = {r["job"]["job_id"]:Path(r["preparation"]) for r in inner}
    spec = protocol["sources"]["control_bindings"]
    controls = read(check(PROJECT/spec["path"],spec["sha256"]))["runs"]
    preparations.update({r["job_id"]:processed/r["preparation"] for r in controls
                         if r["series"] == "operating_points"})
    results = {}
    outer_groups = set()
    for key, record in runtime["controls"].items():
        candidate, _, assessment, _ = locations(root, processed, key, protocol)
        binding = reference[key]
        prep = preparations[key]
        prep_seals = read(check(prep/"complete.json", binding["preparation_sha256"]))["files"]
        require(read(check(prep/"contract.json", prep_seals["contract.json"]))["tabular_columns"] == schema
                and len(set(schema+COLUMNS)) == 102, "CERT feature allowlist")
        role_groups, by_version, counts = {}, {75:{},102:{}, "75_f32":{}, "102_f32":{}}, {}
        for role in ("train","validation","assessment"):
            cache = root/key
            name = role+"_history.npz"
            with np.load(check(cache/name,record["files"][name])) as h:
                ids = h["item_ids"]
                users = np.array([s.decode().split(":")[1] for s in ids])
                distinct = np.unique(users)
                require(all(accounts[a]["split"] == "train" for a in distinct), "Non-development account")
                role_groups[role] = {accounts[a]["group"] for a in distinct}
                expected = np.concatenate([blocks[a] for a in distinct])
                require(np.array_equal(ids, expected), "Account chronology or role membership")
                positions = pd.Series(np.arange(len(users))).groupby(users).cumcount().to_numpy()
                ends = np.flatnonzero(positions >= 4)
                for width in (7,30):
                    starts = h[f"start{width}"]
                    for rows in pd.Series(users).groupby(users).indices.values():
                        dates = np.array([s.decode().rsplit(":",1)[1] for s in ids[rows]], dtype="datetime64[D]")
                        require(np.array_equal(starts[rows], rows[0]+dates.searchsorted(dates-np.timedelta64(width,"D"))),
                                "History includes unavailable days")
            with inputs(assessment if role=="assessment" else candidate,record,role) as z:
                at = np.arange(len(ids)) if role=="train" else ends
                require(np.array_equal(z["item_ids"].astype("S"),ids[at]), "Endpoint mismatch")
                if role!="train":
                    require(np.array_equal(z["member_ids"].astype("S"),ids[ends[:,None]+np.arange(-4,1)]),
                            "Incorrect window")
                x = z["X"]
                personal = matrix("Q1",x,extra(cache,record,role,"Q1"))
                for width, values in ((75,x),(102,personal)):
                    by_version[width][role] = row_hashes(values)
                    by_version[f"{width}_f32"][role] = row_hashes(values.astype("<f4"))
                counts[role] = dict(days=len(ids), inputs=len(x), accounts=len(distinct),groups=len(role_groups[role]))
        require(not any(intersections(role_groups).values()), "Account group crosses roles")
        if "_inner" not in key:
            require(outer_groups.isdisjoint(role_groups["assessment"]), "Group in two outer assessments")
            outer_groups.update(role_groups["assessment"])
        results[key] = dict(counts=counts, shared={n:intersections(parts) for n,parts in by_version.items()})
    require(outer_groups == {a["group"] for a in accounts.values() if a["split"] == "train"},
            "Incomplete outer group coverage")
    return dict(incidents_checked=len(incident_groups), primary_groups_checked=len(group_roles),
                unique_outer_assessment_groups=len(outer_groups), roles=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["cert","network"])
    parser.add_argument("data_root", type=Path)
    parser.add_argument("new_json", type=Path)
    args = parser.parse_args()
    report = (cert if args.scope=="cert" else network)(args.data_root)
    with args.new_json.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if args.scope == "cert":
        failed = any(any(pairs.values()) for item in report["roles"].values() for pairs in item["shared"].values())
    else:
        failed = (any(any(item["shared"].values()) for item in report.values())
                  or any(v for k,v in report["2017"]["day_transition"].items() if k.endswith("_shared"))
                  or report["2018"]["transfer"]["shared_paired_rows"] > 0)
    raise SystemExit(int(failed))
