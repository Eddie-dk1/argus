"""Use frozen CERT development decisions to compare mixed groups under profile B."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_cert_s6_scenario3 import (
    ROOT, STUDY, archive, assessment_evidence, assessment_history, checked,
    identities, ordered_digest, read, require,
)


def frozen_endpoints(processed, *, daytime_device=False):
    registration = ROOT / "configs/plan_fix_first_series_v1.json"
    published = read(ROOT / "results/cert_stratified_threshold_v1/summary.json")
    sources = read(checked(registration, published["protocol"]))["scenarios"]["cert"]["source_sha256"]
    locked = {name: read(checked(ROOT / name, sources[name])) for name in (
        "configs/cert_s6_personal_context_v2.json", "configs/cert_s6_runtime_v2.json",
        "configs/cert_s6_fit_bindings_v2.json", "configs/cert_s7_paired_sources_v1.json",
    )}
    protocol = locked["configs/cert_s6_personal_context_v2.json"]
    control = protocol["sources"]["control_bindings"]
    bindings = read(checked(ROOT / control["path"], control["sha256"]))
    lock = locked["configs/cert_s6_runtime_v2.json"]
    cache = ROOT / "results/experiments" / lock["study_id"] / lock["directory"]
    runtime = read(checked(cache / "runtime.json", lock["runtime_sha256"]))["controls"]
    fit_bindings = locked["configs/cert_s6_fit_bindings_v2.json"]["controls"]
    old_pins = locked["configs/cert_s7_paired_sources_v1.json"]["predictions"]
    daily = processed / bindings["daily"]["path"]
    daily_files = read(checked(daily / "complete.json", bindings["daily"]["manifest_sha256"]))["files"]
    accounts = read(checked(daily / "account_split.json", daily_files["account_split.json"]))["accounts"]
    evidence_file = checked(daily / "positive_evidence.jsonl", daily_files["positive_evidence.jsonl"])
    barrier = read(STUDY / "barrier.json")
    frames, checks, prior_assessment_groups = [], [], set()
    for fold, (entry, variant) in enumerate(zip(published["trials"]["42"]["folds"],
                                                 ("Q1", "Q3", "Q1"), strict=True), 1):
        key = f"hgb_rolling_seed42_fold{fold}"
        folder = STUDY / str(fold)
        freeze = read(checked(folder / "frozen.json", barrier[str(fold)]))
        require(freeze == entry["freeze"] and (freeze["seed"], freeze["fold"], freeze["variant"],
                                              freeze["operator"]) == (42, fold, variant, ">="),
                f"Wrong profile freeze for fold {fold}")
        require(freeze["input_seals"] == runtime[key]["roles"] and
                freeze["personal_seals"] == runtime[key]["files"], f"Wrong role seals for fold {fold}")
        ids, y, scores, alarms = archive(checked(folder / "paired.npz", entry["decisions_sha256"]),
                                        ("item_ids", "y", "scores", "B"))
        require(ids.shape == y.shape == scores.shape == alarms.shape and
                ordered_digest(ids) == entry["ordered_ids"] and len(np.unique(ids)) == len(ids),
                f"Assessment order differs for fold {fold}")
        require(scores.dtype == np.dtype("<f8") and y.dtype == np.dtype("<i8") and
                alarms.dtype == np.dtype("?") and set(np.unique(y)) == {0, 1} and
                np.isfinite(scores).all() and np.array_equal(alarms, scores >= freeze["B"]),
                f"Frozen decisions differ for fold {fold}")
        historic = cache / "jobs" / (key + "_inner_winner")
        old = archive(checked(historic / "decisions.npz", old_pins[str(fold)]["HGB S6"]),
                      ("item_ids", "y", "scores"))
        require(all(np.array_equal(a, b) for a, b in zip(old, (ids, y, scores))),
                f"Saved S6 scores differ in fold {fold}")
        cal_ids, = archive(historic / "calibration.npz", ("item_ids",))
        fit_ids, = archive(checked(cache / key / "train_history.npz",
                                   freeze["personal_seals"]["train_history.npz"]), ("item_ids",))
        fit_ids = fit_ids.astype(str)
        role_ids = {"train": fit_ids, "validation": cal_ids, "assessment": ids}
        require(all(len(value) == freeze["input_seals"][role]["matrix_rows"]
                    for role, value in role_ids.items()) and
                ordered_digest(fit_ids) == freeze["fit_order"] and
                ordered_digest(cal_ids) == freeze["calibration_order"], f"Role order differs in fold {fold}")
        fit_groups, cal_groups, groups = [identities(value, accounts)[1] for value in role_ids.values()]
        role_groups = [set(fit_groups), set(cal_groups), set(groups)]
        require(not any(a & b for i, a in enumerate(role_groups) for b in role_groups[:i]) and
                not prior_assessment_groups & role_groups[-1], f"Connected groups cross roles in fold {fold}")
        prior_assessment_groups.update(role_groups[-1])

        binding, = [r for r in bindings["runs"] if r["job_id"] == key and r["series"] == "operating_points"]
        ass = binding["assessment"]
        ass_dir = processed / ass["path"]
        seal = read(checked(ass_dir / "complete.json", ass["manifest_sha256"]))["files"]
        expected = freeze["input_seals"]["assessment"]["input_sha256"]
        require(seal["assessment_inputs.npz"] == ass["files"]["assessment_inputs.npz"] == expected,
                f"Assessment matrix seal differs in fold {fold}")
        base_ids, labels, members = archive(checked(ass_dir / "assessment_inputs.npz", expected),
                                            ("item_ids", "y", "member_ids"))
        n7, n30, _, personal_cols, expected_members = assessment_history(cache / key, freeze, ids, accounts)
        require(np.array_equal(base_ids, ids) and np.array_equal(labels, y) and
                np.array_equal(members, expected_members), f"Canonical endpoints differ in fold {fold}")
        prep = processed / binding["preparation"]
        prep_seal = read(checked(prep / "complete.json", fit_bindings[key]["preparation_sha256"]))["files"]
        base_cols = read(checked(prep / "contract.json", prep_seal["contract.json"]))["tabular_columns"]
        forbidden = {"label", "y", "y_true", "target", "is_anomaly", "anomaly", "item_id",
                     "event_id", "account_id", "group", "split", "scenario", "day_key"}
        require(len(base_cols) == 75 and len(personal_cols) == 27 and
                len(set(base_cols + personal_cols)) == 102 and
                not forbidden.intersection(col.lower() for col in base_cols + personal_cols),
                f"Unexpected feature contract for fold {fold}")
        matrix = np.bincount(2 * y + alarms, minlength=4).reshape(2, 2).tolist()
        require(matrix == entry["B"]["metrics"]["confusion_matrix"], f"Counts differ in fold {fold}")
        checks.append(dict(fold=fold, variant=variant, matrix=matrix, threshold=freeze["B"]))
        frames.append(pd.DataFrame(dict(fold=fold, key=np.char.partition(ids, ":")[:, 2],
                                        item_id=ids, group=groups, label=y, tp=alarms,
                                        prior7=n7, prior30=n30)))

    frame = pd.concat(frames, ignore_index=True)
    evidence = assessment_evidence(evidence_file, frame.key)
    require(np.array_equal(frame.label.to_numpy() == 1, frame.key.map(lambda key: bool(evidence.get(key)))),
            "Canonical day attributions differ from assessment labels")
    scenario3 = frame.key.map(lambda key: "3" in evidence.get(key, ()))
    excluded = set(frame.loc[scenario3, "group"])
    require(len(excluded) == 1 and int(scenario3.sum()) == 32 and int(frame.loc[scenario3, "tp"].sum()) == 8,
            "Scenario 3 attribution differs from the frozen baseline")
    positives = frame.loc[frame.label.eq(1)].copy()
    positives["excluded"] = positives.group.isin(excluded)
    # Read the canonical daily aggregate once in chunks and retain only sealed
    # development endpoint IDs. Labels come from the frozen outputs above.
    fields = ["item_id", "split", "group", "total_events", "off_hours_events"]
    count_columns = ["total_events", "off_hours_events"]
    if daytime_device:
        count_columns.extend(("device_events", "device_off_hours_events"))
        fields.extend(count_columns[2:])
    source = checked(daily / "account_days.csv", daily_files["account_days.csv"])
    parts = (chunk.loc[chunk.item_id.isin(positives.item_id), fields]
             for chunk in pd.read_csv(source, usecols=fields, chunksize=32000))
    activity = pd.concat(parts, ignore_index=True)
    require(len(activity) == len(positives) and activity.item_id.is_unique and activity.split.eq("train").all(),
            "Canonical activity lacks unique primary-train endpoint rows")
    activity = activity.set_index("item_id").loc[positives.item_id]
    require(np.array_equal(activity.group.to_numpy(), positives.group.to_numpy()) and
            all(pd.api.types.is_integer_dtype(activity[name]) and activity[name].ge(0).all()
                for name in count_columns),
            "Canonical activity group or counts differ")
    for name in count_columns:
        positives[name] = activity[name].to_numpy()
    return positives, checks


def summarize(positives, *, daytime_device=False):
    frame = positives.loc[~positives.excluded].copy()
    frame["bin"] = frame.total_events.map(lambda count: int(count).bit_length())
    strata = ["prior7", "prior30", "bin"]
    measure = "off_hours_events"
    if daytime_device:
        frame["any_off_hours"] = frame.off_hours_events.gt(0)
        strata.append("any_off_hours")
        measure = "daytime_device"
        frame[measure] = frame.device_events - frame.device_off_hours_events
        require(frame[measure].ge(0).all(), "Device off-hours count exceeds total device count")
    results = []
    for fold, state in frame.groupby("fold", sort=True):
        groups = []
        for _, group in state.groupby("group"):
            tp = int(group.tp.sum())
            fn = len(group) - tp
            if not tp or not fn:
                continue
            cells = (group.groupby([*strata, "tp"])[measure]
                     .agg(["size", "median"]).unstack("tp"))
            comparable = cells.dropna()
            delta = comparable["median"][False] - comparable["median"][True]
            groups.append(dict(tp=tp, fn=fn, cells=len(comparable), one_sided=len(cells) - len(comparable),
                               covered_tp=int(comparable["size"][True].sum()),
                               covered_fn=int(comparable["size"][False].sum()),
                               median=float(delta.median()) if len(delta) else None))
        groups.sort(key=lambda g: (g["median"] is None, g["median"] or 0, tuple(g.values())))
        medians = [g["median"] for g in groups if g["median"] is not None]
        results.append(dict(fold=int(fold), groups=groups, median=float(np.median(medians)) if medians else None))
    medians = [g["median"] for f in results for g in f["groups"] if g["median"] is not None]
    negative_folds = sum(f["median"] is not None and f["median"] < 0 for f in results)
    negative = sum(x < 0 for x in medians)
    result = dict(folds=results, informative=len(medians), negative=negative,
                  negative_folds=negative_folds,
                  passed=negative * 2 > len(medians) and negative_folds >= 2)
    if daytime_device:
        result["minimum_informative"] = 13
        result["passed"] = result["passed"] and len(medians) >= result["minimum_informative"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("processed", type=Path)
    cli.add_argument("--daytime-device", action="store_true", help="Compare daytime device-event counts")
    args = cli.parse_args()
    try:
        endpoints, bindings = frozen_endpoints(args.processed, daytime_device=args.daytime_device)
        print(json.dumps(dict(bindings=bindings, **summarize(endpoints, daytime_device=args.daytime_device)), indent=2))
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"CERT development check failed: {error}") from None
