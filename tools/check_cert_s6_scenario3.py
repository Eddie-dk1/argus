"""Read-only scenario 3 diagnosis on frozen CERT development artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
JOB = "hgb_rolling_seed42_fold1"
STUDY = ROOT / "output/plan-fix-11/study/42"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch: {path.name}")
    return path


def ordered_digest(ids):
    payload = json.dumps(ids.tolist(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def archive(path, fields):
    with np.load(path, allow_pickle=False) as arrays:
        return tuple(arrays[field] for field in fields)


def identities(ids, accounts):
    parts = np.char.split(ids, ":")
    require(all(len(part) == 3 for part in parts), "Invalid account-day identity")
    users = np.array([parts[i][1] for i in range(len(parts))])
    require(all(u in accounts and accounts[u]["split"] == "train" for u in np.unique(users)),
            "Role includes unknown accounts or accounts outside primary train")
    groups = np.array([accounts[u]["group"] for u in users])
    return users, groups


def scenario_group(positive, alarms, groups, expected):
    # Q2 attests one scenario-3 group. It must contain at least the published
    # numbers of scenario TP and FN. Equality of both counts proves the subset.
    found = expected["tp"]
    missed = expected["support"] - found
    candidates = []
    for group in np.unique(groups[positive]):
        mask = groups == group
        tp = np.count_nonzero(mask & positive & alarms)
        fn = np.count_nonzero(mask & positive & ~alarms)
        if tp >= found and fn >= missed:
            candidates.append((mask, tp, fn))
    require(len(candidates) == 1, "Single scenario group is not uniquely bound")
    group, tp, fn = candidates[0]
    require((tp, fn) == (found, missed), "Scenario does not exhaust group positives")
    return group


def score_diagnostics(scores, positive, group, baseline, budget):
    """Scan all attainable common lower thresholds, including full score ties."""
    truth = positive & group
    alarms = scores >= baseline
    values, levels = np.unique(scores, return_inverse=True)
    fp = np.bincount(levels[~positive], minlength=len(values))[::-1].cumsum()
    added = np.bincount(levels[truth & ~alarms], minlength=len(values))[::-1].cumsum()
    cutoffs = values[::-1]
    allowed = (fp <= budget) & (cutoffs <= baseline)
    maximum = int(added[allowed].max(initial=0))
    need = (np.count_nonzero(truth) + 1) // 2 - np.count_nonzero(truth & alarms)
    require(need > 0, "Scenario already meets the half-recall target")
    first = np.flatnonzero(added >= need)[0]
    first_miss = np.flatnonzero(added)[0]
    best = int(fp[allowed & (added == maximum)].min()) if maximum else int((alarms & ~positive).sum())
    return dict(max_recovered=maximum, fp_at_max=best, needed=int(need),
                fp_for_first=int(fp[first_miss]), tied_misses_at_first=int(added[first_miss]),
                fp_for_half=int(fp[first]), recovered_for_half=int(added[first]),
                cutoff_for_half=float(cutoffs[first]),
                residual_capacity=int(budget - (alarms & ~positive).sum()))


def distribution(values):
    return [float(v) for v in np.quantile(values, [0, .5, 1])]


def assessment_history(folder, freeze, assessment_ids, accounts):
    candidates = ("assessment_history.npz", "assessment_personal.npy", "state.json")
    history, personal, state_file = [checked(folder / name, freeze["personal_seals"][name])
                                      for name in candidates]
    ids, start7, start30 = archive(history, ("item_ids", "start7", "start30"))
    ids = ids.astype(str)
    users, _ = identities(ids, accounts)
    days = np.array([item.rsplit(":", 1)[1] for item in ids], dtype="datetime64[D]")
    rows = np.arange(len(ids))
    boundaries = np.r_[0, np.flatnonzero(users[1:] != users[:-1]) + 1, len(ids)]
    require(np.all(users[boundaries[:-1]] == np.unique(users)),
            "Account-day history is not ordered by account")
    endpoints = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        observed = days[left:right]
        require(np.all(observed[1:] > observed[:-1]), "History dates are not strictly increasing")
        for width, starts in ((7, start7), (30, start30)):
            expected = left + np.searchsorted(observed, observed - np.timedelta64(width, "D"))
            require(np.array_equal(starts[left:right], expected), "Noncausal history boundary")
        endpoints.extend(range(left + 4, right))
    require(len(ids) == freeze["input_seals"]["assessment"]["days"], "Daily role count differs")
    require(np.array_equal(ids[endpoints], assessment_ids), "Personal assessment order differs")
    extra = np.load(personal, allow_pickle=False)
    state = read(state_file)
    columns = state["columns"]
    require(extra.shape == (len(assessment_ids), 27) and
            extra.dtype == np.dtype("<f8") and np.isfinite(extra).all(), "Invalid personal27 array")
    raw = extra * np.array(state["std"]) + np.array(state["mean"])
    prior7, prior30 = (rows - start7)[endpoints], (rows - start30)[endpoints]
    for column, expected in {
        "behavior_prior7_days_log1p": np.log1p(prior7),
        "behavior_profile_missing": prior30 < 5,
        "behavior_trend_missing": (prior30 < 5) | (prior7 < 2),
    }.items():
        require(np.allclose(raw[:, columns.index(column)], expected, atol=1e-12, rtol=0),
                f"Personal feature disagrees with sealed history: {column}")
    expected_members = ids[np.asarray(endpoints)[:, None] + np.arange(-4, 1)]
    return prior7, prior30, raw, columns, expected_members


def assessment_evidence(path, keys):
    allowed = set(keys)
    evidence = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["day_key"] in allowed:
                scenarios = {str(a["scenario"]) for a in row["attributions"]}
                require(scenarios <= {"1", "2", "3"}, "Unknown assessment scenario")
                evidence.setdefault(row["day_key"], set()).update(scenarios)
    return evidence


def canonical_assessment(processed, bindings, fit_binding, freeze, ids, y, members, group):
    run, = [r for r in bindings["runs"] if r["series"] == "operating_points" and r["job_id"] == JOB]
    assessment = run["assessment"]
    folder = processed / assessment["path"]
    sealed = read(checked(folder / "complete.json", assessment["manifest_sha256"]))["files"]
    name = "assessment_inputs.npz"
    expected = freeze["input_seals"]["assessment"]["input_sha256"]
    require(sealed[name] == assessment["files"][name] == expected, "Assessment input seals differ")
    base, saved_ids, targets, saved_members = archive(checked(folder / name, expected),
                                                       ("X", "item_ids", "y", "member_ids"))
    require(np.array_equal(saved_ids, ids) and np.array_equal(targets, y),
            "Canonical assessment labels or ordered IDs differ")
    require(np.array_equal(members, saved_members), "Canonical five-day windows differ from sealed history")
    require(base.shape == (len(ids), 75) and base.dtype == np.dtype("<f8") and np.isfinite(base).all(),
            "Invalid canonical 75-feature matrix")
    prep = processed / run["preparation"]
    contract_files = read(checked(prep / "complete.json", fit_binding["preparation_sha256"]))["files"]
    contract = read(checked(prep / "contract.json", contract_files["contract.json"]))
    columns = contract["tabular_columns"]
    require(len(set(columns)) == len(columns) == 75 and contract["sequence_length"] == 5,
            "Base feature or window contract differs")
    table_path = checked(prep / "assessment.csv", contract_files["assessment.csv"])
    table = pd.read_csv(table_path, usecols=["event_id", *columns])
    endpoints = table.loc[table.event_id.isin(ids)]
    require(len(table) == freeze["input_seals"]["assessment"]["days"] and
            np.array_equal(endpoints.event_id.to_numpy(), ids) and
            np.array_equal(endpoints[columns].to_numpy(), base),
            "Prepared assessment table differs from ordered 75-feature input archive")
    daily = bindings["daily"]
    source = processed / daily["path"]
    files = read(checked(source / "complete.json", daily["manifest_sha256"]))["files"]
    evidence_path = checked(source / "positive_evidence.jsonl", files["positive_evidence.jsonl"])
    keys = [item.split(":", 1)[1] for item in ids]
    evidence = assessment_evidence(evidence_path, keys)
    require(np.array_equal([key in evidence and bool(evidence[key]) for key in keys], y == 1),
            "Canonical day evidence differs from binary labels")
    scenario = np.array(["3" in evidence.get(key, ()) for key in keys])
    require(np.array_equal(scenario, group & (y == 1)), "Canonical scenario 3 membership differs")
    return base, columns, expected, files["positive_evidence.jsonl"], contract_files["assessment.csv"]


def verify(processed=None):
    summary = read(ROOT / "results/cert_stratified_threshold_v1/summary.json")
    run = summary["trials"]["42"]["folds"][0]
    checked(ROOT / "configs/plan_fix_first_series_v1.json", summary["protocol"])
    protocol = read(ROOT / "configs/plan_fix_first_series_v1.json")["scenarios"]["cert"]
    for name in ("cert_s6_personal_context_v2", "cert_s6_fit_bindings_v2", "cert_s6_runtime_v2",
                 "cert_s7_paired_sources_v1"):
        path = f"configs/{name}.json"
        checked(ROOT / path, protocol["source_sha256"][path])
    lock = read(ROOT / "configs/cert_s6_runtime_v2.json")
    base = ROOT / "results/experiments" / lock["study_id"] / lock["directory"]
    runtime = read(checked(base / "runtime.json", lock["runtime_sha256"]))
    control = read(ROOT / "configs/cert_s6_personal_context_v2.json")["sources"]["control_bindings"]
    bindings = read(checked(ROOT / control["path"], control["sha256"]))
    account_path = ROOT / "data/cert_r4_2/manifests/account_split_v1.json"
    accounts = read(checked(account_path, bindings["daily"]["files"]["account_split.json"]))["accounts"]
    freeze_path = checked(STUDY / "1/frozen.json", read(STUDY / "barrier.json")["1"])
    freeze = read(freeze_path)
    require(freeze == run["freeze"] and (freeze["seed"], freeze["fold"], freeze["variant"],
                                         freeze["operator"]) == (42, 1, "Q1", ">="), "Wrong freeze")
    require(runtime["controls"][JOB]["roles"] == freeze["input_seals"] and
            runtime["controls"][JOB]["files"] == freeze["personal_seals"], "S6 seals differ")
    ids, y, scores, a, b = archive(checked(STUDY / "1/paired.npz", run["decisions_sha256"]),
                                  ("item_ids", "y", "scores", "A", "B"))
    require(ids.shape == (freeze["input_seals"]["assessment"]["matrix_rows"],) and
            len(np.unique(ids)) == len(ids) and ordered_digest(ids) == run["ordered_ids"],
            "Assessment ID order differs")
    require(all(row.shape == ids.shape for row in (y, scores, a, b)) and
            (y.dtype, scores.dtype, a.dtype, b.dtype) ==
            (np.dtype("<i8"), np.dtype("<f8"), np.dtype("?"), np.dtype("?")) and
            set(np.unique(y)) == {0, 1} and np.all(np.isfinite(scores)) and
            np.all((0 <= scores) & (scores <= 1)), "Invalid frozen score schema")
    threshold = freeze["B"]
    require(np.array_equal(a, scores >= freeze["A"]) and np.array_equal(b, scores >= threshold),
            "Frozen decisions differ from inclusive cutoffs")
    historical = base / "jobs" / (JOB + "_inner_winner")
    pins = read(ROOT / "configs/cert_s7_paired_sources_v1.json")["predictions"]
    old = archive(checked(historical / "decisions.npz", pins["1"]["HGB S6"]),
                  ("item_ids", "y", "scores"))
    require(all(np.array_equal(x, z) for x, z in zip(old, (ids, y, scores))), "S6 assessment differs")
    checked(historical / "model.joblib", freeze["model_sha256"])
    folder = base / JOB
    fit_ids, = archive(checked(folder / "train_history.npz", freeze["personal_seals"]["train_history.npz"]),
                       ("item_ids",))
    cal_ids, cal_y, cal_scores = archive(historical / "calibration.npz", ("item_ids", "y", "scores"))
    fit_ids = fit_ids.astype(str)
    require(len(fit_ids) == freeze["input_seals"]["train"]["matrix_rows"] and
            len(cal_ids) == freeze["input_seals"]["validation"]["matrix_rows"] and
            ordered_digest(fit_ids) == freeze["fit_order"] and
            ordered_digest(cal_ids) == freeze["calibration_order"], "Fit or calibration ID order differs")
    require(cal_scores.dtype == scores.dtype and cal_y.dtype == y.dtype and
            cal_y.shape == cal_ids.shape == cal_scores.shape and set(np.unique(cal_y)) == {0, 1} and
            np.all(np.isfinite(cal_scores)), "Invalid saved calibration schema")
    cal_counts = np.bincount(2 * cal_y + (cal_scores >= threshold), minlength=4)
    require(cal_counts.reshape(2, 2).tolist() == freeze["calibration"]["B"]["confusion_matrix"],
            "Saved calibration decisions differ")
    groups = [identities(role, accounts)[1] for role in (fit_ids, cal_ids, ids)]
    require(all(not set(role).intersection(other) for i, role in enumerate(groups)
                for other in groups[:i]), "Connected groups cross roles")
    positive = y == 1
    confusion = np.bincount(2 * y + b, minlength=4).reshape(2, 2).tolist()
    budget = int((~positive).sum()) // 1000
    require(confusion == run["B"]["metrics"]["confusion_matrix"] and budget == run["B"]["budget"],
            "Assessment confusion or FP budget differs")
    group = scenario_group(positive, b, groups[-1], run["B"]["scenarios"]["3"])
    prior7, prior30, personal, columns, members = assessment_history(folder, freeze, ids, accounts)
    background = np.sort(scores[~positive])
    result = dict(confusion=confusion, budget=budget, threshold=threshold, ties_at_threshold=[
        int(np.count_nonzero((scores == threshold) & positive)),
        int(np.count_nonzero((scores == threshold) & ~positive))],
        ranking=score_diagnostics(scores, positive, group, threshold, budget), slices={})
    for name, mask in (("TP", group & positive & b), ("FN", group & positive & ~b),
                       ("fold_background", ~positive), ("group_background", group & ~positive)):
        values = scores[mask]
        row = dict(n=int(mask.sum()), score=distribution(values), margin=distribution(values - threshold),
                   background_at_or_above=distribution(len(background) - background.searchsorted(values)),
                   prior7=distribution(prior7[mask]), prior30=distribution(prior30[mask]),
                   short_profile=int(np.count_nonzero(prior30[mask] < 5)),
                   short_trend=int(np.count_nonzero((prior30[mask] < 5) | (prior7[mask] < 2))))
        row["personal_off_hours_median"] = {
            column: float(np.median(personal[mask, columns.index(column)]))
            for column in columns if "off_hours" in column}
        result["slices"][name] = row
    if processed is not None:
        fit = read(ROOT / "configs/cert_s6_fit_bindings_v2.json")["controls"][JOB]
        base_x, base_columns, input_hash, evidence_hash, table_hash = canonical_assessment(
            processed, bindings, fit, freeze, ids, y, members, group)
        detected, missed = group & positive & b, group & positive & ~b
        tp, fn = np.median(base_x[detected], axis=0), np.median(base_x[missed], axis=0)
        result["canonical"] = dict(assessment_sha256=input_hash, evidence_sha256=evidence_hash,
                                   assessment_table_sha256=table_hash,
                                   base_dtype=base_x.dtype.str, windows=int(len(members)),
                                   base_medians={name: [float(t), float(f)]
                                                 for name, t, f in zip(base_columns, tp, fn)})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, help="Canonical CERT development artifact root")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.processed), indent=2))
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"CERT artifact check failed: {error}") from None
