"""Compare frozen CERT S6 detections within groups and count repeated account alerts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cert_s7_group_comparison import PROJECT, read_json, verified

ACTIVITY = ["total_events", "off_hours_events", "file_events", "connect_count"]
MEASURES = ["prior30", "prior7", *ACTIVITY]


def run(processed, output):
    daily = read_json(PROJECT / "configs/cert_s4_control_bindings_v1.json")["daily"]
    source = verified(processed / daily["path"] / "account_days.csv", daily["files"]["account_days.csv"])
    cols = ["item_id", "account_id", "group", "date", "split", "label", *ACTIVITY]
    chunks = pd.read_csv(source, usecols=cols, chunksize=50000)
    days = pd.concat([part.loc[part.split == "train"] for part in chunks], ignore_index=True)
    days = days.sort_values(["account_id", "date"]).reset_index(drop=True)
    if days.duplicated(["account_id", "date"]).any() or not days.item_id.is_unique:
        raise ValueError("Duplicate account-day")
    dates = days.date.to_numpy(dtype="datetime64[D]").astype(int)
    for width in (7, 30):
        counts = np.empty(len(days), dtype=int)
        for rows in days.groupby("account_id").indices.values():
            past = dates[rows]
            counts[rows] = np.arange(len(rows)) - past.searchsorted(past - width)
        days[f"prior{width}"] = counts
    days = days.set_index("item_id")
    pins = read_json(PROJECT / "configs/cert_s7_paired_sources_v1.json")["predictions"]
    lock = read_json(PROJECT / "configs/cert_s6_runtime_v2.json")
    jobs = PROJECT / "results/experiments" / lock["study_id"] / lock["directory"] / "jobs"
    folds = []
    for fold, spec in enumerate(read_json(PROJECT / "docs/s6-factorial-results.json")["outer"], 1):
        path = jobs / f"hgb_rolling_seed42_fold{fold}_inner_winner/decisions.npz"
        with np.load(verified(path, pins[str(fold)]["HGB S6"])) as z:
            rows = days.loc[z["item_ids"]].copy()
            if not np.array_equal(rows.label, z["y"]):
                raise ValueError("Endpoint label mismatch")
            rows["flag"] = z["scores"] >= spec["threshold"]
        actual = np.bincount(2 * rows.label + rows.flag, minlength=4)
        if list(actual) != [spec[k] for k in ("tn", "fp", "fn", "tp")]:
            raise ValueError("Frozen decision mismatch")
        folds.append(rows.assign(fold=fold))
    frame = pd.concat(folds, verify_integrity=True)
    if frame.groupby("group").fold.nunique().max() != 1:
        raise ValueError("Group crosses folds")
    positive = frame.loc[frame.label == 1].copy()
    positive["short_profile"] = positive.prior30 < 5
    positive["missing_trend"] = positive.short_profile | (positive.prior7 < 2)
    groups = []
    for (fold, group), rows in positive.groupby(["fold", "group"]):
        result = dict(fold=fold)
        for kind, subset in [("tp", rows[rows.flag]), ("fn", rows[~rows.flag])]:
            result[kind] = len(subset)
            for measure in MEASURES:
                result[f"{kind}_{measure}"] = subset[measure].median()
            for indicator in ("short_profile", "missing_trend"):
                result[f"{kind}_{indicator}"] = int(subset[indicator].sum())
        groups.append(result)
    third = frame[frame.fold == 3]
    false = third[(third.label == 0) & third.flag]
    by_account = false.groupby("account_id").size()
    budget = int((third.label == 0).sum()) // 1000
    cutoff = false.date.sort_values().iloc[budget]
    stats = dict(background=int((third.label == 0).sum()), budget=budget, fp=len(false),
                 affected=len(by_account), repeat_accounts=int((by_account > 1).sum()),
                 after_first=int((by_account - 1).sum()),
                 counts_histogram={int(k): int(v) for k, v in by_account.value_counts().sort_index().items()},
                 earlier_than_crossing=int((false.date < cutoff).sum()),
                 on_crossing_date=int((false.date == cutoff).sum()),
                 after_crossing_date=int((false.date > cutoff).sum()),
                 accounts_from_crossing_date=int(false[false.date >= cutoff].account_id.nunique()),
                 accounts_after_crossing_date=int(false[false.date > cutoff].account_id.nunique()))
    if stats["earlier_than_crossing"] == budget:
        excess = false[false.date >= cutoff]
        earlier = false[false.date < cutoff]
        stats["excess_counts_by_account_sorted"] = sorted(excess.groupby("account_id").size().tolist())
        stats["excess_accounts_with_earlier_fp"] = len(set(excess.account_id) & set(earlier.account_id))
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(groups).sort_values(["fn","tp"], ascending=False).to_csv(output / "groups.csv", index=False)
    (output / "fold3.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.processed, args.output)
