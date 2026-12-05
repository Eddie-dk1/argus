"""Verify original row pointers and short-key collisions on two IDS2018 development days."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tools.check_ids2018_step16_bounds import ARCHIVE, DOC, ROOT, checked, read


FILES = {
    "2018-02-23": "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
    "2018-02-28": "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
}
SHORT = ["Timestamp", "Dst Port", "Protocol"]
LONG = [*SHORT, "Flow Duration"]


def physical_csv(path, expected):
    digest = hashlib.sha256()
    lines = 0
    last = b""
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
            lines += block.count(b"\n")
            last = block[-1:]
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    frame = pd.read_csv(path, usecols=[*LONG, "Label"], dtype=str,
                        keep_default_na=False, skip_blank_lines=False)
    if len(frame) + 1 != lines + int(last not in (b"", b"\n")):
        raise ValueError(f"CSV records do not match physical line numbering: {path.name}")
    return frame


def source_keys(raw, day):
    keys = raw[LONG].copy()
    keys["Timestamp"] = pd.to_datetime(keys["Timestamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    keys.loc[keys.Timestamp.dt.normalize().ne(pd.Timestamp(day)), "Timestamp"] = pd.NaT
    for column, maximum in (("Dst Port", 65535), ("Protocol", 255), ("Flow Duration", 2**53 - 1)):
        values = pd.to_numeric(keys[column], errors="coerce")
        # Current release uses non-negative integers; leave invalid values out
        # of the relevant key population, including repeated CSV headers.
        keys[column] = values.where(values.between(0, maximum) & values.mod(1).eq(0))
    return keys


def verify_rows(raw, keys, pointers, day):
    rows = pointers["row"]
    if (pointers.empty or not pointers.day.eq(day).all() or
            not pd.api.types.is_integer_dtype(rows) or not rows.between(2, len(raw) + 1).all() or
            rows.duplicated().any()):
        raise ValueError(f"Invalid source pointers for {day}")
    indices = rows.to_numpy() - 2
    labels = raw.iloc[indices].Label.to_numpy()
    if not np.array_equal(labels, pointers.family.to_numpy()):
        raise ValueError(f"Saved family differs from source Label for {day}")
    if keys.iloc[indices].isna().any().any():
        raise ValueError(f"Pointer selects an invalid date or key for {day}")
    return indices


def collisions(keys, indices, positive, columns):
    selected = keys.iloc[indices][columns]
    matches_selected = selected.duplicated(keep=False).to_numpy()
    valid_source = keys[columns].dropna()
    source_duplicates = valid_source[valid_source.duplicated(keep=False)]
    source_set = pd.MultiIndex.from_frame(source_duplicates).unique()
    matches_source = pd.MultiIndex.from_frame(selected).isin(source_set)
    return dict(selected=int(matches_selected.sum()),
                selected_positives=int((matches_selected & positive).sum()),
                against_source=int(matches_source.sum()),
                against_source_positives=int((matches_source & positive).sum()),
                source_rows_with_valid_key=len(valid_source))


def selected_membership(dataset):
    results = ROOT / "results/ids2018_deviation_v1"
    cohort_hash = read(results / "summary.json")["cohorts_sha256"]
    split = read(checked(results / "cohorts.json", cohort_hash))
    member = "validation/membership.csv"
    order = "assessment-indices.npy"
    index = np.load(checked(ARCHIVE / order, split["files"][order]), allow_pickle=False)
    prepared = dataset / "s8-6-v1-prepared"
    metadata = pd.read_csv(checked(prepared / member, split["sources"][member]))
    if (index.ndim != 1 or index.dtype.kind not in "iu" or not len(index) or
            index[0] < 0 or index[-1] >= len(metadata) or not (index[1:] > index[:-1]).all()):
        raise ValueError("Invalid frozen assessment index")
    selected = metadata.iloc[index]
    census = {f"{day}/{family}": int(n)
              for (day, family), n in selected.groupby(["day", "family"]).size().items()}
    if set(selected.day) != FILES.keys() or census != split["counts"]["assessment"]["used"]:
        raise ValueError("Unexpected frozen assessment membership")
    binary = selected.family.ne("Benign").to_numpy()
    if hashlib.sha256(binary).hexdigest() != read(DOC / "results.json")["IDS2018"]["cohort"]["y"][2]:
        raise ValueError("Frozen ordered binary labels differ")
    return selected, dict(indices_sha256=split["files"][order], membership_sha256=split["sources"][member],
                          binary_labels_sha256=hashlib.sha256(binary).hexdigest())


def audit(dataset):
    selected, hashes = selected_membership(dataset)
    prep = read(ROOT / "results/cse_cic_ids2018_development_v1/preparation.json")
    path = ROOT / "results/cse_cic_ids2018_intake_v1/manifest.json"
    sources = {r["file"]: r for r in read(checked(path, prep["source_manifest_sha256"]))["files"]
               if r["role"] == "validation"}
    results = {}
    for day, filename in FILES.items():
        raw = physical_csv(dataset / "raw" / filename, sources[filename]["sha256"])
        keys = source_keys(raw, day)
        pointers = selected.loc[selected.day.eq(day)]
        indices = verify_rows(raw, keys, pointers, day)
        positive = pointers.family.ne("Benign").to_numpy()
        results[day] = dict(rows=len(pointers), positives=int(positive.sum()),
                            source_sha256=sources[filename]["sha256"],
                            short=collisions(keys, indices, positive, SHORT),
                            with_duration=collisions(keys, indices, positive, LONG))
    return dict(assessment=hashes, days=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Local cse-cic-ids2018 dataset directory")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.dataset), indent=2))
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(f"IDS2018 development linkage failed: {error}") from None
