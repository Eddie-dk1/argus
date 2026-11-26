"""Full, read-only intake of the pinned CICIDS2017 MachineLearningCSV representation."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import sqlite3
import tempfile
import zipfile
from collections import Counter
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd

from datasets.contracts import NETWORK_FLOW_COLUMNS
from datasets.inspection import build_normalized_column_map, resolve_contract_columns


ARCHIVE_HASH = "c3f26274b36c837ccf28ffd2dbf4582941c30b3ee70a635c6e5b2f87c4727928"
MIRROR_REV = "811c007f08d693a8a8b4226c197c138391806ce6"
DATES = dict(zip(("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"),
                 ("2017-07-03", "2017-07-04", "2017-07-05", "2017-07-06", "2017-07-07")))
SPLIT = dict(zip(DATES, ("train", "train", "train", "validation", "test")))
CHUNK_SIZE = 20_000
QUALITY_KEYS = ("missing", "nonnumeric", "pos_inf", "neg_inf", "negative_out_of_domain",
                "window_minus_one", "invalid_port", "noninteger_count", "min_above_max",
                "repeated_column_disagreement")
DISCRETE_TOTALS = {"Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
                   "Total Length of Bwd Packets", "Subflow Fwd Packets", "Subflow Fwd Bytes",
                   "Subflow Bwd Packets", "Subflow Bwd Bytes"}


def quality_chunk(rows, header, report, extrema):
    """Check every numeric position. Keep cell counts by position and union counts by row."""
    frame = pd.read_csv(io.BytesIO(b"\n".join(rows)), header=None, encoding="latin1",
                        keep_default_na=False, na_values=["", "NaN", "nan"], low_memory=False)
    masks = {key: np.zeros(len(frame), dtype=bool) for key in QUALITY_KEYS}
    duplicate_header_values = None
    bounds = {}
    for pos, name in enumerate(header[:-1]):
        name = name.strip()
        series = frame[pos]
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        missing = series.isna().to_numpy()
        finite = np.isfinite(values)
        minus_one = (values == -1) if name.lower() in {
            "init_win_bytes_forward", "init_win_bytes_backward"
        } else np.zeros(len(values), dtype=bool)
        flags = {
            "missing": missing, "nonnumeric": np.isnan(values) & ~missing,
            "pos_inf": np.isposinf(values), "neg_inf": np.isneginf(values),
            "window_minus_one": minus_one,
            "negative_out_of_domain": finite & (values < 0) & ~minus_one,
        }
        if name == "Destination Port":
            flags["invalid_port"] = finite & ((values < 0) | (values > 65535) |
                                              (values != np.trunc(values)))
        if name in DISCRETE_TOTALS:
            flags["noninteger_count"] = finite & (values != np.trunc(values))
        if "Min" in name or "Max" in name:
            other = name.replace("Min", "Max") if "Min" in name else name.replace("Max", "Min")
            if other in bounds:
                low, high = (values, bounds[other]) if "Min" in name else (bounds[other], values)
                flags["min_above_max"] = np.isfinite(low) & np.isfinite(high) & (low > high)
            bounds[name] = values
        if name == "Fwd Header Length":
            if duplicate_header_values is None:
                duplicate_header_values = values
            else:
                flags["repeated_column_disagreement"] = ~(
                    (values == duplicate_header_values) |
                    (np.isnan(values) & np.isnan(duplicate_header_values)))
        for key, mask in flags.items():
            count = int(mask.sum())
            if count:
                report["cells_by_position"][key][pos + 1] += count
                masks[key] |= mask
        if finite.any():
            good = values[finite]
            extrema[pos][0] = min(extrema[pos][0], good.min())
            extrema[pos][1] = max(extrema[pos][1], good.max())
    for key in QUALITY_KEYS:
        report["rows_by_issue"][key] += int(masks[key].sum())
    errors = [mask for key, mask in masks.items() if key != "window_minus_one"]
    invalid = np.logical_or.reduce(errors)
    report["rows_by_issue"]["any_numeric_issue_excluding_window_minus_one"] += int(invalid.sum())
    return frame, invalid


def inspect_member(archive, info, member, db):
    day = Path(info.filename).name.split("-")[0]
    digest = hashlib.sha256()
    with archive.open(info) as stream:
        first = stream.readline()
        digest.update(first)
        header = first.rstrip(b"\r\n").decode("latin1").split(",")
        if header[-1].strip() != "Label":
            raise ValueError(f"Expected label last in {info.filename}")
        available, duplicates = build_normalized_column_map(header)
        resolved, missing = resolve_contract_columns(available, NETWORK_FLOW_COLUMNS)
        if missing:
            raise ValueError(f"Missing core fields in {info.filename}: {missing}")
        report = dict(member=info.filename, day=day, capture_date=DATES[day], split=SPLIT[day],
                      bytes=info.file_size, rows_after_header=0, records_indexed=0,
                      malformed_width=0, repeated_header=0, empty_label=0, labels=Counter(),
                      cells_by_position={key: Counter() for key in QUALITY_KEYS},
                      rows_by_issue=Counter(dict.fromkeys(QUALITY_KEYS, 0)))
        report["rows_by_issue"]["any_numeric_issue_excluding_window_minus_one"] = 0
        extrema = [[np.inf, -np.inf] for _ in header[:-1]]
        for chunk in iter(lambda: list(itertools.islice(stream, CHUNK_SIZE)), []):
            rows = []
            signatures = Counter()
            for line in chunk:
                digest.update(line)
                report["rows_after_header"] += 1
                line = line.rstrip(b"\r\n")
                if b'"' in line:
                    raise ValueError("Quoted records require a new serialization audit")
                if line.count(b",") != len(header) - 1:
                    report["malformed_width"] += 1
                    continue
                if line.lower().lstrip().startswith(b"destination port,"):
                    if [x.strip().lower() for x in line.decode("latin1").split(",")] == [
                            x.strip().lower() for x in header]:
                        report["repeated_header"] += 1
                        continue
                vector, raw_label = line.rsplit(b",", 1)
                label = raw_label.decode("latin1")
                rows.append(line)
                report["labels"][label] += 1
                if not label.strip():
                    report["empty_label"] += 1
                signatures[hashlib.sha256(vector).digest(), label] += 1
            if rows:
                quality_chunk(rows, header, report, extrema)
                db.executemany("INSERT INTO signatures VALUES (?, ?, ?, ?) "
                               "ON CONFLICT DO UPDATE SET n = n + excluded.n",
                               ((key, label, member, n) for (key, label), n in signatures.items()))
                report["records_indexed"] += len(rows)
        report["sha256"] = digest.hexdigest()
        report["finite_constant_positions"] = {
            pos + 1: float(low) for pos, (low, high) in enumerate(extrema) if low == high
        }
    return header, resolved, duplicates, report


DUP_KEYS = ("exact_excess", "exact_rows_in_duplicate_groups", "cross_split_exact_rows",
            "cross_split_vector_rows", "conflicting_family_vector_rows",
            "conflicting_binary_vector_rows")


def duplicate_audit(db, files):
    # Signatures preserve all feature text, including the port and duplicate column.
    # Local excess counts are computed independently within each reporting scope.
    scopes = {scope: Counter(dict.fromkeys(DUP_KEYS, 0))
              for scope in ["release", *DATES, *(f["member"] for f in files)]}
    totals = Counter(dict.fromkeys(("cross_split_exact_groups", "cross_split_vector_groups",
                                    "conflicting_family_vectors", "conflicting_binary_vectors"), 0))
    pairs = {pair: {"vector_groups": 0, "exact_groups": 0}
             for pair in itertools.combinations(("train", "validation", "test"), 2)}
    cursor = db.execute("SELECT vector, label, member, n FROM signatures ORDER BY vector, label, member")
    for _, group in itertools.groupby(cursor, key=itemgetter(0)):
        entries = [(label, files[i], n) for _, label, i, n in group]
        if len(entries) == 1 and entries[0][2] == 1:
            continue
        labels = {label.strip() for label, _, _ in entries}
        roles = {f["split"] for _, f, _ in entries}
        across = len(roles) > 1
        family_conflict = len(labels) > 1
        binary_conflict = "BENIGN" in labels and bool(labels - {"", "BENIGN"})
        totals["cross_split_vector_groups"] += int(across)
        totals["conflicting_family_vectors"] += int(family_conflict)
        totals["conflicting_binary_vectors"] += int(binary_conflict)
        if across:
            for (left, right), counts in pairs.items():
                counts["vector_groups"] += int(left in roles and right in roles)
        for _, same_row in itertools.groupby(entries, key=itemgetter(0)):
            matches = list(same_row)
            exact_roles = {f["split"] for _, f, _ in matches}
            exact_across = len(exact_roles) > 1
            totals["cross_split_exact_groups"] += int(exact_across)
            if exact_across:
                for (left, right), counts in pairs.items():
                    counts["exact_groups"] += int(left in exact_roles and right in exact_roles)
            local = Counter()
            for _, f, n in matches:
                for scope in ("release", f["day"], f["member"]):
                    local[scope] += n
            for scope, n in local.items():
                count = scopes[scope]
                count["exact_excess"] += n - 1
                if n > 1:
                    count["exact_rows_in_duplicate_groups"] += n
                if exact_across:
                    count["cross_split_exact_rows"] += n
                if across:
                    count["cross_split_vector_rows"] += n
                if family_conflict:
                    count["conflicting_family_vector_rows"] += n
                if binary_conflict:
                    count["conflicting_binary_vector_rows"] += n
    return {"release": {**scopes.pop("release"), **totals},
            "split_pairs": {"/".join(pair): counts for pair, counts in pairs.items()},
            "days": {day: scopes.pop(day) for day in DATES}, "members": scopes}


def audit(path, scratch_dir):
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("Archive SHA-256 differs from the pinned intake copy")
    files = []
    with tempfile.TemporaryDirectory(dir=scratch_dir) as tmp, zipfile.ZipFile(path) as archive:
        db = sqlite3.connect(Path(tmp) / "signatures.sqlite")
        try:
            # The private index is discarded after each run and can be rebuilt from the ZIP.
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("PRAGMA cache_size=-196608")
            db.execute("CREATE TABLE signatures (vector BLOB, label TEXT, member INTEGER, n INTEGER, "
                       "PRIMARY KEY(vector, label, member)) WITHOUT ROWID")
            members = [info for info in archive.infolist() if info.filename.startswith("MachineLearningCVE/")
                       and info.filename.lower().endswith(".csv")]
            members.sort(key=lambda i: (list(DATES).index(Path(i.filename).name.split("-")[0]), i.filename))
            schema = None
            for member, info in enumerate(members):
                header, core, collisions, report = inspect_member(archive, info, member, db)
                if schema is not None and schema != header:
                    raise ValueError("Column order differs between members")
                schema = header
                files.append(report)
                print(f"{info.filename}: {report['records_indexed']:,} records", flush=True)
            if len(files) != 8 or {f["day"] for f in files} != set(DATES):
                raise ValueError("Incomplete archive coverage")
            duplication = duplicate_audit(db, files)
        finally:
            db.close()
    return dict(rule_version="cicids2017-ml-intake-v1", archive="MachineLearningCSV.zip",
                archive_bytes=path.stat().st_size, archive_sha256=ARCHIVE_HASH,
                publisher="https://www.unb.ca/cic/datasets/ids-2017.html",
                acquisition_url=f"https://huggingface.co/datasets/bencorn/CICIDS2017/resolve/{MIRROR_REV}/csvs/MachineLearningCSV.zip",
                columns_in_order=schema, resolved_core=core, duplicate_normalized_names=collisions,
                files=files, duplicates=duplication)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="New JSON manifest path")
    parser.add_argument("--scratch-dir", required=True, type=Path,
                        help="Existing SSD directory for the temporary duplicate index")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    result = audit(args.archive, args.scratch_dir)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, ensure_ascii=True)
        out.write("\n")


if __name__ == "__main__":
    main()
