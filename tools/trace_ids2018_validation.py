"""Reproduce the first finite S8.6 validation score for 23 February."""
import argparse
import csv
from datetime import datetime
import hashlib
import io
from itertools import islice
import json
from pathlib import Path
import struct

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from experiment import configured_score
from ids2018_preparation import CONFIG, INTAKE, MANIFEST, sha

DAY = "2018-02-23"
CSV = "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv"
PUBLISHED = Path("results/cse_cic_ids2018_development_v1")
MAX_HASH_BYTES = 800 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sealed(path, digest):
    require(sha(path) == digest, f"Unexpected hash: {path.name}")
    return path


def first_finite(membership, scores):
    with membership.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        require(rows.fieldnames == ["day", "row", "family"], "Unexpected membership columns")
        for index, row in enumerate(rows):
            require(index < len(scores), "Membership exceeds validation score count")
            if row["day"] == DAY and np.isfinite(scores[index]):
                return index, row
    raise ValueError("No finite score for the fixed 23 February cohort")


def project_record(raw, record, features, family):
    header = record["header"]
    omitted = {"Timestamp", "Dst Port", "Protocol", "Label"}
    require(len(features) == len(set(features)) == 76 and not omitted.intersection(features)
            and len(header) == 80 and set(header) == set(features) | omitted, "Unexpected feature contract")
    fields = next(csv.reader([raw], strict=True))
    require(len(fields) == len(header), "Wrong raw row width")
    by_name = dict(zip(header, fields))
    day = datetime.strptime(by_name["Timestamp"], "%d/%m/%Y %H:%M:%S").date().isoformat()
    require(day == DAY and by_name["Label"] == family and family in record["labels"], "Source identity differs")
    # Same column selection and float conversion as ids2018_preparation.prepare.
    frame = pd.read_csv(io.StringIO(",".join(header) + "\n" + raw),
                        usecols=features, dtype={key: "float64" for key in features})
    row = frame[features].to_numpy(dtype="<f4", copy=True)
    require(row.shape == (1, 76) and np.isfinite(row).all()
            and frame["Flow Duration"].iloc[0] >= 0, "Invalid source row")
    row[row == 0] = 0

    packed = struct.pack("<76f", *(float(by_name[key]) for key in features))
    independent = struct.pack("<76f", *(value if value != 0 else 0.0
                                        for value in struct.unpack("<76f", packed)))
    require(row.tobytes() == independent, "Independent projection differs")
    return row


def trace(root):
    freeze = json.loads(sealed(PUBLISHED / "freeze.json",
        "c17818672efab65dd28dcedcb3d8d1cec7ef12780f33eb10decf19ea7c723120").read_bytes())
    audit = json.loads(sealed(PUBLISHED / "verified.json",
        "d48d5dd131c73e1e23d08cc9678f1ff341c269551a5ee503e08d53cea216b65a").read_bytes())
    prep = json.loads(sealed(PUBLISHED / "preparation.json", freeze["preparation_sha256"]).read_bytes())
    require(audit["preparation_sha256"] == freeze["preparation_sha256"]
            and freeze["model"] == "random_forest" and freeze["score"] == "predict_proba(class=1)"
            and freeze["dtype"] == "<f4" and freeze["operator"] == ">="
            and freeze["test_scored"] is False and sklearn.__version__ == freeze["sklearn"], "Wrong S8.6 freeze")
    require(sha(CONFIG) == prep["protocol_sha256"] == freeze["protocol_sha256"], "Wrong development protocol")
    intake = json.loads(sealed(INTAKE, prep["intake_sha256"]).read_bytes())
    manifest = json.loads(sealed(MANIFEST, prep["source_manifest_sha256"]).read_bytes())
    features = list(intake["candidate_feature_mapping_2017_to_2018"].values())
    require(DAY in intake["days"]["validation"] and features == prep["features"] == freeze["features"],
            "Unexpected validation day or feature order")
    record, = (r for r in manifest["files"] if r["file"] == CSV and r["role"] == "validation")
    base = root / "s8-6-v1-prepared"
    matrix = base / "validation/X.bin"
    membership = base / "validation/membership.csv"
    scores_path = base / "development/random_forest-scores.npy"
    model_path = base / "development/random_forest.joblib"
    raw_path = root / "raw" / CSV
    files = {matrix: audit["seals"]["validation/X.bin"],
             membership: audit["seals"]["validation/membership.csv"],
             scores_path: freeze["validation_scores_sha256"], raw_path: record["sha256"]}
    require(sum(path.stat().st_size for path in (*files, model_path)) <= MAX_HASH_BYTES,
            "Validation I/O budget exceeded")
    for path, digest in files.items():
        sealed(path, digest)
    scores = np.load(scores_path, mmap_mode="r", allow_pickle=False)
    count = audit["comparisons"]["validation"]["rows"]
    require(scores.shape == (count,) and scores.dtype == "<f8"
            and matrix.stat().st_size == count * 304, "Invalid sealed validation dimensions")
    index, member = first_finite(membership, scores)
    source_line = int(member["row"])
    require(2 <= source_line <= sum(record["dates"].values()) + record["repeated_headers"] + 1,
            "Invalid source row locator")
    with raw_path.open(newline="", encoding="utf-8") as stream:
        header = next(csv.reader([stream.readline()], strict=True))
        require(header == record["header"], "Changed source header")
        raw, = islice(stream, source_line - 2, source_line - 1)
    row = project_record(raw.rstrip("\r\n"), record, features, member["family"])
    with matrix.open("rb") as stream:
        stream.seek(304 * index)
        require(stream.read(304) == row.tobytes(), "Prepared input bytes differ")
    model_bytes = model_path.read_bytes()
    require(hashlib.sha256(model_bytes).hexdigest() == freeze["model_sha256"], "Wrong frozen model")
    model = joblib.load(io.BytesIO(model_bytes))
    require(model.n_jobs == 1, "Unexpected RF concurrency")
    with threadpool_limits(limits=1):
        score = float(configured_score(model, row, "random_forest", {})[0])
    saved, threshold = float(scores[index]), freeze["threshold"]
    require(struct.pack("<d", score) == struct.pack("<d", saved), "Frozen score differs")
    return dict(day=DAY, role="S8.6 validation", truth=int(member["family"] != "Benign"),
                score=score, saved_score=saved, operator=">=", threshold=threshold,
                decision=int(score >= threshold), input_sha256=hashlib.sha256(row.tobytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    print(json.dumps(trace(parser.parse_args().release), indent=2))
