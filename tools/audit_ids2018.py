"""Census of publisher CSVs. Run with the raw directory and a new SSD scratch directory."""
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def main(raw, scratch):
    config = json.loads(Path("configs/cse_cic_ids2018_intake_v1.json").read_text())
    features = list(config["candidate_feature_mapping_2017_to_2018"].values())
    scratch.mkdir(exist_ok=False)
    files = []
    for obj in config["objects"]:
        path = raw / Path(obj["Key"]).name
        day = datetime.strptime(path.name.split("_")[0].split("-", 1)[1], "%d-%m-%Y").date()
        role = next(k for k, days in config["days"].items() if str(day) in days)
        assert path.stat().st_size == int(obj["Size"])
        with path.open("rb") as stream:
            sha = hashlib.sha256()
            parts = []
            while block := stream.read(16 * 1024 * 1024):
                sha.update(block)
                parts.append(hashlib.md5(block).digest())
            multipart = hashlib.md5(b"".join(parts)).hexdigest() + "-" + str(len(parts))
            if multipart != obj["ETag"].strip('"'):
                raise ValueError(f"Publisher ETag mismatch: {path.name}")
            digest = sha.hexdigest()
        # Compare complete CSV records separately from model-visible vectors.
        with path.open("rb") as stream, (scratch / (role + ".raw")).open("ab") as keys:
            header_bytes = next(stream).rstrip(b"\r\n")
            for line in stream:
                record = line.rstrip(b"\r\n")
                if record != header_bytes:
                    keys.write(hashlib.blake2b(record, digest_size=16).digest())
        labels, dates = Counter(), Counter()
        repeated = invalid = missing = infinite = negative_duration = 0
        header = pd.read_csv(path, nrows=0).columns.tolist()
        with (scratch / (role + ".bin")).open("ab") as keys:
            for chunk in pd.read_csv(path, chunksize=25000, dtype={name: "float64" for name in features},
                                     na_values={name: [name] for name in features}):
                headers = chunk.Label.eq("Label")
                repeated += int(headers.sum())
                data = chunk.loc[~headers]
                labels.update(data.Label)
                times = pd.to_datetime(data.Timestamp, format="%d/%m/%Y %H:%M:%S", errors="coerce")
                dates.update(times.dt.strftime("%Y-%m-%d").fillna("invalid"))
                values = data[features].astype("float32")
                missing += int(values.isna().any(axis=1).sum())
                infinite += int(np.isinf(values).any(axis=1).sum())
                negative_duration += int(values["Flow Duration"].lt(0).sum())
                valid = np.isfinite(values).all(axis=1)
                invalid += int((~valid).sum())
                values = values.loc[valid]
                values = values.mask(values.eq(0), 0)
                pd.util.hash_pandas_object(values, index=False).to_numpy().tofile(keys)
        files.append(dict(file=path.name, sha256=digest, role=role, labels=dict(labels), dates=dict(dates),
                          repeated_headers=repeated, nonfinite_rows=invalid, missing_rows=missing, infinity_rows=infinite,
                          negative_duration_rows=negative_duration, header=header))
    unique = {}
    counts = {}
    for role in config["days"]:
        keys = np.fromfile(scratch / (role + ".bin"), dtype=np.uint64)
        unique[role] = np.unique(keys)
        counts[role] = dict(finite=len(keys), distinct_hashes=len(unique[role]))
    pairs = {a+"_"+b:len(np.intersect1d(unique[a],unique[b],assume_unique=True))
             for a,b in [('train','validation'),('train','test'),('validation','test')]}
    raw_sets = {role: np.unique(np.fromfile(scratch / (role + ".raw"), dtype="V16"))
                for role in config["days"]}
    raw_pairs = {a+"_"+b: len(np.intersect1d(raw_sets[a], raw_sets[b], assume_unique=True))
                 for a,b in [('train','validation'),('train','test'),('validation','test')]}
    for role in counts:
        counts[role]["distinct_raw_records"] = len(raw_sets[role])
        counts[role]["raw_records"] = (scratch / (role + ".raw")).stat().st_size // 16
    print(json.dumps(dict(files=files, shared_raw_record_hashes=raw_pairs, role_counts=counts, shared_vector_hashes=pairs),indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
