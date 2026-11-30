"""Prepare chronological 2018 roles, then independently verify the saved tensors."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

CONFIG = Path("configs/cse_cic_ids2018_development_v1.json")
INTAKE = Path("configs/cse_cic_ids2018_intake_v1.json")
MANIFEST = Path("results/cse_cic_ids2018_intake_v1/manifest.json")
ROLES = ("train", "validation", "test")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def prepare(raw, out):
    out.mkdir(exist_ok=False)
    intake = json.loads(INTAKE.read_text())
    records = json.loads(MANIFEST.read_text())["files"]
    features = list(intake["candidate_feature_mapping_2017_to_2018"].values())
    earlier = np.array([], dtype=np.uint64)
    census = []
    for role in ROLES:
        role_dir = out / role
        role_dir.mkdir()
        for day in intake["days"][role]:
            record, = [r for r in records if datetime.strptime(r["file"].split("_")[0].split("-",1)[1],
                                                                "%d-%m-%Y").date().isoformat() == day]
            path = raw / record["file"]
            if sha(path) != record["sha256"] or record["role"] != role:
                raise ValueError(f"Source changed: {day}")
            columns = features + ["Timestamp"] + ([] if role == "test" else ["Label"])
            counts = dict(day=day, role=role, raw=0, invalid=0, shared=0, kept=0)
            for frame in pd.read_csv(path, usecols=columns, chunksize=32768,
                                     dtype={f:"float64" for f in features}, na_values={f:[f] for f in features}):
                values = frame[features].to_numpy(dtype="<f4",copy=True)
                values[values == 0] = 0
                times = pd.to_datetime(frame.Timestamp, format="%d/%m/%Y %H:%M:%S",errors="coerce")
                valid = (times.dt.normalize() == pd.Timestamp(day)).to_numpy(copy=True)
                valid &= np.isfinite(values).all(axis=1) & (frame["Flow Duration"].to_numpy() >= 0)
                candidates = np.flatnonzero(valid)
                keys = pd.util.hash_pandas_object(pd.DataFrame(values[valid]), index=False).to_numpy()
                pos = np.searchsorted(earlier, keys)
                shared = np.zeros(len(keys), dtype=bool)
                inside = pos < len(earlier)
                shared[inside] = earlier[pos[inside]] == keys[inside]
                rows = candidates[~shared]
                with (role_dir/"X.bin").open("ab") as stream:
                    values[rows].tofile(stream)
                with (role_dir/"keys.bin").open("ab") as stream:
                    keys[~shared].tofile(stream)
                meta = pd.DataFrame({"day":day,"row":frame.index[rows]+2})
                if role != "test":
                    labels = frame.Label.iloc[rows]
                    if not labels.isin(record["labels"]).all():
                        raise ValueError("Unexpected family")
                    meta["family"] = labels.to_numpy()
                meta.to_csv(role_dir/"membership.csv", mode="a",index=False,header=not (role_dir/"membership.csv").exists())
                counts["raw"] += len(frame)
                counts["invalid"] += int((~valid).sum())
                counts["shared"] += int(shared.sum())
                counts["kept"] += len(rows)
            if counts["raw"] != sum(record["labels"].values()) + record["repeated_headers"]:
                raise ValueError("Source row census mismatch")
            census.append(counts)
        earlier = np.union1d(earlier, np.fromfile(role_dir/"keys.bin", dtype=np.uint64))
    save(out/"preparation.json",dict(features=features, census=census, protocol_sha256=sha(CONFIG),
                                     intake_sha256=sha(INTAKE), source_manifest_sha256=sha(MANIFEST)))


def verify_saved(out):
    """Fresh pass over canonical row bytes, independent of pandas hashes and filtering."""
    state = json.loads((out/"preparation.json").read_text())
    seen = set()
    seals = {}
    comparisons = {}
    for role in ROLES:
        folder = out/role
        x = np.memmap(folder/"X.bin", dtype="<f4", mode="r").reshape(-1,len(state["features"]))
        expected = sum(d["kept"] for d in state["census"] if d["role"] == role)
        if len(x) != expected or sum(len(c) for c in pd.read_csv(folder/"membership.csv",chunksize=65536)) != expected:
            raise ValueError("Membership mismatch")
        local = set()
        for start in range(0,len(x),32768):
            block = x[start:start+32768]
            if not np.isfinite(block).all() or np.signbit(block[block == 0]).any():
                raise ValueError("Noncanonical saved inputs")
            keys = {hashlib.sha256(row).digest() for row in block}
            if not keys.isdisjoint(seen):
                raise ValueError(f"Cross-role duplicate in {role}")
            local.update(keys)
        comparisons[role] = dict(rows=len(x), distinct=len(local), overlap_with_earlier=0)
        seen.update(local)
        for name in ("X.bin","membership.csv"):
            seals[f"{role}/{name}"] = sha(folder/name)
    save(out/"verified.json",dict(comparisons=comparisons, seals=seals, preparation_sha256=sha(out/"preparation.json")))


if __name__ == "__main__":
    base = Path(sys.argv[1])
    prepare(base/"raw", base/"s8-6-v1-prepared")
    verify_saved(base/"s8-6-v1-prepared")
