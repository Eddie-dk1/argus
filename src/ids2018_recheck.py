"""Replay the chronological ownership rule independently from source, before fit."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ids2018_preparation import MANIFEST, ROLES, save, sha


def recheck(root):
    state = json.loads((root/"preparation.json").read_text())
    records = json.loads(MANIFEST.read_text())["files"]
    features = state["features"]
    earlier = set()
    summary = {}
    for role in ROLES:
        owned = set()
        saved = np.memmap(root/role/"X.bin",mode="r",dtype="<f4").reshape(-1,len(features))
        offset = 0
        with (root/role/"membership.csv").open() as membership:
            next(membership)
            for day in (d["day"] for d in state["census"] if d["role"] == role):
                date = datetime.fromisoformat(day)
                record, = [r for r in records if date.strftime("%d-%m-%Y") in r["file"]]
                raw = root.parent/"raw"/record["file"]
                cols = features+["Timestamp"]+([] if role=="test" else ["Label"])
                for chunk in pd.read_csv(raw,usecols=cols,chunksize=19001,
                                         na_values={f:[f] for f in features}, dtype={f:"float64" for f in features}):
                    a = np.ascontiguousarray(chunk[features],dtype="<f4")
                    a[a==0] = 0
                    times = pd.to_datetime(chunk.Timestamp,format="%d/%m/%Y %H:%M:%S",errors="coerce")
                    possible = np.flatnonzero(np.isfinite(a).all(axis=1) & (a[:,features.index("Flow Duration")]>=0)
                                              & (times.dt.normalize()==date).to_numpy())
                    keep = []
                    for i in possible:
                        key = hashlib.sha256(a[i]).digest()
                        if key not in earlier:
                            owned.add(key)
                            keep.append(i)
                    selected = chunk.iloc[keep]
                    labels = selected.Label if role != "test" else [""] * len(selected)
                    for row, label in zip(selected.index, labels):
                        expected = f"{day},{row+2}"
                        if role != "test":
                            expected += ","+label
                        if membership.readline().rstrip("\n") != expected:
                            raise ValueError("Source membership replay differs")
                    end = offset+len(keep)
                    if a[keep].tobytes() != saved[offset:end].tobytes():
                        raise ValueError("Source feature replay differs")
                    offset = end
            if membership.readline() or offset != len(saved):
                raise ValueError("Extra saved rows")
        summary[role] = offset
        earlier.update(owned)
    save(root/"source-replay.json",dict(rows=summary, verified_sha256=sha(root/"verified.json")))


if __name__ == "__main__":
    recheck(Path(sys.argv[1]))
