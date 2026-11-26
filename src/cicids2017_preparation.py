"""Immutable completed-flow preparation for the S8.2 protocol."""
import hashlib
import itertools
import json
import time
import zipfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from audit_cicids2017 import CHUNK_SIZE, QUALITY_KEYS, quality_chunk
from experiment_tracking import file_sha256
from utils import PROJECT_ROOT, load_json, save_json

CONFIG = PROJECT_ROOT / "configs/cicids2017_s8_protocol_v1.json"
CONFIG_SHA = "bc9e89bd3350e5a1e5cf064a0833e9803f717dbe0daf4c748ad32562c433191e"
ROLES = ("train", "validation", "test")
# Member index dereferences the exact CSV digest in the sealed source manifest.
ID = np.dtype([("member", "u1"), ("line", "<u4")])
MEMBERSHIP = np.dtype(ID.descr + [("family", "u1"), ("group", "<i4"), ("status", "u1")])
STATES = ("retained", "quality_excluded", "earlier_role")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def feature_unit(name):
    if name == "Flow Duration" or "IAT" in name or name.startswith(("Active ", "Idle ")):
        return "microseconds"
    if name == "Packet Length Variance":
        return "bytes^2"
    if name == "Flow Bytes/s" or "Bulk Rate" in name:
        return "bytes/second"
    if "Packets/s" in name:
        return "packets/second"
    if name == "Down/Up Ratio":
        return "ratio"
    if "Flags" in name or "Flag Count" in name:
        return "count"
    if ("Packets" in name and "Length" not in name) or name == "act_data_pkt_fwd":
        return "packets"
    return "bytes"


def protocol():
    require(file_sha256(CONFIG) == CONFIG_SHA, "Changed registered protocol")
    cfg = load_json(CONFIG)
    manifest = PROJECT_ROOT / cfg["source"]["manifest"]
    require(file_sha256(manifest) == cfg["source"]["manifest_sha256"], "Changed intake manifest")
    for name, version in (("numpy", np.__version__), ("pandas", pd.__version__), ("sklearn", sklearn.__version__)):
        require(cfg["runtime"][name] == version, f"Unexpected {name} version")
    return cfg, load_json(manifest)


def ordered_files(cfg, manifest):
    files = manifest["files"]
    members = [member for role in ROLES for member in cfg["split"][role]["members"]]
    require(members == [f["member"] for f in files], "Member order differs from registered chronology")
    require([f["capture_date"] for f in files] == sorted(f["capture_date"] for f in files), "Capture day order")
    for f in files:
        require(f["member"] in cfg["split"][f["split"]]["members"], "Wrong role")
    return files


def validate_header(raw, expected):
    require(raw.rstrip(b"\r\n").decode("latin1").split(",") == expected, "Changed source header/order")


def project(frame, valid, positions):
    values = frame.iloc[valid, positions].to_numpy(dtype=np.float64)
    matrix = np.ascontiguousarray(values, dtype="<f4")
    require(np.isfinite(matrix).all(), "Non-finite feature after float32 cast")
    matrix[matrix == 0] = 0
    return matrix


def assign_groups(matrix, role, lookup, owners):
    ids = np.empty(len(matrix), dtype="<i4")
    keep = np.empty(len(matrix), dtype=bool)
    for i, row in enumerate(matrix):
        value = row.tobytes()
        key = (hashlib.sha256(value).digest(), value)
        group = lookup.get(key)
        if group is None:
            group = len(owners)
            lookup[key] = group
            owners.append(role)
        ids[i] = group
        keep[i] = owners[group] == role
    return ids, keep


def process_file(archive, info, header, positions, families, member, role, lookup, owners, out):
    audit = dict(cells_by_position={key: Counter() for key in QUALITY_KEYS},
                 rows_by_issue=Counter(dict.fromkeys(QUALITY_KEYS, 0)))
    extrema = [[np.inf, -np.inf] for _ in header[:-1]]
    census = {name: Counter() for name in info["labels"]}
    line = 2
    digest = hashlib.sha256()
    with archive.open(info["member"]) as stream:
        first = stream.readline()
        validate_header(first, header)
        digest.update(first)
        for chunk in iter(lambda: list(itertools.islice(stream, CHUNK_SIZE)), []):
            digest.update(b"".join(chunk))
            rows = [r.rstrip(b"\r\n") for r in chunk]
            require(all(r.count(b",") == len(header)-1 for r in rows), "Wrong row width")
            frame, invalid = quality_chunk(rows, header, audit, extrema)
            labels = frame.iloc[:, -1]
            require(set(labels.unique()) <= info["labels"].keys(), "Unknown/empty label or repeated header")
            valid = np.flatnonzero(~invalid)
            matrix = project(frame, valid, positions)
            groups, keep = assign_groups(matrix, role, lookup, owners)
            meta = np.empty(len(rows), dtype=MEMBERSHIP)
            meta["member"] = member
            meta["line"] = np.arange(line, line + len(rows))
            meta["family"] = labels.map(families)
            meta["group"] = -1
            meta["group"][valid] = groups
            meta["status"] = 1
            meta["status"][valid] = np.where(keep, 0, 2)
            meta.tofile(out["membership"])
            selected = meta[valid[keep]]
            ids = np.empty(len(selected), dtype=ID)
            for field in ID.names:
                ids[field] = selected[field]
            ids.tofile(out["ids"])
            (selected["family"] != families["BENIGN"]).astype("u1").tofile(out["y"])
            matrix[keep].tofile(out["X"])
            for name in labels.unique():
                counts = np.bincount(meta["status"][labels.to_numpy() == name], minlength=3)
                census[name].update(dict(zip(STATES, map(int, counts))))
            line += len(rows)
    require(line-2 == info["rows_after_header"] and digest.hexdigest() == info["sha256"], "Member identity")
    require({k: sum(v.values()) for k,v in census.items()} == info["labels"], "Family support mismatch")
    require(audit["rows_by_issue"] == info["rows_by_issue"] and
            json.loads(json.dumps(audit["cells_by_position"])) == info["cells_by_position"],
            "Numeric census differs from intake")
    require(not audit["rows_by_issue"]["repeated_column_disagreement"], "Header length disagreement")
    return {name: {"raw": sum(count.values()), **count} for name, count in census.items()}


def census_groups(folder, ngroups, families):
    totals = {}
    retained = {}
    for role in ROLES:
        meta = np.fromfile(folder / role / "membership.bin", dtype=MEMBERSHIP)
        totals[role] = {}
        for stage, mask in (("eligible", meta["status"] != 1), ("retained", meta["status"] == 0)):
            rows = meta[mask]
            groups = rows["group"]
            bits = np.zeros(ngroups, dtype=np.uint32)
            np.bitwise_or.at(bits, groups, np.left_shift(np.uint32(1),rows["family"].astype("u4")))
            mixed = (bits & (bits - 1)) != 0
            binary = mixed & ((bits & (1 << families["BENIGN"])) != 0)
            keys = np.flatnonzero(bits)
            totals[role][stage] = dict(rows=len(rows), distinct=len(keys), repeats=len(rows)-len(keys),
                conflicting_family_keys=int(mixed.sum()), conflicting_family_rows=int(mixed[groups].sum()),
                conflicting_binary_keys=int(binary.sum()), conflicting_binary_rows=int(binary[groups].sum()))
            if stage == "retained":
                retained[role] = keys
    overlaps = {f"{a}/{b}": len(np.intersect1d(retained[a], retained[b], assume_unique=True))
                for a,b in itertools.combinations(ROLES,2)}
    require(not any(overlaps.values()), "Retained model inputs overlap")
    return totals, overlaps


def seal(folder):
    files = {p.relative_to(folder).as_posix(): file_sha256(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and not p.name.startswith(".") and p.name != "complete.json"}
    save_json({"files": files}, folder / "complete.json")


def prepare(archive_path, folder):
    start = time.monotonic()
    cfg, manifest = protocol()
    require(file_sha256(archive_path) == manifest["archive_sha256"], "Wrong source ZIP")
    folder.mkdir()
    files = ordered_files(cfg, manifest)
    names = sorted({name for f in files for name in f["labels"]})
    families = {name: i for i,name in enumerate(names)}
    lookup, owners, census = {}, bytearray(), {}
    positions = np.asarray(cfg["inputs"]["positions"])-1
    with zipfile.ZipFile(archive_path) as archive:
        for role_id, role in enumerate(ROLES):
            root = folder / role
            root.mkdir()
            with ExitStack() as stack:
                out = {name: stack.enter_context((root / (name+".bin")).open("xb"))
                       for name in ("membership","X","ids","y")}
                for member, info in enumerate(files):
                    if info["split"] == role:
                        census[info["member"]] = process_file(archive, info, manifest["columns_in_order"],
                            positions, families, member, role_id, lookup, owners, out)
                        print("Prepared", info["member"], flush=True)
    ngroups = len(owners)
    del lookup, owners
    counts, overlaps = census_groups(folder, ngroups, families)
    for role in ROLES:
        y = np.fromfile(folder/role/"y.bin", dtype="u1")
        require(len(y) == counts[role]["retained"]["rows"], "Misaligned targets")
        if role != "test":
            require(y.min() == 0 and y.max() == 1, "Missing development class")
        if role == "train":
            require((y == 0).sum() >= 1024, "Insufficient IF training support")
    save_json(dict(protocol_sha256=CONFIG_SHA, inputs=cfg["inputs"], family_codes=families,
        units=[feature_unit(name) for name in cfg["inputs"]["feature_names"]],
        members=[{k:f[k] for k in ("member","sha256","day","capture_date","split")} for f in files],
        membership_dtype=MEMBERSHIP.descr,id_dtype=ID.descr,status_codes=STATES,
        census=census,groups=counts,retained_overlap=overlaps,seconds_before_seal=time.monotonic()-start),
        folder/"preparation.json")
    seal(folder)
