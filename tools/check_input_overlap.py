"""Compare exact post-transform model inputs across disjoint roles."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def row_hashes(values):
    """Preserve precision, canonicalize signed zero and byte order, omit all metadata."""
    keys = set()
    for offset in range(0, len(values), 16384):
        block = np.array(values[offset:offset+16384], dtype=values.dtype.newbyteorder("<"),
                         order="C", copy=True)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite model input")
        block[block == 0] = 0
        keys.update(hashlib.sha256(row).digest() for row in block)
    return keys


def intersections(parts):
    return {f"{a}/{b}": len(parts[a] & parts[b]) for a, b in combinations(parts, 2)}


def audit_arrays(paths):
    if len(paths) < 2:
        raise ValueError("At least two roles required")
    parts = {}
    schema = None
    for role, path in paths.items():
        x = np.load(path, mmap_mode="r", allow_pickle=False)
        if x.ndim < 2 or not x.size or x.dtype.kind not in "iuf":
            raise ValueError("Expected nonempty numeric model tensor")
        current = (x.shape[1:], x.dtype.newbyteorder("<"))
        if schema is not None and current != schema:
            raise ValueError("Role tensor shape or precision differs")
        schema = current
        parts[role] = row_hashes(x)
    return intersections(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", nargs=2, action="append", required=True, metavar=("NAME", "INPUT.npy"))
    args = parser.parse_args()
    paths = {role: Path(path) for role, path in args.role}
    if len(paths) != len(args.role):
        parser.error("Duplicate role")
    shared = audit_arrays(paths)
    print(json.dumps(shared, indent=2))
    raise SystemExit(int(any(shared.values())))
