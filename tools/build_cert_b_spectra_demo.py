"""Build a temporary Spectra bundle from the pinned CERT S6 Q1/B calibration."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np

from spectra_overview import PROJECT, overview


JOB = "hgb_rolling_seed42_fold3"
STUDY = "results/experiments/s6_step2_E5302A11CF16482194CC6D131563AB94/sealed"
INPUTS = {
    "summary": ("results/cert_stratified_threshold_v1/summary.json",
                "3e0f03aa504336c08bb1dcad70deff507bf8c4b49e7d7ddc7a335eedab245ad8"),
    "barrier": ("output/plan-fix-11/study/42/barrier.json",
                "eac956a4d535b691d84f16225407628e0f40ac0c01dc2ad463b62c9cbb814cbd"),
    "freeze": ("output/plan-fix-11/study/42/3/frozen.json",
               "750c92ca8980a6a65044ec1b412f21aef54587f243aae75f3472236263d4e18c"),
    "bindings": ("configs/cert_s6_fit_bindings_v2.json",
                 "20e30624bfa3c1327b57b40cfe13544ae0ab51ef785e0784e1fa43f37a6edd06"),
    "calibration": (f"{STUDY}/jobs/{JOB}_inner_winner/calibration.npz",
                    "c2c03a506e33b027aead81c693810677a7cf79617bd2ca73e1408d05d9b99337"),
}
THRESHOLD = 0.7643881257889428
MATRIX = [[26112, 16], [26, 66]]
MAX_INPUT_BYTES = 1 << 20


class DemoError(ValueError):
    """A fixed diagnostic safe to print without including source values."""


def verified(root, name):
    relative, expected = INPUTS[name]
    path = root / relative
    try:
        if path.resolve() != path or not path.is_file():
            raise OSError
        with path.open("rb") as stream:
            data = stream.read(MAX_INPUT_BYTES + 1)
    except OSError:
        raise DemoError(f"{name}: pinned input unavailable") from None
    if len(data) > MAX_INPUT_BYTES or hashlib.sha256(data).hexdigest() != expected:
        raise DemoError(f"{name}: pinned SHA-256 mismatch")
    return data


def calibration(root, freeze):
    with np.load(io.BytesIO(verified(root, "calibration")), allow_pickle=False) as archive:
        if set(archive.files) != {"item_ids", "y", "scores"} or len(archive.files) != 3:
            raise DemoError("calibration: unexpected fields")
        ids, labels, scores = (archive[k] for k in ("item_ids", "y", "scores"))
    count = freeze["input_seals"]["validation"]["matrix_rows"]
    if (ids.shape != (count,) or labels.shape != ids.shape or scores.shape != ids.shape
            or ids.dtype.kind != "U" or labels.dtype != np.dtype("<i8") or scores.dtype != np.dtype("<f8")
            or np.any(ids == "") or len(set(ids.tolist())) != count
            or not np.isin(labels, (0, 1)).all()
            or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all()):
        raise DemoError("calibration: invalid shape, dtype or values")
    order = json.dumps(ids.tolist(), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(order).hexdigest() != freeze["calibration_order"]:
        raise DemoError("calibration: row order differs from freeze")

    decisions = scores >= THRESHOLD
    # Check all four cells independently of the Spectra reader's bincount.
    counts = [[int(np.count_nonzero((labels == truth) & (decisions == alert)))
               for alert in (False, True)] for truth in (0, 1)]
    if counts != MATRIX or counts != freeze["calibration"]["B"]["confusion_matrix"]:
        raise DemoError("calibration: confusion matrix differs from the frozen profile")
    return labels, scores, decisions


def build(root, output):
    parent = output.parent.resolve(strict=True)
    temp_roots = (Path("/tmp").resolve(), Path(tempfile.gettempdir()).resolve())
    if not any(parent.is_relative_to(base) for base in temp_roots):
        raise DemoError("output must be inside a temporary directory")
    output = parent / output.name
    if output.exists() or output.is_symlink():
        raise DemoError("output already exists")

    root = root.resolve()
    summary, barrier, freeze, bindings = (
        json.loads(verified(root, name)) for name in ("summary", "barrier", "freeze", "bindings")
    )
    saved = summary["trials"]["42"]["folds"][2]
    if (barrier["3"] != INPUTS["freeze"][1] or freeze != saved["freeze"]
            or (freeze["seed"], freeze["fold"], freeze["variant"], freeze["operator"], freeze["B"])
            != (42, 3, "Q1", ">=", THRESHOLD)):
        raise DemoError("profile B: freeze differs from the published calibration")
    labels, scores, decisions = calibration(root, freeze)
    records = {
        "status.json": {"status": "complete"},
        "contract.json": {"scenario": "cert_r4_2", "preparation_id": bindings["controls"][JOB]["preparation"],
                          "decision_operator": freeze["operator"]},
        "lineage.json": {"model": "hist_gradient_boosting", "no_refit": True, "calibration_only": True},
        "operating_points.json": {"B": {"threshold": THRESHOLD, "calibration_metrics": freeze["calibration"]["B"]}},
    }

    output.mkdir(mode=0o700)
    created = []
    try:
        files = {}
        for name in (*records, "predictions_calibration.npz", "complete.json"):
            path = output / name
            with path.open("xb") as stream:
                created.append(path)
                if name == "predictions_calibration.npz":
                    local_ids = np.array([f"row-{i}" for i in range(1, len(labels) + 1)])
                    np.savez_compressed(stream, item_ids=local_ids, y=labels, scores=scores, B=decisions)
                else:
                    value = {"files": files} if name == "complete.json" else records[name]
                    stream.write((json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode())
            if name != "complete.json":
                files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return overview(parent, (output.name, output, None))
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        output.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory under the system temporary directory or /tmp")
    args = parser.parse_args(argv)
    try:
        result = build(PROJECT, args.output)
    except DemoError as error:
        parser.exit(2, f"CERT demo rejected: {error}\n")
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile):
        parser.exit(2, "CERT demo rejected: unreadable inputs or output conflict\n")
    stats = result["profiles"]["B"]
    print(f"CERT S6 Q1/B calibration: {stats['tp']} TP, {stats['fp']} FP, "
          f"{stats['fn']} FN, {stats['tn']} TN")


if __name__ == "__main__":
    main()
