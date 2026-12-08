"""Replay CERT #11 split sensitivity from sealed calibration only."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from tools.cert_stratified_threshold import PRIMARY_PROFILE, choose, identities, require

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/experiments/s6_step2_E5302A11CF16482194CC6D131563AB94/sealed"
REPLAY = ROOT / "output/plan-fix-11/study/42"
DAILY = "cert_days_2ccb63d841e14a84940cc01a16c1a9f2"
SALT = "argus-cert-cal-sensitivity-v1:"
CALIBRATION_SHA256 = (
    "63fbfb2a77fb44454d467d114d13ed61c9c79e2e23437dcf3a5d1eb67ef7aabd",
    "2775ae8d6f6d0341dce6b5474039a52c50a1b1cccc168f273ef16a5dc2c6ebe4",
    "c2c03a506e33b027aead81c693810677a7cf79617bd2ca73e1408d05d9b99337",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, digest):
    data = path.read_bytes()
    require(sha(data) == digest, f"SHA-256 mismatch: {path.name}")
    return data


def sealed_json(path, digest):
    return json.loads(verified(path, digest))


def strata_for(groups, prefix):
    names = {group.encode("utf-8") for group in groups}
    prefix = prefix.encode("utf-8")
    ordered = sorted(names, key=lambda group: (hashlib.sha256(prefix + group).hexdigest(), group))
    sides = {group.decode("utf-8"): idx % 2 for idx, group in enumerate(ordered)}
    return np.array([sides[group] for group in groups]), sides


def order_statistic_cut(y, scores, strata):
    """The first disallowed background score in each stratum bounds all alerts."""
    barrier = -np.inf
    for side in set(strata):
        background = np.sort(scores[(y == 0) & (strata == side)])
        require(len(background) > 0, "Empty background stratum")
        barrier = max(barrier, background[-(len(background) // 1000 + 1)])
    allowed_positive = scores[(y == 1) & (scores > barrier)]
    return float(allowed_positive.min() if allowed_positive.size else np.nextafter(scores.max(), np.inf))


def matrix(y, scores, cut):
    alerted = scores >= cut
    return [[int(np.count_nonzero((y == truth) & (alerted == decision)))
             for decision in (False, True)] for truth in (0, 1)]


def replay(y, scores, groups, prefix, official_b=None):
    a, b, audit = choose(y, scores, [prefix + group for group in groups])
    strata, sides = strata_for(groups, prefix)
    require(a == order_statistic_cut(y, scores, np.zeros(len(y), dtype=int)),
            "Independent A cutoff disagrees")
    require(b == order_statistic_cut(y, scores, strata), "Independent B cutoff disagrees")
    counts_a, counts_b = matrix(y, scores, a), matrix(y, scores, b)
    for side, part in enumerate(audit):
        selected = strata == side
        local_a = matrix(y[selected], scores[selected], a)[0]
        local_b = matrix(y[selected], scores[selected], b)[0]
        require(part == dict(groups=list(sides.values()).count(side), background=sum(local_b),
                             budget=sum(local_b) // 1000, fp_A=local_a[1], fp_B=local_b[1])
                and part["fp_B"] <= part["budget"], "Independent stratum counts disagree")
        if official_b is not None:
            part["fp_official_B"] = matrix(y[selected], scores[selected], official_b)[0][1]
    result = dict(A=a, B=b, matrix_A=counts_a, matrix_B=counts_b, strata=audit)
    if official_b is not None:
        result["official_B_within_split_budget"] = all(p["fp_official_B"] <= p["budget"] for p in audit)
        result["same_decisions_as_official_B"] = bool(np.array_equal(scores >= b, scores >= official_b))
    return result


def baseline(fold, accounts, summary, barrier, s6_barrier):
    key = f"hgb_rolling_seed42_fold{fold}"
    freeze = sealed_json(REPLAY / str(fold) / "frozen.json", barrier[str(fold)])
    job = STUDY / "jobs" / (key + "_inner_winner")
    historical = sealed_json(job / "frozen.json", s6_barrier[key + ":inner_winner"])
    variant = ("Q1", "Q3", "Q1")[fold - 1]
    require(freeze == summary["trials"]["42"]["folds"][fold - 1]["freeze"]
            and freeze["seed"] == 42 and freeze["fold"] == fold and freeze["operator"] == ">="
            and freeze["variant"] == historical["variant"] == variant
            and freeze["model_sha256"] == historical["model_sha256"], "Unexpected frozen job")
    data = verified(job / "calibration.npz", CALIBRATION_SHA256[fold - 1])
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        require(sorted(arrays.files) == ["item_ids", "scores", "y"], "Unexpected calibration fields")
        ids, y, scores = (arrays[name] for name in ("item_ids", "y", "scores"))
    rows = freeze["input_seals"]["validation"]["matrix_rows"]
    require(ids.shape == y.shape == scores.shape == (rows,) and ids.dtype.kind == "U"
            and y.dtype == "<i8" and scores.dtype == "<f8" and set(np.unique(y)) == {0, 1}
            and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
            and len(set(ids)) == rows, "Invalid calibration arrays")
    require(sha(json.dumps(ids.tolist(), ensure_ascii=False, separators=(",", ":")).encode())
            == freeze["calibration_order"], "Calibration order mismatch")
    _, groups = identities(ids, accounts)
    require(all(groups), "Empty calibration group")
    result = replay(y, scores, groups, "")
    require((result["A"], result["B"], result["strata"]) == (freeze["A"], freeze["B"], freeze["strata"]),
            "Official #11 cutoffs or budgets did not replay")
    for arm in ("A", "B"):
        require(result[f"matrix_{arm}"] == freeze["calibration"][arm]["confusion_matrix"],
                "Official #11 calibration matrix did not replay")
    a = historical["profiles"][PRIMARY_PROFILE]
    background = sum(result["matrix_A"][0])
    require(result["A"] == a["threshold"] and result["matrix_A"] == a["calibration_metrics"]["confusion_matrix"]
            and background == a["calibration_background_count"]
            and background // 1000 == a["calibration_maximum_fp"], "Historical A did not replay")
    result.update(fold=fold, variant=variant, calibration_sha256=CALIBRATION_SHA256[fold - 1],
                  order_sha256=freeze["calibration_order"], background_budget=background // 1000)
    return y, scores, groups, result


def run(processed):
    summary = sealed_json(ROOT / "results/cert_stratified_threshold_v1/summary.json",
                          "3e0f03aa504336c08bb1dcad70deff507bf8c4b49e7d7ddc7a335eedab245ad8")
    barrier = sealed_json(REPLAY / "barrier.json",
                          "eac956a4d535b691d84f16225407628e0f40ac0c01dc2ad463b62c9cbb814cbd")
    s6_barrier = sealed_json(STUDY / "outer_barrier.json",
                             "d08264b85702fb77803880f315d97916d724d817b48515eb415bcf965c38f6ae")
    daily = processed / DAILY
    manifest = sealed_json(daily / "complete.json",
                           "784b9271685251aecf2124955a4f1469263825cb12368220cb00d45d0bcb86e6")
    accounts = sealed_json(daily / "account_split.json", manifest["files"]["account_split.json"])["accounts"]
    frozen_folds = [baseline(fold, accounts, summary, barrier, s6_barrier) for fold in (1, 2, 3)]
    result = []
    for y, scores, groups, official in frozen_folds:
        variants = [dict(index=i, **replay(y, scores, groups, f"{SALT}{i}:", official["B"]))
                    for i in range(16)]
        result.append(dict(official=official, variants=variants))
    return dict(seed=42, folds=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", required=True, type=Path)
    try:
        result = run(parser.parse_args().processed)
    except KeyError:
        parser.exit(1, "Missing field or account in a sealed calibration source\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
