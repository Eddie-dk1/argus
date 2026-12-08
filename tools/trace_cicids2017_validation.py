"""Reproduce the first true positive of the published S8.4 HGB42 validation run."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import struct
import zipfile

import joblib
import numpy as np

from audit_cicids2017 import QUALITY_KEYS, quality_chunk
from cicids2017_comparison import predict
from cicids2017_control import load_role, state_for
from cicids2017_preparation import CONFIG_SHA, ordered_files, project, protocol, require, validate_header
from experiment import verify
from experiment_tracking import file_sha256
from utils import PROJECT_ROOT

PUBLICATION = PROJECT_ROOT / "results/cicids2017_s8_comparison_v1/results.json"
SEAL = "f451b86d936645398a2eedadc11eaf43c5e9b5f22e76f315f23af72c0dd6d48a"
PREPARATION = "b67cb3d896e3a752f1a6a58522a1404f1f4b990837d068d1a8356dc17723c4ea"


def csv_record(path, member, line, header):
    require(member["split"] == "validation" and member["capture_date"] == "2017-07-06",
            "Only Thursday validation is permitted")
    require(2 <= line <= member["rows_after_header"] + 1, "Invalid physical CSV line")
    with zipfile.ZipFile(path) as archive, archive.open(member["member"]) as stream:
        validate_header(stream.readline(), header)
        for _ in range(2, line):
            require(bool(stream.readline()), "Line outside CSV")
        offset = stream.tell()
        row = stream.readline().rstrip(b"\r\n")
    require(row.count(b",") == len(header) - 1, "Unexpected CSV width")
    return offset, row


def validation_input(raw, header, inputs):
    positions = [pos - 1 for pos in inputs["positions"]]
    require(len(set(positions)) == len(positions) == 76
            and set(positions) == set(range(len(header))) - {0, 55, len(header) - 1}
            and [header[pos].strip() for pos in positions] == inputs["feature_names"],
            "Unexpected feature contract")
    report = dict(cells_by_position={key: Counter() for key in QUALITY_KEYS}, rows_by_issue=Counter())
    frame, invalid = quality_chunk([raw], header, report, [[np.inf, -np.inf] for _ in header[:-1]])
    require(not invalid[0], "Source row fails the registered quality filter")
    row = project(frame, [0], positions)
    fields = raw.decode("latin1").split(",")
    values = [float(fields[pos]) for pos in positions]
    independent = struct.pack("<76f", *(0.0 if value == 0 else value for value in values))
    # Also clear negative zero from values rounded to zero by the float32 cast.
    independent = struct.pack("<76f", *(0.0 if value == 0 else value
                                        for value in struct.unpack("<76f", independent)))
    require(row.tobytes() == independent and not np.signbit(row[row == 0]).any(),
            "Independent feature bytes differ")
    return row, fields[-1], int(np.count_nonzero(row == -1))


def trace(base, archive):
    freeze = json.loads(PUBLICATION.read_bytes())["freeze"]
    entries = [run for run in freeze["runs"] if run["seed"] == 42]
    require(freeze["winner"] == "hgb" and len(entries) == 1 and entries[0]["seal"] == SEAL
            and freeze["preparation"] == PREPARATION and freeze["protocol"] == CONFIG_SHA,
            "Unexpected published freeze")
    run = base / "comparison/hgb42"
    prep = base / "preparation"
    require(file_sha256(run / "complete.json") == SEAL
            and file_sha256(prep / "complete.json") == PREPARATION, "Changed published seal")
    manifest = verify(run, ["validation.json", "validation_predictions.npz"])
    validation = json.loads((run / "validation.json").read_bytes())
    threshold = entries[0]["threshold"]
    require(validation["seed"] == 42 and validation["threshold"] == threshold, "Changed validation threshold")

    cfg, intake = protocol()
    _, state = state_for(prep)
    sources = ordered_files(cfg, intake)
    require(file_sha256(archive) == intake["archive_sha256"], "Wrong source ZIP")
    matrix, truth, ids, family = load_role(prep, "validation", state)
    with np.load(run / "validation_predictions.npz", allow_pickle=False) as saved:
        require(all(np.array_equal(saved[k], expected) for k, expected in
                    (("ids", ids), ("y", truth), ("family", family))), "Saved role order differs")
        scores, alarms = saved["scores"], saved["prediction"]
    require(scores.shape == truth.shape and np.isfinite(scores).all()
            and np.array_equal(alarms, scores >= threshold), "Inconsistent saved decisions")
    hits = np.flatnonzero((truth == 1) & alarms)
    require(hits.size > 0, "No TP on Thursday validation")
    index = int(hits[0])
    member, line = (int(ids[index][key]) for key in ("member", "line"))
    source = sources[member]
    require(all(source[key] == state["members"][member][key]
                for key in ("member", "sha256", "split", "capture_date")), "Member identity differs")
    offset, raw = csv_record(archive, source, line, intake["columns_in_order"])
    projected, label, sentinel_count = validation_input(raw, intake["columns_in_order"], cfg["inputs"])
    require(state["family_codes"].get(label) == int(family[index]) and label != "BENIGN",
            "Source label disagrees with saved truth")
    require(projected.tobytes() == matrix[index].tobytes(), "Prepared input bytes differ")

    model_bytes = (run / "model.joblib").read_bytes()
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    require(model_sha == manifest["model.joblib"], "Model hash differs from published seal")
    model = joblib.load(io.BytesIO(model_bytes))
    score = float(predict(model, "hgb", projected)[0])
    require(score == scores[index] and (score >= threshold) == alarms[index], "Frozen decision differs")
    return dict(role="Thursday validation (calibration)", seed=42, retained_row=index + 1,
                csv_member=member, csv_line=line, uncompressed_offset=offset,
                source_zip_sha256=intake["archive_sha256"], model_sha256=model_sha,
                input_sha256=hashlib.sha256(projected.tobytes()).hexdigest(),
                sentinel_count=sentinel_count, truth=1, score=score,
                saved_score=float(scores[index]), operator=">=", threshold=threshold, decision=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("s8_directory", type=Path)
    parser.add_argument("source_zip", type=Path)
    args = parser.parse_args()
    print(json.dumps(trace(args.s8_directory, args.source_zip), indent=2))
