"""Compare aggregate CERT answer-key coverage without extracting incident files."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile


PUBLISHER_MD5 = "c0c96eaa06915e417504f932756f58d8"
PUBLISHER_BYTES = 1254678
CHANNELS = {"logon", "device", "file", "http", "email"}


def audit(path):
    blob = path.read_bytes()
    if len(blob) != PUBLISHER_BYTES or hashlib.md5(blob).hexdigest() != PUBLISHER_MD5:
        raise ValueError("Answer archive differs from the publisher metadata")
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:bz2") as archive:
        files = defaultdict(list)
        for member in archive:
            if member.isfile():
                files[PurePosixPath(member.name).name].append(member)

        def contents(name):
            if len(files[name]) != 1:
                raise ValueError("Missing or ambiguous answer member")
            return archive.extractfile(files[name][0]).read()

        def csv_stream(raw):
            return io.StringIO(raw.decode("utf-8-sig"), newline="")

        rows = list(csv.DictReader(csv_stream(contents("insiders.csv"))))
        sets, results = [], {}
        for release in ("4.2", "5.2"):
            index = [row for row in rows if row["dataset"] == release]
            scenario = [row for row in index if row["scenario"] == "3"]
            detail_names = {row["details"] for row in scenario}
            if len(scenario) != 10 or len(detail_names) != len(scenario):
                raise ValueError("Unexpected scenario-3 index")
            raw_hashes, ids, source_ids = set(), set(), set()
            widths = Counter()
            for name in detail_names:
                detail = contents(name)
                raw_hashes.add(hashlib.sha256(detail).digest())
                for row in csv.reader(csv_stream(detail)):
                    if not row:
                        continue
                    if len(row) < 2 or row[0] not in CHANNELS or not row[1]:
                        raise ValueError("Unexpected answer detail format")
                    channel, event_id = row[:2]
                    widths[f"{channel}/{len(row)}"] += 1
                    ids.add(event_id)
                    source_ids.add((channel, event_id))
            actors = {row["user"] for row in index}
            actors3 = {row["user"] for row in scenario}
            sets.append(dict(actors=actors, scenario3_actors=actors3, detail_ids=detail_names,
                             whole_detail_sha256=raw_hashes, event_ids=ids, source_event_ids=source_ids))
            results[release] = dict(scenarios=dict(sorted(Counter(row["scenario"] for row in index).items())),
                                    **{k: len(v) for k, v in sets[-1].items()},
                                    detail_rows_by_channel_and_width=dict(sorted(widths.items())))
    overlap = {name: len(values & sets[1][name]) for name, values in sets[0].items()}
    return dict(archive_sha256=hashlib.sha256(blob).hexdigest(), releases=results, exact_overlap=overlap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.archive), indent=2))
    except (OSError, KeyError, ValueError, tarfile.TarError):
        raise SystemExit("CERT answer archive check stopped: invalid archive or binding") from None
