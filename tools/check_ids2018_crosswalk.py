"""Audit two compact local IDS2018 crosswalk JSON files without opening either CSV."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


DAYS = {"2018-02-23", "2018-02-28"}
MAX_BYTES = 256 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}")
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
TIME = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])"
)


def fields(record, expected, name):
    if not isinstance(record, dict) or record.keys() != set(expected.split()):
        raise ValueError(f"{name} has unexpected or missing fields")


def source_link(value, name):
    if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
        raise ValueError(f"{name} requires an HTTPS reference")
    try:
        url = urlsplit(value)
        if (url.scheme == "https" and url.hostname and url.port != 0
                and url.username is None and url.password is None):
            return
    except ValueError:
        pass
    raise ValueError(f"{name} requires an HTTPS reference")


def check_scope(scope):
    fields(scope, "day role original corrected", "Scope")
    if not isinstance(scope["day"], str) or scope["day"] not in DAYS or scope["role"] != "assessment":
        raise ValueError("Scope must be an allowed development assessment day and role")
    for version in (scope["original"], scope["corrected"]):
        fields(version, "version sha256", "CSV identity")
        if any(not isinstance(version[key], str) or not pattern.fullmatch(version[key])
               for key, pattern in (("version", VERSION), ("sha256", SHA256))):
            raise ValueError("Invalid CSV version or SHA-256")
    if any(scope["original"][key] == scope["corrected"][key] for key in ("version", "sha256")):
        raise ValueError("Original and corrected CSVs require distinct versions and SHA-256 values")


def moment(value):
    if value is None:
        return None
    if isinstance(value, str) and TIME.fullmatch(value) and not value.endswith("-00:00"):
        try:
            timestamp = value[:-1] + "+00:00" if value.endswith("Z") else value
            return datetime.fromisoformat(timestamp).astimezone(timezone.utc)
        except (ValueError, OverflowError):
            pass
    raise ValueError("Invalid timestamp; require an explicit known UTC offset")


def pointer(value):
    return type(value) is int and value >= 2


def indexed_rows(records, key, columns, name):
    if not isinstance(records, list):
        raise ValueError(f"{name} must be a list")
    indexed = {}
    for record in records:
        fields(record, f"{key} {columns}", name)
        row = record[key]
        if not pointer(row) or row in indexed:
            raise ValueError(f"{name} has an invalid or duplicate row key")
        indexed[row] = record
    return indexed


def candidates(records):
    links = {}
    for row, record in records.items():
        refs = record["corrected_rows"]
        if not isinstance(refs, list) or not all(map(pointer, refs)) or len(refs) != len(set(refs)):
            raise ValueError("Candidate list has an invalid or duplicate corrected pointer")
        links[row] = set(refs)
    return links


def audit(evidence, crosswalk):
    fields(evidence, "scope identity time_source origins corrected_times", "Evidence")
    fields(crosswalk, "scope rows", "Crosswalk")
    check_scope(evidence["scope"])
    if crosswalk["scope"] != evidence["scope"]:
        raise ValueError("Crosswalk scope differs from evidence")
    identity = evidence["identity"]
    fields(identity, "kind source", "Identity evidence")
    if identity["kind"] not in ("packet_membership", "exporter_lineage"):
        raise ValueError("Identity requires independent packet membership or exporter lineage evidence")
    source_link(identity["source"], "Identity evidence")

    origins = indexed_rows(evidence["origins"], "origin_row", "decision_at corrected_rows", "Evidence origins")
    if not origins:
        raise ValueError("Evidence origins cannot be empty")
    submitted = indexed_rows(crosswalk["rows"], "origin_row", "corrected_rows", "Crosswalk rows")
    if submitted.keys() != origins.keys():
        raise ValueError("Crosswalk has missing or foreign origin rows")
    links = candidates(origins)
    if candidates(submitted) != links:
        raise ValueError("Crosswalk has missing or foreign candidate links")
    degrees = Counter(ref for refs in links.values() for ref in refs)

    corrected = indexed_rows(evidence["corrected_times"], "corrected_row", "available_at", "Corrected times")
    if corrected.keys() != degrees.keys():
        raise ValueError("Evidence requires exactly one time record per corrected candidate")
    decisions = {row: moment(record["decision_at"]) for row, record in origins.items()}
    availability = {row: moment(record["available_at"]) for row, record in corrected.items()}
    if evidence["time_source"] is not None or any(
        value is not None for times in (decisions, availability) for value in times.values()
    ):
        source_link(evidence["time_source"], "Time evidence")

    timing = dict(earlier=0, unknown=0, equal=0, later=0)
    for row, refs in links.items():
        if len(refs) != 1:
            continue
        ref = next(iter(refs))
        if degrees[ref] != 1:
            continue
        decision, available = decisions[row], availability[ref]
        if decision is None or available is None:
            timing["unknown"] += 1
        elif available < decision:
            timing["earlier"] += 1
        elif available == decision:
            timing["equal"] += 1
        else:
            timing["later"] += 1

    return dict(
        coverage=dict(expected_origins=len(origins), matched_origins=sum(bool(refs) for refs in links.values())),
        unmatched_origins=sum(not refs for refs in links.values()),
        candidate_links=sum(degrees.values()),
        one_to_many_origins=sum(len(refs) > 1 for refs in links.values()),
        many_to_one_corrected=sum(degree > 1 for degree in degrees.values()),
        label_review_exact_pairs=sum(timing.values()),
        context_timing_on_exact_pairs=timing,
        provenance_verified=False,
        admitted=False,
    )


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def read_json(path, expected=None):
    try:
        if not path.is_file():
            raise ValueError("Input must be a local regular file")
        with path.open("rb") as stream:
            data = stream.read(MAX_BYTES + 1)
    except OSError:
        raise ValueError("Cannot read input JSON") from None
    if len(data) > MAX_BYTES:
        raise ValueError("Input JSON exceeds 256 KiB")
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Evidence SHA-256 mismatch")
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise ValueError("Invalid UTF-8 JSON") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("crosswalk", type=Path)
    parser.add_argument("--evidence-sha256", required=True, help="Expected digest obtained independently")
    args = parser.parse_args(argv)
    try:
        if not SHA256.fullmatch(args.evidence_sha256):
            raise ValueError("Invalid expected evidence SHA-256")
        result = audit(read_json(args.evidence, args.evidence_sha256), read_json(args.crosswalk))
    except ValueError as error:
        parser.exit(2, f"IDS2018 crosswalk rejected: {error}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
