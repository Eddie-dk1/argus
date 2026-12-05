import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.check_ids2018_crosswalk import audit, moment


ROOT = Path(__file__).resolve().parents[1]


def fixture():
    scope = dict(day="2018-02-28", role="assessment",
                 original=dict(version="synthetic-v1", sha256="1" * 64),
                 corrected=dict(version="synthetic-v2", sha256="2" * 64))
    links = {2: [13, 14], 3: [15], 4: [15], 5: [], 6: [16], 7: [17], 8: [18], 9: [19]}
    evidence = dict(
        scope=scope,
        identity=dict(kind="packet_membership", source="https://example.invalid/fixture/identity"),
        time_source="https://example.invalid/fixture/time",
        origins=[dict(origin_row=row, decision_at="2018-02-28T00:00:00Z", corrected_rows=refs)
                 for row, refs in links.items()],
        corrected_times=[
            dict(corrected_row=row, available_at=value) for row, value in {
                13: None, 14: None, 15: None,
                16: "2018-02-28T02:59:59.999999+03:00",
                17: "2018-02-27T23:00:00-01:00",
                18: None,
                19: "2018-02-27T23:00:00.000001-01:00",
            }.items()
        ],
    )
    crosswalk = dict(scope=scope, rows=[dict(origin_row=row, corrected_rows=refs) for row, refs in links.items()])
    return copy.deepcopy(evidence), copy.deepcopy(crosswalk)


class CrosswalkTest(unittest.TestCase):
    def setUp(self):
        self.evidence, self.crosswalk = fixture()

    def test_exact_aggregates_and_order_invariance(self):
        expected = dict(coverage=dict(expected_origins=8, matched_origins=7), unmatched_origins=1,
                        candidate_links=8, one_to_many_origins=1, many_to_one_corrected=1,
                        label_review_exact_pairs=4,
                        context_timing_on_exact_pairs=dict(earlier=1, unknown=1, equal=1, later=1),
                        provenance_verified=False, admitted=False)
        self.assertEqual(audit(self.evidence, self.crosswalk), expected)
        self.evidence["origins"].reverse()
        self.evidence["corrected_times"].reverse()
        self.crosswalk["rows"][0]["corrected_rows"].reverse()
        self.crosswalk["rows"].reverse()
        self.assertEqual(audit(self.evidence, self.crosswalk), expected)

    def test_rejects_missing_extra_and_duplicate_records_or_links(self):
        changes = (
            (lambda rows: rows.pop(), "missing or foreign origin"),
            (lambda rows: rows.append(dict(origin_row=30, corrected_rows=[])), "missing or foreign origin"),
            (lambda rows: rows.append(rows[0]), "duplicate row key"),
            (lambda rows: rows[0]["corrected_rows"].pop(), "missing or foreign candidate"),
            (lambda rows: rows[0]["corrected_rows"].append(20), "missing or foreign candidate"),
            (lambda rows: rows[0]["corrected_rows"].append(13), "duplicate corrected pointer"),
            (lambda rows: rows[0].update(origin_row=True), "invalid or duplicate row key"),
        )
        for change, error in changes:
            with self.subTest(error=error):
                walk = copy.deepcopy(self.crosswalk)
                change(walk["rows"])
                with self.assertRaisesRegex(ValueError, error):
                    audit(self.evidence, walk)
        self.evidence["corrected_times"].pop()
        with self.assertRaisesRegex(ValueError, "exactly one time record"):
            audit(self.evidence, self.crosswalk)

    def test_rejects_fields_that_could_hide_a_label_or_key(self):
        for name in ("Label", "target", "family", "Timestamp", "Dst Port"):
            with self.subTest(name=name):
                walk = copy.deepcopy(self.crosswalk)
                walk["rows"][0][name] = 0
                with self.assertRaisesRegex(ValueError, "unexpected or missing fields"):
                    audit(self.evidence, walk)
        self.evidence["origins"][0]["corrected_rows"][0] = {"row": 13, "label": 0}
        with self.assertRaisesRegex(ValueError, "invalid or duplicate corrected pointer"):
            audit(self.evidence, self.crosswalk)

    def test_scope_and_identity_are_required(self):
        for key, value in (("role", "test"), ("role", "calibration"), ("day", "2018-03-01")):
            with self.subTest(key=key, value=value):
                evidence = copy.deepcopy(self.evidence)
                evidence["scope"][key] = value
                with self.assertRaisesRegex(ValueError, "allowed development"):
                    audit(evidence, self.crosswalk)
        for key, value in (("day", "2018-02-23"), ("original", dict(version="synthetic-v1", sha256="3" * 64))):
            with self.subTest(key=key):
                walk = copy.deepcopy(self.crosswalk)
                walk["scope"][key] = value
                with self.assertRaisesRegex(ValueError, "scope differs"):
                    audit(self.evidence, walk)
        self.evidence["identity"]["kind"] = "timestamp_port"
        with self.assertRaisesRegex(ValueError, "independent"):
            audit(self.evidence, self.crosswalk)
        for source in ("flow-id.txt", "https://example.invalid:bad/fixture"):
            self.evidence["identity"] = dict(kind="exporter_lineage", source=source)
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "HTTPS reference"):
                audit(self.evidence, self.crosswalk)

    def test_unknown_time_and_invalid_parse_fail_closed(self):
        for bad in ("2018-02-28T00:00:00", "2018-02-28", "2018-02-30T00:00:00Z",
                    "2018-02-28T00:00:00-00:00", "2018-02-28T00:00:00+00:60"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Invalid timestamp"):
                moment(bad)
        self.evidence["time_source"] = None
        with self.assertRaisesRegex(ValueError, "Time evidence requires"):
            audit(self.evidence, self.crosswalk)
        for record in self.evidence["corrected_times"]:
            record["available_at"] = None
        for record in self.evidence["origins"]:
            record["decision_at"] = None
        result = audit(self.evidence, self.crosswalk)
        self.assertEqual(result["label_review_exact_pairs"], 4)
        self.assertEqual(result["context_timing_on_exact_pairs"], dict(earlier=0, unknown=4, equal=0, later=0))

    def test_cli_checks_evidence_digest_and_rejects_duplicate_json_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            evidence_path, table_path = (Path(temp) / name for name in ("evidence.json", "crosswalk.json"))
            evidence_path.write_text(json.dumps(self.evidence), encoding="utf-8")
            payload = json.dumps(self.crosswalk)
            table_path.write_text(payload, encoding="utf-8")
            digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()

            def invoke(expected):
                return subprocess.run(
                    [sys.executable, "-m", "tools.check_ids2018_crosswalk", str(evidence_path),
                     str(table_path), "--evidence-sha256", expected],
                    cwd=ROOT, capture_output=True, text=True, timeout=5,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )

            good = invoke(digest)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(json.loads(good.stdout), audit(self.evidence, self.crosswalk))
            wrong_digest = invoke("0" * 64)
            self.assertEqual((wrong_digest.returncode, wrong_digest.stdout), (2, ""))
            self.assertIn("Evidence SHA-256 mismatch", wrong_digest.stderr)
            table_path.write_text(payload.replace('"origin_row": 2', '"origin_row": 2, "origin_row": 2'),
                                  encoding="utf-8")
            duplicate = invoke(digest)
            self.assertEqual((duplicate.returncode, duplicate.stdout), (2, ""))
            self.assertIn("Duplicate JSON field", duplicate.stderr)


if __name__ == "__main__":
    unittest.main()
