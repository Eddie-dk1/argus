import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tools.trace_ids2018_validation import CSV, INTAKE, MANIFEST, first_finite, project_record


class ValidationTraceTests(unittest.TestCase):
    def test_selects_first_finite_on_fixed_day_even_if_next_score_is_higher(self):
        with tempfile.TemporaryDirectory() as tmp:
            membership = Path(tmp) / "membership.csv"
            membership.write_text("day,row,family\n2018-02-28,2,Benign\n2018-02-23,3,Benign\n"
                                  "2018-02-23,4,Benign\n2018-02-23,5,Benign\n")
            self.assertEqual(first_finite(membership, np.array([.99, np.nan, .1, .9]))[0], 2)
            with self.assertRaisesRegex(ValueError, "No finite score"):
                first_finite(membership, np.array([.99, np.nan, np.inf, -np.inf]))

    def test_excluded_columns_and_signed_zero(self):
        features = list(json.loads(INTAKE.read_bytes())["candidate_feature_mapping_2017_to_2018"].values())
        record, = (r for r in json.loads(MANIFEST.read_bytes())["files"] if r["file"] == CSV)
        fields = dict.fromkeys(features, "-0.0")
        fields.update({"Dst Port": "443", "Protocol": "6", "Timestamp": "23/02/2018 12:00:00",
                       "Label": "Benign"})
        raw = ",".join(fields[k] for k in record["header"])
        self.assertEqual(project_record(raw, record, features, "Benign").tobytes(), b"\0" * 304)
        with self.assertRaisesRegex(ValueError, "identity"):
            project_record(raw.replace("23/02/2018", "28/02/2018"), record, features, "Benign")
        with self.assertRaisesRegex(ValueError, "contract"):
            project_record(raw, record, ["Dst Port", *features[1:]], "Benign")
