import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.check_model_isolation import load_weights, window_contract
from experiment_tracking import file_sha256
from ids2018_development import metrics


class WindowIsolationTests(unittest.TestCase):
    def test_shared_members_allowed_within_role_and_rejected_between_roles(self):
        windows = np.array([["a", "b", "c"], ["b", "c", "d"]])
        window_contract(windows, windows, {"other"})
        with self.assertRaisesRegex(ValueError, "crosses data roles"):
            window_contract(windows, windows, {"a"})

    def test_member_substitution_detected_even_when_endpoint_matches(self):
        expected = np.array([["b", "c", "d"]])
        with self.assertRaisesRegex(ValueError, "membership or order"):
            window_contract(np.array([["a", "c", "d"]]), expected, set())


class NetworkIsolationTests(unittest.TestCase):
    def test_foreign_weights_fail_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = (Path(tmp) / f"{year}.joblib" for year in (2017, 2018))
            first.write_bytes(b"CICIDS2017 RF")
            second.write_bytes(b"CSE-CIC-IDS2018 RF")
            with patch("joblib.load", side_effect=AssertionError("foreign checkpoint opened")):
                with self.assertRaises(ValueError):
                    load_weights(second, file_sha256(first))

    def test_2018_metrics_count_threshold_tie_as_alert(self):
        t = 0.25
        scores = np.array([np.nextafter(t, -np.inf), t, np.nextafter(t, np.inf)])
        actual = metrics(np.array([0, 1, 1]), scores, t)
        self.assertEqual(actual["confusion_matrix"], [[1, 0], [0, 2]])
