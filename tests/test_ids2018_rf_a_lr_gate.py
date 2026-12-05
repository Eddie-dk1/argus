import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from tools.check_ids2018_rf_a_lr_gate import choose, finish_gate, read, verify_choice


REG = {"attempts": 1, "selection_day": "2018-02-22", "bindings": {"rf_threshold": .5}}


class RfLrGateTest(unittest.TestCase):
    def test_equal_scores_shared_alarms_and_highest_threshold(self):
        y = np.array([True, True, True, False, False, False])
        rf = np.array([True, False, False, True, False, False])
        lr = np.array([.99, .8, .4, .9, .8, .6])
        for budget, expected in [(0, (None, "control_over_budget")),
                                 (1, (None, "no_additional_tp")),
                                 (2, (.8, "passed")), (3, (.4, "passed"))]:
            with self.subTest(budget=budget):
                self.assertEqual(choose(y, rf, lr, budget), expected)
                verify_choice(y, rf, lr, budget, expected)

    def test_failure_does_not_open_assessment_and_cannot_retry(self):
        calibrate = Mock(return_value=(np.array([True, False]), np.array([False, True]),
                                       np.array([.8, .8])))
        assess = Mock(side_effect=AssertionError("Premature assessment"))
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "attempt"
            self.assertIsNone(finish_gate(ledger, REG, calibrate, assess)["assessment"])
            self.assertEqual(read(ledger / "gate.json")["status"], "control_over_budget")
            with self.assertRaises(FileExistsError):
                finish_gate(ledger, REG, calibrate, assess)
        assess.assert_not_called()
        calibrate.assert_called_once()

    def test_pass_writes_freeze_before_assessment(self):
        calibrate = Mock(return_value=(np.array([True, False]), np.array([False, False]),
                                       np.array([.8, .2])))
        with tempfile.TemporaryDirectory() as folder:
            ledger = Path(folder) / "attempt"

            def assess(threshold):
                self.assertEqual(read(ledger / "gate.json")["lr_threshold"], threshold)
                self.assertEqual(threshold, .8)
                return {"checked": True}

            self.assertEqual(finish_gate(ledger, REG, calibrate, assess)["assessment"], {"checked": True})
