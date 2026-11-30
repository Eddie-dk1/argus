import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.check_input_overlap import audit_arrays


class ModelInputOverlapTests(unittest.TestCase):
    def test_projection_can_create_duplicate_and_signed_zero_is_equal(self):
        with tempfile.TemporaryDirectory() as tmp:
            roles = {r: Path(tmp) / (r + ".npy") for r in ("fit", "assessment")}
            for role, values in zip(roles, ([[1., -0., 4.]], [[1., 0., 9.]])):
                np.save(roles[role], values)
            self.assertEqual(audit_arrays(roles), {"fit/assessment": 0})
            for path in roles.values():
                np.save(path, np.load(path)[:, :2])
            self.assertEqual(audit_arrays(roles), {"fit/assessment": 1})

    def test_window_order_and_precision_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            roles = {r: Path(tmp) / (r + ".npy") for r in ("fit", "assessment")}
            window = np.array([[[1.], [1. + 1e-12]]])
            np.save(roles["fit"], window)
            np.save(roles["assessment"], window[:, ::-1])
            self.assertEqual(audit_arrays(roles), {"fit/assessment": 0})
            np.save(roles["assessment"], window.astype("f4"))
            with self.assertRaises(ValueError):
                audit_arrays(roles)
