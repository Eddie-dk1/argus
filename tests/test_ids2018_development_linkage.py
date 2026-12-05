import unittest

import numpy as np
import pandas as pd

from tools.check_ids2018_development_linkage import LONG, SHORT, collisions, source_keys, verify_rows


DAY = "2018-02-28"


class DevelopmentLinkageTest(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame([
            ["28/02/2018 12:00:00", "80", "6", "5", "Attack"],
            ["28/02/2018 12:00:00", "80", "6", "5", "Benign"],
            ["28/02/2018 12:00:00", "80", "6", "6", "Benign"],
            ["27/02/2018 12:00:00", "80", "6", "5", "Attack"],
        ], columns=[*LONG, "Label"])
        self.keys = source_keys(self.raw, DAY)

    def test_duplicates_include_other_labels_and_unselected_rows(self):
        rows = np.array([0, 2])
        positive = np.array([True, False])
        info = collisions(self.keys, rows, positive, LONG)
        self.assertEqual((info["selected"], info["against_source"],
                          info["against_source_positives"]), (0, 1, 1))
        info = collisions(self.keys, rows, positive, SHORT)
        self.assertEqual((info["selected"], info["against_source"],
                          info["against_source_positives"]), (2, 2, 1))

    def test_physical_pointers_and_label_mismatch(self):
        members = pd.DataFrame({"day": [DAY, DAY], "row": [4, 2], "family": ["Benign", "Attack"]})
        np.testing.assert_array_equal(verify_rows(self.raw, self.keys, members, DAY), [2, 0])
        members.loc[0, "row"] = 3
        members.loc[0, "family"] = "Attack"
        with self.assertRaisesRegex(ValueError, "differs from source Label"):
            verify_rows(self.raw, self.keys, members, DAY)

    def test_rejects_header_out_of_range_duplicate_and_wrong_day(self):
        members = pd.DataFrame({"day": [DAY, DAY], "row": [4, 2], "family": ["Benign", "Attack"]})
        for bad in ([1, 2], [6, 2], [2, 2], [4, 5]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                verify_rows(self.raw, self.keys, members.assign(row=bad), DAY)
