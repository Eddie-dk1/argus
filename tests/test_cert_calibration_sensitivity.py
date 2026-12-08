import unittest

import numpy as np

from tools.check_cert_calibration_sensitivity import SALT, replay, strata_for


def brute_cut(y, scores, strata):
    candidates = [*np.unique(scores), np.nextafter(max(scores), np.inf)]
    masks = [(strata == side) & (y == 0) for side in set(strata)]
    feasible = []
    for cut in candidates:
        selected = scores >= cut
        if all(np.count_nonzero(selected & mask) <= np.count_nonzero(mask) // 1000 for mask in masks):
            feasible.append((np.count_nonzero(selected & (y == 1)),
                             -np.count_nonzero(selected & (y == 0)), cut))
    return max(feasible)[2]


class CalibrationSensitivityTests(unittest.TestCase):
    def checked(self, y, scores, groups, prefix="", official_b=None):
        observed = replay(y, scores, groups, prefix, official_b)
        strata, _ = strata_for(groups, prefix)
        self.assertEqual(observed["B"], brute_cut(y, scores, strata))
        self.assertEqual(observed["A"], brute_cut(y, scores, np.zeros(len(y))))
        return observed

    def test_full_tie_requires_reject_all(self):
        y = np.array([0, 0, 1, 1])
        result = self.checked(y, np.full(4, .5), ["a", "b", "a", "b"])
        self.assertEqual(result["B"], np.nextafter(.5, np.inf))
        self.assertEqual(result["matrix_B"], [[2, 0], [2, 0]])

    def test_accept_whole_score_tie_at_exact_budget(self):
        y = np.array([0] * 2001 + [1])
        scores = np.array([.8, .8] + [.1] * 1999 + [.8])
        result = self.checked(y, scores, ["a"] * 2000 + ["b", "a"])
        self.assertEqual((result["B"], result["matrix_B"]), (.8, [[1999, 2], [0, 1]]))
        self.assertTrue(any(s["budget"] == s["fp_B"] == 2 for s in result["strata"]))

    def test_group_assignment_can_add_or_remove_alerts(self):
        groups = ["a"] * 800 + ["b"] * 700 + ["c"] * 100 + ["d"] * 100 + ["a", "b"]
        scores = np.array([.8] + [.1] * 1699 + [.9, .7])
        y = np.array([0] * 1700 + [1, 1])
        results = [self.checked(y, scores, groups, f"{SALT}{i}:", .7) for i in range(16)]
        by_cut = {row["B"]: row for row in results}
        self.assertEqual(set(by_cut), {.7, .9})
        self.assertEqual(by_cut[.7]["matrix_B"], [[1699, 1], [0, 2]])
        self.assertEqual(by_cut[.9]["matrix_B"], [[1700, 0], [1, 1]])
        self.assertTrue(by_cut[.7]["official_B_within_split_budget"])
        self.assertFalse(by_cut[.9]["official_B_within_split_budget"])


if __name__ == "__main__":
    unittest.main()
