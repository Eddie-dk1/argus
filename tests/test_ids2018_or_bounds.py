import itertools
import unittest

import numpy as np

from tools.check_ids2018_or_bounds import frontier, pair_bounds


def brute(a, b, y, required, budget):
    results = {"unrestricted": [], "keep_rf_a_tp": []}
    for left, right in itertools.product([np.inf, *np.unique(a)], [np.inf, *np.unique(b)]):
        union = (a >= left) | (b >= right)
        fp = int(np.count_nonzero(union & ~y))
        if fp <= budget:
            row = (int(np.count_nonzero(union & y)), -fp)
            results["unrestricted"].append(row)
            if union[required].all():
                results["keep_rf_a_tp"].append(row)
    return {key: dict(tp=max(rows)[0], min_fp=-max(rows)[1]) if rows else None
            for key, rows in results.items()}


class OrBoundsTest(unittest.TestCase):
    def test_shared_false_alarm_ties_and_unavailable_required_tp(self):
        y = np.array([True, True, True, False, False])
        a = np.array([.9, .2, .1, .9, .3])
        b = np.array([.2, .9, .1, .9, .4])
        required = np.array([False, False, True, False, False])
        for budget in (0, 1, 2):
            with self.subTest(budget=budget):
                actual = pair_bounds(frontier(y, a, budget), frontier(y, b, budget), y, required, budget)
                self.assertEqual(actual, brute(a, b, y, required, budget))
        self.assertEqual(pair_bounds(frontier(y, a, 1), frontier(y, b, 1), y, required, 1),
                         dict(unrestricted=dict(tp=2, min_fp=1), keep_rf_a_tp=None))

    def test_equal_cost_prefix_and_minimum_fp(self):
        y = np.array([True, True, True, False, False])
        a = np.array([.95, .8, .8, .6, .6])
        b = np.array([.9, .9, .8, .7, .6])
        for budget in (0, 1, 2):
            with self.subTest(budget=budget):
                required = y.copy()
                actual = pair_bounds(frontier(y, a, budget), frontier(y, b, budget), y, required, budget)
                self.assertEqual(actual, brute(a, b, y, required, budget))
                self.assertEqual(actual["keep_rf_a_tp"], dict(tp=3, min_fp=0))
