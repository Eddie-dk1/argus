import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from plan_fix_16 import audit, cutoff, counts


class ComparisonTests(unittest.TestCase):
    def test_budget_and_ties(self):
        for n in (999, 1000, 2000):
            x = np.arange(n, dtype=float)
            self.assertEqual((x >= cutoff(x)).sum(), n // 1000)
            x[-3:] = n
            self.assertFalse((x >= cutoff(x)).any())

    def test_signed_zero(self):
        with self.assertRaisesRegex(Exception, 'collision'):
            audit([np.array([[0.]]), np.array([[-0.]])])

    def test_counts(self):
        y = np.array([True, False, True])
        self.assertEqual(counts(y, np.array([True, True, False])),
                         dict(p=2, n=1, tp=1, fp=1))

    def test_bound_keeps_complete_score_blocks(self):
        from report_plan_fix_16 import attainable
        y = np.arange(1003) >= 1000
        scores = np.r_[np.zeros(998), 2, 2, 3, 2, 1]
        self.assertEqual(np.flatnonzero(attainable(y, scores)).tolist(), [1000])

    def test_input_ceiling_against_exhaustive_subsets(self):
        from collections import Counter
        from itertools import combinations
        from input_bound_16 import maximum
        items = [(3,0),(7,5),(4,3)] + [(1,1)]*5
        for limit in range(15):
            options = [(sum(a for a,b in z),-sum(b for a,b in z))
                       for n in range(len(items)+1) for z in combinations(items,n)
                       if sum(b for a,b in z)<=limit]
            tp,neg_fp = max(options)
            self.assertEqual(maximum(Counter(items),limit),(tp,-neg_fp))
