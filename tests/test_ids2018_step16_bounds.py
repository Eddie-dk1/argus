import unittest

import numpy as np

from tools.check_ids2018_step16_bounds import best_threshold, input_certificate


class Step16BoundsTest(unittest.TestCase):
    def test_equal_scores_are_selected_together_at_the_limit(self):
        labels = np.array([True, False, False, True])
        scores = np.array([0.9, 0.9, 0.9, 0.8])
        self.assertEqual(best_threshold(labels, scores, 2), (2, 2, 0.8))
        self.assertEqual(best_threshold(labels, scores, 1), (0, 0, None))

    def test_equal_tp_prefers_fewer_false_alarms(self):
        labels = np.array([True, False, False])
        scores = np.array([0.9, 0.8, 0.7])
        self.assertEqual(best_threshold(labels, scores, 2), (1, 0, 0.9))

    def test_free_positive_groups_count_even_at_zero_budget(self):
        histogram = {(2, 0): 3, (4, 1): 1, (1, 1): 4}
        self.assertEqual(input_certificate(histogram, 0), (6, 6, 0, 6, []))
        self.assertEqual(input_certificate(histogram, 3),
                         (12, 12, 3, 6, [(4, 1, 1), (1, 1, 2)]))

    def test_fractional_bound_without_a_matching_witness(self):
        histogram = {(5, 3): 1, (3, 2): 2}
        self.assertEqual(input_certificate(histogram, 4), (6, 5, 3, 0, [(5, 3, 1)]))
