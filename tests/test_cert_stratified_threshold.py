import unittest

from tools.cert_stratified_threshold import recall_guard


class RecallGuardTests(unittest.TestCase):
    def test_accepts_unchanged_recall_and_losses_up_to_two_points(self):
        self.assertTrue(recall_guard(0, 0, 222))
        self.assertTrue(recall_guard(0, 1, 203))
        self.assertTrue(recall_guard(1, 3, 100))
        self.assertFalse(recall_guard(0, 3, 100))
