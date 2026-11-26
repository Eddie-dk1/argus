import tempfile
import unittest
from pathlib import Path

from cicids2017_comparison import rank, reserve


class ComparisonTests(unittest.TestCase):
    def test_f1_tie_is_resolved_by_recall_before_speed(self):
        def candidate(cm, duration):
            return dict(metrics={"confusion_matrix": cm},median_score_ns=duration,threshold=.4)
        low = candidate([[10,0],[2,2]],1)
        high = candidate([[6,4],[0,4]],100)
        self.assertGreater(rank(("hgb",high)),rank(("rf",low)))
        self.assertGreater(rank(("rf",low)),rank(("if",low)))

    def test_exposure_receipt_is_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test-opened.json"
            reserve(path,{"freeze":"first"})
            with self.assertRaises(FileExistsError):
                reserve(path,{"freeze":"other"})
            self.assertIn("first",path.read_text())
