import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from spectra_errors import error_page
from tools import build_cert_b_spectra_demo as demo


class CertBDemoTests(unittest.TestCase):
    def setUp(self):
        work = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(work).resolve()
        self.output = self.root / "demo"
        self.pins = {}
        self.enterContext(patch.object(demo, "INPUTS", self.pins))
        self.enterContext(patch.object(demo, "MATRIX", [[1, 1], [1, 1]]))
        self.private = ["example-private-1", "example-private-2", "example-private-3", "example-private-4"]
        order = json.dumps(self.private, separators=(",", ":")).encode()
        metrics = dict(confusion_matrix=demo.MATRIX, support=dict(normal=2, anomaly=2, total=4),
                       precision=.5, recall=.5, f1_score=.5, pr_auc=.5)
        self.freeze = dict(seed=42, fold=3, variant="Q1", operator=">=", B=demo.THRESHOLD,
                           input_seals={"validation": {"matrix_rows": 4}},
                           calibration_order=hashlib.sha256(order).hexdigest(),
                           calibration={"B": metrics})
        self.write_freeze()
        self.write_json("bindings", {"controls": {demo.JOB: {"preparation": "synthetic"}}})
        self.write_calibration()

    def pin(self, name, path):
        self.pins[name] = (path.name, hashlib.sha256(path.read_bytes()).hexdigest())

    def write_json(self, name, value):
        path = self.root / f"{name}.json"
        path.write_text(json.dumps(value))
        self.pin(name, path)

    def write_freeze(self):
        self.write_json("freeze", self.freeze)
        self.write_json("barrier", {"3": self.pins["freeze"][1]})
        self.write_json("summary", {"trials": {"42": {"folds": [{}, {}, {"freeze": self.freeze}]}}})

    def write_calibration(self, **overrides):
        path = self.root / "calibration.npz"
        fields = dict(item_ids=self.private, y=np.array([0, 0, 1, 1], dtype="<i8"),
                      scores=np.array([0, .9, .4, demo.THRESHOLD], dtype="<f8"))
        np.savez_compressed(path, **(fields | overrides))
        self.pin("calibration", path)

    def test_build_uses_numbered_rows_and_inclusive_threshold(self):
        stats = demo.build(self.root, self.output)["profiles"]["B"]
        self.assertEqual([stats[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertEqual({p.name for p in self.output.iterdir()},
                         {"status.json", "contract.json", "lineage.json", "operating_points.json",
                          "predictions_calibration.npz", "complete.json"})
        page = error_page(self.root, ("demo", self.output, None), "B", "tp")
        self.assertEqual(page["items"], [dict(rowNumber=4, score=demo.THRESHOLD, truth=1, decision=1)])
        with np.load(self.output / "predictions_calibration.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["item_ids"].tolist(), ["row-1", "row-2", "row-3", "row-4"])
            self.assertEqual(archive["B"].tolist(), [False, True, False, True])
        for name, digest in self.pins.values():
            self.assertEqual(hashlib.sha256((self.root / name).read_bytes()).hexdigest(), digest)

    def test_missing_and_modified_source_fail_without_printing_values(self):
        archive = self.root / "calibration.npz"
        for missing in (False, True):
            if missing:
                archive.unlink()
            else:
                archive.write_bytes(b"example-private-1")
            stderr = io.StringIO()
            with self.subTest(missing=missing), patch.object(demo, "PROJECT", self.root):
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as failure:
                    demo.main([str(self.output)])
            self.assertEqual(failure.exception.code, 2)
            self.assertIn("pinned input unavailable" if missing else "pinned SHA-256 mismatch", stderr.getvalue())
            self.assertNotIn("example-private-1", stderr.getvalue())
            self.assertFalse(self.output.exists())

    def test_rejects_resealed_invalid_format_order_and_matrix(self):
        for fields, reason in (
            ({"scores": np.zeros(4, dtype="<f4")}, "dtype"),
            ({"y": [[0, 0], [1, 1]]}, "shape"),
            ({"scores": [0, .9, np.nan, 1]}, "values"),
            ({"item_ids": self.private[::-1]}, "row order"),
            ({"scores": [0, .9, .4, .5]}, "confusion matrix"),
            ({"extra": [0]}, "unexpected fields"),
        ):
            with self.subTest(reason=reason):
                self.write_calibration(**fields)
                with self.assertRaisesRegex(demo.DemoError, reason):
                    demo.build(self.root, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_other_profile_cutoff_even_with_matching_metadata(self):
        self.freeze["B"] = .9
        self.write_freeze()
        with self.assertRaisesRegex(demo.DemoError, "profile B"):
            demo.build(self.root, self.output)

    def test_refuses_to_replace_output_or_symlink(self):
        self.output.mkdir()
        sentinel = self.output / "existing"
        sentinel.write_text("unchanged")
        with self.assertRaisesRegex(demo.DemoError, "output already exists"):
            demo.build(self.root, self.output)
        self.assertEqual(sentinel.read_text(), "unchanged")
        link = self.root / "link"
        link.symlink_to(self.root / "missing")
        with self.assertRaisesRegex(demo.DemoError, "output already exists"):
            demo.build(self.root, link)
        self.assertTrue(link.is_symlink())

    def test_cleans_own_partial_artifact(self):
        def partial(stream, **_):
            stream.write(b"partial artifact")
            raise OSError("test interruption")

        with patch.object(demo.np, "savez_compressed", partial), self.assertRaises(OSError):
            demo.build(self.root, self.output)
        self.assertFalse(self.output.exists())
