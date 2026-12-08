import tempfile
import unittest
from pathlib import Path
import zipfile

from cicids2017_preparation import protocol
from tools.trace_cicids2017_validation import csv_record, validation_input


class ValidationTraceTests(unittest.TestCase):
    def test_feature_projection_preserves_sentinel_and_canonicalizes_zero(self):
        config, intake = protocol()
        fields = ["0"] * 78 + ["BENIGN"]
        fields[0] = "443"
        fields[1] = "-0.0"
        fields[66:68] = ["-1", "-1"]
        row, label, sentinel = validation_input(",".join(fields).encode(),
                                                 intake["columns_in_order"], config["inputs"])
        self.assertEqual((row.shape, label, sentinel), ((1, 76), "BENIGN", 2))
        self.assertEqual(row.tobytes()[:4], b"\0" * 4)
        self.assertNotIn(443, row)

    def test_csv_refuses_wrong_role_and_invalid_line_and_checks_physical_offset(self):
        member = dict(split="test", capture_date="2017-07-07", rows_after_header=2, member="tiny.csv")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "tiny.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("tiny.csv", b"a,b\r\n1,2\r\n3,4\r\n")
            with self.assertRaisesRegex(ValueError, "Thursday"):
                csv_record(archive, member, 2, ["a", "b"])
            member.update(split="validation", capture_date="2017-07-06")
            with self.assertRaisesRegex(ValueError, "physical"):
                csv_record(archive, member, 4, ["a", "b"])
            with self.assertRaisesRegex(ValueError, "header"):
                csv_record(archive, member, 2, ["b", "a"])
            self.assertEqual(csv_record(archive, member, 3, ["a", "b"]), (10, b"3,4"))
