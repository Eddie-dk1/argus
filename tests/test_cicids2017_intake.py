import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path

from audit_cicids2017 import duplicate_audit, inspect_member


class IntakeTests(unittest.TestCase):
    def test_cross_split_repetitions_conflicts_and_quality_with_duplicate_headings(self):
        header = (b"Destination Port,Flow Duration,Total Fwd Packets,Total Backward Packets,"
                  b"Flow Bytes/s,Flow Packets/s,Fwd Header Length,Fwd Header Length,"
                  b"Init_Win_bytes_forward,Min Packet Length,Max Packet Length,Label\n")
        vector = b"80,10,1,1,0,0,2,2,-1,0,1,"
        monday = (header + vector + b"BENIGN\n" + vector + b"BENIGN\n" + header +
                  b"bad,width\n" + b"70000,-1,1,1,NaN,Infinity,2,3,-1,5,2,BENIGN\n" +
                  b"81,1,1.5,1,oops,-Infinity,2,2,4,0,1,BENIGN\n")
        friday = header + vector + b"BENIGN\n" + vector + b"Bot\n"
        with tempfile.TemporaryDirectory() as tmp, sqlite3.connect(":memory:") as db:
            archive_path = Path(tmp) / "example.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for name, data in [("Monday-file.csv", monday), ("Friday-file.csv", friday)]:
                    archive.writestr(name, data)
            db.execute("CREATE TABLE signatures(vector BLOB, label TEXT, member INTEGER, n INTEGER, "
                       "PRIMARY KEY(vector, label, member)) WITHOUT ROWID")
            with zipfile.ZipFile(archive_path) as archive:
                reports = [inspect_member(archive, info, i, db)[-1]
                           for i, info in enumerate(archive.infolist())]
            groups = duplicate_audit(db, reports)
        first = reports[0]
        self.assertEqual((first["rows_after_header"], first["records_indexed"],
                          first["malformed_width"], first["repeated_header"]), (6, 4, 1, 1))
        expected = dict(missing=1, nonnumeric=1, pos_inf=1, neg_inf=1, negative_out_of_domain=1,
                        invalid_port=1, noninteger_count=1, min_above_max=1,
                        repeated_column_disagreement=1, window_minus_one=3,
                        any_numeric_issue_excluding_window_minus_one=2)
        self.assertEqual(first["rows_by_issue"], expected)
        self.assertEqual(groups["release"]["exact_excess"], 2)
        self.assertEqual(groups["days"]["Monday"]["exact_excess"], 1)
        self.assertEqual(groups["days"]["Friday"]["exact_excess"], 0)
        self.assertEqual(groups["release"]["cross_split_exact_rows"], 3)
        self.assertEqual(groups["release"]["cross_split_vector_rows"], 4)
        self.assertEqual(groups["release"]["conflicting_binary_vector_rows"], 4)
        self.assertEqual(groups["split_pairs"]["train/test"], {"vector_groups": 1, "exact_groups": 1})
