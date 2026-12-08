import csv
import tempfile
import unittest
from pathlib import Path

from tools import build_development_points as table


class DevelopmentPointsTests(unittest.TestCase):
    def test_exact_budget_and_inconsistent_denominators(self):
        metrics = dict(confusion_matrix=[[999, 1], [1, 1]], support=dict(normal=1000, anomaly=2, total=1002))

        def point():
            return table.point("fixture", "flow", "development", "day", "model", "A",
                               .5, metrics, 1, "fixture", "fixture.json")

        self.assertTrue(point()["budget_met"])
        self.assertEqual(point()["FP1000"], 1)
        self.assertEqual(point()["AP"], "NA")
        metrics["confusion_matrix"][0] = [998, 2]
        self.assertFalse(point()["budget_met"])
        metrics["support"]["normal"] = 999
        with self.assertRaisesRegex(ValueError, "denominators"):
            point()

    def test_wrong_role_and_disagreeing_daily_matrix(self):
        data = table.load(table.ROOT)
        step = data[table.IDS9]["results"]["42"]
        cohort = data[table.COHORT]
        cohort["counts"]["assessment"]["source"] = "test"
        with self.assertRaisesRegex(ValueError, "role"):
            list(table.ids_rows(step, data[table.Q4], cohort))
        cohort["counts"]["assessment"]["source"] = "validation"
        step["days"][table.DAYS[0]]["A"]["confusion_matrix"][0][0] -= 1
        with self.assertRaisesRegex(ValueError, "disagreement"):
            list(table.ids_rows(step, data[table.Q4], cohort))

    def test_substitution_fails_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / table.CERT11
            path.parent.mkdir(parents=True)
            path.write_text("{}")
            output = root / "out"
            output.mkdir()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                table.build(root, output)
            self.assertEqual(list(output.iterdir()), [])

    def test_published_rows_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            path = table.build(table.ROOT, output)
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual([(int(r["TP"]), int(r["FP"]), int(r["fp_budget"])) for r in rows], [
                (180, 32, 65), (180, 32, 65), (198, 14, 65), (198, 14, 65),
                (177, 72, 65), (176, 59, 65), (60, 85, 391), (1798, 125, 391),
                (2, 269, 696), (50, 312, 343),
            ])
            self.assertEqual([r["budget_met"] for r in rows].count("False"), 1)
            self.assertEqual(rows[4]["budget_met"], "False")
            self.assertEqual({r["cohort"] for r in rows[-2:]}, set(table.DAYS))
            self.assertTrue(all(r["role"].startswith("development/") for r in rows))
            with self.assertRaisesRegex(ValueError, "empty"):
                table.build(table.ROOT, output)


if __name__ == "__main__":
    unittest.main()
