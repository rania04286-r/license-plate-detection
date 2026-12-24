import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_report_figures as mf
import make_report_numbers as mr

BASE, FINAL = mr.SYSTEMS["Base"], mr.SYSTEMS["Final"]


def write_folder(folder, part="test", commit="abcdef1234567"):
    summary = pd.DataFrame(
        {
            "method": [BASE, FINAL],
            "plates": [10, 10],
            "share_with_a_box": [0.9, 1.0],
            "share_located": [0.5, 0.8],
            "accuracy": [0.7, 0.9],
            "macro_f1": [0.5, 0.7],
            "macro_f1_ci_low": [0.4, 0.6],
            "macro_f1_ci_high": [0.6, 0.8],
            "macro_f1_4": [0.6, 0.9],
            "macro_f1_4_ci_low": [0.5, 0.8],
            "macro_f1_4_ci_high": [0.7, 1.0],
            "located_and_right_type": [0.45, 0.78],
            "box_precision": [0.55, 0.8],
            "box_recall": [0.5, 0.75],
            "box_f1": [0.52, 0.77],
            "box_f1_ci_low": [0.4, 0.7],
            "box_f1_ci_high": [0.6, 0.85],
            "ms_per_image": [20.0, 150.4],
        }
    )
    summary.to_csv(folder / "summary.csv", index=False)
    pd.DataFrame(
        {
            "measure": list(mr.CHANGES),
            "change": [0.2, 0.3, 0.3, -0.01, 0.2, 0.25],
            "ci_low": [0.1, 0.2, 0.2, -0.05, 0.1, 0.1],
            "ci_high": [0.3, 0.4, 0.4, 0.02, 0.3, 0.4],
            "excludes_zero": [True, True, True, False, True, True],
        }
    ).to_csv(folder / "paired_changes.csv", index=False)
    rows = []
    for system, scale in ((BASE, 0.5), (FINAL, 0.9)):
        for name in mr.CLASSES:
            rows.append({"class": name, "precision": scale, "recall": scale, "f1": scale, "plates": 2.0, "system": system})
    pd.DataFrame(rows).to_csv(folder / "per_class.csv", index=False)
    pd.DataFrame({"true": list(mr.CLASSES), BASE: [0.5, 0.5, None, 0.5, 0.5], FINAL: [0.9, 0.9, 0.8, 0.9, 0.9]}).to_csv(folder / "located_by_class.csv", index=False)
    confusion = pd.DataFrame(0, index=list(mr.CLASSES), columns=[*mr.CLASSES, "no plate found"])
    confusion.loc["car", "car"] = 3
    confusion.loc["car", "foreign"] = 1
    confusion.index.name = "row_0"
    confusion.to_csv(folder / "confusion.csv")
    pd.DataFrame(
        {
            "image": ["a", "b", "c", "d"],
            "true": ["car", "car", "military", "foreign"],
            "predicted": ["car", "foreign", "military", "car"],
            "located": [True, True, True, False],
        }
    ).to_csv(folder / "per_image.csv", index=False)
    settings = {"part": part, "photos": 1592, "groups": 1253, "frozen_commit": commit, "device": "Intel_64 & Co, Windows 11", "python": "3.13.2", "opencv": "4.14.0", "date": "2026-12-30"}
    (folder / "settings.json").write_text(json.dumps(settings))
    return folder


class Numbers(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.results = write_folder(self.root)

    def tearDown(self):
        self.folder.cleanup()

    def test_pending_and_real_define_the_same_macros(self):
        self.assertEqual(set(mr.macro_values(None)), set(mr.macro_values(mr.load(self.results))))

    def test_values_are_formatted_and_counted(self):
        values = mr.macro_values(mr.load(self.results))
        self.assertEqual(values["FinalLocated"], "0.800")
        self.assertEqual(values["FinalMs"], "150.4")
        self.assertEqual(values["ChangeAccuracy"], "$-$0.010")
        self.assertEqual(values["ChangeAccuracyExcludes"], "includes zero")
        self.assertEqual(values["ChangeMacroFiveExcludes"], "excludes zero")
        self.assertEqual(values["EvalPhotos"], "1{,}592")
        self.assertEqual(values["FinalWrong"], "2")
        self.assertEqual(values["FinalNotLocated"], "1")
        self.assertEqual(values["FinalLocatedWrong"], "1")
        self.assertEqual(values["FrozenCommit"], "abcdef1")
        self.assertEqual(values["EvalDevice"], "Intel\\_64 \\& Co, Windows 11")
        self.assertEqual(values["EvalPartText"], "test photos")
        self.assertEqual(values["EvalDate"], "30 December 2026")
        self.assertEqual(mr.long_date("not a date"), "not a date")

    def test_a_hold_folder_never_says_test(self):
        folder = self.root / "hold"
        folder.mkdir()
        write_folder(folder, part="hold", commit=None)
        values = mr.macro_values(mr.load(folder))
        self.assertEqual(values["EvalPartText"], "hold-out photos")
        self.assertEqual(values["FrozenCommit"], "none")

    def test_main_writes_numbers_tables_and_figure(self):
        out = self.root / "report"
        mr.main(["--folder", str(self.results), "--out", str(out)])
        numbers = (out / "test_numbers.tex").read_text()
        self.assertIn("\\newcommand{\\FinalBoxF}{0.770}", numbers)
        tables = (out / "test_tables.tex").read_text()
        for label in ("testresults", "testbox", "testchanges", "testclasses", "testconfusion"):
            self.assertIn("\\label{tab:" + label + "}", tables)
        self.assertIn("0.700 [0.600, 0.800]", tables)
        self.assertIn("$-$0.010", tables)
        self.assertTrue((out / "figs" / "test_examples.png").exists())

    def test_pending_mode_needs_no_results(self):
        out = self.root / "pending"
        mr.main(["--pending", "--out", str(out)])
        self.assertIn("\\newcommand{\\FinalLocated}{pending}", (out / "test_numbers.tex").read_text())
        self.assertIn("pending", (out / "test_tables.tex").read_text())
        self.assertTrue((out / "figs" / "test_examples.png").exists())

    def test_every_table_has_balanced_environments(self):
        out = self.root / "report"
        mr.main(["--folder", str(self.results), "--out", str(out)])
        tables = (out / "test_tables.tex").read_text()
        self.assertEqual(tables.count("\\begin{table}"), tables.count("\\end{table}"))
        self.assertEqual(tables.count("\\begin{tabularx}"), tables.count("\\end{tabularx}"))


class Figures(unittest.TestCase):
    def test_pipeline_figure_is_written(self):
        with tempfile.TemporaryDirectory() as folder:
            mf.main(["--out", folder])
            self.assertGreater((Path(folder) / "pipeline.png").stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()
