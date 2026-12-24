import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import final_evaluation as fe
import plate_evalscnd as ev
import plate_type as pt
import predict_plate


class FixedDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, image):
        return [list(b) for b in self.boxes]


class FixedModel:
    def __init__(self, label="military"):
        self.label = label

    def predict(self, x):
        return np.array([self.label] * len(x))


def red_scene():
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    image[80:120, 100:300] = (40, 30, 200)
    return image


def table_of(names, located, predicted, truth="military"):
    return pd.DataFrame(
        {
            "image": names,
            "group": list(range(len(names))),
            "true": truth,
            "predicted": predicted,
            "found": True,
            "plates": 1,
            "located": located,
            "iou": [0.9 if v else 0.1 for v in located],
            "box": [[1, 1, 2, 2]] * len(names),
            "ms": 10.0,
        }
    )


def fake_git(head="a1", tag="a1", changed=""):
    def run(*args):
        if args[0] == "rev-parse" and args[1] == "HEAD":
            return (0, head) if head else (1, "")
        if args[0] == "rev-parse":
            return (0, tag) if tag else (1, "")
        return 0, changed

    return run


class Freeze(unittest.TestCase):
    def test_a_clean_frozen_commit_passes(self):
        self.assertEqual(fe.check_freeze(fake_git()), "a1")

    def test_missing_tag_is_refused(self):
        with self.assertRaises(SystemExit):
            fe.check_freeze(fake_git(tag=None))

    def test_moved_head_is_refused(self):
        with self.assertRaises(SystemExit):
            fe.check_freeze(fake_git(head="b2"))

    def test_changed_files_are_refused(self):
        with self.assertRaises(SystemExit):
            fe.check_freeze(fake_git(changed=" M src/plate_finder.py"))


class PairedChanges(unittest.TestCase):
    def test_no_difference_includes_zero(self):
        same = np.array([True, False, True, True, False, True, False, True])
        result = fe.paired_share_change(same, same, np.arange(8))
        self.assertEqual(result["change"], 0.0)
        self.assertFalse(result["excludes_zero"])

    def test_a_clear_gain_excludes_zero(self):
        before = np.zeros(40, dtype=bool)
        after = np.ones(40, dtype=bool)
        result = fe.paired_share_change(before, after, np.arange(40))
        self.assertEqual(result["change"], 1.0)
        self.assertTrue(result["excludes_zero"])

    def test_resampling_keeps_groups_together_and_is_repeatable(self):
        before = np.array([True, False, False, True, False, False])
        after = np.array([True, True, True, True, True, False])
        groups = np.array([0, 0, 1, 1, 2, 2])
        self.assertEqual(fe.paired_share_change(before, after, groups), fe.paired_share_change(before, after, groups))

    def test_table_rows_and_alignment(self):
        names = [f"p{i}" for i in range(12)]
        base = table_of(names, [False] * 12, ["no plate found"] * 12)
        final = table_of(names, [True] * 12, ["military"] * 12)
        changes = fe.changes_table({fe.BASELINE: base, fe.FINAL: final})
        self.assertEqual(
            list(changes["measure"]),
            ["macro F1, 5 classes", "macro F1, 4 classes", "share located", "accuracy", "located and right type", "box F1"],
        )
        self.assertEqual(float(changes.loc[changes["measure"] == "share located", "change"].iloc[0]), 1.0)
        shuffled = final.iloc[::-1].reset_index(drop=True)
        with self.assertRaises(ValueError):
            fe.changes_table({fe.BASELINE: base, fe.FINAL: shuffled})


class BoxScores(unittest.TestCase):
    def test_precision_recall_and_f1(self):
        precision, recall, f1 = fe.box_scores([True, True, True, False], [True, False, True, False], [1, 1, 2, 1])
        self.assertAlmostEqual(precision, 2 / 3)
        self.assertAlmostEqual(recall, 0.4)
        self.assertAlmostEqual(f1, 0.5)

    def test_no_hit_gives_zero(self):
        self.assertEqual(fe.box_scores([True, True], [False, False], [1, 1]), (0.0, 0.0, 0.0))
        self.assertEqual(fe.box_scores([False, False], [False, False], [1, 1]), (0.0, 0.0, 0.0))

    def test_interval_contains_the_estimate_and_is_repeatable(self):
        found = np.array([True] * 12)
        located = np.array([True, False, True, True, False, True, True, True, False, True, True, True])
        plates = np.ones(12, dtype=int)
        groups = np.arange(12)
        low, high = fe.group_interval(fe.box_f1_only, [found, located, plates], groups)
        self.assertLessEqual(low, fe.box_f1_only(found, located, plates))
        self.assertGreaterEqual(high, fe.box_f1_only(found, located, plates))
        self.assertEqual((low, high), fe.group_interval(fe.box_f1_only, [found, located, plates], groups))

    def test_change_is_zero_for_the_same_run_and_clear_for_a_big_gain(self):
        names = [f"p{i}" for i in range(30)]
        base = table_of(names, [False] * 30, ["car"] * 30)
        final = table_of(names, [True] * 30, ["car"] * 30)
        same = fe.box_f1_change(base, base)
        self.assertEqual(same["change"], 0.0)
        self.assertFalse(same["excludes_zero"])
        gain = fe.box_f1_change(base, final)
        self.assertEqual(gain["change"], 1.0)
        self.assertTrue(gain["excludes_zero"])

    def test_summary_has_the_box_columns(self):
        names = [f"p{i}" for i in range(6)]
        base = table_of(names, [True, False, False, False, False, False], ["car"] * 6)
        final = table_of(names, [True, True, True, True, False, False], ["car"] * 6)
        summary = fe.summary_table({fe.BASELINE: base, fe.FINAL: final}, "test device").set_index("method")
        self.assertAlmostEqual(summary.loc[fe.FINAL, "box_precision"], 4 / 6, places=4)
        self.assertAlmostEqual(summary.loc[fe.FINAL, "box_recall"], 4 / 6, places=4)
        self.assertAlmostEqual(summary.loc[fe.FINAL, "box_f1"], 4 / 6, places=4)
        self.assertLessEqual(summary.loc[fe.FINAL, "box_f1_ci_low"], summary.loc[fe.FINAL, "box_f1"])


class WholeRun(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.photos = self.root / "photos"
        self.photos.mkdir()
        rows = []
        for i, split in enumerate(["val", "val", "val", "test", "test"]):
            name = f"quandoi{i}_jpg.rf." + "a" * 32 + ".jpg"
            cv2.imwrite(str(self.photos / name), red_scene())
            rows.append(
                {
                    "image": name,
                    "rel_path": name,
                    "width": 400,
                    "height": 200,
                    "n_boxes": 1,
                    "boxes": json.dumps([[100, 80, 300, 120]]),
                    "group": i,
                    "split": split,
                    "val_half": ("hold" if i != 1 else "tune") if split == "val" else None,
                }
            )
        self.manifest = pd.DataFrame(rows)
        self.baseline_file = self.root / "baseline_classifier.joblib"
        joblib.dump(FixedModel("car"), self.baseline_file)
        patches = [
            patch.object(fe.config, "DATA", self.photos),
            patch.object(fe, "BASELINE_CLASSIFIER", self.baseline_file),
            patch.object(fe, "FINAL_FOLDER", self.root / "final"),
            patch.object(fe, "REHEARSAL_FOLDER", self.root / "rehearsal"),
            patch.object(fe, "COMMITTED", self.root / "none"),
            patch.object(ev, "load_manifest", lambda path, verbose=True: self.manifest),
            patch.object(predict_plate, "load_system", lambda: (FixedDetector([[110, 85, 290, 118, 2.0]]), FixedModel("military"))),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def tearDown(self):
        self.folder.cleanup()

    def test_hold_rehearsal_writes_every_file(self):
        fe.main(["--part", "hold"])
        out = self.root / "rehearsal" / "hold"
        for name in ["per_image.csv", "per_image_baseline.csv", "summary.csv", "paired_changes.csv", "per_class.csv", "confusion.csv", "located_by_class.csv", "failures.csv", "examples.png", "settings.json"]:
            self.assertTrue((out / name).exists(), name)
        summary = pd.read_csv(out / "summary.csv").set_index("method")
        self.assertEqual(float(summary.loc[fe.FINAL, "share_located"]), 1.0)
        self.assertEqual(float(summary.loc[fe.FINAL, "accuracy"]), 1.0)
        self.assertEqual(int(summary.loc[fe.FINAL, "plates"]), 2)
        self.assertEqual(float(summary.loc[fe.FINAL, "box_f1"]), 1.0)
        settings = json.loads((out / "settings.json").read_text())
        self.assertEqual(settings["part"], "hold")
        self.assertIsNone(settings["frozen_commit"])

    def test_limit_keeps_the_first_photos(self):
        fe.main(["--part", "hold", "--limit", "1"])
        table = pd.read_csv(self.root / "rehearsal" / "hold" / "per_image.csv")
        self.assertEqual(len(table), 1)

    def test_test_photos_need_the_flag(self):
        with self.assertRaises(SystemExit):
            fe.main(["--part", "test"])

    def test_test_photos_refuse_a_limit(self):
        with self.assertRaises(SystemExit):
            fe.main(["--part", "test", "--final", "--limit", "1"])

    def test_test_photos_need_the_freeze(self):
        with patch.object(fe, "check_freeze", side_effect=SystemExit("not frozen")):
            with self.assertRaises(SystemExit):
                fe.main(["--part", "test", "--final"])
        self.assertFalse((self.root / "final").exists())

    def test_test_photos_run_once(self):
        with patch.object(fe, "check_freeze", return_value="abc123"):
            fe.main(["--part", "test", "--final"])
            settings = json.loads((self.root / "final" / "settings.json").read_text())
            self.assertEqual(settings["frozen_commit"], "abc123")
            self.assertEqual(settings["photos"], 2)
            with self.assertRaises(SystemExit):
                fe.main(["--part", "test", "--final"])

    def test_missing_baseline_classifier_is_explained(self):
        with patch.object(fe, "BASELINE_CLASSIFIER", self.root / "missing.joblib"):
            with self.assertRaises(SystemExit):
                fe.main(["--part", "tune"])


if __name__ == "__main__":
    unittest.main()
