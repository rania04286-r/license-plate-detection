import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import detector
import plate_evalscnd as ev
import preprocess_options as po
import working_size as ws
from synthetic import scene

MODELS = {"wide": ROOT / "models" / "cascade_wide.xml", "square": ROOT / "models" / "cascade_square.xml"}


def colour_scene(seed, height=480, width=720):
    gray, box = scene(np.random.default_rng(seed), height, width)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), box


class Recorder(ws.OptionsDetector):
    def on_working(self, working):
        self.seen = working
        return [[64.0, 32.0, 192.0, 96.0, 2.5, 0]]


def fake_result(name, hits, n_gts=1):
    per_image = []
    for i, hit in enumerate(hits):
        gts = [[10.0 + 40 * k, 10.0, 40.0 + 40 * k, 20.0] for k in range(n_gts)]
        raw = [gts[0] + [0.9]] if hit else [[200.0, 200.0, 230.0, 210.0, 0.4]]
        per_image.append(dict(image=f"img{i}.jpg", path=f"img{i}.jpg", gts=gts, wh=(300, 300), raw=raw, sec=0.01))
    res = dict(per_image=per_image, split="val", iou_threshold=0.5, nms_iou=0.3, min_score=None, seed=0, name=name)
    return ev.rescore(res)


class SameAsTeamDetector(unittest.TestCase):
    def test_baseline_option_gives_the_team_boxes(self):
        for seed in (1, 2, 3):
            image, _ = colour_scene(seed)
            team = detector.CascadeDetector(MODELS, scale_factor=1.2, min_neighbors=1)(image)
            mine = ws.OptionsDetector(MODELS, 1.2, 1, 640, "equalise")(image)
            self.assertEqual(sorted(team), sorted(mine))

    def test_boxes_are_mapped_back_at_a_larger_size(self):
        image = np.zeros((1280, 2560, 3), dtype=np.uint8)
        found = Recorder(MODELS, 1.2, 1, 1024, "equalise")(image)
        self.assertEqual([round(v, 3) for v in found[0]], [160.0, 80.0, 480.0, 240.0, 2.5])


class WorkingPicture(unittest.TestCase):
    def test_longer_side_follows_the_working_size(self):
        image, _ = colour_scene(4)
        for side in ws.SIDES:
            finder = Recorder(MODELS, 1.2, 1, side, "equalise")
            finder(image)
            self.assertEqual(max(finder.seen.shape), side)

    def test_clahe_detector_sees_the_clahe_picture(self):
        image, _ = colour_scene(5)
        finder = Recorder(MODELS, 1.2, 1, 800, "clahe")
        finder(image)
        expected, _ = po.to_working_with(image, 800, "clahe")
        equalised, _ = po.to_working_with(image, 800, "equalise")
        self.assertTrue(np.array_equal(finder.seen, expected))
        self.assertFalse(np.array_equal(finder.seen, equalised))

    def test_bad_settings_raise(self):
        with self.assertRaises(ValueError):
            ws.OptionsDetector(MODELS, 1.2, 1, 640, "sharpen")
        with self.assertRaises(ValueError):
            ws.OptionsDetector(MODELS, 1.2, 1, 0, "equalise")


class Variants(unittest.TestCase):
    def test_six_runs_with_the_baseline_first(self):
        runs = ws.variants()
        self.assertEqual(len(runs), 6)
        self.assertEqual(len(set(runs)), 6)
        self.assertEqual(runs[0], ws.BASELINE)
        self.assertEqual({side for side, _ in runs}, {640, 800, 1024})
        self.assertEqual({contrast for _, contrast in runs}, {"equalise", "clahe"})


class BelowWindow(unittest.TestCase):
    def test_counts_plates_smaller_than_the_window(self):
        boxes = [[0, 0, 30, 10], [100, 100, 160, 120], [0, 50, 100, 60]]
        rows = pd.DataFrame([{"width": 472, "height": 303, "boxes": json.dumps(boxes)}])
        table = ws.below_window(rows).set_index("work_side")
        self.assertEqual(int(table.loc[640, "plates"]), 3)
        self.assertEqual(int(table.loc[640, "plates_with_a_window_shape"]), 2)
        self.assertEqual(int(table.loc[640, "smaller_than_window"]), 1)
        self.assertEqual(int(table.loc[800, "smaller_than_window"]), 1)
        self.assertEqual(int(table.loc[1024, "smaller_than_window"]), 0)


class Tables(unittest.TestCase):
    def test_record_keeps_f1_time_and_candidate_recall(self):
        res = fake_result("640 equalise", [True, False, True, True])
        loose = fake_result("candidates", [True, True, True, True])
        row = ws.record(640, "equalise", res, 0.5, loose)
        self.assertEqual(row["variant"], "640 equalise")
        self.assertEqual(row["f1"], res["f1"])
        self.assertEqual(row["candidate_recall"], 1.0)
        self.assertEqual(row["ms_per_image"], 10.0)
        self.assertLessEqual(row["f1_ci_low"], row["f1"])
        self.assertGreaterEqual(row["f1_ci_high"], row["f1"])

    def test_change_is_zero_for_an_identical_run(self):
        base = fake_result("640 equalise", [True, False, True])
        results = {ws.BASELINE: base, (800, "equalise"): fake_result("800 equalise", [True, False, True])}
        changes = ws.change_vs_baseline(results)
        self.assertEqual(list(changes["variant"]), ["800 equalise"])
        self.assertEqual(float(changes["f1_change_vs_baseline"].iloc[0]), 0.0)
        self.assertFalse(bool(changes["interval_excludes_zero"].iloc[0]))
        records = [ws.record(side, contrast, res, None, res) for (side, contrast), res in results.items()]
        table = ws.results_table(records, changes)
        self.assertEqual(float(table.loc[table.variant == "640 equalise", "f1_change_vs_baseline"].iloc[0]), 0.0)

    def test_newly_found_lists_plates_only_the_second_run_finds(self):
        first = fake_result("640", [True, False, False])
        second = fake_result("1024", [True, True, False])
        pairs = ws.newly_found(first, second)
        self.assertEqual([a["image"] for a, _ in pairs], ["img1.jpg"])
        third = fake_result("other", [True])
        third["per_image"][0]["image"] = "elsewhere.jpg"
        with self.assertRaises(ValueError):
            ws.newly_found(third, second)


class Runs(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        rows = []
        for i in range(4):
            image, box = colour_scene(10 + i, 300, 472)
            name = f"pic{i}.jpg"
            cv2.imwrite(str(Path(self.folder.name) / name), image)
            rows.append({"image": name, "rel_path": name, "width": 472, "height": 300, "n_boxes": 1,
                         "boxes": json.dumps([box]), "group": i, "split": "val", "val_half": "hold" if i % 2 else "tune"})
        self.manifest = pd.DataFrame(rows)

    def tearDown(self):
        self.folder.cleanup()

    def test_run_scores_every_hold_image_and_candidates_use_no_threshold(self):
        tune = self.manifest[self.manifest.val_half == "tune"].reset_index(drop=True)
        hold = self.manifest[self.manifest.val_half == "hold"].reset_index(drop=True)
        res, threshold = ws.run_variant(MODELS, 800, "clahe", 1.2, 1, self.manifest, self.folder.name, tune, hold)
        loose = ws.run_candidates(MODELS, 800, "clahe", 1.2, self.manifest, self.folder.name, hold)
        self.assertEqual(res["n_images"], len(hold))
        self.assertEqual(loose["n_images"], len(hold))
        self.assertIsNone(loose["min_score"])
        self.assertTrue(threshold is None or isinstance(threshold, float))

    def test_test_split_is_refused(self):
        locked = self.manifest.assign(split="test")
        with self.assertRaises(PermissionError):
            ws.run_candidates(MODELS, 640, "equalise", 1.2, locked, self.folder.name, locked)


if __name__ == "__main__":
    unittest.main()
