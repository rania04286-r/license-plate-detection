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

import plate_finder as pf
import plate_type as pt

PLATE = [100, 80, 300, 120]


def red_scene():
    image = np.full((200, 400, 3), 90, dtype=np.uint8)
    image[80:120, 100:300] = (40, 30, 200)
    return image


class FixedCandidates:
    def __init__(self, boxes):
        self.boxes = boxes

    def __call__(self, image):
        return [list(b) for b in self.boxes]


class LeftIsPlate:
    """Fake scorer: the box whose centre is furthest left (second-to-last column) scores highest."""

    def predict_proba(self, x):
        score = 1.0 - x[:, -2]
        return np.column_stack([1.0 - score, score])


class Features(unittest.TestCase):
    def test_one_row_per_box_with_position(self):
        boxes = [PLATE, [0, 0, 40, 20]]
        with_position = pf.describe_boxes(red_scene(), boxes)
        without = pf.describe_boxes(red_scene(), boxes, position=False)
        self.assertEqual(with_position.shape[0], 2)
        self.assertEqual(with_position.shape[1], without.shape[1] + 2)
        self.assertAlmostEqual(float(with_position[0, -2]), 0.5)
        self.assertAlmostEqual(float(with_position[0, -1]), 0.5)

    def test_overlaps(self):
        overlap = pf.overlaps_with([PLATE, [0, 0, 40, 20]], [PLATE])
        self.assertEqual(overlap[0], 1.0)
        self.assertEqual(overlap[1], 0.0)


class RedAreas(unittest.TestCase):
    def test_finds_a_red_plate(self):
        boxes = pf.RedCandidates()(red_scene())
        self.assertGreaterEqual(len(boxes), 2)
        self.assertGreaterEqual(pf.overlaps_with(boxes, [PLATE]).max(), 0.9)
        self.assertTrue(all(len(b) == 5 for b in boxes))

    def test_ignores_grey_and_white(self):
        image = np.full((200, 400, 3), 90, dtype=np.uint8)
        image[80:120, 100:300] = 255
        self.assertEqual(pf.RedCandidates()(image), [])

    def test_ignores_red_shapes_that_cannot_be_plates(self):
        image = np.full((200, 400, 3), 90, dtype=np.uint8)
        image[10:190, 195:205] = (40, 30, 200)
        self.assertEqual(pf.RedCandidates()(image), [])

    def test_combined_says_who_found_each_box(self):
        combined = pf.CombinedCandidates({"cascade": FixedCandidates([[0, 0, 40, 20, 1.0]]), "red": pf.RedCandidates()})
        tagged = combined.tagged(red_scene())
        self.assertEqual(tagged[0][1], "cascade")
        self.assertIn("red", {name for _, name in tagged})
        self.assertEqual(len(combined(red_scene())), len(tagged))
        self.assertEqual(set(pf.as_sources(combined)), {"cascade", "red"})


class Finder(unittest.TestCase):
    def test_returns_scored_boxes(self):
        finder = pf.PlateFinder(FixedCandidates([[300, 10, 380, 30, 1.0], [100, 80, 300, 120, 0.5]]), LeftIsPlate())
        found = finder(red_scene())
        self.assertEqual(len(found), 2)
        self.assertEqual(len(found[0]), 5)
        best = max(found, key=lambda d: d[4])
        self.assertEqual(best[:4], [100.0, 80.0, 300.0, 120.0])

    def test_no_candidates_gives_nothing(self):
        self.assertEqual(pf.PlateFinder(FixedCandidates([]), LeftIsPlate())(red_scene()), [])


class Training(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        rows = []
        for i, (split, half) in enumerate([("train", None), ("train", None), ("val", "tune"), ("test", None)]):
            name = f"quandoi{i}_jpg.rf." + "a" * 32 + ".jpg"
            cv2.imwrite(str(Path(self.folder.name) / name), red_scene())
            rows.append({"image": name, "rel_path": name, "width": 400, "height": 200, "n_boxes": 1, "boxes": json.dumps([PLATE]), "group": i, "split": split, "val_half": half})
        self.manifest = pd.DataFrame(rows)
        self.table = pt.plate_table(self.manifest, allow_test=True)
        self.candidates = FixedCandidates(
            [
                [102, 82, 298, 118, 1.0],
                [150, 80, 300, 120, 1.0],
                [0, 0, 40, 20, 1.0],
                [350, 150, 395, 195, 1.0],
                [0, 150, 60, 195, 1.0],
            ]
        )

    def tearDown(self):
        self.folder.cleanup()

    def test_plates_and_background(self):
        rows = pt.take(self.table, "train")
        x, y, info = pf.training_examples(rows, self.manifest, self.folder.name, self.candidates, negatives=2)
        self.assertEqual(len(x), len(y))
        self.assertEqual(len(info), len(y))
        self.assertEqual(int(y.sum()), 2 * 3)
        self.assertEqual(int((y == 0).sum()), 2 * 2)
        self.assertEqual(info["source"].value_counts().to_dict(), {"annotated": 2, "detector": 4, "background": 4})
        self.assertTrue((info["label"] == "military").all())
        self.assertTrue((y[info["source"].to_numpy() == "background"] == 0).all())

    def test_shifts_copy_the_finder(self):
        rows = pt.take(self.table, "train")
        _, _, info = pf.training_examples(rows, self.manifest, self.folder.name, self.candidates, negatives=2)
        shifts = pf.finder_shifts(info)
        self.assertEqual(shifts.shape, (4, 4))
        self.assertTrue(np.allclose(shifts[0], [0.01, 0.05, -0.01, -0.05]))
        moved = pf.shifted_copy(rows, shifts)
        self.assertEqual(len(moved), len(rows))
        self.assertTrue((moved["x2"] > moved["x1"]).all())
        self.assertTrue((moved["label"] == rows["label"]).all())
        self.assertFalse(np.allclose(moved[["x1", "y1", "x2", "y2"]].to_numpy(), rows[["x1", "y1", "x2", "y2"]].to_numpy()))

    def test_found_by_and_source_filter(self):
        rows = pt.take(pt.plate_table(self.manifest, allow_test=True), "train")
        sources = {"cascade": FixedCandidates([[0, 0, 40, 20, 1.0]]), "red": pf.RedCandidates()}
        _, y, info = pf.training_examples(rows, self.manifest, self.folder.name, sources, negatives=5)
        self.assertEqual(set(info["found_by"]), {"annotation", "cascade", "red"})
        self.assertTrue((info.loc[info["found_by"] == "cascade", "source"] == "background").all())
        cache = pf.candidate_cache(pt.take(self.table, "tune"), self.manifest, self.folder.name, sources)
        self.assertEqual(pf.candidate_recall(cache, ["cascade"]), 0.0)
        self.assertEqual(pf.candidate_recall(cache), 1.0)
        self.assertEqual(pf.located_share(cache, LeftIsPlate(), ["cascade"]), 0.0)
        self.assertEqual(pf.top_choice(cache, LeftIsPlate(), ["nothing"]), [(None, False)])

    def test_only_train_photos(self):
        with self.assertRaises(PermissionError):
            pf.training_examples(pt.take(self.table, "tune"), self.manifest, self.folder.name, self.candidates)

    def test_cache_and_located_share(self):
        cache = pf.candidate_cache(pt.take(self.table, "tune"), self.manifest, self.folder.name, self.candidates)
        self.assertEqual(len(cache), 1)
        self.assertEqual(pf.candidate_recall(cache), 1.0)
        self.assertEqual(pf.located_share(cache, LeftIsPlate()), 0.0)

    def test_type_of_the_top_box(self):
        class Always:
            def predict(self, x):
                self.width = x.shape[1]
                return np.array(["car"] * len(x))

        cache = pf.candidate_cache(pt.take(self.table, "tune"), self.manifest, self.folder.name, self.candidates)
        model = Always()
        predicted = pf.predict_top(cache, LeftIsPlate(), model)
        self.assertEqual(predicted.tolist(), ["car"])
        self.assertEqual(model.width, cache[0]["features"].shape[1] - pf.POSITION_COLUMNS)
        empty = [{"features": None, "overlap": np.zeros(0)}]
        self.assertEqual(pf.predict_top(empty, LeftIsPlate(), model, "none").tolist(), ["none"])

    def test_cache_refuses_test(self):
        rows = self.table[self.table["split"] == "test"]
        with self.assertRaises(PermissionError):
            pf.candidate_cache(rows, self.manifest, self.folder.name, self.candidates)

    def test_choose_scorer_uses_tune(self):
        rows = pt.take(self.table, "train")
        x, y, _ = pf.training_examples(rows, self.manifest, self.folder.name, self.candidates, negatives=3)
        cache = pf.candidate_cache(pt.take(self.table, "tune"), self.manifest, self.folder.name, self.candidates)
        name, scorer, scores = pf.choose_scorer(x, y, cache, grid=(("logistic", 0.1), ("logistic", 1.0)))
        self.assertIn(name, scores)
        self.assertEqual(scores[name]["tune_located"], max(s["tune_located"] for s in scores.values()))
        self.assertEqual(pf.located_share(cache, scorer), scores[name]["tune_located"])

    def test_pick_caps_each_class(self):
        table = pd.DataFrame({"label": ["car"] * 5 + ["military"] * 2, "image": list("abcdefg")})
        picked = pf.pick_training_images(table, per_class=3)
        self.assertEqual(picked["label"].value_counts().to_dict(), {"car": 3, "military": 2})


if __name__ == "__main__":
    unittest.main()
