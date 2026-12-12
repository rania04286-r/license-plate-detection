import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import plate_evalscnd as ev


class TestEvaluation(unittest.TestCase):
    def test_team_settings(self):
        self.assertEqual(ev.IOU_THRESHOLD, 0.5)
        self.assertEqual(ev.NMS_IOU, 0.3)
        self.assertEqual(ev.N_BOOTSTRAP, 1000)
        self.assertEqual(ev.BOOTSTRAP_SEED, 42)

    def test_iou_identical(self):
        box = [0, 0, 10, 10]
        self.assertAlmostEqual(ev.iou(box, box), 1.0)

    def test_iou_disjoint(self):
        a = [0, 0, 10, 10]
        b = [20, 20, 30, 30]
        self.assertEqual(ev.iou(a, b), 0.0)

    def test_iou_partial_and_symmetry(self):
        a = [0, 0, 10, 10]
        b = [5, 0, 15, 10]
        self.assertAlmostEqual(ev.iou(a, b), 1 / 3)
        self.assertAlmostEqual(ev.iou(a, b), ev.iou(b, a))

    def test_iou_empty_box(self):
        a = [0, 0, 0, 10]
        b = [0, 0, 10, 10]
        self.assertEqual(ev.iou(a, b), 0.0)

    def test_nms_removes_overlap_and_keeps_highest_score(self):
        detections = [
            [0, 0, 10, 10, 0.5],
            [1, 1, 11, 11, 0.9],
            [30, 30, 40, 40, 0.7],
        ]
        result = ev.nms(detections)
        self.assertEqual(len(result), 2)
        self.assertEqual(
            [item[4] for item in result],
            [0.9, 0.7]
        )

    def test_nms_keeps_boxes_at_boundary(self):
        a = [0, 0, 13, 10, 0.8]
        b = [7, 0, 20, 10, 0.6]
        self.assertAlmostEqual(ev.iou(a, b), 0.3)
        self.assertEqual(len(ev.nms([a, b])), 2)

    def test_match_counts_at_iou_half(self):
        reference = [
            [0, 0, 10, 10],
            [30, 0, 40, 10]
        ]
        predicted = [
            [0, 0, 5, 10, 0.9],
            [60, 0, 70, 10, 0.7]
        ]
        self.assertEqual(
            ev.match_boxes(predicted, reference),
            (1, 1, 1)
        )

    def test_duplicate_prediction_is_false_positive(self):
        reference = [[0, 0, 10, 10]]
        predicted = [
            [0, 0, 10, 10, 0.9],
            [0, 0, 10, 10, 0.8]
        ]
        self.assertEqual(
            ev.match_boxes(predicted, reference),
            (1, 1, 0)
        )
        self.assertEqual(
            ev.match_detail(predicted, reference)["status"],
            ["tp", "dup"]
        )

    def test_empty_predictions_count_missed_boxes(self):
        self.assertEqual(
            ev.match_boxes([], [[0, 0, 10, 10]]),
            (0, 0, 1)
        )
        self.assertEqual(
            ev.match_boxes([[0, 0, 10, 10, 0.5]], []),
            (0, 1, 0)
        )

    def test_evaluation_counts_and_f1(self):
        items = [
            dict(
                image="a.jpg", path="a.jpg",
                gts=[[0, 0, 10, 10]],
                wh=(100, 100),
                raw=[[0, 0, 10, 10, 0.9]],
                sec=0.01
            ),
            dict(
                image="b.jpg", path="b.jpg",
                gts=[[0, 0, 10, 10]],
                wh=(100, 100),
                raw=[[50, 50, 60, 60, 0.8]],
                sec=0.02
            ),
        ]
        result = ev._score(
            items, "val", 0.5, 0.3, None, 42, "synthetic"
        )
        self.assertEqual(
            (result["tp"], result["fp"], result["fn"]),
            (1, 1, 1)
        )
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)

    def test_bootstrap_is_repeatable_with_group_seed(self):
        items = [
            dict(
                image="a.jpg", path="a.jpg",
                gts=[[0, 0, 10, 10]],
                wh=(100, 100),
                raw=[[0, 0, 10, 10, 0.9]],
                sec=0.01
            ),
            dict(
                image="b.jpg", path="b.jpg",
                gts=[[0, 0, 10, 10]],
                wh=(100, 100),
                raw=[[50, 50, 60, 60, 0.8]],
                sec=0.02
            ),
            dict(
                image="c.jpg", path="c.jpg",
                gts=[[0, 0, 10, 10]],
                wh=(100, 100),
                raw=[[0, 0, 10, 10, 0.7]],
                sec=0.01
            ),
        ]
        result = ev._score(
            items, "val", 0.5, 0.3, None, 42, "synthetic"
        )
        groups = {
            "a.jpg": 1,
            "b.jpg": 1,
            "c.jpg": 2
        }
        first = ev.bootstrap_ci(
            result, n_boot=1000, seed=42, groups=groups
        )
        second = ev.bootstrap_ci(
            result, n_boot=1000, seed=42, groups=groups
        )
        self.assertEqual(first, second)
        self.assertEqual(
            set(first), {"precision", "recall", "f1"}
        )
        for lower, upper in first.values():
            self.assertLessEqual(0.0, lower)
            self.assertLessEqual(lower, upper)
            self.assertLessEqual(upper, 1.0)

    def test_test_split_locked(self):
        manifest = pd.DataFrame({
            "split": ["train", "test"],
            "image": ["a.jpg", "b.jpg"]
        })
        with self.assertRaises(PermissionError):
            ev.get_rows(manifest, "test")

    def test_evaluate_blocks_test_rows_before_reading_images(self):
        manifest = pd.DataFrame({
            "split": ["test"],
            "image": ["b.jpg"]
        })
        with self.assertRaises(PermissionError):
            ev.evaluate(
                lambda image: [],
                manifest, "test", "."
            )
        with self.assertRaises(PermissionError):
            ev.evaluate(
                lambda image: [],
                manifest, "val", ".",
                rows=manifest
            )


if __name__ == "__main__":
    unittest.main()
