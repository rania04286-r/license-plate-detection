import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import detector
import preprocess


class StubDetector(detector.CascadeDetector):
    def __init__(self, working_boxes):
        self.working_boxes = working_boxes
        self.scale_factor = 1.1
        self.min_neighbors = 3
        self.work_side = preprocess.WORK_SIDE
        self.memo = {}

    def on_working(self, working):
        return [list(b) for b in self.working_boxes]


class MappingTests(unittest.TestCase):
    def test_boxes_are_mapped_back_to_original_pixels(self):
        image = np.zeros((1280, 2560, 3), dtype=np.uint8)
        found = StubDetector([[64, 32, 192, 96, 2.5, 0]])(image)
        self.assertEqual(len(found), 1)
        self.assertEqual([round(v, 3) for v in found[0]], [256.0, 128.0, 768.0, 384.0, 2.5])

    def test_memo_is_used_for_identical_images(self):
        image = np.zeros((300, 400, 3), dtype=np.uint8)
        stub = StubDetector([[1, 2, 3, 4, 1.0, 0]])
        stub(image)
        stub(image.copy())
        self.assertEqual(len(stub.memo), 1)


class RecheckPipelineTests(unittest.TestCase):
    def test_recheck_detector_maps_boxes_back_and_reuses_candidates(self):
        import recheck

        class FixedModel:
            def apply(self, gray, candidates):
                return [[c[0], c[1], c[2], c[3], 0.9] for c in candidates]

        image = np.zeros((1280, 2560, 3), dtype=np.uint8)
        cascade = StubDetector([[64, 32, 192, 96, 2.5, 0]])
        pipeline = recheck.RecheckDetector(cascade, FixedModel())
        first = pipeline(image)
        second = pipeline(image.copy())
        self.assertEqual(first, second)
        self.assertEqual([round(v, 3) for v in first[0]], [256.0, 128.0, 768.0, 384.0, 0.9])
        self.assertEqual(len(cascade.memo), 1)


class PretrainedCascadeTests(unittest.TestCase):
    def test_runs_with_a_real_cascade_file(self):
        path = Path(cv2.data.haarcascades) / "haarcascade_russian_plate_number.xml"
        if not path.exists():
            self.skipTest("pretrained cascade not available")
        image = np.random.default_rng(1).integers(0, 255, (300, 400, 3), dtype=np.uint8)
        found = detector.CascadeDetector({"russian": path}, min_neighbors=1)(image)
        for box in found:
            self.assertEqual(len(box), 5)

    def test_bad_file_raises(self):
        with self.assertRaises(ValueError):
            detector.CascadeDetector({"missing": "does_not_exist.xml"})


if __name__ == "__main__":
    unittest.main()
