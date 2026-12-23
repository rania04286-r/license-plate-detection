
import sys
import unittest

from pathlib import Path
from unittest.mock import Mock, patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fast_finder import FastFinder, stages


class TestFastFinder(unittest.TestCase):

    def setUp(self):

        self.first = Mock()
        self.second = Mock()

        patcher = patch(
            "fast_finder.pf.PlateFinder",
            side_effect=lambda candidates, scorer: candidates
        )

        patcher.start()
        self.addCleanup(patcher.stop)

        self.finder = FastFinder(
            self.first,
            self.second,
            None,
            threshold=0.80
        )

    # Test 1: High confidence
    def test_early_exit(self):

        self.first.return_value = [[0, 0, 50, 20, 0.95]]

        result = self.finder(None)

        self.second.assert_not_called()
        self.assertEqual(len(result), 1)
        self.assertFalse(self.finder.used_1280[-1])

    # Test 2: Low confidence
    def test_fallback(self):

        self.first.return_value = [[0, 0, 50, 20, 0.40]]
        self.second.return_value = [[5, 5, 60, 25, 0.90]]

        result = self.finder(None)

        self.second.assert_called_once()
        self.assertEqual(len(result), 2)
        self.assertTrue(self.finder.used_1280[-1])

    # Test 3: Score equals threshold
    def test_equal_threshold(self):

        self.first.return_value = [[0, 0, 50, 20, 0.80]]

        self.finder(None)

        self.second.assert_not_called()

    # Test 4: No initial boxes
    def test_empty_first_stage(self):

        self.first.return_value = []
        self.second.return_value = [[5, 5, 60, 25, 0.85]]

        result = self.finder(None)

        self.second.assert_called_once()
        self.assertEqual(len(result), 1)

    # Test 5: Both stages empty
    def test_no_detections(self):

        self.first.return_value = []
        self.second.return_value = []

        result = self.finder(None)

        self.assertEqual(result, [])

    # Test 6: Preserve all candidates
    def test_combined_boxes(self):

        self.first.return_value = [[0, 0, 50, 20, 0.60]]
        self.second.return_value = [[5, 5, 60, 25, 0.30]]

        result = self.finder(None)

        self.assertEqual(
            result,
            self.first.return_value + self.second.return_value
        )

    # Test 7: Detection stage separation
    def test_stage_separation(self):

        cascade = SimpleNamespace(
            sides=(640, 1280),
            cascades=["small", "large"]
        )

        original = SimpleNamespace(
            candidates=SimpleNamespace(
                sources={
                    "cascade": cascade,
                    "red": "red_detector"
                }
            )
        )

        first, second = stages(original)

        self.assertEqual(
            first.sources["cascade"].sides,
            (640,)
        )

        self.assertEqual(second.sides, (1280,))

        self.assertEqual(
            original.candidates.sources["cascade"].sides,
            (640, 1280)
        )


if __name__ == "__main__":
    unittest.main()
