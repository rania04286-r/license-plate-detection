import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocess import to_working, working_steps
from src.preprocess_options import (
    CONTRASTS,
    make_preprocessor,
    option_grid,
    to_working_with,
    working_steps_with,
)

SHAPES = [(480, 640), (768, 1024), (300, 200), (90, 160), (640, 640)]


def pictures(seed=42):
    rng = np.random.default_rng(seed)
    out = []
    for height, width in SHAPES:
        image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
        out.append(cv2.GaussianBlur(image, (5, 5), 0))
    return out


def low_contrast_picture(seed=42):
    rng = np.random.default_rng(seed)
    gray = rng.integers(100, 130, (240, 360), dtype=np.uint8)
    gray[100:140, 120:240] = 140
    gray[108:132, 130:230:12] = 105
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class DefaultMatchesTeamCode(unittest.TestCase):
    def test_default_equals_to_working(self):
        for image in pictures():
            expected, expected_scale = to_working(image)
            result, scale = to_working_with(image)
            self.assertTrue(np.array_equal(result, expected))
            self.assertEqual(scale, expected_scale)

    def test_other_sides_equal_to_working(self):
        for side in (320, 480, 800, 1024):
            for image in pictures():
                expected, expected_scale = to_working(image, side)
                result, scale = to_working_with(image, side=side)
                self.assertTrue(np.array_equal(result, expected))
                self.assertEqual(scale, expected_scale)

    def test_steps_match_working_steps(self):
        for image in pictures():
            team = working_steps(image)
            mine_none = working_steps_with(image, contrast="none")
            mine_equalise = working_steps_with(image, contrast="equalise")
            self.assertTrue(np.array_equal(mine_none["working"], team["resized"]))
            self.assertTrue(np.array_equal(mine_equalise["working"], team["equalised"]))
            self.assertEqual(mine_none["scale"], team["scale"])


class WorkingSize(unittest.TestCase):
    def test_longer_side_is_side(self):
        for side in (320, 640, 800):
            for image in pictures():
                result, scale = to_working_with(image, side=side)
                self.assertEqual(max(result.shape), side)
                self.assertAlmostEqual(scale, side / max(image.shape[:2]))

    def test_small_picture_is_enlarged(self):
        result, scale = to_working_with(pictures()[3], side=640)
        self.assertGreater(scale, 1)
        self.assertEqual(result.shape, (360, 640))

    def test_bad_side_raises(self):
        image = pictures()[0]
        for side in (0, -5, 2.5):
            with self.assertRaises(ValueError):
                to_working_with(image, side=side)


class Contrast(unittest.TestCase):
    def test_every_option_returns_grey_uint8_of_same_size(self):
        image = pictures()[0]
        shapes = set()
        for contrast in CONTRASTS:
            result, _ = to_working_with(image, contrast=contrast)
            self.assertEqual(result.dtype, np.uint8)
            self.assertEqual(result.ndim, 2)
            shapes.add(result.shape)
        self.assertEqual(len(shapes), 1)

    def test_none_keeps_the_grey_values(self):
        image = low_contrast_picture()
        result, _ = to_working_with(image, side=360, contrast="none")
        self.assertTrue(np.array_equal(result, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))

    def test_equalise_and_clahe_raise_low_contrast(self):
        image = low_contrast_picture()
        none, _ = to_working_with(image, contrast="none")
        for contrast in ("equalise", "clahe"):
            result, _ = to_working_with(image, contrast=contrast)
            self.assertGreater(result.std(), 2 * none.std())

    def test_clahe_differs_from_equalise(self):
        image = low_contrast_picture()
        equalised, _ = to_working_with(image, contrast="equalise")
        clahe, _ = to_working_with(image, contrast="clahe")
        self.assertFalse(np.array_equal(equalised, clahe))

    def test_clahe_clip_changes_the_result(self):
        image = low_contrast_picture()
        soft, _ = to_working_with(image, contrast="clahe", clip=1.0)
        strong, _ = to_working_with(image, contrast="clahe", clip=4.0)
        self.assertGreater(strong.std(), soft.std())

    def test_unknown_contrast_raises(self):
        with self.assertRaises(ValueError):
            to_working_with(pictures()[0], contrast="gamma")


class Helpers(unittest.TestCase):
    def test_input_is_not_changed(self):
        image = pictures()[1]
        before = image.copy()
        for contrast in CONTRASTS:
            to_working_with(image, contrast=contrast)
        self.assertTrue(np.array_equal(image, before))

    def test_same_input_gives_same_output(self):
        image = pictures()[2]
        for contrast in CONTRASTS:
            first, _ = to_working_with(image, contrast=contrast)
            second, _ = to_working_with(image, contrast=contrast)
            self.assertTrue(np.array_equal(first, second))

    def test_preprocessor_matches_function(self):
        image = pictures()[0]
        prepare = make_preprocessor(side=800, contrast="clahe")
        result, scale = prepare(image)
        expected, expected_scale = to_working_with(image, side=800, contrast="clahe")
        self.assertTrue(np.array_equal(result, expected))
        self.assertEqual(scale, expected_scale)
        self.assertEqual(prepare.settings["side"], 800)

    def test_preprocessor_checks_settings_early(self):
        with self.assertRaises(ValueError):
            make_preprocessor(contrast="sharpen")
        with self.assertRaises(ValueError):
            make_preprocessor(side=0)

    def test_option_grid_covers_every_pair(self):
        grid = option_grid()
        self.assertEqual(len(grid), 9)
        self.assertEqual(len({(o["side"], o["contrast"]) for o in grid}), 9)


if __name__ == "__main__":
    unittest.main()
