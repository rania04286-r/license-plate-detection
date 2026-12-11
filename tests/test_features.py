import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import synthetic


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.gray, self.box = synthetic.scene(self.rng)

    def test_length_matches_declared_length(self):
        for spec in (
            features.FeatureSpec(),
            features.FeatureSpec(use_lbp=False),
            features.FeatureSpec(use_shape=False),
            features.FeatureSpec(use_hog=False),
            features.FeatureSpec(cell=16, orientations=6),
        ):
            vector = features.describe(self.gray, self.box, spec)
            self.assertEqual(vector.shape[0], features.feature_length(spec))
            self.assertTrue(np.isfinite(vector).all())

    def test_default_length(self):
        self.assertEqual(features.feature_length(), 756 + 80 + 5)

    def test_same_input_gives_same_vector(self):
        a = features.describe(self.gray, self.box)
        b = features.describe(self.gray, self.box.copy())
        self.assertTrue(np.array_equal(a, b))

    def test_patch_has_fixed_size(self):
        patch = features.crop_patch(self.gray, self.box)
        self.assertEqual(patch.shape, (features.PATCH_SIZE[1], features.PATCH_SIZE[0]))

    def test_box_on_image_border_is_handled(self):
        height, width = self.gray.shape
        for box in ([0, 0, 30, 10], [width - 20, height - 8, width, height], [-5, -5, 20, 10]):
            vector = features.describe(self.gray, box)
            self.assertEqual(vector.shape[0], features.feature_length())

    def test_lbp_histograms_sum_to_one_per_cell(self):
        patch = features.crop_patch(self.gray, self.box)
        histogram = features.lbp_histogram(patch)
        cells = features.FeatureSpec().lbp_grid[0] * features.FeatureSpec().lbp_grid[1]
        sums = histogram.reshape(cells, features.LBP_BINS).sum(axis=1)
        self.assertTrue(np.allclose(sums, 1.0))

    def test_plate_and_background_differ(self):
        plate = features.describe(self.gray, self.box)
        w, h = self.box[2] - self.box[0], self.box[3] - self.box[1]
        elsewhere = [5.0, 5.0, 5.0 + w, 5.0 + h]
        if elsewhere[2] > self.box[0] and elsewhere[3] > self.box[1]:
            elsewhere = [self.gray.shape[1] - w - 5, self.gray.shape[0] - h - 5, self.gray.shape[1] - 5, self.gray.shape[0] - 5]
        other = features.describe(self.gray, elsewhere)
        self.assertGreater(np.abs(plate - other).sum(), 1.0)

    def test_empty_candidate_list(self):
        self.assertEqual(features.describe_many(self.gray, []).shape, (0, features.feature_length()))


if __name__ == "__main__":
    unittest.main()
