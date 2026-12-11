import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features
import recheck
import synthetic


def make_set(seed, scenes):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(scenes):
        gray, box = synthetic.scene(rng)
        candidates = [synthetic.jitter(box, rng) for _ in range(3)] + synthetic.background_boxes(box, rng, gray.shape)
        parts.append((gray, candidates, [box]))
    return parts


def stack(parts, spec):
    pieces = [recheck.build_examples(g, c, r, spec) for g, c, r in parts]
    return [np.concatenate([p[i] for p in pieces]) for i in range(4)]


class IouTests(unittest.TestCase):
    def test_identical_and_disjoint(self):
        value = recheck.iou_matrix([[0, 0, 10, 10], [20, 20, 30, 30]], [[0, 0, 10, 10]])
        self.assertAlmostEqual(value[0, 0], 1.0)
        self.assertAlmostEqual(value[1, 0], 0.0)

    def test_half_overlap(self):
        value = recheck.iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])
        self.assertAlmostEqual(value[0, 0], 1 / 3)


class RecheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = features.FeatureSpec()
        cls.train = make_set(1, 60)
        cls.test = make_set(2, 25)
        cls.model = recheck.BoxRecheck(cls.spec).fit(*stack(cls.train, cls.spec))

    def test_examples_have_consistent_shapes(self):
        matrix, labels, offsets, usable = stack(self.train, self.spec)
        self.assertEqual(matrix.shape[0], labels.shape[0])
        self.assertEqual(offsets.shape, (labels.shape[0], 4))
        self.assertEqual(usable.shape, labels.shape)
        self.assertGreater(labels.sum(), 0)
        self.assertLess(labels.sum(), labels.shape[0])

    def test_scores_separate_plates_from_background(self):
        matrix, labels, _, _ = stack(self.test, self.spec)
        self.assertGreater(roc_auc_score(labels, self.model.scores(matrix)), 0.95)

    def test_refinement_moves_boxes_toward_reference(self):
        before, after = [], []
        for gray, candidates, references in self.test:
            positives = candidates[:3]
            matrix = features.describe_many(gray, positives, self.spec)
            moved = self.model.adjust(positives, matrix, gray.shape)
            before.append(recheck.iou_matrix(positives, references).max(axis=1))
            after.append(recheck.iou_matrix(moved, references).max(axis=1))
        self.assertGreater(np.concatenate(after).mean(), np.concatenate(before).mean())

    def test_apply_returns_boxes_inside_image(self):
        gray, candidates, _ = self.test[0]
        found = self.model.apply(gray, candidates)
        height, width = gray.shape
        self.assertEqual(len(found), len(candidates))
        for x1, y1, x2, y2, score in found:
            self.assertTrue(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
            self.assertTrue(0.0 <= score <= 1.0)

    def test_apply_with_no_candidates(self):
        self.assertEqual(self.model.apply(self.test[0][0], []), [])

    def test_refinement_can_be_switched_off(self):
        model = recheck.BoxRecheck(self.spec, refine=False).fit(*stack(self.train, self.spec))
        gray, candidates, _ = self.test[0]
        matrix = features.describe_many(gray, candidates, self.spec)
        moved = model.adjust(candidates, matrix, gray.shape)
        self.assertTrue(np.allclose(moved, np.asarray(candidates)))


if __name__ == "__main__":
    unittest.main()
