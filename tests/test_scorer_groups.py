import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import plate_finder as pf
import plate_type as pt
import scorer_groups as sg
import synthetic


class Recorder:
    def __init__(self):
        self.seen = []

    def fit(self, x, y):
        self.seen.append(("fit", x.shape))
        return self

    def predict_proba(self, x):
        self.seen.append(("predict", x.shape))
        return np.column_stack([1 - x[:, 0], x[:, 0]])


class FirstColumn:
    def predict_proba(self, x):
        return np.column_stack([1 - x[:, 0], x[:, 0]])


class BySecondColumn:
    def predict(self, x):
        return np.where(x[:, 1] > 0.5, "military", "car")


def entry(name, label, rows, hits_at):
    rng = np.random.default_rng(len(name))
    count = len(rows)
    features = np.zeros((count, 6), dtype=np.float32)
    features[:, 0] = rows
    features[:, 1] = rng.random(count)
    overlap = np.zeros(count)
    if hits_at is not None:
        overlap[hits_at] = 0.9
    return {"image": name, "label": label, "features": features if count else None, "overlap": overlap, "source": np.array(["cascade"] * count, dtype=object)}


def small_cache():
    return [
        entry("a.jpg", "car", [0.1, 0.9, 0.3], 1),
        entry("b.jpg", "military", [0.8, 0.2], 0),
        entry("c.jpg", "foreign", [], None),
        entry("d.jpg", "car", [0.4, 0.2, 0.7], 0),
    ]


class Columns(unittest.TestCase):
    def test_ranges_are_next_to_each_other_and_end_with_position(self):
        ranges = sg.column_ranges()
        self.assertEqual(list(ranges), ["colour", "shape", "hog", "lbp", "position"])
        self.assertEqual(ranges["colour"][0], 0)
        previous = 0
        for start, stop in ranges.values():
            self.assertEqual(start, previous)
            self.assertGreater(stop, start)
            previous = stop
        self.assertEqual(ranges["position"][1] - ranges["position"][0], pf.POSITION_COLUMNS)

    def test_total_is_what_the_finder_describes(self):
        image = synthetic.scene(np.random.default_rng(3))[0]
        image = np.dstack([image, image, image])
        width = pf.describe_boxes(image, [[20, 20, 120, 60]]).shape[1]
        self.assertEqual(sg.total_columns(sg.column_ranges()), width)

    def test_each_range_matches_its_group_alone(self):
        ranges = sg.column_ranges()
        crop, row = sg.sample_picture(), sg.sample_row()
        for group in pt.FEATURE_GROUPS:
            start, stop = ranges[group]
            self.assertEqual(stop - start, len(pt.describe(crop, row, (group,))))

    def test_kept_columns_drop_exactly_one_range(self):
        ranges = sg.column_ranges()
        total = sg.total_columns(ranges)
        self.assertEqual(len(sg.kept_columns(ranges)), total)
        for group, (start, stop) in ranges.items():
            kept = sg.kept_columns(ranges, group)
            self.assertEqual(len(kept), total - (stop - start))
            self.assertFalse(set(range(start, stop)) & set(kept.tolist()))

    def test_table_has_one_row_per_group(self):
        table = sg.ranges_table(sg.column_ranges())
        self.assertEqual(list(table["group"]), ["colour", "shape", "HOG", "LBP", "box position"])
        self.assertEqual(int(table["columns"].sum()), sg.total_columns(sg.column_ranges()))


class Scorers(unittest.TestCase):
    def test_model_only_sees_the_kept_columns(self):
        recorder = Recorder()
        scorer = sg.ColumnScorer(recorder, [0, 2, 3])
        x = np.random.default_rng(0).random((5, 6))
        scorer.fit(x, np.array([0, 1, 0, 1, 1]))
        scorer.predict_proba(x)
        self.assertEqual(recorder.seen, [("fit", (5, 3)), ("predict", (5, 3))])

    def test_six_scorers_with_the_right_columns(self):
        ranges = sg.column_ranges()
        scorers = sg.make_scorers(ranges)
        self.assertEqual(list(scorers), ["full", "no colour", "no shape", "no HOG", "no LBP", "no box position"])
        total = sg.total_columns(ranges)
        self.assertEqual(len(scorers["full"].keep), total)
        self.assertEqual(len(scorers["no HOG"].keep), total - (ranges["hog"][1] - ranges["hog"][0]))
        self.assertEqual(len(scorers["no box position"].keep), total - pf.POSITION_COLUMNS)

    def test_scorers_all_use_the_same_kind_of_model(self):
        scorers = sg.make_scorers(sg.column_ranges())
        kinds = {type(s.model).__name__ for s in scorers.values()}
        self.assertEqual(kinds, {type(pf.make_scorer("boosting")).__name__})

    def test_a_scorer_can_be_fitted_and_used_by_the_finder_functions(self):
        rng = np.random.default_rng(1)
        ranges = {"colour": (0, 2), "shape": (2, 3), "position": (3, 5)}
        x = rng.random((200, 5))
        y = (x[:, 0] > 0.5).astype(int)
        scorer = sg.make_scorers(ranges)["no shape"].fit(x, y)
        cache = [entry("a.jpg", "car", [0.1, 0.9], 1)]
        cache[0]["features"] = np.hstack([cache[0]["features"][:, :1], rng.random((2, 4))]).astype(np.float32)
        self.assertEqual(pf.located_share(cache, scorer), 1.0)


class Cache(unittest.TestCase):
    def test_saved_cache_comes_back_the_same_without_pickle(self):
        cache = small_cache()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.npz"
            sg.save_cache(path, cache)
            loaded = sg.load_cache(path)
        self.assertEqual(len(loaded), len(cache))
        for before, after in zip(cache, loaded):
            self.assertEqual(before["image"], after["image"])
            self.assertEqual(before["label"], after["label"])
            self.assertEqual(list(before["source"]), list(after["source"]))
            np.testing.assert_allclose(before["overlap"], after["overlap"])
            if before["features"] is None:
                self.assertIsNone(after["features"])
            else:
                np.testing.assert_allclose(before["features"], after["features"])

    def test_loaded_cache_works_with_the_finder_functions(self):
        cache = small_cache()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.npz"
            sg.save_cache(path, cache)
            loaded = sg.load_cache(path)
        self.assertEqual(pf.located_share(loaded, FirstColumn()), pf.located_share(cache, FirstColumn()))
        self.assertEqual(pf.candidate_recall(loaded), pf.candidate_recall(cache))
        self.assertEqual(pf.candidate_recall(loaded, ["cascade"]), pf.candidate_recall(cache, ["cascade"]))


class Running(unittest.TestCase):
    def test_hits_and_types_for_each_photo(self):
        class Second:
            def predict(self, x):
                return np.where(x[:, 0] > 0.5, "military", "car")

        hits, predicted = sg.run_scorer(small_cache(), FirstColumn(), Second())
        self.assertEqual(hits.tolist(), [True, True, False, False])
        self.assertEqual(predicted.tolist(), ["military", "military", sg.NO_PLATE, "military"])

    def test_same_answer_as_the_finders_own_functions(self):
        cache = small_cache()
        hits, predicted = sg.run_scorer(cache, FirstColumn(), BySecondColumn())
        self.assertEqual(float(hits.mean()), pf.located_share(cache, FirstColumn()))
        expected = pf.predict_top(cache, FirstColumn(), BySecondColumn())
        self.assertEqual(predicted.tolist(), expected.tolist())

    def test_no_candidates_anywhere(self):
        cache = [entry("c.jpg", "foreign", [], None), entry("e.jpg", "car", [], None)]
        hits, predicted = sg.run_scorer(cache, FirstColumn(), BySecondColumn())
        self.assertFalse(hits.any())
        self.assertEqual(predicted.tolist(), [sg.NO_PLATE, sg.NO_PLATE])

    def test_share_by_class(self):
        out = sg.share_by_class(["car", "car", "military", "foreign"], [True, False, True, False])
        self.assertEqual(out["car"], 0.5)
        self.assertEqual(out["military"], 1.0)
        self.assertEqual(out["foreign"], 0.0)
        self.assertTrue(np.isnan(out["diplomatic"]))
        self.assertEqual(list(out.index), list(pt.CLASSES))


class Intervals(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.groups = np.repeat(np.arange(60), 2)
        self.a = rng.random(120) < 0.6
        self.b = self.a | (rng.random(120) < 0.3)

    def test_no_change_when_both_are_the_same(self):
        out = sg.paired_share_change(self.a, self.a, self.groups, n=200)
        self.assertEqual(out["change"], 0.0)
        self.assertFalse(out["excludes_zero"])

    def test_clear_gain_excludes_zero(self):
        out = sg.paired_share_change(self.a, self.b, self.groups, n=300)
        self.assertGreater(out["change"], 0)
        self.assertGreater(out["ci_low"], 0)
        self.assertTrue(out["excludes_zero"])

    def test_sign_flips_when_the_two_swap(self):
        up = sg.paired_share_change(self.a, self.b, self.groups, n=200)
        down = sg.paired_share_change(self.b, self.a, self.groups, n=200)
        self.assertAlmostEqual(up["change"], -down["change"], places=4)
        self.assertAlmostEqual(up["ci_low"], -down["ci_high"], places=4)

    def test_same_seed_same_answer(self):
        first = sg.paired_share_change(self.a, self.b, self.groups, n=100)
        second = sg.paired_share_change(self.a, self.b, self.groups, n=100)
        self.assertEqual(first, second)

    def test_share_interval_surrounds_the_share(self):
        low, high = sg.share_interval(self.a, self.groups, n=300)
        self.assertLess(low, float(self.a.mean()))
        self.assertGreater(high, float(self.a.mean()))

    def test_resamples_keep_whole_groups(self):
        for picked in sg.resamples(self.groups, 20, 1):
            counts = np.bincount(self.groups[picked], minlength=60)
            self.assertTrue(set(counts.tolist()) <= {0, 2, 4, 6, 8, 10})


class Rows(unittest.TestCase):
    def test_result_row_matches_the_numbers_it_is_given(self):
        truth = np.array(["car", "car", "military", "foreign", "motorbike", "car"], dtype=object)
        predicted = np.array(["car", "military", "military", sg.NO_PLATE, "motorbike", "car"], dtype=object)
        hits = np.array([True, True, True, False, True, True])
        groups = np.array([0, 1, 2, 3, 4, 5])
        row = sg.result_row("full", truth, predicted, hits, groups, 12.345)
        self.assertEqual(row["scorer"], "full")
        self.assertEqual(row["plates"], 6)
        self.assertAlmostEqual(row["share_located"], round(5 / 6, 4))
        self.assertAlmostEqual(row["accuracy"], round(4 / 6, 4))
        self.assertEqual(row["ms_per_photo"], 12.35)
        self.assertLessEqual(row["located_ci_low"], row["share_located"])
        self.assertGreaterEqual(row["located_ci_high"], row["share_located"])

    def test_description_time_is_positive(self):
        image = np.dstack([synthetic.scene(np.random.default_rng(2))[0]] * 3)
        seconds = sg.description_seconds([image, image], [[[20, 20, 120, 60]], []], pt.FEATURE_GROUPS)
        self.assertGreater(seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
