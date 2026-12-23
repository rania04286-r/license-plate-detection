import time

import numpy as np
import pandas as pd

import plate_finder as pf
import plate_type as pt

LABELS = {"colour": "colour", "shape": "shape", "hog": "HOG", "lbp": "LBP", "position": "box position"}
NO_PLATE = "no plate found"


def sample_picture(seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (48, 96, 3), dtype=np.uint8)


def sample_row():
    return {"x1": 10.0, "y1": 8.0, "x2": 90.0, "y2": 40.0, "width": 200, "height": 100}


def column_ranges(crop=None, row=None):
    crop = sample_picture() if crop is None else crop
    row = sample_row() if row is None else row
    ranges, start = {}, 0
    for group in pt.FEATURE_GROUPS:
        size = len(pt.describe(crop, row, (group,)))
        ranges[group] = (start, start + size)
        start += size
    ranges["position"] = (start, start + pf.POSITION_COLUMNS)
    return ranges


def ranges_table(ranges):
    return pd.DataFrame([{"group": LABELS[g], "first_column": a, "last_column": b - 1, "columns": b - a} for g, (a, b) in ranges.items()])


def total_columns(ranges):
    return max(stop for _, stop in ranges.values())


def kept_columns(ranges, drop=None):
    keep = np.ones(total_columns(ranges), dtype=bool)
    if drop is not None:
        start, stop = ranges[drop]
        keep[start:stop] = False
    return np.flatnonzero(keep)


class ColumnScorer:
    def __init__(self, model, keep):
        self.model = model
        self.keep = np.asarray(keep)

    def fit(self, x, y):
        self.model.fit(x[:, self.keep], y)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(x[:, self.keep])


def make_scorers(ranges, kind="boosting"):
    scorers = {"full": ColumnScorer(pf.make_scorer(kind), kept_columns(ranges))}
    for group in ranges:
        scorers[f"no {LABELS[group]}"] = ColumnScorer(pf.make_scorer(kind), kept_columns(ranges, group))
    return scorers


def save_cache(path, cache):
    counts = np.array([len(e["overlap"]) for e in cache])
    stacked = [e["features"] for e in cache if e["features"] is not None]
    np.savez_compressed(
        path,
        image=np.array([e["image"] for e in cache]),
        label=np.array([e["label"] for e in cache]),
        counts=counts,
        features=np.vstack(stacked) if stacked else np.zeros((0, 0), dtype=np.float32),
        overlap=np.concatenate([np.asarray(e["overlap"], dtype=float) for e in cache]),
        source=np.concatenate([np.asarray(e["source"], dtype=str) for e in cache]),
    )


def load_cache(path):
    stored = np.load(path, allow_pickle=False)
    image, label, counts = stored["image"], stored["label"], stored["counts"]
    features, overlap, source = stored["features"], stored["overlap"], stored["source"]
    ends = np.cumsum(counts)
    starts = ends - counts
    cache = []
    for i, (a, b) in enumerate(zip(starts, ends)):
        cache.append(
            {
                "image": str(image[i]),
                "label": str(label[i]),
                "features": features[a:b] if b > a else None,
                "overlap": overlap[a:b],
                "source": source[a:b].astype(object),
            }
        )
    return cache


def run_scorer(cache, scorer, classifier):
    choices = pf.top_choice(cache, scorer)
    hits = np.array([hit for _, hit in choices], dtype=bool)
    predicted = np.full(len(choices), NO_PLATE, dtype=object)
    have = [i for i, (features, _) in enumerate(choices) if features is not None]
    if have:
        stacked = np.vstack([choices[i][0][: -pf.POSITION_COLUMNS] for i in have])
        predicted[have] = classifier.predict(stacked)
    return hits, predicted


def resamples(groups, n, seed):
    groups = np.asarray(groups)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield np.concatenate([members[i] for i in rng.choice(len(members), size=len(members), replace=True)])


def interval(values, level=0.95):
    tail = (1 - level) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))


def share_interval(hits, groups, n=pt.N_BOOTSTRAP, seed=pt.SEED, level=0.95):
    hits = np.asarray(hits, dtype=float)
    return interval([hits[picked].mean() for picked in resamples(groups, n, seed)], level)


def paired_share_change(hits_a, hits_b, groups, n=pt.N_BOOTSTRAP, seed=pt.SEED, level=0.95):
    a, b = np.asarray(hits_a, dtype=float), np.asarray(hits_b, dtype=float)
    low, high = interval([b[picked].mean() - a[picked].mean() for picked in resamples(groups, n, seed)], level)
    return {"change": round(float(b.mean() - a.mean()), 4), "ci_low": round(low, 4), "ci_high": round(high, 4), "excludes_zero": bool(low > 0 or high < 0)}


def result_row(name, truth, predicted, hits, groups, ms_per_photo):
    row = pt.summary_row(name, truth, predicted, groups, 0.0)
    low, high = share_interval(hits, groups)
    return {
        "scorer": name,
        "plates": row["plates"],
        "share_located": round(float(np.mean(hits)), 4),
        "located_ci_low": round(low, 4),
        "located_ci_high": round(high, 4),
        "accuracy": row["accuracy"],
        "macro_f1": row["macro_f1"],
        "macro_f1_ci_low": row["macro_f1_ci_low"],
        "macro_f1_ci_high": row["macro_f1_ci_high"],
        "macro_f1_4": row["macro_f1_4"],
        "macro_f1_4_ci_low": row["macro_f1_4_ci_low"],
        "macro_f1_4_ci_high": row["macro_f1_4_ci_high"],
        "ms_per_photo": round(ms_per_photo, 2),
    }


def share_by_class(labels, hits, order=pt.CLASSES):
    return pd.Series(np.asarray(hits, dtype=float)).groupby(np.asarray(labels)).mean().reindex(list(order)).round(3)


def description_seconds(images, box_lists, groups):
    started = time.perf_counter()
    for image, boxes in zip(images, box_lists):
        if boxes:
            pf.describe_boxes(image, boxes, groups)
    return (time.perf_counter() - started) / max(1, len(images))
