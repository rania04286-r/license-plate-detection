import json
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import detector
import plate_evalscnd as ev
import plate_type as pt

SIDES = (640, 1280)
SCALE_FACTOR = 1.2
MIN_NEIGHBORS = 1
IOU_PLATE = 0.5
POSITION_COLUMNS = 2
IOU_BACKGROUND = 0.3
IMAGES_PER_CLASS = 300
NEGATIVES_PER_IMAGE = 20
SCORER_GRID = (("logistic", 0.1), ("forest", None), ("boosting", None))

RED_SIDE = 1280
RED_HUE = (10, 165)
RED_MIN_SATURATION = 70
RED_MIN_VALUE = 40
RED_CLOSE = 7
RED_MIN_FILL = 0.35
RED_ASPECT = (0.8, 6.0)
RED_MIN_SIZE = (12, 6)
RED_KEEP = 15
RED_GROW = (0.0, 0.1)


class CandidateFinder:
    """Runs the team's two cascades at several working sizes and keeps every box they return.

    At 640 the smallest box a cascade can return is its window (52x16 or 32x24 pixels),
    so plates smaller than that are never found. Running again at 1280 halves that limit.
    """

    def __init__(self, model_paths, sides=SIDES, scale_factor=SCALE_FACTOR, min_neighbors=MIN_NEIGHBORS):
        self.sides = tuple(sides)
        self.cascades = [detector.CascadeDetector(model_paths, scale_factor, min_neighbors, side) for side in self.sides]

    def __call__(self, image):
        height, width = image.shape[:2]
        found = []
        for cascade in self.cascades:
            found.extend(cascade(image))
            cascade.clear()
        return ev.clean_dets(found, width, height)


class RedCandidates:
    """Red plate areas found by colour: military plates are white characters on a red background.

    The photo is resized to RED_SIDE on its long side and turned into HSV. A pixel is red when its hue
    is at most RED_HUE[0] or at least RED_HUE[1] (OpenCV hue runs 0 to 180) and it is saturated and
    bright enough. A small closing joins the red background around the characters. Each connected red
    area whose shape could be a plate (size, width to height, share of red inside its box) becomes a
    candidate, as found and grown by 10% on each side, because the annotated box often includes the frame.
    """

    def __init__(self, side=RED_SIDE, hue=RED_HUE, min_saturation=RED_MIN_SATURATION, min_value=RED_MIN_VALUE,
                 close=RED_CLOSE, min_fill=RED_MIN_FILL, aspect=RED_ASPECT, min_size=RED_MIN_SIZE, keep=RED_KEEP, grow=RED_GROW):
        self.side, self.hue, self.min_saturation, self.min_value = side, hue, min_saturation, min_value
        self.close, self.min_fill, self.aspect, self.min_size, self.keep, self.grow = close, min_fill, aspect, min_size, keep, tuple(grow)

    def mask(self, image):
        height, width = image.shape[:2]
        scale = self.side / max(height, width)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        hue, saturation, value = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        red = ((hue <= self.hue[0]) | (hue >= self.hue[1])) & (saturation >= self.min_saturation) & (value >= self.min_value)
        red = red.astype(np.uint8) * 255
        if self.close:
            red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((self.close, self.close), np.uint8))
        return red, scale

    def __call__(self, image):
        height, width = image.shape[:2]
        red, scale = self.mask(image)
        count, _, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
        areas = []
        for i in range(1, count):
            x, y, w, h, area = (int(v) for v in stats[i])
            if w < self.min_size[0] or h < self.min_size[1] or not self.aspect[0] <= w / h <= self.aspect[1]:
                continue
            fill = area / (w * h)
            if fill >= self.min_fill:
                areas.append(([x / scale, y / scale, (x + w) / scale, (y + h) / scale], float(fill * np.sqrt(area))))
        areas.sort(key=lambda a: -a[1])
        boxes = []
        for (x1, y1, x2, y2), score in areas[: self.keep]:
            for g in self.grow:
                dx, dy = g * (x2 - x1), g * (y2 - y1)
                boxes.append([x1 - dx, y1 - dy, x2 + dx, y2 + dy, score])
        return ev.clean_dets(boxes, width, height)


class CombinedCandidates:
    """Several ways of proposing boxes, used together. `tagged` also says which one found each box."""

    def __init__(self, sources):
        self.sources = dict(sources)

    def tagged(self, image):
        return [(box, name) for name, source in self.sources.items() for box in source(image)]

    def __call__(self, image):
        return [box for box, _ in self.tagged(image)]


def as_sources(candidates):
    if isinstance(candidates, CombinedCandidates):
        return candidates.sources
    if isinstance(candidates, dict):
        return candidates
    return {"cascade": candidates}


def tagged_boxes(image, candidates):
    return [(box[:4], name) for name, source in as_sources(candidates).items() for box in source(image)]


def describe_boxes(image, boxes, groups=pt.FEATURE_GROUPS, position=True):
    """The type classifier's features for each box, plus where the box sits in the photo (0 to 1)."""
    height, width = image.shape[:2]
    rows = []
    for box in boxes:
        row = {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "width": width, "height": height}
        parts = [pt.describe(pt.crop_plate(image, box[:4]), row, groups)]
        if position:
            parts.append(np.array([(box[0] + box[2]) / 2 / width, (box[1] + box[3]) / 2 / height], dtype=np.float32))
        rows.append(np.concatenate(parts))
    return np.vstack(rows)


def overlaps_with(boxes, references):
    return np.array([max(ev.iou(b[:4], r) for r in references) if references else 0.0 for b in boxes])


class PlateFinder:
    """Candidate boxes from the cascades, re-scored by how much each one looks like a plate."""

    def __init__(self, candidates, scorer, groups=pt.FEATURE_GROUPS):
        self.candidates = candidates
        self.scorer = scorer
        self.groups = groups

    def __call__(self, image):
        boxes = self.candidates(image)
        if not boxes:
            return []
        scores = self.scorer.predict_proba(describe_boxes(image, boxes, self.groups))[:, 1]
        return [[*[float(v) for v in b[:4]], float(s)] for b, s in zip(boxes, scores)]


def pick_training_images(rows, per_class=IMAGES_PER_CLASS, seed=pt.SEED):
    picked = []
    for label in pt.CLASSES:
        group = rows[rows["label"] == label]
        if len(group):
            picked.append(group.sample(n=min(per_class, len(group)), random_state=seed))
    return pd.concat(picked).reset_index(drop=True)


def training_examples(rows, manifest, data_dir, candidates, negatives=NEGATIVES_PER_IMAGE, seed=pt.SEED, groups=pt.FEATURE_GROUPS):
    """Plate boxes (annotated boxes plus candidates with IoU >= 0.5) against background candidates (IoU < 0.3).

    `candidates` is one way of proposing boxes, or a dict / CombinedCandidates of several.
    Returns the features, 1 for a plate box and 0 for background, and for each box the photo's
    plate type, where the box came from ("annotated", "detector" or "background"), which proposer
    found it ("annotation", "cascade", "red", ...) and the box with its matched annotated plate.
    """
    rng = np.random.default_rng(seed)
    by_image = manifest.set_index("image")
    features, labels, info = [], [], []
    for _, row in rows.iterrows():
        if row["split"] != "train":
            raise PermissionError("The plate scorer is trained on the train split only.")
        image = pt.read_image(by_image, row["image"], data_dir)
        references = [[float(v) for v in r] for r in json.loads(by_image.loc[row["image"], "boxes"])]
        tagged = tagged_boxes(image, candidates)
        overlap = overlaps_with([b for b, _ in tagged], references)
        found = [t for t, o in zip(tagged, overlap) if o >= IOU_PLATE]
        background = [t for t, o in zip(tagged, overlap) if o < IOU_BACKGROUND]
        if len(background) > negatives:
            background = [background[i] for i in sorted(rng.choice(len(background), negatives, replace=False))]
        chosen = [(r, "annotation") for r in references] + found + background
        features.append(describe_boxes(image, [b for b, _ in chosen], groups))
        labels.extend([1] * (len(references) + len(found)) + [0] * len(background))
        sources = ["annotated"] * len(references) + ["detector"] * len(found) + ["background"] * len(background)
        for (box, found_by), source in zip(chosen, sources):
            matched = max(references, key=lambda r: ev.iou(box[:4], r)) if source != "background" else [np.nan] * 4
            info.append({"image": row["image"], "label": row["label"], "source": source, "found_by": found_by,
                         **dict(zip(("x1", "y1", "x2", "y2"), [float(v) for v in box[:4]])),
                         **dict(zip(("ref_x1", "ref_y1", "ref_x2", "ref_y2"), [float(v) for v in matched]))})
    return np.vstack(features), np.array(labels), pd.DataFrame(info)


def finder_shifts(info):
    """How each of the finder's plate boxes sits against its annotated plate: the move of each edge
    (left, top, right, bottom) as a fraction of the plate's width or height."""
    d = info[info["source"] == "detector"]
    width = (d["ref_x2"] - d["ref_x1"]).clip(lower=1.0).to_numpy()
    height = (d["ref_y2"] - d["ref_y1"]).clip(lower=1.0).to_numpy()
    return np.column_stack([
        (d["x1"] - d["ref_x1"]).to_numpy() / width, (d["y1"] - d["ref_y1"]).to_numpy() / height,
        (d["x2"] - d["ref_x2"]).to_numpy() / width, (d["y2"] - d["ref_y2"]).to_numpy() / height,
    ])


def shifted_copy(rows, shifts, seed=pt.SEED):
    """The same plates with each box moved by a shift drawn at random from the finder's own shifts,
    so the classifier sees boxes that are off in the way the finder's boxes are off."""
    rng = np.random.default_rng(seed)
    move = shifts[rng.integers(0, len(shifts), len(rows))]
    width = (rows["x2"] - rows["x1"]).to_numpy(dtype=float)
    height = (rows["y2"] - rows["y1"]).to_numpy(dtype=float)
    out = rows.copy()
    out["x1"] = np.clip(rows["x1"].to_numpy() + move[:, 0] * width, 0, rows["width"].to_numpy())
    out["y1"] = np.clip(rows["y1"].to_numpy() + move[:, 1] * height, 0, rows["height"].to_numpy())
    out["x2"] = np.clip(rows["x2"].to_numpy() + move[:, 2] * width, 0, rows["width"].to_numpy())
    out["y2"] = np.clip(rows["y2"].to_numpy() + move[:, 3] * height, 0, rows["height"].to_numpy())
    out["x2"] = np.maximum(out["x2"], out["x1"] + 2)
    out["y2"] = np.maximum(out["y2"], out["y1"] + 2)
    return out


def candidate_cache(rows, manifest, data_dir, candidates, groups=pt.FEATURE_GROUPS):
    """For each photo: its candidate boxes, their features, their overlap with the annotated plates
    and which proposer found each one."""
    by_image = manifest.set_index("image")
    cache = []
    for _, row in rows.iterrows():
        if row["split"] == "test":
            raise PermissionError("The test set is locked until the final evaluation (Stage 5).")
        image = pt.read_image(by_image, row["image"], data_dir)
        references = json.loads(by_image.loc[row["image"], "boxes"])
        tagged = tagged_boxes(image, candidates)
        boxes = [b for b, _ in tagged]
        cache.append(
            {
                "image": row["image"],
                "label": row["label"],
                "features": describe_boxes(image, boxes, groups) if boxes else None,
                "overlap": overlaps_with(boxes, references),
                "source": np.array([name for _, name in tagged], dtype=object),
            }
        )
    return cache


def _kept(entry, sources):
    if entry["features"] is None:
        return None
    if sources is None or "source" not in entry:
        return np.ones(len(entry["overlap"]), dtype=bool)
    keep = np.isin(entry["source"], list(sources))
    return keep if keep.any() else None


def make_scorer(kind="logistic", c=0.1, seed=pt.SEED):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))
    if kind == "forest":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed)
    if kind == "boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=False, class_weight="balanced", random_state=seed)
    raise ValueError(f"unknown scorer: {kind}")


def top_choice(cache, scorer, sources=None):
    """For each photo: the features of its highest-scoring candidate (None if it has none) and whether
    that box is on the plate. `sources` keeps only the candidates found by those proposers."""
    out = []
    for entry in cache:
        keep = _kept(entry, sources)
        if keep is None:
            out.append((None, False))
            continue
        features, overlap = entry["features"][keep], entry["overlap"][keep]
        best = int(np.argmax(scorer.predict_proba(features)[:, 1]))
        out.append((features[best], bool(overlap[best] >= IOU_PLATE)))
    return out


def located_share(cache, scorer, sources=None):
    """Share of photos whose highest-scoring candidate overlaps a plate with IoU >= 0.5 (no box counts as a miss)."""
    hits = [hit for _, hit in top_choice(cache, scorer, sources)]
    return float(np.mean(hits)) if hits else 0.0


def predict_top(cache, scorer, classifier, no_plate="no plate found", sources=None):
    """Plate type for each photo's highest-scoring candidate, using the classifier's own features (box position removed)."""
    out = []
    for features, _ in top_choice(cache, scorer, sources):
        out.append(no_plate if features is None else classifier.predict(features[None, :-POSITION_COLUMNS])[0])
    return np.array(out, dtype=object)


def size_check(rows, manifest, data_dir, model_paths, sides=(640, 1280, 1920), scale_factor=SCALE_FACTOR, min_neighbors=MIN_NEIGHBORS):
    """For each photo and working size: does any candidate land on the plate, and how long does that size take."""
    by_image = manifest.set_index("image")
    finders = {side: CandidateFinder(model_paths, (side,), scale_factor, min_neighbors) for side in sides}
    out = []
    for _, row in rows.iterrows():
        if row["split"] == "test":
            raise PermissionError("The test set is locked until the final evaluation (Stage 5).")
        image = pt.read_image(by_image, row["image"], data_dir)
        references = json.loads(by_image.loc[row["image"], "boxes"])
        entry = {"image": row["image"], "label": row["label"]}
        for side, finder in finders.items():
            started = time.perf_counter()
            boxes = finder(image)
            entry[f"ms_{side}"] = (time.perf_counter() - started) * 1000
            entry[f"found_{side}"] = bool(len(boxes)) and bool(overlaps_with(boxes, references).max() >= IOU_PLATE)
        out.append(entry)
    return pd.DataFrame(out)


def candidate_recall(cache, sources=None):
    hits = []
    for entry in cache:
        keep = _kept(entry, sources)
        hits.append(keep is not None and bool(entry["overlap"][keep].max() >= IOU_PLATE))
    return float(np.mean(hits)) if hits else 0.0


def choose_scorer(x_train, y_train, tune_cache, grid=SCORER_GRID, seed=pt.SEED):
    """Fits each scorer on train and keeps the one that puts the top box on a plate most often on tune."""
    scores, fitted = {}, {}
    for kind, c in grid:
        started = time.perf_counter()
        scorer = make_scorer(kind, c, seed).fit(x_train, y_train)
        name = kind if c is None else f"{kind} C={c}"
        scores[name] = {"tune_located": round(located_share(tune_cache, scorer), 4), "fit_seconds": round(time.perf_counter() - started, 1)}
        fitted[name] = scorer
    best = max(scores, key=lambda n: scores[n]["tune_located"])
    return best, fitted[best], scores
