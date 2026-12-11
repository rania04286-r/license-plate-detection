import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
import preprocess

IOU_POSITIVE = 0.5
IOU_REFINE = 0.3


def iou_matrix(boxes, references):
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    references = np.asarray(references, dtype=float).reshape(-1, 4)
    left = np.maximum(boxes[:, None, 0], references[None, :, 0])
    top = np.maximum(boxes[:, None, 1], references[None, :, 1])
    right = np.minimum(boxes[:, None, 2], references[None, :, 2])
    bottom = np.minimum(boxes[:, None, 3], references[None, :, 3])
    inter = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area_a = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    area_b = (references[:, 2] - references[:, 0]) * (references[:, 3] - references[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def build_examples(gray, candidates, references, spec=features.FeatureSpec()):
    boxes = np.asarray([c[:4] for c in candidates], dtype=float).reshape(-1, 4)
    matrix = features.describe_many(gray, boxes, spec)
    count = len(boxes)
    overlaps = iou_matrix(boxes, references) if len(references) and count else np.zeros((count, 0))
    best = overlaps.max(axis=1) if overlaps.shape[1] else np.zeros(count)
    nearest = overlaps.argmax(axis=1) if overlaps.shape[1] else np.zeros(count, dtype=int)
    labels = (best >= IOU_POSITIVE).astype(int)
    usable = best >= IOU_REFINE
    offsets = np.zeros((count, 4))
    for i in np.flatnonzero(usable):
        x1, y1, x2, y2 = boxes[i]
        g = references[nearest[i]]
        w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        offsets[i] = [(g[0] - x1) / w, (g[1] - y1) / h, (g[2] - x2) / w, (g[3] - y2) / h]
    return matrix, labels, offsets, usable


class BoxRecheck:
    def __init__(self, spec=features.FeatureSpec(), C=0.1, alpha=10.0, refine=True):
        self.spec = spec
        self.C = C
        self.alpha = alpha
        self.refine = refine
        self.classifier = None
        self.regressor = None

    def fit(self, matrix, labels, offsets, usable):
        self.classifier = make_pipeline(
            StandardScaler(), LogisticRegression(C=self.C, class_weight="balanced", max_iter=3000)
        )
        self.classifier.fit(matrix, labels)
        if self.refine and usable.sum() >= 10:
            self.regressor = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
            self.regressor.fit(matrix[usable], offsets[usable])
        return self

    def scores(self, matrix):
        return self.classifier.predict_proba(matrix)[:, 1]

    def adjust(self, boxes, matrix, image_shape):
        boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
        if self.regressor is None or len(boxes) == 0:
            return boxes
        height, width = image_shape[:2]
        shift = self.regressor.predict(matrix)
        w = np.maximum(1.0, boxes[:, 2] - boxes[:, 0])
        h = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
        out = boxes.copy()
        out[:, 0] += shift[:, 0] * w
        out[:, 1] += shift[:, 1] * h
        out[:, 2] += shift[:, 2] * w
        out[:, 3] += shift[:, 3] * h
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, width)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, height)
        bad = (out[:, 2] - out[:, 0] < 2) | (out[:, 3] - out[:, 1] < 2)
        out[bad] = boxes[bad]
        return out

    def apply(self, gray, candidates):
        if len(candidates) == 0:
            return []
        boxes = np.asarray([c[:4] for c in candidates], dtype=float)
        matrix = features.describe_many(gray, boxes, self.spec)
        scores = self.scores(matrix)
        moved = self.adjust(boxes, matrix, gray.shape)
        return [[*moved[i].tolist(), float(scores[i])] for i in range(len(boxes))]


class RecheckDetector:
    def __init__(self, cascade, model):
        self.cascade = cascade
        self.model = model

    def __call__(self, image_bgr):
        working, scale = preprocess.to_working(image_bgr, self.cascade.work_side)
        candidates = self.cascade.working_candidates(image_bgr, working)
        found = self.model.apply(working, candidates)
        return [[v / scale for v in d[:4]] + [d[4]] for d in found]
