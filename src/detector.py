import hashlib

import cv2
import numpy as np

import preprocess


class CascadeDetector:
    def __init__(self, model_paths, scale_factor=1.1, min_neighbors=3, work_side=preprocess.WORK_SIDE):
        self.names = []
        self.cascades = []
        self.windows = []
        for name, path in model_paths.items():
            cascade = cv2.CascadeClassifier(str(path))
            if cascade.empty():
                raise ValueError(f"could not load the cascade file for '{name}': {path}")
            self.names.append(name)
            self.cascades.append(cascade)
            self.windows.append(tuple(int(v) for v in cascade.getOriginalWindowSize()))
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.work_side = work_side
        self.memo = {}

    def on_working(self, working):
        found = []
        for view, (cascade, window) in enumerate(zip(self.cascades, self.windows)):
            rects, _, weights = cascade.detectMultiScale3(
                working,
                scaleFactor=self.scale_factor,
                minNeighbors=self.min_neighbors,
                minSize=window,
                outputRejectLevels=True,
            )
            weights = np.asarray(weights, dtype=float).ravel()
            for (x, y, w, h), score in zip(rects, weights):
                found.append([float(x), float(y), float(x + w), float(y + h), float(score), view])
        return found

    def working_candidates(self, image_bgr, working):
        key = hashlib.blake2b(image_bgr.tobytes(), digest_size=16).digest() + str(image_bgr.shape).encode()
        if key not in self.memo:
            self.memo[key] = self.on_working(working)
        return self.memo[key]

    def raw(self, image_bgr):
        working, scale = preprocess.to_working(image_bgr, self.work_side)
        found = self.working_candidates(image_bgr, working)
        return [[d[0] / scale, d[1] / scale, d[2] / scale, d[3] / scale, d[4], d[5]] for d in found]

    def __call__(self, image_bgr):
        return [d[:5] for d in self.raw(image_bgr)]

    def clear(self):
        self.memo = {}
