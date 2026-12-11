import cv2
import numpy as np


def scene(rng, height=240, width=360):
    base = rng.integers(60, 160, (height // 12, width // 12), dtype=np.uint8)
    gray = cv2.resize(base, (width, height), interpolation=cv2.INTER_CUBIC)
    noise = rng.normal(0, 6, gray.shape)
    gray = np.clip(gray.astype(float) + noise, 0, 255).astype(np.uint8)
    w = int(rng.integers(70, 120))
    h = int(w / rng.uniform(2.6, 3.8))
    x = int(rng.integers(10, width - w - 10))
    y = int(rng.integers(10, height - h - 10))
    gray[y:y + h, x:x + w] = 225
    for k in range(6, w - 6, 9):
        gray[y + 4:y + h - 4, x + k:x + k + 4] = 30
    return gray, [float(x), float(y), float(x + w), float(y + h)]


def jitter(box, rng, amount=0.15):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return [
        x1 + rng.uniform(-amount, amount) * w,
        y1 + rng.uniform(-amount, amount) * h,
        x2 + rng.uniform(-amount, amount) * w,
        y2 + rng.uniform(-amount, amount) * h,
    ]


def background_boxes(box, rng, shape, count=4):
    height, width = shape
    w, h = box[2] - box[0], box[3] - box[1]
    out = []
    while len(out) < count:
        x = rng.uniform(0, width - w)
        y = rng.uniform(0, height - h)
        candidate = [x, y, x + w, y + h]
        if candidate[2] < box[0] or candidate[0] > box[2] or candidate[3] < box[1] or candidate[1] > box[3]:
            out.append(candidate)
    return out
