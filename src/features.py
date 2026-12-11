from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

PATCH_SIZE = (64, 32)
CONTEXT = 0.15
LBP_POINTS = 8
LBP_RADIUS = 1
LBP_BINS = LBP_POINTS + 2


@dataclass(frozen=True)
class FeatureSpec:
    cell: int = 8
    orientations: int = 9
    use_hog: bool = True
    use_lbp: bool = True
    use_shape: bool = True
    lbp_grid: tuple = (4, 2)


def context_box(box, image_shape, context=CONTEXT):
    height, width = image_shape[:2]
    x1, y1, x2, y2 = box
    pad_x, pad_y = (x2 - x1) * context, (y2 - y1) * context
    return [max(0.0, x1 - pad_x), max(0.0, y1 - pad_y), min(float(width), x2 + pad_x), min(float(height), y2 + pad_y)]


def crop_patch(gray, box, context=CONTEXT, size=PATCH_SIZE):
    x1, y1, x2, y2 = [int(round(v)) for v in context_box(box, gray.shape, context)]
    x2, y2 = max(x2, x1 + 2), max(y2, y1 + 2)
    region = gray[y1:y2, x1:x2]
    if region.size == 0:
        region = np.zeros((2, 2), dtype=np.uint8)
    return cv2.resize(region, size, interpolation=cv2.INTER_AREA)


def hog_vector(patch, spec=FeatureSpec()):
    return hog(
        patch,
        orientations=spec.orientations,
        pixels_per_cell=(spec.cell, spec.cell),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def lbp_histogram(patch, spec=FeatureSpec()):
    codes = local_binary_pattern(patch, LBP_POINTS, LBP_RADIUS, method="uniform")
    columns, rows = spec.lbp_grid
    height, width = codes.shape
    parts = []
    for r in range(rows):
        for c in range(columns):
            cell = codes[r * height // rows:(r + 1) * height // rows, c * width // columns:(c + 1) * width // columns]
            histogram = np.bincount(cell.astype(int).ravel(), minlength=LBP_BINS)[:LBP_BINS].astype(np.float32)
            parts.append(histogram / max(1.0, histogram.sum()))
    return np.concatenate(parts)


def shape_vector(patch, box, image_shape):
    height, width = image_shape[:2]
    box_w, box_h = max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1])
    grad_x = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    strength = np.sqrt(grad_x ** 2 + grad_y ** 2)
    return np.array(
        [
            np.log(box_w / box_h),
            np.log(box_w * box_h / float(width * height)),
            patch.mean() / 255.0,
            patch.std() / 255.0,
            strength.mean() / 255.0,
        ],
        dtype=np.float32,
    )


def describe(gray, box, spec=FeatureSpec()):
    patch = crop_patch(gray, box)
    parts = []
    if spec.use_hog:
        parts.append(hog_vector(patch, spec))
    if spec.use_lbp:
        parts.append(lbp_histogram(patch, spec))
    if spec.use_shape:
        parts.append(shape_vector(patch, box, gray.shape))
    return np.concatenate(parts)


def describe_many(gray, boxes, spec=FeatureSpec()):
    if len(boxes) == 0:
        return np.zeros((0, feature_length(spec)), dtype=np.float32)
    return np.vstack([describe(gray, box[:4], spec) for box in boxes])


def feature_length(spec=FeatureSpec()):
    probe = np.zeros((PATCH_SIZE[1], PATCH_SIZE[0]), dtype=np.uint8)
    total = 0
    if spec.use_hog:
        total += hog_vector(probe, spec).size
    if spec.use_lbp:
        total += spec.lbp_grid[0] * spec.lbp_grid[1] * LBP_BINS
    if spec.use_shape:
        total += 5
    return total
