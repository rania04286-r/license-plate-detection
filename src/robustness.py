
import cv2
import numpy as np


def dim(image, factor=0.6):
    if not 0 <= factor <= 1:
        raise ValueError("factor must be between 0 and 1")
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def blur(image, size=5):
    if size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd number")
    return cv2.GaussianBlur(image, (size, size), 0)


def wrap_detector(detector, transform):
    def wrapped(image_bgr):
        changed = transform(image_bgr.copy())
        return detector(changed)
    return wrapped
