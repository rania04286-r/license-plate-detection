import cv2

WORK_SIDE = 640
CONTRASTS = ("none", "equalise", "clahe")
CLAHE_CLIP = 2.0
CLAHE_GRID = 8


def check_side(side):
    if int(side) != side or side < 1:
        raise ValueError(f"side must be a positive whole number, got {side!r}")
    return int(side)


def resize_longest(gray, side=WORK_SIDE):
    side = check_side(side)
    height, width = gray.shape
    scale = side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, size, interpolation=method), scale


def check_contrast(contrast):
    if contrast not in CONTRASTS:
        raise ValueError(f"contrast must be one of {CONTRASTS}, got {contrast!r}")
    return contrast


def apply_contrast(gray, contrast="equalise", clip=CLAHE_CLIP, grid=CLAHE_GRID):
    check_contrast(contrast)
    if contrast == "none":
        return gray.copy()
    if contrast == "equalise":
        return cv2.equalizeHist(gray)
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)


def to_working_with(image_bgr, side=WORK_SIDE, contrast="equalise", clip=CLAHE_CLIP, grid=CLAHE_GRID):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized, scale = resize_longest(gray, side)
    return apply_contrast(resized, contrast, clip, grid), scale


def working_steps_with(image_bgr, side=WORK_SIDE, contrast="equalise", clip=CLAHE_CLIP, grid=CLAHE_GRID):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized, scale = resize_longest(gray, side)
    return {"grey": gray, "resized": resized, "working": apply_contrast(resized, contrast, clip, grid), "scale": scale}


def make_preprocessor(side=WORK_SIDE, contrast="equalise", clip=CLAHE_CLIP, grid=CLAHE_GRID):
    check_side(side)
    check_contrast(contrast)

    def prepare(image_bgr):
        return to_working_with(image_bgr, side, contrast, clip, grid)

    prepare.settings = {"side": int(side), "contrast": contrast, "clip": clip, "grid": grid}
    return prepare


def option_grid(sides=(480, 640, 800), contrasts=CONTRASTS):
    return [{"side": side, "contrast": contrast} for side in sides for contrast in contrasts]
