import cv2

WORK_SIDE = 640


def to_working(image_bgr, side=WORK_SIDE):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, size, interpolation=method)
    return cv2.equalizeHist(resized), scale


def working_steps(image_bgr, side=WORK_SIDE):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = side / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, size, interpolation=method)
    return {"grey": gray, "resized": resized, "equalised": cv2.equalizeHist(resized), "scale": scale}


def to_original(box, scale):
    return [value / scale for value in box]
