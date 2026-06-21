

from __future__ import annotations
import cv2
import numpy as np


def split_spread(img: np.ndarray, search=(0.40, 0.60),min_ratio=0.35) -> tuple[np.ndarray, np.ndarray] | None:

    gray = _gray(img)
    h, w = gray.shape
    x0, x1 = int(w * search[0]), int(w * search[1])
    band = gray[:, x0:x1]
    col_mean = band.mean(axis=0)
    gutter = x0 + int(np.argmax(col_mean))
    left_w, right_w = gutter, w - gutter
    if min(left_w, right_w) < w * min_ratio:
        return None
    return img[:, :gutter].copy(), img[:, gutter:].copy()


def deskew(img: np.ndarray, max_angle=8.0) -> np.ndarray:
    gray = _gray(img)
    edges = cv2.Canny(gray, 60, 180, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=300)
    if lines is None:
        return img
    angles = []
    for rho, theta in lines[:, 0]:
        deg = np.degrees(theta) - 90.0
        if abs(deg) <= max_angle:
            angles.append(deg)
    if not angles:
        return img
    angle = float(np.median(angles))
    if abs(angle) < 0.15:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def enhance(img: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 7, 21)


def resize_max_edge(img: np.ndarray, max_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    long = max(h, w)
    if long <= max_edge:
        return img
    k = max_edge / long
    return cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)


def _gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
