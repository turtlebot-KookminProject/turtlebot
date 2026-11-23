"""Rank anonymous, print-like patches for camera steering using measured grayscale pixels."""
import math

import cv2
import numpy as np


# Warp seven tag cells plus one quiet-zone cell on each side into a 9 x 9 grid.
TAG_CORNERS = np.float32([[6, 6], [48, 6], [48, 48], [6, 48]])
MAX_CONTOURS = 1536


def _score(gray, quad):
    edges = np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)
    if edges.min() < 11 or edges.max() > min(260, 3.1 * edges.min()):
        return None
    transform = cv2.getPerspectiveTransform(quad, TAG_CORNERS)
    patch = cv2.warpPerspective(gray, transform, (54, 54), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cells = patch.reshape(9, 6, 9, 6)[:, 2:5, :, 2:5].mean(axis=(1, 3))
    tag = cells[1:8, 1:8]
    payload = tag[1:-1, 1:-1]
    rim = np.r_[tag[0], tag[-1], tag[1:-1, 0], tag[1:-1, -1]]
    black = np.median(rim)
    contrast = np.percentile(payload, 86) - black
    if contrast < 48:
        return None
    threshold = black + .52 * contrast
    bits = payload > threshold
    # Reject uniform interiors, narrow stripes and simple two-tone hardware.
    if not 4 <= bits.sum() <= 21 or min(np.count_nonzero(np.diff(bits, axis=axis)) for axis in (0, 1)) < 3:
        return None
    if np.array_equal(bits[:-2], bits[2:]) and np.array_equal(bits[:, :-2], bits[:, 2:]):
        return None
    dark_rim = (rim < black + .34 * contrast).mean()
    sides = (cells[0, 2:7], cells[-1, 2:7], cells[2:7, 0], cells[2:7, -1])
    quiet = sum(np.median(side) > black + .70 * contrast for side in sides)
    binary = (abs(payload - threshold) > .23 * contrast).mean()
    if quiet < 3 or dark_rim < .82 or binary < .76:
        return None
    return float(.30 * dark_rim + .24 * quiet / 4 + .26 * binary + .20 * min(contrast / 150, 1))


def _dark_quads(gray):
    # This second source can retain a partially clipped black rim rejected by OpenCV.
    scale = min(1., 800 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    quads = []
    stride = max(1, math.ceil(len(contours) / MAX_CONTOURS))
    for contour in contours[::stride]:
        _, _, w, h = cv2.boundingRect(contour)
        if min(w, h) < 10 * scale or max(w, h) > min(260 * scale, 3.4 * min(w, h)):
            continue
        polygon = cv2.approxPolyDP(contour, .035 * cv2.arcLength(contour, True), True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon) and cv2.contourArea(polygon) > .48 * w * h:
            quads.append(polygon.reshape(4, 2).astype(np.float32) / scale)
    return sorted(quads, key=cv2.contourArea, reverse=True)[:64]


def best_patch(gray, decoded, rejected, qualified=()):
    """Return (appearance score, pixel quad) or None. No identity or depth is inferred."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 12:
        return None
    # Suppress nested or re-fitted versions of a patch the native observation path already accepted.
    exclude = [np.float32(q).reshape(4, 2) for q in qualified]
    best = None
    used = set()
    for candidate in [*decoded[:24], *rejected[:64], *_dark_quads(gray)]:
        quad = np.float32(candidate).reshape(4, 2)
        area = cv2.contourArea(quad)
        key = tuple(np.rint(np.r_[quad.mean(axis=0), math.sqrt(area)] / 2).astype(int))
        if key in used:
            continue
        used.add(key)
        score = _score(gray, quad)
        if score is None or (best is not None and score <= best[0]):
            continue
        if any(cv2.intersectConvexConvex(quad, other)[0] > .5 * min(area, cv2.contourArea(other))
               for other in exclude):
            continue
        best = score, quad
    return best


def optical_ray(quad, intrinsics):
    """Unit ray toward the patch in the RGB optical frame, +x right, +y down, +z forward."""
    u, v = quad.mean(axis=0)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    if not (fx > 0 and fy > 0 and math.isfinite(fx) and math.isfinite(fy)):
        return None
    ray = np.array([(u - intrinsics[0, 2]) / fx, (v - intrinsics[1, 2]) / fy, 1.])
    return ray / np.linalg.norm(ray) if np.isfinite(ray).all() else None
