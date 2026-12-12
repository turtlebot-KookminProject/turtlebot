"""Drop-in, flag-gated Eagle-Eye 2x horizon-strip augmentation for local_aruco_nano.

Runs a bounded 2x cubic + unsharp-mask horizon-strip pass through the SAME pinned
libnano.so binary to recover distant/small markers (8-20 px native edge) that native
1x libnano.so misses below its ~11 px contour cliff.

Safety invariants (all downstream RGB-D / confirmation / fusion gates stay untouched):
  1. Native 1x detections always take precedence; Pass 2 never modifies or shadows a
     marker already decoded by Pass 1 (same-location suppression regardless of ID).
  2. By default `max_aux_edge_px = 20.5` (< MIN_CONFIRM_EDGE_PX = 21.0), so every
     Pass-2-only detection is strictly provisional: it can ONLY mark a marker as
     "seen/candidate" to trigger approach / marker_pull and can NEVER enter
     quality_points, close_points, still_close_points, or confirm a marker.
  3. Bounded CPU budget (`budget_ms = 30.0`): skips Pass 2 whenever Pass 1 alone
     already exceeded `budget_ms`, preserving the 68 ms real-laptop envelope.
  4. Strict coordinate bounds `[0, w - 1e-3] x [0, h - 1e-3]` and crowded-tile guard
     (`max_aux_per_tile = 6`), guaranteeing zero `_decode_markers` errors.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

DEFAULT_MAX_AUX_EDGE_PX = 20.5  # Strictly < MIN_CONFIRM_EDGE_PX (21.0): provisional candidate only!
DEFAULT_BUDGET_MS = 30.0
DEFAULT_MAX_AUX_PER_TILE = 6
DEFAULT_OVERLAP_PX = 48
DEFAULT_Y_LO_FRAC = 0.29  # 208 px at 720p
DEFAULT_Y_HI_FRAC = 0.71  # 512 px at 720p (covers z in [0, 0.50] m for r >= 2.2 m)


def horizon_tiles(
    shape: tuple[int, int],
    y_lo_frac: float = DEFAULT_Y_LO_FRAC,
    y_hi_frac: float = DEFAULT_Y_HI_FRAC,
    overlap_px: int = DEFAULT_OVERLAP_PX,
):
    """Return two overlapping horizontal strips covering the horizon band.

    Each tuple is ((keep_x0, keep_y0, keep_x1, keep_y1), (crop_x0, crop_y0, crop_x1, crop_y1)).
    At 1280x720: y in [208, 512] (304 px tall), left [0..664], right [616..1280].
    """
    h, w = int(shape[0]), int(shape[1])
    y0 = max(0, int(round(h * y_lo_frac)))
    y1 = min(h, int(round(h * y_hi_frac)))
    mid = w // 2
    half_ov = max(0, int(overlap_px) // 2)
    return (
        ((0, y0, mid, y1), (0, y0, min(w, mid + half_ov), y1)),
        ((mid, y0, w, y1), (max(0, mid - half_ov), y0, w, y1)),
    )


def quad_min_edge_px(quad: np.ndarray) -> float:
    """Shortest edge length of a (4, 2) marker quad in native image pixels."""
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    edges = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    return float(edges.min())


def _quad_diag_px(quad: np.ndarray) -> float:
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    return float(max(np.linalg.norm(q[2] - q[0]), np.linalg.norm(q[3] - q[1])))


def augment_eagle_eye(
    nano_markers_fn,
    gray: np.ndarray,
    raw_1x: list,
    *,
    frame_idx: int = 0,
    pass1_ms: float = 0.0,
    alternate: bool = False,
    sharpen: bool = True,
    max_aux_edge_px: float = DEFAULT_MAX_AUX_EDGE_PX,
    max_aux_per_tile: int = DEFAULT_MAX_AUX_PER_TILE,
    budget_ms: float = DEFAULT_BUDGET_MS,
    tol_px: float = 18.0,
) -> tuple[list, dict]:
    """Augment native 1x Nano detections with 2x cubic+unsharp horizon-strip candidates.

    Parameters
    ----------
    nano_markers_fn:
        Callable `(pixels_bytes, width, height) -> [[id, [x0, y0, ... x3, y3]], ...]`.
    gray:
        2D uint8 grayscale image (native resolution).
    raw_1x:
        Raw markers already returned by native 1x `nano_markers_fn` on `gray`.
        Returned untouched as the prefix of the result list.
    """
    info = {
        'ran': False,
        'skipped_budget': False,
        'aux_raw': 0,
        'aux_ms': 0.0,
    }
    if not isinstance(gray, np.ndarray) or gray.ndim != 2 or gray.dtype != np.uint8:
        return list(raw_1x), info
    h, w = gray.shape
    if w < 960 or h < 540:
        return list(raw_1x), info
    if budget_ms > 0.0 and pass1_ms > budget_ms:
        info['skipped_budget'] = True
        return list(raw_1x), info

    t0 = time.monotonic()
    info['ran'] = True

    # Preserve native Pass-1 detections untouched and record their centers/radii.
    merged = list(raw_1x)
    pass1_anchors: list[tuple[np.ndarray, float]] = []
    for _, pts in raw_1x:
        q = np.asarray(pts, dtype=np.float32).reshape(4, 2)
        pass1_anchors.append((q.mean(axis=0), max(float(tol_px), 0.75 * _quad_diag_px(q))))

    aux_ids: list[int] = []
    aux_centers: list[np.ndarray] = []

    tiles = horizon_tiles((h, w))
    selected = (tiles[int(frame_idx) % 2],) if alternate else tiles
    interp = cv2.INTER_CUBIC if sharpen else cv2.INTER_LINEAR
    max_x = float(w) - 1e-3
    max_y = float(h) - 1e-3

    for (kx0, ky0, kx1, ky1), (cx0, cy0, cx1, cy1) in selected:
        crop = gray[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            continue
        up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=interp)
        if sharpen:
            blur = cv2.GaussianBlur(up, (0, 0), 1.0)
            up = cv2.addWeighted(up, 1.5, blur, -0.5, 0)
        if not up.flags['C_CONTIGUOUS']:
            up = np.ascontiguousarray(up)
        raw_up = nano_markers_fn(up.tobytes(), up.shape[1], up.shape[0])
        if len(raw_up) > max_aux_per_tile:
            continue
        for mid, pts in raw_up:
            if type(mid) is not int or not (0 <= mid < 1024):
                continue
            raw_q = np.asarray(pts, dtype=np.float32).reshape(4, 2)
            if not np.isfinite(raw_q).all():
                continue
            # Exact inverse of OpenCV 2x resize pixel-center mapping.
            quad = (raw_q + 0.5) * 0.5 - 0.5
            quad[:, 0] = np.clip(quad[:, 0] + float(cx0), 0.0, max_x)
            quad[:, 1] = np.clip(quad[:, 1] + float(cy0), 0.0, max_y)

            center = quad.mean(axis=0)
            cx_m, cy_m = float(center[0]), float(center[1])
            if not (kx0 <= cx_m < kx1 and ky0 <= cy_m < ky1):
                continue

            # Far-only guard: keep Pass-2-only quads strictly below confirmation/close-fusion size.
            if max_aux_edge_px > 0.0 and quad_min_edge_px(quad) > max_aux_edge_px:
                continue

            # Pass-1 precedence & anti-alias guard (any ID at the same location is suppressed).
            if any(float(np.linalg.norm(center - p1_c)) <= p1_r for p1_c, p1_r in pass1_anchors):
                continue

            # Same-ID spatial deduplication across overlapping tiles.
            if any(aid == mid and float(np.linalg.norm(center - ac)) <= tol_px
                   for aid, ac in zip(aux_ids, aux_centers)):
                continue

            aux_ids.append(mid)
            aux_centers.append(center)
            merged.append([mid, quad.reshape(-1).tolist()])
            info['aux_raw'] += 1

    info['aux_ms'] = (time.monotonic() - t0) * 1000.0
    return merged, info
