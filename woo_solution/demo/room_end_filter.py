"""PCA-based live room end-strip filter to skip chair-only front/back ends."""
import math

import cv2
import numpy as np
from osp_tb4.core import cells_to_world


class RoomEndFilter:
    """Exclude front/back strips along a long room's principal axis using only live SLAM free space."""

    def __init__(self, margin_m=2.2, min_length_m=12.0, min_aspect=1.25):
        self.margin_m = float(margin_m)
        self.min_length_m = float(min_length_m)
        self.min_aspect = float(min_aspect)
        self._cache_key = None
        self._model = None  # (mean_xy, u_long, inner_lo, inner_hi, L, W) or None

    def _fit(self, grid, res, origin, map_version=None):
        key = (map_version, grid.shape, round(float(res), 4), tuple(np.round(origin, 3)))
        if key == self._cache_key:
            return self._model
        self._cache_key = key
        self._model = None
        free = ((grid >= 0) & (grid < 25)).astype(np.uint8)
        if not free.any():
            return None
        num, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
        if num <= 1:
            return None
        main_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        main_mask = (labels == main_lbl).astype(np.uint8)
        raw_area = int(stats[main_lbl, cv2.CC_STAT_AREA])
        rad = max(1, int(round(0.35 / res)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        opened = cv2.morphologyEx(main_mask, cv2.MORPH_OPEN, kernel)
        use_mask = opened if int(np.count_nonzero(opened)) >= 0.40 * raw_area else main_mask
        rr, cc = np.nonzero(use_mask)
        if len(rr) < 20:
            return None
        pts = cells_to_world(rr, cc, res, origin)
        step = max(1, len(pts) // 20000)
        sample = pts[::step]
        mean = sample.mean(axis=0)
        centered = sample - mean
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_long = vt[0]
        u_short = np.array([-u_long[1], u_long[0]])
        proj_l = centered @ u_long
        proj_s = centered @ u_short
        l_min, l_max = float(np.percentile(proj_l, 1)), float(np.percentile(proj_l, 99))
        s_min, s_max = float(np.percentile(proj_s, 1)), float(np.percentile(proj_s, 99))
        length = l_max - l_min
        width = s_max - s_min
        if (length < self.min_length_m or width <= 1.0
                or length / width < self.min_aspect
                or length <= 2.0 * self.margin_m + 3.0):
            return None
        self._model = (mean, u_long, l_min + self.margin_m, l_max - self.margin_m, length, width)
        return self._model

    def model_info(self, grid, res, origin, map_version=None):
        return self._fit(grid, res, origin, map_version)

    def allowed(self, points, grid, res, origin, map_version=None):
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        if not len(pts):
            return np.ones(0, dtype=bool)
        model = self._fit(grid, res, origin, map_version)
        if model is None:
            return np.ones(len(pts), dtype=bool)
        mean, u_long, lo, hi, _, _ = model
        proj = (pts - mean) @ u_long
        return (proj >= lo) & (proj <= hi)

    def weights(self, points, grid, res, origin, map_version=None, end_weight=0.5):
        """Soft prior weight per point: 1.0 inside the main room body, end_weight in end strips."""
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        if not len(pts):
            return np.ones(0, dtype=float)
        ew = float(end_weight)
        if ew >= 1.0:
            return np.ones(len(pts), dtype=float)
        mask = self.allowed(pts, grid, res, origin, map_version)
        return np.where(mask, 1.0, max(0.0, ew)).astype(float)

    def filter_soft(self, candidates, grid, res, origin, map_version=None, key=lambda item: item):
        items = list(candidates)
        if not items:
            return items
        pts = np.asarray([key(item)[:2] for item in items], dtype=float)
        mask = self.allowed(pts, grid, res, origin, map_version)
        if np.all(mask) or not np.any(mask):
            return items
        return [item for item, keep in zip(items, mask) if keep]
