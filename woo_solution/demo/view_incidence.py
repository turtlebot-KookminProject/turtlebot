"""Count a wall as "seen" by the camera only where a marker on it would be readable.

v13 marks a wall cell as seen when any depth point lands on it within the seen range,
whatever the viewing angle, and values camera viewpoints with the same rule. Driving
parallel to a wall 1.5 m away, the RGB field (+-32 deg, fx 509) reaches the wall only
~2.4 m ahead, 58 deg off the wall normal at 2.8 m, where a 0.19 m marker is ~18 px wide:
about the real decode limit even for still frames (analysis/real_frame_aruco_sweep.py:
~14 px still, 21 px confirm edge). Field run 2026-11-17 14:42 (zone, wired): the middle
7 m of the column wall was counted as seen this way, never faced, and the marker on it
never reached the detector (0 candidates of its ID in 600 s).

ViewIncidence takes wall directions from the occupancy grid (structure tensor, cached per
map version) and keeps a surface point only if the marker's horizontal edge would be at
least `min_edge_px` from the viewer:

    fx * size * |cos(incidence)| / distance >= min_edge_px

Points where the grid shows no clear wall direction (corners, chair legs, open space,
raised objects outside the grid) keep the v13 rule.
"""

import math

import cv2
import numpy as np


class ViewIncidence:
    def __init__(self, min_edge_px=24.0, marker_size=0.19, fx=None, min_coherence=0.5,
                 max_incidence_deg=90.0, unknown_normal_cos=0.0, hybrid_normal=False):
        self.min_edge_px = float(min_edge_px)
        self.size = float(marker_size)
        self.fx = float(fx) if fx is not None else 0.
        self.min_coherence = float(min_coherence)
        self.max_incidence_deg = float(max_incidence_deg)
        self.unknown_normal_cos = float(unknown_normal_cos)
        self.hybrid_normal = bool(hybrid_normal)
        self._key = None
        self._field = None
        self.dropped = 0
        self.kept = 0

    @property
    def cos_min(self):
        deg = float(getattr(self, "max_incidence_deg", 90.0))
        if not math.isfinite(deg) or deg >= 89.99:
            return 0.0
        return math.cos(math.radians(max(0.0, deg)))

    def set_fx(self, fx):
        if fx and math.isfinite(fx) and fx > 0:
            self.fx = float(fx)

    def update(self, grid, resolution, origin, key=None):
        """Wall normals of `grid` (occupied >= 65); cached while `key` is unchanged."""
        ck = (key, grid.shape, round(float(resolution), 5), tuple(np.round(np.asarray(origin, float)[:3], 4)))
        if key is not None and self._field is not None and self._key == ck:
            return
        occ = cv2.GaussianBlur((np.asarray(grid) >= 65).astype(np.float32), (0, 0), 1.0)
        gx = cv2.Sobel(occ, cv2.CV_32F, 1, 0, ksize=3)        # along columns = grid +x
        gy = cv2.Sobel(occ, cv2.CV_32F, 0, 1, ksize=3)        # along rows = grid +y
        jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.5)
        jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.5)
        jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.5)
        trace = jxx + jyy
        peak = float(trace.max()) if trace.size else 0.0
        coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(trace, 1e-9)
        theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + float(origin[2])   # normal, mod pi, map frame
        valid = (trace > 0.05 * peak) & (coherence >= self.min_coherence) if peak > 0 else np.zeros(grid.shape, bool)
        nx = np.cos(theta).astype(np.float32)
        ny = np.sin(theta).astype(np.float32)
        if self.hybrid_normal:
            # Hybrid normal (W3 120-world audit): where structure tensor coherence < min_coherence
            # (compact boxes, underdesk hosts, stands, corners), fall back to 5x5 Gaussian
            # free-vs-occupied centroid outward normal rotated into map frame.
            g_arr = np.asarray(grid)
            h, w = g_arr.shape[:2]
            occ_f = (g_arr >= 65).astype(np.float32)
            free_f = ((g_arr >= 0) & (g_arr < 25)).astype(np.float32)
            col_g = np.broadcast_to(np.arange(w, dtype=np.float32)[None, :], (h, w))
            row_g = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w))
            w_sum = cv2.GaussianBlur(occ_f, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
            c_sum = cv2.GaussianBlur(occ_f * col_g, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
            r_sum = cv2.GaussianBlur(occ_f * row_g, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
            fw_sum = cv2.GaussianBlur(free_f, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
            fc_sum = cv2.GaussianBlur(free_f * col_g, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
            fr_sum = cv2.GaussianBlur(free_f * row_g, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT)
            c_ok = (w_sum > 1e-3) & (fw_sum > 1e-3)
            dx = np.zeros((h, w), dtype=np.float32)
            dy = np.zeros((h, w), dtype=np.float32)
            dx[c_ok] = (fc_sum[c_ok] / fw_sum[c_ok]) - (c_sum[c_ok] / w_sum[c_ok])
            dy[c_ok] = (fr_sum[c_ok] / fw_sum[c_ok]) - (r_sum[c_ok] / w_sum[c_ok])
            gn = np.hypot(dx, dy)
            c_valid = c_ok & (gn > 0.15)
            use_c = (~valid) & c_valid
            if np.any(use_c):
                udx = dx[use_c] / gn[use_c]
                udy = dy[use_c] / gn[use_c]
                ca = math.cos(float(origin[2]))
                sa = math.sin(float(origin[2]))
                nx[use_c] = (ca * udx - sa * udy).astype(np.float32)
                ny[use_c] = (sa * udx + ca * udy).astype(np.float32)
                valid = valid | use_c
        self._field = (nx, ny, valid,
                       float(resolution), np.asarray(origin, float)[:3].copy())
        self._key = ck

    def normals(self, xy):
        """(n, known): unit wall normal (sign arbitrary) at each map point, and whether it is known."""
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        n = np.zeros((len(xy), 2))
        known = np.zeros(len(xy), bool)
        if self._field is None or not len(xy):
            return n, known
        nx, ny, valid, res, origin = self._field
        dx, dy = xy[:, 0] - origin[0], xy[:, 1] - origin[1]
        cs, sn = math.cos(origin[2]), math.sin(origin[2])
        cols = np.floor((cs * dx + sn * dy) / res).astype(int)
        rows = np.floor((-sn * dx + cs * dy) / res).astype(int)
        inside = (rows >= 0) & (rows < valid.shape[0]) & (cols >= 0) & (cols < valid.shape[1])
        r, c = rows[inside], cols[inside]
        known[inside] = valid[r, c]
        n[inside, 0], n[inside, 1] = nx[r, c], ny[r, c]
        return n, known

    def edge_px(self, xy, viewer):
        """Marker edge width in px seen from `viewer`.

        Where wall direction is unknown (`~known`):
          - `require_normal=True` -> 0.0 (reject)
          - `unknown_normal_cos > 0` -> conservative foreshortened `fx * size * unknown_normal_cos / r`
          - otherwise -> inf (legacy v13 rule)
        """
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        d = xy - np.asarray(viewer, float)[:2]
        r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        n, known = self.normals(xy)
        cos = np.abs(d[:, 0] * n[:, 0] + d[:, 1] * n[:, 1]) / r
        e = self.fx * self.size * cos / r
        if getattr(self, "require_normal", False) or getattr(self, "hybrid_normal", False):
            e[~known] = 0.
        elif float(getattr(self, "unknown_normal_cos", 0.0)) > 0.0:
            unk_cos = min(1.0, float(self.unknown_normal_cos))
            e[~known] = self.fx * self.size * unk_cos / r[~known]
        else:
            e[~known] = np.inf
        return e

    def keep(self, xy, viewer):
        pts = np.atleast_2d(np.asarray(xy, float))[:, :2]
        if self.min_edge_px <= 0 or not len(pts):
            return np.ones(len(pts), bool)
        if self._field is None:
            fail_closed = bool(getattr(self, "require_normal", False) or getattr(self, "hybrid_normal", False))
            return np.full(len(pts), not fail_closed, bool)
        d = pts - np.asarray(viewer, float)[:2]
        r = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        n, known = self.normals(pts)
        cos = np.abs(d[:, 0] * n[:, 0] + d[:, 1] * n[:, 1]) / r
        e = self.fx * self.size * cos / r
        if getattr(self, "require_normal", False) or getattr(self, "hybrid_normal", False):
            e[~known] = 0.
        elif float(getattr(self, "unknown_normal_cos", 0.0)) > 0.0:
            unk_cos = min(1.0, float(self.unknown_normal_cos))
            e[~known] = self.fx * self.size * unk_cos / r[~known]
        else:
            e[~known] = np.inf
        k = e >= self.min_edge_px
        cmin = self.cos_min
        if cmin > 0.0:
            k &= (~known) | (cos >= cmin)
        self.kept += int(k.sum())
        self.dropped += int((~k).sum())
        return k
