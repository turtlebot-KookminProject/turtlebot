"""Mission-local history of actual base positions, in map coordinates."""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree


class VisitMemory:
    spacing = 0.20
    radius = 0.65
    cost = 12  # ROS occupancy units, below the studio wall preference

    def __init__(self, *, gaussian_radius=0.0, confirmed_repel_radius=0.0, confirmed_repel_weight=0.35):
        self.views = []
        self.cells = {}
        self.tree = None
        self.gaussian_radius = float(gaussian_radius)
        self.confirmed_repel_radius = float(confirmed_repel_radius)
        self.confirmed_repel_weight = float(confirmed_repel_weight)
        self.confirmed_pts = np.empty((0, 2), dtype=float)
        self.confirmed_tree = None

    def set_confirmed(self, points):
        pts = np.asarray(list(points), dtype=float).reshape(-1, 2) if points else np.empty((0, 2), dtype=float)
        self.confirmed_pts = pts
        self.confirmed_tree = cKDTree(pts) if len(pts) else None

    def add(self, xy):
        key = tuple(math.floor(v / self.spacing) for v in xy)
        if key not in self.cells:
            self.cells[key] = tuple(xy)
            self.tree = None

    def min_distances(self, points):
        pts = np.asarray(points, dtype=float)
        if pts.size == 0:
            return np.empty(0, dtype=float)
        if pts.ndim == 2 and pts.shape[1] >= 2:
            pts = pts[:, :2]
        else:
            pts = pts.reshape(-1, 2)
        if not self.cells:
            return np.full(len(pts), np.inf, dtype=float)
        if self.tree is None:
            self.tree = cKDTree(list(self.cells.values()))
        dist, _ = self.tree.query(pts)
        return np.asarray(dist, dtype=float)

    def weights(self, points):
        pts = np.atleast_2d(np.asarray(points, dtype=float))[:, :2]
        n = len(pts)
        if not n:
            return np.ones(0, dtype=float)
        if self.gaussian_radius > 0.0:
            w = np.ones(n, dtype=float)
            if self.cells:
                if self.tree is None:
                    self.tree = cKDTree(list(self.cells.values()))
                distance, _ = self.tree.query(pts)
                sigma = self.gaussian_radius / 3.0
                inside = distance < self.gaussian_radius
                if np.any(inside):
                    w[inside] -= 0.55 * np.exp(-0.5 * np.square(distance[inside] / sigma))
        elif not self.cells:
            w = np.ones(n, dtype=float)
        else:
            if self.tree is None:
                self.tree = cKDTree(list(self.cells.values()))
            distance, _ = self.tree.query(pts)
            w = 0.5 + 0.5 * np.minimum(distance / self.radius, 1.0)
        if self.confirmed_repel_radius > 0.0 and self.confirmed_tree is not None:
            d_conf, _ = self.confirmed_tree.query(pts)
            repel = np.maximum(0.0, 1.0 - d_conf / self.confirmed_repel_radius)
            w *= np.maximum(0.25, 1.0 - self.confirmed_repel_weight * repel)
        return w

    def costs(self, grid, res, origin):
        if not self.cells:
            return grid
        delta = np.array(list(self.cells.values())) - origin[:2]
        c, s = math.cos(origin[2]), math.sin(origin[2])
        cols, rows = np.floor(delta @ np.array([[c, -s], [s, c]]) / res).astype(int).T
        h, w = grid.shape
        keep = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not keep.any():
            return grid
        mask = np.ones(grid.shape, np.uint8)
        mask[rows[keep], cols[keep]] = 0
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * res
        cost = np.rint(self.cost * np.maximum(0., 1. - distance / self.radius)).astype(np.int8)
        return np.where(grid >= 0, np.maximum(grid, cost), grid)

    def remember_view(self, pose, now):
        self.views = [(previous, stamp) for previous, stamp in self.views if 0 <= now - stamp <= 60.]
        self.views.append((tuple(pose), now))

    def fresh_headings(self, xy, headings, half_fov, now, *, ttl=60.):
        """A different direction at a familiar position can still reveal new surfaces."""
        recent = [pose[2] for pose, stamp in self.views
                  if 0 <= now - stamp <= ttl and math.dist(xy, pose[:2]) <= self.radius]
        return [angle for angle in headings if all(
            abs(math.remainder(angle - previous, 2 * math.pi)) > half_fov / 2 for previous in recent)]
