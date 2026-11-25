"""Mission-local history of actual base positions, in map coordinates."""
import math

import cv2
import numpy as np
from scipy.spatial import cKDTree


class VisitMemory:
    spacing = 0.20
    radius = 0.65
    cost = 12  # ROS occupancy units, below the studio wall preference

    def __init__(self):
        self.views = []
        self.cells = {}
        self.tree = None

    def add(self, xy):
        key = tuple(math.floor(v / self.spacing) for v in xy)
        if key not in self.cells:
            self.cells[key] = tuple(xy)
            self.tree = None

    def weights(self, points):
        if not self.cells:
            return np.ones(len(points))
        if self.tree is None:
            self.tree = cKDTree(list(self.cells.values()))
        distance, _ = self.tree.query(points)
        return 0.5 + 0.5 * np.minimum(distance / self.radius, 1.0)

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

    def fresh_headings(self, xy, headings, half_fov, now):
        """A different direction at a familiar position can still reveal new surfaces."""
        recent = [pose[2] for pose, stamp in self.views
                  if 0 <= now - stamp <= 60. and math.dist(xy, pose[:2]) <= self.radius]
        return [angle for angle in headings if all(
            abs(math.remainder(angle - previous, 2 * math.pi)) > half_fov / 2 for previous in recent)]
