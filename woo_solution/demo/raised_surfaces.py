"""Raised objects seen only by the depth camera (desk edges, chair backs) as camera-view targets.

v13's camera viewpoint planner (osp_tb4.core.VisibilityPlanner) predicts what the camera
would see by ray-casting the 2-D LiDAR map, so a desk shows up only as four leg dots and
its end faces are never a viewing target. In SIL (markers hung from desk ends, 2026-11-17)
the missed marker each time was one the robot drove past without looking at.

This layer collects depth points 0.30-1.00 m above the floor up to `max_range` (beyond the
3 m "seen" range, so a face first noticed from afar is still unseen) and marks a 5 cm cell
after `min_hits` separate frames. For the camera planner only, those cells are drawn into
a copy of the map as occupied, so the planner aims at them; navigation, the costmaps and
the frontier search never see this layer. Viewpoints on or next to a raised cell (under a
desk) are dropped.
"""

import math

import numpy as np


class RaisedLayer:
    def __init__(self, cell=0.05, z_min=0.30, z_max=1.00, min_hits=2, max_range=5.0, dilate=1,
                 track_geometry=False):
        self.cell, self.z_min, self.z_max = cell, z_min, z_max
        self.min_hits, self.max_range, self.dilate = min_hits, max_range, dilate
        self.hits = {}
        self.cells = set()
        self.version = 0
        self._cache = None
        self.geometry_version = 0
        self._voxels = {} if track_geometry else None
        self._viewers = {}

    def add(self, points, camera_xy=None):
        """points: (N, 3) map-frame depth points of one frame; camera_xy limits the range."""
        p = np.asarray(points, float).reshape(-1, 3)
        keep = (p[:, 2] >= self.z_min) & (p[:, 2] <= self.z_max)
        if camera_xy is not None:
            keep &= np.hypot(p[:, 0] - camera_xy[0], p[:, 1] - camera_xy[1]) <= self.max_range
        if not keep.any():
            return 0
        keys = np.unique(np.floor(p[keep, :2] / self.cell).astype(int), axis=0)
        if self._voxels is not None:
            self._add_geometry(p[keep], camera_xy)
        new = 0
        for k in map(tuple, keys):
            n = self.hits.get(k, 0) + 1
            self.hits[k] = n
            if n == self.min_hits:
                self.cells.add(k)
                new += 1
        if new:
            self.version += 1
        return new

    def _add_geometry(self, points, camera_xy):
        voxels = np.unique(np.floor(points / self.cell).astype(int), axis=0)
        changed = False
        for voxel in map(tuple, voxels):
            hits = self._voxels.get(voxel, 0)
            if hits >= self.min_hits:
                continue
            self._voxels[voxel] = hits + 1
            if hits + 1 == self.min_hits:
                changed = True
                if camera_xy is not None:
                    key = voxel[:2]
                    direction = np.asarray(camera_xy) - (np.asarray(key) + .5) * self.cell
                    norm = np.linalg.norm(direction)
                    if norm > 0:
                        self._viewers[key] = self._viewers.get(key, 0.) + direction / norm
        self.geometry_version += int(changed)

    def geometry(self):
        """Confirmed height bins and viewing directions, independent of the legacy 2-D layer."""
        voxels = sorted(key for key, hits in (self._voxels or {}).items() if hits >= self.min_hits)
        xyz = (np.asarray(voxels, dtype=float).reshape(-1, 3) + .5) * self.cell
        directions = np.asarray([self._viewers.get(key[:2], (0., 0.)) for key in voxels])
        return xyz, directions.reshape(-1, 2)

    def world_cells(self):
        if not self.cells:
            return np.zeros((0, 2))
        return (np.array(sorted(self.cells), float) + 0.5) * self.cell

    def augment(self, grid, resolution, origin, key=None):
        """Copy of `grid` with raised cells (dilated) set to 100 where the map is not occupied."""
        ck = (key, self.version, grid.shape, round(resolution, 4), tuple(np.round(origin, 4)))
        if self._cache is not None and self._cache[0] == ck:
            return self._cache[1]
        out = grid.copy()
        xy = self.world_cells()
        if len(xy):
            dx, dy = xy[:, 0] - origin[0], xy[:, 1] - origin[1]
            a = origin[2]
            rows = np.floor((-math.sin(a) * dx + math.cos(a) * dy) / resolution).astype(int)
            cols = np.floor((math.cos(a) * dx + math.sin(a) * dy) / resolution).astype(int)
            d = self.dilate
            for r0 in range(-d, d + 1):
                for c0 in range(-d, d + 1):
                    r, c = rows + r0, cols + c0
                    ok = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
                    r, c = r[ok], c[ok]
                    sel = out[r, c] < 65
                    out[r[sel], c[sel]] = 100
        self._cache = (ck, out)
        return out

    def near(self, xy, radius=0.25):
        """True if a raised cell lies within `radius` of xy (viewpoint under/against furniture)."""
        if not self.cells:
            return False
        k = int(math.ceil(radius / self.cell))
        cx, cy = int(math.floor(xy[0] / self.cell)), int(math.floor(xy[1] / self.cell))
        r2 = (radius / self.cell) ** 2
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                if i * i + j * j <= r2 and (cx + i, cy + j) in self.cells:
                    return True
        return False
