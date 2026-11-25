"""Optional surface-route proposals for compact, scan-supported sides on the live grid."""
import math
from dataclasses import dataclass

import cv2
import numpy as np
from osp_tb4.core import cells_to_world, world_to_cell

from surface_route import InterleavedRoute, MAX_SURFACES, wrap


@dataclass(frozen=True)
class Side:
    target: tuple
    normal: float
    length: float

    def recently_tried(self, attempts, now, res):
        nx, ny = math.cos(self.normal), math.sin(self.normal)
        for view, at in reversed(attempts):
            if now-at > 100.:
                break
            if abs(wrap(view.normal-self.normal)) > .45:
                continue
            dx, dy = view.target[0] - self.target[0], view.target[1] - self.target[1]
            if abs(dx*nx+dy*ny) <= 1.5*res and abs(-dx*ny+dy*nx) <= self.length/2:
                return True
        return False


def _supported_side(grid, xy, a, b, centre, res, origin):
    """Fit a side only to an uninterrupted run of real occupied-to-free boundary cells."""
    edge = b-a
    length = np.linalg.norm(edge)
    if length < 2:
        return None
    tangent = edge/length
    normal = np.array([-tangent[1], tangent[0]])
    if (a-centre) @ normal < 0:
        normal = -normal
    along = (xy-a) @ tangent
    depth = np.abs((xy-a) @ normal)
    beyond = np.rint(xy+normal).astype(int)
    free = grid[beyond[:,1], beyond[:,0]]
    ids = np.flatnonzero((depth <= 1.0) & (free >= 0) & (free < 65))
    if len(ids) < 3:
        return None
    ids = ids[np.argsort(along[ids], kind="stable")]
    runs = np.split(ids, np.flatnonzero(np.diff(along[ids]) > 1.6)+1)
    run = max(runs, key=lambda r: along[r[-1]]-along[r[0]])
    span = along[run[-1]]-along[run[0]]
    if len(run) < 3 or (span+1)*res < .16 or span < .55*length:
        return None
    mid = .5*(along[run[-1]]+along[run[0]])
    cell = xy[run[np.argmin(np.abs(along[run]-mid) + .5*depth[run])]]
    point = cells_to_world(cell[1], cell[0], res, origin)[0]
    return Side(tuple(point.tolist()), wrap(math.atan2(normal[1],normal[0])+origin[2]), float((span+1)*res))


def compact_sides(grid, res, origin):
    """Each connected LiDAR return needs two observed adjacent planar sides to earn priority.

    A fitted rectangle supplies directions only. Empty/unknown gaps are never filled,
    synthetic corners never become targets, and cropped components are left to wide coverage.
    """
    occupied = (grid >= 65).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(occupied, connectivity=4)
    sides = []
    for label, (x,y,w,h,area) in enumerate(stats[1:].tolist(), 1):
        if (area < 6 or min(w,h) < 3 or max(w,h)*res > 2.5 or x == 0 or y == 0
                or x+w == grid.shape[1] or y+h == grid.shape[0]):
            continue
        rows,cols = np.nonzero(labels[y:y+h,x:x+w] == label)
        xy = np.column_stack((cols+x,rows+y)).astype(np.float32)
        rect = cv2.minAreaRect(xy)
        if (min(rect[1])+1)*res < .14 or (max(rect[1])+1)*res > 2.5:
            continue
        corners = cv2.boxPoints(rect)
        candidates = [_supported_side(grid, xy, a, b, rect[0], res, origin)
                      for a,b in zip(corners, np.roll(corners,-1,axis=0))]
        if any(a is not None and b is not None for a,b in zip(candidates,candidates[1:]+candidates[:1])):
            sides.extend(side for side in candidates if side is not None)
    return sides


class StructureSurvey(InterleavedRoute):
    """Drop-in InterleavedRoute. Uses its budgets, directional depth memory and safety checks."""

    def __init__(self):
        super().__init__()
        self._lidar = None
        self._sides = {}
        self._compact_turn = False

    def _anchors(self, scene, res, origin, robot):
        grid, grid_origin, now = self._lidar
        corner = cells_to_world(0,0,res,origin)[0]
        row,col = world_to_cell(corner,res,grid_origin)
        raw = grid[row:row+scene.shape[0], col:col+scene.shape[1]]
        if self._compact_turn:
            sides = compact_sides(raw, res, origin)
            # Bound the parent planner's existing pose/ray work on crowded maps.
            sides.sort(key=lambda s: (s.recently_tried(self.attempts,now,res),
                                      math.dist(robot,s.target), s.target, s.normal))
            selected = sides[:MAX_SURFACES]
            self._sides = {(s.target,s.normal):s for s in selected}
            if selected:
                self.normals.update(raw, res, origin)
                return np.array([s.target for s in selected]), np.array([s.normal for s in selected])
        # Parent rank still uses the augmented grid for all paths and occlusion.
        # An unrelated LiDAR return elsewhere in the camera frame cannot turn
        # a raised-only pixel into a survey target during wide fallback.
        return super()._anchors(raw, res, origin, robot)

    def rank(self, node, grid, res, origin, robot, yaw, remaining):
        self._sides = {}
        now = node.now()
        # Reserve every third opportunity for ordinary coverage, even when the
        # external tier filter rejected all previous compact goals.
        self._compact_turn = self.round == 0 or self.round % 3 != 0
        self._lidar = (grid,origin,now)
        args = (node,grid,res,origin,robot,yaw,remaining)
        try:
            views = super().rank(*args)
            n = len(self._sides)
            mode = "compact" if n else "wide"
            if n and not views:
                # A larger structure may still have a safe, readable view.
                self._compact_turn = False
                rejected = self.stats
                views = super().rank(*args)
                self.stats["compact_reject"] = rejected["reject"]
                mode = "wide_fallback"
        finally:
            self._lidar = None
        if mode == "compact":
            by_side = {}
            alternatives = []
            # The wide scorer can favour a high-band view because more wall
            # fits in frame, even at a range that loses 5 cm prints. Keep
            # close framing first when both bands are feasible on a side.
            for view in sorted(views, key=lambda v: (v.band, -v.score)):
                key = (view.target,view.normal)
                if key in by_side:
                    alternatives.append(view)
                else:
                    by_side[key] = view
            first = sorted(by_side, key=lambda k: (self._sides[k].recently_tried(self.attempts,now,res),
                                                    by_side[k].band, -by_side[k].score))
            views = [by_side[k] for k in first] + alternatives
        self.stats.update(survey_mode=mode, survey_sides=n)
        return views
