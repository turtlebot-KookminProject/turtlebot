"""Run-local perimeter geometry and lap state, independent of ROS and Nav2."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from camera_framing import CAM_BACK, decode_band

GOAL_SPACING = (1.5, 2.5)
STANDOFF = (1.4, 2.2)
INNER_OFFSET = 1.75
YAW_DEG = 30.0
MIN_DWELL = 0.8
SEEN_FRACTION = 0.60


def standoff_band(size_min, size_max, camera=None, image_height=None):
    """Base standoff for wall markers, with a separate head-on look at features."""
    intrinsics = {}
    if camera is not None:
        fx, fy, cy = float(camera[0][0]), float(camera[1][1]), float(camera[1][2])
        intrinsics = dict(fx=fx, fy=fy, cy=cy, image_height=image_height or 2 * cy)
    near, far = decode_band(.70, size_min, size_max, cosine=math.cos(math.radians(YAW_DEG)),
                            **intrinsics)
    return max(STANDOFF[0], near - CAM_BACK), min(STANDOFF[1], far - CAM_BACK)


def _angles(vectors):
    return np.arctan2(vectors[..., 1], vectors[..., 0])


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Boundary:
    """Ordered exterior of the connected live LiDAR free space.

    Holes from isolated furniture do not define the exterior. Unknown edges form
    part of the outline, but require nearby occupied returns to support a goal.
    """

    def __init__(self, grid, resolution, origin, robot, features=None):
        self.points = np.empty((0, 2))
        self.resolution = resolution
        self.origin = np.asarray(origin[:2])
        c, s = math.cos(origin[2]), math.sin(origin[2])
        self.rotation = np.array([[c, -s], [s, c]])
        free = ((grid >= 0) & (grid < 65)).astype(np.uint8)
        _, labels = cv2.connectedComponents(free, connectivity=4)
        cols, rows = self._cells(robot)
        if not (0 <= rows < free.shape[0] and 0 <= cols < free.shape[1]):
            return
        label = labels[rows, cols]
        if not label:
            radius = math.ceil(.35 / resolution)
            row0, col0 = max(0, rows - radius), max(0, cols - radius)
            nearest = np.argwhere(free[row0:rows + radius + 1, col0:cols + radius + 1])
            if not len(nearest):
                return
            nearest += (row0, col0)
            distance = np.linalg.norm(nearest - (rows, cols), axis=1) * resolution
            index = int(distance.argmin())
            if distance[index] > .35:
                return
            label = labels[tuple(nearest[index])]
        contours, _ = cv2.findContours((labels == label).astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        if not contours:
            return
        contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(contour) * resolution ** 2 < 1:
            return
        shell = np.zeros_like(free)
        cv2.drawContours(shell, [contour], -1, 1, cv2.FILLED)
        # Padding preserves distance to the outside even when free cells touch the map edge.
        self.inset = cv2.distanceTransform(np.pad(shell, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * resolution
        cells = contour[:, 0, :]
        if cv2.contourArea(contour, oriented=True) < 0:
            cells = cells[::-1]
        vertices = self.origin + ((cells + .5) * resolution) @ self.rotation.T
        vertices = np.vstack((vertices, vertices[0]))
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
        self.length = float(arc[-1])
        self.arc = np.linspace(0., self.length, max(1, math.ceil(self.length / .20)), endpoint=False)
        self.points = np.column_stack([np.interp(self.arc, arc, axis) for axis in vertices.T])
        self.spacing = self.length / len(self.arc)

        step = max(1, round(.55 / self.spacing))
        ahead = np.roll(self.points, -step, axis=0) - self.points
        behind = self.points - np.roll(self.points, step, axis=0)
        tangent = ahead + behind
        self.inward = tangent[:, ::-1] * (-1, 1)
        self.inward /= np.maximum(1e-6, np.linalg.norm(self.inward, axis=1))[:, None]
        self.corners = np.abs(_wrap(_angles(ahead) - _angles(behind))) >= math.radians(45)

        occupied = grid >= 65
        wall_distance = cv2.distanceTransform((~occupied).astype(np.uint8), cv2.DIST_L2, 5) * resolution
        cols, rows = self._cells(self.points).T
        raw_wall = wall_distance[rows, cols] <= max(.18, 1.5 * resolution)
        # An isolated hit cannot create a wall. Keep edges of real wall runs as
        # candidates so a door gap can be looked into from either side.
        support = sum(np.roll(raw_wall, i).astype(int) for i in range(-2, 3))
        self.wall = raw_wall & (support >= 3)
        self.gaps = self.wall & (~np.roll(self.wall, step) | ~np.roll(self.wall, -step))
        self.projections = np.zeros(len(self.arc), bool)
        if features is not None:
            # Columns and raised locker faces can stand forward of the floor outline.
            for offset in (.35, .60, .85):
                c, r = self._cells(self.points + offset * self.inward).T
                inside = (r >= 0) & (r < grid.shape[0]) & (c >= 0) & (c < grid.shape[1])
                self.projections[inside] |= features[r[inside], c[inside]] >= 65

    def _cells(self, xy):
        return np.floor(((np.asarray(xy) - self.origin) @ self.rotation) / self.resolution).astype(int)

    def rail(self, distance):
        goals = self.points + distance * self.inward
        cols, rows = self._cells(goals).T
        inside = (rows >= 0) & (rows < self.inset.shape[0]) & (cols >= 0) & (cols < self.inset.shape[1])
        valid = self.wall & inside
        # At a corner an offset from one wall can land too close to the other.
        valid[valid] &= self.inset[rows[valid], cols[valid]] >= distance - max(.18, 2 * self.resolution)
        return goals, valid

    def visibility(self, novel):
        if not len(self.points) or not self.wall.any():
            return None, None, 0.0
        unseen = np.ones(len(self.points), bool)
        unseen[self.wall] = novel(self.points[self.wall])
        return unseen, float(np.mean(~unseen)), float(np.mean(self.wall))


@dataclass(frozen=True)
class PerimeterGoal:
    xy: tuple
    wall: tuple
    yaw: float
    role: str
    standoff_m: float
    feature: str = ""
    feature_xy: tuple = ()


class Perimeter:
    def __init__(self, second_loop, time_cap, event):
        self.second_loop, self.time_cap, self.event = second_loop, time_cap, event
        self.started = self.lap_started = None
        self.active = False
        self.lap = self.completed = 0
        self.seen_fraction = None
        self.wall_fraction = 0.0

    def start(self, now, **params):
        if self.started is None:
            self.started, self.active = now, True
            self.event("perimeter_start", **params)

    def begin_lap(self, now, **geometry):
        self.lap += 1
        self.lap_started = now
        self.direction = 0
        self.anchor = self.last = None
        self.arrivals, self.failed, self.looked = [], [], []
        self.travel_m = self.departure_m = 0.0
        self.empty_plans = 0
        self.event("perimeter_lap_start", lap=self.lap, elapsed_sec=round(now - self.started, 3),
                   inset_m=self.inset, **geometry)

    @property
    def inset(self):
        return (self.lap - 1) * INNER_OFFSET

    def end_lap(self, now, reason):
        if self.lap_started is None:
            return
        if reason in ("loop_closed", "coverage"):
            self.completed += 1
        self.event("perimeter_lap_end", lap=self.lap, reason=reason,
                   elapsed_sec=round(now - self.started, 3),
                   duration_sec=round(now - self.lap_started, 3),
                   travel_m=round(self.travel_m, 2), goals=len(self.arrivals),
                   direction={-1: "cw", 0: None, 1: "ccw"}[self.direction],
                   seen_fraction=self.seen_fraction, wall_fraction=self.wall_fraction)
        self.lap_started = None

    def finish(self, now, reason):
        if self.active:
            self.end_lap(now, reason)
            self.active = False
            self.event("perimeter_end", reason=reason, elapsed_sec=round(now - self.started, 3),
                       laps_started=self.lap, laps_completed=self.completed,
                       seen_fraction=self.seen_fraction, wall_fraction=self.wall_fraction)

    def update_coverage(self, boundary, novel):
        unseen, self.seen_fraction, self.wall_fraction = boundary.visibility(novel)
        return unseen

    def lap_outcome(self, missing):
        if self.anchor is None:
            return None
        if (len(self.arrivals) >= 5 and self.travel_m >= 6 and self.departure_m >= 3
                and math.dist(self.last.xy, self.anchor.xy) <= 1.25
                and math.dist(self.last.wall, self.anchor.wall) <= 1.25):
            return "loop_closed"
        # Treat large unknown arcs as an open map, even when all known walls were seen.
        if self.lap == 1 and missing == 2 and self.wall_fraction >= .85 and self.seen_fraction >= SEEN_FRACTION:
            return "coverage"
        return None

    def arrive(self, goal, xy):
        if goal.role == "rejoin":
            return
        actual = PerimeterGoal(tuple(xy), goal.wall, goal.yaw, goal.role, goal.standoff_m)
        if self.anchor is None:
            self.anchor = actual
        else:
            self.travel_m += math.dist(actual.xy, self.last.xy)
        self.departure_m = max(self.departure_m, math.dist(actual.xy, self.anchor.xy))
        self.arrivals.append(actual)
        self.last = actual

    def choose_direction(self, boundary, unseen, yaw):
        """Prefer the direction with more unseen wall over the next several metres."""
        index = int(np.argmin(np.linalg.norm(boundary.points - self.anchor.wall, axis=1)))
        count = min(len(boundary.points) // 2, max(1, round(6 / boundary.spacing)))
        indices = np.arange(1, count + 1)
        ccw, cw = ((index + sign * indices) % len(unseen) for sign in (1, -1))
        unobserved = unseen & boundary.wall
        gains = [np.dot(unobserved[side], np.linspace(1., .4, count)) for side in (ccw, cw)]
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        tangent = boundary.inward[index, ::-1] * (1, -1)
        if gains[0] == gains[1]:
            self.direction = 1 if np.dot(forward, tangent) >= 0 else -1
        else:
            self.direction = 1 if gains[0] > gains[1] else -1
        return self.direction

    def propose(self, boundary, robot, yaw, band, unseen, route_cost):
        if unseen is None or band[1] <= band[0]:
            return None
        if self.anchor is not None and not self.direction:
            self.choose_direction(boundary, unseen, yaw)
        # Alternating rails give physical in/out legs as well as alternating view yaws.
        margin = min(.04, (band[1] - band[0]) / 4)
        near, far = band[0] + margin + self.inset, band[1] - margin + self.inset
        preferred, alternate = (far, near) if len(self.arrivals) % 2 else (near, far)
        reference = None
        if self.last is not None:
            reference = int(np.argmin(np.linalg.norm(boundary.points - self.last.wall, axis=1)))
            if math.dist(boundary.points[reference], self.last.wall) > 1.2:
                return None
        direction = self.direction
        directions = (direction, -direction) if len(self.arrivals) == 1 else (direction,)
        for self.direction in directions:
            for distance in (preferred, (near + far) / 2, alternate):
                goal = self._rail_goal(boundary, robot, distance, reference, route_cost)
                if goal is not None:
                    return goal
        self.direction = direction
        if self.last is not None and math.dist(robot, self.last.xy) > GOAL_SPACING[1]:
            xy = np.asarray([self.last.xy])
            if all(math.dist(self.last.xy, p) > .65 for p in self.failed) and np.isfinite(route_cost(xy)[0]):
                return PerimeterGoal(self.last.xy, self.last.wall, self.last.yaw, "rejoin", self.last.standoff_m)
        return None

    def _rail_goal(self, boundary, robot, distance, reference, route_cost):
        walking = reference is not None
        goals, valid = boundary.rail(distance)
        chord = np.linalg.norm(goals - robot, axis=1)
        walls = boundary.points
        score = np.linalg.norm(walls - robot, axis=1)
        features = boundary.wall & (boundary.corners | boundary.gaps | boundary.projections)
        feature_indices = [i for i in np.flatnonzero(features)
                           if all(math.dist(walls[i], p) > 1.4 for p in self.looked)]
        if walking:
            advance = (self.direction * (boundary.arc - boundary.arc[reference])) % boundary.length
            # The offset corner can span more of the wall arc than a straight leg,
            # especially on the inner lap.
            valid &= (advance >= .6) & (advance <= min(2 * distance + 3., boundary.length * .42))
            valid &= (chord >= GOAL_SPACING[0]) & (chord <= GOAL_SPACING[1])
            for arrival in self.arrivals[1:]:
                valid &= np.linalg.norm(goals - arrival.xy, axis=1) > .85
            if self.departure_m < 3 or self.travel_m < 4.5:
                valid &= np.linalg.norm(goals - self.anchor.xy, axis=1) > 1.25
            # Prefer steady spacing on straight walls and follow the contour around corners.
            score = np.abs(chord - 1.65) + .17 * advance
        for failure in self.failed:
            valid &= np.linalg.norm(goals - failure, axis=1) > .65
        ids = np.flatnonzero(valid)
        if len(ids):
            cost = route_cost(goals[ids])
            ok = np.isfinite(cost) & (cost <= 1.65 * chord[ids] + .65)
            if walking:
                ok &= cost <= GOAL_SPACING[1] * 1.3
            if ok.any():
                score = score[ids] + .3 * (cost - chord[ids])
                index = ids[int(np.argmin(np.where(ok, score, np.inf)))]
                target = walls[index]
                feature = ""
                if feature_indices:
                    possible = np.asarray(feature_indices)
                    arc_distance = np.abs(boundary.arc[possible] - boundary.arc[index])
                    arc_distance = np.minimum(arc_distance, boundary.length - arc_distance)
                    limits = np.where(boundary.corners[possible], min(distance + .70, 2.9), 1.2)
                    short = possible[arc_distance <= limits]
                    if len(short):
                        j = min(short, key=lambda i: math.dist(walls[i], goals[index]))
                        target = walls[j]
                        feature = ("door_gap" if boundary.gaps[j] else
                                   "projection" if boundary.projections[j] else "corner")
                head = float(_angles(target - goals[index]))
                if walking and not feature:
                    head += math.radians(YAW_DEG) * self.direction * (1 if len(self.arrivals) % 2 else -1)
                return PerimeterGoal(tuple(goals[index]), tuple(walls[index]), float(_wrap(head)),
                                     "leg" if walking else "acquire", distance, feature,
                                     tuple(target) if feature else ())
        return None
