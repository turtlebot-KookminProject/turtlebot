"""Physical collision (bumper/hazard) detection, virtual wall building, and escape recovery.

Ported from woo_solution's field-proven recovery modules (bumper_escape.py, blocked_zones.py,
bump_walls.py, retrace.py, demo_relay.py) into pure, ROS-independent logic for unit testing.
"""
from collections import deque
import math
import numpy as np

# Create 3 HazardDetection.type constants (irobot_create_msgs/msg/HazardDetection).
HAZARD_BACKUP_LIMIT = 0
HAZARD_BUMP = 1
HAZARD_CLIFF = 2
HAZARD_STALL = 3

# Yaw (deg) of Create 3 bumper sectors relative to base_link.
BUMPER_BEARINGS = {
    'bump_left': 60.0,
    'bump_front_left': 30.0,
    'bump_front_center': 0.0,
    'bump_front_right': -30.0,
    'bump_right': -60.0,
}

BUMPER_OFFSET_M = 0.22  # robot centre -> bumper contact point, m


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def contact_bearing(detections):
    """Mean bearing (rad, in base_link) of active Create 3 BUMP detections."""
    frames = {
        d.header.frame_id.rsplit('/', 1)[-1]
        for d in detections
        if int(getattr(d, 'type', -1)) == HAZARD_BUMP
    }
    angles = [math.radians(BUMPER_BEARINGS[f]) for f in frames if f in BUMPER_BEARINGS]
    if not angles:
        return 0.0
    return math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))


def parse_hazards(detections):
    """Classify Create 3 HazardDetection items into bump sectors and flags."""
    bump_sectors = frozenset(
        getattr(getattr(d, 'header', None), 'frame_id', '') or 'bump_front_center'
        for d in detections
        if int(getattr(d, 'type', -1)) == HAZARD_BUMP
    )
    backup_limited = any(int(getattr(d, 'type', -1)) == HAZARD_BACKUP_LIMIT for d in detections)
    cliff = any(int(getattr(d, 'type', -1)) == HAZARD_CLIFF for d in detections)
    stall = any(int(getattr(d, 'type', -1)) == HAZARD_STALL for d in detections)
    return {
        'bump_sectors': bump_sectors,
        'backup_limited': backup_limited,
        'cliff': cliff,
        'stall': stall,
    }


def scan_clearance(ranges, angle_min, angle_increment, range_min, range_max,
                   tx=0.0, ty=0.0, yaw=0.0, half_width=0.20):
    """Return (front, radial, rear) clearances in metres from base_link."""
    front = radial = rear = math.inf
    for i, r in enumerate(ranges):
        if not (math.isfinite(r) and range_min <= r <= range_max):
            continue
        a = angle_min + i * angle_increment + yaw
        x = tx + r * math.cos(a)
        y = ty + r * math.sin(a)
        radial = min(radial, math.hypot(x, y))
        if x > 0.0 and abs(y) < half_width:
            front = min(front, x)
        elif x < 0.0 and abs(y) < half_width + 0.02:
            rear = min(rear, -x)
    return front, radial, rear


class BreadcrumbTrail:
    """Breadcrumbs of the robot pose in the map frame, one every `spacing` metres."""

    def __init__(self, spacing=0.15, maxlen=400):
        self.spacing = float(spacing)
        self.points = deque(maxlen=maxlen)

    def add(self, xy):
        pt = (float(xy[0]), float(xy[1]))
        if not self.points or math.dist(self.points[-1], pt) >= self.spacing:
            self.points.append(pt)

    def clear(self):
        self.points.clear()

    def back(self, from_xy, length, skip=0.10):
        """Breadcrumbs walking backwards from newest until `length` metres of trail."""
        out, total = [], 0.0
        prev = (float(from_xy[0]), float(from_xy[1]))
        for p in reversed(self.points):
            if not out and math.dist(p, from_xy) < skip:
                continue
            total += math.dist(prev, p)
            out.append(p)
            prev = p
            if total >= length:
                break
        return out

    def length(self):
        pts = list(self.points)
        return sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))


def reverse_command(pose, target, v_max=0.08, w_max=0.35, k=1.5, align=0.55):
    """Return (v, w) moving the robot's rear towards `target`."""
    x, y, yaw = pose
    dx, dy = target[0] - x, target[1] - y
    bearing = wrap_angle(math.atan2(dy, dx) - yaw)
    err = wrap_angle(bearing - math.pi)
    w = max(-w_max, min(w_max, k * err))
    if abs(err) > align:
        return 0.0, w
    return -v_max * (math.cos(err) ** 2), w


class StuckMonitor:
    """Detects dead-end / repeated failures without meaningful progress."""

    def __init__(self, progress_m=0.30, fail_limit=2, no_progress_sec=25.0):
        self.progress_m = float(progress_m)
        self.fail_limit = int(fail_limit)
        self.no_progress_sec = float(no_progress_sec)
        self.anchor = None
        self.anchor_t = 0.0
        self.failures = 0

    def update(self, xy, now):
        pt = (float(xy[0]), float(xy[1]))
        if self.anchor is None or math.dist(self.anchor, pt) >= self.progress_m:
            self.anchor, self.anchor_t, self.failures = pt, float(now), 0

    def failed(self):
        self.failures += 1

    def reset(self, xy, now):
        self.anchor = (float(xy[0]), float(xy[1])) if xy is not None else None
        self.anchor_t = float(now)
        self.failures = 0

    def stuck(self, now, nav_active_since=None):
        if self.failures >= self.fail_limit:
            return 'repeated_failures'
        if nav_active_since is not None and self.anchor is not None:
            if now - max(nav_active_since, self.anchor_t) >= self.no_progress_sec:
                return 'no_progress'
        return None


class BumperEscape:
    """Local exclusion disks around recent physical bumper contacts in map frame."""

    def __init__(self):
        self.position = None
        self.hits = {}  # contact xy -> exclusion radius (0.30m -> 0.40m on repeat)
        self.rejected_goals = set()

    def clear(self):
        self.position = None
        self.hits.clear()
        self.rejected_goals.clear()

    def update(self, xy):
        self.position = (float(xy[0]), float(xy[1]))
        self.hits = {p: r for p, r in self.hits.items() if math.dist(p, self.position) < 1.0}
        if not self.hits:
            self.rejected_goals.clear()

    def record(self, hit):
        pt = (float(hit[0]), float(hit[1]))
        near = min(self.hits, key=lambda p: math.dist(p, pt), default=None)
        if near is not None and math.dist(near, pt) <= 0.20:
            self.hits[near] = 0.40
            return 0.40
        self.hits[pt] = 0.30
        return 0.30

    def _unsafe_segments(self, starts, ends):
        starts = np.asarray(starts, float)
        ends = np.asarray(ends, float)
        direction = ends - starts
        length2 = np.sum(direction ** 2, axis=-1)
        unsafe = np.zeros(np.shape(length2), dtype=bool)
        for hit, radius in self.hits.items():
            to_hit = np.asarray(hit, float) - starts
            dot = np.sum(direction * to_hit, axis=-1)
            t = np.clip(dot / np.maximum(length2, 1e-12), 0.0, 1.0)
            nearest = direction * t[..., None] - to_hit
            d_start = np.linalg.norm(to_hit, axis=-1)
            d_min = np.linalg.norm(nearest, axis=-1)
            limit = np.where(d_start < radius, np.maximum(0.15, d_start - 0.02), radius)
            unsafe |= (dot > 0.0) & (d_min < limit)
        return unsafe

    def allowed(self, points):
        pts = np.atleast_2d(np.asarray(points, dtype=float))[:, :2]
        if not self.hits:
            return np.ones(len(pts), dtype=bool)
        ok = np.ones(len(pts), dtype=bool)
        if self.position is not None:
            ok &= ~self._unsafe_segments(self.position, pts)
        for hit, radius in self.hits.items():
            ok &= np.linalg.norm(pts - np.asarray(hit, float), axis=1) >= radius
        for goal in self.rejected_goals:
            ok &= np.linalg.norm(pts - np.asarray(goal, float), axis=1) >= 0.25
        return ok

    def crosses(self, start, end):
        if not self.hits:
            return False
        return bool(self._unsafe_segments(start, end))

    def path_conflict(self, points):
        if not self.hits or self.position is None or not points:
            return False
        if math.dist(self.position, points[0]) > 0.35:
            return False
        current = np.asarray(self.position, float)
        pts = np.asarray(points, float)
        edges = np.diff(pts, axis=0)
        if not len(edges):
            return self.crosses(current, pts[0])
        length = np.linalg.norm(edges, axis=1)
        along = np.r_[0.0, np.cumsum(length)[:-1]]
        count = max(1, int(np.searchsorted(along, 0.35, side='right')))
        edges, bases = edges[:count], pts[:count]
        lengths = np.maximum(length[:count], 1e-12)
        forward = np.sum((current - bases) * edges, axis=1) / lengths
        offset = np.clip(forward, 0.0, np.minimum(lengths, 0.35 - along[:count]))
        projections = bases + edges * (offset / lengths)[:, None]
        i = int(np.linalg.norm(projections - current, axis=1).argmin())
        if np.linalg.norm(current - projections[i]) <= 0.03:
            path = np.vstack((projections[i], pts[i + 1:]))
        else:
            path = np.vstack((current, projections[i], pts[i + 1:]))
        if len(path) < 2:
            return False
        return bool(self._unsafe_segments(path[:-1], path[1:]).any())

    def backed_clear(self):
        if self.position is None:
            return True
        return all(math.dist(hit, self.position) >= radius + 0.12 for hit, radius in self.hits.items())


class BlockedZones:
    """Run-local memory of bumped, aborted, timed-out, or stuck unreachable regions."""

    def __init__(self, radius=2.0, timeout_radius=1.0, no_progress_radius=0.8,
                 stuck_radius=0.8, trail_margin=0.3, min_radius=0.4):
        self.radius = float(radius)
        self.timeout_radius = float(timeout_radius)
        self.no_progress_radius = float(no_progress_radius)
        self.stuck_radius = float(stuck_radius)
        self.trail_margin = float(trail_margin)
        self.min_radius = float(min_radius)
        self.zones = []           # [(x, y, reason, radius)]
        self.skipped = 0
        self.contacts = []        # bumper contacts where forward LiDAR read free
        self.failed_regions = []  # [[x, y, count]]

    def clear(self):
        self.zones.clear()
        self.skipped = 0
        self.contacts.clear()
        self.failed_regions.clear()

    def fail_region(self, xy):
        for region in self.failed_regions:
            if math.hypot(xy[0] - region[0], xy[1] - region[1]) < 0.65:
                region[2] += 1
                return
        self.failed_regions.append([float(xy[0]), float(xy[1]), 1])

    def add_contact(self, hit):
        pt = (float(hit[0]), float(hit[1]))
        if all(math.dist(pt, p) > 0.10 for p in self.contacts):
            self.contacts.append(pt)

    def approach_mask(self, points, start):
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        ok = np.ones(len(pts), dtype=bool)
        for x, y, failures in self.failed_regions:
            if failures >= 2:
                ok &= np.hypot(pts[:, 0] - x, pts[:, 1] - y) >= 0.65
        for hit in self.contacts:
            h_arr = np.asarray(hit, float)
            delta = pts - h_arr
            ok &= (delta * delta).sum(axis=1) >= 0.27 ** 2
            if start is not None:
                s_arr = np.asarray(start[:2], float)
                v = pts - s_arr
                h = h_arr - s_arr
                dot = (v * h).sum(axis=1)
                t = np.clip(dot / np.maximum((v * v).sum(axis=1), 1e-12), 0.0, 1.0)
                ok &= (dot <= 0.0) | (((v * t[:, None] - h) ** 2).sum(axis=1) >= 0.27 ** 2)
        return ok

    def radius_for(self, kind, reason):
        if reason == 'bumped':
            return min(self.timeout_radius, self.radius)
        if kind in ('frontier', 'search_frontier', 'wall_scout') and reason == 'nav2_aborted':
            return self.radius
        return self.timeout_radius

    def add(self, xy, reason, kind='frontier', trail=(), progressed=True):
        if reason == 'stuck':
            if any(z_why == 'stuck' and math.hypot(xy[0] - zx, xy[1] - zy) < 0.25
                   for zx, zy, z_why, _ in self.zones):
                return None
            r = self.stuck_radius
        else:
            base_r = self.radius_for(kind, reason)
            r = base_r if progressed else min(self.no_progress_radius, base_r)
            if len(trail):
                nearest_trail = min(math.hypot(xy[0] - p[0], xy[1] - p[1]) for p in trail)
                r = min(r, nearest_trail - self.trail_margin)
            if r < self.min_radius:
                return None
        self.zones.append((float(xy[0]), float(xy[1]), str(reason), float(r)))
        return r

    def blocks(self, xy):
        return any(math.hypot(xy[0] - x, xy[1] - y) < r for x, y, _, r in self.zones)


class BumpWalls:
    """Join repeated free-LiDAR bumps on mirrors, glass, or low desk overhangs into wall lines."""

    def __init__(self, pair_min=0.3, pair_max=3.0, max_angle_deg=70.0, on_line=0.15,
                 max_extend=4.0, trail_clear=0.30, step=0.05, beyond=0.15):
        self.pair_min, self.pair_max = float(pair_min), float(pair_max)
        self.cos_max = math.cos(math.radians(max_angle_deg))
        self.on_line, self.max_extend, self.trail_clear = float(on_line), float(max_extend), float(trail_clear)
        self.step, self.beyond_m = float(step), float(beyond)
        self.hits = []   # [(xy ndarray, yaw)]
        self.walls = []  # [dict(p0, p1, u, n, length, members, pts)]

    def clear(self):
        self.hits.clear()
        self.walls.clear()

    @staticmethod
    def _centre(h, yaw):
        return h - BUMPER_OFFSET_M * np.array([math.cos(yaw), math.sin(yaw)])

    def on_wall(self, xy, tol=None):
        xy = np.asarray(xy, float)
        tol = self.on_line + 0.1 if tol is None else tol
        for w in self.walls:
            t = float(np.dot(xy - w['p0'], w['u']))
            if -tol <= t <= w['length'] + tol and abs(float(np.dot(xy - w['p0'], w['n']))) <= tol:
                return True
        return False

    def add(self, hit, yaw, occupied=None, trail=(), solid=None):
        solid = occupied if solid is None else solid
        h = np.asarray(hit, float)
        if self.on_wall(h):
            self.hits.append((h, yaw))
            return None
        best = None
        rh = self._centre(h, yaw)
        trail_arr = np.asarray(list(trail), float).reshape(-1, 2)
        for q, qyaw in self.hits:
            d = float(np.linalg.norm(h - q))
            if not self.pair_min <= d <= self.pair_max:
                continue
            u = (h - q) / d
            n = np.array([-u[1], u[0]])
            sh = float(np.dot(rh - q, n))
            sq = float(np.dot(self._centre(q, qyaw) - q, n))
            if sh * sq <= 0.0:
                continue
            if sh < 0.0:
                n = -n
            into = min(
                -math.cos(yaw) * n[0] - math.sin(yaw) * n[1],
                -math.cos(qyaw) * n[0] - math.sin(qyaw) * n[1],
            )
            if into < self.cos_max or (best is not None and into <= best[0]):
                continue
            if solid is not None and sum(bool(solid(q + (h - q) * k / 10.0)) for k in range(2, 9)) >= 2:
                continue
            if self._trail_behind(trail_arr, q, u, n, d):
                continue
            if self._diagonal_to_nearby_wall(q, h, u):
                continue
            best = (into, q, n)
        self.hits.append((h, yaw))
        if best is None:
            return None
        _, q, n = best
        members = np.array([
            p for p, _ in self.hits
            if abs(float(np.dot(p - q, n))) <= self.on_line
            and abs(float(np.dot(p - q, np.array([n[1], -n[0]])))) <= self.pair_max + 1.0
        ])
        centre = members.mean(0)
        _, _, vt = np.linalg.svd(members - centre)
        u = vt[0]
        n2 = np.array([-u[1], u[0]])
        if np.dot(n2, n) < 0.0:
            n2 = -n2
        t = (members - centre) @ u
        full_trail = trail_arr
        if len(trail_arr):
            near_bump = np.min(np.linalg.norm(trail_arr[:, None, :] - members[None, :, :], axis=2), axis=1) < 0.5
            trail_arr = trail_arr[~near_bump]
        ends = []
        for sign, t0 in ((-1.0, t.min()), (1.0, t.max())):
            e = 0.0
            while e < self.max_extend:
                p = centre + u * (t0 + sign * (e + self.step))
                if occupied is not None and occupied(p):
                    break
                if len(trail_arr) and np.min(np.linalg.norm(trail_arr - p, axis=1)) < self.trail_clear:
                    break
                if self._trail_behind(full_trail, p, u, n2, 0.0, half=0.3):
                    break
                e += self.step
            ends.append(t0 + sign * e)
        p0, p1 = centre + u * ends[0], centre + u * ends[1]
        length = float(ends[1] - ends[0])
        k = max(1, int(length / self.step))
        wall = {
            'p0': p0, 'p1': p1, 'u': u, 'n': n2, 'length': length, 'members': len(members),
            'pts': [p0 + (p1 - p0) * i / k for i in range(k + 1)],
        }
        self.walls.append(wall)
        return wall

    def _diagonal_to_nearby_wall(self, q, h, u, near=1.5, lo_deg=20.0, hi_deg=70.0):
        for w in self.walls:
            ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(u, w['u']))))))
            if not lo_deg < ang < hi_deg:
                continue
            for p in (q, h):
                t = float(np.clip(np.dot(p - w['p0'], w['u']), 0.0, w['length']))
                if np.linalg.norm(p - (w['p0'] + w['u'] * t)) < near:
                    return True
        return False

    @staticmethod
    def _trail_behind(trail, p0, u, n, length, half=0.3, depth=0.3):
        if not len(trail):
            return False
        t = (trail - p0) @ u
        s = (trail - p0) @ n
        return bool(np.any((t >= -half) & (t <= length + half) & (s < -depth)))

    def beyond(self, points):
        if not self.walls:
            return np.zeros(len(np.atleast_2d(points)), dtype=bool)
        pts = np.atleast_2d(np.asarray(points, float))[:, :2]
        out = np.zeros(len(pts), dtype=bool)
        for w in self.walls:
            t = (pts - w['p0']) @ w['u']
            s = (pts - w['p0']) @ w['n']
            out |= (t >= -0.3) & (t <= w['length'] + 0.3) & (s < -self.beyond_m)
        return out

    def points(self):
        return [p for w in self.walls for p in w['pts']]
