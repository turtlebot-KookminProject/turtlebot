"""Get out of a dead end by retracing the way the robot came in (pure logic, no ROS).

2026-11-16 run 3: the robot drove forward into a gap between desks/chairs,
Regulated Pure Pursuit then saw a collision ahead on every path, the guard
refused rotation (0.14 m radial clearance) and reverse was disabled, so it sat
still for 170 s while every new goal failed.

The space the robot has just driven through is the only space known to be
free at floor level, and Create3's default backup limit allows reversing only
over distance it has recently driven forward. So recovery is:
  1. reverse along the recorded breadcrumbs (straight if there is no room to
     turn), at most `reverse_max` metres;
  2. hand a goal ~`retrace_distance` further back along the same breadcrumbs to
     Nav2 (forward driving, normal checks);
then exploration resumes with the dead end added as a blocked zone.
"""

import math
from collections import deque


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Trail:
    """Breadcrumbs of the robot pose in the map frame, one every `spacing` metres."""

    def __init__(self, spacing=0.15, maxlen=400):
        self.spacing = spacing
        self.points = deque(maxlen=maxlen)

    def add(self, xy):
        if not self.points or math.dist(self.points[-1], xy) >= self.spacing:
            self.points.append((float(xy[0]), float(xy[1])))

    def back(self, from_xy, length, skip=0.10):
        """Crumbs walking backwards from the newest one until `length` metres of trail.

        Crumbs closer than `skip` to the robot are dropped (already reached).
        """
        out, total, prev = [], 0.0, (float(from_xy[0]), float(from_xy[1]))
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

    def prune_back(self, count):
        """Drop up to `count` newest breadcrumbs (e.g., dead-end tip already reversed out of)."""
        n = max(0, int(count))
        removed = 0
        while removed < n and len(self.points) > 1:
            self.points.pop()
            removed += 1
        return removed


def open_sector_escape_yaw(ranges, angle_min, angle_increment, range_min, range_max,
                           tx=0.0, ty=0.0, sensor_yaw=0.0,
                           corridor_half_w=0.28, min_clear_m=0.50, bins=36,
                           extra_pts=(), avoid_yaws=(), avoid_rad=0.55,
                           center_corridor=False):
    """Find the clearest escape heading (rad, base_link frame) using raw LiDAR (+ optional raised points).

    Returns (best_yaw_rad, swept_clearance_m) or None if no direction clears `min_clear_m`.
    """
    pts = []
    valid_rays = 0
    for i, r in enumerate(ranges):
        if math.isfinite(r) and range_min <= r <= range_max:
            a = angle_min + i * angle_increment + sensor_yaw
            pts.append((tx + r * math.cos(a), ty + r * math.sin(a)))
            valid_rays += 1
        elif math.isinf(r) and r > 0:
            valid_rays += 1
    if valid_rays < 12:
        return None
    for ep in extra_pts:
        px, py = float(ep[0]), float(ep[1])
        if math.isfinite(px) and math.isfinite(py):
            pts.append((px, py))
    avoid = [wrap(float(a)) for a in avoid_yaws]
    best = None
    best_score = -math.inf
    cap = min(float(range_max), 3.0)
    for k in range(bins):
        theta = wrap(-math.pi + (2.0 * math.pi * k) / bins)
        if avoid and any(abs(wrap(theta - ay)) < avoid_rad for ay in avoid):
            continue
        c, s = math.cos(theta), math.sin(theta)
        clear = cap
        for px, py in pts:
            u = px * c + py * s
            if u < -0.05:
                continue
            v = -px * s + py * c
            if abs(v) <= corridor_half_w:
                d = max(0.0, u)
                if d < clear:
                    clear = d
        if clear < min_clear_m:
            continue
        if center_corridor:
            side_clear = 0.50
            look_u = min(clear, 0.80)
            for px, py in pts:
                u = px * c + py * s
                if 0.0 <= u <= look_u:
                    av = abs(-px * s + py * c)
                    if av < side_clear:
                        side_clear = av
            score = min(clear, 1.25) + 0.12 * min(clear, 2.5) + 0.85 * side_clear - 0.28 * abs(theta)
        else:
            score = min(clear, 2.0) - 0.12 * abs(theta)
        if score > best_score:
            best_score = score
            best = (theta, clear)
    return best


def reverse_command(pose, target, v_max=0.06, w_max=0.3, k=1.5, align=0.5):
    """(v, w) that moves the robot's rear towards `target`.

    pose = (x, y, yaw) in map. The rear faces yaw + pi; rotating by +d changes
    the target bearing relative to the rear by -d, so w = k * error has the
    same sign convention as forward pursuit. Large misalignment -> rotate
    only; the guard drops w and keeps reversing straight when the robot has no
    room to turn.
    """
    x, y, yaw = pose
    dx, dy = target[0] - x, target[1] - y
    bearing = wrap(math.atan2(dy, dx) - yaw)          # target in robot frame
    err = wrap(bearing - math.pi)                     # relative to the rear
    w = max(-w_max, min(w_max, k * err))
    if abs(err) > align:
        return 0.0, w
    return -v_max * math.cos(err) ** 2, w


class StuckMonitor:
    """Decides when the robot is stuck.

    Stuck = `fail_limit` failed navigation goals without moving `progress_m`,
    or a navigation goal active for `no_progress_sec` without moving.
    """

    def __init__(self, progress_m=0.30, fail_limit=2, no_progress_sec=40.0):
        self.progress_m, self.fail_limit, self.no_progress_sec = progress_m, fail_limit, no_progress_sec
        self.anchor, self.anchor_t, self.failures = None, 0.0, 0

    def update(self, xy, now):
        if self.anchor is None or math.dist(self.anchor, xy) >= self.progress_m:
            self.anchor, self.anchor_t, self.failures = (float(xy[0]), float(xy[1])), now, 0

    def failed(self):
        self.failures += 1

    def reset(self, xy, now):
        self.anchor, self.anchor_t, self.failures = (float(xy[0]), float(xy[1])), now, 0

    def stuck(self, now, nav_active_since=None):
        if self.failures >= self.fail_limit:
            return "repeated_failures"
        if nav_active_since is not None and now - max(nav_active_since, self.anchor_t) >= self.no_progress_sec:
            return "no_progress"
        return None
