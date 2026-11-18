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
