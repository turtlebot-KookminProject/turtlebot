"""Bookkeeping for marker approaches ("pulls") toward seen-but-unconfirmed markers.

Practice run 20261120_190613: ID 15 was seen at 4 m (16 px, too small to confirm). Both allowed pulls were
sent from a spot among the chairs where Nav2 could not plan at all (instant aborts, the robot's own spot was
the problem), so the marker was given up before the start-blocked recovery had moved the robot out.

Rules:
  * an instant abort (no movement, the start is blocked) does not use up a pull, up to `max_refunds` times;
  * a goal Nav2 really aborted is remembered and no later pull goal for that marker lies within `exclude_m`;
  * a successful pull records its viewpoint and ROS arrival time for weak-track retries.
"""
import math

SUCCEEDED = 4
ABORTED = 6
MIN_RETRY_ANGLE_RAD = math.radians(30)


def different_viewpoint(previous, candidate, target):
    """Compare the two viewing directions about the marker in the map plane."""
    ax, ay = previous[0] - target[0], previous[1] - target[1]
    bx, by = candidate[0] - target[0], candidate[1] - target[1]
    angle = math.atan2(abs(ax * by - ay * bx), ax * bx + ay * by)
    return angle >= MIN_RETRY_ANGLE_RAD


class PullLedger:
    def __init__(self, max_pulls=2, max_refunds=3, exclude_m=0.5):
        self.max_pulls, self.max_refunds, self.exclude_m = max_pulls, max_refunds, exclude_m
        self.count, self.refunds, self.failed = {}, {}, {}
        self.arrivals = {}
        self.active = None

    def can_pull(self, mid):
        return self.count.get(mid, 0) < self.max_pulls

    def dispatched(self, mid, xy):
        self.count[mid] = self.count.get(mid, 0) + 1
        self.active = (mid, (float(xy[0]), float(xy[1])))
        return self.count[mid]

    def finished(self, status, instant, arrived_at=None, *, preempted=False):
        """Result of the goal sent by the last dispatched(). Returns what was recorded, or None."""
        if self.active is None:
            return None
        mid, xy = self.active
        self.active = None
        if (instant or (preempted and status == 5)) and self.refunds.get(mid, 0) < self.max_refunds:
            self.refunds[mid] = self.refunds.get(mid, 0) + 1
            self.count[mid] = max(0, self.count.get(mid, 0) - 1)
            return "refunded"
        if status == ABORTED:
            self.failed.setdefault(mid, []).append(xy)
            return "goal_failed"
        if status == SUCCEEDED and not instant and arrived_at is not None:
            self.arrivals[mid] = (xy, arrived_at)
        return None

    def stale_view(self, mid, track):
        """Return the reached viewpoint if an unconfirmed track has no newer acquisition."""
        if mid not in self.arrivals:
            return None
        xy, arrived_at = self.arrivals[mid]
        if track["stamps"] and track["stamps"][-1] > arrived_at:
            return None
        return xy

    def excluded(self, mid, xy):
        return any(math.dist(xy, f) < self.exclude_m for f in self.failed.get(mid, ()))
