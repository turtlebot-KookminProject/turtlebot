"""Bookkeeping for marker approaches ("pulls") toward seen-but-unconfirmed markers.

Practice run 20261120_190613: ID 15 was seen at 4 m (16 px, too small to confirm). Both allowed pulls were
sent from a spot among the chairs where Nav2 could not plan at all (instant aborts, the robot's own spot was
the problem), so the marker was given up before the start-blocked recovery had moved the robot out.

Rules:
  * an instant abort (no movement, the start is blocked) does not use up a pull, up to `max_refunds` times;
  * a goal Nav2 really aborted is remembered and no later pull goal for that marker lies within `exclude_m`;
  * cancelled or succeeded goals change nothing beyond the count.
"""
import math

ABORTED = 6


class PullLedger:
    def __init__(self, max_pulls=2, max_refunds=3, exclude_m=0.5):
        self.max_pulls, self.max_refunds, self.exclude_m = max_pulls, max_refunds, exclude_m
        self.count, self.refunds, self.failed = {}, {}, {}
        self.active = None

    def can_pull(self, mid):
        return self.count.get(mid, 0) < self.max_pulls

    def dispatched(self, mid, xy):
        self.count[mid] = self.count.get(mid, 0) + 1
        self.active = (mid, (float(xy[0]), float(xy[1])))
        return self.count[mid]

    def finished(self, status, instant):
        """Result of the goal sent by the last dispatched(). Returns what was recorded, or None."""
        if self.active is None:
            return None
        mid, xy = self.active
        self.active = None
        if instant and self.refunds.get(mid, 0) < self.max_refunds:
            self.refunds[mid] = self.refunds.get(mid, 0) + 1
            self.count[mid] = max(0, self.count.get(mid, 0) - 1)
            return "refunded"
        if status == ABORTED:
            self.failed.setdefault(mid, []).append(xy)
            return "goal_failed"
        return None

    def excluded(self, mid, xy):
        return any(math.dist(xy, f) < self.exclude_m for f in self.failed.get(mid, ()))
