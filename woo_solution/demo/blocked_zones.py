"""Run-local memory of regions the robot could not reach.

Mirrors and glass let LiDAR rays pass, so SLAM marks space behind them as free
and frontier exploration keeps choosing goals there (2026-11-16 run 1: 10 of 19
goals, 279 of 600 s). No prior map is used: a zone is added only when an
exploration goal fails during this run; every later candidate inside a zone is
skipped.

Radius depends on the failure (2026-11-16 run 2): Nav2 aborting a frontier goal
is the mirror/glass signature and gets the wide radius; a goal that merely ran
out of time (slow passage between desks) or a failed camera viewpoint gets the
small one, so the middle of the room is not closed off.

Run 3 (2026-11-16) showed zones blaming goals for the robot's own situation:
while it sat in a dead end, goals near the start (where it had driven) failed
in seconds and were closed off. So: a zone never reaches within
`trail_margin` of the driven breadcrumbs, a failure without 0.3 m of progress
only blocks `no_progress_radius` (the dead-end recovery handles the cause),
and radii are 2.5 m (Nav2 abort of a frontier) / 1.0 m (others) / 0.8 m
(dead-end spot itself, not trail-clipped).
"""

import math

ABORTED, CANCELED = 6, 5
BLOCKING_KINDS = ("explore", "coverage", "structure_view")


class BlockedZones:
    def __init__(self, radius=2.5, timeout_radius=1.0, no_progress_radius=0.8, stuck_radius=0.8,
                 trail_margin=0.3, min_radius=0.4):
        self.radius = float(radius)
        self.timeout_radius = float(timeout_radius)
        self.no_progress_radius = float(no_progress_radius)
        self.stuck_radius = float(stuck_radius)
        self.trail_margin = float(trail_margin)
        self.min_radius = float(min_radius)
        self.zones = []          # [(x, y, reason, radius)]
        self.zone_times = {}     # {(x, y, reason, radius): ros_time_s}
        self.skipped = 0
        self.contacts = []       # confirmed by bumper while forward LiDAR reads clear
        self.failed_regions = [] # stable centres, not a drifting chain of failures

    def fail_region(self, xy):
        for region in self.failed_regions:
            if math.hypot(xy[0]-region[0], xy[1]-region[1]) < 0.65:
                region[2] += 1
                return
        self.failed_regions.append([float(xy[0]), float(xy[1]), 1])

    def approach_mask(self, points, start):
        import numpy as np
        pts = np.atleast_2d(points)[:, :2]
        ok = np.ones(len(pts), bool)
        for x, y, failures in self.failed_regions:
            if failures >= 2:  # initial failure plus at most one failed retry
                ok &= np.hypot(pts[:, 0]-x, pts[:, 1]-y) >= 0.65
        for hit in self.contacts:
            delta = pts - hit
            ok &= (delta*delta).sum(axis=1) >= 0.27**2
            if start is not None:
                v = pts - start
                h = np.asarray(hit) - start
                dot = (v*h).sum(axis=1)
                t = np.clip(dot / np.maximum((v*v).sum(axis=1), 1e-12), 0, 1)
                # Allow outward motion from inside the disk; never approach closer.
                ok &= (dot <= 0) | (((v*t[:, None]-h)**2).sum(axis=1) >= 0.27**2)
        return ok

    @staticmethod
    def is_failure(kind, status, elapsed, timeout):
        """Aborted by Nav2, or cancelled because it ran out of time.

        A cancel before the timeout is a deliberate interruption (marker
        inspection, mission end) and says nothing about reachability.
        """
        if kind not in BLOCKING_KINDS:
            return None
        if status == ABORTED:
            return "nav2_aborted"
        if status == CANCELED and elapsed >= timeout - 0.5:
            return "timeout"
        return None

    def radius_for(self, kind, reason):
        if reason == "bumped":          # hit something the LiDAR saw as free (mirror, glass, overhang)
            return min(self.timeout_radius, self.radius)
        return self.radius if (kind == "explore" and reason == "nav2_aborted") else self.timeout_radius

    def add(self, xy, reason, kind="explore", trail=(), progressed=True, now=None):
        """Add a zone; returns its radius, or None when clipping leaves nothing."""
        if reason == "stuck":
            if any(z_why == "stuck" and math.hypot(xy[0] - zx, xy[1] - zy) < 0.50
                   for zx, zy, z_why, _ in self.zones):
                return None
            r = self.stuck_radius
        else:
            r = self.radius_for(kind, reason) if progressed else min(self.no_progress_radius,
                                                                    self.radius_for(kind, reason))
            if len(trail):
                r = min(r, min(math.hypot(xy[0] - p[0], xy[1] - p[1]) for p in trail) - self.trail_margin)
            if r < self.min_radius:
                return None
        zone = (float(xy[0]), float(xy[1]), reason, r)
        self.zones.append(zone)
        if now is not None:
            self.zone_times[zone] = float(now)
        return r

    def blocks(self, xy):
        return any(math.hypot(xy[0] - x, xy[1] - y) < r for x, y, _, r in self.zones)

    def filter(self, points):
        kept = [p for p in points if not self.blocks(p)]
        self.skipped += len(points) - len(kept)
        return kept

    def as_dict(self):
        return dict(radius_m=self.radius, timeout_radius_m=self.timeout_radius, skipped_candidates=self.skipped,
                    zones=[dict(x=round(x, 3), y=round(y, 3), reason=why, radius_m=r) for x, y, why, r in self.zones])
