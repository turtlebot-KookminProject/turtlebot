"""Join bumps on LiDAR-invisible walls into wall lines (mirror, glass, raised cabinets).

A single bump becomes a 1.2 m virtual wall (demo_autopilot.py). In the SIL field
replica the robot still hit the same mirror 6-7 times per run from start A,
each time a little further along it. Two bumps where the LiDAR showed free
space ahead, 0.3-3 m apart, approached from the same side with headings
within 70 deg of the line normal (50 deg missed most mirror bumps from start D:
the robot drives at mirror-phantom goals obliquely), with no mapped solid
obstacle between them and none of the robot's own path behind the line (a
wall cannot have the robot's trail behind it), and not running at 20-70 deg to
an existing wall within 1.5 m (a corner: two oblique bumps on its two walls
make a bogus diagonal that cuts the corner off; SIL starts A and D, field
replica), are taken as one planar wall: the line is
fitted through all such bumps on it and extended outward in 5 cm steps until
it meets a solid obstacle of the live map (the wall at the corner), comes
within 0.3 m of the robot's own driven path (the robot drove there, and a
wall that close would put the robot inside lethal cost: SIL start A lost 251 s
when a refitted line passed 0.17 m from it), or reaches 4 m. Trail points
within 0.5 m of a bump are ignored (the robot always stands there).
Goals on the far side of a wall line, within its span, are excluded; the
line points go into the virtual-obstacle cloud. No prior map is used.
"""

import math

import numpy as np

BUMPER = 0.22   # robot centre -> bumper contact, m


class BumpWalls:
    def __init__(self, pair_min=0.3, pair_max=3.0, max_angle_deg=70.0, on_line=0.15, max_extend=4.0,
                 trail_clear=0.30, step=0.05, beyond=0.15):
        self.pair_min, self.pair_max = pair_min, pair_max
        self.cos_max = math.cos(math.radians(max_angle_deg))
        self.on_line, self.max_extend, self.trail_clear = on_line, max_extend, trail_clear
        self.step, self.beyond_m = step, beyond
        self.hits = []      # [(xy ndarray, yaw)]
        self.walls = []     # [dict(p0, p1, u, n, length, members, pts)]

    @staticmethod
    def _centre(h, yaw):
        return h - BUMPER * np.array([math.cos(yaw), math.sin(yaw)])

    def on_wall(self, xy, tol=None):
        xy = np.asarray(xy, float)
        tol = self.on_line + 0.1 if tol is None else tol
        for w in self.walls:
            t = float(np.dot(xy - w["p0"], w["u"]))
            if -tol <= t <= w["length"] + tol and abs(float(np.dot(xy - w["p0"], w["n"]))) <= tol:
                return True
        return False

    def add(self, hit, yaw, occupied=None, trail=(), solid=None):
        """Register a free-LiDAR bump; returns the new wall dict or None.

        occupied(p): stops the extension (solid obstacle or outside the map);
        solid(p): obstacle test between two bumps (outside the map is not an obstacle),
        defaults to occupied."""
        solid = occupied if solid is None else solid
        h = np.asarray(hit, float)
        if self.on_wall(h):
            self.hits.append((h, yaw))
            return None
        best = None
        rh = self._centre(h, yaw)
        trail = np.asarray(list(trail), float).reshape(-1, 2)
        for q, qyaw in self.hits:
            d = float(np.linalg.norm(h - q))
            if not self.pair_min <= d <= self.pair_max:
                continue
            u = (h - q) / d
            n = np.array([-u[1], u[0]])
            sh, sq = float(np.dot(rh - q, n)), float(np.dot(self._centre(q, qyaw) - q, n))
            if sh * sq <= 0:
                continue
            if sh < 0:
                n = -n
            into = min(-math.cos(yaw) * n[0] - math.sin(yaw) * n[1], -math.cos(qyaw) * n[0] - math.sin(qyaw) * n[1])
            if into < self.cos_max or (best is not None and into <= best[0]):
                continue
            if solid is not None and sum(bool(solid(q + (h - q) * k / 10.0)) for k in range(2, 9)) >= 2:
                continue        # a solid mapped obstacle between the bumps: two different things
            if self._trail_behind(trail, q, u, n, d):
                continue
            if self._diagonal_to_nearby_wall(q, h, u):
                continue
            best = (into, q, n)
        self.hits.append((h, yaw))
        if best is None:
            return None
        _, q, n = best
        members = np.array([p for p, _ in self.hits
                            if abs(float(np.dot(p - q, n))) <= self.on_line
                            and abs(float(np.dot(p - q, np.array([n[1], -n[0]])))) <= self.pair_max + 1.0])
        centre = members.mean(0)
        _, _, vt = np.linalg.svd(members - centre)
        u = vt[0]
        n2 = np.array([-u[1], u[0]])
        if np.dot(n2, n) < 0:
            n2 = -n2
        t = (members - centre) @ u
        full_trail = trail
        if len(trail):
            near_bump = np.min(np.linalg.norm(trail[:, None, :] - members[None, :, :], axis=2), axis=1) < 0.5
            trail = trail[~near_bump]
        ends = []
        for sign, t0 in ((-1.0, t.min()), (1.0, t.max())):
            e = 0.0
            while e < self.max_extend:
                p = centre + u * (t0 + sign * (e + self.step))
                if occupied is not None and occupied(p):
                    break
                if len(trail) and np.min(np.linalg.norm(trail - p, axis=1)) < self.trail_clear:
                    break
                if self._trail_behind(full_trail, p, u, n2, 0.0, half=0.3):
                    break
                e += self.step
            ends.append(t0 + sign * e)
        p0, p1 = centre + u * ends[0], centre + u * ends[1]
        length = float(ends[1] - ends[0])
        k = max(1, int(length / self.step))
        wall = dict(p0=p0, p1=p1, u=u, n=n2, length=length, members=len(members),
                    pts=[p0 + (p1 - p0) * i / k for i in range(k + 1)])
        self.walls.append(wall)
        return wall

    def _diagonal_to_nearby_wall(self, q, h, u, near=1.5, lo_deg=20.0, hi_deg=70.0):
        for w in self.walls:
            ang = math.degrees(math.acos(min(1.0, abs(float(np.dot(u, w["u"]))))))
            if not lo_deg < ang < hi_deg:
                continue
            for p in (q, h):
                t = float(np.clip(np.dot(p - w["p0"], w["u"]), 0.0, w["length"]))
                if np.linalg.norm(p - (w["p0"] + w["u"] * t)) < near:
                    return True
        return False

    @staticmethod
    def _trail_behind(trail, p0, u, n, length, half=0.3, depth=0.3):
        """Driven path more than `depth` m behind the line p0 + t*u, t in [-half, length + half]."""
        if not len(trail):
            return False
        t = (trail - p0) @ u
        s = (trail - p0) @ n
        return bool(np.any((t >= -half) & (t <= length + half) & (s < -depth)))

    def beyond(self, points):
        """Bool per point: on the far side of a wall line, within its span."""
        pts = np.atleast_2d(np.asarray(points, float))
        out = np.zeros(len(pts), bool)
        for w in self.walls:
            t = (pts - w["p0"]) @ w["u"]
            s = (pts - w["p0"]) @ w["n"]
            out |= (t >= -0.3) & (t <= w["length"] + 0.3) & (s < -self.beyond_m)
        return out

    def points(self):
        return [p for w in self.walls for p in w["pts"]]

    def as_list(self):
        return [dict(p0=[round(float(v), 3) for v in w["p0"]], p1=[round(float(v), 3) for v in w["p1"]],
                     length_m=round(w["length"], 2), members=w["members"]) for w in self.walls]
