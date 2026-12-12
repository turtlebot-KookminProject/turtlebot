"""Short-lived collision subset of the same map-frame samples as RaisedLayer."""
import math
import numpy as np


class CollisionMemory:
    def __init__(self, z_min=.30, top=.38, cell=.05, ttl=8., pin_radius=0., max_cells=0, pin_max_ttl=0.):
        if not .20 <= z_min < top:
            raise ValueError('raised_min_z must be in [0.20, 0.38)')
        if not math.isfinite(ttl) or ttl <= 0.:
            raise ValueError('ttl must be finite and > 0')
        if not math.isfinite(pin_radius) or pin_radius < 0.:
            raise ValueError('pin_radius must be finite and >= 0')
        if int(max_cells) < 0:
            raise ValueError('max_cells must be >= 0')
        if not math.isfinite(pin_max_ttl) or pin_max_ttl < 0.:
            raise ValueError('pin_max_ttl must be finite and >= 0')
        self.lo, self.hi, self.cell, self.ttl = z_min, top, cell, float(ttl)
        self.pin_radius = float(pin_radius)
        self.max_cells = int(max_cells)
        self.pin_max_ttl = float(pin_max_ttl)
        self._last_robot = None
        self.cells = {}  # key -> [last hit time, distinct frames (capped), free frames]
        self.stamp = -float('inf')
        self.added = self.expired = self.cleared = self.evicted = self.published = 0
        self.max_age = 0.

    def _resolve_pin_xy(self, robot):
        if robot is not None:
            rx, ry = float(robot[0]), float(robot[1])
            if math.isfinite(rx) and math.isfinite(ry):
                self._last_robot = (rx, ry)
                return self._last_robot
        return self._last_robot

    def expire(self, now, robot=None):
        pin_xy = self._resolve_pin_xy(robot) if self.pin_radius > 0. else None
        pin_r2 = self.pin_radius * self.pin_radius
        for k, (last, n, _) in list(self.cells.items()):
            if now < last:
                self.expired += int(n == 2)
                del self.cells[k]
                continue
            age = now - last
            if self.pin_max_ttl > 0. and age >= self.pin_max_ttl:
                self.expired += int(n == 2)
                del self.cells[k]
                continue
            if age >= self.ttl:
                if n == 2 and pin_xy is not None:
                    cx = (k[0] + .5) * self.cell
                    cy = (k[1] + .5) * self.cell
                    if (cx - pin_xy[0]) ** 2 + (cy - pin_xy[1]) ** 2 <= pin_r2:
                        continue
                self.expired += int(n == 2)
                del self.cells[k]

    def _enforce_cap(self, pin_xy=None, protected=None):
        if self.max_cells <= 0 or len(self.cells) <= self.max_cells:
            return
        excess = len(self.cells) - self.max_cells
        pin_r2 = self.pin_radius * self.pin_radius
        prot = protected or ()
        ranked = []
        for k, (last, n, _) in self.cells.items():
            if pin_xy is not None:
                cx = (k[0] + .5) * self.cell
                cy = (k[1] + .5) * self.cell
                d2 = (cx - pin_xy[0]) ** 2 + (cy - pin_xy[1]) ** 2
                near = (self.pin_radius > 0. and d2 <= pin_r2)
            else:
                d2 = 0.
                near = False
            # Eviction order (lowest key evicted first):
            #   0: unpinned cells (outside pin_radius) — oldest last_seen first (tie-break farthest)
            #   1: pinned cells (within pin_radius) — farthest from robot first, then oldest last_seen first
            #   2: newly observed cells on this frame — NEVER evicted unless a single frame alone exceeds max_cells
            if k in prot:
                key = (2, -d2, last)
            elif near and (n == 2 or (self.stamp - last) <= 1.0):
                key = (1, -d2, last)
            else:
                key = (0, last, -d2)
            ranked.append((key, k))
        ranked.sort(key=lambda item: item[0])
        for _, k in ranked[:excess]:
            rec = self.cells.pop(k, None)
            if rec is not None and rec[1] == 2:
                self.evicted += 1

    def observe(self, stamp, points, origin, axes, depth, intrinsics, max_range, robot=None):
        if stamp <= self.stamp:
            return
        self.stamp = stamp
        pin_xy = self._resolve_pin_xy(robot if robot is not None else origin[:2]) if self.pin_radius > 0. else None
        self.expire(stamp, robot=pin_xy)
        p = np.asarray(points).reshape(-1, 3)
        ok = ((p[:, 2] >= self.lo) & (p[:, 2] <= self.hi) &
              (np.linalg.norm(p[:, :2]-origin[:2], axis=1) <= max_range))
        seen = set(map(tuple, np.unique(np.floor(p[ok, :2]/self.cell).astype(int), axis=0)))
        for k in seen:
            n = self.cells.get(k, [0., 0, 0])[1]
            self.added += int(n == 1)
            self.cells[k] = [stamp, min(2, n+1), 0]
        # Positive free-space evidence: a valid farther return across the whole
        # collision band, twice. A hole, closer occluder or off-image ray is not free.
        keys = [k for k in self.cells if k not in seen]
        if keys:
            xy = (np.asarray(keys)+.5)*self.cell
            free = np.ones(len(keys), bool)
            h, w = depth.shape
            for height in (self.lo, (self.lo+self.hi)/2, self.hi):
                cam = (np.column_stack((xy, np.full(len(keys), height)))-origin) @ axes.T
                z = cam[:, 2]; den = np.maximum(.1, z)
                u = np.rint(intrinsics[0, 0]*cam[:, 0]/den+intrinsics[0, 2]).astype(int)
                v = np.rint(intrinsics[1, 1]*cam[:, 1]/den+intrinsics[1, 2]).astype(int)
                good = (z>.2)&(z<max_range)&(u>=1)&(u<w-1)&(v>=1)&(v<h-1)
                u, v = np.clip(u,1,w-2), np.clip(v,1,h-2)
                for du,dv in ((0,0),(-1,0),(1,0),(0,-1),(0,1)):
                    d = depth[v+dv,u+du]; good &= np.isfinite(d)&(d > z+.12)
                free &= good
            for k, f in zip(keys, free):
                rec = self.cells[k]; rec[2] = rec[2]+1 if f else 0
                if rec[2] >= 2:
                    self.cleared += int(rec[1] == 2); del self.cells[k]
        self._enforce_cap(pin_xy, protected=seen)

    def snapshot(self, now, robot, radius):
        self.expire(now, robot=robot)
        keys = [k for k,v in self.cells.items() if v[1]==2]
        xy = (np.asarray(keys).reshape(-1,2)+.5)*self.cell
        # Reject any 5 cm square intersecting the padded circular footprint.
        keep = np.linalg.norm(np.maximum(np.abs(xy-robot)-self.cell/2,0),axis=1)>radius
        self.max_age = max((now-self.cells[k][0] for k,s in zip(keys,keep) if s), default=0.)
        xy = xy[keep]; self.published = len(xy)
        return np.column_stack((xy,np.full(len(xy),self.lo))).astype(np.float32)
