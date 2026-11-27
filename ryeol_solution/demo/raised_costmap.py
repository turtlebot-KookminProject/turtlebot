"""Short-lived collision subset of the same map-frame samples as RaisedLayer."""
import numpy as np


class CollisionMemory:
    def __init__(self, z_min=.30, top=.38, cell=.05, ttl=8.):
        if not .20 <= z_min < top:
            raise ValueError('raised_min_z must be in [0.20, 0.38)')
        self.lo, self.hi, self.cell, self.ttl = z_min, top, cell, ttl
        self.cells = {}  # key -> [last hit time, distinct frames (capped), free frames]
        self.stamp = -float('inf')
        self.added = self.expired = self.cleared = self.published = 0
        self.max_age = 0.

    def expire(self, now):
        for k, (last, n, _) in list(self.cells.items()):
            if now-last >= self.ttl or now < last:
                self.expired += int(n == 2)
                del self.cells[k]

    def observe(self, stamp, points, origin, axes, depth, intrinsics, max_range):
        if stamp <= self.stamp:
            return
        self.stamp = stamp
        self.expire(stamp)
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
        if not keys:
            return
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

    def snapshot(self, now, robot, radius):
        self.expire(now)
        keys = [k for k,v in self.cells.items() if v[1]==2]
        xy = (np.asarray(keys).reshape(-1,2)+.5)*self.cell
        # Reject any 5 cm square intersecting the padded circular footprint.
        keep = np.linalg.norm(np.maximum(np.abs(xy-robot)-self.cell/2,0),axis=1)>radius
        self.max_age = max((now-self.cells[k][0] for k,s in zip(keys,keep) if s), default=0.)
        xy = xy[keep]; self.published = len(xy)
        return np.column_stack((xy,np.full(len(xy),self.lo))).astype(np.float32)
