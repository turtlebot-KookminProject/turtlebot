"""Local departure after a physical bumper contact, in the SLAM map frame."""
import math
import numpy as np


# Yaw of the five Create 3 bumper sectors relative to base_link.
BEARINGS = {'bump_left': 60, 'bump_front_left': 30, 'bump_front_center': 0,
            'bump_front_right': -30, 'bump_right': -60}


def contact_bearing(detections):
    frames = {d.header.frame_id.rsplit('/', 1)[-1] for d in detections if d.type == 1}
    angles = [math.radians(BEARINGS[f]) for f in frames if f in BEARINGS]
    return math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles)))


class BumperEscape:
    """Avoid a return through nearby contact points while selecting a way out."""
    def __init__(self):
        self.position = None
        self.hits = {}  # contact xy -> exclusion radius
        self.rejected_goals = set()

    def update(self, xy):
        self.position = tuple(xy[:2])
        self.hits = {p: r for p, r in self.hits.items() if math.dist(p, self.position) < 1.0}
        if not self.hits:
            self.rejected_goals.clear()

    def record(self, hit):
        near = min(self.hits, key=lambda p: math.dist(p, hit), default=None)
        if near is not None and math.dist(near, hit) <= .20:
            self.hits[near] = .40
            return .40
        self.hits[tuple(hit)] = .30
        return .30

    def _unsafe_segments(self, starts, ends):
        """Segments entering a disk or moving further inside it when already within it."""
        starts, ends = np.asarray(starts, float), np.asarray(ends, float)
        direction = ends - starts
        length2 = np.sum(direction**2, axis=-1)
        unsafe = np.zeros(np.shape(length2), dtype=bool)
        for hit, radius in self.hits.items():
            to_hit = hit - starts
            dot = np.sum(direction * to_hit, axis=-1)
            t = np.clip(dot / np.maximum(length2, 1e-12), 0., 1.)
            nearest = direction * t[..., None] - to_hit
            d_start = np.linalg.norm(to_hit, axis=-1)
            d_min = np.linalg.norm(nearest, axis=-1)
            # Outside the exclusion disk, forbid entering within `radius`. When `start`
            # already lies inside (e.g. a bumper hit placed at 0.22 m vs 0.30 m radius),
            # tolerate < 2 cm inward grid discretization wobble on lateral escape steps.
            limit = np.where(d_start < radius, np.maximum(0.15, d_start - 0.02), radius)
            unsafe |= (dot > 0.) & (d_min < limit)
        return unsafe

    def allowed(self, points):
        pts = np.atleast_2d(np.asarray(points, dtype=float))[:, :2]
        if not self.hits:
            return np.ones(len(pts), dtype=bool)
        ok = ~self._unsafe_segments(self.position, pts)
        for hit, radius in self.hits.items():
            ok &= np.linalg.norm(pts - hit, axis=1) >= radius
        for goal in self.rejected_goals:
            ok &= np.linalg.norm(pts - goal, axis=1) >= .25
        return ok

    def crosses(self, start, end):
        return bool(self._unsafe_segments(start, end))

    def path_conflict(self, points):
        if not points or math.dist(self.position, points[0]) > .35:
            return False
        # Drop only the already travelled prefix, including part of the first edge.
        current = np.asarray(self.position)
        pts = np.asarray(points, float)
        edges = np.diff(pts, axis=0)
        length = np.linalg.norm(edges, axis=1)
        along = np.r_[0., np.cumsum(length)[:-1]]
        if not len(edges):
            return self.crosses(current, pts[0])
        count = int(np.searchsorted(along, .35, side='right'))
        edges, bases = edges[:count], pts[:count]
        lengths = np.maximum(length[:count], 1e-12)
        forward = np.sum((current - bases) * edges, axis=1) / lengths
        offset = np.clip(forward, 0., np.minimum(lengths, .35 - along[:count]))
        projections = bases + edges * (offset / lengths)[:, None]
        i = int(np.linalg.norm(projections - current, axis=1).argmin())
        # Nav2's start pose and the latest TF can differ slightly. Joining those
        # positions creates an artificial segment that can point into a contact.
        # Check a real offset, but ignore localization jitter under 3 cm.
        if np.linalg.norm(current - projections[i]) <= .03:
            path = np.vstack((projections[i], pts[i+1:]))
        else:
            path = np.vstack((current, projections[i], pts[i+1:]))
        return bool(self._unsafe_segments(path[:-1], path[1:]).any())

    def backed_clear(self):
        # Leave room for Nav2's 12 cm XY arrival tolerance before resuming.
        return all(math.dist(hit, self.position) >= radius + .12 for hit, radius in self.hits.items())
