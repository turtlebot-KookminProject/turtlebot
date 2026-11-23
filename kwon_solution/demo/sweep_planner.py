"""Camera sweep geometry. Angles are absolute map yaw (radians)."""
import math
import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def blur_limit(edge=22., fx=509., exposure=.025):
    return edge / (7 * fx * exposure)


def headings(angles, yaw, half):
    """Greedy camera footprints; largest remaining ray set first, then short turns."""
    left = np.asarray(angles, float)
    result = []
    while len(left):
        candidates = np.r_[yaw, left, left + half - 1e-6, left - half + 1e-6]
        covers = np.abs(wrap(left[None, :] - candidates[:, None])) <= half
        n = covers.sum(axis=1)
        idx = np.argmin(np.where(n == n.max(), np.abs(wrap(candidates-yaw)), np.inf))
        yaw = float(wrap(candidates[idx]))
        result.append(yaw)
        left = left[~covers[idx]]
    return result


def weave(start, end, degrees, safe, gain):
    """Two mirror-image polylines, all three segments must be safe; yaw faces incoming leg."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    dist = np.linalg.norm(b-a)
    if dist < 3.2 or degrees <= 0:
        return []
    u = (b-a)/dist
    n = np.array([-u[1], u[0]])
    options = []
    for sign in (1, -1):
        offset = sign * min(.75, dist/4 * math.tan(math.radians(min(degrees, 35))))
        pts = [a, a+.25*dist*u+offset*n, a+.75*dist*u-offset*n, b]
        samples = np.concatenate([np.linspace(p, q, 2+int(np.linalg.norm(p-q)/.05)) for p,q in zip(pts,pts[1:])])
        if safe(samples):
            stops = [(float(q[0]), float(q[1]), math.atan2(*(q-p)[::-1])) for p,q in zip(pts[:2],pts[1:3])]
            options.append((sum(gain(*s) for s in stops), stops))
    return max(options, key=lambda v:v[0])[1] if options else []
