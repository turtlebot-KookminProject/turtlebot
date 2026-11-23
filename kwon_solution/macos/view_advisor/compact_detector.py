"""Depth-only compact floor object inference. K belongs to the supplied depth image."""

from pathlib import Path
import math
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

WINDOW = 160


def sample(depth_m, K, mount):
    depth = np.asarray(depth_m)
    k = np.asarray(getattr(K, "k", K), float).reshape(3, 3)
    T = np.asarray(mount, float).reshape(4, 4)
    if (
        depth.ndim != 2
        or min(depth.shape) < 8
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.isfinite(T).all()
    ):
        raise ValueError(
            "Expected calibrated depth and a finite camera-to-base transform"
        )
    h, w = depth.shape
    sw = min(w, WINDOW)
    sh = max(1, round(h * sw / w))
    y = (np.arange(sh) + 0.5) * h / sh - 0.5
    x = (np.arange(sw) + 0.5) * w / sw - 0.5
    z = depth[np.ix_(np.rint(y).astype(int), np.rint(x).astype(int))].astype(np.float32)
    u, v = np.meshgrid(x, y)
    rays = (
        np.stack(
            [(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)], axis=-1
        )
        @ T[:3, :3].T
    )
    return z, rays, T[:3, 3]


def proposals(depth_m, K, mount):
    z, rays, o = sample(depth_m, K, mount)
    good = np.isfinite(z) & (z > 0.20) & (z < 7.0)
    if good.sum() < 12:
        return []
    dist, idx = distance_transform_edt(~good, return_indices=True)
    filled = z[idx[0], idx[1]]
    pts = rays * filled[:, :, None] + o
    band = (
        (dist <= 3.25) & (pts[:, :, 2] > 0.05) & (pts[:, :, 2] < 1.85) & (filled <= 5.5)
    )
    h, w = z.shape
    grid = np.zeros((2 * h - 1, 2 * w - 1), np.uint8)
    grid[::2, ::2] = band
    eps = 0.065 + 0.025 * filled
    grid[1::2, ::2] = band[:-1] & band[1:] & (abs(filled[1:] - filled[:-1]) < eps[:-1])
    grid[::2, 1::2] = (
        band[:, :-1] & band[:, 1:] & (abs(filled[:, 1:] - filled[:, :-1]) < eps[:, :-1])
    )
    n, lab, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=4)
    lbl = lab[::2, ::2]
    objects = []
    # Use only actual measured rays for features and support, with interpolation for connectivity alone.
    for j in np.flatnonzero(stats[1:, 4] >= 33) + 1:
        gx, gy, gw, gh = stats[j, :4]
        x0 = gx // 2
        y0 = gy // 2
        x1 = (gx + gw - 1) // 2 + 1
        y1 = (gy + gh - 1) // 2 + 1
        ww = x1 - x0
        hh = y1 - y0
        if min(ww, hh) < 3:
            continue
        sl = np.s_[y0:y1, x0:x1]
        region = lbl[sl] == j
        yy, xx = np.where(region & good[sl])
        if len(xx) < 12:
            continue
        xx += x0
        yy += y0
        p = pts[yy, xx]
        center = np.median(p, axis=0)
        radius = np.linalg.norm(center[:2])
        if not 0.30 < radius < 5.5:
            continue
        radial = center[:2] / radius
        side = np.array([-radial[1], radial[0]])
        xy = p[:, :2] - center[:2]
        lateral = xy @ side
        forward = xy @ radial
        low, high = np.quantile(
            np.column_stack((lateral, forward, p[:, 2])), [0.02, 0.98], axis=0
        )
        width, length, height = high - low
        if width < 0.065 or width > 2.15 or length > 2.15:
            continue
        occ = region.mean()
        valid = len(xx) / max(1, region.sum())
        mh = np.max(p[:, 2])
        clipped = [x0 == 0, x1 == w, y0 == 0, y1 == h]
        f = [
            width,
            length,
            height,
            low[2],
            high[2],
            mh,
            radius,
            ww / w,
            hh / h,
            occ,
            valid,
            *clipped,
        ]
        for positions, span in [(yy - y0, hh), (xx - x0, ww)]:
            f.extend(
                np.histogram(positions, bins=[0, span / 3, 2 * span / 3, span])[0]
                / len(xx)
            )
        # Local separation from the surroundings beside, above and below the silhouette.
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            edge = np.roll(region, (-dy, -dx), axis=(0, 1))
            if dx == 1:
                edge[:, -1] = False
            if dx == -1:
                edge[:, 0] = False
            if dy == 1:
                edge[-1] = False
            if dy == -1:
                edge[0] = False
            ey, ex = np.where(region & ~edge)
            nx = ex + x0 + dx * 3
            ny = ey + y0 + dy * 3
            mask = (nx >= 0) & (nx < w) & (ny >= 0) & (ny < h)
            nx, ny = nx[mask], ny[mask]
            ex, ey = ex[mask] + x0, ey[mask] + y0
            m = good[ny, nx]
            jump = z[ny[m], nx[m]] - filled[ey[m], ex[m]]
            f.extend(
                [
                    m.mean() if len(m) else 0,
                    np.mean(jump > 0.18) if len(jump) else 0,
                    np.mean(jump < -0.18) if len(jump) else 0,
                ]
            )
        # Planarity and residual spread of observed vertical faces and top layers.
        eigen = np.linalg.eigvalsh(np.cov(xy.T))
        f.extend(np.sqrt(np.maximum(0, eigen)))
        f.extend(
            [
                np.mean(p[:, 2] < 0.17),
                np.mean(p[:, 2] > mh - 0.08),
                np.median(abs(forward - np.median(forward))),
            ]
        )
        baseline = (
            0.20 <= width <= 1.32
            and length <= 1.35
            and 0.17 <= high[2] <= 1.34
            and low[2] <= 0.27
            and occ >= 0.43
        )
        objects.append(
            dict(
                features=f,
                support=yy * w + xx,
                front=center,
                radial=radial,
                side=side,
                bbox=[x0 / w, y0 / h, x1 / w, y1 / h],
                baseline=bool(baseline),
            )
        )
    return objects


def trees(model, prefix, X):
    roots = model[prefix + "roots"]
    nodes = np.broadcast_to(roots, (len(X), len(roots))).copy()
    left, right, feat, threshold = [
        model[prefix + k] for k in ("left", "right", "feature", "threshold")
    ]
    for _ in range(18):
        leaf = left[nodes] < 0
        if leaf.all():
            break
        go = X[np.arange(len(X))[:, None], feat[nodes].clip(min=0)] <= threshold[nodes]
        nodes = np.where(leaf, nodes, np.where(go, left[nodes], right[nodes]))
    return model[prefix + "value"][nodes].mean(axis=1)


class CompactObjectDetector:
    """detect() returns sensor-frame estimates in robot base coordinates (+x forward, +y left)."""

    def __init__(self, weights=None):
        with np.load(
            weights or Path(__file__).with_name("compact_weights.npz"),
            allow_pickle=False,
        ) as z:
            self.model = dict(z)

    def from_proposals(self, objects):
        if not objects:
            return [], []
        X = np.float32([ob["features"] for ob in objects])
        score = trees(self.model, "cls_", X).ravel()
        off = trees(self.model, "reg_", X)
        learned = []
        baseline = []
        for i, (ob, p, delta) in enumerate(zip(objects, score, off)):
            for name, keep in [
                ("learned", p >= self.model["cutoff"]),
                ("baseline", ob["baseline"]),
            ]:
                if not keep:
                    continue
                front = ob["front"]
                radial = ob["radial"]
                side = ob["side"]
                xy = front[:2] + (
                    delta[0] * radial + delta[1] * side
                    if name == "learned"
                    else 0.26 * radial
                )
                z = (
                    delta[2]
                    if name == "learned"
                    else max(0.12, ob["features"][4] * 0.5)
                )
                entry = dict(
                    index=i,
                    score=float(p) if name == "learned" else 1.0,
                    center_base_m=[*map(float, xy), float(z)],
                    visible_point_base_m=front.tolist(),
                    bearing_rad=math.atan2(xy[1], xy[0]),
                    bbox_normalized=ob["bbox"],
                    xy_error90_m=float(self.model["xy90"]),
                    bearing_error90_rad=float(self.model["bearing90"]),
                )
                if name == "baseline":
                    entry.pop("xy_error90_m")
                    entry.pop("bearing_error90_rad")
                (learned if name == "learned" else baseline).append(entry)
        return learned, baseline

    def detect(self, depth_m, K, base_T_optical):
        return [
            dict((k, v) for k, v in a.items() if k != "index")
            for a in self.from_proposals(proposals(depth_m, K, base_T_optical))[0]
        ]
