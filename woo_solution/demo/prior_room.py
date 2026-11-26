"""Keep exploration inside the studio room using the 11-06 map (mirror/glass restriction).

The live SLAM map is still built from scratch with the start pose as origin.
This module only answers "is this live-map point inside the real room?":
  1. register the live map's occupied cells to the 11-06 studio map
     (`studio_final`): 3-degree rotation sweep with FFT cross-correlation at
     0.1 m, 0.5-degree refinement, then trimmed ICP at 0.05 m;
  2. map live points into the studio frame and look them up in
     `studio_room_allowed` (floor-plan room, closed and dilated 15 cm; the
     11-06 trajectory stayed inside it 98.8%).
Nothing is restricted until a registration passes the quality gate twice in
a row with the same answer, so a different venue simply gets no restriction.

Development-only (2026-11-16 decision): the final demo runs without any prior.
At the demo people stand in front of the mirror and the glass, so the LiDAR sees
a wall there. During practice the default `scope="glass"` emulates that wall
(`studio_glass_walls`, mirror + glass, derived from the field runs' phantom free
space): goals behind it and within `inner_margin` of it are excluded, and
glass_scan_wall.py inserts it into the LiDAR scan. `scope="glass_lockers"` adds
the raised-locker front (`studio_locker_walls`; nobody stands there at the demo),
`scope="room"` is the old whole-room restriction. `scope="zone"` (practice tests,
2026-11-17) restricts to `studio_zone` (prior/make_zone.py: room AND a band along
one wall); its whole outline becomes the emulated wall.
"""

import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree

COARSE = 0.10


def load_map(path):
    path = Path(path)
    meta = yaml.safe_load(path.read_text())
    img = cv2.imread(str(path.parent / meta["image"]), cv2.IMREAD_UNCHANGED)
    return img, float(meta["resolution"]), [float(v) for v in meta["origin"][:2]]


def cells_to_points(mask, res, origin):
    """Image rows are flipped (PGM top row = max y)."""
    rows, cols = np.nonzero(mask)
    h = mask.shape[0]
    return np.c_[origin[0] + (cols + .5) * res, origin[1] + (h - 1 - rows + .5) * res]


def grid_points(data, width, height, res, origin, occupied=65):
    """OccupancyGrid data (row 0 = min y) -> occupied cell centres in the map frame."""
    g = np.asarray(data, np.int16).reshape(height, width)
    rows, cols = np.nonzero(g >= occupied)
    return np.c_[origin[0] + (cols + .5) * res, origin[1] + (rows + .5) * res]


def thin(points, cell=COARSE):
    if not len(points):
        return points
    keys = np.unique(np.floor(points / cell).astype(np.int64), axis=0)
    return (keys + .5) * cell


def room_boundary(room):
    """Room pixels with an outside 8-neighbour."""
    er = cv2.erode(room.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0)
    return room & (er == 0)


def leak_walls(room, leak, res, near=0.6, min_area=0.5, min_depth=0.8, bridge=0.5):
    """Room-boundary pixels behind which LiDAR saw phantom free space (glass, mirror).

    leak: free cells of field maps (prior frame). Slivers from registration noise
    are dropped: a leak region must cover `min_area` m^2 and reach `min_depth` m
    beyond the room. Boundary pixels within `near` m of a kept region are walls;
    gaps up to `bridge` m along the boundary are closed.
    """
    room = room.astype(bool)
    leak = cv2.morphologyEx((leak & ~room).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    depth = ndimage.distance_transform_edt(~room) * res
    lab, n = ndimage.label(leak, structure=np.ones((3, 3)))
    keep = np.zeros_like(leak)
    if n:
        area = ndimage.sum(leak, lab, np.arange(1, n + 1)) * res * res
        reach = ndimage.maximum(depth, lab, np.arange(1, n + 1))
        good = np.nonzero((area >= min_area) & (np.asarray(reach) >= min_depth))[0] + 1
        keep = np.isin(lab, good)
    b = room_boundary(room)
    walls = b & (ndimage.distance_transform_edt(~keep) * res <= near)
    k = int(round(bridge / res)) | 1
    return b & (cv2.dilate(walls.astype(np.uint8), np.ones((k, k), np.uint8)) > 0)


def glass_allowed(room, walls, res, inner_margin=0.0):
    """Allowed mask for scope="glass": forbid space whose nearest room wall is glass/mirror,
    and the room strip within `inner_margin` of those walls (+0.15 m: the room mask is
    the plan dilated 15 cm). Everything else, including space behind solid walls, is allowed."""
    room = room.astype(bool)
    walls = walls.astype(bool)
    if not walls.any():
        return np.ones_like(room)
    b = room_boundary(room)
    _, (ri, ci) = ndimage.distance_transform_edt(~b, return_indices=True)
    behind = ~room & walls[ri, ci]
    band = room & (ndimage.distance_transform_edt(~walls) * res < inner_margin + 0.15)
    return ~(behind | band)


def rigid(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - ms).T @ (dst - md))
    r = (u @ vt).T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = (u @ vt).T
    return r, md - r @ ms


class PriorRoom:
    def __init__(self, prior_dir, inner_margin=0.0, scope="room"):
        prior_dir = Path(prior_dir)
        occ, res, origin = load_map(prior_dir / "studio_final.yaml")
        self.ref = cells_to_points(occ <= 10, res, origin)
        self.tree = cKDTree(self.ref)
        allowed, self.a_res, self.a_origin = load_map(prior_dir / "studio_room_allowed.yaml")
        self.room_img = self.allowed_img = allowed > 127
        self.scope = scope
        self.walls_img = np.zeros_like(self.room_img)
        meta = prior_dir / "prior_meta.json"
        self.wall_inset = float(json.loads(meta.read_text()).get("people_wall_inset_m", 0.30)) if meta.exists() else 0.30
        if scope == "zone":
            zone, z_res, _ = load_map(prior_dir / "studio_zone.yaml")
            if zone.shape != self.room_img.shape or abs(z_res - self.a_res) > 1e-9:
                raise ValueError("studio_zone must use the studio_room_allowed grid (prior/make_zone.py)")
            self.full_room_img = self.room_img
            self.room_img = self.allowed_img = self.room_img & (zone > 127)
        if scope in ("glass", "glass_lockers", "zone"):
            names = ("studio_glass_walls", "studio_locker_walls")[:1 if scope == "glass" else 2]
            for name in names:
                wy = prior_dir / f"{name}.yaml"
                if wy.exists():
                    self.walls_img |= load_map(wy)[0] > 127
            if scope != "zone":
                self.allowed_img = glass_allowed(self.room_img, self.walls_img, self.a_res, inner_margin)
        if scope == "zone" and inner_margin > 0:
            px = int(round((inner_margin + 0.15) / self.a_res))
            band_ok = cv2.erode(self.room_img.astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0
            # Same margin from mirror/glass/raised-locker walls, and `inner_margin` from the emulated
            # walls themselves: they stand `wall_inset` inside the band outline, so the eroded band
            # alone left goals 0.15-0.22 m from them (field 2026-11-17: a scan there aborted).
            self.allowed_img = band_ok & glass_allowed(self.full_room_img, self.walls_img, self.a_res, inner_margin)
            vw = self._wall_mask()
            if vw.any():
                self.allowed_img &= ndimage.distance_transform_edt(~vw) * self.a_res >= inner_margin
        elif scope not in ("glass", "glass_lockers") and inner_margin > 0:
            # The allowed mask is the floor-plan room dilated 15 cm; keep goals `inner_margin`
            # inside the walls the LiDAR cannot see (mirror, glass).
            px = int(round((inner_margin + 0.15) / self.a_res))
            self.allowed_img = cv2.erode(self.allowed_img.astype(np.uint8),
                                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0
        # coarse reference raster for the rotation sweep
        ref = thin(self.ref)
        pad = 8.0
        self.x0, self.y0 = ref[:, 0].min() - pad, ref[:, 1].min() - pad
        self.W = int(math.ceil((ref[:, 0].max() + pad - self.x0) / COARSE))
        self.H = int(math.ceil((ref[:, 1].max() + pad - self.y0) / COARSE))
        self.F = np.fft.rfft2(self._raster(ref))
        self.centre = np.array([self.x0 + self.W * COARSE / 2, self.y0 + self.H * COARSE / 2])

    def _raster(self, pts):
        c = np.floor((pts[:, 0] - self.x0) / COARSE).astype(int)
        r = np.floor((pts[:, 1] - self.y0) / COARSE).astype(int)
        ok = (c >= 0) & (c < self.W) & (r >= 0) & (r < self.H)
        m = np.zeros((self.H, self.W), np.float32)
        m[r[ok], c[ok]] = 1
        return cv2.GaussianBlur(m, (0, 0), 1.0)

    def _shift(self, pts_live, theta):
        c, s = math.cos(theta), math.sin(theta)
        rot = (pts_live - pts_live.mean(0)) @ np.array([[c, s], [-s, c]]) + self.centre
        corr = np.fft.irfft2(self.F * np.conj(np.fft.rfft2(self._raster(rot))), s=(self.H, self.W))
        i = np.unravel_index(int(np.argmax(corr)), corr.shape)
        dr = i[0] if i[0] < self.H // 2 else i[0] - self.H
        dc = i[1] if i[1] < self.W // 2 else i[1] - self.W
        return float(corr[i]), rot + np.array([dc * COARSE, dr * COARSE])

    def register(self, live_points):
        """live_points: occupied cell centres in the live map frame (any resolution)."""
        live = thin(np.asarray(live_points, float))
        if len(live) < 50:
            return dict(ok=False, why="too few live points", live_cells=int(len(live)))
        sweep = sorted(((self._shift(live, math.radians(d))[0], d) for d in range(0, 360, 3)), reverse=True)
        best_deg = sweep[0][1]
        second = next((sc for sc, d in sweep[1:] if abs((d - best_deg + 180) % 360 - 180) > 20), 0.0)
        best = None
        for d in np.arange(best_deg - 3, best_deg + 3.01, 0.5):
            sc, pts = self._shift(live, math.radians(d))
            if best is None or sc > best[0]:
                best = (sc, d, pts)
        R, t = rigid(live, best[2])
        full = np.asarray(live_points, float)
        for _ in range(25):
            moved = full @ R.T + t
            dist, j = self.tree.query(moved)
            keep = dist < max(0.05, np.percentile(dist, 70))
            R, t = rigid(full[keep], self.ref[j[keep]])
        return dict(ok=True, R=R.tolist(), t=t.tolist(), yaw_deg=math.degrees(math.atan2(R[1, 0], R[0, 0])),
                    live_cells=int(len(live)), ambiguity=float(sweep[0][0] / max(second, 1e-6)),
                    **self.score(full, R, t))

    def score(self, live_points, R, t):
        """Measure a transform against the occupied cells of the supplied live map."""
        dist, _ = self.tree.query(np.asarray(live_points) @ np.asarray(R).T + t)
        return dict(inlier=float(np.mean(dist < 0.15)), median_m=float(np.median(dist)))

    @staticmethod
    def good(reg, min_inlier=0.70, max_median=0.08, min_cells=400, min_ambiguity=1.10):
        return bool(reg.get("ok") and reg["inlier"] >= min_inlier and reg["median_m"] <= max_median
                    and reg["live_cells"] >= min_cells and reg["ambiguity"] >= min_ambiguity)

    @staticmethod
    def agree(a, b, max_dt=0.25, max_dyaw=3.0):
        dt = math.dist(a["t"], b["t"])
        dyaw = abs((a["yaw_deg"] - b["yaw_deg"] + 180) % 360 - 180)
        return dt <= max_dt and dyaw <= max_dyaw

    def wall_points(self, step=0.1, inset=None):
        """Mirror/glass wall (scope glass*) or the room outline (scope room), prior frame, where people stand.

        The room mask outline lies behind the real faces (real prior: floor plan dilated 15 cm;
        SIL prior: ~6 cm). Points come from the outline of the mask eroded by `inset` (default
        prior_meta.json people_wall_inset_m: outline offset + 0.15 m, i.e. 15 cm in front of the
        mirror/glass where the people stand at the demo; it also covers registration error),
        next to the wall pixels. On the outline itself the costmap let the robot body reach the
        real glass sill (SIL practice mode from start D: 7-12 sill hits per run).
        """
        pts = cells_to_points(self._wall_mask(inset), self.a_res, self.a_origin)
        return thin(pts, step) if len(pts) else pts

    def _wall_mask(self, inset=None):
        """Raster of the emulated wall line (see wall_points)."""
        inset = self.wall_inset if inset is None else inset
        k = int(round(inset / self.a_res))
        inner = self.room_img
        if k > 0:
            inner = cv2.erode(self.room_img.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8),
                              borderValue=0) > 0
        b = room_boundary(inner)
        if self.scope in ("glass", "glass_lockers"):
            near = cv2.dilate(self.walls_img.astype(np.uint8), np.ones((2 * k + 3, 2 * k + 3), np.uint8)) > 0
            b = b & near
        elif self.scope == "zone":
            # Only where the LiDAR sees no barrier: the band's inner edge (away from the room
            # outline), and mirror/glass/raised-locker walls. Not in front of solid walls: on
            # 2026-11-17 a virtual wall 0.27 m behind the docked start (north wall) put the robot
            # inside lethal cost and every goal aborted at once.
            k2 = 2 * k + 9
            near_room = cv2.dilate(room_boundary(self.full_room_img).astype(np.uint8), np.ones((k2, k2), np.uint8)) > 0
            near_special = cv2.dilate(self.walls_img.astype(np.uint8), np.ones((k2, k2), np.uint8)) > 0
            b = b & (~near_room | near_special)
        return b

    def allowed(self, points, reg):
        """Bool per live-map point; outside the prior map counts as not allowed."""
        pts = np.atleast_2d(np.asarray(points, float))
        q = pts @ np.asarray(reg["R"]).T + np.asarray(reg["t"])
        h, w = self.allowed_img.shape
        c = np.floor((q[:, 0] - self.a_origin[0]) / self.a_res).astype(int)
        r = h - 1 - np.floor((q[:, 1] - self.a_origin[1]) / self.a_res).astype(int)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        out = np.zeros(len(pts), bool)
        out[ok] = self.allowed_img[r[ok], c[ok]]
        return out


class RoomLock:
    """Lock on two agreeing good results and compare replacements on the current map."""

    def __init__(self, room):
        self.room = room
        self.pending, self.locked, self.history = None, None, []

    def update(self, reg, stamp, live_points):
        good = self.room.good(reg)
        locked_fit = None
        if good and self.locked is not None:
            locked_fit = self.room.score(live_points, self.locked["R"], self.locked["t"])
        self.history.append(dict(stamp=stamp, good=good, locked_fit=locked_fit,
                                 **{k: reg.get(k) for k in ("inlier", "median_m", "live_cells",
                                                           "ambiguity", "yaw_deg", "t", "why")}))
        # Ignore near-tied fits so the virtual walls stay stable.
        improves = good and (locked_fit is None or reg["inlier"] >= locked_fit["inlier"] + 0.01 or (
            reg["inlier"] >= locked_fit["inlier"] and reg["median_m"] <= locked_fit["median_m"] - 0.01
        ))
        if not improves:
            self.pending = None
        elif self.pending is not None and self.room.agree(self.pending, reg):
            self.locked = reg
            self.pending = None
        else:
            self.pending = reg
        return self.locked

    def as_json(self):
        return json.dumps(dict(locked=self.locked is not None, transform=self.locked, history=self.history[-10:]))
