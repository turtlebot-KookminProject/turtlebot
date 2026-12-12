"""Budgeted observation goals from boundaries of the current SLAM / raised-depth grid."""
import math
from collections import Counter, deque
from dataclasses import dataclass, replace

import numpy as np
from osp_tb4.core import VisibilityPlanner, cells_to_world, geodesic_field, safe_grid, world_to_cell

from camera_framing import CAM_BACK, decode_band
from view_incidence import ViewIncidence


PATCH = .40
REGION = 2.4
MAX_SURFACES = 128
MAX_GRID_CELLS = 512 * 1024
MIN_RES = .025
MAX_LEG_S = 48.
RESERVE_S = 6.
DWELL_S = 1.4
OCTANT = math.pi / 4


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def bins(xy, size):
    return np.floor(xy / size).astype(int)


def octant(angle):
    return np.floor(angle / OCTANT + .5).astype(int) % 8


def indices(points, res, origin):
    dx, dy = (points - origin[:2]).T
    c, s = math.cos(origin[2]), math.sin(origin[2])
    return (np.floor((-s * dx + c * dy) / res).astype(int),
            np.floor((c * dx + s * dy) / res).astype(int))


@dataclass(frozen=True)
class View:
    xy: tuple
    yaw: float
    target: tuple
    normal: float
    band: int                 # 0: close small print, 1: taller / wider framing
    region: tuple
    path_m: float
    seconds: float
    score: float


class SurfaceRoute:
    shortlist_size = 12

    def __init__(self):
        self.seen = {}        # (patch x, patch y, viewer octant, height band) -> nearest optical range
        self.attempts = deque(maxlen=64)
        self.streak = 0
        self.round = 0
        self.next_plan = -math.inf
        self.choice = self.active = None
        self.stats = {}
        self.normals = ViewIncidence()

    def observe(self, points, camera, yaw, half_fov):
        """Record measured, centrally framed depth hits. A dispatched or reached goal earns no credit."""
        if camera is None or yaw is None or not len(points):
            return
        p = np.asarray(points)[::max(1, math.ceil(len(points) / 1024))]
        delta = p[:, :2] - camera
        bearing = np.arctan2(delta[:, 1], delta[:, 0])
        distance = np.linalg.norm(delta, axis=1)
        ok = ((distance >= .45) & (distance <= 2.) & (abs(wrap(bearing - yaw)) <= half_fov)
              & (p[:, 2] >= .15) & (p[:, 2] <= .85))
        keys = bins(p[ok, :2], PATCH)
        sides = octant(bearing[ok] + math.pi)
        for (x, y), side, z, d in zip(keys.tolist(), sides.tolist(), p[ok, 2], distance[ok]):
            key = (x, y, side, int(z >= .52))
            if d < self.seen.get(key, math.inf):
                self.seen[key] = float(d)
        while len(self.seen) > 16384:
            self.seen.pop(next(iter(self.seen)))

    def dispatch(self, view, now):
        self.active = view
        self.attempts.append((view, now))
        self.streak += 1

    def due(self, now, remaining, missing, has_frontier):
        if missing != 1 or remaining <= RESERVE_S + DWELL_S or now < self.next_plan:
            return False
        if has_frontier and self.streak >= 2:
            self.streak = 0
            return False     # allow normal exploration to reveal more map
        self.next_plan = now + 2.
        self.round += 1
        return True

    @staticmethod
    def bands(node):
        k = node.camera_k
        if k is None or not node.camera_height_px:
            return []
        fx, fy, cy = float(k[0, 0]), float(k[1, 1]), float(k[1, 2])
        h = node.camera_height_px
        if not (fx > 0 and fy > 0 and 6 < cy < h - 6):
            return []
        # The two hypotheses cover low small prints and higher wall/furniture placements.
        # Both use camera_info; neither predicts an ID or declares a detection.
        small = min(.05, node.seen_size_m or node.size_min)
        bands = []
        for band, height, smallest, largest, cap in (
                (0, .48, small, small, 1.42), (1, .77, node.size_min, node.size_max, 1.82)):
            near, far = decode_band(height, smallest, largest, .90, fx, fy, cy - 6, h - 12)
            distance = min(cap, far * .91)
            if distance >= near + .03:
                bands.append((band, distance, near, far))
        return bands

    def _anchors(self, scene, res, origin, robot):
        occ = scene >= 65
        free = (scene >= 0) & (scene < 65)
        cells, angles = [], []
        for dr, dc in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            r0, r1 = max(0, -dr), min(len(scene), len(scene)-dr)
            c0, c1 = max(0, -dc), min(scene.shape[1], scene.shape[1]-dc)
            r, c = np.nonzero(occ[r0:r1, c0:c1] & free[r0+dr:r1+dr, c0+dc:c1+dc])
            cells.append(cells_to_world(r+r0, c+c0, res, origin))
            angles.append(np.full(len(r), math.atan2(dr, dc) + origin[2]))
        xy, angle = np.concatenate(cells), np.concatenate(angles)
        if not len(xy):
            return xy, angle
        self.normals.update(scene, res, origin)
        normal, known = self.normals.normals(xy)
        smooth = np.arctan2(normal[:, 1], normal[:, 0])
        smooth += np.where(np.cos(smooth-angle) < 0, math.pi, 0.)
        angle = np.where(known, smooth, angle)
        patch = bins(xy, PATCH)
        # Pick actual occupied cells near patch centres, including opposite sides of thin walls.
        order = np.argsort(np.linalg.norm(xy - (patch+.5)*PATCH, axis=1), kind="stable")
        _, first = np.unique(np.c_[patch, octant(angle)][order], axis=0, return_index=True)
        ids = order[first]
        if len(ids) <= MAX_SURFACES:
            return xy[ids], angle[ids]
        # Stratify before the cap. Dense nearby shelving must not consume the entire candidate list.
        groups = {}
        for i, key in zip(ids, bins(xy[ids], REGION).tolist()):
            groups.setdefault(tuple(key), []).append(i)
        regions = sorted(groups, key=lambda k: math.dist((np.asarray(k)+.5)*REGION, robot))
        closest = ids[np.argsort(np.linalg.norm(xy[ids]-robot, axis=1), kind="stable")[:16]]
        picks = dict.fromkeys(closest)
        for level in range(MAX_SURFACES):
            for key in regions:
                items = groups[key]
                if level < len(items):
                    picks[items[(self.round*7 + level) % len(items)]] = None
                if len(picks) == MAX_SURFACES:
                    ids = list(picks)
                    return xy[ids], angle[ids]
        return xy[ids], angle[ids]

    def _evidence(self, xy, normal, band, far):
        px, py = bins(xy, PATCH)
        side = int(octant(normal))
        # Adjacent octants need a closer measured hit to satisfy the same apparent edge.
        return any(self.seen.get((px, py, (side+shift) % 8, band), math.inf)
                   <= far * math.cos(shift * OCTANT) for shift in (0, -1, 1))

    @staticmethod
    def _clear_sight(scene, res, origin, xy, target):
        # Step between the centres, keeping the final contacted cell as the sole opaque endpoint.
        steps = 1 + math.ceil(2. * np.max(np.linalg.norm(target-xy, axis=1)) / res)
        rays = xy[:, None, :] + (target-xy)[:, None, :]*np.linspace(0., 1., steps)[None, :, None]
        r, c = indices(rays.reshape(-1, 2), res, origin)
        values = scene[r, c].reshape(len(xy), steps)
        er, ec = indices(target, res, origin)
        endpoint = (r.reshape(values.shape) == er[:, None]) & (c.reshape(values.shape) == ec[:, None])
        return (((values >= 0) & (values < 65)) | endpoint).all(axis=1)

    def rank(self, node, grid, res, origin, robot, yaw, remaining):
        """One inflated route field, capped anchors and six aimed poses per anchor."""
        self.stats = {'reject': {}, 'examples': {}, 'anchors': 0, 'eligible_poses': 0}
        counts, examples = self.stats['reject'], self.stats['examples']

        def reject(reason, mask, targets):
            n = int(np.count_nonzero(mask))
            if n:
                counts[reason] = counts.get(reason, 0) + n
                examples.setdefault(reason, tuple(map(float, targets[np.flatnonzero(mask)[0]])))

        bands = self.bands(node)
        if not bands or grid.size > MAX_GRID_CELLS or res < MIN_RES or res > .25:
            self.stats['fallback'] = 'calibration_or_map_budget'
            return []
        scene = node.raised.augment(grid, res, origin, key=node.map_version) if node.raised is not None else grid
        row, col = world_to_cell(robot, res, origin)
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            self.stats['fallback'] = 'outside_map'
            return []
        # Limit route and ray work even on a mostly unknown, dynamically expanding map.
        radius = min(176, math.ceil((MAX_LEG_S * node.travel_speed + 2.) / res))
        r0, c0 = max(0, row-radius), max(0, col-radius)
        crop = scene[r0:row+radius+1, c0:col+radius+1]
        corner = cells_to_world(r0-.5, c0-.5, res, origin)[0]
        local = (*corner, origin[2])
        reachable = safe_grid(crop, res, robot, local, clearance=max(.32, node.scan_clearance))
        rr, cc = np.nonzero(reachable)
        if len(rr):
            route_xy = cells_to_world(rr, cc, res, local)
            reachable[rr, cc] &= node._goal_mask(route_xy, grid, res, origin, max(.32, node.scan_clearance),
                                                 max(.32, node.virtual_clearance), soft=True)
        if not reachable[row-r0, col-c0]:
            self.stats['fallback'] = 'start_outside_safe_component'
            return []
        field = geodesic_field(reachable, res, local, robot)
        targets, normals = self._anchors(crop, res, local, robot)
        self.stats['anchors'] = len(targets)
        regions = Counter(v.region for v, _ in self.attempts)
        now = node.now()
        if not len(targets):
            return []
        # The baseline planner also retires strike-exhausted surface cells.
        exhausted = np.array([tuple(key) in node.view_exhausted
                              for key in bins(targets, node.visibility.cell_size)])
        reject('strikes', exhausted, targets)
        novel = node.observed_novel_mask(targets)
        views = []
        for band, distance, near, far in bands:
            seen = np.array([self._evidence(t, n, band, far) for t, n in zip(targets, normals)])
            reject('camera_seen', seen, targets)
            ids = np.flatnonzero(~(seen | exhausted))
            for offset in (0., -.34, .34):
                proposed = targets[ids] + (distance-CAM_BACK)*np.column_stack(
                    (np.cos(normals[ids]+offset), np.sin(normals[ids]+offset)))
                r, c = indices(proposed, res, local)
                inside = (r >= 0) & (r < crop.shape[0]) & (c >= 0) & (c < crop.shape[1])
                paths = np.full(len(ids), np.inf)
                paths[inside] = field[r[inside], c[inside]]
                reject('unreachable_or_masked', ~np.isfinite(paths), targets[ids])
                valid = np.flatnonzero(np.isfinite(paths))
                if not len(valid):
                    continue
                pts = cells_to_world(r[valid], c[valid], res, local)
                ts, ns = targets[ids[valid]], normals[ids[valid]]
                ds = np.linalg.norm(ts-pts, axis=1) + CAM_BACK
                headings = np.arctan2(ts[:, 1]-pts[:, 1], ts[:, 0]-pts[:, 0])
                readable = (ds >= near) & (ds <= far * np.cos(headings+math.pi-ns))
                reject('framing', ~readable, ts)
                los = self._clear_sight(crop, res, local, pts, ts)
                reject('occluded', readable & ~los, ts)
                delta = pts-robot
                travel_yaw = np.arctan2(delta[:, 1], delta[:, 0])
                turns = np.where(paths[valid] < .15, abs(wrap(headings-yaw)),
                                 abs(wrap(travel_yaw-yaw)) + abs(wrap(headings-travel_yaw)))
                cost = 1.20*paths[valid]/max(.03, node.travel_speed) + turns/max(.1, node.max_w) + DWELL_S + 1.
                intime = cost <= min(MAX_LEG_S, remaining-RESERVE_S)
                reject('time_budget', readable & los & ~intime, ts)
                for j in np.flatnonzero(readable & los & intime):
                    t, p = tuple(map(float, ts[j])), tuple(map(float, pts[j]))
                    region = tuple(bins(ts[j], REGION).tolist())
                    # Cooldown is per face and framing band. Re-open an unobserved face
                    # from a different position first; an arrival alone never marks it seen.
                    blocked = any(v.band == band and math.dist(v.target, t) < .65
                                  and abs(wrap(v.normal-ns[j])) < .82
                                  and now-at < (100. if math.dist(v.xy, p) < .32 else 24.)
                                  for v, at in self.attempts)
                    if blocked:
                        counts['retry_cooldown'] = counts.get('retry_cooldown', 0) + 1
                        examples.setdefault('retry_cooldown', t)
                        continue
                    # Prefer unserved regions, then cover them cost-effectively. Slightly
                    # prefer completely unseen targets but keep revisits for small prints.
                    gain = (1.35 if novel[ids[valid[j]]] else 1.) * (1.12 if band == 0 else 1.)
                    score = gain / ((1. + regions[region])**1.6 * (7. + cost[j]))
                    views.append(View(p, float(headings[j]), t, float(ns[j]), band, region,
                                      float(paths[valid[j]]), float(cost[j]), float(score)))
        self.stats['eligible_poses'] = len(views)
        # Give the tier filter alternatives in different areas and on different faces.
        ranked, keys = [], set()
        for view in sorted(views, key=lambda v: (-v.score, v.seconds, v.target, v.xy)):
            key = (*bins(np.array(view.target), PATCH), int(octant(view.normal)), view.band)
            if key not in keys:
                ranked.append(view)
                keys.add(key)
            if len(ranked) == self.shortlist_size:
                break
        return ranked


class InterleavedRoute(SurfaceRoute):
    """Share time with exploration and value the readable area inside the whole camera frame."""

    shortlist_size = 36

    def __init__(self):
        super().__init__()
        self.first_opportunity = None
        self.predicted_service_s = 0.
        self.has_frontier = True

    def due(self, now, remaining, missing, has_frontier):
        self.has_frontier = has_frontier
        if self.first_opportunity is None:
            self.first_opportunity = now
        exploring = now - self.first_opportunity
        if (missing <= 0 or remaining <= RESERVE_S + DWELL_S or now < self.next_plan
                or (has_frontier and (exploring < 25. or self.predicted_service_s > .27 * exploring))):
            return False
        self.next_plan = now + 4.
        self.round += 1
        return True

    def dispatch(self, view, now):
        super().dispatch(view, now)
        self.predicted_service_s += view.seconds
        self.next_plan = now + max(16., 2. * view.seconds) if self.has_frontier else now + 10.

    def rank(self, node, grid, res, origin, robot, yaw, remaining):
        proposals = super().rank(node, grid, res, origin, robot, yaw, remaining)
        if not proposals:
            return []
        # Use raised returns as occluders, and the LiDAR map for support surfaces.
        scene = node.raised.augment(grid, res, origin, key=node.map_version) if node.raised is not None else grid
        bands = self.bands(node)
        rays = VisibilityPlanner(max_range=min(3., max(far for _, _, _, far in bands)))
        half_fov = math.atan2(node.camera_k[0, 2] - 6., node.camera_k[0, 0]) * .90
        offsets = np.linspace(-half_fov, half_fov, 31)
        ranked = []
        for view in proposals:
            if self.has_frontier and view.seconds > 26.:
                continue
            centre = np.array(view.xy) - CAM_BACK * np.array([math.cos(view.yaw), math.sin(view.yaw)])
            rays.angles = view.yaw + offsets
            angles, hits = rays.surfaces(scene, res, origin, centre)
            if not len(hits):
                continue
            row, col = indices(hits, res, origin)
            supported = grid[row, col] >= 65
            hits, angles = hits[supported], angles[supported]
            if not len(hits):
                continue
            n, known = self.normals.normals(hits)
            directions = np.column_stack((np.cos(angles), np.sin(angles)))
            incidence = np.where(known, np.abs((n * directions).sum(axis=1)), .70)
            ranges = np.linalg.norm(hits - centre, axis=1)
            fresh = set()
            for band, _, near, far in bands:
                min_cos = max(.55, float(getattr(getattr(node, 'incidence', None), 'cos_min', 0.0)))
                good = np.flatnonzero((ranges >= near) & (ranges <= far * incidence) & (incidence >= min_cos))
                for i in good:
                    if not self._evidence(hits[i], angles[i] + math.pi, band, far):
                        fresh.add((*bins(hits[i], PATCH), band))
            if fresh:
                # A nearer endpoint with several fresh patches can serve a whole face in one stop.
                score = view.score * math.sqrt(len(fresh))
                ranked.append(replace(view, score=score))
        self.stats.update(camera_shortlist=len(proposals), readable_shortlist=len(ranked))
        return sorted(ranked, key=lambda v: (-v.score, v.seconds, v.target, v.xy))[:12]
