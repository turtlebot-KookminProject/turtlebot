"""Bounded face inspection from current LiDAR, global costs and camera calibration."""
import math
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from camera_framing import CAM_BACK, CAM_Z, GOAL_MARGIN
from corner_probe import Probe, _distances, _path, cell, interior, world
from corner_route import CornerRoute, MAX_LEG, RESERVE, seconds
from surface_route import View


MAX_PATH = 3.5
SENSE_RADIUS = 6.
TRANSIT_CLEARANCE = .22
SNAP_RADIUS = .45
QUEUE_CAP = 32
QUEUE_AGE = 120.
DWELL_CAP = 2.4
SHORTLIST = 12
RANGES = (.53, .79, 1.08, 1.32)
ANGLES = (0, -32, 32)


def camera_model(node):
    k, w, h = node.camera_k, node.camera_width_px, node.camera_height_px
    if k is None or not w or not h:
        return None
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    if all(map(math.isfinite, (fx, fy, cx, cy))) and min(fx, fy) > 0 and 6 < cx < w-6 and 6 < cy < h-6:
        return (fx, fy, cx, cy, w, h)
    return None


def framed(model, optical, incidence, offset=0., margin=GOAL_MARGIN):
    """Level camera; both a 25 cm square in-frame and a 5 cm edge >=22 pixels."""
    if model is None or not .4 <= incidence <= 1.000001:
        return False
    fx, fy, cx, cy, w, h = model
    # Allow depth variation across a slanted square and positioning tolerance.
    near = optical - margin - .125 * math.sqrt(max(0., 1.-incidence**2))
    far = optical + margin + .025
    if near <= .2 or far > 1.6:
        return False
    return (min(fx*incidence, fy)*.05/far >= 22.
            and fy*.125/near + 6 <= min(cy, h-cy)
            and fx*(abs(offset)+.125)/near + 6 <= min(cx, w-cx))


def tier_clear(node, robot, goals):
    """Hard geometric stage of Tiers.safe_hops, without changing tier scheduling."""
    allowed = np.ones(len(goals), bool)
    tiers = node.tiers
    if not len(goals) or tiers is None or not tiers.clearance or (tiers.tier != 1 and not tiers.all_tiers):
        return allowed
    layer = node.raised
    if layer is None:
        return ~allowed
    radius = tiers.clearance + layer.cell/math.sqrt(2)
    delta = np.asarray(tiers._obstacles(layer), float).reshape(-1, 2) - robot
    if not np.isfinite(delta).all() or not math.isfinite(radius):
        return ~allowed
    vectors = np.asarray(goals, float) - robot
    reach = np.linalg.norm(vectors, axis=1).max() + radius
    delta = delta[(np.abs(delta) <= reach).all(axis=1)]
    for i, v in enumerate(vectors):
        vv = v @ v
        t = np.clip((delta @ v) / vv, 0., 1.) if vv else np.zeros(len(delta))
        gaps = delta - t[:, None]*v
        allowed[i] = not np.any(np.einsum('ij,ij->i', gaps, gaps) <= radius**2)
    return allowed


def path_tier_clear(node, paths):
    """Check BFS path samples against active raised obstacles, allowing outward departure from adjacent obstacles."""
    allowed = np.ones(len(paths), bool)
    tiers = node.tiers
    if not len(paths) or tiers is None or not tiers.clearance or (tiers.tier != 1 and not tiers.all_tiers):
        return allowed
    layer = node.raised
    if layer is None:
        return ~allowed
    radius = tiers.clearance + layer.cell/math.sqrt(2)
    obs = np.asarray(tiers._obstacles(layer), float).reshape(-1, 2)
    if not np.isfinite(obs).all() or not math.isfinite(radius):
        return ~allowed
    if not len(obs):
        return allowed
    bound = max(radius, 0.12) + 1e-9
    for i, path in enumerate(paths):
        pts = np.asarray(path, float).reshape(-1, 2)
        if not len(pts) or not np.isfinite(pts).all():
            allowed[i] = False
            continue
        lo = pts.min(axis=0) - bound
        hi = pts.max(axis=0) + bound
        near = obs[(obs[:, 0] >= lo[0]) & (obs[:, 0] <= hi[0])
                   & (obs[:, 1] >= lo[1]) & (obs[:, 1] <= hi[1])]
        if not len(near):
            continue
        dists = np.linalg.norm(pts[:, None, :] - near[None, :, :], axis=2)
        d0 = dists[0]
        if np.any(d0 <= 0.12 + 1e-9) or np.any(dists[-1] <= radius):
            allowed[i] = False
            continue
        if len(pts) <= 2:
            continue
        far = d0 > radius
        if np.any(far) and np.any(dists[1:, far] <= radius):
            allowed[i] = False
            continue
        for j in np.flatnonzero(~far):
            cleared = False
            for s in range(1, len(pts) - 1):
                ds = dists[s, j]
                if ds > radius:
                    cleared = True
                elif cleared or ds <= dists[s - 1, j] + 0.015:
                    allowed[i] = False
                    break
            if not allowed[i]:
                break
    return allowed


def _confirmed_map_points(node):
    """Collect 2D map coordinates of confirmed markers for face skip and box deprioritization."""
    pts = []
    tracks = getattr(node, 'tracks', None) or {}
    est_fn = getattr(node, 'point_estimate', None)
    tf_fn = getattr(node, 'tf_point', None)
    for tr in tracks.values():
        if not isinstance(tr, dict) or not tr.get('confirmed'):
            continue
        try:
            if est_fn is not None:
                p = est_fn(tr)
            else:
                raw_pts = tr.get('quality_points') or tr.get('points')
                if not raw_pts:
                    continue
                p = np.median(np.asarray(list(raw_pts), float), axis=0)
            mapped = tf_fn(p) if tf_fn is not None else p
            xy = np.asarray(mapped, float)[:2]
            if np.isfinite(xy).all():
                pts.append(tuple(map(float, xy)))
        except Exception:
            continue
    return pts


@dataclass
class Face:
    target: tuple
    center: tuple
    normal: float
    first: float
    last: float


def crop_at(grid, start, radius):
    lo = np.maximum(0, start-radius)
    hi = np.minimum(grid.shape, start+radius+1)
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    return grid[region], lo, region


def outlines(raw, lo, res, origin, robot, *, sense_radius=SENSE_RADIUS, max_objects=12):
    n, labels, stats, _ = cv2.connectedComponentsWithStats((raw >= 65).astype('uint8'), connectivity=4)
    eligible = []
    for label in range(1, n):
        x, y, w, h, area = stats[label]
        if area < 6 or min(w,h)*res < .12 or max(w,h)*res > 1.85:
            continue
        if min(x,y) == 0 or x+w == raw.shape[1] or y+h == raw.shape[0]:
            continue
        center = tuple(world(lo + [y+(h-1)/2, x+(w-1)/2], res, origin))
        dist = math.dist(robot, center)
        if dist <= sense_radius:
            is_box = area >= 12 and min(w, h) * res >= .20 and max(w, h) * res >= .25
            eligible.append((not is_box, dist, label, center))
    faces = []
    for _, _, label, center in sorted(eligible)[:max_objects]:
        x, y, w, h, _ = stats[label]
        blob = (labels[y:y+h, x:x+w] == label).astype('uint8')
        contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        if (min(cv2.minAreaRect(contour)[1])+1)*res < .12:
            continue
        poly = cv2.approxPolyDP(contour, max(1., .045/res), True)[:, 0, :]
        points = world(poly[:, ::-1] + lo + [y,x], res, origin)
        # Open/U-shaped and concave boundaries retain measured edges, never a fitted box.
        for a,b in zip(points, np.roll(points, -1, axis=0)):
            tangent = b-a
            length = np.linalg.norm(tangent)
            if length < .14:
                continue
            angle = math.atan2(tangent[1], tangent[0]) + math.pi/2
            for frac in ((.28, .72) if length > .65 else (.5,)):
                target = tuple(a + frac*tangent)
                for normal in (angle, angle+math.pi):
                    # A concave contour can have occupied space on either side.
                    unit = np.array([math.cos(normal), math.sin(normal)])
                    test = cell(np.asarray(target) + unit*max(.11, 2.1*res), res, origin)-lo
                    if np.all(test>=0) and np.all(test<raw.shape) and 0 <= raw[tuple(test)] < 25:
                        faces.append((target, center, math.remainder(normal, 2*math.pi), label))
    return labels, faces, {label:center for _, _, label, center in eligible}


def first_hit(grid, go, target):
    """First non-free sample towards the measured face, including unknown."""
    if np.any(go < 0) or np.any(target < 0) or np.any(go >= grid.shape) or np.any(target >= grid.shape):
        return None
    r,c = map(int,go)
    tr,tc = map(int,target)
    dr,dc = abs(tr-r),abs(tc-c)
    sr,sc = int(np.sign(tr-r)),int(np.sign(tc-c))
    nr = nc = 1
    while True:
        if not 0 <= grid[r,c] < 25:
            return np.array([r,c])
        if (r,c)==(tr,tc):
            return None
        cross_r,cross_c = nr*dc,nc*dr
        if cross_r==cross_c:
            # A ray crossing a grid vertex has to clear both adjacent cells.
            if not (0 <= grid[r+sr,c] < 25 and 0 <= grid[r,c+sc] < 25):
                return None
        if cross_r<=cross_c:
            r += sr
            nr += 2
        if cross_c<=cross_r:
            c += sc
            nc += 2


def _snap_cell(mask, origin_rc, res, max_m):
    """Return the closest True cell in `mask` within `max_m` of `origin_rc`, or None."""
    cells = np.argwhere(mask)
    if not len(cells):
        return None
    dists_m = np.linalg.norm(cells - np.array(origin_rc), axis=1) * res
    best_i = int(np.argmin(dists_m))
    if dists_m[best_i] <= max_m:
        return (int(cells[best_i, 0]), int(cells[best_i, 1]))
    return None


class OutlineInspection(CornerRoute):
    def __init__(self, radius, *, max_goals=3, cooldown_s=30., max_path=MAX_PATH, sense_radius=SENSE_RADIUS,
                 frontier_cooldown_s=0.0, frontier_max_path=0.0, frontier_max_goals=0,
                 defer_while_frontiers=False, dwell_cap_s=DWELL_CAP, phase2_cooldown_s=0.0,
                 tail_interleave=False):
        super().__init__(radius, max_goals=max_goals, cooldown_s=cooldown_s)
        self.max_path = float(max_path)
        self.sense_radius = float(sense_radius)
        self.frontier_cooldown_s = max(0.0, float(frontier_cooldown_s))
        self.frontier_max_path = max(0.0, float(frontier_max_path))
        self.frontier_max_goals = max(0, int(frontier_max_goals))
        self.defer_while_frontiers = bool(defer_while_frontiers)
        self.phase2_cooldown_s = max(0.0, float(phase2_cooldown_s))
        self.tail_interleave = bool(tail_interleave)
        self.dwell_cap_s = float(dwell_cap_s)
        if not math.isfinite(self.dwell_cap_s) or self.dwell_cap_s < 0.0:
            raise ValueError("dwell_cap_s must be finite and nonnegative")
        self._has_frontier = False
        self._last_dispatch_t = -math.inf
        self.queue = []
        self.directions = []
        self.frame_model = None
        self.until = self.prior_hold = -math.inf

    def due(self, now, remaining, missing, has_frontier):
        self._has_frontier = bool(has_frontier)
        if has_frontier:
            if self.defer_while_frontiers and not (self.tail_interleave and missing == 1):
                return False
            if self.frontier_max_goals > 0 and len(self.attempted) >= self.frontier_max_goals:
                return False
            if self.frontier_cooldown_s > 0 and (now - self._last_dispatch_t) < self.frontier_cooldown_s:
                return False
        elif self.phase2_cooldown_s > 0 and (now - self._last_dispatch_t) < self.phase2_cooldown_s:
            return False
        elif self.defer_while_frontiers:
            if self.active or missing <= 0 or remaining <= RESERVE + 8. or now < self.next_plan:
                return False
            self.next_plan = now + 5.
            return True
        return super().due(now, remaining, missing, has_frontier)

    def _refresh(self, faces, now):
        # Persist sides (each represents 12 candidate placements), never cached paths.
        # Old coordinates can only be used after matching a presently supported side.
        self.queue = [f for f in self.queue if 0 <= now-f.last <= QUEUE_AGE]
        live = []
        for target, center, normal, label in faces:
            matched = next((f for f in self.queue if math.dist(target, f.target) < .115
                            and math.dist(center, f.center) < .26 and math.cos(normal-f.normal) > .93), None)
            if matched is None:
                matched = Face(target, center, normal, now, now)
                self.queue.append(matched)
            else:
                matched.target, matched.center, matched.normal, matched.last = target, center, normal, now
            if not any(f is matched for f, _ in live):
                live.append((matched, label))
        # Prioritize repeatedly observed sides, then fresh sides. Prefer nearby on ties.
        self.queue.sort(key=lambda f: (f.last, f.last-f.first), reverse=True)
        del self.queue[QUEUE_CAP:]
        kept = {id(f) for f in self.queue}
        return [(f, label) for f, label in live if id(f) in kept]

    def _transit_clearance(self):
        return min(self.clearance, TRANSIT_CLEARANCE)

    def _start_tolerance(self, res):
        return SNAP_RADIUS + 1.5 * res

    def _masks(self, node, grid, res, origin, diag=None):
        transit_clearance = self._transit_clearance()
        if transit_clearance >= self.clearance:
            safe = self._live_mask(node, grid, res, origin, diag)
            return safe, safe
        if type(self)._live_mask is CornerRoute._live_mask and '_live_mask' not in self.__dict__:
            masks = self._live_masks(node, grid, res, origin, (self.clearance, transit_clearance), diag)
            return (None, None) if masks is None else tuple(masks)
        safe = self._live_mask(node, grid, res, origin, diag)
        if safe is None:
            return None, None
        transit = self._live_mask(node, grid, res, origin, clearance=transit_clearance)
        return safe, transit

    def _snap_start(self, traversable, safe_ws, walk_free, start_local, res):
        """Snap an obstructed start cell within 0.45 m onto traversable, or fallback free cells to seed BFS."""
        if traversable[start_local]:
            return start_local, False
        snapped = _snap_cell(traversable, start_local, res, SNAP_RADIUS)
        if snapped is not None:
            return snapped, snapped != start_local
        adj = (cv2.dilate(traversable.astype('uint8'),
                          cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(bool)
               if traversable.any() else traversable)
        safe_free = safe_ws & walk_free
        for cand_mask in (safe_free & adj, walk_free & adj, safe_free, walk_free):
            snapped = _snap_cell(cand_mask, start_local, res, SNAP_RADIUS)
            if snapped is not None:
                traversable[snapped] = True
                return snapped, snapped != start_local
        return start_local, False

    def rank(self, node, grid, res, origin, robot, yaw, remaining):
        self.plans = {}
        self.ranked_map = node.map_msg
        counts = Counter()
        diag = dict(counts=counts, pose=[*map(float,robot),float(yaw)])
        self.stats = dict(survey_mode='outline_inspection', corner_diag=diag)
        safe, transit_safe = self._masks(node, grid, res, origin, diag)
        self.frame_model = camera_model(node)
        if safe is None or transit_safe is None or self.frame_model is None or not .025 <= res <= .15:
            return []
        robot = np.asarray(robot, float)
        start = cell(robot,res,origin)
        if np.any(start<0) or np.any(start>=grid.shape):
            return []
        raw, lo, region = crop_at(grid, start, math.ceil((self.sense_radius+1.)/res))
        if self.sense_radius == SENSE_RADIUS:
            labels, faces, centers = outlines(raw,lo,res,origin,robot)
        else:
            labels, faces, centers = outlines(raw,lo,res,origin,robot,sense_radius=self.sense_radius)
        now = node.now()
        live = self._refresh(faces,now)
        # If a map update splits a polygon edge and its midpoint shifts, keep a
        # queued face only when three old tangent samples still hit the same live
        # compact component, near its previous center. Reprice every endpoint.
        fresh = {id(f) for f, _ in live}
        for face in self.queue:
            if id(face) in fresh:
                continue
            tangent = np.array([-math.sin(face.normal), math.cos(face.normal)])
            section = cell(np.asarray(face.target)+np.array([[-.07],[0.],[.07]])*tangent,res,origin)-lo
            if np.any(section < 0) or np.any(section >= raw.shape):
                continue
            ids = labels[tuple(section.T)]
            label = int(ids[0])
            if label in centers and np.all(ids==label) and math.dist(centers[label],face.center)<.26:
                live.append((face,label))
                counts['retained_sides_revalidated'] += 1
        box_labels = {}
        for _, label in live:
            if label not in box_labels:
                ys, xs = np.nonzero(labels == label)
                if len(ys) >= 12:
                    bw, bh = (int(xs.max() - xs.min()) + 1) * res, (int(ys.max() - ys.min()) + 1) * res
                    box_labels[label] = min(bw, bh) >= .20 and max(bw, bh) >= .25
                else:
                    box_labels[label] = False
        ef_fn = getattr(node, '_active_end_filter', None)
        end_filter = ef_fn() if callable(ef_fn) else getattr(node, 'end_filter', None)
        end_soft_w = float(getattr(node, 'end_strip_soft_weight', 0.0))
        end_in_bounds = {}
        if end_filter is not None and live:
            keep_ends = end_filter.allowed([f.center for f, _ in live], grid, res, origin, getattr(node, 'map_version', None))
            if end_soft_w > 0.0:
                for (face, _), ok in zip(live, keep_ends):
                    end_in_bounds[id(face)] = bool(ok)
            else:
                keep_mask = np.asarray(
                    [box_labels.get(lbl, False) or bool(ok) for (_, lbl), ok in zip(live, keep_ends)],
                    dtype=bool,
                )
                if np.any(keep_mask):
                    dropped_ends = int((~keep_mask).sum())
                    if dropped_ends:
                        counts['end_strip_filtered'] += dropped_ends
                        live = [pair for pair, ok in zip(live, keep_mask) if ok]
        counts.update(current_sides=len(live), queued_sides=len(self.queue))
        if not live:
            return []
        eff_max_path = (
            min(self.max_path, self.frontier_max_path)
            if (self._has_frontier and self.frontier_max_path > 0)
            else self.max_path
        )
        walk, wlo, ws = crop_at(grid,start, math.ceil((eff_max_path+.6)/res))
        walk_free = (walk>=0)&(walk<25)
        dist_walk = cv2.distanceTransform(np.pad(walk_free.astype('uint8'), 1),
                                          cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * res
        transit_clearance = self._transit_clearance()
        transit_foot = dist_walk >= transit_clearance + 1.5 * res
        strict_foot = dist_walk >= self.clearance + 1.5 * res if transit_clearance < self.clearance else transit_foot
        traversable = transit_safe[ws] & transit_foot
        strict_end = safe[ws] & strict_foot
        steps = int(eff_max_path/res)
        start_local = tuple(start-wlo)
        start_local, snapped = self._snap_start(traversable, safe[ws], walk_free, start_local, res)
        if snapped:
            counts['start_snapped'] += 1
        d = _distances(traversable,start_local,steps)
        if d.max() < 1:
            counts['no_safe_travel'] += 1
            return []
        leg_limit = MAX_LEG if eff_max_path <= MAX_PATH else max(MAX_LEG, 1.2 * eff_max_path / max(.05, node.travel_speed) + 12.)
        confirmed_pts = _confirmed_map_points(node)
        skip_mode = getattr(node, 'outline_skip_inspected_structures', 'all')
        inspected_centres = []
        if skip_mode != 'none':
            for c in (getattr(node, 'inspected_structures', None) or ()):
                try:
                    xy_c = np.asarray(c, float)
                    if xy_c.ndim == 1 and xy_c.size >= 2 and np.isfinite(xy_c[:2]).all():
                        if skip_mode == 'confirmed' and not any(math.dist(xy_c[:2], cp) < 0.85 for cp in confirmed_pts):
                            continue
                        inspected_centres.append(xy_c[:2])
                except (TypeError, ValueError):
                    continue
        options = []
        for face,label in live:
            if inspected_centres and any(math.dist(face.center, ic) < .70 for ic in inspected_centres):
                counts['inspected_structure_skipped'] += 1
                continue
            target = np.asarray(face.target)
            target_rc = cell(target,res,origin)-lo
            # The approximation's anchor must actually lie on this measured component.
            r,c = target_rc
            ring = labels[max(0,r-1):r+2,max(0,c-1):c+2]
            support = np.argwhere(ring==label) + [max(0,r-1),max(0,c-1)]
            if not len(support):
                continue
            target_rc = min(support,key=lambda p: np.linalg.norm(p-target_rc))
            target = world(target_rc+lo,res,origin)
            for angle in ANGLES:
                direction = face.normal + math.radians(angle)
                unit = np.array([math.cos(direction), math.sin(direction)])
                for band,dist in enumerate(RANGES):
                    counts['placements'] += 1
                    end = cell(target + dist*unit,res,origin)
                    go = end-wlo
                    if np.any(go<0) or np.any(go>=d.shape) or d[tuple(go)] <= 0:
                        counts['unreachable'] += 1
                        continue
                    if not strict_end[tuple(go)]:
                        counts['endpoint_clearance'] += 1
                        continue
                    xy = world(end,res,origin)
                    delta = xy-target
                    normal = math.atan2(delta[1],delta[0])
                    stand = np.linalg.norm(delta)
                    if not framed(self.frame_model,stand+CAM_BACK,math.cos(normal-face.normal)):
                        counts['framing'] += 1
                        continue
                    hit = first_hit(raw,end-lo,target_rc)
                    if hit is None or labels[tuple(hit)]!=label or np.linalg.norm(hit-target_rc)*res > .09:
                        counts['occluded'] += 1
                        continue
                    if not np.array_equal(first_hit(raw,end-lo,hit),hit):
                        counts['occluded'] += 1
                        continue
                    actual = tuple(world(hit+lo,res,origin))
                    gap = np.linalg.norm(xy-actual)
                    normal = math.atan2(xy[1]-actual[1],xy[0]-actual[0])
                    if not framed(self.frame_model,gap+CAM_BACK,math.cos(normal-face.normal)):
                        continue
                    if any(math.dist(actual,t)<.28 and math.cos(normal-a)>.78 for t,a in self.directions):
                        counts['tried_direction'] += 1
                        continue
                    if any(math.dist(actual, cp) < .35 for cp in confirmed_pts):
                        counts['confirmed_marker_face'] += 1
                        continue
                    if getattr(node, 'outline_skip_seen_visibility', False):
                        face_novel = getattr(node, '_face_novel', None)
                        if callable(face_novel) and getattr(node, 'face_bins', 0) > 0:
                            if not bool(face_novel(np.asarray([actual], float), (float(xy[0]), float(xy[1])))[0]):
                                counts['visibility_already_seen'] += 1
                                continue
                    intended_yaw = math.remainder(normal+math.pi, 2*math.pi)
                    path_m = float(d[tuple(go)]*res)
                    seconds_needed = (1.2*path_m/max(.03,node.travel_speed) +
                                      abs(math.remainder(intended_yaw-yaw,2*math.pi))/max(.1,node.max_w)+2.+self.dwell_cap_s)
                    if seconds_needed > leg_limit or seconds_needed+6.+RESERVE > remaining:
                        counts['time'] += 1
                        continue
                    side = round((intended_yaw+math.pi)/(math.pi/4))%8
                    tile = tuple(np.floor(np.asarray(actual)/.15).astype(int))
                    recalled = face.first < now-2.
                    box_bonus = 2.5 if box_labels.get(label, False) else 0.
                    confirmed_box_pen = 2.5 if any(math.dist(face.center, cp) < .75 for cp in confirmed_pts) else 0.
                    end_strip_pen = (0.0 if (box_labels.get(label, False) or end_in_bounds.get(id(face), True))
                                     else max(0.0, 1.0 - end_soft_w) * 1.2)
                    # Reward a new physical side and repeat availability after ordinary travel.
                    from_side = math.atan2(robot[1]-actual[1],robot[0]-actual[0])
                    score = (1.-math.cos(normal-from_side) + .85*recalled + box_bonus - confirmed_box_pen - end_strip_pen
                             - .16*path_m - .25*abs(gap-.79) - 1.5*((*tile,side) in self.seen))
                    if confirmed_box_pen > 0. and score <= 0.:
                        counts['confirmed_box_low_score'] += 1
                        continue
                    options.append((float(score),tuple(xy),actual,face,normal,band,tuple(go),path_m,seconds_needed))
        if options:
            policy_ok = np.asarray(self._travel_allowed(node, [p[1] for p in options], grid, res, origin), bool)
            dropped_policy = int((~policy_ok).sum())
            if dropped_policy:
                counts['policy_filtered'] += dropped_policy
            options = [p for p, ok in zip(options, policy_ok) if ok]
        opt_paths = [tuple(map(tuple, world(np.array(_path(d, p[6])) + wlo, res, origin))) for p in options]
        allowed = path_tier_clear(node, opt_paths)
        counts.update(before_tier=len(options), tier_removed_generation=int((~allowed).sum()))
        ranked = sorted(((p, path) for p, path, ok in zip(options, opt_paths, allowed) if ok),
                        key=lambda item: -item[0][0])
        # Round-robin physical sides before spending spare slots on different ranges.
        groups = {}
        for item in ranked:
            p = item[0]
            groups.setdefault((p[3].center, round(p[4]/(math.pi/4))%8), []).append(item)
        views = []
        while groups and len(views)<SHORTLIST:
            for key,group in list(groups.items()):
                while group:
                    (score,xy,target,face,normal,band,go,length,eta), path = group.pop(0)
                    if any(math.dist(xy,v.xy)<.23 for v in views):
                        continue
                    heading = math.remainder(normal+math.pi,2*math.pi)
                    view = View(xy,heading,target,face.normal,band,face.center,length,eta,score)
                    self.plans[xy] = Probe(xy,target,face.center,heading,path,length,False,score)
                    views.append(view)
                    counts['recalled_views'] += int(face.first < now-2.)
                    break
                if not group:
                    del groups[key]
                if len(views)>=SHORTLIST:
                    break
        return views

    def _policy_mask(self,node,path,grid,res,origin):
        pts = np.asarray(path, float).reshape(-1, 2)
        if not len(pts):
            return False
        return bool(np.all(self._travel_allowed(node, pts[-1:], grid, res, origin)))

    def _path_valid(self,node,p,rc,grid,res,origin,mask):
        end = tuple(rc[-1])
        if not mask[end] or not (0 <= grid[tuple(rc[0])] < 25):
            return False
        free = (grid >= 0) & (grid < 25)
        dist = cv2.distanceTransform(np.pad(free.astype('uint8'), 1),
                                     cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] * res
        if dist[end] < self.clearance + 1.5 * res:
            return False
        if len(rc) <= 1:
            return True
        tc = self._transit_clearance()
        if tc < self.clearance:
            transit_mask = self._live_mask(node, grid, res, origin, clearance=tc)
            if transit_mask is None:
                return False
        else:
            transit_mask = mask
        tail = tuple(rc[1:].T)
        return bool(np.all(transit_mask[tail]) and np.all(dist[tail] >= tc + 1.5 * res))

    def filter_tiers(self, node, robot, views):
        """Filter shortlisted views by BFS-path raised clearance instead of straight chords."""
        if not views:
            return views
        paths = [self.plans[v.xy].path for v in views if v.xy in self.plans]
        if len(paths) != len(views):
            return [v for v in views if v.xy in self.plans and path_tier_clear(node, [self.plans[v.xy].path])[0]]
        return [v for v, ok in zip(views, path_tier_clear(node, paths)) if ok]

    def valid(self,node,view):
        if not super().valid(node,view):
            return False
        robot = np.asarray(node.robot(),float)
        plan = self.plans.get(view.xy)
        if plan is None or not path_tier_clear(node,[plan.path])[0]:
            return False
        grid,res,origin = node.grid_info()
        go, target = cell([view.xy,view.target],res,origin)
        if node.map_msg is not self.ranked_map:
            raw,lo,_ = crop_at(grid,cell(robot,res,origin),math.ceil((self.sense_radius+1.)/res))
            if self.sense_radius == SENSE_RADIUS:
                labels,_,centers = outlines(raw,lo,res,origin,robot)
            else:
                labels,_,centers = outlines(raw,lo,res,origin,robot,sense_radius=self.sense_radius)
            rc = target-lo
            if np.any(rc<0) or np.any(rc>=raw.shape):
                return False
            center = centers.get(int(labels[tuple(rc)]))
            if center is None or math.dist(center,view.region)>.26:
                return False
        hit = first_hit(grid,go,target)
        return (hit is not None and np.array_equal(hit,target) and grid[tuple(hit)]>=65
                and framed(camera_model(node), math.dist(view.xy,view.target)+CAM_BACK,
                           math.cos(view.yaw+math.pi-view.normal)))

    def dispatch(self,view,now):
        super().dispatch(view,now)
        self._last_dispatch_t = float(now)
        self.directions.append((view.target,view.yaw+math.pi))

    def result(self,node,view,status,cancelled):
        self.waiting = view if status==4 and not cancelled and not node.finished and node.rec is None else None
        self.arrived = node.now()
        self.hits.clear()
        if self.waiting:
            self.until = min(self.arrived+self.dwell_cap_s, node.started+node.limit)
            self.prior_hold = max(node.observe_until,self.arrived+1.4)
            node.observe_until = max(node.observe_until,self.until)
            node.event('outline_dwell_start',goal=view.xy,target=view.target,until=self.until)

    def tick_dwell(self,node):
        if self.waiting and node.now() >= self.until:
            node.event('outline_dwell_end', verified=False, matched_frames=len(self.hits),reason='cap')
            self.waiting = None

    def _expire(self,node):
        self.tick_dwell(node)
        for cache in (self.rgb,self.depth,self.samples):
            for k in list(cache):
                if not 0 <= node.now()-seconds(k) <= 1.:
                    del cache[k]

    def measured(self,node,header,points,camera,yaw,half_fov):
        if camera is None or yaw is None:
            return
        p = np.asarray(points)
        if p.ndim != 2 or p.shape[1] != 3:
            return
        p = p[np.abs(p[:,2]-CAM_Z)<=.075]
        if self.waiting:
            view = self.waiting
            delta = np.asarray(view.target)-camera
            ahead = delta @ [math.cos(yaw), math.sin(yaw)]
            offset = delta @ [-math.sin(yaw), math.cos(yaw)]
            bearing = math.atan2(delta[1],delta[0])
            if not framed(self.frame_model,ahead,math.cos(bearing+math.pi-view.normal),offset,margin=0.):
                return
        super().measured(node,header,p,camera,yaw,half_fov)

    def _match(self,node,k):
        # Two exact registered RGB/depth acquisitions with stationary target support.
        if k in self.rgb:
            for key in self.samples.pop(k,()):
                self.seen[key] = True
            while len(self.seen)>8192:
                self.seen.pop(next(iter(self.seen)))
        if not (self.waiting and self.arrived<seconds(k)<=node.now()<self.until and k in self.rgb and k in self.depth):
            return
        self.hits.add(k[:2])
        if len(self.hits)>=2:
            self.waiting = None
            if node.observe_until == self.until:
                node.observe_until = max(node.now(),self.prior_hold)
            node.event('outline_dwell_end',verified=True,matched_frames=len(self.hits),reason='two_pairs')
