"""Nearby camera viewpoints that should be visited before the next LiDAR frontier.

v13 visits camera-coverage viewpoints only after every LiDAR frontier is gone.
In a large room with glass that never happens inside 600 s, and the walls next
to the start pose stay unchecked once LiDAR has mapped them in the first spin.
This ranks reachable points within `max_path` metres (geodesic, on the same
inflated safe grid the explorer uses) by how much still-unseen floor-reaching
surface the camera would see there, with the same visibility model and
gain/(1 + 0.5 * path) score as osp_tb4.core.VisibilityPlanner.goals.
"""

import math
import numpy as np
from osp_tb4.core import (cells_to_world, effective_goal_clearance, geodesic_field,
                          safe_grid, sample_reachable_cells, world_to_cell)
from scipy import ndimage
try:
    from tsp_planner import segment_clear_of_obstacles
except ImportError:
    from .tsp_planner import segment_clear_of_obstacles


def _split_frontier_cells(cells: np.ndarray, resolution: float, split_span: float, depth: int = 0):
    """PCA-bisect overly wide frontier components (FUEL-style) into localized sub-frontiers."""
    if split_span <= 0.0 or depth >= 2 or len(cells) < 6:
        return [cells]
    pts = cells.astype(np.float64) * resolution
    centered = pts - pts.mean(axis=0)
    _, vecs = np.linalg.eigh(centered.T @ centered)
    proj = centered @ vecs[:, 1]
    if float(proj.max() - proj.min()) <= split_span:
        return [cells]
    med = float(np.median(proj))
    left = cells[proj <= med]
    right = cells[proj > med]
    if len(left) < 3 or len(right) < 3:
        return [cells]
    return (_split_frontier_cells(left, resolution, split_span, depth + 1)
            + _split_frontier_cells(right, resolution, split_span, depth + 1))


def doorway_passage_mask(points, grid, resolution, origin, *, min_depth_m: float = 0.65,
                         min_unknown_cells: int = 15):
    """True for frontier points on a doorway/corridor opening into genuine unknown space,
    False for closed dead-end pinches or shallow shadows backed by occupied walls.

    Pure occupancy-grid geometry (RTF-invariant). Used ONLY as a last-resort Pass-3
    fallback when both strict (`scan_goal_clearance`) and quantized floor (`>= 0.34 m`)
    yield zero frontiers, so the robot is never stranded on a narrow 0.70 m corridor.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))[:, :2]
    out = np.zeros(len(pts), dtype=bool)
    if not len(pts) or resolution <= 0:
        return out
    h, w = grid.shape[:2]
    rows, cols = _points_to_cells(pts, resolution, origin)
    unk = grid < 0
    occ = grid >= 65
    win = max(2, int(round(0.60 / resolution)))
    max_steps = max(4, int(math.ceil(min_depth_m / resolution)))
    enter_steps = max(3, int(math.ceil(0.20 / resolution)))
    dirs = [(math.sin(2.0 * math.pi * k / 16.0), math.cos(2.0 * math.pi * k / 16.0)) for k in range(16)]
    for idx, (r, c) in enumerate(zip(rows, cols)):
        if not (0 <= r < h and 0 <= c < w):
            continue
        r0, r1 = max(0, r - win), min(h, r + win + 1)
        c0, c1 = max(0, c - win), min(w, c + win + 1)
        if int(np.count_nonzero(unk[r0:r1, c0:c1])) < min_unknown_cells:
            continue
        passage_open = False
        for dr, dc in dirs:
            entered = False
            unk_steps = 0
            for s in range(1, max_steps + 1):
                rr = int(round(r + dr * s))
                cc = int(round(c + dc * s))
                if not (0 <= rr < h and 0 <= cc < w):
                    if entered and unk_steps >= 2:
                        passage_open = True
                    break
                if occ[rr, cc]:
                    break
                if unk[rr, cc]:
                    if s <= enter_steps:
                        entered = True
                    if entered:
                        unk_steps += 1
                elif entered:
                    # Crossed back into already-mapped free space, not deep unknown
                    break
            else:
                if entered and unk_steps >= max(4, max_steps - enter_steps):
                    passage_open = True
            if passage_open:
                break
        out[idx] = passage_open
    return out


def through_passage_mask(points, grid, resolution, origin, *,
                         min_depth_m: float = 0.80,
                         min_approach_m: float = 0.45,
                         corridor_half_w_m: float = 0.24,
                         min_unknown_cells: int = 24):
    """Full robot-width swept-rectangle bi-directional corridor test distinguishing
    navigable through-passages (desk aisles and partition doorways opening into genuine
    unknown space) from dead-end pinches, pillar-slit obstructions, 1-cell wall cracks,
    and hollow obstacle interiors (e.g. chairbay/partition shadows).

    Pure occupancy-grid geometry (100% RTF-invariant). A point passes iff along at least
    one of 16 headings `u`:
      1. Full swept-rectangle obstacle clearance: ZERO occupied cell squares (`grid >= 65`,
         accounting for full `resolution x resolution` cell extent via exact SAT axis pad)
         intersect the continuous swept corridor `[-min_approach_m, +min_depth_m] x
         [-corridor_half_w_m, +corridor_half_w_m]`. No pillar or narrow-slit obstacle can
         hide between discrete rails.
      2. Forward (`+u`, `min_depth_m`): center enters unknown within `<= 0.25 m` and stays
         continuously in unknown, and lateral bands across `[-corridor_half_w_m, +corridor_half_w_m]`
         all see genuine unknown ahead.
      3. Backward (`-u`, `min_approach_m`): swept approach stays within map bounds with
         mapped free approach space behind (`>= 0.30 m`).
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))[:, :2]
    out = np.zeros(len(pts), dtype=bool)
    if not len(pts) or resolution <= 0:
        return out
    res = float(resolution)
    h, w = grid.shape[:2]
    dx_w = pts[:, 0] - float(origin[0])
    dy_w = pts[:, 1] - float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    rf_arr = (-sa * dx_w + ca * dy_w) / res
    cf_arr = (ca * dx_w + sa * dy_w) / res
    rows = np.floor(rf_arr).astype(np.intp)
    cols = np.floor(cf_arr).astype(np.intp)

    unk = grid < 0
    occ = grid >= 65
    free = (grid >= 0) & (~occ)
    win = max(2, int(round(0.65 / res)))
    fwd_steps = max(5, int(math.ceil(min_depth_m / res)))
    enter_steps = max(3, int(math.ceil(0.25 / res)))
    bwd_steps = max(3, int(math.ceil(min_approach_m / res)))
    lat_cells = float(corridor_half_w_m) / res
    lat_rails = (-lat_cells, -0.5 * lat_cells, 0.5 * lat_cells, lat_cells)
    min_unk_req = max(4, fwd_steps - enter_steps)
    min_lat_unk = max(2, min_unk_req // 2)
    min_bwd_free = max(3, int(round(0.30 / res)))

    ks = np.arange(16, dtype=np.float64)
    thetas = 2.0 * math.pi * ks / 16.0
    u_r = np.sin(thetas)
    u_c = np.cos(thetas)
    p_r = -u_c
    p_c = u_r
    # Exact half-extent of a resolution x resolution occupied cell square along any rotated axis
    pad_sq = 0.5 * res * (np.abs(u_r) + np.abs(u_c))
    occ_rad = int(math.ceil((max(min_depth_m, min_approach_m) + corridor_half_w_m) / res)) + 2

    for idx in range(len(pts)):
        r = int(rows[idx])
        c = int(cols[idx])
        if not (0 <= r < h and 0 <= c < w) or occ[r, c]:
            continue
        r0, r1 = max(0, r - win), min(h, r + win + 1)
        c0, c1 = max(0, c - win), min(w, c + win + 1)
        if int(np.count_nonzero(unk[r0:r1, c0:c1])) < min_unknown_cells:
            continue

        r_f = float(rf_arr[idx])
        c_f = float(cf_arr[idx])
        rb0, rb1 = max(0, r - occ_rad), min(h, r + occ_rad + 1)
        cb0, cb1 = max(0, c - occ_rad), min(w, c + occ_rad + 1)
        sub_r, sub_c = np.nonzero(occ[rb0:rb1, cb0:cb1])
        if len(sub_r):
            dr_occ = (sub_r + rb0 + 0.5 - r_f) * res
            dc_occ = (sub_c + cb0 + 0.5 - c_f) * res
            along = u_r[:, None] * dr_occ[None, :] + u_c[:, None] * dc_occ[None, :]
            lat = np.abs(p_r[:, None] * dr_occ[None, :] + p_c[:, None] * dc_occ[None, :])
            blocked_occ = (
                (along >= -min_approach_m - pad_sq[:, None])
                & (along <= min_depth_m + pad_sq[:, None])
                & (lat <= corridor_half_w_m + pad_sq[:, None])
            )
            heading_clear_occ = ~np.any(blocked_occ, axis=1)
        else:
            heading_clear_occ = np.ones(16, dtype=bool)

        passed = False
        for k in range(16):
            if not heading_clear_occ[k]:
                continue
            dr = float(u_r[k])
            dc = float(u_c[k])
            pr = float(p_r[k])
            pc = float(p_c[k])

            # 1. Backward approach corridor must remain in-bounds with mapped free space
            bwd_ok = True
            bwd_free = 0
            for s in range(1, bwd_steps + 1):
                cr = r_f - dr * s
                cc = c_f - dc * s
                rr = int(math.floor(cr))
                ccc = int(math.floor(cc))
                if not (0 <= rr < h and 0 <= ccc < w) or occ[rr, ccc]:
                    bwd_ok = False
                    break
                if free[rr, ccc]:
                    bwd_free += 1
                for loff in (-lat_cells, lat_cells):
                    lr = int(math.floor(cr + pr * loff))
                    lc = int(math.floor(cc + pc * loff))
                    if not (0 <= lr < h and 0 <= lc < w) or occ[lr, lc]:
                        bwd_ok = False
                        break
                if not bwd_ok:
                    break
            if not bwd_ok or bwd_free < min_bwd_free:
                continue

            # 2. Forward unknown corridor: continuous center unknown + full-width lateral unknown
            fwd_ok = True
            center_entered = False
            center_unk = 0
            lat_unk_hits = [0, 0, 0, 0]
            for s in range(1, fwd_steps + 1):
                cr = r_f + dr * s
                cc = c_f + dc * s
                rr = int(math.floor(cr))
                ccc = int(math.floor(cc))
                if not (0 <= rr < h and 0 <= ccc < w):
                    if not (center_entered and center_unk >= 3):
                        fwd_ok = False
                    break
                if occ[rr, ccc]:
                    fwd_ok = False
                    break
                if unk[rr, ccc]:
                    if s <= enter_steps:
                        center_entered = True
                    if center_entered:
                        center_unk += 1
                elif center_entered:
                    # Crossed back into already-mapped free space, not deep unknown
                    fwd_ok = False
                    break
                for li, loff in enumerate(lat_rails):
                    lr = int(math.floor(cr + pr * loff))
                    lc = int(math.floor(cc + pc * loff))
                    if 0 <= lr < h and 0 <= lc < w:
                        if occ[lr, lc]:
                            fwd_ok = False
                            break
                        if unk[lr, lc]:
                            lat_unk_hits[li] += 1
                if not fwd_ok:
                    break
            if not fwd_ok or not (center_entered and center_unk >= min_unk_req):
                continue
            if min(lat_unk_hits) < min_lat_unk:
                continue
            passed = True
            break
        out[idx] = passed
    return out


def count_unknown_within_radius(grid, resolution, origin, xy, radius_m: float = 1.3):
    """Count unknown occupancy cells (`grid < 0`) whose centres lie within `radius_m` of `xy`.

    Pure occupancy-grid geometry (RTF-invariant). Returns `(unknown_count, in_bounds_count)`.
    """
    res = float(resolution)
    rad = float(radius_m)
    if res <= 0.0 or rad <= 0.0:
        return 0, 0
    g = np.asarray(grid)
    h, w = g.shape[:2]
    if h <= 0 or w <= 0:
        return 0, 0
    gx, gy = float(xy[0]), float(xy[1])
    dx = gx - float(origin[0])
    dy = gy - float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    cf = (ca * dx + sa * dy) / res
    rf = (-sa * dx + ca * dy) / res
    r_cells = rad / res
    r0 = max(0, int(math.floor(rf - r_cells)))
    r1 = min(h, int(math.ceil(rf + r_cells)) + 1)
    c0 = max(0, int(math.floor(cf - r_cells)))
    c1 = min(w, int(math.ceil(cf + r_cells)) + 1)
    if r0 >= r1 or c0 >= c1:
        return 0, 0
    rr = (np.arange(r0, r1, dtype=np.float64) + 0.5) - rf
    cc = (np.arange(c0, c1, dtype=np.float64) + 0.5) - cf
    inside = (rr[:, None] ** 2 + cc[None, :] ** 2) <= (r_cells ** 2 + 1e-9)
    in_bounds = int(np.count_nonzero(inside))
    if in_bounds == 0:
        return 0, 0
    sub = g[r0:r1, c0:c1]
    unk = int(np.count_nonzero(inside & (sub < 0)))
    return unk, in_bounds


def frontier_goals_outside(zones, grid, resolution, origin, robot_xy, visited=(), allowed=None, memory=None, split_span=0.0, min_frontier_cells: int = 3, score_weights=None, *, goal_clearance=None, fallback_clearance: float = 0.30, quantization_pad: bool = False, allow_fallback: bool = True, through_passage_clearance=None, through_passage_allowed=None, through_passage_grid=None, through_passage_min_cells=None, through_passage_centerline_tol: float = 0.031, through_passage_only: bool = False, through_passage_min_unknown_cells: int = 24):
    """osp_tb4.core.frontier_goals (v13) with blocked-zone cells made ineligible.

    v13 keeps one best cell per frontier component. Filtering that single
    representative afterwards drops the whole component even when most of it
    lies far from the zone; excluding zone cells before the per-component
    argmax keeps the best remaining cell instead. With no zones the result is
    identical to v13 (checked in smoke_blocked_autopilot.py).

    When `goal_clearance` or `quantization_pad` raises the effective goal
    clearance above `fallback_clearance`, connectivity stays at
    `fallback_clearance` (preserving narrow doorway reachability) while
    frontier cells first require `occ_dist > effective_clearance`; when
    `allow_fallback` is True and zero eligible frontiers exist, it falls back
    to `fallback_clearance`.

    When `through_passage_clearance` is set (> 0), narrow through-passage frontiers
    are evaluated STRICTLY AFTER strict frontiers (global strict-first cascade: never
    emitted when any strict frontier exists, or directly when `through_passage_only=True`).
    Every admitted passage goal must satisfy continuous occupied-square clearance
    (`point_to_occupied_box_clearance >= through_passage_clearance`), full swept
    robot-width corridor clearance (`through_passage_mask`), raised-barrier reachability
    (`through_passage_grid`), and centerline selection (`<= tol` from peak continuous
    clearance).
    """
    min_cells = max(1, int(min_frontier_cells))
    fb = float(fallback_clearance)
    reachable = safe_grid(grid, resolution, robot_xy, origin, clearance=fb)
    path_distance = geodesic_field(reachable, resolution, origin, robot_xy)
    unknown = grid < 0
    near_unknown = ndimage.maximum_filter(unknown.astype(np.uint8), size=5) > 0
    gain = ndimage.uniform_filter(unknown.astype(float), size=21)

    req = float(goal_clearance) if (goal_clearance is not None and float(goal_clearance) > 0.0) else fb
    eff_clr = effective_goal_clearance(req, resolution, quantization_pad) if (
        (goal_clearance is not None and float(goal_clearance) > 0.0) or quantization_pad
    ) else fb
    use_strict = eff_clr > fb + 1e-6
    occ_dist = None
    if not through_passage_only:
        if use_strict:
            occ_dist = ndimage.distance_transform_edt(grid < 65) * resolution
            masks = [reachable & (occ_dist > eff_clr) & near_unknown]
            if allow_fallback:
                masks.append(reachable & near_unknown)
        else:
            masks = [reachable & near_unknown]
    else:
        masks = []

    use_tp = through_passage_clearance is not None and float(through_passage_clearance) > 0.0
    for front in masks:
        labels, n = ndimage.label(front, structure=np.ones((3, 3)))
        candidates = []
        for label in range(1, n + 1):
            comp_cells = np.argwhere(labels == label)
            if len(comp_cells) < min_cells:
                continue
            for cells in _split_frontier_cells(comp_cells, resolution, split_span):
                if len(cells) < min_cells:
                    continue
                points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
                distances = path_distance[cells[:, 0], cells[:, 1]]
                eligible = np.isfinite(distances) & (distances >= .55)
                for v in visited:
                    eligible &= np.linalg.norm(points - np.asarray(v), axis=1) >= .55
                for x, y, _, r in zones:
                    eligible &= np.hypot(points[:, 0] - x, points[:, 1] - y) >= r
                if allowed is not None and np.any(eligible):
                    eligible &= allowed(points)
                if not np.any(eligible):
                    continue
                scores = (1 + 5 * gain[cells[:, 0], cells[:, 1]] + min(len(cells), 150) / 100.) / (1 + .45 * distances)
                if memory is not None:
                    scores *= memory.weights(points)
                if score_weights is not None:
                    scores *= np.asarray(score_weights(points), dtype=float)
                scores[~eligible] = -np.inf
                best = int(np.argmax(scores))
                candidates.append((float(scores[best]), points[best]))
        if candidates:
            return [xy for _, xy in sorted(candidates, key=lambda item: item[0], reverse=True)]

    if use_tp:
        try:
            from compact_lookback import point_to_occupied_box_clearance
        except ImportError:
            from .compact_lookback import point_to_occupied_box_clearance
        tp_grid = grid if through_passage_grid is None else through_passage_grid
        tp_occ_dist = (
            occ_dist if (occ_dist is not None and tp_grid is grid)
            else ndimage.distance_transform_edt(tp_grid < 65) * resolution
        )
        if tp_grid is grid:
            tp_reachable = reachable
            tp_path_distance = path_distance
        else:
            tp_reachable = safe_grid(tp_grid, resolution, robot_xy, origin, clearance=fb)
            tp_path_distance = geodesic_field(tp_reachable, resolution, origin, robot_xy)
        tp_clr = max(fb, float(through_passage_clearance))
        tp_min_c = (
            max(3, min(min_cells, 4)) if through_passage_min_cells is None
            else max(1, int(through_passage_min_cells))
        )
        tol = max(0.0, float(through_passage_centerline_tol))
        front_all = tp_reachable & near_unknown
        alabs, na = ndimage.label(front_all, structure=np.ones((3, 3)))
        candidates = []
        for label in range(1, na + 1):
            comp_cells = np.argwhere(alabs == label)
            if len(comp_cells) < tp_min_c:
                continue
            for cells in _split_frontier_cells(comp_cells, resolution, split_span):
                if len(cells) < tp_min_c:
                    continue
                points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
                distances = tp_path_distance[cells[:, 0], cells[:, 1]]
                # Fast exact lower-bound pre-filter (box_clr <= cell_center_edt always holds)
                edts = tp_occ_dist[cells[:, 0], cells[:, 1]]
                eligible = np.isfinite(distances) & (distances >= .55) & (edts >= tp_clr)
                for v in visited:
                    eligible &= np.linalg.norm(points - np.asarray(v), axis=1) >= .55
                for x, y, _, r in zones:
                    eligible &= np.hypot(points[:, 0] - x, points[:, 1] - y) >= r
                if through_passage_allowed is not None and np.any(eligible):
                    eligible[eligible] = np.asarray(through_passage_allowed(points[eligible]), dtype=bool)
                if not np.any(eligible):
                    continue
                # Exact continuous occupied-square edge clearance (prevents cell-center inflation)
                box_clr = np.zeros(len(points), dtype=np.float64)
                box_clr[eligible] = point_to_occupied_box_clearance(
                    points[eligible], tp_grid, resolution, origin, max_query_m=max(0.60, tp_clr + 0.25)
                )
                eligible &= box_clr >= tp_clr - 1e-9
                if not np.any(eligible):
                    continue
                tp_ok = np.zeros(len(points), dtype=bool)
                tp_ok[eligible] = through_passage_mask(
                    points[eligible], tp_grid, resolution, origin,
                    min_unknown_cells=max(1, int(through_passage_min_unknown_cells)),
                )
                if not np.any(tp_ok):
                    continue
                max_e = float(box_clr[tp_ok].max())
                use_ok = tp_ok & (box_clr >= max_e - tol)
                scores = (1 + 5 * gain[cells[:, 0], cells[:, 1]] + min(len(cells), 150) / 100.) / (1 + .45 * distances)
                if memory is not None:
                    scores *= memory.weights(points)
                if score_weights is not None:
                    scores *= np.asarray(score_weights(points), dtype=float)
                scores[~use_ok] = -np.inf
                best = int(np.argmax(scores))
                candidates.append((float(scores[best]), points[best]))
        if candidates:
            return [xy for _, xy in sorted(candidates, key=lambda item: item[0], reverse=True)]
    return []


def _unique_cell_count(points: np.ndarray, cell_size: float) -> int:
    if not len(points):
        return 0
    keys = np.floor(points / cell_size).astype(np.int64)
    return int(np.unique(keys[:, 0] * 1048576 + keys[:, 1]).size)


def _compact_obstacle_mask(grid: np.ndarray, resolution: float, max_span_m: float = 2.2,
                           min_cells: int = 3, dilate_cells: int = 2,
                           min_span_m: float = 0.0, connectivity: int = 4):
    """Binary mask around compact SLAM obstacles (boxes, stands, columns, desk ends <= max_span_m)."""
    occ = np.asarray(grid) >= 65
    if not np.any(occ):
        return None
    struct = np.ones((3, 3), dtype=int) if int(connectivity) == 8 else None
    labels, n = ndimage.label(occ, structure=struct)
    if n == 0:
        return None
    slices = ndimage.find_objects(labels)
    keep = np.zeros(n + 1, dtype=bool)
    min_sp = max(0.0, float(min_span_m))
    for lbl, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        r_sl, c_sl = sl
        bh = r_sl.stop - r_sl.start
        bw = c_sl.stop - c_sl.start
        span_m = max(bh, bw) * resolution
        if span_m > max_span_m:
            continue
        if min_sp > 0.0 and span_m + 1e-9 < min_sp:
            continue
        if int(np.count_nonzero(labels[sl] == lbl)) < min_cells:
            continue
        keep[lbl] = True
    if not np.any(keep):
        return None
    cm = keep[labels]
    if dilate_cells > 0:
        sz = 2 * dilate_cells + 1
        cm = ndimage.binary_dilation(cm, structure=np.ones((sz, sz), dtype=bool))
    return cm


def _points_to_cells(points: np.ndarray, resolution: float, origin):
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))[:, :2]
    dx = pts[:, 0] - float(origin[0])
    dy = pts[:, 1] - float(origin[1])
    ang = float(origin[2])
    ca, sa = math.cos(ang), math.sin(ang)
    rows = np.floor((-sa * dx + ca * dy) / resolution).astype(np.intp)
    cols = np.floor((ca * dx + sa * dy) / resolution).astype(np.intp)
    return rows, cols


def dedup_scored_views(views, sep: float, *, grid=None, resolution=None, origin=None, min_blocked_sep: float = 0.65):
    """Apply spatial NMS while preserving score order."""
    sep_val = max(0.0, float(sep))
    if sep_val <= 0.0 or not views:
        return list(views)
    blocked_sep_val = max(0.0, float(min_blocked_sep))
    use_los = grid is not None
    kept = []
    for item in views:
        px, py = float(item[1][0]), float(item[1][1])
        suppress = False
        for k in kept:
            kx, ky = float(k[1][0]), float(k[1][1])
            dist = math.hypot(px - kx, py - ky)
            if dist < sep_val:
                if (not use_los) or dist < blocked_sep_val or segment_clear_of_obstacles(grid, resolution, origin, (px, py), (kx, ky)):
                    suppress = True
                    break
        if not suppress:
            kept.append(item)
    return kept


def _score_camera_views(planner, grid, resolution, origin, robot, attempted=(),
                        *, min_path=0.8, max_path=None, min_gain=3, eligible=None, memory=None,
                        dist_weight=0.5, dedup_sep=0.0, heartbeat=None, los_nms=False,
                        compact_bonus=1.0, sublinear_gain=False, score_weights=None,
                        return_surfaces=False):
    """Score reachable candidate viewpoints by novel surface cells over geodesic travel cost."""
    reachable = safe_grid(grid, resolution, robot, origin)
    path = geodesic_field(reachable, resolution, origin, robot)
    cells = sample_reachable_cells(reachable, resolution)
    if not len(cells):
        return []
    rows, cols = cells[:, 0], cells[:, 1]
    dist = path[rows, cols]
    ok = np.isfinite(dist) & (dist > min_path)
    if max_path is not None:
        ok &= dist <= max_path
    points = cells_to_world(rows, cols, resolution, origin)
    for previous in attempted:
        ok &= np.linalg.norm(points - np.asarray(previous), axis=1) > .65
    if eligible is not None and ok.any():
        ok[ok] = eligible(points[ok])
    dw = max(0.0, float(dist_weight))
    sep = max(0.0, float(dedup_sep))
    cb = max(1.0, float(compact_bonus))
    compact_mask = _compact_obstacle_mask(grid, resolution) if (cb > 1.0 and ok.any()) else None
    h_g, w_g = grid.shape[:2]
    out = []
    weights = memory.weights(points[ok]) if memory is not None else np.ones(np.count_nonzero(ok))
    if score_weights is not None and ok.any():
        weights = weights * np.asarray(score_weights(points[ok]), dtype=float)
    for idx, (xy, d, weight) in enumerate(zip(points[ok], dist[ok], weights)):
        if heartbeat is not None and idx % 32 == 0:
            heartbeat()
        angles, surfaces = planner.surfaces(grid, resolution, origin, xy)
        if not len(surfaces):
            continue
        nmask = planner.novel_mask(surfaces)
        unseen = surfaces[nmask]
        if not len(unseen):
            continue
        gain = _unique_cell_count(unseen, planner.cell_size)
        if gain >= min_gain:
            eff_gain = float(gain)
            if compact_mask is not None:
                ur, uc = _points_to_cells(unseen, resolution, origin)
                inside = (ur >= 0) & (ur < h_g) & (uc >= 0) & (uc < w_g)
                on_compact = np.zeros(len(unseen), dtype=bool)
                on_compact[inside] = compact_mask[ur[inside], uc[inside]]
                if np.any(on_compact):
                    cgain = _unique_cell_count(unseen[on_compact], planner.cell_size)
                    eff_gain += (cb - 1.0) * float(min(gain, cgain))
            if sublinear_gain:
                eff_gain = min(eff_gain, 8.0) + 0.35 * max(0.0, eff_gain - 8.0)
            sc = weight * eff_gain / (1. + dw * d)
            if return_surfaces:
                out.append((sc, np.asarray(xy, float), float(d), int(gain), (angles[nmask], unseen)))
            else:
                out.append((sc, np.asarray(xy, float), float(d), int(gain)))
    out.sort(key=lambda v: v[0], reverse=True)
    if sep > 0.0 and out:
        if los_nms:
            out = dedup_scored_views(out, sep, grid=grid, resolution=resolution, origin=origin)
        else:
            out = dedup_scored_views(out, sep)
    return out


def local_camera_views(planner, grid, resolution, origin, robot, attempted=(), max_path=3.0,
                       min_gain=4, min_path=0.8, limit=3, eligible=None, memory=None,
                       dist_weight=0.5, dedup_sep=0.0, heartbeat=None, los_nms=False,
                       compact_bonus=1.0, sublinear_gain=False, score_weights=None,
                       return_surfaces=False):
    """Return [(score, xy, path_m, gain)] best first; empty if nothing worth a detour.

    `eligible(points) -> bool mask` (zone, blocked zones, clearance) is applied before ranking.
    """
    scored = _score_camera_views(
        planner, grid, resolution, origin, robot, attempted=attempted,
        min_path=min_path, max_path=max_path, min_gain=min_gain, eligible=eligible, memory=memory,
        dist_weight=dist_weight, dedup_sep=dedup_sep, heartbeat=heartbeat, los_nms=los_nms,
        compact_bonus=compact_bonus, sublinear_gain=sublinear_gain, score_weights=score_weights,
        return_surfaces=return_surfaces,
    )
    return scored if limit is None else scored[:limit]


def marker_pull_goal(grid, resolution, origin, robot, target, blocked=None, min_gain=1.0, min_clear=0.5, *, goal_clearance=None, fallback_clearance: float = 0.30, quantization_pad: bool = False):
    """Reachable safe cell closest to a seen-but-unconfirmed marker.

    Returns (xy, distance_to_marker) or None when it would not bring the robot
    at least `min_gain` metres closer. Cells within `min_clear` of the marker
    are skipped (that is the marker's own surface/inflation).
    """
    fb = float(fallback_clearance)
    reachable = safe_grid(grid, resolution, robot, origin, clearance=fb)
    path = geodesic_field(reachable, resolution, origin, robot)
    base_mask = reachable & np.isfinite(path)
    if not np.any(base_mask):
        return None
    req = float(goal_clearance) if (goal_clearance is not None and float(goal_clearance) > 0.0) else fb
    eff_clr = effective_goal_clearance(req, resolution, quantization_pad) if (
        (goal_clearance is not None and float(goal_clearance) > 0.0) or quantization_pad
    ) else fb
    if eff_clr > fb + 1e-6:
        occ_dist = ndimage.distance_transform_edt(grid < 65) * resolution
        masks = [base_mask & (occ_dist > eff_clr), base_mask]
    else:
        masks = [base_mask]
    now = float(np.linalg.norm(np.asarray(robot) - np.asarray(target)))
    for mask in masks:
        cells = np.argwhere(mask)
        if not len(cells):
            continue
        points = cells_to_world(cells[:, 0], cells[:, 1], resolution, origin)
        d = np.linalg.norm(points - np.asarray(target), axis=1)
        order = np.argsort(np.where(d < min_clear, np.inf, d))
        for i in order[:400]:
            if not np.isfinite(d[i]) or d[i] < min_clear:
                continue
            if now - d[i] < min_gain:
                break
            xy = points[i]
            if blocked is not None and blocked(xy):
                continue
            return np.asarray(xy, float), float(d[i])
    return None


# --- v13 goal lists with eligibility applied before the top-k cut --------------------------
# v13 VisibilityPlanner.goals returns its 5 best viewpoints and coverage_goals the 5 nearest
# points; filtering those lists afterwards (zone, blocked zones, raised objects) can leave
# nothing although eligible candidates exist. Field 2026-11-17 (practice zone): 787 viewpoints,
# 207 inside the zone, the first one ranked 280th -> no goal for the last 272 s of 600.
# With eligible=None both functions return exactly what v13 returns (test_local_views.py).

def camera_view_goals(planner, grid, resolution, origin, robot, attempted=(), eligible=None, limit=5, memory=None,
                      compact_bonus=1.0, sublinear_gain=False, score_weights=None):
    """osp_tb4.core.VisibilityPlanner.goals with `eligible(points) -> mask` applied first."""
    scored = _score_camera_views(
        planner, grid, resolution, origin, robot, attempted=attempted,
        min_path=0.8, max_path=None, min_gain=3, eligible=eligible, memory=memory,
        compact_bonus=compact_bonus, sublinear_gain=sublinear_gain, score_weights=score_weights,
    )
    return [v[1] for v in scored[:limit]]


def coverage_view_goals(grid, resolution, origin, robot, observed, attempted=(), eligible=None, limit=5, memory=None,
                        score_weights=None):
    """osp_tb4.core.coverage_goals with `eligible(points) -> mask` applied before the nearest-k cut."""
    reachable = safe_grid(grid, resolution, robot, origin)
    cells = sample_reachable_cells(reachable, resolution, spacing=.4)
    rows, cols = cells[:, 0], cells[:, 1]
    if not len(rows):
        return []
    points = cells_to_world(rows, cols, resolution, origin)
    seen = np.array(list(observed) or [robot])
    novelty = np.min(np.linalg.norm(points[:, None, :] - seen[None, :, :], axis=2), axis=1)
    good = novelty > 2.2
    if len(attempted):
        good &= np.min(np.linalg.norm(points[:, None, :] - np.asarray(attempted)[None, :, :], axis=2), axis=1) > .65
    if eligible is not None and good.any():
        good[good] = eligible(points[good])
    points = points[good]
    if not len(points):
        return []
    distances = np.linalg.norm(points - robot, axis=1)
    if memory is not None:
        distances /= memory.weights(points)
    if score_weights is not None:
        sw = np.maximum(np.asarray(score_weights(points), dtype=float), 1e-3)
        distances = distances / sw
    return list(points[np.argsort(distances)[:limit]])

def face_viewpoints(face, normal, robot, band, clear, angles=(0, -25, 25, -45, 45)):
    """Yield reachable-side base poses; clear tests sight lines against live map/depth."""
    from camera_framing import CAM_BACK
    face, normal = np.asarray(face), np.asarray(normal)
    if np.dot(normal, np.asarray(robot)-face) < 0:
        normal = -normal
    heading = np.arctan2(normal[1], normal[0])
    for angle in angles:
        rad = np.deg2rad(angle)
        near, far = band(np.cos(rad))
        if near >= far:
            continue
        dist = np.clip(1.65, near+.25*(far-near), (near+far)/2) - CAM_BACK
        xy = face + dist*np.array([np.cos(heading+rad), np.sin(heading+rad)])
        if clear(xy, face):
            yield xy, float(np.arctan2(*(face-xy)[::-1])), angle


def furniture_end_poses(memory, grid, resolution, origin, k, image_height, eligible):
    """One outward-facing group of poses per unexamined end."""
    for record in memory.current:
        if record.attempted or record.completed:
            continue
        end = record.end
        if end.sensor == "depth_edge" and memory.edge_dispatches >= 2:
            if memory.census: memory.census.note(record, "edge_quota")
            continue
        outside = np.asarray(end.xy) + end.normal
        census = getattr(memory, "census", None)
        def band(c):
            limits = memory.band(end, c, k, image_height)
            if census and limits[0] >= limits[1]: census.note(record, "empty_band")
            return limits
        def clear(xy, _):
            ok = eligible(xy)
            why = "ineligible" if not ok else "pose" if memory.clear(end, xy, grid, resolution, origin) else "occluded"
            if census: census.note(record, why)
            return why == "pose"
        for xy, yaw, angle in face_viewpoints(
                end.xy, end.normal, outside, band, clear,
                angles=(0, -25, 25)):
            yield record, xy, yaw, angle


def furniture_route_costs(grid, resolution, origin, robot, destination, clearance):
    """Cost on the same known-free, inflated component for both legs of a detour."""
    reachable = safe_grid(grid, resolution, robot, origin, clearance=clearance)

    def lookup(field, xy):
        row, col = world_to_cell(xy, resolution, origin)
        if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
            return float(field[row, col])
        return float("inf")

    robot_field = geodesic_field(reachable, resolution, origin, robot)

    def from_robot(xy):
        return lookup(robot_field, xy)

    if destination is None:
        return from_robot, None, 0.
    direct = from_robot(destination)
    if not np.isfinite(direct):
        return None
    destination_field = geodesic_field(reachable, resolution, origin, destination)
    return from_robot, lambda xy: lookup(destination_field, xy), direct


def perimeter_route_costs(grid, resolution, origin, robot, route_allowed, goal_allowed):
    """Known-free routes with hard limits along the route and soft limits at the goal."""
    field = None

    def costs(points):
        nonlocal field
        out = np.full(len(points), np.inf)
        eligible = goal_allowed(points)
        if not eligible.any():
            return out
        if field is None:
            reachable = safe_grid(grid, resolution, robot, origin)
            rows, cols = np.nonzero(reachable)
            cells = cells_to_world(rows, cols, resolution, origin)
            if len(cells):
                reachable[rows, cols] = route_allowed(cells)
            field = geodesic_field(reachable, resolution, origin, robot)
        for i in np.flatnonzero(eligible):
            row, col = world_to_cell(points[i], resolution, origin)
            if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
                out[i] = field[row, col]
        return out

    return costs

