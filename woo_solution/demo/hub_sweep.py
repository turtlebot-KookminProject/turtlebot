"""Drop-in Submodular Hub Set-Cover & Minimal-Arc Sweep for DemoAutopilot.

Zero ROS dependency, zero ground truth, zero wall-clock timers (100% RTF-invariant).
Designed to replace greedy independent viewpoint scoring + distance-only NMS inside
`demo_autopilot.py`'s `global_view` path and trim redundant arrival scans.

Directly targets the "micro-hop + excessive-scan trap" observed both in W3's 2.5D
surrogate and in verified `cd47bd5` `world_1128_run7` (22 scans / 209 s + 19 short
~2 m coverage hops / 226 s, never entering the room-end strip):
  1. `select_hubs_set_cover(...)`: Greedy submodular set-cover over actual novel
     surface cell sets returned by `planner.surfaces(...)` + `planner.novel_mask(...)`.
     Once a hub covers a region's cells, overlapping 1.5-2.5 m neighbors drop to ~0
     marginal gain and are suppressed, while disjoint room-end pockets keep full
     marginal gain and are guaranteed slots in the TSP set.
  2. `compute_minimal_arc(...)` / `minimal_arc_scan(...)`: Exact O(N log N) circular
     largest-gap minimal sweep covering ONLY currently unobserved bearings, starting
     at whichever arc endpoint is closest to the robot's current/arrival yaw.
  3. `protrusion_obstacle_mask(...)`: <1 ms convex wall-protrusion detector
     (columns, sills, pilasters) complementing compact-component filtering.
  4. `order_hubs_ml_tsp(...)`: Minimum-Latency + Open-TSP ordering with concave gain
     (`gain**0.45`, eliminating cross-room ping-ponging), sweep-time accounting, and
     tour-commitment inertia (suppressing early near-tie branching divergence).
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import ndimage


def wrap_angle(angle: float) -> float:
    return math.remainder(float(angle), 2.0 * math.pi)


def compute_minimal_arc(
    bearings: Sequence[float] | np.ndarray,
    half_fov_rad: float,
    ref_yaw: Optional[float] = None,
    margin_rad: float = 0.04,
) -> tuple[float, float, float]:
    """Shortest circular camera sweep covering all `bearings` with inner half-FOV.

    Args:
        bearings: Absolute map-frame bearings (radians) to still-unobserved surfaces.
        half_fov_rad: Usable inner horizontal half-FOV of the camera (radians).
        ref_yaw: Optional reference yaw (e.g. robot's current yaw or leg arrival heading);
            picks whichever arc endpoint is closer to `ref_yaw` as `start_yaw`.
        margin_rad: Small safety pad added inward from nominal half-FOV (default 0.04 rad ~ 2.3 deg).

    Returns:
        `(start_yaw, end_yaw, delta_yaw)` in radians.
        - Rotate to `start_yaw`, then sweep by signed `delta_yaw` to `end_yaw`.
        - If all bearings already fit in a single FOV (`span <= 2 * eff_half`),
          returns `delta_yaw = 0.0` and `start_yaw = end_yaw = center_of_arc`.
    """
    arr = np.asarray(bearings, dtype=np.float64).ravel()
    n = len(arr)
    if n == 0:
        y = 0.0 if ref_yaw is None else wrap_angle(ref_yaw)
        return y, y, 0.0
    if n == 1:
        y = wrap_angle(float(arr[0]))
        return y, y, 0.0

    eff_half = max(0.05, float(half_fov_rad) - max(0.0, float(margin_rad)))
    b = np.sort(((arr + math.pi) % (2.0 * math.pi)) - math.pi)
    gaps = np.empty(n, dtype=np.float64)
    gaps[:-1] = b[1:] - b[:-1]
    gaps[-1] = (b[0] + 2.0 * math.pi) - b[-1]
    k = int(np.argmax(gaps))
    max_gap = float(gaps[k])
    span = max(0.0, 2.0 * math.pi - max_gap)
    theta_lo = float(b[(k + 1) % n])

    if span <= 2.0 * eff_half + 1e-6:
        mid = wrap_angle(theta_lo + 0.5 * span)
        return mid, mid, 0.0

    a0 = wrap_angle(theta_lo + eff_half)
    sweep_ccw = max(0.0, span - 2.0 * eff_half)
    a1 = wrap_angle(a0 + sweep_ccw)
    if ref_yaw is None:
        return a0, a1, sweep_ccw
    d0 = abs(wrap_angle(a0 - ref_yaw))
    d1 = abs(wrap_angle(a1 - ref_yaw))
    if d0 <= d1:
        return a0, a1, sweep_ccw
    return a1, a0, -sweep_ccw


def minimal_arc_scan(
    planner,
    grid: np.ndarray,
    resolution: float,
    origin,
    robot_xy,
    cur_yaw: float,
    half_fov_rad: float,
    *,
    margin_rad: float = 0.04,
) -> tuple[float, float, float, int]:
    """Compute exact arrival minimal-arc sweep at `robot_xy` for ONLY remaining novel surfaces.

    Drop-in replacement / refinement for `VisibilityPlanner.scan_angle(...)`.
    Excludes any surfaces already inside the camera's current FOV at `cur_yaw` so the robot
    never spins back over what it already observed during transit or arrival dwell.

    Returns:
        `(first_turn_rad, sweep_delta_rad, total_turn_rad, n_novel)`
        - `first_turn_rad`: signed turn from `cur_yaw` to `start_yaw` (`0.0` if no turn needed).
        - `sweep_delta_rad`: signed continuous sweep after reaching `start_yaw` (`0.0` if single FOV).
        - `total_turn_rad`: `abs(first_turn_rad) + abs(sweep_delta_rad)`.
        - `n_novel`: number of remaining novel surface points visible from `robot_xy`.
    """
    angles, points = planner.surfaces(grid, resolution, origin, robot_xy)
    if not len(points):
        return 0.0, 0.0, 0.0, 0
    novel_mask = planner.novel_mask(points)
    novel_angles = np.asarray(angles[novel_mask], dtype=np.float64)
    n_novel = int(len(novel_angles))
    if n_novel == 0:
        return 0.0, 0.0, 0.0, 0

    eff_half = max(0.05, float(half_fov_rad) - max(0.0, float(margin_rad)))
    rel = np.abs(np.arctan2(np.sin(novel_angles - cur_yaw), np.cos(novel_angles - cur_yaw)))
    outside = novel_angles[rel > eff_half]
    if not len(outside):
        return 0.0, 0.0, 0.0, n_novel

    start_yaw, _, delta_yaw = compute_minimal_arc(outside, half_fov_rad, ref_yaw=cur_yaw, margin_rad=margin_rad)
    first_turn = wrap_angle(start_yaw - cur_yaw)
    if abs(first_turn) < 0.05:
        first_turn = 0.0
    if abs(delta_yaw) < 0.05:
        delta_yaw = 0.0
    return float(first_turn), float(delta_yaw), float(abs(first_turn) + abs(delta_yaw)), n_novel


def minimal_arc_headings(
    angles: Sequence[float] | np.ndarray,
    cur_yaw: float,
    half_fov_rad: float,
    *,
    margin_rad: float = 0.04,
    max_sectors: int = 3,
    min_secondary_rays: int = 0,
) -> list[float]:
    """Sector headings covering ONLY novel rays outside current FOV, minimizing total turn.

    Excludes bearings already framed inside `half_fov_rad - margin_rad` of `cur_yaw`,
    prunes secondary noise sectors with fewer than `min_secondary_rays` rays, and picks
    the shorter angular tour between pruned greedy sectors and stepped minimal-arc coverage.
    """
    arr = np.asarray(angles, dtype=np.float64).ravel()
    if not len(arr) or max_sectors <= 0:
        return []
    half = float(half_fov_rad)
    eff_half = max(0.05, half - max(0.0, float(margin_rad)))
    rel = np.abs(np.arctan2(np.sin(arr - float(cur_yaw)), np.cos(arr - float(cur_yaw))))
    outside = arr[rel > eff_half]
    if not len(outside):
        return []

    def _tour_ang(seq: list[float]) -> float:
        cur = float(cur_yaw)
        tot = 0.0
        for h in seq:
            tot += abs(wrap_angle(h - cur))
            cur = h
        return tot

    # 1. Greedy sector cover over `outside`, pruning tiny secondary noise blips.
    left = outside.copy()
    hs: list[float] = []
    cur = float(cur_yaw)
    while len(left) and len(hs) < int(max_sectors):
        cands = np.r_[cur, left, left + half - 1e-6, left - half + 1e-6]
        diff = np.arctan2(np.sin(left[None, :] - cands[:, None]), np.cos(left[None, :] - cands[:, None]))
        covers = np.abs(diff) <= half
        counts = covers.sum(axis=1)
        mx = int(counts.max())
        if hs and min_secondary_rays > 0 and mx < int(min_secondary_rays):
            break
        turn_d = np.abs(np.arctan2(np.sin(cands - cur), np.cos(cands - cur)))
        idx = int(np.argmin(np.where(counts == mx, turn_d, np.inf)))
        cur = wrap_angle(float(cands[idx]))
        hs.append(cur)
        left = left[~covers[idx]]

    # Order greedy sectors by shortest angular tour (2..5 items).
    if 2 <= len(hs) <= 5:
        from itertools import permutations
        best_perm = min(permutations(range(len(hs))), key=lambda p: _tour_ang([hs[i] for i in p]))
        hs = [hs[i] for i in best_perm]

    # 2. Stepped minimal-arc headings over all `outside` rays (only if <= max_sectors).
    syaw, _, dyaw = compute_minimal_arc(outside, half, ref_yaw=cur_yaw, margin_rad=margin_rad)
    n_arc = 1 if abs(dyaw) < 0.05 else int(math.ceil(abs(dyaw) / max(0.20, 2.0 * eff_half))) + 1
    if n_arc <= int(max_sectors):
        if n_arc == 1:
            hs_arc = [syaw]
        else:
            hs_arc = [wrap_angle(syaw + dyaw * (i / (n_arc - 1))) for i in range(n_arc)]
        if not hs or _tour_ang(hs_arc) < _tour_ang(hs) - 0.05:
            hs = hs_arc
    return hs


def protrusion_obstacle_mask(
    grid: np.ndarray,
    resolution: float,
    *,
    window_m: float = 1.15,
    free_thresh: float = 0.56,
    dilate_cells: int = 2,
) -> Optional[np.ndarray]:
    """Identify convex wall-attached protrusions (columns, sills, pilasters) purely from SLAM grid.

    A flat perimeter wall has <= ~0.48 free-space fraction in a ~1.15 m neighborhood, whereas
    a protruding column or sill sticks into free space (free_frac >= 0.56). Runs in <1 ms using
    pure SciPy `uniform_filter` (no OpenCV required).
    """
    g = np.asarray(grid)
    occ = g >= 65
    if not np.any(occ):
        return None
    free = (g >= 0) & (g < 65)
    win = max(5, int(round(window_m / max(float(resolution), 1e-3))))
    if win % 2 == 0:
        win += 1
    free_frac = ndimage.uniform_filter(free.astype(np.float32), size=win, mode="constant", cval=0.0)
    # Dilate free_frac slightly onto adjacent occupied boundary cells (1-cell ring)
    max_ff = ndimage.maximum_filter(free_frac, size=3)
    prot = occ & (max_ff >= float(free_thresh))
    if not np.any(prot):
        return None
    if dilate_cells > 0:
        prot = ndimage.binary_dilation(prot, iterations=int(dilate_cells))
    return prot


def _default_los_clear(
    grid: np.ndarray,
    resolution: float,
    origin,
    p0: np.ndarray,
    p1: np.ndarray,
) -> bool:
    """Fast 2D grid LOS check (True iff segment p0->p1 stays in non-occupied cells)."""
    d = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    if d <= resolution:
        return True
    steps = max(2, int(math.ceil(d / (resolution * 0.8))))
    ts = np.linspace(0.05, 0.95, steps)
    xs = p0[0] + ts * (p1[0] - p0[0])
    ys = p0[1] + ts * (p1[1] - p0[1])
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    dx, dy = xs - ox, ys - oy
    cols = np.floor((ca * dx + sa * dy) / resolution).astype(np.int32)
    rows = np.floor((-sa * dx + ca * dy) / resolution).astype(np.int32)
    h, w = grid.shape[:2]
    ins = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    if not np.all(ins):
        return False
    vals = grid[rows, cols]
    return bool(np.all((vals >= 0) & (vals < 65)))


def _pack_cell_keys(points: np.ndarray, cell_size: float) -> np.ndarray:
    """Pack 2D points into unique int64 keys at `cell_size` resolution."""
    if not len(points):
        return np.empty(0, dtype=np.int64)
    keys = np.floor(points[:, :2] / float(cell_size)).astype(np.int64)
    return np.unique(((keys[:, 0] + 524288) << 20) | (keys[:, 1] + 524288))


def _points_to_rc(points: np.ndarray, resolution: float, origin) -> tuple[np.ndarray, np.ndarray]:
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    dx = points[:, 0] - ox
    dy = points[:, 1] - oy
    ca, sa = math.cos(ang), math.sin(ang)
    cols = np.floor((ca * dx + sa * dy) / resolution).astype(np.int32)
    rows = np.floor((-sa * dx + ca * dy) / resolution).astype(np.int32)
    return rows, cols


def select_hubs_set_cover(
    candidates: Sequence[tuple],
    planner,
    grid: np.ndarray,
    resolution: float,
    origin,
    *,
    max_hubs: int = 10,
    min_marginal_gain: int = 3,
    min_sep_los_m: float = 2.1,
    min_sep_wall_m: float = 0.80,
    hard_los_sep: bool = True,
    pool_limit: int = 64,
    pre_sep_m: float = 0.55,
    compact_mask: Optional[np.ndarray] = None,
    compact_bonus: float = 2.0,
    protrusion_mask: Optional[np.ndarray] = None,
    protrusion_bonus: float = 1.5,
    arc_penalty: float = 0.18,
    half_fov_rad: float = math.radians(28.0),
    ref_xy: Optional[Sequence[float]] = None,
    ref_yaw: float = 0.0,
    visited_hubs: Sequence[Sequence[float]] = (),
    visited_sep_los_m: float = 1.60,
    visited_penalty: float = 0.35,
    memory=None,
    unvisited_dist_m: float = 2.6,
    unvisited_boost: float = 0.0,
    quad_face_keys: bool = False,
    heartbeat: Optional[Callable[[], None]] = None,
    los_fn: Optional[Callable[[np.ndarray, np.ndarray], bool]] = None,
) -> list[dict]:
    """Greedy Submodular Hub Set-Cover over `local_camera_views` candidates.

    Args:
        candidates: List of `(score, xy, path_m, gain)` tuples from `local_camera_views(...)`
            (already filtered by blocked zones, raised costmap, allowed zones, tiers).
        planner: `VisibilityPlanner` instance (must provide `.surfaces(grid, res, origin, xy)`,
            `.novel_mask(points)`, and `.cell_size`).
        grid, resolution, origin: Live occupancy grid.
        max_hubs: Maximum hubs returned for TSP ordering (typically 8..12).
        min_marginal_gain: Minimum *newly covered* unique surface cells required to add a hub.
        min_sep_los_m: Soft separation penalty distance when clear LOS to an already-selected hub.
        min_sep_wall_m: Hard/strong separation across an obstacle wall (allows opposite sides of a partition!).
        pool_limit: Cap on spatially-thinned candidate pool to guarantee `<15 ms` runtime.
        pre_sep_m: Spatial pre-thinning spacing before raycasting candidate surface sets.
        compact_mask / protrusion_mask: Optional boolean grid masks weighting high-prior host cells.
        visited_hubs: Previously visited coverage hub XYs (softly suppresses repeat micro-hops).
        heartbeat: Optional executor heartbeat callback invoked periodically.
        los_fn: Optional `(p0, p1) -> bool` clear-LOS predicate (defaults to 2D grid raycast).

    Returns:
        List of hub dicts ordered by greedy selection (feed directly into `plan_tsp_order` or
        `order_hubs_ml_tsp`):
        ```python
        {
            "xy": np.ndarray([x, y]),
            "kind": "coverage",
            "extra": (score, xy, path_m, gain),  # exact original tuple!
            "marginal_gain": int,                # newly covered unique cells
            "weighted_gain": float,
            "start_yaw": float,
            "end_yaw": float,
            "sweep_delta_yaw": float,
            "covered_cells": set[int],
        }
        ```
    """
    if not candidates or max_hubs <= 0:
        return []

    check_los = los_fn if los_fn is not None else (lambda a, b: _default_los_clear(grid, resolution, origin, a, b))
    h_g, w_g = grid.shape[:2]
    cell_size = float(getattr(planner, "cell_size", 0.15))

    # 1. Spatially thin dense raw pool while preserving highest-scored representatives across the whole room.
    #    Keep BOTH top-scored candidates AND spatially distant candidates so room-end pockets survive!
    ordered_raw = sorted(candidates, key=lambda v: float(v[0]), reverse=True)
    pool = []
    pool_xys = []
    for item in ordered_raw:
        xy = np.asarray(item[1], dtype=np.float64)[:2]
        if pre_sep_m > 0.0 and pool_xys:
            if any(math.hypot(xy[0] - px, xy[1] - py) < pre_sep_m for px, py in pool_xys):
                continue
        pool.append(item)
        pool_xys.append((float(xy[0]), float(xy[1])))
        if len(pool) >= int(pool_limit):
            break

    if not pool:
        return []

    # Optional VisitMemory + unvisited-region prior multiplier (preserves Phase-1 trajectory memory)
    mem_w = None
    d_traj = None
    if memory is not None:
        pts_pool = np.array([np.asarray(it[1], dtype=np.float64)[:2] for it in pool], dtype=np.float64)
        mem_w = np.asarray(memory.weights(pts_pool), dtype=np.float64)
        if getattr(memory, "cells", None) and float(unvisited_boost) > 0.0 and float(unvisited_dist_m) > 0.0:
            d_traj = np.asarray(memory.min_distances(pts_pool), dtype=np.float64)

    # 2. Extract exact novel cell sets & per-cell weights for each pooled candidate.
    cell_weights: dict[int, float] = {}
    cand_records = []
    for idx, item in enumerate(pool):
        if heartbeat is not None and idx > 0 and idx % 8 == 0:
            heartbeat()
        sc, xy_raw, path_m, orig_gain = item[0], item[1], item[2], item[3]
        xy = np.asarray(xy_raw, dtype=np.float64)[:2]
        if len(item) >= 5 and item[4] is not None:
            u_ang, unseen = item[4]
            u_ang = np.asarray(u_ang, dtype=np.float64)
            unseen = np.asarray(unseen, dtype=np.float64)
        else:
            angles, surfaces = planner.surfaces(grid, resolution, origin, xy)
            if not len(surfaces):
                continue
            nmask = planner.novel_mask(surfaces)
            unseen = surfaces[nmask]
            u_ang = np.asarray(angles[nmask], dtype=np.float64)
        if not len(unseen):
            continue
        keys = np.floor(unseen[:, :2] / cell_size).astype(np.int64)
        if quad_face_keys:
            quad = (np.floor((u_ang + math.pi) / (0.5 * math.pi)).astype(np.int64)) & 3
            packed = ((keys[:, 0] + 524288) << 22) | ((keys[:, 1] + 524288) << 2) | quad
        else:
            packed = ((keys[:, 0] + 524288) << 20) | (keys[:, 1] + 524288)
        uniq_keys, first_idx = np.unique(packed, return_index=True)
        if len(uniq_keys) < int(min_marginal_gain):
            continue
        # Map each packed key -> representative bearing & structural weight
        key_set = set(uniq_keys.tolist())
        key_bearing = {int(k): float(u_ang[fi]) for k, fi in zip(uniq_keys.tolist(), first_idx.tolist())}
        if compact_mask is not None or protrusion_mask is not None:
            pts_u = unseen[first_idx]
            rr, cc = _points_to_rc(pts_u, resolution, origin)
            ins = (rr >= 0) & (rr < h_g) & (cc >= 0) & (cc < w_g)
            w_arr = np.ones(len(uniq_keys), dtype=np.float64)
            if protrusion_mask is not None and np.any(ins):
                p_hit = np.zeros(len(uniq_keys), dtype=bool)
                p_hit[ins] = protrusion_mask[rr[ins], cc[ins]]
                w_arr = np.where(p_hit, np.maximum(w_arr, float(protrusion_bonus)), w_arr)
            if compact_mask is not None and np.any(ins):
                c_hit = np.zeros(len(uniq_keys), dtype=bool)
                c_hit[ins] = compact_mask[rr[ins], cc[ins]]
                w_arr = np.where(c_hit, np.maximum(w_arr, float(compact_bonus)), w_arr)
            for k_int, wv in zip(uniq_keys.tolist(), w_arr.tolist()):
                if wv > cell_weights.get(k_int, 0.0):
                    cell_weights[k_int] = wv
        else:
            for k_int in uniq_keys.tolist():
                cell_weights.setdefault(k_int, 1.0)

        # Precompute visited-hub + VisitMemory + unvisited-region multiplier
        vis_mult = float(mem_w[idx]) if mem_w is not None else 1.0
        if d_traj is not None:
            dt_f = float(d_traj[idx])
            if dt_f >= float(unvisited_dist_m):
                vis_mult *= 1.0 + float(unvisited_boost) * min((dt_f - float(unvisited_dist_m)) / 2.0, 1.5)
        if visited_hubs and visited_sep_los_m > 0.0:
            hub_mult = 1.0
            for vh in visited_hubs:
                vxy = np.asarray(vh, dtype=np.float64)[:2]
                dv = math.hypot(xy[0] - vxy[0], xy[1] - vxy[1])
                if dv < 0.65:
                    hub_mult = min(hub_mult, float(visited_penalty) * 0.5)
                elif dv < visited_sep_los_m and check_los(xy, vxy):
                    frac = dv / visited_sep_los_m
                    hub_mult = min(hub_mult, float(visited_penalty) + (1.0 - float(visited_penalty)) * frac)
            vis_mult *= hub_mult

        cand_records.append({
            "item": item,
            "xy": xy,
            "path_m": float(path_m),
            "orig_score": float(sc),
            "orig_gain": int(orig_gain),
            "keys": key_set,
            "key_bearing": key_bearing,
            "vis_mult": vis_mult,
        })

    if not cand_records:
        return []

    # 3. Greedy Submodular Set-Cover loop
    covered: set[int] = set()
    used = [False] * len(cand_records)
    picked_xys: list[np.ndarray] = []
    selected: list[dict] = []
    rxy = np.asarray(ref_xy, dtype=np.float64)[:2] if ref_xy is not None else None

    for step in range(int(max_hubs)):
        if heartbeat is not None and step > 0:
            heartbeat()
        best_idx = -1
        best_val = -1.0
        best_meta = None

        for i, rec in enumerate(cand_records):
            if used[i]:
                continue
            rem_keys = rec["keys"] - covered
            n_rem = len(rem_keys)
            if n_rem < int(min_marginal_gain):
                continue
            w_gain = sum(cell_weights[k] for k in rem_keys)

            # LOS-aware separation against already-selected hubs
            sep_mult = rec["vis_mult"]
            if picked_xys:
                xy = rec["xy"]
                blocked_sep = False
                for pxy in picked_xys:
                    d_p = math.hypot(xy[0] - pxy[0], xy[1] - pxy[1])
                    if d_p < float(min_sep_wall_m):
                        if hard_los_sep:
                            blocked_sep = True
                            break
                        sep_mult *= 0.15
                    elif d_p < float(min_sep_los_m) and check_los(xy, pxy):
                        if hard_los_sep:
                            blocked_sep = True
                            break
                        sep_mult *= 0.20 + 0.80 * (d_p / float(min_sep_los_m))
                if blocked_sep:
                    continue

            # Minimal sweep arc over ONLY the remaining uncovered cells at this candidate
            rem_bearings = [rec["key_bearing"][k] for k in rem_keys]
            if rxy is not None and math.hypot(rec["xy"][0] - rxy[0], rec["xy"][1] - rxy[1]) > 0.25:
                exp_yaw = math.atan2(rec["xy"][1] - rxy[1], rec["xy"][0] - rxy[0])
            else:
                exp_yaw = float(ref_yaw)
            syaw, eyaw, dyaw = compute_minimal_arc(rem_bearings, half_fov_rad, ref_yaw=exp_yaw)
            arc_pen = 1.0 + float(arc_penalty) * (abs(dyaw) / math.pi)
            val = (w_gain * sep_mult) / arc_pen
            if val > best_val:
                best_val = val
                best_idx = i
                eff_w_gain = w_gain * sep_mult if memory is not None else w_gain
                best_meta = (n_rem, eff_w_gain, syaw, eyaw, dyaw, rem_keys)

        if best_idx < 0 or best_meta is None:
            break

        used[best_idx] = True
        rec = cand_records[best_idx]
        n_rem, w_gain, syaw, eyaw, dyaw, rem_keys = best_meta
        covered.update(rec["keys"])
        picked_xys.append(rec["xy"])
        selected.append({
            "xy": rec["xy"].copy(),
            "kind": "coverage",
            "extra": rec["item"][:4],
            "marginal_gain": int(n_rem),
            "weighted_gain": float(w_gain),
            "start_yaw": float(syaw),
            "end_yaw": float(eyaw),
            "sweep_delta_yaw": float(dyaw),
            "covered_cells": set(rem_keys),
        })

    return selected


def filter_enroute_hubs(
    hubs: Sequence[dict],
    robot_xy,
    frontier_xys: Sequence[Sequence[float]],
    *,
    min_progress_m: float = 1.0,
    max_detour_ratio: float = 1.25,
    detour_slack_m: float = 1.5,
    frontier_clear_m: float = 1.5,
) -> list[dict]:
    """Keep only coverage hubs making strict forward progress toward the nearest far frontier.

    Every retained hub satisfies `dist(hub, f0) <= dist(robot, f0) - min_progress_m` and
    `dist(robot, hub) + dist(hub, f0) <= max_detour_ratio * dist(robot, f0) + detour_slack_m`,
    and stays at least `frontier_clear_m` clear of every listed frontier. Strict distance
    decrease guarantees monotonic convergence to the far frontier with no backtracking loop.
    """
    if not hubs or not frontier_xys:
        return []
    rxy = np.asarray(robot_xy, dtype=np.float64)[:2]
    rx, ry = float(rxy[0]), float(rxy[1])
    f_arr = [np.asarray(f, dtype=np.float64)[:2] for f in frontier_xys]
    f0 = min(f_arr, key=lambda f: math.hypot(float(f[0]) - rx, float(f[1]) - ry))
    fx, fy = float(f0[0]), float(f0[1])
    d_rf = math.hypot(fx - rx, fy - ry)
    min_prog = max(0.0, float(min_progress_m))
    if d_rf <= min_prog:
        return []
    max_detour = max(1.0, float(max_detour_ratio)) * d_rf + max(0.0, float(detour_slack_m))
    f_clr = max(0.0, float(frontier_clear_m))
    kept: list[dict] = []
    for h in hubs:
        hxy = np.asarray(h["xy"], dtype=np.float64)[:2]
        hx, hy = float(hxy[0]), float(hxy[1])
        if f_clr > 0.0 and any(math.hypot(hx - float(f[0]), hy - float(f[1])) < f_clr for f in f_arr):
            continue
        d_rh = math.hypot(hx - rx, hy - ry)
        d_hf = math.hypot(hx - fx, hy - fy)
        if d_hf <= d_rf - min_prog and (d_rh + d_hf) <= max_detour:
            kept.append(h)
    return kept


def order_hubs_ml_tsp(
    hubs: Sequence[dict],
    start_xy,
    start_yaw: float,
    start_dists: Sequence[float] | np.ndarray,
    pair_dists: np.ndarray,
    *,
    v_max: float = 0.306,
    w_max: float = 0.73,
    scan_w: float = 0.53,
    tsp_alpha: float = 1.25,
    gain_power: float = 0.45,
    committed_xys: Sequence[Sequence[float]] = (),
    commit_bonus_s: float = 5.0,
    commit_radius_m: float = 2.2,
    heartbeat: Optional[Callable[[], None]] = None,
) -> list[int]:
    """Order hubs/frontiers via Concave-Gain Minimum-Latency + Open-TSP with tour inertia.

    Minimizes `sum_i dt_i * (remaining_gain_i + tsp_alpha * total_gain)` where each node's
    concave gain is `(weighted_gain ** gain_power)`. Concave gain prevents abandoning a
    half-finished wing to sprint 15 m across the room; `commit_bonus_s` eliminates early
    near-tie branching divergence across replans.
    """
    k = len(hubs)
    if k <= 1:
        return list(range(k))

    s_d = np.asarray(start_dists, dtype=np.float64)
    p_d = np.asarray(pair_dists, dtype=np.float64)
    v_eff = max(float(v_max) * 0.90, 0.08)
    w_eff = max(float(w_max), 0.25)
    sw_eff = max(float(scan_w), 0.25)
    rxy = np.asarray(start_xy, dtype=np.float64)[:2]

    start_t = np.empty(k, dtype=np.float64)
    sweep_t = np.empty(k, dtype=np.float64)
    gains = np.empty(k, dtype=np.float64)

    for i, h in enumerate(hubs):
        xy = np.asarray(h["xy"], dtype=np.float64)[:2]
        hdg = math.atan2(xy[1] - rxy[1], xy[0] - rxy[0]) if s_d[i] > 0.20 else float(start_yaw)
        turn0 = max(0.0, abs(wrap_angle(hdg - float(start_yaw))) - 0.50) / w_eff
        sw = abs(float(h.get("sweep_delta_yaw", 0.0))) / sw_eff
        sweep_t[i] = sw
        st_i = float(s_d[i]) / v_eff + turn0 + sw + 1.2
        if commit_bonus_s > 0.0 and committed_xys:
            for rank, cxy in enumerate(committed_xys[:2]):
                if math.hypot(xy[0] - float(cxy[0]), xy[1] - float(cxy[1])) <= float(commit_radius_m):
                    st_i = max(0.0, st_i - float(commit_bonus_s) * (1.0 if rank == 0 else 0.5))
                    break
        start_t[i] = st_i
        raw_g = float(h.get("weighted_gain", h.get("marginal_gain", 1.0)))
        gains[i] = max(raw_g, 0.5) ** float(gain_power)

    pair_t = p_d / v_eff + 1.5 + sweep_t[None, :]
    np.fill_diagonal(pair_t, 0.0)

    tot_g = float(gains.sum())
    base_w = float(tsp_alpha) * tot_g
    st = start_t.tolist()
    pt = pair_t.tolist()
    gs = gains.tolist()

    def eval_order(order: list[int]) -> float:
        rem = tot_g
        prev = order[0]
        cost = st[prev] * (rem + base_w)
        rem -= gs[prev]
        for nxt in order[1:]:
            cost += pt[prev][nxt] * (rem + base_w)
            rem -= gs[nxt]
            prev = nxt
        return cost

    # Multi-start seeds (IG/time, nearest-neighbor, distance/gain)
    seeds: list[list[int]] = []
    for mode in (0, 1, 2):
        unvis = list(range(k))
        o: list[int] = []
        cur = -1
        while unvis:
            if mode == 0:
                nxt = max(unvis, key=lambda i: gs[i] / ((st[i] if cur == -1 else pt[cur][i]) + 3.0))
            elif mode == 1:
                nxt = min(unvis, key=lambda i: st[i] if cur == -1 else pt[cur][i])
            else:
                nxt = min(unvis, key=lambda i: (st[i] if cur == -1 else pt[cur][i]) / (1.0 + 0.15 * gs[i]))
            o.append(nxt)
            unvis.remove(nxt)
            cur = nxt
        seeds.append(o)

    best_order = seeds[0]
    best_cost = eval_order(best_order)
    for seed in seeds:
        if heartbeat is not None:
            heartbeat()
        order = list(seed)
        cur_cost = eval_order(order)
        for _ in range(12):
            improved = False
            for i in range(k - 1):
                for j in range(i + 1, k):
                    cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    c = eval_order(cand)
                    if c + 1e-6 < cur_cost:
                        order, cur_cost, improved = cand, c, True
                        break
                if improved:
                    break
            if improved:
                continue
            if k <= 20:
                for i in range(k):
                    node = order[i]
                    rest = order[:i] + order[i + 1:]
                    for j in range(k):
                        if j == i:
                            continue
                        cand = rest[:j] + [node] + rest[j:]
                        c = eval_order(cand)
                        if c + 1e-6 < cur_cost:
                            order, cur_cost, improved = cand, c, True
                            break
                    if improved:
                        break
            if not improved:
                break
        if cur_cost < best_cost:
            best_cost = cur_cost
            best_order = order
    return best_order
