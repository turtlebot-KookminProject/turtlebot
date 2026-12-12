"""Near unread compact-obstacle & protrusion head-on look-back (M2).

Pure occupancy-grid geometry, zero ROS imports, zero ground truth, zero wall-clock timers
(100% RTF-invariant). Designed to eliminate the "near but oblique / passed-by unlooked,
never revisited" failure mode in partnership with M1 (readable-only 45-deg seen/face
bookkeeping):

1. Identifies occupied boundary cells on compact obstacles (boxes, stands, columns,
   chairs <= 2.2 m span) UNION convex wall protrusions (pilasters, columns, sills)
   within `pass_radius_m` of the just-completed leg (`leg_start_xy -> robot_xy`).
2. Computes each boundary cell's outward unit normal directly from local 5x5 known-free
   neighbors (robust on small boxes and corners where structure-tensor normals fail) and
   quantizes to the same `face_bins` convention as `DemoAutopilot._face_sector`.
3. Filters out faces already observed in `seen_face` (exact face bin on self or 8-neighbors,
   matching M1's `seen_face_exact_self`) or retired in `view_exhausted`.
4. Priority 1 (`mode="turn_in_place"`, zero extra navigation stops): if an unread face is
   already viewable head-on (`incidence <= max_incidence_deg`, `dist in [in_place_min_m,
   in_place_max_m]`, clear 2-D LOS, outside current forward FOV), turn in place to face it.
5. Priority 2 (`mode="head_on_view"`, short head-on revisit): otherwise find the shortest
   safe geodesic detour (`<= max_detour_m`) to a head-on standoff (`0.95..1.55 m`,
   `angle in (0, +-18, +-32) deg`, passing `goal_mask_fn` clearance & clear 2-D LOS).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import ndimage

from osp_tb4.core import cells_to_world, geodesic_field, safe_grid

try:
    from hub_sweep import protrusion_obstacle_mask, wrap_angle
    from local_views import _compact_obstacle_mask
except ImportError:
    from .hub_sweep import protrusion_obstacle_mask, wrap_angle
    from .local_views import _compact_obstacle_mask


_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_BOX8 = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class CompactLookbackProposal:
    """Proposed in-place look-back or short head-on revisit for an unread compact face."""
    mode: str                         # "turn_in_place" or "head_on_view"
    xy: tuple[float, float]           # robot pose (turn_in_place) or nav goal (head_on_view)
    yaw: float                        # target heading facing face_xy (radians, map frame)
    turn_rad: float                   # signed turn from robot_yaw (meaningful for turn_in_place)
    face_xy: tuple[float, float]      # centroid of unread compact face cluster (map frame)
    face_bin: int                     # quantized outward normal bin in 0..face_bins-1
    done_key: tuple[float, float, int]
    dist_m: float                     # viewing distance from xy to face_xy
    detour_m: float                   # 0.0 for turn_in_place; geodesic path length for head_on_view
    incidence_deg: float              # viewing incidence angle vs outward face normal
    unseen_cells: int                 # number of unread exposed boundary grid cells in cluster


def _world_to_rc(points: np.ndarray, resolution: float, origin) -> tuple[np.ndarray, np.ndarray]:
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))[:, :2]
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    dx = pts[:, 0] - ox
    dy = pts[:, 1] - oy
    cols = np.floor((ca * dx + sa * dy) / resolution).astype(np.int32)
    rows = np.floor((-sa * dx + ca * dy) / resolution).astype(np.int32)
    return rows, cols


def point_to_occupied_box_clearance(
    points: np.ndarray,
    grid: np.ndarray,
    resolution: float,
    origin,
    *,
    max_query_m: float = 0.60,
    occ_thresh: int = 65,
) -> np.ndarray:
    """Exact geometric distance (m) from each continuous world point to the nearest occupied cell square.

    Each occupied cell `(r, c)` (`grid[r, c] >= occ_thresh`) spans `[c, c + 1] x [r, r + 1]` in
    continuous grid coordinates. Unlike cell-center `distanceTransform`, this accounts for both the
    continuous sub-cell position of the goal and the full `resolution x resolution` square extent
    of every occupied cell so a clearance floor (e.g. 0.34 m or 0.41 m) is never violated by
    grid discretization.
    """
    pts = np.atleast_2d(np.asarray(points, dtype=np.float64))[:, :2]
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    g = np.asarray(grid)
    h, w = g.shape[:2]
    res = float(resolution)
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    dx_w = pts[:, 0] - ox
    dy_w = pts[:, 1] - oy
    gc = (ca * dx_w + sa * dy_w) / res
    gr = (-sa * dx_w + ca * dy_w) / res
    occ = g >= int(occ_thresh)
    pad = max(2, int(math.ceil(float(max_query_m) / max(res, 1e-6))) + 2)
    out = np.full(n, float(max_query_m) + res, dtype=np.float64)

    for i in range(n):
        c_f, r_f = float(gc[i]), float(gr[i])
        ci, ri = int(math.floor(c_f)), int(math.floor(r_f))
        if not (0 <= ri < h and 0 <= ci < w):
            out[i] = 0.0
            continue
        if occ[ri, ci]:
            out[i] = 0.0
            continue
        r0 = max(0, ri - pad)
        r1 = min(h, ri + pad + 1)
        c0 = max(0, ci - pad)
        c1 = min(w, ci + pad + 1)
        sub_r, sub_c = np.nonzero(occ[r0:r1, c0:c1])
        if not len(sub_r):
            continue
        orows = (sub_r + r0).astype(np.float64)
        ocols = (sub_c + c0).astype(np.float64)
        ddx = np.maximum(0.0, np.maximum(ocols - c_f, c_f - (ocols + 1.0)))
        ddy = np.maximum(0.0, np.maximum(orows - r_f, r_f - (orows + 1.0)))
        out[i] = float(np.min(np.hypot(ddx, ddy))) * res
    return out


def _los_clear_to_face(
    grid: np.ndarray,
    resolution: float,
    origin,
    viewer_xy: np.ndarray,
    face_xy: np.ndarray,
    stop_short_m: float = 0.12,
) -> bool:
    """True iff the 2-D ray from `viewer_xy` to `face_xy` (stopping `stop_short_m` short) is free."""
    vx, vy = float(viewer_xy[0]), float(viewer_xy[1])
    fx, fy = float(face_xy[0]), float(face_xy[1])
    d = math.hypot(fx - vx, fy - vy)
    if d <= max(stop_short_m, resolution):
        return True
    t_end = max(0.05, (d - float(stop_short_m)) / d)
    steps = max(2, int(math.ceil((d * t_end) / max(resolution * 0.7, 1e-3))))
    ts = np.linspace(0.05, t_end, steps)
    xs = vx + ts * (fx - vx)
    ys = vy + ts * (fy - vy)
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    dx = xs - ox
    dy = ys - oy
    cols = np.floor((ca * dx + sa * dy) / resolution).astype(np.int32)
    rows = np.floor((-sa * dx + ca * dy) / resolution).astype(np.int32)
    h, w = grid.shape[:2]
    if not np.all((rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)):
        return False
    vals = grid[rows, cols]
    return bool(np.all((vals >= 0) & (vals < 65)))


def _sample_leg_tail(
    robot_xy: np.ndarray,
    leg_start_xy: Optional[Sequence[float]],
    max_leg_tail_m: float = 7.0,
    step_m: float = 0.50,
) -> np.ndarray:
    """Sample recent leg ending at `robot_xy` (clipped to last `max_leg_tail_m`)."""
    rxy = np.asarray(robot_xy, dtype=np.float64)[:2]
    if leg_start_xy is None:
        return rxy[None, :]
    sxy = np.asarray(leg_start_xy, dtype=np.float64)[:2]
    if not (np.all(np.isfinite(sxy)) and np.all(np.isfinite(rxy))):
        return rxy[None, :]
    delta = sxy - rxy
    dist = float(np.linalg.norm(delta))
    if dist < 0.15:
        return rxy[None, :]
    if dist > max_leg_tail_m:
        sxy = rxy + delta * (max_leg_tail_m / dist)
        dist = max_leg_tail_m
    n = max(2, int(math.ceil(dist / max(step_m, 0.15))) + 1)
    ts = np.linspace(0.0, 1.0, n)[:, None]
    return rxy[None, :] * (1.0 - ts) + sxy[None, :] * ts


def _is_done(
    face_xy: tuple[float, float],
    face_bin: int,
    done_keys: Sequence[tuple[float, float, int]],
    radius_m: float = 0.55,
) -> bool:
    if not done_keys:
        return False
    fx, fy = face_xy
    r2 = radius_m * radius_m
    for rec in done_keys:
        if len(rec) != 3:
            continue
        dx_m, dy_m, db = rec
        if int(db) == int(face_bin):
            ddx = fx - float(dx_m)
            ddy = fy - float(dy_m)
            if ddx * ddx + ddy * ddy <= r2:
                return True
    return False


def _cell_face_seen(
    kx: int,
    ky: int,
    face_bin: int,
    seen_face: Optional[dict],
    view_exhausted: Optional[set],
    seen_cells: Optional[set],
    face_bins: int,
) -> bool:
    """Exact M1 seen check: `(kx, ky)` exhausted OR exact `1 << face_bin` in self/8-neighbors."""
    if view_exhausted and (kx, ky) in view_exhausted:
        return True
    if face_bins > 0 and seen_face is not None:
        bit = 1 << int(face_bin)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if seen_face.get((kx + dx, ky + dy), 0) & bit:
                    return True
        return False
    if seen_cells:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (kx + dx, ky + dy) in seen_cells:
                    return True
    return False


def _tiny_obstacle_mask(grid: np.ndarray, resolution: float, min_span_m: float, min_cells: int) -> np.ndarray:
    """Occupied connected components smaller than a real marker host (e.g. 0.045 m desk legs / mullions)."""
    occ = np.asarray(grid) >= 65
    out = np.zeros_like(occ, dtype=bool)
    min_sp = max(0.0, float(min_span_m))
    min_c = max(1, int(min_cells))
    if not np.any(occ) or (min_sp <= 0.0 and min_c <= 3):
        return out
    labels, n = ndimage.label(occ, structure=_BOX8)
    if n == 0:
        return out
    slices = ndimage.find_objects(labels)
    tiny = np.zeros(n + 1, dtype=bool)
    for lbl, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        r_sl, c_sl = sl
        span_m = max(r_sl.stop - r_sl.start, c_sl.stop - c_sl.start) * resolution
        cnt = int(np.count_nonzero(labels[sl] == lbl))
        if (min_sp > 0.0 and span_m + 1e-9 < min_sp) or cnt < min_c:
            tiny[lbl] = True
    if np.any(tiny):
        out = tiny[labels]
    return out


def _confirmed_host_entries(
    grid: np.ndarray,
    resolution: float,
    origin,
    confirmed_xys: Sequence[Sequence[float]],
    *,
    max_span_m: float = 2.2,
    snap_radius_m: float = 0.30,
) -> list[tuple[np.ndarray, float, float, Optional[int]]]:
    """Per-confirmed-marker compact host footprints: `[(host_mask, mx, my, face_bin_or_None), ...]`.

    Uses each confirmed marker's connected occupied compact host footprint (`<= max_span_m`,
    never suppressing long room walls and never crossing empty space onto adjacent hosts).
    Callers then suppress only faces on that host within `confirmed_face_radius_m` (~0.60 m)
    of the confirmed marker's map position, keeping other faces of a large host eligible.
    """
    g = np.asarray(grid)
    occ = g >= 65
    if not confirmed_xys or not np.any(occ):
        return []
    h, w = g.shape[:2]
    res = float(resolution)
    if res <= 0.0:
        return []
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)

    labels8, n8 = ndimage.label(occ, structure=_BOX8)
    slices8 = ndimage.find_objects(labels8) if n8 > 0 else []
    labels4, n4 = ndimage.label(occ)  # strict 4-conn fallback for wall-adjacent boxes
    slices4 = ndimage.find_objects(labels4) if n4 > 0 else []

    pad = max(1, int(math.ceil(float(snap_radius_m) / res)) + 1)
    r2_lim = (float(snap_radius_m) / res) ** 2
    max_sp = float(max_span_m)
    entries: list[tuple[np.ndarray, float, float, Optional[int]]] = []
    mask_cache: dict[tuple[int, int], np.ndarray] = {}

    for pt in confirmed_xys:
        if pt is None or len(pt) < 2:
            continue
        mx, my = float(pt[0]), float(pt[1])
        if not (math.isfinite(mx) and math.isfinite(my)):
            continue
        m_bin: Optional[int] = None
        if len(pt) >= 3 and pt[2] is not None:
            try:
                m_bin = int(pt[2])
            except (TypeError, ValueError):
                m_bin = None
        dx = mx - ox
        dy = my - oy
        cf = (ca * dx + sa * dy) / res
        rf = (-sa * dx + ca * dy) / res
        ci, ri = int(math.floor(cf)), int(math.floor(rf))
        r0 = max(0, ri - pad)
        r1 = min(h, ri + pad + 1)
        c0 = max(0, ci - pad)
        c1 = min(w, ci + pad + 1)
        if r0 >= r1 or c0 >= c1:
            continue
        sub_r, sub_c = np.nonzero(occ[r0:r1, c0:c1])
        if not len(sub_r):
            continue
        orows = sub_r + r0
        ocols = sub_c + c0
        d2 = (orows + 0.5 - rf) ** 2 + (ocols + 0.5 - cf) ** 2
        best = int(np.argmin(d2))
        if float(d2[best]) > r2_lim + 1e-9:
            continue
        br, bc = int(orows[best]), int(ocols[best])
        chosen_key = None
        chosen_sl = None
        chosen_labels = None
        lbl8 = int(labels8[br, bc])
        if lbl8 > 0 and lbl8 - 1 < len(slices8) and slices8[lbl8 - 1] is not None:
            r_sl, c_sl = slices8[lbl8 - 1]
            span8 = max(r_sl.stop - r_sl.start, c_sl.stop - c_sl.start) * res
            if span8 <= max_sp + 1e-9:
                chosen_key = (8, lbl8)
                chosen_sl = slices8[lbl8 - 1]
                chosen_labels = labels8
        if chosen_key is None:
            lbl4 = int(labels4[br, bc])
            if lbl4 > 0 and lbl4 - 1 < len(slices4) and slices4[lbl4 - 1] is not None:
                r_sl, c_sl = slices4[lbl4 - 1]
                span4 = max(r_sl.stop - r_sl.start, c_sl.stop - c_sl.start) * res
                if span4 <= max_sp + 1e-9:
                    chosen_key = (4, lbl4)
                    chosen_sl = slices4[lbl4 - 1]
                    chosen_labels = labels4
        if chosen_key is None:
            continue
        hmask = mask_cache.get(chosen_key)
        if hmask is None:
            hmask = np.zeros_like(occ, dtype=bool)
            hmask[chosen_sl] = (chosen_labels[chosen_sl] == chosen_key[1])
            mask_cache[chosen_key] = hmask
        entries.append((hmask, mx, my, m_bin))
    return entries


def _confirmed_host_mask(
    grid: np.ndarray,
    resolution: float,
    origin,
    confirmed_xys: Sequence[Sequence[float]],
    *,
    max_span_m: float = 2.2,
    snap_radius_m: float = 0.30,
) -> np.ndarray:
    """Union mask of compact host components belonging to already-confirmed markers."""
    occ = np.asarray(grid) >= 65
    out = np.zeros_like(occ, dtype=bool)
    for hmask, _mx, _my, _mb in _confirmed_host_entries(
        grid, resolution, origin, confirmed_xys,
        max_span_m=max_span_m, snap_radius_m=snap_radius_m,
    ):
        out |= hmask
    return out


def _extract_unread_compact_faces(
    grid: np.ndarray,
    resolution: float,
    origin,
    leg_pts: np.ndarray,
    *,
    seen_face: Optional[dict],
    view_exhausted: Optional[set],
    seen_cells: Optional[set],
    cell_size: float,
    face_bins: int,
    pass_radius_m: float,
    min_face_cells: int,
    max_span_m: float,
    done_keys: Sequence[tuple[float, float, int]],
    free_boundary_normals: bool = False,
    min_host_span_m: float = 0.0,
    min_host_cells: int = 3,
    compact_host_conn4: bool = False,
    confirmed_marker_xys: Sequence[Sequence[float]] = (),
    confirmed_face_radius_m: float = 0.60,
) -> list[dict]:
    """Extract unread exposed faces on compact obstacles UNION wall protrusions near `leg_pts`."""
    g = np.asarray(grid)
    occ = g >= 65
    if not np.any(occ):
        return []
    free = (g >= 0) & (g < 65)
    if not np.any(free):
        return []

    eff_min_cells = max(3, int(min_host_cells))
    eff_min_span = max(0.0, float(min_host_span_m))
    use_host_filter = eff_min_span > 0.0 or eff_min_cells > 3
    cm = _compact_obstacle_mask(
        g, resolution, max_span_m=max_span_m, min_cells=eff_min_cells,
        dilate_cells=1, min_span_m=eff_min_span,
        connectivity=4 if compact_host_conn4 else (8 if use_host_filter else 4),
    )
    pm = protrusion_obstacle_mask(g, resolution, window_m=1.15, free_thresh=0.56, dilate_cells=1)
    if cm is None and pm is None:
        return []
    cm_occ = (occ & cm) if cm is not None else np.zeros_like(occ)
    if cm is None:
        interest = occ & pm
    elif pm is None:
        interest = cm_occ
    else:
        interest = occ & (cm | pm)
    if eff_min_span > 0.0 or eff_min_cells > 3:
        # Exclude freestanding tiny obstacles (< min_host_span_m or < min_host_cells, e.g. 0.045 m
        # desk legs & window mullions) from BOTH cm and pm, while preserving wall-attached protrusions.
        tiny_occ = _tiny_obstacle_mask(g, resolution, eff_min_span, eff_min_cells)
        if np.any(tiny_occ):
            interest = interest & (~tiny_occ)
            cm_occ = cm_occ & (~tiny_occ)
    if not np.any(interest):
        return []

    # Exposed occupied boundary cells (4-adjacent to known free space)
    boundary = interest & ndimage.binary_dilation(free, structure=_CROSS4)
    b_rows, b_cols = np.nonzero(boundary)
    if not len(b_rows):
        return []

    b_xy = cells_to_world(b_rows, b_cols, resolution, origin)
    # Distance to closest sample along recent leg
    d2 = np.min(
        (b_xy[:, 0:1] - leg_pts[None, :, 0]) ** 2 + (b_xy[:, 1:2] - leg_pts[None, :, 1]) ** 2,
        axis=1,
    )
    near = d2 <= float(pass_radius_m) ** 2
    if not np.any(near):
        return []

    b_rows = b_rows[near]
    b_cols = b_cols[near]
    b_xy = b_xy[near]
    b_cm = cm_occ[b_rows, b_cols]

    # Compute local outward normal from 5x5 inverse-distance-squared weighted free neighbors
    h, w = g.shape[:2]
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    free_f = free.astype(np.float32)

    offsets = []
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            wt = 1.0 / float(dr * dr + dc * dc)
            offsets.append((dr, dc, wt))

    n_pts = len(b_rows)
    nc = np.zeros(n_pts, dtype=np.float64)
    nr = np.zeros(n_pts, dtype=np.float64)
    for dr, dc, wt in offsets:
        rr = b_rows + dr
        cc = b_cols + dc
        ins = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
        if np.any(ins):
            fval = np.zeros(n_pts, dtype=np.float64)
            fval[ins] = free_f[rr[ins], cc[ins]]
            nc += fval * (dc * wt)
            nr += fval * (dr * wt)

    mag = np.hypot(nc, nr)
    valid_n = mag >= 0.35

    rows_parts = []
    cols_parts = []
    xy_parts = []
    nc_parts = []
    nr_parts = []
    cm_parts = []
    if np.any(valid_n):
        rows_parts.append(b_rows[valid_n])
        cols_parts.append(b_cols[valid_n])
        xy_parts.append(b_xy[valid_n])
        nc_parts.append(nc[valid_n] / mag[valid_n])
        nr_parts.append(nr[valid_n] / mag[valid_n])
        cm_parts.append(b_cm[valid_n])

    if free_boundary_normals and np.any(~valid_n):
        # Thin 1-pixel panels (desk_panel / partition) have symmetric free cells on both sides,
        # cancelling occupied-cell normals to mag < 0.35. Emit each 4-adjacent free side with
        # its exact outward signed unit normal (dc, dr) so both sides cluster independently.
        bad = ~valid_n
        br_b, bc_b, bxy_b, bcm_b = b_rows[bad], b_cols[bad], b_xy[bad], b_cm[bad]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr = br_b + dr
            cc = bc_b + dc
            ins = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
            if not np.any(ins):
                continue
            f_hit = np.zeros(len(br_b), dtype=bool)
            f_hit[ins] = free[rr[ins], cc[ins]]
            if np.any(f_hit):
                cnt = int(np.count_nonzero(f_hit))
                rows_parts.append(br_b[f_hit])
                cols_parts.append(bc_b[f_hit])
                xy_parts.append(bxy_b[f_hit])
                nc_parts.append(np.full(cnt, float(dc), dtype=np.float64))
                nr_parts.append(np.full(cnt, float(dr), dtype=np.float64))
                cm_parts.append(bcm_b[f_hit])

    if not rows_parts:
        return []

    b_rows = np.concatenate(rows_parts)
    b_cols = np.concatenate(cols_parts)
    b_xy = np.vstack(xy_parts)
    nc = np.concatenate(nc_parts)
    nr = np.concatenate(nr_parts)
    b_cm = np.concatenate(cm_parts)
    # Rotate grid-frame normal (dcol, drow) into map frame (dx, dy)
    nx = ca * nc - sa * nr
    ny = sa * nc + ca * nr

    fb = max(1, int(face_bins))
    n_ang = np.arctan2(ny, nx)
    bins = np.floor(n_ang / (2.0 * math.pi) * fb + 0.5).astype(int) % fb
    kxs = np.floor(b_xy[:, 0] / float(cell_size)).astype(int)
    kys = np.floor(b_xy[:, 1] / float(cell_size)).astype(int)

    conf_entries = (
        _confirmed_host_entries(g, resolution, origin, confirmed_marker_xys, max_span_m=max_span_m)
        if confirmed_marker_xys
        else ()
    )
    conf_r2 = max(0.0, float(confirmed_face_radius_m)) ** 2

    # Filter out already-seen (exact bin), exhausted, or confirmed-marker local faces
    keep_idx = []
    for i in range(len(b_rows)):
        bin_i = int(bins[i])
        if _cell_face_seen(int(kxs[i]), int(kys[i]), bin_i, seen_face, view_exhausted, seen_cells, face_bins):
            continue
        if conf_entries:
            r_i, c_i = int(b_rows[i]), int(b_cols[i])
            bx_i, by_i = float(b_xy[i, 0]), float(b_xy[i, 1])
            suppressed = False
            for hmask, mx, my, _m_bin in conf_entries:
                if not hmask[r_i, c_i]:
                    continue
                if conf_r2 > 0.0 and ((bx_i - mx) ** 2 + (by_i - my) ** 2 <= conf_r2):
                    suppressed = True
                    break
            if suppressed:
                continue
        keep_idx.append(i)
    if len(keep_idx) < int(min_face_cells):
        return []

    keep_arr = np.asarray(keep_idx, dtype=np.int32)
    u_rows = b_rows[keep_arr]
    u_cols = b_cols[keep_arr]
    u_xy = b_xy[keep_arr]
    u_nx = nx[keep_arr]
    u_ny = ny[keep_arr]
    u_bins = bins[keep_arr]
    u_cm = b_cm[keep_arr]

    # Group unread cells into 8-connected components per face_bin using a tiny bounding-box crop
    r_min, r_max = int(u_rows.min()), int(u_rows.max())
    c_min, c_max = int(u_cols.min()), int(u_cols.max())
    ch = r_max - r_min + 1
    cw = c_max - c_min + 1

    clusters: list[dict] = []
    for b_val in np.unique(u_bins).tolist():
        sel = np.flatnonzero(u_bins == b_val)
        if len(sel) < int(min_face_cells):
            continue
        mask = np.zeros((ch, cw), dtype=bool)
        mask[u_rows[sel] - r_min, u_cols[sel] - c_min] = True
        lbl, n_comp = ndimage.label(mask, structure=_BOX8)
        if n_comp == 0:
            continue
        comp_ids = lbl[u_rows[sel] - r_min, u_cols[sel] - c_min]
        for cid in range(1, n_comp + 1):
            members = sel[comp_ids == cid]
            if len(members) < int(min_face_cells):
                continue
            c_xy = u_xy[members].mean(axis=0)
            mnx = float(u_nx[members].mean())
            mny = float(u_ny[members].mean())
            mnorm = math.hypot(mnx, mny)
            if mnorm < 0.25:
                continue
            mnx /= mnorm
            mny /= mnorm
            face_xy = (float(c_xy[0]), float(c_xy[1]))
            if _is_done(face_xy, int(b_val), done_keys):
                continue
            clusters.append(
                dict(
                    face_xy=face_xy,
                    normal=(mnx, mny),
                    face_bin=int(b_val),
                    done_key=(round(face_xy[0], 2), round(face_xy[1], 2), int(b_val)),
                    unseen_cells=int(len(members)),
                    is_compact=bool(np.mean(u_cm[members]) >= 0.5),
                )
            )
    return clusters


def find_compact_lookback(
    grid: np.ndarray,
    resolution: float,
    origin,
    robot_xy: Sequence[float],
    robot_yaw: float,
    leg_start_xy: Optional[Sequence[float]] = None,
    *,
    scene: Optional[np.ndarray] = None,
    seen_face: Optional[dict] = None,
    view_exhausted: Optional[set] = None,
    seen_cells: Optional[set] = None,
    cell_size: float = 0.15,
    face_bins: int = 8,
    done_keys: Sequence[tuple[float, float, int]] = (),
    allow_turn: bool = True,
    allow_nav: bool = True,
    pass_radius_m: float = 2.5,
    in_place_min_m: float = 0.80,
    in_place_max_m: float = 3.0,
    max_incidence_deg: float = 42.0,
    fov_skip_deg: float = 22.0,
    max_detour_m: float = 3.8,
    nav_clearance_m: float = 0.30,
    goal_mask_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    fallback_goal_mask_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    path_filter_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    min_face_cells: int = 2,
    max_span_m: float = 2.2,
    max_leg_tail_m: float = 7.0,
    standoffs_m: Sequence[float] = (1.30, 1.10, 1.55, 0.95, 1.75, 0.88),
    view_angles_deg: Sequence[float] = (0.0, -15.0, 15.0, -28.0, 28.0),
    off_axis_angles_deg: Sequence[float] = (-36.0, 36.0, -42.0, 42.0),
    free_boundary_normals: bool = False,
    prioritize_compact: bool = False,
    min_host_span_m: float = 0.0,
    min_host_cells: int = 3,
    compact_host_conn4: bool = False,
    confirmed_marker_xys: Sequence[Sequence[float]] = (),
    confirmed_face_radius_m: float = 0.60,
) -> Optional[CompactLookbackProposal]:
    """Find the best in-place look-back or short head-on revisit for a passed-by compact face.

    Returns a `CompactLookbackProposal` or `None` if no unread compact/protrusion face
    requires a look-back.
    """
    if not (allow_turn or allow_nav):
        return None
    rxy = np.asarray(robot_xy, dtype=np.float64)[:2]
    ryaw = float(robot_yaw)
    los_grid = np.asarray(scene) if scene is not None else np.asarray(grid)
    leg_pts = _sample_leg_tail(rxy, leg_start_xy, max_leg_tail_m=max_leg_tail_m)

    clusters = _extract_unread_compact_faces(
        grid,
        resolution,
        origin,
        leg_pts,
        seen_face=seen_face,
        view_exhausted=view_exhausted,
        seen_cells=seen_cells,
        cell_size=cell_size,
        face_bins=face_bins,
        pass_radius_m=pass_radius_m,
        min_face_cells=min_face_cells,
        max_span_m=max_span_m,
        done_keys=done_keys,
        free_boundary_normals=free_boundary_normals,
        min_host_span_m=min_host_span_m,
        min_host_cells=min_host_cells,
        compact_host_conn4=compact_host_conn4,
        confirmed_marker_xys=confirmed_marker_xys,
        confirmed_face_radius_m=confirmed_face_radius_m,
    )
    if not clusters:
        return None

    cos_floor = math.cos(math.radians(float(max_incidence_deg)))
    fov_skip_rad = math.radians(float(fov_skip_deg))

    # Priority 1: zero-nav-stop in-place turn if robot is already at a readable head-on position
    if allow_turn:
        best_turn_rank = None
        best_turn: Optional[CompactLookbackProposal] = None
        for cl in clusters:
            fx, fy = cl["face_xy"]
            nx, ny = cl["normal"]
            vx = float(rxy[0]) - fx
            vy = float(rxy[1]) - fy
            dist = math.hypot(vx, vy)
            if not (float(in_place_min_m) <= dist <= float(in_place_max_m)):
                continue
            cos_inc = (vx * nx + vy * ny) / max(dist, 1e-9)
            if cos_inc < cos_floor:
                continue
            bearing = math.atan2(fy - float(rxy[1]), fx - float(rxy[0]))
            turn = wrap_angle(bearing - ryaw)
            if abs(turn) < fov_skip_rad:
                continue
            if not _los_clear_to_face(los_grid, resolution, origin, rxy, np.array([fx, fy])):
                continue
            inc_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_inc))))
            # Prefer true compact furniture ahead of wall protrusions when prioritize_compact=True,
            # then crisp Tier-2 range (<= 2.25 m), smallest turn, closer.
            pri = 0 if (not prioritize_compact or cl.get("is_compact", False)) else 1
            rank = (pri, 1 if dist > 2.25 else 0, abs(turn), dist)
            if best_turn_rank is None or rank < best_turn_rank:
                best_turn_rank = rank
                best_turn = CompactLookbackProposal(
                    mode="turn_in_place",
                    xy=(float(rxy[0]), float(rxy[1])),
                    yaw=float(wrap_angle(bearing)),
                    turn_rad=float(turn),
                    face_xy=(fx, fy),
                    face_bin=cl["face_bin"],
                    done_key=cl["done_key"],
                    dist_m=float(dist),
                    detour_m=0.0,
                    incidence_deg=float(inc_deg),
                    unseen_cells=cl["unseen_cells"],
                )
        if best_turn is not None:
            return best_turn

    # Priority 2: short safe geodesic head-on revisit (computed on `los_grid`, i.e. raised-augmented
    # scene when provided, so raised barriers disconnect unreachable viewpoints!)
    if not allow_nav:
        return None

    reachable = safe_grid(los_grid, resolution, rxy, origin, clearance=float(nav_clearance_m))
    if not np.any(reachable):
        return None
    path_dist = geodesic_field(reachable, resolution, origin, rxy)
    h, w = los_grid.shape[:2]

    # Sort closest unread faces first (with true compact furniture ahead of wall protrusions
    # when prioritize_compact=True so walls cannot evict compact hosts from top 8)
    if prioritize_compact:
        clusters.sort(
            key=lambda c: (
                0 if c.get("is_compact", False) else 1,
                math.hypot(c["face_xy"][0] - float(rxy[0]), c["face_xy"][1] - float(rxy[1])),
            )
        )
    else:
        clusters.sort(key=lambda c: math.hypot(c["face_xy"][0] - float(rxy[0]), c["face_xy"][1] - float(rxy[1])))
    top_clusters = clusters[:8]

    def _eval_cluster_candidates(cl, angles_deg_seq, mask_fn):
        fx, fy = cl["face_xy"]
        nx, ny = cl["normal"]
        base_ang = math.atan2(ny, nx)
        fxy_arr = np.array([fx, fy], dtype=np.float64)
        cands = []
        cand_meta = []
        for ang_deg in angles_deg_seq:
            a_rad = math.radians(float(ang_deg))
            ca_v = math.cos(base_ang + a_rad)
            sa_v = math.sin(base_ang + a_rad)
            for st in standoffs_m:
                st_f = float(st)
                cands.append((fx + st_f * ca_v, fy + st_f * sa_v))
                cand_meta.append((st_f, abs(float(ang_deg))))
        if not cands:
            return []
        cand_arr = np.asarray(cands, dtype=np.float64)
        rows, cols = _world_to_rc(cand_arr, resolution, origin)
        inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        if not np.any(inside):
            return []
        ok = np.zeros(len(cands), dtype=bool)
        idx_in = np.flatnonzero(inside)
        r_in, c_in = rows[idx_in], cols[idx_in]
        p_in = path_dist[r_in, c_in]
        ok[idx_in] = reachable[r_in, c_in] & np.isfinite(p_in) & (p_in >= 0.25) & (p_in <= float(max_detour_m))
        if not np.any(ok):
            return []
        if mask_fn is not None:
            ok_idx = np.flatnonzero(ok)
            ok[ok_idx] = np.asarray(mask_fn(cand_arr[ok_idx]), dtype=bool)
        if not np.any(ok):
            return []
        if path_filter_fn is not None:
            ok_idx = np.flatnonzero(ok)
            ok[ok_idx] = np.asarray(path_filter_fn(cand_arr[ok_idx]), dtype=bool)
        if not np.any(ok):
            return []
        valid = []
        for ci in np.flatnonzero(ok).tolist():
            cx, cy = float(cand_arr[ci, 0]), float(cand_arr[ci, 1])
            if not _los_clear_to_face(los_grid, resolution, origin, np.array([cx, cy]), fxy_arr):
                continue
            st_f, inc_deg = cand_meta[ci]
            pm_dist = float(path_dist[rows[ci], cols[ci]])
            valid.append((cx, cy, st_f, inc_deg, pm_dist))
        return valid

    # Global 3-tier strict-first cascade across ALL candidate faces:
    #   Tier 1: crisp head-on (<=28 deg) at primary clearance (0.41 m) across all faces
    #   Tier 2: off-axis (36..42 deg, <=45 deg) at primary clearance (0.41 m) across all faces
    #   Tier 3: narrow-window fallback clearance (0.34 m) ONLY if zero primary-clearance poses exist on ANY face!
    tier_specs: list[tuple[Sequence[float], Optional[Callable[[np.ndarray], np.ndarray]]]] = [
        (view_angles_deg, goal_mask_fn),
    ]
    if off_axis_angles_deg:
        tier_specs.append((off_axis_angles_deg, goal_mask_fn))
    if fallback_goal_mask_fn is not None:
        tier_specs.append((tuple(view_angles_deg) + tuple(off_axis_angles_deg), fallback_goal_mask_fn))

    for angles_seq, mask_fn in tier_specs:
        best_nav_key = None
        best_nav: Optional[CompactLookbackProposal] = None
        for cl in top_clusters:
            fx, fy = cl["face_xy"]
            pri = 0 if (not prioritize_compact or cl.get("is_compact", False)) else 1
            for cx, cy, st_f, inc_deg, pm_dist in _eval_cluster_candidates(cl, angles_seq, mask_fn):
                nav_key = (pri, pm_dist + 0.45 * math.radians(inc_deg))
                if best_nav_key is not None and nav_key >= best_nav_key:
                    continue
                view_yaw = wrap_angle(math.atan2(fy - cy, fx - cx))
                best_nav_key = nav_key
                best_nav = CompactLookbackProposal(
                    mode="head_on_view",
                    xy=(cx, cy),
                    yaw=float(view_yaw),
                    turn_rad=float(wrap_angle(view_yaw - ryaw)),
                    face_xy=(fx, fy),
                    face_bin=cl["face_bin"],
                    done_key=cl["done_key"],
                    dist_m=float(st_f),
                    detour_m=float(pm_dist),
                    incidence_deg=float(inc_deg),
                    unseen_cells=cl["unseen_cells"],
                )
        if best_nav is not None:
            return best_nav

    return None
