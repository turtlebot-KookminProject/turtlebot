"""NFLB ("No Face Left Behind") Tail Sweep Planner.

Pure occupancy-grid geometry + directional per-normal-bin camera visibility.
Zero ROS imports, zero ground truth, zero world names, zero wall-clock timers
(100% RTF-invariant).

Real-SLAM engineering invariants (W2b 7-failure audit + W4b offline replay validator):
1. Directional per-normal-bin visibility `(kx, ky, normal_bin)`:
   A boundary face cell counts as seen ONLY when observed from a camera pose at
   readable range <= 4.3 m, incidence <= 60 deg (front side of outward normal),
   projected 0.10 m marker quad fully inside FOV with >= 22 px edges, and clear
   2-D line of sight treating BOTH occupied (>= 65) and unknown (< 0) as opaque
   (`grid != 0` opaque). Never consults isotropic `visibility_memory.seen` (`seen_xy`).
2. Candidate faces include BOTH `occupied (>= 65) -> free (0)` AND `unknown (-1) -> free (0)`
   shadow/frontier boundaries (essential on real SLAM maps where grazing LiDAR rays
   leave unknown-shadow edges on unvisited back faces of boxes and columns),
   grouped into ~0.5 m face patches with 2 strict priority tiers:
   - Tier 1 (Interior obstacles FIRST): isolated obstacles, wall-adjacent boxes,
     protruding columns/sills, interior partitions/panels, unknown shadow edges.
   - Tier 2 (Outer perimeter walls ONLY AFTER Tier 1 is covered): flat outer room
     perimeter boundary runs with inward normal and no free space behind.
   No `min_gain`, `min_face_cells`, or detour cap in tail mode.
3. View-pose clearance uses the raised-layer-augmented occupancy grid (`scene_grid`)
   with a 1-pixel array-border EDT guard (catching clipped map edges and above-LiDAR
   overhangs), preferring `>= 0.42 m` clearance (floor `>= 0.34 m`).
4. Planning uses conservative margins (`56 deg` incidence vs `60 deg` acceptance limit,
   `>= 0.68 m` standoff framing low `z = 0.08-0.10 m` markers vertically, `CAM_BACK = 0.0596 m`),
   relaxing per-patch to `(0.45 m, 60 deg)` only if zero margin poses exist.
5. Greedy Set Cover FIRST, then 2-opt (+ Or-opt) Open TSP over the chosen poses
   using 8-connected geodesic Dijkstra distances.
6. Tour persistence: executes the remaining planned Open-TSP tour in order, skipping
   poses whose target patches became seen in transit, and re-plans ONLY when the tour
   is empty, a pose fails or becomes unreachable/blocked, or new SLAM free/occupied
   cells appear.
"""
import math
import time
import zlib
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from osp_tb4.core import cells_to_world

try:
    from hub_sweep import compute_minimal_arc, minimal_arc_headings, wrap_angle
except ImportError:
    from .hub_sweep import compute_minimal_arc, minimal_arc_headings, wrap_angle


_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_BOX8 = np.ones((3, 3), dtype=bool)

DEFAULT_FX = 1018.552
DEFAULT_FY = 1018.552
DEFAULT_CX = 640.0
DEFAULT_CY = 360.0
DEFAULT_WIDTH_PX = 1280
DEFAULT_HEIGHT_PX = 720
CAM_BACK_M = 0.0596
CAM_Z_M = 0.24353
MARKER_REF_Z_M = 0.19
FOV_MARGIN_PX = 3.0
# Item C (flag `latency_order_deterministic_enabled`, default OFF): work units per nominal deadline ms
# and the per-call wall-clock safety ceiling of the deterministic min-latency order (see
# _optimize_min_latency_order_work_budget). Calibration (hillclimb/analysis/oracle_diag_hard3/itemC, 503
# real-scale calls from 127 NFLB plans): an idle Xeon Gold 5120 evaluates ~1.0k units/ms on the 12.5 ms LFO
# calls (so the wall deadline stops at ~12.7k units), while convergence needs median 42.9k / max 180.8k.
# 16000 units/ms gives 128k / 200k / 400k units at the 8 / 12.5 / 25 ms sites: every captured call converges.
LATENCY_ORDER_UNITS_PER_MS_DEFAULT = 16000.0
LATENCY_ORDER_SAFETY_WALL_MS_DEFAULT = 250.0
# Nominal host deadlines (ms) of every optimize_min_latency_order call site in plan_tour (prefix 8 / 25,
# LFO 12.5, unbudgeted 25). Each derived work budget must be an exact positive integer (<= 2**53).
LATENCY_ORDER_NOMINAL_MS = (8.0, 12.5, 25.0)
# L1 (flag `replan_continuity_enabled`, default OFF): replan reasons repaired in place instead of a full
# re-solve, and the most tour poses one repair may drop (the failed head popped by mark_pose_failed counts)
# before it falls back to the full re-solve.
REPLAN_CONTINUITY_REASONS = ("pose_failed", "pose_unreachable", "new_map_growth_90s")
REPLAN_CONTINUITY_MAX_DROPS = 3
# L2 (flag `near_stop_merge_enabled`, default OFF): a next stop at most this far from the current stop is
# merged into the current arrival scan (extra headings) when EVERY one of its unseen target patches would
# become seen from here (same quad_readable + LOS model as observe_camera); at most this many headings.
NEAR_STOP_MERGE_MAX_M = 1.0
NEAR_STOP_MERGE_MAX_HEADINGS = 2
# L3 (flag `turn_aware_leg_cost_enabled`, default OFF): seconds per radian of in-place rotation added to
# each min-latency order leg (depart turn at the stop + arrive turn at the next stop). Fit on the round-2
# real-sim legs (hillclimb/analysis/oracle_diag_hard3): rotate_s ~= -0.5 + 1.6 * (depart + arrive) rad.
TURN_COST_S_PER_RAD_DEFAULT = 1.6
LATENCY_ORDER_MAX_WORK_UNITS = 2 ** 53


def latency_order_work_budgets(units_per_ms, nominal_ms=LATENCY_ORDER_NOMINAL_MS) -> dict:
    """{nominal_ms: round(nominal_ms * units_per_ms)} for each call-site deadline; ValueError unless every
    budget is a finite integer in [1, LATENCY_ORDER_MAX_WORK_UNITS] (e.g. 1e308 overflows, 0.001 rounds to 0)."""
    try:
        upm = float(units_per_ms)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"latency_order_units_per_ms must be a number, got {units_per_ms!r}") from exc
    if not math.isfinite(upm) or upm <= 0.0:
        raise ValueError(f"latency_order_units_per_ms must be finite and > 0.0, got {upm!r}")
    out: dict = {}
    for ms in nominal_ms:
        raw = float(ms) * upm
        if not math.isfinite(raw):
            raise ValueError(f"latency_order work budget for {float(ms)} ms is not finite (units_per_ms={upm!r})")
        units = int(round(raw))
        if not (1 <= units <= LATENCY_ORDER_MAX_WORK_UNITS):
            raise ValueError(
                f"latency_order work budget for {float(ms)} ms must be in [1, 2**53] units, got {units} "
                f"(units_per_ms={upm!r})"
            )
        out[float(ms)] = units
    return out


@dataclass(frozen=True)
class NflbPatch:
    """An unseen ~0.5 m directional face patch extracted from SLAM boundaries."""
    xy: tuple[float, float]
    normal: tuple[float, float]
    face_bin: int
    tier: int
    cell_keys: tuple[tuple[int, int], ...]
    cell_count: int
    is_unknown_edge: bool = False
    kind: str = "interior_long"   # "compact" | "interior_long" | "shadow" | "wall"
    weight: float = 1.0


@dataclass(frozen=True)
class NflbPose:
    """A safe, reachable view pose in the planned NFLB Set-Cover + Open-TSP tour."""
    xy: tuple[float, float]
    yaw: float
    tier: int
    target_patches: tuple[NflbPatch, ...]
    patch_count: int
    path_m: float = 0.0
    map_clr_m: float = 0.0
    weighted_yield: float = 0.0
    is_tail: bool = False
    is_verify: bool = False
    was_prefix_inf: bool = False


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


def _quantize_normal_bin(nx: np.ndarray, ny: np.ndarray, face_bins: int = 8) -> np.ndarray:
    ang = np.arctan2(ny, nx)
    return np.floor(ang / (2.0 * math.pi) * int(face_bins) + 0.5).astype(np.int32) % int(face_bins)


def _known_free_mask(grid: np.ndarray) -> np.ndarray:
    """Known-free SLAM cells (`0 <= val < 25`); treats both unknown (-1) and occupied (>=65) as non-free."""
    g = np.asarray(grid)
    return (g >= 0) & (g < 25)


def _reachable_free_mask(
    grid: np.ndarray,
    resolution: float,
    origin,
    robot_xy: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Connected component of known-free cells reachable from `robot_xy` (or largest free component)."""
    free = _known_free_mask(grid)
    if not np.any(free):
        return free
    labels, n = ndimage.label(free)
    if n <= 1:
        return free
    if robot_xy is not None:
        h, w = free.shape
        rr_a, cc_a = _world_to_rc(np.array([[float(robot_xy[0]), float(robot_xy[1])]]), resolution, origin)
        rr = max(0, min(h - 1, int(rr_a[0])))
        cc = max(0, min(w - 1, int(cc_a[0])))
        if not free[rr, cc]:
            fr, fc = np.nonzero(free)
            k = int(np.argmin((fr - rr) ** 2 + (fc - cc) ** 2))
            rr, cc = int(fr[k]), int(fc[k])
        lbl = int(labels[rr, cc])
        if lbl > 0:
            return labels == lbl
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return labels == int(np.argmax(counts))


def _bordered_clearance_m(free_mask: np.ndarray, resolution: float) -> np.ndarray:
    """Obstacle clearance (m) to the nearest non-free cell EDGE with 1-px array-border guard.

    Subtracts `0.5 * resolution` from cell-center EDT distance so clearance is measured to
    the occupied/unknown cell edge (not cell center), preventing sub-threshold quantization
    accepts (e.g., 0.325 m edge distance under a 0.34 m gate on a 0.05 m grid).
    """
    if not np.any(free_mask):
        return np.zeros(free_mask.shape, dtype=np.float64)
    fb = free_mask.copy()
    fb[0, :] = False
    fb[-1, :] = False
    fb[:, 0] = False
    fb[:, -1] = False
    res = float(resolution)
    return np.maximum(0.0, ndimage.distance_transform_edt(fb) * res - 0.5 * res)


def continuous_min_rect_clearance_m(
    points_xy: np.ndarray,
    free_mask: np.ndarray,
    resolution: float,
    origin,
    *,
    search_radius_m: float = 0.50,
) -> np.ndarray:
    """Exact continuous Euclidean distance (m) from each `(x, y)` to the nearest non-free cell RECTANGLE.

    Avoids both cell-center snapping and diagonal corner underestimation: every non-free cell
    `(r, c)` (including the 1-px clipped map border) is treated as the closed square
    `[c*res, (c+1)*res] x [r*res, (r+1)*res]` in grid-aligned meters.
    """
    pts = np.atleast_2d(np.asarray(points_xy, dtype=np.float64))[:, :2]
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    res = float(resolution)
    h, w = free_mask.shape
    if h == 0 or w == 0:
        return np.zeros(n, dtype=np.float64)

    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    du = pts[:, 0] - ox
    dv = pts[:, 1] - oy
    us = ca * du + sa * dv
    vs = -sa * du + ca * dv

    non_free = ~np.asarray(free_mask, dtype=bool)
    non_free[0, :] = True
    non_free[-1, :] = True
    non_free[:, 0] = True
    non_free[:, -1] = True

    k = max(2, int(math.ceil((float(search_radius_m) + res) / max(res, 1e-6))))
    out = np.full(n, float(search_radius_m) + res, dtype=np.float64)

    for i in range(n):
        u = float(us[i])
        v = float(vs[i])
        cf = int(math.floor(u / res))
        rf = int(math.floor(v / res))
        if not (0 <= rf < h and 0 <= cf < w) or bool(non_free[rf, cf]):
            out[i] = 0.0
            continue
        r0 = max(0, rf - k)
        r1 = min(h, rf + k + 1)
        c0 = max(0, cf - k)
        c1 = min(w, cf + k + 1)
        sub = non_free[r0:r1, c0:c1]
        nr, nc = np.nonzero(sub)
        if not len(nr):
            continue
        rr = (nr + r0).astype(np.float64)
        cc = (nc + c0).astype(np.float64)
        dx = np.maximum(0.0, np.maximum(cc * res - u, u - (cc + 1.0) * res))
        dy = np.maximum(0.0, np.maximum(rr * res - v, v - (rr + 1.0) * res))
        out[i] = float(np.sqrt(np.min(dx * dx + dy * dy)))
    return out


def _batch_los_clear(
    grid: np.ndarray,
    resolution: float,
    origin,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    target_normals: Optional[np.ndarray] = None,
    stop_short_m: float = 0.10,
    chunk_size: int = 2048,
    raised_z_min: Optional[np.ndarray] = None,
    cam_z_m: float = 0.2435,
    target_z_m: float = 0.30,
) -> np.ndarray:
    """Vectorized 2-D + height-resolved optical-ray LOS check for paired segments `p0[i] -> p1[i]`.

    Treats `grid != 0` (BOTH occupied >= 65 AND unknown < 0) as opaque so camera
    rays never pass through unmapped box/column interiors. When `raised_z_min`
    (per-cell confirmed minimum z [m] of raised obstacles, `inf` where none) is
    provided, a raised cell blocks the ray iff `z_min <= h(t)` where `h(t)` is
    linearly interpolated from `cam_z_m` (0.2435 m) to `target_z_m` (default 0.30 m).
    """
    a = np.atleast_2d(np.asarray(p0, dtype=np.float64))[:, :2]
    b = np.atleast_2d(np.asarray(p1, dtype=np.float64))[:, :2]
    n = len(a)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    g = np.asarray(grid)
    h, w = g.shape[:2]
    rz_grid = None
    if raised_z_min is not None:
        rz_arr = np.asarray(raised_z_min, dtype=np.float64)
        if rz_arr.shape[:2] == (h, w):
            rz_grid = rz_arr
    res = float(resolution)
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    ss = max(float(stop_short_m), res * 1.5)
    nrm = (
        np.atleast_2d(np.asarray(target_normals, dtype=np.float64))[:, :2]
        if target_normals is not None else None
    )

    for start in range(0, n, int(chunk_size)):
        end = min(n, start + int(chunk_size))
        pa = a[start:end]
        pb = b[start:end]
        if nrm is not None:
            end_pts = pb + ss * nrm[start:end]
            dv = end_pts - pa
            dist = np.hypot(dv[:, 0], dv[:, 1])
            full_dist = np.hypot(pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1])
            trivial = dist <= res
            max_d = float(np.max(dist)) if len(dist) else 0.0
            if max_d <= res:
                out[start:end] = True
                continue
            steps = max(3, int(math.ceil(max_d / max(res * 0.75, 1e-3))))
            ts = np.linspace(0.04, 1.0, steps, dtype=np.float64)[None, :]
            frac_scale = np.clip(dist / np.maximum(full_dist, 1e-6), 0.0, 1.0)[:, None]
            ray_frac = ts * frac_scale
        else:
            dv = pb - pa
            dist = np.hypot(dv[:, 0], dv[:, 1])
            trivial = dist <= ss
            max_d = float(np.max(dist)) if len(dist) else 0.0
            if max_d <= ss:
                out[start:end] = True
                continue
            t_end = np.clip((dist - ss) / np.maximum(dist, 1e-6), 0.05, 1.0)
            steps = max(3, int(math.ceil(max_d / max(res * 0.75, 1e-3))))
            u = np.linspace(0.04, 1.0, steps, dtype=np.float64)[None, :]
            ts = u * t_end[:, None]
            ray_frac = ts

        xs = pa[:, 0:1] + ts * dv[:, 0:1]
        ys = pa[:, 1:2] + ts * dv[:, 1:2]
        dx = xs - ox
        dy = ys - oy
        cols = np.floor((ca * dx + sa * dy) / res).astype(np.int32)
        rows = np.floor((-sa * dx + ca * dy) / res).astype(np.int32)
        ins = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        ok_chunk = np.all(ins, axis=1)
        check_idx = np.flatnonzero(ok_chunk)
        if len(check_idx):
            rr_c = rows[check_idx]
            cc_c = cols[check_idx]
            vals = g[rr_c, cc_c]
            # Strictly require known-free space (0 <= val < 25): unknown (-1) and occupied (>=65) block LOS!
            clear = (vals >= 0) & (vals < 25)
            if rz_grid is not None:
                tz_arr = np.asarray(target_z_m, dtype=np.float64)
                if tz_arr.ndim == 0:
                    tz_c = float(tz_arr)
                else:
                    tz_c = tz_arr.ravel()[start:end][check_idx, None]
                h_ray = float(cam_z_m) + ray_frac[check_idx] * (tz_c - float(cam_z_m))
                # Raised cell blocks optical ray iff finite confirmed z_min <= ray height h(t)
                # (`~(rz <= h_ray)` cleanly treats BOTH `np.nan` and `np.inf` empty cells as clear!)
                clear &= ~(rz_grid[rr_c, cc_c] <= h_ray)
            ok_chunk[check_idx] = np.all(clear, axis=1)
        ok_chunk |= trivial
        out[start:end] = ok_chunk
    return out


def _camera_intrinsics(
    camera_k=None,
    width_px: Optional[int] = None,
    height_px: Optional[int] = None,
) -> tuple[float, float, float, float, float, float]:
    if camera_k is not None:
        k = np.asarray(camera_k, dtype=np.float64).reshape(3, 3)
        fx = float(k[0, 0]) if math.isfinite(k[0, 0]) and k[0, 0] > 0.0 else DEFAULT_FX
        fy = float(k[1, 1]) if math.isfinite(k[1, 1]) and k[1, 1] > 0.0 else fx
        cx = float(k[0, 2]) if math.isfinite(k[0, 2]) and k[0, 2] > 0.0 else (
            0.5 * float(width_px) if width_px else DEFAULT_CX
        )
        cy = float(k[1, 2]) if math.isfinite(k[1, 2]) and k[1, 2] > 0.0 else (
            0.5 * float(height_px) if height_px else DEFAULT_CY
        )
    else:
        fx, fy, cx, cy = DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY
    w = float(width_px) if (width_px and width_px > 0) else max(2.0 * cx, float(DEFAULT_WIDTH_PX))
    h = float(height_px) if (height_px and height_px > 0) else max(2.0 * cy, float(DEFAULT_HEIGHT_PX))
    return fx, fy, cx, cy, w, h


def _estimate_room_orientation(nx: np.ndarray, ny: np.ndarray, is_occ: np.ndarray) -> float:
    """Dominant orthogonal wall axis angle theta in [0, pi/2) purely from SLAM boundary normals."""
    if not len(nx):
        return 0.0
    use = is_occ if np.any(is_occ) else np.ones(len(nx), dtype=bool)
    angs = np.arctan2(ny[use], nx[use])
    c4 = float(np.cos(4.0 * angs).sum())
    s4 = float(np.sin(4.0 * angs).sum())
    if math.hypot(c4, s4) < 1e-6:
        return 0.0
    return float((0.25 * math.atan2(s4, c4)) % (0.5 * math.pi))


def _room_perimeter_wall_mask(
    free_mask: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    nx_g: np.ndarray,
    ny_g: np.ndarray,
    theta_grid: float,
    resolution: float,
    margin_m: float = 0.28,
) -> np.ndarray:
    """Flag boundary cells sitting flush on the 4 outer room perimeter edges with inward normal."""
    n_pts = len(rows)
    if n_pts == 0:
        return np.zeros(0, dtype=bool)
    fr, fc = np.nonzero(free_mask)
    if len(fr) < 20:
        return np.zeros(n_pts, dtype=bool)

    ct, st = math.cos(theta_grid), math.sin(theta_grid)
    fu = (fc * ct + fr * st) * resolution
    fv = (-fc * st + fr * ct) * resolution
    u_lo, u_hi = float(np.percentile(fu, 0.5)), float(np.percentile(fu, 99.5))
    v_lo, v_hi = float(np.percentile(fv, 0.5)), float(np.percentile(fv, 99.5))

    bu = (cols * ct + rows * st) * resolution
    bv = (-cols * st + rows * ct) * resolution
    nu = nx_g * ct + ny_g * st
    nv = -nx_g * st + ny_g * ct

    on_u_lo = (np.abs(bu - u_lo) <= margin_m) & (nu >= 0.85)
    on_u_hi = (np.abs(bu - u_hi) <= margin_m) & (nu <= -0.85)
    on_v_lo = (np.abs(bv - v_lo) <= margin_m) & (nv >= 0.85)
    on_v_hi = (np.abs(bv - v_hi) <= margin_m) & (nv <= -0.85)
    return on_u_lo | on_u_hi | on_v_lo | on_v_hi


def quad_readable_mask(
    cam_xy: Sequence[float],
    cam_yaw: float,
    face_xy: np.ndarray,
    face_norm: np.ndarray,
    *,
    max_range_m: float = 4.30,
    min_range_m: float = 0.25,
    max_incidence_deg: float = 60.0,
    marker_size_m: float = 0.10,
    min_edge_px: float = 22.0,
    marker_z_min_m: Optional[float] = None,
    marker_z_max_m: Optional[float] = None,
    camera_k=None,
    width_px: Optional[int] = None,
    height_px: Optional[int] = None,
    margin_px: float = FOV_MARGIN_PX,
) -> np.ndarray:
    """Boolean mask of faces whose 0.10 m marker quad is readable inside camera FOV.

    Enforces ALL geometric readability gates (before LOS):
      - Range in `[max(0.25, min_range_m), max_range_m]`
      - Front-side incidence `<= max_incidence_deg` (`dot(to_cam, normal) / r >= cos(max_incidence_deg)`)
      - All 4 corners of the vertical marker height envelope project inside
        `[margin_px, W - margin_px] x [margin_px, H - margin_px]` (either the nominal
        `marker_size_m` quad at `z = 0.19 m`, or the full `[marker_z_min_m, marker_z_max_m]`
        envelope when provided to prevent close-pass `FALSE_SEEN` clipping)
      - Projected horizontal width AND vertical height of a `marker_size_m` quad `>= min_edge_px` (`22 px`)
    """
    pts = np.atleast_2d(np.asarray(face_xy, dtype=np.float64))[:, :2]
    nrm = np.atleast_2d(np.asarray(face_norm, dtype=np.float64))[:, :2]
    n = len(pts)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return ok
    cx_w, cy_w = float(cam_xy[0]), float(cam_xy[1])
    to_cam_x = cx_w - pts[:, 0]
    to_cam_y = cy_w - pts[:, 1]
    r = np.hypot(to_cam_x, to_cam_y)
    cos_min = math.cos(math.radians(float(max_incidence_deg)))
    cos_inc = (to_cam_x * nrm[:, 0] + to_cam_y * nrm[:, 1]) / np.maximum(r, 1e-9)
    r_min = max(0.25, float(min_range_m))
    pre = (r >= r_min) & (r <= float(max_range_m)) & (cos_inc >= cos_min)
    idx = np.flatnonzero(pre)
    if not len(idx):
        return ok

    fx, fy, cx_px, cy_px, w_px, h_px = _camera_intrinsics(camera_k, width_px, height_px)
    c_y = math.cos(float(cam_yaw))
    s_y = math.sin(float(cam_yaw))
    half_s = 0.5 * float(marker_size_m)

    p_sub = pts[idx]
    n_sub = nrm[idx]
    tx = -n_sub[:, 1]
    ty = n_sub[:, 0]

    pl_x = p_sub[:, 0] - half_s * tx - cx_w
    pl_y = p_sub[:, 1] - half_s * ty - cy_w
    pr_x = p_sub[:, 0] + half_s * tx - cx_w
    pr_y = p_sub[:, 1] + half_s * ty - cy_w

    zl = pl_x * c_y + pl_y * s_y
    zr = pr_x * c_y + pr_y * s_y
    in_front = (zl > 0.20) & (zr > 0.20)
    if not np.any(in_front):
        return ok

    idx2 = idx[in_front]
    zl = zl[in_front]
    zr = zr[in_front]
    xl = pl_x[in_front] * s_y - pl_y[in_front] * c_y
    xr = pr_x[in_front] * s_y - pr_y[in_front] * c_y

    ul = fx * (xl / zl) + cx_px
    ur = fx * (xr / zr) + cx_px

    # Reference marker_size_m vertical projection (always used for proj_h >= min_edge_px!)
    dy_q_top = CAM_Z_M - (MARKER_REF_Z_M + half_s)
    dy_q_bot = CAM_Z_M - (MARKER_REF_Z_M - half_s)
    vq_tl = fy * (dy_q_top / zl) + cy_px
    vq_bl = fy * (dy_q_bot / zl) + cy_px
    vq_tr = fy * (dy_q_top / zr) + cy_px
    vq_br = fy * (dy_q_bot / zr) + cy_px

    # Vertical FOV containment: when a marker height envelope [z_min, z_max] is supplied,
    # require the ENTIRE height envelope to project inside the image vertical FOV at both
    # left and right quad edges (zl, zr) before the face may be marked SEEN.
    if marker_z_min_m is not None or marker_z_max_m is not None:
        z_lo = float(MARKER_REF_Z_M - half_s) if marker_z_min_m is None else float(marker_z_min_m)
        z_hi = float(MARKER_REF_Z_M + half_s) if marker_z_max_m is None else float(marker_z_max_m)
        if z_lo > z_hi:
            z_lo, z_hi = z_hi, z_lo
        dy_env_top = CAM_Z_M - z_hi
        dy_env_bot = CAM_Z_M - z_lo
        vt_l = fy * (dy_env_top / zl) + cy_px
        vb_l = fy * (dy_env_bot / zl) + cy_px
        vt_r = fy * (dy_env_top / zr) + cy_px
        vb_r = fy * (dy_env_bot / zr) + cy_px
    else:
        vt_l, vb_l, vt_r, vb_r = vq_tl, vq_bl, vq_tr, vq_br

    m_px = float(margin_px)
    in_fov = (
        (np.minimum(ul, ur) >= m_px)
        & (np.maximum(ul, ur) <= w_px - m_px)
        & (np.minimum(vt_l, vt_r) >= m_px)
        & (np.maximum(vb_l, vb_r) <= h_px - m_px)
    )
    proj_w = np.abs(ur - ul)
    proj_h = np.minimum(np.abs(vq_bl - vq_tl), np.abs(vq_br - vq_tr))
    min_e = float(min_edge_px)
    readable = in_fov & (proj_w >= min_e) & (proj_h >= min_e)
    ok[idx2[readable]] = True
    return ok


def _build_nav_graph(
    free_mask: np.ndarray,
    clr_m: np.ndarray,
    resolution: float,
    origin,
    robot_xy: Sequence[float],
    *,
    nav_clr_m: float = 0.28,
    nav_step: int = 3,
):
    """Build fast 8-connected no-corner-cutting geodesic Dijkstra graph on navigable free space."""
    h, w = free_mask.shape
    nav_mask = free_mask & (clr_m >= float(nav_clr_m))
    if not np.any(nav_mask):
        nav_mask = free_mask & (clr_m >= min(0.24, float(nav_clr_m)))
    if not np.any(nav_mask):
        return None, np.empty((0, 2)), np.empty(0), -1, (np.empty(0, int), np.empty(0, int)), np.empty(0, int), np.empty(0, int)

    step = max(1, int(nav_step))
    rr_idx = np.arange(step // 2, h, step)
    cc_idx = np.arange(step // 2, w, step)
    sub_nav = nav_mask[np.ix_(rr_idx, cc_idx)]
    sub_clr = clr_m[np.ix_(rr_idx, cc_idx)]
    R, C = sub_nav.shape
    if R == 0 or C == 0 or not np.any(sub_nav):
        return None, np.empty((0, 2)), np.empty(0), -1, (np.empty(0, int), np.empty(0, int)), rr_idx, cc_idx

    r_rob, c_rob = _world_to_rc(np.array([[float(robot_xy[0]), float(robot_xy[1])]]), resolution, origin)
    sr = int(np.argmin(np.abs(rr_idx - int(r_rob[0]))))
    sc = int(np.argmin(np.abs(cc_idx - int(c_rob[0]))))
    if not sub_nav[sr, sc]:
        vr, vc = np.nonzero(sub_nav)
        k = int(np.argmin((vr - sr) ** 2 + (vc - sc) ** 2))
        sr, sc = int(vr[k]), int(vc[k])

    labels, _ = ndimage.label(sub_nav, structure=_BOX8)
    comp = labels == labels[sr, sc]
    valid_rc = np.argwhere(comp)
    n_nodes = len(valid_rc)
    if n_nodes == 0:
        return None, np.empty((0, 2)), np.empty(0), -1, (np.empty(0, int), np.empty(0, int)), rr_idx, cc_idx

    node_id = np.full((R, C), -1, dtype=np.int32)
    node_id[valid_rc[:, 0], valid_rc[:, 1]] = np.arange(n_nodes, dtype=np.int32)
    start_node = int(node_id[sr, sc])

    full_r = rr_idx[valid_rc[:, 0]]
    full_c = cc_idx[valid_rc[:, 1]]
    node_xy = cells_to_world(full_r, full_c, resolution, origin)
    node_clr = sub_clr[valid_rc[:, 0], valid_rc[:, 1]]

    sub_res = float(resolution) * step
    diag = sub_res * math.sqrt(2.0)
    rows_e, cols_e, data_e = [], [], []
    for dr, dc, wt in (
        (-1, 0, sub_res), (1, 0, sub_res), (0, -1, sub_res), (0, 1, sub_res),
        (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
    ):
        r0, r1 = max(0, -dr), min(R, R - dr)
        c0, c1 = max(0, -dc), min(C, C - dc)
        u = node_id[r0:r1, c0:c1]
        v = node_id[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        m = (u >= 0) & (v >= 0)
        if dr != 0 and dc != 0:
            m &= (node_id[r0 + dr:r1 + dr, c0:c1] >= 0) & (node_id[r0:r1, c0 + dc:c1 + dc] >= 0)
        if np.any(m):
            rows_e.append(u[m])
            cols_e.append(v[m])
            data_e.append(np.full(int(m.sum()), wt, dtype=np.float32))

    graph = (
        csr_matrix((np.concatenate(data_e), (np.concatenate(rows_e), np.concatenate(cols_e))),
                   shape=(n_nodes, n_nodes))
        if rows_e else csr_matrix((n_nodes, n_nodes), dtype=np.float32)
    )
    return graph, node_xy, node_clr, start_node, (valid_rc[:, 0], valid_rc[:, 1]), rr_idx, cc_idx


def _segment_supercover_cells(
    a_xy: Sequence[float],
    b_xy: Sequence[float],
    resolution: float,
    origin,
) -> list[tuple[int, int]]:
    """Exact supercover (Amanatides-Woo grid-boundary) cell list for segment a_xy -> b_xy.

    Returns every `(row, col)` grid cell the segment enters in map grid coordinates,
    including arbitrarily brief cell crossings between sample points and all 4 corner-touching
    cells at grid vertices or both side cells along grid edges.
    """
    ax, ay = float(a_xy[0]), float(a_xy[1])
    bx, by = float(b_xy[0]), float(b_xy[1])
    ox, oy = float(origin[0]), float(origin[1])
    ang = float(origin[2]) if len(origin) >= 3 else 0.0
    ca, sa = math.cos(ang), math.sin(ang)
    inv_res = 1.0 / float(resolution)

    u0 = (ca * (ax - ox) + sa * (ay - oy)) * inv_res
    v0 = (-sa * (ax - ox) + ca * (ay - oy)) * inv_res
    u1 = (ca * (bx - ox) + sa * (by - oy)) * inv_res
    v1 = (-sa * (bx - ox) + ca * (by - oy)) * inv_res
    du = u1 - u0
    dv = v1 - v0

    t_eps = 1e-12
    axis_eps = 1e-9

    def _axis_cells(val: float) -> tuple[int, ...]:
        nearest = round(val)
        if abs(val - float(nearest)) <= axis_eps:
            return (int(nearest) - 1, int(nearest))
        return (int(math.floor(val)),)

    if abs(du) <= t_eps and abs(dv) <= t_eps:
        return sorted({(r, c) for r in _axis_cells(v0) for c in _axis_cells(u0)})

    ts: list[float] = [0.0, 1.0]
    if abs(du) > t_eps:
        k_lo = math.ceil(min(u0, u1) - axis_eps)
        k_hi = math.floor(max(u0, u1) + axis_eps)
        for k in range(k_lo, k_hi + 1):
            t = (float(k) - u0) / du
            if t_eps < t < 1.0 - t_eps:
                ts.append(t)
    if abs(dv) > t_eps:
        m_lo = math.ceil(min(v0, v1) - axis_eps)
        m_hi = math.floor(max(v0, v1) + axis_eps)
        for m in range(m_lo, m_hi + 1):
            t = (float(m) - v0) / dv
            if t_eps < t < 1.0 - t_eps:
                ts.append(t)
    ts.sort()
    uniq_ts: list[float] = [ts[0]]
    for t in ts[1:]:
        if t - uniq_ts[-1] > t_eps:
            uniq_ts.append(t)

    cells: set[tuple[int, int]] = set()
    for u_end, v_end in ((u0, v0), (u1, v1)):
        for r in _axis_cells(v_end):
            for c in _axis_cells(u_end):
                cells.add((r, c))

    for t_a, t_b in zip(uniq_ts, uniq_ts[1:]):
        tm = 0.5 * (t_a + t_b)
        um = u0 + tm * du
        vm = v0 + tm * dv
        for r in _axis_cells(vm):
            for c in _axis_cells(um):
                cells.add((r, c))

    for te in uniq_ts[1:-1]:
        ue = u0 + te * du
        ve = v0 + te * dv
        for r in _axis_cells(ve):
            for c in _axis_cells(ue):
                cells.add((r, c))

    return sorted(cells)


def _segment_traversable(
    a_xy: Sequence[float],
    b_xy: Sequence[float],
    free_mask: np.ndarray,
    clr_m: np.ndarray,
    resolution: float,
    origin,
    min_clr_m: float,
) -> bool:
    """True iff EVERY grid cell entered by a_xy -> b_xy (supercover) is free with clearance >= min_clr_m."""
    h, w = free_mask.shape
    min_c = float(min_clr_m) - 1e-6
    for r, c in _segment_supercover_cells(a_xy, b_xy, resolution, origin):
        if r < 0 or r >= h or c < 0 or c >= w:
            return False
        if not bool(free_mask[r, c]):
            return False
        if float(clr_m[r, c]) < min_c:
            return False
    return True


def _snap_to_nav_graph(
    xy: Sequence[float],
    node_xy: np.ndarray,
    free_mask: np.ndarray,
    clr_m: np.ndarray,
    resolution: float,
    origin,
    *,
    max_snap_m: float,
    min_clr_m: float,
) -> tuple[int, float]:
    """Snap `xy` to nearest nav-graph node within `max_snap_m` with a clearance-valid connector segment.

    Returns `(node_idx, dist_m)` on success, or `(-1, inf)` if disconnected / blocked.
    """
    if node_xy is None or not len(node_xy):
        return -1, float("inf")
    px, py = float(xy[0]), float(xy[1])
    d2 = (node_xy[:, 0] - px) ** 2 + (node_xy[:, 1] - py) ** 2
    lim2 = float(max_snap_m) ** 2 + 1e-12
    cand = np.flatnonzero(d2 <= lim2)
    if not len(cand):
        return -1, float("inf")
    order = cand[np.argsort(d2[cand])]
    for idx in order:
        nd = int(idx)
        nx, ny = float(node_xy[nd, 0]), float(node_xy[nd, 1])
        if _segment_traversable(
            (px, py), (nx, ny), free_mask, clr_m, resolution, origin, min_clr_m
        ):
            return nd, float(math.sqrt(float(d2[nd])))
    return -1, float("inf")


def _snap_robot_to_nav_graph(
    robot_xy: Sequence[float],
    node_xy: np.ndarray,
    start_node: int,
    free_mask: np.ndarray,
    clr_m: np.ndarray,
    resolution: float,
    origin,
    *,
    max_snap_m: float,
    min_clr_m: float,
) -> tuple[int, float]:
    """Snap robot to nav graph with `max_snap_m` + traversable-segment guard.

    If `start_node` (or another node within `max_snap_m`) connects cleanly, returns `(nd, 0.0)`
    matching the nav-graph lattice baseline. If the robot itself is outside `max_snap_m` or
    squeezed below `min_clr_m`, falls back to the nearest connected node with its Euclidean
    offset added.
    """
    if node_xy is None or not len(node_xy) or start_node < 0:
        return -1, float("inf")
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    if 0 <= start_node < len(node_xy):
        sx, sy = float(node_xy[start_node, 0]), float(node_xy[start_node, 1])
        if math.hypot(rx - sx, ry - sy) <= float(max_snap_m) + 1e-9 and _segment_traversable(
            (rx, ry), (sx, sy), free_mask, clr_m, resolution, origin, min_clr_m
        ):
            return int(start_node), 0.0
    nd, _ = _snap_to_nav_graph(
        (rx, ry), node_xy, free_mask, clr_m, resolution, origin,
        max_snap_m=max_snap_m, min_clr_m=min_clr_m,
    )
    if nd >= 0:
        return nd, 0.0
    # Fallback: robot itself is off-graph / tight-clearance -> nearest connected node + Euclidean offset
    d2 = (node_xy[:, 0] - rx) ** 2 + (node_xy[:, 1] - ry) ** 2
    fb_nd = int(np.argmin(d2))
    return fb_nd, float(math.sqrt(float(d2[fb_nd])))


def solve_open_tsp_2opt(
    start_dists: Sequence[float] | np.ndarray,
    pair_dists: np.ndarray,
    *,
    heartbeat: Optional[Callable[[], None]] = None,
) -> list[int]:
    """Open-TSP solver minimizing `start_dists[o[0]] + sum pair_dists[o[i], o[i+1]]`.

    Uses multi-start nearest-neighbor seeds refined by full 2-opt segment reversals
    and Or-opt single-node relocations until local optimality.
    """
    sd = np.asarray(start_dists, dtype=np.float64).ravel()
    pd = np.asarray(pair_dists, dtype=np.float64)
    k = len(sd)
    if k <= 1:
        return list(range(k))

    sd_l = sd.tolist()
    pd_l = pd.tolist()

    def tour_cost(order: list[int]) -> float:
        c = sd_l[order[0]]
        for a, b in zip(order, order[1:]):
            c += pd_l[a][b]
        return c

    start_ranks = np.argsort(sd)[:min(k, 6)].tolist()
    seeds: list[list[int]] = []
    for s0 in start_ranks:
        unvis = [i for i in range(k) if i != s0]
        order = [int(s0)]
        cur = int(s0)
        while unvis:
            nxt = min(unvis, key=lambda j: pd_l[cur][j])
            order.append(nxt)
            unvis.remove(nxt)
            cur = nxt
        seeds.append(order)

    best_order = seeds[0]
    best_cost = tour_cost(best_order)

    for seed in seeds:
        if heartbeat is not None:
            heartbeat()
        order = list(seed)
        cur_cost = tour_cost(order)
        for _ in range(24):
            improved = False
            for i in range(k - 1):
                for j in range(i + 1, k):
                    cand = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
                    c = tour_cost(cand)
                    if c + 1e-6 < cur_cost:
                        order, cur_cost, improved = cand, c, True
                        break
                if improved:
                    break
            if improved:
                continue
            if k <= 32:
                for i in range(k):
                    node = order[i]
                    rest = order[:i] + order[i + 1:]
                    for j in range(k):
                        if j == i:
                            continue
                        cand = rest[:j] + [node] + rest[j:]
                        c = tour_cost(cand)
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


def optimize_min_latency_order(
    seed_order: Sequence[int],
    start_dists: Sequence[float] | np.ndarray,
    pair_dists: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    stop_fixed_s: float = 10.0,
    travel_s_per_m: float = 3.5,
    budget_s: Optional[float] = None,
    max_iters: int = 16,
    max_wall_ms: float = 25.0,
    heartbeat: Optional[Callable[[], None]] = None,
    work_budget: Optional[int] = None,
    safety_wall_ms: Optional[float] = None,
    stats: Optional[dict] = None,
    start_extra_s: Optional[Sequence[float] | np.ndarray] = None,
    pair_extra_s: Optional[np.ndarray] = None,
) -> tuple[list[int], float]:
    """Minimum-latency local search (2-opt + O(m^2) Or-opt 1/2/3) seeded from an Open-TSP tour.

    Minimizes expected weighted time-to-find `sum_i w_i * t_i` where `w_i` is stop `i`'s
    class-weighted yield and `t_i` is its cumulative arrival/completion time, subject to
    `total_est_s <= budget_s` when `budget_s` is provided. Enforces a hard wall-clock
    deadline (`max_wall_ms`, default 25 ms via `time.perf_counter`) in addition to
    `max_iters`, returning the best feasible order found so far (or `seed_order` if the
    deadline expires before any improvement). Never adds or deletes stops.

    `work_budget is None` (default) runs exactly that wall-clock path. A non-None `work_budget`
    (Item C, flag `latency_order_deterministic_enabled`) runs the same search with the deadline
    replaced by a deterministic count of evaluated candidate moves (see
    `_optimize_min_latency_order_work_budget`); `max_wall_ms` is then ignored.

    L3 (flag `turn_aware_leg_cost_enabled`): given `start_extra_s` and `pair_extra_s` (turn seconds per
    leg, see `turn_leg_extras`), the latency objective adds them while budget and estimate stay
    distance-only (`_optimize_min_latency_order_turn_aware`; honours `work_budget` or `max_wall_ms`).
    """
    if start_extra_s is not None or pair_extra_s is not None:
        if start_extra_s is None or pair_extra_s is None:
            raise ValueError("start_extra_s and pair_extra_s must be given together")
        return _optimize_min_latency_order_turn_aware(
            seed_order, start_dists, pair_dists, weights,
            stop_fixed_s=stop_fixed_s, travel_s_per_m=travel_s_per_m, budget_s=budget_s,
            max_iters=max_iters, max_wall_ms=max_wall_ms, heartbeat=heartbeat,
            work_budget=work_budget, safety_wall_ms=safety_wall_ms, stats=stats,
            start_extra_s=start_extra_s, pair_extra_s=pair_extra_s,
        )
    if work_budget is not None:
        return _optimize_min_latency_order_work_budget(
            seed_order, start_dists, pair_dists, weights,
            stop_fixed_s=stop_fixed_s, travel_s_per_m=travel_s_per_m, budget_s=budget_s,
            max_iters=max_iters, heartbeat=heartbeat, work_budget=int(work_budget),
            safety_wall_ms=safety_wall_ms, stats=stats,
        )
    m = len(seed_order)
    if m == 0:
        return [], 0.0
    t_start = time.perf_counter()
    deadline = t_start + max(0.0, float(max_wall_ms)) * 1e-3
    sd = np.asarray(start_dists, dtype=np.float64).ravel()
    pd = np.asarray(pair_dists, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    fixed = max(0.0, float(stop_fixed_s))
    spm = max(0.0, float(travel_s_per_m))
    if m == 1:
        u0 = int(seed_order[0])
        return [u0], fixed + spm * float(sd[u0])

    n = len(sd)
    sd_c = [fixed + spm * float(sd[u]) for u in range(n)]
    pd_c = [[fixed + spm * float(pd[u, v]) for v in range(n)] for u in range(n)]
    w_l = [max(0.0, float(w_arr[u])) for u in range(n)]
    bud_lim = (float(budget_s) + 1e-6) if budget_s is not None else float("inf")

    def _eval(seq: Sequence[int]) -> tuple[float, float]:
        u0 = seq[0]
        t = sd_c[u0]
        lat = w_l[u0] * t
        prev = u0
        for u in seq[1:]:
            t += pd_c[prev][u]
            lat += w_l[u] * t
            prev = u
        return lat, t

    cur = [int(u) for u in seed_order]
    cur_lat, cur_est = _eval(cur)
    if not math.isfinite(cur_est) or time.perf_counter() >= deadline:
        return cur, cur_est
    # If the seed is feasible, never accept moves outside budget; also test exact reversal as seed
    eff_bud_lim = bud_lim if cur_est <= bud_lim else (cur_est + 1e-6)
    rev = cur[::-1]
    rev_lat, rev_est = _eval(rev)
    if rev_est <= eff_bud_lim and rev_lat + 1e-6 < cur_lat:
        cur, cur_lat, cur_est = rev, rev_lat, rev_est

    iter_cap = max(1, min(int(max_iters), 16 if m <= 32 else 6))
    timed_out = False
    for it_idx in range(iter_cap):
        if time.perf_counter() >= deadline:
            break
        if heartbeat is not None and it_idx > 0 and it_idx % 2 == 0:
            heartbeat()
        improved = False

        def _build_prefix() -> tuple[list[float], list[float], list[float]]:
            pt = [0.0] * m
            pl = [0.0] * m
            t_acc = sd_c[cur[0]]
            l_acc = w_l[cur[0]] * t_acc
            pt[0] = t_acc
            pl[0] = l_acc
            for r in range(1, m):
                t_acc += pd_c[cur[r - 1]][cur[r]]
                l_acc += w_l[cur[r]] * t_acc
                pt[r] = t_acc
                pl[r] = l_acc
            sw = [0.0] * (m + 1)
            for r in range(m - 1, -1, -1):
                sw[r] = sw[r + 1] + w_l[cur[r]]
            return pt, pl, sw

        pref_t, pref_lat, suff_w = _build_prefix()

        # 1) 2-opt best-improvement on weighted latency (O(1) suffix shortcut + deadline check)
        best_2opt = None
        best_lat = cur_lat
        for i in range(m - 1):
            if time.perf_counter() >= deadline:
                timed_out = True
                break
            prev_i = cur[i - 1] if i > 0 else -1
            base_t = 0.0 if i == 0 else pref_t[i - 1]
            base_lat = 0.0 if i == 0 else pref_lat[i - 1]
            for j in range(i + 1, m):
                c_after_j = pd_c[cur[j]][cur[j + 1]] if j + 1 < m else 0.0
                new_before_i = sd_c[cur[j]] if i == 0 else pd_c[prev_i][cur[j]]
                new_after_j = pd_c[cur[i]][cur[j + 1]] if j + 1 < m else 0.0
                t_r = base_t + new_before_i
                lat_r = base_lat + w_l[cur[j]] * t_r
                p_u = cur[j]
                for r in range(j - 1, i - 1, -1):
                    u = cur[r]
                    t_r += pd_c[p_u][u]
                    lat_r += w_l[u] * t_r
                    p_u = u
                if j + 1 < m:
                    dt_after = (t_r + new_after_j) - (pref_t[j] + c_after_j)
                    t_est = cur_est + dt_after
                    if t_est > eff_bud_lim:
                        continue
                    lat_r += (cur_lat - pref_lat[j]) + dt_after * suff_w[j + 1]
                else:
                    t_est = t_r
                    if t_est > eff_bud_lim:
                        continue
                if lat_r + 1e-6 < best_lat:
                    best_lat = lat_r
                    best_2opt = (i, j)
        if best_2opt is not None:
            i_b, j_b = best_2opt
            trial_2 = cur[:i_b] + cur[i_b:j_b + 1][::-1] + cur[j_b + 1:]
            t_lat2, t_est2 = _eval(trial_2)
            if t_est2 <= eff_bud_lim and t_lat2 + 1e-6 < cur_lat:
                cur, cur_lat, cur_est = trial_2, t_lat2, t_est2
                improved = True
                if not timed_out:
                    pref_t, pref_lat, suff_w = _build_prefix()
        if timed_out or time.perf_counter() >= deadline:
            break

        # 2) O(m^2) Or-opt best-improvement (relocate contiguous block of length 1, 2, or 3; fwd & rev for len>=2)
        best_or = None
        best_lat = cur_lat
        for seg_len in (1, 2, 3):
            if seg_len >= m or timed_out:
                continue
            for i in range(m - seg_len + 1):
                if time.perf_counter() >= deadline:
                    timed_out = True
                    break
                blk = cur[i:i + seg_len]
                c_in = sd_c[cur[0]] if i == 0 else pd_c[cur[i - 1]][cur[i]]
                c_out = pd_c[cur[i + seg_len - 1]][cur[i + seg_len]] if i + seg_len < m else 0.0
                if i == 0:
                    c_bridge = sd_c[cur[seg_len]]
                elif i + seg_len < m:
                    c_bridge = pd_c[cur[i - 1]][cur[i + seg_len]]
                else:
                    c_bridge = 0.0
                dt_rm = c_bridge - (c_in + c_out)
                orig_int = sum(pd_c[blk[r]][blk[r + 1]] for r in range(seg_len - 1)) if seg_len > 1 else 0.0
                rem = cur[:i] + cur[i + seg_len:]
                rem_len = len(rem)
                variants = (blk,) if seg_len == 1 else (blk, blk[::-1])
                m0 = i + seg_len
                t_pre_i = 0.0 if i == 0 else pref_t[i - 1]
                lat_pre_i = 0.0 if i == 0 else pref_lat[i - 1]
                suff_after_i_lat = (cur_lat - pref_lat[m0 - 1]) if m0 < m else 0.0
                suff_after_i_w = suff_w[m0]
                t_new_m0 = (sd_c[cur[m0]] if i == 0 else (t_pre_i + pd_c[cur[i - 1]][cur[m0]])) if m0 < m else 0.0
                dt_mid_after = (t_new_m0 - pref_t[m0]) if m0 < m else 0.0
                for v_blk in variants:
                    b0, b1 = v_blk[0], v_blk[-1]
                    v_int = sum(pd_c[v_blk[r]][v_blk[r + 1]] for r in range(seg_len - 1)) if seg_len > 1 else 0.0
                    dt_int = v_int - orig_int
                    for pos in range(rem_len + 1):
                        if pos == i and v_blk is blk:
                            continue
                        if pos == 0:
                            dt_ins = sd_c[b0] + pd_c[b1][rem[0]] - sd_c[rem[0]]
                        elif pos == rem_len:
                            dt_ins = pd_c[rem[-1]][b0]
                        else:
                            dt_ins = pd_c[rem[pos - 1]][b0] + pd_c[b1][rem[pos]] - pd_c[rem[pos - 1]][rem[pos]]
                        dt_tot = dt_rm + dt_ins + dt_int
                        t_est = cur_est + dt_tot
                        if t_est > eff_bud_lim:
                            continue
                        if pos < i:
                            t_r = 0.0 if pos == 0 else pref_t[pos - 1]
                            lat_r = 0.0 if pos == 0 else pref_lat[pos - 1]
                            p_u = -1 if pos == 0 else cur[pos - 1]
                            for u in v_blk:
                                t_r += sd_c[u] if p_u < 0 else pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            dt_mid = (t_r + pd_c[b1][cur[pos]]) - pref_t[pos]
                            orig_mid_lat = pref_lat[i - 1] - (0.0 if pos == 0 else pref_lat[pos - 1])
                            lat_r += orig_mid_lat + dt_mid * (suff_w[pos] - suff_w[i])
                            if m0 < m:
                                lat_r += suff_after_i_lat + dt_tot * suff_after_i_w
                        elif pos == i:
                            t_r = t_pre_i
                            lat_r = lat_pre_i
                            p_u = -1 if i == 0 else cur[i - 1]
                            for u in v_blk:
                                t_r += sd_c[u] if p_u < 0 else pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            if m0 < m:
                                lat_r += suff_after_i_lat + dt_tot * suff_after_i_w
                        else:
                            m1 = pos + seg_len
                            lat_r = lat_pre_i + (pref_lat[m1 - 1] - pref_lat[m0 - 1]) + dt_mid_after * (suff_w[m0] - suff_w[m1])
                            t_r = pref_t[m1 - 1] + dt_mid_after
                            p_u = cur[m1 - 1]
                            for u in v_blk:
                                t_r += pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            if m1 < m:
                                lat_r += (cur_lat - pref_lat[m1 - 1]) + dt_tot * suff_w[m1]
                        if lat_r + 1e-6 < best_lat:
                            best_lat = lat_r
                            best_or = (i, seg_len, pos, v_blk)
        if best_or is not None:
            i_o, sl_o, pos_o, vblk_o = best_or
            rem_o = cur[:i_o] + cur[i_o + sl_o:]
            cand_or = rem_o[:pos_o] + vblk_o + rem_o[pos_o:]
            t_lat_o, t_est_o = _eval(cand_or)
            if t_est_o <= eff_bud_lim and t_lat_o + 1e-6 < cur_lat:
                cur, cur_lat, cur_est = cand_or, t_lat_o, t_est_o
                improved = True

        if timed_out or not improved:
            break

    return cur, cur_est


def _optimize_min_latency_order_work_budget(
    seed_order: Sequence[int],
    start_dists: Sequence[float] | np.ndarray,
    pair_dists: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    stop_fixed_s: float,
    travel_s_per_m: float,
    budget_s: Optional[float],
    max_iters: int,
    heartbeat: Optional[Callable[[], None]],
    work_budget: int,
    safety_wall_ms: Optional[float],
    stats: Optional[dict],
) -> tuple[list[int], float]:
    """Item C: `optimize_min_latency_order` with a deterministic work budget instead of a wall deadline.

    Identical moves, acceptance rules, iteration cap and stop points as the wall-clock path; the
    only difference is the stop test. Work units are counted per evaluated candidate move:
    2-opt (i, j) costs 1 + (j - i) (its reversal walk), Or-opt (block, variant, position) costs
    1 + block length. The test `units >= work_budget` is made at exactly the places where the
    wall-clock path tests `perf_counter() >= deadline`, so with a budget the result depends only on
    the inputs. With `work_budget` large enough the search ends on `max_iters` / no improvement,
    i.e. the order the wall-clock path returns on an unloaded, infinitely fast host.

    `safety_wall_ms` (> 0) is a latency ceiling only: if it fires before the budget, the best order
    so far is returned and `stats["safety_hit"]` is set (the result is then host-dependent, as the
    wall-clock path always is). `stats` receives units, iters, budget_hit, safety_hit,
    converged and wall_ms (wall_ms is informational only and never feeds a decision).
    """
    t_start = time.perf_counter()
    safety_deadline = (
        t_start + float(safety_wall_ms) * 1e-3
        if (safety_wall_ms is not None and math.isfinite(float(safety_wall_ms)) and float(safety_wall_ms) > 0.0)
        else float("inf")
    )
    st = stats if stats is not None else {}
    st.update(work_budget=int(work_budget), units=0, iters=0, budget_hit=False, safety_hit=False, converged=False)
    units = 0

    def _over() -> bool:
        if units >= work_budget:
            st["budget_hit"] = True
            return True
        if time.perf_counter() >= safety_deadline:
            st["safety_hit"] = True
            return True
        return False

    def _done(order: list[int], est: float, *, converged: bool = False) -> tuple[list[int], float]:
        st["units"] = int(units)
        st["converged"] = bool(converged)
        st["wall_ms"] = round((time.perf_counter() - t_start) * 1e3, 3)
        return order, est

    m = len(seed_order)
    if m == 0:
        return _done([], 0.0, converged=True)
    sd = np.asarray(start_dists, dtype=np.float64).ravel()
    pd = np.asarray(pair_dists, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    fixed = max(0.0, float(stop_fixed_s))
    spm = max(0.0, float(travel_s_per_m))
    if m == 1:
        u0 = int(seed_order[0])
        return _done([u0], fixed + spm * float(sd[u0]), converged=True)

    n = len(sd)
    sd_c = [fixed + spm * float(sd[u]) for u in range(n)]
    pd_c = [[fixed + spm * float(pd[u, v]) for v in range(n)] for u in range(n)]
    w_l = [max(0.0, float(w_arr[u])) for u in range(n)]
    bud_lim = (float(budget_s) + 1e-6) if budget_s is not None else float("inf")

    def _eval(seq: Sequence[int]) -> tuple[float, float]:
        u0 = seq[0]
        t = sd_c[u0]
        lat = w_l[u0] * t
        prev = u0
        for u in seq[1:]:
            t += pd_c[prev][u]
            lat += w_l[u] * t
            prev = u
        return lat, t

    cur = [int(u) for u in seed_order]
    cur_lat, cur_est = _eval(cur)
    if not math.isfinite(cur_est) or _over():
        return _done(cur, cur_est)
    eff_bud_lim = bud_lim if cur_est <= bud_lim else (cur_est + 1e-6)
    rev = cur[::-1]
    rev_lat, rev_est = _eval(rev)
    if rev_est <= eff_bud_lim and rev_lat + 1e-6 < cur_lat:
        cur, cur_lat, cur_est = rev, rev_lat, rev_est

    iter_cap = max(1, min(int(max_iters), 16 if m <= 32 else 6))
    timed_out = False
    converged = False
    for it_idx in range(iter_cap):
        if _over():
            break
        st["iters"] = it_idx + 1
        if heartbeat is not None and it_idx > 0 and it_idx % 2 == 0:
            heartbeat()
        improved = False

        def _build_prefix() -> tuple[list[float], list[float], list[float]]:
            pt = [0.0] * m
            pl = [0.0] * m
            t_acc = sd_c[cur[0]]
            l_acc = w_l[cur[0]] * t_acc
            pt[0] = t_acc
            pl[0] = l_acc
            for r in range(1, m):
                t_acc += pd_c[cur[r - 1]][cur[r]]
                l_acc += w_l[cur[r]] * t_acc
                pt[r] = t_acc
                pl[r] = l_acc
            sw = [0.0] * (m + 1)
            for r in range(m - 1, -1, -1):
                sw[r] = sw[r + 1] + w_l[cur[r]]
            return pt, pl, sw

        pref_t, pref_lat, suff_w = _build_prefix()

        # 1) 2-opt best-improvement on weighted latency (same scan as the wall-clock path)
        best_2opt = None
        best_lat = cur_lat
        for i in range(m - 1):
            if _over():
                timed_out = True
                break
            prev_i = cur[i - 1] if i > 0 else -1
            base_t = 0.0 if i == 0 else pref_t[i - 1]
            base_lat = 0.0 if i == 0 else pref_lat[i - 1]
            for j in range(i + 1, m):
                units += 1 + (j - i)
                c_after_j = pd_c[cur[j]][cur[j + 1]] if j + 1 < m else 0.0
                new_before_i = sd_c[cur[j]] if i == 0 else pd_c[prev_i][cur[j]]
                new_after_j = pd_c[cur[i]][cur[j + 1]] if j + 1 < m else 0.0
                t_r = base_t + new_before_i
                lat_r = base_lat + w_l[cur[j]] * t_r
                p_u = cur[j]
                for r in range(j - 1, i - 1, -1):
                    u = cur[r]
                    t_r += pd_c[p_u][u]
                    lat_r += w_l[u] * t_r
                    p_u = u
                if j + 1 < m:
                    dt_after = (t_r + new_after_j) - (pref_t[j] + c_after_j)
                    t_est = cur_est + dt_after
                    if t_est > eff_bud_lim:
                        continue
                    lat_r += (cur_lat - pref_lat[j]) + dt_after * suff_w[j + 1]
                else:
                    t_est = t_r
                    if t_est > eff_bud_lim:
                        continue
                if lat_r + 1e-6 < best_lat:
                    best_lat = lat_r
                    best_2opt = (i, j)
        if best_2opt is not None:
            i_b, j_b = best_2opt
            trial_2 = cur[:i_b] + cur[i_b:j_b + 1][::-1] + cur[j_b + 1:]
            t_lat2, t_est2 = _eval(trial_2)
            if t_est2 <= eff_bud_lim and t_lat2 + 1e-6 < cur_lat:
                cur, cur_lat, cur_est = trial_2, t_lat2, t_est2
                improved = True
                if not timed_out:
                    pref_t, pref_lat, suff_w = _build_prefix()
        if timed_out or _over():
            break

        # 2) O(m^2) Or-opt best-improvement (same scan as the wall-clock path)
        best_or = None
        best_lat = cur_lat
        for seg_len in (1, 2, 3):
            if seg_len >= m or timed_out:
                continue
            for i in range(m - seg_len + 1):
                if _over():
                    timed_out = True
                    break
                blk = cur[i:i + seg_len]
                c_in = sd_c[cur[0]] if i == 0 else pd_c[cur[i - 1]][cur[i]]
                c_out = pd_c[cur[i + seg_len - 1]][cur[i + seg_len]] if i + seg_len < m else 0.0
                if i == 0:
                    c_bridge = sd_c[cur[seg_len]]
                elif i + seg_len < m:
                    c_bridge = pd_c[cur[i - 1]][cur[i + seg_len]]
                else:
                    c_bridge = 0.0
                dt_rm = c_bridge - (c_in + c_out)
                orig_int = sum(pd_c[blk[r]][blk[r + 1]] for r in range(seg_len - 1)) if seg_len > 1 else 0.0
                rem = cur[:i] + cur[i + seg_len:]
                rem_len = len(rem)
                variants = (blk,) if seg_len == 1 else (blk, blk[::-1])
                m0 = i + seg_len
                t_pre_i = 0.0 if i == 0 else pref_t[i - 1]
                lat_pre_i = 0.0 if i == 0 else pref_lat[i - 1]
                suff_after_i_lat = (cur_lat - pref_lat[m0 - 1]) if m0 < m else 0.0
                suff_after_i_w = suff_w[m0]
                t_new_m0 = (sd_c[cur[m0]] if i == 0 else (t_pre_i + pd_c[cur[i - 1]][cur[m0]])) if m0 < m else 0.0
                dt_mid_after = (t_new_m0 - pref_t[m0]) if m0 < m else 0.0
                for v_blk in variants:
                    b0, b1 = v_blk[0], v_blk[-1]
                    v_int = sum(pd_c[v_blk[r]][v_blk[r + 1]] for r in range(seg_len - 1)) if seg_len > 1 else 0.0
                    dt_int = v_int - orig_int
                    for pos in range(rem_len + 1):
                        if pos == i and v_blk is blk:
                            continue
                        units += 1 + seg_len
                        if pos == 0:
                            dt_ins = sd_c[b0] + pd_c[b1][rem[0]] - sd_c[rem[0]]
                        elif pos == rem_len:
                            dt_ins = pd_c[rem[-1]][b0]
                        else:
                            dt_ins = pd_c[rem[pos - 1]][b0] + pd_c[b1][rem[pos]] - pd_c[rem[pos - 1]][rem[pos]]
                        dt_tot = dt_rm + dt_ins + dt_int
                        t_est = cur_est + dt_tot
                        if t_est > eff_bud_lim:
                            continue
                        if pos < i:
                            t_r = 0.0 if pos == 0 else pref_t[pos - 1]
                            lat_r = 0.0 if pos == 0 else pref_lat[pos - 1]
                            p_u = -1 if pos == 0 else cur[pos - 1]
                            for u in v_blk:
                                t_r += sd_c[u] if p_u < 0 else pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            dt_mid = (t_r + pd_c[b1][cur[pos]]) - pref_t[pos]
                            orig_mid_lat = pref_lat[i - 1] - (0.0 if pos == 0 else pref_lat[pos - 1])
                            lat_r += orig_mid_lat + dt_mid * (suff_w[pos] - suff_w[i])
                            if m0 < m:
                                lat_r += suff_after_i_lat + dt_tot * suff_after_i_w
                        elif pos == i:
                            t_r = t_pre_i
                            lat_r = lat_pre_i
                            p_u = -1 if i == 0 else cur[i - 1]
                            for u in v_blk:
                                t_r += sd_c[u] if p_u < 0 else pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            if m0 < m:
                                lat_r += suff_after_i_lat + dt_tot * suff_after_i_w
                        else:
                            m1 = pos + seg_len
                            lat_r = lat_pre_i + (pref_lat[m1 - 1] - pref_lat[m0 - 1]) + dt_mid_after * (suff_w[m0] - suff_w[m1])
                            t_r = pref_t[m1 - 1] + dt_mid_after
                            p_u = cur[m1 - 1]
                            for u in v_blk:
                                t_r += pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            if m1 < m:
                                lat_r += (cur_lat - pref_lat[m1 - 1]) + dt_tot * suff_w[m1]
                        if lat_r + 1e-6 < best_lat:
                            best_lat = lat_r
                            best_or = (i, seg_len, pos, v_blk)
        if best_or is not None:
            i_o, sl_o, pos_o, vblk_o = best_or
            rem_o = cur[:i_o] + cur[i_o + sl_o:]
            cand_or = rem_o[:pos_o] + vblk_o + rem_o[pos_o:]
            t_lat_o, t_est_o = _eval(cand_or)
            if t_est_o <= eff_bud_lim and t_lat_o + 1e-6 < cur_lat:
                cur, cur_lat, cur_est = cand_or, t_lat_o, t_est_o
                improved = True

        if timed_out:
            break
        if not improved:
            converged = True
            break
    else:
        converged = True  # iteration cap reached: the wall-clock path stops here too

    return _done(cur, cur_est, converged=converged)


def turn_leg_extras(
    xys: Sequence[Sequence[float]],
    yaws: Sequence[float],
    anchor_xy: Sequence[float],
    anchor_yaw: Optional[float],
    turn_cost_s_per_rad: float,
) -> tuple[list[float], list[list[float]]]:
    """L3: turn seconds added to each min-latency order leg (start leg and stop-to-stop legs).

    Leg u -> v costs K * (|wrap(b_uv - yaw_u)| + |wrap(yaw_v - b_uv)|) with b_uv the straight-line
    bearing u -> v (depart turn at u + arrive turn at v); coincident stops cost K * |wrap(yaw_v - yaw_u)|.
    The start leg uses the anchor (robot or kept head) yaw for its depart turn, or none when unknown.
    The result is asymmetric (leg v -> u has the opposite bearing). Non-finite inputs give 0 s.
    """
    k_s = float(turn_cost_s_per_rad)
    if not math.isfinite(k_s) or k_s <= 0.0:
        k_s = 0.0

    def _turn(a: float, b: float) -> float:
        d = abs(math.remainder(float(b) - float(a), 2.0 * math.pi))
        return d if math.isfinite(d) else 0.0

    def _leg(x0: float, y0: float, yaw0: Optional[float], x1: float, y1: float, yaw1: float) -> float:
        dx, dy = x1 - x0, y1 - y0
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return 0.0
        if math.hypot(dx, dy) < 1e-6:
            return k_s * (_turn(yaw0, yaw1) if yaw0 is not None else 0.0)
        b = math.atan2(dy, dx)
        dep = _turn(yaw0, b) if yaw0 is not None else 0.0
        return k_s * (dep + _turn(b, yaw1))

    pts = [(float(q[0]), float(q[1])) for q in xys]
    yw = [float(y) for y in yaws]
    if len(yw) != len(pts):
        raise ValueError("turn_leg_extras: xys and yaws differ in length")
    ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
    a_yaw = float(anchor_yaw) if (anchor_yaw is not None and math.isfinite(float(anchor_yaw))) else None
    yw_ok = [y if math.isfinite(y) else None for y in yw]
    start = [
        _leg(ax, ay, a_yaw, x, y, yaw) if yaw is not None else 0.0
        for (x, y), yaw in zip(pts, yw_ok)
    ]
    pair = [
        [
            0.0 if (u == v or yw_ok[u] is None or yw_ok[v] is None)
            else _leg(pts[u][0], pts[u][1], yw_ok[u], pts[v][0], pts[v][1], yw_ok[v])
            for v in range(len(pts))
        ]
        for u in range(len(pts))
    ]
    return start, pair


def _optimize_min_latency_order_turn_aware(
    seed_order: Sequence[int],
    start_dists: Sequence[float] | np.ndarray,
    pair_dists: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    *,
    stop_fixed_s: float,
    travel_s_per_m: float,
    budget_s: Optional[float],
    max_iters: int,
    max_wall_ms: float,
    heartbeat: Optional[Callable[[], None]],
    work_budget: Optional[int],
    safety_wall_ms: Optional[float],
    stats: Optional[dict],
    start_extra_s: Sequence[float] | np.ndarray,
    pair_extra_s: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[list[int], float]:
    """L3: `optimize_min_latency_order` whose latency objective adds per-leg turn seconds.

    Objective: sum_i w_i * T_i with leg times fixed + spm * d + extra (start_extra_s[u] for the first leg,
    pair_extra_s[u][v] for u -> v; asymmetric). Budget feasibility and the returned estimate use the
    distance-only leg times (identical to the OFF path), so PREFIX / TAIL accounting is unchanged and
    only the order moves. Same search as the OFF path (exact-reversal seed, best-improvement 2-opt, then
    Or-opt 1/2/3 with both block directions, final `_eval` acceptance); every candidate is scored exactly
    for an asymmetric cost: a reversed 2-opt segment is re-walked in its new direction and the distance
    delta uses the reversed-edge prefix sums. Stop test: `work_budget` (Item C units, + safety ceiling) when
    given, else the `max_wall_ms` deadline. `stats` gets turn_aware, units, iters, budget_hit,
    safety_hit, deadline_hit, converged, wall_ms.
    """
    t_start = time.perf_counter()
    wb = int(work_budget) if work_budget is not None else None
    if wb is not None:
        safety_deadline = (
            t_start + float(safety_wall_ms) * 1e-3
            if (safety_wall_ms is not None and math.isfinite(float(safety_wall_ms)) and float(safety_wall_ms) > 0.0)
            else float("inf")
        )
        deadline = float("inf")
    else:
        safety_deadline = float("inf")
        deadline = t_start + max(0.0, float(max_wall_ms)) * 1e-3
    st = stats if stats is not None else {}
    st.update(turn_aware=True, work_budget=wb, units=0, iters=0, budget_hit=False, safety_hit=False,
              deadline_hit=False, converged=False)
    units = 0

    def _over() -> bool:
        if wb is not None and units >= wb:
            st["budget_hit"] = True
            return True
        now = time.perf_counter()
        if now >= safety_deadline:
            st["safety_hit"] = True
            return True
        if now >= deadline:
            st["deadline_hit"] = True
            return True
        return False

    def _done(order: list[int], est: float, *, converged: bool = False) -> tuple[list[int], float]:
        st["units"] = int(units)
        st["converged"] = bool(converged)
        st["wall_ms"] = round((time.perf_counter() - t_start) * 1e3, 3)
        return order, est

    m = len(seed_order)
    if m == 0:
        return _done([], 0.0, converged=True)
    sd = np.asarray(start_dists, dtype=np.float64).ravel()
    pd = np.asarray(pair_dists, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    fixed = max(0.0, float(stop_fixed_s))
    spm = max(0.0, float(travel_s_per_m))
    if m == 1:
        u0 = int(seed_order[0])
        return _done([u0], fixed + spm * float(sd[u0]), converged=True)

    n = len(sd)
    sx = np.asarray(start_extra_s, dtype=np.float64).ravel()
    px = np.asarray(pair_extra_s, dtype=np.float64)
    if sx.shape != (n,) or px.shape != (n, n):
        raise ValueError(f"turn extras must be ({n},) and ({n}, {n}), got {sx.shape} and {px.shape}")

    def _x(v: float) -> float:
        return float(v) if (math.isfinite(float(v)) and float(v) > 0.0) else 0.0

    # Budget / estimate legs (distance only, == OFF path) and objective legs (+ turn seconds).
    sd_d = [fixed + spm * float(sd[u]) for u in range(n)]
    pd_d = [[fixed + spm * float(pd[u, v]) for v in range(n)] for u in range(n)]
    sd_c = [sd_d[u] + _x(sx[u]) for u in range(n)]
    pd_c = [[pd_d[u][v] + _x(px[u, v]) for v in range(n)] for u in range(n)]
    w_l = [max(0.0, float(w_arr[u])) for u in range(n)]
    bud_lim = (float(budget_s) + 1e-6) if budget_s is not None else float("inf")

    def _eval(seq: Sequence[int]) -> tuple[float, float]:
        """(turn-aware weighted latency, distance-only total estimate)."""
        u0 = seq[0]
        t = sd_c[u0]
        t_d = sd_d[u0]
        lat = w_l[u0] * t
        prev = u0
        for u in seq[1:]:
            t += pd_c[prev][u]
            t_d += pd_d[prev][u]
            lat += w_l[u] * t
            prev = u
        return lat, t_d

    cur = [int(u) for u in seed_order]
    cur_lat, cur_est = _eval(cur)
    if not math.isfinite(cur_est) or _over():
        return _done(cur, cur_est)
    eff_bud_lim = bud_lim if cur_est <= bud_lim else (cur_est + 1e-6)
    rev = cur[::-1]
    rev_lat, rev_est = _eval(rev)
    if rev_est <= eff_bud_lim and rev_lat + 1e-6 < cur_lat:
        cur, cur_lat, cur_est = rev, rev_lat, rev_est

    iter_cap = max(1, min(int(max_iters), 16 if m <= 32 else 6))
    timed_out = False
    converged = False
    for it_idx in range(iter_cap):
        if _over():
            break
        st["iters"] = it_idx + 1
        if heartbeat is not None and it_idx > 0 and it_idx % 2 == 0:
            heartbeat()
        improved = False

        def _build_prefix() -> tuple[list[float], list[float], list[float], list[float], list[float]]:
            pt = [0.0] * m
            pl = [0.0] * m
            t_acc = sd_c[cur[0]]
            l_acc = w_l[cur[0]] * t_acc
            pt[0] = t_acc
            pl[0] = l_acc
            for r in range(1, m):
                t_acc += pd_c[cur[r - 1]][cur[r]]
                l_acc += w_l[cur[r]] * t_acc
                pt[r] = t_acc
                pl[r] = l_acc
            sw = [0.0] * (m + 1)
            for r in range(m - 1, -1, -1):
                sw[r] = sw[r + 1] + w_l[cur[r]]
            # Distance-only edge prefix sums along cur (forward) and against it (reversed edges).
            fd = [0.0] * m
            rd = [0.0] * m
            for r in range(1, m):
                fd[r] = fd[r - 1] + pd_d[cur[r - 1]][cur[r]]
                rd[r] = rd[r - 1] + pd_d[cur[r]][cur[r - 1]]
            return pt, pl, sw, fd, rd

        pref_t, pref_lat, suff_w, fwd_d, rev_d = _build_prefix()

        # 1) 2-opt best-improvement: segment cur[i..j] reversed and re-walked in its new direction.
        best_2opt = None
        best_lat = cur_lat
        for i in range(m - 1):
            if _over():
                timed_out = True
                break
            prev_i = cur[i - 1] if i > 0 else -1
            base_t = 0.0 if i == 0 else pref_t[i - 1]
            base_lat = 0.0 if i == 0 else pref_lat[i - 1]
            in_d_old = sd_d[cur[i]] if i == 0 else pd_d[prev_i][cur[i]]
            for j in range(i + 1, m):
                units += 1 + (j - i)
                in_d_new = sd_d[cur[j]] if i == 0 else pd_d[prev_i][cur[j]]
                out_d_old = pd_d[cur[j]][cur[j + 1]] if j + 1 < m else 0.0
                out_d_new = pd_d[cur[i]][cur[j + 1]] if j + 1 < m else 0.0
                dt_d = (in_d_new + (rev_d[j] - rev_d[i]) + out_d_new) - (in_d_old + (fwd_d[j] - fwd_d[i]) + out_d_old)
                if cur_est + dt_d > eff_bud_lim:
                    continue
                new_before_i = sd_c[cur[j]] if i == 0 else pd_c[prev_i][cur[j]]
                t_r = base_t + new_before_i
                lat_r = base_lat + w_l[cur[j]] * t_r
                p_u = cur[j]
                for r in range(j - 1, i - 1, -1):
                    u = cur[r]
                    t_r += pd_c[p_u][u]
                    lat_r += w_l[u] * t_r
                    p_u = u
                if j + 1 < m:
                    dt_after = (t_r + pd_c[cur[i]][cur[j + 1]]) - (pref_t[j] + pd_c[cur[j]][cur[j + 1]])
                    lat_r += (cur_lat - pref_lat[j]) + dt_after * suff_w[j + 1]
                if lat_r + 1e-6 < best_lat:
                    best_lat = lat_r
                    best_2opt = (i, j)
        if best_2opt is not None:
            i_b, j_b = best_2opt
            trial_2 = cur[:i_b] + cur[i_b:j_b + 1][::-1] + cur[j_b + 1:]
            t_lat2, t_est2 = _eval(trial_2)
            if t_est2 <= eff_bud_lim and t_lat2 + 1e-6 < cur_lat:
                cur, cur_lat, cur_est = trial_2, t_lat2, t_est2
                improved = True
                if not timed_out:
                    pref_t, pref_lat, suff_w, fwd_d, rev_d = _build_prefix()
        if timed_out or _over():
            break

        # 2) Or-opt best-improvement: relocate a block of 1 / 2 / 3 (both directions for len >= 2).
        best_or = None
        best_lat = cur_lat
        for seg_len in (1, 2, 3):
            if seg_len >= m or timed_out:
                continue
            for i in range(m - seg_len + 1):
                if _over():
                    timed_out = True
                    break
                blk = cur[i:i + seg_len]
                m0 = i + seg_len

                def _rm(sdx: list[float], pdx: list[list[float]]) -> float:
                    c_in = sdx[cur[0]] if i == 0 else pdx[cur[i - 1]][cur[i]]
                    c_out = pdx[cur[m0 - 1]][cur[m0]] if m0 < m else 0.0
                    if i == 0:
                        c_bridge = sdx[cur[seg_len]]
                    elif m0 < m:
                        c_bridge = pdx[cur[i - 1]][cur[m0]]
                    else:
                        c_bridge = 0.0
                    return c_bridge - (c_in + c_out)

                dt_rm_c = _rm(sd_c, pd_c)
                dt_rm_d = _rm(sd_d, pd_d)
                orig_int_c = sum(pd_c[blk[r]][blk[r + 1]] for r in range(seg_len - 1))
                orig_int_d = sum(pd_d[blk[r]][blk[r + 1]] for r in range(seg_len - 1))
                rem = cur[:i] + cur[m0:]
                rem_len = len(rem)
                variants = (blk,) if seg_len == 1 else (blk, blk[::-1])
                t_pre_i = 0.0 if i == 0 else pref_t[i - 1]
                lat_pre_i = 0.0 if i == 0 else pref_lat[i - 1]
                suff_after_i_lat = (cur_lat - pref_lat[m0 - 1]) if m0 < m else 0.0
                suff_after_i_w = suff_w[m0]
                t_new_m0 = (sd_c[cur[m0]] if i == 0 else (t_pre_i + pd_c[cur[i - 1]][cur[m0]])) if m0 < m else 0.0
                dt_mid_after = (t_new_m0 - pref_t[m0]) if m0 < m else 0.0
                for v_blk in variants:
                    b0, b1 = v_blk[0], v_blk[-1]
                    dt_int_c = sum(pd_c[v_blk[r]][v_blk[r + 1]] for r in range(seg_len - 1)) - orig_int_c
                    dt_int_d = sum(pd_d[v_blk[r]][v_blk[r + 1]] for r in range(seg_len - 1)) - orig_int_d
                    for pos in range(rem_len + 1):
                        if pos == i and v_blk is blk:
                            continue
                        units += 1 + seg_len
                        if pos == 0:
                            dt_ins_d = sd_d[b0] + pd_d[b1][rem[0]] - sd_d[rem[0]]
                            dt_ins_c = sd_c[b0] + pd_c[b1][rem[0]] - sd_c[rem[0]]
                        elif pos == rem_len:
                            dt_ins_d = pd_d[rem[-1]][b0]
                            dt_ins_c = pd_c[rem[-1]][b0]
                        else:
                            a_u, z_u = rem[pos - 1], rem[pos]
                            dt_ins_d = pd_d[a_u][b0] + pd_d[b1][z_u] - pd_d[a_u][z_u]
                            dt_ins_c = pd_c[a_u][b0] + pd_c[b1][z_u] - pd_c[a_u][z_u]
                        if cur_est + (dt_rm_d + dt_ins_d + dt_int_d) > eff_bud_lim:
                            continue
                        dt_tot = dt_rm_c + dt_ins_c + dt_int_c
                        if pos < i:
                            t_r = 0.0 if pos == 0 else pref_t[pos - 1]
                            lat_r = 0.0 if pos == 0 else pref_lat[pos - 1]
                            p_u = -1 if pos == 0 else cur[pos - 1]
                            for u in v_blk:
                                t_r += sd_c[u] if p_u < 0 else pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            dt_mid = (t_r + pd_c[b1][cur[pos]]) - pref_t[pos]
                            orig_mid_lat = pref_lat[i - 1] - (0.0 if pos == 0 else pref_lat[pos - 1])
                            lat_r += orig_mid_lat + dt_mid * (suff_w[pos] - suff_w[i])
                            if m0 < m:
                                lat_r += suff_after_i_lat + dt_tot * suff_after_i_w
                        elif pos == i:
                            t_r = t_pre_i
                            lat_r = lat_pre_i
                            p_u = -1 if i == 0 else cur[i - 1]
                            for u in v_blk:
                                t_r += sd_c[u] if p_u < 0 else pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            if m0 < m:
                                lat_r += suff_after_i_lat + dt_tot * suff_after_i_w
                        else:
                            m1 = pos + seg_len
                            lat_r = lat_pre_i + (pref_lat[m1 - 1] - pref_lat[m0 - 1]) + dt_mid_after * (suff_w[m0] - suff_w[m1])
                            t_r = pref_t[m1 - 1] + dt_mid_after
                            p_u = cur[m1 - 1]
                            for u in v_blk:
                                t_r += pd_c[p_u][u]
                                lat_r += w_l[u] * t_r
                                p_u = u
                            if m1 < m:
                                lat_r += (cur_lat - pref_lat[m1 - 1]) + dt_tot * suff_w[m1]
                        if lat_r + 1e-6 < best_lat:
                            best_lat = lat_r
                            best_or = (i, seg_len, pos, v_blk)
        if best_or is not None:
            i_o, sl_o, pos_o, vblk_o = best_or
            rem_o = cur[:i_o] + cur[i_o + sl_o:]
            cand_or = rem_o[:pos_o] + vblk_o + rem_o[pos_o:]
            t_lat_o, t_est_o = _eval(cand_or)
            if t_est_o <= eff_bud_lim and t_lat_o + 1e-6 < cur_lat:
                cur, cur_lat, cur_est = cand_or, t_lat_o, t_est_o
                improved = True

        if timed_out:
            break
        if not improved:
            converged = True
            break
    else:
        converged = True

    return _done(cur, cur_est, converged=converged)


def select_budget_open_tsp(
    start_dists: Sequence[float] | np.ndarray,
    pair_dists: np.ndarray,
    weights: Sequence[float] | np.ndarray,
    patch_counts: Sequence[int] | np.ndarray,
    budget_s: float,
    *,
    stop_fixed_s: float = 7.5,
    travel_s_per_m: float = 6.5,
    pose_drop_tiers: Optional[Sequence[int]] = None,
    pose_has_compact: Optional[Sequence[bool]] = None,
    latency_order_enabled: bool = False,
    heartbeat: Optional[Callable[[], None]] = None,
) -> tuple[list[int], float]:
    """Select the pose subset maximizing weighted yield within `budget_s` and order via Open-TSP (gamma=0).

    Uses real measured leg cost `stop_fixed_s + travel_s_per_m * d_m`.
    Strictly enforces `est_s <= budget_s + 1e-6` (returning `([], 0.0)` when no pose fits,
    and accepting exact boundary `est_s == budget_s`).
    For `k <= 12`, runs bounded exact branch-and-bound maximizing raw total weighted yield
    (ties broken by compact-face weight, then lower tour duration). For larger `k` (<= 32),
    evaluates three strictly feasible candidates:
      - Candidate B: global 2-opt pruning by lowest `eff_yield / saved_s` (no shadow penalty);
      - Candidate A: weight-per-cost greedy cheapest-insertion orienteering;
      - Candidate C: highest-weight-first seeded orienteering (seeds top-weight compact & multi-patch hubs);
    plus a fast O(1) 1-swap polish, returning the strictly feasible subset with highest raw weighted yield.
    """
    sd = np.asarray(start_dists, dtype=np.float64).ravel()
    pd = np.asarray(pair_dists, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    cnt_arr = np.asarray(patch_counts, dtype=np.int32).ravel()
    k = len(sd)
    if k == 0:
        return [], 0.0

    fixed = max(0.0, float(stop_fixed_s))
    spm = max(0.0, float(travel_s_per_m))
    bud = max(0.0, float(budget_s))
    if bud <= 1e-6 or bud + 1e-6 < fixed:
        return [], 0.0

    def _est_s(order: Sequence[int]) -> float:
        if not order:
            return 0.0
        tot = fixed + spm * float(sd[order[0]])
        for a, b in zip(order, order[1:]):
            tot += fixed + spm * float(pd[a, b])
        return tot

    def _fast_2opt(order: list[int]) -> list[int]:
        """Single fast deterministic 2-opt polish on an existing order (O(m^2), <0.1 ms)."""
        m = len(order)
        if m <= 2:
            return list(order)
        ord_l = list(order)
        improved = True
        iters = 0
        while improved and iters < 8:
            improved = False
            iters += 1
            for i in range(m - 1):
                for j in range(i + 1, m):
                    if i == 0:
                        old_c = float(sd[ord_l[0]]) + (float(pd[ord_l[j], ord_l[j + 1]]) if j + 1 < m else 0.0)
                        new_c = float(sd[ord_l[j]]) + (float(pd[ord_l[0], ord_l[j + 1]]) if j + 1 < m else 0.0)
                    else:
                        old_c = float(pd[ord_l[i - 1], ord_l[i]]) + (float(pd[ord_l[j], ord_l[j + 1]]) if j + 1 < m else 0.0)
                        new_c = float(pd[ord_l[i - 1], ord_l[j]]) + (float(pd[ord_l[i], ord_l[j + 1]]) if j + 1 < m else 0.0)
                    if new_c + 1e-9 < old_c:
                        ord_l[i:j + 1] = reversed(ord_l[i:j + 1])
                        improved = True
        return ord_l

    def _order_sub(idxs: list[int]) -> list[int]:
        if len(idxs) <= 1:
            return list(idxs)
        sub_sd = sd[idxs]
        sub_pd = pd[np.ix_(idxs, idxs)]
        rel = solve_open_tsp_2opt(sub_sd, sub_pd, heartbeat=heartbeat)
        reord = [idxs[r] for r in rel]
        return reord if _est_s(reord) <= _est_s(idxs) + 1e-9 else list(idxs)

    full_order = solve_open_tsp_2opt(sd, pd, heartbeat=heartbeat)
    full_est = _est_s(full_order)
    if full_est <= bud + 1e-6:
        if latency_order_enabled and len(full_order) >= 2:
            return optimize_min_latency_order(
                full_order, sd, pd, w_arr,
                stop_fixed_s=fixed, travel_s_per_m=spm, budget_s=bud, heartbeat=heartbeat,
            )
        return full_order, full_est
    if k <= 1:
        return [], 0.0

    if pose_has_compact is not None and len(pose_has_compact) == k:
        is_compact = [bool(c) for c in pose_has_compact]
    else:
        is_compact = [False] * k

    if pose_drop_tiers is not None and len(pose_drop_tiers) == k:
        drop_tier = [int(t) for t in pose_drop_tiers]
    else:
        drop_tier = [2 if is_compact[i] else (0 if int(cnt_arr[i]) <= 1 else 1) for i in range(k)]

    # Mild near-tie preference for >=2-patch poses only inside heuristic ratios; objective is pure raw weight
    eff_w = np.array(
        [float(w_arr[i]) * (1.10 if int(cnt_arr[i]) >= 2 else 1.0) for i in range(k)],
        dtype=np.float64,
    )

    def _subset_score(idxs: Sequence[int]) -> tuple[float, float, int, float]:
        raw_w = sum(float(w_arr[i]) for i in idxs)
        comp_w = sum(float(w_arr[i]) for i in idxs if is_compact[i])
        comp_n = sum(1 for i in idxs if is_compact[i])
        return (round(raw_w, 6), round(comp_w, 6), comp_n, -_est_s(idxs))

    def _best_insert_delta(cur: list[int], u: int) -> tuple[float, int]:
        if not cur:
            return fixed + spm * float(sd[u]), 0
        dt = float("inf")
        bpos = len(cur)
        d0 = (fixed + spm * float(sd[u]) + fixed + spm * float(pd[u, cur[0]])) - (
            fixed + spm * float(sd[cur[0]])
        )
        if d0 < dt:
            dt, bpos = d0, 0
        for pos in range(1, len(cur)):
            dp = (
                fixed + spm * float(pd[cur[pos - 1], u])
                + fixed + spm * float(pd[u, cur[pos]])
                - (fixed + spm * float(pd[cur[pos - 1], cur[pos]]))
            )
            if dp < dt:
                dt, bpos = dp, pos
        de = fixed + spm * float(pd[cur[-1], u])
        if de < dt:
            dt, bpos = de, len(cur)
        return dt, bpos

    def _greedy_fill(seed: list[int], pool: set[int], *, by_weight: bool = False) -> list[int]:
        cur = _fast_2opt(seed) if seed else []
        rem = set(pool)
        cur_est = _est_s(cur)
        step = 0
        reordered_once = False
        while rem:
            if heartbeat is not None and step > 0 and step % 4 == 0:
                heartbeat()
            step += 1
            best_choice = None
            for u in rem:
                dt, bpos = _best_insert_delta(cur, u)
                if cur_est + dt <= bud + 1e-6:
                    if by_weight:
                        key = (round(float(w_arr[u]), 6), int(is_compact[u]), float(eff_w[u]) / max(dt, 1.0), -dt)
                    else:
                        key = (float(eff_w[u]) / max(dt, 1.0), round(float(w_arr[u]), 6), int(is_compact[u]), -dt)
                    if best_choice is None or key > best_choice[0]:
                        best_choice = (key, u, bpos)
            if best_choice is None:
                if not reordered_once and len(cur) >= 3:
                    reordered_once = True
                    cur = _order_sub(cur)
                    cur_est = _est_s(cur)
                    continue
                break
            _, u_pick, pos_pick = best_choice
            cur.insert(pos_pick, u_pick)
            rem.remove(u_pick)
            reordered_once = False
            if len(cur) >= 3:
                cur = _fast_2opt(cur)
            cur_est = _est_s(cur)
        return _order_sub(cur) if cur else []

    # Candidate B: Hierarchical global 2-opt pruning (tier 0: wall/1-p long -> tier 1: long-only ->
    # tier 2: protected shadow & compact poses pruned last, by lowest eff_yield / saved_s).
    cand_b = list(full_order)
    est_b = full_est
    prune_step = 0
    while len(cand_b) > 0 and est_b > bud + 1e-6:
        if heartbeat is not None and prune_step > 0 and prune_step % 4 == 0:
            heartbeat()
        prune_step += 1
        min_tier = min(drop_tier[node] for node in cand_b)
        worst_idx = -1
        worst_score = float("inf")
        for idx in range(len(cand_b)):
            node = cand_b[idx]
            if drop_tier[node] != min_tier:
                continue
            without = cand_b[:idx] + cand_b[idx + 1:]
            saved = max(est_b - _est_s(without), 0.5)
            score = float(eff_w[node]) / saved
            if score < worst_score:
                worst_score = score
                worst_idx = idx
        if worst_idx < 0:
            break
        cand_b.pop(worst_idx)
        cand_b = _fast_2opt(cand_b)
        est_b = _est_s(cand_b)
    if cand_b:
        cand_b = _order_sub(cand_b)
        est_b = _est_s(cand_b)

    # Candidate A: Weight-per-cost greedy cheapest-insertion orienteering
    cand_a = _greedy_fill([], set(range(k)), by_weight=False)

    # Candidate C: Highest-weight-first seeded orienteering (seeds top-weight compact & multi-patch hubs)
    cand_c = _greedy_fill([], set(range(k)), by_weight=True)

    feasible: list[tuple[list[int], float]] = []
    for c in (cand_b, cand_a, cand_c):
        if c:
            ec = _est_s(c)
            if ec <= bud + 1e-6:
                feasible.append((c, ec))

    best_cand: list[int] = []
    best_est: float = 0.0
    if feasible:
        best_cand, best_est = max(feasible, key=lambda item: _subset_score(item[0]))
    best_sc = _subset_score(best_cand) if best_cand else (-1.0, -1.0, -1, 0.0)

    # Exact branch-and-bound for small instances (k <= 12, capped at 192 TSP evals -> < 4 ms):
    # guarantees exact optimal subset on tight budget boundaries (e.g., compact+long == 45.0 s).
    if k <= 12:
        items_sorted = sorted(range(k), key=lambda i: (-float(w_arr[i]), -int(is_compact[i]), float(sd[i])))
        suffix_w = [0.0] * (k + 1)
        for idx_s in range(k - 1, -1, -1):
            suffix_w[idx_s] = suffix_w[idx_s + 1] + float(w_arr[items_sorted[idx_s]])
        # Lower bound on incremental edge cost for adding any remaining node
        min_in_edge = np.array(
            [
                min(
                    float(sd[i]),
                    min((float(pd[j, i]) for j in range(k) if j != i), default=float(sd[i])),
                )
                for i in range(k)
            ],
            dtype=np.float64,
        )
        evals = [0]

        def _bnb(pos: int, chosen: list[int], cur_w: float, lb_cost: float) -> None:
            nonlocal best_cand, best_est, best_sc
            if evals[0] >= 192:
                return
            # Optimistic weight bound: cannot beat current best raw weight (unless tied for compact tie-break)
            if round(cur_w + suffix_w[pos], 6) < best_sc[0] - 1e-9:
                return
            if pos == k:
                if not chosen:
                    return
                evals[0] += 1
                ord_c = _fast_2opt(chosen)
                est_c = _est_s(ord_c)
                if est_c > bud + 1e-6:
                    ord_c = _order_sub(chosen)
                    est_c = _est_s(ord_c)
                if est_c <= bud + 1e-6:
                    sc = _subset_score(ord_c)
                    if sc > best_sc:
                        best_cand, best_est, best_sc = ord_c, est_c, sc
                return
            u = items_sorted[pos]
            # Branch 1: include u if optimistic lower bound fits
            next_lb = (fixed + spm * float(sd[u])) if not chosen else (lb_cost + fixed + spm * float(min_in_edge[u]))
            if next_lb <= bud + 1e-6:
                chosen.append(u)
                _bnb(pos + 1, chosen, cur_w + float(w_arr[u]), next_lb)
                chosen.pop()
            # Branch 2: exclude u
            _bnb(pos + 1, chosen, cur_w, lb_cost)

        _bnb(0, [], 0.0, 0.0)
        if best_cand:
            best_cand = _order_sub(best_cand)
            best_est = _est_s(best_cand)
    elif best_cand:
        # Fast O(1) 1-swap polish for larger k (<= 32): try swapping top-4 omitted high-weight poses
        # for bottom-4 included poses via cheap insertion + _fast_2opt (< 1 ms).
        omitted_top = sorted(
            (i for i in range(k) if i not in best_cand and fixed + spm * float(sd[i]) <= bud + 1e-6),
            key=lambda i: (-float(w_arr[i]), -int(is_compact[i]), float(sd[i])),
        )[:4]
        rm_bot = sorted(range(len(best_cand)), key=lambda idx_rm: float(w_arr[best_cand[idx_rm]]))[:4]
        for u in omitted_top:
            for idx_rm in rm_bot:
                if float(w_arr[u]) + 1e-9 < float(w_arr[best_cand[idx_rm]]):
                    continue
                base_rm = best_cand[:idx_rm] + best_cand[idx_rm + 1:]
                _, bpos = _best_insert_delta(base_rm, u)
                tr = base_rm[:bpos] + [u] + base_rm[bpos:]
                tr_ord = _fast_2opt(tr)
                tr_est = _est_s(tr_ord)
                if tr_est <= bud + 1e-6:
                    sc = _subset_score(tr_ord)
                    if sc > best_sc:
                        best_cand, best_est, best_sc = tr_ord, tr_est, sc
        if best_cand:
            best_cand = _order_sub(best_cand)
            best_est = _est_s(best_cand)

    if not best_cand or best_est > bud + 1e-6:
        return [], 0.0
    if latency_order_enabled and len(best_cand) >= 2:
        return optimize_min_latency_order(
            best_cand, sd, pd, w_arr,
            stop_fixed_s=fixed, travel_s_per_m=spm, budget_s=bud, heartbeat=heartbeat,
        )
    # Between the pure geodesic Open-TSP path and its exact reversal (identical edges,
    # zero zigzagging), prefer the high-yield-first direction when total duration stays
    # within 6 s of shortest geodesic length and strictly within budget.
    if len(best_cand) >= 3:
        rev_cand = list(reversed(best_cand))
        rev_est = _est_s(rev_cand)
        if rev_est <= bud + 1e-6 and rev_est <= best_est + 6.0:
            n_bc = len(best_cand)
            fwd_front = sum(float(w_arr[u]) * (n_bc - r) for r, u in enumerate(best_cand))
            rev_front = sum(float(w_arr[u]) * (n_bc - r) for r, u in enumerate(rev_cand))
            if rev_front > fwd_front * 1.05:
                best_cand, best_est = rev_cand, rev_est
    return best_cand, best_est


def _batch_direct_readable_mask(
    robot_xy: Sequence[float],
    face_xy: np.ndarray,
    face_norm: np.ndarray,
    *,
    max_range_m: float = 4.30,
    max_incidence_deg: float = 60.0,
    marker_size_m: float = 0.10,
    min_edge_px: float = 22.0,
    camera_k=None,
    width_px: Optional[int] = None,
    height_px: Optional[int] = None,
    margin_px: float = FOV_MARGIN_PX,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact `quad_readable_mask` when aiming directly at each face point `i` from `robot_xy`.

    Returns `(readable_mask, direct_yaws)` where `direct_yaws[i] = atan2(face_xy[i, 1] - ry, face_xy[i, 0] - rx)`
    and `readable_mask[i]` matches `quad_readable_mask(_camera_xy_for_yaw(robot_xy, direct_yaws[i]), direct_yaws[i], ...)`.
    """
    pts = np.atleast_2d(np.asarray(face_xy, dtype=np.float64))[:, :2]
    nrm = np.atleast_2d(np.asarray(face_norm, dtype=np.float64))[:, :2]
    n = len(pts)
    ok = np.zeros(n, dtype=bool)
    if n == 0:
        return ok, np.empty(0, dtype=np.float64)
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    h_dir = np.arctan2(pts[:, 1] - ry, pts[:, 0] - rx)
    c_y = np.cos(h_dir)
    s_y = np.sin(h_dir)
    cx_w = rx - CAM_BACK_M * c_y
    cy_w = ry - CAM_BACK_M * s_y

    to_cam_x = cx_w - pts[:, 0]
    to_cam_y = cy_w - pts[:, 1]
    r = np.hypot(to_cam_x, to_cam_y)
    cos_min = math.cos(math.radians(float(max_incidence_deg)))
    cos_inc = (to_cam_x * nrm[:, 0] + to_cam_y * nrm[:, 1]) / np.maximum(r, 1e-9)
    pre = (r >= 0.25) & (r <= float(max_range_m)) & (cos_inc >= cos_min)
    idx = np.flatnonzero(pre)
    if not len(idx):
        return ok, h_dir

    fx, fy, cx_px, cy_px, w_px, h_px = _camera_intrinsics(camera_k, width_px, height_px)
    half_s = 0.5 * float(marker_size_m)
    p_sub = pts[idx]
    n_sub = nrm[idx]
    c_sub = c_y[idx]
    s_sub = s_y[idx]
    cx_sub = cx_w[idx]
    cy_sub = cy_w[idx]
    tx = -n_sub[:, 1]
    ty = n_sub[:, 0]

    pl_x = p_sub[:, 0] - half_s * tx - cx_sub
    pl_y = p_sub[:, 1] - half_s * ty - cy_sub
    pr_x = p_sub[:, 0] + half_s * tx - cx_sub
    pr_y = p_sub[:, 1] + half_s * ty - cy_sub

    zl = pl_x * c_sub + pl_y * s_sub
    zr = pr_x * c_sub + pr_y * s_sub
    in_front = (zl > 0.20) & (zr > 0.20)
    if not np.any(in_front):
        return ok, h_dir

    idx2 = idx[in_front]
    zl = zl[in_front]
    zr = zr[in_front]
    c2 = c_sub[in_front]
    s2 = s_sub[in_front]
    xl = pl_x[in_front] * s2 - pl_y[in_front] * c2
    xr = pr_x[in_front] * s2 - pr_y[in_front] * c2

    ul = fx * (xl / zl) + cx_px
    ur = fx * (xr / zr) + cx_px

    dy_top = CAM_Z_M - (MARKER_REF_Z_M + half_s)
    dy_bot = CAM_Z_M - (MARKER_REF_Z_M - half_s)
    vt_l = fy * (dy_top / zl) + cy_px
    vb_l = fy * (dy_bot / zl) + cy_px
    vt_r = fy * (dy_top / zr) + cy_px
    vb_r = fy * (dy_bot / zr) + cy_px

    m_px = float(margin_px)
    in_fov = (
        (np.minimum(ul, ur) >= m_px)
        & (np.maximum(ul, ur) <= w_px - m_px)
        & (np.minimum(vt_l, vt_r) >= m_px)
        & (np.maximum(vb_l, vb_r) <= h_px - m_px)
    )
    proj_w = np.abs(ur - ul)
    proj_h = np.minimum(np.abs(vb_l - vt_l), np.abs(vb_r - vt_r))
    min_e = float(min_edge_px)
    readable = in_fov & (proj_w >= min_e) & (proj_h >= min_e)
    ok[idx2[readable]] = True
    return ok, h_dir


def _camera_xy_for_yaw(robot_xy: Sequence[float], yaw: float) -> tuple[float, float]:
    """Camera optical center `(cx, cy)` in map frame for base pose `(rx, ry, yaw)`."""
    return (
        float(robot_xy[0]) - CAM_BACK_M * math.cos(float(yaw)),
        float(robot_xy[1]) - CAM_BACK_M * math.sin(float(yaw)),
    )


def _patch_planar_tangent(patch: NflbPatch, robot_xy: Sequence[float]) -> tuple[float, float]:
    """Unit planar tangent along `patch` perpendicular to its outward normal."""
    nx, ny = float(patch.normal[0]), float(patch.normal[1])
    nn = math.hypot(nx, ny)
    if nn <= 1e-9:
        dx = float(robot_xy[0]) - float(patch.xy[0])
        dy = float(robot_xy[1]) - float(patch.xy[1])
        dn = math.hypot(dx, dy)
        if dn <= 1e-9:
            return (0.0, 1.0)
        nx, ny = dx / dn, dy / dn
    else:
        nx, ny = nx / nn, ny / nn
    return (-ny, nx)


def _segment_optical_span(
    q_lo: Sequence[float],
    q_mid: Sequence[float],
    q_hi: Sequence[float],
    cam_xy: Sequence[float],
) -> tuple[float, float]:
    """Exact unclipped `(center_bearing_rad, half_span_rad)` of segment `[q_lo, q_hi]` from `cam_xy`."""
    cx, cy = float(cam_xy[0]), float(cam_xy[1])
    bc = math.atan2(float(q_mid[1]) - cy, float(q_mid[0]) - cx)
    blo = math.atan2(float(q_lo[1]) - cy, float(q_lo[0]) - cx)
    bhi = math.atan2(float(q_hi[1]) - cy, float(q_hi[0]) - cx)
    dlo = float(wrap_angle(blo - bc))
    dhi = float(wrap_angle(bhi - bc))
    bmin = bc + min(dlo, dhi, 0.0)
    bmax = bc + max(dlo, dhi, 0.0)
    return float(wrap_angle(0.5 * (bmin + bmax))), 0.5 * (bmax - bmin)


def _segment_in_fov(
    q_lo: Sequence[float],
    q_mid: Sequence[float],
    q_hi: Sequence[float],
    cam_xy: Sequence[float],
    cam_yaw: float,
    half_fov_rad: float,
) -> bool:
    """True iff all optical edges of `[q_lo, q_hi]` lie in front of camera and inside `±half_fov_rad`."""
    cx, cy = float(cam_xy[0]), float(cam_xy[1])
    cyaw = float(cam_yaw)
    c_y, s_y = math.cos(cyaw), math.sin(cyaw)
    hf = float(half_fov_rad) + 1e-9
    for q in (q_lo, q_mid, q_hi):
        dx = float(q[0]) - cx
        dy = float(q[1]) - cy
        if (dx * c_y + dy * s_y) <= 0.20:
            return False
        if abs(float(wrap_angle(math.atan2(dy, dx) - cyaw))) > hf:
            return False
    return True


def _patch_optical_span(
    patch: NflbPatch,
    robot_xy: Sequence[float],
    patch_size_m: float,
    marker_size_m: float = 0.10,
    *,
    cam_xy: Optional[Sequence[float]] = None,
) -> tuple[float, float]:
    """Exact unclipped optical angular span `(center_rad, half_span_rad)` of a planar patch's real edges."""
    tx, ty = _patch_planar_tangent(patch, robot_xy)
    half_p = max(0.5 * float(patch_size_m), 0.5 * float(marker_size_m))
    px, py = float(patch.xy[0]), float(patch.xy[1])
    e_lo = (px - half_p * tx, py - half_p * ty)
    e_hi = (px + half_p * tx, py + half_p * ty)
    ref_xy = robot_xy if cam_xy is None else cam_xy
    return _segment_optical_span(e_lo, (px, py), e_hi, ref_xy)


def optimal_heading_set_cover(
    bearings: Sequence,
    half_fov_cover: float,
    *,
    arr_yaw_buf: float = math.radians(5.0),
    start_yaw: Optional[float] = None,
    min_turn_rad: float = 0.08,
) -> tuple[float, list[float], float, int]:
    """Exact O(N^2) circular minimal-cardinality heading set cover with endpoint-pinned monotonic order.

    Each item in `bearings` may be either a scalar center bearing (radians, zero angular pad)
    or a `(center_bearing_rad, pad_rad)` pair representing a patch's physical angular span
    `[center - pad, center + pad]`. Spans wider than `2 * half_fov_cover` are partitioned
    into contiguous sub-spans without clipping so optical edges are never truncated.

    Returns:
        (first_heading, followup_headings, total_turn_rad, k_headings)
        with all headings wrapped to [-pi, pi) and followup_headings ordered monotonically
        (CCW or CW, whichever minimizes total turn angle; when `start_yaw` is provided,
        total turn includes turning from `start_yaw` to `first_heading`).
    """
    if not bearings:
        return 0.0, [], 0.0, 0
    hf = max(math.radians(5.0), min(float(half_fov_cover), math.pi - 1e-6))
    parsed: list[tuple[float, float]] = []
    for item in bearings:
        if isinstance(item, (tuple, list)):
            bc = float(wrap_angle(float(item[0])))
            pad = max(0.0, float(item[1]))
        else:
            bc = float(wrap_angle(float(item)))
            pad = 0.0
        if pad > hf + 1e-12:
            eff_pad = min(pad, math.pi)
            m_sub = max(2, int(math.ceil(eff_pad / max(hf, 1e-6))))
            sub_pad = eff_pad / float(m_sub)
            lo_edge = bc - eff_pad
            for si in range(m_sub):
                sub_c = float(wrap_angle(lo_edge + (2 * si + 1) * sub_pad))
                parsed.append((sub_c, sub_pad))
        else:
            parsed.append((bc, pad))
    parsed.sort(key=lambda x: x[0])
    uniq: list[tuple[float, float]] = []
    for bc, pad in parsed:
        if uniq and abs(bc - uniq[-1][0]) <= 1e-9:
            uniq[-1] = (uniq[-1][0], max(uniq[-1][1], pad))
        else:
            uniq.append((bc, pad))
    if len(uniq) > 1 and abs((uniq[0][0] + 2.0 * math.pi) - uniq[-1][0]) <= 1e-9:
        uniq[0] = (uniq[0][0], max(uniq[0][1], uniq[-1][1]))
        uniq.pop()

    n = len(uniq)
    if 2.0 * hf >= 2.0 * math.pi - 1e-9:
        h0 = uniq[0][0]
        turn = abs(float(wrap_angle(h0 - float(start_yaw)))) if start_yaw is not None else 0.0
        return h0, [], float(turn), 1

    best = None  # (K, small_step_pen, rounded_turn, mono_pen, -rounded_min_slack, h0, followup, raw_turn)
    min_t = max(0.0, float(min_turn_rad))
    for start in range(n):
        unw: list[tuple[float, float]] = []
        for k in range(n):
            bc, pad = uniq[(start + k) % n]
            if start + k >= n:
                bc += 2.0 * math.pi
            unw.append((bc, pad))
        intervals: list[tuple[float, float]] = []
        i = 0
        while i < n:
            min_lo = unw[i][0] - unw[i][1]
            max_hi = unw[i][0] + unw[i][1]
            j = i
            while j + 1 < n:
                n_lo = min(min_lo, unw[j + 1][0] - unw[j + 1][1])
                n_hi = max(max_hi, unw[j + 1][0] + unw[j + 1][1])
                if n_hi - n_lo <= 2.0 * hf + 1e-12:
                    min_lo, max_hi = n_lo, n_hi
                    j += 1
                else:
                    break
            L = max_hi - hf
            R = min_lo + hf
            if L > R:
                mid = 0.5 * (L + R)
                L = R = mid
            intervals.append((L, R))
            i = j + 1

        K = len(intervals)
        min_slack = min(R - L for L, R in intervals)
        if K == 1:
            L0, R0 = intervals[0]
            mid0 = 0.5 * (L0 + R0)
            if start_yaw is None:
                h = mid0
                turn = 0.0
                small_pen = 0
            else:
                sy = mid0 + float(wrap_angle(float(start_yaw) - mid0))
                if sy < L0:
                    h = L0 if (L0 - sy >= min_t) else min(R0, max(L0, sy + min_t))
                elif sy > R0:
                    h = R0 if (sy - R0 >= min_t) else max(L0, min(R0, sy - min_t))
                else:
                    h = mid0
                turn = abs(h - sy)
                small_pen = 1 if (min_t > 0.0 and turn < min_t - 1e-6) else 0
            cand = (1, small_pen, round(turn, 6), 0, -round(min_slack, 6), float(wrap_angle(h)), [], float(turn))
            if best is None or cand[:5] < best[:5]:
                best = cand
            continue

        L0, R0 = intervals[0]
        Lk, Rk = intervals[-1]
        for direction in (1, -1):
            if direction == 1:
                iv = intervals
                if start_yaw is None:
                    buf = min(max(0.0, float(arr_yaw_buf)), 0.5 * (R0 - L0))
                    h0 = R0 - buf
                    mono_pen = 0
                    sy = None
                else:
                    mid0 = 0.5 * (L0 + R0)
                    sy = mid0 + float(wrap_angle(float(start_yaw) - mid0))
                    if sy <= R0 + 1e-9:
                        lo_h = max(L0, sy + min_t)
                        h0 = min(R0, max(lo_h, mid0)) if lo_h <= R0 else R0
                        mono_pen = 0
                    else:
                        h0 = R0 if (sy - R0 >= min_t) else max(L0, sy - min_t)
                        mono_pen = 1
                hs = [h0] + [0.5 * (L + R) for L, R in iv[1:-1]] + [Lk]
                if min_t > 0.0:
                    # Enforce consecutive step >= min_t strictly inside each valid interval [L_m, R_m]
                    for m in range(1, K):
                        if hs[m] - hs[m - 1] < min_t:
                            hs[m] = min(iv[m][1], hs[m - 1] + min_t)
                    for m in range(K - 2, -1, -1):
                        if hs[m + 1] - hs[m] < min_t:
                            lo_b = iv[m][0]
                            if m == 0 and sy is not None and mono_pen == 0 and sy + min_t <= iv[0][1]:
                                lo_b = max(lo_b, sy + min_t)
                            hs[m] = max(lo_b, hs[m + 1] - min_t)
                turn = (hs[-1] - hs[0]) if sy is None else (abs(hs[0] - sy) + (hs[-1] - hs[0]))
                min_step = min(hs[m] - hs[m - 1] for m in range(1, K))
                if sy is not None:
                    min_step = min(min_step, abs(hs[0] - sy))
                small_pen = 1 if (min_t > 0.0 and min_step < min_t - 1e-6) else 0
            else:
                iv = list(reversed(intervals))
                if start_yaw is None:
                    buf = min(max(0.0, float(arr_yaw_buf)), 0.5 * (Rk - Lk))
                    h0 = Lk + buf
                    mono_pen = 0
                    sy = None
                else:
                    midk = 0.5 * (Lk + Rk)
                    sy = midk + float(wrap_angle(float(start_yaw) - midk))
                    if sy >= Lk - 1e-9:
                        hi_h = min(Rk, sy - min_t)
                        h0 = max(Lk, min(hi_h, midk)) if hi_h >= Lk else Lk
                        mono_pen = 0
                    else:
                        h0 = Lk if (Lk - sy >= min_t) else min(Rk, sy + min_t)
                        mono_pen = 1
                hs = [h0] + [0.5 * (L + R) for L, R in iv[1:-1]] + [R0]
                if min_t > 0.0:
                    for m in range(1, K):
                        if hs[m - 1] - hs[m] < min_t:
                            hs[m] = max(iv[m][0], hs[m - 1] - min_t)
                    for m in range(K - 2, -1, -1):
                        if hs[m] - hs[m + 1] < min_t:
                            hi_b = iv[m][1]
                            if m == 0 and sy is not None and mono_pen == 0 and sy - min_t >= iv[0][0]:
                                hi_b = min(hi_b, sy - min_t)
                            hs[m] = min(hi_b, hs[m + 1] + min_t)
                turn = (hs[0] - hs[-1]) if sy is None else (abs(sy - hs[0]) + (hs[0] - hs[-1]))
                min_step = min(hs[m - 1] - hs[m] for m in range(1, K))
                if sy is not None:
                    min_step = min(min_step, abs(sy - hs[0]))
                small_pen = 1 if (min_t > 0.0 and min_step < min_t - 1e-6) else 0
            cand = (
                K,
                small_pen,
                round(turn, 6),
                mono_pen,
                -round(min_slack, 6),
                float(wrap_angle(hs[0])),
                [float(wrap_angle(x)) for x in hs[1:]],
                float(turn),
            )
            if best is None or cand[:5] < best[:5]:
                best = cand

    return best[5], best[6], best[7], best[0]


class NflbSweepPlanner:
    """Stateful NFLB directional visibility tracker + 2-tier Set-Cover + Open-TSP planner."""

    def __init__(
        self,
        *,
        cell_size: float = 0.15,
        face_bins: int = 8,
        patch_size_m: float = 0.50,
        max_range_m: float = 4.30,
        max_incidence_deg: float = 60.0,
        plan_incidence_deg: float = 56.0,
        min_standoff_m: float = 0.68,
        marker_size_m: float = 0.10,
        min_edge_px: float = 22.0,
        wall_min_run_m: float = 2.20,
        preferred_view_clr_m: float = 0.42,
        min_view_clr_m: float = 0.34,
        max_poses: int = 32,
        new_free_cells_replan: int = 60,
        new_occ_cells_replan: int = 25,
        min_host_span_m: float = 0.20,
        min_host_cells: int = 4,
        min_empty_replan_s: float = 5.0,
        tour_commit_enabled: bool = False,
        full_replan_min_s: float = 90.0,
        full_replan_growth_frac: float = 0.30,
        growth_replan_min_rem_s: float = 150.0,
        min_new_patches_replan: int = 6,
        replan_stable_checks: int = 2,
        budget_aware: bool = False,
        stop_fixed_s: float = 7.5,
        travel_s_per_m: float = 6.5,
        budget_reserve_s: float = 10.0,
        patch_weighting_enabled: bool = False,
        heading_set_cover_enabled: bool = False,
        obs_vfov_envelope_enabled: bool = False,
        obs_marker_z_min_m: float = 0.05,
        obs_marker_z_max_m: float = 0.40,
        obs_min_range_m: float = 0.25,
        obs_max_incidence_deg: float = 60.0,
        tier2_in_tail_enabled: bool = False,
        latency_order_enabled: bool = False,
        prefix_cliff_guard_enabled: bool = False,
        t1_strict_stage3: bool = False,
        latency_first_orienteering: bool = False,
        lfo_alpha: float = 1.0,
        verify_weak_seen_enabled: bool = False,
        t3_opportunistic_heading_enabled: bool = False,
        yaw_departure_opt_enabled: bool = False,
        near_nav_m: float = 0.55,
        promote_recessed_walls: bool = False,
        near_nav_occ_max_m: Optional[float] = None,
        near_nav_unk_max_m: Optional[float] = None,
        recessed_pocket_promote_enabled: bool = False,
        recessed_pocket_dn_thresh_m: float = 0.50,
        last_call_enabled: bool = False,
        last_call_remaining_s: float = 120.0,
        last_call_margin_s: float = 15.0,
        latency_order_deterministic_enabled: bool = False,
        latency_order_units_per_ms: float = LATENCY_ORDER_UNITS_PER_MS_DEFAULT,
        latency_order_safety_wall_ms: float = LATENCY_ORDER_SAFETY_WALL_MS_DEFAULT,
        replan_continuity_enabled: bool = False,
        near_stop_merge_enabled: bool = False,
        turn_aware_leg_cost_enabled: bool = False,
        turn_cost_s_per_rad: float = TURN_COST_S_PER_RAD_DEFAULT,
    ):
        self.cell_size = float(cell_size)
        self.face_bins = int(face_bins)
        self.patch_size_m = float(patch_size_m)
        self.max_range_m = float(max_range_m)
        self.max_incidence_deg = float(max_incidence_deg)
        self.plan_incidence_deg = min(float(plan_incidence_deg), float(max_incidence_deg))
        self.min_standoff_m = float(min_standoff_m)
        self.marker_size_m = float(marker_size_m)
        self.min_edge_px = float(min_edge_px)
        self.wall_min_run_m = float(wall_min_run_m)
        self.preferred_view_clr_m = float(preferred_view_clr_m)
        self.min_view_clr_m = float(min_view_clr_m)
        self.max_poses = max(1, int(max_poses))
        self.new_free_cells_replan = max(1, int(new_free_cells_replan))
        self.new_occ_cells_replan = max(1, int(new_occ_cells_replan))
        self.min_host_span_m = float(min_host_span_m)
        self.min_host_cells = max(1, int(min_host_cells))
        self.min_empty_replan_s = max(0.0, float(min_empty_replan_s))
        self.tour_commit_enabled = bool(tour_commit_enabled)
        self.full_replan_min_s = max(0.0, float(full_replan_min_s))
        self.full_replan_growth_frac = max(0.0, float(full_replan_growth_frac))
        self.growth_replan_min_rem_s = max(0.0, float(growth_replan_min_rem_s))
        self.min_new_patches_replan = max(1, int(min_new_patches_replan))
        self.replan_stable_checks = max(1, int(replan_stable_checks))
        self.budget_aware = bool(budget_aware)
        self.stop_fixed_s = max(0.0, float(stop_fixed_s))
        self.travel_s_per_m = max(0.0, float(travel_s_per_m))
        self.budget_reserve_s = max(0.0, float(budget_reserve_s))
        self.patch_weighting_enabled = bool(patch_weighting_enabled)
        self.heading_set_cover_enabled = bool(heading_set_cover_enabled)
        self.obs_vfov_envelope_enabled = bool(obs_vfov_envelope_enabled)
        z_lo = float(obs_marker_z_min_m)
        z_hi = float(obs_marker_z_max_m)
        if z_lo > z_hi:
            z_lo, z_hi = z_hi, z_lo
        self.obs_marker_z_min_m = z_lo
        self.obs_marker_z_max_m = z_hi
        self.obs_min_range_m = max(0.25, float(obs_min_range_m))
        self.obs_max_incidence_deg = min(float(obs_max_incidence_deg), float(self.max_incidence_deg))
        self.tier2_in_tail_enabled = bool(tier2_in_tail_enabled)
        self.latency_order_enabled = bool(latency_order_enabled)
        self.prefix_cliff_guard_enabled = bool(prefix_cliff_guard_enabled)
        self.t1_strict_stage3 = bool(t1_strict_stage3)
        self.latency_first_orienteering = bool(latency_first_orienteering)
        self.lfo_alpha = max(0.0, min(1.0, float(lfo_alpha)))
        self.verify_weak_seen_enabled = bool(verify_weak_seen_enabled)
        self.t3_opportunistic_heading_enabled = bool(t3_opportunistic_heading_enabled)
        self.yaw_departure_opt_enabled = bool(yaw_departure_opt_enabled)
        nn_m = float(near_nav_m)
        if not math.isfinite(nn_m) or nn_m < 0.25:
            nn_m = 0.55
        self.near_nav_m = nn_m
        self.promote_recessed_walls = bool(promote_recessed_walls)
        nn_occ = float(near_nav_occ_max_m) if near_nav_occ_max_m is not None else nn_m
        if not math.isfinite(nn_occ) or nn_occ < 0.25:
            nn_occ = nn_m
        nn_unk = float(near_nav_unk_max_m) if near_nav_unk_max_m is not None else nn_m
        if not math.isfinite(nn_unk) or nn_unk < 0.25:
            nn_unk = nn_m
        self.near_nav_occ_max_m = nn_occ
        self.near_nav_unk_max_m = nn_unk
        self.recessed_pocket_promote_enabled = bool(recessed_pocket_promote_enabled)
        dn_thr = float(recessed_pocket_dn_thresh_m)
        if not math.isfinite(dn_thr) or dn_thr <= 0.0:
            dn_thr = 0.50
        self.recessed_pocket_dn_thresh_m = dn_thr
        # v11a.13 F1r (default OFF): NFLB endgame "last call" picks the single next stop by
        # Σw(unseen T1) / planner ETA. Its two thresholds are validated only when F1r is enabled, so a
        # dormant config can never stop the planner from starting.
        self.last_call_enabled = bool(last_call_enabled)
        self.last_call_remaining_s = last_call_remaining_s
        self.last_call_margin_s = last_call_margin_s
        if self.last_call_enabled:
            for lc_name in ("last_call_remaining_s", "last_call_margin_s"):
                lc_val = float(getattr(self, lc_name))
                if not math.isfinite(lc_val) or lc_val < 0.0:
                    raise ValueError(f"{lc_name} must be finite and >= 0.0 when last_call_enabled")
                setattr(self, lc_name, lc_val)
        self.last_f1_events: list[dict] = []
        # Item C (default OFF): replace the host wall-clock deadlines of optimize_min_latency_order
        # (8 / 12.5 / 25 ms) by a deterministic work budget round(nominal_ms * units_per_ms); a generous
        # wall-clock safety ceiling only bounds planning latency and is reported when it fires.
        # Validated only when enabled, so a dormant config can never stop the planner from starting.
        self.latency_order_deterministic_enabled = bool(latency_order_deterministic_enabled)
        self.latency_order_units_per_ms = latency_order_units_per_ms
        self.latency_order_safety_wall_ms = latency_order_safety_wall_ms
        if self.latency_order_deterministic_enabled:
            for lo_name in ("latency_order_units_per_ms", "latency_order_safety_wall_ms"):
                lo_val = float(getattr(self, lo_name))
                if not math.isfinite(lo_val) or lo_val <= 0.0:
                    raise ValueError(f"{lo_name} must be finite and > 0.0 when latency_order_deterministic_enabled")
                setattr(self, lo_name, lo_val)
            latency_order_work_budgets(self.latency_order_units_per_ms)   # every call-site budget is valid
        self.last_latency_order_stats: list[dict] = []
        # L1 (default OFF): on pose_failed / pose_unreachable / new_map_growth_90s keep the remaining tour order
        # (insert-only), drop only failed / invalid / unreachable stops and give every still-unseen patch of a
        # dropped stop to a stop of the repaired tour (+ cheapest-insert new growth patches); otherwise the full
        # re-solve runs (next_pose Stage 2). `_repair_dropped`: heads popped by mark_pose_failed since the last
        # next_pose; `last_repair_fallback`: why the last attempted repair gave up (None = repaired / none).
        self.replan_continuity_enabled = bool(replan_continuity_enabled)
        self.repair_count: int = 0
        self.last_repair: Optional[dict] = None
        self.last_repair_fallback: Optional[str] = None
        self._repair_dropped: list[NflbPose] = []
        # L2 (default OFF): see near_stop_merge_headings (called by the demo after arrival_scan_headings).
        self.near_stop_merge_enabled = bool(near_stop_merge_enabled)
        self.last_near_stop_merge: Optional[dict] = None
        # L3 (default OFF): the min-latency order (optimize_min_latency_order call sites of plan_tour) adds
        # turn_cost_s_per_rad * (depart turn + arrive turn) to every leg of its objective (turn_leg_extras);
        # budget / PREFIX estimates stay distance-only. Validated only when enabled.
        self.turn_aware_leg_cost_enabled = bool(turn_aware_leg_cost_enabled)
        self.turn_cost_s_per_rad = turn_cost_s_per_rad
        if self.turn_aware_leg_cost_enabled:
            tc_val = float(self.turn_cost_s_per_rad)
            if not math.isfinite(tc_val) or tc_val <= 0.0:
                raise ValueError("turn_cost_s_per_rad must be finite and > 0.0 when turn_aware_leg_cost_enabled")
            self.turn_cost_s_per_rad = tc_val
        self.supports_w_speed = True

        # Directional per-normal-bin seen memory: exact (kx, ky, face_bin) tuples.
        # Keep primary `_last_cam_obs` 100% isolated from `_last_clean_cam_obs` so F2 NEVER
        # alters primary `seen_face_bins` or its 5-deg / 0.08 m dedup cadence.
        self.seen_face_bins: set[tuple[int, int, int]] = set()
        self.clean_seen_face_bins: set[tuple[int, int, int]] = set()
        self._last_cam_obs: Optional[tuple[float, float, float, object]] = None
        self._last_clean_cam_obs: Optional[tuple[float, float, float, object]] = None

        # Cached boundary extraction for current map snapshots (separate slots for raw & scene grids)
        self._boundary_cache_key = None
        self._boundary_cache = None
        self._boundary_cache_slots: dict = {}

        # Active persistent tour state
        self.tour: list[NflbPose] = []
        self.active_tier: int = 1
        self.plan_free_cells: int = 0
        self.plan_occ_cells: int = 0
        self._raw_growth_streak: int = 0
        self.plan_unseen_patch_keys: set[tuple[int, int, int]] = set()
        self.plan_base_keys: set[tuple[int, int, int]] = set()
        self.plan_base_patch_count: int = 0
        self.plan_seen_new_keys: set[tuple[int, int, int]] = set()
        self.last_full_plan_t: Optional[float] = None
        self.insert_count: int = 0
        self.last_insert_added: int = 0
        self.last_tour_est_s: float = 0.0
        self.last_head_cost_s: float = 0.0
        self.last_budget_s: Optional[float] = None
        self.last_remaining_time_s: Optional[float] = None
        self.last_best_effort: bool = False
        self.last_pose_is_tail: bool = False
        self.last_prefix_len: int = 0
        self.last_tail_len: int = 0
        self.last_universe_counts: dict[str, int] = {
            "compact": 0, "interior_long": 0, "shadow": 0, "wall": 0, "total": 0,
        }
        self._force_replan: bool = False
        self.failed_poses: list[tuple[float, float]] = []
        self.visited_poses: list[tuple[float, float]] = []
        self.replan_count: int = 0
        self.last_replan_reason: Optional[str] = None
        self._empty_plan_cache: Optional[tuple[tuple, Optional[float]]] = None
        self._t2_refill_exhausted_key: Optional[tuple] = None
        self._t1_recovery_exhausted_key: Optional[tuple] = None

    @staticmethod
    def _post_4452097_state_defaults() -> dict:
        """OFF values of every attribute added after 4452097 (Item C, L1, L2, L3), fresh mutables per call."""
        return dict(
            latency_order_deterministic_enabled=False,
            latency_order_units_per_ms=LATENCY_ORDER_UNITS_PER_MS_DEFAULT,
            latency_order_safety_wall_ms=LATENCY_ORDER_SAFETY_WALL_MS_DEFAULT,
            last_latency_order_stats=[],
            replan_continuity_enabled=False,
            repair_count=0,
            last_repair=None,
            last_repair_fallback=None,
            _repair_dropped=[],
            near_stop_merge_enabled=False,
            last_near_stop_merge=None,
            turn_aware_leg_cost_enabled=False,
            turn_cost_s_per_rad=TURN_COST_S_PER_RAD_DEFAULT,
        )

    def __setstate__(self, state: dict) -> None:
        """Unpickle / deepcopy. A planner saved by an older revision (e.g. the T4 Item C capture of 4452097)
        lacks the newer attributes: they are restored with their OFF defaults, so plan_tour / next_pose run
        exactly as that revision did instead of raising AttributeError. Saved values always win."""
        merged = self._post_4452097_state_defaults()
        merged.update(state)
        self.__dict__.update(merged)

    def _latency_order_kw(self, nominal_ms: float, site: str) -> dict:
        """Keyword arguments for one optimize_min_latency_order call site.

        OFF (default): exactly the pre-existing `max_wall_ms=nominal_ms` (host wall-clock deadline).
        ON: deterministic work budget round(nominal_ms * units_per_ms) + safety ceiling; the call's
        stats dict is appended to `last_latency_order_stats` (reset by every plan_tour).
        """
        if not bool(getattr(self, "latency_order_deterministic_enabled", False)):
            return {"max_wall_ms": nominal_ms}
        st: dict = {"site": str(site), "nominal_ms": float(nominal_ms)}
        if not isinstance(getattr(self, "last_latency_order_stats", None), list):
            self.last_latency_order_stats = []
        self.last_latency_order_stats.append(st)
        return {
            "max_wall_ms": nominal_ms,
            "work_budget": latency_order_work_budgets(self.latency_order_units_per_ms, (nominal_ms,))[float(nominal_ms)],
            "safety_wall_ms": float(self.latency_order_safety_wall_ms),
            "stats": st,
        }

    def _tier2_tail_reserve(self, prefix_len: int) -> int:
        """Reserved Tier-2 wall slots in TAIL shared identically by plan_tour, cheapest_insert, and next_pose."""
        rem_slots = max(0, int(self.max_poses) - int(prefix_len))
        if rem_slots <= 0:
            return 0
        return max(1, rem_slots // 4)

    def _extract_boundary_faces(
        self,
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        robot_xy: Optional[Sequence[float]] = None,
        map_key=None,
        raised_z_min: Optional[np.ndarray] = None,
        scene_grid: Optional[np.ndarray] = None,
    ) -> dict:
        """Extract BOTH occupied->free AND unknown(-1)->free boundary cells with Tier 1/2 labels."""
        g = np.asarray(grid)
        res = float(resolution)
        orig_t = tuple(round(float(v), 4) for v in np.asarray(origin, dtype=np.float64)[:3])
        occ_cnt = int(np.count_nonzero(g >= 65))
        free_cnt = int(np.count_nonzero((g >= 0) & (g < 25)))
        raised_occl = None
        raised_sig = (0, 0)
        if self.promote_recessed_walls:
            z_occl_max = max(CAM_Z_M, float(self.obs_marker_z_max_m)) + 0.05
            if raised_z_min is not None:
                rz_arr = np.asarray(raised_z_min, dtype=np.float64)
                if rz_arr.shape == g.shape[:2]:
                    raised_occl = np.isfinite(rz_arr) & (rz_arr <= z_occl_max)
                    r_idx = np.flatnonzero(raised_occl)
                    raised_sig = (int(r_idx.size), int(r_idx.sum()) if r_idx.size else 0)
            elif scene_grid is not None and scene_grid is not grid:
                sg_arr = np.asarray(scene_grid)
                if sg_arr.shape == g.shape[:2]:
                    raised_occl = (sg_arr >= 65) & (g < 65)
                    r_idx = np.flatnonzero(raised_occl)
                    raised_sig = (int(r_idx.size), int(r_idx.sum()) if r_idx.size else 0)
        occ_max = float(self.near_nav_occ_max_m)
        unk_max = float(self.near_nav_unk_max_m)
        ck = (
            map_key,
            g.shape,
            round(res, 5),
            orig_t,
            occ_cnt,
            free_cnt,
            bool(self.patch_weighting_enabled),
            round(occ_max, 4),
            round(unk_max, 4),
            bool(self.recessed_pocket_promote_enabled),
            round(float(self.recessed_pocket_dn_thresh_m), 4),
            bool(self.promote_recessed_walls),
            raised_sig,
        )
        cached_slot = self._boundary_cache_slots.get(ck)
        if cached_slot is not None:
            return cached_slot
        if self._boundary_cache is not None and self._boundary_cache_key == ck:
            return self._boundary_cache

        empty = dict(
            all_patches=[],
            rep_xy=np.empty((0, 2), dtype=np.float64),
            rep_norm=np.empty((0, 2), dtype=np.float64),
            rep_kx=np.empty(0, dtype=np.int32),
            rep_ky=np.empty(0, dtype=np.int32),
            rep_fbin=np.empty(0, dtype=np.int32),
            free_cnt=free_cnt,
            occ_cnt=occ_cnt,
        )
        free_mask = _reachable_free_mask(g, res, origin, robot_xy)
        if not np.any(free_mask):
            self._boundary_cache_key = ck
            self._boundary_cache = empty
            return empty

        h, w = g.shape[:2]
        clr_free = _bordered_clearance_m(free_mask, res)
        nav_core = clr_free >= 0.26
        dist_to_nav = None
        if np.any(nav_core):
            if robot_xy is not None:
                r_a, c_a = _world_to_rc(np.array([[float(robot_xy[0]), float(robot_xy[1])]]), res, origin)
                rr = max(0, min(h - 1, int(r_a[0])))
                cc = max(0, min(w - 1, int(c_a[0])))
                if not nav_core[rr, cc]:
                    nr_a, nc_a = np.nonzero(nav_core)
                    k = int(np.argmin((nr_a - rr) ** 2 + (nc_a - cc) ** 2))
                    rr, cc = int(nr_a[k]), int(nc_a[k])
                nlab, _ = ndimage.label(nav_core)
                nav_comp = nlab == nlab[rr, cc]
            else:
                nlab, _ = ndimage.label(nav_core)
                cnts = np.bincount(nlab.ravel())
                cnts[0] = 0
                nav_comp = nlab == int(np.argmax(cnts))
            dist_to_nav = ndimage.distance_transform_edt(~nav_comp) * res
            active_free = free_mask & (dist_to_nav <= occ_max)
        else:
            active_free = free_mask

        # Trap (1): include BOTH occupied (>= 65) AND unknown (-1) cells bordering active_free!
        # v11a.12.7 split (W3 290-trial study): widen near_nav for occupied walls (occ_max=0.85 m)
        # while keeping unknown (-1) crack frontiers strictly at unk_max (0.55 m) to avoid crack-shadow bloat.
        non_free = ~free_mask
        split_near_nav = dist_to_nav is not None and abs(occ_max - unk_max) > 1e-9
        active_free_unk = (free_mask & (dist_to_nav <= unk_max)) if split_near_nav else active_free
        if split_near_nav:
            b_occ_m = (g >= 65) & ndimage.binary_dilation(active_free, structure=_CROSS4)
            b_unk_m = (g < 0) & ndimage.binary_dilation(active_free_unk, structure=_CROSS4)
            boundary = non_free & (b_occ_m | b_unk_m)
        else:
            boundary = non_free & ndimage.binary_dilation(active_free, structure=_CROSS4)
        if not np.any(boundary):
            self._boundary_cache_key = ck
            self._boundary_cache = empty
            return empty

        # Filter tiny isolated interior islands (< min_host_span_m or < min_host_cells, e.g. desk legs)
        comp_labels, _ = ndimage.label(non_free, structure=_BOX8)
        border_labels = set(np.unique(comp_labels[0, :]).tolist())
        border_labels.update(np.unique(comp_labels[-1, :]).tolist())
        border_labels.update(np.unique(comp_labels[:, 0]).tolist())
        border_labels.update(np.unique(comp_labels[:, -1]).tolist())
        border_labels.discard(0)
        ext_mask = np.isin(comp_labels, list(border_labels)) if border_labels else np.zeros((h, w), dtype=bool)

        keep_island = ext_mask.copy()
        compact_island = np.zeros((h, w), dtype=bool)
        slices_nf = ndimage.find_objects(comp_labels)
        for cid, sl in enumerate(slices_nf, start=1):
            if sl is None or cid in border_labels:
                continue
            r_sl, c_sl = sl
            span_m = max(r_sl.stop - r_sl.start, c_sl.stop - c_sl.start) * res
            if span_m + 1e-9 >= self.min_host_span_m:
                sub = comp_labels[sl] == cid
                if int(np.count_nonzero(sub)) >= self.min_host_cells:
                    keep_island[sl] |= sub
                    if span_m <= 2.20 + 1e-9:
                        compact_island[sl] |= sub

        boundary &= keep_island
        b_rows, b_cols = np.nonzero(boundary)
        if not len(b_rows):
            self._boundary_cache_key = ck
            self._boundary_cache = empty
            return empty

        # Local free-space fraction AT the boundary cell (flat outer wall < 0.53;
        # protruding columns / wall-adjacent boxes >= 0.53 and/or inset from perimeter).
        win = max(5, int(round(1.15 / max(res, 1e-3))))
        if win % 2 == 0:
            win += 1
        free_frac = ndimage.uniform_filter(free_mask.astype(np.float32), size=win, mode="constant", cval=0.0)

        # Smooth outward normals pointing into free_mask via Gaussian gradient, with 1-px thin-panel fallback
        smooth_free = ndimage.gaussian_filter(free_mask.astype(np.float64), sigma=1.4)
        gy, gx = np.gradient(smooth_free)
        g_nc = gx[b_rows, b_cols]
        g_nr = gy[b_rows, b_cols]
        g_mag = np.hypot(g_nc, g_nr)
        valid_n = g_mag >= 0.06

        b_xy = cells_to_world(b_rows, b_cols, res, origin)
        b_ext = ext_mask[b_rows, b_cols]
        b_unk = g[b_rows, b_cols] < 0
        b_occ = g[b_rows, b_cols] >= 65

        rows_parts, cols_parts, xy_parts = [], [], []
        nc_parts, nr_parts = [], []
        ext_parts, unk_parts, occ_parts = [], [], []
        if np.any(valid_n):
            rows_parts.append(b_rows[valid_n])
            cols_parts.append(b_cols[valid_n])
            xy_parts.append(b_xy[valid_n])
            nc_parts.append(g_nc[valid_n] / g_mag[valid_n])
            nr_parts.append(g_nr[valid_n] / g_mag[valid_n])
            ext_parts.append(b_ext[valid_n])
            unk_parts.append(b_unk[valid_n])
            occ_parts.append(b_occ[valid_n])

        # Thin 1-pixel panels (symmetric free space on both sides): emit each 4-adjacent free side
        if np.any(~valid_n):
            bad = ~valid_n
            br_b, bc_b, bxy_b = b_rows[bad], b_cols[bad], b_xy[bad]
            bext_b, bunk_b, bocc_b = b_ext[bad], b_unk[bad], b_occ[bad]
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr = br_b + dr
                cc = bc_b + dc
                ins = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                if not np.any(ins):
                    continue
                f_ok = np.zeros(len(br_b), dtype=bool)
                if split_near_nav:
                    f_occ = active_free[rr[ins], cc[ins]] & (~bunk_b[ins])
                    f_unk = active_free_unk[rr[ins], cc[ins]] & bunk_b[ins]
                    f_ok[ins] = f_occ | f_unk
                else:
                    f_ok[ins] = active_free[rr[ins], cc[ins]]
                if np.any(f_ok):
                    n_ok = int(np.count_nonzero(f_ok))
                    rows_parts.append(br_b[f_ok])
                    cols_parts.append(bc_b[f_ok])
                    xy_parts.append(bxy_b[f_ok])
                    nc_parts.append(np.full(n_ok, float(dc), dtype=np.float64))
                    nr_parts.append(np.full(n_ok, float(dr), dtype=np.float64))
                    ext_parts.append(bext_b[f_ok])
                    unk_parts.append(bunk_b[f_ok])
                    occ_parts.append(bocc_b[f_ok])

        if not rows_parts:
            self._boundary_cache_key = ck
            self._boundary_cache = empty
            return empty

        all_r = np.concatenate(rows_parts).astype(np.int32)
        all_c = np.concatenate(cols_parts).astype(np.int32)
        all_xy = np.concatenate(xy_parts, axis=0)
        all_nc = np.concatenate(nc_parts)
        all_nr = np.concatenate(nr_parts)
        all_ext = np.concatenate(ext_parts)
        all_unk = np.concatenate(unk_parts)
        all_occ = np.concatenate(occ_parts)

        # Snap raw boundary normals to the room's 4 dominant orthogonal axes
        # (eliminates 45-deg staircase corner ghosts on real SLAM maps while staying rotation-invariant).
        theta_grid = _estimate_room_orientation(all_nc, all_nr, all_occ)
        rel_ang = np.arctan2(all_nr, all_nc) - theta_grid
        dir4 = np.rint(rel_ang / (0.5 * math.pi)).astype(np.int32) % 4
        snap_ang = theta_grid + dir4 * (0.5 * math.pi)
        all_nc = np.cos(snap_ang)
        all_nr = np.sin(snap_ang)

        # Rotate grid normals (dc, dr) into map frame
        ang = float(origin[2]) if len(origin) >= 3 else 0.0
        ca, sa = math.cos(ang), math.sin(ang)
        nx = ca * all_nc - sa * all_nr
        ny = sa * all_nc + ca * all_nr
        n_mag = np.maximum(np.hypot(nx, ny), 1e-9)
        nx /= n_mag
        ny /= n_mag
        all_norm = np.column_stack([nx, ny])
        all_fbin = _quantize_normal_bin(nx, ny, self.face_bins)

        # Classify Tier 1 (interior/protrusions/wall-adjacent boxes/unknown shadows) vs
        # Tier 2 (flat outer perimeter walls) using ALL boundary cells BEFORE filtering seen!
        on_perim = _room_perimeter_wall_mask(
            active_free, all_r, all_c, all_nc, all_nr, theta_grid, res, margin_m=0.32,
        )
        cell_is_wall = (
            all_ext
            & all_occ
            & on_perim
            & (free_frac[all_r, all_c] < 0.53)
        )

        # Classify compact/freestanding hosts (occupied interior islands <= 2.2 m even when backed
        # by an unknown shadow, OR compact wall-attached protrusions <= 1.8 m) vs long runs/shadows.
        wall_grid = np.zeros((h, w), dtype=bool)
        wall_grid[all_r[cell_is_wall], all_c[cell_is_wall]] = True
        occ_non_wall = (g >= 65) & keep_island & (~ext_mask) & (~wall_grid)
        if np.any(occ_non_wall):
            olab, _ = ndimage.label(occ_non_wall, structure=_BOX8)
            for oid, osl in enumerate(ndimage.find_objects(olab), start=1):
                if osl is None:
                    continue
                or_sl, oc_sl = osl
                ospan = max(or_sl.stop - or_sl.start, oc_sl.stop - oc_sl.start) * res
                if ospan <= 2.20 + 1e-9:
                    compact_island[osl] |= (olab[osl] == oid)
        ext_protrusion = boundary & ext_mask & (g >= 65) & (~wall_grid)
        compact_protrusion = np.zeros((h, w), dtype=bool)
        if np.any(ext_protrusion):
            plab, _ = ndimage.label(ext_protrusion, structure=_BOX8)
            for pid, psl in enumerate(ndimage.find_objects(plab), start=1):
                if psl is None:
                    continue
                pr_sl, pc_sl = psl
                pspan = max(pr_sl.stop - pr_sl.start, pc_sl.stop - pc_sl.start) * res
                if pspan <= 1.80 + 1e-9:
                    compact_protrusion[psl] |= (plab[psl] == pid)
        cell_is_compact = all_occ & (~cell_is_wall) & (
            compact_island[all_r, all_c] | compact_protrusion[all_r, all_c]
        )

        # Build ~0.50 m room-aligned directional patches (bu, bv, dir4) ONCE per map snapshot
        # (fast vectorized bucketing, eliminates jagged SLAM corner duplicates, zero GT).
        ct_r, st_r = math.cos(theta_grid + ang), math.sin(theta_grid + ang)
        psize = max(0.15, float(self.patch_size_m))
        us = all_xy[:, 0] * ct_r + all_xy[:, 1] * st_r
        vs = -all_xy[:, 0] * st_r + all_xy[:, 1] * ct_r
        bu = np.floor(us / psize).astype(np.int32)
        bv = np.floor(vs / psize).astype(np.int32)

        kx = np.floor(all_xy[:, 0] / self.cell_size).astype(np.int32)
        ky = np.floor(all_xy[:, 1] / self.cell_size).astype(np.int32)

        min_raw_cells = max(1, int(round(0.14 / max(res, 1e-3))))
        # When recessed-wall extraction/promotion is active, never merge outer perimeter wall
        # cells with non-wall furniture sitting <0.50 m in front of them in the same 0.50 m bucket.
        sep_wall_bit = (
            (cell_is_wall.astype(np.int64) << 44)
            if (
                self.recessed_pocket_promote_enabled
                or self.promote_recessed_walls
                or occ_max > 0.55 + 1e-6
                or unk_max > 0.55 + 1e-6
            )
            else 0
        )
        p_key = (
            sep_wall_bit
            | ((bu.astype(np.int64) + 131072) << 24)
            | ((bv.astype(np.int64) + 131072) << 4)
            | all_fbin.astype(np.int64)
        )
        order_p = np.argsort(p_key, kind="mergesort")
        sorted_pk = p_key[order_p]
        split_pts = np.flatnonzero(np.diff(sorted_pk)) + 1
        starts = np.concatenate(([0], split_pts))
        ends = np.concatenate((split_pts, [len(order_p)]))

        all_patches: list[NflbPatch] = []
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            cnt = e_i - s_i
            if cnt < min_raw_cells:
                continue
            b_idxs = order_p[s_i:e_i]
            c_xy = np.mean(all_xy[b_idxs], axis=0)
            c_n = np.mean(all_norm[b_idxs], axis=0)
            cnm = float(np.hypot(c_n[0], c_n[1]))
            if cnm >= 1e-6:
                c_n = c_n / cnm
            else:
                fb_v = int(all_fbin[b_idxs[0]])
                ang_b = fb_v * (2.0 * math.pi / self.face_bins)
                c_n = np.array([math.cos(ang_b), math.sin(ang_b)], dtype=np.float64)
            # Verify point 0.12 m in front of the patch centroid is known-free (rejects concave corner ghosts)
            front_pt = np.array([[float(c_xy[0]) + 0.12 * float(c_n[0]),
                                  float(c_xy[1]) + 0.12 * float(c_n[1])]], dtype=np.float64)
            fr_f, fc_f = _world_to_rc(front_pt, res, origin)
            r_f, c_f = int(fr_f[0]), int(fc_f[0])
            if not (0 <= r_f < h and 0 <= c_f < w and bool(free_mask[r_f, c_f])):
                continue
            unk_flag = bool(np.any(all_unk[b_idxs]))
            mostly_unk = float(np.mean(all_unk[b_idxs])) >= 0.5
            wall_flag = (not unk_flag) and (float(np.mean(cell_is_wall[b_idxs])) >= 0.5)
            promoted_recessed = False
            if (wall_flag
                    and self.recessed_pocket_promote_enabled
                    and dist_to_nav is not None
                    and float(dist_to_nav[r_f, c_f]) > float(self.recessed_pocket_dn_thresh_m) + 1e-9):
                # v11a.12.7 (W3 290-trial PktComp): promote ONLY deep recessed wall pockets
                # (dist_to_nav > 0.50 m, e.g. r07 #89 behind bench) to T1 compact (wt=2.5).
                # Shallow pockets (<= 0.50 m) and open walls stay Tier-2 wall (wt=0.25).
                promoted_recessed = True
                wall_flag = False
            elif wall_flag and self.promote_recessed_walls:
                # Promote outer wall faces whose front is partly occluded by a non-wall occupied
                # object or camera-blocking raised obstacle within ~1.0 m along outward normal.
                nx_p, ny_p = float(c_n[0]), float(c_n[1])
                tx_p, ty_p = -ny_p, nx_p
                step_m = max(res, 0.04)
                s_vals = np.arange(0.18, 1.00 + 1e-6, step_m, dtype=np.float64)
                for lat in (-0.15, 0.0, 0.15):
                    sx0 = float(c_xy[0]) + 0.12 * nx_p + lat * tx_p
                    sy0 = float(c_xy[1]) + 0.12 * ny_p + lat * ty_p
                    sr0, sc0 = _world_to_rc(np.array([[sx0, sy0]], dtype=np.float64), res, origin)
                    r0_i, c0_i = int(sr0[0]), int(sc0[0])
                    if not (0 <= r0_i < h and 0 <= c0_i < w and bool(free_mask[r0_i, c0_i])):
                        continue
                    px = float(c_xy[0]) + nx_p * s_vals + lat * tx_p
                    py = float(c_xy[1]) + ny_p * s_vals + lat * ty_p
                    pr_p, pc_p = _world_to_rc(np.column_stack([px, py]), res, origin)
                    ins_p = (pr_p >= 0) & (pr_p < h) & (pc_p >= 0) & (pc_p < w)
                    if not np.any(ins_p):
                        continue
                    rr_p, cc_p = pr_p[ins_p], pc_p[ins_p]
                    occl_2d = (g[rr_p, cc_p] >= 65) & (~wall_grid[rr_p, cc_p])
                    occl_r = raised_occl[rr_p, cc_p] if raised_occl is not None else False
                    if bool(np.any(occl_2d | occl_r)):
                        promoted_recessed = True
                        wall_flag = False
                        break
            if mostly_unk:
                p_kind = "shadow"
                # Data-derived per-patch marker rates (49 cuts / 64 unfound markers, W4b audit):
                # shadow = 4.0 > compact = 2.5 > interior_long = 1.0 > wall = 0.25 (Tier 2).
                p_weight = 4.0 if self.patch_weighting_enabled else 1.0
            elif promoted_recessed:
                p_kind = "compact"
                p_weight = 2.5 if self.patch_weighting_enabled else 1.0
            elif wall_flag:
                p_kind = "wall"
                p_weight = 0.25 if self.patch_weighting_enabled else 1.0
            elif float(np.mean(cell_is_compact[b_idxs])) >= 0.5:
                p_kind = "compact"
                p_weight = 2.5 if self.patch_weighting_enabled else 1.0
            else:
                p_kind = "interior_long"
                p_weight = 1.0 if self.patch_weighting_enabled else 1.0
            fb_v = int(all_fbin[b_idxs[0]])
            keys_set = sorted({(int(kx[k]), int(ky[k])) for k in b_idxs.tolist()})
            all_patches.append(NflbPatch(
                xy=(float(c_xy[0]), float(c_xy[1])),
                normal=(float(c_n[0]), float(c_n[1])),
                face_bin=fb_v,
                tier=(2 if wall_flag else 1),
                cell_keys=tuple(keys_set),
                cell_count=int(cnt),
                is_unknown_edge=unk_flag,
                kind=p_kind,
                weight=float(p_weight),
            ))

        all_patches.sort(key=lambda p: (p.tier, round(p.xy[0], 3), round(p.xy[1], 3), p.face_bin))

        # Build deduplicated (kx, ky, fbin) representatives for fast observe_camera()
        packed = (
            ((kx.astype(np.int64) + 524288) << 24)
            | ((ky.astype(np.int64) + 524288) << 4)
            | all_fbin.astype(np.int64)
        )
        uniq_p, inv_p = np.unique(packed, return_inverse=True)
        n_rep = len(uniq_p)
        counts_rep = np.bincount(inv_p, minlength=n_rep).astype(np.float64)
        rep_x = np.bincount(inv_p, weights=all_xy[:, 0], minlength=n_rep) / counts_rep
        rep_y = np.bincount(inv_p, weights=all_xy[:, 1], minlength=n_rep) / counts_rep
        rep_nx = np.bincount(inv_p, weights=all_norm[:, 0], minlength=n_rep)
        rep_ny = np.bincount(inv_p, weights=all_norm[:, 1], minlength=n_rep)
        rep_nm = np.maximum(np.hypot(rep_nx, rep_ny), 1e-9)
        rep_xy = np.column_stack([rep_x, rep_y])
        rep_norm = np.column_stack([rep_nx / rep_nm, rep_ny / rep_nm])
        _, first_rep = np.unique(packed, return_index=True)
        rep_kx = kx[first_rep]
        rep_ky = ky[first_rep]
        rep_fbin = all_fbin[first_rep]

        res_dict = dict(
            all_patches=all_patches,
            rep_xy=rep_xy,
            rep_norm=rep_norm,
            rep_kx=rep_kx,
            rep_ky=rep_ky,
            rep_fbin=rep_fbin,
            free_cnt=free_cnt,
            occ_cnt=occ_cnt,
        )
        self._boundary_cache_key = ck
        self._boundary_cache = res_dict
        if len(self._boundary_cache_slots) >= 4:
            self._boundary_cache_slots.clear()
        self._boundary_cache_slots[ck] = res_dict
        return res_dict

    def observe_camera(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        scene_grid: Optional[np.ndarray] = None,
        raised_z_min: Optional[np.ndarray] = None,
        robot_xy: Optional[Sequence[float]] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        map_key=None,
        force: bool = False,
        w_speed_rad_s: Optional[float] = None,
    ) -> int:
        """Update directional `(kx, ky, normal_bin)` visibility from a camera pose."""
        cx, cy = float(cam_xy[0]), float(cam_xy[1])
        cyaw = float(cam_yaw)
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(cyaw)):
            return 0

        # Primary dedup: 100% independent of F2 / w_speed_rad_s so primary `seen_face_bins`
        # and the return value are bit-identical whether `verify_weak_seen_enabled` is ON or OFF.
        primary_skip = False
        if not force and self._last_cam_obs is not None:
            lx, ly, lyaw, lkey = self._last_cam_obs
            if (lkey == map_key
                    and math.hypot(cx - lx, cy - ly) < 0.08
                    and abs(wrap_angle(cyaw - lyaw)) < math.radians(5.0)):
                primary_skip = True
        allow_primary = not primary_skip
        if allow_primary:
            self._last_cam_obs = (cx, cy, cyaw, map_key)

        # Clean-seen upgrade requires POSITIVE, FINITE low angular rate (|w| <= 0.15 rad/s);
        # missing (None) or non-finite w_speed_rad_s NEVER certifies a clean view.
        is_still = (
            w_speed_rad_s is not None
            and math.isfinite(float(w_speed_rad_s))
            and abs(float(w_speed_rad_s)) <= 0.15
        )
        clean_skip = False
        if self.verify_weak_seen_enabled and is_still:
            if not force and self._last_clean_cam_obs is not None:
                clx, cly, clyaw, clkey = self._last_clean_cam_obs
                if (clkey == map_key
                        and math.hypot(cx - clx, cy - cly) < 0.08
                        and abs(wrap_angle(cyaw - clyaw)) < math.radians(5.0)):
                    clean_skip = True
        need_clean = bool(self.verify_weak_seen_enabled and is_still and not clean_skip)
        if need_clean:
            self._last_clean_cam_obs = (cx, cy, cyaw, map_key)

        if not allow_primary and not need_clean:
            return 0

        # Extract target boundary faces and evaluate camera LOS on the RAW SLAM grid
        # (z ~ 0.19 m, between the 0.25 m camera and 0.10-0.22 m markers). Using raised-augmented
        # scene_grid (z up to 1.0 m, dilated) for target extraction or 2D LOS both inflates fake
        # desk-top patches 6-7x AND falsely occludes underdesk/desk_panel patches under desk tops.
        # Keep scene_grid strictly for robot reachability, nav graph, and clearance.
        los_grid = grid
        raw_mk = map_key if (scene_grid is None or scene_grid is grid) else (map_key, "raw")
        b = self._extract_boundary_faces(
            grid, resolution, origin,
            robot_xy=(robot_xy if robot_xy is not None else (cx, cy)),
            map_key=raw_mk,
        )
        if not len(b["rep_xy"]):
            return 0

        pts = b["rep_xy"]
        nrm = b["rep_norm"]
        readable: Optional[np.ndarray] = None
        if allow_primary:
            if self.obs_vfov_envelope_enabled:
                readable = quad_readable_mask(
                    (cx, cy), cyaw, pts, nrm,
                    max_range_m=self.max_range_m,
                    min_range_m=self.obs_min_range_m,
                    max_incidence_deg=min(self.max_incidence_deg, self.obs_max_incidence_deg),
                    marker_size_m=self.marker_size_m,
                    min_edge_px=self.min_edge_px,
                    marker_z_min_m=self.obs_marker_z_min_m,
                    marker_z_max_m=self.obs_marker_z_max_m,
                    camera_k=camera_k,
                    width_px=width_px,
                    height_px=height_px,
                )
            else:
                readable = quad_readable_mask(
                    (cx, cy), cyaw, pts, nrm,
                    max_range_m=self.max_range_m,
                    max_incidence_deg=self.max_incidence_deg,
                    marker_size_m=self.marker_size_m,
                    min_edge_px=self.min_edge_px,
                    camera_k=camera_k,
                    width_px=width_px,
                    height_px=height_px,
                )

        clean_mask: Optional[np.ndarray] = None
        if need_clean:
            clean_mask = quad_readable_mask(
                (cx, cy), cyaw, pts, nrm,
                max_range_m=min(self.max_range_m, 3.2),
                min_range_m=max(self.obs_min_range_m, 0.65),
                max_incidence_deg=min(45.0, self.obs_max_incidence_deg),
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                marker_z_min_m=self.obs_marker_z_min_m if self.obs_vfov_envelope_enabled else None,
                marker_z_max_m=self.obs_marker_z_max_m if self.obs_vfov_envelope_enabled else None,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
                margin_px=96.0,
            )

        if allow_primary and need_clean:
            cand_idx = np.flatnonzero(readable | clean_mask)
        elif allow_primary:
            cand_idx = np.flatnonzero(readable)
        else:
            cand_idx = np.flatnonzero(clean_mask)
        if not len(cand_idx):
            return 0

        kx_arr = b["rep_kx"]
        ky_arr = b["rep_ky"]
        fb_arr = b["rep_fbin"]
        unseen_idx = [
            int(i) for i in cand_idx
            if (
                (allow_primary and bool(readable[i]) and (int(kx_arr[i]), int(ky_arr[i]), int(fb_arr[i])) not in self.seen_face_bins)
                or (clean_mask is not None and bool(clean_mask[i]) and (int(kx_arr[i]), int(ky_arr[i]), int(fb_arr[i])) not in self.clean_seen_face_bins)
            )
        ]
        if not unseen_idx:
            return 0

        u_arr = np.asarray(unseen_idx, dtype=np.int32)
        p0 = np.broadcast_to(np.array([[cx, cy]], dtype=np.float64), (len(u_arr), 2))
        los_ok = _batch_los_clear(
            los_grid, resolution, origin, p0, pts[u_arr],
            target_normals=nrm[u_arr],
            stop_short_m=max(float(resolution) * 2.0, 0.10),
            raised_z_min=raised_z_min,
            cam_z_m=0.2435,
            target_z_m=0.30,
        )
        added = 0
        clean_added = 0
        for i in u_arr[los_ok].tolist():
            key = (int(kx_arr[i]), int(ky_arr[i]), int(fb_arr[i]))
            if allow_primary and bool(readable[i]) and key not in self.seen_face_bins:
                self.seen_face_bins.add(key)
                added += 1
            if clean_mask is not None and bool(clean_mask[i]) and key not in self.clean_seen_face_bins:
                self.clean_seen_face_bins.add(key)
                clean_added += 1
        if added or clean_added:
            self._empty_plan_cache = None
            self._t2_refill_exhausted_key = None
            self._t1_recovery_exhausted_key = None
        return added

    def is_cell_seen(self, kx: int, ky: int, face_bin: int) -> bool:
        return (int(kx), int(ky), int(face_bin)) in self.seen_face_bins

    def is_patch_seen(self, patch: NflbPatch) -> bool:
        if not patch.cell_keys:
            return True
        fb = int(patch.face_bin)
        seen_n = sum(1 for kx, ky in patch.cell_keys if (kx, ky, fb) in self.seen_face_bins)
        return (2 * seen_n) >= len(patch.cell_keys)

    def is_patch_clean_seen(self, patch: NflbPatch) -> bool:
        if not patch.cell_keys:
            return True
        fb = int(patch.face_bin)
        seen_n = sum(1 for kx, ky in patch.cell_keys if (kx, ky, fb) in self.clean_seen_face_bins)
        return (2 * seen_n) >= len(patch.cell_keys)

    def _is_pose_done(self, pose: NflbPose) -> bool:
        if not pose.target_patches:
            return False
        if bool(getattr(pose, "is_verify", False)):
            return all(self.is_patch_clean_seen(p) for p in pose.target_patches)
        return all(self.is_patch_seen(p) for p in pose.target_patches)

    def extract_unseen_patches(
        self,
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        robot_xy: Optional[Sequence[float]] = None,
        map_key=None,
        raised_z_min: Optional[np.ndarray] = None,
        scene_grid: Optional[np.ndarray] = None,
    ) -> list[NflbPatch]:
        """Extract all unseen ~0.5 m directional face patches (Tier 1 interior + Tier 2 walls)."""
        b = self._extract_boundary_faces(
            grid, resolution, origin, robot_xy=robot_xy, map_key=map_key,
            raised_z_min=raised_z_min, scene_grid=scene_grid,
        )
        all_patches: list[NflbPatch] = b["all_patches"]
        if not all_patches:
            return []
        return [p for p in all_patches if not self.is_patch_seen(p)]

    def _compute_coverage_masks(
        self,
        cands_xy: np.ndarray,
        cands_clr: np.ndarray,
        patches: Sequence[NflbPatch],
        los_grid: np.ndarray,
        resolution: float,
        origin,
        *,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        heartbeat: Optional[Callable[[], None]] = None,
    ) -> list[int]:
        """Per-candidate Python int bitmask of target patches readable from each pose.

        Enforces planning safety margins (`plan_incidence_deg = 56 deg`, `min_standoff_m = 0.68 m`,
        `CAM_BACK = 0.0596 m`, preferred clearance `>= 0.42 m`) first, relaxing per-patch to
        `(0.45 m, 60 deg)` or `>= min_view_clr_m` only when zero strict views exist.
        """
        n_c = len(cands_xy)
        m_p = len(patches)
        if n_c == 0 or m_p == 0:
            return [0] * n_c

        fx, fy, _cx_px, cy_px, _w_px, h_px = _camera_intrinsics(camera_k, width_px, height_px)
        max_r = float(self.max_range_m)
        cos_plan = math.cos(math.radians(float(self.plan_incidence_deg)))
        cos_max = math.cos(math.radians(float(self.max_incidence_deg)))
        min_e = float(self.min_edge_px)
        msize = float(self.marker_size_m)
        d_lo_strict = float(self.min_standoff_m)
        pref_clr = float(self.preferred_view_clr_m)

        if self.obs_vfov_envelope_enabled:
            tan_up = max(1e-6, (cy_px - FOV_MARGIN_PX) / fy)
            tan_dn = max(1e-6, (h_px - cy_px - FOV_MARGIN_PX) / fy)
            z_vfov_min = max(
                max(0.0, float(self.obs_marker_z_max_m) - CAM_Z_M) / tan_up,
                max(0.0, CAM_Z_M - float(self.obs_marker_z_min_m)) / tan_dn,
            )
            d_obs_cam = max(float(self.obs_min_range_m), z_vfov_min)
            d_obs_base = max(0.45, d_obs_cam - CAM_BACK_M)
            d_strict_obs = max(d_lo_strict, d_obs_base + 0.02)
            obs_inc_deg = min(float(self.max_incidence_deg), float(self.obs_max_incidence_deg))
            cos_obs_plan = math.cos(math.radians(min(float(self.plan_incidence_deg), max(20.0, obs_inc_deg - 2.0))))
            cos_obs_max = math.cos(math.radians(obs_inc_deg))
            # Prefer viewpoints where observe_camera() can mark SEEN (VFOV envelope + min_r + obs_inc),
            # falling back to tight-aisle legacy range/incidence only if zero observable viewpoints exist.
            pass_tiers = (
                (d_strict_obs, d_obs_cam, cos_obs_plan),
                (d_obs_base, d_obs_cam, cos_obs_max),
                (0.45, 0.25, cos_max),
            )
        else:
            pass_tiers = (
                (d_lo_strict, 0.25, cos_plan),
                (0.45, 0.25, cos_max),
            )

        masks = [0] * n_c
        for pj, p in enumerate(patches):
            if heartbeat is not None and pj > 0 and pj % 16 == 0:
                heartbeat()
            pt = np.array(p.xy, dtype=np.float64)
            nrm = np.array(p.normal, dtype=np.float64)
            dxy = cands_xy - pt[None, :]
            r_base = np.hypot(dxy[:, 0], dxy[:, 1])

            for d_lo, cam_r_min, cos_req in pass_tiers:
                cand = np.flatnonzero((r_base >= d_lo) & (r_base <= max_r + 0.10))
                if not len(cand):
                    continue
                look = pt[None, :] - cands_xy[cand]
                ln = np.hypot(look[:, 0], look[:, 1])
                fwd = look / np.maximum(ln[:, None], 1e-9)
                eyes_xy = cands_xy[cand] - CAM_BACK_M * fwd
                v_p2e = eyes_xy - pt[None, :]
                dist = np.hypot(v_p2e[:, 0], v_p2e[:, 1])
                cos_inc = (v_p2e @ nrm) / np.maximum(dist, 1e-9)
                proj_w = fx * msize * cos_inc / np.maximum(dist, 1e-6)
                proj_h = fy * msize / np.maximum(dist, 1e-6)
                ok = (dist >= cam_r_min) & (dist <= max_r) & (cos_inc >= cos_req) & (proj_w >= min_e) & (proj_h >= min_e)
                cand_ok = cand[ok]
                if not len(cand_ok):
                    continue
                eyes_ok = eyes_xy[ok]
                pt_rep = np.broadcast_to(pt[None, :], (len(cand_ok), 2))
                nrm_rep = np.broadcast_to(nrm[None, :], (len(cand_ok), 2))
                clear = _batch_los_clear(
                    los_grid, resolution, origin, eyes_ok, pt_rep,
                    target_normals=nrm_rep,
                    stop_short_m=max(float(resolution) * 2.0, 0.10),
                    raised_z_min=raised_z_min,
                    cam_z_m=0.2435,
                    target_z_m=0.30,
                )
                valid_v = cand_ok[clear]
                if len(valid_v):
                    pref = valid_v[cands_clr[valid_v] >= pref_clr]
                    chosen_pool = pref if len(pref) else valid_v
                    bit = 1 << pj
                    for ci in chosen_pool.tolist():
                        masks[ci] |= bit
                    break

        return masks

    def _greedy_set_cover(
        self,
        cands_xy: np.ndarray,
        cands_clr: np.ndarray,
        cands_d_anchor: np.ndarray,
        masks: list[int],
        patches: Sequence[NflbPatch],
        *,
        secondary_masks: Optional[list[int]] = None,
        half_fov_rad: float = math.radians(30.0),
        heartbeat: Optional[Callable[[], None]] = None,
    ) -> list[tuple[int, np.ndarray, float, list[NflbPatch], float]]:
        """Greedy set cover over all coverable target patches (NO min_gain cutoff)."""
        remaining = 0
        for m in masks:
            remaining |= m
        if remaining == 0:
            return []

        pref_clr = float(self.preferred_view_clr_m)
        use_weights = bool(self.patch_weighting_enabled)
        patch_w = [float(p.weight) for p in patches] if use_weights else None
        used = [False] * len(cands_xy)
        selected: list[tuple[int, np.ndarray, float, list[NflbPatch], float]] = []

        for step in range(self.max_poses):
            if remaining == 0:
                break
            if heartbeat is not None and step > 0 and step % 4 == 0:
                heartbeat()
            best_i = -1
            best_key = (-1.0, -1, -1, -1, -1e18) if use_weights else (-1, -1, -1, -1e18)
            for i, m in enumerate(masks):
                if used[i] or m == 0:
                    continue
                gain_mask = m & remaining
                if gain_mask == 0:
                    continue
                d_anc = float(cands_d_anchor[i])
                if not math.isfinite(d_anc):
                    continue
                cnt = gain_mask.bit_count()
                clr_ok = 1 if float(cands_clr[i]) >= pref_clr else 0
                sec_g = secondary_masks[i].bit_count() if secondary_masks is not None else 0
                if use_weights and patch_w is not None:
                    w_gain = 0.0
                    gm = gain_mask
                    while gm:
                        lsb = gm & -gm
                        w_gain += patch_w[lsb.bit_length() - 1]
                        gm ^= lsb
                    # Keep set cover minimal-cardinality (maximize patch count first so the full
                    # Open-TSP stays short and never fragments), breaking ties & near-ties by
                    # data-driven weighted gain so high-value shadow/compact faces win pose placement.
                    key = (cnt, round(w_gain, 4), clr_ok, sec_g, -d_anc)
                else:
                    key = (cnt, clr_ok, sec_g, -d_anc)
                if key > best_key:
                    best_key = key
                    best_i = i
            if best_i < 0:
                break
            used[best_i] = True
            newly = masks[best_i] & remaining
            remaining &= ~masks[best_i]
            assigned = [patches[j] for j in range(len(patches)) if (newly >> j) & 1]
            xy = cands_xy[best_i]
            half_patch = 0.5 * float(self.patch_size_m)
            if self.heading_set_cover_enabled:
                patch_spans = [
                    _patch_optical_span(p, xy, self.patch_size_m, self.marker_size_m)
                    for p in assigned
                ]
                start_yaw, _, _, _ = optimal_heading_set_cover(
                    patch_spans, float(half_fov_rad), arr_yaw_buf=math.radians(5.0),
                )
            else:
                padded_b: list[float] = []
                for p in assigned:
                    dx = float(p.xy[0]) - float(xy[0])
                    dy = float(p.xy[1]) - float(xy[1])
                    b = math.atan2(dy, dx)
                    pad = math.atan2(half_patch, max(0.35, math.hypot(dx, dy)))
                    padded_b.extend((wrap_angle(b - pad), b, wrap_angle(b + pad)))
                start_yaw, _, _ = compute_minimal_arc(padded_b, half_fov_rad, margin_rad=0.08)
            selected.append((best_i, xy.copy(), float(start_yaw), assigned, float(cands_clr[best_i])))

        return selected

    def plan_tour(
        self,
        grid: np.ndarray,
        resolution: float,
        origin,
        robot_xy: Sequence[float],
        *,
        scene_grid: Optional[np.ndarray] = None,
        raised_z_min: Optional[np.ndarray] = None,
        reach_clearance: float = 0.28,
        goal_filter_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        post_select_filter_fn: Optional[Callable[[list[NflbPose]], list[NflbPose]]] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        half_fov_rad: float = math.radians(30.0),
        map_key=None,
        heartbeat: Optional[Callable[[], None]] = None,
        reason: str = "plan",
        include_walls_tail: bool = False,
        now_s: Optional[float] = None,
        remaining_time_s: Optional[float] = None,
        keep_head: Optional[NflbPose] = None,
        head_leg_s: float = 0.0,
        robot_yaw: Optional[float] = None,
    ) -> list[NflbPose]:
        """Plan a 2-tier (Tier 1 interior -> Tier 2 walls) Set-Cover + 2-opt Open-TSP tour.

        Extracts target/unseen patches and evaluates low-z camera LOS strictly on the raw SLAM
        `grid` (z ~ 0.19 m, avoiding 6-7x raised desk-top patch inflation and false occlusion of
        underdesk/desk_panel patches). Uses `scene_grid` (raised-layer-augmented occupancy grid
        when provided) strictly for robot reachability, nav graph, and EDT/rectangle clearance.
        """
        same_grid = (scene_grid is None) or (scene_grid is grid)
        eff_grid = grid if same_grid else scene_grid
        raw_g = np.asarray(grid)
        raw_mk = map_key if same_grid else (map_key, "raw")
        # Extract target/unseen patches strictly from the RAW SLAM grid (never raised-augmented
        # scene_grid, which inflates fake desk/overhang faces 6-7x on the real stack).
        # Keep scene_grid (`eff_grid`) strictly for robot reachability, nav graph, and clearance.
        all_unseen = self.extract_unseen_patches(
            grid, resolution, origin, robot_xy=robot_xy, map_key=raw_mk,
            raised_z_min=raised_z_min, scene_grid=scene_grid,
        )
        raw_unseen = all_unseen
        # Count map-growth baseline and patch-growth universe strictly on the raw SLAM grid
        # (never raised-augmented scene_grid, whose depth cells churn/expire every ~30 s).
        self.plan_free_cells = int(np.count_nonzero((raw_g >= 0) & (raw_g < 25)))
        self.plan_occ_cells = int(np.count_nonzero(raw_g >= 65))
        self._raw_growth_streak = 0
        self.plan_unseen_patch_keys = self._patch_universe_keys(raw_unseen)
        self.plan_base_keys = set(self.plan_unseen_patch_keys)
        self.plan_base_patch_count = len(self.plan_base_keys)
        self.plan_seen_new_keys = set()
        if now_s is not None:
            self.last_full_plan_t = float(now_s)
        self.last_universe_counts = self._count_universe_composition(all_unseen)
        self.last_tour_est_s = 0.0
        self.last_head_cost_s = 0.0
        self.last_best_effort = False
        self.last_pose_is_tail = False
        self.last_prefix_len = 0
        self.last_tail_len = 0
        self.last_remaining_time_s = float(remaining_time_s) if remaining_time_s is not None else None
        eff_budget_s = (
            max(0.0, float(remaining_time_s) - float(self.budget_reserve_s))
            if (self.budget_aware and remaining_time_s is not None)
            else None
        )
        self.last_budget_s = eff_budget_s
        self._force_replan = False
        self.replan_count += 1
        self.last_replan_reason = str(reason)
        self.last_latency_order_stats = []

        kept_head_pose = replace(keep_head, is_tail=False) if keep_head is not None else None
        kept_head_cost = float(head_leg_s) if kept_head_pose is not None else 0.0

        def _finish_head_only() -> list[NflbPose]:
            if kept_head_pose is None:
                self.tour = []
                return []
            self.active_tier = int(kept_head_pose.tier)
            self.plan_base_keys = self._patch_universe_keys(
                raw_unseen if self.tier2_in_tail_enabled else [p for p in raw_unseen if p.tier == self.active_tier]
            )
            self.plan_base_patch_count = len(self.plan_base_keys)
            self.last_prefix_len = 1
            self.last_tail_len = 0
            self.last_best_effort = False
            self.last_pose_is_tail = False
            self.last_tour_est_s = float(kept_head_cost)
            self.tour = [kept_head_pose]
            return list(self.tour)

        weak_patches_all: list[NflbPatch] = []
        if self.verify_weak_seen_enabled:
            b_all_ws = self._extract_boundary_faces(
                grid, resolution, origin, robot_xy=robot_xy, map_key=raw_mk,
                raised_z_min=raised_z_min, scene_grid=scene_grid,
            )
            weak_patches_all = [
                p for p in b_all_ws.get("all_patches", [])
                if int(p.tier) == 1
                and str(getattr(p, "kind", "")) in ("compact", "shadow")
                and self.is_patch_seen(p)
                and (not self.is_patch_clean_seen(p))
            ]

        if not all_unseen and not weak_patches_all:
            return _finish_head_only()
        if self.budget_aware and remaining_time_s is not None and float(remaining_time_s) <= 1e-6:
            self.tour = []
            return []

        suffix_unseen = all_unseen
        suffix_weak = weak_patches_all
        if kept_head_pose is not None and kept_head_pose.target_patches:
            head_patch_keys = {self._patch_key(tp) for tp in kept_head_pose.target_patches}
            suffix_unseen = [p for p in all_unseen if self._patch_key(p) not in head_patch_keys]
            if bool(getattr(kept_head_pose, "is_verify", False)):
                suffix_weak = [p for p in weak_patches_all if self._patch_key(p) not in head_patch_keys]
            if not suffix_unseen and not suffix_weak:
                return _finish_head_only()

        free_mask = _reachable_free_mask(eff_grid, resolution, origin, robot_xy)
        if not np.any(free_mask):
            return _finish_head_only()

        clr_m = _bordered_clearance_m(free_mask, resolution)
        nav_step = max(1, int(round(0.15 / max(float(resolution), 1e-3))))
        nav_clr_req = min(float(reach_clearance), self.min_view_clr_m)
        graph, node_xy, node_clr, start_node, (rc_r, rc_c), _rri, _cci = _build_nav_graph(
            free_mask, clr_m, resolution, origin, robot_xy,
            nav_clr_m=nav_clr_req,
            nav_step=nav_step,
        )
        if graph is None or start_node < 0 or not len(node_xy):
            return _finish_head_only()
        max_snap_m = 1.5 * float(resolution) * float(nav_step)
        eff_nav_clr = min(nav_clr_req, float(np.min(node_clr)))
        start_node, robot_snap_offset_m = _snap_robot_to_nav_graph(
            robot_xy, node_xy, start_node, free_mask, clr_m, resolution, origin,
            max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
        )
        if start_node < 0:
            return _finish_head_only()
        kept_head_node = -1
        if kept_head_pose is not None:
            kept_head_node, _ = _snap_to_nav_graph(
                kept_head_pose.xy, node_xy, free_mask, clr_m, resolution, origin,
                max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
            )
            if kept_head_node < 0:
                kept_head_pose = None
                kept_head_cost = 0.0
                suffix_unseen = all_unseen

        # Candidate view poses on ~0.30 m lattice with continuous rectangle clearance >= min_view_clr_m
        view_stride = 2
        lat_mask = ((rc_r % view_stride == 0) & (rc_c % view_stride == 0)) & (node_clr >= self.min_view_clr_m - float(resolution))
        cand_node_ids = np.flatnonzero(lat_mask)
        if not len(cand_node_ids):
            cand_node_ids = np.flatnonzero(node_clr >= self.min_view_clr_m - float(resolution))
        if not len(cand_node_ids):
            return _finish_head_only()

        cands_xy = node_xy[cand_node_ids]
        cands_clr = node_clr[cand_node_ids].copy()
        # Refine clearance near the threshold using exact continuous occupied-cell rectangles
        near_bnd = np.flatnonzero(cands_clr < self.min_view_clr_m + 1.5 * float(resolution))
        if len(near_bnd):
            exact_d = continuous_min_rect_clearance_m(
                cands_xy[near_bnd], free_mask, resolution, origin,
                search_radius_m=self.min_view_clr_m + float(resolution),
            )
            cands_clr[near_bnd] = exact_d
        ok_rect = cands_clr >= self.min_view_clr_m - 1e-9
        cand_node_ids = cand_node_ids[ok_rect]
        cands_xy = cands_xy[ok_rect]
        cands_clr = cands_clr[ok_rect]
        if not len(cand_node_ids):
            return _finish_head_only()

        # Exclude poses near previously failed, already-visited, or kept-head NFLB poses
        keep = np.ones(len(cand_node_ids), dtype=bool)
        if self.failed_poses:
            f_arr = np.asarray(self.failed_poses, dtype=np.float64).reshape(-1, 2)
            d2 = np.min(
                (cands_xy[:, 0:1] - f_arr[None, :, 0]) ** 2 + (cands_xy[:, 1:2] - f_arr[None, :, 1]) ** 2,
                axis=1,
            )
            keep &= d2 >= 0.45 ** 2
        if self.visited_poses:
            v_arr = np.asarray(self.visited_poses, dtype=np.float64).reshape(-1, 2)
            d2v = np.min(
                (cands_xy[:, 0:1] - v_arr[None, :, 0]) ** 2 + (cands_xy[:, 1:2] - v_arr[None, :, 1]) ** 2,
                axis=1,
            )
            keep &= d2v >= 0.40 ** 2
        if kept_head_pose is not None:
            d2h = (cands_xy[:, 0] - kept_head_pose.xy[0]) ** 2 + (cands_xy[:, 1] - kept_head_pose.xy[1]) ** 2
            keep &= d2h >= 0.40 ** 2
        if goal_filter_fn is not None and np.any(keep):
            gf = np.asarray(goal_filter_fn(cands_xy[keep]), dtype=bool)
            if len(gf) == int(np.count_nonzero(keep)):
                keep[np.flatnonzero(keep)] = gf

        cand_node_ids = cand_node_ids[keep]
        cands_xy = node_xy[cand_node_ids]
        cands_clr = node_clr[cand_node_ids]
        if not len(cand_node_ids):
            return _finish_head_only()

        dijkstra_cache: dict[int, np.ndarray] = {}

        def dists_from(node: int) -> np.ndarray:
            if node not in dijkstra_cache:
                dijkstra_cache[node] = dijkstra(graph, directed=False, indices=node)
            return dijkstra_cache[node]

        tier1 = [p for p in suffix_unseen if p.tier == 1]
        tier2 = [p for p in suffix_unseen if p.tier == 2]

        masks_t1 = (
            self._compute_coverage_masks(
                cands_xy, cands_clr, tier1, grid, resolution, origin,
                raised_z_min=raised_z_min,
                camera_k=camera_k, width_px=width_px, height_px=height_px, heartbeat=heartbeat,
            )
            if tier1 else [0] * len(cands_xy)
        )
        masks_t2 = (
            self._compute_coverage_masks(
                cands_xy, cands_clr, tier2, grid, resolution, origin,
                raised_z_min=raised_z_min,
                camera_k=camera_k, width_px=width_px, height_px=height_px, heartbeat=heartbeat,
            )
            if tier2 else [0] * len(cands_xy)
        )

        def _order_phase(
            selected_items,
            anchor_node: int,
            anchor_xy: tuple[float, float],
            tier_id: int,
            phase_budget_s: Optional[float] = None,
        ) -> tuple[list[NflbPose], list[NflbPose], int, int, float]:
            if not selected_items:
                return [], [], anchor_node, anchor_node, 0.0
            sel_nodes = [int(cand_node_ids[it[0]]) for it in selected_items]
            sel_xys = [(float(it[1][0]), float(it[1][1])) for it in selected_items]
            k = len(sel_nodes)
            d_start_all = dists_from(anchor_node)
            r_off = robot_snap_offset_m if (anchor_node == start_node and kept_head_pose is None) else 0.0
            sd = np.array(
                [
                    (float(d_start_all[nd]) + r_off) if math.isfinite(d_start_all[nd]) else 1e6
                    for nd in sel_nodes
                ],
                dtype=np.float64,
            )
            pd = np.zeros((k, k), dtype=np.float64)
            for i_s, nd_i in enumerate(sel_nodes):
                if heartbeat is not None and i_s > 0 and i_s % 4 == 0:
                    heartbeat()
                di = dists_from(nd_i)
                for j_s, nd_j in enumerate(sel_nodes):
                    v = float(di[nd_j])
                    pd[i_s, j_s] = v if math.isfinite(v) else 1e6
            pose_weights = np.array([sum(float(p.weight) for p in it[3]) for it in selected_items], dtype=np.float64)
            pose_counts = np.array([len(it[3]) for it in selected_items], dtype=np.int32)
            turn_kw: dict = {}
            if self.turn_aware_leg_cost_enabled:
                # L3: anchor yaw = last planned stop / kept head / robot, whichever the anchor is.
                if tour and tuple(tour[-1].xy) == tuple(anchor_xy):
                    a_yaw = float(tour[-1].yaw)
                elif kept_head_pose is not None and tuple(kept_head_pose.xy) == tuple(anchor_xy):
                    a_yaw = float(kept_head_pose.yaw)
                elif anchor_node == start_node and kept_head_pose is None:
                    a_yaw = robot_yaw
                else:
                    a_yaw = None
                st_x, pr_x = turn_leg_extras(
                    sel_xys, [float(it[2]) for it in selected_items], anchor_xy, a_yaw, self.turn_cost_s_per_rad,
                )
                turn_kw = {"start_extra_s": st_x, "pair_extra_s": np.asarray(pr_x, dtype=np.float64)}
            pose_drop_tiers: list[int] = []
            pose_has_compact: list[bool] = []
            for it in selected_items:
                assigned_p = it[3]
                has_compact = any(getattr(p, "kind", "") == "compact" for p in assigned_p)
                has_shadow = any(getattr(p, "kind", "") == "shadow" for p in assigned_p)
                all_wall = bool(assigned_p) and all(getattr(p, "kind", "") == "wall" for p in assigned_p)
                pose_has_compact.append(has_compact)
                # No hard-tier deletion of multi-patch interior_long: only 1-patch wall/long scraps
                # drop to tail first; all multi-patch + shadow + compact compete by empirical weight/cost.
                if all_wall or (not has_shadow and not has_compact and len(assigned_p) <= 1):
                    pose_drop_tiers.append(0)
                else:
                    pose_drop_tiers.append(1)

            def _phase_est(seq: Sequence[int]) -> float:
                if not seq:
                    return 0.0
                return (self.stop_fixed_s + self.travel_s_per_m * float(sd[seq[0]])) + sum(
                    self.stop_fixed_s + self.travel_s_per_m * float(pd[a, b])
                    for a, b in zip(seq, seq[1:])
                )

            def _cheapest_pos(u: int, seq: Sequence[int]) -> tuple[int, float]:
                if not seq:
                    return 0, float(sd[u])
                best_pos = 0
                best_det = max(0.0, float(sd[u]) + float(pd[u, seq[0]]) - float(sd[seq[0]]))
                for pos in range(1, len(seq)):
                    det = max(0.0, float(pd[seq[pos - 1], u]) + float(pd[u, seq[pos]]) - float(pd[seq[pos - 1], seq[pos]]))
                    if det + 1e-6 < best_det:
                        best_det = det
                        best_pos = pos
                end_det = float(pd[seq[-1], u])
                if end_det + 1e-6 < best_det:
                    best_det = end_det
                    best_pos = len(seq)
                return best_pos, best_det

            def _min_seg_dist_m(u: int, seq: Sequence[int]) -> float:
                ux, uy = sel_xys[u]
                pts = [anchor_xy] + [sel_xys[v] for v in seq]
                best_d = float("inf")
                for idx_e in range(len(pts) - 1):
                    ax, ay = pts[idx_e]
                    bx, by = pts[idx_e + 1]
                    vx, vy = bx - ax, by - ay
                    v2 = vx * vx + vy * vy
                    if v2 <= 1e-12:
                        d = math.hypot(ux - ax, uy - ay)
                    else:
                        t_p = max(0.0, min(1.0, ((ux - ax) * vx + (uy - ay) * vy) / v2))
                        d = math.hypot(ux - (ax + t_p * vx), uy - (ay + t_p * vy))
                    if d < best_d:
                        best_d = d
                return best_d

            if phase_budget_s is not None:
                # Pack maximum affordable yield on minimum-duration Open-TSP first,
                # run on-path inclusion & unused-budget refill, then apply min-latency
                # ordering once to the final packed PREFIX within phase_budget_s.
                prefix_order, prefix_est = select_budget_open_tsp(
                    sd, pd, pose_weights, pose_counts, phase_budget_s,
                    stop_fixed_s=self.stop_fixed_s,
                    travel_s_per_m=self.travel_s_per_m,
                    pose_drop_tiers=pose_drop_tiers,
                    pose_has_compact=pose_has_compact,
                    latency_order_enabled=False,
                    heartbeat=heartbeat,
                )
                # On-path inclusion rule: any stop with geodesic travel detour <= 6 s or within 1.0 m
                # of the prefix path enters the PREFIX at its cheapest position. May only ADD stops
                # or demote strictly lower-or-equal-yield, lower value-per-cost prefix stop(s) to TAIL
                # (NEVER demotes a higher-yield prefix stop for a lower-yield near-path stop).
                if prefix_order and len(prefix_order) < k:
                    in_pref = set(prefix_order)
                    on_path_cands: list[tuple[float, float, float, int]] = []
                    for u in range(k):
                        if u in in_pref:
                            continue
                        if self.stop_fixed_s + self.travel_s_per_m * float(sd[u]) > float(phase_budget_s) + 1e-6:
                            continue
                        _, det_m = _cheapest_pos(u, prefix_order)
                        travel_det_s = self.travel_s_per_m * det_m
                        min_node_d = min([float(sd[u])] + [float(pd[u, v]) for v in prefix_order])
                        min_path_d = min(min_node_d, _min_seg_dist_m(u, prefix_order))
                        if travel_det_s <= 6.0 + 1e-6 or (min_path_d <= 1.0 + 1e-6 and det_m <= 2.0 + 1e-6):
                            on_path_cands.append((min_path_d, det_m, -float(pose_weights[u]), u))
                    on_path_cands.sort()
                    pinned_on_path: set[int] = set()
                    for _min_path_d, _, _, u in on_path_cands:
                        if u in prefix_order:
                            continue
                        bpos, det_m = _cheapest_pos(u, prefix_order)
                        delta_s = self.stop_fixed_s + self.travel_s_per_m * det_m
                        if prefix_est + delta_s <= float(phase_budget_s) + 1e-6:
                            prefix_order.insert(bpos, u)
                            prefix_est = _phase_est(prefix_order)
                            pinned_on_path.add(u)
                        else:
                            orig_w = sum(float(pose_weights[x]) for x in prefix_order)
                            trial = prefix_order[:bpos] + [u] + prefix_order[bpos:]
                            t_est = _phase_est(trial)
                            u_vpc = float(pose_weights[u]) / max(delta_s, 1.0)
                            while t_est > float(phase_budget_s) + 1e-6 and len(trial) > 1:
                                worst_idx = -1
                                worst_key = (float("inf"), float("inf"))
                                for idx_d, nd_d in enumerate(trial):
                                    if nd_d == u or nd_d in pinned_on_path:
                                        continue
                                    # NEVER demote a higher-yield prefix stop for a lower-yield near-path stop
                                    if float(pose_weights[nd_d]) > float(pose_weights[u]) + 1e-6:
                                        continue
                                    # Protect tight 2-pose compact boundary from being displaced by lower-weight long stop
                                    if (len(prefix_order) <= 2 and pose_has_compact[nd_d]
                                            and not pose_has_compact[u]
                                            and float(pose_weights[nd_d]) > float(pose_weights[u])):
                                        continue
                                    without = trial[:idx_d] + trial[idx_d + 1:]
                                    saved_s = max(t_est - _phase_est(without), 0.5)
                                    v_vpc = float(pose_weights[nd_d]) / saved_s
                                    if v_vpc > u_vpc + 1e-6:
                                        continue
                                    k_d = (v_vpc, float(pose_weights[nd_d]))
                                    if k_d < worst_key:
                                        worst_key = k_d
                                        worst_idx = idx_d
                                if worst_idx < 0:
                                    break
                                trial.pop(worst_idx)
                                t_est = _phase_est(trial)
                            trial_w = sum(float(pose_weights[x]) for x in trial)
                            if t_est <= float(phase_budget_s) + 1e-6 and u in trial and trial_w >= orig_w - 1e-6:
                                prefix_order = trial
                                prefix_est = t_est
                                pinned_on_path.add(u)

                # Unused prefix budget refill: greedily pull best value-per-cost TAIL stops into
                # PREFIX at their cheapest position while budget slack remains, then re-run pure
                # geodesic 2-opt so inserted stops never introduce path zigzags.
                if prefix_order and len(prefix_order) < k:
                    in_pref = set(prefix_order)
                    added_any = False
                    while len(in_pref) < k:
                        best_add = None
                        for u in range(k):
                            if u in in_pref:
                                continue
                            bpos, det_m = _cheapest_pos(u, prefix_order)
                            delta_s = self.stop_fixed_s + self.travel_s_per_m * det_m
                            if prefix_est + delta_s <= float(phase_budget_s) + 1e-6:
                                key_add = (float(pose_weights[u]) / max(delta_s, 1.0), float(pose_weights[u]), -delta_s)
                                if best_add is None or key_add > best_add[0]:
                                    best_add = (key_add, u, bpos)
                        if best_add is None:
                            break
                        _, u_add, bpos_add = best_add
                        prefix_order.insert(bpos_add, u_add)
                        prefix_est = _phase_est(prefix_order)
                        in_pref.add(u_add)
                        added_any = True
                    if added_any and len(prefix_order) >= 3:
                        sub_idx = list(prefix_order)
                        sub_sd = sd[sub_idx]
                        sub_pd = pd[np.ix_(sub_idx, sub_idx)]
                        reord_loc = solve_open_tsp_2opt(sub_sd, sub_pd, heartbeat=heartbeat)
                        reord = [sub_idx[r] for r in reord_loc]
                        reord_est = _phase_est(reord)
                        if reord_est <= float(phase_budget_s) + 1e-6 and reord_est < prefix_est - 1e-6:
                            prefix_order = reord
                            prefix_est = reord_est

                if self.latency_order_enabled and len(prefix_order) >= 2:
                    prefix_order, prefix_est = optimize_min_latency_order(
                        prefix_order, sd, pd, pose_weights,
                        stop_fixed_s=self.stop_fixed_s,
                        travel_s_per_m=self.travel_s_per_m,
                        budget_s=float(phase_budget_s),
                        heartbeat=heartbeat,
                        **self._latency_order_kw(8.0 if self.latency_first_orienteering else 25.0, "prefix"),
                        **turn_kw,
                    )

                # Build TAIL from ALL remaining poses (budget reorders PREFIX vs TAIL; never deletes!)
                pref_set = set(prefix_order)
                tail_rem = [i for i in range(k) if i not in pref_set]
                tail_order: list[int] = []
                if tail_rem:
                    if prefix_order:
                        cur = prefix_order[-1]
                    else:
                        # No affordable stop fits in prefix: start tail with best value-per-cost stop
                        first = max(
                            tail_rem,
                            key=lambda x: (
                                float(pose_weights[x]) / max(self.stop_fixed_s + self.travel_s_per_m * float(sd[x]), 1.0),
                                -(self.stop_fixed_s + self.travel_s_per_m * float(sd[x])),
                                float(pose_weights[x]),
                            ),
                        )
                        tail_order.append(first)
                        tail_rem.remove(first)
                        cur = first
                    while tail_rem:
                        nxt = min(tail_rem, key=lambda x: (float(pd[cur, x]), -float(pose_weights[x])))
                        tail_order.append(nxt)
                        tail_rem.remove(nxt)
                        cur = nxt

                if self.latency_first_orienteering and int(tier_id) == 1 and k >= 2 and float(phase_budget_s) > 1e-6:
                    # W3 O2: Run min-latency ordering UNCONSTRAINED (budget_s=None) from both
                    # Open-TSP and deterministic greedy yield-rate seeds (bounded <= 25 ms total),
                    # slice (PREFIX, TAIL) at phase_budget_s, and pick argmax J(pi).
                    bud_f = float(phase_budget_s)
                    alpha_lfo = float(self.lfo_alpha)

                    def _slice_and_score(full_seq: list[int]) -> tuple[float, list[int], list[int], float]:
                        p_out: list[int] = []
                        t_out: list[int] = []
                        t_acc = 0.0
                        score = 0.0
                        p_est = 0.0
                        in_p = True
                        prev_i = -1
                        for u in full_seq:
                            d_leg = float(sd[u]) if prev_i < 0 else float(pd[prev_i, u])
                            leg = self.stop_fixed_s + self.travel_s_per_m * d_leg
                            if in_p and math.isfinite(leg) and (t_acc + leg <= bud_f + 1e-6):
                                t_acc += leg
                                p_out.append(u)
                                p_est = t_acc
                                disc = max(0.10, 1.0 - alpha_lfo * (t_acc / bud_f))
                                score += float(pose_weights[u]) * disc
                                prev_i = u
                            else:
                                in_p = False
                                t_out.append(u)
                        return score, p_out, t_out, p_est

                    cands_seq: list[list[int]] = [list(prefix_order) + list(tail_order)]
                    full_tsp = solve_open_tsp_2opt(sd, pd, heartbeat=heartbeat)
                    lat_b, _ = optimize_min_latency_order(
                        full_tsp, sd, pd, pose_weights,
                        stop_fixed_s=self.stop_fixed_s,
                        travel_s_per_m=self.travel_s_per_m,
                        budget_s=None,
                        heartbeat=heartbeat,
                        **self._latency_order_kw(12.5, "lfo_tsp"),
                        **turn_kw,
                    )
                    cands_seq.append(lat_b)

                    rem_g = set(range(k))
                    g_seed: list[int] = []
                    cur_g = -1
                    while rem_g:
                        def _g_key(u: int) -> tuple[float, float, float, int]:
                            d_u = float(sd[u]) if cur_g < 0 else float(pd[cur_g, u])
                            leg_u = self.stop_fixed_s + self.travel_s_per_m * d_u
                            if math.isfinite(leg_u) and leg_u > 0.0:
                                return (float(pose_weights[u]) / max(leg_u, 1.0), float(pose_weights[u]), -leg_u, -u)
                            return (0.0, float(pose_weights[u]), -float("inf"), -u)

                        nxt_g = max(rem_g, key=_g_key)
                        g_seed.append(nxt_g)
                        rem_g.remove(nxt_g)
                        cur_g = nxt_g
                    lat_c, _ = optimize_min_latency_order(
                        g_seed, sd, pd, pose_weights,
                        stop_fixed_s=self.stop_fixed_s,
                        travel_s_per_m=self.travel_s_per_m,
                        budget_s=None,
                        heartbeat=heartbeat,
                        **self._latency_order_kw(12.5, "lfo_greedy"),
                        **turn_kw,
                    )
                    cands_seq.append(lat_c)

                    best_s, best_p, best_t, best_e = _slice_and_score(cands_seq[0])
                    for seq_c in cands_seq[1:]:
                        sc, po, to, pe = _slice_and_score(seq_c)
                        if sc > best_s + 1e-6:
                            best_s, best_p, best_t, best_e = sc, po, to, pe
                    prefix_order, tail_order, prefix_est = best_p, best_t, best_e
            else:
                prefix_order = solve_open_tsp_2opt(sd, pd, heartbeat=heartbeat)
                prefix_est = _phase_est(prefix_order)
                if self.latency_order_enabled and int(tier_id) == 1 and len(prefix_order) >= 2:
                    prefix_order, prefix_est = optimize_min_latency_order(
                        prefix_order, sd, pd, pose_weights,
                        stop_fixed_s=self.stop_fixed_s,
                        travel_s_per_m=self.travel_s_per_m,
                        budget_s=None,
                        heartbeat=heartbeat,
                        **self._latency_order_kw(25.0, "unbudgeted"),
                        **turn_kw,
                    )
                tail_order = []

            def _build_pose_list(seq: Sequence[int], tail_flag: bool) -> list[NflbPose]:
                res_list: list[NflbPose] = []
                for idx_o in seq:
                    _ci, xy_arr, yaw, assigned, p_clr = selected_items[idx_o]
                    res_list.append(NflbPose(
                        xy=(float(xy_arr[0]), float(xy_arr[1])),
                        yaw=float(yaw),
                        tier=int(tier_id),
                        target_patches=tuple(assigned),
                        patch_count=len(assigned),
                        path_m=float(sd[idx_o]),
                        map_clr_m=float(p_clr),
                        weighted_yield=float(pose_weights[idx_o]),
                        is_tail=bool(tail_flag),
                    ))
                return res_list

            prefix_poses = _build_pose_list(prefix_order, False)
            tail_poses = _build_pose_list(tail_order, True)
            last_pref_node = sel_nodes[prefix_order[-1]] if prefix_order else anchor_node
            all_order = prefix_order + tail_order
            last_all_node = sel_nodes[all_order[-1]] if all_order else anchor_node
            return prefix_poses, tail_poses, last_pref_node, last_all_node, float(prefix_est)

        tour: list[NflbPose] = []
        chosen_tier = int(kept_head_pose.tier) if kept_head_pose is not None else 1
        if kept_head_pose is not None:
            cur_anchor = int(kept_head_node)
            cur_anchor_xy = kept_head_pose.xy
            suffix_budget_s = (
                max(0.0, float(eff_budget_s) - kept_head_cost)
                if eff_budget_s is not None
                else None
            )
        else:
            cur_anchor = start_node
            cur_anchor_xy = (float(robot_xy[0]), float(robot_xy[1]))
            suffix_budget_s = eff_budget_s
        t2_covered_by_t1 = 0
        prefix_est_s = kept_head_cost
        has_t1_tail = False

        # Tier 1: Interior obstacle faces FIRST (PREFIX + TAIL, never dropping candidate stops)
        d_anchor_cands = dists_from(cur_anchor)[cand_node_ids]
        sel_t1 = self._greedy_set_cover(
            cands_xy, cands_clr, d_anchor_cands, masks_t1, tier1,
            secondary_masks=masks_t2 if tier2 else None,
            half_fov_rad=half_fov_rad, heartbeat=heartbeat,
        )
        if sel_t1:
            t1_pref, t1_tail, _last_t1_p, cur_anchor, t1_est_s = _order_phase(
                sel_t1, cur_anchor, cur_anchor_xy, tier_id=1, phase_budget_s=suffix_budget_s,
            )
            tour.extend(t1_pref)
            tour.extend(t1_tail)
            prefix_est_s += t1_est_s
            has_t1_tail = bool(t1_tail)
            if tour:
                cur_anchor_xy = tour[-1].xy
            chosen_tier = 1
            for it in sel_t1:
                t2_covered_by_t1 |= masks_t2[it[0]]

        # Tier 1.5 (W3 F2 verify_weak_seen_enabled): Queue weak-seen interior compact/shadow faces
        # (seen only via oblique/far/edge/spinning pass) strictly AFTER Tier-1 and BEFORE Tier-2 walls.
        # Keeps tier=1 with is_verify=True so tier in (1, 2) invariants & Tier-2 wall checks stay intact.
        if self.verify_weak_seen_enabled and suffix_weak:
            orig_pi, orig_mr = self.plan_incidence_deg, self.max_range_m
            try:
                self.plan_incidence_deg = min(orig_pi, 40.0)
                self.max_range_m = min(orig_mr, 2.8)
                masks_ws = self._compute_coverage_masks(
                    cands_xy, cands_clr, suffix_weak, grid, resolution, origin,
                    raised_z_min=raised_z_min, camera_k=camera_k,
                    width_px=width_px, height_px=height_px, heartbeat=heartbeat,
                )
            finally:
                self.plan_incidence_deg, self.max_range_m = orig_pi, orig_mr
            d_anchor_ws = dists_from(cur_anchor)[cand_node_ids]
            sel_ws = self._greedy_set_cover(
                cands_xy, cands_clr, d_anchor_ws, masks_ws, suffix_weak,
                half_fov_rad=half_fov_rad, heartbeat=heartbeat,
            )
            if sel_ws:
                ws_pref, ws_tail, _last_ws_p, cur_anchor, _ws_est = _order_phase(
                    sel_ws, cur_anchor, cur_anchor_xy, tier_id=1, phase_budget_s=None,
                )
                tour.extend(replace(p, is_tail=True, is_verify=True) for p in (ws_pref + ws_tail))
                has_t1_tail = True
                if tour:
                    cur_anchor_xy = tour[-1].xy
                if not sel_t1 and kept_head_pose is None:
                    chosen_tier = 1

        # Tier 2: Outer perimeter walls
        # - Legacy (tier2_in_tail_enabled=False): only when Tier 1 is empty or include_walls_tail=True.
        # - v11a.9 (tier2_in_tail_enabled=True): Tier-2 patches are NEVER permanently excluded and
        #   ALWAYS go in the TAIL (is_tail=True); Stage 3 promotes affordable Tier-2 stops cleanly
        #   once Tier-1 PREFIX finishes and no affordable Tier-1 stop remains.
        rem_t2_budget = (
            max(0.0, float(eff_budget_s) - prefix_est_s)
            if (eff_budget_s is not None and not has_t1_tail)
            else None
        )
        allow_t2 = bool(tier2 and (self.tier2_in_tail_enabled or not sel_t1 or include_walls_tail))
        if allow_t2:
            # Under tier2_in_tail_enabled, never subtract t2_covered_by_t1: a Tier-1 stop using T3
            # heading set cover only scans its assigned Tier-1 target_patches and may never face
            # a wall behind it. If a Tier-1 stop does observe a wall, observe_camera() marks it
            # SEEN and Stage 1 skips the completed Tier-2 tail pose automatically.
            rem_t2_masks = masks_t2 if self.tier2_in_tail_enabled else [m & (~t2_covered_by_t1) for m in masks_t2]
            d_anchor_t2 = dists_from(cur_anchor)[cand_node_ids]
            sel_t2 = self._greedy_set_cover(
                cands_xy, cands_clr, d_anchor_t2, rem_t2_masks, tier2,
                half_fov_rad=half_fov_rad, heartbeat=heartbeat,
            )
            if sel_t2:
                if self.tier2_in_tail_enabled:
                    t2_pref, t2_tail, _last_t2_p, cur_anchor, _t2_est_s = _order_phase(
                        sel_t2, cur_anchor, cur_anchor_xy, tier_id=2, phase_budget_s=None,
                    )
                    tour.extend(replace(p, is_tail=True) for p in (t2_pref + t2_tail))
                else:
                    t2_bud = None if (has_t1_tail and sel_t1) else rem_t2_budget
                    t2_pref, t2_tail, _last_t2_p, cur_anchor, t2_est_s = _order_phase(
                        sel_t2, cur_anchor, cur_anchor_xy, tier_id=2, phase_budget_s=t2_bud,
                    )
                    if has_t1_tail and (sel_t1 or bool(tour)):
                        # Keep PREFIX strictly contiguous at front: walls appended after Tier 1 tail are tail stops
                        tour.extend(replace(p, is_tail=True) for p in (t2_pref + t2_tail))
                    else:
                        tour.extend(t2_pref)
                        tour.extend(t2_tail)
                        prefix_est_s += t2_est_s
                if not sel_t1 and kept_head_pose is None:
                    chosen_tier = 2

        if post_select_filter_fn is not None and tour:
            tour = list(post_select_filter_fn(tour))

        if kept_head_pose is not None:
            tour = [kept_head_pose] + tour

        if len(tour) > self.max_poses:
            if self.tier2_in_tail_enabled:
                # Never truncate PREFIX; when Tier-2 wall poses exist in TAIL, honor shared
                # R = _tier2_tail_reserve(len(prefix)) so at least min(n_walls, R) wall stops survive.
                # Keep unseen Tier-1 strictly ahead of Tier-1.5 weak-seen verification stops.
                t1_pref_c = [p for p in tour if not p.is_tail]
                t1_tail_c = (
                    [p for p in tour if p.is_tail and int(p.tier) == 1 and not bool(getattr(p, "is_verify", False))]
                    + [p for p in tour if p.is_tail and bool(getattr(p, "is_verify", False))]
                )
                t2_tail_c = [p for p in tour if p.is_tail and int(p.tier) != 1 and not bool(getattr(p, "is_verify", False))]
                rem_slots = max(0, self.max_poses - len(t1_pref_c))
                r_reserve = self._tier2_tail_reserve(len(t1_pref_c))
                if t2_tail_c and rem_slots > 0 and (len(t1_tail_c) + len(t2_tail_c)) > rem_slots:
                    t2_keep = min(len(t2_tail_c), max(r_reserve, rem_slots - len(t1_tail_c)))
                    t1_keep = max(0, rem_slots - t2_keep)
                    tour = (t1_pref_c + t1_tail_c[:t1_keep] + t2_tail_c[:t2_keep])[:self.max_poses]
                else:
                    tour = (t1_pref_c + t1_tail_c + t2_tail_c)[:self.max_poses]
            else:
                tour = tour[:self.max_poses]
        self._t2_refill_exhausted_key = None
        self._t1_recovery_exhausted_key = None

        self.last_prefix_len = sum(1 for p in tour if not p.is_tail)
        self.last_tail_len = len(tour) - self.last_prefix_len
        if tour and tour[0].is_tail:
            # Prefix was empty (no affordable stop inside eff_budget_s) while mission time remains:
            # enter explicit logged best-effort tail continuation (never preempts an affordable stop).
            self.last_best_effort = True
            self.last_pose_is_tail = True
            self.last_replan_reason = "best_effort"
            d_m = float(tour[0].path_m)
            total_est_s = (
                float(self.stop_fixed_s + self.travel_s_per_m * d_m)
                if (math.isfinite(d_m) and d_m < 1e5)
                else float("inf")
            )
            head_cost_s = total_est_s
        else:
            self.last_best_effort = False
            self.last_pose_is_tail = False
            total_est_s = float(prefix_est_s)
            if tour:
                if kept_head_pose is not None and tour[0] is kept_head_pose and kept_head_cost > 0.0:
                    head_cost_s = float(kept_head_cost)
                else:
                    d0 = float(tour[0].path_m)
                    head_cost_s = (
                        float(self.stop_fixed_s + self.travel_s_per_m * d0)
                        if (math.isfinite(d0) and d0 < 1e5)
                        else float("inf")
                    )
            else:
                head_cost_s = 0.0

        self.active_tier = int(chosen_tier)
        self.plan_base_keys = self._patch_universe_keys(
            raw_unseen if self.tier2_in_tail_enabled else [p for p in raw_unseen if p.tier == self.active_tier]
        )
        self.plan_base_patch_count = len(self.plan_base_keys)
        self.last_tour_est_s = float(total_est_s)
        self.last_head_cost_s = float(head_cost_s)
        self.tour = tour
        return list(tour)

    @staticmethod
    def _count_universe_composition(patches: Sequence[NflbPatch]) -> dict[str, int]:
        counts = {"compact": 0, "interior_long": 0, "shadow": 0, "wall": 0, "total": 0}
        for p in patches:
            k = str(getattr(p, "kind", "interior_long"))
            if k in counts:
                counts[k] += 1
            else:
                counts["interior_long"] += 1
            counts["total"] += 1
        return counts

    def _patch_key(self, p: NflbPatch) -> tuple[int, int, int]:
        step = max(0.25, float(self.patch_size_m))
        return (int(round(float(p.xy[0]) / step)), int(round(float(p.xy[1]) / step)), int(p.face_bin))

    @staticmethod
    def _patch_cells_sig(p: NflbPatch) -> tuple:
        """Exact identity of a patch for the L1 repair: its face bin and its cell list (never a rounded key, which
        merges different patches of one 0.5 m bin)."""
        return (int(p.face_bin), tuple((int(kx), int(ky)) for kx, ky in p.cell_keys))

    def _l1_arrival_completes(
        self,
        stop: NflbPose,
        next_xy: Optional[Sequence[float]],
        patches: Sequence[NflbPatch],
        faces: dict,
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        half_fov_rad: float = math.radians(30.0),
        map_key=None,
    ) -> list[bool]:
        """L1 repair check (read-only): for each patch (a target of `stop`), does it meet `is_patch_seen` once the
        robot arrives at `stop` with its planned yaw and scans the ACTUAL arrival headings the demo queues there
        (`arrival_scan_headings` on the raw grid, `next_xy` = the following stop)? A cell counts only if
        `_l1_view_certain` certifies that observe_camera marks its boundary face seen from the arrival yaw or from
        one of those headings. `faces` is the observe-time `_extract_boundary_faces` output (`rep_xy`, `rep_norm`,
        `rep_key`, `rep_at`; cells missing there can never be marked seen)."""
        if not patches:
            return []
        rep_at = faces["rep_at"]
        need_l: list[tuple[list[int], int]] = []
        for tp in patches:
            fb = int(tp.face_bin)
            keys = [(int(kx), int(ky), fb) for kx, ky in tp.cell_keys]
            req_n = (len(keys) + 1) // 2 - sum(1 for k in keys if k in self.seen_face_bins)    # is_patch_seen
            need_l.append(([rep_at[k] for k in keys if k not in self.seen_face_bins and k in rep_at], req_n))
        cols = sorted({i for idx, req_n in need_l if req_n > 0 for i in idx})
        got: set[int] = set()
        if cols:
            headings = [float(stop.yaw)] + [
                float(h) for h in self.arrival_scan_headings(
                    stop, stop.xy, float(stop.yaw), half_fov_rad,
                    grid=grid, resolution=resolution, origin=origin, scene_grid=None,
                    raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
                    map_key=map_key, next_xy=next_xy,
                )
            ]
            for h_v in headings:
                if math.isfinite(h_v):
                    got |= self._l1_view_certain(
                        stop.xy, h_v, faces, [i for i in cols if i not in got], grid, resolution, origin,
                        raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
                    )
        out: list[bool] = []
        for idx, req_n in need_l:
            if req_n <= 0:
                out.append(True)
                continue
            out.append(sum(1 for i in idx if i in got) >= req_n)
        return out

    def _l1_view_certain(
        self,
        base_xy: Sequence[float],
        heading: float,
        faces: dict,
        targets: Sequence[int],
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
    ) -> set[int]:
        """L1 repair check, one camera view (read-only): the `targets` (rows of `faces`) that observe_camera adds
        to `seen_face_bins` from the camera of a robot at `base_xy` facing `heading`, whatever the observation
        state is by the time the robot gets there.

        `_batch_los_clear` samples every ray of a batch with the step count of the batch's LONGEST ray, so one ray
        can be blocked in one batch and clear in another. observe_camera's batch is every boundary face of the
        view that the primary gates pass (VFOV envelope) and is not yet in `seen_face_bins`, plus, on a still
        frame (`verify_weak_seen_enabled`), the clean-view faces not yet in `clean_seen_face_bins`. That batch is
        built here from the same full face set and the current seen sets, with the same gates. Faces seen before
        the robot arrives only leave it, so the real batch is a subset holding the target ray and its longest ray
        is one of the rays here at least as long as the target's. A target counts only if it is readable and its
        LOS is clear for EVERY such longest ray (each step count is run through `_batch_los_clear` itself, the
        target rays with the longest ray of that step count): it then gets seen on this view in any frame, and on
        the current state the decision equals observe_camera's own batch."""
        keys = faces["rep_key"]
        tgt0 = [int(i) for i in targets if keys[int(i)] not in self.seen_face_bins]
        if not tgt0:
            return set()
        pts = np.asarray(faces["rep_xy"], dtype=np.float64)
        nrm = np.asarray(faces["rep_norm"], dtype=np.float64)
        cx, cy = _camera_xy_for_yaw((float(base_xy[0]), float(base_xy[1])), float(heading))
        readable, batch = self._l1_view_batch(
            (cx, cy), float(heading), faces, camera_k=camera_k, width_px=width_px, height_px=height_px)
        tgt = [i for i in tgt0 if bool(readable[i])]
        if not tgt:
            return set()
        res = float(resolution)
        stop_short = max(res * 2.0, 0.10)                        # observe_camera's LOS arguments
        ss = max(stop_short, res * 1.5)                          # `_batch_los_clear`'s effective stop-short
        b_arr = np.asarray(batch, dtype=np.int64)
        end = pts[b_arr] + ss * nrm[b_arr]
        dist = dict(zip(batch, np.hypot(end[:, 0] - cx, end[:, 1] - cy).tolist()))
        longest: dict[int, int] = {}                             # step count -> its longest ray in the batch
        for i, d in dist.items():
            s = max(3, int(math.ceil(d / max(res * 0.75, 1e-3))))
            if s not in longest or d > dist[longest[s]]:
                longest[s] = i
        ok = {i: True for i in tgt}
        for s in sorted(longest):
            j = longest[s]
            rows = [i for i in tgt if ok[i] and i != j and dist[i] <= dist[j]]
            if j in ok and ok[j]:
                rows.append(j)
            if not rows:
                continue
            if rows[-1] != j:
                rows.append(j)                                   # the batch's longest ray fixes its step count
            p0 = np.broadcast_to(np.array([[cx, cy]], dtype=np.float64), (len(rows), 2))
            clear = _batch_los_clear(
                grid, resolution, origin, p0, pts[rows],
                target_normals=nrm[rows],
                stop_short_m=stop_short,
                raised_z_min=raised_z_min,
                cam_z_m=0.2435,
                target_z_m=0.30,
            )
            for i, c in zip(rows, clear.tolist()):
                if i in ok and not c:
                    ok[i] = False
        return {i for i in tgt if ok[i]}

    _L1_SIM_STATE = (
        "seen_face_bins", "clean_seen_face_bins", "_last_cam_obs", "_last_clean_cam_obs", "_empty_plan_cache",
        "_t1_recovery_exhausted_key", "_t2_refill_exhausted_key", "_boundary_cache", "_boundary_cache_key",
        "_boundary_cache_slots",
    )

    def _l1_tour_sees(
        self,
        patches: Sequence[NflbPatch],
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        robot_xy: Sequence[float],
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        half_fov_rad: float = math.radians(30.0),
        map_key=None,
    ) -> bool:
        """L1 repair, final check (read-only): run the repaired tour on an isolated copy of the observation state,
        stop by stop in tour order, as the robot will: arrive at the planned yaw, then scan the headings
        `arrival_scan_headings` returns ON THE STATE THAT ARRIVAL WILL SEE (earlier stops' views change a stop's
        unseen targets and so its headings), each view through observe_camera itself (still frame). True iff every
        patch in `patches` is then seen. Everything observe_camera / the boundary extraction write is swapped for
        a copy and restored, so the planner keeps no trace."""
        snap = {f: getattr(self, f) for f in self._L1_SIM_STATE}
        try:
            self.seen_face_bins = set(snap["seen_face_bins"])
            self.clean_seen_face_bins = set(snap["clean_seen_face_bins"])
            self._boundary_cache_slots = dict(snap["_boundary_cache_slots"])
            todo = [tp for tp in patches if not self.is_patch_seen(tp)]
            for j, stop in enumerate(self.tour):
                if not todo:
                    break
                nxt = self.tour[j + 1].xy if j + 1 < len(self.tour) else None
                views = [float(stop.yaw)] + [
                    float(h) for h in self.arrival_scan_headings(
                        stop, stop.xy, float(stop.yaw), half_fov_rad,
                        grid=grid, resolution=resolution, origin=origin, scene_grid=None,
                        raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
                        map_key=map_key, next_xy=nxt,
                    )
                ]
                for h_v in views:
                    if math.isfinite(h_v):
                        self.observe_camera(
                            _camera_xy_for_yaw((float(stop.xy[0]), float(stop.xy[1])), h_v), h_v,
                            grid, resolution, origin,
                            raised_z_min=raised_z_min, robot_xy=robot_xy,
                            camera_k=camera_k, width_px=width_px, height_px=height_px,
                            map_key=map_key, force=True, w_speed_rad_s=0.0,
                        )
                todo = [tp for tp in todo if not self.is_patch_seen(tp)]
            return not todo
        finally:
            for f, v in snap.items():
                setattr(self, f, v)

    def _l1_view_batch(
        self,
        cam_xy: Sequence[float],
        cam_yaw: float,
        faces: dict,
        *,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
    ) -> tuple[np.ndarray, list[int]]:
        """observe_camera's view from `cam_xy` / `cam_yaw` on the CURRENT seen state (read-only): the primary
        readable mask over all `faces` and the rows observe_camera passes to `_batch_los_clear`, in its order
        (primary gates and not in `seen_face_bins`, or the still-frame clean gates and not in
        `clean_seen_face_bins` when verify_weak_seen_enabled). Same gates and arguments as observe_camera."""
        keys = faces["rep_key"]
        pts = np.asarray(faces["rep_xy"], dtype=np.float64)
        nrm = np.asarray(faces["rep_norm"], dtype=np.float64)
        cx, cy = float(cam_xy[0]), float(cam_xy[1])
        h_val = float(cam_yaw)
        if self.obs_vfov_envelope_enabled:                       # observe_camera's primary gates
            readable = quad_readable_mask(
                (cx, cy), h_val, pts, nrm,
                max_range_m=self.max_range_m,
                min_range_m=self.obs_min_range_m,
                max_incidence_deg=min(self.max_incidence_deg, self.obs_max_incidence_deg),
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                marker_z_min_m=self.obs_marker_z_min_m,
                marker_z_max_m=self.obs_marker_z_max_m,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
            )
        else:
            readable = quad_readable_mask(
                (cx, cy), h_val, pts, nrm,
                max_range_m=self.max_range_m,
                max_incidence_deg=self.max_incidence_deg,
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
            )
        clean_mask: Optional[np.ndarray] = None
        if self.verify_weak_seen_enabled:                        # observe_camera's still-frame clean gates
            clean_mask = quad_readable_mask(
                (cx, cy), h_val, pts, nrm,
                max_range_m=min(self.max_range_m, 3.2),
                min_range_m=max(self.obs_min_range_m, 0.65),
                max_incidence_deg=min(45.0, self.obs_max_incidence_deg),
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                marker_z_min_m=self.obs_marker_z_min_m if self.obs_vfov_envelope_enabled else None,
                marker_z_max_m=self.obs_marker_z_max_m if self.obs_vfov_envelope_enabled else None,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
                margin_px=96.0,
            )
        cand = np.flatnonzero(readable | clean_mask) if clean_mask is not None else np.flatnonzero(readable)
        batch = [
            int(i) for i in cand
            if (bool(readable[i]) and keys[int(i)] not in self.seen_face_bins)
            or (clean_mask is not None and bool(clean_mask[i]) and keys[int(i)] not in self.clean_seen_face_bins)
        ]
        return np.asarray(readable, dtype=bool), batch

    def _cheapest_insert_new_patches(
        self,
        eff_grid: np.ndarray,
        resolution: float,
        origin,
        robot_xy: Sequence[float],
        new_patches: Sequence[NflbPatch],
        *,
        los_grid: Optional[np.ndarray] = None,
        raised_z_min: Optional[np.ndarray] = None,
        reach_clearance: float = 0.28,
        goal_filter_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        post_select_filter_fn: Optional[Callable[[list[NflbPose]], list[NflbPose]]] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        half_fov_rad: float = math.radians(30.0),
        heartbeat: Optional[Callable[[], None]] = None,
        budget_s: Optional[float] = None,
        protect_head: bool = False,
        update_head_stats: bool = True,
        preserve_order: bool = False,
    ) -> int:
        """Cover newly appearing patches via cheapest insertion into `self.tour` without reordering existing poses.

        `preserve_order` (L1 repair only; default False == unchanged): insert-only. No PREFIX -> TAIL demotion of
        an existing pose and no max_poses eviction (the caller checks the cap), so every existing pose stays in
        the tour, in its relative order, with its PREFIX / TAIL flag."""
        if not new_patches or not self.tour:
            return 0
        if len(self.tour) >= self.max_poses and not (
            self.tier2_in_tail_enabled and any(p.is_tail for p in self.tour)
        ):
            return 0
        cam_los_grid = eff_grid if los_grid is None else los_grid
        tour_xy = np.array([p.xy for p in self.tour], dtype=np.float64)
        # 1. Drop new patches already covered by existing committed tour poses.
        # Under tier2_in_tail_enabled, check Tier-2 patches ONLY against existing Tier-2 poses
        # (matching plan_tour, because T3 Tier-1 stops never scan walls behind them).
        if self.tier2_in_tail_enabled:
            uncovered: list[NflbPatch] = []
            for grp_is_t2 in (False, True):
                grp_new = [p for p in new_patches if (int(p.tier) != 1) == grp_is_t2]
                if not grp_new:
                    continue
                grp_tour = [p for p in self.tour if (int(p.tier) != 1) == grp_is_t2]
                if not grp_tour:
                    uncovered.extend(grp_new)
                    continue
                g_xy = np.array([p.xy for p in grp_tour], dtype=np.float64)
                g_clr = np.array([max(float(p.map_clr_m), float(self.min_view_clr_m)) for p in grp_tour], dtype=np.float64)
                cov_g = self._compute_coverage_masks(
                    g_xy, g_clr, grp_new, cam_los_grid, resolution, origin,
                    raised_z_min=raised_z_min,
                    camera_k=camera_k, width_px=width_px, height_px=height_px, heartbeat=heartbeat,
                )
                cmask = 0
                for m_v in cov_g:
                    cmask |= m_v
                uncovered.extend(p for j, p in enumerate(grp_new) if not ((cmask >> j) & 1))
        else:
            tour_clr = np.array([max(float(p.map_clr_m), float(self.min_view_clr_m)) for p in self.tour], dtype=np.float64)
            cov_existing = self._compute_coverage_masks(
                tour_xy, tour_clr, new_patches, cam_los_grid, resolution, origin,
                raised_z_min=raised_z_min,
                camera_k=camera_k, width_px=width_px, height_px=height_px, heartbeat=heartbeat,
            )
            covered_mask = 0
            for m in cov_existing:
                covered_mask |= m
            uncovered = [p for j, p in enumerate(new_patches) if not ((covered_mask >> j) & 1)]
        if not uncovered:
            return 0

        # 2. Build safe candidate view poses for ONLY the uncovered new patches
        free_mask = _reachable_free_mask(eff_grid, resolution, origin, robot_xy)
        if not np.any(free_mask):
            return 0
        clr_m = _bordered_clearance_m(free_mask, resolution)
        nav_step = max(1, int(round(0.15 / max(float(resolution), 1e-3))))
        nav_clr_req = min(float(reach_clearance), self.min_view_clr_m)
        graph, node_xy, node_clr, start_node, (rc_r, rc_c), _rri, _cci = _build_nav_graph(
            free_mask, clr_m, resolution, origin, robot_xy,
            nav_clr_m=nav_clr_req,
            nav_step=nav_step,
        )
        if graph is None or start_node < 0 or not len(node_xy):
            return 0
        max_snap_m = 1.5 * float(resolution) * float(nav_step)
        eff_nav_clr = min(nav_clr_req, float(np.min(node_clr)))
        start_node, robot_snap_offset_m = _snap_robot_to_nav_graph(
            robot_xy, node_xy, start_node, free_mask, clr_m, resolution, origin,
            max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
        )
        if start_node < 0:
            return 0

        view_stride = 2
        lat_mask = ((rc_r % view_stride == 0) & (rc_c % view_stride == 0)) & (node_clr >= self.min_view_clr_m - float(resolution))
        cand_node_ids = np.flatnonzero(lat_mask)
        if not len(cand_node_ids):
            cand_node_ids = np.flatnonzero(node_clr >= self.min_view_clr_m - float(resolution))
        if not len(cand_node_ids):
            return 0

        cands_xy = node_xy[cand_node_ids]
        cands_clr = node_clr[cand_node_ids].copy()
        near_bnd = np.flatnonzero(cands_clr < self.min_view_clr_m + 1.5 * float(resolution))
        if len(near_bnd):
            cands_clr[near_bnd] = continuous_min_rect_clearance_m(
                cands_xy[near_bnd], free_mask, resolution, origin,
                search_radius_m=self.min_view_clr_m + float(resolution),
            )
        ok_rect = cands_clr >= self.min_view_clr_m - 1e-9
        cand_node_ids = cand_node_ids[ok_rect]
        cands_xy = cands_xy[ok_rect]
        cands_clr = cands_clr[ok_rect]
        if not len(cand_node_ids):
            return 0

        keep = np.ones(len(cand_node_ids), dtype=bool)
        if self.failed_poses:
            f_arr = np.asarray(self.failed_poses, dtype=np.float64).reshape(-1, 2)
            keep &= np.min((cands_xy[:, 0:1] - f_arr[None, :, 0]) ** 2 + (cands_xy[:, 1:2] - f_arr[None, :, 1]) ** 2, axis=1) >= 0.45 ** 2
        if self.visited_poses:
            v_arr = np.asarray(self.visited_poses, dtype=np.float64).reshape(-1, 2)
            keep &= np.min((cands_xy[:, 0:1] - v_arr[None, :, 0]) ** 2 + (cands_xy[:, 1:2] - v_arr[None, :, 1]) ** 2, axis=1) >= 0.40 ** 2
        # Avoid stacking micro-hops on top of existing committed poses
        keep &= np.min((cands_xy[:, 0:1] - tour_xy[None, :, 0]) ** 2 + (cands_xy[:, 1:2] - tour_xy[None, :, 1]) ** 2, axis=1) >= 0.45 ** 2
        if goal_filter_fn is not None and np.any(keep):
            gf = np.asarray(goal_filter_fn(cands_xy[keep]), dtype=bool)
            if len(gf) == int(np.count_nonzero(keep)):
                keep[np.flatnonzero(keep)] = gf
        cand_node_ids = cand_node_ids[keep]
        cands_xy = cands_xy[keep]
        cands_clr = cands_clr[keep]
        if not len(cand_node_ids):
            return 0

        d_start = dijkstra(graph, directed=False, indices=start_node)
        d_anchor = d_start[cand_node_ids]
        new_poses: list[tuple[NflbPose, int]] = []
        if self.tier2_in_tail_enabled:
            tier_groups = [
                (1, [p for p in uncovered if int(p.tier) == 1]),
                (2, [p for p in uncovered if int(p.tier) != 1]),
            ]
        else:
            tier_groups = [(int(self.active_tier), list(uncovered))]
        for grp_tier, grp_patches in tier_groups:
            if not grp_patches:
                continue
            masks_grp = self._compute_coverage_masks(
                cands_xy, cands_clr, grp_patches, cam_los_grid, resolution, origin,
                raised_z_min=raised_z_min,
                camera_k=camera_k, width_px=width_px, height_px=height_px, heartbeat=heartbeat,
            )
            sel_grp = self._greedy_set_cover(
                cands_xy, cands_clr, d_anchor, masks_grp, grp_patches,
                half_fov_rad=half_fov_rad, heartbeat=heartbeat,
            )
            for ci, xy_arr, yaw, assigned, p_clr in sel_grp:
                nd = int(cand_node_ids[ci])
                wy = float(sum(float(p.weight) for p in assigned))
                pose = NflbPose(
                    xy=(float(xy_arr[0]), float(xy_arr[1])),
                    yaw=float(yaw),
                    tier=int(grp_tier),
                    target_patches=tuple(assigned),
                    patch_count=len(assigned),
                    path_m=float(d_start[nd]) if math.isfinite(d_start[nd]) else 0.0,
                    map_clr_m=float(p_clr),
                    weighted_yield=wy,
                    is_tail=bool(self.tier2_in_tail_enabled and grp_tier == 2),
                )
                if post_select_filter_fn is not None and not post_select_filter_fn([pose]):
                    continue
                new_poses.append((pose, nd))
        if not new_poses:
            return 0

        # Prioritize highest weighted yield new poses first for insertion
        new_poses.sort(key=lambda item: (-item[0].weighted_yield, -item[0].patch_count, item[0].path_m))

        def _snap_node(xy: tuple[float, float]) -> int:
            nd_s, _ = _snap_to_nav_graph(
                xy, node_xy, free_mask, clr_m, resolution, origin,
                max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
            )
            return int(nd_s)

        tour_nodes = [_snap_node(p.xy) for p in self.tour]
        d_cache: dict[int, np.ndarray] = {start_node: d_start}

        def _gdist(nd_a: int, nd_b: int, xy_a: tuple[float, float], xy_b: tuple[float, float]) -> float:
            if nd_a < 0 or nd_b < 0:
                return float("inf")
            if nd_a not in d_cache:
                if heartbeat is not None and len(d_cache) > 0 and len(d_cache) % 4 == 0:
                    heartbeat()
                d_cache[nd_a] = dijkstra(graph, directed=False, indices=nd_a)
            v = float(d_cache[nd_a][nd_b])
            return v if math.isfinite(v) else float("inf")

        def _tour_est_s(nodes: list[int], poses: list[NflbPose]) -> float:
            if not nodes:
                return 0.0
            d0 = _gdist(start_node, nodes[0], (float(robot_xy[0]), float(robot_xy[1])), poses[0].xy)
            if not math.isfinite(d0):
                return float("inf")
            tot = self.stop_fixed_s + self.travel_s_per_m * (d0 + robot_snap_offset_m)
            for idx_t in range(1, len(nodes)):
                dl = _gdist(
                    nodes[idx_t - 1], nodes[idx_t], poses[idx_t - 1].xy, poses[idx_t].xy,
                )
                if not math.isfinite(dl):
                    return float("inf")
                tot += self.stop_fixed_s + self.travel_s_per_m * dl
            return tot

        # Split current tour into contiguous PREFIX (is_tail=False) and TAIL (is_tail=True).
        # Newly mapped patches are inserted by value-per-cost into PREFIX if affordable
        # (moving a strictly lower-value pose from PREFIX -> TAIL if needed), else into TAIL.
        # They are NEVER dropped.
        prefix_end = next((i for i, p in enumerate(self.tour) if p.is_tail), len(self.tour))
        prefix_est_s = _tour_est_s(tour_nodes[:prefix_end], self.tour[:prefix_end])

        def _best_ins_range(pose_new: NflbPose, nd_new: int, lo: int, hi: int) -> tuple[int, float]:
            """Cheapest insertion index in [lo, hi] (with lo >= 1 to never displace tour[0])."""
            lo = max(1, min(lo, len(self.tour)))
            hi = max(lo, min(hi, len(self.tour)))
            best_pos = hi
            if hi < len(self.tour):
                d_pn = _gdist(tour_nodes[hi - 1], nd_new, self.tour[hi - 1].xy, pose_new.xy)
                d_nn = _gdist(nd_new, tour_nodes[hi], pose_new.xy, self.tour[hi].xy)
                d_px = _gdist(tour_nodes[hi - 1], tour_nodes[hi], self.tour[hi - 1].xy, self.tour[hi].xy)
                best_detour_m = (
                    max(0.0, d_pn + d_nn - d_px)
                    if (math.isfinite(d_pn) and math.isfinite(d_nn) and math.isfinite(d_px))
                    else float("inf")
                )
            else:
                best_detour_m = _gdist(tour_nodes[hi - 1], nd_new, self.tour[hi - 1].xy, pose_new.xy)
            for pos in range(lo, hi):
                d_prev_new = _gdist(tour_nodes[pos - 1], nd_new, self.tour[pos - 1].xy, pose_new.xy)
                d_new_next = _gdist(nd_new, tour_nodes[pos], pose_new.xy, self.tour[pos].xy)
                d_prev_next = _gdist(tour_nodes[pos - 1], tour_nodes[pos], self.tour[pos - 1].xy, self.tour[pos].xy)
                detour_m = (
                    max(0.0, d_prev_new + d_new_next - d_prev_next)
                    if (math.isfinite(d_prev_new) and math.isfinite(d_new_next) and math.isfinite(d_prev_next))
                    else float("inf")
                )
                if math.isfinite(detour_m) and detour_m + 1e-6 < best_detour_m:
                    best_detour_m = detour_m
                    best_pos = pos
            return best_pos, best_detour_m

        def _insert_into_tail(pose_tail: NflbPose, nd_tail: int) -> None:
            t_lo = max(1, prefix_end)
            t_hi = len(self.tour)
            t_pos, _ = _best_ins_range(pose_tail, nd_tail, t_lo, t_hi)
            self.tour.insert(t_pos, replace(pose_tail, is_tail=True))
            tour_nodes.insert(t_pos, nd_tail)

        ranked_new = sorted(
            new_poses,
            key=lambda item: (
                int(item[0].tier) if self.tier2_in_tail_enabled else 0,
                -(
                    item[0].weighted_yield
                    / max(
                        self.stop_fixed_s
                        + self.travel_s_per_m * _best_ins_range(item[0], item[1], 1, max(1, prefix_end))[1],
                        1.0,
                    )
                ),
                -item[0].weighted_yield,
                item[0].path_m,
            ),
        )

        def _prefix_detour_m(pose_c: NflbPose, nd_c: int) -> float:
            """Exact cheapest geodesic detour (m) to insert `pose_c` inside PREFIX[1..prefix_end]."""
            if prefix_end <= 0:
                return float("inf")
            best_det = _gdist(tour_nodes[prefix_end - 1], nd_c, self.tour[prefix_end - 1].xy, pose_c.xy)
            for pos in range(1, prefix_end):
                d_pn = _gdist(tour_nodes[pos - 1], nd_c, self.tour[pos - 1].xy, pose_c.xy)
                d_nn = _gdist(nd_c, tour_nodes[pos], pose_c.xy, self.tour[pos].xy)
                d_px = _gdist(tour_nodes[pos - 1], tour_nodes[pos], self.tour[pos - 1].xy, self.tour[pos].xy)
                if math.isfinite(d_pn) and math.isfinite(d_nn) and math.isfinite(d_px):
                    dm = max(0.0, d_pn + d_nn - d_px)
                    if dm + 1e-6 < best_det:
                        best_det = dm
            return best_det

        inserted = 0
        for ins_i, (pose_new, nd_new) in enumerate(ranked_new):
            if heartbeat is not None and ins_i > 0 and ins_i % 4 == 0:
                heartbeat()
            force_tail = bool(
                self.tier2_in_tail_enabled
                and (int(pose_new.tier) != 1 or bool(getattr(pose_new, "is_verify", False)))
            )
            p_pos, p_detour_m = _best_ins_range(pose_new, nd_new, 1, max(1, prefix_end))
            delta_t_p = self.stop_fixed_s + self.travel_s_per_m * p_detour_m
            is_far_crumb = False
            if self.patch_weighting_enabled:
                has_hi_kind = any(
                    getattr(p, "kind", "") in ("compact", "shadow") for p in pose_new.target_patches
                )
                if pose_new.patch_count <= 1 and not has_hi_kind and p_detour_m > 1.5:
                    is_far_crumb = True

            defer_to_tail = False
            if (self.prefix_cliff_guard_enabled
                    and not force_tail
                    and not is_far_crumb
                    and prefix_end > 0
                    and budget_s is not None
                    and pose_new.patch_count <= 1
                    and prefix_est_s < float(budget_s) - 1e-6):
                # W5 Fix 1 guard: a newly inserted low-yield 1-patch stop must NOT jump into
                # PREFIX ahead of higher-yield affordable Tier-1 TAIL stops when PREFIX has slack.
                for idx_t_chk in range(prefix_end, len(self.tour)):
                    tp_chk = self.tour[idx_t_chk]
                    if int(tp_chk.tier) != 1 or bool(getattr(tp_chk, "is_verify", False)):
                        continue
                    if self._is_pose_done(tp_chk):
                        continue
                    if tp_chk.weighted_yield <= pose_new.weighted_yield + 1e-6:
                        continue
                    nd_tp = tour_nodes[idx_t_chk]
                    if nd_tp < 0:
                        continue
                    tp_det_m = _prefix_detour_m(tp_chk, nd_tp)
                    tp_delta_s = self.stop_fixed_s + self.travel_s_per_m * tp_det_m
                    if math.isfinite(tp_delta_s) and (prefix_est_s + tp_delta_s) <= float(budget_s) + 1e-6:
                        defer_to_tail = True
                        break

            placed_in_prefix = False
            if (not force_tail
                    and not is_far_crumb
                    and not defer_to_tail
                    and prefix_end > 0
                    and (budget_s is None or (prefix_est_s + delta_t_p) <= float(budget_s) + 1e-6)):
                self.tour.insert(p_pos, replace(pose_new, is_tail=False, was_prefix_inf=False))
                tour_nodes.insert(p_pos, nd_new)
                prefix_end += 1
                prefix_est_s = _tour_est_s(tour_nodes[:prefix_end], self.tour[:prefix_end])
                placed_in_prefix = True
            elif (not force_tail
                    and not is_far_crumb
                    and not defer_to_tail
                    and not preserve_order
                    and budget_s is not None
                    and prefix_end >= 2):
                # Prefix is at budget: if a strictly lower-value pose in PREFIX[1:prefix_end] can move
                # from PREFIX -> TAIL so this higher-value newly mapped pose fits inside budget_s, swap!
                new_vpc = pose_new.weighted_yield / max(delta_t_p, 1.0)
                worst_rm = -1
                worst_rm_key = (float("inf"), float("inf"))
                for rm_i in range(1, prefix_end):
                    cand_p = self.tour[rm_i]
                    if cand_p.weighted_yield + 1e-6 >= pose_new.weighted_yield:
                        continue
                    rem_t = self.tour[:rm_i] + self.tour[rm_i + 1:prefix_end]
                    rem_n = tour_nodes[:rm_i] + tour_nodes[rm_i + 1:prefix_end]
                    saved_t = max(prefix_est_s - _tour_est_s(rem_n, rem_t), 0.5)
                    old_vpc = cand_p.weighted_yield / saved_t
                    if old_vpc + 1e-6 < new_vpc:
                        k_rm = (old_vpc, cand_p.weighted_yield)
                        if k_rm < worst_rm_key:
                            worst_rm_key = k_rm
                            worst_rm = rm_i
                if worst_rm >= 1:
                    demoted_p = self.tour[worst_rm]
                    demoted_n = tour_nodes[worst_rm]
                    trial_pt = self.tour[:worst_rm] + self.tour[worst_rm + 1:prefix_end]
                    trial_pn = tour_nodes[:worst_rm] + tour_nodes[worst_rm + 1:prefix_end]
                    t_pos = len(trial_pt)
                    t_det = _gdist(trial_pn[-1], nd_new, trial_pt[-1].xy, pose_new.xy)
                    for pos in range(1, len(trial_pt)):
                        d_pn = _gdist(trial_pn[pos - 1], nd_new, trial_pt[pos - 1].xy, pose_new.xy)
                        d_nn = _gdist(nd_new, trial_pn[pos], pose_new.xy, trial_pt[pos].xy)
                        d_px = _gdist(trial_pn[pos - 1], trial_pn[pos], trial_pt[pos - 1].xy, trial_pt[pos].xy)
                        dm = (
                            max(0.0, d_pn + d_nn - d_px)
                            if (math.isfinite(d_pn) and math.isfinite(d_nn) and math.isfinite(d_px))
                            else float("inf")
                        )
                        if math.isfinite(dm) and dm + 1e-6 < t_det:
                            t_det = dm
                            t_pos = pos
                    trial_pt.insert(t_pos, replace(pose_new, is_tail=False))
                    trial_pn.insert(t_pos, nd_new)
                    new_est = _tour_est_s(trial_pn, trial_pt)
                    if new_est <= float(budget_s) + 1e-6:
                        self.tour = trial_pt + self.tour[prefix_end:]
                        tour_nodes = trial_pn + tour_nodes[prefix_end:]
                        prefix_end = len(trial_pt)
                        prefix_est_s = new_est
                        # Demoted pose moves into TAIL — NEVER deleted!
                        _insert_into_tail(demoted_p, demoted_n)
                        placed_in_prefix = True

            if not placed_in_prefix:
                _insert_into_tail(pose_new, nd_new)
            inserted += 1

            # Enforce max_poses cap only by trimming TAIL (never PREFIX, and never tour[0] when protect_head).
            # Under tier2_in_tail_enabled, honor the exact same R = _tier2_tail_reserve(prefix_end)
            # reservation as plan_tour: keep at least min(n_walls, R) wall stops in TAIL.
            # Beyond the reservation, evict by lowest value-per-cost across ALL tail stops (never by class first).
            evict_lo = max(1, prefix_end) if protect_head else prefix_end
            def _tail_evict_vpc_key(idx_e: int) -> tuple[float, float, int]:
                pe = self.tour[idx_e]
                nd_e = tour_nodes[idx_e]
                if nd_e < 0 or not math.isfinite(float(d_start[nd_e])):
                    return (-1.0, float(pe.weighted_yield), -idx_e)
                d_m = float(d_start[nd_e]) + robot_snap_offset_m
                cost_s = max(1.0, self.stop_fixed_s + self.travel_s_per_m * d_m)
                return (float(pe.weighted_yield) / cost_s, float(pe.weighted_yield), -idx_e)

            while not preserve_order and len(self.tour) > self.max_poses and len(self.tour) > evict_lo:
                if self.tier2_in_tail_enabled:
                    r_reserve = self._tier2_tail_reserve(prefix_end)
                    wall_tail = [idx_e for idx_e in range(evict_lo, len(self.tour)) if int(self.tour[idx_e].tier) != 1]
                    t1_tail = [idx_e for idx_e in range(evict_lo, len(self.tour)) if int(self.tour[idx_e].tier) == 1]
                    # Count any protected head wall stop at index 0 toward the wall reserve too
                    head_is_wall = int(prefix_end == 0 and evict_lo == 1 and int(self.tour[0].tier) != 1)
                    if (len(wall_tail) + head_is_wall) <= r_reserve and t1_tail:
                        evict_pool = t1_tail
                    else:
                        evict_pool = list(range(evict_lo, len(self.tour)))
                    verify_in_pool = [
                        idx_e for idx_e in evict_pool
                        if bool(getattr(self.tour[idx_e], "is_verify", False))
                    ]
                    if verify_in_pool:
                        evict_pool = verify_in_pool
                    evict_i = min(evict_pool, key=_tail_evict_vpc_key)
                else:
                    evict_i = min(
                        range(evict_lo, len(self.tour)),
                        key=lambda idx_e: (self.tour[idx_e].weighted_yield, -idx_e),
                    )
                self.tour.pop(evict_i)
                tour_nodes.pop(evict_i)

        if inserted > 0:
            self.insert_count += 1
            self.last_insert_added = inserted
            self.last_prefix_len = prefix_end
            self.last_tail_len = len(self.tour) - prefix_end
            if update_head_stats:
                if prefix_end > 0:
                    self.last_tour_est_s = float(prefix_est_s)
                    self.last_head_cost_s = float(_tour_est_s([tour_nodes[0]], [self.tour[0]]))
                elif self.tour:
                    head_only_s = float(_tour_est_s([tour_nodes[0]], [self.tour[0]]))
                    self.last_tour_est_s = head_only_s
                    self.last_head_cost_s = head_only_s
                else:
                    self.last_tour_est_s = 0.0
                    self.last_head_cost_s = 0.0
                self.last_budget_s = float(budget_s) if budget_s is not None else None
                self.last_replan_reason = "cheapest_insert"
        return inserted

    def mark_pose_completed(self, pose: NflbPose) -> None:
        """Pop a completed pose from the front of the tour without forcing a replan."""
        self.visited_poses.append(tuple(map(float, pose.xy)))
        if self.tour and math.hypot(self.tour[0].xy[0] - pose.xy[0], self.tour[0].xy[1] - pose.xy[1]) <= 0.15:
            self.tour.pop(0)

    def _patch_universe_keys(self, patches: Sequence[NflbPatch]) -> set[tuple[int, int, int]]:
        """Quantized `(bx, by, face_bin)` keys representing the candidate coverage universe."""
        step = max(0.25, float(self.patch_size_m))
        return {
            (int(round(float(p.xy[0]) / step)), int(round(float(p.xy[1]) / step)), int(p.face_bin))
            for p in patches
        }

    def mark_pose_failed(self, xy: Sequence[float]) -> None:
        """Record an unreachable/failed pose and trigger targeted replanning."""
        fx, fy = float(xy[0]), float(xy[1])
        self.failed_poses.append((fx, fy))
        if self.tour and math.hypot(self.tour[0].xy[0] - fx, self.tour[0].xy[1] - fy) <= 0.25:
            failed_head = self.tour.pop(0)
            if self.replan_continuity_enabled:
                self._repair_dropped.append(failed_head)
        self._force_replan = True
        self._empty_plan_cache = None
        self._t2_refill_exhausted_key = None
        self._t1_recovery_exhausted_key = None

    def next_pose(
        self,
        grid: np.ndarray,
        resolution: float,
        origin,
        robot_xy: Sequence[float],
        *,
        scene_grid: Optional[np.ndarray] = None,
        raised_z_min: Optional[np.ndarray] = None,
        reach_clearance: float = 0.28,
        goal_filter_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        post_select_filter_fn: Optional[Callable[[list[NflbPose]], list[NflbPose]]] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        half_fov_rad: float = math.radians(30.0),
        map_key=None,
        heartbeat: Optional[Callable[[], None]] = None,
        now_s: Optional[float] = None,
        eligibility_key: object = None,
        remaining_time_s: Optional[float] = None,
        candidate_ok_fn: Optional[Callable[[NflbPose], bool]] = None,
        robot_yaw: Optional[float] = None,
        streak_hook=None,
        yaw_guard=None,
    ) -> Optional[NflbPose]:
        """Return next pose in the persistent Open-TSP tour, replanning ONLY when necessary.

        `candidate_ok_fn` (F1r and L1 only; ignored while `last_call_enabled` and `replan_continuity_enabled`
        are both False) must be a side-effect-free validity predicate. The last call ranks candidates with it
        and the L1 repair trial checks stops with it, instead of the live `goal_filter_fn` /
        `post_select_filter_fn`, which may log or set blocking state. If either filter is given without a
        `candidate_ok_fn`, the last call never switches away from the Stage 3 head (`keep_unverified`) and L1
        never repairs (full re-solve)."""
        if self.last_call_enabled:
            self.last_f1_events = []
        eff_grid = scene_grid if scene_grid is not None else grid
        eff_g = np.asarray(eff_grid)
        raw_g = np.asarray(grid)
        eff_free = int(np.count_nonzero((eff_g >= 0) & (eff_g < 25)))
        eff_occ = int(np.count_nonzero(eff_g >= 65))
        # Count map-growth trigger strictly on the raw SLAM grid (never raised-augmented
        # scene_grid, whose depth cells churn/expire every ~30 s).
        raw_free = int(np.count_nonzero((raw_g >= 0) & (raw_g < 25)))
        raw_occ = int(np.count_nonzero(raw_g >= 65))
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        eff_bud = (
            max(0.0, float(remaining_time_s) - float(self.budget_reserve_s))
            if (self.budget_aware and remaining_time_s is not None)
            else None
        )
        # If mission time itself is exhausted (<= 0 s), never dispatch any goal
        if self.budget_aware and remaining_time_s is not None and float(remaining_time_s) <= 1e-6:
            self.tour = []
            self.last_best_effort = False
            self.last_pose_is_tail = False
            self.last_prefix_len = 0
            self.last_tail_len = 0
            self.last_budget_s = 0.0
            self.last_remaining_time_s = 0.0
            self.last_tour_est_s = 0.0
            self.last_head_cost_s = 0.0
            return None

        empty_key = (
            map_key,
            eff_g.shape,
            eff_free,
            eff_occ,
            int(math.floor(rx / 0.25)),
            int(math.floor(ry / 0.25)),
            len(self.seen_face_bins),
            len(self.clean_seen_face_bins) if self.verify_weak_seen_enabled else 0,
            len(self.failed_poses),
            len(self.visited_poses),
            eligibility_key,
            goal_filter_fn is not None,
        )

        # Suppress empty-tour replan storms when map revision, robot pose bucket, and
        # eligibility are unchanged (re-plan only on change or after min_empty_replan_s).
        if not self.tour and not self._force_replan and self._empty_plan_cache is not None:
            cached_key, cached_t = self._empty_plan_cache
            if cached_key == empty_key:
                if now_s is None or cached_t is None or (float(now_s) - float(cached_t)) < self.min_empty_replan_s:
                    return None

        raw_mk = (map_key, "raw")
        need_replan = False
        replan_reason = ""
        pending_insert_patches: Optional[list[NflbPatch]] = None
        growth_new_patches: list[NflbPatch] = []
        if self._force_replan:
            need_replan = True
            replan_reason = "pose_failed"
            self._raw_growth_streak = 0
        elif not self.tour:
            need_replan = True
            replan_reason = "empty_tour"
            self._raw_growth_streak = 0
        elif (raw_free - self.plan_free_cells >= self.new_free_cells_replan
              or raw_occ - self.plan_occ_cells >= self.new_occ_cells_replan):
            if self.tour_commit_enabled:
                self._raw_growth_streak += 1
                if self._raw_growth_streak >= self.replan_stable_checks:
                    # Extract growth patch universe strictly on the RAW SLAM grid (never scene_grid!)
                    raw_unseen = self.extract_unseen_patches(
                        grid, resolution, origin, robot_xy=robot_xy, map_key=raw_mk,
                        raised_z_min=raised_z_min, scene_grid=scene_grid,
                    )
                    raw_tier = raw_unseen if self.tier2_in_tail_enabled else [p for p in raw_unseen if p.tier == self.active_tier]
                    base_keys = self.plan_base_keys if self.plan_base_keys else self.plan_unseen_patch_keys
                    covered_by_tour = {
                        self._patch_key(tp)
                        for pose in self.tour
                        if not bool(getattr(pose, "is_verify", False))
                        for tp in pose.target_patches
                    }
                    unhandled_new_keys = (
                        {self._patch_key(p) for p in raw_tier} - base_keys - covered_by_tour
                    )
                    self.plan_free_cells = raw_free
                    self.plan_occ_cells = raw_occ
                    self._raw_growth_streak = 0
                    self.plan_seen_new_keys = set(unhandled_new_keys)
                    self.plan_unseen_patch_keys |= self._patch_universe_keys(raw_unseen)
                    if len(unhandled_new_keys) >= self.min_new_patches_replan:
                        elapsed_full = (
                            (float(now_s) - float(self.last_full_plan_t))
                            if (now_s is not None and self.last_full_plan_t is not None)
                            else 0.0
                        )
                        growth_frac = len(unhandled_new_keys) / max(1, int(self.plan_base_patch_count))
                        allow_growth_replan = (
                            remaining_time_s is None
                            or float(remaining_time_s) >= float(self.growth_replan_min_rem_s) - 1e-6
                        )
                        if (allow_growth_replan
                                and elapsed_full >= self.full_replan_min_s
                                and growth_frac > self.full_replan_growth_frac):
                            need_replan = True
                            replan_reason = "new_map_growth_90s"
                            if self.replan_continuity_enabled:
                                growth_new_patches = [
                                    p for p in raw_tier
                                    if self._patch_key(p) in unhandled_new_keys
                                ]
                        else:
                            self.last_universe_counts = self._count_universe_composition(raw_unseen)
                            pending_insert_patches = [
                                p for p in raw_tier
                                if self._patch_key(p) in unhandled_new_keys
                            ]
            else:
                raw_unseen = self.extract_unseen_patches(
                    grid, resolution, origin, robot_xy=robot_xy, map_key=raw_mk,
                    raised_z_min=raised_z_min, scene_grid=scene_grid,
                )
                raw_keys = self._patch_universe_keys(raw_unseen)
                delta_keys = raw_keys - self.plan_unseen_patch_keys
                self.plan_free_cells = raw_free
                self.plan_occ_cells = raw_occ
                self._raw_growth_streak = 0
                if delta_keys:
                    need_replan = True
                    replan_reason = "new_map_cells"
        else:
            self._raw_growth_streak = 0

        min_clr = float(self.min_view_clr_m)
        free_mask_cache = None
        geo_ctx = None

        def _get_free_mask() -> np.ndarray:
            nonlocal free_mask_cache
            if free_mask_cache is None:
                free_mask_cache = _reachable_free_mask(eff_grid, resolution, origin, robot_xy)
            return free_mask_cache

        def _is_pose_valid(pose_chk: NflbPose) -> bool:
            if yaw_guard is not None and not yaw_guard.valid_pose(pose_chk):
                return False
            fm = _get_free_mask()
            if not np.any(fm):
                return False
            xy_arr = np.array([[pose_chk.xy[0], pose_chk.xy[1]]], dtype=np.float64)
            rect_clr = float(
                continuous_min_rect_clearance_m(
                    xy_arr, fm, resolution, origin, search_radius_m=min_clr + float(resolution)
                )[0]
            )
            ok_p = rect_clr >= min_clr - 1e-9
            if ok_p and goal_filter_fn is not None:
                ok_p = bool(np.asarray(goal_filter_fn(xy_arr), dtype=bool)[0])
            if ok_p and post_select_filter_fn is not None:
                ok_p = bool(post_select_filter_fn([pose_chk]))
            return ok_p

        def _geo_leg_m(a_xy: tuple[float, float], b_xy: tuple[float, float]) -> float:
            nonlocal geo_ctx
            if geo_ctx is None:
                fm = _get_free_mask()
                if not np.any(fm):
                    geo_ctx = (None, np.empty((0, 2), dtype=np.float64), -1, 0.0, None, 0.0, 0.0, {})
                else:
                    clr_m = _bordered_clearance_m(fm, resolution)
                    nav_step = max(1, int(round(0.15 / max(float(resolution), 1e-3))))
                    nav_clr_req = min(float(reach_clearance), self.min_view_clr_m)
                    g_nav, n_xy, _n_clr, s_nd, _, _, _ = _build_nav_graph(
                        fm, clr_m, resolution, origin, robot_xy,
                        nav_clr_m=nav_clr_req,
                        nav_step=nav_step,
                    )
                    if g_nav is None or s_nd < 0 or not len(n_xy):
                        geo_ctx = (None, np.empty((0, 2), dtype=np.float64), -1, 0.0, None, 0.0, 0.0, {})
                    else:
                        max_snap_m = 1.5 * float(resolution) * float(nav_step)
                        eff_nav_clr = min(nav_clr_req, float(np.min(_n_clr)))
                        r_nd, r_off_m = _snap_robot_to_nav_graph(
                            (rx, ry), n_xy, s_nd, fm, clr_m, resolution, origin,
                            max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
                        )
                        geo_ctx = (g_nav, n_xy, r_nd, r_off_m, clr_m, max_snap_m, eff_nav_clr, {})
            g_nav, n_xy, r_nd, r_off_m, clr_m, max_snap_m, eff_nav_clr, d_map = geo_ctx
            if g_nav is None or r_nd < 0 or not len(n_xy):
                return float("inf")
            fm = _get_free_mask()
            if math.hypot(a_xy[0] - rx, a_xy[1] - ry) <= 1e-6:
                nd_a = r_nd
                extra_m = r_off_m
            else:
                nd_a, _ = _snap_to_nav_graph(
                    a_xy, n_xy, fm, clr_m, resolution, origin,
                    max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
                )
                extra_m = 0.0
                if nd_a < 0:
                    return float("inf")
            nd_b, _ = _snap_to_nav_graph(
                b_xy, n_xy, fm, clr_m, resolution, origin,
                max_snap_m=max_snap_m, min_clr_m=eff_nav_clr,
            )
            if nd_b < 0:
                return float("inf")
            if nd_a not in d_map:
                d_map[nd_a] = dijkstra(g_nav, directed=False, indices=nd_a)
            d_val = float(d_map[nd_a][nd_b])
            return float(d_val + extra_m) if math.isfinite(d_val) else float("inf")

        def _head_cost_s(pose_c: NflbPose) -> tuple[float, bool]:
            """Exact current-graph travel+stop cost from `robot_xy` to `pose_c`; `(inf, False)` if disconnected."""
            if yaw_guard is not None and not yaw_guard.valid_pose(pose_c):
                return float("inf"), False
            d_geo = _geo_leg_m((rx, ry), pose_c.xy)
            if math.isfinite(d_geo):
                return float(self.stop_fixed_s + self.travel_s_per_m * d_geo), True
            return float("inf"), False

        def _do_plan(reason_str: str, keep_head_p: Optional[NflbPose] = None, keep_head_s: float = 0.0) -> None:
            self.plan_tour(
                grid, resolution, origin, robot_xy,
                scene_grid=scene_grid,
                raised_z_min=raised_z_min,
                reach_clearance=reach_clearance,
                goal_filter_fn=goal_filter_fn,
                post_select_filter_fn=post_select_filter_fn,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
                half_fov_rad=half_fov_rad,
                map_key=map_key,
                heartbeat=heartbeat,
                reason=reason_str,
                now_s=now_s,
                remaining_time_s=remaining_time_s,
                keep_head=keep_head_p,
                head_leg_s=keep_head_s,
                robot_yaw=robot_yaw,
            )

        def _ensure_tier2_tail_reserve(*, protect_head_p: bool, update_stats: bool) -> None:
            """Re-check Tier-2 wall tail reservation on every next_pose; refill unseen walls if under-filled."""
            if not self.tier2_in_tail_enabled or not self.tour:
                return
            pref_end_r = next((i for i, p in enumerate(self.tour) if p.is_tail), len(self.tour))
            r_res = self._tier2_tail_reserve(pref_end_r)
            if r_res <= 0:
                return
            cur_t2_tail = [
                p for p in self.tour[pref_end_r:]
                if int(p.tier) != 1 and (not p.target_patches or any(not self.is_patch_seen(tp) for tp in p.target_patches))
            ]
            if len(cur_t2_tail) >= r_res:
                return
            raw_t2_unseen = [
                p for p in self.extract_unseen_patches(
                    grid, resolution, origin, robot_xy=robot_xy, map_key=raw_mk,
                    raised_z_min=raised_z_min, scene_grid=scene_grid,
                )
                if int(p.tier) != 1
            ]
            if not raw_t2_unseen:
                return
            covered_t2_keys = {
                self._patch_key(tp)
                for p in self.tour
                if int(p.tier) != 1
                for tp in p.target_patches
            }
            missing_t2 = [p for p in raw_t2_unseen if self._patch_key(p) not in covered_t2_keys]
            if not missing_t2:
                return
            missing_keys = frozenset(self._patch_key(p) for p in missing_t2)
            # Trigger immediately when zero walls remain in tail, when previously mapped/evicted walls
            # are missing from the reserve, or when new wall patches reach the normal batch threshold.
            has_base_missing = bool(self.plan_base_keys and (missing_keys & self.plan_base_keys))
            if len(cur_t2_tail) > 0 and not has_base_missing and len(missing_t2) < self.min_new_patches_replan:
                return
            fm_r = _get_free_mask()
            fm_sig = (
                int(np.count_nonzero(fm_r)),
                zlib.crc32(np.ascontiguousarray(fm_r, dtype=np.uint8)),
            )
            if raised_z_min is None:
                rz_sig = None
            else:
                rz_arr = np.asarray(raised_z_min, dtype=np.float32)
                rz_fin = np.isfinite(rz_arr)
                rz_sig = (
                    rz_arr.shape,
                    int(np.count_nonzero(rz_fin)),
                    zlib.crc32(np.ascontiguousarray(np.where(rz_fin, rz_arr, -1.0), dtype=np.float32)),
                )
            gf_sig = None
            if goal_filter_fn is not None:
                p_xy = np.array([p.xy for p in missing_t2], dtype=np.float64)
                p_n = np.array([p.normal for p in missing_t2], dtype=np.float64)
                probe_all = np.concatenate([p_xy + d * p_n for d in (0.50, 0.85, 1.25, 1.70)], axis=0)
                pr_r, pr_c = _world_to_rc(probe_all, resolution, origin)
                fm_h, fm_w = fm_r.shape
                in_fm = (pr_r >= 0) & (pr_r < fm_h) & (pr_c >= 0) & (pr_c < fm_w)
                reach_ok = np.zeros(len(probe_all), dtype=bool)
                reach_ok[in_fm] = fm_r[pr_r[in_fm], pr_c[in_fm]]
                probe_reach = probe_all[reach_ok]
                if len(probe_reach):
                    gf_mask = np.asarray(goal_filter_fn(probe_reach), dtype=bool).ravel()
                    gf_sig = (
                        int(len(gf_mask)),
                        int(np.count_nonzero(gf_mask)),
                        zlib.crc32(np.ascontiguousarray(gf_mask, dtype=np.uint8)),
                    )
                else:
                    gf_sig = (0, 0, 0)
            ex_key = (
                map_key,
                raw_g.shape,
                raw_free,
                raw_occ,
                eff_g.shape,
                eff_free,
                eff_occ,
                fm_sig,
                rz_sig,
                round(float(reach_clearance), 4),
                int(math.floor(rx / 0.25)),
                int(math.floor(ry / 0.25)),
                len(self.failed_poses),
                len(self.visited_poses),
                eligibility_key,
                gf_sig,
                post_select_filter_fn is not None,
                pref_end_r,
                len(cur_t2_tail),
                missing_keys,
            )
            if self._t2_refill_exhausted_key == ex_key:
                return
            added_t2 = self._cheapest_insert_new_patches(
                eff_grid, resolution, origin, robot_xy, missing_t2,
                los_grid=grid,
                raised_z_min=raised_z_min,
                reach_clearance=reach_clearance,
                goal_filter_fn=goal_filter_fn,
                post_select_filter_fn=post_select_filter_fn,
                camera_k=camera_k, width_px=width_px, height_px=height_px,
                half_fov_rad=half_fov_rad, heartbeat=heartbeat,
                budget_s=eff_bud,
                protect_head=protect_head_p,
                update_head_stats=update_stats,
            )
            if added_t2 == 0:
                self._t2_refill_exhausted_key = ex_key
            else:
                self._t2_refill_exhausted_key = None

        # Stage 1: Validate existing head and apply any pending cheapest insertion BEFORE final selection.
        if not need_replan and self.tour:
            while self.tour and self._is_pose_done(self.tour[0]):
                self.tour.pop(0)
            if not self.tour:
                need_replan = True
                replan_reason = "tier_completed"
            elif not _is_pose_valid(self.tour[0]):
                need_replan = True
                replan_reason = "pose_unreachable"
            else:
                if pending_insert_patches:
                    self._cheapest_insert_new_patches(
                        eff_grid, resolution, origin, robot_xy, pending_insert_patches,
                        los_grid=grid,
                        raised_z_min=raised_z_min,
                        reach_clearance=reach_clearance,
                        goal_filter_fn=goal_filter_fn,
                        post_select_filter_fn=post_select_filter_fn,
                        camera_k=camera_k, width_px=width_px, height_px=height_px,
                        half_fov_rad=half_fov_rad, heartbeat=heartbeat,
                        budget_s=eff_bud,
                    )
                _ensure_tier2_tail_reserve(protect_head_p=True, update_stats=True)

        def _try_tour_repair(reason_r: str) -> bool:
            """L1: repair the remaining tour in place; False (state restored, why in `last_repair_fallback`)
            => the unchanged full re-solve runs.

            * Order: insert-only. Surviving stops keep their relative order and PREFIX / TAIL flags
              (`_cheapest_insert_new_patches(preserve_order=True)`: no demotion, no eviction).
            * Drops: done stops leave silently; failed / invalid / unreachable stops and stops inside plan_tour's
              0.45 m failed-pose exclusion are dropped. The heads popped by mark_pose_failed count toward
              REPLAN_CONTINUITY_MAX_DROPS, so (failed head + 3) => full re-solve.
            * Patches: every still-unseen ORIGINAL patch of a dropped stop is tracked by its exact cells and face
              bin (`_patch_cells_sig`, never the rounded `_patch_key`, which merges different patches). Each one
              must be a target of a stop of the repaired tour (a survivor already targeting it, a new
              cheapest-inserted stop, or the nearest existing stop whose coverage mask sees it and whose check
              below passes) AND that stop's ACTUAL arrival scan (planned yaw + `arrival_scan_headings`) must make
              it seen, cell by cell, as observe_camera itself would (`_l1_arrival_completes` / `_l1_view_certain`:
              its gates on the full boundary-face batch of each view, a cell's LOS clear for every batch it can be
              sampled in). Finally the whole repaired tour is run in order on an isolated observation state
              (`_l1_tour_sees`: each stop's scan headings chosen on the state its arrival sees, every view through
              observe_camera) and must leave every such patch seen. Needs heading_set_cover_enabled (the legacy arc
              scan is not predictable here). One patch without such a stop => full re-solve.
            * Old saved state: a pending queue written by an earlier L1 revision (NflbPatch entries, e.g.
              1d8bf54 / ce23dfc) is not interpreted; that call runs the full re-solve (failed poses and the L1 flag
              are kept as saved).
            * Isolation: validity during the trial uses only the planner's clearance on the reachable free mask
              and the caller's pure `candidate_ok_fn` (never the live goal / post-select filters, which may log
              or set blocking state); with live filters but no pure predicate the repair is not attempted. The
              Tier-2 tail reserve refill is left to the next Stage 1. A cancelled repair leaves no trace."""
            snap_r = (
                list(self.tour), self.insert_count, self.last_insert_added, self.last_prefix_len,
                self.last_tail_len, self.last_tour_est_s, self.last_head_cost_s, self.last_budget_s,
                self.last_replan_reason, self._t2_refill_exhausted_key,
            )
            self.last_repair_fallback = None

            def _restore(why_r: str) -> bool:
                (self.tour, self.insert_count, self.last_insert_added, self.last_prefix_len,
                 self.last_tail_len, self.last_tour_est_s, self.last_head_cost_s, self.last_budget_s,
                 self.last_replan_reason, self._t2_refill_exhausted_key) = snap_r
                self.last_repair_fallback = str(why_r)
                return False

            legacy_queue = any(not isinstance(q_d, NflbPose) for q_d in (self._repair_dropped or ()))
            failed_heads = list(self._repair_dropped) if (reason_r == "pose_failed" and not legacy_queue) else []
            self._repair_dropped = []
            if legacy_queue:
                return _restore("legacy_repair_queue")
            if candidate_ok_fn is None and (goal_filter_fn is not None or post_select_filter_fn is not None):
                return _restore("filter_without_candidate_ok_fn")

            def _pure_ok(pose_v: NflbPose) -> bool:
                fm_v = _get_free_mask()
                if not np.any(fm_v):
                    return False
                xy_v = np.array([[pose_v.xy[0], pose_v.xy[1]]], dtype=np.float64)
                clr_v = float(
                    continuous_min_rect_clearance_m(
                        xy_v, fm_v, resolution, origin, search_radius_m=min_clr + float(resolution)
                    )[0]
                )
                if clr_v < min_clr - 1e-9:
                    return False
                return True if candidate_ok_fn is None else bool(candidate_ok_fn(pose_v))

            n_drop = len(failed_heads)                    # the popped failed head(s) count toward the cap
            if n_drop > REPLAN_CONTINUITY_MAX_DROPS:
                return _restore("too_many_drops")
            dropped: list[NflbPatch] = [tp for fh in failed_heads for tp in fh.target_patches]
            kept: list[NflbPose] = []
            for pose_r in self.tour:
                if self._is_pose_done(pose_r):
                    continue
                near_failed = any(                         # plan_tour's 0.45 m failed-pose exclusion
                    math.hypot(pose_r.xy[0] - fx_r, pose_r.xy[1] - fy_r) < 0.45
                    for fx_r, fy_r in self.failed_poses
                )
                if not near_failed and _pure_ok(pose_r) and _head_cost_s(pose_r)[1]:
                    kept.append(pose_r)
                    continue
                n_drop += 1
                if n_drop > REPLAN_CONTINUITY_MAX_DROPS:
                    return _restore("too_many_drops")
                dropped.extend(pose_r.target_patches)
            if not kept:
                return _restore("nothing_left")
            self.tour = list(kept)

            def _prefix_est() -> Optional[float]:
                est_r = 0.0
                prev_xy = (rx, ry)
                for pose_e in self.tour:
                    if pose_e.is_tail:
                        break
                    d_e = _geo_leg_m(prev_xy, pose_e.xy)
                    if not math.isfinite(d_e):
                        return None
                    est_r += self.stop_fixed_s + self.travel_s_per_m * d_e
                    prev_xy = pose_e.xy
                return est_r

            if eff_bud is not None:
                if self.tour[0].is_tail:
                    return _restore("tail_head")
                est0 = _prefix_est()
                if est0 is None or est0 > eff_bud + 1e-6:
                    return _restore("budget")

            sig_of = self._patch_cells_sig
            # Every still-unseen ORIGINAL dropped patch, by exact cells + face bin (first occurrence kept).
            req: dict[tuple, NflbPatch] = {}
            for tp in dropped:
                if not self.is_patch_seen(tp):
                    req.setdefault(sig_of(tp), tp)
            if req and not self.heading_set_cover_enabled:
                return _restore("verify_needs_heading_set_cover")

            def _holders(sig_h: tuple) -> list[int]:
                return [
                    i_h for i_h, q in enumerate(self.tour)
                    if not bool(getattr(q, "is_verify", False)) and any(sig_of(t) == sig_h for t in q.target_patches)
                ]

            ins_patches: list[NflbPatch] = [tp for s_r, tp in req.items() if not _holders(s_r)]
            ins_sigs = set(req)
            for tp in growth_new_patches:
                s_g = sig_of(tp)
                if s_g not in ins_sigs:
                    ins_sigs.add(s_g)
                    ins_patches.append(tp)
            kept_ids = [id(q) for q in kept]
            added_r = 0
            if ins_patches:
                added_r = self._cheapest_insert_new_patches(
                    eff_grid, resolution, origin, robot_xy, ins_patches,
                    los_grid=grid,
                    raised_z_min=raised_z_min,
                    reach_clearance=reach_clearance,
                    goal_filter_fn=None,
                    post_select_filter_fn=lambda poses_v: [q for q in poses_v if _pure_ok(q)],
                    camera_k=camera_k, width_px=width_px, height_px=height_px,
                    half_fov_rad=half_fov_rad, heartbeat=heartbeat,
                    budget_s=eff_bud,
                    protect_head=True,
                    preserve_order=True,
                )
            kept_set = set(kept_ids)
            if [id(q) for q in self.tour if id(q) in kept_set] != kept_ids:
                return _restore("order_changed")          # cannot happen with preserve_order; never accepted
            if len(self.tour) > self.max_poses:
                return _restore("max_poses")
            faces_obs: dict = {}
            if req:
                # Observe-time boundary faces (same call as observe_camera); the boundary caches are restored so
                # the check leaves no trace.
                bc_snap = (self._boundary_cache_key, self._boundary_cache, dict(self._boundary_cache_slots))
                try:
                    b_obs = self._extract_boundary_faces(grid, resolution, origin, robot_xy=(rx, ry), map_key=raw_mk)
                finally:
                    self._boundary_cache_key, self._boundary_cache = bc_snap[0], bc_snap[1]
                    self._boundary_cache_slots = bc_snap[2]
                rep_key = [
                    (int(kx), int(ky), int(fb))
                    for kx, ky, fb in zip(b_obs["rep_kx"].tolist(), b_obs["rep_ky"].tolist(), b_obs["rep_fbin"].tolist())
                ]
                faces_obs = dict(
                    rep_xy=b_obs["rep_xy"], rep_norm=b_obs["rep_norm"], rep_key=rep_key,
                    rep_at={k_f: i_f for i_f, k_f in enumerate(rep_key)},
                )

            def _completes(i_s: int, tps: Sequence[NflbPatch]) -> list[bool]:
                return self._l1_arrival_completes(
                    self.tour[i_s], (self.tour[i_s + 1].xy if i_s + 1 < len(self.tour) else None), tps, faces_obs,
                    grid, resolution, origin,
                    raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
                    half_fov_rad=half_fov_rad, map_key=raw_mk,
                )

            # Dropped patches no stop targets yet (an existing stop already covers them in the planning model, so no
            # stop was inserted): try the non-verify stops whose coverage mask contains the patch, nearest first
            # (ties: earlier in the tour; Tier-1 / Tier-2 stops only for their own tier under tier2_in_tail, as the
            # insertion), and keep the first whose actual arrival scan then completes it.
            todo = [tp for s_r, tp in req.items() if not _holders(s_r)]
            n_reassigned = 0
            for tp in todo:
                grp_t2 = (int(tp.tier) != 1) if self.tier2_in_tail_enabled else None
                owners = [
                    i_o for i_o, q in enumerate(self.tour)
                    if not bool(getattr(q, "is_verify", False))
                    and (grp_t2 is None or (int(q.tier) != 1) == grp_t2)
                ]
                if not owners:
                    return _restore("dropped_patch_unassigned")
                masks_o = self._compute_coverage_masks(
                    np.array([self.tour[i_o].xy for i_o in owners], dtype=np.float64),
                    np.array([max(float(self.tour[i_o].map_clr_m), float(self.min_view_clr_m)) for i_o in owners],
                             dtype=np.float64),
                    [tp], grid, resolution, origin,
                    raised_z_min=raised_z_min,
                    camera_k=camera_k, width_px=width_px, height_px=height_px, heartbeat=heartbeat,
                )
                seers = sorted(
                    (owners[c] for c, m_o in enumerate(masks_o) if m_o & 1),
                    key=lambda i_s: (math.hypot(self.tour[i_s].xy[0] - tp.xy[0], self.tour[i_s].xy[1] - tp.xy[1]), i_s),
                )
                placed = False
                for own in seers:
                    q_o = self.tour[own]
                    self.tour[own] = replace(
                        q_o,
                        target_patches=tuple(q_o.target_patches) + (tp,),
                        patch_count=int(q_o.patch_count) + 1,
                        weighted_yield=float(q_o.weighted_yield) + float(tp.weight),
                    )
                    if _completes(own, [tp])[0]:
                        placed = True
                        n_reassigned += 1
                        break
                    self.tour[own] = q_o
                if not placed:
                    return _restore("dropped_patch_unassigned")
            # Final check on the repaired tour: every required patch is completed by the actual arrival scan of a
            # stop targeting it (headings recomputed with each holder's final targets and following stop).
            by_holder: dict[int, list[NflbPatch]] = {}
            for s_r, tp in req.items():
                hs_r = _holders(s_r)
                if not hs_r:
                    return _restore("dropped_patch_unassigned")
                for i_h in hs_r:
                    by_holder.setdefault(i_h, []).append(tp)
            done_sigs: set = set()
            for i_h in sorted(by_holder):
                tps_h = by_holder[i_h]
                done_sigs.update(sig_of(tp) for tp, ok_h in zip(tps_h, _completes(i_h, tps_h)) if ok_h)
            if any(s_r not in done_sigs for s_r in req):
                return _restore("dropped_patch_unobserved")
            # The headings a stop scans are chosen on the state its arrival sees, so the whole repaired tour is run
            # in order on an isolated observation state: every required patch must end up seen.
            if req and not self._l1_tour_sees(
                list(req.values()), grid, resolution, origin, robot_xy=(rx, ry),
                raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
                half_fov_rad=half_fov_rad, map_key=raw_mk,
            ):
                return _restore("dropped_patch_unobserved")
            est_f = _prefix_est()
            if eff_bud is not None and (est_f is None or est_f > eff_bud + 1e-6):
                return _restore("budget")
            self._force_replan = False
            self._empty_plan_cache = None
            if reason_r == "new_map_growth_90s":
                if now_s is not None:
                    self.last_full_plan_t = float(now_s)      # the 90 s growth clock restarts as after a plan
                self.plan_base_keys = set(self.plan_base_keys) | {self._patch_key(tp) for tp in growth_new_patches}
                self.plan_base_patch_count = len(self.plan_base_keys)
            head_s, _ = _head_cost_s(self.tour[0])
            self.last_head_cost_s = float(head_s)
            self.last_tour_est_s = float(est_f) if (est_f is not None and not self.tour[0].is_tail) else float(head_s)
            self.last_budget_s = eff_bud
            self.last_replan_reason = "repair_" + str(reason_r)
            self.repair_count += 1
            self.last_repair = dict(
                reason=str(reason_r),
                dropped_stops=int(n_drop),
                dropped_patches=len(req),
                reassigned_patches=int(n_reassigned),
                verified_stops=len(by_holder),
                growth_patches=len(growth_new_patches),
                reinserted=int(added_r),
                tour_len=len(self.tour),
                prefix_len=sum(1 for q in self.tour if not q.is_tail),
                tour_est_s=round(float(self.last_tour_est_s), 1),
            )
            return True

        # Stage 2: Execute any full replan (keeping valid affordable head on new_map_growth_90s).
        did_replan = False
        full_planned_no_keep = False
        if (need_replan and self.replan_continuity_enabled
                and replan_reason in REPLAN_CONTINUITY_REASONS and self.tour):
            if _try_tour_repair(replan_reason):
                need_replan = False
        elif self.replan_continuity_enabled:
            self._repair_dropped = []
            self.last_repair_fallback = None
        if need_replan:
            keep_head_pose: Optional[NflbPose] = None
            keep_head_leg_s: float = 0.0
            if replan_reason == "new_map_growth_90s" and self.tour:
                while self.tour and self._is_pose_done(self.tour[0]):
                    self.tour.pop(0)
                if self.tour:
                    cand_h = self.tour[0]
                    if not _is_pose_valid(cand_h):
                        replan_reason = "pose_unreachable"
                    else:
                        head_est_g, head_fin_g = _head_cost_s(cand_h)
                        if not head_fin_g:
                            replan_reason = "pose_unreachable"
                        elif eff_bud is not None and head_est_g > eff_bud + 1e-6:
                            replan_reason = "budget_trim"
                        else:
                            keep_head_pose = cand_h
                            keep_head_leg_s = float(head_est_g)
            _do_plan(replan_reason, keep_head_pose, keep_head_leg_s)
            did_replan = True
            full_planned_no_keep = keep_head_pose is None

        def _tier_rank(p_rk: NflbPose) -> int:
            if int(p_rk.tier) == 1 and not bool(getattr(p_rk, "is_verify", False)):
                return 2  # unseen Tier-1 interior (highest)
            if bool(getattr(p_rk, "is_verify", False)):
                return 1  # Tier-1.5 weak-seen verification
            return 0      # Tier-2 outer walls

        def _best_valid_tour_rank() -> int:
            best_r = -1
            for pj_hi in self.tour:
                if self._is_pose_done(pj_hi):
                    continue
                r_hi = _tier_rank(pj_hi)
                if r_hi > best_r:
                    _, fin_hi = _head_cost_s(pj_hi)
                    if fin_hi and _is_pose_valid(pj_hi):
                        best_r = r_hi
                        if best_r == 2:
                            break
            return best_r

        def _build_hi_rec_key(
            cur_best_rank: int,
            t1_patches: Sequence[NflbPatch],
            t15_patches: Sequence[NflbPatch],
        ):
            fm_hi = _get_free_mask()
            fm_sig_hi = (
                int(np.count_nonzero(fm_hi)),
                zlib.crc32(np.ascontiguousarray(fm_hi, dtype=np.uint8)),
            )
            if raised_z_min is None:
                rz_sig_hi = None
            else:
                rz_arr_hi = np.asarray(raised_z_min, dtype=np.float32)
                rz_fin_hi = np.isfinite(rz_arr_hi)
                rz_sig_hi = (
                    rz_arr_hi.shape,
                    int(np.count_nonzero(rz_fin_hi)),
                    zlib.crc32(np.ascontiguousarray(np.where(rz_fin_hi, rz_arr_hi, -1.0), dtype=np.float32)),
                )
            probe_patches = list(t1_patches) + list(t15_patches)
            gf_sig_hi = None
            if goal_filter_fn is not None:
                if probe_patches:
                    p_xy_hi = np.array([p.xy for p in probe_patches], dtype=np.float64)
                    p_n_hi = np.array([p.normal for p in probe_patches], dtype=np.float64)
                    p_t_hi = np.column_stack((-p_n_hi[:, 1], p_n_hi[:, 0]))
                    c30, s30 = 0.8660254037844386, 0.5
                    n_pos = c30 * p_n_hi + s30 * p_t_hi
                    n_neg = c30 * p_n_hi - s30 * p_t_hi
                    pr_chunks = [p_xy_hi + d * p_n_hi for d in (0.55, 1.00, 1.50, 2.00, 2.50, 2.90)]
                    pr_chunks.extend(p_xy_hi + d * n_pos for d in (1.00, 1.80, 2.60))
                    pr_chunks.extend(p_xy_hi + d * n_neg for d in (1.00, 1.80, 2.60))
                    pr_all = np.concatenate(pr_chunks, axis=0)
                    pr_r, pr_c = _world_to_rc(pr_all, resolution, origin)
                    in_fm = (pr_r >= 0) & (pr_r < fm_hi.shape[0]) & (pr_c >= 0) & (pr_c < fm_hi.shape[1])
                    r_ok = np.zeros(len(pr_all), dtype=bool)
                    r_ok[in_fm] = fm_hi[pr_r[in_fm], pr_c[in_fm]]
                    pr_reach = pr_all[r_ok]
                    if len(pr_reach):
                        gfm = np.asarray(goal_filter_fn(pr_reach), dtype=bool).ravel()
                        gf_sig_hi = (
                            int(len(gfm)),
                            int(np.count_nonzero(gfm)),
                            zlib.crc32(np.ascontiguousarray(gfm, dtype=np.uint8)),
                        )
                    else:
                        gf_sig_hi = (0, 0, 0)
                else:
                    gf_sig_hi = (0, 0, 0)
            return (
                int(cur_best_rank),
                map_key,
                raw_g.shape,
                raw_free,
                raw_occ,
                eff_g.shape,
                eff_free,
                eff_occ,
                fm_sig_hi,
                rz_sig_hi,
                round(float(reach_clearance), 4),
                int(math.floor(rx / 0.25)),
                int(math.floor(ry / 0.25)),
                len(self.failed_poses),
                len(self.visited_poses),
                len(self.clean_seen_face_bins) if self.verify_weak_seen_enabled else 0,
                eligibility_key,
                gf_sig_hi,
                post_select_filter_fn is not None,
                frozenset(self._patch_key(p) for p in t1_patches),
                frozenset(self._patch_key(p) for p in t15_patches),
            )

        def _o1_ensure_highest_achievable_rank(*, can_replan: bool, just_full_planned: bool) -> bool:
            """O1 generalized rank recovery: whenever the head or best valid reachable rank in
            `self.tour` is below a higher rank achievable on the current raw map + weak-seen state
            (T1 rank 2 or weak-seen T1.5 rank 1), regenerate missing higher-rank stops from the raw
            grid + weak-seen state (negative-cached to prevent replan storms) so O1 re-selects them."""
            if not self.t1_strict_stage3 or not self.tour:
                return False
            head_cur = self.tour[0]
            head_rank = _tier_rank(head_cur)
            best_tour_rank = _best_valid_tour_rank()

            if best_tour_rank < 2:
                b_raw_hi = self._extract_boundary_faces(
                    grid, resolution, origin, robot_xy=robot_xy, map_key=raw_mk,
                    raised_z_min=raised_z_min, scene_grid=scene_grid,
                )
                all_raw_hi = b_raw_hi.get("all_patches", ())
                cand_t1 = [p for p in all_raw_hi if int(p.tier) == 1 and not self.is_patch_seen(p)]
                cand_t15 = (
                    [
                        p for p in all_raw_hi
                        if int(p.tier) == 1
                        and str(getattr(p, "kind", "")) in ("compact", "shadow")
                        and self.is_patch_seen(p)
                        and (not self.is_patch_clean_seen(p))
                    ]
                    if (best_tour_rank < 1 and self.verify_weak_seen_enabled)
                    else []
                )
                target_rank = 2 if cand_t1 else (1 if cand_t15 else -1)
                if target_rank > best_tour_rank:
                    hi_rec_key = _build_hi_rec_key(best_tour_rank, cand_t1, cand_t15)
                    if not can_replan:
                        if just_full_planned:
                            self._t1_recovery_exhausted_key = hi_rec_key
                    elif self._t1_recovery_exhausted_key != hi_rec_key:
                        snap = (
                            list(self.tour),
                            self.plan_free_cells,
                            self.plan_occ_cells,
                            self._raw_growth_streak,
                            set(self.plan_unseen_patch_keys),
                            set(self.plan_base_keys),
                            self.plan_base_patch_count,
                            set(self.plan_seen_new_keys),
                            self.last_full_plan_t,
                            dict(self.last_universe_counts),
                            self.last_tour_est_s,
                            self.last_head_cost_s,
                            self.last_best_effort,
                            self.last_pose_is_tail,
                            self.last_prefix_len,
                            self.last_tail_len,
                            self.last_remaining_time_s,
                            self.last_budget_s,
                            self.last_replan_reason,
                            self.active_tier,
                            self._t2_refill_exhausted_key,
                        )
                        _do_plan("o1_rank_recovery")
                        new_best_rank = _best_valid_tour_rank()
                        if new_best_rank > best_tour_rank:
                            if new_best_rank < target_rank:
                                self._t1_recovery_exhausted_key = _build_hi_rec_key(
                                    new_best_rank,
                                    cand_t1,
                                    [] if new_best_rank >= 1 else cand_t15,
                                )
                            else:
                                self._t1_recovery_exhausted_key = None
                            return True
                        (
                            self.tour,
                            self.plan_free_cells,
                            self.plan_occ_cells,
                            self._raw_growth_streak,
                            self.plan_unseen_patch_keys,
                            self.plan_base_keys,
                            self.plan_base_patch_count,
                            self.plan_seen_new_keys,
                            self.last_full_plan_t,
                            self.last_universe_counts,
                            self.last_tour_est_s,
                            self.last_head_cost_s,
                            self.last_best_effort,
                            self.last_pose_is_tail,
                            self.last_prefix_len,
                            self.last_tail_len,
                            self.last_remaining_time_s,
                            self.last_budget_s,
                            self.last_replan_reason,
                            self.active_tier,
                            self._t2_refill_exhausted_key,
                        ) = snap
                        self._t1_recovery_exhausted_key = hi_rec_key

            if best_tour_rank > head_rank and not head_cur.is_tail:
                self.tour = [replace(p, is_tail=True) for p in self.tour]
            return False

        # v11a.13 F1r helpers (reached only when last_call_enabled). Inputs are live planner state only: the
        # tour poses and their assigned target patches, the directional seen memory, the current planner graph
        # (`_head_cost_s` / `_geo_leg_m`), the caller's pure `candidate_ok_fn` and the mission-clock
        # `remaining_time_s` that also sets `eff_bud`.
        def _f1r_unseen_t1(p_u: NflbPose) -> dict:
            """Weights of the still-unseen Tier-1 patches actually assigned to this stop, keyed by a distinct
            patch identity (face bin + exact observation cells). Two different patches never merge, even when
            their rounded centres and face bins agree; the same patch listed twice counts once."""
            out_u: dict = {}
            if bool(getattr(p_u, "is_verify", False)):
                return out_u
            for tp_u in p_u.target_patches:
                if int(tp_u.tier) != 1 or self.is_patch_seen(tp_u):
                    continue
                pid_u = (int(tp_u.face_bin), tuple(sorted((int(c[0]), int(c[1])) for c in tp_u.cell_keys)))
                out_u.setdefault(pid_u, float(tp_u.weight))
            return out_u

        def _f1r_xy(p_x: NflbPose) -> tuple[float, float]:
            return (round(float(p_x.xy[0]), 2), round(float(p_x.xy[1]), 2))

        def _f1r_pose_ok(p_v: NflbPose) -> bool:
            """Side-effect-free candidate validity for ranking: the planner's own continuous clearance on the
            reachable free mask, then the caller's pure `candidate_ok_fn`. The live `goal_filter_fn` /
            `post_select_filter_fn` are never called here, because they may log or set blocking state."""
            fm_v = _get_free_mask()
            if not np.any(fm_v):
                return False
            xy_v = np.array([[p_v.xy[0], p_v.xy[1]]], dtype=np.float64)
            clr_v = float(
                continuous_min_rect_clearance_m(
                    xy_v, fm_v, resolution, origin, search_radius_m=min_clr + float(resolution)
                )[0]
            )
            if clr_v < min_clr - 1e-9:
                return False
            return True if candidate_ok_fn is None else bool(candidate_ok_fn(p_v))

        def _f1r_take_head(idx_m: int, cost_m: float) -> NflbPose:
            """Move tour[idx_m] to the head, then re-chain the contiguous PREFIX from it on the current graph.
            Stops that no longer fit `eff_bud` are demoted to TAIL, never deleted (Stage 3 semantics)."""
            p_m = replace(self.tour.pop(idx_m), is_tail=False, was_prefix_inf=False)
            self.tour.insert(0, p_m)
            cum_m = float(cost_m)
            in_pref_m = True
            for idx_r in range(1, len(self.tour)):
                p_r = self.tour[idx_r]
                if in_pref_m and not p_r.is_tail:
                    leg_rs = self.stop_fixed_s + self.travel_s_per_m * _geo_leg_m(self.tour[idx_r - 1].xy, p_r.xy)
                    if math.isfinite(leg_rs) and cum_m + leg_rs <= eff_bud + 1e-6:
                        cum_m += leg_rs
                        continue
                in_pref_m = False
                if not p_r.is_tail:
                    self.tour[idx_r] = replace(p_r, is_tail=True, was_prefix_inf=False)
            self.last_best_effort = False
            self.last_pose_is_tail = False
            self.last_head_cost_s = float(cost_m)
            self.last_tour_est_s = float(cum_m)
            return p_m

        def _f1r_last_call(sel: NflbPose, rem_f: float, pref_f: int, trigger: str) -> NflbPose:
            """Endgame: dispatch the single stop with the best Σw(unseen T1) / ETA, where ETA is the planner's own
            current-graph cost from the robot. Only stops with ETA <= min(R - margin, eff_bud) count, so a
            switched head always fits the NFLB net budget. Ties go to tour order (the head wins a tie).

            Guard (post-review fix 6, w10.md §22): a caller that restricts goals (`goal_filter_fn` /
            `post_select_filter_fn`) but supplies no pure `candidate_ok_fn` cannot have an alternative checked
            against its own filter, so the validated Stage 3 head is kept (`keep_unverified`) and no alternative is
            ranked."""
            cap_s = min(rem_f - float(self.last_call_margin_s), float(eff_bud))
            if candidate_ok_fn is None and (goal_filter_fn is not None or post_select_filter_fn is not None):
                g_c, g_fin = _head_cost_s(sel)
                g_eta = float(g_c) if (g_fin and math.isfinite(g_c)) else None
                self.last_f1_events.append({
                    "event": "nflb_last_call",
                    "reason": "filter_without_candidate_ok_fn",
                    "rule": "ratio",
                    "trigger": trigger,
                    "remaining_time_s": round(rem_f, 1),
                    "cap_s": round(cap_s, 1),
                    "prefix_len": int(pref_f),
                    "feasible": None,
                    "prev_x": _f1r_xy(sel)[0],
                    "prev_y": _f1r_xy(sel)[1],
                    "prev_w_t1": round(float(sum(_f1r_unseen_t1(sel).values())), 2),
                    "prev_eta_s": round(g_eta, 1) if g_eta is not None else None,
                    "action": "keep_unverified",
                })
                return sel
            cands: list[tuple[int, NflbPose, float, float]] = []
            for idx_c, p_c in enumerate(self.tour):
                if self._is_pose_done(p_c):
                    continue
                w_c = float(sum(_f1r_unseen_t1(p_c).values()))
                if w_c <= 1e-9:
                    continue
                c_c, fin_c = _head_cost_s(p_c)
                if not (fin_c and math.isfinite(c_c) and c_c <= cap_s + 1e-6):
                    continue
                if not _f1r_pose_ok(p_c):
                    continue
                cands.append((idx_c, p_c, w_c, float(c_c)))
            sel_w = float(sum(_f1r_unseen_t1(sel).values()))
            sel_c, sel_fin = _head_cost_s(sel)
            sel_eta = float(sel_c) if (sel_fin and math.isfinite(sel_c)) else None
            rec = {
                "event": "nflb_last_call",
                "reason": "last_call",
                "rule": "ratio",
                "trigger": trigger,
                "remaining_time_s": round(rem_f, 1),
                "cap_s": round(cap_s, 1),
                "prefix_len": int(pref_f),
                "feasible": len(cands),
                "prev_x": _f1r_xy(sel)[0],
                "prev_y": _f1r_xy(sel)[1],
                "prev_w_t1": round(sel_w, 2),
                "prev_eta_s": round(sel_eta, 1) if sel_eta is not None else None,
                "prev_score": round(sel_w / max(sel_eta, 1e-6), 4) if sel_eta is not None else None,
            }
            if not cands:
                rec["action"] = "no_feasible"
                self.last_f1_events.append(rec)
                return sel
            best = max(cands, key=lambda t: (t[2] / max(t[3], 1e-6), -t[0]))
            pick = int(best[0])
            rec.update(
                action=("keep" if pick == 0 else "switch"),
                x=_f1r_xy(best[1])[0],
                y=_f1r_xy(best[1])[1],
                tier=int(best[1].tier),
                rank=pick,
                w_t1=round(best[2], 2),
                eta_s=round(best[3], 1),
                score=round(best[2] / max(best[3], 1e-6), 4),
            )
            self.last_f1_events.append(rec)
            if pick == 0:
                return sel
            return _f1r_take_head(pick, best[3])

        def _f1r_reselect(sel: NflbPose) -> NflbPose:
            """Last-call trigger: remaining <= last_call_remaining_s (120 s) or PREFIX <= 1."""
            if not self.tour or self.tour[0] is not sel or remaining_time_s is None or eff_bud is None:
                return sel
            rem_f = float(remaining_time_s)
            pref_f = sum(1 for p in self.tour if not p.is_tail)
            if rem_f <= float(self.last_call_remaining_s) + 1e-9:
                return _f1r_last_call(sel, rem_f, pref_f, "remaining")
            if pref_f <= 1:
                return _f1r_last_call(sel, rem_f, pref_f, "prefix")
            return sel

        # Stage 3 (SINGLE FINAL STEP — no early return can bypass it):
        # Always recompute current-graph geodesic cost from robot_xy for head and remaining
        # PREFIX stops on EVERY call, then enforce affordable-first precedence and reachability
        # (including in best-effort fallback) before returning.
        selected_pose: Optional[NflbPose] = None
        if self.tour and eff_bud is not None:
            self.last_budget_s = float(eff_bud)
            self.last_remaining_time_s = float(remaining_time_s)
            for _attempt in range(2):
                while self.tour and self._is_pose_done(self.tour[0]):
                    self.tour.pop(0)
                if not self.tour:
                    if not did_replan:
                        _do_plan("tier_completed")
                        did_replan = True
                        full_planned_no_keep = True
                        continue
                    break

                if self.prefix_cliff_guard_enabled:
                    # W5 Fix 1: demote any transiently disconnected PREFIX head(s) individually
                    # (preserving remaining PREFIX stops instead of collapsing the whole PREFIX).
                    while self.tour and not self.tour[0].is_tail:
                        if self._is_pose_done(self.tour[0]):
                            self.tour.pop(0)
                            continue
                        _, head_fin_chk = _head_cost_s(self.tour[0])
                        if not head_fin_chk:
                            bad_h = replace(self.tour.pop(0), is_tail=True, was_prefix_inf=True)
                            p_end_h = next((i for i, p in enumerate(self.tour) if p.is_tail), len(self.tour))
                            self.tour.insert(p_end_h, bad_h)
                            continue
                        break
                    if not self.tour:
                        if not did_replan:
                            _do_plan("tier_completed")
                            did_replan = True
                            full_planned_no_keep = True
                            continue
                        break

                if self.t1_strict_stage3 and _o1_ensure_highest_achievable_rank(
                    can_replan=(not did_replan),
                    just_full_planned=full_planned_no_keep,
                ):
                    did_replan = True
                    full_planned_no_keep = True
                    continue

                head = self.tour[0]
                if not head.is_tail:
                    head_est, head_fin = _head_cost_s(head)
                    if not head_fin:
                        # Disconnected head (pinch/barrier): demote prefix -> tail (0 face deletion)
                        # and fall through to reachable-only affordable-first / best-effort selection.
                        self.tour = [replace(p, is_tail=True) for p in self.tour]
                    elif head_est > eff_bud + 1e-6:
                        if not did_replan:
                            _do_plan("budget_trim")
                            did_replan = True
                            full_planned_no_keep = True
                            continue
                        # Already replanned and head still exceeds net budget: demote prefix -> tail
                        # and fall through to affordable-first scan below.
                        self.tour = [replace(p, is_tail=True) for p in self.tour]
                    else:
                        # Recompute EVERY remaining prefix leg on the CURRENT planner graph so newly
                        # appearing barriers never leave stale costs; demote overflow in place (0 deletion).
                        if self.prefix_cliff_guard_enabled:
                            prefix_kept: list[NflbPose] = [head]
                            transient_inf_tail: list[NflbPose] = []
                            other_tail: list[NflbPose] = []
                            cum_s = float(head_est)
                            prev_valid_xy = head.xy
                            in_prefix = True
                            for idx_t in range(1, len(self.tour)):
                                p_t = self.tour[idx_t]
                                if p_t.is_tail:
                                    if p_t.was_prefix_inf:
                                        transient_inf_tail.append(p_t)
                                    else:
                                        other_tail.append(p_t)
                                    continue
                                if in_prefix:
                                    leg_m = _geo_leg_m(prev_valid_xy, p_t.xy)
                                    leg_s = self.stop_fixed_s + self.travel_s_per_m * leg_m
                                    if not math.isfinite(leg_s):
                                        # W5 Fix 1: demote ONLY this disconnected stop; continue
                                        # chaining from prev_valid_xy without collapsing downstream PREFIX.
                                        transient_inf_tail.append(replace(p_t, is_tail=True, was_prefix_inf=True))
                                    elif cum_s + leg_s <= eff_bud + 1e-6:
                                        cum_s += leg_s
                                        prev_valid_xy = p_t.xy
                                        prefix_kept.append(p_t)
                                    else:
                                        # Genuine cumulative budget overflow
                                        in_prefix = False
                                        other_tail.append(replace(p_t, is_tail=True, was_prefix_inf=False))
                                else:
                                    other_tail.append(replace(p_t, is_tail=True, was_prefix_inf=False))

                            # Re-admit any previously-PREFIX stop that was transiently inf and is now finite again
                            if transient_inf_tail:
                                still_inf_tail: list[NflbPose] = []
                                for p_inf in transient_inf_tail:
                                    if self._is_pose_done(p_inf):
                                        continue
                                    _, fin_inf = _head_cost_s(p_inf)
                                    if (not fin_inf) or (not _is_pose_valid(p_inf)):
                                        still_inf_tail.append(p_inf)
                                        continue
                                    best_pos = -1
                                    best_delta = float("inf")
                                    for pos in range(1, len(prefix_kept) + 1):
                                        if pos == len(prefix_kept):
                                            dm = _geo_leg_m(prefix_kept[-1].xy, p_inf.xy)
                                            ds = self.stop_fixed_s + self.travel_s_per_m * dm
                                        else:
                                            d_a = _geo_leg_m(prefix_kept[pos - 1].xy, p_inf.xy)
                                            d_b = _geo_leg_m(p_inf.xy, prefix_kept[pos].xy)
                                            d_ab = _geo_leg_m(prefix_kept[pos - 1].xy, prefix_kept[pos].xy)
                                            if math.isfinite(d_a) and math.isfinite(d_b) and math.isfinite(d_ab):
                                                ds = self.stop_fixed_s + self.travel_s_per_m * max(0.0, d_a + d_b - d_ab)
                                            else:
                                                ds = float("inf")
                                        if math.isfinite(ds) and ds + 1e-6 < best_delta:
                                            best_delta = ds
                                            best_pos = pos
                                    if best_pos >= 1 and cum_s + best_delta <= eff_bud + 1e-6:
                                        trial_pref = (
                                            prefix_kept[:best_pos]
                                            + [replace(p_inf, is_tail=False, was_prefix_inf=False)]
                                            + prefix_kept[best_pos:]
                                        )
                                        t_sum = float(head_est)
                                        ok_sum = True
                                        for a_p, b_p in zip(trial_pref, trial_pref[1:]):
                                            lm = _geo_leg_m(a_p.xy, b_p.xy)
                                            if not math.isfinite(lm):
                                                ok_sum = False
                                                break
                                            t_sum += self.stop_fixed_s + self.travel_s_per_m * lm
                                        if ok_sum and t_sum <= eff_bud + 1e-6:
                                            prefix_kept = trial_pref
                                            cum_s = t_sum
                                        else:
                                            other_tail.append(replace(p_inf, is_tail=True, was_prefix_inf=False))
                                    else:
                                        other_tail.append(replace(p_inf, is_tail=True, was_prefix_inf=False))
                                transient_inf_tail = still_inf_tail
                            # Keep PREFIX strictly contiguous at front of self.tour (0 face deletion)
                            self.tour = prefix_kept + transient_inf_tail + other_tail
                        else:
                            cum_s = float(head_est)
                            in_prefix = True
                            for idx_t in range(1, len(self.tour)):
                                p_t = self.tour[idx_t]
                                if in_prefix and not p_t.is_tail:
                                    leg_m = _geo_leg_m(self.tour[idx_t - 1].xy, p_t.xy)
                                    leg_s = self.stop_fixed_s + self.travel_s_per_m * leg_m
                                    if math.isfinite(leg_s) and cum_s + leg_s <= eff_bud + 1e-6:
                                        cum_s += leg_s
                                    else:
                                        in_prefix = False
                                        self.tour[idx_t] = replace(p_t, is_tail=True)
                                elif not in_prefix and not p_t.is_tail:
                                    self.tour[idx_t] = replace(p_t, is_tail=True)
                        selected_pose = self.tour[0]
                        self.last_best_effort = False
                        self.last_pose_is_tail = False
                        self.last_tour_est_s = float(cum_s)
                        self.last_head_cost_s = float(head_est)
                        break

                if self.tour and self.tour[0].is_tail:
                    # Scan EVERY unseen pose in self.tour on the CURRENT planner graph ONLY
                    # (no Euclidean pre-screen): any reachable affordable stop within the highest
                    # priority reachable tier (or all tiers when t1_strict_stage3=False) ALWAYS
                    # preempts best-effort.
                    min_req_rank = -1
                    if self.t1_strict_stage3:
                        for pj_chk in self.tour:
                            if self._is_pose_done(pj_chk):
                                continue
                            _, fin_chk = _head_cost_s(pj_chk)
                            if fin_chk and _is_pose_valid(pj_chk):
                                r_chk = _tier_rank(pj_chk)
                                if r_chk > min_req_rank:
                                    min_req_rank = r_chk
                                    if min_req_rank == 2:
                                        break

                    use_tier_key = bool(self.tier2_in_tail_enabled or self.t1_strict_stage3 or self.verify_weak_seen_enabled)
                    best_aff_idx = -1
                    best_aff_key = (
                        (-1, -1.0, -1.0, -float("inf"))
                        if use_tier_key
                        else (-1.0, -1.0, -float("inf"))
                    )
                    best_aff_est = 0.0
                    for idx_j, pj in enumerate(self.tour):
                        if self._is_pose_done(pj):
                            continue
                        if min_req_rank >= 0 and _tier_rank(pj) < min_req_rank:
                            continue
                        g_j, fin_j = _head_cost_s(pj)
                        if not (fin_j and math.isfinite(g_j) and g_j <= eff_bud + 1e-6):
                            continue
                        if not _is_pose_valid(pj):
                            continue
                        if use_tier_key:
                            kj = (_tier_rank(pj), pj.weighted_yield / max(g_j, 1.0), pj.weighted_yield, -g_j)
                        else:
                            kj = (pj.weighted_yield / max(g_j, 1.0), pj.weighted_yield, -g_j)
                        if kj > best_aff_key:
                            best_aff_key = kj
                            best_aff_idx = idx_j
                            best_aff_est = g_j
                    if best_aff_idx >= 0:
                        if best_aff_idx == 0:
                            self.tour[0] = replace(self.tour[0], is_tail=False, was_prefix_inf=False)
                        else:
                            promoted = replace(self.tour.pop(best_aff_idx), is_tail=False, was_prefix_inf=False)
                            self.tour.insert(0, promoted)
                        selected_pose = self.tour[0]
                        self.last_best_effort = False
                        self.last_pose_is_tail = False
                        self.last_tour_est_s = float(best_aff_est)
                        self.last_head_cost_s = float(best_aff_est)
                        if self.last_replan_reason == "best_effort":
                            self.last_replan_reason = "budget_promote"
                        break
                    # No affordable stop remains anywhere in self.tour while mission time > 0:
                    # drop only completed (all-seen) front poses, then pick the best valid REACHABLE
                    # (finite current-graph cost) pose for best-effort. Disconnected poses stay in the
                    # tail (never deleted) and are NEVER dispatched; if none is reachable, replan once
                    # and return None if still unreachable.
                    while self.tour and self._is_pose_done(self.tour[0]):
                        self.tour.pop(0)
                    be_idx = -1
                    be_cost_s = float("inf")
                    be_best_key = None
                    for idx_b, pb in enumerate(self.tour):
                        if self._is_pose_done(pb):
                            continue
                        c_b, fin_b = _head_cost_s(pb)
                        if not (fin_b and math.isfinite(c_b)):
                            continue
                        if not _is_pose_valid(pb):
                            continue
                        if self.t1_strict_stage3:
                            kb = (_tier_rank(pb), pb.weighted_yield / max(c_b, 1.0), -c_b)
                            if be_best_key is None or kb > be_best_key:
                                be_best_key = kb
                                be_idx = idx_b
                                be_cost_s = float(c_b)
                        else:
                            be_idx = idx_b
                            be_cost_s = float(c_b)
                            break
                    if be_idx >= 0:
                        if be_idx > 0:
                            chosen_be = self.tour.pop(be_idx)
                            self.tour.insert(0, chosen_be)
                        selected_pose = self.tour[0]
                        self.last_best_effort = True
                        self.last_pose_is_tail = True
                        self.last_replan_reason = "best_effort"
                        self.last_tour_est_s = float(be_cost_s)
                        self.last_head_cost_s = float(be_cost_s)
                        break
                    if not did_replan:
                        _do_plan("pose_unreachable")
                        did_replan = True
                        full_planned_no_keep = True
                        continue
                    selected_pose = None
                    break

            if selected_pose is not None and self.last_call_enabled:
                selected_pose = _f1r_reselect(selected_pose)
            self.last_prefix_len = sum(1 for p in self.tour if not p.is_tail)
            self.last_tail_len = len(self.tour) - self.last_prefix_len
            if selected_pose is None:
                self.last_best_effort = False
                self.last_pose_is_tail = False
                self.last_tour_est_s = 0.0
                self.last_head_cost_s = 0.0
        elif self.tour:
            for _attempt in range(2):
                while self.tour and self._is_pose_done(self.tour[0]):
                    self.tour.pop(0)
                if not self.tour:
                    if not did_replan:
                        _do_plan("tier_completed")
                        did_replan = True
                        full_planned_no_keep = True
                        continue
                    break
                if self.t1_strict_stage3 and _o1_ensure_highest_achievable_rank(
                    can_replan=(not did_replan),
                    just_full_planned=full_planned_no_keep,
                ):
                    did_replan = True
                    full_planned_no_keep = True
                    continue
                reach_idx = -1
                reach_cost = float("inf")
                reach_rank = -1
                for idx_r, pr in enumerate(self.tour):
                    if self._is_pose_done(pr):
                        continue
                    c_r, fin_r = _head_cost_s(pr)
                    if not (fin_r and math.isfinite(c_r)):
                        continue
                    if not _is_pose_valid(pr):
                        continue
                    if self.t1_strict_stage3:
                        rk_r = _tier_rank(pr)
                        if rk_r > reach_rank:
                            reach_rank = rk_r
                            reach_idx = idx_r
                            reach_cost = float(c_r)
                            if reach_rank == 2:
                                break
                    else:
                        reach_idx = idx_r
                        reach_cost = float(c_r)
                        break
                if reach_idx >= 0:
                    if reach_idx > 0:
                        chosen_r = self.tour.pop(reach_idx)
                        self.tour.insert(0, chosen_r)
                    selected_pose = self.tour[0]
                    self.last_head_cost_s = float(reach_cost)
                    break
                if not did_replan:
                    _do_plan("pose_unreachable")
                    did_replan = True
                    full_planned_no_keep = True
                    continue
                selected_pose = None
                break
            self.last_best_effort = False
            self.last_pose_is_tail = False
            self.last_prefix_len = len(self.tour) if selected_pose is not None else 0
            self.last_tail_len = 0 if selected_pose is not None else len(self.tour)

        if selected_pose is not None:
            if self.tier2_in_tail_enabled:
                _ensure_tier2_tail_reserve(protect_head_p=True, update_stats=False)
                self.active_tier = int(selected_pose.tier)
            if self.yaw_departure_opt_enabled and self.heading_set_cover_enabled:
                next_xy_c3 = self.next_tour_xy(exclude_pose=selected_pose)
                opt_yaw = self.optimize_stop_yaw(
                    selected_pose,
                    approach_from_xy=robot_xy,
                    next_xy=next_xy_c3,
                    half_fov_rad=half_fov_rad,
                    grid=grid,
                    resolution=resolution,
                    origin=origin,
                    raised_z_min=raised_z_min,
                    camera_k=camera_k,
                    width_px=width_px,
                    height_px=height_px,
                )
                if abs(float(wrap_angle(opt_yaw - float(selected_pose.yaw)))) > 1e-6:
                    selected_pose = replace(selected_pose, yaw=float(opt_yaw))
                    if self.tour and self.tour[0].xy == selected_pose.xy:
                        self.tour[0] = selected_pose
            self._empty_plan_cache = None
        else:
            self._empty_plan_cache = (empty_key, (float(now_s) if now_s is not None else None))
        if yaw_guard is not None and selected_pose is not None:
            # Price alternatives to the validated O1/F1 head. Keep reachability,
            # rank recovery and hard budget feasibility on the current graph.
            selected_pose = yaw_guard.select(
                self, selected_pose, _head_cost_s, _f1r_pose_ok, _tier_rank, _f1r_take_head,
                eff_bud, remaining_time_s, grid, resolution, origin, scene_grid, raised_z_min, raw_mk,
                half_fov_rad, camera_k, width_px, height_px, heartbeat,
                can_switch=candidate_ok_fn is not None or (goal_filter_fn is None and post_select_filter_fn is None),
            )
        if streak_hook is not None and selected_pose is not None:
            def promote(idx, seconds):
                candidate = self.tour[idx]
                if self.yaw_departure_opt_enabled and self.heading_set_cover_enabled:
                    yaw = self.optimize_stop_yaw(
                        candidate, approach_from_xy=robot_xy, next_xy=self.next_tour_xy(exclude_pose=candidate),
                        half_fov_rad=half_fov_rad, grid=grid, resolution=resolution, origin=origin,
                        raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
                    )
                    if not math.isfinite(yaw):
                        raise ValueError("invalid K3 heading")
                    candidate = replace(candidate, yaw=float(yaw))
                # Preview the same budget rechaining as F1r. No tour or cost changes
                # escape this call until the corresponding goal has been accepted.
                fields = ("last_head_cost_s", "last_tour_est_s", "last_best_effort", "last_pose_is_tail",
                          "last_prefix_len", "last_tail_len", "active_tier")
                before = {key: getattr(self, key) for key in fields}
                original, poses = self.tour, tuple(self.tour)
                self.tour = original.copy()
                try:
                    if eff_bud is not None:
                        self.tour[idx] = candidate
                        chosen = _f1r_take_head(idx, seconds)
                        self.last_prefix_len = sum(not p.is_tail for p in self.tour)
                        self.last_tail_len = len(self.tour) - self.last_prefix_len
                    else:
                        chosen = candidate
                        self.tour.pop(idx)
                        self.tour.insert(0, chosen)
                        self.last_head_cost_s = seconds
                    self.active_tier = int(chosen.tier)
                    proposed = self.tour
                    after = {key: getattr(self, key) for key in fields}
                finally:
                    self.tour = original
                    for key, value in before.items():
                        setattr(self, key, value)

                def commit():
                    # A late acceptance must never replace a newer plan.
                    if (self.tour is original and len(original) == len(poses)
                            and all(a is b for a, b in zip(original, poses, strict=True))):
                        self.tour = proposed
                        for key, value in after.items():
                            setattr(self, key, value)

                return chosen, commit

            streak_budget = eff_bud
            if self.last_call_enabled and self.last_f1_events and eff_bud is not None:
                streak_budget = min(eff_bud, float(remaining_time_s) - self.last_call_margin_s)
            streak_hook(selected_pose, _head_cost_s, _f1r_pose_ok, _tier_rank, promote, streak_budget)
        return selected_pose

    def next_tour_xy(
        self,
        *,
        exclude_pose: Optional[NflbPose] = None,
    ) -> Optional[tuple[float, float]]:
        """Return `(x, y)` of the next undone pose in `self.tour` after `exclude_pose`."""
        ex_xy = exclude_pose.xy if exclude_pose is not None else None
        for p in self.tour:
            if exclude_pose is not None and (
                p is exclude_pose
                or (ex_xy is not None and math.hypot(float(p.xy[0]) - float(ex_xy[0]), float(p.xy[1]) - float(ex_xy[1])) <= 1e-3)
            ):
                continue
            if self._is_pose_done(p):
                continue
            return (float(p.xy[0]), float(p.xy[1]))
        return None

    def optimize_stop_yaw(
        self,
        pose: NflbPose,
        *,
        approach_from_xy: Optional[Sequence[float]] = None,
        next_xy: Optional[Sequence[float]] = None,
        half_fov_rad: float = math.radians(30.0),
        inner_margin_rad: float = math.radians(5.0),
        grid: Optional[np.ndarray] = None,
        resolution: Optional[float] = None,
        origin=None,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        yaw_bias=None,
    ) -> float:
        """C3(a): Choose `goal.yaw` inside the stop's 100%-readable single-heading interval
        (with `inner_margin_rad` = 5 deg inner FOV margin) minimizing approach + departure turn.

        Every target patch is verified against `quad_readable_mask` and optical-center FOV
        (plus height-resolved optical-center LOS when `raised_z_min` is provided). Falls back
        to `pose.yaw` for multi-heading stops or if no candidate passes all readability checks.
        """
        px_r, py_r = float(pose.xy[0]), float(pose.xy[1])
        is_verify_pose = bool(getattr(pose, "is_verify", False))
        unseen_patches: list[NflbPatch] = [
            p for p in pose.target_patches
            if not (self.is_patch_clean_seen(p) if is_verify_pose else self.is_patch_seen(p))
        ]
        if not unseen_patches:
            return float(pose.yaw)

        approach_yaw: Optional[float] = None
        if approach_from_xy is not None:
            dx_a = px_r - float(approach_from_xy[0])
            dy_a = py_r - float(approach_from_xy[1])
            if math.hypot(dx_a, dy_a) > 0.05:
                approach_yaw = math.atan2(dy_a, dx_a)
        depart_yaw: Optional[float] = None
        if next_xy is not None:
            dx_d = float(next_xy[0]) - px_r
            dy_d = float(next_xy[1]) - py_r
            if math.hypot(dx_d, dy_d) > 0.05:
                depart_yaw = math.atan2(dy_d, dx_d)
        if approach_yaw is None and depart_yaw is None:
            return float(pose.yaw)

        fx, _fy, cx_px, _cy_px, w_px, _h_px = _camera_intrinsics(camera_k, width_px, height_px)
        phys_hf_margin = min(
            math.atan(max(1.0, cx_px - FOV_MARGIN_PX) / fx),
            math.atan(max(1.0, (w_px - cx_px) - FOV_MARGIN_PX) / fx),
        )
        base_hf = max(math.radians(5.0), min(float(half_fov_rad), phys_hf_margin - math.radians(1.0)))
        inner_hf = base_hf - max(0.0, float(inner_margin_rad))
        if inner_hf <= math.radians(2.0):
            return float(pose.yaw)

        # Compute base-centered optical spans of all unseen patches and find widest circular
        # search bracket [L, R] covering every patch. Slightly pad the search bracket by 3 deg
        # (up to base_hf) to account for optical-centre parallax; exact `inner_hf` FOV margin
        # is still enforced from the real `_camera_xy_for_yaw(yaw_c)` on every candidate.
        search_hf = min(base_hf, inner_hf + math.radians(3.0))
        spans: list[tuple[float, float]] = []
        for p in unseen_patches:
            bc, pad = _patch_optical_span(p, (px_r, py_r), self.patch_size_m, self.marker_size_m)
            if pad > search_hf + 1e-12:
                return float(pose.yaw)
            spans.append((float(wrap_angle(bc)), float(pad)))
        spans.sort(key=lambda item: item[0])
        n_sp = len(spans)
        best_iv: Optional[tuple[float, float]] = None
        best_width = -1.0
        for s_idx in range(n_sp):
            unw = [
                (spans[(s_idx + k) % n_sp][0] + (2.0 * math.pi if (s_idx + k) >= n_sp else 0.0),
                 spans[(s_idx + k) % n_sp][1])
                for k in range(n_sp)
            ]
            min_lo = min(b - pad for b, pad in unw)
            max_hi = max(b + pad for b, pad in unw)
            if max_hi - min_lo <= 2.0 * search_hf + 1e-12:
                L = max_hi - search_hf
                R = min_lo + search_hf
                if L > R:
                    mid_lr = 0.5 * (L + R)
                    L = R = mid_lr
                w_iv = R - L
                if w_iv > best_width:
                    best_width = w_iv
                    best_iv = (L, R)
        if best_iv is None:
            return float(pose.yaw)

        L, R = best_iv
        mid_wrap = float(wrap_angle(0.5 * (L + R)))

        # Dense 5 mm planar sampling across [-s_max, +s_max] (81 pts on a 0.50 m patch /
        # 0.10 m marker), matching `arrival_scan_headings`, with ZERO pre-filtering: EVERY
        # sampled point of EVERY target patch must pass full `quad_readable_mask` AND
        # optical-centre LOS (`grid` + `raised_z_min`) at the candidate yaw.
        half_patch = max(0.5 * float(self.patch_size_m), 0.5 * float(self.marker_size_m))
        half_m = 0.5 * float(self.marker_size_m)
        s_max = max(0.0, half_patch - half_m)
        n_dense = max(1, int(round((2.0 * s_max) / 0.005)) + 1) if s_max > 1e-6 else 1
        s_grid = np.linspace(-s_max, s_max, n_dense, dtype=np.float64) if n_dense > 1 else np.array([0.0], dtype=np.float64)

        pts_chunks: list[np.ndarray] = []
        nrms_chunks: list[np.ndarray] = []
        patch_edges: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]] = []
        for p in unseen_patches:
            tx, ty = _patch_planar_tangent(p, (px_r, py_r))
            px, py = float(p.xy[0]), float(p.xy[1])
            nx_p, ny_p = float(p.normal[0]), float(p.normal[1])
            patch_edges.append((
                (px - half_patch * tx, py - half_patch * ty),
                (px, py),
                (px + half_patch * tx, py + half_patch * ty),
            ))
            pts_chunks.append(np.column_stack((px + s_grid * tx, py + s_grid * ty)))
            nrms_chunks.append(np.repeat(np.array([[nx_p, ny_p]], dtype=np.float64), len(s_grid), axis=0))

        all_pts = np.vstack(pts_chunks)
        all_nrms = np.vstack(nrms_chunks)
        if not len(all_pts):
            return float(pose.yaw)

        qrm_kw: dict = dict(
            max_range_m=self.max_range_m,
            max_incidence_deg=(
                min(self.max_incidence_deg, self.obs_max_incidence_deg)
                if self.obs_vfov_envelope_enabled
                else self.max_incidence_deg
            ),
            marker_size_m=self.marker_size_m,
            min_edge_px=self.min_edge_px,
            camera_k=camera_k,
            width_px=width_px,
            height_px=height_px,
        )
        if self.obs_vfov_envelope_enabled:
            qrm_kw["min_range_m"] = self.obs_min_range_m
            qrm_kw["marker_z_min_m"] = self.obs_marker_z_min_m
            qrm_kw["marker_z_max_m"] = self.obs_marker_z_max_m

        check_los = (
            grid is not None
            and resolution is not None
            and origin is not None
        )

        def _unwrap_into_iv(ang: float) -> Optional[float]:
            for shift in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
                v = float(ang) + shift
                if L - 1e-9 <= v <= R + 1e-9:
                    return max(L, min(R, v))
            return None

        cand_u: list[float] = [L, R, 0.5 * (L + R)]
        for ref_ang in (approach_yaw, depart_yaw, float(pose.yaw)):
            if ref_ang is not None:
                u_v = _unwrap_into_iv(ref_ang)
                if u_v is not None:
                    cand_u.append(u_v)
        if R - L > 1e-5:
            n_step = max(37, int(math.ceil(math.degrees(R - L) * 2.0)) + 1)
            cand_u.extend(float(v) for v in np.linspace(L, R, n_step))
            deg_lo = int(math.ceil(math.degrees(L)))
            deg_hi = int(math.floor(math.degrees(R)))
            for deg_v in range(deg_lo, deg_hi + 1):
                cand_u.append(math.radians(float(deg_v)))

        # Deduplicate and sort by (approach + departure turn, distance from midpoint) so the
        # first candidate that satisfies ALL readability + optical-centre LOS checks is optimal.
        ranked_cands: list[tuple[tuple[float, float], float]] = []
        seen_cands: set[int] = set()
        for u_val in cand_u:
            yaw_c = float(wrap_angle(u_val))
            q_bucket = int(round(yaw_c * 1e5))
            if q_bucket in seen_cands:
                continue
            seen_cands.add(q_bucket)
            turn_obj = 0.0
            if approach_yaw is not None:
                turn_obj += abs(float(wrap_angle(yaw_c - approach_yaw)))
            if depart_yaw is not None:
                turn_obj += abs(float(wrap_angle(depart_yaw - yaw_c)))
            cand_key = (round(turn_obj, 6), round(abs(float(wrap_angle(yaw_c - mid_wrap))), 6))
            ranked_cands.append((cand_key, yaw_c))
        ranked_cands.sort(key=lambda item: item[0])
        if yaw_bias is not None:
            ranked_cands = yaw_bias(ranked_cands)

        for _cand_key, yaw_c in ranked_cands:
            cam_c = _camera_xy_for_yaw((px_r, py_r), yaw_c)
            if not all(_segment_in_fov(e_lo, p_mid, e_hi, cam_c, yaw_c, inner_hf) for e_lo, p_mid, e_hi in patch_edges):
                continue
            qrm_ok = quad_readable_mask(cam_c, yaw_c, all_pts, all_nrms, **qrm_kw)
            if not bool(np.all(qrm_ok)):
                continue
            if is_verify_pose:
                clean_ok = quad_readable_mask(
                    cam_c, yaw_c, all_pts, all_nrms,
                    max_range_m=min(self.max_range_m, 3.2),
                    min_range_m=max(self.obs_min_range_m, 0.65),
                    max_incidence_deg=min(45.0, self.obs_max_incidence_deg),
                    marker_size_m=self.marker_size_m,
                    min_edge_px=self.min_edge_px,
                    marker_z_min_m=(self.obs_marker_z_min_m if self.obs_vfov_envelope_enabled else None),
                    marker_z_max_m=(self.obs_marker_z_max_m if self.obs_vfov_envelope_enabled else None),
                    camera_k=camera_k,
                    width_px=width_px,
                    height_px=height_px,
                    margin_px=96.0,
                )
                if not bool(np.all(clean_ok)):
                    continue
            if check_los:
                p0_all = np.repeat(np.array([[cam_c[0], cam_c[1]]], dtype=np.float64), len(all_pts), axis=0)
                los_all = _batch_los_clear(
                    grid, float(resolution), origin, p0_all, all_pts,
                    target_normals=all_nrms,
                    raised_z_min=raised_z_min,
                )
                if not bool(np.all(los_all)):
                    continue
            return float(yaw_c)

        return float(pose.yaw)

    def _append_t3_opportunistic_heading(
        self,
        pose: NflbPose,
        robot_xy: Sequence[float],
        robot_yaw: float,
        follow_headings: list[float],
        *,
        grid: Optional[np.ndarray] = None,
        resolution: Optional[float] = None,
        origin=None,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        scan_w: float = 0.53,
        max_extra_turn_s: float = 2.5,
        depart_bearing: Optional[float] = None,
    ) -> list[float]:
        """W5 Fix 2 (bounded): optionally add AT MOST 1 extra T3 heading (<= 2.5 s extra turn).

        Only considers unseen Tier-1 compact/shadow patches assigned to OTHER tour stops
        (prioritizing TAIL stops) that are LOS-clear and readable from `robot_xy` while
        preserving all core T3 headings, order, and >= 0.075 rad step constraints.
        """
        if (not self.t3_opportunistic_heading_enabled
                or bool(getattr(pose, "is_verify", False))
                or grid is None
                or resolution is None
                or origin is None
                or not self.tour):
            return follow_headings

        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        ryaw = float(robot_yaw)
        own_keys = {self._patch_key(tp) for tp in pose.target_patches}
        opp_map: dict[tuple[int, int, int], tuple[NflbPatch, bool]] = {}
        for p_other in self.tour:
            if p_other is pose:
                continue
            if math.hypot(float(p_other.xy[0]) - float(pose.xy[0]), float(p_other.xy[1]) - float(pose.xy[1])) <= 0.05:
                continue
            if int(p_other.tier) != 1 or bool(getattr(p_other, "is_verify", False)):
                continue
            other_is_tail = bool(p_other.is_tail)
            for tp in p_other.target_patches:
                if int(tp.tier) != 1 or str(getattr(tp, "kind", "")) not in ("compact", "shadow"):
                    continue
                if self.is_patch_seen(tp):
                    continue
                pk = self._patch_key(tp)
                if pk in own_keys:
                    continue
                prev_entry = opp_map.get(pk)
                if prev_entry is None:
                    opp_map[pk] = (tp, other_is_tail)
                elif other_is_tail and not prev_entry[1]:
                    opp_map[pk] = (prev_entry[0], True)
        if not opp_map:
            return follow_headings

        opp_items = list(opp_map.values())
        opp_pts = np.array([it[0].xy for it in opp_items], dtype=np.float64)
        opp_nrms = np.array([it[0].normal for it in opp_items], dtype=np.float64)

        opp_dir_ok, opp_dir_yaws = _batch_direct_readable_mask(
            (rx, ry), opp_pts, opp_nrms,
            max_range_m=self.max_range_m,
            max_incidence_deg=self.max_incidence_deg,
            marker_size_m=self.marker_size_m,
            min_edge_px=self.min_edge_px,
            camera_k=camera_k,
            width_px=width_px,
            height_px=height_px,
        )
        keep_dir = np.flatnonzero(opp_dir_ok)
        if not len(keep_dir):
            return follow_headings
        opp_items = [opp_items[int(i)] for i in keep_dir]
        opp_pts = opp_pts[keep_dir]
        opp_nrms = opp_nrms[keep_dir]
        opp_yaws = opp_dir_yaws[keep_dir]

        def _qrm_at(yaw_val: float, pts_arr: np.ndarray, nrms_arr: np.ndarray) -> np.ndarray:
            return quad_readable_mask(
                _camera_xy_for_yaw((rx, ry), yaw_val),
                float(yaw_val),
                pts_arr,
                nrms_arr,
                max_range_m=self.max_range_m,
                max_incidence_deg=self.max_incidence_deg,
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
            )

        def _optical_los_at(yaw_val: float, idx_arr: np.ndarray) -> np.ndarray:
            """Height-resolved LOS from the real optical centre `_camera_xy_for_yaw(yaw_val)`."""
            if not len(idx_arr):
                return np.empty(0, dtype=bool)
            cam_xy_h = _camera_xy_for_yaw((rx, ry), float(yaw_val))
            p0_h = np.repeat(np.array([[cam_xy_h[0], cam_xy_h[1]]], dtype=np.float64), len(idx_arr), axis=0)
            return _batch_los_clear(
                grid, float(resolution), origin, p0_h, opp_pts[idx_arr],
                target_normals=opp_nrms[idx_arr],
                raised_z_min=raised_z_min,
            )

        def _optical_readable_and_los_at(yaw_val: float) -> np.ndarray:
            cov_q = _qrm_at(yaw_val, opp_pts, opp_nrms)
            hit_q = np.flatnonzero(cov_q)
            if not len(hit_q):
                return cov_q
            los_q = _optical_los_at(yaw_val, hit_q)
            out_m = np.zeros(len(opp_items), dtype=bool)
            out_m[hit_q[los_q]] = True
            return out_m

        already_cov = _optical_readable_and_los_at(ryaw)
        for fh in follow_headings:
            already_cov |= _optical_readable_and_los_at(fh)
        rem_opp = np.flatnonzero(~already_cov)
        if not len(rem_opp):
            return follow_headings

        opp_items = [opp_items[int(i)] for i in rem_opp]
        opp_pts = opp_pts[rem_opp]
        opp_nrms = opp_nrms[rem_opp]
        opp_yaws = opp_yaws[rem_opp]
        opp_w = np.array([float(it[0].weight) for it in opp_items], dtype=np.float64)
        opp_tail = np.array([bool(it[1]) for it in opp_items], dtype=bool)

        min_step_opp = 0.075
        max_extra_turn_rad = max(0.0, float(max_extra_turn_s)) * max(float(scan_w), 0.1)

        def _seq_turn_rad(seq_h: Sequence[float]) -> float:
            if not seq_h:
                return 0.0
            tot_t = abs(float(wrap_angle(float(seq_h[0]) - ryaw)))
            for a_h, b_h in zip(seq_h, seq_h[1:]):
                tot_t += abs(float(wrap_angle(float(b_h) - float(a_h))))
            return tot_t

        def _seq_steps_ok(seq_h: Sequence[float]) -> bool:
            prev_h = ryaw
            for h_v in seq_h:
                if abs(float(wrap_angle(float(h_v) - prev_h))) < min_step_opp - 1e-6:
                    return False
                prev_h = float(h_v)
            return True

        base_turn_rad = _seq_turn_rad(follow_headings)
        existing_all = [ryaw] + list(follow_headings)
        cand_hs: list[float] = []
        for raw_y in opp_yaws.tolist():
            h_c = float(wrap_angle(raw_y))
            cand_hs.append(h_c)
            for ex in existing_all:
                if abs(float(wrap_angle(h_c - ex))) < min_step_opp:
                    cand_hs.append(float(wrap_angle(ex + min_step_opp + 0.005)))
                    cand_hs.append(float(wrap_angle(ex - min_step_opp - 0.005)))

        best_opp_key = None
        best_opp_seq: Optional[list[float]] = None
        for ch in cand_hs:
            if any(abs(float(wrap_angle(ch - ex))) < min_step_opp - 1e-6 for ex in existing_all):
                continue
            cov_m = _optical_readable_and_los_at(ch)
            if not np.any(cov_m):
                continue
            best_ins_key = None
            best_ins_turn = float("inf")
            best_ins_seq: Optional[list[float]] = None
            for ins_pos in range(len(follow_headings) + 1):
                trial_seq = follow_headings[:ins_pos] + [ch] + follow_headings[ins_pos:]
                if not _seq_steps_ok(trial_seq):
                    continue
                t_rad = _seq_turn_rad(trial_seq)
                dep_rad = (
                    0.65 * max(0.0, abs(float(wrap_angle(float(depart_bearing) - float(trial_seq[-1])))) - 0.65)
                    if (self.yaw_departure_opt_enabled and depart_bearing is not None and trial_seq)
                    else 0.0
                )
                ins_key = (round(t_rad + dep_rad, 6), round(t_rad, 6))
                if best_ins_key is None or ins_key < best_ins_key:
                    best_ins_key = ins_key
                    best_ins_turn = t_rad
                    best_ins_seq = trial_seq
            if best_ins_seq is None:
                continue
            delta_turn = best_ins_turn - base_turn_rad
            if delta_turn > max_extra_turn_rad + 1e-6:
                continue
            has_tail_hit = 1 if bool(np.any(opp_tail & cov_m)) else 0
            wy_hit = float(np.sum(opp_w[cov_m]))
            cnt_hit = int(np.count_nonzero(cov_m))
            cand_key = (has_tail_hit, round(wy_hit, 4), cnt_hit, -round(delta_turn, 6))
            if best_opp_key is None or cand_key > best_opp_key:
                best_opp_key = cand_key
                best_opp_seq = best_ins_seq

        return best_opp_seq if best_opp_seq is not None else follow_headings

    def _observe_model_mask(
        self,
        base_xy: Sequence[float],
        heading: float,
        pts: np.ndarray,
        nrm: np.ndarray,
        grid: np.ndarray,
        resolution: float,
        origin,
        *,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
    ) -> np.ndarray:
        """Which boundary-face points (`pts`, `nrm`: rows of `_extract_boundary_faces` rep_xy / rep_norm) the PRIMARY
        observe_camera pass marks seen from the camera of a robot at `base_xy` facing `heading`: the same
        quad_readable_mask gates (VFOV envelope when obs_vfov_envelope_enabled) and the same height-resolved LOS on
        the raw grid. Read-only (no dedup state, no seen update). Used by L2 and the L1 repair check."""
        h_val = float(heading)
        cam = _camera_xy_for_yaw((float(base_xy[0]), float(base_xy[1])), h_val)
        if self.obs_vfov_envelope_enabled:
            rd = quad_readable_mask(
                cam, h_val, pts, nrm,
                max_range_m=self.max_range_m,
                min_range_m=self.obs_min_range_m,
                max_incidence_deg=min(self.max_incidence_deg, self.obs_max_incidence_deg),
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                marker_z_min_m=self.obs_marker_z_min_m,
                marker_z_max_m=self.obs_marker_z_max_m,
                camera_k=camera_k, width_px=width_px, height_px=height_px,
            )
        else:
            rd = quad_readable_mask(
                cam, h_val, pts, nrm,
                max_range_m=self.max_range_m,
                max_incidence_deg=self.max_incidence_deg,
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                camera_k=camera_k, width_px=width_px, height_px=height_px,
            )
        rd = np.asarray(rd, dtype=bool).copy()
        sel = np.flatnonzero(rd)
        if len(sel):
            p0 = np.broadcast_to(np.array([[cam[0], cam[1]]], dtype=np.float64), (len(sel), 2))
            rd[sel] = _batch_los_clear(
                grid, float(resolution), origin, p0, pts[sel],
                target_normals=nrm[sel],
                stop_short_m=max(float(resolution) * 2.0, 0.10),
                raised_z_min=raised_z_min,
                cam_z_m=0.2435,
                target_z_m=0.30,
            )
        return rd

    def near_stop_merge_headings(
        self,
        pose: Optional[NflbPose],
        robot_xy: Sequence[float],
        robot_yaw: float,
        half_fov_rad: float,
        *,
        grid: Optional[np.ndarray] = None,
        resolution: Optional[float] = None,
        origin=None,
        scene_grid: Optional[np.ndarray] = None,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        map_key=None,
        existing_headings: Optional[Sequence[float]] = None,
        **_unused,
    ) -> list[float]:
        """L2 near-stop merge (`near_stop_merge_enabled`, default OFF): extra scan headings at the CURRENT stop.

        The next undone tour stop after `pose` is merged only when it is <= NEAR_STOP_MERGE_MAX_M away, is not a
        verify stop, and at most NEAR_STOP_MERGE_MAX_HEADINGS headings from `robot_xy` make EVERY one of its
        unseen target patches seen under the observe_camera model (primary quad_readable_mask gates + the
        height-resolved LOS of the same cells). Otherwise [] (the stop is visited as before). The stop is never
        popped here: it is skipped by next_pose only if the extra headings really mark it done, so a wrong
        prediction costs the extra headings, never a target. Live map / seen state only.

        `existing_headings` are the arrival scan headings already queued at this stop: the expected-seen mask
        starts from ALL of them, so nothing is added when they already complete the next stop's patches, and
        every returned heading adds observation cells and is needed (a heading whose removal still completes
        the patches is dropped)."""
        self.last_near_stop_merge = None
        if not self.near_stop_merge_enabled or grid is None or resolution is None or origin is None:
            return []
        rx, ry, ryaw = float(robot_xy[0]), float(robot_xy[1]), float(robot_yaw)
        if not (math.isfinite(rx) and math.isfinite(ry) and math.isfinite(ryaw)):
            return []
        nxt: Optional[NflbPose] = None
        ex_xy = pose.xy if pose is not None else None
        for p_t in self.tour:
            if pose is not None and (
                p_t is pose
                or (ex_xy is not None and math.hypot(float(p_t.xy[0]) - float(ex_xy[0]), float(p_t.xy[1]) - float(ex_xy[1])) <= 1e-3)
            ):
                continue
            if self._is_pose_done(p_t):
                continue
            nxt = p_t
            break
        if nxt is None or bool(getattr(nxt, "is_verify", False)):
            return []
        d_next = math.hypot(float(nxt.xy[0]) - rx, float(nxt.xy[1]) - ry)
        if not d_next <= NEAR_STOP_MERGE_MAX_M + 1e-9:
            return []
        unseen = [tp for tp in nxt.target_patches if not self.is_patch_seen(tp)]
        if not unseen:
            return []
        raw_mk = map_key if (scene_grid is None or scene_grid is grid) else (map_key, "raw")
        b = self._extract_boundary_faces(grid, resolution, origin, robot_xy=(rx, ry), map_key=raw_mk)
        if not len(b["rep_xy"]):
            return []
        rep_at = {
            (int(kx), int(ky), int(fb)): i
            for i, (kx, ky, fb) in enumerate(zip(b["rep_kx"].tolist(), b["rep_ky"].tolist(), b["rep_fbin"].tolist()))
        }
        need: list[tuple[list[int], int]] = []
        for tp in unseen:
            fb = int(tp.face_bin)
            keys = [(int(kx), int(ky), fb) for kx, ky in tp.cell_keys]
            req = (len(keys) + 1) // 2 - sum(1 for k in keys if k in self.seen_face_bins)   # is_patch_seen
            idx = [rep_at[k] for k in keys if k not in self.seen_face_bins and k in rep_at]
            if req <= 0:
                continue
            if len(idx) < req:
                return []
            need.append((idx, req))
        if not need:
            return []
        all_idx = sorted({i for idx, _ in need for i in idx})
        col = {i: j for j, i in enumerate(all_idx)}
        need_c = [(np.array([col[i] for i in idx], dtype=np.int64), req) for idx, req in need]
        pts = np.asarray(b["rep_xy"], dtype=np.float64)[all_idx]
        nrm = np.asarray(b["rep_norm"], dtype=np.float64)[all_idx]

        def _seen_mask(h_val: float) -> np.ndarray:
            return self._observe_model_mask(
                (rx, ry), h_val, pts, nrm, grid, resolution, origin,
                raised_z_min=raised_z_min, camera_k=camera_k, width_px=width_px, height_px=height_px,
            )

        def _n_done(mask: np.ndarray) -> int:
            return sum(1 for cols, req in need_c if int(np.count_nonzero(mask[cols])) >= req)

        base = np.zeros(len(pts), dtype=bool)
        for h_e in (existing_headings or ()):
            h_ef = float(h_e)
            if math.isfinite(h_ef):
                base |= _seen_mask(h_ef)
        if _n_done(base) == len(need_c):
            return []                                   # the queued arrival headings already complete it
        cands = sorted({round(math.atan2(float(py) - ry, float(px) - rx), 2) for px, py in pts})
        cov = {h: _seen_mask(float(h)) for h in cands}
        got = base.copy()
        chosen: list[float] = []
        for _ in range(NEAR_STOP_MERGE_MAX_HEADINGS):
            if _n_done(got) == len(need_c):
                break
            best_h = max(
                cands,
                key=lambda h: (_n_done(got | cov[h]), int(np.count_nonzero(cov[h] & ~got)),
                               -abs(float(wrap_angle(float(h) - ryaw))), -float(h)),
            )
            if not np.any(cov[best_h] & ~got):
                break
            chosen.append(float(best_h))
            got |= cov[best_h]
        if _n_done(got) < len(need_c):
            return []
        for h_c in list(chosen):                        # drop a heading the others (+ arrival) do not need
            rest = base.copy()
            for h_o in chosen:
                if h_o != h_c:
                    rest |= cov[h_o]
            if _n_done(rest) == len(need_c):
                chosen.remove(h_c)
        if len(chosen) == 2:
            def _turn(seq: list[float]) -> float:
                return abs(float(wrap_angle(seq[0] - ryaw))) + abs(float(wrap_angle(seq[1] - seq[0])))
            if _turn(chosen[::-1]) < _turn(chosen) - 1e-9:
                chosen = chosen[::-1]
        out = [float(wrap_angle(h)) for h in chosen]
        self.last_near_stop_merge = dict(
            next_x=round(float(nxt.xy[0]), 2), next_y=round(float(nxt.xy[1]), 2), dist_m=round(d_next, 3),
            patches=len(unseen), headings=len(out),
        )
        return out

    def arrival_scan_headings(
        self,
        pose: NflbPose,
        robot_xy: Sequence[float],
        robot_yaw: float,
        half_fov_rad: float,
        *,
        grid: Optional[np.ndarray] = None,
        resolution: Optional[float] = None,
        origin=None,
        scene_grid: Optional[np.ndarray] = None,
        raised_z_min: Optional[np.ndarray] = None,
        camera_k=None,
        width_px: Optional[int] = None,
        height_px: Optional[int] = None,
        map_key=None,
        scan_w: float = 0.53,
        next_xy: Optional[Sequence[float]] = None,
    ) -> list[float]:
        """Minimal-arc scan headings covering remaining unseen patches readable from `robot_xy`."""
        rx, ry = float(robot_xy[0]), float(robot_xy[1])
        eff_next_xy = next_xy
        if eff_next_xy is None and self.yaw_departure_opt_enabled:
            eff_next_xy = self.next_tour_xy(exclude_pose=pose)
        depart_bearing: Optional[float] = None
        if self.yaw_departure_opt_enabled and eff_next_xy is not None:
            dx_dep = float(eff_next_xy[0]) - rx
            dy_dep = float(eff_next_xy[1]) - ry
            if math.hypot(dx_dep, dy_dep) > 0.05:
                depart_bearing = math.atan2(dy_dep, dx_dep)
        is_verify_pose = bool(getattr(pose, "is_verify", False))
        unseen_patches: list[NflbPatch] = [
            p for p in pose.target_patches
            if not (self.is_patch_clean_seen(p) if is_verify_pose else self.is_patch_seen(p))
        ]
        if self.heading_set_cover_enabled:
            # T3: exact circular heading set cover strictly over unseen pose.target_patches only
            # (no scene_grid extra expansion, no hub_sweep hs_arc empty-gap splits),
            # preserving height-resolved raised_z_min optical LOS filtering when provided.
            if not unseen_patches:
                return self._append_t3_opportunistic_heading(
                    pose, (rx, ry), robot_yaw, [],
                    grid=grid, resolution=resolution, origin=origin,
                    raised_z_min=raised_z_min, camera_k=camera_k,
                    width_px=width_px, height_px=height_px, scan_w=scan_w,
                    depart_bearing=depart_bearing,
                )
            if grid is not None and resolution is not None and origin is not None:
                p0 = np.repeat(np.array([[rx, ry]], dtype=np.float64), len(unseen_patches), axis=0)
                p1 = np.array([p.xy for p in unseen_patches], dtype=np.float64)
                nrm = np.array([p.normal for p in unseen_patches], dtype=np.float64)
                los_ok = _batch_los_clear(
                    grid, float(resolution), origin, p0, p1,
                    target_normals=nrm,
                    raised_z_min=raised_z_min,
                )
                unseen_patches = [p for p, ok in zip(unseen_patches, los_ok) if bool(ok)]
                if not unseen_patches:
                    return self._append_t3_opportunistic_heading(
                        pose, (rx, ry), robot_yaw, [],
                        grid=grid, resolution=resolution, origin=origin,
                        raised_z_min=raised_z_min, camera_k=camera_k,
                        width_px=width_px, height_px=height_px, scan_w=scan_w,
                        depart_bearing=depart_bearing,
                    )
            fx, _fy, cx_px, _cy_px, w_px, _h_px = _camera_intrinsics(camera_k, width_px, height_px)
            phys_hf_margin = min(
                math.atan(max(1.0, cx_px - FOV_MARGIN_PX) / fx),
                math.atan(max(1.0, (w_px - cx_px) - FOV_MARGIN_PX) / fx),
            )
            # Physical half-FOV minus safety margin with ZERO positive slack (and never exceeding caller half_fov_rad)
            arr_hf = max(math.radians(5.0), min(float(half_fov_rad), phys_hf_margin - math.radians(1.0)))
            cover_hf = arr_hf
            half_patch = max(0.5 * float(self.patch_size_m), 0.5 * float(self.marker_size_m))
            half_m = 0.5 * float(self.marker_size_m)
            s_max = max(0.0, half_patch - half_m)
            s_coarse = (-s_max, -0.5 * s_max, 0.0, 0.5 * s_max, s_max) if s_max > 1e-6 else (0.0,)
            # Dense 5 mm planar sampling across [-s_max, +s_max] (81 pts on 0.50 m patch / 0.10 m marker)
            # plus exact vectorized bisection of every direct-readability transition edge (~0.3 mm).
            n_dense = max(1, int(round((2.0 * s_max) / 0.005)) + 1) if s_max > 1e-6 else 1
            s_dense = np.linspace(-s_max, s_max, n_dense, dtype=np.float64) if n_dense > 1 else np.array([0.0], dtype=np.float64)
            ryaw = float(robot_yaw)
            cam_arr = _camera_xy_for_yaw((rx, ry), ryaw)

            def _quad_readable_at(yaw_val: float, pts_arr: np.ndarray, nrms_arr: np.ndarray) -> np.ndarray:
                return quad_readable_mask(
                    _camera_xy_for_yaw((rx, ry), yaw_val),
                    float(yaw_val),
                    pts_arr,
                    nrms_arr,
                    max_range_m=self.max_range_m,
                    max_incidence_deg=self.max_incidence_deg,
                    marker_size_m=self.marker_size_m,
                    min_edge_px=self.min_edge_px,
                    camera_k=camera_k,
                    width_px=width_px,
                    height_px=height_px,
                )

            # Build dense sample array across all unseen LOS-clear patches & compute direct readability in one batch
            dense_pts_chunks: list[np.ndarray] = []
            dense_nrms_chunks: list[np.ndarray] = []
            coarse_pts_list: list[tuple[float, float]] = []
            coarse_nrms_list: list[tuple[float, float]] = []
            patch_meta: list[tuple[NflbPatch, float, float, int, int]] = []
            for p in unseen_patches:
                tx, ty = _patch_planar_tangent(p, (rx, ry))
                px, py = float(p.xy[0]), float(p.xy[1])
                nx_p, ny_p = float(p.normal[0]), float(p.normal[1])
                d_pts = np.column_stack((px + s_dense * tx, py + s_dense * ty))
                d_nrm = np.repeat(np.array([[nx_p, ny_p]], dtype=np.float64), len(s_dense), axis=0)
                dense_pts_chunks.append(d_pts)
                dense_nrms_chunks.append(d_nrm)
                c_start = len(coarse_pts_list)
                for s_off in s_coarse:
                    coarse_pts_list.append((px + s_off * tx, py + s_off * ty))
                    coarse_nrms_list.append((nx_p, ny_p))
                patch_meta.append((p, tx, ty, c_start, len(coarse_pts_list)))

            all_dense_pts = np.vstack(dense_pts_chunks)
            all_dense_nrms = np.vstack(dense_nrms_chunks)
            dense_dir_ok, dense_dir_yaws = _batch_direct_readable_mask(
                (rx, ry), all_dense_pts, all_dense_nrms,
                max_range_m=self.max_range_m,
                max_incidence_deg=self.max_incidence_deg,
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
            )
            req_idx_all = np.flatnonzero(dense_dir_ok)
            req_pts = all_dense_pts[req_idx_all]
            req_nrms = all_dense_nrms[req_idx_all]
            req_dir_yaws = dense_dir_yaws[req_idx_all]
            req_pidx = (req_idx_all // n_dense).astype(np.int32)
            req_sval = s_dense[req_idx_all % n_dense]

            # Bisect every direct_ok False<->True transition down to ~0.3 mm so continuous
            # readable-interval endpoints are represented directly inside req_pts.
            if n_dense > 1 and len(unseen_patches):
                ok_2d = dense_dir_ok.reshape(len(unseen_patches), n_dense)
                trans_p, trans_s = np.nonzero(ok_2d[:, :-1] != ok_2d[:, 1:])
                if len(trans_p):
                    p_xy_t = np.array([[float(unseen_patches[int(pi)].xy[0]), float(unseen_patches[int(pi)].xy[1])] for pi in trans_p], dtype=np.float64)
                    p_tg_t = np.array([[patch_meta[int(pi)][1], patch_meta[int(pi)][2]] for pi in trans_p], dtype=np.float64)
                    p_nm_t = np.array([[float(unseen_patches[int(pi)].normal[0]), float(unseen_patches[int(pi)].normal[1])] for pi in trans_p], dtype=np.float64)
                    left_ok = ok_2d[trans_p, trans_s]
                    s_in = np.where(left_ok, s_dense[trans_s], s_dense[trans_s + 1]).astype(np.float64)
                    s_out = np.where(left_ok, s_dense[trans_s + 1], s_dense[trans_s]).astype(np.float64)
                    for _ in range(8):
                        s_mid = 0.5 * (s_in + s_out)
                        mid_pts = p_xy_t + s_mid[:, None] * p_tg_t
                        mid_ok, _ = _batch_direct_readable_mask(
                            (rx, ry), mid_pts, p_nm_t,
                            max_range_m=self.max_range_m,
                            max_incidence_deg=self.max_incidence_deg,
                            marker_size_m=self.marker_size_m,
                            min_edge_px=self.min_edge_px,
                            camera_k=camera_k,
                            width_px=width_px,
                            height_px=height_px,
                        )
                        s_in = np.where(mid_ok, s_mid, s_in)
                        s_out = np.where(mid_ok, s_out, s_mid)
                    bnd_pts = p_xy_t + s_in[:, None] * p_tg_t
                    bnd_ok, bnd_yaws = _batch_direct_readable_mask(
                        (rx, ry), bnd_pts, p_nm_t,
                        max_range_m=self.max_range_m,
                        max_incidence_deg=self.max_incidence_deg,
                        marker_size_m=self.marker_size_m,
                        min_edge_px=self.min_edge_px,
                        camera_k=camera_k,
                        width_px=width_px,
                        height_px=height_px,
                    )
                    if np.any(bnd_ok):
                        req_pts = np.vstack((req_pts, bnd_pts[bnd_ok])) if len(req_pts) else bnd_pts[bnd_ok]
                        req_nrms = np.vstack((req_nrms, p_nm_t[bnd_ok])) if len(req_nrms) else p_nm_t[bnd_ok]
                        req_dir_yaws = np.concatenate((req_dir_yaws, bnd_yaws[bnd_ok])) if len(req_dir_yaws) else bnd_yaws[bnd_ok]
                        req_pidx = np.concatenate((req_pidx, trans_p[bnd_ok].astype(np.int32))) if len(req_pidx) else trans_p[bnd_ok].astype(np.int32)
                        req_sval = np.concatenate((req_sval, s_in[bnd_ok])) if len(req_sval) else s_in[bnd_ok]

            coarse_pts_arr = np.asarray(coarse_pts_list, dtype=np.float64)
            coarse_nrms_arr = np.asarray(coarse_nrms_list, dtype=np.float64)
            coarse_dir_ok, coarse_dir_yaws = _batch_direct_readable_mask(
                (rx, ry), coarse_pts_arr, coarse_nrms_arr,
                max_range_m=self.max_range_m,
                max_incidence_deg=self.max_incidence_deg,
                marker_size_m=self.marker_size_m,
                min_edge_px=self.min_edge_px,
                camera_k=camera_k,
                width_px=width_px,
                height_px=height_px,
            )
            coarse_arr_ok = _quad_readable_at(ryaw, coarse_pts_arr, coarse_nrms_arr)

            rem_spans: list[tuple[float, float]] = []
            for p, tx, ty, c_start, c_end in patch_meta:
                px, py = float(p.xy[0]), float(p.xy[1])
                e_lo = (px - half_patch * tx, py - half_patch * ty)
                e_hi = (px + half_patch * tx, py + half_patch * ty)
                sample_quads = []
                for idx_c in range(c_start, c_end):
                    qx, qy = float(coarse_pts_arr[idx_c, 0]), float(coarse_pts_arr[idx_c, 1])
                    ql = (qx - half_m * tx, qy - half_m * ty)
                    qh = (qx + half_m * tx, qy + half_m * ty)
                    sample_quads.append((
                        ql, (qx, qy), qh,
                        float(coarse_dir_yaws[idx_c]),
                        bool(coarse_dir_ok[idx_c]),
                        bool(coarse_arr_ok[idx_c]),
                    ))
                readable_quads = [q for q in sample_quads if q[4]]
                active_quads = readable_quads if readable_quads else sample_quads

                # Evaluate arrival coverage strictly from ACTUAL optical edges at ACTUAL camera pose
                # with ZERO clipping and ZERO positive slack.
                full_in_arr = _segment_in_fov(e_lo, (px, py), e_hi, cam_arr, ryaw, arr_hf)
                arr_qrm_ok = all(q[5] for q in readable_quads) if readable_quads else True
                if full_in_arr and arr_qrm_ok:
                    continue

                # Collect residual quads/edges of this patch not covered by arrival
                uncov_quads = []
                for q_item in active_quads:
                    ql, qm, qh, _hd, can_read, ok_arr = q_item
                    q_in_arr = _segment_in_fov(ql, qm, qh, cam_arr, ryaw, arr_hf)
                    if not (q_in_arr and (ok_arr if can_read else True)):
                        uncov_quads.append(q_item)

                p_mid, p_half = _patch_optical_span(p, (rx, ry), self.patch_size_m, self.marker_size_m)
                if len(uncov_quads) == len(active_quads) and p_half <= cover_hf + 1e-9:
                    rem_spans.append((p_mid, p_half))
                else:
                    for ql, qm, qh, h_dir, _, _ in (uncov_quads if uncov_quads else active_quads):
                        q_mid, q_half = _segment_optical_span(ql, qm, qh, _camera_xy_for_yaw((rx, ry), h_dir))
                        rem_spans.append((q_mid, q_half))

            follow_headings: list[float] = []
            if rem_spans:
                h0, follow, _, _ = optimal_heading_set_cover(
                    rem_spans, cover_hf, arr_yaw_buf=0.0, start_yaw=ryaw,
                )
                follow_headings = [float(h0)] + [float(h) for h in follow]

            min_step_rad = 0.075

            def _steps_valid(seq: list[float]) -> bool:
                prev_h = ryaw
                for h_val in seq:
                    if abs(float(wrap_angle(h_val - prev_h))) < min_step_rad - 1e-9:
                        return False
                    prev_h = float(h_val)
                return True

            def _executable_headings(seq: list[float]) -> list[float]:
                exec_h = [ryaw]
                prev_h = ryaw
                for h_val in seq:
                    if abs(float(wrap_angle(h_val - prev_h))) >= 0.07:
                        exec_h.append(float(h_val))
                        prev_h = float(h_val)
                return exec_h

            def _covered_mask(seq: list[float]) -> np.ndarray:
                if not len(req_pts):
                    return np.empty(0, dtype=bool)
                cov = np.zeros(len(req_pts), dtype=bool)
                for h_val in _executable_headings(seq):
                    cov |= _quad_readable_at(h_val, req_pts, req_nrms)
                return cov

            def _order_monotonic_from_arrival(
                seq: list[float],
                next_xy_arg: Optional[Sequence[float]] = None,
            ) -> list[float]:
                if len(seq) <= 1:
                    return [float(wrap_angle(h)) for h in seq]
                rel_ccw = sorted((float(wrap_angle(h - ryaw)) % (2.0 * math.pi), float(wrap_angle(h))) for h in seq)
                ccw_seq = [h for _, h in rel_ccw]
                cw_seq = list(reversed(ccw_seq))

                def _sweep_turn_cost(s_list: list[float]) -> float:
                    prev = ryaw
                    tot = 0.0
                    for hv in s_list:
                        tot += abs(float(wrap_angle(hv - prev)))
                        prev = hv
                    return tot

                dep_b = depart_bearing
                if next_xy_arg is not None and self.yaw_departure_opt_enabled:
                    dx_a = float(next_xy_arg[0]) - rx
                    dy_a = float(next_xy_arg[1]) - ry
                    dep_b = math.atan2(dy_a, dx_a) if math.hypot(dx_a, dy_a) > 0.05 else None

                ccw_sw = _sweep_turn_cost(ccw_seq)
                cw_sw = _sweep_turn_cost(cw_seq)
                if self.yaw_departure_opt_enabled and dep_b is not None:
                    # Weight RPP departure rotation beyond its 0.65 rad arc-in-motion deadband
                    # at 0.65x scan turn so we align departure whenever sweep cost is comparable
                    # without adding >1.5 rad of extra in-place scan spin on asymmetric sweeps.
                    def _eff_dep(h_end: float) -> float:
                        return 0.65 * max(0.0, abs(float(wrap_angle(dep_b - h_end))) - 0.65)
                    ccw_key = (round(ccw_sw + _eff_dep(ccw_seq[-1]), 6), round(ccw_sw, 6))
                    cw_key = (round(cw_sw + _eff_dep(cw_seq[-1]), 6), round(cw_sw, 6))
                    return ccw_seq if ccw_key <= cw_key else cw_seq
                return ccw_seq if ccw_sw <= cw_sw else cw_seq

            def _enforce_min_step(seq: list[float]) -> list[float]:
                cur = [float(wrap_angle(h)) for h in seq]
                for _ in range(len(cur) + 6):
                    if not cur:
                        return []
                    bad_i = -1
                    prev_h = ryaw
                    for i_c, h_val in enumerate(cur):
                        if abs(float(wrap_angle(h_val - prev_h))) < min_step_rad - 1e-9:
                            bad_i = i_c
                            break
                        prev_h = h_val
                    if bad_i < 0:
                        break
                    base_cov_n = int(np.count_nonzero(_covered_mask(cur))) if len(req_pts) else 0
                    # 1. Try merging/dropping if full coverage is preserved
                    merge_cands: list[list[float]] = [cur[:bad_i] + cur[bad_i + 1:]]
                    if bad_i > 0:
                        merge_cands.append(cur[:bad_i - 1] + cur[bad_i:])
                        mid_h = float(wrap_angle(cur[bad_i - 1] + 0.5 * float(wrap_angle(cur[bad_i] - cur[bad_i - 1]))))
                        merge_cands.append(cur[:bad_i - 1] + [mid_h] + cur[bad_i + 1:])
                    merged = None
                    for mc in merge_cands:
                        if not len(req_pts) or int(np.count_nonzero(_covered_mask(mc))) >= base_cov_n:
                            merged = mc
                            break
                    if merged is not None:
                        cur = merged
                        continue
                    # 2. Shift cur[bad_i] (or cur[bad_i-1]) within slack to >= min_step_rad preserving coverage
                    prev_ref = ryaw if bad_i == 0 else cur[bad_i - 1]
                    d_raw = float(wrap_angle(cur[bad_i] - prev_ref))
                    sgn = 1.0 if d_raw >= 0.0 else -1.0
                    best_shift = None
                    best_shift_key = (-1, -float("inf"))
                    for mag in (0.076, 0.080, 0.085, 0.095, 0.11, 0.13, 0.15, 0.18, 0.22, 0.28):
                        for dir_s in (sgn, -sgn):
                            cand_h = float(wrap_angle(prev_ref + dir_s * mag))
                            if abs(float(wrap_angle(cand_h - prev_ref))) < min_step_rad:
                                continue
                            if bad_i + 1 < len(cur) and abs(float(wrap_angle(cur[bad_i + 1] - cand_h))) < min_step_rad:
                                continue
                            trial = list(cur)
                            trial[bad_i] = cand_h
                            cov_n = int(np.count_nonzero(_covered_mask(trial))) if len(req_pts) else 0
                            key = (cov_n, -mag)
                            if key > best_shift_key:
                                best_shift_key = key
                                best_shift = trial
                                if cov_n >= base_cov_n:
                                    break
                        if best_shift is not None and best_shift_key[0] >= base_cov_n:
                            break
                    if best_shift is not None:
                        cur = best_shift
                    else:
                        cur = cur[:bad_i] + cur[bad_i + 1:]
                return cur

            if self.yaw_departure_opt_enabled and depart_bearing is not None and len(follow_headings) >= 2:
                follow_headings = _order_monotonic_from_arrival(follow_headings, eff_next_xy)
            follow_headings = _enforce_min_step(follow_headings)

            # Final incidence/range/px/FOV verify-and-repair pass:
            # Guarantee FULL quad_readable_mask passes for every 5 mm sampled + bisected-boundary
            # directly-readable marker position (plus any multi-heading handoff seams at 1.25 mm)
            # across all target patches under [arrival_yaw] + follow_headings.
            if len(req_pts):
                repaired_any = False
                seam_rounds = 0
                max_repair_iters = min(32, max(12, len(unseen_patches) * 4))
                fine_adjust_deltas = (
                    -0.40, -0.30, -0.22, -0.15, -0.12, -0.09, -0.06, -0.03, -0.015,
                    +0.015, +0.03, +0.06, +0.09, +0.12, +0.15, +0.22, +0.30, +0.40,
                )
                fine_add_offsets = (
                    0.0, -0.02, +0.02, -0.04, +0.04, -0.06, +0.06,
                    -0.085, +0.085, -0.11, +0.11, -0.15, +0.15,
                    -0.22, +0.22, -0.30, +0.30,
                )
                ryaw_corr_mags = (
                    0.076, 0.085, 0.095, 0.11, 0.125, 0.14, 0.155,
                    0.18, 0.21, 0.25, 0.30, 0.36, 0.42,
                )
                for _ in range(max_repair_iters):
                    exec_h_now = _executable_headings(follow_headings)
                    h_masks = [_quad_readable_at(hv, req_pts, req_nrms) for hv in exec_h_now]
                    cov_m = np.zeros(len(req_pts), dtype=bool)
                    for hm in h_masks:
                        cov_m |= hm
                    if bool(np.all(cov_m)):
                        # Seam check: if multiple headings hand off coverage across adjacent 5 mm points
                        # on the same patch with no single heading covering both, probe 1.25 mm interior points.
                        if seam_rounds < 2 and len(h_masks) >= 2 and n_dense > 1:
                            seam_rounds += 1
                            hm_stack = np.vstack(h_masks)  # (K, N)
                            seam_pts_l: list[np.ndarray] = []
                            seam_nrms_l: list[np.ndarray] = []
                            seam_pidx_l: list[int] = []
                            seam_s_l: list[float] = []
                            for pi_s in range(len(unseen_patches)):
                                idxs_p = np.flatnonzero(req_pidx == pi_s)
                                if len(idxs_p) < 2:
                                    continue
                                ord_p = idxs_p[np.argsort(req_sval[idxs_p])]
                                s_ord = req_sval[ord_p]
                                sub_hm = hm_stack[:, ord_p]  # (K, M)
                                shared_adj = np.any(sub_hm[:, :-1] & sub_hm[:, 1:], axis=0)
                                gap_pos = np.flatnonzero((~shared_adj) & ((s_ord[1:] - s_ord[:-1]) > 1e-3))
                                if not len(gap_pos):
                                    continue
                                p_s = unseen_patches[pi_s]
                                tx_s, ty_s = patch_meta[pi_s][1], patch_meta[pi_s][2]
                                px_s, py_s = float(p_s.xy[0]), float(p_s.xy[1])
                                nx_s, ny_s = float(p_s.normal[0]), float(p_s.normal[1])
                                for gp in gap_pos[:4]:
                                    sa, sb = float(s_ord[gp]), float(s_ord[gp + 1])
                                    for frac in (0.25, 0.50, 0.75):
                                        sv = sa + frac * (sb - sa)
                                        seam_pts_l.append(np.array([px_s + sv * tx_s, py_s + sv * ty_s], dtype=np.float64))
                                        seam_nrms_l.append(np.array([nx_s, ny_s], dtype=np.float64))
                                        seam_pidx_l.append(pi_s)
                                        seam_s_l.append(sv)
                            if seam_pts_l:
                                sp_arr = np.asarray(seam_pts_l, dtype=np.float64)
                                sn_arr = np.asarray(seam_nrms_l, dtype=np.float64)
                                s_dok, s_dyaws = _batch_direct_readable_mask(
                                    (rx, ry), sp_arr, sn_arr,
                                    max_range_m=self.max_range_m,
                                    max_incidence_deg=self.max_incidence_deg,
                                    marker_size_m=self.marker_size_m,
                                    min_edge_px=self.min_edge_px,
                                    camera_k=camera_k,
                                    width_px=width_px,
                                    height_px=height_px,
                                )
                                if np.any(s_dok):
                                    sp_ok = sp_arr[s_dok]
                                    sn_ok = sn_arr[s_dok]
                                    s_cov = np.zeros(len(sp_ok), dtype=bool)
                                    for hv in exec_h_now:
                                        s_cov |= _quad_readable_at(hv, sp_ok, sn_ok)
                                    if not bool(np.all(s_cov)):
                                        miss_s = ~s_cov
                                        req_pts = np.vstack((req_pts, sp_ok[miss_s]))
                                        req_nrms = np.vstack((req_nrms, sn_ok[miss_s]))
                                        req_dir_yaws = np.concatenate((req_dir_yaws, s_dyaws[s_dok][miss_s]))
                                        req_pidx = np.concatenate((req_pidx, np.asarray(seam_pidx_l, dtype=np.int32)[s_dok][miss_s]))
                                        req_sval = np.concatenate((req_sval, np.asarray(seam_s_l, dtype=np.float64)[s_dok][miss_s]))
                                        continue
                        break
                    cov_cnt = int(np.count_nonzero(cov_m))
                    uncov_idx = np.flatnonzero(~cov_m)
                    if len(uncov_idx) <= 8:
                        rep_uncov = uncov_idx.tolist()
                    else:
                        pick_pos = np.linspace(0, len(uncov_idx) - 1, 8, dtype=np.int32)
                        rep_uncov = [int(uncov_idx[pi]) for pi in pick_pos]

                    # Pass A: Fast cached-mask in-place adjustment of an existing heading
                    best_adj_seq = None
                    best_adj_key = (cov_cnt, -float("inf"))
                    if len(exec_h_now) == len(follow_headings) + 1:
                        for k_e in range(len(follow_headings)):
                            orig_h = follow_headings[k_e]
                            other_cov = np.zeros(len(req_pts), dtype=bool)
                            for m_i, hm in enumerate(h_masks):
                                if m_i != k_e + 1:
                                    other_cov |= hm
                            rem_mask = ~other_cov
                            rem_pts_a = req_pts[rem_mask]
                            rem_nrms_a = req_nrms[rem_mask]
                            need_keep_a = cov_m[rem_mask]
                            base_other_cnt = int(np.count_nonzero(other_cov))
                            adj_cands = [float(wrap_angle(orig_h + d_adj)) for d_adj in fine_adjust_deltas]
                            adj_cands.extend(float(wrap_angle(req_dir_yaws[ui])) for ui in rep_uncov)
                            for ch_adj in adj_cands:
                                prev_h_a = ryaw if k_e == 0 else follow_headings[k_e - 1]
                                if abs(float(wrap_angle(ch_adj - prev_h_a))) < min_step_rad - 1e-9:
                                    continue
                                if k_e + 1 < len(follow_headings) and abs(float(wrap_angle(follow_headings[k_e + 1] - ch_adj))) < min_step_rad - 1e-9:
                                    continue
                                rem_ok = _quad_readable_at(ch_adj, rem_pts_a, rem_nrms_a)
                                if not bool(np.all(rem_ok[need_keep_a])):
                                    continue
                                t_cnt = base_other_cnt + int(np.count_nonzero(rem_ok))
                                if t_cnt > cov_cnt:
                                    a_key = (t_cnt, -abs(float(wrap_angle(ch_adj - orig_h))))
                                    if a_key > best_adj_key:
                                        best_adj_key = a_key
                                        trial = list(follow_headings)
                                        trial[k_e] = ch_adj
                                        best_adj_seq = trial
                    if best_adj_seq is not None:
                        follow_headings = best_adj_seq
                        repaired_any = True
                        continue

                    # Pass B: Search fine executable heading corrections/additions around ryaw and uncovered direct yaws
                    existing_h = [ryaw] + list(follow_headings)
                    last_h = existing_h[-1]
                    cand_angles: list[float] = []
                    for mag in ryaw_corr_mags:
                        cand_angles.append(float(wrap_angle(ryaw + mag)))
                        cand_angles.append(float(wrap_angle(ryaw - mag)))
                    for ui in rep_uncov:
                        base_h = float(wrap_angle(req_dir_yaws[ui]))
                        for d_off in fine_add_offsets:
                            cand_angles.append(float(wrap_angle(base_h + d_off)))

                    best_h = None
                    best_gain = 0
                    best_turn = float("inf")
                    u_pts = req_pts[uncov_idx]
                    u_nrms = req_nrms[uncov_idx]
                    for ch in cand_angles:
                        if any(abs(float(wrap_angle(ch - ex))) < min_step_rad for ex in existing_h):
                            continue
                        gain = int(np.count_nonzero(_quad_readable_at(ch, u_pts, u_nrms)))
                        if gain <= 0:
                            continue
                        t_d = abs(float(wrap_angle(ch - last_h)))
                        if gain > best_gain or (gain == best_gain and t_d < best_turn):
                            best_gain = gain
                            best_turn = t_d
                            best_h = ch

                    # Pass C: Fallback fine ring around ryaw (+-0.076..+-0.60 rad) if still not found
                    if best_h is None:
                        for mag in np.linspace(0.076, 0.60, 36):
                            for sgn in (1.0, -1.0):
                                ch = float(wrap_angle(ryaw + sgn * float(mag)))
                                if any(abs(float(wrap_angle(ch - ex))) < min_step_rad for ex in existing_h):
                                    continue
                                gain = int(np.count_nonzero(_quad_readable_at(ch, u_pts, u_nrms)))
                                if gain > best_gain:
                                    best_gain = gain
                                    best_h = ch
                    if best_h is None:
                        break
                    follow_headings.append(best_h)
                    follow_headings = _order_monotonic_from_arrival(follow_headings, eff_next_xy)
                    follow_headings = _enforce_min_step(follow_headings)
                    repaired_any = True

                # Prune any redundant heading added during repair while preserving 100% coverage & min_step
                if repaired_any and len(follow_headings) > 1:
                    full_cov_cnt = int(np.count_nonzero(_covered_mask(follow_headings)))
                    changed = True
                    while changed and len(follow_headings) > 1:
                        changed = False
                        for k_rm in range(len(follow_headings) - 1, -1, -1):
                            trial = follow_headings[:k_rm] + follow_headings[k_rm + 1:]
                            if _steps_valid(trial) and int(np.count_nonzero(_covered_mask(trial))) >= full_cov_cnt:
                                follow_headings = trial
                                changed = True
                                break

                follow_headings = _enforce_min_step(follow_headings)
                if self.yaw_departure_opt_enabled and depart_bearing is not None and len(follow_headings) >= 2:
                    reord_dep = _order_monotonic_from_arrival(follow_headings, eff_next_xy)
                    if _steps_valid(reord_dep) and (
                        not len(req_pts)
                        or int(np.count_nonzero(_covered_mask(reord_dep))) >= int(np.count_nonzero(_covered_mask(follow_headings)))
                    ):
                        follow_headings = reord_dep

            return self._append_t3_opportunistic_heading(
                pose, (rx, ry), robot_yaw, follow_headings,
                grid=grid, resolution=resolution, origin=origin,
                raised_z_min=raised_z_min, camera_k=camera_k,
                width_px=width_px, height_px=height_px, scan_w=scan_w,
                depart_bearing=depart_bearing,
            )
        unseen_pts: list[tuple[float, float]] = [p.xy for p in unseen_patches]
        if grid is not None and resolution is not None and origin is not None:
            raw_mk = map_key if (scene_grid is None or scene_grid is grid) else (map_key, "raw")
            extra = [
                p for p in self.extract_unseen_patches(
                    grid, resolution, origin, robot_xy=(rx, ry), map_key=raw_mk,
                    raised_z_min=raised_z_min, scene_grid=scene_grid,
                )
                if p.tier == pose.tier
            ]
            if extra:
                cands = np.array([[rx, ry]], dtype=np.float64)
                cands_clr = np.array([self.preferred_view_clr_m], dtype=np.float64)
                m0 = self._compute_coverage_masks(
                    cands, cands_clr, extra, grid, resolution, origin,
                    raised_z_min=raised_z_min,
                    camera_k=camera_k, width_px=width_px, height_px=height_px,
                )[0]
                for j, ep in enumerate(extra):
                    if (m0 >> j) & 1:
                        unseen_pts.append(ep.xy)
        if not unseen_pts:
            return []
        # Pad each ~0.5 m patch center bearing by its physical angular half-width
        # +/- atan2(0.5 * patch_size_m, max(0.35, dist)) so markers near patch edges
        # at close standoff never fall outside the camera half-FOV.
        half_patch = 0.5 * float(self.patch_size_m)
        padded_bearings: list[float] = []
        for px, py in unseen_pts:
            dx = float(px) - rx
            dy = float(py) - ry
            b = math.atan2(dy, dx)
            pad = math.atan2(half_patch, max(0.35, math.hypot(dx, dy)))
            padded_bearings.append(wrap_angle(b - pad))
            padded_bearings.append(b)
            padded_bearings.append(wrap_angle(b + pad))
        bearings = np.asarray(padded_bearings, dtype=np.float64)
        return minimal_arc_headings(
            bearings, float(robot_yaw), float(half_fov_rad),
            margin_rad=0.08, max_sectors=7, min_secondary_rays=0,
        )


def plan_nflb_for_replay(inp) -> list[dict]:
    """Swappable offline replay adapter for `hillclimb/analysis/nflb_replay`.

    Runs the production `NflbSweepPlanner` end-to-end strictly from `PlannerInput`
    (zero ground truth): replays `inp.trajectory_map` through `observe_camera(...)`
    to populate directional `(kx, ky, normal_bin)` visibility, plans a 2-tier
    Set-Cover + 2-opt Open-TSP tour (Tier 1 interior first, Tier 2 walls tail),
    and emits `scan_mode: "headings"` with the actual live `arrival_scan_headings()`
    dwell headings (starting at each pose's arrival `yaw`).
    """
    cam_k = np.array(
        [[float(inp.camera_fx), 0.0, 0.5 * float(inp.camera_w)],
         [0.0, float(inp.camera_fy), 0.5 * float(inp.camera_h)],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    origin3 = (float(inp.origin[0]), float(inp.origin[1]), 0.0)
    # Match DemoAutopilot.scan_half_fov() (4 deg margin inside raw camera half-FOV)
    half_fov_rad = max(
        math.atan(0.5 * float(inp.camera_w) / float(inp.camera_fx)) - math.radians(4.0),
        math.radians(10.0),
    )
    planner = NflbSweepPlanner(
        max_range_m=float(inp.max_read_dist_m),
        max_incidence_deg=float(inp.max_read_inc_deg),
        plan_incidence_deg=max(25.0, float(inp.max_read_inc_deg) - 4.0),
        min_standoff_m=0.68,
        marker_size_m=float(inp.min_marker_size_m),
        min_edge_px=float(inp.min_proj_px),
        preferred_view_clr_m=0.42,
        min_view_clr_m=0.34,
        tour_commit_enabled=True,
        full_replan_min_s=90.0,
        full_replan_growth_frac=0.30,
        min_new_patches_replan=6,
        replan_stable_checks=2,
        budget_aware=True,
        stop_fixed_s=10.0,
        travel_s_per_m=3.5,
        budget_reserve_s=10.0,
        patch_weighting_enabled=True,
        heading_set_cover_enabled=True,
        obs_vfov_envelope_enabled=True,
        obs_marker_z_min_m=0.05,
        obs_marker_z_max_m=0.40,
        obs_min_range_m=0.25,
        obs_max_incidence_deg=60.0,
        tier2_in_tail_enabled=True,
        latency_order_enabled=True,
        prefix_cliff_guard_enabled=True,
        t1_strict_stage3=True,
        latency_first_orienteering=True,
        lfo_alpha=1.0,
        verify_weak_seen_enabled=True,
        t3_opportunistic_heading_enabled=True,
        yaw_departure_opt_enabled=True,
    )

    # Replay robot camera trajectory up to t_cut_s through our exact directional visibility tracker
    traj = np.asarray(inp.trajectory_map, dtype=np.float64)
    rob_xy = (float(inp.robot_pose[0]), float(inp.robot_pose[1]))
    if len(traj):
        prev_t_tr = None
        prev_yaw_tr = None
        for row in traj:
            t_tr, x, y, yaw = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            w_tr = None
            if prev_t_tr is not None and prev_yaw_tr is not None:
                dt_tr = t_tr - prev_t_tr
                if 1e-4 < dt_tr <= 0.5:
                    w_tr = abs(float(wrap_angle(yaw - prev_yaw_tr))) / dt_tr
            prev_t_tr, prev_yaw_tr = t_tr, yaw
            cam_xy = (x - CAM_BACK_M * math.cos(yaw), y - CAM_BACK_M * math.sin(yaw))
            planner.observe_camera(
                cam_xy, yaw, inp.grid, float(inp.resolution), origin3,
                scene_grid=inp.grid, robot_xy=rob_xy,
                camera_k=cam_k, width_px=int(inp.camera_w), height_px=int(inp.camera_h),
                map_key="replay",
                w_speed_rad_s=w_tr,
            )

    rem_s = max(0.0, 600.0 - float(getattr(inp, "t_cut_s", 240.0)))
    tour = planner.plan_tour(
        inp.grid, float(inp.resolution), origin3, rob_xy,
        scene_grid=inp.grid,
        reach_clearance=max(0.28, float(inp.min_clearance_m)),
        camera_k=cam_k, width_px=int(inp.camera_w), height_px=int(inp.camera_h),
        half_fov_rad=half_fov_rad,
        map_key="replay",
        include_walls_tail=True,
        now_s=float(getattr(inp, "t_cut_s", 240.0)),
        remaining_time_s=rem_s,
    )
    out: list[dict] = []
    prev_xy = rob_xy
    for idx_t, p in enumerate(tour):
        nxt_xy = tour[idx_t + 1].xy if idx_t + 1 < len(tour) else None
        if planner.yaw_departure_opt_enabled and planner.heading_set_cover_enabled:
            opt_yaw = planner.optimize_stop_yaw(
                p,
                approach_from_xy=prev_xy,
                next_xy=nxt_xy,
                half_fov_rad=half_fov_rad,
                grid=inp.grid,
                resolution=float(inp.resolution),
                origin=origin3,
                camera_k=cam_k,
                width_px=int(inp.camera_w),
                height_px=int(inp.camera_h),
            )
            p_use = replace(p, yaw=float(opt_yaw))
        else:
            p_use = p
        extra_h = planner.arrival_scan_headings(
            p_use, p_use.xy, p_use.yaw, half_fov_rad,
            grid=inp.grid, resolution=float(inp.resolution), origin=origin3,
            scene_grid=inp.grid, camera_k=cam_k,
            width_px=int(inp.camera_w), height_px=int(inp.camera_h),
            map_key="replay",
            next_xy=(nxt_xy if planner.yaw_departure_opt_enabled else None),
        )
        prev_xy = p_use.xy
        dwell_h = [float(p_use.yaw)] + [float(h) for h in extra_h]
        out.append(
            {
                "x": float(p_use.xy[0]),
                "y": float(p_use.xy[1]),
                "yaw": float(p_use.yaw),
                "scan_mode": "headings",
                "scan_headings": dwell_h,
                "tier": "interior" if p_use.tier == 1 else "wall",
                "meta": {
                    "map_clr_m": round(float(p_use.map_clr_m), 3),
                    "n_patches": int(p_use.patch_count),
                    "weighted_yield": round(float(p_use.weighted_yield), 2),
                    "n_headings": len(dwell_h),
                    "universe": dict(planner.last_universe_counts),
                    "tour_est_s": round(float(planner.last_tour_est_s), 1),
                },
            }
        )
    return out
