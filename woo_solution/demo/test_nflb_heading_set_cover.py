"""Unit tests for v11a.8 T3: NFLB per-stop exact circular heading set cover (`nflb_heading_set_cover_enabled`)."""

from collections import deque
import math
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

from hub_sweep import wrap_angle
from nflb_sweep import (
    DEFAULT_FX,
    DEFAULT_HEIGHT_PX,
    DEFAULT_WIDTH_PX,
    NflbPatch,
    NflbPose,
    NflbSweepPlanner,
    _camera_xy_for_yaw,
    _patch_optical_span,
    _segment_supercover_cells,
    _segment_traversable,
    optimal_heading_set_cover,
    quad_readable_mask,
)

try:
    from demo_autopilot import DWELL_MIN, DemoAutopilot
    from blocked_zones import BlockedZones
    HAS_ROS_DEMO = True
except ImportError:
    HAS_ROS_DEMO = False


SCAN_HALF_FOV_720P = math.atan(640.0 / DEFAULT_FX) - math.radians(4.0)  # ~28.14 deg


def _make_patch(rx, ry, bearing_deg, dist_m, idx=0, tier=1):
    b = math.radians(bearing_deg)
    px = rx + dist_m * math.cos(b)
    py = ry + dist_m * math.sin(b)
    return NflbPatch(
        xy=(px, py),
        normal=(-math.cos(b), -math.sin(b)),
        face_bin=int(idx % 8),
        tier=tier,
        cell_keys=((idx, idx),),
        cell_count=4,
    )


def _make_room_grid(w_m=10.0, h_m=8.0, res=0.05):
    W = int(round(w_m / res))
    H = int(round(h_m / res))
    grid = np.zeros((H, W), dtype=np.int8)
    grid[0, :] = 100
    grid[-1, :] = 100
    grid[:, 0] = 100
    grid[:, -1] = 100

    def fill(x0, y0, x1, y1, val=100):
        c0 = max(0, int(round(x0 / res)))
        c1 = min(W, int(round(x1 / res)))
        r0 = max(0, int(round(y0 / res)))
        r1 = min(H, int(round(y1 / res)))
        grid[r0:r1, c0:c1] = val

    return grid, res, (0.0, 0.0, 0.0), fill


class TestNflbHeadingSetCover(unittest.TestCase):
    def test_t3_default_off_preserves_legacy_behavior(self):
        """Default heading_set_cover_enabled=False keeps legacy extra + minimal_arc_headings path intact."""
        mgr = NflbSweepPlanner()
        self.assertFalse(mgr.heading_set_cover_enabled)
        # Two-cluster gap [-75, +75] under legacy hs_arc emits > 1 follow-up heading across the empty gap
        p_a = _make_patch(0.0, 0.0, -75.0, 2.5, idx=1)
        p_b = _make_patch(0.0, 0.0, +75.0, 2.5, idx=2)
        pose = NflbPose(xy=(0.0, 0.0), yaw=math.radians(-75.0), tier=1, target_patches=(p_a, p_b), patch_count=2)
        legacy_h = mgr.arrival_scan_headings(pose, (0.0, 0.0), math.radians(-75.0), SCAN_HALF_FOV_720P)
        self.assertGreaterEqual(len(legacy_h), 1)

    def test_t3_two_cluster_gap_returns_2_headings_not_4_hs_arc(self):
        """Two clusters at -75 deg and +75 deg -> exactly 2 headings total (1 arrival + 1 follow-up), never 4 hs_arc."""
        rx, ry = 5.0, 4.0
        p_a = _make_patch(rx, ry, -75.0, 2.5, idx=1)
        p_b = _make_patch(rx, ry, +75.0, 2.5, idx=2)
        spans = [
            (math.radians(-75.0), math.atan2(0.25, 2.5)),
            (math.radians(+75.0), math.atan2(0.25, 2.5)),
        ]
        h0, follow, turn_rad, k = optimal_heading_set_cover(
            spans, SCAN_HALF_FOV_720P, arr_yaw_buf=math.radians(5.0),
        )
        self.assertEqual(k, 2, f"Expected 2 headings for two clusters across 150 deg gap, got {k}")
        self.assertEqual(len(follow), 1)
        self.assertLess(math.degrees(turn_rad), 150.0)

        mgr = NflbSweepPlanner(heading_set_cover_enabled=True)
        pose = NflbPose(xy=(rx, ry), yaw=h0, tier=1, target_patches=(p_a, p_b), patch_count=2)
        # Arriving at aligned pose.yaw requires exactly 1 follow-up spin heading (2 total including arrival!)
        arr_h = mgr.arrival_scan_headings(pose, (rx, ry), pose.yaw, SCAN_HALF_FOV_720P)
        self.assertEqual(len(arr_h), 1, f"Expected 1 follow-up spin (2 total), got {len(arr_h)}: {arr_h}")
        all_h = [pose.yaw] + arr_h
        for b_deg in (-75.0, +75.0):
            min_err = min(abs(math.degrees(wrap_angle(math.radians(b_deg) - h))) for h in all_h)
            self.assertLessEqual(min_err, math.degrees(SCAN_HALF_FOV_720P))

    def test_t3_arrival_yaw_alignment_zero_spin_and_12deg_nav2_error_recovery(self):
        """Single 30 deg cluster -> centered pose.yaw; +-6 deg arrival = 0 spins; +12 deg error = 1 recovery spin."""
        rx, ry = 4.0, 4.0
        patches = tuple(_make_patch(rx, ry, deg, 2.5, idx=i) for i, deg in enumerate((-15.0, 0.0, 15.0)))
        spans = [(math.radians(deg), math.atan2(0.25, 2.5)) for deg in (-15.0, 0.0, 15.0)]
        h0, follow, turn_rad, k = optimal_heading_set_cover(spans, SCAN_HALF_FOV_720P)
        self.assertEqual(k, 1)
        self.assertEqual(follow, [])
        self.assertAlmostEqual(turn_rad, 0.0, places=6)
        self.assertAlmostEqual(h0, 0.0, places=3)

        mgr = NflbSweepPlanner(heading_set_cover_enabled=True)
        pose = NflbPose(xy=(rx, ry), yaw=h0, tier=1, target_patches=patches, patch_count=len(patches))

        # Arriving within +-6 deg covers 100% of cluster on arrival -> 0 follow-up spins!
        for err_deg in (-6.0, 0.0, +6.0):
            arr_h = mgr.arrival_scan_headings(pose, (rx, ry), wrap_angle(pose.yaw + math.radians(err_deg)), SCAN_HALF_FOV_720P)
            self.assertEqual(arr_h, [], f"Expected 0 spins at {err_deg:+.1f} deg arrival error, got {arr_h}")

        # Arriving +12 deg off pushes the -15 deg patch edge (15 + 12 + 5.7 = 32.7 deg > 29.6 deg) outside arrival FOV
        ryaw_off = wrap_angle(pose.yaw + math.radians(12.0))
        rec_h = mgr.arrival_scan_headings(pose, (rx, ry), ryaw_off, SCAN_HALF_FOV_720P)
        self.assertEqual(len(rec_h), 1, f"Expected 1 recovery heading at +12 deg error, got {rec_h}")
        # Must turn >= 0.08 rad so _sector_turn (0.07 rad threshold) executes the recovery spin!
        self.assertGreaterEqual(abs(wrap_angle(rec_h[0] - ryaw_off)), 0.075)
        # Missed -15 deg patch (and its +-5.7 deg edge) must lie well inside SCAN_HALF_FOV_720P from rec_h[0]
        off_err = abs(wrap_angle(math.radians(-15.0) - rec_h[0])) + math.atan2(0.25, 2.5)
        self.assertLessEqual(off_err, SCAN_HALF_FOV_720P + 1e-4)

    def test_t3_monotonicity_and_endpoint_pinning_beats_midpoint(self):
        """3 clusters spanning 150 deg -> K=3 monotonic sweep with total turn strictly < midpoint-centered 150 deg."""
        rx, ry = 5.0, 5.0
        cluster_degs = (-75.0, 0.0, +75.0)
        patches = tuple(_make_patch(rx, ry, deg, 3.0, idx=i) for i, deg in enumerate(cluster_degs))
        spans = [(math.radians(deg), math.atan2(0.25, 3.0)) for deg in cluster_degs]
        h0, follow, plan_turn, k = optimal_heading_set_cover(
            spans, SCAN_HALF_FOV_720P, arr_yaw_buf=math.radians(5.0),
        )
        self.assertEqual(k, 3)
        self.assertEqual(len(follow), 2)
        # Endpoint pinning saves ~30-40 deg vs midpoint-centered 150 deg!
        self.assertLess(math.degrees(plan_turn), 130.0)

        mgr = NflbSweepPlanner(heading_set_cover_enabled=True)
        pose = NflbPose(xy=(rx, ry), yaw=h0, tier=1, target_patches=patches, patch_count=len(patches))
        arr_h = mgr.arrival_scan_headings(pose, (rx, ry), pose.yaw, SCAN_HALF_FOV_720P)
        self.assertEqual(len(arr_h), 2, f"Expected 2 monotonic follow-up headings, got {arr_h}")

        # Verify strict monotonicity (all consecutive deltas have identical sign, zero reversal)
        seq = [pose.yaw] + arr_h
        deltas = [wrap_angle(seq[i + 1] - seq[i]) for i in range(len(seq) - 1)]
        self.assertTrue(all(d > 0.0 for d in deltas) or all(d < 0.0 for d in deltas), f"Non-monotonic deltas: {deltas}")
        total_turn_deg = sum(abs(math.degrees(d)) for d in deltas)
        self.assertLess(total_turn_deg, 130.0)

        # Verify 100% patch coverage (including physical patch edge) within SCAN_HALF_FOV_720P
        pad_rad = math.atan2(0.25, 3.0)
        for deg in cluster_degs:
            min_edge_err = min(abs(wrap_angle(math.radians(deg) - h)) + pad_rad for h in seq)
            self.assertLessEqual(min_edge_err, SCAN_HALF_FOV_720P + 1e-4)

    def test_t3_target_patches_only_ignores_extra_and_scene_grid(self):
        """With heading_set_cover_enabled=True, arrival_scan_headings covers pose.target_patches ONLY (ignores extra/scene_grid)."""
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        # Surround (5.0, 4.0) with unseen obstacles in all 4 directions
        fill(2.5, 3.5, 3.0, 4.5, 100)  # West
        fill(7.0, 3.5, 7.5, 4.5, 100)  # East
        fill(4.5, 1.5, 5.5, 2.0, 100)  # South
        fill(4.5, 6.0, 5.5, 6.5, 100)  # North
        scene_grid = grid.copy()
        fill_scene_extra = scene_grid
        fill_scene_extra[60:100, 120:130] = 100  # extra raised clutter

        # Pose is assigned ONLY the single East patch at bearing 0 deg
        east_patch = _make_patch(5.0, 4.0, 0.0, 2.0, idx=10)
        pose = NflbPose(xy=(5.0, 4.0), yaw=0.0, tier=1, target_patches=(east_patch,), patch_count=1)

        mgr_t3 = NflbSweepPlanner(heading_set_cover_enabled=True)
        h_t3 = mgr_t3.arrival_scan_headings(
            pose, (5.0, 4.0), 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin, scene_grid=scene_grid,
        )
        self.assertEqual(h_t3, [], f"T3 must ignore 360 deg extra/scene_grid patches and emit 0 spins, got {h_t3}")

        # Contrast: legacy (OFF) expands 360 deg extra patches and emits multiple spins!
        mgr_old = NflbSweepPlanner(heading_set_cover_enabled=False)
        h_old = mgr_old.arrival_scan_headings(
            pose, (5.0, 4.0), 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin, scene_grid=scene_grid,
        )
        self.assertGreaterEqual(len(h_old), 2, "Legacy OFF should still expand extra patches for backward compatibility")

    def test_t3_height_resolved_raised_z_min_los_filtering(self):
        """T3 arrival_scan_headings keeps high desk tops (z_min=0.70 m) clear and blocks low lockers (z_min=0.26 m)."""
        grid, res, origin, _ = _make_room_grid(10.0, 8.0, res=0.05)
        rx, ry = 5.0, 4.0
        # Target patch at +90 deg (5.0, 6.5) while robot arrives facing 0 deg
        p_north = _make_patch(rx, ry, 90.0, 2.5, idx=20)
        pose = NflbPose(xy=(rx, ry), yaw=0.0, tier=1, target_patches=(p_north,), patch_count=1)
        mgr = NflbSweepPlanner(heading_set_cover_enabled=True)

        # Midpoint band at y in [5.0, 5.5], x in [4.5, 5.5]
        rz_desk = np.full(grid.shape, np.inf, dtype=np.float64)
        rz_desk[100:110, 90:110] = 0.70  # desk top well above 0.30 m target ray -> MUST NOT block!
        h_desk = mgr.arrival_scan_headings(
            pose, (rx, ry), 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin, raised_z_min=rz_desk,
        )
        self.assertEqual(len(h_desk), 1, "High desk top (z_min=0.70 m) must NOT block north target heading")

        rz_locker = np.full(grid.shape, np.inf, dtype=np.float64)
        rz_locker[100:110, 90:110] = 0.26  # low locker intersecting 0.244->0.30 m rising ray -> blocks LOS!
        h_locker = mgr.arrival_scan_headings(
            pose, (rx, ry), 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin, raised_z_min=rz_locker,
        )
        self.assertEqual(h_locker, [], "Low 0.26 m locker blocking ray must suppress redundant occluded spin")

        # Finding #3 regression: even when raised_z_min is None, newly mapped raw-SLAM obstacles MUST block LOS!
        grid_wall = grid.copy()
        grid_wall[100:104, 90:110] = 100
        h_raw_wall = mgr.arrival_scan_headings(
            pose, (rx, ry), 0.0, SCAN_HALF_FOV_720P,
            grid=grid_wall, resolution=res, origin=origin, raised_z_min=None,
        )
        self.assertEqual(h_raw_wall, [], "Raw-SLAM obstacle with raised_z_min=None must suppress occluded spin")

    def test_t3_consecutive_headings_min_turn_rad_regression_t541(self):
        """Finding #4 regression (W1 fuzz t=541): consecutive headings stay >= 0.08 rad (> 0.07 _sector_turn floor)."""
        hf = math.radians(28.0)
        spans = [
            (math.radians(-76.6), math.radians(15.3)),
            (math.radians(-42.6), math.radians(6.5)),
            (math.radians(-41.5), math.radians(7.7)),
            (math.radians(159.6), math.radians(3.6)),
        ]
        sy = math.radians(127.2)
        h0, fl, _, k = optimal_heading_set_cover(spans, hf, arr_yaw_buf=0.0, start_yaw=sy)
        hs = [h0] + fl
        self.assertEqual(k, len(hs))
        # Every turn (start_yaw -> h0 and consecutive h_{i-1} -> h_i) must exceed _sector_turn's 0.07 rad threshold
        self.assertGreaterEqual(abs(wrap_angle(hs[0] - sy)), 0.075)
        for i in range(1, len(hs)):
            delta = abs(wrap_angle(hs[i] - hs[i - 1]))
            self.assertGreaterEqual(
                delta, 0.075,
                f"Consecutive headings {i-1}->{i} delta={delta:.4f} rad < 0.075 rad would be skipped by _sector_turn",
            )
        # 100% physical patch-edge coverage preserved
        for b, pad in spans:
            min_edge_err = min(abs(wrap_angle(b - h)) + pad for h in hs)
            self.assertLessEqual(min_edge_err, hf + 1e-5)

    def test_segment_supercover_cells_includes_all_touching_cells_at_vertex_and_coincident_endpoints(self):
        """Verifier v11a.7.5 closure: endpoints on grid vertices/edges (incl. zero-length) include all touching cells."""
        res = 0.05
        origin = (0.0, 0.0, 0.0)

        # 1) Zero-length / coincident endpoints exactly on grid vertex (2, 2) -> all 4 corner-touching cells!
        c_vtx_zero = _segment_supercover_cells((0.10, 0.10), (0.10, 0.10), res, origin)
        self.assertEqual(c_vtx_zero, [(1, 1), (1, 2), (2, 1), (2, 2)])

        # 2) Zero-length endpoint on grid vertical edge u=2, v=2.5 -> both side cells
        c_edge_zero = _segment_supercover_cells((0.10, 0.125), (0.10, 0.125), res, origin)
        self.assertEqual(c_edge_zero, [(2, 1), (2, 2)])

        # 3) Non-zero segment starting on exact grid vertex (0.10, 0.10) -> (0.225, 0.125): includes all 4 t=0 cells!
        c_start_vtx = set(_segment_supercover_cells((0.10, 0.10), (0.225, 0.125), res, origin))
        self.assertTrue({(1, 1), (1, 2), (2, 1), (2, 2)}.issubset(c_start_vtx), c_start_vtx)

        # 4) Non-zero segment ending on exact grid vertex (0.125, 0.125) -> (0.20, 0.20): includes all 4 t=1 cells!
        c_end_vtx = set(_segment_supercover_cells((0.125, 0.125), (0.20, 0.20), res, origin))
        self.assertTrue({(3, 3), (3, 4), (4, 3), (4, 4)}.issubset(c_end_vtx), c_end_vtx)

        # 5) _segment_traversable rejects segment when any corner-touching cell at vertex endpoint is blocked
        free = np.ones((10, 10), dtype=bool)
        clr = np.full((10, 10), 0.50, dtype=np.float64)
        self.assertTrue(_segment_traversable((0.10, 0.10), (0.225, 0.125), free, clr, res, origin, 0.28))
        free[1, 1] = False  # corner cell touching start vertex (0.10, 0.10)
        self.assertFalse(_segment_traversable((0.10, 0.10), (0.225, 0.125), free, clr, res, origin, 0.28))
        self.assertFalse(_segment_traversable((0.10, 0.10), (0.10, 0.10), free, clr, res, origin, 0.28))

    def test_t3_close_patch_edge_dev24_03_128_and_plan_tour_alignment(self):
        """Close 0.78 m patch edge (+43.1 deg) stays well inside 32 deg raw HFOV, and plan_tour aligns pose.yaw."""
        mgr = NflbSweepPlanner(patch_size_m=0.50, heading_set_cover_enabled=True)
        rx, ry = 13.65, 0.34
        brg_marker = math.radians(43.1)
        p128 = NflbPatch(
            xy=(rx + 0.78 * math.cos(math.radians(32.3)), ry + 0.78 * math.sin(math.radians(32.3))),
            normal=(0.0, -1.0), face_bin=6, tier=1, cell_keys=((90, 5),), cell_count=6,
        )
        pa = NflbPatch(
            xy=(rx + 1.80 * math.cos(math.radians(-158.9)), ry + 1.80 * math.sin(math.radians(-158.9))),
            normal=(1.0, 0.0), face_bin=0, tier=1, cell_keys=((80, 1),), cell_count=6,
        )
        pb = NflbPatch(
            xy=(rx + 1.50 * math.cos(math.radians(-85.1)), ry + 1.50 * math.sin(math.radians(-85.1))),
            normal=(0.0, 1.0), face_bin=2, tier=1, cell_keys=((90, 0),), cell_count=6,
        )
        pose = NflbPose(xy=(rx, ry), yaw=math.radians(-158.9), tier=1, target_patches=(p128, pa, pb), patch_count=3)
        headings = mgr.arrival_scan_headings(pose, (rx, ry), pose.yaw, SCAN_HALF_FOV_720P)
        self.assertEqual(len(headings), 2)
        all_dwell = [pose.yaw] + list(headings)
        min_off_deg = min(abs(math.degrees(wrap_angle(brg_marker - h))) for h in all_dwell)
        self.assertLess(
            min_off_deg, 27.0,
            f"Close 0.78 m patch edge marker (+43.1 deg) must stay well inside 32 deg HFOV, got {min_off_deg:.1f} deg",
        )
        # Verify exact quad_readable_mask passes for the +43.1 deg marker on p128's planar edge
        m128_xy = np.array([[p128.xy[0] - 0.20, p128.xy[1]]], dtype=np.float64)
        m128_n = np.array([[0.0, -1.0]], dtype=np.float64)
        self.assertTrue(
            any(
                bool(quad_readable_mask(_camera_xy_for_yaw((rx, ry), h), h, m128_xy, m128_n)[0])
                for h in all_dwell
            ),
            f"p128 edge marker failed quad_readable_mask under dwell headings {all_dwell}",
        )

        # End-to-end plan_tour aligns every stop's pose.yaw with Heading #1 (exact optical edges)
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        fill(3.0, 3.0, 3.5, 3.5, 100)
        fill(7.0, 3.0, 7.5, 3.5, 100)
        tour = mgr.plan_tour(grid, res, origin, (1.5, 1.5), half_fov_rad=SCAN_HALF_FOV_720P)
        self.assertGreaterEqual(len(tour), 2)
        for p in tour:
            self.assertGreater(len(p.target_patches), 0)
            spans = [
                _patch_optical_span(tp, p.xy, mgr.patch_size_m, mgr.marker_size_m)
                for tp in p.target_patches
            ]
            exp_yaw, _, _, _ = optimal_heading_set_cover(spans, SCAN_HALF_FOV_720P, arr_yaw_buf=math.radians(5.0))
            self.assertAlmostEqual(abs(wrap_angle(p.yaw - exp_yaw)), 0.0, places=5)

    def test_t3_verifier_directed_035m_arrival_yaw_minus3_edge_020m_quad_readable(self):
        """Verifier v11a.8.1 directed regression: 0.50 m planar patch, 0.35 m arrival, yaw -3 deg, +0.20 m target."""
        cam_k = np.array([[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        phys_hf = math.atan((0.5 * DEFAULT_WIDTH_PX) / DEFAULT_FX)  # 32.143 deg
        mgr = NflbSweepPlanner(patch_size_m=0.50, marker_size_m=0.10, heading_set_cover_enabled=True)
        # 0.50 m planar host patch centered at (0.35, 0.0) facing robot at (0.0, 0.0) (0.45 m requested -> 0.35 m actual)
        patch = NflbPatch(
            xy=(0.35, 0.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((7, 0),), cell_count=6,
        )
        pose = NflbPose(xy=(0.0, 0.0), yaw=0.0, tier=1, target_patches=(patch,), patch_count=1)
        ryaw = math.radians(-3.0)

        # Confirm the +0.20 m target's actual optical edge (+0.25 m) sits at +34.084 deg > 32.143 deg and FAILS at arrival
        cam_arr = _camera_xy_for_yaw((0.0, 0.0), ryaw)
        edge_angle_deg = math.degrees(wrap_angle(math.atan2(0.25 - cam_arr[1], 0.35 - cam_arr[0]) - ryaw))
        self.assertAlmostEqual(edge_angle_deg, 34.084, places=2)
        self.assertGreater(edge_angle_deg, math.degrees(phys_hf))
        tgt_xy = np.array([[0.35, 0.20]], dtype=np.float64)
        tgt_n = np.array([[-1.0, 0.0]], dtype=np.float64)
        self.assertFalse(
            bool(quad_readable_mask(cam_arr, ryaw, tgt_xy, tgt_n, camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX)[0])
        )

        # Under BOTH scan_half_fov (~28.14 deg) and raw physical half-FOV (~32.14 deg), arrival_scan_headings
        # must schedule residual heading(s) (>= 0.075 rad step) so quad_readable_mask passes for the entire patch!
        s_grid = np.linspace(-0.20, 0.20, 21)
        all_pts = np.column_stack([np.full_like(s_grid, 0.35), s_grid])
        all_n = np.repeat(tgt_n, len(s_grid), axis=0)
        for hf_arg in (SCAN_HALF_FOV_720P, phys_hf, math.radians(30.0)):
            follow = mgr.arrival_scan_headings(
                pose, (0.0, 0.0), ryaw, hf_arg,
                camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            )
            self.assertGreaterEqual(len(follow), 1, f"Expected residual heading(s) for hf={math.degrees(hf_arg):.2f} deg")
            # Every step must exceed _sector_turn's 0.07 rad threshold
            prev = ryaw
            for h in follow:
                self.assertGreaterEqual(abs(wrap_angle(h - prev)), 0.075)
                prev = h
            # Final quad_readable_mask check passes across every point [-0.20, +0.20] (including +0.20 m!)
            cov = np.zeros(len(s_grid), dtype=bool)
            for h in [ryaw] + list(follow):
                cov |= quad_readable_mask(
                    _camera_xy_for_yaw((0.0, 0.0), h), h, all_pts, all_n,
                    camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                )
            self.assertTrue(bool(cov[-1]), f"+0.20 m target failed quad_readable_mask under {[ryaw] + list(follow)}")
            self.assertTrue(bool(np.all(cov)), f"Some planar edge target failed quad_readable_mask: {s_grid[~cov]}")

    def test_t3_wide_and_oblique_patch_unclipped_optical_edges_and_quad_readable(self):
        """Ultra-close (0.30 m) and 45 deg oblique patches never clip spans and pass quad_readable_mask."""
        cam_k = np.array([[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        mgr = NflbSweepPlanner(patch_size_m=0.50, marker_size_m=0.10, heading_set_cover_enabled=True)

        # 1) Ultra-close 0.30 m head-on patch (full span > 2 * scan_hf -> partitioned without clipping)
        p_close = NflbPatch(xy=(0.30, 0.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((6, 0),), cell_count=6)
        pose_close = NflbPose(xy=(0.0, 0.0), yaw=0.0, tier=1, target_patches=(p_close,), patch_count=1)
        hs_close = mgr.arrival_scan_headings(
            pose_close, (0.0, 0.0), 0.0, SCAN_HALF_FOV_720P,
            camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertGreaterEqual(len(hs_close), 1)
        for s in (-0.20, -0.10, 0.0, 0.10, 0.20):
            q = np.array([[0.30, s]], dtype=np.float64)
            n = np.array([[-1.0, 0.0]], dtype=np.float64)
            self.assertTrue(
                any(
                    bool(quad_readable_mask(_camera_xy_for_yaw((0.0, 0.0), h), h, q, n, camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX)[0])
                    for h in [0.0] + list(hs_close)
                ),
                f"s={s} failed quad_readable_mask at 0.30 m arrival",
            )

        # 2) 45 deg oblique close patch at 0.55 m, robot arrives facing -15 deg off
        ang = math.radians(45.0)
        n_obl = (-math.cos(ang), -math.sin(ang))
        t_obl = (-n_obl[1], n_obl[0])
        p_obl = NflbPatch(xy=(0.55, 0.0), normal=n_obl, face_bin=5, tier=1, cell_keys=((11, 0),), cell_count=6)
        pose_obl = NflbPose(xy=(0.0, 0.0), yaw=0.0, tier=1, target_patches=(p_obl,), patch_count=1)
        ryaw_obl = math.radians(-15.0)
        hs_obl = mgr.arrival_scan_headings(
            pose_obl, (0.0, 0.0), ryaw_obl, SCAN_HALF_FOV_720P,
            camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        for s in (-0.20, -0.10, 0.0, 0.10, 0.20):
            q = np.array([[0.55 + s * t_obl[0], s * t_obl[1]]], dtype=np.float64)
            n = np.array([n_obl], dtype=np.float64)
            h_dir = math.atan2(q[0, 1], q[0, 0])
            if not bool(quad_readable_mask(_camera_xy_for_yaw((0.0, 0.0), h_dir), h_dir, q, n, camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX)[0]):
                continue
            self.assertTrue(
                any(
                    bool(quad_readable_mask(_camera_xy_for_yaw((0.0, 0.0), h), h, q, n, camera_k=cam_k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX)[0])
                    for h in [ryaw_obl] + list(hs_obl)
                ),
                f"Oblique s={s} failed quad_readable_mask under {[ryaw_obl] + list(hs_obl)}",
            )

    @unittest.skipUnless(HAS_ROS_DEMO, "ROS2/DemoAutopilot runtime required")
    def test_t3_demo_autopilot_keeps_arrival_and_per_heading_dwell_unchanged(self):
        """DemoAutopilot NFLB arrival keeps max(DWELL_MIN, scan_dwell) and per-heading scan_dwell untouched."""
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.finished = False
        node.started = 0.0
        node.limit = 600.0
        node.rec = None
        node.action_kind = "coverage"
        node.action_start = 10.0
        node.action_timeout = 35.0
        node.cancel_requested = False
        node.prog_cancelled = False
        node.goal = object()
        node.pending = False
        node.observe_until = 0.0
        node.need_scan = False
        node.force_scan = False
        node.scan_dwell = 0.5
        node.scan_policy = "sector"
        node.sweep_queue = deque()
        node.face_goal = False
        node.step_left = 0.0
        node.arrival_component = None
        node.follow_path_handoff = None
        node.perimeter = SimpleNamespace(active=False)
        node.perimeter_goal = None
        node.perimeter_scan = False
        node.goal_xy = (5.0, 4.0)
        node.goal_start_xy = (1.0, 1.0)
        node.instant_aborts = 0
        node.fast_escape = False
        node.blocked = BlockedZones()
        node.trail = SimpleNamespace(points=[])
        node.stuck = SimpleNamespace(failed=lambda: None)
        node.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
        node.transit = None
        node.weak_holder = None
        node.surface_route = None
        node.furniture_goal = None
        node.observed = []
        node.robot = lambda: np.array([5.0, 4.0, 0.0], dtype=float)
        node.visits = SimpleNamespace(remember_view=lambda pose, now: None)
        node.marker_reacquire = False
        node.strike_limit = 0
        node.guard_radial = None
        node._guard_at = -math.inf
        node.nflb_heading_set_cover_enabled = True
        node.camera_k = np.array([[DEFAULT_FX, 0.0, 640.0], [0.0, DEFAULT_FX, 360.0], [0.0, 0.0, 1.0]])
        node.camera_width_px = 1280
        node.camera_height_px = 720
        node.map_msg = object()
        node.map_version = 1
        z_min_calls = []
        node.raised = SimpleNamespace(
            version=1,
            augment=lambda *a, **k: (_ for _ in ()).throw(AssertionError("T3 must not augment scene_grid on arrival")),
            z_min_grid=lambda shape, res, orig, key=None: (z_min_calls.append(key), np.full(shape, np.inf, dtype=np.float64))[1],
        )
        grid, res, origin, _ = _make_room_grid(10.0, 8.0, res=0.05)
        node.grid_info = lambda: (grid, res, origin)
        node.scan_half_fov = lambda: SCAN_HALF_FOV_720P
        node.events = []
        node._now_val = 250.0
        node.now = lambda: node._now_val
        node.event = lambda name, **kw: node.events.append((name, kw))
        node._robot_offline = lambda: False
        node._is_stale_result_future = lambda fut: False
        node._pop_frontier_streak_req = lambda *a, **k: False
        node._pop_gv_nav_req = lambda *a, **k: False
        node._pop_compact_lookback_result = lambda *a, **k: None
        node._maybe_finish_gv_scan = lambda: None

        p_a = _make_patch(5.0, 4.0, -75.0, 2.5, idx=1)
        p_b = _make_patch(5.0, 4.0, +75.0, 2.5, idx=2)
        h0, _, _, _ = optimal_heading_set_cover(
            [(math.radians(-75.0), math.atan2(0.25, 2.5)), (math.radians(+75.0), math.atan2(0.25, 2.5))],
            SCAN_HALF_FOV_720P,
        )
        pose = NflbPose(xy=(5.0, 4.0), yaw=h0, tier=1, target_patches=(p_a, p_b), patch_count=2)
        node._pose = lambda: (5.0, 4.0, h0)
        node._nflb = NflbSweepPlanner(heading_set_cover_enabled=True)
        node._nflb.tour = [pose]
        node._pop_nflb_result = lambda fut, h: pose

        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))
        node.result(fut)

        # Arrival dwell untouched: max(DWELL_MIN, scan_dwell); height-resolved z_min_grid called once (no augment)
        self.assertEqual(len(z_min_calls), 1)
        self.assertAlmostEqual(node.observe_until, 250.0 + max(DWELL_MIN, node.scan_dwell), places=3)
        # Exactly 1 follow-up heading queued (not 3-4)
        self.assertEqual(len(node.sweep_queue), 1)

        # Completing that spin heading keeps per-heading scan_dwell untouched!
        node.sweep_queue.clear()
        node.action_kind = "scan"
        node.goal = object()
        node._pop_nflb_result = lambda fut, h: None
        node._now_val = 254.0
        node.observe_until = 0.0
        node.result(fut)
        self.assertAlmostEqual(node.observe_until, 254.0 + node.scan_dwell, places=3)


if __name__ == "__main__":
    unittest.main()
