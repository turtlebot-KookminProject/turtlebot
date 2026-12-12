"""Regression tests for combo-v9.5/v9.6 approach_goal/reacquire confirm-range cap
(snapped & raw estimate, >=0.12 m general_goal_checker tolerance + slack, strict
inward framing floor), attempt-0 0 deg head-on priority with retry-only bearing
cycling (0, +-22, +-38 deg), safe_grid main-component guard, and double-check
verification of hybrid-normal 45 deg incidence floor across both Tier 1 and Tier 2.
"""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from scipy import ndimage

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC / "osp_tb4", WS_SRC / "autopilot_package"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from osp_tb4.core import (  # noqa: E402
    approach_goal,
    safe_grid,
    set_safe_grid_main_component_guard,
    snap_target_to_surface,
    world_to_cell,
)
from view_incidence import ViewIncidence  # noqa: E402

try:
    from autopilot_package.autopilot import (  # noqa: E402
        APPROACH_CAM_BACK_M,
        APPROACH_RETRY_BEARINGS,
        Autopilot,
        reacquire_view,
    )
    HAS_AUTOPILOT = True
except Exception:
    HAS_AUTOPILOT = False

try:
    from tiered_seen import Tiers  # noqa: E402
    HAS_TIERS = True
except Exception:
    HAS_TIERS = False


class TestApproachConfirmRangeAndBearingCycle(unittest.TestCase):
    def setUp(self):
        set_safe_grid_main_component_guard(False)

    def tearDown(self):
        set_safe_grid_main_component_guard(False)

    def _open_room_with_wall(self, size=120, wall_col=20):
        grid = np.zeros((size, size), dtype=np.int8)
        grid[:, :wall_col] = 100
        return grid

    def test_confirm_range_cap_rejects_unconfirmable_far_band_and_clears_012_outward_stop(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        grid_far_only = grid.copy()
        grid_far_only[20:100, 20:47] = 100
        robot = (3.6, 3.0)
        target = (1.0, 3.0)
        # Legacy max_distance=1.8 accepts d ~ 1.625 m (> confirm_max_range - CAM_BACK = 1.59 m!)
        g_legacy = approach_goal(
            grid_far_only, res, origin, robot, target,
            standoff=1.4, require_visibility=False, surface_normal=(1.0, 0.0),
        )
        self.assertIsNotNone(g_legacy)
        d_legacy = float(np.linalg.norm(np.asarray(g_legacy) - np.asarray(target)))
        self.assertGreater(d_legacy, 1.55)
        self.assertLess(d_legacy, 1.80)

        # Capped to confirm_max_range_m - CAM_BACK - 0.14 = 1.65 - 0.0596 - 0.14 = 1.4504 m:
        cap = 1.65 - 0.0596 - 0.14
        g_capped = approach_goal(
            grid_far_only, res, origin, robot, target,
            standoff=1.4, require_visibility=False, surface_normal=(1.0, 0.0),
            max_distance=cap,
        )
        self.assertIsNone(g_capped)

        # Verifier Hold #2 regression: standoff=1.5667 on open room with general_goal_checker
        # xy_goal_tolerance = 0.12 m -> even a 0.12 m outward stop MUST stay <= 1.65 m optical!
        g_open_cap = approach_goal(
            grid, res, origin, robot, target,
            standoff=1.5667, require_visibility=True, surface_normal=(1.0, 0.0),
            goal_clearance=0.36, quantization_pad=True, max_distance=cap,
            use_view_bearing_cone=True,
            bearing_offsets=(0.0, math.radians(22), math.radians(-22), math.radians(38), math.radians(-38)),
        )
        self.assertIsNotNone(g_open_cap)
        d_open = float(np.linalg.norm(np.asarray(g_open_cap) - np.asarray(target)))
        self.assertLess(d_open, cap)
        self.assertLessEqual(d_open + 0.0596 + 0.12, 1.65)

    def test_verifier_hold1_snap_target_cap_bounds_both_snapped_and_raw_estimate(self):
        """Verifier Hold #1: when target_xy lies behind a wall (e.g. x=0.70 or x=0.82 behind
        wall x=1.0) and snap_target_to_surface shifts it forward to ~0.975, the returned goal
        must satisfy max(d_snap, d_raw) < cap so optical range to the original estimate stays
        <= 1.65 m even with a +0.12 m outward stop!
        """
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        robot = (3.2, 3.0)
        cap = 1.65 - 0.0596 - 0.14
        for raw_x in (0.70, 0.82, 1.00):
            raw_target = (raw_x, 3.0)
            snapped = snap_target_to_surface(grid, res, origin, raw_target, robot_xy=robot, max_snap=1.0)
            for standoff in (1.0, 1.45, 1.5667, 1.75):
                g = approach_goal(
                    grid, res, origin, robot, raw_target,
                    standoff=standoff, require_visibility=True, surface_normal=(1.0, 0.0),
                    goal_clearance=0.36, quantization_pad=True, max_distance=cap,
                    use_view_bearing_cone=True,
                    bearing_offsets=(0.0, math.radians(22), math.radians(-22), math.radians(38), math.radians(-38)),
                )
                self.assertIsNotNone(g, f"raw_x={raw_x}, standoff={standoff} returned None")
                d_snap = float(np.linalg.norm(np.asarray(g) - np.asarray(snapped)))
                d_raw = float(np.linalg.norm(np.asarray(g) - np.asarray(raw_target)))
                self.assertLess(d_snap, cap)
                self.assertLess(d_raw, cap)
                self.assertLessEqual(d_raw + 0.0596 + 0.12, 1.65)

    def test_view_bearing_cone_honors_rotated_bearing_on_retries(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        target = (1.0, 3.0)
        normal = (1.0, 0.0)
        robot = (2.2, 2.95)
        cap = 1.65 - 0.0596 - 0.14
        bearings = (0.0, math.radians(22), math.radians(-22), math.radians(38), math.radians(-38))

        for brg_deg in (22.0, -22.0, 38.0, -38.0):
            brg = math.radians(brg_deg)
            g = approach_goal(
                grid, res, origin, robot, target,
                standoff=1.0, require_visibility=True, surface_normal=normal,
                view_bearing=brg, goal_clearance=0.36, quantization_pad=True,
                max_distance=cap, use_view_bearing_cone=True, bearing_offsets=bearings,
            )
            self.assertIsNotNone(g, f"bearing {brg_deg} deg returned None")
            vec = np.asarray(g, float) - np.asarray(target, float)
            d = float(np.linalg.norm(vec))
            self.assertLess(d, cap)
            ang_deg = math.degrees(math.atan2(vec[1], vec[0]))
            if brg_deg > 0:
                self.assertGreater(ang_deg, 5.0, f"expected positive angle for +{brg_deg}, got {ang_deg:.1f}")
            else:
                self.assertLess(ang_deg, -5.0, f"expected negative angle for {brg_deg}, got {ang_deg:.1f}")
            self.assertLessEqual(abs(ang_deg), 48.0, f"angle {ang_deg:.1f} exceeded frontal cone")
            self.assertLessEqual(abs(ang_deg - brg_deg), 22.0)

    def test_attempt0_stays_strictly_head_on_before_off_axis_and_retries_cycle_with_clearance(self):
        """W3 screen10 5x guard: on attempt 0 (view_bearing=0, no avoid_points), cascade
        clearance 0.36 -> 0.30 m along 0 deg head-on FIRST instead of forcing an oblique
        +-38 deg pose; on retries (attempt >= 1), cycle off-axis bearings with strict-first clearance.
        """
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        # Narrow chute along 0 deg (occ_dist <= 0.35 m < 0.385 m padded tier), while +-38 deg is wide open (> 0.50 m)
        grid[53, 33:50] = 100   # y = 2.675
        grid[67, 33:50] = 100   # y = 3.375
        occ_dist = ndimage.distance_transform_edt(grid < 65) * res
        target = (1.0, 3.0)
        normal = (1.0, 0.0)
        robot = (3.5, 3.0)
        cap = 1.65 - 0.0596 - 0.14
        bearings = (0.0, math.radians(22), math.radians(-22), math.radians(38), math.radians(-38))

        # Attempt 0: MUST stay 0 deg head-on (<= 21.5 deg) by cascading clearance down to 0.30 m first!
        g0 = approach_goal(
            grid, res, origin, robot, target,
            standoff=1.1, require_visibility=True, surface_normal=normal,
            view_bearing=0.0, goal_clearance=0.36, quantization_pad=True,
            max_distance=cap, use_view_bearing_cone=True, bearing_offsets=bearings,
        )
        self.assertIsNotNone(g0)
        v0 = np.asarray(g0, float) - np.asarray(target, float)
        ang0 = abs(math.degrees(math.atan2(v0[1], v0[0])))
        self.assertLess(ang0, 22.0, f"attempt 0 should stay head-on 0 deg, got {ang0:.1f} deg")
        self.assertLess(float(np.linalg.norm(v0)), cap)

        # Retry (attempt 1: view_bearing=+22 deg, avoid_points=[g0]): MUST cycle to high-clearance off-axis (> 0.385 m)!
        g1 = approach_goal(
            grid, res, origin, robot, target,
            standoff=1.1, require_visibility=True, surface_normal=normal,
            view_bearing=math.radians(22.0), goal_clearance=0.36, quantization_pad=True,
            max_distance=cap, use_view_bearing_cone=True, bearing_offsets=bearings,
            avoid_points=[g0], avoid_radius=0.50,
        )
        self.assertIsNotNone(g1)
        r1, c1 = world_to_cell(g1, res, origin)
        self.assertGreater(occ_dist[r1, c1], 0.385)
        self.assertLess(float(np.linalg.norm(np.asarray(g1) - np.asarray(target))), cap)
        self.assertGreaterEqual(float(np.linalg.norm(np.asarray(g1) - np.asarray(g0))), 0.49)

    def test_bearing_cycling_routes_around_occluding_pillar_on_attempt0_fallback_and_retries(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        target = (1.0, 3.0)
        normal = (1.0, 0.0)
        robot = (3.2, 3.0)
        cap = 1.65 - 0.0596 - 0.14
        bearings = (0.0, math.radians(22), math.radians(-22), math.radians(38), math.radians(-38))

        # Place an occluding pillar dead-center along 0 deg
        grid[57:63, 27:31] = 100
        g0 = approach_goal(
            grid, res, origin, robot, target,
            standoff=1.1, require_visibility=True, surface_normal=normal,
            view_bearing=0.0, goal_clearance=0.36, quantization_pad=True,
            max_distance=cap, use_view_bearing_cone=True, bearing_offsets=bearings,
        )
        self.assertIsNotNone(g0)
        v0 = np.asarray(g0, float) - np.asarray(target, float)
        ang0 = math.degrees(math.atan2(v0[1], v0[0]))
        self.assertGreater(abs(ang0), 10.0)
        self.assertLessEqual(abs(ang0), 48.0)

        g1 = approach_goal(
            grid, res, origin, robot, target,
            standoff=1.1, require_visibility=True, surface_normal=normal,
            view_bearing=math.radians(22.0), goal_clearance=0.36, quantization_pad=True,
            max_distance=cap, use_view_bearing_cone=True, bearing_offsets=bearings,
            avoid_points=[g0], avoid_radius=0.50,
        )
        self.assertIsNotNone(g1)
        self.assertGreaterEqual(float(np.linalg.norm(np.asarray(g1) - np.asarray(g0))), 0.49)

    @unittest.skipUnless(HAS_AUTOPILOT, "Autopilot requires ROS 2 rclpy environment")
    def test_verifier_hold3_reacquire_view_keeps_marker_in_frame_at_inward_stop(self):
        """Verifier Hold #3: reacquire_view must NEVER lower the framing floor when the band
        is narrow; for every returned goal, the top black edge must remain strictly inside the
        image (>= 3 px) at the worst-case -0.12 m inward stop AND optical distance <= 1.65 m
        at the worst-case +0.12 m outward stop.
        """
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        normal = np.array([1.0, 0.0])
        robot = np.array([3.2, 3.0])
        K = np.array([[1018.552, 0.0, 640.0], [0.0, 1018.552, 360.0], [0.0, 0.0, 1.0]])
        cap = 1.65 - APPROACH_CAM_BACK_M - 0.14
        near_margin = 0.14
        size = 0.18

        for h in (0.35, 0.55, 0.60, 0.63, 0.645, 0.655, 0.665, 0.675):
            target = np.array([1.0, 3.0, h])
            v = reacquire_view(
                grid, res, origin, robot, target, normal, 1.0, size,
                K, 720, [], lambda pts: np.ones(len(pts), dtype=bool), 10.0,
                max_distance=cap, near_margin=near_margin,
            )
            if h >= 0.645:
                # For cy=360, near(0.14) >= 1.52 m > cap=1.4504 m: impossible to guarantee BOTH
                # inward framing AND outward confirm range -> must return None (never -6.5 px clip!)
                self.assertIsNone(v, f"h={h} should return None instead of clipping top edge")
            elif v is not None:
                d = float(np.linalg.norm(v[0] - target[:2]))
                # Outward worst-case stop (+0.12 m) stays inside 1.65 m optical!
                self.assertLessEqual(d + APPROACH_CAM_BACK_M + 0.12, 1.65)
                # Inward worst-case stop (-0.12 m) keeps top black edge strictly inside image!
                v_top_inward = 360.0 - 1018.552 * (h + 0.5 * size - 0.24353) / (d - 0.12 + APPROACH_CAM_BACK_M)
                self.assertGreaterEqual(
                    v_top_inward, 3.0,
                    f"h={h}, d={d:.3f}: top edge left image at inward stop ({v_top_inward:.2f} px)",
                )

        # Standard marker (h=0.55 m) MUST succeed cleanly within the safe band
        v_std = reacquire_view(
            grid, res, origin, robot, np.array([1.0, 3.0, 0.55]), normal, 1.0, size,
            K, 720, [], lambda pts: np.ones(len(pts), dtype=bool), 10.0,
            max_distance=cap, near_margin=near_margin,
        )
        self.assertIsNotNone(v_std)

    def test_safe_grid_main_component_guard_escapes_tiny_corner_island_without_wall_teleport(self):
        from local_views import frontier_goals_outside

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        # 1) Real observed-free narrow pinch (0.50 m doorway, 0 safe cells at 0.30 m inflation)
        # connecting a tiny < 25-cell corner alcove to a large main room: guard MUST rescue!
        grid_pinch = np.full((100, 100), 100, dtype=np.int8)
        grid_pinch[20:80, 31:80] = 0        # large main room (>> 25 safe cells; safe starts at col 34 on row 50)
        grid_pinch[43:57, 15:29] = 0        # small 14x14 alcove (~4-9 safe cells at cols 22..23, < 25)
        grid_pinch[45:55, 29:31] = 0        # 0.50 m observed-free doorway pinch (0 safe cells at cols 29..30)
        robot_pinch = (27.5 * res, 50.5 * res)
        sg_legacy = safe_grid(grid_pinch, res, robot_pinch, origin, clearance=0.30, main_component_guard=False)
        sg_guarded = safe_grid(grid_pinch, res, robot_pinch, origin, clearance=0.30, main_component_guard=True)
        self.assertGreater(int(sg_legacy.sum()), 0)
        self.assertLess(int(sg_legacy.sum()), 25)
        self.assertGreater(int(sg_guarded.sum()), 500)

        # 2) Verifier Hold #3 (unknown barrier): 2-cell unobserved (-1) band separating robot's
        # 80-cell free region from a huge room (free_connected=False) MUST NEVER jump across!
        grid_unk = np.full((100, 100), -1, dtype=np.int8)
        grid_unk[10:20, 10:18] = 0          # 80 free cells on robot side (rows 10..19, cols 10..17)
        grid_unk[10:80, 20:80] = 0          # huge 4200-cell room on far side (2-cell unknown gap at cols 18..19)
        robot_unk = (16.5 * res, 15.5 * res)
        sg_u_off = safe_grid(grid_unk, res, robot_unk, origin, clearance=0.30, main_component_guard=False)
        sg_u_on = safe_grid(grid_unk, res, robot_unk, origin, clearance=0.30, main_component_guard=True)
        self.assertTrue(bool(sg_u_off[15, 16]))
        self.assertTrue(bool(sg_u_on[15, 16]), "guard must keep robot's own 80-cell component")
        self.assertFalse(bool(sg_u_on[:, 20:].any()), "guard must NEVER cross 2-cell unknown band")
        set_safe_grid_main_component_guard(True)
        try:
            fg_unk = frontier_goals_outside([], grid_unk, res, origin, robot_unk)
            for gx, gy in fg_unk:
                _, gc = world_to_cell((gx, gy), res, origin)
                self.assertLess(gc, 18, f"frontier goal ({gx:.3f},{gy:.3f}) crossed unknown barrier!")
        finally:
            set_safe_grid_main_component_guard(False)

        # 3) Verifier Hold #3 (occupied barrier): 2-cell occupied (100) wall separating robot's
        # 80-cell free region from a huge room MUST NEVER jump across the wall!
        grid_occ = np.full((100, 100), 100, dtype=np.int8)
        grid_occ[10:20, 10:18] = 0          # 80 free cells on robot side
        grid_occ[10:80, 20:80] = 0          # huge room across 2-cell wall at cols 18..19
        sg_o_on = safe_grid(grid_occ, res, robot_unk, origin, clearance=0.30, main_component_guard=True)
        self.assertFalse(bool(sg_o_on[:, 20:].any()), "guard must NEVER cross 2-cell occupied wall")

        # 4) Genuine large secondary room (>= 18% of largest) MUST NOT teleport across a 1-cell wall!
        grid3 = np.zeros((100, 100), dtype=np.int8)
        grid3[:, 45] = 100
        robot_left = (43.5 * res, 50.5 * res)
        sg_left = safe_grid(grid3, res, robot_left, origin, clearance=0.30, main_component_guard=True)
        self.assertGreater(int(sg_left.sum()), 500)
        self.assertTrue(np.all(np.argwhere(sg_left)[:, 1] < 45))

    @unittest.skipUnless(HAS_AUTOPILOT, "Autopilot requires ROS 2 rclpy environment")
    def test_v101_verifier_hold1_approach_cache_revalidates_after_target_estimate_moves(self):
        """Verifier Hold #1: moving target estimate by 7.6 cm (0.739 -> 0.663) or 7.4 cm
        (1.039 -> 0.965) OR even a small 1.5 cm move that pushes a cached goal past max_dist
        must invalidate the stale cache entry and recompute within max_dist (< 1.4504 m).
        """
        n = SimpleNamespace()
        n.camera_k = np.array([[1018.552, 0.0, 640.0], [0.0, 1018.552, 360.0], [0.0, 0.0, 1.0]])
        n.reacquire_height_px = 720
        n.confirm_max_range_m = 1.65
        n.approach_confirm_range_cap = True
        n.approach_confirm_margin_m = 0.14
        n.approach_bearing_cycle = True
        n.approach_goal_clearance = 0.36
        n.goal_clearance_quantization_pad = True
        n.adaptive = True
        n.map_version = 1
        n._approach_cache_version = 1
        n.approach_cache = {}
        n._target_framing_min = {}
        n.now = lambda: 10.0
        n.measured = lambda _k, fn: fn()
        n._approach_max_distance = lambda legacy_max=1.8: Autopilot._approach_max_distance(n, legacy_max)

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        robot = (3.2, 3.0)
        cap = n._approach_max_distance(1.8)

        for x_start, x_updated in ((0.739, 0.663), (1.039, 0.965)):
            n.approach_cache.clear()
            g_first = Autopilot.approach(
                n, grid, res, origin, robot, (x_start, 3.0), (1.0, 0.0), 1.45, 0.0,
            )
            self.assertIsNotNone(g_first)
            self.assertLess(float(np.linalg.norm(np.asarray(g_first) - np.array([x_start, 3.0]))), cap)

            g_updated = Autopilot.approach(
                n, grid, res, origin, robot, (x_updated, 3.0), (1.0, 0.0), 1.45, 0.0,
            )
            self.assertIsNotNone(g_updated)
            d_raw = float(np.linalg.norm(np.asarray(g_updated) - np.array([x_updated, 3.0])))
            self.assertLess(d_raw, cap, f"stale cache exceeded cap: d_raw={d_raw:.4f} >= {cap:.4f}")
            self.assertLessEqual(d_raw + APPROACH_CAM_BACK_M + 0.12, 1.65)

        # Even a tiny 2.0 cm target move (< 0.03 m) that pushes a boundary goal over cap MUST recompute!
        n.approach_cache.clear()
        g_b0 = Autopilot.approach(n, grid, res, origin, robot, (0.739, 3.0), (1.0, 0.0), 1.45, 0.0)
        self.assertIsNotNone(g_b0)
        # Move target left by 0.02 m so g_b0 (x=2.175) has d_raw = 2.175 - 0.719 = 1.456 > 1.4504
        g_b1 = Autopilot.approach(n, grid, res, origin, robot, (0.719, 3.0), (1.0, 0.0), 1.45, 0.0)
        self.assertIsNotNone(g_b1)
        d_b1 = float(np.linalg.norm(np.asarray(g_b1) - np.array([0.719, 3.0])))
        self.assertLess(d_b1, cap)

    @unittest.skipUnless(HAS_AUTOPILOT, "Autopilot requires ROS 2 rclpy environment")
    def test_v101_verifier_hold2_ordinary_approach_and_target_view_enforce_worst_case_framing(self):
        """Verifier Hold #2: ordinary approach path (both target_view -> approach AND
        approach_goal with min_distance) must enforce the same worst-case inward framing
        floor as reacquire_view: reject h=0.675 m / size=0.18 m (which would clip by -28.9 px
        at -0.119 m inward stop), and accept h=0.56 m / 0.60 m strictly inside [min_d, cap).
        """
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        robot = (3.2, 3.0)
        K = np.array([[1018.552, 0.0, 640.0], [0.0, 1018.552, 360.0], [0.0, 0.0, 1.0]])
        cap = 1.65 - APPROACH_CAM_BACK_M - 0.14
        size = 0.18

        def make_node(height_m, target_x):
            n = SimpleNamespace()
            n.camera_k = K
            n.camera_height_px = 720
            n.reacquire_height_px = 720
            n.approach_standoff_max_m = 1.0
            n.confirm_max_range_m = 1.65
            n.approach_confirm_range_cap = True
            n.approach_confirm_margin_m = 0.14
            n.approach_bearing_cycle = True
            n.approach_goal_clearance = 0.36
            n.goal_clearance_quantization_pad = True
            n.adaptive = True
            n.irls_marker_fusion = False
            n.size_agnostic = False
            n.real_framing = True
            n.map_version = 1
            n._approach_cache_version = 1
            n.approach_cache = {}
            n._target_framing_min = {}
            n.now = lambda: 10.0
            n.measured = lambda _k, fn: fn()
            n.point_estimate = lambda tr: np.array([target_x, 3.0, height_m])
            n._size_estimate = lambda tr: size
            n.tf_point = lambda v: np.asarray(v, float)
            n._approach_max_distance = lambda legacy_max=1.8: Autopilot._approach_max_distance(n, legacy_max)
            return n

        # h = 0.675 m, size = 0.18 m: impossible to keep full marker in frame at -0.119 m AND <= 1.65 m at +0.119 m!
        for tx in (1.0, 0.70, 0.82):
            n_hi = make_node(0.675, tx)
            tr = dict(normals=[np.array([1.0, 0.0, 0.0])], sizes=[size], attempt_count=0, points=[np.array([tx, 3.0, 0.675])])
            p, normal, standoff, bearing = Autopilot.target_view(n_hi, tr)
            g = Autopilot.approach(n_hi, grid, res, origin, robot, p[:2], normal, standoff, bearing)
            self.assertIsNone(g, f"h=0.675, tx={tx} must return None instead of clipping marker at inward stop")

        # h = 0.56 m and h = 0.60 m on wall x=1.0: feasible band [min_d, cap) MUST return valid goal
        # keeping top edge strictly inside frame (>= 3 px) at -0.12 m AND optical <= 1.65 m at +0.12 m!
        for h_ok in (0.48, 0.56, 0.60):
            n_ok = make_node(h_ok, 1.0)
            tr = dict(normals=[np.array([1.0, 0.0, 0.0])], sizes=[size], attempt_count=0, points=[np.array([1.0, 3.0, h_ok])])
            p, normal, standoff, bearing = Autopilot.target_view(n_ok, tr)
            g = Autopilot.approach(n_ok, grid, res, origin, robot, p[:2], normal, standoff, bearing)
            self.assertIsNotNone(g, f"h={h_ok} should find a valid frameable+confirmable goal")
            d = float(np.linalg.norm(np.asarray(g) - np.array([1.0, 3.0])))
            self.assertLessEqual(d + APPROACH_CAM_BACK_M + 0.12, 1.65)
            v_top_inward = 360.0 - 1018.552 * (h_ok + 0.5 * size - 0.24353) / (d - 0.12 + APPROACH_CAM_BACK_M)
            self.assertGreaterEqual(v_top_inward, 3.0, f"h={h_ok}: top edge clipped ({v_top_inward:.1f} px)")

        # End-to-end DemoAutopilot.target_view -> DemoAutopilot.approach & Autopilot.tick ordinary path
        try:
            import demo_autopilot as da
        except Exception:
            da = None
        if da is not None:
            dm = da.DemoAutopilot.__new__(da.DemoAutopilot)
            dm.camera_k = K
            dm.camera_height_px = 720
            dm.reacquire_height_px = 720
            dm.real_framing = True
            dm.size_agnostic = False
            dm.approach_standoff_max_m = 1.0
            dm.confirm_max_range_m = 1.65
            dm.approach_confirm_range_cap = True
            dm.approach_confirm_margin_m = 0.14
            dm.approach_bearing_cycle = True
            dm.approach_goal_clearance = 0.36
            dm.goal_clearance_quantization_pad = True
            dm.adaptive = True
            dm.irls_marker_fusion = False
            dm.map_version = 1
            dm._approach_cache_version = 1
            dm.approach_cache = {}
            dm._target_framing_min = {}
            dm._too_high_logged = set()
            dm.too_high_skip = set()
            dm._suppressed_aliases = set()
            dm.now = lambda: 10.0
            dm.measured = lambda _k, fn: fn()
            dm.tf_point = lambda v: np.asarray(v, float)
            dm._allowed = lambda xy: (True, "")
            dm.event = MagicMock()
            tr_hi = dict(
                points=[np.array([1.0, 3.0, 0.675])],
                quality_points=[],
                normals=[np.array([1.0, 0.0, 0.0])],
                sizes=[0.18],
                stamps=[9.5],
                attempt_count=0,
                confirmed=False,
            )
            dm.tracks = {7: tr_hi}
            p_d, n_d, s_d, b_d = dm.target_view(tr_hi)
            self.assertIsNone(dm.approach(grid, res, origin, robot, p_d[:2], n_d, s_d, b_d))

            # Full ordinary tick path: must NOT dispatch navigate(..., 'approach') for unframeable h=0.675!
            dm.finished = False
            dm.requested = True
            dm.map_msg = object()
            dm.navigation_readiness = SimpleNamespace(ready=True)
            dm.started = 0.0
            dm.limit = 600.0
            dm.last_status = 10.0
            dm.last_clock = 10.0
            dm.clock_wall = 0.0
            dm.target_count = 3
            dm.marker_reacquire = False
            dm.goal = None
            dm.pending = False
            dm.observe_until = 0.0
            dm.need_scan = False
            dm.pending_structures = []
            dm.local_views = []
            dm.attempts = {}
            dm.visited = []
            dm.robot = lambda: np.asarray(robot, float)
            dm.grid_info = lambda: (grid, res, origin)
            dm.navigate = MagicMock()
            dm.finish = MagicMock()
            dm.report = MagicMock()
            with patch.object(da.v13, "frontier_goals", return_value=[]):
                Autopilot.tick(dm)
            dm.navigate.assert_not_called()

    @unittest.skipUnless(HAS_AUTOPILOT, "Autopilot requires ROS 2 rclpy environment")
    def test_v102_verifier_oblique_4corner_xy_and_yaw_tolerance_framing(self):
        """combo-v10.2 Verifier Hold #1: every approach & reacquire goal (including 45 deg
        oblique retries) must keep ALL 4 marker corners strictly inside [0, 1280] x [0, 720]
        under joint Nav2 stopping tolerances (||dxy|| <= 0.12 m, |dyaw| <= 0.15 rad).
        """
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._open_room_with_wall(120, wall_col=20)
        robot = (3.2, 3.0)
        K = np.array([[1018.552, 0.0, 640.0], [0.0, 1018.552, 360.0], [0.0, 0.0, 1.0]])
        fx, fy, cx, cy = 1018.552, 1018.552, 640.0, 360.0
        target = np.array([1.0, 3.0])
        normal = np.array([1.0, 0.0])

        def assert_all_4_corners_in_frame(goal_xy, h_m, sz_m, tag):
            gx, gy = float(goal_xy[0]), float(goal_xy[1])
            yaw0 = math.atan2(target[1] - gy, target[0] - gx)
            # Check outward confirm range (+0.12 m)
            d0 = math.hypot(target[0] - gx, target[1] - gy)
            self.assertLessEqual(d0 + APPROACH_CAM_BACK_M + 0.12, 1.65, f"{tag}: outward stop > 1.65 m")
            # Exhaustive 16-direction XY circle (r=0.12 m) x 3 yaw errors (-0.15, 0, +0.15 rad) x 4 corners
            for k in range(16):
                ang = k * (2.0 * math.pi / 16.0)
                px = gx + 0.12 * math.cos(ang)
                py = gy + 0.12 * math.sin(ang)
                for dyaw in (-0.15, 0.0, 0.15):
                    psi = yaw0 + dyaw
                    fvx, fvy = math.cos(psi), math.sin(psi)
                    rvx, rvy = fvy, -fvx
                    cam_x = px - APPROACH_CAM_BACK_M * fvx
                    cam_y = py - APPROACH_CAM_BACK_M * fvy
                    for side in (-0.5, 0.5):
                        for vert in (-0.5, 0.5):
                            qx = target[0]
                            qy = target[1] + side * sz_m
                            qz = h_m + vert * sz_m
                            vx, vy, vz = qx - cam_x, qy - cam_y, qz - 0.24353
                            zc = vx * fvx + vy * fvy
                            xc = vx * rvx + vy * rvy
                            yc = -vz
                            self.assertGreater(zc, 0.15, f"{tag}: behind camera")
                            u = cx + fx * xc / zc
                            v = cy + fy * yc / zc
                            self.assertGreaterEqual(u, 0.0, f"{tag}: left clip u={u:.2f}")
                            self.assertLessEqual(u, 1280.0, f"{tag}: right clip u={u:.2f}")
                            self.assertGreaterEqual(v, 0.0, f"{tag}: top clip v={v:.2f}")
                            self.assertLessEqual(v, 720.0, f"{tag}: bottom clip v={v:.2f}")

        n = SimpleNamespace()
        n.camera_k = K
        n.camera_width_px = 1280
        n.camera_height_px = 720
        n.reacquire_height_px = 720
        n.approach_standoff_max_m = 1.0
        n.confirm_max_range_m = 1.65
        n.approach_confirm_range_cap = True
        n.approach_confirm_margin_m = 0.14
        n.approach_bearing_cycle = True
        n.approach_goal_clearance = 0.36
        n.goal_clearance_quantization_pad = True
        n.adaptive = True
        n.irls_marker_fusion = False
        n.size_agnostic = False
        n.map_version = 1
        n._approach_cache_version = 1
        n.approach_cache = {}
        n._target_framing_min = {}
        n.now = lambda: 10.0
        n.measured = lambda _k, fn: fn()
        n.tf_point = lambda v: np.asarray(v, float)
        n._approach_max_distance = lambda legacy_max=1.8: Autopilot._approach_max_distance(n, legacy_max)

        checked_goals = 0
        for h_m in (0.48, 0.52, 0.56, 0.58, 0.60, 0.605, 0.615, 0.645, 0.675):
            for sz_m in (0.18, 0.20, 0.22, 0.25):
                n.point_estimate = lambda _tr, _h=h_m: np.array([1.0, 3.0, _h])
                n._size_estimate = lambda _tr, _s=sz_m: _s
                prev = []
                for attempt in range(5):
                    tr = dict(
                        normals=[np.array([1.0, 0.0, 0.0])],
                        sizes=[sz_m],
                        attempt_count=attempt,
                        points=[np.array([1.0, 3.0, h_m])],
                    )
                    p, nrm, st, brg = Autopilot.target_view(n, tr)
                    g = Autopilot.approach(
                        n, grid, res, origin, robot, p[:2], nrm, st, brg,
                        avoid_points=prev if prev else None,
                        target_z=h_m, target_size=sz_m,
                    )
                    if g is not None:
                        checked_goals += 1
                        assert_all_4_corners_in_frame(g, h_m, sz_m, f"approach h={h_m} sz={sz_m} att={attempt}")
                        prev.append(np.asarray(g, float)[:2].copy())
                # Also verify reacquire_view on the same height/size!
                rv = reacquire_view(
                    grid, res, origin, np.asarray(robot), np.array([1.0, 3.0, h_m]),
                    normal, 1.0, sz_m, K, 720, [], lambda pts: np.ones(len(pts), dtype=bool), 10.0,
                    max_distance=n._approach_max_distance(1.75), near_margin=0.14,
                )
                if rv is not None:
                    assert_all_4_corners_in_frame(rv[0], h_m, sz_m, f"reacquire h={h_m} sz={sz_m}")
        self.assertGreater(checked_goals, 80, "sweep must verify a broad set of accepted approach goals")

    def test_v102_verifier_safe_grid_initial_035_seed_respects_unknown_barrier(self):
        """combo-v10.2 Verifier Hold #2: when the robot's cell is observed free (0 <= grid < 65)
        but excluded from inflated `safe` (too close to an obstacle), the initial <= 0.35 m
        seeding MUST NOT jump across a 1-2 cell unknown (-1) band into a disconnected region
        (both with main_component_guard=False and main_component_guard=True).
        """
        from local_views import frontier_goals_outside
        from osp_tb4.core import cells_to_world

        for res, origin, unk_cols in (
            (0.05, (0.1, -0.2, 0.45), 1),
            (0.04, (0.1, -0.2, 0.0), 2),
            (0.06, (0.1, -0.2, -0.7), 1),
        ):
            grid = np.full((90, 90), 100, dtype=np.int8)
            # Small narrow free corridor on left (height 7 cells <= 0.42 m -> 0 safe cells at 0.30 m!)
            grid[38:45, 21:34] = 0
            # 1-2 cell unknown (-1) barrier at cols 34..34+unk_cols
            grid[30:60, 34:34 + unk_cols] = -1
            # Huge safe open room right beyond the unknown barrier (safe starts at col 34+unk_cols)
            grid[15:75, 34 + unk_cols:80] = 0
            # Robot sits in observed free cell (41, 32): <= 0.35 m from safe cells on the far side!
            robot_xy = cells_to_world(np.array([41]), np.array([32]), res, origin)[0]
            for guard in (False, True):
                sg = safe_grid(grid, res, robot_xy, origin, clearance=0.30, main_component_guard=guard)
                self.assertFalse(
                    bool(sg[:, 34 + unk_cols:].any()),
                    f"res={res} origin={origin} unk_cols={unk_cols} guard={guard}: jumped across unknown band!",
                )
                set_safe_grid_main_component_guard(guard)
                try:
                    fg = frontier_goals_outside([], grid, res, origin, robot_xy)
                    self.assertEqual(fg, [], f"frontier_goals_outside leaked across unknown band (guard={guard})")
                finally:
                    set_safe_grid_main_component_guard(False)

    @unittest.skipUnless(HAS_AUTOPILOT, "Autopilot requires ROS 2 rclpy environment")
    def test_autopilot_target_view_and_approach_wiring_flag_gated(self):
        n = SimpleNamespace()
        n.camera_k = np.array([[1018.55, 0.0, 640.0], [0.0, 1018.55, 360.0], [0.0, 0.0, 1.0]])
        n.approach_standoff_max_m = 1.0
        n.confirm_max_range_m = 1.65
        n.approach_confirm_range_cap = True
        n.approach_confirm_margin_m = 0.14
        n.approach_bearing_cycle = True
        n.approach_goal_clearance = 0.36
        n.goal_clearance_quantization_pad = True
        n.adaptive = True
        n.irls_marker_fusion = False
        n.map_version = 1
        n._approach_cache_version = 1
        n.approach_cache = {}
        n.now = lambda: 10.0
        n.measured = lambda _k, fn: fn()
        n.point_estimate = lambda tr: np.array([1.0, 3.0, 0.35])
        n._size_estimate = lambda tr: 0.19
        n.tf_point = lambda v: np.asarray(v, float)
        n._approach_max_distance = lambda legacy_max=1.8: Autopilot._approach_max_distance(n, legacy_max)

        got_on = []
        for k in range(5):
            tr = dict(normals=[np.array([1.0, 0.0, 0.0])], sizes=[0.19], attempt_count=k)
            _, _, _, brg = Autopilot.target_view(n, tr)
            got_on.append(round(math.degrees(brg), 1))
        self.assertEqual(got_on, [0.0, 22.0, -22.0, 38.0, -38.0])

        n.approach_bearing_cycle = False
        got_off = []
        for k in range(3):
            tr = dict(normals=[np.array([1.0, 0.0, 0.0])], sizes=[0.19], attempt_count=k)
            _, _, _, brg = Autopilot.target_view(n, tr)
            got_off.append(brg)
        self.assertEqual(got_off, [0.0, -0.5, 0.5])

        self.assertAlmostEqual(n._approach_max_distance(1.8), 1.65 - 0.0596 - 0.14, places=4)
        n.approach_confirm_range_cap = False
        self.assertAlmostEqual(n._approach_max_distance(1.8), 1.8, places=4)

        n.approach_confirm_range_cap = True
        n.approach_bearing_cycle = True
        grid = self._open_room_with_wall(120, wall_col=20)
        g0 = Autopilot.approach(n, grid, 0.05, (0.0, 0.0, 0.0), (2.5, 3.0), (1.0, 3.0), (1.0, 0.0), 1.0, 0.0)
        self.assertIsNotNone(g0)
        g1 = Autopilot.approach(
            n, grid, 0.05, (0.0, 0.0, 0.0), (2.5, 3.0), (1.0, 3.0), (1.0, 0.0), 1.0, math.radians(22.0),
            avoid_points=[g0],
        )
        self.assertIsNotNone(g1)
        self.assertGreater(float(np.linalg.norm(np.asarray(g1) - np.asarray(g0))), 0.30)


class TestHybridNormal45DegFloorDoubleCheck(unittest.TestCase):
    def _compact_underdesk_grid(self):
        grid = np.zeros((80, 80), dtype=np.int8)
        grid[39:41, 39:41] = 100
        return grid

    def test_hybrid_normal_enforces_45deg_floor_on_formerly_unknown_cells(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._compact_underdesk_grid()
        pt = np.array([[2.025, 2.025]])

        vi_old = ViewIncidence(
            min_edge_px=22.0, marker_size=0.05, fx=1018.55,
            max_incidence_deg=45.0, unknown_normal_cos=0.7071, hybrid_normal=False,
        )
        vi_old.update(grid, res, origin, key=1)
        _, known_old = vi_old.normals(pt)
        self.assertFalse(bool(known_old[0]))

        vi_new = ViewIncidence(
            min_edge_px=22.0, marker_size=0.05, fx=1018.55,
            max_incidence_deg=45.0, unknown_normal_cos=0.7071, hybrid_normal=True,
        )
        vi_new.update(grid, res, origin, key=1)
        n_new, known_new = vi_new.normals(pt)
        self.assertTrue(bool(known_new[0]))

        n_vec = n_new[0] / np.linalg.norm(n_new[0])
        t_vec = np.array([-n_vec[1], n_vec[0]])
        r = 0.95
        for deg, expect_keep in ((0.0, True), (30.0, True), (42.0, True), (48.0, False), (60.0, False), (75.0, False)):
            rad = math.radians(deg)
            viewer = pt[0] + r * (math.cos(rad) * n_vec + math.sin(rad) * t_vec)
            kept = bool(vi_new.keep(pt, viewer)[0])
            self.assertEqual(kept, expect_keep)

        solid = np.full((40, 40), 100, dtype=np.int8)
        vi_new.update(solid, res, origin, key=2)
        pt_interior = np.array([[1.0, 1.0]])
        _, known_int = vi_new.normals(pt_interior)
        self.assertFalse(bool(known_int[0]))
        self.assertFalse(bool(vi_new.keep(pt_interior, np.array([1.9, 1.0]))[0]))

    @unittest.skipUnless(HAS_TIERS, "Tiers requires osp_tb4")
    def test_tier1_tiers_inc_enforces_same_45deg_floor_on_hybrid_cells(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = self._compact_underdesk_grid()
        pt = np.array([[2.025, 2.025]])

        fake_node = SimpleNamespace(
            seen_size_m=0.05,
            seen_edge=22.0,
            size_min=0.10,
            seen_max_incidence_deg=45.0,
            seen_unknown_normal_cos=0.7071,
            seen_hybrid_normal=True,
            size_agnostic=False,
            face_views=False,
            visibility=SimpleNamespace(cell_size=0.15, max_range=3.5),
            raised=None,
            map_version=1,
            seen_min_distance=lambda: 0.85,
            _seen_cam_xy=None,
            map_msg=object(),
            grid_info=lambda: (grid, res, origin),
            event=MagicMock(),
            now=lambda: 10.0,
            started=0.0,
        )
        tiers = Tiers(fake_node, switch_s=120.0)
        tiers.inc.set_fx(1018.55)
        tiers.inc.size = 0.10
        tiers.inc.update(grid, res, origin, key=(1, 0))
        n_t1, known_t1 = tiers.inc.normals(pt)
        self.assertTrue(bool(known_t1[0]))
        n_vec = n_t1[0] / np.linalg.norm(n_t1[0])
        t_vec = np.array([-n_vec[1], n_vec[0]])
        v_60 = pt[0] + 1.0 * (math.cos(math.radians(60.0)) * n_vec + math.sin(math.radians(60.0)) * t_vec)
        v_20 = pt[0] + 1.0 * (math.cos(math.radians(20.0)) * n_vec + math.sin(math.radians(20.0)) * t_vec)
        self.assertFalse(bool(tiers.inc.keep(pt, v_60)[0]))
        self.assertTrue(bool(tiers.inc.keep(pt, v_20)[0]))


if __name__ == "__main__":
    unittest.main()
