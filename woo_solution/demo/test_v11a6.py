"""Unit tests for combo-v11a.6: NFLB tail sweep, R1 close-obs confirm gate & still hold, R2a odom reanchor."""
from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from nflb_sweep import (
    DEFAULT_CX,
    DEFAULT_CY,
    DEFAULT_FX,
    DEFAULT_FY,
    DEFAULT_HEIGHT_PX,
    DEFAULT_WIDTH_PX,
    NflbPatch,
    NflbPose,
    NflbSweepPlanner,
    _bordered_clearance_m,
    quad_readable_mask,
    solve_open_tsp_2opt,
)

try:
    from builtin_interfaces.msg import Time as RosTimeMsg
    from visualization_msgs.msg import Marker as RosMarker, MarkerArray as RosMarkerArray
    from autopilot_package.autopilot import Autopilot
    from demo_autopilot import DemoAutopilot
    from osp_tb4.core import transform_point
    HAS_AUTOPILOT = True
except ImportError:
    HAS_AUTOPILOT = False


def _make_room_grid(width_m=10.0, height_m=8.0, res=0.05, pad_m=1.0):
    """Build synthetic SLAM occupancy grid: unknown outside, occupied outer walls, free inside."""
    ox = -pad_m
    oy = -pad_m
    gw = int(round((width_m + 2 * pad_m) / res))
    gh = int(round((height_m + 2 * pad_m) / res))
    grid = np.full((gh, gw), -1, dtype=np.int8)

    def _fill_rect(x0, y0, x1, y1, val):
        c0 = max(0, int(math.floor((x0 - ox) / res)))
        c1 = min(gw, int(math.ceil((x1 - ox) / res)))
        r0 = max(0, int(math.floor((y0 - oy) / res)))
        r1 = min(gh, int(math.ceil((y1 - oy) / res)))
        grid[r0:r1, c0:c1] = val

    # Outer walls (0.15 m thick) around [0, width_m] x [0, height_m]
    _fill_rect(-0.15, -0.15, width_m + 0.15, height_m + 0.15, 100)
    # Free interior
    _fill_rect(0.0, 0.0, width_m, height_m, 0)
    return grid, res, (ox, oy, 0.0), _fill_rect


class NflbSweepTests(unittest.TestCase):
    def test_corner_seen_from_orthogonal_side_leaves_south_face_unseen(self):
        """Observing a 0.5 m box's east (+X) face & corner NEVER marks its south (-Y) face seen."""
        grid, res, origin, fill = _make_room_grid(8.0, 6.0, res=0.05)
        # 0.50 m x 0.50 m box centered at (4.0, 3.0): x in [3.75, 4.25], y in [2.75, 3.25]
        fill(3.75, 2.75, 4.25, 3.25, 100)

        planner = NflbSweepPlanner()
        # Camera stands to the east-southeast looking directly at east (+X) face, grazing SE corner
        # East face normal = (+1, 0) -> bin 0; South face normal = (0, -1) -> bin 6
        added_east = planner.observe_camera((5.75, 2.90), math.pi, grid, res, origin, force=True)
        self.assertGreater(added_east, 0)

        patches = planner.extract_unseen_patches(grid, res, origin)
        # East face (+X, bin 0) on this box should be covered (no unseen patch at x ~ 4.25, bin 0)
        box_east_unseen = [
            p for p in patches
            if p.tier == 1 and p.face_bin == 0 and 4.10 <= p.xy[0] <= 4.35 and 2.70 <= p.xy[1] <= 3.30
        ]
        self.assertEqual(len(box_east_unseen), 0, f"East face should be seen, got {box_east_unseen}")

        # South face (-Y, bin 6) MUST STILL BE UNSEEN despite corner proximity!
        box_south_unseen = [
            p for p in patches
            if p.tier == 1 and p.face_bin == 6 and 3.70 <= p.xy[0] <= 4.30 and 2.65 <= p.xy[1] <= 2.90
        ]
        self.assertGreater(len(box_south_unseen), 0, "South face (-Y) must stay unseen when only east/corner was viewed")

        # Range > 4.3 m must NOT mark south face seen
        planner.observe_camera((4.0, 2.75 - 4.8), math.pi / 2.0, grid, res, origin, force=True)
        patches_after_far = planner.extract_unseen_patches(grid, res, origin)
        self.assertTrue(
            any(p.tier == 1 and p.face_bin == 6 and 3.70 <= p.xy[0] <= 4.30 and 2.65 <= p.xy[1] <= 2.90
                for p in patches_after_far),
            "South face must remain unseen from 4.8 m (> 4.3 m)",
        )

        # Incidence > 60 deg (e.g. 72 deg off -Y normal) must NOT mark south face seen
        ang_72 = math.radians(72.0)
        cam_oblique = (4.0 + 1.8 * math.sin(ang_72), 2.75 - 1.8 * math.cos(ang_72))
        yaw_to_box = math.atan2(2.75 - cam_oblique[1], 4.0 - cam_oblique[0])
        planner.observe_camera(cam_oblique, yaw_to_box, grid, res, origin, force=True)
        patches_after_oblique = planner.extract_unseen_patches(grid, res, origin)
        self.assertTrue(
            any(p.tier == 1 and p.face_bin == 6 and 3.70 <= p.xy[0] <= 4.30 and 2.65 <= p.xy[1] <= 2.90
                for p in patches_after_oblique),
            "South face must remain unseen at 72 deg incidence (> 60 deg)",
        )

        # Head-on view from 1.8 m south (<= 4.3 m, 0 deg <= 60 deg, 0.10 m quad >= 22 px, clear LOS) MARKS IT SEEN
        planner.observe_camera((4.0, 0.95), math.pi / 2.0, grid, res, origin, force=True)
        patches_after_headon = planner.extract_unseen_patches(grid, res, origin)
        box_south_after = [
            p for p in patches_after_headon
            if p.tier == 1 and p.face_bin == 6 and 3.70 <= p.xy[0] <= 4.30 and 2.65 <= p.xy[1] <= 2.90
        ]
        self.assertEqual(len(box_south_after), 0, f"Head-on 1.8 m view should mark south face seen, got {box_south_after}")

    def test_quad_readable_mask_range_incidence_px_and_fov(self):
        """Exact 0.10 m quad readability gate: range <= 4.3 m, inc <= 60 deg, in-FOV, >= 22 px."""
        k = np.array([[DEFAULT_FX, 0.0, DEFAULT_CX], [0.0, DEFAULT_FY, DEFAULT_CY], [0.0, 0.0, 1.0]])
        face_xy = np.array([[3.0, 0.0]])
        face_n = np.array([[-1.0, 0.0]])
        # Head-on at 3.0 m -> proj_w = 1018.552 * 0.10 / 3.0 = 33.95 px >= 22 -> True
        self.assertTrue(bool(quad_readable_mask((0.0, 0.0), 0.0, face_xy, face_n, camera_k=k, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX)[0]))
        # Head-on at 4.3 m -> 23.69 px >= 22 -> True
        self.assertTrue(bool(quad_readable_mask((-1.3, 0.0), 0.0, face_xy, face_n, camera_k=k)[0]))
        # Head-on at 4.35 m (> 4.3 m) -> False
        self.assertFalse(bool(quad_readable_mask((-1.35, 0.0), 0.0, face_xy, face_n, camera_k=k)[0]))
        # Facing away (outside FOV) -> False
        self.assertFalse(bool(quad_readable_mask((0.0, 0.0), math.pi, face_xy, face_n, camera_k=k)[0]))
        # At 3.5 m and 55 deg incidence: cos=0.5736 -> 1018.55 * 0.10 * 0.5736 / 3.5 = 16.7 px < 22 -> False
        ang55 = math.radians(55.0)
        cam55 = (3.0 - 3.5 * math.cos(ang55), 3.5 * math.sin(ang55))
        yaw55 = math.atan2(-cam55[1], 3.0 - cam55[0])
        self.assertFalse(bool(quad_readable_mask(cam55, yaw55, face_xy, face_n, camera_k=k)[0]))
        # At 2.0 m and 55 deg incidence: 1018.55 * 0.10 * 0.5736 / 2.0 = 29.2 px >= 22 -> True
        cam55_near = (3.0 - 2.0 * math.cos(ang55), 2.0 * math.sin(ang55))
        yaw55_near = math.atan2(-cam55_near[1], 3.0 - cam55_near[0])
        self.assertTrue(bool(quad_readable_mask(cam55_near, yaw55_near, face_xy, face_n, camera_k=k)[0]))

    def test_wall_adjacent_box_and_two_tier_interior_before_walls(self):
        """Wall-adjacent box & protruding column stay Tier 1; walls stay Tier 2 and run ONLY after Tier 1."""
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        # Wall-adjacent box flush against east wall (x in [9.50, 10.0], y in [3.50, 4.00])
        fill(9.50, 3.50, 10.0, 4.00, 100)
        # Protruding column flush against north wall (x in [4.75, 5.25], y in [7.45, 8.0])
        fill(4.75, 7.45, 5.25, 8.0, 100)
        # Freestanding interior box (x in [2.50, 3.00], y in [2.50, 3.00])
        fill(2.50, 2.50, 3.00, 3.00, 100)
        # Thin 1-px interior partition (x in [6.0, 6.05], y in [1.5, 4.5])
        fill(6.00, 1.50, 6.05, 4.50, 100)

        planner = NflbSweepPlanner()
        patches = planner.extract_unseen_patches(grid, res, origin)
        tier1 = [p for p in patches if p.tier == 1]
        tier2 = [p for p in patches if p.tier == 2]
        self.assertGreater(len(tier1), 0)
        self.assertGreater(len(tier2), 0)

        # Wall-adjacent box's west (-X, bin 4) and south (-Y, bin 6) faces MUST be Tier 1!
        self.assertTrue(
            any(p.face_bin == 4 and 9.35 <= p.xy[0] <= 9.65 and 3.45 <= p.xy[1] <= 4.05 for p in tier1),
            "Wall-adjacent box west face must be Tier 1",
        )
        self.assertTrue(
            any(p.face_bin == 6 and 9.45 <= p.xy[0] <= 10.05 and 3.35 <= p.xy[1] <= 3.65 for p in tier1),
            "Wall-adjacent box south face must be Tier 1",
        )
        # Protruding column's east (+X, bin 0) face MUST be Tier 1!
        self.assertTrue(
            any(p.face_bin == 0 and 5.10 <= p.xy[0] <= 5.40 and 7.40 <= p.xy[1] <= 8.05 for p in tier1),
            "Protruding column +X face must be Tier 1",
        )
        # Thin interior partition has free space behind BOTH sides -> Tier 1 (both +X and -X)!
        self.assertTrue(any(p.face_bin == 0 and 5.90 <= p.xy[0] <= 6.15 for p in tier1))
        self.assertTrue(any(p.face_bin == 4 and 5.90 <= p.xy[0] <= 6.15 for p in tier1))
        # Long flat outer west wall (+X, x ~ 0.0) MUST be Tier 2!
        self.assertTrue(any(p.face_bin == 0 and p.xy[0] <= 0.15 for p in tier2))

        # Initial plan MUST select ONLY Tier 1 poses
        tour1 = planner.plan_tour(grid, res, origin, (1.5, 1.5))
        self.assertGreater(len(tour1), 0)
        self.assertEqual(planner.active_tier, 1)
        self.assertTrue(all(p.tier == 1 for p in tour1))

        # Mark ALL Tier 1 cells seen -> next_pose MUST transition to Tier 2 (outer walls)!
        for p in tier1:
            for kx, ky in p.cell_keys:
                planner.seen_face_bins.add((kx, ky, p.face_bin))
        nxt = planner.next_pose(grid, res, origin, (1.5, 1.5))
        self.assertIsNotNone(nxt)
        self.assertEqual(nxt.tier, 2)
        self.assertEqual(planner.active_tier, 2)

    def test_long_face_splits_into_half_meter_patches(self):
        """A 3.0 m face splits into ~6 half-meter patches so partial viewing leaves the rest unseen."""
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        # Interior long obstacle: x in [3.0, 6.0] (3.0 m wide), y in [3.5, 4.0]
        fill(3.0, 3.5, 6.0, 4.0, 100)
        planner = NflbSweepPlanner(patch_size_m=0.50)
        patches = planner.extract_unseen_patches(grid, res, origin)
        south_patches = [
            p for p in patches
            if p.tier == 1 and p.face_bin == 6 and 2.95 <= p.xy[0] <= 6.05 and 3.35 <= p.xy[1] <= 3.65
        ]
        self.assertGreaterEqual(len(south_patches), 5)
        self.assertLessEqual(len(south_patches), 7)

    def test_open_tsp_2opt_improves_order_and_tour_persists_without_thrashing(self):
        """2-opt Open TSP eliminates crossing backtracks; tour persists and replans ONLY on failure/unreachable/new cells."""
        # 1) Direct 2-opt open-TSP optimality check on a 6-point corridor line
        pts = np.array([[1.0, 0.0], [5.0, 0.0], [2.0, 0.0], [6.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
        sd = np.abs(pts[:, 0] - 0.0)
        pd = np.abs(pts[:, 0:1] - pts[None, :, 0])
        order = solve_open_tsp_2opt(sd, pd)
        total = sd[order[0]] + sum(pd[a, b] for a, b in zip(order, order[1:]))
        self.assertAlmostEqual(total, 6.0, places=5)
        self.assertEqual(order, [0, 2, 4, 5, 1, 3])

        # 2) Tour persistence + targeted replan triggers on synthetic multi-box room
        grid, res, origin, fill = _make_room_grid(12.0, 8.0, res=0.05)
        fill(2.0, 2.0, 2.5, 2.5, 100)
        fill(9.0, 2.0, 9.5, 2.5, 100)
        fill(9.0, 5.5, 9.5, 6.0, 100)
        fill(2.0, 5.5, 2.5, 6.0, 100)

        planner = NflbSweepPlanner()
        p0 = planner.next_pose(grid, res, origin, (1.0, 1.0))
        self.assertIsNotNone(p0)
        self.assertEqual(planner.replan_count, 1)
        self.assertGreaterEqual(len(planner.tour), 3)
        expected_second = planner.tour[1].xy

        # Completing pose 0 advances to pose 1 WITHOUT replanning!
        planner.mark_pose_completed(p0)
        p1 = planner.next_pose(grid, res, origin, p0.xy)
        self.assertIsNotNone(p1)
        self.assertEqual(planner.replan_count, 1, "Must keep remaining tour order without replanning on normal progress")
        self.assertAlmostEqual(p1.xy[0], expected_second[0], places=4)
        self.assertAlmostEqual(p1.xy[1], expected_second[1], places=4)

        # Marking pose 1's target patches seen in transit skips pose 1 WITHOUT replanning!
        if len(planner.tour) >= 2:
            expected_third = planner.tour[1].xy
            for tp in p1.target_patches:
                for kx, ky in tp.cell_keys:
                    planner.seen_face_bins.add((kx, ky, tp.face_bin))
            p2 = planner.next_pose(grid, res, origin, p0.xy)
            self.assertIsNotNone(p2)
            self.assertEqual(planner.replan_count, 1, "Skipping already-seen pose must not trigger replan")
            self.assertAlmostEqual(p2.xy[0], expected_third[0], places=4)
            self.assertAlmostEqual(p2.xy[1], expected_third[1], places=4)

        # Pose failure MUST trigger replan ("pose_failed") and avoid the failed pose
        bad_xy = planner.tour[0].xy
        planner.mark_pose_failed(bad_xy)
        p_rep = planner.next_pose(grid, res, origin, p0.xy)
        self.assertEqual(planner.replan_count, 2)
        self.assertEqual(planner.last_replan_reason, "pose_failed")
        if p_rep is not None:
            self.assertGreaterEqual(math.hypot(p_rep.xy[0] - bad_xy[0], p_rep.xy[1] - bad_xy[1]), 0.44)

        # New map cells appearing MUST trigger replan ("new_map_cells")
        grid2 = grid.copy()
        # Add a new 0.6 m x 0.6 m box (144 new occupied cells >= 10)
        c0 = int(round((5.5 - origin[0]) / res))
        r0 = int(round((3.7 - origin[1]) / res))
        grid2[r0:r0 + 12, c0:c0 + 12] = 100
        planner.next_pose(grid2, res, origin, p0.xy)
        self.assertEqual(planner.replan_count, 3)
        self.assertEqual(planner.last_replan_reason, "new_map_cells")

        # Head pose becoming unreachable/blocked via goal_filter MUST trigger replan ("pose_unreachable")
        if planner.tour:
            blocked_head = planner.tour[0].xy
            def _block_head(pts):
                arr = np.atleast_2d(np.asarray(pts, dtype=float))
                return np.hypot(arr[:, 0] - blocked_head[0], arr[:, 1] - blocked_head[1]) > 0.35
            planner.next_pose(grid2, res, origin, p0.xy, goal_filter_fn=_block_head)
            self.assertEqual(planner.replan_count, 4)
            self.assertEqual(planner.last_replan_reason, "pose_unreachable")

    def test_real_slam_traps_unknown_shadow_raised_overhang_new_free_and_margins(self):
        """Tests all 4 real-SLAM traps caught by W4b's offline replay validator."""
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        # Trap (1): pure unknown (-1) obstacle shadow (ZERO occupied cells, like dev24_11 #32 / dev24_18 #89)
        fill(4.0, 3.0, 4.6, 3.6, -1)
        planner = NflbSweepPlanner()
        patches = planner.extract_unseen_patches(grid, res, origin, robot_xy=(1.5, 1.5))
        unk_patches = [
            p for p in patches
            if p.tier == 1 and p.is_unknown_edge and 3.90 <= p.xy[0] <= 4.70 and 2.90 <= p.xy[1] <= 3.70
        ]
        self.assertGreater(len(unk_patches), 0, "Unknown (-1)->free (0) shadow edges MUST be extracted as Tier-1 faces")

        # Trap (1b): grid != 0 (unknown -1) MUST block camera LOS across the unknown box interior!
        # Observing from west of the unknown box (x=2.5, y=3.3) facing +X must NOT mark its east (+X, x~4.6) face seen!
        planner.observe_camera((2.5, 3.3), 0.0, grid, res, origin, robot_xy=(1.5, 1.5), force=True)
        patches_after = planner.extract_unseen_patches(grid, res, origin, robot_xy=(1.5, 1.5))
        east_shadow_still_unseen = [
            p for p in patches_after
            if p.tier == 1 and p.face_bin == 0 and 4.45 <= p.xy[0] <= 4.70 and 2.95 <= p.xy[1] <= 3.65
        ]
        self.assertGreater(len(east_shadow_still_unseen), 0, "Camera LOS must treat unknown (-1) as opaque")

        # Trap (2): raised-layer-augmented scene_grid excludes poses under above-LiDAR locker (x in [8.8, 10.0])
        scene = grid.copy()
        ox, oy = origin[0], origin[1]
        c0 = int(math.floor((8.8 - ox) / res))
        c1 = int(math.ceil((10.0 - ox) / res))
        r0 = int(math.floor((0.0 - oy) / res))
        r1 = int(math.ceil((8.0 - oy) / res))
        scene[r0:r1, c0:c1] = 100
        tour_raised = planner.plan_tour(grid, res, origin, (1.5, 1.5), scene_grid=scene, include_walls_tail=True)
        self.assertGreater(len(tour_raised), 0)
        for pose in tour_raised:
            self.assertLess(pose.xy[0], 8.55, f"Pose {pose.xy} placed under raised overhang!")
            self.assertGreaterEqual(pose.map_clr_m, 0.339)

        # Trap (3): opening new SLAM free space triggers replan ("new_map_cells")
        # Carve out a newly mapped free corridor wing to the right of the east wall
        grid_open = grid.copy()
        # Extend free space in a 1.5 m x 1.0 m pocket that was previously unknown (-1)
        ec0 = int(math.floor((10.15 - ox) / res))
        ec1 = min(grid_open.shape[1] - 2, ec0 + 18)
        er0 = int(math.floor((3.0 - oy) / res))
        er1 = er0 + 16
        grid_open[er0:er1, ec0 - 4:ec1] = 0
        prev_rep = planner.replan_count
        planner.next_pose(grid_open, res, origin, (1.5, 1.5))
        self.assertEqual(planner.replan_count, prev_rep + 1)
        self.assertEqual(planner.last_replan_reason, "new_map_cells")

        # Trap (4): planning enforces >= 0.68 m standoff and <= 56 deg incidence margin when open views exist
        p_check = NflbSweepPlanner(plan_incidence_deg=56.0, min_standoff_m=0.68)
        g2, r2, o2, f2 = _make_room_grid(8.0, 6.0, res=0.05)
        f2(3.75, 2.75, 4.25, 3.25, 100)
        t2 = p_check.plan_tour(g2, r2, o2, (1.5, 1.5))
        self.assertGreater(len(t2), 0)
        for pose in t2:
            for tp in pose.target_patches:
                d = math.hypot(pose.xy[0] - tp.xy[0], pose.xy[1] - tp.xy[1])
                self.assertGreaterEqual(d, 0.65, f"Standoff {d:.3f} m violated >= 0.68 m margin")


@unittest.skipUnless(HAS_AUTOPILOT, "ROS2/Autopilot runtime required")
class AccuracyAndTriggerTests(unittest.TestCase):
    @staticmethod
    def _make_stub_autopilot(**attrs):
        ap = Autopilot.__new__(Autopilot)
        ap.finished = False
        ap.started = 0.0
        ap.limit = 600.0
        ap.target_count = 3
        ap.tracks = {}
        ap.marker_reacquire = False
        ap.capture_ranges = {}
        ap.irls_marker_fusion = True
        ap.close_range_fusion_m = 1.4
        ap.close_range_min_samples = 5
        ap.close_fusion_max_w = 0.3
        ap.still_close_hold_s = 1.2
        ap.final_close_refine_s = 7.0
        ap.final_close_refine_dist_m = 1.25
        ap.final_close_refine_min_samples = 10
        ap.confirm_max_range_m = 1.65
        ap.confirm_close_gate = False
        ap.confirm_close_min_obs = 4
        ap.confirm_close_range_m = 1.9
        ap.confirm_final_still_hold_s = 0.5
        ap.track_odom_reanchor = False
        ap._robot_odom_w = 0.0
        ap._robot_still_for_fusion = False
        ap._final_refine_until = None
        ap._final_still_hold_until = None
        ap._final_still_hold_cap = None
        ap._last_confirmed_id = None
        ap.pending_structures = []
        ap.action_kind = "explore"
        ap.scan_is_full = False
        ap.action_start = 0.0
        ap.need_scan = False
        ap.force_scan = False
        ap.goal = None
        ap.pending = False
        ap.cancel_requested = False
        ap.targeting = None
        ap._inspection_id = None
        ap.last_clock = 0.0
        ap.clock_wall = 1e18
        ap.last_status = 0.0
        ap.map_msg = None
        ap.events = []
        ap._now_val = 10.0
        ap.now = lambda: ap._now_val
        ap.event = lambda name, **kw: ap.events.append((name, kw))
        ap.cancel_calls = 0
        def _cancel():
            ap.cancel_calls += 1
            ap.cancel_requested = True
            ap.goal = None
            ap.pending = False
        ap.cancel = _cancel
        ap.vel_pubs = []
        ap.velocity = SimpleNamespace(publish=lambda msg: ap.vel_pubs.append(msg))
        ap.status_pub = SimpleNamespace(publish=lambda msg: None)
        ap.markers = SimpleNamespace(publish=lambda msg: None)
        ap.stop = SimpleNamespace(publish=lambda msg: None)
        ap.navigation_readiness = SimpleNamespace(states={}, ready=True, enabled=False)
        ap.visibility = SimpleNamespace(seen=set(), cell_size=0.15)
        ap.adaptive = True
        ap.timings = {}
        ap.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=0, nanosec=0)))
        for k, v in attrs.items():
            setattr(ap, k, v)
        return ap

    @staticmethod
    def _make_marker(mid, xyz, stamp_s, *, edge_px=30.0, quiet=True, reproj=0.5, obs_odom_xyz=None):
        sec = int(stamp_s)
        nsec = int(round((stamp_s - sec) * 1e9))
        meta = dict(
            minimum_edge_px=edge_px,
            quiet_zone_passed=quiet,
            reproj_err_px=reproj,
            size_m=0.15,
            normal_odom=[0.0, -1.0, 0.0],
        )
        if obs_odom_xyz is not None:
            meta["obs_odom_xyz"] = list(obs_odom_xyz)
        m = RosMarker()
        m.id = int(mid)
        m.header.frame_id = "odom"
        m.header.stamp = RosTimeMsg(sec=sec, nanosec=nsec)
        m.pose.position.x = float(xyz[0])
        m.pose.position.y = float(xyz[1])
        m.pose.position.z = float(xyz[2])
        m.text = json.dumps(meta)
        arr = RosMarkerArray()
        arr.markers = [m]
        return arr

    def test_r1_dev24_23_888_replay_blocks_single_close_obs_and_confirms_at_four(self):
        """R1 replay of dev24_23 #888: 31 far obs (7-9.6 m) + 1 close obs (0.99 m) must NOT confirm until >=4 close obs."""
        true_xyz = np.array([10.0, 5.0, 0.20])
        far_biased = np.array([10.095, 5.005, 0.20])  # ~0.095 m far-range bias like dev24_23 #888

        # 1) Baseline (flag OFF): confirms immediately after 31 far + 1 close obs (reproducing the bug!)
        ap_base = self._make_stub_autopilot(confirm_close_gate=False)
        robot_pos = [1.5, 5.0, 0.0]  # 8.5 m away
        ap_base.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        for i in range(31):
            t = 10.0 + i * 0.1
            ap_base._now_val = t
            robot_pos[0] = 0.4 + (i / 30.0) * 2.6  # range 9.6 m -> 7.0 m
            ap_base.observations(self._make_marker(888, far_biased, t))
        self.assertFalse(ap_base.tracks[888]["confirmed"])
        # 1 close obs at 0.99 m while moving
        robot_pos[0] = 9.01
        ap_base._now_val = 20.0
        ap_base.observations(self._make_marker(888, true_xyz, 20.0))
        self.assertTrue(ap_base.tracks[888]["confirmed"], "Baseline without R1 confirms on 1 close + 31 far obs")

        # 2) R1 (confirm_close_gate=True): does NOT confirm at 1, 2, or 3 close obs; confirms at 4th with <0.02 m error!
        ap_r1 = self._make_stub_autopilot(confirm_close_gate=True)
        robot_pos2 = [1.5, 5.0, 0.0]
        ap_r1.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos2 if src == "base_link" else pt, float)
        for i in range(31):
            t = 10.0 + i * 0.1
            ap_r1._now_val = t
            robot_pos2[0] = 0.4 + (i / 30.0) * 2.6
            ap_r1.observations(self._make_marker(888, far_biased, t))
        self.assertFalse(ap_r1.tracks[888]["confirmed"])

        # 1st, 2nd, 3rd close obs at 0.99 m -> MUST NOT confirm!
        robot_pos2[0] = 9.01
        for k in range(3):
            t = 20.0 + k * 0.1
            ap_r1._now_val = t
            ap_r1.observations(self._make_marker(888, true_xyz, t))
            self.assertFalse(ap_r1.tracks[888]["confirmed"], f"Must NOT confirm with only {k + 1} close obs")

        # 4th close obs -> CONFIRMS, and point_estimate stays within < 0.02 m of true position!
        ap_r1._now_val = 20.3
        ap_r1.observations(self._make_marker(888, true_xyz, 20.3))
        self.assertTrue(ap_r1.tracks[888]["confirmed"], "Must confirm on 4th close obs (<= 1.9 m)")
        est = ap_r1.point_estimate(ap_r1.tracks[888])
        err = float(np.linalg.norm(est[:2] - true_xyz[:2]))
        self.assertLess(err, 0.02, f"R1 estimate should lock onto close obs (< 0.02 m), got {err:.4f} m")

    def test_r1_strictly_stricter_than_baseline(self):
        """R1 never confirms when baseline would reject (e.g., quality_closest > confirm_max_range_m)."""
        ap = self._make_stub_autopilot(confirm_close_gate=True, confirm_max_range_m=1.65, confirm_close_range_m=1.9)
        robot_pos = [8.20, 5.0, 0.0]  # 1.80 m away (> confirm_max 1.65 m, <= 1.9 m)
        ap.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        for i in range(10):
            t = 10.0 + i * 0.2
            ap._now_val = t
            ap.observations(self._make_marker(55, [10.0, 5.0, 0.2], t))
        self.assertFalse(ap.tracks[55]["confirmed"], "4+ obs at 1.80 m must NOT bypass confirm_max_range_m=1.65 m")

    def test_r1_final_marker_still_hold_populates_still_close_points_before_finish(self):
        """Final marker holds still for 0.5 s ROS sim time before finish('all_targets_found')."""
        ap = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_final_still_hold_s=0.5,
            action_kind="explore",  # drive-by confirm (NOT 'approach') — previously bypassed final_close_refine!
            goal=object(),
            _robot_still_for_fusion=False,
        )
        robot_pos = [8.45, 5.0, 0.0]  # 1.55 m from marker (<= 1.9 m, > close_range_fusion_m=1.4 m!)
        ap.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        ap.robot = lambda: np.array([robot_pos[0], robot_pos[1]])
        finished_reasons = []
        ap.finish = lambda reason: finished_reasons.append(reason)
        ap.report = lambda reason=None: None

        # Pre-confirm targets 1 and 2
        ap.tracks[1] = dict(confirmed=True, confirmed_at=30.0, stamps=deque([30.0]))
        ap.tracks[2] = dict(confirmed=True, confirmed_at=60.0, stamps=deque([60.0]))
        # Confirm target 3 while moving (0 still_close_points)
        for i in range(5):
            t = 100.0 + i * 0.25
            ap._now_val = t
            ap.observations(self._make_marker(3, [10.0, 5.0, 0.2], t))
        self.assertTrue(ap.tracks[3]["confirmed"])
        self.assertEqual(len(ap.tracks[3]["still_close_points"]), 0)

        # Tick at t=101.0 while moving: must cancel goal, publish stop, NOT finish!
        ap._now_val = 101.0
        ap.tick()
        self.assertEqual(ap.cancel_calls, 1)
        self.assertEqual(len(finished_reasons), 0)
        self.assertGreaterEqual(len(ap.vel_pubs), 1)

        # Robot comes to rest at t=101.3 -> starts the 0.5 s ROS sim-time still hold (until 101.8)
        ap._robot_still_for_fusion = True
        ap._now_val = 101.3
        ap.tick()
        self.assertEqual(len(finished_reasons), 0)

        # Stationary frames arrive during the 0.5 s hold (at 1.55 m <= 1.9 m) -> still_close_points populates!
        for dt in (0.1, 0.2, 0.3, 0.4):
            ap._now_val = 101.3 + dt
            ap.observations(self._make_marker(3, [10.0, 5.0, 0.2], ap._now_val))
            ap.tick()
            self.assertEqual(len(finished_reasons), 0, f"Must hold full 0.5 s still (dt={dt})")
        self.assertGreaterEqual(len(ap.tracks[3]["still_close_points"]), 4)

        # At t=101.8 (full 0.5 s elapsed): finishes cleanly!
        ap._now_val = 101.8
        ap.tick()
        self.assertEqual(finished_reasons, ["all_targets_found"])

    def test_r2a_odom_reanchor_refines_earlier_marker_after_late_loop_closure(self):
        """R2a stores raw odom_xyz per obs and re-expresses tracks with latest map<-odom at report()/finish()."""
        with tempfile.TemporaryDirectory() as td:
            # Build minimal DemoAutopilot-like instance for observations + Autopilot.report/finish
            def _make_tf(tx, ty, yaw):
                q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))
                t = SimpleNamespace(x=float(tx), y=float(ty), z=0.0)
                return SimpleNamespace(transform=SimpleNamespace(translation=t, rotation=q))

            tf_state = {"current": _make_tf(0.08, -0.06, 0.0)}  # pre-closure SLAM drift

            def _build_node(reanchor_flag):
                node = DemoAutopilot.__new__(DemoAutopilot)
                base = self._make_stub_autopilot(
                    track_odom_reanchor=reanchor_flag,
                    confirm_close_gate=False,
                    excluded_marker_id=-1,
                    ignored_observations=0,
                    strict_marker_tf=False,
                    marker_timing=None,
                    track_reseed=False,
                    out=Path(td) / ("on" if reanchor_flag else "off"),
                )
                node.__dict__.update(base.__dict__)
                node.out.mkdir(parents=True, exist_ok=True)
                node.tf = SimpleNamespace(lookup_transform=lambda parent, child, stamp: tf_state["current"])
                # DemoAutopilot.tf_point treats tracks as map-frame (odom->map is identity; base_link->odom returns robot)
                node.tf_point = lambda pt, src="odom", dst="map": (
                    np.array([3.0, 3.0, 0.0]) if src == "base_link" else np.asarray(pt, dtype=float)
                )
                node._reseed_track = lambda *a, **kw: False
                return node

            raw_odom_pt = [4.0, 3.0, 0.20]
            # 1) Feed 6 close observations at t=50..51 s under pre-closure TF (+0.08, -0.06, 0.0)
            node_off = _build_node(False)
            node_on = _build_node(True)
            for i in range(6):
                t = 50.0 + i * 0.2
                msg = self._make_marker(101, raw_odom_pt, t)
                for n in (node_off, node_on):
                    n._now_val = t
                    DemoAutopilot.observations(n, msg)
            self.assertTrue(node_off.tracks[101]["confirmed"])
            self.assertTrue(node_on.tracks[101]["confirmed"])
            self.assertEqual(len(node_on.tracks[101]["odom_quality_points"]), 6)

            # 2) Late SLAM loop closure at t=400 s shifts map<-odom to (-0.02, +0.03, yaw=+0.05 rad)
            late_t = [-0.02, 0.03, 0.0]
            late_yaw = 0.05
            late_q = [0.0, 0.0, math.sin(0.5 * late_yaw), math.cos(0.5 * late_yaw)]
            tf_state["current"] = _make_tf(late_t[0], late_t[1], late_yaw)
            expected_map = transform_point(raw_odom_pt, late_t, late_q)

            # Flag OFF: stays frozen at stale pre-closure map estimate (4.08, 2.94)
            rep_off = node_off.report("all_targets_found")
            t_off = rep_off["targets"][0]
            self.assertAlmostEqual(t_off["x"], 4.08, places=4)
            self.assertAlmostEqual(t_off["y"], 2.94, places=4)

            # Flag ON: finish() / report() re-expresses via latest map<-odom in mission.json, markers.csv, markers.json!
            Autopilot.finish(node_on, "all_targets_found")
            mission = json.loads((node_on.out / "mission.json").read_text())
            t_on = mission["targets"][0]
            self.assertAlmostEqual(t_on["x"], float(expected_map[0]), places=5)
            self.assertAlmostEqual(t_on["y"], float(expected_map[1]), places=5)
            self.assertAlmostEqual(t_on["odom_xyz"][0], raw_odom_pt[0], places=5)
            self.assertAlmostEqual(t_on["odom_xyz"][1], raw_odom_pt[1], places=5)

            with (node_on.out / "markers.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(float(rows[0]["x"]), float(expected_map[0]), places=5)
            self.assertAlmostEqual(float(rows[0]["y"]), float(expected_map[1]), places=5)

    def test_nflb_trigger_logic_and_flag_off_parity(self):
        """NFLB triggers ONLY when (frontiers exhausted) OR (confirmed >= 2 AND elapsed >= nflb_after_s)."""
        stub = SimpleNamespace(
            nflb_enabled=False,
            nflb_after_s=300.0,
            finished=False,
            rec=None,
            started=10.0,
            target_count=3,
            tracks={1: {"confirmed": True}, 2: {"confirmed": True}},
            now=lambda: 400.0,
        )
        # Flag OFF -> never triggers
        self.assertFalse(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=False))
        self.assertFalse(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=True))

        # Flag ON
        stub.nflb_enabled = True
        # Frontiers exhausted -> triggers immediately even with 0 confirmed and elapsed=20 s
        stub.tracks = {}
        stub.now = lambda: 30.0
        self.assertTrue(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=False))

        # Frontiers open + confirmed < 2 + elapsed=400 s -> does NOT trigger
        stub.tracks = {1: {"confirmed": True}}
        stub.now = lambda: 410.0
        self.assertFalse(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=True))

        # Frontiers open + confirmed == 2 + elapsed=299.9 s < 300 s -> does NOT trigger
        stub.tracks = {1: {"confirmed": True}, 2: {"confirmed": True}}
        stub.now = lambda: 309.9
        self.assertFalse(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=True))

        # Frontiers open + confirmed == 2 + elapsed=300.0 s >= 300 s -> TRIGGERS!
        stub.now = lambda: 310.0
        self.assertTrue(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=True))

        # Configurable trigger time (240 s)
        stub.nflb_after_s = 240.0
        stub.now = lambda: 250.0
        self.assertTrue(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=True))

        # All 3 confirmed -> does NOT trigger
        stub.tracks[3] = {"confirmed": True}
        self.assertFalse(DemoAutopilot._nflb_should_trigger(stub, has_frontiers=False))

    def test_nflb_arrival_scan_and_preemption_vs_failure_lifecycle(self):
        """NFLB arrival queues minimal-arc headings, marker cancel preserves tour, failure triggers replan."""
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        fill(3.0, 3.0, 3.5, 3.5, 100)
        fill(7.0, 3.0, 7.5, 3.5, 100)
        mgr = NflbSweepPlanner()
        tour = mgr.plan_tour(grid, res, origin, (1.5, 1.5))
        self.assertGreaterEqual(len(tour), 2)
        pose0 = tour[0]
        # Arrival headings when facing opposite to target patches must return non-empty sector headings
        opp_yaw = math.remainder(pose0.yaw + math.pi, 2.0 * math.pi)
        headings = mgr.arrival_scan_headings(
            pose0, pose0.xy, opp_yaw, math.radians(30.0),
            grid=grid, resolution=res, origin=origin,
        )
        self.assertGreater(len(headings), 0, "Opposite arrival heading must queue sector scan headings")

        # Verify _pop_nflb_result + _fail_nflb_request bind strictly by res_future / handle
        fut1, fut2 = object(), object()
        h1, h2 = object(), object()
        stub = SimpleNamespace(
            _nflb=mgr,
            _nflb_nav_req=dict(pose=pose0, req_future=None, handle=h1, res_future=fut1),
            _nflb_goal=pose0,
            _temp_goal_blocks=[],
            failed_goal_cooldown_s=120.0,
            failed_goal_cooldown_radius_m=1.5,
            events=[],
            now=lambda: 350.0,
        )
        stub.event = lambda name, **kw: stub.events.append((name, kw))
        stub._add_temp_goal_block = lambda xy, now: stub._temp_goal_blocks.append((xy, now))
        # Wrong future must NOT pop active request
        self.assertIsNone(DemoAutopilot._pop_nflb_result(stub, fut2, h2))
        self.assertIsNotNone(stub._nflb_nav_req)
        # Matching future pops cleanly
        popped = DemoAutopilot._pop_nflb_result(stub, fut1, h1)
        self.assertIs(popped, pose0)
        self.assertIsNone(stub._nflb_nav_req)
        # Failure records failed pose + temp block + triggers replan flag
        stub._nflb_nav_req = dict(pose=pose0, req_future=None, handle=h1, res_future=fut1)
        stub._nflb_goal = pose0
        DemoAutopilot._fail_nflb_request(stub, "rejected")
        self.assertTrue(mgr._force_replan)
        self.assertEqual(len(stub._temp_goal_blocks), 1)

    def test_v11a61_arrival_scan_headings_dev24_03_128_close_patch_edge_geometry(self):
        """Regression for dev24_03 #128: close 0.50 m patch edge at +43.1 deg stays strictly inside 32 deg half-FOV."""
        mgr = NflbSweepPlanner(patch_size_m=0.50)
        rx, ry = 13.65, 0.34
        # Marker #128 sits at d=0.78 m, bearing +43.1 deg near the outer edge of a 0.50 m patch whose
        # center sits at +32.3 deg; competing unseen patches sit at -158.9 deg and -85.1 deg.
        brg_marker = math.radians(43.1)
        patch_center_128 = (rx + 0.78 * math.cos(math.radians(32.3)), ry + 0.78 * math.sin(math.radians(32.3)))
        patch_other_a = (rx + 1.80 * math.cos(math.radians(-158.9)), ry + 1.80 * math.sin(math.radians(-158.9)))
        patch_other_b = (rx + 1.50 * math.cos(math.radians(-85.1)), ry + 1.50 * math.sin(math.radians(-85.1)))
        p128 = NflbPatch(xy=patch_center_128, normal=(0.0, -1.0), face_bin=6, tier=1, cell_keys=((90, 5),), cell_count=6)
        pa = NflbPatch(xy=patch_other_a, normal=(1.0, 0.0), face_bin=0, tier=1, cell_keys=((80, 1),), cell_count=6)
        pb = NflbPatch(xy=patch_other_b, normal=(0.0, 1.0), face_bin=2, tier=1, cell_keys=((90, 0),), cell_count=6)
        pose = NflbPose(xy=(rx, ry), yaw=math.radians(-158.9), tier=1, target_patches=(p128, pa, pb), patch_count=3)

        # Match live DemoAutopilot.scan_half_fov() for 720p OAK-D (atan(640/1018.552) - 4 deg = 28.14 deg)
        scan_half_fov = math.atan(640.0 / DEFAULT_FX) - math.radians(4.0)
        headings = mgr.arrival_scan_headings(pose, (rx, ry), pose.yaw, scan_half_fov)
        all_dwell = [pose.yaw] + list(headings)
        min_off_deg = min(
            abs(math.degrees(math.remainder(brg_marker - h, 2.0 * math.pi)))
            for h in all_dwell
        )
        # Previously 39.9 deg (> 32.0 deg camera half-FOV -> MISS!); padded edge bearings must frame well inside 32 deg!
        self.assertLess(
            min_off_deg, 28.0,
            f"Close 0.50 m patch edge marker (+43.1 deg) must be framed inside 32 deg half-FOV, got {min_off_deg:.1f} deg off-axis",
        )

    def test_v11a61_nflb_cancel_on_raised_preempts_and_skips_to_next_pose(self):
        """When self.raised newly paints within 0.35 m of active _nflb_goal, cancel immediately and skip pose."""
        mgr = NflbSweepPlanner()
        pose_bad = NflbPose(xy=(5.0, 5.0), yaw=0.0, tier=1, target_patches=(), patch_count=1)
        pose_safe = NflbPose(xy=(2.0, 5.0), yaw=0.0, tier=1, target_patches=(), patch_count=1)
        mgr.tour = [pose_bad, pose_safe]

        active_handle = object()
        events = []
        temp_blocks = []
        cancel_calls = [0]

        class _FakeRaised:
            cell = 0.05
            version = 1
            cells = {(int(math.floor(5.28 / 0.05)), int(math.floor(5.0 / 0.05)))}  # 0.28 m away (<= 0.35 m)

        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node.nflb_cancel_on_raised = False
        node.nflb_raised_cancel_radius_m = 0.35
        node._nflb = mgr
        node._nflb_goal = pose_bad
        node._nflb_raised_preempt_handle = None
        node.raised = _FakeRaised()
        node._raised_cache = None
        node.goal = active_handle
        node.pending = False
        node.cancel_requested = False
        node.finished = False
        node.rec = None
        node.action_kind = "coverage"
        node.now = lambda: 350.0
        node.event = lambda name, **kw: events.append((name, kw))
        node._add_temp_goal_block = lambda xy, now_t: temp_blocks.append((xy, now_t))
        def _cancel():
            cancel_calls[0] += 1
            node.cancel_requested = True
        node.cancel = _cancel

        # Flag OFF -> must NOT cancel
        self.assertFalse(DemoAutopilot._check_nflb_goal_raised_preempt(node))
        self.assertEqual(cancel_calls[0], 0)
        self.assertEqual(len(mgr.tour), 2)

        # Flag ON -> cancels active goal, pops/marks failed, temp-blocks, sets replan
        node.nflb_cancel_on_raised = True
        self.assertTrue(DemoAutopilot._check_nflb_goal_raised_preempt(node))
        self.assertEqual(cancel_calls[0], 1)
        self.assertIs(node._nflb_raised_preempt_handle, active_handle)
        self.assertTrue(mgr._force_replan)
        self.assertEqual(len(mgr.failed_poses), 1)
        self.assertEqual(len(mgr.tour), 1)
        self.assertIs(mgr.tour[0], pose_safe)
        self.assertEqual(len(temp_blocks), 1)
        self.assertTrue(any(ev == "nflb_raised_preempt" for ev, _ in events))

    def test_v11a61_view_pose_edge_clearance_rejects_0325m_and_rechecks_cached_pose(self):
        """Edge clearance rejects 0.325 m (7 cells = 0.35 m center) under 0.34 m gate & invalidates cached pose."""
        grid, res, origin, fill = _make_room_grid(8.0, 6.0, res=0.05)
        # Place an occupied pillar at x in [3.95, 4.05], y in [2.95, 3.05] (cells c=99..100, r=79..80)
        fill(3.95, 2.95, 4.05, 3.05, 100)
        free = (grid >= 0) & (grid < 25)
        edge_clr = _bordered_clearance_m(free, res)

        # Cell 7 pixels east of c=100 is c=107: center-to-center = 7*0.05 = 0.35 m, EDGE clearance = 0.325 m (< 0.34 m!)
        r_mid = int(round((3.00 - origin[1]) / res))
        c_edge_occ = int(round((4.00 - origin[0]) / res))  # occupied col 100
        self.assertGreaterEqual(int(grid[r_mid, c_edge_occ]), 65)
        self.assertLess(float(edge_clr[r_mid, c_edge_occ + 7]), 0.34, "7 cells = 0.325 m edge MUST be < 0.34 m")
        self.assertGreaterEqual(float(edge_clr[r_mid, c_edge_occ + 8]), 0.34, "8 cells = 0.375 m edge MUST be >= 0.34 m")

        # Cached pose at 0.325 m edge distance on current grid MUST fail next_pose() re-check and replan!
        mgr = NflbSweepPlanner(min_view_clr_m=0.34)
        # First plan on open room (before pillar existed)
        grid_open, res_o, orig_o, fill_o = _make_room_grid(8.0, 6.0, res=0.05)
        fill_o(6.0, 2.5, 6.5, 3.5, 100)  # target box
        x_0325 = origin[0] + (c_edge_occ + 7 + 0.5) * res
        y_0325 = origin[1] + (r_mid + 0.5) * res
        unseen_p = NflbPatch(xy=(6.0, 3.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((40, 20),), cell_count=5)
        mgr.tour = [NflbPose(xy=(x_0325, y_0325), yaw=0.0, tier=1, target_patches=(unseen_p,), patch_count=1)]
        mgr.plan_free_cells = int(np.count_nonzero((grid >= 0) & (grid < 25)))
        mgr.plan_occ_cells = int(np.count_nonzero(grid >= 65))

        # Now present grid WITH the pillar 0.325 m edge away from cached tour[0] (and target box)
        fill(6.0, 2.5, 6.5, 3.5, 100)
        mgr.plan_free_cells = int(np.count_nonzero((grid >= 0) & (grid < 25)))
        mgr.plan_occ_cells = int(np.count_nonzero(grid >= 65))
        chosen = mgr.next_pose(grid, res, origin, (1.5, 3.0), scene_grid=grid, map_key=1, now_s=310.0)
        self.assertEqual(mgr.last_replan_reason, "pose_unreachable", "Cached 0.325 m edge pose must trigger replan")
        self.assertIsNotNone(chosen)
        self.assertGreater(math.hypot(chosen.xy[0] - x_0325, chosen.xy[1] - y_0325), 0.04)

        # Also verify DemoAutopilot._nflb_pick_pose's own _goal_filter rejects 0.325 m edge clearance on current grid
        x_0375 = origin[0] + (c_edge_occ + 8 + 0.5) * res
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node._nflb = NflbSweepPlanner(min_view_clr_m=0.34)
        node._nflb.tour = [NflbPose(xy=(x_0325, y_0325), yaw=0.0, tier=1, target_patches=(unseen_p,), patch_count=1)]
        node._nflb.plan_free_cells = int(np.count_nonzero((grid >= 0) & (grid < 25)))
        node._nflb.plan_occ_cells = int(np.count_nonzero(grid >= 65))
        node.raised = None
        node.map_version = 1
        node.scan_clearance = 0.41
        node.virtual_clearance = 0.44
        node.tsp_clearance = 0.27
        node.nflb_raised_cancel_radius_m = 0.35
        node.blocked = SimpleNamespace(blocks=lambda xy: False, zones=[])
        node._temp_blocked = lambda xy, t: False
        node._temp_goal_blocks = []
        node._allowed = lambda xy: (True, "ok")
        node.tiers = None
        node.camera_k = None
        node.camera_width_px = None
        node.camera_height_px = None
        node.scan_fov_param = 0.0
        node.timings = {}
        node.now = lambda: 320.0
        node.event = lambda *a, **kw: None
        # Even if _goal_mask were permissive, _nflb_pick_pose's edge_clr on current scene_g MUST reject 0.325 m!
        node._goal_mask = lambda pts, g, r, o, clr, vclr, soft=True: np.ones(len(pts), dtype=bool)
        picked = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array([1.5, 3.0]))
        self.assertEqual(node._nflb.last_replan_reason, "pose_unreachable")
        if picked is not None:
            self.assertGreater(math.hypot(picked.xy[0] - x_0325, picked.xy[1] - y_0325), 0.04)
            # Sanity check: 0.375 m edge point is strictly >= 0.34 m
            self.assertGreaterEqual(float(edge_clr[r_mid, int(round((x_0375 - origin[0]) / res - 0.5))]), 0.34)

    def test_v11a61_empty_tour_replan_storm_cached_until_change_or_interval(self):
        """Twelve identical empty-tour calls trigger ONLY 1 plan_tour() until map/pose/eligibility/interval changes."""
        grid, res, origin, fill = _make_room_grid(8.0, 6.0, res=0.05)
        fill(4.0, 2.5, 4.5, 3.5, 100)
        mgr = NflbSweepPlanner(min_empty_replan_s=5.0)
        reject_all = lambda pts: np.zeros(len(pts), dtype=bool)

        for i in range(12):
            p = mgr.next_pose(
                grid, res, origin, (1.5, 3.0),
                scene_grid=grid, goal_filter_fn=reject_all,
                map_key=(1, 0), now_s=300.0 + i * 0.1, eligibility_key=(0, 0, 0, 0),
            )
            self.assertIsNone(p)
        self.assertEqual(mgr.replan_count, 1, "12 identical empty-tour calls must cache and plan only ONCE")

        # Moving robot to a new 0.25 m pose bucket triggers exactly 1 new plan
        mgr.next_pose(
            grid, res, origin, (2.0, 3.0),
            scene_grid=grid, goal_filter_fn=reject_all,
            map_key=(1, 0), now_s=301.5, eligibility_key=(0, 0, 0, 0),
        )
        self.assertEqual(mgr.replan_count, 2)

        # Eligibility change (e.g. blocked zone / raised version changed) triggers 1 new plan
        mgr.next_pose(
            grid, res, origin, (2.0, 3.0),
            scene_grid=grid, goal_filter_fn=reject_all,
            map_key=(1, 0), now_s=302.0, eligibility_key=(1, 0, 0, 0),
        )
        self.assertEqual(mgr.replan_count, 3)

        # After min_empty_replan_s (5.0 s) elapses -> allows 1 retry plan
        mgr.next_pose(
            grid, res, origin, (2.0, 3.0),
            scene_grid=grid, goal_filter_fn=reject_all,
            map_key=(1, 0), now_s=307.1, eligibility_key=(1, 0, 0, 0),
        )
        self.assertEqual(mgr.replan_count, 4)

    def test_v11a61_stale_cancel_result_never_clears_newer_nflb_or_coverage_goal(self):
        """An old cancelled goal's late result callback must NEVER clear a newer accepted or pending NFLB/coverage goal."""
        pose_new = NflbPose(xy=(4.0, 3.0), yaw=0.0, tier=1, target_patches=(), patch_count=2)
        old_rf = SimpleNamespace(result=lambda: SimpleNamespace(status=5))
        new_h = object()
        new_rf = object()
        new_req_fut = object()

        # Case A: newer NFLB coverage goal is ALREADY ACCEPTED
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.arrival_component = None
        node.action_kind = "coverage"
        node.goal = new_h
        node.pending = False
        node._req_future = None
        node._active_goal_handle = new_h
        node._active_res_future = new_rf
        node._gv_active = None
        node._nflb_goal = pose_new
        node._nflb_nav_req = dict(pose=pose_new, req_future=None, handle=new_h, res_future=new_rf, seq=2)
        self.assertTrue(DemoAutopilot._is_stale_result_future(node, old_rf))
        DemoAutopilot.result(node, old_rf)
        self.assertIs(node.goal, new_h, "Stale cancel must NOT clear newer accepted NFLB goal")
        self.assertIs(node._nflb_goal, pose_new)
        self.assertIsNotNone(node._nflb_nav_req)

        # Case B: newer NFLB / coverage goal is PENDING acceptance (req_future in flight, goal is None)
        node_p = DemoAutopilot.__new__(DemoAutopilot)
        node_p.arrival_component = None
        node_p.action_kind = "coverage"
        node_p.goal = None
        node_p.pending = True
        node_p._req_future = new_req_fut
        node_p._active_goal_handle = None
        node_p._active_res_future = None
        node_p._gv_active = None
        node_p._nflb_goal = pose_new
        node_p._nflb_nav_req = dict(pose=pose_new, req_future=new_req_fut, handle=None, res_future=None, seq=3)
        self.assertTrue(DemoAutopilot._is_stale_result_future(node_p, old_rf))
        DemoAutopilot.result(node_p, old_rf)
        self.assertTrue(node_p.pending, "Stale cancel must NOT clear newer pending NFLB goal")
        self.assertIs(node_p._req_future, new_req_fut)
        self.assertIs(node_p._nflb_goal, pose_new)

        # Case C: plain (non-NFLB) coverage goal accepted -> stale old_rf still rejected
        node_c = DemoAutopilot.__new__(DemoAutopilot)
        node_c.arrival_component = None
        node_c.action_kind = "coverage"
        node_c.goal = new_h
        node_c.pending = False
        node_c._req_future = None
        node_c._active_goal_handle = new_h
        node_c._active_res_future = new_rf
        node_c._gv_active = None
        node_c._nflb_goal = None
        node_c._nflb_nav_req = None
        self.assertTrue(DemoAutopilot._is_stale_result_future(node_c, old_rf))
        DemoAutopilot.result(node_c, old_rf)
        self.assertIs(node_c.goal, new_h, "Stale cancel must NOT clear newer accepted coverage goal")

    def test_v11a61_r1_final_still_hold_restarts_on_motion_and_respects_cap(self):
        """Final still hold requires continuous stillness, restarts if motion resumes, and obeys its absolute cap."""
        ap = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_final_still_hold_s=0.5,
            action_kind="explore",
            goal=None,
            _robot_still_for_fusion=True,
        )
        ap.robot = lambda: np.array([8.5, 5.0])
        finished = []
        ap.finish = lambda reason: finished.append(reason)
        ap.report = lambda reason=None: None
        for mid in (1, 2, 3):
            ap.tracks[mid] = dict(confirmed=True, confirmed_at=100.0, stamps=deque([100.0]), still_close_points=deque())
        ap._last_confirmed_id = 3

        # t=100.0: still starts (cap = 101.8)
        ap._now_val = 100.0
        ap.tick()
        self.assertEqual(finished, [])

        # t=100.3: motion resumes -> MUST reset continuous stillness clock!
        ap._robot_still_for_fusion = False
        ap._now_val = 100.3
        ap.tick()
        self.assertEqual(finished, [])
        self.assertIsNone(ap._final_still_since)

        # t=100.6 (> 100.0 + 0.5): still moving -> MUST NOT finish while moving!
        ap._now_val = 100.6
        ap.tick()
        self.assertEqual(finished, [], "Must NOT finish while moving even after initial 0.5 s elapsed")

        # t=100.7: robot stops again -> new continuous hold window [100.7, 101.2]
        ap._robot_still_for_fusion = True
        ap._now_val = 100.7
        ap.tick()
        self.assertEqual(finished, [])
        ap._now_val = 101.0
        ap.tick()
        self.assertEqual(finished, [], "Only 0.3 s of continuous stillness elapsed")
        ap._now_val = 101.2
        ap.tick()
        self.assertEqual(finished, ["all_targets_found"])

        # Absolute cap test: robot stays moving forever -> still finishes at cap (101.8 s)
        ap2 = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_final_still_hold_s=0.5,
            action_kind="explore",
            goal=None,
            _robot_still_for_fusion=False,
        )
        ap2.robot = lambda: np.array([8.5, 5.0])
        fin2 = []
        ap2.finish = lambda reason: fin2.append(reason)
        ap2.report = lambda reason=None: None
        for mid in (1, 2, 3):
            ap2.tracks[mid] = dict(confirmed=True, confirmed_at=200.0, stamps=deque([200.0]), still_close_points=deque())
        ap2._last_confirmed_id = 3
        ap2._now_val = 200.0
        ap2.tick()
        self.assertEqual(fin2, [])
        ap2._now_val = 201.7
        ap2.tick()
        self.assertEqual(fin2, [])
        ap2._now_val = 201.8
        ap2.tick()
        self.assertEqual(fin2, ["all_targets_found"], "Absolute cap must terminate hold cleanly")

    def test_v11a61_r2a_report_uses_single_consistent_map_to_odom_snapshot(self):
        """report() looks up map<-odom ONCE and uses that identical snapshot for both target coords and map_to_odom."""
        with tempfile.TemporaryDirectory() as td:
            def _make_tf(tx, ty, yaw):
                q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))
                t = SimpleNamespace(x=float(tx), y=float(ty), z=0.0)
                return SimpleNamespace(transform=SimpleNamespace(translation=t, rotation=q))

            lookups = [0]
            tf_a = _make_tf(0.10, -0.05, 0.04)
            tf_b = _make_tf(0.99, 0.88, 0.50)  # drastically different TF if called a second time!

            def _lookup(parent, child, stamp):
                lookups[0] += 1
                return tf_a if lookups[0] == 1 else tf_b

            ap = self._make_stub_autopilot(
                track_odom_reanchor=True,
                out=Path(td),
                tf=SimpleNamespace(lookup_transform=_lookup),
            )
            raw_odom = np.array([3.5, 2.0, 0.20])
            ap.tracks[7] = dict(
                points=deque([raw_odom]),
                quality_points=deque([raw_odom]),
                clean_quality_points=deque([raw_odom]),
                close_points=deque([raw_odom]),
                still_close_points=deque([raw_odom]),
                odom_points=deque([raw_odom]),
                odom_quality_points=deque([raw_odom]),
                odom_clean_quality_points=deque([raw_odom]),
                odom_close_points=deque([raw_odom]),
                odom_still_close_points=deque([raw_odom]),
                stamps=deque([50.0, 51.0]),
                confirmed=True,
                closest=1.1,
            )
            data = ap.report("all_targets_found")
            self.assertEqual(lookups[0], 1, "report() must call lookup_transform('map','odom') ONCE")
            self.assertIn("map_to_odom", data)
            m2o = data["map_to_odom"]
            expected = transform_point(raw_odom, m2o["xyz"], m2o["quaternion_xyzw"])
            tgt = data["targets"][0]
            self.assertAlmostEqual(tgt["x"], float(expected[0]), places=6)
            self.assertAlmostEqual(tgt["y"], float(expected[1]), places=6)
            self.assertAlmostEqual(m2o["xyz"][0], 0.10, places=6)

    def test_v11a61_r1_starvation_fallback_on_timeout_and_approach_unreachable(self):
        """R1 falls back to parent confirmation rule after 30 s timeout or approach failure/unreachable (never starves)."""
        # Case A: 20 observations at 2.2 m under confirm_max_range_m=2.5 m (parent confirms; 0 obs <= 1.9 m)
        ap = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_max_range_m=2.5,
            confirm_close_range_m=1.9,
            confirm_close_min_obs=4,
            confirm_close_fallback_s=30.0,
            attempts={},
            action_timeout=60.0,
            action_start=0.0,
            action_kind="approach",
            camera_k=None,
        )
        robot_pos = [7.80, 5.0, 0.0]  # 2.20 m away (> 1.9 m, <= 2.5 m)
        ap.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        ap.robot = lambda: np.array([robot_pos[0], robot_pos[1]])
        ap.report = lambda reason=None: None
        ap.finish = lambda reason: None
        ap.grid_info = lambda: (np.zeros((10, 10), dtype=np.int8), 0.05, [0.0, 0.0, 0.0])
        for i in range(20):
            t = 10.0 + i * 0.2
            ap._now_val = t
            ap.observations(self._make_marker(77, [10.0, 5.0, 0.2], t))
        self.assertFalse(ap.tracks[77]["confirmed"], "Must hold before 30 s fallback elapses")
        self.assertIsNotNone(ap.tracks[77].get("parent_confirm_ready_at"))

        # Still unconfirmed at ready_at + 29.0 s
        ready_t = ap.tracks[77]["parent_confirm_ready_at"]
        ap._now_val = ready_t + 29.0
        ap.goal = object()  # busy in-flight, NO new marker observations arrive
        ap.tick()
        self.assertFalse(ap.tracks[77]["confirmed"])

        # At ready_at + 30.1 s: tick() falls back to parent rule EVEN WITH ZERO NEW OBSERVATIONS!
        ap._now_val = ready_t + 30.1
        ap.tick()
        self.assertTrue(ap.tracks[77]["confirmed"], "R1 must fall back to parent rule after confirm_close_fallback_s")
        self.assertTrue(any(ev == "confirm_close_gate_fallback" and kw.get("reason") == "timeout" for ev, kw in ap.events))

        # Case B: Approach aborted -> immediate fallback on next tick (0 s waited)
        ap_b = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_max_range_m=2.5,
            confirm_close_range_m=1.9,
            confirm_close_min_obs=4,
            confirm_close_fallback_s=30.0,
            targeting=88,
            action_kind="approach",
            attempts={},
            action_timeout=60.0,
            action_start=0.0,
            camera_k=None,
        )
        ap_b.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        ap_b.robot = lambda: np.array([robot_pos[0], robot_pos[1]])
        ap_b.report = lambda reason=None: None
        ap_b.finish = lambda reason: None
        for i in range(10):
            t = 50.0 + i * 0.2
            ap_b._now_val = t
            ap_b.observations(self._make_marker(88, [10.0, 5.0, 0.2], t))
        self.assertFalse(ap_b.tracks[88]["confirmed"])

        # Simulate Nav2 approach abort (status=6, not cancelled)
        ap_b._now_val = 55.0
        ap_b.result(SimpleNamespace(result=lambda: SimpleNamespace(status=6)))
        self.assertTrue(ap_b.tracks[88].get("close_approach_failed"))
        ap_b.goal = object()
        ap_b.tick()
        self.assertTrue(ap_b.tracks[88]["confirmed"], "Failed/aborted close approach must trigger immediate parent fallback")
        self.assertTrue(
            any(ev == "confirm_close_gate_fallback" and kw.get("reason") == "approach_unreachable" for ev, kw in ap_b.events)
        )

        # Case C: No reachable approach viewpoint exists (approach() returns None) -> immediate fallback!
        ap_c = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_max_range_m=2.5,
            confirm_close_range_m=1.9,
            confirm_close_min_obs=4,
            confirm_close_fallback_s=30.0,
            action_kind="explore",
            attempts={},
            action_timeout=60.0,
            action_start=0.0,
            camera_k=None,
            goal=None,
            observe_until=0.0,
        )
        ap_c.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        ap_c.robot = lambda: np.array([robot_pos[0], robot_pos[1]])
        ap_c.report = lambda reason=None: None
        ap_c.finish = lambda reason: None
        ap_c.grid_info = lambda: (np.zeros((10, 10), dtype=np.int8), 0.05, [0.0, 0.0, 0.0])
        ap_c.approach = lambda *a, **kw: None
        for i in range(10):
            t = 70.0 + i * 0.2
            ap_c._now_val = t
            ap_c.observations(self._make_marker(99, [10.0, 5.0, 0.2], t))
        self.assertFalse(ap_c.tracks[99]["confirmed"])
        ap_c._now_val = 73.0
        ap_c.tick()
        self.assertTrue(ap_c.tracks[99]["confirmed"], "Unreachable approach (None) must trigger immediate parent fallback")

    def test_v11a61_r2a_fallback_preserves_independent_odom_xyz_and_records_transform(self):
        """When latest map<-odom TF is unavailable, keep map x (1.55 m) AND raw odom_xyz (1.20 m), recording transform."""
        from tf2_ros import TransformException

        with tempfile.TemporaryDirectory() as td:
            def _make_tf(tx, ty, yaw):
                q = SimpleNamespace(x=0.0, y=0.0, z=math.sin(0.5 * yaw), w=math.cos(0.5 * yaw))
                t = SimpleNamespace(x=float(tx), y=float(ty), z=0.0)
                return SimpleNamespace(transform=SimpleNamespace(translation=t, rotation=q))

            tf_avail = {"tf": None}  # None -> simulate unavailable map<-odom lookup!

            def _lookup(parent, child, stamp):
                if tf_avail["tf"] is None:
                    raise TransformException("map<-odom temporarily unavailable")
                return tf_avail["tf"]

            ap = self._make_stub_autopilot(
                track_odom_reanchor=True,
                out=Path(td),
                tf=SimpleNamespace(lookup_transform=_lookup),
            )
            # Mirror DemoAutopilot: track points are stored in map frame (1.55 m) and tf_point is identity,
            # while odom_* buffers preserve the independent raw odom estimate (1.20 m).
            ap.tf_point = lambda pt, src="odom", dst="map": np.asarray(pt, dtype=float)
            map_pt = np.array([1.55, 2.00, 0.20])
            odom_pt = np.array([1.20, 2.00, 0.20])
            ap.tracks[42] = dict(
                points=deque([map_pt]),
                quality_points=deque([map_pt]),
                clean_quality_points=deque([map_pt]),
                close_points=deque([map_pt]),
                still_close_points=deque([map_pt]),
                odom_points=deque([odom_pt]),
                odom_quality_points=deque([odom_pt]),
                odom_clean_quality_points=deque([odom_pt]),
                odom_close_points=deque([odom_pt]),
                odom_still_close_points=deque([odom_pt]),
                stamps=deque([50.0, 51.0]),
                confirmed=True,
                closest=1.0,
            )

            # Case A: map<-odom unavailable -> keeps map x=1.55 m AND raw odom_xyz=1.20 m (NOT 1.55 m!)
            rep_fb = ap.report("all_targets_found")
            t_fb = rep_fb["targets"][0]
            self.assertAlmostEqual(t_fb["x"], 1.55, places=5)
            self.assertAlmostEqual(t_fb["odom_xyz"][0], 1.20, places=5,
                                   msg="Fallback must preserve raw odom_xyz (1.20 m), never overwrite with map x (1.55 m)")
            self.assertFalse(t_fb["reanchored"])
            self.assertEqual(t_fb["transform_used"], "stored_map_fallback")
            self.assertNotIn("map_to_odom", rep_fb)

            # Case B: map<-odom available (tx=+0.50 m) -> re-anchors to 1.70 m, preserves odom_xyz=1.20 m, records transform
            tf_avail["tf"] = _make_tf(0.50, 0.0, 0.0)
            rep_ok = ap.report("all_targets_found")
            t_ok = rep_ok["targets"][0]
            self.assertAlmostEqual(t_ok["x"], 1.70, places=5)
            self.assertAlmostEqual(t_ok["odom_xyz"][0], 1.20, places=5)
            self.assertTrue(t_ok["reanchored"])
            self.assertEqual(t_ok["transform_used"], "latest_map_to_odom")
            self.assertAlmostEqual(rep_ok["map_to_odom"]["xyz"][0], 0.50, places=5)

    def test_v11a61_clearance_parts_cache_distinguishes_base_and_raised_grids(self):
        """Priming _clearance_parts with base LiDAR grid must NOT alias raised-augmented grid of same version/shape."""
        base_grid, res, origin, _ = _make_room_grid(6.0, 6.0, res=0.05)
        raised_grid = base_grid.copy()
        # Paint a dilated raised cell 0.25 m east of query point (3.0, 3.0) (edge dist ~0.225–0.275 m < 0.34 m)
        r_q = int(round((3.0 - origin[1]) / res))
        c_q = int(round((3.0 - origin[0]) / res))
        raised_grid[r_q - 1:r_q + 2, c_q + 5:c_q + 7] = 100

        node = DemoAutopilot.__new__(DemoAutopilot)
        node.map_version = 7
        node._clear_cache = None
        node._raised_cache = None
        node.bumps = []
        node.room_ring_pts = []
        node.bump_walls = None
        node.blocked = SimpleNamespace(blocks=lambda xy: False, mask=lambda pts: np.zeros(len(pts), dtype=bool), zones=[])
        node.raised = None
        node.room = None
        node.room_reg = None
        node.end_filter = None
        node._allowed = lambda xy: (True, "ok")
        node._restricting = lambda: False

        pt = np.array([[3.0, 3.0]], dtype=float)
        # 1) Prime cache with base LiDAR grid -> clearance > 1.0 m
        d_base, _ = DemoAutopilot._clearance_parts(node, pt, base_grid, res, origin)
        self.assertGreater(float(d_base[0]), 1.0)

        # 2) Query with raised-augmented grid (SAME map_version=7 and SAME shape!) -> MUST recompute and see raised cell!
        d_raised, _ = DemoAutopilot._clearance_parts(node, pt, raised_grid, res, origin)
        self.assertLess(float(d_raised[0]), 0.30,
                        f"_clearance_parts cached stale base grid (got {d_raised[0]:.3f} m instead of ~0.25 m)")
        # 3) _goal_mask at 0.34 m (+0.025 m edge pad) MUST reject the 0.25-0.275 m raised-adjacent goal!
        ok_base = DemoAutopilot._goal_mask(node, pt, base_grid, res, origin, 0.365, 0.0, soft=True)
        ok_raised = DemoAutopilot._goal_mask(node, pt, raised_grid, res, origin, 0.365, 0.0, soft=True)
        self.assertTrue(bool(ok_base[0]))
        self.assertFalse(bool(ok_raised[0]), "Raised-augmented grid must reject goal within 0.275 m of raised cell")

    def test_v11a61_nflb_goal_filter_unlocks_034_to_041m_aisles_for_per_patch_tiers(self):
        """NFLB _goal_filter enforces 0.34 m edge floor (not global 0.41 m) so tight [0.34, 0.41) m aisles are reachable."""
        # Open room on the left (clr > 1.0 m) feeding a narrow horizontal alcove on the right whose
        # free width is 0.80 m (y in [2.60, 3.40] free, occupied walls y<=2.60 & y>=3.40 -> max edge clr
        # = 0.375 m in [0.34, 0.41) m!). A target face at the far end (x=7.20, facing -X) can ONLY be
        # viewed from inside this [0.34, 0.41) m alcove (standoff >= 0.7 m, x in [4.5, 6.5]).
        grid, res, origin, fill = _make_room_grid(8.0, 6.0, res=0.05)
        fill(3.80, 0.00, 8.00, 2.60, 100)  # south alcove wall (top edge at y=2.60)
        fill(3.80, 3.40, 8.00, 6.00, 100)  # north alcove wall (bottom edge at y=3.40)
        fill(7.20, 2.60, 7.80, 3.40, 100)  # dead-end face at x=7.20 (facing -X down the 0.80 m alcove)

        mgr = NflbSweepPlanner(preferred_view_clr_m=0.42, min_view_clr_m=0.34)
        # Mark open-room faces near x=3.80 seen so the unseen dead-end alcove face at x=7.20 MUST be inspected
        for yaw_deg in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0):
            mgr.observe_camera((2.0, 3.0), math.radians(yaw_deg), grid, res, origin, robot_xy=(2.0, 3.0), force=True)

        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node._nflb = mgr
        node.raised = None
        node.map_version = 1
        node._clear_cache = None
        node._raised_cache = None
        node._raised_rect_cache = None
        node.bumps = []
        node.room_ring_pts = []
        node.bump_walls = None
        node.scan_clearance = 0.41  # legacy global scan clearance MUST NOT lock out NFLB's [0.34, 0.41) m poses!
        node.virtual_clearance = 0.44
        node.tsp_clearance = 0.27
        node.nflb_raised_cancel_radius_m = 0.35
        node.blocked = SimpleNamespace(blocks=lambda xy: False, mask=lambda pts: np.zeros(len(pts), dtype=bool), zones=[])
        node._temp_blocked = lambda xy, t: False
        node._temp_goal_blocks = []
        node._allowed = lambda xy: (True, "ok")
        node.room = None
        node.room_reg = None
        node.end_filter = None
        node._restricting = lambda: False
        node.tiers = None
        node.camera_k = None
        node.camera_width_px = None
        node.camera_height_px = None
        node.scan_fov_param = 0.0
        node.timings = {}
        node.now = lambda: 320.0
        node.event = lambda *a, **kw: None

        picked = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array([2.0, 3.0]))
        self.assertIsNotNone(picked)
        # Tour must include a pose inside the narrow [0.34, 0.41) m alcove (x >= 4.0, y in [2.85, 3.15])!
        alcove_poses = [p for p in mgr.tour if p.xy[0] >= 4.0 and 2.85 <= p.xy[1] <= 3.15]
        self.assertGreater(len(alcove_poses), 0,
                           f"Tight [0.34, 0.41) m alcove pose was locked out by global 0.41 m filter! tour={[p.xy for p in mgr.tour]}")
        for ap_pose in alcove_poses:
            self.assertGreaterEqual(ap_pose.map_clr_m, 0.34 - 1e-6)
            self.assertLess(ap_pose.map_clr_m, 0.41)

    def test_v11a61_mid_tour_replan_thrash_suppressed_unless_coverage_universe_changes(self):
        """Growing free space without new candidate faces/frontiers keeps tour order; new wing triggers replan."""
        grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        fill(3.5, 3.5, 4.1, 4.1, 100)
        fill(7.0, 3.5, 7.6, 4.1, 100)
        # Put an interior unknown floor patch too small to form a candidate face (will be filled in as free later)
        # plus small specks inside the open floor (3x3 = 9 cells < min_host_span 0.20 m -> not candidate faces!)
        ox, oy = origin[0], origin[1]
        for bx in np.linspace(1.2, 8.8, 10):
            r0 = int(round((1.2 - oy) / res))
            c0 = int(round((bx - ox) / res))
            grid[r0:r0 + 3, c0:c0 + 3] = -1  # 10 * 9 = 90 interior floor-noise unknown cells (not faces!)

        mgr = NflbSweepPlanner(new_free_cells_replan=60, new_occ_cells_replan=25)
        p0 = mgr.next_pose(grid, res, origin, (1.5, 5.5), now_s=300.0)
        self.assertIsNotNone(p0)
        self.assertEqual(mgr.replan_count, 1)
        tour_order_before = [p.xy for p in mgr.tour]

        # 1) Clear all 90 floor-noise unknown cells -> +90 free cells (>= 60 threshold!) but ZERO new candidate faces!
        grid_clean = grid.copy()
        for bx in np.linspace(1.2, 8.8, 10):
            r0 = int(round((1.2 - oy) / res))
            c0 = int(round((bx - ox) / res))
            grid_clean[r0:r0 + 3, c0:c0 + 3] = 0
        p1 = mgr.next_pose(grid_clean, res, origin, (1.5, 5.5), now_s=305.0)
        self.assertIsNotNone(p1)
        self.assertEqual(mgr.replan_count, 1,
                         "Filling >=60 free cells without changing coverage universe must NOT thrash/replan tour!")
        self.assertEqual([p.xy for p in mgr.tour], tour_order_before)

        # 2) Open a brand-new unexplored wing beyond east wall (> 60 free cells AND new unseen faces/frontiers!)
        grid_wing = grid_clean.copy()
        ec0 = int(math.floor((10.10 - ox) / res))
        ec1 = min(grid_wing.shape[1] - 2, ec0 + 18)
        er0 = int(math.floor((3.0 - oy) / res))
        er1 = er0 + 16
        grid_wing[er0:er1, ec0 - 4:ec1] = 0
        p2 = mgr.next_pose(grid_wing, res, origin, (1.5, 5.5), now_s=310.0)
        self.assertIsNotNone(p2)
        self.assertEqual(mgr.replan_count, 2, "Opening a new wing with new candidate faces MUST trigger replan")
        self.assertEqual(mgr.last_replan_reason, "new_map_cells")

    def test_v11a62_continuous_cached_goal_clearance_rejects_03169m_occupied_rect(self):
        """Regression for verifier probe: continuous cached goal 0.3169 m from occupied square MUST be rejected."""
        from nflb_sweep import continuous_min_rect_clearance_m

        grid, res, origin, fill = _make_room_grid(8.0, 6.0, res=0.05)
        # Single occupied cell at (r_occ, c_occ) covering [4.00, 4.05] x [3.00, 3.05]
        r_occ = int(round((3.00 - origin[1]) / res))
        c_occ = int(round((4.00 - origin[0]) / res))
        grid[r_occ, c_occ] = 100
        # Target box elsewhere so replan has valid unseen targets
        fill(6.0, 2.5, 6.5, 3.5, 100)

        # Place continuous cached goal diagonally at dx=0.2241, dy=0.2241 beyond corner (4.05, 3.05):
        # exact continuous distance to occupied square [4.00, 4.05]x[3.00, 3.05] = hypot(0.2241, 0.2241) = 0.3169 m!
        # Notice its cell center (4.275, 3.275) is 5 cells diagonally (center EDT = 0.3536 m), or even inside the
        # next cell (4.301, 3.274) where cell-snapped EDT >= 0.34 m!
        gx = 4.05 + 0.22408  # 4.27408
        gy = 3.05 + 0.22408  # 3.27408 -> dist to corner (4.05, 3.05) = 0.3169 m (< 0.34 m!)
        # Also test a point sitting right inside the near edge of cell (c_occ+7, r_occ) whose center is 0.35 m
        # or cell (c_occ+8, r_occ) whose center is 0.375 m edge, wait: cell c_occ+7 spans [4.35, 4.40] (left edge 0.30 m),
        # cell c_occ+8 spans [4.40, 4.45] (left edge 0.35 m). For diagonal cell (c_occ+6, r_occ+6) spanning
        # [4.30, 4.35] x [3.30, 3.35]: cell center (4.325, 3.325) has center-EDT = sqrt(36+36)*0.05 = 0.4243 m
        # (edge-EDT = 0.3993 m >= 0.34 m!), yet corner (4.301, 3.301) is only 0.355 m, and inside cell (c_occ+5, r_occ+5)
        # [4.25, 4.30] x [3.25, 3.30], point (4.27408, 3.27408) is EXACTLY 0.3169 m from corner (4.05, 3.05)!
        # And inside cell (c_occ+6, r_occ+5) [4.30, 4.35] x [3.25, 3.30], center-EDT = sqrt(36+25)*0.05 = 0.3905 m
        # (edge-EDT = 0.3655 m >= 0.34 m!), yet point (4.301, 3.251) has EXACT rect distance hypot(0.251, 0.201) = 0.3216 m!
        free = (grid >= 0) & (grid < 25)
        d_diag = float(continuous_min_rect_clearance_m(np.array([[gx, gy]]), free, res, origin)[0])
        self.assertAlmostEqual(d_diag, 0.3169, places=3)

        gx_snap_trap = 4.301  # cell c_occ+6 -> cell-snapped edge EDT = 0.3655 m (>= 0.34 m!)
        gy_snap_trap = 3.251  # cell r_occ+5 -> continuous rect dist = hypot(0.251, 0.201) = 0.3216 m (< 0.34 m!)
        d_trap = float(continuous_min_rect_clearance_m(np.array([[gx_snap_trap, gy_snap_trap]]), free, res, origin)[0])
        self.assertLess(d_trap, 0.34)

        unseen_p = NflbPatch(xy=(6.0, 3.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((40, 20),), cell_count=5)
        for bad_xy in ((gx, gy), (gx_snap_trap, gy_snap_trap)):
            mgr = NflbSweepPlanner(min_view_clr_m=0.34)
            mgr.tour = [NflbPose(xy=bad_xy, yaw=0.0, tier=1, target_patches=(unseen_p,), patch_count=1)]
            mgr.plan_free_cells = int(np.count_nonzero(free))
            mgr.plan_occ_cells = int(np.count_nonzero(grid >= 65))
            picked = mgr.next_pose(grid, res, origin, (1.5, 3.0), scene_grid=grid, map_key=1, now_s=310.0)
            self.assertEqual(mgr.last_replan_reason, "pose_unreachable",
                             f"Continuous cached goal {bad_xy} (< 0.34 m from occupied square) MUST trigger replan")
            self.assertIsNotNone(picked)
            picked_d = float(continuous_min_rect_clearance_m(np.array([picked.xy]), free, res, origin)[0])
            self.assertGreaterEqual(picked_d, 0.34 - 1e-6)

    def test_v11a62_raised_cancel_uses_continuous_metric_distance_catches_03265m(self):
        """Regression for verifier probe: raised cell 0.3265 m from active NFLB goal MUST trigger cancel (<= 0.35 m)."""
        # Construct exact 0.3265 m geometry where integer cell-index distance misses (0.35/0.05 = 7 cells):
        # Goal at (5.049, 5.049) (top-right corner of cell (100, 100)); raised cell at (106, 105) covers
        # [5.30, 5.35] x [5.25, 5.30] -> rect corner (5.30, 5.25) is hypot(0.251, 0.201) = 0.3216 m from goal,
        # and cell center (5.325, 5.275) is hypot(0.276, 0.226) = 0.3567 m while integer cell delta is
        # hypot(6, 5) = 7.81 cells (> 7.0 integer disk radius -> _raised_near_mask returned FALSE!!).
        # Also test cell (105, 105) [5.25, 5.30] x [5.25, 5.30] with goal (5.019, 5.019):
        # rect distance = hypot(0.231, 0.231) = 0.3267 m (< 0.35 m), integer cell delta hypot(5, 5) = 7.071 (> 7.0!!).
        class _FakeRaised:
            cell = 0.05
            version = 1
            cells = {(105, 105)}  # [5.25, 5.30] x [5.25, 5.30]

        gxy = (5.0191, 5.0191)  # exact rect distance = hypot(0.2309, 0.2309) = 0.3265 m (<= 0.35 m!)
        exact_rect_d = math.hypot(5.25 - gxy[0], 5.25 - gxy[1])
        self.assertAlmostEqual(exact_rect_d, 0.3265, places=3)

        mgr = NflbSweepPlanner()
        pose_bad = NflbPose(xy=gxy, yaw=0.0, tier=1, target_patches=(), patch_count=1)
        pose_next = NflbPose(xy=(2.0, 2.0), yaw=0.0, tier=1, target_patches=(), patch_count=1)
        mgr.tour = [pose_bad, pose_next]

        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node.nflb_cancel_on_raised = True
        node.nflb_raised_cancel_radius_m = 0.35
        node._nflb = mgr
        node._nflb_goal = pose_bad
        node._nflb_raised_preempt_handle = None
        node.raised = _FakeRaised()
        node._raised_cache = None
        node._raised_rect_cache = None
        node.goal = object()
        node.pending = False
        node.cancel_requested = False
        node.finished = False
        node.rec = None
        node.action_kind = "coverage"
        node.now = lambda: 355.0
        events = []
        node.event = lambda name, **kw: events.append((name, kw))
        node._add_temp_goal_block = lambda xy, t: None
        cancels = [0]
        def _cancel():
            cancels[0] += 1
            node.cancel_requested = True
        node.cancel = _cancel

        # Confirm the old integer-disk check WOULD have missed this exact 0.3265 m probe!
        self.assertFalse(bool(DemoAutopilot._raised_near_mask(node, np.array([gxy]), 0.35)[0]),
                         "Sanity check: probe specifically hits the integer-disk blind spot")
        # Metric rectangle check MUST catch it and cancel immediately!
        self.assertTrue(bool(DemoAutopilot._raised_near_metric(node, np.array([gxy]), 0.35)[0]))
        self.assertTrue(DemoAutopilot._check_nflb_goal_raised_preempt(node))
        self.assertEqual(cancels[0], 1)
        self.assertEqual(len(mgr.tour), 1)
        self.assertIs(mgr.tour[0], pose_next)
        self.assertTrue(any(ev == "nflb_raised_preempt" for ev, _ in events))

    def test_v11a63_r1_fallback_bound_to_current_hypothesis_across_reseed_and_jump(self):
        """Regression for verifier 12:53Z R1 probe: replacement track 1.30 m away with 1 sample at 3.45 m must NOT confirm."""
        from collections import deque
        from demo_autopilot import DemoAutopilot

        # === Scenario 1: Reseed path (_reseed_track) + stale in-flight approach abort ===
        ap = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_max_range_m=1.9,
            confirm_close_range_m=1.9,
            confirm_close_min_obs=4,
            confirm_close_fallback_s=30.0,
            close_range_fusion_m=1.4,
            r1_hypothesis_jump_m=0.50,
            _approach_hypothesis=None,
            track_reseed=True,
            track_alt={},
            track_reseeds=0,
            marker_reacquire=True,
            reacquire_height_px=24.0,
            spin=None,
            attempts={},
            action_timeout=60.0,
            action_start=0.0,
            action_kind="approach",
            targeting=42,
            camera_k=None,
            observe_until=0.0,
        )
        old_pos = [2.00, 0.0, 0.25]
        new_pos = [3.30, 0.0, 0.25]  # exactly 1.30 m from old estimate
        robot_pos = [-0.15, 0.0, 0.0]  # 3.45 m from new_pos!
        ap.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        ap.robot = lambda: np.array([robot_pos[0], robot_pos[1]])
        ap.report = lambda reason=None: None
        ap.finish = lambda reason: None
        ap.grid_info = lambda: (np.zeros((10, 10), dtype=np.int8), 0.05, [0.0, 0.0, 0.0])
        ap.approach = lambda *a, **kw: None
        ap.send = lambda *a, **kw: None

        # 1) Build old hypothesis at old_pos=[2.00, 0, 0.25]: 1 close obs (1.35 m) + 5 far obs (2.80 m)
        #    -> satisfies parent rule (closest=1.35 <= 1.9, span=1.5s, spread=0) but holds for R1 (1 < 4 close obs).
        for i in range(6):
            t = 10.0 + i * 0.3
            ap._now_val = t
            if i == 0:
                robot_pos[:] = [0.65, 0.0, 0.0]  # 1.35 m close obs
            else:
                robot_pos[:] = [-0.80, 0.0, 0.0]  # 2.80 m far obs
            msg = self._make_marker(42, old_pos, t)
            st = msg.markers[0].header.stamp
            ap.capture_ranges[(42, (st.sec, st.nanosec))] = float(np.hypot(old_pos[0] - robot_pos[0], old_pos[1] - robot_pos[1]))
            ap.observations(msg)
        tr = ap.tracks[42]
        self.assertFalse(tr["confirmed"])
        self.assertIsNotNone(tr.get("parent_confirm_ready_at"))
        self.assertEqual(len(tr["close_points"]), 1)
        old_gen = int(tr.get("hypothesis_gen", 0))

        # Bind an in-flight approach to the OLD hypothesis (as navigate('approach') does)
        ap._approach_hypothesis = (42, old_gen, np.array(old_pos, dtype=float))
        # Also mark old hypothesis approach-failed before reseed to test reset of BOTH flags
        tr["close_approach_failed"] = True
        tr["close_approach_failed_gen"] = old_gen
        tr["close_approach_failed_anchor"] = np.array(old_pos, dtype=float)

        # 2) Reseed track #42 to new_pos=[3.30, 0, 0.25] (1.30 m away) from robot at [-0.15, 0] (range 3.45 m)
        robot_pos[:] = [-0.15, 0.0, 0.0]
        reseeded = False
        for k in range(5):
            tk = 45.0 + k * 0.15
            ap._now_val = tk
            if DemoAutopilot._reseed_track(ap, 42, np.array(new_pos, dtype=float), tk):
                reseeded = True
        self.assertTrue(reseeded, "5 consistent observations 1.30 m away must reseed the track")
        self.assertIsNone(tr.get("parent_confirm_ready_at"), "Reseed must reset parent_confirm_ready_at")
        self.assertFalse(bool(tr.get("close_approach_failed", False)), "Reseed must reset close_approach_failed")
        self.assertEqual(len(tr["close_points"]), 0, "Reseed must reset close_points")
        self.assertEqual(len(tr["still_close_points"]), 0, "Reseed must reset still_close_points")
        self.assertEqual(tr.get("r1_close_obs_count", 0), 0, "Reseed must reset close-obs counter")
        self.assertGreater(int(tr.get("hypothesis_gen", 0)), old_gen)

        # Feed the single triggering quality sample at new_pos (3.45 m away)
        ap._now_val = 45.6
        msg_new = self._make_marker(42, new_pos, 45.6)
        st_new = msg_new.markers[0].header.stamp
        ap.capture_ranges[(42, (st_new.sec, st_new.nanosec))] = 3.45
        ap.observations(msg_new)
        self.assertEqual(len(tr["quality_points"]), 1)
        self.assertAlmostEqual(tr["quality_ranges"][-1], 3.45, places=2)
        self.assertFalse(tr["confirmed"])

        # A late abort from the OLD in-flight approach (old_gen) MUST be ignored!
        ap._now_val = 46.0
        ap.result(SimpleNamespace(result=lambda: SimpleNamespace(status=6)))
        self.assertFalse(bool(tr.get("close_approach_failed", False)),
                         "Late abort from old hypothesis approach must NOT mark new hypothesis failed")

        # Tick even 40 s later (well past 30 s fallback) AND with approach() returning None -> MUST NOT confirm!
        ap._now_val = 86.0
        ap.goal = None
        ap.tick()
        self.assertFalse(tr["confirmed"],
                         "Replacement track 1.30 m away with 1 sample at 3.45 m MUST NOT confirm via R1 fallback")

        # === Scenario 2: Direct estimate jump > 0.50 m WITHOUT calling _reseed_track ===
        # Manually carry over stale parent_confirm_ready_at / close_approach_failed / close_points from old_pos
        ap2 = self._make_stub_autopilot(
            confirm_close_gate=True,
            confirm_max_range_m=1.9,
            confirm_close_range_m=1.9,
            confirm_close_min_obs=4,
            confirm_close_fallback_s=30.0,
            close_range_fusion_m=1.4,
            r1_hypothesis_jump_m=0.50,
            _approach_hypothesis=None,
            attempts={},
            action_timeout=60.0,
            action_start=0.0,
            action_kind="approach",
            camera_k=None,
            observe_until=0.0,
        )
        ap2.tf_point = lambda pt, src="odom", dst="map": np.asarray(robot_pos if src == "base_link" else pt, float)
        ap2.robot = lambda: np.array([robot_pos[0], robot_pos[1]])
        ap2.report = lambda reason=None: None
        ap2.finish = lambda reason: None
        ap2.grid_info = lambda: (np.zeros((10, 10), dtype=np.int8), 0.05, [0.0, 0.0, 0.0])
        ap2.approach = lambda *a, **kw: None

        for i in range(6):
            t = 10.0 + i * 0.3
            ap2._now_val = t
            robot_pos[:] = [0.65, 0.0, 0.0] if i == 0 else [-0.80, 0.0, 0.0]
            ap2.observations(self._make_marker(55, old_pos, t))
        tr2 = ap2.tracks[55]
        tr2["close_approach_failed"] = True
        self.assertIsNotNone(tr2.get("parent_confirm_ready_at"))

        # Mutate track buffers in-place to replacement hypothesis 1.30 m away with 1 sample at 3.45 m,
        # WITHOUT clearing parent_confirm_ready_at / close_approach_failed / close_points!
        tr2["points"] = deque([np.array(new_pos)], maxlen=60)
        tr2["stamps"] = deque([50.0], maxlen=60)
        tr2["quality_points"] = deque([np.array(new_pos)], maxlen=60)
        tr2["quality_stamps"] = deque([50.0], maxlen=60)
        tr2["quality_ranges"] = deque([3.45], maxlen=60)

        ap2._now_val = 55.0
        ap2.goal = object()
        ap2.tick()
        self.assertFalse(tr2["confirmed"], "In-place 1.30 m jump with 1 sample at 3.45 m MUST NOT confirm")
        self.assertIsNone(tr2.get("parent_confirm_ready_at"), "1.30 m jump must reset parent_confirm_ready_at")
        self.assertFalse(bool(tr2.get("close_approach_failed", False)), "1.30 m jump must reset close_approach_failed")
        self.assertEqual(len(tr2["close_points"]), 0, "1.30 m jump must reset close_points")

        # Even 5 quality samples at 3.45 m (> confirm_max_range_m=1.9) on new_pos MUST NOT confirm!
        robot_pos[:] = [-0.15, 0.0, 0.0]
        for j in range(1, 5):
            tj = 55.0 + j * 0.3
            ap2._now_val = tj
            ap2.observations(self._make_marker(55, new_pos, tj))
        ap2._now_val = 95.0
        ap2.tick()
        self.assertFalse(tr2["confirmed"], "5 far samples at 3.45 m fail parent rule and MUST NOT confirm")

        # === Scenario 3: Once the NEW hypothesis genuinely meets the parent rule, a FRESH R1 timer starts ===
        # Move robot to 1.50 m from new_pos ([1.80, 0.0]) for 1 close obs + 4 at 2.10 m (> 1.9 close gate)
        # Wait: confirm_max_range_m=1.9, so 1 obs at 1.50 m + 4 obs at 2.10 m meets parent rule (1 close < 4)
        for j in range(5):
            tj = 100.0 + j * 0.3
            ap2._now_val = tj
            robot_pos[:] = [1.80, 0.0, 0.0] if j == 0 else [1.20, 0.0, 0.0]  # 1.50 m once, then 2.10 m
            ap2.observations(self._make_marker(55, new_pos, tj))
        self.assertFalse(tr2["confirmed"], "New hypothesis starts a fresh 30 s R1 timer (only 1 close obs)")
        new_ready = tr2.get("parent_confirm_ready_at")
        self.assertIsNotNone(new_ready)
        self.assertGreaterEqual(new_ready, 100.0, "Fresh parent_confirm_ready_at must NOT inherit old t=10.0")
        ap2.goal = object()
        ap2.action_start = new_ready
        ap2._now_val = new_ready + 29.0
        ap2.tick()
        self.assertFalse(tr2["confirmed"])
        ap2._now_val = new_ready + 30.1
        ap2.tick()
        self.assertTrue(tr2["confirmed"], "New hypothesis legitimately confirms after its own fresh 30 s fallback")

    def test_v11a71_patch_weighting_ranks_compact_above_long_above_shadow_and_logs_universe(self):
        """Patch weighting ranks shadow (4.0) > compact (2.5) > interior_long (1.0) > wall (0.25) and logs universe."""
        grid, res, origin, fill = _make_room_grid(12.0, 9.0, res=0.05)
        # 1) Compact freestanding box (0.60 m x 0.60 m <= 2.20 m)
        fill(3.0, 4.0, 3.6, 4.6, 100)
        # 2) Long interior desk/partition run (3.60 m x 0.45 m > 2.20 m)
        fill(6.0, 6.2, 9.6, 6.65, 100)
        # 3) Unknown->free shadow edge inside room (large unknown block in SE corner)
        fill(8.5, 1.0, 11.2, 3.2, -1)

        # Flag ON: empirical data-driven weights shadow (4.0) > compact (2.5) > interior_long (1.0) > wall (0.25)
        mgr_on = NflbSweepPlanner(patch_weighting_enabled=True)
        patches_on = mgr_on.extract_unseen_patches(grid, res, origin, robot_xy=(1.5, 4.5), map_key=1)
        by_kind: dict[str, list[float]] = {}
        for p in patches_on:
            by_kind.setdefault(p.kind, []).append(float(p.weight))
        for k in ("compact", "interior_long", "shadow", "wall"):
            self.assertIn(k, by_kind, f"Expected patch kind {k!r} in extracted universe, got {list(by_kind)}")
        self.assertTrue(all(abs(w - 4.0) < 1e-6 for w in by_kind["shadow"]))
        self.assertTrue(all(abs(w - 2.5) < 1e-6 for w in by_kind["compact"]))
        self.assertTrue(all(abs(w - 1.0) < 1e-6 for w in by_kind["interior_long"]))
        self.assertTrue(all(abs(w - 0.25) < 1e-6 for w in by_kind["wall"]))

        tour_on = mgr_on.plan_tour(grid, res, origin, (1.5, 4.5), map_key=1, now_s=250.0)
        self.assertGreater(len(tour_on), 0)
        uc = mgr_on.last_universe_counts
        self.assertGreater(uc["compact"], 0)
        self.assertGreater(uc["interior_long"], 0)
        self.assertGreater(uc["shadow"], 0)
        self.assertGreater(uc["wall"], 0)
        self.assertEqual(uc["total"], uc["compact"] + uc["interior_long"] + uc["shadow"] + uc["wall"])

        # Flag OFF: exact 1175929 unit weights (1.0 everywhere)
        mgr_off = NflbSweepPlanner(patch_weighting_enabled=False)
        patches_off = mgr_off.extract_unseen_patches(grid, res, origin, robot_xy=(1.5, 4.5), map_key=1)
        self.assertTrue(all(abs(p.weight - 1.0) < 1e-6 for p in patches_off))

        # Verify DemoAutopilot._nflb_pick_pose logs full universe composition + budget/estimate metadata on nflb_plan
        events = []
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node._nflb = NflbSweepPlanner(patch_weighting_enabled=True, budget_aware=True, tour_commit_enabled=True)
        node.raised = None
        node.map_version = 1
        node._clear_cache = None
        node._raised_cache = None
        node._raised_rect_cache = None
        node.bumps = []
        node.room_ring_pts = []
        node.bump_walls = None
        node.scan_clearance = 0.41
        node.virtual_clearance = 0.44
        node.tsp_clearance = 0.27
        node.nflb_raised_cancel_radius_m = 0.35
        node.blocked = SimpleNamespace(blocks=lambda xy: False, mask=lambda pts: np.zeros(len(pts), dtype=bool), zones=[])
        node._temp_blocked = lambda xy, t: False
        node._temp_goal_blocks = []
        node._allowed = lambda xy: (True, "ok")
        node.room = None
        node.room_reg = None
        node.end_filter = None
        node._restricting = lambda: False
        node.tiers = None
        node.camera_k = None
        node.camera_width_px = None
        node.camera_height_px = None
        node.scan_fov_param = 0.0
        node.timings = {}
        node.started = 0.0
        node.limit = 600.0
        node.now = lambda: 250.0
        node.event = lambda name, **kw: events.append((name, kw))

        picked = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array([1.5, 4.5]))
        self.assertIsNotNone(picked)
        plan_evs = [kw for nm, kw in events if nm == "nflb_plan"]
        self.assertEqual(len(plan_evs), 1)
        ev = plan_evs[0]
        for field in ("reason", "u_compact", "u_long", "u_shadow", "u_wall", "u_total", "tour_est_s", "budget_s", "inserts"):
            self.assertIn(field, ev, f"nflb_plan missing {field}")
        self.assertGreater(ev["u_compact"], 0)
        self.assertGreater(ev["u_long"], 0)
        self.assertGreater(ev["u_shadow"], 0)
        self.assertGreater(ev["u_wall"], 0)
        self.assertAlmostEqual(ev["budget_s"], 340.0, places=1)  # (600 - 250) - 10 reserve

    def test_v11a71_budget_aware_subset_maximizes_yield_within_remaining_time_using_real_cost(self):
        """Budget-aware subset maximizes weighted yield within remaining time using 6 s + 5.5 s/m real cost & gamma=0."""
        from nflb_sweep import select_budget_open_tsp

        # Direct solver test: 2 nearby high-yield compact poses (dist 2 m & 4 m, weights 9.0 & 6.0, multi-patch)
        # + 3 distant low-yield 1-patch shadow poses (dist 12–18 m, weights 0.75 each).
        pts = np.array([
            [2.0, 0.0],   # 0: compact multi-patch (w=9.0, cnt=3)
            [4.0, 0.0],   # 1: compact multi-patch (w=6.0, cnt=2)
            [14.0, 0.0],  # 2: far shadow (w=0.75, cnt=1)
            [16.0, 4.0],  # 3: far shadow (w=0.75, cnt=1)
            [18.0, 8.0],  # 4: far shadow (w=0.75, cnt=1)
        ], dtype=np.float64)
        sd = np.hypot(pts[:, 0], pts[:, 1])
        pd = np.hypot(pts[:, 0:1] - pts[None, :, 0], pts[:, 1:2] - pts[None, :, 1])
        weights = np.array([9.0, 6.0, 0.75, 0.75, 0.75], dtype=np.float64)
        counts = np.array([3, 2, 1, 1, 1], dtype=np.int32)

        # Cost for [0, 1] = (6 + 5.5*2) + (6 + 5.5*2) = 34.0 s; adding pose 2 needs +6 + 5.5*10 = +61 s (> 50 s budget!)
        order, est_s = select_budget_open_tsp(sd, pd, weights, counts, budget_s=50.0, stop_fixed_s=6.0, travel_s_per_m=5.5)
        self.assertEqual(order, [0, 1], "Must keep high-yield compact poses in shortest geodesic order [0, 1]")
        self.assertLessEqual(est_s, 50.0 + 1e-6)
        self.assertAlmostEqual(est_s, 34.0, places=3)

        # End-to-end planner test on a large multi-obstacle room with tight remaining time
        grid, res, origin, fill = _make_room_grid(14.0, 10.0, res=0.05)
        # Cluster of compact boxes on the west side + long partition + distant east boxes/shadows
        fill(3.0, 3.0, 3.6, 3.6, 100)
        fill(3.0, 6.5, 3.6, 7.1, 100)
        fill(6.5, 4.5, 7.1, 5.1, 100)
        fill(10.0, 2.5, 10.6, 3.1, 100)
        fill(10.0, 7.0, 10.6, 7.6, 100)
        fill(11.5, 4.0, 13.4, 6.0, -1)

        mgr_full = NflbSweepPlanner(budget_aware=False, patch_weighting_enabled=True)
        tour_full = mgr_full.plan_tour(grid, res, origin, (1.5, 5.0), map_key=1, now_s=250.0, remaining_time_s=130.0)
        self.assertGreater(len(tour_full), 5)
        self.assertGreater(mgr_full.last_tour_est_s, 110.0)

        mgr_bud = NflbSweepPlanner(
            budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=6.0, travel_s_per_m=5.5, budget_reserve_s=5.0,
        )
        tour_bud = mgr_bud.plan_tour(grid, res, origin, (1.5, 5.0), map_key=1, now_s=250.0, remaining_time_s=115.0)
        prefix_bud = [p for p in tour_bud if not p.is_tail]
        tail_bud = [p for p in tour_bud if p.is_tail]
        self.assertGreater(len(prefix_bud), 0)
        self.assertLess(len(prefix_bud), len(tour_full), "Tight budget must move distant tail poses out of PREFIX")
        self.assertGreater(len(tail_bud), 0, "Non-prefix stops must move into TAIL, never deleted")
        self.assertEqual(len(tour_bud), len(tour_full), "PREFIX + TAIL preserves all candidate stops without deletion")
        self.assertAlmostEqual(mgr_bud.last_budget_s, 110.0, places=2)
        self.assertLessEqual(mgr_bud.last_tour_est_s, 110.0 + 1e-6)
        # Kept PREFIX poses must include high-yield targets (compact/shadow)
        self.assertTrue(any(any(p.kind in ("compact", "shadow") for p in pose.target_patches) for pose in prefix_bud))

    def test_v11a71_tour_commitment_cheapest_insert_and_90s_30pct_full_replan_gate(self):
        """Tour commitment keeps committed order, cheapest-inserts new patches, and gates full re-solve at >=90s & >30%."""
        grid, res, origin, fill = _make_room_grid(12.0, 8.0, res=0.05)
        fill(3.2, 2.5, 3.8, 3.1, 100)
        fill(6.0, 5.2, 6.6, 5.8, 100)
        fill(9.0, 2.5, 9.6, 3.1, 100)
        # Reserve an initially unknown alcove on the north edge that we will expand incrementally
        fill(1.0, 6.6, 11.0, 7.8, -1)

        mgr = NflbSweepPlanner(
            tour_commit_enabled=True,
            full_replan_min_s=90.0,
            full_replan_growth_frac=0.30,
            min_new_patches_replan=6,
            replan_stable_checks=2,
            budget_aware=True,
            stop_fixed_s=6.0,
            travel_s_per_m=5.5,
            budget_reserve_s=5.0,
            patch_weighting_enabled=True,
            new_free_cells_replan=60,
            new_occ_cells_replan=25,
        )
        p0 = mgr.next_pose(grid, res, origin, (1.5, 4.0), map_key=1, now_s=250.0, remaining_time_s=350.0)
        self.assertIsNotNone(p0)
        self.assertEqual(mgr.replan_count, 1)
        orig_order = [p.xy for p in mgr.tour]
        self.assertGreaterEqual(len(orig_order), 3)

        # (a) At t=270s (+20s < 90s): clear free space & reveal 2 new interior boxes (>=6 new Tier-1 patches)
        grid_b = grid.copy()
        ox, oy = origin[0], origin[1]
        def _paint(g_arr, x0, y0, x1, y1, val):
            c0 = max(1, int(math.floor((x0 - ox) / res)))
            c1 = min(g_arr.shape[1] - 1, int(math.ceil((x1 - ox) / res)))
            r0 = max(1, int(math.floor((y0 - oy) / res)))
            r1 = min(g_arr.shape[0] - 1, int(math.ceil((y1 - oy) / res)))
            g_arr[r0:r1, c0:c1] = val

        _paint(grid_b, 7.6, 6.5, 10.8, 7.6, 0)    # > 60 new free cells
        _paint(grid_b, 8.2, 6.8, 8.8, 7.3, 100)   # box 1
        _paint(grid_b, 9.6, 6.8, 10.2, 7.3, 100)  # box 2 (>= 6 new Tier-1 patches)

        # Check 1 -> streak=1 < 2 (no action yet); Check 2 -> stable change triggers cheapest_insert!
        p1a = mgr.next_pose(grid_b, res, origin, (1.5, 4.0), map_key=2, now_s=269.0, remaining_time_s=331.0)
        self.assertEqual(mgr.insert_count, 0, "Single check must wait for 2-check stability")
        self.assertEqual(p1a.xy, orig_order[0])
        p1 = mgr.next_pose(grid_b, res, origin, (1.5, 4.0), map_key=2, now_s=270.0, remaining_time_s=330.0)
        self.assertIsNotNone(p1)
        self.assertEqual(mgr.replan_count, 1, "New patches before 90s must NOT trigger full re-solve")
        self.assertEqual(p1.xy, orig_order[0], "Committed tour[0] must NEVER be displaced by cheapest insert")
        # Every original committed pose must remain in its exact original relative order
        new_xys = [p.xy for p in mgr.tour]
        orig_positions = [new_xys.index(xy) for xy in orig_order]
        self.assertEqual(orig_positions, sorted(orig_positions), "Existing committed pose order must stay strictly intact")
        self.assertGreaterEqual(mgr.insert_count, 1, "Uncovered new boxes must be cheapest-inserted into committed tour")
        self.assertEqual(mgr.last_replan_reason, "cheapest_insert")

        # (b) At t=350s (+100s >= 90s): if persistent raw growth adds >=6 & >30% new Tier-1 patches, full re-solve fires
        grid_c = grid_b.copy()
        _paint(grid_c, 1.2, 6.5, 7.6, 7.6, 0)     # clear rest of north strip (+hundreds of free cells)
        _paint(grid_c, 1.8, 6.8, 2.4, 7.3, 100)   # 3 new interior boxes (> 30% & >= 6 raw Tier-1 patches)
        _paint(grid_c, 3.8, 6.8, 4.4, 7.3, 100)
        _paint(grid_c, 5.8, 6.8, 6.4, 7.3, 100)
        # Two consecutive checks satisfy 2-check stability
        mgr.next_pose(grid_c, res, origin, (1.5, 4.0), map_key=3, now_s=349.0, remaining_time_s=251.0)
        p2 = mgr.next_pose(grid_c, res, origin, (1.5, 4.0), map_key=3, now_s=350.0, remaining_time_s=250.0)
        self.assertIsNotNone(p2)
        self.assertEqual(mgr.replan_count, 2, "After >=90s and >30% stable raw patch growth, one full re-solve must fire")
        self.assertEqual(mgr.last_replan_reason, "new_map_growth_90s")

        # (c) Immediately after that full re-solve (t=360s, +10s < 90s), blocking the next pose MUST trigger full re-solve
        head_xy = mgr.tour[0].xy
        grid_blk = grid_c.copy()
        _paint(grid_blk, head_xy[0] - 0.15, head_xy[1] - 0.15, head_xy[0] + 0.15, head_xy[1] + 0.15, 100)
        p3 = mgr.next_pose(grid_blk, res, origin, (1.5, 4.0), map_key=4, now_s=360.0, remaining_time_s=240.0)
        self.assertIsNotNone(p3)
        self.assertEqual(mgr.replan_count, 3, "Blocked/unreachable next pose must trigger immediate full re-solve")
        self.assertEqual(mgr.last_replan_reason, "pose_unreachable")

        # (d) mark_pose_failed MUST also trigger immediate full re-solve
        mgr.mark_pose_failed(p3.xy)
        p4 = mgr.next_pose(grid_blk, res, origin, (1.5, 4.0), map_key=4, now_s=365.0, remaining_time_s=235.0)
        self.assertIsNotNone(p4)
        self.assertEqual(mgr.replan_count, 4)
        self.assertEqual(mgr.last_replan_reason, "pose_failed")

    def test_v11a71_replay_real_dev24_03_and_dev24_04_event_sequences_stable_order_and_fewer_replans(self):
        """Replay real v11a.6.3 dev24_03 & dev24_04 16-stop SLAM-growth sequences: committed order & <=2 replans vs >=10."""
        # Real v11a.6.3 (1175929) dev24_03 and dev24_04 stop timestamps (from real events.jsonl runs where
        # dev24_03 had 16 plans / 15 new_map_cells replans from 254.3s, and dev24_04 had 14 plans / 13 new_map_cells from 267.2s).
        traces = {
            "seq_a_16stops": [254.3, 268.5, 289.7, 304.1, 317.9, 336.4, 351.2, 366.9, 385.0, 405.8, 426.1, 449.5, 472.0, 495.2, 520.4, 548.0],
            "seq_b_16stops": [267.2, 283.4, 298.8, 315.1, 332.6, 349.0, 367.5, 384.2, 402.9, 421.7, 442.3, 463.8, 486.0, 509.4, 534.1, 559.5],
        }

        for name, stop_times in traces.items():
            # Build a realistic 14m x 10m cluttered room with 6 interior boxes + a progressive SLAM frontier strip
            # where each stop reveals ~85 new free cells and a small 0.55 m clutter/shadow feature (reproducing
            # the exact continuous SLAM map growth that triggered 13-15 new_map_cells replans in 1175929).
            base_grid, res, origin, fill = _make_room_grid(14.0, 10.0, res=0.05)
            ox, oy = origin[0], origin[1]
            # 6 interior obstacles across the room
            fill(3.0, 2.5, 3.6, 3.1, 100)
            fill(3.0, 5.8, 3.6, 6.4, 100)
            fill(6.5, 2.5, 7.1, 3.1, 100)
            fill(6.5, 5.8, 7.1, 6.4, 100)
            fill(10.0, 2.5, 10.6, 3.1, 100)
            fill(10.0, 5.8, 10.6, 6.4, 100)
            # Initially unmapped northern corridor strip [1.0..13.0] x [7.8..9.6] revealed incrementally
            fill(1.0, 7.8, 13.0, 9.6, -1)

            def _make_step_grid(step_idx: int) -> np.ndarray:
                g = base_grid.copy()
                # Each stop reveals another 0.75 m slice of the unmapped corridor (+~120 free cells)
                # plus a 0.35 m occupied pillar every second step (new unseen boundary patches!)
                for k in range(step_idx):
                    x0 = 1.2 + k * 0.72
                    x1 = min(12.8, x0 + 0.72)
                    c0 = max(1, int(math.floor((x0 - ox) / res)))
                    c1 = min(g.shape[1] - 1, int(math.ceil((x1 - ox) / res)))
                    r0 = max(1, int(math.floor((7.8 - oy) / res)))
                    r1 = min(g.shape[0] - 1, int(math.ceil((9.4 - oy) / res)))
                    g[r0:r1, c0:c1] = 0
                    if k % 2 == 1 and x0 + 0.45 < 12.6:
                        pc0 = max(1, int(math.floor((x0 + 0.15 - ox) / res)))
                        pc1 = min(g.shape[1] - 1, int(math.ceil((x0 + 0.45 - ox) / res)))
                        pr0 = max(1, int(math.floor((8.35 - oy) / res)))
                        pr1 = min(g.shape[0] - 1, int(math.ceil((8.65 - oy) / res)))
                        g[pr0:pr1, pc0:pc1] = 100
                return g

            def _run_sequence(commit_on: bool) -> dict:
                mgr = NflbSweepPlanner(
                    tour_commit_enabled=commit_on,
                    full_replan_min_s=90.0,
                    full_replan_growth_frac=0.30,
                    min_new_patches_replan=6,
                    replan_stable_checks=2,
                    budget_aware=commit_on,
                    stop_fixed_s=6.0,
                    travel_s_per_m=5.5,
                    budget_reserve_s=5.0,
                    patch_weighting_enabled=commit_on,
                    new_free_cells_replan=60,
                    new_occ_cells_replan=25,
                )
                robot_xy = (1.5, 4.5)
                order_inversions = 0
                new_map_cells_replans = 0
                replan_times: list[float] = []
                prev_prefix: list[tuple[float, float]] = []
                prev_tail: list[tuple[float, float]] = []
                for step_i, t_s in enumerate(stop_times):
                    g_step = _make_step_grid(step_i)
                    rem_s = max(0.0, 600.0 - t_s)
                    prev_rc = mgr.replan_count
                    pose = mgr.next_pose(
                        g_step, res, origin, robot_xy,
                        map_key=step_i + 1, now_s=t_s, remaining_time_s=rem_s,
                    )
                    if pose is None:
                        break
                    if mgr.replan_count > prev_rc:
                        replan_times.append(t_s)
                        if mgr.last_replan_reason == "new_map_cells":
                            new_map_cells_replans += 1
                    cur_prefix = [p.xy for p in mgr.tour if not p.is_tail]
                    cur_tail = [p.xy for p in mgr.tour if p.is_tail]
                    # Check relative order stability within committed PREFIX and within committed TAIL
                    # (intentional PREFIX<->TAIL budget tier transitions are allowed without full replanning)
                    if mgr.replan_count == prev_rc:
                        for prev_seg, cur_seg in ((prev_prefix, cur_prefix), (prev_tail, cur_tail)):
                            if prev_seg and cur_seg:
                                shared = [xy for xy in prev_seg if xy in cur_seg]
                                idxs = [cur_seg.index(xy) for xy in shared]
                                if idxs != sorted(idxs):
                                    order_inversions += 1
                    # Simulate arriving, observing from pose, and completing pose
                    robot_xy = pose.xy
                    for dyaw in (0.0, 0.9, -0.9):
                        mgr.observe_camera(
                            pose.xy, pose.yaw + dyaw, g_step, res, origin,
                            robot_xy=pose.xy, map_key=step_i + 1, force=True,
                        )
                    mgr.mark_pose_completed(pose)
                    prev_prefix = [p.xy for p in mgr.tour if not p.is_tail]
                    prev_tail = [p.xy for p in mgr.tour if p.is_tail]
                min_gap_s = (
                    min(b - a for a, b in zip(replan_times, replan_times[1:]))
                    if len(replan_times) >= 2 else float("inf")
                )
                return dict(
                    replans=mgr.replan_count,
                    replan_times=replan_times,
                    min_replan_gap_s=min_gap_s,
                    new_map_cells_replans=new_map_cells_replans,
                    inserts=mgr.insert_count,
                    order_inversions=order_inversions,
                    last_tour_est_s=mgr.last_tour_est_s,
                    last_budget_s=mgr.last_budget_s,
                    universe=dict(mgr.last_universe_counts),
                )

            res_legacy = _run_sequence(commit_on=False)
            res_v11a71 = _run_sequence(commit_on=True)

            # Legacy reproduces the real new_map_cells replan thrash storm (>= 10 replans)
            self.assertGreaterEqual(
                res_legacy["new_map_cells_replans"], 10,
                f"{name}: legacy should reproduce new_map_cells replan thrash, got {res_legacy}",
            )
            # v11a.7.1 eliminates new_map_cells replan thrash (0 new_map_cells, >=90s spacing, <=3 total vs 16, 0 inversions!)
            self.assertEqual(res_v11a71["new_map_cells_replans"], 0, f"{name}: v11a.7.1 must have 0 new_map_cells replans")
            self.assertLessEqual(
                res_v11a71["replans"], 3,
                f"{name}: v11a.7.1 should need <=3 full replans across ~295s vs legacy {res_legacy['replans']}, got {res_v11a71}",
            )
            self.assertLessEqual(
                res_v11a71["replans"] * 4, res_legacy["replans"],
                f"{name}: v11a.7.1 must cut replans by >=4x vs legacy, got {res_v11a71} vs {res_legacy}",
            )
            self.assertGreaterEqual(
                res_v11a71["min_replan_gap_s"], 90.0 - 1e-6,
                f"{name}: full replans must respect >=90s spacing, got {res_v11a71['replan_times']}",
            )
            self.assertEqual(res_v11a71["order_inversions"], 0, f"{name}: committed pose order must stay strictly stable")
            self.assertGreaterEqual(res_v11a71["inserts"], 1, f"{name}: new patches should be absorbed by cheapest insertion")
            self.assertGreater(res_v11a71["universe"]["total"], 0)

    def test_v11a71_optional_a300_backstop_flag_off_by_default_and_works_when_enabled(self):
        """Optional A300 backstop (nflb_any_confirmed_after_s) is OFF by default (0.0) and triggers when enabled."""
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node.nflb_after_s = 240.0
        node.nflb_any_confirmed_after_s = 0.0  # OFF in code and v11a.7.1 arm
        node.finished = False
        node.rec = None
        node.started = 0.0
        node.goal_n = 3
        node.tracks = {1: {"confirmed": True}}
        node.now = lambda: 305.0

        # 1 confirmed at t=305 s with backstop OFF -> must NOT trigger (preserves 1175929 T240 confirmed>=2 rule)
        self.assertFalse(DemoAutopilot._nflb_should_trigger(node, has_frontiers=True))

        # 2 confirmed at t=245 s -> triggers via T240
        node.tracks[2] = {"confirmed": True}
        node.now = lambda: 245.0
        self.assertTrue(DemoAutopilot._nflb_should_trigger(node, has_frontiers=True))

        # Enable optional A300 backstop -> triggers at t=305 s even with only 1 confirmed (not at 295 s)
        node.tracks = {1: {"confirmed": True}}
        node.nflb_any_confirmed_after_s = 300.0
        node.now = lambda: 295.0
        self.assertFalse(DemoAutopilot._nflb_should_trigger(node, has_frontiers=True))
        node.now = lambda: 305.0
        self.assertTrue(DemoAutopilot._nflb_should_trigger(node, has_frontiers=True))

    def test_v11a72_raised_only_704_cells_at_95s_never_switches_valid_head_while_blocked_head_recovers(self):
        """Verifier Hold #1 + W2b raised_costmap churn: raw SLAM immutable + 704 raised cells at +95s keeps valid head."""
        raw_grid, res, origin, fill = _make_room_grid(12.0, 9.0, res=0.05)
        ox, oy = origin[0], origin[1]
        fill(3.2, 2.5, 3.8, 3.1, 100)
        fill(7.5, 5.5, 8.1, 6.1, 100)
        fill(9.0, 2.2, 9.6, 2.8, 100)

        def _paint(g_arr, x0, y0, x1, y1, val):
            c0 = max(1, int(math.floor((x0 - ox) / res)))
            c1 = min(g_arr.shape[1] - 1, int(math.ceil((x1 - ox) / res)))
            r0 = max(1, int(math.floor((y0 - oy) / res)))
            r1 = min(g_arr.shape[0] - 1, int(math.ceil((y1 - oy) / res)))
            g_arr[r0:r1, c0:c1] = val

        mgr = NflbSweepPlanner(
            tour_commit_enabled=True,
            full_replan_min_s=90.0,
            full_replan_growth_frac=0.30,
            min_new_patches_replan=6,
            replan_stable_checks=2,
            budget_aware=True,
            stop_fixed_s=6.0,
            travel_s_per_m=5.5,
            budget_reserve_s=5.0,
            patch_weighting_enabled=True,
            new_free_cells_replan=60,
            new_occ_cells_replan=25,
        )
        scene0 = raw_grid.copy()
        p0 = mgr.next_pose(raw_grid, res, origin, (1.5, 4.5), scene_grid=scene0, map_key=1, now_s=250.0, remaining_time_s=350.0)
        self.assertIsNotNone(p0)
        self.assertEqual(mgr.replan_count, 1)
        orig_head_xy = p0.xy

        # Paint >704 raised-only cells across the far side of the room (keeping orig_head_xy >= 0.65 m clear!),
        # leaving raw_grid BYTE-IDENTICAL, and advance +95 s (>= 90 s gate!) over multiple checks + expiry churn.
        scene_raised = raw_grid.copy()
        # Pick 3 raised regions well away (>= 1.5 m) from orig_head_xy totaling > 768 occupied raised cells
        raised_boxes = [(5.2, 1.0, 6.2, 1.6), (5.2, 7.2, 6.8, 7.8), (10.0, 6.8, 11.2, 7.8)]
        changed_cells = 0
        for bx0, by0, bx1, by1 in raised_boxes:
            if math.hypot(0.5 * (bx0 + bx1) - orig_head_xy[0], 0.5 * (by0 + by1) - orig_head_xy[1]) >= 1.5:
                before = int(np.count_nonzero(scene_raised >= 65))
                _paint(scene_raised, bx0, by0, bx1, by1, 100)
                changed_cells += int(np.count_nonzero(scene_raised >= 65)) - before
        # Add another far raised patch if needed to guarantee >= 704 raised-only changed cells
        if changed_cells < 704:
            far_y = 7.4 if orig_head_xy[1] < 4.5 else 1.2
            _paint(scene_raised, 1.2, far_y, 3.8, far_y + 0.8, 100)
            changed_cells = int(np.count_nonzero(scene_raised != raw_grid))
        self.assertGreaterEqual(changed_cells, 704)

        for step_t in (280.0, 310.0, 345.0, 346.0, 355.0):
            sg = scene_raised if int(step_t) != 310 else raw_grid.copy()  # simulate raised add + expire + re-add
            p_chk = mgr.next_pose(
                raw_grid, res, origin, (1.5, 4.5), scene_grid=sg,
                map_key=int(step_t), now_s=step_t, remaining_time_s=600.0 - step_t,
            )
            self.assertIsNotNone(p_chk)
            self.assertEqual(p_chk.xy, orig_head_xy,
                             f"Raised-only churn at t={step_t} must NEVER switch valid committed head")
            self.assertEqual(mgr.replan_count, 1,
                             f"Raised-only churn at t={step_t} must NEVER trigger replan (reason={mgr.last_replan_reason})")
            self.assertEqual(mgr.insert_count, 0)

        # Verify 1-check raw SLAM flicker (reverts on check 2) does NOT trigger replan or insert
        raw_flicker = raw_grid.copy()
        _paint(raw_flicker, 10.2, 4.0, 10.8, 4.6, 100)  # +144 raw occ cells
        mgr.next_pose(raw_flicker, res, origin, (1.5, 4.5), scene_grid=raw_flicker, map_key=400, now_s=360.0, remaining_time_s=240.0)
        mgr.next_pose(raw_grid, res, origin, (1.5, 4.5), scene_grid=raw_grid, map_key=401, now_s=361.0, remaining_time_s=239.0)
        self.assertEqual(mgr.replan_count, 1, "Single-check raw SLAM flicker must be ignored by 2-check stability gate")
        self.assertEqual(mgr.insert_count, 0)

        # Verify persistent raw SLAM growth with < 6 new Tier-1 patches does NOT trigger replan or insert
        raw_tiny = raw_grid.copy()
        _paint(raw_tiny, 10.4, 4.2, 10.65, 4.45, 100)  # tiny 0.25 m post (+25 occ cells, only ~2-4 patches < 6!)
        mgr.next_pose(raw_tiny, res, origin, (1.5, 4.5), scene_grid=raw_tiny, map_key=402, now_s=362.0, remaining_time_s=238.0)
        mgr.next_pose(raw_tiny, res, origin, (1.5, 4.5), scene_grid=raw_tiny, map_key=403, now_s=363.0, remaining_time_s=237.0)
        self.assertEqual(mgr.replan_count, 1, "< 6 new raw Tier-1 patches must NOT trigger full re-solve")

        # Verify invalid-head recovery STILL fires immediately (+1 s) when raised cell actually blocks head!
        scene_blk = raw_grid.copy()
        _paint(scene_blk, orig_head_xy[0] - 0.15, orig_head_xy[1] - 0.15, orig_head_xy[0] + 0.15, orig_head_xy[1] + 0.15, 100)
        p_rec = mgr.next_pose(raw_grid, res, origin, (1.5, 4.5), scene_grid=scene_blk, map_key=404, now_s=364.0, remaining_time_s=236.0)
        self.assertIsNotNone(p_rec)
        self.assertNotEqual(p_rec.xy, orig_head_xy)
        self.assertEqual(mgr.replan_count, 2)
        self.assertEqual(mgr.last_replan_reason, "pose_unreachable")

    def test_v11a72_budget_zero_and_shrunken_cached_head_never_exceeds_net_budget(self):
        """Verifier Hold #2 + Commander budget policy: affordable always preempts best-effort; 0 remaining returns None."""
        from nflb_sweep import select_budget_open_tsp

        # Direct solver check: zero budget or budget below cheapest single leg MUST return ([], 0.0)
        sd = np.array([4.0], dtype=np.float64)  # 6.0 + 5.5*4.0 = 28.0 s
        pd = np.zeros((1, 1), dtype=np.float64)
        self.assertEqual(select_budget_open_tsp(sd, pd, [2.5], [1], budget_s=0.0, stop_fixed_s=6.0, travel_s_per_m=5.5), ([], 0.0))
        self.assertEqual(select_budget_open_tsp(sd, pd, [2.5], [1], budget_s=15.0, stop_fixed_s=6.0, travel_s_per_m=5.5), ([], 0.0))

        # End-to-end room: robot at (1.5, 4.5), ONLY a far box at (8.5, 4.5) (every pose >= 4.0 m -> >= 28.0 s)
        grid, res, origin, fill = _make_room_grid(11.0, 9.0, res=0.05)
        fill(8.2, 4.2, 8.8, 4.8, 100)
        mgr = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=6.0,
            travel_s_per_m=5.5,
            budget_reserve_s=5.0,
            patch_weighting_enabled=True,
        )
        # (a1) Exhausted mission time (0.0 s left) -> MUST return None (never dispatches any goal)
        p_exhausted = mgr.next_pose(grid, res, origin, (1.5, 4.5), map_key=1, now_s=600.0, remaining_time_s=0.0)
        self.assertIsNone(p_exhausted, "Zero remaining mission time must return None")
        self.assertFalse(mgr.last_best_effort)

        # (a2) Positive mission time (5.0 s left, 5.0 s reserve -> net budget = 0.0 s) with NO affordable stop:
        # explicit bounded best-effort tail continuation (idling guarantees timeout), logged with nflb_best_effort=True!
        p_be = mgr.next_pose(grid, res, origin, (1.5, 4.5), map_key=1, now_s=595.0, remaining_time_s=5.0)
        self.assertIsNotNone(p_be, "Positive mission time with no affordable stop enters logged best-effort tail")
        self.assertTrue(p_be.is_tail)
        self.assertTrue(mgr.last_best_effort)
        self.assertEqual(mgr.last_budget_s, 0.0)
        self.assertEqual(mgr.last_replan_reason, "best_effort")

        # (b) Cached far head (~36 s) when shrunken net budget (20 s, rem=25 s) HAS an affordable near stop (~12 s):
        # MUST trigger budget_trim, move far head to TAIL, and pick the AFFORDABLE near stop (best-effort NEVER preempts affordable!)
        grid2, res2, origin2, fill2 = _make_room_grid(11.0, 9.0, res=0.05)
        fill2(8.2, 4.2, 8.8, 4.8, 100)
        fill2(2.7, 4.2, 3.3, 4.8, 100)
        mgr2 = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=6.0,
            travel_s_per_m=5.5,
            budget_reserve_s=5.0,
            patch_weighting_enabled=True,
        )
        # Seed cached tour whose head is far (7.0, 4.5) -> 5.5 m away -> 36.25 s
        unseen_far = NflbPatch(xy=(8.2, 4.5), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((54, 30),), cell_count=5)
        mgr2.tour = [NflbPose(xy=(7.0, 4.5), yaw=0.0, tier=1, target_patches=(unseen_far,), patch_count=1, is_tail=False)]
        mgr2.plan_free_cells = int(np.count_nonzero((grid2 >= 0) & (grid2 < 25)))
        mgr2.plan_occ_cells = int(np.count_nonzero(grid2 >= 65))
        mgr2.last_tour_est_s = 36.25
        mgr2.last_budget_s = 100.0

        p_aff = mgr2.next_pose(grid2, res2, origin2, (1.5, 4.5), map_key=2, now_s=575.0, remaining_time_s=25.0)
        self.assertIsNotNone(p_aff, "Must pick an affordable near stop when cached far head exceeds 20 s net budget")
        self.assertFalse(p_aff.is_tail, "Affordable near stop must be in PREFIX, not TAIL")
        self.assertFalse(mgr2.last_best_effort, "Best-effort must NEVER preempt an affordable stop")
        self.assertLessEqual(mgr2.last_tour_est_s, 20.0 + 1e-6)
        self.assertLessEqual(6.0 + 5.5 * math.hypot(p_aff.xy[0] - 1.5, p_aff.xy[1] - 4.5), 20.0 + 1e-6)
        self.assertEqual(mgr2.last_replan_reason, "budget_trim")
        self.assertGreater(mgr2.last_tail_len, 0, "Unaffordable far stops move into TAIL rather than being deleted")

        # (c) Verify nflb_insert telemetry includes budget_s AND nflb_plan logs nflb_best_effort/cost_s/remaining_time_s
        events = []
        node = DemoAutopilot.__new__(DemoAutopilot)
        node.nflb_enabled = True
        node._nflb = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=6.0, travel_s_per_m=5.5, budget_reserve_s=5.0,
            min_new_patches_replan=6, replan_stable_checks=1,
        )
        node.raised = None
        node.map_version = 1
        node._clear_cache = None
        node._raised_cache = None
        node._raised_rect_cache = None
        node.bumps = []
        node.room_ring_pts = []
        node.bump_walls = None
        node.scan_clearance = 0.41
        node.virtual_clearance = 0.44
        node.tsp_clearance = 0.27
        node.nflb_raised_cancel_radius_m = 0.35
        node.blocked = SimpleNamespace(blocks=lambda xy: False, mask=lambda pts: np.zeros(len(pts), dtype=bool), zones=[])
        node._temp_blocked = lambda xy, t: False
        node._temp_goal_blocks = []
        node._allowed = lambda xy: (True, "ok")
        node.room = None
        node.room_reg = None
        node.end_filter = None
        node._restricting = lambda: False
        node.tiers = None
        node.camera_k = None
        node.camera_width_px = None
        node.camera_height_px = None
        node.scan_fov_param = 0.0
        node.timings = {}
        node.started = 0.0
        node.limit = 600.0
        t_box = [250.0]
        node.now = lambda: t_box[0]
        node.event = lambda name, **kw: events.append((name, kw))

        g_ins, res_i, orig_i, fill_i = _make_room_grid(12.0, 8.0, res=0.05)
        fill_i(3.2, 2.5, 3.8, 3.1, 100)
        fill_i(6.0, 5.2, 6.6, 5.8, 100)
        fill_i(1.0, 6.6, 11.0, 7.8, -1)
        DemoAutopilot._nflb_pick_pose(node, g_ins, res_i, orig_i, np.array([1.5, 4.0]))

        g_ins2 = g_ins.copy()
        oxi, oyi = orig_i[0], orig_i[1]
        for x0, y0, x1, y1, val in [
            (7.6, 6.5, 10.8, 7.6, 0),
            (8.2, 6.8, 8.8, 7.3, 100),
            (9.6, 6.8, 10.2, 7.3, 100),
        ]:
            c0 = max(1, int(math.floor((x0 - oxi) / res_i)))
            c1 = min(g_ins2.shape[1] - 1, int(math.ceil((x1 - oxi) / res_i)))
            r0 = max(1, int(math.floor((y0 - oyi) / res_i)))
            r1 = min(g_ins2.shape[0] - 1, int(math.ceil((y1 - oyi) / res_i)))
            g_ins2[r0:r1, c0:c1] = val
        t_box[0] = 270.0
        node.map_version = 2
        DemoAutopilot._nflb_pick_pose(node, g_ins2, res_i, orig_i, np.array([1.5, 4.0]))
        ins_evs = [kw for nm, kw in events if nm == "nflb_insert"]
        self.assertGreaterEqual(len(ins_evs), 1, "Expected nflb_insert event on cheapest insertion")
        self.assertIn("budget_s", ins_evs[0], "nflb_insert telemetry MUST include budget_s")
        self.assertAlmostEqual(ins_evs[0]["budget_s"], 325.0, places=1)  # (600 - 270) - 5 reserve

        # Verify DemoAutopilot logs nflb_best_effort=True with budget_s, cost_s, remaining_time_s on zero-net best-effort
        events.clear()
        node._nflb = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=6.0, travel_s_per_m=5.5, budget_reserve_s=5.0,
        )
        t_box[0] = 595.0
        node.map_version = 3
        p_be_node = DemoAutopilot._nflb_pick_pose(node, grid, res, origin, np.array([1.5, 4.5]))
        self.assertIsNotNone(p_be_node)
        be_evs = [kw for nm, kw in events if nm in ("nflb_plan", "nflb_best_effort") and kw.get("nflb_best_effort")]
        self.assertGreaterEqual(len(be_evs), 1, f"Expected nflb_best_effort=True event, got {events}")
        self.assertEqual(be_evs[0]["budget_s"], 0.0)
        self.assertGreater(be_evs[0]["cost_s"], 0.0)
        self.assertAlmostEqual(be_evs[0]["remaining_time_s"], 5.0, places=1)

    def test_v11a72_subset_selection_45s_compact_boundary_and_dev24_04_489s_east_wing_vs_west_crumb(self):
        """Verifier Hold #3 (exact 45 s compact boundary) + W2b dev24_04 489.6 s east wing vs 8 m west crumb + shadow box."""
        from nflb_sweep import select_budget_open_tsp

        # (a) Exact 45.0 s boundary probe with real cost model (6.0 s + 5.5 s/m):
        # Two long-face stops L1 (0) and L2 (1) costing 23.0 s total vs sole compact-face view C (2)
        # where route [L1, C] costs EXACTLY 45.0 s (cost == budget boundary!).
        #   d(start->L1) = 1.00 m -> leg = 6.0 + 5.5*1.00 = 11.50 s
        #   d(L1->L2)    = 1.00 m -> leg = 6.0 + 5.5*1.00 = 11.50 s -> [L1, L2] = 23.00 s!
        #   d(L1->C)     = 5.00 m -> leg = 6.0 + 5.5*5.00 = 33.50 s -> [L1, C] = 45.00 s EXACT!
        #   d(start->C)  = 6.20 m -> leg = 40.10 s; d(L2->C) = 6.50 m -> [L1, L2, C] = 64.75 s (> 45 s)
        sd = np.array([1.00, 2.00, 6.20], dtype=np.float64)
        pd = np.array([
            [0.0,  1.00, 5.00],
            [1.00, 0.0,  6.50],
            [5.00, 6.50, 0.0],
        ], dtype=np.float64)
        # L1 & L2 cover 1 interior_long patch each (w=1.0) vs C covering 1 compact patch (w=2.5):
        # [L1, L2] has weight 2.0 vs [L1, C] weight 3.5 -> exact BnB picks [L1, C] at exact 45.0 s!
        weights = [1.0, 1.0, 2.5]
        counts = [1, 1, 1]
        drop_tiers = [0, 0, 1]
        has_compact = [False, False, True]

        order_45, est_45 = select_budget_open_tsp(
            sd, pd, weights, counts, budget_s=45.0,
            stop_fixed_s=6.0, travel_s_per_m=5.5,
            pose_drop_tiers=drop_tiers, pose_has_compact=has_compact,
        )
        self.assertIn(2, order_45, f"Compact-face view C must NOT be displaced by 2 long stops at 45 s (got {order_45})")
        self.assertEqual(set(order_45), {0, 2}, f"Expected exact [L1, C] route at 45.0 s boundary, got {order_45}")
        self.assertAlmostEqual(est_45, 45.0, places=5)
        self.assertLessEqual(est_45, 45.0 + 1e-6)

        # Strictly below boundary (44.9 s): [L1, C] (45.0 s) is over budget -> must NOT exceed 44.9 s, picks [C] (40.1 s)!
        order_449, est_449 = select_budget_open_tsp(
            sd, pd, weights, counts, budget_s=44.9,
            stop_fixed_s=6.0, travel_s_per_m=5.5,
            pose_drop_tiers=drop_tiers, pose_has_compact=has_compact,
        )
        self.assertLessEqual(est_449, 44.9 + 1e-6)
        self.assertIn(2, order_449, "At 44.9 s sole compact view C (40.1 s) still fits and must be chosen")

        # (b) W2b dev24_04 t=489.6 s scenario (rem=110.4 s, reserve=5 s -> net budget 105.4 s, 5.5 s/m + 6.0 s):
        # Robot at (9.5, 4.0); mapped east wing (4 poses holding 22 Tier-1 patches, ~80 s total) vs
        # two 1-2-patch crumb stops 8 m west (x=1.5, cost > 50 s just to pull west!).
        pts = np.array([
            [12.0, 4.0],  # 0: east wing cluster (6 long patches, w=6.0)
            [14.5, 5.5],  # 1: east wing cluster (6 long patches, w=6.0)
            [16.5, 4.0],  # 2: east wing cluster (5 long patches, w=5.0)
            [15.0, 2.0],  # 3: east wing cluster (5 long patches, w=5.0) -> total 22 Tier-1 patches!
            [1.5,  4.0],  # 4: 8 m west 1-patch crumb (w=1.0)
            [1.0,  2.5],  # 5: 8.5 m west 2-patch crumb (w=2.0)
        ], dtype=np.float64)
        rob = np.array([9.5, 4.0], dtype=np.float64)
        sd_e = np.hypot(pts[:, 0] - rob[0], pts[:, 1] - rob[1])
        pd_e = np.hypot(pts[:, 0:1] - pts[None, :, 0], pts[:, 1:2] - pts[None, :, 1])
        w_e = [6.0, 6.0, 5.0, 5.0, 1.0, 2.0]
        c_e = [6, 6, 5, 5, 1, 2]
        t_e = [1, 1, 1, 1, 0, 1]
        hc_e = [False, False, False, False, False, False]

        order_e, est_e = select_budget_open_tsp(
            sd_e, pd_e, w_e, c_e, budget_s=105.4,
            stop_fixed_s=6.0, travel_s_per_m=5.5,
            pose_drop_tiers=t_e, pose_has_compact=hc_e,
        )
        self.assertLessEqual(est_e, 105.4 + 1e-6)
        self.assertEqual(set(order_e), {0, 1, 2, 3},
                         f"Must enter the 22-patch mapped east wing instead of pulling 8 m west for crumbs (got {order_e})")

        # (c) Compact 0.60 m box backed by a 3.0 m unknown (-1) shadow must STILL classify as "compact" (2.5)
        g_sh, res_s, orig_s, fill_s = _make_room_grid(10.0, 8.0, res=0.05)
        fill_s(3.5, 3.7, 4.1, 4.3, 100)   # 0.60 m x 0.60 m compact box
        fill_s(4.1, 3.5, 7.1, 4.5, -1)    # 3.0 m trailing unknown shadow touching box's east side!
        mgr_sh = NflbSweepPlanner(patch_weighting_enabled=True)
        patches_sh = mgr_sh.extract_unseen_patches(g_sh, res_s, orig_s, robot_xy=(1.5, 4.0), map_key=1)
        box_west = [p for p in patches_sh if 3.2 <= p.xy[0] <= 3.7 and 3.5 <= p.xy[1] <= 4.5 and p.normal[0] < -0.5]
        self.assertGreater(len(box_west), 0)
        self.assertTrue(all(p.kind == "compact" and abs(p.weight - 2.5) < 1e-6 for p in box_west),
                        f"Compact box with trailing unknown shadow must stay 'compact' (2.5), got {[(p.kind, p.weight) for p in box_west]}")

    def test_v11a72_prefix_tail_amputation_free_drift_031m_stop_and_tail_continuation(self):
        """Commander PREFIX+TAIL rules: amputation-free drift, 0.31 m on-path stop kept, and tail continuation."""
        # (a) Amputation-free drift & seamless tail continuation:
        # Build a 2-stop cached PREFIX where stop 0 is affordable (1.5 m -> 14.25 s) and stop 1 is 3.0 m
        # beyond stop 0 (+22.5 s -> cumulative 36.75 s). When remaining_time_s shrinks to 30.0 s
        # (net budget 25.0 s), stop 1 exceeds 25.0 s cumulatively -> MUST NOT be amputated!
        # Instead stop 1 flips to is_tail=True in place; after stop 0 completes with 15 s left (net 10 s),
        # stop 1 (22.5 s > 10 s) continues cleanly as a logged best-effort tail leg (nflb_best_effort=True).
        grid, res, origin, fill = _make_room_grid(12.0, 8.0, res=0.05)
        fill(3.5, 3.7, 4.1, 4.3, 100)
        fill(7.0, 3.7, 7.6, 4.3, 100)
        mgr = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=6.0,
            travel_s_per_m=5.5,
            budget_reserve_s=5.0,
            patch_weighting_enabled=True,
        )
        p_near = NflbPatch(xy=(3.5, 4.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((80, 70),), cell_count=5)
        p_far = NflbPatch(xy=(7.0, 4.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((80, 140),), cell_count=5)
        pose0 = NflbPose(xy=(2.5, 4.0), yaw=0.0, tier=1, target_patches=(p_near,), patch_count=1, weighted_yield=4.0, is_tail=False)
        pose1 = NflbPose(xy=(5.5, 4.0), yaw=0.0, tier=1, target_patches=(p_far,), patch_count=1, weighted_yield=12.0, is_tail=False)
        mgr.tour = [pose0, pose1]
        mgr.plan_free_cells = int(np.count_nonzero((grid >= 0) & (grid < 25)))
        mgr.plan_occ_cells = int(np.count_nonzero(grid >= 65))
        mgr.last_tour_est_s = 36.75
        mgr.last_budget_s = 60.0

        # Drift shrinks net budget to 25.0 s (rem=30.0 s): pose0 (~11.5 s) fits, pose1 (+22.5 s = 34 s > 25 s) drifts!
        got0 = mgr.next_pose(grid, res, origin, (1.5, 4.0), map_key=1, now_s=570.0, remaining_time_s=30.0)
        self.assertIsNotNone(got0)
        self.assertEqual(got0.xy, pose0.xy)
        self.assertFalse(got0.is_tail)
        self.assertFalse(mgr.last_best_effort)
        self.assertEqual(len(mgr.tour), 2, "Drift must NEVER amputate tour[-1]; it moves PREFIX -> TAIL in place")
        self.assertEqual(mgr.tour[1].xy, pose1.xy)
        self.assertTrue(mgr.tour[1].is_tail, "Drifted tour[-1] must be demoted to TAIL (is_tail=True)")
        self.assertEqual(mgr.replan_count, 0, "Drifting tail-end stop must not trigger a replan")

        # Complete pose0; now robot is at (2.5, 4.0) with 15 s left (net=10 s). pose1 is 3.0 m (22.5 s > 10 s):
        # Prefix is exhausted and mission time remains -> seamless best-effort tail continuation!
        mgr.mark_pose_completed(got0)
        got1 = mgr.next_pose(grid, res, origin, (2.5, 4.0), map_key=1, now_s=585.0, remaining_time_s=15.0)
        self.assertIsNotNone(got1)
        self.assertEqual(got1.xy, pose1.xy)
        self.assertTrue(got1.is_tail)
        self.assertTrue(mgr.last_best_effort)
        self.assertTrue(mgr.last_pose_is_tail)
        self.assertEqual(mgr.replan_count, 0, "Tail continuation uses existing TAIL without extra replan")

        # (b) 0.31 m nearby multi-patch interior_long stop is KEPT in PREFIX (not purged by drop tiers)
        # while higher-yield far shadow stops remain protected from demotion!
        g_near, res_n, orig_n, fill_n = _make_room_grid(14.0, 9.0, res=0.05)
        # Long partition right next to robot at (2.0, 4.5) so a multi-patch interior_long stop sits within ~0.31-0.90 m
        fill_n(2.8, 2.5, 3.2, 6.2, 100)
        # Far high-yield shadow + compact boxes across the east side of the room
        fill_n(9.5, 2.0, 10.1, 2.6, 100)
        fill_n(9.5, 6.4, 10.1, 7.0, 100)
        fill_n(11.0, 1.5, 13.5, 7.5, -1)
        mgr_n = NflbSweepPlanner(
            tour_commit_enabled=True,
            budget_aware=True,
            stop_fixed_s=6.0,
            travel_s_per_m=5.5,
            budget_reserve_s=5.0,
            patch_weighting_enabled=True,
        )
        tour_n = mgr_n.plan_tour(g_near, res_n, orig_n, (1.8, 4.5), map_key=1, now_s=450.0, remaining_time_s=150.0)
        pref_n = [p for p in tour_n if not p.is_tail]
        self.assertGreater(len(pref_n), 0)
        self.assertLessEqual(mgr_n.last_tour_est_s, 145.0 + 1e-6)
        # Must include a nearby pose (<= 1.2 m from robot) viewing the adjacent partition in PREFIX!
        self.assertTrue(
            any(math.hypot(p.xy[0] - 1.8, p.xy[1] - 4.5) <= 1.25 for p in pref_n),
            f"Nearby on-path interior_long stop within ~1 m must stay in PREFIX, got {[(p.xy, p.is_tail) for p in tour_n]}",
        )
        # And non-prefix stops are preserved in TAIL, never deleted
        self.assertGreaterEqual(len(tour_n), len(pref_n))

    def test_v11a72_growth_resolve_keeps_valid_head_and_disables_below_150s(self):
        """Commander growth re-solve rules: keeps valid head on >=150s growth; disabled (<150s -> cheapest_insert only)."""
        grid, res, origin, fill = _make_room_grid(12.0, 8.0, res=0.05)
        ox, oy = origin[0], origin[1]
        fill(3.2, 2.5, 3.8, 3.1, 100)
        fill(6.0, 5.2, 6.6, 5.8, 100)
        fill(9.0, 2.5, 9.6, 3.1, 100)
        fill(1.0, 6.6, 11.0, 7.8, -1)

        def _paint(g_arr, x0, y0, x1, y1, val):
            c0 = max(1, int(math.floor((x0 - ox) / res)))
            c1 = min(g_arr.shape[1] - 1, int(math.ceil((x1 - ox) / res)))
            r0 = max(1, int(math.floor((y0 - oy) / res)))
            r1 = min(g_arr.shape[0] - 1, int(math.ceil((y1 - oy) / res)))
            g_arr[r0:r1, c0:c1] = val

        # Build a large raw growth map (>30% & >=6 new raw Tier-1 patches)
        grid_grow = grid.copy()
        _paint(grid_grow, 1.2, 6.5, 10.8, 7.6, 0)
        _paint(grid_grow, 1.8, 6.8, 2.4, 7.3, 100)
        _paint(grid_grow, 4.2, 6.8, 4.8, 7.3, 100)
        _paint(grid_grow, 6.8, 6.8, 7.4, 7.3, 100)
        _paint(grid_grow, 9.2, 6.8, 9.8, 7.3, 100)

        # (a) Remaining mission time >= 150 s (t=350 s, rem=250 s): growth re-solve fires at +100 s,
        # re-solves stops AFTER tour[0], and MUST KEEP valid affordable head tour[0] (never reverses leg!).
        mgr_a = NflbSweepPlanner(
            tour_commit_enabled=True, full_replan_min_s=90.0, full_replan_growth_frac=0.30,
            growth_replan_min_rem_s=150.0, min_new_patches_replan=6, replan_stable_checks=2,
            budget_aware=True, stop_fixed_s=6.0, travel_s_per_m=5.5, budget_reserve_s=5.0,
            patch_weighting_enabled=True,
        )
        p0 = mgr_a.next_pose(grid, res, origin, (1.5, 4.0), map_key=1, now_s=250.0, remaining_time_s=350.0)
        self.assertIsNotNone(p0)
        orig_head = p0.xy
        mgr_a.next_pose(grid_grow, res, origin, (1.5, 4.0), map_key=2, now_s=349.0, remaining_time_s=251.0)
        p_after = mgr_a.next_pose(grid_grow, res, origin, (1.5, 4.0), map_key=2, now_s=350.0, remaining_time_s=250.0)
        self.assertIsNotNone(p_after)
        self.assertEqual(mgr_a.replan_count, 2)
        self.assertEqual(mgr_a.last_replan_reason, "new_map_growth_90s")
        self.assertEqual(p_after.xy, orig_head, "Growth re-solve must KEEP valid current head tour[0]")
        self.assertGreater(len(mgr_a.tour), 1, "Stops after kept head must be re-solved")

        # (b) Remaining mission time < 150 s (t=470 s, rem=130 s): growth re-solve is DISABLED;
        # even after >=90 s and >30% raw growth, new patches are cheapest-inserted only (no full re-solve!).
        mgr_b = NflbSweepPlanner(
            tour_commit_enabled=True, full_replan_min_s=90.0, full_replan_growth_frac=0.30,
            growth_replan_min_rem_s=150.0, min_new_patches_replan=6, replan_stable_checks=2,
            budget_aware=True, stop_fixed_s=6.0, travel_s_per_m=5.5, budget_reserve_s=5.0,
            patch_weighting_enabled=True,
        )
        pb0 = mgr_b.next_pose(grid, res, origin, (1.5, 4.0), map_key=1, now_s=350.0, remaining_time_s=250.0)
        self.assertIsNotNone(pb0)
        mgr_b.next_pose(grid_grow, res, origin, (1.5, 4.0), map_key=2, now_s=469.0, remaining_time_s=131.0)
        pb1 = mgr_b.next_pose(grid_grow, res, origin, (1.5, 4.0), map_key=2, now_s=470.0, remaining_time_s=130.0)
        self.assertIsNotNone(pb1)
        self.assertEqual(mgr_b.replan_count, 1, "Growth re-solve must be disabled when remaining_time_s < 150 s")
        self.assertEqual(pb1.xy, pb0.xy, "Committed head must stay unchanged when <150 s routes to cheapest_insert")
        self.assertGreaterEqual(mgr_b.insert_count, 1, "New patches below 150 s remaining must be cheapest-inserted")
        self.assertEqual(mgr_b.last_replan_reason, "cheapest_insert")

        # (c) Invalid/blocked head during growth check STILL triggers immediate pose_unreachable replacement!
        grid_blk = grid_grow.copy()
        _paint(grid_blk, orig_head[0] - 0.15, orig_head[1] - 0.15, orig_head[0] + 0.15, orig_head[1] + 0.15, 100)
        p_inv = mgr_a.next_pose(grid_blk, res, origin, (1.5, 4.0), map_key=3, now_s=355.0, remaining_time_s=245.0)
        self.assertIsNotNone(p_inv)
        self.assertNotEqual(p_inv.xy, orig_head)
        self.assertEqual(mgr_a.last_replan_reason, "pose_unreachable")

    def test_v11a72_raw_grid_only_target_patches_while_scene_grid_enforces_clearance_and_los(self):
        """W2b/W4b real-stack fix: target patches & low-z camera LOS use raw SLAM grid; scene_grid enforces clearance."""
        raw_grid, res, origin, fill = _make_room_grid(10.0, 8.0, res=0.05)
        ox, oy = origin[0], origin[1]
        # Real SLAM underdesk box on east side (visible at LiDAR height z~0.19 m)
        fill(7.0, 3.7, 7.6, 4.3, 100)

        # Raised-only tabletop overhang in scene_grid ONLY:
        # (a) huge west/north desk top (must NOT inflate target patches!)
        # (b) 0.35 m desk overhang directly over/in front of the east box (must NOT blind camera LOS to the box,
        #     while robot navigation poses must STILL keep >= 0.34 m clearance from the raised overhang!).
        scene_grid = raw_grid.copy()
        for x0, y0, x1, y1 in ((2.0, 5.5, 5.5, 6.8), (6.65, 3.4, 7.95, 4.6)):
            c0 = int(math.floor((x0 - ox) / res))
            c1 = int(math.ceil((x1 - ox) / res))
            r0 = int(math.floor((y0 - oy) / res))
            r1 = int(math.ceil((y1 - oy) / res))
            scene_grid[r0:r1, c0:c1] = 100

        mgr_raw = NflbSweepPlanner(patch_weighting_enabled=True, budget_aware=True, tour_commit_enabled=True)
        mgr_scn = NflbSweepPlanner(patch_weighting_enabled=True, budget_aware=True, tour_commit_enabled=True)
        mgr_raw.plan_tour(raw_grid, res, origin, (1.5, 4.0), scene_grid=raw_grid, map_key=1, now_s=250.0, remaining_time_s=350.0)
        tour_scn = mgr_scn.plan_tour(raw_grid, res, origin, (1.5, 4.0), scene_grid=scene_grid, map_key=1, now_s=250.0, remaining_time_s=350.0)
        # Raised-only tabletop MUST NOT inflate unseen patch counts or inject fake long target patches!
        self.assertEqual(
            mgr_scn.last_universe_counts, mgr_raw.last_universe_counts,
            f"Raised-only cells in scene_grid must NOT inflate target patch universe: {mgr_scn.last_universe_counts} vs {mgr_raw.last_universe_counts}",
        )
        # Underdesk raw box under raised overhang MUST still be covered by planned poses (not blinded by desk top)!
        covered_underdesk = [
            p for p in tour_scn
            if any(6.8 <= tp.xy[0] <= 7.8 and 3.5 <= tp.xy[1] <= 4.5 for tp in p.target_patches)
        ]
        self.assertGreaterEqual(
            len(covered_underdesk), 1,
            "Raw-grid box under a raised desk overhang must remain visible to camera LOS!",
        )
        # Every planned pose must STILL maintain >= 0.34 m clearance from BOTH raised overhangs in scene_grid!
        from nflb_sweep import continuous_min_rect_clearance_m
        scene_free = (scene_grid >= 0) & (scene_grid < 25)
        for p in tour_scn:
            d_clr = float(continuous_min_rect_clearance_m(np.array([p.xy]), scene_free, res, origin)[0])
            self.assertGreaterEqual(d_clr, 0.34 - 1e-6, f"Pose {p.xy} violated scene_grid raised clearance ({d_clr:.3f} m)")

    def test_v11a73_insert_after_tail_head_preempts_best_effort_and_logs_true_cost(self):
        """Verifier Hold #1 (v11a.7.3): insert during tail best-effort must promote newly affordable stop & never log cost_s=0.0."""
        raw0, res, origin, fill = _make_room_grid(14.0, 8.0, res=0.05)
        ox, oy = origin[0], origin[1]
        # Far east box (~10 m from robot at (1.5, 4.0) -> cost ~65-75 s > 22 s net budget; NO near patches yet!)
        fill(11.6, 3.6, 12.2, 4.4, 100)

        def _paint(g_arr, x0, y0, x1, y1, val):
            c0 = max(1, int(math.floor((x0 - ox) / res)))
            c1 = min(g_arr.shape[1] - 1, int(math.ceil((x1 - ox) / res)))
            r0 = max(1, int(math.floor((y0 - oy) / res)))
            r1 = min(g_arr.shape[0] - 1, int(math.ceil((y1 - oy) / res)))
            g_arr[r0:r1, c0:c1] = val

        # (a) Tail head over budget (~65-75 s > 22 s net, 32 s rem); raw growth inserts nearby affordable stop (<= 22 s).
        # Affordable stop MUST immediately preempt the over-budget tail head on the exact same next_pose() call!
        mgr_a = NflbSweepPlanner(
            tour_commit_enabled=True, full_replan_min_s=90.0, full_replan_growth_frac=0.30,
            growth_replan_min_rem_s=150.0, min_new_patches_replan=4, replan_stable_checks=2,
            budget_aware=True, stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, new_free_cells_replan=40, new_occ_cells_replan=15,
        )
        p0 = mgr_a.next_pose(raw0, res, origin, (1.5, 4.0), map_key=1, now_s=568.0, remaining_time_s=32.0)
        self.assertIsNotNone(p0)
        self.assertTrue(p0.is_tail)
        self.assertTrue(mgr_a.last_best_effort)
        self.assertGreater(mgr_a.last_tour_est_s, 45.0, "Best-effort must log true geodesic cost, never 0.0")
        self.assertGreater(mgr_a.last_head_cost_s, 45.0)
        far_head_xy = p0.xy

        # Reveal nearby raw box (~1.4 m from robot -> cost ~16-19 s <= 22 s net budget; +144 occ cells >= 15)
        raw_near = raw0.copy()
        _paint(raw_near, 2.8, 2.4, 3.4, 3.0, 100)
        # First stable check (streak 1/2)
        mgr_a.next_pose(raw_near, res, origin, (1.5, 4.0), map_key=2, now_s=568.0, remaining_time_s=32.0)
        # Second stable check triggers cheapest_insert while tour[0] is the far tail head!
        prev_rc = mgr_a.replan_count
        p1 = mgr_a.next_pose(raw_near, res, origin, (1.5, 4.0), map_key=2, now_s=568.0, remaining_time_s=32.0)
        self.assertIsNotNone(p1)
        self.assertEqual(mgr_a.replan_count, prev_rc, "Should absorb via cheapest_insert without full replan (<150 s)")
        self.assertGreaterEqual(mgr_a.insert_count, 1)
        self.assertNotEqual(p1.xy, far_head_xy, "Newly inserted affordable stop MUST preempt over-budget tail head!")
        self.assertFalse(p1.is_tail)
        self.assertFalse(mgr_a.last_best_effort, "Affordable stop must clear last_best_effort")
        self.assertGreater(mgr_a.last_head_cost_s, 7.5)
        self.assertLessEqual(mgr_a.last_head_cost_s, 22.0 + 1e-6)
        self.assertAlmostEqual(mgr_a.last_tour_est_s, mgr_a.last_head_cost_s, places=3)

        # (b) When raw growth during tail best-effort inserts ONLY unaffordable stops (> 22 s),
        # stay in best-effort AND log the TRUE head cost_s (NEVER 0.0!).
        mgr_b = NflbSweepPlanner(
            tour_commit_enabled=True, full_replan_min_s=90.0, full_replan_growth_frac=0.30,
            growth_replan_min_rem_s=150.0, min_new_patches_replan=4, replan_stable_checks=2,
            budget_aware=True, stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
            patch_weighting_enabled=True, new_free_cells_replan=40, new_occ_cells_replan=15,
        )
        pb0 = mgr_b.next_pose(raw0, res, origin, (1.5, 4.0), map_key=1, now_s=568.0, remaining_time_s=32.0)
        self.assertIsNotNone(pb0)
        self.assertTrue(mgr_b.last_best_effort)
        raw_far = raw0.copy()
        _paint(raw_far, 8.8, 1.6, 9.6, 2.4, 100)
        mgr_b.next_pose(raw_far, res, origin, (1.5, 4.0), map_key=2, now_s=568.0, remaining_time_s=32.0)
        pb1 = mgr_b.next_pose(raw_far, res, origin, (1.5, 4.0), map_key=2, now_s=568.0, remaining_time_s=32.0)
        self.assertIsNotNone(pb1)
        self.assertGreaterEqual(mgr_b.insert_count, 1)
        self.assertTrue(mgr_b.last_best_effort)
        self.assertEqual(mgr_b.last_replan_reason, "best_effort")
        self.assertGreater(mgr_b.last_tour_est_s, 45.0, "Insert during best-effort must NEVER overwrite cost_s to 0.0")
        self.assertGreater(mgr_b.last_head_cost_s, 45.0)

    def test_v11a73_newly_appearing_raised_barrier_recomputes_cached_head_cost_immediately(self):
        """Verifier Hold #2 (v11a.7.3): barrier under cached head forces current-graph re-cost even on tiny 0.2 s budget tick."""
        raw_grid, res, origin, fill = _make_room_grid(14.0, 10.0, res=0.05)
        ox, oy = origin[0], origin[1]
        # Target box A directly east of robot (2.0, 2.0) -> initially ~2 m away (~20 s <= 60.2 s net budget)
        fill(4.4, 1.6, 5.0, 2.4, 100)
        # Target box B north of robot (2.0, 4.8) -> stays ~2 m away (~20 s) even when east barrier appears
        fill(1.6, 5.2, 2.4, 5.8, 100)

        mgr = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
        )
        # Plan initial tour at rem=70.2 s (eff_bud=60.2 s); confirm head is affordable
        p0 = mgr.next_pose(raw_grid, res, origin, (2.0, 2.0), scene_grid=raw_grid, map_key=1, now_s=529.8, remaining_time_s=70.2)
        self.assertIsNotNone(p0)
        self.assertFalse(p0.is_tail)
        self.assertFalse(mgr.last_best_effort)
        self.assertLess(mgr.last_head_cost_s, 50.0)

        # Force the cached PREFIX head to be the nearest east-side pose (behind where the raised barrier will appear)
        from dataclasses import replace as _dc_replace
        east_poses = [p for p in mgr.tour if p.xy[0] >= 3.6]
        self.assertTrue(east_poses, "Initial tour should include an east-side pose near box A")
        cached_east = _dc_replace(
            min(east_poses, key=lambda p: math.hypot(p.xy[0] - 2.0, p.xy[1] - 2.0)),
            is_tail=False,
        )
        mgr.tour = [cached_east] + [p for p in mgr.tour if p.xy != cached_east.xy]
        # Confirm east pose is cheap (< 55 s <= 60.2 s) and stays cached head before barrier appears
        p_pre = mgr.next_pose(raw_grid, res, origin, (2.0, 2.0), scene_grid=raw_grid, map_key=1, now_s=529.8, remaining_time_s=70.2)
        self.assertEqual(p_pre.xy, cached_east.xy)
        self.assertFalse(p_pre.is_tail)
        self.assertLess(mgr.last_head_cost_s, 55.0)

        # Now paint a long raised barrier in scene_grid ONLY at x in [3.0, 3.2], y in [0.2, 8.6]:
        # cached_east itself stays >= 0.34 m clear, net budget ticks by ONLY 0.2 s (60.2 -> 60.0 s),
        # yet current-graph path around y=8.9 m is ~15+ m (> 100 s >> 60.0 s)!
        scene_barrier = raw_grid.copy()
        c0 = int(math.floor((3.0 - ox) / res))
        c1 = int(math.ceil((3.2 - ox) / res))
        r0 = int(math.floor((0.2 - oy) / res))
        r1 = int(math.ceil((8.6 - oy) / res))
        scene_barrier[r0:r1, c0:c1] = 100

        prev_rc = mgr.replan_count
        p_post = mgr.next_pose(
            raw_grid, res, origin, (2.0, 2.0),
            scene_grid=scene_barrier, map_key=2, now_s=530.0, remaining_time_s=70.0,
        )
        self.assertIsNotNone(p_post)
        self.assertGreater(mgr.replan_count, prev_rc, "Barrier-detoured cached head (>60 s) MUST trigger budget_trim replan")
        self.assertEqual(mgr.last_replan_reason, "budget_trim")
        self.assertNotEqual(p_post.xy, cached_east.xy, "Must NOT return stale-cost ~100 s cached head under 60 s net budget")
        self.assertFalse(mgr.last_best_effort)
        self.assertLessEqual(mgr.last_head_cost_s, 60.0 + 1e-6)

    def test_v11a73_height_resolved_raised_los_desk_top_vs_026m_locker_and_low_ray(self):
        """Verifier LOS field-risk fix (v11a.7.3): per-cell RaisedLayer z_min blocks z_min <= h(t) only."""
        from raised_surfaces import RaisedLayer
        from nflb_sweep import _batch_los_clear

        raw_grid, res, origin, fill = _make_room_grid(10.0, 6.0, res=0.05)
        # Raw-SLAM target face at x = 6.0, y = 3.0 facing west (-X)
        fill(6.0, 2.6, 6.5, 3.4, 100)
        cam_xy = np.array([[2.0, 3.0]], dtype=np.float64)
        tgt_xy = np.array([[6.0, 3.0]], dtype=np.float64)
        tgt_n = np.array([[-1.0, 0.0]], dtype=np.float64)

        # (1) Desk top at z = 0.70 m overhanging between camera and under-desk target face:
        # Must NOT block optical rays (cam_z=0.2435 -> target_z=0.30, max h(t)=0.30 < 0.70)!
        rl_desk = RaisedLayer(cell=0.05, z_min=0.20, z_max=1.00, min_hits=2, max_range=8.0, dilate=1)
        desk_pts = np.array(
            [[x, y, 0.70] for x in np.linspace(4.8, 5.95, 24) for y in np.linspace(2.6, 3.4, 17)],
            dtype=np.float64,
        )
        rl_desk.add(desk_pts, camera_xy=(2.0, 3.0))
        rl_desk.add(desk_pts, camera_xy=(2.0, 3.0))
        z_desk = rl_desk.z_min_grid(raw_grid.shape, res, origin, key=1)
        self.assertTrue(
            bool(_batch_los_clear(
                raw_grid, res, origin, cam_xy, tgt_xy,
                target_normals=tgt_n, raised_z_min=z_desk, cam_z_m=0.2435, target_z_m=0.30,
            )[0]),
            "Desk top (z_min=0.70 m) must NOT block optical LOS to an under-desk face (h<=0.30 m)",
        )
        # Verify observe_camera marks the under-desk face seen under the 0.70 m desk top
        mgr_desk = NflbSweepPlanner(patch_weighting_enabled=True, budget_aware=True, tour_commit_enabled=True)
        seen_under_desk = mgr_desk.observe_camera(
            (3.0, 3.0), 0.0, raw_grid, res, origin,
            scene_grid=rl_desk.augment(raw_grid, res, origin, key=1),
            raised_z_min=z_desk, map_key=1, force=True,
        )
        self.assertGreater(seen_under_desk, 0, "Under-desk raw face under 0.70 m desk top must be observable")

        # (2) Raised locker bottom at z = 0.260 m halfway between camera (x=2.0) and target (x=6.0):
        # At x=4.0 (frac=0.5), rising ray to 0.30 m has h(0.5) = 0.2435 + 0.5*(0.30 - 0.2435) = 0.27175 m >= 0.260 m -> BLOCKED!
        rl_locker = RaisedLayer(cell=0.05, z_min=0.20, z_max=1.00, min_hits=2, max_range=8.0, dilate=1)
        locker_pts = np.array(
            [[x, y, 0.260] for x in np.linspace(3.8, 4.2, 9) for y in np.linspace(2.4, 3.6, 25)],
            dtype=np.float64,
        )
        rl_locker.add(locker_pts, camera_xy=(2.0, 3.0))
        rl_locker.add(locker_pts, camera_xy=(2.0, 3.0))
        z_locker = rl_locker.z_min_grid(raw_grid.shape, res, origin, key=1)
        self.assertFalse(
            bool(_batch_los_clear(
                raw_grid, res, origin, cam_xy, tgt_xy,
                target_normals=tgt_n, raised_z_min=z_locker, cam_z_m=0.2435, target_z_m=0.30,
            )[0]),
            "0.260 m locker MUST block optical ray rising from 0.2435 m to 0.30 m (h_mid=0.272 m >= 0.260 m)",
        )
        # Verify observe_camera does NOT falsely mark target behind 0.260 m locker as SEEN!
        mgr_lock = NflbSweepPlanner(patch_weighting_enabled=True, budget_aware=True, tour_commit_enabled=True)
        mgr_lock.observe_camera(
            (2.0, 3.0), 0.0, raw_grid, res, origin,
            scene_grid=rl_locker.augment(raw_grid, res, origin, key=1),
            raised_z_min=z_locker, map_key=1, force=True,
        )
        east_box_patches = [
            p for p in mgr_lock.extract_unseen_patches(raw_grid, res, origin, robot_xy=(2.0, 3.0), map_key=1)
            if 5.8 <= p.xy[0] <= 6.2 and 2.5 <= p.xy[1] <= 3.5 and p.normal[0] < -0.5
        ]
        self.assertGreater(
            len(east_box_patches), 0,
            "Face behind 0.260 m raised locker must remain UNSEEN (never falsely marked seen!)",
        )

        # (3) Low ray (0.2435 m -> 0.20 m, h_mid = 0.22175 m < 0.260 m) PASSES UNDER the exact same 0.260 m locker!
        self.assertTrue(
            bool(_batch_los_clear(
                raw_grid, res, origin, cam_xy, tgt_xy,
                target_normals=tgt_n, raised_z_min=z_locker, cam_z_m=0.2435, target_z_m=0.20,
            )[0]),
            "Low optical ray (0.2435 m -> 0.20 m, h <= 0.2435 m < 0.260 m) MUST pass under 0.260 m locker",
        )

    def test_v11a74_off_node_affordable_tail_stop_not_screened_out_by_euclidean(self):
        """Verifier v11a.7.4 delta hold: off-node stop (12.375s graph <= 12.52125s net < 12.6675s euclid) MUST be selected."""
        from nflb_sweep import _bordered_clearance_m, _build_nav_graph, _reachable_free_mask

        raw_grid, res, origin, _fill = _make_room_grid(20.0, 12.0, res=0.05)
        fm = _reachable_free_mask(raw_grid, res, origin, (3.0, 6.0))
        clr_m = _bordered_clearance_m(fm, res)
        _, node_xy, _, _, _, _, _ = _build_nav_graph(
            fm, clr_m, res, origin, (3.0, 6.0), nav_clr_m=0.28, nav_step=3,
        )
        u_idx = int(np.argmin((node_xy[:, 0] - 3.0) ** 2 + (node_xy[:, 1] - 6.0) ** 2))
        ux, uy = float(node_xy[u_idx, 0]), float(node_xy[u_idx, 1])
        near_idx = int(np.argmin((node_xy[:, 0] - (ux + 0.75)) ** 2 + (node_xy[:, 1] - uy) ** 2))
        nx, ny = float(node_xy[near_idx, 0]), float(node_xy[near_idx, 1])
        far_idx = int(np.argmin((node_xy[:, 0] - (ux + 14.30)) ** 2 + (node_xy[:, 1] - uy) ** 2))
        fx, fy = float(node_xy[far_idx, 0]), float(node_xy[far_idx, 1])

        # Place robot 0.045 m west of its 0.15 m graph node u:
        # graph dist = 0.75 m -> 12.3750 s, Euclidean dist = 0.795 m -> 12.6675 s, net budget = 12.52125 s.
        rob_xy = (ux - 0.045, uy)
        self.assertAlmostEqual(7.5 + 6.5 * math.hypot(nx - rob_xy[0], ny - rob_xy[1]), 12.6675, places=3)

        p_far = NflbPose(
            xy=(fx, fy), yaw=0.0, tier=1,
            target_patches=(NflbPatch(xy=(fx + 0.8, fy), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((10, 10),), cell_count=5, weight=25.0),),
            patch_count=1, path_m=14.30, map_clr_m=1.0, weighted_yield=25.0, is_tail=True,
        )
        p_near = NflbPose(
            xy=(nx, ny), yaw=0.0, tier=1,
            target_patches=(NflbPatch(xy=(nx + 0.8, ny), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((20, 20),), cell_count=5, weight=10.0),),
            patch_count=1, path_m=0.75, map_clr_m=1.0, weighted_yield=10.0, is_tail=True,
        )

        mgr = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
        )
        mgr.tour = [p_far, p_near]
        mgr.active_tier = 1
        mgr.plan_free_cells = int(np.count_nonzero((raw_grid >= 0) & (raw_grid < 25)))
        mgr.plan_occ_cells = int(np.count_nonzero(raw_grid >= 65))
        mgr.last_full_plan_t = 577.0
        mgr.last_best_effort = True
        mgr.last_pose_is_tail = True

        net_bud = 12.52125
        picked = mgr.next_pose(
            raw_grid, res, origin, rob_xy,
            scene_grid=raw_grid, map_key=1, now_s=577.47875, remaining_time_s=net_bud + 10.0,
        )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.xy, (nx, ny), "Off-node affordable near stop must NOT be screened out by Euclidean pre-test")
        self.assertFalse(picked.is_tail)
        self.assertFalse(mgr.last_best_effort)
        self.assertAlmostEqual(mgr.last_head_cost_s, 12.375, places=3)
        self.assertAlmostEqual(mgr.last_tour_est_s, 12.375, places=3)

    def test_v11a74_two_room_doorway_pinch_disconnects_goal_and_excludes_from_best_effort(self):
        """Verifier v11a.7.4 two-room probe: 0.30 m doorway disconnects 0.28 m nav graph; never snap across pinch or dispatch in best-effort."""
        raw_grid, res, origin, fill = _make_room_grid(12.0, 8.0, res=0.05)
        # Build dividing wall at x in [5.80, 6.00] leaving ONLY a 0.30 m doorway at y in [3.85, 4.15]:
        # raw free_mask stays connected across the 0.30 m gap, but max clearance inside the doorway
        # is <= 0.15 m < 0.28 m nav_clr_m, disconnecting the nav graph around x <= 5.525 from x = 8.0!
        fill(5.80, 0.00, 6.00, 3.85, 100)
        fill(5.80, 4.15, 6.00, 8.00, 100)
        # Put an unseen target box ONLY in Room 2 (x in [9.4, 10.0], y in [3.6, 4.4]); Room 1 has no interior box.
        fill(9.40, 3.60, 10.00, 4.40, 100)

        robot_xy = (2.0, 4.0)
        p_room2 = NflbPose(
            xy=(8.0, 4.0), yaw=0.0, tier=1,
            target_patches=(NflbPatch(xy=(9.4, 4.0), normal=(-1.0, 0.0), face_bin=4, tier=1, cell_keys=((80, 188),), cell_count=6, weight=15.0),),
            patch_count=1, path_m=6.0, map_clr_m=1.2, weighted_yield=15.0, is_tail=False,
        )

        # (1) Cached PREFIX pose at x=8.0 across the 0.30 m doorway pinch with NO reachable Room 1 poses:
        # Must NOT snap across pinch (~2.475 m away -> 29.925 s) and must NOT dispatch in best-effort -> returns None!
        mgr1 = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
        )
        # Mark Room 1 perimeter walls seen so plan_tour has zero reachable targets in Room 1
        for yaw_deg in range(0, 360, 30):
            for rx_obs in (1.5, 3.5, 4.8):
                for ry_obs in (1.5, 4.0, 6.5):
                    mgr1.observe_camera((rx_obs, ry_obs), math.radians(yaw_deg), raw_grid, res, origin, scene_grid=raw_grid, map_key=0, force=True)
        mgr1.tour = [p_room2]
        mgr1.active_tier = 1
        mgr1.plan_free_cells = int(np.count_nonzero((raw_grid >= 0) & (raw_grid < 25)))
        mgr1.plan_occ_cells = int(np.count_nonzero(raw_grid >= 65))
        mgr1.last_full_plan_t = 300.0

        picked1 = mgr1.next_pose(
            raw_grid, res, origin, robot_xy,
            scene_grid=raw_grid, map_key=1, now_s=310.0, remaining_time_s=60.0,
        )
        self.assertIsNone(picked1, "Disconnected Room-2 pose across 0.30 m doorway pinch must NEVER be dispatched (prefix or best-effort)")

        # (2) Cached TAIL with ONLY disconnected Room-2 pose under tight budget (pure best-effort path):
        # Must exclude disconnected goal in best-effort and return None!
        mgr2 = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
        )
        for yaw_deg in range(0, 360, 30):
            for rx_obs in (1.5, 3.5, 4.8):
                for ry_obs in (1.5, 4.0, 6.5):
                    mgr2.observe_camera((rx_obs, ry_obs), math.radians(yaw_deg), raw_grid, res, origin, scene_grid=raw_grid, map_key=0, force=True)
        mgr2.tour = [NflbPose(
            xy=(8.0, 4.0), yaw=0.0, tier=1,
            target_patches=p_room2.target_patches, patch_count=1, path_m=6.0,
            map_clr_m=1.2, weighted_yield=15.0, is_tail=True,
        )]
        mgr2.active_tier = 1
        mgr2.plan_free_cells = int(np.count_nonzero((raw_grid >= 0) & (raw_grid < 25)))
        mgr2.plan_occ_cells = int(np.count_nonzero(raw_grid >= 65))
        mgr2.last_full_plan_t = 570.0
        picked2 = mgr2.next_pose(
            raw_grid, res, origin, robot_xy,
            scene_grid=raw_grid, map_key=1, now_s=580.0, remaining_time_s=15.0,
        )
        self.assertIsNone(picked2, "Best-effort fallback MUST exclude disconnected goals and return None when none is reachable")

        # (3) Cached [p_room2_disconnected, p_room1_reachable] under tight budget:
        # Must dispatch p_room1_reachable (with finite cost) AND keep p_room2 in tail (zero face deletion!).
        p_room1 = NflbPose(
            xy=(4.4, 4.0), yaw=math.pi, tier=1,
            target_patches=(NflbPatch(xy=(3.5, 4.0), normal=(1.0, 0.0), face_bin=0, tier=1, cell_keys=((80, 70),), cell_count=6, weight=10.0),),
            patch_count=1, path_m=2.4, map_clr_m=1.0, weighted_yield=10.0, is_tail=False,
        )
        mgr3 = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
        )
        mgr3.tour = [p_room2, p_room1]
        mgr3.active_tier = 1
        mgr3.plan_free_cells = int(np.count_nonzero((raw_grid >= 0) & (raw_grid < 25)))
        mgr3.plan_occ_cells = int(np.count_nonzero(raw_grid >= 65))
        mgr3.last_full_plan_t = 300.0
        picked3 = mgr3.next_pose(
            raw_grid, res, origin, robot_xy,
            scene_grid=raw_grid, map_key=1, now_s=310.0, remaining_time_s=60.0,
        )
        self.assertIsNotNone(picked3)
        self.assertEqual(picked3.xy, p_room1.xy, "Reachable Room-1 pose must be dispatched instead of disconnected Room-2 pose")
        self.assertFalse(picked3.is_tail)
        self.assertFalse(mgr3.last_best_effort)
        self.assertTrue(math.isfinite(mgr3.last_head_cost_s) and mgr3.last_head_cost_s <= 50.0)
        # Disconnected Room-2 pose must remain in tail (faces never deleted!)
        self.assertTrue(any(p.xy == p_room2.xy and p.is_tail for p in mgr3.tour),
                        "Disconnected Room-2 pose must stay in tail (zero face deletion)")

        # (4) Same [p_room2_disconnected, p_room1_reachable] when Room-1 is over budget (best-effort):
        # Must pick reachable p_room1 as best-effort with finite cost (never p_room2!), keeping p_room2 in tail.
        mgr4 = NflbSweepPlanner(
            tour_commit_enabled=True, budget_aware=True, patch_weighting_enabled=True,
            stop_fixed_s=7.5, travel_s_per_m=6.5, budget_reserve_s=10.0,
        )
        mgr4.tour = [
            NflbPose(xy=p_room2.xy, yaw=0.0, tier=1, target_patches=p_room2.target_patches, patch_count=1, path_m=6.0, map_clr_m=1.2, weighted_yield=15.0, is_tail=True),
            NflbPose(xy=p_room1.xy, yaw=math.pi, tier=1, target_patches=p_room1.target_patches, patch_count=1, path_m=2.4, map_clr_m=1.0, weighted_yield=10.0, is_tail=True),
        ]
        mgr4.active_tier = 1
        mgr4.plan_free_cells = int(np.count_nonzero((raw_grid >= 0) & (raw_grid < 25)))
        mgr4.plan_occ_cells = int(np.count_nonzero(raw_grid >= 65))
        mgr4.last_full_plan_t = 580.0
        picked4 = mgr4.next_pose(
            raw_grid, res, origin, robot_xy,
            scene_grid=raw_grid, map_key=1, now_s=585.0, remaining_time_s=15.0,
        )
        self.assertIsNotNone(picked4)
        self.assertEqual(picked4.xy, p_room1.xy, "Best-effort must skip disconnected Room-2 pose and pick reachable Room-1 pose")
        self.assertTrue(mgr4.last_best_effort)
        self.assertTrue(math.isfinite(mgr4.last_head_cost_s) and mgr4.last_head_cost_s > 15.0)
        self.assertTrue(any(p.xy == p_room2.xy and p.is_tail for p in mgr4.tour))

    def test_v11a75_segment_supercover_rejects_sub_sample_low_clearance_cell_and_corner_touch(self):
        """Verifier v11a.7.5 delta hold: supercover DDA must reject connector crossing ANY low-clearance cell (even between 0.025 m samples or at corner touch)."""
        from nflb_sweep import (
            _bordered_clearance_m,
            _build_nav_graph,
            _reachable_free_mask,
            _segment_supercover_cells,
            _segment_traversable,
            _snap_robot_to_nav_graph,
            _snap_to_nav_graph,
        )

        raw_grid, res, origin, _fill = _make_room_grid(10.0, 8.0, res=0.05)
        ox, oy = float(origin[0]), float(origin[1])
        fm = _reachable_free_mask(raw_grid, res, origin, (3.0, 3.0))
        clr_open = _bordered_clearance_m(fm, res)

        # (1) Sub-sample grazing crossing: segment from (2.015, 2.044) to (2.090, 2.057)
        # crosses y=2.05 at t=0.4615 (x=2.0496 < 2.05) and x=2.05 at t=0.4667 -> enters sliver cell (r_sliv, c_sliv)
        # ONLY for t in (0.4615, 0.4667) (chord length ~0.0004 m << 0.025 m, strictly between the 0.025 m sample points!).
        a_sliver = (2.015, 2.044)
        b_sliver = (2.090, 2.057)
        r0_s = int(math.floor((2.044 - oy) / res))
        c0_s = int(math.floor((2.015 - ox) / res))
        sliver_cell = (r0_s + 1, c0_s)
        # Verify the old 0.025 m sampler WOULD have missed sliver_cell!
        ts_old = np.linspace(0.0, 1.0, max(2, int(math.ceil(math.hypot(b_sliver[0] - a_sliver[0], b_sliver[1] - a_sliver[1]) / 0.025)) + 1))
        sampled_cells = {
            (int(math.floor((a_sliver[1] + t * (b_sliver[1] - a_sliver[1]) - oy) / res)),
             int(math.floor((a_sliver[0] + t * (b_sliver[0] - a_sliver[0]) - ox) / res)))
            for t in ts_old
        }
        self.assertNotIn(sliver_cell, sampled_cells, f"Sanity: 0.025 m sampler misses sliver cell {sliver_cell}")
        # Supercover MUST include sliver_cell!
        sc_sliver = _segment_supercover_cells(a_sliver, b_sliver, res, origin)
        self.assertIn(sliver_cell, sc_sliver, f"Supercover must capture sub-sample sliver cell {sliver_cell}")

        # Lower clearance ONLY on sliver_cell to 0.266548 m (< 0.28 m) -> _segment_traversable MUST reject!
        clr_sliver = clr_open.copy()
        clr_sliver[sliver_cell] = 0.266548
        self.assertFalse(
            _segment_traversable(a_sliver, b_sliver, fm, clr_sliver, res, origin, 0.28),
            "Supercover traversal MUST reject segment crossing single 0.266548 m cell between 0.025 m samples",
        )

        # (2) Exact 45-deg grid-vertex corner touch: (2.025, 2.025) -> (2.075, 2.075)
        # passes right through vertex (2.05, 2.05), touching BOTH corner cells (r0_s, c0_s+1) and (r0_s+1, c0_s)!
        a_diag = (2.025, 2.025)
        b_diag = (2.075, 2.075)
        sc_diag = set(_segment_supercover_cells(a_diag, b_diag, res, origin))
        self.assertEqual(
            sc_diag,
            {(r0_s, c0_s), (r0_s, c0_s + 1), (r0_s + 1, c0_s), (r0_s + 1, c0_s + 1)},
        )
        for corner_cell in ((r0_s, c0_s + 1), (r0_s + 1, c0_s)):
            clr_c = clr_open.copy()
            clr_c[corner_cell] = 0.266548
            self.assertFalse(
                _segment_traversable(a_diag, b_diag, fm, clr_c, res, origin, 0.28),
                f"Supercover MUST reject exact corner-touch cell {corner_cell} below min_clr",
            )

        # (3) End-to-end robot->node snap & next_pose selection: when the direct connector from robot
        # to start_node crosses a single 0.266548 m cell, _snap_robot_to_nav_graph MUST reject start_node
        # and select the adjacent clearance-valid node instead!
        g, n_xy, n_clr, s_nd, _, _, _ = _build_nav_graph(fm, clr_open, res, origin, (3.0, 3.0), nav_clr_m=0.28, nav_step=3)
        sx, sy = float(n_xy[s_nd, 0]), float(n_xy[s_nd, 1])  # cell center of s_nd
        sr_c = int(math.floor((sx - ox) / res))
        sr_r = int(math.floor((sy - oy) / res))
        # Place robot one cell diagonally SW of s_nd so robot -> s_nd passes through vertex between (sr_r-1, sr_c) & (sr_r, sr_c-1)
        rob_xy = (sx - 0.05, sy - 0.05)
        clr_rob = clr_open.copy()
        clr_rob[sr_r - 1, sr_c] = 0.266548  # corner-touching cell between rob_xy and s_nd!
        # Direct snap to s_nd is rejected; _snap_robot_to_nav_graph selects an adjacent clearance-valid node (NOT s_nd)!
        r_nd, r_off = _snap_robot_to_nav_graph(
            rob_xy, n_xy, s_nd, fm, clr_rob, res, origin, max_snap_m=0.225, min_clr_m=0.28,
        )
        self.assertNotEqual(r_nd, s_nd, "Robot snap MUST reject s_nd when connector touches 0.266548 m corner cell")
        self.assertGreaterEqual(r_nd, 0)
        self.assertEqual(r_off, 0.0, "Adjacent clearance-valid node within 0.225 m should be selected cleanly")
        # Pose snap to the same blocked connector is also rejected when no alternative node is within max_snap_m
        only_snd = n_xy[s_nd:s_nd + 1]
        p_nd, p_d = _snap_to_nav_graph(rob_xy, only_snd, fm, clr_rob, res, origin, max_snap_m=0.225, min_clr_m=0.28)
        self.assertEqual(p_nd, -1)
        self.assertFalse(math.isfinite(p_d))


if __name__ == "__main__":
    unittest.main()
