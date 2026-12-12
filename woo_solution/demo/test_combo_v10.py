"""Regression tests for combo-v10 (Commits c & d):
- Rolling frontier-cleared preemption (pure occupancy-grid geometry, exact handle
  isolation on result(), never blocks/fails/triggers arrival scan, never preempts
  marker_pull / furniture / perimeter / recovery / coverage / approach).
- Soft through_passage min_unknown_cells (24 -> 10) admitting small 10-23 cell
  pockets behind clean 0.70 m aisles while still rejecting slits, subfloor, and pinches.
- Compact lookback (Commit d) free-boundary thin-panel normals & compact-first
  priority over protrusion walls.
"""

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC / "osp_tb4", WS_SRC / "autopilot_package"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from local_views import (  # noqa: E402
    count_unknown_within_radius,
    frontier_goals_outside,
    through_passage_mask,
)

try:
    import demo_autopilot as da  # noqa: E402
    HAS_DEMO = True
except Exception:
    HAS_DEMO = False


class TestFrontierClearedPreemptAndSoftTP(unittest.TestCase):
    def test_count_unknown_within_radius_circle_and_rotated_origin(self):
        res = 0.05
        grid = np.zeros((100, 100), dtype=np.int8)
        # Put 4 unknown cells near (2.5, 2.5) = cell (50, 50)
        grid[50:52, 50:52] = -1
        # Put 20 unknown cells at corner of 1.3 m bounding box (dx=1.1, dy=1.1 -> r=1.556 > 1.3 m!)
        grid[71:76, 71:75] = -1
        unk, inb = count_unknown_within_radius(grid, res, (0.0, 0.0, 0.0), (2.5, 2.5), radius_m=1.3)
        self.assertGreater(inb, 1000)
        self.assertEqual(unk, 4)

        # Out of bounds query returns (0, 0)
        unk_oob, inb_oob = count_unknown_within_radius(grid, res, (0.0, 0.0, 0.0), (20.0, 20.0), radius_m=1.3)
        self.assertEqual((unk_oob, inb_oob), (0, 0))

        # Rotated origin (90 deg): world (x, y) = (origin_x - row*res, origin_y + col*res)
        rot_origin = (0.0, 0.0, math.pi / 2.0)
        # For row=50, col=50: world x = -50.5*0.05 = -2.525, y = +50.5*0.05 = +2.525
        unk_r, inb_r = count_unknown_within_radius(grid, res, rot_origin, (-2.525, 2.525), radius_m=0.5)
        self.assertGreater(inb_r, 50)
        self.assertEqual(unk_r, 4)

    def test_through_passage_min_unknown_10_admits_small_pocket_and_rejects_slits_and_subfloor(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        # Clean 0.70 m aisle (rows 43..57 free = 14 cells = 0.70 m, centerline row 50 has box_clr=0.325 m >= 0.31 m)
        # leading into a small 14-cell unknown pocket at cols 60..76 (width ~14 cells? make unknown 18 cells total in 0.65m window:
        # 11 cols x 14 rows in the full corridor, wait win=0.65m=13 cells -> put unknown at cols 60..76 on rows 45..55?
        # Wait: within win=13 cells of col 59, cols 60..72 = 13 cols x 11 rows = 143 cells. To get 16 unknown cells inside win=13,
        # place unknown starting at col 63 (0.20 m ahead <= 0.25 m) for 12 cells? Wait: 10 cols x 10 rows = 100 cells.
        # Put a narrow 10-cell wide unknown strip behind a 0.70 m aisle where win=13 sees 16 unknown cells (e.g. cols 64..79 -> 9 cols in win x 2? No, lat_rails span +-0.24 m = +-4.8 cells -> 10 rows!).
        # In win=13 around col 59 (cols 46..72), if unknown starts at col 63 (0.20 m ahead) on rows 45..55, cols 63..72 = 10 cols x 11 rows = 110 cells.
        # Actually if unknown starts at col 63 on rows 45..55, that's 110 cells; if we only need to test the `min_unknown_cells` threshold directly:
        # Make unknown start at col 64 (0.25 m ahead) on rows 45..55 -> cols 64..72 (9 cols), Wait: make point at col 59, unknown at cols 71..82? No, enter_steps=5 (0.25 m = col 64).
        # To get exactly ~16-20 unknown cells in the 0.65 m window while still satisfying fwd_steps=16 (0.80 m):
        # Put unknown in a 0.70 m corridor ONLY for 2 cols inside the 0.65 m window? Impossible if enter<=5 and win=13 (8 cols in win).
        # Wait: at res=0.10 m (coarser map), win=round(0.65/0.10)=6 cells -> enter=3 cols -> 3 cols x 6 rows = 18 unknown cells (< 24, >= 10)!!
        res_c = 0.10
        g_c = np.full((60, 60), 100, dtype=np.int8)
        g_c[20:40, 5:25] = 0          # open room
        g_c[26:33, 25:33] = 0         # 0.70 m aisle (7 free cells -> centerline row 29 has box_clr=0.35 m)
        g_c[26:33, 33:45] = -1        # unknown beyond aisle!
        # Query at col 30 (0.30 m before unknown? col 32 is 0.10 m before unknown; col 30 is 0.25 m -> enter_steps=3 reaches col 33!)
        # At col 30, win=6 covers cols 24..36 -> unknown cols in win = 33..36 (4 cols) x 7 rows (26..32)?Wait: 28 cells.
        # At col 30 with unknown starting at col 33 (rows 27..32 = 6 rows, wait 0.24/0.10=2.4 cells -> rows 27..31 = 5 rows! 4 cols x 5 rows = 20 cells!).
        g_c[26, 33:45] = 0
        g_c[32, 33:45] = 0
        # Wait: rows 27..31 = 5 rows -> center row 29, lat_rails +-2.4 -> rows 26.6..31.4 -> floor = 26..31 (6 rows).
        # Let's place unknown at cols 33..45 on rows 26..31 (6 rows) and query col 30 (win=6 -> cols 33..36 = 4? 30+6=36, 33,34,35,36 = 4 cols x 6 = 24;
        # make col 30 query at x=3.00 -> col 30; if unknown starts at col 34? No, enter_steps=3 -> col 33; use 0.05m grid with a diagonal corridor or res=0.10 with col 29.5? Wait: col 30 + 3 = 33 -> cols 33,34,35,36 (4 cols). If rows 27..31 (5 rows) with center 29.5 (lat_rails +-2.4 -> 27.1..31.9 -> rows 27..31 = 5 rows!) -> 4 * 5 = 20 unknown cells (< 24, >= 10)!)
        g_c[26, 33:45] = 0
        pt = np.array([[3.05, 2.95]])  # col 30, row 29.5
        ok_24 = bool(through_passage_mask(pt, g_c, res_c, origin, min_unknown_cells=24)[0])
        ok_10 = bool(through_passage_mask(pt, g_c, res_c, origin, min_unknown_cells=10)[0])
        self.assertFalse(ok_24, "20-cell pocket should be blocked under legacy min_unknown_cells=24")
        self.assertTrue(ok_10, "20-cell pocket behind clean 0.70m aisle must be admitted under min_unknown_cells=10")

        # Slit-pillar obstruction MUST STILL BE REJECTED under min_unknown_cells=10!
        g_slit = g_c.copy()
        g_slit[29, 34] = 100  # pillar in middle of swept corridor
        self.assertFalse(bool(through_passage_mask(pt, g_slit, res_c, origin, min_unknown_cells=10)[0]))

        # Subfloor 0.2850 m < 0.31 m MUST STILL BE REJECTED under through_passage_min_unknown_cells=10!
        g_sub = np.full((120, 120), 100, dtype=np.int8)
        g_sub[20:100, 10:55] = 0
        # Narrow 0.60 m aisle (12 free cells: rows 54..65 -> max box_clr = 0.30 m < 0.31 m!)
        g_sub[54:66, 55:75] = 0
        g_sub[54:66, 75:110] = -1
        pts_sub = frontier_goals_outside(
            [], g_sub, 0.05, origin, (2.0, 3.0),
            through_passage_clearance=0.31, through_passage_only=True,
            through_passage_min_unknown_cells=10,
        )
        self.assertEqual(pts_sub, [])

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_frontier_cleared_preempt_cancels_plain_explore_and_skips_scan_and_blocking(self):
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.frontier_cleared_preempt = True
        n.frontier_cleared_radius_m = 1.3
        n.frontier_cleared_max_unknown = 6
        n.frontier_cleared_min_dist_m = 0.6
        n._frontier_cleared_preempt_handle = None
        handle = object()
        n.goal = handle
        n.pending = False
        n.cancel_requested = False
        n.finished = False
        n.rec = None
        n.started = 0.0
        n.limit = 600.0
        n.map_msg = object()
        n.action_kind = "explore"
        n.action_start = 10.0
        n.action_timeout = 30.0
        n.goal_xy = (4.0, 3.0)
        n.goal_start_xy = (1.0, 3.0)
        n.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
        n.perimeter_goal = None
        n.perimeter_scan = False
        n.perimeter = SimpleNamespace(active=False)
        n.furniture_goal = None
        n.outline_goal = None
        n._priority_marker = None
        n.sweep_queue = []
        n.transit = None
        n.weak_holder = None
        n.follow_path_handoff = None
        n.arrival_component = None
        n.prog_cancelled = False
        n.step_left = 0.0
        n.need_scan = False
        n.force_scan = False
        n.face_goal = False
        n.marker_reacquire = False
        n.strike_limit = 0
        n.instant_aborts = 0
        n.fast_escape = False
        n.visited = []
        n.blocked = SimpleNamespace(add=MagicMock(), fail_region=MagicMock())
        n.stuck = SimpleNamespace(failed=MagicMock())
        n.trail = SimpleNamespace(points=[])
        n.surface_route = None
        n.compact_lookback_enabled = False
        n._compact_lookback_pending_nav = None
        n._compact_lookback_pending_turn = False
        n._compact_lookback_pending_turn_req = None
        n._compact_lookback_pending_nav_req = None
        n._robot_offline = lambda: False
        n._robot_spot_blocked = lambda *a, **k: False
        n._add_temp_goal_block = MagicMock()
        n._publish_blocked = MagicMock()
        n._surface_route_result = lambda *a, **k: None
        n._pop_compact_lookback_result = lambda *a, **k: None
        n._pose = lambda: (2.0, 3.0, 0.0)
        n.now = lambda: 39.0  # near action_timeout to verify BlockedZones does NOT treat as failure!
        n.event = MagicMock()
        n.cancel = MagicMock(side_effect=lambda: setattr(n, "cancel_requested", True))

        # 1) Grid with >= 6 unknown cells within 1.3 m of (4.0, 3.0) -> MUST NOT preempt
        grid_unk = np.zeros((120, 120), dtype=np.int8)
        grid_unk[60:64, 80:84] = -1  # 16 unknown cells at (4.0, 3.0)
        n.grid_info = lambda: (grid_unk, 0.05, (0.0, 0.0, 0.0))
        self.assertFalse(n._check_frontier_cleared_preempt())
        n.cancel.assert_not_called()

        # 2) Grid cleared to 3 unknown cells (< 6), dist=2.0 m (> 0.6 m) -> MUST NOT preempt if marker_pull active!
        grid_clr = np.zeros((120, 120), dtype=np.int8)
        grid_clr[60, 80:83] = -1  # 3 unknown cells
        n.grid_info = lambda: (grid_clr, 0.05, (0.0, 0.0, 0.0))
        n.pulls.active = (42, (4.0, 3.0))
        self.assertFalse(n._check_frontier_cleared_preempt())
        n.cancel.assert_not_called()
        n.pulls.active = None

        # 3) Plain explore, cleared to 3 unknown cells, dist=2.0 m -> MUST preempt!
        self.assertTrue(n._check_frontier_cleared_preempt())
        n.cancel.assert_called_once()
        self.assertIs(n._frontier_cleared_preempt_handle, handle)

        # 4) Result callback (status=5 CANCELED, near timeout): NO blocked zone, NO stuck.failed, NO scan!
        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=5, result=SimpleNamespace(error_code=None)))
        with patch.object(da.Autopilot, "result", side_effect=lambda f: setattr(n, "need_scan", True)):
            n.result(fut)
        self.assertFalse(n.need_scan, "preempted cleared frontier must NOT trigger arrival scan")
        n.blocked.add.assert_not_called()
        n.stuck.failed.assert_not_called()
        n._add_temp_goal_block.assert_not_called()
        self.assertEqual(len(n.visited), 1)
        self.assertIsNone(n._frontier_cleared_preempt_handle)

        # 5) Verifier Hold #4: racing ABORTED(6) after frontier_cleared_preempt MUST still record
        # blocked/stuck/rescan identically to a regular ABORTED(6), while clearing the pending handle!
        handle_abort = object()
        n.goal = handle_abort
        n.cancel_requested = False
        n.need_scan = False
        n.visited.clear()
        n.blocked.add.reset_mock()
        n.stuck.failed.reset_mock()
        n._add_temp_goal_block.reset_mock()
        n.cancel.reset_mock()
        self.assertTrue(n._check_frontier_cleared_preempt())
        self.assertIs(n._frontier_cleared_preempt_handle, handle_abort)
        fut_abort = SimpleNamespace(result=lambda: SimpleNamespace(status=6, result=SimpleNamespace(error_code=None)))
        with patch.object(da.Autopilot, "result", side_effect=lambda f: setattr(n, "need_scan", True)):
            n.result(fut_abort)
        self.assertIsNone(n._frontier_cleared_preempt_handle)
        n.blocked.add.assert_called_once()
        n.stuck.failed.assert_called_once()
        self.assertTrue(n.need_scan, "racing ABORTED(6) must keep rescan enabled like regular ABORTED(6)")
        self.assertEqual(len(n.visited), 0)


class TestCompactLookbackFreeNormalsAndPriority(unittest.TestCase):
    def test_thin_1px_desk_panel_emits_both_sides_with_free_boundary_normals(self):
        from compact_lookback import _extract_unread_compact_faces, find_compact_lookback

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((100, 100), dtype=np.int8)
        # 1-pixel vertical desk_panel at col 50, rows 44..56 (length 0.60 m, compact!)
        grid[44:56, 50] = 100
        leg_pts = np.array([[3.4, 2.5]], dtype=np.float64)

        # Legacy free_boundary_normals=False: symmetric free neighbors cancel normal -> 0 faces!
        cl_old = _extract_unread_compact_faces(
            grid, res, origin, leg_pts,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=False,
        )
        self.assertEqual(cl_old, [])

        # Enabled free_boundary_normals=True: BOTH +x (bin 0) and -x (bin 4) faces emitted!
        cl_new = _extract_unread_compact_faces(
            grid, res, origin, leg_pts,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True,
        )
        bins = {c["face_bin"] for c in cl_new}
        self.assertIn(0, bins)
        self.assertIn(4, bins)
        self.assertTrue(all(c["is_compact"] for c in cl_new))

        # find_compact_lookback proposes head-on view on the unread +x face
        prop = find_compact_lookback(
            grid, res, origin, (3.6, 2.5), 0.0, (3.6, 1.5),
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            allow_turn=False, allow_nav=True, min_face_cells=3,
            free_boundary_normals=True, prioritize_compact=True,
        )
        self.assertIsNotNone(prop)
        self.assertEqual(prop.mode, "head_on_view")
        self.assertIn(prop.face_bin, (0, 4))

    def test_prioritize_compact_prefers_compact_furniture_over_closer_wall_and_keeps_strict_tier(self):
        from compact_lookback import find_compact_lookback

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((160, 160), dtype=np.int8)
        # Long wall (span 6.0 m >> 2.2 m, so NOT in cm, ONLY in pm!) at row 20, cols 20..140
        # with a wall-attached bump at rows 20..24, cols 76..84 (x ~ 4.0, y ~ 1.1)
        grid[18:21, 20:140] = 100
        grid[21:25, 76:84] = 100
        # True compact furniture box (0.40 m x 0.40 m, IN cm!) at rows 68..76, cols 76..84 (x ~ 4.0, y ~ 3.6)
        grid[68:76, 76:84] = 100
        # Robot at (4.0, 2.2), closer to the wall protrusion (dist 1.1 m) than to the compact box (dist 1.4 m)
        robot = (4.0, 2.2)
        leg_start = (2.5, 2.2)

        # With prioritize_compact=True, compact box (y ~ 3.6) strictly beats closer wall protrusion (y ~ 1.1)!
        prop_cm = find_compact_lookback(
            grid, res, origin, robot, 0.0, leg_start,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            allow_turn=True, allow_nav=False, min_face_cells=3,
            free_boundary_normals=True, prioritize_compact=True,
        )
        self.assertIsNotNone(prop_cm)
        self.assertGreater(prop_cm.face_xy[1], 3.0, f"expected compact box (y~3.6), got wall at y={prop_cm.face_xy[1]:.2f}")

        # Same for head_on_view (allow_turn=False, allow_nav=True)
        prop_nav = find_compact_lookback(
            grid, res, origin, robot, 0.0, leg_start,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            allow_turn=False, allow_nav=True, min_face_cells=3,
            free_boundary_normals=True, prioritize_compact=True,
        )
        self.assertIsNotNone(prop_nav)
        self.assertGreater(prop_nav.face_xy[1], 3.0)

        # Global strict-first clearance invariant: if primary goal_mask_fn rejects ONLY y > 2.0 (compact box)
        # while accepting wall protrusion poses (y <= 2.0), strict Tier 1 MUST still beat fallback Tier 3!
        prop_strict = find_compact_lookback(
            grid, res, origin, robot, 0.0, leg_start,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            allow_turn=False, allow_nav=True, min_face_cells=3,
            goal_mask_fn=lambda pts: np.asarray(pts)[:, 1] <= 2.4,
            fallback_goal_mask_fn=lambda pts: np.ones(len(pts), dtype=bool),
            free_boundary_normals=True, prioritize_compact=True,
        )
        self.assertIsNotNone(prop_strict)
        self.assertLessEqual(prop_strict.xy[1], 2.4, "strict Tier 1 must never be overridden by fallback Tier 3")

    def test_m2_min_host_footprint_filters_tiny_legs_and_mullions_while_keeping_boxes_and_wall_protrusions(self):
        from compact_lookback import _extract_unread_compact_faces, find_compact_lookback

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((160, 160), dtype=np.int8)
        # 1) Tiny freestanding 0.10x0.10 m desk leg / window mullion (2x2 = 4 cells, span 0.10 m < 0.20 m) at (50, 78..80)
        grid[49:51, 78:80] = 100
        # 2) Real compact box (0.50x0.50 m = 10x10 cells, span 0.50 m >= 0.20 m) at rows 80..90, cols 75..85 (x~4.0, y~4.25)
        grid[80:90, 75:85] = 100
        leg_pts = np.array([[4.0, 3.0]], dtype=np.float64)

        # Legacy min_host_span_m=0.0, min_host_cells=3 admits the tiny 2x2 leg/mullion!
        cl_legacy = _extract_unread_compact_faces(
            grid, res, origin, leg_pts,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.0, min_host_cells=3,
        )
        # Guarded min_host_span_m=0.20, min_host_cells=6 excludes the tiny 2x2 leg/mullion from BOTH cm and pm!
        cl_guarded = _extract_unread_compact_faces(
            grid, res, origin, leg_pts,
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.20, min_host_cells=6,
        )
        self.assertTrue(len(cl_guarded) > 0)
        # Every guarded face must belong to the real box (y >= 3.8 m), NEVER the tiny leg at y ~ 2.5 m!
        for c in cl_guarded:
            self.assertGreater(c["face_xy"][1], 3.5, f"tiny leg/mullion leaked into M2: {c['face_xy']}")
        # And find_compact_lookback proposes the real compact box, NOT the closer tiny mullion!
        prop = find_compact_lookback(
            grid, res, origin, (4.0, 3.0), 0.0, (3.0, 3.0),
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            allow_turn=True, allow_nav=True, min_face_cells=3,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6,
        )
        self.assertIsNotNone(prop)
        self.assertGreater(prop.face_xy[1], 3.5)

        # Wall-attached protrusion (parent component = long wall, span >> 0.20 m) MUST still be preserved!
        grid_wp = np.zeros((160, 160), dtype=np.int8)
        grid_wp[18:21, 20:140] = 100
        grid_wp[21:27, 76:84] = 100
        cl_wp = _extract_unread_compact_faces(
            grid_wp, res, origin, np.array([[4.0, 2.2]], dtype=np.float64),
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.20, min_host_cells=6,
        )
        self.assertTrue(len(cl_wp) > 0, "wall-attached protrusion must remain preserved")

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_m2_nav_phase1_deferral_keeps_turn_in_place_active_and_caps_detour(self):
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.compact_lookback_enabled = True
        n.compact_lookback_turn_all_phases = True
        n.compact_lookback_only_last_marker = False
        n.compact_lookback_max_nav = 8
        n.compact_lookback_max_turns = 12
        n.compact_lookback_nav_after_s = 120.0
        n.compact_lookback_nav_after_confirmed = 1
        n._compact_lookback_nav_count = 0
        n._compact_lookback_turn_count = 0
        n.finished = False
        n.rec = None
        n.started = 100.0
        n.target_count = 3
        n.tracks = {}

        # Early Phase 1 (elapsed=40 s < 120 s, confirmed=0): turn_in_place stays ON, head_on_view nav deferred!
        n.now = lambda: 140.0
        self.assertTrue(n._compact_lookback_active(for_turn=True))
        self.assertFalse(n._compact_lookback_active(for_turn=False))

        # After confirmed >= 1 (even at elapsed=40 s): head_on_view nav unlocks!
        n.tracks = {114: {"confirmed": True}}
        self.assertTrue(n._compact_lookback_active(for_turn=False))

        # Or after elapsed >= 120 s (even with confirmed=0): head_on_view nav unlocks!
        n.tracks = {}
        n.now = lambda: 220.0
        self.assertTrue(n._compact_lookback_active(for_turn=False))

        # Legacy defaults (0.0, 0): active immediately at elapsed=10 s!
        n.compact_lookback_nav_after_s = 0.0
        n.compact_lookback_nav_after_confirmed = 0
        n.now = lambda: 110.0
        self.assertTrue(n._compact_lookback_active(for_turn=False))

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_m2_retire_failed_turn_blocks_immediate_duplicate_nav_and_respects_marker_priority(self):
        from compact_lookback import CompactLookbackProposal

        def make_node(retire_flag, cooldown_s=0.0, marker_priority=False):
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.compact_lookback_enabled = True
            n.compact_lookback_retire_failed_turn = retire_flag
            n.compact_lookback_turn_cooldown_s = cooldown_s
            n._compact_lookback_done = set()
            n._compact_lookback_failed = set()
            n._compact_lookback_turn_cooldown = {}
            n._compact_lookback_turn_count = 0
            n._compact_lookback_nav_req = None
            n._compact_lookback_turn_req = None
            n._compact_lookback_turn_goal = None
            n.compact_lookback_goal = None
            n._frontier_cleared_preempt_handle = None
            n.arrival_component = None
            n.step_left = 0.0
            n.finished = False
            n.rec = None
            n.started = 0.0
            n.limit = 600.0
            n.action_kind = "arrival_face"
            n.action_start = 356.5
            n.action_timeout = 7.5
            n.cancel_requested = True
            n.goal_xy = None
            n.goal_start_xy = None
            n.perimeter_goal = None
            n.perimeter_scan = False
            n.perimeter = SimpleNamespace(active=False)
            n.furniture_goal = None
            n.outline_goal = None
            n.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
            n.surface_route = None
            n.follow_path_handoff = None
            n.prog_cancelled = False
            n.fast_escape = False
            n.need_scan = False
            n.force_scan = False
            n.face_goal = False
            n.marker_reacquire = False
            n.strike_limit = 0
            n.sweep_queue = []
            n.instant_aborts = 0
            n.visited = []
            n.transit = None
            n.weak_holder = None
            n.batch = None
            n.scan_dwell = 0.5
            n.observe_until = 0.0
            n.visits = None
            n.blocked = SimpleNamespace(add=MagicMock(), fail_region=MagicMock())
            n.stuck = SimpleNamespace(failed=MagicMock())
            n.trail = SimpleNamespace(points=[])
            n._robot_offline = lambda: False
            n._robot_spot_blocked = lambda *a, **k: False
            n._surface_route_result = lambda *a, **k: None
            n._arrival_priority = lambda: marker_priority
            n._pose = lambda: (11.13, -0.82, 0.0)
            n._cur_t = 364.0
            n.now = lambda: n._cur_t
            n.event = MagicMock()
            prop = CompactLookbackProposal(
                mode="turn_in_place", xy=(11.13, -0.82), yaw=-1.55, turn_rad=2.9,
                face_xy=(10.74, -2.72), face_bin=3, done_key=(10.74, -2.72, 3),
                dist_m=1.94, detour_m=0.0, incidence_deg=40.3, unseen_cells=3,
            )
            handle = SimpleNamespace(cancel_goal_async=MagicMock())
            fut = SimpleNamespace(result=lambda: SimpleNamespace(status=5, result=SimpleNamespace(error_code=None)))
            n.goal = handle
            n.cancel_requested = False
            n._compact_lookback_turn_req = dict(prop=prop, handle=handle, res_future=fut, cancel_cause=None)
            n._compact_lookback_turn_goal = prop
            if marker_priority:
                n._mark_compact_lookback_turn_cancel("marker_priority")
            n.cancel()
            with patch.object(da.Autopilot, "result", lambda _self, f: None):
                n.result(fut)
            return n, prop.done_key

        # 1) Legacy (retire=False): cancelled/timed-out turn does NOT exclude done_key
        n_off, dk = make_node(False)
        self.assertNotIn(dk, n_off._compact_lookback_excluded_keys())

        # 2) retire=True, cooldown=0.0: cancelled/timed-out turn permanently retires done_key (prevents immediate dup nav!)
        n_on, dk = make_node(True, cooldown_s=0.0)
        self.assertIn(dk, n_on._compact_lookback_excluded_keys())

        # 3) retire=True, cooldown=60.0 s (ROS time): excludes for 60 s, then expires cleanly!
        n_cd, dk = make_node(True, cooldown_s=60.0)
        self.assertIn(dk, n_cd._compact_lookback_excluded_keys())
        n_cd._cur_t = 425.0
        self.assertNotIn(dk, n_cd._compact_lookback_excluded_keys())

        # 4) retire=True, interrupted by marker priority: MUST NOT retire face!
        n_mp, dk = make_node(True, cooldown_s=0.0, marker_priority=True)
        self.assertNotIn(dk, n_mp._compact_lookback_excluded_keys())

    def test_m2_diagonal_thin_panels_preserved_at_40_45_50_deg_while_legs_excluded(self):
        """combo-v11a.1 Fix 1: 8-connected tiny/compact masks preserve 1-cell diagonal panels at 40/45/50 deg."""
        from compact_lookback import _tiny_obstacle_mask, find_compact_lookback
        from local_views import _compact_obstacle_mask

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        cx, cy = 2.4, 2.4
        panel_len_m = 0.85

        def make_diagonal_panel_grid(angle_deg: float, with_leg: bool = True):
            grid = np.zeros((100, 100), dtype=np.int16)
            th = math.radians(angle_deg)
            dx, dy = math.cos(th), math.sin(th)
            # Rasterize a 1-cell-thick ~0.85 m diagonal panel centered at (cx, cy).
            for s in np.linspace(-panel_len_m / 2.0, panel_len_m / 2.0, 200):
                px = cx + s * dx
                py = cy + s * dy
                c = int(round(px / res))
                r = int(round(py / res))
                grid[r, c] = 100
            panel_mask = grid >= 65
            leg_mask = np.zeros_like(panel_mask)
            if with_leg:
                # Freestanding 2x2 (0.10 x 0.10 m) leg well separated from the panel.
                grid[20:22, 20:22] = 100
                leg_mask[20:22, 20:22] = True
            return grid, panel_mask, leg_mask

        for angle_deg in (10.0, 40.0, 45.0, 50.0):
            grid, panel_mask, leg_mask = make_diagonal_panel_grid(angle_deg, with_leg=True)
            tiny = _tiny_obstacle_mask(grid, res, min_span_m=0.20, min_cells=6)
            cm = _compact_obstacle_mask(
                grid, res, max_span_m=2.2, min_cells=6, dilate_cells=0, min_span_m=0.20, connectivity=8,
            )
            self.assertIsNotNone(cm, f"angle={angle_deg}: compact mask unexpectedly None")
            self.assertEqual(int(np.count_nonzero(tiny & panel_mask)), 0,
                             f"angle={angle_deg}: diagonal panel cells wrongly flagged tiny")
            self.assertEqual(int(np.count_nonzero(cm & panel_mask)), int(np.count_nonzero(panel_mask)),
                             f"angle={angle_deg}: diagonal panel missing from compact mask")
            # Desk leg MUST still be excluded from both cm and tiny!
            self.assertEqual(int(np.count_nonzero(tiny & leg_mask)), int(np.count_nonzero(leg_mask)),
                             f"angle={angle_deg}: freestanding leg not flagged tiny")
            self.assertEqual(int(np.count_nonzero(cm & leg_mask)), 0,
                             f"angle={angle_deg}: freestanding leg leaked into compact mask")

        # Non-M2 default _compact_obstacle_mask MUST remain 4-connected (exact parity with 9ee91d2 for
        # local_camera_views and global hub selection):
        diag_touch = np.zeros((40, 40), dtype=np.int16)
        # Two 2-cell blobs touching ONLY diagonally: under 4-conn both are < 3 cells -> None; under 8-conn 4 cells -> kept!
        diag_touch[15, 15:17] = 100
        diag_touch[16, 17:19] = 100
        self.assertIsNone(_compact_obstacle_mask(diag_touch, res, max_span_m=2.2, min_cells=3, dilate_cells=0))
        self.assertIsNotNone(
            _compact_obstacle_mask(diag_touch, res, max_span_m=2.2, min_cells=3, dilate_cells=0, connectivity=8)
        )

        # Explicit non-M2 parity test: local_camera_views(compact_bonus=1.6) and select_hubs_set_cover
        # on a map with diagonally touching obstacles must match strict 4-connected (9ee91d2) output bit-for-bit!
        from osp_tb4.core import VisibilityPlanner
        from local_views import local_camera_views
        from hub_sweep import select_hubs_set_cover

        pgrid = np.zeros((90, 90), dtype=np.int16)
        # Outer walls
        pgrid[0, :] = pgrid[-1, :] = pgrid[:, 0] = pgrid[:, -1] = 100
        # Real compact box (6x6) + diagonal 1-cell staircase that differs between 4-conn and 8-conn
        pgrid[25:31, 25:31] = 100
        for k in range(12):
            pgrid[45 + k, 45 + k] = 100
        cm_default = _compact_obstacle_mask(pgrid, res)
        cm_4conn = _compact_obstacle_mask(pgrid, res, connectivity=4)
        cm_8conn = _compact_obstacle_mask(pgrid, res, connectivity=8)
        self.assertTrue(np.array_equal(cm_default, cm_4conn))
        self.assertFalse(np.array_equal(cm_default, cm_8conn))
        vis = VisibilityPlanner()
        robot_p = (1.5, 1.5)
        views_default = local_camera_views(
            vis, pgrid, res, origin, robot_p, compact_bonus=1.6,
        )
        # Confirm local_camera_views uses the exact 4-conn mask (not 8-conn):
        self.assertGreater(len(views_default), 0)
        hubs_default = select_hubs_set_cover(
            views_default, vis, pgrid, res, origin,
            max_hubs=6, compact_mask=cm_default, compact_bonus=1.6,
        )
        hubs_4conn = select_hubs_set_cover(
            views_default, vis, pgrid, res, origin,
            max_hubs=6, compact_mask=cm_4conn, compact_bonus=1.6,
        )
        self.assertEqual(len(hubs_default), len(hubs_4conn))
        for h0, h1 in zip(hubs_default, hubs_4conn):
            self.assertTrue(np.allclose(h0["xy"], h1["xy"]))
            self.assertAlmostEqual(h0["weighted_gain"], h1["weighted_gain"], places=9)

        for angle_deg in (10.0, 40.0, 45.0, 50.0):
            # Sweep 36 robot poses on a 1.35 m ring facing away from the panel (matching Astra's 36-pose audit).
            panel_only_grid, _, _ = make_diagonal_panel_grid(angle_deg, with_leg=False)
            n_parent = 0
            n_filtered = 0
            for i in range(36):
                ang = 2.0 * math.pi * i / 36.0
                rx = cx + 1.35 * math.cos(ang)
                ry = cy + 1.35 * math.sin(ang)
                yaw_away = ang  # facing outward so turn_in_place must rotate toward panel
                p0 = find_compact_lookback(
                    panel_only_grid, res, origin, (rx, ry), yaw_away, (rx, ry),
                    allow_turn=True, allow_nav=False,
                    free_boundary_normals=True, prioritize_compact=True,
                    min_host_span_m=0.0, min_host_cells=3,
                )
                p1 = find_compact_lookback(
                    panel_only_grid, res, origin, (rx, ry), yaw_away, (rx, ry),
                    allow_turn=True, allow_nav=False,
                    free_boundary_normals=True, prioritize_compact=True,
                    min_host_span_m=0.20, min_host_cells=6,
                )
                if p0 is not None:
                    n_parent += 1
                if p1 is not None:
                    n_filtered += 1
            self.assertGreaterEqual(n_filtered, 15, f"angle={angle_deg}: lost turn proposals ({n_filtered}/{n_parent})")
            self.assertGreaterEqual(n_filtered, n_parent, f"angle={angle_deg}: filtered < parent ({n_filtered} < {n_parent})")

        # Freestanding small leg alone MUST still yield 0 M2 turn proposals.
        leg_only = np.zeros((100, 100), dtype=np.int16)
        leg_only[48:50, 48:50] = 100
        for i in range(12):
            ang = 2.0 * math.pi * i / 12.0
            rx = 2.45 + 1.2 * math.cos(ang)
            ry = 2.45 + 1.2 * math.sin(ang)
            p_leg = find_compact_lookback(
                leg_only, res, origin, (rx, ry), ang, (rx, ry),
                allow_turn=True, allow_nav=False,
                free_boundary_normals=True, prioritize_compact=True,
                min_host_span_m=0.20, min_host_cells=6,
            )
            self.assertIsNone(p_leg, "Freestanding 2x2 leg must not produce M2 proposals")

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_m2_turn_cancel_cause_race_all_cases(self):
        """combo-v11a.1 Fix 2: cancel cause is bound at cancel-request time, immune to pre-result marker races."""
        import demo_autopilot as da
        from compact_lookback import CompactLookbackProposal

        def run_case(cancel_mode: str, after_cancel: str, result_status: int = 5):
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.compact_lookback_enabled = True
            n.arrival_enabled = False
            n.compact_lookback_retire_failed_turn = True
            n.compact_lookback_turn_cooldown_s = 25.0
            n._compact_lookback_done = set()
            n._compact_lookback_failed = set()
            n._compact_lookback_turn_cooldown = {}
            n._compact_lookback_turn_count = 0
            n._compact_lookback_nav_req = None
            n._compact_lookback_turn_req = None
            n._compact_lookback_turn_goal = None
            n.compact_lookback_goal = None
            n._frontier_cleared_preempt_handle = None
            n.arrival_component = None
            n.step_left = 0.0
            n.finished = False
            n.rec = None
            n.started = 0.0
            n.limit = 600.0
            n.action_kind = "arrival_face"
            n.action_start = 299.0
            n.action_timeout = 7.5
            n.cancel_requested = False
            n.pending = False
            n.goal_xy = None
            n.goal_start_xy = None
            n.perimeter_goal = None
            n.perimeter_scan = False
            n.perimeter = SimpleNamespace(active=False)
            n.furniture_goal = None
            n.furniture_dwell = None
            n.outline_goal = None
            n.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
            n.surface_route = None
            n.follow_path_handoff = None
            n.prog_cancelled = False
            n.fast_escape = False
            n.need_scan = False
            n.force_scan = False
            n.face_goal = False
            n.marker_reacquire = False
            n.strike_limit = 0
            n.sweep_queue = []
            n.instant_aborts = 0
            n.visited = []
            n.transit = None
            n.weak_holder = None
            n.batch = None
            n.scan_dwell = 0.5
            n.observe_until = 0.0
            n.visits = None
            n.tiers = None
            n.structure_views_enabled = False
            n.pending_structures = []
            n.blocked = SimpleNamespace(add=MagicMock(), fail_region=MagicMock())
            n.stuck = SimpleNamespace(failed=MagicMock())
            n.trail = SimpleNamespace(points=[])
            n.tracks = {}
            n._robot_offline = lambda: False
            n._robot_spot_blocked = lambda *a, **k: False
            n._surface_route_result = lambda *a, **k: None
            n._check_goal_request = lambda: None
            n._start_perimeter = lambda: None
            n._update_speed_limit = lambda *a: None
            n._sync_visit_confirmed = lambda: None
            n._watch_dead_end = lambda: False
            n._check_frontier_cleared_preempt = lambda: False
            n._nav_unavailable = lambda: False
            n._release_confirmed_inspection = lambda: None
            n._pose = lambda: (11.13, -0.82, 0.0)
            n._cur_t = 300.0
            n.now = lambda: n._cur_t
            n.event = MagicMock()
            n.robot_offline_since = None
            n.hang_after = 0.0
            n.origin_checked = True
            n.abeam_glance = False
            n.perimeter_guard_hold = False
            n.target_count = 3
            n.mac_view_goal = None
            n.idle_escapes = 0
            n.arrival_budget = 3.0
            n._perimeter_focus_ready = lambda _now: False

            prop = CompactLookbackProposal(
                mode="turn_in_place", xy=(11.13, -0.82), yaw=-1.55, turn_rad=2.9,
                face_xy=(10.74, -2.72), face_bin=3, done_key=(10.74, -2.72, 3),
                dist_m=1.94, detour_m=0.0, incidence_deg=40.3, unseen_cells=3,
            )
            handle = SimpleNamespace(cancel_goal_async=MagicMock())
            fut = SimpleNamespace(
                result=lambda: SimpleNamespace(status=result_status, result=SimpleNamespace(error_code=None))
            )
            n.goal = handle
            n._compact_lookback_turn_req = dict(prop=prop, handle=handle, res_future=fut, cancel_cause=None)
            n._compact_lookback_turn_goal = prop

            if cancel_mode == "marker_tick":
                # Fresh unconfirmed marker present when real tick() runs!
                n.tracks[42] = {"confirmed": False, "stamps": [300.0]}
                with patch.object(da.Autopilot, "tick", lambda _self: None):
                    n.tick()
                self.assertTrue(n.cancel_requested)
                handle.cancel_goal_async.assert_called_once()
            elif cancel_mode == "forced_scan_tick":
                # 0 marker tracks, ONLY force_scan=True triggers _arrival_priority() during real tick()!
                n.force_scan = True
                with patch.object(da.Autopilot, "tick", lambda _self: None):
                    n.tick()
                self.assertTrue(n.cancel_requested)
                handle.cancel_goal_async.assert_called_once()
            elif cancel_mode == "ordinary":
                # No marker when ordinary cancel (e.g. spin timeout) runs!
                n.cancel()
                self.assertTrue(n.cancel_requested)
                handle.cancel_goal_async.assert_called_once()
            elif cancel_mode == "none":
                pass

            # Simulate race condition occurring AFTER cancel request, BEFORE result() arrives!
            if after_cancel == "confirmed":
                n._cur_t = 301.1
                n.tracks[42]["confirmed"] = True  # _arrival_priority() flips False!
            elif after_cancel == "aged":
                n._cur_t = 304.0  # > 2.0 s elapsed -> _arrival_priority() flips False!
            elif after_cancel == "fresh_new_marker":
                n._cur_t = 301.1
                n.tracks[99] = {"confirmed": False, "stamps": [301.0]}  # _arrival_priority() flips True!
            elif after_cancel == "clear_force_scan":
                n._cur_t = 301.1
                n.force_scan = False
            else:
                n._cur_t = 301.1

            with patch.object(da.Autopilot, "result", lambda _self, f: None):
                n.result(fut)
            return n, prop.done_key

        # Row 1: marker_tick + marker still fresh at result -> NOT excluded
        n1, dk = run_case("marker_tick", "none", result_status=5)
        self.assertNotIn(dk, n1._compact_lookback_excluded_keys())

        # Row 2 (RACE A1): marker_tick + marker confirmed BEFORE result -> MUST NOT exclude!
        n2, dk = run_case("marker_tick", "confirmed", result_status=5)
        self.assertFalse(n2._arrival_priority())
        self.assertNotIn(dk, n2._compact_lookback_excluded_keys())

        # Row 3 (RACE A2): marker_tick + marker aged > 2 s BEFORE result -> MUST NOT exclude!
        n3, dk = run_case("marker_tick", "aged", result_status=5)
        self.assertFalse(n3._arrival_priority())
        self.assertNotIn(dk, n3._compact_lookback_excluded_keys())

        # Row 4: ordinary cancel + no marker -> excluded for 25.0 ROS s, expires at 326.1 s!
        n4, dk = run_case("ordinary", "none", result_status=5)
        self.assertIn(dk, n4._compact_lookback_excluded_keys())
        self.assertAlmostEqual(n4._compact_lookback_turn_cooldown[dk], 326.1, places=2)
        n4._cur_t = 326.1
        self.assertNotIn(dk, n4._compact_lookback_excluded_keys())

        # Row 5 (RACE B): ordinary cancel + NEW fresh marker arrives BEFORE result -> MUST STILL exclude 25.0 s!
        n5, dk = run_case("ordinary", "fresh_new_marker", result_status=5)
        self.assertTrue(n5._arrival_priority())
        self.assertIn(dk, n5._compact_lookback_excluded_keys())
        self.assertAlmostEqual(n5._compact_lookback_turn_cooldown[dk], 326.1, places=2)
        n5._cur_t = 326.1
        self.assertNotIn(dk, n5._compact_lookback_excluded_keys())

        # Row 6 (v11a.2 RESIDUAL #2): force_scan=True with 0 marker tracks, cleared before result -> MUST exclude 25.0 s!
        n_fs, dk = run_case("forced_scan_tick", "clear_force_scan", result_status=5)
        self.assertFalse(n_fs._arrival_priority())
        self.assertIn(dk, n_fs._compact_lookback_excluded_keys())
        self.assertAlmostEqual(n_fs._compact_lookback_turn_cooldown[dk], 326.1, places=2)
        n_fs._cur_t = 326.1
        self.assertNotIn(dk, n_fs._compact_lookback_excluded_keys())

        # Row 7: non-cancelled abort (status=6) -> permanent _compact_lookback_failed!
        n6, dk = run_case("none", "none", result_status=6)
        self.assertIn(dk, n6._compact_lookback_failed)
        self.assertIn(dk, n6._compact_lookback_excluded_keys())

        # Row 8: success (status=4) -> _compact_lookback_done & turn_count == 1!
        n7, dk = run_case("none", "none", result_status=4)
        self.assertIn(dk, n7._compact_lookback_done)
        self.assertEqual(n7._compact_lookback_turn_count, 1)


class TestV11a3FrontierPreFilterAndStreakRollback(unittest.TestCase):
    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_prefilter_drops_already_cleared_frontiers_and_cascades_tiers(self):
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.frontier_cleared_preempt = True
        n.frontier_cleared_prefilter = True
        n.frontier_cleared_radius_m = 1.3
        n.frontier_cleared_max_unknown = 6
        n.frontier_cleared_min_dist_m = 0.6
        n.surface_route = None
        n.perimeter = None
        n.perimeter_choice = None
        n._marker_pull = lambda *a, **k: None
        n._active_temp_zones = lambda now: []
        n._end_filter_weights_fn = lambda *a, **k: None
        n._restricting = lambda: False
        n._allowed = None
        n.visits = None
        n.frontier_split_span = 0.0
        n.min_frontier_cells = 3
        n.frontier_goal_clearance = 0.35
        n.goal_clearance_quantization_pad = True
        n.frontier_goal_mask_clearance = True
        n.scan_clearance = 0.41
        n.virtual_clearance = 0.44
        n._goal_mask_fn = lambda *a, **k: (lambda pts: np.ones(len(pts), dtype=bool))
        n.raised = None
        n.map_version = 1
        n.blocked = SimpleNamespace(zones=[])
        n.frontier_through_passage_allow = False
        n.clearance_relaxed = 0
        n._active_end_filter = lambda: None
        n.end_filter = None
        n._prefer_interior = lambda pts: pts
        n.compact_lookback_enabled = False
        n.batch = None
        n.furniture_ends = None
        n.face_coverage = False
        n.now = lambda: 120.0
        seen_points_by_views = []
        n._frontier_views = lambda grid, res, origin, robot, visited, pts: (
            seen_points_by_views.append(list(pts)) or list(pts)
        )

        # Grid 140x140 @ 0.05 m (7.0 x 7.0 m), robot at (1.0, 3.0)
        grid = np.zeros((140, 140), dtype=np.int8)
        # Ghost frontier at (4.0, 3.0): only 3 unknown cells (< 6) within 1.3 m, dist=3.0 m (> 0.6 m)
        grid[60, 80:83] = -1
        # Real frontier at (4.0, 5.5): 16 unknown cells (>= 6) within 1.3 m, dist=3.9 m (> 0.6 m)
        grid[110:114, 80:84] = -1
        # Close frontier at (1.3, 3.0): 2 unknown cells (< 6), dist=0.3 m (<= 0.6 m -> NOT C4 preemptable)
        grid[60, 26:28] = -1
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        robot = np.array([1.0, 3.0])
        p_ghost = np.array([4.0, 3.0])
        p_real = np.array([4.0, 5.5])
        p_close = np.array([1.3, 3.0])

        # 1) Direct filter: drops ghost, keeps real and close (exact C4 parity)
        kept = n._filter_cleared_frontiers([p_ghost, p_real, p_close], grid, res, origin, robot)
        self.assertEqual(len(kept), 2)
        self.assertTrue(np.allclose(kept[0], p_real))
        self.assertTrue(np.allclose(kept[1], p_close))

        # 2) Flag OFF (either frontier_cleared_preempt=False OR frontier_cleared_prefilter=False) -> exact no-op parity!
        n.frontier_cleared_prefilter = False
        kept_pf_off = n._filter_cleared_frontiers([p_ghost, p_real], grid, res, origin, robot)
        self.assertEqual(len(kept_pf_off), 2)
        self.assertTrue(np.allclose(kept_pf_off[0], p_ghost))
        n.frontier_cleared_prefilter = True
        n.frontier_cleared_preempt = False
        kept_off = n._filter_cleared_frontiers([p_ghost, p_real], grid, res, origin, robot)
        self.assertEqual(len(kept_off), 2)
        self.assertTrue(np.allclose(kept_off[0], p_ghost))
        n.frontier_cleared_preempt = True

        # 3) Tier cascade in _frontier_then_local: Pass 1 only has ghost -> drops it and cascades to Pass 2!
        tier_outputs = [[p_ghost], [p_real], []]
        idx = [0]

        def fake_fgo(*args, **kwargs):
            out = tier_outputs[idx[0]]
            idx[0] += 1
            return out

        with patch.object(da, "frontier_goals_outside", side_effect=fake_fgo):
            out = n._frontier_then_local(grid, res, origin, robot, [])
        self.assertEqual(idx[0], 2, "must cascade from all-cleared Pass 1 to Pass 2")
        self.assertEqual(n.clearance_relaxed, 1)
        self.assertEqual(len(out), 1)
        self.assertTrue(np.allclose(out[0], p_real))

        # 4) All 3 tiers only have ghosts -> passes [] to _frontier_views (Phase 2) without inflating clearance_relaxed!
        n.clearance_relaxed = 0
        seen_points_by_views.clear()
        with patch.object(da, "frontier_goals_outside", return_value=[p_ghost]):
            out_empty = n._frontier_then_local(grid, res, origin, robot, [])
        self.assertEqual(out_empty, [])
        self.assertEqual(seen_points_by_views[-1], [])
        self.assertEqual(n.clearance_relaxed, 0, "all-cleared Pass 2/3 must not increment clearance_relaxed")

        # 5) Fix A1 cluster-level pre-argmax test (Astra hold probe):
        #    In ONE single frontier component, the closest/highest-scoring representative cell has < 6 unknown cells
        #    within 1.3 m (cleared), while the adjacent cell 0.050 m (1 cell) away in the SAME cluster has >= 6 unknown!
        #    Cluster-level pre-argmax filtering MUST select the 0.050 m-adjacent eligible cell instead of returning []!
        g_adj = np.zeros((160, 160), dtype=np.int8)
        # Put a small 4-cell unknown strip at col 60 (rows 78..81) AND a 6-cell unknown strip at col 86 (rows 77..82).
        # Distance between col 59 (x=2.975) and col 86 (x=4.325) is 1.35 m (> 1.30 m -> ONLY 4 unknown in radius 1.3 m!).
        # Distance between col 60 (x=3.025, 0.050 m east!) and col 86 (x=4.325) is 1.30 m -> 4 + 6 = 10 unknown >= 6!
        # Both cells belong to the SAME single frontier component around the unknown strip at col 60!
        g_adj[78:82, 60] = -1
        g_adj[77:83, 86] = -1
        robot_adj = np.array([1.0, 4.0])
        n.frontier_goal_mask_clearance = False
        n.frontier_goal_clearance = 0.0
        n.goal_clearance_quantization_pad = False
        n.frontier_cleared_preempt = True
        n.frontier_cleared_prefilter = True
        out_adj = n._frontier_then_local(g_adj, res, origin, robot_adj, [])
        self.assertGreaterEqual(len(out_adj), 1, "eligible cell 0.050 m next to cleared representative MUST be kept!")
        for pt in out_adj:
            cleared_flag, _, unk_c, _ = n._frontier_cleared_info(g_adj, res, origin, robot_adj, pt)
            self.assertFalse(cleared_flag, f"selected cluster alternative {pt} must not meet C4 cleared condition (unk={unk_c})")

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_frontier_streak_rollback_on_zero_progress_preempt_cancel_and_reject(self):
        class FakeFuture:
            def __init__(self, value=None, exc=None):
                self._value = value
                self._exc = exc
                self._done = True

            def done(self):
                return self._done

            def result(self):
                if self._exc is not None:
                    raise self._exc
                return self._value

        class FakeHandle:
            def __init__(self, accepted=True, res_fut=None):
                self.accepted = accepted
                self._res_fut = res_fut or FakeFuture(SimpleNamespace(status=5, result=SimpleNamespace(error_code=None)))
                self.cancelled = False

            def get_result_async(self):
                return self._res_fut

            def cancel_goal_async(self):
                self.cancelled = True

        def make_node():
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.fast_escape = False
            n._allowed = lambda xy: (True,)
            n.blocked = SimpleNamespace(blocks=lambda xy: False, add=MagicMock(), fail_region=MagicMock())
            n.stuck = SimpleNamespace(failed=MagicMock())
            n.trail = SimpleNamespace(points=[])
            n.tiers = None
            n.surface_route = None
            n.perimeter_choice = None
            n.perimeter_goal = None
            n.perimeter_scan = False
            n.perimeter = SimpleNamespace(active=False)
            n.compact_lookback_choice = None
            n.compact_lookback_enabled = False
            n._compact_lookback_nav_req = None
            n._compact_lookback_turn_req = None
            n._pop_compact_lookback_result = lambda *a, **k: None
            n.pull_choice = None
            n.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
            n.furniture_choice = None
            n.furniture_goal = None
            n.outline_goal = None
            n._priority_marker = None
            n.local_choice = None
            n.global_choice = None
            n.local_streak = 0
            n.frontier_streak = 0
            n._frontier_streak_req = None
            n._weave_continuation = False
            n._frontier_cleared_preempt_handle = None
            n.frontier_cleared_preempt = True
            n.frontier_cleared_prefilter = True
            n.frontier_streak_rollback = True
            n.frontier_cleared_radius_m = 1.3
            n.frontier_cleared_max_unknown = 6
            n.frontier_cleared_min_dist_m = 0.6
            n.sweep_queue = []
            n.face_coverage = False
            n._face_choices = {}
            n.face_views = False
            n.face_goal = False
            n.scan_policy = "none"
            n.weave = False
            n.near_sector = None
            n.plan = {}
            n._publish_plan = lambda: None
            n.transit = None
            n.transit_tree = ""
            n.weak_holder = None
            n.follow_path_handoff = None
            n.arrival_component = None
            n.prog_cancelled = False
            n.step_left = 0.0
            n.need_scan = False
            n.force_scan = False
            n.marker_reacquire = False
            n.strike_limit = 0
            n.instant_aborts = 0
            n.visited = []
            n.finished = False
            n.rec = None
            n.started = 0.0
            n.limit = 600.0
            n.map_msg = object()
            n.action_kind = None
            n.action_start = 100.0
            n.action_timeout = 30.0
            n.goal = None
            n.pending = False
            n.cancel_requested = False
            n._req_future = None
            n._req_wall = 0.0
            n._req_kind = None
            n._abandoned = set()
            n.goal_response_timeout = 5.0
            n.goals_rejected = 0
            n.goals_lost = 0
            n.late_cancelled = 0
            n.observe_until = 0.0
            n._cur_t = 100.0
            n._cur_pose = (1.0, 3.0, 0.0)
            n._pose_raises = False
            n.now = lambda: n._cur_t
            n._pose = lambda: (_ for _ in ()).throw(da.TransformException("no tf")) if n._pose_raises else n._cur_pose
            n.event = MagicMock()
            n.cancel = MagicMock(side_effect=lambda: setattr(n, "cancel_requested", True))
            n._robot_offline = lambda: False
            n._robot_spot_blocked = lambda *a, **k: False
            n._add_temp_goal_block = MagicMock()
            n._publish_blocked = MagicMock()
            n._surface_route_result = lambda *a, **k: None
            n._reset_idle_evidence = lambda: None
            n._strike_at = None
            n.guard_radial = 0.0
            return n

        def dispatch_and_accept(n, goal_xy=(4.0, 3.0), status=5):
            res_fut = FakeFuture(SimpleNamespace(status=status, result=SimpleNamespace(error_code=None)))
            handle = FakeHandle(accepted=True, res_fut=res_fut)
            req_fut = FakeFuture(handle)

            def fake_super_nav(self_n, xy, yaw, kind, **kw):
                self_n.action_kind = kind
                self_n.action_start = self_n.now()
                self_n.pending = True
                self_n.cancel_requested = False
                self_n._req_future = req_fut
                self_n._req_kind = kind

            def fake_super_accepted(self_n, fut):
                h = fut.result()
                self_n.pending = False
                if h is not None and h.accepted:
                    self_n.goal = h
                    h.get_result_async()

            with patch.object(da.Autopilot, "navigate", fake_super_nav):
                n.navigate(goal_xy, 0.0, "explore")
            with patch.object(da.Autopilot, "accepted", fake_super_accepted):
                n.accepted(req_fut)
            return req_fut, handle, res_fut

        # Case A: C4 frontier_cleared_preempt at 0.1 s with 0.02 m movement -> streak rolls back 1 -> 0!
        n = make_node()
        _, handle, res_fut = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        n._frontier_cleared_preempt_handle = handle
        n.cancel_requested = True
        n._cur_t = 100.13
        n._cur_pose = (1.02, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 0, "0.13 s C4 preempt with no progress must roll back frontier_streak")
        self.assertIsNone(n._frontier_streak_req)

        # Case B: Ordinary / marker-priority cancel at 0.2 s with 0.10 m movement -> streak rolls back 1 -> 0!
        n = make_node()
        _, handle, res_fut = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        n.cancel_requested = True
        n._cur_t = 100.2
        n._cur_pose = (1.10, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 0, "zero-progress cancel must roll back frontier_streak")

        # Case C: TF unavailable on fast (0.13 s < 2.0 s) cancel -> falls back to elapsed < 2.0 and rolls back 1 -> 0!
        n = make_node()
        _, handle, res_fut = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        n.cancel_requested = True
        n._cur_t = 100.13
        n._pose_raises = True
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 0, "TF-unavailable fast cancel (< 2 s) must roll back frontier_streak")

        # Case D: C4 preempt AFTER genuine progress (moved 0.85 m >= 0.5 m) -> streak MUST remain 1!
        n = make_node()
        _, handle, res_fut = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        n._frontier_cleared_preempt_handle = handle
        n.cancel_requested = True
        n._cur_t = 104.0
        n._cur_pose = (1.85, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 1, "preempt after >= 0.5 m progress must keep frontier_streak")

        # Case E: Succeeded explore (status=4), even if moved < 0.5 m -> streak MUST remain 1!
        n = make_node()
        _, handle, res_fut = dispatch_and_accept(n, status=4)
        self.assertEqual(n.frontier_streak, 1)
        n._cur_t = 100.5
        n._cur_pose = (1.10, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 1, "succeeded explore must keep frontier_streak")

        # Case F: Uncancelled abort (status=6, cancel_requested=False) -> streak MUST remain 1!
        n = make_node()
        _, handle, res_fut = dispatch_and_accept(n, status=6)
        self.assertEqual(n.frontier_streak, 1)
        n._cur_t = 101.0
        n._cur_pose = (1.02, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 1, "non-cancelled abort must keep frontier_streak")

        # Case G: Rejected, abandoned, and response_lost frontier requests -> roll back 1 -> 0!
        # G1: rejected
        n = make_node()
        rej_fut = FakeFuture(FakeHandle(accepted=False))
        def fake_nav_rej(self_n, xy, yaw, kind, **kw):
            self_n.action_kind = kind; self_n.pending = True; self_n._req_future = rej_fut
        with patch.object(da.Autopilot, "navigate", fake_nav_rej):
            n.navigate((4.0, 3.0), 0.0, "explore")
        self.assertEqual(n.frontier_streak, 1)
        with patch.object(da.Autopilot, "accepted", lambda _s, f: setattr(n, "pending", False)):
            n.accepted(rej_fut)
        self.assertEqual(n.frontier_streak, 0, "rejected explore must roll back frontier_streak")

        # G2: goal_response_lost timeout -> rolls back once, late abandoned accepted() must NOT double-rollback!
        n = make_node()
        lost_fut = FakeFuture(FakeHandle(accepted=True))
        lost_fut._done = False
        def fake_nav_lost(self_n, xy, yaw, kind, **kw):
            self_n.action_kind = kind; self_n.pending = True; self_n._req_future = lost_fut
            self_n._req_wall = 0.0; self_n._req_kind = kind
        n.frontier_streak = 2
        with patch.object(da.Autopilot, "navigate", fake_nav_lost):
            n.navigate((4.0, 3.0), 0.0, "explore")
        self.assertEqual(n.frontier_streak, 3)
        self.assertTrue(n._check_goal_request())
        self.assertEqual(n.frontier_streak, 2, "response_lost explore must roll back frontier_streak")
        lost_fut._done = True
        n.accepted(lost_fut)
        self.assertEqual(n.frontier_streak, 2, "late abandoned accepted() must not double-decrement frontier_streak")

        # Case H: Stale/mismatched result future must NOT roll back a newer active explore's frontier_streak!
        n = make_node()
        _, handle_new, res_fut_new = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        stale_fut = FakeFuture(SimpleNamespace(status=5, result=SimpleNamespace(error_code=None)))
        n.cancel_requested = True
        n._cur_t = 100.1
        with patch.object(da.Autopilot, "result", lambda _self, f: None):
            n.result(stale_fut)
        self.assertEqual(n.frontier_streak, 1, "mismatched result future must not roll back active explore streak")
        self.assertIsNotNone(n._frontier_streak_req)

        # Case K (Astra hold probe): stale result callback arriving WHILE next streak request is PENDING
        # (handle=None, res_future=None, self.goal=None) MUST NOT consume the next streak request!
        n = make_node()
        req1, h1, rf1 = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        # Dispatch Request #2 BEFORE Request #1's stale result(rf1) fires -> Request #2 is still PENDING!
        rf2 = FakeFuture(SimpleNamespace(status=5, result=SimpleNamespace(error_code=None)))
        h2 = FakeHandle(accepted=True, res_fut=rf2)
        req2 = FakeFuture(h2)
        n.goal = None

        def fake_nav_req2(self_n, xy, yaw, kind, **kw):
            self_n.action_kind = kind
            self_n.action_start = self_n.now()
            self_n.pending = True
            self_n.goal = None
            self_n.cancel_requested = False
            self_n._req_future = req2
            self_n._req_kind = kind

        with patch.object(da.Autopilot, "navigate", fake_nav_req2):
            n.navigate((5.0, 3.0), 0.0, "explore")
        self.assertEqual(n.frontier_streak, 2)
        seq2 = n._frontier_streak_req["seq"]
        # Stale callback result(rf1) arrives while Request #2 is PENDING (self.goal is None)!
        n.cancel_requested = True
        n._cur_t = 100.1
        n._cur_pose = (1.01, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: None):
            n.result(rf1)
        self.assertEqual(n.frontier_streak, 2, "stale callback MUST NOT decrement pending Request #2's streak")
        self.assertIsNotNone(n._frontier_streak_req, "stale callback MUST NOT consume pending Request #2's req")
        self.assertEqual(n._frontier_streak_req["seq"], seq2)
        # Now accept Request #2 and deliver its own zero-progress preempt result(rf2) -> rolls back 2 -> 1!
        def fake_acc_req2(self_n, fut):
            h = fut.result()
            self_n.pending = False
            self_n.goal = h
            h.get_result_async()

        with patch.object(da.Autopilot, "accepted", fake_acc_req2):
            n.accepted(req2)
        n.cancel_requested = True
        n._cur_t = 100.2
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(rf2)
        self.assertEqual(n.frontier_streak, 1, "Request #2's own zero-progress result must roll back 2 -> 1")
        self.assertIsNone(n._frontier_streak_req)
        # Another late stale result(rf1) when _frontier_streak_req is None MUST NOT double-rollback!
        n.cancel_requested = True
        with patch.object(da.Autopilot, "result", lambda _self, f: None):
            n.result(rf1)
        self.assertEqual(n.frontier_streak, 1, "stale callback with no active req must never double-rollback")

        # Case I: Weave continuation leg 1 cancelled at 0.1 m must NOT roll back leg 0's frontier_streak!
        n = make_node()
        n.frontier_streak = 1
        n.action_kind = "explore"
        n.goal = object()
        n.goal_start_xy = (1.0, 3.0)
        n.goal_xy = (4.0, 3.0)
        n._weave_continuation = True
        n.cancel_requested = True
        n._cur_t = 100.1
        n._cur_pose = (1.02, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(FakeFuture(SimpleNamespace(status=5, result=SimpleNamespace(error_code=None))))
        self.assertEqual(n.frontier_streak, 1, "weave continuation cancel must not undo leg 0 frontier_streak")
        self.assertFalse(n._weave_continuation)

        # Case J: Rollback never goes negative, and after a 0.13 s preempt rolls streak 1 -> 0,
        # D2 late_interleave (min_streak=1) does NOT trigger a global hub while real frontiers remain!
        n = make_node()
        n._rollback_frontier_streak()
        self.assertEqual(n.frontier_streak, 0)
        _, handle, res_fut = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        n._frontier_cleared_preempt_handle = handle
        n.cancel_requested = True
        n._cur_t = 100.13
        n._cur_pose = (1.01, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 0)
        # Verify _frontier_views does NOT fire D2 global hub when frontier_streak=0 and a real frontier exists!
        n.visits = None
        n.visibility = SimpleNamespace(seen=set())
        n.global_cooldown_s = 0.0
        n.global_late_cooldown_s = 18.0
        n.global_defer_while_frontiers = True
        n.global_late_after_s = 90.0
        n.global_view_late_interleave = True
        n.global_view_late_interleave_min_streak = 1
        n.global_view_late_interleave_cooldown_s = 18.0
        n.global_view_far_frontier_joint_m = 0.0
        n.global_view_tsp = False
        n.global_every = 3
        n.global_after = 90.0
        n.global_min_gain = 10
        n.local_radius = 0.0
        n.local_max_streak = 3
        n.tracks = {}
        n.target_count = 3
        n._last_global_t = 80.0
        n._cur_t = 120.0
        n._is_tail_search = lambda elapsed: False
        n.measured = lambda name, fn: fn()
        n._rank_frontier_tsp = lambda *a, **k: None
        grid_ok = np.zeros((100, 100), dtype=np.int8)
        p_real = np.array([3.5, 3.0])
        res_pts = n._frontier_views(grid_ok, 0.05, (0.0, 0.0, 0.0), np.array([1.0, 3.0]), [], [p_real])
        self.assertIsNone(n.global_choice, "D2 late_interleave must NOT fire global hub when streak rolled back to 0")
        self.assertEqual(len(res_pts), 1)
        self.assertTrue(np.allclose(res_pts[0], p_real))

        # Case K: frontier_streak_rollback=False -> exact parent parity (no rollback!)
        n = make_node()
        n.frontier_streak_rollback = False
        _, handle, res_fut = dispatch_and_accept(n, status=5)
        self.assertEqual(n.frontier_streak, 1)
        n._frontier_cleared_preempt_handle = handle
        n.cancel_requested = True
        n._cur_t = 100.13
        n._cur_pose = (1.01, 3.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _self, f: setattr(n, "goal", None)):
            n.result(res_fut)
        self.assertEqual(n.frontier_streak, 1, "rollback must be no-op when frontier_streak_rollback=False")


class TestV11a3FullFixStack(unittest.TestCase):
    def test_c4n_wall_adjacent_box_keeps_compact_cells_and_diagonal_panel_survives(self):
        """Fix C4N: 4-conn compact host extraction preserves wall-adjacent boxes; 8-conn tiny test keeps diagonal panels."""
        from compact_lookback import _extract_unread_compact_faces, _tiny_obstacle_mask, find_compact_lookback

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((100, 100), dtype=np.int8)
        # Long north wall across rows 80..81 (span 5.0 m > 2.2 m)
        grid[80:82, 0:100] = 100
        # Wall-adjacent box bx_box_1 (6x4 = 24 cells) touching north_wall ONLY diagonally via (79, 40) <-> (80, 39)
        grid[74:80, 40:44] = 100
        grid[80:82, 40:44] = 0  # break 4-conn flush contact so touch is strictly diagonal at (79,40)-(80,39)/(80,44)!
        leg_pts = np.array([[2.20, 3.20]], dtype=np.float64)

        # v11a.2 bug (compact_host_conn4=False): 8-conn merges box into north_wall -> is_compact=False!
        cl_8 = _extract_unread_compact_faces(
            grid, res, origin, leg_pts,
            seen_face=None, view_exhausted=None, seen_cells=None,
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.20, min_host_cells=6,
            compact_host_conn4=False,
        )
        box_cl_8 = [c for c in cl_8 if 1.9 <= c["face_xy"][0] <= 2.3 and 3.6 <= c["face_xy"][1] <= 4.05]
        self.assertTrue(all(not c["is_compact"] for c in box_cl_8), "8-conn merges wall-adjacent box into wall")

        # Fix C4N (compact_host_conn4=True): 4-conn keeps bx_box_1's 24 compact cells intact -> is_compact=True!
        cl_4 = _extract_unread_compact_faces(
            grid, res, origin, leg_pts,
            seen_face=None, view_exhausted=None, seen_cells=None,
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.20, min_host_cells=6,
            compact_host_conn4=True,
        )
        box_cl_4 = [c for c in cl_4 if 1.9 <= c["face_xy"][0] <= 2.3 and 3.6 <= c["face_xy"][1] <= 4.05]
        self.assertTrue(any(c["is_compact"] for c in box_cl_4), "Fix C4N must preserve compact flag on wall-adjacent box")

        # Verify 1-cell diagonal panels at 40/45/50 deg still survive _tiny_obstacle_mask and match 8-conn M2 proposals!
        for ang_deg in (40.0, 45.0, 50.0):
            dg = np.zeros((100, 100), dtype=np.int8)
            rad = math.radians(ang_deg)
            for t in np.linspace(-0.42, 0.42, 60):
                cc = int(math.floor((2.5 + t * math.cos(rad)) / res))
                rr = int(math.floor((2.5 + t * math.sin(rad)) / res))
                dg[rr, cc] = 100
            tiny = _tiny_obstacle_mask(dg, res, min_span_m=0.20, min_cells=6)
            self.assertEqual(int(np.count_nonzero(tiny)), 0, f"diagonal panel at {ang_deg} deg wrongly flagged tiny")
            hits_c4n = 0
            hits_8 = 0
            for i in range(36):
                a = 2.0 * math.pi * i / 36.0
                rx, ry = 2.5 + 1.35 * math.cos(a), 2.5 + 1.35 * math.sin(a)
                if find_compact_lookback(
                    dg, res, origin, (rx, ry), a, (rx, ry),
                    allow_turn=True, allow_nav=False,
                    free_boundary_normals=True, prioritize_compact=True,
                    min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
                ) is not None:
                    hits_c4n += 1
                if find_compact_lookback(
                    dg, res, origin, (rx, ry), a, (rx, ry),
                    allow_turn=True, allow_nav=False,
                    free_boundary_normals=True, prioritize_compact=True,
                    min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=False,
                ) is not None:
                    hits_8 += 1
            self.assertGreaterEqual(hits_c4n, 18, f"Fix C4N lost M2 turn proposals on {ang_deg} deg diagonal panel")
            self.assertEqual(hits_c4n, hits_8, f"Fix C4N must match 8-conn turn proposal count at {ang_deg} deg")

    def test_fix_b_suppresses_confirmed_host_footprint_not_adjacent_host_or_wall(self):
        """Fix B: suppress M2 on confirmed marker's connected host footprint, preserving nearby hosts & walls."""
        from compact_lookback import _confirmed_host_mask, find_compact_lookback

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((120, 120), dtype=np.int8)
        # Host A (bx_box_0): x in [2.0, 2.6], y in [2.5, 3.0] -> cols 40..52, rows 50..60
        grid[50:60, 40:52] = 100
        # Host B right next to Host A separated by ONLY 0.15 m (3 free cells: cols 52..54 free, Host B cols 55..67)
        grid[50:60, 55:67] = 100
        # Long north wall at row 100..102 (span 6.0 m > 2.2 m)
        grid[100:102, 0:120] = 100

        # Confirmed marker #256 on Host A's west face (2.00, 2.75), plus a confirmed marker on the long north wall
        conf_a = (2.00, 2.75)
        conf_wall = (3.00, 5.02)
        mask = _confirmed_host_mask(grid, res, origin, [conf_a, conf_wall], max_span_m=2.2)
        self.assertTrue(np.all(mask[50:60, 40:52]), "all cells of confirmed Host A must be suppressed")
        self.assertFalse(np.any(mask[50:60, 55:67]), "adjacent Host B (0.15 m away) must NOT be suppressed")
        self.assertFalse(np.any(mask[100:102, :]), "long room wall (> max_span_m) must NOT be suppressed")

        # Robot south of Host A facing west (yaw=pi) -> Host A is closer & smaller turn (90 deg vs 127 deg);
        # M2 proposes Host A when Fix B OFF, skips Host A & picks Host B when Fix B ON!
        robot_a = (2.30, 1.50)
        prop_off = find_compact_lookback(
            grid, res, origin, robot_a, math.pi, robot_a,
            allow_turn=True, allow_nav=True,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=(),
        )
        self.assertIsNotNone(prop_off)
        self.assertLess(prop_off.face_xy[0], 2.65, "without Fix B, M2 targets confirmed Host A")

        prop_on = find_compact_lookback(
            grid, res, origin, robot_a, math.pi, robot_a,
            allow_turn=True, allow_nav=True,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=[conf_a],
        )
        self.assertIsNotNone(prop_on, "adjacent unconfirmed Host B must still be proposed")
        self.assertGreaterEqual(prop_on.face_xy[0], 2.70, "with Fix B, M2 skips confirmed Host A and targets Host B")

        # Host A alone (small 0.6x0.5 m box, faces within <= 0.6 m of confirmed marker) with Fix B ON -> 0 proposals!
        grid_a_only = np.zeros((120, 120), dtype=np.int8)
        grid_a_only[50:60, 40:52] = 100
        self.assertIsNone(find_compact_lookback(
            grid_a_only, res, origin, robot_a, math.pi, robot_a,
            allow_turn=True, allow_nav=True,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=[(2.00, 2.75, 4)], confirmed_face_radius_m=0.60,
        ))

        # Distance-only regression (Fix B): ONE connected compact host with TWO parallel faces in the
        # SAME normal bin (bin 4, -x) 0.985 m apart; only the near face is confirmed -> near face is
        # suppressed (<= 0.60 m) while the unconfirmed far face (0.985 m away, same bin) stays eligible!
        g_step = np.zeros((120, 120), dtype=np.int8)
        g_step[38:48, 42:58] = 100  # lower-west step: West face at x=2.125, y in [1.925, 2.375], bin 4
        g_step[48:69, 50:58] = 100  # upper-east step (4-connected): West face at x=2.525, y in [2.525, 3.425], bin 4
        # Confirmed marker on the lower West face (bin 4), 0.985 m from the upper West face centroid (2.525, 2.950)
        conf_step_near = (2.125, 2.050, 4)
        from compact_lookback import _extract_unread_compact_faces
        step_off = _extract_unread_compact_faces(
            g_step, res, origin, np.array([[1.20, 2.75]], dtype=np.float64),
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.20, min_host_cells=6,
            compact_host_conn4=True,
            confirmed_marker_xys=(), confirmed_face_radius_m=0.60,
        )
        self.assertEqual(len([c for c in step_off if c["face_bin"] == 4]), 2,
                         "baseline stepped host must have two distinct bin-4 parallel faces")
        step_clusters = _extract_unread_compact_faces(
            g_step, res, origin, np.array([[1.20, 2.75]], dtype=np.float64),
            seen_face={}, view_exhausted=set(), seen_cells=set(),
            cell_size=0.15, face_bins=8, pass_radius_m=2.5,
            min_face_cells=3, max_span_m=2.2, done_keys=(),
            free_boundary_normals=True, min_host_span_m=0.20, min_host_cells=6,
            compact_host_conn4=True,
            confirmed_marker_xys=[conf_step_near], confirmed_face_radius_m=0.60,
        )
        bin4_clusters = [c for c in step_clusters if c["face_bin"] == 4]
        self.assertEqual(len(bin4_clusters), 1, f"expected only the far bin-4 face to survive, got {bin4_clusters}")
        far_xy = bin4_clusters[0]["face_xy"]
        far_dist = math.hypot(far_xy[0] - conf_step_near[0], far_xy[1] - conf_step_near[1])
        self.assertAlmostEqual(far_dist, 0.985, delta=0.005, msg=f"far same-bin face should be 0.985 m away, got {far_dist:.4f}")
        self.assertGreater(far_xy[0], 2.45, "surviving bin-4 face must be the unconfirmed far step")
        prop_step_far = find_compact_lookback(
            g_step, res, origin, (1.20, far_xy[1]), math.pi, (1.20, far_xy[1]),
            allow_turn=True, allow_nav=False,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=[conf_step_near], confirmed_face_radius_m=0.60,
        )
        self.assertIsNotNone(prop_step_far, "unconfirmed far face (0.985 m, same bin, same host) MUST stay eligible")
        self.assertEqual(prop_step_far.face_bin, 4)
        self.assertGreater(prop_step_far.face_xy[0], 2.45)

        # Two markers on ONE large compact host (1.8 m x 0.8 m: x in [2.0, 3.8], y in [2.5, 3.3], span 1.8 m <= 2.2 m):
        # Confirmed Marker #1 on West face (2.00, 2.90, face_bin=4), unconfirmed Marker #2 on East face (3.80, 2.90, bin=0)!
        # Fix B MUST suppress the confirmed West face (and cells <= 0.6 m) while keeping the East face & far South face eligible!
        g_large = np.zeros((120, 120), dtype=np.int8)
        g_large[50:66, 40:76] = 100  # 1.80 m x 0.80 m single connected host
        conf_west = (2.00, 2.90, 4)  # outward normal (-1, 0) -> bin 4
        # Robot on West side facing away (east -> west is pi): West face MUST be suppressed!
        prop_west = find_compact_lookback(
            g_large, res, origin, (0.90, 2.90), math.pi, (0.90, 2.90),
            allow_turn=True, allow_nav=False,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=[conf_west], confirmed_face_radius_m=0.60,
        )
        self.assertIsNone(prop_west, "confirmed West face of large host must be suppressed")
        # Robot on East side facing away (east, yaw=0 -> East face is behind at pi): East face (1.8 m away, bin 0) MUST stay eligible!
        prop_east = find_compact_lookback(
            g_large, res, origin, (4.90, 2.90), 0.0, (4.90, 2.90),
            allow_turn=True, allow_nav=False,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=[conf_west], confirmed_face_radius_m=0.60,
        )
        self.assertIsNotNone(prop_east, "unconfirmed East face of same large host MUST remain eligible")
        self.assertGreater(prop_east.face_xy[0], 3.50)
        self.assertEqual(prop_east.face_bin, 0)
        # Robot South-East of large host -> far South face (> 0.6 m from West marker, bin 6) MUST also remain eligible!
        prop_se = find_compact_lookback(
            g_large, res, origin, (3.40, 1.50), -math.pi / 2, (3.40, 1.50),
            allow_turn=True, allow_nav=False,
            free_boundary_normals=True, prioritize_compact=True,
            min_host_span_m=0.20, min_host_cells=6, compact_host_conn4=True,
            confirmed_marker_xys=[conf_west], confirmed_face_radius_m=0.60,
        )
        self.assertIsNotNone(prop_se, "far South face (>0.6 m, different bin) on same large host MUST remain eligible")
        self.assertEqual(prop_se.face_bin, 6)

        # Verify DemoAutopilot._confirmed_marker_xys transforms BOTH position and normal from odom -> map via tf_point!
        if HAS_DEMO:
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.face_bins = 8
            n.tracks = {
                256: {"confirmed": True, "points": [[0.0, 4.25, 0.20]], "quality_points": [[0.0, 4.25, 0.20]],
                      "normals": [[-1.0, 0.0, 0.0]]},
                999: {"confirmed": False, "points": [[1.0, 1.0, 0.20]], "quality_points": [[1.0, 1.0, 0.20]]},
            }
            n.point_estimate = lambda tr: np.median(np.asarray(tr["quality_points"], dtype=float), axis=0)
            # Non-zero odom->map translation (+2.0, -1.5) maps odom (0.0, 4.25) -> map (2.0, 2.75), normal (-1, 0) -> bin 4!
            n.tf_point = lambda p: np.asarray([p[0] + 2.0, p[1] - 1.5, p[2]], dtype=float)
            got = n._confirmed_marker_xys()
            self.assertEqual(len(got), 1)
            self.assertAlmostEqual(got[0][0], 2.00, places=3)
            self.assertAlmostEqual(got[0][1], 2.75, places=3)
            self.assertEqual(got[0][2], 4)

    def test_ct060_close_range_turn_and_25s_no_detect_cooldown(self):
        """CT0.60: in_place_min_m=0.60 fires at 0.67 m while 0.80 skips; <0.80 m miss gets 25s cooldown, not permanent retire."""
        from compact_lookback import find_compact_lookback, CompactLookbackProposal

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((100, 100), dtype=np.int8)
        # Compact box face at y=2.50 (rows 50..58, cols 44..56)
        grid[50:58, 44:56] = 100
        # Robot 0.67 m south of face (dev24_12 #888 geometry!), facing east (yaw=0)
        robot = (2.50, 1.85)
        self.assertIsNone(find_compact_lookback(
            grid, res, origin, robot, 0.0, robot,
            allow_turn=True, allow_nav=False, in_place_min_m=0.80,
            free_boundary_normals=True, prioritize_compact=True,
        ))
        prop = find_compact_lookback(
            grid, res, origin, robot, 0.0, robot,
            allow_turn=True, allow_nav=False, in_place_min_m=0.60,
            free_boundary_normals=True, prioritize_compact=True,
        )
        self.assertIsNotNone(prop)
        self.assertEqual(prop.mode, "turn_in_place")
        self.assertTrue(0.60 <= prop.dist_m < 0.80)

        if not HAS_DEMO:
            return
        # Test DemoAutopilot.result() cooldown on <0.80 m no-detect miss vs detection vs >=0.80 m
        def run_turn_complete(dist_m: float, detect_during_turn: bool):
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.compact_lookback_enabled = True
            n.compact_lookback_close_miss_cooldown_s = 25.0
            n.compact_lookback_retire_failed_turn = True
            n.compact_lookback_turn_cooldown_s = 25.0
            n._compact_lookback_done = set()
            n._compact_lookback_failed = set()
            n._compact_lookback_turn_cooldown = {}
            n._compact_lookback_turn_count = 0
            n._compact_lookback_nav_req = None
            n._frontier_streak_req = None
            n._weave_continuation = False
            n.frontier_streak_rollback = False
            n._frontier_cleared_preempt_handle = None
            n.action_kind = "arrival_face"
            n.action_start = 200.0
            n.action_timeout = 10.0
            n.cancel_requested = False
            n.finished = False
            n.rec = None
            n.started = 0.0
            n.limit = 600.0
            n.goal_xy = (2.5, 1.85)
            n.goal_start_xy = (2.5, 1.85)
            n.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
            n.perimeter_goal = None
            n.perimeter_scan = False
            n.perimeter = SimpleNamespace(active=False)
            n.furniture_goal = None
            n.sweep_queue = []
            n.face_goal = False
            n.prog_cancelled = False
            n.need_scan = False
            n.force_scan = False
            n.marker_reacquire = False
            n.instant_aborts = 0
            n.fast_escape = False
            n.observe_until = 0.0
            n.scan_dwell = 0.5
            n.arrival_budget = 4.0
            n.target_count = 3
            n.tracks = {}
            n.follow_path_handoff = None
            n.transit = None
            n.weak_holder = None
            n.visits = None
            n.surface_route = None
            n.blocked = SimpleNamespace(add=MagicMock(), fail_region=MagicMock())
            n.stuck = SimpleNamespace(failed=MagicMock())
            n.trail = SimpleNamespace(points=[])
            n._robot_offline = lambda: False
            n._robot_spot_blocked = lambda *a, **k: False
            n._add_temp_goal_block = MagicMock()
            n._publish_blocked = MagicMock()
            n._surface_route_result = lambda *a, **k: None
            n._pose = lambda: (2.5, 1.85, 0.0)
            n._cur_t = 203.0
            n.now = lambda: n._cur_t
            n.event = MagicMock()
            handle = object()
            fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=None)))
            n.goal = handle
            p_obj = CompactLookbackProposal(
                mode="turn_in_place", xy=(2.5, 1.85), yaw=1.57, turn_rad=1.57,
                face_xy=(2.5, 2.52), face_bin=6, done_key=(2.5, 2.52, 6),
                dist_m=dist_m, detour_m=0.0, incidence_deg=5.0, unseen_cells=5,
            )
            n._compact_lookback_turn_req = dict(
                prop=p_obj, req_future=None, handle=handle, res_future=fut,
                cancel_cause=None, start_t=200.0, pre_tracks={},
            )
            if detect_during_turn:
                n.tracks[888] = {"confirmed": False, "points": [[2.5, 2.52, 0.15]], "stamps": [202.5]}
            with patch.object(da.Autopilot, "result", lambda _s, f: setattr(n, "goal", None)):
                n.result(fut)
            return n, p_obj.done_key

        # Close (<0.80m) no-detect miss -> 25s cooldown (NOT permanent _compact_lookback_done)
        n_miss, dk = run_turn_complete(0.67, detect_during_turn=False)
        self.assertNotIn(dk, n_miss._compact_lookback_done)
        self.assertIn(dk, n_miss._compact_lookback_excluded_keys())
        self.assertAlmostEqual(n_miss._compact_lookback_turn_cooldown[dk], 228.0, places=2)
        n_miss._cur_t = 228.0
        self.assertNotIn(dk, n_miss._compact_lookback_excluded_keys())

        # Close (<0.80m) WITH detection -> permanent _compact_lookback_done
        n_hit, dk = run_turn_complete(0.67, detect_during_turn=True)
        self.assertIn(dk, n_hit._compact_lookback_done)

        # Normal (>=0.80m) no-detect -> permanent _compact_lookback_done
        n_far, dk = run_turn_complete(1.10, detect_during_turn=False)
        self.assertIn(dk, n_far._compact_lookback_done)

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_fix_g_ghost_track_confirm_guard_dev24_03_and_second_detection_unlock(self):
        """Fix G: defer 1-frame >3.5m track within 1.0m of confirmed marker; release on 2nd obs, <=3.5m, 45s timeout, or idle; keep <=0.35m alias first."""
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.ghost_track_confirm_guard = True
        n.ghost_track_min_obs = 2
        n.ghost_track_min_range_m = 3.5
        n.ghost_track_confirmed_radius_m = 1.0
        n.ghost_track_defer_max_s = 45.0
        n._ghost_defer_no_other_work = False
        n._idle_plan_empty = False
        n._cur_t = 308.6
        n.now = lambda: n._cur_t
        n.event = MagicMock()
        n.attempts = {}
        n.tf_point = lambda p: np.asarray(p, dtype=float)
        n.point_estimate = lambda tr: np.median(np.asarray(tr["points"], dtype=float), axis=0)
        n.tracks = {
            # Confirmed #114 on dev24_03 at map (3.35, 13.29)
            114: {"confirmed": True, "points": [[3.35, 13.29, 0.24]] * 25, "quality_points": [[3.35, 13.29, 0.24]] * 25,
                  "closest": 1.21, "stamps": [166.2], "attempt_count": 0},
            # Legacy alias #369 at 0.20 m (<= 0.35 m) from #114 -> MUST stay suppressed even after 45s or idle!
            369: {"confirmed": False, "points": [[3.15, 13.29, 0.20]], "quality_points": [],
                  "closest": 5.00, "stamps": [308.6], "attempt_count": 0},
            # Single-frame misdecode #370 at 9.35 m landing 0.42 m from #114 (outside legacy 0.35 m alias!)
            370: {"confirmed": False, "points": [[2.961, 13.114, 0.184]], "quality_points": [],
                  "closest": 9.352, "stamps": [308.6], "attempt_count": 0},
            # Single-frame close-range track at 2.8 m (<= 3.5 m) 0.65 m from #114 -> MUST NOT block!
            501: {"confirmed": False, "points": [[3.35, 12.64, 0.20]], "quality_points": [],
                  "closest": 2.80, "stamps": [309.0], "attempt_count": 0},
            # Single-frame far track at 8.0 m, 2.5 m away from #114 (> 1.0 m) -> MUST NOT block!
            502: {"confirmed": False, "points": [[5.85, 13.29, 0.20]], "quality_points": [],
                  "closest": 8.00, "stamps": [309.0], "attempt_count": 0},
        }

        # Flag OFF -> #370 is NOT blocked (legacy 0.35 m parity), #369 IS still blocked by legacy alias!
        n.ghost_track_confirm_guard = False
        self.assertTrue(da.v13._check_confirmed_alias(n, 369))
        self.assertFalse(da.v13._check_confirmed_alias(n, 370))
        n.ghost_track_confirm_guard = True

        # Flag ON at t=308.6 s -> #370 IS deferred (blocks approach, marker_pull, prioritize_marker, _has_marker_preemption)
        self.assertTrue(da.v13._check_confirmed_alias(n, 370))
        self.assertIn(370, n.tracks, "must NOT delete track permanently")
        self.assertFalse(da.v13._check_confirmed_alias(n, 501), "close-range <=3.5m track must not be blocked")
        self.assertFalse(da.v13._check_confirmed_alias(n, 502), "distant >1.0m track must not be blocked")

        # Still deferred at t=340.0 s (+31.4 s < 45 s) while other work exists
        n._cur_t = 340.0
        self.assertTrue(da.v13._check_confirmed_alias(n, 370))

        # _has_marker_preemption & _perimeter_focus_ready ignore deferred #370 when #501/#502 absent
        n_only = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n_only.__dict__.update(n.__dict__)
        n_only.tracks = {114: n.tracks[114], 370: n.tracks[370]}
        n_only._cur_t = 309.0
        n_only.now = lambda: n_only._cur_t
        n_only._ghost_defer_since = {370: 308.6}
        self.assertFalse(n_only._perimeter_focus_ready(309.0))
        self.assertFalse(n_only._has_marker_preemption(309.0))

        # Exit 1: no other frontier/hub work remains -> releases #370 immediately, while legacy 0.35 m #369 stays suppressed!
        n._ghost_defer_no_other_work = True
        self.assertFalse(da.v13._check_confirmed_alias(n, 370), "idle exit must release deferred ghost track")
        self.assertTrue(da.v13._check_confirmed_alias(n, 369), "legacy 0.35 m alias must stay suppressed even when idle")
        n._ghost_defer_no_other_work = False

        # Exit 2: deferral exceeds 45 s of mission time -> releases #370 even if other work remains, while #369 stays suppressed!
        n._cur_t = 354.0  # 354.0 - 308.6 = 45.4 s >= 45.0 s
        self.assertFalse(da.v13._check_confirmed_alias(n, 370), ">= 45 s deferral must release ghost track")
        self.assertTrue(da.v13._check_confirmed_alias(n, 369), "legacy 0.35 m alias must stay suppressed after 45 s")

        # Exit 3: 2nd independent detection arrives at t=310 s (before timeout) -> IMMEDIATELY UNLOCKED!
        n._cur_t = 310.0
        n._ghost_defer_since = {370: 308.6}
        n.tracks[370]["points"].append([2.97, 13.12, 0.184])
        n.tracks[370]["stamps"].append(310.0)
        self.assertFalse(da.v13._check_confirmed_alias(n, 370), "2nd independent detection must unlock track")

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_fix_d_explore_timeout_from_nav2_plan_and_sim_progress(self):
        """Fix D: explore timeout tracks Nav2 /plan length & active sim-time progress when flagged ON; no-op when OFF."""
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.nav_timeout_from_plan = False
        n.nav_timeout_min_s = 24.0
        n.nav_timeout_speed_mps = 0.18
        n.nav_timeout_plan_max_s = 120.0
        n.finished = False
        n.cancel_requested = False
        n.goal = object()
        n.pending = False
        n.action_kind = "explore"
        n.action_start = 384.7
        n.action_timeout = 45.5  # dev24_06 geodesic timeout for 5.67 m!
        n.goal_xy = (8.33, 0.0)
        n.goal_start_xy = (0.0, 0.0)
        n.started = 0.0
        n.limit = 600.0
        n._cur_t = 385.0
        n.now = lambda: n._cur_t
        n.event = MagicMock()

        def make_plan(pts, stamp_s):
            poses = [SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y))) for x, y in pts]
            sec = int(stamp_s)
            nsec = int((stamp_s - sec) * 1e9)
            return SimpleNamespace(
                header=SimpleNamespace(frame_id="map", stamp=SimpleNamespace(sec=sec, nanosec=nsec)),
                poses=poses,
            )

        # dev24_06 actual Nav2 planned path: 8.33 m around obstacle -> 14 + 8.33/0.18 = 60.28 s
        plan_833 = make_plan([(0.0, 0.0), (4.165, 0.0), (8.33, 0.0)], 384.9)
        n._on_nav_plan(plan_833)
        self.assertAlmostEqual(n.action_timeout, 45.5, places=2, msg="OFF must be exact no-op")

        n.nav_timeout_from_plan = True
        n._on_nav_plan(plan_833)
        self.assertAlmostEqual(n.action_timeout, 14.0 + 8.33 / 0.18, places=2)
        n.event.assert_called_once()

        # Wrong-goal plan must be ignored
        plan_wrong = make_plan([(0.0, 0.0), (20.0, 0.0)], 385.0)
        prev_t = n.action_timeout
        n._on_nav_plan(plan_wrong)
        self.assertAlmostEqual(n.action_timeout, prev_t, places=2)

        # Progress-based sim-time extension near timeout while actively advancing
        n.progress_timeout = 15.0
        n.progress_gain = 0.25
        n.prog_cancelled = False
        n.prog_best = 4.0
        n.prog_t = 442.0
        n._prog_hist = da.deque([(438.0, 4.0, 0.0)])
        n._cur_t = 444.0  # elapsed = 59.3 >= 60.28 - 2.0
        n._watch_progress((5.0, 0.0, 0.0), 444.0)  # d=3.33 < 4.0 - 0.25 -> active progress!
        self.assertGreater(n.action_timeout, 65.0, "active sim-time progress near timeout must extend explore budget")

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_fix_t_tier1_match_camera_range_prevents_inverted_tiers(self):
        """Fix T: Tier-1 max_range = fx*0.10/22 (~4.63 m) >= Tier-2 (0.092 -> ~4.26 m) with separate seen_face per tier."""
        from osp_tb4.core import VisibilityPlanner
        from tiered_seen import Tiers
        from view_incidence import ViewIncidence

        def build_tiered(flag_on: bool):
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.size_agnostic = False
            n.face_views = False
            n.seen_size_m = 0.092
            n.size_min = 0.15
            n.seen_edge = 22.0
            n.seen_max_incidence_deg = 45.0
            n.seen_unknown_normal_cos = 0.7071
            n.seen_hybrid_normal = True
            n.seen_height_gate_enabled = False
            n.readable_range = 3.0
            n.seen_range = 3.0
            n.moving_range = 2.0
            n.tier1_seen_size_m = 0.10
            n.tier1_match_camera_range = flag_on
            n.face_bins = 8
            n.face_strict_neighbors = True
            n.face_exact_self = True
            n.seen_face, n._face_last = {}, None
            n.seen_face_t1, n._face_last_t1 = {}, None
            n.view_exhausted = set()
            n.raised = None
            n.map_msg = None
            n.map_version = 1
            n._seen_cam_xy = (0.0, 0.0)
            n.seen_min_distance = lambda: 0.85
            n.visibility = VisibilityPlanner(0.15, 3.0)
            n.incidence = ViewIncidence(22.0, 0.092, max_incidence_deg=45.0, unknown_normal_cos=0.7071, hybrid_normal=True)
            n.tiers = Tiers(n, 120.0)
            n._install_face_seen(n.visibility)
            if flag_on:
                n._install_face_seen(n.tiers.big, seen_face=n.seen_face_t1, inc=n.tiers.inc)
            else:
                n._install_face_seen(n.tiers.big)
            n.event = MagicMock()
            msg = SimpleNamespace(height=720, width=1280, k=[1018.552, 0, 640, 0, 1018.552, 360, 0, 0, 1])
            with patch.object(da.Autopilot, "camera_info", lambda _s, m: None):
                n.camera_info(msg)
            return n

        n_off = build_tiered(False)
        self.assertAlmostEqual(n_off.visibility.max_range, 1018.552 * 0.092 / 22.0, places=3)
        self.assertAlmostEqual(n_off.tiers.big.max_range, 3.0, places=3, msg="OFF preserves parent 3.0 m behavior")

        n_on = build_tiered(True)
        self.assertAlmostEqual(n_on.visibility.max_range, 1018.552 * 0.092 / 22.0, places=3)
        self.assertAlmostEqual(n_on.tiers.big.max_range, 1018.552 * 0.10 / 22.0, places=3)
        self.assertGreater(n_on.tiers.big.max_range, n_on.visibility.max_range, "Fix T guarantees Tier 1 > Tier 2")

        # Separate seen_face per tier: a wall at x=4.45 m (>4.26 m T2, <=4.63 m T1) observed via Tier 1
        # marks seen_face_t1 seen (Tier-1 novel_mask False) while leaving Tier-2 seen_face completely untouched!
        grid = np.zeros((120, 120), dtype=np.int8)
        grid[20:100, 89:92] = 100  # vertical wall at x=4.45..4.60 m facing west toward (0.0, 3.0)
        res, origin = 0.05, (0.0, 0.0, 0.0)
        n_on.grid_info = lambda: (grid, res, origin)
        n_on.map_msg = object()
        n_on.incidence.update(grid, res, origin, key=(1, 0))
        n_on.tiers.inc.update(grid, res, origin, key=(1, 0))
        n_on._seen_cam_xy = (0.0, 3.0)
        wall_pt = np.array([[4.45, 3.0, 0.30]], dtype=np.float64)

        # Before observing: both Tier 1 and Tier 2 treat (4.45, 3.0) as novel from (0.0, 3.0)
        self.assertTrue(bool(n_on._face_novel(wall_pt[:, :2], (0.0, 3.0), seen_face=n_on.seen_face_t1, inc=n_on.tiers.inc)[0]))
        self.assertTrue(bool(n_on._face_novel(wall_pt[:, :2], (0.0, 3.0), seen_face=n_on.seen_face, inc=n_on.incidence)[0]))

        # Tier-1 wide_observe sees (4.45, 3.0) -> populates seen_face_t1 ONLY, NOT Tier-2 seen_face!
        n_on.tiers.big.observe_points(wall_pt)
        self.assertGreater(len(n_on.seen_face_t1), 0, "Fix T must populate Tier-1 seen_face_t1")
        self.assertEqual(len(n_on.seen_face), 0, "Tier-1 observation must NOT pollute Tier-2 seen_face")
        self.assertFalse(bool(n_on._face_novel(wall_pt[:, :2], (0.0, 3.0), seen_face=n_on.seen_face_t1, inc=n_on.tiers.inc)[0]))
        self.assertTrue(bool(n_on._face_novel(wall_pt[:, :2], (0.0, 3.0), seen_face=n_on.seen_face, inc=n_on.incidence)[0]))

        # Flag OFF: wide_observe leaves seen_face_t1 and seen_face untouched (legacy behavior)
        n_off.grid_info = lambda: (grid, res, origin)
        n_off.map_msg = object()
        n_off.tiers.inc.update(grid, res, origin, key=(1, 0))
        n_off._seen_cam_xy = (0.0, 3.0)
        n_off.tiers.big.observe_points(wall_pt)
        self.assertEqual(len(n_off.seen_face_t1), 0)
        self.assertEqual(len(n_off.seen_face), 0)

    @unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
    def test_fix_o_late_zero_match_surface_route_skip(self):
        """Fix O: skip late-phase outline/surface_route legs with zero expected match when flagged ON."""
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.surface_route_skip_late_zero_match = False
        n.surface_route_late_after_s = 360.0
        n.started = 0.0
        n.face_bins = 8
        n._face_novel = lambda pts, xy: np.array([False])
        v_zero = SimpleNamespace(score=0.0, target=(5.0, 5.0), xy=(4.0, 5.0))
        v_seen = SimpleNamespace(score=2.0, target=(5.0, 5.0), xy=(4.0, 5.0))

        self.assertFalse(n._surface_route_late_skip(v_zero, 450.0), "OFF must never skip")
        n.surface_route_skip_late_zero_match = True
        self.assertFalse(n._surface_route_late_skip(v_zero, 200.0), "early phase must not skip")
        self.assertTrue(n._surface_route_late_skip(v_zero, 450.0), "late zero-score view must be skipped")
        self.assertTrue(n._surface_route_late_skip(v_seen, 450.0), "late already-seen face view must be skipped")
        n._face_novel = lambda pts, xy: np.array([True])
        self.assertFalse(n._surface_route_late_skip(v_seen, 450.0), "late novel positive-score view must be kept")


@unittest.skipUnless(HAS_DEMO, "demo_autopilot requires ROS 2 environment")
class TestV11a5GlobalViewCooldownAndGuard(unittest.TestCase):
    """v11a.5 fixes: completion-stamped GV cooldown + max-consecutive-GV guard + dev24_11 replay."""

    def _make_node(
        self,
        *,
        cooldown_from_completion: bool = True,
        max_consecutive: int = 2,
        min_streak: int = 2,
        late_after_s: float = 90.0,
        late_cooldown_s: float = 18.0,
    ):
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.started = 0.0
        n.limit = 600.0
        n.finished = False
        n.rec = None
        n.goal = None
        n.pending = False
        n.cancel_requested = False
        n.action_kind = None
        n.action_start = 0.0
        n.action_timeout = 45.0
        n.prog_cancelled = False
        n.prog_best = None
        n.prog_t = None
        n._prog_hist = da.deque()
        n.goal_xy = None
        n.goal_start_xy = None
        n.need_scan = False
        n.force_scan = False
        n.sweep_queue = []
        n.step_left = 0.0
        n.step_timer = None
        n.observe_until = 0.0
        n.scan_dwell = 0.5
        n.scan_policy = "sector"
        n.weave = False
        n.transit_tree = ""
        n.face_coverage = False
        n.face_views = False
        n.face_goal = False
        n._face_choices = {}
        n.perimeter = None
        n.perimeter_choice = None
        n.perimeter_goal = None
        n.perimeter_scan = False
        n.surface_route = None
        n.compact_lookback_enabled = False
        n.compact_lookback_choice = None
        n.compact_lookback_goal = None
        n._compact_lookback_nav_req = None
        n._compact_lookback_turn_req = None
        n._compact_lookback_nav_checked = True
        n.pull_choice = None
        n.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
        n.furniture_choice = None
        n.furniture_goal = None
        n.furniture_ends = None
        n.batch = None
        n.near_sector = None
        n.transit = None
        n.weak_holder = None
        n.follow_path_handoff = None
        n.visits = None
        n.tiers = None
        n.visibility = object()
        n.raised = None
        n.map_msg = None
        n.camera_k = None
        n.tracks = {}
        n.target_count = 3
        n.visited = []
        n.observed = []
        n.trail = SimpleNamespace(points=[])
        n.blocked = SimpleNamespace(zones=[], blocks=lambda xy: False, add=MagicMock(), fail_region=MagicMock())
        n.stuck = SimpleNamespace(failed=MagicMock())
        n.plan = {}
        n.instant_aborts = 0
        n.fast_escape = False
        n.goals_rejected = 0
        n.goals_lost = 0
        n.late_cancelled = 0
        n.goal_response_timeout = 3.0
        n._abandoned = set()
        n._req_future = None
        n._req_wall = 0.0
        n._req_kind = None
        n.local_choice = None
        n.global_choice = None
        n.local_streak = 0
        n.local_max_streak = 2
        n.local_radius = 0.0
        n.local_min_gain = 10
        n.frontier_streak = 0
        n._frontier_streak_req = None
        n._frontier_streak_seq = 0
        n._last_popped_fs_gv_consec = None
        n.frontier_streak_rollback = True
        n._frontier_cleared_preempt_handle = None
        n._weave_continuation = False
        n._last_global_t = None
        n._gv_active = None
        n._gv_consecutive = 0
        n.global_every = 1
        n.global_after = 60.0
        n.global_cooldown_s = 3.0
        n.global_late_cooldown_s = 3.0
        n.global_min_gain = 2
        n.global_explore_min_gain = 16
        n.global_explore_max_path_m = 4.5
        n.global_late_min_gain = 2
        n.global_late_after_s = late_after_s
        n.global_defer_while_frontiers = True
        n.global_view_late_interleave = True
        n.global_view_late_interleave_cooldown_s = late_cooldown_s
        n.global_view_late_interleave_min_streak = min_streak
        n.global_view_late_interleave_min_gain = 12
        n.global_view_cooldown_from_completion = cooldown_from_completion
        n.global_view_max_consecutive = max_consecutive
        n.global_view_far_frontier_dist_m = 0.0
        n.global_view_far_frontier_joint_m = 0.0
        n.global_view_far_frontier_max_count = 2
        n.global_view_tsp = False
        n.global_view_hub_cover = False
        n.global_view_phase2_tiers = ""
        n.global_view_compact_bonus = 1.0
        n.global_view_sublinear_gain = False
        n.tsp_exploration = False
        n.tail_search_mode = False
        n.drive_by_mode = "adaptive"
        n.drive_by_explore_scan = True
        n.drive_by_scan_min_rays = 4
        n.coverage_drive_by_min_rays = 3
        n.arrival_enabled = False
        n.marker_reacquire = False
        n.travel_speed = 0.306
        n.max_w = 0.73
        n.scan_w = 0.53
        n._cur_t = 100.0
        n._cur_pose = (8.0, 4.0, 0.0)
        n.now = lambda: n._cur_t
        n._pose = lambda: n._cur_pose
        n._allowed = lambda xy: (True, None)
        n._view_eligible = lambda g, r, o: np.ones((10, 10), dtype=bool)
        n._off_raised = lambda c, key=lambda p: p, heartbeat=None: c
        n._prefer_interior = lambda pts, key=lambda p: p: pts
        n._publish_plan = MagicMock()
        n._publish_blocked = MagicMock()
        n._add_temp_goal_block = MagicMock()
        n._robot_offline = lambda: False
        n._robot_spot_blocked = lambda *a, **k: False
        n._blocked_scan_at_current_pose = lambda: False
        n._temp_blocked = lambda xy, t: False
        n._active_end_filter = lambda: None
        n._end_filter_weights_fn = lambda *a, **k: None
        n._order_frontiers_tsp = lambda grid, res, origin, robot, pts, phase="frontier_only": list(pts)
        n.timings = {}
        n._idle_pairs = []
        n._idle_since = None
        n._idle_plan_empty = False
        n.idle_escapes = 0
        n.last_nav = 0.0
        n._strike_at = None
        n.strike_limit = 0
        n._bumper_avoid = None
        n._last_aborted_goal = None
        n._last_reached_goal = None
        n.event = MagicMock()
        return n

    @staticmethod
    def _fake_handles(status=4, accepted=True):
        class _Fut:
            def __init__(self, val):
                self._val = val
                self._done = True
                self.cbs = []

            def done(self):
                return self._done

            def result(self):
                return self._val

            def add_done_callback(self, cb):
                self.cbs.append(cb)

        class _Handle:
            def __init__(self, acc, rf):
                self.accepted = acc
                self._rf = rf
                self.cancelled = False

            def get_result_async(self):
                return self._rf

            def cancel_goal_async(self):
                self.cancelled = True

        res_fut = _Fut(SimpleNamespace(status=status, result=SimpleNamespace(error_code=None)))
        handle = _Handle(accepted, res_fut)
        req_fut = _Fut(handle)
        return req_fut, handle, res_fut

    def _dispatch_and_accept(self, n, xy, kind="explore", status=4, accepted=True):
        req_fut, handle, res_fut = self._fake_handles(status=status, accepted=accepted)

        def fake_nav(self_n, tgt, yaw, k, **kw):
            self_n.action_kind = k
            self_n.action_start = self_n.now()
            self_n.pending = True
            self_n.goal = None
            self_n.cancel_requested = False
            self_n._req_future = req_fut
            self_n._req_wall = 0.0
            self_n._req_kind = k

        with patch.object(da.Autopilot, "navigate", fake_nav):
            n.navigate(xy, 0.0, kind)

        def fake_acc(self_n, f):
            self_n.pending = False
            h = f.result()
            if h.accepted:
                self_n.goal = h
                h.get_result_async()
            else:
                self_n.goal = None

        with patch.object(da.Autopilot, "accepted", fake_acc):
            n.accepted(req_fut)
        return req_fut, handle, res_fut

    def test_gv_cooldown_from_completion_lifecycle_and_stale_isolation(self):
        """Cooldown must start at GV nav+scan completion (not dispatch), ignore stale callbacks, and preserve OFF parity."""
        grid = np.zeros((10, 10), dtype=np.int8)
        frontiers = [np.array([17.0, 10.8])]
        gv_cand = [(50.0, np.array([9.38, 2.59]), 3.0, 25)]

        # 1) Flag ON: cooldown measured strictly from GV nav + scan completion!
        n = self._make_node(cooldown_from_completion=True, max_consecutive=0, min_streak=0, late_cooldown_s=18.0)
        n._cur_t = 100.0
        n.global_choice = (np.array([9.38, 2.59]), 3.0, 25)
        _, _, nav_rf = self._dispatch_and_accept(n, (9.38, 2.59), kind="explore", status=4)
        self.assertIsNone(n._last_global_t, "ON must NOT stamp _last_global_t at GV dispatch")
        self.assertEqual(n._gv_active["phase"], "nav")

        # Stale nav callback (wrong future/handle) MUST NOT prematurely end GV or stamp _last_global_t
        n._cur_t = 105.0
        stale_rf, _, _ = self._fake_handles(status=5)
        with patch.object(da.Autopilot, "result", lambda _s, f: None):
            n.result(stale_rf)
        self.assertIsNone(n._last_global_t, "stale callback must not stamp _last_global_t")
        self.assertEqual(n._gv_active["phase"], "nav")

        # GV nav arrives at t=118.0 s -> scan is required (need_scan=True) -> still NOT stamped!
        n._cur_t = 118.0
        def fake_nav_done(_s, f):
            n.goal = None
            n.pending = False
            n.need_scan = True
        with patch.object(da.Autopilot, "result", fake_nav_done), \
             patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
            n.result(nav_rf)
        self.assertIsNone(n._last_global_t, "must NOT stamp _last_global_t before GV arrival scan finishes")
        self.assertEqual(n._gv_active["phase"], "scan")

        # Sector 0 finishes at t=123.0 s with 1 more sector still in sweep_queue -> still NOT stamped!
        n._cur_t = 123.0
        n.action_kind = "scan"
        n.need_scan = False
        n.sweep_queue = [("scan", 1.5)]
        s0_req, s0_h, scan0_rf = self._fake_handles(status=4)
        n._gv_active["scan_req_future"] = s0_req
        with patch.object(da.Autopilot, "accepted", lambda _s, f: (setattr(n, "pending", False), setattr(n, "goal", f.result()), f.result().get_result_async())):
            n.accepted(s0_req)
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))):
            n.result(scan0_rf)
        self.assertIsNone(n._last_global_t, "must NOT stamp _last_global_t while sweep_queue has remaining sectors")
        self.assertEqual(n._gv_active["phase"], "scan")

        # Astra Probe #2a: stale cancelled result arriving while new Sector 1 spin is PENDING must NOT clear pending or finish GV!
        n._cur_t = 124.0
        n.action_kind = "scan"
        n.sweep_queue = []
        s1_req, s1_h, scan1_rf = self._fake_handles(status=4)
        n.pending = True
        n.goal = None
        n._req_future = s1_req
        n._gv_active["scan_req_future"] = s1_req
        _, _, stale_cancel_rf = self._fake_handles(status=5)
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))):
            n.result(stale_cancel_rf)
        self.assertTrue(n.pending, "stale cancel must NOT clear pending spin during GV scan")
        self.assertIsNone(n._last_global_t, "stale cancel during pending spin must NOT stamp _last_global_t")
        self.assertEqual(n._gv_active["phase"], "scan")

        # Astra Probe #2b: accept Sector 1 spin (active handle s1_h); stale cancel result MUST NOT wipe s1_h or finish GV!
        with patch.object(da.Autopilot, "accepted", lambda _s, f: (setattr(n, "pending", False), setattr(n, "goal", f.result()), f.result().get_result_async())):
            n.accepted(s1_req)
        self.assertIs(n.goal, s1_h)
        _, _, stale_cancel_rf2 = self._fake_handles(status=5)
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))):
            n.result(stale_cancel_rf2)
        self.assertIs(n.goal, s1_h, "stale cancel must NOT clear active spin handle during GV scan")
        self.assertIsNone(n._last_global_t, "stale cancel during active spin must NOT stamp _last_global_t")
        self.assertEqual(n._gv_active["phase"], "scan")

        # Astra Probe #1: Final sector finishes at t=130.000 s (scan_policy='sector', scan_dwell=0.500 s) ->
        # observe_until=130.500 s, so completion MUST wait for dwell to finish at 130.500 s (NOT stamp 130.000 s)!
        n._cur_t = 130.0
        n.action_kind = "scan"
        n.sweep_queue = []
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))):
            n.result(scan1_rf)
        self.assertAlmostEqual(n.observe_until, 130.5, places=3)
        self.assertIsNone(n._last_global_t, "must NOT stamp _last_global_t at 130.000 s before 0.5 s observation dwell finishes")
        self.assertEqual(n._gv_active["phase"], "scan")

        # At t=130.499 s dwell is still active -> still NOT stamped
        n._cur_t = 130.499
        self.assertFalse(n._maybe_finish_gv_scan())
        self.assertIsNone(n._last_global_t)

        # At t=130.500 s dwell completes -> NOW stamps 130.500 s!
        n._cur_t = 130.5
        self.assertTrue(n._maybe_finish_gv_scan())
        self.assertAlmostEqual(n._last_global_t, 130.5, places=3, msg="must stamp _last_global_t at scan+dwell completion")
        self.assertIsNone(n._gv_active)

        # At t=148.4 s (48.4 s after dispatch, 17.9 s < 18.0 s after dwell completion) -> GV MUST be blocked!
        n._cur_t = 148.4
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out_early = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], frontiers)
        self.assertIsNone(n.global_choice, "GV must remain on cooldown 17.9 s after dwell completion")
        self.assertTrue(np.allclose(out_early[0], frontiers[0]))

        # At t=148.5 s (18.0 s after dwell completion) -> GV is allowed again!
        n._cur_t = 148.5
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out_due = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], frontiers)
        self.assertIsNotNone(n.global_choice, "GV must become eligible once 18.0 s elapses after dwell completion")
        self.assertTrue(np.allclose(out_due[0], gv_cand[0][1]))

        # 2) Drive-by skip (no scan after nav) stamps immediately at nav completion (t=165.0 s)
        n._cur_t = 150.0
        _, _, nav_noscan_rf = self._dispatch_and_accept(n, (9.38, 2.59), kind="explore", status=4)
        n._cur_t = 165.0
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False), setattr(n, "need_scan", False))), \
             patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
            n.result(nav_noscan_rf)
        self.assertAlmostEqual(n._last_global_t, 165.0, places=3)
        self.assertIsNone(n._gv_active)

        # 3) Rejected GV nav stamps immediately at rejection time (t=190.0 s)
        n._cur_t = 190.0
        n.global_choice = (np.array([9.38, 2.59]), 3.0, 25)
        self._dispatch_and_accept(n, (9.38, 2.59), kind="explore", accepted=False)
        self.assertAlmostEqual(n._last_global_t, 190.0, places=3)
        self.assertIsNone(n._gv_active)

        # 4) Flag OFF: preserves legacy dispatch-time stamping (stamps 100.0 s at dispatch, not 130.0 s)
        n_off = self._make_node(cooldown_from_completion=False, max_consecutive=0, min_streak=0, late_cooldown_s=18.0)
        n_off._cur_t = 100.0
        n_off.global_choice = (np.array([9.38, 2.59]), 3.0, 25)
        _, _, off_rf = self._dispatch_and_accept(n_off, (9.38, 2.59), kind="explore", status=4)
        self.assertAlmostEqual(n_off._last_global_t, 100.0, places=3, msg="OFF must keep dispatch-time stamping")
        n_off._cur_t = 130.0
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n_off, "goal", None), setattr(n_off, "pending", False), setattr(n_off, "need_scan", False))), \
             patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
            n_off.result(off_rf)
        self.assertAlmostEqual(n_off._last_global_t, 100.0, places=3, msg="OFF must not re-stamp at completion")

    def test_gv_max_consecutive_guard_forces_frontier_and_allows_empty_frontiers(self):
        """After N=2 consecutive GVs with reachable frontiers remaining, next pick MUST be a frontier leg."""
        grid = np.zeros((10, 10), dtype=np.int8)
        frontiers = [np.array([17.0, 10.8]), np.array([16.5, 9.5])]
        gv_cand = [(50.0, np.array([9.38, 2.59]), 3.0, 25)]

        # Even with min_streak=0 and expired cooldown (>18 s), guard MUST trigger after 2 GVs!
        n = self._make_node(cooldown_from_completion=True, max_consecutive=2, min_streak=0, late_cooldown_s=18.0)
        n.local_radius = 3.0  # ensure guard also bypasses local_view and forces a true frontier leg!

        # GV #1
        n._cur_t = 100.0
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out1 = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], frontiers)
        self.assertIsNotNone(n.global_choice)
        _, _, rf1 = self._dispatch_and_accept(n, out1[0], kind="explore", status=4)
        n._cur_t = 120.0
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False), setattr(n, "need_scan", False))), \
             patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
            n.result(rf1)
        self.assertEqual(n._gv_consecutive, 1)

        # GV #2 (after cooldown expires at t=145.0 s)
        n._cur_t = 145.0
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out2 = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], frontiers)
        self.assertIsNotNone(n.global_choice)
        _, _, rf2 = self._dispatch_and_accept(n, out2[0], kind="explore", status=4)
        n._cur_t = 165.0
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False), setattr(n, "need_scan", False))), \
             patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
            n.result(rf2)
        self.assertEqual(n._gv_consecutive, 2)

        # Attempt GV #3 at t=200.0 s (cooldown long expired, min_streak=0) with frontiers remaining -> MUST pick frontier!
        n._cur_t = 200.0
        n.event.reset_mock()
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out3 = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], frontiers)
        self.assertIsNone(n.global_choice, "3rd consecutive GV must be blocked while reachable frontiers remain")
        self.assertIsNone(n.local_choice, "guard must not divert to local_view; next pick must be a frontier leg")
        self.assertTrue(np.allclose(out3[0], frontiers[0]))
        self.assertTrue(any(c.args and c.args[0] == "global_view_consecutive_guard" for c in n.event.call_args_list))

        # When NO reachable frontiers remain (points=[]), GV #3 IS allowed (never stalls tail search!)
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out_empty = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [])
        self.assertIsNotNone(n.global_choice, "GV must remain eligible when no reachable frontiers remain")
        self.assertTrue(np.allclose(out_empty[0], gv_cand[0][1]))
        n.global_choice = None

        # Fix A interaction: if the forced frontier leg is cancelled with zero progress, _gv_consecutive restores to 2!
        _, _, fr_cancel_rf = self._dispatch_and_accept(n, frontiers[0], kind="explore", status=5)
        self.assertEqual(n._gv_consecutive, 0)
        n.cancel_requested = True
        n._cur_t = 200.5
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))):
            n.result(fr_cancel_rf)
        self.assertEqual(n._gv_consecutive, 2, "zero-progress cancelled frontier must not clear max-consecutive-GV guard")

        # Real frontier leg succeeds -> resets _gv_consecutive to 0 -> GV is allowed again!
        n._cur_t = 205.0
        _, _, fr_ok_rf = self._dispatch_and_accept(n, frontiers[0], kind="explore", status=4)
        n._cur_t = 215.0
        n._cur_pose = (12.0, 7.0, 0.0)
        with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))), \
             patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
            n.result(fr_ok_rf)
        self.assertEqual(n._gv_consecutive, 0)
        n._cur_t = 225.0
        with patch.object(da, "local_camera_views", return_value=gv_cand):
            out_after = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (12.0, 7.0), [], frontiers)
        self.assertIsNotNone(n.global_choice, "GV must re-enable after a completed frontier leg")
        self.assertTrue(np.allclose(out_after[0], gv_cand[0][1]))

    def test_dev24_11_gv_sequence_replay_restores_explore_legs(self):
        """Replay of exact v11a.4 dev24_11 GV timing (20.9-34.4 s GVs, 18 s cooldown): v11a.4=0 explore; v11a.5 restores explore!"""
        grid = np.zeros((10, 10), dtype=np.int8)
        ne_frontiers = [np.array([16.8, 10.5]), np.array([17.2, 9.8])]
        # Real dev24_11 GV durations from v11a.4 events.jsonl (nav_s, scan_s): 20.9-34.4 s > 18.0 s cooldown!
        dev24_11_gv_durs = [
            (10.1, 10.8), (19.2, 10.6), (15.3, 10.5), (20.7, 13.7),
            (18.8, 9.1), (18.1, 11.8), (20.0, 9.8), (11.8, 11.3),
        ]

        def run_replay(cooldown_from_completion: bool, max_consecutive: int, min_streak: int):
            n = self._make_node(
                cooldown_from_completion=cooldown_from_completion,
                max_consecutive=max_consecutive,
                min_streak=min_streak,
                late_after_s=90.0,
                late_cooldown_s=18.0,
            )
            n._cur_t = 106.2  # exact time GV#1 fired in v11a.4 dev24_11 after last explore at 80.9 s
            n.frontier_streak = 7
            picks = []
            gv_idx = 0
            for step in range(12):
                gv_cand = [(50.0, np.array([9.0 + step * 0.4, 2.5]), 3.5, 24)]
                with patch.object(da, "local_camera_views", return_value=gv_cand):
                    chosen = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], ne_frontiers)
                is_gv = n.global_choice is not None and np.allclose(n.global_choice[0], chosen[0])
                picks.append("GV" if is_gv else "EXPLORE")
                _, _, rf = self._dispatch_and_accept(n, chosen[0], kind="explore", status=4)
                if is_gv:
                    nav_s, scan_s = dev24_11_gv_durs[gv_idx % len(dev24_11_gv_durs)]
                    gv_idx += 1
                    n._cur_t += nav_s
                    with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False), setattr(n, "need_scan", True))), \
                         patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
                        n.result(rf)
                    n._cur_t += scan_s
                    n.action_kind = "scan"
                    n.need_scan = False
                    _, _, srf = self._fake_handles(status=4)
                    with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False))):
                        n.result(srf)
                    n._cur_t += 0.5  # exact 0.5 s planning gap observed in dev24_11
                else:
                    n._cur_t += 11.0  # typical explore leg duration in dev24_11
                    n._cur_pose = (n._cur_pose[0] + 1.5, n._cur_pose[1] + 0.5, 0.0)
                    with patch.object(da.Autopilot, "result", lambda _s, f: (setattr(n, "goal", None), setattr(n, "pending", False), setattr(n, "need_scan", False))), \
                         patch.object(da.DemoAutopilot, "_handle_drive_by_arrival", lambda _s, k: None):
                        n.result(rf)
                    n._cur_t += 0.5
            return picks

        # Reproduce v11a.4 bug: 0 EXPLORE legs, 12/12 consecutive GVs!
        v11a4_picks = run_replay(cooldown_from_completion=False, max_consecutive=0, min_streak=0)
        self.assertEqual(v11a4_picks.count("EXPLORE"), 0, f"v11a.4 baseline should reproduce 0 explores, got {v11a4_picks}")
        self.assertEqual(v11a4_picks.count("GV"), 12)

        # v11a.5 with placeholder arm (min_streak=2, completion cooldown=True, max_consecutive=2): explores restored!
        v11a5_ms2 = run_replay(cooldown_from_completion=True, max_consecutive=2, min_streak=2)
        self.assertGreaterEqual(v11a5_ms2.count("EXPLORE"), 7, f"v11a.5 (ms=2) must restore explore legs: {v11a5_ms2}")
        self.assertGreaterEqual(v11a5_ms2.count("GV"), 2, f"v11a.5 (ms=2) must still interleave GVs: {v11a5_ms2}")
        self.assertNotIn(["GV", "GV", "GV"], [v11a5_ms2[i:i + 3] for i in range(len(v11a5_ms2) - 2)])

        # Even under min_streak=0, v11a.5 completion cooldown + max_consecutive=2 restores explore legs immediately!
        v11a5_ms0 = run_replay(cooldown_from_completion=True, max_consecutive=2, min_streak=0)
        self.assertEqual(v11a5_ms0[0], "GV")
        self.assertEqual(v11a5_ms0[1], "EXPLORE", f"completion cooldown must restore explore right after GV#1: {v11a5_ms0}")
        self.assertGreaterEqual(v11a5_ms0.count("EXPLORE"), 6, f"v11a.5 (ms=0) must restore explore legs: {v11a5_ms0}")
        self.assertNotIn(["GV", "GV", "GV"], [v11a5_ms0[i:i + 3] for i in range(len(v11a5_ms0) - 2)])

    def test_rejected_frontier_temp_excluded_and_guard_releases_in_both_stamp_modes(self):
        """Astra 10:00Z hold: repeated rejection of the same frontier must temp-exclude it and switch/release in BOTH stamp modes."""
        grid = np.zeros((10, 10), dtype=np.int8)
        f1 = np.array([17.0, 10.8])
        f2 = np.array([15.0, 9.2])
        gv_cand = [(50.0, np.array([9.38, 2.59]), 3.0, 25)]

        for completion_mode in (False, True):
            # Case 1: Two frontiers [f1, f2]; guard triggers after 2 GVs -> f1 rejected -> temp-excluded -> next pick is f2!
            n = self._make_node(
                cooldown_from_completion=completion_mode,
                max_consecutive=2,
                min_streak=0,
                late_after_s=90.0,
                late_cooldown_s=18.0,
            )
            # Use the REAL DemoAutopilot temp-block methods (no mock override)
            n._temp_goal_blocks = []
            n.failed_goal_cooldown_s = 120.0
            n.failed_goal_cooldown_radius_m = 1.5
            n._add_temp_goal_block = da.DemoAutopilot._add_temp_goal_block.__get__(n, da.DemoAutopilot)
            n._active_temp_zones = da.DemoAutopilot._active_temp_zones.__get__(n, da.DemoAutopilot)
            n._temp_blocked = da.DemoAutopilot._temp_blocked.__get__(n, da.DemoAutopilot)
            n._gv_consecutive = 2
            n._last_global_t = 120.0
            n._cur_t = 150.0

            with patch.object(da, "local_camera_views", return_value=gv_cand):
                out1 = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [f1, f2])
            self.assertIsNone(n.global_choice)
            self.assertTrue(np.allclose(out1[0], f1))

            # Reject f1!
            self._dispatch_and_accept(n, f1, kind="explore", accepted=False)
            self.assertTrue(n._temp_blocked(f1, n._cur_t), f"mode={completion_mode}: rejected f1 must be temp-blocked")
            self.assertEqual(n._gv_consecutive, 2)

            # Next pick with same raw [f1, f2] MUST skip temp-blocked f1 and select f2!
            n._cur_t = 151.0
            with patch.object(da, "local_camera_views", return_value=gv_cand):
                out2 = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [f1, f2])
            self.assertIsNone(n.global_choice)
            self.assertTrue(np.allclose(out2[0], f2), f"mode={completion_mode}: must switch to f2 instead of retrying f1")

            # Reject f2 as well -> all frontiers temp-blocked -> falls back cleanly to GV hub (NO 6x rejection loop!)
            self._dispatch_and_accept(n, f2, kind="explore", accepted=False)
            self.assertTrue(n._temp_blocked(f2, n._cur_t))
            n._cur_t = 152.0
            with patch.object(da, "local_camera_views", return_value=gv_cand):
                out3 = n._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [f1, f2])
            self.assertIsNotNone(n.global_choice, f"mode={completion_mode}: must fall back to GV hub once all frontiers are temp-blocked")
            self.assertTrue(np.allclose(out3[0], gv_cand[0][1]))

            # Case 2: Single frontier [f1] rejected -> temp-blocked immediately -> next pick is GV hub (max 1 rejection, never 6!)
            n2 = self._make_node(
                cooldown_from_completion=completion_mode,
                max_consecutive=2,
                min_streak=0,
                late_after_s=90.0,
                late_cooldown_s=18.0,
            )
            n2._temp_goal_blocks = []
            n2.failed_goal_cooldown_s = 0.0  # even if failed_goal_cooldown_s=0, fallback TTL still excludes rejected f1!
            n2.failed_goal_cooldown_radius_m = 0.85
            n2._add_temp_goal_block = da.DemoAutopilot._add_temp_goal_block.__get__(n2, da.DemoAutopilot)
            n2._active_temp_zones = da.DemoAutopilot._active_temp_zones.__get__(n2, da.DemoAutopilot)
            n2._temp_blocked = da.DemoAutopilot._temp_blocked.__get__(n2, da.DemoAutopilot)
            n2._gv_consecutive = 2
            n2._last_global_t = 120.0
            n2._cur_t = 150.0
            with patch.object(da, "local_camera_views", return_value=gv_cand):
                p1 = n2._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [f1])
            self.assertTrue(np.allclose(p1[0], f1))
            self._dispatch_and_accept(n2, f1, kind="explore", accepted=False)
            n2._cur_t = 151.0
            with patch.object(da, "local_camera_views", return_value=gv_cand):
                p2 = n2._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [f1])
            self.assertIsNotNone(n2.global_choice, f"mode={completion_mode}: single rejected frontier must release to GV hub")
            self.assertTrue(np.allclose(p2[0], gv_cand[0][1]))

            # Case 3: Belt-and-suspenders guard cap even if _temp_blocked is disabled -> releases after 2 rejects (never 6!)
            n3 = self._make_node(
                cooldown_from_completion=completion_mode,
                max_consecutive=2,
                min_streak=0,
                late_after_s=90.0,
                late_cooldown_s=18.0,
            )
            n3._gv_consecutive = 2
            n3._last_global_t = 120.0
            n3._cur_t = 150.0
            for rej_i in range(2):
                self._dispatch_and_accept(n3, f1, kind="explore", accepted=False)
                n3._cur_t += 1.0
            with patch.object(da, "local_camera_views", return_value=gv_cand):
                p_rel = n3._frontier_views(grid, 0.05, (0.0, 0.0, 0.0), (8.0, 4.0), [], [f1])
            self.assertIsNotNone(n3.global_choice, f"mode={completion_mode}: guard must release after 2 consecutive rejects")
            self.assertTrue(np.allclose(p_rel[0], gv_cand[0][1]))


if __name__ == "__main__":
    unittest.main()
