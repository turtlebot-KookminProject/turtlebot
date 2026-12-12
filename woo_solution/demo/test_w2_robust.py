"""Unit tests for W2 robustness & navigation efficiency improvements."""
import math
import os
import sys
import tempfile
import time
import unittest
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

from retrace import Trail, open_sector_escape_yaw, reverse_command


class RetraceV2Tests(unittest.TestCase):
    def test_trail_prune_back_removes_dead_end_tip(self):
        trail = Trail(0.15)
        for i in range(6):
            trail.add((i * 0.2, 0.0))
        self.assertEqual(len(trail.points), 6)
        removed = trail.prune_back(2)
        self.assertEqual(removed, 2)
        self.assertEqual(len(trail.points), 4)
        self.assertAlmostEqual(trail.points[-1][0], 0.6)
        # Never empties the last breadcrumb
        removed_all = trail.prune_back(100)
        self.assertEqual(removed_all, 3)
        self.assertEqual(len(trail.points), 1)

    def test_open_sector_escape_yaw_facing_wall_turns_to_open_corridor(self):
        # 360 rays, 1 deg apart, -pi .. pi: wall 0.40m in front (-90..+90 deg), wide open behind (3.5m)
        n = 360
        angle_min = -math.pi
        inc = 2.0 * math.pi / n
        ranges = []
        for i in range(n):
            a = angle_min + i * inc
            if abs(a) < math.radians(100):
                ranges.append(0.40)
            else:
                ranges.append(3.50)
        res = open_sector_escape_yaw(ranges, angle_min, inc, 0.12, 12.0)
        self.assertIsNotNone(res)
        yaw, clear = res
        self.assertGreater(abs(yaw), math.radians(120))
        self.assertGreaterEqual(clear, 2.5)

    def test_open_sector_escape_yaw_corner_picks_diagonal_exit(self):
        # Corner: walls on North (+y, +pi/2) and West (-x, pi), open toward SE (-pi/4)
        n = 360
        angle_min = -math.pi
        inc = 2.0 * math.pi / n
        ranges = []
        for i in range(n):
            a = angle_min + i * inc
            # distance to wall y=0.45 and wall x=-0.45
            d = 4.0
            if math.sin(a) > 1e-4:
                d = min(d, 0.45 / math.sin(a))
            if math.cos(a) < -1e-4:
                d = min(d, -0.45 / math.cos(a))
            ranges.append(d)
        res = open_sector_escape_yaw(ranges, angle_min, inc, 0.12, 12.0)
        self.assertIsNotNone(res)
        yaw, clear = res
        # Should point into open SE quadrant (-pi/2 .. 0)
        self.assertLess(yaw, 0.1)
        self.assertGreater(yaw, -math.pi / 2 - 0.1)
        self.assertGreaterEqual(clear, 2.5)

    def test_open_sector_escape_yaw_completely_boxed_returns_none(self):
        n = 360
        ranges = [0.35] * n
        res = open_sector_escape_yaw(ranges, -math.pi, 2.0 * math.pi / n, 0.12, 12.0, min_clear_m=0.50)
        self.assertIsNone(res)


class MakeParamsV2Tests(unittest.TestCase):
    def test_env_overrides_and_valid_path_bt(self):
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed in local python")
        from make_params import nav_params, prepare_transit

        env_patch = {
            "TB4_ROBOT_RADIUS": "0.245",
            "TB4_COST_SCALING": "3.1",
            "TB4_MIN_LOOKAHEAD_DIST": "0.35",
            "TB4_LOOKAHEAD_DIST": "0.44",
            "TB4_MAX_LOOKAHEAD_DIST": "0.70",
            "TB4_LOOKAHEAD_TIME": "1.25",
            "TB4_MIN_APPROACH_SPEED": "0.20",
            "TB4_APPROACH_SCALING_DIST": "0.22",
            "TB4_REGULATED_MIN_RADIUS": "0.45",
            "TB4_COST_SCALING_DIST": "0.25",
            "TB4_COST_SCALING_GAIN": "0.92",
            "TB4_COLLISION_TIME": "0.65",
            "TB4_PROGRESS_TIME_ALLOWANCE": "12.0",
            "TB4_FAILURE_TOLERANCE": "0.45",
            "TB4_TRANSIT_REPLAN_EXPIRY_S": "15.0",
            "TB4_BT_WAIT_S": "0.35",
            "TB4_BT_RETRIES": "1",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            cfg = nav_params(
                0.306, 0.73, 0.53,
                inflation_radius=0.45,
                nav2_stack="smac_rpp",
                adaptive_velocity=True,
                rotate_min_angle=0.90,
            )
            cs = cfg["controller_server"]["ros__parameters"]
            fp = cs["FollowPath"]
            self.assertAlmostEqual(cs["failure_tolerance"], 0.45)
            self.assertAlmostEqual(cs["progress_checker"]["movement_time_allowance"], 12.0)
            self.assertAlmostEqual(fp["min_lookahead_dist"], 0.35)
            self.assertAlmostEqual(fp["lookahead_dist"], 0.44)
            self.assertAlmostEqual(fp["max_lookahead_dist"], 0.70)
            self.assertAlmostEqual(fp["lookahead_time"], 1.25)
            self.assertAlmostEqual(fp["rotate_to_heading_min_angle"], 0.90)
            self.assertAlmostEqual(fp["min_approach_linear_velocity"], 0.20)
            self.assertAlmostEqual(fp["approach_velocity_scaling_dist"], 0.22)
            self.assertAlmostEqual(fp["regulated_linear_scaling_min_radius"], 0.45)
            self.assertAlmostEqual(fp["cost_scaling_dist"], 0.25)
            self.assertAlmostEqual(fp["cost_scaling_gain"], 0.92)
            self.assertAlmostEqual(fp["max_allowed_time_to_collision_up_to_carrot"], 0.65)
            self.assertTrue(fp["use_collision_detection"])
            self.assertAlmostEqual(cfg["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"], 0.245)

            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                nav_yaml = td_p / "nav2_demo.yaml"
                import yaml as _y
                nav_yaml.write_text(_y.safe_dump(cfg, sort_keys=False))
                _, transit_xml = prepare_transit(
                    td_p, nav_yaml, DEMO_DIR / "navigate_no_backup.xml",
                    prefer_unvisited=True, replan="valid-path", transit_xy_tolerance=0.23,
                )
                root = ET.parse(transit_xml).getroot()
                timer = root.find(".//PathExpiringTimer")
                self.assertIsNotNone(timer)
                self.assertEqual(timer.get("seconds"), "15.0")
                wait = root.find(".//Wait")
                self.assertEqual(wait.get("wait_duration"), "0.35")
                rec = root.find(".//RecoveryNode")
                self.assertEqual(rec.get("number_of_retries"), "1")


class DemoAutopilotRecoveryV2Tests(unittest.TestCase):
    def _make_node(self):
        try:
            from demo_autopilot import DemoAutopilot
        except ImportError:
            self.skipTest("ROS / autopilot dependencies not installed in local python")
        n = DemoAutopilot.__new__(DemoAutopilot)
        n.finished = False
        n.goal = None
        n.pending = False
        n.action_kind = None
        n.action_start = 0.0
        n.action_timeout = 45.0
        n.cancel_requested = False
        n.follow_path_handoff = None
        n.bumper_escape = None
        n._unlocated_bump = None
        n._bumper_cancel_hold = False
        n._backup_limited_at = -math.inf
        n.recovery_swept_handoff = False
        n.recovery_escape_v2 = True
        n.recovery_reverse_speed = 0.06
        n.recovery_reverse_timeout_s = 12.0
        n.recovery_start_blocked_min_m = 0.55
        n.recovery_position_only_retrace = True
        n.progress_strict_recede_m = 0.50
        n.progress_timeout = 15.0
        n.progress_gain = 0.25
        n.prog_best = 3.0
        n.prog_t = 0.0
        n.prog_cancelled = False
        n.goal_xy = (5.0, 0.0)
        n.goal_start_xy = (2.0, 0.0)
        n._prog_hist = deque([(0.0, 2.0, 0.0), (10.0, 1.0, 0.0)])
        n.no_progress = 0
        n.blocked = SimpleNamespace(add=Mock(return_value=1.0), zones=[])
        n.stuck = SimpleNamespace(failed=Mock(), reset=Mock())
        n.fast_escape = False
        n.reverse_max = 1.2
        n.retrace_distance = 1.5
        n.reposition_turn_radius = 0.245
        n.map_msg = object()
        n.trail = Trail(0.15)
        n.guard_radial = 0.33
        n.guard_rear = 1.0
        n.guard_front = 1.2
        n._guard_at = time.monotonic()
        n._latest_scan = None
        n._latest_scan_t = -math.inf
        n._collision = None
        n.event = Mock()
        n._send_recovery = Mock()
        n._publish_blocked = Mock()
        n.navigate = Mock()
        n.cancel = Mock()
        n._end_recovery = Mock()
        n.grid_info = Mock(return_value=(None, 0.05, (0.0, 0.0, 0.0)))
        n._reposition_spot = Mock(return_value=None)
        return n, DemoAutopilot

    def test_start_blocked_does_not_stop_at_030m_when_still_in_narrow_gap(self):
        n, cls = self._make_node()
        for i in range(6):
            n.trail.add((i * 0.2, 0.0))
        n.now = Mock(return_value=5.0)
        n._pose = Mock(return_value=(0.68, 0.0, 0.0))  # moved 0.32m from 1.0, still radial=0.33
        n.rec = dict(
            phase="reverse", why="start_blocked", t0=0.0,
            wps=[(0.8, 0.0), (0.6, 0.0), (0.4, 0.0), (0.2, 0.0)], i=1,
            start=(1.0, 0.0), start_radial=0.33,
            last_xy=(0.72, 0.0), last_yaw=0.0, last_move=4.5,
            last_trans_xy=(0.72, 0.0), last_trans_t=4.5,
            phase_t=0.0, sent=False, reposition_tried=False, open_sector_tried=False,
        )
        cls._recovery_tick(n)
        # Must keep reversing instead of stopping prematurely at 0.32m inside the 0.33m gap
        self.assertEqual(n.rec["phase"], "reverse")
        self.assertLess(n._send_recovery.call_args.args[0], 0.0)

    def test_reverse_translation_watchdog_breaks_spin_loop(self):
        n, cls = self._make_node()
        for i in range(5):
            n.trail.add((i * 0.2, 0.0))
        n.now = Mock(return_value=6.0)
        # Robot rotated yaw (so last_move stayed fresh) but did not translate for > 4.5s
        n._pose = Mock(return_value=(0.98, 0.0, 1.5))
        n.rec = dict(
            phase="reverse", why="start_blocked", t0=0.0,
            wps=[(0.8, 0.0), (0.6, 0.0)], i=0,
            start=(1.0, 0.0), start_radial=0.33,
            last_xy=(0.98, 0.0), last_yaw=1.2, last_move=5.8,
            last_trans_xy=(1.0, 0.0), last_trans_t=0.0,
            phase_t=0.0, sent=False, reposition_tried=False, open_sector_tried=False,
        )
        cls._recovery_tick(n)
        self.assertEqual(n.rec["phase"], "retrace")

    def test_empty_trail_falls_back_to_open_sector_escape(self):
        n, cls = self._make_node()
        n.now = Mock(return_value=2.0)
        n._pose = Mock(return_value=(0.0, 0.0, 0.0))
        # Wall in front, open behind
        inc = 2.0 * math.pi / 360
        ranges = [0.40 if abs(-math.pi + i * inc) < math.radians(100) else 3.0 for i in range(360)]
        n._latest_scan = SimpleNamespace(
            header=SimpleNamespace(frame_id="base_link"),
            ranges=ranges, angle_min=-math.pi, angle_increment=inc, range_min=0.12, range_max=12.0,
        )
        n._latest_scan_t = 1.5
        n.rec = dict(
            phase="retrace", why="start_blocked", t0=0.0, wps=[], i=0,
            start=(0.0, 0.0), start_radial=0.35,
            last_xy=(0.0, 0.0), last_yaw=0.0, last_move=1.9,
            last_trans_xy=(0.0, 0.0), last_trans_t=1.9,
            phase_t=0.0, sent=False, reposition_tried=False, open_sector_tried=False,
        )
        cls._recovery_tick(n)
        self.assertEqual(n.rec["phase"], "open_sector")
        self.assertEqual(n.rec["open_sub"], "turn")

    def test_open_sector_ignores_raised_obstacle_behind_but_blocks_ahead(self):
        import numpy as np
        n, cls = self._make_node()
        n.now = Mock(return_value=10.0)
        n._pose = Mock(return_value=(0.0, 0.0, 0.0))  # facing +x
        n.guard_front = 5.0
        n.guard_radial = 0.265
        # Raised obstacle behind/beside robot at (-0.10, 0.25) must NOT block escaping forward (+x)
        n._collision = SimpleNamespace(snapshot=Mock(return_value=np.array([[-0.10, 0.25, 0.30]], dtype=float)))
        n.rec = dict(
            phase="open_sector", open_sub="drive", why="start_blocked", t0=5.0, wps=[], i=0,
            start=(0.0, 0.0), drive_start=(0.0, 0.0), drive_start_radial=0.263, drive_t=9.5,
            escape_yaw=0.0, escape_clear_m=3.0,
            last_xy=(0.0, 0.0), last_yaw=0.0, last_move=9.9,
            last_trans_xy=(0.0, 0.0), last_trans_t=9.9, phase_t=8.0, sent=False,
        )
        cls._recovery_tick(n)
        n._end_recovery.assert_not_called()
        self.assertGreater(n._send_recovery.call_args.args[0], 0.0)

        # Raised obstacle strictly AHEAD in forward swept corridor (0.30, 0.05) MUST block forward creep
        n._send_recovery.reset_mock()
        n._collision = SimpleNamespace(snapshot=Mock(return_value=np.array([[0.30, 0.05, 0.30]], dtype=float)))
        cls._recovery_tick(n)
        n._end_recovery.assert_called_once()
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_blocked")

    def test_open_sector_scan_freshness_uses_ros_clock(self):
        n, cls = self._make_node()
        inc = 2.0 * math.pi / 360
        ranges = [3.0] * 360
        n._latest_scan = SimpleNamespace(
            header=SimpleNamespace(frame_id="base_link"),
            ranges=ranges, angle_min=-math.pi, angle_increment=inc, range_min=0.12, range_max=12.0,
        )
        n.now = Mock(return_value=100.0)
        n._latest_scan_t = 98.5  # 1.5s ROS age -> fresh
        self.assertIsNotNone(cls._open_sector_target(n, (0.0, 0.0, 0.0)))
        n._latest_scan_t = 97.5  # 2.5s ROS age -> stale
        self.assertIsNone(cls._open_sector_target(n, (0.0, 0.0, 0.0)))

    def test_watch_progress_cancels_when_receding_despite_motion(self):
        n, cls = self._make_node()
        n.goal = object()
        n.action_kind = "explore"
        # Robot moved 1.0m over 10s (net_disp >= 0.80), but AWAY from goal (d=4.0 > prog_best=3.0 + 0.5)
        cls._watch_progress(n, (1.0, 0.0, 0.0), 16.0)
        n.cancel.assert_called_once()
        self.assertTrue(n.prog_cancelled)

    def test_recovery_end_resets_last_nav_preventing_false_idle_escape(self):
        from collections import deque
        n, cls = self._make_node()
        n.idle_sec = 10.0
        n.idle_max = 4
        n.idle_escapes = 0
        n._idle_pairs = deque()
        n._idle_zero_scan_at = None
        n._reset_idle_evidence = lambda: (n._idle_pairs.clear(), setattr(n, "_idle_zero_scan_at", None))
        n._idle_evidence_live = Mock(return_value=False)
        n.blocked = SimpleNamespace(zones=[(8.5, -12.4, "no_progress"), (2.5, 5.0, "nav2_aborted"), (1.0, 2.0, "timeout")])
        n._temp_goal_blocks = [(8.5, -12.4, 300.0)]
        n.visited = [(1.0, 1.0)]
        n._publish_blocked = Mock()
        n.need_scan = False
        n.force_scan = False
        n.retrace_enabled = True
        n.goal = None
        n.pending = False
        # Reproduce d0ea1db run1 t=422.6s: last_nav stale from t=411.6s (11.0s >= idle_sec=10.0s)
        n.last_nav = 411.6
        n.rec = dict(t0=405.8, start=(-1.38, 3.11))
        cls._end_recovery(n, "retraced", (0.41, 3.84, 0.0), 422.6)
        self.assertAlmostEqual(n.last_nav, 422.6, places=2)
        cls._watch_idle(n, (0.41, 3.84, 0.0), 422.6)
        # Must NOT fire false idle_escape or drop blocked_zones!
        self.assertEqual(n.idle_escapes, 0)
        self.assertEqual(len(n.blocked.zones), 3)
        self.assertEqual(len(n._temp_goal_blocks), 1)

    def test_idle_relax_preserves_recent_no_progress_and_timeout_when_enabled(self):
        from collections import deque
        from blocked_zones import BlockedZones
        def _prep(preserve_s):
            n, cls = self._make_node()
            n.idle_sec = 10.0
            n.idle_max = 4
            n.idle_escapes = 0
            n.idle_relax_preserve_s = preserve_s
            n._idle_pairs = deque()
            n._idle_zero_scan_at = None
            n._reset_idle_evidence = lambda: (n._idle_pairs.clear(), setattr(n, "_idle_zero_scan_at", None))
            n._idle_evidence_live = Mock(return_value=False)
            n.blocked = BlockedZones(1.3, 1.15)
            n.blocked.add((8.5, -12.4), "no_progress", "explore", now=360.0)   # age 60s -> recent
            n.blocked.add((9.0, -11.0), "timeout", "explore", now=390.0)       # age 30s -> recent
            n.blocked.add((1.0, 2.0), "no_progress", "explore", now=200.0)     # age 220s -> stale
            n.blocked.add((2.5, 5.0), "nav2_aborted", "explore", now=400.0)    # nav2_aborted -> relaxable
            n.blocked.add((0.0, 0.0), "stuck", "stuck", now=100.0)             # stuck -> kept on n=1
            n._temp_goal_blocks = []
            n.visited = []
            n._publish_blocked = Mock()
            n.need_scan = False
            n.force_scan = False
            n.retrace_enabled = True
            n.goal = None
            n.pending = False
            n.last_nav = 400.0
            return n, cls

        # Default (preserve_s=0.0): unchanged legacy behavior — drops all no_progress/timeout/nav2_aborted
        n0, cls = _prep(0.0)
        cls._watch_idle(n0, (0.0, 0.0, 0.0), 420.0)
        self.assertEqual([z[2] for z in n0.blocked.zones], ["stuck"])

        # Flag enabled (preserve_s=180.0): n=1 keeps stuck + recent no_progress + recent timeout, drops stale & nav2_aborted
        n1, cls = _prep(180.0)
        cls._watch_idle(n1, (0.0, 0.0, 0.0), 420.0)
        self.assertEqual(sorted(z[2] for z in n1.blocked.zones), ["no_progress", "stuck", "timeout"])
        # Emergency n=3 relaxation still drops them so robot cannot be permanently trapped
        n1.idle_escapes = 2
        n1.last_nav = 400.0
        cls._watch_idle(n1, (0.0, 0.0, 0.0), 420.0)
        self.assertEqual(n1.blocked.zones, [])


class GoalClearanceQuantizationTests(unittest.TestCase):
    def _import_core(self):
        try:
            import numpy as np
            from scipy import ndimage
            osp_dir = DEMO_DIR.parent / "ws_src" / "osp_tb4"
            if str(osp_dir) not in sys.path:
                sys.path.insert(0, str(osp_dir))
            from osp_tb4.core import approach_goal, effective_goal_clearance, frontier_goals, world_to_cell
            from local_views import frontier_goals_outside, marker_pull_goal
            return np, ndimage, approach_goal, effective_goal_clearance, frontier_goals, frontier_goals_outside, marker_pull_goal, world_to_cell
        except ImportError:
            self.skipTest("numpy/scipy/osp_tb4 not installed in local python")

    def test_effective_goal_clearance_adds_half_cell(self):
        _, _, _, eff_fn, _, _, _, _ = self._import_core()
        self.assertAlmostEqual(eff_fn(0.36, 0.05, True), 0.385, places=5)
        self.assertAlmostEqual(eff_fn(0.34, 0.05, True), 0.365, places=5)
        self.assertAlmostEqual(eff_fn(0.36, 0.05, False), 0.360, places=5)

    def test_approach_goal_shifts_off_thin_leg_and_falls_back_in_tight_alcove(self):
        np, ndimage, approach_goal, _, _, _, _, world_to_cell = self._import_core()
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((100, 100), dtype=np.int8)
        # Single thin leg at cell (50, 50) = (2.525, 2.525); target at (1.725, 2.525), normal +x
        grid[50, 50] = 100
        occ_dist = ndimage.distance_transform_edt(grid < 65) * res
        robot = (3.5, 2.525)
        target = (1.725, 2.525)
        # Desired at standoff=1.1 from target along +x is (2.825, 2.525), exactly 6 cells (0.30m) from leg!
        g_old = approach_goal(grid, res, origin, robot, target, standoff=1.1, surface_normal=(1.0, 0.0))
        g_new = approach_goal(grid, res, origin, robot, target, standoff=1.1, surface_normal=(1.0, 0.0),
                              goal_clearance=0.36, quantization_pad=True)
        self.assertIsNotNone(g_old)
        self.assertIsNotNone(g_new)
        r_old, c_old = world_to_cell(g_old, res, origin)
        r_new, c_new = world_to_cell(g_new, res, origin)
        self.assertLessEqual(occ_dist[r_old, c_old], 0.355)
        self.assertGreater(occ_dist[r_new, c_new], 0.385)

        # Tight corridor (0.70m wide = 14 free cells -> centerline max occ_dist = 0.35m) still falls back cleanly!
        tight = np.full((80, 80), 100, dtype=np.int8)
        tight[33:47, 10:70] = 0  # 14 free cells = 0.70m wide; centerline row 40 has occ_dist=0.35m
        g_tight = approach_goal(tight, res, origin, (2.5, 2.0), (1.0, 2.0), standoff=1.0,
                                surface_normal=(1.0, 0.0), goal_clearance=0.36, quantization_pad=True)
        self.assertIsNotNone(g_tight)

    def test_frontier_goals_reject_062m_pinch_keep_doorway_and_fallback(self):
        np, ndimage, _, _, frontier_goals, frontier_goals_outside, _, world_to_cell = self._import_core()
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.full((120, 120), 100, dtype=np.int8)
        # Main open room
        grid[20:100, 20:65] = 0
        # Narrow 0.65m dead-end pinch (13 free cells -> max occ_dist = 0.35m) with unknown at tip
        grid[25:38, 65:95] = 0
        grid[25:38, 95:105] = -1
        # Wide open frontier on north side of room
        grid[95:105, 30:55] = -1
        occ_dist = ndimage.distance_transform_edt(grid < 65) * res
        robot = (2.0, 2.5)
        pts_strict = frontier_goals_outside([], grid, res, origin, robot, goal_clearance=0.34, quantization_pad=True)
        self.assertTrue(len(pts_strict) > 0)
        for p in pts_strict:
            r, c = world_to_cell(p, res, origin)
            self.assertGreater(occ_dist[r, c], 0.365)
        pts_core = frontier_goals(grid, res, origin, robot, goal_clearance=0.34, quantization_pad=True)
        self.assertTrue(len(pts_core) > 0)
        for p in pts_core:
            r, c = world_to_cell(p, res, origin)
            self.assertGreater(occ_dist[r, c], 0.365)

        # If ONLY the 0.65m pinch has unknown: allow_fallback=True still finds it, allow_fallback=False drops it
        grid[95:105, 30:55] = 100
        pts_fb = frontier_goals_outside([], grid, res, origin, robot, goal_clearance=0.34, quantization_pad=True, allow_fallback=True)
        self.assertTrue(len(pts_fb) > 0)
        pts_nofb = frontier_goals_outside([], grid, res, origin, robot, goal_clearance=0.34, quantization_pad=True, allow_fallback=False)
        self.assertEqual(len(pts_nofb), 0)

    def test_marker_pull_goal_respects_quantized_clearance_with_fallback(self):
        np, ndimage, _, _, _, _, marker_pull_goal, world_to_cell = self._import_core()
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((100, 100), dtype=np.int8)
        grid[50, 40] = 100  # obstacle right in front of marker at (2.025, 2.525)
        occ_dist = ndimage.distance_transform_edt(grid < 65) * res
        goal = marker_pull_goal(grid, res, origin, (4.2, 2.525), (1.0, 2.525), min_gain=0.5, min_clear=0.8,
                                goal_clearance=0.36, quantization_pad=True)
        self.assertIsNotNone(goal)
        r, c = world_to_cell(goal[0], res, origin)
        self.assertGreater(occ_dist[r, c], 0.385)

    def test_frontier_goal_mask_clearance_041_primary_and_034_quantized_floor(self):
        np, ndimage, _, _, _, _, _, world_to_cell = self._import_core()
        try:
            from demo_autopilot import DemoAutopilot
        except ImportError:
            self.skipTest("ROS / autopilot dependencies not installed in local python")
        n = DemoAutopilot.__new__(DemoAutopilot)
        n.local_choice = n.pull_choice = n.global_choice = n.furniture_choice = None
        n.surface_route = None
        n.perimeter = None
        n.batch = None
        n.furniture_ends = None
        n.face_coverage = False
        n.blocked = SimpleNamespace(zones=[])
        n.visits = None
        n.frontier_split_span = 0.0
        n.min_frontier_cells = 3
        n.frontier_goal_clearance = 0.34
        n.goal_clearance_quantization_pad = True
        n.frontier_goal_mask_clearance = True
        n.scan_clearance = 0.41
        n.virtual_clearance = 0.44
        n.clearance_relaxed = 0
        n.map_version = 1
        n._clear_cache = None
        n.bumps = []
        n.room_ring_pts = []
        n.bump_walls = None
        n.now = Mock(return_value=10.0)
        n._marker_pull = Mock(return_value=None)
        n._restricting = Mock(return_value=False)
        n._prefer_interior = lambda pts: pts
        n._frontier_views = lambda g, r, o, rob, vis, pts: pts
        n._active_end_filter = Mock(return_value=None)
        n._end_filter_weights_fn = Mock(return_value=None)
        n._active_temp_zones = Mock(return_value=[])
        n.end_filter = None

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        # 1) Open room + 0.78m mid corridor (occ_dist up to 0.39m) + 0.65m tight pinch (max 0.35m)
        grid = np.full((120, 120), 100, dtype=np.int8)
        grid[20:100, 20:65] = 0
        grid[25:41, 65:95] = 0       # 16 free cells = 0.80m wide -> centerline 0.40m (passes 0.365 floor, fails 0.41)
        grid[25:41, 95:105] = -1
        grid[60:73, 65:95] = 0       # 13 free cells = 0.65m wide -> centerline 0.35m (fails BOTH 0.41 and 0.365)
        grid[60:73, 95:105] = -1
        grid[95:105, 30:55] = -1     # wide open frontier (>= 0.41m)
        occ_dist = ndimage.distance_transform_edt(grid < 65) * res
        robot = (2.0, 2.5)
        pts1 = DemoAutopilot._frontier_then_local(n, grid, res, origin, robot, [])
        self.assertTrue(len(pts1) > 0)
        self.assertEqual(n.clearance_relaxed, 0)
        for p in pts1:
            r, c = world_to_cell(p, res, origin)
            self.assertGreaterEqual(occ_dist[r, c], 0.405)

        # 2) Close wide frontier -> falls back cleanly to 0.80m corridor (>= 0.365m floor), skips 0.65m pinch!
        grid[95:105, 30:55] = 100
        n.map_version = 2
        pts2 = DemoAutopilot._frontier_then_local(n, grid, res, origin, robot, [])
        self.assertTrue(len(pts2) > 0)
        self.assertEqual(n.clearance_relaxed, 1)
        for p in pts2:
            r, c = world_to_cell(p, res, origin)
            self.assertGreater(occ_dist[r, c], 0.365)

        # 3) Close 0.80m corridor too -> ONLY closed 0.65m dead-end pinch left (capped by wall at 0.50m) -> REJECTED!
        grid[25:41, 95:105] = 100
        n.map_version = 3
        pts3 = DemoAutopilot._frontier_then_local(n, grid, res, origin, robot, [])
        self.assertEqual(len(pts3), 0)

        # 4) Synthetic 0.70m open doorway/corridor leading into deep unknown (reproducing verifier aisle probe!):
        # Pass 1 (0.41) & Pass 2 (0.365) yield 0, Pass 3 doorway-passage fallback MUST find the reachable frontier
        # even when 22 earlier poses in the corridor were already visited!
        aisle = np.full((80, 120), 100, dtype=np.int8)
        aisle[33:47, 5:60] = 0       # 14 free cells = 0.70m wide corridor (max occ_dist = 0.35m)
        aisle[33:47, 60:115] = -1    # deep unexplored corridor/room beyond (> 2.5m unknown)
        n.map_version = 4
        n.clearance_relaxed = 0
        prior_22 = [(0.4 + 0.08 * k, 2.0) for k in range(22)]
        pts_aisle = DemoAutopilot._frontier_then_local(n, aisle, res, origin, (0.6, 2.0), prior_22)
        self.assertGreaterEqual(len(pts_aisle), 1)
        self.assertEqual(n.clearance_relaxed, 1)

    def test_through_passage_global_strict_priority_box_clearance_and_swept_slits(self):
        np, ndimage, _, _, _, frontier_goals_outside, _, world_to_cell = self._import_core()
        from compact_lookback import point_to_occupied_box_clearance
        from local_views import through_passage_mask
        try:
            from demo_autopilot import DemoAutopilot
        except ImportError:
            self.skipTest("ROS / autopilot dependencies not installed in local python")
        n = DemoAutopilot.__new__(DemoAutopilot)
        n.local_choice = n.pull_choice = n.global_choice = n.furniture_choice = None
        n.surface_route = None
        n.perimeter = None
        n.batch = None
        n.furniture_ends = None
        n.face_coverage = False
        n.blocked = SimpleNamespace(zones=[])
        n.visits = None
        n.frontier_split_span = 0.0
        n.min_frontier_cells = 8  # exact arms_hc_combo.json value!
        n.frontier_goal_clearance = 0.34
        n.goal_clearance_quantization_pad = True
        n.frontier_goal_mask_clearance = True
        n.frontier_through_passage_allow = True
        n.frontier_through_passage_min_clearance = 0.31
        n.scan_clearance = 0.41
        n.virtual_clearance = 0.44
        n.clearance_relaxed = 0
        n.map_version = 1
        n._clear_cache = None
        n.bumps = []
        n.room_ring_pts = []
        n.bump_walls = None
        n.raised = None
        n.now = Mock(return_value=10.0)
        n._marker_pull = Mock(return_value=None)
        n._restricting = Mock(return_value=False)
        n._prefer_interior = lambda pts: pts
        n._frontier_views = lambda g, r, o, rob, vis, pts: pts
        n._active_end_filter = Mock(return_value=None)
        n._end_filter_weights_fn = Mock(return_value=None)
        n._active_temp_zones = Mock(return_value=[])
        n.end_filter = None

        res = 0.05
        origin = (0.0, 0.0, 0.0)
        robot = (2.0, 2.5)

        def _base_grid(with_open_strict: bool = True):
            g = np.full((160, 160), 100, dtype=np.int8)
            g[20:120, 20:70] = 0
            if with_open_strict:
                g[120:145, 30:60] = -1          # wide open strict frontier (>= 0.41 m)
            # 1) Genuine 0.65m through-aisle (13 free rows 38..50 -> center row 44 y=2.225m, box_clr=0.325m)
            g[38:51, 70:97] = 0
            g[38:51, 97:145] = -1
            # 2) Closed 0.65m dead-end pinch (only 0.45m unknown before solid wall)
            g[64:77, 70:97] = 0
            g[64:77, 97:106] = -1
            # 3) Wall-crack / hollow chairbay shadow (1-cell gap + 0.30m hollow box)
            g[90:103, 70:96] = 0
            g[96, 96] = -1
            g[92:98, 97:115] = -1
            return g

        # (A) VERIFIER HOLD #3 — GLOBAL STRICT PRIORITY:
        # When BOTH a strict >= 0.41m frontier AND an open 0.65m through-aisle exist,
        # ONLY the strict >= 0.41m frontier may be returned (never displaced or outranked by narrow!).
        grid_both = _base_grid(with_open_strict=True)
        pts_strict_only = DemoAutopilot._frontier_then_local(n, grid_both, res, origin, robot, [])
        self.assertEqual(n.clearance_relaxed, 0)
        self.assertEqual(len(pts_strict_only), 1, f"expected strict-only, got {pts_strict_only}")
        self.assertGreater(float(pts_strict_only[0][1]), 5.0)

        # (B) Once ZERO strict/floor frontiers remain, Pass 3 admits ONLY the open 0.65m through-aisle
        # (rejecting both the dead-end pinch and wall-crack/hollow chairbay), with box_clr = 0.325m >= 0.31m!
        grid_open = _base_grid(with_open_strict=False)
        n.map_version = 2
        n.clearance_relaxed = 0
        pts_open = DemoAutopilot._frontier_then_local(n, grid_open, res, origin, robot, [])
        self.assertEqual(n.clearance_relaxed, 1)
        self.assertEqual(len(pts_open), 1, f"expected open aisle only, got {pts_open}")
        tp_pt = pts_open[0]
        self.assertAlmostEqual(float(tp_pt[1]), 2.225, delta=0.06)
        bclr = float(point_to_occupied_box_clearance(np.array([tp_pt]), grid_open, res, origin)[0])
        self.assertGreaterEqual(bclr, 0.31)
        self.assertAlmostEqual(bclr, 0.325, places=3)

        # (C) VERIFIER HOLD #2 — SLITS / PILLAR OBSTRUCTION:
        # Two occupied pillars inside the 0.65m passage leaving three 0.15m (3-cell) slits
        # (rows 38..40 free, pillar 41..42, 43..45 free, pillar 46..47, 48..50 free)
        # MUST be blocked by the full swept robot-width corridor test!
        grid_slits = grid_open.copy()
        grid_slits[41:43, 102:104] = 100
        grid_slits[46:48, 102:104] = 100
        n.map_version = 3
        pts_slits = DemoAutopilot._frontier_then_local(n, grid_slits, res, origin, robot, [])
        self.assertEqual(len(pts_slits), 0, f"slit-obstructed passage must be rejected, got {pts_slits}")

        # (D) VERIFIER HOLD #1 — CONTINUOUS CELL-EDGE SUB-FLOOR REJECTION:
        # Narrowing the passage mouth with occupied protrusions at row 44 ± 6 (rows 38, 50) cols 97..100:
        # cell-center EDT at (44, 95) is hypot(6, 2)*0.05 = 0.3162 m (>= 0.31),
        # but continuous occupied-square edge clearance is hypot(5.5, 1.5)*0.05 = 0.28504 m (< 0.31) -> REJECTED!
        grid_sub = grid_open.copy()
        grid_sub[38, 95:102] = 100
        grid_sub[50, 95:102] = 100
        # Verify exact verifier geometry on (44, 95) = (4.775, 2.225)
        occ_edt_sub = ndimage.distance_transform_edt(grid_sub < 65) * res
        self.assertAlmostEqual(float(occ_edt_sub[44, 93]), math.hypot(6, 2) * res, places=4)
        self.assertAlmostEqual(
            float(point_to_occupied_box_clearance(np.array([[93 * res + 0.025, 44 * res + 0.025]]), grid_sub, res, origin)[0]),
            math.hypot(5.5, 1.5) * res,
            places=4,
        )
        # Keep passage narrowed across entire mouth (cols 93..102) so every frontier cell has box_clr < 0.31m
        grid_sub[38, 93:102] = 100
        grid_sub[50, 93:102] = 100
        n.map_version = 4
        pts_sub = DemoAutopilot._frontier_then_local(n, grid_sub, res, origin, robot, [])
        self.assertEqual(len(pts_sub), 0, f"sub-floor passage (<0.31m cell-edge) must be rejected, got {pts_sub}")

        # (E) Temp/blocked zone on open 0.65m passage MUST suppress it cleanly
        n._active_temp_zones = Mock(return_value=[(float(tp_pt[0]), float(tp_pt[1]), "temp_block", 1.3)])
        n.map_version = 5
        pts_blk = DemoAutopilot._frontier_then_local(n, grid_open, res, origin, robot, [])
        self.assertEqual(len(pts_blk), 0)
        n._active_temp_zones = Mock(return_value=[])

        # (F) Raised crossbar blocking the 0.65m passage MUST reject it via through_passage_grid
        aug = grid_open.copy()
        aug[38:51, 82:85] = 100
        n.raised = SimpleNamespace(cells={(0, 0)}, augment=Mock(return_value=aug))
        n.map_version = 6
        pts_raised = DemoAutopilot._frontier_then_local(n, grid_open, res, origin, robot, [])
        self.assertEqual(len(pts_raised), 0)
        n.raised = None

        # (G) Synthetic 0.70m corridor with 22 prior visits + min_frontier_cells=8 MUST still admit >= 1 frontier
        aisle70 = np.full((80, 120), 100, dtype=np.int8)
        aisle70[33:47, 5:60] = 0
        aisle70[33:47, 60:115] = -1
        n.map_version = 7
        n.clearance_relaxed = 0
        prior_22 = [(0.4 + 0.08 * k, 2.0) for k in range(22)]
        pts_70 = DemoAutopilot._frontier_then_local(n, aisle70, res, origin, (0.6, 2.0), prior_22)
        self.assertGreaterEqual(len(pts_70), 1)
        self.assertEqual(n.clearance_relaxed, 1)
        self.assertGreaterEqual(
            float(point_to_occupied_box_clearance(np.array([pts_70[0]]), aisle70, res, origin)[0]), 0.31
        )

        # (H) Direct frontier_goals_outside strict-first cascade + no merging across narrow bridges
        g2 = np.full((120, 140), 100, dtype=np.int8)
        g2[20:100, 20:60] = 0
        g2[20:100, 80:120] = 0
        g2[60:95, 25:58] = -1
        g2[60:95, 82:115] = -1
        g2[45:58, 58:82] = 0
        g2[58:62, 58:82] = -1
        pts_split = frontier_goals_outside(
            [], g2, res, origin, (2.0, 2.0),
            goal_clearance=0.34, quantization_pad=True, allow_fallback=False,
            through_passage_clearance=0.31,
        )
        self.assertGreaterEqual(len(pts_split), 2)
        self.assertTrue(any(float(p[0]) < 3.0 for p in pts_split))
        self.assertTrue(any(float(p[0]) > 4.0 for p in pts_split))
        self.assertFalse(bool(through_passage_mask(np.array([[4.75, 4.825]]), grid_open, res, origin)[0]))


class RecoveryEscapeV3Tests(unittest.TestCase):
    def _make_v3_node(self):
        t = DemoAutopilotRecoveryV2Tests()
        n, cls = t._make_node()
        n.recovery_escape_v3 = True
        n._start_blocked_spots = deque(maxlen=6)
        n._recovery_fail_spots = deque(maxlen=8)
        n._last_reached_goal = None
        n._last_aborted_goal = None
        n.recoveries = 0
        n.bump_recoveries = 0
        n.unblocks = 0
        n.sweep_queue = deque()
        n._reset_idle_evidence = Mock()
        n._end_furniture_dwell = Mock()
        n._end_perimeter_dwell = Mock()
        n.transit = None
        n.weak_holder = None
        return n, cls

    def test_open_sector_v3_centers_corridor_respects_raised_and_avoids_failed_yaw(self):
        # Reproduce 2c5d780 run7 w3 pinch: west_wall 0.41m to left, chairbay_w3 0.31m to right,
        # north (+0.35 rad) clear for 1.15m, south (-2.79 rad) clear for 3.0m.
        n_rays = 360
        angle_min = -math.pi
        inc = 2.0 * math.pi / n_rays
        corridor_yaw = 0.35  # north centerline in base_link frame
        ranges = []
        for i in range(n_rays):
            a = angle_min + i * inc
            rel = math.remainder(a - corridor_yaw, 2.0 * math.pi)
            c, s = math.cos(rel), math.sin(rel)
            d = 4.0
            if s > 1e-4:
                d = min(d, 0.41 / s)   # west_wall on left (+0.41m)
            elif s < -1e-4:
                d = min(d, 0.31 / (-s))  # chairbay_w3 on right (-0.31m)
            if c > 1e-4:
                d = min(d, 1.15 / c)   # chairbay_w4 1.15m north
            ranges.append(d)
        # Centered v3 must pick nearby NORTH centerline (~+0.35 rad), NOT 160 deg south!
        res = open_sector_escape_yaw(ranges, angle_min, inc, 0.12, 12.0, center_corridor=True)
        self.assertIsNotNone(res)
        self.assertLess(abs(math.remainder(res[0] - corridor_yaw, 2.0 * math.pi)), 0.25)

        # Adding a raised obstacle dead ahead in north corridor forces it to pick centered SOUTH instead!
        res_raised = open_sector_escape_yaw(
            ranges, angle_min, inc, 0.12, 12.0,
            extra_pts=[(0.30 * math.cos(corridor_yaw), 0.30 * math.sin(corridor_yaw))],
            center_corridor=True,
        )
        self.assertIsNotNone(res_raised)
        south_yaw = math.remainder(corridor_yaw + math.pi, 2.0 * math.pi)
        self.assertLess(abs(math.remainder(res_raised[0] - south_yaw, 2.0 * math.pi)), 0.25)

        # Avoiding north yaw also forces it to pick south!
        res_avoid = open_sector_escape_yaw(
            ranges, angle_min, inc, 0.12, 12.0,
            avoid_yaws=[res[0]], center_corridor=True,
        )
        self.assertIsNotNone(res_avoid)
        self.assertGreater(abs(math.remainder(res_avoid[0] - res[0], 2.0 * math.pi)), 0.55)

    def test_v3_reverse_does_not_abort_mid_alignment_turn(self):
        n, cls = self._make_v3_node()
        # Trail lies north (+y), robot starts facing north (yaw=+1.18) -> rear must rotate ~155 deg first
        wps = [(0.0, 0.2), (0.0, 0.5), (0.0, 0.8)]
        n.rec = dict(
            phase="reverse", why="start_blocked", t0=0.0, wps=wps, i=0,
            start=(0.0, 0.0), start_radial=0.315,
            last_xy=(0.0, 0.0), last_yaw=1.18, last_move=0.0,
            last_trans_xy=(0.0, 0.0), last_trans_t=0.0,
            phase_t=0.0, sent=False, reposition_tried=False, open_sector_tried=False,
        )
        yaw = 1.18
        saw_reverse_v = False
        for step in range(1, 75):
            t = step * 0.1
            n.now = Mock(return_value=t)
            n._pose = Mock(return_value=(0.0, 0.0, yaw))
            n._send_recovery.reset_mock()
            cls._recovery_tick(n)
            self.assertEqual(n.rec["phase"], "reverse", f"prematurely exited reverse at t={t:.1f}s yaw={yaw:.2f}")
            args = n._send_recovery.call_args.args
            v_cmd, w_cmd = (args[0], args[1]) if len(args) >= 2 else (0.0, 0.0)
            if v_cmd < 0:
                saw_reverse_v = True
                break
            # Simulate Isaac's actual 0.34 rad/s turning rate
            yaw = math.remainder(yaw + max(-0.34, min(0.34, w_cmd)) * 0.1, 2.0 * math.pi)
        self.assertTrue(saw_reverse_v, "v3 reverse must finish aligning and command v < 0")

    def test_v3_open_sector_turn_timeout_never_blind_drives_into_obstacle(self):
        n, cls = self._make_v3_node()
        n._latest_scan = None  # no alternate scan so retry ends cleanly
        n.now = Mock(return_value=15.0)
        # Robot still 1.25 rad off escape_yaw after turn timeout -> MUST NOT switch to open_sub="drive"!
        n._pose = Mock(return_value=(0.0, 0.0, 0.0))
        n.rec = dict(
            phase="open_sector", open_sub="turn", why="start_blocked", t0=0.0, wps=[], i=0,
            start=(0.0, 0.0), escape_yaw=1.25, escape_clear_m=3.0, open_init_err=2.7,
            last_xy=(0.0, 0.0), last_yaw=0.0, last_move=14.5,
            last_trans_xy=(0.0, 0.0), last_trans_t=14.5, phase_t=0.0, sent=False,
            avoid_yaws=[], open_sector_retried=False, escalated_rev_tried=False, spot_fail_count=0,
        )
        cls._recovery_tick(n)
        n._end_recovery.assert_called_once()
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_blocked")
        self.assertNotEqual(n.rec.get("open_sub"), "drive")

    def test_v3_escalates_after_two_fails_blocks_goal_region_and_tries_direct_reverse(self):
        n, cls = self._make_v3_node()
        n.blocked = SimpleNamespace(add=Mock(return_value=1.0), zones=[])
        n._last_reached_goal = (16.38, 3.31, "explore", 233.0)
        # Record 2 failed open_sector_blocked recoveries at (16.30, 2.96)
        n._recovery_fail_spots.append((16.30, 2.96, 258.0, -1.57, "open_sector_blocked"))
        n._recovery_fail_spots.append((16.30, 2.96, 277.0, -1.57, "open_sector_blocked"))
        n.now = Mock(return_value=285.0)
        n._pose = Mock(return_value=(16.30, 2.96, 1.18))
        cls._start_recovery(n, "start_blocked", (16.30, 2.96, 1.18), 285.0)
        self.assertTrue(n.rec["escalated"])
        self.assertEqual(n.rec["spot_fail_count"], 2)
        # Blocked BOTH the stuck spot (widened to r=1.5 on >=2 fails) AND the offending nearby explore goal (r=1.3)!
        whys = {z[2]: z[3] for z in n.blocked.zones}
        self.assertEqual(whys.get("start_blocked"), 1.5)
        self.assertEqual(whys.get("start_blocked_goal"), 1.3)

        # In retrace with no reverse progress & scan boxed in front -> skips Nav2 and escalates to direct slow reverse!
        n.rec["phase"] = "retrace"
        n.rec["wps"] = []
        n.rec["reverse_moved"] = 0.0
        n._latest_scan = None
        n.guard_rear = 1.2
        n.guard_radial = 0.31
        n._guard_at = time.monotonic()
        cls._recovery_tick(n)
        self.assertEqual(n.rec["phase"], "escalated_reverse")
        n.navigate.assert_not_called()

        # Next tick in escalated_reverse commands sacred -0.06 m/s straight reverse
        n._send_recovery.reset_mock()
        n.now = Mock(return_value=285.5)
        cls._recovery_tick(n)
        self.assertAlmostEqual(n._send_recovery.call_args.args[0], -0.06, places=3)
        self.assertAlmostEqual(n._send_recovery.call_args.args[1], 0.0, places=3)

    def test_v3_quantized_collision_memory_stops_0235m_point_in_both_forward_and_reverse(self):
        import numpy as np
        from raised_costmap import CollisionMemory
        n, cls = self._make_v3_node()
        # Reproduce verifier probe: robot at (0.0, 0.017, 0.0), real two-frame 5cm CollisionMemory
        # with raised point at raw_xy_base = (+0.225, +0.235) -> y=0.252 rounds to cell centre 0.275 -> lat=0.258m!
        pose_fwd = (0.0, 0.017, 0.0)
        cm_fwd = CollisionMemory(z_min=0.20, cell=0.05)
        raw_fwd = np.array([[0.225, 0.017 + 0.235, 0.30]], dtype=float)
        cm_fwd.observe(1.0, raw_fwd, np.array([0.0, 0.017, 0.25]), np.eye(3), None, None, 3.0)
        cm_fwd.observe(1.2, raw_fwd, np.array([0.0, 0.017, 0.25]), np.eye(3), None, None, 3.0)
        snap_fwd = cm_fwd.snapshot(1.3, pose_fwd[:2], 0.0)
        self.assertEqual(len(snap_fwd), 1)
        self.assertAlmostEqual(float(snap_fwd[0, 1] - pose_fwd[1]), 0.258, places=3)

        n._collision = cm_fwd
        n.now = Mock(return_value=1.3)
        n._pose = Mock(return_value=pose_fwd)
        n.guard_front = 5.0
        n.guard_rear = 5.0
        n.guard_radial = 0.50
        n._guard_at = time.monotonic()
        n._latest_scan = None
        n.rec = dict(
            phase="open_sector", open_sub="drive", why="start_blocked", t0=0.0, wps=[], i=0,
            start=pose_fwd[:2], drive_start=pose_fwd[:2], drive_start_radial=0.50, drive_t=1.0,
            escape_yaw=0.0, escape_clear_m=3.0, open_init_err=0.0,
            last_xy=pose_fwd[:2], last_yaw=0.0, last_move=1.2,
            last_trans_xy=pose_fwd[:2], last_trans_t=1.2, phase_t=0.5, sent=False,
            avoid_yaws=[], failed_yaws=[], open_sector_retried=True, escalated_rev_tried=True,
            spot_fail_count=0, escalated=False,
        )
        cls._recovery_tick(n)
        # MUST stop (empty _send_recovery() call, zero velocity!), never +0.08 m/s!
        self.assertEqual(n._send_recovery.call_args.args, ())
        n._end_recovery.assert_called_once()
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_blocked")

        # Symmetric reverse check: raw_xy_base = (-0.225, +0.235) -> cell centre (-0.225, +0.258)!
        cm_rev = CollisionMemory(z_min=0.20, cell=0.05)
        raw_rev = np.array([[-0.225, 0.017 + 0.235, 0.30]], dtype=float)
        cm_rev.observe(1.0, raw_rev, np.array([0.0, 0.017, 0.25]), np.eye(3), None, None, 3.0)
        cm_rev.observe(1.2, raw_rev, np.array([0.0, 0.017, 0.25]), np.eye(3), None, None, 3.0)
        snap_rev = cm_rev.snapshot(1.3, pose_fwd[:2], 0.0)
        self.assertAlmostEqual(float(snap_rev[0, 1] - pose_fwd[1]), 0.258, places=3)
        n._collision = cm_rev
        n._send_recovery.reset_mock()
        n._end_recovery.reset_mock()
        n.rec = dict(
            phase="escalated_reverse", why="start_blocked", t0=0.0, wps=[], i=0,
            start=pose_fwd[:2], esc_rev_start=pose_fwd[:2], esc_rev_start_radial=0.50,
            last_xy=pose_fwd[:2], last_yaw=0.0, last_move=1.2,
            last_trans_xy=pose_fwd[:2], last_trans_t=1.2, phase_t=1.0, sent=False,
        )
        cls._recovery_tick(n)
        # MUST stop (empty _send_recovery() call, zero velocity!), never -0.06 m/s!
        self.assertEqual(n._send_recovery.call_args.args, ())
        n._end_recovery.assert_called_once()
        self.assertEqual(n._end_recovery.call_args.args[0], "escalated_reverse_blocked")

    def test_v3_turn_timeout_rejects_018_rad_residual_error_never_drives(self):
        n, cls = self._make_v3_node()
        n._latest_scan = None
        n.now = Mock(return_value=15.0)
        # Residual heading error 0.18 rad (inside old 0.14-0.25 loophole) at turn timeout -> MUST NOT drive!
        n._pose = Mock(return_value=(0.0, 0.0, 0.0))
        n.rec = dict(
            phase="open_sector", open_sub="turn", why="start_blocked", t0=0.0, wps=[], i=0,
            start=(0.0, 0.0), escape_yaw=0.18, escape_clear_m=3.0, open_init_err=1.5,
            last_xy=(0.0, 0.0), last_yaw=0.0, last_move=14.8,
            last_trans_xy=(0.0, 0.0), last_trans_t=14.8, phase_t=0.0, sent=False,
            avoid_yaws=[], failed_yaws=[], open_sector_retried=False, escalated_rev_tried=False,
            spot_fail_count=0, escalated=False,
        )
        cls._recovery_tick(n)
        n._end_recovery.assert_called_once()
        self.assertEqual(n._end_recovery.call_args.args[0], "open_sector_blocked")
        self.assertNotEqual(n.rec.get("open_sub"), "drive")

    def test_v3_persistent_spot_escalation_caps_indefinite_start_blocked_loops(self):
        n, cls = self._make_v3_node()
        n.started = 0.0
        n.limit = 600.0
        n.retrace_enabled = True
        n.max_recoveries = 4
        n.force_recovery_at = -1.0
        n.forced = False
        n.instant_aborts = 2
        n.unblocks = 3
        n.last_status = 0.0
        n.last_nav = 0.0
        n._last_start_blocked_time = 260.0
        n.rec = None
        n.stuck = SimpleNamespace(update=Mock(), stuck=Mock(return_value=None), reset=Mock())
        n._watch_progress = Mock()
        n._watch_idle = Mock()
        n._trim_virtual_near_robot = Mock()
        n.report = Mock()
        n._pose = Mock(return_value=(16.30, 2.96, 1.18))
        n.now = Mock(return_value=300.0)
        # 3 prior failed recoveries recorded at (16.30, 2.96) with multiple tried yaws persisted
        n._recovery_fail_spots.append((16.30, 2.96, 250.0, (-1.57, 1.50), "open_sector_blocked"))
        n._recovery_fail_spots.append((16.30, 2.96, 270.0, (0.20,), "open_sector_blocked"))
        n._recovery_fail_spots.append((16.30, 2.96, 290.0, (-0.50,), "escalated_reverse_blocked"))
        # 4th start_blocked at same exhausted spot within 90s MUST be suppressed (no infinite loop!)
        cls._watch_dead_end(n)
        self.assertIsNone(n.rec)
        self.assertEqual(n.instant_aborts, 0)
        whys = {z[2]: z[3] for z in n.blocked.zones}
        self.assertEqual(whys.get("start_blocked_exhausted"), 1.8)
        sup_evs = [c for c in n.event.call_args_list if c.args and c.args[0] == "start_blocked_suppressed"]
        self.assertEqual(len(sup_evs), 1)

        # Once robot moves > 0.65m away to a new spot, start_blocked works normally again!
        n.instant_aborts = 2
        n._pose = Mock(return_value=(15.0, 2.96, 1.18))
        n.now = Mock(return_value=305.0)
        cls._watch_dead_end(n)
        self.assertIsNotNone(n.rec)
        self.assertEqual(n.rec["why"], "start_blocked")


if __name__ == "__main__":
    unittest.main()
