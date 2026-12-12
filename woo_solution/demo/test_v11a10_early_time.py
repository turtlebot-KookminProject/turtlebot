"""Unit tests for v11a.10 early-phase time options (code-level flags, legacy-preserving defaults):
  1. M2 head_on_view nav gate: `compact_lookback_nav_gate_mode` in {'or' (default), 'and'}.
  2. arrival_face timeout: arm-configurable `arrival_face_max_turn_s` + `arrival_face_turn_overhead_s`
     pre-skip (both in arrival_face.choose/select and DemoAutopilot._arrival_turn).
  3. GV lock-in breakers audit fixes: `_gv_active` scan-phase cleanup on `navigate()` preemption,
     `_is_stale_result_future` scoping, and `_rollback_frontier_streak` restoring `_gv_consecutive`
     even when `frontier_streak_rollback=False`.
  4. `explore_drive_by_min_rays` separate from `coverage_drive_by_min_rays` and `drive_by_scan_min_rays`.
"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
WS_SRC_DIR = DEMO_DIR.parent / "ws_src"
for p in (DEMO_DIR, WS_SRC_DIR / "autopilot_package", WS_SRC_DIR / "osp_tb4"):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import arrival_face
from osp_tb4.core import VisibilityPlanner

try:
    import rclpy
    import demo_autopilot as da
    HAS_ROS = True
except ImportError:
    rclpy = None
    da = None
    HAS_ROS = False


class TestV11a10ArrivalFacePure(unittest.TestCase):
    """Pure geometry tests (no ROS2 required) for Item 2 arrival_face overhead pre-skip."""

    def test_choose_default_overhead_zero_preserves_legacy_and_overhead_preskips_doomed_turns(self):
        # Single unseen cell at bearing +70 deg (1.2217 rad), distance 1.0 m, facing robot.
        ang70 = math.radians(70.0)
        p70 = np.array([[math.cos(ang70), math.sin(ang70)]], dtype=float)
        n70 = -p70.copy()
        pose = (0.0, 0.0, 0.0)

        # At scan_w=0.53 rad/s and budget=3.0 s: 1.2217 / 0.53 = 2.305 s <= 3.0 s
        # Legacy default overhead_s=0.0 MUST still choose it!
        res_legacy = arrival_face.choose(
            p70, n70, pose, cell=0.15, radius=1.9, speed=0.53, budget=3.0, edge=22.0, fx_size=93.7,
        )
        self.assertIsNotNone(res_legacy)
        self.assertAlmostEqual(res_legacy[0], ang70, places=3)

        # With overhead_s=1.2 s: 2.305 + 1.2 = 3.505 s > 3.0 s -> MUST pre-skip (return None)!
        res_preskip = arrival_face.choose(
            p70, n70, pose, cell=0.15, radius=1.9, speed=0.53, budget=3.0, edge=22.0, fx_size=93.7,
            overhead_s=1.2,
        )
        self.assertIsNone(res_preskip, "Doomed 70 deg turn (3.51 s > 3.0 s budget) must be pre-skipped")

        # Raising arrival_face_max_turn_s=5.0 s makes the same turn feasible again (3.51 s <= 5.0 s)!
        res_budget5 = arrival_face.choose(
            p70, n70, pose, cell=0.15, radius=1.9, speed=0.53, budget=5.0, edge=22.0, fx_size=93.7,
            overhead_s=1.2,
        )
        self.assertIsNotNone(res_budget5)
        self.assertAlmostEqual(res_budget5[0], ang70, places=3)

        # When overhead_s >= budget -> returns None cleanly
        self.assertIsNone(
            arrival_face.choose(
                p70, n70, pose, cell=0.15, radius=1.9, speed=0.53, budget=1.2, edge=22.0, fx_size=93.7,
                overhead_s=1.2,
            )
        )

    def test_choose_falls_back_to_smaller_feasible_face_when_larger_face_exceeds_budget(self):
        # Patch A (3 cells) at +75 deg (doomed at budget=3.0, overhead=1.2: 1.309/0.53 + 1.2 = 3.67 s > 3.0 s)
        # Patch B (1 cell) at -40 deg (feasible: 0.698/0.53 + 1.2 = 2.52 s <= 3.0 s)
        a75 = math.radians(75.0)
        c75 = np.array([math.cos(a75), math.sin(a75)])
        t75 = np.array([-math.sin(a75), math.cos(a75)])
        pts_a = [c75 + s * 0.16 * t75 for s in (-1, 0, 1)]
        ns_a = [-c75 for _ in pts_a]

        a40 = math.radians(-40.0)
        p40 = np.array([math.cos(a40), math.sin(a40)])
        pts = np.array(pts_a + [p40], dtype=float)
        ns = np.array(ns_a + [-p40], dtype=float)

        # Without overhead: prefers larger 3-cell Patch A at +75 deg
        res0 = arrival_face.choose(
            pts, ns, (0.0, 0.0, 0.0), cell=0.15, radius=1.9, speed=0.53, budget=3.0, edge=22.0, fx_size=93.7,
            overhead_s=0.0,
        )
        self.assertIsNotNone(res0)
        self.assertGreater(res0[0], math.radians(60.0))
        self.assertEqual(res0[2], 3)

        # With overhead_s=1.2: skips doomed Patch A and cleanly picks feasible Patch B at -40 deg!
        res1 = arrival_face.choose(
            pts, ns, (0.0, 0.0, 0.0), cell=0.15, radius=1.9, speed=0.53, budget=3.0, edge=22.0, fx_size=93.7,
            overhead_s=1.2,
        )
        self.assertIsNotNone(res1)
        self.assertAlmostEqual(res1[0], a40, places=2)
        self.assertEqual(res1[2], 1)


@unittest.skipUnless(HAS_ROS, "ROS2/DemoAutopilot runtime required")
class TestV11a10DemoAutopilotOptions(unittest.TestCase):
    """Tests covering all 4 v11a.10 code-level options on DemoAutopilot."""

    def test_item1_compact_lookback_nav_gate_mode_or_vs_and(self):
        def make_node(gate_mode="or", after_s=120.0, after_conf=1, only_last=False, elapsed=50.0, confirmed=0):
            n = da.DemoAutopilot.__new__(da.DemoAutopilot)
            n.compact_lookback_enabled = True
            n.finished = False
            n.rec = None
            n.started = 100.0
            n.now = lambda: 100.0 + elapsed
            n.target_count = 3
            n.tracks = {i: {"confirmed": True} for i in range(confirmed)}
            n.compact_lookback_max_turns = 12
            n._compact_lookback_turn_count = 0
            n.compact_lookback_turn_all_phases = True
            n.compact_lookback_only_last_marker = only_last
            n.compact_lookback_max_nav = 8
            n._compact_lookback_nav_count = 0
            n.compact_lookback_nav_after_s = after_s
            n.compact_lookback_nav_after_confirmed = after_conf
            n.compact_lookback_nav_gate_mode = gate_mode
            return n

        # Legacy 'or' mode (default): either condition unlocks head_on_view
        self.assertFalse(make_node("or", 120.0, 1, elapsed=60.0, confirmed=0)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("or", 120.0, 1, elapsed=60.0, confirmed=1)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("or", 120.0, 1, elapsed=120.0, confirmed=0)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("or", 120.0, 1, elapsed=150.0, confirmed=2)._compact_lookback_active(for_turn=False))

        # New 'and' mode: BOTH elapsed >= after_s AND confirmed >= after_conf required when both > 0!
        self.assertFalse(make_node("and", 180.0, 2, elapsed=100.0, confirmed=2)._compact_lookback_active(for_turn=False))
        self.assertFalse(make_node("and", 180.0, 2, elapsed=200.0, confirmed=1)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("and", 180.0, 2, elapsed=180.0, confirmed=2)._compact_lookback_active(for_turn=False))

        # 'and' mode with only one positive threshold never deadlocks on the zero threshold
        self.assertFalse(make_node("and", 180.0, 0, elapsed=179.9, confirmed=0)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("and", 180.0, 0, elapsed=180.0, confirmed=0)._compact_lookback_active(for_turn=False))
        self.assertFalse(make_node("and", 0.0, 2, elapsed=10.0, confirmed=1)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("and", 0.0, 2, elapsed=10.0, confirmed=2)._compact_lookback_active(for_turn=False))
        self.assertTrue(make_node("and", 0.0, 0, elapsed=5.0, confirmed=0)._compact_lookback_active(for_turn=False))

        # turn_in_place (for_turn=True) remains unaffected by nav gate mode
        self.assertTrue(make_node("and", 180.0, 2, elapsed=20.0, confirmed=0)._compact_lookback_active(for_turn=True))

    def test_item2_arrival_face_select_and_arrival_turn_preskip_guard(self):
        # 1) arrival_face.select reads arrival_turn_overhead_s from node
        # Wall north-northeast of robot at y=+0.70 m, x in [+0.15, +0.95] m -> bearing ~ +52 deg (~0.91 rad):
        # At scan_w=0.53: 0.91/0.53 = 1.72 s <= 3.0 s; let's use +68 deg (~1.19 rad) -> 1.19/0.53 = 2.25 s!
        # With overhead_s=0.0: 2.25 s <= 3.0 s (selected); with overhead_s=1.2: 3.45 s > 3.0 s (pre-skipped!).
        g = np.zeros((100, 100), np.int8)
        g[64, 52:62] = 100  # x in [0.10, 0.60], y=+0.70 -> centroid (0.325, 0.70) -> bearing ~ +65 deg (1.13 rad)
        vis = VisibilityPlanner()
        rule = SimpleNamespace(min_edge_px=0, size=0.15)
        n = SimpleNamespace(
            grid_info=lambda: (g, 0.05, (-2.5, -2.5, 0.0)),
            camera_k=np.diag([1018.0, 1018.0, 1.0]),
            seen_size_m=0.05,
            size_min=0.15,
            arrival_range=1.9,
            scan_w=0.53,
            arrival_budget=3.0,
            arrival_turn_overhead_s=0.0,
            raised=None,
            visibility=vis,
            incidence=rule,
            tiers=None,
        )
        # ~1.13 rad / 0.53 = 2.13 s <= 3.0 s -> selected when overhead=0.0
        self.assertIsNotNone(arrival_face.select(n, (0.0, 0.0, 0.0)))
        # With overhead_s=1.2 -> 2.13 + 1.2 = 3.33 s > 3.0 s -> pre-skipped!
        n.arrival_turn_overhead_s = 1.2
        self.assertIsNone(arrival_face.select(n, (0.0, 0.0, 0.0)))
        # Increasing arrival_budget=5.0 -> 3.33 s <= 5.0 s -> selected!
        n.arrival_budget = 5.0
        self.assertIsNotNone(arrival_face.select(n, (0.0, 0.0, 0.0)))

        # 2) DemoAutopilot._arrival_turn belt-and-suspenders guard logs arrival_face_skipped and sends NO Spin!
        node = da.DemoAutopilot.__new__(da.DemoAutopilot)
        node.goal = None
        node.pending = False
        node.camera_k = np.diag([1018.0, 1018.0, 1.0])
        node.map_msg = object()
        node.spin = SimpleNamespace(server_is_ready=lambda: True)
        node._arrival_priority = lambda: False
        node._pose = lambda: (0.0, 0.0, 0.0)
        node.scan_w = 0.53
        node.arrival_budget = 3.0
        node.arrival_turn_overhead_s = 1.2
        events = []
        node.event = lambda name, **kw: events.append((name, kw))

        with patch.object(arrival_face, "select", return_value=(1.30, [0.5, 1.0], 5)), \
             patch.object(da.Autopilot, "send") as mock_send:
            node._arrival_turn()
        mock_send.assert_not_called()
        skip_evs = [kw for nm, kw in events if nm == "arrival_face_skipped"]
        self.assertEqual(len(skip_evs), 1)
        self.assertEqual(skip_evs[0]["reason"], "exceeds_budget")
        self.assertGreater(skip_evs[0]["est_seconds"], 3.0)

        # Within budget -> sends Spin normally
        events.clear()
        with patch.object(arrival_face, "select", return_value=(0.75, [1.0, 0.7], 5)), \
             patch.object(da.Autopilot, "send") as mock_send:
            node._arrival_turn()
        self.assertEqual(mock_send.call_count, 1)
        self.assertTrue(any(nm == "arrival_face" for nm, _ in events))

    def test_item3_gv_lockin_breakers_scan_preempt_and_rollback_without_streak_flag(self):
        # 1) Bug 3a: marker approach calling navigate() while _gv_active is in phase='scan' closes GV episode
        #    cleanly (stamping _last_global_t) and never causes _is_stale_result_future to swallow approach result!
        n = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n.global_view_cooldown_from_completion = True
        n._last_global_t = None
        spin_rf = object()
        approach_rf = object()
        n._gv_active = dict(phase="scan", scan_req_future=None, scan_handle=object(), scan_res_future=spin_rf)
        n.goal = object()
        n.pending = False
        n._active_res_future = approach_rf
        n._active_goal_handle = n.goal
        n._nflb_nav_req = None
        n.action_kind = "approach"
        # Even before navigate() runs, _is_stale_result_future must NOT drop an approach callback due to GV scan!
        self.assertFalse(n._is_stale_result_future(approach_rf))

        # And dispatching navigate(..., kind='approach') must close _gv_active & stamp completion time!
        n.now = lambda: 142.5
        n._pose = lambda: (2.0, 2.0, 0.0)
        n._idle_pairs = []
        n._idle_since = None
        n._strike_at = None
        n.fast_escape = False
        n._allowed = lambda xy: (True, None)
        n.blocked = SimpleNamespace(blocks=lambda xy: False)
        n.tiers = None
        n.visited = []
        n.goal_start_xy = None
        n.goal_xy = None
        n._prog_hist = da.deque()
        n.prog_best = n.prog_t = None
        n.prog_cancelled = False
        n.last_nav = 0.0
        n.started = 0.0
        n.limit = 600.0
        n.target_count = 3
        n.tracks = {}
        n.pulls = SimpleNamespace(active=None, next=None, pending=None)
        n.pull_choice = None
        n.surface_route = None
        n.perimeter = None
        n.perimeter_choice = None
        n.furniture_choice = None
        n.compact_lookback_choice = None
        n._nflb_choice = None
        n.local_choice = None
        n.global_choice = None
        n._face_choices = {}
        n.face_coverage = False
        n.face_views = False
        n.scan_policy = "off"
        n.weave = False
        n.plan = {}
        n._publish_plan = lambda: None
        n.sweep_queue = []
        n.transit = None
        n.transit_tree = None
        n.near_sector = None
        n.visits = None
        n.map_msg = None
        n.raised = None
        n.camera_k = None
        n.event = lambda *a, **k: None
        n._req_future = None
        n._gv_consecutive = 1
        with patch.object(da.Autopilot, "navigate", lambda _s, *a, **k: None):
            n.navigate((3.0, 2.0), 0.0, "approach")
        self.assertIsNone(n._gv_active, "Preempting GV scan with navigate() must close _gv_active")
        self.assertAlmostEqual(n._last_global_t, 142.5, places=3)

        # 2) Bug 3b: _rollback_frontier_streak restores _gv_consecutive even when frontier_streak_rollback=False!
        n2 = da.DemoAutopilot.__new__(da.DemoAutopilot)
        n2.frontier_streak_rollback = False
        n2.frontier_streak = 3
        n2._gv_consecutive = 0
        n2._rollback_frontier_streak(prev_gv_consec=2)
        self.assertEqual(n2.frontier_streak, 3, "frontier_streak unchanged when frontier_streak_rollback=False")
        self.assertEqual(n2._gv_consecutive, 2, "_gv_consecutive MUST restore even when frontier_streak_rollback=False")

        # When frontier_streak_rollback=True, restores BOTH
        n2.frontier_streak_rollback = True
        n2._gv_consecutive = 0
        n2._rollback_frontier_streak(prev_gv_consec=2)
        self.assertEqual(n2.frontier_streak, 2)
        self.assertEqual(n2._gv_consecutive, 2)

        # 3) has_frontiers condition on global_view_max_consecutive
        n2.global_view_max_consecutive = 2
        n2._gv_guard_frontier_rejects = 0
        self.assertTrue(n2._gv_consecutive_guard_active(has_frontiers=True))
        self.assertFalse(n2._gv_consecutive_guard_active(has_frontiers=False))

    def test_item4_explore_drive_by_min_rays_independent_of_coverage_and_default(self):
        def run_arrival(kind, n_outside, *, base_min=4, cov_min=3, exp_min=-1):
            node = da.DemoAutopilot.__new__(da.DemoAutopilot)
            node.drive_by_mode = "adaptive"
            node.drive_by_explore_scan = True
            node.drive_by_scan_min_rays = base_min
            node.coverage_drive_by_min_rays = cov_min
            node.explore_drive_by_min_rays = exp_min
            node.coverage_skip_arrival_face = True
            node.arrival_enabled = False
            node.force_scan = False
            node.need_scan = True
            node._arrival_scan_kind = None
            node.map_msg = object()
            node.near_sector = None
            node._pose = lambda: (0.0, 0.0, 0.0)
            node.grid_info = lambda: (np.zeros((10, 10), dtype=np.int8), 0.05, (0.0, 0.0, 0.0))
            node.scan_half_fov = lambda: math.radians(28.0)
            # n_outside rays at +90 deg (outside +-28 deg FOV) + 2 forward rays at 0 deg
            rays = np.array([math.pi / 2.0] * n_outside + [0.0, 0.0], dtype=float)
            node._novel = lambda g, xy: rays
            node._handle_drive_by_arrival(kind)
            return bool(node.need_scan)

        # Default exp_min=-1: explore falls back to drive_by_scan_min_rays=4
        self.assertFalse(run_arrival("explore", 3, base_min=4, cov_min=3, exp_min=-1))
        self.assertTrue(run_arrival("explore", 4, base_min=4, cov_min=3, exp_min=-1))

        # Separate explore_drive_by_min_rays=8: suppresses explore at 4..7 rays, triggers at >=8
        self.assertFalse(run_arrival("explore", 4, base_min=4, cov_min=3, exp_min=8))
        self.assertFalse(run_arrival("explore", 7, base_min=4, cov_min=3, exp_min=8))
        self.assertTrue(run_arrival("explore", 8, base_min=4, cov_min=3, exp_min=8))

        # Coverage leg completely unaffected by explore_drive_by_min_rays=8!
        self.assertTrue(run_arrival("coverage", 3, base_min=4, cov_min=3, exp_min=8))
        self.assertFalse(run_arrival("coverage", 2, base_min=4, cov_min=3, exp_min=8))
        # Even when coverage_drive_by_min_rays=-1 (falls back to base_min=4), explore_drive_by_min_rays=8 never leaks
        self.assertTrue(run_arrival("coverage", 4, base_min=4, cov_min=-1, exp_min=8))

        # explore_drive_by_min_rays=0 scans whenever any ray exists (even 0 outside rays)
        self.assertTrue(run_arrival("explore", 0, base_min=14, cov_min=-1, exp_min=0))

    def test_ros2_node_default_params_overrides_and_validation(self):
        import json
        import tempfile
        import yaml

        def _boot(params_dict):
            if rclpy.ok():
                rclpy.shutdown()
            td = tempfile.TemporaryDirectory()
            p = dict(output_dir=td.name, autostart=False)
            p.update(params_dict)
            ap_yaml = Path(td.name) / "v11a10_params.yaml"
            ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
            rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
            return td, da.DemoAutopilot()

        # 1) Default instantiation preserves exact legacy behavior
        td1 = node_def = None
        try:
            td1, node_def = _boot({})
            self.assertEqual(node_def.compact_lookback_nav_gate_mode, "or")
            self.assertAlmostEqual(node_def.arrival_budget, 4.0)
            self.assertAlmostEqual(node_def.arrival_turn_overhead_s, 0.0)
            self.assertEqual(node_def.global_view_late_interleave_min_streak, 0)
            self.assertFalse(node_def.global_view_cooldown_from_completion)
            self.assertEqual(node_def.global_view_max_consecutive, 0)
            self.assertEqual(node_def.explore_drive_by_min_rays, -1)
        finally:
            if node_def is not None:
                node_def.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td1 is not None:
                td1.cleanup()

        # 2) Explicit parameter overrides work via ROS 2 param file & appear in run_args.json startup telemetry
        td2 = node_ov = None
        try:
            td2, node_ov = _boot({
                "structure_pair_retire": True,
                "compact_lookback_nav_gate_mode": "and",
                "compact_lookback_nav_after_s": 180.0,
                "compact_lookback_nav_after_confirmed": 2,
                "compact_lookback_max_nav": 8,
                "arrival_face_yaw": True,
                "arrival_face_max_turn_s": 5.0,
                "arrival_face_turn_overhead_s": 1.2,
                "global_view_late_after_s": 90.0,
                "global_view_late_interleave_min_streak": 1,
                "global_view_cooldown_from_completion": True,
                "global_view_max_consecutive": 2,
                "explore_drive_by_min_rays": 8,
            })
            self.assertEqual(node_ov.compact_lookback_nav_gate_mode, "and")
            self.assertAlmostEqual(node_ov.compact_lookback_nav_after_s, 180.0)
            self.assertEqual(node_ov.compact_lookback_nav_after_confirmed, 2)
            self.assertEqual(node_ov.compact_lookback_max_nav, 8)
            self.assertAlmostEqual(node_ov.arrival_budget, 5.0)
            self.assertAlmostEqual(node_ov.arrival_turn_overhead_s, 1.2)
            self.assertAlmostEqual(node_ov.global_late_after_s, 90.0)
            self.assertEqual(node_ov.global_view_late_interleave_min_streak, 1)
            self.assertTrue(node_ov.global_view_cooldown_from_completion)
            self.assertEqual(node_ov.global_view_max_consecutive, 2)
            self.assertEqual(node_ov.explore_drive_by_min_rays, 8)
            args_path = Path(td2.name) / "run_args.json"
            self.assertTrue(args_path.is_file(), "DemoAutopilot must write run_args.json startup telemetry")
            logged = json.loads(args_path.read_text(encoding="utf-8"))
            self.assertEqual(logged["compact_lookback_nav_gate_mode"], "and")
            self.assertAlmostEqual(float(logged["compact_lookback_nav_after_s"]), 180.0)
            self.assertEqual(logged["compact_lookback_nav_after_confirmed"], 2)
            self.assertEqual(logged["compact_lookback_max_nav"], 8)
            self.assertAlmostEqual(float(logged["arrival_face_max_turn_s"]), 5.0)
            self.assertAlmostEqual(float(logged["arrival_face_turn_overhead_s"]), 1.2)
            self.assertAlmostEqual(float(logged["global_view_late_after_s"]), 90.0)
            self.assertEqual(logged["global_view_late_interleave_min_streak"], 1)
            self.assertTrue(logged["global_view_cooldown_from_completion"])
            self.assertEqual(logged["global_view_max_consecutive"], 2)
            self.assertEqual(logged["explore_drive_by_min_rays"], 8)
        finally:
            if node_ov is not None:
                node_ov.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            if td2 is not None:
                td2.cleanup()

        # 3) Load the real v11a.10 arms_hc_combo.json on top of improved_profile.bash defaults
        #    (proving arm overrides take precedence over arrival_face_max_turn_s=3.0 & emit exact run_args.json)
        import os
        import subprocess
        arm_path = None
        for cand in (
            DEMO_DIR / "../../../arms_hc_combo.json",
            DEMO_DIR / "../../../../candidates/arms_hc_combo.json",
            Path(os.environ.get("TB4_COMBO_ARMS_JSON", "")) if os.environ.get("TB4_COMBO_ARMS_JSON") else None,
        ):
            if cand is not None and cand.resolve().is_file():
                arm_path = cand.resolve()
                break
        if arm_path is not None:
            arm = json.loads(arm_path.read_text(encoding="utf-8"))[0]
            prof_out = subprocess.check_output(
                [
                    "bash", "-lc",
                    f'export TB4_RGB_RES=720 TB4_RESEARCH_PROFILE="{arm["research_profile"]}"; '
                    f'source "{DEMO_DIR / "improved_profile.bash"}"; printf %s "$TB4_AUTOPILOT_PARAMS"',
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            merged = json.loads(prof_out)
            self.assertAlmostEqual(float(merged["arrival_face_max_turn_s"]), 3.0)
            merged.update({
                "visit_map_input": "/map",
                "reposition_turn_radius": 0.245,
                "corner_footprint_radius": 0.245,
                "raised_exclusion_radius": 0.265,
                "max_angular": float(arm["max_w"]),
                "scan_angular": float(arm["scan_w"]),
            })
            merged.update(arm["overrides"])
            node_arm = None
            with tempfile.TemporaryDirectory() as td_arm_name:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                    p_arm = dict(output_dir=td_arm_name, autostart=False)
                    p_arm.update(merged)
                    ap_arm_yaml = Path(td_arm_name) / "v11a10_arm_params.yaml"
                    ap_arm_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p_arm}}), encoding="utf-8")
                    rclpy.init(args=["--ros-args", "--params-file", str(ap_arm_yaml)])
                    node_arm = da.DemoAutopilot()
                    run_args_file = Path(td_arm_name) / "run_args.json"
                    self.assertTrue(run_args_file.is_file(), "Real v11a.10 arm boot must write run_args.json")
                    arm_logged = json.loads(run_args_file.read_text(encoding="utf-8"))
                    self.assertAlmostEqual(float(arm_logged["global_view_late_after_s"]), 90.0)
                    self.assertEqual(arm_logged["global_view_max_consecutive"], 2)
                    self.assertEqual(arm_logged["global_view_late_interleave_min_streak"], 0)
                    self.assertFalse(arm_logged["global_view_cooldown_from_completion"])
                    self.assertEqual(arm_logged["compact_lookback_nav_gate_mode"], "and")
                    self.assertAlmostEqual(float(arm_logged["compact_lookback_nav_after_s"]), 180.0)
                    self.assertEqual(arm_logged["compact_lookback_nav_after_confirmed"], 2)
                    self.assertEqual(arm_logged["compact_lookback_max_nav"], 8)
                    self.assertEqual(arm_logged["explore_drive_by_min_rays"], 8)
                    self.assertAlmostEqual(float(arm_logged["arrival_face_max_turn_s"]), 5.0)
                    self.assertAlmostEqual(float(arm_logged["arrival_face_turn_overhead_s"]), 1.2)
                finally:
                    if node_arm is not None:
                        node_arm.destroy_node()
                    if rclpy.ok():
                        rclpy.shutdown()

        # 4) Invalid values raise ValueError
        for bad_params in (
            {"compact_lookback_nav_gate_mode": "xor"},
            {"arrival_face_turn_overhead_s": -0.5},
        ):
            with tempfile.TemporaryDirectory() as td_name:
                try:
                    if rclpy.ok():
                        rclpy.shutdown()
                    p = dict(output_dir=td_name, autostart=False, **bad_params)
                    ap_yaml = Path(td_name) / "bad_params.yaml"
                    ap_yaml.write_text(yaml.safe_dump({"/**": {"ros__parameters": p}}), encoding="utf-8")
                    rclpy.init(args=["--ros-args", "--params-file", str(ap_yaml)])
                    with self.assertRaises(ValueError):
                        bad_node = da.DemoAutopilot()
                        bad_node.destroy_node()
                finally:
                    if rclpy.ok():
                        rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
