"""Regression unit tests for Stage-1 Isaac Sim 5.1 safety and coverage fixes."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import yaml

import numpy as np

from clearance_path import PlannerProbe
import demo_autopilot as da
from furniture_ends import End, EndRecord
from make_params import nav_params
from osp_tb4.core import VisibilityPlanner
from outline_inspection import TRANSIT_CLEARANCE
from raised_surfaces import RaisedLayer
from tiered_seen import Tiers
from view_incidence import ViewIncidence
from visit_memory import VisitMemory


class Stage1FixesTests(unittest.TestCase):
    def test_make_params_env_overrides_preserve_defaults(self):
        with patch.dict(os.environ, {}, clear=False):
            for k in (
                "TB4_ROBOT_RADIUS",
                "TB4_COST_SCALING",
                "TB4_SMAC_COST_MULT",
                "TB4_MPPI_COST_WEIGHT",
                "TB4_MPPI_CONSIDER_FOOTPRINT",
            ):
                os.environ.pop(k, None)
            base_def = nav_params(0.306, 0.40)
            base_mppi = nav_params(0.306, 0.40, nav2_stack="smac_mppi")
        self.assertEqual(base_def["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"], 0.175)
        self.assertEqual(
            base_def["local_costmap"]["local_costmap"]["ros__parameters"]["inflation_layer"]["cost_scaling_factor"],
            10.0,
        )
        self.assertEqual(base_mppi["planner_server"]["ros__parameters"]["GridBased"]["cost_travel_multiplier"], 2.0)
        self.assertEqual(base_mppi["controller_server"]["ros__parameters"]["FollowPath"]["CostCritic"]["cost_weight"], 3.81)
        self.assertFalse(
            base_mppi["controller_server"]["ros__parameters"]["FollowPath"]["CostCritic"]["consider_footprint"]
        )

        with patch.dict(
            os.environ,
            {
                "TB4_ROBOT_RADIUS": "0.25",
                "TB4_COST_SCALING": "3.0",
                "TB4_SMAC_COST_MULT": "3.5",
                "TB4_MPPI_COST_WEIGHT": "7.5",
                "TB4_MPPI_CONSIDER_FOOTPRINT": "1",
            },
            clear=False,
        ):
            cfg = nav_params(0.306, 0.40, nav2_stack="smac_mppi", inflation_radius=0.48)
        for name in ("local_costmap", "global_costmap"):
            rp = cfg[name][name]["ros__parameters"]
            self.assertEqual(rp["robot_radius"], 0.25)
            self.assertEqual(rp["inflation_layer"]["cost_scaling_factor"], 3.0)
            self.assertEqual(rp["inflation_layer"]["inflation_radius"], 0.48)
        self.assertEqual(cfg["planner_server"]["ros__parameters"]["GridBased"]["cost_travel_multiplier"], 3.5)
        self.assertEqual(cfg["controller_server"]["ros__parameters"]["FollowPath"]["CostCritic"]["cost_weight"], 7.5)
        self.assertTrue(cfg["controller_server"]["ros__parameters"]["FollowPath"]["CostCritic"]["consider_footprint"])
        fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
        self.assertGreaterEqual(fp["ax_max"], 2.0)
        self.assertLessEqual(fp["PathFollowCritic"]["threshold_to_consider"], 0.5)

    def test_make_params_cli_uses_tb4_robot_radius(self):
        mp_path = Path(__file__).with_name("make_params.py")
        with tempfile.TemporaryDirectory() as td:
            env = dict(
                os.environ,
                TB4_ROBOT_RADIUS="0.26",
                TB4_INFLATION_RADIUS="0.50",
                TB4_COST_SCALING="3.0",
                TB4_AUTOPILOT_PARAMS='{"raised_costmap":true}',
            )
            res = subprocess.run(
                [sys.executable, str(mp_path), "--out", td, "--speed", "0.306", "--max-w", "0.40", "--scan-w", "0.30"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            cfg = yaml.safe_load((Path(td) / "nav2_demo.yaml").read_text())
            meta = json.loads((Path(td) / "params_meta.json").read_text())
            self.assertEqual(cfg["local_costmap"]["local_costmap"]["ros__parameters"]["robot_radius"], 0.26)
            self.assertEqual(cfg["global_costmap"]["global_costmap"]["ros__parameters"]["robot_radius"], 0.26)
            self.assertEqual(meta["robot_radius"], 0.26)

    def test_camera_info_syncs_tiers_incidence_and_tier1_size(self):
        n = object.__new__(da.DemoAutopilot)
        n.visibility = VisibilityPlanner(max_range=3.0)
        n.seen_size_m = 0.05
        n.size_min = 0.15
        n.size_agnostic = False
        n.face_views = False
        n.seen_edge = 0.0
        n.moving_range = 2.0
        n.last_depth = 0.0
        n.camera_k = None
        n.camera_width_px = None
        n.camera_height_px = None
        n.readable_range = 3.0
        n.seen_range = 3.0
        n.incidence = ViewIncidence(0.0, 0.15)
        n.tier1_seen_size_m = 0.11
        n.now = lambda: 10.0
        n.started = 1.0
        n.event = Mock()
        n.tiers = Tiers(n, 180.0)
        self.assertEqual(n.tiers.inc.min_edge_px, 0.0)
        msg = SimpleNamespace(k=[1018.552, 0.0, 640.0, 0.0, 1018.552, 360.0, 0.0, 0.0, 1.0], width=1280, height=720)
        with patch.object(da.Autopilot, "camera_info", return_value=None):
            n.camera_info(msg)
        self.assertEqual(n.seen_edge, 22.0)
        self.assertEqual(n.tiers.inc.min_edge_px, 22.0)
        self.assertAlmostEqual(n.tiers.inc.fx, 1018.552, places=3)
        self.assertEqual(n.tiers.inc.size, 0.11)
        self.assertAlmostEqual(n.visibility.max_range, 1018.552 * 0.05 / 22.0, places=4)

    def test_furniture_end_skips_same_confirmed_face_and_caps_late_distance(self):
        grid = np.zeros((160, 160), np.int8)
        res, origin = 0.10, (-4.0, -4.0, 0.0)
        end_same = EndRecord(1, End((2.05, 0.10), (-1.0, 0.0), 0.70, "depth"))
        end_opp = EndRecord(2, End((2.60, 0.00), (1.0, 0.0), 0.70, "depth"))
        end_far = EndRecord(3, End((10.0, 0.0), (-1.0, 0.0), 0.70, "depth"))

        confirmed_track = {"confirmed": True, "points": [[2.0, 0.0, 0.2]], "normals": [[-1.0, 0.0, 0.0]]}
        node = object.__new__(da.DemoAutopilot)
        node.furniture_ends = Mock()
        node.furniture_ends.current = [end_same, end_opp]
        node.end_census = None
        node.started = 0.0
        node.now = lambda: 500.0
        node.furniture_refresh_at = 0.0
        node.furniture_sweep_after = 490.0
        node.furniture_low_frontiers = -1
        node.furniture_detour_sec = 8.0
        node.furniture_end_skip_confirmed = True
        node.furniture_end_late_max_m = 6.5
        node.batch = None
        node.scan_clearance = 0.42
        node.virtual_clearance = 0.45
        node.travel_speed = 0.30
        node.max_w = 0.40
        node.limit = 600.0
        node.scan_dwell = 0.75
        node.camera_k = np.array([[1018.552, 0.0, 640.0], [0.0, 1018.552, 360.0], [0.0, 0.0, 1.0]])
        node.camera_height_px = 720
        node.raised = RaisedLayer(track_geometry=True)
        node.map_version = 1
        node.tracks = {32: confirmed_track}
        node._pose = lambda: (0.0, 0.0, 0.0)
        node.grid_info = lambda: (grid, res, origin)
        node._goal_mask = lambda pts, *a, **kw: np.ones(len(pts), dtype=bool)
        node.tf_point = lambda v: np.asarray(v, float)
        node.point_estimate = lambda t: t["points"][0]
        node.event = Mock()

        fake_target_view = lambda self_arg, tr: (
            np.array([2.0, 0.0, 0.2]),
            np.array([-1.0, 0.0]),
            1.2,
            0.0,
        )
        same_pose = (end_same, (1.0, 0.1), 0.0, 0)
        opp_pose = (end_opp, (3.6, 0.0), math.pi, 0)
        far_pose = (end_far, (9.0, 0.0), 0.0, 0)

        with patch.object(da.Autopilot, "target_view", fake_target_view):
            with patch("demo_autopilot.furniture_end_poses", return_value=[same_pose]):
                self.assertIsNone(node._furniture_look(grid, res, origin, (0.0, 0.0), None, 2))
            with patch("demo_autopilot.furniture_end_poses", return_value=[same_pose, opp_pose]):
                look = node._furniture_look(grid, res, origin, (0.0, 0.0), None, 2)
                self.assertIsNotNone(look)
                self.assertEqual(look.record.id, 2)
            node.furniture_ends.current = [end_far]
            with patch("demo_autopilot.furniture_end_poses", return_value=[far_pose]):
                self.assertIsNone(node._furniture_look(grid, res, origin, (0.0, 0.0), None, 2))

    def test_visit_memory_custom_ttl_and_scan_max_sectors(self):
        m = VisitMemory()
        m.remember_view((1.0, 0.0, math.pi - 0.01), 10.0)
        hs = [-math.pi + 0.01, 0.0]
        self.assertEqual(m.fresh_headings((1.2, 0.0), hs, 0.49, 35.0), [0.0])
        self.assertEqual(m.fresh_headings((1.2, 0.0), hs, 0.49, 35.0, ttl=20.0), hs)

        node = object.__new__(da.DemoAutopilot)
        node.spin = object()
        node.visits = VisitMemory()
        node.perimeter_initial = node.sweep_initial = False
        node.scan_policy = "sector"
        node.near_sector = None
        node.scan_max_sectors = 2
        node.scan_visit_memory_ttl_s = 20.0
        node.scan_half_fov = lambda: 0.48
        node.now = lambda: 20.0
        node._pose = lambda: (0.0, 0.0, 0.0)
        node.grid_info = lambda: None
        node._novel = lambda *_: np.array([1.4, -1.4])
        node.plan = {}
        node.event = Mock()
        node._publish_plan = node._reset_idle_evidence = Mock()
        node._sector_turn = Mock()
        node.observed = []
        with patch.object(da.Autopilot, "event"):
            node.send(node.spin, None, "scan")
        self.assertEqual(len(node.sweep_queue), 1)

    def test_outline_transit_clearance_and_probe_timeout(self):
        self.assertGreaterEqual(TRANSIT_CLEARANCE, 0.22)
        fake_client = Mock()
        fake_client.service_is_ready.return_value = True
        fake_client.call_async.return_value = object()
        fake_exec = Mock()
        fake_exec.spin_until_future_complete.side_effect = lambda fut, timeout_sec=0.0: time.sleep(timeout_sec)
        probe = object.__new__(PlannerProbe)
        probe.client = fake_client
        probe.executor = fake_exec
        probe.action = SimpleNamespace(
            Goal=lambda: SimpleNamespace(
                goal=SimpleNamespace(
                    header=SimpleNamespace(frame_id=""),
                    pose=SimpleNamespace(
                        position=SimpleNamespace(x=0.0, y=0.0),
                        orientation=SimpleNamespace(z=0.0, w=1.0),
                    ),
                )
            )
        )
        t0 = time.monotonic()
        res = probe((0.0, 0.0), (1.0, 0.0))
        dt = time.monotonic() - t0
        self.assertIsNone(res)
        self.assertLess(dt, 0.22)

    def test_arms_stage1_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_stage1.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_stage1.json not present at {arms_path}")
        demo_dir = Path(__file__).resolve().parent
        arms = json.loads(arms_path.read_text())
        self.assertGreaterEqual(len(arms), 3)
        for arm in arms:
            arm_name = arm["arm"]
            profile = arm.get("research_profile", "R720ShortLocalNearPublishedGuard")
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                # Write concise runner mirroring run_isaac_1128.py + isaac_1128.launch.py and boot real DemoAutopilot + DemoRelay
                runner = run_dir / "check_init.py"
                runner.write_text(
                    "import json, os, subprocess, sys, yaml\n"
                    "from pathlib import Path\n"
                    "from runpy import run_path\n"
                    "import rclpy\n"
                    "arm = json.loads(sys.argv[1])\n"
                    "demo_dir = Path(sys.argv[2])\n"
                    "run = Path(sys.argv[3])\n"
                    "for k, v in arm.get('extra_env', {}).items(): os.environ[str(k)] = str(v)\n"
                    "ap = json.loads(os.environ.get('TB4_AUTOPILOT_PARAMS', '{}') or '{}')\n"
                    "ap['mac_aruco_nano'] = True\n"
                    "ap.update(arm.get('overrides', {}))\n"
                    "os.environ['TB4_AUTOPILOT_PARAMS'] = json.dumps(ap)\n"
                    "subprocess.run([sys.executable, str(demo_dir / 'make_params.py'), '--out', str(run), '--speed', '0.306', '--max-w', '0.40', '--scan-w', '0.30'], check=True)\n"
                    "meta = json.loads((run / 'params_meta.json').read_text())\n"
                    "rev_guard = bool(ap.pop('reverse_scan_guard', False))\n"
                    "ap.pop('motion_published_retry', False); ap.pop('clutter_navigation', False); ap.pop('mac_aruco_nano', False)\n"
                    "if ap.get('box_corner_probe') or ap.get('outline_inspection'): ap['corner_footprint_radius'] = float(meta['robot_radius'])\n"
                    "if ap.get('raised_costmap', False): ap['raised_exclusion_radius'] = float(meta['robot_radius']) + 0.02\n"
                    "if ap.get('prefer_unvisited'): ap['visit_map_input'] = '/map'\n"
                    "mp = run_path(str(demo_dir / 'make_params.py'))\n"
                    "tol = os.environ.get('TB4_TRANSIT_XY_TOL', '').strip()\n"
                    "nav_p, ap['transit_tree'] = mp['prepare_transit'](run, str(run / 'nav2_demo.yaml'), str(demo_dir / 'navigate_no_backup.xml'), True, mp['transit_replan_mode'](True), *([float(tol)] if tol else []))\n"
                    "ap['reposition_turn_radius'] = float(meta['robot_radius'])\n"
                    "ap_yaml = run / 'ap_params.yaml'\n"
                    "ap_params = dict(ap, output_dir=str(run), autostart=False, speed=0.306, travel_speed=0.306, max_angular=0.40, scan_angular=0.30, time_limit=600.0, target_count=3, view_rules='v13', use_sim_time=True)\n"
                    "ap_yaml.write_text(yaml.safe_dump({'/**': {'ros__parameters': ap_params}}))\n"
                    "import demo_autopilot as da, demo_relay as dr\n"
                    "rclpy.init(args=['--ros-args', '--params-file', str(ap_yaml)])\n"
                    "n1 = da.DemoAutopilot(); n1.destroy_node()\n"
                    "rclpy.shutdown()\n"
                    "rl_yaml = run / 'relay_params.yaml'\n"
                    "rl_yaml.write_text(yaml.safe_dump({'/**': {'ros__parameters': {'reverse_scan_guard': rev_guard, 'recovery_swept_handoff': bool(ap.get('recovery_swept_handoff', False)), 'run_dir': str(run), 'use_sim_time': True}}}))\n"
                    "rclpy.init(args=['--ros-args', '--params-file', str(rl_yaml)])\n"
                    "n2 = dr.Relay(); n2.destroy_node()\n"
                    "rclpy.shutdown()\n"
                    "print('INIT_OK', arm['arm'])\n"
                )
                cmd = (
                    f'set -eo pipefail; export TB4_RGB_RES=720; export TB4_RESEARCH_PROFILE="{profile}"; '
                    f'source "{demo_dir}/improved_profile.bash"; '
                    f'python3 "{runner}" {json.dumps(json.dumps(arm))} "{demo_dir}" "{run_dir}"'
                )
                res = subprocess.run(["/bin/bash", "-c", cmd], capture_output=True, text=True, timeout=30)
                self.assertEqual(res.returncode, 0, f"{arm_name} init failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
                self.assertIn(f"INIT_OK {arm_name}", res.stdout)

    def test_tiers_big_uses_face_novel_and_strict_neighbors(self):
        n = object.__new__(da.DemoAutopilot)
        n.visibility = VisibilityPlanner(cell_size=0.15, max_range=3.0)
        n.face_bins = 8
        n.face_strict_neighbors = True
        n.seen_face = {}
        n._face_last = None
        n.view_exhausted = set()
        n.incidence = ViewIncidence(0.0, 0.15)
        n.seen_size_m = 0.05
        n.size_min = 0.15
        n.size_agnostic = False
        n.face_views = False
        n.seen_edge = 0.0
        n.moving_range = 2.0
        n.readable_range = 4.0
        n.seen_range = 3.0
        n.tier1_seen_size_m = 0.10
        n.raised = None
        n.map_version = 1
        n.seen_min_distance = lambda: 0.0
        n.tiers = Tiers(n, 150.0)
        n._install_face_seen(n.visibility)
        n._install_face_seen(n.tiers.big)

        # Observe West face of a thin 0.22m stand from (-2, 0.15) at cell (0, 1)
        n._face_observe(np.array([[0.05, 0.20, 0.25]]), (-2.0, 0.20))
        # Also simulate an unknown-normal grazing corner at (0, 1) from SW -> marks bin 5/6 (~225 deg)
        n._face_observe(np.array([[0.05, 0.20, 0.25]]), (-1.0, -1.0))

        # Now test Tiers.big.surfaces -> novel_mask on South cell (0, 0) viewed from South (0.05, -1.5)
        grid = np.zeros((40, 40), np.int16)
        # Occupy cell at x=[0.0, 0.15], y=[0.0, 0.30] -> origin=(-3, -3), res=0.05 -> row 60..66, col 60..63
        origin = (-3.0, -3.0, 0.0)
        res = 0.05
        grid = np.zeros((120, 120), np.int16)
        grid[60:66, 60:63] = 100
        angles, pts = n.tiers.big.surfaces(grid, res, origin, np.array([0.075, -1.2]))
        self.assertGreater(len(pts), 0)
        novel = n.tiers.big.novel_mask(pts)
        # Strict neighbors + face-aware Tiers.big keeps the perpendicular South face novel
        self.assertTrue(bool(np.any(novel)), "Tier-1 Tiers.big must preserve unseen perpendicular stand face")

    def test_global_view_cooldown_and_late_gain_and_surface_route_timeout(self):
        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        n.now = lambda: 220.0
        n.limit = 600.0
        n.travel_speed = 0.20
        n.max_w = 0.40
        n.scan_w = 0.30
        n.surface_route = SimpleNamespace(choice=None, active=SimpleNamespace(seconds=12.0), due=lambda *a: False)
        n.furniture_goal = None
        n.optical_alignment = None
        n.perimeter_initial = n.sweep_initial = False
        n.scan_policy = "sector"
        n.global_every = 3
        n.global_after = 60.0
        n.global_min_gain = 15
        n.global_cooldown_s = 40.0
        n.global_late_min_gain = 5
        n.global_late_after_s = 180.0
        n.frontier_streak = 0
        n._last_global_t = 120.0
        n.local_radius = 4.0
        n.local_max_streak = 3
        n.local_streak = 0
        n.local_min_gain = 4
        n.tsp_exploration = False
        n.blocked = SimpleNamespace(blocks=lambda xy: False)
        n._allowed = lambda xy: (True, "")
        n._view_eligible = lambda *a: None
        n._active_end_filter = lambda: None
        n._off_raised = lambda views, key=None: views
        n._prefer_interior = lambda views, key=None: views
        n.tiers = None
        n.visits = None
        n.visibility = VisibilityPlanner(max_range=3.0)
        n._exec_heartbeat = Mock()
        n.event = Mock()
        n._measured_timings = {}
        n.timings = {}
        n.measured = lambda name, fn: fn()

        calls = []
        def fake_lcv(*args, **kwargs):
            mg = kwargs.get("min_gain")
            calls.append(mg)
            if mg == 15:
                return []
            return [(2.0, np.array([5.0, 5.0]), 8.0, 5)]

        grid = np.zeros((20, 20), np.int16)
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv):
            res = n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], [])
        self.assertEqual(calls, [15, 5])
        self.assertEqual(len(res), 1)
        self.assertIsNotNone(n.global_choice)

        # Verify surface_route timeout scale/slack
        n.surface_route_timeout_scale = 1.4
        n.surface_route_timeout_slack_s = 14.0
        n.nav = object()
        n.spin = object()
        n.action_timeout = 45.0
        with patch.object(da.Autopilot, "send") as mock_send:
            n.send(n.nav, SimpleNamespace(), "coverage", timeout=45.0)
            sent_timeout = mock_send.call_args[0][3]
        self.assertAlmostEqual(sent_timeout, min(45.0, 12.0 * 1.4 + 14.0), places=4)

    def test_make_params_smac_rpp_has_no_rotation_shim(self):
        with patch.dict(
            os.environ,
            {
                "TB4_ROBOT_RADIUS": "0.25",
                "TB4_COST_SCALING": "3.2",
                "TB4_SMAC_COST_MULT": "3.5",
                "TB4_ROTATE_MIN_ANGLE": "0.60",
            },
            clear=False,
        ):
            cfg = nav_params(0.306, 0.40, nav2_stack="smac_rpp", inflation_radius=0.46, adaptive_velocity=True)
        self.assertEqual(
            cfg["controller_server"]["ros__parameters"]["FollowPath"]["plugin"],
            "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        )
        self.assertEqual(cfg["planner_server"]["ros__parameters"]["GridBased"]["plugin"], "nav2_smac_planner::SmacPlanner2D")
        self.assertEqual(cfg["planner_server"]["ros__parameters"]["GridBased"]["cost_travel_multiplier"], 3.5)

    def test_arms_wave2_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave2.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave2.json not present at {arms_path}")
        demo_dir = Path(__file__).resolve().parent
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 3)
        runner = Path(__file__).resolve().parent
        for arm in arms:
            arm_name = arm["arm"]
            profile = arm.get("research_profile", "R720ShortLocalNearPublishedGuard")
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                rfile = run_dir / "check_init.py"
                rfile.write_text(
                    "import json, os, subprocess, sys, yaml\n"
                    "from pathlib import Path\n"
                    "from runpy import run_path\n"
                    "import rclpy\n"
                    "arm = json.loads(sys.argv[1])\n"
                    "demo_dir = Path(sys.argv[2])\n"
                    "run = Path(sys.argv[3])\n"
                    "for k, v in arm.get('extra_env', {}).items(): os.environ[str(k)] = str(v)\n"
                    "ap = json.loads(os.environ.get('TB4_AUTOPILOT_PARAMS', '{}') or '{}')\n"
                    "ap['mac_aruco_nano'] = True\n"
                    "ap.update(arm.get('overrides', {}))\n"
                    "os.environ['TB4_AUTOPILOT_PARAMS'] = json.dumps(ap)\n"
                    "subprocess.run([sys.executable, str(demo_dir / 'make_params.py'), '--out', str(run), '--speed', '0.306', '--max-w', '0.40', '--scan-w', '0.30'], check=True)\n"
                    "meta = json.loads((run / 'params_meta.json').read_text())\n"
                    "rev_guard = bool(ap.pop('reverse_scan_guard', False))\n"
                    "ap.pop('motion_published_retry', False); ap.pop('clutter_navigation', False); ap.pop('mac_aruco_nano', False)\n"
                    "if ap.get('box_corner_probe') or ap.get('outline_inspection'): ap['corner_footprint_radius'] = float(meta['robot_radius'])\n"
                    "if ap.get('raised_costmap', False): ap['raised_exclusion_radius'] = float(meta['robot_radius']) + 0.02\n"
                    "if ap.get('prefer_unvisited'): ap['visit_map_input'] = '/map'\n"
                    "mp = run_path(str(demo_dir / 'make_params.py'))\n"
                    "tol = os.environ.get('TB4_TRANSIT_XY_TOL', '').strip()\n"
                    "nav_p, ap['transit_tree'] = mp['prepare_transit'](run, str(run / 'nav2_demo.yaml'), str(demo_dir / 'navigate_no_backup.xml'), True, mp['transit_replan_mode'](True), *([float(tol)] if tol else []))\n"
                    "ap['reposition_turn_radius'] = float(meta['robot_radius'])\n"
                    "ap_yaml = run / 'ap_params.yaml'\n"
                    "ap_params = dict(ap, output_dir=str(run), autostart=False, speed=0.306, travel_speed=0.306, max_angular=0.40, scan_angular=0.30, time_limit=600.0, target_count=3, view_rules='v13', use_sim_time=True)\n"
                    "ap_yaml.write_text(yaml.safe_dump({'/**': {'ros__parameters': ap_params}}))\n"
                    "import demo_autopilot as da, demo_relay as dr\n"
                    "rclpy.init(args=['--ros-args', '--params-file', str(ap_yaml)])\n"
                    "n1 = da.DemoAutopilot(); n1.destroy_node()\n"
                    "rclpy.shutdown()\n"
                    "rl_yaml = run / 'relay_params.yaml'\n"
                    "rl_yaml.write_text(yaml.safe_dump({'/**': {'ros__parameters': {'reverse_scan_guard': rev_guard, 'recovery_swept_handoff': bool(ap.get('recovery_swept_handoff', False)), 'run_dir': str(run), 'use_sim_time': True}}}))\n"
                    "rclpy.init(args=['--ros-args', '--params-file', str(rl_yaml)])\n"
                    "n2 = dr.Relay(); n2.destroy_node()\n"
                    "rclpy.shutdown()\n"
                    "print('INIT_OK', arm['arm'])\n"
                )
                cmd = (
                    f'set -eo pipefail; export TB4_RGB_RES=720; export TB4_RESEARCH_PROFILE="{profile}"; '
                    f'source "{demo_dir}/improved_profile.bash"; '
                    f'python3 "{rfile}" {json.dumps(json.dumps(arm))} "{demo_dir}" "{run_dir}"'
                )
                res = subprocess.run(["/bin/bash", "-c", cmd], capture_output=True, text=True, timeout=30)
                self.assertEqual(res.returncode, 0, f"{arm_name} init failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
                self.assertIn(f"INIT_OK {arm_name}", res.stdout)

    def test_close_range_retention_and_outlier_guard(self):
        from collections import deque
        from autopilot_package.autopilot import Autopilot

        def make_node():
            n = object.__new__(da.DemoAutopilot)
            n.finished = False
            n.started = 0.0
            n.limit = 600.0
            n.marker_reacquire = False
            n.irls_marker_fusion = True
            n.close_range_fusion_m = 1.55
            n.close_range_min_samples = 3
            n.excluded_marker_id = -1
            n.tracks = {}
            n._suppressed_aliases = set()
            n.pending_structures = deque()
            n.action_kind = "approach"
            n.scan_is_full = False
            n.action_start = 0.0
            n.goal = None
            n.pending = False
            n.need_scan = False
            n.force_scan = False
            n.events = []
            n.now = lambda: 250.0
            n.event = Mock()
            n.report = Mock()
            n.cancel = Mock()
            n.robot_xy = np.array([0.0, 0.0, 0.0])
            n.tf_point = lambda xyz, source="odom", target="map": np.asarray(n.robot_xy if target == "odom" else xyz, dtype=float)
            return n

        def mk_marker(stamp_s, mid, xyz, reproj=0.05):
            sec = int(stamp_s)
            nsec = int(round((stamp_s - sec) * 1e9))
            return SimpleNamespace(
                header=SimpleNamespace(frame_id="odom", stamp=SimpleNamespace(sec=sec, nanosec=nsec)),
                id=mid,
                pose=SimpleNamespace(position=SimpleNamespace(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))),
                text=json.dumps(dict(minimum_edge_px=35.0, quiet_zone_passed=True, reproj_err_px=reproj, depth_z_m=1.3)),
            )

        # Scenario 1: div_v1_05 id=2 replay — 10 far -> 10 close (<1.4m) -> 60 far drive-by frames at 3.5..5m!
        n = make_node()
        truth = np.array([3.935, 4.523, 0.25])
        t = 6.0
        for i in range(10):
            n.robot_xy = np.array([3.935, -0.5 + 0.1 * i, 0.0])
            Autopilot.observations(n, SimpleNamespace(markers=[mk_marker(t, 2, truth + np.array([-0.04, 0.10, 0.0]), 0.12)]))
            t += 0.2
        for i in range(10):
            n.robot_xy = np.array([3.935, 3.25 + 0.02 * i, 0.0])
            Autopilot.observations(n, SimpleNamespace(markers=[mk_marker(t, 2, truth + np.array([0.005 * ((i % 2) - 0.5), 0.004, 0.0]), 0.04)]))
            t += 0.2
        self.assertTrue(n.tracks[2]["confirmed"])
        # Now 60 noisy far frames at 3.8m (biased +0.10m Y) flood quality_points maxlen=60
        for i in range(60):
            n.robot_xy = np.array([3.935, 0.70, 0.0])
            Autopilot.observations(n, SimpleNamespace(markers=[mk_marker(200.0 + 0.1 * i, 2, truth + np.array([-0.037, 0.095, 0.0]), 0.09)]))
        est = n.point_estimate(n.tracks[2])
        self.assertLess(math.hypot(est[0] - truth[0], est[1] - truth[1]), 0.025)

        # Scenario 2: 55 stale 2.2m frames (+0.12m offset) then 4 close 1.25m frames + 1 outlier (+0.40m)
        n2 = make_node()
        truth2 = np.array([9.292, 4.795, 0.17])
        for i in range(55):
            n2.robot_xy = np.array([9.292, 2.55, 0.0])
            Autopilot.observations(n2, SimpleNamespace(markers=[mk_marker(10.0 + 0.1 * i, 13, truth2 + np.array([0.0, -0.12, 0.0]), 0.06)]))
        for i in range(4):
            n2.robot_xy = np.array([9.292, 3.55, 0.0])
            Autopilot.observations(n2, SimpleNamespace(markers=[mk_marker(20.0 + 0.1 * i, 13, truth2 + np.array([0.003 * (i - 1.5), 0.002, 0.0]), 0.03)]))
        # 1 bad close frame shifted 0.40m (inside 0.6m track gate, outside 0.25m close outlier guard)
        n2.robot_xy = np.array([9.292, 3.60, 0.0])
        Autopilot.observations(n2, SimpleNamespace(markers=[mk_marker(21.0, 13, truth2 + np.array([0.40, 0.0, 0.0]), 0.05)]))
        est2 = n2.point_estimate(n2.tracks[13])
        self.assertLess(math.hypot(est2[0] - truth2[0], est2[1] - truth2[1]), 0.025)

        # Reseed must also clear close_points/close_ranges/close_reproj
        n2.tracks[13]["confirmed"] = False
        n2.track_reseed = True
        n2.track_alt = {}
        n2.track_reseeds = 0
        n2.robot = lambda: np.array([9.29, 3.60])
        for i in range(5):
            n2._reseed_track(13, truth2 + np.array([0.9, 0.0, 0.0]), 30.0 + 0.15 * i)
        self.assertEqual(len(n2.tracks[13]["close_points"]), 0)
        self.assertEqual(len(n2.tracks[13]["close_ranges"]), 0)

    def test_final_close_refine_waits_for_close_samples_then_finishes(self):
        from autopilot_package.autopilot import Autopilot

        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        n.limit = 600.0
        n.target_count = 3
        n.finished = False
        n.last_status = 100.0
        n.last_clock = 0.0
        n.clock_wall = time.monotonic()
        n.goal = object()
        n.cancel_requested = False
        n.action_kind = "approach"
        n.targeting = 103
        n.close_range_fusion_m = 1.55
        n.close_range_min_samples = 3
        n.final_close_refine_s = 2.5
        n._final_refine_until = None
        n.tracks = {
            1: {"confirmed": True},
            2: {"confirmed": True},
            103: {"confirmed": True, "close_points": [], "quality_closest": 1.87},
        }
        n.robot = lambda: np.array([0.0, 0.0])
        n.finish = Mock()
        n.report = Mock()
        t_now = [182.0]
        n.now = lambda: t_now[0]

        Autopilot.tick(n)
        n.finish.assert_not_called()

        # At t=183.2s, 3 close frames arrive -> finishes immediately before 2.5s cap
        t_now[0] = 183.2
        n.tracks[103]["close_points"] = [np.zeros(3)] * 3
        Autopilot.tick(n)
        n.finish.assert_called_once_with("all_targets_found")

        # Also test timeout expiry after 2.5s if robot cannot get closer
        n.finish.reset_mock()
        n._final_refine_until = None
        n.tracks[103]["close_points"] = []
        t_now[0] = 182.0
        Autopilot.tick(n)
        n.finish.assert_not_called()
        t_now[0] = 184.6
        Autopilot.tick(n)
        n.finish.assert_called_once_with("all_targets_found")

    def test_explore_first_global_view_and_temp_failed_goal_cooldown(self):
        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        now_box = [120.0]
        n.now = lambda: now_box[0]
        n.limit = 600.0
        n.global_every = 4
        n.global_after = 75.0
        n.global_cooldown_s = 85.0
        n.global_min_gain = 18
        n.global_explore_min_gain = 18
        n.global_explore_max_path_m = 5.0
        n.global_late_min_gain = 4
        n.global_late_after_s = 420.0
        n.global_late_cooldown_s = 15.0
        n.failed_goal_cooldown_s = 45.0
        n.failed_goal_cooldown_radius_m = 0.85
        n._temp_goal_blocks = []
        n.global_choice = None
        n.local_choice = None
        n.frontier_streak = 4
        n._last_global_t = 20.0
        n.local_radius = 3.5
        n.local_max_streak = 1
        n.local_streak = 0
        n.local_min_gain = 4
        n.tsp_exploration = False
        n.blocked = SimpleNamespace(blocks=lambda xy: False, zones=[])
        n._allowed = lambda xy: (True, "")
        n._view_eligible = lambda *a: None
        n._active_end_filter = lambda: None
        n._off_raised = lambda views, key=None: views
        n._prefer_interior = lambda views, key=None: views
        n.tiers = None
        n.visits = None
        n.visibility = VisibilityPlanner(max_range=3.0)
        n._exec_heartbeat = Mock()
        n.event = Mock()
        n._measured_timings = {}
        n.timings = {}
        n.measured = lambda name, fn: fn()

        recorded = []
        def fake_lcv(*args, **kwargs):
            recorded.append((kwargs.get("min_gain"), kwargs.get("max_path")))
            return []

        grid = np.zeros((20, 20), np.int16)
        frontiers = [np.array([10.0, 2.0])]
        # While open frontiers exist & elapsed < 420s: global_view uses explore min_gain=18 & max_path=5.0
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv):
            res = n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], frontiers)
        self.assertEqual(recorded[0], (18, 5.0))
        self.assertNotIn((4, 1e9), recorded)
        self.assertIsNone(n.global_choice)
        self.assertEqual(len(res), 1)
        self.assertTrue(np.allclose(res[0], [10.0, 2.0]))

        # When open frontiers are exhausted (`points == []`): switches to late gain=4 & full map max_path=1e9
        recorded.clear()
        n._last_global_t = 100.0
        now_box[0] = 120.0  # diff 20s >= global_late_cooldown_s=15s
        def fake_lcv_late(*args, **kwargs):
            recorded.append((kwargs.get("min_gain"), kwargs.get("max_path")))
            if kwargs.get("min_gain") == 18:
                return []
            return [(2.0, np.array([14.47, 5.84]), 7.0, 6)]
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv_late):
            res = n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], [])
        self.assertEqual(recorded, [(18, 1e9), (4, 1e9)])
        self.assertTrue(np.allclose(res[0], [14.47, 5.84]))

        # Temp failed goal suppression filters exact failed spot for 45s then expires
        n._add_temp_goal_block((14.47, 5.84), 120.0)
        self.assertTrue(n._temp_blocked((14.47, 5.84), 130.0))
        n._last_global_t = 110.0
        now_box[0] = 130.0
        n.global_choice = None
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv_late):
            res_blocked = n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], [])
        self.assertEqual(res_blocked, [])
        self.assertIsNone(n.global_choice)
        self.assertFalse(n._temp_blocked((14.47, 5.84), 166.0))

        # Verify DemoAutopilot.result triggers _temp_blocked on controller_mid_transit error_code=104
        n.goal = object()
        n.goal_xy = (14.47, 5.84)
        n.goal_start_xy = (8.0, 5.0)
        n.action_kind = "coverage"
        n.action_start = 100.0
        n.action_timeout = 45.0
        n.cancel_requested = False
        n.perimeter_goal = None
        n.perimeter_scan = False
        n.perimeter = SimpleNamespace(active=False)
        n.prog_cancelled = False
        n.finished = False
        n.rec = None
        n.fast_escape = False
        n.scan_is_full = False
        n.scan_policy = "full"
        n.need_scan = False
        n.force_scan = False
        n.instant_aborts = 0
        n.furniture_goal = None
        n.face_goal = False
        n.batch = None
        n.sweep_queue = []
        n.stuck = SimpleNamespace(failed=Mock(), reached=Mock())
        n.trail = SimpleNamespace(points=[])
        n.blocked = da.BlockedZones(1.3, 0.6)
        n.pulls = SimpleNamespace(active=None, finished=lambda *a, **kw: None, clear=Mock())
        n._pose = lambda: np.array([8.0, 5.0, 0.0])
        n.robot = lambda: np.array([8.0, 5.0])
        n._robot_offline = lambda: False
        n._robot_spot_blocked = lambda *a, **kw: False
        n._surface_route_result = lambda *a: False
        n.marker_reacquire = False
        n._clear_local_view = Mock()
        n._replan_or_advance = Mock()
        n.visits = None
        n.pend = Mock()
        n.plan = {"goal": None, "waypoints": [], "scan_sectors": [], "scan_skipped": False}
        n._publish_plan = Mock()
        now_box[0] = 112.5
        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=6, result=SimpleNamespace(error_code=104)))
        with patch.object(da.Autopilot, "result"):
            da.DemoAutopilot.result(n, fut)
        self.assertTrue(n._temp_blocked((14.47, 5.84), 120.0))
        self.assertFalse(n._temp_blocked((14.47, 5.84), 160.0))

    def _run_arms_preflight_init(self, arms_filename, expected_count=3):
        arms_path = Path(__file__).resolve().parents[3] / arms_filename
        if not arms_path.is_file():
            self.skipTest(f"{arms_filename} not present at {arms_path}")
        demo_dir = Path(__file__).resolve().parent
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), expected_count)
        for arm in arms:
            arm_name = arm["arm"]
            profile = arm.get("research_profile", "R720ShortLocalNearPublishedGuard")
            with tempfile.TemporaryDirectory() as td:
                run_dir = Path(td)
                rfile = run_dir / "check_init.py"
                rfile.write_text(
                    "import json, os, subprocess, sys, yaml\n"
                    "from pathlib import Path\n"
                    "from runpy import run_path\n"
                    "import rclpy\n"
                    "arm = json.loads(sys.argv[1])\n"
                    "demo_dir = Path(sys.argv[2])\n"
                    "run = Path(sys.argv[3])\n"
                    "for k, v in arm.get('extra_env', {}).items(): os.environ[str(k)] = str(v)\n"
                    "ap = json.loads(os.environ.get('TB4_AUTOPILOT_PARAMS', '{}') or '{}')\n"
                    "ap['mac_aruco_nano'] = True\n"
                    "ap.update(arm.get('overrides', {}))\n"
                    "os.environ['TB4_AUTOPILOT_PARAMS'] = json.dumps(ap)\n"
                    "subprocess.run([sys.executable, str(demo_dir / 'make_params.py'), '--out', str(run), '--speed', '0.306', '--max-w', '0.40', '--scan-w', '0.30'], check=True)\n"
                    "meta = json.loads((run / 'params_meta.json').read_text())\n"
                    "rev_guard = bool(ap.pop('reverse_scan_guard', False))\n"
                    "ap.pop('motion_published_retry', False); ap.pop('clutter_navigation', False); ap.pop('mac_aruco_nano', False)\n"
                    "if ap.get('box_corner_probe') or ap.get('outline_inspection'): ap['corner_footprint_radius'] = float(meta['robot_radius'])\n"
                    "if ap.get('raised_costmap', False): ap['raised_exclusion_radius'] = float(meta['robot_radius']) + 0.02\n"
                    "if ap.get('prefer_unvisited'): ap['visit_map_input'] = '/map'\n"
                    "mp = run_path(str(demo_dir / 'make_params.py'))\n"
                    "tol = os.environ.get('TB4_TRANSIT_XY_TOL', '').strip()\n"
                    "nav_p, ap['transit_tree'] = mp['prepare_transit'](run, str(run / 'nav2_demo.yaml'), str(demo_dir / 'navigate_no_backup.xml'), True, mp['transit_replan_mode'](True), *([float(tol)] if tol else []))\n"
                    "ap['reposition_turn_radius'] = float(meta['robot_radius'])\n"
                    "ap_yaml = run / 'ap_params.yaml'\n"
                    "ap_params = dict(ap, output_dir=str(run), autostart=False, speed=0.306, travel_speed=0.306, max_angular=0.40, scan_angular=0.30, time_limit=600.0, target_count=3, view_rules='v13', use_sim_time=True)\n"
                    "ap_yaml.write_text(yaml.safe_dump({'/**': {'ros__parameters': ap_params}}))\n"
                    "import demo_autopilot as da, demo_relay as dr\n"
                    "rclpy.init(args=['--ros-args', '--params-file', str(ap_yaml)])\n"
                    "n1 = da.DemoAutopilot(); n1.destroy_node()\n"
                    "rclpy.shutdown()\n"
                    "rl_yaml = run / 'relay_params.yaml'\n"
                    "rl_yaml.write_text(yaml.safe_dump({'/**': {'ros__parameters': {'reverse_scan_guard': rev_guard, 'recovery_swept_handoff': bool(ap.get('recovery_swept_handoff', False)), 'run_dir': str(run), 'use_sim_time': True}}}))\n"
                    "rclpy.init(args=['--ros-args', '--params-file', str(rl_yaml)])\n"
                    "n2 = dr.Relay(); n2.destroy_node()\n"
                    "rclpy.shutdown()\n"
                    "print('INIT_OK', arm['arm'])\n"
                )
                cmd = (
                    f'set -eo pipefail; export TB4_RGB_RES=720; export TB4_RESEARCH_PROFILE="{profile}"; '
                    f'source "{demo_dir}/improved_profile.bash"; '
                    f'python3 "{rfile}" {json.dumps(json.dumps(arm))} "{demo_dir}" "{run_dir}"'
                )
                res = subprocess.run(["/bin/bash", "-c", cmd], capture_output=True, text=True, timeout=30)
                self.assertEqual(res.returncode, 0, f"{arm_name} init failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}")
                self.assertIn(f"INIT_OK {arm_name}", res.stdout)

    def test_arms_wave3_preflight_init_all_arms(self):
        self._run_arms_preflight_init("arms_wave3.json")

    def test_arms_wave4_preflight_init_all_arms(self):
        self._run_arms_preflight_init("arms_wave4.json")

    def test_arms_wave5_preflight_init_all_arms(self):
        self._run_arms_preflight_init("arms_wave5.json")

    def test_wave5_outline_defer_while_frontiers_and_dwell_cap(self):
        from outline_inspection import DWELL_CAP, OutlineInspection

        oi_def = OutlineInspection(0.245, max_goals=2)
        self.assertFalse(oi_def.defer_while_frontiers)
        self.assertEqual(oi_def.dwell_cap_s, DWELL_CAP)
        oi_def.attempted = [(0.0, 0.0), (1.0, 1.0)]
        self.assertFalse(oi_def.due(100.0, 400.0, 3, has_frontier=False))

        oi = OutlineInspection(0.245, max_goals=16, defer_while_frontiers=True, dwell_cap_s=1.4)
        self.assertFalse(oi.due(100.0, 400.0, 3, has_frontier=True))
        oi.attempted = [(float(i), 0.0) for i in range(25)]  # exceeds max_goals=16
        self.assertTrue(oi.due(100.0, 400.0, 3, has_frontier=False))
        fake_node = SimpleNamespace(
            now=lambda: 100.0, started=0.0, limit=600.0, finished=False, rec=None,
            observe_until=0.0, event=Mock(),
        )
        fake_view = SimpleNamespace(xy=(1.0, 2.0), target=(1.5, 2.0))
        oi.result(fake_node, fake_view, 4, False)
        self.assertAlmostEqual(oi.until, 101.4)

    def test_wave5_global_view_defer_while_frontiers(self):
        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        now_box = [45.0]  # < global_after=80.0
        n.now = lambda: now_box[0]
        n.limit = 600.0
        n.global_every = 1
        n.global_after = 80.0
        n.global_cooldown_s = 10.0
        n.global_min_gain = 16
        n.global_explore_min_gain = 16
        n.global_explore_max_path_m = 4.5
        n.global_late_min_gain = 4
        n.global_late_after_s = 360.0
        n.global_late_cooldown_s = 10.0
        n.global_defer_while_frontiers = True
        n.failed_goal_cooldown_s = 45.0
        n.failed_goal_cooldown_radius_m = 0.85
        n._temp_goal_blocks = []
        n.global_choice = None
        n.local_choice = None
        n.frontier_streak = 3
        n._last_global_t = None
        n.local_radius = 0.0
        n.local_max_streak = 1
        n.local_streak = 0
        n.local_min_gain = 4
        n.tsp_exploration = False
        n.blocked = SimpleNamespace(blocks=lambda xy: False, zones=[])
        n._allowed = lambda xy: (True, "")
        n._view_eligible = lambda *a: None
        n._active_end_filter = lambda: None
        n._off_raised = lambda views, key=None: views
        n._prefer_interior = lambda views, key=None: views
        n.tiers = None
        n.visits = None
        n.visibility = VisibilityPlanner(max_range=3.0)
        n._exec_heartbeat = Mock()
        n.event = Mock()
        n._measured_timings = {}
        n.timings = {}
        n.measured = lambda name, fn: fn()

        recorded = []
        def fake_lcv(*args, **kwargs):
            recorded.append((kwargs.get("min_gain"), kwargs.get("max_path")))
            return [(2.0, np.array([12.0, 4.0]), 6.0, 5)]

        grid = np.zeros((20, 20), np.int16)
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv):
            res = n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], [np.array([5.0, 1.0])])
        self.assertEqual(recorded, [])
        self.assertIsNone(n.global_choice)
        self.assertEqual(len(res), 1)

        # Once frontiers finish, runs immediately (< global_after) with late_min_gain=4
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv):
            res = n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], [])
        self.assertEqual(recorded, [(4, 1e9)])
        self.assertIsNotNone(n.global_choice)

        # Cooldown 10s respected on repeat Phase-2 calls
        n.global_choice = None
        n._last_global_t = 45.0
        now_box[0] = 50.0
        recorded.clear()
        with patch("demo_autopilot.local_camera_views", side_effect=fake_lcv):
            n._frontier_views(grid, 0.1, (0.0, 0.0, 0.0), np.array([0.0, 0.0]), [], [])
        self.assertEqual(recorded, [])

    def test_wave5_standoff_max_and_confirm_max_range(self):
        from osp_tb4.core import observation_standoff
        from autopilot_package.autopilot import Autopilot

        self.assertAlmostEqual(observation_standoff(0.20, 0.18, 1018.0), 1.3)
        self.assertAlmostEqual(observation_standoff(0.20, 0.18, 1018.0, max_standoff=1.0), 1.0)
        self.assertGreaterEqual(observation_standoff(0.90, 0.25, 1018.0, max_standoff=1.0), 0.8)

        # Confirm max range 1.65 rejects 1.80m closest and confirms at 1.55m
        n = object.__new__(da.DemoAutopilot)
        n.finished = False
        n.started = 0.0
        n.marker_reacquire = False
        n.irls_marker_fusion = False
        n.close_range_fusion_m = 1.40
        n.close_range_min_samples = 5
        n.confirm_max_range_m = 1.65
        n.pending_structures = da.deque()
        n.action_kind = "explore"
        n.action_start = 0.0
        n.scan_is_full = False
        n.goal = None
        n.pending = False
        n.need_scan = False
        n.force_scan = False
        n._suppressed_aliases = set()
        n.tracks = {}
        n.now = lambda: 10.0
        n.event = Mock()
        n.tf_point = lambda p, *a, **kw: np.zeros(3)
        n._suppress_alias = lambda *a: None
        n._reset_marker_observation_history = lambda *a: None

        class _ObsMsg:
            def __init__(self, mid, x, y, stamp_s):
                self.id = mid
                self.header = SimpleNamespace(stamp=SimpleNamespace(sec=int(stamp_s), nanosec=int((stamp_s % 1) * 1e9)), frame_id="odom")
                self.pose = SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=0.2))
                self.text = json.dumps({"minimum_edge_px": 45.0, "quiet_zone_passed": True, "reprojection_error_px": 0.4})

        # 6 observations from 1.80m away -> should NOT confirm under confirm_max_range_m=1.65
        for i in range(6):
            Autopilot.observations(n, SimpleNamespace(markers=[_ObsMsg(51, 1.80, 0.0, 1.0 + 0.2 * i)]))
        self.assertFalse(n.tracks[51]["confirmed"])

        # Bring one quality observation within 1.55m <= 1.65m -> confirms
        Autopilot.observations(n, SimpleNamespace(markers=[_ObsMsg(51, 1.55, 0.0, 2.4)]))
        self.assertTrue(n.tracks[51]["confirmed"])

    def test_wave5_make_params_angular_and_slam_env(self):
        from make_params import nav_params, slam_params

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("TB4_SLAM_") and k not in ("TB4_MAX_W", "TB4_SCAN_W")}
        with patch.dict(os.environ, clean_env, clear=True):
            slam_def = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_def["angle_variance_penalty"], 0.1)
            self.assertAlmostEqual(slam_def["distance_variance_penalty"], 0.5)
            self.assertAlmostEqual(slam_def["fine_search_angle_offset"], 0.00349)
            self.assertEqual(slam_def["ceres_loss_function"], "HuberLoss")
            self.assertTrue(slam_def["do_loop_closing"])

        with patch.dict(os.environ, {
            **clean_env,
            "TB4_SLAM_ANGLE_VAR": "0.015",
            "TB4_SLAM_DIST_VAR": "0.1",
            "TB4_SLAM_FINE_ANGLE_STEP": "0.00087266",
            "TB4_MAX_W": "0.78",
            "TB4_SCAN_W": "0.55",
        }, clear=True):
            slam_w5 = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_w5["angle_variance_penalty"], 0.015)
            self.assertAlmostEqual(slam_w5["distance_variance_penalty"], 0.1)
            self.assertAlmostEqual(slam_w5["fine_search_angle_offset"], 0.00087266)
            self.assertEqual(slam_w5["ceres_loss_function"], "HuberLoss")
            self.assertTrue(slam_w5["do_loop_closing"])

            cfg = nav_params(0.306, 0.40, 0.30, nav2_stack="theta_rpp", adaptive_velocity=True)
            beh = cfg["behavior_server"]["ros__parameters"]
            vs = cfg["velocity_smoother"]["ros__parameters"]
            gb = cfg["planner_server"]["ros__parameters"]["GridBased"]
            self.assertEqual(gb["plugin"], "nav2_theta_star_planner::ThetaStarPlanner")
            self.assertAlmostEqual(beh["max_rotational_vel"], 0.55)
            self.assertAlmostEqual(beh["min_rotational_vel"], 0.22)
            self.assertAlmostEqual(beh["rotational_acc_lim"], 2.2)
            self.assertAlmostEqual(vs["max_velocity"][2], 0.78)
            self.assertAlmostEqual(vs["max_accel"][2], 2.2)
            self.assertAlmostEqual(vs["max_decel"][2], -2.2)

        with patch.dict(os.environ, {**clean_env, "TB4_SLAM_ANGLE_VAR": "-0.1"}, clear=True):
            with self.assertRaises(ValueError):
                slam_params()
        with patch.dict(os.environ, {**clean_env, "TB4_MAX_W": "0.90"}, clear=True):
            with self.assertRaises(ValueError):
                nav_params(0.306, 0.40, 0.30)

    def test_wave5_run_batch_per_arm_angular_and_dry_run(self):
        runner_batch = Path(__file__).resolve().parents[4] / "run_batch_1128.py"
        arms_w5 = Path(__file__).resolve().parents[4] / "candidates/arms_wave5.json"
        if not runner_batch.is_file() or not arms_w5.is_file():
            self.skipTest("run_batch_1128.py or arms_wave5.json missing")
        res = subprocess.run(
            [
                sys.executable, str(runner_batch),
                "--host-mode", "dev",
                "--arms-json", str(arms_w5),
                "--worlds", "div_v1_00",
                "--dry-run",
            ],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("max_w=0.7", res.stdout)
        self.assertIn("scan_w=0.5", res.stdout)
        self.assertIn("max_w=0.78", res.stdout)
        self.assertIn("scan_w=0.55", res.stdout)
        self.assertIn("max_w=0.75", res.stdout)

    def test_wave4_close_refine_dist_and_stationary_dwell(self):
        from autopilot_package.autopilot import Autopilot

        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        n.limit = 600.0
        n.target_count = 3
        n.finished = False
        n.last_status = 100.0
        n.last_clock = 0.0
        n.clock_wall = time.monotonic()
        n.goal = object()
        n.pending = False
        n.cancel_requested = False
        n.action_kind = "approach"
        n.targeting = 23
        n.close_range_fusion_m = 1.50
        n.close_range_min_samples = 4
        n.final_close_refine_s = 7.0
        n.final_close_refine_dist_m = 1.38
        n.final_close_refine_min_samples = 12
        n._final_refine_until = None
        # Case 1 (w3a_r02 style): 9 moving samples at 1.43m -> holds until <= 1.38m and >= 12 samples
        n.tracks = {
            1: {"confirmed": True},
            2: {"confirmed": True},
            23: {"confirmed": True, "close_points": [np.zeros(3)] * 9, "quality_closest": 1.43},
        }
        n.robot = lambda: np.array([0.0, 0.0])
        n.finish = Mock()
        n.report = Mock()
        t_now = [532.9]
        n.now = lambda: t_now[0]

        Autopilot.tick(n)
        n.finish.assert_not_called()

        # Reaches 12 samples at 1.43m, still > 1.38m target_dist -> continues closing while approach active
        t_now[0] = 534.0
        n.tracks[23]["close_points"] = [np.zeros(3)] * 12
        Autopilot.tick(n)
        n.finish.assert_not_called()

        # Crosses <= 1.38m with 12 samples -> finishes at 535.5s (< 7.0s cap)
        t_now[0] = 535.5
        n.tracks[23]["quality_closest"] = 1.35
        Autopilot.tick(n)
        n.finish.assert_called_once_with("all_targets_found")

        # Case 2 (stationary arrival at goal=None with <12 samples): holds <= 1.8s stationary dwell then finishes
        n.finish.reset_mock()
        n._final_refine_until = None
        n.goal = None
        n.tracks[23] = {"confirmed": True, "close_points": [np.zeros(3)] * 6, "quality_closest": 1.42}
        t_now[0] = 400.0
        Autopilot.tick(n)
        n.finish.assert_not_called()
        t_now[0] = 401.2
        Autopilot.tick(n)
        n.finish.assert_not_called()
        n.tracks[23]["close_points"] = [np.zeros(3)] * 12
        Autopilot.tick(n)
        n.finish.assert_called_once_with("all_targets_found")

    def test_no_progress_adds_temp_goal_block(self):
        n = object.__new__(da.DemoAutopilot)
        n.progress_timeout = 20.0
        n.progress_gain = 0.25
        n.goal = object()
        n.pending = False
        n.action_kind = "explore"
        n.goal_xy = (-2.02, 1.66)
        n.goal_start_xy = (0.0, 0.0)
        n.action_start = 474.0
        n.prog_best = 2.4
        n.prog_t = 474.0
        n.prog_cancelled = False
        n.no_progress = 0
        n._prog_hist = da.deque([(480.0, 0.0, 0.0), (496.0, 0.05, 0.0)])
        n.blocked = da.BlockedZones(1.3, 0.6)
        n.trail = SimpleNamespace(points=[])
        n.stuck = SimpleNamespace(failed=Mock())
        n.failed_goal_cooldown_s = 45.0
        n.failed_goal_cooldown_radius_m = 0.90
        n._temp_goal_blocks = []
        n.cancel = Mock()
        n._publish_blocked = Mock()
        n.event = Mock()

        da.DemoAutopilot._watch_progress(n, np.array([0.05, 0.0, 0.0]), 496.3)
        self.assertTrue(n.prog_cancelled)
        self.assertTrue(n._temp_blocked((-2.72, 1.96), 500.0))
        self.assertFalse(n._temp_blocked((-2.72, 1.96), 542.0))

    def test_run_isaac_1128_pythonpath_precedence(self):
        runner = Path(__file__).resolve().parents[4] / "run_isaac_1128.py"
        if not runner.is_file():
            self.skipTest(f"run_isaac_1128.py not present at {runner}")
        txt = runner.read_text()
        self.assertIn("ws_src/autopilot_package", txt)
        self.assertIn("autopilot_package_sha256", txt)
        # Ensure ws_src/autopilot_package precedes ws_src/osp_tb4 and inherited PYTHONPATH
        idx_ap = txt.index("ws_src/autopilot_package")
        idx_osp = txt.index("ws_src/osp_tb4", idx_ap)
        self.assertLess(idx_ap, idx_osp)

    def test_arms_wave6_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave6.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave6.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 3)
        for arm in arms:
            self.assertFalse(any(k.startswith("TB4_SLAM_") for k in arm.get("extra_env", {})), arm)
            ov = arm["overrides"]
            self.assertIs(ov.get("raised_clearance_all_tiers"), False)
            self.assertAlmostEqual(ov.get("tier1_raised_clearance_m"), 0.23)
            self.assertEqual(ov.get("tier1_probe_limit"), 6)
            self.assertTrue(ov.get("global_view_tsp"))
            self.assertEqual(ov.get("min_frontier_cells"), 8)
        self._run_arms_preflight_init("arms_wave6.json")

    def test_wave6_min_frontier_cells(self):
        from local_views import frontier_goals_outside

        grid = np.zeros((30, 30), dtype=np.int8)
        # Small 6-cell free pocket (rows 3..5, cols 2..3) bordering unknown (4, 4) inside wall (2..6, 2..6)
        grid[2:7, 2:7] = 100
        grid[4, 4] = -1
        grid[3:6, 2:4] = 0
        # Larger unknown pocket at rows 20..22, cols 20..22
        grid[20:23, 20:23] = -1
        origin = (0.0, 0.0, 0.0)
        res = 0.50
        robot = np.array([0.25, 4.25])  # cell (8, 0), clear of obstacles and >= 0.55m from both pockets
        pts_default = frontier_goals_outside([], grid, res, origin, robot, min_frontier_cells=3)
        pts_pruned = frontier_goals_outside([], grid, res, origin, robot, min_frontier_cells=8)
        self.assertEqual(len(pts_default), 2)
        self.assertEqual(len(pts_pruned), 1)
        self.assertGreater(float(pts_pruned[0][0]), 8.0)

    def test_wave6_global_view_tsp_and_staged_tiers(self):
        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        n.now = lambda: 250.0
        n.limit = 600.0
        n.global_every = 1
        n.global_after = 80.0
        n.global_min_gain = 4
        n.global_cooldown_s = 8.0
        n.global_late_min_gain = 4
        n.global_late_after_s = 360.0
        n.global_explore_min_gain = 16
        n.global_explore_max_path_m = 4.5
        n.global_late_cooldown_s = 8.0
        n.global_defer_while_frontiers = True
        n.global_view_tsp = True
        n.global_view_tsp_min_sep_m = 2.2
        n.global_view_phase2_tiers = "16,10,6,4"
        n._last_global_t = 230.0
        n.frontier_streak = 0
        n.local_streak = 0
        n.local_max_streak = 1
        n.local_radius = 3.0
        n.local_min_gain = 4
        n.tsp_exploration = True
        n.tsp_frontier_only = True
        n.tsp_local_first = False
        n.tsp_clearance = 0.27
        n.travel_speed = 0.30
        n.max_w = 0.70
        n.visits = None
        n.tiers = None
        n.visibility = object()
        n.blocked = da.BlockedZones(1.3, 0.6)
        n._temp_blocked = lambda xy, t: False
        n._allowed = lambda xy: (True, "ok")
        n._view_eligible = lambda g, r, o: None
        n._active_end_filter = lambda: None
        n._off_raised = lambda c, key=None: c
        n._prefer_interior = lambda c, key=None: c
        n._pose = lambda: (1.0, 1.0, 0.0)
        n.measured = lambda name, fn: fn()
        n.event = Mock()
        n.global_choice = None

        grid = np.zeros((80, 80), dtype=np.int8)
        calls = []

        def fake_local_views(vis, g, res, origin, robot, visited, max_path=None, min_gain=3, limit=8, memory=None, eligible=None):
            calls.append((min_gain, limit))
            pool = [
                (20.0, np.array([1.2, 1.0]), 0.5, 4),
                (9.0, np.array([2.0, 2.0]), 1.4, 11),
                (8.5, np.array([2.5, 2.1]), 1.6, 10),   # < 2.2m from [2.0, 2.0] -> deduplicated
                (6.0, np.array([6.0, 2.0]), 5.2, 14),
                (5.5, np.array([2.0, 6.0]), 5.2, 12),
            ]
            return [v for v in pool if v[3] >= min_gain]

        with patch.object(da, "local_camera_views", side_effect=fake_local_views):
            res_pts = da.DemoAutopilot._frontier_views(n, grid, 0.1, (0.0, 0.0, 0.0), np.array([1.0, 1.0]), (), [])
        self.assertEqual(calls, [(4, None)])
        self.assertEqual(len(res_pts), 3)
        self.assertTrue(any(c.args[0] == "tsp_plan" and c.kwargs.get("phase") == "global_view_p2" for c in n.event.call_args_list))

        # Verify TF fallback returns single _prefer_interior point without raising
        n._pose = Mock(side_effect=da.TransformException("no tf"))
        n.event.reset_mock()
        with patch.object(da, "local_camera_views", side_effect=fake_local_views):
            fb_pts = da.DemoAutopilot._frontier_views(n, grid, 0.1, (0.0, 0.0, 0.0), np.array([1.0, 1.0]), (), [])
        self.assertEqual(len(fb_pts), 1)
        np.testing.assert_allclose(fb_pts[0], [2.0, 2.0])

    def test_wave6_outline_phase2_cooldown(self):
        from outline_inspection import OutlineInspection

        for defer in (True, False):
            oi = OutlineInspection(0.245, max_goals=12, defer_while_frontiers=defer, phase2_cooldown_s=28.0)
            oi.plans[(0.0, 0.0)] = SimpleNamespace(center=(1.0, 0.0))
            dummy_view = SimpleNamespace(target=(1.0, 0.0), yaw=0.0, xy=(0.0, 0.0), seconds=1.0)
            oi.dispatch(dummy_view, 200.0)
            oi.active = False
            oi.next_plan = -math.inf
            self.assertFalse(oi.due(210.0, 390.0, 1, has_frontier=False))
            self.assertTrue(oi.due(228.5, 371.5, 1, has_frontier=False))

    def test_wave6_still_close_points_priority_reseed_and_refine(self):
        from autopilot_package.autopilot import Autopilot

        n = object.__new__(da.DemoAutopilot)
        n.started = 0.0
        n.limit = 600.0
        n.target_count = 3
        n.finished = False
        n.last_status = 100.0
        n.last_clock = 0.0
        n.clock_wall = time.monotonic()
        n.goal = None
        n.pending = False
        n.cancel_requested = False
        n.action_kind = "approach"
        n.targeting = 612
        n.irls_marker_fusion = True
        n.close_range_fusion_m = 1.40
        n.close_range_min_samples = 5
        n.final_close_refine_s = 7.0
        n.final_close_refine_dist_m = 1.25
        n.final_close_refine_min_samples = 10
        n._final_refine_until = None
        n.track_reseed = True
        n.track_alt = {}
        n.track_reseeds = 0
        n.marker_reacquire = False
        n.strict_marker_tf = False
        n.furniture_end_looks = False
        n.abeam_glance = False
        n.surface_route = None
        n.batch = None
        n.pending_structures = da.deque()
        n.scan_is_full = False
        n.action_start = 0.0
        n.need_scan = False
        n.force_scan = False
        n.cancel = Mock()
        n.tf_point = lambda xyz, source="odom", target="map": np.asarray(xyz, dtype=float)
        n.robot = lambda: np.array([0.0, 0.0])
        n.now = lambda: 100.0
        n.event = Mock()
        n.tracks = {}
        n.finish = Mock()
        n.report = Mock()

        # Check _on_odom stationary flag gating
        msg_odom = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=100, nanosec=0)),
            twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=0.0, y=0.0), angular=SimpleNamespace(z=0.50))),
        )
        da.DemoAutopilot._on_odom(n, msg_odom)
        self.assertFalse(n._robot_still_for_fusion)

        def make_marker_msg(xyz, stamp_s):
            sec = int(stamp_s)
            nsec = int(round((stamp_s - sec) * 1e9))
            m = SimpleNamespace(
                id=612,
                header=SimpleNamespace(frame_id="odom", stamp=SimpleNamespace(sec=sec, nanosec=nsec)),
                pose=SimpleNamespace(position=SimpleNamespace(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))),
                text=json.dumps({"reproj_err_px": 0.4, "depth_z_m": 1.0, "normal_odom": [-1.0, 0.0, 0.0], "size_m": 0.163, "minimum_edge_px": 40.0, "quiet_zone_passed": True}),
            )
            return SimpleNamespace(markers=[m])

        # Moving close samples (span < 0.8s so still unconfirmed) only populate close_points
        for i in range(6):
            Autopilot.observations(n, make_marker_msg((1.10, 0.15, 0.2), 100.0 + 0.05 * i))
        self.assertEqual(len(n.tracks[612]["close_points"]), 6)
        self.assertEqual(len(n.tracks[612]["still_close_points"]), 0)
        est_moving = Autopilot.point_estimate(n, n.tracks[612])
        self.assertAlmostEqual(float(est_moving[1]), 0.15, places=3)

        # Stationary close samples supersede moving close_points once len >= max(4, min_n)=5
        msg_odom.twist.twist.angular.z = 0.02
        da.DemoAutopilot._on_odom(n, msg_odom)
        self.assertTrue(n._robot_still_for_fusion)
        for i in range(5):
            Autopilot.observations(n, make_marker_msg((1.00, 0.00, 0.2), 100.4 + 0.05 * i))
        self.assertFalse(n.tracks[612]["confirmed"])
        self.assertEqual(len(n.tracks[612]["still_close_points"]), 5)
        est_still = Autopilot.point_estimate(n, n.tracks[612])
        self.assertAlmostEqual(float(est_still[0]), 1.00, places=3)
        self.assertAlmostEqual(float(est_still[1]), 0.00, places=3)

        # _reseed_track clears still_close_* keys cleanly on unconfirmed track
        for i in range(5):
            reseeded = da.DemoAutopilot._reseed_track(n, 612, [3.0, 3.0, 0.2], 110.0 + 0.2 * i)
        self.assertTrue(reseeded)
        self.assertEqual(len(n.tracks[612]["still_close_points"]), 0)
        self.assertEqual(len(n.tracks[612]["still_close_ranges"]), 0)
        self.assertEqual(len(n.tracks[612]["still_close_reproj"]), 0)

        # final_close_refine holds up to 1.2s when goal is None after Target-3 approach until still_close_points >= 5
        t_now = [200.0]
        n.now = lambda: t_now[0]
        n.tracks = {
            1: {"confirmed": True},
            2: {"confirmed": True},
            612: {
                "confirmed": True,
                "close_points": [np.zeros(3)] * 12,
                "still_close_points": [np.zeros(3)] * 2,
                "quality_closest": 1.05,
            },
        }
        Autopilot.tick(n)
        n.finish.assert_not_called()
        t_now[0] = 201.0
        Autopilot.tick(n)
        n.finish.assert_not_called()
        n.tracks[612]["still_close_points"] = [np.zeros(3)] * 5
        Autopilot.tick(n)
        n.finish.assert_called_once_with("all_targets_found")

        # If still_close_points stays < 5, cap finishes cleanly at 1.2s
        n.finish.reset_mock()
        n._final_refine_until = None
        n.tracks[612]["still_close_points"] = [np.zeros(3)] * 2
        t_now[0] = 210.0
        Autopilot.tick(n)
        n.finish.assert_not_called()
        t_now[0] = 211.25
        Autopilot.tick(n)
        n.finish.assert_called_once_with("all_targets_found")

    def test_wave6_tiered_seen_probes_six_poses(self):
        from tiered_seen import Tiers

        node = SimpleNamespace(
            seen_size_m=0.05, size_min=0.15, size_agnostic=False, face_views=True, seen_edge=22.0,
            visibility=SimpleNamespace(cell_size=0.15, max_range=2.2),
            raised=SimpleNamespace(cell=0.05, version=1, world_cells=lambda: np.array([[0.5, 0.0]])),
            now=lambda: 50.0,
            event=Mock(),
            grid_info=lambda: (np.zeros((20, 20), dtype=np.int8), 0.1, (-1.0, -1.0, 0.0)),
        )
        self.assertEqual(Tiers(node, switch_s=135.0, clearance=0.23, all_tiers=False, path_check=False).probe_limit, 2)
        t = Tiers(node, switch_s=135.0, clearance=0.23, all_tiers=False, path_check=False, probe_limit=6)
        probed = []

        def fake_probe(start, goal):
            probed.append(goal)
            return [tuple(start), goal]

        t.probe = fake_probe
        poses = [np.array([float(i + 1), 0.0]) for i in range(7)]
        with patch("clearance_path.validate", side_effect=[
            (False, 0.1, "raised"),
            (False, 0.1, "raised"),
            (False, 0.1, "raised"),
            (False, 0.1, "raised"),
            (True, 0.30, "clear"),
        ]):
            kept = t.safe_hops(node, np.array([0.0, 0.0]), poses)
        self.assertEqual(len(probed), 5)
        self.assertEqual(len(kept), 1)
        np.testing.assert_allclose(kept[0], [5.0, 0.0])

    def test_arms_wave7_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave7.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave7.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        for arm in arms:
            self.assertFalse(any(k.startswith("TB4_SLAM_") for k in arm.get("extra_env", {})), arm)
            ov = arm["overrides"]
            self.assertIs(ov.get("raised_clearance_all_tiers"), False)
            self.assertAlmostEqual(ov.get("tier1_raised_clearance_m"), 0.23)
            self.assertEqual(ov.get("tier1_probe_limit"), 6)
            self.assertTrue(ov.get("global_view_tsp"))
            self.assertTrue(ov.get("global_view_late_interleave"))
            self.assertGreater(ov.get("still_close_hold_s", 0.0), 0.5)
            self.assertGreater(ov.get("close_fusion_max_w", 0.0), 0.1)
            self.assertGreater(ov.get("global_view_tsp_dedup_sep_m", 0.0), 1.0)
        self._run_arms_preflight_init("arms_wave7.json", expected_count=2)

    def test_wave7_local_views_dedup_before_limit_and_heartbeat(self):
        from local_views import local_camera_views

        grid = np.zeros((40, 40), dtype=np.int8)
        # Cluster A near robot (2.5, 2.5): 16 unseen boundary cells
        # Cluster B far across studio (15.5, 15.5): 30 unseen boundary cells
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100
        grid[32:38, 32:38] = 100
        vis = Mock()
        vis.cell_size = 0.05

        def fake_surfaces(g, res, orig, xy):
            x, y = float(xy[0]), float(xy[1])
            if x < 6.0 and y < 6.0:
                pts = np.array([[1.0 + 0.06 * i, 1.0] for i in range(16)])
            elif x > 13.0 and y > 13.0:
                pts = np.array([[15.5 + 0.06 * i, 15.5] for i in range(32)])
            else:
                pts = np.empty((0, 2))
            return np.zeros(len(pts)), pts

        vis.surfaces.side_effect = fake_surfaces
        vis.novel_mask.side_effect = lambda pts: np.ones(len(pts), dtype=bool)
        beats = []
        # Default (dedup_sep=0, dist_weight=0.5, limit=5) gets filled by Cluster A alone
        old_views = local_camera_views(vis, grid, 0.5, (0.0, 0.0, 0.0), np.array([2.5, 2.5]),
                                       max_path=40.0, min_gain=4, limit=5)
        self.assertTrue(all(v[1][0] < 8.0 for v in old_views))
        # Wave 7 (dist_weight=0.08, dedup_sep=2.0, heartbeat): suppresses redundant Cluster A cells before limit!
        new_views = local_camera_views(vis, grid, 0.5, (0.0, 0.0, 0.0), np.array([2.5, 2.5]),
                                       max_path=40.0, min_gain=4, limit=5,
                                       dist_weight=0.08, dedup_sep=2.0, heartbeat=lambda: beats.append(1))
        self.assertGreater(len(beats), 0)
        self.assertTrue(any(v[1][0] > 12.0 and v[3] == 32 for v in new_views))

    def test_wave7_global_view_late_interleave_and_tier_fallthrough(self):
        n = object.__new__(da.DemoAutopilot)
        n.now = lambda: 340.0
        n.started = 0.0
        n.visits = None
        n.tiers = None
        n.visibility = object()
        n.global_every = 1
        n.global_after = 80.0
        n.global_cooldown_s = 8.0
        n.global_min_gain = 4
        n.global_late_min_gain = 4
        n.global_late_after_s = 300.0
        n.global_late_cooldown_s = 8.0
        n.global_view_late_interleave = True
        n.global_view_late_interleave_cooldown_s = 28.0
        n.global_explore_min_gain = 16
        n.global_explore_max_path_m = 4.5
        n.global_defer_while_frontiers = True
        n.global_view_tsp = True
        n.global_view_tsp_min_sep_m = 2.2
        n.global_view_phase2_tiers = "16,10,6"
        n.global_view_tsp_dist_weight = 0.08
        n.global_view_tsp_dedup_sep_m = 1.8
        n.global_view_tsp_min_views = 4
        n.global_view_tsp_max_k = 10
        n.frontier_streak = 0
        n._last_global_t = 300.0
        n.local_streak = 0
        n.local_max_streak = 1
        n.tsp_exploration = False
        n.travel_speed = 0.30
        n.max_w = 0.72
        n.tsp_clearance = 0.27
        n.blocked = SimpleNamespace(blocks=lambda xy: False)
        n._allowed = lambda xy: (True, "")
        n._active_end_filter = lambda: None
        n._off_raised = lambda seq, key=None: seq
        n._view_eligible = lambda g, r, o: None
        n._pose = lambda: np.array([1.0, 1.0, 0.0])
        n.timings = {}
        n.measured = lambda name, fn: fn()
        n.heartbeat = Mock()
        n.event = Mock()

        calls = []
        combined_views = [
            (9.0, np.array([2.0, 2.0]), 1.2, 18),
            (8.0, np.array([5.5, 2.0]), 4.5, 12),
            (7.5, np.array([8.5, 5.5]), 9.0, 14),
            (7.0, np.array([2.0, 8.5]), 7.5, 13),
        ]

        def fake_lcv(*args, **kwargs):
            mg = kwargs["min_gain"]
            calls.append((mg, kwargs.get("dist_weight"), kwargs.get("dedup_sep"), kwargs.get("limit")))
            return [v for v in combined_views if v[3] >= mg]

        grid = np.zeros((24, 24), dtype=np.int8)
        residual_frontiers = [np.array([9.0, 9.0])]
        with patch.object(da, "local_camera_views", side_effect=fake_lcv):
            with patch.object(da, "plan_tsp_order", return_value=(
                [dict(xy=np.array([5.5, 2.0]), kind="coverage", extra=combined_views[1])],
                {"k": 4, "tour_cost_s": 25.0, "greedy_cost_s": 32.0, "saved_s": 7.0, "solve_ms": 1.0},
            )):
                out = n._frontier_views(grid, 0.5, (0.0, 0.0, 0.0), np.array([1.0, 1.0]), (), residual_frontiers)
        self.assertEqual(calls, [(6, 0.08, 0.0, None)])
        self.assertEqual(len(out), 2)
        np.testing.assert_allclose(out[0], [5.5, 2.0])

    def test_wave7_close_fusion_max_w_blocks_spin_and_no_qpts_backfill(self):
        from autopilot_package.autopilot import Autopilot

        n = object.__new__(Autopilot)
        n.irls_marker_fusion = True
        n.close_range_fusion_m = 1.4
        n.close_range_min_samples = 3
        n.close_fusion_max_w = 0.30
        n.still_close_hold_s = 1.2
        n.confirm_max_range_m = 1.65
        n.min_edge = 0.0
        n.size_agnostic = False
        n.size_min = 0.10
        n.size_max = 0.25
        n.marker_reacquire = False
        n.excluded = set()
        n.strict_marker_tf = False
        n.strict_marker_ft = False
        n.reacquire_height_px = None
        n.tracks = {}
        n.captured = set()
        n.capture_ranges = {}
        n.confirmed = set()
        n.target_count = 3
        n.limit = 600.0
        n.started = 0.0
        n.finished = False
        n.now = lambda: 20.0
        n.event = Mock()
        robot_xy = [np.array([2.80, 5.58])]
        n.robot = lambda: robot_xy[0]
        n.tf_point = lambda xyz, source="odom", target="map": np.asarray(xyz, dtype=float)

        def make_marker_msg(xyz, stamp_s):
            sec = int(stamp_s)
            nsec = int(round((stamp_s - sec) * 1e9))
            m = SimpleNamespace(
                id=204,
                header=SimpleNamespace(frame_id="odom", stamp=SimpleNamespace(sec=sec, nanosec=nsec)),
                pose=SimpleNamespace(position=SimpleNamespace(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2]))),
                text=json.dumps({
                    "reproj_err_px": 0.1,
                    "depth_z_m": float(np.linalg.norm(np.asarray(xyz[:2]) - robot_xy[0])),
                    "normal_odom": [-1.0, 0.0, 0.0],
                    "size_m": 0.15,
                    "minimum_edge_px": 80.0,
                    "quiet_zone_passed": True,
                }),
            )
            return SimpleNamespace(markers=[m])

        # 4 clean mid-range samples at [5.00, 5.58] (r=2.2m, |w|=0.0)
        n._robot_odom_w = 0.0
        n._robot_still_for_fusion = True
        for dt_i in range(4):
            Autopilot.observations(n, make_marker_msg([5.00, 5.58, 0.10], 10.0 + 0.1 * dt_i))
        # 4 high-spin skewed close samples at [4.90, 5.63] (r=1.30m, |w|=0.62 > 0.30)
        robot_xy[0] = np.array([3.60, 5.63])
        n._robot_odom_w = -0.62
        n._robot_still_for_fusion = False
        for dt_i in range(4):
            Autopilot.observations(n, make_marker_msg([4.90, 5.63, 0.10], 12.0 + 0.1 * dt_i))

        tr = n.tracks[204]
        self.assertEqual(len(tr["close_points"]), 0)
        self.assertEqual(len(tr["still_close_points"]), 0)
        est = Autopilot.point_estimate(n, tr)
        # Must NOT backfill the w=-0.62 close samples from quality_points!
        np.testing.assert_allclose(est[:2], [5.00, 5.58], atol=0.02)

    def test_wave7_still_close_hold_for_confirmed_mid_and_final_target(self):
        from autopilot_package.autopilot import Autopilot

        # 1) _release_confirmed_inspection keeps brief still hold when still_close_points < 4
        n = object.__new__(da.DemoAutopilot)
        t_now = [141.9]
        n.now = lambda: t_now[0]
        n.started = 0.0
        n.limit = 600.0
        n.still_close_hold_s = 1.2
        n.close_range_fusion_m = 1.4
        n.observe_until = 143.9
        n.force_scan = True
        n.need_scan = True
        n._inspection_done_at = 141.9
        n._inspection_wait = (204, 143.9, 0.0, False)
        n.tracks = {204: {"confirmed": True, "closest": 1.25, "still_close_points": [[5.0, 5.58, 0.1]]}}
        n.event = Mock()
        n._release_confirmed_inspection()
        self.assertIsNotNone(n._inspection_wait)
        self.assertAlmostEqual(n.observe_until, 143.1, places=3)
        n.tracks[204]["still_close_points"] = [[5.0, 5.58, 0.1]] * 4
        t_now[0] = 142.3
        n._release_confirmed_inspection()
        self.assertIsNone(n._inspection_wait)
        n.event.assert_called_once()

        # 2) final_close_refine cancels active drive-by approach and holds for still_close_points >= 4
        ap = object.__new__(Autopilot)
        ap_t = [271.4]
        ap.now = lambda: ap_t[0]
        ap.started = 0.0
        ap.limit = 600.0
        ap.target_count = 3
        ap.finished = False
        ap.last_clock = 0.0
        ap.clock_wall = time.monotonic()
        ap.confirmed = {2, 204, 68}
        ap.targeting = 68
        ap.action_kind = "approach"
        ap.action_start = 265.0
        ap.action_timeout = 45.0
        ap.goal = object()
        ap.pending = False
        ap.cancel_requested = False
        ap.goal_xy = np.array([14.2, -2.6])
        ap.robot = lambda: np.array([14.2, -2.6])
        ap._robot_still_for_fusion = False
        ap.close_range_fusion_m = 1.4
        ap.close_range_min_samples = 5
        ap.final_close_refine_s = 7.0
        ap.final_close_refine_dist_m = 1.25
        ap.final_close_refine_min_samples = 10
        ap.still_close_hold_s = 1.2
        ap._final_refine_until = None
        ap.last_status = 270.0
        ap.tracks = {
            1: {"confirmed": True},
            2: {"confirmed": True},
            68: {"confirmed": True, "close_points": [[14.5, -3.6, 0.2]] * 10, "quality_closest": 1.14, "still_close_points": []},
        }
        ap.cancel = Mock(side_effect=lambda: setattr(ap, "cancel_requested", True))
        ap.finish = Mock()
        ap.report = Mock()
        Autopilot.tick(ap)
        ap.cancel.assert_called_once()
        ap.finish.assert_not_called()
        ap.goal = None
        ap.tracks[68]["still_close_points"] = [[14.55, -3.60, 0.2]] * 4
        ap_t[0] = 271.8
        Autopilot.tick(ap)
        ap.finish.assert_called_once_with("all_targets_found")

    def test_wave8_slam_min_angle_pen_and_angle_var_env(self):
        from make_params import slam_params

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("TB4_SLAM_")}
        with patch.dict(os.environ, clean_env, clear=True):
            slam_def = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_def["angle_variance_penalty"], 0.1)
            self.assertAlmostEqual(slam_def["minimum_angle_penalty"], 0.5)
            self.assertAlmostEqual(slam_def["distance_variance_penalty"], 0.5)
            self.assertAlmostEqual(slam_def["fine_search_angle_offset"], 0.00349)

        for angle_var in ("1.0", "1.5"):
            with patch.dict(os.environ, {
                **clean_env,
                "TB4_SLAM_ANGLE_VAR": angle_var,
                "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            }, clear=True):
                slam_w8 = slam_params()["slam_toolbox"]["ros__parameters"]
                self.assertAlmostEqual(slam_w8["angle_variance_penalty"], float(angle_var))
                self.assertAlmostEqual(slam_w8["minimum_angle_penalty"], 0.9)
                self.assertAlmostEqual(slam_w8["distance_variance_penalty"], 0.5)
                self.assertAlmostEqual(slam_w8["fine_search_angle_offset"], 0.00349)

        for bad in ("0.0", "-0.2", "1.1"):
            with patch.dict(os.environ, {**clean_env, "TB4_SLAM_MIN_ANGLE_PEN": bad}, clear=True):
                with self.assertRaises(ValueError):
                    slam_params()

    def test_wave8_single_pass_multitier_nbv(self):
        n = object.__new__(da.DemoAutopilot)
        n.now = lambda: 340.0
        n.started = 0.0
        n.visits = None
        tier_obj = SimpleNamespace(
            planner=lambda v: v,
            tier=2,
            count=[0, 0],
            safe_hops=Mock(side_effect=lambda node, robot, seq, key=None: list(seq)),
        )
        n.tiers = tier_obj
        n.visibility = object()
        n.global_every = 1
        n.global_after = 80.0
        n.global_cooldown_s = 8.0
        n.global_min_gain = 4
        n.global_late_min_gain = 4
        n.global_late_after_s = 240.0
        n.global_late_cooldown_s = 8.0
        n.global_view_late_interleave = True
        n.global_view_late_interleave_cooldown_s = 28.0
        n.global_explore_min_gain = 16
        n.global_explore_max_path_m = 4.5
        n.global_defer_while_frontiers = True
        n.global_view_tsp = True
        n.global_view_tsp_min_sep_m = 2.5
        n.global_view_phase2_tiers = "16,10,6,4"
        n.global_view_tsp_dist_weight = 0.08
        n.global_view_tsp_dedup_sep_m = 2.2
        n.global_view_tsp_min_views = 4
        n.global_view_tsp_max_k = 14
        n.frontier_streak = 0
        n._last_global_t = 300.0
        n.local_streak = 0
        n.local_max_streak = 1
        n.tsp_exploration = False
        n.travel_speed = 0.30
        n.max_w = 0.73
        n.tsp_clearance = 0.27
        n.blocked = SimpleNamespace(blocks=lambda xy: False)
        n._allowed = lambda xy: (True, "")
        n._active_end_filter = lambda: None
        n._off_raised = lambda seq, key=None: seq
        n._view_eligible = lambda g, r, o: None
        n._pose = lambda: np.array([1.0, 1.0, 0.0])
        n.timings = {}
        n.measured = lambda name, fn: fn()
        n._exec_heartbeat = Mock()
        n.event = Mock()

        calls = []
        raw_pool = [
            (18.0, np.array([2.0, 2.0]), 1.0, 18),
            (17.5, np.array([2.4, 2.2]), 1.2, 18),  # within dedup_sep=2.2 of (2.0,2.0)
            (11.0, np.array([6.0, 2.0]), 5.0, 11),
            (7.5, np.array([10.0, 2.0]), 9.0, 8),
            (7.0, np.array([2.0, 10.0]), 9.0, 7),
        ]

        def fake_lcv(*args, **kwargs):
            calls.append((kwargs["min_gain"], kwargs.get("dist_weight"), kwargs.get("dedup_sep"), kwargs.get("limit"), kwargs.get("heartbeat")))
            return list(raw_pool)

        grid = np.zeros((24, 24), dtype=np.int8)
        with patch.object(da, "local_camera_views", side_effect=fake_lcv):
            with patch.object(da, "plan_tsp_order", return_value=(
                [dict(xy=np.array([6.0, 2.0]), kind="coverage", extra=raw_pool[2])],
                {"k": 4, "tour_cost_s": 25.0, "greedy_cost_s": 32.0, "saved_s": 7.0, "solve_ms": 1.0},
            )) as mock_tsp:
                out = n._frontier_views(grid, 0.5, (0.0, 0.0, 0.0), np.array([1.0, 1.0]), (), [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:4], (4, 0.08, 0.0, None))
        self.assertIs(calls[0][4], n._exec_heartbeat)
        self.assertEqual(tier_obj.safe_hops.call_count, 1)
        self.assertEqual(tier_obj.count[1], len(raw_pool))
        tsp_distinct = mock_tsp.call_args.args[5]
        # Tier 16 (1 after NMS) & Tier 10 (2 after NMS) fell through to Tier 6 (4 after NMS)!
        self.assertEqual(len(tsp_distinct), 4)
        self.assertGreaterEqual(n._exec_heartbeat.call_count, 3)  # before/after _plan_global + before plan_tsp_order + TSP bracket
        self.assertEqual(len(out), 1)
        np.testing.assert_allclose(out[0], [6.0, 2.0])

    def test_arms_wave8_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave8.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave8.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        for arm in arms:
            self.assertEqual(arm.get("ws_dir"), "ws_w3", arm)
            ee = arm.get("extra_env", {})
            self.assertEqual(ee.get("TB4_NAV2_STACK"), "smac_rpp", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_ANGLE_PEN"), "0.9", arm)
            self.assertIn(ee.get("TB4_SLAM_ANGLE_VAR"), ("1.0", "1.5"), arm)
            self.assertNotIn("TB4_SLAM_DIST_VAR", ee, arm)
            self.assertNotIn("TB4_SLAM_FINE_ANGLE_STEP", ee, arm)
            ov = arm["overrides"]
            self.assertIs(ov.get("raised_clearance_all_tiers"), False)
            self.assertAlmostEqual(ov.get("tier1_raised_clearance_m"), 0.23)
            self.assertEqual(ov.get("tier1_probe_limit"), 6)
            self.assertEqual(ov.get("min_frontier_cells"), 10)
            self.assertTrue(ov.get("global_view_tsp"))
            self.assertTrue(ov.get("global_view_late_interleave"))
        self._run_arms_preflight_init("arms_wave8.json", expected_count=2)

    def test_wave9_slam_env_overrides_and_untouched_defaults(self):
        from make_params import slam_params

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("TB4_SLAM_")}
        with patch.dict(os.environ, {
            **clean_env,
            "TB4_SLAM_MIN_DIST_PEN": "",
            "TB4_SLAM_LOOP_MAX_DIST": "  ",
            "TB4_SLAM_LOOP_MIN_CHAIN": "",
            "TB4_SLAM_LOOP_RESP_COARSE": "",
            "TB4_SLAM_LOOP_RESP_FINE": "",
        }, clear=True):
            slam_def = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_def["angle_variance_penalty"], 0.1)
            self.assertAlmostEqual(slam_def["distance_variance_penalty"], 0.5)
            self.assertAlmostEqual(slam_def["minimum_angle_penalty"], 0.5)
            self.assertAlmostEqual(slam_def["minimum_distance_penalty"], 0.5)
            self.assertAlmostEqual(slam_def["loop_search_maximum_distance"], 8.0)
            self.assertEqual(slam_def["loop_match_minimum_chain_size"], 6)
            self.assertAlmostEqual(slam_def["loop_match_minimum_response_coarse"], 0.35)
            self.assertAlmostEqual(slam_def["loop_match_minimum_response_fine"], 0.45)

        w9_env = {
            **clean_env,
            "TB4_SLAM_ANGLE_VAR": "2.0",
            "TB4_SLAM_DIST_VAR": "1.0",
            "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            "TB4_SLAM_MIN_DIST_PEN": "0.8",
            "TB4_SLAM_LOOP_MAX_DIST": "3.0",
            "TB4_SLAM_LOOP_MIN_CHAIN": "15",
            "TB4_SLAM_LOOP_RESP_COARSE": "0.50",
            "TB4_SLAM_LOOP_RESP_FINE": "0.65",
        }
        with patch.dict(os.environ, w9_env, clear=True):
            slam_w9 = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_w9["angle_variance_penalty"], 2.0)
            self.assertAlmostEqual(slam_w9["distance_variance_penalty"], 1.0)
            self.assertAlmostEqual(slam_w9["minimum_angle_penalty"], 0.9)
            self.assertAlmostEqual(slam_w9["minimum_distance_penalty"], 0.8)
            self.assertAlmostEqual(slam_w9["loop_search_maximum_distance"], 3.0)
            self.assertEqual(slam_w9["loop_match_minimum_chain_size"], 15)
            self.assertAlmostEqual(slam_w9["loop_match_minimum_response_coarse"], 0.50)
            self.assertAlmostEqual(slam_w9["loop_match_minimum_response_fine"], 0.65)

        for key, bad in (
            ("TB4_SLAM_MIN_DIST_PEN", "0.0"),
            ("TB4_SLAM_MIN_DIST_PEN", "1.1"),
            ("TB4_SLAM_LOOP_MAX_DIST", "0.0"),
            ("TB4_SLAM_LOOP_MIN_CHAIN", "0"),
            ("TB4_SLAM_LOOP_MIN_CHAIN", "15.5"),
            ("TB4_SLAM_LOOP_MIN_CHAIN", "abc"),
            ("TB4_SLAM_LOOP_RESP_COARSE", "0.0"),
            ("TB4_SLAM_LOOP_RESP_COARSE", "1.05"),
            ("TB4_SLAM_LOOP_RESP_FINE", "-0.1"),
            ("TB4_SLAM_LOOP_RESP_FINE", "1.2"),
        ):
            with patch.dict(os.environ, {**clean_env, key: bad}, clear=True):
                with self.assertRaises(ValueError, msg=f"{key}={bad}"):
                    slam_params()

    def test_wave9_coverage_scan_max_sectors_distinguishes_coverage_vs_explore(self):
        from visit_memory import VisitMemory

        def make_node(cov_sectors=6):
            node = object.__new__(da.DemoAutopilot)
            node.spin = object()
            node.visits = VisitMemory()
            node.perimeter_initial = node.sweep_initial = False
            node.scan_policy = "sector"
            node.near_sector = None
            node.scan_max_sectors = 2
            node.coverage_scan_max_sectors = cov_sectors
            node._arrival_scan_kind = None
            node.action_kind = None
            node.scan_visit_memory_ttl_s = 18.0
            node.scan_half_fov = lambda: 0.48
            node.scan_w = 0.55
            node.scan_dwell = 1.0
            node.drive_by_mode = "adaptive"
            node.drive_by_scan_min_rays = 5
            node.drive_by_explore_scan = True
            node.arrival_enabled = False
            node.need_scan = True
            node.force_scan = False
            node.map_msg = True
            node.now = lambda: 200.0
            node._pose = lambda: (0.0, 0.0, 0.0)
            node.grid_info = lambda: None
            # Novel rays across full 360 deg so sweep.headings produces >=6 sectors (>2, capped at 6)
            node._novel = lambda *_: np.linspace(-math.pi, math.pi, 36, endpoint=False)
            node.plan = {}
            node.event = Mock()
            node._publish_plan = node._reset_idle_evidence = Mock()
            node._sector_turn = Mock()
            node._defer_blocked_scan = lambda: False
            node.observed = []
            node.sweep_queue = []
            return node

        # 1) coverage / global_choice arrival sweeps up to coverage_scan_max_sectors=6
        cov_node = make_node(cov_sectors=6)
        cov_node.action_kind = "coverage"
        cov_node._handle_drive_by_arrival("coverage")
        self.assertTrue(cov_node.need_scan)
        self.assertEqual(cov_node._arrival_scan_kind, "coverage")
        with patch.object(da.Autopilot, "event"):
            cov_node.send(cov_node.spin, None, "scan")
        self.assertEqual(1 + len(cov_node.sweep_queue), 6)
        self.assertIsNone(cov_node._arrival_scan_kind)

        # 2) explore arrival stays capped at scan_max_sectors=2
        exp_node = make_node(cov_sectors=6)
        exp_node.action_kind = "explore"
        exp_node._handle_drive_by_arrival("explore")
        self.assertTrue(exp_node.need_scan)
        self.assertEqual(exp_node._arrival_scan_kind, "explore")
        with patch.object(da.Autopilot, "event"):
            exp_node.send(exp_node.spin, None, "scan")
        self.assertEqual(1 + len(exp_node.sweep_queue), 2)
        self.assertIsNone(exp_node._arrival_scan_kind)

        # 3) default coverage_scan_max_sectors=0 inherits scan_max_sectors=2
        def_node = make_node(cov_sectors=0)
        def_node.action_kind = "coverage"
        def_node._handle_drive_by_arrival("coverage")
        with patch.object(da.Autopilot, "event"):
            def_node.send(def_node.spin, None, "scan")
        self.assertEqual(1 + len(def_node.sweep_queue), 2)

    def test_arms_wave9_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave9.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave9.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        for arm in arms:
            self.assertEqual(arm.get("ws_dir"), "ws_w3", arm)
            self.assertAlmostEqual(arm.get("max_w"), 0.75)
            self.assertAlmostEqual(arm.get("scan_w"), 0.55)
            ee = arm.get("extra_env", {})
            self.assertEqual(ee.get("TB4_NAV2_STACK"), "smac_rpp", arm)
            self.assertEqual(ee.get("TB4_TRANSIT_XY_TOL"), "0.25", arm)
            self.assertEqual(ee.get("TB4_ROTATE_MIN_ANGLE"), "0.75", arm)
            self.assertEqual(ee.get("TB4_MIN_APPROACH_SPEED"), "0.17", arm)
            self.assertEqual(ee.get("TB4_SLAM_ANGLE_VAR"), "2.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_DIST_VAR"), "1.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_ANGLE_PEN"), "0.9", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_DIST_PEN"), "0.8", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_MAX_DIST"), "3.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_MIN_CHAIN"), "15", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_RESP_COARSE"), "0.50", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_RESP_FINE"), "0.65", arm)
            ov = arm["overrides"]
            self.assertEqual(ov.get("scan_max_sectors"), 2)
            self.assertEqual(ov.get("coverage_scan_max_sectors"), 6)
            self.assertEqual(ov.get("min_frontier_cells"), 10)
            self.assertIs(ov.get("raised_clearance_all_tiers"), False)
            self.assertAlmostEqual(ov.get("tier1_raised_clearance_m"), 0.23)
            self.assertEqual(ov.get("tier1_probe_limit"), 6)
        self._run_arms_preflight_init("arms_wave9.json", expected_count=2)

    def test_wave10_coverage_drive_by_min_rays_vs_explore(self):
        def make_node(exp_min=5, cov_min=1, rays=None):
            node = object.__new__(da.DemoAutopilot)
            node.drive_by_mode = "adaptive"
            node.drive_by_scan_min_rays = exp_min
            node.coverage_drive_by_min_rays = cov_min
            node.drive_by_explore_scan = True
            node.arrival_enabled = False
            node.force_scan = False
            node.need_scan = True
            node.map_msg = True
            node.scan_half_fov = lambda: 0.48
            node._pose = lambda: (0.0, 0.0, 0.0)
            node.grid_info = lambda: None
            r = np.array([0.05, 0.90, -0.90]) if rays is None else np.asarray(rays, float)
            node._novel = lambda *_: r
            return node

        # 2 rays outside +-28 deg: coverage (cov_min=1) scans, explore (exp_min=5 or 3) skips
        n = make_node(exp_min=5, cov_min=1)
        n._handle_drive_by_arrival("coverage")
        self.assertTrue(n.need_scan)
        self.assertEqual(n._arrival_scan_kind, "coverage")

        n_exp = make_node(exp_min=5, cov_min=1)
        n_exp._handle_drive_by_arrival("explore")
        self.assertFalse(n_exp.need_scan)

        n_exp3 = make_node(exp_min=3, cov_min=1)
        n_exp3._handle_drive_by_arrival("explore")
        self.assertFalse(n_exp3.need_scan)

        # cov_min=0 triggers whenever any novel ray exists (even ahead inside 28 deg)
        n_zero = make_node(exp_min=5, cov_min=0, rays=[0.05])
        n_zero._handle_drive_by_arrival("coverage")
        self.assertTrue(n_zero.need_scan)

        # Default cov_min=-1 inherits drive_by_scan_min_rays=5
        n_def = make_node(exp_min=5, cov_min=-1)
        n_def._handle_drive_by_arrival("coverage")
        self.assertFalse(n_def.need_scan)

    def test_wave10_scan_abort_blacklisting_and_heartbeat(self):
        from collections import deque
        from blocked_zones import BlockedZones

        # 1) _mark_scan_abort_unrecoverable on scan_reposition_none + coverage_goals/viewpoint_goals filtering
        n = object.__new__(da.DemoAutopilot)
        cur_t = [100.0]
        cur_pose = [(3.0, 4.0, 0.0)]
        n.now = lambda: cur_t[0]
        n._pose = lambda: cur_pose[0]
        n.map_msg = True
        n.grid_info = lambda: (np.zeros((20, 20), dtype=np.int8), 0.1, (0.0, 0.0, 0.0))
        n._reposition_spot = Mock(return_value=None)
        n.repos_from = []
        n.repos_max = 6
        n.scan_repositions = 0
        n._scan_abort_pose = None
        n._scan_abort_count = 0
        n.observed = []
        n.visited = deque(maxlen=35)
        n._temp_goal_blocks = []
        n.failed_goal_cooldown_s = 0.0
        n.failed_goal_cooldown_radius_m = 0.85
        n.blocked = BlockedZones(1.3, 0.6)
        n._publish_blocked = Mock()
        n.need_scan = True
        n.sweep_queue = [("scan", 1.0)]
        n.step_left = 1.5
        n._arrival_scan_kind = "coverage"
        n.event = Mock()
        n._save_scan_abort = Mock()
        n.goal = None
        n.pending = False
        n.finished = False
        n.rec = None
        n.cancel_requested = False
        n.perimeter_goal = None
        n.perimeter_scan = False
        n.perimeter = SimpleNamespace(active=False)
        n.action_kind = "scan"
        n.action_start = 95.0
        n.action_timeout = 25.0
        n.goal_start_xy = (3.0, 4.0)
        n.goal_xy = (3.0, 4.0)
        n.prog_cancelled = False
        n._robot_offline = lambda: False
        n.pulls = SimpleNamespace(active=None, finished=lambda *a, **kw: None)
        n.instant_aborts = 0
        n.visits = None
        n.face_goal = False
        n.furniture_goal = None
        n.follow_path_handoff = None
        n.transit = None
        n.weak_holder = None
        n.surface_route = None
        n.scan_policy = "sector"
        n.scan_dwell = 1.0
        n.repos_max = 6
        n._inspection_id = None
        n.marker_reacquire = False
        n.local_costmap = None
        n.reposition_turn_radius = 0.0

        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=6, result=SimpleNamespace(error_code=None)))
        with patch.object(da.Autopilot, "result"):
            da.DemoAutopilot.result(n, fut)
        n._reposition_spot.assert_called_once()
        self.assertEqual(len(n.observed), 1)
        self.assertEqual(len(n.visited), 1)
        self.assertTrue(n._temp_blocked((3.0, 4.0), 100.0))
        self.assertFalse(n.need_scan)
        self.assertEqual(n.sweep_queue, [])
        self.assertEqual(n.step_left, 0.0)
        self.assertIsNone(n._arrival_scan_kind)
        self.assertTrue(any(c.args[0] == "scan_abort_blacklisted" and c.kwargs.get("count") == 1 for c in n.event.call_args_list))

        # Install candidate filter and confirm coverage_goals + viewpoint_goals filter out (3.0, 4.0)
        n.tiers = None
        n.visibility = SimpleNamespace(goals=lambda *a, **kw: [np.array([3.0, 4.0]), np.array([5.5, 4.0])])
        n.goal_prefilter = "off"
        n._in_room = lambda pts: list(pts)
        n.face_coverage = False
        n.end_filter = None
        n._off_raised = lambda seq, key=None, heartbeat=None: list(seq)
        n.raised = SimpleNamespace(near=lambda *a: False)
        n.raised_skipped_views = 0
        orig_cov = da.v13.coverage_goals
        orig_front = da.v13.frontier_goals
        try:
            da.v13.coverage_goals = lambda *a, **kw: [np.array([3.0, 4.0]), np.array([5.5, 4.0])]
            n._install_candidate_filter()
            cov_out = da.v13.coverage_goals(np.zeros((20, 20), dtype=np.int8), 0.1, (0.0, 0.0, 0.0), np.array([3.0, 4.0]), [])
            vp_out = n.visibility.goals(np.zeros((20, 20), dtype=np.int8), 0.1, (0.0, 0.0, 0.0), np.array([3.0, 4.0]), [])
            self.assertEqual(len(cov_out), 1)
            self.assertEqual(len(vp_out), 1)
            np.testing.assert_allclose(cov_out[0], [5.5, 4.0])
            np.testing.assert_allclose(vp_out[0], [5.5, 4.0])
        finally:
            da.v13.coverage_goals = orig_cov
            da.v13.frontier_goals = orig_front

        # 2) Consecutive aborts within 0.40m triggers self.blocked (radius=0.80m) & skips _scan_reposition; >0.60m resets
        n._scan_abort_pose = None
        n._scan_abort_count = 0
        n._scan_reposition = Mock(return_value=True)
        n.action_kind = "scan"
        cur_pose[0] = (3.0, 4.0, 0.0)
        with patch.object(da.Autopilot, "result"):
            da.DemoAutopilot.result(n, fut)
        self.assertEqual(n._scan_abort_count, 1)
        n._scan_reposition.assert_called_once()
        cur_pose[0] = (3.2, 4.1, 0.0)
        with patch.object(da.Autopilot, "result"):
            da.DemoAutopilot.result(n, fut)
        self.assertEqual(n._scan_abort_count, 2)
        n._scan_reposition.assert_called_once()  # NOT called on count >= 2!
        self.assertTrue(n.blocked.blocks((3.2, 4.1)))
        self.assertTrue(any(abs(z[3] - 0.80) < 1e-6 for z in n.blocked.zones))

        # Move > 0.60m resets _scan_abort_count
        n._reset_scan_abort_if_far((4.0, 4.0))
        self.assertEqual(n._scan_abort_count, 0)
        self.assertIsNone(n._scan_abort_pose)

        # 3) Heartbeat inside _off_raised every 32 points
        beats = []
        n2 = object.__new__(da.DemoAutopilot)
        n2.raised = SimpleNamespace(near=lambda *a: False)
        n2.raised_skipped_views = 0
        pts = [np.array([float(i), 0.0]) for i in range(70)]
        out = da.DemoAutopilot._off_raised(n2, pts, heartbeat=lambda: beats.append(1))
        self.assertEqual(len(out), 70)
        self.assertEqual(len(beats), 2)

    def test_arms_wave10_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave10.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave10.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        by_name = {a["arm"]: a for a in arms}
        self.assertEqual(set(by_name), {"cand_w10a", "cand_w10b"})
        self.assertEqual(by_name["cand_w10a"]["overrides"]["drive_by_scan_min_rays"], 5)
        self.assertEqual(by_name["cand_w10a"]["overrides"]["coverage_scan_max_sectors"], 3)
        self.assertAlmostEqual(by_name["cand_w10a"]["overrides"]["global_view_late_after_s"], 300.0)
        self.assertEqual(by_name["cand_w10b"]["overrides"]["drive_by_scan_min_rays"], 3)
        self.assertEqual(by_name["cand_w10b"]["overrides"]["coverage_scan_max_sectors"], 4)
        self.assertAlmostEqual(by_name["cand_w10b"]["overrides"]["global_view_late_after_s"], 270.0)
        for arm in arms:
            self.assertEqual(arm.get("ws_dir"), "ws_w3", arm)
            ee = arm.get("extra_env", {})
            self.assertEqual(ee.get("TB4_NAV2_STACK"), "smac_rpp", arm)
            self.assertEqual(ee.get("TB4_SLAM_ANGLE_VAR"), "2.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_DIST_VAR"), "1.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_ANGLE_PEN"), "0.9", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_DIST_PEN"), "0.8", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_MAX_DIST"), "3.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_MIN_CHAIN"), "15", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_RESP_COARSE"), "0.50", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_RESP_FINE"), "0.65", arm)
            ov = arm["overrides"]
            self.assertEqual(ov.get("coverage_drive_by_min_rays"), 1)
            self.assertEqual(ov.get("min_frontier_cells"), 8)
            self.assertEqual(ov.get("scan_max_sectors"), 2)
            self.assertIs(ov.get("outline_defer_while_frontiers"), True)
            self.assertIs(ov.get("global_view_defer_while_frontiers"), True)
            self.assertIs(ov.get("global_view_late_interleave"), True)
            self.assertAlmostEqual(ov.get("global_view_late_interleave_cooldown_s"), 28.0)
        self._run_arms_preflight_init("arms_wave10.json", expected_count=2)

    def test_wave11_coverage_skip_arrival_face(self):
        def make_node(skip_face):
            node = object.__new__(da.DemoAutopilot)
            node.drive_by_mode = "adaptive"
            node.drive_by_scan_min_rays = 5
            node.coverage_drive_by_min_rays = 1
            node.coverage_skip_arrival_face = skip_face
            node.drive_by_explore_scan = True
            node.arrival_enabled = True
            node.force_scan = False
            node.need_scan = True
            node.map_msg = True
            node.scan_half_fov = lambda: 0.48
            node._pose = lambda: (0.0, 0.0, 0.0)
            node.grid_info = lambda: None
            node._novel = lambda *_: np.array([0.9, -0.9])
            node._arrival_turn = Mock()
            return node

        # coverage_skip_arrival_face=True skips _arrival_turn() on coverage (so full sector scan runs)
        cov_skip = make_node(skip_face=True)
        cov_skip._handle_drive_by_arrival("coverage")
        self.assertTrue(cov_skip.need_scan)
        self.assertEqual(cov_skip._arrival_scan_kind, "coverage")
        cov_skip._arrival_turn.assert_not_called()

        # explore still calls _arrival_turn() even when coverage_skip_arrival_face=True
        exp_node = make_node(skip_face=True)
        exp_node._novel = lambda *_: np.array([0.9, 1.0, 1.1, -0.9, -1.0])
        exp_node._handle_drive_by_arrival("explore")
        exp_node._arrival_turn.assert_called_once()

        # coverage_skip_arrival_face=False (default/legacy) still calls _arrival_turn() on coverage
        cov_def = make_node(skip_face=False)
        cov_def._handle_drive_by_arrival("coverage")
        cov_def._arrival_turn.assert_called_once()

    def test_wave11_global_view_far_frontier_dist_cooldown(self):
        def make_node(last_t):
            n = object.__new__(da.DemoAutopilot)
            n.now = lambda: 320.0
            n.started = 0.0
            n.visits = None
            n.tiers = None
            n.visibility = object()
            n.global_every = 1
            n.global_after = 80.0
            n.global_cooldown_s = 8.0
            n.global_min_gain = 4
            n.global_late_min_gain = 4
            n.global_late_after_s = 300.0
            n.global_late_cooldown_s = 8.0
            n.global_view_late_interleave = True
            n.global_view_late_interleave_cooldown_s = 28.0
            n.global_view_far_frontier_dist_m = 10.0
            n.global_explore_min_gain = 16
            n.global_explore_max_path_m = 4.5
            n.global_defer_while_frontiers = True
            n.global_view_tsp = False
            n.global_view_phase2_tiers = ""
            n.frontier_streak = 0
            n._last_global_t = last_t  # elapsed since last global = 12s (between 8s and 28s)
            n.local_streak = 0
            n.local_max_streak = 1
            n.local_radius = 0.0
            n.tsp_exploration = False
            n.blocked = SimpleNamespace(blocks=lambda xy: False)
            n._allowed = lambda xy: (True, "")
            n._active_end_filter = lambda: None
            n._off_raised = lambda seq, key=None, heartbeat=None: seq
            n._prefer_interior = lambda seq, key=None: seq
            n._view_eligible = lambda g, r, o: None
            n.timings = {}
            n.measured = lambda name, fn: fn()
            n.event = Mock()
            return n

        grid = np.zeros((20, 20), dtype=np.int8)
        robot = np.array([1.0, 1.0])
        far_pts = [np.array([13.0, 1.0])]   # dist=12.0 >= 10.0m -> uses global_late_cooldown_s (8s) -> 12s >= 8s triggers!
        near_pts = [np.array([6.0, 1.0])]   # dist=5.0 < 10.0m -> keeps 28s -> 12s < 28s does NOT trigger!
        fake_views = [(9.0, np.array([2.5, 1.0]), 1.5, 12)]

        n_far = make_node(308.0)
        with patch.object(da, "local_camera_views", return_value=list(fake_views)) as mock_lcv:
            out_far = n_far._frontier_views(grid, 0.5, (0.0, 0.0, 0.0), robot, (), far_pts)
        self.assertEqual(mock_lcv.call_count, 1)
        np.testing.assert_allclose(out_far[0], [2.5, 1.0])

        n_near = make_node(308.0)
        with patch.object(da, "local_camera_views", return_value=list(fake_views)) as mock_lcv:
            out_near = n_near._frontier_views(grid, 0.5, (0.0, 0.0, 0.0), robot, (), near_pts)
        self.assertEqual(mock_lcv.call_count, 0)
        self.assertEqual(len(out_near), 1)
        np.testing.assert_allclose(out_near[0], [6.0, 1.0])

    def test_arms_wave11_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave11.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave11.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        by_name = {a["arm"]: a for a in arms}
        self.assertEqual(set(by_name), {"cand_w11a", "cand_w11b"})
        self.assertEqual(by_name["cand_w11a"]["overrides"]["drive_by_scan_min_rays"], 5)
        self.assertAlmostEqual(by_name["cand_w11a"]["overrides"]["global_view_late_after_s"], 300.0)
        self.assertAlmostEqual(by_name["cand_w11a"]["overrides"]["outline_phase2_cooldown_s"], 50.0)
        self.assertEqual(by_name["cand_w11a"]["overrides"]["global_view_phase2_tiers"], "16,10,6,4")
        self.assertEqual(by_name["cand_w11b"]["overrides"]["drive_by_scan_min_rays"], 3)
        self.assertAlmostEqual(by_name["cand_w11b"]["overrides"]["global_view_late_after_s"], 250.0)
        self.assertAlmostEqual(by_name["cand_w11b"]["overrides"]["outline_phase2_cooldown_s"], 40.0)
        self.assertEqual(by_name["cand_w11b"]["overrides"]["global_view_phase2_tiers"], "14,9,5,3")
        for arm in arms:
            self.assertEqual(arm.get("ws_dir"), "ws_w3", arm)
            self.assertAlmostEqual(arm.get("max_w"), 0.73)
            self.assertAlmostEqual(arm.get("scan_w"), 0.53)
            ee = arm.get("extra_env", {})
            self.assertEqual(ee.get("TB4_NAV2_STACK"), "smac_rpp", arm)
            self.assertEqual(ee.get("TB4_TRANSIT_XY_TOL"), "0.20", arm)
            self.assertEqual(ee.get("TB4_ROTATE_MIN_ANGLE"), "0.60", arm)
            self.assertEqual(ee.get("TB4_MIN_APPROACH_SPEED"), "0.14", arm)
            self.assertEqual(ee.get("TB4_SLAM_ANGLE_VAR"), "2.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_DIST_VAR"), "1.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_ANGLE_PEN"), "0.9", arm)
            self.assertEqual(ee.get("TB4_SLAM_MIN_DIST_PEN"), "0.8", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_MAX_DIST"), "3.0", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_MIN_CHAIN"), "15", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_RESP_COARSE"), "0.50", arm)
            self.assertEqual(ee.get("TB4_SLAM_LOOP_RESP_FINE"), "0.65", arm)
            ov = arm["overrides"]
            self.assertAlmostEqual(ov.get("global_view_tsp_dedup_sep_m"), 1.35)
            self.assertAlmostEqual(ov.get("global_view_tsp_min_sep_m"), 1.45)
            self.assertAlmostEqual(ov.get("revisit_gaussian_radius"), 1.35)
            self.assertEqual(ov.get("global_view_tsp_max_k"), 18)
            self.assertAlmostEqual(ov.get("blocked_zone_timeout_radius"), 1.15)
            self.assertAlmostEqual(ov.get("failed_goal_cooldown_s"), 120.0)
            self.assertAlmostEqual(ov.get("failed_goal_cooldown_radius_m"), 1.5)
            self.assertAlmostEqual(ov.get("global_view_far_frontier_dist_m"), 10.0)
            self.assertEqual(ov.get("coverage_drive_by_min_rays"), 1)
            self.assertEqual(ov.get("coverage_scan_max_sectors"), 3)
            self.assertIs(ov.get("coverage_skip_arrival_face"), True)
            self.assertEqual(ov.get("scan_max_sectors"), 2)
        self._run_arms_preflight_init("arms_wave11.json", expected_count=2)

    def test_wave12_slam_travel_and_corr_overrides(self):
        from make_params import slam_params

        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("TB4_SLAM_")}
        with patch.dict(os.environ, {
            **clean_env,
            "TB4_SLAM_MIN_TRAVEL_DIST": "",
            "TB4_SLAM_MIN_TRAVEL_HEADING": " ",
            "TB4_SLAM_CORR_SPACE_DIM": "",
            "TB4_SLAM_COARSE_ANGLE_OFFSET": "",
            "TB4_SLAM_COARSE_ANGLE_RES": "",
        }, clear=True):
            slam_def = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_def["minimum_travel_distance"], 0.35)
            self.assertAlmostEqual(slam_def["minimum_travel_heading"], 0.25)
            self.assertAlmostEqual(slam_def["correlation_search_space_dimension"], 0.5)
            self.assertAlmostEqual(slam_def["coarse_search_angle_offset"], 0.12)
            self.assertAlmostEqual(slam_def["coarse_angle_resolution"], 0.01745)

        w12_env = {
            **clean_env,
            "TB4_SLAM_ANGLE_VAR": "4.0",
            "TB4_SLAM_DIST_VAR": "2.0",
            "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            "TB4_SLAM_MIN_DIST_PEN": "0.8",
            "TB4_SLAM_LOOP_MAX_DIST": "3.0",
            "TB4_SLAM_LOOP_MIN_CHAIN": "15",
            "TB4_SLAM_LOOP_RESP_COARSE": "0.50",
            "TB4_SLAM_LOOP_RESP_FINE": "0.65",
            "TB4_SLAM_MIN_TRAVEL_DIST": "0.50",
            "TB4_SLAM_MIN_TRAVEL_HEADING": "0.50",
            "TB4_SLAM_CORR_SPACE_DIM": "0.30",
            "TB4_SLAM_COARSE_ANGLE_OFFSET": "0.06",
            "TB4_SLAM_COARSE_ANGLE_RES": "0.00873",
            "TB4_SLAM_FINE_ANGLE_STEP": "0.00175",
        }
        with patch.dict(os.environ, w12_env, clear=True):
            slam_w12 = slam_params()["slam_toolbox"]["ros__parameters"]
            self.assertAlmostEqual(slam_w12["angle_variance_penalty"], 4.0)
            self.assertAlmostEqual(slam_w12["distance_variance_penalty"], 2.0)
            self.assertAlmostEqual(slam_w12["minimum_travel_distance"], 0.50)
            self.assertAlmostEqual(slam_w12["minimum_travel_heading"], 0.50)
            self.assertAlmostEqual(slam_w12["correlation_search_space_dimension"], 0.30)
            self.assertAlmostEqual(slam_w12["coarse_search_angle_offset"], 0.06)
            self.assertAlmostEqual(slam_w12["coarse_angle_resolution"], 0.00873)
            self.assertAlmostEqual(slam_w12["fine_search_angle_offset"], 0.00175)

        for key in (
            "TB4_SLAM_MIN_TRAVEL_DIST",
            "TB4_SLAM_MIN_TRAVEL_HEADING",
            "TB4_SLAM_CORR_SPACE_DIM",
            "TB4_SLAM_COARSE_ANGLE_OFFSET",
            "TB4_SLAM_COARSE_ANGLE_RES",
        ):
            for bad in ("0.0", "-0.1", "nan", "inf"):
                with patch.dict(os.environ, {**clean_env, key: bad}, clear=True):
                    with self.assertRaises(ValueError, msg=f"{key}={bad}"):
                        slam_params()

    def test_arms_wave12_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave12.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave12.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 1)
        arm = arms[0]
        self.assertEqual(arm.get("arm"), "cand_w12a")
        self.assertEqual(arm.get("repo_dir"), "cand_w12a")
        self.assertEqual(arm.get("ws_dir"), "ws_w3")
        self.assertAlmostEqual(arm.get("max_w"), 0.73)
        self.assertAlmostEqual(arm.get("scan_w"), 0.53)
        ee = arm.get("extra_env", {})
        expected_ee = {
            "TB4_NAV2_STACK": "smac_rpp",
            "TB4_TRANSIT_XY_TOL": "0.20",
            "TB4_ROTATE_MIN_ANGLE": "0.60",
            "TB4_MIN_APPROACH_SPEED": "0.14",
            "TB4_SLAM_ANGLE_VAR": "4.0",
            "TB4_SLAM_DIST_VAR": "2.0",
            "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            "TB4_SLAM_MIN_DIST_PEN": "0.8",
            "TB4_SLAM_LOOP_MAX_DIST": "3.0",
            "TB4_SLAM_LOOP_MIN_CHAIN": "15",
            "TB4_SLAM_LOOP_RESP_COARSE": "0.50",
            "TB4_SLAM_LOOP_RESP_FINE": "0.65",
            "TB4_SLAM_MIN_TRAVEL_DIST": "0.50",
            "TB4_SLAM_MIN_TRAVEL_HEADING": "0.50",
            "TB4_SLAM_CORR_SPACE_DIM": "0.30",
            "TB4_SLAM_COARSE_ANGLE_OFFSET": "0.06",
            "TB4_SLAM_COARSE_ANGLE_RES": "0.00873",
            "TB4_SLAM_FINE_ANGLE_STEP": "0.00175",
        }
        for k, v in expected_ee.items():
            self.assertEqual(ee.get(k), v, (k, ee.get(k)))
        ov = arm["overrides"]
        self.assertAlmostEqual(ov.get("approach_standoff_max_m"), 0.85)
        self.assertAlmostEqual(ov.get("final_close_refine_dist_m"), 1.10)
        self._run_arms_preflight_init("arms_wave12.json", expected_count=1)

    def test_wave13_los_nms_helpers_and_plan_global(self):
        from local_views import dedup_scored_views
        from tsp_planner import deduplicate_candidates, plan_tsp_order, segment_clear_of_obstacles
        import demo_autopilot as da

        res = 0.05
        origin = [0.0, 0.0, 0.0]
        grid = np.zeros((160, 240), dtype=np.int16)
        grid[60:100, 118:122] = 50  # occ wall at x in [5.9, 6.1), y in [3.0, 5.0)
        sub_thresh_grid = np.zeros((160, 240), dtype=np.int16)
        sub_thresh_grid[60:100, 118:122] = 49

        self.assertTrue(segment_clear_of_obstacles(None, res, origin, (5.25, 4.0), (6.75, 4.0)))
        self.assertTrue(segment_clear_of_obstacles(grid, res, origin, (2.0, 2.0), (4.0, 2.0)))
        self.assertFalse(segment_clear_of_obstacles(grid, res, origin, (5.25, 4.0), (6.75, 4.0)))
        self.assertTrue(segment_clear_of_obstacles(sub_thresh_grid, res, origin, (5.25, 4.0), (6.75, 4.0)))

        # Free space < 2.2m suppressed, opposite-box 1.50m (>= 0.65m) kept, < 0.65m suppressed.
        v_left = (10.0, np.array([5.25, 4.0]), 2.0, 14)
        v_right = (9.5, np.array([6.75, 4.0]), 3.0, 13)
        v_free_near = (9.0, np.array([3.75, 4.0]), 2.5, 12)
        v_too_close_left = (8.5, np.array([5.75, 4.0]), 2.2, 11)
        v_too_close_right = (8.0, np.array([6.25, 4.0]), 2.4, 10)  # 0.50m from v_too_close_left across wall

        self.assertEqual(len(dedup_scored_views([v_left, v_free_near], 2.2)), 1)
        self.assertEqual(len(dedup_scored_views([v_left, v_right], 2.2)), 1)
        kept_los = dedup_scored_views([v_left, v_right, v_free_near], 2.2, grid=grid, resolution=res, origin=origin)
        self.assertEqual([round(float(v[1][0]), 2) for v in kept_los], [5.25, 6.75])
        kept_min_sep = dedup_scored_views(
            [v_too_close_left, v_too_close_right], 2.2, grid=grid, resolution=res, origin=origin
        )
        self.assertEqual(len(kept_min_sep), 1)

        cands = [
            dict(xy=np.array([5.25, 4.0]), kind="coverage", extra=v_left),
            dict(xy=np.array([6.75, 4.0]), kind="coverage", extra=v_right),
            dict(xy=np.array([3.75, 4.0]), kind="coverage", extra=v_free_near),
        ]
        self.assertEqual(len(deduplicate_candidates(cands[:2], min_sep=2.2, max_k=14)), 1)
        kept_cands = deduplicate_candidates(cands, min_sep=2.2, max_k=14, grid=grid, resolution=res, origin=origin)
        self.assertEqual([round(float(c["xy"][0]), 2) for c in kept_cands], [5.25, 6.75])
        self.assertEqual(
            len(deduplicate_candidates(
                [dict(xy=np.array([5.75, 4.0]), kind="coverage"), dict(xy=np.array([6.25, 4.0]), kind="coverage")],
                min_sep=2.2, max_k=14, grid=grid, resolution=res, origin=origin,
            )),
            1,
        )

        # plan_tsp_order backward compatibility vs los_nms=True
        ordered_off, stats_off = plan_tsp_order(
            grid, res, origin, np.array([2.0, 4.0]), 0.0, cands[:2], min_sep=2.2, max_k=14
        )
        ordered_on, stats_on = plan_tsp_order(
            grid, res, origin, np.array([2.0, 4.0]), 0.0, cands[:2], min_sep=2.2, max_k=14, los_nms=True
        )
        self.assertEqual(stats_off["k"], 1)
        self.assertEqual(len(ordered_off), 1)
        self.assertEqual(stats_on["k"], 2)
        self.assertEqual(len(ordered_on), 2)

        def make_node(tiers_str):
            n = object.__new__(da.DemoAutopilot)
            n.visibility = Mock()
            n.tiers = None
            n.visits = None
            n.now = lambda: 400.0
            n.started = 0.0
            n.global_every = 1
            n.global_after = 80.0
            n.global_min_gain = 4
            n.global_cooldown_s = 8.0
            n.global_late_min_gain = 4
            n.global_late_after_s = 280.0
            n.global_late_cooldown_s = 8.0
            n.global_late_interleave = True
            n.global_late_interleave_cooldown_s = 28.0
            n.global_view_far_frontier_dist_m = 10.0
            n.global_explore_min_gain = 16
            n.global_explore_max_path_m = 4.5
            n.global_defer_while_frontiers = True
            n.global_view_tsp = True
            n.global_view_tsp_los_nms = True
            n.global_view_phase2_tiers = tiers_str
            n.global_view_tsp_dist_weight = 0.08
            n.global_view_tsp_dedup_sep_m = 2.2
            n.global_view_tsp_min_sep_m = 2.2
            n.global_view_tsp_min_views = 1
            n.global_view_tsp_max_k = 14
            n.frontier_streak = 0
            n._last_global_t = 350.0
            n.local_streak = 0
            n.local_max_streak = 1
            n.local_radius = 0.0
            n.tsp_exploration = False
            n.travel_speed = 0.30
            n.max_w = 0.73
            n.tsp_clearance = 0.27
            n.blocked = SimpleNamespace(blocks=lambda xy: False)
            n._allowed = lambda xy: (True, "")
            n._active_end_filter = lambda: None
            n._off_raised = lambda seq, key=None, heartbeat=None: seq
            n._prefer_interior = lambda seq, key=None: seq
            n._view_eligible = lambda g, r, o: None
            n._pose = lambda: np.array([2.0, 4.0, 0.0])
            n.timings = {}
            n.measured = lambda name, fn: fn()
            n.event = Mock()
            return n

        # Single-pass branch in _plan_global: opposite-box 1.50m views survive dedup & deduplicate_candidates -> TSP k=2
        n_sp = make_node("16,4")
        tsp_calls_sp = []
        def fake_tsp_sp(*args, **kwargs):
            tsp_calls_sp.append(([dict(c) for c in args[5]], kwargs.get("los_nms")))
            return args[5], {"k": len(args[5]), "tour_cost_s": 10.0, "greedy_cost_s": 12.0, "saved_s": 2.0, "solve_ms": 1.0}
        with patch.object(da, "local_camera_views", return_value=[v_left, v_right, v_free_near]):
            with patch.object(da, "plan_tsp_order", side_effect=fake_tsp_sp):
                n_sp._frontier_views(grid, res, origin, np.array([2.0, 4.0]), (), [])
        self.assertEqual(len(tsp_calls_sp), 1)
        self.assertIs(tsp_calls_sp[0][1], True)
        self.assertEqual([round(float(c["xy"][0]), 2) for c in tsp_calls_sp[0][0]], [5.25, 6.75])

        # Non-single-pass branch in _plan_global: los_nms=True forwarded to local_camera_views and plan_tsp_order
        n_nsp = make_node("4")
        lcv_calls_nsp = []
        def fake_lcv_nsp(*args, **kwargs):
            lcv_calls_nsp.append((kwargs.get("dedup_sep"), kwargs.get("los_nms")))
            return [v_left, v_right]
        tsp_calls_nsp = []
        def fake_tsp_nsp(*args, **kwargs):
            tsp_calls_nsp.append(kwargs.get("los_nms"))
            return args[5], {"k": len(args[5]), "tour_cost_s": 10.0, "greedy_cost_s": 12.0, "saved_s": 2.0, "solve_ms": 1.0}
        with patch.object(da, "local_camera_views", side_effect=fake_lcv_nsp):
            with patch.object(da, "plan_tsp_order", side_effect=fake_tsp_nsp):
                n_nsp._frontier_views(grid, res, origin, np.array([2.0, 4.0]), (), [])
        self.assertEqual(lcv_calls_nsp, [(2.2, True)])
        self.assertEqual(tsp_calls_nsp, [True])

    def test_arms_wave13_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave13.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave13.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        by_name = {a["arm"]: a for a in arms}
        self.assertEqual(set(by_name), {"cand_w13a", "cand_w13b"})
        expected_12_slam = {
            "TB4_SLAM_ANGLE_VAR": "4.0",
            "TB4_SLAM_DIST_VAR": "2.0",
            "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            "TB4_SLAM_MIN_DIST_PEN": "0.8",
            "TB4_SLAM_LOOP_MAX_DIST": "3.0",
            "TB4_SLAM_LOOP_MIN_CHAIN": "15",
            "TB4_SLAM_LOOP_RESP_COARSE": "0.50",
            "TB4_SLAM_LOOP_RESP_FINE": "0.65",
            "TB4_SLAM_CORR_SPACE_DIM": "0.30",
            "TB4_SLAM_COARSE_ANGLE_OFFSET": "0.06",
            "TB4_SLAM_COARSE_ANGLE_RES": "0.00873",
            "TB4_SLAM_FINE_ANGLE_STEP": "0.00175",
        }
        expected_nav = {
            "TB4_NAV2_STACK": "smac_rpp",
            "TB4_ROBOT_RADIUS": "0.245",
            "TB4_INFLATION_RADIUS": "0.45",
            "TB4_COST_SCALING": "3.1",
            "TB4_SMAC_COST_MULT": "3.5",
            "TB4_ADAPTIVE_VELOCITY": "1",
            "TB4_TRANSIT_XY_TOL": "0.20",
            "TB4_MIN_LOOKAHEAD_DIST": "0.42",
            "TB4_ROTATE_MIN_ANGLE": "0.60",
            "TB4_MIN_APPROACH_SPEED": "0.14",
            "TB4_FAILURE_TOLERANCE": "0.8",
        }
        for name, exp_max_w, exp_scan_w, exp_blur, exp_late in (
            ("cand_w13a", 0.73, 0.53, 0.65, 280.0),
            ("cand_w13b", 0.78, 0.62, 0.72, 240.0),
        ):
            arm = by_name[name]
            self.assertEqual(arm.get("repo_dir"), name)
            self.assertEqual(arm.get("ws_dir"), "ws_w3")
            self.assertEqual(arm.get("research_profile"), "R720ShortLocalNearPublishedGuard")
            self.assertAlmostEqual(arm.get("max_w"), exp_max_w)
            self.assertAlmostEqual(arm.get("scan_w"), exp_scan_w)
            ee = arm.get("extra_env", {})
            for k, v in {**expected_nav, **expected_12_slam}.items():
                self.assertEqual(ee.get(k), v, (name, k, ee.get(k)))
            self.assertNotIn("TB4_SLAM_MIN_TRAVEL_DIST", ee)
            self.assertNotIn("TB4_SLAM_MIN_TRAVEL_HEADING", ee)
            ov = arm["overrides"]
            self.assertAlmostEqual(ov.get("approach_standoff_max_m"), 1.0)
            self.assertAlmostEqual(ov.get("final_close_refine_dist_m"), 1.25)
            self.assertAlmostEqual(ov.get("blur_angular"), exp_blur)
            self.assertAlmostEqual(ov.get("global_view_late_after_s"), exp_late)
            self.assertIs(ov.get("global_view_tsp_los_nms"), True)
            self.assertAlmostEqual(ov.get("global_view_tsp_dedup_sep_m"), 2.2)
            self.assertAlmostEqual(ov.get("global_view_tsp_min_sep_m"), 2.2)
            self.assertEqual(ov.get("global_view_tsp_max_k"), 14)
            self.assertAlmostEqual(ov.get("revisit_gaussian_radius"), 1.60)
            self.assertAlmostEqual(ov.get("confirmed_repel_radius"), 2.2)
        self._run_arms_preflight_init("arms_wave13.json", expected_count=2)

    def test_wave15_novel_min_distance_and_near_sector(self):
        import math
        import demo_autopilot as da
        from near_sector import NearSector

        # (a) legacy default: _novel_min_distance() == max(1.71, seen_min_distance())
        n = object.__new__(da.DemoAutopilot)
        n.novel_min_distance = -1.0
        n.face_views = False
        n.seen_min_param = -1.0
        n.seen_min_distance = lambda: 1.50
        self.assertAlmostEqual(n._novel_min_distance(), 1.71)
        n.seen_min_distance = lambda: 2.05
        self.assertAlmostEqual(n._novel_min_distance(), 2.05)

        # (b) seen_min_param=0.85 -> _novel_min_distance()==0.85 and _novel keeps 1.0m & 0.9m, drops 0.75m
        n_real = object.__new__(da.DemoAutopilot)
        n_real.novel_min_distance = -1.0
        n_real.face_views = False
        n_real.seen_min_param = 0.85
        n_real.incidence = SimpleNamespace(min_edge_px=24.0, size=0.19)
        self.assertAlmostEqual(n_real._novel_min_distance(), 0.85)
        robot_xy = np.array([2.0, 2.0])
        pts = np.array([[3.0, 2.0, 0.3], [2.9, 2.0, 0.3], [2.75, 2.0, 0.3]], dtype=float)
        angs = np.array([0.0, 0.25, 0.50], dtype=float)
        n_real.visibility = SimpleNamespace(
            surfaces=lambda *args: (angs, pts),
            novel_mask=lambda p: np.ones(len(p), dtype=bool),
        )
        grid = np.zeros((20, 20), dtype=np.int8)
        kept_angles = n_real._novel((grid, 0.25, (0.0, 0.0, 0.0)), robot_xy)
        np.testing.assert_allclose(kept_angles, [0.0, 0.25])

        # (c) explicit novel_min_distance=0.50 -> 0.50
        n_real.novel_min_distance = 0.50
        self.assertAlmostEqual(n_real._novel_min_distance(), 0.50)

        # (d) _handle_drive_by_arrival keeps need_scan=True when _novel() is empty but near_sector has [0.60, 0.85) rays outside FOV
        n_db = object.__new__(da.DemoAutopilot)
        n_db.drive_by_mode = "adaptive"
        n_db.drive_by_explore_scan = True
        n_db.drive_by_scan_min_rays = 1
        n_db.coverage_drive_by_min_rays = 1
        n_db.coverage_skip_arrival_face = True
        n_db.force_scan = False
        n_db.need_scan = False
        n_db.arrival_enabled = False
        n_db._arrival_scan_kind = None
        n_db.map_msg = True
        n_db.seen_min_param = 0.85
        n_db.novel_min_distance = -1.0
        n_db.near_sector_explore_arrival = True
        n_db.face_views = False
        n_db.camera_k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
        n_db.camera_width_px = 640
        n_db.camera_height_px = 360
        n_db.incidence = SimpleNamespace(min_edge_px=24.0, size=0.19)
        n_db.scan_half_fov = lambda: math.radians(38.0)
        n_db._pose = lambda: (2.0, 2.0, 0.0)
        n_db.grid_info = lambda: (grid, 0.25, (0.0, 0.0, 0.0))
        n_db._novel = lambda g, xy: np.array([], dtype=float)
        n_db.near_sector = NearSector(True, False)

        captured_cutoffs = []
        def fake_near_rays(node, g, xy, cutoff):
            captured_cutoffs.append(cutoff)
            return np.array([math.pi], dtype=float), np.array([0.72], dtype=float)

        with patch.object(NearSector, "_rays", side_effect=fake_near_rays):
            n_db.need_scan = True
            n_db._handle_drive_by_arrival("explore")
        self.assertEqual(captured_cutoffs, [0.85])
        self.assertTrue(n_db.need_scan)

        n_db.need_scan = True
        with patch.object(NearSector, "_rays", return_value=(np.array([], dtype=float), np.array([], dtype=float))):
            n_db._handle_drive_by_arrival("explore")
        self.assertFalse(n_db.need_scan)

        # (e) near_sector.choose() uses cutoff == node._novel_min_distance()
        n_ns = object.__new__(da.DemoAutopilot)
        n_ns.camera_k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
        n_ns.camera_width_px = 640
        n_ns.camera_height_px = 360
        n_ns.incidence = SimpleNamespace(min_edge_px=24.0, size=0.19)
        n_ns.seen_min_param = 0.85
        n_ns.novel_min_distance = -1.0
        n_ns.face_views = False
        n_ns.started = 0.0
        n_ns.limit = 600.0
        n_ns.now = lambda: 100.0
        n_ns.finished = False
        n_ns.rec = None
        n_ns.perimeter_scan = False
        n_ns.force_scan = False
        n_ns.goal = None
        n_ns.pending = None
        n_ns.tracks = {}
        n_ns.target_count = 3
        n_ns.scan_dwell = 0.5
        n_ns.map_version = 1
        n_ns.event = Mock()
        ns = NearSector(True, False)
        choose_cutoffs = []
        with patch.object(NearSector, "_rays", side_effect=lambda node, g, xy, c: (choose_cutoffs.append(c) or (np.array([]), np.array([])))):
            ns.choose(n_ns, (grid, 0.25, (0.0, 0.0, 0.0)), (2.0, 2.0), 0.0, math.radians(35.0), np.array([]), [0.0], "sector")
        self.assertEqual(choose_cutoffs, [0.85])

    def test_arms_wave15_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave15.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave15.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        by_name = {a["arm"]: a for a in arms}
        self.assertEqual(set(by_name), {"cand_w15a", "cand_w15b"})
        expected_12_slam = {
            "TB4_SLAM_ANGLE_VAR": "4.0",
            "TB4_SLAM_DIST_VAR": "2.0",
            "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            "TB4_SLAM_MIN_DIST_PEN": "0.8",
            "TB4_SLAM_LOOP_MAX_DIST": "3.0",
            "TB4_SLAM_LOOP_MIN_CHAIN": "15",
            "TB4_SLAM_LOOP_RESP_COARSE": "0.50",
            "TB4_SLAM_LOOP_RESP_FINE": "0.65",
            "TB4_SLAM_CORR_SPACE_DIM": "0.30",
            "TB4_SLAM_COARSE_ANGLE_OFFSET": "0.06",
            "TB4_SLAM_COARSE_ANGLE_RES": "0.00873",
            "TB4_SLAM_FINE_ANGLE_STEP": "0.00175",
        }
        expected_nav = {
            "TB4_NAV2_STACK": "smac_rpp",
            "TB4_ROBOT_RADIUS": "0.245",
            "TB4_INFLATION_RADIUS": "0.45",
            "TB4_COST_SCALING": "3.1",
            "TB4_SMAC_COST_MULT": "3.5",
            "TB4_ADAPTIVE_VELOCITY": "1",
            "TB4_TRANSIT_XY_TOL": "0.20",
            "TB4_MIN_LOOKAHEAD_DIST": "0.42",
            "TB4_ROTATE_MIN_ANGLE": "0.60",
            "TB4_MIN_APPROACH_SPEED": "0.14",
            "TB4_FAILURE_TOLERANCE": "0.8",
        }
        for name, exp_seen_min, exp_rays in (
            ("cand_w15a", 0.85, 5),
            ("cand_w15b", 0.65, 3),
        ):
            arm = by_name[name]
            self.assertEqual(arm.get("repo_dir"), name)
            self.assertFalse(os.path.isabs(str(arm.get("repo_dir"))))
            self.assertEqual(arm.get("ws_dir"), "ws_w3")
            self.assertEqual(arm.get("research_profile"), "R720ShortLocalNearPublishedGuard")
            self.assertAlmostEqual(arm.get("max_w"), 0.73)
            self.assertAlmostEqual(arm.get("scan_w"), 0.53)
            ee = arm.get("extra_env", {})
            for k, v in {**expected_nav, **expected_12_slam}.items():
                self.assertEqual(ee.get(k), v, (name, k, ee.get(k)))
            self.assertNotIn("TB4_SLAM_MIN_TRAVEL_DIST", ee)
            self.assertNotIn("TB4_SLAM_MIN_TRAVEL_HEADING", ee)
            ov = arm["overrides"]
            self.assertAlmostEqual(ov.get("seen_min_distance"), exp_seen_min)
            self.assertEqual(ov.get("drive_by_scan_min_rays"), exp_rays)
            self.assertAlmostEqual(ov.get("approach_standoff_max_m"), 1.0)
            self.assertAlmostEqual(ov.get("final_close_refine_dist_m"), 1.25)
            self.assertAlmostEqual(ov.get("blur_angular"), 0.65)
            self.assertAlmostEqual(ov.get("global_view_late_after_s"), 280.0)
            self.assertIs(ov.get("global_view_tsp_los_nms"), True)
            self.assertAlmostEqual(ov.get("global_view_tsp_dedup_sep_m"), 2.2)
            self.assertAlmostEqual(ov.get("global_view_tsp_min_sep_m"), 2.2)
            self.assertEqual(ov.get("global_view_tsp_max_k"), 14)
        self._run_arms_preflight_init("arms_wave15.json", expected_count=2)

    def test_wave16_unvisited_inject_and_near_sector_explore_gating(self):
        import math
        import demo_autopilot as da
        from near_sector import NearSector
        from visit_memory import VisitMemory

        # 1) _handle_drive_by_arrival: NearSector skipped on explore (default), active on coverage
        grid = np.zeros((20, 20), dtype=np.int8)
        n_db = object.__new__(da.DemoAutopilot)
        n_db.drive_by_mode = "adaptive"
        n_db.drive_by_explore_scan = True
        n_db.drive_by_scan_min_rays = 5
        n_db.coverage_drive_by_min_rays = 1
        n_db.coverage_skip_arrival_face = True
        n_db.force_scan = False
        n_db.need_scan = False
        n_db.arrival_enabled = False
        n_db._arrival_scan_kind = None
        n_db.map_msg = True
        n_db.seen_min_param = -1.0
        n_db.seen_min_distance = lambda: 1.82
        n_db.novel_min_distance = -1.0
        n_db.near_sector_explore_arrival = False
        n_db.face_views = False
        n_db.camera_k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 180.0], [0.0, 0.0, 1.0]])
        n_db.camera_width_px = 640
        n_db.camera_height_px = 360
        n_db.incidence = SimpleNamespace(min_edge_px=24.0, size=0.19)
        n_db.scan_half_fov = lambda: math.radians(38.0)
        n_db._pose = lambda: (2.0, 2.0, 0.0)
        n_db.grid_info = lambda: (grid, 0.25, (0.0, 0.0, 0.0))
        n_db._novel = lambda g, xy: np.array([], dtype=float)
        n_db.near_sector = NearSector(True, False)

        calls = []
        def fake_near(node, g, xy, cutoff):
            calls.append(cutoff)
            return np.array([math.pi], dtype=float), np.array([0.72], dtype=float)

        with patch.object(NearSector, "_rays", side_effect=fake_near):
            n_db.need_scan = True
            n_db._handle_drive_by_arrival("explore")
            self.assertEqual(calls, [])
            self.assertFalse(n_db.need_scan)

            n_db.need_scan = True
            n_db._handle_drive_by_arrival("coverage")
            self.assertEqual(len(calls), 1)
            self.assertTrue(n_db.need_scan)

        # 2) _plan_global unvisited-corridor injection: gain=5 at d_traj=4.1m injected alongside gain=12 at d_traj=0.8m
        mem = VisitMemory()
        mem.add((2.0, 2.0))
        n = object.__new__(da.DemoAutopilot)
        n.visibility = Mock()
        n.tiers = None
        n.visits = mem
        n.now = lambda: 400.0
        n.started = 0.0
        n.global_every = 1
        n.global_after = 80.0
        n.global_min_gain = 4
        n.global_cooldown_s = 8.0
        n.global_late_min_gain = 4
        n.global_late_after_s = 280.0
        n.global_late_cooldown_s = 8.0
        n.global_late_interleave = True
        n.global_late_interleave_cooldown_s = 28.0
        n.global_view_far_frontier_dist_m = 10.0
        n.global_explore_min_gain = 16
        n.global_explore_max_path_m = 4.5
        n.global_defer_while_frontiers = True
        n.global_view_tsp = True
        n.global_view_tsp_los_nms = False
        n.global_view_phase2_tiers = "16,10,6,4"
        n.global_view_tsp_dist_weight = 0.08
        n.global_view_tsp_dedup_sep_m = 1.35
        n.global_view_tsp_min_sep_m = 1.45
        n.global_view_tsp_min_views = 1
        n.global_view_tsp_max_k = 18
        n.global_view_unvisited_dist_m = 2.6
        n.global_view_unvisited_max_inject = 6
        n.global_view_unvisited_boost = 1.0
        n.frontier_streak = 0
        n._last_global_t = 350.0
        n.local_streak = 0
        n.local_max_streak = 1
        n.local_radius = 0.0
        n.tsp_exploration = False
        n.travel_speed = 0.30
        n.max_w = 0.73
        n.tsp_clearance = 0.27
        n.blocked = SimpleNamespace(blocks=lambda xy: False)
        n._allowed = lambda xy: (True, "")
        n._active_end_filter = lambda: None
        n._off_raised = lambda seq, key=None, heartbeat=None: seq
        n._prefer_interior = lambda seq, key=None: seq
        n._view_eligible = lambda g, r, o: None
        n._pose = lambda: np.array([2.0, 2.0, 0.0])
        n.timings = {}
        n.measured = lambda name, fn: fn()
        n.event = Mock()

        v_near = (12.0, np.array([2.8, 2.0]), 0.8, 12)   # d_traj=0.8m (<2.6m), gain=12 (passes tier 10)
        v_unvis = (5.0, np.array([6.1, 2.0]), 4.1, 5)    # d_traj=4.1m (>=2.6m), gain=5 (boosted score -> 8.75!)
        tsp_received = []
        def fake_tsp(*args, **kwargs):
            tsp_received.append([dict(c) for c in args[5]])
            return args[5], {"k": len(args[5]), "tour_cost_s": 8.0, "greedy_cost_s": 10.0, "saved_s": 2.0, "solve_ms": 0.5}
        g_map = np.zeros((40, 40), dtype=np.int8)
        with patch.object(da, "local_camera_views", return_value=[v_near, v_unvis]):
            with patch.object(da, "plan_tsp_order", side_effect=fake_tsp):
                n._frontier_views(g_map, 0.25, (0.0, 0.0, 0.0), np.array([2.0, 2.0]), (), [])
        self.assertEqual(len(tsp_received), 1)
        xs = [round(float(c["xy"][0]), 2) for c in tsp_received[0]]
        self.assertEqual(set(xs), {2.8, 6.1})
        uv_cands = [c for c in tsp_received[0] if abs(float(c["xy"][0]) - 6.1) < 1e-6]
        self.assertGreater(uv_cands[0]["extra"][0], 5.0)

    def test_arms_wave16_preflight_init_all_arms(self):
        arms_path = Path(__file__).resolve().parents[3] / "arms_wave16.json"
        if not arms_path.is_file():
            self.skipTest(f"arms_wave16.json not present at {arms_path}")
        arms = json.loads(arms_path.read_text())
        self.assertEqual(len(arms), 2)
        by_name = {a["arm"]: a for a in arms}
        self.assertEqual(set(by_name), {"cand_w16a", "cand_w16b"})
        expected_12_slam = {
            "TB4_SLAM_ANGLE_VAR": "4.0",
            "TB4_SLAM_DIST_VAR": "2.0",
            "TB4_SLAM_MIN_ANGLE_PEN": "0.9",
            "TB4_SLAM_MIN_DIST_PEN": "0.8",
            "TB4_SLAM_LOOP_MAX_DIST": "3.0",
            "TB4_SLAM_LOOP_MIN_CHAIN": "15",
            "TB4_SLAM_LOOP_RESP_COARSE": "0.50",
            "TB4_SLAM_LOOP_RESP_FINE": "0.65",
            "TB4_SLAM_CORR_SPACE_DIM": "0.30",
            "TB4_SLAM_COARSE_ANGLE_OFFSET": "0.06",
            "TB4_SLAM_COARSE_ANGLE_RES": "0.00873",
            "TB4_SLAM_FINE_ANGLE_STEP": "0.00175",
        }
        expected_nav = {
            "TB4_NAV2_STACK": "smac_rpp",
            "TB4_ROBOT_RADIUS": "0.245",
            "TB4_INFLATION_RADIUS": "0.45",
            "TB4_COST_SCALING": "3.1",
            "TB4_SMAC_COST_MULT": "3.5",
            "TB4_ADAPTIVE_VELOCITY": "1",
            "TB4_TRANSIT_XY_TOL": "0.20",
            "TB4_MIN_LOOKAHEAD_DIST": "0.42",
            "TB4_ROTATE_MIN_ANGLE": "0.60",
            "TB4_MIN_APPROACH_SPEED": "0.14",
            "TB4_FAILURE_TOLERANCE": "0.8",
        }
        specs = (
            ("cand_w16a", False, 1.45, 1.35, 18, 1.35, 300.0),
            ("cand_w16b", True, 1.75, 1.75, 16, 1.45, 280.0),
        )
        for name, exp_los, exp_min_sep, exp_dedup, exp_max_k, exp_rev, exp_late in specs:
            arm = by_name[name]
            self.assertEqual(arm.get("repo_dir"), name)
            self.assertFalse(os.path.isabs(str(arm.get("repo_dir"))))
            self.assertEqual(arm.get("ws_dir"), "ws_w3")
            self.assertEqual(arm.get("research_profile"), "R720ShortLocalNearPublishedGuard")
            self.assertAlmostEqual(arm.get("max_w"), 0.73)
            self.assertAlmostEqual(arm.get("scan_w"), 0.53)
            ee = arm.get("extra_env", {})
            for k, v in {**expected_nav, **expected_12_slam}.items():
                self.assertEqual(ee.get(k), v, (name, k, ee.get(k)))
            self.assertNotIn("TB4_SLAM_MIN_TRAVEL_DIST", ee)
            self.assertNotIn("TB4_SLAM_MIN_TRAVEL_HEADING", ee)
            ov = arm["overrides"]
            self.assertNotIn("seen_min_distance", ov)
            self.assertNotIn("novel_min_distance", ov)
            self.assertEqual(ov.get("drive_by_scan_min_rays"), 5)
            self.assertEqual(ov.get("coverage_drive_by_min_rays"), 1)
            self.assertIs(ov.get("coverage_skip_arrival_face"), True)
            self.assertAlmostEqual(ov.get("approach_standoff_max_m"), 1.0)
            self.assertAlmostEqual(ov.get("final_close_refine_dist_m"), 1.25)
            self.assertAlmostEqual(ov.get("blur_angular"), 0.65)
            self.assertEqual(ov.get("global_view_phase2_tiers"), "16,10,6,4")
            self.assertAlmostEqual(ov.get("global_view_unvisited_dist_m"), 2.6)
            self.assertEqual(ov.get("global_view_unvisited_max_inject"), 6)
            self.assertAlmostEqual(ov.get("global_view_unvisited_boost"), 1.0)
            self.assertIs(ov.get("global_view_tsp_los_nms"), exp_los)
            self.assertAlmostEqual(ov.get("global_view_tsp_min_sep_m"), exp_min_sep)
            self.assertAlmostEqual(ov.get("global_view_tsp_dedup_sep_m"), exp_dedup)
            self.assertEqual(ov.get("global_view_tsp_max_k"), exp_max_k)
            self.assertAlmostEqual(ov.get("revisit_gaussian_radius"), exp_rev)
            self.assertAlmostEqual(ov.get("global_view_late_after_s"), exp_late)
        self._run_arms_preflight_init("arms_wave16.json", expected_count=2)


if __name__ == "__main__":
    unittest.main()
