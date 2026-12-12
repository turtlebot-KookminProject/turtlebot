"""Unit & ROS2 tests for v11a.12 per-stop throughput stack (C1-C6)."""

from collections import deque
import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

import make_params
from bump_walls import BumpWalls
from nflb_sweep import (
    DEFAULT_FX,
    DEFAULT_HEIGHT_PX,
    DEFAULT_WIDTH_PX,
    NflbPatch,
    NflbPose,
    NflbSweepPlanner,
    _batch_los_clear,
    _camera_xy_for_yaw,
    _patch_planar_tangent,
    _segment_in_fov,
    quad_readable_mask,
    wrap_angle,
)

try:
    import rclpy
    from rclpy.parameter import Parameter
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import OccupancyGrid, Odometry
    from tf2_ros import TransformException
    from demo_autopilot import DWELL_MIN, DemoAutopilot
    from autopilot_package.autopilot import Autopilot
    from blocked_zones import BlockedZones
    HAS_ROS = True
except ImportError:
    HAS_ROS = False

DEMO_DIR = Path(__file__).resolve().parent
CAM_K_720P = np.array(
    [[DEFAULT_FX, 0.0, 0.5 * DEFAULT_WIDTH_PX],
     [0.0, DEFAULT_FX, 0.5 * DEFAULT_HEIGHT_PX],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
SCAN_HALF_FOV_720P = math.atan(0.5 * DEFAULT_WIDTH_PX / DEFAULT_FX) - math.radians(4.0)


def _load_combo_arm():
    for rel in ("../../../arms_hc_combo.json", "../../../../candidates/arms_hc_combo.json"):
        p = (DEMO_DIR / rel).resolve()
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))[0]
    env_p = os.environ.get("TB4_COMBO_ARMS_JSON", "")
    if env_p and Path(env_p).is_file():
        return json.loads(Path(env_p).read_text(encoding="utf-8"))[0]
    return None


def _make_patch(rx, ry, bearing_deg, dist_m, *, idx=1, tier=1, kind="compact", weight=4.0):
    b = math.radians(bearing_deg)
    px = float(rx) + float(dist_m) * math.cos(b)
    py = float(ry) + float(dist_m) * math.sin(b)
    nx, ny = -math.cos(b), -math.sin(b)
    return NflbPatch(
        xy=(px, py),
        normal=(nx, ny),
        face_bin=0,
        tier=int(tier),
        cell_keys=((idx, idx),),
        cell_count=4,
        kind=kind,
        weight=float(weight),
    )


def _make_open_room(width_m=10.0, height_m=8.0, res=0.05):
    w = int(round(width_m / res))
    h = int(round(height_m / res))
    grid = np.zeros((h, w), dtype=np.int8)
    grid[0, :] = 100
    grid[-1, :] = 100
    grid[:, 0] = 100
    grid[:, -1] = 100
    return grid, res, (0.0, 0.0, 0.0)


def _make_odom(stamp_s, v=0.0, w=0.0):
    msg = Odometry()
    sec = int(math.floor(stamp_s))
    nsec = int(round((stamp_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nsec
    msg.twist.twist.linear.x = float(v)
    msg.twist.twist.angular.z = float(w)
    return msg


def _make_local_costmap(stamp_s, *, width=200, height=160, res=0.05, origin=(0.0, 0.0), lethal_cells=()):
    msg = OccupancyGrid()
    sec = int(math.floor(stamp_s))
    nsec = int(round((stamp_s - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nsec
    msg.header.frame_id = "map"
    msg.info.width = int(width)
    msg.info.height = int(height)
    msg.info.resolution = float(res)
    msg.info.origin.position.x = float(origin[0])
    msg.info.origin.position.y = float(origin[1])
    msg.info.origin.orientation.w = 1.0
    data = [0] * (int(width) * int(height))
    for r, c in lethal_cells:
        if 0 <= r < height and 0 <= c < width:
            data[r * width + c] = 100
    msg.data = data
    return msg


def _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0):
    node = DemoAutopilot.__new__(DemoAutopilot)
    node.finished = False
    node.started = 0.0
    node.limit = 600.0
    node.rec = None
    node.action_kind = "coverage"
    node.action_start = now_s - 5.0
    node.action_timeout = 35.0
    node.cancel_requested = False
    node.prog_cancelled = False
    node.goal = object()
    node.pending = False
    node.observe_until = 0.0
    node.need_scan = False
    node.force_scan = False
    node.scan_dwell = 0.50
    node.scan_w = 0.73
    node.max_w = 0.73
    node.scan_policy = "sector"
    node.sweep_queue = deque()
    node.face_goal = False
    node.step_left = 0.0
    node.arrival_component = None
    node.follow_path_handoff = None
    node.perimeter = SimpleNamespace(active=False)
    node.perimeter_goal = None
    node.perimeter_scan = False
    node.goal_xy = (pose_now[0], pose_now[1])
    node.goal_start_xy = (1.0, 1.0)
    node.instant_aborts = 0
    node.fast_escape = False
    node.blocked = BlockedZones()
    node._temp_goal_blocks = []
    node._temp_blocked = lambda xy, t: False
    node.trail = SimpleNamespace(points=[])
    node.stuck = SimpleNamespace(failed=lambda: None)
    node.pulls = SimpleNamespace(active=None, finished=lambda *a, **k: None)
    node.transit = None
    node.weak_holder = None
    node.surface_route = None
    node.furniture_goal = None
    node.furniture_end_looks = False
    node.abeam_glance = False
    node.batch = None
    node.observed = []
    node.tracks = {}
    node.target_count = 3
    node.visits = SimpleNamespace(remember_view=lambda pose, now: None)
    node.marker_reacquire = False
    node.strike_limit = 0
    node.guard_radial = None
    node._guard_at = -math.inf
    node.odom_w = 0.0
    node.odom_v = 0.0
    node.odom_wall = -1.0
    node.odom_ros_t = None
    node._robot_odom_w = 0.0
    node._robot_still_for_fusion = True
    node.nflb_enabled = True
    node.nflb_heading_set_cover_enabled = True
    node.nflb_goal_checker_enabled = False
    node.nflb_tree = ""
    node.transit_tree = ""
    node.nflb_settled_arrival_enabled = False
    node.nflb_yaw_departure_opt_enabled = False
    node.nflb_fast_scan_turn_enabled = False
    node.nflb_still_gated_dwell_enabled = False
    node.nflb_precompute_next_enabled = False
    node._nflb_arrival_pending = None
    node._nflb_sweep_active = False
    node._nflb_direct_turn = None
    node._nflb_turn_timer = None
    node._nflb_dwell_timer = None
    node._nflb_precomp = None
    node._nflb_dispatched = 1
    node._in_tick = False
    node._goal_seq = 0
    node._active_goal_handle = None
    node._active_res_future = None
    node._req_future = None
    node._abandoned = set()
    node._cancelled_spin_handles = set()
    node._cancelled_spin_futures = set()
    node._cancelled_spin_req_futures = set()
    node._cancelled_spin_seqs = set()
    node.camera_k = CAM_K_720P
    node.camera_width_px = DEFAULT_WIDTH_PX
    node.camera_height_px = DEFAULT_HEIGHT_PX
    node.map_msg = object()
    node.map_version = 1
    node.raised = SimpleNamespace(
        version=1,
        cells=set(),
        augment=lambda g, *a, **k: g,
        z_min_grid=lambda shape, res, orig, key=None: np.full(shape, np.inf, dtype=np.float64),
    )
    grid, res, origin = _make_open_room()
    node.grid_info = lambda: (grid, res, origin)
    node.scan_half_fov = lambda: SCAN_HALF_FOV_720P
    node.events = []
    node._now_val = float(now_s)
    node.now = lambda: node._now_val
    node.event = lambda name, **kw: node.events.append((name, kw))
    node._pose_val = tuple(pose_now)
    node._pose = lambda: node._pose_val
    node.robot = lambda: np.array([node._pose_val[0], node._pose_val[1], node._pose_val[2]], dtype=float)
    node._robot_offline = lambda: False
    node._is_stale_result_future = lambda fut: False
    node._pop_frontier_streak_req = lambda *a, **k: False
    node._pop_gv_nav_req = lambda *a, **k: False
    node._pop_compact_lookback_result = lambda *a, **k: None
    node._maybe_finish_gv_scan = lambda: None
    node._defer_blocked_scan = lambda: False
    node.get_clock = Mock()
    node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
    node.velocity = Mock()
    node.recovery_pub = Mock()
    node.recovery_swept_handoff = False
    node.tiers = None
    node.bump_walls = None
    node.room = None
    node.room_reg = None
    node.room_scope = "glass"
    node.prior_dir = ""
    node.local_costmap = None
    node.reposition_turn_radius = 0.245
    node.virtual_clearance = 0.44
    node.tsp_clearance = 0.27
    node.nflb_raised_cancel_radius_m = 0.35
    node._goal_mask = lambda pts, *a, **k: np.ones(len(pts), dtype=bool)
    node._raised_near_metric = lambda pts, r: np.zeros(len(pts), dtype=bool)
    node.out = Path("/tmp")
    return node


@unittest.skipUnless(HAS_YAML, "PyYAML required")
class Nav2ThroughputConfigTests(unittest.TestCase):
    def _clean_env(self):
        return {
            k: ""
            for k in (
                "TB4_NFLB_GOAL_CHECKER",
                "TB4_NFLB_XY_TOL",
                "TB4_NFLB_YAW_TOL",
                "TB4_MIN_APPROACH_SPEED",
                "TB4_VELOCITY_TIMEOUT",
                "TB4_BEHAVIOR_CYCLE_HZ",
                "TB4_SCAN_FAST_TURN",
                "TB4_NAV2_C6_RPP_SMAC_TRIM",
                "TB4_ROTATE_MIN_ANGLE",
                "TB4_MIN_LOOKAHEAD_DIST",
                "TB4_SCAN_W",
                "TB4_MAX_W",
            )
        }

    def test_c1_c2_c4_c6_all_default_off_in_make_params(self):
        with patch.dict(os.environ, self._clean_env(), clear=False):
            cfg = make_params.nav_params(0.306, 0.73, 0.53, nav2_stack="smac_rpp", adaptive_velocity=True)
            fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
            gb = cfg["planner_server"]["ros__parameters"]["GridBased"]
            beh = cfg["behavior_server"]["ros__parameters"]
            vs = cfg["velocity_smoother"]["ros__parameters"]
            self.assertAlmostEqual(fp["min_approach_linear_velocity"], 0.14, places=4)
            self.assertAlmostEqual(fp["rotate_to_heading_min_angle"], 0.35, places=4)
            self.assertEqual(gb["smoother"]["max_iterations"], 1000)
            self.assertAlmostEqual(gb["smoother"]["tolerance"], 1.0e-10)
            self.assertAlmostEqual(beh["cycle_frequency"], 10.0)
            self.assertAlmostEqual(beh["max_rotational_vel"], 0.53)
            self.assertAlmostEqual(beh["min_rotational_vel"], 0.22)
            self.assertAlmostEqual(beh["rotational_acc_lim"], 2.2)
            self.assertAlmostEqual(vs["velocity_timeout"], 0.50)
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                nav_yaml = tdir / "nav2_demo.yaml"
                nav_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                clutter_p, _ = make_params.prepare_transit(tdir, nav_yaml, DEMO_DIR / "navigate_no_backup.xml")
                clutter = yaml.safe_load(Path(clutter_p).read_text())["controller_server"]["ros__parameters"]
                self.assertEqual(set(clutter["goal_checker_plugins"]), {"general_goal_checker", "transit_goal_checker"})
                self.assertNotIn("nflb_goal_checker", clutter)
                self.assertFalse((tdir / "navigate_nflb.xml").exists())

    def test_c1_c2_c4_on_and_c6_off_in_arm(self):
        arm = _load_combo_arm()
        self.assertIsNotNone(arm)
        env = dict(self._clean_env(), **{k: str(v) for k, v in arm["extra_env"].items()})
        self.assertEqual(env["TB4_NAV2_C6_RPP_SMAC_TRIM"], "0")
        self.assertEqual(env["TB4_ROTATE_MIN_ANGLE"], "0.65")
        self.assertAlmostEqual(float(arm["max_w"]), 0.73, places=4)
        self.assertAlmostEqual(float(arm["scan_w"]), 0.53, places=4)
        self.assertLessEqual(float(arm["scan_w"]), float(arm["max_w"]))
        self.assertLess(float(arm["scan_w"]), float(arm["overrides"]["blur_angular"]))
        with patch.dict(os.environ, env, clear=False):
            cfg = make_params.nav_params(
                0.306,
                float(arm["max_w"]),
                float(arm["scan_w"]),
                robot_radius=float(env["TB4_ROBOT_RADIUS"]),
                inflation_radius=float(env["TB4_INFLATION_RADIUS"]),
                cost_scaling=float(env["TB4_COST_SCALING"]),
                nav2_stack=env["TB4_NAV2_STACK"],
                adaptive_velocity=True,
                rotate_min_angle=float(env["TB4_ROTATE_MIN_ANGLE"]),
            )
            fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
            gb = cfg["planner_server"]["ros__parameters"]["GridBased"]
            beh = cfg["behavior_server"]["ros__parameters"]
            vs = cfg["velocity_smoother"]["ros__parameters"]
            # C1 ON
            self.assertAlmostEqual(fp["min_approach_linear_velocity"], 0.20, places=4)
            # C2 OFF in v11a.12.5 arm (legacy 0.5 s velocity_timeout & 0.15 rad yaw tol)
            self.assertAlmostEqual(vs["velocity_timeout"], 0.5, places=4)
            # C4 (v11a.12.5 arm: scan_w back to 0.53 < blur_angular 0.65, direct turn OFF, 20 Hz behavior cycle ON)
            self.assertEqual(env["TB4_SCAN_FAST_TURN"], "0")
            self.assertFalse(arm["overrides"]["nflb_fast_scan_turn_enabled"])
            self.assertAlmostEqual(vs["max_velocity"][2], 0.73, places=4)
            self.assertAlmostEqual(beh["max_rotational_vel"], 0.53, places=4)
            self.assertAlmostEqual(beh["cycle_frequency"], 20.0, places=4)
            self.assertAlmostEqual(beh["simulate_ahead_time"], 0.5, places=4)
            self.assertAlmostEqual(beh["min_rotational_vel"], 0.22, places=4)
            self.assertAlmostEqual(beh["rotational_acc_lim"], 2.2, places=4)
            # C6 MUST stay OFF in arm
            self.assertAlmostEqual(fp["rotate_to_heading_min_angle"], 0.65, places=4)
            self.assertEqual(gb["smoother"]["max_iterations"], 1000)
            self.assertAlmostEqual(gb["smoother"]["tolerance"], 1.0e-10)

            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                nav_yaml = tdir / "nav2_demo.yaml"
                nav_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                clutter_p, transit_xml = make_params.prepare_transit(
                    tdir, nav_yaml, DEMO_DIR / "navigate_no_backup.xml",
                    prefer_unvisited=True, replan="valid-path",
                    transit_xy_tolerance=float(env["TB4_TRANSIT_XY_TOL"]),
                )
                clutter = yaml.safe_load(Path(clutter_p).read_text())["controller_server"]["ros__parameters"]
                self.assertIn("nflb_goal_checker", clutter["goal_checker_plugins"])
                ngc = clutter["nflb_goal_checker"]
                self.assertAlmostEqual(ngc["xy_goal_tolerance"], 0.22, places=4)
                # C2 OFF in v11a.12.5 arm: inherits general_goal_checker's 0.15 rad yaw tol
                self.assertAlmostEqual(ngc["yaw_goal_tolerance"], 0.15, places=4)
                self.assertIs(ngc["stateful"], False)
                # general_goal_checker stays strict 0.12 / 0.15
                self.assertAlmostEqual(clutter["general_goal_checker"]["xy_goal_tolerance"], 0.12, places=4)
                self.assertAlmostEqual(clutter["general_goal_checker"]["yaw_goal_tolerance"], 0.15, places=4)
                nflb_xml = tdir / "navigate_nflb.xml"
                self.assertTrue(nflb_xml.is_file())
                follow_nflb, = ET.parse(nflb_xml).findall(".//FollowPath")
                self.assertEqual(follow_nflb.get("goal_checker_id"), "nflb_goal_checker")
                follow_tr, = ET.parse(transit_xml).findall(".//FollowPath")
                self.assertEqual(follow_tr.get("goal_checker_id"), "transit_goal_checker")

    def test_c1_rejects_xy_tol_exceeding_min_lookahead_minus_012(self):
        env = dict(self._clean_env(), TB4_MIN_LOOKAHEAD_DIST="0.35", TB4_NFLB_GOAL_CHECKER="1", TB4_NFLB_XY_TOL="0.25")
        with patch.dict(os.environ, env, clear=False):
            cfg = make_params.nav_params(0.306, 0.73, 0.73, nav2_stack="smac_rpp", adaptive_velocity=True)
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                nav_yaml = tdir / "nav2_demo.yaml"
                nav_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                with self.assertRaises(ValueError):
                    make_params.prepare_transit(tdir, nav_yaml, DEMO_DIR / "navigate_no_backup.xml")

    def test_c6_flag_enables_rotate_min_angle_and_smac_smoother_trim(self):
        env = dict(self._clean_env(), TB4_NAV2_C6_RPP_SMAC_TRIM="1", TB4_ROTATE_MIN_ANGLE="0.65")
        with patch.dict(os.environ, env, clear=False):
            cfg = make_params.nav_params(
                0.306, 0.73, 0.73, nav2_stack="smac_rpp", adaptive_velocity=True, rotate_min_angle=0.65
            )
            fp = cfg["controller_server"]["ros__parameters"]["FollowPath"]
            gb = cfg["planner_server"]["ros__parameters"]["GridBased"]
            self.assertAlmostEqual(fp["rotate_to_heading_min_angle"], 0.90, places=4)
            self.assertEqual(gb["smoother"]["max_iterations"], 200)
            self.assertAlmostEqual(gb["smoother"]["tolerance"], 1.0e-4)


class C3YawAndDepartureTests(unittest.TestCase):
    def test_c3a_single_heading_interval_minimizes_approach_plus_departure_and_passes_qrm(self):
        planner = NflbSweepPlanner(heading_set_cover_enabled=True, yaw_departure_opt_enabled=True)
        # Single compact patch directly ahead (+0 deg, 2.2 m) -> ~+/-20 deg slack inside 5-deg inner margin
        patch = _make_patch(5.0, 4.0, 0.0, 2.2, idx=1)
        pose = NflbPose(xy=(5.0, 4.0), yaw=0.0, tier=1, target_patches=(patch,), patch_count=1)
        # Approach from south-west (moving toward +25 deg) AND next stop toward +30 deg
        approach_from = (5.0 - 2.0 * math.cos(math.radians(25.0)), 4.0 - 2.0 * math.sin(math.radians(25.0)))
        next_xy = (5.0 + 2.5 * math.cos(math.radians(30.0)), 4.0 + 2.5 * math.sin(math.radians(30.0)))

        opt_yaw = planner.optimize_stop_yaw(
            pose,
            approach_from_xy=approach_from,
            next_xy=next_xy,
            half_fov_rad=SCAN_HALF_FOV_720P,
            camera_k=CAM_K_720P,
            width_px=DEFAULT_WIDTH_PX,
            height_px=DEFAULT_HEIGHT_PX,
        )
        # Must shift strictly toward positive (+approach/+depart) side
        self.assertGreater(opt_yaw, math.radians(8.0))
        app_b = math.atan2(4.0 - approach_from[1], 5.0 - approach_from[0])
        dep_b = math.atan2(next_xy[1] - 4.0, next_xy[0] - 5.0)
        old_cost = abs(wrap_angle(0.0 - app_b)) + abs(wrap_angle(dep_b - 0.0))
        new_cost = abs(wrap_angle(opt_yaw - app_b)) + abs(wrap_angle(dep_b - opt_yaw))
        self.assertLess(new_cost, old_cost - math.radians(15.0))

        # Verify 100% quad_readable_mask across dense planar positions on patch at opt_yaw
        s_vals = np.linspace(-0.20, 0.20, 41)
        pts = np.column_stack((np.full_like(s_vals, patch.xy[0]), patch.xy[1] + s_vals))
        nrms = np.repeat(np.array([patch.normal]), len(s_vals), axis=0)
        cam_xy = _camera_xy_for_yaw(pose.xy, opt_yaw)
        ok = quad_readable_mask(
            cam_xy, opt_yaw, pts, nrms,
            max_range_m=planner.max_range_m,
            max_incidence_deg=planner.max_incidence_deg,
            marker_size_m=planner.marker_size_m,
            min_edge_px=planner.min_edge_px,
            camera_k=CAM_K_720P,
            width_px=DEFAULT_WIDTH_PX,
            height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertTrue(bool(np.all(ok)))
        # Arrival scan headings at opt_yaw must need 0 extra spins!
        grid, res, origin = _make_open_room()
        extra_h = planner.arrival_scan_headings(
            pose, pose.xy, opt_yaw, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertEqual(extra_h, [])

    def test_c3b_multi_heading_sweep_ends_facing_next_stop(self):
        grid, res, origin = _make_open_room()
        p_neg = _make_patch(5.0, 4.0, -75.0, 2.3, idx=1)
        p_pos = _make_patch(5.0, 4.0, +75.0, 2.3, idx=2)
        pose = NflbPose(xy=(5.0, 4.0), yaw=0.0, tier=1, target_patches=(p_neg, p_pos), patch_count=2)

        planner_on = NflbSweepPlanner(heading_set_cover_enabled=True, yaw_departure_opt_enabled=True)
        # Next stop at +80 deg -> final heading should be near +75 deg
        hs_pos = planner_on.arrival_scan_headings(
            pose, pose.xy, 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            next_xy=(5.0 + 2.0 * math.cos(math.radians(80.0)), 4.0 + 2.0 * math.sin(math.radians(80.0))),
        )
        # Next stop at -80 deg -> final heading should be near -75 deg
        hs_neg = planner_on.arrival_scan_headings(
            pose, pose.xy, 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            next_xy=(5.0 + 2.0 * math.cos(math.radians(-80.0)), 4.0 + 2.0 * math.sin(math.radians(-80.0))),
        )
        self.assertEqual(len(hs_pos), 2)
        self.assertEqual(len(hs_neg), 2)
        self.assertGreater(hs_pos[-1], math.radians(40.0))
        self.assertLess(hs_neg[-1], math.radians(-40.0))

        # Every consecutive step >= 0.075 rad and both patches pass quad_readable_mask
        for seq in (hs_pos, hs_neg):
            prev = 0.0
            for h in seq:
                self.assertGreaterEqual(abs(wrap_angle(h - prev)), 0.075 - 1e-6)
                prev = h
            for p in (p_neg, p_pos):
                pts = np.array([p.xy], dtype=np.float64)
                nrms = np.array([p.normal], dtype=np.float64)
                covered = any(
                    bool(quad_readable_mask(
                        _camera_xy_for_yaw(pose.xy, h), h, pts, nrms,
                        max_range_m=planner_on.max_range_m,
                        max_incidence_deg=planner_on.max_incidence_deg,
                        marker_size_m=planner_on.marker_size_m,
                        min_edge_px=planner_on.min_edge_px,
                        camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
                    )[0])
                    for h in [0.0] + list(seq)
                )
                self.assertTrue(covered)

        # Default OFF ignores next_xy
        planner_off = NflbSweepPlanner(heading_set_cover_enabled=True, yaw_departure_opt_enabled=False)
        off_pos = planner_off.arrival_scan_headings(
            pose, pose.xy, 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            next_xy=(5.0 + 2.0 * math.cos(math.radians(80.0)), 4.0 + 2.0 * math.sin(math.radians(80.0))),
        )
        off_neg = planner_off.arrival_scan_headings(
            pose, pose.xy, 0.0, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            next_xy=(5.0 + 2.0 * math.cos(math.radians(-80.0)), 4.0 + 2.0 * math.sin(math.radians(-80.0))),
        )
        self.assertEqual(off_pos, off_neg)

    def test_probe5_c3_yaw_rejects_blind_and_partial_readability_and_falls_back(self):
        # Probe 5a: optical-centre raised LOS blocks negative yaws (incl. -12 deg and 0 deg)
        # while +1 deg (and positive side) is 81/81 clear. Even when approach+depart pull
        # strongly toward -12 deg, C3 MUST reject blind yaws and choose a 100%-LOS-clear yaw.
        grid, res, origin = _make_open_room()
        planner = NflbSweepPlanner(
            heading_set_cover_enabled=True,
            yaw_departure_opt_enabled=True,
            obs_vfov_envelope_enabled=True,
        )
        rx, ry_a = 5.0, 3.9815
        patch_p = _make_patch(rx, ry_a, 0.0, 2.0, idx=1)
        pose = NflbPose(xy=(rx, ry_a), yaw=0.0, tier=1, target_patches=(patch_p,), patch_count=1)
        # Dense 81-point patch array matching optimize_stop_yaw / arrival_scan_headings
        tx, ty = _patch_planar_tangent(patch_p, (rx, ry_a))
        s_max = max(0.0, 0.5 * planner.patch_size_m - 0.5 * planner.marker_size_m)
        s_dense = np.linspace(-s_max, s_max, int(round((2.0 * s_max) / 0.005)) + 1, dtype=np.float64)
        self.assertEqual(len(s_dense), 81)
        all_pts = np.column_stack((patch_p.xy[0] + s_dense * tx, patch_p.xy[1] + s_dense * ty))
        all_nrms = np.repeat(np.array([patch_p.normal], dtype=np.float64), len(s_dense), axis=0)

        raised_z = np.full(grid.shape, np.inf, dtype=np.float64)
        raised_z[80:83, 101:103] = 0.20  # y in [4.00, 4.15], x in [5.05, 5.15]
        cam_neg12 = _camera_xy_for_yaw((rx, ry_a), math.radians(-12.0))
        los_neg12 = _batch_los_clear(
            grid, res, origin,
            np.repeat([cam_neg12], len(all_pts), axis=0), all_pts,
            target_normals=all_nrms, raised_z_min=raised_z,
        )
        self.assertFalse(bool(np.all(los_neg12)), "Precondition: -12 deg must be blocked by raised panel")
        cam_zero = _camera_xy_for_yaw((rx, ry_a), 0.0)
        los_zero = _batch_los_clear(
            grid, res, origin,
            np.repeat([cam_zero], len(all_pts), axis=0), all_pts,
            target_normals=all_nrms, raised_z_min=raised_z,
        )
        self.assertFalse(bool(np.all(los_zero)), "Precondition: 0 deg must be blocked by raised panel")
        cam_pos5 = _camera_xy_for_yaw((rx, ry_a), math.radians(5.0))
        los_pos5 = _batch_los_clear(
            grid, res, origin,
            np.repeat([cam_pos5], len(all_pts), axis=0), all_pts,
            target_normals=all_nrms, raised_z_min=raised_z,
        )
        self.assertTrue(bool(np.all(los_pos5)), "Precondition: +5 deg must be 81/81 LOS-clear")

        # Pull strongly toward -12 deg via approach_from_xy and next_xy
        pull_neg = (rx + 2.0 * math.cos(math.radians(-12.0)), ry_a + 2.0 * math.sin(math.radians(-12.0)))
        from_neg = (rx - 2.0 * math.cos(math.radians(-12.0)), ry_a - 2.0 * math.sin(math.radians(-12.0)))
        chosen_yaw = planner.optimize_stop_yaw(
            pose,
            approach_from_xy=from_neg,
            next_xy=pull_neg,
            half_fov_rad=SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            raised_z_min=raised_z,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        cam_chosen = _camera_xy_for_yaw((rx, ry_a), chosen_yaw)
        los_chosen = _batch_los_clear(
            grid, res, origin,
            np.repeat([cam_chosen], len(all_pts), axis=0), all_pts,
            target_normals=all_nrms, raised_z_min=raised_z,
        )
        self.assertTrue(bool(np.all(los_chosen)), f"Chosen yaw {math.degrees(chosen_yaw):.1f} deg must be 81/81 LOS-clear")
        self.assertGreater(chosen_yaw, 0.0)

        # Also test 2D grid obstacle with raised_z_min=None (must STILL check optical-centre LOS!)
        grid_2d = grid.copy()
        grid_2d[80:83, 101:103] = 100
        chosen_2d = planner.optimize_stop_yaw(
            pose,
            approach_from_xy=from_neg,
            next_xy=pull_neg,
            half_fov_rad=SCAN_HALF_FOV_720P,
            grid=grid_2d, resolution=res, origin=origin,
            raised_z_min=None,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        cam_2d = _camera_xy_for_yaw((rx, ry_a), chosen_2d)
        los_2d = _batch_los_clear(
            grid_2d, res, origin,
            np.repeat([cam_2d], len(all_pts), axis=0), all_pts,
            target_normals=all_nrms, raised_z_min=None,
        )
        self.assertTrue(bool(np.all(los_2d)))

        # Probe 5b: Partial readability (+18 deg reads <81/81 pts while -16 deg reads 81/81).
        ry = 4.0
        p_rng = NflbPatch(
            xy=(rx + 4.236, ry + 0.05),
            normal=(-1.0, 0.0),
            face_bin=0,
            tier=1,
            cell_keys=((3, 3),),
            cell_count=4,
            kind="compact",
            weight=4.0,
        )
        tx_r, ty_r = _patch_planar_tangent(p_rng, (rx, ry))
        pts_r = np.column_stack((p_rng.xy[0] + s_dense * tx_r, p_rng.xy[1] + s_dense * ty_r))
        nrms_r = np.repeat(np.array([p_rng.normal], dtype=np.float64), len(s_dense), axis=0)
        qrm_kw = dict(
            max_range_m=planner.max_range_m,
            min_range_m=planner.obs_min_range_m,
            max_incidence_deg=min(planner.max_incidence_deg, planner.obs_max_incidence_deg),
            marker_size_m=planner.marker_size_m,
            min_edge_px=planner.min_edge_px,
            marker_z_min_m=planner.obs_marker_z_min_m,
            marker_z_max_m=planner.obs_marker_z_max_m,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        # Verify precondition: +18 deg fails >=1 of 81 points, while -16 deg reads ALL 81/81!
        cnt_pos18 = int(np.count_nonzero(quad_readable_mask(
            _camera_xy_for_yaw((rx, ry), math.radians(18.0)), math.radians(18.0), pts_r, nrms_r, **qrm_kw
        )))
        cnt_neg16 = int(np.count_nonzero(quad_readable_mask(
            _camera_xy_for_yaw((rx, ry), math.radians(-16.0)), math.radians(-16.0), pts_r, nrms_r, **qrm_kw
        )))
        self.assertLess(cnt_pos18, 81, f"Precondition: +18 deg must read <81/81 (got {cnt_pos18})")
        self.assertEqual(cnt_neg16, 81, f"Precondition: -16 deg must read 81/81 (got {cnt_neg16})")

        pose_r = NflbPose(xy=(rx, ry), yaw=0.0, tier=1, target_patches=(p_rng,), patch_count=1)
        pull_pos = (rx + 2.0 * math.cos(math.radians(18.0)), ry + 2.0 * math.sin(math.radians(18.0)))
        from_pos = (rx - 2.0 * math.cos(math.radians(18.0)), ry - 2.0 * math.sin(math.radians(18.0)))
        opt_r = planner.optimize_stop_yaw(
            pose_r,
            approach_from_xy=from_pos,
            next_xy=pull_pos,
            half_fov_rad=SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        cnt_opt = int(np.count_nonzero(quad_readable_mask(
            _camera_xy_for_yaw((rx, ry), opt_r), opt_r, pts_r, nrms_r, **qrm_kw
        )))
        self.assertEqual(cnt_opt, 81, f"C3 must choose an 81/81 readable yaw (got {cnt_opt}/81 at {math.degrees(opt_r):.1f} deg)")

        # Probe 5c: When NO yaw achieves full readability, fall back to the T3/v11a.11.2 pose.yaw!
        raised_block_all = np.full(grid.shape, np.inf, dtype=np.float64)
        raised_block_all[70:91, 110:113] = 0.15  # solid raised wall across entire patch sightline
        pose_fb = NflbPose(xy=(rx, ry_a), yaw=0.123, tier=1, target_patches=(patch_p,), patch_count=1)
        fb_yaw = planner.optimize_stop_yaw(
            pose_fb,
            approach_from_xy=from_neg,
            next_xy=pull_neg,
            half_fov_rad=SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            raised_z_min=raised_block_all,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertAlmostEqual(fb_yaw, 0.123, places=6)


@unittest.skipUnless(HAS_ROS, "ROS2 runtime required")
class RuntimeThroughputTests(unittest.TestCase):
    def test_c1_nflb_bt_used_only_for_nflb_goals(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            nflb_xml = tdir / "navigate_nflb.xml"
            nflb_xml.write_text("<root/>", encoding="utf-8")
            transit_xml = tdir / "navigate_transit.xml"
            transit_xml.write_text("<root/>", encoding="utf-8")

            node = _make_nflb_node()
            node.out = tdir
            node.transit_tree = str(transit_xml)
            node.nflb_goal_checker_enabled = True
            node.plan = {}
            node._publish_plan = Mock()
            node._undo_visited = Mock()
            node._idle_pairs = []
            node.perimeter_choice = node.pull_choice = node.furniture_choice = None
            node.local_choice = node.global_choice = node.compact_lookback_choice = None
            node._strike_at = None
            node.face_coverage = node.face_views = node.adaptive = False
            node.room_scope = "glass"
            node.prior_dir = ""
            node.room_reg = None
            node.room = None
            node.bump_walls = None
            node.near_sector = None
            node.scan_policy = "off"
            node.weave = False
            node.frontier_streak = 0
            node.local_streak = 0
            node.nav = object()
            node.send = Mock()
            node._raised_near_metric = lambda pts, r: np.zeros(len(pts), dtype=bool)
            pose = NflbPose(xy=(5.0, 4.0), yaw=0.3, tier=1, target_patches=(), patch_count=1, path_m=2.5)
            node._nflb = NflbSweepPlanner()
            node._nflb_choice = pose

            with patch.object(Autopilot, "navigate") as mock_nav:
                node.navigate(pose.xy, pose.yaw, "explore")
                mock_nav.assert_called_once()
                self.assertEqual(mock_nav.call_args.kwargs.get("behavior_tree"), str(nflb_xml))

            # Non-NFLB approach goal MUST NOT receive navigate_nflb.xml
            node._nflb_choice = None
            with patch.object(Autopilot, "navigate") as mock_nav:
                node.navigate((3.0, 3.0), 0.1, "approach")
                mock_nav.assert_called_once()
                self.assertNotEqual(mock_nav.call_args.kwargs.get("behavior_tree", ""), str(nflb_xml))

            # Non-NFLB plain explore goal uses transit_tree, NOT navigate_nflb.xml
            node._nflb_choice = None
            with patch.object(Autopilot, "navigate") as mock_nav:
                node.navigate((3.5, 3.5), 0.2, "explore")
                mock_nav.assert_called_once()
                self.assertEqual(mock_nav.call_args.kwargs.get("behavior_tree", ""), str(transit_xml))

            # Flag OFF -> NFLB uses default BT (not navigate_nflb.xml)
            node.nflb_goal_checker_enabled = False
            node._nflb_choice = pose
            with patch.object(Autopilot, "navigate") as mock_nav:
                node.navigate(pose.xy, pose.yaw, "explore")
                mock_nav.assert_called_once()
                self.assertEqual(mock_nav.call_args.kwargs.get("behavior_tree", ""), "")

    def test_c2_brake_and_deferred_headings_eliminate_overshoot_micro_spin(self):
        # Patch at +18 deg, 2.2 m (edges +11.5..+24.5 deg):
        # - Pre-coast at -0.22 rad (-12.6 deg): far edge is +37.1 deg > 28.1 deg -> WOULD trigger a reversal spin!
        # - Settled on goal.yaw = 0.0 rad: far edge is +24.5 deg < 28.1 deg -> 0 spins needed!
        p_edge = _make_patch(5.0, 4.0, +18.0, 2.2, idx=1)
        pose = NflbPose(xy=(5.0, 4.0), yaw=0.0, tier=1, target_patches=(p_edge,), patch_count=1)
        node = _make_nflb_node(pose_now=(5.0, 4.0, -0.22), now_s=250.0)
        node.nflb_settled_arrival_enabled = True
        node._nflb = NflbSweepPlanner(heading_set_cover_enabled=True)
        node._nflb.tour = [pose]
        node._pop_nflb_result = lambda fut, h: pose
        node._brake_velocity = Mock()

        # Verify evaluating pre-coast (-0.22 rad) WOULD have queued a spin
        grid, res, origin = node.grid_info()
        pre_coast_hs = node._nflb.arrival_scan_headings(
            pose, (5.0, 4.0), -0.22, SCAN_HALF_FOV_720P,
            grid=grid, resolution=res, origin=origin,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
        )
        self.assertGreaterEqual(len(pre_coast_hs), 1)

        # Spinning at +0.60 rad/s when Nav2 declares success at -0.22 rad (-12.6 deg short of goal.yaw=0)
        node._on_odom(_make_odom(250.0, v=0.0, w=0.60))
        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))
        node.result(fut)

        # Active brake fired immediately (both _brake_velocity and zero /demo/recovery_cmd)
        self.assertGreaterEqual(node._brake_velocity.call_count, 1)
        self.assertGreaterEqual(node.recovery_pub.publish.call_count, 1)
        last_cmd = node.recovery_pub.publish.call_args.args[0]
        self.assertEqual(last_cmd.twist.linear.x, 0.0)
        self.assertEqual(last_cmd.twist.angular.z, 0.0)
        # arrival_scan_headings DEFERRED while |w| >= 0.15 -> sweep_queue still empty, pending active
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertFalse(node._nflb_arrival_pending["headings_computed"])
        self.assertEqual(len(node.sweep_queue), 0)

        # Robot coasts onto goal.yaw = 0.0 rad and settles at t=250.25 with |w|=0.04 < 0.15
        node._now_val = 250.25
        node._pose_val = (5.0, 4.0, 0.0)
        node._on_odom(_make_odom(250.25, v=0.0, w=0.04))

        self.assertTrue(node._nflb_arrival_pending["headings_computed"])
        # Because headings were computed on the settled pose (yaw=0.0), 0 reversal micro-spins queued!
        self.assertEqual(len(node.sweep_queue), 0)
        # C5 is OFF -> hard cap is 2.0 s until continuous >= 0.50 s stillness & >= 0.80 s elapsed
        self.assertAlmostEqual(node.observe_until, 252.0, places=3)
        self.assertEqual(len(node._nflb.visited_poses), 0)
        # Feed continuous fresh still odom through t=250.80 (>=0.50 s continuous stillness & >=0.80 s elapsed)
        for k in range(1, 12):
            tk = 250.25 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.02))
        self.assertIsNone(node._nflb_arrival_pending)
        self.assertAlmostEqual(node.observe_until, 250.80, places=3)
        self.assertEqual(len(node._nflb.visited_poses), 1)

    def test_c4_direct_turn_respects_max_w_and_full_still_dwell(self):
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.nflb_fast_scan_turn_enabled = True
        node._nflb_sweep_active = True
        node.scan_w = 0.73
        node.max_w = 0.73
        node.scan_dwell = 0.50
        node.create_timer = Mock(return_value=Mock())
        node._on_local_costmap(_make_local_costmap(250.0))
        node._on_odom(_make_odom(250.0, v=0.0, w=0.0))

        # Start turn to +1.0 rad: tick 0 (raw_dt=0) commands 0.0 until ROS clock advances
        self.assertTrue(node._start_nflb_direct_turn(1.0))
        self.assertIsNotNone(node._nflb_direct_turn)
        self.assertEqual(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        # Step through rotation with advancing ROS clock, fresh odom, & fresh clear costmap
        seen_nonzero = False
        for t_cur, yaw_cur, w_cur in [
            (250.05, 0.02, 0.10),
            (250.15, 0.10, 0.35),
            (250.50, 0.50, 0.73),
            (250.90, 0.90, 0.50),
            (251.05, 0.99, 0.25),
        ]:
            node._now_val = t_cur
            node._pose_val = (5.0, 4.0, yaw_cur)
            node._on_local_costmap(_make_local_costmap(t_cur))
            node._on_odom(_make_odom(t_cur, v=0.0, w=w_cur))
            node._tick_nflb_direct_turn()
            msg = node.recovery_pub.publish.call_args.args[0]
            self.assertEqual(msg.twist.linear.x, 0.0)
            self.assertLessEqual(abs(msg.twist.angular.z), 0.73 + 1e-9)
            if abs(msg.twist.angular.z) > 0.0:
                seen_nonzero = True
        self.assertTrue(seen_nonzero)

        # Robot reaches target at t=251.15 -> enters "dwelling", NOT yet credited as observed
        node._now_val = 251.15
        node._pose_val = (5.0, 4.0, 1.00)
        node._on_local_costmap(_make_local_costmap(251.15))
        node._on_odom(_make_odom(251.15, v=0.0, w=0.05))
        node._tick_nflb_direct_turn()
        self.assertIsNotNone(node._nflb_direct_turn)
        self.assertEqual(node._nflb_direct_turn["phase"], "dwelling")
        self.assertEqual(len(node.observed), 0)
        self.assertEqual(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        # Continuous >= 0.50 s fresh stillness (251.15 -> 251.65) completes & credits observed!
        for k in range(1, 11):
            tk = 251.15 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.02))
        self.assertIsNone(node._nflb_direct_turn)
        self.assertEqual(len(node.observed), 1)
        self.assertAlmostEqual(node.observe_until, 251.65, places=3)

    def test_delta3_direct_turn_missing_costmap_fails_closed_commands_zero(self):
        # Missing local_costmap (None) MUST fail closed (NOT 'clear') and command 0.0!
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.nflb_fast_scan_turn_enabled = True
        node._nflb_sweep_active = True
        node.local_costmap = None
        node.create_timer = Mock(return_value=Mock())
        self.assertEqual(node._nflb_local_costmap_state(250.0), "stale")
        node._on_odom(_make_odom(250.0, v=0.0, w=0.0))
        self.assertTrue(node._start_nflb_direct_turn(1.2))

        # Even with fresh odom AND advancing ROS clock, missing costmap MUST command 0.0 on every tick!
        for k in range(1, 21):
            tk = 250.0 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.0))
            node._tick_nflb_direct_turn()
            self.assertEqual(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        # Once a fresh clear costmap arrives, normal turning resumes
        node._now_val = 251.05
        node._on_local_costmap(_make_local_costmap(251.05))
        node._on_odom(_make_odom(251.05, v=0.0, w=0.0))
        node._tick_nflb_direct_turn()
        self.assertEqual(node._nflb_local_costmap_state(251.05), "clear")
        # Reset last_t happened on 250.0 (raw_dt=1.05>0.50 -> resets last_t to 251.05 and waits 1 tick),
        # then next 0.05 s tick starts turning cleanly!
        node._now_val = 251.10
        node._on_odom(_make_odom(251.10, v=0.0, w=0.0))
        node._tick_nflb_direct_turn()
        self.assertGreater(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

    def test_probe1_direct_turn_aborts_when_local_costmap_becomes_lethal(self):
        # Subcase A: local costmap turns lethal via _on_local_costmap mid-turn
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.nflb_fast_scan_turn_enabled = True
        node._nflb_sweep_active = True
        node.sweep_queue.append(("scan", 1.5))
        node.create_timer = Mock(return_value=Mock())
        node._on_local_costmap(_make_local_costmap(250.0))
        node._on_odom(_make_odom(250.0, v=0.0, w=0.0))
        self.assertTrue(node._start_nflb_direct_turn(1.0))

        # Advance 1 tick while clear -> starts turning (w > 0)
        node._now_val = 250.05
        node._on_odom(_make_odom(250.05, v=0.0, w=0.05))
        node._tick_nflb_direct_turn()
        self.assertGreater(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        # Local costmap becomes lethal at robot cell (row=80, col=100 for (5.0, 4.0))
        node.recovery_pub.publish.reset_mock()
        node._now_val = 250.10
        node._on_local_costmap(_make_local_costmap(250.10, lethal_cells=[(80, 100)]))
        self.assertIsNone(node._nflb_direct_turn)
        self.assertEqual(len(node.sweep_queue), 0)
        self.assertEqual(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)
        self.assertTrue(any(ev == "nflb_fast_turn_aborted" and kw.get("reason") == "local_costmap_lethal" for ev, kw in node.events))

        # Subcase B: local_costmap mutated directly without _on_local_costmap -> next tick MUST command 0.0, never +0.132!
        node2 = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node2.nflb_fast_scan_turn_enabled = True
        node2._nflb_sweep_active = True
        node2.create_timer = Mock(return_value=Mock())
        node2.local_costmap = _make_local_costmap(250.0)
        node2._on_odom(_make_odom(250.0, v=0.0, w=0.0))
        self.assertTrue(node2._start_nflb_direct_turn(1.0))
        node2._now_val = 250.05
        node2._on_odom(_make_odom(250.05, v=0.0, w=0.05))
        node2._tick_nflb_direct_turn()
        self.assertGreater(node2.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        node2.recovery_pub.publish.reset_mock()
        node2._now_val = 250.10
        node2._on_odom(_make_odom(250.10, v=0.0, w=0.05))
        node2.local_costmap = _make_local_costmap(250.10, lethal_cells=[(82, 101)])  # within 0.245m radius
        node2._tick_nflb_direct_turn()
        self.assertIsNone(node2._nflb_direct_turn)
        for call in node2.recovery_pub.publish.call_args_list:
            self.assertEqual(call.args[0].twist.angular.z, 0.0)

    def test_probe2_no_motion_command_from_stale_odom_or_frozen_ros_clock(self):
        # (A) Fresh wall-clock odom arrivals with stale ROS source stamps + frozen ROS clock:
        # command MUST stay 0.0 across 40 ticks (never ramp to +0.73!)
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.nflb_fast_scan_turn_enabled = True
        node._nflb_sweep_active = True
        node.create_timer = Mock(return_value=Mock())
        node._on_odom(_make_odom(240.0, v=0.0, w=0.0))  # stale source stamp, fresh wall arrival
        self.assertTrue(node._start_nflb_direct_turn(1.2))
        for _ in range(40):
            node._on_odom(_make_odom(240.0, v=0.0, w=0.0))
            node._tick_nflb_direct_turn()
            self.assertEqual(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        # (B) Advancing ROS clock with stale source stamps -> command MUST stay 0.0
        for step_i in range(1, 20):
            node._now_val = 250.0 + 0.05 * step_i
            node._on_odom(_make_odom(240.0, v=0.0, w=0.0))
            node._tick_nflb_direct_turn()
            self.assertEqual(node.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

        # (C) Fresh odom & advancing clock starts turning, then ROS clock freezes -> MUST drop to 0.0 immediately!
        node2 = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node2.nflb_fast_scan_turn_enabled = True
        node2._nflb_sweep_active = True
        node2.create_timer = Mock(return_value=Mock())
        node2._on_local_costmap(_make_local_costmap(250.0))
        node2._on_odom(_make_odom(250.0, v=0.0, w=0.0))
        self.assertTrue(node2._start_nflb_direct_turn(1.2))
        node2._now_val = 250.05
        node2._on_odom(_make_odom(250.05, v=0.0, w=0.05))
        node2._tick_nflb_direct_turn()
        self.assertGreater(node2.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)
        # Freeze ROS clock at 250.05 while fresh wall-clock odom keeps arriving
        for _ in range(30):
            node2._on_odom(_make_odom(250.05, v=0.0, w=0.05))
            node2._tick_nflb_direct_turn()
            self.assertEqual(node2.recovery_pub.publish.call_args.args[0].twist.angular.z, 0.0)

    def test_probe3_heading_not_marked_observed_while_moving_and_2s_cap_uncredited(self):
        # (A) Direct turn: reaches target, brakes, then 0.50 s .. 1.95 s elapses while measured w = 0.60
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.nflb_fast_scan_turn_enabled = True
        node._nflb_sweep_active = True
        node.create_timer = Mock(return_value=Mock())
        node._on_local_costmap(_make_local_costmap(250.0))
        node._on_odom(_make_odom(250.0, v=0.0, w=0.0))
        self.assertTrue(node._start_nflb_direct_turn(0.5))
        # Arrive at target yaw at t=250.05 -> enters "dwelling"
        node._now_val = 250.05
        node._pose_val = (5.0, 4.0, 0.5)
        node._on_local_costmap(_make_local_costmap(250.05))
        node._on_odom(_make_odom(250.05, v=0.0, w=0.60))
        node._tick_nflb_direct_turn()
        self.assertIsNotNone(node._nflb_direct_turn)
        self.assertEqual(node._nflb_direct_turn["phase"], "dwelling")

        # 0.50 s and 1.50 s elapsed while measured w is still 0.60 -> NEVER marked observed!
        for k in range(1, 31):
            tk = 250.05 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.60))
            node._tick_nflb_direct_turn()
        self.assertIsNotNone(node._nflb_direct_turn)
        self.assertEqual(len(node.observed), 0)

        # At 2.0 s hard cap (t=252.05) still moving -> logged unobserved, NOT credited, moves on cleanly
        for k in range(31, 41):
            tk = 250.05 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.60))
            node._tick_nflb_direct_turn()
        self.assertIsNone(node._nflb_direct_turn)
        self.assertEqual(len(node.observed), 0)
        self.assertTrue(any(ev == "nflb_fast_turn_unobserved" and kw.get("observed") is False for ev, kw in node.events))

        # (B) Nav2 Spin NFLB heading under C2: moving odom w=0.60 never credits observed!
        n_spin = _make_nflb_node(pose_now=(5.0, 4.0, 0.5), now_s=260.0)
        n_spin.action_kind = "scan"
        n_spin.nflb_settled_arrival_enabled = True
        n_spin._nflb_sweep_active = True
        n_spin._pop_nflb_result = lambda f, h: None
        n_spin._on_odom(_make_odom(260.0, v=0.0, w=0.60))
        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))
        n_spin.result(fut)
        self.assertEqual(len(n_spin.observed), 0)
        self.assertIsNotNone(n_spin._nflb_arrival_pending)
        # 0.60 s elapsed while w=0.60 -> still NOT credited
        for k in range(1, 13):
            tk = 260.0 + 0.05 * k
            n_spin._now_val = tk
            n_spin._on_odom(_make_odom(tk, v=0.0, w=0.60))
        self.assertEqual(len(n_spin.observed), 0)
        self.assertIsNotNone(n_spin._nflb_arrival_pending)
        # Hit 2.0 s hard cap while w=0.60 -> logged unobserved, NOT credited, moves on
        n_spin._now_val = 262.0
        n_spin._on_odom(_make_odom(262.0, v=0.0, w=0.60))
        self.assertIsNone(n_spin._nflb_arrival_pending)
        self.assertEqual(len(n_spin.observed), 0)
        self.assertTrue(any(ev == "nflb_heading_unsettled" and kw.get("observed") is False for ev, kw in n_spin.events))

    def test_delta1_cancelled_spin_inflight_succeeded_never_credits_observed(self):
        # (A) Real cancel() on a bound Spin goal, followed by an in-flight SUCCEEDED (status=4)
        # arriving while w = +0.60 rad/s -> MUST NEVER credit observed (no immediate append, no dwell)!
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.5), now_s=260.0)
        node.nflb_settled_arrival_enabled = True
        node.nflb_still_gated_dwell_enabled = True
        node._nflb_sweep_active = True
        node._pop_nflb_result = lambda f, h: None
        node.action_kind = "scan"
        node._goal_seq = 11
        res_fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))
        handle = SimpleNamespace(
            accepted=True,
            cancel_goal_async=Mock(),
            get_result_async=lambda: res_fut,
        )
        node.goal = handle
        node._active_goal_handle = handle
        node._active_res_future = res_fut
        node._on_odom(_make_odom(260.0, v=0.0, w=0.60))

        # Call real DemoAutopilot.cancel()
        node.cancel()
        handle.cancel_goal_async.assert_called_once()
        self.assertTrue(node.cancel_requested)

        # In-flight SUCCEEDED arrives while spinning at +0.60 rad/s -> MUST NOT append to observed!
        node.result(res_fut)
        self.assertEqual(len(node.observed), 0)
        self.assertIsNone(node._nflb_arrival_pending)

        # Even if cancel_requested were cleared before the cancelled handle's in-flight SUCCEEDED
        # arrived, handle/future/seq tracking MUST STILL reject crediting observed!
        node2 = _make_nflb_node(pose_now=(5.0, 4.0, 0.5), now_s=261.0)
        node2.nflb_settled_arrival_enabled = True
        node2._nflb_sweep_active = False
        node2._pop_nflb_result = lambda f, h: None
        node2.action_kind = "scan"
        node2._goal_seq = 12
        res_fut2 = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))
        handle2 = SimpleNamespace(accepted=True, cancel_goal_async=Mock())
        node2.goal = handle2
        node2._active_goal_handle = handle2
        node2._active_res_future = res_fut2
        node2._on_odom(_make_odom(261.0, v=0.0, w=0.60))
        node2.cancel()
        node2.cancel_requested = False  # simulate race where cancel_requested flag was reset
        node2.result(res_fut2)
        self.assertEqual(len(node2.observed), 0)
        self.assertIsNone(node2._nflb_arrival_pending)

        # (B) Uncancelled SUCCEEDED Spin (even with _nflb_sweep_active=False!) while w=+0.60 rad/s:
        # MUST NOT credit immediately; credits ONLY after >= 0.50 s continuous fresh stillness!
        node3 = _make_nflb_node(pose_now=(5.0, 4.0, 0.5), now_s=262.0)
        node3.nflb_settled_arrival_enabled = True
        node3.nflb_still_gated_dwell_enabled = True
        node3._nflb_sweep_active = False
        node3._pop_nflb_result = lambda f, h: None
        node3.action_kind = "scan"
        node3._goal_seq = 13
        res_fut3 = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))
        handle3 = SimpleNamespace(accepted=True, cancel_goal_async=Mock())
        node3.goal = handle3
        node3._active_goal_handle = handle3
        node3._active_res_future = res_fut3
        node3._on_odom(_make_odom(262.0, v=0.0, w=0.60))
        node3.result(res_fut3)
        self.assertEqual(len(node3.observed), 0)
        self.assertIsNotNone(node3._nflb_arrival_pending)
        # Continuous 0.50 s fresh stillness (262.05 .. 262.55) credits observed!
        for k in range(1, 12):
            tk = 262.0 + 0.05 * k
            node3._now_val = tk
            node3._on_odom(_make_odom(tk, v=0.0, w=0.02))
        self.assertIsNone(node3._nflb_arrival_pending)
        self.assertEqual(len(node3.observed), 1)

    def test_delta2_small_angle_sector_turn_uses_continuous_still_gate_and_2s_unobserved_cap(self):
        # (A) |delta| = 0.06 rad (< 0.07) while moving (w = 0.60): MUST NOT release after 0.50 s
        # elapsed timer; must route through _update_nflb_still_window and expire unobserved at 2.0 s!
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.goal = None
        node.nflb_settled_arrival_enabled = True
        node.nflb_still_gated_dwell_enabled = True
        node._nflb_sweep_active = True
        node._on_odom(_make_odom(250.0, v=0.0, w=0.60))
        node._sector_turn(0.06)
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertTrue(node._nflb_arrival_pending.get("small_angle"))
        self.assertEqual(len(node.observed), 0)

        # Advance 1.0 s while still moving -> still pending, NOT credited
        for k in range(1, 21):
            tk = 250.0 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.60))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertEqual(len(node.observed), 0)

        # At 2.0 s hard cap while still moving -> logs nflb_heading_unsettled(observed=False, small_angle=True), uncredited!
        node._now_val = 252.0
        node._on_odom(_make_odom(252.0, v=0.0, w=0.60))
        self.assertIsNone(node._nflb_arrival_pending)
        self.assertEqual(len(node.observed), 0)
        self.assertTrue(any(
            ev == "nflb_heading_unsettled" and kw.get("observed") is False and kw.get("small_angle") is True
            for ev, kw in node.events
        ))

        # (B) |delta| = 0.06 rad with continuous >= 0.50 s fresh stillness -> credits observed & releases!
        node2 = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=260.0)
        node2.goal = None
        node2.nflb_settled_arrival_enabled = True
        node2.nflb_still_gated_dwell_enabled = True
        node2._nflb_sweep_active = True
        node2._on_odom(_make_odom(260.0, v=0.0, w=0.01))
        node2._sector_turn(0.06)
        self.assertIsNotNone(node2._nflb_arrival_pending)
        for k in range(1, 11):
            tk = 260.0 + 0.05 * k
            node2._now_val = tk
            node2._on_odom(_make_odom(tk, v=0.0, w=0.01))
        self.assertIsNone(node2._nflb_arrival_pending)
        self.assertEqual(len(node2.observed), 1)
        self.assertAlmostEqual(node2.observe_until, 260.50, places=3)
        self.assertTrue(any(
            ev == "nflb_heading_dwell_done" and kw.get("observed") is True and kw.get("small_angle") is True
            for ev, kw in node2.events
        ))

    def test_probe4_c5_arrival_dwell_requires_continuous_050s_stillness_window(self):
        patch_p = _make_patch(5.0, 4.0, 0.0, 2.2, idx=1)
        pose = NflbPose(xy=(5.0, 4.0), yaw=0.0, tier=1, target_patches=(patch_p,), patch_count=1)
        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))

        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        node.nflb_settled_arrival_enabled = True
        node.nflb_still_gated_dwell_enabled = True
        node._nflb = NflbSweepPlanner(heading_set_cover_enabled=True)
        node._nflb.tour = [pose]
        node._pop_nflb_result = lambda f, h: pose
        node.create_timer = Mock(return_value=Mock())

        # Start still at t=250.00 -> 0.25 s continuous stillness (250.00 .. 250.25)
        node._on_odom(_make_odom(250.0, v=0.0, w=0.01))
        node.result(fut)
        for k in range(1, 6):
            tk = 250.0 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.01))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertAlmostEqual(node._nflb_arrival_pending["still_window_s"], 0.25, places=3)

        # ONE moving sample at t=250.30 MUST reset the continuous window to 0.0!
        node._now_val = 250.30
        node._on_odom(_make_odom(250.30, v=0.06, w=0.01))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertEqual(node._nflb_arrival_pending["still_window_s"], 0.0)

        # Next 0.25 s of stillness (250.35 .. 250.60): total non-contiguous still is 0.50 s and
        # elapsed is 0.60 s, BUT continuous stillness is only 0.25 s -> MUST NOT release!
        for k in range(1, 7):
            tk = 250.30 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.01))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertAlmostEqual(node._nflb_arrival_pending["still_window_s"], 0.25, places=3)
        self.assertEqual(len(node._nflb.visited_poses), 0)

        # A stale sample at t=250.65 MUST also reset the continuous window to 0.0!
        node._now_val = 250.65
        node._on_odom(_make_odom(249.0, v=0.0, w=0.0))
        self.assertIsNotNone(node._nflb_arrival_pending)
        self.assertEqual(node._nflb_arrival_pending["still_window_s"], 0.0)

        # Now feed a full CONTINUOUS 0.50 s fresh still window (250.70 .. 251.20) -> releases & credits!
        for k in range(0, 11):
            tk = 250.70 + 0.05 * k
            node._now_val = tk
            node._on_odom(_make_odom(tk, v=0.0, w=0.01))
        self.assertIsNone(node._nflb_arrival_pending)
        self.assertAlmostEqual(node.observe_until, 251.20, places=3)
        self.assertEqual(len(node._nflb.visited_poses), 1)

    def test_c5_skips_geodesic_field_when_path_m_provided(self):
        node = Autopilot.__new__(Autopilot)
        node.marker_reacquire = False
        node.adaptive = True
        node.map_msg = object()
        node.nav_timeout_min_s = 24.0
        node.nav_timeout_speed_mps = 0.18
        node.nav = object()
        node.get_clock = Mock()
        node.get_clock.return_value.now.return_value.to_msg.return_value = Time()
        node.event = Mock()
        node.send = Mock()
        node.grid_info = Mock(side_effect=AssertionError("geodesic_field path must NOT run when C5 ON + path_m set"))

        node.nflb_still_gated_dwell_enabled = True
        node.navigate((3.0, 4.0), 0.5, "coverage", path_m=3.6)
        node.grid_info.assert_not_called()
        node.send.assert_called_once()
        # timeout = clip(14 + 3.6/0.18, 24, 100) = 34.0
        self.assertAlmostEqual(node.send.call_args.args[3], 34.0, places=3)

        # When C5 still-gated dwell OFF, must still invoke legacy grid_info / geodesic_field path
        node.nflb_still_gated_dwell_enabled = False
        with self.assertRaises(AssertionError):
            node.navigate((3.0, 4.0), 0.5, "coverage", path_m=3.6)

    def test_c5_still_gated_050_dwell_requires_c2_and_fresh_stillness(self):
        patch_p = _make_patch(5.0, 4.0, 0.0, 2.2, idx=1)
        pose = NflbPose(xy=(5.0, 4.0), yaw=0.0, tier=1, target_patches=(patch_p,), patch_count=1)
        fut = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))

        # (1) C5 still-gated ON, C2 OFF -> MUST keep full 0.80 s arrival dwell!
        n_no_c2 = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        n_no_c2.nflb_settled_arrival_enabled = False
        n_no_c2.nflb_still_gated_dwell_enabled = True
        n_no_c2._nflb = NflbSweepPlanner(heading_set_cover_enabled=True)
        n_no_c2._pop_nflb_result = lambda f, h: pose
        n_no_c2.create_timer = Mock(return_value=Mock())
        n_no_c2._on_odom(_make_odom(250.0, v=0.0, w=0.0))
        n_no_c2.result(fut)
        self.assertAlmostEqual(n_no_c2.observe_until, 250.0 + max(DWELL_MIN, 0.50), places=3)
        self.assertIsNone(n_no_c2._nflb_arrival_pending)

        # (2) C2 ON + C5 still-gated ON + continuous 0.50 s fresh still odom -> releases at 0.50 s & credits!
        n_both = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        n_both.nflb_settled_arrival_enabled = True
        n_both.nflb_still_gated_dwell_enabled = True
        n_both._nflb = NflbSweepPlanner(heading_set_cover_enabled=True)
        n_both._nflb.tour = [pose]
        n_both._pop_nflb_result = lambda f, h: pose
        n_both.create_timer = Mock(return_value=Mock())
        n_both._on_odom(_make_odom(250.0, v=0.0, w=0.02))
        n_both.result(fut)
        for step_k in range(1, 11):
            t_k = 250.0 + 0.05 * step_k
            n_both._now_val = t_k
            n_both._on_odom(_make_odom(t_k, v=0.005, w=0.01))
        self.assertIsNone(n_both._nflb_arrival_pending)
        self.assertAlmostEqual(n_both.observe_until, 250.50, places=3)
        self.assertEqual(len(n_both._nflb.visited_poses), 1)

        # (3) C2 ON + C5 still-gated ON while moving (v=0.08 >= 0.03) -> never releases early; at 2.0 s hard cap
        # logs unobserved and does NOT credit visited_poses!
        n_mov = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.0)
        n_mov.nflb_settled_arrival_enabled = True
        n_mov.nflb_still_gated_dwell_enabled = True
        n_mov._nflb = NflbSweepPlanner(heading_set_cover_enabled=True)
        n_mov._nflb.tour = [pose]
        n_mov._pop_nflb_result = lambda f, h: pose
        n_mov.create_timer = Mock(return_value=Mock())
        n_mov._on_odom(_make_odom(250.0, v=0.08, w=0.01))
        n_mov.result(fut)
        for step_k in range(1, 21):  # up to t = 251.00 s
            t_k = 250.0 + 0.05 * step_k
            n_mov._now_val = t_k
            n_mov._on_odom(_make_odom(t_k, v=0.08, w=0.01))
        self.assertIsNotNone(n_mov._nflb_arrival_pending)
        self.assertEqual(len(n_mov._nflb.visited_poses), 0)
        # At 2.0 s hard cap -> releases WITHOUT crediting and logs nflb_arrival_unsettled(observed=False)
        n_mov._now_val = 252.0
        n_mov._on_odom(_make_odom(252.0, v=0.08, w=0.01))
        self.assertIsNone(n_mov._nflb_arrival_pending)
        self.assertEqual(len(n_mov._nflb.visited_poses), 0)
        self.assertTrue(any(ev == "nflb_arrival_unsettled" and kw.get("observed") is False for ev, kw in n_mov.events))

    def test_c5_precompute_cache_and_invalidation_plus_oneshot_timer(self):
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.10)
        node.goal = None
        node.observe_until = 250.50
        node.nflb_still_gated_dwell_enabled = True
        node.nflb_precompute_next_enabled = True
        node._nflb = NflbSweepPlanner()
        cached_pose = NflbPose(xy=(6.5, 4.0), yaw=0.2, tier=1, target_patches=(_make_patch(6.5, 4.0, 0.0, 2.0),), patch_count=1, path_m=1.5)
        node._nflb_pick_pose = Mock(return_value=cached_pose)

        # Pre-compute during dwell caches pose (dormant path enabled explicitly)
        got = node._nflb_precompute_next()
        self.assertIs(got, cached_pose)
        self.assertEqual(node._nflb_pick_pose.call_count, 1)

        # Consuming at dwell expiry with unchanged state passes live validation & hits cache
        hit = node._consume_nflb_precomputed(np.array([5.02, 4.01]), 250.50)
        self.assertIs(hit, cached_pose)

        # Map update invalidates cache
        node._nflb_precompute_next()
        node.map_version += 1
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50))

        # Expiring temp block invalidates cache
        node._temp_goal_blocks = [(6.5, 4.0, 250.30, 0.8)]
        node._nflb_precompute_next()
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50))

        # One-shot dwell-expiry timer invokes tick() once and cancels itself (controlled by nflb_still_gated_dwell_enabled)
        node.nflb_precompute_next_enabled = False
        tmr = Mock()
        node.create_timer = Mock(return_value=tmr)
        node.destroy_timer = Mock()
        node.tick = Mock()
        self.assertTrue(node._schedule_nflb_dwell_dispatch(0.40))
        cb = node.create_timer.call_args.args[1]
        node._now_val = 250.50
        cb()
        tmr.cancel.assert_called_once()
        node.tick.assert_called_once()

    def test_probe6_c5_cache_revalidates_bump_walls_temp_clearance_and_reachability(self):
        # Verify dormant precompute cached goal is REJECTED and recomputed when live BumpWalls,
        # temp blocks, clearance, or reachability reject it — even when map_version does NOT change!
        node = _make_nflb_node(pose_now=(5.0, 4.0, 0.0), now_s=250.10)
        node.goal = None
        node.observe_until = 250.50
        node.nflb_precompute_next_enabled = True
        node._nflb = NflbSweepPlanner()
        pose_a = NflbPose(xy=(6.5, 4.0), yaw=0.0, tier=1, target_patches=(_make_patch(6.5, 4.0, 0.0, 1.5),), patch_count=1, path_m=1.5)
        pose_b = NflbPose(xy=(3.5, 4.0), yaw=math.pi, tier=1, target_patches=(_make_patch(3.5, 4.0, 180.0, 1.5),), patch_count=1, path_m=1.5)

        # (1) Live BumpWalls barrier added between robot (5.0, 4.0) and cached pose_a (6.5, 4.0)
        bw = BumpWalls()
        node.bump_walls = bw
        node._nflb_pick_pose = Mock(return_value=pose_a)
        self.assertIs(node._nflb_precompute_next(), pose_a)
        bw.add((5.8, 3.4), 0.0)
        bw.add((5.8, 4.6), 0.0)
        self.assertTrue(bool(bw.walls))
        self.assertTrue(bool(bw.beyond(np.array([[6.5, 4.0]]))[0]))
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50))

        # Even if a BumpWalls object already existed at precompute and its live predicate later rejects pose_a
        # with an identical signature (e.g. dynamic predicate), live _allowed re-validation MUST still reject it!
        node.bump_walls = SimpleNamespace(walls=[("static",)], beyond=lambda pts: np.zeros(len(pts), dtype=bool))
        self.assertIs(node._nflb_precompute_next(), pose_a)
        node.bump_walls.beyond = lambda pts: np.ones(len(pts), dtype=bool)
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50))

        # (2) Live temp block rejects cached pose_a
        node.bump_walls = None
        self.assertIs(node._nflb_precompute_next(), pose_a)
        node._temp_blocked = lambda xy, t: math.hypot(xy[0] - 6.5, xy[1] - 4.0) < 0.5
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50))
        node._temp_blocked = lambda xy, t: False

        # (3) Live clearance drop at pose_a (obstacle cell 0.15 m from (6.5, 4.0)) rejects cached pose_a
        grid_base, res, origin = _make_open_room()
        node.grid_info = lambda: (grid_base, res, origin)
        self.assertIs(node._nflb_precompute_next(), pose_a)
        grid_tight = grid_base.copy()
        grid_tight[80, 133] = 100  # x=6.65, y=4.00 -> 0.15 m clearance < 0.34 m!
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50, grid=grid_tight, res=res, origin=origin))

        # (4) Live reachability cut (vertical wall at x=5.75 separating robot 5.0 from pose_a 6.5) rejects cached pose_a
        self.assertIs(node._nflb_precompute_next(), pose_a)
        grid_cut = grid_base.copy()
        grid_cut[:, 115] = 100  # seals room at x=5.75
        self.assertIsNone(node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50, grid=grid_cut, res=res, origin=origin))

        # (5) End-to-end fallback: when cached pose_a fails BumpWalls, caller recomputes normally -> pose_b!
        node.bump_walls = BumpWalls()
        node._nflb_pick_pose = Mock(side_effect=[pose_a, pose_b])
        self.assertIs(node._nflb_precompute_next(), pose_a)
        node.bump_walls.add((5.8, 3.4), 0.0)
        node.bump_walls.add((5.8, 4.6), 0.0)
        got_c = node._consume_nflb_precomputed(np.array([5.0, 4.0]), 250.50, grid=grid_base, res=res, origin=origin)
        if got_c is None:
            got_c = node._nflb_pick_pose(grid_base, res, origin, np.array([5.0, 4.0]))
        self.assertIs(got_c, pose_b)

    def test_delta4_c5_split_precompute_off_in_arm_and_dormant_budget_29735_vs_30115_rejects(self):
        # (A) Arm check (v11a.12.5): both C5 precompute and C5 still-gated dwell OFF in arm
        arm = _load_combo_arm()
        self.assertIsNotNone(arm)
        self.assertFalse(arm["overrides"]["nflb_precompute_next_enabled"])
        self.assertFalse(arm["overrides"]["nflb_still_gated_dwell_enabled"])

        # With precompute OFF (arm config), precompute & consume are completely dormant (return None)
        node_off = _make_nflb_node(pose_now=(1.5, 4.0, 0.0), now_s=559.0)
        node_off.goal = None
        node_off.observe_until = 560.5
        node_off.nflb_still_gated_dwell_enabled = True
        node_off.nflb_precompute_next_enabled = False
        node_off._nflb = NflbSweepPlanner(budget_aware=True, stop_fixed_s=10.0, travel_s_per_m=3.5, budget_reserve_s=10.0)
        node_off._nflb_pick_pose = Mock(side_effect=AssertionError("precompute must not run when nflb_precompute_next_enabled=False"))
        self.assertIsNone(node_off._nflb_precompute_next())

        # (B) Verifier's exact 29.735 s net vs 30.115 s cached leg vs 23.867 s feasible alternative on dormant path!
        # Room width 10.0 m: robot at (1.5, 4.0).
        # - pose_far at (7.247, 4.0): dist = 5.747 m -> leg cost = 10.0 + 3.5 * 5.747 = 30.1145 s (affordable at t=559.0 where net=31.0 s)
        # - pose_alt at (5.462, 4.0): dist = 3.962 m -> leg cost = 10.0 + 3.5 * 3.962 = 23.8670 s (feasible at t=560.265 where net=29.735 s!)
        grid, res, origin = _make_open_room(width_m=10.0, height_m=8.0, res=0.05)
        node = _make_nflb_node(pose_now=(1.5, 4.0, 0.0), now_s=559.0)
        node.started = 0.0
        node.limit = 600.0
        node.goal = None
        node.observe_until = 560.5
        node.nflb_precompute_next_enabled = True
        node.nflb_still_gated_dwell_enabled = True
        node.grid_info = lambda: (grid, res, origin)
        mgr = NflbSweepPlanner(
            budget_aware=True,
            stop_fixed_s=10.0,
            travel_s_per_m=3.5,
            budget_reserve_s=10.0,
            tour_commit_enabled=True,
            t1_strict_stage3=True,
            heading_set_cover_enabled=True,
        )
        pose_far = NflbPose(
            xy=(7.247, 4.0), yaw=0.0, tier=1,
            target_patches=(_make_patch(7.247, 4.0, 0.0, 1.5, idx=10),),
            patch_count=1, path_m=5.747, is_tail=False,
        )
        pose_alt = NflbPose(
            xy=(5.462, 4.0), yaw=0.0, tier=1,
            target_patches=(_make_patch(5.462, 4.0, 0.0, 1.5, idx=11),),
            patch_count=1, path_m=3.962, is_tail=False,
        )
        mgr.tour = [pose_far, pose_alt]
        mgr.last_head_cost_s = 30.115
        mgr.last_best_effort = False
        node._nflb = mgr
        # At t=559.0 (rem=41.0 s, net=31.0 s >= 30.115 s): precompute caches pose_far
        node._nflb_pick_pose = Mock(return_value=pose_far)
        self.assertIs(node._nflb_precompute_next(), pose_far)

        # At t=560.265 (rem=39.735 s, net=29.735 s < 30.115 s): cached 30.115 s pose_far MUST be REJECTED!
        node._now_val = 560.265
        hit = node._consume_nflb_precomputed(np.array([1.5, 4.0]), 560.265, grid=grid, res=res, origin=origin)
        self.assertIsNone(hit, "Dormant C5 cache MUST reject 30.115 s cached leg when live net budget is 29.735 s")

        # Ordinary next_pose at t=560.265 (rem=39.735 s, net=29.735 s) selects the feasible 23.867 s pose_alt!
        mgr.plan_tour = Mock(return_value=[pose_far, pose_alt])
        picked = mgr.next_pose(
            grid, res, origin, (1.5, 4.0),
            scene_grid=grid, reach_clearance=0.28,
            camera_k=CAM_K_720P, width_px=DEFAULT_WIDTH_PX, height_px=DEFAULT_HEIGHT_PX,
            now_s=560.265, remaining_time_s=39.735,
        )
        self.assertIsNotNone(picked)
        self.assertAlmostEqual(picked.xy[0], pose_alt.xy[0], places=2)
        self.assertFalse(mgr.last_best_effort)

        # (C) Dormant cache also fails closed on lower-tier / verify / tail / best-effort cached poses!
        node._now_val = 250.10
        node.observe_until = 250.50
        for bad_pose, be_flag in [
            (NflbPose(xy=(5.462, 4.0), yaw=0.0, tier=2, target_patches=pose_alt.target_patches, patch_count=1, path_m=3.962), False),
            (NflbPose(xy=(5.462, 4.0), yaw=0.0, tier=1, is_verify=True, target_patches=pose_alt.target_patches, patch_count=1, path_m=3.962), False),
            (NflbPose(xy=(5.462, 4.0), yaw=0.0, tier=1, is_tail=True, target_patches=pose_alt.target_patches, patch_count=1, path_m=3.962), False),
            (pose_alt, True),
        ]:
            mgr.tour = [bad_pose]
            mgr.last_best_effort = be_flag
            mgr.last_head_cost_s = 23.867
            node._nflb_pick_pose = Mock(return_value=bad_pose)
            node._nflb_precompute_next()
            self.assertIsNone(node._consume_nflb_precomputed(np.array([1.5, 4.0]), 250.40, grid=grid, res=res, origin=origin))

    def test_live_ros2_defaults_off_and_arm_overrides_on(self):
        arm = _load_combo_arm()
        self.assertIsNotNone(arm)
        if rclpy.ok():
            rclpy.shutdown()
        node_def = None
        node_arm = None
        try:
            with tempfile.TemporaryDirectory() as td:
                def_yaml = Path(td) / "def_params.yaml"
                def_yaml.write_text(
                    yaml.safe_dump({"/**": {"ros__parameters": {"output_dir": td, "autostart": False}}}),
                    encoding="utf-8",
                )
                rclpy.init(args=["--ros-args", "--params-file", str(def_yaml)])
                node_def = DemoAutopilot()
                self.assertFalse(node_def.nflb_goal_checker_enabled)
                self.assertEqual(node_def.nflb_tree, "")
                self.assertFalse(node_def.nflb_settled_arrival_enabled)
                self.assertFalse(node_def.nflb_yaw_departure_opt_enabled)
                self.assertFalse(node_def.nflb_fast_scan_turn_enabled)
                self.assertFalse(node_def.nflb_still_gated_dwell_enabled)
                self.assertFalse(node_def.nflb_precompute_next_enabled)
                node_def.destroy_node()
                node_def = None
                rclpy.shutdown()

                out_arm = Path(td) / "arm_run"
                out_arm.mkdir()
                (out_arm / "run_args.json").write_text("{}", encoding="utf-8")
                params = {
                    "output_dir": str(out_arm),
                    "autostart": False,
                    "travel_speed": 0.306,
                    "max_angular": float(arm["max_w"]),
                    "scan_angular": float(arm["scan_w"]),
                    **arm["overrides"],
                }
                arm_yaml = Path(td) / "arm_params.yaml"
                arm_yaml.write_text(
                    yaml.safe_dump({"/**": {"ros__parameters": params}}),
                    encoding="utf-8",
                )
                with patch.dict(os.environ, {k: str(v) for k, v in arm["extra_env"].items()}, clear=False):
                    rclpy.init(args=["--ros-args", "--params-file", str(arm_yaml)])
                    node_arm = DemoAutopilot()
                    self.assertTrue(node_arm.nflb_goal_checker_enabled)
                    self.assertFalse(node_arm.nflb_settled_arrival_enabled)
                    self.assertTrue(node_arm.nflb_yaw_departure_opt_enabled)
                    self.assertFalse(node_arm.nflb_fast_scan_turn_enabled)
                    self.assertFalse(node_arm.nflb_still_gated_dwell_enabled)
                    self.assertFalse(node_arm.nflb_precompute_next_enabled)
                    self.assertTrue(node_arm._nflb.yaw_departure_opt_enabled)
                    self.assertAlmostEqual(node_arm.max_w, 0.73, places=4)
                    self.assertAlmostEqual(node_arm.scan_w, 0.53, places=4)
                    self.assertAlmostEqual(node_arm.scan_dwell, 0.50, places=4)
                    logged = json.loads((out_arm / "run_args.json").read_text(encoding="utf-8"))
                    self.assertTrue(logged["nflb_goal_checker_enabled"])
                    self.assertFalse(logged["nflb_settled_arrival_enabled"])
                    self.assertTrue(logged["nflb_yaw_departure_opt_enabled"])
                    self.assertFalse(logged["nflb_fast_scan_turn_enabled"])
                    self.assertFalse(logged["nflb_still_gated_dwell_enabled"])
                    self.assertFalse(logged["nflb_precompute_next_enabled"])
                    self.assertFalse(logged["nav2_c6_rpp_smac_trim"])
        finally:
            if node_def is not None:
                node_def.destroy_node()
            if node_arm is not None:
                node_arm.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == "__main__":
    unittest.main()
