"""Tests for opt-in continuous-motion, adaptive-velocity, and Gaussian revisit features."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from builtin_interfaces.msg import Time

from demo_autopilot import DemoAutopilot
from make_params import GOAL_XY_TOLERANCE, nav_params, prepare_transit
from visit_memory import VisitMemory


class ContinuousMotionTests(unittest.TestCase):
    def test_nav_params_adaptive_velocity_opt_in(self):
        base = nav_params(0.306, 0.40)
        base_rpp = base["controller_server"]["ros__parameters"]["FollowPath"]
        self.assertEqual(base["controller_server"]["ros__parameters"]["failure_tolerance"], 0.5)
        self.assertFalse(base_rpp.get("use_cost_regulated_linear_velocity_scaling", False))
        self.assertEqual(base_rpp.get("approach_velocity_scaling_dist"), 0.6)

        adapt_default = nav_params(0.306, 0.40, cost_scaling=10.0, adaptive_velocity=True)
        self.assertAlmostEqual(
            adapt_default["controller_server"]["ros__parameters"]["FollowPath"]["rotate_to_heading_min_angle"],
            0.35,
        )

        adapt = nav_params(0.306, 0.40, cost_scaling=10.0, adaptive_velocity=True, rotate_min_angle=0.95)
        adapt_rpp = adapt["controller_server"]["ros__parameters"]["FollowPath"]
        adapt_smooth = adapt["velocity_smoother"]["ros__parameters"]
        self.assertTrue(adapt_rpp["use_cost_regulated_linear_velocity_scaling"])
        self.assertEqual(adapt_rpp["min_lookahead_dist"], 0.42)
        self.assertEqual(adapt_rpp["lookahead_dist"], 0.55)
        self.assertEqual(adapt_rpp["max_lookahead_dist"], 0.80)
        self.assertEqual(adapt_rpp["approach_velocity_scaling_dist"], 0.30)
        self.assertEqual(adapt_rpp["regulated_linear_scaling_min_radius"], 0.55)
        self.assertEqual(adapt_rpp["cost_scaling_dist"], 0.28)
        self.assertEqual(adapt_rpp["cost_scaling_gain"], 0.85)
        self.assertAlmostEqual(adapt_rpp["rotate_to_heading_min_angle"], 0.95)
        self.assertEqual(adapt_rpp["inflation_cost_scaling_factor"], 10.0)
        self.assertGreaterEqual(adapt_rpp["min_approach_linear_velocity"], 0.14)
        self.assertEqual(adapt_smooth["max_accel"][0], 0.65)
        self.assertEqual(adapt_smooth["max_decel"][0], -0.95)

        with self.assertRaises(ValueError):
            nav_params(0.306, 0.40, adaptive_velocity="yes")
        with self.assertRaises(ValueError):
            nav_params(0.306, 0.40, adaptive_velocity=True, rotate_min_angle=2.0)

    def test_prepare_transit_xy_tolerance_opt_in(self):
        baseline = Path(__file__).with_name("navigate_no_backup.xml")
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            nav_yaml = run / "nav2_demo.yaml"
            nav_yaml.write_text(yaml.safe_dump(nav_params(0.306, 0.40, inflation_radius=0.21)))

            def_path, _ = prepare_transit(run, nav_yaml, baseline)
            def_cfg = yaml.safe_load(Path(def_path).read_text())["controller_server"]["ros__parameters"]
            self.assertEqual(def_cfg["transit_goal_checker"]["xy_goal_tolerance"], GOAL_XY_TOLERANCE)

            # Baseline min_lookahead_dist=0.30 rejects tolerance > 0.18.
            with self.assertRaises(ValueError):
                prepare_transit(run, nav_yaml, baseline, transit_xy_tolerance=0.25)

            adapt_yaml = run / "nav2_adapt.yaml"
            adapt_yaml.write_text(
                yaml.safe_dump(nav_params(0.306, 0.40, inflation_radius=0.21, adaptive_velocity=True))
            )
            tol_path, transit_xml = prepare_transit(run, adapt_yaml, baseline, transit_xy_tolerance=0.25)
            tol_cfg = yaml.safe_load(Path(tol_path).read_text())["controller_server"]["ros__parameters"]
            self.assertEqual(tol_cfg["transit_goal_checker"]["xy_goal_tolerance"], 0.25)
            self.assertFalse(tol_cfg["transit_goal_checker"]["stateful"])
            self.assertEqual(tol_cfg["transit_goal_checker"]["yaw_goal_tolerance"], 3.15)
            follow, = ET.parse(transit_xml).findall(".//FollowPath")
            self.assertEqual(follow.get("goal_checker_id"), "transit_goal_checker")

            with self.assertRaises(ValueError):
                prepare_transit(run, adapt_yaml, baseline, transit_xy_tolerance=0.32)

    def test_visit_memory_gaussian_and_confirmed_repel(self):
        plain = VisitMemory()
        plain.add((1.0, 1.0))
        pts = np.array([[1.0, 1.0], [5.0, 5.0]])
        np.testing.assert_allclose(plain.weights(pts), [0.5, 1.0])

        gauss = VisitMemory(gaussian_radius=2.5, confirmed_repel_radius=2.5, confirmed_repel_weight=0.35)
        gauss.add((1.0, 1.0))
        gauss.set_confirmed([(5.0, 5.0)])
        w = gauss.weights(np.array([[1.0, 1.0], [3.0, 1.0], [5.0, 5.0], [10.0, 10.0]]))
        self.assertAlmostEqual(w[0], 0.45, places=2)
        self.assertGreater(w[1], w[0])
        self.assertLess(w[1], 1.0)
        self.assertAlmostEqual(w[2], 0.65, places=2)
        self.assertAlmostEqual(w[3], 1.0, places=4)

    def _make_stub_autopilot(self, mode):
        n = DemoAutopilot.__new__(DemoAutopilot)
        n._idle_pairs, n.plan, n.sweep_queue = [], {}, []
        n._strike_at = n.perimeter_choice = n.surface_route = n.pull_choice = None
        n.furniture_choice = n.local_choice = n.global_choice = n.map_msg = None
        n.fast_escape = n.face_coverage = n.face_views = n.adaptive = n.marker_reacquire = False
        n.weave, n.scan_policy, n.near_sector, n.arrival_enabled = True, "sector", Mock(), True
        n.drive_by_mode = mode
        n.drive_by_scan_min_rays = 14
        n._pose = lambda: (0.0, 0.0, 0.0)
        n._novel = Mock(return_value=np.array([0.0, 0.1]))
        n._arrival_turn = Mock()
        n.scan_half_fov = lambda: math.radians(32.0)
        n.now, n.event, n._publish_plan, n.send = Mock(return_value=10.0), Mock(), Mock(), Mock()
        n.get_clock = Mock()
        n.get_clock.return_value.now.return_value.to_msg.return_value = Time()
        n.frontier_streak, n.nav = 0, object()
        n.transit_tree = "navigate_transit.xml"
        n.need_scan = True
        n.force_scan = False
        return n

    def test_drive_by_navigate_and_arrival_policies(self):
        n = self._make_stub_autopilot("pure")
        n.tiers = SimpleNamespace(consume=lambda xy: False)
        n.navigate((1.5, 0.0), 0.2, "coverage")
        self.assertEqual(n.send.call_args.args[1].behavior_tree, "navigate_transit.xml")
        n.near_sector.choose.assert_not_called()

        n._handle_drive_by_arrival("coverage")
        self.assertFalse(n.need_scan)
        n._arrival_turn.assert_not_called()

        na = self._make_stub_autopilot("adaptive")
        na.map_msg = object()
        na.grid_info = lambda: (None, 0.05, (0.0, 0.0, 0.0))
        na._handle_drive_by_arrival("explore")
        self.assertFalse(na.need_scan)
        na._arrival_turn.assert_not_called()

        na.need_scan = True
        na._novel.return_value = np.zeros(20)
        na._handle_drive_by_arrival("coverage")
        self.assertFalse(na.need_scan)
        na._arrival_turn.assert_not_called()

        na.need_scan = True
        na._novel.return_value = np.full(20, math.pi)
        na._handle_drive_by_arrival("coverage")
        self.assertTrue(na.need_scan)
        na._arrival_turn.assert_called_once()

    def test_adaptive_speed_limit_modulation(self):
        n = DemoAutopilot.__new__(DemoAutopilot)
        published = []
        n._speed_limit_pub = SimpleNamespace(publish=lambda m: published.append((m.percentage, m.speed_limit)))
        n._speed_limit_cls = lambda: SimpleNamespace(
            header=SimpleNamespace(stamp=None, frame_id=""), percentage=False, speed_limit=0.0
        )
        n.get_clock = Mock()
        n.get_clock.return_value.now.return_value.to_msg.return_value = Time()
        n.started, n.finished, n.action_kind = 0.0, False, "explore"
        n.pulls = SimpleNamespace(active=None)
        n.tracks = {}
        n.guard_radial = 1.0
        n._guard_at = 1e12

        n._update_speed_limit(10.0)
        self.assertEqual(published[-1], (True, 0.0))

        # Active visual cue triggers deceleration to 65%.
        n.tracks = {7: dict(confirmed=False, stamps=[9.5])}
        n._update_speed_limit(10.0)
        self.assertEqual(published[-1], (True, 65.0))

        # Confirmed track in open space restores uncapped cruise speed (0.0).
        n.tracks[7]["confirmed"] = True
        n._update_speed_limit(10.2)
        self.assertEqual(published[-1], (True, 0.0))

        # Default clutter threshold (0.0) ignores guard_radial and stays uncapped cruise (0.0).
        n.guard_radial = 0.35
        n._update_speed_limit(10.3)
        self.assertEqual(published[-1], (True, 0.0))

        # When adaptive_speed_limit_clutter_m is set (0.40), tight obstacle (< 0.40 m) drops to 65%.
        n.adaptive_speed_limit_clutter_m = 0.40
        n._update_speed_limit(10.4)
        self.assertEqual(published[-1], (True, 65.0))
        n.guard_radial = 0.42
        n._update_speed_limit(10.6)
        self.assertEqual(published[-1], (True, 0.0))

    def test_pure_mode_preserves_initial_bootstrap_scan(self):
        n = DemoAutopilot.__new__(DemoAutopilot)
        n.spin = object()
        n.nav = object()
        n._defer_blocked_scan = lambda: False
        n.perimeter_initial = False
        n.scan_policy = "sector"
        n.sweep_initial = True
        n.force_scan = False
        n.drive_by_mode = "pure"
        n.scan_mode = "continuous"
        n.scan_w = 0.30
        n.plan = {}
        n._publish_plan = Mock()
        n.optical_alignment = None

        parent = DemoAutopilot.__mro__[1]
        with patch.object(parent, "send") as super_send:
            g_init = SimpleNamespace(target_yaw=2 * math.pi, time_allowance=SimpleNamespace(sec=8))
            n.send(n.spin, g_init, "scan")
            self.assertAlmostEqual(g_init.target_yaw, 2 * math.pi)
            self.assertFalse(n.sweep_initial)
            super_send.assert_called_once()

            n.scan_policy = "full"
            g_later = SimpleNamespace(target_yaw=-2 * math.pi, time_allowance=SimpleNamespace(sec=8))
            n.send(n.spin, g_later, "scan")
            self.assertAlmostEqual(g_later.target_yaw, -math.pi / 2)

    def test_drive_by_explore_scan_scans_only_with_novel_rays(self):
        na = self._make_stub_autopilot("adaptive")
        na.drive_by_explore_scan = True
        na.drive_by_scan_min_rays = 12
        na.map_msg = object()
        na.grid_info = lambda: (None, 0.05, (0.0, 0.0, 0.0))

        na._novel.return_value = np.full(11, math.pi)
        na._handle_drive_by_arrival("explore")
        self.assertFalse(na.need_scan)
        na._arrival_turn.assert_not_called()

        na.need_scan = True
        na._novel.return_value = np.full(12, math.pi)
        na._handle_drive_by_arrival("explore")
        self.assertTrue(na.need_scan)
        na._arrival_turn.assert_called_once()


if __name__ == "__main__":
    unittest.main()
