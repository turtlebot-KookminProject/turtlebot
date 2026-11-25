"""Field profile regressions using real ROS goal messages without a running robot."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from builtin_interfaces.msg import Time
from nav_msgs.msg import OccupancyGrid

from demo_autopilot import DemoAutopilot
from make_params import nav_params, prepare_transit
from optical_alignment import prepare_controller


class ClutterTests(unittest.TestCase):
    def test_transit_and_inspection_checkers(self):
        baseline = Path(__file__).with_name('navigate_no_backup.xml')
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            base = run / 'nav2_demo.yaml'
            base.write_text(yaml.safe_dump(nav_params(.30, .7, inflation_radius=.21)))
            optical = prepare_controller(run, base, baseline)
            final, transit = prepare_transit(run, optical, baseline)
            config = yaml.safe_load(Path(final).read_text())['controller_server']['ros__parameters']
            self.assertEqual(set(config['goal_checker_plugins']), {'general_goal_checker', 'transit_goal_checker'})
            for tree, controller, checker, yaw in [
                (baseline, 'FollowPath', 'general_goal_checker', .15),
                (run / 'optical_structure.xml', 'OpticalAlignment', 'general_goal_checker', .15),
                (transit, 'FollowPath', 'transit_goal_checker', 3.15),
            ]:
                follow, = ET.parse(tree).findall('.//FollowPath')
                self.assertEqual((follow.get('controller_id'), follow.get('goal_checker_id')), (controller, checker))
                self.assertIn(controller, config['controller_plugins'])
                self.assertEqual(config[checker]['xy_goal_tolerance'], .12)
                self.assertEqual(config[checker]['yaw_goal_tolerance'], yaw)

    def test_plain_frontier_and_scan_reposition_select_transit(self):
        n = DemoAutopilot.__new__(DemoAutopilot)
        n._idle_pairs, n.plan, n.sweep_queue = [], {}, []
        n._strike_at = n.perimeter_choice = n.surface_route = n.pull_choice = None
        n.furniture_choice = n.local_choice = n.global_choice = n.map_msg = None
        n.fast_escape = n.face_coverage = n.face_views = n.adaptive = n.marker_reacquire = False
        n._pose = lambda: (0., 0., 0.)
        n.now, n.event, n._publish_plan, n.send = Mock(), Mock(), Mock(), Mock()
        n.get_clock = Mock()
        n.get_clock.return_value.now.return_value.to_msg.return_value = Time()
        n.frontier_streak, n.nav = 0, object()
        n.transit_tree = 'navigate_transit.xml'
        for kind, preserve, checked, position_only, expected in [
            ('explore', False, False, False, n.transit_tree), ('explore', True, False, False, ''),
            ('explore', False, True, False, ''), ('coverage', False, False, False, ''),
            ('coverage', True, False, False, ''), ('coverage', False, False, True, n.transit_tree),
        ]:
            with self.subTest(kind=kind, preserve=preserve, checked=checked, position_only=position_only):
                n.tiers = SimpleNamespace(consume=lambda xy: checked)
                n.navigate((1., 2.), .4, kind, preserve_viewpoint=preserve, position_only=position_only)
                goal = n.send.call_args.args[1]
                self.assertEqual(goal.behavior_tree, expected)
                self.assertEqual(goal.pose.pose.position.x, 1.)

    def test_reposition_can_retry_after_stale_grid_and_choose_another_spot(self):
        n = DemoAutopilot.__new__(DemoAutopilot)
        here = np.array([1.5, 1.5])
        grid = np.zeros((60, 60), np.int8)
        n.grid_info = lambda: (grid, .05, (0., 0., 0.))
        n._pose = lambda: (*here, 0.)
        n.now = lambda: 100.
        n.map_msg = object()
        n.tf = None
        n.scan_clearance = n.virtual_clearance = n.reposition_turn_radius = 0.
        n._goal_mask = lambda pts, *args, **kwargs: np.ones(len(pts), dtype=bool)
        n._clearance_at = lambda pts, *args: np.ones(len(pts))
        n.visits, n.transit_tree = object(), "navigate_transit.xml"
        n.repos_from, n.visited, n.scan_repositions = [], [], 0
        n.event, n.navigate = Mock(), Mock()
        original, _ = n._reposition_spot(here, *n.grid_info())
        n.reposition_turn_radius = .175
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.info.width = msg.info.height = 60
        msg.info.resolution, msg.info.origin.orientation.w = .05, 1.
        n.local_costmap = msg
        local = grid.copy()
        row, col = np.floor(original[::-1] / .05).astype(int)
        local[row, col] = 100
        msg.data = local.ravel().tolist()
        n._scan_reposition()
        n.navigate.assert_not_called()
        self.assertEqual(n.repos_from, [])
        msg.header.stamp.sec = 100
        n._scan_reposition()
        self.assertTrue(n.navigate.call_args.kwargs["position_only"])
        candidate = n.navigate.call_args.args[0]
        self.assertGreater(np.linalg.norm(original - candidate), .30)
        self.assertEqual(n.scan_repositions, 1)
        n._scan_reposition()
        n.navigate.assert_called_once()
