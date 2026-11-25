"""Reproduce result callbacks from the abort and marker stops on Nov 25."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import Spin
from demo_autopilot import DemoAutopilot
from marker_pulls import PullLedger


class FieldStops(unittest.TestCase):
    def setUp(self):
        n = self.node = DemoAutopilot.__new__(DemoAutopilot)
        n.now = Mock(return_value=100.)
        n.event = Mock()
        n._pose = lambda: (1., 1., 0.)
        n._robot_offline = lambda: False
        n.visits = object()
        n.finished = n.cancel_requested = n.perimeter_scan = n.prog_cancelled = False
        n.face_goal = n.force_scan = n.marker_reacquire = False
        n._structure_action = n.goal_xy = n.goal_start_xy = n.rec = n.perimeter_goal = None
        n.furniture_goal = n.batch = None
        n.action_start, n.action_timeout, n.observe_until = 90., 45., 0.
        n.need_scan = True
        n.sweep_queue = []
        n.pulls = PullLedger()
        n.scan_dwell = .8
        n.tf = None
        n.reposition_turn_radius = .175
        n.tracks = {7: {'confirmed': False}, 5: {'confirmed': False}}
        grid = n.local_costmap = OccupancyGrid()
        grid.header.frame_id, grid.header.stamp.sec = 'map', 100
        grid.info.width = grid.info.height = 40
        grid.info.resolution, grid.info.origin.orientation.w = .05, 1.
        grid.data = [0] * 1600

    def result(self, kind, status, code=0):
        self.node.action_kind = kind
        f = Mock()
        f.result.return_value = SimpleNamespace(status=status, result=Spin.Result(error_code=code))
        self.node.result(f)

    def test_blocked_failed_travel_replans_but_open_or_stale_grid_can_scan(self):
        n = self.node
        self.result('explore', 6)
        self.assertTrue(n.need_scan)
        n.local_costmap.data[20 * 40 + 20] = 100
        self.result('explore', 6)
        self.assertFalse(n.need_scan)
        n.local_costmap.header.stamp.sec = 95
        self.result('explore', 6)
        self.assertTrue(n.need_scan)
        n.force_scan = True
        n.local_costmap.header.stamp.sec = 100
        self.result('explore', 6)
        self.assertTrue(n.need_scan)

    def test_only_collision_from_optional_turn_defers_scan(self):
        self.result('arrival_face', 6, Spin.Result.TIMEOUT)
        self.assertTrue(self.node.need_scan)
        self.result('arrival_face', 6, Spin.Result.COLLISION_AHEAD)
        self.assertFalse(self.node.need_scan)
        self.node.force_scan = self.node.need_scan = True
        self.result('arrival_face', 6, Spin.Result.COLLISION_AHEAD)
        self.assertTrue(self.node.need_scan)

    def test_confirmation_on_arrival_and_during_hold(self):
        n = self.node
        n._inspection_id = 7
        self.result('approach', 4)
        self.assertEqual(n.observe_until, 102.)
        n.tracks[5]['confirmed'] = True
        n.now.return_value = 100.5
        n._release_confirmed_inspection()
        self.assertTrue(n.force_scan)
        self.assertEqual(n.observe_until, 102.)
        n.tracks[7]['confirmed'] = True
        n._release_confirmed_inspection()
        self.assertEqual(n.observe_until, 100.5)
        self.assertFalse(n.need_scan)
        n._inspection_id = 7
        self.result('approach', 4)
        self.assertEqual(n.observe_until, 100.5)

    def test_preserve_other_hold_forced_scan_or_unconfirmed_target(self):
        n = self.node
        n._inspection_id, n.force_scan = 7, True
        self.result('approach', 4)
        n.tracks[7]['confirmed'] = True
        n._release_confirmed_inspection()
        self.assertTrue(n.force_scan)
        n._inspection_id, n.observe_until = 7, 105.
        self.result('approach', 4)
        self.assertEqual(n.observe_until, 105.)
        n.tracks[7]['confirmed'] = False
        n._inspection_id, n.observe_until = 7, 0.
        self.result('approach', 4)
        n.now.return_value = 103.
        n._release_confirmed_inspection()
        self.assertTrue(n.need_scan)
        self.assertTrue(n.force_scan)

    def test_confirmation_at_deadline_releases_only_the_inspection_scan(self):
        n = self.node
        n._inspection_id = 7
        self.result('approach', 4)
        n.now.return_value = 102.
        n.tracks[7]['confirmed'] = True
        n._release_confirmed_inspection()
        self.assertFalse(n.force_scan)
        self.assertEqual(n.observe_until, 102.)
        n.event.assert_called_with('inspection_complete', id=7, remaining_hold_s=0.)
