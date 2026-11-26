"""Reproduce result callbacks from the abort and marker stops on Nov 25."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import Spin
from demo_autopilot import DemoAutopilot, FollowPathHandoff
from marker_pulls import PullLedger


class FollowPathHandoffTests(unittest.TestCase):
    def test_inactive_follow_path_starts_without_blocking_or_cancel(self):
        node = Mock()
        client = node.create_client.return_value
        guard = FollowPathHandoff(node)
        with patch('demo_autopilot.time.monotonic', return_value=10.):
            guard.start()
            self.assertFalse(guard.pending)
            self.assertFalse(guard.wait())
        client.call_async.assert_not_called()

    def test_active_follow_path_sends_cancel_and_completes_when_inactive(self):
        node = Mock()
        client = node.create_client.return_value
        client.service_is_ready.return_value = True
        future = client.call_async.return_value
        future.done.return_value = False
        guard = FollowPathHandoff(node)
        guard.on_status(SimpleNamespace(status_list=[SimpleNamespace(status=2)]))
        with patch('demo_autopilot.time.monotonic', return_value=10.):
            guard.start()
            self.assertTrue(guard.pending)
            client.call_async.assert_called_once()
            self.assertTrue(guard.wait())
        future.done.return_value = True
        future.result.return_value = SimpleNamespace(return_code=0)
        with patch('demo_autopilot.time.monotonic', return_value=10.1):
            guard.on_status(SimpleNamespace(status_list=[SimpleNamespace(status=5)]))
            self.assertFalse(guard.wait())
        self.assertFalse(guard.pending)

    def test_unavailable_or_rejected_cancel_times_out_at_max_wait(self):
        node = Mock()
        client = node.create_client.return_value
        client.service_is_ready.return_value = False
        guard = FollowPathHandoff(node)
        guard.on_status(SimpleNamespace(status_list=[SimpleNamespace(status=2)]))
        with patch('demo_autopilot.time.monotonic', return_value=10.):
            guard.start()
            self.assertTrue(guard.wait())
        client.service_is_ready.return_value = True
        client.call_async.return_value.done.return_value = True
        client.call_async.return_value.result.return_value = SimpleNamespace(return_code=1)
        with patch('demo_autopilot.time.monotonic', return_value=10.6):
            self.assertTrue(guard.wait())
        with patch('demo_autopilot.time.monotonic', return_value=11.5):
            self.assertFalse(guard.wait())
        self.assertFalse(guard.pending)
        node.event.assert_any_call('follow_path_handoff_timeout', active=True, acknowledged=False)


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

    def test_pre_spin_clearance_defers_and_repositions(self):
        n = self.node
        n.local_costmap.data[20 * 40 + 20] = 100
        n.scan_repositions, n.repos_max = 0, 6
        n.goal = n.pending = None
        n.step_left, n.sweep_initial = 1., True
        n.sweep_queue = [('scan', 1.)]
        n._scan_reposition = Mock()
        self.assertTrue(n._defer_blocked_scan())
        n._scan_reposition.assert_called_once()
        self.assertFalse(n.need_scan)
        self.assertFalse(n.sweep_queue)
        n.local_costmap.header.stamp.sec = 95
        self.assertFalse(n._defer_blocked_scan())

    def test_pre_spin_clearance_ignores_inflated_or_distant_lethal_cells(self):
        n = self.node
        n._scan_reposition = Mock()
        n.goal = n.pending = None
        # Ordinary inflation cost at robot pose (cell 20,20) must not defer spin.
        n.local_costmap.data[20 * 40 + 20] = 65
        # Distant lethal cell 0.35 m (7 cells) away must not defer spin.
        n.local_costmap.data[20 * 40 + 27] = 100
        self.assertFalse(n._defer_blocked_scan())
        n._scan_reposition.assert_not_called()
        # Genuine inscribed/lethal cell (>=99) at robot pose still defers.
        n.local_costmap.data[20 * 40 + 20] = 99
        n.scan_repositions, n.repos_max = 0, 6
        self.assertTrue(n._defer_blocked_scan())
        n._scan_reposition.assert_called_once()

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
