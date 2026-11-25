import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from visualization_msgs.msg import Marker, MarkerArray

from demo_autopilot import Autopilot, DemoAutopilot
from visit_memory import VisitMemory


class VisitTests(unittest.TestCase):
    def test_actual_path_rotated_origin_and_obstacles(self):
        grid = np.zeros((30, 50), dtype=np.int8)
        grid[5, 4:7] = [-1, 100, 18]
        m = VisitMemory()
        origin = (3., 4., math.pi / 2)
        xy = (2.45, 4.75)
        for _ in range(3):
            m.add(xy)
        self.assertEqual(len(m.cells), 1)
        costs = m.costs(grid, .1, origin)
        np.testing.assert_array_equal(costs[5, 4:7], [-1, 100, 18])
        self.assertEqual(costs[5, 7], 12)
        self.assertEqual(costs[5, 14], 0)
        self.assertEqual(grid[5, 7], 0)
        shifted = m.costs(grid, .1, (3., 3., origin[2]))
        self.assertEqual(shifted[5, 17], 12)
        np.testing.assert_allclose(m.weights([xy, (0., 0.)]), [.5, 1.])

    def test_view_memory_wrap_expiry_and_new_angles(self):
        m = VisitMemory()
        m.remember_view((1., 0., math.pi - .01), 12.)
        hs = [-math.pi + .01, 0.]
        self.assertEqual(m.fresh_headings((1.5, 0.), hs, .49, 30.), [0.])
        self.assertEqual(m.fresh_headings((2., 0.), hs, .49, 30.), hs)
        self.assertEqual(m.fresh_headings((1., 0.), hs, .49, 73.), hs)

    def test_studio_id_zero_never_enters_a_track(self):
        n = SimpleNamespace(started=0., finished=False, excluded_marker_id=0, ignored_observations=0,
                            event=Mock())
        msg = MarkerArray(markers=[Marker(id=0), Marker(id=0)])
        for m in msg.markers:
            m.header.frame_id = 'odom'
        DemoAutopilot.observations(n, msg)
        self.assertEqual(n.ignored_observations, 2)
        n.event.assert_called_once_with('marker_ignored', id=0, reason='excluded_for_layout')

    def test_coverage_emits_one_turn_then_skips_recent_view(self):
        node = object.__new__(DemoAutopilot)
        node.spin = object()
        node.visits = VisitMemory()
        node.perimeter_initial = node.sweep_initial = False
        node.scan_policy = 'sector'
        node.near_sector = None
        node.scan_half_fov = lambda: .48
        node.now = lambda: 20.
        node._pose = lambda: (0., 0., 0.)
        node.grid_info = lambda: None
        node._novel = lambda *_: np.array([1.4, -1.4])
        node.plan = {}
        node.event = Mock()
        node._publish_plan = node._reset_idle_evidence = Mock()
        node._sector_turn = Mock()
        node.observed = []
        with patch.object(Autopilot, 'event'):
            node.send(node.spin, None, 'scan')
            node._sector_turn.assert_called_once()
            self.assertEqual(node.sweep_queue, [])
            for angle in (1.4, -1.4):
                node.visits.remember_view((0., 0., angle - math.copysign(.48, angle)), 15.)
            node._sector_turn.reset_mock()
            node.send(node.spin, None, 'scan')
            node._sector_turn.assert_not_called()
            self.assertFalse(node.need_scan)

    def test_no_frontier_yields_after_one_local_view(self):
        node = SimpleNamespace(tiers=None, visibility=None, visits=VisitMemory(), local_streak=1,
                               local_max_streak=1, local_radius=3., event=Mock())
        self.assertEqual(DemoAutopilot._frontier_views(node, None, .05, (0., 0., 0.), (0., 0.), [], []), [])
        self.assertEqual(node.local_streak, 0)
        node.event.assert_called_once()
