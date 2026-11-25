"""Field regression for a visible ID being passed during coverage (20261125_195309)."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from demo_autopilot import DemoAutopilot
from marker_pulls import PullLedger


class MarkerPriorityTest(unittest.TestCase):
    def setUp(self):
        self.track = dict(stamps=[100.], quality_stamps=[100.], quality_points=[[5., 5., .20]],
                          points=[[5., 5., .20]], sizes=[.15], confirmed=False)
        self.pose = (1., 5., 0.)
        node = self.node = SimpleNamespace(
            now=Mock(return_value=100.1), started=1., limit=600., marker_pull=True,
            map_msg=object(), rec=None, perimeter_guard_hold=False, too_high_skip=set(),
            tracks={5: self.track}, excluded_marker_id=0, target_count=3, pulls=PullLedger(),
            goal=object(), pending=False, cancel_requested=False, action_kind="coverage",
            observe_until=0., force_scan=False, step_left=4., step_timer=None, cancel=Mock(),
            plan={"waypoints": [(10., 10.)]}, sweep_queue=[(10., 10.)], surface_route=None,
            event=Mock(), _publish_plan=Mock(), _end_furniture_dwell=Mock(),
            _end_perimeter_dwell=Mock(), navigate=Mock(), _pose=lambda: self.pose,
            robot=lambda: self.pose[:2], tf_point=lambda p: p, point_estimate=lambda t: t["points"][-1],
            grid_info=lambda: (np.zeros((100, 100), np.int8), .1, (0., 0., 0.)),
            measured=lambda name, call: call(), _allowed=lambda p: (True, None),
            blocked=SimpleNamespace(blocks=Mock(return_value=False)))
        node._near_marker_in_view = lambda mid, now: DemoAutopilot._near_marker_in_view(node, mid, now)
        node._marker_pull = lambda *a, **kw: DemoAutopilot._marker_pull(node, *a, **kw)

    def tick(self):
        return DemoAutopilot._prioritize_marker(self.node)

    def test_far_candidate_waits_for_cancel_then_sends_a_facing_viewpoint(self):
        self.assertTrue(self.tick())
        self.assertFalse(self.node.plan["waypoints"])
        self.assertFalse(self.node.sweep_queue)
        self.assertTrue(self.tick())
        self.node.cancel.assert_called_once()
        self.node.navigate.assert_not_called()
        self.node.goal = None
        self.node.now.return_value += 1
        self.assertTrue(self.tick())
        self.assertEqual(self.node.pull_choice[0], 5)
        self.assertGreaterEqual(self.node.pull_choice[2], 1.25)
        self.node.navigate.assert_called_once()

    def test_close_candidate_holds_once_without_a_navigation_goal(self):
        self.pose = (3.5, 5., 0.)
        self.assertTrue(self.tick())
        self.node.goal = None
        self.assertTrue(self.tick())
        self.assertEqual(self.node.plan["goal"], {"kind": "marker_observe", "id": 5})
        self.assertAlmostEqual(self.node.observe_until, 102.1)
        self.node.now.return_value = 102.2
        self.track.update(quality_stamps=[102.2], stamps=[102.2])
        self.assertFalse(self.tick())
        self.node.navigate.assert_not_called()

    def test_cancel_gap_rechecks_confirmation_and_view_direction(self):
        self.pose = (3.5, 5., 0.)
        self.assertTrue(self.tick())
        self.node.goal = None
        self.pose = (3.5, 5., 3.14)
        self.assertFalse(self.tick())
        self.track["confirmed"] = True
        self.assertFalse(self.tick())
        self.node.navigate.assert_not_called()

    def test_only_recent_distinct_weak_frames_can_preempt(self):
        self.track.update(quality_points=[], quality_stamps=[], stamps=[60., 80., 100., 100.])
        self.assertFalse(self.tick())
        self.track["stamps"] = [99., 99.5, 100.]
        self.assertTrue(self.tick())

    def test_exclusion_recovery_and_blocked_route_keep_their_priority(self):
        self.node.excluded_marker_id = 5
        self.assertFalse(self.tick())
        self.node.excluded_marker_id = 0
        self.node.rec = {}
        self.assertFalse(self.tick())
        self.node.rec = None
        self.node.blocked.blocks.return_value = True
        self.assertFalse(self.tick())
        self.node.cancel.assert_not_called()
