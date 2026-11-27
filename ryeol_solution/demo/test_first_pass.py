import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from first_pass import FirstPass
from test_transit_glance import fixture, node


class FirstPassTest(unittest.TestCase):
    def setUp(self):
        self.node = node()
        self.node.create_subscription = Mock()
        self.node.blocked = SimpleNamespace(blocks=lambda xy: False)
        self.node._allowed = lambda xy: [True]
        self.node.now = lambda: 8.
        self.planner = FirstPass(self.node)
        self.planner.begin_leg((2., 0.), 0., 'coverage')
        self.node.now = lambda: 10.

    def test_fresh_route_required_and_side_view_candidate(self):
        pose = self.node._pose()
        self.assertIsNone(self.planner.select(*fixture(), pose, 509., 10.))
        points = np.column_stack((np.linspace(0., 2., 21), np.zeros(21)))
        self.planner.route = 9., points
        self.assertIsNotNone(self.planner.select(*fixture(), pose, 509., 10.))
        self.assertIsNone(self.planner.select(*fixture(), pose, 509., 13.))
        self.planner.route = 7., points
        self.assertIsNone(self.planner.select(*fixture(), pose, 509., 10.))
        self.planner.route = 9., points[::-1]
        self.assertIsNone(self.planner.select(*fixture(), pose, 509., 10.))

    def test_forward_view_defers_stop_only_with_clear_sightline(self):
        self.planner.upcoming = [((0., 0.), 0.)]
        scene = np.zeros((120, 120), dtype=np.int8)
        target = np.array([1.2, 0.])
        self.assertFalse(self.planner.worth_turning(scene, .05, (-3., -3., 0.), target))
        scene[60, 70] = 100
        self.assertTrue(self.planner.worth_turning(scene, .05, (-3., -3., 0.), target))

    def test_better_upcoming_view_is_kept_until_braking_distance(self):
        scene = np.zeros((120, 120), dtype=np.int8)
        grid = scene, .05, (-3., -3., 0.)
        points = np.column_stack((np.linspace(0., 2., 21), np.zeros(21)))
        self.planner.route = 9., points
        target = (.20, .85)

        def rank(scene, res, origin, pose, fx, now):
            return (target, 1.9) if .60 < pose[0] < .80 else (None, -np.inf)

        with patch.object(self.planner, 'rank_surface', side_effect=rank):
            self.assertIsNone(self.planner.select(*grid, (0., 0., 0.), 509., 10.))
            stop, _ = self.planner.next_stop
            self.assertIsNone(self.planner.select(*grid, (.30, 0., 0.), 509., 10.5))
            self.assertEqual(self.planner.select(
                *grid, (stop[0] - .10, 0., 0.), 509., 11.), target)

    def test_rear_quarter_view_allowed_but_direct_rear_view_is_not(self):
        self.assertTrue(self.planner.reaches_turn((0., 0., 0.), (-.5, 1.)))
        self.assertFalse(self.planner.reaches_turn((0., 0., 0.), (-1., .1)))

    def test_arrival_occlusion_prevents_spin(self):
        self.start_interruption()
        self.acknowledge_cancel()
        self.node.odom_v = .02
        with patch.object(self.planner, 'safe', return_value=True), patch.object(
                self.planner, 'visible_from', return_value=False):
            self.assertFalse(self.planner.tick(self.node, 13.))
        self.node.send.assert_not_called()
        self.assertEqual(self.node.event.call_args.kwargs['reason'], 'settled_view_occluded')

    def test_matched_frames_credit_only_the_observed_face(self):
        points = np.array([[1.1, .1, .35]])
        for sec in (7, 8, 9):
            self.node.now = lambda: sec + .2
            header = SimpleNamespace(stamp=SimpleNamespace(sec=sec, nanosec=0), frame_id='camera')
            self.planner.measure(header, points, (0., 0.), 0., False)
            if sec == 7:
                self.assertFalse(self.planner.seen)
            self.planner.receive_pair(header)
            self.planner.receive_pair(header)
        self.assertTrue(self.planner.seen_recently((3, 0), 0, 10.))
        self.assertFalse(self.planner.seen_recently((3, 0), 4, 10.))

    def test_intentional_interruption_resumes_once(self):
        self.start_interruption()
        self.planner.result(self.node, 'coverage', 5, True)
        self.assertEqual(self.planner.take_resume(self.node, *fixture(), (0., 0.)),
                         ((2., 0.), 0., 'coverage'))
        self.assertIsNone(self.planner.take_resume(self.node, *fixture(), (0., 0.)))

    def start_interruption(self):
        self.planner.route = 9., np.column_stack((np.linspace(0., 2., 21), np.zeros(21)))
        self.planner.last_frame = 10.
        self.planner.plain_leg = True
        self.assertTrue(self.planner.tick(self.node, 10.))

    def acknowledge_cancel(self):
        self.node.now = lambda: 11.8
        self.node.goal = None
        self.planner.result(self.node, 'coverage', 5, True)

    def test_settle_budget_starts_after_cancel_acknowledgement(self):
        self.start_interruption()
        self.acknowledge_cancel()
        with patch.object(self.planner, 'safe', return_value=True):
            self.assertTrue(self.planner.tick(self.node, 12.2))
        self.node.send.assert_not_called()
        self.node.odom_v = .02
        with patch.object(self.planner, 'safe', return_value=True):
            self.assertTrue(self.planner.tick(self.node, 13.))
        self.assertEqual(self.node.send.call_args.args[2], 'transit_surface_glance')

    def test_missing_cancel_acknowledgement_times_out(self):
        self.start_interruption()
        with patch.object(self.planner, 'safe', return_value=True):
            self.assertFalse(self.planner.tick(self.node, 12.1))
        self.assertEqual(self.node.event.call_args.kwargs['reason'], 'cancel_timeout')

    def test_settle_timeout_preserves_interrupted_goal(self):
        self.start_interruption()
        self.acknowledge_cancel()
        with patch.object(self.planner, 'safe', return_value=True):
            self.assertFalse(self.planner.tick(self.node, 14.9))
        self.assertEqual(self.node.event.call_args.kwargs['reason'], 'settle_timeout')
        self.assertIsNotNone(self.planner.take_resume(self.node, *fixture(), (0., 0.)))
