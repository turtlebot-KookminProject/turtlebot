import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from demo_autopilot import DemoAutopilot
from marker_pulls import PullLedger, different_viewpoint


class MarkerPullSelectionTest(unittest.TestCase):
    def setUp(self):
        self.target = np.array([4.05, 4.05])
        self.first = self.target + [1.0, 0.0]
        self.other = self.target + [0.0, 1.0]
        self.grid = np.zeros((80, 80), dtype=np.int8)
        self.candidates = [self.first]
        self.weak = dict(confirmed=False, points=[self.target], quality_points=[], stamps=[19.4, 26.0])
        self.good = dict(confirmed=False, points=[self.target + [0, 1]], quality_points=[1, 2, 3], stamps=[6.5])
        self.node = SimpleNamespace(marker_pull=True, pulls=PullLedger(), tracks={0: self.weak, 42: self.good},
                                    too_high_skip=set(), tf_point=lambda p: p, point_estimate=lambda t: t["points"][-1],
                                    measured=lambda name, f: f(), _allowed=lambda p: (True, None),
                                    blocked=SimpleNamespace(blocks=lambda p: False))

    def select(self, unreachable=()):
        def plan(grid, resolution, origin, robot, target, blocked):
            if tuple(target) in unreachable:
                return None
            return next(((p, math.dist(p, target)) for p in self.candidates if not blocked(p)), None)
        with patch("demo_autopilot.marker_pull_goal", side_effect=plan):
            return DemoAutopilot._marker_pull(self.node, self.grid, .1, (0., 0., 0.), (2., 2.))

    def arrived(self):
        self.node.tracks = {0: self.weak}
        self.node.pulls.dispatched(0, self.first)
        self.node.pulls.finished(4, False, arrived_at=35.24)

    def test_quality_wins_and_unreachable_quality_does_not_starve_weak(self):
        self.assertEqual(self.select()[0], 42)
        self.assertEqual(self.select(unreachable=[tuple(self.good["points"][0])])[0], 0)

    def test_duplicate_and_same_ray_are_blocked_until_new_acquisition(self):
        self.arrived()
        self.candidates = [self.first, self.target + [1.7, 0]]
        self.assertIsNone(self.select())
        self.weak["stamps"].append(35.24)
        self.assertIsNone(self.select())
        self.weak["stamps"].append(35.25)
        self.assertEqual(self.select()[0], 0)
        self.node.pulls.dispatched(0, self.first)
        self.assertIsNone(self.select())

    def test_new_view_requires_a_clear_sightline(self):
        self.arrived()
        self.candidates = [self.first, self.other]
        np.testing.assert_array_equal(self.select()[1], self.other)
        self.grid[46, 40] = 100
        self.assertIsNone(self.select())
        self.grid[46, 40] = -1
        self.assertIsNone(self.select())

    def test_two_weak_frames_cannot_move_robot_on_field_profile(self):
        self.node.visits = object()
        self.node.tracks = {0: self.weak}
        self.weak["stamps"] = [131.50, 131.90]
        self.assertIsNone(self.select())
        self.weak["stamps"].extend([131.90, 131.90])
        self.assertIsNone(self.select())
        self.weak["stamps"].append(132.50)
        self.assertEqual(self.select()[0], 0)

    def test_alternative_angle_threshold(self):
        for degrees, allowed in [(0, False), (28, False), (31, True), (-31, True), (180, True)]:
            angle = math.radians(degrees)
            xy = self.target + [math.cos(angle), math.sin(angle)]
            self.assertEqual(different_viewpoint(self.first, xy, self.target), allowed)

    def test_reached_goal_only_and_independent_marker_histories(self):
        p = self.node.pulls
        for status, instant in [(6, True), (5, False), (6, False)]:
            p.dispatched(0, self.first)
            p.finished(status, instant, arrived_at=35.)
            self.assertIsNone(p.stale_view(0, self.weak))
        self.arrived()
        self.assertIsNone(p.stale_view(42, self.weak))

    def test_quality_track_without_new_acquisition_requires_different_viewpoint(self):
        self.node.tracks = {23: dict(self.good, points=[self.target])}
        self.node.pulls.dispatched(23, self.first)
        self.node.pulls.finished(4, False, arrived_at=35.24)
        self.candidates = [self.first, self.target + [1.7, 0]]
        self.assertIsNone(self.select())
        self.candidates = [self.first, self.other]
        np.testing.assert_array_equal(self.select()[1], self.other)

    def test_behind_wall_marker_snaps_to_surface_and_allows_approach(self):
        from osp_tb4.core import approach_goal, snap_target_to_surface
        grid = np.zeros((100, 100), dtype=np.int8)
        grid[:, 50:53] = 100   # wall at x = 5.0..5.3 m
        grid[:, 53:] = -1      # unknown behind wall (map out-of-bounds of room)
        raw_target = (5.8, 3.0)  # 0.61 m behind wall (like ID 42 in 20261128_105738)
        snapped = snap_target_to_surface(grid, 0.1, (0.0, 0.0, 0.0), raw_target, robot_xy=(2.5, 3.0))
        self.assertLess(snapped[0], 5.3)
        self.assertGreaterEqual(snapped[0], 4.9)
        vp = approach_goal(grid, 0.1, (0.0, 0.0, 0.0), (2.5, 3.0), raw_target, standoff=1.4,
                           require_visibility=True, surface_normal=np.array([-0.5, 0.86]))
        self.assertIsNotNone(vp)
        self.assertLess(vp[0], 4.9)

    def test_three_frame_short_span_triggers_pull(self):
        self.node.visits = object()
        self.node.tracks = {42: dict(confirmed=False, points=[self.target], quality_points=[],
                                     stamps=[100.0, 100.35, 100.75])}
        self.assertEqual(self.select()[0], 42)


if __name__ == "__main__":
    unittest.main()
