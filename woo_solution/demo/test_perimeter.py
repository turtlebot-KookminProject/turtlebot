#!/usr/bin/env python3
"""Synthetic live-grid tests for perimeter planning without ROS."""

import math
import unittest

import numpy as np

from make_params import exploration_params
from perimeter import Boundary, GOAL_SPACING, INNER_OFFSET, Perimeter, standoff_band


class PerimeterTests(unittest.TestCase):
    def setUp(self):
        self.res, self.origin = .05, (-1., -1., 0.)
        self.grid = np.full((240, 280), -1, np.int8)
        self.grid[19:221, 19:261] = 100
        self.grid[20:220, 20:260] = 0
        self.robot = np.array([2., 4.])
        self.k = np.array([[509.276,0,319.799],[0,509.276,193.784],[0,0,1.]])
        self.band = standoff_band(.15, .25, self.k, 360)
        self.events = []
        self.phase = Perimeter(True, 300., lambda name, **data: self.events.append((name, data)))
        self.phase.start(10., **exploration_params({"explore_strategy": "perimeter"}))
        self.phase.begin_lap(12.)

    @staticmethod
    def unseen(points):
        return np.ones(len(points), bool)

    def plan(self, robot, yaw=-math.pi / 2, costs=None, novel=None):
        boundary = Boundary(self.grid, self.res, self.origin, robot, self.grid)
        unseen = self.phase.update_coverage(boundary, novel or self.unseen)
        if costs is None:
            costs = lambda points: np.linalg.norm(points - robot, axis=1)
        return self.phase.propose(boundary, robot, yaw, self.band, unseen, costs)

    def test_switches(self):
        self.assertEqual(exploration_params({}), {
            "explore_strategy": "frontier", "perimeter_second_loop": False, "perimeter_time_cap": 300.,
        })
        self.assertEqual(exploration_params({"explore_strategy": "perimeter", "perimeter_second_loop": True,
                                            "perimeter_time_cap": 120})["perimeter_time_cap"], 120.)
        for overrides in ({"explore_strategy": "wall"}, {"perimeter_second_loop": "false"},
                          {"perimeter_time_cap": math.inf}, {"perimeter_time_cap": 0},
                          {"perimeter_time_cap": True}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                exploration_params(overrides)

    def test_nearest_wall_ignores_isolated_furniture_and_rotates_with_map(self):
        self.grid[105:118, 64:70] = 100  # closer to the robot than the left wall
        goal = self.plan(self.robot)
        self.assertEqual(goal.role, "acquire")
        self.assertAlmostEqual(goal.wall[0], 0., delta=.06)
        self.assertGreaterEqual(goal.standoff_m, self.band[0])
        self.assertLessEqual(goal.standoff_m, self.band[1])
        self.origin = (1., -1., math.pi / 2)
        rotated = self.plan(np.array([-4., 2.]))
        np.testing.assert_allclose(rotated.xy, (-goal.xy[1], goal.xy[0]), atol=.051)
        self.assertAlmostEqual(rotated.yaw - goal.yaw, math.pi / 2)

    def test_live_goal_filter_tries_another_wall_and_can_decline_all(self):
        def reject_first_wall(points):
            return np.where(points[:, 0] <= 2, np.inf, np.linalg.norm(points - self.robot, axis=1))

        goal = self.plan(self.robot, costs=reject_first_wall)
        self.assertIsNotNone(goal)
        self.assertGreater(goal.xy[0], 2)
        self.assertIsNone(self.plan(self.robot, costs=lambda points: np.full(len(points), np.inf)))

    def test_direction_prefers_camera_unseen_boundary(self):
        goal = self.plan(self.robot)
        self.phase.arrive(goal, goal.xy)
        self.plan(np.asarray(goal.xy), novel=lambda p: p[:, 1] > 4)
        self.assertEqual(self.phase.direction, -1)  # north along the west wall is clockwise

    def test_blocked_zigzag_rail_uses_another_standoff(self):
        first = self.plan(self.robot)
        robot = np.asarray(first.xy)
        self.phase.arrive(first, robot)
        self.phase.direction = 1
        clear = self.plan(robot)
        self.assertGreater(clear.standoff_m, first.standoff_m)

        def costs(points):
            return np.where(points[:, 0] < 1.65, np.linalg.norm(points - robot, axis=1), np.inf)

        alternate = self.plan(robot, costs=costs)
        self.assertIsNotNone(alternate)
        self.assertAlmostEqual(alternate.standoff_m, first.standoff_m)
        self.assertGreaterEqual(math.dist(alternate.xy, robot), GOAL_SPACING[0])

    def test_two_laps_close_with_zigzag_and_feature_only_looks(self):
        robot = self.robot
        low_rail = []
        for lap in (1, 2):
            corners = []
            view_angles = []
            for i in range(35):
                goal = self.plan(robot)
                self.assertIsNotNone(goal, (lap, i, robot))
                if i == 0:
                    self.assertEqual(goal.role, "acquire")
                    low_rail.append(goal.standoff_m)
                else:
                    distance = math.dist(goal.xy, robot)
                    self.assertGreaterEqual(distance, GOAL_SPACING[0])
                    self.assertLessEqual(distance, GOAL_SPACING[1])
                robot = np.asarray(goal.xy)
                self.phase.arrive(goal, robot)
                if goal.feature:
                    self.phase.looked.append(goal.feature_xy)
                    if goal.feature == "corner":
                        corners.append(goal.feature_xy)
                elif goal.role == "leg":
                    normal_yaw = math.atan2(goal.wall[1] - goal.xy[1], goal.wall[0] - goal.xy[0])
                    angle = (goal.yaw - normal_yaw + math.pi) % (2 * math.pi) - math.pi
                    self.assertAlmostEqual(abs(math.degrees(angle)), 30.)
                    view_angles.append((i, angle))
                if self.phase.lap_outcome(3) == "loop_closed":
                    break
            else:
                self.fail("lap did not return to its starting boundary")
            if lap == 1:
                self.assertEqual(len(corners), 4)
                self.assertGreater(len(view_angles), 8)
                for (i, left), (j, right) in zip(view_angles, view_angles[1:]):
                    if j == i + 1:
                        self.assertAlmostEqual(left, -right)
            self.phase.end_lap(50. * lap, "loop_closed")
            if lap == 1:
                self.phase.begin_lap(50.)
        self.assertAlmostEqual(low_rail[1] - low_rail[0], INNER_OFFSET)
        self.phase.finish(100., "loop_closed")
        self.assertEqual(self.events[-1][1]["laps_completed"], 2)
        self.assertEqual(self.events[-1][1]["elapsed_sec"], 90.)

    def test_coverage_requires_two_missing_and_a_well_mapped_outline(self):
        marker_seen = lambda points: np.zeros(len(points), bool)
        goal = self.plan(self.robot)
        self.phase.arrive(goal, goal.xy)
        self.plan(self.robot, novel=marker_seen)
        self.assertIsNone(self.phase.lap_outcome(3))
        self.assertIsNone(self.phase.lap_outcome(1))
        self.assertEqual(self.phase.lap_outcome(2), "coverage")
        self.grid[:, 145:] = -1
        self.plan(self.robot, novel=marker_seen)
        self.assertGreater(self.phase.seen_fraction, .6)
        self.assertIsNone(self.phase.lap_outcome(2))

    def test_gap_and_projection_are_extracted_from_live_geometry(self):
        self.grid[19, 100:120] = -1
        features = self.grid.copy()
        features[28:37, 145:155] = 100
        boundary = Boundary(self.grid, self.res, self.origin, self.robot, features)
        self.assertTrue(boundary.gaps.any())
        self.assertTrue(boundary.projections.any())
        self.assertFalse(boundary.wall.all())
        self.assertLess(boundary.gaps.sum() + boundary.projections.sum(), len(boundary.points) / 5)

    def test_no_boundary_in_unknown_or_open_grid(self):
        self.grid[self.grid == 100] = -1
        self.assertIsNone(self.plan(self.robot))
        self.grid[:] = -1
        self.assertIsNone(self.plan(self.robot))

    def test_small_markers_can_have_no_valid_perimeter_band(self):
        near, far = standoff_band(.05, .065, self.k, 360)
        self.assertGreaterEqual(near, far)

    def test_phase_end_is_emitted_once_with_lap_timing(self):
        self.phase.finish(310., "time_cap")
        self.phase.finish(311., "aborted")
        self.phase.start(312.)
        self.assertEqual([name for name, _ in self.events],
                         ["perimeter_start", "perimeter_lap_start", "perimeter_lap_end", "perimeter_end"])
        self.assertEqual(self.events[-2][1]["duration_sec"], 298.)
        self.assertEqual(self.events[-1][1]["reason"], "time_cap")
        self.assertEqual(self.events[-1][1]["elapsed_sec"], 300.)
        self.assertFalse(self.phase.active)


if __name__ == "__main__":
    unittest.main()
