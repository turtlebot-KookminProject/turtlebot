"""v4 (2026-12-12, field runs 125233 / 142404 / 143343): NFLB tiny-hop skip.

An NFLB look-back stop that covers a single patch and lies closer than nflb_tiny_hop_skip_m to the robot is
marked done in the real NflbSweepPlanner and the next tour stop is dispatched instead. Never the last stop,
never a weak-seen verify stop. nflb_tiny_hop_skip_m = 0 (default) changes nothing.
"""
import unittest
from unittest import mock

import numpy as np

import demo_autopilot
from blocked_zones import BlockedZones
from demo_autopilot import DemoAutopilot
from nflb_sweep import NflbPose, NflbSweepPlanner


def pose(x, y, patches=1, verify=False, tier=1):
    return NflbPose(xy=(x, y), yaw=0.0, tier=tier, target_patches=(), patch_count=patches, is_verify=verify)


def planner(*stops):
    mgr = NflbSweepPlanner()
    mgr.tour = list(stops)
    return mgr


def node(limit, mgr):
    n = DemoAutopilot.__new__(DemoAutopilot)
    n.nflb_tiny_hop_skip_m = limit
    n._nflb = mgr
    n.events = []
    n.event = lambda name, **f: n.events.append((name, f))
    return n


# 143343 at 306.0 s: robot at the p2 stop (7.7, 0.76); head (7.1, 0.16) p1, then (6.8, 1.06) p1, then (10.1, 0.16) p1.
ROBOT = np.array([7.7, 0.76])


class TinyHopSkipMethodTest(unittest.TestCase):
    def test_off_changes_nothing(self):
        mgr = planner(pose(7.1, 0.16), pose(10.1, 0.16))
        n = node(0.0, mgr)
        self.assertFalse(n._nflb_skip_tiny_hop(mgr.tour[0], ROBOT))
        self.assertEqual(len(mgr.tour), 2)
        self.assertEqual(mgr.visited_poses, [])
        self.assertEqual(n.events, [])

    def test_near_single_patch_head_is_marked_done_in_the_real_planner(self):
        head, nxt = pose(7.1, 0.16), pose(10.1, 0.16)
        mgr = planner(head, nxt)
        n = node(1.2, mgr)
        self.assertTrue(n._nflb_skip_tiny_hop(head, ROBOT))
        self.assertEqual(mgr.tour, [nxt])
        self.assertEqual(mgr.visited_poses, [(7.1, 0.16)])
        name, f = n.events[0]
        self.assertEqual(name, "nflb_tiny_hop_skip")
        self.assertEqual((f["patches"], f["tour_left"], f["limit_m"]), (1, 1, 1.2))
        self.assertAlmostEqual(f["hop_m"], 0.85, places=2)

    def test_kept_cases(self):
        cases = (
            (pose(10.1, 0.16), [pose(7.1, 0.16)]),        # far: 2.47 m >= 1.2 m
            (pose(7.1, 0.16, patches=2), [pose(9.0, 0.2)]),  # two patches
            (pose(7.1, 0.16, verify=True), [pose(9.0, 0.2)]),  # weak-seen verify stop
            (pose(7.1, 0.16), []),                          # last stop of the tour
        )
        for head, rest in cases:
            mgr = planner(head, *rest)
            n = node(1.2, mgr)
            self.assertFalse(n._nflb_skip_tiny_hop(head, ROBOT), head)
            self.assertEqual(len(mgr.tour), 1 + len(rest))
            self.assertEqual(mgr.visited_poses, [])
            self.assertEqual(n.events, [])

    def test_pose_that_is_not_the_tour_head_is_never_popped(self):
        mgr = planner(pose(9.0, 0.2), pose(7.1, 0.16))
        n = node(1.2, mgr)
        self.assertFalse(n._nflb_skip_tiny_hop(pose(7.1, 0.16), ROBOT))
        self.assertEqual(len(mgr.tour), 2)


def selection_node(limit, mgr):
    """Real _frontier_then_local with a frontier goal present and NFLB triggered; _nflb_pick_pose returns the
    planner's tour head (what next_pose does for a committed tour)."""
    n = node(limit, mgr)
    n.surface_route = n.perimeter = n.batch = n.furniture_ends = None
    n.face_coverage = False
    n.compact_lookback_enabled = False
    n._marker_pull = lambda *a, **k: None
    n._restricting = lambda: False
    n._active_temp_zones = lambda now: []
    n._end_filter_weights_fn = lambda *a: None
    n._active_end_filter = lambda: None
    n._filter_cleared_frontiers = None
    n._cleared_frontier_allowed_fn = None
    n._prefer_interior = lambda pts: pts
    n._gv_consecutive_guard_active = lambda has: False
    n._frontier_views = lambda grid, res, origin, robot, visited, points: list(points)
    n.blocked = BlockedZones()
    n.now = lambda: 306.0
    n.nflb_enabled = True
    n.nflb_precompute_next_enabled = False
    n._nflb_should_trigger = lambda has_frontiers: True
    n.picks = 0

    def pick(grid, res, origin, robot):
        n.picks += 1
        return mgr.tour[0] if mgr.tour else None
    n._nflb_pick_pose = pick
    return n


class TinyHopSkipSelectionTest(unittest.TestCase):
    def run_select(self, limit, stops):
        mgr = planner(*stops)
        n = selection_node(limit, mgr)
        frontier = [np.array([7.7, 15.86])]
        with mock.patch.object(demo_autopilot, "frontier_goals_outside", return_value=frontier):
            out = n._frontier_then_local(np.zeros((10, 10), np.int8), 0.05, (0.0, 0.0, 0.0), ROBOT, [])
        return n, mgr, out

    def stops(self):
        return [pose(7.1, 0.16), pose(6.8, 1.06), pose(10.1, 0.16), pose(8.3, 0.76, patches=2)]

    def test_off_dispatches_the_tiny_head(self):
        n, mgr, out = self.run_select(0.0, self.stops())
        self.assertTrue(np.allclose(out[0], (7.1, 0.16)))
        self.assertEqual(n._nflb_choice.xy, (7.1, 0.16))
        self.assertEqual((n.picks, len(mgr.tour)), (1, 4))
        self.assertEqual(n.events, [])

    def test_on_skips_both_near_single_patch_stops_and_dispatches_the_far_one(self):
        n, mgr, out = self.run_select(1.2, self.stops())
        self.assertTrue(np.allclose(out[0], (10.1, 0.16)))
        self.assertEqual(n._nflb_choice.xy, (10.1, 0.16))
        self.assertEqual([e[0] for e in n.events], ["nflb_tiny_hop_skip"] * 2)
        self.assertEqual(mgr.visited_poses, [(7.1, 0.16), (6.8, 1.06)])
        self.assertEqual(n.picks, 3)

    def test_at_most_three_skips_per_decision_and_last_stop_kept(self):
        many = [pose(7.7 + 0.1 * i, 0.76) for i in range(6)]
        n, mgr, out = self.run_select(1.2, many)
        self.assertEqual(len(n.events), 3)
        self.assertEqual(len(mgr.tour), 3)
        self.assertTrue(np.allclose(out[0], mgr.tour[0].xy))
        n, mgr, out = self.run_select(1.2, [pose(7.1, 0.16)])
        self.assertTrue(np.allclose(out[0], (7.1, 0.16)))
        self.assertEqual(n.events, [])


if __name__ == "__main__":
    unittest.main()
