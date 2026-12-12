"""Unit tests for the Unified Geodesic TSP active visual coverage scheduler."""
import itertools
import math
import time
import unittest

import numpy as np

from tsp_planner import geodesic_matrix, plan_tsp_order, segment_clear_of_obstacles, solve_open_tsp
from visit_memory import VisitMemory


class TspPlannerTests(unittest.TestCase):
    def test_held_karp_matches_brute_force_open_loop(self):
        rng = np.random.default_rng(7)
        k = 6
        pts = rng.uniform(0.0, 10.0, size=(k, 2))
        robot = np.array([1.0, 1.0])
        start_costs = np.linalg.norm(pts - robot, axis=1)
        pair_costs = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

        order, cost, myopic = solve_open_tsp(start_costs, pair_costs)

        best_bf = min(
            (
                (start_costs[p[0]] + sum(pair_costs[p[i], p[i + 1]] for i in range(k - 1)), list(p))
                for p in itertools.permutations(range(k))
            ),
            key=lambda item: item[0],
        )
        self.assertAlmostEqual(cost, best_bf[0], places=6)
        self.assertEqual(sorted(order), list(range(k)))
        self.assertLessEqual(cost, myopic + 1e-9)

    def test_two_opt_large_k_beats_naive_and_visits_all(self):
        rng = np.random.default_rng(11)
        k = 14
        pts = rng.uniform(-8.0, 8.0, size=(k, 2))
        start_costs = np.linalg.norm(pts, axis=1)
        pair_costs = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

        order, cost, _ = solve_open_tsp(start_costs, pair_costs)
        self.assertEqual(sorted(order), list(range(k)))
        sequential_cost = float(start_costs[0] + sum(pair_costs[i, i + 1] for i in range(k - 1)))
        self.assertLess(cost, sequential_cost)

    def test_geodesic_wall_avoids_backtracking_across_divider(self):
        # 12 m x 10 m grid (0.05 m/cell -> 200x240), vertical wall at x=6m with door only at bottom y in [1, 2.5].
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((200, 240), dtype=np.int16)
        grid[:, 118:122] = 100
        grid[20:50, 118:122] = 0  # doorway at y = 1.0..2.5 m

        robot = np.array([5.0, 2.0])
        yaw = math.pi  # facing West toward west targets
        # Input intentionally puts east target near doorway first, then west targets far up at y=8m.
        # Because robot must loop west up to y=8 OR south through door:
        # West pair at (2.0, 7.5), (4.0, 8.0) and East target at (9.0, 2.0):
        # Optimal open tour clears closer side or goes through without crossing twice.
        cands = [
            dict(xy=np.array([9.0, 8.0]), kind="frontier"),   # far east through south door (~11 m)
            dict(xy=np.array([2.5, 8.0]), kind="local_view"), # west north (~7 m)
            dict(xy=np.array([8.5, 2.0]), kind="frontier"),   # right outside east side of door (~4 m)
        ]
        # Verify open-loop TSP does NOT blindly keep input order [east_north, west_north, east_door]
        ordered, stats = plan_tsp_order(grid, res, origin, robot, yaw, cands, v_max=0.30, w_max=0.50)
        self.assertEqual(len(ordered), 3)
        self.assertGreater(stats["saved_s"], 5.0)
        self.assertLess(stats["tour_cost_s"], stats["greedy_cost_s"])
        # It must start in West or East-Door?Wait: West-north->East-door->East-north needs 1 door crossing (West->South->Door->EastDoor->EastNorth = ~7+7+6=20 m),
        # whereas East-door->East-north->West-north crosses door TWICE! Let's check West-north is visited at start or end, never East-north between West & Door!
        kinds_seq = [c["xy"][0] for c in ordered]
        self.assertNotEqual(kinds_seq[0], 9.0)

    def test_unreachable_target_dropped_and_latency_bounded(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((300, 300), dtype=np.int16)
        # Enclosed unreachable room in corner
        grid[220:280, 220:280] = 100
        grid[230:270, 230:270] = 0

        robot = np.array([2.0, 2.0])
        rng = np.random.default_rng(3)
        cands = [dict(xy=rng.uniform(1.0, 9.5, size=2), kind="frontier") for _ in range(9)]
        cands.append(dict(xy=np.array([12.5, 12.5]), kind="frontier"))  # sealed off

        t0 = time.perf_counter()
        ordered, stats = plan_tsp_order(grid, res, origin, robot, 0.0, cands)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Sealed target is placed in tail rather than dropped completely if feasible list is returned,
        # and geodesic solve kept only reachable nodes in k.
        self.assertLessEqual(stats["k"], 9)
        self.assertLess(elapsed_ms, 250.0)

    def test_single_reachable_candidate_promoted_ahead_of_unreachable(self):
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        grid = np.zeros((200, 200), dtype=np.int16)
        grid[120:180, 120:180] = 100
        grid[130:170, 130:170] = 0
        robot = np.array([2.0, 2.0])
        cands = [
            dict(xy=np.array([7.5, 7.5]), kind="frontier"),  # sealed inside box
            dict(xy=np.array([3.5, 2.5]), kind="local_view"),  # reachable
        ]
        ordered, stats = plan_tsp_order(grid, res, origin, robot, 0.0, cands, v_max=0.30, w_max=0.40)
        self.assertEqual(stats["k"], 1)
        self.assertEqual(ordered[0]["kind"], "local_view")
        self.assertAlmostEqual(ordered[0]["xy"][0], 3.5)

    def test_compact_graph_matches_dense_cropped_geodesic(self):
        from tsp_planner import _build_compact_graph, _crop_bounds, build_safe_graph
        from scipy.sparse.csgraph import dijkstra
        res = 0.05
        grid = np.zeros((120, 160), dtype=np.int16)
        grid[40:80, 78:82] = 100
        reachable = grid == 0
        # Leave large empty margins to verify compact indexing size
        reachable[:25, :] = False
        reachable[:, :30] = False
        r0, r1, c0, c1 = _crop_bounds(reachable)
        sub = np.ascontiguousarray(reachable[r0:r1, c0:c1])
        dense = build_safe_graph(sub, res)
        compact, node_id = _build_compact_graph(sub, res)
        self.assertLess(compact.shape[0], dense.shape[0])
        pts = np.argwhere(sub)[::17][:8]
        d_ids = [int(r * sub.shape[1] + c) for r, c in pts]
        c_ids = [int(node_id[r, c]) for r, c in pts]
        dm = dijkstra(dense, directed=False, indices=d_ids)[:, d_ids]
        cm = dijkstra(compact, directed=False, indices=c_ids)[:, c_ids]
        np.testing.assert_allclose(cm, dm, rtol=1e-9, atol=1e-9)

    def test_segment_hits_obstacle_on_exact_cell_boundary(self):
        grid = np.zeros((16, 12), dtype=np.int8)
        grid[10, 7] = 100
        self.assertFalse(segment_clear_of_obstacles(
            grid, 1.0, (0.0, 0.0, 0.0), (2.0, 2.0), (9.0, 14.0)
        ))

    def test_segment_clear_of_obstacles_parity_rotated_origins(self):
        from osp_tb4.core import world_to_cell

        def ref_segment_clear(grid, res, origin, p1, p2, occ_threshold=50):
            a = np.asarray(p1, dtype=np.float64)[:2]
            b = np.asarray(p2, dtype=np.float64)[:2]
            dist = float(math.hypot(b[0] - a[0], b[1] - a[1]))
            if dist <= 1e-9:
                return True
            steps = max(2, int(math.ceil(dist / (0.5 * res))))
            h, w = grid.shape[:2]
            for i in range(1, steps):
                t = i / steps
                pt = np.array([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])], dtype=np.float64)
                ri, ci = world_to_cell(pt, res, origin)
                if 0 <= ri < h and 0 <= ci < w and int(grid[ri, ci]) >= occ_threshold:
                    return False
            return True

        rng = np.random.default_rng(16)
        grid = np.zeros((80, 100), dtype=np.int16)
        grid[30:50, 48:52] = 100
        grid[10:15, 20:40] = 65
        grid[60:64, 70:74] = 40  # below occ_threshold=50
        res = 0.05
        for origin in ((0.0, 0.0, 0.0), (-2.0, 1.5, 0.37), (1.2, -3.4, -1.15), (3.0, 2.5, math.pi)):
            self.assertTrue(segment_clear_of_obstacles(grid, res, origin, (1.0, 1.0), (1.0, 1.0)))
            for _ in range(40):
                p1 = rng.uniform(-3.0, 6.0, size=2)
                p2 = rng.uniform(-3.0, 6.0, size=2)
                self.assertEqual(
                    segment_clear_of_obstacles(grid, res, origin, p1, p2),
                    ref_segment_clear(grid, res, origin, p1, p2),
                    msg=f"Mismatch for origin={origin} p1={p1} p2={p2}",
                )

    def test_visit_memory_min_distances(self):
        vm = VisitMemory()
        self.assertEqual(len(vm.min_distances([])), 0)
        d_empty = vm.min_distances([(1.0, 2.0), (3.0, 4.0)])
        self.assertEqual(d_empty.shape, (2,))
        self.assertTrue(np.all(np.isinf(d_empty)))

        vm.add((2.0, 2.0))
        d1 = vm.min_distances([(2.8, 2.0), (6.1, 2.0)])
        np.testing.assert_allclose(d1, [0.8, 4.1], atol=1e-9)
        self.assertIsNotNone(vm.tree)

        vm.add((6.0, 2.0))
        self.assertIsNone(vm.tree)  # invalidated by add()
        d2 = vm.min_distances([(2.8, 2.0), (6.1, 2.0)])
        np.testing.assert_allclose(d2, [0.8, 0.1], atol=1e-9)


class FrontierViewsTspTests(unittest.TestCase):
    def _make_node(self, **flags):
        from types import SimpleNamespace
        from osp_tb4.core import VisibilityPlanner
        from demo_autopilot import DemoAutopilot

        vis = VisibilityPlanner(max_range=3.0)
        events = []
        node = SimpleNamespace(
            visibility=vis,
            global_every=0,
            frontier_streak=0,
            started=1.0,
            global_after=90.0,
            local_radius=3.0,
            local_max_streak=1,
            local_min_gain=4,
            local_streak=0,
            local_choice=None,
            global_choice=None,
            tsp_exploration=True,
            tsp_local_radius=0.0,
            tsp_local_max_streak=-1,
            tsp_frontier_only=False,
            tsp_local_first=False,
            tsp_coverage=False,
            travel_speed=0.306,
            max_w=0.40,
            route_rings=(),
            blocked=SimpleNamespace(blocks=lambda xy: False),
            measured=lambda name, fn: fn(),
            _view_eligible=lambda g, r, o: None,
            _allowed=lambda xy: np.ones(len(np.atleast_2d(xy)), dtype=bool),
            _off_raised=lambda items, key=lambda x: x: items,
            _prefer_interior=lambda cands, key=lambda x: x: cands,
            _pose=lambda: (2.0, 2.0, 0.0),
            event=lambda name, **kw: events.append((name, kw)),
            events=events,
        )
        node.now = lambda: 10.0
        node._select_local_views = lambda *a, **kw: DemoAutopilot._select_local_views(node, *a, **kw)
        node._order_frontiers_tsp = lambda *a, **kw: DemoAutopilot._order_frontiers_tsp(node, *a, **kw)
        node._frontier_views = lambda *a, **kw: DemoAutopilot._frontier_views(node, *a, **kw)
        for k, v in flags.items():
            setattr(node, k, v)
        return node

    def _room_grid(self):
        grid = np.zeros((160, 200), dtype=np.int16)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        grid[38:82, 58:62] = 100  # nearby interior obstacle wall with unseen cells
        return grid, 0.05, (0.0, 0.0, 0.0), np.array([2.0, 2.0])

    def test_empty_frontiers_fall_through_to_gain_ranked_local_views(self):
        try:
            import rclpy  # noqa: F401
        except ImportError:
            self.skipTest("rclpy not installed")
        grid, res, origin, robot = self._room_grid()
        for flags in (dict(tsp_frontier_only=True), dict(tsp_local_first=True), dict(tsp_frontier_only=False)):
            node = self._make_node(**flags)
            out = node._frontier_views(grid, res, origin, robot, visited=[], points=[])
            self.assertEqual(len(out), 1)
            self.assertIsNotNone(node.local_choice)
            self.assertFalse(any(name == "tsp_plan" for name, _ in node.events))

    def test_tsp_local_first_prefers_local_view_then_orders_frontiers(self):
        try:
            import rclpy  # noqa: F401
        except ImportError:
            self.skipTest("rclpy not installed")
        grid, res, origin, robot = self._room_grid()
        pts = [np.array([7.5, 6.0]), np.array([3.5, 2.2])]
        node = self._make_node(tsp_local_first=True, local_streak=0)
        out = node._frontier_views(grid, res, origin, robot, visited=[], points=pts)
        self.assertIsNotNone(node.local_choice)
        self.assertEqual(len(out), 3)
        self.assertFalse(any(name == "tsp_plan" for name, _ in node.events))

        node2 = self._make_node(tsp_local_first=True, local_streak=1)
        out2 = node2._frontier_views(grid, res, origin, robot, visited=[], points=pts)
        self.assertIsNone(node2.local_choice)
        self.assertTrue(any(name == "tsp_plan" and kw["phase"] == "frontier_local_first" for name, kw in node2.events))
        self.assertLess(np.linalg.norm(out2[0] - robot), np.linalg.norm(out2[1] - robot))

    def test_joint_frontier_and_local_view_schedules_wall_view(self):
        try:
            import rclpy  # noqa: F401
        except ImportError:
            self.skipTest("rclpy not installed")
        grid, res, origin, robot = self._room_grid()
        pts = [np.array([8.0, 6.5]), np.array([2.5, 6.5])]
        node = self._make_node(tsp_frontier_only=False, tsp_local_radius=5.0, tsp_local_max_streak=3)
        out = node._frontier_views(grid, res, origin, robot, visited=[], points=pts)
        self.assertGreaterEqual(len(out), 2)
        plans = [kw for name, kw in node.events if name == "tsp_plan"]
        self.assertTrue(plans)
        self.assertEqual(plans[-1]["phase"], "frontier_local")
        self.assertGreaterEqual(plans[-1]["n_views"], 1)


if __name__ == "__main__":
    unittest.main()
