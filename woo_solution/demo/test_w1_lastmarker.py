"""Unit tests for W1 last-marker tail search improvements (cand_hc_w1)."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from local_views import _score_camera_views, frontier_goals_outside
from osp_tb4.core import VisibilityPlanner
from outline_inspection import OutlineInspection
from room_end_filter import RoomEndFilter
import sweep_planner as sweep
from tsp_planner import plan_tsp_order


class W1RoomEndSoftPriorTests(unittest.TestCase):
    def _long_room_with_leak(self):
        res = 0.05
        h, w = 640, 640
        grid = np.full((h, w), -1, dtype=np.int8)
        origin = (-12.0, -7.0, 0.0)
        theta = 0.25
        ct, st = math.cos(theta), math.sin(theta)
        rr, cc = np.indices((h, w))
        wx = origin[0] + (cc + 0.5) * res
        wy = origin[1] + (rr + 0.5) * res
        lx = ct * (wx - 5.0) + st * (wy - 9.0)
        ly = -st * (wx - 5.0) + ct * (wy - 9.0)
        room = (np.abs(lx) <= 9.5) & (np.abs(ly) <= 5.5)
        grid[room] = 0
        # Thin 0.16 m glass-reflection leak extending 3.5 m beyond the front end
        leak = (lx > -13.0) & (lx < -9.5) & (np.abs(ly) <= 0.08)
        grid[leak] = 0

        def world_pt(along, across):
            return (5.0 + ct * along - st * across, 9.0 + st * along + ct * across)

        return grid, res, origin, world_pt

    def test_soft_weights_preserve_reflection_leak_rejection_and_downweight_ends(self):
        grid, res, origin, world_pt = self._long_room_with_leak()
        filt = RoomEndFilter(margin_m=2.2)
        pts = [world_pt(-8.5, 0.0), world_pt(0.0, 1.0), world_pt(-6.5, -2.0), world_pt(8.5, 0.5)]
        w = filt.weights(pts, grid, res, origin, map_version=1, end_weight=0.50)
        self.assertEqual(w.tolist(), [0.50, 1.0, 1.0, 0.50])
        # Legacy hard allowed still rejects ends and ignores reflection leak
        self.assertEqual(filt.allowed(pts, grid, res, origin, map_version=1).tolist(), [False, True, True, False])

    def test_frontier_soft_weights_keep_end_frontier_without_banning(self):
        res = 0.05
        # 18 m x 10 m room (360 x 200 cells) with unknown patches at both mid-room and end-strip
        grid = np.zeros((220, 380), dtype=np.int8)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        origin = (0.0, 0.0, 0.0)
        # Unknown patch near end strip (x=1.0..1.5, y=4.0..6.0)
        grid[80:120, 20:30] = -1
        # Unknown patch in mid-room (x=9.0..9.5, y=4.0..6.0)
        grid[80:120, 180:190] = -1
        robot = np.array([5.0, 5.0])
        filt = RoomEndFilter(margin_m=2.2)
        sw = lambda pts: filt.weights(pts, grid, res, origin, map_version=1, end_weight=0.50)  # noqa: E731
        goals_soft = frontier_goals_outside([], grid, res, origin, robot, score_weights=sw)
        # Both frontiers survive (neither is hard-banned), and mid-room ranks ahead of equal-dist end-strip
        self.assertEqual(len(goals_soft), 2)
        self.assertGreater(goals_soft[0][0], 5.0)
        self.assertLess(goals_soft[1][0], 3.0)
        # Hard filter_soft would drop the end-strip frontier completely
        goals_hard = filt.filter_soft(goals_soft, grid, res, origin, map_version=1)
        self.assertEqual(len(goals_hard), 1)
        self.assertGreater(goals_hard[0][0], 5.0)


class W1SweepOrderTests(unittest.TestCase):
    def test_order_headings_reduces_total_turn_and_preserves_ties(self):
        # Greedy order [+2.9, +0.4] from yaw=0 turns 2.9 + 2.5 = 5.4 rad;
        # optimal [+0.4, +2.9] turns 0.4 + 2.5 = 2.9 rad.
        ordered = sweep.order_headings([2.9, 0.4], 0.0)
        self.assertAlmostEqual(ordered[0], 0.4, places=6)
        self.assertAlmostEqual(ordered[1], 2.9, places=6)

        # 3-heading wrap-around case
        hs = [1.4, -2.5, 2.6]
        opt = sweep.order_headings(hs, 0.0)
        def cost(seq):
            c, cur = 0.0, 0.0
            for a in seq:
                c += abs(sweep.wrap(a - cur))
                cur = a
            return c
        self.assertLess(cost(opt), cost(hs) - 0.5)
        self.assertEqual(set(opt), set(hs))

        # Exact tie preserves input (greedy gain) order
        tied = sweep.order_headings([1.0, -1.0], 0.0)
        self.assertEqual(tied, [1.0, -1.0])
        self.assertEqual(sweep.order_headings([], 0.0), [])
        self.assertEqual(sweep.order_headings([0.5], 0.0), [0.5])


class W1CompactObstacleAndSublinearTests(unittest.TestCase):
    def test_compact_bonus_and_sublinear_boost_small_interior_box(self):
        res = 0.05
        # 10 m x 8 m room; perimeter walls + one compact 0.6 m x 0.6 m interior box at (3.0, 4.0)
        grid = np.zeros((160, 200), dtype=np.int16)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        grid[74:86, 54:66] = 100  # compact interior box at x in [2.7, 3.3], y in [3.7, 4.3]
        origin = [0.0, 0.0, 0.0]
        robot = np.array([5.0, 4.0])
        vp = VisibilityPlanner(max_range=2.5)
        # Mark north, south, east walls seen except west wall (x=0.05) and box east face
        for y in np.arange(0.1, 7.9, 0.1):
            vp.observe_points(np.array([[9.9, y, 0.3]]))
        for x in np.arange(0.1, 9.9, 0.1):
            vp.observe_points(np.array([[x, 0.1, 0.3], [x, 7.9, 0.3]]))

        base = _score_camera_views(vp, grid, res, origin, robot, min_gain=2, dist_weight=0.08)
        boosted = _score_camera_views(
            vp, grid, res, origin, robot, min_gain=2, dist_weight=0.08,
            compact_bonus=1.6, sublinear_gain=True,
        )
        self.assertTrue(base and boosted)
        # Verify boosted view near box (x in [3.5, 5.2]) improves rank/relative score vs far wall
        box_scores_base = [v[0] for v in base if 3.4 <= v[1][0] <= 5.2 and 2.5 <= v[1][1] <= 5.5]
        wall_scores_base = [v[0] for v in base if v[1][0] <= 2.3]
        box_scores_boost = [v[0] for v in boosted if 3.4 <= v[1][0] <= 5.2 and 2.5 <= v[1][1] <= 5.5]
        wall_scores_boost = [v[0] for v in boosted if v[1][0] <= 2.3]
        self.assertTrue(box_scores_base and wall_scores_base and box_scores_boost and wall_scores_boost)
        ratio_base = max(box_scores_base) / max(wall_scores_base)
        ratio_boost = max(box_scores_boost) / max(wall_scores_boost)
        self.assertGreater(ratio_boost, ratio_base * 1.35)


class W1OutlineTailInterleaveTests(unittest.TestCase):
    def test_outline_tail_interleave_only_triggers_on_last_marker(self):
        oi = OutlineInspection(
            0.245, max_goals=12, cooldown_s=6.0, max_path=7.5,
            frontier_cooldown_s=18.0, frontier_max_path=3.2,
            defer_while_frontiers=True, phase2_cooldown_s=18.0,
            dwell_cap_s=1.0, tail_interleave=True,
        )
        # With frontiers and missing >= 2, stays deferred
        self.assertFalse(oi.due(now=100.0, remaining=500.0, missing=2, has_frontier=True))
        self.assertFalse(oi.due(now=100.0, remaining=500.0, missing=3, has_frontier=True))
        # With frontiers and missing == 1, interleaves!
        self.assertTrue(oi.due(now=100.0, remaining=500.0, missing=1, has_frontier=True))
        # Legacy defer_while_frontiers=True, tail_interleave=False stays False on missing == 1
        oi_legacy = OutlineInspection(
            0.245, max_goals=12, defer_while_frontiers=True, tail_interleave=False,
        )
        self.assertFalse(oi_legacy.due(now=100.0, remaining=500.0, missing=1, has_frontier=True))


class W1TspHysteresisTests(unittest.TestCase):
    def test_hysteresis_stabilizes_near_tie_but_yields_to_much_closer_goal(self):
        res = 0.05
        grid = np.zeros((240, 240), dtype=np.int8)
        grid[:2, :] = grid[-2:, :] = 100
        grid[:, :2] = grid[:, -2:] = 100
        origin = (0.0, 0.0, 0.0)
        robot = np.array([6.0, 6.0])
        # Near-tie symmetric pair: East at 4.00 m vs West at 3.90 m (0.33 s apart)
        east = dict(xy=np.array([10.0, 6.0]), kind="frontier")
        west = dict(xy=np.array([2.10, 6.0]), kind="frontier")
        # Without hysteresis, West wins (slightly closer)
        ord_base, _ = plan_tsp_order(grid, res, origin, robot, 0.0, [east, west], v_max=0.30, w_max=0.73, yaw_weight=0.0)
        self.assertAlmostEqual(float(ord_base[0]["xy"][0]), 2.10, places=1)
        # With hysteresis committed to East from previous tour, East stays first despite 10 cm noise
        ord_hyst, stats = plan_tsp_order(
            grid, res, origin, robot, 0.0, [east, west], v_max=0.30, w_max=0.73, yaw_weight=0.0,
            prev_tour=[np.array([9.8, 6.0])], hysteresis_s=2.5,
        )
        self.assertAlmostEqual(float(ord_hyst[0]["xy"][0]), 10.0, places=1)
        self.assertTrue(stats.get("hysteresis_applied"))
        # If a genuinely much closer candidate appears (1.5 m away -> 8.3 s closer > 2.5 s), it still wins
        very_close = dict(xy=np.array([4.5, 6.0]), kind="frontier")
        ord_close, _ = plan_tsp_order(
            grid, res, origin, robot, 0.0, [east, very_close], v_max=0.30, w_max=0.73, yaw_weight=0.0,
            prev_tour=[np.array([9.8, 6.0])], hysteresis_s=2.5,
        )
        self.assertAlmostEqual(float(ord_close[0]["xy"][0]), 4.5, places=1)


try:
    import demo_autopilot as da
    HAS_RCLPY = True
except ImportError:
    da = None
    HAS_RCLPY = False


@unittest.skipUnless(HAS_RCLPY, "rclpy not installed")
class W1DemoAutopilotIntegrationTests(unittest.TestCase):
    def test_tail_search_unified_tsp_and_end_filter_unlock(self):
        # Construct minimal stub bound to DemoAutopilot methods
        node = object.__new__(da.DemoAutopilot)
        node.started = 0.0
        node.now = lambda: 90.0
        node.target_count = 3
        node.tracks = {1: {"confirmed": True}, 2: {"confirmed": True}}
        node.tail_search_mode = True
        node.tail_search_min_elapsed_s = 45.0
        node.tail_search_fallback_elapsed_s = 150.0
        node.end_filter = RoomEndFilter(margin_m=2.2)
        node.end_strip_max_s = 210.0
        node.end_strip_soft_weight = 0.50
        node.end_strip_unlock_on_last_marker = True
        node.structure_views_enabled = False
        self.assertTrue(node._is_tail_search(90.0))
        # With 2/3 confirmed, unlock_on_last_marker unlocks RoomEndFilter
        node.tracks = {1: {"confirmed": True}}
        self.assertFalse(node._is_tail_search(90.0))
        self.assertTrue(node._is_tail_search(160.0))  # fallback at 150s

    def test_late_interleave_min_streak_blocks_back_to_back_coverage_with_frontiers(self):
        from unittest.mock import patch
        node = object.__new__(da.DemoAutopilot)
        node.started = 0.0
        node.now = lambda: 350.0
        node.visibility = SimpleNamespace()
        node.tiers = None
        node.visits = None
        node.tail_search_mode = False
        node.global_every = 1
        node.global_after = 60.0
        node.global_cooldown_s = 3.0
        node.global_late_cooldown_s = 3.0
        node.global_defer_while_frontiers = True
        node.global_late_after_s = 280.0
        node.global_view_late_interleave = True
        node.global_view_late_interleave_cooldown_s = 45.0
        node.global_view_late_interleave_min_streak = 2
        node.global_view_far_frontier_dist_m = 10.0
        node.global_min_gain = 2
        node.global_late_min_gain = 2
        node.global_explore_min_gain = 16
        node.global_explore_max_path_m = 4.5
        node.global_view_phase2_tiers = "8,4,2"
        node.global_view_tsp = False
        node.tsp_exploration = False
        node.local_radius = 0.0
        node.local_streak = 0
        node.local_max_streak = 1
        node.global_choice = None
        node._last_global_t = 290.0  # 60s >= 45s cooldown already elapsed!
        node.blocked = SimpleNamespace(blocks=lambda xy: False)
        node._allowed = lambda xy: np.array([True])
        node._view_eligible = lambda g, r, o: None
        node._off_raised = lambda items, **kw: items
        node._prefer_interior = lambda items, **kw: items
        node.measured = lambda _, fn: fn()
        frontiers = [np.array([2.0, 0.0])]
        fake_views = [(10.0, np.array([1.0, 1.0]), 1.5, 10)]

        with patch.object(da, "local_camera_views", return_value=fake_views):
            # streak=0 (e.g., right after a coverage goal): MUST NOT fire back-to-back while frontiers exist
            node.frontier_streak = 0
            node.global_choice = None
            out0 = node._frontier_views(np.zeros((10, 10), np.int8), 0.05, (0, 0, 0), np.array([0., 0.]), [], frontiers)
            self.assertIsNone(node.global_choice)
            self.assertEqual(len(out0), 1)
            # streak=1: still blocked (< 2)
            node.frontier_streak = 1
            node.global_choice = None
            node._frontier_views(np.zeros((10, 10), np.int8), 0.05, (0, 0, 0), np.array([0., 0.]), [], frontiers)
            self.assertIsNone(node.global_choice)
            # streak=2 and cooldown >= 45s: allowed!
            node.frontier_streak = 2
            node.global_choice = None
            node._frontier_views(np.zeros((10, 10), np.int8), 0.05, (0, 0, 0), np.array([0., 0.]), [], frontiers)
            self.assertIsNotNone(node.global_choice)
            # Empty frontiers (true Phase 2): allowed immediately even with streak=0!
            node.frontier_streak = 0
            node.global_choice = None
            node._last_global_t = 345.0  # 5s >= 3s Phase-2 cooldown
            node._frontier_views(np.zeros((10, 10), np.int8), 0.05, (0, 0, 0), np.array([0., 0.]), [], [])
            self.assertIsNotNone(node.global_choice)

    def test_minimal_arc_headings_skips_framed_and_prunes_one_ray_blip(self):
        from hub_sweep import minimal_arc_headings
        half = math.radians(28.0)
        # All rays already inside forward FOV around yaw=0 -> empty headings (skip spin)
        framed = np.array([-0.20, -0.05, 0.10, 0.25])
        self.assertEqual(minimal_arc_headings(framed, 0.0, half, max_sectors=3, min_secondary_rays=2), [])
        # Main cluster at +80..+98 deg (4 rays) + single 1-ray blip at -150 deg -> blip pruned when min_secondary_rays=2
        cluster = np.array([math.radians(80), math.radians(86), math.radians(92), math.radians(98)])
        angles = np.r_[cluster, math.radians(-150)]
        hs = minimal_arc_headings(angles, 0.0, half, max_sectors=3, min_secondary_rays=2)
        self.assertEqual(len(hs), 1)
        # Single minimal-turn heading covers all 4 cluster rays while turning <= cluster center (89 deg)
        self.assertTrue(bool(np.all(np.abs(np.arctan2(np.sin(cluster - hs[0]), np.cos(cluster - hs[0]))) <= half + 1e-6)))
        self.assertLessEqual(abs(hs[0]), math.radians(89) + 1e-6)

    def test_hub_set_cover_preserves_visit_memory_and_quad_keys(self):
        from hub_sweep import select_hubs_set_cover
        from visit_memory import VisitMemory

        grid = np.zeros((100, 200), dtype=np.int8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100
        # Thin vertical partition in center x=5.0m (col 100)
        grid[20:80, 100] = 100

        class _StubPlanner:
            cell_size = 0.15
            def surfaces(self, g, r, o, xy):
                # 6 surface hits along the thin partition (x=5.0) viewed from left or right
                ys = np.linspace(1.5, 3.0, 6)
                pts = np.column_stack([np.full(6, 5.02), ys])
                angs = np.arctan2(pts[:, 1] - xy[1], pts[:, 0] - xy[0])
                return angs, pts
            def novel_mask(self, pts):
                return np.ones(len(pts), dtype=bool)

        planner = _StubPlanner()
        mem = VisitMemory(gaussian_radius=1.45)
        for x in np.linspace(1.0, 4.0, 10):
            mem.add((x, 2.25))
        # Candidate on visited left side (3.8, 2.25) vs unvisited right side (6.2, 2.25)
        cands = [
            (5.0, np.array([3.8, 2.25]), 1.0, 6),
            (5.0, np.array([6.2, 2.25]), 3.0, 6),
        ]
        hubs = select_hubs_set_cover(
            cands, planner, grid, 0.05, (0.0, 0.0, 0.0),
            max_hubs=4, min_marginal_gain=3, min_sep_los_m=2.1, min_sep_wall_m=0.80,
            memory=mem, unvisited_dist_m=2.0, unvisited_boost=2.0, quad_face_keys=True,
        )
        # Unvisited right side MUST rank #1, and quad_face_keys keeps BOTH sides of the thin partition!
        self.assertEqual(len(hubs), 2)
        self.assertGreater(hubs[0]["xy"][0], 5.5)

    def test_over_desk_high_z_depth_does_not_mark_wall_seen(self):
        from osp_tb4.core import VisibilityPlanner
        from tiered_seen import Tiers

        # Gap A on Tier-2 (observe_readable) and Tier-1 (Tiers.wide_observe)
        vis = VisibilityPlanner(cell_size=0.15, max_range=2.315)
        node = SimpleNamespace(
            visibility=vis,
            seen_height_gate_enabled=True,
            seen_heights=(0.15, 0.77),
            seen_size_m=0.05,
            seen_edge=0.0,
            size_min=0.10,
            size_agnostic=False,
            face_views=False,
            raised=None,
            map_version=1,
            _seen_cam_xy=(0.0, 0.0),
            seen_min_distance=lambda: 0.85,
        )
        tiers = Tiers(node, switch_s=120.0)
        # Over-the-desk upper-wall hits at z=1.05m MUST NOT mark (1.5, 0.0) seen
        high_pts = np.array([[1.5, 0.0, 1.05], [1.5, 0.1, 1.15]], dtype=float)
        tiers.big.observe_points(high_pts)
        self.assertTrue(bool(tiers.big.novel_mask(np.array([[1.5, 0.0]])).all()))
        # Lower marker-band hits at z=0.30m MUST mark (1.5, 0.0) seen
        low_pts = np.array([[1.5, 0.0, 0.30]], dtype=float)
        tiers.big.observe_points(low_pts)
        self.assertFalse(bool(tiers.big.novel_mask(np.array([[1.5, 0.0]])).any()))

    def test_distant_or_same_bearing_strikes_do_not_exhaust_cell(self):
        node = object.__new__(da.DemoAutopilot)
        node.strike_limit = 2
        node.finished = False
        node.map_msg = True
        node.view_strikes = {}
        node.view_exhausted = set()
        node.view_strike_bearings = {}
        node.strike_occlusion_guard_enabled = True
        node.strike_max_range_m = 2.15
        node.strike_min_bearing_sep_deg = 25.0
        node.events = []
        node.event = lambda ev, **kw: node.events.append((ev, kw))
        target_pt = np.array([[3.0, 0.0]], dtype=float)
        node.visibility = SimpleNamespace(
            cell_size=0.15,
            surfaces=lambda g, r, o, at: (np.array([0.0]), target_pt),
            novel_mask=lambda pts: np.ones(len(pts), dtype=bool),
        )
        gi = (np.zeros((10, 10), np.int8), 0.05, (0.0, 0.0, 0.0))
        cell_key = (int(math.floor(3.0 / 0.15)), 0)

        # 1. Two distant scans at d=2.8m (> 2.15m) -> 0 strikes, NOT exhausted
        for _ in range(2):
            node._strike_at = np.array([0.2, 0.0])
            node._evaluate_strikes(gi)
        self.assertNotIn(cell_key, node.view_exhausted)
        self.assertEqual(node.view_strikes.get(cell_key, 0), 0)

        # 2. Two close scans from nearly the SAME bearing (0 deg and 5 deg) -> only 1 strike, NOT exhausted
        node._strike_at = np.array([1.5, 0.0])
        node._evaluate_strikes(gi)
        node._strike_at = np.array([1.5, 0.12])
        node._evaluate_strikes(gi)
        self.assertNotIn(cell_key, node.view_exhausted)
        self.assertEqual(node.view_strikes.get(cell_key, 0), 1)

        # 3. Second close scan from a distinct bearing (+45 deg, d=1.5m) -> 2 strikes, cleanly exhausted!
        node._strike_at = np.array([3.0 - 1.5 * math.cos(math.radians(45)), 1.5 * math.sin(math.radians(45))])
        node._evaluate_strikes(gi)
        self.assertIn(cell_key, node.view_exhausted)
        self.assertEqual(node.view_strikes.get(cell_key, 0), 2)

    def test_late_interleave_min_gain_skips_low_gain_while_frontiers_remain(self):
        node = object.__new__(da.DemoAutopilot)
        node.visits = None
        node.tiers = None
        node.visibility = SimpleNamespace(cell_size=0.15)
        node.started = 0.0
        node.now = lambda: 350.0
        node.tail_search_mode = False
        node.global_cooldown_s = 3.0
        node.global_late_cooldown_s = 3.0
        node.global_defer_while_frontiers = True
        node.global_late_after_s = 280.0
        node.global_view_late_interleave = True
        node.global_view_late_interleave_cooldown_s = 45.0
        node.global_view_late_interleave_min_streak = 2
        node.global_view_late_interleave_min_gain = 12
        node.global_view_far_frontier_dist_m = 0.0
        node.global_view_far_frontier_joint_m = 0.0
        node.global_every = 1
        node.global_after = 60.0
        node.global_min_gain = 2
        node.global_late_min_gain = 2
        node.global_explore_min_gain = 16
        node.global_explore_max_path_m = 4.5
        node.global_view_phase2_tiers = "16,10,6,2"
        node.global_view_tsp = False
        node.local_radius = 0.0
        node.local_streak = 0
        node.local_max_streak = 3
        node.frontier_streak = 2
        node._last_global_t = 300.0
        node.global_choice = None
        node.tsp_exploration = False
        node.blocked = SimpleNamespace(blocks=lambda xy: False)
        node._allowed = lambda xy: (True, "")
        node._view_eligible = lambda g, r, o: None
        node._off_raised = lambda items, **kw: items
        node._prefer_interior = lambda items, **kw: items
        node.measured = lambda _, fn: fn()

        seen_min_gains = []
        def _fake_lcv(vis, g, r, o, robot, visited, max_path=1e9, min_gain=2, **kw):
            seen_min_gains.append(min_gain)
            return [(8.0, np.array([1.0, 1.0]), 1.5, 8)] if min_gain <= 8 else []

        from unittest.mock import patch
        with patch.object(da, "local_camera_views", side_effect=_fake_lcv):
            # Frontiers remain: min_gain floor is 12 -> 8-cell view rejected, interleave skipped cleanly!
            node.global_choice = None
            node._frontier_views(np.zeros((10, 10), np.int8), 0.05, (0, 0, 0), np.array([0., 0.]), [], [np.array([2.0, 0.0])])
            self.assertIsNone(node.global_choice)
            self.assertTrue(all(g >= 12 for g in seen_min_gains))
            # True Phase 2 (no frontiers): full tiers (<12) restored -> 8-cell view accepted at tier 6!
            seen_min_gains.clear()
            node.global_choice = None
            node._last_global_t = 345.0
            node._frontier_views(np.zeros((10, 10), np.int8), 0.05, (0, 0, 0), np.array([0., 0.]), [], [])
            self.assertIsNotNone(node.global_choice)
            self.assertIn(6, seen_min_gains)
            self.assertLess(min(seen_min_gains), 12)

    def test_far_frontier_joint_inspects_enroute_hub_and_rejects_backward_hub(self):
        node = object.__new__(da.DemoAutopilot)
        node.visits = None
        node.tiers = None
        node.visibility = SimpleNamespace(cell_size=0.15)
        node.started = 0.0
        node.now = lambda: 435.0
        node.tail_search_mode = False
        node.tracks = {7: {"confirmed": True}, 42: {"confirmed": True}}
        node.target_count = 3
        node.global_cooldown_s = 3.0
        node.global_late_cooldown_s = 3.0
        node.global_defer_while_frontiers = True
        node.global_late_after_s = 280.0
        node.global_view_late_interleave = True
        node.global_view_late_interleave_cooldown_s = 45.0
        node.global_view_late_interleave_min_streak = 2
        node.global_view_late_interleave_min_gain = 12
        node.global_view_far_frontier_dist_m = 0.0
        node.global_view_far_frontier_joint_m = 10.0
        node.global_view_far_frontier_max_count = 2
        node.global_view_far_frontier_gain = 28.0
        node.global_view_far_frontier_min_progress_m = 1.0
        node.global_view_far_frontier_max_detour_ratio = 1.25
        node.global_view_far_frontier_min_gain = 12
        node.global_every = 1
        node.global_after = 60.0
        node.global_min_gain = 2
        node.global_late_min_gain = 2
        node.global_explore_min_gain = 16
        node.global_explore_max_path_m = 4.5
        node.global_view_phase2_tiers = "16,10,6,2"
        node.global_view_tsp = True
        node.global_view_tsp_los_nms = False
        node.global_view_tsp_min_sep_m = 2.1
        node.global_view_tsp_max_k = 10
        node.global_view_hub_cover = True
        node.global_view_hub_ml_tsp = True
        node.global_view_hub_min_marginal_gain = 4
        node.global_view_hub_tsp_alpha = 0.85
        node.global_view_hub_gain_power = 0.55
        node.global_view_hub_commit_bonus_s = 3.5
        node.tsp_clearance = 0.27
        node.travel_speed = 0.306
        node.max_w = 0.73
        node.scan_w = 0.53
        node.scan_fov_param = 0.98
        node.face_bins = 0
        node.local_radius = 0.0
        node.local_streak = 0
        node.local_max_streak = 3
        node.frontier_streak = 0  # Even at streak=0 right after coverage, far_frontier_joint still plans!
        node._last_global_t = 420.0
        node.global_choice = None
        node.tsp_exploration = False
        node.blocked = SimpleNamespace(blocks=lambda xy: False)
        node._allowed = lambda xy: (True, "")
        node._view_eligible = lambda g, r, o: None
        node._off_raised = lambda items, **kw: items
        node._prefer_interior = lambda items, **kw: items
        node.measured = lambda _, fn: fn()
        node._pose = lambda: (0.0, 0.0, 0.0)
        events = []
        node.event = lambda ev, **kw: events.append((ev, kw))

        # Open 24m x 12m free grid (res=0.20m) so geodesic paths exist to en-route hub (7, 0.5) & frontier (16, 0)
        grid = np.zeros((60, 120), dtype=np.int8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100
        origin = (-4.0, -6.0, 0.0)
        res = 0.20
        robot = np.array([0.0, 0.0])
        far_frontier = [np.array([16.0, 0.0])]
        # One backward hub (-2.0, 0.0) and one high-gain en-route hub (7.0, 0.5)
        enroute_hub = dict(xy=np.array([7.0, 0.5]), kind="coverage", extra=(25.0, np.array([7.0, 0.5]), 7.0, 24),
                           marginal_gain=24, weighted_gain=38.0, sweep_delta_yaw=0.5)
        backward_hub = dict(xy=np.array([-2.0, 0.0]), kind="coverage", extra=(30.0, np.array([-2.0, 0.0]), 2.0, 30),
                            marginal_gain=30, weighted_gain=50.0, sweep_delta_yaw=0.5)

        fake_raw = [(30.0, np.array([-2.0, 0.0]), 2.0, 30, None), (25.0, np.array([7.0, 0.5]), 7.0, 24, None)]
        from unittest.mock import patch
        import hub_sweep as hs_mod
        with patch.object(da, "local_camera_views", return_value=fake_raw), \
             patch.object(hs_mod, "select_hubs_set_cover", return_value=[backward_hub, enroute_hub]):
            out = node._frontier_views(grid, res, origin, robot, [], far_frontier)
            self.assertIsNotNone(node.global_choice)
            # Must choose the en-route hub (7.0, 0.5), NEVER the backward hub (-2.0, 0.0)!
            self.assertAlmostEqual(float(node.global_choice[0][0]), 7.0, places=2)
            tsp_evs = [kw for ev, kw in events if ev == "tsp_plan"]
            self.assertEqual(len(tsp_evs), 1)
            self.assertEqual(tsp_evs[0]["phase"], "far_frontier_joint")
            self.assertEqual(tsp_evs[0]["n_frontiers"], 1)
            self.assertEqual(tsp_evs[0]["n_views"], 1)

        # If ONLY backward hub exists -> enroute filter rejects it and falls cleanly through to frontier!
        events.clear()
        node.global_choice = None
        with patch.object(da, "local_camera_views", return_value=[fake_raw[0]]), \
             patch.object(hs_mod, "select_hubs_set_cover", return_value=[backward_hub]):
            out_fb = node._frontier_views(grid, res, origin, robot, [], far_frontier)
            self.assertIsNone(node.global_choice)
            self.assertAlmostEqual(float(out_fb[0][0]), 16.0, places=2)

    def test_frontier_tsp_interior_first_defers_end_strip_and_unlocks_on_last_marker(self):
        from room_end_filter import RoomEndFilter

        # 20m x 8m open room (x in [0, 20], y in [0, 8], res=0.20m)
        grid = np.zeros((42, 102), dtype=np.int8)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 100
        origin = (-0.2, -0.2, 0.0)
        res = 0.20
        ef = RoomEndFilter(margin_m=2.2)

        node = object.__new__(da.DemoAutopilot)
        node.frontier_tsp_interior_first = True
        node.end_filter = ef
        node.end_strip_unlock_on_last_marker = True
        node.end_strip_max_s = 210.0
        node.started = 0.0
        node.now = lambda: 60.0
        node.target_count = 3
        node.tracks = {1: {"confirmed": True}}  # missing == 2 -> end filter ACTIVE
        node.map_version = 1
        node.travel_speed = 0.306
        node.max_w = 0.73
        node.tsp_hysteresis_s = 0.0
        node.optical_leg_mode = "off"
        node._pose = lambda: (3.0, 4.0, 0.0)
        node.measured = lambda _, fn: fn()
        events = []
        node.event = lambda ev, **kw: events.append((ev, kw))

        def _active_ef():
            conf = sum(1 for t in node.tracks.values() if t.get("confirmed"))
            if node.target_count - conf <= 1:
                return None
            return ef
        node._active_end_filter = _active_ef

        # Closer end-strip frontier (1.0, 4.0) (d=2m) vs farther interior frontiers (7.0, 4.0) & (10.0, 4.0)
        pts = [np.array([1.0, 4.0]), np.array([7.0, 4.0]), np.array([10.0, 4.0])]

        # 1. With missing==2 and interior_first=True: interior (7.0, 4.0) MUST go first, end-strip (1.0, 4.0) deferred last!
        out_int = node._order_frontiers_tsp(grid, res, origin, np.array([3.0, 4.0]), pts, phase="frontier_only")
        self.assertAlmostEqual(float(out_int[0][0]), 7.0, places=1)
        self.assertAlmostEqual(float(out_int[-1][0]), 1.0, places=1)
        self.assertTrue(events[-1][1].get("interior_first"))
        self.assertEqual(events[-1][1].get("n_end_deferred"), 1)

        # 2. Once missing==1 (e.g., run7 #42): end filter unlocks -> closer end-strip (1.0, 4.0) IMMEDIATELY wins!
        events.clear()
        node.tracks = {1: {"confirmed": True}, 2: {"confirmed": True}}
        out_last = node._order_frontiers_tsp(grid, res, origin, np.array([3.0, 4.0]), pts, phase="frontier_only")
        self.assertAlmostEqual(float(out_last[0][0]), 1.0, places=1)
        self.assertFalse(events[-1][1].get("interior_first", False))

        # 3. With flag default OFF (False) even when missing==2: unmodified TSP picks closer (1.0, 4.0)
        events.clear()
        node.tracks = {1: {"confirmed": True}}
        node.frontier_tsp_interior_first = False
        out_off = node._order_frontiers_tsp(grid, res, origin, np.array([3.0, 4.0]), pts, phase="frontier_only")
        self.assertAlmostEqual(float(out_off[0][0]), 1.0, places=1)

    def test_frontier_tsp_hysteresis_disables_frontier_only_preserves_phase2(self):
        node = object.__new__(da.DemoAutopilot)
        node.tsp_hysteresis_s = 2.5
        node.frontier_tsp_hysteresis_s = 0.0
        node._tsp_prev_tour = [np.array([2.0, 0.0])]
        # On frontier_only: frontier_tsp_hysteresis_s=0.0 disables hysteresis completely
        node._tsp_prev_phase = "frontier_only"
        self.assertEqual(node._tsp_hysteresis_kw("frontier_only", np.array([0.0, 0.0])), {})
        # On global_view_p2 and far_frontier_joint: tsp_hysteresis_s=2.5 stays active!
        node._tsp_prev_phase = "global_view_p2"
        kw_p2 = node._tsp_hysteresis_kw("global_view_p2", np.array([0.0, 0.0]))
        self.assertAlmostEqual(kw_p2.get("hysteresis_s", 0.0), 2.5)
        node._tsp_prev_phase = "far_frontier_joint"
        kw_fj = node._tsp_hysteresis_kw("far_frontier_joint", np.array([0.0, 0.0]))
        self.assertAlmostEqual(kw_fj.get("hysteresis_s", 0.0), 2.5)
        # Default (-1.0) inherits tsp_hysteresis_s=2.5 on frontier_only (flag-gated!)
        node.frontier_tsp_hysteresis_s = -1.0
        node._tsp_prev_phase = "frontier_only"
        kw_def = node._tsp_hysteresis_kw("frontier_only", np.array([0.0, 0.0]))
        self.assertAlmostEqual(kw_def.get("hysteresis_s", 0.0), 2.5)

    def test_m1_view_incidence_45deg_floor_and_unknown_normal_finite_range(self):
        from view_incidence import ViewIncidence

        # 6m x 6m grid (res=0.05m): long straight wall along y=3.0 (known normal = ±y) + tiny 2x2 isolated box at (1.5, 1.5) (~known)
        grid = np.zeros((120, 120), dtype=np.int16)
        grid[60, 10:110] = 100  # long wall at y=3.0m
        grid[30:32, 30:32] = 100  # tiny 10cm x 10cm compact post at (1.5, 1.5)
        res = 0.05
        origin = (0.0, 0.0, 0.0)
        fx = 1018.552

        wall_pt = np.array([[3.0, 3.0]])
        box_pt = np.array([[1.525, 1.525]])
        # Viewer 1.0m from wall at 60 deg incidence (cos=0.50 -> fx*0.05*0.5/1.0 = 25.5 px >= 22 px, but 60 > 45 deg!)
        v_wall_60 = np.array([3.0 + 1.0 * math.sin(math.radians(60)), 3.0 - 1.0 * math.cos(math.radians(60))])
        # Viewer 1.0m from wall at 30 deg incidence (cos=0.866 -> 44.1 px >= 22 px and 30 <= 45 deg!)
        v_wall_30 = np.array([3.0 + 1.0 * math.sin(math.radians(30)), 3.0 - 1.0 * math.cos(math.radians(30))])

        # Legacy defaults (max_incidence_deg=90, unknown_normal_cos=0): accepts 60 deg wall AND returns +inf on compact post
        vi_old = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=fx)
        vi_old.update(grid, res, origin, key=1)
        self.assertTrue(bool(vi_old.keep(wall_pt, v_wall_60)[0]))
        self.assertTrue(math.isinf(float(vi_old.edge_px(box_pt, np.array([1.525, 3.8]))[0])))

        # M1 readable-only (max_incidence_deg=45, unknown_normal_cos=0.7071):
        vi_new = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=fx, max_incidence_deg=45.0, unknown_normal_cos=0.7071)
        vi_new.update(grid, res, origin, key=1)
        self.assertAlmostEqual(vi_new.cos_min, math.cos(math.radians(45.0)), places=4)
        self.assertFalse(bool(vi_new.keep(wall_pt, v_wall_60)[0]))  # 60 deg rejected even at 25.5 px!
        self.assertTrue(bool(vi_new.keep(wall_pt, v_wall_30)[0]))   # 30 deg accepted!
        # Compact post (~known): finite foreshortened edge -> rejected at 2.2m (14.9px < 22px), accepted at 1.4m (23.4px >= 22px)
        e_far = float(vi_new.edge_px(box_pt, np.array([1.525, 3.725]))[0])
        self.assertFalse(math.isinf(e_far))
        self.assertFalse(bool(vi_new.keep(box_pt, np.array([1.525, 3.725]))[0]))
        self.assertTrue(bool(vi_new.keep(box_pt, np.array([1.525, 2.925]))[0]))

    def test_m1_seen_face_exact_self_prevents_oblique_bin_bleed(self):
        from view_incidence import ViewIncidence

        node = object.__new__(da.DemoAutopilot)
        node.face_bins = 8
        node.face_strict_neighbors = True
        node.seen_face = {}
        node.view_exhausted = set()
        node.visibility = SimpleNamespace(cell_size=0.15)
        node.incidence = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=1018.552, max_incidence_deg=45.0, unknown_normal_cos=0.7071)
        # Empty field -> known=False everywhere -> _face_sector uses viewer-to-point direction v
        pt = np.array([[1.0, 1.0]])
        # Observe from 45 deg (NE, bin 1) — oblique relative to East face (0 deg, bin 0)
        viewer_ne = np.array([1.0 + 1.0, 1.0 + 1.0])
        viewer_e = np.array([1.0 + 1.4, 1.0])
        node._face_observe(pt, viewer_ne)
        # Legacy (face_exact_self=False): bin 1 bleeds into bin 0 via tol=[7,0,1] -> East wrongly marked NOT novel!
        node.face_exact_self = False
        self.assertFalse(bool(node._face_novel(pt, viewer_e)[0]))
        # M1 (face_exact_self=True): bin 1 does NOT bleed into bin 0 -> East stays NOVEL!
        node.face_exact_self = True
        self.assertTrue(bool(node._face_novel(pt, viewer_e)[0]))
        # Once actually observed head-on from East (bin 0): East becomes NOT novel!
        node._face_observe(pt, viewer_e)
        self.assertFalse(bool(node._face_novel(pt, viewer_e)[0]))

    def test_m1_arrival_face_uses_face_novel_and_45deg_cos_min(self):
        import arrival_face as af

        # Surface at (1.5, 0.0) with wall normal along -x (facing robot at origin): cos=1.0 vs oblique at 60 deg (cos=0.5)
        pose = (0.0, 0.0, math.radians(-60.0))  # looking -60 deg away from (1.5, 0)
        pts = np.array([[1.5, 0.0]])
        # Normal rotated 60 deg off ray -> cosine = 0.50
        n_oblique = np.array([[math.cos(math.radians(60.0)), math.sin(math.radians(60.0))]])
        n_headon = np.array([[-1.0, 0.0]])
        # At min_cos=0.50 (legacy): accepts oblique 60 deg patch
        self.assertIsNotNone(af.choose(pts, n_oblique, pose, 0.15, 2.3, 0.53, 4.0, 22.0, 1018.55 * 0.10, min_cos=0.50))
        # At min_cos=0.7071 (M1 45 deg): rejects oblique 60 deg patch, accepts head-on patch!
        self.assertIsNone(af.choose(pts, n_oblique, pose, 0.15, 2.3, 0.53, 4.0, 22.0, 1018.55 * 0.10, min_cos=0.7071))
        self.assertIsNotNone(af.choose(pts, n_headon, pose, 0.15, 2.3, 0.53, 4.0, 22.0, 1018.55 * 0.10, min_cos=0.7071))

    def test_m1_strikes_reject_oblique_views(self):
        from view_incidence import ViewIncidence

        grid = np.zeros((120, 120), dtype=np.int16)
        grid[60, 10:110] = 100  # long wall at y=3.0m
        res, origin = 0.05, (0.0, 0.0, 0.0)
        wall_pt = np.array([[3.0, 3.0]])
        # Oblique robot at 60 deg, 1.0m from wall
        at_60 = np.array([3.0 + 1.0 * math.sin(math.radians(60)), 3.0 - 1.0 * math.cos(math.radians(60))])

        node = object.__new__(da.DemoAutopilot)
        node.finished = False
        node.strike_limit = 2
        node.strike_occlusion_guard_enabled = True
        node.strike_max_range_m = 2.15
        node.strike_min_bearing_sep_deg = 25.0
        node.view_strikes = {}
        node.view_strike_bearings = {}
        node.view_exhausted = set()
        node.event = lambda *a, **kw: None
        node.incidence = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=1018.552, max_incidence_deg=45.0, unknown_normal_cos=0.7071)
        node.incidence.update(grid, res, origin, key=1)
        node.visibility = SimpleNamespace(
            cell_size=0.15,
            surfaces=lambda g, r, o, at: (np.array([0.0]), wall_pt),
            novel_mask=lambda pts: np.ones(len(pts), dtype=bool),
        )
        node._strike_at = at_60
        node._evaluate_strikes(grid_info=(grid, res, origin))
        # 60 deg oblique view must NOT record any strike!
        self.assertEqual(len(node.view_strikes), 0)
        # Head-on 0 deg view at 1.2m MUST record 1 strike!
        node._strike_at = np.array([3.0, 1.8])
        node._evaluate_strikes(grid_info=(grid, res, origin))
        self.assertEqual(len(node.view_strikes), 1)

    def test_v91_hybrid_normal_resolves_compact_box_and_never_returns_inf(self):
        from view_incidence import ViewIncidence

        # 6m x 6m room (res=0.05m) with a compact 30cm x 30cm box at x in [2.85, 3.15], y in [2.85, 3.15]
        grid = np.zeros((120, 120), dtype=np.int16)
        grid[57:63, 57:63] = 100
        res, origin = 0.05, (0.0, 0.0, 0.0)
        fx = 1018.552
        east_face = np.array([[3.125, 3.0]])  # East boundary cell of compact box (outward normal +x)
        open_air = np.array([[1.0, 1.0]])     # Far from any occupied cell -> must NOT be +inf!

        # Legacy structure tensor fails coherence on small compact box (known=False -> e=+inf)
        vi_old = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=fx)
        vi_old.update(grid, res, origin, key=1)
        _, known_old = vi_old.normals(east_face)
        self.assertFalse(bool(known_old[0]))
        self.assertTrue(math.isinf(float(vi_old.edge_px(east_face, np.array([4.1, 4.7]))[0])))

        # Hybrid normal (v9.1): recovers accurate +x outward normal on compact box, rejects 60 deg oblique, accepts 0 deg head-on!
        vi_hyb = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=fx, max_incidence_deg=45.0, hybrid_normal=True)
        vi_hyb.update(grid, res, origin, key=1)
        n_hyb, known_hyb = vi_hyb.normals(east_face)
        self.assertTrue(bool(known_hyb[0]))
        self.assertGreater(abs(float(n_hyb[0, 0])), 0.90)
        # 60 deg oblique viewer at 1.1m from East face -> MUST be rejected!
        v_60 = east_face[0] + 1.1 * np.array([math.cos(math.radians(60.0)), math.sin(math.radians(60.0))])
        self.assertFalse(bool(vi_hyb.keep(east_face, v_60)[0]))
        # 0 deg head-on viewer at 1.2m from East face -> MUST be accepted!
        v_0 = east_face[0] + np.array([1.2, 0.0])
        self.assertTrue(bool(vi_hyb.keep(east_face, v_0)[0]))
        # Open-air unknown cell -> e == 0.0 (never +inf!) and keep == False!
        self.assertEqual(float(vi_hyb.edge_px(open_air, np.array([2.0, 1.0]))[0]), 0.0)
        self.assertFalse(bool(vi_hyb.keep(open_air, np.array([2.0, 1.0]))[0]))

        # Verifier Case 5: before any map update (_field is None), hybrid_normal MUST fail closed (never blindly accept)!
        vi_empty = ViewIncidence(min_edge_px=22.0, marker_size=0.05, fx=fx, max_incidence_deg=45.0, hybrid_normal=True)
        self.assertFalse(bool(vi_empty.keep(east_face, v_0)[0]))


if __name__ == "__main__":
    unittest.main()
