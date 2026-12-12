"""Unit tests for alias marker suppression, structure_views safety prefilter, and planner heartbeat."""
from collections import deque
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from tf2_ros import TransformException

import autopilot_package.autopilot as ap_mod
from autopilot_package.autopilot import Autopilot
from demo_autopilot import DemoAutopilot
from marker_pulls import PullLedger
from osp_tb4.core import VisibilityPlanner
from tiered_seen import Tiers


def _make_track(xy, *, confirmed=False, closest=1.0, obs=5, q_obs=5, stamps=(100.0, 101.0), attempt_count=0):
    pt = np.array([xy[0], xy[1], 0.15], dtype=float)
    return dict(
        points=deque([pt.copy() for _ in range(obs)], maxlen=60),
        stamps=deque(list(stamps), maxlen=60),
        quality_points=deque([pt.copy() for _ in range(q_obs)], maxlen=60),
        quality_stamps=deque(list(stamps)[:q_obs] if q_obs <= len(stamps) else [stamps[-1]] * q_obs, maxlen=60),
        quality_ranges=deque([closest] * q_obs, maxlen=60),
        point_ranges=deque([closest] * obs, maxlen=60),
        normals=deque([np.array([1.0, 0.0, 0.0])], maxlen=30),
        sizes=deque([0.19], maxlen=30),
        confirmed=confirmed,
        closest=float(closest),
        quality_closest=float(closest),
        attempt_count=attempt_count,
    )


def _make_autopilot():
    n = Autopilot.__new__(Autopilot)
    n.events = []
    n.event = lambda name, **kw: n.events.append((name, kw))
    n.now = lambda: 110.0
    n.last_clock = 110.0
    n.clock_wall = 1e12
    n.started = 1.0
    n.limit = 600.0
    n.finished = False
    n.goal = None
    n.pending = False
    n.cancel_requested = False
    n.action_kind = None
    n.action_start = 0.0
    n.action_timeout = 45.0
    n.need_scan = False
    n.force_scan = False
    n.scan_is_full = False
    n.pending_structures = deque()
    n.local_views = deque()
    n.inspected_structures = []
    n.observe_until = 0.0
    n.tracks = {}
    n._suppressed_aliases = set()
    n.visited = deque(maxlen=35)
    n.observed = []
    n.attempts = {}
    n.targeting = None
    n.last_status = 110.0
    n.target_count = 3
    n.marker_reacquire = False
    n.structure_pair_retire = False
    n.irls_marker_fusion = False
    n.adaptive = False
    n.camera_k = None
    n.reacquire_height_px = None
    n.last_full_scan = -100.0
    n.timings = {}
    n.approach_cache = {}
    n._approach_cache_version = -1
    n.map_version = 1
    n.map_msg = object()
    n.visibility = VisibilityPlanner()
    n.velocity = Mock()
    n.report = Mock(return_value={"targets": []})
    n.tf_point = lambda p, source="odom", target="map": np.asarray(p, dtype=float)
    n.robot = lambda: np.array([5.5, 1.5], dtype=float)
    grid = np.zeros((100, 100), dtype=np.int16)
    n.grid_info = lambda: (grid, 0.1, (0.0, 0.0, 0.0))
    n.navigate = Mock()
    n.cancel = Mock()
    n.send = Mock()
    return n


class AliasSuppressionTests(unittest.TestCase):
    def test_run5_alias_within_35cm_suppressed_and_logged_once(self):
        n = _make_autopilot()
        # Run 5: ID 23 confirmed at (7.048, 1.475) (60 obs, closest=0.952m);
        # unconfirmed ID 7 at (6.978, 1.755) (~0.289m away, closest=2.245m).
        n.tracks[23] = _make_track((7.048, 1.475), confirmed=True, closest=0.952, obs=60, q_obs=60)
        n.tracks[7] = _make_track((6.978, 1.755), confirmed=False, closest=2.245, obs=18, q_obs=13)
        self.assertTrue(n._is_confirmed_alias(7))
        self.assertTrue(n._is_confirmed_alias(7))
        self.assertFalse(n._is_confirmed_alias(23))
        suppressed_events = [kw for name, kw in n.events if name == "alias_suppressed"]
        self.assertEqual(len(suppressed_events), 1)
        self.assertEqual(suppressed_events[0]["id"], 7)
        self.assertEqual(suppressed_events[0]["confirmed_id"], 23)
        self.assertAlmostEqual(suppressed_events[0]["dist_m"], 0.289, delta=0.002)

    def test_non_suppression_over_35cm_and_thresholds(self):
        n = _make_autopilot()
        n.tracks[23] = _make_track((7.048, 1.475), confirmed=True, closest=0.952, obs=60, q_obs=60)
        # 0.36m away -> never suppressed regardless of closest/obs count.
        n.tracks[8] = _make_track((7.048 + 0.36, 1.475), confirmed=False, closest=3.5, obs=5, q_obs=0)
        self.assertFalse(n._is_confirmed_alias(8))
        # Within 0.35m, low quality count (<20) on confirmed and closest diff <= 0.30 -> not suppressed.
        n.tracks[24] = _make_track((2.0, 2.0), confirmed=True, closest=1.0, obs=5, q_obs=5)
        n.tracks[9] = _make_track((2.2, 2.0), confirmed=False, closest=1.25, obs=5, q_obs=5)
        self.assertFalse(n._is_confirmed_alias(9))
        # Closest diff > 0.30 triggers suppression even with <20 quality points.
        n.tracks[9]["closest"] = 1.35
        self.assertTrue(n._is_confirmed_alias(9))
        # Quality points >= 20 on confirmed suppresses even if unconfirmed closest is smaller.
        n.tracks[25] = _make_track((4.0, 4.0), confirmed=True, closest=1.5, obs=20, q_obs=20)
        n.tracks[10] = _make_track((4.2, 4.0), confirmed=False, closest=1.1, obs=5, q_obs=5)
        self.assertTrue(n._is_confirmed_alias(10))
        # Already confirmed track within 0.35m of another confirmed track is never suppressed.
        n.tracks[11] = _make_track((4.1, 4.0), confirmed=True, closest=3.0, obs=5, q_obs=5)
        self.assertFalse(n._is_confirmed_alias(11))

    def test_tf_point_mapping_used_for_alias_distance(self):
        n = _make_autopilot()
        # In odom, tracks are 1.0m apart, but tf_point maps them 0.20m apart in map.
        n.tracks[23] = _make_track((1.0, 1.0), confirmed=True, closest=0.9, obs=25, q_obs=25)
        n.tracks[7] = _make_track((2.0, 1.0), confirmed=False, closest=2.2, obs=6, q_obs=6)
        n.tf_point = lambda p, source="odom", target="map": np.array([7.0 if p[0] < 1.5 else 7.2, 1.5, 0.2])
        self.assertTrue(n._is_confirmed_alias(7))

    def test_tick_skips_alias_and_inspects_far_candidate(self):
        n = _make_autopilot()
        n.tracks[23] = _make_track((7.048, 1.475), confirmed=True, closest=0.952, obs=60, q_obs=60)
        n.tracks[7] = _make_track((6.978, 1.755), confirmed=False, closest=2.245, obs=18, q_obs=13, stamps=(108.0, 109.5))
        n.tracks[42] = _make_track((3.0, 3.0), confirmed=False, closest=2.5, obs=6, q_obs=6, stamps=(108.0, 109.0))
        n.approach = Mock(return_value=np.array([2.0, 3.0]))
        n.tick()
        inspections = [kw["id"] for name, kw in n.events if name == "inspection"]
        self.assertEqual(inspections, [42])
        self.assertEqual([kw["id"] for name, kw in n.events if name == "alias_suppressed"], [7])
        n.navigate.assert_called_once()
        # Confirming 42 within 0.35m never suppresses it; if 7 was alone after 23, tick does not inspect 7.
        n.tracks.pop(42)
        n.goal = n.pending = False
        n.navigate.reset_mock()
        n.events.clear()
        with patch.object(ap_mod, "frontier_goals", return_value=[]), patch.object(ap_mod, "coverage_goals", return_value=[]):
            n.tick()
        self.assertFalse(any(name == "inspection" for name, _ in n.events))
        self.assertFalse(any(name == "alias_suppressed" for name, _ in n.events))
        n.navigate.assert_not_called()

    def test_reacquire_tracks_skips_alias_keeps_far(self):
        n = _make_autopilot()
        n.tracks[23] = _make_track((7.048, 1.475), confirmed=True, closest=0.952, obs=60, q_obs=60)
        n.tracks[7] = _make_track((6.978, 1.755), confirmed=False, closest=2.245, obs=18, q_obs=13, stamps=(109.5,))
        n.tracks[42] = _make_track((2.5, 2.5), confirmed=False, closest=1.9, obs=6, q_obs=6, stamps=(109.0,))
        got = n._reacquire_tracks()
        self.assertEqual(got, [42])
        self.assertEqual([kw["id"] for name, kw in n.events if name == "alias_suppressed"], [7])

    def test_marker_pull_and_prioritize_marker_skip_alias_and_keep_far(self):
        grid = np.zeros((100, 100), dtype=np.int8)
        events = []
        node = SimpleNamespace(
            marker_pull=True,
            pulls=PullLedger(),
            too_high_skip=set(),
            excluded_marker_id=-1,
            target_count=3,
            started=1.0,
            limit=600.0,
            map_msg=object(),
            rec=None,
            perimeter_guard_hold=False,
            goal=None,
            pending=False,
            cancel_requested=False,
            action_kind="explore",
            observe_until=0.0,
            force_scan=False,
            step_left=0.0,
            step_timer=None,
            plan={"waypoints": []},
            sweep_queue=[],
            surface_route=None,
            tracks={
                23: _make_track((7.048, 1.475), confirmed=True, closest=0.952, obs=60, q_obs=60, stamps=(95.0,)),
                7: _make_track((6.978, 1.755), confirmed=False, closest=2.245, obs=18, q_obs=13, stamps=(100.0,)),
            },
            now=lambda: 100.1,
            _pose=lambda: (7.0, 2.5, -math.pi / 2),
            robot=lambda: (7.0, 2.5),
            tf_point=lambda p: np.asarray(p, dtype=float),
            point_estimate=lambda t: np.median(t["points"], axis=0),
            grid_info=lambda: (grid, 0.1, (0.0, 0.0, 0.0)),
            measured=lambda name, fn: fn(),
            _allowed=lambda p: (True, None),
            blocked=SimpleNamespace(blocks=lambda p: False),
            event=lambda name, **kw: events.append((name, kw)),
            _publish_plan=Mock(),
            _end_furniture_dwell=Mock(),
            _end_perimeter_dwell=Mock(),
            navigate=Mock(),
            cancel=Mock(),
        )
        node._near_marker_in_view = lambda mid, now: DemoAutopilot._near_marker_in_view(node, mid, now)
        node._marker_pull = lambda *a, **kw: DemoAutopilot._marker_pull(node, *a, **kw)

        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([5.5, 2.0]), 1.3)):
            self.assertIsNone(DemoAutopilot._marker_pull(node, grid, 0.1, (0.0, 0.0, 0.0), (5.0, 2.0)))
            self.assertFalse(DemoAutopilot._prioritize_marker(node))
            # Add a non-alias marker > 0.35m away -> selected!
            node.tracks[42] = _make_track((3.0, 3.0), confirmed=False, closest=2.4, obs=6, q_obs=6, stamps=(99.0,))
            pull = DemoAutopilot._marker_pull(node, grid, 0.1, (0.0, 0.0, 0.0), (5.0, 2.0))
            self.assertIsNotNone(pull)
            self.assertEqual(pull[0], 42)
            node._next_marker_check = 0.0
            self.assertTrue(DemoAutopilot._prioritize_marker(node))
            self.assertEqual(node.pull_choice[0], 42)


class StructureViewsSafetyPrefilterTests(unittest.TestCase):
    def _setup_structure_node(self, raw_views, *, pair_retire=True):
        n = _make_autopilot()
        n.structure_pair_retire = pair_retire
        n.scan_clearance = 0.4
        n.virtual_clearance = 0.45
        n.tracks[23] = _make_track((5.0, 5.0), confirmed=True, closest=0.95, obs=25, q_obs=25)
        n.pending_structures.append(23)
        n._goal_mask = lambda pts, grid, res, origin, sc, vc, soft=False: np.ones(len(pts), dtype=bool)
        return n, np.array([5.0, 5.0]), raw_views

    def test_goal_mask_filters_unsafe_view_and_preserves_pair_retire_when_two_remain(self):
        raw_views = [
            (np.array([5.0, 3.6]), np.array([5.0, 4.5])),  # unsafe (virtual obstacle / raised)
            (np.array([6.4, 5.0]), np.array([5.5, 5.0])),  # safe
            (np.array([3.6, 5.0]), np.array([4.5, 5.0])),  # safe
        ]
        n, centre, _ = self._setup_structure_node(raw_views, pair_retire=True)
        n._goal_mask = lambda pts, grid, res, origin, sc, vc, soft=False: (
            (np.asarray(pts)[:, 1] > 4.0) if soft else np.ones(len(pts), dtype=bool)
        )
        with patch.object(ap_mod, "structure_viewpoints", return_value=(centre, raw_views)):
            n.tick()
        sv_events = [kw for name, kw in n.events if name == "structure_views"]
        self.assertEqual(len(sv_events), 1)
        self.assertEqual(sv_events[0]["count"], 2)
        n.navigate.assert_called_once()
        dispatched_xy = n.navigate.call_args.args[0]
        np.testing.assert_allclose(dispatched_xy, [6.4, 5.0])
        self.assertEqual(len(n.local_views), 1)
        np.testing.assert_allclose(n.local_views[0][0], [3.6, 5.0])

    def test_tier_clear_keeps_opposite_side_and_blocks_raised_endpoint(self):
        raw_views = [
            (np.array([7.0, 1.5]), np.array([6.0, 1.5])),  # opposite side: chord crosses box, endpoint clear
            (np.array([6.3, 1.5]), np.array([6.0, 1.5])),  # endpoint within clearance+diag of raised (6.2, 1.5)
            (np.array([5.5, 3.0]), np.array([5.5, 2.0])),  # clear
        ]
        n, centre, _ = self._setup_structure_node(raw_views, pair_retire=True)
        n.robot = lambda: np.array([5.5, 1.5])
        t = Tiers.__new__(Tiers)
        t.tier, t.all_tiers, t.clearance, t.max_z = 1, False, 0.25, 0.0
        t._cell_version, t._centres = None, None
        n.tiers = t
        n.raised = SimpleNamespace(cell=0.1, version=1, world_cells=lambda: np.array([[6.2, 1.5]]))
        with patch.object(ap_mod, "structure_viewpoints", return_value=(centre, raw_views)):
            n.tick()
        sv_events = [kw for name, kw in n.events if name == "structure_views"]
        self.assertEqual(len(sv_events), 1)
        self.assertEqual(sv_events[0]["count"], 2)
        np.testing.assert_allclose(n.navigate.call_args.args[0], [7.0, 1.5])
        self.assertEqual(len(n.local_views), 1)
        np.testing.assert_allclose(n.local_views[0][0], [5.5, 3.0])

    def test_zero_remaining_views_guards_cleanly(self):
        raw_views = [(np.array([5.0, 3.6]), np.array([5.0, 4.5]))]
        n, centre, _ = self._setup_structure_node(raw_views, pair_retire=True)
        n._goal_mask = lambda pts, *a, **kw: np.zeros(len(pts), dtype=bool)
        with (patch.object(ap_mod, "structure_viewpoints", return_value=(centre, raw_views)),
              patch.object(ap_mod, "frontier_goals", return_value=[]),
              patch.object(ap_mod, "coverage_goals", return_value=[])):
            n.tick()
        self.assertFalse(n.local_views)
        self.assertFalse(any(name == "structure_views" for name, _ in n.events))
        n.navigate.assert_not_called()

    def test_tiers_active_with_raised_none_does_not_drop_all_views(self):
        raw_views = [
            (np.array([6.4, 5.0]), np.array([5.5, 5.0])),
            (np.array([3.6, 5.0]), np.array([4.5, 5.0])),
        ]
        n, centre, _ = self._setup_structure_node(raw_views, pair_retire=True)
        t = Tiers.__new__(Tiers)
        t.tier, t.all_tiers, t.clearance, t.max_z = 1, False, 0.25, 0.0
        n.tiers = t
        n.raised = None
        with patch.object(ap_mod, "structure_viewpoints", return_value=(centre, raw_views)):
            n.tick()
        sv_events = [kw for name, kw in n.events if name == "structure_views"]
        self.assertEqual(sv_events[0]["count"], 2)

    def test_real_goal_mask_filters_virtual_and_raised_obstacles(self):
        n = DemoAutopilot.__new__(DemoAutopilot)
        n.events = []
        n.event = lambda name, **kw: n.events.append((name, kw))
        n.now = lambda: 110.0
        n.last_clock, n.clock_wall = 110.0, 1e12
        n.started, n.limit, n.finished = 1.0, 600.0, False
        n.goal, n.pending, n.cancel_requested = None, False, False
        n.action_kind, n.action_start, n.action_timeout = None, 0.0, 45.0
        n.need_scan = n.force_scan = n.scan_is_full = False
        n.pending_structures = deque([23])
        n.local_views = deque()
        n.inspected_structures = []
        n.observe_until = 0.0
        n.tracks = {23: _make_track((5.0, 5.0), confirmed=True, closest=0.95, obs=25, q_obs=25)}
        n._suppressed_aliases = set()
        n.visited = deque(maxlen=35)
        n.observed = []
        n.attempts = {}
        n.targeting = None
        n.last_status = 110.0
        n.target_count = 3
        n.marker_reacquire = False
        n.structure_pair_retire = True
        n.irls_marker_fusion = False
        n.adaptive = False
        n.camera_k = None
        n.reacquire_height_px = None
        n.last_full_scan = -100.0
        n.timings = {}
        n.approach_cache = {}
        n._approach_cache_version = -1
        n.map_version = 1
        n.map_msg = object()
        n.visibility = VisibilityPlanner()
        n.velocity = Mock()
        n.report = Mock(return_value={"targets": []})
        n.tf_point = lambda p, source="odom", target="map": np.asarray(p, dtype=float)
        n.robot = lambda: np.array([2.0, 2.0], dtype=float)
        grid = np.zeros((100, 100), dtype=np.int16)
        n.grid_info = lambda: (grid, 0.1, (0.0, 0.0, 0.0))
        n.navigate = Mock()
        n.cancel = Mock()
        n.send = Mock()
        # DemoAutopilot _goal_mask dependencies
        n.scan_clearance = 0.40
        n.virtual_clearance = 0.45
        n._clear_cache = n._raised_cache = None
        n.bumps = [[(5.0, 3.6)]]  # virtual obstacle right at first candidate (5.0, 3.6)
        n.room_ring_pts = []
        n.bump_walls = None
        n.room_reg = None
        n.room_scope = ""
        n.prior_dir = ""
        n.fast_escape = False
        n.bumper_escape = None
        n.blocked = SimpleNamespace(zones=[])
        n.raised = SimpleNamespace(cell=0.1, version=1, cells={(50, 36)})
        n.tiers = None
        raw_views = [
            (np.array([5.0, 3.6]), np.array([5.0, 4.5])),  # blocked by virtual obstacle
            (np.array([6.4, 5.0]), np.array([5.5, 5.0])),  # safe
            (np.array([3.6, 5.0]), np.array([4.5, 5.0])),  # safe
        ]
        with patch.object(ap_mod, "structure_viewpoints", return_value=(np.array([5.0, 5.0]), raw_views)):
            Autopilot.tick(n)
        sv_events = [kw for name, kw in n.events if name == "structure_views"]
        self.assertEqual(len(sv_events), 1)
        self.assertEqual(sv_events[0]["count"], 2)
        np.testing.assert_allclose(n.navigate.call_args.args[0], [6.4, 5.0])


class PlannerHeartbeatTests(unittest.TestCase):
    def _make_demo_node(self):
        n = DemoAutopilot.__new__(DemoAutopilot)
        n.events = []
        n.event = lambda name, **kw: n.events.append((name, kw))
        n.started = 1.0
        n.limit = 600.0
        n.finished = False
        n.now = lambda: 50.0
        n._pose = lambda: (2.0, 2.0, 0.0)
        n.measured = lambda name, fn: fn()
        n.blocked = SimpleNamespace(blocks=lambda xy: False, filter=lambda pts: pts, zones=[])
        n._allowed = lambda pts: np.ones(len(np.atleast_2d(pts)), dtype=bool)
        n._restricting = lambda: False
        n._in_room = lambda pts: pts
        n._off_raised = lambda items, key=lambda x: x: items
        n._prefer_interior = lambda cands, key=lambda x: x: cands
        n._view_eligible = lambda g, r, o: None
        n._prefilter_active = lambda: False
        n.marker_pull = False
        n.perimeter = None
        n.batch = None
        n.tiers = None
        n.end_filter = None
        n.furniture_ends = None
        n.face_coverage = False
        n.route_rings = ()
        n.tracks = {}
        n.target_count = 3
        n.visibility = VisibilityPlanner(max_range=3.0)
        n.frontier_streak = 0
        n.global_every = 0
        n.global_after = 90.0
        n.global_min_gain = 15
        n.local_radius = 3.0
        n.local_max_streak = 3
        n.local_min_gain = 4
        n.local_streak = 0
        n.tsp_exploration = True
        n.tsp_local_radius = 5.0
        n.tsp_local_max_streak = 3
        n.tsp_frontier_only = False
        n.tsp_local_first = False
        n.tsp_coverage = True
        n.travel_speed = 0.30
        n.max_w = 0.50
        n.exec_beat = 100.0
        n.exec_resume = -1.0
        n.odom_wall = 99.9
        n._tick_stall_logged = False
        return n

    def test_heartbeat_called_before_and_after_all_heavy_planners(self):
        n = self._make_demo_node()
        grid = np.zeros((40, 40), dtype=np.int16)
        res, origin, robot = 0.1, (0.0, 0.0, 0.0), np.array([2.0, 2.0])
        n.surface_route = SimpleNamespace(
            choice=None,
            due=lambda *a: True,
            rank=Mock(return_value=[]),
            stats={"survey_mode": "test"},
        )
        n._exec_heartbeat = Mock()
        n.now = lambda: 100.0
        with (patch("demo_autopilot.frontier_goals_outside", return_value=[np.array([3.0, 3.0]), np.array([1.0, 3.0])]),
              patch("demo_autopilot.local_camera_views", return_value=[(1.0, np.array([2.5, 2.5]), 0.8, 10)]),
              patch("demo_autopilot.plan_tsp_order", return_value=([dict(xy=np.array([2.5, 2.5]), kind="local_view", extra=(np.array([2.5, 2.5]), 0.8, 10))], dict(k=2, tour_cost_s=5.0, greedy_cost_s=6.0, saved_s=1.0, solve_ms=10.0)))):
            # 1) surface_route.rank + global_view_planning (returns early once global view found)
            n.global_every = 1
            n.frontier_streak = 1
            n._frontier_then_local(grid, res, origin, robot, [])
            self.assertEqual(n._exec_heartbeat.call_count, 4)

            # 2) surface_route.rank + local_view_planning + tsp_plan (frontier_local)
            n._exec_heartbeat.reset_mock()
            n.global_every = 0
            n._frontier_then_local(grid, res, origin, robot, [])
            self.assertEqual(n._exec_heartbeat.call_count, 6)

        # 3) viewpoint_goals (coverage tsp_plan) and _order_frontiers_tsp
        n._exec_heartbeat.reset_mock()
        n.v13_frontier_goals = Mock()
        n._prefilter_active = lambda: True
        n._eligible_first = lambda fn, g, r, o: fn(None)
        with patch("demo_autopilot.v13") as fake_v13:
            fake_v13.coverage_goals = Mock()
            n._install_candidate_filter()
            with (patch("demo_autopilot.camera_view_goals", return_value=[np.array([2.5, 2.0]), np.array([2.0, 2.5])]),
                  patch("demo_autopilot.plan_tsp_order", return_value=([dict(xy=np.array([2.5, 2.0]), kind="coverage")], dict(k=2, tour_cost_s=5.0, greedy_cost_s=6.0, saved_s=1.0, solve_ms=5.0)))):
                n.visibility.goals(grid, res, origin, robot, ())
        self.assertEqual(n._exec_heartbeat.call_count, 2)

        n._exec_heartbeat.reset_mock()
        with patch("demo_autopilot.plan_tsp_order", return_value=([dict(xy=np.array([3.0, 3.0]), kind="frontier")], dict(k=2, tour_cost_s=5.0, greedy_cost_s=6.0, saved_s=1.0, solve_ms=5.0))):
            n._order_frontiers_tsp(grid, res, origin, robot, [np.array([3.0, 3.0]), np.array([1.0, 3.0])], "frontier_only")
        self.assertEqual(n._exec_heartbeat.call_count, 2)

    def test_planning_burst_keeps_robot_online_while_real_outage_detected(self):
        n = self._make_demo_node()
        clock = [100.0]
        n.exec_beat = 100.0
        n.odom_wall = 99.9
        n.exec_resume = -1.0
        n.surface_route = SimpleNamespace(choice=None, due=lambda *a: True, stats={"survey_mode": "test"})

        def slow_rank(*a):
            clock[0] += 0.40
            return []

        def slow_views(*a, **kw):
            clock[0] += 0.45
            return [(1.0, np.array([2.5, 2.5]), 0.8, 10)]

        def slow_tsp(*a, **kw):
            clock[0] += 0.40
            return ([dict(xy=np.array([2.5, 2.5]), kind="local_view", extra=(np.array([2.5, 2.5]), 0.8, 10))],
                    dict(k=2, tour_cost_s=5.0, greedy_cost_s=6.0, saved_s=1.0, solve_ms=400.0))

        n.surface_route.rank = slow_rank
        # Cumulative 1.25s planning burst across sub-0.5s stages inside tick() (odom stalled since 99.9, >2.0s if +0.9s before).
        n.odom_wall = 99.0
        with (patch("demo_autopilot.time.monotonic", side_effect=lambda: clock[0]),
              patch("demo_autopilot.frontier_goals_outside", return_value=[np.array([3.0, 3.0]), np.array([1.0, 3.0])]),
              patch("demo_autopilot.local_camera_views", side_effect=slow_views),
              patch("demo_autopilot.plan_tsp_order", side_effect=slow_tsp)):
            n._tick_beat0 = 100.0
            n._tick_stall_logged = False
            try:
                n._frontier_then_local(np.zeros((40, 40), np.int16), 0.1, (0.0, 0.0, 0.0), np.array([2.0, 2.0]), [])
            finally:
                n._tick_beat0 = None
            self.assertGreater(n.exec_resume, 100.5)
            # Right after burst (clock[0] == 101.25, odom_wall == 99.0 -> 2.25s > 2.0s!), must NOT falsely go offline.
            self.assertFalse(n._robot_offline())

            # Genuine /odom outage while executor is responsive must still report offline.
            clock[0] = 104.0
            n.exec_beat = 103.95
            self.assertTrue(n._robot_offline())


class DirectApproachPreemptTests(unittest.TestCase):
    def _make_prioritize_node(self, *, approach_result=np.array([3.0, 2.0]), attempts=None, attempt_count=0):
        grid = np.zeros((100, 100), dtype=np.int8)
        events = []
        node = SimpleNamespace(
            marker_pull=True,
            pulls=PullLedger(),
            too_high_skip=set(),
            excluded_marker_id=-1,
            target_count=3,
            started=1.0,
            limit=600.0,
            map_msg=object(),
            rec=None,
            perimeter_guard_hold=False,
            goal=None,
            pending=False,
            cancel_requested=False,
            action_kind="explore",
            observe_until=0.0,
            force_scan=False,
            step_left=0.0,
            step_timer=None,
            plan={"waypoints": []},
            sweep_queue=[],
            surface_route=None,
            attempts={} if attempts is None else attempts,
            tracks={
                42: _make_track((5.0, 2.0), confirmed=False, closest=2.6, obs=6, q_obs=2,
                                stamps=(99.0, 100.0), attempt_count=attempt_count),
            },
            now=lambda: 100.1,
            _pose=lambda: (2.0, 2.0, 0.0),
            robot=lambda: np.array([2.0, 2.0], dtype=float),
            tf_point=lambda p: np.asarray(p, dtype=float),
            point_estimate=lambda t: np.median(t["points"], axis=0),
            grid_info=lambda: (grid, 0.1, (0.0, 0.0, 0.0)),
            measured=lambda name, fn: fn(),
            _allowed=lambda p: (True, None),
            blocked=SimpleNamespace(blocks=lambda p: False),
            event=lambda name, **kw: events.append((name, kw)),
            _publish_plan=Mock(),
            _end_furniture_dwell=Mock(),
            _end_perimeter_dwell=Mock(),
            navigate=Mock(),
            cancel=Mock(),
            target_view=Mock(return_value=(np.array([5.0, 2.0, 0.15]), np.array([-1.0, 0.0]), 1.3, 0.0)),
            approach=Mock(return_value=approach_result),
        )
        node._near_marker_in_view = lambda mid, now: DemoAutopilot._near_marker_in_view(node, mid, now)
        node._marker_pull = lambda *a, **kw: DemoAutopilot._marker_pull(node, *a, **kw)
        return node, events

    def test_direct_approach_skips_marker_pull_when_not_busy(self):
        node, _ = self._make_prioritize_node(approach_result=np.array([3.8, 2.0]))
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)):
            self.assertFalse(DemoAutopilot._prioritize_marker(node))
        self.assertIsNone(getattr(node, "pull_choice", None))
        self.assertIsNone(getattr(node, "_priority_marker", None))
        node.approach.assert_called_once()
        node.navigate.assert_not_called()
        node._end_furniture_dwell.assert_not_called()

    def test_marker_pull_triggers_when_approach_returns_none(self):
        node, _ = self._make_prioritize_node(approach_result=None)
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node))
        self.assertEqual(node.pull_choice[0], 42)
        node.approach.assert_called_once()
        node.navigate.assert_called_once()

    def test_cancel_then_direct_approach_avoids_pull_and_dispatches_approach(self):
        n = _make_autopilot()
        n.marker_pull = True
        n.pulls = PullLedger()
        n.too_high_skip = set()
        n.excluded_marker_id = -1
        n.rec = None
        n.perimeter_guard_hold = False
        n.step_left = 0.0
        n.step_timer = None
        n.plan = {"waypoints": []}
        n.sweep_queue = []
        n.surface_route = None
        n.blocked = SimpleNamespace(blocks=lambda p: False)
        n._allowed = lambda p: (True, None)
        n._pose = lambda: (2.0, 2.0, 0.0)
        n._publish_plan = Mock()
        n._end_furniture_dwell = Mock()
        n._end_perimeter_dwell = Mock()
        n._near_marker_in_view = lambda mid, now: DemoAutopilot._near_marker_in_view(n, mid, now)
        n._marker_pull = lambda *a, **kw: DemoAutopilot._marker_pull(n, *a, **kw)
        n.now = lambda: 137.1
        n.goal = Mock()
        n.action_kind = "coverage"
        n.action_start = 130.0
        n.tracks[7] = _make_track((5.0, 2.0), confirmed=False, closest=2.6, obs=6, q_obs=2, stamps=(136.0, 137.0))
        n.approach = Mock(return_value=np.array([3.8, 2.0]))

        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)):
            # Tick 1 (busy): cancels active coverage goal and queues priority marker 7.
            self.assertTrue(DemoAutopilot._prioritize_marker(n))
            n.cancel.assert_called_once()
            self.assertEqual(n._priority_marker[0], 7)

            # Cancel completes -> Tick 2 (not busy): _prioritize_marker yields to direct approach.
            n.goal = None
            n.pending = False
            n.now = lambda: 137.25
            self.assertFalse(DemoAutopilot._prioritize_marker(n))
            self.assertIsNone(n.pull_choice)
            self.assertIsNone(n._priority_marker)
            n.navigate.assert_not_called()

            # super().tick() immediately dispatches approach with zero marker_pull detour.
            n.tick()
            n.navigate.assert_called_once()
            self.assertEqual(n.navigate.call_args.args[2], "approach")
            self.assertEqual([kw["id"] for name, kw in n.events if name == "inspection"], [7])

    def test_transform_exception_and_exhausted_attempts_fall_back_to_pull(self):
        # TransformException in target_view -> falls back to marker_pull.
        node, _ = self._make_prioritize_node()
        node.target_view = Mock(side_effect=TransformException("no tf"))
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node))
        self.assertEqual(node.pull_choice[0], 42)
        node.navigate.assert_called_once()

        # Exhausted attempts (attempt_count=3 and no newer observation) -> super().tick() won't inspect, so pull runs.
        node2, _ = self._make_prioritize_node(attempts={42: 100.0}, attempt_count=3)
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node2))
        node2.approach.assert_not_called()
        self.assertEqual(node2.pull_choice[0], 42)

    def test_marker_reacquire_precheck_matches_reacquire_availability(self):
        node, _ = self._make_prioritize_node()
        node.marker_reacquire = True
        node.camera_k = np.array([[509.0, 0.0, 320.0], [0.0, 509.0, 194.0], [0.0, 0.0, 1.0]])
        node.reacquire_height_px = 360
        node._reacquire_tracks = lambda: [42]

        with (patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)),
              patch.object(ap_mod, "reacquire_view", return_value=(np.array([3.8, 2.0]), 1.8))):
            self.assertFalse(DemoAutopilot._prioritize_marker(node))
        self.assertIsNone(getattr(node, "pull_choice", None))
        self.assertNotIn("reacquire_after", node.tracks[42])
        node.navigate.assert_not_called()

        # When reacquire_view cannot act and track is in planned_ids, marker_pull still dispatches.
        node._next_marker_check = 0.0
        with (patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)),
              patch.object(ap_mod, "reacquire_view", return_value=None)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node))
        self.assertEqual(node.pull_choice[0], 42)
        node.navigate.assert_called_once()

    def test_direct_inspection_ready_guards_attempts_distance_and_framing(self):
        # (1) Prior attempt_count >= 1 falls back to marker_pull.
        node1, _ = self._make_prioritize_node(attempt_count=1)
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.0, 2.0]), 1.0)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node1))
        node1.approach.assert_not_called()
        self.assertEqual(node1.pull_choice[0], 42)

        # (2) Provisional far sighting (> 3.0 m) without quality_points falls back to marker_pull.
        node2, _ = self._make_prioritize_node()
        node2.tracks[42] = _make_track((5.6, 2.0), confirmed=False, closest=3.6, obs=6, q_obs=0, stamps=(99.0, 99.5, 100.0))
        node2.target_view = Mock(return_value=(np.array([5.6, 2.0, 0.15]), np.array([-1.0, 0.0]), 1.3, 0.0))
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([4.6, 2.0]), 1.0)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node2))
        node2.approach.assert_not_called()

        # (3) Elevated marker whose standoff fails framing_distance falls back to marker_pull.
        node3, _ = self._make_prioritize_node()
        node3.real_framing = True
        node3.camera_k = np.array([[923.0, 0.0, 640.0], [0.0, 923.0, 360.0], [0.0, 0.0, 1.0]])
        node3.camera_height_px = 720
        node3.tracks[42] = _make_track((4.2, 2.0), confirmed=False, closest=2.2, obs=6, q_obs=2, stamps=(99.0, 100.0))
        node3.target_view = Mock(return_value=(np.array([4.2, 2.0, 0.72]), np.array([-1.0, 0.0]), 1.3, 0.0))
        with patch("demo_autopilot.marker_pull_goal", return_value=(np.array([3.6, 2.0]), 1.0)):
            self.assertTrue(DemoAutopilot._prioritize_marker(node3))
        node3.approach.assert_not_called()

    def test_result_confirmed_marker_pull_clears_need_scan_when_not_forced(self):
        n = _make_autopilot()
        n.__class__ = DemoAutopilot
        n.follow_path_handoff = None
        n.perimeter_goal = None
        n.perimeter = SimpleNamespace(active=False)
        n.perimeter_scan = False
        n.cancel_requested = False
        n.prog_cancelled = False
        n.action_kind = "explore"
        n.action_start = 95.0
        n.action_timeout = 45.0
        n.goal_start_xy = (2.0, 2.0)
        n.goal_xy = (4.0, 2.0)
        n.fast_escape = False
        n.rec = None
        n.blocked = SimpleNamespace(zones=[], add=Mock(), filter=lambda x: x)
        n.instant_aborts = 0
        n.stuck = SimpleNamespace(failed=Mock())
        n.pulls = SimpleNamespace(active=(42, np.array([4.0, 2.0])), finished=Mock(return_value="arrived"))
        n.tracks[42] = _make_track((5.0, 2.0), confirmed=True)
        n.force_scan = False
        n.need_scan = True
        n.visits = None
        n.transit = None
        n.weak_holder = None
        n.furniture_goal = None
        n.face_goal = False
        n.sweep_queue = []
        n.scan_policy = "full"
        n.strike_limit = 0
        n.scan_repositions = 0
        n.repos_max = 0
        n._robot_offline = lambda: False
        n._robot_spot_blocked = lambda *a, **kw: False
        n._surface_route_result = lambda s, c: False
        n._pose = lambda: (4.0, 2.0, 0.0)
        n.now = lambda: 100.0
        future = SimpleNamespace(result=lambda: SimpleNamespace(status=4, result=SimpleNamespace(error_code=0)))

        def _super_result(self_arg, fut):
            self_arg.need_scan = True

        with patch.object(Autopilot, "result", _super_result):
            DemoAutopilot.result(n, future)
        self.assertFalse(n.need_scan)
        self.assertFalse(any(name == "marker_priority_dwell" for name, _ in n.events))


if __name__ == "__main__":
    unittest.main()
