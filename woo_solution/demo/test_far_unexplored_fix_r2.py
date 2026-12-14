"""Regression cases from the second independent review of 9e8a6238. No ROS actions are sent."""
import math
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import demo_autopilot as demo
import numpy as np
import pytest
import test_field_v43_demo_flex as flex
import test_v11a9_reliability as reliability
from blocked_zones import BlockedZones
from far_unexplored_guard import RegionGuard
from nflb_sweep import NflbPose, NflbSweepPlanner
from osp_tb4.core import world_to_cell
from test_far_unexplored_fix_f import dispatch, synthetic_observation, timed_camera
from test_far_unexplored_fix_send import proposal, withdrawn
from test_far_unexplored_fix_zones import (
    GOAL,
    INDEPENDENT,
    NEIGHBOR,
    advance,
    controller_failure,
    failure_scene,
    idle_relax,
)
from test_far_unexplored_guard import compare

# Run 20261214_213440: the rejected locker IDs 1 and 80 lie 0.09061 degrees apart.
FIRST = math.radians(22.718506482463138)
SECOND = math.radians(22.627895733690004)
TOWARDS = (math.cos(FIRST), math.sin(FIRST))
PLANNED = FIRST + math.radians(12)


def use_first_heading(tmp_path, used_t):
    n = timed_camera(tmp_path)
    synthetic_observation(n, 1, 100., FIRST)
    n.now = lambda: used_t
    n.get_clock().now().nanoseconds = round(used_t * 1e9)
    assert dispatch(n, TOWARDS, PLANNED) == pytest.approx(PLANNED - math.radians(5))
    assert not n._far_bearings.rays
    n.navigate = Mock()  # camera() traps a goal sent from inside the observation callback
    n.pending, n.goal, n.action_kind = False, None, None
    return n


@pytest.mark.parametrize(("used_t", "second_stamp", "watched"), [
    (100.3, 100.6, True), (110., 111.98, True), (110., 111.995, True),
    (110., 112.1, True), (110., 121.98, True), (110., 122.1, False),
], ids=["0.31s", "1.99s", "2.005s", "2.11s", "11.99s", "12.11s"])
def test_f2r2_other_id_on_a_used_heading_is_dropped_for_twelve_seconds_from_use(
        tmp_path, used_t, second_stamp, watched):
    n = use_first_heading(tmp_path, used_t)
    synthetic_observation(n, 80, second_stamp, SECOND)  # handled 10 ms after its exposure
    n.navigate.assert_not_called()
    assert n.now() == pytest.approx(second_stamp + .01)
    dropped = [e["conflicting_ids"] for e in n.events if e["event"] == "far_bearing_conflict_dropped"]
    registered = list(n._far_bearings.rays)
    second_turn = dispatch(n, TOWARDS, PLANNED) - PLANNED
    if watched:
        assert dropped == [[1]] and not registered
        assert len(n._far_bearings.quarantine) == 2
        assert second_turn == pytest.approx(0., abs=1e-9)
    else:
        assert not dropped and registered == [80] and not n._far_bearings.quarantine
        assert second_turn == pytest.approx(-math.radians(5))


def test_f2r2_use_restarts_the_watch_without_extending_the_single_adjustment(tmp_path):
    n = use_first_heading(tmp_path, 110.)
    guard = n._far_bearings
    assert guard.history == [(1, pytest.approx(FIRST), 110.)]
    assert guard.yaw(n, TOWARDS, PLANNED) == PLANNED
    n.now = lambda: 121.999
    assert guard.yaw(n, TOWARDS, PLANNED) == PLANNED and len(guard.history) == 1
    n.now = lambda: 122.
    assert guard.yaw(n, TOWARDS, PLANNED) == PLANNED and not guard.history


def test_f2r2_unused_heading_still_expires_twelve_seconds_after_its_exposure(tmp_path):
    n = timed_camera(tmp_path)
    synthetic_observation(n, 1, 100., FIRST)
    n.now = lambda: 111.999
    n._far_bearings._expire(n.now())
    assert set(n._far_bearings.rays) == {1} and len(n._far_bearings.history) == 1
    synthetic_observation(n, 80, 112.1, SECOND)
    assert set(n._far_bearings.rays) == {80}
    assert [h[0] for h in n._far_bearings.history] == [80]
    assert not any(e["event"] == "far_bearing_conflict_dropped" for e in n.events)


CANDIDATES = (GOAL, NEIGHBOR, INDEPENDENT)


def last_resort(node, monkeypatch, source):
    """The list autopilot.tick reads after the frontier and local-view sources came back empty."""
    monkeypatch.setattr(demo.v13, "frontier_goals", demo.v13.frontier_goals)
    monkeypatch.setattr(demo.v13, "coverage_goals", demo.v13.coverage_goals)
    offered = Mock(side_effect=lambda *args, **kwargs: [np.array(xy) for xy in CANDIDATES])
    monkeypatch.setattr(demo, "camera_view_goals" if source == "viewpoints" else "coverage_view_goals", offered)
    node.visibility = NS(goals=Mock())
    node.blocked = BlockedZones(1.3, 1.15)
    node.tiers, node.goal_prefilter, node.face_coverage = None, "all", False
    node._install_candidate_filter()
    grid, res, origin = node.grid_info()
    robot = np.array(node._pose()[:2])
    if source == "viewpoints":
        chosen = node.visibility.goals(grid, res, origin, robot, node.visited)
    else:
        chosen = demo.v13.coverage_goals(grid, res, origin, robot, [robot], node.visited)
    offered.assert_called_once()
    return chosen


@pytest.mark.parametrize("source", ["viewpoints", "coverage"])
@pytest.mark.parametrize(("spent", "relaxed", "seconds"), [
    (False, False, 130.), (False, True, 130.), (False, True, 219.999),
    (True, True, 352.51), (True, False, 352.51),
], ids=["blocked-130s", "relaxed-130s", "relaxed-219.999s", "spent-relaxed-352.51s", "spent-352.51s"])
def test_u4_last_resort_lists_exclude_only_the_failed_region(monkeypatch, source, spent, relaxed, seconds):
    node = failure_scene()
    controller_failure(node, kind="coverage")
    if spent:
        advance(node, 220.)
        np.testing.assert_allclose(compare(node), [GOAL])
        advance(node, 232.5)
        controller_failure(node)
        if relaxed:
            idle_relax(node, 243.5)
    elif relaxed:
        idle_relax(node, 111.)
    advance(node, seconds)
    native = node._temp_blocked(GOAL, node.now())
    assert native == (not spent and not relaxed)
    assert (len(node._region_guard.pending), len(node._region_guard.spent)) == (int(not spent), int(spent))
    chosen = last_resort(node, monkeypatch, source)
    np.testing.assert_allclose(chosen, [INDEPENDENT])
    assert node._region_guard.reserved(GOAL) and node._region_guard.reserved(NEIGHBOR)
    assert not node._region_guard.reserved(chosen[0])
    if source == "coverage":
        assert node._idle_plan_empty is False
    assert sum(e["event"] == "unblocked_goal_retry_once" for e in node.events) == int(spent)


@pytest.mark.parametrize("source", ["viewpoints", "coverage"])
def test_u4_explicit_retry_keeps_its_deadline_after_the_last_resort_filter(monkeypatch, source):
    node = failure_scene()
    controller_failure(node, kind="coverage")
    idle_relax(node, 111.)
    advance(node, 219.999)
    np.testing.assert_allclose(last_resort(node, monkeypatch, source), [INDEPENDENT])
    assert not compare(node)
    advance(node, 220.)
    np.testing.assert_allclose(compare(node), [GOAL])
    assert node._region_guard.proposed == GOAL and not node._region_guard.pending
    assert sum(e["event"] == "unblocked_goal_retry_once" for e in node.events) == 1


def flex_idle_scene(guarded):
    """v45 idle coverage: (3.5, 2) is the outer ring of the old soft failure at (4.5, 2)."""
    case = flex.Idle("choose")
    case.setUp()
    if guarded:
        case.n._region_guard = RegionGuard()
        case.n._region_guard.failed((4.5, 2.), 8., case.n.failed_goal_cooldown_radius_m)
        case.n._region_guard.remember_block((4.5, 2.), 128., case.n.failed_goal_cooldown_radius_m)
    return case


def test_u4_flex_idle_retry_cannot_reopen_the_ring_of_a_reserved_region():
    case = flex_idle_scene(guarded=False)
    assert case.choose()[0] is case.xy  # the scene does reach the v45 outer-ring retry
    case = flex_idle_scene(guarded=True)
    assert case.n._region_guard.reserved(case.xy)
    assert not case.choose()
    assert case.n._idle_plan_empty and not getattr(case.n, "_idle_coverage_used", False)
    case.n.event.assert_not_called()
    outside = np.array([1., 3.5])
    assert not case.n._region_guard.reserved(outside)
    assert case.choose([outside])[0] is outside


def reserved_scene(spent):
    """GOAL's region is reserved while the native block is gone: relaxed early, or expired after the retry."""
    node = failure_scene()
    controller_failure(node, kind="coverage")
    if spent:
        advance(node, 220.)
        np.testing.assert_allclose(compare(node), [GOAL])
        advance(node, 232.5)
        controller_failure(node)
        advance(node, 352.51)
    else:
        idle_relax(node, 111.)
        advance(node, 130.)
    assert not node._temp_blocked(GOAL, node.now())
    assert (len(node._region_guard.pending), len(node._region_guard.spent)) == (int(not spent), int(spent))
    return node


@pytest.mark.parametrize("spent", [False, True], ids=["pending-relaxed", "spent-expired"])
def test_u4s_local_views_exclude_only_the_failed_region(spent):
    node = reserved_scene(spent)
    node.goal_prefilter = "all"
    rows = [(20., np.array(xy), math.dist(node._pose()[:2], xy), 19) for xy in CANDIDATES]
    with patch.object(demo, "local_camera_views", return_value=rows) as source:
        views = node._select_local_views(None, None, None, *node.grid_info(), np.array(node._pose()[:2]), [], 5., 2)
    source.assert_called_once()
    np.testing.assert_allclose([v[1] for v in views], [INDEPENDENT])


@pytest.mark.parametrize("spent", [False, True], ids=["pending-relaxed", "spent-expired"])
def test_u4s_perimeter_fallback_frontiers_exclude_only_the_failed_region(spent):
    node = reserved_scene(spent)
    node.perimeter, node.surface_route = NS(active=True), None
    node._marker_pull = node._perimeter_plan = lambda *args: None  # no pull and no leg: the frontier fallback
    node._filter_cleared_frontiers = node._cleared_frontier_allowed_fn = None
    offered = [np.array(xy) for xy in CANDIDATES]
    with patch.object(demo, "frontier_goals_outside", return_value=offered) as source:
        points = node._frontier_then_local(*node.grid_info(), np.array(node._pose()[:2]), [])
    source.assert_called_once()
    np.testing.assert_allclose(points, [INDEPENDENT])


def nflb_scene():
    """The room of the v11a.9.2 temporary-block case: the first pose is a tier-1 view of its interior box."""
    grid, res, origin, paint = reliability._make_room(18., 14.)
    paint(9.2, 6.6, 9.8, 7.4, 100)
    node = demo.DemoAutopilot.__new__(demo.DemoAutopilot)
    node._nflb = NflbSweepPlanner(
        budget_aware=True, stop_fixed_s=10., travel_s_per_m=3.5, budget_reserve_s=10.,
        patch_weighting_enabled=True, tour_commit_enabled=True, heading_set_cover_enabled=True,
        obs_vfov_envelope_enabled=True, tier2_in_tail_enabled=True, latency_order_enabled=True)
    node.nflb_enabled, node.raised, node.tiers, node.map_version = True, None, None, 7
    node.scan_clearance, node.virtual_clearance, node.tsp_clearance = .41, .44, .27
    node.nflb_raised_cancel_radius_m, node.scan_fov_param = .35, 0.
    node.camera_k = node.camera_width_px = node.camera_height_px = None
    node.blocked = NS(blocks=lambda xy: False, zones=[], contacts=[], failed_regions=[])
    node._temp_goal_blocks, node.timings, node.started, node.limit = [], {}, 0., 600.
    node._allowed = lambda xy: (True, "ok")
    node.now = lambda: 400.
    node.event = lambda *args, **kwargs: None
    node._goal_mask = lambda pts, g, r, o, clr, vclr, soft=True: np.ones(len(pts), bool)
    return node, (grid, res, origin, np.array((7.2, 7.)))


def reserve(node, xy):
    node._region_guard = RegionGuard()
    node._region_guard.failed(xy, 390., .75)


def test_u4s_nflb_planning_skips_poses_in_a_reserved_region():
    node, scene = nflb_scene()
    first = node._nflb_pick_pose(*scene)
    assert first is not None and first.tier == 1
    node, scene = nflb_scene()
    reserve(node, first.xy)
    other = node._nflb_pick_pose(*scene)
    assert other is not None and not node._region_guard.reserved(other.xy)
    node, scene = nflb_scene()
    reserve(node, (2., 2.))  # a failure elsewhere leaves the first pose alone
    assert node._nflb_pick_pose(*scene).xy == first.xy


def test_u4s_cached_nflb_pose_in_a_reserved_region_is_not_reused():
    node, scene = nflb_scene()
    first = node._nflb_pick_pose(*scene)
    assert node._nflb_live_pose_valid(first, *scene, node.now())  # this scene passes every other live filter
    reserve(node, (2., 2.))
    assert node._nflb_live_pose_valid(first, *scene, node.now())
    reserve(node, first.xy)
    assert not node._nflb_live_pose_valid(first, *scene, node.now())


def lookback_scene():
    """test_compact_lookback's 10 m x 8 m room: the robot has passed its 0.6 m box without reading a face."""
    grid = np.zeros((160, 200), np.int8)
    grid[:2, :] = grid[-2:, :] = grid[:, :2] = grid[:, -2:] = 100
    grid[74:86, 94:106] = 100
    node = demo.DemoAutopilot.__new__(demo.DemoAutopilot)
    node.finished, node.rec, node.started, node.limit, node.target_count = False, None, 0., 600., 3
    node.tracks, node.seen_face, node.view_exhausted, node.map_version, node.face_bins = {}, {}, set(), 1, 8
    node.scan_clearance, node.frontier_goal_clearance, node.virtual_clearance = .41, .34, .44
    node.visibility = NS(cell_size=.15, seen=set())
    node.blocked = BlockedZones(1.3, 1.15)
    node._temp_goal_blocks, node.bumps, node.room_ring_pts = [], [], []
    node.failed_goal_cooldown_s, node.failed_goal_cooldown_radius_m = 90., 1.3
    node.bump_walls = node._raised_cache = node._clear_cache = node._virt_cache = node.tiers = node.raised = None
    node._restricting = lambda: False
    node.now = lambda: 10.
    node._pose = lambda: (6., 5.4, math.pi / 2)
    node.event = lambda *args, **kwargs: None
    node.compact_lookback_enabled = node.compact_lookback_turn_all_phases = True
    node.compact_lookback_only_last_marker = False
    node.compact_lookback_pass_radius_m, node.compact_lookback_max_detour_m = 2.5, 3.5
    node.compact_lookback_in_place_max_m, node.compact_lookback_min_face_cells = 3., 3
    node.compact_lookback_max_nav, node.compact_lookback_max_turns = 8, 12
    node._compact_lookback_done, node._compact_lookback_failed = set(), set()
    node._compact_lookback_nav_count = node._compact_lookback_turn_count = 0
    node._compact_lookback_leg_start = (6., 2.4)
    return node, (grid, .05, (0., 0., 0.), np.array([6., 5.4]))


def test_u4s_compact_lookback_planning_skips_views_in_a_reserved_region():
    node, scene = lookback_scene()
    first = node._compact_lookback_nav(*scene)
    assert first is not None
    node, scene = lookback_scene()
    reserve(node, first.xy)
    other = node._compact_lookback_nav(*scene)
    assert other is None or not node._region_guard.reserved(other.xy)
    node, scene = lookback_scene()
    reserve(node, (1.5, 1.5))  # a failure elsewhere leaves the view alone
    np.testing.assert_allclose(node._compact_lookback_nav(*scene).xy, first.xy)


def special_goal(monkeypatch, kind, xy):
    """navigate() receives a look-back or NFLB choice planned earlier. The Nav2 hand-off is a double."""
    node, _, client = proposal(monkeypatch, retry=False)
    node._region_guard.failed(GOAL, 60., .85)
    sent = Mock()
    monkeypatch.setattr(demo.Autopilot, "navigate", sent)
    node._temp_goal_blocks, node._compact_lookback_nav_count = [], 0
    node._cancel_nflb_dwell_timer = node._stop_nflb_direct_turn = node._resolve_nflb_bt = None
    node._raised_near_metric = lambda pts, r: np.zeros(len(pts), bool)
    node._nflb = NflbSweepPlanner()
    if kind == "nflb":
        node._nflb_choice = NflbPose(xy=xy, yaw=.3, tier=1, target_patches=(), patch_count=1, path_m=2.5)
    else:
        node.compact_lookback_choice = NS(xy=xy, yaw=.3, face_xy=(4.4, 2.), face_bin=3, dist_m=.8, detour_m=.1,
                                          incidence_deg=5., unseen_cells=40)
    node.navigate(xy, .3, "explore")
    client.assert_not_called()
    return node, sent


@pytest.mark.parametrize("kind", ["compact_lookback", "nflb"])
def test_u4s_planned_special_goal_is_not_sent_into_a_reserved_region(monkeypatch, kind):
    node, sent = special_goal(monkeypatch, kind, NEIGHBOR)
    sent.assert_not_called()
    mode = {"mode": "head_on_view"} if kind == "compact_lookback" else {}
    assert node.events[-1] == dict(event=kind + "_skipped", reason="reserved_region", x=3.62, y=2., **mode)
    assert node._nflb.failed_poses == ([NEIGHBOR] if kind == "nflb" else [])


@pytest.mark.parametrize("kind", ["compact_lookback", "nflb"])
def test_u4s_planned_special_goal_outside_the_region_is_still_sent(monkeypatch, kind):
    node, sent = special_goal(monkeypatch, kind, INDEPENDENT)
    sent.assert_called_once()
    assert sent.call_args.args == (INDEPENDENT, .3, "coverage")
    assert node.events[-1]["event"] == ("nflb_goal" if kind == "nflb" else "compact_lookback")


def after_last_path_check(node, monkeypatch, change):
    safe = node._region_guard._safe
    changed = []

    def then_change(*args):
        clear = safe(*args)
        if node.pending and not changed:
            changed.append(True)
            change()
        return clear

    monkeypatch.setattr(node._region_guard, "_safe", then_change)
    return changed


@pytest.mark.parametrize("retry", [False, True], ids=["probe", "retry"])
@pytest.mark.parametrize("layer", ["sweep_cost", "local_costmap"], ids=["global", "local"])
def test_u2origin_window_moved_in_place_onto_an_obstacle_withdraws(monkeypatch, layer, retry):
    node, xy, client = proposal(monkeypatch, retry)
    msg = getattr(node, layer)
    row, col = world_to_cell(xy, .05, (0., 0., 0.))
    msg.data[row + 20, col] = 100  # one metre beside the route, outside every clearance
    assert node._region_guard.valid(node, xy)
    identity = id(msg), msg.header.stamp.sec, msg.header.stamp.nanosec, msg.data.tobytes()

    def shift():
        msg.info.origin.position.y -= 1.

    changed = after_last_path_check(node, monkeypatch, shift)
    node.navigate(xy, .1, "explore")
    assert changed and getattr(node, layer) is msg
    assert identity == (id(msg), msg.header.stamp.sec, msg.header.stamp.nanosec, msg.data.tobytes())
    assert msg.data[world_to_cell(xy, .05, (0., msg.info.origin.position.y, 0.))] == 100
    withdrawn(node, client)
    assert len(node._region_guard.spent) == int(retry)


def placement_changes(msg):
    info = msg.info
    return {
        "frame": lambda: setattr(msg.header, "frame_id", "odom"),
        "origin_x": lambda: setattr(info.origin.position, "x", info.origin.position.x + .05),
        "origin_y": lambda: setattr(info.origin.position, "y", info.origin.position.y - .05),
        "origin_yaw": lambda: vars(info.origin.orientation).update(z=math.sin(.0004), w=math.cos(.0004)),
        "resolution": lambda: setattr(info, "resolution", .1),
        "width": lambda: setattr(info, "width", info.width - 1),
        "height": lambda: setattr(info, "height", info.height - 1),
    }


@pytest.mark.parametrize("field", ["frame", "origin_x", "origin_y", "origin_yaw", "resolution", "width", "height"])
@pytest.mark.parametrize("layer", ["map_msg", "sweep_cost", "local_costmap"])
def test_u2origin_every_placement_field_is_part_of_the_grid_version(monkeypatch, layer, field):
    node, xy, client = proposal(monkeypatch, False)
    msg = getattr(node, layer)
    before = node._region_guard._versions(node)
    changed = after_last_path_check(node, monkeypatch, placement_changes(msg)[field])
    node.navigate(xy, .1, "explore")
    assert changed and getattr(node, layer) is msg
    assert node._region_guard._versions(node) != before
    withdrawn(node, client)


def test_u2origin_unchanged_placement_is_still_sent(monkeypatch):
    node, xy, client = proposal(monkeypatch, False)
    before = node._region_guard._versions(node)
    changed = after_last_path_check(node, monkeypatch, lambda: None)
    node.navigate(xy, .1, "explore")
    assert changed and node._region_guard._versions(node) == before
    client.assert_called_once()
    assert node.pending and node.action_kind == "explore"
