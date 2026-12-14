"""Regression tests for the original cooldown and global-view retry exclusions."""
import math
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import demo_autopilot as demo
import numpy as np
import pytest
from test_far_unexplored_guard import compare, planner

GOAL = (3.6, 2.0)
NEIGHBOR = (3.62, 2.0)
INDEPENDENT = (1.5, 2.6)


def advance(node, seconds):
    node.now = lambda: seconds
    sec, nanosec = divmod(round((seconds - 0.5) * 1e9), 10**9)
    for grid in (node.map_msg, node.local_costmap, node.sweep_cost):
        grid.header.stamp = NS(sec=sec, nanosec=nanosec)


def failure_scene():
    node = planner()
    node.failed_goal_cooldown_s, node.failed_goal_cooldown_radius_m = 120.0, 1.5
    node._temp_goal_blocks, node._gv_consecutive = [], 0
    node.idle_sec, node.idle_max, node.idle_escapes = 10.0, 3, 0
    node._idle_pairs, node._idle_zero_scan_at = [], None
    node._publish_blocked = Mock()
    node.pending = node.finished = node.cancel_requested = node.prog_cancelled = False
    node.perimeter_goal = node.rec = node.furniture_goal = node.batch = None
    node.fast_escape = node.perimeter_scan = node.scan_is_full = node.need_scan = False
    node.force_scan = node.face_goal = node.marker_reacquire = False
    node.instant_aborts, node.sweep_queue, node.scan_policy = 0, [], "full"
    node.perimeter = NS(active=False)
    node.stuck = NS(failed=Mock())
    node.pulls = NS(active=None, finished=lambda *args, **kwargs: None)
    node._robot_offline = lambda: False
    node._robot_spot_blocked = lambda *args, **kwargs: False
    node._surface_route_result = lambda *args: False
    node._clear_local_view = node._replan_or_advance = Mock()
    node.pend, node._publish_plan = Mock(), Mock()
    node.plan = {"goal": None, "waypoints": [], "scan_sectors": [], "scan_skipped": False}
    node.visits = node.visibility = node.global_choice = None
    node.local_streak, node.local_max_streak, node.local_radius = 1, 1, 0.0
    return node


def controller_failure(node, target=GOAL, kind="explore"):
    node.goal = object()
    node.goal_start_xy, node.goal_xy = (0.6, 2.0), target
    node.action_kind, node.action_start, node.action_timeout = kind, node.now() - 12.5, 45.0
    future = NS(result=lambda: NS(status=6, result=NS(error_code=104)))
    if kind == "coverage":
        node._gv_active = {"phase": "nav", "handle": node.goal, "res_future": future}
    with patch.object(demo.Autopilot, "result"):
        node.result(future)
    node.goal = node.pending = False
    assert node._temp_goal_blocks[-1] == (*target, node.now() + 120.0, 1.5)
    assert any(e.get("reason") == "controller_mid_transit" and e["kind"] == kind for e in node.events)


def idle_relax(node, seconds):
    node.last_nav = seconds - 11.0
    advance(node, seconds)
    node._watch_idle(node._pose(), seconds)
    assert node.events[-1]["step"] == "relax_zones"
    assert not node._temp_goal_blocks


@pytest.mark.parametrize("later_rejection", [False, True], ids=["original", "shorter-overlap"])
def test_u1_idle_relax_keeps_full_controller_cooldown(later_rejection):
    node = failure_scene()
    controller_failure(node)
    if later_rejection:
        # A 30-second rejection within the failed region must preserve the longer deadline.
        advance(node, 105.0)
        node._record_rejected_frontier({"goal_xy": NEIGHBOR})
        assert node._temp_goal_blocks[-1][2] == 135.0
    idle_relax(node, 116.0)
    for seconds in (129.999, 130.0, 135.0, 219.999):
        advance(node, seconds)
        assert not compare(node), seconds
    advance(node, 220.0)
    np.testing.assert_allclose(compare(node), [GOAL])
    advance(node, 220.001)
    assert not compare(node)
    assert sum(e["event"] == "unblocked_goal_retry_once" for e in node.events) == 1


def test_u1_later_overlapping_controller_failure_extends_cooldown():
    node = failure_scene()
    controller_failure(node)
    advance(node, 115.0)
    controller_failure(node, target=NEIGHBOR)
    idle_relax(node, 126.0)
    for seconds in (145.0, 219.999, 220.0, 234.999):
        advance(node, seconds)
        assert not compare(node), seconds
    advance(node, 235.0)
    np.testing.assert_allclose(compare(node), [GOAL])
    advance(node, 247.5)
    controller_failure(node)
    advance(node, 367.501)
    assert not compare(node)
    assert sum(e["event"] == "unblocked_goal_retry_once" for e in node.events) == 1


def global_views(node, xy, hub_cover):
    node.global_every, node.global_after, node.global_min_gain = 1, 0.0, 2
    node.global_view_tsp = node.global_view_hub_cover = hub_cover
    node.goal_prefilter = "all"
    node.scan_half_fov = lambda: math.radians(28.0)
    node.global_choice = None
    bearings = np.linspace(-0.2, 0.2, 19)
    surfaces = np.column_stack((np.full(19, 4.5), np.linspace(0.2, 3.8, 19)))
    row = (20.0, np.array(xy), math.dist(node._pose()[:2], xy), 19)
    candidates = [row + ((bearings, surfaces),)] if hub_cover else [row]
    with patch.object(demo, "local_camera_views", return_value=candidates) as source:
        points = node._frontier_views(*node.grid_info(), np.array(node._pose()[:2]), [], [])
    assert source.called
    assert bool(source.call_args.kwargs.get("return_surfaces")) == hub_cover
    return points


@pytest.mark.parametrize("hub_cover", [False, True], ids=["global", "hub-cover"])
@pytest.mark.parametrize("spent", [False, True], ids=["pending", "spent"])
def test_u3_global_views_exclude_only_failed_region(hub_cover, spent):
    node = failure_scene()
    controller_failure(node, kind="coverage")
    if spent:
        advance(node, 220.0)
        np.testing.assert_allclose(compare(node), [GOAL])
        advance(node, 232.5)
        controller_failure(node)
        # The native 120-second block has expired, but the single retry was consumed.
        advance(node, 352.501)
        assert not node._temp_blocked(NEIGHBOR, node.now())
    else:
        # Idle relaxation removes the native block during the 30-second minimum wait.
        idle_relax(node, 111.0)
    assert len(node._region_guard.pending) == int(not spent)
    assert len(node._region_guard.spent) == int(spent)
    np.testing.assert_allclose(global_views(node, INDEPENDENT, hub_cover), [INDEPENDENT])
    np.testing.assert_allclose(node.global_choice[0], INDEPENDENT)
    if hub_cover:
        assert any(e.get("hub_cover") and e.get("chosen_kind") == "coverage" for e in node.events)
    for xy in (GOAL, NEIGHBOR):
        assert not global_views(node, xy, hub_cover)
        assert node.global_choice is None
    assert sum(e["event"] == "unblocked_goal_retry_once" for e in node.events) == int(spent)
