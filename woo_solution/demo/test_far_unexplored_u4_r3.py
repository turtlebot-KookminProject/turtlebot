"""A reserved five-goal shortlist must not hide the independent sixth coverage goal."""
import json
import os
import subprocess
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import demo_autopilot as demo
import numpy as np
import pytest
from blocked_zones import BlockedZones
from far_unexplored_guard import PassiveBearings
from local_views import coverage_view_goals
from osp_tb4.core import VisibilityPlanner
from retrace import Trail
from test_far_unexplored_fix_zones import (
    advance,
    controller_failure,
    failure_scene,
    idle_relax,
)
from test_far_unexplored_guard import compare
from visit_memory import VisitMemory

CENTER = (3.375, 2.575)
SIXTH = (3.375, .975)


def coverage_scene(monkeypatch):
    n = failure_scene()
    profile = Path(__file__).with_name("field_arms") / "cand_hc_combo_v113_clean_rp40_v2.json"
    for key, value in json.loads(profile.read_text())["overrides"].items():
        if not hasattr(n, key):
            setattr(n, key, value)
    n.marker_pull = False
    n.scan_policy, n.weave, n.drive_by_mode = "sector", True, "adaptive"
    n._novel = lambda *args: np.array([])
    n.scan_fov_param, n.camera_k = 0., None
    n.furniture_ends = None
    n.marker_hints = n.transit = n.weak_holder = None
    n._far_bearings = PassiveBearings()
    n.far_bearing_passive_bias = n.unexplored_region_unblock_retry_once = True
    # The isolated T46 reference predates the integrated P0, relook and NFLB guards.
    arm = profile.parents[1] / "field_arm_v46_all.bash"
    if (arm.parent / "arrival_relook.py").is_file():
        from arrival_relook import ArrivalRelook
        flags = ("timeout_promote_skip_on_abort", "run_meta_diagnostics_enabled", "tier1_hop_summary_log",
                 "arrival_marker_relook_once", "relook_reapproach_once", "nflb_turn_cost_and_skip_guard",
                 "far_bearing_passive_bias", "unexplored_region_unblock_retry_once")
        env = {"PATH": os.environ["PATH"], "TB4_RGB_RES": "720",
               "TB4_RESEARCH_PROFILE": "R720ShortLocalNearPublishedGuard"}
        params = json.loads(subprocess.check_output(
            ["bash", "-ec", 'source improved_profile.bash && source field_arm_v46_all.bash && echo "$TB4_AUTOPILOT_PARAMS"'],
            cwd=arm.parent, env=env, stderr=subprocess.DEVNULL))
        assert all(params[name] is True for name in flags) and params["nflb_unseen_face_yaw_bias"] is False
        for name in (*flags, "nflb_unseen_face_yaw_bias"):
            setattr(n, name, params[name])
        n._arrival_relook = ArrivalRelook()
    del n.event
    monkeypatch.setattr(demo.Autopilot, "event", lambda node, name, **kw: node.events.append(dict(event=name, **kw)))
    n.blocked, n.trail, n.visibility, n.visits = BlockedZones(1.3, 1.15), Trail(.15), VisibilityPlanner(), VisitMemory()
    n.tracks, n.target_count, n.limit = {}, 3, 600.
    n.tiers = n.perimeter_dwell = n.furniture_dwell = n._glance = n.mac_view_goal = None
    n._strike_at = n.perimeter_choice = n.surface_route = n.pull_choice = n.furniture_choice = n.local_choice = None
    n.room = n.room_reg = n.near_sector = n.robot_offline_since = n.step_timer = None
    n.pending_structures, n.local_views, n._abandoned = deque(), deque(), set()
    n.arrival_budget = 5.
    n.hang_after, n.abeam_glance, n.perimeter_guard_hold = 0., False, False
    n.fast_escape = n.face_coverage = n.face_views = n.transit_tree = n.marker_reacquire = False
    n.goal_prefilter, n.flex_idle_coverage, n.adaptive = "all", True, True
    n.frontier_streak, n.local_streak, n.local_radius, n.local_min_gain = 0, 0, 3., 4
    n.global_after, n.global_every, n.global_min_gain = 60., 1, 2
    n._last_global_t, n.last_nav = 0., 100.
    n.retrace_enabled, n.recoveries, n.max_recoveries = True, 0, 6
    n.odom_v = n.odom_w = 0.
    n._watch_dead_end = n._nav_unavailable = lambda: False
    n._start_recovery, n.get_clock = Mock(), Mock()
    n._active_end_filter = lambda: None
    n.robot = lambda: np.array(n._pose()[:2])
    n._req_future, n._goal_seq = None, 0
    n.spin, n.nav = Mock(), Mock()
    client = n.nav.send_goal_async
    n._wrap_send(n.nav)
    n.tf = NS(lookup_transform=lambda *a: NS(transform=NS(rotation=NS(x=0., y=0., z=0., w=1.))))
    n.observed = [n.robot()]
    n.visited = [CENTER]
    for grid in (n.map_msg, n.sweep_cost, n.local_costmap):
        grid.data.fill(0)
        grid.data[57:62, 78:82] = -1
    # The installed planner wraps these module-level functions. Restore them between cases.
    monkeypatch.setattr(demo.v13, "frontier_goals", demo.v13.frontier_goals)
    monkeypatch.setattr(demo.v13, "coverage_goals", demo.v13.coverage_goals)
    n._install_candidate_filter()
    return n, client


@pytest.mark.parametrize("spent,first_tick", [(False, 113.), (True, 245.5)], ids=["pending", "spent"])
def test_u4r3_first_tick_sends_sixth_goal_without_idle_recovery(monkeypatch, spent, first_tick, record_property):
    n, client = coverage_scene(monkeypatch)
    controller_failure(n, target=CENTER, kind="coverage")
    if spent:
        advance(n, 220.)
        offered = compare(n)
        np.testing.assert_allclose(offered, [CENTER])
        n.visited.append(offered[0])
        n.navigate(offered[0], .2, "explore")
        client.assert_called_once()
        client.reset_mock()
        advance(n, 232.5)
        controller_failure(n, target=CENTER)
    idle_relax(n, first_tick - 2.)
    n.perimeter = None
    n.goal = None
    n.need_scan = n.force_scan = False
    n.observe_until, n.last_full_scan = 0., first_tick - 1.
    n.observed = [n.robot(), np.array([1., 3.]), np.array([1., 1.])]
    for y in (1., 1.5, 2., 2.5, 3., 2.5, 2.):
        n.trail.add((1., y))
    for grid in (n.map_msg, n.sweep_cost, n.local_costmap):
        grid.data.fill(0)
    n.map_version += 1
    grid = n.grid_info()
    ranked = coverage_view_goals(*grid, n.robot(), n.observed, n.visited, memory=n.visits, limit=12,
                                 eligible=lambda pts: n._goal_mask(pts, *grid, n.scan_clearance, n.virtual_clearance))
    assert all(n._region_guard.reserved(xy) for xy in ranked[:5])
    np.testing.assert_allclose(ranked[5], SIXTH)
    assert not n._region_guard.reserved(ranked[5])
    assert (len(n._region_guard.pending), len(n._region_guard.spent)) == (int(not spent), int(spent))
    assert sum(e["event"] == "unblocked_goal_retry_once" for e in n.events) == int(spent)

    history = []
    for i in range(7):
        t = first_tick + i * 1.1
        advance(n, t)
        n.last_clock = n.last_status = t - .1
        n.odom_wall = n._guard_at = time.monotonic()
        n.tick()
        history.append((round(t, 1), bool(n._idle_plan_empty), client.call_count, n._start_recovery.call_count))
        if client.called or n._start_recovery.called:
            break
    record_property("ticks_time_empty_sent_recoveries", json.dumps(history))
    record_property("ranked_six", json.dumps([xy.tolist() for xy in ranked[:6]]))
    if client.called:
        position = client.call_args.args[0].pose.pose.position
        record_property("sent_position_xy", json.dumps([position.x, position.y]))
    record_property("idle_recovery_trigger", next((e.get("trigger") for e in reversed(n.events)
                                                  if e["event"] == "idle_escape" and e.get("trigger")), ""))
    record_property("integrated_guard_objects", json.dumps(
        [type(obj).__name__ for obj in (n._region_guard, n._far_bearings, getattr(n, "_arrival_relook", None))
         if obj is not None]))
    record_property("explicit_retry_events", str(sum(e["event"] == "unblocked_goal_retry_once" for e in n.events)))
    assert history == [(first_tick, False, 1, 0)], history
    sent = client.call_args.args[0].pose.pose.position
    np.testing.assert_allclose([sent.x, sent.y], SIXTH)
    assert n.action_kind == "coverage"
    assert not n._region_guard.reserved((sent.x, sent.y))
    n._start_recovery.assert_not_called()
