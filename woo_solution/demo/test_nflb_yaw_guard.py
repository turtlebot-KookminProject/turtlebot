"""T44 offline controls. Exercise the real Stage 3 graph, O1, F1r and C3."""
import math
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
from nflb_sweep import NflbPatch, NflbPose, NflbSweepPlanner
from nflb_yaw_guard import angle, make_guard, remember_skip, repeated, turn_seconds

ROBOT = (2., 2.)
ORIGIN = (0., 0., 0.)


def stop(x, *, weight=2.5, yaw=0., y=2., face=4, verify=False):
    patch = NflbPatch((x + 1.8, y), (-1., 0.), face, 1, ((round(x * 10), 20),), 1, kind="compact", weight=weight)
    return NflbPose((x, y), yaw, 1, (patch,), 1, weighted_yield=weight, is_verify=verify)


def owner(turn=True, bias=False):
    return NS(nflb_turn_cost_and_skip_guard=turn, nflb_unseen_face_yaw_bias=bias,
              max_w=.4, _pose=lambda: (*ROBOT, 0.), now=lambda: 12., nflb_tiny_hop_skip_m=0.)


def room():
    grid = np.zeros((100, 160), np.int16)
    grid[[0, -1], :] = grid[:, [0, -1]] = 100
    return grid


def plan(node, poses, *, grid=None, remaining=150., planner=None, **kw):
    g = room() if grid is None else grid
    if planner is None:
        planner = NflbSweepPlanner(budget_aware=True, stop_fixed_s=10., travel_s_per_m=3.5, last_call_enabled=True)
    planner.tour = list(poses)
    planner.plan_free_cells, planner.plan_occ_cells = int((g == 0).sum()), int((g == 100).sum())
    guard = make_guard(node, ROBOT, 12.4, node._pose()[2])
    result = planner.next_pose(g, .05, ORIGIN, ROBOT, now_s=12.4, remaining_time_s=remaining, yaw_guard=guard, **kw)
    assert planner.tour[0] is result
    assert planner.last_prefix_len + planner.last_tail_len == len(planner.tour)
    return result, planner


def test_same_value_round_trip_and_wrap():
    a, b = stop(1.5), stop(3.25)
    assert turn_seconds(ROBOT, 0., a, .4) == pytest.approx([math.pi/.4] * 2)
    assert turn_seconds(ROBOT, 0., b, .4) == (0., 0.)
    assert turn_seconds(ROBOT, math.pi-.01, stop(2., yaw=-math.pi+.01), .4) == pytest.approx([0., .05])
    assert plan(owner(False), [a, b])[0].xy == a.xy
    picked, planner = plan(owner(), [a, b])
    assert picked.xy == b.xy and planner.tour[1].xy == a.xy
    assert 10 < planner.last_head_cost_s < 16
    assert plan(owner(), [a, stop(3.25, weight=.5)])[0].xy == a.xy
    assert plan(owner(), [a, replace(b, tier=2)])[0].xy == a.xy
    assert plan(owner(), [a, b], candidate_ok_fn=lambda p: p.xy == a.xy)[0].xy == a.xy
    assert plan(owner(), [a, b], goal_filter_fn=lambda pts: np.ones(len(pts), bool))[0].xy == a.xy


def test_stage3_preserves_verify_only_marker_and_f1_margin():
    a, b = stop(1.5), stop(3.25)
    for head, other in ((replace(a, is_verify=True), b), (a, replace(b, is_verify=True))):
        assert plan(owner(), [head, other])[0].xy == head.xy
    assert plan(owner(), [a])[0].xy == a.xy
    n = owner()
    n._priority_marker = 0
    assert make_guard(n, ROBOT, 12., 0.) is None
    assert plan(n, [a, b])[0].xy == a.xy
    assert plan(owner(), [a, b], remaining=28.)[0].xy == a.xy
    assert plan(owner(), [a, b], remaining=100.)[0].xy == b.xy


def test_skip_exact_face_cooldown_new_sector_and_only_valid():
    n = owner()
    a, b = stop(2.5), stop(3.75)
    remember_skip(n, a)
    assert repeated(n, a, 12.4)
    for t in (11.9, 14., 19.):
        assert not repeated(n, a, t)
    for p in (stop(2.5, verify=True), stop(2.5, yaw=.35), stop(2.5, face=2), stop(2.9)):
        assert not repeated(n, p, 12.4)
    assert plan(n, [a, b])[0].xy == b.xy
    assert plan(n, [a, b], candidate_ok_fn=lambda p: p.xy != b.xy)[0].xy == a.xy
    assert n._nflb_keep_tiny.xy == a.xy
    assert plan(n, [stop(2.5, face=3), b])[0].xy == a.xy
    assert plan(n, [a])[0].xy == a.xy


def test_recovered_head_after_actual_o1_replan(monkeypatch):
    n = owner()
    mgr = NflbSweepPlanner(budget_aware=True, t1_strict_stage3=True)
    a, b = stop(2.5), stop(3.75)
    wall = replace(b, tier=2, target_patches=(replace(b.target_patches[0], tier=2),))
    remember_skip(n, a)
    calls = []

    def recover(*args, **kwargs):
        calls.append(kwargs["reason"])
        mgr.tour = [a, b]

    monkeypatch.setattr(mgr, "plan_tour", recover)
    monkeypatch.setattr(mgr, "_extract_boundary_faces", lambda *a_, **k: {"all_patches": a.target_patches})
    picked, _ = plan(n, [wall], planner=mgr)
    assert calls == ["o1_rank_recovery"] and picked.xy == b.xy
    assert mgr.tour[1].target_patches == a.target_patches


def test_new_lateral_sight_line_wins_over_skip():
    n = owner()
    a, b = stop(2., y=3.), stop(3.25)
    remember_skip(n, a)
    grid = room()
    grid[47:54, 56:61] = 100
    assert plan(n, [a, b], grid=grid)[0].xy == a.xy
    assert n._nflb_keep_tiny.xy == a.xy


def test_bias_keeps_assigned_patch_and_checks_occlusion(monkeypatch):
    head = stop(3.)
    extra = NflbPatch((4.55, 3.04), (-1., 0.), 4, 1, ((31, 20),), 1, kind="compact", weight=2.5)
    planner = NflbSweepPlanner(budget_aware=True, heading_set_cover_enabled=True, yaw_departure_opt_enabled=True)

    def run(n, grid=None):
        monkeypatch.setattr(planner, "extract_unseen_patches", lambda *a, **k: [extra] if not planner.is_patch_seen(extra) else [])
        return plan(n, [head], planner=planner, grid=grid)[0]

    assert run(owner(False, False)).yaw == head.yaw
    got = run(owner(False, True))
    assert 0 < got.yaw <= .1 and got.xy == head.xy and got.target_patches == head.target_patches
    assert angle(got.yaw, head.yaw) < math.radians(10)
    blocked = room()
    blocked[49:56, 74:80] = -1
    assert run(owner(False, True), blocked).yaw == head.yaw
    planner.seen_face_bins.add((31, 20, 4))
    assert run(owner(False, True)).yaw == head.yaw


@pytest.mark.parametrize("rate", [float("nan"), 0., -.1, float("inf")])
def test_invalid_rate_and_missing_pose(rate):
    n = owner()
    n.max_w = rate
    assert make_guard(n, ROBOT, 0., 0.) is None
    n.max_w = .4
    assert make_guard(n, ROBOT, 0., None) is None


def test_real_demo_selection_skip_and_both_switches(tmp_path):
    from unittest.mock import patch

    import demo_autopilot as demo
    from test_field_v44_k3 import rig

    for turn, bias in ((False, False), (False, True), (True, False), (True, True)):
        n = rig(tmp_path, mode="active", tiny=True, last_call=False)
        n.nflb_turn_cost_and_skip_guard, n.nflb_unseen_face_yaw_bias = turn, bias
        n.max_w = .4
        n._nflb.tour = [stop(1.25), stop(2.25)]
        with patch.object(demo, "frontier_goals_outside", return_value=[]):
            target = n._frontier_then_local(*n.scene, [])[0]
        assert tuple(target) == (2.25, 2.)
        assert bool(getattr(n, "_nflb_skips", ())) is turn
        if turn:
            assert repeated(n, stop(1.25), n.now())


def test_no_reorder_for_equal_turn_and_new_face_expires():
    n = owner()
    a, b = stop(3.5), stop(2.5)
    assert plan(n, [a, b])[0].xy == a.xy
    remember_skip(n, a)
    changed = stop(3.5, face=1)
    assert plan(n, [changed, b])[0].xy == a.xy
    assert n._nflb_keep_tiny is not None
    make_guard(n, ROBOT, 15., None)
    assert n._nflb_keep_tiny is None


def guard_planner(c3=True):
    return NflbSweepPlanner(
        budget_aware=True, stop_fixed_s=10., travel_s_per_m=3.5, last_call_enabled=True,
        t1_strict_stage3=True, verify_weak_seen_enabled=True,
        heading_set_cover_enabled=c3, yaw_departure_opt_enabled=c3,
    )


def active_node(folder, mgr, remaining):
    from test_field_v44_k3 import rig

    n = rig(folder, mode="active", tiny=True)
    n._pose = lambda: (*ROBOT, 0.)
    n.scene = room(), .05, ORIGIN, np.array(ROBOT)
    n.nflb_turn_cost_and_skip_guard, n.nflb_unseen_face_yaw_bias = True, False
    n.max_w, n.limit, n.nflb_tiny_hop_skip_m = .4, remaining, 1.2
    n._nflb, n._nflb_ensure = mgr, lambda: mgr
    mgr.plan_free_cells = int((n.scene[0] == 0).sum())
    mgr.plan_occ_cells = int((n.scene[0] == 100).sum())
    return n


def frontier_target(n):
    from unittest.mock import patch

    import demo_autopilot as demo

    with patch.object(demo, "frontier_goals_outside", return_value=[]):
        return tuple(n._frontier_then_local(*n.scene, [])[0])


BAD = [math.inf, -math.inf, math.nan]


@pytest.mark.parametrize("remaining", [60., 180.])
@pytest.mark.parametrize("c3", [False, True])
@pytest.mark.parametrize("path", ["next_pose", "active_k3"])
@pytest.mark.parametrize("yaw", BAD)
def test_p21_invalid_yaw_preserves_head_budget_and_k3(tmp_path, remaining, c3, path, yaw):
    a = stop(.76)
    a = replace(a, target_patches=(replace(a.target_patches[0], xy=(3.16, 2.)),))

    def trial(other, folder):
        mgr = guard_planner(c3)
        calls = []
        if path == "next_pose":
            n = owner()
            n.nflb_tiny_hop_skip_m = 1.2
            head, _ = plan(n, [a, other], planner=mgr, remaining=remaining,
                           streak_hook=lambda p, *args: calls.append(p))
            assert calls == [head]
        else:
            n = active_node(folder, mgr, remaining)
            mgr.tour = [a, other]
            n._k3.stops.extend([ROBOT] * 5)
            assert frontier_target(n) == a.xy
            head = n._nflb_choice
            assert n._k3.decision.head is head and n._k3.probe_failures == 0
        assert head is mgr.tour[0] and head.xy == a.xy and math.isfinite(head.yaw)
        assert [q.xy for q in mgr.tour] == [a.xy, other.xy]
        assert math.isfinite(mgr.last_head_cost_s) and math.isfinite(mgr.last_tour_est_s)
        return (head.yaw, mgr.last_head_cost_s, mgr.last_tour_est_s, mgr.last_prefix_len, mgr.last_tail_len,
                mgr.last_budget_s, mgr.last_best_effort, mgr.last_pose_is_tail, tuple(p.is_tail for p in mgr.tour))

    # An uncompetitive finite stop has identical path geometry and budget impact.
    control = trial(stop(3.6, weight=.25), tmp_path / "control")
    assert trial(stop(3.6, yaw=yaw), tmp_path / "bad") == control


@pytest.mark.parametrize("bad", BAD)
def test_p21_skip_history_and_nonfinite_alternatives(bad):
    n = owner()
    a, b, c = stop(1.5), stop(3.25), stop(3.5)
    invalid = [replace(b, yaw=bad), replace(b, xy=(bad, 2.)), replace(b, xy=(3.25, bad)),
               replace(b, weighted_yield=bad), replace(b, target_patches=(replace(b.target_patches[0], weight=bad),))]
    for item in invalid:
        remember_skip(n, item)
        assert not getattr(n, "_nflb_skips", ())
        assert not repeated(n, item, 12.4)
        picked, _ = plan(n, [a, item, c], remaining=60., planner=guard_planner(False))
        assert picked.xy == c.xy
    remember_skip(n, b)
    ts, xy, _, faces = n._nflb_skips[0]
    n._nflb_skips = [(ts, xy, bad, faces)]
    assert not repeated(n, b, 12.4)
    assert plan(n, [a, b])[0].xy == b.xy


def test_p21_nonfinite_head_cost_and_overflow():
    n = owner()
    n.max_w = 1e-320
    head, mgr = plan(n, [stop(1.5), stop(3.25)])
    assert head.xy == (1.5, 2.) and math.isfinite(mgr.last_head_cost_s)
    assert math.isfinite(mgr.last_tour_est_s)


def wall_stop():
    b = stop(2., y=3.5, yaw=math.pi/2, weight=.25)
    wall = replace(b.target_patches[0], tier=2, kind="wall", xy=(2., 4.96), face_bin=6, normal=(0., -1.))
    return replace(b, tier=2, target_patches=(wall,), is_tail=True)


@pytest.mark.parametrize("advance", [False, True])
def test_p22_o1_duplicate_never_preempts_far_tier_one(tmp_path, monkeypatch, advance):
    a, c, b = stop(3.1), stop(4.8), wall_stop()
    mgr = guard_planner()
    n = active_node(tmp_path, mgr, 60.)
    mgr.tour = [a, b]
    recovered = replace(a, xy=(3.25, 2.)) if advance else a
    reasons = []

    def recover(*args, **kw):
        reasons.append(kw["reason"])
        mgr.tour = [recovered, c, b]

    monkeypatch.setattr(mgr, "plan_tour", recover)
    monkeypatch.setattr(mgr, "_extract_boundary_faces", lambda *args, **kw: {
        "all_patches": a.target_patches + c.target_patches + b.target_patches})
    target = frontier_target(n)
    assert reasons == ["o1_rank_recovery"]
    assert target == (recovered.xy if advance else c.xy)
    assert n._nflb_choice.tier == 1 and b.xy in [p.xy for p in mgr.tour]


def test_p22_disconnected_or_blocked_upper_allows_local_fallback():
    a, c, b = stop(3.1), stop(4.8), wall_stop()
    n = owner()
    n.nflb_tiny_hop_skip_m = 1.2
    remember_skip(n, a)
    grid = room()
    grid[:, 81] = 100
    assert plan(n, [a, c, b], grid=grid, planner=guard_planner())[0].xy == b.xy
    assert plan(n, [a, c, b], planner=guard_planner(), candidate_ok_fn=lambda p: p.xy != c.xy)[0].xy == b.xy


@pytest.mark.parametrize("bad", BAD)
def test_p21_unusable_head_and_cost_do_not_reach_c3(bad, monkeypatch):
    n = owner()
    mgr = guard_planner()
    a, b = stop(1.5), stop(3.6)
    calls = []
    monkeypatch.setattr(mgr, "optimize_stop_yaw", lambda *args, **kw: calls.append(args[0]) or 0.)

    def guarded(head, broken):
        mgr.tour = [head, b]
        guard = make_guard(n, ROBOT, 12., 0.)
        return guard.select(
            mgr, head, lambda p: (bad if p is broken else 15., True), lambda p: True, lambda p: 2,
            lambda i, s: head if i == 0 and math.isfinite(s) else pytest.fail("invalid rechain"), 60., 70., room(), .05, ORIGIN, None, None, 1,
            .5, None, None, None, None, can_switch=True)

    for head in (replace(a, yaw=bad), replace(a, weighted_yield=bad), stop(1.5, weight=bad), a):
        snapshot = mgr.last_head_cost_s, mgr.last_tour_est_s
        assert guarded(head, a) is head
        assert (mgr.last_head_cost_s, mgr.last_tour_est_s) == snapshot
    assert guarded(a, b).xy == a.xy
    assert not calls


def test_p22_pending_verify_and_over_budget_upper():
    a, c, b = stop(3.1), stop(6.), wall_stop()
    n = owner()
    n.nflb_tiny_hop_skip_m = 1.2
    remember_skip(n, a)
    verify = replace(c, is_verify=True)
    assert plan(n, [a, b, verify], remaining=60., planner=guard_planner())[0].xy == a.xy
    assert plan(n, [a, b, c], remaining=36., planner=guard_planner())[0].xy == b.xy
