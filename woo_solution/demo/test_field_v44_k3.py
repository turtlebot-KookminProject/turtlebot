"""K3 contract tests. Run with the same offline ROS shim as the S3 suite."""

import ast
import contextlib
import json
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import demo_autopilot as demo
import nflb_escape as escape
import numpy as np
import pytest
from nflb_escape import LocalStreak
from test_field_v4 import planner, pose, selection_node
from test_field_v37_p37 import C, Off
from test_teardown_auto import AutoStopOff
from v45_off import S3, V45Off

HERE = Path(__file__).resolve().parent


def baseline(rev, name):
    return subprocess.check_output(["git", "show", f"{rev}:woo_solution/demo/{name}"], cwd=HERE)


@pytest.mark.parametrize("name", ["demo_autopilot.py", "nflb_sweep.py", "marker_pulls.py", "make_params.py"])
def test_whole_modules_off(name):
    raw = ast.parse((HERE / name).read_bytes())
    s3 = ast.parse(baseline(S3, name))
    if name == "demo_autopilot.py":
        def unchanged(tree):
            return {f.name: ast.dump(f) for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
                    and f.name in {"_log_tick_profile", "_tick_once", "cancel", "_nflb_skip_tiny_hop", "send"}}

        # Pin the one T43 empty-sector hook to its exact location and body.
        # No K3 changes to these five functions are permitted, even when enabled.
        anchor = "                memory = getattr(self, 'visits', None)\n                if memory is not None and hs:"
        hook = ('                if getattr(self, "_arrival_relook", None) and not hs and '
                'self._arrival_relook.try_empty(self, half, seq):\n                    return\n')
        reference = baseline(S3, name).decode()
        assert reference.count(anchor) == 1
        expected = ast.parse(reference.replace(anchor, hook + anchor))
        assert len(unchanged(raw)) == 5 and unchanged(raw) == unchanged(expected)
    disabled = AutoStopOff().visit(V45Off().visit(raw))
    assert ast.dump(disabled) == ast.dump(s3)
    if name in ("demo_autopilot.py", "marker_pulls.py"):
        disabled = Off().visit(disabled)
    assert ast.dump(disabled) == ast.dump(ast.parse(baseline(C, name)))


@pytest.mark.parametrize("k,mode", [(4, "active"), (-1, "shadow"), (5, "yes")])
def test_reject_unknown_settings(k, mode):
    with pytest.raises(ValueError):
        LocalStreak(k, mode)


def test_real_parameter_defaults_and_opt_in(tmp_path):
    init, = [f for cls in ast.parse((HERE / "demo_autopilot.py").read_bytes()).body
             if isinstance(cls, ast.ClassDef) and cls.name == "DemoAutopilot"
             for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "__init__"]
    start, = [i for i, stmt in enumerate(init.body) if isinstance(stmt, ast.Assign)
              and ast.unparse(stmt.targets[0]) == "self.nflb_local_streak_k"]
    declarations = compile(ast.Module(body=init.body[start:start + 4], type_ignores=[]), "K3", "exec")
    for k, mode in ((0, "active"), (5, None), (5, "active")):
        params = {"nflb_local_streak_mode": mode} if mode is not None else {}
        if k:
            params["nflb_local_streak_k"] = k
        node = NS(out=tmp_path, declare_parameter=lambda key, default, p=params: NS(value=p.get(key, default)))
        exec(declarations, {"self": node})  # noqa: S102
        assert node.nflb_local_streak_k == k
        if k:
            assert node._k3.mode == (mode or "shadow")
        else:
            assert not hasattr(node, "_k3")

    # The unified knob must activate the policy, not just record shadow candidates.
    for window in (0, 5, 4, True, 5.5):
        params = {"nflb_local_escape_streak": window}
        node = NS(out=tmp_path, declare_parameter=lambda key, default, p=params: NS(value=p.get(key, default)))
        if window not in (0, 5):
            with pytest.raises(ValueError):
                exec(declarations, {"self": node})  # noqa: S102
            continue
        exec(declarations, {"self": node})  # noqa: S102
        assert node.nflb_local_streak_k == window
        if window:
            assert node._k3.mode == "active"
        else:
            assert not hasattr(node, "_k3")


def rig(tmp_path, mode="shadow", *, wall=False, budget=300., tiny=False, last_call=True):
    """Real sweep graph, goal checks, native navigate/send wrappers, event file and cancel."""
    mgr = planner()
    mgr.budget_aware = mgr.tour_commit_enabled = True
    mgr.last_call_enabled = last_call
    grid = np.zeros((80, 100), np.int8)
    if wall:
        grid[:, 60] = 100
    mgr.plan_free_cells = mgr.plan_occ_cells = grid.size
    n = selection_node(.5 if tiny else 0., mgr)
    del n._nflb_pick_pose, n.event
    n.nflb_local_streak_k = 5 if mode else 0
    n.inject_tiny = tiny
    if mode:
        n._k3 = LocalStreak(5, mode, out=tmp_path)
    n.out = tmp_path
    n.out.mkdir(exist_ok=True)
    n._nflb_ensure = lambda: mgr
    n._idle_pairs = deque()
    n._strike_at = n.map_msg = n.goal = n.near_sector = n.furniture_goal = None
    n._pose = lambda: (1., 2., 0.)
    n._temp_goal_blocks, n.sweep_queue, n.visited = [], [], []
    n.fast_escape = n.pending = n.adaptive = n.marker_reacquire = n.virtual = False
    n.plan = {}
    n._publish_plan = n._exec_heartbeat = Mock()
    n.measured = lambda name, call: call()
    n.scan_half_fov = lambda: .5
    n.started = n.now()
    n.limit = budget + mgr.budget_reserve_s
    n._zone_waiting = lambda: False
    n._allowed = lambda xy: [True]
    n._goal_mask = lambda pts, *a, **kw: np.ones(len(pts), bool)
    n.get_clock, n.get_logger = Mock(), Mock()
    n.travel_speed = .306
    n.trace = []
    n.nav, n.spin = Mock(), Mock()
    n._abandoned = set()
    n.goals_rejected = n.goals_lost = n.late_cancelled = 0
    n.finished = n.perimeter_scan = False
    n.perimeter_goal = n.inline = None
    n.goal_response_timeout = 1.
    n.pulls = NS(active=None)

    def request(goal):
        point = goal.pose.pose.position
        n.trace.append(("send", point.x, point.y, goal.pose.pose.orientation.z, goal.behavior_tree))
        if n.inline == "send_error":
            raise OSError("send")
        future = n.future = Mock()
        future.done.return_value = False
        if n.inline:
            future.add_done_callback.side_effect = lambda cb: respond(future, n.inline, cb)
        return future

    n.nav.send_goal_async.side_effect = request
    n._wrap_send(n.nav)
    n.scene = grid, .1, (0., 0., 0.), np.array([1., 2.])
    return n


def respond(future, outcome="accept", callback=None):
    future.done.return_value = True
    if outcome == "error":
        future.result.side_effect = OSError("response")
    else:
        future.result.return_value.accepted = outcome == "accept"
    (callback or future.add_done_callback.call_args.args[0])(future)


def step(n, x=2., y=2., *, others=(8.,), dispatch=True, timer=True):
    mgr = n._nflb
    mgr.tour = [pose(x, y)] + [pose(v, 2.) if isinstance(v, float) else v for v in others]
    if n.inject_tiny:
        mgr.tour.insert(0, pose(1.1, 2.))
    with patch.object(demo, "frontier_goals_outside", return_value=[np.array([2., 6.])]):
        target = n._frontier_then_local(*n.scene, [])[0]
    if dispatch:
        n.navigate(target, 0., "explore")
        if not n.inline:
            respond(n.future)
        n.goal.cancel_goal_async.side_effect = lambda: n.trace.append(("cancel", len(n.trace)))
        n.cancel()
        n.goal = None
        if timer:
            n._virtual_timer_tick()
    return tuple(target)


def run(n, xs):
    choices = []
    for x in xs:
        choices.append((step(n, x), [p.xy for p in n._nflb.tour]))
    return choices, n.trace, n.events, (n.out / "events.jsonl").read_bytes()


@pytest.mark.parametrize("count,expected", [(4, 0), (5, 0), (6, 1), (10, 1), (11, 1), (12, 2)])
def test_only_sixth_sent_consumes_window(tmp_path, count, expected):
    n = rig(tmp_path)
    run(n, [2.] * count)
    assert n._k3.triggered == n._k3.written == expected
    assert len(n._k3.stops) == count % 6
    assert (tmp_path / "k3_current.json").exists() == bool(expected)


@pytest.mark.parametrize("xy,hit", [((5., 5.), True), ((5.000001, 2.), False), ((2., 5.000001), False)])
def test_full_precision_both_axes_and_slide(tmp_path, xy, hit):
    n = rig(tmp_path, "active")
    run(n, [2.] * 5)
    assert step(n, *xy) == ((8., 2.) if hit else xy)
    assert n._k3.triggered == int(hit)
    if hit:
        assert n._k3.records[0]["prior"] == [(2., 2.)] * 5
        assert n._k3.records[0]["candidate"] == xy
        assert [p.xy for p in n._nflb.tour] == [(8., 2.), xy]
        assert not n._nflb.visited_poses
    else:
        run(n, [2.] * 5)
        assert not n._k3.triggered
        assert step(n) == (8., 2.)


@pytest.mark.parametrize("tiny", [False, True])
def test_shadow_byte_exact_and_mock_ros_order(tmp_path, tiny):
    base = rig(tmp_path / "off", None, tiny=tiny)
    shadow = rig(tmp_path / "shadow", tiny=tiny)
    xs = [2., 2.5, 3., 3.5, 5., 2.] * 2
    assert run(base, xs) == run(shadow, xs)
    assert [r[0] for r in shadow.trace] == ["send", "cancel"] * 12
    assert len([e for e in shadow.events if e["event"] == "navigate"]) == 12
    assert not list(base.out.glob("k3*"))
    _, rows = snapshots(shadow.out)
    assert len(rows) == 2 and all(r["outside_available"] and not r["promoted"] for r in rows)
    assert [r["dispatch"] for r in rows] == [6, 12]
    assert b"k3" not in (shadow.out / "events.jsonl").read_bytes()


@pytest.mark.parametrize("case", ["wall", "blocked", "budget", "inside", "empty", "done", "tier", "bad", "error"])
def test_fallback(tmp_path, case):
    n = rig(tmp_path, "active", wall=case == "wall", budget=20. if case == "budget" else 300.,
            last_call=case != "blocked")
    run(n, [2.] * 5)
    if case == "blocked":
        n._allowed = lambda xy: [xy[0] != 8.]
    if case == "error":
        def fail(xy):
            if xy[0] == 8.:
                raise OSError("probe")
            return [True]
        n._allowed = fail
    if case == "done":
        n._nflb._is_pose_done = lambda p: p.xy[0] == 8.
    if case == "tier":
        n._nflb.t1_strict_stage3 = True
    others = {"inside": (5.,), "empty": (), "bad": (float("nan"),),
              "tier": (pose(8., 2., tier=2),)}.get(case, (8.,))
    assert step(n, others=others) == (2., 2.)
    assert n._k3.records[0]["outside_available"] is (None if case == "error" else False)
    assert n._k3.probe_failures == int(case == "error")


@pytest.mark.parametrize("attrs", [{"_priority_marker": 0}, {"_inspection_id": 0}, {"targeting": 0},
                                 {"_inspection_wait": (1,)}, {"pulls": NS(active=(2,))},
                                 {"action_kind": "marker_pull"}, {"action_kind": "confirm"},
                                 {"action_kind": "inspect"}, {"pending": True, "action_kind": "approach"}])
def test_marker_reservations(tmp_path, attrs):
    n = rig(tmp_path, "active")
    run(n, [2.] * 5)
    vars(n).update(attrs)
    assert step(n, dispatch=False) == (2., 2.)
    assert n._k3.decision is None and len(n._k3.stops) == 5
    assert n._nflb.tour[0].xy == (2., 2.)


def test_pull_wins_and_no_send_does_not_consume(tmp_path):
    n = rig(tmp_path, "active")
    run(n, [2.] * 5)
    with patch.object(n, "_marker_pull", return_value=(10, np.array([4., 4.]), 1., 3.)):
        assert step(n, dispatch=False) == (4., 4.)
        assert n.pull_choice[0] == 10
    with patch.object(demo.Autopilot, "navigate"):
        assert step(n, dispatch=False) == (8., 2.)
        n.navigate((8., 2.), 0., "explore")
    assert n._k3.triggered == 0 and len(n._k3.stops) == 5
    assert step(n, others=(4., 7., 8.)) == (7., 2.)
    assert n._k3.records[0]["promoted"] is True
    assert [p.xy[0] for p in n._nflb.tour] == [7., 2., 4., 8.]
    assert n._nflb.last_prefix_len + n._nflb.last_tail_len == 4


def test_write_errors_retry_and_summary(tmp_path):
    n = rig(tmp_path / "shadow")
    ref = run(rig(tmp_path / "off", None), [2.] * 12)
    destination = n.out / "k3_current.json"
    real_replace = Path.replace

    def fail_k3(path, dest):
        if dest.name == "k3_streak.jsonl":
            raise OSError("injected publish failure")
        return real_replace(path, dest)

    with patch.object(Path, "replace", fail_k3):
        assert run(n, [2.] * 12) == ref
        assert not destination.exists()
        assert n._k3.counts["unwritten"] == 2
        assert n._k3.write_failures == 7
    with patch.object(Path, "write_bytes", return_value=1):
        n._k3.flush(n.out)
    assert n._k3.write_failures == 8 and not destination.exists()
    n._k3.flush(n.out, final=True)
    assert n._k3.written == 2 and n._k3.counts["unwritten"] == 0
    summary, rows = snapshots(n.out)
    assert len(rows) == 2 and summary == n._k3.counts
    with patch.object(Path, "replace", fail_replace("k3_summary.json")):
        n._k3.flush(n.out, final=True)
    assert n._k3.summary_failures == 1 and n._k3.write_failures == 8


def test_buffer_failure_is_counted(tmp_path):
    n = rig(tmp_path)
    run(n, [2.] * 5)

    class Broken(list):
        def append(self, item):
            raise MemoryError("injected")

    n._k3.records = Broken()
    step(n)
    assert n._k3.triggered == n._k3.buffer_failures == 1
    assert n._k3.written == n._k3.counts["unwritten"] == 0 and not n._k3.stops


@pytest.mark.parametrize("mode", ["shadow", "active"])
def test_precomputed_and_stale_preview_preserve_validated_head(tmp_path, mode):
    n = rig(tmp_path, mode)
    run(n, [2.] * 5)
    n.nflb_precompute_next_enabled = True
    n._consume_nflb_precomputed = lambda *a, **kw: n._nflb.tour[0]
    n._k3.probe = (pose(2., 2.),)
    with patch.object(n, "_nflb_pick_pose", side_effect=AssertionError("second plan")):
        assert step(n) == (2., 2.)
    assert n._k3.records[0]["outside_available"] is None
    assert n._k3.probe_failures == 1


def test_failed_history_breaks_streak(tmp_path):
    n = rig(tmp_path)
    run(n, [2.] * 4)
    n._k3._accepted(pose(float("nan"), 2.), 5, None)
    assert n._k3.history_failures == 1 and not n._k3.stops
    run(n, [2.] * 5)
    assert not n._k3.triggered


def test_no_budget_and_tiny_hop(tmp_path):
    n = rig(tmp_path, "active", tiny=True)
    n._nflb.budget_aware = False
    run(n, [2.] * 5)
    assert step(n) == (8., 2.)
    assert [p.xy for p in n._nflb.tour] == [(8., 2.), (2., 2.)]
    assert n._k3.records[0]["candidate"] == (2., 2.)


def test_after_marker_acquisition_during_probe(tmp_path):
    n = rig(tmp_path, "active")
    run(n, [2.] * 5)

    def allowed(xy):
        if xy[0] == 8.:
            n._priority_marker = 0
        return [True]

    n._allowed = allowed
    assert step(n, dispatch=False) == (2., 2.)
    assert n._priority_marker == 0
    assert [p.xy for p in n._nflb.tour] == [(2., 2.), (8., 2.)]


def test_keep_published_snapshot_and_account_for_final_loss(tmp_path):
    n = rig(tmp_path)
    run(n, [2.] * 6)
    target = n.out / "k3_current.json"
    previous = target.read_bytes()
    with patch.object(Path, "replace", fail_replace("k3_streak.jsonl")):
        run(n, [2.] * 6)
        n._k3.flush(n.out, final=True)
    summary = failure_report(n)
    assert summary["write_failures"] == 2 and summary["missing"] == 1
    assert summary["buffered"] == 2 and summary["written"] == 1
    assert target.read_bytes() == previous


def test_last_call_reserve_is_respected(tmp_path):
    n = rig(tmp_path, "active", budget=40.)
    n._nflb.last_call_margin_s = 48.
    run(n, [2.] * 5)
    assert step(n) == (2., 2.)
    assert n._nflb.last_f1_events and n._k3.records[0]["outside_available"] is False


def test_new_heading_and_failed_promotion(tmp_path):
    n = rig(tmp_path, "active")
    n._nflb.yaw_departure_opt_enabled = n._nflb.heading_set_cover_enabled = True
    run(n, [2.] * 5)
    with patch.object(n._nflb, "optimize_stop_yaw", side_effect=[.1, .2]) as optimize:
        assert step(n) == (8., 2.)
        assert optimize.call_args.kwargs["next_xy"] == (2., 2.)
        assert n._nflb.tour[0].yaw == .2
    run(n, [2.] * 5)
    with patch.object(n._nflb, "optimize_stop_yaw", side_effect=[.1, ValueError("old map")]):
        assert step(n) == (2., 2.)
        assert n._nflb.tour[0].yaw == .1
        assert n._k3.probe_failures == 1


def test_active_replacement_must_break_previous_five_box(tmp_path):
    n = rig(tmp_path, "active")
    run(n, [3.] * 5)
    # The baseline would expand the box rightwards. Do not replace it with
    # another sixth request that would still be local to the actual five.
    assert step(n, 6., others=(1., 8.)) == (8., 2.)


@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_alternative_uses_only_pure_tier_check(tmp_path, mode):
    n = rig(tmp_path, mode)
    run(n, [2.] * 5)
    n.tiers = NS(tier=1, safe_hops=Mock(side_effect=lambda node, robot, poses, key: poses),
                 hop_clear=Mock(return_value=False), consume=Mock(return_value=False))
    assert step(n) == (2., 2.)
    assert n._k3.records[0]["outside_available"] is False
    assert n.tiers.hop_clear.call_args.args[-1] == (8., 2.)
    assert all(p.xy != (8., 2.) for call in n.tiers.safe_hops.call_args_list for p in call.args[2])


def request_only(n, x=2.):
    target = step(n, x, dispatch=False)
    n.navigate(target, 0., "explore")
    return n.future


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize("count", [4, 5])
@pytest.mark.parametrize("outcome,inline", [
    ("reject", True), ("reject", False), ("error", True), ("error", False),
    ("lost", False), ("blocked", False), ("send_error", False),
])
def test_only_accepted_counts(tmp_path, mode, count, outcome, inline):
    n = rig(tmp_path, mode)
    run(n, [2.] * count)
    before = list(n._k3.stops)
    target = step(n, 3., dispatch=False)
    assert target == ((8., 2.) if mode == "active" and count == 5 else (3., 2.))
    assert n._nflb.tour[0].xy == (3., 2.)
    if outcome == "blocked":
        with patch.object(n.blocked, "blocks", return_value=True):
            n.navigate(target, 0., "explore")
    elif outcome == "send_error":
        n.inline = "send_error"
        with pytest.raises(OSError, match="send"):
            n.navigate(target, 0., "explore")
        assert n._nflb.tour[0].xy == (3., 2.)
        n.pending = False  # parent sets pending before calling the failing transport
    elif outcome == "lost":
        n.navigate(target, 0., "explore")
        n._req_wall -= 2.
        assert n._check_goal_request()
        assert n.goals_lost == 1
    else:
        n.inline = outcome if inline else None
        n.navigate(target, 0., "explore")
        if not inline:
            assert n._k3.pending[0] is n.future and list(n._k3.stops) == before
            respond(n.future, outcome)
        assert n.events[-1]["event"] in {"goal_rejected", "action_error", "nflb_result"}
    assert n._k3.decision is n._k3.pending is None
    assert list(n._k3.stops) == before and not n._k3.triggered and not n._k3.records
    n.inline = None
    if count == 4:
        n._nflb._force_replan = False  # supply the same next tour after each failure
        assert step(n, 4.7) == (4.7, 2.)
        assert len(n._k3.stops) == 5 and not n._k3.triggered


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize("late_first", [True, False])
def test_late_accept_cannot_consume_newer_request(tmp_path, mode, late_first):
    n = rig(tmp_path, mode)
    run(n, [2.] * 5)
    lost = request_only(n, 3.)
    n._req_wall -= 2.
    assert n._check_goal_request()
    n._nflb._force_replan = False
    current = request_only(n, 4.7)
    if late_first:
        respond(lost)
        assert n._k3.pending[0] is current and not n._k3.triggered
    respond(current)
    if not late_first:
        respond(lost)
    lost.result.return_value.cancel_goal_async.assert_called_once()
    respond(current)  # duplicate delivery cannot record a second row or seed a new window
    assert n._k3.pending is None and not n._k3.stops
    row, = n._k3.records
    assert row["dispatch"] == 7 and row["candidate"] == (4.7, 2.)


@pytest.mark.parametrize("inline", [True, False])
def test_promotion_waits_for_accept_and_keeps_new_plan(tmp_path, inline):
    n = rig(tmp_path, "active")
    n.inline = "accept" if inline else None
    run(n, [2.] * 5)
    fut = request_only(n)
    if not inline:
        assert n._nflb.tour[0].xy == (2., 2.)
        n._nflb.tour[:] = [pose(6., 2.)]
        respond(fut)
    assert n._nflb.tour[0].xy == ((8., 2.) if inline else (6., 2.))
    assert n._k3.records[0]["sent"] == (8., 2.) and not n._k3.stops


@pytest.mark.parametrize("change,busy", [
    ({}, True), ({"hypothesis_gen": 3}, False), ({"confirmed": True}, False),
    ({"parent_confirm_ready_at": 320.}, False), ({"parent_confirm_ready_at": 320.001}, True),
    ({"close_approach_failed": True, "close_approach_failed_gen": 2}, False),
    ({"close_approach_failed": True, "close_approach_failed_gen": 1}, True),
    ({"quality_ranges": [1.6] * 5}, False), ({"quality_points": []}, False),
])
def test_close_confirmation_gate(tmp_path, change, busy):
    n = rig(tmp_path, "active")
    run(n, [2.] * 5)
    n.started, n.limit, n.now = 0., 600., lambda: 350.
    n.confirm_close_gate, n.confirm_close_min_obs, n.confirm_close_fallback_s = True, 4, 30.
    n.scene = np.zeros((120, 100), np.int8), .1, (0., 0., 0.), np.array([2., 6.])
    n._pose = lambda: (2., 6., 0.)
    n._nflb.plan_free_cells = n._nflb.plan_occ_cells = n.scene[0].size
    n._k3.stops = deque([(2., 6.)] * 5, maxlen=5)
    tr = {"confirmed": False, "parent_confirm_ready_at": 347., "parent_confirm_gen": 2, "hypothesis_gen": 2,
          "quality_points": [(4.4, 6., .4)] * 5, "quality_stamps": [345., 345.5, 346., 346.5, 347.],
          "quality_ranges": [2.45] * 4 + [1.60], "quality_closest": 1.6}
    n.tracks = {41: {"confirmed": True}, 42: tr}
    assert n._parent_confirm_obs(tr) == 5 and n._r1_close_obs_count(tr) == 1
    tr.update(change)
    before = tr.copy()
    assert step(n, 3.4, 6., others=(pose(2., 10.),)) == ((3.4, 6.) if busy else (2., 10.))
    assert tr == before and n._k3.triggered == int(not busy)


@pytest.mark.parametrize("seconds", [.5, .99999, 1., 1.1])
@pytest.mark.parametrize("inline", [False, True])
def test_shadow_observation_after_real_tick_profile(tmp_path, seconds, inline):
    observed = []

    def profiled(n):
        run(n, [2.] * 5)
        n.stall_attribution, n.timings = True, {}
        n.inline = "accept" if inline else None
        clock = [0.]
        if hasattr(n, "_k3"):
            original = n._k3._outside

            def expensive(*args):
                observed.append(n._in_tick)
                clock[0] += .02
                return original(*args)

            n._k3._outside = expensive

        def select():
            clock[0] += seconds
            n.timings["selection"] = [10.]
            request_only(n)

        n._tick_once = select
        with patch.object(demo.time, "perf_counter", side_effect=lambda: clock[0]):
            n.tick()
        if not inline:
            respond(n.future)
        n._virtual_timer_tick()
        profiles = [e for e in n.events if e["event"] == "tick_profile"]
        assert len(profiles) == int(seconds >= 1.)
        return n.trace, n.events, (n.out / "events.jsonl").read_bytes()

    shadow = rig(tmp_path / "shadow")
    assert profiled(shadow) == profiled(rig(tmp_path / "off", None))
    assert observed == [False]
    _, (row,) = snapshots(shadow.out)
    assert row["outside_available"] and not row["promoted"] and len(row["prior"]) == 5



def fail_replace(name):
    replace = Path.replace

    def fail(path, dest):
        if dest.name == name:
            raise OSError("injected " + name)
        return replace(path, dest)

    return fail


def failure_report(n):
    return json.loads((n.out / f"k3_failure.{n._k3.run_id}.json").read_text())


def snapshots(out, pointer=None):
    if pointer is None:
        pointer = json.loads((out / "k3_current.json").read_text())
    pair = Path("k3") / pointer["run_id"] / str(pointer["revision"])
    assert Path(pointer["jsonl"]) == pair / "k3_streak.jsonl"
    assert Path(pointer["summary"]) == pair / "k3_summary.json"
    summary = json.loads((out / pointer["summary"]).read_text())
    rows = list(map(json.loads, (out / pointer["jsonl"]).read_text().splitlines()))
    assert summary["run_id"] == pointer["run_id"]
    assert len(rows) == summary["written"]
    assert all(r["run_id"] == summary["run_id"] for r in rows)
    assert summary["missing"] == summary["triggered"] - len(rows)
    return summary, rows


def reportable(n):
    """Attributes read by the real DemoAutopilot.finish() report."""
    n.trail = NS(points=[])
    n._end_furniture_dwell = Mock()
    n.seen_min_distance = n._novel_min_distance = lambda: 1.
    n.room_reg = n.room = n.raised = n.bump_walls = None
    n.seen_face = n.view_exhausted = n.too_high_skip = []
    for name in ("depth_skipped_blur", "scan_w", "blur_w", "seen_range", "seen_edge", "scan_clearance",
                 "virtual_clearance", "view_rules", "face_bins", "nav_outages", "nav_down_total", "goal_prefilter",
                 "strike_limit", "abort_snapshots", "scan_repositions", "clearance_relaxed", "room_rejected",
                 "recoveries", "bump_recoveries", "unblocks", "no_progress", "idle_escapes", "raised_skipped_views",
                 "track_reseed", "track_reseeds"):
        setattr(n, name, 0)


@pytest.mark.parametrize("exit_path,ok", [
    ("normal", True), ("keyboard", True), ("keyboard", False), ("external", False), ("return", False),
])
def test_main_finalizes_before_timer_even_without_ros(tmp_path, exit_path, ok):
    from rclpy import executors

    class Shutdown(Exception):
        pass

    n = rig(tmp_path)
    run(n, [2.] * 5)
    step(n, timer=False)
    assert n._k3.counts["unwritten"] == 1 and not list(tmp_path.glob("k3*"))
    reportable(n)

    def spin(node):
        if exit_path == "normal":
            node.finish("timeout")
        elif exit_path == "keyboard":
            raise KeyboardInterrupt
        elif exit_path == "external":
            raise Shutdown

    ros = Mock()
    ros.spin.side_effect = spin
    ros.ok.return_value = ok
    with (patch.object(demo, "DemoAutopilot", return_value=n), patch.object(demo, "rclpy", ros),
          patch.object(executors, "ExternalShutdownException", Shutdown),
          patch.object(demo.Autopilot, "destroy_node", create=True) as destroy,
          patch.object(demo.Autopilot, "finish") as finish,
          patch.object(n._k3, "_publish", wraps=n._k3._publish) as publish):
        demo.main()
        assert publish.call_count == 3
        destroy.assert_called_once()
        ros.try_shutdown.assert_called_once()
        if ok:
            finish.assert_called_once_with("timeout" if exit_path == "normal" else "interrupted")
        else:
            finish.assert_not_called()
    summary, rows = snapshots(tmp_path)
    assert summary == n._k3.counts and summary["missing"] == 0 and rows[0]["dispatch"] == 6


def test_final_retry_and_pending_discard(tmp_path):
    n = rig(tmp_path)
    run(n, [2.] * 5)
    step(n, timer=False)
    pending = request_only(n)
    with patch.object(Path, "write_bytes", side_effect=OSError("unavailable")):
        n._k3.finish(tmp_path)
    respond(pending)
    assert n._k3.pending is None and not n._k3.stops
    with patch.object(demo.Autopilot, "destroy_node", create=True):
        n.destroy_node()
    summary, rows = snapshots(tmp_path)
    assert len(rows) == summary["write_failures"] == summary["failure_report_failures"] == 1
    assert summary["summary_failures"] == 0
    assert summary["missing"] == 0


@pytest.mark.parametrize("new_count", [0, 6])
def test_reused_out_clear_old_rows_and_match_summary(tmp_path, new_count):
    old = rig(tmp_path)
    run(old, [2.] * 12)
    old._k3.finish(tmp_path)
    old_summary, rows = snapshots(tmp_path)
    assert len(rows) == 2
    new = rig(tmp_path, "active")
    fresh, rows = snapshots(tmp_path)
    assert not rows and fresh["run_id"] != old_summary["run_id"]
    if new_count:
        run(new, [2.] * new_count)
    new._k3.finish(tmp_path)
    summary, rows = snapshots(tmp_path)
    assert summary == new._k3.counts and summary["run_id"] == fresh["run_id"]
    assert len(rows) == new_count // 6 and summary["missing"] == 0
    empty = LocalStreak(5, "shadow")
    empty.flush(tmp_path, final=True)
    assert snapshots(tmp_path) == (empty.counts, [])



def test_destroy_before_observation_retains_accepted_unknown(tmp_path):
    n = rig(tmp_path)
    run(n, [2.] * 5)
    n.inline = "accept"
    n._in_tick = True
    request_only(n)
    with patch.object(demo.Autopilot, "destroy_node", create=True):
        n.destroy_node()
    summary, rows = snapshots(tmp_path)
    assert summary["probe_failures"] == 1 and not summary["missing"]
    assert rows[0]["outside_available"] is None


def test_reused_directory_cannot_replace_old_jsonl(tmp_path):
    old = rig(tmp_path)
    run(old, [2.] * 6)
    old._k3.finish(tmp_path)
    previous = snapshots(tmp_path)
    with patch.object(Path, "replace", fail_replace("k3_streak.jsonl")):
        new = rig(tmp_path)
        run(new, [2.] * 6)
        new._k3.finish(tmp_path)
    assert snapshots(tmp_path) == previous
    summary = failure_report(new)
    assert summary["missing"] == 1 and summary["write_failures"] == 8
    assert all(summary[k] == v for k, v in new._k3.counts.items())


def test_stale_tail_after_inline_acceptance_is_unknown(tmp_path):
    n = rig(tmp_path)
    run(n, [2.] * 5)
    n.inline = "accept"

    def select():
        request_only(n)
        n._nflb.tour[1] = pose(4., 2.)

    n._tick_once = select
    n.tick()
    n._virtual_timer_tick()
    summary, rows = snapshots(tmp_path)
    assert summary["probe_failures"] == 1 and rows[0]["outside_available"] is None


def inspection(n, mid=42):
    n.event("inspection", id=mid)
    if n.marker_reacquire:
        n.targeting = mid
    n.send(n.nav, Mock(), "approach", 45.)
    return n.future


def reacquire(n, mid=42):
    """The parent's _reacquire_tick: no inspection event, only targeting and the approach."""
    n.targeting = mid
    n.send(n.nav, Mock(), "approach", 45.)
    return n.future


def fail(n, future, outcome):
    if outcome == "lost":
        # A fixed wait keeps the public goal_response_lost event identical across modes.
        with patch.object(demo.time, "monotonic", return_value=n._req_wall + 2.):
            assert n._check_goal_request()
    else:
        respond(future, outcome)


def audit(n):
    """Every K3 request hook must leave each attribute binding of the parent node untouched."""
    def checked(hook):
        def call(*args, **kwargs):
            before = {key: id(value) for key, value in vars(n).items()}
            try:
                return hook(*args, **kwargs)
            finally:
                assert {key: id(value) for key, value in vars(n).items()} == before
        return call

    for name in ("new_inspection", "approach_sent", "approach_unsent", "resolve", "bind"):
        setattr(n._k3, name, checked(getattr(n._k3, name)))


def approach_goal(x=3.4, y=6.):
    return NS(pose=NS(pose=NS(position=NS(x=x, y=y), orientation=NS(z=0.))), behavior_tree="")


def test_k3_module_only_reads_the_parent_node():
    """R7. Stores and deletes are confined to the K3 object, its decision and its request record."""
    tree = ast.parse((HERE / "nflb_escape.py").read_bytes())
    stored = set()
    for item in ast.walk(tree):
        if isinstance(item, (ast.Attribute, ast.Subscript)) and isinstance(item.ctx, (ast.Store, ast.Del)):
            root = item
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            assert isinstance(root, ast.Name), ast.unparse(item)
            stored.add(root.id)
        if isinstance(item, ast.Name):
            assert item.id not in {"setattr", "delattr", "vars", "globals", "exec", "eval"}, item.lineno
        if isinstance(item, ast.Attribute):
            assert not item.attr.startswith("__"), ast.unparse(item)
        if isinstance(item, (ast.Assign, ast.AnnAssign, ast.NamedExpr)):
            # The node is never renamed to one of the owned names.
            assert not (isinstance(item.value, ast.Name) and item.value.id == "node"), item.lineno
    assert stored == {"self", "choice", "decision", "approach"}
    # The parent calls K3 through these entry points only, and K3 holds no node reference.
    hooks = ast.parse((HERE / "demo_autopilot.py").read_bytes())
    calls = {ast.unparse(c.func) for c in ast.walk(hooks) if isinstance(c, ast.Call)
             and ast.unparse(c.func).startswith("self._k3.")}
    assert calls == {"self._k3." + name for name in (
        "choose", "new_inspection", "approach_unsent", "approach_sent", "dispatch", "flush",
        "after_tick", "finish", "bind", "resolve")}


@pytest.mark.parametrize("reacquiring", [False, True])
@pytest.mark.parametrize("outcome,inline", [
    ("reject", True), ("reject", False), ("error", True), ("error", False), ("lost", False),
    ("bumper", False), ("filtered", False), ("send_error", False),
])
def test_failed_approach_leaves_parent_and_public_log_identical_in_all_modes(tmp_path, outcome, inline, reacquiring):
    """R7. OFF, shadow and active keep the same parent IDs, request order and events.jsonl."""
    def exercise(mode):
        n = rig(tmp_path / (mode or "off"), mode)
        n.marker_reacquire = reacquiring
        run(n, [2.] * 5)
        n.tracks = {42: {"confirmed": False, "hypothesis_gen": 1}}
        n._mark_close_approach_failed = Mock()
        if mode:
            audit(n)
        n.event("inspection", id=42)
        if reacquiring:
            n.targeting = 42
        if outcome in ("bumper", "filtered"):
            if outcome == "bumper":
                n.bumper_escape = NS(hits=1, allowed=lambda xy: [False])
            else:
                n._allowed = lambda xy: [False]
            n.navigate((3.4, 6.), 0., "approach")
        elif outcome == "send_error":
            n.inline = "send_error"
            with pytest.raises(OSError, match="send"):
                n.send(n.nav, approach_goal(), "approach", 45.)
            n.pending = False
        else:
            n.inline = outcome if inline else None
            n.send(n.nav, approach_goal(), "approach", 45.)
            if not inline:
                fail(n, n.future, outcome)
        if mode:
            assert not escape.marker_busy(n)
        return (n._inspection_id, getattr(n, "targeting", None), n.pending, n.goal, n.action_kind,
                n._mark_close_approach_failed.call_count, n.goals_lost, n.goals_rejected,
                n.trace, n.events, (n.out / "events.jsonl").read_bytes())

    off = exercise(None)
    assert off[:2] == (42, 42 if reacquiring else None)
    assert exercise("shadow") == off == exercise("active")


@pytest.mark.parametrize("mode", ["active", "shadow"])
@pytest.mark.parametrize("outcome,inline", [
    ("reject", True), ("reject", False), ("error", True), ("error", False), ("lost", False),
])
@pytest.mark.parametrize("stale_inspection", [None, 42, 7])
def test_failed_reacquire_releases_only_its_own_request(tmp_path, mode, outcome, inline, stale_inspection):
    """R2b. A failed marker_reacquire request stops reserving, and targeting stays with the parent."""
    n = rig(tmp_path, mode)
    n.marker_reacquire = True
    run(n, [2.] * 5)
    n.tracks = {42: {"confirmed": False, "hypothesis_gen": 1}}
    n._mark_close_approach_failed = Mock()
    n._inspection_id = stale_inspection
    audit(n)
    n.inline = outcome if inline else None
    future = reacquire(n)
    if not inline:
        assert escape.marker_busy(n) and n._k3.approach.future is future
        fail(n, future, outcome)
    assert n.targeting == 42 and n._inspection_id == stale_inspection
    assert not n.pending and n.goal is None and not escape.marker_busy(n)
    n.inline = None
    assert step(n) == ((8., 2.) if mode == "active" else (2., 2.))
    assert n._k3.triggered == 1 and n.targeting == 42
    # The next reacquisition of the same ID is a new request. A late answer to the
    # failed one cannot release it, and an accepted approach keeps its reservation.
    run(n, [2.] * 5)
    current = reacquire(n)
    assert n._k3.released(n) is None and n._k3.approach.future is current
    if outcome == "lost":
        respond(future, "accept")
        future.result.return_value.cancel_goal_async.assert_called_once()
    respond(current)
    assert n.goal is current.result.return_value and n._k3.released(n) is None
    assert n.targeting == 42 and escape.marker_busy(n)
    assert step(n, dispatch=False) == (2., 2.) and n._k3.triggered == 1


@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_failed_request_releases_only_the_ids_it_carried(tmp_path, mode):
    n = rig(tmp_path, mode)
    n.marker_reacquire = True
    run(n, [2.] * 5)
    n._mark_close_approach_failed = Mock()
    audit(n)
    fail(n, reacquire(n), "reject")
    assert not escape.marker_busy(n)
    for attr, mid in (("targeting", 43), ("_inspection_id", 42), ("_inspection_wait", (42,))):
        previous = getattr(n, attr, None)
        setattr(n, attr, mid)  # a reservation that the failed request never carried
        assert escape.marker_busy(n), attr
        assert step(n, dispatch=False) == (2., 2.) and n._k3.decision is None
        setattr(n, attr, previous)
    assert not escape.marker_busy(n)


@pytest.mark.parametrize("outcome,inline", [
    ("reject", True), ("reject", False), ("error", True), ("error", False), ("lost", False),
])
@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_failed_inspection_releases_only_its_own_reservation(tmp_path, outcome, inline, changed, mode):
    n = rig(tmp_path, mode)
    run(n, [2.] * 5)
    n.tracks = {42: {"confirmed": False, "hypothesis_gen": 1}}
    failed = []
    n._mark_close_approach_failed = lambda: failed.append(n._inspection_id)
    n.inline = outcome if inline else None
    audit(n)
    future = inspection(n)
    if not inline:
        assert escape.marker_busy(n) and n._k3.approach.future is future
        if outcome == "lost":
            n._req_wall -= 2.
            assert n._check_goal_request()
        else:
            respond(future, outcome)
    assert failed == ([] if outcome == "error" else [42])
    # The parent still owns the ID it reads when the last marker is confirmed.
    assert n._inspection_id == 42 and n._k3.released(n) == {"_inspection_id": 42}
    if changed:
        n.tracks[42]["hypothesis_gen"] += 1
    assert not escape.marker_busy(n)
    n.inline = None
    assert step(n) == ((8., 2.) if mode == "active" else (2., 2.))
    assert n._k3.triggered == 1 and n._inspection_id == 42


@pytest.mark.parametrize("mode", ["active", "shadow"])
@pytest.mark.parametrize("reacquiring", [False, True])
@pytest.mark.parametrize("replacement", [0, 42, 43])
@pytest.mark.parametrize("late_first", [False, True])
@pytest.mark.parametrize("late", ["accept", "reject", "error"])
@pytest.mark.parametrize("answer", ["accept", "reject"])
def test_abandoned_inspection_does_not_release_new_one(tmp_path, mode, reacquiring, replacement, late_first, late,
                                                       answer):
    """R2a. A late answer to the lost request never decides for the inspection that replaced it."""
    def carried(mid):
        return {"_inspection_id": mid, **({"targeting": mid} if reacquiring else {})}

    n = rig(tmp_path, mode)
    n.marker_reacquire = reacquiring
    audit(n)
    old = inspection(n)
    n._req_wall -= 2.
    assert n._check_goal_request()
    assert escape._approach_ids(n) == n._k3.released(n) == carried(42) and not escape.marker_busy(n)
    new = inspection(n, replacement)
    assert n._k3.released(n) is None and escape.marker_busy(n)
    if late_first:
        respond(old, late)
        assert n._k3.approach.future is new and escape.marker_busy(n)
    respond(new, answer)
    if not late_first:
        respond(old, late)
    assert escape._approach_ids(n) == carried(replacement)
    if answer == "accept":
        # The new request alone keeps its reservation, including a repeat of the failed ID.
        assert n.goal is new.result.return_value and n._k3.released(n) is None and escape.marker_busy(n)
        n.goal = None  # its own action result
    # Its own result or refusal releases it, and only the IDs it carried.
    assert n.goal is None and not n.pending and escape._approach_ids(n) == carried(replacement)
    assert n._k3.released(n) == carried(replacement) and not escape.marker_busy(n)


@pytest.mark.parametrize("seconds", [.5, .99999, 1., 1.1])
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("waiting", [False, True])
def test_close_gate_outside_shadow_profile(tmp_path, seconds, inline, waiting):
    seen = []
    original = escape._waiting_for_close_obs

    def exercise(n):
        run(n, [2.] * 5)
        n.confirm_close_gate = n.stall_attribution = True
        n.timings = {}
        n.inline = "accept" if inline else None
        n.tracks = {}
        if waiting:
            n.tracks[42] = {"parent_confirm_ready_at": 303., "parent_confirm_gen": 1, "hypothesis_gen": 1,
                            "quality_points": [(4.4, 6., .4)] * 5, "quality_stamps": [301., 301.5, 302., 302.5, 303.],
                            "quality_ranges": [2.45] * 4 + [1.60], "quality_closest": 1.6}
        clock = [0.]

        def charge(node, **kwargs):
            seen.append(node._in_tick)
            clock[0] += .00009
            return original(node, **kwargs)

        def select():
            clock[0] += seconds
            request_only(n)

        n._tick_once = select
        with (patch.object(escape, "_waiting_for_close_obs", charge),
              patch.object(demo.time, "perf_counter", side_effect=lambda: clock[0])):
            n.tick()
        if not inline:
            respond(n.future)
        assert sum(e["event"] == "tick_profile" for e in n.events) == int(seconds >= 1.)
        return n.trace, n.events, (n.out / "events.jsonl").read_bytes()

    shadow = rig(tmp_path / "shadow")
    assert exercise(rig(tmp_path / "off", None)) == exercise(shadow)
    assert seen == [False] and shadow._k3.triggered == int(not waiting)
    assert len(shadow._k3.stops) == (5 if waiting else 0)


@pytest.mark.parametrize("file,counter", [
    ("k3_streak.jsonl", "write_failures"), ("k3_summary.json", "summary_failures"),
    ("k3_current.json", "pointer_failures"),
])
@pytest.mark.parametrize("reuse", [True, False])
def test_atomic_publication_and_idle_retry(tmp_path, file, counter, reuse):
    n = rig(tmp_path)
    run(n, [2.] * 12)
    old = json.loads((tmp_path / "k3_current.json").read_text())
    previous = snapshots(tmp_path, old)
    with patch.object(Path, "replace", fail_replace(file)):
        if reuse:
            n = rig(tmp_path)
        else:
            run(n, [2.] * 6)
        assert snapshots(tmp_path) == previous
        assert n._k3.written == (0 if reuse else 2)
        assert n._k3.counts[counter] == 1
        assert n._k3.counts["missing"] == (0 if reuse else 1)
    n._virtual_timer_tick()  # no extra goal or record
    summary, rows = snapshots(tmp_path)
    assert summary == n._k3.counts and len(rows) == (0 if reuse else 3)
    assert summary[counter] == 1 and summary["missing"] == 0
    assert snapshots(tmp_path, old) == previous  # reader holding the old pointer
    current = (tmp_path / "k3_current.json").read_bytes()
    n._virtual_timer_tick()
    assert (tmp_path / "k3_current.json").read_bytes() == current


def test_persistent_summary_only_failure_real_filesystem(tmp_path):
    old = rig(tmp_path)
    run(old, [2.] * 12)
    previous = snapshots(tmp_path)
    new_id = "b" * 32
    root = tmp_path / "k3" / new_id
    for rev in range(1, 4):
        (root / str(rev) / "k3_summary.json.tmp").mkdir(parents=True)
    with patch.object(escape, "uuid4", return_value=NS(hex=new_id)):
        n = rig(tmp_path)
    assert snapshots(tmp_path) == previous
    for _ in range(6):
        step(n, timer=False)
    n._virtual_timer_tick()
    n._k3.finish(tmp_path)
    assert snapshots(tmp_path) == previous
    report = failure_report(n)
    assert report["stage"] == "summary" and report["summary_failures"] == 3
    assert report["missing"] == 1 and report["written"] == report["write_failures"] == 0
    n._k3.finish(tmp_path)
    summary, rows = snapshots(tmp_path)
    assert len(rows) == 1 and summary["run_id"] == new_id and summary["missing"] == 0


@pytest.mark.parametrize("mode", ["active", "shadow"])
@pytest.mark.parametrize("x,patches,expected", [(6.4, 1, 9.), (6.4, 2, 6.4), (7.2, 1, 7.2), (7.3, 1, 7.3)])
def test_tiny_alternative_keeps_tour_and_tries_next(tmp_path, mode, x, patches, expected):
    n = rig(tmp_path, mode)
    n.nflb_tiny_hop_skip_m = 1.2
    n._k3.stops.extend([(2., 6.)] * 5)
    n.scene = np.zeros((120, 140), np.int8), .1, (0., 0., 0.), np.array([6., 6.])
    n._pose = lambda: (6., 6., 0.)
    n._nflb.plan_free_cells = n._nflb.plan_occ_cells = n.scene[0].size
    selected = step(n, 2.5, 6., others=(pose(x, 6., patches), pose(9., 6.)))
    assert selected == ((expected, 6.) if mode == "active" else (2.5, 6.))
    assert n._k3.records[0]["outside_available"] is True
    assert sorted(p.xy[0] for p in n._nflb.tour) == [2.5, x, 9.]
    assert not n._nflb.visited_poses and all(e["event"] != "nflb_tiny_hop_skip" for e in n.events)


@pytest.mark.parametrize("verify,patches,count,skip", [
    (False, 1, 2, True), (False, 2, 2, False), (True, 1, 2, False), (False, 1, 1, False),
])
def test_tiny_predicate_matches_s3_head_without_mutation(tmp_path, verify, patches, count, skip):
    n = rig(tmp_path, "active")
    n.nflb_tiny_hop_skip_m = 1.2
    head = pose(6.4, 6., patches, verify)
    n._nflb.tour = [head, pose(9., 6.)][:count]
    robot = (6., 6.)
    assert escape._tiny_hop(n, head, robot) is skip
    assert len(n._nflb.tour) == count and not n._nflb.visited_poses and not n.events
    assert n._nflb_skip_tiny_hop(head, robot) is skip


@pytest.mark.parametrize("shutdown", [True, False])
def test_shadow_close_gate_uses_selection_clock_even_if_teardown_preempts_profile(tmp_path, shutdown):
    n = rig(tmp_path)
    run(n, [2.] * 5)
    n.inline = "accept"
    n._in_tick = n.confirm_close_gate = True
    n.tracks = {42: {"parent_confirm_ready_at": 276.001, "quality_points": [(4.4, 6., .4)] * 5,
                     "quality_stamps": [274., 274.5, 275., 275.5, 276.],
                     "quality_ranges": [2.45] * 4 + [1.6], "quality_closest": 1.6}}
    target = step(n, dispatch=False)
    n.now = lambda: 307.
    n.navigate(target, 0., "explore")
    assert n.action_start == 307.
    n.now = Mock(side_effect=RuntimeError("context lost")) if shutdown else lambda: 307.
    if not shutdown:
        n._k3.after_tick()
    n._k3.finish(tmp_path)
    summary, rows = snapshots(tmp_path)
    assert not rows and not summary["triggered"] and not summary["probe_failures"]
    assert len(n._k3.stops) == 5


@pytest.mark.parametrize("reason", ["bumper", "filtered", "send_error"])
def test_unsent_inspection_withdraws_reservation(tmp_path, reason):
    n = rig(tmp_path, "active")
    n.event("inspection", id=42)
    if reason == "send_error":
        n.inline = "send_error"
        with pytest.raises(OSError, match="send"):
            n.send(n.nav, Mock(), "approach", 45.)
    else:
        if reason == "bumper":
            n.bumper_escape = NS(hits=1, allowed=lambda xy: [False])
        else:
            n._allowed = lambda xy: [False]
        n.navigate((3.4, 6.), 0., "approach")
        assert not n.trace
    assert n._inspection_id == 42 and n._k3.released(n) == {"_inspection_id": 42}
    n.pending = False  # the parent sets pending before calling the failing transport
    assert not escape.marker_busy(n)
    n.event("inspection", id=42)
    assert n._k3.released(n) is None and escape.marker_busy(n)


def test_final_failure_report_survives_blocked_revision_directory(tmp_path):
    n = rig(tmp_path)
    (tmp_path / "k3").write_text("occupied")
    for _ in range(6):
        step(n, timer=False)
    n._k3.finish(tmp_path)
    report = failure_report(n)
    assert report["run_id"] == n._k3.run_id
    assert report["missing"] == report["write_failures"] == 1
    assert not report["failure_report_failures"] and not (tmp_path / "k3_current.json").exists()


@pytest.mark.parametrize("ok", [False, True])
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
@pytest.mark.parametrize("phase", ["before", "gate", "outside", "row", "after"])
def test_interrupted_shadow_observation_keeps_one_accepted_row(tmp_path, phase, error, ok):
    """R4a. An inline acceptance survives an interrupt at any point of its observation."""
    from rclpy import executors

    class Shutdown(Exception):
        pass

    n = rig(tmp_path)
    run(n, [2.] * 5)
    reportable(n)
    n.inline = "accept"
    n._tick_once = lambda: request_only(n)
    b = n._k3
    seen = []

    def interrupt(*args, **kwargs):
        seen.append((n.goal is not None, b._held is not None, b.triggered, len(b.records)))
        raise error

    class Once(list):
        def append(self, row):
            if not seen:
                interrupt()
            super().append(row)

    def spin(node):
        if phase == "after":
            node.tick()
            interrupt()
        elif phase == "row":
            b.records = Once()
            node.tick()
        else:
            target = {"before": (b, "after_tick"), "gate": (escape, "_waiting_for_close_obs"),
                      "outside": (b, "_outside")}[phase]
            with patch.object(*target, interrupt):
                node.tick()

    ros = Mock()
    ros.spin.side_effect = spin
    ros.ok.return_value = ok
    with (patch.object(demo, "DemoAutopilot", return_value=n), patch.object(demo, "rclpy", ros),
          patch.object(executors, "ExternalShutdownException", Shutdown),
          patch.object(demo.Autopilot, "destroy_node", create=True) as destroy,
          patch.object(demo.Autopilot, "finish") as finish):
        if error is SystemExit:
            with pytest.raises(SystemExit):
                demo.main()
        else:
            demo.main()
        destroy.assert_called_once()
        assert finish.call_count == int(ok and error is KeyboardInterrupt)
    # The request was accepted and held, uncounted, when the interrupt arrived.
    assert seen == [(True, phase != "after", int(phase in ("row", "after")), int(phase == "after"))]
    unknown = phase in ("before", "gate", "outside")
    for _ in range(2):  # a repeated teardown cannot add a second row or count
        summary, (row,) = snapshots(tmp_path)
        assert summary == b.counts and summary["triggered"] == summary["written"] == 1
        assert summary["missing"] == 0 and summary["probe_failures"] == int(unknown)
        assert row["outside_available"] is (None if unknown else True)
        assert row["trigger"] == 1 and row["dispatch"] == 6 and not row["promoted"]
        assert b._held is b._deferred is b.pending is None and not b.stops
        b._finished = False
        b.finish(tmp_path)
    assert b"k3" not in (tmp_path / "events.jsonl").read_bytes()


@pytest.mark.parametrize("teardown_interrupts", [0, 1, 2])
def test_interrupted_observation_of_a_protected_marker_stays_out_of_the_audit(tmp_path, teardown_interrupts):
    """A close-gate wait is still read at its selection time after any number of interrupts."""
    n = rig(tmp_path)
    run(n, [2.] * 5)
    n.inline = "accept"
    n.confirm_close_gate = True
    n.tracks = {42: {"parent_confirm_ready_at": 303., "parent_confirm_gen": 1, "hypothesis_gen": 1,
                     "quality_points": [(4.4, 6., .4)] * 5, "quality_stamps": [301., 301.5, 302., 302.5, 303.],
                     "quality_ranges": [2.45] * 4 + [1.60], "quality_closest": 1.6}}
    n._tick_once = lambda: request_only(n)
    with patch.object(escape, "_waiting_for_close_obs", side_effect=KeyboardInterrupt), \
            pytest.raises(KeyboardInterrupt):
        n.tick()
    for _ in range(teardown_interrupts):
        with patch.object(escape, "_waiting_for_close_obs", side_effect=KeyboardInterrupt), \
                pytest.raises(KeyboardInterrupt):
            n._k3.finish(tmp_path)
        assert n._k3._held is not None and not n._k3._finished
    n._k3.finish(tmp_path)
    summary, rows = snapshots(tmp_path)
    assert not rows and not summary["triggered"] and not summary["probe_failures"]
    assert n._k3._held is None and list(n._k3.stops) == [(2., 2.)] * 5


@pytest.mark.parametrize("answer", [None, "accept", "reject"])
def test_interrupted_observation_without_inline_acceptance(tmp_path, answer):
    """Only an accepted request is recorded. One that is still open at teardown is not."""
    n = rig(tmp_path)
    run(n, [2.] * 5)
    n._tick_once = lambda: request_only(n)
    with patch.object(n._k3, "_outside", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        n.tick()
    assert n._k3.pending[0] is n.future and n._k3._held is None
    if answer:
        respond(n.future, answer)
    assert (n._k3._held is not None) == (answer == "accept")
    n._k3.finish(tmp_path)
    n._k3.resolve(n.future, True)  # an answer after teardown is ignored
    summary, rows = snapshots(tmp_path)
    assert len(rows) == summary["triggered"] == summary["probe_failures"] == int(answer == "accept")
    assert summary["missing"] == 0 and all(r["outside_available"] is None for r in rows)


@pytest.mark.parametrize("mode", ["shadow", "active"])
def test_interrupted_commit_is_counted_once(tmp_path, mode):
    """An interrupt between the count and the row cannot repeat either on the next attempt."""
    n = rig(tmp_path, mode)
    run(n, [2.] * 5)

    class Interrupted(list):
        def append(self, row):
            raise KeyboardInterrupt

    n._k3.records = Interrupted()
    future = request_only(n)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            if n._k3.pending is not None:
                respond(future)
            else:
                n._k3.finish(tmp_path)
        assert n._k3.triggered == 1 and n._k3._held is not None and not n._k3.records
    n._k3.records = []
    n._k3.finish(tmp_path)
    summary, (row,) = snapshots(tmp_path)
    assert summary["triggered"] == row["trigger"] == 1 and summary["missing"] == 0
    assert row["promoted"] is (mode == "active") and n._k3._held is None
    assert n._nflb.tour[0].xy == ((8., 2.) if mode == "active" else (2., 2.))


@pytest.mark.parametrize("mode", ["active", "shadow"])
@pytest.mark.parametrize("kind", ["reacquire", "inspection", "inspection_reacquire"])
@pytest.mark.parametrize("inline", [False, True])
def test_finished_approach_releases_only_its_own_reservation(tmp_path, mode, kind, inline):
    """R2c. An accepted approach reserves until the parent drops its goal handle on the result."""
    n = rig(tmp_path, mode)
    n.marker_reacquire = kind != "inspection"
    run(n, [2.] * 5)
    n.tracks = {42: {"confirmed": False, "hypothesis_gen": 1}}
    audit(n)
    n.inline = "accept" if inline else None
    future = reacquire(n) if kind == "reacquire" else inspection(n)
    if not inline:
        assert n._k3.released(n) is None and escape.marker_busy(n)
        respond(future)
    carried = escape._approach_ids(n)
    assert carried == {"reacquire": {"targeting": 42}, "inspection": {"_inspection_id": 42},
                       "inspection_reacquire": {"_inspection_id": 42, "targeting": 42}}[kind]
    assert n.goal is future.result.return_value and n._k3.released(n) is None and escape.marker_busy(n)
    assert step(n, dispatch=False) == (2., 2.) and n._k3.decision is None
    n.goal = None  # the action result: the parent drops the handle and keeps the IDs it reads later
    assert escape._approach_ids(n) == carried == n._k3.released(n) and not escape.marker_busy(n)
    n.inline = None
    assert step(n) == ((8., 2.) if mode == "active" else (2., 2.))
    assert n._k3.triggered == 1 and escape._approach_ids(n) == carried


@pytest.mark.parametrize("mode", ["active", "shadow"])
def test_finished_approach_keeps_every_other_reservation(tmp_path, mode):
    """R2c. Only the finished request is released. New requests and real waits still reserve."""
    n = rig(tmp_path, mode)
    n.marker_reacquire = True
    run(n, [2.] * 5)
    audit(n)
    old = reacquire(n)
    respond(old)
    n.goal = None
    assert n._k3.released(n) == {"targeting": 42} and not escape.marker_busy(n)
    for attr, mid in (("targeting", 43), ("_inspection_id", 42), ("_inspection_wait", (42,))):
        previous = getattr(n, attr, None)
        setattr(n, attr, mid)  # a reservation that the finished request never carried
        assert escape.marker_busy(n), attr
        assert step(n, dispatch=False) == (2., 2.) and n._k3.decision is None
        setattr(n, attr, previous)
    # A marker still waiting for its close observations is protected by that wait itself.
    clock = n.started, n.limit, n.now
    n.started, n.limit, n.now = 0., 600., lambda: 350.
    n.confirm_close_gate, n.confirm_close_min_obs, n.confirm_close_fallback_s = True, 4, 30.
    n.tracks = {42: {"confirmed": False, "parent_confirm_ready_at": 347., "parent_confirm_gen": 2, "hypothesis_gen": 2,
                     "quality_points": [(4.4, 6., .4)] * 5, "quality_stamps": [345., 345.5, 346., 346.5, 347.],
                     "quality_ranges": [2.45] * 4 + [1.60], "quality_closest": 1.6}}
    assert escape._waiting_for_close_obs(n) and n._k3.released(n) == {"targeting": 42} and escape.marker_busy(n)
    assert step(n, dispatch=False) == (2., 2.) and n._k3.decision is None
    n.tracks[42]["confirmed"] = True
    assert not escape.marker_busy(n)
    n.started, n.limit, n.now = clock
    # The next request for the same ID reserves again, and a repeated answer to the finished one is ignored.
    new = reacquire(n)
    assert n._k3.released(n) is None and escape.marker_busy(n)
    n._k3.resolve(old, False)
    respond(new)
    assert n.goal is new.result.return_value and n._k3.released(n) is None and n._k3.triggered == 0
    n.goal = None
    assert n.targeting == 42 and n._k3.released(n) == {"targeting": 42} and not escape.marker_busy(n)
    assert step(n) == ((8., 2.) if mode == "active" else (2., 2.)) and n._k3.triggered == 1


def test_accepted_approach_without_a_readable_handle_stays_reserved(tmp_path):
    """R2c. K3 releases a finished approach only on evidence. Without the handle it keeps the old rule."""
    n = rig(tmp_path, "active")
    n.marker_reacquire = True
    future = reacquire(n)
    future.done.return_value = False
    n._k3.resolve(future, True)
    n.pending, n.goal = False, None
    assert n._k3.approach.handle is None and n._k3.released(n) is None and escape.marker_busy(n)


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize("answer,rows", [
    (None, 0), ("reject", 0), ("error", 0), ("lost", 0), ("lost_then_accept", 0),
    ("accept", 1), ("accept_unreported", 1), ("accept_half_held", 1),
])
def test_teardown_reclaims_only_an_accepted_pending_request(tmp_path, mode, answer, rows):
    """R4b. The done future decides once whether a request that resolve() never held was accepted."""
    n = rig(tmp_path, mode)
    run(n, [2.] * 5)
    b = n._k3
    future = request_only(n)
    request = b.pending[1]
    assert b.pending[0] is future and b._held is None
    if answer in ("reject", "error", "accept"):
        # The parent read the answer. An interrupt kept resolve() from acting on it.
        with patch.object(b, "resolve", side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
            respond(future, answer)
    elif answer == "accept_unreported":
        # Nav2 answered, and teardown came before the parent's callback.
        future.done.return_value = True
        future.result.return_value.accepted = True
    elif answer == "accept_half_held":
        # The interrupt fell between the two stores of the handover.
        future.done.return_value = True
        future.result.return_value.accepted = True
        b._held = request
    elif answer:
        fail(n, future, "lost")
        if answer == "lost_then_accept":
            respond(future, "accept")
            future.result.return_value.cancel_goal_async.assert_called_once()
    assert (b.pending is None) == (answer in ("lost", "lost_then_accept"))
    for _ in range(2):  # a repeated teardown cannot take the request again
        b.finish(tmp_path)
        summary, records = snapshots(tmp_path)
        assert summary == b.counts and len(records) == summary["triggered"] == summary["written"] == rows
        assert summary["missing"] == 0 and b.pending is b._held is None
        assert len(b.stops) == (0 if rows else 5)
        b._finished = False
    assert all(r["trigger"] == 1 and r["dispatch"] == 6 and r["promoted"] is (mode == "active") for r in records)


ACCEPTANCE_PATH = ("resolve", "after_tick", "_settle", "_commit", "_accepted", "_reclaim", "finish", "flush",
                   "_publish")


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize("inline", [False, True])
@pytest.mark.parametrize("function", ACCEPTANCE_PATH)
def test_interrupt_before_any_line_keeps_one_accepted_row(tmp_path, mode, inline, function):
    """R4b, R5a. Wherever one interrupt lands after Nav2 accepted, a retried teardown records the request once."""
    code = getattr(LocalStreak, function).__code__
    lines = sorted({line for *_, line in code.co_lines() if line is not None})
    fired = []
    for line in lines:
        out = tmp_path / str(line)
        n = rig(out, mode)
        run(n, [2.] * 5)
        n.inline = "accept" if inline else None
        n._tick_once = lambda n=n: request_only(n)
        b = n._k3
        hit = []
        if not inline:
            n.tick()  # the request leaves in an earlier tick, and Nav2 answers under the trace
            n._tick_once = lambda: None

        def local(frame, event, arg, line=line, hit=hit):
            if event == "line" and frame.f_lineno == line and not hit:
                hit.append(line)
                raise KeyboardInterrupt
            return local

        def tracer(frame, event, arg, hit=hit, local=local):
            return local if frame.f_code is code and not hit else None

        previous = sys.gettrace()
        sys.settrace(tracer)
        try:
            with contextlib.suppress(KeyboardInterrupt):
                if not inline:
                    respond(n.future)
                n.tick()
                n._virtual_timer_tick()
            with contextlib.suppress(KeyboardInterrupt):
                b.finish(out)
        finally:
            sys.settrace(previous)
        b.finish(out)  # main() finishes again from destroy_node()
        fired += hit
        summary, records = snapshots(out)
        assert summary == b.counts and b._finished, (line, summary, b.counts)
        assert len(records) == summary["triggered"] == summary["written"] == 1, (line, summary)
        assert summary["missing"] == summary["unwritten"] == 0 and b.pending is b._held is None, (line, summary)
        assert records[0]["trigger"] == 1 and records[0]["dispatch"] == 6, (line, records)
        assert not (out / f"k3_failure.{b.run_id}.json").exists(), line
        assert b"k3" not in (out / "events.jsonl").read_bytes()
    assert len(fired) >= 2, (function, fired, lines)


def published_then_interrupted(n):
    """One accepted row whose pointer replace is followed at once by an interrupt."""
    real = Path.replace

    def replace(path, dest):
        result = real(path, dest)
        if dest.name == "k3_current.json":
            raise KeyboardInterrupt
        return result

    run(n, [2.] * 5)
    step(n, timer=False)
    b = n._k3
    assert b.triggered == len(b.records) == 1 and b.written == 0 and not (n.out / "k3_current.json").exists()
    with patch.object(Path, "replace", replace), pytest.raises(KeyboardInterrupt):
        b.flush(n.out)
    summary, rows = snapshots(n.out)
    assert len(rows) == summary["written"] == 1 and summary["missing"] == 0 and summary["run_id"] == b.run_id
    assert b._revision == 1 and b.written == 0  # memory has not acknowledged the publication yet
    return b


@pytest.mark.parametrize("mode", ["shadow", "active"])
@pytest.mark.parametrize("blocked,stage,counter", [
    ("k3_streak.jsonl", "data", "write_failures"), ("k3_summary.json", "summary", "summary_failures"),
    ("k3_current.json", "pointer", "pointer_failures"),
])
def test_failed_retry_after_interrupted_publication_reports_no_loss(tmp_path, mode, blocked, stage, counter):
    """R5a. The pointer on disk already names this run and revision, so its row is not missing."""
    n = rig(tmp_path, mode)
    b = published_then_interrupted(n)
    with patch.object(Path, "replace", fail_replace(blocked)):
        b.finish(n.out)
    assert not b._finished and b.written == 1 and b.counts[counter] == 1
    report = failure_report(n)
    summary, rows = snapshots(n.out)
    assert report == {"revision": 2, "stage": stage, **b.counts} and report["run_id"] == summary["run_id"]
    assert report["written"] == summary["written"] == len(rows) == 1
    assert report["missing"] == report["unwritten"] == summary["missing"] == 0
    assert json.loads((n.out / "k3_current.json").read_text())["revision"] == 1
    b.finish(n.out)
    summary, rows = snapshots(n.out)
    assert b._finished and summary == b.counts and len(rows) == 1 and summary["missing"] == 0
    assert json.loads((n.out / "k3_current.json").read_text())["revision"] == 3


@pytest.mark.parametrize("final", [False, True])
def test_interrupted_publication_is_acknowledged_without_a_duplicate_revision(tmp_path, final):
    """R5a. The next flush reads the pointer once. An idle one then has nothing left to publish."""
    n = rig(tmp_path)
    b = published_then_interrupted(n)
    with patch.object(Path, "read_text", side_effect=Path.read_text, autospec=True) as read:
        assert b.flush(n.out, final=final)
        assert b.flush(n.out)
    assert [call.args[0].name for call in read.call_args_list] == ["k3_current.json"]
    assert b.written == 1 and b.counts["missing"] == 0 and b._revision == (2 if final else 1)
    summary, rows = snapshots(n.out)
    assert summary == b.counts and len(rows) == 1


@pytest.mark.parametrize("final", [False, True])
def test_replace_that_raises_after_taking_effect_reports_no_loss(tmp_path, final):
    """R5a. An ordinary error after the replace is settled from the pointer on disk before any count is reported."""
    n = rig(tmp_path)
    run(n, [2.] * 5)
    step(n, timer=False)
    b = n._k3
    real = Path.replace

    def replace(path, dest):
        result = real(path, dest)
        if dest.name == "k3_current.json":
            raise OSError("late error")
        return result

    with patch.object(Path, "replace", replace):
        assert not b.flush(n.out, final=final)
    summary, rows = snapshots(n.out)
    assert b.written == len(rows) == summary["written"] == 1 and b.counts["missing"] == summary["missing"] == 0
    assert b.counts["pointer_failures"] == b._revision == 1 and b._unconfirmed is None
    loss = n.out / f"k3_failure.{b.run_id}.json"
    if final:
        assert failure_report(n) == {"revision": 1, "stage": "pointer", **b.counts}
    else:
        assert not loss.exists()
    b.finish(n.out)
    summary, rows = snapshots(n.out)
    assert b._finished and summary == b.counts and len(rows) == 1 and summary["missing"] == 0
    assert summary["pointer_failures"] == 1 and json.loads((n.out / "k3_current.json").read_text())["revision"] == 2


@pytest.mark.parametrize("pointer", ["absent", "other_run", "older_revision"])
def test_unproven_publication_still_counts_as_unwritten(tmp_path, pointer):
    """R5a. `written` is recovered only when the pointer names this run and the revision being published."""
    n = rig(tmp_path)
    run(n, [2.] * 5)
    b = n._k3
    current = n.out / "k3_current.json"
    if pointer == "older_revision":
        step(n)
        assert b.written == b._revision == 1
        run(n, [2.] * 5)
    step(n, timer=False)
    published = b.written
    assert b.triggered == published + 1

    real = Path.replace

    def interrupted(path, dest):
        if dest.name == "k3_current.json":
            raise KeyboardInterrupt  # before the replace: this revision never became current
        return real(path, dest)

    with patch.object(Path, "replace", interrupted), pytest.raises(KeyboardInterrupt):
        b.flush(n.out)
    assert b._unconfirmed[0] == b._revision == published + 1
    if pointer == "other_run":
        other = LocalStreak(5, "shadow")
        assert other.flush(n.out, final=True) and json.loads(current.read_text())["run_id"] == other.run_id
    assert current.exists() == (pointer != "absent")
    with patch.object(Path, "replace", fail_replace("k3_streak.jsonl")):
        b.finish(n.out)
    report = failure_report(n)
    assert report == {"revision": published + 2, "stage": "data", **b.counts}
    assert report["written"] == published and report["missing"] == report["unwritten"] == 1
    assert b._unconfirmed is None
