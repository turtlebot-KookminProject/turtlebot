"""T43-R3 reproductions: a request made during the re-approach logs keeps every field it owns.

Tests named test_r3_* fail on d9f70854. Tests named test_control_* hold on both versions.
"""

import math
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import arrival_relook
import pytest
from test_arrival_relook import demo, respond, retry, sector, sink
from test_arrival_relook_review import SLOTS, interrupt, priority, ready

COVERAGE = ((0.32, 0.15), 0.25)


def callbacks(n):
    """Attributes read by the real accepted() and result() of a navigation goal."""
    n.step_left = n.strike_limit = 0
    n.marker_hints = n.perimeter = n.step_timer = None
    n.visits.remember_view = Mock()
    n._robot_offline = lambda: False
    n._robot_spot_blocked = lambda *a, **kw: False
    n.perimeter_scan = n.prog_cancelled = False
    n.cancel = Mock()


def state(n):
    return {
        "seq": n._goal_seq, "kind": n.action_kind, "pending": n.pending, "request": n._req_future, "goal": n.goal,
        "handle": n._active_goal_handle, "result": n._active_res_future, "need_scan": n.need_scan,
    }


def reenter(n, phase, accept_first):
    """Send a coverage goal from inside one log of the re-approach. Return its state as installed."""
    installed = []

    def log(node, name, **kw):
        sink(node, name, **kw)
        if name == phase and not installed:
            installed.append(None)
            node.navigate(*COVERAGE, "coverage")
            if accept_first:
                respond(node)
            installed[0] = state(node)

    with patch.object(demo.Autopilot, "event", log):
        sent = n._arrival_relook.retry(n)
        assert not sent and installed and installed[0]["kind"] == "coverage"
        kept = state(n)
        if not accept_first:
            respond(n)
        # The result future of the coverage goal itself, as its acceptance stored it.
        future = installed[0]["result"] if accept_first else n._active_res_future
        future.result.return_value = NS(status=4, result=NS(error_code=0))
        n.result(future)
    return installed[0], kept


@pytest.mark.parametrize("accept_first", [True, False], ids=["accepted_before", "accepted_after"])
def test_r3_coverage_sent_during_the_navigate_log_keeps_its_result(accept_first):
    n = priority(SLOTS[1])
    callbacks(n)
    seq, before = n._goal_seq, len(n.requests)
    installed, kept = reenter(n, "navigate", accept_first)
    assert installed["seq"] == seq + 1 and installed["pending"] is (not accept_first)
    assert (installed["request"] is None) is accept_first and (installed["goal"] is None) is (not accept_first)
    # The withdrawn re-approach wrote none of the fields the coverage goal owns.
    assert kept == installed
    assert [kind for kind, *_ in n.requests[before:]] == ["coverage"]
    results = [kw for name, kw in n.events if name == "action_result"]
    assert results[-1]["kind"] == "coverage" and not n.need_scan
    assert not n.pending and n.goal is None and n._arrival_relook.retried == {817} and not retry(n)


@pytest.mark.parametrize("accept_first", [True, False], ids=["accepted_before", "accepted_after"])
def test_control_coverage_sent_during_the_inspection_log_keeps_its_result(accept_first):
    n = priority(SLOTS[1])
    callbacks(n)
    before = len(n.requests)
    installed, kept = reenter(n, "inspection", accept_first)
    assert kept == installed
    assert [kind for kind, *_ in n.requests[before:]] == ["coverage"]
    results = [kw for name, kw in n.events if name == "action_result"]
    assert results[-1]["kind"] == "coverage" and not n.need_scan and not n.pending and n.goal is None


def corrupted(field, value):
    n = priority([])
    send = n.nav.send_goal_async

    def corrupt(goal):
        setattr(goal.pose.pose.orientation, field, value)
        return send(goal)

    n.nav.send_goal_async = corrupt
    assert not retry(n)
    assert any(name == "navigate" for name, _ in n.events)
    assert n._stale[817] == 0 and not n.pending and len(n.requests) == 2
    assert n._arrival_relook.retried == {817}


@pytest.mark.parametrize("field, value", [
    *((field, math.nan) for field in "xyzw"), *((field, value) for field in "xy" for value in (math.inf, -math.inf)),
])
def test_r3_nonfinite_quaternion_is_never_sent(field, value):
    corrupted(field, value)


@pytest.mark.parametrize("field", ["z", "w"])
@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_control_infinite_yaw_component_is_never_sent(field, value):
    # atan2 maps these to a wrong but finite heading, which the parent already refused.
    corrupted(field, value)


def test_control_same_rotation_with_both_signs_is_sent():
    n = priority([])
    send = n.nav.send_goal_async

    def negate(goal):
        q = goal.pose.pose.orientation
        q.z, q.w = -q.z, -q.w
        return send(goal)

    n.nav.send_goal_async = negate
    assert retry(n) and n.pending and len(n.requests) == 3


def spin(n, slots, change, *, at="log"):
    """Plan the arrival scan and inject one inline callback during the requested phase."""
    fired, clear = [], arrival_relook._turn_clear

    def log(node, name, **kw):
        sink(node, name, **kw)
        if at == "log" and name == "arrival_marker_relook" and not fired:
            fired.append(None)
            change(node)

    def clearance(node, pose):
        free = clear(node, pose)
        if (at == "clearance" or (at == "final" and node.pending)) and not fired:
            fired.append(None)
            change(node)
        return free

    def published():
        if not fired and any(name == "arrival_marker_relook" for name, _ in n.events):
            fired.append(None)
            change(n)

    if at == "publish":
        n._publish_plan.side_effect = published

    with patch.object(demo.Autopilot, "event", log), patch.object(demo.sweep, "headings", return_value=slots), \
            patch.object(arrival_relook, "_turn_clear", clearance):
        n.minimal_arc_scan_enabled = n.scan_order_optimal = False
        n.send(n.spin, demo.Spin.Goal(), "scan")
    assert fired
    return [goal.target_yaw for kind, goal, _ in n.requests if kind == "scan"]


def bump(node):
    node._goal_seq += 1


def requeue(node, headings):
    """Use the production queue writer, including its in-place clear and extend."""
    queue = node.sweep_queue
    node._nflb = NS(arrival_scan_headings=lambda *a, **kw: list(headings))
    node.nflb_near_stop_merge_enabled = False
    assert node._compute_nflb_arrival_headings(None) == list(headings)
    assert node.sweep_queue is queue


@pytest.mark.parametrize("at", ["clearance", "log", "publish", "final"])
@pytest.mark.parametrize("slots", SLOTS)
def test_t51fix_turn_withdrawal_keeps_replanned_nflb_queue(at, slots):
    n = ready()

    def replan(node):
        bump(node)
        requeue(node, (0.56, 1.23))

    assert not spin(n, slots, replan, at=at)
    assert n.need_scan and n._nflb_sweep_active and not n.plan.get("scan_skipped")
    assert n.sweep_queue == [("scan", 0.56), ("scan", 1.23)]
    assert not n.pending and len(n.requests) == 1 and n._arrival_relook.turn is None
    assert (n._arrival_relook.looked == {817}) is (at != "clearance")


@pytest.mark.parametrize("mode", ["identical", "inplace", "no_sequence_change"])
def test_t51fix_turn_generation_and_snapshot_are_both_required(mode):
    n = ready()
    n._nflb_sweep_active = True
    yaw = -2.7 if mode == "identical" else 0.56

    def replan(node):
        if mode != "no_sequence_change":
            bump(node)
        if mode == "inplace":
            node.sweep_queue[:] = [("scan", yaw)]
        else:
            requeue(node, (yaw,))

    assert not spin(n, SLOTS[1], replan)
    assert n.need_scan and n._nflb_sweep_active and n.sweep_queue == [("scan", yaw)]
    assert len(n.requests) == 1 and not n.plan.get("scan_skipped")


@pytest.mark.parametrize("mode", ["nflb", "replace", "inplace", "no_sequence_change"])
def test_t51fix_navigate_withdrawal_keeps_new_scan(mode):
    n = priority(SLOTS[1])
    approach, queued = n._k3.approach, [("scan", 0.56), ("scan", 1.23)]
    assert n.sweep_queue == [("scan", -2.7)]

    def replan(node):
        if mode != "no_sequence_change":
            bump(node)
        node.need_scan = True
        if mode == "replace":
            node.sweep_queue = queued.copy()
            node.plan.update(scan_sectors=[[10.0, 66.0]], scan_skipped=False)
        elif mode == "inplace":
            node.sweep_queue[:] = queued
        else:
            requeue(node, (0.56, 1.23))

    assert not interrupt(n, replan)
    assert n.need_scan and n.sweep_queue == queued and not n.pending and len(n.requests) == 2
    if mode == "replace":
        assert n.plan["scan_sectors"] == [[10.0, 66.0]]
    elif mode != "inplace":
        assert n._nflb_sweep_active
    assert n._stale[817] == 0 and n._k3.approach is approach and n._arrival_relook.retried == {817}


@pytest.mark.parametrize("at", ["log", "clearance"])
def test_r3_sequence_moved_alone_leaves_no_scan_wait_for_two_slots(at):
    n = ready()
    assert not spin(n, SLOTS[1], bump, at=at)
    assert n._goal_seq == 2 and not n.pending and n._req_future is None and n.goal is None
    assert not n.need_scan and not n.sweep_queue
    assert n.plan["scan_sectors"] == [] and n.plan["scan_skipped"]
    assert n._arrival_relook.turn is None and n._arrival_relook.current is None and len(n.requests) == 1
    assert (n._arrival_relook.looked == {817}) is (at == "log")


def test_control_sequence_moved_alone_with_an_empty_native_plan():
    n = ready()
    assert not spin(n, SLOTS[0], bump)
    assert n._goal_seq == 2 and not n.pending and not n.need_scan and not n.sweep_queue
    assert n.plan["scan_sectors"] == [] and n.plan["scan_skipped"] and len(n.requests) == 1


@pytest.mark.parametrize("held", ["request", "accepted"])
def test_control_new_owner_during_the_turn_log_keeps_its_scan_state(held):
    n = ready()
    owner, result = Mock(), Mock()

    def own(node):
        node._goal_seq += 1
        node.action_kind = "coverage"
        if held == "request":
            node.pending, node._req_future = True, owner
        else:
            node.goal = node._active_goal_handle = owner
            node._active_res_future = result

    assert not spin(n, SLOTS[1], own)
    assert n._goal_seq == 2 and n.action_kind == "coverage" and n.need_scan and len(n.sweep_queue) == 1
    if held == "request":
        assert n.pending and n._req_future is owner and n.goal is None
    else:
        assert n.goal is owner and n._active_goal_handle is owner and n._active_res_future is result
    assert not n.plan.get("scan_skipped") and len(n.requests) == 1


def test_control_scan_planned_again_during_the_turn_log_is_not_ended():
    n = ready()
    again = [("scan", 1.5)]

    def replan(node):
        node._goal_seq += 1
        node.sweep_queue = again
        node.plan.update(scan_sectors=[[10.0, 66.0], [58.0, 114.0]], scan_skipped=False)

    assert not spin(n, SLOTS[1], replan)
    assert n.need_scan and n.sweep_queue is again and n.sweep_queue == [("scan", 1.5)]
    assert n.plan["scan_sectors"] == [[10.0, 66.0], [58.0, 114.0]] and not n.plan["scan_skipped"]


EARLY_TF = ("tf_exception", "stale", "center", "budget")


def early_sector(n, at, change):
    """Re-enter only inside first_sector, after the native planner's pose and costmap queries."""
    callbacks(n)
    if at == "center":
        n.pose = (*n.pose[:2], -0.22)
    first, pose, lookup = n._arrival_relook.first_sector, n._pose, n.tf.lookup_transform
    fired = []

    def read_pose():
        if at == "pose" and not fired:
            fired.append(at)
            change(n)
        return pose()

    def read_tf(parent, child, stamp):
        if at == "pose" or fired or (parent, child) != ("map", "odom"):
            return lookup(parent, child, stamp)
        fired.append(at)
        change(n)
        if at == "tf_exception":
            raise demo.TransformException("map to odom unavailable")
        tf = lookup(parent, child, stamp)
        if at == "stale":
            tf.header.stamp.sec -= 1
        if at == "budget":
            n.limit = n.now() - n.started + 5.0
        return tf

    def call(*args, **kwargs):
        with patch.object(n, "_pose", read_pose), patch.object(n.tf, "lookup_transform", read_tf):
            return first(*args, **kwargs)

    with patch.object(n._arrival_relook, "first_sector", call):
        angles = sector(n, SLOTS[1])
    assert fired == [at]
    return angles


@pytest.mark.parametrize("at", ["pose", *EARLY_TF])
@pytest.mark.parametrize("advance", [False, True], ids=["same_seq", "new_seq"])
def test_t51fix2_early_return_preserves_nflb(at, advance):
    n = ready()
    seq = n._goal_seq

    def replace(node):
        if advance:
            bump(node)
        requeue(node, (0.56, 1.23))

    assert not early_sector(n, at, replace)
    assert n._goal_seq == seq + int(advance) and not n.pending and len(n.requests) == 1
    assert n.need_scan and n._nflb_sweep_active and not n.plan["scan_skipped"]
    assert n.sweep_queue == [("scan", 0.56), ("scan", 1.23)]
    assert n._arrival_relook.turn is None and not n._arrival_relook.looked


@pytest.mark.parametrize("at", ["pose", *EARLY_TF])
@pytest.mark.parametrize("accepted", [False, True], ids=["pending", "accepted"])
def test_t51fix2_early_return_preserves_coverage(at, accepted):
    n = ready()
    installed = {}

    def navigate(node):
        node.navigate(*COVERAGE, "coverage")
        if accepted:
            respond(node)
        installed.update(state(node))

    assert not early_sector(n, at, navigate)
    assert [kind for kind, *_ in n.requests] == ["approach", "coverage"]
    assert installed["pending"] is not accepted and state(n) == installed
    assert n.action_kind == "coverage" and n._arrival_relook.turn is None
    if accepted:
        assert n.goal is n._active_goal_handle is not None and n._active_res_future is not None
    else:
        assert n._req_future is n.requests[-1][2]


@pytest.mark.parametrize("at", EARLY_TF)
def test_t51fix2_early_return_sequence_only_ends_wait(at):
    n = ready()
    seq = n._goal_seq
    assert not early_sector(n, at, bump)
    assert n._goal_seq == seq + 1 and not n.pending and len(n.requests) == 1
    assert not n.need_scan and not n.sweep_queue and n.plan["scan_skipped"]
    assert n.plan["scan_sectors"] == [] and n._arrival_relook.turn is None


@pytest.mark.parametrize("at", EARLY_TF)
def test_control_fix2_unchanged_owner_still_sends_native_sector(at):
    n = ready()
    assert early_sector(n, at, lambda _: None) == pytest.approx([-1.78 if at == "center" else -1.19])
    assert n.sweep_queue == [("scan", -2.7)] and not n._arrival_relook.looked


@pytest.mark.parametrize("field", ["pending", "_req_future", "goal", "_active_goal_handle", "_active_res_future"])
def test_t51fix2_early_return_partial_owner(field):
    n = ready()
    owner = True if field == "pending" else Mock()
    seq = n._goal_seq
    assert not early_sector(n, "tf_exception", lambda node: setattr(node, field, owner))
    assert getattr(n, field) is owner and n._goal_seq == seq and len(n.requests) == 1
    assert n.need_scan and n.sweep_queue == [("scan", -2.7)]
