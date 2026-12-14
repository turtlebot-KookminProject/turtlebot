"""T43-R and T43-R2 boundary injections on the production sector, inspection and action paths."""

import copy
import math
from unittest.mock import Mock, patch

import arrival_relook
import numpy as np
import pytest
from nflb_escape import LocalStreak
from osp_tb4.core import corners_in_frame_mask
from test_arrival_relook import (
    IDENTITY,
    arrival,
    complete,
    costmap,
    demo,
    frame,
    retry,
    scene,
    sector,
    sink,
    start,
    transform,
)

SLOTS = [[], [-2.0, -2.7]]


def ready(fault=None):
    n = scene()
    arrival(n)
    n.reposition_turn_radius = 0.22
    n.local_costmap = costmap(n.t, "odom")
    normal = n.tf.lookup_transform

    def lookup(parent, child, stamp):
        if (parent, child) != ("odom", "map"):
            return normal(parent, child, stamp)
        if fault == "lost":
            raise demo.TransformException("costmap TF unavailable")
        tr = transform("map", stamp.nanoseconds, IDENTITY)
        tr.header.frame_id = "odom"
        if fault == "wrong_stamp":
            tr.header.stamp.nanosec += 1
        if fault == "wrong_frame":
            tr.child_frame_id = "base_link"
        if fault == "nan":
            tr.transform.translation.x = math.nan
        if fault == "shift":
            tr.transform.translation.x = 0.4
        return tr

    n.tf.lookup_transform = lookup
    return n


@pytest.mark.parametrize("slots", SLOTS)
@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "old",
        "future",
        "lost",
        "wrong_stamp",
        "wrong_frame",
        "lethal",
        "unknown",
        "edge",
        "shift",
        "zero_radius",
    ],
)
def test_p1a_costmap_turn_disk(slots, fault):
    n = ready(fault)
    cm = n.local_costmap
    if fault == "absent":
        n.local_costmap = None
    elif fault in ("old", "future"):
        cm.header.stamp.sec += -2 if fault == "old" else 1
    elif fault in ("lethal", "unknown"):
        cm.data[20 * 41 + 22] = 100 if fault == "lethal" else -1
    elif fault == "edge":
        cm.info.origin.position.x = -0.07
    elif fault == "shift":
        cm.data[20 * 41 + 30] = 100
    elif fault == "zero_radius":
        n.reposition_turn_radius = 0.0
    assert not sector(n, slots)
    assert not n.pending and not n.need_scan and not n.sweep_queue
    assert not n._arrival_relook.looked and len(n.requests) == 1


@pytest.mark.parametrize("slots", SLOTS)
def test_exact_costmap_free_vs_nonfinite(slots):
    assert sector(ready(), slots) == pytest.approx([0.81])
    assert not sector(ready("nan"), slots)


def priority(slots, *, fresh=(1.0, -0.09, 0.33), height=0.33, shift=False):
    n = scene()
    n._k3 = LocalStreak(5, "active")
    n.track_dead_far_reseed = n.toohigh_near_only = n.stale_far_retrace = True
    n.track_far_m, n.track_dead_far_s, n.track_range_k = 3.0, 30.0, 0.025
    n.stale_far_attempts, n.stale_far_standoff_m = 3, 1.3
    n._stale, n._retraced, n._l1_relaxed = {817: 0}, set(), set()
    n.grid_info = lambda: (n.grid, 0.05, (-4.0, -4.002, 0.0))
    with patch.object(demo.Autopilot, "event", sink):
        frame(n, 79.0, (1.0, 0.0, height))
        n.t = 80.0
        start(n)
        for t in (87.8, 87.9, 88.0):
            frame(n, t, (1.0, 0.0, height))
        n.t = 95.0
        complete(n)
        n.t = 97.0
        assert sector(n, slots) == pytest.approx([0.81])
        n.pose = (0.0, 0.0, 0.0)
        if shift:
            n.map_odom = ((0.5, 0.0, 0.0), IDENTITY[1])
        frame(n, 99.0, fresh)
        n.map_odom = IDENTITY
        assert n._arrival_relook.current.samples[-1].stamp == 99.0
        n.t += 0.1
        complete(n)
        n.observe_until = n.t = n.t + n.scan_dwell
    return n


def interrupt(n, change):
    def log(node, name, **kw):
        sink(node, name, **kw)
        if name == "navigate":
            change(node)

    with patch.object(demo.Autopilot, "event", log):
        sent = n._arrival_relook.retry(n)
    assert any(name == "navigate" for name, _ in n.events)
    return sent


@pytest.mark.parametrize("slots", SLOTS)
@pytest.mark.parametrize("fault", ["los", "tf", "other", "corners", "late_los", "late_other", "late_fy"])
def test_p1b_fresh_observation(slots, fault):
    n = (
        priority(slots, fresh=(1.0, 0.0, 0.49), height=0.40)
        if fault == "corners"
        else priority(slots, shift=fault == "tf")
    )

    def change(node):
        if fault.endswith("los"):
            node.grid[79, 90] = 100
        elif fault.endswith("other"):
            node.tracks[80] = {"points": [(1.0, -0.4, 0.33)], "confirmed": False}
        elif fault == "late_fy":
            node.camera_k[1, 1] *= 3

    if fault.startswith("late_"):
        assert not interrupt(n, change)
    else:
        change(n)
        assert not retry(n)
    assert n._arrival_relook.retried == {817} and not retry(n)
    assert len(n.requests) == 2 and not n.pending


@pytest.mark.parametrize("late", [0.010, 11.0])
def test_p2a_last_native_query_uses_spin_budget(late):
    n = ready()
    n.limit = n.t + 10.755
    lookup = n.tf.lookup_transform
    queries = []

    def slow(parent, child, stamp):
        tr = lookup(parent, child, stamp)
        if (parent, child) == ("odom", "map"):
            queries.append(n.t)
            if len(queries) == 4:
                n.t += late
        return tr

    n.tf.lookup_transform = slow
    assert not sector(n, [])
    assert len(queries) >= 4 and n._goal_seq == 1 and not n.pending
    assert n._req_future is None and n.action_kind == "approach"
    assert n._arrival_relook.current is None and not n.need_scan


@pytest.mark.parametrize("fault", ["map", "expire", "cancel"])
def test_p2b_withdraw_history(fault):
    n = priority(SLOTS[1])
    k3, seq, queue = n._k3.approach, n._goal_seq, list(n.sweep_queue)
    assert k3 is not None and n._stale[817] == 0

    def withdraw(node):
        if fault == "map":
            node.map_version += 1
        elif fault == "expire":
            node.t += 2.01
        else:
            node.cancel()

    assert not interrupt(n, withdraw)
    assert n._stale[817] == 0 and n._k3.approach is k3
    assert n._goal_seq == seq and n.sweep_queue == queue and not n.pending
    assert n.tracks[817]["attempt_count"] == 1 and n._inspection_id is None
    assert n._arrival_relook.retried == {817} and not retry(n)
    assert len(n.requests) == 2


def test_success_updates_inspection_history_once():
    n = priority([])
    assert retry(n) and not retry(n)
    assert n._stale[817] == 1 and n._k3.approach.future is n._req_future
    assert n.tracks[817]["attempt_count"] == 2 and len(n.requests) == 3


@pytest.mark.parametrize("distance, permitted", [(1.34, True), (1.4, False)])
def test_range_applies_to_new_frame_even_when_fused_position_in_range(distance, permitted):
    n = priority([], fresh=(1.09, 0.0, 0.33))
    n.approach = lambda *args, **kw: np.array([1.0 - distance, 0.0])
    assert retry(n) is permitted
    assert not retry(n) and len(n.requests) == 2 + int(permitted)


@pytest.mark.parametrize("point", ["fresh", "fused"])
@pytest.mark.parametrize("at_goal", [False, True])
@pytest.mark.parametrize("late", [False, True])
def test_each_los_is_required_both_before_navigation_and_at_transport(point, at_goal, late):
    n = priority([])
    original = arrival_relook.line_of_sight
    blocked = []

    def los(grid, resolution, origin, source, target):
        fresh = target[1] < -0.08
        if n.pending == late and (np.linalg.norm(source) > 0.12) == at_goal and fresh == (point == "fresh"):
            blocked.append(tuple(target))
            return False
        return original(grid, resolution, origin, source, target)

    with patch.object(arrival_relook, "line_of_sight", los):
        assert not retry(n)
    assert blocked and len(n.requests) == 2
    assert any(name == "navigate" for name, _ in n.events) == late
    assert not n.pending and not retry(n)


@pytest.mark.parametrize("slots", SLOTS)
@pytest.mark.parametrize("fault", ["deadline", "cancel", "recovery", "owner", "discard", "lost", "map", "bumper"])
def test_final_spin_transport_guard(slots, fault):
    n = ready()
    n.limit = n.t + 10.755
    lookup = n.tf.lookup_transform
    fired = []

    def last_lookup(parent, child, stamp):
        tr = lookup(parent, child, stamp)
        if n.pending and (parent, child) == ("map", "odom"):
            fired.append(fault)
            if fault == "deadline":
                n.t += 0.010
            elif fault == "cancel":
                n.cancel()
            elif fault == "recovery":
                n.rec = {"why": "stuck"}
            elif fault == "owner":
                n._inspection_id = 80
            elif fault == "discard":
                n._arrival_relook.discard()
            elif fault == "lost":
                raise demo.TransformException("no final TF")
            elif fault == "map":
                n.map_version += 1
            else:
                n._bumper_cancel_hold = True
        return tr

    n.tf.lookup_transform = last_lookup
    assert not sector(n, slots) and fired == [fault]
    assert not n.pending and not n.need_scan and not n.sweep_queue and not n._req_future
    assert n._goal_seq == 1 and n.action_kind == "approach"
    assert not n._spin_cancel_has("_cancelled_spin_seqs", 2, by_identity=False)
    assert n._arrival_relook.looked == {817} and n._arrival_relook.turn is None
    assert n._arrival_relook.current is None and len(n.requests) == 1


@pytest.mark.parametrize("fault", ["post_event", "flag", "recovery", "lost_transport", "late_tf"])
def test_unsent_retry_preserves_owner(fault):
    n = priority(SLOTS[1])
    old = n._k3.approach
    n._stale.clear()
    invoke = n.event
    lookup = n.tf.lookup_transform

    def event(name, **kwargs):
        invoke(name, **kwargs)
        if name == "navigate":
            if fault == "post_event":
                n.cancel()
            elif fault == "recovery":
                n.rec = {"why": "bumper"}
            elif fault == "lost_transport":

                def broken(goal):
                    raise RuntimeError("unsent")

                n.nav.send_goal_async = broken
                n._wrap_send(n.nav)

    def late(parent, child, stamp):
        msg = lookup(parent, child, stamp)
        if n.pending and child == "odom":
            n.cancel()
        return msg

    n.event = event
    if fault == "flag":
        assert not interrupt(n, lambda node: setattr(node, "cancel_requested", True))
    else:
        if fault == "late_tf":
            n.tf.lookup_transform = late
        assert not retry(n)
    assert n._stale == {} and n._k3.approach is old and not n.pending
    assert n._goal_seq == 2 and n._inspection_id is None and n._req_future is None
    assert len(n.requests) == 2 and n._arrival_relook.retried == {817} and not retry(n)


MARKER = (1.0, 0.0, 0.33)


def right_edge(yaw, side=0.18):
    """Rightmost corner column, by a direct pinhole projection from the measured pose."""
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    camera = np.array([0.0, 0.0, 0.24353]) - 0.0596 * forward
    rays = [np.add(MARKER, (0.0, y, 0.0)) - camera for y in (-side / 2, side / 2)]
    return max(640.0 - 1018.0 * (ray @ left) / (ray @ forward) for ray in rays)


def framed(n, target, yaw, at=(0.0, 0.0)):
    """The shared corner test along one stated heading, whatever the bearing of the target."""
    z, side, k, w, h, tol, yaw_tol, margin = n._approach_framing_spec(target[2], 0.18)
    ahead = np.add(at, (math.cos(yaw), math.sin(yaw)))
    return bool(
        corners_in_frame_mask(
            [at], target[:2], z, side, (-1.0, 0.0), k, w, h, aim_xy=ahead, xy_tol=tol, yaw_tol=yaw_tol, margin_px=margin
        )[0]
    )


def reseeded(seen, now=None):
    """A reseeded arrival, then one quality frame taken at heading `seen` and judged 0.25 s later."""
    n = scene()
    arrival(n, seed=True)
    n.pose = (0.0, 0.0, seen)
    frame(n, 97.1, x=math.tan(seen))
    n.t += 0.25
    n.pose = (0.0, 0.0, seen if now is None else now)
    return n


def test_r2p1a_marker_outside_the_image_at_the_measured_heading():
    assert right_edge(0.0) == pytest.approx(726.47, abs=0.02)
    assert right_edge(0.45) == pytest.approx(1210.41, abs=0.02)
    assert right_edge(0.54) == pytest.approx(1331.10, abs=0.02) and right_edge(0.54) > 1280
    n = reseeded(0.45, 0.54)
    assert not retry(n)
    assert not any(name in ("inspection", "navigate") for name, _ in n.events)
    assert n._arrival_relook.retried == {817} and len(n.requests) == 1 and not n.pending


@pytest.mark.parametrize("yaw", [0.35, 0.40, 0.45, -0.40])
def test_r2p1a_measured_heading_is_held_to_the_goal_band(yaw):
    # Inside the image at the exact pose, yet not across the stopping tolerance.
    assert right_edge(abs(yaw)) < 1276
    n = reseeded(yaw)
    assert framed(n, MARKER, 0.0) and not framed(n, MARKER, yaw)
    assert not retry(n)
    assert not any(name in ("inspection", "navigate") for name, _ in n.events)
    assert n._arrival_relook.retried == {817} and len(n.requests) == 1 and not n.pending


def test_r2p1a_current_pose_is_reframed_at_the_transport():
    n = reseeded(0.20)
    assert framed(n, MARKER, 0.20) and not framed(n, MARKER, 0.245)
    # 0.045 rad stays within the plan's own pose tolerance. Only the framing changes.
    assert not interrupt(n, lambda node: setattr(node, "pose", (0.0, 0.0, 0.245)))
    assert n._arrival_relook.retried == {817} and len(n.requests) == 1
    assert not n.pending and n._goal_seq == 1 and n._inspection_id is None and not retry(n)


@pytest.mark.parametrize("side, leaves", [(1, "fresh"), (-1, "fused")])
def test_r2p1a_each_target_is_framed_at_the_current_pose(side, leaves):
    n = priority([])
    s = n._arrival_relook.current
    targets = {"fresh": s.samples[-1].point, "fused": n.tf_point(n.point_estimate(s.track))}
    yaw = next(
        float(v)
        for v in side * np.arange(0.0, 0.6, 0.005)
        if len({framed(n, target, v) for target in targets.values()}) == 2
    )
    assert [name for name, target in targets.items() if not framed(n, target, yaw)] == [leaves]
    n.pose = (0.0, 0.0, yaw)
    assert not retry(n)
    assert n._arrival_relook.retried == {817} and len(n.requests) == 2 and not n.pending


def test_r2p1a_request_carries_the_heading_that_was_framed():
    n = priority([])
    send = n.nav.send_goal_async

    def turned(goal):
        q = goal.pose.pose.orientation
        q.z, q.w = math.sin(0.3), math.cos(0.3)
        return send(goal)

    n.nav.send_goal_async = turned
    assert not retry(n)
    assert any(name == "navigate" for name, _ in n.events)
    assert n._stale[817] == 0 and not n.pending and len(n.requests) == 2


@pytest.mark.parametrize("yaw", [0.0, 0.15, -0.15])
def test_centred_fresh_frame_still_gets_its_retry(yaw):
    n = reseeded(yaw)
    assert framed(n, MARKER, yaw) and retry(n) and not retry(n)
    goal = n.requests[-1][1].pose.pose
    heading = math.atan2(MARKER[1] - goal.position.y, MARKER[0] - goal.position.x)
    assert len(n.requests) == 2 and n.pending
    assert 2 * math.atan2(goal.orientation.z, goal.orientation.w) == pytest.approx(heading, abs=1e-6)


OWNERS = {"request": ("_req_future",), "accepted": ("goal", "_active_goal_handle"), "result": ("_active_res_future",)}


def moved(n, owner=None, held="request"):
    """During the last map<-odom query of a waiting request, the sequence moves (optionally with a real owner)."""
    lookup = n.tf.lookup_transform
    fired = []

    def last_lookup(parent, child, stamp):
        tr = lookup(parent, child, stamp)
        if n.pending and (parent, child) == ("map", "odom") and not fired:
            fired.append(n._goal_seq)
            n._goal_seq += 1
            if owner is not None:
                vars(n).update(dict.fromkeys(OWNERS[held], owner))
        return tr

    n.tf.lookup_transform = last_lookup
    return fired


@pytest.mark.parametrize("slots", SLOTS)
def test_r2p2a_spin_sequence_moved_without_a_request(slots):
    n = ready()
    fired = moved(n)
    assert not sector(n, slots) and fired == [2]
    assert not n.pending and n._req_future is None and n.goal is None
    assert n._goal_seq == 3 and n.action_kind == "approach"
    assert not n.need_scan and not n.sweep_queue and n.plan["scan_skipped"]
    assert not n._spin_cancel_has("_cancelled_spin_seqs", 2, by_identity=False)
    assert n._arrival_relook.looked == {817} and n._arrival_relook.turn is None
    assert n._arrival_relook.current is None and len(n.requests) == 1


@pytest.mark.parametrize("when", ["navigate", "final"])
def test_r2p2a_approach_sequence_moved_without_a_request(when):
    n = priority(SLOTS[1])
    old, seq, queue = n._k3.approach, n._goal_seq, list(n.sweep_queue)
    assert old is not None and queue and n._stale[817] == 0
    if when == "final":
        fired = moved(n)
        assert not retry(n) and fired == [seq + 1]
    else:
        assert not interrupt(n, lambda node: setattr(node, "_goal_seq", node._goal_seq + 1))
    assert not n.pending and n._req_future is None and n.goal is None
    assert n._goal_seq == seq + 2 and n.action_kind == "scan"
    assert n._stale[817] == 0 and n._k3.approach is old
    assert n.sweep_queue == queue and n._inspection_id is None
    assert n.tracks[817]["attempt_count"] == 1 and n.attempts[817] == 80.0
    assert n._arrival_relook.retried == {817} and not retry(n) and len(n.requests) == 2


@pytest.mark.parametrize("slots", SLOTS)
@pytest.mark.parametrize("held", OWNERS)
def test_new_owner_during_the_last_spin_query_keeps_its_wait(slots, held):
    n = ready()
    owner = Mock()
    fired = moved(n, owner, held)
    assert not sector(n, slots) and fired == [2]
    assert n.pending and all(getattr(n, key) is owner for key in OWNERS[held])
    assert n._goal_seq == 3 and n.action_kind == "scan"
    assert n.need_scan and len(n.sweep_queue) == max(0, len(slots) - 1)
    assert n._arrival_relook.looked == {817} and n._arrival_relook.turn is None and len(n.requests) == 1


@pytest.mark.parametrize("held", OWNERS)
def test_new_owner_during_the_last_approach_query_keeps_its_wait(held):
    n = priority(SLOTS[1])
    seq, owner = n._goal_seq, Mock()
    fired = moved(n, owner, held)
    assert not retry(n) and fired == [seq + 1]
    assert n.pending and all(getattr(n, key) is owner for key in OWNERS[held])
    assert n._goal_seq == seq + 2 and n.action_kind == "approach"
    # Whatever followed the logged inspection is the new owner's to settle.
    assert n._stale[817] == 1 and n._k3.approach is None and n._inspection_id == 817
    assert n._arrival_relook.retried == {817} and len(n.requests) == 2


def tick(n, slots):
    """A real tick whose planning stage reaches this sector decision. Returns what escaped."""
    n._tick_once = lambda: sector(n, slots)
    try:
        n.tick()
    except (OSError, RuntimeError) as exc:
        return type(exc).__name__
    return None


@pytest.mark.parametrize("slots", SLOTS)
@pytest.mark.parametrize("error", [RuntimeError, OSError])
def test_r2p2b_spin_transport_refusal_ends_the_relook_inside_tick(slots, error):
    n = ready()
    transport = n.spin.send_goal_async = Mock(side_effect=error("spin transport down"))
    n._wrap_send(n.spin)
    assert tick(n, slots) is None
    assert transport.call_count == 1 and transport.call_args.args[0].target_yaw == pytest.approx(0.81)
    assert not n.pending and n._req_future is None and n.goal is None
    assert n._goal_seq == 1 and n.action_kind == "approach" and not n._in_tick
    assert not n.need_scan and not n.sweep_queue and n.plan["scan_skipped"]
    assert not n._spin_cancel_has("_cancelled_spin_seqs", 2, by_identity=False)
    (record,) = [kw for name, kw in n.events if name == "arrival_marker_relook_unsent"]
    assert record == {"id": 817, "error": f"{error.__name__}: spin transport down"}
    assert n._arrival_relook.looked == {817} and n._arrival_relook.turn is None
    assert n._arrival_relook.current is None and len(n.requests) == 1
    # The ID's single look stays spent. The next empty plan is skipped natively.
    n.need_scan = True
    assert tick(n, []) is None and transport.call_count == 1 and not n.need_scan


@pytest.mark.parametrize("slots", SLOTS)
def test_live_spin_callback_error_is_not_absorbed(slots):
    n = ready()

    def send(goal):
        request = Mock()
        request.add_done_callback.side_effect = RuntimeError("callback failed")
        n.requests.append((n.action_kind, goal, request))
        return request

    n.spin.send_goal_async = send
    n._wrap_send(n.spin)
    assert tick(n, slots) == "RuntimeError"
    assert n.pending and n._req_future is n.requests[-1][2] and n._goal_seq == 2 and n.action_kind == "scan"
    assert n._arrival_relook.looked == {817} and len(n.requests) == 2
    assert not any(name == "arrival_marker_relook_unsent" for name, _ in n.events)


def test_error_before_the_spin_transport_is_not_absorbed():
    n = ready()
    n._reset_idle_evidence = Mock(side_effect=RuntimeError("not the transport"))
    assert tick(n, []) == "RuntimeError"
    assert not n.pending and n._goal_seq == 1 and len(n.requests) == 1
    assert not any(name == "arrival_marker_relook_unsent" for name, _ in n.events)


@pytest.mark.parametrize("slots", SLOTS)
@pytest.mark.parametrize("when", ["log", "final"])
def test_r2obs_arrival_window_is_still_open_when_the_spin_leaves(slots, when):
    n = ready()
    n.t = n._arrival_relook.current.arrived + 3.99
    n.local_costmap = costmap(n.t - 0.25, "odom")
    lookup = n.tf.lookup_transform

    def last_lookup(parent, child, stamp):
        tr = lookup(parent, child, stamp)
        if when == "final" and n.pending and (parent, child) == ("map", "odom"):
            n.t += 0.02
        return tr

    def log(node, name, **kw):
        sink(node, name, **kw)
        if when == "log" and name == "arrival_marker_relook":
            node.t += 0.02

    n.tf.lookup_transform = last_lookup
    with patch.object(demo.Autopilot, "event", log), patch.object(demo.sweep, "headings", return_value=slots):
        n.minimal_arc_scan_enabled = n.scan_order_optimal = False
        n.send(n.spin, demo.Spin.Goal(), "scan")
    assert any(name == "arrival_marker_relook" for name, _ in n.events)
    assert n.t == pytest.approx(99.01)  # selected 3.99 s after the arrival, due to leave at 4.01 s
    assert len(n.requests) == 1 and not n.pending and n._goal_seq == 1
    assert n._arrival_relook.looked == {817} and not n.need_scan and n.plan["scan_skipped"]


@pytest.mark.parametrize("scanned", [False, True])
def test_r2obs_retry_window_is_still_open_when_the_approach_leaves(scanned):
    if scanned:
        n = priority([])
        closes = n._arrival_relook.current.scan_done + 2.0
    else:
        n = scene()
        arrival(n, seed=True)
        n.pose = (0.0, 0.0, 0.0)
        closes = n._arrival_relook.current.arrived + 4.0
    with patch.object(demo.Autopilot, "event", sink):
        frame(n, closes - 0.1)
    n.t = closes - 0.01
    sent = len(n.requests)
    # The frame is then 0.11 s old, well inside its own 2 s limit. Only the window has closed.
    assert not interrupt(n, lambda node: setattr(node, "t", node.t + 0.02))
    assert n.t == pytest.approx(closes + 0.01)
    assert n._arrival_relook.retried == {817} and len(n.requests) == sent and not n.pending


def showing(n):
    shown = []
    n._publish_plan = lambda: shown.append(copy.deepcopy(n.plan))
    return shown


@pytest.mark.parametrize("slots", SLOTS)
def test_r2obs_withdrawn_spin_leaves_no_published_sector(slots):
    n = ready()
    shown = showing(n)
    lookup = n.tf.lookup_transform

    def last_lookup(parent, child, stamp):
        tr = lookup(parent, child, stamp)
        if n.pending and (parent, child) == ("map", "odom"):
            n.map_version += 1
        return tr

    n.tf.lookup_transform = last_lookup
    assert not sector(n, slots)
    assert any(plan["scan_sectors"] and not plan["scan_skipped"] for plan in shown)
    assert shown[-1] == n.plan and n.plan["scan_skipped"] and not n.plan["scan_sectors"]


def test_r2obs_withdrawn_approach_leaves_no_published_goal():
    n = priority(SLOTS[1])
    shown, before = showing(n), copy.deepcopy(n.plan)
    assert "goal" not in before
    assert not interrupt(n, lambda node: setattr(node, "map_version", node.map_version + 1))
    assert any("goal" in plan for plan in shown)
    assert n.plan == before and shown[-1] == before
