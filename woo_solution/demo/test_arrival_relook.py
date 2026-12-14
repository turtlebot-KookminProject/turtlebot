"""Production sector planner, eligibility, framing, approach solver and fake action transport."""

import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import demo_autopilot as demo
import numpy as np
import pytest
from arrival_relook import ArrivalRelook
from scipy.spatial.transform import Rotation

IDENTITY = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def transform(child, timestamp, pose):
    sec, ns = divmod(timestamp, 10**9)
    t, q = pose
    return NS(
        header=NS(frame_id="map", stamp=NS(sec=sec, nanosec=ns)),
        child_frame_id=child,
        transform=NS(translation=NS(x=t[0], y=t[1], z=t[2]), rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3])),
    )


def scene(look=True, retry=True):
    n = demo.DemoAutopilot.__new__(demo.DemoAutopilot)
    params = json.loads(
        (Path(__file__).parent / "field_arms" / "cand_hc_combo_v113_clean_rp40_v2.json").read_text()
    )
    vars(n).update({k: v for k, v in params["overrides"].items() if not hasattr(type(n), k)})
    n.t, n.started, n.limit = 80.0, 0.0, 150.0
    n.now = lambda: n.t
    n.arrival_marker_relook_once, n.relook_reapproach_once = look, retry
    if look or retry:
        n._arrival_relook = ArrivalRelook()
    n.tracks, n.attempts, n.track_alt = {}, {}, {}
    n.track_reseed, n.track_reseeds, n.ignored_observations = True, 0, 0
    n.strict_marker_tf, n.excluded_marker_id = True, -1
    n.camera_k = np.array([[1018.0, 0, 640.0], [0, 1018.0, 360.0], [0, 0, 1.0]])
    n.camera_width_px, n.camera_height_px = 1280, 720
    n.pose, n.map_odom = (0.0, 0.0, -0.81), IDENTITY
    n._pose = lambda: n.pose
    n.robot = lambda: np.asarray(n.pose[:2])
    n.tf_point = lambda p, source="odom", target="map": (
        np.array([*n.robot(), 0.0]) if source == "base_link" else np.array(p, float)
    )

    def lookup(parent, child, stamp):
        base = ((*n.robot(), 0.0), Rotation.from_euler("z", n.pose[2]).as_quat())
        return transform(
            child, stamp.nanoseconds or round((n.t - 0.01) * 1e9), n.map_odom if child == "odom" else base
        )

    n.tf = NS(lookup_transform=lookup)
    n.map_msg, n.map_version = True, 1
    n.reposition_turn_radius, n.local_costmap = 0.22, costmap(97.0)
    n.grid = np.zeros((160, 160), np.int8)
    n.grid_info = lambda: (n.grid, 0.05, (-4.0, -4.0, 0.0))
    n._virtual_xy = lambda: np.empty((0, 2))
    n._clear_cache = n.raised = n.room_reg = n.room = n.bump_walls = None
    n.blocked = NS(zones=[], contacts=[], failed_regions=[])
    n.room_scope, n.fast_escape = "off", False
    n.approach_cache, n._approach_cache_version = {}, 1
    n.approach_goal_clearance, n.virtual_clearance = 0.36, 0.44
    n.approach_bearing_cycle = n.approach_retry_cap_enabled = n.approach_confirm_range_cap = True
    n.approach_retry_min_angle_deg, n.confirm_max_range_m = 30.0, 1.65
    n.measured = lambda name, call: call()
    n.target_count, n.too_high_skip, n._too_high_logged = 3, set(), set()
    n.real_framing = n.irls_marker_fusion = n.adaptive = True
    n.marker_reacquire = n.size_agnostic = n.pending = n.finished = n.cancel_requested = False
    n.pulls = demo.PullLedger()
    n.perimeter_guard_hold = n.perimeter_initial = n.sweep_initial = False
    n._pressed_sectors = set()
    n._active_goal_handle = n.goal = n._active_res_future = n._req_future = n.rec = None
    n.near_sector = n.surface_route = n.furniture_goal = n._strike_at = n.perimeter_choice = None
    n.furniture_choice = n.pull_choice = n.perimeter_goal = n.batch = n.local_choice = n.global_choice = None
    n.transit_tree = n.weave = n.face_goal = n.force_scan = n.face_coverage = n.face_views = False
    n.scan_w = n.max_w = 0.40
    n.travel_speed, n.nav_timeout_speed_mps = 0.306, 0.20
    n.scan_policy, n.scan_dwell, n.scan_max_sectors, n.scan_fov_param = "sector", 0.75, 2, -1.0
    n.idle_escapes, n.scan_repositions, n.repos_max = 0, 0, 0
    n.visits = NS(fresh_headings=lambda xy, hs, *a, **kw: hs)
    n.observe_until, n.observed, n.sweep_queue, n.plan = 0.0, [], [], {}
    n._publish_plan, n._reset_idle_evidence, n._maybe_finish_gv_scan = Mock(), Mock(), Mock()
    n._novel = lambda *a: np.array([])
    n._goal_seq, n._inspection_id = 0, None
    n.need_scan = True
    n.get_clock = Mock()
    n.events, n.requests = [], []
    n.nav, n.spin = Mock(), Mock()

    def send(goal):
        request = Mock()
        request.result.return_value.accepted = True
        n.requests.append((n.action_kind, goal, request))
        return request

    for client in (n.nav, n.spin):
        client.send_goal_async = send
        n._wrap_send(client)
    n._confirm_track = Mock()
    return n


def sink(n, name, **kw):
    n.events.append((name, kw))


def frame(n, t, point=(1.0, 0.0, 0.33), mid=817, quality=True, x=-0.5):
    odom = Rotation.from_quat(n.map_odom[1]).inv().apply(np.array(point) - n.map_odom[0])
    stamp = round(t * 1e9)
    sec, ns = divmod(stamp, 10**9)
    source = {
        "camera_tf_exact": True,
        "camera_tf_ns": stamp,
        "rgb_ns": stamp,
        "depth_ns": stamp,
        "xyz": [x, 0.0, 1.0],
    }
    source["frame"] = "oakd_rgb_camera_optical_frame"
    source["odom_camera"] = [(odom - source["xyz"]).tolist(), IDENTITY[1]]
    meta = {
        "exposure": source,
        "size_m": 0.18,
        "normal_odom": [-1.0, 0.0, 0.0],
        "depth_z_m": 1.0,
        "minimum_edge_px": 32,
        "quiet_zone_passed": quality,
    }
    marker = NS(
        id=mid,
        header=NS(frame_id="odom", stamp=NS(sec=sec, nanosec=ns)),
        pose=NS(position=NS(x=odom[0], y=odom[1], z=odom[2])),
        text=json.dumps(meta),
    )
    n.t = t
    n.observations(NS(markers=[marker]))


def start(n, mid=817):
    tr = n.tracks[mid]
    tr["attempt_count"] = 1
    tr["approach_views"] = [n.robot()]
    tr["hyp_approach_views"] = [n.robot()]
    n.attempts[mid] = n.t
    n._goal_seq += 1
    n._inspection_id, n.action_kind, n.action_start = mid, "approach", n.t
    n.nav.send_goal_async(Mock())


def complete(n, status=4, cancel=False, wrong=None):
    n.goal = n._active_goal_handle = n._req_future.result()
    future = n._active_res_future = Mock()
    if wrong == "handle":
        n._active_goal_handle = Mock()
    if wrong == "seq":
        n._goal_seq += 1
    if wrong == "id":
        n._inspection_id = 80
    feature = getattr(n, "_arrival_relook", None)
    if feature:
        owned = feature.owned_result(n, Mock() if wrong == "future" else future)
    n.goal = n._req_future = n._active_goal_handle = n._active_res_future = n._inspection_id = None
    n.pending = False
    if feature:
        feature.completed(n, owned, status, cancel)


def arrival(n, *, count=3, age=7.0, spread=0.0, seed=False, wrong=None, status=4, cancel=False, mid=817):
    frame(n, 79.0, mid=mid)
    n.t = 80.0
    start(n, mid)
    if seed:
        n._arrival_relook.reseed(n, mid, n.tracks[mid])
    for i in range(count):
        frame(n, 95.0 - age - 0.1 * (count - 1 - i), (1.0, spread if i == 0 else 0.0, 0.33), mid)
    n.t = 95.0
    complete(n, status, cancel, wrong)
    n.t += 2.0


def costmap(timestamp, frame_id="map"):
    origin = NS(position=NS(x=-1.025, y=-1.025, z=0.0), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))
    sec, nano = divmod(round(timestamp * 1e9), 10**9)
    return NS(
        header=NS(frame_id=frame_id, stamp=NS(sec=sec, nanosec=nano)),
        info=NS(resolution=0.05, width=41, height=41, origin=origin),
        data=[0] * (41 * 41),
    )


def sector(n, hs=None):
    hs = [-2.0, -2.7] if hs is None else hs
    with patch.object(demo.Autopilot, "event", sink), patch.object(demo.sweep, "headings", return_value=hs):
        n.minimal_arc_scan_enabled = n.scan_order_optimal = False
        n.send(n.spin, demo.Spin.Goal(), "scan")
    return [g.target_yaw for k, g, _ in n.requests if k == "scan"]


def finish_turn(n, fresh=True, quality=True, **kwargs):
    delta = n.requests[-1][1].target_yaw
    n.pose = (*n.pose[:2], n.pose[2] + delta)
    n.t += abs(delta) / 0.4
    if fresh:
        frame(n, n.t, quality=quality)
    n.t += 0.1
    complete(n, **kwargs)
    n.observe_until = n.t + n.scan_dwell
    n.t = n.observe_until


def retry(n):
    with patch.object(demo.Autopilot, "event", sink):
        return n._arrival_relook.retry(n)


@pytest.mark.parametrize("look,again", [(False, False), (True, False), (False, True), (True, True)])
def test_independent_switches(look, again):
    n = scene(look, again)
    arrival(n)
    assert sector(n) == pytest.approx([0.81 if look else -1.19])
    assert n.sweep_queue == [("scan", -2.7)]
    if look:
        assert [k for k, _ in n.events].count("arrival_marker_relook") == 1
        finish_turn(n)
        assert retry(n) is again
        assert not retry(n)
        assert len(n.requests) == 2 + int(again)


def respond(n):
    n._abandoned = set()
    n.perimeter_scan = False
    n.accepted(n._req_future)


def result(n):
    future = n._active_res_future
    future.result.return_value = NS(status=4, result=NS(error_code=0))
    n.result(future)


def test_bound_nav_and_spin_callbacks():
    n = scene()
    n.step_left = n.strike_limit = 0
    n.action_timeout = 45.0
    n.marker_hints = n.perimeter = None
    n.visits.remember_view = Mock()
    n._robot_offline = lambda: False
    n.perimeter_scan = n.prog_cancelled = False
    n.marker_pull = True
    n.step_timer = None
    n.goal_xy = n.goal_start_xy = None
    n._robot_spot_blocked = lambda *a, **kw: False
    n.cancel = Mock()
    with patch.object(demo.Autopilot, "event", sink):
        frame(n, 79.0)
        n.t = 80.0
        start(n)
        respond(n)
        for t in (87.8, 87.9, 88.0):
            frame(n, t)
        n.t = 95.0
        result(n)
        assert n.need_scan and n.force_scan and n.observe_until == 97.0
        n.t = n.observe_until
        n._release_confirmed_inspection()
        n.force_scan = False
        assert sector(n) == pytest.approx([0.81])
        respond(n)
        n.pose = (0.0, 0.0, 0.0)
        frame(n, 99.0)
        assert n._near_marker_in_view(817, n.t)
        assert not n._arrival_relook.retry(n)
        assert not n._prioritize_marker()
        n.cancel.assert_not_called()
        n.t += 0.1
        result(n)
        assert not n._arrival_relook.retry(n)
        n.t = n.observe_until
        assert n._prioritize_marker()
        assert not n.sweep_queue and not n._arrival_relook.retry(n)
        assert [r[0] for r in n.requests] == ["approach", "scan", "approach"]


@pytest.mark.parametrize(
    "options",
    [
        {"count": 1},
        {"count": 2},
        {"age": 10.01},
        {"spread": 0.101},
        {"wrong": "handle"},
        {"wrong": "seq"},
        {"wrong": "id"},
        {"wrong": "future"},
        {"status": 5},
        {"status": 6},
        {"cancel": True},
    ],
)
def test_invalid_arrival_keeps_native_sector(options):
    n = scene()
    arrival(n, **options)
    assert not retry(n)
    assert sector(n) == pytest.approx([-1.19])
    assert not n._arrival_relook.looked and len(n.requests) == 2


def interfere(n, cause):
    tr = n.tracks[817]
    if cause == "confirmed":
        tr["confirmed"] = True
    elif cause == "generation":
        tr["hypothesis_gen"] = 8
    elif cause == "approach_gen":
        tr["approach_hyp_gen"] = 8
    elif cause == "alias":
        n.tracks[80] = {"points": [(1.1, 0.0, 0.33)], "confirmed": False}
    elif cause == "id":
        n._inspection_id = 80
    elif cause == "owner":
        n.targeting = 80
    elif cause == "seq":
        n._goal_seq += 1
    elif cause == "request":
        n._req_future = Mock()
    elif cause == "handle":
        n._active_goal_handle = Mock()
    elif cause == "pointer":
        n.tracks[817] = tr.copy()
    elif cause == "hold":
        n._bumper_cancel_hold = True
    elif cause == "recovery":
        n.rec = {"why": "stuck"}
    elif cause == "deadline":
        n.limit = n.t + 3.0
    elif cause == "mission":
        n.started += 0.1
    elif cause == "frame":
        n.map_odom = ((0.11, 0.0, 0.0), IDENTITY[1])
    elif cause == "stale_tf":
        n.tf.lookup_transform = lambda *a: transform("base_link", round((n.t - 0.6) * 1e9), IDENTITY)
    elif cause == "tf_lost":
        n.tf.lookup_transform = Mock(side_effect=demo.TransformException("missing"))
    elif cause == "los":
        n.grid[:, 90] = 100
    elif cause == "attempt":
        n.attempts[817] += 1.0
    elif cause == "expired":
        n.t += 8.0
    else:
        raise AssertionError(cause)


CONFLICTS = (
    "confirmed",
    "generation",
    "approach_gen",
    "alias",
    "id",
    "owner",
    "seq",
    "request",
    "handle",
    "pointer",
    "hold",
    "recovery",
    "deadline",
    "mission",
    "frame",
    "stale_tf",
    "tf_lost",
    "los",
    "attempt",
    "expired",
)


@pytest.mark.parametrize("cause", CONFLICTS)
def test_changed_before_scan(cause):
    n = scene()
    arrival(n)
    interfere(n, cause)
    if cause == "los":
        assert sector(n) == pytest.approx([0.81])
        finish_turn(n)
        assert not retry(n) and len(n.requests) == 2
        return
    assert sector(n) == pytest.approx([-1.19])
    assert not n._arrival_relook.looked and not retry(n)
    assert not [k for k, _ in n.events if k == "arrival_marker_relook"]


@pytest.mark.parametrize("cause", CONFLICTS)
def test_changed_before_priority(cause):
    n = scene()
    arrival(n)
    sector(n)
    finish_turn(n)
    interfere(n, cause)
    assert not retry(n)
    assert n.attempts[817] == (81.0 if cause == "attempt" else 80.0)
    assert len(n.requests) == 2


@pytest.mark.parametrize("hs", [[-0.81], [-0.80], [-0.81, -2.7]])
def test_no_added_slot_even_after_dwell(hs):
    n = scene()
    arrival(n)
    assert sector(n, hs) == []
    assert len(n.requests) == 1
    assert n._arrival_relook.current is None
    assert sector(n) == pytest.approx([-1.19])


def test_only_existing_slot_and_no_in_frame_rotation():
    n = scene()
    arrival(n, age=10.0, spread=0.1)
    n.pose = (0.0, 0.0, -0.4)
    assert sector(n) == pytest.approx([-1.6])
    assert not n._arrival_relook.looked


@pytest.mark.parametrize("edge,expected", [(True, 0.40), (False, -1.6)])
def test_in_frame_outward_requires_direction_match(edge, expected):
    n = scene()
    frame(n, 79.0)
    n.t = 80.0
    start(n)
    for i, x in enumerate([0.42, 0.48, 0.54]):
        frame(n, 88.0 + i * 0.1, x=-x if edge else x)
    n.t = 95.0
    complete(n)
    n.local_costmap = costmap(n.t)
    n.pose = (0.0, 0.0, -0.4)
    assert sector(n) == pytest.approx([expected])


@pytest.mark.parametrize("gap,bad", [(0.26, False), (0.25, False), (0.2, True)])
def test_actual_parent_admissions_and_time_window(gap, bad):
    n = scene()
    frame(n, 79.0)
    n.t = 80.0
    start(n)
    for i in range(3):
        frame(n, 85.0 + i * gap, quality=(i != 1 or not bad))
    frame(n, 85.6, quality=False)
    n.t = 95.0 + gap * 2
    complete(n)
    n.local_costmap = costmap(n.t)
    assert sector(n) == pytest.approx([0.81 if gap == 0.25 else -1.19])


@pytest.mark.parametrize(
    "outcome",
    [
        {"fresh": False},
        {"quality": False},
        {"cancel": True},
        {"status": 6},
        {"status": 5},
        {"wrong": "handle"},
        {"wrong": "seq"},
    ],
)
def test_consumed_even_after_failed_or_empty_spin(outcome):
    n = scene()
    arrival(n)
    sector(n)
    assert n._arrival_relook.looked == {817}
    finish_turn(n, **outcome)
    assert not retry(n)
    n.t += 0.1
    n._arrival_relook.reseed(n, 817, n.tracks[817])
    start(n)
    assert n._arrival_relook.current is None and not retry(n)
    assert len(n.requests) == 3


@pytest.mark.parametrize("seed,quality,expected", [(True, True, True), (True, False, False), (False, True, False)])
def test_reseed_without_relook_still_needs_post_arrival_evidence(seed, quality, expected):
    n = scene(False, True)
    arrival(n, seed=seed)
    assert not retry(n)
    n.pose = (0.0, 0.0, 0.0)
    frame(n, 97.1, quality=quality)
    frame(n, 97.2, quality=False)
    assert not n._approach_candidate_state(817, n.tracks[817], n.t, mutate=False)[0]
    assert retry(n) is expected
    assert not retry(n) and len(n.requests) == 1 + int(expected)
    assert not n._arrival_relook.looked


@pytest.mark.parametrize(
    "failure", ["range", "framing", "clearance", "costmap", "timeout", "zones", "temp", "same", "cap", "future"]
)
def test_no_safety_or_time_bypass(failure):
    n = scene()
    arrival(n)
    sector(n)
    finish_turn(n)
    old = n.tracks[817]["attempt_count"]
    if failure == "range":
        n.confirm_max_range_m = 1.66
    elif failure == "framing":
        n.camera_height_px = 50
    elif failure == "clearance":
        n.grid[81, :] = n.grid[79, :] = 100
    elif failure == "costmap":
        n._blocked_scan_at_current_pose = lambda: True
    elif failure == "timeout":
        n.limit = n.t + 15.9
    elif failure == "zones":
        n.blocked.zones = [(0.0, 0.0, "bumped", 4.0)]
    elif failure == "temp":
        n._temp_goal_blocks = [(0.0, 0.0, n.t + 15.0, 4.0)]
    elif failure == "same":
        n.approach = lambda *a, **kw: n.robot()
    elif failure == "cap":
        n.tracks[817]["attempt_count"] = old = 100
    elif failure == "future":
        n.t -= 0.95
        n.observe_until = 0.0
    assert not retry(n)
    assert len(n.requests) == 2 and n.tracks[817]["attempt_count"] == old


@pytest.mark.parametrize("cause", ["time", "map", "blocking", "bumper", "frame", "id", "los"])
def test_last_transport_check_and_rollback(cause):
    n = scene()
    arrival(n)
    sector(n)
    finish_turn(n)
    seq = n._goal_seq
    queue = list(n.sweep_queue)

    def interrupt(node, name, **kw):
        if name == "navigate":
            if cause == "time":
                node.t += 4.0
            elif cause == "map":
                node.map_version += 1
            elif cause == "blocking":
                node.blocked.zones.append((kw["x"], kw["y"], "nav2_aborted", 0.4))
            elif cause == "bumper":
                node._bumper_cancel_hold = True
            else:
                interfere(node, cause)
        sink(node, name, **kw)

    with patch.object(demo.Autopilot, "event", interrupt):
        assert not n._arrival_relook.retry(n)
    assert n._arrival_relook.retried == {817}
    assert not n.pending and n._goal_seq == seq and n.sweep_queue == queue
    assert len(n.requests) == 2 and n._inspection_id == (80 if cause == "id" else None)
    assert n.attempts[817] == 80.0 and not retry(n)


def test_first_sector_preflight_deferred_and_not_reused():
    n = scene()
    arrival(n)
    n._blocked_scan_at_current_pose = Mock(side_effect=[False, True])
    assert not sector(n)
    assert n._arrival_relook.current is None and not n.need_scan
    assert len(n.requests) == 1


def test_new_observation_too_late():
    n = scene()
    arrival(n)
    sector(n)
    finish_turn(n, fresh=False)
    frame(n, n.t + 3.0)
    assert not retry(n) and len(n.requests) == 2


@pytest.mark.parametrize(
    "fault", ["stale", "camera", "frame", "nominal", "odom", "fallback", "stamp", "valid_correction"]
)
def test_quality_requires_exact_transform_provenance(fault):
    n = scene()
    real = n._arrival_relook.sample

    def alter(node, marker, meta, tf, fallback, xyz, odom, *, corrected):
        if node.t >= 88.0:
            src = meta["exposure"]
            if fault == "stale":
                node.t += 0.51
            if fault == "camera":
                src["camera_tf_exact"] = False
            if fault == "frame":
                src["frame"] = "other_camera"
            if fault == "nominal":
                tf.header.stamp.nanosec += 1
            if fault == "odom":
                src["odom_camera"][0][0] += 0.02
            if fault == "stamp":
                src["rgb_ns"] -= 1
            if fault == "fallback":
                fallback = True
            if fault == "valid_correction":
                corrected = True
                tf.transform.translation.x += 0.025
        real(node, marker, meta, tf, fallback, xyz, odom, corrected=corrected)

    n._arrival_relook.sample = alter
    arrival(n)
    assert sector(n) == pytest.approx([0.81 if fault == "valid_correction" else -1.19])


def test_other_marker_can_still_preempt_relook():
    n = scene()
    n.marker_pull = True
    n.step_timer = None
    n.cancel = Mock()
    arrival(n)
    sector(n)
    respond(n)
    n.pose = (0.0, 0.0, 0.0)
    frame(n, 99.0)
    frame(n, 99.1, point=(1.48, 0.0, 0.33), mid=723)
    with patch.object(demo.Autopilot, "event", sink):
        assert n._prioritize_marker()
    assert n._priority_marker[0] == 723
    n.cancel.assert_called_once()


def test_priority_transport_failure_releases_pending_only():
    n = scene()
    arrival(n)
    sector(n)
    finish_turn(n)
    n.nav.send_goal_async = Mock(side_effect=RuntimeError("transport down"))
    n._wrap_send(n.nav)
    seq = n._goal_seq
    assert not retry(n) and not retry(n)
    assert n._goal_seq == seq and not n.pending and n._req_future is None
    assert n.attempts[817] == 80.0 and n._arrival_relook.retried == {817}


def test_rejected_spin_cannot_delegate_its_evidence_to_second_sector():
    n = scene()
    arrival(n)
    sector(n)
    n.goals_rejected = 0
    n._req_future.result.return_value.accepted = False
    with patch.object(demo.Autopilot, "event", sink):
        respond(n)
    assert n._arrival_relook.looked == {817}
    n._sector_turn(-0.9)
    assert n._arrival_relook.current is None
    finish_turn(n)
    assert not retry(n)


def test_consumed_before_event_write_and_deadline_change():
    n = scene()
    arrival(n)

    def slow(node, name, **kw):
        if name == "arrival_marker_relook":
            assert node._arrival_relook.looked == {817}
            node.t += 60.0

    with patch.object(demo.Autopilot, "event", slow), patch.object(demo.sweep, "headings", return_value=[-2.0]):
        n.minimal_arc_scan_enabled = False
        n.send(n.spin, demo.Spin.Goal(), "scan")
    assert len(n.requests) == 1
    assert n._arrival_relook.current is None and not retry(n)


@pytest.mark.parametrize("cause", [why for why in CONFLICTS if why != "los"])
def test_empty_sector_respects_ownership_tf_and_budget(cause):
    n = scene()
    arrival(n)
    interfere(n, cause)
    assert not sector(n, []) and len(n.requests) == 1
    assert not n._arrival_relook.looked and not retry(n)
    assert not n.need_scan and n.plan["scan_skipped"]


@pytest.mark.parametrize(
    "options",
    [
        {"count": 1},
        {"count": 2},
        {"age": 10.0001},
        {"spread": 0.1001},
        {"wrong": "handle"},
        {"wrong": "seq"},
        {"wrong": "id"},
        {"wrong": "future"},
        {"status": 6},
        {"cancel": True},
    ],
)
def test_empty_is_not_an_excuse_for_weak_evidence(options):
    n = scene()
    arrival(n, **options)
    assert not sector(n, []) and not retry(n)
    assert n._arrival_relook.current is None and not n._arrival_relook.looked
    assert len(n.requests) == 1


@pytest.mark.parametrize("look,again", [(False, False), (True, False), (False, True), (True, True)])
def test_native_zero_and_existing_los_wall(look, again):
    n = scene(look, again)
    arrival(n)
    interfere(n, "los")
    with patch("arrival_relook.line_of_sight", side_effect=AssertionError("stationary spin queried LOS")):
        turns = sector(n, [])
    assert not n.sweep_queue
    if look:
        assert turns == pytest.approx([0.81])
        assert not n.observed and not n.plan["scan_skipped"] and len(n.plan["scan_sectors"]) == 1
        assert n.requests[-1][1].time_allowance.sec == 10
        (event,) = [kw for k, kw in n.events if k == "arrival_marker_relook"]
        assert event["native_yaw_rad"] is None and event["reason"] == "unconfirmed_arrival_empty"
        assert not any(k == "scan_skipped" for k, _ in n.events)
        finish_turn(n)
        assert not retry(n) and len(n.requests) == 2
        assert n._arrival_relook.retried == ({817} if again else set())
    else:
        assert not turns and len(n.observed) == 1 and n.plan["scan_skipped"]
        assert len(n.requests) == 1


@pytest.mark.parametrize("raw", [[], [-2.0, -2.7]])
def test_actual_local_costmap_spin_guard(raw):
    n = scene()
    arrival(n)
    n.reposition_turn_radius = 0.27
    n.local_costmap = NS(
        header=NS(frame_id="map", stamp=NS(sec=97, nanosec=0)),
        info=NS(
            resolution=0.05,
            width=3,
            height=3,
            origin=NS(position=NS(x=-0.075, y=-0.075), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)),
        ),
        data=[0, 0, 0, 0, 100, 0, 0, 0, 0],
    )
    assert n._blocked_scan_at_current_pose()
    assert not sector(n, raw) and len(n.requests) == 1
    assert not n.need_scan and n._arrival_relook.current is None
    assert any(k == "scan_deferred" for k, _ in n.events)
    assert not n._arrival_relook.looked


@pytest.mark.parametrize("late_guard", ["bumper", "deadline", "pose", "blocked"])
def test_empty_last_guard_after_log(late_guard):
    n = scene()
    arrival(n)

    def intervene(node, name, **kw):
        if name == "arrival_marker_relook":
            assert node._arrival_relook.looked == {817}
            if late_guard == "bumper":
                node._pressed_sectors.add("front")
                node._bumper_seen = node.now()
            elif late_guard == "deadline":
                node.t += 60.0
            elif late_guard == "pose":
                node.pose = (0.1, 0.0, -0.81)
            else:
                node._blocked_scan_at_current_pose = lambda: True
        sink(node, name, **kw)

    with patch.object(demo.Autopilot, "event", intervene), patch.object(demo.sweep, "headings", return_value=[]):
        n.minimal_arc_scan_enabled = False
        n.send(n.spin, demo.Spin.Goal(), "scan")
    assert n._arrival_relook.looked == {817}
    assert n._arrival_relook.current is None and len(n.requests) == 1


def test_visit_filtered_nonempty_sector_stays_skipped():
    n = scene()
    arrival(n)
    n.visits.fresh_headings = Mock(return_value=[])
    assert not sector(n, [-2.0, -2.7])
    assert n.plan["scan_skipped"] and not n._arrival_relook.looked
    assert [k for k, _ in n.events][-2:] == ["scan_limited", "scan_skipped"]


def test_empty_sector_new_block_during_decision_prevents_activation():
    n = scene()
    arrival(n)
    n._blocked_scan_at_current_pose = Mock(side_effect=[False, True])
    assert not sector(n, []) and not n._arrival_relook.looked
    assert not any(k == "arrival_marker_relook" for k, _ in n.events)
    assert n.plan["scan_skipped"] and len(n.requests) == 1


def test_empty_sector_in_frame_keep_skip():
    n = scene()
    arrival(n)
    n.pose = (0.0, 0.0, -0.20)
    assert not sector(n, []) and not n._arrival_relook.looked
    assert len(n.requests) == 1


@pytest.mark.parametrize("status", [4, 5, 6])
def test_empty_reseed_cannot_refill_mission_budget(status):
    n = scene()
    arrival(n, age=10.0, spread=0.1)
    assert sector(n, []) == pytest.approx([0.81])
    finish_turn(n, fresh=False, status=status, cancel=status == 5)
    assert not retry(n)
    n.pose = (0.0, 0.0, -0.81)
    start(n)
    tr = n.tracks[817]
    tr["hypothesis_gen"] = 5
    n._arrival_relook.reseed(n, 817, tr)
    for _ in range(3):
        frame(n, n.t + 0.1)
    complete(n)
    n.t += 2.0
    n.need_scan = True
    assert sector(n, []) == pytest.approx([0.81])
    assert len(n.requests) == 3 and not retry(n)
    assert n._arrival_relook.looked == {817}


def test_standalone_near_sector_receipt_and_normal_retry():
    from near_sector import NearSector

    n = scene()
    arrival(n)
    n.near_sector = NearSector(True, True)
    n.perimeter_scan = False
    n.incidence = NS(min_edge_px=21, size=0.18)
    n.seen_min_distance = lambda: 0.85
    n._novel_min_distance = lambda: 0.85
    with patch.object(n.near_sector, "_rays", return_value=(np.array([]), np.array([]))):
        assert sector(n, []) == pytest.approx([0.81])
    (decision,) = [kw for k, kw in n.events if k == "near_sector_decision"]
    (receipt,) = [kw for k, kw in n.events if k == "near_sector_action"]
    assert decision["native_slots"] == 0 and receipt["action"] == "spin_request"
    assert receipt["seq"] == decision["seq"] and n.near_sector.dispatch is None
    assert receipt["delta_rad"] == pytest.approx(0.81)
    finish_turn(n)
    assert retry(n) and not retry(n)
    assert [k for k, _, _ in n.requests] == ["approach", "scan", "approach"]
