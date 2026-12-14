"""Offline P1 contracts. Uses the demo's ROS import fixtures, no action client or node."""
import ast
import json
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from demo_autopilot import DemoAutopilot
from far_unexplored_guard import PassiveBearings, RegionGuard, Routes
from scipy.spatial.transform import Rotation
from test_field_v37_p37 import node
from v45_off import V46Off

HERE = Path(__file__).resolve().parent


def camera():
    n = node()
    n.started, n.finished, n.excluded_marker_id = 0., False, -1
    n.ignored_observations = 0
    n.tf, n._confirm_track, n.navigate = Mock(), Mock(), Mock()
    n.tf_point = lambda p, *a: np.asarray(p)
    n._far_bearings = PassiveBearings()
    n.events = []
    n.event = lambda e, **kw: n.events.append(dict(event=e, **kw))
    return n


def frame(n, mid=817, ts=100., angle=0., origin=(0., 0.), endpoint=None, **meta):
    ns = round(ts * 1e9)
    sec, nanosec = divmod(ns, 10**9)
    stamp = NS(sec=sec, nanosec=nanosec)
    n.now = lambda: ts + .01
    n.tf.lookup_transform.return_value = NS(
        header=NS(stamp=stamp, frame_id="map"), child_frame_id="odom",
        transform=NS(translation=NS(x=0., y=0., z=0.), rotation=NS(x=0., y=0., z=0., w=1.)))
    x, y = endpoint if endpoint is not None else (origin[0] + 5.7 * math.cos(angle), origin[1] + 5.7 * math.sin(angle))
    # Build a consistent camera pose for synthetic map-plane rays. The full
    # recorded camera/optical sample is used separately in the callback tests.
    dx, dy = x - origin[0], y - origin[1]
    rho = math.hypot(dx, dy)
    depth = meta.get("depth_z_m", 5.7)
    z = depth if depth and .15 < depth < 10 else 5.7
    dz = math.sqrt(max(0., z*z - rho*rho))
    side = math.sqrt(max(0., rho*rho - z*z))
    pitch = math.atan2(rho, dz) - math.atan2(side, z)
    q = Rotation.from_euler("ZY", [math.atan2(dy, dx), pitch]).as_quat().tolist()
    exposure = {"frame": "test_optical", "camera_tf_ns": ns, "camera_tf_exact": True, "rgb_ns": ns, "depth_ns": ns,
                    "arrival_s": ts, "odom_camera": [[*origin, .20 - dz], q], "xyz": [side, 0., z], "normal": [0., 0., -1.]}
    data = {"depth_z_m": depth, "quiet_sides": 4, "minimum_edge_px": 15., "quiet_zone_passed": True, "exposure": exposure}
    data.update(meta)
    m = NS(id=mid, type=2, action=0, ns="raw_aruco", header=NS(frame_id="odom", stamp=stamp),
           text=json.dumps(data), pose=NS(position=NS(x=x, y=y, z=.20)))
    n.observations(NS(markers=[m]))


@pytest.mark.parametrize("mid", [0, 341, 682, 1023, -1, 1024])
def test_deny(mid):
    n = camera()
    frame(n, mid)
    assert not n._far_bearings.rays


@pytest.mark.parametrize("bad", [
    {"depth_z_m": d} for d in (None, 0., -1., 2.99, 7.01, False, float("nan"), float("inf"))
] + [{"quiet_sides": 2}, {"quiet_sides": True}, {"quiet_zone_passed": False},
     {"rejected": True}, {"reject_reason": "depth_lift"}, {"exposure": {}}])
def test_invalid(bad):
    n = camera()
    frame(n, **bad)
    assert not n._far_bearings.rays


def test_provisional_yaw_only_once():
    n = camera()
    frame(n)
    assert n.tracks[817]["confirmed"] is False and not n.tracks[817]["quality_stamps"]
    turn = math.radians(20)
    xy = np.array([1., .05])
    g = n._far_bearings
    assert g.yaw(n, [0, 1], turn) == turn
    assert g.yaw(n, xy, math.pi) == math.pi
    assert g.yaw(n, xy, turn) == pytest.approx(math.radians(15))
    assert g.yaw(n, xy, turn) == turn
    assert np.array_equal(xy, [1., .05])
    frame(n)  # duplicate
    frame(n, ts=101., angle=math.pi)  # rejected by the existing hypothesis gate
    assert not g.rays
    n.navigate.assert_not_called()
    n._confirm_track.assert_not_called()


@pytest.mark.parametrize("angle", [0, 8, -8, .090611, 360 - 8])
def test_conflict_and_quarantine(angle):
    n = camera()
    frame(n, 1)
    frame(n, 80, 100.6, math.radians(angle))
    assert not n._far_bearings.rays
    assert n.events[-1]["event"] == "far_bearing_conflict_dropped"
    frame(n, 1, 101.)
    assert not n._far_bearings.rays
    frame(n, 1, 114.)
    assert set(n._far_bearings.rays) == {1}


@pytest.mark.parametrize("reason", ["inspection", "target_confirmed", "marker_pull", "ttl", "confirmed"])
def test_retire(reason, monkeypatch):
    n = camera()
    frame(n)
    if reason == "ttl":
        n.now = lambda: 112.
    elif reason == "confirmed":
        n.tracks[817]["confirmed"] = True
    else:
        from demo_autopilot import Autopilot
        monkeypatch.setattr(Autopilot, "event", lambda *a, **kw: None)
        DemoAutopilot.event(n, reason, id=817)
    assert n._far_bearings.yaw(n, (1., 0.), .1) == .1
    assert not n._far_bearings.rays


def raster(g, r, origin, t):
    return NS(header=NS(frame_id="map", stamp=NS(sec=int(t), nanosec=int(t % 1 * 1e9))),
              info=NS(origin=NS(position=NS(x=origin[0], y=origin[1]), orientation=NS(z=0., w=1., x=0., y=0.)),
                      height=g.shape[0], width=g.shape[1], resolution=r), data=g.copy())


def planner(g=None, r=.05, origin=(0., 0., 0.), pose=(1., 2., 0.), now=100.):
    if g is None:
        g = np.zeros((80, 140), np.int8)
        g[:, 90:] = -1
    n = DemoAutopilot.__new__(DemoAutopilot)
    n._region_guard = RegionGuard()
    n.map_msg, n.local_costmap, n.sweep_cost = [raster(g, r, origin, now - .5) for _ in range(3)]
    n.now = lambda: now
    n._pose = lambda: pose
    n.started, n.visited = 0., []
    n.frontier_tsp_interior_first = True
    n._active_end_filter = lambda: None
    n.scan_clearance, n.virtual_clearance = .41, .44
    n.map_version = 1
    n._clear_cache = n.bump_walls = n.raised = None
    n.blocked = NS(blocks=lambda p: False, zones=[])
    n.bumps = n.room_ring_pts = []
    n._allowed = lambda pts: [True]
    n._restricting = lambda: False
    n._gv_consecutive = n.global_view_max_consecutive = 2
    n.frontier_cleared_preempt = n.frontier_cleared_prefilter = True
    n.travel_speed, n.max_w = .25, .4
    n.measured = lambda key, fn: fn()
    n.events = []
    n.event = lambda e, **kw: n.events.append(dict(event=e, **kw))
    return n


def compare(n, pts=None):
    top = [] if pts is None else list(pts)
    n._region_guard.compare(n, *n.grid_info(), n._pose()[:2], top)
    return top


def test_same_tsp_no_priority():
    n = planner()
    base = [np.array([1., 2.9]), np.array([1., 1.1])]
    order = n._order_frontiers_tsp(*n.grid_info(), n._pose()[:2], base, "frontier_only")
    assert [e["event"] for e in n.events] == ["unexplored_region_probe", "tsp_plan"]
    assert len(order) == 3 and n.events[1]["n_frontiers"] == 3
    assert n.events[0]["frontier_cells"] >= 12 and n.events[0]["path_m"] <= 4.
    assert any(np.array_equal(order[0], xy) for xy in base)  # insertion does not force first place
    assert n._region_guard.valid(n, n._region_guard.proposed)


@pytest.mark.parametrize("what", ["stale", "missing", "frame", "outside", "origin",
                                  "map", "global", "local", "unknown", "virtual", "zone", "tiny", "early"])
def test_no_probe(what):
    n = planner()
    if what == "stale":
        n.map_msg.header.stamp.sec -= 10
    elif what == "missing":
        n.sweep_cost = None
    elif what == "frame":
        n.sweep_cost.header.frame_id = "wrong"
    elif what == "outside":
        n.sweep_cost.info.origin.position.x = 10.
    elif what == "origin":
        n.map_msg.data[40, 20] = 100
    elif what in ("map", "global", "local", "unknown"):
        msg = dict(map=n.map_msg, local=n.local_costmap, unknown=n.map_msg, **{"global": n.sweep_cost})[what]
        msg.data[:, 40:42] = -1 if what == "unknown" else 100
        if what == "unknown":
            msg.data[:, :42] = -1
    elif what == "virtual":
        n.room_ring_pts = [(2., .05 * i) for i in range(80)]
    elif what == "zone":
        n.blocked.zones = [(3.8, 2., "bump", 3.)]
    elif what == "tiny":
        n.map_msg.data[:, 90:] = 0
        n.map_msg.data[39:41, 89:91] = -1
    else:
        n._gv_consecutive = 0
    base = [(1., 1.)]
    assert compare(n, base) == base and not n.events


def test_corridor_reopens_once():
    n = planner()
    g = n._region_guard
    xy = (3.6, 2.)
    assert g.valid(n, xy)
    n.sweep_cost.data[:, 45] = 100
    g.failed(xy, 70., .85)
    assert not compare(n)
    n.sweep_cost.data[:, 45] = 0
    g.failed(xy, 70.01, .85)
    assert not compare(n)
    n.now = lambda: 100.02
    n._add_temp_goal_block(xy, 70., ttl_s=30.03)
    assert not compare(n)
    n.now = lambda: 100.04
    assert np.array_equal(compare(n)[0], xy)
    g.failed((3.62, 2.), 100.05, .85)
    assert not g.pending and not g.ordinary([(3.62, 2.)])
    assert not compare(n)
    assert [e["event"] for e in n.events] == ["unblocked_goal_retry_once"]


def test_stale_at_dispatch_no_send():
    n = planner()
    xy = compare(n, [(1., 1.)])[-1]
    n.sweep_cost.data[:, 45] = 100
    n.navigate(xy, 0., "explore")
    assert n.events[-1]["reason"] == "dispatch_recheck"


def test_no_snap_even_in_free_component():
    g = np.zeros((120, 120), dtype=int)
    g[40, 20] = 100
    routes = Routes(g, .05, (0., 0., 0.), (1., 2.), .41)
    assert routes.path((3., 2.)) is None


def test_arm_only():
    def settings(arm):
        cmd = f'source improved_profile.bash && source field_arm_{arm}.bash && echo "$TB4_AUTOPILOT_PARAMS"'
        env = {"PATH": os.environ["PATH"], "TB4_RGB_RES": "720", "TB4_RESEARCH_PROFILE": "R720ShortLocalNearPublishedGuard"}
        return json.loads(subprocess.check_output(["bash", "-ec", cmd], cwd=HERE, env=env))
    old, new = settings("v45_all"), settings("v46_all")
    assert new["marker_hints"] is False
    assert new.pop("nflb_unseen_face_yaw_bias") is False
    for k in V46Off.flags:
        assert k not in old and new.pop(k) is True
    assert new == old


def test_off_identical():
    ref = subprocess.check_output(["git", "show", "c422ebc8:woo_solution/demo/demo_autopilot.py"], cwd=HERE)
    assert ast.dump(V46Off().visit(ast.parse((HERE / "demo_autopilot.py").read_bytes()))) == ast.dump(ast.parse(ref))


@pytest.mark.parametrize("preserve", [True, False])
def test_real_frontier_dispatch_keeps_xy(monkeypatch, preserve):
    from demo_autopilot import Autopilot
    n = camera()
    frame(n)
    del n.navigate
    n._idle_pairs, n.sweep_queue = [], []
    n._strike_at = n.perimeter_choice = n.surface_route = n.pull_choice = None
    n.furniture_choice = n.global_choice = n.local_choice = None
    n.fast_escape = n.face_coverage = n.face_views = n.transit_tree = False
    n.frontier_streak = 0
    n.plan = {}
    n._pose = lambda: (0., 0., 0.)
    n._publish_plan = Mock()
    sent = Mock()
    monkeypatch.setattr(Autopilot, "navigate", sent)
    n.navigate((1., .1), math.radians(10.), "explore", preserve_viewpoint=preserve)
    sent.assert_called_once()
    xy, yaw, kind = sent.call_args.args
    assert xy == (1., .1) and kind == "explore"
    assert yaw == pytest.approx(math.radians(10 if preserve else 5))
    assert n.plan["goal"]["yaw"] == yaw


def test_active_pull_and_missing_exposure_never_authorize():
    n = camera()
    n.pulls = NS(active=(817, (1., 2.)))
    frame(n)
    assert not n._far_bearings.rays
    n.pulls.active = None
    frame(n, ts=101., exposure={"camera_tf_exact": False})
    assert not n._far_bearings.rays


def test_pending_no_native_duplicate_and_no_expired_evidence():
    n = planner()
    xy = (3.6, 2.)
    g = n._region_guard
    g.failed(xy, 65., .85)
    n.sweep_cost.header.stamp.sec = 65
    assert not g.ordinary([xy]) and not compare(n) and not g.spent
    n.sweep_cost.header.stamp.sec = 99
    assert np.array_equal(compare(n)[0], xy) and not g.ordinary([xy])
