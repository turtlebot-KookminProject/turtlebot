#!/usr/bin/env python3
"""ROS smoke test of DemoAutopilot's real-robot hooks (no robot, isolated domain).

Blocked zones, nearby camera viewpoints before frontiers, blur gating of the
visibility memory and the slower scan time allowance.
"""

import json
import os
import math
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from osp_tb4.core import world_to_cell
import rclpy
from nav2_msgs.action import Spin

sys.path.insert(0, str(Path(__file__).resolve().parent))
import autopilot_package.autopilot as v13  # noqa: E402
from demo_autopilot import DemoAutopilot  # noqa: E402


class Done:
    def __init__(self, status):
        self.status = status

    def result(self):
        return self


def furniture_end_smoke(node):
    """Exercise the frontier hook, fixed-heading dispatch, result and clock-driven dwell."""
    from camera_framing import CAM_Z
    from furniture_ends import FurnitureEnds
    from raised_surfaces import RaisedLayer

    checks = [("furniture: off by default", node.furniture_ends is None)]
    grid, res, origin = np.zeros((160, 160), np.int8), .05, (-4., -4., 0.)
    robot = np.array([-2., 0.])
    frontiers = [np.array([-.5, 0.]), np.array([-.5, 2.])]
    clock = [1000.]
    node.now = lambda: clock[0]
    node.started, node.limit = clock[0] - 60., 600.
    node._pose = lambda: (*robot, 0.)
    node.grid_info = lambda: (grid, res, origin)
    node.map_msg = object()
    node.camera_k = np.array([[509.28, 0., 320.], [0., 509.28, 193.78], [0., 0., 1.]])
    node.camera_height_px = 360
    node.local_radius = node.global_every = 0
    node.room = node.room_reg = None
    node.prior_dir = ""
    node.room_ring_pts = []
    node.bumps.clear()
    node.map_version += 1
    node.furniture_end_looks = True
    node.furniture_ends = FurnitureEnds(.15, .25)
    node.raised = RaisedLayer(track_geometry=True)
    face = np.array([[.025, y, z] for y in np.arange(-.325, .326, .05) for z in (.625, .675)])
    for _ in range(2):
        node.raised.add(face, camera_xy=robot)
    node.blocked.zones.clear()
    node.visited.clear()
    node.finished = node.prog_cancelled = node.cancel_requested = node.force_scan = False
    node.goal = node.rec = node._strike_at = None
    node.pending = False
    node.observe_until = 0.
    node.weave = True
    node.scan_dwell = .2  # feature has its own minimum dwell
    node.hang_after = 0.

    with patch("demo_autopilot.frontier_goals_outside", return_value=frontiers), \
            patch.object(v13.Autopilot, "navigate") as send_nav:
        node.furniture_detour_sec = .5
        points = node._frontier_then_local(grid, res, origin, robot)
        checks.append(("furniture: expensive early look falls through", points is frontiers))
        late = node._furniture_look(grid, res, origin, robot, frontiers[0], 1)
        checks.append(("furniture: one frontier opens late sweep", late is not None and late.phase == "late_sweep"))
        node.started = clock[0] - node.furniture_sweep_after
        late = node._furniture_look(grid, res, origin, robot, frontiers[0], 2)
        checks.append(("furniture: elapsed threshold opens late sweep", late is not None and late.phase == "late_sweep"))
        node.started = clock[0] - 60.
        node.furniture_detour_sec = 8.
        points = node._frontier_then_local(grid, res, origin, robot)
        look = node.furniture_choice
        checks.append(("furniture: bounded detour precedes frontier", look is not None and look.phase == "detour"))
        if look is None:
            return checks
        node.visited.append(points[0])  # v13 appends before calling navigate
        node.navigate(points[0], 1., "explore")
        checks.append(("furniture: dispatch preserves yaw, tracks attempt and leaves normal visits alone",
                       send_nav.call_args.args[1:] == (look.yaw, "coverage")
                       and not node.visited and look.record.attempted
                       and not node.sweep_queue and node.plan["goal"]["yaw"] == look.yaw))
        node.action_kind, node.action_start, node.action_timeout = "coverage", clock[0] - 1., 45.
        node.result(Done(4))
        checks.append(("furniture: successful arrival holds for at least 0.8 s",
                       node.furniture_dwell is not None and node.observe_until >= clock[0] + .8
                       and not node.need_scan))
        with patch.object(node, "_watch_dead_end", return_value=False), \
                patch.object(node, "_nav_unavailable", return_value=False), patch.object(v13.Autopilot, "tick"):
            clock[0] += .79
            node.tick()
            still_dwelling = node.furniture_dwell is not None
            clock[0] += .02
            node.tick()
        checks.append(("furniture: dwell logs completion only after its duration",
                       still_dwelling and node.furniture_dwell is None and any(
                           e["event"] == "furniture_end_dwell" and e["phase"] == "complete"
                           and e["elapsed_sec"] >= .8 for e in node.events)))
        points = node._frontier_then_local(grid, res, origin, robot)
        checks.append(("furniture: dispatched end is not offered twice", points is frontiers))

        node.furniture_ends = FurnitureEnds(.15, .25)
        node.furniture_refresh_at = node.furniture_motion_stamp = -math.inf
        node.odom_v = node.odom_w = 0.
        optical_quat = (-.5, .5, -.5, .5)  # camera pointing along map +x
        for _ in range(2):
            clock[0] += .4
            node.odom_wall = time.monotonic()
            node._observe_furniture(clock[0], np.full((360, 640), 1.7), (-1.675, 0., CAM_Z), optical_quat, node.camera_k)
        points = node._frontier_then_local(grid, res, origin, robot)
        checks.append(("furniture: natural depth view logs completion and removes the detour",
                       points is frontiers and any(e["event"] == "furniture_end_view_completed"
                                                   and e["source"] == "natural" for e in node.events)))

        node.furniture_ends = FurnitureEnds(.15, .25)
        node.started = clock[0] - node.furniture_sweep_after
        points = node._frontier_then_local(grid, res, origin, robot)
        look = node.furniture_choice
        checks.append(("furniture: late sweep dispatch available", look is not None and look.phase == "late_sweep"))
        if look is not None:
            node.visited.append(points[0])
            node.navigate(points[0], 1., "explore")
            node.cancel_requested = True
            node.action_kind, node.action_start = "coverage", clock[0] - 1.
            node.result(Done(4))
            checks.append(("furniture: late sweep logs dispatch and cancelled success skips dwell",
                           node.furniture_dwell is None and node.furniture_goal is None and any(
                               e["event"] == "furniture_end_look" and e["phase"] == "late_sweep"
                               for e in node.events)))
    return checks


from osp_tb4.core import coverage_goals as coverage_v13  # noqa: E402


def perimeter_smoke(node):
    from local_views import perimeter_route_costs
    from make_params import exploration_params
    from perimeter import Perimeter

    checks = [("perimeter: frontier default is inert", node.perimeter is None)]
    grid = np.full((240, 280), -1, np.int8)
    grid[19:221, 19:261] = 100
    grid[20:220, 20:260] = 0
    res, origin = .05, (-1., -1., 0.)
    robot = np.array([2., 4.])
    route = perimeter_route_costs(grid, res, origin, robot,
                                  route_allowed=lambda xy: np.abs(xy[:, 0] - 4) > .2,
                                  goal_allowed=lambda xy: xy[:, 1] < 6)
    checks.append(("perimeter: hard route barrier and soft goal mask",
                   np.isfinite(route(np.array([[3., 4.], [5., 4.], [3., 7.]]))).tolist()
                   == [True, False, False]))

    clock = [1000.]
    node.exploration = exploration_params({"explore_strategy": "perimeter", "perimeter_time_cap": 30.})
    node.perimeter = Perimeter(False, node.exploration["perimeter_time_cap"], node.event)
    node.perimeter_initial = True
    node.now = lambda: clock[0]
    node.started = clock[0]
    node.raised = node.room_reg = node.bump_walls = None
    node.fast_escape = False
    node.tracks.clear()
    node.sweep_queue.clear()
    node.scan_policy, node.scan_dwell = "sector", .2
    node._novel = lambda *_: np.array([.9, 1., -2.8])
    node._pose = lambda: (*robot, 0.)
    node.grid_info = lambda: (grid, res, origin)
    with patch.object(node, "_sector_turn") as turn:
        node.send(node.spin, Spin.Goal(), "scan")
        checks.append(("perimeter: a single short initial sector",
                       turn.call_count == 1 and .07 < abs(turn.call_args.args[0]) <= math.pi / 2
                       and not node.sweep_queue and node.perimeter_scan))
    node.perimeter_scan = False
    pull = (7, np.array([3., 5.]), 1., 2.)
    with patch.object(node, "_marker_pull", return_value=pull), \
            patch.object(node, "_perimeter_plan") as plan:
        points = node._frontier_then_local(grid, res, origin, robot)
        checks.append(("perimeter: marker pull gets first choice",
                       np.array_equal(points[0], pull[1]) and not plan.called))

    points = node._frontier_then_local(grid, res, origin, robot)
    leg = node.perimeter_choice
    checks.append(("perimeter: plans from the live map", leg is not None and leg.role == "acquire"))
    if leg is None:
        return checks
    leg = replace(leg, feature="corner", feature_xy=leg.wall)
    node.perimeter_choice = leg
    with patch.object(v13.Autopilot, "navigate") as send_nav:
        node.visited.append(points[0])
        node.navigate(points[0], 1., "explore")
        checks.append(("perimeter: reuses Nav2 coverage with its own heading",
                       send_nav.call_args.args == (leg.xy, leg.yaw, "coverage") and not node.visited
                       and node.plan["goal"]["kind"] == "perimeter"))
    node.action_kind, node.action_start, node.action_timeout = "coverage", clock[0], 45.
    node.cancel_requested = False
    robot[:] = leg.xy
    node.result(Done(4))
    checks.append(("perimeter: successful feature arrival dwells without a generic scan",
                   node.perimeter_dwell is not None and node.observe_until >= clock[0] + .8
                   and not node.need_scan and len(node.perimeter.arrivals) == 1))

    node._on_guard(SimpleNamespace(data='{"estop": true}'))
    with patch.object(node, "_watch_dead_end", return_value=False), \
            patch.object(node, "_nav_unavailable", return_value=False), \
            patch.object(v13.Autopilot, "tick") as base_tick, patch.object(node, "report"), \
            patch.object(node, "_perimeter_focus_ready", return_value=False):
        clock[0] += .1
        node.tick()
        checks.append(("perimeter: guard hold defers new goals", not base_tick.called))
    node._on_guard(SimpleNamespace(data='{"estop": false}'))
    with patch.object(node, "_watch_dead_end", return_value=False), \
            patch.object(node, "_nav_unavailable", return_value=False), \
            patch.object(v13.Autopilot, "tick") as base_tick, \
            patch.object(node, "_perimeter_focus_ready", return_value=True):
        node.tick()
        checks.append(("perimeter: reachable marker focus interrupts the optional dwell",
                       node.perimeter_dwell is None and base_tick.called and any(
                           e["event"] == "perimeter_dwell" and e["reason"] == "marker_focus"
                           for e in node.events)))

    node.goal = object()
    node.perimeter_goal = leg
    clock[0] = node.started + 30.
    with patch.object(node, "cancel") as cancel, patch.object(node, "_watch_dead_end", return_value=True), \
            patch.object(v13.Autopilot, "tick") as base_tick:
        node.tick()
        checks.append(("perimeter: cap cancels its own goal and recovery still owns the tick",
                       cancel.call_count == 1 and not base_tick.called and not node.perimeter.active
                       and any(e["event"] == "perimeter_end" and e["reason"] == "time_cap"
                               and e["elapsed_sec"] == 30. for e in node.events)))
    node.goal = node.perimeter_goal = None
    frontiers = [np.array([3., 4.])]
    look = SimpleNamespace(xy=(3.5, 4.))
    with patch("demo_autopilot.frontier_goals_outside", return_value=frontiers), \
            patch.object(node, "_furniture_look", return_value=look):
        points = node._frontier_then_local(grid, res, origin, robot)
        checks.append(("perimeter: handoff uses normal frontier and furniture scheduling",
                       np.array_equal(points[0], look.xy) and np.array_equal(points[1], frontiers[0])))
    return checks


def main():
    out = Path(tempfile.mkdtemp(prefix="blocked_smoke_"))
    # TB4_SMOKE_VIEW_RULES=field runs the same checks with the field view rules (default: auto = v13 here)
    rclpy.init(args=["--ros-args", "-p", f"output_dir:={out}", "-p", "autostart:=false",
                     "-p", "max_angular:=0.7", "-p", "scan_angular:=0.3",
                     "-p", f"view_rules:={os.environ.get('TB4_SMOKE_VIEW_RULES', 'auto')}"])
    node = DemoAutopilot()
    # The older checks below use geometry closer than the all-heights framing distance (1.71 m);
    # switch that rule off for them and check it on its own further down.
    seen_min_default, node.seen_min_param = node.seen_min_param, 0.0
    ok = []
    ok.append(("frontier wrapped", v13.frontier_goals.__name__ == "<lambda>"))
    ok.append(("coverage wrapped", v13.coverage_goals.__name__ == "<lambda>"))
    ok.append(("viewpoints wrapped", node.visibility.goals.__name__ == "<lambda>"))
    # 20 x 20 m free room, unknown outside, robot at origin, one 1 x 1 m box at (1.5..2.5, 0.5..1.5)
    res, origin = 0.05, (-10.0, -10.0, 0.0)
    grid = np.full((400, 400), -1, np.int8)
    grid[20:380, 20:380] = 0
    robot = np.array([0.0, 0.0])

    # --- blocked zones (local views off) ---
    node.local_radius = 0.0
    pts = v13.frontier_goals(grid, res, origin, robot, [])
    ok.append(("frontier candidates exist", len(pts) > 0))
    ref = node.v13_frontier_goals(grid, res, origin, robot, [])
    ok.append(("no zones: identical to v13 frontier_goals", len(ref) == len(pts)
               and all(np.allclose(a, b) for a, b in zip(ref, pts))))
    node.started = node.now()
    node._pose = lambda: (0.0, 0.0, 0.0)          # robot ends at the origin ...
    node.goal_start_xy = (-1.0, 0.0)               # ... after driving 1 m during the goal
    node.action_kind, node.action_start, node.action_timeout = "explore", node.now() - 46.0, 45.0
    node.goal_xy = (float(pts[0][0]), float(pts[0][1]))
    node.result(Done(5))
    z = node.blocked.zones
    ok.append(("timeout zone recorded with 1.0 m", len(z) == 1 and z[0][2] == "timeout" and z[0][3] == 1.0))
    pts2 = v13.frontier_goals(grid, res, origin, robot, [])
    near = [p for p in pts2 if np.hypot(p[0] - node.goal_xy[0], p[1] - node.goal_xy[1]) < 1.0]
    ok.append(("same frontier keeps a point outside the zone", len(pts2) > 0 and not near))
    node.action_kind, node.action_start = "explore", node.now() - 5.0
    node.result(Done(5))
    ok.append(("early cancel ignored", len(node.blocked.zones) == 1))
    node.action_kind, node.action_start = "explore", node.now() - 3.0
    node.goal_xy = (float(pts2[0][0]), float(pts2[0][1]))
    node.result(Done(6))
    ok.append(("explore abort zone 2.5 m", node.blocked.zones[-1][3] == 2.5))
    node.goal_start_xy = (0.0, 0.1)                # failed without moving: robot's fault, small zone
    node.action_kind, node.action_start = "explore", node.now() - 3.0
    node.goal_xy = (-8.0, -8.0)
    node.result(Done(6))
    ok.append(("no-progress abort zone 0.8 m", node.blocked.zones[-1][3] == 0.8))
    data = json.loads((out / "blocked_zones.json").read_text())
    ok.append(("blocked_zones.json per-zone radius", [zz["radius_m"] for zz in data["zones"]] == [1.0, 2.5, 0.8]))
    del node._pose
    node.blocked.zones.clear()

    # --- nearby camera viewpoint before frontier ---
    node.local_radius = 3.0
    grid[210:230, 230:250] = 100        # box: rows 210-229 (y 0.5..1.5), cols 230-249 (x 1.5..2.5)
    pts3 = v13.frontier_goals(grid, res, origin, robot, [])
    local = node.local_choice
    ok.append(("local view offered first", local is not None and np.allclose(pts3[0], local[0])
               and local[1] <= 3.0 and local[2] >= 4))
    node.navigate(pts3[0], 0.0, "explore")
    ev = [e for e in node.events if e["event"] == "local_view"]
    ok.append(("local view relabelled coverage", node.action_kind == "coverage" and len(ev) == 1))
    node.cancel()
    node.goal, node.pending = None, False
    node.local_streak = 3
    v13.frontier_goals(grid, res, origin, robot, [])
    ok.append(("streak limit lets a frontier through", node.local_choice is None))
    node.local_streak = 0
    rows, cols = np.nonzero(grid == 100)
    box = np.c_[origin[0] + (cols + .5) * res, origin[1] + (rows + .5) * res]
    node.visibility.observe_points(box)
    v13.frontier_goals(grid, res, origin, robot, [])
    ok.append(("seen box -> no local view", node.local_choice is None))
    t = node.timings.get("local_view_planning", [0])
    ok.append((f"local planning time max {max(t):.0f} ms < 1500", max(t) < 1500))

    # --- global camera view after 2 frontier goals (not limited to 3 m) ---
    node.visibility.seen.clear(); node.seen_face.clear()
    node.local_radius = 0.0
    node.started = node.now() - 200.0
    node.frontier_streak = 2
    node.global_every = 2           # off by default; the mechanism itself is still tested
    node.global_min_gain = 8        # only one 1 x 1 m box is visible in this test room
    gpts = v13.frontier_goals(grid, res, origin, robot, [])
    g = node.global_choice
    ok.append((f"global view offered first {None if g is None else (np.round(g[0], 1), round(g[1], 1), g[2])}",
               g is not None and np.allclose(gpts[0], g[0]) and g[2] >= 8))
    node.navigate(gpts[0], 0.0, "explore")
    ev = [e for e in node.events if e["event"] == "global_view"]
    ok.append(("global view relabelled coverage, streak reset", len(ev) == 1 and node.action_kind == "coverage"
               and node.frontier_streak == 0))
    node.cancel()
    node.goal, node.pending = None, False
    node.frontier_streak = 1
    v13.frontier_goals(grid, res, origin, robot, [])
    ok.append(("1 frontier only -> no global view", node.global_choice is None))
    node.started = None
    node.local_radius = 3.0
    node.frontier_streak = 0
    node.global_min_gain, node.global_every = 15, 0

    # --- marker pull: seen marker 6 m east, beyond the mapped free space ---
    grid2 = np.full((400, 400), -1, np.int8)
    grid2[150:250, 150:270] = 0          # free x -2.5..3.5, y -2.5..2.5; marker at (6, 0) in unknown
    node.tracks[42] = dict(confirmed=False, points=[[6.0, 0.0, 0.25], [6.05, 0.0, 0.25]], quality_points=[],
                           normals=[], sizes=[], attempt_count=0, stamps=[node.now()])
    pts4 = v13.frontier_goals(grid2, res, origin, robot, [])
    pull = node.pull_choice
    ok.append((f"marker pull offered first {None if pull is None else np.round(pull[1], 2)}",
               pull is not None and pull[0] == 42 and np.allclose(pts4[0], pull[1]) and pull[1][0] > 2.5))
    node.navigate(pts4[0], 0.0, "explore")
    node.cancel()
    node.goal, node.pending = None, False
    ev = [e for e in node.events if e["event"] == "marker_pull"]
    ok.append(("marker pull event, kind coverage", len(ev) == 1 and node.action_kind == "coverage"))
    v13.frontier_goals(grid2, res, origin, robot, [])
    node.navigate(pts4[0], 0.0, "explore")
    node.cancel()
    node.goal, node.pending = None, False
    v13.frontier_goals(grid2, res, origin, robot, [])
    ok.append(("at most 2 pulls per marker", node.pull_choice is None and node.pulls.count[42] == 2))
    # 20261120_190613: a pull that aborts at once from a blocked spot does not use up the marker.
    node.pulls.count[42] = 1
    node.pulls.dispatched(42, pts4[0])
    ok.append(("instant-abort pull refunded", node.pulls.finished(6, True) == "refunded" and node.pulls.can_pull(42)))
    saved = node.odom_wall
    node.odom_wall = time.monotonic() - 5.0
    ok.append(("robot offline after 2 s without /odom", node._robot_offline()))
    node.odom_wall = saved
    node.tracks.clear()

    # --- room restriction from the 11-06 map (run1 registration) ---
    from prior_room import PriorRoom, cells_to_points, load_map
    room = PriorRoom(Path(__file__).resolve().parent / "prior")
    img, mres, morigin = load_map(Path(__file__).resolve().parent / "wireless/evidence_20261116_run1/map.yaml")
    reg = room.register(cells_to_points(img <= 10, mres, morigin))
    ok.append(("unlocked: everything allowed", node._allowed([[-1.83, 11.81]])[0]))
    node.room, node.room_reg, node.prior_dir = room, reg, "x"
    ok.append(("locked: mirror goal rejected, start allowed",
               node._allowed([[0, 0], [-1.83, 11.81]]).tolist() == [True, False]))
    kept = node._in_room([np.array([0.0, 0.0]), np.array([-1.83, 11.81]), np.array([-7.29, 7.81])])
    ok.append(("coverage/viewpoint filter keeps the 2 room points", len(kept) == 2))
    node.room_reg = None

    # --- camera seen range: 3 m when still, 2 m while turning ---
    ranges = []
    real_obs = v13.Autopilot.observe_depth
    v13.Autopilot.observe_depth = lambda self, msg: ranges.append(self.visibility.max_range)
    node.odom_w, node.odom_wall = 0.05, time.monotonic()
    node.observe_depth(None)
    node.odom_w = 0.25
    node.observe_depth(None)
    v13.Autopilot.observe_depth = real_obs
    ok.append((f"seen range still/turning {ranges}, planner {node.visibility.max_range}",
               ranges == [node.seen_range, 2.0] and node.visibility.max_range == node.seen_range
               and node.seen_range == (4.0 if node.incidence.min_edge_px > 0 else 3.0)))

    # --- blur gating ---
    node.odom_w, node.odom_wall = 0.7, time.monotonic()
    before = node.depth_skipped_blur
    node.observe_depth(None)            # must return before touching the message
    ok.append(("fast turn depth frame skipped", node.depth_skipped_blur == before + 1))

    # --- scan time allowance at 0.3 rad/s ---
    sent = {}

    class _Future:
        def add_done_callback(self, cb):
            pass

    def fake_send(g):
        sent["g"] = g
        return _Future()

    node.spin.send_goal_async = fake_send
    goal = Spin.Goal()
    goal.target_yaw = float(2 * np.pi)
    goal.time_allowance.sec = 25
    node.scan_mode = "continuous"
    node.send(node.spin, goal, "scan")
    ok.append((f"full scan allowance {sent['g'].time_allowance.sec} s >= 38", sent["g"].time_allowance.sec >= 38))

    # --- stepped (stop-and-look) scan ---
    node.scan_mode, node.scan_step, node.scan_dwell = "stepped", 0.9, 0.05
    sent.clear()
    yaws = []
    node.spin.send_goal_async = lambda g: (yaws.append(round(g.target_yaw, 3)), _Future())[1]
    goal = Spin.Goal()
    goal.target_yaw = float(-2 * np.pi)
    node.send(node.spin, goal, "scan")
    passed_on = []
    orig_super_result = v13.Autopilot.result
    v13.Autopilot.result = lambda self, fut: passed_on.append(fut.status)
    for _ in range(10):
        node.result(Done(4))
        if node.step_timer is None:
            break
        node._next_step()
    v13.Autopilot.result = orig_super_result
    ok.append((f"stepped scan: {yaws}", len(yaws) == 7 and all(-0.91 < y < 0 for y in yaws)
               and abs(sum(yaws) + 2 * np.pi) < 1e-3 and passed_on == [4]))
    node.scan_mode = "continuous"

    # --- recovery reverses straight when there is no room to turn ---
    cmds = []
    node._send_recovery = lambda v=0.0, w=0.0: cmds.append((v, w))
    node._pose = lambda: (0.0, 0.0, 1.0)
    node.finished = False
    node.rec = dict(phase="reverse", why="test", t0=node.now(), wps=[(0.3, -0.3), (0.6, -0.6)], i=0,
                    start=(0.0, 0.0), last_xy=(0.0, 0.0), last_yaw=1.0, last_move=node.now(), phase_t=node.now(), sent=False)
    node.guard_radial = 0.2
    node._recovery_tick()
    tight_cmd = cmds[-1]
    node.guard_radial = 0.6
    node._recovery_tick()
    ok.append((f"recovery tight {tight_cmd} -> straight back; roomy {cmds[-1]} -> aligns first",
               tight_cmd == (-0.06, 0.0) and cmds[-1][0] == 0.0 and abs(cmds[-1][1]) > 0))
    # bump recovery with room after reversing ends without the Nav2 retrace; a dead end retraces
    ends = []
    real_end = node._end_recovery
    node._end_recovery = lambda outcome, pose, now: (ends.append(outcome), setattr(node, "rec", None))
    for why in ("bump", "stuck"):
        node._pose = lambda: (-0.3, 0.0, 0.0)
        node.rec = dict(phase="reverse", why=why, t0=node.now(), wps=[(-0.3, 0.0)], i=0, start=(0.0, 0.0),
                        last_xy=(-0.3, 0.0), last_yaw=0.0, last_move=node.now(), phase_t=node.now(), sent=False)
        node.guard_radial = 0.8
        node._recovery_tick()
        ends.append(node.rec["phase"] if node.rec else "ended")
    node._end_recovery = real_end
    ok.append((f"bump backs off only, dead end retraces: {ends}", ends == ["backed_off", "ended", "retrace"]))
    node.rec = None
    del node._pose

    # --- development glass guard: glass/mirror walls only ---
    from std_msgs.msg import String
    here = Path(__file__).resolve().parent
    glass = PriorRoom(here / "prior", inner_margin=0.45, scope="glass")
    node.room, node.room_reg = glass, reg
    ok.append(("glass scope: mirror goal rejected, start allowed",
               node._allowed([[0, 0], [-1.83, 11.81]]).tolist() == [True, False]))
    node._on_prior_room(String(data=json.dumps(dict(locked=True, transform=reg, boundary=[], scope="glass",
                                                    walls=[[1.0, 2.0], [1.05, 2.0]]))))
    ok.append(("glass walls -> virtual obstacle points", len(node.room_ring_pts) == 2))
    node.room = node.room_reg = None
    node.room_ring_pts = []

    # --- practice zone: no goal until locked, then only inside the band ---
    node.room_scope, node.prior_dir = "zone", "x"
    held = node._allowed([[0.5, 0.5], [1, 1], [-3, 0]]).tolist()
    kept = node._in_room([np.array([0.5, 0.0]), np.array([2.0, 0.0])])
    ok.append((f"zone unlocked: only goals within 1 m of the start ({held}), restricting {node._restricting()}, "
               f"filter keeps {len(kept)}",
               held == [True, False, False] and node._restricting() and len(kept) == 1))
    zone = PriorRoom(here / "prior", inner_margin=0.45, scope="zone")
    R, t = np.asarray(reg["R"]), np.asarray(reg["t"])
    h = zone.allowed_img.shape[0]
    rows, cols = np.nonzero(zone.allowed_img)
    inz = np.c_[zone.a_origin[0] + (cols[len(cols) // 2] + .5) * zone.a_res, zone.a_origin[1] + (h - 1 - rows[len(rows) // 2] + .5) * zone.a_res]
    rows, cols = np.nonzero(zone.room_img == 0)
    outz = np.c_[zone.a_origin[0] + (cols[len(cols) // 2] + .5) * zone.a_res, zone.a_origin[1] + (h - 1 - rows[len(rows) // 2] + .5) * zone.a_res]
    live = np.r_[(inz - t) @ R, (outz - t) @ R]                       # studio -> live
    node.room, node.room_reg = zone, reg
    got = node._allowed(live).tolist()
    ok.append((f"zone locked: band point allowed, outside not ({got})", got == [True, False]))
    node.room = node.room_reg = None
    node.room_scope = "glass"

    # --- no progress towards the goal (m-explore progress_timeout) ---
    cancelled = []
    real_cancel = node.cancel
    node.cancel = lambda: cancelled.append(1)
    node.goal, node.pending, node.action_kind = object(), False, "explore"
    node.goal_xy, node.goal_start_xy = (5.0, 0.0), (0.0, 0.0)
    node.prog_best = node.prog_t = None
    node.prog_cancelled = False
    node.blocked.zones.clear()
    t0 = node.now()
    node.action_start, node.action_timeout = t0, 45.0
    node._watch_progress((0.0, 0.0, 0.0), t0)
    node._watch_progress((1.0, 0.0, 0.0), t0 + 10)          # 1 m closer -> progress
    node._watch_progress((1.05, 0.0, 0.0), t0 + 35)         # 25 s since progress -> keep going
    keep_going = not cancelled
    node._watch_progress((1.1, 0.0, 0.0), t0 + 41)          # 31 s -> give up
    ev = [e for e in node.events if e["event"] == "no_progress_cancel"]
    ok.append((f"no progress 30 s -> cancel + zone {node.blocked.zones[-1][2:] if node.blocked.zones else None}",
               keep_going and cancelled == [1] and len(ev) == 1 and node.blocked.zones
               and node.blocked.zones[-1][2] == "no_progress"))
    node.goal = None
    n_zones = len(node.blocked.zones)
    node.action_start = node.now() - 3.0
    node.result(Done(5))
    ok.append(("cancel result adds no second zone", len(node.blocked.zones) == n_zones))
    node.cancel = real_cancel
    node.goal, node.pending = None, False

    # --- idle escape ---
    from retrace import Trail
    recs = []
    real_start = node._start_recovery
    node._start_recovery = lambda why, pose, now: recs.append(why)
    node.blocked.zones[:] = [(1, 1, "timeout", 1.0), (2, 2, "bumped", 2.5), (3, 3, "stuck", 0.8)]   # ints on purpose
    node.idle_escapes, node.last_nav = 0, node.now() - 31
    node._watch_idle((0.0, 0.0, 0.0), node.now())
    first = [z[2] for z in node.blocked.zones]
    node.trail = Trail(0.15)
    for x in (0.0, 0.5, 1.0):
        node.trail.add((x, 0.0))
    node.last_nav = node.now() - 31
    node._watch_idle((1.0, 0.0, 0.0), node.now())
    node.last_nav = node.now() - 31
    node._watch_idle((1.0, 0.0, 0.0), node.now())
    third = [z[2] for z in node.blocked.zones]
    node.last_nav = node.now() - 10
    node._watch_idle((1.0, 0.0, 0.0), node.now())
    ok.append((f"idle escape: relax {first}, retrace {recs}, relax {third}, n={node.idle_escapes}",
               first == ["bumped", "stuck"] and recs == ["idle"] and third == ["bumped"] and node.idle_escapes == 3))
    node._start_recovery = real_start
    node.blocked.zones.clear()

    # --- inspection distance from the real camera_info (camera_framing.py) ---
    from collections import deque
    node.camera_k = np.array([[509.276, 0, 319.799], [0, 509.276, 193.784], [0, 0, 1.0]])
    node.camera_height_px = 360
    real_tf_point = node.tf_point
    node.tf_point = lambda p: np.asarray(p, float)
    views = {}
    for mid, h in ((900, 0.35), (901, 0.64), (902, 0.9325)):
        # 3 observations: framing only (the too-high skip needs >= 5, tested below)
        node.tracks[mid] = dict(points=deque([np.array([2.0, 0.0, h])] * 3), quality_points=deque(), normals=deque(),
                                sizes=deque([0.19] * 3), attempt_count=0)
        views[mid] = node.target_view(node.tracks[mid])[2]
    node.tf_point = real_tf_point
    too_high = [e for e in node.events if e["event"] == "marker_too_high"]
    ok.append((f"framing: wall 0.35 m -> {views[900]:.2f}, desk 0.64 m -> {views[901]:.2f}, 0.93 m -> {views[902]:.2f} "
               f"(too-high events {len(too_high)})",
               abs(views[900] - 1.3) < 0.01 and 1.35 <= views[901] <= 1.45 and views[902] == 1.75
               and len(too_high) == 1 and too_high[0].get("id") == 902))
    # too-high marker: skipped (TransformException -> v13 moves on), wall marker not
    from tf2_ros import TransformException as _TE
    node.tf_point = lambda p: np.asarray(p, float)
    node.tracks[902]["points"] = deque([np.array([2.0, 0.0, 0.9325])] * 5)
    skipped = False
    try:
        node.target_view(node.tracks[902])
    except _TE:
        skipped = True
    node.tracks[900]["points"] = deque([np.array([2.0, 0.0, 0.35])] * 5)
    wall_ok = node.target_view(node.tracks[900]) is not None
    node.tf_point = real_tf_point
    ok.append((f"too-high marker skipped {skipped}, in skip set {902 in node.too_high_skip}, wall marker still viewed {wall_ok}",
               skipped and 902 in node.too_high_skip and wall_ok and 900 not in node.too_high_skip))
    node.too_high_skip.clear()
    for mid in (900, 901, 902):
        node.tracks.pop(mid)

    # --- raised layer: depth-only desk face becomes a camera-planner surface, not a nav obstacle ---
    ys_, zs_ = np.meshgrid(np.arange(-0.5, 0.5, 0.03), np.arange(0.5, 0.8, 0.05))
    face = np.c_[np.full(ys_.size, 1.6), ys_.ravel(), zs_.ravel()]
    node.raised.add(face, camera_xy=(0.0, 0.0))
    node.raised.add(face, camera_xy=(0.0, 0.0))
    rgrid = np.zeros((120, 120), np.int16)                 # free 6 x 6 m map, origin (-3, -3)
    rres, rorigin = 0.05, [-3.0, -3.0, 0.0]
    _, surf = node.visibility.surfaces(rgrid, rres, rorigin, (0.0, 0.0))
    on_face = int(np.sum(np.abs(surf[:, 0] - 1.55) < 0.12)) if len(surf) else 0
    r, c = world_to_cell((1.6, 0.0), rres, rorigin)
    ok.append((f"raised: planner sees {on_face} face surfaces, nav grid cell untouched ({rgrid[r, c]})",
               on_face >= 3 and rgrid[r, c] == 0))
    kept = node._off_raised([np.array([1.65, 0.0]), np.array([0.5, 0.0])])
    ok.append((f"raised: viewpoint against the face dropped, open one kept ({len(kept)})",
               len(kept) == 1 and abs(kept[0][0] - 0.5) < 1e-6))
    node.raised.cells.clear()
    node.raised.hits.clear()
    node.raised.version += 1

    # --- readable views only: a wall seen at a grazing angle is not counted as seen ---
    previous_camera = node.camera_k, node.camera_height_px, node.incidence.fx
    node.camera_k = np.array([[509.276,0,319.799],[0,509.276,193.784],[0,0,1.]])
    node.camera_height_px = 360
    node.incidence.set_fx(node.camera_k[0,0])
    edge_default = node.incidence.min_edge_px
    node.incidence.min_edge_px = 24.0
    wgrid = np.zeros((120, 120), np.int16)                 # wall along y = +1.5 m, x -3..3
    wr, _ = world_to_cell((0.0, 1.5), rres, rorigin)
    wgrid[wr:wr + 2, :] = 100
    node.map_version += 1
    _, wsurf = node.visibility.surfaces(wgrid, rres, rorigin, (0.0, 0.0))
    on_wall = wsurf[np.abs(wsurf[:, 1] - 1.5) < 0.1] if len(wsurf) else wsurf
    span = float(np.max(np.abs(on_wall[:, 0]))) if len(on_wall) else 0.0
    ok.append((f"readable views: wall hits kept only within |x| <= {span:.2f} m of the head-on point "
               f"({len(on_wall)} kept, {node.incidence.dropped} dropped)",
               len(on_wall) >= 5 and span < 2.2 and node.incidence.dropped > 0))
    node.visibility.seen.clear(); node.seen_face.clear()
    node._seen_cam_xy = (0.0, 0.0)
    node.visibility.observe_points(np.array([[0.0, 1.5, 0.4], [2.6, 1.5, 0.4]]))
    seen_keys = set(node.visibility.seen)
    head_key = tuple(np.floor(np.array([0.0, 1.5]) / node.visibility.cell_size).astype(int))
    graze_key = tuple(np.floor(np.array([2.6, 1.5]) / node.visibility.cell_size).astype(int))
    ok.append((f"readable views: depth point head-on marked seen {head_key in seen_keys}, "
               f"2.6 m along the wall not {graze_key not in seen_keys}",
               head_key in seen_keys and graze_key not in seen_keys))
    node.visibility.seen.clear(); node.seen_face.clear()
    node._seen_cam_xy = None
    node.map_version += 1
    node.incidence.min_edge_px = edge_default
    node.camera_k, node.camera_height_px, node.incidence.fx = previous_camera

    # --- scan clearance for goals; an aborted scan moves to a nearby clear spot ---
    cgrid = np.zeros((120, 120), np.int16)                 # 6 x 6 m, origin (-3, -3); wall along y = +1.0
    cr, _ = world_to_cell((0.0, 1.0), rres, rorigin)
    cgrid[cr:cr + 2, :] = 100
    node.map_version += 1
    node.room_ring_pts = [(float(x), -1.0) for x in np.arange(-3.0, 3.0, 0.05)]   # emulated wall y = -1.0
    probe = np.array([[0.0, 0.75], [0.0, 0.0], [0.0, -0.8], [0.0, 0.4]])
    m = node._goal_mask(probe, cgrid, rres, rorigin, 0.45, 0.45).tolist()
    ok.append((f"scan clearance: 0.25 m from the wall and 0.2 m from the emulated wall excluded ({m})",
               m == [False, True, False, True]))
    m = node._goal_mask(probe, cgrid, rres, rorigin, 0.0, 0.45).tolist()
    fieldr = node.view_rules == "field"
    ok.append((f"map clearance 0 (v13 setting): wall clearance off, emulated wall still 0.45 m ({m}); "
               f"rules {node.view_rules}: map clearance {node.scan_clearance}, prefilter {node.goal_prefilter}",
               m == [True, True, False, True] and node.scan_clearance == (0.45 if fieldr else 0.0)
               and node.goal_prefilter == ("all" if fieldr else "restricted")))
    clear_default = node.scan_clearance
    node.scan_clearance = 0.45
    spot = node._reposition_spot(np.array([0.0, 0.8]), cgrid, rres, rorigin)
    desc = None if spot is None else (np.round(spot[0], 2).tolist(), round(spot[1], 2))
    ok.append((f"aborted scan 0.2 m from the wall -> clear spot {desc}",
               spot is not None and spot[1] >= 0.45 and 0.25 <= float(np.linalg.norm(spot[0] - [0.0, 0.8])) <= 1.3))
    node.goal_prefilter = "all"
    vg = node.visibility.goals(cgrid, rres, rorigin, np.array([0.0, 0.0]), [])
    cl = node._clearance_at(np.asarray(vg, float).reshape(-1, 2), cgrid, rres, rorigin) if len(vg) else np.zeros(0)
    ok.append((f"viewpoint goals keep >= 0.45 m ({len(vg)} goals, min {round(float(cl.min()), 2) if len(cl) else None})",
               len(vg) == 0 or float(cl.min()) >= 0.45))
    cg = v13.coverage_goals(cgrid, rres, rorigin, np.array([0.0, 0.0]), [np.array([0.0, 0.0])], [])
    cl = node._clearance_at(np.asarray(cg, float).reshape(-1, 2), cgrid, rres, rorigin) if len(cg) else np.zeros(0)
    ok.append((f"coverage goals keep >= 0.45 m ({len(cg)} goals, min {round(float(cl.min()), 2) if len(cl) else None})",
               len(cg) > 0 and float(cl.min()) >= 0.45))
    node.goal_prefilter = "restricted"
    ref = coverage_v13(cgrid, rres, rorigin, np.array([0.0, 0.0]), [np.array([0.0, 0.0])], [])
    cg = v13.coverage_goals(cgrid, rres, rorigin, np.array([0.0, 0.0]), [np.array([0.0, 0.0])], [])
    ok.append((f"no restriction active: coverage goals are v13's ({len(cg)} vs {len(ref)})",
               not node._restricting() and len(cg) == len(ref) and all(np.allclose(a, b) for a, b in zip(cg, ref))))
    node.room_ring_pts = []
    node.map_version += 1
    node.scan_clearance = clear_default
    node.goal_prefilter = "all"

    # --- cells no completed scan could show are dropped after two strikes ---
    ok.append((f"rules {node.view_rules}: seen rule {node.incidence.min_edge_px:g} px, strike limit {node.strike_limit}",
               (node.incidence.min_edge_px, node.strike_limit) == ((24.0, 2) if fieldr else (0.0, 0))))
    node.visibility.seen.clear(); node.seen_face.clear()
    node.view_strikes.clear()
    node.view_exhausted.clear()
    node.map_version += 1
    _, s0 = node.visibility.surfaces(wgrid, rres, rorigin, np.array([0.0, 0.0]))
    n0 = int(node.visibility.novel_mask(s0).sum()) if len(s0) else 0
    node._strike_at = np.array([0.0, 0.0])
    node._evaluate_strikes((wgrid, rres, rorigin))
    n1 = int(node.visibility.novel_mask(s0).sum())
    node._strike_at = np.array([0.0, 0.0])
    node._evaluate_strikes((wgrid, rres, rorigin))
    n2 = int(node.visibility.novel_mask(s0).sum())
    ok.append((f"undeliverable cells ({node.view_rules}): novel {n0} -> {n1} after 1 strike -> {n2} after 2 "
               f"({len(node.view_exhausted)} exhausted)", n0 > 0 and n1 == n0 and n2 == (0 if fieldr else n0)))
    node.view_strikes.clear()
    node.view_exhausted.clear()
    node.map_version += 1

    # --- scan turn planning uses the real camera half-FOV ---
    from osp_tb4.core import VisibilityPlanner
    k_before, w_before = node.camera_k, node.camera_width_px
    node.camera_k, node.camera_width_px = None, None
    fov_none = math.degrees(node.scan_half_fov())
    node.camera_k = np.array([[509.276, 0.0, 319.799], [0.0, 509.276, 193.784], [0.0, 0.0, 1.0]])
    node.camera_width_px = 640
    fov_real = math.degrees(node.scan_half_fov())
    a_new, _ = node.visibility.scan_angle(wgrid, rres, rorigin, np.array([0.0, 0.0]), 0.0)
    a_v13, _ = VisibilityPlanner.scan_angle(node.visibility, wgrid, rres, rorigin, np.array([0.0, 0.0]), 0.0)
    ok.append((f"scan half-FOV {fov_none:.1f} deg without camera_info, {fov_real:.1f} deg from it; "
               f"turn {math.degrees(a_new):.0f} vs v13 {math.degrees(a_v13):.0f} deg",
               abs(fov_none - 38.0) < 0.1 and ((27.5 < fov_real < 28.5 and abs(a_new) > abs(a_v13)) if fieldr
                                                 else (abs(fov_real - 38.0) < 0.1 and abs(a_new - a_v13) < 1e-9))))
    node.camera_k, node.camera_width_px = k_before, w_before
    node.map_version += 1

    # --- vertical framing: a raised point counts as seen only from where a marker there fits the image ---
    node.camera_k = np.array([[509.276, 0.0, 319.799], [0.0, 509.276, 193.784], [0.0, 0.0, 1.0]])
    node.camera_height_px = 360
    node.seen_min_param = seen_min_default
    dmin = node.seen_min_distance()
    ok.append((f"rules {node.view_rules}: surfaces count as seen from >= {dmin:.2f} m (markers 0.15-0.77 m fully framed)",
               (1.65 < dmin < 1.78) if fieldr else dmin == 0.0))
    if fieldr:
        edge_before = node.incidence.min_edge_px
        node.visibility.seen.clear(); node.seen_face.clear()
        node.map_version += 1
        node._seen_cam_xy = (0.0, 0.0)
        node.visibility.observe_points(np.array([[0.0, 1.13, 0.20], [0.0, 1.9, 0.20]]))
        keys = set(node.visibility.seen)
        close_k = tuple(np.floor(np.array([0.0, 1.13]) / node.visibility.cell_size).astype(int))
        far_k = tuple(np.floor(np.array([0.0, 1.9]) / node.visibility.cell_size).astype(int))
        ok.append((f"low point 1.13 m ahead not marked seen ({close_k not in keys}), 1.9 m marked ({far_k in keys})",
                   close_k not in keys and far_k in keys))
        node.visibility.seen.clear(); node.seen_face.clear()
        node._seen_cam_xy = None
        _, sp_ = node.visibility.surfaces(wgrid, rres, rorigin, np.array([0.0, 0.5]))      # wall 1.0 m away
        _, sf_ = node.visibility.surfaces(wgrid, rres, rorigin, np.array([0.0, -0.5]))     # wall 2.0 m away
        head_far = int((np.abs(sf_[:, 0]) < 0.2).sum()) if len(sf_) else 0
        head_near = int((np.abs(sp_[:, 0]) < 0.2).sum()) if len(sp_) else 0
        ok.append((f"planner promises the wall point ahead from 2.0 m ({head_far} pts) but not from 1.0 m ({head_near} pts)",
                   head_far > 0 and head_near == 0))
        # face-aware seen (off by default, `seen_face_bins` 8 to enable): a point seen from one side
        # stays novel from the opposite side and 90 deg off
        ok.append((f"face-aware seen off by default (seen_face_bins {node.face_bins})", node.face_bins == 0))
        faces_before = node.face_bins
        node.face_bins = 8
        node._install_face_seen()
        node.seen_face.clear()
        far_pt = np.array([[60.0, 60.0]])           # outside the grid: no wall normal, viewing direction
        node._face_observe(far_pt, (60.0, 58.0))   # seen from the south
        back = bool(node._face_novel(far_pt, (60.0, 62.0))[0])
        side = bool(node._face_novel(far_pt, (62.0, 60.0))[0])
        same = bool(node._face_novel(far_pt, (60.6, 58.2))[0])
        nb = bool(node._face_novel(far_pt + [[0.15, 0.0]], (60.15, 58.0))[0])
        ok.append((f"face-aware seen ({node.face_bins} sectors): novel from back {back}, side {side}, "
                   f"same side {same}, neighbour cell same side {nb}", back and side and not same and not nb))
        _, wp = node.visibility.surfaces(wgrid, rres, rorigin, np.array([0.0, -0.5]))
        node._face_observe(wp, (0.0, -0.5))
        _, wp2 = node.visibility.surfaces(wgrid, rres, rorigin, np.array([0.3, -0.6]))
        left = int(node.visibility.novel_mask(wp2).sum()) if len(wp2) else 0
        ok.append((f"wall seen head-on stays seen from 17 deg off ({left} of {len(wp2)} wall pts novel)",
                   len(wp2) > 0 and left <= max(2, len(wp2) // 5)))
        node.seen_face.clear()
        node.face_bins = faces_before
        node.incidence.min_edge_px = edge_before
        node.map_version += 1
    ok.append((f"rules {node.view_rules}: still frames count to {node.seen_range} m, planner range {node.visibility.max_range} m",
               node.seen_range == (4.0 if fieldr else 3.0) and node.visibility.max_range == node.seen_range))
    node.camera_k, node.camera_width_px = k_before, w_before

    # --- goals aborting at once next to a bump wall: trim the virtual points around the robot only ---
    bumps_before = node.bumps
    walls_before = [dict(w) for w in node.bump_walls.walls] if node.bump_walls else []
    node.bumps = [[(0.0, 0.25), (0.5, 0.25), (2.0, 0.25)]]
    if node.bump_walls:
        node.bump_walls.walls = [dict(p0=np.array([-3.0, 0.3]), p1=np.array([3.0, 0.3]), u=np.array([1.0, 0.0]),
                                      n=np.array([0.0, 1.0]), length=6.0, members=2,
                                      pts=[np.array([x, 0.3]) for x in np.arange(-3.0, 3.01, 0.5)])]
    room_before, node.room_ring_pts = node.room_ring_pts, [(0.0, -0.2)]
    r1 = node._trim_virtual_near_robot((0.0, 0.0, 0.0))
    left = [p for seg in node.bumps for p in seg] + (node.bump_walls.points() if node.bump_walls else [])
    near_left = min(math.hypot(p[0], p[1]) for p in left)
    r2 = node._trim_virtual_near_robot((0.0, 0.0, 0.0))
    ok.append((f"virtual trim: removed {r1} bump points near the robot, nearest left {near_left:.2f} m, "
               f"second call {r2}, emulated wall kept {node.room_ring_pts == [(0.0, -0.2)]}",
               r1 >= 2 and near_left >= 0.45 and r2 == 0 and node.room_ring_pts == [(0.0, -0.2)]))
    node.bumps, node.room_ring_pts = bumps_before, room_before
    if node.bump_walls:
        node.bump_walls.walls = walls_before
    node.map_version += 1

    # --- goal requests without a response (Nav2 reset), rejected goals, Nav2 outage ---
    from rclpy.task import Future as _Future

    class _Handle:
        def __init__(self, accepted):
            self.accepted, self.cancelled = accepted, False

        def cancel_goal_async(self):
            self.cancelled = True

    keep = (node.pending, node.goal, node.action_kind, node.goal_xy, list(node.visited), node.observe_until)
    node.goal, node.action_kind, node.goal_xy = None, "explore", (11.0, 12.0)
    node.visited.append(np.array([11.0, 12.0]))
    f1 = _Future()
    node._req_future, node._req_wall, node._req_kind, node.pending = f1, time.monotonic() - 10.0, "explore", True
    lost = node._check_goal_request()
    late = _Handle(True)
    f1.set_result(late)
    node.accepted(f1)
    undone = not any(np.allclose(np.asarray(v)[:2], [11.0, 12.0]) for v in node.visited)
    ok.append((f"lost goal response dropped {lost}, pending {node.pending}, visited undone {undone}, "
               f"late acceptance cancelled {late.cancelled}", lost and not node.pending and undone and late.cancelled))
    fresh = _Future()
    node._req_future, node._req_wall, node.pending = fresh, time.monotonic(), True
    ok.append(("goal request waiting < timeout is kept", not node._check_goal_request() and node.pending))
    node._req_future, node.pending = None, False
    rej_before = node.goals_rejected
    node.action_kind, node.goal_xy = "coverage", (13.0, 14.0)
    node.visited.append(np.array([13.0, 14.0]))
    f2 = _Future()
    node._req_future, node.pending = f2, True
    f2.set_result(_Handle(False))
    node.accepted(f2)
    undone2 = not any(np.allclose(np.asarray(v)[:2], [13.0, 14.0]) for v in node.visited)
    ok.append((f"rejected goal: visited undone {undone2}, back-off {node.observe_until - node.now():.2f} s, "
               f"counted {node.goals_rejected - rej_before}",
               undone2 and node.observe_until - node.now() > 0.8 and node.goals_rejected == rej_before + 1))
    node.goal, node.pending = None, False
    o_before = node.nav_outages
    d1, d2 = node._nav_unavailable(), node._nav_unavailable()
    ok.append((f"no NavigateToPose server: planning waits ({d1}, {d2}), one outage logged "
               f"({node.nav_outages - o_before})", d1 and d2 and node.nav_outages == o_before + 1))
    node.nav_down_since = None
    (node.pending, node.goal, node.action_kind, node.goal_xy, _vis, node.observe_until) = keep
    node.visited.clear()
    node.visited.extend(_vis)

    # --- an aborted scan saves the local costmap around the robot ---
    from nav_msgs.msg import OccupancyGrid
    cm = OccupancyGrid()
    cm.header.frame_id = "map"
    cm.info.resolution, cm.info.width, cm.info.height = 0.05, 60, 60
    cm.info.origin.position.x, cm.info.origin.position.y = -1.5, -1.5
    cdata = np.zeros((60, 60), np.int8)
    cdata[25:35, 36] = 100                                  # obstacle 0.3 m ahead (+x)
    cm.data = cdata.ravel().tolist()
    node.local_costmap = cm
    rec = node._save_scan_abort(pose=(0.0, 0.0, 0.0))
    ok.append((f"scan abort snapshot: nearest costmap obstacle {rec.get('costmap_min_m')} m at "
               f"{rec.get('costmap_bearing_deg')} deg, file {rec.get('file')}",
               rec.get("costmap_min_m") is not None and 0.25 <= rec["costmap_min_m"] <= 0.35
               and abs(rec.get("costmap_bearing_deg", 99)) <= 10 and (node.out / str(rec.get("file"))).exists()))
    node.local_costmap = None

    # --- marker approach viewpoints ignore blocked zones, but not walls ---
    real_v13_approach = v13.Autopilot.approach
    v13.Autopilot.approach = lambda self, *a, **k: np.array([2.0, 0.0])
    node.blocked.zones[:] = [(2.2, 0.0, "bumped", 1.5)]
    in_zone = node.approach(None, None, None, None, None)
    node.bump_walls.walls.clear()
    node.bump_walls.hits.clear()
    node.bump_walls.add((1.0, -1.0), 0.0)
    node.bump_walls.add((1.0, 1.0), 0.0)             # wall line x = 1.0 between robot (x < 1) and viewpoint
    behind_wall = node.approach(None, None, None, None, None)
    v13.Autopilot.approach = real_v13_approach
    ok.append((f"approach: in a bump zone kept {in_zone}, behind a bump wall rejected {behind_wall}",
               in_zone is not None and behind_wall is None))
    node.bump_walls.walls.clear()
    node.bump_walls.hits.clear()
    node.blocked.zones.clear()

    # --- goals aborted at once without moving: back off, no zones ---
    starts = []
    node._start_recovery = lambda why, pose, now: starts.append(why)
    node._pose = lambda: (0.0, 0.0, 0.0)
    node.goal_start_xy, node.goal_xy, node.rec = (0.0, 0.0), (3.0, 0.0), None
    node.instant_aborts, node.unblocks, node.prog_cancelled = 0, 0, False
    for _ in range(2):
        node.action_kind, node.action_start, node.action_timeout = "explore", node.now() - 1.0, 45.0
        node.result(Done(6))
    zones_after = len(node.blocked.zones)
    node.trail = Trail(0.15)
    node._watch_dead_end()
    ok.append((f"2 instant aborts -> no zones ({zones_after}), start_blocked recovery {starts}",
               zones_after == 0 and starts == ["start_blocked"] and node.instant_aborts == 0))
    node._start_recovery = real_start
    del node._pose

    # --- bump walls through the hazard callback ---
    try:
        from irobot_create_msgs.msg import HazardDetection, HazardDetectionVector
    except ImportError:
        HazardDetectionVector = None
    if HazardDetectionVector is None:
        ok.append(("bump wall via /hazard_detection (irobot_create_msgs missing: SKIPPED)", True))
    else:
        node._start_recovery = lambda *a: None
        node.started, node.finished, node.virtual, node.goal_xy = node.now(), False, True, None
        node.guard_state_raw = json.dumps({"front": 5.0})
        msg = HazardDetectionVector()
        d = HazardDetection()
        d.type = 1
        msg.detections = [d]
        for y in (1.0, 2.2):
            node._pose = lambda y=y: (1.0, y, math.pi)
            node.last_bump = -100.0
            node._on_hazard(msg)
        walls = [e for e in node.events if e["event"] == "bump_wall"]
        ok.append((f"two mirror bumps -> wall {walls[-1]['p0'] if walls else None}..{walls[-1]['p1'] if walls else None}",
                   len(walls) == 1 and node._allowed([[0.0, 1.6], [1.5, 1.6]]).tolist() == [False, True]))
        node._publish_virtual()
        node._start_recovery = real_start
        del node._pose

    node.scan_policy, node.sweep_initial = 'sector', False
    node._pose = lambda: (0.,0.,0.)
    node._novel = lambda grid,xy: np.array([])
    node.grid_info = lambda: None
    node.need_scan = True
    node.send(node.spin, None, 'scan')
    ok.append(('sector: no novel rays skips spin and publishes skip', not node.need_scan and node.plan['scan_skipped']))
    node._novel = lambda grid,xy: np.array([1.,-2.])
    sent=[]
    node._sector_turn = sent.append
    node.send(node.spin, None, 'scan')
    ok.append(('sector: disjoint views queue useful stills', len(sent)==1 and len(node.sweep_queue)==1 and len(node.plan['scan_sectors'])==2))
    ok.extend(furniture_end_smoke(node))
    ok.extend(perimeter_smoke(node))
    for name, cond in ok:
        print(("PASS " if cond else "FAIL ") + name)
    node.destroy_node()
    rclpy.try_shutdown()
    return 0 if all(c for _, c in ok) else 1


if __name__ == "__main__":
    sys.exit(main())
