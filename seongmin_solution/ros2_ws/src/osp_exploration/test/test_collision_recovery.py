"""Regression tests for woo_solution-ported collision detection, virtual obstacles, and recovery."""
from concurrent.futures import Future
import json
import math
import time
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from std_msgs.msg import Header, String
from std_srvs.srv import SetBool
from osp_exploration.collision_recovery import (
    BUMPER_OFFSET_M,
    HAZARD_BACKUP_LIMIT,
    HAZARD_BUMP,
    HAZARD_STALL,
    BlockedZones,
    BreadcrumbTrail,
    BumpWalls,
    BumperEscape,
    StuckMonitor,
    contact_bearing,
    parse_hazards,
    reverse_command,
    scan_clearance,
)
from osp_exploration.explorer import Explorer
from osp_exploration.velocity_gate import VelocityGate


def _det(dtype, frame_id='bump_front_center'):
    return SimpleNamespace(type=dtype, header=SimpleNamespace(frame_id=frame_id))


def test_contact_bearing_parse_hazards_and_scan_clearance():
    assert math.isclose(contact_bearing([_det(HAZARD_BUMP, 'bump_front_center')]), 0.0, abs_tol=1e-6)
    assert math.isclose(contact_bearing([_det(HAZARD_BUMP, 'bump_left')]), math.radians(60.0), abs_tol=1e-6)
    # Front-left (+30) + front-right (-30) averages to 0 deg.
    both = [_det(HAZARD_BUMP, 'bump_front_left'), _det(HAZARD_BUMP, 'bump_front_right')]
    assert math.isclose(contact_bearing(both), 0.0, abs_tol=1e-6)

    parsed = parse_hazards([_det(HAZARD_BUMP, 'bump_right'), _det(HAZARD_BACKUP_LIMIT, '')])
    assert parsed['bump_sectors'] == frozenset({'bump_right'})
    assert parsed['backup_limited'] is True
    assert parsed['stall'] is False

    # Scan with clear front (2.5m) and rear obstacle at 0.22m.
    n = 360
    angles = np.linspace(-math.pi, math.pi, n, endpoint=False)
    ranges = np.full(n, 2.5, dtype=np.float32)
    rear_idx = np.flatnonzero(np.abs(np.abs(angles) - math.pi) < 0.05)
    ranges[rear_idx] = 0.22
    front, radial, rear = scan_clearance(ranges, -math.pi, 2.0 * math.pi / n, 0.12, 12.0)
    assert front > 2.0
    assert math.isclose(radial, 0.22, abs_tol=0.02)
    assert math.isclose(rear, 0.22, abs_tol=0.02)


def test_bumper_escape_exclusion_escalation_and_path_conflict():
    esc = BumperEscape()
    esc.update((0.0, 0.0))
    assert esc.record((0.22, 0.0)) == 0.30
    assert not esc.backed_clear()
    # Goal directly forward through contact disk is forbidden; goal behind is allowed.
    ok = esc.allowed([(1.0, 0.0), (-0.8, 0.0)])
    assert not ok[0] and ok[1]
    # Second hit near first escalates exclusion radius to 0.40 m.
    assert esc.record((0.25, 0.05)) == 0.40
    # Path cutting forward into the contact triggers conflict.
    assert esc.path_conflict([(0.0, 0.0), (0.3, 0.0), (0.8, 0.0)])
    assert not esc.path_conflict([(0.0, 0.0), (-0.3, 0.0), (-0.8, 0.0)])
    # Backing off >= 0.40 + 0.12 m clears the contact.
    esc.update((-0.35, 0.0))
    assert esc.backed_clear()


def test_blocked_zones_and_bump_walls_prevent_reentry():
    bz = BlockedZones(radius=2.0, timeout_radius=1.0, trail_margin=0.3, min_radius=0.4)
    trail = [(0.0, 0.0), (0.5, 0.0), (1.0, 0.0)]
    r = bz.add((2.0, 0.0), 'bumped', 'frontier', trail=trail)
    # Distance to nearest trail point (1.0, 0.0) is 1.0 -> clipped to 0.70m.
    assert r is not None and math.isclose(r, 0.70, abs_tol=1e-6)
    assert bz.blocks((2.0, 0.0))
    assert not bz.blocks((1.0, 0.0))  # Never closes off driven breadcrumbs.

    # Two free-LiDAR bumps along a low desk edge at x=2.0 form a BumpWall.
    bw = BumpWalls()
    assert bw.add((2.0, 0.0), 0.0, trail=trail) is None
    wall = bw.add((2.0, 1.0), 0.0, trail=trail)
    assert wall is not None and wall['length'] >= 1.0
    beyond = bw.beyond([(2.5, 0.5), (1.0, 0.5)])
    assert beyond[0] and not beyond[1]


def test_breadcrumb_trail_reverse_command_and_stuck_monitor():
    trail = BreadcrumbTrail(spacing=0.15)
    for k in range(10):
        trail.add((k * 0.20, 0.0))
    assert trail.length() >= 1.7
    back = trail.back((1.8, 0.0), 0.6)
    assert back and back[-1][0] < 1.3
    v, w = reverse_command((1.8, 0.0, 0.0), (1.2, 0.0), v_max=0.08)
    assert v < -0.05 and abs(w) < 1e-6

    sm = StuckMonitor(progress_m=0.30, fail_limit=2, no_progress_sec=20.0)
    sm.update((0.0, 0.0), 0.0)
    sm.failed()
    assert sm.stuck(5.0, 0.0) is None
    sm.failed()
    assert sm.stuck(6.0, 0.0) == 'repeated_failures'
    sm.reset((0.0, 0.0), 10.0)
    assert sm.stuck(31.0, 10.0) == 'no_progress'


def test_velocity_gate_prioritizes_recovery_over_nav2_and_capture_hold(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '69')
    rclpy.init()
    gate = VelocityGate()
    gate.pub = Mock()
    try:
        gate.on_state(String(data=json.dumps({'state': 'RUNNING', 'run_id': 'r1'})))
        gate.on_inspection(String(data=json.dumps({'run_id': 'r1', 'stage': 'capture'})))
        nav_cmd = Twist()
        nav_cmd.linear.x = 0.25
        gate.on_cmd(nav_cmd)
        gate.tick()
        # Capture hold suppresses normal Nav2 velocity.
        assert gate.pub.publish.call_args.args[0].linear.x == 0.0

        rec_cmd = Twist()
        rec_cmd.linear.x = -0.08
        gate.on_recovery_cmd(rec_cmd)
        gate.tick()
        # Recovery command overrides both Nav2 and capture hold.
        assert math.isclose(gate.pub.publish.call_args.args[0].linear.x, -0.08)

        # Emergency stop still cuts recovery command immediately.
        gate.emergency_stop(SetBool.Request(data=True), SetBool.Response())
        gate.on_recovery_cmd(rec_cmd)
        gate.tick()
        assert gate.pub.publish.call_args.args[0].linear.x == 0.0
    finally:
        gate.destroy_node()
        rclpy.shutdown()


def test_explorer_bumper_collision_cancels_marks_virtual_backs_off_and_blocks_reentry(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID', '76')
    rclpy.init()
    node = Explorer()
    try:
        node.running = True
        node.run_id = 'bump_test'
        t_now = [10.0]
        node.now = lambda: t_now[0]
        node.virtual_pub = Mock()
        node.recovery_cmd_pub = Mock()
        node.nav = Mock()
        node.nav.server_is_ready.return_value = True
        node.spin = Mock()
        node.spin.server_is_ready.return_value = True

        # Robot drove forward from (0, 0) to (1.0, 0) toward a desk overhang goal at (2.0, 0).
        for x in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
            node.trail.add((x, 0.0))
        robot_x = [1.0]

        def fake_tf(_target, _source, _time):
            tf = TransformStamped()
            tf.transform.translation.x = robot_x[0]
            tf.transform.translation.y = 0.0
            tf.transform.rotation.w = 1.0
            return tf

        node.tf = Mock()
        node.tf.lookup_transform.side_effect = fake_tf
        node.scan_clearances = (2.5, 0.8, 2.5, time.monotonic())  # Open front under desk overhang!
        node.goal_handle = Mock()
        node.kind = 'navigate'
        node.active_goal = {'x': 2.0, 'y': 0.0, 'yaw': 0.0, 'reason': 'frontier'}

        # 1. Bumper fires on front-left sector!
        msg = SimpleNamespace(
            header=Header(frame_id='base_link'),
            detections=[_det(HAZARD_BUMP, 'bump_front_left')],
        )
        node.on_hazard(msg)
        node.goal_handle.cancel_goal_async.assert_called_once()
        node.virtual_pub.publish.assert_called()
        assert node.rec is not None and node.rec['phase'] == 'reverse'
        assert node.bumper_escape.hits
        # Goal under the desk at (2.0, 0.0) is now forbidden!
        assert not node.is_goal_allowed(2.0, 0.0, (1.0, 0.0))
        assert node.is_goal_allowed(0.2, 0.0, (1.0, 0.0))

        # Old goal finishes cancelling.
        done = Future()
        done.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED, result=SimpleNamespace(error_code=0)))
        node.finished(done)
        assert node.goal_handle is None

        # 2. Recovery tick sends negative linear velocity along breadcrumbs.
        t_now[0] = 10.2
        node._recovery_tick()
        last_twist = node.recovery_cmd_pub.publish.call_args.args[0]
        assert last_twist.linear.x < -0.02

        # 3. Once robot backs off clear of hit point, recovery completes cleanly ('backed_off').
        robot_x[0] = 0.65
        t_now[0] = 13.0
        node._recovery_tick()
        assert node.rec is None
        assert node.recovery_cmd_pub.publish.call_args.args[0].linear.x == 0.0

        # 4. If Create 3 signals BACKUP_LIMIT on a new bump, recovery hands off to retrace/spin.
        robot_x[0] = 0.90
        t_now[0] = 20.0
        node.on_hazard(SimpleNamespace(
            header=Header(frame_id='base_link'),
            detections=[_det(HAZARD_BUMP, 'bump_front_right')],
        ))
        assert node.rec is not None and node.rec['phase'] == 'reverse'
        node.on_hazard(SimpleNamespace(
            header=Header(frame_id='base_link'),
            detections=[_det(HAZARD_BACKUP_LIMIT, '')],
        ))
        t_now[0] = 20.6  # > 0.4s with no movement while backup limited
        node._recovery_tick()
        assert node.rec is not None and node.rec['phase'] == 'retrace'
    finally:
        node.destroy_node()
        rclpy.shutdown()
