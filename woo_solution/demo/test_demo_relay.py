"""demo_relay.py: forwards Nav2/recovery commands, stops only on estop, never waits for the glass wall,
and reports LiDAR clearance (radial/front) for the autopilot without blocking on it.

Runs the relay in an isolated ROS domain on localhost so nothing reaches a real robot.
"""
import os
import subprocess
import sys
import time
import json
import math
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.update(ROS_DOMAIN_ID="97", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
for k in ("ROS_STATIC_PEERS", "FASTRTPS_DEFAULT_PROFILES_FILE"):
    os.environ.pop(k, None)

from types import SimpleNamespace  # noqa: E402
from unittest.mock import Mock  # noqa: E402

import rclpy  # noqa: E402
from geometry_msgs.msg import TwistStamped  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402

from demo_relay import Relay, scan_clearance, scan_rear_clearance  # noqa: E402


class ClearanceTest(unittest.TestCase):
    def test_radial_and_front(self):
        # Returns at 0 deg (1.0 m ahead), 90 deg (0.4 m left), 180 deg (0.25 m behind); one invalid range.
        inc = math.pi / 2
        front, radial = scan_clearance([1.0, 0.4, 0.25, float("inf")], 0.0, inc, 0.1, 12.0)
        self.assertAlmostEqual(front, 1.0)
        self.assertAlmostEqual(radial, 0.25)

    def test_sensor_offset_and_yaw(self):
        # Scan frame 0.1 m behind base_link, turned 180 deg: its 0-deg return 0.5 m away is 0.6 m behind base.
        front, radial = scan_clearance([0.5], 0.0, 0.1, 0.1, 12.0, tx=-0.1, yaw=math.pi)
        self.assertTrue(math.isinf(front))
        self.assertAlmostEqual(radial, 0.6)

    def test_nothing_valid(self):
        self.assertEqual(scan_clearance([float("nan"), 0.01], 0.0, 0.1, 0.1, 12.0), (math.inf, math.inf))

    def test_rear_clearance_band_and_offset(self):
        # Returns at 0 deg (0.20 m ahead -> ignored), 90 deg (0.40 m left -> outside +-0.22 m),
        # 180 deg (0.24 m behind -> matched), and offset-rotated 0 deg (0.50 m -> 0.60 m behind).
        inc = math.pi / 2
        self.assertAlmostEqual(scan_rear_clearance([0.20, 0.40, 0.24, 0.50], 0.0, inc, 0.1, 12.0), 0.24)
        self.assertAlmostEqual(scan_rear_clearance([0.5], 0.0, 0.1, 0.1, 12.0, tx=-0.1, yaw=math.pi), 0.6)
        self.assertTrue(math.isinf(scan_rear_clearance([0.3, float("nan"), 0.01], 0.0, inc, 0.1, 12.0)))

    def test_forward_tight_front_triggers_fast_guard_state_publish(self):
        r = Relay.__new__(Relay)
        r.tf = SimpleNamespace(
            lookup_transform=lambda target, src, t: SimpleNamespace(
                transform=SimpleNamespace(
                    translation=SimpleNamespace(x=0.0, y=0.0),
                    rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )
        )
        r.reverse_scan_guard = False
        r.recovery_swept_handoff = False
        r.clearance = (None, None, None, -math.inf)
        r._last_state_pub = -math.inf
        r.publish_state = Mock()

        def scan(front_m):
            return SimpleNamespace(
                header=SimpleNamespace(frame_id="laser"),
                angle_min=0.0,
                angle_increment=math.pi / 2,
                range_min=0.05,
                range_max=12.0,
                ranges=[front_m, 1.0, 1.0, 1.0],
            )

        # Forward command with tight front (< 0.35 m) publishes guard state at once, throttled at 0.1 s.
        r.command = [0.06, 0.0]
        r.on_scan(scan(0.28))
        r.publish_state.assert_called_once()
        r._last_state_pub = time.monotonic()
        r.on_scan(scan(0.28))
        r.publish_state.assert_called_once()

        # Clear front (>= 0.35 m) does not trigger immediate publish even past throttle window.
        r._last_state_pub = time.monotonic() - 1.0
        r.on_scan(scan(0.40))
        r.publish_state.assert_called_once()


class RelayTest(unittest.TestCase):
    def run_relay(self, run_dir=None):
        args = [sys.executable, str(HERE / "demo_relay.py")]
        if run_dir:
            args += ["--ros-args", "-p", f"run_dir:={run_dir}"]
        self.proc = subprocess.Popen(args, env=dict(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.stop_relay)
        rclpy.init()
        self.addCleanup(rclpy.try_shutdown)
        self.node = rclpy.create_node("relay_test")
        # The node must not outlive the test: its latched /demo/estop sample would reach the next relay.
        self.addCleanup(self.node.destroy_node)
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.nav = self.node.create_publisher(TwistStamped, "/demo/nav_cmd", 10)
        self.estop = self.node.create_publisher(Bool, "/demo/estop", latch)
        self.wall = self.node.create_publisher(Bool, "/demo/scan_wall_active", qos_profile_sensor_data)
        self.out = []
        self.node.create_subscription(TwistStamped, "/cmd_vel", lambda m: self.out.append(m.twist.linear.x), 10)
        # Wait until the relay has matched its inputs and output. A fixed 3 s is not enough everywhere: the
        # second relay started from one test process was discovered after 3.7 s on one server, so an estop
        # published at 3.0 s reached it after the first forwarded command.
        end = time.monotonic() + 20.0
        while time.monotonic() < end and not (self.node.count_subscribers("/demo/nav_cmd")
                                               and self.node.count_subscribers("/demo/estop")
                                               and self.node.count_publishers("/cmd_vel")):
            rclpy.spin_once(self.node, timeout_sec=0.05)
        self.spin(0.5)  # matched endpoints settle

    def stop_relay(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)

    def spin(self, seconds, every=None):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if every:
                every()
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def send(self, v=0.2):
        m = TwistStamped()
        m.twist.linear.x = v
        self.nav.publish(m)

    def test_forwards_nav2_without_safety_checks(self):
        self.run_relay()
        self.spin(1.0, self.send)
        self.assertIn(0.2, self.out)

    def test_estop_stops_and_release_resumes(self):
        self.run_relay()
        self.estop.publish(Bool(data=True))
        self.spin(0.5)
        self.out.clear()
        self.spin(1.0, self.send)
        self.assertNotIn(0.2, self.out)
        self.estop.publish(Bool(data=False))
        self.spin(0.5)
        self.spin(1.0, self.send)
        self.assertIn(0.2, self.out)

    def test_estop_changes_are_logged_once(self):
        with tempfile.TemporaryDirectory() as run:
            self.run_relay(run)
            self.spin(1.0, self.send)
            for value in (True, True, False):
                self.estop.publish(Bool(data=value))
                self.spin(0.5)
            rows = [json.loads(l) for l in (Path(run) / "operator_events.jsonl").read_text().splitlines()]
            self.assertEqual([r["event"] for r in rows], ["estop", "estop_release"])
            self.assertEqual(rows[0]["source"], "relay")
            self.assertEqual(rows[0]["command_before"], [0.2, 0.0])
            self.assertLess(rows[0]["time"], rows[1]["time"])

    def test_clearance_is_reported_not_blocking(self):
        # Without /scan (or scan->base_link TF) radial is null and commands still pass.
        states = []
        self.run_relay()
        self.node.create_subscription(String, "/demo/guard_state", lambda m: states.append(json.loads(m.data)), 10)
        self.spin(1.5, self.send)
        self.assertIn(0.2, self.out)
        self.assertTrue(states)
        self.assertIn("radial", states[-1])
        self.assertIsNone(states[-1]["radial"])
        self.assertIn("rear", states[-1])
        self.assertIsNone(states[-1]["rear"])

    def test_does_not_wait_for_the_glass_wall(self):
        # Practice mode starts at once; the wall only applies once the registration locks.
        self.run_relay()
        self.spin(1.0, self.send)
        self.assertIn(0.2, self.out)


if __name__ == "__main__":
    unittest.main()
