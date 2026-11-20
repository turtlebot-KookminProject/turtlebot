"""demo_relay.py: forwards Nav2/recovery commands, stops only on estop, never waits for the glass wall.

Runs the relay in an isolated ROS domain on localhost so nothing reaches a real robot.
"""
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.update(ROS_DOMAIN_ID="97", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST")
for k in ("ROS_STATIC_PEERS", "FASTRTPS_DEFAULT_PROFILES_FILE"):
    os.environ.pop(k, None)

import rclpy  # noqa: E402
from geometry_msgs.msg import TwistStamped  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402


class RelayTest(unittest.TestCase):
    def run_relay(self):
        args = [sys.executable, str(HERE / "demo_relay.py")]
        self.proc = subprocess.Popen(args, env=dict(os.environ), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(self.stop_relay)
        rclpy.init()
        self.addCleanup(rclpy.try_shutdown)
        self.node = rclpy.create_node("relay_test")
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.nav = self.node.create_publisher(TwistStamped, "/demo/nav_cmd", 10)
        self.estop = self.node.create_publisher(Bool, "/demo/estop", latch)
        self.wall = self.node.create_publisher(Bool, "/demo/scan_wall_active", qos_profile_sensor_data)
        self.out = []
        self.node.create_subscription(TwistStamped, "/cmd_vel", lambda m: self.out.append(m.twist.linear.x), 10)
        self.spin(3.0)  # discovery + relay start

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

    def test_does_not_wait_for_the_glass_wall(self):
        # Practice mode starts at once; the wall only applies once the registration locks.
        self.run_relay()
        self.spin(1.0, self.send)
        self.assertIn(0.2, self.out)


if __name__ == "__main__":
    unittest.main()
