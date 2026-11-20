#!/usr/bin/env python3
"""Command relay: Nav2 and the explorer's recovery commands go straight to the robot.

Replaces demo_guard.py and the Nav2 collision monitor (removed 2026-11-20 at the operator's request: on the
360p wired run Nav2 commands never reached the guard and the robot stayed in place). No safety-value checks
(clearance, battery, stale sensors, speed) block motion here, and practice mode no longer waits for the
mirror/glass wall: the robot starts at once, glass_scan_wall.py adds the wall to the costmap scan as soon as
the studio-map registration locks during exploration, and if it never locks the run simply goes on without it
(2026-11-20: waiting for the lock left the robot standing still, the start pose saw too little of the room).

The only stop here is the operator's /demo/estop (console k/Space, dashboard button, field.sh estop): zero,
then drop until released. Create3's own bumper/cliff reflexes and its 0.5 s command timeout still apply.

  /demo/nav_cmd       (velocity smoother output)  -> /cmd_vel
  /demo/recovery_cmd  (explorer recovery, wins for 0.3 s after each message) -> /cmd_vel
  /demo/guard_state   JSON for the dashboard and console, 2 Hz (glass_wall: wall currently on the scan)
"""
import json
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Bool, String

RECOVERY_HOLD_S = 0.3
GLASS_WALL_FRESH_S = 0.5


class Relay(Node):
    def __init__(self):
        super().__init__("demo_relay")
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
        self.out = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/demo/guard_state", latch)
        self.create_subscription(TwistStamped, "/demo/nav_cmd", lambda m: self.forward(m, "nav2"), 10)
        self.create_subscription(TwistStamped, "/demo/recovery_cmd", lambda m: self.forward(m, "recovery"), 10)
        self.create_subscription(Bool, "/demo/estop", self.on_estop, latch)
        # Status only: shows on the dashboard whether the mirror/glass wall is on the scan yet. Never blocks.
        self.glass_wall = (False, 0.0)
        self.create_subscription(Bool, "/demo/scan_wall_active",
                                 lambda m: setattr(self, "glass_wall", (m.data, time.monotonic())), qos_profile_sensor_data)
        self.estop = False
        self.last_recovery = 0.0
        self.command, self.source, self.forwarded = [0.0, 0.0], None, 0
        self.create_timer(0.5, self.publish_state)

    def forward(self, msg, source):
        now = time.monotonic()
        if source == "recovery":
            self.last_recovery = now
        elif now - self.last_recovery < RECOVERY_HOLD_S:
            return
        if self.estop:
            return
        msg.header.stamp = self.get_clock().now().to_msg()
        self.out.publish(msg)
        self.command, self.source = [msg.twist.linear.x, msg.twist.angular.z], source
        self.forwarded += 1

    def on_estop(self, msg):
        self.estop = msg.data
        if self.estop:
            stop = TwistStamped()
            stop.header.stamp = self.get_clock().now().to_msg()
            stop.header.frame_id = "base_link"
            self.out.publish(stop)
            self.command = [0.0, 0.0]
        self.publish_state()

    def publish_state(self):
        active, received = self.glass_wall
        self.state_pub.publish(String(data=json.dumps({
            "utc": time.time(), "active": not self.estop, "blocked": "estop" if self.estop else "",
            "estop": self.estop, "command": self.command, "source": self.source,
            "published_nonzero": self.forwarded, "guard": "none (relay only)",
            "glass_wall": bool(active and time.monotonic() - received <= GLASS_WALL_FRESH_S)})))


def main():
    rclpy.init()
    node = Relay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
