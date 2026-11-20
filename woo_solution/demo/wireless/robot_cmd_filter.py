#!/usr/bin/env python3
"""Robot-side last line of defence for wireless commands.

/demo/cmd_vel_remote (from the laptop guard through zenoh) -> /cmd_vel.
A command is forwarded only if its header stamp is current on the robot clock
(-0.2 .. 0.35 s old) and newer than the previous one, so packets delayed or
bunched by Wi-Fi are dropped instead of being replayed. Limits are re-applied
here (-0.10 <= v <= 0.31 m/s, |w| <= 1.0 rad/s; reverse only for the laptop
guard's dead-end recovery, which itself allows at most 0.08 m/s backwards and
Create3's own backup limit still applies). After commands stop the
filter sends a few zeros and then goes silent, so the joystick still works.
Create3 itself stops 0.5 s after the last /cmd_vel.
"""

import json
import math
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node

MAX_V, MAX_W, MAX_REVERSE = 0.31, 1.0, 0.10
MIN_AGE, MAX_AGE = -0.20, 0.35


class CmdFilter(Node):
    def __init__(self, log_path, full_speed=False):
        super().__init__("tb4_demo_cmd_filter")
        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_subscription(TwistStamped, "/demo/cmd_vel_remote", self.on_cmd, 10)
        self.max_v = 0.46 if full_speed else MAX_V
        self.last_stamp = -math.inf
        self.last_forward = -math.inf
        self.zeros_left = 0
        self.stats = dict(received=0, forwarded=0, dropped_stale=0, dropped_order=0,
                          dropped_invalid=0, max_age_ms=0.0)
        self.log = open(log_path, "a", buffering=1)
        self.create_timer(0.1, self.tick)
        self.create_timer(1.0, self.report)

    def on_cmd(self, msg):
        self.stats["received"] += 1
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        age = time.time() - stamp
        self.stats["max_age_ms"] = max(self.stats["max_age_ms"], round(age * 1000, 1))
        v, w = msg.twist.linear.x, msg.twist.angular.z
        if not (math.isfinite(v) and math.isfinite(w)):
            self.stats["dropped_invalid"] += 1
            return
        if not MIN_AGE <= age <= MAX_AGE:
            self.stats["dropped_stale"] += 1
            return
        if stamp <= self.last_stamp:
            self.stats["dropped_order"] += 1
            return
        self.last_stamp = stamp
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "base_link"
        out.twist.linear.x = min(max(v, -MAX_REVERSE), self.max_v)
        out.twist.angular.z = min(max(w, -MAX_W), MAX_W)
        self.pub.publish(out)
        self.stats["forwarded"] += 1
        self.last_forward = time.monotonic()
        self.zeros_left = 5

    def tick(self):
        if self.zeros_left and time.monotonic() - self.last_forward > 0.4:
            z = TwistStamped()
            z.header.stamp = self.get_clock().now().to_msg()
            z.header.frame_id = "base_link"
            self.pub.publish(z)
            self.zeros_left -= 1

    def report(self):
        self.log.write(json.dumps(dict(utc=time.time(), **self.stats)) + "\n")


def main():
    import sys
    rclpy.init()
    node = CmdFilter(sys.argv[1] if len(sys.argv) > 1 else "/tmp/tb4_demo_cmd_filter.jsonl",
                     sys.argv[2:] == ["--create3-full-speed", "--accept-no-cliff-safety"])
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):
            z = TwistStamped()
            z.header.stamp = node.get_clock().now().to_msg()
            z.header.frame_id = "base_link"
            node.pub.publish(z)
            time.sleep(0.05)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
