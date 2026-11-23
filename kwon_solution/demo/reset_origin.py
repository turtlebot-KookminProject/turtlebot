#!/usr/bin/env python3
"""Make the robot's start pose the odom (and therefore SLAM map) origin.

Run once at the start position, before SLAM starts. Calls the Create3
/reset_pose service, then confirms that /odom reports ~(0, 0, 0) while the
robot is stationary. Exit code 0 only when the reset is confirmed.
"""

import argparse
import json
import math
import sys
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", help="write the result JSON here")
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    from irobot_create_msgs.srv import ResetPose

    rclpy.init()
    node = rclpy.create_node("demo_reset_origin")
    latest = {}
    node.create_subscription(Odometry, "/odom", lambda m: latest.update(m=m, t=time.monotonic()),
                             qos_profile_sensor_data)
    client = node.create_client(ResetPose, "/reset_pose")
    result = {"ok": False}
    try:
        deadline = time.monotonic() + a.timeout
        while time.monotonic() < deadline and ("m" not in latest or not client.service_is_ready()):
            rclpy.spin_once(node, timeout_sec=0.1)
        if "m" not in latest:
            raise RuntimeError("/odom not received")
        if not client.service_is_ready():
            raise RuntimeError("/reset_pose service not available")
        m = latest["m"]
        before = [m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation)]
        moving = abs(m.twist.twist.linear.x) > 0.01 or abs(m.twist.twist.angular.z) > 0.02
        if moving:
            raise RuntimeError("robot is moving; stop it before resetting the origin")
        future = client.call_async(ResetPose.Request())
        while time.monotonic() < deadline and not future.done():
            rclpy.spin_once(node, timeout_sec=0.1)
        if not future.done():
            raise RuntimeError("/reset_pose call timed out")
        called = time.monotonic()
        after = None
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
            if latest.get("t", 0) > called + 0.2:
                m = latest["m"]
                after = [m.pose.pose.position.x, m.pose.pose.position.y, yaw_of(m.pose.pose.orientation)]
                if math.hypot(after[0], after[1]) < 0.02 and abs(after[2]) < math.radians(1.0):
                    result = {"ok": True}
                    break
        result.update(odom_before=before, odom_after=after)
        if not result["ok"]:
            raise RuntimeError("odom did not report ~0 after /reset_pose")
    except RuntimeError as exc:
        result["error"] = str(exc)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    text = json.dumps(result)
    print(text)
    if a.output:
        with open(a.output, "w") as f:
            f.write(text + "\n")
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
