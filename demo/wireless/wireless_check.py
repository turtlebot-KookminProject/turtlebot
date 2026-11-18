#!/usr/bin/env python3
"""Wireless readiness check on the laptop (no motion).

1. Measures rate and header age of /scan, /odom, compressed RGB/depth and CameraInfo
   received over Wi-Fi, exact RGB/depth stamp pairs, TF chain and Create3 status.
2. Command path: sends ZERO velocity on /demo/cmd_vel_remote for 2 s, then 5 zero
   messages with a 1 s old stamp, and reads the robot filter counters over SSH:
   current zeros must be forwarded, stale ones dropped.
"""

import json
import statistics
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, CameraInfo, CompressedImage, LaserScan
from tf2_ros import Buffer, TransformListener


def filter_stats():
    out = subprocess.run(["ssh", "-o", "BatchMode=yes", "tb4",
                          "tail -n 1 ~/tb4_demo_wireless/sessions/current/cmd_filter.jsonl"],
                         capture_output=True, text=True, timeout=15)
    try:
        return json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {}


def main():
    rclpy.init()
    node = rclpy.create_node("tb4_wireless_check")
    tf = Buffer()
    TransformListener(tf, node)
    rows = {k: [] for k in ("scan", "odom", "rgb", "depth", "info")}
    stamps = {"rgb": set(), "depth": set()}
    status = {}

    def rec(key):
        def cb(msg):
            s = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            rows[key].append((time.monotonic(), time.time() - s))
            if key in stamps:
                stamps[key].add((msg.header.stamp.sec, msg.header.stamp.nanosec))
        return cb

    node.create_subscription(LaserScan, "/scan", rec("scan"), qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom", rec("odom"), qos_profile_sensor_data)
    node.create_subscription(CompressedImage, "/oakd/rgb/image_raw/compressed", rec("rgb"), qos_profile_sensor_data)
    node.create_subscription(CompressedImage, "/oakd/stereo/image_raw/compressedDepth", rec("depth"), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/oakd/rgb/camera_info", rec("info"), qos_profile_sensor_data)
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    from irobot_create_msgs.msg import DockStatus, WheelStatus
    for qos in (latch, best):
        node.create_subscription(BatteryState, "/battery_state", lambda m: status.update(battery=round(m.percentage, 3)), qos)
        node.create_subscription(DockStatus, "/dock_status", lambda m: status.update(docked=m.is_docked), qos)
        node.create_subscription(WheelStatus, "/wheel_status", lambda m: status.update(wheels=m.wheels_enabled), qos)
    end = time.monotonic() + 8.0
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)

    report = {"sensors": {}, "status": status}
    for k, r in rows.items():
        if len(r) > 2:
            ages = [a for _, a in r]
            report["sensors"][k] = dict(rate_hz=round((len(r) - 1) / (r[-1][0] - r[0][0]), 2),
                                        age_ms_median=round(statistics.median(ages) * 1000, 1),
                                        age_ms_p95=round(sorted(ages)[int(0.95 * (len(ages) - 1))] * 1000, 1))
        else:
            report["sensors"][k] = dict(count=len(r))
    report["rgbd_exact_pairs"] = len(stamps["rgb"] & stamps["depth"])
    chain = {}
    for parent, child in (("odom", "base_link"), ("base_link", "rplidar_link"),
                          ("base_link", "oakd_rgb_camera_optical_frame")):
        try:
            tf.lookup_transform(parent, child, Time())
            chain[f"{parent}->{child}"] = True
        except Exception:
            chain[f"{parent}->{child}"] = False
    report["tf"] = chain

    # --- command path with zero velocity only -------------------------------
    pub = node.create_publisher(TwistStamped, "/demo/cmd_vel_remote", 10)
    deadline = time.monotonic() + 5.0
    while node.count_subscribers("/demo/cmd_vel_remote") == 0 and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    before = filter_stats()
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end:
        msg = TwistStamped()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.05)
    for _ in range(5):
        msg = TwistStamped()
        old = time.time() - 1.0
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(old), int((old % 1) * 1e9)
        msg.header.frame_id = "base_link"
        pub.publish(msg)
        rclpy.spin_once(node, timeout_sec=0.05)
    time.sleep(2.2)
    after = filter_stats()
    report["command_path"] = dict(
        forwarded_zero=after.get("forwarded", 0) - before.get("forwarded", 0),
        dropped_stale=after.get("dropped_stale", 0) - before.get("dropped_stale", 0),
        received=after.get("received", 0) - before.get("received", 0),
        max_age_ms=after.get("max_age_ms"))
    s = report["sensors"]
    ok = (s.get("scan", {}).get("rate_hz", 0) > 5 and s.get("odom", {}).get("rate_hz", 0) > 10
          and s.get("scan", {}).get("age_ms_p95", 9e9) < 500 and s.get("odom", {}).get("age_ms_p95", 9e9) < 500
          and s.get("rgb", {}).get("rate_hz", 0) > 3 and report["rgbd_exact_pairs"] >= 5 and all(chain.values())
          and status.get("battery") is not None and report["command_path"]["forwarded_zero"] >= 20
          and report["command_path"]["dropped_stale"] >= 5)
    report["ready"] = ok
    print(json.dumps(report, indent=1))
    node.destroy_node()
    rclpy.try_shutdown()
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
