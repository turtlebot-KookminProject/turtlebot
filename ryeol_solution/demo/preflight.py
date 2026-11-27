#!/usr/bin/env python3
"""Read-only readiness check before a demo run. Publishes nothing.

Checks robot topics/types, rates, header clock offset, exact RGB/depth pairing,
TF chain, Create3 status, /reset_pose and leftovers (SLAM, /clock, teleop).
"""

import argparse
import collections
import json
import statistics
import sys
import time

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, CameraInfo, CompressedImage, Image, LaserScan
from tf2_ros import Buffer, TransformListener


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--camera", choices=("raw", "rgbjpeg"), default="raw")
    ap.add_argument("--rgb", default="/oakd/rgb/image_raw",
                    help="RGB base topic (+ /compressed in rgbjpeg mode)")
    ap.add_argument("--depth", default="/oakd/stereo/image_raw")
    ap.add_argument("--info", default="/oakd/rgb/camera_info")
    ap.add_argument("--output")
    ap.add_argument("--camera-advisory", action="store_true",
                    help="Report camera readiness without blocking a navigation startup.")
    a = ap.parse_args()
    rclpy.init()
    node = rclpy.create_node("demo_preflight")
    tf = Buffer()
    TransformListener(tf, node)
    seen = collections.defaultdict(list)
    meta = {}
    jpeg_rgb = a.camera == "rgbjpeg"

    def rec(key):
        def cb(msg):
            received_at = time.time()
            if key in ("rgb", "depth"):
                if key == "rgb" and jpeg_rgb:
                    if len(msg.data) == 0:
                        return
                    image = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        return
                    height, width = image.shape[:2]
                    meta[key] = (msg.header.frame_id, width, height, msg.format)
                else:
                    meta[key] = (msg.header.frame_id, msg.width, msg.height, msg.encoding)
                seen[key + "_stamps"].append((msg.header.stamp.sec, msg.header.stamp.nanosec, msg.header.frame_id))
            elif key == "info":
                meta[key] = (msg.header.frame_id, msg.width, msg.height, [round(msg.k[0], 2), round(msg.k[2], 2), round(msg.k[5], 2)])
                seen["info_stamps"].append((msg.header.stamp.sec, msg.header.stamp.nanosec, msg.header.frame_id))
            elif key == "scan":
                meta[key] = (msg.header.frame_id, len(msg.ranges))
            elif key == "battery":
                meta[key] = round(msg.percentage, 3)
            seen[key].append((received_at, stamp(msg) if hasattr(msg, "header") else None))
        return cb

    subs = [
        node.create_subscription(LaserScan, "/scan", rec("scan"), qos_profile_sensor_data),
        node.create_subscription(Odometry, "/odom", rec("odom"), qos_profile_sensor_data),
        node.create_subscription(CompressedImage if jpeg_rgb else Image,
                                 a.rgb + "/compressed" if jpeg_rgb else a.rgb,
                                 rec("rgb"), qos_profile_sensor_data),
        node.create_subscription(Image, a.depth, rec("depth"), qos_profile_sensor_data),
        node.create_subscription(CameraInfo, a.info, rec("info"), qos_profile_sensor_data),
    ]
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    for qos in (latch, best):
        subs.append(node.create_subscription(BatteryState, "/battery_state", rec("battery"), qos))
    try:
        from irobot_create_msgs.msg import DockStatus, WheelStatus
        from irobot_create_msgs.srv import ResetPose
        for qos in (latch, best):
            subs.append(node.create_subscription(DockStatus, "/dock_status", lambda m: meta.update(docked=m.is_docked), qos))
            subs.append(node.create_subscription(WheelStatus, "/wheel_status", lambda m: meta.update(wheels=m.wheels_enabled), qos))
        reset = node.create_client(ResetPose, "/reset_pose")
    except ImportError:
        reset = None
    end = time.monotonic() + a.duration
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.05)

    report = {"checks": {}, "warnings": [], "meta": {k: v for k, v in meta.items()}}
    ck = report["checks"]

    def rate_age(key):
        rows = seen.get(key, [])
        if len(rows) < 2:
            return {"count": len(rows)}
        span = rows[-1][0] - rows[0][0]
        ages = [r - s for r, s in rows if s is not None]
        out = {"count": len(rows), "rate_hz": round((len(rows) - 1) / span, 2) if span > 0 else None}
        if ages:
            out.update(age_ms_median=round(statistics.median(ages) * 1000, 1),
                       age_ms_p95=round(sorted(ages)[int(0.95 * (len(ages) - 1))] * 1000, 1))
        return out

    for key, need in (("scan", 5.0), ("odom", 10.0), ("rgb", 4.0), ("depth", 4.0), ("info", 4.0)):
        r = rate_age(key)
        r["ok"] = bool(r.get("rate_hz") and r["rate_hz"] >= need and
                       r.get("age_ms_median") is not None and -150 <= r["age_ms_median"] <= 400)
        ck[key] = r
    rgb_s = set(seen.get("rgb_stamps", []))
    dep_s = set(seen.get("depth_stamps", []))
    inf_s = set(seen.get("info_stamps", []))
    exact = rgb_s & dep_s
    aligned = False
    if "rgb" in meta and "depth" in meta:
        rgb_frame, rw, rh, _ = meta["rgb"]
        depth_frame, dw, dh, _ = meta["depth"]
        # The 1080p JPEG profile uses an aligned 720p depth grid.
        matching_grid = rw * dh == dw * rh if jpeg_rgb else (rw, rh) == (dw, dh)
        aligned = rgb_frame == depth_frame and min(rw, rh, dw, dh) > 0 and matching_grid
    ck["rgbd_exact_pairs"] = {"pairs": len(exact), "with_info": len(exact & inf_s),
                              "ok": len(exact) >= 3 and aligned}
    chain = {}
    for parent, child in (("odom", "base_link"), ("base_link", meta.get("scan", ("rplidar_link",))[0]),
                          ("base_link", meta.get("rgb", ("oakd_rgb_camera_optical_frame",))[0])):
        try:
            tf.lookup_transform(parent, child, Time())
            chain[f"{parent}->{child}"] = True
        except Exception:
            chain[f"{parent}->{child}"] = False
    ck["tf"] = {"chain": chain, "ok": all(chain.values())}
    ck["create3"] = {"battery": meta.get("battery"), "docked": meta.get("docked"), "wheels": meta.get("wheels"),
                     "ok": meta.get("battery") is not None and meta.get("battery", 0) >= 0.3
                     and meta.get("docked") is False and meta.get("wheels") is True}
    ck["reset_pose_service"] = {"ok": bool(reset is not None and reset.service_is_ready())}
    types = dict(node.get_topic_names_and_types())
    cmd_types = types.get("/cmd_vel", [])
    ck["cmd_vel"] = {"types": cmd_types, "subscribers": node.count_subscribers("/cmd_vel"),
                     "publishers": node.count_publishers("/cmd_vel"),
                     "ok": cmd_types == ["geometry_msgs/msg/TwistStamped"] and node.count_subscribers("/cmd_vel") >= 1
                     and node.count_publishers("/cmd_vel") == 0}
    ck["no_leftovers"] = {"clock_publishers": node.count_publishers("/clock"),
                          "map_publishers": node.count_publishers("/map"),
                          "ok": node.count_publishers("/clock") == 0 and node.count_publishers("/map") == 0}
    report["warnings"] = [key for key, check in ck.items() if not check["ok"]]
    report["blocking"] = list(report["warnings"])
    if a.camera_advisory:
        camera_checks = {"rgb", "depth", "info", "rgbd_exact_pairs"}
        report["blocking"] = [key for key in report["blocking"] if key not in camera_checks]
        lidar_frame = meta.get("scan", ("rplidar_link",))[0]
        if chain["odom->base_link"] and chain[f"base_link->{lidar_frame}"] and "tf" in report["blocking"]:
            report["blocking"].remove("tf")
    report["ready"] = not report["blocking"]
    node.destroy_node()
    rclpy.try_shutdown()
    text = json.dumps(report, indent=1, default=str)
    if a.output:
        with open(a.output, "w") as f:
            f.write(text + "\n")
    print(text)
    advisories = [key for key in report["warnings"] if key not in report["blocking"]]
    if advisories:
        print("\nADVISORY: " + ", ".join(advisories))
    print("\nREADY" if report["ready"] else "\nNOT READY: " + ", ".join(report["blocking"]))
    return 0 if report["ready"] else 2


if __name__ == "__main__":
    sys.exit(main())
