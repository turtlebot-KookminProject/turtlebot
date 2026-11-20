#!/usr/bin/env python3
"""Stationary check of the raised-object layer on live robot depth (no motion, no mission stack).

  python3 analysis/live_raised_check.py [--seconds 12] [--out DIR] [--raw]

Run on the VM with the wireless link up and the robot OFF the dock (camera and LiDAR are
stopped while docked). Subscribes to the bridged compressedDepth (or raw depth with --raw),
camera_info, /scan and TF; projects depth exactly like demo_autopilot._observe_raised
(stride 12 px, 0.2 m < z < 5 m, map frame replaced by odom because no SLAM runs) into
raised_surfaces.RaisedLayer, and reports:
  * camera_info (fy, cy, height) vs. the values camera_framing.py was derived from
  * raised cells by distance, and how many lie within 0.15 m of a LiDAR return (walls,
    already in the map) vs. away from LiDAR returns (furniture above the LiDAR plane, people,
    reflections or depth noise: these are the cells that change the camera planner)
  * a top-down PNG (grey: LiDAR, red: raised cells away from LiDAR, orange: next to LiDAR)
"""

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from raised_surfaces import RaisedLayer  # noqa: E402

FIXED = "odom"


def decode_compressed_depth(msg):
    """compressed_depth_image_transport: 12-byte ConfigHeader + PNG (16UC1, millimetres)."""
    fmt = msg.format.lower()
    if "png" not in fmt:
        raise ValueError(f"unsupported compressedDepth format: {msg.format}")
    raw = bytes(msg.data)
    if len(raw) < 13:
        raise ValueError("compressedDepth message too short")
    # header: int32 compression format, float32 depthQuantA, float32 depthQuantB
    _fmt, qa, qb = struct.unpack("<iff", raw[:12])
    img = cv2.imdecode(np.frombuffer(raw[12:], np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("PNG decode failed")
    if "32fc1" in fmt:            # inverse-depth quantisation
        d = img.astype(np.float32)
        out = np.where(d > 0, qa / (d - qb), np.nan)
        return out.astype(np.float32)
    return img.astype(np.float32) * 0.001


def rot(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--out", default="/tmp/live_raised_check")
    ap.add_argument("--raw", action="store_true", help="raw /oakd/stereo/image_raw (SIL) instead of compressedDepth")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("live_raised_check")
    tf = Buffer()
    TransformListener(tf, node)
    st = dict(k=None, h=None, frames=0, used=0, tf_fail=0, decode_fail=0, last=0.0, scan=[], cam_xy=None)
    layer = RaisedLayer(max_range=5.0)

    def on_info(m):
        st["k"], st["h"] = np.asarray(m.k, float).reshape(3, 3), int(m.height)

    def on_scan(m):
        try:
            tr = tf.lookup_transform(FIXED, m.header.frame_id, rclpy.time.Time()).transform
        except TransformException:
            return
        r = np.asarray(m.ranges, float)
        ang = m.angle_min + m.angle_increment * np.arange(len(r))
        ok = np.isfinite(r) & (r > m.range_min) & (r < m.range_max)
        p = np.c_[r[ok] * np.cos(ang[ok]), r[ok] * np.sin(ang[ok]), np.zeros(ok.sum())]
        R, t = rot(tr.rotation), np.array([tr.translation.x, tr.translation.y, tr.translation.z])
        st["scan"].append((p @ R.T + t)[:, :2])

    def on_depth(m, raw):
        st["frames"] += 1
        ts = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if st["k"] is None or ts - st["last"] < 0.4:
            return
        try:
            depth = (np.frombuffer(bytes(m.data), np.uint16).reshape(m.height, m.width).astype(np.float32) * 0.001
                     if raw else decode_compressed_depth(m))
        except ValueError:
            st["decode_fail"] += 1
            return
        frame = m.header.frame_id or "oakd_rgb_camera_optical_frame"
        try:
            tr = tf.lookup_transform(FIXED, frame, rclpy.time.Time()).transform
        except TransformException:
            st["tf_fail"] += 1
            return
        st["last"] = ts
        stride = max(12, round(depth.shape[1] / 640 * 12))
        row, col = np.mgrid[stride // 2:depth.shape[0]:stride, stride // 2:depth.shape[1]:stride]
        z = depth[row, col]
        valid = np.isfinite(z) & (z > 0.2) & (z < layer.max_range)
        k = st["k"]
        pts = np.c_[(col[valid] - k[0, 2]) * z[valid] / k[0, 0], (row[valid] - k[1, 2]) * z[valid] / k[1, 1], z[valid]]
        R, t = rot(tr.rotation), np.array([tr.translation.x, tr.translation.y, tr.translation.z])
        layer.add(pts @ R.T + t, camera_xy=(t[0], t[1]))
        st["cam_xy"] = (t[0], t[1])
        st["used"] += 1

    if a.raw:
        node.create_subscription(Image, "/oakd/stereo/image_raw", lambda m: on_depth(m, True), qos_profile_sensor_data)
    else:
        node.create_subscription(CompressedImage, "/oakd/stereo/image_raw/compressedDepth",
                                 lambda m: on_depth(m, False), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/oakd/rgb/camera_info", on_info, qos_profile_sensor_data)
    node.create_subscription(LaserScan, "/scan", on_scan, qos_profile_sensor_data)
    end = time.time() + a.seconds
    while time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    node.destroy_node()
    rclpy.try_shutdown()

    res = dict(frames=st["frames"], frames_used=st["used"], tf_fail=st["tf_fail"], decode_fail=st["decode_fail"],
               raised_cells=len(layer.cells), scans=len(st["scan"]))
    if st["k"] is not None:
        res["camera_info"] = dict(fy=round(st["k"][1, 1], 2), cy=round(st["k"][1, 2], 2), height=st["h"],
                                  matches_framing_model=bool(abs(st["k"][1, 1] - 509.28) < 5 and abs(st["k"][1, 2] - 193.78) < 5
                                                             and st["h"] == 360))
    cells = layer.world_cells()
    lidar = np.vstack(st["scan"]) if st["scan"] else np.zeros((0, 2))
    if len(cells) and st["cam_xy"] is not None:
        d = np.hypot(cells[:, 0] - st["cam_xy"][0], cells[:, 1] - st["cam_xy"][1])
        if len(lidar):
            lid = lidar[np.hypot(lidar[:, 0] - st["cam_xy"][0], lidar[:, 1] - st["cam_xy"][1]) < 6.0][::3]
            near = np.array([np.min(np.hypot(lid[:, 0] - x, lid[:, 1] - y)) < 0.15 for x, y in cells]) if len(lid) else np.zeros(len(cells), bool)
        else:
            near = np.zeros(len(cells), bool)
        res["by_distance_m"] = {f"{lo}-{lo + 1}": int(((d >= lo) & (d < lo + 1)).sum()) for lo in range(0, 5)}
        res["next_to_lidar"] = int(near.sum())
        res["away_from_lidar"] = int((~near).sum())
        res["away_area_m2"] = round(float((~near).sum()) * layer.cell ** 2, 2)
        # top-down image, 2 cm/px, 12 x 12 m around the camera
        S, half = 0.02, 6.0
        img = np.full((int(2 * half / S), int(2 * half / S), 3), 255, np.uint8)
        cx, cy = st["cam_xy"]

        def px(x, y):
            return int((x - cx + half) / S), int((half - (y - cy)) / S)
        for x, y in lidar[::2]:
            u, v = px(x, y)
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                img[v, u] = (120, 120, 120)
        for (x, y), n in zip(cells, near):
            u, v = px(x, y)
            cv2.rectangle(img, (u - 1, v - 1), (u + 1, v + 1), (0, 140, 255) if n else (0, 0, 230), -1)
        cv2.circle(img, px(cx, cy), 6, (0, 160, 0), -1)
        cv2.imwrite(str(out / "raised_topdown.png"), img)
        res["image"] = str(out / "raised_topdown.png")
    (out / "live_raised_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0 if st["used"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
