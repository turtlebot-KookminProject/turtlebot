#!/usr/bin/env python3
"""Remove narrow wired-cable reflections directly behind the robot from /scan."""
import json
import math
from pathlib import Path

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener


def filter_rear_cable(
    ranges,
    angle_min,
    angle_inc,
    range_min,
    range_max,
    tx=0.0,
    ty=0.0,
    yaw=0.0,
    *,
    rear_half_deg=38.0,
    max_range_m=0.38,
    max_chord_m=0.040,
    max_rays=10,
    gap_rays=3,
    depth_jump_m=0.08,
):
    """Replace narrow close rear-cone clusters (wired cable) with inf.

    Clusters are grouped in polar index order across all beams closer than
    `max_range_m + depth_jump_m` BEFORE checking the rear-cone boundary so a
    real wall crossing the rear-cone edge is never truncated. Returns
    `(filtered_ranges, removed_count)`.
    """
    r = np.asarray(ranges, dtype=np.float32).copy()
    n = len(r)
    if n == 0 or not (math.isfinite(angle_min) and math.isfinite(angle_inc) and angle_inc != 0.0):
        return r, 0

    a_b = angle_min + np.arange(n, dtype=np.float64) * angle_inc + yaw
    valid = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    x = tx + np.where(valid, r, 0.0) * np.cos(a_b)
    y = ty + np.where(valid, r, 0.0) * np.sin(a_b)
    rb = np.hypot(x, y)
    deg_b = np.degrees(np.arctan2(y, x))

    idxs = np.flatnonzero(valid & (rb < (max_range_m + depth_jump_m)))
    if len(idxs) == 0:
        return r, 0

    groups = [[int(idxs[0])]]
    for idx in idxs[1:]:
        i = int(idx)
        prev = groups[-1][-1]
        if (i - prev) <= gap_rays and abs(float(rb[i]) - float(rb[prev])) <= depth_jump_m:
            groups[-1].append(i)
        else:
            groups.append([i])

    full_circle = n > 1 and abs(n * abs(angle_inc) - 2.0 * math.pi) <= 2.5 * abs(angle_inc)
    if full_circle and len(groups) > 1:
        first_i, last_i = groups[0][0], groups[-1][-1]
        wrap_gap = (n - 1 - last_i) + first_i + 1
        if wrap_gap <= gap_rays and abs(float(rb[first_i]) - float(rb[last_i])) <= depth_jump_m:
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    min_abs_deg = 180.0 - rear_half_deg
    removed = 0
    for grp in groups:
        g_arr = np.asarray(grp, dtype=int)
        if (
            len(g_arr) <= max_rays
            and bool(np.all(np.abs(deg_b[g_arr]) >= min_abs_deg))
            and float(np.max(rb[g_arr])) <= max_range_m
        ):
            chord = math.hypot(float(np.ptp(x[g_arr])), float(np.ptp(y[g_arr])))
            if chord <= max_chord_m:
                r[g_arr] = np.inf
                removed += len(g_arr)
    return r, removed


def adjust_stamp(sec, nanosec, scan_time, *, compensate_scan_midpoint=True, stamp_offset_sec=-0.033):
    """Shift LaserScan stamp to scan midpoint minus transport/clock skew offset (clamped >= 0)."""
    st = float(scan_time)
    mid = 0.5 * st if (compensate_scan_midpoint and math.isfinite(st) and 0.0 < st < 1.0) else 0.0
    delta_ns = int(round((float(stamp_offset_sec) - mid) * 1_000_000_000))
    total_ns = max(0, int(sec) * 1_000_000_000 + int(nanosec) + delta_ns)
    return total_ns // 1_000_000_000, total_ns % 1_000_000_000


class RearCableFilter(Node):
    """Republish /scan with narrow rear wired-cable hits masked to inf."""

    def __init__(self):
        super().__init__("rear_cable_filter")
        self.out_dir = Path(self.declare_parameter("output_dir", "/tmp").value)
        scan_in = str(self.declare_parameter("scan_in", "/scan").value)
        scan_out = str(self.declare_parameter("scan_out", "/demo/scan_filtered").value)
        self.rear_half_deg = float(self.declare_parameter("rear_half_deg", 38.0).value)
        self.max_range_m = float(self.declare_parameter("max_range_m", 0.38).value)
        self.max_chord_m = float(self.declare_parameter("max_chord_m", 0.040).value)
        self.max_rays = int(self.declare_parameter("max_rays", 10).value)
        self.compensate_scan_midpoint = bool(self.declare_parameter("compensate_scan_midpoint", True).value)
        self.stamp_offset_sec = float(self.declare_parameter("stamp_offset_sec", -0.033).value)

        self._laser_tf = None  # cached (tx, ty, yaw) in base_link
        self.stats = dict(
            scans=0,
            filtered_scans=0,
            removed_rays=0,
            tf_waiting=0,
            compensate_scan_midpoint=self.compensate_scan_midpoint,
            stamp_offset_sec=self.stamp_offset_sec,
        )
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.pub = self.create_publisher(LaserScan, scan_out, qos_profile_sensor_data)
        self.create_subscription(LaserScan, scan_in, self.on_scan, qos_profile_sensor_data)
        self.create_timer(10.0, self.save)

    def _get_laser_tf(self, frame_id):
        if self._laser_tf is not None:
            return self._laser_tf
        try:
            tr = self.tf.lookup_transform("base_link", frame_id, Time()).transform
        except Exception:
            return None
        q = tr.rotation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self._laser_tf = (float(tr.translation.x), float(tr.translation.y), float(yaw))
        return self._laser_tf

    def on_scan(self, msg):
        self.stats["scans"] += 1
        msg.header.stamp.sec, msg.header.stamp.nanosec = adjust_stamp(
            msg.header.stamp.sec,
            msg.header.stamp.nanosec,
            msg.scan_time,
            compensate_scan_midpoint=self.compensate_scan_midpoint,
            stamp_offset_sec=self.stamp_offset_sec,
        )
        tf_xy = self._get_laser_tf(msg.header.frame_id)
        if tf_xy is None:
            self.stats["tf_waiting"] += 1
            self.pub.publish(msg)
            return
        tx, ty, yaw = tf_xy
        filtered, removed = filter_rear_cable(
            msg.ranges,
            msg.angle_min,
            msg.angle_increment,
            msg.range_min,
            msg.range_max,
            tx,
            ty,
            yaw,
            rear_half_deg=self.rear_half_deg,
            max_range_m=self.max_range_m,
            max_chord_m=self.max_chord_m,
            max_rays=self.max_rays,
        )
        if removed > 0:
            self.stats["filtered_scans"] += 1
            self.stats["removed_rays"] += removed
            msg.ranges = filtered.astype(np.float32).tolist()
        self.pub.publish(msg)

    def save(self):
        try:
            tmp = self.out_dir / "rear_cable_filter.tmp.json"
            tmp.write_text(json.dumps(self.stats))
            tmp.replace(self.out_dir / "rear_cable_filter.json")
        except OSError:
            pass


def main():
    rclpy.init()
    node = RearCableFilter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.save()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
