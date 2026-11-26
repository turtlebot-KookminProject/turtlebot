#!/usr/bin/env python3
"""ROS test of glass_scan_wall.py: QoS, TF and the lock gate (isolated domain, no robot).

Static TF map -> laser (laser at (1, 0) in map, yawed +90 deg: laser x = map +y, laser y =
map -x). A mirror wall at map x = -1 is therefore the line y = +2 in the laser frame (bearing
+90 deg). Before /demo/prior_room is locked scans pass unchanged; after the lock the beams
towards the wall are 2 m long. Scans are sent at ~8 Hz like the RPLIDAR.
"""

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

HERE = Path(__file__).resolve().parent


def main():
    rclpy.init()
    node = rclpy.create_node("scan_wall_tester")
    tfb = StaticTransformBroadcaster(node)
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = "map", "laser_test"
    t.transform.translation.x, t.transform.translation.z = 1.0, 0.19
    t.transform.rotation.z, t.transform.rotation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
    tfb.sendTransform(t)
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    room_pub = node.create_publisher(String, "/demo/prior_room", latch)
    scan_pub = node.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
    got, active = [], []
    node.create_subscription(LaserScan, "/demo/scan_walled", lambda m: got.append(m), qos_profile_sensor_data)
    node.create_subscription(Bool, "/demo/scan_wall_active", lambda m: active.append(m.data), qos_profile_sensor_data)
    proc = subprocess.Popen([sys.executable, str(HERE / "glass_scan_wall.py"), "--ros-args", "-p", "output_dir:=/tmp"])
    n, inc = 720, 2 * math.pi / 720
    beams = -math.pi + inc * np.arange(n)
    i_wall = int(np.argmin(abs(beams - math.pi / 2)))      # laser +90 deg -> map -x
    i_free = int(np.argmin(abs(beams + math.pi / 2)))

    def send_scans(seconds, frame="laser_test"):
        end = time.time() + seconds
        while time.time() < end:
            m = LaserScan()
            m.header.frame_id = frame
            m.header.stamp = node.get_clock().now().to_msg()
            m.angle_min, m.angle_max, m.angle_increment = -math.pi, math.pi - inc, inc
            m.range_min, m.range_max = 0.15, 12.0
            m.ranges = [8.0] * n
            scan_pub.publish(m)
            t_next = time.time() + 0.125
            while time.time() < t_next:
                rclpy.spin_once(node, timeout_sec=0.02)

    ok = []
    try:
        send_scans(6.0)
        before = list(got)
        ok.append((f"unlocked: {len(before)} scans passed through unchanged",
                   len(before) > 5 and all(abs(s.ranges[i_wall] - 8.0) < 1e-6 for s in before)))
        ok.append(("unlocked wall status is inactive", bool(active) and not any(active)))
        walls = [[-1.0, y] for y in np.arange(-3.0, 3.01, 0.05)]
        room_pub.publish(String(data=json.dumps(dict(locked=True, scope="glass", walls=walls))))
        got.clear(); active.clear()
        send_scans(4.0)
        last = got[-1] if got else None
        ok.append(("locked wall status is active", bool(active) and active[-1]))
        ok.append((f"locked: wall beam {None if last is None else round(last.ranges[i_wall], 3)} m (want 2.0)",
                   last is not None and abs(last.ranges[i_wall] - 2.0) < 0.03))
        ok.append(("locked: beam away from the wall unchanged", last is not None and abs(last.ranges[i_free] - 8.0) < 1e-6))
        active.clear()
        send_scans(2.0, frame="missing_tf")
        ok.append(("missing TF makes wall status inactive", bool(active) and not active[-1]))
        room_pub.publish(String(data=json.dumps(dict(locked=False, scope="glass", walls=[]))))
        got.clear(); active.clear()
        send_scans(3.0)
        ok.append(("unlocked again -> unchanged", bool(got) and abs(got[-1].ranges[i_wall] - 8.0) < 1e-6))
        ok.append(("unlocked again -> inactive", bool(active) and not active[-1]))
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        node.destroy_node()
        rclpy.try_shutdown()
    stats = json.loads(Path("/tmp/scan_wall.json").read_text()) if Path("/tmp/scan_wall.json").exists() else {}
    ok.append((f"stats file {stats}", stats.get("walled_scans", 0) > 0 and stats.get("tf_failed", 0) > 0))
    ok += composed_case()
    for name, c in ok:
        print(("PASS " if c else "FAIL ") + name)
    print(f"{sum(c for _, c in ok)}/{len(ok)} passed")
    return 0 if all(c for _, c in ok) else 1


def composed_case():
    """Robot-like TF: map->odom static, odom->laser on /tf at 20 Hz; scans stamped just after the latest
    odom TF (as the SIL robot and the RPLIDAR do). The wall must follow the laser while it turns."""
    rclpy.init()
    node = rclpy.create_node("scan_wall_tester2")
    stf, dtf = StaticTransformBroadcaster(node), TransformBroadcaster(node)
    mo = TransformStamped()
    mo.header.frame_id, mo.child_frame_id = "map", "odom"
    mo.transform.rotation.w = 1.0
    stf.sendTransform(mo)
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    room_pub = node.create_publisher(String, "/demo/prior_room", latch)
    scan_pub = node.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
    got = []
    node.create_subscription(LaserScan, "/demo/scan_walled", lambda m: got.append(m), qos_profile_sensor_data)
    Path("/tmp/scan_wall.json").unlink(missing_ok=True)
    proc = subprocess.Popen([sys.executable, str(HERE / "glass_scan_wall.py"), "--ros-args", "-p", "output_dir:=/tmp"])
    walls = [[-2.0, y] for y in np.arange(-4.0, 4.01, 0.05)]       # wall x = -2 in map, laser at origin
    locked = False          # first 6 s pass-through: baseline delay of the same Python/DDS path
    n, inc = 720, 2 * math.pi / 720
    beams = -math.pi + inc * np.arange(n)
    w_rate, t0 = 0.7, time.time()
    errs, lat, base_lat, last_odom, last_scan = [], [], [], 0.0, 0.0
    try:
        while time.time() - t0 < 16.0:
            now = time.time()
            if not locked and now - t0 > 8.0:
                room_pub.publish(String(data=json.dumps(dict(locked=True, scope="glass", walls=walls))))
                locked = True
            if now - last_odom >= 0.05:
                last_odom = now
                yaw = w_rate * (now - t0)
                tf = TransformStamped()
                tf.header.stamp = node.get_clock().now().to_msg()
                tf.header.frame_id, tf.child_frame_id = "odom", "laser_test"
                tf.transform.rotation.z, tf.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
                dtf.sendTransform(tf)
            if now - last_scan >= 0.128 and now - t0 > 2.0:
                last_scan = now
                m = LaserScan()
                m.header.frame_id = "laser_test"
                m.header.stamp = node.get_clock().now().to_msg()
                m.angle_min, m.angle_max, m.angle_increment = -math.pi, math.pi - inc, inc
                m.range_min, m.range_max = 0.15, 12.0
                m.ranges = [8.0] * n
                scan_pub.publish(m)
            rclpy.spin_once(node, timeout_sec=0.005)
            while got:
                s = got.pop(0)
                ts = s.header.stamp.sec + s.header.stamp.nanosec * 1e-9
                (lat if locked and time.time() - t0 > 9.0 else base_lat).append(time.time() - ts)
                yaw = w_rate * (ts - t0)
                r = np.asarray(s.ranges)
                hit = np.isfinite(r) & (r < 7.9)
                if hit.any():
                    # the wall (map -x) is at laser bearing pi - yaw; its nearest beam must be ~2.0 m
                    i = int(np.argmin(abs(((beams - (math.pi - yaw)) + math.pi) % (2 * math.pi) - math.pi)))
                    errs.append(abs(r[i] - 2.0))
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        node.destroy_node()
        rclpy.try_shutdown()
    st = json.loads(Path("/tmp/scan_wall.json").read_text()) if Path("/tmp/scan_wall.json").exists() else {}
    return [(f"turning at 0.7 rad/s: exact {st.get('tf_exact')} latest {st.get('tf_latest')} of {st.get('walled_scans')}, "
             f"failed {st.get('tf_failed')}",
             st.get("tf_exact", 0) + st.get("tf_latest", 0) == st.get("walled_scans", -1) and st.get("walled_scans", 0) > 0),
            (f"turning: wall beam error median {np.median(errs) if errs else None:.3f} m over {len(errs)} scans",
             bool(errs) and float(np.median(errs)) < 0.05),
            (f"delay with wall {np.median(lat) * 1000 if lat else -1:.0f} ms vs pass-through "
             f"{np.median(base_lat) * 1000 if base_lat else -1:.0f} ms (median)",
             bool(lat) and bool(base_lat) and float(np.median(lat) - np.median(base_lat)) < 0.015),
    ] + stale_map_odom_case()


def stale_map_odom_case():
    """When SLAM's map->odom updates slower than odom->laser, composition uses exact odom rotation."""
    rclpy.init()
    node = rclpy.create_node("scan_wall_tester3")
    dtf = TransformBroadcaster(node)
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    room_pub = node.create_publisher(String, "/demo/prior_room", latch)
    scan_pub = node.create_publisher(LaserScan, "/scan", qos_profile_sensor_data)
    got = []
    node.create_subscription(LaserScan, "/demo/scan_walled", lambda m: got.append(m), qos_profile_sensor_data)
    Path("/tmp/scan_wall.json").unlink(missing_ok=True)
    proc = subprocess.Popen([sys.executable, str(HERE / "glass_scan_wall.py"), "--ros-args", "-p", "output_dir:=/tmp"])
    walls = [[-2.0, y] for y in np.arange(-4.0, 4.01, 0.05)]
    n, inc = 720, 2 * math.pi / 720
    beams = -math.pi + inc * np.arange(n)
    errs = []
    sent_yaws = {}
    try:
        room_pub.publish(String(data=json.dumps(dict(locked=True, scope="glass", walls=walls))))
        t0 = time.time()
        while time.time() - t0 < 8.0:
            now = time.time()
            dt = now - t0
            yaw = 0.7 * dt
            now_ns = node.get_clock().now().nanoseconds
            stamp = rclpy.time.Time(nanoseconds=now_ns).to_msg()
            # Keep map->odom 1.0 s behind latest odom->laser_test so direct map->laser exact lookup
            # requires extrapolation, forcing composition of map->odom(latest) * odom->laser(stamp).
            mo = TransformStamped()
            mo.header.stamp = rclpy.time.Time(nanoseconds=max(0, now_ns - 1_000_000_000)).to_msg()
            mo.header.frame_id, mo.child_frame_id = "map", "odom"
            mo.transform.rotation.w = 1.0
            ol = TransformStamped()
            ol.header.stamp = stamp
            ol.header.frame_id, ol.child_frame_id = "odom", "laser_test"
            ol.transform.rotation.z, ol.transform.rotation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            dtf.sendTransform([mo, ol])
            if dt > 2.5:
                sent_yaws[now_ns] = yaw
                m = LaserScan()
                m.header.frame_id = "laser_test"
                m.header.stamp = stamp
                m.angle_min, m.angle_max, m.angle_increment = -math.pi, math.pi - inc, inc
                m.range_min, m.range_max = 0.15, 12.0
                m.ranges = [8.0] * n
                scan_pub.publish(m)
            rclpy.spin_once(node, timeout_sec=0.02)
            while got:
                s = got.pop(0)
                r = np.asarray(s.ranges)
                if np.any(r < 7.9):
                    s_ns = s.header.stamp.sec * 1_000_000_000 + s.header.stamp.nanosec
                    # Estimate scan send yaw via closest scan dt: recompute from exact test origin not needed if
                    # we store sent timestamps in a dict.
                    s_yaw = sent_yaws.get(s_ns)
                    if s_yaw is not None:
                        i = int(np.argmin(abs(((beams - (math.pi - s_yaw)) + math.pi) % (2 * math.pi) - math.pi)))
                        errs.append(abs(r[i] - 2.0))
            time.sleep(0.05)
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        node.destroy_node()
        rclpy.try_shutdown()
    st = json.loads(Path("/tmp/scan_wall.json").read_text()) if Path("/tmp/scan_wall.json").exists() else {}
    return [(f"stale map->odom composed {st.get('tf_composed', 0)} of {st.get('walled_scans', 0)} scans "
             f"(err {float(np.median(errs)) if errs else -1:.3f} m)",
             st.get("tf_composed", 0) > 0 and st.get("tf_composed", 0) <= st.get("tf_exact", 0)
             and bool(errs) and float(np.median(errs)) < 0.05)]


if __name__ == "__main__":
    sys.exit(main())
