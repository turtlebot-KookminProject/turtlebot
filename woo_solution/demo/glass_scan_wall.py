#!/usr/bin/env python3
"""DEVELOPMENT ONLY: put the studio's mirror and glass walls into the LiDAR scan (people-wall emulation).

At the demo people stand in front of the mirror and the glass, so the LiDAR sees
a wall there (2026-11-16 decision: practice treats them as walls). Once
prior_room_node.py has locked the live map to the 11-06 studio map, every /scan
beam that crosses a mirror/glass wall point (`walls` of /demo/prior_room, live map
frame, 5 cm apart) is shortened to the wall distance and the scan is published on
/demo/scan_walled. In development mode (demo.sh --dev-glass-guard) both
costmaps, the collision monitor and the command guard read that topic, so the
planner and the safety stop see the wall, as they will at the demo. SLAM keeps
the raw /scan: a wall drawn from the pose estimate cannot correct that estimate,
and with a lagging transform it dragged SLAM off by 2.9-9.5 m in SIL (start D).
The saved SLAM map therefore still shows the phantom space behind the mirror.
Before the lock, or without the map->laser transform, scans pass unchanged and
/demo/scan_wall_active is false. The robot does not wait for it (2026-11-20): it explores at once and the wall
applies when the registration locks; without a lock the run goes on without the wall.
The final demo never starts this node.
"""

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener


def clip_ranges(ranges, angle_min, angle_inc, range_min, range_max, wall_xy, half_width=0.03):
    """Shorten beams that pass a wall point (laser frame) to its distance.

    Each wall point covers +-max(angle_inc/2, atan(half_width/d)) around its bearing; with
    points 5 cm apart and half_width 3 cm neighbouring points overlap, so the wall has no gaps.
    No-return values (inf, nan, < range_min) count as infinitely far. Returns (ranges, clipped beams).
    """
    r = np.asarray(ranges, dtype=np.float64).copy()
    w = np.asarray(wall_xy, dtype=np.float64).reshape(-1, 2)
    if not len(r) or not len(w):
        return r, 0
    d = np.hypot(w[:, 0], w[:, 1])
    keep = (d >= range_min) & (d <= range_max)
    d, th = d[keep], np.arctan2(w[keep, 1], w[keep, 0])
    if not len(d):
        return r, 0
    beam = angle_min + angle_inc * np.arange(len(r))
    half = np.maximum(abs(angle_inc) / 2.0, np.arctan2(half_width, d))
    diff = np.abs((beam[None, :] - th[:, None] + math.pi) % (2.0 * math.pi) - math.pi)
    wall = np.where(diff <= half[:, None], d[:, None], np.inf).min(axis=0)
    with np.errstate(invalid="ignore"):
        cur = np.where(np.isfinite(r) & (r >= range_min), r, np.inf)
    clip = wall < cur
    r[clip] = wall[clip]
    return r, int(clip.sum())


def _rot(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GlassScanWall(Node):
    def __init__(self):
        super().__init__("glass_scan_wall")
        self.out_dir = Path(self.declare_parameter("output_dir", "/tmp").value)
        scan_in = str(self.declare_parameter("scan_in", "/scan").value)
        scan_out = str(self.declare_parameter("scan_out", "/demo/scan_walled").value)
        self.walls, self.locked_at = None, None
        self.stats = dict(scans=0, walled_scans=0, clipped_beams=0, tf_exact=0, tf_composed=0, tf_latest=0, tf_failed=0, errors=0)
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(LaserScan, scan_out, qos_profile_sensor_data)
        self.active_pub = self.create_publisher(Bool, "/demo/scan_wall_active", qos_profile_sensor_data)
        self.create_subscription(String, "/demo/prior_room", self.on_room, latch)
        self.create_subscription(LaserScan, scan_in, self.on_scan, qos_profile_sensor_data)
        self.create_timer(10.0, self.save)

    def on_room(self, msg):
        try:
            data = json.loads(msg.data)
        except (TypeError, ValueError):
            return
        walls = data.get("walls") or []
        if data.get("locked") and walls:
            if self.walls is None:
                self.locked_at = time.time()
                self.get_logger().info(f"mirror/glass wall active: {len(walls)} points ({data.get('scope')})")
            self.walls = np.asarray(walls, float)[:, :2]
        else:
            self.walls = None

    def _map_laser(self, msg):
        """(R, t) of the laser in map: at the scan stamp if known, else map->odom(latest)*odom->laser(stamp), else latest.

        No waiting: the guard and the costmaps read this scan, and waiting for the transform at
        the scan stamp added ~70 ms to every scan (VM node test). When SLAM has not yet published
        map->odom for `msg.header.stamp`, composing the latest slow-changing map->odom with the
        exact odom->laser at scan time eliminates turning smear without blocking.
        """
        frame = msg.header.frame_id
        scan_stamp = rclpy.time.Time.from_msg(msg.header.stamp)
        try:
            tr = self.tf.lookup_transform("map", frame, scan_stamp)
            self.stats["tf_exact"] += 1
            return _rot(tr.transform.rotation), tr.transform.translation
        except TransformException:
            pass
        try:
            tr_mo = self.tf.lookup_transform("map", "odom", rclpy.time.Time()).transform
            tr_ol = self.tf.lookup_transform("odom", frame, scan_stamp).transform
            R_mo, R_ol = _rot(tr_mo.rotation), _rot(tr_ol.rotation)
            R = R_mo @ R_ol
            t_ol = np.array([tr_ol.translation.x, tr_ol.translation.y, tr_ol.translation.z])
            t_mo = np.array([tr_mo.translation.x, tr_mo.translation.y, tr_mo.translation.z])
            t_vec = R_mo @ t_ol + t_mo
            self.stats["tf_exact"] += 1
            self.stats["tf_composed"] += 1
            return R, SimpleNamespace(x=float(t_vec[0]), y=float(t_vec[1]), z=float(t_vec[2]))
        except TransformException:
            pass
        try:
            tr = self.tf.lookup_transform("map", frame, rclpy.time.Time())
            self.stats["tf_latest"] += 1
            return _rot(tr.transform.rotation), tr.transform.translation
        except TransformException:
            self.stats["tf_failed"] += 1
            return None

    def _laser_points(self, msg):
        got = self._map_laser(msg)
        if got is None:
            return None
        R, t = got
        pts = np.c_[self.walls, np.full(len(self.walls), t.z)] - np.array([t.x, t.y, t.z])
        return (pts @ R)[:, :2]          # map -> laser: R^T (p - t)

    def on_scan(self, msg):
        self.stats["scans"] += 1
        active = False
        if self.walls is not None:
            try:
                wl = self._laser_points(msg)
                if wl is not None:
                    r, n = clip_ranges(msg.ranges, msg.angle_min, msg.angle_increment,
                                       msg.range_min, msg.range_max, wl)
                    self.stats["walled_scans"] += 1
                    if n:
                        self.stats["clipped_beams"] += n
                        msg.ranges = r.astype(np.float32).tolist()
                    active = True
            except Exception as exc:  # noqa: BLE001 - publish an inactive status on errors
                self.stats["errors"] += 1
                self.get_logger().warn(f"scan wall skipped: {exc}", throttle_duration_sec=10.0)
        self.pub.publish(msg)
        self.active_pub.publish(Bool(data=active))

    def save(self):
        try:
            tmp = self.out_dir / "scan_wall.tmp.json"
            tmp.write_text(json.dumps(dict(
                self.stats, active=self.walls is not None, wall_points=0 if self.walls is None else len(self.walls),
                locked_at=self.locked_at)))
            tmp.replace(self.out_dir / "scan_wall.json")
        except OSError:
            pass


def main():
    rclpy.init()
    node = GlassScanWall()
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
