#!/usr/bin/env python3
"""Command relay: by default Nav2 and explorer recovery commands go straight to the robot.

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
  operator_events.jsonl (in the run_dir parameter's folder) gets one line per estop on/off change.
  /demo/guard_state   JSON for the dashboard, console and autopilot, 2 Hz (glass_wall: wall currently on the
                      scan; radial/front: LiDAR clearance from base_link, metres)

radial (nearest LiDAR return from the robot centre) and front (nearest return ahead within +-0.20 m) are measured
here as demo_guard.py did, for reporting only: they never stop a command. The autopilot uses radial to tell
tight from roomy space in its recovery (straight reverse vs. trail reverse) and for abeam glances (>= 0.32 m);
without it both were off after the guard was removed. Older than 1 s -> null, so stale values are never used.

The run-local reverse_scan_guard option requires fresh raw scan evidence
before passing a slow reverse and sends zero if evidence expires during it.
"""
import json
import math
import time
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Time as Stamp
from geometry_msgs.msg import TwistStamped
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformListener

RECOVERY_HOLD_S = 0.3
GLASS_WALL_FRESH_S = 0.5
SCAN_FRESH_S = 1.0
FRONT_HALF_WIDTH = 0.20
REAR_HALF_WIDTH = 0.22


def scan_clearance(ranges, angle_min, angle_increment, range_min, range_max, tx=0.0, ty=0.0, yaw=0.0,
                   half_width=FRONT_HALF_WIDTH):
    """(front, radial) in metres from base_link for a scan whose frame sits at (tx, ty, yaw) in base_link.

    radial: nearest valid return from the robot centre. front: nearest return ahead inside +-half_width.
    inf when there is none.
    """
    front = radial = math.inf
    for i, r in enumerate(ranges):
        if not (math.isfinite(r) and range_min <= r <= range_max):
            continue
        a = angle_min + i * angle_increment + yaw
        x, y = tx + r * math.cos(a), ty + r * math.sin(a)
        radial = min(radial, math.hypot(x, y))
        if x > 0 and abs(y) < half_width:
            front = min(front, x)
    return front, radial


def scan_rear_clearance(ranges, angle_min, angle_increment, range_min, range_max, tx=0.0, ty=0.0, yaw=0.0,
                        half_width=REAR_HALF_WIDTH):
    """Nearest valid return behind base_link inside +-half_width (metres), or inf when none."""
    rear = math.inf
    for i, r in enumerate(ranges):
        if not (math.isfinite(r) and range_min <= r <= range_max):
            continue
        a = angle_min + i * angle_increment + yaw
        x, y = tx + r * math.cos(a), ty + r * math.sin(a)
        if x < 0 and abs(y) < half_width:
            rear = min(rear, -x)
    return rear


def _metres(v):
    return None if v is None or not math.isfinite(v) else round(v, 3)


class Relay(Node):
    def __init__(self):
        super().__init__("demo_relay")
        self.reverse_scan_guard = self.declare_parameter("reverse_scan_guard", False).value
        self.recovery_swept_handoff = self.declare_parameter("recovery_swept_handoff", False).value
        if self.recovery_swept_handoff:
            self.reverse_veto = self.create_publisher(Stamp, "/demo/recovery_reverse_veto", 10)
            self.recovery_stamp = None
        if self.reverse_scan_guard or self.recovery_swept_handoff:
            import reverse_scan
            self.reverse_scan = reverse_scan
            self.reverse_evidence = ("no_scan", -math.inf)
            self.last_reverse_stamp_ns = 0
            self.reverse_blocked = ""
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
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.clearance = (None, None, None, -math.inf)   # front, radial, rear, monotonic time
        self._last_state_pub = -math.inf
        scan_topic = str(self.declare_parameter("scan_topic", "/scan").value)
        self.create_subscription(LaserScan, scan_topic, self.on_scan, qos_profile_sensor_data)
        self.estop = False
        run_dir = self.declare_parameter("run_dir", "").value
        self.events = Path(run_dir) / "operator_events.jsonl" if run_dir else None
        self.last_recovery = 0.0
        self.command, self.source, self.forwarded = [0.0, 0.0], None, 0
        self.create_timer(0.5, self.publish_state)
        if self.reverse_scan_guard or self.recovery_swept_handoff:
            self.create_timer(0.05, self.check_reverse)
            self.log_event("reverse_scan_guard_enabled" if self.reverse_scan_guard else "recovery_swept_handoff_enabled")

    def forward(self, msg, source):
        now = time.monotonic()
        if source == "recovery":
            self.last_recovery = now
        elif now - self.last_recovery < RECOVERY_HOLD_S:
            return
        if self.estop:
            return
        if self.recovery_swept_handoff and source == "recovery":
            self.recovery_stamp = msg.header.stamp
        if self.reverse_scan_guard or (self.recovery_swept_handoff and source == "recovery"):
            reason = self.reverse_reason(msg, now)
            if reason != self.reverse_blocked:
                self.log_event("reverse_scan_hold" if reason else "reverse_scan_hold_end",
                               reason=reason, input_source=source, requested_v=msg.twist.linear.x)
                self.reverse_blocked = reason
            if reason:
                self.source = source
                self.stop_reverse()
                return
        msg.header.stamp = self.get_clock().now().to_msg()
        self.out.publish(msg)
        self.command, self.source = [msg.twist.linear.x, msg.twist.angular.z], source
        self.forwarded += 1

    def on_scan(self, msg):
        try:
            tr = self.tf.lookup_transform("base_link", msg.header.frame_id, Time()).transform
        except Exception:
            if self.reverse_scan_guard or self.recovery_swept_handoff:
                self.reverse_evidence = ("scan_tf", -math.inf)
                self.check_reverse()
            return
        if self.reverse_scan_guard or self.recovery_swept_handoff:
            # scan->base_link is the rigid sensor mount. Do not refresh an
            # old acquisition by treating its DDS delivery time as its stamp.
            stamp = msg.header.stamp
            stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
            age = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
            if stamp_ns <= 0 or not 0 <= age < self.reverse_scan.SCAN_TTL:
                self.reverse_evidence = ("scan_age", -math.inf)
            elif stamp_ns <= self.last_reverse_stamp_ns:
                # Never re-authorize on a duplicate or out-of-order clear scan.
                self.reverse_evidence = ("scan_order", -math.inf)
            else:
                self.last_reverse_stamp_ns = stamp_ns
                until = time.monotonic() + self.reverse_scan.SCAN_TTL - age
                self.reverse_evidence = (self.reverse_scan.rear_scan_reason(
                    msg, tr, max_gap_m=0.025, max_unknown_ratio=0.15), until)
            self.check_reverse()
            if not all(math.isfinite(x) for x in (msg.angle_min, msg.angle_increment)):
                return
        q = tr.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        front, radial = scan_clearance(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                                       msg.range_max, tr.translation.x, tr.translation.y, yaw)
        rear = scan_rear_clearance(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                                   msg.range_max, tr.translation.x, tr.translation.y, yaw)
        now_mono = time.monotonic()
        self.clearance = (front, radial, rear, now_mono)
        if ((self.command[0] < 0 and rear < 0.30) or (self.command[0] > 0 and front < 0.35)) and now_mono - self._last_state_pub >= 0.1:
            self.publish_state()

    def reverse_reason(self, msg, now):
        v, w = msg.twist.linear, msg.twist.angular
        if v.x >= 0:
            return ""
        if (msg.header.frame_id != "base_link" or not -self.reverse_scan.MAX_REVERSE <= v.x < 0
                or not abs(w.z) <= self.reverse_scan.MAX_TURN or any((v.y, v.z, w.x, w.y))):
            return "unsupported_reverse"
        reason, until = self.reverse_evidence
        return reason or ("scan_age" if now >= until else "")

    def check_reverse(self):
        if self.command[0] < 0 and (self.reverse_scan_guard or self.source == "recovery"):
            reason, until = self.reverse_evidence
            if reason or time.monotonic() >= until:
                self.reverse_blocked = reason or "scan_age"
                self.log_event("reverse_scan_hold", reason=self.reverse_blocked,
                               input_source=self.source, requested_v=self.command[0])
                self.stop_reverse()

    def stop_reverse(self):
        self.stop()
        if self.recovery_swept_handoff and self.source == "recovery" and self.recovery_stamp is not None:
            self.reverse_veto.publish(self.recovery_stamp)

    def stop(self):
        stop = TwistStamped()
        stop.header.stamp = self.get_clock().now().to_msg()
        stop.header.frame_id = "base_link"
        self.out.publish(stop)
        self.command = [0.0, 0.0]

    def log_event(self, event, **fields):
        if self.events is None:
            return
        try:
            with self.events.open("a") as f:
                f.write(json.dumps(dict(time=time.time(), event=event, source="relay", **fields)) + "\n")
        except OSError as exc:
            self.get_logger().warning(f"operator_events.jsonl: {exc}", throttle_duration_sec=30)

    def on_estop(self, msg):
        if msg.data != self.estop:
            self.log_event("estop" if msg.data else "estop_release", command_before=self.command,
                           source_before=self.source, forwarded=self.forwarded)
            self.get_logger().warning("ESTOP ON" if msg.data else "ESTOP released")
        self.estop = msg.data
        if self.estop:
            self.stop()
        self.publish_state()

    def publish_state(self):
        active, received = self.glass_wall
        front, radial, rear, at = self.clearance
        now_mono = time.monotonic()
        if now_mono - at > SCAN_FRESH_S:
            front = radial = rear = None
        self._last_state_pub = now_mono
        self.state_pub.publish(String(data=json.dumps({
            "utc": time.time(), "active": not self.estop,
            "blocked": "estop" if self.estop else (self.reverse_blocked if self.reverse_scan_guard or
                       (self.recovery_swept_handoff and self.source == "recovery") else ""),
            "estop": self.estop, "command": self.command, "source": self.source,
            "published_nonzero": self.forwarded, "guard": "reverse_scan" if self.reverse_scan_guard else (
                "recovery_swept_handoff" if self.recovery_swept_handoff else "none (relay only)"),
            "glass_wall": bool(active and now_mono - received <= GLASS_WALL_FRESH_S),
            "front": _metres(front), "radial": _metres(radial), "rear": _metres(rear)})))


def main():
    from rclpy.executors import ExternalShutdownException

    rclpy.init()
    node = Relay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
