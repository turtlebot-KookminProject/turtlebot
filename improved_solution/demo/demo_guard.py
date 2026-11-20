#!/usr/bin/env python3
"""Laptop-side command guard for the autonomous demo.

Nav2 output (/demo/nav_cmd) -> automatic checks -> /cmd_vel (TwistStamped).
There is no 15-second operator lease: motion is allowed only while the mission
is running (/mission/stop latched false) and no emergency stop is latched.
Create3 additionally stops by itself 0.5 s after the last /cmd_vel message,
so a frozen laptop or a pulled LAN cable also stops the robot.

Dead-end recovery (2026-11-16): /demo/recovery_cmd from the autopilot takes
precedence over Nav2 while it is fresh. It is the only source allowed to
reverse (>= -max_reverse), with a rear LiDAR clearance check; bumps do not
block reversing away, cliff/stall/wheel-drop/Create3 backup-limit do. Without
room to turn its rotation is dropped and it reverses straight.
"""

import json
import math
import os
from pathlib import Path
import select
import subprocess
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from rclpy.time import Time
from sensor_msgs.msg import BatteryState, LaserScan
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformListener

try:
    from irobot_create_msgs.msg import DockStatus, HazardDetectionVector, WheelStatus
except ImportError:  # pragma: no cover - only on machines without Create3 messages
    DockStatus = HazardDetectionVector = WheelStatus = None

BLOCKING_HAZARDS = {0: "backup limit", 1: "bump", 2: "cliff", 3: "stall", 4: "wheel drop"}
FORWARD_HAZARDS = ("bump", "cliff", "stall", "wheel drop")
REVERSE_HAZARDS = ("backup limit", "cliff", "stall", "wheel drop")


def limit(v, w, max_v, max_w):
    """Scale both axes together so the commanded arc is preserved."""
    scale = max(1.0, abs(v) / max_v if max_v > 0 else math.inf,
                abs(w) / max_w if max_w > 0 else math.inf)
    return v / scale, w / scale


class DemoGuard(Node):
    def __init__(self):
        super().__init__("demo_guard")
        p = {
            "full_speed": False, "accept_no_cliff": False, "run_dir": "",
            "max_linear": 0.30, "max_angular": 0.5, "command_timeout": 0.35,
            "sensor_timeout": 0.5, "max_header_age": 0.6, "front_stop": 0.25,
            "front_stop_per_speed": 0.6, "front_half_width": 0.20,
            "turn_clearance": 0.19, "min_battery": 0.15, "require_mission": True,
            "require_glass_wall": False,
            "hazard_hold": 2.0, "publish_rate": 20.0,
            "max_reverse": 0.08, "recovery_max_angular": 0.3, "rear_stop": 0.25,
            "rear_stop_per_speed": 0.6,
        }
        for k, v in p.items():
            self.declare_parameter(k, v)
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.cfg = {k: g(k) for k in p}
        full = self.cfg['full_speed']
        if full != self.cfg['accept_no_cliff'] or not 0 < self.cfg['max_linear'] <= (0.46 if full else 0.306):
            raise ValueError('speed outside the acknowledged Create3 tier')
        self.lease = None
        self.lease_ready = self.lease_failed = False
        self.last_pulse = 0.
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.s = {"stop": True, "estop": False, "armed_manual": False}
        self.cmd = None
        self.recovery = None
        self.source = "nav2"
        self.hazard_until = 0.0
        self.hazard_name = ""
        self.out = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.state_pub = self.create_publisher(String, "/demo/guard_state", latch)
        self.create_subscription(TwistStamped, "/demo/nav_cmd", self.on_cmd, 10)
        self.create_subscription(TwistStamped, "/demo/recovery_cmd",
                                 lambda m: setattr(self, "recovery", (m, time.monotonic())), 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        if self.cfg["require_glass_wall"]:
            self.create_subscription(Bool, "/demo/scan_wall_active",
                                     lambda m: self.s.update(glass_wall=(m.data, time.monotonic())),
                                     qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Bool, "/mission/stop", lambda m: self.s.update(stop=m.data), latch)
        self.create_subscription(Bool, "/demo/estop", lambda m: self.s.update(estop=m.data), latch)
        self.create_subscription(Bool, "/demo/arm", lambda m: self.s.update(armed_manual=m.data), latch)
        best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT,
                          durability=DurabilityPolicy.VOLATILE)
        for qos in (latch, best):
            self.create_subscription(BatteryState, "/battery_state", self.on_battery, qos)
            if DockStatus is not None:
                self.create_subscription(DockStatus, "/dock_status",
                                         lambda m: self.s.update(docked=m.is_docked, docked_t=time.monotonic()), qos)
                self.create_subscription(WheelStatus, "/wheel_status",
                                         lambda m: self.s.update(wheels=m.wheels_enabled), qos)
        if HazardDetectionVector is not None:
            self.create_subscription(HazardDetectionVector, "/hazard_detection", self.on_hazard,
                                     qos_profile_sensor_data)
        self.was_active = False
        self.zero_until = 0.0
        self.last_report = 0.0
        self.counters = {"published_nonzero": 0, "blocked_ticks": 0}
        self.create_timer(1.0 / self.cfg["publish_rate"], self.tick)

    # --- inputs -----------------------------------------------------------
    def on_cmd(self, msg):
        self.cmd = (msg, time.monotonic())

    def on_battery(self, msg):
        if math.isfinite(msg.percentage):
            self.s.update(battery=msg.percentage, battery_t=time.monotonic())

    def on_odom(self, msg):
        t = msg.twist.twist
        self.s["odom"] = (msg.header.stamp, time.monotonic(), t.linear.x, t.angular.z)

    def on_hazard(self, msg):
        for d in msg.detections:
            name = BLOCKING_HAZARDS.get(int(d.type))
            if name:
                self.hazard_until = time.monotonic() + self.cfg["hazard_hold"]
                self.hazard_name = name

    def on_scan(self, msg):
        try:
            tr = self.tf.lookup_transform("base_link", msg.header.frame_id, Time()).transform
        except Exception:
            self.s["scan"] = (msg.header.stamp, time.monotonic(), None, None)
            return
        q = tr.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        front, radial, rear = math.inf, math.inf, math.inf
        half = self.cfg["front_half_width"]
        for i, r in enumerate(msg.ranges):
            if not (math.isfinite(r) and msg.range_min <= r <= msg.range_max):
                continue
            a = msg.angle_min + i * msg.angle_increment + yaw
            x = tr.translation.x + r * math.cos(a)
            y = tr.translation.y + r * math.sin(a)
            radial = min(radial, math.hypot(x, y))
            if x > 0 and abs(y) < half:
                front = min(front, x)
            elif x < 0 and abs(y) < half:
                rear = min(rear, -x)
        self.s["scan"] = (msg.header.stamp, time.monotonic(), front, radial)
        self.s["rear"] = rear

    # --- decision ---------------------------------------------------------
    def age(self, stamp):
        return self.get_clock().now().nanoseconds * 1e-9 - (stamp.sec + stamp.nanosec * 1e-9)

    def reason(self, v, w, now, source="nav2"):
        c = self.cfg
        if self.s["estop"]:
            return "emergency stop latched (console)"
        if c["require_mission"] and self.s["stop"]:
            return "mission not running"
        if not c["require_mission"] and not self.s["armed_manual"]:
            return "manual mode not armed"
        if c["require_glass_wall"]:
            active, received = self.s.get("glass_wall", (False, 0.0))
            if not active or now - received > c["sensor_timeout"]:
                return "glass wall not active or stale"
        cmd = self.recovery if source == "recovery" else self.cmd
        if cmd is None or now - cmd[1] > c["command_timeout"]:
            return "Nav2 command stale/absent" if source == "nav2" else "recovery command stale"
        for key in ("scan", "odom"):
            if key not in self.s or now - self.s[key][1] > c["sensor_timeout"]:
                return key + " stale/absent"
            if not -0.15 <= self.age(self.s[key][0]) <= c["max_header_age"]:
                return key + " header time not current (clock sync?)"
        if self.s["scan"][2] is None:
            return "scan->base_link TF unavailable"
        if "battery" not in self.s or now - self.s.get("battery_t", 0) > 60:
            return "battery unknown"
        if self.s["battery"] < c["min_battery"]:
            return "battery low"
        if self.s.get("docked", None) is not False:
            return "docked or dock status unknown"
        if self.s.get("wheels", None) is not True:
            return "wheels disabled or unknown"
        if (count := self.count_publishers(self.out.topic_name) - 1) > 0:
            return f"{count} other {self.out.topic_name} publisher(s)"
        _, _, mv, mw = self.s["odom"]
        if abs(mv) > c["max_linear"] + (0.12 if c["max_linear"] <= 0.25 else 0.03) or abs(mw) > c["max_angular"] + 0.6:
            return "measured speed above limit"
        if v < 0 and (source != "recovery" or v < -c["max_reverse"] - 1e-9):
            return "reverse disabled"
        front, radial = self.s["scan"][2], self.s["scan"][3]
        if now < self.hazard_until and v > 0 and self.hazard_name in FORWARD_HAZARDS:
            return f"hazard: {self.hazard_name}"
        if now < self.hazard_until and v < 0 and self.hazard_name in REVERSE_HAZARDS:
            return f"hazard: {self.hazard_name}"
        if v < 0 and self.s.get("rear", math.inf) < c["rear_stop"] + c["rear_stop_per_speed"] * -v:
            return f"rear clearance {self.s['rear']:.2f} m"
        if v > 0 and front < c["front_stop"] + c["front_stop_per_speed"] * v:
            return f"front clearance {front:.2f} m"
        if abs(w) > 1e-3 and radial < c["turn_clearance"]:
            return f"turn clearance {radial:.2f} m"
        return ""

    def record_override(self, **update):
        path = Path(self.cfg['run_dir']) / 'run_args.json'
        data = json.loads(path.read_text()); data.setdefault('override', {}).update(update)
        tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(path)

    def end_lease(self):
        if self.lease is None:
            return
        p, self.lease = self.lease, None
        p.stdin.close()
        # EOF releases even after guard shutdown; the remote end also times out.
        lines = p.stdout.read().splitlines(); rc = p.wait()
        restored = next((s.split()[1] for s in lines if s.startswith('RESTORED ')), None)
        self.lease_ready = False
        self.record_override(restored=restored, release_rc=rc)
        if not restored or rc:
            self.lease_failed = True
            self.get_logger().error('Create3 override restoration not verified; inspect before reuse')

    def speed_authorized(self, now):
        if not self.cfg['full_speed']:
            return True
        if self.s['stop'] or self.s['estop']:
            self.end_lease(); return False
        if self.lease_failed:
            return False
        if self.lease is None:
            flags = ['--create3-full-speed', '--accept-no-cliff-safety']
            script = str(Path(__file__).parent / 'wireless/robot_demo.bash')
            if os.environ.get('TB4_SPEED_SIL') == '1':
                cmd = ['bash', script, 'speed-lease', 'sil', *flags]
            elif os.environ.get('TB4_WIRELESS_SPEED') == '1':
                host = os.environ.get('TB4_ROBOT_ADDR')
                cmd = ['ssh', '-T', '-oBatchMode=yes', '-oConnectTimeout=5', '-oServerAliveInterval=2',
                       '-oServerAliveCountMax=2', *(['-o', 'Hostname='+host] if host else []), 'tb4',
                       'bash', '~/tb4_demo_wireless/robot_demo.bash', 'speed-lease', 'wireless', *flags]
            else:
                cmd = ['bash', script, 'speed-lease', 'wired', *flags]
            self.lease = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          text=True, start_new_session=True)
        p = self.lease
        if p.poll() is not None:
            self.lease_failed = True; self.end_lease(); return False
        if not self.lease_ready and select.select([p.stdout], [], [], 0)[0]:
            msg = p.stdout.readline().strip().split()
            if len(msg) == 2 and msg[0] == 'READY':
                self.record_override(previous=msg[1], applied='full', restored=None)
                self.lease_ready = True
        if self.lease_ready and now - self.last_pulse > .4:
            try:
                p.stdin.write('keep\n'); p.stdin.flush(); self.last_pulse = now
            except BrokenPipeError:
                self.lease_failed = True; self.end_lease(); return False
        return self.lease_ready

    def tick(self):
        now = time.monotonic()
        v = w = 0.0
        c = self.cfg
        rec = self.recovery is not None and now - self.recovery[1] <= c["command_timeout"]
        self.source = "recovery" if rec else "nav2"
        cmd = self.recovery if rec else self.cmd
        if cmd is not None:
            t = cmd[0].twist
            v, w = t.linear.x, t.angular.z
            if not all(math.isfinite(x) for x in (v, w)):
                v = w = math.nan
        if not math.isfinite(v):
            v = w = 0.0
        elif rec:
            v = min(max(v, -c["max_reverse"]), c["max_linear"])
            w = min(max(w, -c["recovery_max_angular"]), c["recovery_max_angular"])
            radial = self.s.get("scan", (None, None, None, None))[3]
            if abs(w) > 1e-3 and radial is not None and radial < c["turn_clearance"] and v < 0:
                w = 0.0   # no room to turn: reverse straight back along the way in
        else:
            v, w = limit(v, w, c["max_linear"], c["max_angular"])
        why = self.reason(v, w, now, self.source)
        if not self.speed_authorized(now):
            why = "full-speed lease inactive"
        if why:
            # Rotation in place stays allowed when only the forward path is short.
            if why.startswith(("front clearance", "hazard")) and abs(w) > 1e-3 and \
                    self.s["scan"][3] is not None and self.s["scan"][3] >= self.cfg["turn_clearance"]:
                v = 0.0
            else:
                v = w = 0.0
            self.counters["blocked_ticks"] += 1
            if not self.s["stop"]:
                self.counters["mission_blocked_ticks"] = self.counters.get("mission_blocked_ticks", 0) + 1
        active = not self.s["stop"] or (not self.cfg["require_mission"] and self.s["armed_manual"])
        if active or self.was_active:
            # Publish while active and for 2 s after, then go silent so teleop
            # or undocking before the start signal is not overridden.
            if self.was_active and not active:
                self.zero_until = now + 2.0
            if active or now < self.zero_until:
                msg = TwistStamped()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "base_link"
                msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
                self.out.publish(msg)
                if abs(v) > 1e-3 or abs(w) > 1e-3:
                    self.counters["published_nonzero"] += 1
        self.was_active = active
        if now - self.last_report > 0.5:
            self.last_report = now
            scan = self.s.get("scan")
            rear = self.s.get("rear")
            report = dict(utc=time.time(), active=active, blocked=why, command=[v, w], source=self.source,
                          rear=None if rear is None or math.isinf(rear) else round(rear, 3),
                          battery=self.s.get("battery"), docked=self.s.get("docked"),
                          wheels=self.s.get("wheels"), estop=self.s["estop"],
                          mission_stop=self.s["stop"],
                          front=None if not scan or scan[2] is None or math.isinf(scan[2]) else round(scan[2], 3),
                          radial=None if not scan or scan[3] is None or math.isinf(scan[3]) else round(scan[3], 3),
                          **self.counters)
            if self.cfg['run_dir'] and active:
                (Path(self.cfg['run_dir']) / 'guard_counts.json').write_text(json.dumps(self.counters))
            self.state_pub.publish(String(data=json.dumps(report)))


def main():
    rclpy.init()
    node = DemoGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            for _ in range(3):
                z = TwistStamped()
                z.header.stamp = node.get_clock().now().to_msg()
                z.header.frame_id = "base_link"
                node.out.publish(z)
        except Exception:
            pass
        node.end_lease()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
