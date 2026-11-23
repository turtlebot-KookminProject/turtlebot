"""Mac ROS 2 translated read-pose advisor. All outputs are advisory or visualization."""

import argparse
from collections import OrderedDict, deque
import json
import math

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from std_msgs.msg import Header, String
from tf2_ros import Buffer, TransformException, TransformListener

import alternate_faces as af
from sensor_geometry import read_scan, depth_points
from object_advisor import camera_grid, matrix

BASE = "/demo/mac_object_viewpoint"
TTL = 1_000_000_000
SCAN_SKEW = 150_000_000
NS = 1_000_000_000


def ns(st):
    return st.sec * NS + st.nanosec


def plane(T):
    return np.array([*T[:2, 3], math.atan2(T[1, 0], T[0, 0])])


def ros_stamp(st):
    return Time(nanoseconds=int(st)).to_msg()


def xylist(v):
    return np.asarray(v, dtype=float).tolist()


class ViewAdvisor(Node):
    def __init__(
        self,
        depth="/oakd/stereo/image_raw",
        info="/oakd/rgb/camera_info",
        scan="/scan",
        objects="/demo/mac_compact_objects",
    ):
        super().__init__("mac_translated_viewpoint_advisor")
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.depth = OrderedDict()
        self.info = OrderedDict()
        self.scans = OrderedDict()
        self.queue = OrderedDict()
        self.history = deque(maxlen=12)
        self.exposures = deque(maxlen=4096)
        self.start = None
        self.paid = 0.0
        self.visits = 0
        self.halted = False
        self.last = 0
        self.branch = None
        self.active = None
        self.active_expiry = 0
        self.feedback = None
        self.meta = self.create_publisher(String, BASE, 5)
        self.path = self.create_publisher(RosPath, BASE + "/path", 5)
        self.create_subscription(
            Image,
            depth,
            lambda m: self.cache(self.depth, m, 8),
            qos_profile_sensor_data,
        )
        self.create_subscription(
            CameraInfo,
            info,
            lambda m: self.cache(self.info, m, 24),
            qos_profile_sensor_data,
        )
        self.create_subscription(
            LaserScan,
            scan,
            lambda m: self.cache(self.scans, m, 32),
            qos_profile_sensor_data,
        )
        self.create_subscription(String, objects, self.on_objects, 10)
        self.create_subscription(Header, BASE + "/mission_start", self.on_start, 3)
        self.create_subscription(String, BASE + "/feedback", self.on_feedback, 5)
        self.create_timer(0.035, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds

    def cache(self, cache, msg, n):
        st = ns(msg.header.stamp)
        if (
            st <= 0
            or not msg.header.frame_id
            or not -20_000_000 <= self.now() - st <= TTL
        ):
            return
        cache[st] = msg
        while len(cache) > n:
            cache.popitem(last=False)

    def emit(self, status, stamp, **data):
        self.meta.publish(
            String(
                data=json.dumps(
                    dict(
                        status=status,
                        frame_id="map",
                        source_stamp_ns=stamp,
                        expiry_ns=data.pop("expiry_ns", stamp + TTL),
                        **data,
                    ),
                    allow_nan=False,
                )
            )
        )

    def path_msg(self, stamp, points):
        path = RosPath()
        path.header.frame_id = "map"
        path.header.stamp = ros_stamp(stamp)
        for x, y, yaw in points:
            item = PoseStamped()
            item.header = path.header
            item.pose.position.x = float(x)
            item.pose.position.y = float(y)
            item.pose.orientation.z = math.sin(yaw / 2)
            item.pose.orientation.w = math.cos(yaw / 2)
            path.poses.append(item)
        self.path.publish(path)

    def on_start(self, msg):
        st = ns(msg.stamp)
        if self.start is None and st > 0 and 0 <= self.now() - st < 600 * NS:
            self.start = st

    def on_objects(self, msg):
        try:
            body = json.loads(msg.data)
            if body.get("status") != "observed":
                return
            st = body["stamp_ns"]
            if type(st) != int or st <= 0 or st <= self.last or st in self.queue:
                return
            if body.get("frame_id") != "map" or not body.get("optical_frame"):
                raise ValueError()
            if not isinstance(body["objects"], list) or len(body["objects"]) > 64:
                raise ValueError()
            for obj in body["objects"]:
                xyz = np.asarray(obj["center_base_m"], float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    raise ValueError()
                if type(obj["offer"]) != bool or type(obj["corroborated"]) != bool:
                    raise ValueError()
            self.queue[st] = body
            while len(self.queue) > 8:
                self.queue.popitem(last=False)
        except (ValueError, TypeError, KeyError):
            self.emit("refused", self.now(), reason="invalid_object_packet")

    def on_feedback(self, msg):
        # A separate navigator explicitly accepts an advisory. Silence issues no actions.
        try:
            f = json.loads(msg.data)
            st = f["stamp_ns"]
            key = f["source_stamp_ns"]
            kind = f["event"]
            if (
                not self.branch
                or key != self.branch["key"]
                or type(st) != int
                or st < key
                or not 0 <= self.now() - st <= TTL
            ):
                return
            if (
                kind == "accepted"
                and self.active == key
                and self.now() <= self.active_expiry
            ):
                self.branch["accepted"] = True
            elif kind in ("arrived", "returned", "aborted") and self.branch["accepted"]:
                if kind == "arrived" and self.branch["mode"] == "view":
                    arrival = f.get("arrival_stamp_ns")
                    if type(arrival) != int or not self.branch[
                        "issued"
                    ] <= arrival <= st - int(af.DWELL * NS):
                        self.emit(
                            "feedback_refused", key, reason="unverified_dwell_interval"
                        )
                        return
                self.feedback = (kind, st)
        except (KeyError, ValueError, TypeError):
            return

    def tf(self, parent, child, st):
        return matrix(
            self.buffer.lookup_transform(
                parent,
                child,
                Time(nanoseconds=st, clock_type=self.get_clock().clock_type),
            ).transform
        )

    def bundle(self, st, body):
        if st not in self.depth or st not in self.info:
            raise ValueError("missing_synchronized_depth_info")
        depth = self.depth[st]
        info = self.info[st]
        frame = body["optical_frame"]
        if depth.header.frame_id != frame or info.header.frame_id != frame:
            raise ValueError("camera_frame_mismatch")
        scan_st = max((s for s in self.scans if 0 <= st - s <= SCAN_SKEW), default=0)
        if not scan_st:
            raise ValueError("missing_fresh_scan")
        scan = self.scans[scan_st]
        odom = plane(self.tf("odom", "base_link", st))
        base = self.tf("map", "base_link", st)
        mount = self.tf("base_link", frame, st)
        # Express the laser acquisition in the depth-acquisition base using odometry.
        scan_T = np.linalg.inv(self.tf("odom", "base_link", st)) @ self.tf(
            "odom", scan.header.frame_id, scan_st
        )
        if abs(scan_T[2, 2] - 1) > 0.015:
            raise ValueError("nonplanar_laser")
        z, k = camera_grid(depth, info)
        if not (0 < k[0, 2] < depth.width and 0 < k[1, 2] < depth.height):
            raise ValueError("invalid_camera_center")
        s = read_scan(
            scan.ranges,
            scan.angle_min,
            scan.angle_increment,
            scan.range_min,
            scan.range_max,
            scan_T[:2, 3],
            math.atan2(scan_T[1, 0], scan_T[0, 0]),
        )
        cloud = depth_points(z, k, mount)
        if s is None or np.isfinite(s.ranges).sum() < 40 or len(cloud) < 16:
            raise ValueError("insufficient_scan_or_depth")
        return st, odom, plane(base), s, cloud, scan_st

    def verified_grid(self, bundle, entry, entry_stamp):
        hist = af.RecentGrid()
        q = bundle[1]
        pose = np.r_[af.local(entry, q[:2]), af.wrap(q[2] - entry[2])]
        before = [x for x in self.history if x[0] < entry_stamp]
        prefix = []
        for sec in (3, 2, 1):
            if before:
                nearest = min(
                    before, key=lambda x: abs(x[0] - (entry_stamp - sec * NS))
                )
                if abs(nearest[0] - (entry_stamp - sec * NS)) <= 0.18 * NS:
                    prefix.append(nearest)
        for old in prefix + [x for x in self.history if x[0] >= entry_stamp]:
            age = (bundle[0] - old[0]) / NS
            if not 0 < age <= 8.0:
                continue
            oldq = old[1]
            rel = np.r_[af.local(entry, oldq[:2]), af.wrap(oldq[2] - entry[2])]
            hist.update((old[0] - entry_stamp) / NS, rel, old[3], old[4])
        grid = hist.update((bundle[0] - entry_stamp) / NS, pose, bundle[3], bundle[4])
        return pose, grid

    def deliver(self, b, src, pose, path, yaw, mode, reserve):
        st, _, mapbase, _, _, scan_st = src

        def world(p):
            return af.fixed(mapbase, af.local(pose, p))

        mapyaw = float(af.wrap(mapbase[2] + yaw - pose[2]))
        points = []
        prev = mapbase[:2]
        for i, p in enumerate(path):
            xy = world(p)
            a = mapyaw if i == len(path) - 1 else af.heading(xy - prev)
            points.append([*xylist(xy), float(a)])
            prev = xy
        expiry = min(st, scan_st) + TTL
        if not points or not st <= self.now() <= expiry:
            self.emit("refused", st, reason="expired_after_planning")
            return False
        reverse = (
            [xylist(world(p)) for p in reversed(b["trail"] + path[:-1])]
            if mode in ("view", "stage")
            else []
        )
        data = dict(
            expiry_ns=expiry,
            scan_stamp_ns=scan_st,
            mode=mode,
            path_map_xyyaw=points,
            goal_map_xyyaw=points[-1],
            target_center_map_xy=xylist(world(b["center"])),
            return_map_xy=reverse,
            entry_map_xyyaw=[
                *xylist(world(np.zeros(2))),
                float(af.wrap(mapbase[2] - pose[2])),
            ],
            roundtrip_reserve_s=reserve,
            branch_entry_stamp_ns=b["start"],
            mission_visits=self.visits + int(self.branch is None),
            mission_spent_s=self.paid,
            dwell_s=af.DWELL if mode == "view" else 0.0,
        )
        self.emit("proposed", st, **data)
        self.path_msg(st, points)
        self.active = st
        self.active_expiry = expiry
        b.update(key=st, leg=path, goal_yaw=yaw, mode=mode, accepted=False, issued=st)
        return True

    def plan(self, b, src, new):
        st = src[0]
        pose, grid = self.verified_grid(src, b["entry"], b["start"])
        elapsed = (st - b["start"]) / NS
        remaining = min(
            b["budget"] - elapsed, 600 - af.RESERVE - (st - self.start) / NS
        )
        if remaining <= 0:
            raise ValueError("time_cap")
        a = (
            None
            if b.get("retreat") is not None or b["views"] >= 2
            else af.choose(
                b["center"],
                b["axis"],
                b["seen"],
                pose,
                grid,
                b["trail"],
                remaining,
                not b["staged"] and not b["views"],
            )
        )
        if a:
            mode = "stage" if a["stage"] else "view"
            return self.deliver(
                b, src, pose, a["path"], a["yaw"], mode, a["roundtrip_reserve"]
            )
        if new:
            raise ValueError("no_affordable_connected_unseen_view")
        if "retreat" not in b:
            b["retreat"] = list(reversed(b["trail"][:-1]))
        retreat = b["retreat"]
        while len(retreat) > 1 and np.linalg.norm(retreat[0] - pose[:2]) < 0.05:
            retreat.pop(0)
        if not retreat:
            raise ValueError("no_return_path")
        cost = af.path_price(pose, retreat, 0.0)
        if cost > remaining:
            raise ValueError("return_budget")
        delta = af.local(pose, retreat[0])
        dist = np.linalg.norm(delta)
        if not grid.segment([0.0, 0.0], [0.0, 0.0]):
            raise ValueError("return_origin_unknown")
        # The frozen drive() turns first and senses in the direction of travel. Ask
        # for that in-place turn separately if the viewing scan cannot verify the corridor.
        if dist > 0.012:
            direction = af.heading(delta)
            if abs(direction) > 0.08:
                return self.deliver(
                    b,
                    src,
                    pose,
                    [pose[:2]],
                    af.wrap(pose[2] + direction),
                    "return_align",
                    cost,
                )
        prior = np.zeros(2)
        clear = True
        for pt in retreat:
            dest = af.local(pose, pt)
            if not grid.segment(prior, dest):
                clear = False
                break
            prior = dest
        if clear:
            return self.deliver(b, src, pose, retreat, 0.0, "return", cost)
        if dist < 0.012:
            raise ValueError("return_clearance_or_unknown")
        step = delta * min(1.0, 0.22 / dist)
        if not grid.segment([0.0, 0.0], step):
            raise ValueError("return_clearance_or_unknown")
        return self.deliver(
            b, src, pose, [af.fixed(pose, step)], pose[2], "return_step", cost
        )

    def consume(self, src, body):
        st, q, _, scan, cloud, _ = src
        if self.branch and self.feedback:
            kind, ack = self.feedback
            b = self.branch
            if st >= ack:
                self.feedback = None
                if st - ack > TTL:
                    raise ValueError("stale_feedback")
                if kind == "aborted":
                    self.halted = True
                    raise ValueError("executor_aborted")
                pose = np.r_[af.local(b["entry"], q[:2]), af.wrap(q[2] - b["entry"][2])]
                if (
                    np.linalg.norm(pose[:2] - b["leg"][-1]) > 0.12
                    or abs(af.wrap(pose[2] - b["goal_yaw"])) > 0.15
                ):
                    self.halted = True
                    raise ValueError("arrival_pose_mismatch")
                if kind == "returned" and b["mode"] == "return":
                    self.paid += (st - b["start"]) / NS
                    self.branch = None
                    self.emit("returned", st)
                    return
                if kind != "arrived" or b["mode"] == "return":
                    raise ValueError("feedback_phase_mismatch")
                if b["mode"] == "view" and (ack - b["issued"]) / NS < af.DWELL:
                    raise ValueError("dwell_incomplete")
                if b["mode"] in ("return_align", "return_step"):
                    self.plan(b, src, False)
                    return
                b["trail"].extend(b["leg"])
                if b["mode"] == "stage":
                    b["staged"] = True
                else:
                    b["views"] += 1
                    b["seen"].append(af.heading(pose[:2] - b["center"]))
                    rel = af.local(pose, b["center"])
                    hits = (
                        (np.linalg.norm(cloud[:, :2] - rel, axis=1) < 0.78)
                        & (cloud[:, 2] > 0.075)
                        & (cloud[:, 2] < 0.95)
                    )
                    if hits.sum() < 12:
                        b["views"] = 2
                self.plan(b, src, False)
        for ob in body["objects"]:
            center = np.asarray(ob["center_base_m"][:2], float)
            xy = af.fixed(q, center)
            if ob["offer"] and ob["corroborated"] and self.branch is None:
                if self.start is None:
                    raise ValueError("missing_mission_start")
                if self.visits >= af.MAX_VISITS or self.halted:
                    raise ValueError("visit_limit_or_halted")
                self.paid += 0.15
                budget = min(
                    af.VISIT_CAP,
                    af.MISSION_CAP - self.paid,
                    600 - af.RESERVE - (st - self.start) / NS,
                )
                if budget <= 0 or st < self.start:
                    raise ValueError("mission_budget")
                seen = [af.heading(-center)] + [
                    af.wrap(a - q[2])
                    for p, a in self.exposures
                    if np.linalg.norm(xy - p) <= 0.55
                ]
                b = dict(
                    start=st,
                    entry=q.copy(),
                    center=center,
                    axis=af.axis_angle(scan, center),
                    seen=seen,
                    trail=[np.zeros(2)],
                    views=0,
                    staged=False,
                    budget=budget,
                )
                if self.plan(b, src, True):
                    self.branch = b
                    self.visits += 1
            self.exposures.append((xy, af.heading(q[:2] - xy)))

    def tick(self):
        now = self.now()
        if self.active and (now > self.active_expiry or now < self.active):
            self.path_msg(self.active, [])
            self.emit(
                "expired",
                self.active,
                reason="advisory_ttl",
                expiry_ns=self.active_expiry,
            )
            if self.branch and not self.branch["accepted"]:
                if self.branch["start"] != self.branch["key"]:
                    self.halted = True
                self.branch = None
            self.active = None
        if self.branch and (now - self.branch["start"]) / NS > self.branch["budget"]:
            self.emit("refused", self.branch["key"], reason="branch_budget_elapsed")
            self.halted = True
            self.branch = None
            self.feedback = None
        if not self.queue:
            return
        st = min(self.queue)
        body = self.queue[st]
        if st <= self.last or not 0 <= now - st <= TTL:
            self.queue.pop(st)
            self.emit("refused", st, reason="stale_or_future_source")
            return
        try:
            src = self.bundle(st, body)
        except (ValueError, TransformException, np.linalg.LinAlgError, cv2.error) as e:
            # Allow bounded transport reorder. No use of newer scans, prior calibration, or latest TF.
            if now - st < 0.80 * NS:
                return
            self.queue.pop(st)
            self.last = st
            self.emit("refused", st, reason=str(e))
            return
        self.queue.pop(st)
        self.last = st
        try:
            self.consume(src, body)
        except (ValueError, cv2.error) as e:
            if self.branch:
                self.halted = True
                self.branch = None
                self.feedback = None
            self.emit("refused", st, reason=str(e))
        self.history.append(src)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n, d in [
        ("depth", "/oakd/stereo/image_raw"),
        ("info", "/oakd/rgb/camera_info"),
        ("scan", "/scan"),
        ("objects", "/demo/mac_compact_objects"),
    ]:
        p.add_argument("--" + n, default=d)
    a, ros = p.parse_known_args()
    rclpy.init(args=ros)
    node = ViewAdvisor(**vars(a))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
