#!/usr/bin/env python3
"""Registers the live SLAM map to the 11-06 studio map and publishes the room restriction.

/map (live, start pose = origin) -> every `period` s, when the map changed ->
prior_room.PriorRoom.register -> RoomLock (2 agreeing good results) ->
  /demo/prior_room          String JSON (latched): locked, transform live->studio, history,
                            room boundary in live-map coordinates (for the dashboard), scope,
                            walls = glass/mirror wall points (scope glass) in live-map coordinates
  /demo/prior_room_marker   Marker LINE_LIST of the room boundary (RViz)
  <output_dir>/prior_room.json
The autopilot filters exploration goals with it; Nav2 and SLAM are untouched.
Development only: started by `demo.sh start --dev-glass-guard`, never in the final demo.
SIL test hook: `fixed_transform` "x y yaw" (start pose in the prior frame) locks at once
without registration, to test the wall emulation apart from registration.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from visualization_msgs.msg import Marker

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prior_room import PriorRoom, RoomLock, grid_points  # noqa: E402


class PriorRoomNode(Node):
    def __init__(self):
        super().__init__("prior_room")
        here = Path(__file__).resolve().parent
        self.prior_dir = Path(self.declare_parameter("prior_dir", str(here / "prior")).value)
        self.out = Path(self.declare_parameter("output_dir", "/tmp").value)
        self.period = float(self.declare_parameter("period", 8.0).value)
        self.locked_period = float(self.declare_parameter("locked_period", 60.0).value)
        self.scope = str(self.declare_parameter("scope", "glass").value)
        self.room = PriorRoom(self.prior_dir, scope=self.scope)
        self.walls = self.room.wall_points(0.05)
        fixed = str(self.declare_parameter("fixed_transform", "").value).split()
        self.lock = RoomLock(self.room)
        self.map, self.map_seen, self.last_run = None, 0, 0.0
        self.boundary = self._boundary_studio()
        latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(String, "/demo/prior_room", latch)
        self.route_map = self.create_publisher(OccupancyGrid, "/demo/route_cost_map", latch)
        self.rings = []
        self.viz = self.create_publisher(Marker, "/demo/prior_room_marker", latch)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, latch)
        self.create_timer(1.0, self.tick)
        if len(fixed) == 3:
            x, y, yaw = map(float, fixed)
            c, s = math.cos(yaw), math.sin(yaw)
            self.lock.locked = dict(ok=True, R=[[c, -s], [s, c]], t=[x, y], yaw_deg=math.degrees(yaw), inlier=1.0,
                                    median_m=0.0, live_cells=0, ambiguity=99.0, fixed=True)
            self.period = self.locked_period = 1e9          # no registration
            self.get_logger().info(f"fixed transform (SIL test hook): {fixed}")
        self.publish()

    def _boundary_studio(self):
        img = self.room.room_img.astype(np.uint8)
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h = img.shape[0]
        out = []
        for c in contours:
            if cv2.contourArea(c) < 400:
                continue
            c = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2)
            pts = np.c_[self.room.a_origin[0] + (c[:, 0] + .5) * self.room.a_res,
                        self.room.a_origin[1] + (h - 1 - c[:, 1] + .5) * self.room.a_res]
            out.append(pts)
        return out

    def on_map(self, msg):
        self.map = msg
        self.map_seen += 1
        self.publish_route_map()

    def publish_route_map(self):
        if self.map is None:
            return
        msg = OccupancyGrid()
        msg.header, msg.info = self.map.header, self.map.info
        info = msg.info
        grid = np.array(self.map.data, dtype=np.int8).reshape(info.height, info.width)
        origin = info.origin
        yaw = 2 * math.atan2(origin.orientation.z, origin.orientation.w)
        c, s = math.cos(yaw), math.sin(yaw)
        interior = np.zeros(grid.shape, np.uint8)
        edges = np.ones_like(interior)
        for ring in self.rings:
            delta = np.asarray(ring) - [origin.position.x, origin.position.y]
            cells = np.floor(delta @ np.array([[c, -s], [s, c]]) / info.resolution)
            cv2.fillPoly(interior, [cells.astype(np.int32)], 1)
            cv2.polylines(edges, [cells.astype(np.int32)], True, 0, 1)
        if not edges.all():
            distance = cv2.distanceTransform(edges, cv2.DIST_L2, 5) * info.resolution
            free = (grid == 0) & (interior != 0)
            grid[free] = np.rint(18 * np.clip(1 - distance[free] / 2.0, 0, 1)).astype(np.int8)
        msg.data.frombytes(grid.tobytes())
        self.route_map.publish(msg)

    def tick(self):
        interval = self.locked_period if self.lock.locked is not None else self.period
        if self.map is None or time.monotonic() - self.last_run < interval or self.map_seen == 0:
            return
        self.last_run, self.map_seen = time.monotonic(), 0
        m = self.map
        info = m.info
        pts = grid_points(m.data, info.width, info.height, info.resolution,
                          (info.origin.position.x, info.origin.position.y))
        t0 = time.monotonic()
        reg = self.room.register(pts)
        reg["sec"] = round(time.monotonic() - t0, 2)
        was = self.lock.locked
        locked = self.lock.update(reg, time.time(), pts)
        if locked is not None and locked is not was:
            action = "locked" if was is None else "updated"
            self.get_logger().info(f"room restriction {action}: inlier {locked['inlier']:.2f} "
                                   f"yaw {locked['yaw_deg']:.1f} t {np.round(locked['t'], 2).tolist()}")
        self.publish()

    def publish(self):
        data = json.loads(self.lock.as_json())
        reg = self.lock.locked
        rings, walls = [], []
        if reg is not None:
            R, t = np.asarray(reg["R"]), np.asarray(reg["t"])
            rings = [((ring - t) @ R).round(3).tolist() for ring in self.boundary]   # studio -> live
            walls = ((self.walls - t) @ R).round(3).tolist() if len(self.walls) else []
        if rings != self.rings:
            self.rings = rings
            self.publish_route_map()
        data["boundary"] = rings
        data["scope"] = self.scope
        data["walls"] = walls
        self.pub.publish(String(data=json.dumps(data)))
        (self.out / "prior_room.json").write_text(json.dumps(data, indent=1))
        mk = Marker()
        mk.header.frame_id = "map"
        mk.header.stamp = self.get_clock().now().to_msg()
        mk.ns, mk.id, mk.type = "prior_room", 0, Marker.LINE_LIST
        mk.action = Marker.ADD if rings else Marker.DELETE
        mk.pose.orientation.w = 1.0
        mk.scale.x = 0.05
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.1, 0.8, 0.2, 0.9
        for ring in rings:
            for a, b in zip(ring, ring[1:] + ring[:1]):
                mk.points += [Point(x=float(a[0]), y=float(a[1]), z=0.05), Point(x=float(b[0]), y=float(b[1]), z=0.05)]
        self.viz.publish(mk)


def main():
    rclpy.init()
    node = PriorRoomNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
