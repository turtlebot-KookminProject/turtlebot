"""Inspect unread surfaces along the current Nav2 route and continue to its goal."""
import math

import numpy as np

from nav_msgs.msg import Path
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Header

from osp_tb4.core import line_of_sight, safe_grid, world_to_cell
from osp_tb4.sync import ExactPairBuffer

from transit_glance import CANCEL_S, HOLD_S, TURN_S, TransitGlance, wrap


class FirstPass(TransitGlance):
    credit_in_motion = True
    marker_size = .15
    settle_budget = 3.0
    look_budget = math.ceil(CANCEL_S + settle_budget + TURN_S + HOLD_S)

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.leg_started = -math.inf
        self.pairs = ExactPairBuffer()
        self.route = None
        self.upcoming = ()
        self.destination = None
        self.resume = None
        self.frames_by_face = {}
        self.path_subscription = node.create_subscription(Path, '/plan', self.receive_path, 1)
        self.pair_subscription = node.create_subscription(
            Header, '/demo/corner_rgbd_pair', self.receive_pair, qos_profile_sensor_data)

    def receive_pair(self, header):
        self.match('rgb', header, None)

    def measure(self, header, points, camera, yaw, still):
        if camera is not None and yaw is not None and len(points):
            self.match('depth', header, (points, camera, yaw, still))

    def match(self, source, header, sample):
        ts = header.stamp
        stamp = ts.sec + ts.nanosec * 1e-9
        if not 0 <= self.node.now() - stamp <= .75:
            return
        pair = self.pairs.push(source, (ts.sec, ts.nanosec, header.frame_id), sample)
        if pair is not None:
            points, camera, yaw, still = pair[1]
            self.observe(points, camera, yaw, stamp, still)

    def receive_path(self, msg):
        if msg.header.frame_id != 'map' or len(msg.poses) < 2:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        points = np.asarray([(p.pose.position.x, p.pose.position.y) for p in msg.poses])
        if np.isfinite(points).all() and (self.route is None or stamp >= self.route[0]):
            self.route = stamp, points

    def begin_leg(self, xy, yaw, kind):
        self.route = None
        self.leg_started = self.node.now()
        self.destination = (tuple(map(float, xy)), float(yaw), kind)

    def record_seen(self, keys, stamp):
        for key in map(tuple, keys):
            if key in self.seen:
                continue
            count, previous = self.frames_by_face.get(key, (0, -math.inf))
            count = count + 1 if stamp - previous <= 1.5 else 1
            if count >= 3:
                self.seen[key] = stamp
                self.frames_by_face.pop(key, None)
            else:
                self.frames_by_face[key] = count, stamp

    def seen_recently(self, cell, sector, now):
        return (*cell, sector) in self.seen

    def worth_turning(self, scene, res, origin, surface):
        # A face readable from the forward view shortly ahead needs no side stop here.
        for point, heading in self.upcoming:
            delta = surface - point
            distance = np.linalg.norm(delta)
            bearing = math.atan2(delta[1], delta[0])
            if (.55 <= distance <= 1.65 and abs(wrap(bearing-heading)) <= math.radians(15)
                    and line_of_sight(scene, res, origin, point, surface, endpoint_margin=.10)):
                return False
        return True

    def select(self, scene, res, origin, pose, fx, now):
        if self.route is None or self.destination is None:
            return None
        stamp, points = self.route
        if stamp < self.leg_started or not 0 <= now-stamp <= 3.0:
            return None
        if math.dist(points[-1], self.destination[0]) > .55:
            return None
        distances = np.linalg.norm(points-np.asarray(pose[:2]), axis=1)
        index = int(np.argmin(distances))
        if distances[index] > .40:
            return None
        tail = points[index:]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tail, axis=0), axis=1))]
        self.upcoming = []
        for ahead in (.50, 1.0, 1.5):
            i = int(np.searchsorted(distance, ahead))
            j = int(np.searchsorted(distance, ahead+.25))
            if j < len(tail) and j > i:
                delta = tail[j]-tail[i]
                self.upcoming.append((tail[i], math.atan2(delta[1], delta[0])))
        return super().select(scene, res, origin, pose, fx, now)

    def result(self, node, kind, status, cancelled):
        interrupted = self.look is not None and self.look.phase == 'cancel'
        super().result(node, kind, status, cancelled)
        if interrupted and self.look is not None and self.look.phase == 'settle':
            self.resume = self.destination, node.now()+45.

    def finish(self, node, now, reason):
        super().finish(node, now, reason)
        if reason in ('offline', 'nav_unavailable', 'recovery', 'mission_end'):
            self.resume = None

    def take_resume(self, node, grid, res, origin, robot):
        queued, self.resume = self.resume, None
        if queued is None:
            return None
        destination, expires = queued
        if destination is None:
            return None
        xy, yaw, kind = destination
        if node.now() > expires or math.dist(robot, xy) < .40 or node.blocked.blocks(xy):
            return None
        if not node._allowed(xy)[0]:
            return None
        reachable = safe_grid(grid, res, robot, origin)
        row, col = world_to_cell(xy, res, origin)
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and reachable[row, col]):
            return None
        node.event('first_pass_resume', x=xy[0], y=xy[1], kind=kind)
        return xy, yaw, kind
