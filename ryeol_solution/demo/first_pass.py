"""Inspect unread surfaces along the current Nav2 route and continue to its goal."""
import math

import numpy as np

from nav_msgs.msg import Path
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Header

from osp_tb4.core import line_of_sight, safe_grid, world_to_cell
from osp_tb4.sync import ExactPairBuffer

from transit_glance import CANCEL_S, HOLD_S, TransitGlance, wrap


class FirstPass(TransitGlance):
    credit_in_motion = True
    marker_size = .15
    settle_budget = 3.0
    turn_budget = 5
    turn_limit = candidate_turn = math.radians(135)
    offsets = np.radians(np.arange(-140, 141, 5))
    probe_interval = .35
    look_budget = math.ceil(CANCEL_S + settle_budget + turn_budget + HOLD_S)

    def __init__(self, node):
        super().__init__()
        self.node = node
        self.leg_started = -math.inf
        self.pairs = ExactPairBuffer()
        self.route = None
        self.upcoming = ()
        self.next_stop = None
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
        self.next_stop = None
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
            self.next_stop = None
            return None
        stamp, points = self.route
        if stamp < self.leg_started or not 0 <= now-stamp <= 3.0:
            self.next_stop = None
            return None
        if math.dist(points[-1], self.destination[0]) > .55:
            self.next_stop = None
            return None
        distances = np.linalg.norm(points-np.asarray(pose[:2]), axis=1)
        index = int(np.argmin(distances))
        if distances[index] > .40:
            self.next_stop = None
            return None
        tail = points[index:]
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(tail, axis=0), axis=1))]
        if self.next_stop is not None:
            stop, target = self.next_stop
            still_on_route = np.min(np.linalg.norm(tail-stop, axis=1)) <= .15
            brake_distance = min(.30, max(.12, self.node.odom_v * .85))
            if still_on_route and math.dist(pose[:2], stop) > brake_distance:
                return None
            self.next_stop = None
            if still_on_route and self.reaches_turn(pose, target) and self.visible_from(
                    scene, res, origin, pose, target):
                return target

        self.upcoming = []
        for ahead in (.30, .65, 1.0, 1.5):
            i = int(np.searchsorted(distance, ahead))
            j = int(np.searchsorted(distance, ahead+.25))
            if j < len(tail) and j > i:
                delta = tail[j]-tail[i]
                self.upcoming.append((tail[i], math.atan2(delta[1], delta[0])))
        surface, score = self.rank_surface(scene, res, origin, pose, fx, now)
        if surface is not None and not self.reaches_turn(pose, surface):
            surface, score = None, -math.inf

        # Use the best upcoming approach if it gives a materially better sightline.
        # Time and distance penalties keep a long uniform wall from deferring every stop.
        best_ahead = score + .12
        for point, heading in self.upcoming:
            offset = math.dist(pose[:2], point)
            future_pose = (*point, heading)
            target, utility = self.rank_surface(scene, res, origin, future_pose, fx, now)
            if target is None or not self.reaches_turn(future_pose, target):
                continue
            utility -= .22 * offset
            if utility > best_ahead:
                best_ahead = utility
                self.next_stop = tuple(map(float, point)), target

        if self.next_stop is not None:
            stop, target = self.next_stop
            self.node.event('first_pass_stop_planned', pose=list(stop), surface=list(target))
            return None
        return surface

    @staticmethod
    def visible_from(scene, res, origin, pose, target):
        return (.50 <= math.dist(pose[:2], target) <= 1.85
                and line_of_sight(scene, res, origin, pose[:2], target, endpoint_margin=.10))

    def valid_settled_view(self, node, grid, pose, target):
        scene = node.raised.augment(*grid, key=node.map_version) if node.raised is not None else grid[0]
        return self.visible_from(scene, *grid[1:], pose, target)

    def reaches_turn(self, pose, target):
        heading = math.atan2(target[1]-pose[1], target[0]-pose[0])
        return abs(wrap(heading-pose[2])) <= min(self.turn_limit, self.node.scan_w*(self.turn_budget-1))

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
