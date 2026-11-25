"""Accept fresh model viewpoints through the same map and Nav2 path as E11."""
import json
import math
import numpy as np
from rclpy.time import Time
from std_msgs.msg import Empty, String
from corner_probe import cell, interior
from make_params import GOAL_XY_TOLERANCE, GOAL_YAW_TOLERANCE
from osp_tb4.core import transform_point
from tf2_ros import TransformException


def turn_space(msg, targets, radius, tf_buffer, *, arrival_tolerance=GOAL_XY_TOLERANCE):
    """Check the full turn disk in the local grid at its acquisition time."""
    grid = msg.info
    if (not msg.header.frame_id or not 0.01 <= grid.resolution <= 0.2
            or min(grid.width, grid.height) < 1 or grid.width * grid.height != len(msg.data)):
        raise ValueError('invalid local costmap')
    q = grid.origin.orientation
    if abs(q.x) + abs(q.y) > .001 or abs(math.hypot(q.z, q.w) - 1.) > .001:
        raise ValueError('invalid local costmap origin')
    points = targets
    if msg.header.frame_id != 'map':
        tr = tf_buffer.lookup_transform(msg.header.frame_id, 'map', Time.from_msg(msg.header.stamp)).transform
        t, rot = tr.translation, tr.rotation
        xy = np.asarray(targets, dtype=float).reshape(-1, 2)
        xyz = np.column_stack((xy, np.zeros(len(xy))))
        points = transform_point(xyz, (t.x, t.y, t.z), (rot.x, rot.y, rot.z, rot.w))[:, :2]
    origin = (grid.origin.position.x, grid.origin.position.y, 2. * math.atan2(q.z, q.w))
    costs = np.asarray(msg.data).reshape(grid.height, grid.width)
    # Inscribed costs already include the footprint. Apply the full disk to
    # lethal/unknown cells, and require the center to pass the cost threshold.
    # Nav2 can report arrival anywhere inside its XY tolerance disk.
    free = interior((costs >= 0) & (costs < 100), grid.resolution,
                    radius + .035 + arrival_tolerance)
    for r, c in cell(points, grid.resolution, origin):
        if not (0 <= r < grid.height and 0 <= c < grid.width):
            yield {'layer': 'local_costmap', 'cause': 'outside'}
        elif not free[r, c] or not 0 <= costs[r, c] < 65:
            yield {'layer': 'local_costmap', 'cause': 'turn_clearance', 'center_cost': int(costs[r, c])}
        else:
            yield None


class MacViewGoal:
    def __init__(self, node, radius):
        if not math.isfinite(radius) or not 0 < radius <= 1:
            raise ValueError('Mac view goals require the configured robot footprint radius')
        self.radius = radius
        self.node = node
        self.pending = None
        self.last_stamp = 0
        self.attempts = 0
        self.last_dispatch = -1e9
        self.last_request = -1e9
        self.wait_until = 0.
        self.request = node.create_publisher(Empty, '/demo/request_mac_view', 5)
        self.subscription = node.create_subscription(
            String, '/demo/mac_view_candidate', self.receive, 5)

    def receive(self, message):
        try:
            data = json.loads(message.data)
            stamp = data['stamp']
            nanoseconds = int(stamp['nanosec'])
            if not 0 <= nanoseconds < 1_000_000_000:
                return
            seconds = int(stamp['sec']) + nanoseconds * 1e-9
            # A candidate must answer an outstanding request for the current
            # mission, with the last camera frame captured near that request.
            if not (self.node.now() <= self.wait_until
                    and self.last_request - .5 <= seconds <= self.wait_until):
                return
            if data['status'] != 'candidate':
                self.wait_until = 0.
                return
            pose, origin = data['pose'], data['capture_base']
            values = [float(pose[k]) for k in ('x', 'y', 'yaw')]
            values.extend(float(origin[k]) for k in ('x', 'y'))
            if (pose['frame_id'] != 'map' or not all(math.isfinite(v) for v in values)
                    or seconds <= self.last_stamp or not 0 <= self.node.now() - seconds <= 1.5):
                return
            self.last_stamp = seconds
            self.pending = (seconds, values)
        except (TypeError, ValueError, KeyError, OverflowError):
            return

    def dispatch(self):
        n = self.node
        if (n.started is None or n.finished or n.now() - n.started >= n.limit - 10
                or sum(t['confirmed'] for t in n.tracks.values()) >= n.target_count
                or n.goal or n.pending or n.rec or n.step_timer is not None
                or n.need_scan or n.sweep_queue or n.furniture_dwell is not None
                or n.perimeter_guard_hold or n.now() < n.observe_until
                or self.attempts >= 3 or n.now() - self.last_dispatch < 30
                or any(not t['confirmed'] and t['stamps'] and n.now()-t['stamps'][-1] < 2
                       for t in n.tracks.values())):
            self.wait_until = 0.
            self.pending = None
            return False
        if self.pending is None:
            if n.now() < self.wait_until:
                return True
            if n.now() - self.last_request >= 30 and self.request.get_subscription_count():
                self.request.publish(Empty())
                self.last_request = n.now()
                self.wait_until = n.now() + 1.5
                n.event('mac_view_requested')
                return True
            return False
        stamp, values = self.pending
        self.pending = None
        self.wait_until = 0.
        if not 0 <= n.now() - stamp <= 1.5:
            return False
        try:
            x, y, yaw = n._pose()
            if math.dist((x, y), values[3:5]) > .20:
                n.event('mac_view_rejected', reason='capture_pose_changed')
                return False
            distance = math.dist((x, y), values[:2])
            if distance > 2.0 or n.map_msg is None or n.sweep_cost is None:
                n.event('mac_view_rejected', reason='distance_or_map')
                return False
            now = n.now()
            if n.local_costmap is None:
                n.event('mac_view_rejected', reason='missing_local_costmap', stamp=stamp)
                return False
            for msg, max_age in ((n.map_msg, 8.), (n.sweep_cost, 2.5), (n.local_costmap, 1.5)):
                header = msg.header.stamp
                age = now - (header.sec + header.nanosec * 1e-9)
                if not 0 <= age <= max_age:
                    n.event('mac_view_rejected', reason='stale_map')
                    return False
            grid = n.grid_info()
            target, capture = np.array(values[:2]), np.array(values[3:5])
            ray = target - capture
            advance = float(np.linalg.norm(ray))
            # Stay on the observed ray, preserve its yaw and only shorten travel.
            choices = [(target, 0.)]
            for backoff in (.15, .30):
                if advance >= backoff + GOAL_XY_TOLERANCE:
                    choices.append((target - backoff * ray / advance, backoff))
            checked = []
            turn_checks = turn_space(n.local_costmap, [pt for pt, _ in choices], self.radius, n.tf)
            for (xy, backoff), turn_block in zip(choices, turn_checks):
                travel = math.dist((x, y), xy)
                points = np.linspace((x, y), xy, 2 + int(travel / .05))
                blocked = n._weave_path_block(grid, points) or turn_block
                if not blocked and travel < GOAL_XY_TOLERANCE and abs(math.remainder(values[2] - yaw, math.tau)) < GOAL_YAW_TOLERANCE:
                    blocked = {'cause': 'already_at_view'}
                if not blocked:
                    break
                checked.append(dict(xy=xy.tolist(), backoff_m=backoff, **blocked))
            else:
                n.event('mac_view_rejected', reason='path_check', stamp=stamp, checks=checked)
                return False
        except (TransformException, ValueError, TypeError, AttributeError, IndexError):
            n.event('mac_view_rejected', reason='map_or_transform')
            return False
        n.navigate(xy.tolist(), values[2], 'coverage', preserve_viewpoint=True)
        if n.goal or n.pending:
            self.attempts += 1
            self.last_dispatch = n.now()
            n.event('mac_view_dispatched', stamp=stamp, x=float(xy[0]), y=float(xy[1]), yaw=values[2],
                    backoff_m=backoff, checks=checked)
            return True
        return False
