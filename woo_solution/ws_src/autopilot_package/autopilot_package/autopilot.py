"""Jazzy / TurtleBot4 adaptation of LuigiVan01/Exploration_TargetLocalisation.

MODIFIED 2026-11-02: replaces random, blocking waypoint/BT-log handling with
reachable frontiers, Nav2 actions, depth observations and bounded mission lifecycle.
The original packages and Apache-2.0 notices are retained in third_party/.
"""
import csv
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import NavigateToPose, Spin
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformException
from visualization_msgs.msg import Marker, MarkerArray
from osp_tb4.core import (frontier_goals, approach_goal, occupancy_to_pgm, transform_point,
                          coverage_goals, VisibilityPlanner, safe_grid, geodesic_field, world_to_cell,
                          cells_to_world, line_of_sight, snap_target_to_surface,
                          MIN_CONFIRM_EDGE_PX, observation_standoff, needs_inspection, structure_viewpoints,
                          cauchy_irls_point, weighted_unit_normal)
from osp_tb4.readiness import LifecycleReadiness


def _check_confirmed_alias(node, mid):
    """Call `node._is_confirmed_alias(mid)` with fallback for SimpleNamespace test doubles."""
    fn = getattr(node, '_is_confirmed_alias', None)
    return fn(mid) if callable(fn) else Autopilot._is_confirmed_alias(node, mid)


def reacquire_view(grid, resolution, origin, robot, target, normal, preferred, size,
                   intrinsics, height_px, previous, eligible, path_budget):
    """Choose a known, reachable front-side cell with a readable range and a clear ray."""
    if intrinsics is None or normal is None or not size > 0 or path_budget < 0:
        return None
    fx, fy, cy = intrinsics[0, 0], intrinsics[1, 1], intrinsics[1, 2]
    if not (fx > 0 and fy > 0 and height_px and 6 < cy < height_px - 6):
        return None
    # OAK-D optical centre and goal tolerance used by the demo framing model.
    above = target[2] + .55 * size - .24353
    below = .24353 - (target[2] - .55 * size)
    near = max(.65, max(above / (cy - 6), below / (height_px - cy - 6)) * fy - .0596 + .10)
    reachable = safe_grid(grid, resolution, robot, origin)
    rows, cols = np.nonzero(reachable)
    xy = cells_to_world(rows, cols, resolution, origin)
    delta = xy - target[:2]
    distance = np.linalg.norm(delta, axis=1)
    incidence = (delta[:, 0] * normal[0] + delta[:, 1] * normal[1]) / np.maximum(distance, 1e-8)
    predicted_edge = fx * size * incidence / (distance + .0596 + .10)
    keep = ((distance >= near) & (distance <= 1.75) & (incidence > .7)
            & (predicted_edge >= MIN_CONFIRM_EDGE_PX + 1))
    for old in previous:
        keep &= np.linalg.norm(xy - old, axis=1) >= .35
    xy, rows, cols = xy[keep], rows[keep], cols[keep]
    if not len(xy):
        return None
    allowed = eligible(xy)
    xy, rows, cols = xy[allowed], rows[allowed], cols[allowed]
    if not len(xy):
        return None
    path = geodesic_field(reachable, resolution, origin, robot)[rows, cols]
    # Prefer the short path while penalizing grazing views and framing extremes.
    score = path + .55 * abs(distance[keep][allowed] - preferred) + .6 * (1 - incidence[keep][allowed])
    for i in np.argsort(np.where(path <= path_budget, score, np.inf), kind='stable'):
        if not np.isfinite(path[i]) or path[i] > path_budget:
            break
        if line_of_sight(grid, resolution, origin, xy[i], target[:2]):
            return xy[i], float(path[i])
    return None


@dataclass
class _StructureAction:
    future: object
    pair: tuple           # (confirmed source ID, unique queued sibling)
    continuation: object  # exact next weave queue entry, or None at the actual endpoint
    handle: object = None


class Autopilot(Node):
    def __init__(self):
        super().__init__('autopilot')
        for name, value in [('output_dir', '/tmp/osp_results'), ('time_limit', 600.),
                            ('target_count', 3), ('autostart', True),
                            ('mission_mode', 'adaptive')]:
            self.declare_parameter(name, value)
        self.out = Path(self.get_parameter('output_dir').value)
        self.out.mkdir(parents=True, exist_ok=True)
        self.limit = self.get_parameter('time_limit').value
        self.target_count = self.get_parameter('target_count').value
        self.requested = self.get_parameter('autostart').value
        self.adaptive = self.get_parameter('mission_mode').value == 'adaptive'
        self.marker_reacquire = self.declare_parameter('marker_reacquire', False).value
        self.structure_pair_retire = self.declare_parameter('structure_pair_retire', False).value
        if type(self.structure_pair_retire) is not bool:
            raise ValueError('structure_pair_retire must be a boolean')
        self.irls_marker_fusion = bool(self.declare_parameter('irls_marker_fusion', False).value)
        self._dispatch_pair = None
        self._structure_action = None
        self.capture_ranges = {}
        self.reacquire_height_px = None
        self.visibility = VisibilityPlanner()
        self.bridge = CvBridge()
        self.camera_k = None
        self.last_depth = -100.
        self.last_full_scan = -100.
        self.timings = {}
        self.approach_cache = {}
        self._approach_cache_version = -1
        self.map_version = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.spin = ActionClient(self, Spin, 'spin')
        self.navigation_readiness=LifecycleReadiness(self)
        self.create_timer(1.,self.navigation_readiness.poll,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.map_msg = None
        self.started = None
        self.finished = False
        self.goal = None
        self.pending = False
        self.action_kind = None
        self.action_start = 0.
        self.action_timeout = 45.
        self.cancel_requested = False
        self.need_scan = True
        self.force_scan = False
        self.scan_is_full=False
        self.pending_structures=deque()
        self.local_views=deque()
        self.inspected_structures=[]
        self.observe_until = 0.
        self.tracks = {}
        self._suppressed_aliases = set()
        self.visited = deque(maxlen=35)
        self.observed = []
        self.attempts = {}
        self.targeting = None
        self.last_status = -10.
        self.last_clock = 0.
        self.clock_wall = time.monotonic()
        self.events = []
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE)
        self.stop = self.create_publisher(Bool, '/mission/stop', latch)
        self.status_pub = self.create_publisher(String, '/mission/status', latch)
        self.markers = self.create_publisher(MarkerArray, '/aruco_average_positions', latch)
        self.velocity = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(OccupancyGrid, '/map', self.on_map, latch)
        callback = self._capture_observations if self.marker_reacquire else self.observations
        self.create_subscription(MarkerArray, '/aruco/observations', callback, 10)
        if self.adaptive or self.marker_reacquire:
            self.create_subscription(CameraInfo, '/oakd/rgb/camera_info', self.camera_info, qos_profile_sensor_data)
        if self.adaptive:
            self.create_subscription(Image, '/oakd/stereo/image_raw', self.observe_depth, qos_profile_sensor_data)
        self.create_service(Trigger, '/mission/start', self.start_service)
        self.create_service(Trigger, '/mission/abort', self.abort_service)
        self.create_timer(.2, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def now(self):
        return self.get_clock().now().nanoseconds*1e-9

    def event(self, event, **kwargs):
        data = dict(time=self.now(), event=event, **kwargs)
        self.events.append(data)
        self.get_logger().info(json.dumps(data))
        with (self.out/'events.jsonl').open('a') as f:
            f.write(json.dumps(data)+'\n')

    def on_map(self, msg):
        self.map_msg = msg
        self.map_version += 1

    def camera_info(self, msg):
        self.camera_k = np.asarray(msg.k).reshape(3, 3)
        self.reacquire_height_px = msg.height

    def observe_depth(self, msg):
        ts = msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if self.camera_k is None or ts-self.last_depth < .4 or self.finished:
            return
        self.last_depth = ts
        try:
            tr = self.tf.lookup_transform('map', msg.header.frame_id,
                                          rclpy.time.Time.from_msg(msg.header.stamp)).transform
        except TransformException:
            return
        depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        if msg.encoding == '16UC1':
            depth = depth.astype(np.float32)*.001
        elif msg.encoding != '32FC1':
            return
        stride = max(12, round(depth.shape[1]/640*12))
        row, col = np.mgrid[stride//2:depth.shape[0]:stride, stride//2:depth.shape[1]:stride]
        z = depth[row, col]
        valid = np.isfinite(z)&(z > .2)&(z < self.visibility.max_range)
        k = self.camera_k
        points = np.column_stack(((col[valid]-k[0, 2])*z[valid]/k[0, 0],
                                  (row[valid]-k[1, 2])*z[valid]/k[1, 1], z[valid]))
        t, q = tr.translation, tr.rotation
        points = transform_point(points, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
        points = points[(points[:, 2] > .15)&(points[:, 2] < 1.3)]
        self.visibility.observe_points(points)

    def measured(self, name, function):
        start = time.perf_counter()
        value = function()
        self.timings.setdefault(name, []).append((time.perf_counter()-start)*1000.)
        return value

    def approach(self, grid, resolution, origin, robot, target, normal=None, standoff=1.1,bearing=0.):
        if self._approach_cache_version != self.map_version:
            self.approach_cache.clear()
            self._approach_cache_version = self.map_version
        robot_xy = np.asarray(robot, float)
        target_xy = np.asarray(target, float)
        geometry_key = (None if normal is None else tuple(np.round(normal, 1)), round(standoff, 1), bearing)
        cache_key = (round(float(target_xy[0]), 1), round(float(target_xy[1]), 1), geometry_key)
        now = self.now()
        entry = self.approach_cache.get(cache_key)
        if entry is not None:
            when, previous_robot, previous_target, goal = entry
            ttl = 2.5 if goal is not None else 1.0
            max_move = .45 if goal is not None else .25
            if (now - when < ttl and np.linalg.norm(robot_xy - previous_robot) < max_move
                    and np.linalg.norm(target_xy - previous_target) < .08):
                return goal
        goal = self.measured('approach', lambda: approach_goal(
            grid, resolution, origin, robot, target, standoff=standoff,
            require_visibility=self.adaptive, surface_normal=normal,view_bearing=bearing))
        if len(self.approach_cache) >= 16:
            self.approach_cache.pop(next(iter(self.approach_cache)))
        self.approach_cache[cache_key] = (now, robot_xy.copy(), target_xy.copy(), goal)
        return goal

    @staticmethod
    def _near_quality_indices(track, max_range=2.5):
        ranges = track.get('quality_ranges')
        qpts = track.get('quality_points') or ()
        if not ranges or len(ranges) != len(qpts):
            return []
        return [i for i, r in enumerate(ranges) if r <= max_range]

    def point_estimate(self, track):
        if getattr(self, 'irls_marker_fusion', False):
            qpts = track.get('quality_points') or ()
            qranges = track.get('quality_ranges') or ()
            if len(qpts) >= 3 and len(qranges) == len(qpts):
                qreproj = track.get('quality_reproj')
                return cauchy_irls_point(qpts, qranges, qreproj if qreproj and len(qreproj) == len(qpts) else None)
            pts = track.get('points') or ()
            pranges = track.get('point_ranges') or ()
            if len(pts) >= 2 and len(pranges) == len(pts):
                preproj = track.get('point_reproj')
                return cauchy_irls_point(pts, pranges, preproj if preproj and len(preproj) == len(pts) else None)
        near_idx = self._near_quality_indices(track)
        if len(near_idx) >= 3:
            pts = np.asarray(track['quality_points'])
            return np.median(pts[near_idx], axis=0)
        points = track['quality_points'] if len(track['quality_points']) >= 5 else track['points']
        return np.median(points, axis=0)

    def _size_estimate(self, track):
        if not track.get('sizes'):
            return 0.0
        size = float(np.median(track['sizes']))
        if (getattr(self, 'irls_marker_fusion', False) and len(track['sizes']) >= 2
                and len(track.get('size_ranges', ())) == len(track['sizes'])):
            s_arr = np.asarray(track['sizes'], dtype=np.float64)
            r_arr = np.asarray(track['size_ranges'], dtype=np.float64)
            w0 = 1.0 / np.square(np.maximum(r_arr, 0.4))
            if float(w0.sum()) > 1e-12:
                est = float(np.sum(w0 * s_arr) / np.sum(w0))
                for _ in range(3):
                    residuals = np.abs(s_arr - est)
                    weights = w0 / (1.0 + np.square(residuals / 0.02))
                    w_sum = float(weights.sum())
                    if w_sum <= 1e-12:
                        break
                    est = float(np.sum(weights * s_arr) / w_sum)
                size = est
        return size

    def target_view(self, track):
        position = self.tf_point(self.point_estimate(track))
        normal = None
        if track['normals']:
            nranges = track.get('normal_ranges')
            if (getattr(self, 'irls_marker_fusion', False) and nranges is not None
                    and len(nranges) == len(track['normals'])):
                nreproj = track.get('normal_reproj')
                vector = weighted_unit_normal(
                    track['normals'], nranges, nreproj if nreproj and len(nreproj) == len(track['normals']) else None
                )
            else:
                vector = np.median(track['normals'], axis=0)
            normal = (self.tf_point(vector)-self.tf_point([0.,0.,0.]))[:2]
            normal /= max(np.linalg.norm(normal), 1e-8)
        size = self._size_estimate(track)
        # Infer the clearance needed for the whole marker/paper in a horizontal
        # camera's vertical FOV; marker size is measured from RGB-D, not provided.
        focal=float(self.camera_k[0,0]) if self.camera_k is not None else 640.
        bearing=(0.,-.5,.5)[track['attempt_count']%3]
        return position, normal, observation_standoff(position[2],size,focal),bearing

    def start_service(self, req, res):
        self.requested = True
        res.success, res.message = not self.finished, 'Start requested; waiting for map and Nav2 readiness'
        return res

    def abort_service(self, req, res):
        self.finish('aborted')
        res.success, res.message = True, 'Stopped and saved current results'
        return res

    def tf_point(self, xyz, source='odom', target='map'):
        tr = self.tf.lookup_transform(target, source, rclpy.time.Time()).transform
        t, q = tr.translation, tr.rotation
        return transform_point(xyz, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])

    def robot(self):
        return self.tf_point([0., 0., 0.], 'base_link')[:2]

    def grid_info(self):
        m = self.map_msg
        q = m.info.origin.orientation
        yaw = math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        return (np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width),
                m.info.resolution, [m.info.origin.position.x, m.info.origin.position.y, yaw])

    def _capture_observations(self, msg):
        """Measure range in original detector odom before the demo converts tracks to map."""
        if self.finished or self.started is None or self.now() >= self.started + self.limit:
            return
        origins = {}
        live = MarkerArray()
        try:
            for m in msg.markers:
                stamp = m.header.stamp
                key = (stamp.sec, stamp.nanosec)
                ts = stamp.sec + stamp.nanosec * 1e-9
                if (m.header.frame_id != 'odom' or key == (0, 0)
                        or not self.started <= ts < self.started + self.limit):
                    continue
                live.markers.append(m)
                if key not in origins:
                    try:
                        tr = self.tf.lookup_transform('odom', 'base_link', rclpy.time.Time.from_msg(stamp))
                        origins[key] = tr.transform.translation
                    except TransformException:
                        origins[key] = None
                if origins[key] is not None:
                    p, base = m.pose.position, origins[key]
                    distance = math.hypot(p.x - base.x, p.y - base.y)
                    self.capture_ranges[m.id, key] = max(distance, self.capture_ranges.get((m.id, key), 0.))
            if live.markers:
                self.observations(live)
        finally:
            self.capture_ranges.clear()

    def observations(self, msg):
        if self.finished or self.started is None:
            return
        try:
            robot_odom = self.tf_point([0., 0., 0.], 'base_link', 'odom')
        except TransformException:
            return
        for m in msg.markers:
            if m.header.frame_id != 'odom':
                continue
            p = m.pose.position
            xyz = np.array([p.x, p.y, p.z])
            tr = self.tracks.setdefault(m.id, dict(points=deque(maxlen=60), stamps=deque(maxlen=60),
                quality_points=deque(maxlen=60), quality_stamps=deque(maxlen=60),
                quality_ranges=deque(maxlen=60), point_ranges=deque(maxlen=60),
                point_reproj=deque(maxlen=60), quality_reproj=deque(maxlen=60),
                normals=deque(maxlen=30), normal_ranges=deque(maxlen=30),
                normal_reproj=deque(maxlen=30), sizes=deque(maxlen=30), size_ranges=deque(maxlen=30),
                confirmed=False, closest=float('inf'), quality_closest=float('inf'),attempt_count=0))
            if tr['points'] and np.linalg.norm(xyz-np.median(tr['points'], axis=0)) > .6:
                continue
            ts = m.header.stamp.sec + m.header.stamp.nanosec*1e-9
            if tr['stamps'] and ts <= tr['stamps'][-1]:
                continue
            tr['points'].append(xyz)
            tr['stamps'].append(ts)
            tr['closest'] = min(tr['closest'], float(np.linalg.norm(xyz[:2]-robot_odom[:2])))
            try:
                metadata=json.loads(m.text)
            except (ValueError,TypeError):
                metadata={}
            reproj_err = 1.5
            obs_range = float(np.linalg.norm(xyz[:2] - robot_odom[:2]))
            if isinstance(metadata, dict):
                raw_reproj = metadata.get('reproj_err_px', 1.5)
                if isinstance(raw_reproj, (int, float)) and math.isfinite(raw_reproj) and raw_reproj >= 0:
                    reproj_err = float(raw_reproj)
                raw_z = metadata.get('depth_z_m', 0.0)
                if isinstance(raw_z, (int, float)) and math.isfinite(raw_z) and raw_z > 0.15:
                    obs_range = float(raw_z)
            tr.setdefault('point_ranges', deque(maxlen=60)).append(obs_range)
            tr.setdefault('point_reproj', deque(maxlen=60)).append(reproj_err)
            if isinstance(metadata,dict):
                normal=np.asarray(metadata.get('normal_odom',[]),float)
                size=metadata.get('size_m',0.)
                if normal.shape==(3,) and np.isfinite(normal).all():
                    tr['normals'].append(normal)
                    tr.setdefault('normal_ranges', deque(maxlen=30)).append(obs_range)
                    tr.setdefault('normal_reproj', deque(maxlen=30)).append(reproj_err)
                if isinstance(size,(int,float)) and math.isfinite(size) and size>0:
                    tr['sizes'].append(size)
                    tr.setdefault('size_ranges', deque(maxlen=30)).append(obs_range)
                edge=metadata.get('minimum_edge_px',0.)
                if (isinstance(edge,(int,float)) and math.isfinite(edge) and edge>=MIN_CONFIRM_EDGE_PX
                        and metadata.get('quiet_zone_passed',False)):
                    if self.marker_reacquire and not tr['quality_stamps']:
                        # The demo may have reseeded this ID at a different measured position.
                        for key in ('reacquire_views', 'reacquire_after', 'reacquire_turned',
                                    'near_quality_stamp', 'last_reacquire_hold'):
                            tr.pop(key, None)
                    tr['quality_points'].append(xyz)
                    tr['quality_stamps'].append(ts)
                    distance = float(np.linalg.norm(xyz[:2]-robot_odom[:2]))
                    if self.marker_reacquire:
                        key = (m.header.stamp.sec, m.header.stamp.nanosec)
                        distance = max(distance, self.capture_ranges.get((m.id, key), math.inf))
                        if distance <= 1.9:
                            tr['near_quality_stamp'] = ts
                    tr.setdefault('quality_ranges', deque(maxlen=60)).append(distance)
                    tr.setdefault('quality_reproj', deque(maxlen=60)).append(reproj_err)
                    tr['quality_closest'] = min(tr['quality_closest'], distance)
            if not tr['confirmed'] and len(tr['quality_points']) >= 5:
                confirm_obs = None
                if tr['quality_stamps'][-1]-tr['quality_stamps'][0] >= .8 and tr['quality_closest'] <= 1.9:
                    points = np.asarray(tr['quality_points'])
                    spread = float(np.median(np.linalg.norm(points-np.median(points, axis=0), axis=1)))
                    # Leave 10 cm for RGB-D/SLAM error and callback timing, rather
                    # than confirming at an estimated 1.997 m but physically 2.005 m.
                    if spread <= .15:
                        confirm_obs = len(points)
                if confirm_obs is None:
                    near_idx = self._near_quality_indices(tr)
                    if len(near_idx) >= 5:
                        qstamps = np.asarray(tr['quality_stamps'])[near_idx]
                        qranges = np.asarray(tr['quality_ranges'])[near_idx]
                        if qstamps[-1] - qstamps[0] >= .8 and float(qranges.min()) <= 1.9:
                            npts = np.asarray(tr['quality_points'])[near_idx]
                            nspread = float(np.median(np.linalg.norm(npts - np.median(npts, axis=0), axis=1)))
                            if nspread <= .15:
                                confirm_obs = len(npts)
                if confirm_obs is not None:
                    tr['confirmed'] = True
                    self.event('target_confirmed', id=m.id, observations=confirm_obs, closest=tr['quality_closest'])
                    self.pending_structures.append(m.id)
                    if not (self.action_kind=='scan' and self.scan_is_full and self.now()-self.action_start<30.):
                        self.need_scan=True
                        self.force_scan=True
                    if self.action_kind in ('explore','coverage','structure_view') and (self.goal or self.pending):
                        self.cancel()

    def _is_confirmed_alias(self, mid):
        """Return True when unconfirmed `mid` is a distant alias within 0.35 m of a confirmed track."""
        tr = self.tracks.get(mid)
        if tr is None or tr.get('confirmed'):
            return False
        if not tr.get('points') and not tr.get('quality_points'):
            return False
        try:
            pos = np.asarray(self.tf_point(self.point_estimate(tr)), dtype=float)[:2]
        except (TransformException, ValueError, TypeError, IndexError):
            return False
        if not np.isfinite(pos).all():
            return False
        tr_closest = tr.get('closest', float('inf'))
        for cid, ctr in sorted(self.tracks.items()):
            if cid == mid or not ctr.get('confirmed'):
                continue
            if not ctr.get('points') and not ctr.get('quality_points'):
                continue
            try:
                cpos = np.asarray(self.tf_point(self.point_estimate(ctr)), dtype=float)[:2]
            except (TransformException, ValueError, TypeError, IndexError):
                continue
            if not np.isfinite(cpos).all():
                continue
            dist = float(np.hypot(pos[0] - cpos[0], pos[1] - cpos[1]))
            if dist <= 0.35 and (
                tr_closest > ctr.get('closest', float('inf')) + 0.30
                or len(ctr.get('quality_points') or ()) >= 20
            ):
                suppressed = getattr(self, '_suppressed_aliases', None)
                if suppressed is None:
                    suppressed = self._suppressed_aliases = set()
                pair = (mid, cid)
                if pair not in suppressed:
                    suppressed.add(pair)
                    if callable(getattr(self, 'event', None)):
                        self.event('alias_suppressed', id=mid, confirmed_id=cid, dist_m=round(dist, 3))
                return True
        return False

    def _reacquire_tracks(self):
        tracks = []
        for mid, track in self.tracks.items():
            stamps = track['quality_stamps']
            if track['confirmed'] or not stamps:
                continue
            points = np.asarray(track['quality_points'])
            ok = np.median(np.linalg.norm(points - np.median(points, axis=0), axis=1)) <= .15
            if not ok:
                near_idx = self._near_quality_indices(track)
                if len(near_idx) >= 2:
                    npts = points[near_idx]
                    ok = np.median(np.linalg.norm(npts - np.median(npts, axis=0), axis=1)) <= .15
            if ok and not _check_confirmed_alias(self, mid):
                tracks.append(mid)
        return sorted(tracks, key=lambda mid: (-self.tracks[mid]['quality_stamps'][-1], mid))

    def _approach_needs_turn(self, mid, target, robot, now):
        track = self.tracks[mid]
        if (mid != self.targeting or track.get('reacquire_turned') or not self.goal
                or now - self.action_start < 1. or now - track['quality_stamps'][-1] < 1.
                or np.linalg.norm(target[:2] - robot) > 1.75
                or np.linalg.norm(self.approach_endpoint - robot) < .4):
            return False
        rotation = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform.rotation
        heading = math.atan2(2 * (rotation.w * rotation.z + rotation.x * rotation.y),
                             1 - 2 * (rotation.y**2 + rotation.z**2))
        bearing = math.atan2(target[1] - robot[1], target[0] - robot[0])
        return abs(math.remainder(bearing - heading, 2 * math.pi)) > .45

    def _reacquire_tick(self, ids, now, robot):
        busy = self.goal or self.pending
        if busy and (self.cancel_requested or now - self.action_start > self.action_timeout):
            return False
        if busy and self.action_kind == 'approach' and self.targeting is not None:
            if self.tracks[self.targeting]['confirmed']:
                self.cancel()
                return True
        interruptible = self.action_kind in ('explore', 'coverage', 'structure_view', 'scan')
        if busy and (not interruptible and self.action_kind != 'approach'
                     or self.action_kind == 'scan' and not self.goal):
            return False
        if now < self.observe_until:
            return False

        for mid in ids:
            track = self.tracks[mid]
            stamp = track.get('near_quality_stamp', -math.inf)
            if (stamp == track['quality_stamps'][-1] and 0 <= now - stamp <= .75
                    and now - track.get('last_reacquire_hold', -math.inf) >= 6.):
                # A newly decoded near frame can be lost to another step or turn.
                track['last_reacquire_hold'] = now
                self.observe_until = min(now + 1.7, self.started + self.limit)
                if busy:
                    self.cancel()
                self.event('marker_reacquire_hold', id=mid, stamp=stamp, until=self.observe_until)
                return True
        remaining = self.started + self.limit - now
        speed = getattr(self, 'travel_speed', .20)
        if speed <= 0 or remaining <= 1.7:
            return False
        for mid in ids:
            track = self.tracks[mid]
            previous = track.setdefault('reacquire_views', [])
            stale_glimpse = len(track['quality_stamps']) < 5 and now - track['quality_stamps'][-1] > 12.
            if (len(previous) >= (1 if stale_glimpse else 3)
                    or now < track.get('reacquire_after', -math.inf)):
                continue
            try:
                _, normal, standoff, _ = self.target_view(track)
                target = self.tf_point(np.median(track['quality_points'], axis=0))
                if busy and not interruptible and not self._approach_needs_turn(mid, target, robot, now):
                    continue
            except TransformException:
                continue
            # Avoid rescanning a blocked or not-yet-mapped area at the tick frequency.
            track['reacquire_after'] = now + 2.
            grid = self.grid_info()
            scene, res, origin = grid
            if getattr(self, 'raised', None) is not None:
                scene = self.raised.augment(scene, res, origin, key=self.map_version)
            size = self._size_estimate(track)

            def eligible(pts):
                if hasattr(self, '_goal_mask'):
                    return self._goal_mask(pts, *grid, self.scan_clearance, self.virtual_clearance, soft=True)
                return np.ones(len(pts), dtype=bool)

            view = self.measured('marker_reacquire', lambda: reacquire_view(
                scene, res, origin, robot, target, normal, standoff, size, self.camera_k, self.reacquire_height_px,
                previous, eligible, min(remaining - 1.7, 45.) * speed))
            if view is None:
                continue
            xy, path = view
            if busy:
                if not interruptible:
                    # Nav2 normally rotates at the endpoint. When the camera has lost the
                    # ID en route, turn here only if this very spot passes the view filters.
                    if path > .12:
                        continue
                    track['reacquire_turned'] = True
                    self.event('marker_reacquire_reaim', id=mid)
                self.cancel()
                self.need_scan = False
                # Recheck the live map and filters when the cancellation completes.
                track['reacquire_after'] = now
                return True
            yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
            self.targeting = mid
            self.navigate(xy, yaw, 'approach')
            if self.pending or self.goal:
                previous.append(xy.copy())
                self.attempts[mid] = now
                track['attempt_count'] += 1
                self.action_timeout = min(self.action_timeout, max(5., path / speed * 1.6 + 8.), remaining)
                self.event('marker_reacquire_view', id=mid, attempt=len(previous), x=float(xy[0]),
                           y=float(xy[1]), yaw=yaw, path_m=path, timeout_s=self.action_timeout,
                           quality_stamp=track['quality_stamps'][-1])
                return True
            self.targeting = None
        return False

    def cancel(self):
        self.cancel_requested = True
        if self.goal:
            self.goal.cancel_goal_async()

    def _dispatch_structure_pair(self, navigate, xy, yaw, pair):
        # The demo can veto the goal, substitute coverage, or split it into weave legs.
        # Only a native structure-view send within this call can acquire the pair.
        self._dispatch_pair = pair
        try:
            navigate(xy, yaw, 'structure_view')
        finally:
            self._dispatch_pair = None

    def _structure_completion(self, future, status):
        action = self._structure_action
        if action.future is not future:
            return
        self._structure_action = None
        if (action.handle is not self.goal or self.action_kind != 'structure_view'
                or status != 4 or self.cancel_requested or self.finished
                or self.started is None or self.now() >= self.started + self.limit):
            return
        if action.continuation is not None:
            # Transfer eligibility one successful native segment at a time. Clearing
            # or replacing the sweep for a recovery/inspection invalidates the chain.
            if self.sweep_queue and self.sweep_queue[0] is action.continuation:
                self.sweep_queue[0] = (*action.continuation, action.pair)
            return
        mid, sibling = action.pair
        for index, entry in enumerate(self.local_views):
            if entry is sibling:
                del self.local_views[index]
                self.event('structure_sibling_retired', source_id=mid,
                           x=float(sibling[0][0]), y=float(sibling[0][1]))
                break

    def send(self, client, goal, kind, timeout=45.):
        self.pending, self.action_kind = True, kind
        self.action_start, self.cancel_requested = self.now(), False
        self.action_timeout = timeout
        request = client.send_goal_async(goal)
        if getattr(self, 'structure_pair_retire', False):
            self._structure_action = None
            if kind == 'structure_view' and client is self.nav and self._dispatch_pair is not None:
                sweep = getattr(self, 'sweep_queue', ())
                self._structure_action = _StructureAction(request, self._dispatch_pair, sweep[0] if sweep else None)
        request.add_done_callback(self.accepted)

    def accepted(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.event('action_error', error=str(exc))
            self.pending = False
            return
        self.pending = False
        if not handle.accepted:
            self.event('goal_rejected', kind=self.action_kind)
            self.goal = None
            return
        self.goal = handle
        result = handle.get_result_async()
        action = getattr(self, '_structure_action', None)
        if action is not None and action.future is future:
            action.future, action.handle = result, handle
        result.add_done_callback(self.result)
        if self.finished or self.cancel_requested:
            handle.cancel_goal_async()

    def result(self, future):
        kind = self.action_kind
        try:
            status = future.result().status
        except Exception:
            status = -1
        self.event('action_result', kind=kind, status=status)
        if getattr(self, '_structure_action', None) is not None:
            self._structure_completion(future, status)
        self.goal, self.pending = None, False
        if kind in ('explore','coverage'):
            self.need_scan = True
        elif kind == 'approach':
            self.observe_until = self.now()+2.
            self.need_scan=True
            self.force_scan=True
        elif kind == 'structure_view':
            self.observe_until=self.now()+1.2
        elif kind == 'scan':
            self.need_scan = self.force_scan
            if status == 4:
                try:self.observed.append(self.robot().copy())
                except TransformException:pass

    def navigate(self, xy, yaw, kind, *, behavior_tree=''):
        if self.marker_reacquire and kind == 'approach':
            self.approach_endpoint = np.asarray(xy).copy()
        # Demo's legacy marker pull is dispatched as coverage with the travel heading.
        # Keep its filtered destination and action accounting; centre the measured ID.
        if self.marker_reacquire and kind == 'coverage':
            pull = getattr(getattr(self, 'pulls', None), 'active', None)
            if pull and tuple(xy) == pull[1] and pull[0] in self._reacquire_tracks():
                try:
                    target = self.tf_point(np.median(self.tracks[pull[0]]['quality_points'], axis=0))
                    yaw = math.atan2(target[1] - xy[1], target[0] - xy[0])
                except TransformException:
                    pass
        goal = NavigateToPose.Goal()
        goal.behavior_tree = behavior_tree
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = map(float, xy)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        timeout, path_m = 45., None
        if self.adaptive and self.map_msg is not None:
            try:
                grid, res, origin = self.grid_info()
                robot = self.robot()
                field = geodesic_field(safe_grid(grid, res, robot, origin), res, origin, robot)
                row, col = world_to_cell(xy, res, origin)
                if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and np.isfinite(field[row, col]):
                    path_m = float(field[row, col])
                    # At 0.25 m/s a long valid path can exceed the former fixed 45 s.
                    timeout = float(np.clip(14.+path_m/.20, 45., 100.))
            except TransformException:
                pass
        self.event('navigate', kind=kind, x=float(xy[0]), y=float(xy[1]),
                   path_distance_m=path_m, action_timeout_sec=timeout)
        self.send(self.nav, goal, kind, timeout)

    def report(self, reason=None):
        grid_data = self.grid_info() if self.map_msg is not None else None
        targets = []
        for mid, tr in sorted(self.tracks.items()):
            try:
                p = self.tf_point(self.point_estimate(tr))
            except TransformException:
                continue
            px, py = float(p[0]), float(p[1])
            if not tr['confirmed'] and grid_data is not None:
                grid, res, origin = grid_data
                rr, cc = world_to_cell((px, py), res, origin)
                if not (0 <= rr < grid.shape[0] and 0 <= cc < grid.shape[1]) or grid[rr, cc] < 0:
                    snapped = snap_target_to_surface(grid, res, origin, (px, py), max_snap=1.0)
                    px, py = float(snapped[0]), float(snapped[1])
            targets.append(dict(id=mid, x=px, y=py, z=float(p[2]),
                                confirmed=tr['confirmed'], observations=len(tr['points']), closest_m=tr['closest'],
                                quality_observations=len(tr['quality_points']),
                                odom_xyz=self.point_estimate(tr).tolist(),
                                observation_span_sec=tr['stamps'][-1]-tr['stamps'][0]))
        data = dict(state='finished' if self.finished else ('running' if self.started is not None else 'waiting'),
                    reason=reason, elapsed_sec=0. if self.started is None else self.now()-self.started,
                    time_limit_sec=self.limit, targets=targets, frame='map')
        data['navigation_states']=dict(self.navigation_readiness.states)
        try:
            transform = self.tf.lookup_transform('map', 'odom', rclpy.time.Time()).transform
            t, q = transform.translation, transform.rotation
            data['map_to_odom'] = dict(xyz=[t.x, t.y, t.z], quaternion_xyzw=[q.x, q.y, q.z, q.w])
        except TransformException:
            pass
        temporary = self.out/'mission.json.tmp'
        temporary.write_text(json.dumps(data, indent=2))
        temporary.replace(self.out/'mission.json')
        self.status_pub.publish(String(data=json.dumps(data)))
        array = MarkerArray()
        for t in targets:
            if t['observations'] < 5:
                continue
            for ns, typ in [('targets', Marker.SPHERE), ('labels', Marker.TEXT_VIEW_FACING)]:
                m = Marker()
                m.header.frame_id, m.header.stamp = 'map', self.get_clock().now().to_msg()
                m.ns, m.id, m.type, m.action = ns, t['id'], typ, Marker.ADD
                m.pose.position.x, m.pose.position.y = t['x'], t['y']
                m.pose.position.z = .15 if ns == 'targets' else .5
                m.pose.orientation.w = 1.
                m.scale.x = m.scale.y = m.scale.z = .20
                m.color.r, m.color.g, m.color.a = (0.1 if t['confirmed'] else 1.), .9, 1.
                m.text = f"ID {t['id']} ({t['x']:.2f}, {t['y']:.2f})"
                array.markers.append(m)
        self.markers.publish(array)
        return data

    def finish(self, reason):
        if self.finished:
            return
        self.finished = True
        self.cancel()
        self.stop.publish(Bool(data=True))
        self.velocity.publish(Twist())
        self.event('finished', reason=reason)
        (self.out/'planner_metrics.json').write_text(json.dumps(dict(
            mission_mode='adaptive' if self.adaptive else 'baseline',
            surface_memory_cells=len(self.visibility.seen),
            timings_ms={name: dict(calls=len(values), median=float(np.median(values)),
                                  p95=float(np.percentile(values, 95)), total=float(sum(values)))
                        for name, values in self.timings.items()}), indent=2))
        np.savez_compressed(self.out/'visibility_memory.npz',
                            seen_xy=np.asarray(list(self.visibility.seen),dtype=int).reshape(-1,2),
                            cell_size=self.visibility.cell_size)
        report = self.report(reason)
        with (self.out/'markers.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'x', 'y'])
            for target in report['targets']:
                if target['confirmed']:
                    writer.writerow([target['id'], target['x'], target['y']])
        (self.out/'markers.json').write_text(json.dumps(report['targets'], indent=2))
        if self.map_msg is not None:
            grid, res, origin = self.grid_info()
            image = occupancy_to_pgm(grid)
            cv2.imwrite(str(self.out/'map.pgm'), image)
            (self.out/'map.yaml').write_text(
                f'image: map.pgm\nmode: trinary\nresolution: {res}\norigin: {origin}\n'
                'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
            from osp_tb4.core import annotated_map_image
            preview = annotated_map_image(grid, res, origin, report['targets'])
            cv2.imwrite(str(self.out/'map_with_markers.png'), preview)

    def _structure_tier_clear(self, robot, pts):
        """Return boolean mask of structure viewpoints whose destination clears active raised obstacles."""
        arr = np.asarray(pts, dtype=float)
        if not len(arr):
            return np.ones(0, dtype=bool)
        pts = np.atleast_2d(arr)[:, :2]
        tiers = getattr(self, 'tiers', None)
        layer = getattr(self, 'raised', None)
        if (tiers is None or layer is None
                or not getattr(tiers, 'clearance', 0.0)
                or (getattr(tiers, 'tier', 1) != 1 and not getattr(tiers, 'all_tiers', False))):
            return np.ones(len(pts), dtype=bool)
        radius = tiers.clearance + layer.cell / math.sqrt(2)
        obs = np.asarray(tiers._obstacles(layer), float).reshape(-1, 2)
        if not np.isfinite(obs).all() or not math.isfinite(radius):
            return np.zeros(len(pts), dtype=bool)
        if not len(obs):
            return np.ones(len(pts), dtype=bool)
        diff = obs[None, :, :] - pts[:, None, :]
        d2 = np.einsum('ijk,ijk->ij', diff, diff)
        return ~np.any(d2 <= radius ** 2, axis=1)

    def tick(self):
        now = self.now()
        if now != self.last_clock:
            self.last_clock, self.clock_wall = now, time.monotonic()
        if self.finished:
            self.velocity.publish(Twist())
            return
        if self.started is None and now-self.last_status>2.:
            self.report()
            self.last_status=now
        if self.started is not None and time.monotonic()-self.clock_wall > 10:
            self.finish('clock_stalled')
            return
        try:
            robot = self.robot()
        except TransformException:
            if self.started is not None and now-self.started >= self.limit:
                self.finish('timeout')
            return
        if self.started is None:
            if not (self.requested and self.map_msg and self.navigation_readiness.ready
                    and self.nav.server_is_ready() and self.spin.server_is_ready()):
                return
            self.started = now
            self.navigation_readiness.enabled=False
            self.stop.publish(Bool(data=False))
            self.event('started')
        if now-self.started >= self.limit:
            self.finish('timeout')
            return
        if sum(t['confirmed'] for t in self.tracks.values()) >= self.target_count:
            self.finish('all_targets_found')
            return
        if now-self.last_status > 2:
            self.report()
            self.last_status = now
        qualified = self._reacquire_tracks() if self.marker_reacquire else ()
        if self.marker_reacquire and self._reacquire_tick(qualified, now, robot):
            return
        planned_ids = {mid for mid in qualified if self.camera_k is not None
                       and self.tracks[mid]['normals'] and self.tracks[mid]['sizes']}
        candidates = [mid for mid, t in self.tracks.items() if mid not in planned_ids and not t['confirmed'] and needs_inspection(
            len(t['points']),len(t['quality_points']),t['stamps'][-1],self.attempts.get(mid,-100.),now)
            and (t['attempt_count']<3 or t['stamps'][-1]>self.attempts.get(mid,-100.))
            and not _check_confirmed_alias(self, mid)]
        if self.goal or self.pending:
            if now-self.action_start > self.action_timeout:
                self.cancel()
            elif candidates and self.action_kind in ('explore','coverage','structure_view'):
                # Only interrupt a frontier when an observation viewpoint is
                # already reachable. Distant detections behind unknown cells
                # must not repeatedly cancel useful exploration.
                grid, res, origin = self.grid_info()
                for mid in candidates:
                    try:
                        p,normal,standoff,bearing = self.target_view(self.tracks[mid])
                    except TransformException:
                        continue
                    if self.approach(grid, res, origin, robot, p[:2],normal,standoff,bearing) is not None:
                        self.cancel()
                        self.need_scan = False
                        break
            return
        if now < self.observe_until:
            return
        grid, res, origin = self.grid_info()
        for mid in candidates:
            try:
                p,normal,standoff,bearing = self.target_view(self.tracks[mid])
            except TransformException:
                continue
            xy = self.approach(grid, res, origin, robot, p[:2],normal,standoff,bearing)
            if xy is not None:
                # A map that does not yet expose a reachable viewpoint is not
                # an inspection attempt. Keep a strong one-frame clue pending.
                self.attempts[mid] = now
                self.tracks[mid]['attempt_count']+=1
                self.event('inspection',id=mid,attempt=self.tracks[mid]['attempt_count'],
                    view_bearing=bearing,quality_observations=len(self.tracks[mid]['quality_points']))
                if self.marker_reacquire:
                    self.targeting = mid
                self.navigate(xy, math.atan2(p[1]-xy[1], p[0]-xy[0]), 'approach')
                return
        if self.need_scan:
            angle, novel = float(2*math.pi), -1
            force=self.force_scan
            self.force_scan=False
            if not force and self.adaptive and self.observed and now-self.last_full_scan < 90.:
                try:
                    tr = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time()).transform
                    q = tr.rotation
                    yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
                    angle, novel = self.measured('scan_planning', lambda: self.visibility.scan_angle(
                        grid, res, origin, robot, yaw))
                except TransformException:
                    return
                if abs(angle) < .25:
                    self.event('scan_skipped', novel_rays=novel)
                    self.need_scan = False
                    self.observe_until = now+.8
                    self.observed.append(robot.copy())
                    return
            else:
                self.last_full_scan = now
            goal = Spin.Goal()
            goal.target_yaw = float(angle)
            goal.time_allowance.sec = 25
            self.scan_is_full=abs(angle)>6.
            self.event('scan', angle_rad=angle, novel_rays=novel)
            self.send(self.spin, goal, 'scan')
            return
        while self.pending_structures:
            mid=self.pending_structures.popleft()
            try:target=self.tf_point(self.point_estimate(self.tracks[mid]))[:2]
            except TransformException:continue
            centre,views=self.measured('structure_view_planning',lambda:structure_viewpoints(
                grid,res,origin,robot,target))
            if centre is None or any(np.linalg.norm(centre-old)<.6 for old in self.inspected_structures):
                continue
            self.inspected_structures.append(centre)
            if views:
                pts = np.asarray([v[0][:2] for v in views], dtype=float)
                keep = np.ones(len(views), dtype=bool)
                if hasattr(self, '_goal_mask'):
                    keep &= np.asarray(self._goal_mask(
                        pts, grid, res, origin,
                        getattr(self, 'scan_clearance', 0.0),
                        getattr(self, 'virtual_clearance', 0.0),
                        soft=True,
                    ), dtype=bool)
                if getattr(self, 'tiers', None) is not None and getattr(self, 'raised', None) is not None:
                    keep &= self._structure_tier_clear(robot, pts)
                views = [v for v, ok in zip(views, keep) if ok]
            if not views:
                continue
            if getattr(self, 'structure_pair_retire', False) and len(views) == 2:
                # A fresh slot identifies this batch even when two sources share coordinates.
                xy, face = views[1]
                sibling = (xy, face)
                views = [(*views[0], (mid, sibling)), sibling]
            self.local_views.extendleft(reversed(views))
            self.event('structure_views',source_id=mid,count=len(views),centre=centre.tolist())
        if self.local_views:
            entry = self.local_views.popleft()
            xy, face = entry[:2]
            self.visited.append(xy)
            yaw = math.atan2(face[1]-xy[1], face[0]-xy[0])
            if len(entry) == 3:
                self._dispatch_structure_pair(self.navigate, xy, yaw, entry[2])
            else:
                self.navigate(xy, yaw, 'structure_view')
            return
        points = frontier_goals(grid, res, origin, robot, self.visited)
        if not points:
            viewpoints = self.measured('viewpoint_planning', lambda: self.visibility.goals(
                grid, res, origin, robot, self.visited)) if self.adaptive else []
            if not viewpoints:
                viewpoints=coverage_goals(grid,res,origin,robot,self.observed,self.visited)
            if viewpoints:
                xy=viewpoints[0]
                self.visited.append(xy)
                self.navigate(xy,math.atan2(xy[1]-robot[1],xy[0]-robot[0]),'coverage')
                return
            self.visited.clear()
            self.need_scan = True
            self.observe_until = now+1.
            return
        xy = points[0]
        self.visited.append(xy)
        self.navigate(xy, math.atan2(xy[1]-robot[1], xy[0]-robot[0]), 'explore')


def main():
    rclpy.init()
    node = Autopilot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if rclpy.ok() and node.started is not None:
            node.finish('interrupted')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
