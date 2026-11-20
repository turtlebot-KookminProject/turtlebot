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
                          MIN_CONFIRM_EDGE_PX, observation_standoff, needs_inspection,structure_viewpoints)
from osp_tb4.readiness import LifecycleReadiness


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
        self.visibility = VisibilityPlanner()
        self.bridge = CvBridge()
        self.camera_k = None
        self.last_depth = -100.
        self.last_full_scan = -100.
        self.timings = {}
        self.approach_cache = None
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
        self.create_subscription(MarkerArray, '/aruco/observations', self.observations, 10)
        if self.adaptive:
            self.create_subscription(CameraInfo, '/oakd/rgb/camera_info', self.camera_info, qos_profile_sensor_data)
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
        geometry_key = (None if normal is None else tuple(np.round(normal, 1)), round(standoff, 1),bearing)
        if self.approach_cache is not None:
            version, when, previous_robot, previous_target, previous_geometry, goal = self.approach_cache
            if (version == self.map_version and self.now()-when < 1.
                    and np.linalg.norm(robot-previous_robot) < .12
                    and np.linalg.norm(target-previous_target) < .08 and geometry_key == previous_geometry):
                return goal
        goal = self.measured('approach', lambda: approach_goal(
            grid, resolution, origin, robot, target, standoff=standoff,
            require_visibility=self.adaptive, surface_normal=normal,view_bearing=bearing))
        self.approach_cache = (self.map_version, self.now(), robot.copy(), target.copy(), geometry_key, goal)
        return goal

    def point_estimate(self, track):
        points = track['quality_points'] if len(track['quality_points']) >= 5 else track['points']
        return np.median(points, axis=0)

    def target_view(self, track):
        position = self.tf_point(self.point_estimate(track))
        normal = None
        if track['normals']:
            vector = np.median(track['normals'], axis=0)
            normal = (self.tf_point(vector)-self.tf_point([0.,0.,0.]))[:2]
            normal /= max(np.linalg.norm(normal), 1e-8)
        size = float(np.median(track['sizes'])) if track['sizes'] else 0.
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
                normals=deque(maxlen=30), sizes=deque(maxlen=30),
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
            if isinstance(metadata,dict):
                normal=np.asarray(metadata.get('normal_odom',[]),float)
                size=metadata.get('size_m',0.)
                if normal.shape==(3,) and np.isfinite(normal).all():tr['normals'].append(normal)
                if isinstance(size,(int,float)) and math.isfinite(size) and size>0:tr['sizes'].append(size)
                edge=metadata.get('minimum_edge_px',0.)
                if (isinstance(edge,(int,float)) and math.isfinite(edge) and edge>=MIN_CONFIRM_EDGE_PX
                        and metadata.get('quiet_zone_passed',False)):
                    tr['quality_points'].append(xyz)
                    tr['quality_stamps'].append(ts)
                    tr['quality_closest']=min(tr['quality_closest'],float(np.linalg.norm(xyz[:2]-robot_odom[:2])))
            if len(tr['quality_points']) >= 5 and tr['quality_stamps'][-1]-tr['quality_stamps'][0] >= .8:
                points = np.asarray(tr['quality_points'])
                spread = float(np.median(np.linalg.norm(points-np.median(points, axis=0), axis=1)))
                # Leave 10 cm for RGB-D/SLAM error and callback timing, rather
                # than confirming at an estimated 1.997 m but physically 2.005 m.
                if spread <= .15 and tr['quality_closest'] <= 1.9 and not tr['confirmed']:
                    tr['confirmed'] = True
                    self.event('target_confirmed', id=m.id, observations=len(points), closest=tr['quality_closest'])
                    self.pending_structures.append(m.id)
                    if not (self.action_kind=='scan' and self.scan_is_full and self.now()-self.action_start<30.):
                        self.need_scan=True
                        self.force_scan=True
                    if self.action_kind in ('explore','coverage','structure_view') and (self.goal or self.pending):
                        self.cancel()

    def cancel(self):
        self.cancel_requested = True
        if self.goal:
            self.goal.cancel_goal_async()

    def send(self, client, goal, kind, timeout=45.):
        self.pending, self.action_kind = True, kind
        self.action_start, self.cancel_requested = self.now(), False
        self.action_timeout = timeout
        client.send_goal_async(goal).add_done_callback(self.accepted)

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
        handle.get_result_async().add_done_callback(self.result)
        if self.finished or self.cancel_requested:
            handle.cancel_goal_async()

    def result(self, future):
        kind = self.action_kind
        try:
            status = future.result().status
        except Exception:
            status = -1
        self.event('action_result', kind=kind, status=status)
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

    def navigate(self, xy, yaw, kind):
        goal = NavigateToPose.Goal()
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
        targets = []
        for mid, tr in sorted(self.tracks.items()):
            try:
                p = self.tf_point(self.point_estimate(tr))
            except TransformException:
                continue
            targets.append(dict(id=mid, x=float(p[0]), y=float(p[1]), z=float(p[2]),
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
        candidates = [mid for mid, t in self.tracks.items() if not t['confirmed'] and needs_inspection(
            len(t['points']),len(t['quality_points']),t['stamps'][-1],self.attempts.get(mid,-100.),now)
            and (t['attempt_count']<3 or t['stamps'][-1]>self.attempts.get(mid,-100.))]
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
            self.local_views.extendleft(reversed(views))
            if views:self.event('structure_views',source_id=mid,count=len(views),centre=centre.tolist())
        if self.local_views:
            xy,face=self.local_views.popleft()
            self.visited.append(xy)
            self.navigate(xy,math.atan2(face[1]-xy[1],face[0]-xy[0]),'structure_view')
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
