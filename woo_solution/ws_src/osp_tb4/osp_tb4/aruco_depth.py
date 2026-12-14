"""DICT_ARUCO_ORIGINAL detection from synchronised RGB + aligned metric depth."""
from collections import deque
from pathlib import Path
from threading import Lock
import importlib
import json
import math
import os
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException
from .core import (project_depth, transform_point, aruco_components, square_marker_candidate,
                   quiet_zone_sides, marker_geometry, ippe_square_pose)
from .core import phone_bezel, phone_view, depth_grid
from .sync import ExactPairBuffer
from .core import MIN_CONFIRM_EDGE_PX


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec*1e-9


class ArucoDepth(Node):
    def __init__(self):
        super().__init__('aruco_depth')
        cv2.setNumThreads(1)
        self.declare_parameter('output_dir', '/tmp/osp_results')
        self.output_dir = Path(self.get_parameter('output_dir').value)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.phone_gate = self.declare_parameter('phone_gate', False).value
        self.rgb_compressed = self.declare_parameter('rgb_compressed', False).value
        self.exposure_trace = os.getenv('TB4_EXPOSURE_TIMING') in ('observe', 'correct')
        self.restore = None
        self._metrics_lock = Lock()
        self._odom_rates = deque(maxlen=64)
        self._odom_lock = Lock()
        self._last_motion_retry = -float('inf')
        self.motion_retry_min_interval = float(self.declare_parameter('motion_retry_min_interval_s', 0.20).value)
        # The pinned mart launcher forwards the retry switch but leaves the
        # other detector settings in the profile JSON. Explicit ROS values win.
        motion_defaults = {}
        if os.environ.get('TB4_MOTION_PARAMS_FROM_ENV') == '1':
            try:
                profile = json.loads(os.environ.get('TB4_AUTOPILOT_PARAMS') or '{}')
            except (ValueError, RecursionError):
                profile = None
            if isinstance(profile, dict):
                for key in ('motion_wiener_gray', 'motion_exposure_sync'):
                    if type(profile.get(key)) is bool:
                        motion_defaults[key] = profile[key]
                seconds = profile.get('motion_exposure_sec')
                if type(seconds) is float and 0.0 <= seconds <= 0.05:
                    motion_defaults['motion_exposure_sec'] = seconds
        self.motion_wiener_gray = self.declare_parameter(
            'motion_wiener_gray', motion_defaults.get('motion_wiener_gray', False)).value
        self.motion_exposure_sync = self.declare_parameter(
            'motion_exposure_sync', motion_defaults.get('motion_exposure_sync', False)).value or self.motion_wiener_gray
        if self.motion_exposure_sync:
            # No implicit 25 ms measurement. An explicit setting can mirror the K1 AE limit.
            self.motion_exposure_sec = self.declare_parameter(
                'motion_exposure_sec', motion_defaults.get('motion_exposure_sec', 0.0)).value
        else:
            self.motion_exposure_sec = float(self.declare_parameter('motion_exposure_sec', 0.025).value)
        tf_timeout_default = 0.05
        env_tf_to = os.environ.get('TB4_ARUCO_TF_TIMEOUT_S', '').strip()
        if env_tf_to:
            try:
                val_tf_to = float(env_tf_to)
                if math.isfinite(val_tf_to) and 0.0 < val_tf_to <= 1.0:
                    tf_timeout_default = val_tf_to
            except ValueError:
                pass
        self.tf_lookup_timeout_s = float(self.declare_parameter('tf_lookup_timeout_s', tf_timeout_default).value)
        if not math.isfinite(self.tf_lookup_timeout_s) or not (0.0 < self.tf_lookup_timeout_s <= 1.0):
            self.tf_lookup_timeout_s = 0.05
        if self.declare_parameter('motion_published_retry', False).value:
            from .motion_rgb import restore_bgr
            self.restore = restore_bgr
            if self.motion_wiener_gray:
                from .motion_rgb import restore_gray
                self.restore = restore_gray
            try:
                from nav_msgs.msg import Odometry
                self.create_subscription(Odometry, '/odom', self._on_odom, qos_profile_sensor_data)
            except ImportError:
                pass
        self.saved_restored_ids = set()
        self.restored_rejected = set()
        self.phone_history = {}
        self.best_depth = {}
        self.bridge = CvBridge()
        self.pairs = ExactPairBuffer(limit=10)
        self.metrics=dict(rgb_received=0,depth_received=0,paired=0,tf_failed=0,
                          tf_fallback_ok=0,
                          candidates=0,observations=0,provisional=0,
                          rgb_width=None,rgb_height=None,depth_width=None,depth_height=None,
                          rgb_decode_failed=0)
        self.k = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        # The shared factory handles OpenCV 4.6's required factory constructor.
        self.dictionary, self.params, self.detector = aruco_components()
        self.pub = self.create_publisher(MarkerArray, '/aruco/observations', 10)
        self._depth_relay_pub = None
        self._last_depth_relay = -float('inf')
        if self.declare_parameter('depth_local_relay', False).value:
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            self._depth_relay_pub = self.create_publisher(
                Image, '/demo/depth_for_autopilot',
                QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))
        self.corner_pair_pub = None
        if self.declare_parameter('box_corner_probe', False).value:
            from std_msgs.msg import Header
            self.corner_pair_pub = self.create_publisher(Header, '/demo/corner_rgbd_pair', qos_profile_sensor_data)
        self.weak_cue_pub = None
        if self.declare_parameter('weak_visual_cue', False).value:
            from geometry_msgs.msg import Vector3Stamped
            self.weak_cue_message = Vector3Stamped
            self.weak_cue_pub = self.create_publisher(Vector3Stamped, '/aruco/weak_visual_cue', 1)
            self.last_cue_probe = -float('inf')
        # v3.2 (default off): gate-rejected decodes go out as hints on their own topic, never as observations.
        self.hint_pub = None
        if self.declare_parameter('marker_hints', False).value:
            self.hint_pub = self.create_publisher(MarkerArray, '/aruco/marker_hints', 10)
            self.hint_min_px = float(self.declare_parameter('marker_hint_min_px', 8.0).value)
        self.debug = self.create_publisher(Image, '/aruco/debug_image', 2)
        self.monitoring_start = time.monotonic()
        self.create_subscription(CameraInfo, '/oakd/rgb/camera_info', self.info, qos_profile_sensor_data)
        self.create_subscription(Image, '/oakd/stereo/image_raw', self.depth, qos_profile_sensor_data)
        rgb_topic = '/oakd/rgb/preview/image_raw'
        if self.rgb_compressed:
            self.create_subscription(CompressedImage, rgb_topic + '/compressed', self.rgb, qos_profile_sensor_data)
        else:
            self.create_subscription(Image, rgb_topic, self.rgb, qos_profile_sensor_data)
        self.seen = set()
        self.rejected = set()
        self.last_sample = {}
        self.create_timer(2.,self.save_metrics)

    def _metric_inc(self, key, delta=1):
        with self._metrics_lock:
            self.metrics[key] = self.metrics.get(key, 0) + delta

    def _metric_set(self, **kwargs):
        with self._metrics_lock:
            self.metrics.update(**kwargs)

    def _on_odom(self, msg):
        ts_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if self.motion_exposure_sync:
            try:
                value = msg.twist.twist.angular.z
            except AttributeError:
                value = None
            # Bounded comparison rejects NaN, infinities and huge ints before float conversion.
            valid = isinstance(value, (int, float)) and not isinstance(value, bool) and 0 < abs(value) <= 1.0
            # Keep the timestamp so nearest-sample matching cannot reuse an older valid rate.
            wz = float(value) if valid else None
        else:
            wz = float(msg.twist.twist.angular.z)
        with self._odom_lock:
            self._odom_rates.append((ts_ns, time.monotonic(), wz))

    def _yaw_rate_at(self, stamp, max_age=0.25):
        with self._odom_lock:
            samples = list(self._odom_rates)
        if not samples:
            return None
        target_ns = (stamp.sec * 1_000_000_000 + stamp.nanosec) if hasattr(stamp, 'sec') else int(stamp)
        if target_ns > 0:
            max_ns = int(max_age * 1_000_000_000)
            stamped = [(abs(ts_ns - target_ns), -idx, wz) for idx, (ts_ns, _, wz) in enumerate(samples) if ts_ns > 0]
            if stamped:
                diff_ns, _, wz = min(stamped, key=lambda item: (item[0], item[1]))
                return wz if diff_ns <= max_ns else None
        if self.motion_exposure_sync:
            return None  # Receipt time alone cannot associate motion with an exposure.
        now = time.monotonic()
        _, mono, wz = samples[-1]
        return wz if now - mono <= max_age else None

    def info(self, msg):
        self.k = np.array(msg.k).reshape(3, 3)

    def depth(self, msg):
        with self._metrics_lock:
            self.metrics['depth_received'] += 1
            self.metrics.update(depth_width=msg.width, depth_height=msg.height)
        if self._depth_relay_pub is not None:
            now = time.monotonic()
            if now - self._last_depth_relay >= 0.18:
                self._last_depth_relay = now
                self._depth_relay_pub.publish(msg)
        self.receive('depth', msg.header, msg)

    def rgb(self, msg, *, exposure_s=None):
        self._metric_inc('rgb_received')
        if self.rgb_compressed:
            try:
                image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                image = None
            if image is None:
                self._metric_inc('rgb_decode_failed')
                return
            height, width = image.shape[:2]
        else:
            image = msg  # Keep raw conversion deferred until an exact pair is available.
            height, width = msg.height, msg.width
        self._metric_set(rgb_width=width, rgb_height=height)
        if self.motion_exposure_sync and exposure_s is not None:
            # A camera adapter or replay can supply seconds with this very RGB
            # capture. Carry them through exact pairing and the Nano queue.
            self.receive('rgb', msg.header, (msg.header, image, exposure_s))
            return
        self.receive('rgb', msg.header, (msg.header, image))

    def receive(self, kind, header, payload):
        key = (header.stamp.sec, header.stamp.nanosec, header.frame_id)
        pair = self.pairs.push(kind, key, payload)
        if pair is not None:
            self._metric_inc('paired')
            self.process_pair(*pair)

    def save_metrics(self):
        with self._metrics_lock:
            data=dict(self.metrics,unmatched_dropped=self.pairs.dropped,
                      monitoring_interval_s=time.monotonic() - self.monitoring_start,
                      pending_rgb=len(self.pairs.rgb),pending_depth=len(self.pairs.depth),
                      synchronization='Exact acquisition stamp and optical frame; either arrival order')
        temp=self.output_dir/'perception_metrics.tmp.json'
        temp.write_text(json.dumps(data,indent=2));temp.replace(self.output_dir/'perception_metrics.json')

    def _publish_weak_cue(self, header, gray, decoded, rejected, qualified=()):
        from .weak_visual_cue import best_patch, optical_ray
        now = time.monotonic()
        if now - self.last_cue_probe < .18:
            return
        self.last_cue_probe = now
        candidate = best_patch(gray, decoded, rejected, qualified)
        if candidate is not None:
            ray = optical_ray(candidate[1], self.k)
            if ray is not None:
                msg = self.weak_cue_message()
                msg.header = header
                msg.vector.x, msg.vector.y, msg.vector.z = map(float, ray)
                self.weak_cue_pub.publish(msg)

    @staticmethod
    def hint_marker(c, mid, k, t, q, header_stamp, reason, point_optical=None):
        """A gate-rejected decode as a hint: odom camera origin + odom ray (+ depth point if valid).

        Published only on /aruco/marker_hints (ns 'aruco_hint'); it never reaches /aruco/observations."""
        quad = np.asarray(c, float).reshape(4, 2)
        edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        u, v = quad.mean(axis=0)
        ray = np.array([(u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], 1.])
        ray /= np.linalg.norm(ray)
        quat = [q.x, q.y, q.z, q.w]
        ray_odom = transform_point(ray, [0., 0., 0.], quat)
        meta = dict(size_px=float(edges.max()), min_edge_px=float(edges.min()), ray_odom=ray_odom.tolist(),
                    camera_odom=[float(t.x), float(t.y), float(t.z)], reason=reason, point_odom=None)
        if point_optical is not None and .2 < float(point_optical[2]) < 10.:
            meta['point_odom'] = transform_point(point_optical, [t.x, t.y, t.z], quat).tolist()
        m = Marker()
        m.header.frame_id, m.header.stamp = 'odom', header_stamp
        m.ns, m.id, m.type, m.action = 'aruco_hint', int(mid), Marker.ARROW, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = float(t.x), float(t.y), float(t.z)
        m.pose.orientation.w = 1.
        m.scale.x, m.scale.y, m.scale.z = .5, .03, .03
        m.color.b, m.color.a = 1., .6
        m.text = json.dumps(meta)
        return m, meta['size_px']

    def _clock_now_seconds(self):
        try:
            now_ns = self.get_clock().now().nanoseconds
        except Exception:
            return None
        if isinstance(now_ns, bool) or not isinstance(now_ns, (int, float)):
            return None
        return float(now_ns) * 1e-9

    def _lookup_camera_tf(self, header, timestamp, arrival_now_s=None):
        self._camera_used_fallback = False
        stamp = rclpy.time.Time.from_msg(header.stamp)
        if not hasattr(rclpy, 'duration'):
            try:
                importlib.import_module('rclpy.duration')
            except ImportError:
                pass
        duration_cls = getattr(getattr(rclpy, 'duration', None), 'Duration', None)
        timeout_s = float(getattr(self, 'tf_lookup_timeout_s', 0.05))
        if not math.isfinite(timeout_s) or not (0.0 < timeout_s <= 1.0):
            timeout_s = 0.05
        kwargs = {'timeout': duration_cls(seconds=timeout_s)} if duration_cls is not None else {}
        try:
            try:
                return self.tf.lookup_transform('odom', header.frame_id, stamp, **kwargs)
            except TypeError:
                if not kwargs:
                    raise
                return self.tf.lookup_transform('odom', header.frame_id, stamp)
        except TransformException as exc:
            now_s = self._clock_now_seconds() if arrival_now_s is None else arrival_now_s
            if now_s is None or not (0.0 <= now_s - timestamp <= 0.15):
                raise exc
            tf = self.tf.lookup_transform('odom', header.frame_id, rclpy.time.Time())
            tf_stamp = getattr(getattr(tf, 'header', None), 'stamp', None)
            if tf_stamp is None:
                raise exc
            try:
                tf_stamp_s = stamp_seconds(tf_stamp)
            except Exception:
                raise exc
            if isinstance(tf_stamp_s, bool) or not isinstance(tf_stamp_s, (int, float)):
                raise exc
            if tf_stamp_s > 0.0 and abs(tf_stamp_s - timestamp) <= 0.08:
                self._camera_used_fallback = True
                self._metric_inc('tf_fallback_ok')
                return tf
            raise exc

    def _motion_hints(self, header, image, gray, depth, exposure_s, detect, hint):
        """Isolate restored decodes from observations, phone history and quality samples."""
        from .motion_rgb import predicted_width_px
        yaw = self._yaw_rate_at(header.stamp, max_age=.05)
        if predicted_width_px(self.k, yaw, exposure_s) is None:
            self._metric_inc('motion_rgb_metadata_skip')
            return
        if time.monotonic() - self._last_motion_retry < self.motion_retry_min_interval:
            self._metric_inc('motion_rgb_throttled')
            return
        if np.count_nonzero(np.isfinite(depth) & (depth > .15) & (depth < 10.)) < 9:
            return
        source = gray if self.motion_wiener_gray else image
        restored, gate = self.restore(source, self.k, yaw_rate_z=yaw, exposure_s=exposure_s)
        self._last_motion_retry = time.monotonic()
        self._metric_inc('motion_rgb_' + gate['status'])
        if restored is None:
            return
        pixels = restored if self.motion_wiener_gray else cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detect(pixels)
        if ids is not None:
            self._metric_inc('motion_rgb_hint_candidates', len(ids))
            if self.hint_pub is not None:
                for c, mid in zip(corners, ids.flatten()):
                    hint(c, mid, 'motion_rgb')

    def process_pair(self,rgb,dep,arrival_now_s=None):
        if self.k is None:return
        if getattr(self, 'motion_exposure_sync', False):
            header, image = rgb[:2]
            exposure_s = rgb[2] if len(rgb) == 3 else self.motion_exposure_sec
        else:
            header, image = rgb
        timestamp = stamp_seconds(header.stamp)
        if arrival_now_s is None:
            arrival_now_s = self._clock_now_seconds()
        # This pipeline requires depth registered to the RGB optical frame.
        if dep.header.frame_id != header.frame_id:
            return
        if not self.rgb_compressed:
            image = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(dep, desired_encoding='passthrough')
        if self.restore is not None:
            if ((dep.header.stamp.sec, dep.header.stamp.nanosec) != (header.stamp.sec, header.stamp.nanosec)
                    or not header.frame_id or timestamp <= 0
                    or not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                    or image.dtype != np.uint8 or not isinstance(depth, np.ndarray) or depth.ndim != 2
                    or self.k.shape != (3, 3) or not np.isfinite(self.k).all()
                    or min(self.k[0, 0], self.k[1, 1]) <= 0
                    or not (0 <= self.k[0, 2] < image.shape[1] and 0 <= self.k[1, 2] < image.shape[0])
                    or (dep.encoding == '16UC1' and depth.dtype != np.uint16)
                    or (dep.encoding == '32FC1' and depth.dtype != np.float32)):
                return
        if dep.encoding == '16UC1':
            depth = depth.astype(np.float32)*.001
        elif dep.encoding != '32FC1':
            return
        try:
            scale,dk=depth_grid(image.shape,depth.shape,self.k)
        except ValueError:
            return
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if getattr(self, 'corner_pair_pub', None) is not None:
            h, w = depth.shape
            central = depth[h//4:3*h//4:8, w//4:3*w//4:8]
            if np.count_nonzero(np.isfinite(central) & (central>.2) & (central<4.)) >= 4:
                self.corner_pair_pub.publish(header)
        def detect(pixels):
            return (self.detector.detectMarkers(pixels) if self.detector else
                    cv2.aruco.detectMarkers(pixels, self.dictionary, parameters=self.params))

        corners, ids, rejected = detect(gray)
        if getattr(self, 'motion_exposure_sync', False) and ids is not None and len(ids) == 0:
            ids = None  # OpenCV 5 returns an empty array for a miss.
        can_retry = self.restore is not None and image.shape == (720, 1280, 3)
        if ids is None and not can_retry:
            if self.weak_cue_pub is not None:
                self._publish_weak_cue(header, gray, corners, rejected)
            return
        if ids is not None:
            self._metric_inc('candidates', len(ids))
        try:
            tf = self._lookup_camera_tf(header, timestamp, arrival_now_s=arrival_now_s)
        except TransformException:
            self._metric_inc('tf_failed')
            if self.weak_cue_pub is not None:
                self._publish_weak_cue(header, gray, corners, rejected)
            return
        t, q = tf.transform.translation, tf.transform.rotation
        if can_retry:
            quat = np.array([q.x, q.y, q.z, q.w])
            if not np.isfinite([t.x, t.y, t.z]).all() or not np.isclose(np.linalg.norm(quat), 1., atol=.001):
                self._metric_inc('tf_failed')
                return
        optical_up=transform_point([0.,0.,1.],[0.,0.,0.],[-q.x,-q.y,-q.z,q.w])
        hint_pub = getattr(self, 'hint_pub', None)
        publish_debug = os.environ.get('TB4_DASH_TELEMETRY') != '0' and self.debug.get_subscription_count()

        def annotate(corners, ids):
            annotated = image.copy()
            cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
            return annotated

        def hint(c, mid, reason):
            # Every rejected decode (not only the first per ID); filtering/consistency live in the autopilot.
            try:
                pt = project_depth(c * scale, depth, dk)
                m, px = self.hint_marker(c, mid, self.k, t, q, header.stamp, reason, pt)
            except (ValueError, IndexError, cv2.error):
                return
            if px >= self.hint_min_px:
                hint_pub.publish(MarkerArray(markers=[m]))
                self._metric_inc('hints_published')

        def validate(corners, ids, gray, rejected_ids, reject_prefix):
            out = MarkerArray()
            qualified_quads = [] if self.weak_cue_pub is not None else None
            annotated = annotate(corners, ids) if publish_debug else None
            for c, mid in zip(corners, ids.flatten()):
                geometry = marker_geometry(c,depth,dk,scale)
                quiet_sides=quiet_zone_sides(c,gray)
                if not (geometry is not None and square_marker_candidate(c, depth, dk, optical_up, geometry) and quiet_sides>=2):
                    if hint_pub is not None:
                        hint(c, mid, 'gate')
                    if int(mid) not in rejected_ids:
                        rejected_ids.add(int(mid))
                        name=self.output_dir/f'{reject_prefix}_{mid}'
                        cv2.imwrite(str(name.with_suffix('.png')),image)
                        np.save(str(name.with_suffix('.npy')),depth)
                        name.with_suffix('.json').write_text(json.dumps(dict(id=int(mid),corners=c.tolist(),
                            intrinsics=self.k.tolist(),stamp=timestamp,reason='RGB-D shape / vertical surface / white quiet-zone gate')))
                    continue
                ippe = ippe_square_pose(
                    c, geometry['size_m'], self.k, rgb_d_normal=geometry['normal'], optical_up=optical_up
                )
                ippe_used = bool(
                    ippe is not None
                    and ippe['reproj_err_px'] < 3.5
                    and float(np.dot(ippe['normal'], geometry['normal'])) > 0.5
                    and abs(float(np.dot(ippe['normal'], optical_up))) <= 0.45
                )
                surface_normal = ippe['normal'] if ippe_used else geometry['normal']
                reproj_err_px = float(ippe['reproj_err_px']) if ippe_used else 2.0
                p = project_depth(
                    c * scale, depth, dk, surface_normal=surface_normal if ippe_used else None
                )
                if p is None:
                    if hint_pub is not None:
                        hint(c, mid, 'depth_lift')
                    continue
                xyz = transform_point(p, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
                phone = bool(self.phone_gate and quiet_sides==2 and 0<geometry['size_m']<=.08 and phone_bezel(c,gray))
                qualified = phone and geometry['minimum_edge_px']>=21 and phone_view(
                    self.phone_history.setdefault(int(mid), []), timestamp, xyz, [t.x,t.y])
                if (qualified_quads is not None and geometry['minimum_edge_px'] >= MIN_CONFIRM_EDGE_PX
                        and (quiet_sides >= 3 or qualified)):
                    qualified_quads.append(c)
                if self.phone_gate:
                    for key,flag in [('phone_candidate',phone),('phone_multiview',qualified)]:
                        if flag:
                            self._metric_inc(key)
                normal = transform_point(surface_normal, [0,0,0], [q.x,q.y,q.z,q.w])
                if timestamp-self.last_sample.get(int(mid), -100.) >= 1.:
                    self.last_sample[int(mid)] = timestamp
                    with (self.output_dir/'observation_samples.jsonl').open('a') as handle:
                        handle.write(json.dumps(dict(stamp=timestamp, id=int(mid),
                            optical_xyz=p.tolist(), odom_xyz=xyz.tolist(), corners=c.tolist(),
                            estimated_size_m=geometry['size_m'],minimum_edge_px=geometry['minimum_edge_px'],
                            quiet_sides=quiet_sides, reproj_err_px=reproj_err_px, ippe_used=ippe_used,
                            depth_z_m=float(p[2])))+'\n')
                m = Marker()
                m.header.frame_id, m.header.stamp = 'odom', header.stamp
                m.ns, m.id, m.type, m.action = 'raw_aruco', int(mid), Marker.SPHERE, Marker.ADD
                m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz)
                m.pose.orientation.w = 1.
                m.scale.x = m.scale.y = m.scale.z = .1
                m.color.r, m.color.a = 1., 1.
                metadata = dict(minimum_edge_px=geometry['minimum_edge_px'],
                    size_m=geometry['size_m'], normal_odom=normal.tolist(),
                    reproj_err_px=reproj_err_px, ippe_used=ippe_used, depth_z_m=float(p[2]),
                    phone_candidate=phone, phone_multiview=bool(qualified), quiet_zone_passed=bool(quiet_sides>=3 or qualified),quiet_sides=quiet_sides)
                if getattr(self, 'exposure_trace', False):
                    def nanos(stamp):
                        return stamp.sec*1_000_000_000 + stamp.nanosec
                    metadata["exposure"] = dict(
                        frame=header.frame_id, rgb_ns=nanos(header.stamp), depth_ns=nanos(dep.header.stamp),
                        arrival_s=arrival_now_s, camera_tf_ns=nanos(tf.header.stamp),
                        camera_tf_exact=not self._camera_used_fallback and tf.header.frame_id == 'odom'
                                        and tf.child_frame_id == header.frame_id,
                        odom_camera=[[t.x, t.y, t.z], [q.x, q.y, q.z, q.w]],
                        xyz=p.tolist(), normal=surface_normal.tolist())
                m.text = json.dumps(metadata)
                out.markers.append(m)
                self._metric_inc('observations')
                if quiet_sides<3 or geometry['minimum_edge_px']<21.:
                    self._metric_inc('provisional')
                if float(p[2]) < self.best_depth.get(int(mid), float('inf')):
                    self.best_depth[int(mid)] = float(p[2])
                    # Best-depth stills are evidence even when nobody is watching.
                    if annotated is None:
                        annotated = annotate(corners, ids)
                    cv2.imwrite(str(self.output_dir/f'detection_{mid}.png'), annotated)
                if int(mid) not in self.seen:
                    self.seen.add(int(mid))
                    self.get_logger().info(f'Depth observation: ID {mid}, odom={xyz.round(3)}')
            return out, annotated, qualified_quads

        result = None
        if ids is not None:
            result = validate(corners, ids, gray, self.rejected, 'candidate_rejected')
        if getattr(self, 'motion_exposure_sync', False):
            if can_retry and ids is None:
                self._motion_hints(header, image, gray, depth, exposure_s, detect, hint)
        elif can_retry and (result is None or not result[0].markers):
            # The native depth lift needs nine valid pixels even for one candidate.
            usable = np.isfinite(depth) & (depth > .15) & (depth < 10.)
            if np.count_nonzero(usable) >= 9:
                yaw_rate_z = self._yaw_rate_at(header.stamp)
                now_mono = time.monotonic()
                gyro_skip = (yaw_rate_z is not None
                             and not (4. <= abs(yaw_rate_z) * float(self.k[0, 0]) * self.motion_exposure_sec <= 32.))
                if (not gyro_skip and self.motion_retry_min_interval > 0
                        and now_mono - self._last_motion_retry < self.motion_retry_min_interval):
                    self._metric_inc('motion_rgb_throttled')
                else:
                    started = now_mono
                    restored, gate = self.restore(image, self.k, yaw_rate_z=yaw_rate_z)
                    if not gyro_skip:
                        self._last_motion_retry = time.monotonic()
                    self._metric_inc('motion_rgb_' + gate['status'])
                    if restored is not None:
                        alt_gray = cv2.cvtColor(restored, cv2.COLOR_BGR2GRAY)
                        alt_corners, alt_ids, alt_rejected = detect(alt_gray)
                        if alt_ids is not None:
                            self._metric_inc('candidates', len(alt_ids))
                            alternate = validate(alt_corners, alt_ids, alt_gray, self.restored_rejected,
                                                 'motion_rgb_rejected')
                            published = alternate[0].markers
                            retry = dict(stamp=timestamp, raw=alt_ids.flatten().tolist(), gate=gate,
                                         processing_ms=(time.monotonic()-started)*1000,
                                         published=[m.id for m in published], quality=[])
                            for m in published:
                                meta = json.loads(m.text)
                                if meta['quiet_zone_passed'] and meta['minimum_edge_px'] >= MIN_CONFIRM_EDGE_PX:
                                    retry['quality'].append(m.id)
                                if m.id not in self.saved_restored_ids:
                                    name = self.output_dir / f'motion_rgb_original_{m.id}'
                                    if not cv2.imwrite(str(name.with_suffix('.png')), image):
                                        raise OSError(f'Could not save {name}.png')
                                    np.save(str(name.with_suffix('.npy')), depth)
                                    self.saved_restored_ids.add(m.id)
                            with (self.output_dir/'motion_rgb.jsonl').open('a') as handle:
                                handle.write(json.dumps(retry)+'\n')
                            if published or result is None:
                                result = alternate
                                gray, corners, rejected = alt_gray, alt_corners, alt_rejected
        if result is None:
            if self.weak_cue_pub is not None:
                self._publish_weak_cue(header, gray, corners, rejected)
            return
        out, annotated, qualified_quads = result
        self.pub.publish(out)
        if publish_debug:
            debug = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            debug.header = header
            self.debug.publish(debug)
        if qualified_quads is not None:
            self._publish_weak_cue(header, gray, corners, rejected, qualified_quads)


def main():
    rclpy.init()
    node = ArucoDepth()
    try:
        rclpy.spin(node)
    finally:
        node.save_metrics()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
