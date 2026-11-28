"""ArUco를 검출하고 RGB에 정합된 깊이로 3차원 좌표를 구한다. 마커 크기와 ID는 미리 가정하지 않는다."""
import math
import json,time
from pathlib import Path
from collections import defaultdict, deque
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rclpy.duration import Duration
from rclpy.time import Time
from sensor_msgs.msg import Image,CameraInfo,CompressedImage
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from cv_bridge import CvBridge,CvBridgeError
from message_filters import Subscriber,ApproximateTimeSynchronizer,TimeSynchronizer
from tf2_ros import Buffer,TransformListener,TransformException
from .rgbd_input import compatible_depth_grid, registered_camera_frame
from .core import depth_point,LandmarkTrack,rotation,same_marker_position
from .inspection import surface_normal,pnp_surface_normal,quiet_zone_sides,marker_shape_valid,capture_quality,save_capture
from .ros_utils import apply_tf,main_node


def unread_marker_boxes(gray):
    """검은 테두리와 밝은 내부가 섞인 작은 표식 후보를 찾는다."""
    dark = (gray < 45).astype(np.uint8)
    _, _, components, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    height, width = gray.shape
    for x, y, w, h, pixels in components[1:]:
        if not (3 <= min(w,h) <= 13 and max(w,h) <= 25 and
                max(w,h) <= 1.8*min(w,h) and .48 <= pixels/(w*h) <= .96):
            continue
        if x<2 or y<2 or x+w+2>width or y+h+2>height:
            continue
        interior=gray[y+1:y+h-1,x+1:x+w-1]
        surround=dark[y-2:y+h+2,x-2:x+w+2].sum()-pixels
        if interior.max() >= 120 and surround <= (w+h)/2:
            yield int(x),int(y),int(w),int(h)


class MarkerDetector(Node):
    def __init__(self):
        super().__init__('marker_detector')
        cv2.setNumThreads(1)
        defaults={'rgb_topic':'/rgbd_camera/image','depth_topic':'/rgbd_camera/depth_image',
                  'camera_info_topic':'/rgbd_camera/camera_info','map_frame':'map',
                  'rgb_compressed':False,'rectify_registered_rgbd':False,'marker_backend':'nano','min_marker_side_px':11.0,'min_observations':3,'max_depth':8.0,'approach_distance':2.0,'enable_unread_hints':True}
        for k,v in defaults.items():self.declare_parameter(k,v)
        self.p=lambda k:self.get_parameter(k).value
        self.rectification_cache=None
        self.small_tracks={}
        self.odom_hist=deque(maxlen=400)
        self.unread_tracks={}
        self.unread_sequence=0
        self.bridge=CvBridge();self.info=None;self.running=False;self.run_id=''
        self.approach_geometry={};self.feedback_last={};self.last_seen={};self.normals={};self.captures={};self.inspection={};self.request_received=0.;self.output=None;self.odom=None;self.stationary_since=None
        self.tracks=defaultdict(LandmarkTrack);self.last_stamp={};self.approached=set();self.confirmed=set()
        self.miss_counts=defaultdict(int);self.last_miss_stamp={};self.near_obs_stamps=defaultdict(list)
        self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
        self.parameters=cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco,'DetectorParameters_create') else cv2.aruco.DetectorParameters()
        self.parameters.errorCorrectionRate=0.0
        self.parameters.cornerRefinementMethod=cv2.aruco.CORNER_REFINE_SUBPIX
        self.parameters.adaptiveThreshWinSizeMin=3
        self.parameters.adaptiveThreshWinSizeMax=33
        self.parameters.adaptiveThreshWinSizeStep=6
        backend = self.p('marker_backend')
        self.detect_frame_count=0
        self.opencv_detector=cv2.aruco.ArucoDetector(self.dictionary,self.parameters) if hasattr(cv2.aruco,'ArucoDetector') else None
        if backend == 'nano':
            from .aruco_nano import ArucoNanoDetector
            self.detector = ArucoNanoDetector()
        elif backend == 'opencv':
            self.detector=self.opencv_detector
        else:
            raise ValueError(f'Unknown marker backend: {backend}')
        self.get_logger().info(f'ArUco detector: {backend}')
        self.sub_info=self.create_subscription(CameraInfo,self.p('camera_info_topic'),self.on_info,qos_profile_sensor_data)
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub_status=self.create_subscription(String,'mission/status',self.on_status,qos)
        self.rgb_compressed=self.p('rgb_compressed')
        rgb_type=CompressedImage if self.rgb_compressed else Image
        self.rgb=Subscriber(self,rgb_type,self.p('rgb_topic'),qos_profile=qos_profile_sensor_data)
        self.depth=Subscriber(self,Image,self.p('depth_topic'),qos_profile=qos_profile_sensor_data)
        if self.rgb_compressed:
            self.sync=TimeSynchronizer([self.rgb,self.depth],queue_size=30)
        else:
            self.sync=ApproximateTimeSynchronizer([self.rgb,self.depth],queue_size=30,slop=.025)
        self.sync.registerCallback(self.on_images)
        self.pub=self.create_publisher(String,'detected_markers',qos)
        self.capture_feedback_pub=self.create_publisher(String,'marker/capture_feedback',10)
        self.capture_pub=self.create_publisher(String,'marker_captures',qos)
        self.create_subscription(String,'mission/inspection',self.on_inspection,10)
        self.create_subscription(Odometry,'odom',self.on_odom,qos_profile_sensor_data)
        self.debug=self.create_publisher(Image,'markers/debug_image',1)
        self.timer=self.create_timer(.5,self.publish)
        self.warned=set()
        self.pending_frame=None
        self.last_camera_evidence=-float("inf")
        self.camera_pub=self.create_publisher(String,"camera/observations",10)
        self.frame_pipeline={'received':0,'processed':0,'tf_deferred':0,'tf_expired':0,'queue_skipped':0}
        self.tf_retry_timer=self.create_timer(.01,self.retry_pending_frame)

    def warn_once(self,key,message):
        if key not in self.warned:self.get_logger().warning(message);self.warned.add(key)

    def on_info(self,msg):self.info=msg

    def on_status(self,msg):
        state=json.loads(msg.data);self.running=state['state']=='RUNNING'
        self.output=Path(state['output_dir']) if state.get('output_dir') else None
        if state['run_id']!=self.run_id:
            self.small_tracks.clear()
            self.unread_tracks.clear()
            self.unread_sequence=0
            self.approach_geometry.clear();self.feedback_last.clear();self.tracks.clear();self.last_stamp.clear();self.approached.clear();self.confirmed.clear();self.normals.clear();self.captures.clear();self.last_seen.clear();self.miss_counts.clear();self.last_miss_stamp.clear();self.near_obs_stamps.clear();self.run_id=state['run_id']
            if self.output is not None:
                for path in (self.output/'captures').glob('marker_*.json'):
                    try:
                        record=json.loads(path.read_text());mid=int(record['id']);image=path.with_name(f'marker_{mid}_rgb.png')
                        if record.get('run_id')==self.run_id and image.is_file():
                            self.captures[mid]={'id':mid,'image':str(image),'metadata':str(path),'stamp':record['image_stamp']}
                            if 'marker_map_xyz' in record:
                                self.captures[mid]['marker_map_xy']=record['marker_map_xyz'][:2]
                            self.confirmed.add(mid)
                    except (OSError,ValueError,KeyError):continue

    def on_inspection(self,msg):
        self.inspection=json.loads(msg.data);self.request_received=time.monotonic()

    def odom_at(self,stamp):
        """영상 촬영 시각에 가장 가까운 odom. 카메라 전송 지연이 커도 같은 시점끼리 비교한다."""
        best=self.odom
        if self.odom_hist:
            best=min(self.odom_hist,key=lambda m:abs(m.header.stamp.sec+m.header.stamp.nanosec*1e-9-stamp))
        return best

    def on_odom(self,msg):
        self.odom_hist.append(msg)
        self.odom=msg;t=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        v=msg.twist.twist
        if np.hypot(v.linear.x,v.linear.y)<.015 and abs(v.angular.z)<.03:
            if self.stationary_since is None:self.stationary_since=t
        else:self.stationary_since=None

    def _drop_track(self, mid):
        self.tracks.pop(mid, None)
        self.normals.pop(mid, None)
        self.approach_geometry.pop(mid, None)
        self.last_seen.pop(mid, None)
        self.last_stamp.pop(mid, None)
        self.approached.discard(mid)
        self.small_tracks.pop(mid, None)
        self.miss_counts.pop(mid, None)
        self.last_miss_stamp.pop(mid, None)
        self.near_obs_stamps.pop(mid, None)

    def prune_false_tracks(self, detected_ids, z, K, tf, stamp):
        """근접 무차폐 시야에서 반복 미검출되거나 오래 방치된 미확정 단발 오탐 후보를 제거한다."""
        for mid in detected_ids:
            self.miss_counts.pop(mid, None)
        candidates = [
            mid for mid, history in list(self.tracks.items())
            if history.samples and mid not in self.confirmed and mid not in self.captures and mid not in detected_ids
        ]
        if not candidates:
            return
        pruned = False
        for mid in list(candidates):
            history = self.tracks[mid]
            if len(history) == 1 and stamp - self.last_seen.get(mid, stamp) > 45.:
                self._drop_track(mid)
                candidates.remove(mid)
                pruned = True
                self.get_logger().info(f'Pruned stale single-frame marker candidate {mid}')
        if not candidates:
            if pruned:
                self.publish()
            return
        if self.odom is not None and abs(self.odom.twist.twist.angular.z) >= .35:
            if pruned:
                self.publish()
            return
        height, width = z.shape[:2]
        q = tf.transform.rotation
        t = tf.transform.translation
        R_mc = rotation((q.x, q.y, q.z, q.w)).T
        t_cm = np.array([t.x, t.y, t.z], float)
        for mid in candidates:
            history = self.tracks[mid]
            if len(history) >= 5:
                continue
            front_xy = None
            if mid in self.normals:
                front_xy = np.asarray(self.normals[mid], float)
            elif 'observer_xy' in self.approach_geometry.get(mid, {}):
                front_xy = np.asarray(self.approach_geometry[mid]['observer_xy'], float) - history.point[:2]
            if front_xy is not None:
                fn = float(np.linalg.norm(front_xy))
                cam_xy = t_cm[:2] - history.point[:2]
                cn = float(np.linalg.norm(cam_xy))
                if fn > 1e-3 and cn > 1e-3 and float(np.dot(front_xy / fn, cam_xy / cn)) <= 0.25:
                    continue
            p_cam = R_mc @ (history.point - t_cm)
            depth_z = float(p_cam[2])
            if not (.55 <= depth_z <= 2.6):
                continue
            u = K[0, 0] * p_cam[0] / depth_z + K[0, 2]
            v = K[1, 1] * p_cam[1] / depth_z + K[1, 2]
            if not (.10 * width <= u <= .90 * width and .10 * height <= v <= .90 * height):
                continue
            ui, vi = int(round(u)), int(round(v))
            patch = z[max(0, vi - 2):min(height, vi + 3), max(0, ui - 2):min(width, ui + 3)]
            valid = patch[np.isfinite(patch) & (patch > .15) & (patch < self.p('max_depth'))]
            if valid.size and float(np.median(valid)) < depth_z - .20:
                continue
            if stamp - self.last_miss_stamp.get(mid, -1e10) < .20:
                continue
            self.last_miss_stamp[mid] = stamp
            self.miss_counts[mid] += 1
            if self.miss_counts[mid] >= 8:
                self._drop_track(mid)
                pruned = True
                self.get_logger().info(f'Pruned unconfirmed marker {mid} after close-range negative observations')
        if pruned:
            self.publish()

    def maybe_capture(self, mid, image, rgb, polygon, point, normal, K):
        request = self.inspection
        if (self.output is None or mid not in self.confirmed or mid in self.captures
                or self.odom is None
                or request.get('run_id') != self.run_id or request.get('id') != mid
                or request.get('stage') != 'capture' or time.monotonic() - self.request_received > 1.5):
            return
        normal_source = 'depth_or_pnp'
        if normal is None:
            normal = pnp_surface_normal(polygon, K)
            normal_source = 'pnp'
        if normal is None:
            dist = float(np.linalg.norm(point))
            if dist < 1e-6:
                return
            normal = -np.asarray(point, float) / dist
            normal_source = 'camera_ray_fallback'
        height, width = image.shape[:2]
        corners = np.asarray(polygon).reshape(4, 2)
        if (not np.isfinite(corners).all() or np.any(corners < 0)
                or np.any(corners >= [width, height])):
            return

        stamp = rgb.header.stamp.sec + rgb.header.stamp.nanosec / 1e9
        odom_msg = self.odom_at(stamp)
        odom_stamp = odom_msg.header.stamp.sec + odom_msg.header.stamp.nanosec / 1e9
        if abs(odom_stamp - stamp) > .3 or stamp < request.get('not_before', 0.):
            return
        twist = odom_msg.twist.twist
        stationary = 0. if self.stationary_since is None else max(0., stamp - self.stationary_since)
        okay, quality = capture_quality(corners, width, height, point, normal,
                                        np.hypot(twist.linear.x, twist.linear.y), twist.angular.z, stationary)
        try:
            pose = self.tf.lookup_transform('map', 'base_link', Time.from_msg(rgb.header.stamp)).transform
        except TransformException:
            return
        q = pose.rotation
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        marker = self.tracks[mid].point
        feedback = {'run_id': self.run_id, 'id': mid, 'stamp': stamp, 'okay': okay,
                    'quality': quality, 'yaw_correction': -float(np.arctan2(point[0], point[2])),
                    'robot_pose': [pose.translation.x, pose.translation.y, yaw]}
        if mid in self.normals:
            nx, ny = self.normals[mid]
            feedback['view_geometry'] = {
                **self.approach_geometry.get(mid, {}), 'x': float(marker[0]), 'y': float(marker[1]),
                'z': float(marker[2]), 'normal_x': nx, 'normal_y': ny,
            }
        self.capture_feedback_pub.publish(String(data=json.dumps(feedback)))
        if not okay:
            return
        metadata = {'run_id': self.run_id, 'id': mid, 'frame_id': 'map', 'image_stamp': stamp,
                    'camera_frame': self.info.header.frame_id or rgb.header.frame_id,
                    'capture_policy': 'stationary_frontal_rgb', 'normal_source': normal_source,
                    'marker_map_xyz': marker.tolist(), 'corners_px': corners.tolist(),
                    'camera_K': K.ravel().tolist(), 'quality': quality,
                    'navigation_goal': request.get('goal'),
                    'robot_pose_map': {'x': pose.translation.x, 'y': pose.translation.y,
                                       'q': [q.x, q.y, q.z, q.w]}}
        try:
            self.captures[mid]=save_capture(self.output,mid,image,metadata)
        except OSError as exc:
            self.get_logger().warning(f'Capture pending: {exc}')
            return
        self.captures[mid]['marker_map_xy']=metadata['marker_map_xyz'][:2]
        self.get_logger().info(f'RGB captured for confirmed marker {mid}: {self.captures[mid]["image"]}')
        self.publish()

    def on_images(self,rgb,depth):
        if not self.running or self.info is None:return
        self.frame_pipeline['received']+=1
        stamp_ns = Time.from_msg(rgb.header.stamp).nanoseconds
        self.frame_pipeline['last_pair_stamp'] = stamp_ns / 1e9
        self.frame_pipeline['last_pair_arrival_delay_ms'] = (self.get_clock().now().nanoseconds - stamp_ns) / 1e6
        if self.pending_frame is None:
            self.pending_frame={'rgb':rgb,'depth':depth,'received_wall':time.monotonic(),'waited':False}
        else:self.frame_pipeline['queue_skipped']+=1
        self.retry_pending_frame()

    def camera_frame(self,rgb,depth):
        if self.info is None:
            return ''
        if self.rgb_compressed:
            return registered_camera_frame(rgb.header.frame_id,depth.header.frame_id,
                                           self.info.header.frame_id)
        return self.info.header.frame_id

    def retry_pending_frame(self):
        pending=self.pending_frame
        if pending is None:return
        if not self.running:
            self.pending_frame=None;return
        if time.monotonic()-pending['received_wall']>.25:
            self.pending_frame=None;self.frame_pipeline['tf_expired']+=1
            self.warn_once('tf_queue','Expired an image waiting for image-time TF; retaining exact timestamps.')
            return
        frame=self.camera_frame(pending['rgb'],pending['depth'])
        if not frame:return
        try:
            transform=self.tf.lookup_transform(self.p('map_frame'),frame,
                Time.from_msg(pending['rgb'].header.stamp),timeout=Duration(seconds=0.))
        except TransformException:
            if not pending['waited']:
                pending['waited']=True;self.frame_pipeline['tf_deferred']+=1
            return  # 실행기에 제어권을 돌려 좌표 변환 콜백이 처리되게 한다.
        self.pending_frame=None;self.frame_pipeline['processed']+=1
        self.process_images(pending['rgb'],pending['depth'],transform)

    def camera_evidence(self,rgb,z,K,tf):
        """영상 디코딩과 RGB-D 정합을 확인하고 촬영 시각의 좌표 변환을 얻은 프레임만 관측 이력에 쓴다."""
        stamp=rgb.header.stamp.sec+rgb.header.stamp.nanosec*1e-9
        if stamp-self.last_camera_evidence<.25 or self.odom is None:return
        odom_msg=self.odom_at(stamp)
        odom_stamp=odom_msg.header.stamp.sec+odom_msg.header.stamp.nanosec*1e-9
        speed=odom_msg.twist.twist
        if abs(stamp-odom_stamp)>.3 or abs(speed.angular.z)>.35:return
        valid=float(np.mean(np.isfinite(z)&(z>.15)&(z<self.p('max_depth'))))
        if valid<.2:return
        q=tf.transform.rotation;t=tf.transform.translation
        forward=rotation((q.x,q.y,q.z,q.w))@np.array([0.,0.,1.])
        if np.linalg.norm(forward[:2])<.5:return
        entry={'run_id':self.run_id,'stamp':stamp,'pose':[t.x,t.y,float(np.arctan2(forward[1],forward[0]))],
               'fov':float(2*np.arctan(z.shape[1]/(2*K[0,0]))),'valid_depth_fraction':valid,'focal_px':float(K[0,0])}
        try:
            base=self.tf.lookup_transform('map','base_link',Time.from_msg(rgb.header.stamp)).transform
            q=base.rotation;byaw=float(np.arctan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z)))
            delta=np.array([t.x-base.translation.x,t.y-base.translation.y]);c,s=np.cos(byaw),np.sin(byaw)
            entry['camera_offset_xy']=[float(c*delta[0]+s*delta[1]),float(-s*delta[0]+c*delta[1])]
            entry['camera_yaw_offset']=float(np.arctan2(np.sin(entry['pose'][2]-byaw),np.cos(entry['pose'][2]-byaw)))
        except TransformException:pass
        self.last_camera_evidence=stamp
        self.camera_pub.publish(String(data=json.dumps(entry)))

    def record_observation(self,mid,point,distance,stamp,tf,accepted,history):
        if self.output is None:return
        t=tf.transform.translation;q=tf.transform.rotation
        entry={'stamp':stamp,'id':mid,'camera_point':point.tolist(),'distance':distance,
               'map_from_camera':{'translation':[t.x,t.y,t.z],'quaternion':[q.x,q.y,q.z,q.w]},
               'accepted':accepted,'generation':history.generation,'reset':history.last_reset}
        try:
            self.output.mkdir(parents=True,exist_ok=True)
            with (self.output/'landmark_observations.jsonl').open('a') as f:f.write(json.dumps(entry)+'\n')
        except OSError as exc:self.warn_once('observation_log',str(exc))

    def observe_small_marker(self, mid, vertices, edge, K, tf, stamp):
        # 작은 후보는 방향 단서로만 사용한다. 깊이와 촬영 품질은 가까운 영상에서 다시 확인한다.
        if edge < 6. or mid in self.confirmed or mid in self.captures:
            return
        u, v = vertices.mean(axis=0)
        ray = np.array([(u-K[0,2])/K[0,0], (v-K[1,2])/K[1,1], 1.])
        point = apply_tf(ray*4., tf)
        camera = tf.transform.translation
        direction = point[:2]-[camera.x,camera.y]
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm < .5:
            return
        direction /= norm
        last = self.small_tracks.get(mid)
        if last and stamp <= last['last_seen']:
            return
        count = 1
        if last and stamp-last['last_seen'] <= .55:
            if np.dot(direction, last['direction']) >= np.cos(np.deg2rad(5.)):
                count = last['observations']+1
        hint = {'id':mid,'origin':[camera.x,camera.y],'direction':direction.tolist(),
                'observations':count,'last_seen':stamp,'short_edge_px':float(edge)}
        self.small_tracks[mid] = hint
        if count == 2 and self.output:
            try:
                with (self.output/'small_marker_hints.jsonl').open('a') as stream:
                    stream.write(json.dumps(hint)+'\n')
            except OSError as exc:
                self.warn_once('small_marker_log',str(exc))

    def observe_unread_markers(self, gray, depth, K, tf, stamp, decoded_centers):
        # 미해독 후보는 확인하러 갈 위치만 제공하며 마커 확정 목록에 넣지 않는다.
        self.unread_tracks = {key:h for key,h in self.unread_tracks.items()
                              if 0. <= stamp-h['last_seen'] < 3.}
        camera = tf.transform.translation
        origin = np.array([camera.x,camera.y])
        for x,y,w,h in unread_marker_boxes(gray):
            u,v = x+(w-1)/2,y+(h-1)/2
            if any(abs(u-cx)<w and abs(v-cy)<h for cx,cy in decoded_centers):
                continue
            values = depth[y:y+h,x:x+w]
            values = values[np.isfinite(values) & (values>.4) & (values<4.)]
            if values.size < 5 or np.ptp(values) > .18:
                continue
            distance = float(np.median(values))
            ray = np.array([(u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],1.])
            point = apply_tf(ray*distance,tf)[:2]
            direction = point-origin
            norm = np.linalg.norm(direction)
            if not np.isfinite(norm) or norm<.8:
                continue
            if any(len(track) and np.linalg.norm(track.point[:2]-point)<.35
                   for track in self.tracks.values()):
                continue
            nearby = [(np.linalg.norm(np.asarray(hint['point'])-point),key)
                      for key,hint in self.unread_tracks.items()]
            delta,key = min(nearby,default=(float('inf'),None))
            if delta>.25:
                self.unread_sequence += 1
                key = -self.unread_sequence
            previous = self.unread_tracks.get(key)
            if previous and stamp<=previous['last_seen']:
                continue
            count = previous['observations']+1 if previous and stamp-previous['last_seen']<=.55 else 1
            hint = {'id':key,'point':point.tolist(),'origin':origin.tolist(),
                    'direction':(direction/norm).tolist(),'observations':count,
                    'last_seen':stamp,'short_edge_px':min(w,h),'unread':True}
            # 작은 표식 주변의 벽면으로 법선을 추정해 비스듬한 접근을 피한다.
            bounds=np.array([[x-w,y-h],[x+2*w,y-h],[x+2*w,y+2*h],[x-w,y+2*h]])
            bounds=np.clip(bounds,[0,0],[gray.shape[1]-1,gray.shape[0]-1])
            camera_normal=surface_normal(depth,bounds,K)
            if camera_normal is not None:
                q=tf.transform.rotation
                world_normal=(rotation((q.x,q.y,q.z,q.w))@camera_normal)[:2]
                length=np.linalg.norm(world_normal)
                if length>.5 and np.dot(world_normal,-direction)>0.:
                    hint['surface_normal']=(world_normal/length).tolist()
            self.unread_tracks[key] = hint
            if count==3 and self.output:
                try:
                    with (self.output/'unread_marker_hints.jsonl').open('a') as stream:
                        stream.write(json.dumps(hint)+'\n')
                except OSError as exc:
                    self.warn_once('unread_marker_log',str(exc))

    def confirm_track(self, mid, history):
        min_obs=self.p('min_observations')
        if mid in self.confirmed or len(history)<min_obs or mid not in self.approached:
            return
        stamps=self.near_obs_stamps.get(mid)
        if stamps is not None and (len(stamps)<min_obs or stamps[-1]-stamps[0]<.40):
            return
        if any(other!=mid and other in self.tracks and len(self.tracks[other]) and
               same_marker_position(history.point,self.tracks[other].point)
               for other in self.confirmed):
            return
        self.confirmed.add(mid)

    def _detect_opencv(self, gray):
        if self.opencv_detector is not None:
            return self.opencv_detector.detectMarkers(gray)
        return cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)

    def detect_markers(self, gray):
        if self.p('marker_backend') != 'nano':
            return self._detect_opencv(gray)
        corners_1x, ids_1x, _ = self.detector.detectMarkers(gray)
        merged_corners = []
        merged_ids = []
        seen_ids = set()
        if ids_1x is not None:
            for poly, raw_id in zip(corners_1x, ids_1x.flatten()):
                mid = int(raw_id)
                merged_corners.append(poly)
                merged_ids.append(mid)
                seen_ids.add(mid)
        # 0.5x 축소는 Nano 고정 15px 필터가 놓치는 중간·근접 마커와 이동 블러를 보완한다.
        h, w = gray.shape[:2]
        if w >= 640 and h >= 360:
            half = cv2.resize(gray, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            sx, sy = w / float(half.shape[1]), h / float(half.shape[0])
            corners_half, ids_half, _ = self.detector.detectMarkers(half)
            if ids_half is not None:
                for poly, raw_id in zip(corners_half, ids_half.flatten()):
                    mid = int(raw_id)
                    if mid in seen_ids:
                        continue
                    scaled = np.asarray(poly, dtype=np.float32).copy()
                    scaled[..., 0] *= sx
                    scaled[..., 1] *= sy
                    merged_corners.append(scaled)
                    merged_ids.append(mid)
                    seen_ids.add(mid)
        self.detect_frame_count += 1
        if not merged_ids:
            slow_or_capture = (
                self.inspection.get('stage') == 'capture'
                or (self.odom is not None
                    and abs(self.odom.twist.twist.angular.z) < 0.20
                    and np.hypot(self.odom.twist.twist.linear.x, self.odom.twist.twist.linear.y) < 0.12)
            )
            if slow_or_capture or (self.detect_frame_count % 4 == 0):
                c_cv, ids_cv, _ = self._detect_opencv(gray)
                if ids_cv is not None:
                    for poly, raw_id in zip(c_cv, ids_cv.flatten()):
                        mid = int(raw_id)
                        if mid in seen_ids:
                            continue
                        merged_corners.append(poly)
                        merged_ids.append(mid)
                        seen_ids.add(mid)
        if not merged_ids:
            return (), None, ()
        return tuple(merged_corners), np.array(merged_ids, dtype=np.int32).reshape(-1, 1), ()

    def process_images(self,rgb,depth,tf):
        if not self.running or self.info is None:return
        distorted = any(abs(d)>1e-9 for d in self.info.d)
        if distorted and not self.p('rectify_registered_rgbd'):
            self.warn_once('rectified','Nonzero distortion: supply rectified RGB-D or enable rectification for already registered raw depth.');return
        try:
            if self.rgb_compressed:
                image=self.bridge.compressed_imgmsg_to_cv2(rgb,'bgr8')
            else:
                image=self.bridge.imgmsg_to_cv2(rgb,'bgr8')
            if image is None:
                self.warn_once('rgb_decode','Could not decode RGB frame.')
                return
            height,width=image.shape[:2]
            rgb_size=(width,height)
            depth_size=(depth.width,depth.height)
            if not compatible_depth_grid(rgb_size,depth_size,(self.info.width,self.info.height),
                                         self.rgb_compressed):
                self.warn_once('alignment','RGB/depth/intrinsics dimensions incompatible: use depth registered to RGB.')
                return
            frame=self.camera_frame(rgb,depth)
            if not frame:
                self.warn_once('alignment_frame','Registered RGB-D and CameraInfo must share the RGB optical frame.')
                return
            z=self.bridge.imgmsg_to_cv2(depth,'passthrough').astype(np.float32)
            if depth_size!=rgb_size:
                z=cv2.resize(z,rgb_size,interpolation=cv2.INTER_NEAREST_EXACT)
            if depth.encoding=='16UC1':z*=.001
            elif depth.encoding!='32FC1':
                self.warn_once('encoding','Depth must be 16UC1 millimeters or 32FC1 meters.');return
            K=np.array(self.info.k).reshape(3,3)
            # 일부 카메라 정보 메시지는 보정 영상의 투영 행렬을 P에 넣는다.
            if self.info.p[0]>0:K=np.array(self.info.p).reshape(3,4)[:,:3]
            if distorted:
                if self.info.distortion_model not in ('plumb_bob','rational_polynomial'):
                    self.warn_once('distortion_model','Unsupported raw RGB distortion model.');return
                key=(width,height,tuple(self.info.k),tuple(self.info.d),tuple(K.ravel()))
                if self.rectification_cache is None or self.rectification_cache[0]!=key:
                    maps=cv2.initUndistortRectifyMap(np.array(self.info.k).reshape(3,3),
                        np.array(self.info.d),None,K,rgb_size,cv2.CV_32FC1)
                    self.rectification_cache=(key,maps)
                maps=self.rectification_cache[1]
                image=cv2.remap(image,*maps,cv2.INTER_LINEAR)
                z=cv2.remap(z,*maps,cv2.INTER_NEAREST,borderValue=float('nan'))
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
            try:
                corners,ids,_=self.detect_markers(gray)
            except RuntimeError as exc:
                self.warn_once('marker_detection',str(exc))
                return
            self.camera_evidence(rgb,z,K,tf)
            centers = [polygon.reshape(4,2).mean(axis=0) for polygon in corners]
            stamp = rgb.header.stamp.sec + rgb.header.stamp.nanosec/1e9
            if self.p('enable_unread_hints'):
                self.observe_unread_markers(gray,z,K,tf,stamp,centers)
            valid_pairs=[]
            if ids is not None:
                for polygon,raw_id in zip(corners,ids.flatten()):
                    mid=int(raw_id)
                    vertices=np.asarray(polygon).reshape(4,2)
                    edge=float(np.min(np.linalg.norm(vertices-np.roll(vertices,1,axis=0),axis=1)))
                    # 저엔트로피 ID(0: 내부 전체 흑, 1023: 내부 전체 백)는 의자·창틀 오탐이 잦아
                    # 흰 여백 3변 이상·엄격한 정사각형 비율(1.5, 45~135°)을 유지하고,
                    # 일반 ID는 주행 중 비스듬한 시야도 포착하도록 원근 비율(2.8, 30~150°)을 허용한다.
                    low_entropy=mid in (0,1023)
                    min_quiet=3 if low_entropy else 2
                    max_ratio=1.5 if low_entropy else 2.8
                    min_ang,max_ang=(45.,135.) if low_entropy else (30.,150.)
                    if low_entropy and edge<max(14.,self.p('min_marker_side_px')):
                        continue
                    if not marker_shape_valid(vertices,max_side_ratio=max_ratio,min_angle_deg=min_ang,max_angle_deg=max_ang):
                        continue
                    if quiet_zone_sides(vertices,gray)<min_quiet:
                        continue
                    valid_pairs.append((polygon,mid,vertices,edge))
            detected_ids={mid for _,mid,_,_ in valid_pairs}
            self.prune_false_tracks(detected_ids,z,K,tf,stamp)
            if not valid_pairs:return
            debug_corners=[];debug_ids=[]
            q_tf=tf.transform.rotation
            R_cm=rotation((q_tf.x,q_tf.y,q_tf.z,q_tf.w))
            for polygon,mid,vertices,edge in valid_pairs:
                stamp=rgb.header.stamp.sec+rgb.header.stamp.nanosec*1e-9
                if edge < self.p('min_marker_side_px'):
                    self.observe_small_marker(mid,vertices,edge,K,tf,stamp)
                    continue
                self.small_tracks.pop(mid,None)
                point=depth_point(z,polygon,K,max_depth=self.p('max_depth'))
                if point is None:continue
                normal=surface_normal(z,polygon,K)
                if normal is None:
                    normal=pnp_surface_normal(polygon,K)
                low_entropy=mid in (0,1023)
                if normal is not None and not marker_shape_valid(
                        vertices,normal=normal,R_cm=R_cm,
                        max_side_ratio=1.5 if low_entropy else 2.8,
                        min_angle_deg=45. if low_entropy else 30.,
                        max_angle_deg=135. if low_entropy else 150.):
                    continue
                debug_corners.append(polygon);debug_ids.append(mid)
                self.last_seen[mid]=stamp
                if stamp-self.last_stamp.get(mid,-1e10)<.08:continue
                mapped=apply_tf(point,tf);history=self.tracks[mid]
                distance=float(np.linalg.norm(point))
                accepted=history.observe(mapped,distance,stamp)
                self.record_observation(mid,point,distance,stamp,tf,accepted,history)
                if not accepted:
                    # 지도 좌표 융합에서 제외한 관측도 기존 위치와 근접하면 촬영에 사용할 수 있다.
                    if mid in self.confirmed and np.linalg.norm(mapped-history.point)<=.30:
                        self.maybe_capture(mid,image,rgb,polygon,point,normal,K)
                    continue
                if history.last_reset:
                    self.confirmed.discard(mid);self.approached.discard(mid);self.near_obs_stamps.pop(mid,None)
                if normal is not None:
                    direction=R_cm@normal
                    if np.linalg.norm(direction[:2])>.5:self.normals[mid]=(direction[:2]/np.linalg.norm(direction[:2])).tolist()
                self.last_stamp[mid]=stamp
                try:
                    base=self.tf.lookup_transform('map','base_link',Time.from_msg(rgb.header.stamp)).transform
                    bq=base.rotation;byaw=float(np.arctan2(2*(bq.w*bq.z+bq.x*bq.y),1-2*(bq.y*bq.y+bq.z*bq.z)))
                    forward=R_cm@np.array([0.,0.,1.])
                    camera_yaw=float(np.arctan2(forward[1],forward[0]));delta=np.array([tf.transform.translation.x-base.translation.x,tf.transform.translation.y-base.translation.y]);c,s=np.cos(byaw),np.sin(byaw)
                    self.approach_geometry[mid]={'camera_offset_xy':[float(c*delta[0]+s*delta[1]),float(-s*delta[0]+c*delta[1])],
                        'camera_yaw_offset':float(np.arctan2(np.sin(camera_yaw-byaw),np.cos(camera_yaw-byaw))),
                        'desired_camera_distance':float(np.clip(edge*point[2]/24.,.58,1.05)),
                        'last_short_edge_px':edge,'camera_height_m':float(tf.transform.translation.z),
                        'observer_xy':[float(tf.transform.translation.x),float(tf.transform.translation.y)]}
                except TransformException:pass
                if np.linalg.norm(point)<=self.p('approach_distance'):
                    self.approached.add(mid)
                    self.near_obs_stamps[mid].append(stamp)
                self.confirm_track(mid,history)
                self.maybe_capture(mid,image,rgb,polygon,point,normal,K)
            if self.debug.get_subscription_count() and debug_corners:
                cv2.aruco.drawDetectedMarkers(image,debug_corners,np.array(debug_ids,dtype=np.int32).reshape(-1,1))
                out=self.bridge.cv2_to_imgmsg(image,'bgr8');out.header=rgb.header;self.debug.publish(out)
        except TransformException:
            self.warn_once('tf','Waiting for image-time camera->map TF; dropping untransformable frames.')
        except (ValueError,cv2.error,CvBridgeError) as exc:self.get_logger().warning(str(exc))

    def publish(self):
        if not self.run_id:return
        entries=[]
        for mid,history in self.tracks.items():
            if not history.samples:continue
            p=history.point
            self.confirm_track(mid,history)
            entries.append({'id':mid,'x':float(p[0]),'y':float(p[1]),'z':float(p[2]),
                            'covariance':history.covariance.tolist(),'generation':history.generation,
                            'observations':len(history),'closest_m':min(d for _,d in history.samples),'confirmed':mid in self.confirmed,'captured':mid in self.captures,'last_seen':self.last_seen.get(mid,0.),
                            **self.approach_geometry.get(mid,{}),
                            **({'normal_x':self.normals[mid][0],'normal_y':self.normals[mid][1]} if mid in self.normals else {})})
        now = self.get_clock().now().nanoseconds/1e9
        hints = [h for h in self.small_tracks.values()
                 if h['observations'] >= 2 and 0. <= now-h['last_seen'] < 3.]
        hints.extend(h for h in self.unread_tracks.values()
                     if h['observations'] >= 3 and 0. <= now-h['last_seen'] < 3.)
        self.pub.publish(String(data=json.dumps({'small_hints':hints,'run_id':self.run_id,'frame_id':self.p('map_frame'),'markers':entries,'frame_pipeline':dict(self.frame_pipeline)})))
        self.capture_pub.publish(String(data=json.dumps({'run_id':self.run_id,'captures':list(self.captures.values())})))


def main():main_node(MarkerDetector)
