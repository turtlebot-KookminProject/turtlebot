"""DICT_ARUCO_ORIGINAL detection from synchronised RGB + aligned metric depth."""
from pathlib import Path
import json
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import Buffer, TransformListener, TransformException
from .core import project_depth, transform_point, aruco_components, square_marker_candidate, quiet_zone_sides, marker_geometry
from .sync import ExactPairBuffer


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec*1e-9


class ArucoDepth(Node):
    def __init__(self):
        super().__init__('aruco_depth')
        cv2.setNumThreads(1)
        self.declare_parameter('output_dir', '/tmp/osp_results')
        self.output_dir = Path(self.get_parameter('output_dir').value)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_depth = {}
        self.bridge = CvBridge()
        self.pairs = ExactPairBuffer(limit=10)
        self.metrics=dict(rgb_received=0,depth_received=0,paired=0,tf_failed=0,
                          candidates=0,observations=0,provisional=0)
        self.k = None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        # The shared factory handles OpenCV 4.6's required factory constructor.
        self.dictionary, self.params, self.detector = aruco_components()
        self.pub = self.create_publisher(MarkerArray, '/aruco/observations', 10)
        self.debug = self.create_publisher(Image, '/aruco/debug_image', 2)
        self.create_subscription(CameraInfo, '/oakd/rgb/camera_info', self.info, qos_profile_sensor_data)
        self.create_subscription(Image, '/oakd/stereo/image_raw', self.depth, qos_profile_sensor_data)
        self.create_subscription(Image, '/oakd/rgb/preview/image_raw', self.rgb, qos_profile_sensor_data)
        self.seen = set()
        self.rejected = set()
        self.last_sample = {}
        self.create_timer(2.,self.save_metrics)

    def info(self, msg):
        self.k = np.array(msg.k).reshape(3, 3)

    def depth(self, msg):
        self.receive('depth',msg)

    def rgb(self, msg):
        self.receive('rgb',msg)

    def receive(self,kind,msg):
        self.metrics[kind+'_received']+=1
        key=(msg.header.stamp.sec,msg.header.stamp.nanosec,msg.header.frame_id)
        pair=self.pairs.push(kind,key,msg)
        if pair is not None:
            self.metrics['paired']+=1
            self.process_pair(*pair)

    def save_metrics(self):
        data=dict(self.metrics,unmatched_dropped=self.pairs.dropped,
                  pending_rgb=len(self.pairs.rgb),pending_depth=len(self.pairs.depth),
                  synchronization='Exact acquisition stamp and optical frame; either arrival order')
        temp=self.output_dir/'perception_metrics.tmp.json'
        temp.write_text(json.dumps(data,indent=2));temp.replace(self.output_dir/'perception_metrics.json')

    def process_pair(self,msg,dep):
        if self.k is None:return
        timestamp = stamp_seconds(msg.header.stamp)
        # This pipeline requires depth registered to the RGB optical frame.
        if dep.header.frame_id != msg.header.frame_id:
            return
        image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        depth = self.bridge.imgmsg_to_cv2(dep, desired_encoding='passthrough')
        if dep.encoding == '16UC1':
            depth = depth.astype(np.float32)*.001
        elif dep.encoding != '32FC1':
            return
        if depth.shape != image.shape[:2]:
            return
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = (self.detector.detectMarkers(gray) if self.detector else
                          cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params))
        if ids is None:
            return
        self.metrics['candidates']+=len(ids)
        try:
            tf = self.tf.lookup_transform('odom', msg.header.frame_id,
                                          rclpy.time.Time.from_msg(msg.header.stamp))
        except TransformException:
            self.metrics['tf_failed']+=1
            return
        t, q = tf.transform.translation, tf.transform.rotation
        optical_up=transform_point([0.,0.,1.],[0.,0.,0.],[-q.x,-q.y,-q.z,q.w])
        out = MarkerArray()
        original_image = image.copy()
        cv2.aruco.drawDetectedMarkers(image, corners, ids)
        for c, mid in zip(corners, ids.flatten()):
            geometry = marker_geometry(c,depth,self.k)
            quiet_sides=quiet_zone_sides(c,gray)
            if not (square_marker_candidate(c, depth, self.k, optical_up, geometry) and quiet_sides>=2):
                if int(mid) not in self.rejected:
                    self.rejected.add(int(mid))
                    name=self.output_dir/f'candidate_rejected_{mid}'
                    cv2.imwrite(str(name.with_suffix('.png')),original_image)
                    np.save(str(name.with_suffix('.npy')),depth)
                    name.with_suffix('.json').write_text(json.dumps(dict(id=int(mid),corners=c.tolist(),
                        intrinsics=self.k.tolist(),stamp=timestamp,reason='RGB-D shape / vertical surface / white quiet-zone gate')))
                continue
            p = project_depth(c, depth, self.k)
            if p is None:
                continue
            xyz = transform_point(p, [t.x, t.y, t.z], [q.x, q.y, q.z, q.w])
            normal = transform_point(geometry['normal'], [0,0,0], [q.x,q.y,q.z,q.w])
            if timestamp-self.last_sample.get(int(mid), -100.) >= 1.:
                self.last_sample[int(mid)] = timestamp
                with (self.output_dir/'observation_samples.jsonl').open('a') as handle:
                    handle.write(json.dumps(dict(stamp=timestamp, id=int(mid),
                        optical_xyz=p.tolist(), odom_xyz=xyz.tolist(), corners=c.tolist(),
                        estimated_size_m=geometry['size_m'],minimum_edge_px=geometry['minimum_edge_px'],
                        quiet_sides=quiet_sides))+'\n')
            m = Marker()
            m.header.frame_id, m.header.stamp = 'odom', msg.header.stamp
            m.ns, m.id, m.type, m.action = 'raw_aruco', int(mid), Marker.SPHERE, Marker.ADD
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, xyz)
            m.pose.orientation.w = 1.
            m.scale.x = m.scale.y = m.scale.z = .1
            m.color.r, m.color.a = 1., 1.
            m.text = json.dumps(dict(minimum_edge_px=geometry['minimum_edge_px'],
                size_m=geometry['size_m'], normal_odom=normal.tolist(),
                quiet_zone_passed=quiet_sides>=3,quiet_sides=quiet_sides))
            out.markers.append(m)
            self.metrics['observations']+=1
            self.metrics['provisional']+=int(quiet_sides<3 or geometry['minimum_edge_px']<21.)
            if float(p[2]) < self.best_depth.get(int(mid), float('inf')):
                self.best_depth[int(mid)] = float(p[2])
                cv2.imwrite(str(self.output_dir/f'detection_{mid}.png'), image)
            if int(mid) not in self.seen:
                self.seen.add(int(mid))
                self.get_logger().info(f'Depth observation: ID {mid}, odom={xyz.round(3)}')
        self.pub.publish(out)
        debug = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
        debug.header = msg.header
        self.debug.publish(debug)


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
