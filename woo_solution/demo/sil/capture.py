#!/usr/bin/env python3
"""Capture synchronized SIL samples. For JPEG-only RGB pass --ros-args -p rgb_compressed:=true."""
import time,json,math
from pathlib import Path
import numpy as np,cv2,rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy,DurabilityPolicy
from sensor_msgs.msg import Image,CompressedImage,CameraInfo,BatteryState,JointState
from irobot_create_msgs.msg import DockStatus,WheelStatus,HazardDetectionVector
from geometry_msgs.msg import TwistStamped
from tf2_msgs.msg import TFMessage
from nav_msgs.msg import Odometry
rclpy.init();n=Node('sil_capture');root=Path(__file__).parent;data={};tfstamps=set();ostamps=set();hazards=[]
frames={}
def im(m,key):
    stamp=(m.header.stamp.sec,m.header.stamp.nanosec,m.header.frame_id)
    group=frames.setdefault(stamp,{})
    group[key]=m
    if len(group)==3:data.update(group)
    if len(frames)>8:frames.pop(next(iter(frames)))
n.create_subscription(CameraInfo,'/oakd/rgb/camera_info',lambda m:im(m,'info'),qos_profile_sensor_data)
jpeg_rgb = n.declare_parameter('rgb_compressed', False).value
rgb_topic = '/oakd/rgb/image_raw' + ('/compressed' if jpeg_rgb else '')
n.create_subscription(CompressedImage if jpeg_rgb else Image, rgb_topic, lambda m:im(m,'rgb'), qos_profile_sensor_data)
n.create_subscription(Image,'/oakd/stereo/image_raw',lambda m:im(m,'depth'),qos_profile_sensor_data)
q=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
for typ,topic in [(BatteryState,'battery_state'),(DockStatus,'dock_status'),(WheelStatus,'wheel_status')]:n.create_subscription(typ,'/'+topic,lambda m,k=topic:data.update({k:m}),q)
n.create_subscription(JointState,'/joint_states',lambda m:data.update(joints=m),10)
n.create_subscription(HazardDetectionVector,'/hazard_detection',lambda m:hazards.extend([d.type for d in m.detections]),qos_profile_sensor_data)
def tf(m):
    for t in m.transforms:
        if t.header.frame_id=='odom' and t.child_frame_id=='base_link':tfstamps.add((t.header.stamp.sec,t.header.stamp.nanosec))
n.create_subscription(TFMessage,'/tf',tf,100)
n.create_subscription(Odometry,'/odom',lambda m:ostamps.add((m.header.stamp.sec,m.header.stamp.nanosec)),qos_profile_sensor_data)
def spin(s):
    end=time.monotonic()+s
    while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.01)
spin(3)
ci=data['info'];h,w=ci.height,ci.width
rgb_msg = data['rgb']
if jpeg_rgb:
    rgb = cv2.imdecode(np.frombuffer(rgb_msg.data, np.uint8), cv2.IMREAD_COLOR)
    assert rgb is not None and rgb.shape[:2] == (h, w)
else:
    assert (rgb_msg.height, rgb_msg.width) == (h, w)
    rgb = np.frombuffer(rgb_msg.data,np.uint8).reshape(h,-1)[:,:w*3].reshape(h,w,3)
dh,dw=data['depth'].height,data['depth'].width
assert dh*w==dw*h
dep=np.frombuffer(data['depth'].data,np.uint16).reshape(dh,-1)[:,:dw]
cv2.imwrite(str(root/'evidence/rgb.png'),rgb);cv2.imwrite(str(root/'evidence/depth.png'),cv2.applyColorMap((np.minimum(dep,5000)/5000*255).astype(np.uint8),cv2.COLORMAP_TURBO))
result=dict(K=list(ci.k),battery_percentage=data['battery_state'].percentage,is_docked=data['dock_status'].is_docked,wheels_enabled=data['wheel_status'].wheels_enabled,joint_names=data['joints'].name,joint_positions=list(data['joints'].position),odom_count=len(ostamps),identical_tf_stamps=len(ostamps&tfstamps),rgb_shape=list(rgb.shape),depth_shape=list(dep.shape),depth_nonzero_min_mm=int(dep[dep>0].min()),depth_max_mm=int(dep.max()))
(root/'evidence/status_capture.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));n.destroy_node();rclpy.shutdown()
