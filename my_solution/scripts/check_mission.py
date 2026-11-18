#!/usr/bin/env python3
"""Integration observer: run a separate practice simulation, then invoke this in its ROS_DOMAIN_ID.
Sends the explicit mission start signal and records real map, camera and detections.
"""
import time,json,os
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from sensor_msgs.msg import Image,LaserScan
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from std_srvs.srv import Trigger
from geometry_msgs.msg import Twist
from rclpy.action import ActionClient
from nav2_msgs.action import NavigateToPose
from cv_bridge import CvBridge
import cv2
os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE','LOCALHOST')
rclpy.init();n=Node('osp_integration_probe');state={};counts={'map':0,'rgb':0,'depth':0,'scan':0,'nonzero_cmd':0};markers=[];q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
out=Path(__file__).resolve().parents[1]/'kookmin_gazebo/docs/validation/osp';out.mkdir(parents=True,exist_ok=True)
def status(m):state.update(json.loads(m.data))
def mark(m):markers[:]=json.loads(m.data)['markers']
def count(k):
 def cb(m):
  counts[k]+=1
  if k=='rgb' and counts[k]%20==1:cv2.imwrite(str(out/'camera.png'),CvBridge().imgmsg_to_cv2(m,'bgr8'))
 return cb
def cmd(m):
 if abs(m.linear.x)+abs(m.angular.z)>.001:counts['nonzero_cmd']+=1
n.create_subscription(String,'mission/status',status,q);n.create_subscription(String,'detected_markers',mark,q)
n.create_subscription(OccupancyGrid,'map',count('map'),q)
for topic,k,typ in [('/rgbd_camera/image','rgb',Image),('/rgbd_camera/depth_image','depth',Image),('/scan','scan',LaserScan)]:n.create_subscription(typ,topic,count(k),qos_profile_sensor_data)
n.create_subscription(Twist,'cmd_vel',cmd,10)
n.create_subscription(Image,'markers/debug_image',lambda m:cv2.imwrite(str(out/'detections.png'),CvBridge().imgmsg_to_cv2(m,'bgr8')),qos_profile_sensor_data)
client=n.create_client(Trigger,'mission/start');nav=ActionClient(n,NavigateToPose,'navigate_to_pose');start=time.monotonic();next_attempt=0;pending=None;started=False;last_print=0
while time.monotonic()-start<780:
 rclpy.spin_once(n,timeout_sec=.1);now=time.monotonic()
 if pending and pending.done():
  response=pending.result();print('start:',response.success,response.message,flush=True);started=response.success;pending=None
 if not started and now>next_attempt and counts['map'] and nav.server_is_ready() and client.service_is_ready():pending=client.call_async(Trigger.Request());next_attempt=now+5
 if now-last_print>10:print(counts,state,'markers',markers,flush=True);last_print=now
 if state.get('state')=='FINISHED':
  end=time.monotonic()+1
  while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.05)
  break
report={'topics':counts,'status':state,'markers':markers,'runtime_seconds':time.monotonic()-start};(out/'integration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)
n.destroy_node();rclpy.shutdown()
