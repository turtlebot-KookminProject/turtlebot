#!/usr/bin/env python3
"""Measure observed /clock real-time factor, sensor counts and odometry speed."""
import time,json,argparse
from pathlib import Path
import rclpy
from rosgraph_msgs.msg import Clock
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image,LaserScan
from rclpy.qos import qos_profile_sensor_data
p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=20);p.add_argument('--warmup',type=float,default=25);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
rclpy.init();n=rclpy.create_node('simulation_benchmark');clock=[];counts={'rgb':0,'scan':0,'odom':0};speeds=[]
start=time.monotonic();warm=start+a.warmup
n.create_subscription(Clock,'clock',lambda m:clock.append((time.monotonic(),m.clock.sec+m.clock.nanosec/1e9)) if time.monotonic()>warm else None,10)
def count(key):
 def cb(m):
  if time.monotonic()>warm:
   counts[key]+=1
   if key=='odom':speeds.append(abs(m.twist.twist.linear.x))
 return cb
for typ,topic,key in [(Image,'/rgbd_camera/image','rgb'),(LaserScan,'/scan','scan'),(Odometry,'/odom','odom')]:n.create_subscription(typ,topic,count(key),qos_profile_sensor_data)
while time.monotonic()<warm+a.seconds:rclpy.spin_once(n,timeout_sec=.1)
report={'wall_seconds':a.seconds,'clock_samples':len(clock),'real_time_factor':(clock[-1][1]-clock[0][1])/(clock[-1][0]-clock[0][0]) if len(clock)>1 else None,'counts':counts,'peak_odometry_mps':max(speeds,default=0.)}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
n.destroy_node();rclpy.shutdown()
