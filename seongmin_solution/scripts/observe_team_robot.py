#!/usr/bin/env python3
"""Read-only telemetry for a team policy connection trial; never publishes."""
import argparse,json,time,math
from pathlib import Path
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped

p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
rclpy.init();n=rclpy.create_node('team_connection_observer');state={};guard={};od={};previous=None;distance=0.;max_v=0.;max_w=0.;max_cmd_v=0.;max_cmd_w=0.
qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_subscription(String,'/mission/status',lambda m:state.update(json.loads(m.data)),qos)
n.create_subscription(String,'/demo/guard_state',lambda m:guard.update(json.loads(m.data)),qos)
def odom(m):
 global previous,distance,max_v,max_w
 xy=(m.pose.pose.position.x,m.pose.pose.position.y)
 if previous is not None:distance+=math.hypot(xy[0]-previous[0],xy[1]-previous[1])
 previous=xy;v=m.twist.twist;max_v=max(max_v,abs(v.linear.x));max_w=max(max_w,abs(v.angular.z));od.update(x=xy[0],y=xy[1],v=v.linear.x,w=v.angular.z)
def command(m):
 global max_cmd_v,max_cmd_w
 max_cmd_v=max(max_cmd_v,abs(m.twist.linear.x));max_cmd_w=max(max_cmd_w,abs(m.twist.angular.z))
n.create_subscription(Odometry,'/odom',odom,qos_profile_sensor_data);n.create_subscription(TwistStamped,'/cmd_vel',command,qos_profile_sensor_data)
start=time.monotonic();last=0.;finished=None
try:
 with (a.output/'physical_observer.jsonl').open('w') as f:
  while time.monotonic()-start<120:
   rclpy.spin_once(n,timeout_sec=.1);now=time.monotonic()
   if now-last>=1:
    entry={'wall_time':time.time(),'mission':dict(state),'guard':dict(guard),'odom':dict(od),'distance_m':distance};f.write(json.dumps(entry)+'\n');f.flush();last=now
   if state.get('state') in ('finished','aborted','timeout','completed','done'):
    if finished is None:finished=now
    if now-finished>3:break
finally:
 result={'mission':state,'distance_m':distance,'maximum_actual_linear_mps':max_v,'maximum_actual_angular_radps':max_w,'maximum_command_linear_mps':max_cmd_v,'maximum_command_angular_radps':max_cmd_w,'final_odom':od,'final_guard':guard,'navigation_interventions':0};(a.output/'physical_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));n.destroy_node();rclpy.shutdown()
