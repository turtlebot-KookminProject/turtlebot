#!/usr/bin/env python3
"""Drive toward target 7's wall; verify disc clearance and BUMP output."""
import json,time
from pathlib import Path
import numpy as np,rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from irobot_create_msgs.msg import HazardDetectionVector
from render import Scene
rclpy.init();n=Node('sil_collision_test');pub=n.create_publisher(TwistStamped,'/cmd_vel',10);bumps=[]
n.create_subscription(HazardDetectionVector,'/hazard_detection',lambda m:bumps.extend([d.type for d in m.detections]),qos_profile_sensor_data)
def spin(s):
    until=time.monotonic()+s
    while time.monotonic()<until:rclpy.spin_once(n,timeout_sec=.01)
spin(1);end=time.monotonic()+4.5
while time.monotonic()<end:
    m=TwistStamped();m.header.stamp=n.get_clock().now().to_msg();m.twist.linear.x=.46;pub.publish(m);spin(.05)
spin(1);root=Path(__file__).parent;scene=Scene(json.loads((root/'world.json').read_text()));rows=np.loadtxt(root/'log_collision/truth.csv',delimiter=',',skiprows=1);penetrations=[p.tolist() for p in rows[:,1:] if scene.collision(p)];events=[json.loads(l) for l in (root/'log_collision/collisions.jsonl').read_text().splitlines()]
result=dict(bump_messages=bumps.count(1),collision_events=events,truth_rows=len(rows),penetration_count=len(penetrations),final_pose=rows[-1,1:].tolist(),passed=bool(events) and 1 in bumps and not penetrations)
(root/'evidence/collision.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));n.destroy_node();rclpy.shutdown()
