#!/usr/bin/env python3
"""Acceptance A-D,F,G on idle default-start SIL. JPEG-only RGB: --ros-args -p rgb_compressed:=true."""
import json,time,math,subprocess,os
from pathlib import Path
from collections import defaultdict
import numpy as np,cv2,rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,CompressedImage,CameraInfo,LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
from irobot_create_msgs.srv import ResetPose
from render import urdf_frames,pose_matrix

rclpy.init();n=Node('sil_acceptance');out=Path(__file__).parent/'evidence';out.mkdir(exist_ok=True)
received=defaultdict(list);stamps=defaultdict(set);latest={};saved=False
jpeg_rgb = n.declare_parameter('rgb_compressed', False).value
rgb = ('/oakd/rgb/image_raw/compressed', CompressedImage) if jpeg_rgb else ('/oakd/rgb/image_raw', Image)
names={'scan':('/scan',LaserScan),'odom':('/odom',Odometry),'rgb':rgb,'depth':('/oakd/stereo/image_raw',Image),'info':('/oakd/rgb/camera_info',CameraInfo)}
def cb(key,m):
    received[key].append(time.monotonic());stamps[key].add((m.header.stamp.sec,m.header.stamp.nanosec));latest[key]=m
subs=[n.create_subscription(typ,topic,lambda m,k=key:cb(k,m),qos_profile_sensor_data) for key,(topic,typ) in names.items()]
def spin(s):
    end=time.monotonic()+s
    while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.01)
spin(2);received.clear();stamps.clear();spin(10)
rates={k:(len(v)-1)/(v[-1]-v[0]) for k,v in received.items() if len(v)>1};common=stamps['rgb']&stamps['depth']&stamps['info'];A=dict(rates_hz=rates,stamp_counts={k:len(stamps[k]) for k in ('rgb','depth','info')},exact_triplets=len(common),window_s=10)
# Independent scalar slab implementation, no renderer ray-cast reuse.
w=json.loads((Path(__file__).parent/'world.json').read_text());f,_=urdf_frames((Path(__file__).parent/'robot.urdf').read_text());T=pose_matrix(w['start'])@f('rplidar_link');scan=latest['scan'];pairs=[]
for ix in [0,90,180,270,360,450,540,630,719]:
    angle=scan.angle_min+ix*scan.angle_increment;d=T[:3,:3]@np.array([math.cos(angle),math.sin(angle),0.]);o=T[:3,3];best=float('inf')
    for b in w['geometry']:
        lo=np.array(b['center'])-np.array(b['size'])/2;hi=np.array(b['center'])+np.array(b['size'])/2;enter=0.;leave=float('inf')
        for ax in range(3):
            if abs(d[ax])<1e-8:
                if not lo[ax]<=o[ax]<=hi[ax]:leave=-1.;break
            else:
                t1=(lo[ax]-o[ax])/d[ax];t2=(hi[ax]-o[ax])/d[ax];enter=max(enter,min(t1,t2));leave=min(leave,max(t1,t2))
        if leave>=enter:best=min(best,enter)
    measured=scan.ranges[ix];pairs.append(dict(index=ix,expected_m=best if best<=12 else None,measured_m=measured if math.isfinite(measured) else None,error_m=abs(measured-best) if math.isfinite(measured) and best<=12 else None))
D=dict(rays=pairs,max_error_m=max(p['error_m'] for p in pairs if p['error_m'] is not None))
pub=n.create_publisher(TwistStamped,'/cmd_vel',10);spin(.5);initial=latest['odom'];p0=np.array([initial.pose.pose.position.x,initial.pose.pose.position.y]);begin=time.monotonic();end=begin+2
while time.monotonic()<end:
    m=TwistStamped();m.header.stamp=n.get_clock().now().to_msg();m.twist.linear.x=.2;pub.publish(m);last_sent=time.monotonic();spin(.05)
p_end=np.array([latest['odom'].pose.pose.position.x,latest['odom'].pose.pose.position.y]);stopped=None
while time.monotonic()-last_sent<1.2:
    spin(.01)
    if abs(latest['odom'].twist.twist.linear.x)<.001 and stopped is None:stopped=time.monotonic()-last_sent
pf=np.array([latest['odom'].pose.pose.position.x,latest['odom'].pose.pose.position.y]);B=dict(command_duration_s=last_sent-begin+.05,displacement_at_publish_end_m=float(np.linalg.norm(p_end-p0)),displacement_after_timeout_m=float(np.linalg.norm(pf-p0)),stopped_after_last_message_s=stopped)
client=n.create_client(ResetPose,'/reset_pose');assert client.wait_for_service(timeout_sec=3);req=ResetPose.Request();req.pose.orientation.w=1.;future=client.call_async(req);rclpy.spin_until_future_complete(n,future,timeout_sec=3);spin(.15);p=latest['odom'].pose.pose;C=dict(x=p.position.x,y=p.position.y,yaw=2*math.atan2(p.orientation.z,p.orientation.w))
meta=json.loads((Path(__file__).parent/os.environ.get('SIL_TEST_LOG','log_default')/'sil_meta.json').read_text());cpu=subprocess.check_output(['ps','-p',str(meta['pid']),'-o','%cpu=,rss='],text=True).strip();F=dict(ps_cpu_percent_and_rss_kb=cpu,camera_hz=rates['rgb'])
# Record ros2 CLI introspection as requested; timeout sends SIGINT to finish hz.
cli={}
for key in ('scan','odom','rgb'):
    topic=names[key][0]
    cli[topic+'_info']=subprocess.run(['ros2','topic','info',topic,'--verbose'],capture_output=True,text=True,timeout=10).stdout
    cli[topic+'_hz']=subprocess.run(['timeout','-s','INT','5','ros2','topic','hz',topic],capture_output=True,text=True).stdout
result=dict(A=A,B=B,C=C,D=D,F=F,ros2_cli=cli)
(out/'acceptance.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));n.destroy_node();rclpy.shutdown()
