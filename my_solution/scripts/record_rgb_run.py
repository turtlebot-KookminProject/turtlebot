#!/usr/bin/env python3
"""Record the actual RGB sensor topic and start a waiting mission. No GUI capture."""
import json,time,shutil,sys
from pathlib import Path
import cv2,rclpy
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
rclpy.init();n=rclpy.create_node('rgb_rollout_recorder');state={};frame={};bridge=CvBridge();writer=None;out=None;future=None;started='--no-start' in sys.argv;last=0.;ended=None;start=time.monotonic();next_try=0.;count=0
q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
n.create_subscription(String,'/mission/status',lambda m:state.update(json.loads(m.data)),q)
def camera(m):
 frame.update(image=bridge.imgmsg_to_cv2(m,'bgr8'),stamp=[m.header.stamp.sec,m.header.stamp.nanosec],received=time.monotonic())
n.create_subscription(Image,'/rgbd_camera/image',camera,qos_profile_sensor_data);client=n.create_client(Trigger,'/mission/start');log=None
try:
 while time.monotonic()-start<720:
  rclpy.spin_once(n,timeout_sec=.02);now=time.monotonic()
  if state and frame and writer is None:
   out=Path(state['output_dir']);im=frame['image'];h,w=im.shape[:2];writer=cv2.VideoWriter(str(out/'robot_rgb.avi'),cv2.VideoWriter_fourcc(*'MJPG'),10,(w,h));assert writer.isOpened();log=(out/'rgb_frames.jsonl').open('w')
   session=json.loads((Path(__file__).resolve().parents[1]/'results/.gazebo_session.json').read_text());manifest=Path(session['scenario_manifest']);world=Path(session['world_path']);dst=out/'scenario';dst.mkdir(exist_ok=True);shutil.copy2(manifest,dst/manifest.name);shutil.copy2(world,dst/world.name);a=json.loads(manifest.read_text());shutil.copytree(world.parent/a['asset_directory'],dst/a['asset_directory'],dirs_exist_ok=True)
  if writer is not None and not started and future is None and now>=next_try and client.service_is_ready():future=client.call_async(Trigger.Request());next_try=now+2
  if future is not None and future.done():
   response=future.result();started=response.success;print(json.dumps({'event':'mission_start','success':started,'message':response.message}),flush=True);future=None
  if writer is not None and now-last>=.1:
   writer.write(frame['image']);log.write(json.dumps({'frame':count,'image_stamp':frame['stamp'],'wall_elapsed':now-start,'image_age_s':now-frame['received'],'mission':state})+'\n');count+=1;last=now
  if started and state.get('state')=='FINISHED':
   if ended is None:ended=now
   if now-ended>2:break
finally:
 if writer is not None:writer.release();log.close();(out/'rgb_recording_summary.json').write_text(json.dumps({'mission':state,'frames':count,'fps':10,'source_topic':'/rgbd_camera/image','source':'actual robot RGB sensor; no top-view GUI','video':'robot_rgb.avi'},indent=2)+'\n')
 n.destroy_node();rclpy.try_shutdown()
