#!/usr/bin/env python3
"""Stop Gazebo camera tracking and show the studio from a fixed overhead pose."""
import json,os,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
session=json.loads((root/'results/.gazebo_session.json').read_text())
os.environ.setdefault('GZ_PARTITION',session['partition']);os.environ.setdefault('GZ_IP',session['ip'])
for vendor in ('gz_transport_vendor','gz_msgs_vendor'):sys.path.insert(0,f'/opt/ros/jazzy/opt/{vendor}/lib/python')
from gz.transport13 import Node
from gz.msgs10.cameratrack_pb2 import CameraTrack
node=Node();pub=node.advertise('/gui/track',CameraTrack);end=time.monotonic()+3
while not pub.has_connections() and time.monotonic()<end:time.sleep(.05)
if not pub.has_connections():raise SystemExit('Gazebo camera tracking subscriber not ready.')
message=CameraTrack();message.track_mode=CameraTrack.NONE
for _ in range(5):pub.publish(message);time.sleep(.1)
pose=session.get('camera_pose',[10.075,5.675,14,0,1.57079632679,1.57079632679])
x,y,z=pose[:3]
request=f'pose {{ position {{ x: {x} y: {y} z: {z} }} orientation {{ x: -0.5 y: 0.5 z: 0.5 w: 0.5 }} }}'
subprocess.run(['gz','service','-s','/gui/move_to/pose','--reqtype','gz.msgs.GUICamera','--reptype','gz.msgs.Boolean','--timeout','4000',
               '--req',request],check=True)
print('Gazebo: fixed top view, robot tracking disabled.')
