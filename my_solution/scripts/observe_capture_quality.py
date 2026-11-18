#!/usr/bin/env python3
"""Read-only capture rejection diagnostics; never publishes control or detections."""
import json,math,time,sys
from pathlib import Path
import cv2,numpy as np
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy,qos_profile_sensor_data
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image,CameraInfo
from message_filters import Subscriber,ApproximateTimeSynchronizer
from cv_bridge import CvBridge
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros2_ws/src/osp_exploration'))
from osp_exploration.core import depth_point
from osp_exploration.inspection import surface_normal,capture_quality


def main():
    rclpy.init();node=rclpy.create_node('capture_quality_observer');state={};request={};info=[];odom=[];stationary=[None];last=[0.]
    bridge=CvBridge();d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL);params=cv2.aruco.DetectorParameters_create()
    qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(String,'mission/status',lambda m:state.update(json.loads(m.data)),qos)
    def inspection(m):request.clear();request.update(json.loads(m.data))
    node.create_subscription(String,'mission/inspection',inspection,10)
    node.create_subscription(CameraInfo,'/rgbd_camera/camera_info',lambda m:info.append(m) if not info else info.__setitem__(0,m),qos_profile_sensor_data)
    def on_odom(m):
        odom[:]=[m];v=m.twist.twist;stamp=m.header.stamp.sec+m.header.stamp.nanosec/1e9
        if math.hypot(v.linear.x,v.linear.y)<.015 and abs(v.angular.z)<.03:
            if stationary[0] is None:stationary[0]=stamp
        else:stationary[0]=None
    node.create_subscription(Odometry,'odom',on_odom,qos_profile_sensor_data)
    def images(rgb,depth):
        if request.get('stage')!='capture' or not info or not odom or not state.get('output_dir'):return
        stamp=rgb.header.stamp.sec+rgb.header.stamp.nanosec/1e9
        if stamp-last[0]<.2:return
        last[0]=stamp;im=bridge.imgmsg_to_cv2(rgb,'bgr8');z=bridge.imgmsg_to_cv2(depth,'passthrough').astype(np.float32)
        if depth.encoding=='16UC1':z*=.001
        k=np.array(info[0].k).reshape(3,3)
        if info[0].p[0]>0:k=np.array(info[0].p).reshape(3,4)[:,:3]
        corners,ids,_=cv2.aruco.detectMarkers(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),d,parameters=params)
        mid=request['id'];record={'elapsed':state.get('elapsed'),'image_stamp':stamp,'id':mid,'detected_ids':ids.flatten().tolist() if ids is not None else [],'request':dict(request)}
        if ids is not None and mid in ids:
            poly=corners[list(ids.flatten()).index(mid)];point=depth_point(z,poly,k);normal=surface_normal(z,poly,k)
            record['corners']=np.asarray(poly).tolist();record['point']=point.tolist() if point is not None else None;record['normal']=normal.tolist() if normal is not None else None
            if point is not None and normal is not None:
                v=odom[0].twist.twist;still=0. if stationary[0] is None else stamp-stationary[0]
                ok,quality=capture_quality(poly,rgb.width,rgb.height,point,normal,math.hypot(v.linear.x,v.linear.y),v.angular.z,still)
                record.update(quality=quality,quality_pass=ok)
        out=Path(state['output_dir'])/'capture_diagnostics';out.mkdir(exist_ok=True)
        file=f'{mid}_{stamp:.3f}.png';cv2.imwrite(str(out/file),im);record['image']=file
        with (out/'quality.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
    a=Subscriber(node,Image,'/rgbd_camera/image',qos_profile=qos_profile_sensor_data);b=Subscriber(node,Image,'/rgbd_camera/depth_image',qos_profile=qos_profile_sensor_data)
    sync=ApproximateTimeSynchronizer([a,b],10,.08);sync.registerCallback(images)
    start=time.monotonic()
    try:
        while time.monotonic()-start<720:
            rclpy.spin_once(node,timeout_sec=.1)
            if state.get('state')=='FINISHED':break
    finally:node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
