#!/usr/bin/env python3
"""Read-only sensor/clock/TF readiness report. Publishes no velocity or goals."""
import argparse,json,time
from collections import defaultdict,deque
from pathlib import Path
import cv2
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image,CameraInfo,LaserScan,CompressedImage
from cv_bridge import CvBridge, CvBridgeError
from osp_exploration.rgbd_input import compatible_depth_grid, registered_camera_frame
from nav_msgs.msg import Odometry
from tf2_ros import Buffer,TransformListener,TransformException


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=15.)
    parser.add_argument('--rgb',required=True);parser.add_argument('--depth',required=True);parser.add_argument('--info',required=True)
    parser.add_argument('--rgb-compressed',action='store_true')
    parser.add_argument('--rectify-registered-rgbd',action='store_true')
    parser.add_argument('--output',default='results/robot_readiness.json')
    args,ros_args=parser.parse_known_args();rclpy.init(args=ros_args)
    node=rclpy.create_node('robot_readiness_observer');buffer=Buffer();listener=TransformListener(buffer,node)
    samples=defaultdict(list);images={};stamps=defaultdict(lambda:deque(maxlen=500));start=time.monotonic()
    def receive(name,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        samples[name].append((time.monotonic(),node.get_clock().now().nanoseconds/1e9-stamp))
        stamps[name].append(stamp)
        if name in ('rgb','depth','info'):images[name]=msg
    for name,topic,kind in [('scan','/scan',LaserScan),('odom','/odom',Odometry),('rgb',args.rgb,CompressedImage if args.rgb_compressed else Image),('depth',args.depth,Image),('info',args.info,CameraInfo)]:
        node.create_subscription(kind,topic,lambda m,n=name:receive(n,m),qos_profile_sensor_data)
    try:
        while time.monotonic()-start<args.seconds:rclpy.spin_once(node,timeout_sec=.1)
        report={'read_only':True,'measured_wall_seconds':time.monotonic()-start,'sensors':{},'tf':{}}
        for name in ['scan','odom','rgb','depth','info']:
            values=samples[name];span=values[-1][0]-values[0][0] if len(values)>1 else 0.
            report['sensors'][name]={'messages':len(values),'rate_hz':(len(values)-1)/span if span else 0.,'delay_median_s':float(np.median([x[1] for x in values])) if values else None,'delay_p95_s':float(np.percentile([x[1] for x in values],95)) if values else None,'future_stamp_count':sum(x[1]<-.05 for x in values)}
        pairs=sum(any(abs(a-b)<=.025 for b in stamps['depth']) for a in stamps['rgb'])
        report['rgbd_pairs_within_25ms']=pairs
        report['rgbd_exact_pairs']=len(set(stamps['rgb'])&set(stamps['depth']))
        shape=False
        camera=images['info'].header.frame_id if 'info' in images else ''
        if all(n in images for n in ('rgb','depth','info')):
            rgb,depth,info=(images[n] for n in ('rgb','depth','info'))
            if args.rgb_compressed:
                try:
                    frame=CvBridge().compressed_imgmsg_to_cv2(rgb,'bgr8')
                except (CvBridgeError, ValueError, cv2.error):
                    frame=None
                rgb_size=(frame.shape[1],frame.shape[0]) if frame is not None else (0,0)
            else:
                rgb_size=(rgb.width,rgb.height)
            report['rgb_size'] = list(rgb_size)
            report['depth_size'] = [depth.width, depth.height]
            shape=compatible_depth_grid(rgb_size,(depth.width,depth.height),
                                        (info.width,info.height),args.rgb_compressed)
            if args.rgb_compressed:
                camera=registered_camera_frame(rgb.header.frame_id,depth.header.frame_id,camera)
                shape=shape and bool(camera)
        if args.rgb_compressed:
            pairs=report['rgbd_exact_pairs']
        rectified='info' in images and not any(abs(v)>1e-9 for v in images['info'].d)
        report['dimensions_match']=shape;report['camera_info_zero_distortion']=rectified
        report['depth_registration_verified']=False
        report['registration_note']='Matching dimensions/timestamps do not prove depth is registered to RGB. Verify the camera driver configuration and image overlay.'
        for target,source in [('odom','base_link'),('base_link',camera)]:
            try:
                if not source:raise ValueError('CameraInfo frame missing')
                buffer.lookup_transform(target,source,Time());report['tf'][target+'<-'+source]=True
            except (TransformException,ValueError):report['tf'][target+'<-'+source]=False
        healthy = True
        for name, minimum_rate in [('scan',5.),('odom',10.),('rgb',3.),('depth',3.)]:
            sensor = report['sensors'][name]
            healthy &= (
                sensor['rate_hz'] >= minimum_rate
                and sensor['delay_p95_s'] is not None
                and sensor['delay_p95_s'] < .5
                and (name=='rgb' or abs(sensor['delay_median_s']) < .1)
                and sensor['future_stamp_count'] == 0
            )
        rgb_delay = report['sensors']['rgb']['delay_median_s']
        report['rgb_delay_warning'] = rgb_delay is not None and abs(rgb_delay) >= .1
        software_rectification=(args.rectify_registered_rgbd and 'info' in images
                                and images['info'].distortion_model in ('plumb_bob','rational_polynomial'))
        report['rgb_rectification_configured']=rectified or software_rectification
        report['sensor_transport_ready']=bool(healthy and pairs>=5 and shape and
                                              report['rgb_rectification_configured'] and all(report['tf'].values()))
        report['ready_to_drive']=False
        report['scope']='Sensor/TF transport checks only. Registration, battery/hazards, command path and physical readiness require separate checks.'
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
    finally:node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
