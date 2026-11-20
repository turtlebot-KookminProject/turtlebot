"""Project tilted LiDAR endpoints into a level plane, rejecting floor returns.

Uses measured IMU tilt through TF, not Gazebo world pose or a known room shape.
"""
import math
from collections import deque
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rclpy.clock import Clock,ClockType
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer,TransformListener,TransformException
from .core import rotation
from .ros_utils import main_node


def level_ranges(ranges,angle_min,angle_increment,transform,range_min,range_max,samples=720):
    values=np.asarray(ranges,float);angles=angle_min+np.arange(len(values))*angle_increment
    valid=np.isfinite(values)&(values>=range_min)&(values<=range_max)
    points=np.column_stack((values[valid]*np.cos(angles[valid]),values[valid]*np.sin(angles[valid]),np.zeros(valid.sum())))
    q=transform.rotation;t=transform.translation
    points=points@rotation((q.x,q.y,q.z,q.w)).T+[t.x,t.y,t.z]
    # Real vertical obstacles intersect this height band. Ground / tabletop hits
    # during chassis rocking must not become fictitious room walls.
    points=points[(points[:,2]>.07)&(points[:,2]<.5)]
    distance=np.hypot(points[:,0],points[:,1]);angle=np.arctan2(points[:,1],points[:,0])
    bins=np.rint((angle+math.pi)/(2*math.pi/(samples-1))).astype(int)
    output=np.full(samples,np.inf)
    np.minimum.at(output,np.clip(bins,0,samples-1),distance)
    output[(output<.18)|~np.isfinite(output)]=np.nan
    return output


class ScanProjector(Node):
    def __init__(self):
        super().__init__('scan_projector');self.tf=Buffer();self.listener=TransformListener(self.tf,self)
        self.pub=self.create_publisher(LaserScan,'scan',qos_profile_sensor_data);self.queue=deque(maxlen=10)
        self.create_subscription(LaserScan,'scan/raw',lambda msg:self.queue.append(msg),qos_profile_sensor_data)
        self.create_timer(.02,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def tick(self):
        if not self.queue:return
        msg=self.queue[0]
        try:
            self.tf.lookup_transform('odom','base_footprint',Time.from_msg(msg.header.stamp))
            tf=self.tf.lookup_transform('base_footprint',msg.header.frame_id,Time.from_msg(msg.header.stamp)).transform
        except TransformException:return
        self.queue.popleft()
        output=LaserScan();output.header=msg.header;output.header.frame_id='base_footprint'
        output.angle_min=-math.pi;output.angle_max=math.pi;output.angle_increment=2*math.pi/719
        output.range_min=.18;output.range_max=msg.range_max;output.scan_time=msg.scan_time;output.time_increment=0.
        output.ranges=level_ranges(msg.ranges,msg.angle_min,msg.angle_increment,tf,msg.range_min,msg.range_max).tolist()
        self.pub.publish(output)


def main():main_node(ScanProjector)
