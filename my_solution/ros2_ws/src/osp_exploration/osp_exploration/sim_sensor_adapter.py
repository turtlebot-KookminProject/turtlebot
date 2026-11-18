"""Simulation-only frame/covariance metadata for encoder + IMU fusion.

No world pose or target truth is consumed. The installed Gazebo bridge supplies
zero covariance and a scoped IMU frame not present in the robot TF tree.
"""
import math
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from .ros_utils import main_node


class SimSensorAdapter(Node):
    def __init__(self):
        super().__init__('sim_sensor_adapter')
        self.attitude_tf=TransformBroadcaster(self);self.pitch=0.
        self.wheel_pub=self.create_publisher(Odometry,'wheel/odom',10)
        self.imu_pub=self.create_publisher(Imu,'imu',10)
        self.create_subscription(Odometry,'wheel/odom_raw',self.wheel,qos_profile_sensor_data)
        self.create_subscription(Imu,'imu/raw',self.imu,qos_profile_sensor_data)

    def wheel(self,msg):
        # EKF uses body-forward velocity and nonholonomic lateral constraint,
        # never encoder-integrated position or heading.
        msg.child_frame_id='base_footprint'
        msg.twist.twist.linear.x*=math.cos(self.pitch)
        msg.twist.covariance[0]=.0025;msg.twist.covariance[7]=.0025
        msg.twist.covariance[35]=.04
        self.wheel_pub.publish(msg)

    def imu(self,msg):
        msg.header.frame_id='imu_link'
        q=msg.orientation
        roll=math.atan2(2*(q.w*q.x+q.y*q.z),1-2*(q.x*q.x+q.y*q.y))
        pitch=math.asin(max(-1.,min(1.,2*(q.w*q.y-q.z*q.x))))
        t=TransformStamped();t.header.stamp=msg.header.stamp;t.header.frame_id='base_footprint';t.child_frame_id='base_link'
        # Preserve measured chassis tilt in camera/LiDAR TF. EKF owns only the
        # planar odom->base_footprint transform; there are no duplicate parents.
        cr,sr,cp,sp=math.cos(roll/2),math.sin(roll/2),math.cos(pitch/2),math.sin(pitch/2)
        t.transform.rotation.x=sr*cp;t.transform.rotation.y=cr*sp;t.transform.rotation.z=-sr*sp;t.transform.rotation.w=cr*cp
        self.attitude_tf.sendTransform(t)
        self.pitch=pitch
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        # EKF receives an already level IMU, eliminating a dynamic-TF wait on
        # every sensor callback. Full tilt remains in base_footprint->base_link.
        msg.header.frame_id='base_footprint'
        msg.orientation.x=0.;msg.orientation.y=0.;msg.orientation.z=math.sin(yaw/2);msg.orientation.w=math.cos(yaw/2)
        msg.angular_velocity.z=-math.sin(pitch)*msg.angular_velocity.x+math.cos(pitch)*(math.sin(roll)*msg.angular_velocity.y+math.cos(roll)*msg.angular_velocity.z)
        msg.angular_velocity.x=0.;msg.angular_velocity.y=0.
        for i in (0,4,8):
            msg.orientation_covariance[i]=.0004
            msg.angular_velocity_covariance[i]=.0004
            msg.linear_acceleration_covariance[i]=.04
        self.imu_pub.publish(msg)


def main():main_node(SimSensorAdapter)
