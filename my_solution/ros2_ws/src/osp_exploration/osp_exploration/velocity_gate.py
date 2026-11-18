"""Exclusive final velocity output, fail-closed on missing/stale mission heartbeat."""
import json,time
from rclpy.node import Node
from rclpy.clock import Clock,ClockType
from rclpy.qos import QoSProfile,DurabilityPolicy
from geometry_msgs.msg import Twist,TwistStamped
from std_msgs.msg import String
from .ros_utils import main_node


class VelocityGate(Node):
    def __init__(self):
        super().__init__('velocity_gate');self.declare_parameter('stamped_output',False)
        self.stamped=self.get_parameter('stamped_output').value;self.enabled=False;self.last_status=0.;self.last_cmd=0.;self.command=Twist();self.hold=False;self.last_hold=0.;self.run_id=''
        self.pub=self.create_publisher(TwistStamped if self.stamped else Twist,'cmd_vel',10)
        self.create_subscription(Twist,'mission/cmd_vel_safe',self.on_cmd,10)
        self.create_subscription(String,'mission/status',self.on_state,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String,'mission/inspection',self.on_inspection,10)
        self.create_timer(.05,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_cmd(self,msg):self.command=msg;self.last_cmd=time.monotonic()

    def on_state(self,msg):
        data=json.loads(msg.data);self.enabled=data['state']=='RUNNING';self.run_id=data['run_id'];self.last_status=time.monotonic()

    def on_inspection(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')==self.run_id:
            self.hold=data.get('stage')=='capture';self.last_hold=time.monotonic()

    def tick(self):
        now=time.monotonic();cmd=self.command if self.enabled and now-self.last_status<1 and now-self.last_cmd<.5 and not (self.hold and now-self.last_hold<1.5) else Twist()
        if self.stamped:
            out=TwistStamped();out.header.stamp=self.get_clock().now().to_msg();out.header.frame_id='base_link';out.twist=cmd
        else:out=cmd
        self.pub.publish(out)

    def close(self):
        for _ in range(3):self.pub.publish(TwistStamped() if self.stamped else Twist())


def main():main_node(VelocityGate)
