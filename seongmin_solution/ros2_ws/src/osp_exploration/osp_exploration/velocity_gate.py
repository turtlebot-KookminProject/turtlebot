"""Exclusive final velocity output, fail-closed on missing/stale mission heartbeat."""
import json,time
from rclpy.node import Node
from rclpy.clock import Clock,ClockType
from rclpy.qos import QoSProfile,DurabilityPolicy
from geometry_msgs.msg import Twist,TwistStamped
from std_msgs.msg import String
from std_srvs.srv import SetBool
from .ros_utils import main_node


RECOVERY_HOLD_S = 0.35


class VelocityGate(Node):
    def __init__(self):
        super().__init__('velocity_gate');self.declare_parameter('stamped_output',False)
        self.stamped=self.get_parameter('stamped_output').value;self.enabled=False;self.last_status=0.;self.last_cmd=0.;self.command=Twist();self.hold=False;self.last_hold=0.;self.run_id=''
        self.last_recovery=0.;self.recovery_command=Twist()
        self.estopped=False
        self.status_at=0.
        self.create_service(SetBool,'mission/emergency_stop',self.emergency_stop)
        self.status_pub=self.create_publisher(String,'mission/velocity_gate_status',
                                              QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pub=self.create_publisher(TwistStamped if self.stamped else Twist,'cmd_vel',10)
        self.create_subscription(Twist,'mission/cmd_vel_safe',self.on_cmd,10)
        self.create_subscription(Twist,'mission/cmd_vel_recovery',self.on_recovery_cmd,10)
        self.create_subscription(String,'mission/status',self.on_state,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(String,'mission/inspection',self.on_inspection,10)
        self.create_timer(.05,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_cmd(self,msg):self.command=msg;self.last_cmd=time.monotonic()

    def on_recovery_cmd(self,msg):self.recovery_command=msg;self.last_recovery=time.monotonic()

    def on_state(self,msg):
        data=json.loads(msg.data);self.enabled=data['state']=='RUNNING';self.run_id=data['run_id'];self.last_status=time.monotonic()

    def on_inspection(self,msg):
        data=json.loads(msg.data)
        if data.get('run_id')==self.run_id:
            self.hold=data.get('stage')=='capture';self.last_hold=time.monotonic()

    def emergency_stop(self,request,response):
        self.estopped=request.data
        self.last_cmd=0.
        self.last_recovery=0.
        self.tick()
        response.success=True
        response.message='비상정지를 걸었습니다.' if self.estopped else '비상정지를 해제했습니다.'
        return response

    def tick(self):
        now=time.monotonic()
        active=self.enabled and not self.estopped and now-self.last_status<1
        recovery_active=active and now-self.last_recovery<RECOVERY_HOLD_S
        if recovery_active:
            cmd=self.recovery_command
        elif active and now-self.last_cmd<.5 and not (self.hold and now-self.last_hold<1.5):
            cmd=self.command
        else:
            cmd=Twist()
        if self.stamped:
            out=TwistStamped();out.header.stamp=self.get_clock().now().to_msg();out.header.frame_id='base_link';out.twist=cmd
        else:out=cmd
        self.pub.publish(out)
        if now-self.status_at>=.5:
            self.status_at=now
            self.status_pub.publish(String(data=json.dumps({
                'active':self.enabled and now-self.last_status<1,
                'estop':self.estopped,
                'recovery':recovery_active,
                'command':[cmd.linear.x,cmd.angular.z],
            })))

    def close(self):
        for _ in range(3):self.pub.publish(TwistStamped() if self.stamped else Twist())


def main():main_node(VelocityGate)
