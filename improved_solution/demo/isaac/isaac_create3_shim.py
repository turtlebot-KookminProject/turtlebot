#!/usr/bin/env python3
"""Minimal Create3 status + TwistStamped->Twist adapter for Isaac Sim runs.

Isaac Sim's sim/run_sim.py subscribes to unstamped Twist on /cmd_vel and does
not publish Create3 hardware status topics (/battery_state, /dock_status,
/wheel_status). Keeping those differences in this tiny adapter lets the demo stack
and demo_autopilot run against unmodified sim/run_sim.py.
"""

import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from irobot_create_msgs.msg import DockStatus, WheelStatus
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import BatteryState


class IsaacCreate3Shim(Node):
    def __init__(self):
        super().__init__("isaac_create3_shim")
        latch = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.batt_pub = self.create_publisher(BatteryState, "/battery_state", latch)
        self.dock_pub = self.create_publisher(DockStatus, "/dock_status", latch)
        self.wheel_pub = self.create_publisher(WheelStatus, "/wheel_status", latch)
        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(TwistStamped, "/demo/cmd_vel_stamped", self.on_cmd, 10)
        self.publish_status()
        self.create_timer(1.0, self.publish_status, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_cmd(self, msg: TwistStamped):
        self.cmd_pub.publish(msg.twist)

    def publish_status(self):
        stamp = self.get_clock().now().to_msg()
        b = BatteryState()
        b.header.stamp = stamp
        b.header.frame_id = "base_link"
        b.percentage = 0.90
        self.batt_pub.publish(b)

        d = DockStatus()
        d.header = b.header
        d.is_docked = False
        d.dock_visible = False
        self.dock_pub.publish(d)

        w = WheelStatus()
        w.header = b.header
        w.wheels_enabled = True
        self.wheel_pub.publish(w)


def main():
    rclpy.init()
    node = IsaacCreate3Shim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
