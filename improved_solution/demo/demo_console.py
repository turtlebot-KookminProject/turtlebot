#!/usr/bin/env python3
"""Emergency-stop console for field tests. Run in a terminal on the laptop
(or over SSH into it).

  k / Space : emergency stop (latched; robot stops, mission clock keeps running)
  r         : release the emergency stop
  a         : abort the mission now and save map/markers
  g / h     : manual-arm mode only (demo.sh start --manual): arm / disarm
  q         : close this console (does not stop the robot by itself)
"""

import json
import select
import sys
import termios
import time
import tty

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger


def main():
    rclpy.init()
    node = rclpy.create_node("demo_console")
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL)
    estop = node.create_publisher(Bool, "/demo/estop", latch)
    arm = node.create_publisher(Bool, "/demo/arm", latch)
    abort = node.create_client(Trigger, "/mission/abort")
    state = {}
    node.create_subscription(String, "/demo/guard_state", lambda m: state.update(guard=json.loads(m.data)), latch)
    node.create_subscription(String, "/mission/status", lambda m: state.update(mission=json.loads(m.data)), latch)
    print(__doc__)
    if not sys.stdin.isatty():
        print("Needs an interactive terminal.")
        return 2
    saved = termios.tcgetattr(sys.stdin.fileno())
    tty.setcbreak(sys.stdin.fileno())
    last = 0.0
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            if select.select([sys.stdin], [], [], 0)[0]:
                key = sys.stdin.read(1)
                if key in ("k", " "):
                    estop.publish(Bool(data=True))
                    print("\n*** EMERGENCY STOP latched (r to release) ***")
                elif key == "r":
                    estop.publish(Bool(data=False))
                    print("\nemergency stop released")
                elif key == "a":
                    if abort.wait_for_service(timeout_sec=1.0):
                        abort.call_async(Trigger.Request())
                        print("\nmission abort requested (results will be saved)")
                    else:
                        print("\n/mission/abort not available")
                elif key == "g":
                    arm.publish(Bool(data=True))
                    print("\nmanual arm ON (only used with --manual)")
                elif key == "h":
                    arm.publish(Bool(data=False))
                    print("\nmanual arm OFF")
                elif key == "q":
                    break
            if time.monotonic() - last > 1.0:
                last = time.monotonic()
                g, m = state.get("guard", {}), state.get("mission", {})
                found = [t["id"] for t in m.get("targets", []) if t.get("confirmed")]
                sys.stdout.write(
                    f"\r[{m.get('state', '?')} {m.get('elapsed_sec', 0):5.0f}s] found={found} "
                    f"cmd={[round(x, 2) for x in g.get('command', [0, 0])]} "
                    f"blocked='{g.get('blocked', '?')}' front={g.get('front')} batt={g.get('battery')}      ")
                sys.stdout.flush()
    finally:
        termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, saved)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
