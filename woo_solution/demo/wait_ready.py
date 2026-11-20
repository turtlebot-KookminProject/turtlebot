#!/usr/bin/env python3
"""Wait until SLAM publishes /map and the explorer reports Nav2 active and waiting."""

import json
import sys
import time

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def main():
    timeout = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    rclpy.init()
    node = rclpy.create_node("demo_wait_ready")
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    s = {}
    node.create_subscription(String, "/mission/status", lambda m: s.update(status=json.loads(m.data)), latch)
    node.create_subscription(OccupancyGrid, "/map", lambda m: s.update(map=(m.info.width, m.info.height)), latch)
    end = time.monotonic() + timeout
    ok = False
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.2)
        st = s.get("status", {})
        nav = st.get("navigation_states", {})
        if s.get("map") and st.get("state") == "waiting" and nav and all(v == 3 for v in nav.values()):
            ok = True
            break
    print(json.dumps({"ready": ok, "map_cells": s.get("map"), "state": s.get("status", {}).get("state"),
                      "navigation_states": s.get("status", {}).get("navigation_states")}))
    node.destroy_node()
    rclpy.try_shutdown()
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
