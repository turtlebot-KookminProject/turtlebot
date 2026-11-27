#!/usr/bin/env python3
"""ROS check: replay a saved run map on /map -> prior_room_node locks -> autopilot filter.

Run on the laptop with ROS sourced and an isolated domain:
  python3 test_prior_room_node.py wireless/evidence_20261116_run1/map.yaml
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prior_room import PriorRoom, load_map  # noqa: E402


def grid_msg(path):
    img, res, origin = load_map(path)
    g = np.full(img.shape, -1, np.int8)
    g[img >= 250] = 0
    g[img <= 10] = 100
    g = np.flipud(g)                       # PGM row 0 = max y; OccupancyGrid row 0 = min y
    m = OccupancyGrid()
    m.header.frame_id = "map"
    m.info.resolution = res
    m.info.width, m.info.height = img.shape[1], img.shape[0]
    m.info.origin.position.x, m.info.origin.position.y = origin
    m.info.origin.orientation.w = 1.0
    m.data = g.ravel().tolist()
    return m


def main():
    map_yaml = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "wireless/evidence_20261116_run1/map.yaml")
    out = Path(tempfile.mkdtemp(prefix="prior_node_"))
    node_proc = subprocess.Popen([sys.executable, str(HERE / "prior_room_node.py"), "--ros-args",
                                  "-p", f"output_dir:={out}", "-p", "period:=1.0"])
    rclpy.init()
    n = rclpy.create_node("prior_room_test")
    latch = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = n.create_publisher(OccupancyGrid, "/map", latch)
    got = {}
    n.create_subscription(String, "/demo/prior_room", lambda m: got.update(last=json.loads(m.data)), latch)
    msg = grid_msg(map_yaml)
    t0 = time.time()
    while time.time() - t0 < 25 and not (got.get("last") or {}).get("locked"):
        msg.header.stamp = n.get_clock().now().to_msg()
        pub.publish(msg)
        end = time.time() + 1.2
        while time.time() < end:
            rclpy.spin_once(n, timeout_sec=0.1)
    data = got.get("last") or {}
    ok = []
    ok.append((f"locked within 25 s ({time.time() - t0:.1f} s)", bool(data.get("locked"))))
    ok.append(("boundary published", bool(data.get("boundary"))))
    if data.get("locked"):
        reg = data["transform"]
        room = PriorRoom(HERE / "prior")
        # run1: start inside, goal 4 (-1.83, 11.81) behind the mirror outside, goal 8 (-7.29, 7.81) inside
        flags = room.allowed([[0, 0], [-1.83, 11.81], [-7.29, 7.81]], reg).tolist()
        ok.append((f"start/mirror goal/room goal -> {flags}", flags == [True, False, True]))
        ok.append(("prior_room.json written", (out / "prior_room.json").exists()))
    for name, cond in ok:
        print(("PASS " if cond else "FAIL ") + name)
    node_proc.terminate()
    node_proc.wait(5)
    n.destroy_node()
    rclpy.try_shutdown()
    return 0 if all(c for _, c in ok) else 1


if __name__ == "__main__":
    sys.exit(main())
