#!/usr/bin/env python3
"""Swap the OAK-D component inside turtlebot4.service's /oakd_container.

  robot_camera.py rgbd     load oakd_mission_rgbd.yaml (RGB 640x360 + aligned depth, 6 fps)
  robot_camera.py default  load the stock TurtleBot4 oakd_pro.yaml (RGB preview)
  robot_camera.py status   print the loaded component and pipeline type

turtlebot4.service keeps running; only the /oakd component is unloaded and
reloaded with other parameters, so turtlebot4_node's dock power-saving calls
(/oakd/start_camera, /oakd/stop_camera) keep working. A reboot restores the
stock camera as well.
"""

import sys
import time
from pathlib import Path

import rclpy
import yaml
from composition_interfaces.srv import ListNodes, LoadNode, UnloadNode
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue

HERE = Path(__file__).resolve().parent
PROFILES = {
    "rgbd": HERE / "oakd_mission_rgbd.yaml",
    "default": Path("/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml"),
}
CONTAINER = "/oakd_container"


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, sub in value.items():
            flatten(f"{prefix}.{key}" if prefix else key, sub, out)
    else:
        out[prefix] = value


def to_param(name, value):
    v = ParameterValue()
    if isinstance(value, bool):
        v.type, v.bool_value = ParameterType.PARAMETER_BOOL, value
    elif isinstance(value, int):
        v.type, v.integer_value = ParameterType.PARAMETER_INTEGER, value
    elif isinstance(value, float):
        v.type, v.double_value = ParameterType.PARAMETER_DOUBLE, value
    else:
        v.type, v.string_value = ParameterType.PARAMETER_STRING, str(value)
    return Parameter(name=name, value=v)


def call(node, client, request, timeout=20.0):
    if not client.wait_for_service(timeout_sec=10.0):
        raise RuntimeError(f"service {client.srv_name} not available")
    future = client.call_async(request)
    end = time.monotonic() + timeout
    while not future.done() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not future.done():
        raise RuntimeError(f"service {client.srv_name} timed out")
    return future.result()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "status"
    rclpy.init()
    node = rclpy.create_node("tb4_demo_camera_swap")
    lst = node.create_client(ListNodes, f"{CONTAINER}/_container/list_nodes")
    try:
        loaded = call(node, lst, ListNodes.Request())
        current = [(u, n) for u, n in zip(loaded.unique_ids, loaded.full_node_names) if n == "/oakd"]
        if mode == "status":
            print({"container": CONTAINER, "components": list(zip(loaded.unique_ids, loaded.full_node_names))})
            pipe = node.create_client(
                __import__("rcl_interfaces.srv", fromlist=["GetParameters"]).GetParameters,
                "/oakd/get_parameters")
            if current and pipe.wait_for_service(timeout_sec=5.0):
                req = pipe.srv_type.Request(names=["camera.i_pipeline_type"])
                res = call(node, pipe, req)
                print({"pipeline_type": res.values[0].string_value if res.values else None})
            return 0
        if mode not in PROFILES:
            raise SystemExit(__doc__)
        raw = yaml.safe_load(PROFILES[mode].read_text())
        params = {}
        flatten("", raw["/oakd"]["ros__parameters"], params)
        unload = node.create_client(UnloadNode, f"{CONTAINER}/_container/unload_node")
        for uid, name in current:
            res = call(node, unload, UnloadNode.Request(unique_id=uid))
            print({"unloaded": name, "id": uid, "success": res.success, "error": res.error_message})
            if not res.success:
                return 2
        time.sleep(2.0)  # let the depthai device close before reopening
        load = node.create_client(LoadNode, f"{CONTAINER}/_container/load_node")
        req = LoadNode.Request(package_name="depthai_ros_driver", plugin_name="depthai_ros_driver::Camera",
                               node_name="oakd", node_namespace="/",
                               parameters=[to_param(k, v) for k, v in params.items()])
        res = call(node, load, req, timeout=60.0)
        print({"loaded": res.full_node_name, "id": res.unique_id, "success": res.success,
               "error": res.error_message, "profile": str(PROFILES[mode])})
        return 0 if res.success else 2
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
