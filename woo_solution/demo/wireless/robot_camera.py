#!/usr/bin/env python3
"""Swap the OAK-D component inside turtlebot4.service's /oakd_container.

  robot_camera.py rgbd     load aligned RGB-D (720p at 10 fps, other profiles at 6 fps) (TB4_RGB_RES, default 360p raw RGB; 720/1080 use MJPEG RGB)
  robot_camera.py rgbd --rgb-res 360   raw RGB fallback (aliases: --rgb-360p / --rgb-720p)
  robot_camera.py rgbd --ir-dot MA    0 (off) or 2–1200 mA after confirming external power with TB4_IR_EXTERNAL_POWER=1
  robot_camera.py --check-only rgbd ...   validate options without contacting ROS
  robot_camera.py default  load the stock TurtleBot4 oakd_pro.yaml (RGB preview)
  robot_camera.py status   print the loaded component, pipeline type and IR readback

turtlebot4.service keeps running; only the /oakd component is unloaded and
reloaded with other parameters, so turtlebot4_node's dock power-saving calls
(/oakd/start_camera, /oakd/stop_camera) keep working. A reboot restores the
stock camera as well.

TB4_RGB_JPEG_QUALITY overrides the RGB JPEG quality (50–95) on compressed profiles.
"""

import argparse
import os
import re
import sys
import tempfile
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
RGBD_PROFILES = {
    "360": HERE / "oakd_mission_rgbd.yaml",
    "1080": HERE / "oakd_mission_rgbd_1080p.yaml",
    "720": HERE / "oakd_mission_rgbd_720p.yaml",
}
STOCK_PROFILE = Path("/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml")
RGBD_SIZES = {"360": "640x360", "720": "1280x720", "1080": "1920x1080"}
DEFAULT_IR_DOT = 0
IR_OVERCURRENT_WARNING = (
    "ERROR: IR 점 투사기 USB 과전류 위험 / IR dot projector caused USB over-current. "
    "Confirm external OAK-D power with TB4_IR_EXTERNAL_POWER=1 and specify TB4_IR_DOT or --ir-dot."
)
CONTAINER = "/oakd_container"


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, sub in value.items():
            flatten(f"{prefix}.{key}" if prefix else key, sub, out)
    else:
        out[prefix] = value


def to_param(name, value):
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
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


def call(node, client, request, timeout=20.0, service_timeout=10.0):
    import rclpy
    if not client.wait_for_service(timeout_sec=service_timeout):
        raise RuntimeError(f"service {client.srv_name} not available")
    future = client.call_async(request)
    end = time.monotonic() + timeout
    while not future.done() and time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    if not future.done():
        raise RuntimeError(f"service {client.srv_name} timed out")
    return future.result()


def ir_dot_ma(value):
    if not re.fullmatch(r"0*(?:[0-9]{1,3}|1[01][0-9]{2}|1200)", value):
        raise argparse.ArgumentTypeError("IR dot brightness must be an integer from 0 to 1200 mA")
    ma = int(value.lstrip("0") or "0")
    if ma == 1:
        raise argparse.ArgumentTypeError("DepthAI ROS 2.13 treats brightness 1 as full intensity. Use 0 or 2–1200 mA.")
    return ma


def parse_args(argv=None, env=None):
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="status", choices=("status", "rgbd", "default"))
    parser.add_argument("--check-only", action="store_true", help="validate options without contacting ROS")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rgb-res", choices=(*RGBD_PROFILES, "current"))
    for res in RGBD_PROFILES:
        group.add_argument(f"--rgb-{res}p", dest="rgb_res", action="store_const", const=res)
    parser.add_argument("--ir-dot", type=ir_dot_ma, metavar="MA", help="dot brightness in mA (0 is off)")
    parser.add_argument("--keep-current-ir", action="store_true",
                        help="check current RGB-D brightness before reloading (positive IR must be requested explicitly)")
    args = parser.parse_args(argv)
    if args.mode != "rgbd":
        if args.rgb_res or args.ir_dot is not None or args.keep_current_ir:
            parser.error("resolution and IR options require rgbd")
        return args
    if args.rgb_res is None:
        args.rgb_res = env.get("TB4_RGB_RES", "360")
        if args.rgb_res not in RGBD_PROFILES:
            parser.error("TB4_RGB_RES must be 360, 720 or 1080")
    if args.ir_dot is None and "TB4_IR_DOT" in env:
        try:
            args.ir_dot = ir_dot_ma(env["TB4_IR_DOT"])
        except argparse.ArgumentTypeError as exc:
            parser.error(f"TB4_IR_DOT: {exc}")
    args.keep_current_ir = args.keep_current_ir and args.ir_dot is None
    if args.ir_dot is None:
        args.ir_dot = DEFAULT_IR_DOT
    if args.ir_dot > 0 and env.get("TB4_IR_EXTERNAL_POWER") != "1":
        parser.exit(2, f"{IR_OVERCURRENT_WARNING}\n")
    quality = env.get("TB4_RGB_JPEG_QUALITY")
    if quality is not None and not re.fullmatch(r"[5-8][0-9]|9[0-5]", quality):
        parser.error("TB4_RGB_JPEG_QUALITY must be an integer from 50 to 95")
    args.jpeg_quality = int(quality) if quality is not None else None
    return args


def read_settings(node):
    from rcl_interfaces.msg import ParameterType
    from rcl_interfaces.srv import GetParameters

    client = node.create_client(GetParameters, "/oakd/get_parameters")
    req = GetParameters.Request(names=[
        "camera.i_pipeline_type", "rgb.i_isp_num", "rgb.i_isp_den",
        "camera.i_enable_ir", "camera.i_laser_dot_brightness",
    ])
    response = call(node, client, req, timeout=5.0, service_timeout=5.0)
    if response is None or len(response.values) != len(req.names):
        raise RuntimeError("incomplete /oakd parameter response")
    fields = {
        ParameterType.PARAMETER_STRING: "string_value",
        ParameterType.PARAMETER_INTEGER: "integer_value",
        ParameterType.PARAMETER_BOOL: "bool_value",
        ParameterType.PARAMETER_DOUBLE: "double_value",
    }
    pipeline, num, den, enable_ir, brightness = (
        getattr(value, fields.get(value.type, ""), None) for value in response.values
    )
    rgb_res = {(1, 3): "360", (2, 3): "720", (1, 1): "1080"}.get((num, den)) if pipeline == "RGBD" else None
    ir_dot = None
    if enable_ir is False:
        ir_dot = 0
    elif (enable_ir is True and type(brightness) in (int, float)
          and 0 <= brightness <= 1200 and brightness == int(brightness)):
        ir_dot = 1200 if brightness == 1 else int(brightness)  # driver maps raw 1 to full intensity
    print({"pipeline_type": pipeline, "rgbd_resolution": RGBD_SIZES.get(rgb_res),
           "ir_enabled": enable_ir, "i_laser_dot_brightness": brightness})
    return pipeline, rgb_res, ir_dot


def write_load_epoch(epoch_ns):
    seconds, nanoseconds = divmod(epoch_ns, 1_000_000_000)
    path = Path.home() / "tb4_demo_wireless" / "sessions" / "camera_load_epoch"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     delete=False) as output:
        tmp_path = Path(output.name)
        try:
            output.write(f"{seconds}.{nanoseconds:09d}\n")
            output.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def main(argv=None):
    args = parse_args(argv)
    if args.check_only:
        return 0
    mode = args.mode
    import rclpy
    import yaml
    from composition_interfaces.srv import ListNodes, LoadNode, UnloadNode
    from std_srvs.srv import Trigger
    rclpy.init()
    node = rclpy.create_node("tb4_demo_camera_swap")
    lst = node.create_client(ListNodes, f"{CONTAINER}/_container/list_nodes")
    try:
        loaded = call(node, lst, ListNodes.Request())
        current = [(u, n) for u, n in zip(loaded.unique_ids, loaded.full_node_names) if n == "/oakd"]
        if len(current) > 1:
            print("ERROR: multiple /oakd components in the container; refusing camera operation.", file=sys.stderr)
            return 3
        if mode == "status":
            print({"container": CONTAINER, "components": list(zip(loaded.unique_ids, loaded.full_node_names))})
            if not current:
                print("ERROR: camera component is not loaded.", file=sys.stderr)
                return 2
        pipeline = live_res = live_ir_dot = None
        if current and (mode == "status" or args.rgb_res == "current" or args.keep_current_ir):
            try:
                pipeline, live_res, live_ir_dot = read_settings(node)
            except RuntimeError as exc:
                print(f"camera parameters unavailable: {exc}", file=sys.stderr)
        if mode == "status":
            print(f"IR dot: {live_ir_dot} mA" if live_ir_dot is not None else "IR dot: unknown")
            return 0
        rgb_res = live_res if args.rgb_res == "current" else args.rgb_res
        if mode == "rgbd" and rgb_res is None:
            print("ERROR: current RGB-D resolution unavailable for this IR toggle.", file=sys.stderr)
            return 2
        if mode == "rgbd" and args.keep_current_ir and pipeline == "RGBD" and live_ir_dot:
            print(IR_OVERCURRENT_WARNING, file=sys.stderr)
            return 2
        profile = RGBD_PROFILES[rgb_res] if mode == "rgbd" else STOCK_PROFILE
        print(f"requested profile: {profile}", flush=True)
        raw = yaml.safe_load(profile.read_text())
        params = {}
        flatten("", raw["/oakd"]["ros__parameters"], params)
        if mode == "rgbd":
            ir_dot = args.ir_dot
            params["camera.i_enable_ir"] = ir_dot > 0
            params["camera.i_laser_dot_brightness"] = ir_dot
            params["camera.i_floodlight_brightness"] = 0
            if args.jpeg_quality is not None and params["rgb.i_low_bandwidth"]:
                params["rgb.i_low_bandwidth_quality"] = args.jpeg_quality
            print(f"requested IR dot: {ir_dot} mA", flush=True)
        # A successful component unload does not always release the OAK-D USB
        # device. Stop its pipeline first and require an acknowledged response.
        if current:
            stop = node.create_client(Trigger, "/oakd/stop_camera")
            try:
                stopped = call(node, stop, Trigger.Request(), timeout=20.0)
            except RuntimeError as exc:
                print(f"ERROR: camera stop was not confirmed: {exc}", file=sys.stderr)
                return 2
            if not stopped.success:
                print(f"ERROR: camera stop failed: {getattr(stopped, 'message', '')}", file=sys.stderr)
                return 2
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
        load_epoch_ns = time.time_ns()
        res = call(node, load, req, timeout=60.0)
        if res.success:
            try:
                write_load_epoch(load_epoch_ns)
            except OSError as exc:
                print(f"ERROR: camera loaded but camera_load_epoch could not be written: {exc}", file=sys.stderr)
                return 2
        print({"loaded": res.full_node_name, "id": res.unique_id, "success": res.success,
               "error": res.error_message, "profile": str(profile)})
        if res.success:
            print("Component loaded; verify live RGB-D frames before a mission.")
        return 0 if res.success else 2
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
