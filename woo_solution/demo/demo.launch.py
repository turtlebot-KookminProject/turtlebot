"""Autonomous demo on the real TurtleBot4 (or the VM SIL robot).

Live SLAM from the start pose + Nav2 (Isaac-validated RPP/NavFn settings,
real-time) + Original-ArUco RGB-D detector + v13 explorer + command relay
(demo_relay.py; optional raw-scan check on reverse commands).
No AMCL and no saved map: the occupancy grid is built during the run.
Run through demo.sh, which resets the odom origin first and writes the
per-run parameter files.
"""

import json
import os
from pathlib import Path
from runpy import run_path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess,
                            IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

HERE = Path(__file__).resolve().parent
SERVERS = [
    ("nav2_controller", "controller_server", [("cmd_vel", "/demo/nav_raw")]),
    ("nav2_planner", "planner_server", []),
    ("nav2_smoother", "smoother_server", []),
    ("nav2_behaviors", "behavior_server", [("cmd_vel", "/demo/nav_raw")]),
    ("nav2_bt_navigator", "bt_navigator", []),
    ("nav2_velocity_smoother", "velocity_smoother",
     [("cmd_vel", "/demo/nav_raw"), ("cmd_vel_smoothed", "/demo/nav_cmd")]),
]


def setup(context):
    get = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    run = Path(get("run_dir"))
    nav_params = str(run / "nav2_demo.yaml")
    slam_params = str(run / "slam_demo.yaml")
    speed, max_w = float(get("speed")), float(get("max_angular"))
    scan_w = float(get("scan_angular")) or max_w
    prior_base = Path(os.environ.get("TB4_PRIOR_DIR", str(HERE / "prior")))   # SIL: sil/prior_sil
    prior_dir = str(prior_base) if (get("prior_room") == "true"
                                    and (prior_base / "studio_room_allowed.yaml").exists()) else ""
    # Experiment hook: JSON dict of extra autopilot parameters (A/B runs in SIL).
    extra_ap = json.loads(os.environ.get("TB4_AUTOPILOT_PARAMS", "{}") or "{}")

    def bool_param(key, *, pop=False):
        val = extra_ap.pop(key, False) if pop else extra_ap.get(key, False)
        if type(val) is not bool:
            raise ValueError(f"{key} must be a JSON boolean")
        return val

    _meta = None

    def params_meta():
        nonlocal _meta
        if _meta is None:
            _meta = json.loads((run / "params_meta.json").read_text())
        return _meta

    motion_published_retry = bool_param("motion_published_retry", pop=True)
    reverse_scan_guard = bool_param("reverse_scan_guard", pop=True)
    handoff = bool_param("recovery_swept_handoff")
    clutter_navigation = bool_param("clutter_navigation", pop=True)
    weak_visual_cue = bool_param("weak_visual_cue")
    marker_hints = bool_param("marker_hints")
    corner = bool_param("box_corner_probe")
    outline = bool_param("outline_inspection")
    # Studio goals still pass the registered room mask, and Nav2 uses the glass-wall scan.
    studio_guard = ((handoff or clutter_navigation) and get('room_scope') == 'glass' and get('scan_wall') == 'true'
                    and bool(prior_dir))
    if outline and (corner or extra_ap.get('prior_dir') or (get('prior_room') == 'true' and not studio_guard)):
        raise ValueError('outline_inspection requires exclusive outline routing and a supported glass-wall configuration')
    if os.environ.get('TB4_MAC_ADVISOR') == '1':
        extra_ap['mac_view_robot_radius'] = float(params_meta()['robot_radius'])
    if corner or outline:
        extra_ap['corner_footprint_radius'] = float(params_meta()['robot_radius'])
    if extra_ap.get('raised_costmap', False):
        radius = params_meta().get('robot_radius') or .175
        extra_ap['raised_exclusion_radius'] = float(radius)+.02
    rgb, depth, info = get("rgb_topic"), get("depth_topic"), get("camera_info_topic")
    actions = []
    if auto_stop_delay := float(os.environ.get("TB4_AUTO_STOP_AFTER_DONE_S") or 0):
        from uuid import uuid4

        from launch.actions import SetEnvironmentVariable

        if not 1e-9 <= auto_stop_delay < 2**63 / 1e9:
            raise ValueError("TB4_AUTO_STOP_AFTER_DONE_S must fit a positive steady-clock timer")
        actions.append(SetEnvironmentVariable("TB4_TEARDOWN_SESSION", uuid4().hex))

    transport = get("camera_transport")
    record_rgb = rgb + "/compressed" if transport in ("rgbjpeg", "compressed") else rgb
    record_depth = depth + "/compressedDepth" if transport == "compressed" else depth
    detector_rgb_topic = "/oakd/rgb/preview/image_raw"
    if transport == "rgbjpeg":
        detector_rgb_topic += "/compressed"
        rgb += "/compressed"
    elif transport == "compressed":
        decoded_rgb = "/demo/camera/rgb"
        actions.append(Node(package="image_transport", executable="republish", name="rgb_decompress",
                            parameters=[{"in_transport": "compressed", "out_transport": "raw"}],
                            remappings=[("in/compressed", rgb + "/compressed"), ("out", decoded_rgb)]))
        rgb = decoded_rgb
        decoded_depth = "/demo/camera/depth"
        actions.append(Node(package="image_transport", executable="republish", name="depth_decompress",
                            parameters=[{"in_transport": "compressedDepth", "out_transport": "raw"}],
                            remappings=[("in/compressedDepth", depth + "/compressedDepth"), ("out", decoded_depth)]))
        depth = decoded_depth

    camera_remaps = [
        (detector_rgb_topic, rgb),
        ("/oakd/stereo/image_raw", depth),
        ("/oakd/rgb/camera_info", info),
    ]
    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(Path(get_package_share_directory("slam_toolbox"))
                                          / "launch/online_async_launch.py")),
        launch_arguments={"use_sim_time": "false", "autostart": "true",
                          "slam_params_file": slam_params}.items()))
    bt_xml = str(HERE / "navigate_no_backup.xml")
    optical = bool_param("optical_structure_alignment")
    if optical:
        prepare = run_path(str(HERE / 'optical_alignment.py'))['prepare_controller']
        nav_params = prepare(run, nav_params, bt_xml)
    prefer_unvisited = bool_param("prefer_unvisited")
    if prefer_unvisited:
        if not clutter_navigation:
            raise ValueError('prefer_unvisited requires clutter_navigation')
        extra_ap['visit_map_input'] = '/demo/route_cost_map' if prior_dir and get('scan_wall') == 'true' else '/map'
        if studio_guard:
            extra_ap.setdefault('excluded_marker_id', 0)
    if clutter_navigation:
        transit = run_path(str(HERE / 'make_params.py'))
        replan = transit['transit_replan_mode'](clutter_navigation)
        transit_xy_raw = os.environ.get('TB4_TRANSIT_XY_TOL', '').strip()
        transit_args = (float(transit_xy_raw),) if transit_xy_raw else ()
        nav_params, extra_ap['transit_tree'] = transit['prepare_transit'](
            run, nav_params, bt_xml, prefer_unvisited, replan, *transit_args)
        if (run / 'navigate_nflb.xml').is_file():
            extra_ap['nflb_tree'] = str(run / 'navigate_nflb.xml')
        extra_ap['reposition_turn_radius'] = float(params_meta()['robot_radius'])

    for pkg, name, remaps in SERVERS:
        extra = [{"default_nav_to_pose_bt_xml": bt_xml}] if name == "bt_navigator" else []
        actions.append(Node(package=pkg, executable=name, name=name, output="screen",
                            parameters=[nav_params, *extra], remappings=remaps,
                            ros_arguments=["--log-level", "warn"]))
    # bond_timeout 15 s (was 5): VM SIL 2026-11-18, a 6 s stall of the whole VM made the lifecycle manager
    # reset all of Nav2 mid-run. Stale commands: the wireless robot filter drops commands older than 0.35 s and
    # Create3 stops after 0.5 s without a command (demo_guard, which also dropped them, was removed 2026-11-20).
    actions.append(Node(package="nav2_lifecycle_manager", executable="lifecycle_manager",
                        name="lifecycle_manager_navigation", output="screen",
                        parameters=[{"autostart": True, "use_sim_time": False, "bond_timeout": 15.0,
                                     "node_names": [s[1] for s in SERVERS]}]))
    out = str(run)
    mac_nano = bool_param("mac_aruco_nano", pop=True)
    eagle_eye = bool_param("eagle_eye", pop=True)
    aruco_tf_timeout = extra_ap.pop("aruco_tf_lookup_timeout_s", None)
    if aruco_tf_timeout is None:
        env_tf_to = os.environ.get("TB4_ARUCO_TF_TIMEOUT_S", "").strip()
        if env_tf_to:
            aruco_tf_timeout = float(env_tf_to)
    if mac_nano:
        detector_exec = dict(executable=os.environ.get("TB4_DEMO_PYTHON", "python3"),
                             arguments=[str(HERE / "mac_aruco/mac_aruco_depth.py")])
    else:
        detector_exec = dict(package="osp_tb4", executable="aruco_depth")
    detector_params = {"use_sim_time": False, "output_dir": out,
                       "phone_gate": extra_ap.get("phone_gate", False), "motion_published_retry": motion_published_retry,
                       "weak_visual_cue": weak_visual_cue, "box_corner_probe": corner or outline,
                       "marker_hints": marker_hints,
                       "rgb_compressed": transport == "rgbjpeg"}
    exposure_sync = bool_param("motion_exposure_sync", pop=True)
    wiener_gray = bool_param("motion_wiener_gray", pop=True)
    if exposure_sync or wiener_gray:
        detector_params["motion_exposure_sync"] = exposure_sync
        detector_params["motion_wiener_gray"] = wiener_gray
        if "motion_exposure_sec" in extra_ap:
            exposure = extra_ap.pop("motion_exposure_sec")
            detector_params["motion_exposure_sec"] = exposure if type(exposure) is float else 0.0
    if aruco_tf_timeout is not None:
        detector_params["tf_lookup_timeout_s"] = float(aruco_tf_timeout)
    if eagle_eye:
        detector_params["eagle_eye"] = True
    depth_local_relay = os.environ.get("TB4_WIRED") == "1" and transport != "compressed"
    if depth_local_relay:
        detector_params["depth_local_relay"] = True
    detector = Node(**detector_exec, name="aruco_depth", output="screen",
                    parameters=[detector_params], remappings=camera_remaps)
    motion_session = None
    if (prefer_unvisited and os.environ.get('TB4_WIRED') == '1'
            and get('record') == 'true' and get('cmd_topic') == '/cmd_vel'):
        import uuid
        motion_session = uuid.uuid4().hex
        extra_ap['pi_hazard_topic'] = '/woo/trace_' + motion_session + '/hazards'
        actions.append(ExecuteProcess(
            cmd=[os.environ.get('TB4_DEMO_PYTHON', 'python3'), str(HERE / 'wired_motion_trace.py'),
                 out, motion_session], output='log', sigterm_timeout='12', sigkill_timeout='4'))
    cable_filter = (os.environ.get('TB4_WIRED') == '1'
                    and os.environ.get('TB4_REAR_CABLE_FILTER', '1') != '0')
    backup_lease = (os.environ.get('TB4_WIRED') == '1'
                    and os.environ.get('TB4_BACKUP_OVERRIDE', '1') != '0')
    if backup_lease:
        # Manual Mac stop also needs the runner's 26 s restoration window.
        lease_mode = os.environ.get('TB4_BACKUP_OVERRIDE_MODE', 'backup_only')
        actions.append(ExecuteProcess(
            cmd=[os.environ.get('TB4_DEMO_PYTHON', 'python3'), str(HERE / 'backup_safety_lease.py'),
                 out, lease_mode], output='log',
                 sigterm_timeout='30' if auto_stop_delay or os.environ.get('TB4_MAC_REVIEW') == '1' else '12',
                 sigkill_timeout='4'))
    autopilot_remaps = ([(src, "/demo/depth_for_autopilot" if src == "/oakd/stereo/image_raw" else dst)
                         for src, dst in camera_remaps]
                        if depth_local_relay else camera_remaps)
    autopilot = Node(executable=os.environ.get("TB4_DEMO_PYTHON", "python3"),
                     arguments=[str(HERE / "demo_autopilot.py")], name="autopilot", output="screen",
                     parameters=[{"use_sim_time": False, "output_dir": out, "autostart": False,
                                  "mission_mode": "adaptive", "target_count": int(get("target_count")),
                                  "time_limit": float(get("time_limit")),
                                  "travel_speed": speed, "max_angular": max_w, "scan_angular": scan_w,
                                  # SIL test hook only: force one dead-end recovery at t seconds
                                  "debug_force_recovery_at": float(os.environ.get("TB4_FORCE_RECOVERY_AT", "-1")),
                                  "prior_dir": prior_dir, "room_scope": get("room_scope"),
                                  "view_rules": get("view_rules"), **extra_ap}],
                     remappings=autopilot_remaps + [("/cmd_vel", "/demo/mission_stop_twist")])
    scan_wall = bool(prior_dir) and get("scan_wall") == "true"
    if get("prior_room") == "true" and get("scan_wall") == "true" and not prior_dir:
        raise RuntimeError("glass protection requested but studio prior map is unavailable")
    relay_params = {"use_sim_time": False, "run_dir": str(run),
                    "reverse_scan_guard": reverse_scan_guard, "recovery_swept_handoff": handoff}
    if cable_filter:
        relay_params["scan_topic"] = "/demo/scan_filtered"
    guard = Node(executable=os.environ.get("TB4_DEMO_PYTHON", "python3"),
                 arguments=[str(HERE / "demo_relay.py")], name="demo_relay", output="screen",
                 parameters=[relay_params],
                 remappings=[("/cmd_vel", get("cmd_topic"))])
    actions += [detector, autopilot, guard]
    critical_nodes = [detector, autopilot, guard]
    if cable_filter:
        cable_node = Node(executable=os.environ.get("TB4_DEMO_PYTHON", "python3"),
                          arguments=[str(HERE / "rear_cable_filter.py")], name="rear_cable_filter", output="screen",
                          parameters=[{"use_sim_time": False, "output_dir": out,
                                       "scan_in": "/scan", "scan_out": "/demo/scan_filtered",
                                       "compensate_scan_midpoint": os.environ.get("TB4_SCAN_COMPENSATE_MIDPOINT", "1") != "0",
                                       "stamp_offset_sec": float(os.environ.get("TB4_SCAN_STAMP_OFFSET_SEC", "-0.033"))}])
        actions.append(cable_node)
        critical_nodes.append(cable_node)
    if scan_wall:
        # Development people-wall emulation: costmaps, collision monitor (via make_params
        # --scan-topic) and the guard read /demo/scan_walled (SLAM keeps /scan). Without it they
        # get no scan, so its exit ends the run like the other critical processes.
        wall_params = {"use_sim_time": False, "output_dir": out}
        if cable_filter:
            wall_params["scan_in"] = "/demo/scan_filtered"
        wall = Node(executable=os.environ.get("TB4_DEMO_PYTHON", "python3"),
                    arguments=[str(HERE / "glass_scan_wall.py")], name="glass_scan_wall", output="screen",
                    parameters=[wall_params])
        actions.append(wall)
        critical_nodes.append(wall)
    if prior_dir:
        # Glass practice also consumes this node's copy of the live SLAM grid.
        room_node = Node(executable=os.environ.get("TB4_DEMO_PYTHON", "python3"),
                            arguments=[str(HERE / "prior_room_node.py")], name="prior_room", output="screen",
                            parameters=[{"use_sim_time": False, "prior_dir": prior_dir, "output_dir": out,
                                         "scope": get("room_scope"),
                                         # SIL test hook only: lock to a known transform "x y yaw"
                                         "fixed_transform": os.environ.get("TB4_PRIOR_FIXED", "")}])
        actions.append(room_node)
        if scan_wall:
            critical_nodes.append(room_node)
    for critical in critical_nodes:
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=critical,
            on_exit=lambda event, ctx: [] if ctx.is_shutdown else
            [EmitEvent(event=Shutdown(reason="critical demo process exited"))])))
    if get("rviz") == "true":
        # Parallels' virtual GPU fails RViz's GLSL 1.20 shaders (black view); TB4_RVIZ_SOFTWARE=1 uses Mesa llvmpipe.
        soft = {"LIBGL_ALWAYS_SOFTWARE": "1"} if os.environ.get("TB4_RVIZ_SOFTWARE") == "1" else None
        actions.append(Node(package="rviz2", executable="rviz2", name="rviz2",
                            arguments=["-d", str(HERE / ("demo_slim.rviz" if os.environ.get("TB4_SLIM_RVIZ") == "1"
                                                         else "demo.rviz"))],
                            output="log", additional_env=soft))
    if get("record") == "true":
        record_camera = os.environ.get("TB4_RECORD_CAMERA", "0") == "1"
        bag_qos = HERE / "bag_qos.yaml"
        if os.environ.get("TB4_WIRED") == "1":
            import yaml
            profiles = yaml.safe_load(bag_qos.read_text()) or {}
            qos_topics = (record_rgb, record_depth, info) if record_camera else (info,)
            for topic in qos_topics:
                profiles[topic] = {"reliability": "reliable", "durability": "volatile",
                                   "history": "keep_last", "depth": 5}
            bag_qos = run / "bag_qos_applied.yaml"
            bag_qos.write_text(yaml.safe_dump(profiles))
        camera_bag_topics = [record_rgb, record_depth, "/oakd/stereo/camera_info"] if record_camera else []
        actions.append(ExecuteProcess(
            cmd=["ros2", "bag", "record", "-o", str(run / "bag"),
                 "--include-hidden-topics", "--qos-profile-overrides-path", str(bag_qos),
                 "/scan", "/demo/scan_walled", *(["/demo/scan_filtered"] if cable_filter else []), "/odom", "/tf", "/tf_static", "/map", "/plan", "/cmd_vel",
                 "/aruco/observations", "/aruco_average_positions", "/mission/status",
                 "/mission/stop", "/demo/guard_state", "/demo/nav_cmd", info,
                 # Post-run safety review (2026-11-20): every command source, the estop, Create3 reflexes and power.
                 "/demo/recovery_cmd", "/demo/mission_stop_twist", "/demo/estop", "/demo/scan_wall_active",
                 "/demo/request_mac_view", "/demo/mac_view_advice", "/demo/mac_view_candidate",
                 *([extra_ap['pi_hazard_topic']] if motion_session else []),
                 "/hazard_detection", "/wheel_status", "/battery_state", "/dock_status",
                 *camera_bag_topics, "/diagnostics",
                 "/imu", "/mouse", "/cmd_vel_unstamped", "/demo/nav_raw", "/rosout",
                 "/navigate_to_pose/_action/status", "/follow_path/_action/status",
                 "/compute_path_to_pose/_action/status"],
            output="log", sigterm_timeout="12", sigkill_timeout="5"))
        actions.append(ExecuteProcess(
            cmd=[os.environ.get("TB4_DEMO_PYTHON", "python3"), str(HERE / "vm_telemetry.py"), str(run)],
            output="log"))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("run_dir"),
        DeclareLaunchArgument("full_speed", default_value="false"),
        DeclareLaunchArgument("accept_no_cliff", default_value="false"),
        DeclareLaunchArgument("speed", default_value="0.30"),
        DeclareLaunchArgument("max_angular", default_value="0.5"),
        DeclareLaunchArgument("time_limit", default_value="600.0"),
        DeclareLaunchArgument("rgb_topic", default_value="/oakd/rgb/image_raw"),
        DeclareLaunchArgument("depth_topic", default_value="/oakd/stereo/image_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/oakd/rgb/camera_info"),
        DeclareLaunchArgument("camera_transport", default_value="raw",
                              choices=["raw", "rgbjpeg", "compressed"],
                              description="raw images, JPEG RGB with raw depth, or JPEG RGB with compressedDepth"),
        DeclareLaunchArgument("rviz", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("record", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("manual_arm", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("cmd_topic", default_value="/cmd_vel",
                              description="guard output; /demo/cmd_vel_remote for the wireless robot filter"),
        DeclareLaunchArgument("target_count", default_value="3"),
        DeclareLaunchArgument("prior_room", default_value="false", choices=["true", "false"],
                              description="DEVELOPMENT ONLY glass/mirror guard from the 11-06 studio map "
                                          "(demo.sh --dev-glass-guard); off for the final demo"),
        DeclareLaunchArgument("room_scope", default_value="glass", choices=["glass", "glass_lockers", "room", "zone"],
                              description="dev guard scope: mirror+glass (people wall at the demo), "
                                          "+ raised lockers, or the whole room"),
        DeclareLaunchArgument("scan_wall", default_value="true", choices=["true", "false"],
                              description="dev guard: insert the mirror/glass wall into the LiDAR scan "
                                          "(glass_scan_wall.py; demo.sh passes the matching --scan-topic)"),
        DeclareLaunchArgument("view_rules", default_value="auto", choices=["auto", "field", "v13"],
                              description="explorer camera rules (demo_autopilot.py view_rules): auto = field "
                                          "with the dev glass guard, v13 without"),
        DeclareLaunchArgument("scan_angular", default_value="0",
                              description="spin/scan rad/s (0 = max_angular)"),
        OpaqueFunction(function=setup),
    ])
