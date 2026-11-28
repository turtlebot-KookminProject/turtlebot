#!/usr/bin/env bash
# Wired TurtleBot4 workflow using the shared woo_solution camera and network setup.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
solution=$PWD
shared_field="${TB4_FIELD_HELPER:-$HOME/tb4_demo/field.sh}"
case "${1:-}" in
  net|link|camstat|clean|dock|undock)
    if [[ ! -f "$shared_field" ]]; then
      echo "Install the shared field helper with ../woo_solution/install_laptop.sh first." >&2
      exit 2
    fi
    exec bash "$shared_field" "$@"
    ;;
  cam|camera-ir-on|camera-ir-off)
    camera_action=$1
    ir_mode=on
    case "$1" in
      cam)
        resolution=${TB4_RGB_RES:-720}
        case "$resolution" in
          360|720|1080) camera_action="camera-$resolution" ;;
          *) echo "TB4_RGB_RES must be 360, 720, or 1080." >&2; exit 2 ;;
        esac
        ir_mode=${TB4_IR_MODE:-on}
        ;;
      camera-ir-off) ir_mode=off ;;
    esac
    case "$ir_mode" in
      on)
        if [[ ${TB4_IR_EXTERNAL_POWER:-} != 1 ]]; then
          echo "Confirm the OAK-D external power connection with TB4_IR_EXTERNAL_POWER=1." >&2
          exit 2
        fi
        dot=${TB4_IR_DOT:-}
        if [[ ! $dot =~ ^[1-9][0-9]{0,3}$ ]] || (( dot < 2 || dot > 1200 )); then
          echo "Set TB4_IR_DOT explicitly to an integer from 2 to 1200 mA." >&2
          exit 2
        fi
        ir_env="TB4_IR_EXTERNAL_POWER=1 TB4_IR_DOT=$dot "
        ;;
      off) ir_env="TB4_IR_DOT=0 " ;;
      *) echo "TB4_IR_MODE must be on or off." >&2; exit 2 ;;
    esac
    depth_grid=${TB4_DEPTH_GRID:-320x180}
    case "$depth_grid" in
      320x180|640x360) ;;
      *) echo "TB4_DEPTH_GRID must be 320x180 or 640x360." >&2; exit 2 ;;
    esac
    exec timeout 200 ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 \
      "${ir_env}bash -s -- $camera_action $depth_grid" <<'ROBOT_CAMERA'
set -e
camera_action=$1
depth_grid=$2
helper="$HOME/tb4_demo_wireless"
if ! grep -q TB4_IR_EXTERNAL_POWER "$helper/robot_camera.py"; then
  echo 'Update the robot camera helper from woo_solution/demo/wireless first.' >&2
  exit 2
fi

case "$camera_action:$depth_grid" in
  camera-720:320x180|camera-ir-on:320x180|camera-ir-off:320x180)
    if systemctl --user is-active --quiet tb4-demo-bridge; then
      echo 'Stop the Woo demo bridge before changing the Seongmin camera profile.' >&2
      exit 2
    fi
    # Stage a separate 720p profile for this load. Keep the shared Woo profile on the Pi.
    staged=$(mktemp -d)
    trap 'find "$staged" -maxdepth 1 -type f -delete; find "$staged" -maxdepth 1 -type l -delete; rmdir "$staged"' EXIT
    cp -- "$helper/robot_demo.bash" "$helper/robot_camera.py" "$staged/"
    ln -s -- "$helper/oakd_mission_rgbd.yaml" "$helper/oakd_mission_rgbd_1080p.yaml" "$staged/"
    python3 - "$helper/oakd_mission_rgbd_720p.yaml" "$staged/oakd_mission_rgbd_720p.yaml" <<'PROFILE'
import sys
from pathlib import Path

import yaml

source, target = map(Path, sys.argv[1:])
profile = yaml.safe_load(source.read_text())
stereo = profile["/oakd"]["ros__parameters"]["stereo"]
stereo.update(i_width=320, i_height=180)
target.write_text(yaml.safe_dump(profile))
PROFILE
    bash "$staged/robot_demo.bash" "$camera_action"
    ;;
  *) bash "$helper/robot_demo.bash" "$camera_action" ;;
esac
bash "$helper/robot_demo.bash" camera-status
ROBOT_CAMERA
    ;;
  start|check|status|go|stop|record-depth) ;;
  *)
    echo "Usage: $0 {net|link|cam|camstat|camera-ir-on|camera-ir-off|clean|dock|undock|start|check|status|go|stop|record-depth}"
    exit 2
    ;;
esac

shared_install="$(cd -- "$(dirname -- "$shared_field")" && pwd)"
if [[ ! -f "$shared_install/demo/demo_env.bash" ]]; then
  echo "Install woo_solution/install_laptop.sh first." >&2
  exit 2
fi
export TB4_WIRED=1 TB4_STATIC_PEERS="${TB4_STATIC_PEERS-192.168.185.3}"
if [[ ! -v TB4_FASTDDS_PROFILE ]]; then
  TB4_FASTDDS_PROFILE="$(mktemp "${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/seongmin-fastdds.XXXXXX")"
  /usr/bin/python3 - "$shared_install/fastdds_wired_peers.xml" "$TB4_FASTDDS_PROFILE" <<'PYXML'
import sys
import xml.etree.ElementTree as ET

namespace = 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'
ET.register_namespace('', namespace)

def tag(name):
    return f'{{{namespace}}}{name}'

tree = ET.parse(sys.argv[1])
root = tree.getroot()
profiles = root if root.tag == tag('profiles') else root.find(tag('profiles'))
rtps = profiles.find(f"{tag('participant')}[@is_default_profile='true']/{tag('rtps')}") if profiles is not None else None
if profiles is not None and rtps is not None and rtps.find(tag('userTransports')) is None and profiles.find(tag('transport_descriptors')) is None:
    transports = ET.Element(tag('transport_descriptors'))
    profiles.insert(0, transports)
    transport = ET.SubElement(transports, tag('transport_descriptor'))
    for name, value in (
        ('transport_id', 'seongmin_wired_udp'), ('type', 'UDPv4'),
        ('sendBufferSize', '1048576'), ('receiveBufferSize', '4194304'),
    ):
        ET.SubElement(transport, tag(name)).text = value
    user_transports = ET.SubElement(rtps, tag('userTransports'))
    ET.SubElement(user_transports, tag('transport_id')).text = 'seongmin_wired_udp'
    if rtps.find(tag('useBuiltinTransports')) is None:
        ET.SubElement(rtps, tag('useBuiltinTransports')).text = 'false'
tree.write(sys.argv[2], encoding='utf-8', xml_declaration=True)
PYXML
fi
export TB4_FASTDDS_PROFILE
source "$shared_install/demo/demo_env.bash"
source ros2_ws/install/local_setup.bash

depth=/oakd/stereo/image_raw
info=/oakd/rgb/camera_info
case "${TB4_RGB_RES:-720}" in
  360) rgb=/oakd/rgb/image_raw; compressed=false; check_args=() ;;
  720|1080) rgb=/oakd/rgb/image_raw/compressed; compressed=true; check_args=(--rgb-compressed) ;;
  *) echo "TB4_RGB_RES must be 360, 720, or 1080." >&2; exit 2 ;;
esac

depth_wire=
if [[ $1 == check || $1 == start ]]; then
  case "${TB4_DEPTH_TRANSPORT:-compressedDepth}" in
    compressedDepth)
      depth_wire="$depth/compressedDepth"
      # Allow a user-local ROS package prefix on laptops without sudo access.
      plugin_prefix="${XDG_DATA_HOME:-$HOME/.local/share}/seongmin/ros/jazzy"
      if ! ros2 pkg prefix compressed_depth_image_transport >/dev/null 2>&1 &&
         [[ -f $plugin_prefix/share/ament_index/resource_index/packages/compressed_depth_image_transport ]]; then
        export AMENT_PREFIX_PATH="$plugin_prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
        export LD_LIBRARY_PATH="$plugin_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      fi
      if ! ros2 pkg prefix compressed_depth_image_transport >/dev/null; then
        echo "Install ros-jazzy-compressed-depth-image-transport on the laptop." >&2
        exit 2
      fi
      ;;
    raw) ;;
    *) echo "TB4_DEPTH_TRANSPORT must be compressedDepth or raw." >&2; exit 2 ;;
  esac
fi

case "$1" in
  check)
    shift
    if [[ -n $depth_wire ]]; then
      depth="/seongmin/readiness_$$/depth"
      "$(ros2 pkg prefix image_transport)/lib/image_transport/republish" --ros-args \
        -r __node:=seongmin_readiness_depth_decoder -p in_transport:=compressedDepth -p out_transport:=raw \
        -r "in/compressedDepth:=$depth_wire" -r "out:=$depth" \
        -p "qos_overrides.${depth_wire}.subscription.reliability:=best_effort" &
      decoder_pid=$!
      trap 'kill "$decoder_pid" 2>/dev/null || true; wait "$decoder_pid" 2>/dev/null || true' EXIT
      trap 'exit 130' INT
      trap 'exit 143' TERM
    fi
    /usr/bin/python3 scripts/check_robot_ready.py --rgb "$rgb" --depth "$depth" --info "$info" \
      --rectify-registered-rgbd "${check_args[@]}" "$@"
    ;;
  start)
    graph=$(timeout 20 ros2 node list --no-daemon --spin-time 8)
    if grep -Eqx '/(controller_server|bt_navigator|autopilot|demo_relay|velocity_gate|teleop_twist_joy_node)' <<< "$graph"; then
      echo "Stop the existing navigation or joystick publisher before starting." >&2
      exit 2
    fi
    if ! camera_graph=$(timeout 20 ros2 topic info "$rgb" --no-daemon --spin-time 8) ||
       ! grep -Eq '^Publisher count: [1-9][0-9]*$' <<< "$camera_graph"; then
      echo "No RGB publisher on $rgb. Starting in manual standby; marker detection needs the camera profile." >&2
    fi
    if [[ -n $depth_wire ]] &&
       { ! depth_graph=$(timeout 20 ros2 topic info "$depth_wire" --no-daemon --spin-time 8) ||
         ! grep -Eq '^Publisher count: [1-9][0-9]*$' <<< "$depth_graph"; }; then
      echo "No compressed depth publisher on $depth_wire. Check the camera profile and robot image transport plugin." >&2
      exit 2
    fi
    mkdir -p results
    /usr/bin/python3 "$shared_install/demo/reset_origin.py" --timeout 20 --output results/real_origin_reset.json
    shift
    if [[ ${TB4_MARKER_BACKEND:-nano} == nano ]]; then
      nano_lib="${XDG_DATA_HOME:-$HOME/.local/share}/seongmin/aruco_nano/libseongmin_aruco_nano.so"
      [[ -f $nano_lib ]] || bash scripts/build_aruco_nano.sh
    fi
    relay_dir=$(mktemp -d "${TMPDIR:-/tmp}/tb4_field_relays.XXXXXX")
    relay_pids=()
    launch_pid=""
    cleanup_field_start() {
      local pid
      if [[ -n $launch_pid ]] && kill -0 "$launch_pid" 2>/dev/null; then
        kill -INT "$launch_pid" 2>/dev/null || true
        wait "$launch_pid" 2>/dev/null || true
      fi
      for pid in ${relay_pids[@]+"${relay_pids[@]}"}; do
        kill -TERM "$pid" 2>/dev/null || true
      done
      for pid in ${relay_pids[@]+"${relay_pids[@]}"}; do
        wait "$pid" 2>/dev/null || true
      done
      rm -rf "$relay_dir" 2>/dev/null || true
    }
    trap cleanup_field_start EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    if [[ ${TB4_PI_HAZARD_RELAY:-1} == 1 ]] && [[ -f $solution/scripts/pi_hazard_relay.py ]]; then
      /usr/bin/python3 "$solution/scripts/pi_hazard_relay.py" "$relay_dir" \
        >"$relay_dir/pi_hazard_relay.stdout.log" 2>&1 </dev/null &
      relay_pids+=("$!")
    fi
    if [[ ${TB4_BACKUP_LEASE:-1} == 1 ]] && [[ -f $shared_install/demo/backup_safety_lease.py ]]; then
      /usr/bin/python3 "$shared_install/demo/backup_safety_lease.py" "$relay_dir" backup_only \
        >"$relay_dir/backup_safety_lease.stdout.log" 2>&1 </dev/null &
      relay_pids+=("$!")
    fi
    ros2 launch osp_exploration stack.launch.py use_sim_time:=false auto_start:=false \
      dashboard:=true stamped_output:=true drive_by_search:=true revisit_weight:=1.0 \
      "marker_backend:=${TB4_MARKER_BACKEND:-nano}" \
      "wall_prior:=${TB4_WALL_PRIOR:-true}" "robot_radius:=${TB4_ROBOT_RADIUS:-0.20}" \
      coverage_dispersion_weight:=0.0 "rgb_topic:=$rgb" "rgb_compressed:=$compressed" \
      "depth_topic:=$depth" "compressed_depth_topic:=$depth_wire" "camera_info_topic:=$info" rectify_registered_rgbd:=true \
      "output_dir:=$solution/results" "$@" &
    launch_pid=$!
    launch_rc=0
    wait "$launch_pid" || launch_rc=$?
    launch_pid=""
    exit "$launch_rc"
    ;;
  record-depth)
    if [[ $# != 2 ]]; then
      echo "Usage: $0 record-depth results/exNNN_r" >&2
      exit 2
    fi
    run_dir=$(realpath -e -- "$2")
    if [[ $(dirname -- "$run_dir") != "$(realpath -e results)" ||
          ! $(basename -- "$run_dir") =~ ^ex[0-9]+_r$ || ! -d $run_dir ]]; then
      echo "Select an existing real-run directory under results/." >&2
      exit 2
    fi
    exec ros2 bag record --storage mcap --output "$run_dir/depth_bag" \
      --topics "$depth/compressedDepth"
    ;;
  status) exec timeout 20 ros2 topic echo /mission/status std_msgs/msg/String --once \
    --qos-durability transient_local --no-daemon ;;
  go) exec timeout 20 ros2 service call /mission/start std_srvs/srv/Trigger '{}' ;;
  stop) exec timeout 20 ros2 service call /mission/stop std_srvs/srv/Trigger '{}' ;;
esac
