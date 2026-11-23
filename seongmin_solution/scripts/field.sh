#!/usr/bin/env bash
# Wired TurtleBot4 workflow using the shared woo_solution camera and network setup.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
solution=$PWD
shared_field="${TB4_FIELD_HELPER:-$HOME/tb4_demo/field.sh}"
case "${1:-}" in
  net|link|cam|camstat|clean|dock|undock)
    if [[ ! -f "$shared_field" ]]; then
      echo "Install the shared field helper with ../woo_solution/install_laptop.sh first." >&2
      exit 2
    fi
    exec bash "$shared_field" "$@"
    ;;
  start|check|status|go|stop) ;;
  *)
    echo "Usage: $0 {net|link|cam|camstat|clean|dock|undock|start|check|status|go|stop}"
    exit 2
    ;;
esac

shared_install="$(cd -- "$(dirname -- "$shared_field")" && pwd)"
if [[ ! -f "$shared_install/demo/demo_env.bash" ]]; then
  echo "Install woo_solution/install_laptop.sh first." >&2
  exit 2
fi
export TB4_WIRED=1 TB4_STATIC_PEERS="${TB4_STATIC_PEERS-192.168.185.3}"
export TB4_FASTDDS_PROFILE="${TB4_FASTDDS_PROFILE-$shared_install/fastdds_wired_peers.xml}"
source "$shared_install/demo/demo_env.bash"
source ros2_ws/install/local_setup.bash

depth=/oakd/stereo/image_raw
info=/oakd/rgb/camera_info
case "${TB4_RGB_RES:-720}" in
  360) rgb=/oakd/rgb/image_raw; compressed=false; check_args=() ;;
  720|1080) rgb=/oakd/rgb/image_raw/compressed; compressed=true; check_args=(--rgb-compressed) ;;
  *) echo "TB4_RGB_RES must be 360, 720, or 1080." >&2; exit 2 ;;
esac

case "$1" in
  check)
    shift
    exec /usr/bin/python3 scripts/check_robot_ready.py --rgb "$rgb" --depth "$depth" --info "$info" \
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
    mkdir -p results
    /usr/bin/python3 "$shared_install/demo/reset_origin.py" --timeout 20 --output results/real_origin_reset.json
    shift
    exec ros2 launch osp_exploration stack.launch.py use_sim_time:=false auto_start:=false \
      dashboard:=true stamped_output:=true drive_by_search:=true revisit_weight:=1.0 \
      coverage_dispersion_weight:=0.0 "rgb_topic:=$rgb" "rgb_compressed:=$compressed" \
      "depth_topic:=$depth" "camera_info_topic:=$info" rectify_registered_rgbd:=true \
      "output_dir:=$solution/results" "$@"
    ;;
  status) exec timeout 20 ros2 topic echo /mission/status std_msgs/msg/String --once \
    --qos-durability transient_local --no-daemon ;;
  go) exec timeout 20 ros2 service call /mission/start std_srvs/srv/Trigger '{}' ;;
  stop) exec timeout 20 ros2 service call /mission/stop std_srvs/srv/Trigger '{}' ;;
esac
