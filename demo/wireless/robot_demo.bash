#!/usr/bin/env bash
# Robot side of the wireless demo (runs on the TurtleBot4 Pi as user ubuntu).
#   robot_demo.bash camera-rgbd | camera-default | camera-recover | start | stop | status | reset-origin
# start: static TF union + sensor/command bridge + camera bridge + command filter (systemd --user units)
# Nothing here moves the robot. turtlebot4.service is left running.
set -eo pipefail
D="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OLD=/home/ubuntu/tb4_physical_nav_20261108
BRIDGE=/home/ubuntu/tb4_wireless/bin/zenoh-bridge-ros2dds
UNITS=(tb4-demo-tf tb4-demo-bridge tb4-demo-rgbd-bridge tb4-demo-cmd-filter)
CYC="source /opt/ros/jazzy/setup.bash; unset ROS_DISCOVERY_SERVER FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_LOCALHOST_ONLY ROS_STATIC_PEERS; export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$OLD/robot_cyclone.xml ROS2CLI_NO_DAEMON=1;"
DEF="source /etc/turtlebot4/setup.bash; export ROS2CLI_NO_DAEMON=1;"
SESSION="$D/sessions/$(date +%Y%m%d_%H%M%S)"

unit() {  # name, env-prefix, command
  systemctl --user is-active --quiet "$1" && { echo "$1 already running"; return 0; }
  systemd-run --user --unit="$1" --collect --property=WorkingDirectory="$D" /bin/bash -c "$2 $3" >/dev/null
  echo "started $1"
}
# DDS split (2026-11-16): zenoh bridges and the static-TF relay use Cyclone (as on 11-11).
# The command filter and /reset_pose client use the robot's FastDDS, the same RMW as
# create3_repub: a Cyclone rclpy publisher on /cmd_vel made every new FastDDS node on
# the Pi segfault, and Cyclone->FastDDS service calls (/reset_pose) never got a reply.

case "${1:-status}" in
  camera-rgbd)    bash -c "$DEF python3 $D/robot_camera.py rgbd" ;;
  camera-default) bash -c "$DEF python3 $D/robot_camera.py default" ;;
  camera-recover)
    # 2026-11-16: after a dock/undock cycle turtlebot4_node's power saver restarted the
    # RGB-D pipeline and /oakd_container died with SIGSEGV (new FastDDS participants on the
    # Pi crash while the Cyclone bridges run). Stop our units, recreate the container if it
    # is gone (user unit, same name and FastDDS env as turtlebot4.service), load RGB-D, restart.
    UP=0; systemctl --user is-active --quiet tb4-demo-bridge && UP=1
    [ "$UP" = 1 ] && "$0" stop
    sleep 1
    if ! bash -c "$DEF timeout 12 ros2 node list" 2>/dev/null | grep -qx /oakd_container; then
      systemctl --user reset-failed tb4-demo-oakd 2>/dev/null || true
      mkdir -p "$D/sessions"
      unit tb4-demo-oakd "$DEF" "exec ros2 run rclcpp_components component_container --ros-args -r __node:=oakd_container > $D/sessions/oakd_container.log 2>&1"
      sleep 5
    fi
    RC=0; bash -c "$DEF python3 $D/robot_camera.py rgbd" || RC=$?
    [ "$UP" = 1 ] && "$0" start
    exit $RC ;;
  start)
    mkdir -p "$SESSION"; ln -sfn "$SESSION" "$D/sessions/current"
    # FastDDS nodes created while the Cyclone bridges run sometimes segfault at start-up
    # (2026-11-16: the filter died silently twice). Start the filter first, verify, retry.
    for attempt in 1 2 3; do
      systemctl --user reset-failed tb4-demo-cmd-filter 2>/dev/null || true
      unit tb4-demo-cmd-filter "$DEF" "exec python3 $D/robot_cmd_filter.py $SESSION/cmd_filter.jsonl > $SESSION/cmd_filter.log 2>&1"
      sleep 3
      systemctl --user is-active --quiet tb4-demo-cmd-filter && break
      echo "cmd filter died at start-up (attempt $attempt)"
    done
    unit tb4-demo-tf "$CYC" "exec python3 $OLD/static_tf_union.py --source /tf_static --target /tb4_wireless/tf_static_all --snapshot $SESSION/static_tf.json > $SESSION/tf.log 2>&1"
    unit tb4-demo-bridge "$CYC" "exec $BRIDGE -c $D/robot_bridge_demo.json > $SESSION/bridge.log 2>&1"
    unit tb4-demo-rgbd-bridge "$CYC" "exec $BRIDGE -c $D/robot_rgbd_bridge_demo.json > $SESSION/rgbd_bridge.log 2>&1"
    sleep 3
    systemctl --user is-active --quiet tb4-demo-cmd-filter || { echo "ERROR: cmd filter not running" >&2; exit 3; } ;;
  stop)
    for u in "${UNITS[@]}"; do systemctl --user stop "$u" 2>/dev/null && echo "stopped $u" || true; done ;;
  status)
    for u in "${UNITS[@]}"; do printf '%-22s %s\n' "$u" "$(systemctl --user is-active "$u" 2>/dev/null || true)"; done
    timeout 15 bash -c "$DEF python3 $D/robot_camera.py status" 2>/dev/null || echo "camera status: no answer (new FastDDS node may crash next to the bridges; retry)"
    tail -n 1 "$D/sessions/current/cmd_filter.jsonl" 2>/dev/null || true ;;
  reset-origin)
    bash -c "$DEF python3 $D/reset_origin.py --timeout 20 --output $D/sessions/current/origin_reset.json" ;;
  *) sed -n '2,5p' "$0"; exit 2 ;;
esac
