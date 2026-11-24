#!/usr/bin/env bash
# Robot side of the wireless demo (runs on the TurtleBot4 Pi as user ubuntu).
#   robot_demo.bash camera-rgbd | camera-default | camera-recover | camera-status
#   robot_demo.bash camera-360 | camera-720 | camera-1080 | camera-ir-off | camera-ir-on (requires external OAK-D power confirmation and explicit dot brightness)
#   robot_demo.bash start | stop | status | reset-origin | trim [--dry-run]
# start: static TF union + sensor/command bridge + camera bridge + command filter (systemd --user units)
# trim: stop bringup nodes and leftovers the demo does not use (joystick, diagnostics, ros2 daemon/CLI calls)
# Nothing here moves the robot. turtlebot4.service is left running.
set -eo pipefail
D="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OLD=/home/ubuntu/tb4_physical_nav_20261108
BRIDGE=/home/ubuntu/tb4_wireless/bin/zenoh-bridge-ros2dds
UNITS=(tb4-demo-tf tb4-demo-bridge tb4-demo-rgbd-bridge tb4-demo-cmd-filter)
CYC="source /opt/ros/jazzy/setup.bash; unset ROS_DISCOVERY_SERVER FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE ROS_LOCALHOST_ONLY ROS_STATIC_PEERS; export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$OLD/robot_cyclone.xml ROS2CLI_NO_DAEMON=1;"
DEF="source /etc/turtlebot4/setup.bash; export ROS2CLI_NO_DAEMON=1;"
SESSION="$D/sessions/$(date +%Y%m%d_%H%M%S)"

foreign_driver() {  # nav/guard nodes on domain 0 that are not ours (another laptop driving this robot, e.g. on the LAN)
  # In wireless mode our Nav2/guard run on the operator VM (domain 86) and appear here only as the zenoh bridge node,
  # so any of these on the robot's domain 0 belongs to someone else (2026-11-18: our cmd filter blocked a teammate's run).
  timeout 15 bash -c "$CYC ros2 node list 2>/dev/null" | grep -E '^/(demo_relay|demo_guard|autopilot|controller_server|bt_navigator)$' | tr '\n' ' ' || true
}
refuse_if_foreign() {
  [ "${TB4_FORCE:-0}" = 1 ] && return 0
  local f; f="$(foreign_driver)"
  if [ -n "$f" ]; then
    echo "ERROR: another operator is driving this robot (domain 0 nodes: $f)." >&2
    echo "       Starting our command filter now would block their guard. Coordinate first; TB4_FORCE=1 overrides." >&2
    who | grep -v -E '\(100\.' >&2 || true
    exit 4
  fi
}

unit() {  # name, env-prefix, command
  systemctl --user is-active --quiet "$1" && { echo "$1 already running"; return 0; }
  systemd-run --user --unit="$1" --collect --property=WorkingDirectory="$D" /bin/bash -c "$2 $3" >/dev/null
  echo "started $1"
}
camera_status() {
  timeout 15 bash -c "$DEF exec python3 \"\$1\" status" _ "$D/robot_camera.py"
}
# Bringup nodes and leftovers the demo never uses, stopped before a run to give the Pi CPU back (2026-11-20: robot load
# 5-9 during the wired 720p run and with only the wireless bridges up; teleop_twist_joy also publishes /cmd_vel, which
# preflight rejects; a ros2 daemon from CLI checks stayed alive). The next turtlebot4.service restart or reboot brings the
# bringup nodes back. Not matched: ros2 launch, the drivers, the OAK-D container, our tb4-demo units.
# Never the diagnostic aggregator: turtlebot4_diagnostics/launch/diagnostics.launch.py shuts the whole bringup down when it
# exits (2026-11-20: trim stopped it and turtlebot4.service went inactive 10 s later, twice).
# TB4_TRIM_KEEP_DIAG=1 also keeps diagnostics_updater.
TRIM_RE='__node:=(joy_linux_node|teleop_twist_joy_node)( |$)|/joy_linux/joy_linux_node( |$)|/teleop_twist_joy/teleop_node( |$)|ros2cli\.daemon|_ros2_daemon|bin/ros2 (service|topic|action|node|param|bag) '
TRIM_DIAG_RE='|/turtlebot4_diagnostics/diagnostics_updater( |$)'
trim_processes() {  # [--dry-run]
  local re="$TRIM_RE" pids=() alive=() pid args
  [ "${TB4_TRIM_KEEP_DIAG:-0}" = 1 ] || re+="$TRIM_DIAG_RE"
  while read -r pid args; do
    [[ -z $pid || $pid == "$$" ]] && continue
    pids+=("$pid"); echo "trim: ${args:0:150}"
  done < <(pgrep -u "$(id -u)" -a -f -- "$re" || true)
  if [ ${#pids[@]} = 0 ]; then echo "trim: nothing to stop"; return 0; fi
  [[ ${1:-} == --dry-run ]] && { echo "trim: dry run, ${#pids[@]} process(es) left running"; return 0; }
  kill -INT "${pids[@]}" 2>/dev/null || true
  for _ in 1 2 3 4 5 6; do
    alive=(); for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive+=("$pid"); done
    [ ${#alive[@]} = 0 ] && break; sleep 0.5
  done
  [ ${#alive[@]} -gt 0 ] && kill -TERM "${alive[@]}" 2>/dev/null || true
  echo "trim: stopped ${#pids[@]} process(es)"
}
# Serialise our camera operations and check OS processes, not only DDS discovery.
# A temporary ROS discovery failure must never be treated as a dead container.
camera_exclusive() {
  local count
  exec 8>"${XDG_RUNTIME_DIR:-/tmp}/tb4-camera-${UID}.lock"
  flock -n 8 || { echo "ERROR: another camera operation is running." >&2; return 3; }
  count="$(ps -eo args= | awk '$1 == "/opt/ros/jazzy/lib/rclcpp_components/component_container" && /__node:=oakd_container/ {n++} END {print n+0}')"
  if [[ "$count" != 1 ]]; then
    echo "ERROR: found $count OAK-D container processes; expected exactly one. Stop conflicting camera operations or recover the robot bringup while stationary." >&2
    return 3
  fi
}
# DDS split (2026-11-16): zenoh bridges and the static-TF relay use Cyclone (as on 11-11).
# The command filter and /reset_pose client use the robot's FastDDS, the same RMW as
# create3_repub: a Cyclone rclpy publisher on /cmd_vel made every new FastDDS node on
# the Pi segfault, and Cyclone->FastDDS service calls (/reset_pose) never got a reply.

case "${1:-status}" in
  speed-lease)
    # Own the override on the device, not on the far side of a wireless link.
    [[ "$3 $4" == '--create3-full-speed --accept-no-cliff-safety' ]] || exit 2
    mode=$2; node=/motion_control
    case "$mode" in
      sil) [[ ${TB4_SPEED_SIL:-} == 1 && $ROS_AUTOMATIC_DISCOVERY_RANGE == LOCALHOST ]] || exit 2
           node=/fake_tb4; lock=$TB4_DEMO_RUNS/speed.lock ;;
      wired) lock=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/tb4-speed.lock ;;
      wireless) source /etc/turtlebot4/setup.bash
                lock=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/tb4-speed.lock
                systemctl --user is-active --quiet tb4-demo-cmd-filter || exit 2 ;;
      *) exit 2 ;;
    esac
    exec 9>"$lock"; flock -n 9 || exit 3
    get_value() { timeout 8 ros2 param get --no-daemon "$node" safety_override --hide-type; }
    set_value() { timeout 8 ros2 param set --no-daemon "$node" safety_override "$1" >&2 && [[ $(get_value) == "$1" ]]; }
    old=$(get_value); case "$old" in none|backup_only|full) ;; *) exit 3 ;; esac
    filter() {
      local session; session=$(readlink -e "$D/sessions/current") || return 1
      systemctl --user stop tb4-demo-cmd-filter || return 1
      unit tb4-demo-cmd-filter "$DEF" "exec python3 '$D/robot_cmd_filter.py' '$session/cmd_filter.jsonl' $*" >&2 || return 1
      sleep 1; systemctl --user is-active --quiet tb4-demo-cmd-filter
    }
    restore() {
      trap - EXIT; trap '' HUP INT TERM
      for _ in 1 2 3; do set_value "$old" && break; done
      [[ $(get_value) == "$old" ]] || { echo 'ERROR: override restoration unconfirmed' >&2; exit 4; }
      if [[ $mode == wireless ]]; then filter || exit 5; fi
      printf 'RESTORED %s\n' "$old"
    }
    trap restore EXIT; trap 'exit 1' HUP INT TERM
    if [[ $mode == wireless ]]; then filter "$3" "$4"; fi
    set_value full
    printf 'READY %s\n' "$old"
    while IFS= read -rt 2 pulse && [[ $pulse == keep ]]; do :; done ;;
  camera-rgbd)    refuse_if_foreign; camera_exclusive; TB4_RGB_RES="${TB4_RGB_RES-360}" bash -c "$DEF python3 $D/robot_camera.py rgbd" ;;
  camera-default) refuse_if_foreign; camera_exclusive; bash -c "$DEF python3 $D/robot_camera.py default" ;;
  camera-status) camera_status ;;
  camera-recover|camera-360|camera-720|camera-1080|camera-ir-off|camera-ir-on)
    refuse_if_foreign
    args=(rgbd --keep-current-ir)
    ir_dot=${TB4_IR_DOT-0}
    case "$1" in
      camera-360) args+=(--rgb-res 360) ;;
      camera-1080) args+=(--rgb-res 1080) ;;
      camera-720) args+=(--rgb-res 720) ;;
      camera-recover)
        if [[ ${TB4_RGB_RES-360} != 1080 && ${TB4_RGB_RES-360} != 720 && ${TB4_RGB_RES-360} != 360 ]]; then
          echo "ERROR: TB4_RGB_RES must be 360, 720 or 1080." >&2; exit 2
        fi ;;
      camera-ir-off) args=(rgbd --rgb-res current --ir-dot 0) ;;
      camera-ir-on)
        if [[ $ir_dot =~ ^0+$ ]]; then
          echo "ERROR: camera-ir-on requires an explicit positive TB4_IR_DOT (2–1200 mA)." >&2
          exit 2
        fi
        args=(rgbd --rgb-res current --ir-dot "$ir_dot") ;;
    esac
    if [[ $1 != camera-ir-off ]]; then
      if [[ ! $ir_dot =~ ^0*([0-9]{1,3}|1[01][0-9]{2}|1200)$ ]]; then
        echo "ERROR: TB4_IR_DOT must be an integer from 0 to 1200 mA." >&2; exit 2
      fi
      if [[ $ir_dot =~ ^0*1$ ]]; then
        echo "ERROR: DepthAI ROS 2.13 treats brightness 1 as full intensity. Use 0 or 2–1200 mA." >&2
        exit 2
      fi
      if [[ ! $ir_dot =~ ^0+$ && ${TB4_IR_EXTERNAL_POWER:-0} != 1 ]]; then
        echo "ERROR: IR 점 투사기 USB 과전류 위험 / IR dot projector caused USB over-current. Confirm external OAK-D power with TB4_IR_EXTERNAL_POWER=1 and specify TB4_IR_DOT or --ir-dot." >&2
        exit 2
      fi
    fi
    # Check process ownership before stopping any bridges. A missing DDS node can
    # also mean a crashed discovery client, so never create a second container.
    camera_exclusive
    UP=0; systemctl --user is-active --quiet tb4-demo-bridge && UP=1
    [ "$UP" = 1 ] && bash "$D/robot_demo.bash" stop
    sleep 1
    RC=0
    if ! bash -c "$DEF timeout 12 ros2 node list" 2>/dev/null | grep -qx /oakd_container; then
      echo "ERROR: the single OAK-D container is not discoverable; no camera was changed." >&2
      RC=3
    fi
    if [ "$RC" = 0 ]; then
      bash -c "$DEF exec python3 \"\$@\"" _ "$D/robot_camera.py" "${args[@]}" || RC=$?
    fi
    [ "$UP" = 1 ] && bash "$D/robot_demo.bash" start
    exit $RC ;;
  start)
    refuse_if_foreign
    systemctl --user is-active --quiet tb4-monitor-bridge && { echo "ERROR: view-only monitor is running (session.bash monitor-down first)" >&2; exit 3; }
    # A second `start` (session.bash up run again) must not point `current` at a new, empty session
    # while the running filter still logs to the old one (2026-11-18: check read no command counters).
    if systemctl --user is-active --quiet tb4-demo-cmd-filter && [ -e "$D/sessions/current/cmd_filter.jsonl" ]; then
      SESSION="$(readlink -f "$D/sessions/current")"
    else
      mkdir -p "$SESSION"; ln -sfn "$SESSION" "$D/sessions/current"
    fi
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
  monitor-start)
    # View-only export for watching a run driven from another laptop (2026-11-18, teammate on the wired LAN):
    # topics leave the robot only; no subscriber from the laptop side, no /cmd_vel publisher, no camera change.
    for u in tb4-demo-bridge tb4-demo-cmd-filter; do
      systemctl --user is-active --quiet "$u" && { echo "ERROR: $u is running (session.bash down first)" >&2; exit 3; }
    done
    M="$D/sessions/monitor_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$M"
    # usb0 only (robot_cyclone.xml) advertises 192.168.186.3, which a laptop on the wired LAN cannot reach:
    # its /map, /mission/status, /demo/guard_state were discovered but never delivered. Add eth0 here.
    unit tb4-monitor-bridge "$CYC export CYCLONEDDS_URI=file://$D/robot_monitor_cyclone.xml;" "exec $BRIDGE -c $D/robot_monitor_bridge.json > $M/bridge.log 2>&1" ;;
  monitor-stop)
    systemctl --user stop tb4-monitor-bridge 2>/dev/null && echo "stopped tb4-monitor-bridge" || true ;;
  stop)
    for u in "${UNITS[@]}"; do systemctl --user stop "$u" 2>/dev/null && echo "stopped $u" || true; done ;;
  status)
    for u in "${UNITS[@]}"; do printf '%-22s %s\n' "$u" "$(systemctl --user is-active "$u" 2>/dev/null || true)"; done
    camera_status 2>/dev/null || echo "camera status: no answer (new FastDDS node may crash next to the bridges; retry)"
    tail -n 1 "$D/sessions/current/cmd_filter.jsonl" 2>/dev/null || true ;;
  reset-origin)
    bash -c "$DEF python3 $D/reset_origin.py --timeout 20 --output $D/sessions/current/origin_reset.json" ;;
  trim)
    refuse_if_foreign  # another operator's run may rely on the joystick
    trim_processes "${2:-}" ;;
  *) sed -n '2,8p' "$D/robot_demo.bash"; exit 2 ;;
esac
