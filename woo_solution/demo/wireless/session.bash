#!/usr/bin/env bash
# Wireless demo session, run on the Ubuntu laptop/VM that has ROS 2 Jazzy (no Mac needed).
#   session.bash up           SSH tunnels + robot bridges + laptop bridges + static TF + dashboard (no motion)
#   session.bash check        sensor/camera/command-path check over Wi-Fi (no motion)
#   session.bash mission [options]   alias of mission-improved (shared profile, no glass protection)
#                             prepares SLAM+Nav2+detector+explorer+RViz; a separate go starts motion.
#   session.bash mission-improved | mission-improved-dev [options]  same improved profile; dev adds glass protection
#                             both first stop leftovers (demo/cleanup.bash, robot_demo.bash trim); TB4_NO_CLEANUP=1 skips
#   session.bash mission-dev [options]   alias of mission-improved-dev (the shared profile with glass protection)
#                             DEVELOPMENT ONLY: mission with the mirror and glass treated as walls, as the people
#                             standing there at the demo will be (11-06 map registration -> wall in the LiDAR scan)
#   session.bash camera-360 | camera-720   switch RGB-D profile while stopped
#   session.bash camera-ir-off | camera-ir-on   reload the current RGB-D resolution (on: explicit TB4_IR_DOT and TB4_IR_EXTERNAL_POWER=1)
#   session.bash cam-check [seconds=30] [--ir-dot MA] | cam-check --compare A.json B.json
#   session.bash camera-recover   reload RGB-D in the single existing OAK-D container, then re-open tunnels
#                                TB4_RGB_RES and TB4_IR_DOT select the recovery settings
#   session.bash tunnels      re-open the two SSH tunnels if they dropped (no robot-side restart)
#   session.bash gui          open the dashboard in the logged-in Ubuntu desktop
#   session.bash install-robot   copy the robot-side files to ~/tb4_demo_wireless on the robot and verify sha256
#                             (run after every update of wireless/robot_*; refuses while the robot session is up)
#   session.bash monitor      VIEW ONLY: dashboard for a run driven from another laptop (robot exports topics only;
#                             buttons here reach nothing). Stop with `session.bash monitor-down`. Not together with `up`.
#   session.bash go | abort | estop | release
#   session.bash down         stop the mission stack, bridges and tunnels (camera stays RGB-D until reboot or camera-default)
# Robot SSH alias "tb4" (key auth) must exist in ~/.ssh/config. Cable instead of Wi-Fi: prefix TB4_WIRED=1.
set -eo pipefail
W="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Re-invoke through bash with an absolute path: `cd wireless; bash session.bash up` gives $0 = "session.bash",
# which is not on PATH (2026-11-18: `up` stopped before status, `mission-dev` could not start `mission`).
SELF=(bash "$W/$(basename -- "${BASH_SOURCE[0]}")")
DEMO="$(cd -- "$W/.." && pwd)"
export TB4_DOMAIN=86 TB4_RMW=rmw_cyclonedds_cpp TB4_DISCOVERY_RANGE=SYSTEM_DEFAULT
export TB4_CYCLONEDDS_URI="file://$W/vm_cyclone.xml"
if [[ ${1:-} == cam-check && ${TB4_CAM_SIL:-0} == 1 ]]; then
  export TB4_DOMAIN="${TB4_CAM_SIL_DOMAIN:-42}" TB4_DISCOVERY_RANGE=LOCALHOST
  [[ $TB4_DOMAIN == 42 || $TB4_DOMAIN == 43 || $TB4_DOMAIN == 44 ]] || { echo 'cam-check SIL requires domain 42 or 43' >&2; exit 2; }
fi
if [[ ${1:-} == wired-check ]]; then
  [[ ${TB4_WIRED:-0} == 1 ]] || { echo 'usage: TB4_WIRED=1 session.bash wired-check [seconds|--long] [--dry-run] [--raw-360]' >&2; exit 2; }
  export TB4_DOMAIN=0 TB4_RMW=rmw_fastrtps_cpp TB4_DISCOVERY_RANGE=SUBNET
  unset CYCLONEDDS_URI TB4_CYCLONEDDS_URI
  # macOS: UDP only and a 4 MiB receive buffer, the profile field.sh runs the mission with.
  [ "$(uname -s)" = Darwin ] && export TB4_FASTDDS_PROFILE="${TB4_FASTDDS_PROFILE-$HOME/tb4_demo/macos/fastdds_wired.xml}"
  source "$DEMO/demo_env.bash"
  export ROS_STATIC_PEERS=192.168.185.3
  exec python3 "$W/wired_check.py" "${@:2}"
fi
source "$DEMO/demo_env.bash"
BRIDGE="${TB4_ZENOH_BRIDGE:-$(command -v zenoh-bridge-ros2dds || echo "$HOME/turtlebot4_physical/wireless/bin/zenoh-bridge-ros2dds")}"
TF_UNION="${TB4_TF_UNION:-$HOME/tb4_physical_nav_notebook/static_tf_union.py}"
RT="${XDG_RUNTIME_DIR:-/tmp}/tb4-demo"; mkdir -p -m 700 "$RT"
LOGS="$HOME/tb4_demo/wireless_logs"; mkdir -p "$LOGS"
UNITS=(tb4-demo-vm-bridge tb4-demo-vm-rgbd-bridge tb4-demo-vm-tf tb4-demo-dashboard)
SSH_OPTS=(-o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=2 -o ServerAliveCountMax=3)
# Robot address: SSH alias "tb4" (Tailscale) by default. TB4_WIRED=1 (course LAN cable, robot
# 192.168.185.3) or TB4_ROBOT_ADDR=IP reaches the same alias (key, pinned host key) at another
# address; tunnels, bridges and commands are unchanged (2026-11-17: campus Wi-Fi relayed Tailscale).
[ "${TB4_WIRED:-0}" = 1 ] && : "${TB4_ROBOT_ADDR:=192.168.185.3}"
HOSTOPT=(); [ -n "${TB4_ROBOT_ADDR:-}" ] && HOSTOPT=(-o "HostName=$TB4_ROBOT_ADDR")
RSSH=(ssh -o BatchMode=yes "${HOSTOPT[@]}" tb4)
gui_env() {  # import the logged-in GNOME session's display (X11 or Wayland+Xwayland)
  local line
  while IFS= read -r line; do
    case "$line" in DISPLAY=*|WAYLAND_DISPLAY=*|XAUTHORITY=*|XDG_SESSION_TYPE=*) export "$line" ;; esac
  done < <(systemctl --user show-environment 2>/dev/null)
  export QT_QPA_PLATFORM=xcb   # RViz needs GLX (Xwayland on Wayland sessions)
  if [ -z "${DISPLAY:-}" ]; then
    echo "Ubuntu 데스크톱에 로그인되어 있지 않아 RViz/대시보드 창을 띄울 수 없습니다. Parallels 창에서 ros 계정으로 로그인하세요." >&2
    return 1
  fi
}
ENV_SET=(--setenv=ROS_DOMAIN_ID="$ROS_DOMAIN_ID" --setenv=RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION"
         --setenv=CYCLONEDDS_URI="$CYCLONEDDS_URI" --setenv=ROS_AUTOMATIC_DISCOVERY_RANGE="$ROS_AUTOMATIC_DISCOVERY_RANGE"
         --setenv=PYTHONPATH="$PYTHONPATH" --setenv=LD_LIBRARY_PATH="$LD_LIBRARY_PATH" --setenv=AMENT_PREFIX_PATH="$AMENT_PREFIX_PATH"
         --setenv=PATH="$PATH")

tunnel() {  # name local_port remote_port
  local sock="$RT/$1"
  ssh -S "$sock" -O check tb4 2>/dev/null && return 0
  rm -f "$sock"   # socket of a master that died (2026-11-17: ServerAlive timeout during camera recovery)
  ssh -S "$sock" -M -fNT "${SSH_OPTS[@]}" "${HOSTOPT[@]}" -L "127.0.0.1:$2:127.0.0.1:$3" tb4
}
unit() {  # name command...
  local name="$1"; shift
  systemctl --user is-active --quiet "$name" && return 0
  systemd-run --user --unit="$name" --collect "${ENV_SET[@]}" "$@" >/dev/null
}

case "${1:-help}" in
  up)
    systemctl --user is-active --quiet tb4-monitor-dashboard && { echo "view-only monitor is running: session.bash monitor-down first" >&2; exit 3; }
    "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash start"
    tunnel sensors 17447 7447      # separate TCP connections so camera frames
    tunnel camera 17448 7448       # never delay LiDAR, odometry or commands
    STAMP=$(date +%Y%m%d_%H%M%S)
    unit tb4-demo-vm-bridge /bin/bash -c "exec '$BRIDGE' -c '$W/vm_bridge_demo.json' > '$LOGS/vm_bridge_$STAMP.log' 2>&1"
    unit tb4-demo-vm-rgbd-bridge /bin/bash -c "exec '$BRIDGE' -c '$W/vm_rgbd_bridge_demo.json' > '$LOGS/vm_rgbd_bridge_$STAMP.log' 2>&1"
    unit tb4-demo-vm-tf /bin/bash -c "exec python3 '$TF_UNION' --source /tb4_wireless/tf_static_all --target /tf_static --snapshot '$LOGS/static_tf_$STAMP.json' > '$LOGS/vm_tf_$STAMP.log' 2>&1"
    unit tb4-demo-dashboard /bin/bash -c "exec python3 '$DEMO/demo_dashboard.py' > '$LOGS/dashboard_$STAMP.log' 2>&1"
    sleep 4
    "${SELF[@]}" status
    if gui_env; then
      systemctl --user is-active --quiet tb4-demo-browser || \
        systemd-run --user --unit=tb4-demo-browser --collect firefox --new-window http://127.0.0.1:8770/ >/dev/null
    fi
    echo "Dashboard: http://127.0.0.1:8770/ (Ubuntu browser)" ;;
  monitor)
    systemctl --user is-active --quiet tb4-demo-dashboard && { echo "session is up: session.bash down first" >&2; exit 3; }
    "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash monitor-start"
    tunnel sensors 17447 7447
    STAMP=$(date +%Y%m%d_%H%M%S); EMPTY="$LOGS/monitor_run_$STAMP"; mkdir -p "$EMPTY"   # no stale marker table
    unit tb4-monitor-vm-bridge /bin/bash -c "exec '$BRIDGE' -c '$W/vm_monitor_bridge.json' > '$LOGS/vm_monitor_bridge_$STAMP.log' 2>&1"
    unit tb4-monitor-dashboard /bin/bash -c "exec python3 '$DEMO/demo_dashboard.py' --run-link '$EMPTY' > '$LOGS/monitor_dashboard_$STAMP.log' 2>&1"
    sleep 3
    for u in tb4-monitor-vm-bridge tb4-monitor-dashboard; do printf '%-24s %s\n' "$u" "$(systemctl --user is-active "$u" || true)"; done
    if gui_env; then
      systemctl --user is-active --quiet tb4-demo-browser || \
        systemd-run --user --unit=tb4-demo-browser --collect firefox --new-window http://127.0.0.1:8770/ >/dev/null
    fi
    echo "Dashboard (view only): http://127.0.0.1:8770/" ;;
  monitor-down)
    systemctl --user stop tb4-monitor-dashboard tb4-monitor-vm-bridge 2>/dev/null || true
    ssh -S "$RT/sensors" -O exit tb4 2>/dev/null || true
    "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash monitor-stop" || true ;;
  install-robot)
    # The robot runs its own copies in ~/tb4_demo_wireless (2026-11-18: oakd_mission_rgbd.yaml existed only there).
    RFILES=(robot_demo.bash robot_cmd_filter.py robot_camera.py oakd_mission_rgbd.yaml robot_bridge_demo.json
            robot_rgbd_bridge_demo.json robot_monitor_bridge.json robot_monitor_cyclone.xml
            oakd_mission_rgbd_720p.yaml oakd_mission_rgbd_1080p.yaml)
    if "${RSSH[@]}" "systemctl --user is-active --quiet tb4-demo-cmd-filter || systemctl --user is-active --quiet tb4-monitor-bridge"; then
      echo "robot session or monitor is running: session.bash down / monitor-down first" >&2; exit 3
    fi
    # macOS tar adds extended-attribute headers that GNU tar on the robot reports for every file.
    TAR=(tar); [ "$(uname -s)" = Darwin ] && TAR=(env COPYFILE_DISABLE=1 tar --no-xattrs)
    "${TAR[@]}" -C "$W" -cf - "${RFILES[@]}" | "${RSSH[@]}" "mkdir -p ~/tb4_demo_wireless && tar -C ~/tb4_demo_wireless -xf -"
    want="$(cd "$W" && sha256sum "${RFILES[@]}")"
    got="$("${RSSH[@]}" "cd ~/tb4_demo_wireless && sha256sum ${RFILES[*]}")"
    if [ "$want" = "$got" ]; then echo "robot files: ${#RFILES[@]} identical"; else
      echo "ERROR: robot copies differ" >&2; diff <(echo "$want") <(echo "$got") >&2; exit 5; fi ;;
  tunnels)
    tunnel sensors 17447 7447; tunnel camera 17448 7448
    for t in sensors camera; do ssh -S "$RT/$t" -O check tb4 2>/dev/null && echo "tunnel $t: up" || echo "tunnel $t: down"; done ;;
  camera-recover|camera-360|camera-720|camera-1080|camera-ir-off|camera-ir-on)
    # Recreating the camera container loads the Pi for several seconds; on 2026-11-17 both tunnels
    # (ServerAlive 2 s x 3) dropped during it, so re-open them afterwards.
    prefix=""
    if [[ $1 == camera-recover && -n ${TB4_RGB_RES+set} ]]; then
      [[ $TB4_RGB_RES == 360 || $TB4_RGB_RES == 720 || $TB4_RGB_RES == 1080 ]] || exit 2
      prefix="TB4_RGB_RES=$TB4_RGB_RES "
    fi
    if [[ -n ${TB4_IR_DOT+set} ]]; then
      printf -v assignment 'TB4_IR_DOT=%q ' "$TB4_IR_DOT"
      prefix+="$assignment"
    fi
    for var in TB4_IR_EXTERNAL_POWER TB4_RGB_JPEG_QUALITY; do
      if [[ -n ${!var:-} ]]; then printf -v assignment '%s=%q ' "$var" "${!var}"; prefix+="$assignment"; fi
    done
    timeout 200 "${RSSH[@]}" "${prefix}bash ~/tb4_demo_wireless/robot_demo.bash $1"
    "${SELF[@]}" tunnels ;;
  gui)
    gui_env && { systemctl --user is-active --quiet tb4-demo-browser || \
      systemd-run --user --unit=tb4-demo-browser --collect firefox --new-window http://127.0.0.1:8770/ >/dev/null; echo "browser opened"; } ;;
  cam-check)
    shift; export TB4_ROBOT_ADDR
    skip_ir_readback=${TB4_CAM_SIL:-0}
    for arg in "$@"; do
      case "$arg" in -h|--help|--compare|--compare=*|--ir-dot|--ir-dot=*) skip_ir_readback=1 ;; esac
    done
    ir_line=$'(^|\n)IR dot: ([0-9]{1,4}) mA($|\n)'
    if [[ $skip_ir_readback != 1 ]] &&
        status="$(timeout 20 "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash camera-status" 2>/dev/null)" &&
        [[ $status =~ $ir_line ]]; then
      set -- --ir-dot "${BASH_REMATCH[2]}" "$@"
    fi
    exec python3 "$W/camera_check.py" "$@" ;;
  check)
    python3 "$W/wireless_check.py" ;;
  mission) exec "${SELF[@]}" mission-improved "${@:2}" ;;
  mission-internal)
    # Internal launcher; shared profile options supplied by the improved presets override these defaults.
    TARGETS=3; [ "${TB4_DEV_GLASS_GUARD:-0}" = 1 ] && TARGETS=1
    # stepped scans: 0.9 rad turns + 0.8 s still. User options come last, so they override
    # only what they name (demo.sh takes the last value of a repeated option).
    ARGS=(--speed 0.30 --max-w 0.7 --scan-w 0.7 --targets "$TARGETS" --time-limit 600 "${@:2}")
    if gui_env; then export TB4_RVIZ_SOFTWARE=1; else ARGS+=(--no-rviz); fi
    [ "${TB4_DEV_GLASS_GUARD:-0}" = 1 ] && ARGS+=(--dev-glass-guard)
    if [ "${TB4_SKIP_RESET:-0}" != 1 ]; then
      echo "Resetting odom origin on the robot (robot must stand still at the start pose)..."
      # New FastDDS nodes on the Pi occasionally crash at start-up next to the zenoh bridges; retry.
      for attempt in 1 2 3; do
        "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash reset-origin" && break
        [ "$attempt" = 3 ] && { echo "origin reset failed 3 times" >&2; exit 2; }
        sleep 2
      done
    fi
    export TB4_WIRELESS_SPEED=1 TB4_ROBOT_ADDR
    "$DEMO/demo.sh" start --no-reset --camera compressed --cmd-topic /demo/cmd_vel_remote "${ARGS[@]}" ;;
  mission-improved|mission-improved-dev)
    mode=$1; shift
    export TB4_RESEARCH_PROFILE="${TB4_RESEARCH_PROFILE-R720ShortLocalNearPublishedGuard}"
    export TB4_RGB_RES="${TB4_RGB_RES:-720}"
    source "$DEMO/improved_profile.bash"
    if [ "${TB4_NO_CLEANUP:-0}" != 1 ]; then  # leftovers on this VM, unused joystick/diagnostics nodes on the robot
      bash "$DEMO/cleanup.bash"
      rc=0; timeout 40 "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash trim" || rc=$?
      [ "$rc" = 4 ] && exit 4
      [ "$rc" = 0 ] || echo "WARNING: robot trim failed (rc=$rc); continuing without it." >&2
    fi
    echo "Checking live RGB-D transport for 15 seconds before preparation..."
    "${SELF[@]}" cam-check 15 || { echo "ERROR: camera transport check failed; mission was not prepared." >&2; exit 3; }
    if [[ $mode == mission-improved-dev ]]; then
      export TB4_DEV_GLASS_GUARD=1
    else
      unset TB4_DEV_GLASS_GUARD
    fi
    exec "${SELF[@]}" mission-internal "${TB4_IMPROVED_RUN[@]}" "$@" ;;
  mission-dev) exec "${SELF[@]}" mission-improved-dev "${@:2}" ;;
  go)      "$DEMO/demo.sh" go ;;
  abort)   "$DEMO/demo.sh" abort ;;
  estop)   ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool "{data: true}" ;;
  release) ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool "{data: false}" ;;
  status)
    for u in "${UNITS[@]}"; do printf '%-26s %s\n' "$u" "$(systemctl --user is-active "$u" 2>/dev/null || true)"; done
    for t in sensors camera; do ssh -S "$RT/$t" -O check tb4 2>/dev/null && echo "tunnel $t: up" || echo "tunnel $t: down"; done
    echo "robot address: ${TB4_ROBOT_ADDR:-tb4 alias (Tailscale)}"
    timeout 30 "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash status" 2>/dev/null || echo "robot: unreachable or status timed out" ;;
  down)
    "$DEMO/demo.sh" stop 2>/dev/null || true
    for u in "${UNITS[@]}"; do systemctl --user stop "$u" 2>/dev/null || true; done
    "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash stop" || true
    for t in sensors camera; do ssh -S "$RT/$t" -O exit tb4 2>/dev/null || true; done
    "${SELF[@]}" status ;;
  *) sed -n '2,/^# Robot SSH/p' "${SELF[1]}"; exit 2 ;;
esac
