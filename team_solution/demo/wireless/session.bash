#!/usr/bin/env bash
# Wireless demo session, run on the Ubuntu laptop/VM that has ROS 2 Jazzy (no Mac needed).
#   session.bash up           SSH tunnels + robot bridges + laptop bridges + static TF + dashboard (no motion)
#   session.bash check        sensor/camera/command-path check over Wi-Fi (no motion)
#   session.bash mission [options]   defaults --speed 0.25 --max-w 0.7 --scan-w 0.7 --targets 3 --time-limit 600
#                             reset odom origin on the robot at the start pose, start SLAM+Nav2+detector+explorer+RViz
#                             (demo: 3 markers). Options given are appended, so they override only what they name.
#   session.bash mission-dev [options]   same, but --targets 1 by default (practice; whole room unless --room-scope zone)
#                             explorer camera rules: field by default here, v13 in `mission`; override with --view-rules field|v13
#                             DEVELOPMENT ONLY: mission with the mirror and glass treated as walls, as the people
#                             standing there at the demo will be (11-06 map registration -> wall in the LiDAR scan)
#   session.bash camera-recover   camera back to RGB-D after a dock/undock (robot bridges restart), then re-open tunnels
#   session.bash tunnels      re-open the two SSH tunnels if they dropped (no robot-side restart)
#   session.bash gui          open the dashboard in the logged-in Ubuntu desktop
#   session.bash go | abort | estop | release
#   session.bash down         stop the mission stack, bridges and tunnels (camera stays RGB-D until reboot or camera-default)
# Robot SSH alias "tb4" (key auth) must exist in ~/.ssh/config. Cable instead of Wi-Fi: prefix TB4_WIRED=1.
set -eo pipefail
W="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEMO="$(cd -- "$W/.." && pwd)"
export TB4_DOMAIN=86 TB4_RMW=rmw_cyclonedds_cpp TB4_DISCOVERY_RANGE=SYSTEM_DEFAULT
export TB4_CYCLONEDDS_URI="file://$W/vm_cyclone.xml"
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
    "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash start"
    tunnel sensors 17447 7447      # separate TCP connections so camera frames
    tunnel camera 17448 7448       # never delay LiDAR, odometry or commands
    STAMP=$(date +%Y%m%d_%H%M%S)
    unit tb4-demo-vm-bridge /bin/bash -c "exec '$BRIDGE' -c '$W/vm_bridge_demo.json' > '$LOGS/vm_bridge_$STAMP.log' 2>&1"
    unit tb4-demo-vm-rgbd-bridge /bin/bash -c "exec '$BRIDGE' -c '$W/vm_rgbd_bridge_demo.json' > '$LOGS/vm_rgbd_bridge_$STAMP.log' 2>&1"
    unit tb4-demo-vm-tf /bin/bash -c "exec python3 '$TF_UNION' --source /tb4_wireless/tf_static_all --target /tf_static --snapshot '$LOGS/static_tf_$STAMP.json' > '$LOGS/vm_tf_$STAMP.log' 2>&1"
    unit tb4-demo-dashboard /bin/bash -c "exec python3 '$DEMO/demo_dashboard.py' > '$LOGS/dashboard_$STAMP.log' 2>&1"
    sleep 4
    "$0" status
    if gui_env; then
      systemctl --user is-active --quiet tb4-demo-browser || \
        systemd-run --user --unit=tb4-demo-browser --collect firefox --new-window http://127.0.0.1:8770/ >/dev/null
    fi
    echo "Dashboard: http://127.0.0.1:8770/ (Ubuntu browser)" ;;
  tunnels)
    tunnel sensors 17447 7447; tunnel camera 17448 7448
    for t in sensors camera; do ssh -S "$RT/$t" -O check tb4 2>/dev/null && echo "tunnel $t: up" || echo "tunnel $t: down"; done ;;
  camera-recover)
    # Recreating the camera container loads the Pi for several seconds; on 2026-11-17 both tunnels
    # (ServerAlive 2 s x 3) dropped during it, so re-open them afterwards.
    timeout 200 "${RSSH[@]}" "bash ~/tb4_demo_wireless/robot_demo.bash camera-recover" || echo "camera-recover returned $?" >&2
    "$0" tunnels ;;
  gui)
    gui_env && { systemctl --user is-active --quiet tb4-demo-browser || \
      systemd-run --user --unit=tb4-demo-browser --collect firefox --new-window http://127.0.0.1:8770/ >/dev/null; echo "browser opened"; } ;;
  check)
    python3 "$W/wireless_check.py" ;;
  mission)
    # Markers to find (user 2026-11-17): demo 3, practice (mission-dev) 1.
    TARGETS=3; [ "${TB4_DEV_GLASS_GUARD:-0}" = 1 ] && TARGETS=1
    # stepped scans: 0.9 rad turns + 0.8 s still. User options come last, so they override
    # only what they name (demo.sh takes the last value of a repeated option).
    ARGS=(--speed 0.25 --max-w 0.7 --scan-w 0.7 --targets "$TARGETS" --time-limit 600 "${@:2}")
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
    "$DEMO/demo.sh" start --no-reset --camera compressed --cmd-topic /demo/cmd_vel_remote "${ARGS[@]}" ;;
  mission-dev) TB4_DEV_GLASS_GUARD=1 exec "$0" mission "${@:2}" ;;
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
    "$0" status ;;
  *) sed -n '2,/^# Robot SSH/p' "$0"; exit 2 ;;
esac
