#!/bin/bash
# TurtleBot4 field helper on the operator VM (cable to the robot, laptop rides on the robot). Applied 2026-11-20.
#   bash ~/tb4_demo/field.sh net | link | topics | dock | undock | cam | camstat | check [seconds=300] | pre
#                            clean [--dry-run] | start | start-demo | go | status | abort | stop | estop | release | console | net-off
# Camera: 640x360 raw RGB-D by default (720p MJPEG overloaded the robot while driving on 2026-11-20); TB4_RGB_RES=720 opts back in.
# Order for a run: net -> link -> topics -> cam -> check -> pre -> start (practice) or start-demo -> go -> stop.
# start/start-demo first run `clean`: leftover ROS CLI calls, ros2 daemons, check tools and RViz on this VM
# (demo/cleanup.bash) and the unused joystick/diagnostics bringup nodes on the robot (robot_demo.bash trim).
# TB4_NO_CLEANUP=1 skips it.
#   start      = studio practice: the shared improved profile plus glass/mirror protection.
#   start-demo = the same improved profile without glass/mirror protection.
# Only `undock` and `go` move the robot. `check` must print PASS before any driving. start/start-demo run the read-only
# preflight first and refuse on NOT READY. Glass mode blocks motion until the virtual wall is active.
# Early end with results: abort, then stop. Emergency stop: `console` (k or Space) in a second terminal, or estop.
set -eo pipefail
cd ~/tb4_demo/demo
# demo_env.bash turns these into ROS_STATIC_PEERS and FASTRTPS_DEFAULT_PROFILES_FILE (robot nodes started before the cable
# was plugged in answer only on unicast; the VM route 192.168.186.3 via 192.168.185.3 lives in the tb4-wired profile).
export TB4_WIRED=1 TB4_STATIC_PEERS="${TB4_STATIC_PEERS-192.168.185.3}" TB4_FASTDDS_PROFILE="${TB4_FASTDDS_PROFILE-$HOME/tb4_demo/fastdds_wired_peers.xml}"
source ./improved_profile.bash
pre_clean() {  # [--dry-run]; a refusal on the robot (another operator driving, rc 4) stops the start
  [ "${TB4_NO_CLEANUP:-0}" = 1 ] && { echo "정리 생략(TB4_NO_CLEANUP=1)"; return 0; }
  [[ -z ${1:-} || $1 == --dry-run ]] || { echo "usage: field.sh clean [--dry-run]" >&2; exit 2; }
  bash ./cleanup.bash "$@"
  local rc=0
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 "bash ~/tb4_demo_wireless/robot_demo.bash trim $*" || rc=$?
  [ "$rc" = 4 ] && { echo "다른 사용자가 로봇을 쓰고 있어 시작하지 않았습니다." >&2; exit 4; }
  [ "$rc" = 0 ] || echo "로봇 쪽 정리 실패(rc=$rc). 정리 없이 계속합니다." >&2
}
gate() {  # demo.sh start does not run preflight by itself; refuse to start on NOT READY (TB4_SKIP_PRE=1 skips)
  [ "${TB4_SKIP_PRE:-0}" = 1 ] && return 0
  echo "출발 전 점검(읽기 전용, 약 10초)..."
  if ! ./demo.sh preflight | tail -2; then echo "출발 전 점검 실패: NOT READY 항목을 해결한 뒤 다시 실행하세요. 스택을 시작하지 않았습니다." >&2; exit 2; fi
}
case "${1:-help}" in
  net)    nmcli -t -f NAME con show --active | grep -qx tb4-wired || nmcli con up tb4-wired
          ip -br addr show enp0s5; ip -4 route show dev enp0s5 ;;
  net-off) nmcli con up netplan-enp0s5 ;;   # back to DHCP (Parallels Shared network)
  link)   ip -br addr show enp0s5; ip -4 route show dev enp0s5; ping -c 3 -W 1 192.168.185.3 | tail -2
          ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 'hostname; uptime | sed "s/.*up/up/"' ;;
  topics) source ./demo_env.bash; echo "domain=$ROS_DOMAIN_ID rmw=$RMW_IMPLEMENTATION range=$ROS_AUTOMATIC_DISCOVERY_RANGE peers=${ROS_STATIC_PEERS:-none}"
          timeout 25 ros2 topic list --no-daemon --spin-time 8 | grep -E "^/(scan|odom|cmd_vel|battery_state|dock_status|tf|oakd/rgb/image_raw/compressed|oakd/rgb/preview/image_raw|oakd/stereo/image_raw|oakd/rgb/camera_info|hazard_detection|wheel_status)$" | tr "\n" " "; echo
          echo "nodes: $(timeout 25 ros2 node list --no-daemon --spin-time 8 | tr '\n' ' ')" ;;
  dock)   source ./demo_env.bash; timeout 15 ros2 topic echo --once --no-daemon /dock_status | grep -E "dock_visible|is_docked"
          timeout 15 ros2 topic echo --once --no-daemon /battery_state | grep -E "^percentage|^current" ;;
  undock) source ./demo_env.bash; echo "UNDOCK: the robot backs off the dock and turns around by itself"
          timeout 60 ros2 action send_goal /undock irobot_create_msgs/action/Undock "{}" | tail -6 ;;
  cam)    res="${TB4_RGB_RES:-360}"; case "$res" in 360|720|1080) ;; *) echo "TB4_RGB_RES must be 360, 720 or 1080" >&2; exit 2 ;; esac
          timeout 200 ssh -o BatchMode=yes -o HostName=192.168.185.3 tb4 "bash ~/tb4_demo_wireless/robot_demo.bash camera-$res; bash ~/tb4_demo_wireless/robot_demo.bash camera-status" ;;
  camstat) ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 'bash ~/tb4_demo_wireless/robot_demo.bash camera-status; vcgencmd get_throttled; journalctl -k -b --no-pager | grep -c -i over-current' ;;
  check)  if [ "${TB4_RGB_RES:-360}" = 360 ]; then bash wireless/session.bash wired-check "${2:-300}" --raw-360; else bash wireless/session.bash wired-check "${2:-300}"; fi ;;
  pre)    ./demo.sh preflight ;;
  # Both modes use the same profile; studio practice adds only glass protection.
  clean)      pre_clean "${2:-}" ;;
  start)      pre_clean; gate; TB4_RVIZ_SOFTWARE=1 ./demo.sh start "${TB4_IMPROVED_RUN[@]}" --dev-glass-guard ;;
  start-demo) pre_clean; gate; TB4_RVIZ_SOFTWARE=1 ./demo.sh start "${TB4_IMPROVED_RUN[@]}" ;;
  go)     ./demo.sh go ;;
  status) ./demo.sh status ;;
  abort)  ./demo.sh abort ;;   # end the mission early and save the map and markers; then `stop`
  stop)   ./demo.sh stop ;;
  estop)  source ./demo_env.bash; ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool "{data: true}" ;;
  release) source ./demo_env.bash; ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool "{data: false}" ;;
  console) ./demo.sh console ;;
  *)      sed -n '2,11p' "$0" ;;
esac
