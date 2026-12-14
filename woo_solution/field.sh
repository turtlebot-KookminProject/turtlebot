#!/bin/bash
# TurtleBot4 field helper on the operator laptop: Ubuntu (VM or native) or macOS (cable to the robot). Applied 2026-11-20.
#   bash ~/tb4_demo/field.sh net | link | topics | dock | undock | cam | camstat | pre | dash | dash-stop
#                            clean [--dry-run] | start | start-real | go | status | abort | stop | estop | release | console | net-off
# Camera: the default guarded profile uses 720p MJPEG and aligned 640x360 depth.
# Order for a run: net -> link -> topics -> cam -> undock -> start (연습모드) or start-real (실기모드) -> go -> stop.
# (The 5-minute standing receive check `check` was dropped from the order and from this helper on 2026-11-20.)
# stop closes a dashboard started by this run. TB4_KEEP_DASH=1 preserves it.
# start/start-real first run `clean`: leftover ROS CLI calls, ros2 daemons, check tools and RViz on this VM
# (demo/cleanup.bash) and the unused joystick/diagnostics bringup nodes on the robot (robot_demo.bash trim).
# TB4_NO_CLEANUP=1 skips it.
#   start      = 연습모드 (studio practice): the shared improved profile plus glass/mirror protection.
#   start-real = 실기모드 (the graded run): the same profile without glass/mirror protection.
#   (start-demo was removed on 2026-11-20; only these two modes remain.)
# Only `undock` and `go` move the robot. start/start-real print the read-only preflight but start even on NOT READY.
# No command guard or collision monitor (removed 2026-11-20): Nav2 drives /cmd_vel through demo_relay.py, whose only
# stop is the operator's estop. Practice mode starts at once and adds the glass wall when the studio map locks.
# Create3's bumper/cliff reflexes remain.
# Early end with results: abort, then stop. Emergency stop: `console` (k or Space) in a second terminal, or estop.
set -eo pipefail
cd ~/tb4_demo/demo
# demo_env.bash turns these into ROS_STATIC_PEERS and FASTRTPS_DEFAULT_PROFILES_FILE (robot nodes started before the cable
# was plugged in answer only on unicast; the VM route 192.168.186.3 via 192.168.185.3 lives in the tb4-wired profile).
# macOS uses macos/fastdds_wired.xml: the same peer list, UDP only and a 4 MiB receive buffer (the macOS default of
# 786896 bytes dropped camera frames on loopback).
TB4_WIRED_PROFILE="$HOME/tb4_demo/fastdds_wired_peers.xml"
[ "$(uname -s)" = Darwin ] && TB4_WIRED_PROFILE="$HOME/tb4_demo/macos/fastdds_wired.xml"
export TB4_WIRED=1 TB4_STATIC_PEERS="${TB4_STATIC_PEERS-192.168.185.3}" TB4_FASTDDS_PROFILE="${TB4_FASTDDS_PROFILE-$TB4_WIRED_PROFILE}"
export TB4_RGB_RES="${TB4_RGB_RES:-720}"   # wired camera default; improved_profile.bash sizes the close stage from it
# Validate mission settings before startup work. Operator controls do not use this profile.
case "${1:-}" in
  start|start-real)
    export TB4_RESEARCH_PROFILE="${TB4_RESEARCH_PROFILE-R720ShortLocalNearPublishedGuard}"
    source ./improved_profile.bash
    # 2026-12-12 field arm. Default: hill-climb arm cand_hc_combo_v113_clean_rp40 (demo/field_arm_clean_rp40.bash, same
    # mapping as the sim runner). TB4_FIELD_ARM=field7: the 11/28 run-7 parameter values on this code
    # (demo/field_arm_field7.bash); the field-proven 11/28 code itself is commit 8365d91 (FIELD_TEST_20261212_ko.md).
    # TB4_FIELD_ARM=profile: improved_profile.bash alone (offline tests).
    # v2 tree (woo/field-v2-20261212): default clean_rp40_v2 = clean_rp40 + start escape + stall attribution
    # (demo/field_arm_clean_rp40_v2.bash); TB4_FIELD_ARM=clean_rp40 runs the 12/12 arm unchanged on this code.
    case "${TB4_FIELD_ARM:-clean_rp40_v2}" in
      clean_rp40_v2) source ./field_arm_clean_rp40_v2.bash || exit 2 ;;
      clean_rp40) source ./field_arm_clean_rp40.bash || exit 2 ;;
      field7) source ./field_arm_field7.bash || exit 2 ;;
      profile) export TB4_FIELD_ARM_NAME=improved_profile_only ;;
      *) echo "TB4_FIELD_ARM must be clean_rp40_v2, clean_rp40, field7 or profile" >&2; exit 2 ;;
    esac
    if [[ $1 == start && ( ${TB4_RESEARCH_PROFILE:-} == R720Outline || ${TB4_RESEARCH_PROFILE:-} == R720OutlineBounded || ${TB4_RESEARCH_PROFILE:-} == R720OpticalAlignment || ${TB4_RESEARCH_PROFILE:-} == R720OpticalShortLocal || ${TB4_RESEARCH_PROFILE:-} == R720ShortLocalNear || ${TB4_RESEARCH_PROFILE:-} == R720ShortLocalNearPublishedRetry ) ]]; then
      echo "$TB4_RESEARCH_PROFILE requires no prior. Use start-real for Outline or unset TB4_RESEARCH_PROFILE for glass practice." >&2
      exit 2
    fi ;;
esac
# Wired NIC: TB4_NIC, else the interface the tb4-wired profile is bound to, else the operator VM's enp0s5.
nic() { local n="${TB4_NIC:-$(nmcli -g connection.interface-name con show tb4-wired 2>/dev/null || true)}"; echo "${n:-enp0s5}"; }
MAC=false; [ "$(uname -s)" = Darwin ] && MAC=true
$MAC && export PATH="$HOME/tb4_demo/demo/macos_bin:$PATH"   # setsid for dash_up
# macOS: the wired NIC is the USB LAN service; this helper only reads it (setting the address is the user's step).
mac_net() {
  local svc="${TB4_MAC_SERVICE:-USB 10/100/1G/2.5G LAN}" dev
  dev=$(networksetup -listallhardwareports | awk -v s="$svc" '$0=="Hardware Port: "s{getline; print $2}')
  echo "service: $svc  device: ${dev:-not attached (released from the VM?)}"
  networksetup -getinfo "$svc" | grep -E "^(IP address|Subnet mask|Manual|DHCP)"
  [ -n "$dev" ] && ifconfig "$dev" | grep -E "status|inet "
  echo "set once (sudo):  sudo networksetup -setmanual \"$svc\" 192.168.185.5 255.255.255.0"
  echo "multicast route:  sudo route -n add -net 224.0.0.0/4 -interface ${dev:-<device>}"
  echo "robot route (cable plugged in after the robot booted):  sudo route -n add -host 192.168.186.3 192.168.185.3"
  mac_vm_check "$svc"
}
# A running Parallels VM bridged to the same adapter keeps its own tb4-wired address on that wire. The operator VM uses
# 192.168.185.5 as well, so the robot would see one address at two MAC addresses. Read only.
mac_vm_check() {
  command -v prlctl >/dev/null || return 0
  prlctl list -i 2>/dev/null | awk -v p="iface='$1'" '/^Name: /{n=substr($0,7)} /^State: /{s=$2}
    s=="running" && /type=bridged/ && index($0,p){print n}' | while IFS= read -r vm; do
      echo "경고: 실행 중인 VM \"$vm\"이 이 어댑터에 브리지돼 있습니다 (VM도 192.168.185.5를 씁니다). 먼저: prlctl suspend \"$vm\""
    done
}
pre_clean() {  # [--dry-run]; a refusal on the robot (another operator driving, rc 4) stops the start
  [ "${TB4_NO_CLEANUP:-0}" = 1 ] && { echo "정리 생략(TB4_NO_CLEANUP=1)"; return 0; }
  [[ -z ${1:-} || $1 == --dry-run ]] || { echo "usage: field.sh clean [--dry-run]" >&2; exit 2; }
  bash ./cleanup.bash "$@"
  local rc=0
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 "bash ~/tb4_demo_wireless/robot_demo.bash trim $*" || rc=$?
  [ "$rc" = 4 ] && { echo "다른 사용자가 로봇을 쓰고 있어 시작하지 않았습니다." >&2; exit 4; }
  [ "$rc" = 0 ] || echo "로봇 쪽 정리 실패(rc=$rc). 정리 없이 계속합니다." >&2
}
field_guard() (
  source ./demo_env.bash || exit 2
  "$TB4_DEMO_PYTHON" ./run_guard.py "$@"
)
dash_up() {  # dashboard as a user unit so it outlives this shell; plain background process without a user bus
  unset FIELD_OWN_DASH_PID FIELD_OWN_DASH_TOKEN
  [ "${TB4_NO_DASH:-0}" = 1 ] && return 0
  local unit=tb4-field-dashboard
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  local cmd="export TB4_WIRED=1 TB4_STATIC_PEERS='$TB4_STATIC_PEERS' TB4_FASTDDS_PROFILE='$TB4_FASTDDS_PROFILE'; source ~/tb4_demo/demo/demo_env.bash; exec python3 ~/tb4_demo/demo/demo_dashboard.py"
  mkdir -p ~/tb4_demo/runs
  if systemctl --user is-active --quiet "$unit" 2>/dev/null; then :
  else
    FIELD_OWN_DASH_TOKEN=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
    export FIELD_OWN_DASH_TOKEN FIELD_OWN_DASH_PID
    if systemd-run --user --unit="$unit" --service-type=exec --collect \
        --setenv="TB4_LAUNCH_INSTANCE=$FIELD_OWN_DASH_TOKEN" bash -c "$cmd > \$HOME/tb4_demo/runs/dashboard.log 2>&1" >/dev/null 2>&1; then
      FIELD_OWN_DASH_PID=$(systemctl --user show "$unit" -p MainPID --value)
      [[ $FIELD_OWN_DASH_PID =~ ^[1-9][0-9]*$ ]] || return 1
    else
      FIELD_OWN_DASH_PID=$(field_guard dash-start "$HOME/tb4_demo/runs")
      [[ -n $FIELD_OWN_DASH_PID ]] || unset FIELD_OWN_DASH_TOKEN  # shared fallback
    fi
  fi
  if $MAC; then
    echo "대시보드: http://127.0.0.1:8770/ (Mac 브라우저)"
    [ "${TB4_NO_BROWSER:-0}" = 1 ] || { sleep 2; open "http://127.0.0.1:8770/"; }
  else echo "대시보드: http://127.0.0.1:8770/ (Ubuntu 브라우저)"; fi
}
rollback_dashboard() {
  [[ -n ${FIELD_OWN_DASH_TOKEN:-} ]] || return 0
  # The unit may have started even if the first MainPID lookup failed.
  if [[ ! ${FIELD_OWN_DASH_PID:-} =~ ^[1-9][0-9]*$ ]]; then
    FIELD_OWN_DASH_PID=$(systemctl --user show tb4-field-dashboard -p MainPID --value 2>/dev/null) || return 1
  fi
  field_guard dash-rollback "$HOME/tb4_demo/runs"
}
dash_down() {
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  systemctl --user stop tb4-field-dashboard 2>/dev/null || true
  if [[ -f "$HOME/tb4_demo/runs/dashboard_identity.json" ]]; then
    (source ./demo_env.bash; "$TB4_DEMO_PYTHON" ./run_guard.py dash-stop "$HOME/tb4_demo/runs")
  fi
}
gate() {  # read-only preflight, report only: skipped by default at start; TB4_SKIP_PRE=0 or `field.sh pre` runs it.
  [ "${TB4_SKIP_PRE:-1}" = 1 ] && return 0
  echo "출발 전 점검(읽기 전용, 약 10초, 참고용)..."
  ./demo.sh preflight | tail -2 || echo "출발 전 점검: NOT READY 항목이 있지만 시작합니다." >&2
}
# macOS: the wired profile binds Fast DDS to 192.168.185.5. Without that address no program on this Mac can talk, to the
# robot or to each other, and the only symptom would be an empty topic list. TB4_FASTDDS_PROFILE=<other file> skips this.
mac_addr_guard() {
  $MAC || return 0
  [ "$TB4_FASTDDS_PROFILE" = "$HOME/tb4_demo/macos/fastdds_wired.xml" ] || return 0
  ifconfig | grep -q "inet 192.168.185.5 " && return 0
  echo "유선 주소 192.168.185.5가 이 Mac에 없습니다. 케이블을 꽂고 주소를 잡은 뒤 다시 실행하세요: bash ~/tb4_demo/field.sh net" >&2
  exit 3
}
rviz_software_default() {
  if [ -n "${TB4_RVIZ_SOFTWARE+x}" ]; then echo "$TB4_RVIZ_SOFTWARE"
  elif grep -qi parallels /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name 2>/dev/null ||
       systemd-detect-virt 2>/dev/null | grep -qi parallels; then echo 1
  else echo 0; fi
}
start_demo() {
  local rviz_opt=()
  local runs="${TB4_DEMO_RUNS:-$HOME/tb4_demo/runs}"
  [ "${TB4_NO_RVIZ:-0}" = 1 ] && rviz_opt=(--no-rviz)
  # demo.sh and the locked launch guard recheck after dashboard startup.
  if [[ -e "$runs/current.pid" || -f "$runs/current/launch_identity.json" ]]; then
    field_guard idle "$runs" || exit 2
  fi
  pre_clean; gate
  trap 'rollback_dashboard || echo "대시보드 신원을 확인하거나 종료하지 못했습니다." >&2' EXIT
  dash_up
  TB4_RVIZ_SOFTWARE="$(rviz_software_default)" ./demo.sh start "${TB4_IMPROVED_RUN[@]}" "${rviz_opt[@]}" --record "$@"
  trap - EXIT
}
case "${1:-help}" in topics|dock|undock|pre|dash|start|start-real|go|estop|release|console) mac_addr_guard ;; esac
case "${1:-help}" in
  net)    $MAC && { mac_net; exit 0; }
          nmcli -t -f NAME con show --active | grep -qx tb4-wired || nmcli con up tb4-wired
          ip -br addr show "$(nic)"; ip -4 route show dev "$(nic)" ;;
  net-off) $MAC && { echo "macOS: sudo networksetup -setdhcp \"${TB4_MAC_SERVICE:-USB 10/100/1G/2.5G LAN}\""; exit 0; }
           if nmcli -t -f NAME con show | grep -qx "netplan-$(nic)"; then nmcli con up "netplan-$(nic)"  # Parallels Shared DHCP
           else nmcli con down tb4-wired; fi ;;
  link)   if $MAC; then mac_net | head -4; mac_vm_check "${TB4_MAC_SERVICE:-USB 10/100/1G/2.5G LAN}"; ping -c 3 -t 3 192.168.185.3 | tail -2
          else ip -br addr show "$(nic)"; ip -4 route show dev "$(nic)"; ping -c 3 -W 1 192.168.185.3 | tail -2; fi
          ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 'hostname; uptime | sed "s/.*up/up/"' ;;
  topics) source ./demo_env.bash; echo "domain=$ROS_DOMAIN_ID rmw=$RMW_IMPLEMENTATION range=$ROS_AUTOMATIC_DISCOVERY_RANGE peers=${ROS_STATIC_PEERS:-none}"
          timeout 25 ros2 topic list --no-daemon --spin-time 8 | grep -E "^/(scan|odom|cmd_vel|battery_state|dock_status|tf|oakd/rgb/image_raw/compressed|oakd/rgb/preview/image_raw|oakd/stereo/image_raw|oakd/rgb/camera_info|hazard_detection|wheel_status)$" | tr "\n" " "; echo
          echo "nodes: $(timeout 25 ros2 node list --no-daemon --spin-time 8 | tr '\n' ' ')" ;;
  dock)   source ./demo_env.bash; timeout 15 ros2 topic echo --once --no-daemon /dock_status | grep -E "dock_visible|is_docked"
          timeout 15 ros2 topic echo --once --no-daemon /battery_state | grep -E "^percentage|^current" ;;
  undock) source ./demo_env.bash; echo "UNDOCK: the robot backs off the dock and turns around by itself"
          timeout 60 ros2 action send_goal /undock irobot_create_msgs/action/Undock "{}" | tail -6 ;;
  cam)    res="${TB4_RGB_RES:-720}"; case "$res" in 360|720|1080) ;; *) echo "TB4_RGB_RES must be 360, 720 or 1080" >&2; exit 2 ;; esac
          timeout 200 ssh -o BatchMode=yes -o HostName=192.168.185.3 tb4 "bash ~/tb4_demo_wireless/robot_demo.bash camera-$res; bash ~/tb4_demo_wireless/robot_demo.bash camera-status" ;;
  camstat) ssh -o BatchMode=yes -o ConnectTimeout=5 -o HostName=192.168.185.3 tb4 'bash ~/tb4_demo_wireless/robot_demo.bash camera-status; vcgencmd get_throttled; journalctl -k -b --no-pager | grep -c -i over-current' ;;
  pre)    ./demo.sh preflight ;;
  # Both modes use the same profile; studio practice adds only glass protection.
  clean)      pre_clean "${2:-}" ;;
  dash)       dash_up ;;
  dash-stop)  dash_down ;;
  # --record: rosbag of scan/odom/tf, every command source, estop and Create3 hazards (TB4_RECORD_CAMERA=1 adds camera) in <run>/bag.
  start)      start_demo --dev-glass-guard ;;
  start-real) start_demo ;;
  go)     ./demo.sh go ;;
  status) ./demo.sh status ;;
  abort)  ./demo.sh abort ;;   # end the mission early and save the map and markers; then `stop`
  stop)   TB4_STOP_OWN_DASH=1 ./demo.sh stop "${@:2}" ;;
  estop)  source ./demo_env.bash; ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool "{data: true}" ;;
  release) source ./demo_env.bash; ros2 topic pub --once -w 0 --qos-durability transient_local --qos-reliability reliable /demo/estop std_msgs/msg/Bool "{data: false}" ;;
  console) ./demo.sh console ;;
  *)      sed -n '2,16p' "$0" ;;
esac
