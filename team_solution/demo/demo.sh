#!/usr/bin/env bash
# TurtleBot4 OSP final-project demo runner (Parallels Ubuntu or a native Ubuntu laptop).
#   demo.sh preflight            read-only robot/topic/time/camera check
#   demo.sh start [options]      reset origin at the start pose, start SLAM+Nav2+detector+explorer (waits for the start signal)
#   demo.sh go                   start signal: begin the autonomous mission (10-minute clock starts)
#   demo.sh console              emergency-stop console (k/Space stop, r release, a abort+save)
#   demo.sh status | abort | stop | last
# start options: --speed 0.15 --max-w 0.5 --time-limit 600 --camera raw|compressed
#                --rgb T --depth T --info T --no-rviz --record --manual --no-reset
#                --cmd-topic T (wireless: /demo/cmd_vel_remote) --targets N (markers to find, default 3)
#                --scan-w W (spin/scan rad/s, default = --max-w)
#                --dev-glass-guard (DEVELOPMENT ONLY: treat the studio's mirror and glass as walls, as the people
#                standing there at the demo will be: 11-06 map registration -> wall in the LiDAR scan, goals kept
#                away; the final demo runs without it) --dev-guard-lockers (also the raised lockers)
#                --no-scan-wall (dev guard without the scan wall) --room-scope glass|glass_lockers|room|zone (zone: prior/make_zone.py band)
#                --view-rules auto|field|v13 (explorer camera rules; auto = field with --dev-glass-guard, v13 without)
set -eo pipefail
DEMO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$DEMO/demo_env.bash"
RUNS="${TB4_DEMO_RUNS:-$HOME/tb4_demo/runs}"
mkdir -p "$RUNS"
if [ -z "${DISPLAY:-}" ] && [ -S /tmp/.X11-unix/X0 ]; then
  export DISPLAY=:0
  [ -f "/run/user/$(id -u)/gdm/Xauthority" ] && export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
PY="$TB4_DEMO_PYTHON"
cmd="${1:-help}"; shift || true

running() { [ -f "$RUNS/current.pid" ] && kill -0 "$(cat "$RUNS/current.pid")" 2>/dev/null; }

case "$cmd" in
  preflight)
    "$PY" "$DEMO/preflight.py" "$@" ;;
  start)
    if running; then echo "A demo stack is already running ($(readlink "$RUNS/current")). Use demo.sh stop first." >&2; exit 2; fi
    SPEED=0.15; MAXW=0.5; LIMIT=600; CAMERA=raw; RVIZ=true; RECORD=false; MANUAL=false; RESET=true
    CMD_TOPIC=/cmd_vel; TARGETS=3; SCANW=""; PRIOR=false; SCOPE=glass; SCANWALL=true; MPEXTRA=(); VIEWRULES=auto
    RGB=/oakd/rgb/image_raw; DEPTH=/oakd/stereo/image_raw; INFO=/oakd/rgb/camera_info
    while [ $# -gt 0 ]; do
      case "$1" in
        --speed) SPEED="$2"; shift 2 ;; --max-w) MAXW="$2"; shift 2 ;;
        --time-limit) LIMIT="$2"; shift 2 ;; --camera) CAMERA="$2"; shift 2 ;;
        --rgb) RGB="$2"; shift 2 ;; --depth) DEPTH="$2"; shift 2 ;; --info) INFO="$2"; shift 2 ;;
        --no-rviz) RVIZ=false; shift ;; --record) RECORD=true; shift ;;
        --manual) MANUAL=true; shift ;; --no-reset) RESET=false; shift ;;
        --cmd-topic) CMD_TOPIC="$2"; shift 2 ;; --targets) TARGETS="$2"; shift 2 ;;
        --scan-w) SCANW="$2"; shift 2 ;; --no-prior-room) PRIOR=false; shift ;;
        --dev-glass-guard) PRIOR=true; shift ;; --room-scope) SCOPE="$2"; shift 2 ;;
        --dev-guard-lockers) SCOPE=glass_lockers; shift ;; --no-scan-wall) SCANWALL=false; shift ;;
        --view-rules) VIEWRULES="$2"; shift 2
                      case "$VIEWRULES" in auto|field|v13) ;; *) echo "--view-rules: auto|field|v13" >&2; exit 2 ;; esac ;;
        --no-virtual-obstacles) MPEXTRA+=(--no-virtual-obstacles); shift ;;
        --robot-radius) MPEXTRA+=(--robot-radius "$2"); shift 2 ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
      esac
    done
    RUN="$RUNS/$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN"
    ln -sfn "$RUN" "$RUNS/current"
    SCANW="${SCANW:-$MAXW}"
    if $PRIOR && $SCANWALL && [ "$SCOPE" != room ]; then MPEXTRA+=(--scan-topic /demo/scan_walled); else SCANWALL=false; fi
    "$PY" "$DEMO/make_params.py" --out "$RUN" --speed "$SPEED" --max-w "$MAXW" --scan-w "$SCANW" "${MPEXTRA[@]}" >/dev/null || exit 2
    MAP_PUBS="$(timeout 8 ros2 topic info /map 2>/dev/null | awk '/Publisher count/{print $3}')" || true
    if [ -n "$MAP_PUBS" ] && [ "$MAP_PUBS" != "0" ]; then
      echo "Another /map publisher is running. Stop old SLAM first." >&2; exit 2
    fi
    if $RESET; then
      echo "Resetting odom origin at the start pose (robot must be still)..."
      "$PY" "$DEMO/reset_origin.py" --output "$RUN/origin_reset.json" || { echo "origin reset failed; see $RUN/origin_reset.json" >&2; exit 2; }
    fi
    printf '{"speed": %s, "max_w": %s, "scan_w": %s, "time_limit": %s, "camera": "%s", "rgb": "%s", "depth": "%s", "info": "%s", "domain": %s, "rmw": "%s", "host": "%s", "cmd_topic": "%s", "targets": %s, "dev_glass_guard": %s, "room_scope": "%s", "scan_wall": %s, "view_rules": "%s"}\n' \
      "$SPEED" "$MAXW" "$SCANW" "$LIMIT" "$CAMERA" "$RGB" "$DEPTH" "$INFO" "$ROS_DOMAIN_ID" "$RMW_IMPLEMENTATION" "$(hostname)" "$CMD_TOPIC" "$TARGETS" "$PRIOR" "$SCOPE" "$SCANWALL" "$VIEWRULES" > "$RUN/run_args.json"
    $PRIOR && echo "DEVELOPMENT MODE: mirror/glass treated as walls via the 11-06 map (scan wall: $SCANWALL, scope: $SCOPE). Not for the final demo."
    ( cd "$DEMO" && sha256sum *.py *.bash *.sh *.xml *.rviz base/* wireless/* 2>/dev/null > "$RUN/source_sha256.txt" ) || true
    setsid ros2 launch "$DEMO/demo.launch.py" run_dir:="$RUN" speed:="$SPEED" max_angular:="$MAXW" \
      time_limit:="$LIMIT" camera_transport:="$CAMERA" rgb_topic:="$RGB" depth_topic:="$DEPTH" \
      camera_info_topic:="$INFO" rviz:="$RVIZ" record:="$RECORD" manual_arm:="$MANUAL" \
      cmd_topic:="$CMD_TOPIC" target_count:="$TARGETS" scan_angular:="$SCANW" prior_room:="$PRIOR" room_scope:="$SCOPE" scan_wall:="$SCANWALL" view_rules:="$VIEWRULES" \
      > "$RUN/launch.log" 2>&1 < /dev/null &
    echo $! > "$RUNS/current.pid"
    echo "Started: $RUN (log: $RUN/launch.log). Waiting for SLAM map and Nav2..."
    if "$PY" "$DEMO/wait_ready.py" "${TB4_READY_TIMEOUT:-90}"; then
      echo "READY. Give the start signal with:  demo.sh go"
    else
      echo "Not ready after ${TB4_READY_TIMEOUT:-90} s; check $RUN/launch.log (stack left running; demo.sh stop to end)." >&2; exit 2
    fi ;;
  go)
    ros2 service call /mission/start std_srvs/srv/Trigger "{}" ;;
  abort)
    ros2 service call /mission/abort std_srvs/srv/Trigger "{}" ;;
  console)
    "$PY" "$DEMO/demo_console.py" ;;
  status)
    RUN="$(readlink -f "$RUNS/current" 2>/dev/null || true)"
    running && echo "stack: running ($RUN)" || echo "stack: not running (last: $RUN)"
    [ -f "$RUN/mission.json" ] && "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("mission:", d["state"], d.get("reason"), round(d["elapsed_sec"],1), "s"); [print("  ID", t["id"], "confirmed" if t["confirmed"] else "seen", round(t["x"],2), round(t["y"],2)) for t in d["targets"]]' "$RUN/mission.json" || true ;;
  stop)
    if running; then
      PID="$(cat "$RUNS/current.pid")"
      kill -INT -- "-$PID" 2>/dev/null || kill -INT "$PID"
      for _ in $(seq 1 40); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
      kill -0 "$PID" 2>/dev/null && kill -TERM -- "-$PID" 2>/dev/null || true
      sleep 1
    fi
    rm -f "$RUNS/current.pid"
    "$0" last ;;
  last)
    RUN="$(readlink -f "$RUNS/current" 2>/dev/null || true)"
    echo "run: $RUN"
    for f in markers.csv map.yaml map.pgm map_with_markers.png mission.json origin_check.json; do
      [ -f "$RUN/$f" ] && echo "  $f" || echo "  ($f missing)"
    done
    [ -f "$RUN/markers.csv" ] && cat "$RUN/markers.csv" || true ;;
  *)
    sed -n '2,10p' "$0" ;;
esac
