#!/bin/bash
# macOS: the whole demo stack on this Mac against the SIL fake robot, with the dashboard and RViz. No robot needed.
#   bash ~/tb4_demo/sim_mac.sh start [WORLD_JSON] [demo.sh start options...] | go | status | console | abort | stop
#                              start-real [WORLD_JSON] [options...] | dash | dash-stop | rviz
# start      = demo.sh defaults (no exploration profile).
# start-real = the profile `field.sh start-real` uses, with the SIL camera set like the robot's: 640x360 raw by
#              default, TB4_RGB_RES=720 for RGB 1280x720 MJPEG + depth 640x360.
# ROS domain 93 on 127.0.0.1 only (demo_env.bash loads macos/fastdds_localhost.xml), so it never reaches the robot.
# Runs land in ~/tb4_demo/sim_runs/<time>/ (same files as a field run). Dashboard: http://127.0.0.1:8771/
set -eo pipefail
export TB4_DOMAIN=93 TB4_DISCOVERY_RANGE=LOCALHOST TB4_DEMO_RUNS="$HOME/tb4_demo/sim_runs"
unset TB4_WIRED TB4_STATIC_PEERS TB4_FASTDDS_PROFILE
DEMO="$HOME/tb4_demo/demo"
SIM_LOG="$TB4_DEMO_RUNS/sil"
PORT="${TB4_SIM_DASH_PORT:-8771}"   # 8770 stays free for a field dashboard
mkdir -p "$TB4_DEMO_RUNS"
export ROS_LOG_DIR="$TB4_DEMO_RUNS/ros_logs"
source "$DEMO/demo_env.bash"
export TB4_SPEED_SIL=1 PYTHONDONTWRITEBYTECODE=1

sim_running() { [ -f "$TB4_DEMO_RUNS/sil.pid" ] && kill -0 "$(cat "$TB4_DEMO_RUNS/sil.pid")" 2>/dev/null; }
dash_up() {
  pgrep -f "[d]emo_dashboard.py --port $PORT" >/dev/null && { echo "대시보드: http://127.0.0.1:$PORT/"; return 0; }
  setsid nohup "$TB4_DEMO_PYTHON" "$DEMO/demo_dashboard.py" --port "$PORT" --run-link "$TB4_DEMO_RUNS/current" \
    --camera /oakd/rgb/image_raw > "$TB4_DEMO_RUNS/dashboard.log" 2>&1 < /dev/null &
  for _ in $(seq 1 20); do curl -s -o /dev/null "http://127.0.0.1:$PORT/" && break; sleep 0.5; done
  echo "대시보드: http://127.0.0.1:$PORT/"
  [ "${TB4_NO_BROWSER:-0}" = 1 ] || open "http://127.0.0.1:$PORT/"
}
dash_down() { pkill -f "[d]emo_dashboard.py --port $PORT" 2>/dev/null || true; }
sim_down() {
  sim_running || { rm -f "$TB4_DEMO_RUNS/sil.pid"; return 0; }
  local pid; pid="$(cat "$TB4_DEMO_RUNS/sil.pid")"
  kill -INT -- "-$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
  kill -TERM -- "-$pid" 2>/dev/null || true
  rm -f "$TB4_DEMO_RUNS/sil.pid"
}

case "${1:-help}" in
  start-real)
    shift
    export TB4_RGB_RES="${TB4_RGB_RES:-720}"
    export TB4_RESEARCH_PROFILE="${TB4_RESEARCH_PROFILE-R720ShortLocalNearPublishedGuard}"
    source "$DEMO/improved_profile.bash"
    WORLD_ARG=(); if [[ "${1:-}" == *.json ]]; then WORLD_ARG=("$1"); shift; fi
    case "$TB4_RGB_RES" in
      360) export TB4_SIL_ARGS="${TB4_SIL_ARGS:---camera-res 640x360 --depth-res same --camera-jpeg 0 --depth-holes passive}"; CAM=raw ;;
      720) export TB4_SIL_ARGS="${TB4_SIL_ARGS:---camera-res 1280x720 --depth-res 640x360 --camera-jpeg 80 --camera-rgb-jpeg-only --depth-holes passive}"; CAM=rgbjpeg ;;
      *) echo "TB4_RGB_RES must be 360 or 720" >&2; exit 2 ;;
    esac
    exec bash "$0" start "${WORLD_ARG[@]}" "${TB4_IMPROVED_RUN[@]}" --camera "$CAM" "$@" ;;
  start)
    shift
    WORLD="$DEMO/sil/world_demo.json"
    if [[ "${1:-}" == *.json ]]; then WORLD="$1"; shift; fi
    sim_running && { echo "이미 실행 중입니다. 먼저: sim_mac.sh stop" >&2; exit 1; }
    echo "가상 로봇 시작 (world: $(basename "$WORLD"))..."
    setsid ros2 launch "$DEMO/sil/sil.launch.py" world:="$WORLD" log_dir:="$SIM_LOG" \
      > "$TB4_DEMO_RUNS/sil_launch.log" 2>&1 < /dev/null &
    echo $! > "$TB4_DEMO_RUNS/sil.pid"
    sleep 6
    dash_up
    "$DEMO/demo.sh" start "$@" || { echo "스택 시작 실패. 정리: sim_mac.sh stop" >&2; exit 2; }
    echo "준비됨. 출발: bash ~/tb4_demo/sim_mac.sh go" ;;
  go)      "$DEMO/demo.sh" go ;;
  status)  "$DEMO/demo.sh" status ;;
  console) "$DEMO/demo.sh" console ;;
  abort)   "$DEMO/demo.sh" abort ;;
  stop)    "$DEMO/demo.sh" stop || true; sim_down; dash_down; echo "정지됨" ;;
  dash)      dash_up ;;
  dash-stop) dash_down ;;
  rviz)    exec rviz2 -d "$DEMO/demo.rviz" ;;   # a second RViz, or one for a run started with --no-rviz
  *)       sed -n '2,6p' "$0" ;;
esac
