#!/usr/bin/env bash
# TurtleBot4 OSP final-project demo runner (Parallels Ubuntu or a native Ubuntu laptop).
#   demo.sh preflight            read-only robot/topic/time/camera check
#   demo.sh start [options]      reset origin at the start pose, start SLAM+Nav2+detector+explorer (waits for the start signal)
#   demo.sh go                   start signal: begin the autonomous mission (10-minute clock starts)
#   demo.sh console              emergency-stop console (k/Space stop, r release, a abort+save)
#   demo.sh status | abort | stop | last
# start options: --speed 0.30 --max-w 0.5 --time-limit 600 --camera raw|rgbjpeg|compressed
#                direct wired default follows TB4_RGB_RES (default 360: raw; 720/1080: rgbjpeg)
#                --rgb T --depth T --info T --no-rviz --record --manual --no-reset
#                --cmd-topic T (wireless: /demo/cmd_vel_remote) --targets N (markers to find, default 3)
#                --furniture-end-looks | --no-furniture-end-looks (on for the standard 0.30 m/s no-prior demo)
#                --explore-strategy frontier|perimeter --perimeter-second-loop | --no-perimeter-second-loop
#                --perimeter-time-cap SEC (default 300)
#                --create3-full-speed --accept-no-cliff-safety (both required; disables onboard safety)
#                --scan-w W (spin/scan rad/s, default = --max-w)
#                --dev-glass-guard (DEVELOPMENT ONLY: treat the studio's mirror and glass as walls, as the people
#                standing there at the demo will be: 11-06 map registration -> wall in the LiDAR scan, goals kept
#                away; the final demo runs without it) --dev-guard-lockers (also the raised lockers)
#                --no-scan-wall (dev guard without the scan wall) --room-scope glass|glass_lockers|room|zone (zone: prior/make_zone.py band)
#                --view-rules auto|field|v13 (explorer camera rules; auto = field with --dev-glass-guard, v13 without)
set -eo pipefail
export TB4_MAC_ADVISOR=0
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

default_camera() {
  if [[ "$ROS_AUTOMATIC_DISCOVERY_RANGE" == LOCALHOST ]]; then
    echo raw
  elif [[ "${TB4_WIRED:-0}" == 1 ||
          ( "$ROS_DOMAIN_ID" == 0 && "$RMW_IMPLEMENTATION" == rmw_fastrtps_cpp &&
            "$ROS_AUTOMATIC_DISCOVERY_RANGE" == SUBNET ) ]]; then
    case "${TB4_RGB_RES-360}" in
      720|1080) echo rgbjpeg ;;
      360) echo raw ;;
      *) echo "TB4_RGB_RES must be 360, 720 or 1080" >&2; return 2 ;;
    esac
  else
    echo raw
  fi
}

case "$cmd" in
  preflight)
    CAMERA="$(default_camera)" || exit 2
    "$PY" "$DEMO/preflight.py" --camera "$CAMERA" "$@" ;;
  start)
    if running; then echo "A demo stack is already running ($(readlink "$RUNS/current")). Use demo.sh stop first." >&2; exit 2; fi
    SPEED=0.30; FULL=false; ACCEPT=false; MAXW=0.5; LIMIT=600; CAMERA=""; RVIZ=true; RECORD=false; MANUAL=false; RESET=true
    CMD_TOPIC=/cmd_vel; TARGETS=3; SCANW=""; PRIOR=false; SCOPE=glass; SCANWALL=true; MPEXTRA=(); VIEWRULES=auto
    STRATEGY_OPTS=()
    RGB=/oakd/rgb/image_raw; DEPTH=/oakd/stereo/image_raw; INFO=/oakd/rgb/camera_info
    while [ $# -gt 0 ]; do
      case "$1" in
        --create3-full-speed) FULL=true; MPEXTRA+=("$1"); shift ;;
        --accept-no-cliff-safety) ACCEPT=true; MPEXTRA+=("$1"); shift ;;
        --speed) SPEED="$2"; shift 2 ;; --max-w) MAXW="$2"; shift 2 ;;
        --time-limit) LIMIT="$2"; shift 2 ;;
        --camera)
          case "${2-}" in
            raw|rgbjpeg|compressed) CAMERA="$2"; shift 2 ;;
            *) echo "--camera requires raw, rgbjpeg or compressed" >&2; exit 2 ;;
          esac ;;
        --rgb) RGB="$2"; shift 2 ;; --depth) DEPTH="$2"; shift 2 ;; --info) INFO="$2"; shift 2 ;;
        --no-rviz) RVIZ=false; shift ;; --record) RECORD=true; shift ;;
        --manual) MANUAL=true; shift ;; --no-reset) RESET=false; shift ;;
        --cmd-topic) CMD_TOPIC="$2"; shift 2 ;; --targets) TARGETS="$2"; shift 2 ;;
        --explore-strategy|--perimeter-time-cap)
          [ "$#" -ge 2 ] || { echo "$1 requires a value" >&2; exit 2; }
          STRATEGY_OPTS+=("$1=$2"); shift 2 ;;
        --perimeter-second-loop|--no-perimeter-second-loop)
          STRATEGY_OPTS+=("$1"); shift ;;
        --furniture-end-looks|--no-furniture-end-looks)
          TB4_AUTOPILOT_PARAMS=$("$PY" -B -c 'import json,os,sys
p = json.loads(os.environ.get("TB4_AUTOPILOT_PARAMS") or "{}")
p["furniture_end_looks"] = sys.argv[1] == "--furniture-end-looks"
print(json.dumps(p))' "$1") || exit 2
          export TB4_AUTOPILOT_PARAMS; shift ;;
        --marker-size-range)
          [ "$#" -ge 3 ] || { echo '--marker-size-range MIN MAX' >&2; exit 2; }
          TB4_AUTOPILOT_PARAMS=$(python3 -c 'import json,math,os,sys; a,b=map(float,sys.argv[1:]); assert 0<a<=b and math.isfinite(b), "invalid marker range"; p=json.loads(os.environ.get("TB4_AUTOPILOT_PARAMS") or "{}"); p.update(marker_size_min=a,marker_size_max=b); print(json.dumps(p))' "$2" "$3") || exit 2
          export TB4_AUTOPILOT_PARAMS; shift 3 ;;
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
    if [[ -z "$CAMERA" ]]; then CAMERA="$(default_camera)" || exit 2; fi
    # Promote only the repeated-A/B demo condition; explicit overrides always win.
    TB4_AUTOPILOT_PARAMS=$("$PY" -B -c 'import json,os,sys
sys.path.insert(0, sys.argv[1])
from make_params import exploration_params, transit_replan_mode
p=json.loads(os.environ.get("TB4_AUTOPILOT_PARAMS") or "{}")
prior,rules,speed,full=sys.argv[2:6]; p.setdefault("furniture_end_looks",prior=="false" and rules in ("auto","v13") and float(speed)==.30 and full=="false" and (p.get("size_agnostic",False) or (p.get("marker_size_min",.15)==.15 and p.get("marker_size_max",.25)==.25)) and not p.get("face_views",False) and not p.get("fast_escape",False))
try:
    for option in sys.argv[6:]:
        name, _, value = option.partition("=")
        if name == "--explore-strategy":
            p["explore_strategy"] = value
        elif name == "--perimeter-time-cap":
            p["perimeter_time_cap"] = float(value)
        else:
            p["perimeter_second_loop"] = name == "--perimeter-second-loop"
    p.update(exploration_params(p))
    transit_replan_mode(p.get("clutter_navigation", False))
except ValueError as exc:
    raise SystemExit(str(exc))
print(json.dumps(p))' "$DEMO" "$PRIOR" "$VIEWRULES" "$SPEED" "$FULL" "${STRATEGY_OPTS[@]}") || exit 2
    export TB4_AUTOPILOT_PARAMS
    FURNITURELOOKS=$("$PY" -B -c 'import json,os
enabled = json.loads(os.environ.get("TB4_AUTOPILOT_PARAMS") or "{}").get("furniture_end_looks", False)
if type(enabled) is not bool:
    raise SystemExit("furniture_end_looks must be a boolean")
print(json.dumps(enabled))') || exit 2
    RUN="$RUNS/$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$RUN"
    ln -sfn "$RUN" "$RUNS/current"
    SCANW="${SCANW:-$MAXW}"
    CABLE_FILTER=false
    if [[ "${TB4_WIRED:-0}" == 1 && "${TB4_REAR_CABLE_FILTER:-1}" != 0 ]]; then
      CABLE_FILTER=true
    fi
    if $PRIOR && $SCANWALL && [ "$SCOPE" != room ]; then
      MPEXTRA+=(--scan-topic /demo/scan_walled)
      $CABLE_FILTER && MPEXTRA+=(--slam-scan-topic /demo/scan_filtered)
    else
      SCANWALL=false
      $CABLE_FILTER && MPEXTRA+=(--scan-topic /demo/scan_filtered --slam-scan-topic /demo/scan_filtered)
    fi
    "$PY" "$DEMO/make_params.py" --out "$RUN" --speed "$SPEED" --max-w "$MAXW" --scan-w "$SCANW" "${MPEXTRA[@]}" >/dev/null || exit 2
    # --no-daemon: a CLI daemon would stay alive in this ROS domain after the run (2026-11-19: 112 leftovers on DEV)
    MAP_PUBS="$(timeout 8 ros2 topic info /map --no-daemon --spin-time 2 2>/dev/null | awk '/Publisher count/{print $3}')" || true
    if [ -n "$MAP_PUBS" ] && [ "$MAP_PUBS" != "0" ]; then
      echo "Another /map publisher is running. Stop old SLAM first." >&2; exit 2
    fi
    if $RESET; then
      echo "Resetting odom origin at the start pose (robot must be still)..."
      "$PY" "$DEMO/reset_origin.py" --output "$RUN/origin_reset.json" || { echo "origin reset failed; see $RUN/origin_reset.json" >&2; exit 2; }
    fi
    printf '{"create3_full_speed": %s, "accept_no_cliff_safety": %s, "speed": %s, "max_w": %s, "scan_w": %s, "time_limit": %s, "camera": "%s", "rgb": "%s", "depth": "%s", "info": "%s", "domain": %s, "rmw": "%s", "host": "%s", "cmd_topic": "%s", "targets": %s, "dev_glass_guard": %s, "room_scope": "%s", "scan_wall": %s, "view_rules": "%s", "furniture_end_looks": %s}\n' \
      "$FULL" "$ACCEPT" "$SPEED" "$MAXW" "$SCANW" "$LIMIT" "$CAMERA" "$RGB" "$DEPTH" "$INFO" "$ROS_DOMAIN_ID" "$RMW_IMPLEMENTATION" "$(hostname)" "$CMD_TOPIC" "$TARGETS" "$PRIOR" "$SCOPE" "$SCANWALL" "$VIEWRULES" "$FURNITURELOOKS" |
      "$PY" -B -c 'import json,os,sys
sys.path.insert(0, sys.argv[1])
from make_params import exploration_params, transit_replan_mode
args = json.load(sys.stdin)
over=json.loads(os.environ["TB4_AUTOPILOT_PARAMS"])
args.update({k:over.get(k,v) for k,v in dict(phone_gate=False,size_agnostic=False,marker_size_min=.15,marker_size_max=.25,raised_costmap=False,raised_min_z=.30).items()})
if "reverse_scan_guard" in over:
    if type(over["reverse_scan_guard"]) is not bool:
        raise SystemExit("reverse_scan_guard must be a boolean")
    args["reverse_scan_guard"] = over["reverse_scan_guard"]
args["mac_view_advisor"] = os.environ.get("TB4_MAC_ADVISOR") == "1"
args["motion_published_retry"] = over.get("motion_published_retry", False)
args["transit_replan"] = transit_replan_mode(over.get("clutter_navigation", False))
args["research_profile"] = os.environ.get("TB4_RESEARCH_PROFILE") or ""
args["nav2_stack"] = os.environ.get("TB4_NAV2_STACK") or "default"
try:
    args["inflation_radius"] = float(os.environ.get("TB4_INFLATION_RADIUS", 0.175))
except ValueError:
    args["inflation_radius"] = 0.175
for key in (
    "tsp_exploration", "tsp_frontier_only", "irls_marker_fusion",
    "frontier_split_span", "scan_dwell", "scan_goal_clearance",
    "goal_prefilter", "tiered_soft_fallback",
    "tier1_raised_clearance_m", "raised_clearance_max_z",
):
    if key in over:
        args[key] = over[key]
args.update(exploration_params(over))
args["rear_cable_filter"] = (os.environ.get("TB4_WIRED") == "1" and os.environ.get("TB4_REAR_CABLE_FILTER", "1") != "0")
args["backup_safety_lease"] = (os.environ.get("TB4_WIRED") == "1" and os.environ.get("TB4_BACKUP_OVERRIDE", "1") != "0")
print(json.dumps(args))' "$DEMO" > "$RUN/run_args.json"
    # 2026-12-12: keep the complete explorer parameter set and the TB4_* launch environment of every run
    # (run_args.json above lists only a subset) so field runs can be replayed and compared with the sim arm.
    printf '%s\n' "$TB4_AUTOPILOT_PARAMS" > "$RUN/autopilot_params.json"
    env | grep -E '^TB4_' | sort > "$RUN/tb4_env.txt" || true
    $PRIOR && echo "DEVELOPMENT MODE: mirror/glass treated as walls via the 11-06 map (scan wall: $SCANWALL, scope: $SCOPE). Not for the final demo."
    # The Python glob includes perimeter.py and furniture_ends.py on every run.
    ( cd "$DEMO" && sha256sum sil/render.py ../ws/osp_tb4/*.py ../ws/autopilot_package/*.py *.py *.bash *.sh *.xml *.rviz base/* wireless/* 2>/dev/null > "$RUN/source_sha256.txt" ) || true
    setsid ros2 launch "$DEMO/demo.launch.py" run_dir:="$RUN" full_speed:="$FULL" accept_no_cliff:="$ACCEPT" speed:="$SPEED" max_angular:="$MAXW" \
      time_limit:="$LIMIT" camera_transport:="$CAMERA" rgb_topic:="$RGB" depth_topic:="$DEPTH" \
      camera_info_topic:="$INFO" rviz:="$RVIZ" record:="$RECORD" manual_arm:="$MANUAL" \
      cmd_topic:="$CMD_TOPIC" target_count:="$TARGETS" scan_angular:="$SCANW" prior_room:="$PRIOR" room_scope:="$SCOPE" scan_wall:="$SCANWALL" view_rules:="$VIEWRULES" \
      > "$RUN/launch.log" 2>&1 < /dev/null &
    echo $! > "$RUNS/current.pid"
    echo "Started: $RUN (log: $RUN/launch.log). Waiting for SLAM map and Nav2..."
    if "$PY" "$DEMO/wait_ready.py" "${TB4_READY_TIMEOUT:-90}"; then
      # Refresh an existing dashboard after the new ROS graph is ready.
      systemctl --user try-restart tb4-field-dashboard.service 2>/dev/null || true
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
      for _ in $(seq 1 80); do kill -0 "$PID" 2>/dev/null || break; sleep 0.5; done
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
    sed -n '2,11p' "$0" ;;
esac
