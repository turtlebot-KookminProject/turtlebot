#!/usr/bin/env bash
# One unattended SIL trial of the real demo stack (VM only).
#   bash sil_trial.sh TAG WORLD_JSON [demo.sh start options...]
# Pass simulator flags via TB4_SIL_ARGS (sil_args in dev_batch.py), e.g.
#   TB4_SIL_ARGS='--seed 1 --depth-holes passive' bash sil_trial.sh TAG WORLD_JSON
# Uses ROS domain 93 on localhost; writes everything under ~/tb4_demo/sil_runs/TAG/.
set -eo pipefail
TAG="$1"; WORLD="$2"; shift 2
SIL="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEMO="${TB4_DEMO_DIR:-$HOME/tb4_demo/demo}"
export TB4_DOMAIN="${TB4_DOMAIN:-93}" TB4_DISCOVERY_RANGE=LOCALHOST
export TB4_DEMO_RUNS="${TB4_SIL_RUNS:-$HOME/tb4_demo/sil_runs}/$TAG"
mkdir -p "$TB4_DEMO_RUNS"
export ROS_LOG_DIR="$TB4_DEMO_RUNS/ros_logs"
source "$DEMO/demo_env.bash"
export TB4_SPEED_SIL=1 PYTHONDONTWRITEBYTECODE=1
LIMIT=600
for ((i=1; i<=$#; i++)); do [ "${!i}" = "--time-limit" ] && { j=$((i+1)); LIMIT="${!j}"; }; done
START_ARG=(); [ -n "${TB4_SIL_START:-}" ] && START_ARG=(start:="$TB4_SIL_START")   # newer launch rejects an empty start:=
setsid ros2 launch "$SIL/sil.launch.py" world:="$WORLD" log_dir:="$TB4_DEMO_RUNS/sil" "${START_ARG[@]}" \
  > "$TB4_DEMO_RUNS/sil_launch.log" 2>&1 < /dev/null &
SIL_PID=$!
cleanup() {
  "$DEMO/demo.sh" stop > "$TB4_DEMO_RUNS/stop.log" 2>&1 || true
  kill -INT -- "-$SIL_PID" 2>/dev/null || true
  for _ in $(seq 1 20); do kill -0 "$SIL_PID" 2>/dev/null || break; sleep 0.5; done
  kill -TERM -- "-$SIL_PID" 2>/dev/null || true
}
trap cleanup EXIT
sleep 6
"$DEMO/demo.sh" start --no-rviz "$@" > "$TB4_DEMO_RUNS/start.log" 2>&1
"$DEMO/demo.sh" go > "$TB4_DEMO_RUNS/go.log" 2>&1
RUN="$(readlink -f "$TB4_DEMO_RUNS/current")"
END=$(( $(date +%s) + ${LIMIT%.*} + 90 ))
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 5
  python3 - "$RUN/mission.json" <<'EOF' && break || true
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d.get("state") == "finished" else 1)
EOF
done
sleep 3
cleanup
trap - EXIT
python3 "$SIL/sil_evaluate.py" "$RUN" "$TB4_DEMO_RUNS/sil" > "$TB4_DEMO_RUNS/score.json"
echo "TRIAL_DONE $TAG"
