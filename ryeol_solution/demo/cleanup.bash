#!/usr/bin/env bash
# Pre-run cleanup on the Ubuntu VM/laptop: stop this user's leftover processes that are not part of a run.
#   cleanup.bash            stop leftovers (field.sh start/start-real and session.bash mission run this first)
#   cleanup.bash --dry-run  only list what would be stopped
# Targets: ROS 2 CLI calls left hanging (ros2 service/topic/action/node/param/bag), ros2 daemons, our check tools
# (wired_check, camera_check, wireless_check, preflight) and a stray RViz. 2026-11-20: a hung `ros2 service call
# /mission/abort` and check tools from earlier attempts were still running when the next run started.
# Never touched: a running demo stack (the whole cleanup is skipped), /demo/estop publishers, `ros2 launch`, `ros2 run`,
# the wireless session units
# (bridges, tunnels, dashboard) and processes of other users. The robot side is robot_demo.bash trim.
set -o pipefail
RUNS="${TB4_DEMO_RUNS:-$HOME/tb4_demo/runs}"
DRY=0; [[ ${1:-} == --dry-run ]] && DRY=1
LEFTOVER_RE='bin/ros2 (service|topic|action|node|param|bag) |ros2cli\.daemon|_ros2_daemon|/(wired_check|camera_check|wireless_check|preflight)\.py( |$)|/rviz2/rviz2( |$)'

if [ -f "$RUNS/current.pid" ] && kill -0 "$(cat "$RUNS/current.pid")" 2>/dev/null; then
  echo "cleanup: a demo stack is running ($(readlink "$RUNS/current" 2>/dev/null)); nothing was stopped."
  exit 0
fi

# Our own ancestors (field.sh, session.bash, an ssh shell) must never match, whatever their command line says.
keep=" $$ "; p=$PPID
while [[ $p =~ ^[0-9]+$ ]] && [ "$p" -gt 1 ]; do keep+="$p "; p="$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')"; done
pids=()
while read -r pid args; do
  [[ -z $pid || $keep == *" $pid "* ]] && continue
  [[ $args == *" /demo/estop "* ]] && continue  # never cut an emergency stop or release in flight
  pids+=("$pid"); echo "cleanup: ${args:0:150}"
done < <(if [ "$(uname -s)" = Darwin ]; then pgrep -u "$(id -u)" -l -f -- "$LEFTOVER_RE"   # macOS -a = ancestors
          else pgrep -u "$(id -u)" -a -f -- "$LEFTOVER_RE"; fi)

if [ ${#pids[@]} = 0 ]; then echo "cleanup: no leftover processes"; exit 0; fi
[ "$DRY" = 1 ] && { echo "cleanup: dry run, ${#pids[@]} process(es) left running"; exit 0; }
kill -INT "${pids[@]}" 2>/dev/null
alive=()
for _ in 1 2 3 4 5 6; do
  alive=(); for pid in "${pids[@]}"; do kill -0 "$pid" 2>/dev/null && alive+=("$pid"); done
  [ ${#alive[@]} = 0 ] && break; sleep 0.5
done
[ ${#alive[@]} -gt 0 ] && kill -TERM "${alive[@]}" 2>/dev/null
echo "cleanup: stopped ${#pids[@]} process(es)"
exit 0
