#!/usr/bin/env bash
set -e
source /opt/ros/jazzy/setup.bash
source "$HOME/tb4_notebook_mission_ws/install/setup.bash"
export ROS_DOMAIN_ID=92 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS2CLI_NO_DAEMON=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$HOME/tb4_demo/sil"
export ROS_LOG_DIR="$PWD/ros_logs"
stop_sim() { kill -INT -- "-$sim" 2>/dev/null || true; wait "$sim" || true; }
cleanup() { [ -z "${det:-}" ] || kill -INT -- "-$det" 2>/dev/null || true; [ -z "${sim:-}" ] || kill -INT -- "-$sim" 2>/dev/null || true; }
trap cleanup EXIT
setsid nohup ros2 launch ./sil.launch.py log_dir:="$PWD/log_default_final" > launch_final.log 2>&1 < /dev/null & sim=$!
sleep 4
# acceptance.py reads the live process metadata through this override.
SIL_TEST_LOG=log_default_final python3 acceptance.py > evidence/acceptance_stdout.txt
stop_sim; sim=''
for scenario in near far; do
  if [ "$scenario" = near ]; then x=1.7; else x=2.88; fi
  setsid nohup ros2 run osp_tb4 aruco_depth --ros-args -p output_dir:="$PWD/det_${scenario}_final" -r /oakd/rgb/preview/image_raw:=/oakd/rgb/image_raw > "detector_${scenario}_final.log" 2>&1 < /dev/null & det=$!
  sleep 2
  setsid nohup ros2 launch ./sil.launch.py log_dir:="$PWD/log_${scenario}_final" "start:=$x 7.3 3.141592653589793" > "launch_${scenario}_final.log" 2>&1 < /dev/null & sim=$!
  sleep 19
  if [ "$scenario" = near ]; then python3 capture.py; fi
  kill -INT -- "-$det"; wait "$det" || true; det=''
  stop_sim; sim=''
done
python3 summarize.py
