#!/usr/bin/env bash
set -e
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
if [[ -z "${GZ_PARTITION:-}" && -f "$PROJECT_ROOT/results/.gazebo_session.json" ]]; then
  GZ_PARTITION="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["partition"])' "$PROJECT_ROOT/results/.gazebo_session.json")"
  export GZ_PARTITION
fi
export GZ_IP="${GZ_IP:-127.0.0.1}"
if [[ "${1:-}" == "--top" ]]; then
  exec python3 "$PROJECT_ROOT/scripts/set_top_view.py"
fi
echo 'Gazebo 카메라를 TurtleBot4로 이동합니다.'
gz service -s /gui/move_to --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean \
  --timeout 5000 --req 'data: "turtlebot4"'
if [[ "${1:-}" == "--follow" ]]; then
  gz service -s /gui/follow --reqtype gz.msgs.StringMsg --reptype gz.msgs.Boolean \
    --timeout 5000 --req 'data: "turtlebot4"'
fi
