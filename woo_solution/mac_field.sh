#!/usr/bin/env bash
# Mac client only. No ROS/DDS or SSH shell arguments from the caller.
set -eu
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if (( $# != 1 )); then
  echo 'usage: mac_field.sh dashboard|start|start-real|go|abort|stop|estop|release|undock|cam|status|test-sound' >&2
  exit 2
fi
exec python3 -B demo/mac_dashboard.py "$1"
