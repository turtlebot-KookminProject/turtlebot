#!/usr/bin/env bash
# Run just the ROS transport and metric advisor in the mission's environment.
set -eo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
deploy="$(cd -- "$here/../.." && pwd)"
if [[ ${1:-} == --simulation ]]; then
  shift
  export TB4_DOMAIN="${TB4_DOMAIN:-193}" TB4_DISCOVERY_RANGE=LOCALHOST
  unset TB4_STATIC_PEERS TB4_FASTDDS_PROFILE TB4_WIRED
else
  export TB4_WIRED=1 TB4_STATIC_PEERS="${TB4_STATIC_PEERS-192.168.185.3}"
  export TB4_FASTDDS_PROFILE="${TB4_FASTDDS_PROFILE-$deploy/fastdds_wired_peers.xml}"
fi
source "${TB4_JEPA_ROS_ENV:-$deploy/demo/demo_env.bash}" >&2
if [[ ${TB4_JEPA_USE_SIM_TIME:-0} == 1 ]]; then
  set -- "$@" --ros-args -p use_sim_time:=true
fi
exec "${TB4_DEMO_PYTHON:-/usr/bin/python3}" -B -u "$here/vm_bridge.py" "$@"
