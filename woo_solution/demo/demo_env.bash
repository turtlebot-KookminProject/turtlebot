# Source in every demo terminal (demo.sh does it automatically).
# Real robot (course LAN): defaults below. VM software test: TB4_DOMAIN=93 TB4_DISCOVERY_RANGE=LOCALHOST.
: "${TB4_DOMAIN:=0}"                      # must equal the robot's ROS_DOMAIN_ID
: "${TB4_RMW:=rmw_fastrtps_cpp}"          # course setting; robot and laptop must match
: "${TB4_DISCOVERY_RANGE:=SUBNET}"
if [ -z "${TB4_WS:-}" ]; then
  for candidate in "$HOME/tb4_demo_ws" "$HOME/tb4_notebook_mission_ws"; do
    if [ -f "$candidate/install/setup.bash" ]; then TB4_WS="$candidate"; break; fi
  done
fi
if [ "$(uname -s)" = Darwin ]; then
  # macOS: ROS 2 Jazzy from the RoboStack pixi env that install_mac.sh made in ~/tb4_demo/macos.
  : "${TB4_PIXI_MANIFEST:=$HOME/tb4_demo/macos/pixi.toml}"
  if [ -z "${TB4_PIXI_ACTIVE:-}" ]; then
    shopt -s extglob   # bash completions in the env use @(...) patterns
    eval "$(pixi shell-hook --manifest-path "$TB4_PIXI_MANIFEST" --shell bash)" || {
      echo "pixi ROS env not found ($TB4_PIXI_MANIFEST); run install_mac.sh first" >&2; return 1 2>/dev/null || exit 1; }
    export TB4_PIXI_ACTIVE=1
  fi
  _tb4_shims="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/macos_bin"   # setsid
  case ":$PATH:" in *":$_tb4_shims:"*) ;; *) export PATH="$_tb4_shims:$PATH" ;; esac
  : "${TB4_DEMO_PYTHON:=$CONDA_PREFIX/bin/python}"
else
  source /opt/ros/jazzy/setup.bash
fi
if [ -z "${TB4_WS:-}" ] || [ ! -f "$TB4_WS/install/setup.bash" ]; then
  echo "osp_tb4/autopilot_package workspace not found; run install_laptop.sh first" >&2
  return 1 2>/dev/null || exit 1
fi
source "$TB4_WS/install/setup.bash"
unset ROS_DISCOVERY_SERVER FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE \
      ROS_LOCALHOST_ONLY ROS_STATIC_PEERS CYCLONEDDS_URI
[ -n "${TB4_CYCLONEDDS_URI:-}" ] && export CYCLONEDDS_URI="$TB4_CYCLONEDDS_URI"   # wireless: loopback-only Cyclone
[ -n "${TB4_STATIC_PEERS:-}" ] && export ROS_STATIC_PEERS="$TB4_STATIC_PEERS"   # cable through a VM bridge: multicast discovery found no robot topic (2026-11-20)
[ -n "${TB4_FASTDDS_PROFILE:-}" ] && export FASTRTPS_DEFAULT_PROFILES_FILE="$TB4_FASTDDS_PROFILE"   # cable plugged in after the robot booted: unicast discovery ports of robot participants 0-39
export TB4_WS ROS_DOMAIN_ID="$TB4_DOMAIN" RMW_IMPLEMENTATION="$TB4_RMW" ROS2CLI_NO_DAEMON=1
export ROS_AUTOMATIC_DISCOVERY_RANGE="$TB4_DISCOVERY_RANGE"
export TB4_DEMO_PYTHON="${TB4_DEMO_PYTHON:-/usr/bin/python3}"
