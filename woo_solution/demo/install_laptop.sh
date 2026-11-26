#!/usr/bin/env bash
# Install the demo on an Ubuntu 24.04 + ROS 2 Jazzy laptop (Parallels VM or a teammate's native laptop).
# Run from the extracted bundle directory:   bash install_laptop.sh [--wired IFACE] [--no-apt]
#   --wired IFACE : also create the course LAN profile 'tb4-wired' (192.168.185.5/24, multicast route) on IFACE
# Nothing on the robot is changed. Existing workspaces are left untouched.
set -eo pipefail
BUNDLE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONF=/etc/sysctl.d/60-tb4-dds-rmem.conf
if [[ $# == 1 && $1 == --uninstall-wired ]]; then
  sudo rm -f -- "$CONF"  # Persistence only; do not guess the previous live values.
  exit 0
fi
WIRED=""; APT=true
while [ $# -gt 0 ]; do
  case "$1" in
    --wired) [[ -n ${2:-} && $2 != -* ]] || exit 2; WIRED="$2"; shift 2 ;;
    --no-apt) APT=false; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
. /etc/os-release
[ "$VERSION_ID" = "24.04" ] || echo "warning: tested on Ubuntu 24.04 only (found $VERSION_ID)"
[ -f /opt/ros/jazzy/setup.bash ] || { echo "ROS 2 Jazzy is not installed (/opt/ros/jazzy)." >&2; exit 2; }
if $APT; then
  sudo apt-get update
  sudo apt-get install -y ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox \
    ros-jazzy-turtlebot4-desktop ros-jazzy-irobot-create-msgs ros-jazzy-rmw-fastrtps-cpp \
    ros-jazzy-image-transport-plugins ros-jazzy-cv-bridge ros-jazzy-rviz2 \
    build-essential cmake ethtool python3-opencv python3-yaml python3-colcon-common-extensions
fi
python3 -c 'import cv2; cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)' \
  || { echo "OpenCV without the aruco module; install python3-opencv from Ubuntu 24.04." >&2; exit 2; }
WS="$HOME/tb4_demo_ws"
mkdir -p "$WS/src" "$HOME/tb4_demo"
rm -rf "$WS/src/osp_tb4" "$WS/src/autopilot_package" "$WS/src/raised_snapshot_layer"
cp -r "$BUNDLE/ws_src/osp_tb4" "$BUNDLE/ws_src/autopilot_package" "$BUNDLE/demo/raised_snapshot_layer" "$WS/src/"
( set +u; source /opt/ros/jazzy/setup.bash; cd "$WS" && colcon build --symlink-install )
rm -rf "$HOME/tb4_demo/demo"
cp -r "$BUNDLE/demo" "$HOME/tb4_demo/demo"
bash "$BUNDLE/demo/stage_route_fixture.bash" "$BUNDLE" "$HOME/tb4_demo/demo"
mkdir -p "$HOME/tb4_demo/macos/jepa_view"
cp -R "$BUNDLE/macos/jepa_view/." "$HOME/tb4_demo/macos/jepa_view/"
chmod +x "$HOME/tb4_demo/demo/demo.sh"
for f in field.sh fastdds_wired_peers.xml; do if [ -f "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$HOME/tb4_demo/$f"; fi; done
# Robot SSH alias used by field.sh/session.bash (`ssh tb4`). Added only when this account has none.
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if ! grep -qsE '^[[:space:]]*Host[[:space:]]+(.*[[:space:]])?tb4([[:space:]]|$)' "$HOME/.ssh/config"; then
  printf '\n# TurtleBot4 robot (added by install_laptop.sh)\nHost tb4\n  HostName 192.168.185.3\n  User ubuntu\n' >> "$HOME/.ssh/config"
  chmod 600 "$HOME/.ssh/config"
  echo "Added SSH alias 'tb4' (ubuntu@192.168.185.3) to ~/.ssh/config."
fi
if [ -n "$WIRED" ]; then
  printf '%s\n' 'net.core.rmem_max = 4194304' 'net.core.rmem_default = 4194304' 'net.core.wmem_max = 4194304' 'net.core.wmem_default = 4194304' | sudo tee "$CONF" >/dev/null
  sudo sysctl -p "$CONF"
  if nmcli -t -f NAME con show | grep -qx tb4-wired; then
    echo "NetworkManager profile tb4-wired already exists; left unchanged."
  else
    sudo nmcli con add type ethernet ifname "$WIRED" con-name tb4-wired \
      ipv4.method manual ipv4.addresses 192.168.185.5/24 ipv4.never-default yes \
      ipv4.routes "224.0.0.0/4" ipv6.method disabled
  fi
fi
( set +u; export TB4_WS="$WS"; source "$HOME/tb4_demo/demo/demo_env.bash"
  python3 -c 'import osp_tb4.core, autopilot_package.autopilot; print("workspace import OK")' )
echo "Installed. With the LAN cable in: bash ~/tb4_demo/field.sh net, then ssh-copy-id tb4 once"
echo "(robot password from the team), then bash ~/tb4_demo/field.sh link."
