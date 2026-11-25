#!/usr/bin/env bash
# Install woo_solution on macOS (Apple silicon) with ROS 2 Jazzy from RoboStack (pixi). Mirrors install_laptop.sh.
#   bash install_mac.sh
# Puts the pixi env in ~/tb4_demo/macos, builds ~/tb4_demo_ws, copies demo/ and field.sh to ~/tb4_demo.
# Nothing on the robot or in this Mac's network settings is changed (see `field.sh net` for the address step).
set -eo pipefail
BUNDLE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
[ "$(uname -s)" = Darwin ] || { echo "macOS only; use install_laptop.sh on Ubuntu." >&2; exit 2; }
[ "$(uname -m)" = arm64 ] || echo "warning: tested on Apple silicon (arm64) only"
command -v pixi >/dev/null || { command -v brew >/dev/null && brew install pixi; } \
  || { echo "pixi is required: https://pixi.sh (or: brew install pixi)" >&2; exit 2; }
ENVDIR="$HOME/tb4_demo/macos"; WS="$HOME/tb4_demo_ws"
mkdir -p "$ENVDIR" "$WS/src" "$HOME/tb4_demo"
cp "$BUNDLE/macos/pixi.toml" "$ENVDIR/"
[ -f "$BUNDLE/macos/pixi.lock" ] && cp "$BUNDLE/macos/pixi.lock" "$ENVDIR/"
mkdir -p "$ENVDIR/jepa_view"
cp -R "$BUNDLE/macos/jepa_view/." "$ENVDIR/jepa_view/"
cp "$BUNDLE"/macos/fastdds_*.xml "$ENVDIR/"   # Fast DDS on macOS: UDP only, socket buffers (demo_env.bash, field.sh)
pixi install --manifest-path "$ENVDIR/pixi.toml"
rm -rf "$WS/src/osp_tb4" "$WS/src/autopilot_package" "$WS/src/raised_snapshot_layer"
cp -R "$BUNDLE/ws_src/osp_tb4" "$BUNDLE/ws_src/autopilot_package" "$BUNDLE/demo/raised_snapshot_layer" "$WS/src/"
( cd "$WS" && pixi run --manifest-path "$ENVDIR/pixi.toml" colcon build )   # conda setuptools has no develop --editable
rm -rf "$HOME/tb4_demo/demo"
cp -R "$BUNDLE/demo" "$HOME/tb4_demo/demo"
bash "$BUNDLE/demo/stage_route_fixture.bash" "$BUNDLE" "$HOME/tb4_demo/demo"
chmod +x "$HOME/tb4_demo/demo/demo.sh" "$HOME/tb4_demo/demo/macos_bin/setsid"
for f in field.sh sim_mac.sh fastdds_wired_peers.xml; do if [ -f "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$HOME/tb4_demo/$f"; fi; done
mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
if ! grep -qsE '^[[:space:]]*Host[[:space:]]+(.*[[:space:]])?tb4([[:space:]]|$)' "$HOME/.ssh/config"; then
  printf '\n# TurtleBot4 robot (added by install_mac.sh)\nHost tb4\n  HostName 192.168.185.3\n  User ubuntu\n' >> "$HOME/.ssh/config"
  chmod 600 "$HOME/.ssh/config"; echo "Added SSH alias 'tb4' (ubuntu@192.168.185.3) to ~/.ssh/config."
fi
( export TB4_WS="$WS"; source "$HOME/tb4_demo/demo/demo_env.bash"
  python -c 'import cv2, osp_tb4.core, autopilot_package.autopilot; cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL); print("workspace import OK")' )
echo "Installed. Plug the USB LAN into the Mac (release it from any VM), then: bash ~/tb4_demo/field.sh net"
