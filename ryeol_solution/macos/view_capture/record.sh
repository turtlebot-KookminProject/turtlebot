#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
: "${AMENT_PREFIX_PATH:=$HOME/tb4_demo/macos/.pixi/envs/default}"
export AMENT_PREFIX_PATH
exec "$HOME/tb4_demo/macos/.pixi/envs/default/bin/ros2" bag record \
  -s mcap -o "${1:?supply a new bag directory}" --disable-keyboard-controls \
  --qos-profile-overrides-path "$here/record_qos.yaml" --topics \
  /oakd/stereo/image_raw /oakd/rgb/camera_info /oakd/rgb/image_raw/compressed \
  /scan /tf /tf_static /mission/status /demo/mac_compact_objects \
  /demo/mac_object_viewpoint /demo/mac_object_viewpoint/path
