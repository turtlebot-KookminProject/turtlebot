#!/usr/bin/env bash
set -e
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# Simulator processes communicate only on this machine. Override explicitly if needed.
export GZ_IP="${GZ_IP:-127.0.0.1}"
# A fresh transport partition prevents connecting to a previous server during shutdown.
export GZ_PARTITION="${GZ_PARTITION:-osp_${UID}_$$}"
mkdir -p "$PROJECT_ROOT/results"
python3 - "$PROJECT_ROOT/results/.gazebo_session.json" <<'PYSESSION'
import json,os,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'partition':os.environ['GZ_PARTITION'],'ip':os.environ['GZ_IP']}))
PYSESSION
export ROS_AUTOMATIC_DISCOVERY_RANGE="${ROS_AUTOMATIC_DISCOVERY_RANGE:-LOCALHOST}"
source /opt/ros/jazzy/setup.bash
if [[ ! -f "$PROJECT_ROOT/ros2_ws/install/setup.bash" ]]; then
  cd "$PROJECT_ROOT/ros2_ws"
  colcon build --symlink-install --packages-select osp_exploration
fi
source "$PROJECT_ROOT/ros2_ws/install/setup.bash"
world_path="$PROJECT_ROOT/kookmin_gazebo/worlds/studio_measured_mission.sdf"
scene_name="실측 SLAM 기반 스튜디오 (2026-11-06) + 연습용 마커 3개"
spawn_x=8.0
spawn_y=0.522
spawn_yaw=0.0
scenario_manifest=""
if [[ ! -f "$world_path" ]]; then
  python3 "$PROJECT_ROOT/kookmin_gazebo/scripts/generate_measured_world.py"
fi
read -r spawn_x spawn_y spawn_yaw < <(python3 - "$PROJECT_ROOT/kookmin_gazebo/models/measured_studio_20261106/metadata.json" <<'PYSPAWN'
import json,sys
m=json.load(open(sys.argv[1]));print(*m['spawn_world_xy_yaw'][:3])
PYSPAWN
)
if [[ "${1:-}" == "--practice" ]]; then
  world_path="$PROJECT_ROOT/kookmin_gazebo/worlds/osp_practice.sdf"
  scene_name="작은 합성 테스트 방 (자율주행스튜디오 맵 아님)"
  spawn_x=1.0
  spawn_y=1.0
  shift
elif [[ "${1:-}" == "--desk-legs" ]]; then
  shift
  desktop_world_dir="$PROJECT_ROOT/results/desk_leg_world"
  python3 "$PROJECT_ROOT/kookmin_gazebo/scripts/generate_desk_leg_world.py" --output-dir "$desktop_world_dir"
  world_path="$desktop_world_dir/studio_desk_legs.sdf"
  scenario_manifest="${world_path%.sdf}.json"
  scene_name="실측 책상 배치 + 의자 없음 + 책상 다리 ArUco 3개"
elif [[ "${1:-}" == "--random" ]]; then
  shift
  if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    random_seed="$1"
    shift
  else
    random_seed="$(python3 -c 'import secrets; print(secrets.randbelow(2147483647))')"
  fi
  marker_args=()
  if [[ -n "${SPAWN_SEED:-}" ]]; then marker_args+=(--spawn-seed "$SPAWN_SEED"); fi
  if [[ -n "${MARKER_SEED:-}" ]]; then marker_args+=(--marker-seed "$MARKER_SEED"); fi
  if [[ -n "${MARKER_SIZE_M:-}" ]]; then
    marker_args+=(--marker-size-m "$MARKER_SIZE_M")
  elif [[ -n "${MARKER_SCALE_MIN:-}" ]]; then marker_args+=(--marker-scale-min "$MARKER_SCALE_MIN" --marker-scale-max "${MARKER_SCALE_MAX:-1}"); fi
  python3 "$PROJECT_ROOT/kookmin_gazebo/scripts/generate_random_world.py" --seed "$random_seed" "${marker_args[@]}"
  world_path="$PROJECT_ROOT/kookmin_gazebo/worlds/random_studio_seed_${random_seed}.sdf"
  scenario_manifest="${world_path%.sdf}.json"
  scene_name="기존 벽 + 랜덤 장애물/표면 부착 ArUco (seed=$random_seed)"
  read -r spawn_x spawn_y spawn_yaw < <(python3 - "$scenario_manifest" <<'PYRANDOMSPAWN'
import json,sys
print(*json.load(open(sys.argv[1]))['spawn_world_xy_yaw'][:3])
PYRANDOMSPAWN
)
elif [[ "${1:-}" == "--legacy" ]]; then
  world_path="$PROJECT_ROOT/kookmin_gazebo/worlds/kookmin_mission.sdf"
  scene_name="기존 도면/사진 추정 스튜디오 (실측 재구축 전)"
  spawn_x=8.0
  spawn_y=0.522
  shift
fi
python3 - "$PROJECT_ROOT/results/.gazebo_session.json" "$world_path" "$scenario_manifest" <<'PYWORLD'
import json,sys,xml.etree.ElementTree as E
from pathlib import Path
p=Path(sys.argv[1]);d=json.loads(p.read_text());d['world_path']=sys.argv[2]
if sys.argv[3]:d['scenario_manifest']=sys.argv[3]
e=E.parse(sys.argv[2]).find('./world/gui/plugin/camera_pose')
if e is not None:d['camera_pose']=[float(x) for x in e.text.split()]
p.write_text(json.dumps(d))
PYWORLD
printf '실행할 환경: %s\n' "$scene_name"
exec ros2 launch osp_exploration sim.launch.py "world:=$world_path" "x:=$spawn_x" "y:=$spawn_y" "yaw:=$spawn_yaw" "output_dir:=$PROJECT_ROOT/results" "$@"
