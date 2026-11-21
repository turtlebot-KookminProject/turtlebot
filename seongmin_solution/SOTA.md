# SOTA 탐색 정책과 실행 안내

## 개선점

- **외벽 정합과 실내 SLAM** — 라이다로 새 지도를 만들고, 실측 스튜디오에서는 관측한 외벽이 저장 지도와 일치할 때 고정 외벽을 합친다. 실내 장애물과 빈 공간은 이번 주행의 센서로 파악한다.
- **지도 전역 순회** — 최대 12개 목표 중 최대 4개를 안전하게 도달할 수 있는 자유 공간에 배정한다. 최근접 이동 궤적에서 먼 후보를 우선하고, 나머지 카메라 관측 목표와 함께 격자 이동 비용으로 순서를 정한다. 관측 목표를 여러 번 수락한 뒤에는 남은 미탐색 경계도 확인한다. 먼 경계에 도착하면 근처 카메라 목표를 최대 2개 처리하고 다음 지역으로 넘어간다.
- **재방문 비용** — 지나온 궤적 양옆 5m까지 가우시안 감쇠(표준편차 약 1.67m), 확정 마커 주변 3m까지 약한 선형 감쇠를 적용한다. 비용은 탐색 목표와 순회 순서에 반영되고, 목표까지의 주행과 충돌 회피는 Nav2가 맡는다.
- **작은 ArUco 재관측** — 11px 이상인 검출은 RGB-D 위치 추정에 사용한다. 작은 마커에서 같은 ID가 서로 다른 연속 프레임 2장에 읽히면 접근 후보로 쓴다. ID를 못 읽은 작은 표식도 깊이로 같은 위치가 3프레임에 확인되면 카메라 탐색 단계에서 가까이 가서 다시 본다. 정답 좌표는 시뮬레이터 비교와 화면 표시에만 사용한다.
- **확정 즉시 RGB 저장** — 마커 ID와 위치를 확정하고 네 모서리가 모두 화면 안에 있으면 첫 유효 RGB 프레임을 저장한다. 최소 촬영 거리, 정면 각도, 정지 시간은 저장 조건에서 제외했다. 얻을 수 있는 품질 수치는 사진의 JSON에 기록한다.

같은 책상 배치에서 `ex081_r`은 8분 18초에 수동 중단할 때 3개 확정·1개 저장이었다. 즉시 저장 정책을 적용한 `ex082_r`은 **7분 00초에 3개 확정·3개 저장**으로 자동 종료했다. 이는 Gazebo 결과이며, 이 버전의 실물 완주 성능은 아직 검증하지 않았다.

## 공통 준비

Ubuntu 24.04 및 ROS 2 Jazzy를 사용한다. 패키지 설치 목록은 [README](README.md#설치와-빌드)를 참고한다. 아래 명령은 저장소 루트에서 시작한다.

```bash
cd seongmin_solution
source /opt/ros/jazzy/setup.bash
(cd ros2_ws && colcon build --symlink-install --packages-select osp_exploration)
source ros2_ws/install/setup.bash
```

## Gazebo 시뮬레이션 실행

**책상 15개, 의자 없음, 책상 다리에 3.4cm 마커 3개**를 배치한 `ex082_r` 환경이다. 기본 제한은 실제 경과시간 600초다.

```bash
./scripts/run_mission.sh --desk-legs wall_prior:=true drive_by_search:=true \
  revisit_weight:=1.0 coverage_dispersion_weight:=0.0 max_sim_speed:=true
```

장애물·마커·출발 자세가 다른 랜덤 환경을 쓰려면 `--desk-legs`를 `--random`으로 바꾼다. 한 변 3.8cm로 고정하고 시드를 모두 지정하는 예시는 다음과 같다.

```bash
MARKER_SIZE_M=.038 MARKER_SEED=2026112162 SPAWN_SEED=2026112163 \
  ./scripts/run_mission.sh --random 2026112161 wall_prior:=true \
  drive_by_search:=true revisit_weight:=1.0 coverage_dispersion_weight:=0.0 max_sim_speed:=true
```

RGB와 RViz 영상 및 시뮬레이터 정답 오버레이까지 기록하려면 위 시뮬 명령에 `auto_start:=false`를 추가하고, ROS 환경을 동일하게 설정한 별도 터미널에서 기록기를 켠다. 기록기가 준비 상태를 확인한 뒤 시작 서비스를 호출한다.

```bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python3 scripts/record_rgb_run.py --no-start &
python3 scripts/record_full_run.py
wait
```

또 다른 터미널에서 `python3 scripts/rollout_viewer.py results --latest --serve`를 실행하면 [실시간 지도](http://127.0.0.1:8776/)가 열린다. 녹화 도구 설치와 종료 후 MP4 변환 방법은 [README의 Gazebo 실시간 텔레메트리](README.md#gazebo-실시간-텔레메트리)를 참고한다.

## 실제 TurtleBot4 주행

1. **정지 상태에서 연결한다.** 공식 TurtleBot4 bringup을 켜고, 로봇과 노트북의 ROS 도메인 및 discovery 설정을 맞춘다. 노트북에서 `ros2 topic list -t`와 `ros2 topic info /cmd_vel --verbose`로 `/scan`, `/odom`, 카메라, 속도 명령 타입과 중복 발행자를 확인한다. 출발 위치에서 새 SLAM 원점을 잡을 때까지 로봇을 움직이지 않는다.
2. **카메라 토픽을 확인한다.** 아래 변수에 실제 토픽을 대입한다. Depth는 RGB 픽셀 격자에 정합돼 있어야 하며 CameraInfo는 해당 RGB용이어야 한다.

```bash
RGB_TOPIC='/실제_RGB_토픽'
DEPTH_TOPIC='/실제_정합_Depth_토픽'
INFO_TOPIC='/실제_CameraInfo_토픽'
python3 scripts/check_robot_ready.py \
  --rgb "$RGB_TOPIC" --depth "$DEPTH_TOPIC" --info "$INFO_TOPIC"
```

이미 정합된 raw RGB-D에 왜곡 계수가 있다면 진단에 `--rectify-registered-rgbd`, 실행에는 `rectify_registered_rgbd:=true`를 추가한다. 이 옵션은 왜곡을 보정하며 별도 카메라 좌표계의 depth를 RGB에 등록하는 작업은 드라이버에서 해야 한다. `sensor_transport_ready`의 상세 항목과 영상 겹침을 직접 확인한다.

3. **실기를 수동 시작 모드로 준비한다.** `TwistStamped` 입력이면 아래 그대로, `Twist`면 `stamped_output:=false`로 바꾼다. 실측 스튜디오 외벽을 활용할 때만 `wall_prior:=true`를 추가한다.

```bash
ros2 launch osp_exploration stack.launch.py \
  use_sim_time:=false auto_start:=false dashboard:=true stamped_output:=true \
  rgb_topic:="$RGB_TOPIC" depth_topic:="$DEPTH_TOPIC" camera_info_topic:="$INFO_TOPIC" \
  drive_by_search:=true revisit_weight:=1.0 coverage_dispersion_weight:=0.0 \
  "output_dir:=$PWD/results"
```

[실기 대시보드](http://127.0.0.1:8771/)는 출발 전에도 볼 수 있다. 실기 Nav2의 전진 목표는 0.46m/s, 회전 상한은 1.90rad/s이며 실제 속도는 차체 자체 제한과 장애물 근처 감속에 따라 낮아질 수 있다.

4. **현장에서 출발·정지한다.** 같은 ROS 설정의 별도 터미널에서 상태와 준비 메시지를 확인하고, 현장 감시자가 주행 공간을 확인한 뒤 시작한다.

```bash
ros2 topic echo /mission/status --once
ros2 service call /mission/start std_srvs/srv/Trigger '{}'
```

중간에 종료하고 저장하려면 `ros2 service call /mission/stop std_srvs/srv/Trigger '{}'`를 실행한다. 현재 결과만 저장하려면 같은 명령에서 `stop`을 `save`로 바꾼다. 촬영 3개 완료 또는 제한시간 도달 시 자동으로 정지하고 저장한다. 지도·마커 좌표·RGB는 시작 응답이나 상태 메시지의 `output_dir` 아래에 저장된다. [실기 연결과 대시보드 상세 안내](README.md#실제-turtlebot4-연결과-주행)
