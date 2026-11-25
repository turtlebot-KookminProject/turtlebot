# OSP Final Project: 미지 공간 탐색과 ArUco 목표물 찾기

[최신 SOTA 정책과 시뮬레이션·실기 실행 안내](SOTA.md)

`OSP_final_project.pdf`의 2~4, 8쪽에 맞춘 ROS 2 Jazzy / Gazebo Harmonic 실험 프로젝트입니다. TurtleBot4 Standard 모델로 지도를 만들며 이동하고, 미공개 ID·크기의 ArUco 목표물 3개를 RGB-D 영상으로 찾아 지도에 표시하고 저장합니다. 제한시간 기본값은 **실제 경과시간 600초**입니다.

2026-11-10 책상·의자 기준 배치: 미관측 구역 우선 탐색과 TF 시각 보완 후 **6분 47초에 마커 3개 정면 RGB 저장 완료**. [기준 배치 롤아웃·MP4·검증 결과](results/rollouts/20261110_coverage_final/README.md).

실험 결과는 `results/ex001`부터 시간순으로 정리했습니다. [전체 실험 목록](results/README.md). 새 실행도 다음 번호에 자동 저장됩니다.

랜덤 장애물·크기가 다른 벽/장애물 부착 마커 실험은 `./scripts/run_mission.sh --random`으로 실행합니다. [랜덤 환경·재현 시드·검증](docs/reviews/random_studio_20261110/README.md). 이후 실험은 `ex029_r`부터 이어집니다.

## 빠른 실행

**우리가 만든 자율주행스튜디오 맵을 열려면 `--practice` 없이 실행합니다.** `--practice`는 작은 합성 테스트 방으로 바꾸는 옵션입니다.

`seongmin_solution` 디렉터리에서 다음 명령을 실행합니다. 첫 실행 시 ROS 패키지를 자동 빌드합니다.


```bash
# 실측 지도 보정 스튜디오 + 연습용 목표물 3개 + TurtleBot4 + SLAM + Nav2 + RViz
cd "/home/asm/바탕화면/운체실/turtlebot_project/seongmin_solution"
./scripts/run_mission.sh

# SLAM 지도와 TF가 준비되면 자동으로 탐색을 시작합니다.
# 과제 시연처럼 시작 신호를 직접 주려면:
./scripts/run_mission.sh auto_start:=false
# 별도 터미널에서:
source /opt/ros/jazzy/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
ros2 service call /mission/start std_srvs/srv/Trigger '{}'
```

Gazebo는 로봇 생성이 끝난 뒤 고정 탑뷰로 열립니다. 기본 환경은 2026-11-06 실측 지도를 직선 벽과 책상·의자로 재구성한 월드입니다. [재구성 기준과 검증](docs/reviews/studio_semantic_20261110/README.md)을 참고하십시오. 기존 도면 월드는 `./scripts/run_mission.sh --legacy`로 열 수 있습니다. 시점을 바꾸려면 아래 명령을 사용하십시오.

```bash
python3 scripts/set_top_view.py  # 고정 탑뷰 복원
./scripts/focus_robot.sh          # 로봇으로 카메라 이동
./scripts/focus_robot.sh --follow # 움직이는 로봇 추적
```

실행마다 Gazebo 통신 세션을 분리하며 `focus_robot.sh`는 현재 세션을 자동으로 선택합니다.

RViz에는 `TurtleBot4 Standard` RobotModel 표시도 추가했습니다. 이 표시와 Gazebo의 실제 모델은 서로 다른 화면입니다.

시뮬레이터는 기본적으로 지도와 TF가 준비되면 자동 출발합니다. 준비 중인 이유는 터미널 로그와 `/mission/status`의 `waiting_reason`에 표시됩니다. `auto_start:=false`로 실행한 경우 시작 서비스를 호출해야 합니다. 준비 전에 호출하면 `success: false`와 이유를 반환하므로 잠시 기다린 후 다시 호출하십시오. 실제 로봇용 `stack.launch.py`는 수동 시작을 유지합니다.

```bash
# 작은 합성 연습실: 실제 장소의 복제라고 주장하지 않는 통합 테스트용 환경
./scripts/run_mission.sh --practice

# 화면 없이 실행. Ogre2/EGL 렌더링이 가능한 그래픽 드라이버가 필요합니다.
./scripts/run_mission.sh --practice headless:=true rviz:=false

# 연습 자동 시작 / 짧은 종료 테스트 (시연 기본값은 600초)
./scripts/run_mission.sh --practice auto_start:=true duration:=60.0

# 상태 / 중도 정지 / 수동 저장
ros2 topic echo /mission/status
ros2 service call /mission/stop std_srvs/srv/Trigger '{}'
ros2 service call /mission/save std_srvs/srv/Trigger '{}'
```

종료해도 Gazebo·RViz를 계속 열어 결과를 볼 수 있습니다. 다음 실험은 launch를 종료하고 다시 실행해 새 SLAM 지도와 run ID로 시작하십시오. 새로운 시작 위치·방향은 launch 인수 `x:=... y:=... yaw:=...`로 바꿉니다.

## 설치와 빌드

현재 환경에는 Jazzy, Gazebo 8, Nav2, SLAM Toolbox, Nav2의 TurtleBot4 Standard 시뮬레이션 패키지가 설치되어 있습니다. 추가 sudo 설치 없이 이 패키지를 활용합니다. 다른 Ubuntu 24.04 환경에서는 다음 의존성이 필요합니다.

```bash
sudo apt install ros-jazzy-ros-gz ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox \
  ros-jazzy-nav2-minimal-tb4-sim ros-jazzy-nav2-minimal-tb4-description \
  ros-jazzy-cv-bridge ros-jazzy-message-filters ros-jazzy-tf2-ros \
  ros-jazzy-xacro ros-jazzy-robot-state-publisher ros-jazzy-rviz2 \
  python3-opencv python3-numpy python3-scipy python3-yaml python3-pytest python3-matplotlib python3-pil \
  python3-colcon-common-extensions
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --symlink-install --packages-select osp_exploration
source install/setup.bash
```

시뮬레이션 실행 스크립트는 Gazebo 통신을 `GZ_IP=127.0.0.1`, ROS discovery를 `LOCALHOST`로 기본 설정해 Wi-Fi/LAN 인터페이스 상태 변경의 영향을 줄입니다. 별도 터미널의 ROS 명령도 `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`를 사용하십시오. 실제 로봇의 LAN 통신에는 이 시뮬레이션 전용 설정을 적용하지 마십시오.

로봇 모델은 설치된 `nav2_minimal_tb4_description`의 **Standard xacro 원본 형상·스케일**을 사용하고, 기본적으로 그 위에 노트북을 고정 부착합니다. 임의 제작한 로봇이 아닙니다. 이는 Nav2에서 관리하는 단순화된 TurtleBot4 시뮬레이션 모델로, 전체 Clearpath/Create3 시뮬레이터의 도킹·버튼·하드웨어 동작을 모두 재현하지는 않습니다. 실제 하드웨어 bringup은 별도입니다.

## 상대 크기와 노트북

스튜디오 기준 영역 20.15×11.35m와 TurtleBot4 약 34×34×35cm의 상대 크기를 공개 도면·사양표와 대조했습니다. 모델 스케일은 유지하며, 기본적으로 폭 32cm·깊이 22cm·질량 1.5kg의 추정 14인치급 노트북을 110도 열린 상태로 올립니다. collision·관성·TF를 포함하고, 노트북 모서리를 고려한 Nav2 반경은 0.25m입니다. `laptop:=false`로 비교할 수 있습니다.

[치수 근거·오차·설정 방법](kookmin_gazebo/docs/scale_and_laptop.md)과 [동일 단위 크기 비교](kookmin_gazebo/docs/validation/scale/scale_comparison.png)를 참고하십시오. 실제 사용 노트북의 실측값은 아직 반영하지 않았습니다.

## 구성과 동작

| 구성 | 역할 |
|---|---|
| `kookmin_gazebo/worlds/kookmin_track.sdf` | 원래 사진·도면 기반 스튜디오 초안, 목표물 없음 |
| `kookmin_gazebo/worlds/kookmin_mission.sdf` | 원래 스튜디오에 연습용 마커 지지물 3개 추가 |
| `kookmin_gazebo/worlds/osp_practice.sdf` | 6×5m 합성 연습실, 장애물과 목표물 3개 |
| `ros2_ws/src/osp_exploration/` | 실행 launch, ROS 노드, SLAM/Nav2/RViz 설정, 테스트 |
| `scripts/run_mission.sh` | 환경 설정·빌드·통합 실행 |
| `scripts/check_mission.py` | 실행 중인 연습 환경에 시작 신호를 보내는 통합 관찰 검사 |
| `results/<run_id>/` | 실행별 지도, 마커 목록, 상태 기록 |

데이터 흐름:

```text
LiDAR + odom/TF → SLAM Toolbox → /map → 탐색 목적지 → Nav2
RGB + RGB에 정렬된 깊이 + CameraInfo + image-time TF → ArUco ID·map 위치
Nav2 → 속도 평활화 → 충돌 감시 → 미션 속도 게이트 → 로봇 /cmd_vel
미션 관리자 → 시작/종료·RViz 마커·결과 파일
```

**단계:** `MAPPING`에서 새 SLAM 지도를 먼저 구축하고 지도 스냅샷을 저장한 뒤, `SEARCHING`에서 목표물을 찾아 정면 접근·RGB 촬영을 수행합니다. 지도 구축 중에는 마커 때문에 이동을 취소하지 않습니다. 랜덤 장애물 배치는 현재 `/map`에 반영하여 계획하며 미탐색 공간을 가로지르는 경로는 허용하지 않습니다. [단계 전환·정지 문제 수정과 검증](docs/reviews/planning_20261110/README.md)을 참고하십시오.

**경로·관측 계획 업데이트:** [조사 자료·적용 방식·검증](docs/reviews/planning_research_20261110/README.md). 목표 탐색에는 가림과 이동 거리를 고려한 다음 관측 지점 선택을, 전역 경로에는 Nav2 SmacPlanner2D를 사용합니다.

**탐색:** 실제 관측한 Occupancy Grid에서 미지/기지 경계를 찾고, 로봇 반경과 여유 공간을 확보한 기지 자유 영역의 목적지만 선택합니다. Nav2가 경로와 회피를 담당합니다. 이동 중 Nav2 피드백의 남은 경로가 줄어들면 같은 목표를 유지합니다. 20초(ROS 시간) 동안 10cm 이상의 경로 진행이 없으면 취소하고 다른 목표를 선택합니다. 매 목적지마다 강제 회전하지 않고, 카메라 관찰 목적지에 성공적으로 도착했을 때 또는 추가 목적지가 없을 때 Nav2 Spin으로 주위를 관찰합니다(최소 60초 간격). 카메라에서 반복 검출됐지만 아직 충분히 확인되지 않은 마커가 있으면, 그 관측 기반 추정 위치 주변의 알려진 안전 지점으로 접근해 재관찰합니다. LiDAR로 지도가 완성되어 경계가 없어져도 카메라 탐색을 계속할 수 있도록 관측된 벽·장애물 주변의 추가 관찰 지점을 선택합니다. 시나리오의 정답 좌표·마커 ID 목록은 탐색 노드가 읽지 않습니다.

**마커:** `DICT_ARUCO_ORIGINAL`의 모든 ID를 검사합니다. 정해진 마커 한 변 크기를 가정하지 않습니다. 등록된 깊이 영상에서 마커 내부의 유효 깊이 중앙값을 얻고, RGB 카메라 내부 파라미터로 3D 위치를 계산한 후 **해당 영상 시각의 카메라→map TF**를 적용합니다. 가까운 관측을 우선 선택해 여러 관측의 중앙값으로 잡음을 줄이고(최소 관측 거리의 1.25배 밖에 있는 관측은 융합하지 않음), 기본 3회 관측 및 카메라로부터 2m 이내의 관측 이력이 있을 때 확정합니다. 2m는 과제 접근 기준을 근사하는 보수적인 센서 거리 조건이며 교수자의 실제 판정을 대신하지 않습니다.

기존 odom 좌표의 정지 물체에 최신 `map→odom`을 반복 적용하면 주행 누적 오차 보정 때문에 과거 마커가 움직여 보일 수 있어, 관측 시각의 map 좌표에서 융합합니다. SLAM의 큰 전역 루프 폐쇄로 지도 전체가 변형되는 경우 마커를 다시 관측해 정합을 확인해야 하며, pose graph에 직접 결합한 랜드마크 최적화는 구현하지 않았습니다.

**시작과 종료:** 시뮬레이션은 준비 후 자동 시작하며, `auto_start:=false` 또는 실제 로봇에서는 `/mission/start`를 명시적으로 호출합니다. 시작 전, 종료 후, 미션 상태 heartbeat가 1초 이상 끊기거나 속도 입력이 0.5초 이상 끊기면 속도 게이트는 0을 출력합니다. 목표물 3개의 정면 RGB 촬영 완료 또는 600초 경과 시 Nav2 행동을 취소하고 정지·저장합니다. 제한시간은 시뮬레이터의 느린 속도나 일시정지와 관계없는 monotonic wall clock 기준입니다. 저장은 실행 중 5초마다, 종료 시 다시 수행합니다.

**좌표계:** Gazebo `world` 원점은 방 모서리이고, 새 SLAM의 `map` 원점은 로봇 시작 위치입니다. Standard 시뮬레이터의 odom은 초기 로봇 위치에서 시작합니다. 시작 시 map에서 로봇의 위치·방향이 약 0인지 검사합니다. 실제 로봇에서는 새 odometry/SLAM 세션에서 시작해야 하며, 이전에 주행한 odom을 그대로 재사용해 시작 검사를 통과하지 못하면 좌표계를 먼저 확인하십시오. 출력되는 마커 좌표는 모두 `map` 기준입니다.

## 결과물과 RViz

```text
results/<run_id>/
├── map.pgm
├── map.yaml
├── markers.csv        # ID,x,y
├── markers.json       # frame_id, ID, x,y,z, 관측 횟수
└── mission.json       # 종료 이유, 경과시간, 시작 pose, 발견 수
```

RViz에는 `/map`, `/scan`, TF, `/plan`, `/target_markers`를 설정했습니다. 마커의 위치·ID·좌표를 지도에 표시합니다. 노란색은 반복 관측된 추정 위치, 청록색은 위치 확인, 초록색은 정면 RGB 촬영 완료입니다. [RViz 위치 표시 기능](docs/reviews/rviz_targets_20261110/README.md)을 참고하십시오. `/markers/debug_image`는 구독할 때 검출된 테두리를 그린 영상을 출력합니다. 파일 저장은 ROS map-server의 trinary PGM/YAML 규약(미지 픽셀 205, 로딩 free_thresh 0.196)을 따르며 이미지 상하 방향과 YAML 원점을 보존합니다. 지도 점유 데이터에 마커 그림을 장애물로 덧칠하지 않습니다.

## 목표물 시나리오 변경

```bash
python3 kookmin_gazebo/scripts/generate_mission.py --seed 123
```

서로 다른 ID 3개와 서로 다른 마커 크기 0.21/0.28/0.35m를 생성합니다. 마커는 바닥까지 이어지는 지지 박스의 수직면에 부착되어 LiDAR에도 감지됩니다. 흰 여백과 검은 셀을 SDF visual box로 만들어 외부 텍스처 경로 없이 카메라에서 인식됩니다. PNG도 `kookmin_gazebo/models/aruco/`에 저장합니다.

지지물 위치·방향은 생성 스크립트의 명시된 연습 좌표입니다. 실제 시연 배치가 아닙니다. `docs/*_ground_truth.json`은 **평가·분석 전용**이며 ROS 탐색·검출·미션 노드에 전달하지 않습니다. 세계를 재생성하려면 먼저 원래 `generate_world.py`, 다음 `generate_mission.py`를 실행합니다. 여러 배치와 가림 조건에서 평가해야 합니다.

## 실제 TurtleBot4 연결과 주행

실기에서는 TurtleBot4의 공식 bringup으로 센서를 띄우고, 노트북에서 `stack.launch.py`로 SLAM·Nav2·ArUco 탐색 정책을 실행합니다. 아래 절차는 실기용이며, 이 정책의 전체 주행 성능은 Gazebo에서 검증했습니다.

### 공유 유선 설정으로 실행

Ubuntu ROS 2 Jazzy에서 최초 한 번 `bash ../woo_solution/install_laptop.sh --wired NIC`로 공유 도구와 유선 프로필을 설치하고, `ros2_ws`에서 `colcon build --symlink-install`을 실행합니다. `NIC`는 실제 유선 인터페이스 이름입니다. 유선 주소가 이미 설정됐다면 설치 시 `--wired NIC`를 생략할 수 있습니다. 공유 도구는 `ssh tb4` 인증을 사용합니다.

```bash
scripts/field.sh net
scripts/field.sh link
TB4_IR_EXTERNAL_POWER=1 TB4_IR_DOT=50 scripts/field.sh cam  # 720p MJPEG + 320×180 정합 깊이, 50mA는 형식 예시
scripts/field.sh clean     # 이전 주행 스택을 종료한 뒤 실행
scripts/field.sh start     # 정지 상태에서 odometry 초기화 후 실기 정책 실행
```

실기 `start`와 `check`는 기본으로 로봇의 `/oakd/stereo/image_raw/compressedDepth`를 받고, 노트북에서 ROS `image_transport`로 깊이 픽셀과 촬영 시각을 복원합니다. 노트북과 Pi에 `ros-jazzy-compressed-depth-image-transport` 패키지가 필요합니다. Pi에 패키지를 새로 설치했다면 카메라 프로필을 다시 로드해야 압축 토픽이 생깁니다. 원본 깊이 전송과 비교할 때는 `TB4_DEPTH_TRANSPORT=raw`를 지정합니다.

ArUco Nano 서브실험은 노트북에서 한 번 빌드한 뒤 실행할 때 선택합니다. 실기 실행 폴더의 `mission.json`에 `marker_backend`가 기록됩니다.

```bash
bash scripts/build_aruco_nano.sh                # C++17, pkg-config, libopencv-dev
scripts/field.sh start marker_backend:=nano
# 스택을 종료한 뒤 기본 검출기로 다시 시작
scripts/field.sh start marker_backend:=opencv
```

이미 RGB 카메라가 360p raw로 설정됐다면 `TB4_RGB_RES=360 scripts/field.sh start`를 사용합니다. 카메라 전환이나 정리가 SSH 인증 때문에 실패하면 터틀봇 터미널에서 `bash ~/tb4_demo_wireless/robot_demo.bash camera-720`과 `bash ~/tb4_demo_wireless/robot_demo.bash trim`을 실행합니다. 실행 중인 Nav2가 있으면 먼저 해당 스택을 종료합니다.

다른 터미널에서 같은 카메라 설정으로 `scripts/field.sh check`를 실행하고 `scripts/field.sh status` 및 [대시보드](http://127.0.0.1:8771/)에서 준비 상태를 확인합니다. 현장에서 출발을 확인한 뒤 `scripts/field.sh go`로 시작하고 `scripts/field.sh stop`으로 임무를 종료·저장합니다. RGB와 깊이는 같은 광학 프레임 및 촬영 시각으로 짝짓고, 720p RGB의 등록된 깊이는 최근접 보간으로 RGB 픽셀 격자에 맞춥니다.

### OAK-D Pro 적외선 깊이 설정

`scripts/field.sh cam`은 기본 720p MJPEG 및 320×180 정합 깊이에 IR 점 투사기를 사용합니다. 외부 OAK-D 전원이 연결된 것을 현장에서 확인하고 주행 스택을 종료한 뒤 카메라를 설정합니다. `TB4_IR_DOT`에는 시험할 전류를 직접 지정하며, 투광기는 0으로 유지됩니다. 50mA는 실행 형식을 보여주는 예시입니다. 기존 640×360 깊이로 비교하려면 카메라 설정에 `TB4_DEPTH_GRID=640x360`을 추가합니다. `scripts/field.sh check`의 `depth_size`에서 실제 수신 해상도를 확인할 수 있습니다.

```bash
TB4_IR_EXTERNAL_POWER=1 TB4_IR_DOT=50 scripts/field.sh cam
scripts/field.sh check
TB4_IR_MODE=off scripts/field.sh cam
```

`camera-ir-on`과 `camera-ir-off`는 현재 RGB 프로필에 IR 설정을 다시 적용합니다. 720p 프로필의 깊이 크기는 `TB4_DEPTH_GRID` 설정을 따릅니다. 카메라 명령은 로봇에 설치된 최신 Woo 카메라 헬퍼를 호출합니다. Seongmin의 RGB-D 토픽은 기존 설정을 사용합니다. [전원 조건 및 실기 기록](../woo_solution/demo/wireless/README_camera720.md)

### 실기 기록 재생

스택을 준비한 뒤 주행 폴더를 확인하고, 별도 터미널에서 `bash scripts/field.sh record-depth results/exNNN_r`을 실행하면 압축 깊이 원본을 ROS bag에 저장합니다. 주행 종료 후 녹화 터미널에서 Ctrl+C로 bag을 마무리합니다. `python3 scripts/drive_archive/server.py`로 [로컬 기록 페이지](http://127.0.0.1:8772/)를 열면 종료된 주행의 RGB AVI와 깊이 bag을 재생용 WebM으로 변환합니다. [2026-11-25 실기 변경 기록](docs/FIELD_UPDATE_2026-11-25.md)

### 1. 정지 상태에서 센서 확인

로봇을 도크 밖 출발 지점에 두고, 주변 공간과 현장 감시자를 확보합니다. 노트북의 Ubuntu 터미널에서 `seongmin_solution`으로 이동합니다. 첫 실행 전에는 위 설치 절차에 따라 ROS 패키지를 빌드합니다.

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
ros2 topic list -t
ros2 topic info /cmd_vel --verbose
```

노트북과 로봇의 ROS 도메인 및 discovery 설정을 실제 연결에 맞춥니다. 별도 기기에서 구동한다면 시뮬레이션용 `LOCALHOST` 설정을 해제합니다. 로봇의 공식 bringup에서 `/scan`, `/odom`, 카메라와 TF가 들어오는지 확인하고, 기존 teleop이나 별도 Nav2의 속도 발행을 중지합니다. 새 SLAM 세션의 원점이 출발 자세와 맞도록 임무 시작 전에는 로봇을 움직이지 않습니다.

아래 변수에는 `ros2 topic list -t`로 확인한 실제 토픽 이름을 넣습니다.

```bash
RGB_TOPIC='/보정_RGB_토픽'
DEPTH_TOPIC='/RGB에_정합된_depth_토픽'
INFO_TOPIC='/보정_RGB의_camera_info_토픽'

python3 scripts/check_robot_ready.py \
  --rgb "$RGB_TOPIC" --depth "$DEPTH_TOPIC" --info "$INFO_TOPIC"
```

약 15초 뒤 `sensor_transport_ready`가 `true`인지 확인합니다. 이 검사는 센서 수신과 TF를 확인하며, `ready_to_drive`는 항상 `false`로 출력됩니다. RGB와 depth의 해상도가 같아도 실제 정합은 카메라 설정이나 영상 겹침을 확인해야 합니다. 왜곡이 보정된 RGB에는 대응하는 CameraInfo를 사용합니다. OAK-D의 raw RGB를 쓸 경우, depth가 이미 raw RGB와 같은 픽셀 격자에 등록됐음을 확인한 뒤 진단 명령에 `--rectify-registered-rgbd`, 아래 launch 명령에 `rectify_registered_rgbd:=true`를 추가합니다. 이 설정은 CameraInfo에 따라 RGB와 depth를 같이 왜곡 보정합니다. 별도 센서 좌표계의 depth를 RGB에 등록하는 설정은 카메라 드라이버에서 해야 합니다.

RGB 지연 중앙값이 100ms 이상이면 로봇과 노트북의 시계 동기화와 카메라 타임스탬프를 먼저 확인합니다. RGB 지연 중앙값 100ms 초과는 `rgb_delay_warning`에 표시합니다. 수신율, p95 500ms 미만, 타임스탬프, RGB-D 짝 및 TF 기준은 계속 검사합니다.

### 2. 정책과 실기 대시보드 시작

`/cmd_vel`이 `geometry_msgs/msg/TwistStamped`면 아래의 `STAMPED_OUTPUT=true`를 사용합니다. 타입이 `geometry_msgs/msg/Twist`면 `false`로 바꿉니다.

```bash
STAMPED_OUTPUT=true
ros2 launch osp_exploration stack.launch.py \
  use_sim_time:=false auto_start:=false \
  rgb_topic:="$RGB_TOPIC" depth_topic:="$DEPTH_TOPIC" camera_info_topic:="$INFO_TOPIC" \
  stamped_output:="$STAMPED_OUTPUT" dashboard:=true \
  "output_dir:=$PWD/results"
```

이 실기 실행은 이동 중 ArUco 탐색(미해독 표식 재관측 포함), 이동 궤적 양옆 5m 가우시안 비용, 확인한 마커 주변 3m 비용을 기본으로 적용합니다. 실기 Nav2의 전진 목표 속도는 0.30m/s, 회전 상한은 1.90rad/s입니다. 실제 속도는 차체의 제한과 장애물 근처 감속에 따라 낮아질 수 있습니다.

실측 스튜디오 외벽을 정합하려면 `wall_prior:=true`를 추가합니다. 실기 대시보드는 노트북의 [8771 페이지](http://127.0.0.1:8771/)에서 엽니다. 지도, 카메라, 경로와 마커를 확인할 수 있습니다. [대시보드 기록 안내](docs/WEB_DASHBOARD.md)

실기에서도 같은 경로·비용 오버레이를 보려면 별도 터미널에서 `python3 scripts/rollout_viewer.py results --latest --serve`를 실행하고 [8776 주행 지도](http://127.0.0.1:8776/)를 엽니다. 실기 실행에는 시뮬레이터 정답 좌표가 없습니다. 이 화면의 실기 라이브 지도는 주기적으로 저장한 SLAM 지도에서 읽습니다.

### 3. 현장에서 수동 출발하고 정지·저장

같은 ROS 환경으로 설정한 별도 터미널에서 상태를 확인합니다. `waiting_reason`에 지도나 TF 준비 메시지가 남아 있으면 해결한 뒤, 현장 감시자가 출발을 확인했을 때 시작 서비스를 호출합니다.

```bash
ros2 topic echo /mission/status --once
ros2 service call /mission/start std_srvs/srv/Trigger '{}'
```

3개 마커 촬영을 완료하거나 기본 제한인 600초에 도달하면 자동으로 정지하고 저장합니다. 주행을 중간에 끝내거나 현재 결과만 저장하려면 다음 명령을 각각 사용합니다.

```bash
ros2 service call /mission/stop std_srvs/srv/Trigger '{}'
ros2 service call /mission/save std_srvs/srv/Trigger '{}'
```

`/mission/stop`은 임무를 종료하고 결과를 저장합니다. `/mission/save`는 현재 결과를 저장하며 임무는 계속됩니다. 정지를 확인한 뒤 실행 터미널에서 `Ctrl+C`로 스택을 내립니다. 결과 폴더는 시작 서비스 응답이나 상태 메시지의 `output_dir`에 표시되며, 지도와 마커 좌표 및 `captures/`의 RGB 사진을 확인할 수 있습니다.

## 테스트 및 검증 범위

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python3 -m pytest -q ros2_ws/src/osp_exploration/test
# 또는
cd ros2_ws
colcon test --packages-select osp_exploration --event-handlers console_direct+
colcon test-result --verbose
```

ROS 테스트는 별도 ROS_DOMAIN_ID=67을 사용합니다. 코어 테스트는 벽으로 분리된 지도에서의 도달 가능성, 회전된 지도 원점, 크기가 다른 마커의 깊이 투영, Original 사전 ID 검출, PGM 방향을 검증합니다. ROS 테스트는 시작 신호 전 정지, 목표 3개 발견 시 종료, 제한시간 종료, 종료 후 정지 및 파일 생성을 확인합니다. ROS 테스트에 합성 검출 메시지를 주입하는 것은 상태 전이 검증이며 카메라 인식 성공의 근거로 사용하지 않습니다.

별도의 실제 Gazebo 통합 검사는 다음처럼 실행합니다. 관찰 스크립트는 시작 신호를 보냅니다.

```bash
# 터미널 1
ROS_DOMAIN_ID=46 GZ_PARTITION=osp_check ./scripts/run_mission.sh --practice \
  headless:=true rviz:=false duration:=240.0
# 터미널 2 (동일 ROS_DOMAIN_ID)
source /opt/ros/jazzy/setup.bash
ROS_DOMAIN_ID=46 python3 scripts/check_mission.py
```

저장된 실행에 대해 오프라인으로 도면을 그리거나 연습 정답과 비교할 수 있습니다. 이 평가 도구는 로봇 실행과 분리되어 있습니다.

```bash
python3 scripts/render_results.py results/<run_id>
python3 scripts/score_results.py results/<run_id> kookmin_gazebo/docs/practice_ground_truth.json
python3 kookmin_gazebo/scripts/validate_mission.py
```

**2026-11-04 연습 결과(노트북 추가 전, 합성 연습실):** 기본 600초 제한에서 목표물 3개를 모두 발견하고 **317.51초에 자동 종료**했습니다. 3개 ID가 정답과 일치했고, 위치 오차는 약 7.1/15.0/21.1cm(RMSE 15.5cm)였습니다. 당시 Python/ROS 테스트 10개와 실제 Nav2 map_server 재로딩 검사를 통과했습니다. [검증 기록](kookmin_gazebo/docs/validation/osp/README.md), [지도 결과](kookmin_gazebo/docs/validation/osp/map_with_markers.png), [실행별 파일](kookmin_gazebo/docs/validation/osp/final_results/)을 확인할 수 있습니다.

현재 검증 결과는 `kookmin_gazebo/docs/validation/osp/`에 저장합니다. 원래 월드에 대한 물리·LiDAR 검사와 실측 불확실성은 [월드 README](kookmin_gazebo/README.md)에 별도 기록했습니다. 실제 하드웨어, 전체 스튜디오에서의 10분 성공률, 다양한 비공개 배치에 대한 성능은 추가 평가가 필요합니다. 테스트 한 번의 성공을 시연 성공 보장으로 해석하지 마십시오.

참고 구현: 설치된 Nav2 `nav2_minimal_tb4_sim`, `nav2_minimal_tb4_description`, SLAM Toolbox, `nav2_bringup`의 Jazzy launch·parameter 파일을 확인했습니다. ArUco는 [OpenCV 공식 문서](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html)의 Original 사전과 설치된 OpenCV 4.6/4.7+ API를 함께 지원합니다.

## 최근 변경 정리: 상대 크기 확인 및 노트북 탑재 (2026-11-04)

[ROAS TurtleBot4 사양](https://roas.co.kr/turtlebot4/)과 [스튜디오 페이지 하단 평면도](https://auto-contest.kookmin.ac.kr/트랙)를 다시 확인했습니다. 방과 로봇의 비율은 대체로 맞아, 기존 월드와 원본 로봇을 임의로 확대·축소하지 않았습니다.

| 항목 | 확인·적용 치수 |
|---|---|
| 스튜디오 주실 기준 영역 | 약 20.15 × 11.35m. 건축 단차·돌출부는 단순화 |
| TurtleBot4 Standard 실물 사양 | 길이 34.1 × 폭 33.9 × 높이 35.1cm |
| 현재 원본 로봇 모델의 visual 경계 | 약 34.27 × 34.08 × 34.75cm. 실물과 약 1% 수준 차이 |
| 도색 주행부 전체 폭 | 84.5cm, 로봇 폭의 약 2.49배 |
| 추가한 14인치급 노트북 | 폭 32 × 깊이 22cm, 본체 두께 1.8cm, 질량 1.5kg의 추정 모델 |
| 화면 개방각 / 탑재 후 전체 높이 | 110도 / 약 56cm |

노트북은 로봇 상판에 고정한 부가 장치로 추가했습니다. 본체·화면에 collision과 질량·관성을 적용했으며, 화면 무게를 고려해 노트북 중심을 상판 기준 앞으로 5cm 옮겼습니다. 노트북 모서리를 고려한 Nav2 안전 반경은 0.25m입니다. 원본 로봇 형상과 센서 위치는 유지했습니다.

```bash
# 우리가 만든 자율주행스튜디오 + 노트북 탑재 로봇 (기본값)
./scripts/run_mission.sh
# 노트북 없이 원래 로봇과 비교
./scripts/run_mission.sh laptop:=false
# 화면에서 로봇을 놓쳤을 때
./scripts/focus_robot.sh
```

`--practice`를 붙이면 스튜디오 대신 작은 합성 테스트 방이 열립니다. 노트북 치수·질량·개방각·장착 위치는 [laptop.yaml](ros2_ws/src/osp_exploration/config/laptop.yaml)에서 바꿀 수 있습니다. 실제 사용할 노트북의 실측값이나 여러 기종의 통계적 평균을 반영한 것은 아닙니다.

검증: 전체 Python/ROS 테스트 13개 통과, URDF→SDF 변환 및 유효성 검사 통과, Gazebo에서 탑재 모습과 정지 안착 확인, LiDAR 360개 거리 샘플과 카메라 출력 확인. 실제 장착 강성·전도 한계와 **노트북 탑재 후 전체 자율탐색 성능은 아직 검증하지 않았습니다.** 가구 배치·치수와 벽 높이 등도 기존의 추정값입니다.

[노트북 탑재 Gazebo 화면](kookmin_gazebo/docs/validation/scale/gazebo_laptop.png) · [동일 축척 크기 비교](kookmin_gazebo/docs/validation/scale/scale_comparison.png) · [치수 근거와 상세 검증](kookmin_gazebo/docs/scale_and_laptop.md)

## 2026-11-04 주행 중단 기록과 탐색 개선

실행 결과와 변경 이유는 [작업 인계 기록](docs/navigation_handoff.md)에 저장했습니다. 기본 주행 컨트롤러는 MPPI에서 Nav2 Jazzy의 Regulated Pure Pursuit(RPP)로 변경했습니다. 최대 직진 속도는 0.40m/s로 설정하고 충돌 검사·속도 게이트도 유지합니다. 기존 NavFn 전역 경로계획기는 유지하며, RPP가 경로를 추종합니다.

핵심 변경은 고정 45초마다 진행 중인 목표를 취소하던 동작과 그 직후 반복되던 360도 회전을 없앤 것입니다. 탐색 진행 감시·회전 간격은 ROS 시간을 사용하고, 과제 전체의 600초 종료는 계속 실제 경과시간을 사용합니다. 참고: [m-explore-ros2 진행 감시](https://github.com/robo-friends/m-explore-ros2/blob/main/explore/src/explore.cpp), [Nav2 Jazzy RPP](https://api.nav2.org/nav2-jazzy/html/md_nav2_regulated_pure_pursuit_controller_README.html).

이번 변경 후 전체 시뮬레이션 주행 성능과 목표물 3개 완료 여부는 재측정해야 합니다. 사용자의 종료 요청에 따라 Gazebo/RViz를 다시 실행하지 않았습니다.

속도 조정: 2026-11-04 사용자 요청으로 RPP와 velocity_smoother의 직진 상한을 0.22→0.40m/s, 경로 방향 정렬 회전을 0.60→0.90rad/s로 높였습니다. 설치된 Gazebo 로봇의 직진 상한 0.50m/s 이내입니다. 곡선·장애물·목표 근처의 자동 감속과 충돌 감시는 유지합니다. 실제 경과시간 기준 속도는 시뮬레이션 real-time factor에도 영향을 받습니다.

## 시뮬레이션 속도 개선 (2026-11-04)

기본 실행은 시각 요소를 묶은 파생 월드와 **10ms 물리 간격(100Hz)** 을 사용합니다. 스튜디오의 시각 요소 3,610개를 418개로 줄이며 모든 박스 표면·색·collision을 유지합니다. 원본 SDF는 수정하지 않고 `results/.sim_cache/`에 메시와 파생 월드를 생성합니다. 물리 간격은 기존 1ms보다 커지므로 고정밀 접촉 해석과 수치적으로 동일하지는 않습니다.

같은 노트북에서 Gazebo와 RViz를 켠 관측 결과, /clock 기준 실제시간 대비 시뮬레이션 진행률은 약 **0.137 → 0.883(6.46배)** 으로 개선됐습니다. 직진 최고 odometry 0.40m/s와 Nav2 목표 도달을 확인했습니다. 측정 구간·주행 상태에 따라 값은 달라지며, 목표물 3개 완료 성능을 뜻하지 않습니다.

경계 탐색 계산은 전체 지도를 각 경계마다 재계산하던 방식에서 경계 주변만 계산하도록 바꿨습니다. 저장된 동일 지도에서 선택한 목적지를 유지하면서 1.91초 → 0.092초로 줄었습니다. Nav2 내부 행동 응답 대기도 20ms → 200ms로 늘려 부하 순간의 불필요한 주행 취소를 줄입니다.

```bash
./scripts/run_mission.sh                     # 성능 개선 기본값
./scripts/run_mission.sh physics_step:=0.005  # 5ms 물리 간격 비교
./scripts/run_mission.sh batch_visuals:=false # 원본 월드/원본 물리 설정 비교
# 별도 터미널에서 성능 측정
source /opt/ros/jazzy/setup.bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python3 scripts/benchmark_sim.py --warmup 10 --seconds 20 --output /tmp/sim_performance.json
```

[성능 측정 원본](kookmin_gazebo/docs/validation/performance/)과 [작업 기록](docs/navigation_handoff.md)을 참고하십시오.

## 지도 기울기 보정과 정면 RGB 촬영

시뮬레이션에서는 바퀴 encoder yaw와 IMU 방향이 수십 도 벌어질 수 있어, encoder의 전진 속도와 IMU yaw/yaw-rate를 robot_localization EKF로 융합합니다. encoder가 적분한 위치·방향과 Gazebo world pose/정답 좌표는 융합하지 않습니다. `odom→base_footprint`는 EKF, `base_footprint→base_link`의 roll/pitch는 IMU가 담당하며 TF를 중복 발행하지 않습니다.

주행 중 차체가 기울면 낮은 LiDAR가 바닥을 감지할 수 있습니다. `/scan/raw` 끝점을 영상 시각이 아닌 **해당 스캔 시각의 TF**로 수평 좌표계에 투영하고, 높이 0.07~0.50m인 관측만 `/scan`에 전달합니다. 바닥 등 거부된 빔은 미관측(NaN)으로 두며 장애물이나 무한 거리의 자유 공간으로 만들지 않습니다. LiDAR 720개 샘플, SLAM 입력 최소 간격 0.1초를 사용합니다. 가속 상한은 0.5m/s²로 완화하고 최대 직진 속도 0.40m/s는 유지합니다. 시뮬레이션 전용 센서 보정은 `sim.launch.py`에만 추가됩니다. 실제 장치는 공식 bringup의 TF/보정된 odometry를 사용해야 합니다.

마커의 면 방향은 RGB에 정렬된 깊이 데이터의 평면으로 추정합니다. 알려진 안전한 자유 공간에서 그 면의 약 0.9m 앞에 서도록 Nav2로 접근합니다(공간에 따라 0.75/1.1/1.3m 대안). 촬영은 다음 조건을 모두 통과해야 합니다.

- 같은 영상에서 해당 ID를 재검출, 마커 전체가 영상 안에 있고 수평 중앙의 20% 영역 안에 위치.
- 센서 거리 0.55~1.6m, 마커 면과 관측 방향의 각도 15도 이내.
- odometry 전진/횡 속도 0.015m/s 미만, 각속도 0.03rad/s 미만으로 0.75초 이상 정지.
- 도착 이후의 새 영상이며 odometry 시각 차이가 0.3초 이내.

유효 촬영 시 `captures/marker_<ID>_rgb.png`에 테두리·글씨를 덧그리지 않은 RGB 원본을 저장하고, JSON에 영상 시각·ID·카메라 내부 파라미터·로봇 pose·거리·정면 각도·정지 속도와 목표 pose를 저장합니다. 저장 성공을 확인하면 즉시 다음 탐색으로 넘어갑니다. 조건이 안 맞으면 **최대 3초(ROS 시간)** 후 떠나고 최소 60초 후 재시도합니다. 마커 3개 인식만으로 조기 종료하지 않고, 3개 촬영까지 성공해야 `all_targets_captured`로 종료합니다. 전체 제한시간 600초는 실제 경과시간입니다.

[지도·촬영 검증 기록](kookmin_gazebo/docs/validation/inspection/README.md)을 참고하십시오. 실제 로봇에서의 IMU 잡음, 등록 깊이 정확도, 조명과 마커 크기에 따른 검출 성능은 별도 조정이 필요합니다.

## 강의자료 기반 개선

[강의자료 기반 개선 및 비교 주행](docs/reviews/course_development_20261118/README.md) — 목표별 도착 조건, 보수적 마커 불확실성·재관측 회복, 실제 RGB-D 기반 관측 이력, 실기 센서 진단.

## 웹 모니터와 실데이터 기록

[웹 대시보드 실행·기록·다운로드 안내](docs/WEB_DASHBOARD.md). `./scripts/run_dashboard.sh` 실행 후 http://127.0.0.1:8771 에서 지도·카메라·경로·마커를 확인한다. 원본 RGB-D는 rosbag2 옵션으로 저장한다.

### Gazebo 실시간 텔레메트리

아래 세 터미널을 같은 PC의 그래픽 데스크톱에서 열고, 각각 저장소의 `seongmin_solution` 디렉터리로 이동합니다. Gazebo와 RViz 창을 녹화하므로 두 창을 켜 둡니다. Ubuntu 24.04의 ROS 2 Jazzy 환경에서 위 설치 항목에 더해 녹화 및 MP4 변환 도구가 필요합니다.

```bash
sudo apt install x11-utils gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-x ffmpeg
```

**터미널 1 — 시뮬레이션 시작**

```bash
export ROS_DOMAIN_ID=68
./scripts/run_mission.sh --random auto_start:=false wall_prior:=true \
  drive_by_search:=true revisit_weight:=1.0 max_sim_speed:=true
```

`--random`은 장애물·마커가 배치된 스튜디오 월드를 생성합니다. 같은 배치를 재현하려면 `--random 2026111845`처럼 시드를 지정하고, 필요하면 [실험별 마커·시작 자세 시드](docs/reviews/ex054_coverage/README.md)도 맞춥니다. `max_sim_speed`는 Gazebo용 옵션입니다.

**터미널 2 — RGB·RViz 녹화 및 임무 시작**

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=68 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
python3 scripts/record_rgb_run.py --no-start &
python3 scripts/record_full_run.py
wait
```

두 터미널에서 같은 `ROS_DOMAIN_ID`를 사용합니다. `record_full_run.py`가 Gazebo·RViz 녹화와 Nav2 준비를 확인하고 임무를 시작합니다. 이 절차에서는 별도의 시작 명령이 필요 없습니다.

**터미널 3 — 웹 서버 시작 및 접속**

```bash
python3 scripts/rollout_viewer.py results --latest --serve
```

같은 PC의 브라우저에서 [실시간 텔레메트리](http://127.0.0.1:8776/)를 엽니다. 새 실행의 첫 SLAM 지도가 들어오면 해당 실험으로 전환하고 1초마다 갱신합니다. 파란색은 실제 이동 경로, 초록색은 Nav2 계획 경로와 선택 목표, 빨간색은 재방문 비용, 노란색은 시뮬레이터의 정답 ArUco 위치입니다. 정답 위치는 벽 정합 전에는 출발 자세를 기준으로 표시합니다. 지도에서 과거 시점을 살펴본 뒤 **최신 위치**를 누르면 실시간 추적으로 돌아갑니다.

다른 PC에서 볼 때는 그 PC에서 `ssh -N -L 8776:127.0.0.1:8776 사용자@시뮬레이션호스트`를 실행하고 같은 주소를 엽니다. 기본 주소의 포트가 이미 사용 중이면 서버 실행 명령에 `--port 8777`을 붙이고 브라우저 주소의 포트도 맞춥니다.

임무는 마커 3개 촬영 또는 기본 제한 600초에 종료합니다. 터미널 2에서 두 녹화가 끝나면 터미널 1을 `Ctrl+C`로 내립니다. 결과는 터미널 2에 출력된 `results/exNNN_r` 폴더에 저장됩니다. 아래 명령의 `exNNN_r`을 실제 번호로 바꾸면 RGB·RViz MP4와 독립적으로 열 수 있는 `rollout_map.html`이 만들어집니다.

```bash
python3 scripts/finalize_dual_rollout.py results/exNNN_r --ffmpeg "$(command -v ffmpeg)"
```

## 외벽 정합 후 내부 탐색

[외벽 재사용 policy](docs/WALL_PRIOR_POLICY.md): `wall_prior:=true`로 새 SLAM과 저장 외벽을 정합하고, Unknown 내부 탐색 뒤 마커 힌트 재관측을 수행한다. 이전 내부 장애물은 가져오지 않는다.
