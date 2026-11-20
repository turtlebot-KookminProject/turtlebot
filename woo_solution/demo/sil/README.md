# TurtleBot4 CPU SIL (ROS 2 Jazzy / ARM64)

실제 로봇·Gazebo·GPU 없이 studio JSON으로 /scan, /odom+TF, aligned RGB-D, Create3 상태를 발행한다. /clock, /map, ground-truth ROS 토픽은 발행하지 않는다.

## VM 실행

```bash
source /opt/ros/jazzy/setup.bash
source ~/tb4_notebook_mission_ws/install/setup.bash
export ROS_DOMAIN_ID=92 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS2CLI_NO_DAEMON=1
export ROS_LOG_DIR=$HOME/tb4_demo/sil/ros_logs
ros2 launch ~/tb4_demo/sil/sil.launch.py \
  world:=$HOME/tb4_demo/sil/world.json \
  log_dir:=$HOME/tb4_demo/sil/logs
```

`start:="1.7 7.3 3.141592653589793"`로 시작 위치를 바꿀 수 있다. 공식 standard xacro를 robot_state_publisher와 센서 변환 파싱에 각각 사용하며, Python 노드가 URDF의 4개 movable joint를 10 Hz로 0에 고정한다. XML 입력은 로컬에 설치된 공식 xacro 출력뿐이다.

노드 단독 옵션 (`python3 ~/tb4_demo/sil/fake_tb4.py --help`): `--world`, `--start x y yaw`, `--log-dir`, `--odom-linear-scale 1.01`, `--odom-yaw-scale .99`, `--odom-linear-noise .001`, `--odom-yaw-noise .002`, `--camera-rate 8`, `--seed 1`. 단독 실행 시 robot_state_publisher는 별도로 필요하다. 잡음 단위는 속도 m/s, rad/s이며 이동 중 적분된다. odom은 시작 위치에서 (0,0,0), truth는 원래 월드 좌표다. ResetPose는 요청 pose 값과 관계없이 현재 위치를 odom 원점으로 재설정한다(과제 명세). 서비스 정의 자체는 임의 pose를 받으므로 실제 Create3와 이 점이 다르다.

`truth.csv`, `collisions.jsonl`, `world_used.json`, `sil_meta.json`은 log_dir에 저장한다. 충돌 로그는 연속 재접촉을 여러 이벤트로 기록할 수 있다. 타임아웃은 마지막 명령 수신 후 .5 s에 즉시 정지한다. 따라서 2 s 명령 종료 시 이동량과 .5 s 뒤 최종 이동량이 다르다.

## 랜덤 월드

```bash
cd ~/tb4_demo/sil
python3 make_world.py --seed 3 --profile mixed --marker-sizes .16 .16 .16 --out random_seed3.json
```

`random_scenarios.py`는 원본을 수정 없이 복사했다. 기존 설치의 numpy/scipy/OpenCV/Pillow 및 ROS 패키지만 사용했다. OpenCV 4.6에서는 `generateImageMarker`가 없어 동일 DICT_ARUCO_ORIGINAL의 `drawMarker` fallback을 사용한다.

## 검증과 증거

`bash ~/tb4_demo/sil/run_verification.sh`는 A–F 및 캡처를 실행한다. 이전 `det_*_final/`가 있으면 관측 JSONL이 append되므로 재실행 전에 해당 결과를 별도 경로로 보관해야 한다. 충돌은 `log_collision`에 near 위치로 launch한 뒤 `python3 test_collision.py`로 추가 검증한다. 증거는 `evidence/`에 있다.

최종 측정: scan 7.806 Hz, odom 20.000 Hz, RGB 7.115 Hz, depth/info 7.826 Hz. 10 s 동안 RGB 71/71장이 depth/info와 acquisition stamp가 정확히 일치했다. depth/info 78장 중 7장에 대응하는 RGB는 best-effort 수신에서 빠졌다. 최소 5 Hz는 통과하지만 목표 8 Hz는 미달이다. CPU ps 평균 51.1% (한 CPU 100% 기준), RSS 210456 KiB.

운동: 약 2.039 s 동안 0.2 m/s 명령, 명령 종료까지 0.39285 m, timeout 정지까지 0.48186 m. 마지막 명령 후 0.51769 s 안에 정지. reset 이후 (0,0,0). 독립 scalar ray/AABB와 9개 라이다 방향 비교: 유한 반환 7개 최대 오차 0.01219 m (노이즈 σ=.01 m), 나머지 2개는 양쪽 모두 무반환.

실제 `ros2 run osp_tb4 aruco_depth`를 수정 없이 사용했다. 출력 경로는 작업 디렉터리 제한 때문에 `/tmp/sil_det` 대신 `~/tb4_demo/sil/det_*_final`을 사용했다.
- base 거리 1.32 m: paired=154, tf_failed=0, observations=154, quiet_sides=4, size=.23811 m, odom 위치 오차 .001690 m.
- base 거리 2.50 m: paired=126, tf_failed=0, observations=126, quiet_sides=4, size=.23607 m, odom 위치 오차 .002464 m.

**TF 시작 순서:** 최종 검증은 검출기를 먼저 켜고 2 s 뒤 SIL을 시작했다. SIL은 카메라를 1 s 늦게 시작하고 acquisition stamp 이후 odom TF 발행을 기다려 영상을 전달한다. 이미 실행 중인 SIL에 검출기를 늦게 붙인 초기 시도에는 TF 버퍼가 채워지기 전 tf_failed=3이 있었다. 이 과도 상태를 숨기지 않고 `initial_late_detector_metrics.json`에 보존한다. late-join이 항상 0 실패라는 보장은 없다.

RGB/depth PNG를 직접 검토했다: 벽 앞 코드와 네 면의 흰 quiet zone, 바닥/벽 경계, 같은 방향의 depth 변화가 정상이다. 배경은 160×90 raycast의 nearest 업스케일이라 경계가 거칠지만 마커와 해당 영역의 occlusion/depth는 640×360에서 계산한다.

추가 충돌 시험: BUMP 27회 수신, truth 136행에서 침투 0, 최종 x=.545006 m. transient-local 상태 수신과 4개 joint 0, 52개 odom/TF 동일 stamp도 확인했다.

## 제한

- 2-D disc 기구학과 AABB 장면이다. 관성·타이어 접지/미끄러짐·서스펜션·wheel encoder·IMU·cliff·IR·도킹 동작·동적 물체·다중반사·유리 투과를 모델링하지 않는다. cylinder도 bounding box다.
- RGB는 단순 축별 면 명암, 깊이는 이상적 정렬 z-depth다. 조명 변화·노출·motion blur·왜곡·실제 depth 결측/잡음은 없다. LiDAR는 한 시점의 720 ray로 scan motion distortion은 없다.
- 실제 탐색/SLAM/Nav2 완주나 10분 임무 성공은 검증하지 않았다. 이 산출물은 그 스택의 입력 시뮬레이터다.
- 초기 launch가 기본 `~/.ros/log`에 ROS 로그를 자동 생성했다. 이후 실행은 ROS_LOG_DIR를 sil 내부로 지정했다. 로봇, 네트워크, 기존 workspace 소스/설정 및 apt는 변경하지 않았다.
