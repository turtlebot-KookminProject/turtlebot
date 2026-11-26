# ROS 2 기본 동작과 대안 비교

기준은 `woo_solution`의 `78ddd69`와 실기 프로필 `R720ShortLocalNearPublishedGuard`다. 이 프로필은 NavFn, RPP, 별도 광학 정렬 제어기, 장애물 비용지도, 범퍼 회피와 방문 이력까지 이미 조정했다. 이번 비교는 이런 변경 위에서 남아 있는 진행 판정, 주기적 재계획, SLAM 그래프 최적화와 주행 제어의 대안을 시험했다.

| 항목 | 기준과 후보 | 이 프로젝트에서 확인할 점 |
|---|---|---|
| 정체 판정 | 이동 거리 기반 `SimpleProgressChecker`와 각도 변화도 인정하는 `PoseProgressChecker` | 실제 회전을 잘못 중단하지 않는지, 같은 자리에서의 반복 회전을 길게 허용하지 않는지 |
| 일반 탐색 이동 | RPP, Graceful Motion Controller, 2026년 발표된 Dynamic Window Pure Pursuit(DWPP) | 좁은 가구 사이에서 접촉과 정지 시간을 줄이면서 마커에 접근하는지 |
| 재계획 | 1 Hz마다 NavFn 실행, 또는 1 Hz로 유효성을 확인하고 변경·무효·10초 경과 시 NavFn 실행 | 유효한 경로를 재계산하는 횟수와 진행 중 경로 변경을 줄여도 접근·판독 성능을 유지하는지 |
| SLAM | Ceres의 기본 제곱 손실, Huber, Cauchy | 같은 2D LiDAR와 오도메트리에서 지도와 궤적이 얼마나 달라지는지 |

PoseProgressChecker는 0.08 m 이동 또는 0.20 rad 회전을 기준으로 20초 판정을 갱신했다. Graceful과 DWPP는 일반 탐색 이동에만 연결했다. 마커 접근과 광학 정렬은 기존 RPP로 실행했다. DWPP는 Jazzy용 [저자 플러그인 `8cd9d6b`](https://github.com/decwest/nav2_dynamic_window_pure_pursuit_controller/tree/8cd9d6b38434733315c6e2c12dbed4fc83b57091)을 사용하고 속도 및 가감속 범위를 기존 velocity smoother와 맞췄다. 모든 후보는 CPU로 실행했다.

관련 근거는 [Nav2 PoseProgressChecker](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/core_servers/controller_server/controller_server_plugins/pose_progress_checker/), [Graceful 원 논문](https://web.eecs.umich.edu/~kuipers/papers/Park-icra-11.pdf), [DWPP 논문](https://arxiv.org/abs/2601.15006v2), [Nav2 Jazzy 경로 유효성 기반 BT](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_bt_navigator/behavior_trees/nav_to_pose_with_consistent_replanning_and_if_path_becomes_invalid.xml), [SLAM Toolbox Ceres 구현](https://github.com/SteveMacenski/slam_toolbox/blob/jazzy/solvers/ceres_solver.cpp)이다. Constrained Smoother는 기존 BT에서 경로 후처리 자체를 호출하지 않아 독립된 검증이 필요하며, 이번 제어기 비교에는 포함하지 않았다. [Nav2 Constrained Smoother](https://docs.nav2.org/jazzy/configuration_and_development/configuration_guide/smoother_plugins/constrained_smoother/configuring_constrained_smoother/)

## 600초 임무 비교

P2는 기둥의 마커를 배치한 실전 조건이다. P5는 바닥 상자와 기둥에 마커를 배치하고 연습모드의 유리 보호를 켠 조건이다. 각 비교는 같은 월드, 출발 자세, SIL 센서 시드, 0.30 m/s·0.30 rad/s, 640×360 RGB-D 8 Hz를 사용했다. P2/P5 각각 시드 1과 2는 별도 배치다. 점수는 2 m 접근, ID, 지도 좌표 허용 오차 0.5 m를 더한 75점 만점이며 시간 점수는 제외했다. 표에서 완료 시간은 세 마커를 확정한 경우에만 적었다. 모두 접촉 0건이었다.

| 환경·장면 | RPP 기준 | PoseProgressChecker | Graceful | DWPP |
|---|---:|---:|---:|---:|
| VM P2, 시드 1 | 60 | 60 | 50 | — |
| VM P5, 시드 1 | 75 · 527.0초 | 50 | 75 · 394.8초 | — |
| VM P2, 시드 2 | 50 | — | — | 75 · 131.0초 |
| VM P5, 시드 2 | 45 | — | — | 25 |
| 3090 DEV CPU P2, 시드 2 | 75 · 133.2초 | 75 · 122.4초 | 75 · 124.6초 | 75 · 139.8초 |
| 3090 DEV CPU P5, 시드 2 | 50 | 75 · 501.4초 | 35 | 50 |

PoseProgressChecker와 Graceful은 P5의 두 배치에서 효과 방향이 바뀌었다. PoseProgressChecker가 장착된 VM 실행과 기준 실행에서 `Failed to make progress`는 모두 0건이었다. 성능 차이를 진행 판정 성공으로 볼 수 없다. Graceful은 VM에서 광학 정렬 전용 RPP와 분리한 뒤 재실행하여 기준 실행과 시작 시각이 약 80초 달랐다.

DWPP는 VM P2에서 접근·판독 3/3을 달성했지만 P5에서는 접근이 3/3에서 1/3로 줄었다. P5에서 선속도 0.02 m/s 및 각속도 0.05 rad/s 이하로 정지한 시간은 65.1초에서 258.0초로 늘었다. 3090 DEV의 P2에서 기존 RPP도 3/3에 도달했다. 실기 로그의 연속 전진 명령 4,632쌍 중 가감속 허용치를 넘는 추정치는 선속도 22쌍, 각속도 45쌍이었다. 이 기록은 실기에서 속도 제한과 경로 추종 사이의 문제를 확인하는 단서이며 DWPP 적용 효과를 보여 주지는 않는다.

## 유효 경로 재사용

경로 유효성은 기존과 같은 1 Hz로 확인한다. 목표 변경, 경로 무효, 검사 응답 실패 또는 10초 경과 시 기존 NavFn으로 경로를 다시 계산한다. 이 동작은 일반 탐색 이동과 위치만 맞추는 스캔 재배치에서 쓴다.

| 3090 DEV CPU 비교 | 주기적 재계획 | 유효 경로 재사용 | 발행된 `/plan` 메시지 |
|---|---:|---:|---:|
| P2 실전, 시드 2 | 75점 · 134.2초 | 75점 · 134.4초 | 103 → 80 |
| P5 연습, 시드 2 | 75점 · 495.2초 | 75점 · 579.0초 | 418 → 419 |

P2는 같은 점수와 시간에 경로 발행이 22% 감소했다. P5는 세 마커를 모두 찾았지만 약 84초 더 걸렸다. `/plan`에는 탐색 후보를 사전 계산한 경로와 마커 접근 경로도 포함된다. 이 횟수는 NavFn CPU 시간의 직접 측정값이 아니다.

이 후보를 반복 비교할 수 있게 `TB4_TRANSIT_REPLAN=valid-path`를 코드에 연결했다. 기본값은 `periodic`이며 실제 선택은 `run_args.json`의 `transit_replan`에 기록된다. 기존의 마커 접근과 광학 정렬, 충돌 검사, 정지·대기 복구는 계속 기존 트리를 쓴다.

## Mac 실행 확인

Mac 네이티브 RoboStack Nav2 1.3.12, ARM64 VM Nav2 1.3.14, 3090 DEV의 x86-64 Nav2 1.3.13을 구분했다. VM과 서버는 ROS 2 로컬 도메인에서 각각의 시뮬레이터를 사용했다. GPU, CUDA, MLX, MPS는 비교에 필요하지 않았다.

기존 Mac 설치본의 `autopilot_package`에는 `behavior_tree` 인자가 없어 현재 Git 트리와 연동할 수 없었다. 이 설치본으로 시작한 Mac 주행은 비교 수치에서 제외했다. 현재 Git의 ROS 작업 공간을 별도로 빌드한 뒤 기존 회귀 테스트 26개를 통과했다. DWPP 원본은 Mac ARM64로 컴파일됐지만 RoboStack에서 Python 심볼을 찾지 못해 즉시 로드할 수 없었다. 임시 링크를 넣으면 Nav2가 로드됐으나 기존 설치본 문제 때문에 그 실행도 임무 성능 평가에서 제외했다.

서버용 비교 트리의 `IsPathValid`에 넣었던 문자열 타임아웃은 RoboStack에서 변환되지 않아, 코드에 반영한 버전은 Jazzy 공식 예제처럼 Nav2의 기존 타임아웃을 쓴다. 수정한 트리를 네이티브 `bt_navigator`로 실행했을 때 초기 경로를 유지했고, 유효성 실패와 10초 만료에서 각각 재계획했다. 총 3개 경로를 제어기에 전달하고 주행 액션이 성공했다. 이 검증은 실제 navigator와 모의 계획·제어 서버로 수행했다. 최신 패키지로 다시 빌드한 Mac의 720p SIL 기준군은 115.8초에 75점을 기록했고, 재사용군은 90초 준비 한도 내 Nav2 활성화를 끝내지 못했다. 따라서 Mac 전체 임무의 우위는 판정하지 않았다.

원본은 Mac의 `~/Library/Caches/com.woo.tb4-aruco-frames/ros-default-ab-20261126`, VM의 `/tmp/woo-ros-default-ab.o1m5Z2x3`, 3090 DEV의 `/workspace/mart_team2/tb4_isaac_20261116/noble_rootfs/tmp/woo-ros-default-ab.uRBF9PKD`에 있다. 서버에서 일부 실행의 종료 후 자동 채점이 실험 스크립트 수정과 겹쳐 실패해 저장된 임무·궤적을 기존 채점기로 다시 계산했다. 실기 주행이나 운영 릴리스 전환은 이 비교에 포함하지 않았다.

## SLAM 재생

실기 `20261126_143809`에서 카메라와 기존 `map→odom`을 빼고 원본 `/scan`, 바퀴 오도메트리 TF와 센서 TF를 세 방식에 공급했다. 입력 4,042개 중 수신 기록은 4,038~4,042개였다. 최종 occupancy grid와 출력 자세 396건은 세 방식에서 파일 SHA-256까지 일치했다. 실기 정답 지도는 없으므로 이 결과로 절대 정확도를 판단할 수 없다.

SIL에서는 기록된 P2 궤적에서 LiDAR 스캔과 오도메트리를 다시 생성했다. 시작 자세를 기준으로 정답 궤적에 맞춘 후 세 방식에 공통인 타임스탬프의 위치 오차를 계산했다. 별도 이상치 조건에는 후방 짧은 반사와 순간적인 오도메트리 오차를 넣었다.

| SIL 입력 | 공통 자세 수 | 제곱 손실 RMSE | Huber RMSE | Cauchy RMSE |
|---|---:|---:|---:|---:|
| 기본 잡음 | 569 | 7.47 cm | 6.12 cm | 6.16 cm |
| 후방 반사·오도메트리 이상치 | 671 | 8.85 cm | 8.83 cm | 8.75 cm |

강건 손실은 기존 센서 입력을 그대로 사용하고 그래프 제약의 이상치 영향만 줄인다. 정상 SIL에서 보인 약 1.3 cm의 이점은 이상치 조건에서 1 mm 이내로 줄었으며 실기 재생에서는 차이가 없었다. 이 결과로 SLAM 기본 손실을 바꿀 근거는 부족하다.
