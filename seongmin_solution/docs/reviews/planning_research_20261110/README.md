# 인터넷 구현 조사와 과제 적용 (2026-11-10)

과제는 미지의 실내에서 새 지도를 만든 뒤 카메라로 ArUco를 찾고 접근·촬영하는 작업이다. 랜덤 가구 좌표를 알고 있다고 가정하지 않는다.

## 참고한 원자료와 선택

| 자료 | 확인한 원리 | 적용 판단 |
|---|---|---|
| [m-explore-ros2 / explore_lite](https://github.com/robo-friends/m-explore-ros2) | ROS 2 frontier 탐색, Nav2 이동 연계 | 지도 구축 단계의 기존 frontier 방식을 유지. 패키지를 통째로 교체하지 않음 |
| [Object Search and Localization for an Indoor Mobile Robot, Sjö 외](https://www.csc.kth.se/~patric/publications/osl-cit08.pdf) | 실내 지도에서 관측 위치·방향을 정하고 카메라로 공간을 확인하는 view planning | 목표 탐색에 관측 이득/이동 비용을 쓰는 자체 경량 구현 추가. 논문의 객체 확률 모델·줌·SIFT 시스템을 재현한 것은 아님 |
| [Nav2 Jazzy Smac Planner](https://api.nav2.org/nav2-jazzy/html/md_nav2_smac_planner_README.html), [Jazzy 구현](https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_smac_planner/src/smac_planner_2d.cpp) | 원형 로봇용 비용 기반 2D A*, 장애물 비용을 반영하는 경로 및 smoothing | 전역 플래너를 NavFn에서 `SmacPlanner2D`로 변경. 기존 controller·속도 설정 유지 |
| [opennav_coverage](https://github.com/open-navigation/opennav_coverage) | Fields2Cover 기반 영역 전체 커버리지 경로 | 바닥을 전부 훑는 경로보다 카메라로 목표를 찾는 관측 계획이 이번 과제에 직접 맞는다고 판단. 신규 의존성으로 도입하지 않음 |

마지막 열은 프로젝트 상황에 대한 구현 판단이며 원자료가 우리 과제에서 성능 우위를 입증한 것은 아니다. 외부 소스 코드를 복사하지 않았고, Nav2의 설치된 공식 플러그인을 사용한다.

## 적용한 동작

`MAPPING → 지도 스냅샷 저장 → SEARCHING → 마커 정면 접근·RGB 캡처` 순서는 유지한다.

`SEARCHING`에서 현재 SLAM 지도 위의 안전 지점을 1m 간격으로 샘플링한다. 각 지점에서 8개 방향의 카메라 시야를 평가한다. 시야의 25개 ray는 장애물·미탐색 셀에서 멈추므로 그 뒤의 면을 관측 이득으로 넣지 않는다. 새로 볼 것으로 예상되는 표면 수를 `1 + 이동 거리`로 나눈 점수로 다음 지점과 방향을 선택한다. 이동 거리는 벽을 돌아가는 알려진 자유 공간의 4방향 그래프 최단거리이며 직선거리가 아니다. 실제 실행 경로는 Nav2 Smac의 비용지도 기반 8방향 A*로 생성한다.

성공적으로 도착한 지점의 모델상 시야만 관측 기록에 반영하며, 1초간 카메라 방향을 유지한다. 관측 지점마다 360도 회전하지 않는다. 실패한 지점·방향은 잠시 재시도를 보류한다. 검출된 마커는 기존 RGB-D 관측값으로 정면 접근하고 정지·거리·각도·중앙 정렬 기준을 통과한 RGB만 증거로 저장한다.

미탐색 셀 통과는 금지(`allow_unknown: false`), planning tolerance는 0.125m, 비용 가중치 2.0이다. dependency에 `nav2_smac_planner`를 명시했다. 고정된 가구·마커 좌표, Gazebo world 또는 정답 JSON을 계획 입력으로 사용하지 않는다.

최단거리 계산을 컴파일된 SciPy sparse Dijkstra로 처리하고, ray 계산을 배열 연산으로 바꿨다. 후보 점수가 현재 최고 점수를 넘을 수 없는 경우 이후 후보 계산을 생략한다.

![실제 SLAM 지도에서 선택한 다음 관측 위치와 방향](next_view.png)

## 검증과 범위

- `tests.txt`: 전체 Python/ROS 테스트 **47개 통과**. 벽·미탐색 공간의 가림, 벽 우회 이동 거리, 중복 관측 억제, 실패 시 관측 기록 금지를 포함한다.
- `smac_action.json`: 실제 Gazebo/SLAM/Nav2에서 `ComputePathToPose` 성공. 약 1.3m의 단순 경로, 27개 pose, 약 0.023초(ROS action 왕복 포함). 복잡한 배치 전체의 성능을 뜻하지 않는다.
- `view_benchmark.json`: 직전 주행의 231×397 SLAM 지도에서 관측 후보 선택 3회 약 0.13~0.15초. 빈 관측 기록에서 시작한 단일 지도 표본이다.
- 새 구현으로 전체 매핑·목표 3개 촬영을 끝낸 완주 비교는 아직 하지 않았다. 이전 알고리즘보다 완주가 빠르다고 단정하지 않는다.

2D LiDAR 기반 가시성은 카메라 가시성의 근사다. 시야 65도, 거리 2.5m, 표면 단위 0.15m는 초기 설정이며 실제 카메라·마커 크기에 맞춘 검증이 필요하다. 높이 차이, 떠 있는 가구, 작은 표식의 가독성은 2D ray로 확정할 수 없다. 지도 loop closure에 따른 좌표 변화도 관측 중복 기록에 영향을 줄 수 있다. 실제 미션 완료는 이 모델이 아니라 마커 검출과 RGB 캡처로 판정한다.

코드: `ros2_ws/src/osp_exploration/osp_exploration/search_views.py`, `core.py`, `explorer.py`, `config/nav2.yaml`.
