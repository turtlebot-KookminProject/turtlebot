# 제공한 GitHub 4개 프로젝트의 실제 코드 비교

2026-11-10 공개 코드 정적 검토. 각 저장소의 기본 브랜치 commit을 고정해 읽었으며 해시와 검토 파일은 `sources.json`에 기록했다. 외부 프로젝트를 빌드하거나 시뮬레이터에서 실행한 결과는 아니다. 현재 우리 실행 설정은 변경하지 않았다.

## 1. Exploration_TargetLocalisation

[검토한 autopilot.py](https://github.com/LuigiVan01/Exploration_TargetLocalisation/blob/86d5d42051d4d1c86957790b7f304ff1cf351b0f/autopilot_package/autopilot_package/autopilot.py)

`/global_costmap/costmap`에서 후보를 찾고, 임의 샘플의 주변 미탐색 셀 수와 로봇과의 거리로 선택한다. 마커 관측 후 접근 목표로 전환하는 구조는 우리 과제와 유사하다. 다만 `cell_coordinates()`는 해상도 0.05를 고정하고 행을 ceil(index/width)로 계산한다. 셀 중심과 원점 회전을 반영하지 않는다. 경계 주변 검사도 1차원 인덱스라 행 경계를 넘어갈 수 있다. 후보 탐색의 반복문과 sleep은 지연 요인이다.

[aruco_node.py](https://github.com/LuigiVan01/Exploration_TargetLocalisation/blob/86d5d42051d4d1c86957790b7f304ff1cf351b0f/aruco_package/aruco_package/aruco_node.py)는 알려진 표식 크기로 pose를 계산하고 최신 TF로 map 변환한다. 우리 과제처럼 크기가 미공개라면 그대로 대체하기 어렵다. 우리 RGB-D 기반 추정과 영상 시각 TF를 유지하는 편이 적합하다고 판단했다.

**제공된 요약의 정정:** 최상위 LICENSE는 없지만 [autopilot_package/LICENSE](https://github.com/LuigiVan01/Exploration_TargetLocalisation/blob/86d5d42051d4d1c86957790b7f304ff1cf351b0f/autopilot_package/LICENSE), aruco_package/LICENSE, autopilot_physical_package/LICENSE에 Apache-2.0이 있고 setup.py에도 표시된다. 저장소 전체 모든 자산의 조건을 동일하게 확인했다는 의미는 아니다.

## 2. pizza-delivery-robot

[robonardo.py](https://github.com/simon-gardier/pizza-delivery-robot/blob/2a07832c16db9a414a762b3ff3c940c2511f1fe5/code/src/robonardo/robonardo/robonardo.py)

설명뿐인 프로젝트는 아니다. 탐색, Nav2 goal 전송/취소, 배송 전환, 중단·재개가 실제 소스에 구현되어 있다. 탐색 타이머는 5초이며 진행 중 goal이 있으면 그대로 유지한다. `distance_to_pos()`의 8방향 A*로 후보까지 우회 거리를 비교한다. 이 원리는 우리 지오데식 거리 기반 후보 평가와 같다.

주의할 차이는 셀 반경 기반 장애물 여유, 대각선 이동 시 코너 통과 검사 부재, 10개 고객·배송·목적지 회전 같은 다른 목표다. 지도 원점 회전도 좌표 변환에 반영하지 않는다. 따라서 임무 전체를 교체할 이유는 없다. 탐색 결과를 평가할 때 이동 중 목표를 계속 바꾸지 않는 점은 참고할 가치가 있다.

[aruco.py](https://github.com/simon-gardier/pizza-delivery-robot/blob/2a07832c16db9a414a762b3ff3c940c2511f1fe5/code/src/robonardo/robonardo/aruco.py)는 관측 이력을 평균내고 map 변환과 접근 위치를 제공한다. 현재 파일 목록에 LICENSE는 없고 setup.py는 미작성 표기다. 원본 코드를 프로젝트에 복사하지 않았다.

## 3. tiago-autonomous-pick-and-place

[task2_navigator.py](https://github.com/syed-waleed-ahmed/tiago-autonomous-pick-and-place/blob/e8f26557b43c8db2f635b3a67c3386f9cfde1057/tiago_exam/scripts/task2_navigator.py)

최근 3개 map 좌표가 평균 주위의 허용 반경 안에 드는지 검사하고, 벗어나면 이력을 비운다. 이후 접근 위치를 계산한다. 그러나 서로 다른 로봇 위치에서 관측했는지를 검사하는 다중 시점 검증은 아니다. 최신 TF를 사용하고 최초 확정된 접근 위치가 있으면 갱신을 건너뛴다.

접근 거리는 0.6m지만 실제 callback에서는 viewer_xy를 전달하므로 마커에서 로봇 쪽으로 향하는 접근 벡터를 쓴다. 무조건 마커 면의 정면 법선으로 접근한다고 해석하면 부정확하다. 고정 ID 26/238, AMCL, TIAGo 머리·팔 동작도 우리 조건과 다르다.

[task1_mapping.launch.py](https://github.com/syed-waleed-ahmed/tiago-autonomous-pick-and-place/blob/e8f26557b43c8db2f635b3a67c3386f9cfde1057/tiago_exam/launch/task1_mapping.launch.py)는 explore_lite를 실행하고 정해진 시각에 지도를 저장한다. 우리처럼 안정화와 도달 가능한 경계로 완료를 판단하는 구성과 차이가 있다.

우리도 현재 반복 프레임의 일관성을 검사하지만, 로봇 시점 간 baseline을 요구하는 진정한 다중 시점 검증은 아니다. 기존 기능을 이미 다중 시점 검증 완료라고 부르면 안 된다.

## 4. ros2-plansys2-aruco-explorer

[problem.pddl](https://github.com/mohamedeyaad/ros2-plansys2-aruco-explorer/blob/547f30e853dc80e4806179d60b7bfc563413fdec/arucobot_planning/pddl/problem.pddl)에 wp_start와 wp1~wp4 연결이 정의되어 있다. 사전 지도·정해진 waypoint 기반 임무 관리이므로 미지 환경의 frontier 탐색을 대신하지 않는다.

[take_picture_action_node.cpp](https://github.com/mohamedeyaad/ros2-plansys2-aruco-explorer/blob/547f30e853dc80e4806179d60b7bfc563413fdec/arucobot_planning/src/take_picture_action_node.cpp)는 마커 중앙 정렬 후 주석을 그린 이미지를 publish한다. 이 action에서 디스크 이미지 저장은 확인되지 않는다. 탐색 30초 timeout을 성공으로 반환하며, CAPTURING에서도 해당 ID의 재검출 여부와 별개로 이미지 publish 후 성공 처리한다. 우리 과제의 정면 정지 RGB 파일 증거와 동등한 완료 조건이 아니다. 검출 노드도 marker_size를 사용한다.

## 우리 구현에 대한 판단

| 필요한 기능 | 현재 우리 코드 | 이번 비교 결과 |
|---|---|---|
| 랜덤 장애물로 새 지도 작성 | SLAM mapping + frontier | 유지. 해상도·원점 회전·로봇 반경을 실제 map에서 반영 |
| 지도 작성 후 목표 탐색 | MAPPING → SEARCHING | 유지. 1번처럼 매핑 중 즉시 목표로 전환하지 않음 |
| 관측 위치 선택 | 새 관측 표면 이득 / 안전한 우회 거리 | 2번의 거리 평가와 방향이 일치하며, 우리 구현은 시야 가림·중복 관측도 반영 |
| map 좌표 추정 | RGB-D, 영상 시각 TF, 반복 관측·이상치 제거 | 표식 크기가 필요한 방식으로 교체하지 않음 |
| 정면 접근과 증거 | 관측 법선, 알려진 안전 공간, 정지·거리·각도 기준, PNG/JSON 파일 | 3·4번의 단순 접근/완료 조건으로 완화하지 않음 |
| 중단·재개 | goal 취소 완료를 받은 뒤 재계획, mission/stop | 2번과 유사한 구조가 이미 있음 |

지금은 새 프레임워크를 추가하기보다 현재 구현의 실제 완주 검증이 우선이다. 단계 전환까지 지도 구축이 끝나는지, 랜덤 가구 배치에서 관측 경로가 막히지 않는지, 3개 정면 RGB가 모두 파일로 남는지를 동일 조건에서 측정해야 한다. 추가 개선 후보는 로봇 이동 baseline을 요구하는 관측 검증과 큰 loop closure 후 마커 재관측이며, 이 4개가 그대로 해결해 주는 기능은 아니다.
