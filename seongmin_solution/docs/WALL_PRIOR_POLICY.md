# 외벽 재사용과 당일 내부 SLAM 탐색

작업 영역은 seongmin_solution이다. `wall_prior:=true`로 새 policy를 선택한다. 예전 내부 가구·빈 공간·마커 정답을 가져오지 않고, 실측 SLAM에서 보정해 둔 외벽과 벽 구조물만 사용한다.

## 동작

1. **WALL_MAPPING**: 새 SLAM을 시작한다. 2.1m 이상 직선 벽 관측을 우선하는 frontier 목표로 이동한다. 영상에서 반복 관측된 마커는 이 단계부터 지도에 표시한다.
2. **정합 확인**: 현재 관측과 외벽 prior를 FFT 회전/이동 탐색, trimmed ICP로 맞춘다. 두 비평행 벽, 벽 표본 120개 이상, inlier≥65%, 중앙 오차≤0.10m, 회전 후보 구별 비율≥1.03, 외벽 점 93% 이상이 방 범위 안에 있고 시작 원점도 방 안에 있어야 한다. 위치·각도가 0.25m/3도 이내로 3회 연속 일치해야 적용한다.
3. **INTERIOR_MAPPING**: 정합된 외벽을 /map에 합성하고 내부는 현재 SLAM 관측으로만 채운다. 아직 안 본 내부는 Unknown이며 알려진 빈 공간으로 만들지 않는다. 도달 가능한 frontier를 먼저 탐색한다.
4. **SEARCHING**: 도달 가능한 의미 있는 frontier가 소진되고 지도 성장이 안정되면 카메라 탐색으로 전환한다. 매핑 중 누적한 신뢰 가능한 마커 힌트를 우선 재관측하고 기존 정면 접근·RGB 촬영을 수행한다.

현재 구현의 `/map`은 **계획·표시용 결합 지도**다. SLAM Toolbox는 `/slam/live_map`에서 새 pose graph와 지도 생성을 계속한다. 과거 전체 pose graph를 deserialize해서 재개한 구현은 아니다. 예전 가구가 남은 graph를 그대로 불러오는 것은 당일 랜덤 장애물 조건에 맞지 않아 사용하지 않았다. map frame 원점은 시작 위치를 유지하며 마커 좌표도 같은 frame이다.

직사각형 외벽만 보면 180도 등의 대칭을 구별하지 못할 수 있다. 이때는 벽에 붙은 고정 구조물의 실제 관측으로 후보를 구별한다. 단서가 부족하면 강제로 적용하지 않는다. 정합 미완료 상태가 75 ROS초를 넘으면 기존 새 SLAM 탐색으로 돌아가며, 이후 충분한 단서가 생기면 외벽을 적용할 수 있다. 적용 후 정합이 3회 연속 실패하면 prior를 철회한다.

inlier 비율은 **관측 벽의 일치율**, known_interior_fraction은 **내부 관측률**이다. 실제 위치를 맞혔다는 확률이나 오차 보증이 아니다. 시작 방향을 아는 경우 prior_yaw_hint에 rad 단위 힌트를 줄 수 있지만 이번 비교 실행은 힌트를 주지 않는다.

## 실행

```bash
cd seongmin_solution/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select osp_exploration
cd ..
# 기존 Gazebo 환경. 같은 seed로 이전 결과와 비교한다.
ROS_DOMAIN_ID=46 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
  ./scripts/run_mission.sh --random 1277090002 wall_prior:=true dashboard:=true
```

웹은 http://127.0.0.1:8771 에서 확인한다. auto_start:=false를 추가하면 /mission/start 전까지 이동하지 않는다. 기본 제한은 600초 wall clock이다. Gazebo와 실기 ROS 도메인을 분리한다. 다른 랜덤 배치는 --random 뒤 seed를 바꾸되 외벽은 같은 방이어야 한다.

실기에서는 기존 stack.launch.py 호출에 wall_prior:=true dashboard:=true를 추가한다. 현재 외벽 prior는 이 스튜디오 기준이므로 다른 장소에서 재사용하지 않는다. 기본 wall_prior=false는 기존 policy를 보존하기 위한 설정이다.

## 데이터와 제한

- 고정 prior: config/studio_wall_prior.pgm/yaml. 저장된 실측 지도에서 보정한 외벽·북측 구조물만 포함하며 내부에는 free 셀이 없다.
- 정합 노드: prior_mapper.py. 등록 계산은 별도 worker에서 수행해 ROS 수신을 막지 않는다.
- 정합 결과: 실험 폴더 prior_alignment.json, 단계 전환/적용 시각: planning_decisions.jsonl.
- 원시 SLAM: /slam/live_map, 결합 지도: /map, 상태: /prior/status. 웹/rosbag에도 이 토픽을 반영했다.
- 마커 후보는 반복 관측·불확실성 조건을 통과한 경우 600 ROS초까지 재관측 힌트로 유지한다. 힌트는 확정/촬영 완료와 구분한다.
- 정합은 위치 불확실성을 완전히 해결하거나 과거 마커 관측을 pose graph 보정에 따라 재투영하지 않는다. 최종 지도·마커 오차는 별도 평가한다.
- 전체 방의 100% 관측을 수학적으로 보장하는 종료 조건은 아니다. 도달 가능한 frontier·지도 안정성 기준을 사용하며 막힌 공간은 남을 수 있다.

## 검증

회귀 테스트 91개 통과. 원점/회전 정합, 비평행 벽 요구, 3회 일관성·정합 소실 철회, 내부 Unknown 유지·당일 장애물 보존, 폴더 이동 후 Gazebo 메시 캐시 재생성을 포함한다. 실험은 results/ex037_r에 저장한다. ex036_r은 이동 전 메시 캐시 경로 문제로 주행 전 기동 실패한 기록이다.

참고: [SLAM Toolbox의 pose graph 저장/재개 서비스](https://github.com/SteveMacenski/slam_toolbox), [Nav2의 static layer 지도 입력](https://docs.nav2.org/rolling/configuration_and_development/configuration_guide/core_servers/costmap_2d/costmap_plugins/static/). FFT/ICP 등록 접근은 팀원 prior_room.py의 접근을 참고해 외벽 전용으로 구현했다. 팀원 policy나 SIL 세계를 이번 주행에 사용하지 않는다.

## 이번 비교 결과

ex037_r: **297.92초(4분 58초), 3/3 정면 촬영**, 약 71.06m, 마커 XY RMSE 약 6.88cm. ex032_r의 같은 seed 결과 486.69초·101.93m 대비 이번 실행은 약 38.8% 빨랐다. 외벽 적용은 약 119.8초에 이뤄졌다. 단일 실행 비교이고 여러 변경·실행 부하가 함께 달라졌으므로 일반적인 개선율로 보장하지 않는다. [검증 보고서](reviews/wall_prior_policy_20261118/rollout_report.json).
