# 발견한 ArUco의 RViz 지도 표시

목표 발견 시 `/target_markers` MarkerArray에 `map` 좌표로 위치와 ID를 표시한다. 시나리오 정답이나 Gazebo 좌표를 읽지 않고 RGB-D 관측 좌표를 사용한다.

- 노란색 `SEEN`: 최소 3회 반복 관측된 추정 위치. 가까이 접근하기 전에도 표시한다. 마지막 관측이 5초보다 오래된 미확정 표식은 제거한다.
- 청록색 `CONFIRMED`: 기존 위치 확인 기준을 통과한 마커.
- 초록색 `CAPTURED`: 정면 RGB와 메타데이터 파일이 실제 저장된 마커.

표식은 직경 0.4m 구체와 0.85m 바닥 원판, 높이 0.6m 글자로 표현한다. 텍스트에 ID·상태·map x/y 좌표를 표시한다. 촬영 상태가 바뀌면 바로 갱신하며 1초마다 전체 스냅샷을 다시 발행한다. transient-local/reliable QoS로 늦게 켠 RViz에서도 표시한다. 새 실행의 오래된 잔상은 DELETEALL로 제거한다.

RViz의 고정 프레임은 `map`, 지도 시점은 TopDownOrtho, Scale 20, X 2/Y 5로 스튜디오 전체가 보이도록 조정했다. 이 초기 시야는 현재 스튜디오의 시작 자세에 맞춘 값이며 다른 장소에서는 조정할 수 있다. 탐색·위치 추정에는 사용되지 않는다.

`observed_markers.json`에는 표시 대상인 관측 위치를 저장한다. 기존 `markers.json`과 `markers.csv`는 확인된 위치를 저장한다. 미확정 추정 위치를 표시하는 것만으로 목표 발견 점수나 미션 성공으로 계산하지 않는다. `captures`에 실제 RGB·메타데이터가 있어야 촬영 완료다.

구현: `target_visualization.py`, `mission.py`, `rviz/mission.rviz`. 읽기 전용 `scripts/observe_target_visuals.py`는 실제 MarkerArray와 RViz 화면을 실행 결과의 `rviz_targets`에 저장한다.

검증은 색상·ID·map 좌표, 비정상 좌표 배제, 미확정 위치의 표시와 점수 분리, 1회 오검출 배제와 오래된 추정 제거, 늦게 연결한 ROS 구독자의 수신을 포함한다. [새 주행 결과·MP4·RViz 화면](../../../results/rollouts/20261110_rviz_targets_final/README.md): 마커 2개 위치·ID·촬영 완료 표시와 정면 RGB 저장을 확인했으며, 600초 제한에서 마지막 1개는 미완료다. 테스트 52개가 통과했다.
