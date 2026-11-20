# 스튜디오 시뮬레이션 성능 개선

2026-11-04, 동일 노트북, 스튜디오 월드, 노트북 탑재 TurtleBot4, Gazebo GUI와 RViz 사용. 정상화 이후 15~20초 동안 ROS /clock 진행량을 실제 경과시간으로 나눴다. 서로 다른 구간이고 일부는 정지/일부는 주행이므로 엄밀한 장기 통제 실험은 아니다.

| 설정 | RTF | 기록 |
|---|---:|---|
| 원본, 1ms, 정지 | 0.137 | baseline.json |
| 시각 요소 배칭만, 1ms, 정지 | 0.151 | batched_1ms.json |
| 배칭 + 5ms, 정지 | 0.628 | batched_5ms.json |
| 배칭 + 10ms, 주행 포함 | 0.807 | batched_10ms.json |
| 10ms 주행 반복 측정 | 0.851 | moving_10ms.json |
| 수정된 기본 launch에서 주행 | 0.883 | default_10ms.json |

기본 실행 RTF 개선 약 6.46배. 주행 최고 odometry 0.40m/s, camera/scan 수신 약 8.85Hz(실제시간 기준), Nav2 목표 도달 확인. robot_pose.txt의 로봇 월드 pose에서 z≈-4.45mm, roll/pitch 작은 기울기이며 전도 현상은 관찰되지 않았다. camera.png는 배칭한 월드의 RGB 출력(주행선 보존)이다.

## 변경

- 정적 박스들을 같은 재질별 COLLADA 메시로 배칭. visual 수 3,610→418. 원본 SDF·collision·RGB 마커 크기/색/표면 좌표 유지. 파생 캐시 사용.
- 물리 간격 1ms→10ms. 충돌 연산과 /clock 배포 횟수 감소. 접촉 해석의 수치 정확도는 원본 1ms와 같다고 주장하지 않는다. 고정밀 비교에는 batch_visuals:=false 또는 physics_step:=0.001 사용.
- sparse frontier 경계마다 전역 EDT/argwhere 하던 연산을 bounding box + stand-off 여유 범위의 지역 연산으로 변경. 동일 저장 지도에서 결과 목적지 동일, 약 1.912→0.092초. frontier_benchmark.json 참조. 개선 전 소스도 보관.
- Nav2 BT 행동 응답 timeout 20→200ms.

전체 경로 탐색과 마커 3개 완료를 10분간 보장하는 검증은 아니다. 최종 기본 설정의 회귀 테스트는 tests.log 참조.

참고한 Gazebo 원본:
- https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/systems/scene_broadcaster/SceneBroadcaster.cc
- https://github.com/gazebosim/gz-sim/blob/main/tutorials/rendering_plugins.md

## 최종 재시작 확인

최종 코드·BT timeout 200ms로 일반 명령을 다시 실행. run_id=57ce8c659e15. live_final.json에서 RTF 0.827, 직진 최고 odometry 약 0.40m/s, 20초 구간 RGB 166장/scan 165회 수신. Nav2 목표 도달 2회와 실행 약 25.5초 시점 마커 1개 확정 확인. timeout으로 행동이 취소되는 메시지는 이 관찰 구간에서 없었음. 전체 회귀 테스트 22개 통과(tests.log).
