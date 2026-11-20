# 강의 검토 후 Gazebo 프로젝트 개선

기존 `osp_exploration`을 개선했다. `team_solution` 자료 저장소/원본은 이번 변경 대상이 아니다. 검토 근거는 [강의자료 검토](../course_materials_20261118/README.md)다.

## 구현한 변경

| 변경 | 기존 | 개선 |
|---|---|---|
| 목표별 도착 조건 | 모든 목표 xy 0.08m / yaw 0.025rad | frontier 이동만 xy 0.12m / yaw 0.15rad. camera view·marker_front는 기존 엄격 기준 유지 |
| Goal checker 선택 | 단일 checker | 목표별 BT의 FollowPath.goal_checker_id를 명시해 전역 파라미터 변경 경합 방지 |
| 마커 불확실성 | 중앙값·고정 0.5m gate | 중앙값 유지 + 관측 산포/거리 기반 보수적 covariance, Mahalanobis gate |
| track 회복 | 초기 위치와 0.5m 이상 차이면 계속 거절 | 가까운 관측이 5회 이상, 0.8초 이상 서로 0.12m 내 일관되면 재초기화. generation 기록 |
| 관측 이력 | map 좌표 점만 보관 | camera 좌표·image stamp·map←camera TF·수용 여부·track generation을 JSONL에 기록 |
| 카메라 coverage | 목표 도착/회전 보간 pose로 표면 봤음 처리 | 정렬 RGB-D·정확한 영상시각 TF·유효 깊이·최신 odom을 만족한 실제 영상에서만 표면 기록 |
| 방문 완료 | Nav2 성공이면 완료 | 성공 + 최근 0.75초 내 실제 카메라 pose가 목표 0.4m/0.2rad 내에 있어야 완료 |
| 매핑 중 마커 힌트 | 미확정 cue 3초 뒤 제외 | 5회 이상·covariance trace≤0.09m²인 힌트는 최대 600 ROS초 유지하여 재관측에 사용. 확정/촬영 증거로 승격하지 않음 |
| 실기 센서 점검 | 개별 토픽 수동 확인 | 읽기 전용 센서/시각/TF 진단 스크립트 추가 |

`core.LandmarkTrack` covariance는 독립 프레임 수로 나누지 않는다. 같은 SLAM pose 오차를 공유하는 연속 관측을 많이 받았다고 불확실성이 0에 가까워지지 않는다. 거리별 sigma=0.05+0.015×거리²(m)는 보수적 초기 모델이며 실기 보정값은 아니다. covariance floor와 기존 0.5m 절대 gate를 함께 적용한다. 멀어진 관측은 가까운 좋은 track을 덮어쓰지 않는다. 단일 점프와 오락가락하는 관측은 재초기화하지 않는다. covariance gate 11.345는 3차원 innovation에 사용한다.

카메라 coverage는 최소 20% 유효 깊이, 영상/odom 시각 차이 0.3초 이내, 각속도 0.35rad/s 이하의 실제 프레임에서 갱신된다. 프레임당 약 0.25초 간격으로 알리고, 수신자는 0.75초보다 오래된/미래 프레임과 다른 run을 거절한다. 화각은 CameraInfo로 구한다. **표면 선택 자체는 여전히 2D 지도 ray proxy**라 개별 표면의 픽셀 해상도·수직 화각·마커 가독성을 보장하지 않는다. 이를 실제 촬영 성공으로 계산하지 않는다.

## 실기 준비 진단

```bash
source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python3 scripts/check_robot_ready.py --seconds 15 \
  --rgb /실제_rectified_rgb_topic \
  --depth /실제_rgb_registered_depth_topic \
  --info /실제_rectified_camera_info_topic
```

scan/odom/RGB/depth의 수신 Hz, 지연 median/p95, 미래 stamp 수, RGB-D 25ms 이내 쌍·exact 쌍, 크기·CameraInfo D, odom←base_link·base_link←camera TF를 보고한다. 이 스크립트는 명령·시계·네트워크를 변경하지 않는다. `sensor_transport_ready`는 센서 전송 진단만 의미한다. 배터리·hazard·명령 경로·깊이 등록 여부를 확인하지 않았으므로 `ready_to_drive`를 true로 만들지 않는다. 차원/시각 일치만으로 RGB 정합을 보장하지 않는다. 실제 로봇 연결 검증은 아직 하지 않았다.

## 검증과 비교

- 회귀 테스트 **77개 통과**: [tests.txt](tests.txt). covariance 하한, 일관된 점프의 회복, 불일치 점프 거절, 실제 영상 없는 성공의 coverage 거절, 프레임 시각/run 검사, 장기 힌트 만료, 목표별 BT 선택을 포함한다.
- Jazzy 설치본의 FollowPath BT 포트 정의에서 goal_checker_id 지원을 확인했다. navigation XML은 Nav2 기본 재계획·복구 트리를 기반으로 하고 checker만 명시했다.
- 비교 주행: `ex032_r`, 기존 `ex031_r`과 같은 seed `1277090002`. fresh SLAM, 목표 정답 미주입, 고정 탑뷰 녹화. **486.69초에 3/3 정면 촬영 완료**, 주행 101.93m, 수동 주행 개입 0회. [실험 결과](../../../results/ex032_r/README.md), [원속도 MP4](../../../results/ex032_r/full_drive.mp4), [4배속 MP4](../../../results/ex032_r/full_drive_4x.mp4), [최종 RViz](../../../results/ex032_r/rviz_targets/final.png).

## 이번에 적용하지 않은 항목

- pose graph 최적화 이후 과거 모든 관측을 보정 trajectory로 재투영하는 기능. 원시 관측 기록과 재관측 회복 기반은 추가했지만 비강체 SLAM 보정을 완전히 해결한 것은 아니다. 최신 map←odom 하나로 과거 점을 일괄 옮기지 않는다.
- SLAM→AMCL 전환, sync SLAM 교체, MPPI 교체. 새로운 제어기와 위 변경을 동시에 섞지 않고 현 기준을 비교한다.
- 팀원 솔루션의 실기 네트워크/비상정지/가상 벽 기능 이식. 팀원 문서만으로 구현·검증됐다고 간주하지 않는다.

baseline/에는 변경 전 관련 소스를, source_hashes.json에는 비교 실행의 변경 파일 hash를 보존한다.

## 동일 배치 비교 결과와 남은 문제

| 지표 | ex031_r | ex032_r |
|---|---:|---:|
| 정면 촬영 | 3/3 | 3/3 |
| 완료 시간 | 504.09초 | 486.69초 |
| 이동거리 | 98.60m | 101.93m |
| 마커 XY RMSE · 명목 spawn 정합 | 5.49cm | 9.01cm |

완료는 약 17.39초(3.45%) 빨랐지만 거리는 3.33m 늘었고, 좌표 RMSE도 증가했다. 86·505번은 각각 약 2.45/2.33cm이고 248번이 약 15.23cm로 전체 오차를 키웠다. **정확도가 개선됐다고 주장할 결과는 아니다.** 서로 다른 시점의 실행 부하·SLAM/경로 선택 변동도 있어 각 변경의 독립 효과를 분리하지 못했다. 이 비교는 1개 seed에 대한 각 1회 주행이며 실기 정확도가 아니다.

3장 모두 Original ArUco strict 설정으로 해당 ID를 재검출하고 기존 거리·정면각·정지 품질 기준을 통과했다. 원시 마커 관측 156건 중 5건을 거절했고 track reset은 0건이었다. 실제 camera evidence는 마지막 계획 이벤트 기준 1034프레임이었다. 재초기화 동작은 이번 주행에서는 발생하지 않았고 회귀 테스트로 확인했다.

읽기 전용 센서 진단을 Gazebo에서 8초 실행해 exact RGB-D 64쌍과 TF 연결을 확인했다. scan median 지연 0.11초가 이 스크립트의 엄격한 0.1초 기준을 넘어 sensor_transport_ready는 false였다. 이 결과를 감추거나 실기 준비 완료로 간주하지 않았다.

후속 우선순위는 저장된 마커 관측과 최종 pose graph 사이 좌표 일관성 진단, 도착 직후 영상 도착을 기다리는 관측 완료 처리, 사전 고정한 여러 seed 비교다. covariance만으로 SLAM의 공통 bias를 없앨 수 없으며 원시 관측 기록을 활용해 지도 보정과 표식 위치의 오차를 분리해서 평가해야 한다.
