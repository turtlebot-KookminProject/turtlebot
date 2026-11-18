# 주행 중단 및 경로 추종 개선 기록

## 저장한 실행

- 날짜: 2026-11-04
- 결과: `results/ex011/`
- 사용자 요청으로 `/mission/stop`, `/mission/save` 성공 확인 후 launch 종료. Gazebo, RViz, 미션 노드 종료 확인.
- 실제 경과시간: 548.19초. 확정 마커: 1/3. 종료 사유: operator_stop.
- 지도: map.pgm/map.yaml, 지도 그림: map_with_markers.png.
- 마커: markers.csv/markers.json. 미션 상태: mission.json.
- 로그: launch.log. 이전 관찰 도구의 motion_observer.json은 앞선 실행과 현재 실행을 함께 관찰했으며 마지막 상태도 503초 시점이므로, 누적 거리와 종료 상태의 근거로 쓰면 안 됨. 최종 상태는 mission.json 기준.
- 변경 전 config 전체와 explorer.py도 같은 결과 폴더에 백업.

## 답답한 주행의 직접 원인

로그에서 긴 목표를 향해 주행하는 중에도 약 45~46초마다 explorer가 취소했다. 취소 직후에도 need_spin을 켜서 약 46초짜리 제자리 회전을 반복했다. 성공, 실패, 취소를 구분하지 않았다. 목표가 6.7m 거리일 때 0.22m/s 최대 속도로도 이상적인 직진에 약 30초의 시뮬레이션 시간이 필요한데, 느린 시뮬레이터에서 실제시간 45초의 고정 취소는 지나치게 짧다. 직전 변경은 자동 출발만 해결했으며, 지속 탐색의 효율을 충분히 검증하지 못했다.

## 적용한 변경

1. 공개 m-explore-ros2 구현의 진행 감시 원칙을 참고해 남은 경로가 10cm 이상 감소할 때 watchdog을 갱신. 총 45초 제한 제거. 20초간 진행이 없을 때 한 번만 취소.
2. watchdog과 방문 재시도/회전 간격은 ROS 시간 사용. 과제 종료의 실제시간 600초 제한은 유지.
3. 초기 강제 회전과 frontier 도착/실패/취소 후 매번 회전 제거. 카메라 inspection 성공 또는 목적지 고갈에만 360도 관찰, 최소 60초 간격.
4. Nav2 Jazzy 공식 RPP 컨트롤러로 교체. 속도에 따른 lookahead와 곡률/장애물 감속, 충돌 검사를 활성화. 최대 속도 0.22m/s 유지. MPPI의 샘플링 연산을 제거해 CPU 부담 감소를 기대하지만, 실제 RTF 개선치는 측정하지 않음.
5. Nav2 progress checker를 10초/0.5m에서 20초/0.15m로 조정. 저속 안전 회피 중 불필요한 실패 방지 목적. 전역 NavFn 계획기는 유지.

## 참고한 공개 원본

- Nav2 Jazzy RPP: https://api.nav2.org/nav2-jazzy/html/md_nav2_regulated_pure_pursuit_controller_README.html
- Jazzy RPP 파라미터 원본: https://github.com/ros-navigation/navigation2/blob/jazzy/nav2_regulated_pure_pursuit_controller/src/parameter_handler.cpp
- m-explore-ros2 진행 감시 원본: https://github.com/robo-friends/m-explore-ros2/blob/main/explore/src/explore.cpp

외부 탐색 패키지를 통째로 설치하거나 소스를 복사한 것이 아니라 진행 감시 원칙을 기존 탐색기에 적용했고, RPP는 이미 설치된 공식 Nav2 플러그인을 설정했다.

## 검증과 다음 실행

- 전체 Python/ROS 회귀 테스트 결과는 validation.log 참고. 진행 중 45초 이후 목표 유지, 정체 시 한 번만 취소, 취소 후 강제 회전 없음, inspection 성공 후 회전, 초기 빈 피드백을 검증.
- 시뮬레이터 없이 별도 ROS 도메인에서 실제 controller_server configure 성공, RPP 플러그인 로딩 확인. rpp_configure.log 참고.
- 사용자 요청대로 전체 시뮬레이터 재실행은 하지 않음. 변경 후 실제 이동의 부드러움, 실제시간 대비 시뮬레이션 시간, 10분간 발견 수는 아직 미검증.
- 다음 실행: 저장소 루트에서 `./scripts/run_mission.sh`. 비교 시 동일 월드/시작점/노트북/600초 조건을 사용하고 목표 취소 횟수, 회전시간, 이동거리, 알려진 지도 면적, 확정 마커 수를 기록할 것.

## 후속 속도 증가 (실행 cc0fbf723bb6)

사용자 요청으로 실행 중 RPP desired_linear_vel=0.40, rotate_to_heading_angular_vel=0.90, regulated_linear_scaling_min_speed=0.12, velocity_smoother max_velocity=[0.40,0,1.0], min_velocity=[-0.1,0,-1.0]를 적용했고 모두 set 성공. 같은 값을 nav2.yaml에 저장. 10초 구간 관측에서 최종 cmd_vel 0.40m/s, odometry 약 0.40m/s 확인. /clock 기반 RTF는 약 0.105로, 실제 화면 속도는 여전히 시뮬레이션 부하의 영향을 받음. 충돌 감시 설정은 유지.

## 최종 저장 및 종료

`results/ex012/README.md`에 이번 실행 요약 저장. 지도·마커·실행 로그·종료 당시 설정과 RViz 실제 화면(`rviz_final.png`), 지도 그림(`map_with_markers.png`)을 보관. 사용자 요청으로 정지/저장 후 전체 launch 종료.

## 실제 느림 해결: RTF와 frontier 계산

성능 변경 및 측정 기록: `kookmin_gazebo/docs/validation/performance/README.md`. 같은 GUI 조건에서 RTF 0.137→0.883. 시각 요소 배칭, 10ms 물리 간격, 경계 탐색 지역 계산, BT 응답 timeout 200ms 반영. 원본 월드 보존. 0.40m/s 속도 상한과 실제시간 600초 제한 유지. 다음 실행은 일반 `./scripts/run_mission.sh`로 개선 설정 적용.

최종 실행 확인: `results/ex015/`. RTF 재측정 0.827(약 6.05배), 최고 odometry 0.40m/s. 실행 약25.5초 시점 마커1개 확정, Nav2 목표 도달2회. 테스트22개 통과. Gazebo/RViz 포함 실행 중이며 기본600초 제한. 로그 복사본은 기록 시점까지의 내용, 실행 중 전체 로그는 /tmp/osp_fast_live.log.

## 최종 정리: 지도/정면 RGB/머무는 시간

사용자 정리 요청으로 전부 종료. 코드 최종 상태와 검증 근거: `kookmin_gazebo/docs/validation/inspection/README.md`. IMU 융합·스캔 수평 투영으로 휜 벽 개선, 실험 7664d8fe76ff에서 848/621 정지 RGB2장 실제 저장. 사진/메타데이터·지도·로그 보존. 대기는 최대3초(ROS 시간), 촬영 성공 즉시 다음 탐색, 오래된 미확정 후보 제거. 전체30개 테스트 통과. **최종 코드로 3개 모두 촬영하는 전체600초 실행은 아직 검증하지 않음.** 다음 작업은 이 완주 검증부터.

## 전체 주행 영상 및 사용자 중단 (2026-11-04)

`results/ex021/`에 전체 진행 녹화 full_drive.webm와 로그/지도/RViz 사진 저장. 사용자 요청에 따라510.24초 operator_stop, 발견/촬영0개. 정상 완주 아님. 약13.27m 이동 뒤 탐색 후보 생성이 막혀 제자리 관찰 반복. planning_diagnostics.json에서 현재 셀clearance0.304m<탐색0.32m, 후보0개.0.28m에서는frontier18/inspection176개. **이 문제는 아직 수정하지 않음. 다음 작업 최우선.** 주행 중 파라미터 조작 없음. 사용자 요청에 따라 GUI만 고정 탑뷰로 변경했으며 이후 녹화 기본도 top. 모든 실행 종료.
