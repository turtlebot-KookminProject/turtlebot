# OSP 기능 검증 기록

검증일: 2026-11-04. Ubuntu 24.04 / ROS 2 Jazzy / Gazebo Sim 8.15.0 / OpenCV 4.6.

- `tests.log`: Python/ROS 테스트 10개 통과. 실제 ROS 서비스·토픽으로 시작 전 정지, 목표 3개 완료, 제한시간 종료, 종료 후 정지 및 파일 저장 검증.
- `map_roundtrip.json`, `map_server.log`: 내보낸 PGM/YAML을 실제 Nav2 map_server로 재로딩하여 자유·점유·미지 값 `[0,100,-1,-1]` 보존 검증.
- `studio_load.log`: 연습 목표물을 추가한 스튜디오 월드의 Gazebo 서버 로딩 및 1,000 스텝 실행.
- `baseline_integration.json`, `baseline_score.json`, `baseline_results/`: 초기 통합 실행에서 RGB-D로 실제 ID 3개를 검출하고 231.21초에 종료. 위치 오차 약 8.1cm, 8.1cm, 45.6cm. 실행 중 네트워크 인터페이스의 multicast 오류와 Nav2 heartbeat 단절이 있어 안정성·위치 융합 개선의 근거로 사용.
- `loopback.log`, `loopback_integration.json`: 로컬 인터페이스 설정 후 30초 자동 시작·시간 초과 실행. 실제 카메라·깊이·LiDAR·지도 출력 및 종료 확인. multicast/heartbeat 오류 재발 없음.
- `integration.json`, `score.json`, `final_results/`: 최종 기본 600초 설정에서 **317.51초에 3개 모두 발견**. ID 621/748/848 일치, 잘못 확정한 ID 없음. 위치 오차 **21.1 / 15.0 / 7.1cm**, RMSE **15.5cm**. 가까운 관측을 우선하는 위치 융합과 로컬 통신 적용. 마지막 내보내기는 검증된 최신 trinary exporter로 수행.
- `stopped_velocity.json`: 종료 후 최종 /cmd_vel의 연속 0 속도 샘플 확인.
- `quality_300s_integration.json`: 중간 5분 테스트에서는 접근 지연으로 2/3개 후 시간 초과. 최종 실행은 여유 공간 0.32m, 행동 재시도 45초, 과제 기본 제한 600초를 적용.
- `rviz.png`: RViz의 지도·TF·LiDAR·목표물 ID 위치 실제 화면 캡처.
- `map_with_markers.png`: 내보낸 지도와 검출 좌표를 독립적으로 그린 결과 그림. Gazebo 또는 RViz 스크린샷은 아님.
- `camera.png`: 시뮬레이션 로봇의 실제 카메라 영상.

RViz 시작 시 GLSL sampler 경고가 한 번 출력됐지만 지도 및 ID 표시는 정상 렌더링되는 것을 화면으로 확인했습니다. 같은 증상이 [RViz upstream issue #463](https://github.com/ros2/rviz/issues/463)에 보고되어 있습니다. 패키지·시스템 shader 파일을 임의 수정하지 않았습니다.

주입한 합성 마커 메시지를 사용한 ROS 단위 테스트와, 실제 Gazebo RGB-D 영상을 사용한 통합 검사를 구분합니다. 정답 파일은 종료 후 위치 오차 평가 도구에서만 사용하며, 탐색·인식 노드는 읽지 않습니다. 합성 연습실 한 배치에 대한 결과이며 실제 스튜디오·실제 로봇의 성능 보장이 아닙니다.
