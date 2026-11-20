# 지도 보정·정면 RGB 촬영·대기시간 개선

## 확인한 결과

2026-11-04, 스튜디오 Gazebo/RViz 실행에서 검증했다. 기존 실행 57ce8c659e15는 마커 3개를 133.66초에 인식해 종료했지만 정지 사진은 저장하지 않았고 지도 외벽이 휘었다. 바퀴 odometry와 실제 자세를 대조했을 때 종료 방향에 약 25도 차이가 있었다.

보정 실행 7664d8fe76ff에서는 마커 **848, 621 두 개**에 대해 접근·정지·RGB 저장·다음 목표 이동까지 성공했다. 각각의 원본 RGB와 메타데이터는 results/ex018/captures/에 있다. 사진의 ID는 강화한 검출 설정(오류 비트 보정 0)으로 다시 읽어 일치함을 확인했다(capture_checks.json). 이 실행은 334.35초에 개발 검증을 위해 정지했으며 **3개 모두 촬영한 완료 실행은 아니다**. 최종 코드의 작은 마커 제외와 오래된 후보 제거 변경 후에는 전체 자율주행을 다시 완주하지 않았다.

848 촬영: 정면 정지 후 약1.42초에 저장, 저장 후 약1.02초에 다음 목표. 621 촬영: 정지 후 약1.33초에 저장. 저장 메타데이터에 실측 센서 거리, 면 각도, 속도와 정지 지속시간이 남아 있다.

지도는 앞선 실행의 휜 경계보다 수평·수직 외벽이 유지되는 것을 확인했다. map_comparison.png는 관측된 점유지도를 그대로 비교한 것으로, 지도 모양을 직사각형으로 강제로 맞춘 결과가 아니다. 경로와 관측 범위가 다른 실행 간 시각 비교이며 동일 경로의 정밀 오차 검증은 아니다.

## 적용한 코드

- sim_sensor_adapter + robot_localization: 바퀴 속도와 IMU 방향/각속도 융합. Gazebo world pose·목표물 정답 좌표는 런타임이 읽지 않는다.
- EKF가 odom→base_footprint, IMU가 base_footprint→base_link 기울기를 담당. 센서 프레임/covariance 정규화. 평면화한 IMU를 EKF에 보내 동적 TF 대기로 필터가 지연되는 것을 방지.
- scan_projector: 스캔 시각 TF로 LiDAR 끝점을 수평 평면에 투영, 바닥/높은 표면 제거. 거부 빔은 NaN으로 표시.
- 720개 LiDAR 샘플, SLAM 최소 입력 간격0.1초. 최고속도0.40m/s 유지, 급가속 완화. performance.json에서 RTF 약0.75.
- marker_detector/inspection: 등록 깊이 평면으로 면 방향 추정, 정면의 알려진 안전한 지점으로 접근. 완전히 보이는 해당 ID를 정지 상태에서 다시 검출한 영상만 원본 RGB PNG로 저장.
- Explorer/Gate: 촬영 중 정지 보장, 성공 후 즉시 재탐색. 실패 대기는3초(ROS 시간), 재시도 최소60초 후. 3초 이상 지난 미확정 관측은 추적에서 제외. 검출 크기14px 이상, 오류 비트 보정0.
- Mission: 3개 ID의 유효 촬영 파일이 있어야 all_targets_captured로 완료. 사진이 없으면 인식만으로 종료하지 않음.
- 기존 setup.py의 __pycache__ 디렉터리 복사 오류를 수정해 새 노드·설정 설치 가능. OpenCV4.6에서 안전한 DetectorParameters_create API 선택.

## 검증 범위와 다음 작업

전체 회귀 테스트 **30개 통과**(tests.log), 패키지 빌드 성공(build.log). 지도·캡처 기하, 바닥 제거, 노드 초기화, 촬영 성공 즉시 정지 해제, 실패 후3초 이탈, 오래된 후보 제외, 재시작 시 사진 복구, 3개 인식만으로 미완료인 상태를 검증한다.

다음 실행은 저장소 루트에서 ./scripts/run_mission.sh. 새 SLAM으로 지도/촬영을 다시 시작한다. 남은 확인은 최종 변경으로 스튜디오에서 **3개 모두 촬영해 600초 안에 완료하는 전체 실행**, 같은 경로에서 벽 직선성/치수 오차 비교, 실제 하드웨어 튜닝이다.

사용자의 정리 요청에 따라 Gazebo, RViz, 모든 미션/센서 노드는 종료했다.

참고 원본: https://github.com/cra-ros-pkg/robot_localization/blob/ros2/params/ekf.yaml , https://github.com/SteveMacenski/slam_toolbox/blob/ros2/README.md
