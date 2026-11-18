# 스튜디오 로봇 표시 확인

2026-11-04: 로봇 생성 성공과 pose를 확인했으나 기존 GUI에서는 형상을 찾기 어려웠습니다. Gazebo 서버와 GUI를 분리하고, 생성 프로세스 종료 후 GUI를 열도록 변경했습니다. 초기 카메라는 시작 위치 근처를 바라보고 CameraTracking과 모델 목록을 제공합니다.

`studio_robot_visible.png`는 수정 후 실제 Gazebo에서 스튜디오 도로 위 TurtleBot4 Standard를 확인한 화면입니다. 물리 로봇을 재제작하거나 크기를 확대하지 않았습니다. `scripts/focus_robot.sh`의 `/gui/move_to` 응답도 `data: true`로 확인했습니다.

현재 확인 실행은 `./scripts/run_mission.sh rviz:=false`이며 RViz를 제외한 ROS 스택과 Gazebo를 실행했습니다. RViz RobotModel은 설정에 추가했으며 이번 표시 확인에서는 RViz 창을 함께 실행하지 않았습니다.
