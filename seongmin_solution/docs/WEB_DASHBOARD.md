# 실기 웹 대시보드

노트북에서 우리 ROS 토픽을 받아 보여주는 로컬 웹 서버다. `woo_solution`과 같은 3열 구성으로 주행 지도, 카메라 및 인식, 시간 예산 및 안전 상태를 표시한다. 주행 제어는 기존 임무 서비스와 최종 속도 게이트를 사용한다.

## 실행

```bash
cd seongmin_solution/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select osp_exploration
cd ..
./scripts/run_dashboard.sh
```

브라우저에서 http://127.0.0.1:8771 을 연다. 로봇/SLAM/우리 policy가 같은 ROS_DOMAIN_ID에서 실행돼 있어야 실제 데이터가 나온다. 서버만 실행하면 데이터 수신 대기 화면이 나온다. 기본 카메라는 /oakd/rgb/image_raw이며 `./scripts/run_dashboard.sh -p rgb_topic:=/다른_RGB_토픽`으로 바꿀 수 있다. CameraInfo와 depth도 다른 경우 `-p camera_info_topic:=... -p depth_topic:=...`로 지정한다.

우리 stack.launch.py 실행 인자에 `dashboard:=true dashboard_port:=8771`을 붙여 함께 띄울 수도 있다. RViz가 필요 없으면 `rviz:=false`를 추가한다. 동일 포트에 별도 대시보드를 중복 실행하지 않는다. 상단에서 시작, 비상정지, 정지 해제, 중단·저장을 실행할 수 있다. 비상정지는 최종 속도 게이트에서 0을 출력하며 임무 타이머는 계속 진행된다. 정지 해제 후에는 새 속도 명령부터 통과한다. 중단·저장은 임무를 종료하고 결과를 저장한다.

전역·지역 비용지도, LiDAR, 로봇 외곽과 실측 궤적을 ROS 좌표로 표시한다. 기존 RViz 창은 스택에서 그대로 실행한다. 웹에서도 지도 확대·이동·자동 맞춤, 클릭한 map 좌표, map TF 로봇 위치·방향, 계획 경로, 마커 ID/확정/촬영 상태, RGB, 센서 Hz/시각 차이, 배터리를 표시한다. 회전된 지도 원점을 반영하고 센서/임무 수신이 끊기면 상태를 표시한다.

## 저장

1. 브라우저에서 `기록 시작`을 누른다. 이 버튼은 로봇을 출발시키지 않는다.
2. 기본 기록: 약 1초 간격 telemetry.jsonl·카메라 JPEG, 최신 map.pgm/map.yaml, latest_state.json, session.json.
3. 원본 데이터가 필요하면 시작 전 `원본 ROS 토픽도 기록`을 체크한다. rosbag2로 map/TF/scan/odom/RGB/등록 depth/CameraInfo/plan/마커/임무 토픽을 기록한다. 카메라·깊이 데이터는 용량이 크다.
4. `기록 종료·저장` 후 세션의 `ZIP 다운로드`를 누른다. 활성 세션은 먼저 종료해야 내려받을 수 있다. 기록 종료는 로봇 정지가 아니다.

기본 경로는 seongmin_solution/results/web_recordings/web_날짜_시각_식별자/다. 자동 JPEG는 원본 무손실 RGB-D 전체 저장이 아니다. 원본 재생에는 rosbag 옵션을 사용한다. 센서가 없는 동안 실제 데이터가 만들어지지는 않는다. bag 프로세스가 실패하면 화면에 오류를 표시하고 rosbag.log에 원인을 남긴다. rosbag2가 설치되어 있어야 하며 기본 ROS Jazzy 설치에 없으면 ros-jazzy-rosbag2를 설치한다.

노드 종료 시 활성 기록을 종료한다. 비정상 강제 종료·전원 단절 시 bag/session이 완결되지 않을 수 있다. 재시작 시 과거 recording 세션을 완료로 위장하지 않는다. 재생 예: `ros2 bag info 기록폴더/bag`, `ros2 bag play 기록폴더/bag`. 실제 로봇 도메인과 분리한 도메인에서 재생한다.

## 접근 범위

127.0.0.1로만 바인딩한다. 인터넷에 ROS 데이터나 주행 제어를 공개하지 않는다. 다른 PC에서는 SSH 터널을 사용할 수 있다: `ssh -L 8771:127.0.0.1:8771 노트북계정@노트북주소` 후 해당 PC의 http://127.0.0.1:8771 에 접속한다. 앱으로 실제 로봇까지 SSH 접속하는 기능은 없다.

## 검증

[검증 기록](reviews/web_dashboard_20261118/)에 회귀 테스트 82개 통과, 격리 Domain96 ROS fixture 수신, 기록 시작/종료, rosbag 1,588메시지와 ZIP 내용, Firefox의 기록 버튼·종료·다운로드 링크 확인 결과를 저장했다. 스크린샷의 TEST DATA는 가상 검증 입력이며 실기 검증이라고 주장하지 않는다. 실제 주행 정책의 완주 성능은 별도 검증 대상이다.
