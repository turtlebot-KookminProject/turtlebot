# Native Ubuntu LAN 연결 기록 · 2026-11-18

이 노트북에서 실제 팀원 소스를 설치하고 TurtleBot4 LAN 연결을 확인했다. 기존 문서의 Parallels/Zenoh 환경과 별개로 **노트북에서 ROS DDS를 직접 사용**한다. 기존 SIL 결과와 이 연결 시험을 혼동하지 않는다.

## 확인된 구성

- 노트북 유선 192.168.185.5, 로봇 192.168.185.3.
- 로봇 /etc/turtlebot4/setup.bash: Domain 0, rmw_fastrtps_cpp.
- 원본 bundle SHA-256은 저장소 source_bundle_manifest.json에 기록.
- 로컬 install_laptop.sh --no-apt: 두 ROS 패키지 빌드와 import 성공.
- 격리된 Domain 97 / LOCALHOST smoke 시험: 64개 PASS, 실패 0개.
- 카메라 RGB-D 640×360 약 6Hz, 12초 점검 exact pair 68개.
- scan 약 7.67Hz, odom 약 19.85Hz, TF·reset_pose·배터리·도킹·바퀴·명령 타입 점검 통과.

## 로봇 준비

로봇 SSH 접속 인증과 /etc/turtlebot4/setup.bash가 필요하다. 노트북 shell의 ROS 환경이 비어 있어도 로봇 서비스는 Domain 0에서 동작할 수 있다.

기존 무선 세션의 `tb4-demo-*` 서비스와 조이스틱이 `/cmd_vel`을 발행하면 자율주행 guard가 차단한다. 기존 세션을 종료하고, 다른 운영자가 다시 켜지 않도록 조율한다. **중복 발행자를 허용하도록 guard를 우회하지 않는다.**

이번 연결에서 로봇에 이미 설치돼 있던 helper로 다음을 수행했다.

```bash
# 로봇 SSH 터미널. 해당 경로가 설치된 로봇에서만 사용.
bash /home/ubuntu/tb4_demo_wireless/robot_demo.bash stop
source /etc/turtlebot4/setup.bash
python3 /home/ubuntu/tb4_demo_wireless/robot_camera.py rgbd
```

조이스틱 프로세스는 이번 연결 중 일시 종료했다. 메인 turtlebot4.service는 유지했고 영구 bringup 설정은 바꾸지 않았다. 재부팅/bringup 재시작 후 조이스틱이 다시 생길 수 있다. 관련 노드가 필요한 경우 분리된 `ros2 launch turtlebot4_bringup joy_teleop.launch.py` 실행 또는 원래 bringup 절차로 복원한다. 자율주행과 동시에 실행하지 않는다.

설치 묶음에는 `robot_camera.py`가 참조하는 `oakd_mission_rgbd.yaml`이 빠져 있었다. 해당 로봇의 기존 운영 profile을 복사해 저장소 `demo/wireless/`에 보완했다. 해시는 hardware_profile_provenance.json에 기록했다. 이 추가 파일은 원본 archive의 manifest와 별도 출처다.

## 노트북에서 실행

Gazebo와 이전 SLAM/Nav2를 먼저 종료한다. 명령은 로봇 SSH 안이 아니라 **로컬 Ubuntu 터미널**에서 실행한다.

```bash
cd ~/tb4_demo/demo
export TB4_DOMAIN=0 TB4_RMW=rmw_fastrtps_cpp
source demo_env.bash
bash demo.sh preflight
```

READY를 확인한 다음 로봇을 넓은 바닥 출발 위치에 정지시킨 상태로 준비한다.

```bash
bash demo.sh start --speed 0.15 --max-w 0.5 --targets 3 --time-limit 60
# READY가 나온 뒤 별도 터미널에서 먼저 정지 콘솔을 연다.
bash demo.sh console
# 준비 터미널에서 시작한다.
bash demo.sh go
```

`console`의 Space/k는 비상정지, a는 중단·저장이다. 정상 종료/중단 후 `bash demo.sh stop`으로 스택을 종료한다. 60초는 연결 시험 값이며 600초 전체 임무를 검증한 것이 아니다.

첫 시험 `ex033_r`은 기존 무선 명령 필터가 다시 생성돼 초반에 차단됐고, 이를 정리한 뒤 회전 명령과 실제 odometry 각속도를 확인했다. 최대 명령 각속도 0.5rad/s, 최대 실측 각속도 약 0.588rad/s, 평면 누적 이동 약 0.019m였다. 전방 약 0.11–0.12m 장애물로 전진이 차단돼 충분한 이동을 검증하지 못했다. 60초 제한으로 자동 정지·저장했다. 성공한 자율탐색 시연으로 간주하지 않는다.
