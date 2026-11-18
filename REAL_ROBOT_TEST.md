# 실제 로봇 주행 테스트

명령은 별도 표시가 없으면 **노트북 Ubuntu 로컬 터미널**에서 실행한다. 두 policy와 Gazebo를 동시에 실행하지 않는다. 첫 시험은 도크 밖의 넓은 바닥에서 주변을 확인하고 진행한다. 현재 연결 기록은 Domain 0, FastDDS, 유선 노트북 192.168.185.5 / 로봇 192.168.185.3이다. 다른 로봇에서는 실제 설정으로 바꾼다.

## 공통 준비

1. LAN/USB 어댑터를 연결한다. `ping -c 3 192.168.185.3`으로 확인한다.
2. `ssh tb4_lan`으로 접속한다. 이 별칭과 키는 현재 노트북의 로컬 설정이며 Git에 포함되지 않는다. 다른 노트북에서는 SSH 인증을 별도로 설정한다.
3. 로봇 SSH에서 기존 무선 명령 경로를 종료하고 카메라를 준비한다. 아래 helper는 현재 로봇에 설치된 경로다.

```bash
bash /home/ubuntu/tb4_demo_wireless/robot_demo.bash stop
source /etc/turtlebot4/setup.bash
python3 /home/ubuntu/tb4_demo_wireless/robot_camera.py rgbd
```

4. 조이스틱/다른 policy의 `/cmd_vel` 발행자를 종료한다. 센서 bringup 전체를 끄지 않는다. 이전 연결에서 기본 joy 노드는 일시 종료했지만 재부팅하면 다시 실행될 수 있다. 중복 발행자를 허용하도록 guard를 우회하지 않는다.
5. 노트북 터미널마다 다음 환경을 설정한다.

```bash
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
source /opt/ros/jazzy/setup.bash
```

카메라 RGB·등록 depth·CameraInfo는 현재 `/oakd/rgb/image_raw`, `/oakd/stereo/image_raw`, `/oakd/rgb/camera_info`다. 실제 토픽과 정렬 상태를 확인한다.

## 팀원 policy

1. 프로젝트 루트에서 설치한다. 기존 ~/tb4_demo/demo가 있다면 먼저 보존한다. 설치는 해당 팀원 실행 폴더와 패키지를 교체한다.

```bash
cd team_solution
bash install_laptop.sh
# 의존성이 이미 설치됐다면 --no-apt 사용 가능
```

2. 로컬 터미널에서 읽기 전용 점검한다.

```bash
cd ~/tb4_demo/demo
export TB4_DOMAIN=0 TB4_RMW=rmw_fastrtps_cpp
source demo_env.bash
bash demo.sh preflight
```

3. 모든 항목 READY일 때 정지한 출발 위치에서 준비한다.

```bash
bash demo.sh start --speed 0.15 --max-w 0.5 --targets 3 --time-limit 60
```

4. READY 후 **다른 터미널**에서 같은 환경을 설정하고 정지 콘솔을 연다.

```bash
cd ~/tb4_demo/demo
export TB4_DOMAIN=0 TB4_RMW=rmw_fastrtps_cpp
bash demo.sh console
```

Space/k: 비상정지, r: 해제, a: 중단·저장.

5. 준비 터미널에서 `bash demo.sh go`로 시작한다. 60초 후 자동 종료한다. 종료 후 `bash demo.sh stop`, `bash demo.sh last`로 정리·결과 확인한다. 전체 주행은 초기 시험을 확인한 뒤 다음 준비에서 --time-limit 600을 사용한다. 기본 결과는 ~/tb4_demo/runs다.

첫 실기 연결 시험은 회전만 확인했고 전방 약 11cm 장애물과 기존 무선 필터 재생성으로 충분한 전진은 검증하지 못했다. [기록](team_solution/demo/README_LAN_native_20261118.md).

## 우리 policy

우리 코드는 Gazebo에서 3개 정면 촬영까지 검증했으며 실제 로봇의 전체 주행은 아직 검증하지 않았다. 팀원 demo_guard가 자동으로 붙는 구조는 아니다.

1. 팀원 스택을 `bash ~/tb4_demo/demo/demo.sh stop`으로 종료한다. 프로젝트 루트에서 빌드한다.

```bash
cd my_solution/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select osp_exploration
cd ..
source ros2_ws/install/setup.bash
```

2. 공통 ROS 환경을 설정하고 센서를 점검한다.

```bash
python3 scripts/check_robot_ready.py --seconds 15 \
  --rgb /oakd/rgb/image_raw --depth /oakd/stereo/image_raw \
  --info /oakd/rgb/camera_info
```

이 진단의 sensor_transport_ready는 센서 상태만 의미한다. RGB 정합, 로봇 상태와 독점 명령 경로도 확인한다. 왜곡 보정된 RGB/CameraInfo와 RGB에 등록된 depth가 필요하다. D가 남아 있으면 검출기가 거절하므로 임의로 D만 지우지 말고 실제 rectified 입력을 준비한다.

3. 출발 위치에서 로봇이 정지한 상태로 odom 원점을 리셋한다. 팀원 설치의 도구를 사용한다.

```bash
python3 ~/tb4_demo/demo/reset_origin.py --output /tmp/tb4_my_origin.json
```

4. 실제 시간·수동 시작으로 스택을 준비한다.

```bash
ros2 launch osp_exploration stack.launch.py use_sim_time:=false auto_start:=false \
  duration:=60 output_dir:="$PWD/results" stamped_output:=true \
  rgb_topic:=/oakd/rgb/image_raw depth_topic:=/oakd/stereo/image_raw \
  camera_info_topic:=/oakd/rgb/camera_info
```

5. 다른 로컬 터미널에서 공통 ROS 환경과 my_solution/ros2_ws/install/setup.bash를 source한다. **시작 전** 초기 속도를 제한한다. 각 명령의 successful 결과를 확인한다.

```bash
ros2 param set /controller_server FollowPath.desired_linear_vel 0.15
ros2 param set /velocity_smoother max_velocity '[0.15, 0.0, 0.5]'
ros2 param set /velocity_smoother min_velocity '[-0.05, 0.0, -0.5]'
```

6. /map·TF가 준비되고 로봇이 출발 원점에 있을 때 시작한다. 별도 정지 터미널을 준비해 아래 stop 명령을 바로 실행할 수 있게 둔다.

```bash
ros2 service call /mission/start std_srvs/srv/Trigger '{}'
# 중단·정지·저장
ros2 service call /mission/stop std_srvs/srv/Trigger '{}'
```

60초 종료 후 속도 0과 결과 저장을 확인하고 launch 터미널에서 Ctrl+C로 종료한다. 결과는 my_solution/results/exNNN_r 아래에 남는다. 초기 시험 후 전체 주행은 다음 실행에서 duration:=600으로 설정한다. 두 스택은 모두 /mission/start를 사용하므로 동시 실행하면 안 된다.
