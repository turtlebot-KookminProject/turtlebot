# 유선 실기 실행 순서 (Mac + Parallels VM, 2026-11-23 기준)

이 문서는 다음 실기 세션에서 바로 시작할 수 있도록 정리한 순서다. 설정 근거와 시험 결과는 [README.md](README.md)에 있다. 이 문서와 README가 다르면 이 문서가 더 최근 상태다.

## 구성

| 항목 | 값 |
|---|---|
| 운영 VM | Parallels `ROS 2 Jazzy Desktop 24.04`, 사용자 `ros`, 실행 폴더 `~/tb4_demo` |
| VM NIC | `enp0s5` 하나. 유선일 때는 Parallels에서 **Bridged: en11**(USB LAN)로, 인터넷이 필요할 때는 **Shared**로 바꾼다 |
| VM 주소 | 유선 `tb4-wired` = 192.168.185.5/24. Shared `netplan-enp0s5` = 10.211.55.9 (DHCP) |
| 로봇 | `ubuntu@192.168.185.3`. VM에서 SSH 별칭 `tb4` + `-o HostName=192.168.185.3`. 로봇 쪽 파일은 `~/tb4_demo_wireless` |
| DDS | FastDDS, domain 0, `ROS_STATIC_PEERS=192.168.185.3` (`field.sh`가 `demo_env.bash`로 설정) |
| 카메라 | E11 기본값은 1280×720 RGB JPEG Q80, 정렬 깊이 640×360, 6 Hz, IR 꺼짐. 실기 정차 수신 확인, 주행 부하는 미검증 |

Mac은 로봇 유선망(192.168.185.x)에 없다. 로봇 명령과 `ssh`는 **VM 안에서** 실행한다. Mac 터미널에서 `ssh ubuntu@192.168.185.3`을 하면 시간 초과가 난다.

## 0. 출발 전 확인 (로봇을 켜기 전)

1. **배터리는 충분히.** 출발 전 점검(`pre`)은 30% 미만이면 NOT READY로 표시하지만 시작은 막지 않는다. 주행 중 배터리로 멈추는 가드도 없다. 로봇 자체(`turtlebot4_node`)는 배터리가 낮으면 종료 타이머를 시작해 bringup을 끈다.
2. 케이블을 꽂은 뒤 로봇을 부팅한다. 부팅 뒤 꽂으면 노트북에서 로봇 노드가 4개만 보일 수 있다([README의 해당 절](README.md#케이블을-로봇-부팅-뒤에-꽂았을-때)).
3. Parallels에서 VM NIC를 **Bridged: en11**로 둔다. 이때 Mac→VM SSH(10.211.55.9)는 끊기므로 코드 복사는 Shared 상태에서 먼저 끝낸다.

## 1. 코드 반영 (Shared 네트워크일 때, Mac에서)

```bash
cd woo_solution
rsync -a --exclude __pycache__ demo/ ros@10.211.55.9:tb4_demo/demo/
scp field.sh fastdds_wired_peers.xml ros@10.211.55.9:tb4_demo/
```

`ws_src/`를 고쳤다면 VM에서 `install_laptop.sh --no-apt`로 다시 빌드한다. 유선으로 바꾼 뒤 로봇 쪽 파일을 갱신하려면 VM에서:

```bash
scp -o HostName=192.168.185.3 ~/tb4_demo/demo/wireless/robot_demo.bash tb4:tb4_demo_wireless/
ssh -o HostName=192.168.185.3 tb4 md5sum tb4_demo_wireless/robot_demo.bash   # Mac의 md5 -q 값과 같은지
```

유선 상태에서 Mac→VM으로 파일을 넘겨야 하면 `prlctl exec "ROS 2 Jazzy Desktop 24.04" --current-user ...`로 VM 안에서 직접 수정한다. 긴 base64 인자는 실패하므로 작은 스크립트로 나눠 보낸다.

## 2. 실행 (VM 터미널에서)

```bash
bash ~/tb4_demo/field.sh net          # 유선 프로필 올리기 (Bridged로 바꾼 직후 한 번)
bash ~/tb4_demo/field.sh link         # ping 1 ms 안팎, SSH
bash ~/tb4_demo/field.sh topics       # /scan /odom /tf /cmd_vel /battery_state와 노드 13개 정도
bash ~/tb4_demo/field.sh camstat      # E11로 부팅된 실기는 RGBD, 1280x720, IR 0 mA 확인
bash ~/tb4_demo/field.sh undock       # 도크에서 내려오기. 도크 위에서는 LiDAR가 멈춰 scan이 0이다
bash ~/tb4_demo/field.sh start-real   # 실기모드(유리 보호 없음). 연습모드(유리 보호)는 start. 정리 → 점검(참고용) → 대시보드 → READY까지 대기
bash ~/tb4_demo/field.sh console      # 다른 터미널: k/Space 비상정지, r 해제
bash ~/tb4_demo/field.sh go           # 출발, 600초
bash ~/tb4_demo/field.sh abort        # 일찍 끝낼 때 (지도·마커 저장)
bash ~/tb4_demo/field.sh stop
```

- 연습과 실전 모두 기본 프로필은 `R720ShortLocalNearPublishedGuard`이며, 연습은 스튜디오 유리벽 보호를 추가한다.
- 로봇이 움직이는 명령은 `undock`과 `go`뿐이다.
- 720p에서 도착 정렬과 사물함 회피를 함께 시험할 때는 카메라를 먼저 적용하고 `start` 또는 `start-real`에 `TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720FaceRaised`를 지정한다. [720p 설정과 시험 기록](README.md#도착-정렬과-사물함-회피를-함께-시험하는-720p-설정)
- `net`이 "Not authorized"로 실패하면 VM 데스크톱 터미널에서 직접 실행한다. 원격으로는 `prlctl exec "<VM>" nmcli con up tb4-wired`(root)가 된다.
- 세팅만 할 때는 `cam`, `clean`, `pre`까지만 실행한다. `pre`는 읽기 전용이다.
- 5분 정지 수신 점검(`check`)은 2026-11-20에 실행 순서와 `field.sh`에서 뺐다.
- 출발 전 점검은 참고용이다. NOT READY여도 `start`/`start-real`은 시작한다. 정리 직후에는 scan·카메라가 잠깐 NOT READY로 나올 수 있다.
- 대시보드는 `start`/`start-real`이 자동으로 띄운다: VM 브라우저에서 http://127.0.0.1:8770/. `stop`이 함께 끈다.
- **안전 값 차단이 없다.** `demo_guard.py`와 Nav2 collision monitor를 지웠다(2026-11-20). 주행 중 멈추려면 `console`의 k/Space, 대시보드 비상정지 버튼, `field.sh estop`을 쓴다. 유리 보호 모드(`start`)도 바로 출발하고, 탐색 중 지도 정합이 되면 그때부터 유리벽을 넣는다. 정합이 안 되면 유리벽 없이 주행한다.

## 3. 시작 전 자동 정리 (`clean`)

`start`/`start-real`은 먼저 `field.sh clean`을 실행한다. `clean --dry-run`은 목록만 보여 준다. `TB4_NO_CLEANUP=1`로 건너뛴다.

| 위치 | 멈추는 것 | 절대 건드리지 않는 것 |
|---|---|---|
| VM (`demo/cleanup.bash`) | 남은 `ros2 service/topic/...` 호출, ros2 daemon, `wired_check`/`camera_check`/`preflight`, RViz | 실행 중인 데모 스택(있으면 정리 전체 생략), `/demo/estop` 발행, `ros2 launch`/`run`, 무선 세션 유닛 |
| 로봇 (`robot_demo.bash trim`) | `joy_linux_node`, `teleop_twist_joy`, `diagnostics_updater`, ros2 daemon | bringup launch, `turtlebot4_node`, LiDAR, OAK-D 컨테이너, create3 republisher, **`diagnostic_aggregator`** |

**`aggregator_node`는 멈추면 안 된다.** `turtlebot4_diagnostics/launch/diagnostics.launch.py`가 이 노드의 종료를 bringup 전체 종료(`Shutdown`)로 연결해 두었다. 2026-11-20에 trim이 이 노드를 멈춰 `turtlebot4.service`가 10초 만에 꺼진 일이 두 번 있었고, 이후 대상에서 뺐다. 다른 노드를 trim 대상에 추가할 때는 먼저 로봇에서 확인한다.

```bash
grep -rnE "OnProcessExit|Shutdown" /opt/ros/jazzy/share/turtlebot4_*/launch/
```

`TB4_TRIM_KEEP_DIAG=1`이면 `diagnostics_updater`도 남긴다. 멈춘 노드는 `turtlebot4.service`를 다시 시작하면 돌아온다.

## 4. 증상별 대응

| 증상 | 원인 | 대응 |
|---|---|---|
| `pre`가 scan, odom, rgb, tf, create3, cmd_vel 등 전부 NOT READY | 로봇 bringup이 꺼짐 | VM에서 `ssh -o HostName=192.168.185.3 tb4 systemctl is-active turtlebot4`. inactive면 `journalctl -u turtlebot4 -n 80`으로 원인을 본 뒤 재시작 |
| bringup 재시작 | sudo 비밀번호 필요 (자동화 불가) | VM 터미널에서 `ssh -t -o HostName=192.168.185.3 tb4 sudo systemctl start turtlebot4` 또는 로봇 전원 재시작 |
| 로그에 `Low battery, starting power off timer` | 배터리 부족으로 `turtlebot4_node`가 종료 타이머 시작 | 충전. 재시작해도 몇 분 안에 다시 꺼진다 |
| `pre`에서 create3만 NOT READY | 배터리 30% 미만 또는 도킹 상태 | 시작은 된다. 도킹 상태면 `undock` |
| `go` 뒤 로봇이 제자리, 로그에 `Failed to make progress` | 2026-11-20 가드 경로에서 Nav2 명령이 `/cmd_vel`까지 가지 않음 | 가드 삭제 후 해결(같은 날 360p 주행에서 이동 확인). 다시 나오면 `/demo/guard_state`의 `published_nonzero`가 늘어나는지 본다 |
| `cam`이 멈추거나 컨테이너 오류 | `oakd_container`가 없거나 둘 이상 | [카메라 장애 안내](demo/wireless/README_camera720.md#카메라-장애와-무선-준비). 정지 상태에서 bringup 재시작 |
| 주행 중 정지, `/scan` 수신률 급락 | 로봇 과부하 (720p에서 확인) | 360p 유지, `clean`이 돌았는지 확인, `camstat`로 과전류 확인 |
| 노드가 4개만 보임 | 로봇 부팅 뒤 케이블 연결 | 케이블 꽂은 채 로봇 재부팅 |
| 주행 중 갑자기 모든 목표가 즉시 실패, 로그에 `Transform data too old`, 이벤트 `robot_offline` | 배터리 10% 안팎에서 로봇 컴퓨터(Pi)가 전원을 잃고 재부팅(2026-11-20, 8%에서 확인) | `abort`로 저장 후 충전. 로봇에서 `uptime -s`, `journalctl --list-boots`로 재부팅 확인. 자동 조종은 `/odom`이 2초 넘게 끊기면 목표·막힌 구역 기록을 멈춘다 |

## 5. 2026-11-20 세션에서 남은 일

- 360p 자율주행 실기 확인 (배터리 부족으로 못 함).
- trim 수정(`aggregator_node` 제외)을 실제 bringup에서 확인: `clean` 뒤 `systemctl is-active turtlebot4`가 active, `pre`가 READY.
- 정리 기능(`cleanup.bash`, `trim`, `session.bash` 연결)은 아직 커밋되지 않았다.
