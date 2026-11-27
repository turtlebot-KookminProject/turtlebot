# 유선 실기 실행 순서 (Mac + Parallels VM, 2026-11-27 기준)

이 문서는 다음 실기 세션에서 바로 시작할 수 있도록 정리한 순서다. 설정 근거와 시험 결과는 [README.md](README.md)에 있다. 이 문서와 README가 다르면 이 문서가 더 최근 상태다.

## 구성

| 항목 | 값 |
|---|---|
| 운영 VM | Parallels `ROS 2 Jazzy Desktop 24.04`, 사용자 `ros`, 실행 폴더 `~/tb4_demo` |
| VM NIC | `enp0s5` 하나. 유선일 때는 Parallels에서 **Bridged: en11**(USB LAN)로, 인터넷이 필요할 때는 **Shared**로 바꾼다 |
| VM 주소 | 유선 `tb4-wired` = 192.168.185.5/24. Shared `netplan-enp0s5` = 10.211.55.9 (DHCP) |
| 로봇 | `ubuntu@192.168.185.3`. VM에서 SSH 별칭 `tb4` + `-o HostName=192.168.185.3`. 로봇 쪽 파일은 `~/tb4_demo_wireless` |
| DDS | FastDDS, domain 0, `ROS_STATIC_PEERS=192.168.185.3` (`field.sh`가 `demo_env.bash`로 설정) |
| 카메라 | 기본값은 1280×720 RGB JPEG Q80, 정렬 깊이 640×360, 20 Hz, IR 꺼짐. 11월 26일 정지 상태에서 RGB·깊이 수신과 Mac 판독기를 확인했다. 주행 중 20 Hz의 안정성은 별도 확인이 필요하다. |
| 주행 속도 · 프로필 | 기본 프로필 `R720ShortLocalNearPublishedGuard`: 직진 상한 0.306 m/s, 주행 회전 상한 0.40 rad/s, 마커 스캔 상한 0.30 rad/s, `scan_dwell=0.75 s`, 코스트맵 팽창 반경 0.21 m, IPPE-Square·Cauchy-IRLS 마커 추정, Geodesic Frontier TSP 활성화 |

Mac은 로봇 유선망(192.168.185.x)에 없다. 로봇 명령과 `ssh`는 **VM 안에서** 실행한다. Mac 터미널에서 `ssh ubuntu@192.168.185.3`을 하면 시간 초과가 난다.

## 0. 출발 전 확인 (로봇을 켜기 전)

1. **배터리는 충분히.** 출발 전 점검(`pre`)은 30% 미만이면 NOT READY로 표시하지만 시작은 막지 않는다. 주행 중 배터리로 멈추는 가드도 없다. 로봇 자체(`turtlebot4_node`)는 배터리가 낮으면 종료 타이머를 시작해 bringup을 끈다.
2. 케이블을 꽂은 뒤 로봇을 부팅한다. 부팅 뒤 꽂으면 노트북에서 로봇 노드가 4개만 보일 수 있다([README의 해당 절](README.md#케이블을-로봇-부팅-뒤에-꽂았을-때)).
3. Parallels에서 VM NIC를 **Bridged: en11**로 둔다. 이때 Mac→VM SSH(10.211.55.9)는 끊기므로 코드 복사는 Shared 상태에서 먼저 끝낸다.

맥북 V-JEPA 2 관측 보조를 사용하는 경우 호스트 모델과 VM 브리지를 준비하고 VM의 미션 시작 명령에 `TB4_MAC_ADVISOR=1`을 전달한다. 활성화 방법과 오프라인 검증 절차는 [Mac 모델 실행 안내](macos/jepa_view/README.md)에 있다.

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
  - `중단·저장` 또는 시간 종료 뒤 대시보드의 `새 주행 시작` 버튼을 누르면 `TB4_KEEP_DASH=1`로 기존 스택을 정리한 뒤 동일 모드로 새 주행을 시작한다. 재시작 중에는 대시보드 상단에 진행 단계와 로그가 실시간 표시되며, 새 스택 준비가 끝나면 대시보드 세션/토큰이 자동으로 새로고침된다(도크 위라면 먼저 `undock` 필요).
  - `비상정지`는 1클릭 즉시 발행되며, 지도 레이어 토글·SOTA 프로필(T1/T2·TSP·IRLS)·최근 이벤트 타임라인·한국어 인식 통계를 실시간 확인할 수 있다.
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

## 6. 11월 23일 마지막 실기 기록으로 검증한 개선

| 우선순위 | 변경 | 확인한 결과 |
|---|---|---|
| 1. 모델이 본 위치의 깊이 복원 | 최근 RGB와 정렬 깊이의 시각·광학 프레임이 일치하는 클립을 선택한다. 판독 영역에서 연결된 깊이 표면을 찾고, 표면이 둘로 갈리면 후보를 기각한다. | 렌더링 기록 재생에서 기존 성공 19건을 유지했고 깊이 실패 18건 중 4건을 복원했다. 마지막 실기에는 원본 RGB-D 쌍이 없어 그 주행의 복원 건수는 알 수 없다. |
| 2. 도착 후 회전할 공간 확보 | 로컬 비용지도에서 기체 반경과 Nav2 도착 허용 오차 12cm를 포함해 검사한다. 원래 후보가 막히면 같은 시선 위에서 15cm, 30cm 가까운 후보를 차례로 검사한다. | 실기 회전 중단 뒤 저장한 비용지도에서 당시 목표의 중심 셀은 통과했지만 회전 반경 검사는 기각했다. 출발 시점 지도는 이 기록에 없다. |
| 3. 탐색 정체 회복 | 첫 정체 복구 뒤에도 새로 볼 방향과 이동 후보가 모두 소진된 상태가 세 번 반복되고 정지·센서 조건이 맞으면 기존 되짚기를 앞당긴다. | 실기 이벤트 재생에서 복구 진입 시점은 487.1~488.2초였다. 실측 508.4초보다 20.2~21.3초 빠르다. 재생은 센서 상태가 유효하다고 가정했다. |

동일한 연습 코스와 시드에서 각 120초간 실행한 VM 모의 주행은 모델을 켠 경우와 끈 경우 모두 ID 7 한 개를 확인했다. Mac의 V-JEPA 2 추론 3회는 180~189ms였고 세 점수 모두 판독 기준 미만이었다. 이번 짧은 비교로 완주 시간이나 실기 성공률의 차이는 판단할 수 없다.

### 유선 주행의 바퀴 정지 기록

기본 개선 프로필의 연습·실전 모드에서 VM은 유선 SSH로 Pi의 기록기를 실행한다. Pi는 중계 입력 `/cmd_vel`, Create 3 방향의 stamped·unstamped 출력, 바퀴 출력·전류, 오도메트리, 원본 위험 감지와 정지 상태를 1초 단위로 묶는다. 각 표본에는 Pi 수신 시각과 원본 시각이 들어간다. stamped 명령은 같은 구간에서 원본 시각과 선속도·각속도가 일치한 개수도 남긴다. 이 개수는 중계 출력까지 관측한 증거다. `median_receipt_minus_stamp_ms`는 Pi 수신 시각과 원본 시각의 차이다. VM과 로봇의 시계 차이도 이 값에 포함된다.

실행 폴더의 `pi_motion_trace.jsonl`에서 `motion_command_zero_output`을 검색하면, 이동 명령이 계속됐는데도 오도메트리가 정지 상태이고 활성화된 양쪽 바퀴의 출력과 전류가 모두 0이었던 구간을 찾을 수 있다. 표본이 부족한 구간은 `insufficient_samples`로 기록한다. 보호 상태는 `samples.stop`과 `samples.hazards`에서 원본 시각과 함께 확인한다. 빈 배열은 그 구간의 수신 건수가 0이라는 뜻이다. Create 3 시스템 로그는 시작 시점, 60초마다, 종료 시점에 `create3_messages_*.log.gz`로 보관한다. 재접속과 수집 오류, Pi 쪽 사본의 경로는 `pi_motion_capture.log`에 남는다.

Pi는 해당 주행 전용 토픽으로 최신 위험 메시지를 전달한다. 기존 범퍼 처리기는 신선한 오도메트리와 같은 로봇 시계로 시각을 확인하고 같은 접촉을 한 번만 처리한다. 무출력 판정은 진단 기록에만 쓰며 속도 명령을 재전송하지 않는다.

### 범퍼 접촉 뒤의 경로 선택

연습·실전 기본 프로필은 범퍼가 눌리면 기존 목표를 취소하고, 좌우를 포함한 접촉 센서 방향으로 장애물 위치를 추정한다. 후진에는 기존 후방 스캔 검사를 적용한다. 접촉점 주변 30 cm를 다시 지나는 목표와 Nav2 경로는 제외한다. 같은 곳에서 다시 눌리면 반경을 40 cm로 늘린다. 후진만으로 복구를 끝내려면 로봇 중심이 접촉점에서 각각 42 cm 또는 52 cm 이상 떨어져야 한다. 로봇 중심이 접촉점에서 1 m 떨어지면 이 임시 제약을 해제한다. 안전한 복귀 경유점이 없으면 최신 로컬 비용지도에서 여유가 확인된 다른 위치를 찾는다.

다음 유선 주행의 `events.jsonl`에서 `bump`의 방향(`bearing_deg`), 반경(`exclusion_m`), 위치 기준(`pose_source`)을 확인한다. `bumper_path_cancelled`는 재진입 경로 취소, `bumper_escape_waypoint`는 대체 복구 목표 선택이다. 실제로 벗어났는지는 같은 시각의 오도메트리와 이후 범퍼 해제·재접촉 기록으로 확인한다.
