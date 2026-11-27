# 시연 모드 (실물 TurtleBot4 · 실시간 SLAM)

> **안내 (2026-11-27)**: 이 문서는 11월 19일까지의 유·무선 시연 모드 개발·검증 이력을 담고 있습니다. 현재 실전/연습 기본 프로필(`R720ShortLocalNearPublishedGuard`, 0.306 m/s · 0.40 rad/s, 팽창 반경 0.21 m, IPPE-Square·Cauchy-IRLS 마커 추정, Geodesic Frontier TSP)과 최신 SIL/실기 결과는 `woo_solution/README.md`, 현장 실행 순서는 `woo_solution/RUNBOOK_wired.md`가 최신입니다.

Isaac Sim에서 돌리던 v13 탐색·ArUco 인식 코드를 실물 로봇 구성으로 옮긴 실행 묶음이다. 저장된 지도와 AMCL을 쓰지 않는다. 출발 위치에서 odom을 0으로 맞춘 뒤 SLAM을 새로 시작하므로 지도 원점이 출발 위치가 된다.

## 유선 카메라: 2026-11-19 현장 판정

| 정지 상태의 구성 | RGB / 깊이 | 판정 근거 |
|---|---:|---|
| 720p 원본 RGB-D, IR 끔 | 2.6 / 2.8 Hz | FAIL: 유선 지연 약 2.4초 |
| 360p 원본 RGB-D, IR 끔 | 6.0 / 6.0 Hz | PASS: 대체 프로필, 정확 쌍 180/180 |
| 720p MJPEG Q80 + 원본 깊이, 브리지 + 208 KiB | 5.52 / 2.17 Hz | FAIL: 300초간 정확 쌍 633/1657(38.2%), 깊이 최대 간격 3.50초 |
| 같은 구성, 브리지 + 4 MiB | 6.00 / 6.00 Hz | PASS: 300초간 1800/1800쌍, 최대 간격 RGB 222 / 깊이 198 ms, scan 7.75 / odom 20 Hz |
| IR 200 또는 800 mA | 사용 금지 | Pi USB 과전류와 LiDAR 연결 끊김. 점 투사기·플러드 모두 0 mA 유지 |

1. Parallels **Devices → USB**에서 USB LAN을 VM에서 분리하고 자동 연결 대상을 **Mac**으로 지정한다. VM에 직접 넘기면 `r8152`가 `-71` 오류로 두 번 멈췄다.
2. **VM 구성 → Network**에서 두 번째 어댑터를 **Bridged: <USB LAN adapter>**로 추가한다. 인터넷용 Shared NIC는 그대로 둔다. VM에서 `ip -br link`로 새 NIC 이름을 확인한다.
3. 새 노트북은 번들에서 `bash install_laptop.sh --wired <NIC>`로 설치한다. **기존 운영 VM에서는 실행 금지**(`~/tb4_demo/demo`를 교체한다). `tb4-wired`는 새 NIC에 `192.168.185.5/24`, `ipv4.never-default yes`, 경로 `224.0.0.0/4`를 사용해야 한다. 기존 프로필이 다른 NIC를 가리키면 현장에서 `sudo nmcli con mod tb4-wired connection.interface-name <NIC> ipv4.method manual ipv4.addresses 192.168.185.5/24 ipv4.never-default yes ipv4.routes 224.0.0.0/4` 후 `sudo nmcli con up tb4-wired`로 활성화한다. `rmem_default`와 `rmem_max` 모두 4194304 B 이상이어야 한다. `--uninstall-wired`는 이 sysctl 영구 설정 파일만 제거하며 현재 값과 NM 프로필은 유지한다.
4. 다음 현장 세션에서 로봇을 정지시킨 채 `demo`에서 `TB4_WIRED=1 bash wireless/session.bash camera-720` 후 `TB4_WIRED=1 bash wireless/session.bash wired-check 300`을 실행한다. 하나라도 FAIL이면 주행하지 않는다. `wired-check --dry-run`은 노트북만 검사하므로 센서 PASS가 아니다. 마지막 현장 상태는 사용자 유닛 안의 기본 미리보기 프로필이며, 재부팅하면 기본 컨테이너가 복구된다.

## 구성

| 부분 | 내용 | Isaac 실행과 다른 점 |
|---|---|---|
| SLAM | slam_toolbox online async (`base/slam_real.yaml`) | 11월 6일 스튜디오 실물 지도를 만든 설정. LAN 주기에 맞춰 처리 간격만 줄임 |
| Nav2 | NavFn + RPP, Isaac 검증 설정(`base/nav2_isaac.yaml`) | 실시간, TwistStamped, 속도 상한 인자화, 후진·BackUp 제거 |
| 탐색기 | v13 autopilot (`demo_autopilot.py`, `tsp_planner.py`, `local_views.py`) | 속도에 맞춘 스핀·주행 시간 한도, 시작 시 원점 검사, 마커 좌표를 SLAM 지도 좌표로 누적, Geodesic Frontier TSP + PCA 분할 |
| 인식 | `osp_tb4/aruco_depth` + `core.py` (선택형 Mac ArUco Nano 연동) | 실제 OAK-D 토픽 연결, `SOLVEPNP_IPPE_SQUARE` + 평면 보정 깊이 투영 + Cauchy-IRLS 3D 융합 |
| 명령 경로 | Nav2 → `demo_relay.py` → `/cmd_vel` (현재; 아래는 2026-11-19 당시 `demo_guard.py` 기준) | 2026-11-20 이후 `demo_guard.py`와 collision monitor를 제거하고 비상정지·Create3 범퍼/낭떠러지 반사만 유지 |

`demo_guard.py`의 자동 차단 조건: 임무 미실행, 비상정지, Nav2 명령 0.35초 끊김, LiDAR·odom 0.5초 끊김이나 시각 불일치, 배터리 15% 미만·미수신, 도킹 상태, 바퀴 비활성, 다른 `/cmd_vel` 발행자, 실측 속도 초과, 후진, 범퍼·낭떠러지·바퀴 들림, 전방 여유 부족(0.25 m + 0.6 s × 속도), 회전 여유 0.19 m 미만. 노트북이 멈추거나 LAN이 빠지면 Create3가 0.5초 뒤 스스로 멈춘다.

## 실행 (노트북의 Ubuntu 터미널)

```bash
cd ~/tb4_demo/demo
./demo.sh preflight                 # 로봇 토픽·시각·카메라 쌍·TF·배터리·도킹 확인 (읽기 전용)
./demo.sh start --speed 0.15        # 출발 위치에서 원점 리셋 → SLAM·Nav2·인식·탐색기 시작, READY까지 대기
./demo.sh go                        # 시작 신호. 10분 시계 시작
./demo.sh console                   # 다른 터미널: k/Space 비상정지, r 해제, a 중단·저장
./demo.sh stop                      # 종료. 결과 경로와 markers.csv 출력
```

주요 옵션: `--speed`(0.05–0.31 m/s), `--max-w`(회전 rad/s), `--camera compressed`(압축 영상 수신), `--rgb/--depth/--info`(카메라 토픽), `--record`(rosbag), `--no-rviz`, `--manual`(임무 없이 g로 허용하는 시험 모드). 환경 변수 `TB4_DOMAIN`(로봇의 ROS_DOMAIN_ID, 기본 0), `TB4_RMW`(기본 rmw_fastrtps_cpp).

결과는 `~/tb4_demo/runs/<시각>/`에 남는다: `map.pgm`·`map.yaml`(시작 위치 원점), `markers.csv`(id, x, y; map frame), `markers.json`, `map_with_markers.png`, `origin_check.json`, `events.jsonl`, `mission.json`, `perception_metrics.json`, `launch.log`. RViz에는 지도, LiDAR, 경로, 마커 ID·좌표, 인식 카메라 화면이 뜬다.

## 무선 실행 (Ubuntu에서 Wi‑Fi/Tailscale로, `wireless/`)

Mac 없이 ROS 2가 설치된 Ubuntu에서 실행한다. Ubuntu가 SSH 키(`~/.ssh/config`의 `tb4`)로 로봇에 접속해 터널 2개(센서·명령, 카메라)를 열고, 양쪽 Zenoh 브리지는 각 기기의 127.0.0.1에서만 대기한다. 캠퍼스 Wi‑Fi에 명령 포트를 열지 않는다.

```bash
cd ~/tb4_demo/demo/wireless
bash session.bash up        # 터널·브리지·고정 TF·대시보드(http://127.0.0.1:8770/), 움직임 없음
bash session.bash check     # 무선 센서·카메라 쌍·정지 명령 경로 점검, 움직임 없음
bash session.bash mission   # 로봇 원점 리셋 → SLAM·Nav2·인식·탐색기·RViz (기본 0.25 m/s, 마커 3개, 600 s; 연습 mission-dev는 마커 1개)
                            # 옵션을 주면 기본값 뒤에 붙어 그 항목만 바뀐다(예: mission-dev --targets 3)
bash session.bash camera-recover   # 도크에 올렸다 내린 뒤 카메라가 죽었을 때: RGB-D 다시 적재 + 끊긴 터널 다시 열기
bash session.bash tunnels          # 터널만 다시 열기(로봇 쪽 재시작 없음)

다른 노트북 설치용 묶음: `bash make_bundle.sh` → `../dist/tb4_demo_bundle_<날짜>.tar.gz`. 받은 쪽에서 `bash install_laptop.sh` 뒤 `python3 smoke_blocked_autopilot.py`로 설치를 확인한다(묶음에 확인용 실기 지도가 들어 있다).
# 대시보드 [시작] 또는 bash session.bash go / [비상정지] 또는 bash session.bash estop
bash session.bash down
```

카메라는 처음 한 번 `ssh tb4 'bash ~/tb4_demo_wireless/robot_demo.bash camera-rgbd'`로 RGB-D(640×360, 정렬 깊이 6 Hz)로 바꾼다. `turtlebot4.service`는 그대로 두고 `/oakd` 컴포넌트만 교체하며, 재부팅이나 `camera-default`로 원래대로 돌아간다. 로봇 쪽 `robot_cmd_filter.py`가 `/demo/cmd_vel_remote`를 받아 시각 도장이 0.35초보다 오래됐거나 중복이면 버리고 `/cmd_vel`로 넘긴다.

현장 메모(2026-11-16):
- 로봇 Pi에서 Cyclone으로 띄운 rclpy 노드가 `/cmd_vel`을 발행하면 새로 만드는 FastDDS 노드가 세그폴트했고, Cyclone 클라이언트의 `/reset_pose` 호출은 응답이 없었다. 브리지·고정 TF는 Cyclone, 명령 필터·원점 리셋은 로봇 기본 FastDDS로 나눴다. 브리지가 떠 있으면 새 FastDDS 노드가 가끔 시작 중 충돌하므로 원점 리셋은 최대 3회 다시 시도한다.
- Parallels Ubuntu는 데스크톱에 로그인해야 RViz·대시보드 창이 뜬다. RViz는 가상 GPU 셰이더 오류로 검게 나와 `LIBGL_ALWAYS_SOFTWARE=1`로 띄운다.
- 첫 무선 실행(0.25 m/s, 600 s): 26 × 24 m 지도를 일관되게 만들었고 원점 검사 통과, 마커 인식 0개(카메라에 인쇄 마커가 한 번도 잡히지 않음). 명령은 5.3%가 0.35초 넘게 늦어 버려졌고 최장 3.0초 끊김이 있었다. 기록은 `wireless/evidence_20261116_run1/`.
- 거울·유리: 첫 실행 지도 빈 공간의 32%(97.7 m²)가 도면상 방 밖이었고 목표 19개 중 10개가 그곳이었다(전부 실패, 279 s). 미리 만든 지도는 쓰지 않고, 실행 중 실패한 탐색 목표 주변만 그 실행 동안 제외한다(`blocked_zones.py`: Nav2 중단 3.5 m, 시간 초과·카메라 관측점 실패 1.5 m). 프런티어 대표점은 제외 구역 밖에서 고른다(`local_views.frontier_goals_outside`).
- 출발점 주변 마커 누락(2차 실행): v13은 LiDAR 프런티어가 다 사라진 뒤에야 카메라로 벽을 보러 가는데, 넓은 방에서는 그런 때가 오지 않는다. 이제 경로 3 m 안에 아직 안 본 벽이 있으면 프런티어보다 먼저 간다(연속 최대 3회). 스캔 회전은 0.3 rad/s(`--scan-w`)로 하고, 0.35 rad/s보다 빨리 도는 동안의 깊이 영상은 '본 벽'으로 기록하지 않는다. 정지 상태에서는 A4 인쇄 마커(ID 42)를 1.5~2 m에서 한 변 68 px로 읽었다.
- 막다른 곳(3·4차 실행): 좁은 틈에 들어가면 Nav2가 앞쪽 경로를 모두 거부하고 회전도 막혀 멈췄다. 이제 지나온 길을 15 cm 간격으로 기록하고, 0.3 m도 못 움직인 채 목표가 2번 실패하거나 목표를 받고 40초간 못 움직이면 그 길을 따라 0.06 m/s로 최대 0.6 m 후진한 뒤(`retrace.py`, 안전 검사기의 `/demo/recovery_cmd` 전용 채널, 뒤쪽 LiDAR 여유 검사, Create3 후진 한도 신호 시 정지), Nav2로 1.5 m 더 되돌아가 탐색을 이어 간다. 후진은 이 동작에서만 허용한다(로봇 필터 −0.10 m/s 한도). SIL에서 강제 발동 시 실제 0.35 m 후진, 충돌 0.
- 금지 구역 축소(4차 실행 뒤): 지나온 경로에서 0.3 m 안쪽은 막지 않고, 움직이지 못한 채 실패한 목표는 0.8 m만 막는다. 기본 반경은 Nav2 중단 2.5 m, 그 밖 1.0 m. 3차 실행 재현에서 금지 면적 175 → 12 m².
- 보인 마커로 다가가기: 마커를 봤지만 확인 위치가 아직 지도에 없으면, 마커에 가장 가까운 도달 가능 지점을 다음 목표로 한다(마커당 2회).
- **연습 모드 전용** 거울·유리 = 벽 처리(사용자 결정 2026-11-16·17, `prior_room.py`, `prior_room_node.py`, `glass_scan_wall.py`, `prior/`): 시연 때는 거울과 유리 앞에 사람이 서서 막으므로 LiDAR에는 벽으로 보인다. 연습에서도 같게 만든다. 본 시연에서는 쓰지 않는다. 기본값은 꺼짐이고 `session.bash mission-dev`(= `demo.sh start --dev-glass-guard`)로만 켠다. 켜면 실행 중 SLAM 지도를 11-06 `studio_final`에 자동 정합하고(두 번 연속 같은 답이면 잠금, 실기 5차 기준 28초), 잠긴 뒤에는 ① 거울·유리 위치의 벽을 LiDAR 스캔에 그려 넣어 `/demo/scan_walled`로 내보내고 두 비용지도·충돌 감시·명령 감시가 이것을 쓴다. SLAM은 원래 스캔을 쓴다(가상 벽은 위치 추정을 바로잡지 못하고, SIL에서 SLAM을 2.9~9.5 m 틀어지게 했다). 그래서 저장 지도에는 거울 너머 가짜 공간이 남는다. ② 그 벽 너머와 벽 안쪽 0.45 m 이내 목표를 제외하고, ③ 벽을 가상 장애물에도 넣는다. 벽은 거울·유리 면보다 15 cm 앞(사람이 서는 위치, 정합 오차 여유)에 세운다. 벽 위치는 11-16 실기 지도 5장의 가짜 빈 공간에서 찾았다(`prior/make_glass_walls.py`, 확인 그림 `prior/glass_walls_check.png`): 서쪽 거울 16.1 m, 남쪽 유리 7.5 m. 동쪽 뜬 사물함(13.0 m)은 시연 때 사람이 서지 않으므로 기본에서 뺐다(`--dev-guard-lockers`로 포함). 스캔 벽 없이 목표 제한만: `--no-scan-wall`. 예전 방 전체 제한: `--room-scope room`. 대시보드에 '거울·유리 = 벽 처리 중'이 보이면 켜진 상태다. 잠기기 전(처음 약 30초)에는 아무 제한이 없다.
- 도크에 올렸다 내리면 TurtleBot4 절전 기능이 카메라를 끄고 켜는데, 이때 `/oakd_container`가 세그폴트로 죽었다. `ssh tb4 'bash ~/tb4_demo_wireless/robot_demo.bash camera-recover'`로 컨테이너를 다시 만들고 RGB-D를 올린다. `session.bash check`에서 rgb/depth가 6 Hz인지 먼저 본다.

## 현장 재현 시뮬레이터 (2026-11-16 실기 데이터 기반)

이상적인 SIL에서는 v13이 2차 실행 출발점에서 마커 3개를 284초에 찾았지만, 같은 출발점의 실기에서는 0개였다. 실기 지도를 SIL 세계 좌표로 정합해 실패 원인을 옮겨 넣은 선택 기능이다. 기본 SIL 동작은 바뀌지 않는다.

- `sil/make_field_world.py` → `sil/world_field.json`: 서쪽 벽 거울(LiDAR 1회 반사), 남쪽 x<8.5 m 바닥까지 유리(LiDAR 통과, 로봇은 막힘), 동쪽 캐비닛을 0.26 m 띄움(LiDAR는 밑으로 통과, 로봇 몸체는 충돌), 마커 0.19 m. 근거: `analysis/leaks_to_sil_world.py`, `analysis/field_points_to_world.py`. 검사: `python3 sil/test_field_world.py`.
- 카메라·통신: `TB4_SIL_ARGS="--camera-rate 6 --camera-exposure 0.025 --camera-jpeg 90 --cmd-delay 0.12 --cmd-drop 0.05"`. 노출 25 ms는 실기 근거(출발 스캔 6.5 m에서 미검출 → 13 ms 초과)에서 고른 가정값이다.
- 방 경계 기준(SIL): `python3 sil/make_prior_sil.py --world sil/world_field.json` → `sil/prior_sil/`, `TB4_PRIOR_DIR`로 지정.
- DEV 서버 병렬 실행: `sil/dev_batch.py BATCH trials.json --parallel 6`, 분석 `sil/analyze_batch.py`, 그림 `sil/plot_trials.py`. 결과는 `sil/evidence_field_20261116/`.
- 실기 프레임 인식 한계: `analysis/real_frame_aruco_sweep.py`. 마커는 흔들림이 마커 한 칸(한 변/7) 미만일 때만 읽혔고, 검출 파라미터 조정으로는 한계가 바뀌지 않았다.

이번 수정(시뮬레이터에서 비교): 끊어 돌며 보기(`scan_mode: stepped`, 0.9 rad씩 0.7 rad/s, 0.8 s 정지), 범퍼·방 경계 가상 장애물(`/demo/virtual_obstacles`, 별도 비용지도 층, `--no-virtual-obstacles`로 끔), 좁을 때 곧장 후진(최대 1.2 m), 방 경계 0.45 m 안쪽만 목표. 실험 실행용 훅: `TB4_AUTOPILOT_PARAMS`(JSON), `TB4_PRIOR_DIR`, `TB4_SIL_START`, `TB4_SIL_ARGS`.

추가 수정(2026-11-16 2차, 기본으로 켜짐): 범퍼 직선 벽(`bump_walls.py`: LiDAR가 앞을 비었다고 본 범퍼 2회가 0.3~3 m 간격으로 한 직선에 있으면 지도상 장애물이나 지나온 길을 만날 때까지 최대 3 m 연장한 벽으로 보고 그 너머 목표 제외), 진행 없음 포기(m-explore-ros2의 `progress_timeout` 방식: 30초 동안 목표까지 직선거리가 0.25 m도 줄지 않으면 취소하고 1.0 m 금지), 갈 곳 없을 때 탈출(30초 동안 이동 목표가 없으면 1회차 실패 구역 정리·재스캔, 2회차 지나온 길 되짚기, 이후 범퍼 구역만 남기고 재스캔, 최대 4회), 끊어 돌며 보기 기본값(`scan_mode: stepped`, `session.bash mission` 기본 `--scan-w 0.7`), Zenoh 명령 우선순위(`vm_bridge_demo.json`: `/demo/cmd_vel_remote=1:express`, `robot_bridge_demo.json`: hazard 2·odom/tf 3·scan 4. 같은 v1.10.2 브리지에서 설정 검증, 실기 효과는 미측정).

3차(2026-11-16 밤): 카메라 '봤음' 거리 3 m(`camera_seen_range`; 0.15 rad/s보다 느리게 돌 때 찍힌 깊이 프레임만 3 m, 그 외 2 m. 관측 위치 계획도 3 m), 범퍼 복구는 후진 후 회전 여유(0.30 m 이상)가 있으면 바로 종료(막다른 곳만 1.5 m 되짚기), 범퍼 직선 벽 판정 보완(접근각 70°, 모서리 대각선 차단, 범퍼 사이 장애물 확인, 뒤쪽에 지나온 길이 있으면 제외). 지도 전체 카메라 시점(`global_view_every`)은 효과가 없어 기본 꺼짐. 현장 재현 SIL 8회: 마커 21/24, 3개 완료 5/8, 평균 충돌 18회(이전 11회). 시간제한 점검은 `analysis/time_limits.py RUN_DIR...`. 동시에 여러 SIL 묶음을 돌릴 때는 `dev_batch.py --domain-base`를 서로 다르게 줄 것(같은 도메인이면 Nav2가 뜨지 않음).

시연 조건 시뮬레이터(2026-11-17): `python3 sil/make_field_world.py --people-wall --out sil/world_demo.json` → 현장 재현 세계에서 거울·유리만 LiDAR가 막히는 벽으로 바꾼 세계(사람 벽). 뜬 사물함·마커 크기·카메라·명령 지연은 현장 재현과 같다. 연습 모드 검증은 현장 재현 세계 + `--dev-glass-guard`로 하고, 정합을 건너뛰는 시험 훅은 `TB4_PRIOR_FIXED="x y yaw"`(SIL 전용, `dev_batch.py`의 `prior_fixed`). SIL 묶음 실행은 `TB4_READY_TIMEOUT`(기본 90초, `dev_batch.py`는 180초)로 Nav2 준비 대기를 늘린다.

책상 마커(2026-11-17): 로봇이 확정할 수 있는 마커 중심 높이는 0.77 m 이하다(카메라 위쪽 화각 20.8°, 1.9 m 이내 확정 관측 필요; `sil/marker_height_limit.py`). 책상 가장자리에 늘어뜨린 마커(중심 약 0.64 m)는 되고, 0.72~0.79 m 책상 위에 세운 마커(중심 0.83~0.93 m)는 확정이 어렵거나 불가능하다. 의자 등받이가 시선을 가리지 않는 자리에 두고, 마커 앞 1.3~1.9 m에 로봇이 설 바닥이 있어야 한다. 확인 위치 거리는 실제 camera_info로 계산한다(`camera_framing.py`, 파라미터 `real_camera_framing`, 기본 켜짐). 시험 세계: `sil/make_desk_world.py --mode edge|top`, 렌더 확인: `sil/check_desk_markers.py`.

높은 물체 관측(2026-11-17): 깊이 카메라로 본 0.30~1.00 m 높이 물체(책상 끝면 등)를 카메라 시점 계획 대상에 넣는다(`raised_surfaces.py`, `raised_view_range` 기본 5 m, 0이면 끔). 주행·비용지도에는 쓰지 않는다. 확정할 수 없을 만큼 높은 마커는 다시 보러 가지 않는다(`marker_skipped_too_high`). 실기 출발 위치에서 정지 상태로 점검: `python3 analysis/live_raised_check.py --seconds 12`(로봇이 도크 밖에 있어야 깊이·LiDAR가 나온다).

목표 선택 보완(2026-11-17 연습 영역 실기 뒤):
- 관측 위치와 커버리지 후보를 고를 때, 영역·실패 구역·높은 물체·장애물 여유 조건을 **먼저** 거르고 상위 5개를 고른다(`local_views.camera_view_goals`, `coverage_view_goals`). 전에는 v13이 고른 5개를 나중에 걸러, 실기에서 272초 동안 목표가 없었다.
- 스캔으로 끝나는 목표는 지도 장애물과 가상 벽에서 `scan_goal_clearance`(기본 0.45 m) 이상 떨어진다. 남은 후보가 없을 때만 v13 기준(0.30 m)으로 낮춘다.
- 스캔(Nav2 Spin)이 중단되면, 0.3~1.2 m 안에서 가장 여유 있는 곳으로 옮겨 다시 돈다(`scan_reposition_max` 기본 6회, 같은 자리 1회).
- 연습 영역의 허용 범위는 가상 벽에서 0.45 m, 거울·유리·사물함에서도 같은 여유를 둔다.
- 연습 영역에서는 마커가 24 px 이상으로 보일 때만 벽을 "봤음"으로 센다(`seen_min_edge_px`, 기본 -1 = 연습 영역 24, 시연 0).

탐색 규칙 스위치 `--view-rules auto|field|v13`(2026-11-18, `demo.sh start`·`session.bash mission(-dev)`에 그대로 붙인다):

| 항목 | `field` (연습 `mission-dev` 기본) | `v13` (시연 `mission` 기본) |
|---|---|---|
| 벽을 "봤음"으로 세는 기준 | 그 자리 마커가 24 px 이상으로 보일 때, 정지 프레임은 4 m까지. 중심 높이 0.15–0.77 m 마커가 모두 화면에 들어오는 1.71 m 이상에서만(`seen_min_distance`, -1 = camera_info로 계산) | 깊이 점이 닿으면(정지 3 m, 회전 중 2 m) |
| 면 방향 | 칸 단위(기본). 선택: `TB4_AUTOPILOT_PARAMS='{"seen_face_bins": 8}'`이면 같은 0.15 m 칸도 면 방향 8구간별로 따로 기억(지도 법선을 카메라 쪽으로 돌려 쓰고, 법선이 없으면 시선 방향) | 칸 단위(뒷면·옆면을 봐도 앞면까지 봤음) |
| 두 번 스캔해도 못 본 칸 | 목표에서 뺀다(`view_strike_limit` 2) | 계속 목표 |
| 스캔 회전각 계산 | 실제 카메라 화각(±28°, camera_info − 4°) | v13 가정 ±38° |
| 스캔 목표와 장애물 거리 | 0.45 m | 0.30 m(v13) |
| 영역 조건 거르기 | 상위 5개를 고르기 전 | 방 제한이 걸렸을 때만 그 전 |
| 공통 | 가상 벽에서 0.45 m, 스캔 실패 시 0.3~1.2 m 옮겨 재스캔, 실패 순간 지역 비용지도 저장(`scan_abort_NN.npz`, 분석 `analysis/scan_aborts.py RUN_DIR --png out.png`), 목표가 연속 즉시 실패하고 범퍼 가상 벽이 로봇 0.40 m 안이면 로봇 0.45 m 안의 범퍼 점만 삭제(`virtual_trim_near_robot`) | 같음 |

- `auto`는 사전 지도가 있으면(`--dev-glass-guard`, 즉 `mission-dev`) `field`, 없으면 `v13`이다. 실행 기록 `run_args.json`의 `view_rules`, `launch.log`의 `view rules:` 줄로 확인한다.
- 근거: 11-17 연습 영역 실기 기록 재생에서 비스듬한 시야를 "봤음"으로 센 것이 마커 미발견 원인이었다. 시뮬레이터는 이 실패를 재현하지 못한다. 같은 시험 23개를 동시에 돌린 비교에서 `field`는 마커 55/66, `v13`은 61/69(88%)를 찾았고, 시연 조건에서는 더 오래 걸렸다(배치 시험 중앙값 331초 대 289초). 그래서 시연 기본값은 `v13`으로 두고, 실제 효과는 다음 연습에서 확인한다.
- 마커 배치 시험 세계: `sil/make_placement_worlds.py`가 `sil/world_place_p{1..8}_{demo,field}.json`을 만든다(p1 벽 낮음·높음·창턱, p2 기둥 정면·옆면, p3 책상 끝·사물함, p4 기둥 옆 벽·북쪽 사물함·동쪽 창턱, p5 바닥 상자 0.45 m 2개·남쪽 기둥, p6 다른 책상 끝 3곳, p7 방 모서리 벽·사물함 옆면, p8 남쪽 기둥·동쪽 벽 낮음). `sil/check_desk_markers.py WORLD`로 24개 마커 모두 1.9 m 안에서 확정 품질로 보이는지 확인했다.
- 2026-11-18 동시 비교(같은 코드 `f6f3f5ae`, 배치 8종·책상 끝·벽 29회씩): `v13` 마커 57/84(1회 시작 실패), 600초 초과 21, 충돌 158 / `field` 68/87, 16, 45. 책상 끝 마커는 두 규칙 모두 25/37로 가장 약했다. 놓친 판마다 로봇이 0.7–2.1 m 옆을 지나갔고, 마커 주변 칸 9개 중 7개가 뒤쪽 관측으로 이미 '봤음'이었다 → 면 방향 기억(`seen_face_bins`)을 만들었다. 같은 코드(`93624b71`) field 규칙에서 켬·끔 16회씩 동시 비교: 책상 끝 22/31 대 20/31로 조금 늘었지만, 시연 조건의 다른 배치가 9/12 대 12/12로 줄고 전체 마커 36/48 대 37/48, 600초 초과 11 대 9, 충돌 8 대 0이었다. 그래서 기본은 끄고 선택 기능으로 둔다.

## 운영 VM 점검 (2026-11-18, Parallels `ROS 2 Jazzy Desktop 24.04`)

| 항목 | 결과 |
|---|---|
| OS·ROS | Ubuntu 24.04.5 LTS aarch64, ROS 2 Jazzy, slam_toolbox·Nav2·rviz2·cv_bridge·rmw_cyclonedds_cpp 설치 |
| 탐색·인식 패키지 | `~/tb4_demo_ws`(symlink 설치)의 `autopilot.py`·`core.py`·`aruco_depth.py`·`sync.py`·`readiness.py`가 Mac 원본과 해시 일치 |
| 무선 실행 준비 | zenoh-bridge-ros2dds v1.10.2, `static_tf_union.py`, firefox, SSH 별칭 `tb4`(키 `id_ed25519_tb4`), `session.bash`·`demo.sh` 문법 검사 통과 |
| 시험 | 단위 시험 10개 파일 통과, 스모크 v13 64/64·field 69/69 |
| 가상 로봇 전체 실행 | 시연(`v13`, 150 s): READY → 주행 → 마커 1개 확정 → 지도·`markers.csv` 저장. 연습(`field`, `--dev-glass-guard`): 38초에 거울·유리 보호 잠김 |

VM에서 찾고 고친 것:
- 연습 실행 중 VM 전체가 약 6초 멈춰(가상 로봇 센서 시각 6.3초 지연) Nav2 `controller_server` 생존 신호가 끊겼고, lifecycle manager가 Nav2 전체를 리셋했다(`bond_timeout` 5 s). 실기 7회 로그에는 한 번도 없었다. `bond_timeout`을 15 s로 늘렸다. 로봇 정지는 이 값과 무관하다(`demo_guard` 0.35 s, 로봇 필터 0.35 s, Create3 0.5 s).
- 리셋 도중 보낸 목표가 응답을 받지 못하면 v13은 그 목표를 끝까지 기다려 남은 시간 내내 멈췄다(재현: 리셋 뒤 190초 무동작). 이제 응답 없는 요청은 5초 뒤 버리고(`goal_response_timeout`), 늦게 수락되면 취소한다. Nav2가 없는 동안은 목표를 보내지 않으며(`nav2_unavailable`·`nav2_available` 기록), 거부된 목표는 방문 목록에서 되돌리고 1초 뒤 다시 고른다. 수정 뒤 VM에서 Nav2를 일부러 리셋하면 연습 1회·시연 2회 모두 10~17초 만에 주행을 재개했다. 응답 없는 요청을 버리는 동작은 스모크 시험으로만 확인했다(실행 중에는 그 상황이 다시 생기지 않았다).
- 처음 실패에서는 탐색기가 시간 제한(150 s)에도 끝나지 않고 종료 신호까지 멈춰 있었다. 같은 상황을 재현하지 못해 원인은 확정하지 못했다. `tick()`이 20초 넘게 돌지 않으면 모든 스레드의 스택을 실행 폴더의 `hang_traceback.txt`에 남긴다(`hang_dump_after`).

## 로봇 없이 시험 (VM 가상 로봇)

Parallels에서는 Gazebo 카메라 렌더링이 동작하지 않아(OGRE 셰이더 오류) `sil/fake_tb4.py`를 만들었다. Isaac 스튜디오 `world.json`을 읽어 실제 로봇과 같은 토픽·형식·좌표계로 LiDAR, odom(1% 오차), TF, 정렬 RGB-D(ArUco 렌더링), Create3 상태, `/reset_pose`, 0.5초 명령 타임아웃, 충돌 기록을 낸다. 시연 스택은 수정 없이 그대로 붙는다.

```bash
cd ~/tb4_demo/sil
bash sil_trial.sh 이름 world.json --speed 0.25 --max-w 0.8      # 무인 10분 시험 1회 + 채점(sil_score.json)
python3 make_world.py --seed 21 --profile mixed --out rand.json   # 마커 배치·크기 무작위 맵
```

`sil_evaluate.py`는 SIL 정답 위치로 채점표 항목(2 m 접근, ID 인식, 지도 위치 0.5 m 이내)을 계산한다. 시간 점수는 계산하지 않는다.

### 2026-11-15 SIL 결과 (시간 점수 제외 75점 만점)

| 배치 | 속도 | 결과 | 점수 | 위치 오차 | 충돌 |
|---|---|---|---|---|---|
| 스튜디오 기본(24/32/20 cm) · 수정 전 | 0.15 | 600 s 시간 초과, 2/3 | 55 | 103번 1.07 m | 0 |
| 스튜디오 기본 | 0.15 | 600 s 시간 초과, 2/3 (103 미확인) | 50 | 0.02·0.05 m | 0 |
| 스튜디오 기본 | 0.25 | **299.8 s 3/3** | 75 | 0.02·0.26·0.17 m | 0 |
| 무작위 seed 21 (14–19 cm) | 0.25 | **326.4 s 3/3** | 75 | 0.23·0.02·0.02 m | 0 |
| 무작위 seed 23 (모두 16 cm) | 0.25 | 600 s 시간 초과, 2/3 (709 미확인) | 60 | 0.06·0.04 m | 0 |

첫 실행에서 v13이 마커를 odom 좌표로 누적하는 문제가 드러났다. Isaac은 odom 오차가 없어 문제가 없었지만 1% odom 오차에서 회전이 쌓이자 103번이 0.6 m 넘게 어긋나 같은 마커로 묶이지 않았고 최종 위치도 1.07 m 틀렸다. `demo_autopilot.py`가 관측마다 그 시각의 map←odom 변환으로 지도 좌표에 누적하도록 고친 뒤의 오차는 0.02–0.26 m다. 0.15 m/s로는 스튜디오 기본 배치에서도 10분 안에 끝나지 않았다. 원본 기록은 `sil/evidence/trials_20261115/`.

## Isaac Sim 사전 검증 (`milab_pro6000_dev`, 2026-11-16)

기존 `milab_pro6000_sim`(10215)이 내려가 있어 같은 물리 장비의 다른 컨테이너인 `milab_pro6000_dev`(10212, Ubuntu 20.04)의 `/workspace/mart_team2/tb4_isaac_20261116/` 아래에 독립된 Ubuntu 24.04 + ROS 2 Jazzy `chroot` 환경을 구성해 기존 `/workspace/mart_team2/isaac-sim`(5.1.0-rc.19, `isaacsim.ros2.bridge` Jazzy)과 연결했다. 공유 경로는 수정하지 않았다.

```bash
ssh milab_pro6000_dev
/opt/conda/bin/python3 /workspace/mart_team2/tb4_isaac_20261116/project/physical_robot/demo/isaac/run_isaac_demo.py \
  --mode demo --gpu 1 --domain 77 --speed 0.25 --max-w 0.7 --time-limit 600
```

| 배치 | 속도 | 결과 (`evaluate_run.py --require-all`) | 마커 좌표 오차 | 최소 장애물 여유 | 물리 정지 |
|---|---|---|---|---|---|
| 스튜디오 기본 (ID 7·42·103, 24/32/20 cm) | 0.25 m/s | **404.4 s 3/3 (`mission_passed=true`)** | 0.72·1.24·0.46 cm | 0.305 m | 1.8 s 내 정지 |
| 무작위 seed 23 (ID 36·432·709, 모두 16 cm) | 0.25 m/s | **425.5 s 3/3 (`mission_passed=true`)** | 2.27·2.15·0.86 cm | 0.369 m | 2.0 s 내 정지 |

Isaac 물리 검증 과정에서 실전 전에 고친 두 가지 결함:
1. `make_params.py`에서 RPP의 `max_angular_accel`을 3.0으로 낮추자(`dt=0.05 s`), 정지 마찰로 차체가 안 돌 때 명령 각속도가 `odom_w ± 0.15 ≈ −0.18 rad/s`에 갇혀 제자리 회전이 멈췄다. 원본 `nav2_isaac.yaml`의 `10.0`으로 복원해 해결했다(가감속 완화는 뒷단 `velocity_smoother`가 담당).
2. 로봇 발밑 LiDAR 사각지대 몇 칸이 1 Hz SLAM 지도에 미관측(`-1`)으로 남을 때 중복 경로 검사가 상위 frontier 6개를 연속 거절했다. 목표점 자체는 이미 `osp_tb4/core.py`의 `safe_grid`가 관측된 빈 공간 연결성분 안에서만 고르므로 중복 거절기를 제거했다.

원본 결과와 검출 영상은 `isaac/evidence_20261116/`에 보존했다.

## 다른 노트북에 설치

Ubuntu 24.04 + ROS 2 Jazzy가 있는 노트북에서 묶음을 풀고 `bash install_laptop.sh --wired <유선IF>`를 실행한다. `~/tb4_demo_ws`에 인식·탐색 패키지를 빌드하고 `~/tb4_demo/demo`에 이 폴더를 복사한다. `--wired`를 주면 수업 LAN 설정(192.168.185.5/24, 224.0.0.0/4 경로) 프로필 `tb4-wired`를 만든다.

## 실물에서 아직 확인하지 않은 것

- 로봇 쪽 OAK-D가 RGB와 정렬된 depth를 같은 시각으로 내보내는지와 실제 토픽 이름 (`preflight`의 `rgbd_exact_pairs`)
- Create3 `/reset_pose`가 이 펌웨어에서 odom을 0으로 만드는지 (`origin_reset.json`)
- `/cmd_vel` 형식이 TwistStamped인지 (`preflight`의 `cmd_vel`)
- 0.15 m/s에서 10분 안에 세 마커를 찾는지, 속도를 올릴 때의 정지 거리
- 스튜디오 서쪽 유리·출입구로 레이저가 새어 생기는 바깥 frontier로 향하지 않는지
