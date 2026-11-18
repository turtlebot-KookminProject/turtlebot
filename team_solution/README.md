# TurtleBot4 자율 탐색 · SLAM · ArUco 목표 인식

> 🧭 **로봇은 SLAM 지도를 만들면서, 카메라로 아직 제대로 보지 못한 면을 찾아간다. 품질 조건을 통과한 ArUco 마커만 지도에 확정한다.**
>
> 본 시연(`mission`)은 v13 규칙, 연습(`mission-dev`)은 field 규칙이 기본이다. 팀원이 운영 VM에서 가상 로봇으로 두 모드를 끝까지 실행해 확인했다. 아래 수치는 **SIL(가상 로봇)·VM 검증 결과이며, 해당 최종 구성의 실기 효과는 아직 확인하지 않았다.** 실행 순서는 [8절](#8-수동-실행)에 있다.

| 항목 | 기준 |
|---|---|
| 기준 코드 | 2026-11-18 · 팀원 원본 코드 `28c2771e` (이 자료 저장소의 커밋 번호와 별개) |
| 주행 설정 | **0.25 m/s · 600 s · 마커 3개** |
| 실행 위치 | 노트북 Ubuntu VM · Wi-Fi/Tailscale |
| 상태 | **SIL·VM 검증 · 실기 연결 시험에서 회전 확인, 자율탐색 미검증** |

이 README는 팀원이 제공한 실행·검증 정리를 반영한 안내다. 아래 결과를 이 자료 저장소에서 새로 실행하거나 독립 재검증한 것은 아니다.

## 자료와 설치 묶음

| 자료 | 내용 / 제공 상태 |
|---|---|
| [실행 안내 원문](README_ko.md) | 운영 VM 점검을 포함한 팀원 원본 문서 |
| [시뮬레이터 분석 보고서](REPORT_sim_findings_20261116.md) | 1–16절: 배치 8종 비교, 책상 끝 원인, Nav2 리셋 대응 |
| [실측 SLAM 지도 ZIP](turtlebot4_studio_slam_20261106.zip) | 2026-11-06 지도·pose graph·지도 정합/비교 결과 |
| 다른 노트북 설치 묶음 | `tb4_demo_bundle_20261118_1538.tar.gz` · 코드 `28c2771e` · 약 2.6 MB · 실행 소스는 아래 `demo/`, `ws_src/`에 압축 해제해 포함. 원본 tar.gz는 별도 다운로드 파일 |

설치 묶음의 전달받은 SHA-256:

```text
8c14dbc7d1882c74e7b103453ca6ab72104b8fde33577c798ea9fa352516765f
```

**실제 실행 소스가 포함돼 있다.** `demo/`는 실행·guard·무선·SIL 코드, `ws_src/`는 ROS 패키지 `osp_tb4`와 `autopilot_package`, `install_laptop.sh`는 노트북 설치 스크립트다. [원본 묶음 해시·파일별 SHA-256](source_bundle_manifest.json)을 보존한다. 지도 ZIP은 실행 코드와 별도 자료이며 내부 README는 지도 설명이다.

```bash
git clone https://github.com/turtlebot-KookminProject/turtlebot.git
cd turtlebot
bash install_laptop.sh
# ROS 의존성이 이미 있으면: bash install_laptop.sh --no-apt
```

설치 후 실행 위치는 `~/tb4_demo/demo`이며 아래 8절을 따른다. 설치는 기존 `~/tb4_demo/demo`와 해당 팀원 패키지 소스를 교체하므로 기존 설치가 있다면 먼저 보존한다. 원본 tar.gz는 중복 업로드하지 않고 압축 해제한 코드를 버전 관리한다.

[Native Ubuntu LAN 연결 절차·실기 연결 시험 기록](demo/README_LAN_native_20261118.md) — 2026-11-18: RGB-D·센서 준비와 저속 회전을 확인했다. 전방 장애물 때문에 충분한 이동은 검증하지 못했다.

## 1. 전체 구조

로봇은 센서를 보내고 명령만 받는다. 지도, 경로, 마커 인식, 목표 선택은 모두 노트북 VM에서 돈다.

| 구성 | 실행 위치 | 하는 일 |
|---|---|---|
| `slam_toolbox` | VM | LiDAR로 실시간 지도 생성. 출발 위치가 원점 |
| Nav2 | VM | NavFn 경로 계산, RPP 경로 추종, Spin 회전 스캔 |
| `aruco_depth` | VM | RGB ArUco ID 검출, depth 기반 3D 위치·면 방향·화면 크기·흰 여백 검사 |
| `demo_autopilot.py` | VM | 목표 선택, '봤음' 기억, 마커 관측 누적·확정, 막힘 복구 |
| `demo_guard.py` | VM | 로봇에 넘기기 전 속도 명령 자동 차단 검사 |
| `prior_room.py` 외 | VM · 연습 전용 | 거울·유리를 가상 벽으로 처리 |
| `robot_cmd_filter.py` | 로봇 | 0.35초 넘게 늦은 명령과 중복 명령 폐기 |
| 대시보드 `:8770` · RViz | VM | 시작·비상정지, 지도·경로·마커·카메라 화면 |

SSH 터널을 센서·명령용과 카메라용으로 나눠 영상이 밀려도 LiDAR와 명령에 미치는 영향을 줄인다. 양쪽 Zenoh 브리지는 각 기기의 `127.0.0.1`에서만 대기해 캠퍼스 Wi-Fi에 포트를 열지 않는다.

## 2. 임무 한 번의 흐름

| 단계 | 내용 |
|---|---|
| 준비 | 출발 위치에서 odom 원점 리셋 → SLAM·Nav2·인식·탐색기 시작 → READY |
| 시작 | `go` 신호와 함께 10분 시계 시작, 출발 자리에서 한 바퀴 스캔 |
| 반복 | 목표 선택 → 이동 → 끊어 돌며 스캔 → 관측 기억·마커 갱신 |
| 끝 | 마커 3개 확정 또는 600초 → 정지, 지도·마커 좌표 저장 |

목표 하나를 끝낼 때마다 다음 절의 순서로 다시 고른다. 이동 중 확정 전 마커가 보이면 해당 마커 확인을 우선한다.

## 3. 다음 목표를 고르는 순서

| 순위 | 목표 | 조건 |
|---|---|---|
| 1 | 마커 확인 위치 | 확정 전 마커 정면의 1.9m 이내 지점. 아직 지도에 없으면 마커에 가장 가까운 도달 가능 지점 |
| 2 | 가까운 카메라 관측 위치 | 경로 3m 안의 아직 안 본 면. 연속 3회까지 |
| 3 | LiDAR 프런티어 | 지도의 미탐색 경계 |
| 4 | 커버리지 관측 위치 | 프런티어가 없을 때 안 본 면이 가장 많이 보이는 자리 |
| 5 | 탈출 | 30초 동안 목표가 없으면 실패 구역 정리·재스캔·지나온 길 되짚기. 최대 4회 |

후보는 상위 5개를 고르기 **전에** 장애물·가상 벽 여유, 실행 중 실패 구역, 연습 영역 조건으로 거른다. 보완 규칙의 스캔 목표 여유는 0.45m이며, 남은 후보가 없을 때 v13 기준 0.30m로 낮춘다. 모드별 기준은 아래 표와 같다.

스캔은 0.9rad씩 0.7rad/s로 돌고 0.8초 멈춘다. 0.35rad/s보다 빨리 도는 동안의 depth 영상은 '봤음'으로 기록하지 않는다.

## 4. '봤음' 판정

벽·가구 면을 0.15m 칸으로 나눠 카메라로 본 칸을 기억한다. field는 그 자리에 마커가 있었다면 실제로 읽을 수 있는 조건에서만 관측을 인정한다.

| 항목 | field · 연습 `mission-dev` 기본 | v13 · 시연 `mission` 기본 |
|---|---|---|
| 봤음 기준 | 마커가 24px 이상으로 찍히는 각도·거리 | depth 점이 닿기만 하면 |
| 가까운 쪽 한계 | 1.71m 이상: 중심 높이 0.15–0.77m 마커가 화면에 들어오는 거리 | 없음 |
| 먼 쪽 한계 | 정지 4m, 회전 중 2m | 정지 3m, 회전 중 2m |
| 면 방향 | 기본 칸 단위, 선택 시 8방향별 기억 | 칸 단위, 뒷면 관측도 앞면 관측으로 처리 |
| 두 번 스캔해도 못 본 칸 | 목표에서 제외 | 계속 목표 |
| 회전각 계산 | 실제 화각 ±28° | ±38° 가정 |
| 스캔 목표 장애물 여유 | 0.45m | 0.30m |

**면 방향 기억은 기본으로 끈다.** 얇은 물체는 뒤·옆만 보고 앞면도 봤다고 기록될 수 있다. SIL에서 책상 끝을 놓친 판은 로봇이 마커 옆 0.7–2.1m를 지났지만 주변 9칸 중 7칸을 뒤쪽에서 이미 봤다고 기록했다. 면 방향 기억을 켠 비교에서는 책상 끝 발견이 20/31에서 22/31로 조금 늘었으나, 다른 시연 조건 배치는 12/12에서 9/12로 줄고 충돌은 0에서 8로 늘었다. 따라서 [8-F](#f-주요-옵션)의 선택 기능으로 둔다.

## 5. 마커 확정 조건

- 가장 짧은 변이 21px 이상이고 흰 여백 검사를 통과한 품질 관측.
- 품질 관측 5회 이상, 첫 품질 관측부터 0.8초 이상.
- 관측 위치의 퍼짐(중앙값) 0.15m 이하.
- 가장 가까운 품질 관측이 1.9m 이내. 채점 기준 2m에 0.1m 여유를 둔다.
- 관측 시각의 `map←odom` 변환으로 지도 좌표에 누적한다. odom 좌표만 누적하는 방식 대신 SLAM 보정을 반영한다. SLAM 자체의 오차까지 없어진다는 뜻은 아니다.
- 현재 카메라 구성에서 중심 높이 0.77m 초과 마커는 1.9m 안에서 화면에 모두 들어오지 않아 재확인 목표에서 제외한다. 이 높이는 해당 구성 기준이며 모든 카메라에 공통인 한계가 아니다.

## 6. 막혔을 때와 안전 장치

다음은 팀원이 제공한 구현·시험 내용이다. 실제 로봇에서는 출발 전 점검으로 명령·센서 경로를 확인한다.

| 상황 | 처리 |
|---|---|
| Nav2 목표 실패 | 실패 주변을 그 실행에서 제외: Nav2 중단 2.5m, 그 밖 1.0m, 움직이지 못한 실패 0.8m. 지나온 길 0.3m 안은 제외하지 않음 |
| 30초 동안 거리 0.25m도 줄지 않음 | 목표 취소, 1.0m 제외 |
| 좁은 틈에 갇힘 | 지나온 길을 0.06m/s로 최대 1.2m 후진한 뒤 Nav2로 1.5m 되돌아감 |
| 범퍼 충돌 | 가상 장애물 등록. 두 범퍼 지점이 직선 위면 최대 3m 벽으로 연장 |
| 범퍼 가상 벽 때문에 즉시 실패 반복 | 로봇 0.45m 안의 범퍼 점만 지움. 방 경계 벽은 유지 |
| Spin 중단 | 0.3–1.2m 안의 여유 있는 자리로 이동·재스캔, 최대 6회. 당시 비용지도 `scan_abort_NN.npz` 저장 |
| Nav2 리셋·생존 신호 15초 초과 | 복구까지 목표 전송 대기. 응답 없는 요청은 5초 후 버리고 늦게 수락되면 취소. 거부 목표는 방문 목록에서 빼고 1초 뒤 재선택 |
| 탐색기 20초 이상 멈춤 | 모든 스레드 스택을 `hang_traceback.txt`에 기록 |
| `demo_guard` 차단 | 임무 미실행·비상정지·Nav2 명령 0.35초 끊김·LiDAR/odom 0.5초 끊김 또는 시각 불일치·배터리 15% 미만·도킹·다른 `/cmd_vel` 발행자·속도 초과·후진(복구 전용 채널 제외)·범퍼/낭떠러지/바퀴 들림·전방 여유 부족(0.25m + 0.6s × 속도)·회전 여유 0.19m 미만 |
| 통신 끊김 | 로봇 필터가 0.35초 넘은 명령 폐기. 명령이 0.5초 없으면 Create3 자체 정지 |

## 7. 연습 모드 전용: 거울·유리 = 벽

팀원 안내의 본 시연 조건은 거울·유리 앞에 사람이 서 있어 LiDAR에 벽으로 보이는 환경이다. 연습(`mission-dev`)은 이를 가상 벽으로 재현하며, 시연(`mission`)에서는 꺼진다.

- 실행 SLAM을 11-06 스튜디오 지도에 정합하고 같은 답이 두 번 나오면 잠근다. 기존 실기 정합은 약 28초였고 잠기기 전에는 제한이 없다.
- 잠기면 서쪽 거울 16.1m·남쪽 유리 7.5m의 15cm 앞에 벽을 스캔에 추가한다(`/demo/scan_walled`). 비용지도·충돌 감시만 이 스캔을 쓰고 SLAM은 원래 스캔을 사용한다.
- 벽 너머 및 안쪽 0.45m 이내 목표는 제외한다.
- 뜬 사물함은 기본 제외하며 `--dev-guard-lockers`로 포함한다.
- 대시보드의 '거울·유리 = 벽 처리 중'으로 활성 여부를 확인한다.

## 8. 수동 실행

**설치 묶음을 설치한 운영 환경에서 실행한다.** 1번만 Mac, 2–8번은 VM의 `~/tb4_demo/demo/wireless` 터미널이다. 주행 시작은 현장 감시자가 로봇 옆에 있을 때만 한다.

| 순서 | 할 일 | 명령 / 조건 |
|---|---|---|
| 1 | 무선 경로 확인 · Mac | `/Applications/Tailscale.app/Contents/MacOS/Tailscale ping 100.69.177.117` · `via DERP`가 아니어야 함 |
| 2 | 세션 올리기 | `bash session.bash up` · 터널 2개 up, 대시보드 열림 |
| 3 | 부팅 후 1회 RGB-D 전환 | `ssh tb4 'bash ~/tb4_demo_wireless/robot_demo.bash camera-rgbd'` · 정상 종료 |
| 4 | 정지 상태 점검 | `bash session.bash check` · 마지막 `"ready": true` |
| 5 | 로봇 배치 | 도크 밖 출발 위치, 배터리 40% 이상, 감시자 대기 |
| 6 | 임무 준비 | 시연 `bash session.bash mission` / 연습 `bash session.bash mission-dev --targets 3` · READY 대기, 기본 최대 90초 |
| 7 | 시작 | 대시보드 [시작] 또는 `bash session.bash go` |
| 8 | 종료 | 자동 종료 또는 [중단·저장] 뒤 `bash session.bash down` · 결과 `~/tb4_demo/runs/<시각>/` |

### A. 출발 전 점검

로봇을 도크에서 내리고 배터리 40% 이상·현장 감시자를 확인한다. Parallels `ROS 2 Jazzy Desktop 24.04` VM의 `ros` 계정으로 데스크톱에 로그인해야 RViz·대시보드 창이 뜬다.

Mac에서 무선 경로를 확인한다.

```bash
/Applications/Tailscale.app/Contents/MacOS/Tailscale ping 100.69.177.117
```

`via DERP(...)`는 중계 경로다. 무선 주행 대신 [E의 유선 연결](#e-유선수업-lan으로-실행)을 사용한다. `via <IP>:<포트>`면 직접 경로다. 주소·SSH 별칭은 팀원 운영 환경 기준이다.

### B. 세션 올리기와 점검

```bash
cd ~/tb4_demo/demo/wireless
bash session.bash up
ssh tb4 'bash ~/tb4_demo_wireless/robot_demo.bash camera-rgbd'
bash session.bash check
```

`up`은 브리지·터널 2개·고정 TF·대시보드(`http://127.0.0.1:8770/`)를 띄운다. 로봇은 움직이지 않는다. `check` 마지막의 `"ready"`가 `true`여야 한다.

| 항목 | 통과 기준 |
|---|---|
| `sensors` | scan >5Hz, odom >10Hz, 두 센서 지연 p95 <0.5초, RGB >3Hz(정상 6Hz) |
| `rgbd_exact_pairs` | RGB·depth 동일 시각 쌍 5개 이상 |
| `tf` | 좌표 변환 연결 모두 true |
| `status` | 배터리 값 수신 |
| `command_path` | 정지 명령 20개 이상 전달, 1초 지난 명령 5개 이상 폐기 |

도킹 후 카메라가 죽으면 `bash session.bash camera-recover`, 터널만 끊겼으면 `bash session.bash tunnels`, 상태 조회는 `bash session.bash status`다.

### C. 임무 시작

로봇을 출발 위치에 두고 움직이지 않게 한다. 이 위치가 지도 원점이 된다.

```bash
# 시연: 마커 3개, v13, 거울·유리 처리 없음
bash session.bash mission

# 연습: 방 전체, 마커 3개, field, 거울·유리 벽
bash session.bash mission-dev --targets 3

# 같은 배치에서 v13 비교
bash session.bash mission-dev --targets 3 --view-rules v13
```

odom 원점 리셋은 실패 시 최대 3회 재시도한다. `READY. Give the start signal with: demo.sh go`가 나온 뒤 대시보드 [시작] 또는 아래 명령으로 시작한다. 연습 모드의 벽 처리는 시작 후 약 30초 내 활성 여부를 확인한다.

```bash
bash session.bash go
```

### D. 멈추기와 끝내기

```bash
bash session.bash estop     # 비상정지: 명령 차단
bash session.bash release   # 비상정지 해제
bash session.bash abort     # 임무 중단·결과 저장
bash session.bash down      # 스택·브리지·터널 종료
```

대시보드에는 [시작]·[비상정지]·[정지 해제]·[중단·저장]이 있다. `~/tb4_demo/demo/demo.sh console`의 k·Space는 정지, r은 해제, a는 중단·저장이다. 위험 시 비상정지를 사용하고, 정지가 작동하지 않으면 현장 감시자가 안전하게 물리적으로 주행을 중단한다. 마지막 결과는 `~/tb4_demo/demo/demo.sh last`로 확인한다.

| 결과 파일 | 내용 |
|---|---|
| `map.pgm` · `map.yaml` | 출발 위치 원점의 SLAM 지도 |
| `markers.csv` · `map_with_markers.png` | 확정 ID·지도 좌표 |
| `events.jsonl` · `launch.log` | 목표·스캔·확정·복구·Nav2 부재 기록 |
| `run_args.json` | 실행 옵션, `view_rules` 확인 |
| `scan_abort_NN.npz` | 회전 중단 당시 지역 비용지도 |
| `hang_traceback.txt` | 20초 이상 멈춤 스택. 평소 빈 파일 |

### E. 유선(수업 LAN)으로 실행

중계 경로일 때는 모든 `session.bash` 명령 앞에 `TB4_WIRED=1`을 붙인다. 로봇 주소는 `192.168.185.3`이다.

```bash
TB4_WIRED=1 bash session.bash up
TB4_WIRED=1 bash session.bash check
TB4_WIRED=1 bash session.bash mission-dev --targets 3
```

준비 후 시작·종료 명령에도 같은 접두어를 사용한다.

### F. 주요 옵션

`mission`·`mission-dev` 뒤 옵션은 기본값을 덮어쓴다.

| 옵션 | 기본값 | 내용 |
|---|---|---|
| `--targets N` | mission 3 / mission-dev 1 | 마커 수. 연습에서도 3개 비교 시 직접 지정 |
| `--view-rules auto\|field\|v13` | auto | 연습 field, 시연 v13 |
| `--speed` | 0.25 | 최대 속도 m/s |
| `--time-limit` | 600 | 제한 시간 s |
| `--room-scope glass\|glass_lockers\|room\|zone` | glass | 연습 보호 범위 |
| `--dev-guard-lockers` | 끔 | 뜬 사물함도 벽 처리 |
| `--record` | 끔 | rosbag 저장 |

면 방향 기억은 기본 끔이며, 아래처럼 선택한다.

```bash
TB4_AUTOPILOT_PARAMS='{"seen_face_bins": 8}' bash session.bash mission-dev --targets 3
```

### G. 로봇 없이 시험 · VM 가상 로봇

가상 로봇은 실제와 같은 토픽으로 LiDAR·odom·RGB-D·충돌 기록을 내며 시연 스택을 붙인다. 실제 로봇 주행과 동시에 실행하지 않는다.

```bash
cd ~/tb4_demo/demo/sil
export TB4_SIL_ARGS="--camera-rate 6 --camera-exposure 0.025 --camera-jpeg 90 --cmd-delay 0.12 --cmd-drop 0.05 --marker-min-edge-px 22"

# 시연 조건
bash sil_trial.sh trial01 world_place_p6_demo.json --speed 0.25 --max-w 0.7 --scan-w 0.7 --targets 3 --time-limit 600

# 연습 조건
TB4_PRIOR_DIR=$HOME/tb4_demo/demo/sil/prior_sil bash sil_trial.sh trial02 world_place_p6_field.json \
  --speed 0.25 --max-w 0.7 --scan-w 0.7 --targets 3 --time-limit 600 --dev-glass-guard
```

카메라 주기·노출·명령 지연을 모사한다. 출발 위치는 `TB4_SIL_START="x y yaw"`, 배치 8종은 `world_place_p1`–`p8_{demo,field}.json`이다. 채점 결과는 `~/tb4_demo/sil_runs/<이름>/score.json`에 남는다.

### H. 문제가 생겼을 때

| 증상 | 조치 |
|---|---|
| RGB/depth 0Hz 또는 ready=false | 부팅 후 `camera-rgbd`, 도킹 후 `camera-recover` |
| 터널 down | `bash session.bash tunnels` |
| Tailscale via DERP | 무선 주행 중지, 유선 연결 |
| origin reset failed 3 times | `status`로 연결 확인 후 다시 mission |
| Not ready after 90 s | `~/tb4_demo/demo/demo.sh stop`, 실행 폴더 launch.log 확인 후 재준비 |
| RViz·대시보드 창 없음 | VM 데스크톱 ros 로그인 후 `bash session.bash gui` |
| Nav2 리셋 | 자동 대기·재개. events.jsonl의 nav2_unavailable/nav2_available 확인 |
| 오래 정지 | hang_traceback.txt에 내용이 있으면 중단·저장 후 실행 폴더 보관 |

### I. 다른 노트북에 설치

Ubuntu 24.04 + ROS 2 Jazzy 환경에서 저장소 루트의 `bash install_laptop.sh`로 설치할 수 있다. 아래는 원본 설치 묶음을 사용할 경우의 절차다. 운영 VM에는 다시 설치하지 않는다. 설치는 `~/tb4_demo/demo`를 교체한다.

```bash
sha256sum tb4_demo_bundle_20261118_1538.tar.gz
# 위 SHA-256과 일치하는지 확인 후 진행

tar -xzf tb4_demo_bundle_20261118_1538.tar.gz
cd tb4_demo_bundle_20261118_1538
bash install_laptop.sh --wired <유선_인터페이스_이름>  # 실제 이름으로 바꿔 입력. 유선 미사용 시 옵션 생략
cd ~/tb4_demo/demo && source demo_env.bash
TB4_DOMAIN=97 TB4_DISCOVERY_RANGE=LOCALHOST python3 smoke_blocked_autopilot.py
```

설치 스크립트는 `~/tb4_demo_ws`에 패키지를 빌드하고 `~/tb4_demo/demo`에 실행 폴더를 복사한다. 로봇은 변경하지 않는다. smoke 시험이 모두 PASS인지 확인한다. `tb4` SSH 별칭·접속 키는 묶음에 없으므로 따로 설정한다.

## 9. 시뮬레이터 검증

같은 코드의 두 설정을 같은 시각에 비교한 팀원 보고 결과다. 서버 부하가 컸고 배치당 3–6회여서 통계적 우열로 단정하지 않는다. 마커 발견 수는 3개 전체 완주율과 다른 지표다.

| 비교 | 시험 | 마커 발견 | 600초 초과 | 충돌 |
|---|---|---|---|---|
| v13 대 field · 배치 8종, 책상 끝, 벽 | 각 29회 시도, v13 1회 시작 실패 | 57/84 대 68/87 | 21 대 16 | 158 대 45 |
| field 면 방향 기억 끔 대 켬 | 각 16회 | 37/48 대 36/48 | 9 대 11 | 0 대 8 |
| 최종 코드 평소 주행 · field 3, v13 3 | 6회 | 15/18 | 2 | 23 · 1회에 집중 |

최종 6회에서는 Nav2 리셋 대응 장치가 작동한 사례가 없었다. 해당 실행에서 복구 경로가 호출되지 않았다는 관측이며, 모든 정상 주행에 영향이 없다는 증명은 아니다.

| 배치 · 시연/연습 합산 | v13 | field |
|---|---|---|
| 벽 0.5m | 11/12 | 12/12 |
| 벽 아래 0.15m · 위 0.70m | 2/2 | 4/4 |
| 방 모서리 벽 | 5/6 | 5/6 |
| 기둥 정면·옆면·옆 벽 | 9/14 | 11/14 |
| 창턱 | 1/3 | 4/4 |
| 사물함 앞면·옆면 | 2/6 | 4/6 |
| 바닥 상자 0.45m | 2/4 | 3/4 |
| 책상 끝 · 늘어뜨린 마커 0.64m | 25/37 | 25/37 |

## 10. 운영 VM 점검

팀원이 Parallels `ROS 2 Jazzy Desktop 24.04`에서 확인한 결과다.

| 항목 | 결과 |
|---|---|
| OS·ROS | Ubuntu 24.04.5 LTS aarch64, ROS 2 Jazzy, SLAM Toolbox·Nav2·RViz 설치 |
| 패키지 | tb4_demo_ws의 5개 파일이 Mac 원본과 해시 일치 |
| 시연 코드 | tb4_demo/demo가 Mac·DEV 서버와 해시 일치 |
| 무선 준비 | Zenoh v1.10.2, TF 합치기, firefox, SSH tb4·키, 스크립트 문법 검사 통과 |
| 시험 | 단위 시험 10개 파일, smoke v13 64/64·field 69/69 통과 |
| 가상 로봇 전체 실행 | 시연 READY→주행→마커 확정→지도 저장. 연습 보호가 38초에 잠김 |
| Nav2 리셋 시험 | 강제 리셋 3회, 1.8–4.2초 부재 감지 후 10–17초 만에 재개, 제한시간 정상 종료 |

VM이 약 6초 멈춰 Nav2가 리셋된 사례에서 탐색기가 응답 없는 목표를 계속 기다리는 결함을 수정했다. 최초 실패에서 제한시간에도 종료하지 못한 원인은 재현되지 않아 미확정이며, 재발 시 `hang_traceback.txt`로 추적한다.

**해당 운영 VM 점검 당시 로봇이 꺼져 있어 로봇 쪽 파일과 실제 Wi-Fi 경로는 확인하지 못했다.** 현장에서 `session.bash check`가 필요하다.

## 11. 실기에서 확인할 것

- [ ] `session.bash check`의 ready=true: 로봇 파일·카메라 6Hz·명령 경로.
- [ ] 무선 직접 경로 확인. 중계면 유선 진행.
- [ ] 같은 배치에서 `mission-dev --targets 3`와 `--view-rules v13` 비교.
- [ ] 도크 옆 출발 스캔 실패 원인: `scan_abort_NN.npz`, `analysis/scan_aborts.py`.
- [ ] 거울·유리 보호의 약 30초 내 잠김 여부. VM 전체 실행에서는 38초 사례가 있음.
- [ ] `hang_traceback.txt` 내용 및 `events.jsonl`의 Nav2 부재 기록.
- [ ] 책상 끝·사물함 옆면 등 SIL에서 약했던 배치의 인식·접근 성능.

## 출처와 자료 범위

팀원이 제공한 문서·실측 지도 및 실행 요약을 바탕으로 작성했다. 원본 문서·ZIP은 보존한다. 원본에 명시되지 않은 작성자 이름·배포 라이선스는 임의로 지정하지 않는다. 실행 코드는 설치 묶음에서 가져와 포함했다. 원본 설치 tar.gz와 별도의 원시 SIL 실행 로그는 포함하지 않는다. 기존 문서에 기재된 검증 결과는 팀원 보고이며 이 저장소에서 새로 재검증했다는 뜻은 아니다.
