# 2026-12-12 실기 시험: clean_rp40 (11/28 FIELD7 대비)

이 폴더의 코드는 시뮬레이션 후보 `cand_hc_combo`입니다. clean `733497e` 코드이며 export `63c5c238c5ae5c88e15be863c56aff0b80467908`과 파일 단위로 같습니다. `field.sh start-real`은 이제 기본으로 arm `cand_hc_combo_v113_clean_rp40`을 적용합니다. 11/28 실기 코드(FIELD7)는 커밋 `8365d91`입니다. 운영 순서는 11/28과 같습니다(`install_laptop.sh` → `field.sh`).

**아직 실기에서 한 번도 주행하지 않은 설정입니다.** 아래 3절의 안전 규칙을 지켜 주십시오.

## 0. 이 폴더에서 바뀐 파일 (export 대비)

| 파일 | 내용 |
|---|---|
| `demo/field_arm_clean_rp40.bash` (새 파일) | arm의 `extra_env` 44개를 export하고 `overrides` 249개를 `TB4_AUTOPILOT_PARAMS`에 병합합니다. `--max-w 0.40 --scan-w 0.40`도 설정합니다. 시뮬레이션 러너(`run_isaac_1128.py:300-332`)와 같은 방식입니다. |
| `demo/field_arms/cand_hc_combo_v113_clean_rp40.json` (새 파일) | arm 원본 기록입니다(`arms_hc_combo.json` sha256 `3e635551…`). |
| `demo/field_arm_field7.bash` (새 파일) | 11/28 7회차 파라미터(`8365d91`의 `improved_profile.bash` 출력, max_w 0.40, scan_w 0.30, 팽창 0.21)를 그대로 씁니다. |
| `field.sh` | `start`/`start-real`에서 `improved_profile.bash` 다음에 `TB4_FIELD_ARM`(기본 `clean_rp40`, `field7`, 시험용 `profile`)에 맞는 arm 파일을 읽습니다. |
| `demo/demo.sh` | 실행 폴더마다 `autopilot_params.json`(전체 탐색 파라미터)과 `tb4_env.txt`(TB4_* 환경)를 남깁니다. |
| `demo/test_field_arm.bash` (새 파일) | `field.sh start-real`의 기본값이 시뮬레이션 매핑과 같은지 검사합니다. |
| `demo/test_improved_profile.bash` | 기존 검사가 `improved_profile.bash`만 보도록 `TB4_FIELD_ARM=profile` 두 줄을 넣었습니다. |
| `field_runs/` | 현재 main(`954fa7d`)과 같습니다. 바꾸지 않았습니다. |

`demo/mac_aruco/libnano.so`/`.dylib`은 저장소 규칙(.gitignore)대로 넣지 않았습니다. `install_laptop.sh`가 `mac_aruco/build.sh`로 새 `nano.cpp`에서 다시 빌드합니다.

## 1. 운영 명령

### 1.1 설치 (VM이 Shared 네트워크일 때, 한 번)

```bash
# 이 브랜치 받기 (기존 clone이 있으면 fetch만, 없으면 clone)
git clone https://github.com/turtlebot-KookminProject/turtlebot.git ~/turtlebot 2>/dev/null || true
cd ~/turtlebot && git fetch origin && git checkout woo/field-test-20261212-clean-rp40 && git pull --ff-only
# 11/28 설치본을 그대로 보관합니다 (되돌리기용)
cp -a ~/tb4_demo ~/tb4_demo_field7_20261212
cp -a ~/tb4_demo_ws ~/tb4_demo_ws_field7_20261212
# 새 코드 설치 (ws_src가 바뀌었으므로 colcon 재빌드가 필요합니다)
cd ~/turtlebot/woo_solution && bash install_laptop.sh --no-apt
# 확인
python3 -c "import numpy, scipy, cv2, yaml" && ls -l ~/tb4_demo/demo/mac_aruco/libnano.so
bash ~/tb4_demo/demo/test_field_arm.bash        # 마지막 줄: test_field_arm: PASS
```

로봇 쪽 파일(`demo/wireless/robot_demo.bash` 등)은 11/28과 같으므로 다시 보낼 필요가 없습니다.

### 1.2 실행 (11/28과 같은 순서, VM 터미널)

```bash
bash ~/tb4_demo/field.sh net
bash ~/tb4_demo/field.sh link
bash ~/tb4_demo/field.sh topics
bash ~/tb4_demo/field.sh camstat        # RGBD 1280x720, IR 0 mA
bash ~/tb4_demo/field.sh undock
bash ~/tb4_demo/field.sh start-real     # 출력에 "field arm: cand_hc_combo_v113_clean_rp40 (max_w 0.40, scan_w 0.40 ...)"
bash ~/tb4_demo/field.sh console        # 다른 터미널: k/Space 비상정지, r 해제
bash ~/tb4_demo/field.sh go             # 600초
bash ~/tb4_demo/field.sh abort          # 일찍 끝낼 때 (지도·마커 저장)
bash ~/tb4_demo/field.sh stop
```

- 연습 모드 `start`(유리벽 보호)와 이 arm의 조합은 시뮬레이션에서 시험하지 않았습니다. `start-real`만 쓰십시오.
- `start-real` 직후 실행 폴더(`~/tb4_demo/runs/current/`)에서 `run_args.json`의 `max_w 0.4`, `scan_w 0.4`와 `autopilot_params.json`의 `"scan_dwell": 0.75`, `"nflb_enabled": true`를 확인합니다.

### 1.3 11/28 설정으로 돌아가기

- **파라미터만 되돌리기 (한 줄):** `TB4_FIELD_ARM=field7 bash ~/tb4_demo/field.sh start-real`
  11/28 7회차 값을 **새 코드 위에서** 씁니다. 생성되는 Nav2·SLAM 설정과 탐색 파라미터는 7회차 기록과 같고, 다른 것은 Nav2 복구 대기 1.0 → 0.4 s 하나입니다. 새 기능은 기본값이 꺼져 있지만 코드는 11/28과 다르므로, 비교 기준(FIELD7)으로는 아래의 코드 복원을 쓰십시오.
- **11/28 코드 그대로 (FIELD7, `8365d91`):**
  ```bash
  rm -rf ~/tb4_demo ~/tb4_demo_ws
  cp -a ~/tb4_demo_field7_20261212 ~/tb4_demo
  cp -a ~/tb4_demo_ws_field7_20261212 ~/tb4_demo_ws
  ```
  (백업이 없으면 `git archive 8365d91 woo_solution | tar -x -C ~/field7_8365d91` 뒤 `bash ~/field7_8365d91/woo_solution/install_laptop.sh --no-apt`.)
  복사한 작업공간의 `--symlink-install` 링크는 원래 경로를 가리키므로 원래 이름으로 되돌려 놓아야 합니다.

## 2. 11/28 대비 바뀐 점

### 2.1 행동 (중요한 순)

1. **경로 계획과 여유 거리:** NavFn → Smac 2D. 로봇 반경 0.175 → 0.245 m, 팽창 반경 0.21 → 0.45 m, 비용 경사 10 → 3.1. 장애물에서 더 떨어져 다니며, 폭 약 0.5 m 미만의 틈은 지나가지 않습니다. 출발 위치 주변이 좁으면 출발이 막힐 수 있습니다.
2. **스캔 회전:** scan_w 0.30 → 0.40 rad/s. 정지 관측 0.75 s, 주행 회전 상한 0.40 rad/s는 같습니다. 0.65 rad(37°) 미만의 방향 차이는 제자리 회전 없이 주행하며 돕니다(11/28: 0.35 rad).
3. **후반 수색(NFLB, `nflb_sweep.py`·`hub_sweep.py`):** 240 s 뒤 또는 마커 2개를 확인한 뒤, 아직 읽지 못한 가구 면을 모두 덮는 정지점 경로를 계획하고 순회합니다. 남은 시간으로 정지점 수를 줄입니다.
4. **지나친 면 다시 보기(`compact_lookback.py`):** 2.5 m 안으로 지나친 작은 가구 면을 제자리 회전이나 최대 1.8 m 우회로 다시 봅니다.
5. **주행 중 관측:** `drive_by_mode adaptive`. 멈춰서 스캔하는 횟수를 줄이고 확인 스캔을 생략합니다. 책상 끝 관측(`furniture_end_looks`)은 끕니다.
6. **상판(LiDAR 위 장애물) 기억:** 감지 높이 하한 0.30 → 0.20 m, 유지 8 → 30 s(로봇 1.5 m 안은 최대 120 s), 제외 반경 0.195 → 0.265 m. NFLB 목표 0.35 m 안에 상판이 새로 보이면 목표를 취소합니다.
7. **마커 확정:** 확정 거리 상한 1.65 m, 1.25 m 안 정밀 보정(최대 7 s), 확정 뒤 접근 취소. 3.5 m 밖 원거리 단독 관측은 확정 전에 보류합니다.
8. **복구:** 새 탈출 루틴(v2/v3, 후진 0.06 m/s, 최대 12 s), 출발 끼임 되짚기, 실패 목표 1.5 m 안 120 s 금지, 진척 판정 15 s.
9. **Nav2 행동트리:** 재시도 2 → 1, 복구 대기 1.0 → 0.35 s(`navigate_no_backup.xml`은 0.4 s), 경로가 유효하면 15 s 동안 재사용합니다. NFLB 전용 도착 판정(0.22 m)이 추가됐습니다.
10. **SLAM 12개 값:** 분산 패널티를 키우고(각 0.1 → 4.0, 거리 0.5 → 2.0) 루프 탐색을 좁혔습니다(8 → 3 m, 체인 6 → 15). **11/28 실기 bag으로 검증하지 않았습니다**(4절).
11. **검출기:** Eagle-Eye(작은 마커 확대 재검출) 켜짐, 노출 시각 보정(`TB4_EXPOSURE_TIMING=correct`), TF 대기 0.15 s. 운영 PC CPU 사용이 늘어납니다.

새 모듈: `arrival_bearings.py`, `arrival_component_runtime.py`, `arrival_guards.py`, `compact_lookback.py`, `exposure_timing.py`, `hub_sweep.py`, `nflb_sweep.py`, `optical_leg.py`, `mac_aruco/eagle_eye_nano.py`. 11/28 코드(`8365d91`) 대비 기존 파일 42개를 고쳤고 새 파일 40개를 더했습니다(둘 다 테스트 포함). 큰 변경은 `demo_autopilot.py`(약 7,500줄), `autopilot.py`, `make_params.py`, `raised_costmap.py`, `aruco_depth.py`, `core.py`, `mac_aruco_depth.py`입니다.

변하지 않은 것: `demo.sh`(기록 2줄 외), `demo_env.bash`, `rear_cable_filter.py`, `backup_safety_lease.py`, `bumper_escape.py`, `base/nav2_isaac.yaml`, `base/slam_real.yaml`, 상판 Nav2 플러그인(`raised_snapshot_layer`), `wireless/` 전체, 카메라 설정, 속도 0.306 m/s, 600 s. 명령 가드와 Nav2 collision monitor는 11/28처럼 없습니다. Create 3의 범퍼·낭떠러지 반사와 비상정지만 남습니다.

### 2.2 Nav2 파라미터 (실제로 쓰는 `nav2_clutter.yaml`, 43개)

| 키 | 11/28 FIELD7 | clean_rp40 |
|---|---|---|
| `planner_server.GridBased.plugin` | NavfnPlanner (`use_astar` true) | SmacPlanner2D (Smac 설정 12개 추가: `cost_travel_multiplier` 3.5, `max_planning_time` 2.0, smoother 등; `use_astar` 삭제) |
| `local/global_costmap.robot_radius` | 0.175 | 0.245 |
| `local/global_costmap.inflation_layer.inflation_radius` | 0.21 | 0.45 |
| `local/global_costmap.inflation_layer.cost_scaling_factor` | 10.0 | 3.1 |
| `FollowPath.inflation_cost_scaling_factor` | 10.0 | 3.1 |
| `FollowPath.cost_scaling_dist` / `cost_scaling_gain` | 0.28 / 0.85 | 0.36 / 0.75 |
| `FollowPath.lookahead_dist` (min / max) | 0.55 (0.42 / 0.80) | 0.44 (0.35 / 0.70) |
| `FollowPath.lookahead_time` | 1.5 | 1.25 |
| `FollowPath.rotate_to_heading_min_angle` | 0.35 | 0.65 |
| `FollowPath.min_approach_linear_velocity` | 0.14 | 0.20 |
| `FollowPath.regulated_linear_scaling_min_speed` | 0.14 | 0.20 |
| `FollowPath.approach_velocity_scaling_dist` | 0.30 | 0.22 |
| `controller_server.failure_tolerance` | 0.5 | 0.45 |
| `progress_checker.movement_time_allowance` | 20.0 | 12.0 |
| `transit_goal_checker.xy_goal_tolerance` | 0.25 | 0.23 |
| `nflb_goal_checker` (xy / yaw) | 없음 | 0.22 / 0.15 |
| `behavior_server.cycle_frequency` | 10 | 20 |
| `behavior_server.max/min_rotational_vel` | 0.30 / 0.15 | 0.40 / 0.22 |
| `behavior_server.rotational_acc_lim` | 1.5 | 2.2 |
| BT `navigate_transit.xml` | 재시도 2, 대기 1.0 s, 매초 재계획 | 재시도 1, 대기 0.35 s, 유효 경로 15 s 재사용 |

`nav2_demo.yaml`의 차이는 이 표에서 NFLB 도착 판정과 transit 도착 허용치를 뺀 37개입니다. 속도 상한(0.306 m/s), 회전 상한 0.40 rad/s, 제어 주기 20 Hz, 비용지도 층 구성(voxel/obstacle, virtual, raised_snapshot), `use_sim_time: false`는 같습니다.

### 2.3 SLAM (`slam_demo.yaml`, 12개)

| 키 | 11/28 | clean_rp40 |
|---|---|---|
| `angle_variance_penalty` / `distance_variance_penalty` | 0.1 / 0.5 | 4.0 / 2.0 |
| `minimum_angle_penalty` / `minimum_distance_penalty` | 0.5 / 0.5 | 0.9 / 0.8 |
| `coarse_angle_resolution` / `coarse_search_angle_offset` | 0.01745 / 0.12 | 0.00873 / 0.06 |
| `fine_search_angle_offset` | 0.00349 | 0.00175 |
| `correlation_search_space_dimension` | 0.5 | 0.3 |
| `loop_search_maximum_distance` | 8.0 | 3.0 |
| `loop_match_minimum_chain_size` | 6 | 15 |
| `loop_match_minimum_response_coarse` / `fine` | 0.35 / 0.45 | 0.50 / 0.65 |

### 2.4 명령 중계·검출기

- `demo_relay.py`: 파라미터는 같습니다. 코드는 후방 거리 값을 `/demo/guard_state`에 추가로 싣기만 하고, 새로 막는 동작은 없습니다.
- 검출기 파라미터: `tf_lookup_timeout_s 0.15` 추가, `eagle_eye`(환경 변수) 켜짐. `rgb_compressed`, `depth_local_relay`, 토픽은 11/28과 같습니다.

## 3. 안전 규칙 (책상·사물함·상판)

알려진 위험: 독립 검토의 CPU SIL(실제 Nav2 → relay 최종 명령 적분)에서, 주행 중에 처음 보인 상판이 목표에서 0.425 m 떨어져 있으면(목표 주변 0.35 m 검사 밖) clean은 취소하지 않고 지나갔고 상판과의 최소 중심 거리가 **0.000 m**였습니다. 목표 바로 옆 상판(0.50 m 폭)은 0.6177 m에서 취소했습니다. 11/28 코드도 경로 위 상판 검사가 없어 같은 경우에 같을 가능성이 높지만 시험하지 않았습니다. 로봇 높이는 약 0.35 m, LiDAR 높이는 0.19 m입니다. 그 사이 높이의 상판·서랍·사물함 아래 공간은 LiDAR에 보이지 않습니다.

- 시작 전: 경기장 책상·사물함의 상판 아래 높이를 잽니다. 0.19–0.40 m 사이의 돌출부를 목록으로 만들고 사진을 남깁니다. 가리개(바닥까지 닿는 상자·판)로 막는다면 두 설정(FIELD7·clean_rp40) 모두 같은 조건으로 막고 기록합니다.
- 감시자 1명이 로봇 1 m 안에서 따라가고, 운영자 1명이 `console`(k/Space)과 대시보드 비상정지를 손에 둡니다.
- 즉시 정지(k 또는 들어 올리기):
  - 로봇 몸체 윗면이 상판·서랍 아래로 0.3 m 안까지 들어가려 할 때
  - 범퍼 접촉 2회째, 또는 같은 자리 재접촉
  - 후진 중 뒤에 사람·물체가 있을 때, 케이블이 당겨질 때
  - 60 s 이상 제자리 맴돌기, 화면에 `robot_offline` 또는 TF 오류
- 정지한 판은 `abort` → `stop`으로 저장하고 "개입"으로 기록합니다. 개입이 있었던 판은 성공으로 세지 않습니다.
- 배터리는 판마다 40 % 이상에서 시작합니다(11/28: 1 %/분 소모, 10 % 안팎에서 Pi 꺼짐).

## 4. 남은 위험과 먼저 확인할 것

- **SLAM 값:** 11/28 bag 재생 실험(w10 §23)에서 각도 해상도 변경을 포함한 A2는 루프 닫힘을 모두 잃었고 오도메트리 쪽으로 1.0–1.6° 치우쳤습니다. clean의 12개 값 묶음은 이 실험에 없었습니다. 첫 판의 지도 겹침·벽 이중화를 확인하고, 가능하면 시험 전에 같은 bag 재생으로 이 묶음을 확인하십시오.
- **회전 0.40 rad/s(S40) 조건(w10 §25):** C1 처음 360° 스캔의 정지 구간이 |ω| < 0.05에서 0.40 s 이상 유지될 것, C2 스캔 회전 중앙값 ≥ 0.37 rad/s, C3 11/28 경기장에서 0.40으로 2판 이상, 0.30에서 확정되던 마커가 모두 확정되고 스캔 중 첫 발견이 사라지지 않을 것. 하나라도 어기면 0.35로 내립니다(이 폴더에는 0.35 arm이 없으므로 따로 만들어야 합니다).
- **운영 PC 부하:** 11/28 실행 기록의 호스트는 `RND-NT-Gram`(`/home/rnd`)이었습니다. Mac의 Parallels VM에서 돌리면 운영 PC가 다릅니다. `vm_telemetry.jsonl`의 CPU와 `/scan` 수신률을 첫 판에서 확인합니다(11/28 7회차 CPU 평균 46 %, 최대 92 %).
- **좁은 통로:** 반경 0.245 m + 팽창 0.45 m 때문에 11/28에 지나간 통로가 막힐 수 있습니다. 출발 위치는 가장 가까운 장애물에서 0.55 m 이상 떨어뜨립니다.
- **시뮬레이션 근거:** FIELD7과 clean_rp40의 같은 월드 짝 비교(7월드 × 2회)는 실기 시험을 먼저 하기로 해서 취소했습니다(결과 없음). 실기 결과가 시뮬레이션과 다르면 실기 결과를 우선합니다.
- `demo/R720ShortLocalNearPublishedGuard-field.sha256`과 `verify_guarded_sensor_field.py`는 11/28 코드의 해시 목록이라 이 폴더에서는 불일치가 나옵니다. 운영 순서에는 쓰이지 않습니다.

## 5. A/B 순서와 기록

- 순서: FIELD7(대조, 11/28 코드) → clean_rp40 → FIELD7 → clean_rp40 → FIELD7 → clean_rp40. 각 3판 이상, 11/28과 같은 출발 자세(바닥 테이프 표시)와 같은 마커 배치로 합니다. 코드 전환은 1.3절의 백업 교체로 합니다.
- 판마다 남길 것: 실행 폴더 전체(`run_args.json`, `autopilot_params.json`, `tb4_env.txt`, `events.jsonl`, `mission.json`, `markers.json`, `map.*`, `launch.log`, `vm_telemetry.jsonl`, `source_sha256.txt`, `bag/`). `--record`는 `start-real`이 이미 켭니다. 별도 메모에 출발 자세, 마커 ID·위치·높이, 개입 시각과 이유, 배터리 시작/끝을 적습니다.
- 판정: 3/3 확정 여부, 시간, 범퍼 접촉 수, 개입 수, 상판 근접(감시자 기록). clean_rp40이 접촉·개입에서 FIELD7보다 나쁘면 시간과 관계없이 채택하지 않습니다.
