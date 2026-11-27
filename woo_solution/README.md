# woo_solution

현재 연습·실전 기본 프로필(`R720ShortLocalNearPublishedGuard`)은 마커 3개, 600초, RGB 1280×720 MJPEG, 정렬 깊이 640×360을 사용한다. 주행은 Create 3 일반 모드에서 직진 상한 0.306 m/s, 주행 회전 상한 0.40 rad/s, 마커 스캔 상한 0.30 rad/s, 코스트맵 팽창 반경 0.21 m(`TB4_INFLATION_RADIUS=0.21`)와 가감속 적응형 RPP 제어·무정지 롤링 경유(`TB4_ADAPTIVE_VELOCITY=1`, `TB4_TRANSIT_XY_TOL=0.25`)를 기본 적용하며, 선택형 연속 주행 프로필(`R720DriveByAdaptive`)도 지원한다. 11월 25일 실기 주행 이후(2026-11-27) 마커 3D 추정(IPPE-Square·Cauchy-IRLS), Geodesic Frontier TSP 탐색, 벡터화 가시성 계산, 웹 대시보드 중단 후 원클릭 재시작 및 관측성을 강화했다. [11월 25일 실기 기록과 검증 범위](field_runs/20261125/README.md)

아래 앞부분의 `최신 SOTA 탐색·인식 개선` 이후부터 나오는 11월 20~22일 표와 SIL 성적은 당시 스냅샷 이력이다. `source_manifest.json`에는 스냅샷의 출처와 해시가 있다.

## 최신 SOTA 탐색·인식 개선 (2026-11-27)

실기 주행·서버·VM SIL 비교를 바탕으로 과도한 감속/폴백을 정리하고, 인식 정확도와 전역 탐색 효율을 개선한 뒤 짝비교 SIL로 검증했다(서버·VM SIL 완료, 실물 로봇 주행 효과는 다음 유선 현장 세션에서 확인 예정).

- **마커 3D 위치·크기 추정 고도화** (`ws_src/osp_tb4/osp_tb4/core.py`, `aruco_depth.py`, `ws_src/autopilot_package/autopilot_package/autopilot.py`):
  - `SOLVEPNP_IPPE_SQUARE`로 평면 법선과 재투영 오차(`ippe_square_pose`)를 계산하고, 비스듬한 관측에서 깊이 중앙값 왜곡을 보정하는 평면 보상 투영(`project_depth(..., surface_normal=...)`)을 적용한다.
  - 다중 관측 융합(`irls_marker_fusion=true`)은 거리·재투영 오차 기반 가중치와 Cauchy-IRLS로 3D 중심·법선·크기를 추정한다(`cauchy_irls_point`, `weighted_unit_normal`, `_size_estimate`). 선택형 서브픽셀 보정은 `TB4_ARUCO_SUBPIX`로 제어한다(기본 `0`).
- **전역 탐색 경로 최적화 및 가시성 고속화** (`demo/tsp_planner.py`, `demo/local_views.py`, `ws_src/osp_tb4/osp_tb4/core.py`, `demo/demo_autopilot.py`):
  - 넓게 이어진 프런티어를 PCA 주축 기준으로 분할(`frontier_split_span=2.5`)한 뒤 CSR 지오데식 거리 + 회전 비용 행렬 기반 Open-Loop TSP(`tsp_exploration=true`, `tsp_frontier_only=false`, `tsp_coverage=true`, `tsp_local_radius=5.0`, `tsp_local_max_streak=3`, K≤10 Held-Karp 정확해 / K>10 2-opt)로 방문 순서를 최적화한다.
  - `VisibilityPlanner.novel_mask()` NumPy 벡터화와 `surfaces()` 캐싱으로 계획 지연을 줄였고, `FollowPathHandoff` 대기 상한도 1.5초로 정리했다.
- **기본 프로필 및 Nav2 스택** (`demo/improved_profile.bash`, `demo/make_params.py`):
  - `R720ShortLocalNearPublishedGuard` 기본값: `--speed 0.306 --max-w 0.40 --scan-w 0.30 --targets 3 --time-limit 600 --view-rules v13`, `TB4_INFLATION_RADIUS=0.21`, `TB4_ADAPTIVE_VELOCITY=1`, `TB4_TRANSIT_XY_TOL=0.25`, `tier1_raised_clearance_m=0.23`, `raised_clearance_max_z=0.45`, `raised_clearance_path_check=true`, `tiered_soft_fallback=true`, `raised_clearance_starve_s=30.0`, `scan_dwell=0.75`, `scan_goal_clearance=0.40`, `goal_prefilter="all"`. 과도한 감속/폴백(`optical_structure_alignment`, `recovery_swept_handoff`)은 제거했다.
  - `TB4_NAV2_STACK` 환경변수로 5종 플래너/제어기 조합(`default`, `smac_rpp`, `theta_rpp`, `smac_rot_rpp`, `smac_mppi`, 기본 `default`)을 선택할 수 있다.

| 짝비교 검증 환경 | 개선 전 (`before`) | 개선 후 (`final_sota`) | 변화 |
|---|---|---|---|
| 서버 14개 월드 (Seed 1, 600s) | 9/14 완주 · 880/1050점 · 388.7 s · 충돌 0 | **12/14 완주 · 985/1050점 · 337.2 s · 충돌 0 · 오확정 0** | 완주 +3 · 점수 +105 · 시간 -51.5 s |
| 서버 4개 월드 (Seed 2, 600s) | 2/4 완주 · 220/300점 · 514.4 s · 충돌 0 | **4/4 완주 · 300/300점 · 474.9 s · 충돌 0 · 오확정 0** | 완주 +2 · 점수 +80 · 시간 -39.5 s |
| 운영 VM 6개 월드 (`world_demo`, `p2`, `p5`, `p5_field`, `p6`, `p7`) | 2/6 완주 · 380/450점 · 464.7 s · 59.9 m · 충돌 1 | **6/6 완주 · 450/450점 · 277.4 s · 44.4 m · 충돌 0 · 오확정 0** | 완주 100% · 시간 -40.3% · 거리 -25.9% |

### 연속 주행 및 가감속 속도 프로파일 개선 (2026-11-27)

`seongmin_solution`의 연속 이동(drive-by)·RPP 비용/곡률 속도 조절·가우시안 재방문 감쇠와 `kwon_solution`의 우회 예산 개념을 분석·차용하되, Nav2 Jazzy `RegulatedPurePursuitController::shouldRotateToGoalHeading`의 안전 조건을 반영해 가속·정속·감속·정지를 다듬었다.

- **가감속 RPP + 무정지 롤링 경유 기본화** (`demo/make_params.py`, `demo/demo.launch.py`, `demo/improved_profile.bash`):
  - `TB4_ADAPTIVE_VELOCITY=1`: RPP 비용·곡률 비례 속도 조절(`use_cost_regulated_linear_velocity_scaling=true`, `cost_scaling_dist=0.28`, `cost_scaling_gain=0.85`, `regulated_linear_scaling_min_radius=0.55`, `regulated_linear_scaling_min_speed=min(0.14, speed*0.50)`, `approach_velocity_scaling_dist=0.30`, `rotate_to_heading_min_angle=0.785`)과 `velocity_smoother` 가감속 상향(`0.65 / -0.95 m/s²`)을 활성화해 코너·근접 구간만 부드럽게 감속하고 직선 순항 비율을 높였다.
  - **Nav2 Jazzy `shouldRotateToGoalHeading` 불변식 수정** (`prepare_transit(..., transit_xy_tolerance)`): Jazzy RPP는 최종 목표가 아니라 carrot 거리(`min_lookahead_dist`)를 `xy_goal_tolerance`와 비교해 `stateful: true`일 때 주행 중 정지-제자리회전으로 래치되는 문제가 있었다. `min_lookahead_dist=0.42 m`(`lookahead_dist=0.55`, `max=0.80`)로 여유를 두고 `TB4_TRANSIT_XY_TOL=0.25`와 `stateful=false`, 안전 검증(`xy_goal_tolerance <= min_lookahead_dist - 0.12`)을 강제해 데드락 없이 롤링 핸드오프를 수행한다.
- **선택형 연속 drive-by·시각 단서 `/speed_limit`·가우시안 방문 기억** (`demo/demo_autopilot.py`, `demo/visit_memory.py`):
  - `drive_by_mode` (`off`/`pure`/`adaptive`): `adaptive`는 일반 탐색(`explore`)과 시야 내 커버리지 구간(`drive_by_scan_min_rays=14`)의 불필요한 정지·회전을 생략하고, 확정 스캔(`drive_by_skip_confirm_scan`)·경유 `weave`를 생략하되 마커 접근·확정 정지(`marker_priority_dwell`/`approach`)와 초기 360° SLAM 스캔(`was_initial`)·안전 정지는 그대로 유지한다.
  - `adaptive_speed_limit`: 미확정 마커 단서/`marker_pull`/`approach` 중에만 `/speed_limit`으로 65% 감속을 걸어 블러 없는 관측 프레임을 확보하고, 순항 시 `0.0`(제한 해제)으로 복귀한다.
  - `VisitMemory(gaussian_radius, confirmed_repel_radius)`: 최근 이동 궤적 가우시안 감쇠 및 확정 마커 주변 가중치 억제를 지원한다.

| 검증 서버·배치 (Seed 1, 720p/360p, 600s) | 구성 | 완주 | 총점 (평균) | 평균 시간 | 평균 속도 (`cruise%` / `decel%`) | 정지 횟수 | 충돌 · 오확정 · 최대오차 |
|---|---|---:|---:|---:|---|---:|---|
| `milab_pro6000_dev` `full14` (14월드) | 기존 `arm0_baseline` | 12/14 | 1010/1050 (`72.14`) | 329.2 s | 0.153 m/s (`43.8%` / `17.2%`) | 17.9회 | 충돌 2 (`world_p6`) · 오확정 0 · 19.5 cm |
| **`milab_pro6000_dev` `full14` (14월드)** | **`R720ShortLocalNearPublishedGuard` (`cand1_smooth_rpp`, 기본값)** | **14/14** | **1050/1050 (`75.00`)** | **317.3 s** | **0.166 m/s (`51.2%` / `8.0%`)** | **16.6회** | **충돌 0 · 오확정 0 · 14.3 cm** |
| `milab_pro6000_dev` `full14` (14월드) | `cand4_driveby_pure` | 12/14 | 1020/1050 (`72.86`) | 325.3 s | 0.204 m/s (`63.4%` / `8.5%`) | 14.8회 | 충돌 0 · 오확정 0 · 19.1 cm |
| `milab_3090_dev` `hard6_v2` (6월드) | `v2_smooth_rpp` (vs baseline 3/6 · 395/450 · 494.2 s) | **6/6** | **450/450 (`75.00`)** | **313.9 s** | 0.167 m/s (`51.0%` / `8.2%`) | 16.0회 | **충돌 0 · 오확정 0 · 19.9 cm** |
| `milab_3090_challenge` `hard8` (64코어 부하, 8월드) | `arm0_baseline` (vs `cand1` 3/8 · 440/600 · 515.1 s) | 4/8 | 460/600 (`57.50`) | 465.0 s | 0.154 m/s (`45.2%` / `14.3%`) | 15.5회 | 충돌 0 · 오확정 0 · 27.8 cm |
| `milab_3090_challenge` `hard8` (64코어 부하, 8월드) | **`R720DriveByAdaptive` (`cand6_adaptive_gauss_nocap`)** | **6/8** | **560/600 (`70.00`)** | **393.5 s** | **0.192 m/s (`59.5%` / `8.5%`)** | **11.2회** | **충돌 0 · 오확정 0 · 39.0 cm** |

- 연속 적응형 드라이브바이 프로필로 전환하려면 `TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720DriveByAdaptive bash ~/tb4_demo/field.sh start`를 사용하며, 기본 프로필에서 가감속 RPP를 끄려면 `TB4_ADAPTIVE_VELOCITY=0`을 지정한다.

| 항목 | 내용 |
|---|---|
| 비교 기준 | team_solution = `tb4_demo_bundle_20261118_1538`, 코드 `28c2771e` |
| 이 폴더의 코드 | 2026-11-20 서버 시험(S1·S2) 스냅샷에 이후 카메라 복구 및 무선 연습 설정을 추가 |
| 주행 설정 | 0.30 m/s · 600 s · 마커 3개 · 카메라 640×360 (2026-11-20 실기 뒤 720p에서 되돌림, `TB4_RGB_RES=720`으로 선택 가능) |
| 연결 | 유선. 노트북을 로봇에 올리고 LAN 케이블로 직결 |
| 확인한 범위 | SIL 서버 시험, 운영 VM 시험, 실기 정지 상태 점검 |
| 다음 실기 | [유선 실기 실행 순서](RUNBOOK_wired.md): Mac + Parallels VM 구성, 순서, 증상별 대응 |

맥북에서 상자의 다른 면을 바라볼 위치를 추정하고 RViz에 표시하는 선택 도구도 있다. 설치된 ROS 2 환경에서 실행하며 지도 좌표·방향·유효 시간을 발행한다. [맥북 관측 위치 도구](macos/view_advisor/README.md) · [제안에 쓰인 센서와 경로 기록](macos/view_capture/README.md)

600초 짝비교를 통과한 R720OpticalAlignment를 별도 트리로 구성할 수 있다. 규정 크기 무접촉 만점은 기준판 10/12회, 후보 11/12회였다. [선택형 감속 프로필과 검증 범위](research_profiles/optical_alignment/README.md)

## team_solution에서 바뀐 것

근거 칸의 분수는 600초 안에 마커 3개를 모두 찾은 주행 수다.

| 변경 | 적용 | 근거 (SIL) |
|---|---|---|
| 주행 속도 0.25 → 0.30 m/s | 기본값 | Create3 안전 한계가 0.306 m/s다. 0.46 m/s는 낭떠러지 안전장치를 꺼야 하고 1회 비교에서 더 느려서(516초 대 288초, 충돌 2회) 뺐다 |
| 제자리 360도 회전 대신 아직 못 본 방향만 돈다. 직선 구간은 새 면이 보이는 쪽으로 굴곡을 준다 (`scan_policy: sector`, `weave`) | 두 모드 공통 | 같은 0.30 m/s 29쌍 비교에서 15/29 → 22/29. 본 시연 조건 18회만 보면 10/18 → 17/18 |
| 책상 끝·사물함 옆면 옆을 지날 때 그 면을 보고 간다 (`furniture_end_looks`) | 두 모드 공통 | 18개 배치 × 3회에서 35/54 → 40/54, 접촉 62 → 47 |
| 카메라 640×360 → 1280×720. RGB는 로봇 카메라에서 MJPEG로 압축해 보내고 깊이는 원본, 6 Hz | 기본값 아님. 실기 주행에서 수신이 밀려 360p로 되돌렸다 (아래 표) | 의자를 치운 시연 당일 배치 78회에서 47/78 → 65/78 |
| 탐색을 두 단계로 나눈다. 먼저 넓게 훑는다. 볼 곳이 떨어지거나 300초가 지나면 가까이에서 다시 본다 (`tiered_seen`, `seen_size_m`·`end_size_m` 0.05, 640×360에서는 0.10, `tier1_raised_clearance_m 0.23`) | `field.sh`로 실행할 때 | 같은 서버 반복 라운드 합계 38/48. 한 단계로만 볼 때는 38/64. 책상에 매달린 마커처럼 규정 밖 배치가 섞인 16개 배치 기준 |
| 유선 점검 도구 `wired-check`, 카메라 프로필 전환(`camera-720`, `camera-360`), 로봇 쪽 파일 설치·해시 확인(`install-robot`), 적외선 투사기 잠금 | 기본값 | 실기 정지 점검으로 확인 (아래 표) |

## 시험 결과 (2026-11-20, 84회)

과제 공지대로 마커가 바닥까지 이어진 벽·박스 수직면에 붙은 배치만 썼다. 가상 로봇에는 현장 조건을 넣었다: 카메라 1280×720·6 Hz·노출 25 ms, 명령 지연 0.12초·유실 5%.

| 조건 | 3개 모두 찾음 | 성공한 주행의 소요 시간 | 접촉 |
|---|---|---|---|
| 표준 방 24회, 마커 19 cm | 23/24 | 중앙값 259초, 90% 지점 435초, 최대 473초 | 3 |
| 5~6.5 cm 마커가 섞인 방 60회 | 40/60 | 중앙값 393.5초, 90% 지점 526초, 최대 594초 | 4 |

| 마커 크기 | 5 cm | 6.5 cm | 10 cm | 15 cm | 19 cm | 25 cm |
|---|---|---|---|---|---|---|
| 찾은 수 | 22/36 | 39/44 | 19/20 | 28/28 | 103/104 | 20/20 |

- 잘못 확정한 ID는 없다.
- 찾은 마커 231개 모두 2.0 m 안까지 접근했다. 중앙값 1.34 m, 최대 1.89 m이고 21개는 1.8~1.9 m에서 멈췄다.
- 지도에 찍은 마커 위치 오차는 중앙값 0.02 m, 최대 0.18 m다.
- 표준 방에서 실패한 1회는 19 cm 마커가 제자리 회전 중에만 화면에 들어와 흐리게 찍힌 경우다.

## 640×360으로 다시 잰 결과 (2026-11-20~21)

위 표는 1280×720으로 잰 값이다. 기본 카메라를 640×360으로 되돌린 뒤 같은 코드로 다시 쟀다. 조건은 과제 규정에 맞는 배치 24개에 마커 크기 15·19·25 cm를 곱한 72개다. 가상 로봇 설정은 위와 같다. 분수는 600초 안에 3개를 모두 찾은 주행 수다.

| 카메라 | `seen_size_m` | 3개 모두 찾음 | 소요 시간 중앙값 | 접촉이 있었던 주행 |
|---|---|---|---|---|
| 640×360 원본 | 0.05 (이전 기본) | 82/144 | 338초 | 87 |
| 640×360 원본 | 0.10 (현재 기본) | 223/288 | 391초 | 38 |
| RGB 1280×720 MJPEG + 깊이 1280×720 | 0.05 | 71/72 | 259초 | 4 |
| RGB 1280×720 MJPEG + 깊이 640×360 (`TB4_RGB_RES=720`) | 0.05 | 424/432 | 257초 | 14 |

- 잘못 확정한 ID는 없다.
- 640×360에서 `seen_size_m 0.05`를 쓰면 가까이 보기 단계에 갈 곳이 생기지 않는다. 5 cm 마커가 22픽셀로 보이는 거리는 1.16 m인데 마커 전체가 화면에 들어오려면 1.71 m 이상 떨어져야 한다. 실기 연습 주행 [20261120_201857](field_runs/20261120_201857/README.md)의 `tiered_stats`도 주행 내내 `close_cells 0`, `candidates_t2 0`이다. `field.sh`는 `TB4_RGB_RES`가 360이면 0.10을 쓴다. 0.10은 2.31 m까지 읽은 것으로 친다. 720p에서 0.05를 쓸 때와 같은 거리다.
- `TB4_RGB_RES=720` 프로필은 깊이를 640×360으로 보낸다. 깊이 원본은 1280×720에서 프레임당 1.84 MB, 640×360에서 0.46 MB다. 720p 주행이 실패했을 때 보낸 깊이는 1.84 MB였다. 이 구성은 로봇에서 아직 돌리지 않았다.
- 실기 연습 주행에서 노트북이 받은 RGB·깊이 쌍은 초당 약 2.8개다(쌍 1227개, 로봇이 켜져 있던 약 432초). 가상 로봇 카메라를 초당 3장으로 낮추면 640×360은 57/72, 깊이만 640×360인 720p 구성은 206/216이다.
- 멀리서 처음 본 마커는 위치가 0.6 m 넘게 어긋나게 기록될 때가 있다. 그 뒤의 관측이 모두 버려져 마커 앞까지 가고도 확정하지 못한 주행이 720p 구성 447회 중 8회 나왔다. 버려진 관측 5개가 연속으로 0.30 m 안에서 일치하면 그 위치로 다시 잡는다(`track_reseed`, 기본 켬). 켠 뒤 231회에서는 같은 실패가 없다.

로봇에서 `TB4_RGB_RES=720`을 처음 쓸 때는 정지 상태에서 아래 순서로 확인한다. 로봇의 `~/tb4_demo_wireless`에는 깊이 1280×720인 예전 프로필이 있다.

```bash
TB4_WIRED=1 bash ~/tb4_demo/demo/wireless/session.bash install-robot     # 바뀐 프로필을 로봇에 복사, 해시 확인
TB4_RGB_RES=720 bash ~/tb4_demo/field.sh cam                              # RGB 1280×720 MJPEG + 깊이 640×360
TB4_WIRED=1 bash ~/tb4_demo/demo/wireless/session.bash wired-check 300    # 5분 수신. 깊이가 프레임당 약 460 kB인지 본다
TB4_RGB_RES=720 bash ~/tb4_demo/field.sh start                            # 통과하면 연습모드. 360p로 되돌리기는 field.sh cam
```

## 도착 정렬과 사물함 회피를 함께 시험하는 720p 설정

`R720FaceRaised`는 탐색 지점에 도착하면 1.9 m 안의 미관측 면 쪽으로 최대 3초간 방향을 맞춘다. 동시에 깊이 영상에서 바닥 위 0.30 m부터 확인한 장애물을 Nav2의 로컬·글로벌 비용 지도에 반영한다. 이 버전의 설치 스크립트는 필요한 `tb4_raised_snapshot` 플러그인도 빌드한다.

같은 출발 위치와 시드로 비교한 기존 8조건에서 비교 기준인 R720은 2회, 이 설정은 6회 무충돌 75점을 기록했다. 이 설정의 6회 완료시간은 133.4~522.8초였고 8회 모두 접촉과 오확정은 0건이었다. 서버에서 RGB 720p·깊이 360p를 3 Hz로 받은 결과다. 실제 유선 주행 성능은 현장에서 확인해야 한다.

15~25 cm 마커를 쓴 규정형 벽·구조물 24조건을 같은 설정과 시드로 두 번 돌렸다. 무충돌 75점은 1차 23/24회, 2차 22/24회로 총 45/48회였다. 성공 시간은 중앙값 272.4초, 최장 560.2초였다. 48회에서 잘못 확정한 ID는 없었고 한 주행에서 접촉이 있었다.

설정을 고른 뒤 5.7~23.3 cm 마커를 새로 배치한 8조건에서는 challenge와 MART 각 서버에서 3회씩 무충돌 75점을 기록했다. challenge에서는 기준 R720이 4회를 통과했다. MART에서는 이 설정이 한 배치에서 같은 기둥에 후진 접촉을 반복했다. 현장에서는 이 프로필을 연습용 선택지로 사용할 수 있다.

위의 720p 카메라 적용과 유선 수신 확인을 마친 뒤 아래 명령으로 연습모드를 준비한다. `start-real`에도 같은 환경변수를 적용할 수 있다. 목표는 3개, 제한은 600초다.

```bash
TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720FaceRaised bash ~/tb4_demo/field.sh start
```

### 상자 옆면을 확인하는 R720Outline 실험 설정

`R720Outline`은 현재 지도에서 상자처럼 보이는 물체의 옆면을 확인할 수 있는 위치를 고른다. 이동 전에는 비용 지도에서 안전 여유를 다시 확인한다. 도착하면 최대 3.5초 동안 정지하고, 서로 다른 시각에 획득한 RGB·깊이 영상 두 쌍으로 해당 면을 관측했는지 검사한다. 임무당 이런 이동을 최대 세 번 수행한다.

600초 시뮬레이션에서 개발 배치의 무충돌 만점은 기존 `R720FaceRaised` 3/8, `R720Outline` 4/8이었다. 새 상자 배치에서는 두 설정 모두 3/8이었다. 15~25cm 마커를 배치한 기존 24조건에서 `R720Outline`이 24회 모두 접근·ID·지도 위치 점수 75점을 받았고, 접촉 2회를 제외한 무충돌 만점은 22/24였다. 별도의 새 12조건에서는 기존 설정이 10/12, 옆면 설정이 9/12였다. 실물 점수와 현장 시간 순위는 미검증이다.

이 실험 설정은 사전 지도 없이 동작하는 `start-real` 전용이다. 스튜디오 유리 보호가 필요한 연습에는 기존 `start` 프로필을 사용한다. 위의 720p 카메라 적용·수신 점검을 마친 뒤 프로필 이름으로 선택할 수 있다.

```bash
TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720Outline bash ~/tb4_demo/field.sh start-real
```

`R720OutlineBounded`는 마커를 확정한 뒤 같은 구조물의 관측 위치가 정확히 두 곳 잡혔을 때, 첫 위치에 성공적으로 도달하면 남은 한 곳을 건너뛴다. 첫 이동이 실패하거나 관측 위치가 세 곳인 경우에는 기존 순서를 따른다. 사물함 접촉 사례 4개와 비교 사례 4개를 다시 주행했을 때 무충돌 만점은 이 설정이 8/8, 같은 시기 `R720Outline`이 6/8이었다. 이 8개 배치는 후보를 개발하는 데 사용했다. 같은 720p·사전 지도 없는 환경에서 `TB4_RESEARCH_PROFILE=R720OutlineBounded`로 선택할 수 있다.

| 600초 내 무충돌 75점 | R720Outline | R720OutlineBounded |
|---|---:|---:|
| 15~25 cm 마커 기존 24조건 | 22/24 | 22/24 |
| 15~25 cm 마커 별도 12조건 재시험 | 9/12 | 10/12 |
| 앞서 사용한 혼합 크기 상자 배치 | 3/8 | 5/8 |
| 후보 선정 후 새로 생성한 혼합 크기 상자 배치 | 2/8 | 4/8 |

마지막 비교에서 기존판 한 주행은 Nav2 제어 주기 경고로 무효였다. 양쪽 모두 유효한 7쌍에서는 기존판 2회, 개선판 3회가 무충돌 만점이었다. 개선판은 8회 전체에서 정답 ID 21/24개를 확정했고 오확정은 없었다. 3회에 접촉이 있었으며 그중 한 주행은 세 마커의 과제 점수 75점을 모두 받았다. 이 프로필은 현장 비교용 선택 설정이다.

같은 혼합 크기 8배치를 후속 비교에 다시 사용했을 때 무충돌 만점은 `R720OutlineBounded` 4회, 관측면 높이·폭을 고려한 후보 3회, 후진 차단 시 Nav2에 복구를 넘긴 후보 3회, 같은 상자의 인접면을 추가 관측한 후보 2회였다. 세 후보 모두 현장 설정에는 반영하지 않았다.

별도 시드 202611227의 새 8배치에서 `R720OutlineBounded`는 139.0초와 511.0초에 두 번 무충돌 75점을 기록했다. 전체 8회에서 접촉과 오확정은 없었다. 벽 마커는 4/4개, 상자 마커는 9/20개를 확정했다. 미확정 상자 마커 11개 중 9개는 주행 중 2 m 안까지 접근했다.

## 설치 (팀원 노트북, Ubuntu 24.04)

필요한 것: Ubuntu 24.04, [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)(`/opt/ros/jazzy`), 로봇과 연결할 LAN 포트(USB LAN 가능), 로봇 `ubuntu` 계정 비밀번호(팀에 문의).

```bash
git clone https://github.com/turtlebot-KookminProject/turtlebot.git
cd turtlebot/woo_solution
ip -br link                                # 유선 NIC 이름 확인 (USB LAN은 보통 enx...로 시작)
bash install_laptop.sh --wired <NIC>       # 예: --wired enx00e04c680001. ROS 패키지가 이미 있으면 --no-apt 추가
```

GitHub 계정이 저장소에 초대되지 않았으면 clone 대신 팀원에게 `woo_solution` 폴더를 받아도 된다. 설치 스크립트가 하는 일:

- ROS 의존 패키지 설치(`--no-apt`면 생략), `~/tb4_demo_ws`에 인식·탐색 패키지 2개 빌드
- `~/tb4_demo/demo`에 실행 파일, `~/tb4_demo/`에 `field.sh`와 `fastdds_wired_peers.xml` 복사
- `--wired <NIC>`: 그 NIC에 유선 프로필 `tb4-wired`(192.168.185.5/24) 생성, DDS 수신 버퍼 4 MiB 설정(sudo 필요)
- `~/.ssh/config`에 로봇 별칭 `tb4`(ubuntu@192.168.185.3)가 없으면 추가

설치 뒤 LAN 케이블을 로봇에 꽂고 한 번만 SSH 키를 등록한다. 이후 [실행](#실행) 순서를 그대로 따른다.

```bash
bash ~/tb4_demo/field.sh net     # 유선 프로필 올리기
ssh-copy-id tb4                  # 로봇 비밀번호 입력 (처음 한 번)
bash ~/tb4_demo/field.sh link    # ping과 SSH가 되면 준비 끝
```

`field.sh`는 `tb4-wired` 프로필에 묶인 NIC를 자동으로 쓴다. 다르게 쓰려면 `TB4_NIC=<NIC>`을 앞에 붙인다. 운영 VM(Parallels)에서는 설치 스크립트를 다시 돌리지 않는다. 그쪽 `~/tb4_demo/demo`는 [RUNBOOK_wired.md](RUNBOOK_wired.md)대로 복사해 갱신한다.

설치 스크립트는 `~/tb4_demo/demo`와 `~/tb4_demo_ws/src`의 두 패키지를 교체한다.

## 설치 (macOS, Apple silicon)

> **상태 (2026-11-21): 로봇 없이 확인한 데까지. 실주행은 아직 Ubuntu 노트북이나 VM으로 한다.** Mac에서 단위 시험은 모두 통과하고 가상 로봇 임무도 끝까지 돈다. 다만 같은 가상 로봇 조건에서 주행 목표가 중간에 실패하는 횟수가 Ubuntu 서버보다 많고(아래 표), 실물 로봇과는 아직 연결해 보지 못했다. 11월 20일에는 Mac을 로봇에 연결했을 때 연결이 끊겼다. [그날 정리](field_runs/2026-11-20_SUMMARY.md) 참고.

VM 없이 Mac에서 바로 돌릴 때. ROS 2 Jazzy는 [RoboStack](https://robostack.github.io/)(conda-forge 빌드)을 pixi로 받는다. 환경 정의는 `macos/pixi.toml`, 버전 고정은 `macos/pixi.lock`이다.

```bash
cd turtlebot/woo_solution
bash install_mac.sh       # pixi가 없으면 Homebrew로 설치. ROS 환경 약 3 GB를 ~/tb4_demo/macos에 받는다
```

`~/tb4_demo/demo`, `~/tb4_demo_ws`, `~/tb4_demo/field.sh`, `~/tb4_demo/sim_mac.sh`를 만든다. 이후 명령은 [실행](#실행)과 같다. Ubuntu와 다른 점:

- **터미널 앱에서 실행한다.** 에이전트나 백그라운드 도구가 띄운 프로세스는 macOS가 낮은 우선순위(QoS utility)로 돌린다. 그 자식 프로세스도 같다. 같은 가상 로봇 임무에서 "제어 주기 20 Hz를 놓쳤다"는 경고가 그렇게 띄웠을 때 1585번, 터미널 앱에서 띄웠을 때 1~9번 나왔다.
- **운영 VM을 먼저 멈춘다.** VM이 같은 USB LAN 어댑터에 브리지로 붙어 있으면 VM도 192.168.185.5를 쓴다. 로봇에게는 한 주소가 두 장치로 보인다. `prlctl suspend "ROS 2 Jazzy Desktop 24.04"` 뒤에 연결한다. `field.sh net`과 `field.sh link`가 이 상태를 경고로 알려 준다. 어댑터를 VM에 USB로 넘긴 구성이면 Mac에서는 어댑터가 보이지 않는다.
- 유선 주소는 직접 설정한다(Mac 네트워크 설정이라 스크립트가 바꾸지 않는다). `field.sh net`이 현재 상태와 명령을 보여 준다.

  ```bash
  sudo networksetup -setmanual "USB 10/100/1G/2.5G LAN" 192.168.185.5 255.255.255.0
  ```
  어댑터 이름이 다르면 `TB4_MAC_SERVICE="<서비스 이름>"`을 앞에 붙인다(`networksetup -listallnetworkservices`로 확인). DHCP로 돌리기는 `field.sh net-off`가 알려 준다.
- **Fast DDS 설정이 다르다.** 공유 메모리 전송이 macOS에서 실패해서 UDP만 쓴다. 설정 파일은 유선용 `macos/fastdds_wired.xml`과 Mac 안에서만 돌릴 때 쓰는 `macos/fastdds_localhost.xml`이다. `field.sh`와 `demo_env.bash`가 고른다. 가상 로봇 카메라(640×360 원본, 한 쌍 691 kB + 461 kB, 초당 6쌍)를 같은 Mac에서 받아 보고 정한 값이다.

  | 설정 | 받은 RGB | 받은 깊이 |
  |---|---|---|
  | 수신 버퍼 기본값(786,896바이트), 주소 1개 | 초당 2.0장, 최대 4.4초 끊김 | 초당 2.0장 |
  | 송신 1 MiB·수신 4 MiB, 주소 1개 (현재 설정) | 초당 5.7장 | 초당 5.7장 |
  | 송신 1 MiB·수신 4 MiB, 주소 2개 이상(제한 없음, 또는 127.0.0.1 + 유선 주소) | 15초에 0~2장 | 초당 4.7~4.9장 |

  그래서 유선 설정은 192.168.185.5 하나에만 묶는다. 노트북 안의 프로그램끼리도 이 주소로 통신하므로 케이블을 꽂고 주소를 잡은 뒤에 시작한다. 주소가 없으면 `field.sh`가 ROS를 쓰는 명령을 시작하지 않고 알려 준다. 이 설정으로 로봇 토픽이 보이지 않으면 `TB4_FASTDDS_PROFILE=~/tb4_demo/fastdds_wired_peers.xml`을 앞에 붙여 Ubuntu용 설정과 비교한다.
- 유선 수신 점검(`session.bash wired-check`)이 Mac에서도 돈다. 점검 항목은 설정 파일의 수신 버퍼, DDS 환경, 유선 주소가 한 인터페이스에만 있는지, 링크 상태, 같은 어댑터에 브리지된 실행 중 VM이다.
- `setsid`가 macOS에 없어서 `demo/macos_bin/setsid`(같은 동작)를 쓴다. `demo_env.bash`가 macOS면 pixi 환경과 이 경로를 자동으로 잡는다.
- conda의 setuptools에서 `colcon --symlink-install`이 실패해서 macOS는 일반 빌드다. `ws_src`를 고치면 `install_mac.sh`를 다시 돌린다.
- pixi의 pytest는 ROS `launch_testing` 플러그인과 맞지 않는다. 시험은 파일별로 `python test_x.py`로 돌린다. team_solution을 설치해 둔 노트북이면 그 설치가 이 버전으로 바뀐다.

Mac에서 확인한 것(2026-11-21, 로봇 없음):

| 확인 | 결과 |
|---|---|
| 단위 시험 (파일별 실행) | 39개 파일 모두 통과 |
| 가상 로봇 임무, `field.sh start-real`과 같은 설정, 640×360 (`pd_p1_A_v1`) | 351.8초에 3개 모두 찾음. 접촉 0, 잘못된 ID 0, 지도·`markers.csv`·rosbag 저장 |
| 같은 임무에서 중간에 실패한 주행 목표 | Mac에서 4번 돌려 4개(끝까지 돈 실행, 목표 23개 중), 3개(172초까지), 9개(250초까지), 3개(106초까지). 뒤의 세 번은 도중에 멈춘 실행이다. 같은 조건의 Ubuntu 서버 3회 실행은 0개 |
| 실패 원인 | 경로 계획 요청의 응답이 제때 오지 않거나(`Timed out while waiting for action server to acknowledge goal request`) 진행 방향에 장애물이 있다고 판단해 멈춘 경우다. 응답 대기를 20 ms에서 200 ms로 늘려도 줄지 않았다. 원인은 찾지 못했다 |
| 실물 로봇 연결 | 안 함 |

가상 로봇으로 탐색을 보려면 터미널 앱에서:

```bash
bash ~/tb4_demo/sim_mac.sh start-real    # field.sh start-real과 같은 탐색 설정, 카메라 640×360. 대시보드 http://127.0.0.1:8771/
bash ~/tb4_demo/sim_mac.sh go
bash ~/tb4_demo/sim_mac.sh stop
```

`start`는 탐색 설정을 넣지 않은 기본 동작이다. `TB4_RGB_RES=720`을 앞에 붙이면 RGB 1280×720 MJPEG + 깊이 640×360으로 돈다.

Mac을 로봇에 연결할 때의 순서(아직 로봇에서 확인하지 않음):

```bash
prlctl suspend "ROS 2 Jazzy Desktop 24.04"       # 운영 VM이 같은 어댑터를 쓰고 있을 때
sudo networksetup -setmanual "USB 10/100/1G/2.5G LAN" 192.168.185.5 255.255.255.0
bash ~/tb4_demo/field.sh net                      # 주소, 링크, VM 경고
bash ~/tb4_demo/field.sh link                     # ping, SSH
bash ~/tb4_demo/field.sh topics                   # 로봇 토픽이 보이는지
bash ~/tb4_demo/field.sh cam                      # 로봇 카메라 프로필 (정지 상태)
TB4_WIRED=1 bash ~/tb4_demo/demo/wireless/session.bash wired-check 300 --raw-360   # 5분 수신 점검. 720 프로필이면 --raw-360을 뺀다
bash ~/tb4_demo/field.sh start-real               # 여기부터는 [실행](#실행)과 같다
```

끝나면 `sudo networksetup -setdhcp "USB 10/100/1G/2.5G LAN"`으로 되돌리고 VM은 `prlctl resume`으로 깨운다.

2026-11-20에 이 폴더만으로 새 계정(Ubuntu 24.04 + ROS 2 Jazzy)에 설치해서 확인했다.

| 확인 | 결과 |
|---|---|
| `install_laptop.sh --no-apt` | 패키지 2개 빌드. 모듈이 설치된 작업 공간에서 불러와진다 |
| 단위 시험 | 35개 파일 모두 통과 |
| `start-real`(당시 `start-demo`) 설정으로 가상 로봇 임무 1회 | 212초에 3개 모두 찾음. 접촉 0, 잘못된 ID 0, 지도와 `markers.csv` 저장 |

`demo/sil/test_collision.py`는 가상 로봇을 띄워 놓고 `/cmd_vel`로 0.46 m/s 전진 명령을 보내는 시험이라 위 확인에서 뺐다. 로봇이 연결된 노트북에서는 실행하지 않는다.

## 실행

노트북 Ubuntu 터미널에서 순서대로 실행한다. 로봇을 움직이는 명령은 `undock`과 `go`뿐이다. 현장 준비 사항과 문제 대응은 [RUNBOOK_wired.md](RUNBOOK_wired.md)에 있다.

```bash
bash ~/tb4_demo/field.sh net          # 유선 프로필 올리기
bash ~/tb4_demo/field.sh link         # ping, SSH
bash ~/tb4_demo/field.sh topics       # 로봇 토픽과 노드가 보이는지
bash ~/tb4_demo/field.sh cam          # 로봇 카메라를 360p 원본 RGB-D로 (정지 상태에서). 720p는 TB4_RGB_RES=720
bash ~/tb4_demo/field.sh undock       # 도크에서 내려오기 (도크 위에서는 LiDAR가 멈춘다)
bash ~/tb4_demo/field.sh start-real   # 실기모드. 정리 → 출발 전 점검(참고용) → 대시보드 → READY까지 대기. 연습모드는 start
bash ~/tb4_demo/field.sh console      # 다른 터미널에서. k 또는 Space 비상정지, r 해제
bash ~/tb4_demo/field.sh go           # 출발. 600초 시계 시작
bash ~/tb4_demo/field.sh abort        # 일찍 끝내고 지도·마커 저장
bash ~/tb4_demo/field.sh stop
```

| 명령 | 설정 |
|---|---|
| `start-real` | 실기모드. 유리 보호 없음, 부분 회전 + 굴곡 주행 + 두 단계 탐색 |
| `start` | 연습모드. 위와 같은 탐색 설정에 거울·유리 보호만 추가(11월 6일 스튜디오 지도에 맞춤) |

모드는 이 둘뿐이다. `start-demo`는 2026-11-20에 없앴다(`start-real`과 같은 설정).

- 기본 유선 프로필(`R720ShortLocalNearPublishedGuard`)은 부분 회전(`sector`), 굴곡 주행(`weave`), 책상 끝 관측(`furniture_end_looks`), 두 단계 탐색(`tiered_seen`), Geodesic Frontier TSP(`tsp_exploration`, `tsp_frontier_only`), Cauchy-IRLS 마커 융합(`irls_marker_fusion`), `--speed 0.306 --max-w 0.40 --scan-w 0.30 --targets 3 --time-limit 600 --view-rules v13`, `scan_dwell=0.75`, `scan_goal_clearance=0.40`, costmap 팽창 반경 `0.21 m`(`TB4_INFLATION_RADIUS=0.21`)를 사용한다. costmap 로봇 반경은 0.175 m다(TurtleBot4 기본값, Create3 실제 0.171 m). `0.21 m` 팽창은 사물함·의자 모서리 접촉을 피하면서 기동성을 유지하기 위한 기본값이며, 비가드/직접 `demo.sh start` 경로에서는 기본 0.175 m를 사용한다. `TB4_INFLATION_RADIUS`와 `--robot-radius`, `TB4_NAV2_STACK`(`default`, `smac_rpp`, `theta_rpp`, `smac_rot_rpp`, `smac_mppi`)으로 바꾼다.
- `session.bash mission`은 `mission-improved`, `mission-dev`는 `mission-improved-dev`의 별칭이다. 하위 명령인 `demo.sh start`를 직접 쓰면 공통 탐색 프로필(`improved_profile.bash`)은 자동 적용되지 않는다.
- 출발 전 점검은 결과만 보여 준다. NOT READY여도 시작한다(2026-11-20부터). 5분 정지 수신 점검(`check`)은 실행 순서와 `field.sh`에서 뺐다.
- 안전 값으로 주행을 막는 장치는 없다. 명령 검사기(`demo_guard.py`)와 Nav2 collision monitor를 지웠고, Nav2 명령은 `demo_relay.py`를 거쳐 그대로 `/cmd_vel`로 간다. 남은 정지 수단은 운영자 비상정지(`console`의 k/Space, 대시보드 버튼, `estop`)와 Create3 자체의 범퍼·낭떠러지 반응이다.
- `start`, `start-real`은 대시보드(http://127.0.0.1:8770/)를 사용자 유닛 `tb4-field-dashboard`로 띄운다. `stop`이 함께 끈다(`TB4_KEEP_DASH=1`이면 대시보드 유지). 따로는 `field.sh dash`/`dash-stop`.

### 웹 대시보드 (`http://127.0.0.1:8770/`)

- **제어 버튼 및 중단 후 원클릭 재시작**:
  - `시작` (`주행 종료` 상태에서는 `새 주행 시작`): 대기 중에는 `/mission/start`를 호출해 주행을 시작하고, `중단·저장`이나 시간 만료로 종료(`finished` 또는 스택 정지 상태)된 뒤 다시 누르면 `TB4_KEEP_DASH=1`로 기존 스택을 정리한 뒤 동일 모드(`start` / `start-real`)로 새 주행을 시작한다(`tb4-field-restart` 유닛). 재시작 중에도 대시보드가 닫히지 않으며, `restart_*.log`의 단계(`원점 리셋 중` → `SLAM · Nav2 준비 대기 중` → `출발 신호 전송 중`)와 최근 로그를 상단 배너로 실시간 표시한다. (`TB4_DASH_RESTART=0`으로 비활성화 가능; 도크 위라면 먼저 `field.sh undock` 필요.)
  - **세션·토큰 자동 갱신**: 새 주행 준비가 끝나 대시보드 프로세스가 재시작되면 `X-Dashboard-Server-Id` 불일치(또는 403 토큰 만료)를 감지해 브라우저 페이지를 자동으로 새로고침하므로 수동 새로고침 없이 새 CSRF 토큰과 ROS 연결을 이어받는다.
  - `비상정지` / `정지 해제`: `/demo/estop`을 1클릭으로 즉시 발행·해제한다(`비상정지`는 요청 중에도 잠기지 않음).
  - `중단·저장`: `/mission/abort`를 호출해 현재 지도와 마커를 저장하고 주행을 마친다.
- **관측성 · 지도 시각화**:
  - **주행 지도**: 전역·지역 비용지도, LiDAR, 계획 경로·궤적, 탐색점·가상벽·금지구역 레이어를 개별 토글할 수 있으며, 마커 ID 배지와 로봇 헤딩을 고대비로 표시한다.
  - **SOTA 프로필 · 탐색 요약 & 이벤트**: 현재 프로필/Nav2 스택, T1/T2 단계·후보 수, TSP 호출 수·누적 절감 시간·계산 시간(ms), 복구/범퍼/스캔 재배치 횟수, `events.jsonl` 기반 실시간 주요 이벤트 타임라인, 한국어 인식 통계(`RGB-D 쌍`, `검출 후보`, `유효 관측`, `TF 실패`)를 제공한다.
- `start`, `start-real`은 먼저 `clean`을 돌린다. VM에 남은 ROS CLI 호출·점검 도구·RViz(`demo/cleanup.bash`)와 로봇의 조이스틱·`diagnostics_updater`·ros2 daemon(`robot_demo.bash trim`)을 멈춘다. `clean --dry-run`은 목록만 보이고 `TB4_NO_CLEANUP=1`은 건너뛴다. 로봇의 `diagnostic_aggregator`는 종료되면 bringup 전체가 꺼지므로 대상이 아니다.
- READY는 지도와 Nav2가 준비됐다는 뜻이다. 유리 보호 모드(`start`)도 정합을 기다리지 않고 바로 출발한다. 탐색 중 11월 6일 지도와 정합이 기준(일치율 0.70, 0.08 m, 400칸, 모호도 1.10)을 넘으면 그때부터 유리·거울을 벽으로 넣고, 끝까지 넘지 못하면 유리벽 없이 주행한다. 대시보드·`/demo/guard_state`의 `glass_wall`로 적용 여부를 본다. 정지 상태에서 정합이 되지 않으면 계속 대기한다.
- `net`, `link`는 `tb4-wired` 프로필의 NIC를 쓴다(없으면 운영 VM의 `enp0s5`, `TB4_NIC`로 지정 가능). `net-off`는 Parallels의 `netplan-<NIC>`가 있으면 그쪽으로, 없으면 `tb4-wired`만 내린다. `link`, `cam`, `clean`은 SSH 별칭 `tb4`를 쓰며 `install_laptop.sh`가 없을 때 만든다. SSH 키는 Git에 없으니 `ssh-copy-id tb4`로 등록한다.

### 케이블을 로봇 부팅 뒤에 꽂았을 때

ping과 SSH는 되는데 노트북에서 로봇 노드가 4개만 보이고 `/scan`과 카메라가 없다. 로봇 프로그램이 켜질 때 없던 유선 주소를 통신 주소로 알리지 않아서다. 케이블을 꽂은 채 로봇을 재부팅하면 풀린다. 재부팅하지 않으려면 다음 둘을 쓴다.

1. `fastdds_wired_peers.xml`: 로봇 유선 주소의 탐색 포트 40개를 직접 지정한다. `field.sh`가 자동으로 쓴다.
2. 노트북 유선 프로필에 경로 추가: `sudo nmcli con mod tb4-wired +ipv4.routes "192.168.186.3/32 192.168.185.3"`

이 방법으로 로봇 노드 13개가 보이는 것까지 확인했다. 720p 수신 점검은 이 경로로 아직 돌리지 않았다.

## 무선 스튜디오 연습

`demo/wireless/session.bash mission-improved`와 `mission-improved-dev`는 위 공통 프로필을 사용한다. `mission-improved-dev`에만 유리 보호가 추가된다. 두 코스트맵은 inflation 0.175 m, 로봇 반경 0.175 m, cost_scaling_factor 10.0이다. 이 조합은 아직 실기 검증되지 않았다. `session.bash up` 및 카메라 720p 준비가 선행되어야 하며, 실행 시 RGB-D를 15초 점검해 실패하면 임무를 준비하지 않는다. 준비만 하며 시작은 별도의 `go` 명령이다. 카메라 컨테이너 중복과 장애 처리에 관한 내용은 [카메라 점검 안내](demo/wireless/README_camera720.md#카메라-장애와-무선-준비)를 참고한다.

## 실기에서 확인한 것과 못 한 것

| 항목 | 상태 |
|---|---|
| 720p 유선 수신 (정지, 2026-11-19) | 통과. 300초 동안 RGB·깊이 1800/1800쌍, 6.0 Hz. 노트북 수신 버퍼 4 MiB가 필요하고 `install_laptop.sh --wired`가 설정한다 |
| 적외선 점 투사기 | 기본 0 mA. Pi USB 단독 전원에서는 200·800 mA 모두 과전류와 LiDAR 끊김을 관측했다. [외부 전원 연결 후 정지 시험](demo/wireless/README_camera720.md#usb-c-보조-전원과-ir-정지-시험) |
| 운영 VM 배포 (2026-11-20) | 이 폴더와 같은 코드. 로봇 쪽 파일 11개도 일치 |
| 720p로 자율주행 (유선, 2026-11-20) | 실패. READY 뒤 `go`에서 로봇 부하가 5.1까지 올랐다. 노트북에 들어오는 `/scan`이 7.7 Hz에서 0.48 Hz로 떨어졌고 RGB는 2.3 Hz, 깊이는 끊겼다. collision monitor가 1~3.6초 늦은 스캔을 버리고 정지를 걸어 로봇이 출발하지 못했다. 이 결과로 기본값을 360p로 되돌렸다 |
| 360p로 자율주행 | 아직 안 함. 2026-11-20 재시도는 배터리 15~24%(점검 기준 30%)와 정리 기능이 aggregator를 멈춰 bringup이 꺼진 문제로 진행하지 못했다. 후자는 수정했다 |
| 부팅 뒤 케이블 연결 경로의 720p 수신 | 미확인 |
| 연습 설정(`start`)의 유리 보호 | 이전 부분 회전 시험 1회에서 정합이 되지 않아 거울 벽에 2번 닿았다. 현재는 가상벽이 스캔에 적용되지 않으면 주행을 차단한다. 이 새 조합의 탐색 완주와 실기 안전성은 검증되지 않았다 |
| RGB 1280×720 + 깊이 640×360 (`TB4_RGB_RES=720`, 2026-11-21 변경) | 미확인. 가상 로봇 결과만 있다. 로봇 부하와 수신률은 [위 순서](#640360으로-다시-잰-결과-2026-11-2021)로 정지 상태에서 먼저 본다 |
| 1080p | 노트북 수신을 확인하지 못해 쓰지 않는다 |
| 마커 접근 거리 | SIL에서 찾은 마커의 9%가 1.8~1.9 m에서 멈춘다. 채점 기준은 2 m 이내다 |

## 구현했지만 기본으로 쓰지 않는 것

시험에서 성공 횟수가 늘지 않아 꺼 둔 옵션이다. 코드는 들어 있다.

| 옵션 | 시험 결과 (끔 대 켬) | 켜는 법 |
|---|---|---|
| 외곽 우선 순회 | 43/54 대 36/54, 39/54 | `--explore-strategy perimeter` |
| 마커 면 정면 관측 | 13/18 대 7/18 | `face_views` |
| 사각지대 빠른 탈출 | 8/10 대 7/10 | `fast_escape` |
| 도착 후 못 본 면 쪽으로 돌기 | 9/16 대 9/16 | `arrival_face_yaw` |
| 책상 끝 묶음 순회 | 3/8 대 3/8, 4/8 | `end_batch` |
| 회전 속도 1.0 rad/s | 21/32 대 19/32 | `--max-w 1.0 --scan-w 1.0` |
| 흐린 화면 기준 강화 | 20/30 대 18/30 | `blur_angular 0.15` |
| 가까이 보기 단계를 200초에 시작 | 22/30 대 20/30 | `tiered_switch_s 200` |
| 휴대폰 화면 마커 기준 | 과제 조건이 아니라 중단 | `phone_gate`, `size_agnostic` |

파라미터는 `TB4_AUTOPILOT_PARAMS='{"face_views": true}'`처럼 JSON으로 넘긴다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `demo/` | 실행, 안전 검사기, 유·무선 연결, 가상 로봇(`sil/`) 코드 |
| `ws_src/` | ROS 패키지 `osp_tb4`, `autopilot_package` |
| `install_laptop.sh` | 노트북 설치 스크립트 |
| `field.sh`, `fastdds_wired_peers.xml` | 현장 실행 도우미, 유선 탐색 설정 |
| `install_mac.sh`, `sim_mac.sh`, `macos/` | macOS 설치, Mac 안에서 도는 가상 로봇 실행 도우미, pixi 환경과 Fast DDS 설정 |
| `README_ko.md` | 상세 실행 문서. 11월 19일 기준이라 기본 속도(0.25 m/s) 같은 일부 수치가 옛 값이고 두 단계 탐색 설명이 없다. 다르면 이 README가 맞다 |
| `source_manifest.json` | 파일별 SHA-256과 출처 |
