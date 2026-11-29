# 2026년 11월 28일 TurtleBot 4 실전모드 실기 로그 아카이브

실전모드(`dev_glass_guard=false`, 제한시간 `600s`, 목표 마커 `3개`)로 수행한 7회 연속 실기 주행 로그와 시뮬레이션 환경 재현용 설정 스냅샷입니다. 7회 중 4회([10:24](20261128_102440/mission.json), [11:35](20261128_113512/mission.json), [12:05](20261128_120555/mission.json), [13:59](20261128_135916/mission.json))가 `3/3` 마커를 확정했고, 최종 7차 주행([20261128_135916](20261128_135916/mission.json))이 **`233.02초`**(`ID 2, 7, 42` 확정, 주행 궤적 `29.26 m`, 복구·금지구역 0건)로 통과했습니다.

---

## 1. 회차별 실측 요약 (총 7회, KST)

| 회차 | 소요 시간 | 종료 사유 | 확정 마커 (최근접 거리) | 궤적 | 검출기 (RGB-D 쌍) | TF 실패 | 아카이브 |
| --- | ---: | --- | --- | ---: | --- | ---: | --- |
| [20261128_102440](20261128_102440/mission.json) | `586.62 s` | `all_targets_found` | `2(1.73m), 7(1.35m), 42(1.27m)` | `65.44 m` | `mac_aruco_nano` (`13,806`) | `23` | [설정](20261128_102440/run_args.json) · [로그](20261128_102440/events.jsonl) |
| [20261128_105738](20261128_105738/mission.json) | `600.21 s` | `timeout` | 없음 (미확정 `42(4.47m)`) | `72.22 m` | `mac_aruco_nano` (`14,602`) | `55` | [설정](20261128_105738/run_args.json) · [로그](20261128_105738/events.jsonl) |
| [20261128_113512](20261128_113512/mission.json) | `387.04 s` | `all_targets_found` | `7(1.09m), 23(1.39m), 42(0.99m)` | `50.88 m` | `mac_aruco_nano` (`11,615`) | `26` | [설정](20261128_113512/run_args.json) · [로그](20261128_113512/events.jsonl) |
| [20261128_115015](20261128_115015/mission.json) | `600.03 s` | `timeout` | `7(0.68m), 42(1.31m)` | `70.87 m` | `mac_aruco_nano` (`13,154`) | `3` | [설정](20261128_115015/run_args.json) · [로그](20261128_115015/events.jsonl) |
| [20261128_120555](20261128_120555/mission.json) | `542.84 s` | `all_targets_found` | `23(0.95m), 32(1.03m), 42(1.36m)` | `67.00 m` | `mac_aruco_nano` (`12,675`) | `11` | [설정](20261128_120555/run_args.json) · [로그](20261128_120555/events.jsonl) |
| [20261128_125514](20261128_125514/mission.json) | `600.56 s` | `timeout` | `2(0.67m), 7(0.84m)` | `70.68 m` | `local_aruco_nano` (`39,023`) | `19` | [설정](20261128_125514/run_args.json) · [로그](20261128_125514/events.jsonl) |
| **[20261128_135916](20261128_135916/mission.json)** | **`233.02 s`** | **`all_targets_found`** | **`2(1.90m), 7(0.96m), 42(1.15m)`** | **`29.26 m`** | **`local_aruco_nano` (`7,116`)** | **`78`** | [설정](20261128_135916/run_args.json) · [로그](20261128_135916/events.jsonl) |

> 참고: 6·7차 주행부터는 외부 Mac 의존 없이 로컬 C++ 라이브러리(`local_aruco_nano`)로 전환되었습니다(7차 `nano_requests_ok=6,800`, `nano_request_errors=0`, `opencv_fallback_calls=0`, 최대 왕복 지연 `68.23 ms`).

---

## 2. 시뮬레이션 환경 재현 기준 (7차 `20261128_135916` 실측)

시뮬레이션 설정·월드·Nav2·SLAM 파라미터를 실기 조건에 맞춰 동기화할 때 참고하는 기준 값입니다.

### 2-1. 공간·지도·마커 배치
- **SLAM 지도**: `453 × 247 px` ([map.pgm](20261128_135916/map.pgm)), `resolution=0.05 m/px`, `origin=[-3.2106, -5.6425, 0.0]`, `occupied_thresh=0.65`, `free_thresh=0.25` ([map.yaml](20261128_135916/map.yaml), [시각화 지도](20261128_135916/map_with_markers.png))
- **확정 마커 3D 좌표 (`map` 프레임, [markers.json](20261128_135916/markers.json))**:
  - `ID 2`: `(8.012, 0.441, 0.118)` · 최근접 `1.90 m` · `25` 관측 (`6.65 s`) · [검출 이미지](20261128_135916/detection_2.png)
  - `ID 7`: `(9.435, 2.325, 0.197)` · 최근접 `0.96 m` · `60` 관측 (`18.00 s`) · [검출 이미지](20261128_135916/detection_7.png)
  - `ID 42`: `(0.655, -4.986, 0.176)` · 최근접 `1.15 m` · `53` 관측 (`4.25 s`) · [검출 이미지](20261128_135916/detection_42.png)

### 2-2. 주행·제어·코스트맵·SLAM 파라미터
- **실행 프로필** ([run_args.json](20261128_135916/run_args.json)): `R720ShortLocalNearPublishedGuard`, `targets=3`, `time_limit=600`, `speed=0.306 m/s`, `max_w=0.40 rad/s`, `scan_w=0.30 rad/s`, `marker_size_min=0.15`, `marker_size_max=0.25`, `outline_inspection=true`, `tsp_exploration=true`, `irls_marker_fusion=true`, `scan_dwell=0.75 s`
- **Nav2 제어·코스트맵** ([nav2_demo.yaml](20261128_135916/nav2_demo.yaml)):
  - RPP 제어기: `controller_frequency=20.0 Hz`, `desired_linear_vel=0.306`, `lookahead_dist=0.55` (`0.42~0.80`), `rotate_to_heading_angular_vel=0.40`, `xy_goal_tolerance=0.12`, `yaw_goal_tolerance=0.15`, `robot_radius=0.175`, `inflation_radius=0.21` (`cost_scaling_factor=10.0`), `use_sim_time=false`
  - `local_costmap` (`odom`, `3m × 3m`, `5.0 Hz`): `voxel_layer` (`raytrace_max_range=6.5`, `obstacle_max_range=3.5`, `inf_is_valid=true`), `virtual_layer`, `raised_snapshot`
  - `global_costmap` (`map`, `1.0 Hz`): `obstacle_layer` (`raytrace_max_range=6.5`, `obstacle_max_range=3.0`, `inf_is_valid=true`, `footprint_clearing_enabled=true`), `virtual_layer`, `raised_snapshot`
- **SLAM Toolbox** ([slam_demo.yaml](20261128_135916/slam_demo.yaml)): `mode=mapping`, `resolution=0.05`, `scan_topic=/demo/scan_filtered`, `max_laser_range=12.0`, `minimum_travel_distance=0.35`, `minimum_travel_heading=0.25`, `transform_timeout=1.5`, `map_update_interval=1.0`

### 2-3. 실기 센서 토픽·주기 및 호스트 부하 ([bag/metadata.yaml](20261128_135916/bag/metadata.yaml) · [vm_telemetry.jsonl](20261128_135916/vm_telemetry.jsonl))
- **카메라·인식** ([perception_metrics.json](20261128_135916/perception_metrics.json)): RGB `1280×720` JPEG (`oakd/rgb/camera_info` `19.64 Hz`), 정렬 Depth `640×360` (`paired=7,116`), 유효 관측 `154` / 후보 `541` (`DICT_ARUCO_ORIGINAL`)
- **Bag 기록 토픽 (`367.19 s`, `88,518` msgs)**: `/scan` `7.81 Hz`, `/demo/scan_filtered` `7.66 Hz`, `/odom` `19.33 Hz`, `/imu` `31.51 Hz`, `/wheel_status` `30.25 Hz`, `/tf` `78.18 Hz`, `/map` `0.97 Hz`, `/cmd_vel` `11.83 Hz`
- **호스트 시스템 부하 (`181` 샘플)**: CPU 평균 `46.0%` (최대 `92.1%`), `load1` 평균 `5.43` (최대 `7.71`), 최소 가용 RAM `8,313 MB`

---

## 3. 아카이브 구성 및 제외 기준

- **포함 항목**: 7개 전 회차의 설정·지도·마커·로그(`run_args.json`, `nav2_*.yaml`, `slam_demo.yaml`, `map.pgm`, `map.yaml`, `map_with_markers.png`, `markers.*`, `events.jsonl`, `mission.json`, `trail.json`, `perception_metrics.json`, `planner_metrics.json`, `observation_samples.jsonl`, `vm_telemetry.jsonl`, `launch.log`, `bag/metadata.yaml`), 7차 주행 `detection_*.png` 3장, 대용량 bag 해시 인덱스 [bags.json](bags.json)
- **제외 항목 (원본 대용량 바이너리)**: `bag/*.mcap`(총 `1.85 GB`, SHA-256 해시는 [bags.json](bags.json)에 보관), `*.npy`, `candidate_rejected_*.png`, `motion_rgb_*.png`, 1~6차 `detection_*.png`, `pi_motion_trace.jsonl`, `create3_messages_*.log.gz`, 0바이트 `hang_traceback.txt`
