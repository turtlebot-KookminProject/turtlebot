# 2026-11-27 실물 주행 로그 (`ryeol_solution` 첫 실기 검증)

- **실행 ID**: `20261127_155852`
- **테스트 대상**: `ryeol_solution` (`first_pass_observation` 기본 활성화, 커밋 `a8a4ff0` 기준)
- **실행 모드**: 연습모드 (`field.sh start`: `--dev-glass-guard`, `room_scope=glass`, `scan_wall=true`)
- **프로파일 / 주요 파라미터**:
  - `speed=0.30` m/s, `max_w=0.7` rad/s, `scan_w=0.4` rad/s, `targets=3`, `time_limit=600` s, `view_rules=v13`
  - `camera=rgbjpeg` (RGB 1280×720 JPEG + 정렬 Depth 640×360, `IR 0 mA`)
  - 유선 FastDDS 프로파일: 이 호스트의 다중 NIC 환경(`enxd8ec5ebca551`, `192.168.185.5`)에서 `ryeol_solution` 기본 `fastdds_wired_peers.xml` 사용 시 카메라 지연 `2.58 s` (`NOT READY`)가 발생하여, `interfaceWhiteList(192.168.185.5)` + SHM + 4 MiB UDP 버퍼 프로파일 적용 후 `READY` (`20.17 Hz`, 중앙 지연 `70.7 ms`) 확인 뒤 주행 시작

---

## 1. 주요 결과 요약

| 항목 | 실측 결과 |
|---|---|
| 종료 상태 | `finished` (`reason: timeout`, `600.7 s`) |
| 확정 마커 | **0 / 3** (`markers.csv` 비어 있음) |
| 미확정 포착 마커 | **ID 7** (`confirmed: false`, 관측 `2`회, 최근접 `2.14 m`, 스팬 `0.05 s`, 한 변 `60.4 px`, `quiet_sides=4`) |
| 총 이동 거리 (`trail.json`) | **69.27 m** (`400` 포인트) |
| 원점 정렬 (`origin_check.json`) | 통과 (`map_to_odom` 오차 `~1e-13 m`) |
| 스튜디오 정합 (`prior_room_locked`) | `t=44.5 s` 잠금 (`inlier=0.721`, `yaw=-20.1°`), 유리벽 스캔 클리핑 `368,835` 빔 정상 |
| 내비게이션 / 복구 | `recoveries=0`, `bump_recoveries=0`, `no_progress_cancels=0`, `nav2_outages=0`, `blocked_zones=2` |

---

## 2. 핵심 원인 및 상세 분석

### 1) [P0] `aruco_depth`의 `tf_failed` 90.49% 폭주
- `perception_metrics.json` 최종 집계: `rgb_received=13,231`, `depth_received=13,226`, `paired=13,004` 중 **`tf_failed=11,767` (90.49%)**, `candidates=1,141`, `observations=2` (`provisional=0`).
- `ryeol_solution`의 `aruco_depth.py`는 단일 스레드 `rclpy.spin(node)` 콜백 안에서 JPEG 디코딩, ArUco 검출, 720p `motion_rgb.restore_bgr` (`93~213 ms/frame`) 및 `TransformListener` TF 수신을 직렬 처리합니다.
- `woo_solution`(`mac_aruco_depth.py`)과 달리 별도 워커 스레드·최신 프레임 덮어쓰기(`superseded_pairs`)·자이로/주기 스로틀이 없어 단일 코어를 ~97% 점유하며 콜백이 지연되었고, 이로 인해 TF 조회 대부분이 `TransformException`으로 폐기되었습니다.
- `ID 7` 역시 `detection_7.png`에서는 `1.89 m` 거리에서 선명하게(`60.4 px`, `quiet_sides=4`) 잡혔으나 연속 프레임 TF 조회 실패로 `2`회 관측에서 끊겼습니다.

### 2) [P1] `ID 7` 재접근(`marker_pull`) 도착 후 스캔 생략
- `t=557.0 s`에 `ID 7` 1차 `marker_pull`(`3.13 m → 0.53 m`)을 요청해 `t=570.5 s`에 목표(`11.52, -1.24`)에 도착했으나, `t=570.9 s`에 `scan_skipped (novel_rays: 0)`으로 제자리 스캔·응시 없이 반대편 탐색 목표(`15.31, 2.23`)로 이동했습니다.
- 이후 `t=599.4 s`에 2차 `marker_pull`을 재요청했으나 `1.3 s` 뒤인 `t=600.7 s`에 제한 시간이 만료되었습니다.

### 3) [P1] 스캔 각속도와 블러 스킵 기준 불일치 (`depth_frames_skipped_blur: 4,390`)
- `scan_w=0.40 rad/s`로 회전하는 반면 `demo_autopilot.py`의 `blur_angular` 컷오프는 `0.35 rad/s`여서, 정상 스캔 회전 중 깊이 프레임 `4,390`장이 표면 관측("봤음") 기록에서 제외되었습니다.

### 4) [P2] `first_pass_observation` 동작 실측
- `first_pass_stop_planned`: **0회**
- `transit_glance_start`: **5회**(`MAX_LOOKS=5` 소진, `t=44.2, 80.6, 153.9, 235.9, 269.9 s`), `first_pass_resume`: **5회** 모두 정상 복귀 (`cancel_timeout`·`settle_timeout` 0회).
- 단, `5`회 중 `4`회가 회전/홀드 중 `reason: clearance_or_server`로 조기 중단(`frames=0` 3회, `frames=1` 1회)되었고, 유일하게 홀드 완료된 5회차(`hold_ended`)도 `frames=2`로 3프레임 관측 기록 기준(`count >= 3`)을 채우지 못했습니다.

---

## 3. 저장소 포함/제외 파일 안내
- **포함**: `20261127_155852/`의 핵심 JSON/JSONL/로그/파라미터/지도(`map.pgm`, `map.yaml`, `map_with_markers.png`), `detection_7.png`, `visibility_memory.npz`, `bag/metadata.yaml`
- **제외**: `bag/bag_0.mcap` (287 MB, GitHub 단일 파일 100 MB 제한 초과), 오검출 이미지·깊이 덤프(`*_rejected_*.{npy,png}`) 및 빈 `hang_traceback.txt` *(원본 전체는 실행 호스트의 `~/tb4_demo/runs/20261127_155852/`에 보존)*
