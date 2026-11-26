# 2026-11-26 사전지도 정합 수정본 실기 테스트 결과

`RoomLock` 재평가 수정(`woo_solution/demo/prior_room.py`, `prior_room_node.py`)을 VM 실행본(`woo-map-align.Tbv6tlNf`)에 적용하고 유선 연습모드(`field.sh start`, 유리벽 보호 및 사전지도 정합 활성화)로 실기 주행을 진행했다. 대시보드 `중단·저장` 이후 `시작` 버튼 무응답 문제(`woo_solution/demo/demo_dashboard.py`)도 수정·검증 후 대시보드에 반영했다.

## 주행 요약 비교

| 항목 | 192210 (수정 전) | 200404 (수정 후 1차) | 201203 (수정 후 2차) |
|---|---:|---:|---:|
| 종료 사유 · 경과 시간 | `aborted` · 544.7초 | `aborted` · 119.7초 | `timeout` · 600.0초 (495.0초 이후 링크/전원 단절) |
| 확정 마커 (`confirmed`) | 0/3 | 0/3 | **2/3 (`ID 7`, `ID 42`)**, `ID 23` 1회 관측 |
| 사전지도 잠금·갱신 (`launch.log`) | 잠금 1회 (갱신 0회) | 미잠금 (`live_cells` 339 < 400) | **잠금 1회 + 갱신 3회** (`72.5° → 72.1° → 71.4° → 74.5°`) |
| 종료 지도 정합 (유지 vs 재정합) | `68.97%` vs `73.90%` (`-4.93%p`, `1.08°`) | 미잠금 | **`75.89%` vs `76.61%` (`-0.71%p`, `0.43°`)** |
| 종료 지도 중앙 오차 (유지 vs 재정합) | `7.71 cm` vs `6.93 cm` (`+0.78 cm`) | 미잠금 | **`6.05 cm` vs `5.82 cm` (`+0.24 cm`)** |
| 검출 후보 / 3D 관측 / TF 실패 | 149 / 0 / 6 | 26 / 0 / 3 | **783 / 548 / 266** (428.8초 시점 TF 실패 3건, 단절 후 증가) |
| 기각 파일 (`*_rejected_*.json`) | 7건 (`candidate_rejected` 7) | 4건 (`candidate` 3, `motion_rgb` 1) | 9건 (`candidate` 5, `motion_rgb` 4) |
| `marker_pull` / `marker_priority_dwell` | 0 / 0 | 0 / 0 | **5 / 2** (`ID 42` ×2, `ID 7` ×1, `ID 23` ×2) |

## 정합 갱신(`RoomLock`) 동작 확인

- **초기 점수 고정 해소**: `201203` 주행에서 `prior_room`은 `1795691568.9`에 `yaw 72.5°`, `inlier 0.77`, `t [-8.85, 3.53]`으로 처음 잠긴 뒤, 지도가 커지면서 새 후보와 기존 변환을 같은 최신 지도에서 다시 채점해 세 차례(`yaw 72.1°` `inlier 0.73` → `71.4°` `0.71` → `74.5°` `0.76`, `t [-8.93, 3.48]`) 갱신했다.
- **종료 지도 안정성**: `prior_room.json`의 최근 평가 이력 10건은 모두 최신 지도에서 `locked_fit`(`inlier 75.89%`, `median 6.05 cm`) 대비 신규 후보(`yaw 74.04°`, `inlier 76.61%`, `median 5.82 cm`)의 차이가 `0.71%p`로 히스테리시스 기준(`+1.0%p` 이상 개선) 미만이어서 불필요한 가상벽 진동 없이 안정적으로 유지됐다.
- **200404 1차 시도**: 도킹 해제 직후 위치에서 `start_blocked` 복구(`recovery_start` 7회)와 `instant_abort`(13회)가 반복되며 지도가 339셀(`min_cells=400` 미만)에서 커지지 않아 잠금 조건을 넘지 못했고, 119.7초 시점에 대시보드 `중단·저장`으로 종료했다.

## 마커 3D 관측과 관측 위치 필터

- **3D 관측 및 `_marker_pull` 실행**: `201203`에서는 후보 783건 중 **548건이 3D 관측을 통과**했고 `marker_pull`이 5회, `marker_priority_cancel`이 2회, `marker_priority_dwell`이 2회, `track_reseeded`가 3회 실행됐다. `ID 42`(60관측, 최근접 `0.69 m`)와 `ID 7`(60관측, 최근접 `1.27 m`)은 확정됐고, `ID 23`은 `4.08 m` 부근에서 1회 관측(추정 크기 `0.127 m`) 뒤 두 차례 접근(`marker_dist_after: 1.25 m`)과 대기를 거쳤으나 추가 관측이 쌓이지 않아 미확정으로 남았다.
- **기각 사유**: 세 주행의 `*_rejected_*.json`은 모두 고유 `(prefix, id)`당 1건씩 기록됐으며 사유는 전부 `RGB-D shape / vertical surface / white quiet-zone gate`였다. (`201203`에서는 오탐 ID `0, 3, 767, 1023` 외에 실제 ID `7, 42`의 일부 불량 프레임도 초반에 기각 파일이 생성됐다.)
- **후반 단절**: 출발 전 배터리 `21%` 상태에서 시작해 `428.8초` 시점 `12%`로 떨어졌고, `424초`(`10.8초` 오프라인)와 `495.0초`에 `robot_offline`이 발생했다. `495.0초` 이후 `enp0s5` 링크(`carrier=0`)가 내려가며 센서 수신이 멈췄고 `tf_failed`가 `3 → 266`으로 증가한 뒤 `600.0초` 제한으로 종료됐다.

## 대시보드 `중단·저장` 이후 `시작` 버튼 수정

- **원인**: `autopilot.py`는 미션 종료(`self.finished=True`) 뒤 `/mission/start` 서비스에서 `success=False`를 반환하는 단발 구조인데, 기존 `demo_dashboard.py`의 `_action()`은 `call_async` 응답을 확인하지 않고 항상 `"시작 신호를 보냈습니다."`를 반환해 `중단·저장` 뒤 `시작` 버튼을 눌러도 아무 동작이 일어나지 않았다.
- **수정 내용**:
  - `demo_dashboard.py`: `mission.state == "finished"` 상태에서 `go` 요청 시 `run_args.json`의 `dev_glass_guard`에 따라 `start`/`start-real` 모드를 고르고 `tb4-field-restart` systemd 사용자 유닛(`systemd-run --user --collect`, 비systemd 환경은 `setsid` 폴백)으로 `field.sh stop; TB4_NO_BROWSER=1 field.sh <mode> && field.sh go`를 실행하도록 변경했다(`TB4_DASH_RESTART=0`으로 비활성화 가능). 이미 재시작 유닛이 실행 중이면 중복 실행을 막고, 도크 위일 경우 먼저 언도킹(`field.sh undock`)하도록 안내한다.
  - 일반 `go`/`abort` 호출은 3초 내 서비스 응답을 기다려 거절 시 `"시작 거부: <사유>"` 또는 `"응답 없음 (3초)"`를 반환하도록 수정했다.
- **검증 및 반영**: VM 격리 복사본(`/tmp/dashfix`, ROS_DOMAIN_ID=94)에서 `test_demo_dashboard.py` **6/6 통과**(신규 재시작/거절 케이스 포함) 후 `$stage/demo`에 반영하고 대시보드를 재기동해 HTTP `200` 응답을 확인했다. 버튼의 실기 재기동 동작 자체는 로봇을 움직이므로 실기 버튼을 직접 누르는 대신 다음 세션에서 확인한다.
