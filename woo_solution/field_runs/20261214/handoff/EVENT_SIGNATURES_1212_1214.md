# 12/12 오후(12판) vs 12/14(5판) 이벤트 서명 — Hermes 집계 (events.jsonl 원본 카운트)

| run | arm | autopilot sha | 결과 | nflb_plan | nflb_last_call | executor_stall | tier1_hop_filter | global_view | bump | recovery_start | marker_pull | track_reseeded | target_confirmed | navigate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 20261212_134003 | clean_rp40_v2 | 1c8cae87 | all_targets_found 3/3 267.0s | 0 | 0 | 2 | 402 | 3 | 0 | 0 | 2 | 3 | 3 | 16 |
| 20261212_135334 | clean_rp40_v2 | 1c8cae87 | all_targets_found 3/3 213.4s | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 1 | 3 | 3 | 11 |
| 20261212_140012 | clean_rp40_v2 | 1c8cae87 | all_targets_found 3/3 435.8s | 1 | 0 | 4 | 407 | 5 | 0 | 1 | 2 | 2 | 3 | 22 |
| 20261212_142404 | clean_rp40_v2 | 165f6900 | all_targets_found 3/3 346.7s | 2 | 0 | 4 | 211 | 4 | 0 | 0 | 2 | 3 | 3 | 20 |
| 20261212_143343 | clean_rp40_v2 | e54d09e8 | all_targets_found 3/3 376.8s | 3 | 1 | 5 | 264 | 4 | 0 | 1 | 0 | 2 | 3 | 26 |
| 20261212_144441 | clean_rp40_v2 | e54d09e8 | timeout 2/3 600.2s | 13 | 7 | 11 | 375 | 7 | 5 | 2 | 1 | 2 | 2 | 42 |
| 20261212_151832 | clean_rp40_v2 | a7524c3d | all_targets_found 3/3 413.9s | 5 | 1 | 4 | 565 | 4 | 0 | 1 | 0 | 0 | 3 | 24 |
| 20261212_153139 | clean_rp40_v2 | 81027651 | all_targets_found 3/3 226.8s | 0 | 0 | 4 | 328 | 2 | 0 | 0 | 1 | 2 | 3 | 15 |
| 20261212_153739 | clean_rp40_v2 | 81027651 | all_targets_found 3/3 293.7s | 2 | 0 | 5 | 681 | 5 | 0 | 0 | 2 | 3 | 3 | 16 |
| 20261212_154857 | clean_rp40_v2 | 81027651 | all_targets_found 3/3 178.7s | 0 | 0 | 1 | 0 | 2 | 0 | 0 | 2 | 3 | 3 | 12 |
| 20261212_162443 | clean_rp40_v2 | 81027651 | timeout 2/3 600.3s | 19 | 17 | 11 | 511 | 4 | 0 | 1 | 2 | 2 | 2 | 35 |
| 20261212_165006 | clean_rp40_v2 | 614f8573 | all_targets_found 3/3 282.9s | 3 | 0 | 5 | 480 | 3 | 1 | 1 | 0 | 0 | 3 | 21 |
| 20261214_203814 | clean_rp40_v45_all | 3e33d38b | all_targets_found 3/3 348.3s | 3 | 3 | 1 | 50 | 5 | 0 | 0 | 0 | 0 | 3 | 20 |
| 20261214_211203 | clean_rp40_v45_all | 3e33d38b | timeout 1/3 600.0s | 6 | 5 | 8 | 682 | 7 | 2 | 1 | 1 | 0 | 1 | 31 |
| 20261214_212530 | clean_rp40_v45_all | 3e33d38b | aborted 0/3 428.9s | 2 | 0 | 1 | 0 | 6 | 0 | 3 | 5 | 1 | 0 | 26 |
| 20261214_213440 | clean_rp40_v45_all | 3e33d38b | all_targets_found 3/3 300.0s | 1 | 0 | 3 | 760 | 4 | 0 | 0 | 1 | 2 | 3 | 22 |
| 20261214_230344 | clean_rp40_v2 | 3e33d38b | timeout 1/3 600.4s | 15 | 14 | 8 | 770 | 5 | 0 | 0 | 1 | 1 | 1 | 33 |

관찰(Hermes): 실패 판(12/12 144441·162443, 12/14 211203·230344)은 모두 nflb_plan 6~19회·nflb_last_call 5~17회·executor_stall 8~11회. 성공 판은 nflb_plan 0~5·last_call 0~3·stall 1~5. tier1_hop_filter 수백 건은 12/12 코드에도 있었음(v45 신규 아님).
