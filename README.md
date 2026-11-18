# TurtleBot4 팀원 공유 자료

TurtleBot4 자율 탐색·SLAM·ArUco 목표 인식 프로젝트를 위해 팀원이 전달한 문서와 실측 지도 자료입니다. 원본 문서와 ZIP은 전달받은 상태로 보존했습니다.

## 포함된 파일

| 파일 | 내용 |
|---|---|
| [README_ko.md](README_ko.md) | 팀원 솔루션의 실행 절차·구성·현장 메모 |
| [REPORT_sim_findings_20261116.md](REPORT_sim_findings_20261116.md) | 시뮬레이션 및 현장 관련 분석 보고서 |
| [turtlebot4_studio_slam_20261106.zip](turtlebot4_studio_slam_20261106.zip) | 실측 SLAM 지도, pose graph, 지도 정합·비교 결과 |

## 자료 범위

이 폴더에는 원본 문서에서 설명하는 `demo.sh`, `demo_autopilot.py`, `wireless/`, `sil/` 등의 실행 소스가 포함되어 있지 않습니다. 문서에 적힌 경로와 명령은 팀원의 원래 작업 환경을 기준으로 하며, 이 저장소만 내려받아 전체 솔루션을 실행할 수 있는 구성은 아닙니다.

ZIP에는 `maps/studio_final.pgm`, `maps/studio_final.yaml`, `.posegraph`, `.data`와 지도 비교·정합 메타데이터가 포함돼 있습니다. ZIP 내부의 `README_ko.md`는 지도 자료 설명이며, 폴더의 같은 이름 문서와 별개입니다.

## 출처

원본 문서 및 실측 지도는 팀원이 제공한 자료입니다. 이 저장소용 구성 안내는 별도로 추가했습니다. 원본에 명시되지 않은 작성자 이름이나 배포 라이선스는 임의로 지정하지 않았습니다.
