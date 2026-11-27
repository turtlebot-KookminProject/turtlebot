# TurtleBot4 프로젝트

| 폴더 | 구성 | 실기 안내 |
|---|---|---|
| [team_solution](team_solution/) | 팀원 policy: NavFn·RPP, 동시 SLAM/카메라 탐색, 실기 guard | [팀원 실행 안내](REAL_ROBOT_TEST.md#팀원-policy) |
| [woo_solution](woo_solution/) | 팀원 policy 개선판(2026-11-27 기준): 0.306 m/s · 0.40 rad/s, 720p RGB + 360p 정렬 깊이, IPPE-Square·Cauchy-IRLS 마커 추정, Geodesic Frontier TSP + 벡터화 가시성 탐색, 개선된 웹 대시보드. 서버·VM SIL 짝비교 검증 완료, 최신 SOTA 개선분은 다음 실기에서 확인 | [개선판 실행 안내](woo_solution/README.md#실행) |
| [seongmin_solution](seongmin_solution/) | 우리 policy: 매핑 후 탐색, 정면 RGB 촬영, Gazebo 비교 실험 | [우리 실행 안내](REAL_ROBOT_TEST.md#우리-policy) |

[실제 로봇 테스트 단계별 안내](REAL_ROBOT_TEST.md). 두 policy를 동시에 실행하지 않는다. woo_solution은 team_solution과 같은 위치(~/tb4_demo)에 설치되므로 둘 중 하나만 설치해 쓴다. 원본 실행 기록·영상은 로컬 seongmin_solution/results에 보존하며 Git에는 포함하지 않는다. 과거 로그의 경로는 실행 당시 위치일 수 있다.
