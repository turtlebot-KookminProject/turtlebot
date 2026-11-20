# TurtleBot4 프로젝트

| 폴더 | 구성 | 실기 안내 |
|---|---|---|
| [team_solution](team_solution/) | 팀원 policy: NavFn·RPP, 동시 SLAM/카메라 탐색, 실기 guard | [팀원 실행 안내](REAL_ROBOT_TEST.md#팀원-policy) |
| [improved_solution](improved_solution/) | 팀원 policy 개선판(2026-11-20): 0.30 m/s, 카메라 720p, 부분 회전 훑기, 두 단계 탐색. SIL 검증, 실기 자율주행 미검증 | [개선판 실행 안내](improved_solution/README.md#실행) |
| [my_solution](my_solution/) | 우리 policy: 매핑 후 탐색, 정면 RGB 촬영, Gazebo 비교 실험 | [우리 실행 안내](REAL_ROBOT_TEST.md#우리-policy) |

[실제 로봇 테스트 단계별 안내](REAL_ROBOT_TEST.md). 두 policy를 동시에 실행하지 않는다. improved_solution은 team_solution과 같은 위치(~/tb4_demo)에 설치되므로 둘 중 하나만 설치해 쓴다. 원본 실행 기록·영상은 로컬 my_solution/results에 보존하며 Git에는 포함하지 않는다. 과거 로그의 경로는 실행 당시 위치일 수 있다.
