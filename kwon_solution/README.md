# kwon_solution

TurtleBot 4가 주변을 탐색하며 ArUco 마커 3개를 찾는 ROS 2 프로젝트입니다. `woo_solution`의 `d6ad755`를 기반으로, frontier(미탐색 경계)로 향하는 경로와 카메라 관측 지점을 함께 고려하도록 목표 선택 방식을 수정했습니다.

이 코드는 실험용입니다. 시뮬레이션에서 개선안이 더 빠른 경우와 느린 경우가 모두 있었으며, **개선안의 실물 주행은 아직 검증하지 않았습니다.** 기존 `woo_solution`의 주행 및 시험 기록은 [원본 README](../woo_solution/README.md)를 참고하세요.

## 개선 방식

기존 탐색기는 미탐색 경계와 가까운 카메라 관측 지점 중에서 다음 목표를 선택합니다. `kwon_solution`은 관측 지점이 있을 때 다음을 추가로 계산합니다.

1. 현재 위치에서 선택된 frontier까지의 경로 거리와, 관측 지점을 거쳐 frontier로 가는 경로 거리를 비교합니다.
2. 추가 이동이 2.5m 이하인 관측 지점 중 **새로 관측할 수 있는 영역 / (1 + 추가 이동 거리)**가 가장 높은 지점을 선택합니다.
3. 적합한 관측 지점이 없으면 frontier로 이동합니다. 경로를 계산할 수 없거나 frontier가 없으면 기존 동작을 따릅니다.

기존 목표 후보의 장애물·금지 구역·높이 필터와 마커 확인 로직은 유지합니다. 이 방식이 모든 배치에서 주행 시간을 단축하는 것은 아닙니다.

| 파일 | 역할 |
|---|---|
| [`demo/demo_autopilot.py`](demo/demo_autopilot.py) | 탐색 상태 관리와 관측 목표 선택 |
| [`demo/route_view_budget.py`](demo/route_view_budget.py) | 추가 경로 거리와 관측량을 이용한 관측 지점 선택 |
| [`demo/test_route_view_budget.py`](demo/test_route_view_budget.py) | 관측 지점 선택 함수의 단위 테스트 |
| [`demo/sil/`](demo/sil/) | 가상 로봇과 시뮬레이션 도구 |
| [`ws_src/`](ws_src/) | 마커 인식 및 탐색 ROS 2 패키지 |

## 설치

Ubuntu 24.04와 ROS 2 Jazzy가 설치된 PC를 기준으로 합니다. 유선 장치 이름은 `ip -br link`로 확인하세요.

```bash
git clone https://github.com/turtlebot-KookminProject/turtlebot.git
cd turtlebot/kwon_solution
ip -br link
bash install_laptop.sh --wired <유선_장치명>
```

필요한 ROS 패키지가 이미 설치돼 있다면 마지막 명령에 `--no-apt`를 추가할 수 있습니다. 설치 스크립트는 `~/tb4_demo_ws/src`의 관련 패키지와 `~/tb4_demo/demo`를 **이 폴더의 파일로 교체하고 빌드**합니다. 기존에 같은 경로를 사용하고 있다면 필요한 파일을 먼저 보관하세요. 로봇에 파일을 설치하지는 않습니다.

설치 후 기존 SSH 별칭 `tb4`가 없다면 `ubuntu@192.168.185.3`으로 추가됩니다. 유선 PC 주소의 기본값은 `192.168.185.5/24`입니다. 로봇의 실제 주소나 네트워크 구성이 다르면 해당 환경에 맞게 확인해야 합니다.

## 유선 실행

아래 명령은 위 설치 스크립트로 `kwon_solution`을 설치한 Ubuntu 터미널에서 실행합니다. 로봇과 PC를 LAN으로 연결하고 카메라와 센서를 확인하세요.

```bash
bash ~/tb4_demo/field.sh net      # 유선 프로필 연결
bash ~/tb4_demo/field.sh link     # 로봇 연결 확인
bash ~/tb4_demo/field.sh topics   # ROS 토픽 확인
bash ~/tb4_demo/field.sh camstat  # 카메라 상태 확인
bash ~/tb4_demo/field.sh pre      # 출발 전 점검
```

기본 프로필은 RGB 1280×720 JPEG와 정렬 깊이 640×360을 사용합니다. 로봇 카메라가 다른 모드라면 설치된 로봇 측 스크립트와 카메라 구성을 확인한 뒤 `bash ~/tb4_demo/field.sh cam`으로 전환할 수 있습니다. SSH 키가 등록돼 있지 않다면 설치 후 `ssh-copy-id tb4`로 등록하세요.

준비가 끝나면 실행 모드를 선택하고 출발 신호를 보냅니다.

```bash
bash ~/tb4_demo/field.sh start       # 스튜디오 유리 보호 연습모드 준비
# 또는: bash ~/tb4_demo/field.sh start-real  # 사전 유리벽 없는 실기모드 준비
bash ~/tb4_demo/field.sh go          # 탐색 시작
```

기본 목표는 마커 3개, 제한 시간은 600초입니다. `start`와 `start-real`은 점검 결과를 표시하지만 NOT READY가 있어도 준비를 진행합니다. `start`의 유리 보호는 스튜디오 지도 정합이 이뤄진 뒤 적용되며, 정합 전이나 실패 시 적용되지 않습니다. 대시보드는 [http://127.0.0.1:8770/](http://127.0.0.1:8770/)에서 확인합니다.

```bash
bash ~/tb4_demo/field.sh status   # 상태 확인
bash ~/tb4_demo/field.sh estop    # 비상정지
bash ~/tb4_demo/field.sh release  # 비상정지 해제
bash ~/tb4_demo/field.sh abort    # 탐색을 일찍 끝내고 결과 저장
bash ~/tb4_demo/field.sh stop     # 스택과 대시보드 종료
```

`field.sh`의 기본 정리 과정은 일부 로컬 ROS 도구와 로봇 측 불필요한 노드를 정리합니다. 정리를 생략하려면 시작 명령 앞에 `TB4_NO_CLEANUP=1`을 붙입니다. 이 스택에는 별도의 Nav2 collision monitor가 없으며, Create 3의 범퍼·낭떠러지 반응과 운영자 비상정지를 사용합니다. 보다 자세한 운영 순서와 증상별 안내는 [유선 실행 안내](RUNBOOK_wired.md)를 참고하세요. 이 안내는 원본의 Mac + Parallels 구성을 기준으로 작성됐으므로 PC 구성에 맞게 적용해야 합니다.

## 선택 함수 테스트

저장소 루트에서 다음 명령을 실행합니다.

```bash
python3 -m pytest -q kwon_solution/demo/test_route_view_budget.py
```

`pytest`가 설치돼 있어야 합니다. 테스트는 관측 후보의 우회 거리와 점수 계산을 확인하며 실제 로봇을 움직이지 않습니다.
