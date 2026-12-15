[English](README.md) | 한국어

<div align="center">

# 🐢 TurtleBot4 프로젝트

### 사전 지도 없는 스튜디오를 매핑하며 ArUco 마커를 찾는 TurtleBot 4 자율 탐색 저장소

*국민대학교 2026년 2학기 「운영체제의 실제」 8조 기말 팀 프로젝트 저장소다. 2026-11-18부터 공개 중이다. main 브랜치는 팀원별 탐색 방법 폴더를 담았고 최종 실기 코드 브랜치(woo/field-v46-unified)는 따로 두었다.*

<p>
  <img src="https://img.shields.io/badge/ROS_2-Jazzy-22314E?style=for-the-badge&logo=ros&logoColor=white" alt="ROS 2 Jazzy" />
  <img src="https://img.shields.io/badge/Ubuntu-24.04-E95420?style=for-the-badge&logo=ubuntu&logoColor=white" alt="Ubuntu 24.04" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-ArUco-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV ArUco" />
  <img src="https://img.shields.io/badge/Gazebo-Harmonic-E86E34?style=for-the-badge" alt="Gazebo Harmonic" />
</p>

<p>
  <img src="https://img.shields.io/badge/%EA%B3%BC%EB%AA%A9-%EC%9A%B4%EC%98%81%EC%B2%B4%EC%A0%9C%EC%9D%98_%EC%8B%A4%EC%A0%9C_2026_%EA%B0%80%EC%9D%84-1F4E79?style=flat-square" alt="과목: 운영체제의 실제 2026 가을" />
  <img src="https://img.shields.io/badge/%ED%8C%80-8%EC%A1%B0-365F91?style=flat-square" alt="8조" />
  <img src="https://img.shields.io/badge/%EA%B0%9C%EB%B0%9C_%EC%8B%A4%EA%B8%B0-20%2F33_%C2%B7_%EB%A7%88%EC%BB%A4_3%EA%B0%9C_%C2%B7_11--27~12--14-2E7D32?style=flat-square" alt="개발 실기 20/33, 마커 3개, 11-27~12-14" />
  <img src="https://img.shields.io/badge/License-Not_specified-lightgrey?style=flat-square" alt="License not specified" />
</p>

</div>

---

## 📑 목차

- [🧭 개요](#-개요)
- [🗂 폴더 색인](#-폴더-색인)
- [🌿 브랜치와 릴리스](#-브랜치와-릴리스)
- [🎯 결과](#-결과)
- [🛠 기술 스택](#-기술-스택)
- [🗂 프로젝트 구조](#-프로젝트-구조)
- [🚀 Quick Start](#-quick-start)
- [🔒 저장소에 넣은 것과 뺀 것](#-저장소에-넣은-것과-뺀-것)
- [⚠️ 한계](#️-한계)
- [📚 출처와 라이선스](#-출처와-라이선스)
- [👤 Author](#-author)

## 🧭 개요

국민대학교 2026년 2학기 「운영체제의 실제」 8조 기말 팀 프로젝트다. TurtleBot 4가 사전 지도 없이 공개되지 않은 스튜디오에서 지도를 만들며 이동하고 제한 시간 600초 안에 ID와 크기가 공개되지 않은 ArUco 마커 3개를 찾아 지도에 표시·저장하는 과제다.

팀은 공통 기준 구현(`team_solution`)에서 출발해 팀원별 폴더(`woo_solution`, `seongmin_solution`, `kwon_solution`, `ryeol_solution`)로 탐색 방법을 병렬 시험했고 `woo_solution`을 최종 실기 코드로 통합했다. `main` 브랜치는 팀원 폴더 색인을 담고 있으며 2026-12-15 시연에 쓴 최종 코드는 `woo/field-v46-unified` 브랜치에 있다.

## 🗂 폴더 색인

| 폴더 | 구성 | 실기 안내 |
|---|---|---|
| [team_solution](team_solution/) | 팀원 policy: NavFn·RPP, 동시 SLAM/카메라 탐색, 실기 guard | [팀원 실행 안내](REAL_ROBOT_TEST.md#팀원-policy) |
| [woo_solution](woo_solution/) | 팀원 policy 개선판(2026-11-27 기준): 0.306 m/s · 0.40 rad/s, 720p RGB + 360p 정렬 깊이, IPPE-Square·Cauchy-IRLS 마커 추정, Geodesic Frontier TSP + 벡터화 가시성 탐색, 개선된 웹 대시보드. 서버·VM SIL 짝비교 검증 완료, 최신 SOTA 개선분은 다음 실기에서 확인 | [개선판 실행 안내](woo_solution/README.md#실행) |
| [seongmin_solution](seongmin_solution/) | 우리 policy: 매핑 후 탐색, 정면 RGB 촬영, Gazebo 비교 실험 | [우리 실행 안내](REAL_ROBOT_TEST.md#우리-policy) |
| [kwon_solution](kwon_solution/) | `woo_solution`의 `d6ad755` 기반. frontier로 가는 경로와 카메라 관측 지점을 함께 고려해 추가 이동 2.5 m 이하 관측 지점 중 "새로 관측할 수 있는 영역 / (1 + 추가 이동 거리)"가 가장 큰 지점을 고른다. 개선안의 실물 주행은 검증하지 않았다 | [kwon_solution/README.md](kwon_solution/README.md) |
| [ryeol_solution](ryeol_solution/) | 첫 통과 관측. 이동 중 Nav2 `/plan`의 전방 1.5 m 안에서 더 정면으로 볼 수 있는 위치를 찾아 정차하고 최대 135°까지 회전한다. 새 동작은 기본으로 켜지며 `first_pass_observation`으로 끌 수 있다 | [ryeol_solution/FIRST_PASS.md](ryeol_solution/FIRST_PASS.md) |

위 `woo_solution` 설명은 2026-11-27 시점 기준이다. 이후 2026-11-27 ~ 2026-12-14 개발 실기 기록과 2026-12-15 시연 내용, 최종 코드 브랜치는 [브랜치와 릴리스](#-브랜치와-릴리스)와 [결과](#-결과)에 적었다.

[실제 로봇 테스트 단계별 안내](REAL_ROBOT_TEST.md). 두 policy를 동시에 실행하지 않는다. woo_solution은 team_solution과 같은 위치(~/tb4_demo)에 설치되므로 둘 중 하나만 설치해 쓴다. 원본 실행 기록·영상은 로컬 seongmin_solution/results에 보존하며 Git에는 포함하지 않는다. 과거 로그의 경로는 실행 당시 위치일 수 있다.

## 🌿 브랜치와 릴리스

최종 코드는 `main`에 병합하지 않았다. 사용하려면 `git fetch origin` 뒤 `git checkout woo/field-v46-unified`로 전환한다.

| 브랜치 | 커밋 | 내용 |
|---|---|---|
| `main` | `399015f` | 이 색인과 모든 팀원 폴더. `woo_solution`은 2026-12-02 커밋 기준(실기 기록은 2026-11-28까지) |
| `woo/field-v46-unified` | `f3196aa` (`2026-12-15`) | 2026-12-15 시연에 쓴 최종 코드 |
| `woo/field-v46-mac-console` | `a11012f` (`2026-12-15`) | Mac 2단 운영 콘솔(`woo_solution/demo/mac_console_v46/`) |
| `woo/field-runs-20261212pm-20261214` | `789e992` | 2026-12-12 오후·2026-12-14 실기 기록 |
| `woo/field-v45-unified` | `c422ebc` | v45 실기 통합본 |
| `woo/field-test-20261212-clean-rp40` | `9eb05c0` | 2026-12-12 실기 시험본 |
| `ryeol/first-pass-observation` | `48c668c` | 첫 통과 관측 원본 브랜치 |

2026-12-16에 위 `woo/*` 브랜치마다 실기 카메라 사진 속 사람만 모자이크하는 커밋을 하나씩 덧붙였다(예: `woo/field-v46-unified`의 `a7e556b`). 표의 커밋은 코드 커밋이며 그대로다.

릴리스 `field-runs-20261128-raw`(2026-12-02)에는 2026-11-28 실기 원본 mcap 7개와 `20261128_raw_frames_npy_png.tar.zst`가 올라가 있다. mcap에는 카메라 영상 토픽이 없다. 압축 파일 속 PNG 26장에 찍힌 사람은 2026-12-16에 모자이크했다. 현재 압축 파일 정보는 `woo_solution/field_runs/20261128/raw_frames_manifest.json`에 있다.

## 🎯 결과

아래 결과는 각 범위 안에서의 기록이며 서로 다른 조건의 수치를 섞어 해석하면 안 된다.

| 구분 | 조건 | 결과 | 근거 |
|---|---|---|---|
| 개발 실기 (`woo_solution`) | 2026-11-27 ~ 2026-12-14 | 33회 중 20회(**20/33**) 마커 3개 확정 (날짜별 11-27 0/5, 11-28 4/7, 12-12 14/16, 12-14 2/5) | `woo/field-runs-20261212pm-20261214`의 `woo_solution/field_runs/20261214/handoff/MASTER_REVIEW_KO.md` |
| 시뮬레이션(SIL) 짝비교 (실기 아님) | 2026-11-27, 서버 14개 월드 | 완주 **9/14 → 12/14** (실기 결과가 아니다) | [`woo_solution/README.md`](woo_solution/README.md) |
| 수업 시연 (`woo/field-v46-unified`) | 2026-12-15, 시연 2회 (저장소에 기록 없음) | 시연 1차는 마커 2개를 확정하고 600초 제한(600.13 s)에서 끝났다. 시연 2차는 26.4 s에 마커 1개를 확정했고 기록이 약 224 s에서 끊겨 최종 지도·마커 목록이 남지 않았다. 두 번 모두 마커 3개를 확정하지 못했다 | 저장소에 실행 기록 없음 |

## 🛠 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 로봇·센서 | TurtleBot 4 (Create 3 base), OAK-D RGB-D 카메라, LiDAR |
| OS·미들웨어 | Ubuntu 24.04, ROS 2 Jazzy, Fast DDS (유선 탐색 설정 `fastdds_wired_peers.xml`) |
| 매핑·내비게이션 | SLAM Toolbox, Nav2 |
| 비전·계산 | Python, OpenCV ArUco (`python3-opencv`, `cv_bridge`), NumPy, SciPy |
| 시뮬레이션·macOS 환경 | Gazebo Harmonic (`seongmin_solution`), pixi (`woo_solution/macos/`) |

## 🗂 프로젝트 구조

```text
.
├── README.md / README.ko.md
├── REAL_ROBOT_TEST.md        # 실제 로봇 주행 테스트 안내 (팀원 / 우리 policy)
├── team_solution/            # 공통 기준 구현: NavFn·RPP, SLAM + 카메라 탐색
├── woo_solution/             # 실기 개선판 (최종 코드는 woo/field-v46-unified 브랜치)
│   ├── demo/                 # 실행 스크립트, 대시보드, SIL
│   ├── ws_src/               # ROS 패키지 osp_tb4, autopilot_package
│   ├── field_runs/           # 실기 주행 기록
│   ├── macos/                # macOS 환경
│   ├── field.sh              # 실기 실행 도우미
│   └── RUNBOOK_wired.md      # 유선 실기 실행 안내
├── seongmin_solution/        # 매핑 후 탐색 policy, Gazebo 실험
│   ├── ros2_ws/              # ROS 2 패키지 osp_exploration
│   ├── kookmin_gazebo/       # Gazebo 스튜디오
│   └── SOTA.md
├── kwon_solution/            # 우회 예산 기반 관측 지점 선택 (woo_solution d6ad755 기반)
└── ryeol_solution/           # 첫 통과 관측 (FIRST_PASS.md)
```

## 🚀 Quick Start

저장소를 clone한 뒤 최종 시연 코드가 담긴 `woo/field-v46-unified` 브랜치로 전환한다(기존 clone을 갱신할 때는 먼저 `git fetch origin`을 실행한다).

```bash
git clone https://github.com/turtlebot-KookminProject/turtlebot.git
cd turtlebot
git checkout woo/field-v46-unified   # final code used in the 2026-12-15 demonstration
```

설치와 실행은 [`woo_solution/README.md`](woo_solution/README.md)의 설치·실행 절과 [`REAL_ROBOT_TEST.md`](REAL_ROBOT_TEST.md)를 따른다.

## 🔒 저장소에 넣은 것과 뺀 것

| 저장소에 넣은 것 | 저장소에서 뺀 것 |
|---|---|
| 팀원별 탐색 코드 (`team_solution/`, `woo_solution/`, `seongmin_solution/`, `kwon_solution/`, `ryeol_solution/`) | 원본 실행 기록·영상 (로컬 `seongmin_solution/results`에만 보존) |
| 설정 파일 (Fast DDS 유선 설정, Gazebo 스튜디오, macOS pixi 설정) | 2026-11-28 실기 원본 mcap 7개와 `20261128_raw_frames_npy_png.tar.zst` (릴리스 `field-runs-20261128-raw` 자산) |
| 실기 기록 일부(`*/field_runs/`)와 문서 | 2026-12-15 수업 시연 실행 기록 (저장소에 없음) |
| | 로컬 빌드 산출물과 `.gitignore` 제외 파일 (`seongmin_solution/ros2_ws/build/`, `install/`, `log/`, `.venv/`, `.env`, macOS `libnano.so`·`libnano.dylib`) |

## ⚠️ 한계

- `main` 브랜치에는 2026-12-15 최종 시연 코드(`woo/field-v46-unified`)가 없다.
- SIL·VM 시뮬레이션 결과는 실기 결과가 아니다. 각 폴더 README가 실기 검증 범위를 따로 적는다. `kwon_solution` 개선안 역시 실물 주행은 검증하지 않았다.
- 실기에는 마커 정답 좌표가 없어 절대 위치 오차는 재지 않았다.
- `woo_solution/README_ko.md`는 2026-11-19 기준 문서여서 일부 수치가 옛 값이다([`woo_solution/README.md`](woo_solution/README.md)에 명시).

## 📚 출처와 라이선스

- 8조 팀 프로젝트(국민대학교 2026년 2학기 「운영체제의 실제」)다. 각 폴더 README가 해당 접근과 기록을 설명한다.
- `*/ws_src/autopilot_package`는 공개 저장소 [LuigiVan01/Exploration_TargetLocalisation](https://github.com/LuigiVan01/Exploration_TargetLocalisation)의 `autopilot_package`에서 출발했으며 폴더 안에 Apache-2.0 LICENSE가 있다(예: [`team_solution/ws_src/autopilot_package/LICENSE`](team_solution/ws_src/autopilot_package/LICENSE)).
- `woo_solution/demo/mac_aruco/`에는 MIT [`LICENSE`](woo_solution/demo/mac_aruco/LICENSE)(저작권 Rafael Muñoz Salinas)가 들어 있다.
- `seongmin_solution/ros2_ws/src/osp_exploration/`에는 Apache-2.0 [`LICENSE`](seongmin_solution/ros2_ws/src/osp_exploration/LICENSE)가 있다.
- 저장소 루트에는 LICENSE 파일이 없다(License: not specified). 과제 안내 PDF(`seongmin_solution/OSP_final_project.pdf`)는 수업 자료다.

## 👤 Author

관리: [@mrpc2003](https://github.com/mrpc2003). 팀 프로젝트이며 폴더별 작성 내용은 각 폴더 README를 따른다.

<div align="center">

<sub>2026-11-18부터 공개 중인 8조 팀 프로젝트 저장소 — main에 팀원별 폴더를 두고 최종 시연 코드는 woo/field-v46-unified에 보관했다.</sub>

</div>
