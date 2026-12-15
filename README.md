English | [한국어](README.ko.md)

<div align="center">

# 🐢 TurtleBot4 Project

### Autonomous SLAM mapping and ArUco marker search on TurtleBot 4 without a prior map

*Final team project for Kookmin University's 2026 Fall course 「운영체제의 실제」 (Practical Operating Systems), Team 8. Public since 2026-11-18, this repository holds per-member exploration folders on main and the final 2026-12-15 demonstration code on branch woo/field-v46-unified.*

<p>
  <img src="https://img.shields.io/badge/ROS_2-Jazzy-22314E?style=for-the-badge&logo=ros&logoColor=white" alt="ROS 2 Jazzy" />
  <img src="https://img.shields.io/badge/Ubuntu-24.04-E95420?style=for-the-badge&logo=ubuntu&logoColor=white" alt="Ubuntu 24.04" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/OpenCV-ArUco-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV ArUco" />
  <img src="https://img.shields.io/badge/Gazebo-Harmonic-E86E34?style=for-the-badge" alt="Gazebo Harmonic" />
</p>

<p>
  <img src="https://img.shields.io/badge/Course-Practical_OS_2026_Fall-1F4E79?style=flat-square" alt="Course: Practical OS 2026 Fall" />
  <img src="https://img.shields.io/badge/Team-8-365F91?style=flat-square" alt="Team 8" />
  <img src="https://img.shields.io/badge/Field_runs-20%2F33_%C2%B7_all_3_markers_%C2%B7_11--27~12--14-2E7D32?style=flat-square" alt="Field runs 20/33, all 3 markers, 11-27 to 12-14" />
  <img src="https://img.shields.io/badge/License-Not_specified-lightgrey?style=flat-square" alt="License not specified" />
</p>

</div>

---

## 📑 Table of Contents

- [🧭 About](#-about)
- [🗂 Solutions](#-solutions)
- [🌿 Branches and Releases](#-branches-and-releases)
- [🎯 Results](#-results)
- [🛠 Tech Stack](#-tech-stack)
- [🗂 Project Structure](#-project-structure)
- [🚀 Quick Start](#-quick-start)
- [🔒 What Is (Not) in Git](#-what-is-not-in-git)
- [⚠️ Limitations](#️-limitations)
- [📚 Attribution and License](#-attribution-and-license)
- [👤 Author](#-author)

## 🧭 About

This is the Team 8 final project repository for Kookmin University's 2026 Fall (second-semester) course 「운영체제의 실제」 (Practical Operating Systems). The task asks a TurtleBot 4 to build a map while exploring an undisclosed studio without a prior map, find 3 ArUco markers whose IDs and sizes are not disclosed in advance, and mark and save their locations on the map within a 600-second time limit.

The team started from a shared baseline implementation (`team_solution`), tested exploration methods in parallel across member folders (`woo_solution`, `seongmin_solution`, `kwon_solution`, `ryeol_solution`), and integrated `woo_solution` as the final real-robot codebase. The `main` branch holds this index of member folders, while the final code used in the `2026-12-15` demonstration lives on branch `woo/field-v46-unified`.

## 🗂 Solutions

| Folder | Configuration | Real-robot / Run Guide |
|---|---|---|
| [team_solution](team_solution/) | Teammate policy: NavFn · RPP, concurrent SLAM and camera exploration, real-robot guard | [Teammate run guide](REAL_ROBOT_TEST.md#팀원-policy) |
| [woo_solution](woo_solution/) | Improved teammate policy (as of 2026-11-27): 0.306 m/s · 0.40 rad/s, 720p RGB + 360p aligned depth, IPPE-Square · Cauchy-IRLS marker estimation, Geodesic Frontier TSP + vectorized visibility search, improved web dashboard. Server and VM paired SIL verified; latest SOTA updates pending next real-robot run | [Improved run guide](woo_solution/README.md#실행) |
| [seongmin_solution](seongmin_solution/) | Our policy: mapping-then-search, frontal RGB capture, Gazebo comparison experiments | [Our run guide](REAL_ROBOT_TEST.md#우리-policy) |
| [kwon_solution](kwon_solution/) | Based on `woo_solution` `d6ad755`. Jointly considers the path to a frontier and camera viewpoints, picking the viewpoint within 2.5 m extra travel that maximizes newly observable area / (1 + extra travel distance). Real-robot driving of this modification was not verified | [kwon_solution/README.md](kwon_solution/README.md) |
| [ryeol_solution](ryeol_solution/) | First-pass observation. While moving, searches within 1.5 m ahead along Nav2 `/plan` for a more frontal viewpoint, stops, and rotates up to 135°. Enabled by default and can be disabled via `first_pass_observation` | [ryeol_solution/FIRST_PASS.md](ryeol_solution/FIRST_PASS.md) |

The `woo_solution` description above reflects its status as of `2026-11-27`. Later development field runs (`2026-11-27` to `2026-12-14`), the `2026-12-15` demonstration, and the final code branch are recorded in [Branches and Releases](#-branches-and-releases) and [Results](#-results).

[Step-by-step real-robot test guide](REAL_ROBOT_TEST.md). Do not run two policies at the same time. Because `woo_solution` installs to the same location (`~/tb4_demo`) as `team_solution`, install and use only one of them. Raw run records and videos are kept locally in `seongmin_solution/results` and are not included in Git. Paths in older logs may reflect the directory layout at the time of execution.

## 🌿 Branches and Releases

The final demonstration code was not merged into `main`. To use the final code, run `git fetch origin` and then `git checkout woo/field-v46-unified`.

| Branch | Commit | Contents |
|---|---|---|
| `main` | `399015f` | This index and all member folders; `woo_solution` as of `2026-12-02` (field records through `2026-11-28`) |
| `woo/field-v46-unified` | `f3196aa` (`2026-12-15`) | Final code used in the `2026-12-15` demonstration |
| `woo/field-v46-mac-console` | `a11012f` (`2026-12-15`) | Two-pane macOS operation console (`woo_solution/demo/mac_console_v46/`) |
| `woo/field-runs-20261212pm-20261214` | `789e992` | Field run records from `2026-12-12` afternoon and `2026-12-14` |
| `woo/field-v45-unified` | `c422ebc` | `v45` unified field integration |
| `woo/field-test-20261212-clean-rp40` | `9eb05c0` | `2026-12-12` field test build |
| `ryeol/first-pass-observation` | `48c668c` | Original first-pass observation branch |

On `2026-12-16`, one commit that only pixelates people in field-run camera images was added on top of each `woo/*` branch above (for example `a7e556b` on `woo/field-v46-unified`). The commits listed in the table are the code commits and are unchanged.

Release `field-runs-20261128-raw` (`2026-12-02`) contains 7 raw mcap files from the `2026-11-28` field runs and `20261128_raw_frames_npy_png.tar.zst`. The mcap files carry no camera image topics. People visible in 26 PNG frames of the archive were pixelated on `2026-12-16`, and `woo_solution/field_runs/20261128/raw_frames_manifest.json` describes the current archive.

## 🎯 Results

Each row below belongs strictly to its stated scope and must not be read interchangeably.

| Scope | Condition | Result | Source |
|---|---|---|---|
| Development field runs (`woo_solution`) | `2026-11-27` to `2026-12-14` | **20/33** runs confirmed all 3 markers (`11-27` `0/5`, `11-28` `4/7`, `12-12` `14/16`, `12-14` `2/5`) | `woo_solution/field_runs/20261214/handoff/MASTER_REVIEW_KO.md` on `woo/field-runs-20261212pm-20261214` |
| Paired SIL simulation (server) | `2026-11-27`, 14 server worlds | **9/14 → 12/14** completed (simulation only, not a real-robot result) | [`woo_solution/README.md`](woo_solution/README.md) |
| Class demonstration (`woo/field-v46-unified`) | `2026-12-15`, 2 attempts (run records not in repo) | Run 1 confirmed 2 markers and ended at the 600 s limit (`600.13 s`). Run 2 confirmed 1 marker at `26.4 s` and the recording cut off at about `224 s`, leaving no final map or marker list. Neither attempt confirmed all 3 markers | None stored in Git |

## 🛠 Tech Stack

| Layer | Technologies |
|---|---|
| Robot & Sensors | TurtleBot 4 (Create 3 base), OAK-D RGB-D camera, LiDAR |
| OS & Middleware | Ubuntu 24.04, ROS 2 Jazzy, Fast DDS (`fastdds_wired_peers.xml` wired setup) |
| Mapping & Navigation | SLAM Toolbox, Nav2 |
| Vision & Computation | Python, OpenCV ArUco (`python3-opencv`, `cv_bridge`), NumPy, SciPy |
| Simulation & macOS Environment | Gazebo Harmonic (`seongmin_solution`), pixi (`woo_solution/macos/`) |

## 🗂 Project Structure

```text
.
├── README.md / README.ko.md
├── REAL_ROBOT_TEST.md        # real-robot test guide (team / our policy)
├── team_solution/            # common baseline: NavFn·RPP, SLAM + camera exploration
├── woo_solution/             # improved field solution (final code on woo/field-v46-unified)
│   ├── demo/                 # run scripts, dashboard, SIL
│   ├── ws_src/               # ROS packages osp_tb4, autopilot_package
│   ├── field_runs/           # field run records
│   ├── macos/                # macOS environment
│   ├── field.sh              # field run helper
│   └── RUNBOOK_wired.md      # wired field runbook
├── seongmin_solution/        # mapping-then-search policy, Gazebo experiments
│   ├── ros2_ws/              # ROS 2 package osp_exploration
│   ├── kookmin_gazebo/       # Gazebo studio
│   └── SOTA.md
├── kwon_solution/            # detour-budget viewpoint selection (based on woo_solution d6ad755)
└── ryeol_solution/           # first-pass observation (FIRST_PASS.md)
```

## 🚀 Quick Start

Clone the repository and switch to `woo/field-v46-unified` for the final demonstration code (run `git fetch origin` first if updating an existing clone):

```bash
git clone https://github.com/turtlebot-KookminProject/turtlebot.git
cd turtlebot
git checkout woo/field-v46-unified   # final code used in the 2026-12-15 demonstration
```

Follow the installation and execution sections of [`woo_solution/README.md`](woo_solution/README.md) together with [`REAL_ROBOT_TEST.md`](REAL_ROBOT_TEST.md) to set up and run the stack.

## 🔒 What Is (Not) in Git

| Tracked in Git | Excluded from Git |
|---|---|
| Per-member exploration code (`team_solution/`, `woo_solution/`, `seongmin_solution/`, `kwon_solution/`, `ryeol_solution/`) | Raw run records and videos (preserved locally in `seongmin_solution/results` only) |
| Configuration files (Fast DDS wired setup, Gazebo studio, macOS pixi config) | Raw `2026-11-28` mcap recordings (7 files) and `20261128_raw_frames_npy_png.tar.zst` (hosted as release `field-runs-20261128-raw`) |
| Selected field run records (`*/field_runs/`) and documentation | `2026-12-15` class demonstration execution logs (not stored in the repository) |
| | Local build outputs and `.gitignore` exclusions (`seongmin_solution/ros2_ws/build/`, `install/`, `log/`, `.venv/`, `.env`, macOS `libnano.so` / `libnano.dylib`) |

## ⚠️ Limitations

- The `main` branch does not hold the final `2026-12-15` demonstration code (`woo/field-v46-unified`).
- SIL and VM simulation results are not real-robot field results. Each folder's README states the hardware verification scope separately; in particular, real-robot driving of the modified policy in `kwon_solution` was not verified.
- Field runs did not have ground-truth marker coordinates, so absolute marker localization error was not measured on the real robot.
- `woo_solution/README_ko.md` reflects the `2026-11-19` state and still lists older numbers, as noted in [`woo_solution/README.md`](woo_solution/README.md).

## 📚 Attribution and License

- Team project by Team 8 (Kookmin University, 2026 Fall 「운영체제의 실제」). Each folder's README describes its approach and records.
- `*/ws_src/autopilot_package` originated from `autopilot_package` in [LuigiVan01/Exploration_TargetLocalisation](https://github.com/LuigiVan01/Exploration_TargetLocalisation) and includes an Apache-2.0 `LICENSE` inside the folder (for example, [`team_solution/ws_src/autopilot_package/LICENSE`](team_solution/ws_src/autopilot_package/LICENSE)).
- `woo_solution/demo/mac_aruco/` contains an MIT [`LICENSE`](woo_solution/demo/mac_aruco/LICENSE) (copyright Rafael Muñoz Salinas).
- `seongmin_solution/ros2_ws/src/osp_exploration/` contains an Apache-2.0 [`LICENSE`](seongmin_solution/ros2_ws/src/osp_exploration/LICENSE).
- The repository root has no `LICENSE` file (license: not specified). The assignment handout PDF (`seongmin_solution/OSP_final_project.pdf`) is course material.

## 👤 Author

Maintained by [@mrpc2003](https://github.com/mrpc2003). This is a team project, and per-folder authorship and contributions follow each folder's README.

<div align="center">

<sub>Public since 2026-11-18 — member exploration folders on main and final demonstration code on woo/field-v46-unified.</sub>

</div>
