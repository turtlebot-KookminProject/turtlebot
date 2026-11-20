#!/usr/bin/env python3
"""Run Isaac Sim 5.1 + the Noble chroot ROS 2 Jazzy stack on milab_pro6000_dev.

Supports two modes without modifying outputs/tb4_isaac_exploration/:
  --mode demo : validates the new physical_robot/demo stack (demo_autopilot +
                demo_relay + no-backup Nav2) on Isaac Sim's physical robot &
                raytraced RGB-D camera, then runs evaluate_run.py.
  --mode v13  : runs the original osp_tb4/mission.launch.py (baseline/adaptive)
                exactly like scripts/run.py, using the Noble chroot for ROS 2.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

ISAAC_DIR = Path(os.path.abspath(__file__)).parent
DEMO_DIR = ISAAC_DIR.parent
PROJECT_BASE = DEMO_DIR.parents[1]
PROJECT_ROOT = PROJECT_BASE / "outputs" / "tb4_isaac_exploration"
DEFAULT_RUNTIME = Path("/workspace/mart_team2/tb4_isaac_20261116")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stop_group(proc: subprocess.Popen):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            return
    for sig, wait_s in ((signal.SIGTERM, 12.0), (signal.SIGKILL, 5.0)):
        try:
            proc.wait(timeout=wait_s)
            break
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def write_isaac_demo_params(out: Path, speed: float, max_w: float, noble_runner: Path):
    subprocess.run(
        [
            str(noble_runner),
            "/usr/bin/python3",
            str(DEMO_DIR / "make_params.py"),
            "--out",
            str(out),
            "--speed",
            str(speed),
            "--max-w",
            str(max_w),
        ],
        check=True,
    )
    nav = yaml.safe_load((out / "nav2_demo.yaml").read_text())
    for name, section in nav.items():
        p = section[name]["ros__parameters"] if name in ("local_costmap", "global_costmap") else section["ros__parameters"]
        p["use_sim_time"] = True
    (out / "nav2_isaac_demo.yaml").write_text(yaml.safe_dump(nav, sort_keys=False))

    slam = yaml.safe_load((PROJECT_ROOT / "config" / "slam.yaml").read_text())
    slam["slam_toolbox"]["ros__parameters"]["use_sim_time"] = True
    (out / "slam_isaac_demo.yaml").write_text(yaml.safe_dump(slam, sort_keys=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["demo", "v13"], default="demo")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--domain", type=int, default=74)
    ap.add_argument("--speed", type=float, default=0.25)
    ap.add_argument("--max-w", type=float, default=0.7)
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--world", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--real-time-factor", type=float, default=1.0)
    ap.add_argument("--wall-timeout", type=float, default=1800.0)
    ap.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME)
    ap.add_argument("--dashboard", action="store_true", help="serve the live dashboard on DEV loopback")
    ap.add_argument("--dashboard-port", type=int, default=8770)
    args = ap.parse_args()

    runtime = Path(os.path.abspath(args.runtime_dir))
    isaac_py = Path(os.environ.get("ISAAC_LAUNCHER") or runtime / "bin" / "isaac_python_pro6000.sh")
    noble_runner = runtime / "run_in_noble.sh"
    stamp = datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d_%H%M%S")
    out = Path(os.path.abspath(args.output)) if args.output else (PROJECT_BASE / "runs" / f"{args.mode}_{stamp}")
    out.mkdir(parents=True, exist_ok=False)

    fastdds = str(PROJECT_ROOT / "config" / "fastdds_local.xml")
    common_env = dict(
        os.environ,
        ROS_DOMAIN_ID=str(args.domain),
        RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
        ROS_LOCALHOST_ONLY="0",
        ROS_AUTOMATIC_DISCOVERY_RANGE="SYSTEM_DEFAULT",
        ROS_STATIC_PEERS="",
        FASTRTPS_DEFAULT_PROFILES_FILE=fastdds,
        ROS_LOG_DIR=str(out / "ros_logs"),
        PYTHONFAULTHANDLER="1",
    )
    common_env.pop("FASTDDS_BUILTIN_TRANSPORTS", None)

    if args.mode == "demo":
        write_isaac_demo_params(out, args.speed, args.max_w, noble_runner)

    manifest = {
        "mode": args.mode,
        "gpu": args.gpu,
        "domain": args.domain,
        "speed": args.speed,
        "max_w": args.max_w,
        "time_limit": args.time_limit,
        "world": os.path.abspath(args.world) if args.world else str(PROJECT_ROOT / "config" / "world.json"),
        "demo_sha256": {
            p.name: sha256_file(p)
            for p in sorted(DEMO_DIR.glob("*.py"))
        },
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2))

    procs = []
    logs = []
    signal.signal(signal.SIGTERM, lambda s, f: (_ for _ in ()).throw(KeyboardInterrupt()))

    def spawn(cmd, logname, extra_env=None):
        fh = (out / logname).open("w")
        logs.append(fh)
        env = dict(common_env, **(extra_env or {}))
        p = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(p)
        return p

    try:
        sim_cmd = [
            str(isaac_py),
            str(PROJECT_ROOT / "sim" / "run_sim.py"),
            "--headless",
            "--gpu",
            str(args.gpu),
            "--real-time-factor",
            str(args.real_time_factor),
            "--output",
            str(out),
        ]
        if args.world:
            sim_cmd += ["--world", os.path.abspath(args.world)]
        sim_env = {
            k: v
            for k, v in common_env.items()
            if k not in ("PYTHONPATH", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH", "LD_LIBRARY_PATH")
        }
        sim = spawn(sim_cmd, "sim.log", sim_env)
        print("Results:", out, flush=True)

        deadline = time.monotonic() + 180.0
        while not (out / "sim_ready").exists():
            if sim.poll() is not None:
                raise RuntimeError("Isaac Sim exited before sim_ready; inspect sim.log")
            if time.monotonic() > deadline:
                raise TimeoutError("Isaac Sim startup exceeded 180 s")
            time.sleep(0.5)

        dashboard = None
        if args.dashboard:
            dashboard = spawn([str(noble_runner), "/bin/bash", "-c",
                'source /opt/ros/jazzy/setup.bash && source ./install/setup.bash && exec python3 -u "$@"',
                "dashboard", str(DEMO_DIR / "demo_dashboard.py"), "--port", str(args.dashboard_port),
                "--run-link", str(out), "--camera", "/oakd/rgb/preview/image_raw",
                "--ros-args", "-p", "use_sim_time:=true"], "dashboard.log", {"NOBLE_CWD": str(PROJECT_ROOT)})
        if args.mode == "demo":
            ros_inner = (
                f"source /opt/ros/jazzy/setup.bash && source '{PROJECT_ROOT}/install/setup.bash' && "
                f"exec ros2 launch '{ISAAC_DIR}/isaac_demo.launch.py' "
                f"run_dir:='{out}' speed:={args.speed} max_angular:={args.max_w} "
                f"time_limit:={args.time_limit} autostart:=true"
            )
        else:
            ros_inner = (
                f"source /opt/ros/jazzy/setup.bash && source '{PROJECT_ROOT}/install/setup.bash' && "
                f"exec ros2 launch osp_tb4 mission.launch.py project_dir:='{PROJECT_ROOT}' "
                f"output_dir:='{out}' nav_params:='{PROJECT_ROOT}/config/nav2.yaml' "
                f"slam_params:='{PROJECT_ROOT}/config/slam.yaml' time_limit:={args.time_limit} "
                f"autostart:=true mission_mode:=adaptive"
            )
        launch = spawn([str(noble_runner), "/bin/bash", "-c", ros_inner], "ros.log", {"NOBLE_CWD": str(PROJECT_ROOT)})
        print(f"Isaac Sim ready; launched {args.mode} stack.", flush=True)

        startup = time.monotonic()
        started = False
        retried = False
        while True:
            if dashboard is not None and dashboard.poll() is not None:
                raise RuntimeError("Dashboard exited; inspect dashboard.log")
            if launch.poll() is not None or sim.poll() is not None:
                raise RuntimeError("Process exited unexpectedly; inspect sim.log / ros.log")
            status_file = out / "mission.json"
            nav_states = {}
            if status_file.exists():
                data = json.loads(status_file.read_text())
                nav_states = data.get("navigation_states", {})
                started = started or data.get("state") == "running"
                if data.get("state") == "finished":
                    print(json.dumps(data, indent=2), flush=True)
                    stop_deadline = time.monotonic() + 5.0
                    while not (out / "stop_ack.json").exists() and time.monotonic() < stop_deadline:
                        time.sleep(0.1)
                    time.sleep(0.3)
                    break
            nav_active = bool(nav_states) and all(v == 3 for v in nav_states.values())
            if not started and not nav_active and nav_states and time.monotonic() - startup > 40.0 and not retried:
                retried = True
                stop_group(launch)
                procs.remove(launch)
                (out / "ros.log").rename(out / "ros_startup_retry0.log")
                launch = spawn([str(noble_runner), "/bin/bash", "-c", ros_inner], "ros.log", {"NOBLE_CWD": str(PROJECT_ROOT)})
                startup = time.monotonic()
                continue
            if not started and time.monotonic() - startup > 120.0:
                raise RuntimeError("Mission did not start within 120 s; inspect ros.log")
            if time.monotonic() - startup > args.wall_timeout:
                raise RuntimeError("Wall-clock watchdog expired")
            time.sleep(0.5)
    finally:
        for p in reversed(procs):
            stop_group(p)
        for fh in logs:
            fh.close()

    eval_rc = subprocess.call(
        [
            str(noble_runner),
            "/bin/bash",
            "-c",
            f"source /opt/ros/jazzy/setup.bash && python3 '{PROJECT_ROOT}/scripts/evaluate_run.py' '{out}' --require-all",
        ],
        env=dict(common_env, NOBLE_CWD=str(PROJECT_ROOT)),
    )
    return eval_rc


if __name__ == "__main__":
    sys.exit(main())
