import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import yaml

import robot_camera


HERE = Path(__file__).resolve().parent


class Profiles(unittest.TestCase):
    def test_profile_defaults_and_alignment(self):
        for res, width, height, quality in (("360", 640, 360, None), ("720", 640, 360, 80),
                                            ("1080", 1280, 720, 90)):
            with self.subTest(res=res):
                path = robot_camera.RGBD_PROFILES[res]
                params = yaml.safe_load(path.read_text())["/oakd"]["ros__parameters"]
                self.assertIs(params["camera"]["i_enable_ir"], False)
                self.assertEqual(params["camera"]["i_laser_dot_brightness"], 0)
                self.assertEqual(params["camera"]["i_floodlight_brightness"], 0)
                self.assertIs(params["pipeline_gen"]["i_enable_sync"], True)
                self.assertTrue(params["stereo"]["i_align_depth"])
                self.assertEqual(params["stereo"]["i_width"], width)
                self.assertEqual(params["stereo"]["i_height"], height)
                self.assertIs(params["stereo"]["i_output_disparity"], False)
                self.assertFalse(params["stereo"].get("i_low_bandwidth", False))
                self.assertFalse(params["stereo"].get("i_publish_compressed", False))
                for stream in ("rgb", "stereo"):
                    self.assertIs(params[stream]["i_synced"], True)
                for stream in ("rgb", "left", "right"):
                    self.assertEqual(params[stream]["i_fps"], 10.0 if res == "720" else 6.0)
                self.assertIs(params["rgb"]["i_low_bandwidth"], quality is not None)
                self.assertIs(params["rgb"].get("i_publish_compressed", False), quality is not None)
                self.assertEqual(params["rgb"].get("i_low_bandwidth_quality"), quality)

    def test_cli_and_env_precedence(self):
        cases = [
            ([], {}, "360", 0),
            ([], {"TB4_RGB_RES": "360", "TB4_IR_DOT": "0"}, "360", 0),
            (["--rgb-720p"], {"TB4_RGB_RES": "360", "TB4_IR_DOT": "450", "TB4_IR_EXTERNAL_POWER": "1"}, "720", 450),
            (["--rgb-360p", "--ir-dot", "1200"], {"TB4_IR_DOT": "bad", "TB4_IR_EXTERNAL_POWER": "1"}, "360", 1200),
            (["--rgb-res", "360", "--ir-dot", "0"], {"TB4_IR_DOT": "800"}, "360", 0),
        ]
        for args, env, res, ma in cases:
            with self.subTest(args=args, env=env):
                parsed = robot_camera.parse_args(["rgbd", *args], env)
                self.assertEqual((parsed.mode, parsed.rgb_res, parsed.ir_dot), ("rgbd", res, ma))
        self.assertEqual(robot_camera.parse_args(["default"], {"TB4_IR_DOT": "bad"}).mode, "default")

    def test_check_only_does_not_import_ros(self):
        with patch.dict(sys.modules, {"rclpy": None}), patch.dict(os.environ, clear=True):
            self.assertEqual(robot_camera.main(["--check-only", "rgbd", "--ir-dot", "0"]), 0)

    def test_positive_ir_requires_confirmed_external_power(self):
        for args, env in [(["rgbd", "--ir-dot", "200"], {}),
                          (["rgbd"], {"TB4_IR_DOT": "000200", "TB4_IR_EXTERNAL_POWER": "true"}),
                          (["rgbd", "--ir-dot", "200"], {"TB4_IR_FORCE": "1"})]:
            with self.subTest(args=args, env=env):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as raised:
                    robot_camera.parse_args(args, env)
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(stderr.getvalue().splitlines(), [robot_camera.IR_OVERCURRENT_WARNING])

    def test_invalid_options(self):
        cases = [
            (["rgbd"], {"TB4_RGB_RES": "bad"}),
            (["status", "--rgb-720p"], {}),
            (["default", "--ir-dot", "0"], {}),
        ]
        for value in ("", "-1", "1201", "1.5", "on", "9" * 5000):
            cases.append((["rgbd"], {"TB4_IR_DOT": value}))
            cases.append((["rgbd", "--ir-dot", value], {}))
        for value in ("1", "0001"):
            cases.append((["rgbd", "--ir-dot", value], {"TB4_IR_EXTERNAL_POWER": "1"}))
            cases.append((["rgbd"], {"TB4_IR_DOT": value, "TB4_IR_EXTERNAL_POWER": "1"}))
        for value in ("", "49", "96", "80.5", "bad"):
            cases.append((["rgbd"], {"TB4_RGB_JPEG_QUALITY": value}))
        for args, env in cases:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                robot_camera.parse_args(args, env)
            self.assertEqual(raised.exception.code, 2)


class CameraReload(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.epoch_path = self.home / "tb4_demo_wireless" / "sessions" / "camera_load_epoch"

    def run_camera(self, args, env=None, resolution="360", enabled=True, brightness=450,
                   fail_service=None, on_call=None, duplicate=False):
        class Service:
            Request = NS

        parameter_types = NS(PARAMETER_BOOL=1, PARAMETER_INTEGER=2, PARAMETER_DOUBLE=3, PARAMETER_STRING=4)
        node = NS(create_client=lambda srv, path: path, destroy_node=Mock())
        services = {
            "rclpy": NS(init=Mock(), create_node=Mock(return_value=node), try_shutdown=Mock()),
            "composition_interfaces.srv": NS(ListNodes=Service, LoadNode=Service, UnloadNode=Service),
            "std_srvs.srv": NS(Trigger=Service),
            "rcl_interfaces.srv": NS(GetParameters=Service),
            "rcl_interfaces.msg": NS(ParameterType=parameter_types, ParameterValue=NS, Parameter=NS),
        }
        calls = []

        def call(node, path, req, **kwargs):
            name = path.rsplit("/", 1)[1]
            calls.append((name, req))
            if on_call is not None:
                on_call(name)
            if name == "list_nodes":
                return NS(unique_ids=[7, 8] if duplicate else [7],
                          full_node_names=["/oakd", "/oakd"] if duplicate else ["/oakd"])
            if name == "get_parameters":
                if resolution is None:
                    raise RuntimeError("no parameter service")
                return NS(values=[NS(type=4, string_value="RGBD"), NS(type=2, integer_value=1 if resolution == "360" else 2),
                                  NS(type=2, integer_value=3), NS(type=1, bool_value=enabled),
                                  NS(type=2, integer_value=brightness) if brightness is not None else NS(type=0)])
            return NS(success=name != fail_service, error_message="", full_node_name="/oakd", unique_id=8)

        stdout, stderr = io.StringIO(), io.StringIO()
        test_env = {**(env or {}), "HOME": str(self.home)}
        with patch.dict(sys.modules, services), patch.dict(os.environ, test_env, clear=True), \
                patch.object(robot_camera, "call", side_effect=call), patch.object(robot_camera.time, "sleep"), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = robot_camera.main(args)
        return rc, stdout.getvalue(), stderr.getvalue(), calls

    def check_reload(self, args, size, ma, **kwargs):
        rc, stdout, _, calls = self.run_camera(args, **kwargs)
        self.assertEqual(rc, 0)
        self.assertIn(f"requested IR dot: {ma} mA", stdout)
        self.assertEqual([name for name, _ in calls[-2:]], ["unload_node", "load_node"])
        params = {param.name: param.value for param in calls[-1][1].parameters}
        self.assertEqual(params["stereo.i_height"].integer_value, 360)  # both colour sizes carry 640x360 depth
        self.assertEqual(params["stereo.i_width"].integer_value, 640)
        self.assertEqual(params["rgb.i_isp_num"].integer_value, 1 if size == 360 else 2)
        self.assertIs(params["camera.i_enable_ir"].bool_value, ma > 0)
        self.assertEqual(params["camera.i_laser_dot_brightness"].integer_value, ma)
        self.assertEqual(params["camera.i_floodlight_brightness"].integer_value, 0)

    def test_toggle_keeps_current_resolution(self):
        cases = [(360, 0, {"TB4_RGB_RES": "720", "TB4_IR_DOT": "800"}),
                 (720, 800, {"TB4_RGB_RES": "360", "TB4_IR_EXTERNAL_POWER": "1"})]
        for size, ma, env in cases:
            self.check_reload(["rgbd", "--rgb-res", "current", "--ir-dot", str(ma)], size, ma,
                              resolution=str(size), env=env)

    def test_toggle_refuses_unknown_resolution(self):
        rc, _, stderr, calls = self.run_camera(["rgbd", "--rgb-res", "current", "--ir-dot", "0"], resolution=None)
        self.assertEqual(rc, 2)
        self.assertIn("resolution unavailable", stderr)
        self.assertEqual([name for name, _ in calls], ["list_nodes", "get_parameters"])

    def test_resize_and_recover_guard_retained_ir(self):
        for args in (["rgbd", "--keep-current-ir", "--rgb-720p"], ["rgbd", "--keep-current-ir"]):
            with self.subTest(args=args):
                rc, _, stderr, calls = self.run_camera(args)
                self.assertEqual(rc, 2)
                self.assertEqual(stderr.splitlines(), [robot_camera.IR_OVERCURRENT_WARNING])
                self.assertEqual([name for name, _ in calls], ["list_nodes", "get_parameters"])
                self.assertFalse(self.epoch_path.exists())
        rc, _, _, calls = self.run_camera(["rgbd", "--keep-current-ir", "--rgb-720p"],
                                          env={"TB4_IR_EXTERNAL_POWER": "1"}, brightness=1)
        self.assertEqual(rc, 2)
        self.assertEqual([name for name, _ in calls], ["list_nodes", "get_parameters"])
        self.check_reload(["rgbd", "--keep-current-ir", "--rgb-720p"], 720, 2,
                          env={"TB4_IR_EXTERNAL_POWER": "1", "TB4_IR_DOT": "2"})
        self.check_reload(["rgbd", "--keep-current-ir", "--rgb-360p"], 360, 0, enabled=False)
        self.check_reload(["rgbd", "--keep-current-ir"], 360, 0,
                          env={"TB4_RGB_RES": "360", "TB4_IR_DOT": "0"}, resolution=None)
        self.check_reload(["rgbd", "--keep-current-ir"], 360, 0, resolution=None)

    def test_jpeg_quality_override_only_changes_compressed_rgb(self):
        for res, override, quality in (("720", None, 80), ("720", "50", 50), ("1080", "95", 95),
                                       ("360", "70", None)):
            with self.subTest(res=res, override=override):
                env = {"TB4_RGB_JPEG_QUALITY": override} if override is not None else {}
                rc, _, stderr, calls = self.run_camera(["rgbd", "--rgb-res", res], env=env)
                self.assertEqual(rc, 0, stderr)
                params = {p.name: p.value for p in calls[-1][1].parameters}
                self.assertIs(params["rgb.i_low_bandwidth"].bool_value, quality is not None)
                if quality is None:
                    self.assertNotIn("rgb.i_low_bandwidth_quality", params)
                else:
                    self.assertIs(params["rgb.i_publish_compressed"].bool_value, True)
                    self.assertEqual(params["rgb.i_low_bandwidth_quality"].integer_value, quality)
                self.assertNotIn("stereo.i_low_bandwidth_quality", params)

    def test_success_atomically_records_pre_load_epoch(self):
        self.epoch_path.parent.mkdir(parents=True)
        self.epoch_path.write_text("123\n")
        old_inode = self.epoch_path.stat().st_ino
        with patch.object(robot_camera.time, "time_ns", return_value=200_000_000_000) as clock:
            def on_call(name):
                if name == "unload_node":
                    clock.return_value = 300_012_345_678
                elif name == "load_node":
                    self.assertEqual(self.epoch_path.read_text(), "123\n")
                    clock.return_value = 400_000_000_000

            rc, _, stderr, _ = self.run_camera(["rgbd"], on_call=on_call)
        self.assertEqual(rc, 0, stderr)
        self.assertEqual(self.epoch_path.read_text(), "300.012345678\n")
        self.assertNotEqual(self.epoch_path.stat().st_ino, old_inode)
        self.assertEqual(list(self.epoch_path.parent.iterdir()), [self.epoch_path])

    def test_failed_load_and_status_leave_epoch_untouched(self):
        self.epoch_path.parent.mkdir(parents=True)
        self.epoch_path.write_text("123\n")
        for args, failure, expected in ((["rgbd"], "unload_node", 2), (["rgbd"], "load_node", 2),
                                        (["status"], None, 0)):
            with self.subTest(args=args, failure=failure):
                rc, _, _, _ = self.run_camera(args, fail_service=failure)
                self.assertEqual(rc, expected)
                self.assertEqual(self.epoch_path.read_text(), "123\n")

    def test_failed_epoch_replace_cleans_up_without_changing_previous_epoch(self):
        self.epoch_path.parent.mkdir(parents=True)
        self.epoch_path.write_text("123\n")
        with patch.object(Path, "replace", side_effect=PermissionError("test failure")):
            rc, _, stderr, _ = self.run_camera(["rgbd"])
        self.assertEqual(rc, 2)
        self.assertIn("camera loaded but camera_load_epoch could not be written", stderr)
        self.assertEqual(self.epoch_path.read_text(), "123\n")
        self.assertEqual(list(self.epoch_path.parent.iterdir()), [self.epoch_path])

    def test_camera_is_stopped_before_unload_and_failed_stop_aborts(self):
        rc, _, _, calls = self.run_camera(["rgbd"])
        self.assertEqual(rc, 0)
        names = [name for name, _ in calls]
        self.assertLess(names.index("stop_camera"), names.index("unload_node"))
        rc, _, stderr, calls = self.run_camera(["rgbd"], fail_service="stop_camera")
        self.assertEqual(rc, 2)
        self.assertIn("camera stop failed", stderr)
        self.assertNotIn("unload_node", [name for name, _ in calls])
        self.assertNotIn("load_node", [name for name, _ in calls])

    def test_duplicate_components_are_never_unloaded(self):
        for mode in ("status", "rgbd"):
            rc, _, stderr, calls = self.run_camera([mode], duplicate=True)
            self.assertEqual(rc, 3)
            self.assertIn("multiple /oakd", stderr)
            self.assertEqual([name for name, _ in calls], ["list_nodes"])

    def test_status_prints_actual_parameter_and_effective_ir(self):
        cases = [(True, 450, "450 mA"), (True, 1, "1200 mA"), (False, 800, "0 mA"), (True, None, "unknown")]
        for enabled, brightness, effective in cases:
            with self.subTest(enabled=enabled, brightness=brightness):
                rc, out, _, _ = self.run_camera(["status"], env={"TB4_IR_DOT": "1200"},
                                                enabled=enabled, brightness=brightness)
                self.assertEqual(rc, 0)
                self.assertIn(f"'i_laser_dot_brightness': {brightness}", out)
                self.assertIn(f"IR dot: {effective}", out)


class ShellCommands(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        stubs = Path(temporary.name)
        commands = {
            "python3": """if [[ ${1##*/} == robot_camera.py && $2 == --check-only ]]; then exec "$TEST_PYTHON" "$@"; fi
name=${1##*/}; printf 'python %s' "$name"; shift; printf ' %s' "$@"; echo
if [[ $name == camera_check.py ]]; then exit "${TEST_CAMERA_CHECK_RC:-0}"; fi""",
            "ssh": """
remote=${@: -1}
case "$remote" in
  *camera-status) printf '%s\n' "$TEST_STATUS"; exit "${TEST_STATUS_RC:-0}" ;;
  *robot_demo.bash*) printf 'ssh %s\n' "$remote"; exit "${TEST_REMOTE_RC:-0}" ;;
esac
""",
        }
        for name, body in commands.items():
            stub = stubs / name
            stub.write_text(f"#!/bin/bash\n{body}\n")
            stub.chmod(0o700)
        bash_env = stubs / "bash_env"
        bash_env.write_text("""
source() {
  case "$1" in
    /etc/turtlebot4/setup.bash) export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ;;
    /opt/ros/jazzy/setup.bash|*/demo_env.bash) ;;
    */improved_profile.bash|./improved_profile.bash) builtin source "$1" ;;
    *) return 1 ;;
  esac
}
mkdir() { :; }
timeout() { shift; "$@"; }
sleep() { :; }
who() { :; }
flock() { return "${TEST_LOCK_RC:-0}"; }
ps() {
  for ((i=0; i<${TEST_PROCESS_COUNT:-1}; i++)); do
    echo '/opt/ros/jazzy/lib/rclcpp_components/component_container --ros-args -r __node:=oakd_container'
  done
}
systemctl() { echo "systemctl $*"; return 1; }
systemd-run() { echo "systemd-run $*"; return 1; }
ros2() {
  if [[ $RMW_IMPLEMENTATION == rmw_cyclonedds_cpp ]]; then
    printf '%s\n' "$TEST_FOREIGN_NODE"
  else
    printf '%s\n' "${TEST_CONTAINER-/oakd_container}"
  fi
}
""")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("TB4_", "TEST_"))}
        self.env.update(TEST_PYTHON=sys.executable, BASH_ENV=str(bash_env), PATH=f"{stubs}:{os.environ['PATH']}")

    def run_shell(self, script, *args, **env):
        return subprocess.run(["bash", script, *args], cwd=HERE, env={**self.env, **env},
                              capture_output=True, text=True, timeout=5)

    def test_foreign_operator_refused_before_camera_or_bridges_change(self):
        for action in ("camera-ir-off", "camera-ir-on", "camera-recover"):
            with self.subTest(action=action):
                result = self.run_shell("robot_demo.bash", action, TEST_FOREIGN_NODE="/controller_server",
                                        TB4_IR_DOT="bad")
                self.assertEqual(result.returncode, 4)
                self.assertIn("another operator", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_robot_shell_selects_ir_and_resolution(self):
        cases = [
            ("camera-ir-off", {}, "rgbd --rgb-res current --ir-dot 0"),
            ("camera-ir-off", {"TB4_IR_DOT": "800"}, "rgbd --rgb-res current --ir-dot 0"),
            ("camera-ir-on", {"TB4_IR_EXTERNAL_POWER": "1", "TB4_IR_DOT": "650"}, "rgbd --rgb-res current --ir-dot 650"),
            ("camera-recover", {}, "rgbd --keep-current-ir"),
            ("camera-720", {}, "rgbd --keep-current-ir --rgb-res 720"),
            ("camera-360", {}, "rgbd --keep-current-ir --rgb-res 360"),
        ]
        for action, env, expected in cases:
            with self.subTest(action=action, env=env):
                result = self.run_shell("robot_demo.bash", action, **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"python robot_camera.py {expected}", result.stdout)
        result = self.run_shell("robot_demo.bash", "camera-ir-off", TEST_CONTAINER="")
        self.assertEqual(result.returncode, 3)
        self.assertIn("not discoverable", result.stderr)
        self.assertNotIn("systemd-run", result.stdout)
        result = self.run_shell("robot_demo.bash", "camera-recover", TB4_IR_DOT="1201")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")

    def test_camera_recovery_refuses_missing_or_duplicate_container(self):
        for count in ("0", "2"):
            result = self.run_shell("robot_demo.bash", "camera-recover", TEST_PROCESS_COUNT=count)
            self.assertEqual(result.returncode, 3, result.stderr)
            self.assertIn(f"found {count} OAK-D container processes", result.stderr)
            self.assertNotIn("python robot_camera.py", result.stdout)
            self.assertNotIn("systemd-run", result.stdout)

    def test_camera_recovery_never_spawns_on_discovery_failure(self):
        result = self.run_shell("robot_demo.bash", "camera-recover", TEST_CONTAINER="")
        self.assertEqual(result.returncode, 3)
        self.assertIn("not discoverable", result.stderr)
        self.assertNotIn("systemd-run", result.stdout)
        self.assertNotIn("python robot_camera.py", result.stdout)

    def test_camera_operation_rejects_concurrent_reconfiguration(self):
        result = self.run_shell("robot_demo.bash", "camera-720", TEST_LOCK_RC="1")
        self.assertEqual(result.returncode, 3)
        self.assertIn("another camera operation", result.stderr)
        self.assertNotIn("python robot_camera.py", result.stdout)

    def test_robot_shell_blocks_unforced_ir_before_recovery_actions(self):
        for action, env in (("camera-ir-on", {"TB4_IR_DOT": "200", "TB4_IR_FORCE": "1"}),
                            ("camera-ir-on", {"TB4_IR_DOT": "200", "TB4_IR_EXTERNAL_POWER": "yes"}),
                            ("camera-recover", {"TB4_IR_DOT": "000200"}),
                            ("camera-720", {"TB4_IR_DOT": "200"})):
            with self.subTest(action=action, env=env):
                result = self.run_shell("robot_demo.bash", action, **env)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertEqual(result.stderr.splitlines(), [robot_camera.IR_OVERCURRENT_WARNING])

    def test_on_requires_explicit_nonzero_unambiguous_brightness(self):
        for value in (None, "0", "0000", "1", "0001"):
            env = {"TB4_IR_EXTERNAL_POWER": "1"}
            if value is not None:
                env["TB4_IR_DOT"] = value
            with self.subTest(value=value):
                result = self.run_shell("robot_demo.bash", "camera-ir-on", **env)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")

    def test_session_forwards_settings_and_respects_refusal(self):
        result = self.run_shell("session.bash", "camera-ir-on", TB4_IR_DOT="50", TB4_IR_EXTERNAL_POWER="1")
        self.assertIn("ssh TB4_IR_DOT=50 TB4_IR_EXTERNAL_POWER=1 bash ", result.stdout)
        result = self.run_shell("session.bash", "camera-recover", TB4_RGB_RES="360", TB4_IR_DOT="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("ssh TB4_RGB_RES=360 TB4_IR_DOT=0 bash ", result.stdout)
        self.assertIn("tunnel camera: up", result.stdout)
        for action in ("camera-ir-off", "camera-ir-on"):
            result = self.run_shell("session.bash", action, TB4_RGB_RES="720", TB4_IR_DOT="425", TEST_REMOTE_RC="4")
            self.assertEqual(result.returncode, 4)
            self.assertIn(f"ssh TB4_IR_DOT=425 bash ~/tb4_demo_wireless/robot_demo.bash {action}", result.stdout)
            self.assertNotIn("tunnel", result.stdout)

    def test_improved_modes_share_settings_and_require_camera(self):
        import json
        import shlex

        with tempfile.TemporaryDirectory() as directory:
            demo = Path(directory)
            wireless = demo / "wireless"
            wireless.mkdir()
            session = wireless / "session.bash"
            session.write_text((HERE / "session.bash").read_text())
            (demo / "demo_env.bash").write_text("")
            (demo / "improved_profile.bash").write_text((HERE.parent / "improved_profile.bash").read_text())
            (demo / "cleanup.bash").write_text("echo CLEANUP-LAPTOP\n")
            runner = demo / "demo.sh"
            runner.write_text('#!/bin/bash\nprintf "PARAMS=%s\\nINFLATION=%s\\nARGS=%s\\n" "$TB4_AUTOPILOT_PARAMS" "$TB4_INFLATION_RADIUS" "$*"\n')
            runner.chmod(0o755)
            env = dict(self.env, TB4_SKIP_RESET="1")
            effective = []
            for mode in ("mission-improved", "mission-improved-dev", "mission-dev", "mission"):
                result = subprocess.run(["bash", str(session), mode], env=env,
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("python camera_check.py 15", result.stdout)
                out = result.stdout
                self.assertLess(out.index("CLEANUP-LAPTOP"), out.index("robot_demo.bash trim"))
                self.assertLess(out.index("robot_demo.bash trim"), out.index("python camera_check.py 15"))
                skipped = subprocess.run(["bash", str(session), mode], env={**env, "TB4_NO_CLEANUP": "1"},
                                         capture_output=True, text=True, timeout=5)
                self.assertNotIn("CLEANUP-LAPTOP", skipped.stdout)
                self.assertNotIn("robot_demo.bash trim", skipped.stdout)
                lines = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
                params = json.loads(lines["PARAMS"])
                args = shlex.split(lines["ARGS"])
                def last(flag):
                    return args[max(i for i, value in enumerate(args) if value == flag) + 1]
                effective.append((params, lines["INFLATION"], {f: last(f) for f in
                                  ("--speed", "--max-w", "--scan-w", "--targets", "--time-limit", "--view-rules")}))
                self.assertEqual("--dev-glass-guard" in args, mode in ("mission-improved-dev", "mission-dev"))
                failed = subprocess.run(["bash", str(session), mode],
                                        env={**env, "TEST_CAMERA_CHECK_RC": "2"},
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(failed.returncode, 3)
                self.assertNotIn("ARGS=", failed.stdout)
            self.assertEqual(effective[0], effective[1])
            self.assertEqual(effective[0], effective[2])
            self.assertEqual(effective[0], effective[3])
            params, radius, args = effective[0]
            self.assertTrue(params["tiered_seen"])
            self.assertEqual(params["scan_policy"], "sector")
            self.assertTrue(params["weave"])
            self.assertTrue(params["furniture_end_looks"])
            self.assertEqual(radius, "0.21")
            self.assertTrue(params['clutter_navigation'])
            self.assertEqual(args["--speed"], "0.30")
            self.assertEqual(args["--targets"], "3")
            self.assertEqual(args["--view-rules"], "v13")

    def test_wired_modes_share_profile_except_glass(self):
        import json
        import shlex

        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            demo = home / "tb4_demo" / "demo"
            demo.mkdir(parents=True)
            (demo / "improved_profile.bash").write_text((HERE.parent / "improved_profile.bash").read_text())
            field = home / "field.sh"
            field.write_text((HERE.parent.parent / "field.sh").read_text())
            (demo / "cleanup.bash").write_text("echo CLEANUP-LAPTOP\n")
            runner = demo / "demo.sh"
            runner.write_text('#!/bin/bash\nif [[ $1 == preflight ]]; then echo READY; exit 0; fi\nprintf "PARAMS=%s\\nINFLATION=%s\\nARGS=%s\\n" "$TB4_AUTOPILOT_PARAMS" "$TB4_INFLATION_RADIUS" "$*"\n')
            runner.chmod(0o755)
            # macOS: field.sh starts nothing that uses ROS unless the wired address is on an interface.
            tools = home / "bin"
            tools.mkdir()
            ifconfig = tools / "ifconfig"
            ifconfig.write_text("#!/bin/bash\nprintf '\\tinet 192.168.185.5 netmask 0xffffff00\\n'\n")
            ifconfig.chmod(0o755)
            wired = {**self.env, "HOME": str(home), "TB4_NO_DASH": "1", "PATH": f"{tools}:{self.env['PATH']}"}
            profiles = []
            for mode in ("start-real", "start"):
                result = subprocess.run(["bash", str(field), mode], env=wired,
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertLess(result.stdout.index("CLEANUP-LAPTOP"), result.stdout.index("robot_demo.bash trim"))
                self.assertLess(result.stdout.index("robot_demo.bash trim"), result.stdout.index("ARGS="))
                lines = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
                args = shlex.split(lines["ARGS"])
                self.assertEqual("--dev-glass-guard" in args, mode == "start")
                self.assertIn("--record", args)  # post-run rosbag on every field run
                if "--dev-glass-guard" in args:
                    args.remove("--dev-glass-guard")
                profiles.append((json.loads(lines["PARAMS"]), lines["INFLATION"], args))
            self.assertEqual(profiles[0], profiles[1])
            self.assertEqual(profiles[0][1], "0.21")
            self.assertEqual((profiles[0][0]["seen_size_m"], profiles[0][0]["end_size_m"]), (0.05, 0.05))
            low_res = subprocess.run(["bash", str(field), "start-real"],
                                env={**wired, "TB4_RGB_RES": "360", "TB4_RESEARCH_PROFILE": ""},
                                capture_output=True, text=True, timeout=5)
            self.assertEqual(low_res.returncode, 0, low_res.stderr)
            params = json.loads(dict(line.split("=", 1) for line in low_res.stdout.splitlines() if "=" in line)["PARAMS"])
            self.assertEqual((params["seen_size_m"], params["end_size_m"]), (0.10, 0.10))
            if sys.platform == "darwin":
                # Without the wired address the macOS profile leaves no usable interface: refuse instead of starting.
                ifconfig.write_text("#!/bin/bash\nprintf '\\tinet 192.168.1.2 netmask 0xffffff00\\n'\n")
                refused = subprocess.run(["bash", str(field), "start-real"], env=wired, capture_output=True, text=True, timeout=5)
                self.assertEqual(refused.returncode, 3, refused.stderr)
                self.assertNotIn("ARGS=", refused.stdout)
                other = subprocess.run(["bash", str(field), "start-real"], env={**wired, "TB4_FASTDDS_PROFILE": str(home / "other.xml")},
                                       capture_output=True, text=True, timeout=5)
                self.assertEqual(other.returncode, 0, other.stderr)   # another profile: the guard does not apply

    def test_cam_check_labels_only_known_ir(self):
        for env, expected in [
            ({"TEST_STATUS": "status\nIR dot: 0 mA"}, "--ir-dot 0 "),
            ({"TEST_STATUS": "IR dot: 450 mA\nother output"}, "--ir-dot 450 "),
            ({"TEST_STATUS": "IR dot: unknown", "TB4_IR_DOT": "800"}, ""),
            ({"TEST_STATUS": "IR dot: 450 mA", "TEST_STATUS_RC": "1"}, ""),
            ({"TEST_STATUS": "IR dot: 450 mA", "TB4_CAM_SIL": "1"}, ""),
        ]:
            with self.subTest(env=env):
                result = self.run_shell("session.bash", "cam-check", "1", **env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, f"python camera_check.py {expected}1\n")
        for args in (("--compare", "a.json", "b.json"), ("1", "--ir-dot=600"), ("1", "--ir-dot", "600")):
            result = self.run_shell("session.bash", "cam-check", *args, TEST_STATUS="IR dot: 450 mA")
            self.assertEqual(result.stdout, f"python camera_check.py {' '.join(args)}\n")


if __name__ == "__main__":
    unittest.main()
