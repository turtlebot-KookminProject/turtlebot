"""Reproduce prlctl exec's argument joining, using a local shell and a guest fixture."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from mac_bridge import vm_command


class GuestCommandTest(unittest.TestCase):
    def test_guest_shell_round_trip(self):
        with tempfile.TemporaryDirectory(prefix="jepa guest ") as directory:
            home = Path(directory)
            default = home / "tb4_demo/macos/jepa_view/vm_bridge.sh"
            default.parent.mkdir(parents=True)
            override = home / "alternate '$(echo wrong)' ; starter.sh"
            starter = """printf '%s\\n' "$TB4_JEPA_RGB_TOPIC" "$1" "$2" """
            for path in (default, override):
                path.write_text(starter)
            user = "guest 'name'; $value"
            topic = "/camera/$(echo expanded); echo unexpected 'end'"
            vm = "VM with spaces & punctuation"
            env = {"TB4_JEPA_VM": vm, "TB4_JEPA_VM_USER": user, "TB4_JEPA_RGB_TOPIC": topic}
            for path in (None, override):
                with self.subTest(starter=path):
                    if path is not None:
                        env["TB4_JEPA_VM_SCRIPT"] = str(path)
                    with patch.dict(os.environ, env, clear=True):
                        cmd = vm_command(simulation=True, always=True)
                    self.assertEqual(cmd[:4], ["prlctl", "exec", vm, "/usr/sbin/runuser"])
                    # Stand in for runuser. Everything after argv[3] reaches the same
                    # shell parser used by Parallels, including env, bash -c and flags.
                    runuser = """
                        runuser() {
                            [ "$1" = -u ] && [ "$2" = "$TEST_USER" ] && [ "$3" = -- ] || exit 2
                            shift 3
                            exec "$@"
                        }
                    """
                    proc = subprocess.run(["sh", "-c", runuser + "\nrunuser " + " ".join(cmd[4:])],
                                          env={"PATH": os.defpath, "HOME": directory, "TEST_USER": user},
                                          check=True, capture_output=True, text=True)
                    self.assertEqual(proc.stdout.splitlines(), [topic, "--simulation", "--always"])


if __name__ == "__main__":
    unittest.main()
