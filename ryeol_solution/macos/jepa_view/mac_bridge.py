"""Run the Mac MPS worker and relay capture-stamped requests from a Parallels guest."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
VM_ENV = ("TB4_JEPA_VM_SCRIPT", "TB4_JEPA_ROS_ENV", "TB4_DEMO_PYTHON", "TB4_WS",
          "TB4_DOMAIN", "TB4_RMW", "TB4_DISCOVERY_RANGE", "TB4_STATIC_PEERS",
          "TB4_FASTDDS_PROFILE", "TB4_CYCLONEDDS_URI", "TB4_JEPA_RGB_TOPIC",
          "TB4_JEPA_DEPTH_TOPIC", "TB4_JEPA_INFO_TOPIC", "TB4_JEPA_USE_SIM_TIME")


def vm_command(simulation, always):
    vm = os.environ.get("TB4_JEPA_VM", "ROS 2 Jazzy Desktop 24.04")
    user = os.environ.get("TB4_JEPA_VM_USER", "ros")
    env = [f"{key}={os.environ[key]}" for key in VM_ENV if key in os.environ]
    # Expand HOME in the guest after runuser switches to the ROS account.
    starter = 'exec bash "${TB4_JEPA_VM_SCRIPT:-$HOME/tb4_demo/macos/jepa_view/vm_bridge.sh}" "$@"'
    guest = ["/usr/sbin/runuser", "-u", user, "--", "env", *env,
             "bash", "-c", starter, "vm_bridge"]
    if simulation:
        guest.append("--simulation")
    if always:
        guest.append("--always")
    # prlctl joins the guest arguments into a single guest-shell command.
    return ["prlctl", "exec", vm, *(shlex.quote(arg) for arg in guest)]


@contextmanager
def child(command, env=None):
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, bufsize=1, env=env)
    try:
        yield process
    finally:
        # EOF lets the guest executor and worker exit even if the relay is interrupted.
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        process.stdout.close()
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def read_worker(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError("MPS worker exited before sending a response")
    return json.loads(line)


def send(stream, value):
    stream.write(json.dumps(value, allow_nan=False) + "\n")
    stream.flush()


def relay(worker, bridge):
    for line in bridge.stdout:
        if not line.startswith("TB4_PACKET "):
            print(line.rstrip(), file=sys.stderr, flush=True)
            continue
        packet = json.loads(line.removeprefix("TB4_PACKET "))
        started = time.monotonic()
        send(worker.stdin, {"clip": packet.pop("clip")})
        reply = read_worker(worker)
        reply.update(packet, round_trip_s=time.monotonic() - started)
        send(bridge.stdin, reply)
        print(json.dumps(reply, allow_nan=False), flush=True)
    if bridge.wait() != 0:
        raise RuntimeError("VM ROS bridge exited unsuccessfully")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation", action="store_true", help="use VM-local ROS discovery")
    parser.add_argument("--always", action="store_true", help="also sample periodically for diagnostics")
    args = parser.parse_args()
    python = os.environ.get("TB4_JEPA_PYTHON", sys.executable)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    with child([python, "-B", "-u", str(HERE / "jepa_worker.py")], env=env) as worker:
        if read_worker(worker).get("ready") is not True:
            raise RuntimeError("MPS worker initialization failed")
        print("V-JEPA MPS ready", file=sys.stderr, flush=True)
        with child(vm_command(args.simulation, args.always)) as bridge:
            relay(worker, bridge)


if __name__ == "__main__":
    main()
