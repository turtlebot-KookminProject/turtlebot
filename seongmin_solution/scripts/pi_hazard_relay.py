#!/usr/bin/env python3
"""Leased Pi-side relay forwarding Create 3 /_do_not_use/hazard_detection to /hazard_detection."""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

SSH = [
    'ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
    '-o', 'ConnectTimeout=3', '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2',
    '-o', 'HostName=192.168.185.3', 'tb4',
]

PI_RELAY_SCRIPT = r"""
import json
import os
import select
import signal
import sys
import time

import rclpy
from irobot_create_msgs.msg import HazardDetectionVector
from rclpy.qos import qos_profile_sensor_data as qos

SOURCE_TOPIC = '/_do_not_use/hazard_detection'
TARGET_TOPIC = sys.argv[1] if len(sys.argv) > 1 else '/hazard_detection'


def emit(event, **fields):
    print(json.dumps(dict(time=time.time(), event=event, **fields)), flush=True)


def main():
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    rclpy.init()
    node = rclpy.create_node(
        f'seongmin_hazard_relay_{os.getpid()}',
        enable_rosout=False,
        start_parameter_services=False,
    )
    pub = node.create_publisher(HazardDetectionVector, TARGET_TOPIC, qos)
    forwarded = 0

    def on_hazard(msg):
        nonlocal forwarded
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        rx_ns = time.time_ns()
        if stamp_ns == 0 or (-250_000_000 <= (rx_ns - stamp_ns) <= 1_000_000_000):
            pub.publish(msg)
            forwarded += 1
            if forwarded == 1:
                emit('hazard_relay_first_msg', target=TARGET_TOPIC, count=len(msg.detections))

    node.create_subscription(HazardDetectionVector, SOURCE_TOPIC, on_hazard, qos)
    emit('hazard_relay_ready', source=SOURCE_TOPIC, target=TARGET_TOPIC)

    stdin_fd = sys.stdin.fileno()
    last_ping = time.monotonic()
    try:
        while rclpy.ok() and not stopping:
            rclpy.spin_once(node, timeout_sec=0.05)
            rlist, _, _ = select.select([stdin_fd], [], [], 0.1)
            now = time.monotonic()
            if rlist:
                chunk = os.read(stdin_fd, 256)
                if not chunk:
                    break
                last_ping = now
            if now - last_ping > 10.0:
                emit('hazard_relay_timeout')
                break
    finally:
        emit('hazard_relay_stop', forwarded=forwarded)
        try:
            node.destroy_node()
        except Exception:
            pass
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log_dir', type=Path)
    ap.add_argument('--target-topic', default='/hazard_detection')
    ap.add_argument('--peer-ip', default=os.environ.get('TB4_HOST_IP', '192.168.185.5'))
    args = ap.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_dir / 'pi_hazard_relay.log'

    remote_cmd = (
        'source /etc/turtlebot4/setup.bash && '
        f'export ROS_STATIC_PEERS="192.168.186.2;{args.peer_ip}" && '
        'exec python3 -u -c ' + shlex.quote(PI_RELAY_SCRIPT) + ' ' + shlex.quote(args.target_topic)
    )

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    proc = None
    next_connect = 0.0
    next_ping = 0.0

    with log_path.open('a', buffering=1) as log:
        log.write(json.dumps({'time': time.time(), 'event': 'runner_start', 'target': args.target_topic}) + '\n')
        try:
            while not stopping:
                now = time.monotonic()
                if proc is None and now >= next_connect:
                    proc = subprocess.Popen(
                        [*SSH, remote_cmd],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        bufsize=0,
                    )
                    os.set_blocking(proc.stdout.fileno(), False)
                    next_ping = now
                    log.write(json.dumps({'time': time.time(), 'event': 'ssh_connected'}) + '\n')
                if proc is not None:
                    while True:
                        try:
                            data = os.read(proc.stdout.fileno(), 4096)
                        except BlockingIOError:
                            break
                        except OSError:
                            data = b''
                        if not data:
                            break
                        log.write(data.decode('utf-8', errors='replace'))
                    rc = proc.poll()
                    if rc is not None:
                        log.write(json.dumps({'time': time.time(), 'event': 'ssh_exit', 'code': rc}) + '\n')
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass
                        proc = None
                        next_connect = now + 3.0
                    elif now >= next_ping:
                        try:
                            proc.stdin.write(b'.')
                            proc.stdin.flush()
                        except (BrokenPipeError, OSError):
                            pass
                        next_ping = now + 2.0
                time.sleep(0.1)
        finally:
            if proc is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
                deadline = time.monotonic() + 6.0
                while proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
            log.write(json.dumps({'time': time.time(), 'event': 'runner_stop'}) + '\n')


if __name__ == '__main__':
    main()
