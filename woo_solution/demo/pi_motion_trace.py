"""Read the Pi's command relay and Create 3 feedback during a wired field run."""
import argparse
import fcntl
import json
import math
import os
import re
import select
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from statistics import median

LIMIT_REACHED = 42
DEFAULT_MAX_BYTES = 256 * 1024 * 1024


def trace_limits(seconds=None, max_bytes=None):
    seconds = float(os.environ.get('TB4_TRACE_MAX_SECONDS', '1800') if seconds is None else seconds)
    max_bytes = int(os.environ.get('TB4_TRACE_MAX_BYTES', DEFAULT_MAX_BYTES) if max_bytes is None else max_bytes)
    if not math.isfinite(seconds) or seconds <= 0 or max_bytes <= 0:
        raise ValueError('trace limits must be finite and positive')
    return seconds, max_bytes


def session_deadline(marker, seconds):
    """Persist both clocks so reconnecting cannot grant another full interval."""
    now = time.monotonic()
    wall = time.time_ns()
    try:
        start_file = marker.open('x')
    except FileExistsError:
        deadline, wall_ns = marker.read_text().split()
        return min(float(deadline), now + (int(wall_ns) - wall) / 1e9, now + seconds)
    with start_file:
        start_file.write(f'{now + seconds} {wall + int(seconds * 1e9)}\n')
    return now + seconds


def completion_marker(run):
    token = os.environ.get('TB4_TEARDOWN_SESSION', '')
    if re.fullmatch('[a-f0-9]{32}', token):
        return run / ('.auto_stop_' + token + '.done')
    return None


def flush_stdout(fd, pending):
    """A stalled SSH pipe must never stall the lease or prevent local capture."""
    if pending:
        try:
            return pending[os.write(fd, pending):]
        except BlockingIOError:
            pass
    return pending


TOPICS = {
    'input': '/cmd_vel', 'forwarded': '/_do_not_use/cmd_vel_stamped',
    'unstamped': '/_do_not_use/cmd_vel', 'wheels': '/wheel_status', 'odom': '/odom',
    'hazards': '/_do_not_use/hazard_detection', 'stop': '/_do_not_use/stop_status',
}


def status(rows, start_ns, end_ns):
    """Describe simultaneous evidence over a full second. An empty channel is unknown."""
    def covered(key):
        series = rows.get(key, [])
        times = [r[0] for r in series]
        stamps = [r[1] for r in series]
        return (len(times) >= 5 and end_ns - start_ns >= 800_000_000
                and len(set(stamps)) == len(stamps) and all(stamps)
                and all(0 <= b-a <= 220_000_000 for a, b in
                        zip([start_ns, *times], [*times, end_ns])))

    if not all(covered(key) for key in ('input', 'wheels', 'odom')):
        return 'insufficient_samples'
    if any(not w[2] for w in rows['wheels']):
        return 'wheels_disabled'
    if any(abs(v) >= threshold for r in rows['odom']
           for v, threshold in zip(r[2:], (.02, .05))):
        return 'moving'
    if any(any(r[3:]) for r in rows['wheels']):
        return 'wheel_output_present'
    commands = [abs(r[2]) >= .05 or abs(r[3]) >= .10 for r in rows['input']]
    if not any(commands):
        return 'commanded_rest'
    if not all(commands):
        return 'command_transition'
    return 'motion_command_zero_output'


def sample(key, msg, rx_ns):
    hdr = getattr(msg, 'header', None)
    stamp = hdr.stamp.sec * 10**9 + hdr.stamp.nanosec if hdr else None
    if key in ('input', 'forwarded', 'unstamped', 'odom'):
        twist = msg.twist.twist if key == 'odom' else getattr(msg, 'twist', msg)
        values = [twist.linear.x, twist.angular.z]
    elif key == 'wheels':
        values = [msg.wheels_enabled, msg.pwm_left, msg.pwm_right, msg.current_ma_left, msg.current_ma_right]
    elif key == 'hazards':
        values = [[d.type, d.header.frame_id] for d in msg.detections]
    else:
        values = [msg.is_stopped]
    return [rx_ns, stamp, *values]


def main():
    import rclpy
    from geometry_msgs.msg import Twist, TwistStamped
    from irobot_create_msgs.msg import HazardDetectionVector, StopStatus, WheelStatus
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data as qos

    args = argparse.ArgumentParser()
    args.add_argument('session')
    args.add_argument('--observe-only', action='store_true')
    args.add_argument('--leased', action='store_true')
    args.add_argument('--seconds', type=float)
    args.add_argument('--max-bytes', type=int)
    opts = args.parse_args()
    if not re.fullmatch('[a-f0-9]{32}', opts.session):
        args.error('invalid session')
    seconds, max_bytes = trace_limits(opts.seconds, opts.max_bytes)
    folder = Path.home() / 'tb4_demo_wireless' / 'sessions'
    folder.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('woo_trace_' + opts.session, enable_rosout=False, start_parameter_services=False)
    hazard_pub = None
    if not opts.observe_only:
        hazard_pub = node.create_publisher(HazardDetectionVector, '/woo/trace_' + opts.session + '/hazards', qos)
    types = {'input': TwistStamped, 'forwarded': TwistStamped, 'unstamped': Twist, 'wheels': WheelStatus,
             'odom': Odometry, 'hazards': HazardDetectionVector, 'stop': StopStatus}
    rows = defaultdict(list)
    def receive(key, msg):
        rx = time.time_ns()
        row = sample(key, msg, rx)
        rows[key].append(row)
        if key == 'hazards' and hazard_pub is not None and 0 <= rx-row[1] <= 750_000_000:
            hazard_pub.publish(msg)

    for key, topic in TOPICS.items():
        node.create_subscription(types[key], topic, lambda msg, key=key: receive(key, msg), qos)

    path = folder / ('motion_' + opts.session + '.jsonl')
    try:
        with ExitStack() as stack:
            # Kernel ownership prevents concurrent writers and releases the lock on crash.
            lock = stack.enter_context(path.with_suffix('.lock').open('a'))
            lock_fd = int(lock.fileno())
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 43
            stack.callback(fcntl.flock, lock_fd, fcntl.LOCK_UN)
            deadline = session_deadline(path.with_suffix('.deadline'), seconds)
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                size = 0
            if time.monotonic() >= deadline or size >= max_bytes:
                return LIMIT_REACHED
            local = stack.enter_context(path.open('ab', buffering=0))
            fd = sys.stdout.fileno()
            blocking = os.get_blocking(fd)
            os.set_blocking(fd, False)
            stack.callback(os.set_blocking, fd, blocking)
            pending = memoryview(b'')
            start = time.time_ns()
            boot = time.monotonic()
            boundary = boot + 1.
            graph_at = boot
            last_ping = boot
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=.1)
                now = time.monotonic()
                if now > deadline:
                    return LIMIT_REACHED
                if opts.leased:
                    if now-last_ping > 10.:
                        break
                    if select.select([sys.stdin], [], [], 0)[0]:
                        if not sys.stdin.buffer.read1(256):
                            break
                        last_ping = now
                pending = flush_stdout(fd, pending)
                if now < boundary:
                    if now >= deadline:
                        return LIMIT_REACHED
                    continue
                end = time.time_ns()
                matches = {tuple(r[1:]) for r in rows['input']} & {tuple(r[1:]) for r in rows['forwarded']}
                result = {'session': opts.session, 'start_ns': start, 'end_ns': end, 'status': status(rows, start, end),
                          'matched_stamped_commands': len(matches), 'samples': rows}
                # These are differences between clocks on different devices, so
                # keep their sign. They cannot by themselves prove packet delay.
                result['median_receipt_minus_stamp_ms'] = {
                    key: round(median((r[0]-r[1])/1e6 for r in rows[key] if r[1]), 2)
                    for key in ('input', 'forwarded', 'wheels', 'odom') if any(r[1] for r in rows[key])
                }
                if now >= graph_at:
                    result['publishers'] = {key: node.count_publishers(t) for key, t in TOPICS.items()}
                    result['forwarded_subscribers'] = [p.node_namespace.rstrip('/') + '/' + p.node_name
                        for p in node.get_subscriptions_info_by_topic(TOPICS['forwarded'])
                        if p.node_name != node.get_name()]
                    graph_at = now + 5.
                line = (json.dumps(result, separators=(',', ':')) + '\n').encode('utf-8')
                if size + len(line) > max_bytes:
                    return LIMIT_REACHED
                local.write(line)
                size += len(line)
                if not pending:
                    pending = flush_stdout(fd, memoryview(line))
                rows.clear()
                start, boundary = end, now+1.
                if now >= deadline or size >= max_bytes:
                    return LIMIT_REACHED
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
