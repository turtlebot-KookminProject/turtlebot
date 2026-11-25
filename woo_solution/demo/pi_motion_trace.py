"""Read the Pi's command relay and Create 3 feedback during a wired field run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import select
from statistics import median
import sys
import time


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
    opts = args.parse_args()
    if not re.fullmatch('[a-f0-9]{32}', opts.session):
        args.error('invalid session')
    folder = Path.home() / 'tb4_demo_wireless' / 'sessions'
    folder.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node('woo_trace_' + opts.session, enable_rosout=False, start_parameter_services=False)
    hazard_pub = None
    if not opts.observe_only:
        hazard_pub = node.create_publisher(HazardDetectionVector, '/woo/trace_' + opts.session + '/hazards', qos)
    types = dict(input=TwistStamped, forwarded=TwistStamped, unstamped=Twist, wheels=WheelStatus,
                 odom=Odometry, hazards=HazardDetectionVector, stop=StopStatus)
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
        with path.open('a', buffering=1) as local:
            start = time.time_ns()
            boot = time.monotonic()
            boundary = boot + 1.
            graph_at = boot
            last_ping = boot
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=.1)
                now = time.monotonic()
                if opts.leased:
                    if select.select([sys.stdin], [], [], 0)[0]:
                        if not sys.stdin.buffer.read1(256):
                            break
                        last_ping = now
                    if now-last_ping > 10.:
                        break
                if now < boundary:
                    continue
                end = time.time_ns()
                matches = {tuple(r[1:]) for r in rows['input']} & {tuple(r[1:]) for r in rows['forwarded']}
                result = dict(session=opts.session, start_ns=start, end_ns=end, status=status(rows, start, end),
                              matched_stamped_commands=len(matches), samples=rows)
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
                line = json.dumps(result, separators=(',', ':'))
                local.write(line+'\n')
                print(line, flush=True)
                rows.clear()
                start, boundary = end, now+1.
                if opts.seconds is not None and now-boot >= opts.seconds:
                    break
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
