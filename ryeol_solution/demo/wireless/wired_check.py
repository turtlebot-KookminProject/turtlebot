#!/usr/bin/env python3
"""Check the wired RGB-D, LiDAR and odometry streams from the operator laptop (Ubuntu, or macOS with RoboStack).

Run with the wired DDS environment: python3 wired_check.py SECONDS
The ROS node only subscribes. The robot probe reads the clock, the camera
load marker in ~/tb4_demo_wireless/sessions, and the current kernel journal.
"""

import argparse
import json
import os
import platform
import re
import select
import shlex
from pathlib import Path
import sys
import struct
import subprocess
import time
from typing import NamedTuple
from uuid import UUID
from xml.etree import ElementTree


NS = 1_000_000_000
DISCOVERY_NS = 4 * NS
RGB_JPEG = '/oakd/rgb/image_raw/compressed'
RGB_RAW = '/oakd/rgb/image_raw'
DEPTH = '/oakd/stereo/image_raw'
SCAN = '/scan'
ODOM = '/odom'
TOPICS = {
    RGB_JPEG: 'sensor_msgs/msg/CompressedImage',
    RGB_RAW: 'sensor_msgs/msg/Image',
    DEPTH: 'sensor_msgs/msg/Image',
    SCAN: 'sensor_msgs/msg/LaserScan',
    ODOM: 'nav_msgs/msg/Odometry',
}
WIRED_ADDRESS = '192.168.185.5'
# Receive buffer both laptops need (bytes). Ubuntu: rmem_default. macOS: a UDP socket starts at 786896 bytes, less than
# one RGB-D pair, so the Fast DDS profile has to ask for the size (macos/fastdds_wired.xml).
MIN_RECEIVE_BUFFER = 4194304
ROBOT_LOAD = (
    'epoch=$(cat "$HOME/tb4_demo_wireless/sessions/camera_load_epoch") && '
    'boot=$(cat /proc/sys/kernel/random/boot_id)'
)
CLOCK_COMMAND = ROBOT_LOAD + ' && exec python3 -u -c ' + shlex.quote(
    'import sys, time\n'
    'for _ in sys.stdin:\n'
    '    print(time.time_ns(), *sys.argv[1:], flush=True)\n'
) + ' "$epoch" "$boot"'
# Read the current boot so an empty post-load interval can still be verified
# against a kernel record at or before the marker.
JOURNAL_COMMAND = (
    'LC_ALL=C journalctl -k -b --no-pager --output=json --output-fields=MESSAGE --all && '
    f"{ROBOT_LOAD} && printf '%s %s\\n' \"$epoch\" \"$boot\""
)


class RobotClock(NamedTuple):
    offset_ns: int
    rtt_ns: int
    load_ns: int
    boot_id: str


class Sample(NamedTuple):
    received_ns: int
    size: int
    stamp_ns: int | None
    age_ns: int | None


def seconds_ns(value):
    if not re.fullmatch(r'[0-9]+(?:\.[0-9]{1,9})?', value):
        raise ValueError('expected positive decimal seconds with up to nine fractional digits')
    whole, _, fraction = value.partition('.')
    ns = int(whole) * NS + int(fraction.ljust(9, '0'))
    if ns == 0:
        raise ValueError('seconds must be positive')
    return ns


def ssh_command(command):
    addr = os.environ.get('TB4_ROBOT_ADDR') or '192.168.185.3'
    return [
        'ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
        '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=3',
        '-o', f'HostName={addr}', 'tb4', command,
    ]


def read_clock_reply(pipe):
    deadline = time.monotonic() + 8
    reply = bytearray()
    while len(reply) < 256:
        timeout = max(0, deadline - time.monotonic())
        if not select.select([pipe], [], [], timeout)[0]:
            raise TimeoutError('timed out reading the robot clock or camera_load_epoch')
        chunk = os.read(pipe.fileno(), 256 - len(reply))
        if not chunk:
            raise ValueError('robot clock or camera_load_epoch unavailable')
        reply.extend(chunk)
        if reply.endswith(b'\n'):
            return reply.decode('ascii').strip()
    raise ValueError('invalid robot clock reply')


def clock_offset():
    """Estimate robot minus VM time from the lowest RTT on one SSH connection."""
    best = None
    with subprocess.Popen(ssh_command(CLOCK_COMMAND), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        try:
            for _ in range(10):
                start = time.time_ns()
                before = time.monotonic_ns()
                proc.stdin.write(b'\n')
                proc.stdin.flush()
                reply = read_clock_reply(proc.stdout)
                rtt = time.monotonic_ns() - before
                stamp, epoch, boot = reply.split()
                robot_ns = int(stamp)
                load_ns = seconds_ns(epoch)
                if load_ns > robot_ns:
                    raise ValueError('robot camera_load_epoch is in the future')
                sample = RobotClock(robot_ns - (start + rtt // 2), rtt, load_ns, UUID(boot).hex)
                if best is None or rtt < best.rtt_ns:
                    best = sample
            proc.stdin.close()
            if proc.wait(timeout=5) != 0:
                raise ValueError('robot clock SSH command failed')
        finally:
            if proc.poll() is None:
                proc.kill()
    return best


def journal_count(output, clock):
    rows = output.splitlines()
    if not rows:
        raise ValueError('robot kernel journal returned no evidence')
    epoch, boot = rows.pop().split()
    if seconds_ns(epoch) != clock.load_ns or UUID(boot).hex != clock.boot_id:
        raise ValueError('robot boot or camera_load_epoch changed during the check')

    # journald timestamps have microsecond precision. Include the entire
    # microsecond containing the load marker when looking for over-current.
    since_us = clock.load_ns // 1000
    covered = False
    count = 0
    for row in rows:
        entry = json.loads(row)
        stamp = entry['__REALTIME_TIMESTAMP']
        if not isinstance(stamp, str) or not re.fullmatch(r'[0-9]+', stamp) or int(stamp) <= 0:
            raise ValueError('invalid robot kernel journal timestamp')
        message = entry['MESSAGE']
        if isinstance(message, list):
            message = bytes(message).decode('utf-8', errors='replace')
        if not isinstance(message, str):
            raise ValueError('invalid robot kernel journal message')
        stamp_us = int(stamp)
        covered |= stamp_us <= since_us
        if stamp_us >= since_us and re.search(r'\bover[- ]?current\b', message, re.IGNORECASE):
            count += 1
    if not covered:
        raise ValueError('current kernel journal does not cover camera_load_epoch')
    return count


def robot_journal(clock):
    result = subprocess.run(ssh_command(JOURNAL_COMMAND), capture_output=True, text=True, timeout=20)
    if result.returncode != 0 or result.stderr.strip():
        detail = result.stderr.strip() or f'command exited {result.returncode}'
        raise ValueError(f'robot kernel journal unavailable: {detail}')
    return journal_count(result.stdout, clock)


def stamp_of(raw):
    # All subscribed types begin with Header. Read its stamp directly so the
    # raw depth and RGB buffers need no per-frame deserialization.
    order = {b'\x00\x00': '>', b'\x00\x01': '<'}.get(raw[:2])
    if order is None or len(raw) < 12:
        return None
    sec, nsec = struct.unpack_from(order + 'iI', raw, 4)
    if sec < 0 or nsec >= NS or (sec == 0 and nsec == 0):
        return None
    return sec * NS + nsec


def receive(window_ns, offset_ns):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message

    rows = {topic: [] for topic in TOPICS}
    start = end = None

    def callback(topic):
        def record(raw):
            received = time.monotonic_ns()
            if start is None or not start <= received < end:
                return
            age = None
            stamp = stamp_of(raw)
            if stamp is not None:
                age = time.time_ns() + offset_ns - stamp
            rows[topic].append(Sample(received, len(raw), stamp, age))
        return record

    rclpy.init(args=[])
    try:
        node = rclpy.create_node('wired_check_ro', enable_rosout=False, start_parameter_services=False)
        try:
            for topic, message_type in TOPICS.items():
                node.create_subscription(get_message(message_type), topic, callback(topic),
                                         qos_profile_sensor_data, raw=True)
            start = time.monotonic_ns() + DISCOVERY_NS
            end = start + window_ns
            while (remaining := end - time.monotonic_ns()) > 0:
                rclpy.spin_once(node, timeout_sec=min(0.05, remaining / NS))
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()
    return rows, start, end


def summarize(rows, start, end, clock, rgb=None):
    window = end - start
    topics = {}
    gaps = {}
    p90 = {}
    ages = {}
    for topic, message_type in TOPICS.items():
        samples = rows[topic]
        times = [start, *(s.received_ns for s in samples), end]
        gaps[topic] = max(b - a for a, b in zip(times, times[1:]))
        ages[topic] = sorted(s.age_ns for s in samples if s.age_ns is not None)
        count = len(ages[topic])
        p90[topic] = ages[topic][(9 * count - 1) // 10] if count else None
        size = sum(s.size for s in samples)
        topics[topic] = {
            'type': message_type,
            'msgs': len(samples),
            'hz': len(samples) * NS / window,
            'max_gap_ms': gaps[topic] / 1e6,
            'age_ms_p90': p90[topic] / 1e6 if count else None,
            'mean_kB': size / (1000 * len(samples)) if samples else None,
            'MBps': size * 1000 / window,
        }

    rgb = rgb or (RGB_JPEG if rows[RGB_JPEG] else RGB_RAW)
    reasons = []
    for topic, minimum_hz in ((rgb, 5.5), (DEPTH, 5.5), (SCAN, 7), (ODOM, 18)):
        if topics[topic]['hz'] < minimum_hz:
            reasons.append(f'{topic}: rate below {minimum_hz} Hz')
    for topic in (rgb, DEPTH):
        if gaps[topic] > 500_000_000:
            reasons.append(f'{topic}: gap above 0.5 s')
        if len(ages[topic]) != len(rows[topic]):
            reasons.append(f'{topic}: invalid header stamp')
        if p90[topic] is None or p90[topic] > 400_000_000:
            reasons.append(f'{topic}: age p90 missing or above 0.4 s')
        if ages[topic] and ages[topic][0] < -(clock.rtt_ns // 2):
            reasons.append(f'{topic}: header stamp is ahead of the robot clock')

    rgb_stamps = {s.stamp_ns for s in rows[rgb] if s.stamp_ns is not None}
    depth_stamps = {s.stamp_ns for s in rows[DEPTH] if s.stamp_ns is not None}
    exact = len(rgb_stamps & depth_stamps)
    denominator = max(len(rows[rgb]), len(rows[DEPTH]))
    if denominator == 0 or 100 * exact < 95 * denominator:
        reasons.append('exact RGB/depth pairs below 95% or missing')
    pairs = {
        'a': rgb, 'b': DEPTH, 'a_n': len(rgb_stamps), 'b_n': len(depth_stamps),
        'exact': exact, 'denominator': denominator,
        'ratio': exact / denominator if denominator else None,
    }
    return {'topics': topics, 'pairs': pairs, 'reasons': reasons}


def local_output(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    # systemd-detect-virt returns 1 and prints none on native Linux.
    return result.stdout.strip() if result.returncode == 0 or (
        args == ('systemd-detect-virt', '--vm') and result.returncode == 1
        and result.stdout.strip() == 'none') else ''


def profile_receive_buffer(path):
    """Smallest receiveBufferSize of the transports a Fast DDS profile file really uses; None when it relies on the
    built-in transports (OS default buffer) or cannot be read."""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, TypeError, ElementTree.ParseError):
        return None

    def name(node):
        return node.tag.rsplit('}', 1)[-1]

    sizes, used, builtin = {}, [], True
    for node in root.iter():
        if name(node) == 'transport_descriptor':
            fields = {name(child): (child.text or '').strip() for child in node}
            if fields.get('receiveBufferSize', '').isdigit():
                sizes[fields.get('transport_id')] = int(fields['receiveBufferSize'])
        elif name(node) == 'rtps':
            for child in node:
                if name(child) == 'userTransports':
                    used += [(item.text or '').strip() for item in child]
                elif name(child) == 'useBuiltinTransports':
                    builtin = (child.text or '').strip().lower() != 'false'
    if builtin or not used or any(item not in sizes for item in used):
        return None
    return min(sizes[item] for item in used)


def mac_gates(command, env):
    """macOS laptop (RoboStack): the same questions as on Linux, read with macOS tools. Changes nothing."""
    gates = []
    value = profile_receive_buffer(env.get('FASTRTPS_DEFAULT_PROFILES_FILE'))
    limit = command('sysctl', '-n', 'kern.ipc.maxsockbuf')
    gates.append(('수신 버퍼 Fast DDS receiveBufferSize',
                  value is not None and value >= MIN_RECEIVE_BUFFER and limit.isdigit() and int(limit) >= value,
                  value if value is not None else '프로필에 없음 (macos/fastdds_wired.xml 사용)'))
    for name, expected in [('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp'), ('ROS_DOMAIN_ID', '0'),
                           ('CYCLONEDDS_URI', None), ('FASTDDS_BUILTIN_TRANSPORTS', 'UDPv4')]:
        gates.append((f'DDS 환경 {name}', env.get(name) == expected, env.get(name, '미설정')))
    device = None
    devices, active = [], {}
    for line in command('ifconfig').splitlines():
        if line[:1].strip():
            device = line.split(':', 1)[0]
            continue
        fields = line.split()
        if fields[:4] == ['inet', WIRED_ADDRESS, 'netmask', '0xffffff00']:
            devices.append(device)
        elif fields[:1] == ['status:']:
            active[device] = fields[1:] == ['active']
    iface = devices[0] if len(devices) == 1 else None
    gates.append((f'유선 주소 {WIRED_ADDRESS}/24', bool(iface), iface or '없거나 중복'))
    gates.append(('유선 링크', bool(iface) and active.get(iface, False),
                  (iface + (' active' if active.get(iface) else ' 연결 안 됨')) if iface else '인터페이스 없음'))
    # A running Parallels VM bridged to the same adapter keeps its own tb4-wired address on that wire. The operator VM
    # uses 192.168.185.5 too, so the robot then sees one address at two MAC addresses.
    port = None
    rows = command('networksetup', '-listallhardwareports').splitlines()
    for name, dev in zip(rows, rows[1:]):
        if name.startswith('Hardware Port: ') and dev.split() == ['Device:', iface]:
            port = name[len('Hardware Port: '):]
    vms, name, state = [], None, None
    for line in command('prlctl', 'list', '-i').splitlines():
        if line.startswith('Name: '):
            name, state = line[len('Name: '):].strip(), None
        elif line.startswith('State: '):
            state = line[len('State: '):].strip()
        elif port and state == 'running' and 'type=bridged' in line and f"iface='{port}'" in line:
            vms.append(name)
    gates.append(('같은 어댑터에 브리지된 실행 중 VM 없음', bool(iface) and not vms,
                  ', '.join(vms) if vms else ('없음' if iface else '인터페이스 없음')))
    return gates


def laptop_gates(proc=Path('/proc/sys/net/core'), command=local_output, env=None, system=None):
    env = os.environ if env is None else env
    if (platform.system() if system is None else system) == 'Darwin':
        return mac_gates(command, env)
    gates = []
    for key in ('rmem_default', 'rmem_max'):
        try:
            value = int((proc / key).read_text().strip())
        except (ValueError, OSError):
            value = None
        gates.append((f'수신 버퍼 {key}', value is not None and value >= 4194304, value))
    for name, expected in [('RMW_IMPLEMENTATION', 'rmw_fastrtps_cpp'), ('ROS_DOMAIN_ID', '0'),
                           ('CYCLONEDDS_URI', None)]:
        gates.append((f'DDS 환경 {name}', env.get(name) == expected, env.get(name, '미설정')))
    addresses = command('ip', '-o', '-4', 'addr', 'show', 'up').splitlines()
    devices = [r[1].split('@')[0] for line in addresses if len(r := line.split()) >= 4
               and r[2:4] == ['inet', WIRED_ADDRESS + '/24']]
    iface = devices[0] if len(devices) == 1 else None
    gates.append((f'유선 주소 {WIRED_ADDRESS}/24', bool(iface), iface or '없거나 중복'))
    routes = command('ip', '-4', 'route', 'show', 'dev', iface).splitlines() if iface else []
    gates.append(('유선 멀티캐스트 경로 224.0.0.0/4', any(line.split()[:1] == ['224.0.0.0/4']
                  for line in routes), iface or '인터페이스 없음'))
    info = command('ethtool', '-i', iface) if iface else ''
    driver = re.search(r'^driver:\s*(\S+)', info, re.M)
    driver = driver[1] if driver else ''
    vm = command('systemd-detect-virt', '--vm') if driver == 'r8152' else ''
    ok = bool(driver) and (driver != 'r8152' or vm == 'none')
    gates.append(('유선 장치 USB 전달 검사', ok, (driver or '드라이버 미확인') +
                  (' (경고: Mac 소유 브리지 사용)' if driver == 'r8152' and not ok else '')))
    return gates


def show_gate(label, passed, detail):
    print(f'{"PASS" if passed else "FAIL"} | {label}: {detail}', file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('seconds', nargs='?', metavar='SECONDS')
    group.add_argument('--long', action='store_true', help='300초 측정')
    parser.add_argument('--raw-360', action='store_true', help='360p 대체 프로필의 원본 RGB 검사')
    parser.add_argument('--dry-run', action='store_true', help='로봇 없이 노트북만 검사')
    args = parser.parse_args(argv)
    try:
        window_ns = seconds_ns(args.seconds or '300')
    except ValueError as exc:
        parser.error(str(exc))

    report = {'window_s': window_ns / NS, 'reasons': []}
    gates = laptop_gates()
    for label, passed, detail in gates:
        show_gate(label, passed, detail)
        if not passed:
            report['reasons'].append(label)
    if args.dry_run or report['reasons']:
        report.update(scope='laptop-only', verdict='FAIL' if report['reasons'] else 'PASS')
        print(json.dumps(report, ensure_ascii=False, indent=1))
        return int(bool(report['reasons']))
    try:
        clock = clock_offset()
        report['clock'] = {'offset_s': clock.offset_ns / NS, 'rtt_ms': clock.rtt_ns / 1e6}
        report['robot'] = {'camera_load_epoch_ns': clock.load_ns, 'over_current_count': None}
        rows, start, end = receive(window_ns, clock.offset_ns)
        report.update(summarize(rows, start, end, clock, RGB_RAW if args.raw_360 else RGB_JPEG))
        for topic, limit in [(report['pairs']['a'], 5.5), (DEPTH, 5.5), (SCAN, 7), (ODOM, 18)]:
            stats = report['topics'][topic]
            show_gate(f'{topic} 수신율', stats['hz'] >= limit, f"{stats['hz']:.2f} Hz")
            if topic in (report['pairs']['a'], DEPTH):
                show_gate(f'{topic} 최대 간격', stats['max_gap_ms'] <= 500, stats['max_gap_ms'])
                show_gate(f'{topic} 헤더 시각·지연', not any(r.startswith(topic + ':') and
                          ('header' in r or 'age p90' in r) for r in report['reasons']), stats['age_ms_p90'])
        pairs = report['pairs']
        show_gate('RGB·깊이 정확 쌍', (pairs['ratio'] or 0) >= .95, f"{pairs['exact']}/{pairs['denominator']}")
        count = robot_journal(clock)
        report['robot']['over_current_count'] = count
        if count != 0:
            report['reasons'].append(f'robot kernel reported {count} over-current events')
    except Exception as exc:
        report['reasons'].append(f'{type(exc).__name__}: {exc}')

    count = report.get('robot', {}).get('over_current_count')
    show_gate('카메라 로드 이후 과전류', count == 0, count if count is not None else '미확인')
    report['verdict'] = 'FAIL' if report['reasons'] else 'PASS'
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return int(report['verdict'] == 'FAIL')


if __name__ == '__main__':
    raise SystemExit(main())
