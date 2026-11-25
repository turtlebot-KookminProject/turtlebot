import io
import json
import shlex
import struct
import subprocess
import tempfile
from pathlib import Path
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import wired_check as check


EPOCH_SECONDS = 1_700_000_000
EPOCH = f'{EPOCH_SECONDS}.123456789'
BOOT = 'a4df16aa-5314-449a-92fb-3088ae4e662f'
CLOCK = check.RobotClock(123, 1_000_000, EPOCH_SECONDS * check.NS + 123_456_789, BOOT.replace('-', ''))
WINDOW = 2 * check.NS


def serialized_stamp(sec, nsec, order='<'):
    encapsulation = b'\x00\x01' if order == '<' else b'\x00\x00'
    return encapsulation + b'\x00\x00' + struct.pack(order + 'iI', sec, nsec)


def samples(count):
    return [
        check.Sample(i * WINDOW // count, 100, CLOCK.load_ns + i, 400_000_000)
        for i in range(count)
    ]


def streams(rgb=check.RGB_JPEG, count=11):
    return {
        check.RGB_JPEG: samples(count) if rgb == check.RGB_JPEG else [],
        check.RGB_RAW: samples(count) if rgb == check.RGB_RAW else [],
        check.DEPTH: samples(count),
        check.SCAN: samples(14),
        check.ODOM: samples(36),
    }


def journal(*messages, epoch=EPOCH, boot=BOOT):
    started_us = CLOCK.load_ns // 1000
    rows = [
        json.dumps({'__REALTIME_TIMESTAMP': str(started_us + delta), 'MESSAGE': message})
        for delta, message in messages
    ]
    return '\n'.join([*rows, f'{epoch} {boot}']) + '\n'


class MeasurementTest(unittest.TestCase):
    def report(self, rows):
        return check.summarize(rows, 0, WINDOW, CLOCK)

    def test_compressed_and_360_raw_meet_inclusive_rate_and_age_thresholds(self):
        for rgb in (check.RGB_JPEG, check.RGB_RAW):
            with self.subTest(rgb=rgb):
                result = self.report(streams(rgb))
                self.assertEqual(result['reasons'], [])
                self.assertEqual(result['pairs']['a'], rgb)
                self.assertEqual(result['pairs']['exact'], 11)
                self.assertEqual(result['topics'][rgb]['hz'], 5.5)
                self.assertEqual(result['topics'][rgb]['age_ms_p90'], 400)

    def test_compressed_is_selected_without_combining_rgb_streams(self):
        rows = streams(check.RGB_RAW)
        rows[check.RGB_JPEG] = samples(1)
        result = self.report(rows)
        self.assertEqual(result['pairs']['a'], check.RGB_JPEG)
        self.assertIn(f'{check.RGB_JPEG}: rate below 5.5 Hz', result['reasons'])

    def test_all_required_rates_can_fail(self):
        rows = streams()
        for topic in (check.RGB_JPEG, check.DEPTH, check.SCAN, check.ODOM):
            rows[topic].pop()
        reasons = self.report(rows)['reasons']
        for topic in (check.RGB_JPEG, check.DEPTH, check.SCAN, check.ODOM):
            self.assertTrue(any(reason.startswith(f'{topic}: rate below') for reason in reasons), topic)

    def test_gap_counts_both_window_edges_and_checks_exact_limit(self):
        for left, right in ((500_000_000, WINDOW - 100_000_000),
                            (100_000_000, WINDOW - 500_000_000)):
            with self.subTest(left=left, right=right):
                rows = streams()
                rgb = rows[check.RGB_JPEG]
                rgb[:] = [sample._replace(received_ns=left + i * (right - left) // 10)
                          for i, sample in enumerate(rgb)]
                self.assertEqual(self.report(rows)['reasons'], [])
                if left > WINDOW - right:
                    rgb[0] = rgb[0]._replace(received_ns=left + 1)
                else:
                    rgb[-1] = rgb[-1]._replace(received_ns=right - 1)
                self.assertIn(f'{check.RGB_JPEG}: gap above 0.5 s', self.report(rows)['reasons'])

    def test_p90_is_checked_before_rounding_and_stamps_are_required(self):
        rows = streams()
        depth = rows[check.DEPTH]
        depth[-2:] = [s._replace(age_ns=400_000_001) for s in depth[-2:]]
        self.assertIn(f'{check.DEPTH}: age p90 missing or above 0.4 s', self.report(rows)['reasons'])
        depth[0] = depth[0]._replace(stamp_ns=None, age_ns=None)
        self.assertIn(f'{check.DEPTH}: invalid header stamp', self.report(rows)['reasons'])
        depth[1] = depth[1]._replace(age_ns=-500_001)
        self.assertIn(f'{check.DEPTH}: header stamp is ahead of the robot clock', self.report(rows)['reasons'])

    def test_exact_pair_limit_rejects_submicrosecond_stamp_differences_and_duplicates(self):
        rows = streams(count=20)
        depth = rows[check.DEPTH]
        depth[-1] = depth[-1]._replace(stamp_ns=depth[-1].stamp_ns + 1)
        result = self.report(rows)
        self.assertEqual(result['pairs']['exact'], 19)
        self.assertEqual(result['pairs']['ratio'], 0.95)
        self.assertEqual(result['reasons'], [])
        depth[-2] = depth[-2]._replace(stamp_ns=depth[-3].stamp_ns)
        result = self.report(rows)
        self.assertEqual(result['pairs']['exact'], 18)
        self.assertEqual(result['pairs']['denominator'], 20)
        self.assertIn('exact RGB/depth pairs below 95% or missing', result['reasons'])

    def test_cdr_stamp_preserves_a_nanosecond_at_epoch_scale(self):
        for order in ('<', '>'):
            with self.subTest(order=order):
                first = check.stamp_of(serialized_stamp(EPOCH_SECONDS, 123456789, order))
                second = check.stamp_of(serialized_stamp(EPOCH_SECONDS, 123456790, order))
                self.assertEqual(first, CLOCK.load_ns)
                self.assertEqual(second - first, 1)
        for raw in (b'', b'\x00\x07' + b'\x00' * 10, serialized_stamp(-1, 2),
                    serialized_stamp(0, 0), serialized_stamp(1, check.NS)):
            with self.subTest(raw=raw):
                self.assertIsNone(check.stamp_of(raw))

    def test_missing_streams_fail_closed(self):
        result = self.report({topic: [] for topic in check.TOPICS})
        self.assertIsNone(result['pairs']['ratio'])
        self.assertIn('exact RGB/depth pairs below 95% or missing', result['reasons'])
        self.assertEqual(result['topics'][check.DEPTH]['msgs'], 0)

    def test_subscriptions_and_measurement_window_with_fake_ros(self):
        node = Mock(spec=['create_subscription', 'destroy_node'])
        callbacks = {}
        qos = object()

        def subscribe(message_type, topic, callback, profile, *, raw):
            self.assertEqual(message_type, check.TOPICS[topic])
            self.assertIs(profile, qos)
            self.assertTrue(raw)
            callbacks[topic] = callback

        node.create_subscription.side_effect = subscribe
        fake_ros = Mock()
        fake_ros.create_node.return_value = node
        spin_times = iter((check.DISCOVERY_NS - 1, check.DISCOVERY_NS,
                           check.DISCOVERY_NS + WINDOW - 1, check.DISCOVERY_NS + WINDOW))
        fake_time = Mock()
        fake_time.monotonic_ns.return_value = 0
        fake_time.time_ns.return_value = CLOCK.load_ns + 100

        def spin_once(node, *, timeout_sec):
            self.assertGreater(timeout_sec, 0)
            fake_time.monotonic_ns.return_value = next(spin_times)
            callbacks[check.RGB_RAW](serialized_stamp(EPOCH_SECONDS, 123456789))

        fake_ros.spin_once.side_effect = spin_once
        modules = {'rclpy': fake_ros, 'rclpy.qos': SimpleNamespace(qos_profile_sensor_data=qos),
                   'rosidl_runtime_py.utilities': SimpleNamespace(get_message=lambda name: name)}
        with patch.dict(sys.modules, modules), patch.object(check, 'time', fake_time):
            rows, start, end = check.receive(WINDOW, CLOCK.offset_ns)
        self.assertEqual(set(callbacks), set(check.TOPICS))
        self.assertEqual([s.received_ns for s in rows[check.RGB_RAW]], [start, end - 1])
        self.assertEqual([s.age_ns for s in rows[check.RGB_RAW]], [223, 223])
        fake_ros.create_node.assert_called_once_with(
            'wired_check_ro', enable_rosout=False, start_parameter_services=False)
        fake_ros.try_shutdown.assert_called_once()
        node.destroy_node.assert_called_once()


class RobotEvidenceTest(unittest.TestCase):
    def test_since_load_excludes_old_events_but_includes_marker_microsecond(self):
        output = journal((-1, 'port over-current'), (0, 'port OVER-CURRENT'),
                         (1, 'normal'), (2, list(b'over-current')), (3, 'port overcurrent'))
        self.assertEqual(check.journal_count(output, CLOCK), 3)
        self.assertEqual(check.journal_count(journal((-1, 'old over-current')), CLOCK), 0)

    def test_missing_truncated_stale_or_changed_evidence_fails(self):
        for output in (
            '', journal(), journal((1, 'no history before marker')),
            journal((-1, 'normal'), epoch=str(EPOCH_SECONDS)),
            journal((-1, 'normal'), boot='ffffffff-ffff-ffff-ffff-ffffffffffff'),
            journal((-1, 'normal'), epoch='nan'), 'broken JSON\n' + journal(),
            '{"__REALTIME_TIMESTAMP": "0", "MESSAGE": "normal"}\n' + journal(),
        ):
            with self.subTest(output=output), self.assertRaises(ValueError):
                check.journal_count(output, CLOCK)

    def test_journal_ssh_status_and_permission_warnings_fail_closed(self):
        output = journal((-1, 'normal'))
        for code, stderr in ((255, ''), (0, 'No journal files were opened due to insufficient permissions.')):
            with self.subTest(code=code, stderr=stderr), patch.object(check.subprocess, 'run') as run:
                run.return_value = subprocess.CompletedProcess([], code, output, stderr)
                with self.assertRaisesRegex(ValueError, 'kernel journal unavailable'):
                    check.robot_journal(CLOCK)
                args = run.call_args.args[0]
                self.assertIn('journalctl -k -b', args[-1])
                self.assertIn('tb4_demo_wireless/sessions/camera_load_epoch', args[-1])
                self.assertEqual(run.call_args.kwargs['timeout'], 20)

    def test_robot_commands_with_local_shell_and_fake_marker_and_journal(self):
        # Run the remote command strings through a local shell. Its stubs
        # supply the marker, boot ID and journal records.
        entry = json.dumps({
            '__REALTIME_TIMESTAMP': str((EPOCH_SECONDS - 1) * 1_000_000),
            'MESSAGE': 'normal',
        })
        for epoch, expected in ((EPOCH, CLOCK.load_ns), (str(EPOCH_SECONDS), EPOCH_SECONDS * check.NS),
                                ('bad-marker', None), ('9999999999', None)):
            stubs = f"""
cat() {{
    case "$1" in
        */tb4_demo_wireless/sessions/camera_load_epoch) printf '%s\\n' {shlex.quote(epoch)} ;;
        /proc/sys/kernel/random/boot_id) printf '%s\\n' {BOOT} ;;
        *) return 1 ;;
    esac
}}
journalctl() {{ printf '%s\\n' {shlex.quote(entry)}; }}
"""
            with self.subTest(epoch=epoch), patch.object(check, 'ssh_command') as ssh:
                ssh.side_effect = lambda command: ['/bin/sh', '-c', stubs + command]
                if expected is not None:
                    result = check.clock_offset()
                    self.assertEqual(result.load_ns, expected)
                    self.assertEqual(result.boot_id, CLOCK.boot_id)
                    self.assertGreater(result.rtt_ns, 0)
                    self.assertEqual(check.robot_journal(result), 0)
                else:
                    with self.assertRaises(ValueError):
                        check.clock_offset()


class LaptopTest(unittest.TestCase):
    def test_gates_use_one_interface_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {'RMW_IMPLEMENTATION': 'rmw_fastrtps_cpp', 'ROS_DOMAIN_ID': '0'}
            replies = {('ip','-o','-4','addr','show','up'): '2: enp0s5 inet 192.168.185.5/24 scope global',
                       ('ip','-4','route','show','dev','enp0s5'): '224.0.0.0/4 scope link',
                       ('ethtool','-i','enp0s5'): 'driver: virtio_net',
                       ('systemd-detect-virt','--vm'): 'parallels'}
            def results():
                return [ok for _, ok, _ in check.laptop_gates(root, lambda *a: replies.get(a, ''), env, 'Linux')]
            for key in ('rmem_default', 'rmem_max'):
                (root / key).write_text('4194304')
            self.assertEqual(results(), [True]*8)
            (root / 'rmem_default').write_text('212992'); (root / 'rmem_max').unlink()
            env.update(RMW_IMPLEMENTATION='wrong', ROS_DOMAIN_ID='1', CYCLONEDDS_URI='')
            replies[('ethtool','-i','enp0s5')] = 'driver: r8152'
            replies[('ip','-4','route','show','dev','enp0s5')] = 'default via 10.0.0.1'
            self.assertEqual(results(), [False]*5 + [True, False, False])
            replies[('systemd-detect-virt','--vm')] = 'none'
            self.assertTrue(results()[-1])
            replies.clear()
            self.assertFalse(any(results()))

    def test_macos_gates_read_ifconfig_and_flag_a_bridged_running_vm(self):
        profile = ('<dds><profiles><transport_descriptors><transport_descriptor><transport_id>udp</transport_id>'
                   '<type>UDPv4</type><receiveBufferSize>4194304</receiveBufferSize></transport_descriptor>'
                   '</transport_descriptors><participant profile_name="p" is_default_profile="true"><rtps>'
                   '<userTransports><transport_id>udp</transport_id></userTransports>'
                   '<useBuiltinTransports>false</useBuiltinTransports></rtps></participant></profiles></dds>')
        ifconfig = ('lo0: flags=8049<UP,LOOPBACK,RUNNING,MULTICAST> mtu 16384\n\tinet 127.0.0.1 netmask 0xff000000\n'
                    'en11: flags=8963<UP,BROADCAST,SMART,RUNNING,PROMISC,SIMPLEX,MULTICAST> mtu 1500\n'
                    '\tether 02:00:00:00:00:00\n\tinet 192.168.185.5 netmask 0xffffff00 broadcast 192.168.185.255\n'
                    '\tmedia: autoselect (2500Base-T <full-duplex>)\n\tstatus: active\n')
        ports = '\nHardware Port: USB 10/100/1G/2.5G LAN\nDevice: en11\nEthernet Address: 00:00:5e:00:53:01\n'
        vm = ("ID: {1}\nName: ROS 2 Jazzy Desktop 24.04\nState: running\n"
              "  net0 (+) type=bridged iface='USB 10/100/1G/2.5G LAN' mac=001C42000001 card=virtio\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.xml'
            path.write_text(profile)
            env = {'RMW_IMPLEMENTATION': 'rmw_fastrtps_cpp', 'ROS_DOMAIN_ID': '0', 'FASTDDS_BUILTIN_TRANSPORTS': 'UDPv4',
                   'FASTRTPS_DEFAULT_PROFILES_FILE': str(path)}
            replies = {('sysctl', '-n', 'kern.ipc.maxsockbuf'): '8388608', ('ifconfig',): ifconfig,
                       ('networksetup', '-listallhardwareports'): ports, ('prlctl', 'list', '-i'): ''}
            def results():
                return [ok for _, ok, _ in check.laptop_gates(command=lambda *a: replies.get(a, ''), env=env, system='Darwin')]
            self.assertEqual(results(), [True] * 8)                      # no Parallels at all
            replies[('prlctl', 'list', '-i')] = vm
            self.assertEqual(results(), [True] * 7 + [False])            # the operator VM is running on the same adapter
            replies[('prlctl', 'list', '-i')] = vm.replace('running', 'suspended')
            self.assertEqual(results(), [True] * 8)
            replies[('prlctl', 'list', '-i')] = vm.replace('type=bridged', 'type=shared')
            self.assertEqual(results(), [True] * 8)
            replies[('ifconfig',)] = ifconfig.replace('status: active', 'status: inactive')
            self.assertEqual(results(), [True] * 6 + [False, True])      # cable unplugged
            replies[('ifconfig',)] = ifconfig.replace('192.168.185.5', '192.0.2.34')
            self.assertEqual(results(), [True] * 5 + [False] * 3)        # address not set: fail closed
            replies[('ifconfig',)] = ifconfig + 'en7: flags=8863<UP>\n\tinet 192.168.185.5 netmask 0xffffff00\n\tstatus: active\n'
            self.assertFalse(results()[5])                               # the address on two interfaces
            replies[('ifconfig',)] = ifconfig
            env.update(FASTDDS_BUILTIN_TRANSPORTS='SHM')
            self.assertEqual(results(), [True, True, True, True, False, True, True, True])
            env.update(FASTDDS_BUILTIN_TRANSPORTS='UDPv4')
            # Receive buffer: too small, above the kernel limit, built-in transports still on, no profile.
            path.write_text(profile.replace('4194304', '786896'))
            self.assertFalse(results()[0])
            path.write_text(profile)
            replies[('sysctl', '-n', 'kern.ipc.maxsockbuf')] = '2097152'
            self.assertFalse(results()[0])
            replies[('sysctl', '-n', 'kern.ipc.maxsockbuf')] = '8388608'
            path.write_text(profile.replace('<useBuiltinTransports>false</useBuiltinTransports>', ''))
            self.assertFalse(results()[0])
            del env['FASTRTPS_DEFAULT_PROFILES_FILE']
            self.assertFalse(results()[0])
            replies.clear()
            self.assertFalse(any(results()[i] for i in (0, 5, 6, 7)))

    def test_shipped_macos_profiles_ask_for_the_receive_buffer(self):
        root = Path(__file__).resolve().parents[2]              # woo_solution/ in the repo, ~/tb4_demo/ when installed
        if not (root / 'macos' / 'fastdds_wired.xml').exists():
            self.skipTest('macOS profiles are installed by install_mac.sh only')
        for name in ('fastdds_wired.xml', 'fastdds_localhost.xml'):
            self.assertEqual(check.profile_receive_buffer(root / 'macos' / name), check.MIN_RECEIVE_BUFFER, name)
        self.assertIsNone(check.profile_receive_buffer(root / 'fastdds_wired_peers.xml'))   # Ubuntu: rmem_default

    def test_dry_and_failed_preflight_never_probe_robot(self):
        for args, gates, status in [(['--dry-run'], [], 0), (['--long', '--dry-run'], [], 0),
                                    ([], [('버퍼', False, 212992)], 1)]:
            with patch.object(check, 'laptop_gates', return_value=gates), redirect_stdout(io.StringIO()) as out, \
                    patch.object(check, 'clock_offset') as clock, patch.object(check, 'receive') as receive:
                self.assertEqual(check.main(args), status)
                self.assertEqual(json.loads(out.getvalue())['window_s'], 300)
                clock.assert_not_called(); receive.assert_not_called()


class CliTest(unittest.TestCase):
    def invoke(self, rows, journal_result=0, clock_error=None):
        stdout = io.StringIO()
        with patch.object(check, 'laptop_gates', return_value=[]), redirect_stdout(stdout), patch.object(check, 'clock_offset', return_value=CLOCK,
                                                  side_effect=clock_error), \
                patch.object(check, 'receive', return_value=(rows, 0, WINDOW)) as receive, \
                patch.object(check, 'robot_journal') as probe:
            if isinstance(journal_result, Exception):
                probe.side_effect = journal_result
            else:
                probe.return_value = journal_result
            status = check.main(['2'])
            if clock_error is None:
                receive.assert_called_once_with(WINDOW, CLOCK.offset_ns)
                probe.assert_called_once_with(CLOCK)
            else:
                receive.assert_not_called()
                probe.assert_not_called()
        return status, json.loads(stdout.getvalue())

    def test_default_cli_requires_compressed_rgb(self):
        status, result = self.invoke(streams(rgb=check.RGB_RAW))
        self.assertEqual(status, 1)
        self.assertEqual(result['pairs']['a'], check.RGB_JPEG)

    def test_pass_requires_sensor_and_journal_evidence(self):
        status, result = self.invoke(streams())
        self.assertEqual(status, 0)
        self.assertEqual(result['verdict'], 'PASS')
        self.assertEqual(result['robot']['over_current_count'], 0)
        self.assertEqual(result['reasons'], [])

    def test_failure_and_unavailable_evidence_return_nonzero_json(self):
        for count, reason in ((1, 'over-current'), (subprocess.TimeoutExpired('fake', 20), 'timed out')):
            with self.subTest(count=count):
                status, result = self.invoke(streams(), count)
                self.assertEqual(status, 1)
                self.assertEqual(result['verdict'], 'FAIL')
                self.assertEqual(result['robot']['over_current_count'], count if count == 1 else None)
                self.assertTrue(any(reason in item for item in result['reasons']))
        status, result = self.invoke(streams(), clock_error=ValueError('camera_load_epoch missing'))
        self.assertEqual(status, 1)
        self.assertEqual(result['verdict'], 'FAIL')
        self.assertIn('camera_load_epoch missing', result['reasons'][0])

    def test_cli_accepts_only_a_positive_seconds_argument(self):
        for args in (['--long', '2'], ['0'], ['-1'], ['nan'], ['inf'], ['2', '/scan']):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), \
                    patch.object(check, 'clock_offset') as clock:
                with self.assertRaises(SystemExit) as exc:
                    check.main(args)
                self.assertEqual(exc.exception.code, 2)
                clock.assert_not_called()


if __name__ == '__main__':
    unittest.main()
