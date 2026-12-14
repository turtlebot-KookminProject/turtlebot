"""Offline trace and lease teardown tests with fake ROS, clocks and children."""
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import backup_safety_lease as lease
import pi_motion_trace as pi
import wired_motion_trace as wired


class TeardownTrace(unittest.TestCase):
    session = 'a' * 32

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)
        self.seconds = 0
        self.clock = SimpleNamespace(monotonic=lambda: self.seconds,
                                     time_ns=lambda: int(self.seconds * 1e9))
        self.path = self.run / 'tb4_demo_wireless' / 'sessions' / ('motion_' + self.session + '.jsonl')
        self.path.parent.mkdir(parents=True)
        self.env = patch.dict(os.environ, {'TB4_TEARDOWN_SESSION': self.session})
        self.env.start()
        self.addCleanup(self.env.stop)

    def capture(self, out, *, spins=(1, 1, 1), pulse=True, limit=65536, seconds=1800):
        steps = iter(spins)
        ros = MagicMock()
        ros.create_node.return_value.get_subscriptions_info_by_topic.return_value = []
        ros.create_node.return_value.count_publishers.return_value = 0

        def advance(*args, **kwargs):
            self.seconds += next(steps)

        ros.spin_once.side_effect = advance
        ros.ok.side_effect = [True] * len(spins) + [False]
        modules = {'rclpy': ros, 'rclpy.qos': MagicMock()}
        modules.update({s + '.msg': MagicMock() for s in ('geometry_msgs', 'nav_msgs', 'irobot_create_msgs')})
        stdin = Mock()
        stdin.buffer.read1.return_value = b'.' if pulse else b''
        argv = ['pi', self.session, '--observe-only', '--leased', '--seconds', str(seconds),
                '--max-bytes', str(limit)]
        with patch.dict(sys.modules, modules), patch.object(pi, 'time', self.clock), \
                patch.object(sys, 'argv', argv), patch.object(Path, 'home', return_value=self.run), \
                patch.object(sys, 'stdout', out), patch.object(sys, 'stdin', stdin), \
                patch.object(pi.select, 'select', return_value=([stdin], [], [])):
            return pi.main()

    def test_full_stdout_does_not_extend_deadline(self):
        read, write = os.pipe()
        self.addCleanup(os.close, read)
        with os.fdopen(write, 'wb', buffering=0) as out:
            os.set_blocking(write, False)
            with self.assertRaises(BlockingIOError):
                while True:
                    os.write(write, b'x' * 4096)
            self.assertEqual(self.capture(out, seconds=2), pi.LIMIT_REACHED)
            self.assertEqual(self.seconds, 2)
            self.assertEqual(len(self.path.read_bytes().splitlines()), 2)

    def test_next_encoded_record_must_fit_existing_bytes(self):
        self.path.write_bytes(b'old\n')
        with open(os.devnull, 'wb') as out:
            self.assertEqual(self.capture(out, limit=5), pi.LIMIT_REACHED)
        self.assertEqual(self.path.read_bytes(), b'old\n')

    def test_expired_session_reconnect_does_not_append(self):
        with open(os.devnull, 'wb') as out:
            self.capture(out, spins=(1,), seconds=4)
            data = self.path.read_bytes()
            self.seconds = 5
            self.assertEqual(self.capture(out, seconds=100), pi.LIMIT_REACHED)
            self.assertEqual(self.path.read_bytes(), data)

    def test_late_heartbeat_does_not_revive_session(self):
        with open(os.devnull, 'wb') as out:
            self.capture(out, spins=(1, 11, 1))
        self.assertEqual(self.seconds, 12)
        self.assertEqual(len(self.path.read_bytes().splitlines()), 1)

    def test_completion_prevents_trace_fetch_and_lease_reconnect(self):
        pi.completion_marker(self.run).touch()
        with patch.object(wired.subprocess, 'Popen') as spawn, patch('signal.signal'):
            wired.main(self.run, self.session)
            self.assertEqual(lease.main(self.run), 1)
            spawn.assert_not_called()
        event = json.loads((self.run / 'backup_safety_lease.log').read_text().splitlines()[-1])
        self.assertFalse(event['restored_verified'])

    def test_active_trace_stop_during_retry_skips_final_connection(self):
        probe, fetch = MagicMock(), MagicMock()
        probe.poll.return_value = 255
        probe.returncode = 255
        fetch.poll.return_value = 0
        fetch.wait.return_value = 0
        fetch.returncode = 0
        marker = pi.completion_marker(self.run)
        with patch.object(wired.subprocess, 'Popen', side_effect=[probe, fetch]) as spawn, \
                patch('signal.signal'), patch.object(wired.time, 'sleep', side_effect=lambda _: marker.touch()):
            wired.main(self.run, self.session)
        self.assertEqual(spawn.call_count, 2)
        probe.stdin.close.assert_called_once()

    def lease_child(self, rc, *records):
        read, write = os.pipe()
        child = MagicMock()
        child.stdout = os.fdopen(read, 'rb', buffering=0)
        self.addCleanup(child.stdout.close)
        child.stdin = io.BytesIO()
        child.poll.return_value = rc
        with os.fdopen(write, 'wb') as stream:
            for record in records:
                stream.write(record if isinstance(record, bytes) else (json.dumps(record) + '\n').encode())
        return child

    def test_interrupted_lease_never_adopts_a_new_original(self):
        original = {'event': 'lease_original', 'old': 'none'}
        acquired = {'event': 'lease_acquired', 'old': 'none'}
        error = {'event': 'lease_error', 'error': 'failed to set safety_override=backup_only'}
        failed = b'{"event":"lease_restored","restored":"none","verified":false}'
        other = [{'event': 'lease_acquired', 'old': 'backup_only'},
                 {'event': 'lease_restored', 'restored': 'backup_only', 'verified': True}]
        for records, expected in [
                ([error], None), ([error, failed], 'none'), ([original], 'none'),
                ([original, error], 'none'), ([acquired, failed[:-4]], 'none'),
                ([json.dumps(acquired).encode()], 'none'), ([b'{"event":"lease_acq'], None)]:
            with self.subTest(records=records):
                children = [self.lease_child(255, *records), self.lease_child(0, *other)]
                with patch('signal.signal'), patch.object(lease.subprocess, 'Popen', side_effect=children) as spawn, \
                        patch.object(lease.time, 'sleep', side_effect=AssertionError('unexpected retry')):
                    self.assertEqual(lease.main(self.run), 1)
                spawn.assert_called_once()
                last = json.loads((self.run / 'backup_safety_lease.log').read_text().splitlines()[-1])
                self.assertEqual(last['original'], expected)
                self.assertIs(last['restored_verified'], False)

    def test_eof_without_newline_accepts_only_clean_matching_restore(self):
        acquired = {'event': 'lease_acquired', 'old': 'none'}
        restored = b'{"event":"lease_restored","restored":"none","verified":true}'
        for rc, middle, expected in [
                (0, [], 0), (255, [], 1), (0, [{'event': 'lease_error'}], 1),
                (0, [{'event': 'lease_acquired', 'old': 'backup_only'}], 1),
                (0, [{'event': 'lease_restored', 'restored': 'none', 'verified': False}], 1)]:
            with self.subTest(rc=rc, middle=middle):
                child = self.lease_child(rc, acquired, *middle, restored)
                with patch('signal.signal'), patch.object(lease.subprocess, 'Popen', return_value=child):
                    self.assertEqual(lease.main(self.run), expected)
                lines = (self.run / 'backup_safety_lease.log').read_text().splitlines()
                self.assertEqual(json.loads(lines[-3]), json.loads(restored))
                self.assertEqual(json.loads(lines[-1])['original'], 'none')

    def test_runner_acknowledges_only_after_logging_original(self):
        reader, writer = os.pipe()
        child = Mock()
        child.poll.side_effect = [None, 0]
        log = self.run / 'backup_safety_lease.log'
        with os.fdopen(reader, 'rb', buffering=0) as child.stdout, os.fdopen(writer, 'wb', buffering=0) as out:
            out.write(b'{"event":"lease_original","old":"none"}\n')

            def acknowledge(data):
                self.assertEqual(data, b'+')
                original = json.loads(log.read_text().splitlines()[-1])
                self.assertEqual(original, {'event': 'lease_original', 'old': 'none'})
                out.write(b'{"event":"lease_acquired","old":"none"}\n'
                          b'{"event":"lease_restored","restored":"none","verified":true}')
                out.close()

            child.stdin.write.side_effect = acknowledge
            with patch('signal.signal'), patch.object(lease.subprocess, 'Popen', return_value=child), \
                    patch.object(lease.time, 'sleep'):
                self.assertEqual(lease.main(self.run), 0)
            child.stdin.write.assert_called_once_with(b'+')

    def test_pre_acquisition_disconnect_retries_then_verifies(self):
        children = [self.lease_child(255), self.lease_child(
            0, {'event': 'lease_acquired', 'old': 'none'},
            {'event': 'lease_restored', 'restored': 'none', 'verified': True})]
        self.clock.time = self.clock.monotonic
        self.clock.sleep = lambda dt: setattr(self, 'seconds', round(self.seconds + dt, 3))
        connects = []

        def connect(*args, **kwargs):
            connects.append(self.seconds)
            return children.pop(0)

        with patch('signal.signal'), patch.object(lease.subprocess, 'Popen', side_effect=connect), \
                patch.object(lease, 'time', self.clock), patch.dict(os.environ, {'TB4_LAUNCH_INSTANCE': self.session}):
            self.assertEqual(lease.main(self.run), 0)
        self.assertEqual(connects, [0, 5])
        last = json.loads((self.run / 'backup_safety_lease.log').read_text().splitlines()[-1])
        self.assertTrue(last['acquired'] and last['restored_verified'])
        self.assertEqual(last['launch_instance'], self.session)

    def test_restore_without_acquisition_is_terminal_unverified(self):
        child = self.lease_child(1, {'event': 'lease_restored', 'restored': 'none', 'verified': True})
        with patch('signal.signal'), patch.object(lease.subprocess, 'Popen', return_value=child) as spawn, \
                patch.object(lease.time, 'sleep', side_effect=AssertionError('unexpected retry')):
            self.assertEqual(lease.main(self.run), 1)
        spawn.assert_called_once()
        last = json.loads((self.run / 'backup_safety_lease.log').read_text().splitlines()[-1])
        self.assertIs(last['acquired'], False)
        self.assertIs(last['restored_verified'], False)

    def test_normal_lease_exit_requires_matching_fragmented_readback(self):
        read_os = os.read
        for restored, flag, expected in [('none', True, 0), ('full', True, 1), ('none', 'false', 1)]:
            with self.subTest(restored=restored, flag=flag):
                child = self.lease_child(0, {'event': 'lease_acquired', 'old': 'none'},
                                         {'event': 'lease_restored', 'restored': restored, 'verified': flag})
                with patch('signal.signal'), patch.object(lease.subprocess, 'Popen', return_value=child), \
                        patch.object(lease.os, 'read', side_effect=lambda fd, n: read_os(fd, min(n, 5))):
                    self.assertEqual(lease.main(self.run), expected)
                result = json.loads((self.run / 'backup_safety_lease.log').read_text().splitlines()[-1])
                self.assertEqual(result['restored_verified'], expected == 0)

    def remote_lease(self):
        ros = MagicMock()
        ros.ok.return_value = False
        modules = {'rclpy': ros, 'rclpy.signals': MagicMock(),
                   'rcl_interfaces.srv': MagicMock(), 'rcl_interfaces.msg': MagicMock()}
        script = self.run / 'pi_lease.py'
        script.write_text(lease.PI_LEASE_SCRIPT)
        with patch.dict(sys.modules, modules):
            return runpy.run_path(str(script))['main']

    def test_only_acknowledged_original_allows_remote_mutation(self):
        remote_main = self.remote_lease()
        for reply in (b'', b'+'):
            with self.subTest(reply=reply):
                events = []

                def emit(kind, events=events, **fields):
                    events.append((kind, fields))

                def change(node, get, put, mode, *args, events=events):
                    self.assertEqual(events[0][0], 'lease_original')
                    self.assertEqual(events[0][1]['old'], 'none')
                    return False  # lost set reply followed by failed restoration

                setter = Mock(side_effect=change)
                ready = ([1], [], [])
                with patch.dict(remote_main.__globals__, emit=emit, get_override=Mock(return_value='none'),
                                discover_motion_control=Mock(return_value=('motion', Mock(), Mock())),
                                set_override=setter), patch('signal.signal'), patch('sys.argv', ['lease']), \
                        patch('sys.stdin', Mock()), patch('select.select', side_effect=[([], [], []), ready, ready]), \
                        patch('os.read', side_effect=[b'.', reply]):
                    self.assertEqual(remote_main(), 1)
                self.assertEqual([c.args[3] for c in setter.call_args_list], ['backup_only', 'none'] if reply else [])
                self.assertEqual(events[-1][0], 'lease_restored')
                if reply:
                    self.assertEqual(events[1][0], 'lease_error')
                    self.assertIs(events[-1][1]['verified'], False)

    def test_unchanged_remote_lease_requires_final_readback(self):
        remote_main = self.remote_lease()
        emit = Mock()
        with patch.dict(remote_main.__globals__, emit=emit,
                        discover_motion_control=Mock(return_value=('motion', Mock(), Mock())),
                        get_override=Mock(side_effect=['backup_only', 'none'])), \
                patch('signal.signal'), patch('sys.argv', ['lease']), patch('sys.stdin', Mock()), \
                patch('select.select', return_value=([], [], [])):
            self.assertEqual(remote_main(), 3)
        emit.assert_called_with('lease_restored', node='motion', restored='backup_only',
                                verified=False, unchanged=True)


if __name__ == '__main__':
    unittest.main()
