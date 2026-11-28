#!/usr/bin/env python3
"""Offline Jazzy dashboard acceptance: synthetic ROS messages + actual page JS (gjs)."""
import base64
import concurrent.futures
import http.client
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST', ROS_DOMAIN_ID='92')
import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point32, PolygonStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from sensor_msgs.msg import CompressedImage, LaserScan
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header, String
import demo_dashboard
from demo_dashboard import Dashboard, PAGE, SERVER_SLOT, TOKEN_SLOT, make_server, read_events_summary


class DashboardTest(unittest.TestCase):
    def test_panels(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as root:
            d = Dashboard(root, '/synthetic/rgb')
            self.addCleanup(d.destroy_node)
            self.assertIsNone(d.state()['explore'])
            self.assertIsNone(d.state()['candidates'])
            g = OccupancyGrid(); g.header.frame_id = 'map'
            g.info.width = g.info.height = 4; g.info.resolution = .5
            g.data = [100] + [0] * 15
            d.on_map(g); d.on_map(g)
            self.assertEqual(d.map_version, 1)
            self.assertEqual(cv2.imdecode(np.frombuffer(d.map_png, np.uint8), 0).shape, (4, 4))
            for key in ('local', 'global'):
                d.on_cost(key, g)
                self.assertEqual(base64.b64decode(d.costs[key]['data']), bytes([100] + [0] * 15))  # small grids are not pooled
            scan = LaserScan(header=Header(frame_id='map'), ranges=[1., float('inf')], range_max=3.)
            for _ in range(3):
                d.on_scan(scan)
            self.assertEqual(d.layers['scan'], [[1., 0.]])
            polygon = PolygonStamped(header=g.header); polygon.polygon.points = [Point32(x=1.), Point32(y=1.), Point32()]
            d.on_polygon(polygon); d.on_cloud(create_cloud_xyz32(g.header, [(1., 2., 0.)]))
            self.assertEqual(d.layers['virtual'], [[1., 2.]])
            odom = Odometry(); odom.twist.twist.linear.x = .23
            with patch.object(d, 'pose_in_map', return_value=(1., 2., 0.)):
                d.on_odom(odom)
            self.assertEqual(len(d.state()['history']), 1)
            p = NavPath(header=g.header, poses=[PoseStamped(), PoseStamped()]); d.on_plan(p)
            d.on_camera(d.bridge.cv2_to_imgmsg(np.zeros((20, 30, 3), np.uint8), 'bgr8'))
            self.assertEqual(d.camera_bytes()[:2], b'\xff\xd8')
            target = dict(id=17, x=1., y=2., confirmed=True, observations=3, quality_observations=2, closest_m=1.)
            d.set('mission', dict(state='running', targets=[target], elapsed_sec=20, time_limit_sec=180))
            d.set('guard', dict(utc=time.time(), blocked='bumper', active=True, command=[.2, 0], wheels=True, battery=.88, docked=False))
            d.on_json('explore', String(data=json.dumps(dict(goal=dict(x=1, y=2, yaw=0, kind='frontier'), waypoints=[[0, 0, 0], [1, 2, 0]], scan_sectors=[[0, 90]], scan_skipped=False))))
            d.on_json('candidates', String(data=json.dumps(dict(frame='map', candidates=[dict(id=42, x=1, y=2, score=.8, range=2, bearing=0, px=30)]))))
            d.set('blocked', dict(zones=[dict(x=1, y=2, radius_m=.2)]))
            Path(root, 'run_args.json').write_text(json.dumps(dict(speed=.3, max_w=.7, targets=3)))
            Path(root, 'perception_metrics.json').write_text('{"paired":11}')
            Path(root, 'events.jsonl').write_text('\n'.join(json.dumps(dict(event=k, time=t)) for t, k in [(10, 'started'), (12, 'navigate'), (18, 'scan'), (22, 'recovery_start'), (25, 'recovery_end')]))
            state = d.state(); state['robot'] = [1, 2, 0]
            self.assertEqual(state['history'][0][1], 0.23)
            self.assertEqual(state['budget'], dict(drive=6, scan=4, recovery=3, idle=7))
            self.assertEqual(state['measured'], [.23, 0.]); self.assertTrue(state['trail'])
            self.assertEqual(len(state['layers']['footprint']), 3)
            self.render(state, class_checks={'cam_frame': 'frame'})
            d.action('estop'); d.action('nonsense')
            rows = [json.loads(l) for l in Path(root, 'operator_events.jsonl').read_text().splitlines()]
            self.assertEqual([(r['event'], r['action'], r['source'], r['mission_state']) for r in rows],
                             [('dashboard_action', 'estop', 'dashboard', 'running'), ('dashboard_action', 'nonsense', 'dashboard', 'running')])

    def test_restart_on_finished_and_trigger_feedback(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as runs_tmp, tempfile.TemporaryDirectory() as fake_home:
            run_dir = Path(runs_tmp) / '20261127_090000'
            run_dir.mkdir()
            cur = Path(runs_tmp) / 'current'
            cur.symlink_to(run_dir)
            d = Dashboard(str(cur), '/synthetic/rgb')
            self.addCleanup(d.destroy_node)
            (run_dir / 'run_args.json').write_text(json.dumps(dict(dev_glass_guard=True)))
            d.set('mission', dict(state='finished'))
            spawned = []
            d.spawn = lambda cmd: spawned.append(cmd)
            d.unit_active = lambda _unit: False
            with patch('demo_dashboard.FilePath.home', return_value=Path(fake_home)):
                msg = d.action('go')
            self.assertIn('새 주행', msg)
            self.assertIn('field.sh undock', msg)
            self.assertEqual(len(spawned), 1)
            script = spawned[0][-1]
            self.assertIn('TB4_KEEP_DASH=1', script)
            self.assertIn('field.sh stop', script)
            self.assertIn('field.sh start ', script)
            self.assertNotIn('start-real', script)
            self.assertIn('field.sh go', script)

            d.unit_active = lambda _unit: True
            msg_busy = d.action('go')
            self.assertEqual(msg_busy, '재시작이 이미 진행 중입니다.')
            self.assertEqual(len(spawned), 1)

            # Stopped stack fallback: mission topic empty and service unavailable, but mission.json says finished.
            d.unit_active = lambda _unit: False
            d.set('mission', {})
            (run_dir / 'mission.json').write_text(json.dumps(dict(state='finished', reason='aborted')))
            d.start = SimpleNamespace(
                srv_name='/mission/start',
                service_is_ready=lambda: False,
            )
            with patch('demo_dashboard.FilePath.home', return_value=Path(fake_home)):
                msg_stopped = d.action('go')
            self.assertIn('새 주행', msg_stopped)
            self.assertEqual(len(spawned), 2)

            # Booting stack guard: if current.pid is alive while service is not ready yet, do not respawn.
            (Path(runs_tmp) / 'current.pid').write_text(str(os.getpid()))
            msg_boot = d.action('go')
            self.assertIn('시연 스택이 준비 중입니다', msg_boot)
            self.assertEqual(len(spawned), 2)
            (Path(runs_tmp) / 'current.pid').unlink()

            # Reject feedback when running & mission.json is not finished.
            (run_dir / 'mission.json').unlink()
            d.set('mission', dict(state='running'))
            fut = concurrent.futures.Future()
            fut.set_result(SimpleNamespace(success=False, message='already finished'))
            d.start = SimpleNamespace(
                srv_name='/mission/start',
                service_is_ready=lambda: True,
                call_async=lambda _req: fut,
            )
            msg_reject = d.action('go')
            self.assertTrue(msg_reject.startswith('시작 거부'), msg_reject)
            self.assertEqual(len(spawned), 2)

            # Rapid abort -> start race: topic still says running, trigger refuses, mission.json already finished.
            (run_dir / 'mission.json').write_text(json.dumps(dict(state='finished', reason='aborted')))
            fut_race = concurrent.futures.Future()
            fut_race.set_result(SimpleNamespace(success=False, message='Start requested'))
            d.start = SimpleNamespace(
                srv_name='/mission/start',
                service_is_ready=lambda: True,
                call_async=lambda _req: fut_race,
            )
            with patch('demo_dashboard.FilePath.home', return_value=Path(fake_home)):
                msg_race = d.action('go')
            self.assertIn('새 주행', msg_race)
            self.assertEqual(len(spawned), 3)

            # Verify systemd-run resets failed restart unit first.
            with patch('demo_dashboard.subprocess.run') as mock_run:
                Dashboard._spawn_restart(['systemd-run', '--user', '--unit=tb4-field-restart', '--collect', '/bin/true'])
            self.assertEqual(mock_run.call_count, 2)
            self.assertEqual(mock_run.call_args_list[0].args[0], ['systemctl', '--user', 'reset-failed', 'tb4-field-restart'])
            self.assertEqual(mock_run.call_args_list[1].args[0][0], 'systemd-run')

    def test_sota_telemetry_events_and_restart_status(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as runs_tmp:
            run_dir = Path(runs_tmp) / '20261127_100000'
            run_dir.mkdir()
            cur = Path(runs_tmp) / 'current'
            cur.symlink_to(run_dir)
            d = Dashboard(str(cur), '/synthetic/rgb')
            self.addCleanup(d.destroy_node)
            g = OccupancyGrid(); g.header.frame_id = 'map'
            g.info.width = g.info.height = 4; g.info.resolution = .5
            g.data = [100] + [0] * 15
            d.on_map(g)
            scan = LaserScan(header=Header(frame_id='map'), ranges=[1., float('inf')], range_max=3.)
            for _ in range(3):
                d.on_scan(scan)
            odom = Odometry(); odom.twist.twist.linear.x = .23
            with patch.object(d, 'pose_in_map', return_value=(1., 2., 0.)):
                d.on_odom(odom)
            target = dict(id=17, x=1., y=2., confirmed=True, observations=3, quality_observations=2, closest_m=1.35)
            d.set('mission', dict(state='running', targets=[target], elapsed_sec=28, time_limit_sec=600))
            d.set('guard', dict(utc=time.time(), blocked='bumper', active=True, command=[.2, 0], wheels=True, battery=.88, docked=False, radial=.42))
            d.on_json('explore', String(data=json.dumps(dict(goal=dict(x=1, y=2, yaw=0, kind='frontier'), waypoints=[[0, 0, 0], [1, 2, 0]], scan_sectors=[[0, 90]], scan_skipped=False))))
            d.on_json('candidates', String(data=json.dumps(dict(frame='map', candidates=[dict(id=42, x=1, y=2, score=.8, range=2, bearing=0, px=30)]))))
            (run_dir / 'run_args.json').write_text(json.dumps(dict(
                speed=0.306, max_w=0.40, targets=3,
                research_profile='R720ShortLocalNearPublishedGuard',
                tsp_exploration=True, tsp_frontier_only=True,
                irls_marker_fusion=True, inflation_radius=0.21,
                nav2_stack='default', scan_dwell=0.75,
            )))
            (run_dir / 'perception_metrics.json').write_text(json.dumps(dict(paired=11, candidates=5, observations=3, tf_failed=0, detector='mac_aruco_nano')))
            events = [
                dict(event='started', time=10.0),
                dict(event='navigate', time=11.0, kind='explore', x=1.2, y=3.4),
                dict(event='tsp_plan', time=12.0, phase='frontier_only', k=4, saved_s=6.5, solve_ms=4.2),
                dict(event='tiered_stats', time=14.0, tier=1, candidates_t1=3, candidates_t2=0),
                dict(event='tiered_switch', time=16.0, tier=2, reason='exhausted'),
                dict(event='tiered_stats', time=17.0, tier=2, candidates_t1=0, candidates_t2=2),
                dict(event='bump', time=18.0),
                dict(event='scan_reposition', time=19.0),
                dict(event='recovery_start', time=20.0, why='stuck'),
                dict(event='recovery_end', time=23.0, outcome='retraced', moved_m=0.5),
                dict(event='target_confirmed', time=25.0, id=17, closest=1.35),
            ]
            (run_dir / 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
            (Path(runs_tmp) / 'restart_20261127_100500.log').write_text('Waiting for SLAM map and Nav2...\n')

            state = d.state()
            state['robot'] = [1, 2, 0]
            self.assertEqual(state['run_name'], '20261127_100000')
            tel = state['telemetry']
            self.assertEqual(tel['tier'], 2)
            self.assertEqual(tel['tier_reason'], 'exhausted')
            self.assertEqual(tel['candidates_t2'], 2)
            self.assertEqual(tel['tsp_plans'], 1)
            self.assertAlmostEqual(tel['tsp_saved_s'], 6.5)
            self.assertAlmostEqual(tel['tsp_last_solve_ms'], 4.2)
            self.assertEqual(tel['bumps'], 1)
            self.assertEqual(tel['scan_repositions'], 1)
            self.assertEqual(tel['recoveries'], 1)
            self.assertEqual(state['recent_events'][0]['event'], 'target_confirmed')
            self.assertEqual(state['restart']['stage'], 'SLAM · Nav2 준비 대기 중')
            self.assertEqual(state['restart']['log'], 'restart_20261127_100500.log')
            self.render(state, extra={
                'sota': 'Cauchy-IRLS',
                'events': '확정',
                'restart_box': 'SLAM',
                'run_name': '20261127_100000',
                'tier_pill': 'T2',
            })

    def test_on_cost_single_tf_lookup_events_cache_and_run_rotation(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as runs_tmp:
            run_a = Path(runs_tmp) / '20261127_110000'
            run_b = Path(runs_tmp) / '20261127_110500'
            run_a.mkdir()
            run_b.mkdir()
            cur = Path(runs_tmp) / 'current'
            cur.symlink_to(run_a)
            d = Dashboard(str(cur), '/synthetic/rgb')
            self.addCleanup(d.destroy_node)

            # on_cost performs a single TF lookup and skips non-finite origins safely.
            g_nan = OccupancyGrid(); g_nan.header.frame_id = 'odom'
            g_nan.info.width = g_nan.info.height = 4; g_nan.info.resolution = .5
            g_nan.info.origin.position.x = float('nan')
            g_nan.data = [100] + [0] * 15
            with patch.object(d, 'pose_in_map', return_value=(1., 2., .5)) as mock_pose:
                d.on_cost('local', g_nan)
            self.assertEqual(mock_pose.call_count, 1)
            self.assertNotIn('local', d.costs)

            g_cost = OccupancyGrid(); g_cost.header.frame_id = 'odom'
            g_cost.info.width = g_cost.info.height = 4; g_cost.info.resolution = .5
            g_cost.info.origin.position.x = 1.0; g_cost.info.origin.orientation.w = 1.0
            g_cost.data = [100] + [0] * 15
            with patch.object(d, 'pose_in_map', return_value=(1., 2., .5)) as mock_pose:
                d.on_cost('local', g_cost)
            self.assertEqual(mock_pose.call_count, 1)
            self.assertIn('local', d.costs)

            # Populate state for run A and verify events.jsonl stat cache across elapsed updates.
            g_map = OccupancyGrid(); g_map.header.frame_id = 'map'
            g_map.info.width = g_map.info.height = 4; g_map.info.resolution = .5
            g_map.data = [100] + [0] * 15
            d.on_map(g_map)
            odom = Odometry(); odom.twist.twist.linear.x = .20
            with patch.object(d, 'pose_in_map', return_value=(1., 2., 0.)):
                d.on_odom(odom)
            d.on_plan(NavPath(header=g_map.header, poses=[PoseStamped(), PoseStamped()]))
            d.on_json('explore', String(data=json.dumps(dict(goal=dict(x=1, y=2, yaw=0, kind='frontier')))))
            events_path = run_a / 'events.jsonl'
            events = [
                dict(event='started', time=10.0),
                dict(event='navigate', time=12.0, kind='explore', x=1.0, y=2.0),
                dict(event='scan', time=18.0, angle_rad=1.5),
                dict(event='recovery_start', time=22.0, why='stuck'),
                dict(event='recovery_end', time=25.0, outcome='done', moved_m=0.4),
            ]
            events_path.write_text('\n'.join(json.dumps(e) for e in events) + '\n')

            expected_10 = read_events_summary(events_path, 10.0)[2]
            expected_20 = read_events_summary(events_path, 20.0)[2]
            with patch('demo_dashboard._parse_events_file', wraps=demo_dashboard._parse_events_file) as mock_parse:
                d.set('mission', dict(state='running', elapsed_sec=10.0))
                s1 = d.state()
                self.assertEqual(s1['budget'], dict(drive=6, scan=2, recovery=0, idle=2))
                self.assertEqual(s1['budget'], expected_10)
                self.assertEqual(mock_parse.call_count, 1)

                d.set('mission', dict(state='running', elapsed_sec=20.0))
                s2 = d.state()
                self.assertEqual(s2['budget'], dict(drive=6, scan=4, recovery=3, idle=7))
                self.assertEqual(s2['budget'], expected_20)
                self.assertEqual(mock_parse.call_count, 1)

                with events_path.open('a') as f:
                    f.write(json.dumps(dict(event='bump', time=26.0)) + '\n')
                d.set('mission', dict(state='running', elapsed_sec=28.0))
                s3 = d.state()
                self.assertEqual(mock_parse.call_count, 2)
                self.assertEqual(s3['telemetry']['bumps'], 1)

            self.assertEqual(s3['run_name'], '20261127_110000')
            self.assertEqual(s3['map']['version'], 1)
            self.assertTrue(s3['trail'])
            self.assertTrue(s3['history'])
            self.assertTrue(s3['plan'])

            # Switching current symlink to run B clears stale buffers and keeps map_version monotonic.
            cur.unlink()
            cur.symlink_to(run_b)
            s_b = d.state()
            self.assertEqual(s_b['run_name'], '20261127_110500')
            self.assertEqual(s_b['trail'], [])
            self.assertEqual(s_b['history'], [])
            self.assertEqual(s_b['costs'], {})
            self.assertEqual(s_b['layers'], {})
            self.assertEqual(s_b['plan'], [])
            self.assertIsNone(s_b['explore'])
            self.assertIsNone(s_b['candidates'])
            self.assertIsNone(s_b['measured'])
            self.assertIsNone(s_b['map'])
            self.assertEqual(s_b['telemetry']['bumps'], 0)

            d.on_map(g_map)
            self.assertEqual(d.state()['map']['version'], 2)

    def test_compressed_camera_no_throttle_and_mjpeg_stream(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as root:
            d = Dashboard(root, '/synthetic/rgb/compressed')
            self.addCleanup(d.destroy_node)

            # Hardware MJPEG CompressedImage frames bypass the throttle without sleep.
            frames = []
            for i in range(5):
                img = np.full((12, 16, 3), i * 45, np.uint8)
                ok, buf = cv2.imencode('.jpg', img)
                self.assertTrue(ok)
                jpg = buf.tobytes()
                frames.append(jpg)
                msg = CompressedImage(header=Header(frame_id='oakd_rgb_optical_frame'),
                                      format='rgb8; jpeg compressed bgr8',
                                      data=list(jpg))
                d.on_camera(msg)
            self.assertEqual(d.cam_seq, 5)
            self.assertEqual(d.camera_bytes(), frames[-1])

            g = OccupancyGrid(); g.header.frame_id = 'map'
            g.info.width = g.info.height = 4; g.info.resolution = .5
            g.data = [100] + [0] * 15
            d.on_map(g)

            server = make_server(d, 0, 'stream-token')
            port = server.server_address[1]
            closed = False

            def cleanup_server():
                if not closed:
                    server.shutdown()
                    server.server_close()

            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(cleanup_server)

            # Snapshot endpoints remain functional with Content-Length.
            snap = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            self.addCleanup(snap.close)
            snap.request('GET', '/camera.jpg', headers={'Host': f'127.0.0.1:{port}'})
            r_jpg = snap.getresponse()
            body_jpg = r_jpg.read()
            self.assertEqual(r_jpg.status, 200)
            self.assertEqual(r_jpg.getheader('Content-Type'), 'image/jpeg')
            self.assertEqual(r_jpg.getheader('Content-Length'), str(len(frames[-1])))
            self.assertEqual(body_jpg, frames[-1])

            snap2 = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            self.addCleanup(snap2.close)
            snap2.request('GET', '/map.png', headers={'Host': f'127.0.0.1:{port}'})
            r_png = snap2.getresponse()
            body_png = r_png.read()
            self.assertEqual(r_png.status, 200)
            self.assertEqual(r_png.getheader('Content-Type'), 'image/png')
            self.assertEqual(r_png.getheader('Content-Length'), str(len(d.map_png)))
            self.assertEqual(body_png, d.map_png)

            # Live MJPEG stream delivers current frame, sequential updates, debug overlay, and timeout revert.
            stream = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            self.addCleanup(stream.close)
            stream.request('GET', '/camera.mjpg', headers={'Host': f'127.0.0.1:{port}'})
            resp = stream.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader('Content-Type'), 'multipart/x-mixed-replace; boundary=frame')

            def read_part():
                while True:
                    line = resp.readline()
                    if not line:
                        self.fail('MJPEG stream closed unexpectedly')
                    if line.strip() == b'--frame':
                        break
                headers = {}
                while True:
                    line = resp.readline()
                    if not line:
                        self.fail('MJPEG part header truncated')
                    if line in (b'\r\n', b'\n'):
                        break
                    k, _, v = line.decode('ascii').partition(':')
                    headers[k.strip().lower()] = v.strip()
                length = int(headers['content-length'])
                payload = resp.read(length)
                self.assertEqual(len(payload), length)
                self.assertEqual(resp.read(2), b'\r\n')
                return headers.get('content-type'), payload

            ctype, part0 = read_part()
            self.assertEqual(ctype, 'image/jpeg')
            self.assertEqual(part0, frames[-1])

            pushed = []
            for val in (210, 230):
                _, buf = cv2.imencode('.jpg', np.full((12, 16, 3), val, np.uint8))
                jpg = buf.tobytes()
                pushed.append(jpg)
                d.on_camera(CompressedImage(header=Header(frame_id='oakd_rgb_optical_frame'),
                                            format='jpeg', data=list(jpg)))
                ctype, part = read_part()
                self.assertEqual(ctype, 'image/jpeg')
                self.assertEqual(part, jpg)

            # ArUco debug overlay supersedes live RGB immediately and holds over incoming camera frames.
            d.on_debug(d.bridge.cv2_to_imgmsg(np.zeros((24, 32, 3), np.uint8), 'bgr8'))
            ctype, debug_part = read_part()
            self.assertEqual(ctype, 'image/jpeg')
            self.assertEqual(debug_part, d.debug_jpg)
            self.assertEqual(debug_part[:2], b'\xff\xd8')

            _, buf_hold = cv2.imencode('.jpg', np.full((12, 16, 3), 245, np.uint8))
            hold_jpg = buf_hold.tobytes()
            seq_before = d.cam_seq
            d.on_camera(CompressedImage(header=Header(frame_id='oakd_rgb_optical_frame'),
                                        format='jpeg', data=list(hold_jpg)))
            self.assertEqual(d.cam_seq, seq_before + 1)
            self.assertEqual(d.camera_bytes(), d.debug_jpg)

            # Once DEBUG_HOLD_S expires, the stream automatically switches back to live cam_jpg.
            with d.lock:
                d.debug_t = time.monotonic() - (demo_dashboard.DEBUG_HOLD_S + 0.1)
            ctype, reverted_part = read_part()
            self.assertEqual(ctype, 'image/jpeg')
            self.assertEqual(reverted_part, hold_jpg)

            # Closing server unblocks open MJPEG stream promptly.
            t0 = time.monotonic()
            server.shutdown()
            server.server_close()
            closed = True
            self.assertLess(time.monotonic() - t0, 1.5)

    def test_restart_status_caches_unit_active(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as runs_tmp:
            run_dir = Path(runs_tmp) / '20261127_120000'
            run_dir.mkdir()
            (run_dir / 'run_args.json').write_text(json.dumps(dict(dev_glass_guard=False)))
            cur = Path(runs_tmp) / 'current'
            cur.symlink_to(run_dir)
            d = Dashboard(str(cur), '/synthetic/rgb')
            self.addCleanup(d.destroy_node)

            active_value = False
            calls = []

            def fake_unit_active(unit):
                calls.append(unit)
                return active_value

            d.unit_active = fake_unit_active
            d.state()
            d.state()
            self.assertEqual(calls, ['tb4-field-restart'])

            # action('go') always performs live checks and invalidates cache on restart spawn.
            d.set('mission', dict(state='finished'))
            d.spawn = lambda _cmd: None
            d.action('go')
            after_go = len(calls)
            self.assertGreater(after_go, 1)

            active_value = True
            st = d.state()
            self.assertEqual(len(calls), after_go + 1)
            self.assertTrue(st['restart']['active'])
            d.state()
            self.assertEqual(len(calls), after_go + 1)

    def test_page_readability_contract(self):
        self.assertIn('--muted:#999999', PAGE)
        self.assertIn('.tag.info{', PAGE)
        self.assertRegex(PAGE, r'body\{[^}]*font-size:13\.5px')
        self.assertRegex(PAGE, r'#explore\{[^}]*white-space:normal')
        self.assertNotRegex(PAGE, r'#explore\{[^}]*text-overflow:ellipsis')
        self.assertNotIn('grayscale', PAGE)
        self.assertIn('function dots(', PAGE)
        self.assertIn('dots(el_,6)', PAGE)
        self.assertIn('dots(pct.toFixed(1),5)', PAGE)
        self.assertIn('dots(camRate.toFixed(1),5)', PAGE)
        self.assertIn('id="cam_frame"', PAGE)
        self.assertIn('<div id="cand" class="candbar"></div>', PAGE)
        self.assertIn('@media(max-width:1360px){.row4{grid-template-columns:1fr 1fr}}', PAGE)
        self.assertNotIn('max-width:1280px', PAGE)
        self.assertRegex(PAGE, r'\.ev b\{[^}]*flex-shrink:0')
        self.assertRegex(PAGE, r'\.ev span\{[^}]*min-width:0;overflow-wrap:anywhere')
        self.assertTrue(PAGE.split('<script>')[1].split('</script>')[0].endswith('poll();\n'))

    def test_readability_js_regressions(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as root:
            d = Dashboard(root, '/synthetic/rgb')
            self.addCleanup(d.destroy_node)
            g = OccupancyGrid(); g.header.frame_id = 'map'
            g.info.width = g.info.height = 4; g.info.resolution = .5
            g.data = [100] + [0] * 15
            d.on_map(g)
            scan = LaserScan(header=Header(frame_id='map'), ranges=[1., float('inf')], range_max=3.)
            for _ in range(3):
                d.on_scan(scan)
            odom = Odometry(); odom.twist.twist.linear.x = .23
            with patch.object(d, 'pose_in_map', return_value=(1., 2., 0.)):
                d.on_odom(odom)
            d.on_plan(NavPath(header=g.header, poses=[PoseStamped(), PoseStamped()]))
            d.on_camera(d.bridge.cv2_to_imgmsg(np.zeros((20, 30, 3), np.uint8), 'bgr8'))
            d.on_debug(d.bridge.cv2_to_imgmsg(np.zeros((20, 30, 3), np.uint8), 'bgr8'))
            target = dict(id=17, x=1., y=2., confirmed=True, observations=3, quality_observations=2, closest_m=1.35)
            d.set('mission', dict(state='running', targets=[target], elapsed_sec=20, time_limit_sec=180))
            d.set('guard', dict(utc=time.time(), blocked='bumper', active=True, command=[.2, 0], wheels=True, battery=.88, docked=False))
            d.on_json('explore', String(data=json.dumps(dict(
                goal=dict(x=1, y=2, yaw=0, kind='frontier'),
                waypoints=[[0, 0, 0], [1, 2, 0]],
                scan_sectors=[[-115.00005729577954, -59.000057295779555]],
                scan_skipped=False,
            ))))
            d.on_json('candidates', String(data=json.dumps(dict(frame='map', candidates=[dict(id=42, x=1, y=2, score=.8, range=2, bearing=0, px=30)]))))
            Path(root, 'run_args.json').write_text(json.dumps(dict(speed=.3, max_w=.7, targets=3)))
            Path(root, 'perception_metrics.json').write_text(json.dumps(dict(
                paired=11, candidates=5, observations=3, tf_failed=2, detector='mac_aruco_nano'
            )))
            events = [
                dict(event='started', time=10.0),
                dict(event='navigate', time=12.0, kind='explore', x=1.0, y=2.0),
                dict(event='scan', time=18.0, angle_rad=1.5),
                dict(event='recovery_start', time=22.0, why='stuck'),
                dict(event='recovery_end', time=25.0, outcome='done', moved_m=0.4),
                dict(event='target_confirmed', time=27.0, id=17, closest=1.35),
            ]
            Path(root, 'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
            state = d.state()
            state['robot'] = [1, 2, 0]
            self.assertTrue(state['aruco_active'])
            self.assertEqual(state['perception']['tf_failed'], 2)
            self.assertEqual(state['recent_events'][0]['event'], 'target_confirmed')
            self.render(
                state,
                extra={
                    'explore': '-115~-59°',
                    'perc': 'var(--warn)',
                    'events': 'var(--ok)',
                    'cam_badge': 'ArUco 검출',
                },
                absent={'explore': '000057'},
                class_checks={'cam_frame': 'frame aruco', 'cam_badge': 'tag ok'},
            )

    def render(self, state, extra=None, absent=None, class_checks=None):
        # Exercise the same async tick and draw as Firefox. A no-op canvas records draw calls.
        if state.get('map') is not None:
            self.assertNotIn('image_png', state['map'])
        script = PAGE.split('<script>')[1].split('</script>')[0].removesuffix('poll();\n')
        ids = re.findall(r'id="([^"]+)"', PAGE)
        pre = 'const data=' + json.dumps(state) + ';const ids=' + json.dumps(ids) + ';'
        pre += """
        let drawn=0; const ctx=new Proxy({}, {get:()=>()=>{drawn++}});
        const nodes=Object.fromEntries(ids.map(i=>[i,{checked:true,getContext:()=>ctx,
          addEventListener(type, handler){this[type]=handler;}}]));
        const document={getElementById:i=>nodes[i]};
        const images=[]; class Image{width=4;height=4;constructor(){images.push(this);}}
        const calls=[];const fetch=async(u,o)=>{calls.push([u,o]);return {json:async()=>data}};
        const atob=t=>typeof imports!=='undefined'?String.fromCharCode(...imports.gi.GLib.base64_decode(t)):Buffer.from(t,'base64').toString('latin1');
        """
        assertions = {'speed': '0.23', 'kpi_v': '0.23', 'markers': '17', 'clock': str(int(state['mission']['elapsed_sec'])) + ' / ' + str(int(state['mission']['time_limit_sec'])),
                      'found': '1', 'budget': '복구 3초', 'guard': 'bumper', 'sensors': 'Hz', 'perc': '11',
                      'explore': '0~90', 'cand': '42', 'bar': '<i', 'state': 'running', 'cam': 'camera.mjpg'}
        if state['mission']['elapsed_sec'] == 20:
            assertions['eta'] = '60초'
        if extra:
            assertions.update(extra)
        post = (
            'await tick();'
            'const expected=' + json.dumps(assertions) + ';'
            'const forbidden=' + json.dumps(absent or {}) + ';'
            'const clsExpected=' + json.dumps(class_checks or {}) + ';'
        ) + """
        for(const [k,v] of Object.entries(expected))if(!String(nodes[k].innerHTML||nodes[k].textContent||nodes[k].src).includes(v))throw Error(k);
        for(const [k,v] of Object.entries(forbidden)){
          const txt=String(nodes[k].innerHTML||nodes[k].textContent||nodes[k].src||'');
          for(const item of (Array.isArray(v)?v:[v]))if(txt.includes(item))throw Error('unexpected:'+k+':'+item);
        }
        for(const [k,v] of Object.entries(clsExpected))if(nodes[k].className!==v)throw Error('class:'+k+':'+nodes[k].className);
        if(images.length!==1||images[0].src!=='/map.png?v='+data.map.version)throw Error('missing map');
        const camSrcBefore=nodes.cam.src;
        await tick();if(images.length!==1)throw Error('same pending image reloaded');
        if(nodes.cam.src!==camSrcBefore)throw Error('camera stream restarted on state poll');
        images[0].onload();if(drawn<20)throw Error('overlays not drawn');
        data.map={...data.map,version:data.map.version+1};await tick();
        if(images.length!==2||images[1].src!=='/map.png?v='+data.map.version)throw Error('new map skipped');
        images[1].onload();if(mapMeta.version!==data.map.version)throw Error('wrong map metadata');
        const prior=drawn;nodes.global.checked=false;nodes.global.change();
        if(drawn<=prior)throw Error('layer toggle did not redraw');
        data.candidates=data.explore=null;await tick();
        if(!nodes.cand.textContent.includes('데이터 없음')||!nodes.explore.textContent.includes('데이터 없음'))throw Error('missing topics');
        await act('estop');const [u,o]=calls.at(-1);
        if(u!=='/action/estop'||o.method!=='POST'||o.headers['Content-Type']!=='application/json'||o.headers['X-Dashboard-Token']!==TOKEN)throw Error('button request lacks token/JSON');
        """
        runner = shutil.which('gjs') or shutil.which('node')
        if runner is None:
            print('SKIP page JS check: neither gjs nor node installed')
            return
        with tempfile.NamedTemporaryFile(suffix='.mjs', mode='w') as f:
            cmd = [runner, '-m', f.name] if Path(runner).name == 'gjs' else [runner, f.name]
            f.write(pre + script + post); f.flush(); subprocess.run(cmd, check=True, timeout=15)


class FakeNode:
    map_png = None
    def __init__(self): self.calls, self.logged = [], []
    def log_operator(self, event, **fields): self.logged.append((event, fields))
    def state(self): return {'ok': True}
    def camera_bytes(self): return None
    def action(self, name):
        self.calls.append(name); return 'done'


class ControlCsrfTest(unittest.TestCase):
    """Control POSTs accept only the dashboard's own page: Host, Origin, JSON type and token."""
    TOKEN = 'test-token-0123456789'

    def setUp(self):
        self.node = FakeNode()
        self.server = make_server(self.node, 0, self.TOKEN, ['127.0.0.1:18770'])
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, body=None, **headers):
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        self.addCleanup(conn.close)
        headers.setdefault('Host', f'127.0.0.1:{self.port}')
        conn.request(method, path, body=body, headers=headers)
        r = conn.getresponse()
        self.headers = r.headers
        return r.status, r.read()

    def post(self, **over):
        h = {'Content-Type': 'application/json', 'X-Dashboard-Token': self.TOKEN,
             'Origin': f'http://127.0.0.1:{self.port}'}
        h.update(over)
        return self.request('POST', '/action/estop', '{}', **{k: v for k, v in h.items() if v is not None})[0]

    def test_page_and_state_unchanged(self):
        code, body = self.request('GET', '/')
        self.assertEqual(code, 200)
        self.assertIn(f"const TOKEN='{self.TOKEN}'", body.decode())
        self.assertNotIn(TOKEN_SLOT, body.decode())
        self.assertEqual(self.headers['X-Frame-Options'], 'DENY')
        self.assertEqual(self.headers['Content-Security-Policy'], "frame-ancestors 'none'")
        self.assertEqual(self.request('GET', '/state.json'), (200, b'{"ok": true}'))
        # A rebound/foreign Host may still view, but never receives the token.
        code, body = self.request('GET', '/', Host=f'evil.example:{self.port}')
        self.assertEqual(code, 200)
        self.assertNotIn(self.TOKEN, body.decode())

    def test_server_id_header_and_isolation(self):
        code, body = self.request('GET', '/')
        self.assertEqual(code, 200)
        sid = self.headers['X-Dashboard-Server-Id']
        self.assertTrue(sid)
        text = body.decode()
        self.assertIn(f"const SERVER_ID='{sid}'", text)
        self.assertNotIn(SERVER_SLOT, text)
        state_code, state_body = self.request('GET', '/state.json')
        self.assertEqual((state_code, state_body), (200, b'{"ok": true}'))
        self.assertEqual(self.headers['X-Dashboard-Server-Id'], sid)

        code_evil, body_evil = self.request('GET', '/', Host=f'evil.example:{self.port}')
        self.assertEqual(code_evil, 200)
        self.assertNotIn(self.TOKEN, body_evil.decode())
        self.assertIn(f"const SERVER_ID='{sid}'", body_evil.decode())

        other = make_server(self.node, 0, self.TOKEN)
        other_port = other.server_address[1]
        threading.Thread(target=other.serve_forever, daemon=True).start()
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        conn = http.client.HTTPConnection('127.0.0.1', other_port, timeout=5)
        self.addCleanup(conn.close)
        conn.request('GET', '/', headers={'Host': f'127.0.0.1:{other_port}'})
        r2 = conn.getresponse()
        r2.read()
        self.assertNotEqual(r2.headers['X-Dashboard-Server-Id'], sid)

    def test_accepts_own_page(self):
        self.assertEqual(self.post(), 200)
        self.assertEqual(self.post(Origin=None, Host=f'localhost:{self.port}'), 200)
        self.assertEqual(self.post(Host='127.0.0.1:18770', Origin='http://127.0.0.1:18770'), 200)
        self.assertEqual(self.node.calls, ['estop'] * 3)

    def test_refuses_cross_site(self):
        for over in [dict(**{'X-Dashboard-Token': None}), dict(**{'X-Dashboard-Token': 'wrong'}),
                     dict(Host=f'evil.example:{self.port}'), dict(Host='127.0.0.1:9999'),
                     dict(Origin='http://evil.example'), dict(Origin='null'),
                     dict(Origin=f'http://localhost:{self.port}.evil.example'),
                     dict(**{'Content-Type': 'text/plain'}), dict(**{'Content-Type': None})]:
            with self.subTest(over=over):
                self.assertEqual(self.post(**over), 403)
        self.assertEqual(self.request('POST', '/action/release', '{}')[0], 403)
        self.assertEqual(self.node.calls, [])
        self.assertEqual({e for e, _ in self.node.logged}, {'dashboard_refused'})
        self.assertIn('Origin', {f['reason'] for _, f in self.node.logged})

    def test_empty_token_never_matches(self):
        self.server.shutdown(); self.server.server_close()
        self.server = make_server(self.node, 0, '')
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close); self.addCleanup(self.server.shutdown)
        self.assertEqual(self.post(**{'X-Dashboard-Token': ''}), 403)
        self.assertEqual(self.node.calls, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
