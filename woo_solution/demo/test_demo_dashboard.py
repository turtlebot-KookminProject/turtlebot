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
from sensor_msgs.msg import LaserScan
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header, String
from demo_dashboard import Dashboard, PAGE, TOKEN_SLOT, make_server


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
            g.data = [100]+[0]*15
            d.on_map(g); d.on_map(g)
            self.assertEqual(d.map_version, 1)
            self.assertEqual(cv2.imdecode(np.frombuffer(d.map_png,np.uint8),0).shape,(4,4))
            for key in ('local','global'):
                d.on_cost(key,g)
                self.assertEqual(base64.b64decode(d.costs[key]['data']),bytes([100]+[0]*15))  # small grids are not pooled
            scan = LaserScan(header=Header(frame_id='map'),ranges=[1.,float('inf')],range_max=3.)
            for _ in range(3): d.on_scan(scan)
            self.assertEqual(d.layers['scan'],[[1.,0.]])
            polygon = PolygonStamped(header=g.header); polygon.polygon.points=[Point32(x=1.),Point32(y=1.),Point32()]
            d.on_polygon(polygon); d.on_cloud(create_cloud_xyz32(g.header,[(1.,2.,0.)]))
            self.assertEqual(d.layers['virtual'],[[1.,2.]])
            odom = Odometry(); odom.twist.twist.linear.x=.23
            with patch.object(d,'pose_in_map',return_value=(1.,2.,0.)): d.on_odom(odom)
            p=NavPath(header=g.header,poses=[PoseStamped(),PoseStamped()]); d.on_plan(p)
            d.on_camera(d.bridge.cv2_to_imgmsg(np.zeros((20,30,3),np.uint8),'bgr8'))
            self.assertEqual(d.camera_bytes()[:2],b'\xff\xd8')
            target=dict(id=17,x=1.,y=2.,confirmed=True,observations=3,quality_observations=2,closest_m=1.)
            d.set('mission',dict(state='running',targets=[target],elapsed_sec=20,time_limit_sec=180))
            d.set('guard',dict(utc=time.time(),blocked='bumper',active=True,command=[.2,0],wheels=True,battery=.88,docked=False))
            d.on_json('explore',String(data=json.dumps(dict(goal=dict(x=1,y=2,yaw=0,kind='frontier'),waypoints=[[0,0,0],[1,2,0]],scan_sectors=[[0,90]],scan_skipped=False))))
            d.on_json('candidates',String(data=json.dumps(dict(frame='map',candidates=[dict(id=42,x=1,y=2,score=.8,range=2,bearing=0,px=30)]))))
            d.set('blocked',dict(zones=[dict(x=1,y=2,radius_m=.2)]))
            Path(root,'run_args.json').write_text(json.dumps(dict(speed=.3,max_w=.7,targets=3)))
            Path(root,'perception_metrics.json').write_text('{"paired":11}')
            Path(root,'events.jsonl').write_text('\n'.join(json.dumps(dict(event=k,time=t)) for t,k in [(10,'started'),(12,'navigate'),(18,'scan'),(22,'recovery_start'),(25,'recovery_end')]))
            state=d.state(); state['robot']=[1,2,0]
            self.assertEqual(state['budget'],dict(drive=6,scan=4,recovery=3,idle=7))
            self.assertEqual(state['measured'],[.23,0.]); self.assertTrue(state['trail'])
            self.assertEqual(len(state['layers']['footprint']),3)
            self.render(state)
            d.action('estop'); d.action('nonsense')
            rows=[json.loads(l) for l in Path(root,'operator_events.jsonl').read_text().splitlines()]
            self.assertEqual([(r['event'],r['action'],r['source'],r['mission_state']) for r in rows],
                             [('dashboard_action','estop','dashboard','running'),('dashboard_action','nonsense','dashboard','running')])

    def test_restart_on_finished_and_trigger_feedback(self):
        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as fake_home:
            d = Dashboard(root, '/synthetic/rgb')
            self.addCleanup(d.destroy_node)
            Path(root, 'run_args.json').write_text(json.dumps(dict(dev_glass_guard=True)))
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
            self.assertIn('field.sh stop', script)
            self.assertIn('field.sh start ', script)
            self.assertNotIn('start-real', script)
            self.assertIn('field.sh go', script)

            d.unit_active = lambda _unit: True
            msg_busy = d.action('go')
            self.assertEqual(msg_busy, '재시작이 이미 진행 중입니다.')
            self.assertEqual(len(spawned), 1)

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

    def render(self,state):
        # Exercise the same async tick and draw as Firefox. A no-op canvas records draw calls.
        script = PAGE.split('<script>')[1].split('</script>')[0].removesuffix('poll();\n')
        ids=re.findall(r'id="([^"]+)"',PAGE)
        pre='const data='+json.dumps(state)+';const ids='+json.dumps(ids)+';'
        pre+="""
        let drawn=0; const ctx=new Proxy({}, {get:()=>()=>{drawn++}});
        const nodes=Object.fromEntries(ids.map(i=>[i,{checked:true,getContext:()=>ctx,
          addEventListener(type, handler){this[type]=handler;}}]));
        const document={getElementById:i=>nodes[i]};
        const images=[]; class Image{width=4;height=4;constructor(){images.push(this);}}
        const calls=[];const fetch=async(u,o)=>{calls.push([u,o]);return {json:async()=>data}}; const atob=t=>String.fromCharCode(...imports.gi.GLib.base64_decode(t));
        """
        assertions={'speed':'0.23','markers':'17','clock':'20 / 180','found':'1','eta':'60초','budget':'복구 3초','guard':'bumper','sensors':'Hz','perc':'11','explore':'0~90','cand':'42','bar':'<i','state':'running','cam':'camera.jpg'}
        post='await tick();const expected='+json.dumps(assertions)+';'+"""
        for(const [k,v] of Object.entries(expected))if(!String(nodes[k].innerHTML||nodes[k].textContent||nodes[k].src).includes(v))throw Error(k);
        if(images.length!==1||!images[0].src.startsWith('data:image/png;base64,'))throw Error('missing map');
        await tick();if(images.length!==1)throw Error('same pending image reloaded');
        images[0].onload();if(drawn<20)throw Error('overlays not drawn');
        data.map={...data.map,version:data.map.version+1};await tick();
        if(images.length!==2)throw Error('new map skipped');
        images[1].onload();if(mapMeta.version!==data.map.version)throw Error('wrong map metadata');
        const prior=drawn;nodes.global.checked=false;nodes.global.change();
        if(drawn<=prior)throw Error('layer toggle did not redraw');
        data.candidates=data.explore=null;await tick();
        if(!nodes.cand.textContent.includes('데이터 없음')||!nodes.explore.textContent.includes('데이터 없음'))throw Error('missing topics');
        await act('estop');const [u,o]=calls.at(-1);
        if(u!=='/action/estop'||o.method!=='POST'||o.headers['Content-Type']!=='application/json'||o.headers['X-Dashboard-Token']!==TOKEN)throw Error('button request lacks token/JSON');
        """
        # The page-JS check needs gjs (GNOME desktop, present on the operator VM). Headless servers such as
        # the DEV chroot lack it: run the Python half there and print the skip instead of failing.
        if shutil.which('gjs') is None:
            print('SKIP page JS check: gjs not installed (run this test on the operator VM)')
            return
        with tempfile.NamedTemporaryFile(suffix='.mjs',mode='w') as f:
            f.write(pre+script+post);f.flush();subprocess.run(['gjs','-m',f.name],check=True,timeout=15)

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


if __name__=='__main__': unittest.main(verbosity=2)
