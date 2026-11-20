#!/usr/bin/env python3
"""Offline Jazzy dashboard acceptance: synthetic ROS messages + actual page JS (gjs)."""
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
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
from demo_dashboard import Dashboard, PAGE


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

    def render(self,state):
        # Exercise the same async tick and draw as Firefox. A no-op canvas records draw calls.
        script = PAGE.split('<script>')[1].split('</script>')[0].split('mapImg.onload=draw')[0]
        ids=re.findall(r'id="([^"]+)"',PAGE)
        pre='const data='+json.dumps(state)+';const ids='+json.dumps(ids)+';'
        pre+="""
        let drawn=0; const ctx=new Proxy({}, {get:()=>()=>{drawn++}});
        const nodes=Object.fromEntries(ids.map(i=>[i,{checked:true,getContext:()=>ctx}]));
        const document={getElementById:i=>nodes[i]}; class Image{width=4;height=4;complete=true;}
        const fetch=async()=>({json:async()=>data}); const atob=t=>String.fromCharCode(...imports.gi.GLib.base64_decode(t));
        """
        assertions={'speed':'0.23','markers':'17','clock':'20 / 180','found':'1','eta':'60초','budget':'복구 3초','guard':'bumper','sensors':'Hz','perc':'11','explore':'0~90','cand':'42','bar':'<i','state':'running','cam':'camera.jpg'}
        post='await tick();const expected='+json.dumps(assertions)+';'+"""
        for(const [k,v] of Object.entries(expected))if(!String(nodes[k].innerHTML||nodes[k].textContent||nodes[k].src).includes(v))throw Error(k);
        if(drawn<20)throw Error('overlays not drawn');data.candidates=data.explore=null;await tick();
        if(!nodes.cand.textContent.includes('데이터 없음')||!nodes.explore.textContent.includes('데이터 없음'))throw Error('missing topics');
        """
        # The page-JS check needs gjs (GNOME desktop, present on the operator VM). Headless servers such as
        # the DEV chroot lack it: run the Python half there and print the skip instead of failing.
        if shutil.which('gjs') is None:
            print('SKIP page JS check: gjs not installed (run this test on the operator VM)')
            return
        with tempfile.NamedTemporaryFile(suffix='.mjs',mode='w') as f:
            f.write(pre+script+post);f.flush();subprocess.run(['gjs','-m',f.name],check=True,timeout=15)

if __name__=='__main__': unittest.main(verbosity=2)
