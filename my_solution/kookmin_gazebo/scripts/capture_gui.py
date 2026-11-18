#!/usr/bin/env python3
"""Capture the running Gazebo window via X11/XWayland, including top camera view.
Requires xwininfo, xwd, python3-pil. Does not change the scene or camera.
"""
import re,struct,subprocess,tempfile
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[1]
s=subprocess.check_output(['xwininfo','-root','-tree'],text=True)
m=re.search(r'(0x[0-9a-f]+) "Gazebo Sim": \("gz-sim-gui"',s)
if not m:raise SystemExit('No Gazebo X11 window found; run the world first.')
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'capture.xwd';subprocess.run(['xwd','-silent','-id',m[1],'-out',str(p)],check=True)
 data=p.read_bytes();h=struct.unpack('>25I',data[:100]);assert h[1]==7 and h[2]==2 and h[13] in (4,5)
 raw='BGR' if h[11]==24 else 'BGRX'
 image=Image.frombytes('RGB',(h[4],h[5]),data[h[0]+h[19]*12:],'raw',raw,h[12],1)
 target=R/'docs/gazebo_top_down.png';image.save(target);print(target)
