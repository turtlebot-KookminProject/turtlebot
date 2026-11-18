#!/usr/bin/env python3
"""Plot exported occupancy grid and observed target IDs, independent of ground truth."""
import argparse,json,math
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
c=yaml.safe_load((a.results/'map.yaml').read_text());im=np.array(Image.open(a.results/c['image']));h,w=im.shape;r=c['resolution'];ox,oy,yaw=c['origin'];fig,ax=plt.subplots(figsize=(9,8));tf=Affine2D().rotate(yaw).translate(ox,oy)+ax.transData
ax.imshow(im,cmap='gray',vmin=0,vmax=255,origin='upper',extent=[0,w*r,0,h*r],transform=tf)
box=np.array([[0,0],[w*r,0],[w*r,h*r],[0,h*r]])@np.array([[math.cos(yaw),math.sin(yaw)],[-math.sin(yaw),math.cos(yaw)]])+[ox,oy]
ax.set_xlim(box[:,0].min()-.3,box[:,0].max()+.3);ax.set_ylim(box[:,1].min()-.3,box[:,1].max()+.3)
for m in json.loads((a.results/'markers.json').read_text())['markers']:
 ax.plot(m['x'],m['y'],'o',color='limegreen',markersize=8);ax.annotate(f'ID {m["id"]}',(m['x'],m['y']),xytext=(6,8),textcoords='offset points',color='darkgreen')
ax.plot(0,0,'b^',label='Start / map origin');ax.set_aspect('equal');ax.set(xlabel='map X [m]',ylabel='map Y [m]',title='Observed SLAM map and RGB-D target estimates');ax.legend();fig.tight_layout();out=a.output or a.results/'map_with_markers.png';fig.savefig(out,dpi=160);print(out)
