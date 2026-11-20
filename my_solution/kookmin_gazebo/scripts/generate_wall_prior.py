#!/usr/bin/env python3
"""Rasterize only corrected fixed walls; historical interior stays unknown."""
import json,hashlib,xml.etree.ElementTree as E
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
ROOT=Path(__file__).resolve().parents[1]
def build():
    meta=json.loads((ROOT/'models/measured_studio_20261106/metadata.json').read_text())
    left,right,south,north=meta['straight_wall_inner_bounds'];res=.05;origin=[left-.3,south-.3,0.]
    shape=(int(np.ceil((north-south+.6)/res)),int(np.ceil((right-left+.6)/res)))
    rr,cc=np.indices(shape);x=origin[0]+(cc+.5)*res;y=origin[1]+(rr+.5)*res;occupied=np.zeros(shape,bool)
    world=E.parse(ROOT/'worlds/studio_measured_20261106.sdf')
    for b in world.findall(".//model[@name='straight_studio_walls']//collision"):
        p=list(map(float,b.findtext('pose').split()));size=list(map(float,b.findtext('geometry/box/size').split()))
        occupied|=(abs(x-p[0])<=size[0]/2)&(abs(y-p[1])<=size[1]/2)
    out=ROOT.parent/'ros2_ws/src/osp_exploration/config';image=out/'studio_wall_prior.pgm'
    Image.fromarray(np.flipud(np.where(occupied,0,205).astype(np.uint8))).save(image)
    cfg={'image':image.name,'resolution':res,'origin':origin,'room_bounds':[left,right,south,north],
         'boundary_polygon':meta['boundary_polygon'],'occupied_thresh':.65,'free_thresh':.196,'negate':0,
         'source':'Measured 2026-11-06 SLAM; fixed walls rectified segment by segment, southern recess preserved. No historical furniture or free interior.',
         'source_map_sha256':meta['source_map_sha256'],'prior_image_sha256':hashlib.sha256(image.read_bytes()).hexdigest()}
    (out/'studio_wall_prior.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));return cfg
if __name__=='__main__':print(json.dumps(build(),indent=2))
