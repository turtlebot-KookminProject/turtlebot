#!/usr/bin/env python3
"""실측 책상 배치를 유지하고 의자 대신 책상 다리 표식 3개를 배치한다."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from generate_random_world import ROOT, attach_marker


def build(output):
    source = ROOT / 'worlds/studio_measured_20261106.sdf'
    tree = ET.parse(source)
    world = tree.getroot().find('world')
    world.set('name', 'studio_desk_legs')
    for model in world.findall('model'):
        if model.get('name', '').startswith(('chair_', 'training_target_')):
            world.remove(model)

    output.mkdir(parents=True, exist_ok=True)
    assets = output / 'desk_leg_marker_assets'
    assets.mkdir(exist_ok=True)
    size, height = .034, .34
    targets = []
    for marker_id, name, leg_name, yaw in (
        (101, 'table_0_1', 'leg_0_0', -math.pi/2),
        (237, 'table_1_4', 'leg_1_0', 0.),
        (548, 'table_2_2', 'leg_0_1', math.pi/2),
    ):
        table = world.find(f"model[@name='{name}']")
        leg = table.find(f"link/collision[@name='{leg_name}_collision']")
        tx, ty = map(float, table.findtext('pose').split()[:2])
        lx, ly = map(float, leg.findtext('pose').split()[:2])
        width, depth, leg_height = map(float, leg.findtext('geometry/box/size').split())
        paper = size*9/7
        assert paper <= min(width, depth) and paper/2 < height < leg_height-paper/2
        normal = (math.cos(yaw), math.sin(yaw))
        point = (tx+lx+normal[0]*(width/2+.004), ty+ly+normal[1]*(depth/2+.004))
        attach_marker(world, marker_id, point, height, yaw, size, assets)
        targets.append({'id':marker_id,'host':f'{name}/{leg_name}',
                        'position_xyz':[*point,height],'normal_xy':list(normal),
                        'marker_size_m':size,'paper_size_m':paper})
    path = output / 'studio_desk_legs.sdf'
    ET.indent(tree)
    tree.write(path, encoding='utf-8', xml_declaration=True)
    metadata = json.loads((ROOT/'models/measured_studio_20261106/metadata.json').read_text())
    path.with_suffix('.json').write_text(json.dumps({
        'evaluation_only':True, 'world_file':path.name, 'asset_directory':assets.name,
        'spawn_world_xy_yaw':metadata['spawn_world_xy_yaw'], 'targets':targets,
    }, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'worlds')
    build(parser.parse_args().output_dir)
