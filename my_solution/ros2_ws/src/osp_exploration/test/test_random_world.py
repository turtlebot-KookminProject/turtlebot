"""Seeded physical validity, unchanged walls, and real surface attachment."""
import importlib.util,json,math,sys
from pathlib import Path
import xml.etree.ElementTree as E
import cv2
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT/'kookmin_gazebo/scripts'))
spec=importlib.util.spec_from_file_location('random_world',ROOT/'kookmin_gazebo/scripts/generate_random_world.py')
generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)


@pytest.mark.parametrize('seed',[7,101,20261110])
def test_random_scene_preserves_walls_and_makes_accessible_attached_markers(tmp_path,seed):
    path,manifest,m=generator.build(seed,tmp_path)
    world=E.parse(path).find('world');base=E.parse(ROOT/'kookmin_gazebo/worlds/studio_measured_20261106.sdf').find('world')
    def wall_boxes(w):return [(n.findtext('pose'),n.findtext('geometry/box/size')) for n in w.findall("model[@name='straight_studio_walls']//collision")]
    assert wall_boxes(world)==wall_boxes(base)
    names=[n.get('name') for n in world.findall('model')]
    assert not any(n.startswith(('table_','chair_','training_target_')) for n in names)
    assert sum(n.startswith('random_obstacle_') for n in names)==12
    assert sum(n.startswith('random_target_') for n in names)==3
    assert len({t['marker_size_m'] for t in m['targets']})==3
    assert {t['mount_kind'] for t in m['targets']}=={'wall','obstacle'}
    grid=generator.validation_grid(world,m['obstacles'],m['unchanged_wall_inner_bounds'],m['config'],m['spawn_world_xy_yaw'])
    assert grid['reachable_fraction']>.995
    objects={o['name']:o for o in m['obstacles']}
    d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    from osp_exploration.inspection import marker_view_goal
    for t in m['targets']:
        cue={'x':t['position_xyz'][0],'y':t['position_xyz'][1],'normal_x':t['normal_xy'][0],'normal_y':t['normal_xy'][1]}
        actual_grid=np.where(grid['free'],0,100)
        assert marker_view_goal(actual_grid,grid['resolution'],(*grid['origin'],0),m['spawn_world_xy_yaw'][:2],cue,.32) is not None
        assert t['reachable_standoffs_evaluation_only']
        assert not world.findall(f"model[@name='random_target_{t['id']}']//collision")
        _,ids,_=cv2.aruco.detectMarkers(cv2.imread(str(tmp_path/t['reference_image'])),d)
        assert ids is not None and t['id'] in ids.flatten()
        if t['mount_kind']=='obstacle':
            o=objects[t['host']];dx=t['surface_xy'][0]-o['center_xy'][0];dy=t['surface_xy'][1]-o['center_xy'][1];a=o['yaw']
            local=[math.cos(a)*dx+math.sin(a)*dy,-math.sin(a)*dx+math.cos(a)*dy]
            assert min(abs(abs(local[k])-o['size_xy'][k]/2) for k in [0,1])<1e-6
            assert t['position_xyz'][2]+t['paper_size_m']/2<o['height']


def test_seed_reproduces_geometry_and_new_seed_changes_layout(tmp_path):
    p,_,a=generator.build(73,tmp_path/'first');q,_,b=generator.build(73,tmp_path/'repeat');_,_,c=generator.build(74,tmp_path/'other')
    assert p.read_bytes()==q.read_bytes() and a==b
    assert a['obstacles']!=c['obstacles'] and a['targets']!=c['targets']
