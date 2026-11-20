"""Preserve the physical map footprint and the suspended cabinet opening."""
from pathlib import Path
import importlib.util,json,xml.etree.ElementTree as E
import numpy as np
ROOT=Path(__file__).resolve().parents[4]
spec=importlib.util.spec_from_file_location('measured_generator',ROOT/'kookmin_gazebo/scripts/generate_measured_world.py')
generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)


def test_rectangle_union_is_exact_including_holes_and_isolated_cells():
    mask=np.random.default_rng(4).random((50,70))>.7;mask[10:20,10:50]=True;mask[12:17,20:30]=False
    coverage=np.zeros(mask.shape,np.int16)
    for r0,r1,c0,c1 in generator.rectangles(mask):coverage[r0:r1,c0:c1]+=1
    assert np.array_equal(coverage,mask.astype(np.int16))


def test_semantic_world_preserves_source_and_replaces_raster_with_straight_walls_and_furniture():
    assets=ROOT/'kookmin_gazebo/models/measured_studio_20261106';m=json.loads((assets/'metadata.json').read_text());data=np.load(assets/'measured_masks.npz')
    assert m['native_occupied_cells']==m['source_occupied_cells_preserved_in_reference']==9106
    assert np.array_equal(data['wall']|data['furniture'],data['occupied'])
    assert not (data['wall']&data['furniture']).any()
    for name in ('wall','furniture'):
        assert sum((r1-r0)*(c1-c0) for r0,r1,c0,c1 in generator.rectangles(data[name]))==int(data[name].sum())
    world=E.parse(ROOT/'kookmin_gazebo/worlds/studio_measured_20261106.sdf').getroot().find('world')
    names=[v.get('name') for v in world.findall('model')]
    assert 'suspended_cabinet' in names and 'locker_bank' not in names
    assert sum(n.startswith('table_') for n in names)==15
    assert sum(n.startswith('chair_') for n in names)==60
    assert 'measured_walls' not in names and 'measured_interior' not in names
    walls=world.findall("model[@name='straight_studio_walls']//collision")
    assert len(walls)==11
    for box in walls:
        assert box.find('geometry/box') is not None
        assert list(map(float,box.findtext('pose').split()))[3:]==[0,0,0]
    for table in world.findall('model'):
        if table.get('name','').startswith('table_'):
            assert len(table.findall('.//collision'))==5
    assert m['spawn_map_clearance_m']>=.35


def test_cabinet_collision_is_above_robot_and_training_targets_are_separate():
    world=E.parse(ROOT/'kookmin_gazebo/worlds/studio_measured_20261106.sdf').getroot().find('world')
    for collision in world.findall("model[@name='suspended_cabinet']//collision"):
        pose=list(map(float,collision.findtext('pose').split()));size=list(map(float,collision.findtext('geometry/box/size').split()))
        assert pose[2]-size[2]/2>=.69  # No ground-connected cabinet collision.
    mission=E.parse(ROOT/'kookmin_gazebo/worlds/studio_measured_mission.sdf').getroot().find('world')
    assert sum(n.get('name','').startswith('training_target_') for n in mission.findall('model'))==3
