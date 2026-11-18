"""Batching must retain geometry used by physics, LiDAR, and RGB detection."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
import pytest
from osp_exploration.sim_performance import optimize_world,box_mesh


def test_box_mesh_preserves_rotated_bounds_and_outward_faces():
    visual=E.fromstring('<visual><pose>2 3 4 0 0 1.5707963267948966</pose><geometry><box><size>2 4 6</size></box></geometry></visual>')
    vertices,normals,indices=box_mesh(visual);v=np.array(vertices)
    assert np.allclose(v.min(axis=0),[0,2,1])
    assert np.allclose(v.max(axis=0),[4,4,7])
    for i in range(0,len(indices),3):
        a,b,c=(v[indices[i+j]] for j in range(3))
        assert np.dot(np.cross(b-a,c-a),normals[indices[i]])>0


def test_studio_batching_keeps_collisions_and_marker_materials(tmp_path):
    source=Path(__file__).resolve().parents[4]/'kookmin_gazebo/worlds/kookmin_mission.sdf'
    before=source.read_bytes();original=E.fromstring(before)
    result=optimize_world(source,tmp_path);optimized=E.parse(result).getroot()
    assert source.read_bytes()==before
    assert [E.tostring(c) for c in original.findall('.//collision')]==[E.tostring(c) for c in optimized.findall('.//collision')]
    assert len(optimized.findall('.//visual'))<len(original.findall('.//visual'))/5
    ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
    for m in optimized.findall('.//mesh/uri'):
        from urllib.parse import unquote,urlparse
        mesh=E.parse(unquote(urlparse(m.text).path))
        triangles=mesh.findall('.//c:triangles',ns)
        assert triangles and all(int(t.get('count'))>0 for t in triangles)
    # Preserve all rendered triangles and per-material box surfaces.
    original_faces=len(original.findall('.//visual'))*12
    new_faces=12*len(optimized.findall('.//visual/geometry/box'))
    for dae in result.parent.glob('*.dae'):
        new_faces+=sum(int(t.get('count')) for t in E.parse(dae).findall('.//c:triangles',ns))
    assert new_faces==original_faces
    assert optimize_world(source,tmp_path)==result


def test_performance_profile_sets_bounded_step_and_preserves_material_faces(tmp_path):
    source=Path(__file__).resolve().parents[4]/'kookmin_gazebo/worlds/kookmin_mission.sdf'
    result=optimize_world(source,tmp_path)
    original=E.parse(source);optimized=E.parse(result)
    assert float(optimized.findtext('./world/physics/max_step_size'))==.01
    def material_key(visual):
        return tuple((child.tag,(child.text or '').strip()) for child in visual.find('material'))
    before={}
    for v in original.findall('.//visual'):before[material_key(v)]=before.get(material_key(v),0)+12
    after={};ns={'c':'http://www.collada.org/2005/11/COLLADASchema'}
    for v in optimized.findall('.//visual'):
        mesh=v.findtext('geometry/mesh/uri')
        faces=sum(int(t.get('count')) for t in E.parse(mesh).findall('.//c:triangles',ns)) if mesh else 12
        key=material_key(v);after[key]=after.get(key,0)+faces
    assert after==before
    with pytest.raises(ValueError):optimize_world(source,tmp_path,physics_step=.02)


def test_relocated_cache_regenerates_absolute_mesh_uris(tmp_path):
    import shutil
    source=Path(__file__).resolve().parents[4]/'kookmin_gazebo/worlds/kookmin_mission.sdf'
    first=optimize_world(source,tmp_path/'old');shutil.copytree(tmp_path/'old',tmp_path/'new')
    result=optimize_world(source,tmp_path/'new')
    assert result.parent.name!=first.parent.name
    for uri in E.parse(result).findall('.//mesh/uri'):
        assert Path(uri.text).exists() and (tmp_path/'new').resolve() in Path(uri.text).resolve().parents
