"""Recording exports and HTTP routes cover recording and authorized mission controls."""
import io,json,threading,urllib.request,urllib.error,zipfile
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from osp_exploration.dashboard_store import RecordingStore
from osp_exploration.dashboard import handler


def test_recording_preserves_rotated_origin_camera_and_metadata(tmp_path):
    s=RecordingStore(tmp_path);m=s.start(['/map']);key=m['id']
    grid=np.array([[0,100],[-1,0]],np.int16)
    s.sample({'camera_stamp':{'sec':123},'markers':[{'id':7,'x':1.,'y':2.}]},(grid,.05,(-2.,3.,.4)),b'jpeg-test')
    with pytest.raises(ValueError):s.export(key)
    s.stop();p=s.export(key)
    with zipfile.ZipFile(p) as z:
        assert z.read(key+'/camera/000000.jpg')==b'jpeg-test'
        state=json.loads(z.read(key+'/latest_state.json'));assert state['camera_stamp']['sec']==123
        import yaml
        assert yaml.safe_load(z.read(key+'/map.yaml'))['origin']==[-2.,3.,.4]
        assert z.read(key+'/map.pgm').split(b'\n',3)[3]==bytes([205,254,254,0])
    assert RecordingStore(tmp_path).sessions()[0]['samples']==1


def test_directory_traversal_and_symlink_exports_are_rejected(tmp_path):
    s=RecordingStore(tmp_path)
    for key in ['../../etc','/etc','web_../abc']:
        with pytest.raises(ValueError):s.export(key)
    m=s.start([]);s.stop();outside=tmp_path.parent/'outside-dashboard-test';outside.write_text('private');(tmp_path/m['id']/'outside').symlink_to(outside)
    with zipfile.ZipFile(s.export(m['id'])) as z:assert not any(x.endswith('/outside') for x in z.namelist())


def test_failed_bag_process_is_reported_without_losing_telemetry(tmp_path):
    s=RecordingStore(tmp_path);s.start([]);s.bag=Mock();s.bag.poll.return_value=2
    s.sample({'received':True});assert 'rosbag exited' in s.error
    s.stop();assert s.sessions()[0]['bag_error']


@pytest.fixture
def web(tmp_path):
    node=SimpleNamespace(lock=threading.RLock(),store=RecordingStore(tmp_path),token='test-token',page=b'<html>test</html>',map_png=None,camera=None,snapshot=lambda:{'mission':{}},rgb_topic='/rgb',get_parameter=lambda k:SimpleNamespace(value='/'+k),action=Mock(return_value=(200,{'message':'ok'})))
    server=ThreadingHTTPServer(('127.0.0.1',0),handler(node));server.daemon_threads=True
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield node,f'http://127.0.0.1:{server.server_port}'
    finally:server.shutdown();server.server_close()


def post(base,path,token='test-token',origin=None):
    headers={'Content-Type':'application/json','X-Session-Token':token}
    if origin:headers['Origin']=origin
    return urllib.request.urlopen(urllib.request.Request(base+path,data=b'{}',headers=headers),timeout=5)


def test_recording_controls_are_independent_of_motion(web):
    n,base=web
    state=json.load(urllib.request.urlopen(base+'/api/state'));assert state['token']=='test-token'
    m=json.load(post(base,'/api/record/start'));n.store.sample({'markers':[]});post(base,'/api/record/stop').close()
    data=urllib.request.urlopen(base+'/api/download?id='+m['id']).read();assert zipfile.is_zipfile(io.BytesIO(data))
    n.action.assert_not_called()
    for path in ['/api/mission/start','/action/unknown','/cmd_vel']:
        with pytest.raises(urllib.error.HTTPError) as e:post(base,path)
        assert e.value.code==404


def test_motion_actions_use_the_authorized_dispatch(web):
    node,base=web
    for action in ('go','estop','release','abort'):
        assert json.load(post(base,'/action/'+action))=={'message':'ok'}
        node.action.assert_called_with(action)
    with pytest.raises(urllib.error.HTTPError) as error:
        post(base,'/action/estop',token='wrong')
    assert error.value.code==403
    assert node.action.call_count==4


def test_post_requires_token_and_same_origin(web):
    _,base=web
    for token,origin in [('wrong',None),('test-token','http://evil.example')]:
        with pytest.raises(urllib.error.HTTPError) as e:post(base,'/api/record/start',token,origin)
        assert e.value.code==403


def test_dashboard_always_draws_robot_trail_and_real_launch_tuning():
    from pathlib import Path
    pkg = Path(__file__).parents[1]
    html = (pkg / 'web' / 'dashboard.html').read_text()
    trail_idx = html.index("line(S.trail,'#60a5fa')")
    overlay_idx = html.index("if($('overlays').checked)")
    # Past robot trajectory must render outside the optional overlays toggle.
    assert trail_idx < overlay_idx

    launch_src = (pkg / 'launch' / 'stack.launch.py').read_text()
    assert '0.36, 0.72, 0.70, 1.05, -0.10' in launch_src
    assert "'enable_unread_hints':sim" in launch_src
    assert "'marker_backend':'nano'" in launch_src
