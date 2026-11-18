"""Behavioral checks for uncertainty, actual RGB-D coverage, and goal roles."""
import json
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from osp_exploration.core import LandmarkTrack
from osp_exploration.explorer import Explorer


def test_correlated_frames_do_not_make_uncertainty_disappear():
    t=LandmarkTrack()
    t.observe([1.,2.,.4],1.)
    cov=t.covariance.copy()
    for _ in range(100):t.observe([1.,2.,.4],1.)
    assert np.allclose(t.covariance,cov)
    assert np.linalg.eigvalsh(cov).min()>=.05**2


def test_one_jump_rejected_but_consistent_near_reobservation_can_recover():
    t=LandmarkTrack()
    for _ in range(5):t.observe([1.,0.,.4],2.)
    assert not t.observe([2.,0.,.4],1.,0.)
    assert np.allclose(t.point,[1.,0.,.4])
    for stamp in [.2,.4,.6,.81]:accepted=t.observe([2.,0.,.4],1.,stamp)
    assert accepted and t.last_reset and t.generation==1
    assert np.allclose(t.point,[2.,0.,.4])


def test_inconsistent_or_distant_jumps_never_reinitialize():
    t=LandmarkTrack();t.observe([1.,0.,.4],1.)
    for i in range(30):
        assert not t.observe([3.+i%2,0.,.4],1.,i*.2)
        assert not t.observe([4.,0.,.4],3.,i*.2)
    assert t.generation==0


@pytest.fixture
def explorer(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID','73');rclpy.init();n=Explorer()
    n.running=True;n.run_id='test';n.now=lambda:10.
    n.map=OccupancyGrid();n.map.info.width=40;n.map.info.height=40;n.map.info.resolution=.1
    n.map.info.origin.orientation.w=1.;a=np.zeros((40,40),np.int16);a[[0,-1],:]=100;a[:,[0,-1]]=100;n.map.data=a.ravel().tolist()
    try:yield n
    finally:n.destroy_node();rclpy.shutdown()


def test_successful_action_without_camera_never_claims_surface_coverage(explorer):
    n=explorer;n.kind='navigate';n.active_goal={'x':1.,'y':1.,'yaw':0.,'search_view':True}
    f=Future();f.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,result=SimpleNamespace(error_code=0)))
    n.finished(f)
    assert not n.observed_surfaces and not n.completed_views and not n.sector_visits


def test_coverage_requires_current_same_run_camera_evidence(explorer):
    n=explorer
    for run,stamp in [('wrong',10.),('test',8.),('test',11.)]:
        n.on_camera_observation(String(data=json.dumps({'run_id':run,'stamp':stamp,'pose':[1.,1.,0.],'fov':1.1})))
    assert not n.observed_surfaces
    n.on_camera_observation(String(data=json.dumps({'run_id':'test','stamp':9.9,'pose':[1.,1.,0.],'fov':1.1})))
    assert n.observed_surfaces and n.camera_evidence_count==1


def test_stable_mapping_hint_survives_until_search_but_not_forever(explorer):
    n=explorer;n.now=lambda:200.
    marker={'id':248,'observations':8,'confirmed':False,'captured':False,'last_seen':25.,'covariance':(np.eye(3)*.01).tolist()}
    msg=String(data=json.dumps({'run_id':'test','markers':[marker]}))
    n.on_detections(msg);assert len(n.cues)==1 and not n.cues[0]['confirmed']
    n.now=lambda:626.;n.on_detections(msg);assert not n.cues


@pytest.mark.parametrize('view,marker,tree',[(False,None,'navigate_transit.xml'),(True,None,'navigate_inspect.xml'),(False,86,'navigate_inspect.xml')])
def test_goal_checker_is_selected_by_goal_role(explorer,view,marker,tree):
    n=explorer;n.inspection_target=marker;n.send=Mock();n.navigate({'x':1.,'y':1.,'yaw':0.,'distance':1.,'search_view':view})
    goal=n.send.call_args.args[1]
    assert Path(goal.behavior_tree).name==tree and Path(goal.behavior_tree).is_file()
