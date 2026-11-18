"""Regression checks for the stop/scan loop seen in the saved studio run."""
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from osp_exploration.core import NavigationProgress
from osp_exploration.explorer import Explorer


def test_continuous_progress_survives_old_45_second_deadline():
    progress=NavigationProgress(0.)
    for seconds in range(0,121,5):
        progress.update(20.-seconds*.1,float(seconds))
        assert not progress.stalled(float(seconds),20.)
    assert progress.stalled(141.,20.)


def test_distance_noise_does_not_keep_a_stuck_goal_alive():
    progress=NavigationProgress(0.)
    progress.update(3.,0.)
    for seconds in range(1,25):progress.update(3.-.001*seconds,float(seconds))
    assert progress.stalled(24.,20.)


@pytest.fixture
def explorer(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID','68')
    rclpy.init();node=Explorer()
    try:yield node
    finally:node.destroy_node();rclpy.shutdown()


def test_stalled_goal_cancelled_once_without_followup_rotation(explorer):
    node=explorer;node.running=True;node.kind='navigate';node.goal_handle=Mock()
    handle=node.goal_handle;node.now=lambda:60.;node.progress=NavigationProgress(0.)
    node.tick();node.tick()
    handle.cancel_goal_async.assert_called_once()
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_CANCELED,result=SimpleNamespace(error_code=0)))
    node.finished(done)
    assert not node.need_spin and node.goal_handle is None


def test_moving_goal_is_kept_and_inspection_scans_only_after_success(explorer):
    node=explorer;node.running=True;node.kind='navigate';node.goal_handle=Mock()
    handle=node.goal_handle;node.now=lambda:90.;node.progress=NavigationProgress(0.)
    node.progress.update(1.,89.);node.tick()
    handle.cancel_goal_async.assert_not_called()
    node.scan_after_goal=True
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,result=SimpleNamespace(error_code=0)))
    node.finished(done)
    assert node.need_spin


def test_initial_empty_nav2_feedback_does_not_poison_progress(explorer):
    node=explorer;node.kind='navigate';node.now=lambda:1.;node.progress=NavigationProgress(0.)
    node.feedback(SimpleNamespace(feedback=SimpleNamespace(distance_remaining=0.)))
    node.feedback(SimpleNamespace(feedback=SimpleNamespace(distance_remaining=4.)))
    node.now=lambda:15.
    node.feedback(SimpleNamespace(feedback=SimpleNamespace(distance_remaining=3.)))
    assert not node.progress.stalled(30.,20.)


def test_capture_ack_releases_hold_immediately(explorer):
    node=explorer;node.running=True;node.inspection_stage='capture';node.inspection_target=42
    node.captured={42};node.now=lambda:2.;node.inspection_started=1.;node.inspection_status=Mock()
    node.tick()
    node.inspection_status.assert_called_with('idle')
    assert node.inspection_target is None and node.inspection_stage==''


def test_failed_capture_leaves_after_three_seconds_and_backs_off(explorer):
    node=explorer;node.running=True;node.inspection_stage='capture';node.inspection_target=42
    node.now=lambda:4.;node.inspection_started=0.;node.inspection_status=Mock()
    node.tick()
    assert node.inspection_target is None and node.capture_retry[42]==64.


def test_old_unconfirmed_marker_cue_does_not_restart_an_approach(explorer):
    import json
    from std_msgs.msg import String
    node=explorer;node.run_id='test';node.now=lambda:20.
    node.on_detections(String(data=json.dumps({'run_id':'test','markers':[
        {'id':1,'observations':4,'confirmed':False,'captured':False,'last_seen':10.},
        {'id':2,'observations':4,'confirmed':False,'captured':False,'last_seen':19.},
        {'id':3,'observations':4,'confirmed':True,'captured':False,'last_seen':10.}]})))
    assert [m['id'] for m in node.cues]==[2,3]


def test_mapping_waits_for_frontiers_and_stable_map(explorer):
    import numpy as np
    node=explorer;node.mapping_started=0.;node.now=lambda:50.
    grid=np.zeros((30,30),dtype=np.int16)
    assert not node.mapping_complete(grid,[{'distance':3.}])
    assert not node.mapping_complete(grid,[])
    node.now=lambda:64.
    assert not node.mapping_complete(grid,[])
    node.now=lambda:66.
    assert node.mapping_complete(grid,[])
    assert not node.mapping_complete(grid,[{'distance':1.}])


def test_map_growth_restarts_mapping_settle_window(explorer):
    import numpy as np
    node=explorer;node.mapping_started=0.;node.now=lambda:50.
    assert not node.mapping_complete(np.zeros((20,20)),[])
    node.now=lambda:65.
    assert not node.mapping_complete(np.zeros((30,30)),[])
    node.now=lambda:81.
    assert node.mapping_complete(np.zeros((30,30)),[])


def test_mapping_does_not_cancel_travel_for_a_marker(explorer):
    node=explorer;node.running=True;node.phase='MAPPING';node.kind='navigate'
    node.goal_handle=Mock();node.now=lambda:10.;node.progress=NavigationProgress(9.)
    node.cues=[{'id':42,'normal_x':1.}]
    node.tick()
    node.goal_handle.cancel_goal_async.assert_not_called()


@pytest.mark.parametrize('succeeded',[True,False])
def test_view_coverage_recorded_only_after_successful_arrival(explorer,succeeded):
    import numpy as np
    from nav_msgs.msg import OccupancyGrid
    node=explorer;node.now=lambda:10.;node.kind='navigate';node.phase='SEARCHING'
    node.active_goal={'x':1.,'y':1.,'yaw':0.,'search_view':True}
    grid=np.zeros((30,30),np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
    m=OccupancyGrid();m.info.width=30;m.info.height=30;m.info.resolution=.1
    m.info.origin.orientation.w=1.;m.data=grid.ravel().tolist();node.map=m
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED if succeeded else GoalStatus.STATUS_ABORTED,result=SimpleNamespace(error_code=0)))
    if succeeded:
        import json
        from std_msgs.msg import String
        node.running=True
        node.on_camera_observation(String(data=json.dumps({'run_id':node.run_id,'stamp':10.,'pose':[1.,1.,0.],'fov':1.1})))
    node.finished(done)
    assert bool(node.observed_surfaces)==succeeded
    assert bool(node.failed_views)==(not succeeded)
    assert not node.need_spin
    if succeeded:assert node.view_hold_until==11.


def test_only_successful_camera_arrival_completes_a_sector(explorer):
    from nav_msgs.msg import OccupancyGrid
    node=explorer;node.now=lambda:10.;node.kind='navigate';node.phase='SEARCHING'
    node.map=OccupancyGrid();node.map.info.width=50;node.map.info.height=50;node.map.info.resolution=.1
    node.map.info.origin.orientation.w=1.;node.map.data=[0]*2500
    node.active_goal={'x':1.,'y':1.,'yaw':0.,'search_view':True}
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_ABORTED,result=SimpleNamespace(error_code=0)))
    node.finished(done);assert not node.completed_views and not node.sector_visits
    node.last_camera_evidence={'stamp':10.,'pose':[1.,1.,0.]}
    node.kind='navigate';done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,result=SimpleNamespace(error_code=0)))
    node.finished(done);assert node.sector_visits=={(0,0):1} and len(node.completed_views)==1


def test_new_region_schedules_short_sweep_toward_region_center(explorer):
    import math
    from nav_msgs.msg import OccupancyGrid
    node=explorer;node.now=lambda:10.;node.kind='navigate';node.phase='SEARCHING'
    node.map=OccupancyGrid();node.map.info.width=50;node.map.info.height=50;node.map.info.resolution=.1
    node.map.info.origin.orientation.w=1.;node.map.data=[0]*2500
    node.active_goal={'x':1.,'y':1.,'yaw':math.pi,'search_view':True,'sector_visits':0}
    node.last_camera_evidence={'stamp':10.,'pose':[1.,1.,math.pi]}
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,result=SimpleNamespace(error_code=0)))
    node.finished(done)
    assert node.coverage_sweep['angle']==-math.pi/2
    assert node.sector_visits=={(0,0):1}


def test_failed_far_capture_does_not_preempt_unvisited_regions(explorer):
    node=explorer;node.capture_failed={248};node.last_robot_xy=(0.,0.)
    assert not node.retry_is_useful({'id':248,'x':10.,'y':0.})
    assert node.retry_is_useful({'id':86,'x':10.,'y':0.})
    assert node.retry_is_useful({'id':248,'x':1.,'y':0.})
    node.first_pass_complete=True
    assert node.retry_is_useful({'id':248,'x':10.,'y':0.})


def test_prior_lock_switches_to_unknown_interior_mapping(explorer):
    import json
    from std_msgs.msg import String
    from rclpy.parameter import Parameter
    node=explorer;node.set_parameters([Parameter('prior_enabled',value=True)])
    node.run_id='r';node.running=True;node.phase='WALL_MAPPING'
    node.on_prior(String(data=json.dumps({'run_id':'r','locked':True,'registration':{'inlier':.9},'known_interior_fraction':.4})))
    assert node.phase=='INTERIOR_MAPPING' and node.prior_locked
    node.on_prior(String(data=json.dumps({'run_id':'r','locked':False})))
    assert node.phase=='MAPPING' and not node.prior_locked
