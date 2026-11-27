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


def test_failed_capture_leaves_after_timeout_and_backs_off(explorer):
    node=explorer;node.running=True;node.inspection_stage='capture';node.inspection_target=42
    node.now=lambda:7.;node.inspection_started=0.;node.inspection_status=Mock()
    node.tick()
    assert node.inspection_target is None and node.capture_retry[42]==67.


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


def test_mapping_preempts_travel_for_an_observed_marker(explorer):
    node=explorer;node.running=True;node.phase='MAPPING';node.kind='navigate'
    node.goal_handle=Mock();node.now=lambda:10.;node.progress=NavigationProgress(9.)
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import TransformStamped
    node.map=OccupancyGrid();node.map.info.width=40;node.map.info.height=40;node.map.info.resolution=.1;node.map.info.origin.orientation.w=1.;node.map.data=[0]*1600
    tf=TransformStamped();tf.transform.translation.x=1.;tf.transform.translation.y=1.;node.tf=Mock();node.tf.lookup_transform.return_value=tf
    node.cues=[{'id':42,'x':2.,'y':1.,'normal_x':-1.,'normal_y':0.}]
    node.tick()
    node.goal_handle.cancel_goal_async.assert_called_once()


@pytest.mark.parametrize('succeeded',[True,False])
def test_view_coverage_recorded_only_after_successful_arrival(explorer,succeeded):
    import numpy as np
    from nav_msgs.msg import OccupancyGrid
    node=explorer;node.now=lambda:10.;node.kind='navigate';node.phase='SEARCHING'
    node.active_goal={'x':2.,'y':1.,'yaw':0.,'search_view':True}
    grid=np.zeros((30,30),np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
    m=OccupancyGrid();m.info.width=30;m.info.height=30;m.info.resolution=.1
    m.info.origin.orientation.w=1.;m.data=grid.ravel().tolist();node.map=m
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED if succeeded else GoalStatus.STATUS_ABORTED,result=SimpleNamespace(error_code=0)))
    if succeeded:
        import json
        from std_msgs.msg import String
        node.running=True
        node.on_camera_observation(String(data=json.dumps({'run_id':node.run_id,'stamp':10.,'pose':[2.,1.,0.],'fov':1.1})))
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
    node=explorer;node.capture_failed={248};node.last_robot_xy=(0.,0.);node.now=lambda:10.
    assert not node.retry_is_useful({'id':248,'x':10.,'y':0.})
    assert node.retry_is_useful({'id':86,'x':10.,'y':0.})
    assert node.retry_is_useful({'id':248,'x':1.,'y':0.,'last_seen':9.})
    node.capture_failures[248]=2
    assert not node.retry_is_useful({'id':248,'x':1.,'y':0.,'last_seen':9.})
    node.first_pass_complete=True
    assert not node.retry_is_useful({'id':248,'x':10.,'y':0.})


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


def test_mapping_budget_reserves_time_for_camera_search(explorer):
    node=explorer;node.elapsed_wall=149.
    assert node.mapping_search_transition() is None
    node.elapsed_wall=150.
    assert node.mapping_search_transition()=='mapping_time_budget'


def test_coarse_coverage_transition_needs_registered_prior_and_minimum_time(explorer):
    node=explorer;node.prior_status={'known_interior_fraction':.95};node.elapsed_wall=80.
    assert node.mapping_search_transition() is None
    node.prior_locked=True;node.elapsed_wall=59.
    assert node.mapping_search_transition() is None
    node.elapsed_wall=60.
    assert node.mapping_search_transition()=='coarse_interior_observed'


def test_camera_frame_arriving_after_action_result_completes_view_once(explorer):
    import json
    from std_msgs.msg import String
    from nav_msgs.msg import OccupancyGrid
    node=explorer;node.running=True;node.now=lambda:10.;node.kind='navigate';node.phase='SEARCHING'
    node.map=OccupancyGrid();node.map.info.width=30;node.map.info.height=30;node.map.info.resolution=.1
    node.map.info.origin.orientation.w=1.;node.map.data=[0]*900
    node.active_goal={'x':2.,'y':1.,'yaw':0.,'search_view':True,'sector_visits':0}
    done=Future();done.set_result(SimpleNamespace(status=GoalStatus.STATUS_SUCCEEDED,result=SimpleNamespace(error_code=0)))
    node.finished(done);assert node.pending_view and not node.sector_visits
    node.now=lambda:10.5
    node.on_camera_observation(String(data=json.dumps({'run_id':node.run_id,'stamp':10.4,'pose':[2.,1.,0.],'fov':1.1})))
    node.tick();node.tick()
    assert node.pending_view is None and node.sector_visits=={(0,0):1}
    assert node.coverage_sweep is not None


def test_arrival_without_a_camera_frame_times_out_without_false_coverage(explorer):
    node=explorer;node.running=True;node.now=lambda:13.
    node.pending_view={'x':1.,'y':1.,'yaw':0.,'search_view':True};node.pending_view_since=10.
    node.tick()
    assert node.pending_view is None and not node.sector_visits and node.failed_views


def test_visual_capture_alignment_uses_fresh_sensor_bearing_and_nav2(explorer):
    node=explorer;node.running=True;node.now=lambda:10.;node.inspection_stage='capture';node.inspection_target=42
    node.inspection_started=9.;node.capture_arrived=9.;node.navigate=Mock();node.inspection_status=Mock()
    node.capture_feedback={'run_id':node.run_id,'id':42,'stamp':9.9,'quality':{'center_fraction':[.65,.5]},'yaw_correction':-.2,'robot_pose':[1.,2.,.2]}
    node.tick()
    assert node.inspection_stage=='approach' and node.alignment_attempts==1
    g=node.navigate.call_args.args[0];assert g['x']==1. and g['y']==2. and abs(g['yaw'])<1e-6
    assert g['reason']=='visual_alignment'


def test_unreachable_marker_does_not_repeatedly_cancel_a_valid_travel_goal(explorer):
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import TransformStamped
    node=explorer;node.running=True;node.phase='SEARCHING';node.kind='navigate';node.goal_handle=Mock()
    node.now=lambda:10.;node.progress=NavigationProgress(9.)
    node.map=OccupancyGrid();node.map.info.width=40;node.map.info.height=40;node.map.info.resolution=.1;node.map.info.origin.orientation.w=1.;node.map.data=[0]*1600
    tf=TransformStamped();tf.transform.translation.x=1.;tf.transform.translation.y=1.;node.tf=Mock();node.tf.lookup_transform.return_value=tf
    node.cues=[{'id':42,'x':8.,'y':1.,'normal_x':-1.,'normal_y':0.}]
    node.tick();node.tick()
    node.goal_handle.cancel_goal_async.assert_not_called()
    assert node.capture_retry[42]==15.


def test_surface_facing_view_does_not_add_an_arbitrary_sector_center_spin(explorer):
    node=explorer;node.now=lambda:10.
    node.complete_camera_view({'x':2.,'y':1.,'yaw':0.,'search_view':True,'sector_visits':0,'reason':'surface_coverage'})
    assert node.sector_visits=={(0,0):1} and node.coverage_sweep is None

def test_unknown_beyond_seed_search_triggers_bounded_scan(explorer):
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import TransformStamped
    node=explorer
    node.running=True
    node.drive_by_search=True
    node.nav=Mock()
    node.spin=Mock()
    node.send=Mock()
    node.tf=Mock()
    tf=TransformStamped()
    tf.transform.rotation.w=1.
    tf.transform.translation.x=tf.transform.translation.y=1.05
    node.tf.lookup_transform.return_value=tf
    node.map=OccupancyGrid()
    node.map.info.width=node.map.info.height=20
    node.map.info.resolution=.1
    node.map.info.origin.orientation.w=1.
    node.map.data=[0 if col<6 else -1 for row in range(20) for col in range(20)]
    node.tick()
    node.tick()
    node.send.assert_called_once()
    assert node.send.call_args.args[0] is node.spin
    assert node.send.call_args.args[2]=='spin'


def test_unread_hint_near_confirmed_marker_is_not_revisited(explorer):
    import numpy as np
    node = explorer
    node.phase = 'SEARCHING'
    node.now = lambda: 10.
    node.capture_positions = {32: [2., 2.]}
    node.small_hints = [{'id': -1, 'unread': True, 'point': [2.2, 2.1],
                         'direction': [1., 0.], 'last_seen': 9., 'short_edge_px': 10}]
    assert node.small_hint_goal(np.zeros((50, 50)), .1, (0., 0., 0.), (1., 1.)) is None


def test_marker_without_surface_normal_can_preempt_using_observer(explorer):
    from nav_msgs.msg import OccupancyGrid
    from geometry_msgs.msg import TransformStamped
    node = explorer
    node.running = True
    node.phase = 'MAPPING'
    node.kind = 'navigate'
    node.goal_handle = Mock()
    node.now = lambda: 10.
    node.progress = NavigationProgress(9.)
    node.map = OccupancyGrid()
    node.map.info.width = node.map.info.height = 50
    node.map.info.resolution = .1
    node.map.info.origin.orientation.w = 1.
    node.map.data = [0] * 2500
    tf = TransformStamped()
    tf.transform.translation.x = tf.transform.translation.y = 1.
    node.tf = Mock()
    node.tf.lookup_transform.return_value = tf
    node.cues = [{'id': 42, 'x': 2., 'y': 1., 'observer_xy': [1., 1.], 'last_seen': 9.}]
    node.tick()
    node.goal_handle.cancel_goal_async.assert_called_once()
