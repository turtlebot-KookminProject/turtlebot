"""Prior reuse must never make unknown interior or old furniture traversable."""
from pathlib import Path
import math
import numpy as np
from osp_exploration.wall_prior import WallPrior,long_wall_points
from osp_exploration.core import world_to_cell,reliable_marker_hint

PRIOR=Path(__file__).parents[1]/'config/studio_wall_prior.yaml'


def test_prior_contains_walls_only_and_no_historical_free_interior():
    p=WallPrior(PRIOR)
    assert set(np.unique(p.grid))=={-1,100}
    for x,y in [(4.,3.),(9.,6.),(14.,8.)]:
        r,c=world_to_cell(x,y,p.origin,p.res);assert p.grid[r,c]==-1


def test_full_wall_alignment_without_position_or_heading_hint():
    p=WallPrior(PRIOR);yaw=.32;R=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]]);t=np.array([7.8,1.2]);live=(p.points-t)@R
    result=p.register(live,2,full_points=live)
    assert result['ok'],result
    assert np.linalg.norm(np.asarray(result['t'])-t)<.15
    assert abs(result['yaw']-yaw)<.03


def test_single_wall_never_locks_even_with_heading_hint():
    p=WallPrior(PRIOR);line=np.c_[np.linspace(0,10,200),np.zeros(200)]
    assert not p.register(line,1,0.)['ok']


def test_fusion_preserves_unknown_and_todays_obstacle():
    p=WallPrior(PRIOR);g=np.full((240,420),-1,np.int16);origin=(0.,0.,0.);res=.05
    r,c=world_to_cell(4.,3.,origin,res);g[r,c]=100
    r,c=world_to_cell(4.5,3.,origin,res);g[r,c]=0
    reg={'R':np.eye(2).tolist(),'t':[0.,0.]};fused,fo,known=p.fuse(g,res,origin,reg)
    for x,y,v in [(4.,3.,100),(4.5,3.,0),(9.,6.,-1)]:
        r,c=world_to_cell(x,y,fo,res);assert fused[r,c]==v
    assert 0.<known<.1


def test_nonparallel_long_supports_reject_small_boxes():
    a=np.full((180,240),-1,np.int16);a[10,10:230]=100;a[10:170,10]=100;a[80:100,80]=100
    points,axes=long_wall_points(a,.05,(0,0,0))
    assert axes==2 and len(points)>100
    assert not np.any((points[:,0]>3)&(points[:,0]<5)&(points[:,1]>3))


def test_repeated_uncertain_marker_is_not_a_reliable_hint():
    assert reliable_marker_hint({'observations':3,'covariance':(np.eye(3)*.04).tolist()})
    assert not reliable_marker_hint({'observations':30,'covariance':(np.eye(3)*2).tolist()})
    assert not reliable_marker_hint({'observations':5,'covariance':(-np.eye(3)*.01).tolist()})


def test_registration_needs_three_consistent_results_and_holds_on_loss(monkeypatch):
    import rclpy
    from concurrent.futures import Future
    from osp_exploration.prior_mapper import PriorMapper
    monkeypatch.setenv('ROS_DOMAIN_ID','78');rclpy.init();node=PriorMapper()
    good={'ok':True,'R':np.eye(2).tolist(),'t':[1.,2.],'yaw':0.,'inlier':.9,'median_m':.03}
    try:
        for i in range(3):
            node.future=Future();node.future.set_result(good.copy());node.tick()
            assert (node.reg is not None)==(i==2)
        for i in range(3):
            node.future=Future();node.future.set_result({'ok':False});node.tick()
        assert node.reg['t'] == good['t']
        shifted=dict(good,t=[2.,2.],yaw=math.radians(4))
        for _ in range(3):
            node.future=Future();node.future.set_result(shifted);node.tick()
        assert np.allclose(node.reg['t'],[1.1,2.])
        assert math.isclose(node.reg['yaw'],math.radians(.5))
    finally:node.close();node.destroy_node();rclpy.shutdown()


def test_first_prior_application_records_time_transform_and_before_after(tmp_path,monkeypatch):
    import json,rclpy
    from concurrent.futures import Future
    from nav_msgs.msg import OccupancyGrid
    from osp_exploration.prior_mapper import PriorMapper
    monkeypatch.setenv('ROS_DOMAIN_ID','78');rclpy.init();node=PriorMapper()
    try:
        node.running=True;node.output=tmp_path;node.mission_elapsed=42.
        msg=OccupancyGrid();msg.info.width=20;msg.info.height=20;msg.info.resolution=.05;msg.info.origin.orientation.w=1.;msg.data=[-1]*400;node.live=msg
        node.last_job=float('inf')
        good={'ok':True,'R':np.eye(2).tolist(),'t':[8.,1.2],'yaw':0.,'inlier':.9,'median_m':.03}
        for _ in range(3):
            node.future=Future();node.future.set_result(good.copy());node.tick()
        d=tmp_path/'prior_application';event=json.loads((d/'first_application.json').read_text())
        assert event['event']=='prior_applied' and event['mission_elapsed_s']>=42.
        assert event['registration']['t']==[8.,1.2]
        assert (d/'live_before/map.pgm').is_file() and (d/'fused_after/map.pgm').is_file()
        events=[json.loads(s) for s in (tmp_path/'prior_alignment_events.jsonl').read_text().splitlines()]
        assert sum(e['event']=='prior_applied' for e in events)==1
    finally:node.close();node.destroy_node();rclpy.shutdown()


def test_fused_wall_raster_has_no_phantom_frontiers_after_interior_is_observed():
    from osp_exploration.core import frontier_goals
    p=WallPrior(PRIOR)
    for yaw in (0.,.17):
        R=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        # A large entirely observed live region; outside polygon stays unknown.
        g=np.zeros((650,650),np.int16);origin=(-15.,-15.,0.)
        f,o,_=p.fuse(g,.05,origin,{'R':R.tolist(),'t':[8.,1.2]})
        assert not frontier_goals(f,.05,o,(0.,1.),radius=.32,min_cells=12)


def test_prior_relocks_immediately_on_180_flip_and_withdraws_on_persistent_mismatch(monkeypatch):
    import rclpy
    from concurrent.futures import Future
    from osp_exploration.prior_mapper import PriorMapper
    monkeypatch.setenv('ROS_DOMAIN_ID','79');rclpy.init();node=PriorMapper()
    true_t=np.array([8.,1.2]);true_yaw=0.
    live_true=node.prior.points-true_t
    flipped_R=[[-1.,0.],[0.,-1.]]
    flipped={'ok':True,'R':flipped_R,'t':[16.5,10.6],'yaw':math.pi,'inlier':.78,'median_m':.06,'wall_cells':180,'ambiguity_ratio':1.05}
    correct={'ok':True,'R':np.eye(2).tolist(),'t':true_t.tolist(),'yaw':true_yaw,'inlier':.95,'median_m':.02,'wall_cells':360,'ambiguity_ratio':1.35}
    try:
        # 1) Lock initially on wrong 180-deg pose.
        for _ in range(3):
            node.future=Future();node.future.set_result(flipped.copy());node.tick()
        assert node.reg is not None and math.isclose(abs(node.reg['yaw']),math.pi,abs_tol=1e-3)
        # 2) Live wall points confirm true pose -> 3 consistent registrations snap immediately.
        node.live_pts=live_true
        ev_wrong=node.prior.evaluate(live_true,node.reg)
        assert ev_wrong is not None and ev_wrong['inlier']<.45
        for _ in range(3):
            node.future=Future();node.future.set_result(correct.copy());node.tick()
        assert np.allclose(node.reg['t'],true_t,atol=1e-3)
        assert abs(node.reg['yaw']-true_yaw)<1e-3
        assert any(e['event']=='prior_relocked' for e in node.pending_events)
        # 3) If live walls later disagree persistently with no replacement, withdraw after 3 cycles.
        node.live_pts=live_true+np.array([18.,18.])
        for i in range(3):
            node.future=Future();node.future.set_result({'ok':False});node.tick()
            assert (node.reg is None)==(i==2)
        assert any(e['event']=='prior_withdrawn' for e in node.pending_events)
    finally:node.close();node.destroy_node();rclpy.shutdown()
