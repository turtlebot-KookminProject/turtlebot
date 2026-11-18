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


def test_registration_needs_three_consistent_results_and_withdraws_on_loss(monkeypatch):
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
        assert node.reg is None
    finally:node.close();node.destroy_node();rclpy.shutdown()
