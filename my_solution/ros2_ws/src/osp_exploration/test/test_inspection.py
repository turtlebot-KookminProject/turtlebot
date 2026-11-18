import json
import numpy as np
import cv2
from osp_exploration.inspection import surface_normal,marker_view_goal,capture_quality,save_capture


def test_normal_and_frontal_capture_reject_motion_and_oblique_views(tmp_path):
    K=np.array([[100.,0,100],[0,100.,100],[0,0,1]])
    corners=np.array([[80,80],[120,80],[120,120],[80,120]])
    normal=surface_normal(np.ones((200,200),np.float32),corners,K)
    assert np.allclose(normal,[0,0,-1])
    okay,quality=capture_quality(corners,200,200,[0,0,1],normal,0.,0.,1.)
    assert okay
    assert not capture_quality(corners,200,200,[0,0,1],normal,.1,0.,1.)[0]
    assert not capture_quality(corners,200,200,[0,0,1],normal,0.,.2,1.)[0]
    assert not capture_quality(corners,200,200,[0,0,1],normal,0.,0.,.2)[0]
    assert not capture_quality(corners,200,200,[.5,0,1],normal,0.,0.,1.)[0]
    image=np.zeros((200,200,3),np.uint8);image[:,:,1]=123
    record=save_capture(tmp_path,42,image,{'image_stamp':10.,'quality':quality})
    assert np.array_equal(cv2.imread(record['image']),image)
    assert json.load(open(record['metadata']))['quality']['stationary_seconds']==1.


def test_observed_surface_goal_is_in_front_and_does_not_cross_wall():
    grid=np.zeros((60,60),dtype=np.int16);grid[[0,-1],:]=100;grid[:,[0,-1]]=100
    marker={'x':3.,'y':.1,'normal_x':0.,'normal_y':1.}
    goal=marker_view_goal(grid,.1,(0,0,0),(3.,3.),marker)
    assert goal and abs(goal['x']-3.)<.1 and .8<goal['y']<1.5
    assert abs(goal['yaw']+np.pi/2)<.1
    grid[20,:]=100  # Every stand-off is disconnected from the robot.
    assert marker_view_goal(grid,.1,(0,0,0),(3.,3.),marker) is None


def test_level_scan_keeps_wall_and_rejects_ground_hits():
    from types import SimpleNamespace as S
    from osp_exploration.scan_projector import level_ranges
    t=S(translation=S(x=0.,y=0.,z=.2),rotation=S(x=0.,y=0.,z=0.,w=1.))
    output=level_ranges([1.],0.,.01,t,.1,20.)
    assert np.count_nonzero(np.isfinite(output))==1 and np.nanmin(output)==1.
    # The same beam hitting the floor during forward chassis pitch is invalid,
    # not a new obstacle at one metre in the occupancy map.
    t.rotation=S(x=0.,y=np.sin(.1),z=0.,w=np.cos(.1))
    assert not np.isfinite(level_ranges([1.],0.,.01,t,.1,20.)).any()


def test_simulated_imu_preserves_tilt_tf_but_ekf_input_is_level(monkeypatch):
    import math,rclpy
    from sensor_msgs.msg import Imu
    from nav_msgs.msg import Odometry
    from unittest.mock import Mock
    from osp_exploration.sim_sensor_adapter import SimSensorAdapter
    from osp_exploration.scan_projector import ScanProjector
    monkeypatch.setenv('ROS_DOMAIN_ID','70');rclpy.init()
    adapter=SimSensorAdapter();projector=ScanProjector()
    try:
        adapter.imu_pub=Mock();adapter.wheel_pub=Mock();adapter.attitude_tf=Mock()
        msg=Imu();msg.orientation.y=math.sin(.1);msg.orientation.w=math.cos(.1)
        adapter.imu(msg)
        tf=adapter.attitude_tf.sendTransform.call_args.args[0]
        assert tf.header.frame_id=='base_footprint' and tf.child_frame_id=='base_link'
        assert abs(tf.transform.rotation.y-math.sin(.1))<1e-6
        assert msg.header.frame_id=='base_footprint' and msg.orientation.y==0.
        wheel=Odometry();wheel.twist.twist.linear.x=.4;adapter.wheel(wheel)
        assert wheel.child_frame_id=='base_footprint'
        assert abs(wheel.twist.twist.linear.x-.4*math.cos(.2))<1e-6
    finally:adapter.destroy_node();projector.destroy_node();rclpy.shutdown()


def test_detector_startup_and_saved_capture_restoration(tmp_path,monkeypatch):
    import rclpy
    from std_msgs.msg import String
    from osp_exploration.marker_detector import MarkerDetector
    monkeypatch.setenv('ROS_DOMAIN_ID','71');rclpy.init();node=MarkerDetector()
    try:
        image=np.full((30,30,3),123,np.uint8)
        save_capture(tmp_path,42,image,{'id':42,'run_id':'resume','image_stamp':10.})
        node.on_status(String(data=json.dumps({'state':'RUNNING','run_id':'resume','output_dir':str(tmp_path)})))
        assert 42 in node.captures and 42 in node.confirmed
        assert node.parameters.errorCorrectionRate==0.
    finally:node.destroy_node();rclpy.shutdown()
