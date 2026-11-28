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


def test_approach_aligns_camera_optical_axis_and_compensates_mount_offset():
    import math
    grid=np.zeros((300,300),np.int16);grid[:5,:]=100
    m={'x':3.,'y':.1,'normal_x':0.,'normal_y':1.,'camera_offset_xy':[-.12,.04],'camera_yaw_offset':.08,'desired_camera_distance':.7}
    g=marker_view_goal(grid,.02,(0,0,0),(3.,3.),m)
    assert g is not None
    a=g['yaw'];R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
    camera=np.array([g['x'],g['y']])+R@np.array(m['camera_offset_xy'])
    assert np.linalg.norm(camera-np.array([3.,.8]))<.03
    assert abs(math.atan2(math.sin(a+.08+math.pi/2),math.cos(a+.08+math.pi/2)))<1e-6


def test_small_marker_goal_moves_closer_without_relaxing_footprint_clearance():
    grid=np.zeros((120,120),np.int16);grid[:5,:]=100
    marker={'x':3.,'y':.25,'normal_x':0.,'normal_y':1.,'desired_camera_distance':.65}
    g=marker_view_goal(grid,.05,(0,0,0),(3.,3.),marker)
    assert g and .85<g['y']<1.


def test_corner_marker_uses_lateral_frontal_cone_without_shrinking_robot():
    import math
    from osp_exploration.core import world_to_cell,navigation_mask
    grid=np.zeros((120,120),np.int16);grid[0,:]=100;grid[:,-1]=100
    marker={'x':5.9,'y':.27,'z':.37,'camera_height_m':.24,'normal_x':-1.,'normal_y':0.,'desired_camera_distance':1.05}
    g=marker_view_goal(grid,.05,(0,0,0),(3.,2.),marker,.32)
    assert g is not None and g['y']>.32 and g['camera_lateral_m']!=0.
    lateral=g['camera_lateral_m'];d=g['camera_standoff_m']
    assert math.degrees(math.atan2(math.hypot(lateral,.13),d))<14.
    safe=navigation_mask(grid,.05,world_to_cell(3.,2.,(0,0,0),.05),.32)
    assert safe[world_to_cell(g['x'],g['y'],(0,0,0),.05)]


def test_pnp_surface_normal_and_capture_fallback_without_depth_normal(tmp_path,monkeypatch):
    import math,time,rclpy
    from unittest.mock import Mock
    from sensor_msgs.msg import Image,CameraInfo
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import TransformStamped
    from osp_exploration.inspection import pnp_surface_normal
    from osp_exploration.marker_detector import MarkerDetector
    K=np.array([[500.,0.,320.],[0.,500.,180.],[0.,0.,1.]])
    # Scale-invariant normal recovery for tilted square marker at two different physical sizes.
    tilt=math.radians(20.)
    R_true=np.array([[math.cos(tilt),0.,math.sin(tilt)],[0.,-1.,0.],[math.sin(tilt),0.,-math.cos(tilt)]])
    expected=R_true[:,2]
    for size in (.15,.40):
        obj=np.array([[-.5,.5,0.],[.5,.5,0.],[.5,-.5,0.],[-.5,-.5,0.]])*size
        cam=(obj@R_true.T)+np.array([0.,0.,1.2])
        proj=(cam[:,:2]/cam[:,2:3])@K[:2,:2].T+K[:2,2]
        est=pnp_surface_normal(proj,K)
        assert est is not None and abs(float(np.dot(est,expected)))>.995 and est[2]<0.
    # Depth normal tolerates isolated depth spikes via median filtering.
    depth=np.full((360,640),1.2,np.float32)
    depth[165:170,310:315]=5.0
    corners=np.array([[280.,140.],[360.,140.],[360.,220.],[280.,220.]])
    n_noisy=surface_normal(depth,corners,K)
    assert n_noisy is not None and np.allclose(n_noisy,[0.,0.,-1.],atol=.05)
    # Confirmed marker capture succeeds even when depth normal is None.
    monkeypatch.setenv('ROS_DOMAIN_ID','74');rclpy.init();node=MarkerDetector()
    try:
        node.running=True;node.run_id='cap';node.output=tmp_path
        node.info=CameraInfo();node.info.header.frame_id='cam'
        node.confirmed.add(49);node.tracks[49].observe([1.,2.,.4],1.1,10.)
        odom=Odometry();odom.header.stamp.sec=10
        node.odom=odom;node.stationary_since=8.5
        node.inspection={'run_id':'cap','id':49,'stage':'capture','not_before':9.}
        node.request_received=time.monotonic()
        tf=TransformStamped();tf.transform.rotation.w=1.
        node.tf=Mock();node.tf.lookup_transform.return_value=tf
        rgb=Image();rgb.header.stamp.sec=10;rgb.header.frame_id='cam'
        img=np.full((360,640,3),200,np.uint8)
        node.maybe_capture(49,img,rgb,corners,np.array([0.02,0.,1.1]),None,K)
        assert 49 in node.captures
        meta=json.loads((tmp_path/'captures/marker_49.json').read_text())
        assert meta['normal_source']=='pnp'
    finally:node.destroy_node();rclpy.shutdown()


def test_negative_observation_prunes_false_track_and_preserves_confirmed(monkeypatch):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from osp_exploration.marker_detector import MarkerDetector
    monkeypatch.setenv('ROS_DOMAIN_ID','75');rclpy.init();node=MarkerDetector()
    try:
        node.run_id='prune'
        K=np.array([[500.,0.,320.],[0.,500.,180.],[0.,0.,1.]])
        tf=TransformStamped();tf.transform.rotation.w=1.
        odom=Odometry();node.odom=odom
        # Track 256: unconfirmed 1-shot false positive in front of camera at z=1.5m.
        node.tracks[256].observe([0.,0.,1.5],1.5,48.);node.last_seen[256]=48.
        # Track 1023: stale 1-shot candidate (>45s old).
        node.tracks[1023].observe([5.,5.,1.5],2.0,1.);node.last_seen[1023]=1.
        # Track 49: confirmed marker in same view must never be pruned.
        for s in (47.,47.5,48.):node.tracks[49].observe([0.,0.,1.5],1.5,s)
        node.last_seen[49]=48.;node.confirmed.add(49)
        clear_depth=np.full((360,640),1.5,np.float32)
        occluded_depth=np.full((360,640),0.8,np.float32)
        # First clear miss prunes stale 1023 immediately and counts 1 miss for 256.
        node.prune_false_tracks(set(),clear_depth,K,tf,50.0)
        assert 1023 not in node.tracks and 256 in node.tracks and node.miss_counts[256]==1
        # Occluded view must NOT increment miss counter.
        node.prune_false_tracks(set(),occluded_depth,K,tf,50.3)
        assert node.miss_counts[256]==1
        # 7 more unobstructed views prune false positive 256 while keeping confirmed 49.
        for k in range(7):
            node.prune_false_tracks(set(),clear_depth,K,tf,50.6+k*.25)
        assert 256 not in node.tracks and 49 in node.tracks and 49 in node.confirmed
    finally:node.destroy_node();rclpy.shutdown()


def test_elevated_marker_view_goal_and_capture_quality():
    from osp_exploration.inspection import marker_approach_goal
    grid=np.zeros((100,100),np.int16)
    # Elevated marker (like ID 1023 in ex005_r: z=0.80m vs camera_height=0.245m, delta=0.555m).
    elevated={'x':5.,'y':5.,'z':.80,'camera_height_m':.245,'normal_x':0.,'normal_y':-1.,'desired_camera_distance':1.05}
    goal=marker_view_goal(grid,.1,(0.,0.,0.),(5.,2.),elevated,radius=.27)
    assert goal is not None and goal['camera_standoff_m']>=1.25
    # Horizontally frontal elevated capture is accepted, horizontally oblique is still rejected.
    corners=np.array([[80,80],[120,80],[120,120],[80,120]])
    ok_elev,_=capture_quality(corners,200,200,[0.,-.55,1.4],[0.,0.,-1.],0.,0.,1.)
    assert ok_elev
    ok_oblique,_=capture_quality(corners,200,200,[.6,-.55,1.4],[0.,0.,-1.],0.,0.,1.)
    assert not ok_oblique
    # Unmapped far marker (like ID 7 in ex005_r): marker_view_goal is None, marker_approach_goal advances toward it.
    unmapped=np.full((120,200),-1,np.int16)
    unmapped[10:90,10:120]=0  # Free up to x=12.0m; marker at x=15.0m is surrounded by unknown (-1).
    far={'x':15.,'y':5.,'z':0.,'camera_height_m':.24,'normal_x':-1.,'normal_y':0.,'observer_xy':[7.,5.]}
    assert marker_view_goal(unmapped,.1,(0.,0.,0.),(7.,5.),far,radius=.27) is None
    step=marker_approach_goal(unmapped,.1,(0.,0.,0.),(7.,5.),far,radius=.27)
    assert step is not None and step['intermediate_approach'] is True
    assert step['x']>10.5 and abs(step['yaw'])<.2


def test_quiet_zone_shape_gate_and_temporal_confirmation_reject_false_id0(monkeypatch):
    import rclpy
    from osp_exploration.inspection import quiet_zone_sides, marker_shape_valid
    from osp_exploration.marker_detector import MarkerDetector

    # 1. Real ArUco marker ID 7 on a bright white border passes quiet-zone and shape gates.
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    canvas = np.full((240, 240), 235, dtype=np.uint8)
    gen_marker = getattr(cv2.aruco, 'generateImageMarker', cv2.aruco.drawMarker)
    marker_img = gen_marker(aruco_dict, 7, 80)
    canvas[80:160, 80:160] = marker_img
    corners_real = np.array([[80., 80.], [160., 80.], [160., 160.], [80., 160.]])
    assert quiet_zone_sides(corners_real, canvas) == 4
    assert marker_shape_valid(corners_real, max_side_ratio=1.8)

    # 2. Dark furniture/shadow rectangle (like false ID 0 in ex006_r) has no white quiet zone.
    dark_bg = np.full((240, 240), 30, dtype=np.uint8)
    dark_bg[90:150, 90:150] = 15
    corners_dark = np.array([[90., 90.], [150., 90.], [150., 150.], [90., 150.]])
    assert quiet_zone_sides(corners_dark, dark_bg) == 0

    # 3. Skinny non-square slit fails aspect ratio check; horizontal floor normal fails vertical check.
    skinny = np.array([[80., 80.], [160., 80.], [160., 110.], [80., 110.]])
    assert not marker_shape_valid(skinny, max_side_ratio=1.8)
    assert not marker_shape_valid(corners_real, normal=np.array([0., 0., 1.]), R_cm=np.eye(3))
    assert marker_shape_valid(corners_real, normal=np.array([1., 0., 0.]), R_cm=np.eye(3))

    # 4. confirm_track requires >= 3 near observations spanning >= 0.40 s.
    monkeypatch.setenv('ROS_DOMAIN_ID', '77')
    rclpy.init()
    node = MarkerDetector()
    try:
        node.tracks[0].observe([1.0, 0.0, 0.5], 1.2, 10.0)
        node.tracks[0].observe([1.0, 0.0, 0.5], 1.2, 10.1)
        node.tracks[0].observe([1.0, 0.0, 0.5], 1.2, 10.2)
        node.approached.add(0)
        node.near_obs_stamps[0] = [10.0, 10.1, 10.2]  # Only 0.2s span -> must NOT confirm!
        node.confirm_track(0, node.tracks[0])
        assert 0 not in node.confirmed
        node.near_obs_stamps[0].append(10.55)  # 0.55s span -> now confirms!
        node.confirm_track(0, node.tracks[0])
        assert 0 in node.confirmed
        assert node.p('marker_backend') == 'nano'
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_aruco_nano_backend_detects_original_dictionary_markers():
    from osp_exploration.aruco_nano import ArucoNanoDetector
    detector = ArucoNanoDetector()
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_ARUCO_ORIGINAL)
    gen_marker = getattr(cv2.aruco, 'generateImageMarker', cv2.aruco.drawMarker)
    canvas = np.full((720, 1280), 235, dtype=np.uint8)
    for idx, mid in enumerate((7, 42, 49)):
        x0 = 160 + idx * 360
        canvas[260:420, x0:x0 + 160] = gen_marker(aruco_dict, mid, 160)
    corners, ids, _ = detector.detectMarkers(canvas)
    assert ids is not None
    assert set(int(v) for v in ids.flatten()) == {7, 42, 49}
    assert len(corners) == 3


def test_odom_at_matches_delayed_rgb_stamp_for_capture(tmp_path, monkeypatch):
    import rclpy, subprocess, sys, time
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from unittest.mock import Mock
    from sensor_msgs.msg import Image, CameraInfo
    from nav_msgs.msg import Odometry
    from geometry_msgs.msg import TransformStamped
    from osp_exploration.marker_detector import MarkerDetector

    monkeypatch.setenv('ROS_DOMAIN_ID', '78')
    rclpy.init()
    node = MarkerDetector()
    try:
        node.running = True
        node.run_id = 'delayed_cap'
        node.output = tmp_path
        node.info = CameraInfo()
        node.info.header.frame_id = 'cam'
        K = np.array([[500., 0., 320.], [0., 500., 180.], [0., 0., 1.]])
        node.confirmed.add(42)
        node.tracks[42].observe([1., 2., .4], 1.1, 10.)

        odom_9 = Odometry(); odom_9.header.stamp.sec = 9
        odom_10 = Odometry(); odom_10.header.stamp.sec = 10
        odom_12 = Odometry(); odom_12.header.stamp.sec = 12
        node.on_odom(odom_9)
        node.on_odom(odom_10)
        node.on_odom(odom_12)
        matched = node.odom_at(10.0)
        assert matched.header.stamp.sec == 10

        node.inspection = {'run_id': 'delayed_cap', 'id': 42, 'stage': 'capture', 'not_before': 9.}
        node.request_received = time.monotonic()
        tf = TransformStamped(); tf.transform.rotation.w = 1.
        node.tf = Mock(); node.tf.lookup_transform.return_value = tf
        rgb = Image(); rgb.header.stamp.sec = 10; rgb.header.frame_id = 'cam'
        corners = np.array([[280., 140.], [360., 140.], [360., 220.], [280., 220.]])
        img = np.full((360, 640, 3), 200, np.uint8)
        node.maybe_capture(42, img, rgb, corners, np.array([0.02, 0., 1.1]), None, K)
        assert 42 in node.captures
    finally:
        node.destroy_node()
        rclpy.shutdown()

    field_sh = Path(__file__).parents[4] / 'scripts' / 'field.sh'
    text = field_sh.read_text()
    pyxml = text.split("<<'PYXML'\n", 1)[1].split('\nPYXML', 1)[0]
    peers_xml = Path('/home/rnd/tb4_demo/fastdds_wired_peers.xml')
    if peers_xml.exists():
        out_xml = tmp_path / 'fastdds_out.xml'
        subprocess.run([sys.executable, '-c', pyxml, str(peers_xml), str(out_xml)], check=True)
        parsed = ET.parse(out_xml).getroot()
        ns = {'f': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
        assert len(parsed.findall('.//f:userTransports', ns)) == 1
        assert len(parsed.findall('.//f:transport_descriptors', ns)) == 1


def test_multiscale_nano_and_relaxed_normal_id_shape_gate(monkeypatch):
    import rclpy
    from unittest.mock import Mock
    from nav_msgs.msg import Odometry
    from osp_exploration.inspection import marker_shape_valid
    from osp_exploration.marker_detector import MarkerDetector

    # 1. Oblique normal-ID quad passes relaxed bounds (2.8, 30..150) while failing strict bounds (1.5, 45..135).
    oblique = np.array([[100., 80.], [144., 104.], [144., 180.], [100., 180.]])
    assert marker_shape_valid(oblique, max_side_ratio=2.8, min_angle_deg=30., max_angle_deg=150.)
    assert not marker_shape_valid(oblique, max_side_ratio=1.5, min_angle_deg=45., max_angle_deg=135.)
    skewed = np.array([[100., 100.], [180., 100.], [280., 180.], [200., 180.]])  # interior ~38.7 / 141.3 deg
    assert marker_shape_valid(skewed, max_side_ratio=2.8, min_angle_deg=30., max_angle_deg=150.)
    assert not marker_shape_valid(skewed, max_side_ratio=1.8, min_angle_deg=45., max_angle_deg=135.)

    # 2. Multiscale Nano calls 1x + 0.5x (scaling 0.5x corners by 2x) and OpenCV fallback on 4th empty / capture.
    monkeypatch.setenv('ROS_DOMAIN_ID', '79')
    rclpy.init()
    node = MarkerDetector()
    try:
        gray = np.zeros((720, 1280), dtype=np.uint8)
        c1 = (np.array([[[10., 10.], [50., 10.], [50., 50.], [10., 50.]]], np.float32),)
        i1 = np.array([[7]], np.int32)
        c2 = (np.array([[[100., 100.], [140., 100.], [140., 140.], [100., 140.]]], np.float32),)
        i2 = np.array([[42]], np.int32)
        node.detector = Mock()
        node.detector.detectMarkers.side_effect = [(c1, i1, ()), (c2, i2, ())]
        node._detect_opencv = Mock(return_value=((), None, ()))

        corners, ids, _ = node.detect_markers(gray)
        assert node.detector.detectMarkers.call_count == 2
        assert node._detect_opencv.call_count == 0
        assert [int(v) for v in ids.flatten()] == [7, 42]
        assert np.allclose(corners[1].reshape(4, 2), [[200., 200.], [280., 200.], [280., 280.], [200., 280.]])

        # Moving fast with empty Nano calls OpenCV fallback only on every 4th empty frame.
        fast_odom = Odometry()
        fast_odom.twist.twist.angular.z = 0.8
        node.odom = fast_odom
        node.detect_frame_count = 0
        node.detector.detectMarkers.side_effect = None
        node.detector.detectMarkers.return_value = ((), None, ())
        for _ in range(3):
            node.detect_markers(gray)
        assert node._detect_opencv.call_count == 0
        node.detect_markers(gray)
        assert node._detect_opencv.call_count == 1

        # In capture stage, OpenCV fallback triggers immediately on an empty Nano frame.
        node.inspection = {'stage': 'capture'}
        node.detect_markers(gray)
        assert node._detect_opencv.call_count == 2
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_prune_false_tracks_skips_backside_and_multi_observation_candidates(monkeypatch):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from osp_exploration.marker_detector import MarkerDetector

    monkeypatch.setenv('ROS_DOMAIN_ID', '76')
    rclpy.init()
    node = MarkerDetector()
    try:
        node.run_id = 'prune_guard'
        K = np.array([[500., 0., 320.], [0., 500., 180.], [0., 0., 1.]])
        tf = TransformStamped()
        tf.transform.rotation.w = 1.
        odom = Odometry()
        node.odom = odom
        clear_depth = np.full((360, 640), 1.5, np.float32)

        # Track 42: seen from back side (marker at y=0.4 facing +Y while camera is at y=0.0).
        node.tracks[42].observe([0., 0.4, 1.5], 1.5, 48.)
        node.last_seen[42] = 48.
        node.normals[42] = [0., 1.]

        # Track 88: seen from back side according to observer_xy=[0., 1.2] (no normal stored).
        node.tracks[88].observe([0., 0.4, 1.5], 1.5, 48.)
        node.last_seen[88] = 48.
        node.approach_geometry[88] = {'observer_xy': [0., 1.2]}

        # Track 7: front-facing (-Y toward camera), >=5 observations must be protected.
        for idx in range(5):
            node.tracks[7].observe([0., 0.4, 1.5], 1.5, 47. + idx * .2)
        node.last_seen[7] = 47.8
        node.normals[7] = [0., -1.]

        # Track 99: front-facing (-Y toward camera), 1-shot false positive must still prune.
        node.tracks[99].observe([0., 0.4, 1.5], 1.5, 48.)
        node.last_seen[99] = 48.
        node.normals[99] = [0., -1.]

        for k in range(8):
            node.prune_false_tracks(set(), clear_depth, K, tf, 50. + k * .25)

        assert 42 in node.tracks and node.miss_counts.get(42, 0) == 0
        assert 88 in node.tracks and node.miss_counts.get(88, 0) == 0
        assert 7 in node.tracks and node.miss_counts.get(7, 0) == 0
        assert 99 not in node.tracks
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_marker_approach_goal_prefers_front_over_backside_and_swings_from_close_back():
    from osp_exploration.inspection import marker_approach_goal

    grid = np.zeros((60, 60), np.int16)
    marker = {'x': 3.0, 'y': 3.0, 'normal_x': -1., 'normal_y': 0.}

    # Close behind marker (robot_dist=1.63m < old 1.65m gap, behind normal) -> swings to front (x < 3.0).
    g_close_back = marker_approach_goal(grid, .1, (0., 0., 0.), (4.6, 3.3), marker, radius=.20)
    assert g_close_back is not None
    assert g_close_back['x'] < 3.0 and g_close_back['intermediate_approach'] is True

    # Farther behind marker (robot_dist=2.0m) -> must also choose front side (x < 3.0), never (robot - target).
    g_back = marker_approach_goal(grid, .1, (0., 0., 0.), (5.0, 3.2), marker, radius=.20)
    assert g_back is not None and g_back['x'] < 3.0

    # Side/oblique close (robot_dist=1.45m) -> swings toward front side (x < 2.7).
    g_side = marker_approach_goal(grid, .1, (0., 0., 0.), (3.0, 4.45), marker, radius=.20)
    assert g_side is not None and g_side['x'] < 2.7

    # Already close and squarely in front (robot_dist=1.0m, on_front=True) -> returns None.
    assert marker_approach_goal(grid, .1, (0., 0., 0.), (2.0, 3.0), marker, radius=.20) is None
