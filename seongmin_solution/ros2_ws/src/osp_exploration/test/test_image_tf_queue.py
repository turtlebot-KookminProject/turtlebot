"""Image callbacks must release the executor while waiting for image-time TF."""
from unittest.mock import Mock
import pytest
import rclpy
from sensor_msgs.msg import Image,CameraInfo
from tf2_ros import TransformException
from osp_exploration.marker_detector import MarkerDetector


@pytest.fixture
def detector(monkeypatch):
    monkeypatch.setenv('ROS_DOMAIN_ID','72');rclpy.init();node=MarkerDetector()
    node.running=True;node.info=CameraInfo();node.info.header.frame_id='camera_optical'
    node.tf=Mock();node.tf.lookup_transform.side_effect=TransformException('future transform not ready')
    node.process_images=Mock()
    try:yield node
    finally:node.destroy_node();rclpy.shutdown()


def image():
    m=Image();m.header.stamp.sec=5;return m


def test_future_tf_is_retried_after_executor_can_receive_it(detector):
    rgb=image();depth=image();detector.on_images(rgb,depth)
    assert detector.pending_frame is not None
    assert detector.tf.lookup_transform.call_args.kwargs['timeout'].nanoseconds==0
    detector.process_images.assert_not_called()
    detector.tf.lookup_transform.side_effect=None;transform=Mock();detector.tf.lookup_transform.return_value=transform
    detector.retry_pending_frame()
    detector.process_images.assert_called_once_with(rgb,depth,transform)
    assert detector.pending_frame is None and detector.frame_pipeline['tf_deferred']==1
    assert detector.tf.lookup_transform.call_args.args[2].nanoseconds==5_000_000_000


def test_stale_image_is_dropped_without_using_latest_tf(detector):
    detector.on_images(image(),image());detector.pending_frame['received_wall']-=1.
    detector.retry_pending_frame()
    assert detector.pending_frame is None and detector.frame_pipeline['tf_expired']==1
    detector.process_images.assert_not_called()


def test_new_images_do_not_starve_an_older_frame_waiting_for_tf(detector):
    rgb=image();detector.on_images(rgb,image());new=image();new.header.stamp.sec=6
    detector.on_images(new,image())
    assert detector.pending_frame['rgb'] is rgb and detector.frame_pipeline['queue_skipped']==1


@pytest.mark.parametrize("depth_size", [(640, 360), (320, 180)])
def test_wired_mjpeg_uses_registered_depth_on_rgb_grid(detector, depth_size):
    import numpy as np
    from cv_bridge import CvBridge
    from osp_exploration.rgbd_input import compatible_depth_grid

    frame = np.zeros((720, 1280, 3), np.uint8)
    bridge = CvBridge()
    rgb = bridge.cv2_to_compressed_imgmsg(frame)
    depth = bridge.cv2_to_imgmsg(np.full(depth_size[::-1], 1800, np.uint16), '16UC1')
    for msg in (rgb, depth):
        msg.header.frame_id = detector.info.header.frame_id
        msg.header.stamp.sec = 5
    detector.info.header.frame_id = ""
    detector.info.width = 1280
    detector.info.height = 720
    detector.info.k = [1000., 0., 640., 0., 1000., 360., 0., 0., 1.]
    detector.rgb_compressed = True
    detector.camera_evidence = Mock()
    detector.detector = Mock()
    detector.detector.detectMarkers.return_value = ([], None, [])

    MarkerDetector.process_images(detector, rgb, depth, Mock())

    _, resized_depth, intrinsics, _ = detector.camera_evidence.call_args.args
    assert resized_depth.shape == frame.shape[:2]
    np.testing.assert_allclose(resized_depth, 1.8)
    assert intrinsics[0, 2] == 640.
    assert not compatible_depth_grid((1280, 720), (640, 480), (1280, 720), True)
    assert not compatible_depth_grid((1280, 720), (640, 360), (1280, 720), False)
