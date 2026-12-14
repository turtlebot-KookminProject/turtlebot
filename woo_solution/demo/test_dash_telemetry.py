"""Dashboard demand must never suppress mission observations or evidence images."""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

GATE_CASES = [(None, 0), (None, 1), ('0', 0), ('0', 1), ('1', 0), ('1', 1)]


@pytest.fixture(params=GATE_CASES, ids=['auto-idle', 'auto-view', 'off-idle', 'off-view', 'on-idle', 'on-view'])
def demand(request, monkeypatch):
    flag, subscribers = request.param
    if flag is None:
        monkeypatch.delenv('TB4_DASH_TELEMETRY', raising=False)
    else:
        monkeypatch.setenv('TB4_DASH_TELEMETRY', flag)
    return subscribers, flag != '0' and bool(subscribers)


def test_plan_serializes_only_for_a_viewer(demand):
    subscribers, visible = demand
    # The callback needs no ROS runtime. Load the real method from the running entry point.
    source = Path(__file__).with_name('demo_autopilot.py')
    cls = next(n for n in ast.parse(source.read_text()).body if getattr(n, 'name', '') == 'DemoAutopilot')
    method = next(n for n in cls.body if getattr(n, 'name', '') == '_publish_plan')
    dumps = Mock(wraps=json.dumps)
    scope = {'os': os, 'json': SimpleNamespace(dumps=dumps), 'String': SimpleNamespace}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)  # noqa: S102 - repository callback with ROS doubles
    node = SimpleNamespace(plan={'goal': None, 'waypoints': [[2, 3]]}, plan_pub=Mock())
    node.plan_pub.get_subscription_count.return_value = subscribers
    scope['_publish_plan'](node)
    if visible:
        dumps.assert_called_once_with(node.plan)
        assert json.loads(node.plan_pub.publish.call_args.args[0].data) == node.plan
    else:
        dumps.assert_not_called()
        node.plan_pub.publish.assert_not_called()


def test_debug_image_preserves_evidence_and_observations(demand):
    import cv2
    import numpy as np
    import test_rgb_transport as transport

    subscribers, visible = demand
    fixture = transport.DetectorTest()
    fixture.setUp()
    try:
        node = fixture.detector()
        node.debug.get_subscription_count.return_value = subscribers
        node.get_logger = Mock()
        node.info(SimpleNamespace(k=[250., 0., 160., 0., 250., 100., 0., 0., 1.]))
        node.tf.lookup_transform.return_value.transform = SimpleNamespace(
            translation=SimpleNamespace(x=0., y=0., z=0.),
            rotation=SimpleNamespace(x=-.5, y=.5, z=-.5, w=.5))
        header = transport.header()
        depth = SimpleNamespace(header=header, height=200, width=320, encoding='16UC1')
        node.bridge.imgmsg_to_cv2.return_value = np.full((200, 320), 1000, np.uint16)
        gray = np.full((200, 320), 244, np.uint8)
        make_marker = getattr(cv2.aruco, 'generateImageMarker', None) or cv2.aruco.drawMarker
        gray[60:130, 120:190] = make_marker(node.dictionary, 113, 70)
        frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        with patch.object(cv2.aruco, 'drawDetectedMarkers', wraps=cv2.aruco.drawDetectedMarkers) as draw:
            node.process_pair((header, frame), depth)
            assert draw.call_count == 1
            evidence = cv2.imread(str(node.output_dir / 'detection_113.png'))
            assert evidence is not None and not np.array_equal(evidence, frame)
            draw.reset_mock()
            node.process_pair((header, frame), depth)
            assert draw.call_count == int(visible)
        assert node.metrics['observations'] == 2
        assert node.pub.publish.call_count == 2
        assert node.bridge.cv2_to_imgmsg.call_count == 2 * int(visible)
        assert node.debug.publish.call_count == 2 * int(visible)
        if visible:
            assert node.debug.publish.call_args.args[0].header is header
    finally:
        fixture.doCleanups()


@pytest.mark.parametrize(('slim', 'subscribers', 'visual'), [('0', 0, True), ('1', 0, False), ('1', 1, True)])
def test_blocked_display_does_not_own_the_analysis_file(monkeypatch, tmp_path, slim, subscribers, visual):
    source = Path(__file__).with_name('demo_autopilot.py')
    cls = next(n for n in ast.parse(source.read_text()).body if getattr(n, 'name', '') == 'DemoAutopilot')
    method = next(n for n in cls.body if getattr(n, 'name', '') == '_publish_blocked')
    scope = {'os': os, 'json': json, 'String': SimpleNamespace, 'MarkerArray': Mock()}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), scope)  # noqa: S102
    node = SimpleNamespace(blocked=Mock(), out=tmp_path, blocked_pub=Mock(), blocked_viz=Mock())
    node.blocked.as_dict.return_value = {'zones': [], 'skipped': 3}
    node.blocked_viz.get_subscription_count.return_value = subscribers
    monkeypatch.setenv('TB4_SLIM_RVIZ', slim)
    monkeypatch.setenv('TB4_DASH_TELEMETRY', '0')
    scope['_publish_blocked'](node)
    node.blocked_pub.publish.assert_not_called()
    assert node.blocked_viz.publish.called is visual
    assert scope['MarkerArray'].called is visual
    assert json.loads((tmp_path / 'blocked_zones.json').read_text()) == node.blocked.as_dict.return_value
    monkeypatch.delenv('TB4_DASH_TELEMETRY')
    scope['_publish_blocked'](node)
    node.blocked_pub.publish.assert_called_once()
