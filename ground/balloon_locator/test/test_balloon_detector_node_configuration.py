"""ROS configuration plumbing only: no model inference or hardware IO."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
from rclpy.parameter import Parameter

from balloon_locator import balloon_detector_node as implementation
from balloon_locator.detector_backend import DetectionPipeline


@pytest.fixture
def make_node(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_DOMAIN_ID', '177')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path / 'ros'))
    weights = tmp_path / 'balloon.pt'
    weights.write_bytes(b'injected model only')
    monkeypatch.setattr(implementation, 'DetectionPipeline', lambda *args, **kwargs:
        DetectionPipeline(*args, **kwargs, model_factory=lambda _: SimpleNamespace(names={0:'balloon'}, task='detect')))
    nodes = []
    rclpy.init(args=[])

    def make(**settings):
        defaults = dict(detector_backend='yolo_opencv', yolo_model_path=str(weights), yolo_class_id=0)
        defaults.update(settings)
        node = implementation.BalloonDetectorNode(
            parameter_overrides=[Parameter(name, value=value) for name,value in defaults.items()])
        nodes.append(node)
        return node

    try:
        yield make
    finally:
        for node in nodes:
            node.destroy_node()
        rclpy.shutdown()


def test_simulation_prepares_inference_before_subscribing_without_a_detection(make_node, monkeypatch):
    calls = []
    monkeypatch.setattr(DetectionPipeline, 'warmup', lambda detector: calls.append(detector))
    make_node()
    assert calls == []
    sim = make_node(use_sim_time=True)
    assert calls == [sim.detector]
    assert sim.last_stamp_ns is None and sim.last_clock_ns is None


def test_only_opt_in_camera_releases_idle_input_and_resubscribes_once(make_node, monkeypatch):
    def images(node):
        return [sub for sub in node.subscriptions if sub.msg_type is implementation.Image]

    assert len(images(make_node())) == 1
    node = make_node(require_output_subscriber=True, detector_backend='opencv')
    assert images(node) == []
    counts = [0, 0]
    monkeypatch.setattr(node.pub, 'get_subscription_count', lambda: counts[0])
    monkeypatch.setattr(node.aiming_pub, 'get_subscription_count', lambda: counts[1])
    for index in (0, 1):
        counts[index] = 1
        node._sync_image_subscription()
        active = images(node)
        assert len(active) == 1
        counts[:] = [1, 1]
        node._sync_image_subscription()
        counts[index] = 0
        node._sync_image_subscription()
        assert images(node) == active
        counts[:] = [0, 0]
        node._sync_image_subscription()
        assert images(node) == []


@pytest.mark.parametrize('tiles', [False, True])
@pytest.mark.parametrize('batch', [False, True])
def test_ros_acquisition_tiles_do_not_enable_static_camera_tracker(make_node, tiles, batch):
    node = make_node(yolo_acquisition_tiles=tiles, yolo_imgsz=960,
                     yolo_device='cpu', yolo_color_candidate_rois=False, yolo_batch_rois=batch)
    assert node.detector.acquisition_tiles is tiles
    assert node.detector.batch_rois is batch
    assert node.detector.visual_tracker is None
    assert node.detector.imgsz == 960
    assert node.detector.device == 'cpu'
    assert not node.detector.color_candidate_rois


@pytest.mark.parametrize('name,value', [
    ('detector_backend', 'opencv'), ('yolo_model_path', '/different/model.pt'),
    ('yolo_class_id', 1), ('yolo_confidence', .7), ('yolo_imgsz', 960),
    ('yolo_device', '0'), ('yolo_color_candidate_rois', False),
    ('yolo_min_color_fraction', .2), ('yolo_acquisition_tiles', True),
    ('yolo_batch_rois', True), ('require_output_subscriber', True),
    ('hsv_ranges', [0, 100, 60, 10, 255, 255]), ('max_image_age_sec', .2),
])
def test_startup_configuration_cannot_silently_change_without_rebuilding_detector(make_node, name, value):
    node = make_node()
    before = node.get_parameter(name).value
    result = node.set_parameters([Parameter(name, value=value)])[0]
    assert not result.successful
    assert result.reason == 'detector_configuration_requires_restart'
    assert node.get_parameter(name).value == before


def test_unchanged_configuration_and_live_measurement_options_remain_settable(make_node):
    node = make_node()
    results = node.set_parameters([
        Parameter('yolo_imgsz', value=640), Parameter('min_diameter_px', value=12.)])
    assert all(result.successful for result in results)
    assert node.get_parameter('min_diameter_px').value == 12.


def test_startup_log_identifies_selected_model_and_search_policy(make_node, capfd):
    node = make_node(yolo_acquisition_tiles=True, yolo_imgsz=960, yolo_batch_rois=True)
    output = capfd.readouterr()
    line = next(line for line in (output.out + output.err).splitlines()
                if 'DETECTOR_CONFIGURATION ' in line)
    selected = json.loads(line.split('DETECTOR_CONFIGURATION ', 1)[1])
    assert selected['detector_backend'] == 'yolo_opencv'
    assert selected['yolo_model_path'] == str(Path(node.get_parameter('yolo_model_path').value).resolve())
    assert selected['yolo_imgsz'] == 960 and selected['yolo_device'] == 'cpu'
    assert selected['yolo_color_candidate_rois'] and selected['yolo_acquisition_tiles']
    assert selected['yolo_batch_rois']
    assert selected['temporal_tracking'] is False
