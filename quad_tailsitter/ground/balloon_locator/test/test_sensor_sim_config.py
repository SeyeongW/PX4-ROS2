"""Detector selection checks without launching Gazebo or loading a model."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from balloon_locator.sensor_sim import arguments, detector_parameters


def yolo_args(path):
    return ['--detector-backend', 'yolo_opencv', '--yolo-model-path', str(path), '--yolo-class-id', '0']


def test_default_detector_remains_opencv_and_cpu_without_temporal_tracking():
    settings = detector_parameters(arguments([]))
    assert settings == dict(detector_backend='opencv', yolo_model_path='', yolo_class_id=-1,
                           yolo_confidence=.5, yolo_imgsz=640, yolo_device='cpu',
                           yolo_color_candidate_rois=True, yolo_acquisition_tiles=False)


def test_explicit_yolo_options_are_ros_parameters_without_scenario_truth(tmp_path):
    weights = tmp_path / 'balloon.pt'
    weights.write_bytes(b'configuration test only')
    settings = detector_parameters(arguments(yolo_args(weights) + [
        '--yolo-confidence', '.3', '--yolo-imgsz', '960', '--yolo-device', '0',
        '--no-yolo-color-candidate-rois', '--yolo-acquisition-tiles', '--seed', '123']))
    assert settings == dict(detector_backend='yolo_opencv', yolo_model_path=str(weights.resolve()),
                           yolo_class_id=0, yolo_confidence=.3, yolo_imgsz=960, yolo_device='0',
                           yolo_color_candidate_rois=False, yolo_acquisition_tiles=True)
    assert not arguments(yolo_args(weights) + ['--no-yolo-acquisition-tiles']).yolo_acquisition_tiles


@pytest.mark.parametrize('invalid', [
    ['--yolo-model-path', 'missing.pt'], ['--yolo-class-id', '-1'],
    ['--yolo-confidence', 'nan'], ['--yolo-confidence', '0'],
    ['--yolo-imgsz', '641'], ['--yolo-device', ''],
])
def test_invalid_yolo_settings_fail_before_startup(tmp_path, invalid):
    weights = tmp_path / 'balloon.pt'
    weights.write_bytes(b'configuration test only')
    with pytest.raises(SystemExit) as error:
        arguments(yolo_args(weights) + invalid)
    assert error.value.code == 2


def test_argument_validation_imports_no_model_runtime(tmp_path):
    weights = tmp_path / 'balloon.pt'
    weights.write_bytes(b'configuration test only')
    source_root = Path(__file__).resolve().parents[1]
    command = (
        'import json, sys; sys.modules.update(ultralytics=None, torch=None); '
        'from balloon_locator.sensor_sim import arguments, detector_parameters; '
        f'print(json.dumps(detector_parameters(arguments({yolo_args(weights)!r}))))'
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(source_root) + os.pathsep + os.environ.get('PYTHONPATH', ''))
    result = subprocess.run([sys.executable, '-c', command], env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['yolo_device'] == 'cpu'


def test_trial_launch_passes_detector_settings_and_keeps_truth_out_of_estimators(monkeypatch, tmp_path):
    from balloon_locator import sensor_sim as implementation

    weights = tmp_path / 'balloon.pt'
    weights.write_bytes(b'configuration test only')
    args = arguments(yolo_args(weights) + ['--yolo-acquisition-tiles', '--headless',
                                          '--sway-amplitude', '.5', '--sway-period', '3'])
    calls = []
    monkeypatch.setattr(implementation.subprocess, 'Popen', lambda command, **kwargs:
                        calls.append(command) or SimpleNamespace(pid=0))
    monkeypatch.setattr(implementation, 'stop_group', lambda _: None)
    monkeypatch.setattr(implementation.rclpy, 'ok', lambda: False)
    truth = {}

    def observer(scenario, **kwargs):
        truth.update(scenario)
        return SimpleNamespace(quit=False, result=lambda: {'passed':False}, destroy_node=lambda:None)

    monkeypatch.setattr(implementation, 'SensorObserver', observer)
    root = Path(__file__).resolve().parents[2]
    implementation.trial(args, root, tmp_path, tmp_path / 'plugins', 123, [False])
    configured = yaml.safe_load((tmp_path / 'nodes.yaml').read_text())
    detector = configured['balloon_detector_node']['ros__parameters']
    assert {key:detector[key] for key in detector_parameters(args)} == detector_parameters(args)
    assert len(calls) == 4  # The fake launcher records Gazebo and three ROS nodes.
    assert truth['target_world']
    assert truth['sway']['amplitude_m'] == .5 and truth['sway']['period_sec'] == 3.
    assert configured['balloon_gazebo_bridge']['ros__parameters']['target_is_static'] is False
    for name in ('balloon_detector_node', 'balloon_locator_node', 'balloon_gazebo_bridge'):
        assert 'target_world' not in configured[name]['ros__parameters']
        assert 'seed' not in configured[name]['ros__parameters']
        assert not any('sway' in key for key in configured[name]['ros__parameters'])


def test_default_sway_is_disabled_and_bad_motion_settings_rejected():
    args = arguments([])
    assert args.sway_amplitude == 0. and args.sway_period == 3.
    for setting in (['--sway-amplitude', '-.1'], ['--sway-amplitude', 'nan'],
                    ['--sway-amplitude', '2.1'], ['--sway-period', '0'],
                    ['--sway-period', 'inf'], ['--sway-period', '61']):
        with pytest.raises(SystemExit):
            arguments(setting)
