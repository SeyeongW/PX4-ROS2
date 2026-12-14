"""Detector selection checks without launching Gazebo or loading a model."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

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


@pytest.mark.parametrize('options', [[], ['--stadium', '--profile', 'sim']])
@pytest.mark.parametrize('scene, radius', [([], .10), (['--balloon-diameter-m', '0.30'], .15),
                                           (['--empty'], None)])
def test_camera_trial_passes_only_the_private_stream_to_the_reader(tmp_path, monkeypatch, options, scene, radius):
    from balloon_locator import sensor_sim as sim
    calls = []
    def launch(command, **kwargs):
        calls.append((command, kwargs['env']))
        if command[0] == 'gzserver':
            world = Path(command[1]).read_text()
            assert ('cju_stadium' in world) == bool(options)
            target = ET.fromstring(world).find(".//model[@name='static_target']")
            if radius is None:
                assert target is None
            else:
                assert [float(r.text) for r in target.findall('.//sphere/radius')] == [radius, radius]
        code = None if command[0] == 'gzserver' else 0
        return SimpleNamespace(poll=lambda: code, returncode=code)
    monkeypatch.setattr(sim.subprocess, 'Popen', launch)
    monkeypatch.setattr(sim, 'stop_group', lambda process: setattr(process, 'returncode', 0))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    monkeypatch.setenv('GAZEBO_MASTER_URI', 'http://127.0.0.1:11488')
    weights = tmp_path/'weights.pt'
    weights.write_bytes(b'test')
    assert sim.main(['--image-only', '--model', str(weights), '--device', 'cpu',
                     '--seconds', '2', '--headless', *scene, *options]) == 0
    (producer, producer_env), (reader, env) = calls
    assert producer[0] == 'gzserver' and 'libgazebo_ros_factory.so' not in producer
    assert Path(producer_env['TMPDIR']) == Path(env['TMPDIR']) == Path(producer[1]).parent
    assert reader[1:3] == ['-m', 'balloon_locator.sim_camera_review']
    assert reader[reader.index('--profile') + 1] == ('sim' if options else 'usb')
    assert '--empty' not in reader and '--seed' not in reader and '--stadium' not in reader
    assert '--balloon-diameter-m' not in reader
    assert not any('.world' in word for word in reader)
    assert 'GAZEBO_MASTER_URI' not in env
    assert reader[reader.index('--topic')+1].startswith('/camera_check/')
    assert list(tmp_path.iterdir()) == [weights]


@pytest.mark.parametrize('value', ['nan', 'inf', '0', '-1', '5.01'])
def test_camera_trial_rejects_invalid_diameters_before_start(tmp_path, value):
    from balloon_locator import sensor_sim as sim
    weights = tmp_path/'weights.pt'
    weights.touch()
    with pytest.raises(SystemExit) as exc:
        sim.camera_trial(['--model', str(weights), '--device', 'cpu', '--balloon-diameter-m', value])
    assert exc.value.code == 2


@pytest.mark.parametrize('server, reader, expected', [(-2, 0, 0), (-6, 0, 1), (-11, 2, 2)])
def test_camera_review_reports_server_crash_during_cleanup(tmp_path, monkeypatch, capsys, server, reader, expected):
    from balloon_locator import sensor_sim as sim
    weights = tmp_path / 'model.pt'
    weights.touch()
    gazebo = SimpleNamespace(returncode=None)
    viewer = SimpleNamespace(returncode=reader, poll=lambda: reader)
    jobs = iter([gazebo, viewer])
    monkeypatch.setattr(sim.subprocess, 'Popen', lambda *a, **k: next(jobs))
    monkeypatch.setattr(sim, 'stop_group', lambda p: setattr(p, 'returncode', server if p is gazebo else reader))
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(tmp_path))
    assert sim.camera_trial(['--model', str(weights), '--device', 'cpu']) == expected
    assert ('Gazebo 비정상 종료' in capsys.readouterr().err) == (server != -2)
    assert list(tmp_path.iterdir()) == [weights]


@pytest.mark.parametrize('first_match,delay,confirmed', [
    (1, '0.000 ms', 4), (2, '40.000 ms', 3), (5, '미검출', 0)])
def test_camera_reviewer_ignores_non_advancing_exposures(monkeypatch, capsys, first_match, delay, confirmed):
    import numpy as np
    from balloon_locator import sim_camera_review as viewer
    seen = []
    def inspect(frame, zoom, detector, *, display, profile):
        assert not display and zoom == 1.
        assert profile == 'usb'
        seen.append(frame[0, 0].tolist())
        return None, True, len(seen) >= first_match

    monkeypatch.setattr(viewer, 'inspect_frame', inspect)
    # Host processing times are independent of the simulated exposure times.
    ticks = iter((1., 1.01, 1.03, 1.05, 1.2, 1.23, 1.31, 1.36))
    monkeypatch.setattr(viewer, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    review = viewer.ImageReview(None, False, 'usb')
    for ms in (0, 3970, 3970, 2000, 4010, 4150, 4190):
        stamp = SimpleNamespace(sec=ms//1000, nanosec=(ms%1000)*1_000_000)
        msg = SimpleNamespace(header=SimpleNamespace(stamp=stamp),
                              encoding='rgb8', height=2, width=2, step=6,
                              data=np.array([1, 4, 5]*4, dtype=np.uint8))
        review.receive(msg)
    assert seen == [[5, 4, 1]]*4
    assert (review.frames, review.candidates, review.confirmed, review.rejected) == (4, 4, confirmed, 3)
    review.report()
    text = capsys.readouterr().out
    assert f'첫 수신→첫 윤곽 통과 {delay}' in text
    assert '최대 프레임 간격 140.000 ms' in text
    assert '호스트 프레임 처리 평균 27.500 ms · 최대 50.000 ms' in text
    assert '40 ms 초과 1장' in text and '60 ms 초과 1구간' in text


@pytest.mark.parametrize('condition,code', [('missing', 2), ('stalled', 2), ('shutdown', 130)])
def test_only_camera_input_and_stopping_the_receiver(monkeypatch, capsys, condition, code):
    from balloon_locator import sim_camera_review as viewer
    from rclpy.executors import ExternalShutdownException
    subscriptions = []
    node = SimpleNamespace(create_subscription=lambda kind, name, cb, qos: subscriptions.append((kind, name, cb)),
                           destroy_node=lambda: None)
    clock = [0.]
    def spin(*args, **kwargs):
        if condition == 'shutdown':
            raise ExternalShutdownException()
        clock[0] += 4. if condition == 'stalled' else 26.
        if condition == 'stalled' and clock[0] == 4.:
            subscriptions[0][2](SimpleNamespace(header=SimpleNamespace(
                stamp=SimpleNamespace(sec=1, nanosec=0)), width=2, height=2))
    monkeypatch.setattr(sys, 'argv', ['reader', '--topic', '/camera_check/mock', '--model', 'none',
                                     '--seconds', '20', '--device', 'cpu', '--headless'])
    warmed = []
    monkeypatch.setattr(viewer, 'review_detector', lambda *a: SimpleNamespace(
        warmup=lambda: warmed.append(len(subscriptions))))
    monkeypatch.setattr(viewer, 'image_to_bgr', lambda msg: object())
    monkeypatch.setattr(viewer, 'inspect_frame', lambda *a, **kw: (None, False, False))
    monkeypatch.setattr(viewer, 'Node', lambda *a, **kw: node)
    monkeypatch.setattr(viewer, 'rclpy', SimpleNamespace(init=lambda **kw: None, ok=lambda: True,
                        spin_once=spin, shutdown=lambda: None))
    monkeypatch.setattr(viewer, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    assert viewer.main() == code
    assert warmed == [0]
    assert [s[:2] for s in subscriptions] == [(viewer.Image, '/camera_check/mock')]
    text = capsys.readouterr().out
    first = '미검출' if condition == 'stalled' else '미수신'
    assert f'첫 수신→첫 윤곽 통과 {first}' in text
    assert '최대 프레임 간격 측정 불가' in text


@pytest.mark.parametrize('option', ['--radius', '--seed', '--sway-amplitude', '--yolo-class-id'])
def test_camera_only_mode_does_not_accept_placement_or_other_mission_options(option):
    from balloon_locator import sensor_sim as sim
    with pytest.raises(SystemExit):
        sim.main(['--image-only', '--model', 'not-used', '--device', 'cpu', option, '1'])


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
    assert detector['hsv_ranges'] == [0,120,70,10,255,255,170,120,70,180,255,255]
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
