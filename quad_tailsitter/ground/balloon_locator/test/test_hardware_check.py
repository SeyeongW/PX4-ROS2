"""Hardware preparation checks have no device/network side effects."""
import json
from pathlib import Path
from runpy import run_path
from unittest.mock import patch

import pytest
import yaml
from launch import LaunchContext
from launch_ros.actions import Node

from balloon_locator.hardware_check import inspect_configuration, load_parameters, main, station_plan

PACKAGE = Path(__file__).parents[1]
CONFIG = PACKAGE / 'config/balloon_locator.yaml'


def test_shipped_profile_reports_missing_measurements_and_40m_size_limit(capsys):
    with patch('socket.socket', side_effect=AssertionError('network forbidden')):
        assert main(['--config', str(CONFIG)]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report['configuration_valid']
    assert not report['sensor_estimation_configured']
    assert not report['hardware_connected'] and not report['flight_ready']
    assert report['metrics']['expected_diameter_px'] == pytest.approx(8.4301, rel=1e-4)
    assert report['metrics']['common_radial_sigma_floor_m'] > 2.
    assert any('uncertainty' in reason for reason in report['blockers'])


@pytest.mark.parametrize('node,key,value', [
    ('siyi_camera_node','use_sim_time', True),
    ('siyi_camera_node','latency_sec', 2.),
    ('siyi_gimbal_node','port', 37260.5),
    ('siyi_gimbal_node','port', 37260.0),
    ('siyi_gimbal_node','ip', 'not-an-ip'),
    ('siyi_gimbal_node','ip', 3232272409),
    ('siyi_camera_node','rtsp_url', 1),
    ('balloon_locator_node','require_camera_info', False),
    ('balloon_locator_node','max_sigma_m', float('nan')),
    ('balloon_locator_node','pose_source', 'tf'),
    ('gimbal_tracker_node','image_width', 640.),
    ('gimbal_tracker_node','yaw_sign', 0.),
    ('gimbal_tracker_node','max_rate', -1.),
    ('gimbal_tracker_node','enable_search', 'false'),
    ('gimbal_tracker_node','lock_confirm_frames', 0),
    ('gimbal_tracker_node','lock_confirm_frames', 3.),
    ('gimbal_tracker_node','search_yaw_rate', float('nan')),
    ('gimbal_tracker_node','search_yaw_rate', 18),
    ('gimbal_tracker_node','search_pitch_rate', 101.),
    ('gimbal_tracker_node','search_period_sec', 1.),
    ('gimbal_tracker_node','search_yaw_limit_deg', 181.),
    ('gimbal_tracker_node','search_pitch_min_deg', 50.),
    ('gimbal_tracker_node','search_pitch_max_deg', -91.),
    ('gimbal_tracker_node','search_resume_timeout_sec', -1.),
    ('gimbal_tracker_node','attitude_timeout_sec', 0.),
    ('balloon_locator_node','pixel_sigma_px', 0.),
    ('balloon_detector_node','detections_topic', '/wrong/topic'),
    ('balloon_detector_node','aiming_topic', '/balloon/detections'),
    ('balloon_detector_node','aiming_topic', ''),
    ('gimbal_tracker_node','detections_topic', '/wrong/topic'),
    ('gimbal_tracker_node','detections_topic', ''),
    ('balloon_detector_node','min_circularity', float('nan')),
    ('balloon_detector_node','max_detections', 0),
    ('balloon_detector_node','max_image_age_sec', 0.),
    ('balloon_detector_node','max_image_age_sec', .6),
    ('balloon_detector_node','detector_backend', 'unknown'),
    ('balloon_detector_node','yolo_confidence', 1),
    ('balloon_detector_node','yolo_min_color_fraction', -.1),
    ('balloon_detector_node','yolo_min_color_fraction', 1.1),
    ('balloon_detector_node','yolo_min_color_fraction', float('nan')),
    ('balloon_detector_node','yolo_min_color_fraction', 0),
    ('balloon_detector_node','yolo_imgsz', 640.),
    ('balloon_detector_node','yolo_class_id', 0.),
    ('balloon_detector_node','yolo_device', 0),
    ('balloon_detector_node','yolo_color_candidate_rois', 'true'),
    ('balloon_detector_node','yolo_acquisition_tiles', 'false'),
    ('balloon_detector_node','yolo_batch_rois', 'true'),
])
def test_bad_wiring_and_values_are_rejected(node, key, value):
    params = load_parameters(CONFIG)
    params[node][key] = value
    report = inspect_configuration(params)
    assert report['errors'] and not report['configuration_valid']
    json.dumps(report, allow_nan=False)


def test_nan_range_can_be_reported_without_json_exception():
    report = inspect_configuration(load_parameters(CONFIG), float('nan'))
    assert report['errors'] and report['metrics']['evaluation_range_m'] is None
    json.dumps(report, allow_nan=False)


def test_bridge_requires_measured_gps_not_sensor_defaults():
    report = inspect_configuration(load_parameters(CONFIG), include_bridge=True)
    assert not report['configuration_valid']
    assert any('cam_lat_deg' in item for item in report['errors'])


@pytest.mark.parametrize('key,expected', [
    ('status_topic', '/balloon/status'),
    ('launch_approval_topic', '/balloon/launch_approved'),
    ('bridge_status_topic', '/balloon/bridge_status'),
])
def test_bridge_cannot_start_with_topics_disconnected_from_station_ui(key, expected):
    params = load_parameters(CONFIG)
    params['mavlink_bridge_node'].update(cam_lat_deg=37., cam_lon_deg=127.,
                                       cam_height_above_home_m=1.)
    assert inspect_configuration(params, include_bridge=True)['configuration_valid']
    params['mavlink_bridge_node'][key] = '/custom/disconnected'
    report = inspect_configuration(params, include_bridge=True)
    assert not report['configuration_valid']
    assert any(key in error and expected in error for error in report['errors'])
    # An unused bridge configuration must not block video-only preview.
    assert station_plan(params, 'preview')[2]['mode_configured']


@pytest.mark.parametrize('key', ['target_drift_tolerance_m','target_drift_confirm_sec'])
@pytest.mark.parametrize('value', [0.,-1.,float('nan'),True])
def test_bridge_rejects_invalid_target_stability_thresholds(key,value):
    params=load_parameters(CONFIG)
    params['mavlink_bridge_node'][key]=value
    report=inspect_configuration(params,include_bridge=True)
    assert f'invalid parameter: {key}' in report['errors']


@pytest.mark.parametrize('search,latency,valid', [(True, .49, True),
    (True, .5, False), (True, .6, False), (False, .6, True)])
def test_search_attitude_latency_must_fit_feedback_timeout(search, latency, valid):
    params = load_parameters(CONFIG)
    params['gimbal_tracker_node'].update(enable_search=search, attitude_timeout_sec=.5)
    params['siyi_gimbal_node']['attitude_latency_sec'] = latency
    assert inspect_configuration(params)['configuration_valid'] is valid


@pytest.mark.parametrize('key,value,valid', [
    ('search_yaw_limit_deg', 135., True),
    ('search_yaw_limit_deg', 136., False),
    ('search_pitch_max_deg', 25., True),
    ('search_pitch_max_deg', 26., False),
])
def test_a8_hardware_search_rejects_angles_outside_sdk_range(key, value, valid):
    params = load_parameters(CONFIG)
    params['gimbal_tracker_node'].update(enable_search=True, search_pitch_max_deg=20.)
    params['gimbal_tracker_node'][key] = value
    report = inspect_configuration(params)
    assert report['configuration_valid'] is valid
    if not valid:
        assert any('A8 mini' in error and key in error for error in report['errors'])


def test_shipped_a8_search_profile_fits_documented_sdk_angles():
    tracker = load_parameters(CONFIG)['gimbal_tracker_node']
    assert not tracker['enable_search']
    assert tracker['search_yaw_limit_deg'] <= 135.
    assert -90. <= tracker['search_pitch_min_deg'] < tracker['search_pitch_max_deg'] <= 25.


def test_equal_but_empty_image_topics_cannot_start_hardware():
    params = load_parameters(CONFIG)
    for name in ('siyi_camera_node', 'balloon_detector_node'):
        params[name]['image_topic'] = ''
    assert not inspect_configuration(params)['configuration_valid']


def test_aiming_wiring_keeps_metric_topic_separate_and_allows_legacy_tracker():
    params = load_parameters(CONFIG)
    assert params['gimbal_tracker_node']['detections_topic'] == '/balloon/aiming_target'
    assert inspect_configuration(params)['configuration_valid']
    params['gimbal_tracker_node']['detections_topic'] = '/balloon/detections'
    assert inspect_configuration(params)['configuration_valid']
    params['balloon_detector_node']['aiming_topic'] = '/alternate/aim'
    params['gimbal_tracker_node']['detections_topic'] = '/alternate/aim'
    assert inspect_configuration(params)['configuration_valid']
    for node, key in (('balloon_detector_node', 'aiming_topic'),
                      ('gimbal_tracker_node', 'detections_topic')):
        params[node][key] = 'relative/aim'
    assert not inspect_configuration(params)['configuration_valid']


def test_relative_calibration_path_is_relative_to_parameter_file(tmp_path):
    document = yaml.safe_load(CONFIG.read_text())
    document['siyi_camera_node']['ros__parameters']['calibration_file'] = 'measured.yaml'
    path = tmp_path/'hardware.yaml';path.write_text(yaml.safe_dump(document))
    params = load_parameters(path)
    assert params['siyi_camera_node']['calibration_file'] == str(tmp_path/'measured.yaml')


def test_yolo_preflight_checks_local_path_and_dependencies_without_loading_model(tmp_path):
    document = yaml.safe_load(CONFIG.read_text())
    document['balloon_detector_node']['ros__parameters'].update(
        detector_backend='yolo_opencv',yolo_model_path='weights/balloon.pt',yolo_class_id=0)
    path=tmp_path/'hardware.yaml';path.write_text(yaml.safe_dump(document))
    params=load_parameters(path)
    assert params['balloon_detector_node']['yolo_model_path']==str(tmp_path/'weights/balloon.pt')
    with patch('balloon_locator.hardware_check.find_spec',return_value=None):
        report=inspect_configuration(params)
        assert not report['configuration_valid']
        assert any('local_pt_file' in error for error in report['errors'])
        assert any('ultralytics and torch' in error for error in report['errors'])
    (tmp_path/'weights').mkdir();(tmp_path/'weights/balloon.pt').write_bytes(b'test fixture; never load')
    with patch('balloon_locator.hardware_check.find_spec',return_value=object()), \
            patch('socket.socket',side_effect=AssertionError('offline check must not connect')):
        report=inspect_configuration(params)
        assert report['configuration_valid']
        assert not report['hardware_connected'] and not report['flight_ready']


def test_missing_sensor_sections_do_not_silently_enable_default_hardware(tmp_path):
    path = tmp_path/'empty.yaml';path.write_text('{}')
    with pytest.raises(ValueError, match='missing sensor'):
        load_parameters(path)


def test_synthetic_calibrated_config_can_pass_without_claiming_real_flight_ready(tmp_path):
    # This is a synthetic test fixture, never an installed hardware calibration.
    camera = dict(image_width=1920, image_height=1080, distortion_model='plumb_bob',
        camera_matrix=dict(rows=3, cols=3, data=[6000.,0.,960.,0.,6000.,540.,0.,0.,1.]),
        distortion_coefficients=dict(rows=1, cols=5, data=[0.]*5),
        rectification_matrix=dict(rows=3, cols=3, data=[1.,0.,0.,0.,1.,0.,0.,0.,1.]),
        projection_matrix=dict(rows=3, cols=4, data=[6000.,0.,960.,0.,0.,6000.,540.,0.,0.,0.,1.,0.]))
    path = tmp_path/'synthetic.yaml';path.write_text(yaml.safe_dump(camera))
    params = load_parameters(CONFIG)
    params['siyi_camera_node']['calibration_file'] = str(path)
    params['balloon_locator_node'].update(calibration_valid=True, diameter_rel_sigma=.002,
                                         focal_rel_sigma=.001, diameter_bias_sigma_px=.1)
    report = inspect_configuration(params)
    assert report['sensor_estimation_configured'] and report['configuration_valid']
    assert not report['hardware_connected'] and not report['flight_ready']
    assert report['metrics']['expected_diameter_px'] == 45.


@pytest.mark.parametrize('mode,count,motion', [('preview', 2, False), ('track', 5, True)])
def test_station_modes_do_not_require_unmeasured_coordinates(mode, count, motion):
    original = load_parameters(CONFIG)
    parameters, nodes, report = station_plan(original, mode)
    assert len(nodes) == count and report['mode_configured']
    assert not report['sensor_estimation_configured']
    assert parameters['siyi_gimbal_node']['enable_control'] is motion
    if mode == 'preview':
        assert 'siyi_gimbal_node' not in nodes
        assert parameters['siyi_camera_node']['calibration_file'] == ''
    else:
        assert parameters['gimbal_tracker_node']['require_attitude'] is True
    assert original['siyi_gimbal_node'].get('enable_control', False) is False


@pytest.mark.parametrize('mode',['preview','track','locate'])
@pytest.mark.parametrize('width,height',[(1920,1080),(1280,720)])
def test_station_camera_geometry_follows_validated_tracker_dimensions(mode,width,height):
    original=load_parameters(CONFIG)
    for key in ('expected_image_width','expected_image_height'):
        original['siyi_camera_node'].pop(key,None)
    original_camera=dict(original['siyi_camera_node'])
    for name in ['gimbal_tracker_node','balloon_locator_node']:
        original[name].update(image_width=float(width),image_height=float(height))
    parameters,_,report=station_plan(original,mode)
    assert report['configuration_valid']
    camera=parameters['siyi_camera_node']
    assert (camera['expected_image_width'],camera['expected_image_height']) == (
        (0,0) if mode=='preview' else (width,height))
    assert original['siyi_camera_node']==original_camera


@pytest.mark.parametrize('width,height',[(1280,720),(1920,0),(0,1080),(-1,1080),
                                         (1920.,1080),(True,1080)])
def test_camera_expected_dimensions_cannot_disagree_with_control_geometry(width,height):
    parameters=load_parameters(CONFIG)
    parameters['siyi_camera_node'].update(expected_image_width=width,expected_image_height=height)
    report=inspect_configuration(parameters)
    assert not report['configuration_valid']
    assert any('dimension' in error or 'expected_image' in error for error in report['errors'])


def test_fractional_tracker_and_locator_dimensions_cannot_be_truncated():
    parameters=load_parameters(CONFIG)
    for name in ['gimbal_tracker_node','balloon_locator_node']:
        parameters[name]['image_width']=1919.5
    report=inspect_configuration(parameters)
    assert not report['configuration_valid']
    assert any('dimension' in error for error in report['errors'])


def test_locate_and_bridge_still_require_measured_coordinates(capsys):
    assert main(['--config', str(CONFIG), '--mode', 'preview']) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['mode_configured'] and not report['hardware_connected']
    for mode, bridge in [('locate', False), ('track', True), ('preview', True)]:
        _, _, report = station_plan(load_parameters(CONFIG), mode, include_bridge=bridge)
        assert not report['mode_configured']
    with pytest.raises(ValueError, match='mode'):
        station_plan(load_parameters(CONFIG), 'typo')


def test_ground_station_modes_and_bad_configuration_are_enforced(tmp_path):
    module = run_path(str(PACKAGE/'launch/ground_station.launch.py'))
    context = LaunchContext();context.launch_configurations['config'] = str(CONFIG)
    context.launch_configurations['mode'] = 'preview'
    actions = module['setup'](context)
    assert len([action for action in actions if isinstance(action, Node)]) == 2
    context.launch_configurations['mode'] = 'track'
    actions = module['setup'](context)
    assert len([action for action in actions if isinstance(action, Node)]) == 5
    context.launch_configurations['mode'] = 'locate'
    with pytest.raises(ValueError, match='calibration'):
        module['setup'](context)
    context.launch_configurations['mode'] = 'preview'
    document = yaml.safe_load(CONFIG.read_text())
    document['balloon_locator_node']['ros__parameters']['pose_source'] = 'tf'
    path = tmp_path/'invalid.yaml';path.write_text(yaml.safe_dump(document))
    context.launch_configurations['config'] = str(path)
    with pytest.raises(ValueError, match='pose_source=gimbal'):
        module['setup'](context)
