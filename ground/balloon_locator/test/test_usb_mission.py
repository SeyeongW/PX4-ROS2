"""Pure mission preparation: surveyed inputs are mandatory; nothing is sent."""
import copy
import json
import math

import pytest

from balloon_locator.usb_mission import prepare_from_observation, prepare_usb_mission


@pytest.fixture
def inputs():
    return dict(target_world=[30., 12., 10.], home_world=[0., 0., .5],
        target_covariance=[[.01, 0., 0.], [0., .01, 0.], [0., 0., .01]],
        world_frame='world_z_up',
        plan_options=dict(controller_profile='legacy', max_speed=1.5, max_acceleration=.6,
            max_jerk=1.2, takeoff_height=3., standoff=1.,
            target_is_virtual_waypoint=False, target_is_pass_through_gate=False),
        ned_reference=dict(frame_id='local_ned', origin_role='camera_rotation_center',
                           origin_world=[2., 3., 1.5], north_yaw_world_rad=0.),
        command_context=dict(valid=True, frame_id='local_ned', pose_source='gimbal',
            calibration_valid=True, calibration_revision='survey-test', station_offset_ned=[0., 0., 0.],
            cam_lat_deg=37., cam_lon_deg=127., cam_height_above_home_m=1., declination_deg=0.,
            target_system=1, target_component=191, n=30, sigma_m=.1,
            measurement_stamp=100., current_stamp=100.1, measurement_wall_age=.1))


def test_unmeasured_usb_input_reports_missing_fields_without_inventing_coordinates():
    result = prepare_usb_mission()
    assert result['state'] == 'blocked' and result['command_ready'] is False
    assert set(result['missing']) == {'world_frame', 'target_world', 'target_covariance',
        'home_world', 'ned_reference', 'command_context', 'plan_options'}
    assert result['target_ned'] is None and result['path'] is None and result['command'] is None
    assert result['actual_sent'] is False
    json.dumps(result, allow_nan=False)


def test_valid_synthetic_survey_builds_existing_plan_and_command_draft_only(inputs, monkeypatch):
    from pymavlink import mavutil
    monkeypatch.setattr(mavutil, 'mavlink_connection',
        lambda *a, **k: pytest.fail('pure helper must never open a transport'))
    before = copy.deepcopy(inputs)
    result = prepare_usb_mission(**inputs)
    assert inputs == before
    assert result['state'] == 'prepared' and result['command_ready'] is True
    assert result['missing'] == [] and result['actual_sent'] is False
    assert result['target_ned'] == pytest.approx([28., -9., -8.5])
    assert len(result['path']['samples']) > 2
    assert result['path']['target_world'] == inputs['target_world']
    assert result['path']['standoff_m'] == 1.  # Explicit noncontact test plan.
    command = result['command']
    assert command['message'] == 'COMMAND_INT' and command['command'] == 31010
    assert command['frame'] == 6 and command['target_component'] == 191
    assert [command[f'param{i}'] for i in range(1, 5)] == [30., .1, 0., 0.]
    assert command['z'] == pytest.approx(9.5)
    assert command['x'] > 370000000 and command['y'] < 1270000000
    assert result['requires_runtime_approval'] is True
    json.dumps(result, allow_nan=False)


def test_camera_origin_is_separate_from_drone_home_and_north_rotation_is_applied(inputs):
    inputs['ned_reference']['north_yaw_world_rad'] = math.pi / 2
    result = prepare_usb_mission(**inputs)
    assert result['target_ned'] == pytest.approx([9., 28., -8.5])


@pytest.mark.parametrize('field,value', [
    ('world_frame', 'a8_camera_optical'), ('target_world', [1., 2., float('nan')]),
    ('target_world', [True, 2., 9.]), ('home_world', [1., 2.]),
    ('target_world', [10**400, 2., 9.]),
    ('target_covariance', None), ('target_covariance', [[-1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
    ('target_covariance', [[True, 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
    ('plan_options', {'standoff': .1}), ('plan_options', {'unknown_option': 1})])
def test_invalid_geometry_does_not_produce_a_command(inputs, field, value):
    inputs[field] = dict(inputs[field], **value) if field == 'plan_options' else value
    result = prepare_usb_mission(**inputs)
    assert result['state'] == 'blocked' and result['command_ready'] is False
    assert result['command'] is None
    assert result['reason']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('field,value', [
    ('origin_role', 'drone_home'), ('origin_world', [0., 0., float('inf')]),
    ('north_yaw_world_rad', True), ('frame_id', 'camera_optical')])
def test_ned_reference_must_explicitly_use_surveyed_camera_origin(inputs, field, value):
    inputs['ned_reference'][field] = value
    result = prepare_usb_mission(**inputs)
    assert not result['command_ready'] and result['target_ned'] is None
    assert 'ned_reference' in result['missing']


@pytest.mark.parametrize('field,value', [
    ('calibration_valid', False), ('calibration_revision', ''), ('pose_source', 'assumed'),
    ('station_offset_ned', [1., 0., 0.]), ('frame_id', 'camera_optical'), ('valid', False),
    ('n', 29), ('n', True), ('sigma_m', 2.01), ('sigma_m', float('nan')),
    ('current_stamp', 102.), ('current_stamp', 99.), ('measurement_wall_age', 1.1),
    ('cam_lat_deg', 90.), ('cam_lon_deg', 181.), ('cam_height_above_home_m', None),
    ('declination_deg', float('nan')), ('target_system', 0), ('target_component', True)])
def test_bridge_quality_survey_and_freshness_gate_command_draft(inputs, field, value):
    inputs['command_context'][field] = value
    result = prepare_usb_mission(**inputs)
    assert result['command_ready'] is False and result['command'] is None
    assert 'command_context.' + field in result['missing']
    assert result['actual_sent'] is False
    json.dumps(result, allow_nan=False)


def test_partial_context_explains_missing_inputs_and_plan_without_send(inputs):
    inputs['command_context'] = {'n': 30}
    result = prepare_usb_mission(**inputs)
    assert result['path'] is not None and result['command_ready'] is False
    assert 'command_context.cam_lat_deg' in result['missing']
    assert 'command_context.calibration_valid' in result['missing']


@pytest.mark.parametrize('options', [None, {}, {'standoff': 1.}])
def test_hardware_plan_does_not_silently_choose_legacy_options(inputs, options):
    inputs['plan_options'] = options
    result = prepare_usb_mission(**inputs)
    assert not result['command_ready'] and result['path'] is None
    assert any(item.startswith('plan_options') for item in result['missing'])


@pytest.mark.parametrize('key', ['controller_profile', 'max_speed', 'max_acceleration',
    'max_jerk', 'takeoff_height', 'standoff', 'target_is_virtual_waypoint',
    'target_is_pass_through_gate'])
def test_hardware_mission_requires_explicit_planning_choices(inputs, key):
    del inputs['plan_options'][key]
    result = prepare_usb_mission(**inputs)
    assert result['path'] is None and not result['command_ready']
    assert 'plan_options.' + key in result['missing']


@pytest.fixture
def observation(inputs):
    return dict(inputs['command_context'], ned=[28., -9., -8.5],
        covariance=[[.01, 0., 0.], [0., .01, 0.], [0., 0., .01]],
        ground_truth_used=False, zoom=5.5)


def observed_plan(inputs, observation, **overrides):
    options = dict(current_stamp=100.1, accepted_frame_stamps=[99.9, 100.], zoom=5.5)
    options.update(overrides)
    return prepare_from_observation(inputs, observation, **options)


def test_live_observation_replaces_file_target_quality_and_time(inputs, observation):
    inputs['target_world'] = [100., 100., 100.]
    inputs['target_covariance'] = [[100., 0., 0.], [0., 100., 0.], [0., 0., 100.]]
    inputs['command_context'].update(n=999, measurement_stamp=999., current_stamp=999.)
    result = observed_plan(inputs, observation)
    assert result['command_ready'] and result['actual_sent'] is False
    assert result['target_world'] == pytest.approx([30., 12., 10.])
    assert result['target_ned'] == pytest.approx(observation['ned'])
    assert result['command']['param1'] == 30.
    assert result['measurement_stamp'] == 100. and result['expires_at'] == 100.5


def test_manual_three_metre_start_can_preview_without_gps_or_fc(inputs, observation):
    inputs['home_world'] = [3., 0., 0.]
    inputs['home_source'] = 'manual_user'
    inputs.pop('command_context')
    result = observed_plan(inputs, observation)
    assert result['state'] == 'preview_only'
    assert result['geometry_ready'] and not result['command_ready']
    assert result['home_source'] == 'manual_user'
    assert result['path']['home'] == [3., 0., 0.]
    assert result['target_world'] == pytest.approx([30., 12., 10.])
    assert result['command'] is None and result['launch_ready'] is False
    assert result['measurement_stamp'] == 100.
    assert 'command_context.cam_lat_deg' in result['missing']


def test_manual_start_preserves_height_difference_from_camera(inputs, observation):
    inputs['home_world'] = [3., 0., -1.2]
    inputs['home_source'] = 'manual_user'
    inputs['ned_reference']['origin_world'] = [0., 0., 0.]
    inputs.pop('command_context')
    result = observed_plan(inputs, observation)
    assert result['geometry_ready']
    assert result['path']['home'][2] == -1.2
    assert result['target_world'] == pytest.approx([28., 9., 8.5])


@pytest.mark.parametrize('field,value', [('calibration_valid', False), ('n', 2),
    ('sigma_m', 10.), ('pose_source', 'assumed'), ('measurement_wall_age', 1.)])
def test_local_preview_still_requires_fresh_calibrated_observation(inputs, observation, field, value):
    inputs.pop('command_context')
    inputs['home_source'] = 'manual_user'
    observation[field] = value
    result = observed_plan(inputs, observation)
    assert not result.get('geometry_ready') and result['path'] is None


def test_profile_revision_must_match_before_generating_local_path(inputs, observation):
    inputs['field_profile_revision'] = 'field-one'
    observation['field_profile_revision'] = 'field-two'
    result = observed_plan(inputs, observation)
    assert result['path'] is None and not result.get('geometry_ready')
    assert 'observation.field_profile_revision' in result['missing']
    observation['field_profile_revision'] = 'field-one'
    result = observed_plan(inputs, observation)
    assert result['geometry_ready']
    assert result['field_profile_revision'] == 'field-one'


def test_observation_covariance_rotates_with_surveyed_north(inputs, observation, monkeypatch):
    import balloon_locator.usb_mission as module
    inputs['ned_reference']['north_yaw_world_rad'] = math.pi/2
    observation['ned'] = [9., 28., -8.5]
    observation['covariance'] = [[.01, .003, .002], [.003, .02, .004], [.002, .004, .03]]
    original, calls = module.prepare_usb_mission, []
    def record(**kwargs):
        if 'target_covariance' in kwargs:
            calls.append(kwargs['target_covariance'])
        return original(**kwargs)
    monkeypatch.setattr(module, 'prepare_usb_mission', record)
    result = observed_plan(inputs, observation)
    assert result['command_ready'] and result['target_world'] == pytest.approx([30., 12., 10.])
    import numpy as np
    assert np.allclose(calls[-1], [[.02, .003, -.004], [.003, .01, -.002], [-.004, -.002, .03]])


@pytest.mark.parametrize('field,value,reason', [
    ('ground_truth_used', True, 'observation.ground_truth_used'),
    ('ground_truth_used', None, 'observation.ground_truth_used'),
    ('zoom', 3., 'observation.confirmed_zoom'),
    ('measurement_stamp', 99., 'observation.freshness'),
    ('measurement_wall_age', .51, 'observation.freshness'),
    ('ned', [1., 2., float('nan')], 'observation.ned'),
    ('covariance', [[True, 0, 0], [0, 1, 0], [0, 0, 1]], 'observation.covariance'),
    ('frame_id', 'camera_optical', 'command_context.frame_id'),
    ('pose_source', 'tf', 'command_context.pose_source'),
    ('n', 2, 'command_context.n'),
    ('calibration_valid', False, 'command_context.calibration_valid')])
def test_observation_gate_cannot_be_bypassed_by_valid_file_context(inputs, observation, field, value, reason):
    observation[field] = value
    result = observed_plan(inputs, observation)
    assert not result['command_ready'] and result['path'] is None
    assert reason in result['missing'] and result['actual_sent'] is False
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('overrides,reason', [
    ({'accepted_frame_stamps': []}, 'observation.accepted_frame_stamp'),
    ({'accepted_frame_stamps': [100.01]}, 'observation.accepted_frame_stamp'),
    ({'accepted_frame_stamps': None}, 'observation.accepted_frame_stamp'),
    ({'current_stamp': 100.51}, 'observation.freshness'),
    ({'current_stamp': 99.9}, 'observation.freshness'),
    ({'zoom': None}, 'observation.confirmed_zoom'),
    ({'zoom': 3.}, 'observation.confirmed_zoom')])
def test_current_app_frame_zoom_and_clock_are_required(inputs, observation, overrides, reason):
    result = observed_plan(inputs, observation, **overrides)
    assert not result['command_ready'] and reason in result['missing']


def test_missing_context_and_missing_observation_do_not_use_file_coordinates(inputs):
    result = observed_plan(None, {})
    assert not result['command_ready'] and 'mission_context' in result['missing']
    result = observed_plan(inputs, None)
    assert not result['command_ready'] and result['target_world'] is None
    assert 'observation.ned' in result['missing']
