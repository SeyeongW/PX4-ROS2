"""Prepared exact curves retain their timing and explicit FC-origin transform."""
from copy import deepcopy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from balloon_locator.field_trajectory import sample_fc, sample_world, validate_execution_plan, validate_samples
from balloon_locator.station_prepare import normalize
from balloon_locator.station_rehearsal import PLANNER_KEYS
from balloon_locator.stl_airframe import load_profile
from jol_perception.observation_path import build_plan, sample_plan
from jol_perception.static_flight_core import build_static_plan


@pytest.fixture(scope='module')
def plan():
    home, target = [3., 0., -1.], [30., 12., 10.]
    return normalize(dict(action='prepare', field_profile_revision='field_test_01',
        home_source='manual_user', frame_id='world_z_up', target_source='camera_size_estimate',
        target_stamp_sec=1234.5, home_world=home, target_world=target,
        local_geometry_ready=True, command_ready=False,
        plan=dict(build_plan(home, target, takeoff_height=3.), target_world=list(target))))['plan']


@pytest.fixture
def reference():
    return dict(schema_version=1, world_frame='world_z_up', fc_frame='local_ned',
                origin_world=[3., 0., -1.], north_yaw_world_rad=0., ground_z_world_m=-1.,
                reference_revision='measured_reference_01', fc_epoch='boot_01', verified=True)


@pytest.fixture
def limits():
    return dict(max_speed=2., max_acceleration=1., max_jerk=2., horizontal_limit_m=65.,
                height_limit_m=20., start_tolerance_m=.2, arrival_tolerance_m=.3, max_target_age_s=.8)


def test_world_samples_reuse_exact_normalized_curve_without_mutation(plan):
    before = deepcopy(plan)
    for time_s in (-2., 0., plan['duration_s']*.4, plan['duration_s'], plan['duration_s']+2.):
        sample = sample_world(plan, time_s)
        assert sample == dict(sample_plan(plan, time_s), frame_id='world_z_up')
        assert 'flight_ready' not in sample and 'command_ready' not in sample
        json.dumps(sample, allow_nan=False)
    assert plan == before
    assert sample_world(plan, 0.)['position'] == [3., 0., -1.]


@pytest.mark.parametrize('yaw', [0., math.pi/2., -math.pi/4.])
def test_fc_origin_rotation_and_derivatives(plan, reference, yaw):
    reference['north_yaw_world_rad'] = yaw
    before = deepcopy(reference)
    initial = sample_fc(plan, 0., reference)
    assert initial['position'] == pytest.approx([0., 0., 0.])
    time_s = plan['segments'][1]['start_time_s'] + .35*plan['segments'][1]['duration_s']
    world = sample_world(plan, time_s)
    local = sample_fc(plan, time_s, reference)
    # Independent basis projection: north=(cos,sin,0), east=(sin,-cos,0).
    for field in ('position', 'velocity', 'acceleration', 'jerk'):
        xyz = np.array(world[field])
        if field == 'position':
            xyz -= reference['origin_world']
        x, y, z = xyz
        expected = [x*math.cos(yaw)+y*math.sin(yaw),
                    x*math.sin(yaw)-y*math.cos(yaw), -z]
        assert local[field] == pytest.approx(expected, abs=1e-12)
    assert local['frame_id'] == 'local_ned'
    assert local['reference'] == reference
    assert local['time_s'] == world['time_s'] and local['phase'] == world['phase']
    assert 'flight_ready' not in local and 'command_ready' not in local
    json.dumps(local, allow_nan=False)
    local['reference']['origin_world'][0] = 99.
    assert reference == before


def test_derivatives_do_not_translate_and_ground_or_epoch_does_not_shift_curve(plan, reference):
    time_s = plan['duration_s']*.45
    first = sample_fc(plan, time_s, reference)
    changed = dict(reference, origin_world=[103., -20., 7.], ground_z_world_m=-15., fc_epoch='boot_02')
    second = sample_fc(plan, time_s, changed)
    assert np.array(second['position'])-first['position'] == pytest.approx([-100., -20., 8.])
    for field in ('velocity', 'acceleration', 'jerk'):
        assert second[field] == first[field]
    assert second['reference']['ground_z_world_m'] == -15.
    assert second['reference']['fc_epoch'] == 'boot_02'  # Live epoch equality is the caller's job.


def test_transformed_derivatives_follow_the_received_nondefault_time_law(plan, reference):
    curve = deepcopy(plan)
    segment = curve['segments'][1]
    segment['time_control_points'] = [0., .1, .2, .6, .9, 1.]
    reference['north_yaw_world_rad'] = -.73
    time_s = segment['start_time_s'] + .31*segment['duration_s']
    delta = .001
    low, current, high = [sample_fc(curve, t, reference)
                          for t in (time_s-delta, time_s, time_s+delta)]
    for source, derivative in (('position', 'velocity'), ('velocity', 'acceleration'),
                               ('acceleration', 'jerk')):
        difference = (np.array(high[source])-low[source])/(2.*delta)
        assert current[derivative] == pytest.approx(difference, abs=1e-7)


@pytest.mark.parametrize('end', [False, True])
def test_outside_trajectory_is_stationary_in_both_frames(plan, reference, end):
    time_s = plan['duration_s']+10. if end else -10.
    for sample in (sample_world(plan, time_s), sample_fc(plan, time_s, reference)):
        for field in ('velocity', 'acceleration', 'jerk'):
            assert sample[field] == [0., 0., 0.]
        assert sample['time_s'] == (plan['duration_s'] if end else 0.)
        if end:
            assert sample['phase'] == 'hold'


@pytest.mark.parametrize(('field', 'value'), [
    ('schema_version', 2), ('schema_version', True), ('schema_version', 1.),
    ('world_frame', 'camera_ned'), ('fc_frame', 'enu'), ('verified', False), ('verified', 1),
    ('origin_world', [0., 0.]), ('origin_world', [False, 0., 0.]),
    ('origin_world', [math.inf, 0., 0.]), ('north_yaw_world_rad', math.nan),
    ('north_yaw_world_rad', True), ('north_yaw_world_rad', '0'),
    ('ground_z_world_m', math.inf), ('ground_z_world_m', False),
    ('reference_revision', ''), ('reference_revision', 1), ('fc_epoch', ''), ('fc_epoch', ' '),
])
def test_invalid_reference_is_rejected(plan, reference, field, value):
    reference[field] = value
    with pytest.raises(ValueError):
        sample_fc(plan, 0., reference)


def test_reference_must_be_complete_and_explicit(plan, reference):
    for missing in reference:
        with pytest.raises(ValueError):
            sample_fc(plan, 0., {key: value for key, value in reference.items() if key != missing})
    for value in (None, {}, [], dict(reference, unexpected=0)):
        with pytest.raises(ValueError):
            sample_fc(plan, 0., value)
    assert sample_world(plan, 0.)['position'] == [3., 0., -1.]


@pytest.mark.parametrize('time_s', [math.nan, math.inf, True, '1'])
def test_invalid_time_reuses_sampler_guard(plan, time_s):
    with pytest.raises(ValueError):
        sample_world(plan, time_s)


def test_nonfinite_curve_is_rejected(plan):
    invalid = deepcopy(plan)
    invalid['segments'][0]['control_points'][1][0] = math.inf
    with pytest.raises(ValueError):
        sample_world(invalid, 1.)


@pytest.mark.parametrize('profile', ['legacy', 'stl'])
def test_validation_accepts_existing_stopped_and_continuous_takeoff_curves(profile):
    options = {}
    if profile == 'stl':
        airframe = load_profile(Path(__file__).resolve().parents[1] / 'config' / 'stl_pacer_quad.json')
        options = {key: value for key, value in airframe['flight_parameters'].items() if key in PLANNER_KEYS}
    curve = build_static_plan([3., 0., -1.], [30., 12., 10.], **options)
    before = deepcopy(curve)
    assert validate_samples(curve) == 5*len(curve['segments'])
    assert curve == before


@pytest.mark.parametrize(('segment', 'timing'), [
    (0, [0., .1, .2, 1., 1., 1.]),  # Initial velocity.
    (0, [0., 0., .1, 1., 1., 1.]),  # Initial acceleration.
    (-1, [0., 0., 0., .8, .9, 1.]),  # Final velocity.
    (-1, [0., 0., 0., .9, 1., 1.]),  # Final acceleration.
])
def test_validation_rejects_nonstationary_global_endpoints(plan, segment, timing):
    curve = deepcopy(plan)
    curve['segments'][segment]['time_control_points'] = timing
    with pytest.raises(ValueError, match='nonstationary'):
        validate_samples(curve)


@pytest.mark.parametrize(('timing', 'derivative'), [
    ([0., .1, .2, 1., 1., 1.], 'velocity'),
    ([0., 0., .1, 1., 1., 1.], 'acceleration'),
])
def test_validation_checks_each_side_of_join_not_just_sampler_boundary(plan, timing, derivative):
    curve = deepcopy(plan)
    curve['segments'][1]['time_control_points'] = timing
    # At the shared timestamp sample_plan selects the preceding segment and
    # would hide the discontinuous derivative on the next segment's start.
    at_join = sample_world(curve, curve['segments'][1]['start_time_s'])
    assert at_join[derivative] == [0., 0., 0.]
    with pytest.raises(ValueError, match='discontinuous_' + derivative):
        validate_samples(curve)


def test_validation_rejects_position_jump_nonfinite_and_excessive_segments(plan):
    curve = deepcopy(plan)
    curve['segments'][1]['control_points'][0][0] += .01
    with pytest.raises(ValueError, match='discontinuous_position'):
        validate_samples(curve)
    curve = deepcopy(plan)
    curve['segments'][0]['control_points'][1][0] = math.inf
    with pytest.raises(ValueError):
        validate_samples(curve)
    for segments in ([], [plan['segments'][0]]*33):
        with pytest.raises(ValueError, match='segments'):
            validate_samples(dict(plan, segments=segments))


def test_execution_validation_preserves_explicit_inputs_and_uses_fc_origin(plan, reference, limits):
    curve = deepcopy(plan)
    for key in ('home', 'goal'):
        curve[key][0] += 100.
    for segment in curve['segments']:
        for point in segment['control_points']:
            point[0] += 100.
    reference['origin_world'][0] += 100.
    before = deepcopy((curve, reference, limits))
    assert validate_execution_plan(curve, reference, limits) is None
    assert (curve, reference, limits) == before
    reference['origin_world'][0] = 0.
    with pytest.raises(ValueError, match='horizontal'):
        validate_execution_plan(curve, reference, limits)


def test_execution_validation_requires_all_explicit_finite_positive_limits(plan, reference, limits):
    for key in limits:
        for value in (True, 0., -1., math.inf, math.nan, '1', 10**1000):
            with pytest.raises(ValueError):
                validate_execution_plan(plan, reference, dict(limits, **{key: value}))
        with pytest.raises(ValueError, match='limits'):
            validate_execution_plan(plan, reference, {name: value for name, value in limits.items() if name != key})
    for value in (None, [], dict(limits, unknown_limit=1.)):
        with pytest.raises(ValueError, match='limits'):
            validate_execution_plan(plan, reference, value)
    with pytest.raises(ValueError, match='reference'):
        validate_execution_plan(plan, dict(reference, verified=False), limits)


@pytest.mark.parametrize(('axis', 'value', 'reason'), [(0, 100., 'horizontal'), (2, -1.1, 'height'), (2, 20., 'height')])
def test_execution_validation_checks_whole_control_hull(plan, reference, limits, axis, value, reason):
    curve = deepcopy(plan)
    curve['segments'][0]['control_points'][1][axis] = value
    with pytest.raises(ValueError, match=reason):
        validate_execution_plan(curve, reference, limits)


@pytest.mark.parametrize('limit', ['max_speed', 'max_acceleration', 'max_jerk'])
def test_execution_validation_rejects_continuous_derivative_bound_over_limit(plan, reference, limits, limit):
    limits[limit] = 1e-6
    with pytest.raises(ValueError, match=limit):
        validate_execution_plan(plan, reference, limits)


def test_execution_validation_keeps_c2_and_explicit_ground_checks(plan, reference, limits):
    curve = deepcopy(plan)
    curve['segments'][1]['time_control_points'] = [0., .1, .2, 1., 1., 1.]
    with pytest.raises(ValueError, match='discontinuous_velocity'):
        validate_execution_plan(curve, reference, limits)
    with pytest.raises(ValueError, match='height'):
        validate_execution_plan(plan, dict(reference, ground_z_world_m=0.), limits)


def test_execution_validation_accepts_existing_multicopter_continuous_motion_bounds(reference, limits):
    profile = load_profile(Path(__file__).resolve().parents[1] / 'config' / 'stl_pacer_quad.json')
    options = {key: value for key, value in profile['flight_parameters'].items() if key in PLANNER_KEYS}
    curve = build_static_plan([3., 0., -1.], [30., 12., 10.], **options)
    limits.update({key: options[key] for key in ('max_speed', 'max_acceleration', 'max_jerk')})
    assert validate_execution_plan(curve, reference, limits) is None


@pytest.mark.parametrize('explicit_timing', [False, True])
def test_execution_validation_retains_existing_analytic_bound_for_default_timing(reference, limits, explicit_timing):
    limits.update(max_speed=1.5, max_acceleration=.6, max_jerk=1.2)
    curve = build_plan([3., 0., -1.], [15., 0., 7.], takeoff_height=3.,
                       max_speed=1.5, max_acceleration=.6, max_jerk=1.2)
    if explicit_timing:
        for segment in curve['segments']:
            segment['time_control_points'] = [0., 0., 0., 1., 1., 1.]
    # The original analytic bound is .6. A different conservative Bernstein
    # hull is slightly larger; it must not invalidate an existing proof.
    before = deepcopy(curve)
    assert validate_execution_plan(curve, reference, limits) is None
    assert curve == before


def test_execution_validation_accepts_stationary_segments(plan, reference, limits):
    curve = deepcopy(plan)
    curve['goal'] = list(curve['home'])
    for segment in curve['segments']:
        segment['control_points'] = [list(curve['home']) for _ in range(4)]
    assert validate_execution_plan(curve, reference, limits) is None


def test_execution_validation_rejects_extreme_motion_limit_without_numeric_overflow(plan, reference, limits):
    limits['max_acceleration'] = 1e-300
    with pytest.raises(ValueError):
        validate_execution_plan(plan, reference, limits)
