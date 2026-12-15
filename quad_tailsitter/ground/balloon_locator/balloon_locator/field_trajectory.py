"""Evaluate an accepted exact curve; no planning, device IO or flight readiness.

The caller normalizes the transport envelope with station_prepare.normalize and
compares the reference revision/FC epoch with current observations. A verified
reference here is an explicit coordinate assertion, never evidence of a live FC.
"""
import math
import re

import numpy as np

from jol_perception.observation_path import _composed_derivative_bounds, _evaluate, _positive, _segment, _xyz, sample_plan
from jol_perception.static_flight_core import flight_frame


_REFERENCE_KEYS = {'schema_version', 'world_frame', 'fc_frame', 'origin_world',
                   'north_yaw_world_rad', 'ground_z_world_m', 'reference_revision',
                   'fc_epoch', 'verified'}
_VECTORS = ('position', 'velocity', 'acceleration', 'jerk')
_LIMIT_KEYS = {'max_speed', 'max_acceleration', 'max_jerk', 'horizontal_limit_m',
               'height_limit_m', 'start_tolerance_m', 'arrival_tolerance_m', 'max_target_age_s'}


def _reference(value):
    if (not isinstance(value, dict) or set(value) != _REFERENCE_KEYS
            or type(value['schema_version']) is not int or value['schema_version'] != 1
            or value['world_frame'] != 'world_z_up' or value['fc_frame'] != 'local_ned'
            or value['verified'] is not True or not isinstance(value['origin_world'], list)):
        raise ValueError('explicit_verified_fc_reference_required')
    result = dict(value, origin_world=_xyz(value['origin_world'], 'FC origin world').tolist())
    for key in ('north_yaw_world_rad', 'ground_z_world_m'):
        try:
            valid = type(value[key]) in (int, float) and math.isfinite(value[key])
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError('invalid_' + key)
        result[key] = float(value[key])
    for key in ('reference_revision', 'fc_epoch'):
        if not isinstance(value[key], str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}', value[key]):
            raise ValueError('invalid_' + key)
    return result


def sample_world(plan, time_s):
    """Return P/V/A/J in the normalized envelope's world-Z-up coordinate frame."""
    sample = dict(sample_plan(plan, time_s), frame_id='world_z_up')
    for key in _VECTORS:
        sample[key] = _xyz(sample[key], 'sample ' + key).tolist()
    return sample


def validate_samples(plan):
    """Check 5 finite P/V/A/J samples per normalized segment and C2 joins.

    Global endpoints must have zero V/A within 1e-7; joins may have nonzero
    speed but equal P/V/A within 1e-7. Returns 5*segment_count (at most 160).
    This bounded receipt check is not continuous dynamics certification.
    """
    try:
        segments = plan['segments']
        if not isinstance(segments, list) or not 1 <= len(segments) <= 32:
            raise ValueError('invalid_segments')
        previous = None
        for segment in segments:
            samples = []
            for fraction in (0., .25, .5, .75, 1.):
                sample = _evaluate(segment, segment['start_time_s']+fraction*segment['duration_s'])
                samples.append({key: _xyz(sample[key], 'sample ' + key) for key in _VECTORS})
            start, end = samples[0], samples[-1]
            if previous is None:
                if any(abs(start[key]).max() > 1e-7 for key in ('velocity', 'acceleration')):
                    raise ValueError('nonstationary_path_start')
            else:
                for key in ('position', 'velocity', 'acceleration'):
                    if abs(start[key]-previous[key]).max() > 1e-7:
                        raise ValueError('discontinuous_' + key)
            previous = end
        if any(abs(previous[key]).max() > 1e-7 for key in ('velocity', 'acceleration')):
            raise ValueError('nonstationary_path_end')
        return 5*len(segments)
    except (KeyError, TypeError, OverflowError, ZeroDivisionError) as error:
        raise ValueError('invalid_exact_curve_samples') from error


def validate_execution_plan(plan, reference, limits):
    """Check an accepted exact curve once against explicit geometric/motion limits.

    Control hulls bound the whole path; existing analytic/composed derivative
    bounds cover continuous V/A/J. Limits and the reference are caller declarations,
    not measured aircraft capability, collision clearance or flight readiness.
    """
    reference = _reference(reference)
    if not isinstance(limits, dict) or set(limits) != _LIMIT_KEYS:
        raise ValueError('explicit_execution_limits_required')
    limits = {key: _positive(value, key) for key, value in limits.items()}
    ground = reference['ground_z_world_m']
    ceiling = ground+limits['height_limit_m']
    if not math.isfinite(ceiling):
        raise ValueError('invalid_height_limit_m')
    validate_samples(plan)
    origin = np.asarray(reference['origin_world'])
    for segment in plan['segments']:
        points = np.asarray(segment['control_points'], dtype=float)
        if np.any(points[:, 2] < ground) or np.any(points[:, 2] > ceiling):
            raise ValueError('path_outside_height_limit_m')
        if np.any(np.linalg.norm(points[:, :2]-origin[:2], axis=1) > limits['horizontal_limit_m']):
            raise ValueError('path_outside_horizontal_limit_m')
        duration = _positive(segment['duration_s'], 'segment duration')
        timing = segment.get('time_control_points')
        if np.all(points == points[0]):
            bounds = [0., 0., 0.]
        elif timing is None or timing == [0., 0., 0., 1., 1., 1.]:
            # Both bounds are valid; a looser Bernstein hull must not reject a
            # curve already certified by the default timing's analytic bound.
            template = _segment(points, 0., segment['phase'], limits['max_speed'],
                                limits['max_acceleration'], limits['max_jerk'], composed_bounds=True)
            ratio = template['duration_s']/duration
            try:
                bounds = [template['continuous_bounds'][key]*ratio**order for order, key in
                          enumerate(('speed_m_s', 'acceleration_m_s2', 'jerk_m_s3'), 1)]
            except OverflowError as error:
                raise ValueError('invalid_motion_bound_scale') from error
        else:
            bounds = [numerator/duration**order for order, numerator in
                      enumerate(_composed_derivative_bounds(points, timing), 1)]
        for key, bound in zip(('max_speed', 'max_acceleration', 'max_jerk'), bounds):
            if not math.isfinite(bound) or bound > limits[key]+1e-7:
                raise ValueError('path_exceeds_' + key)


def sample_fc(plan, time_s, reference):
    """Map a world sample to an explicit FC local NED origin, rotating V/A/J.

    ground_z_world_m is preserved, not silently substituted for either origin.
    Live reference validity and FC estimator resets must be checked by the caller.
    """
    reference = _reference(reference)
    # Reuse the existing pure geometry function. Its controller_ready key is a
    # geometry guard, not a claim that any controller/device has been connected.
    origin, rotation = flight_frame(dict(reference, controller_ready=True, setpoint_frame='jol/flight_ned'))
    sample = sample_world(plan, time_s)
    for key in _VECTORS:
        vector = _xyz(sample[key], 'world ' + key)
        transformed = rotation @ (vector-origin if key == 'position' else vector)
        sample[key] = _xyz(transformed, 'FC ' + key).tolist()
    sample.update(frame_id='local_ned', reference=reference)
    return sample
