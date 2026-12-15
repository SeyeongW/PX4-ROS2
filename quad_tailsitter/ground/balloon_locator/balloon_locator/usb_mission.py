"""Prepare a surveyed USB observation's path and command draft, without IO.

``world_frame='world_z_up'`` and all XYZ inputs must refer to the same surveyed
right-handed z-up world. Camera optical XYZ is not an accepted world frame.
``ned_reference`` explicitly locates the camera rotation centre in that world;
its north yaw and ``command_context.declination_deg`` follow the existing bridge's
magnetic/true-north convention (use zero declination for an already true north).

The context uses the bridge's field names and default quality limits: n >= 30,
sigma <= 2 m, age <= 1 s. ``current_stamp`` is supplied by the caller's clock;
this function validates a snapshot, not an ongoing lease. A prepared draft still
requires fresh runtime checks, launch approval and the actual FC/onboard link.
The preview path is not transmitted by MAV_CMD_USER_1, which carries one target.
Hardware planning requires explicit speed, ascent and target-approach choices;
it must not inherit the legacy simulator's defaults or auto-copy MC test limits.
"""
import json
import math

import numpy as np

from .geo import ned_to_global

# Global georeferencing and MAVLink addressing are needed for a command draft,
# but not for geometry in the camera's explicitly configured local frame.
COMMAND_ONLY_INPUTS = frozenset('command_context.' + name for name in (
    'cam_lat_deg', 'cam_lon_deg', 'cam_height_above_home_m', 'declination_deg',
    'target_system', 'target_component'))
REQUIRED_PLAN_OPTIONS = ('controller_profile', 'max_speed', 'max_acceleration',
    'max_jerk', 'takeoff_height', 'standoff', 'target_is_virtual_waypoint',
    'target_is_pass_through_gate')


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _xyz(value):
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(_number(item) for item in value))


def prepare_from_observation(context, observation, *, current_stamp, accepted_frame_stamps, zoom):
    """Bind surveyed context to a fresh locator observation from this zoom.

    Accepted frame stamps are ROS seconds from the App's calibrated-frame gate;
    ``zoom`` must be its confirmed readback, or None while unconfirmed. Context
    supplies survey/flight-home settings only, never a replacement target.
    """
    if not isinstance(context, dict):
        result = prepare_usb_mission()
        result['missing'].insert(0, 'mission_context')
        return result
    values = {key: context.get(key) for key in
              ('world_frame', 'home_world', 'home_source', 'ned_reference', 'plan_options')}
    observed = observation if isinstance(observation, dict) else {}
    configured = context.get('command_context')
    command = dict(configured) if isinstance(configured, dict) else {}
    for key in ('valid', 'frame_id', 'pose_source', 'calibration_valid', 'calibration_revision',
                'station_offset_ned', 'n', 'sigma_m', 'measurement_stamp', 'measurement_wall_age'):
        command[key] = observed.get(key)
    command['current_stamp'] = current_stamp
    values['command_context'] = command
    blocked = prepare_usb_mission(**values)
    missing = [key for key in blocked['missing']
               if key not in ('target_world', 'target_covariance') and key not in COMMAND_ONLY_INPUTS]
    profile_revision = context.get('field_profile_revision')
    if profile_revision is not None and (not isinstance(profile_revision, str)
            or not profile_revision.strip() or observed.get('field_profile_revision') != profile_revision):
        missing.append('observation.field_profile_revision')
    stamp, age = observed.get('measurement_stamp'), observed.get('measurement_wall_age')
    if not (_number(stamp) and _number(current_stamp) and 0 <= current_stamp-stamp <= .5
            and _number(age) and 0 <= age <= .5):
        missing.append('observation.freshness')
    try:
        accepted = _number(stamp) and any(_number(value) and abs(value-stamp) <= 1e-6
                                        for value in accepted_frame_stamps)
    except TypeError:
        accepted = False
    if not accepted:
        missing.append('observation.accepted_frame_stamp')
    if not (_number(zoom) and math.isclose(zoom, 5.5, abs_tol=.11)
            and _number(observed.get('zoom')) and math.isclose(observed['zoom'], zoom, abs_tol=.11)):
        missing.append('observation.confirmed_zoom')
    if observed.get('ground_truth_used') is not False:
        missing.append('observation.ground_truth_used')
    if not _xyz(observed.get('ned')):
        missing.append('observation.ned')
    covariance = observed.get('covariance')
    if not (isinstance(covariance, (list, tuple)) and len(covariance) == 3
            and all(_xyz(row) for row in covariance)):
        missing.append('observation.covariance')
    if missing:
        blocked.update(reason='현재 줌의 교정된 실측 관측·현장 기준 대기',
                       missing=list(dict.fromkeys(missing)))
        return blocked
    from jol_perception.static_flight_core import flight_frame, to_world
    reference = values['ned_reference']
    transform = dict(controller_ready=True, setpoint_frame='jol/flight_ned',
        origin_world=reference['origin_world'], north_yaw_world_rad=reference['north_yaw_world_rad'])
    _, rotation = flight_frame(transform)  # Geometry only; not actual FC readiness.
    target = to_world(observed['ned'], transform)
    world_covariance = rotation.T @ np.asarray(covariance, dtype=float) @ rotation
    result = prepare_usb_mission(**values, target_world=target.tolist(),
                                 target_covariance=world_covariance.tolist())
    if result['geometry_ready']:
        result.update(measurement_stamp=stamp, expires_at=stamp + .5,
                      calibration_revision=observed['calibration_revision'])
        if profile_revision is not None:
            result['field_profile_revision'] = profile_revision
    return result


def prepare_usb_mission(*, target_world=None, target_covariance=None, home_world=None,
                        world_frame=None, plan_options=None, ned_reference=None,
                        command_context=None, home_source=None):
    """Return JSON-safe blocked/prepared status; never publish or open a device.

    Required NED reference: frame_id='local_ned',
    origin_role='camera_rotation_center', origin_world=[x,y,z],
    north_yaw_world_rad=<surveyed north direction>.
    """
    result = dict(state='blocked', reason='좌표·현장 기준 입력 대기', missing=[],
        target_world=None, target_ned=None, path=None, command=None, command_ready=False,
        geometry_ready=False, launch_ready=False, home_source=home_source,
        actual_sent=False, requires_runtime_approval=True)
    missing = result['missing']
    if world_frame != 'world_z_up':
        missing.append('world_frame')
    for name, value in (('target_world', target_world), ('home_world', home_world)):
        if not _xyz(value):
            missing.append(name)
    covariance = None
    if (isinstance(target_covariance, (list, tuple)) and len(target_covariance) == 3
            and all(_xyz(row) for row in target_covariance)):
        candidate = np.asarray(target_covariance, dtype=float)
        try:
            if (np.allclose(candidate, candidate.T)
                    and np.min(np.linalg.eigvalsh(candidate)) >= -1e-10):
                covariance = candidate
        except np.linalg.LinAlgError:
            pass
    if covariance is None:
        missing.append('target_covariance')
    reference_valid = (isinstance(ned_reference, dict)
        and ned_reference.get('frame_id') == 'local_ned'
        and ned_reference.get('origin_role') == 'camera_rotation_center'
        and _xyz(ned_reference.get('origin_world'))
        and _number(ned_reference.get('north_yaw_world_rad')))
    if not reference_valid:
        missing.append('ned_reference')
    if not isinstance(command_context, dict):
        missing.append('command_context')
    if not isinstance(plan_options, dict):
        missing.append('plan_options')
    else:
        missing.extend('plan_options.' + key for key in REQUIRED_PLAN_OPTIONS if key not in plan_options)
    geometry_valid = not any(key in missing for key in
        ('world_frame', 'target_world', 'home_world', 'target_covariance'))
    geometry_valid = geometry_valid and not any(key.startswith('plan_options') for key in missing)
    if geometry_valid:
        from jol_perception.static_flight_core import build_static_plan, to_ned
        try:
            plan = build_static_plan(home_world, target_world, target_covariance=covariance,
                                     **plan_options)
            # Reject non-JSON/nonfinite options or output before handing it to UI.
            json.dumps(plan, allow_nan=False)
            result.update(path=plan, target_world=[float(value) for value in target_world])
            if reference_valid:
                # This adapter is only a geometry transform, not FC readiness.
                transform = dict(controller_ready=True, setpoint_frame='jol/flight_ned',
                    origin_world=ned_reference['origin_world'],
                    north_yaw_world_rad=ned_reference['north_yaw_world_rad'])
                result['target_ned'] = to_ned(target_world, transform).tolist()
                result.update(geometry_ready=True, state='preview_only',
                              reason='로컬 경로 초안 · 기체 전송 미준비')
        except (TypeError, ValueError, OverflowError) as exc:
            missing.append('path')
            result['reason'] = '경로 준비 거절: ' + str(exc)

    context = command_context if isinstance(command_context, dict) else {}
    if context:
        checks = {
            'valid': context.get('valid') is True,
            'frame_id': context.get('frame_id') == 'local_ned',
            'pose_source': context.get('pose_source') == 'gimbal',
            'calibration_valid': context.get('calibration_valid') is True,
            'calibration_revision': isinstance(context.get('calibration_revision'), str)
                and bool(context['calibration_revision'].strip()),
            'station_offset_ned': _xyz(context.get('station_offset_ned'))
                and all(value == 0 for value in context['station_offset_ned']),
        }
        numeric_limits = {
            'cam_lat_deg': (-90., 90.), 'cam_lon_deg': (-180., 180.),
            'cam_height_above_home_m': (-math.inf, math.inf),
            'declination_deg': (-360., 360.), 'n': (30, math.inf), 'sigma_m': (0., 2.),
            'measurement_stamp': (0., math.inf), 'current_stamp': (0., math.inf),
            'measurement_wall_age': (0., 1.),
        }
        for name, (low, high) in numeric_limits.items():
            value = context.get(name)
            checks[name] = _number(value) and low <= value <= high
        checks['cam_lat_deg'] = checks['cam_lat_deg'] and abs(context['cam_lat_deg']) < 90.
        for name in ('target_system', 'target_component'):
            value = context.get(name)
            checks[name] = type(value) is int and 1 <= value <= 255
        if checks['current_stamp'] and checks['measurement_stamp']:
            checks['current_stamp'] = 0 <= context['current_stamp'] - context['measurement_stamp'] <= 1.
        missing.extend('command_context.' + key for key, valid in checks.items() if not valid)
    elif isinstance(command_context, dict):
        missing.append('command_context')
    if missing:
        return result

    from pymavlink.dialects.v20 import common as mavlink
    lat, lon, alt = ned_to_global(*result['target_ned'],
        context['cam_lat_deg'], context['cam_lon_deg'], context['cam_height_above_home_m'],
        context['declination_deg'])
    if not all(math.isfinite(value) for value in (lat, lon, alt)) or not (
            -90. < lat < 90. and -180. <= lon <= 180.):
        result.update(reason='전역 좌표 범위 오류', missing=['global_coordinate'])
        return result
    result.update(state='prepared', reason='실측 입력 기반 경로·좌표 초안 준비 · 기체 전송 없음',
        command_ready=True, command=dict(message='COMMAND_INT',
            target_system=context['target_system'], target_component=context['target_component'],
            frame=mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT, command=mavlink.MAV_CMD_USER_1,
            current=0, autocontinue=0, param1=float(context['n']), param2=float(context['sigma_m']),
            param3=0., param4=0., x=int(round(lat * 1e7)), y=int(round(lon * 1e7)), z=float(alt)),
        calibration_revision=context['calibration_revision'],
        measurement_stamp=context['measurement_stamp'],
        expires_at=context['measurement_stamp'] + 1.)
    return result
