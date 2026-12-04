"""One explicit field survey for USB pixels, the locator and the path preview.

Loading this file performs no device IO. Missing measurements never become
nominal camera specifications, FC observations or permission to fly.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .camera_calibration import CameraCalibration
from .usb_mission import REQUIRED_PLAN_OPTIONS


LOCATOR_REQUIRED = (
    'base_heading_deg', 'yaw_sign', 'yaw_zero_deg', 'pitch_sign', 'pitch_zero_deg',
    'roll_sign', 'roll_zero_deg', 'gimbal_rotation_order', 'offset_ned',
    'pixel_sigma_px', 'diameter_rel_sigma', 'focal_rel_sigma', 'diameter_bias_sigma_px',
    'angle_sigma_deg', 'extrinsic_translation_std_m', 'camera_time_std_s')
LOCATOR_OPTIONAL = ('max_range_m', 'min_diameter_px', 'max_attitude_gap_sec',
    'max_measurement_age_sec', 'min_samples', 'max_sigma_m', 'center_tolerance_deg',
    'forget', 'min_gate_samples')
PROFILE_CLI_OPTIONS = ('--calibration-file', '--calibration-zoom', '--balloon-diameter-m',
                       '--mission-context', '--width', '--height')


@dataclass(frozen=True)
class FieldProfile:
    path: str
    revision: str
    calibration: CameraCalibration
    tracker_options: dict
    locator_parameters: dict
    mission_context: dict


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f'field_profile.{name}: object required')
    return value


def _required(document, names, section):
    missing = [f'{section}.{name}' for name in names if name not in document or document[name] is None]
    if missing:
        raise ValueError('field_profile missing: ' + ', '.join(missing))


def _number(value, name, *, minimum=None, positive=False):
    try:
        finite = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        finite = False
    if (not finite
            or minimum is not None and value < minimum or positive and value <= 0):
        raise ValueError(f'field_profile.{name}: invalid finite number')
    return float(value)


def load_field_profile(path):
    path = Path(path).expanduser().resolve()
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f'field_profile: cannot read JSON {path}: {error}') from error
    _object(document, 'root')
    _required(document, ('schema_version', 'camera', 'locator', 'mission_context'), 'root')
    if type(document['schema_version']) is not int or document['schema_version'] != 1:
        raise ValueError('field_profile.schema_version: expected 1')
    camera = _object(document['camera'], 'camera')
    locator = dict(_object(document['locator'], 'locator'))
    mission = dict(_object(document['mission_context'], 'mission_context'))
    _required(camera, ('calibration_file', 'calibration_zoom', 'balloon_diameter_m', 'verified'), 'camera')
    _required(locator, LOCATOR_REQUIRED, 'locator')
    _required(mission, ('world_frame', 'home_world', 'home_source',
                        'ned_reference', 'plan_options'), 'mission_context')
    unknown = set(locator) - set(LOCATOR_REQUIRED + LOCATOR_OPTIONAL)
    if unknown:
        raise ValueError('field_profile.locator: unsupported parameters ' + ', '.join(sorted(unknown)))
    if type(camera['verified']) is not bool:
        raise ValueError('field_profile.camera.verified: explicit boolean required')
    zoom = _number(camera['calibration_zoom'], 'camera.calibration_zoom')
    # The field UI always locks coordinates at 5.5x. Accepting a 1x/3x
    # calibration here starts a station that can never prepare its local path.
    if zoom != 5.5:
        raise ValueError('field_profile.camera.calibration_zoom: coordinate lock requires measured 5.5x calibration')
    diameter = _number(camera['balloon_diameter_m'], 'camera.balloon_diameter_m', positive=True)
    if not isinstance(camera['calibration_file'], str) or not camera['calibration_file'].strip():
        raise ValueError('field_profile.camera.calibration_file: path required')
    calibration_path = Path(camera['calibration_file']).expanduser()
    if not calibration_path.is_absolute():
        calibration_path = path.parent / calibration_path
    calibration_path = calibration_path.resolve()
    try:
        calibration_bytes = calibration_path.read_bytes()
        calibration = CameraCalibration(calibration_path)
    except (OSError, ValueError) as error:
        raise ValueError(f'field_profile.camera.calibration_file: {error}') from error
    for name in LOCATOR_REQUIRED + LOCATOR_OPTIONAL:
        if name not in locator or name in ('offset_ned', 'gimbal_rotation_order'):
            continue
        value = _number(locator[name], 'locator.' + name)
        if name.endswith('_sign') and value not in (-1., 1.):
            raise ValueError(f'field_profile.locator.{name}: expected -1 or 1')
        if name.endswith('_sigma') or name.endswith('_sigma_px') or name in (
                'angle_sigma_deg', 'extrinsic_translation_std_m', 'camera_time_std_s', 'center_tolerance_deg'):
            if value < 0:
                raise ValueError(f'field_profile.locator.{name}: expected nonnegative value')
        if name in ('pixel_sigma_px', 'max_range_m', 'min_diameter_px', 'max_attitude_gap_sec',
                    'max_measurement_age_sec', 'max_sigma_m') and value <= 0:
            raise ValueError(f'field_profile.locator.{name}: expected positive value')
        if name in ('min_samples', 'min_gate_samples'):
            if type(locator[name]) is not int or value < (1 if name == 'min_samples' else 0):
                raise ValueError(f'field_profile.locator.{name}: invalid sample count')
        else:
            locator[name] = value
    if 'forget' in locator and not 0 < locator['forget'] <= 1:
        raise ValueError('field_profile.locator.forget: expected 0..1, excluding zero')
    if locator['gimbal_rotation_order'] not in ('zxy', 'zyx'):
        raise ValueError('field_profile.locator.gimbal_rotation_order: expected zxy or zyx')
    if (not isinstance(locator['offset_ned'], list) or len(locator['offset_ned']) != 3
            or any(type(v) not in (int, float) or v != 0 for v in locator['offset_ned'])):
        raise ValueError('field_profile.locator.offset_ned: camera origin requires [0,0,0]')
    locator['offset_ned'] = [0., 0., 0.]
    if mission['world_frame'] != 'world_z_up':
        raise ValueError('field_profile.mission_context.world_frame: expected world_z_up')
    if mission['home_source'] != 'manual_user':
        raise ValueError('field_profile.mission_context.home_source: expected manual_user; no FC position source')
    if not isinstance(mission['home_world'], list) or len(mission['home_world']) != 3:
        raise ValueError('field_profile.mission_context.home_world: explicit XYZ required')
    mission['home_world'] = [_number(v, 'mission_context.home_world') for v in mission['home_world']]
    reference = _object(mission['ned_reference'], 'mission_context.ned_reference')
    _required(reference, ('frame_id', 'origin_role', 'origin_world', 'north_yaw_world_rad'),
              'mission_context.ned_reference')
    if reference['frame_id'] != 'local_ned' or reference['origin_role'] != 'camera_rotation_center':
        raise ValueError('field_profile.mission_context.ned_reference: camera local_ned reference required')
    if not isinstance(reference['origin_world'], list) or len(reference['origin_world']) != 3:
        raise ValueError('field_profile.mission_context.ned_reference.origin_world: explicit camera XYZ required')
    for value in reference['origin_world']:
        _number(value, 'mission_context.ned_reference.origin_world')
    _number(reference['north_yaw_world_rad'], 'mission_context.ned_reference.north_yaw_world_rad')
    _object(mission['plan_options'], 'mission_context.plan_options')
    _required(mission['plan_options'], REQUIRED_PLAN_OPTIONS, 'mission_context.plan_options')
    # Bind the actual calibration contents as well as the declared settings;
    # moving a profile with the same relative files does not change its identity.
    try:
        encoded = json.dumps(document, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise ValueError('field_profile: all values must be finite JSON values') from error
    revision = hashlib.sha256(encoded + b'\0' + calibration_bytes).hexdigest()
    mission.update(field_profile_revision=revision, actual_fc_position_observed=False,
                   flight_ready=False)
    locator.update(image_width=float(calibration.width), image_height=float(calibration.height),
                   balloon_diameter_m=diameter, calibration_valid=camera['verified'],
                   require_camera_info=True, pose_source='gimbal', frame_id='local_ned',
                   field_profile_revision=revision)
    tracker = dict(calibration_file=str(calibration_path), calibration_zoom=zoom,
                   balloon_diameter_m=diameter, width=calibration.width, height=calibration.height)
    return FieldProfile(str(path), revision, calibration, tracker, locator, mission)
