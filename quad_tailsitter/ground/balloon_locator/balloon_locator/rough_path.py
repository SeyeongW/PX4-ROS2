"""Display-only path from nominal optics, observed box and SIYI attitude.

The local origin is the camera rotation centre, with x forward, y left and z
up at the assumed mount reference. It is neither GPS nor the FC frame, and
power-on does not survey its axes. A phone image gives an equivalent-size
range, not the distance to that phone. Nothing here creates a command draft.
"""
import math
from numbers import Real
from pathlib import Path

import numpy as np

from .geometry import pixel_ray_ned
from .photo_range import estimate_photo_range


def _numbers(values, length):
    try:
        if len(values) != length or any(isinstance(v, (bool, np.bool_))
                or not isinstance(v, Real) or not math.isfinite(v) for v in values):
            return None
        return tuple(float(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        return None


def load_rough_zoom_reference(path, *, device, image_size):
    """Read a source-bound display reference once; this is not lens calibration."""
    from .station_prepare import parse_json
    data = parse_json(Path(path).expanduser().read_text(encoding='utf-8'))
    if (not isinstance(data, dict) or type(data.get('schema_version')) is not int
            or data['schema_version'] != 1 or data.get('basis') != 'single_distance_reference'):
        raise ValueError('invalid_rough_zoom_reference_schema')
    size = data.get('image_size')
    if (not isinstance(size, list) or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)
            or tuple(size) != tuple(image_size)):
        raise ValueError('rough_zoom_reference_resolution_mismatch')
    if not isinstance(data.get('device'), str) or not data['device'] or data['device'] != device:
        raise ValueError('rough_zoom_reference_device_mismatch')
    reference = _numbers((data.get('reference_distance_m'), data.get('reference_diameter_m')), 2)
    if reference is None or min(reference) <= 0.:
        raise ValueError('invalid_rough_zoom_reference_dimensions')
    entries = data.get('focal_px_by_zoom')
    if not isinstance(entries, dict) or not entries:
        raise ValueError('invalid_rough_zoom_reference_entries')
    focals = {}
    for key, value in entries.items():
        try:
            zoom = float(key)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError('invalid_rough_zoom_reference_zoom') from error
        focal = _numbers((value,), 1)
        if (not math.isfinite(zoom) or not 1. <= zoom <= 6.
                or focal is None or focal[0] <= 0.
                or any(abs(zoom-other) <= .02 for other in focals)):
            raise ValueError('invalid_or_overlapping_rough_zoom_reference_entry')
        focals[zoom] = focal[0]
    return dict(schema_version=1, image_size=size, device=device,
        reference_distance_m=reference[0], reference_diameter_m=reference[1],
        focal_px_by_zoom=focals, basis='single_distance_reference')


def estimate_rough_target(bbox, image_size, diameter_m, hfov_deg, zoom, attitude, *,
                         home_world=(3., 0., -1.), effective_focal_px=None):
    """Project one observation without building or sampling a flight path.

    ``bbox`` must be the current observed (x,y,width,height), before mirroring,
    not a predicted/smoothed box. The caller owns freshness and frame/attitude
    synchronization. ``attitude`` is the corrected SIYI yaw/pitch/roll in deg.
    An optional single-distance focal reference changes both range and ray;
    it does not remove the assumed uncertainty or authorize calibrated output.
    """
    result = dict(state='rough_preview', basis='assumed_intrinsics_and_gimbal',
        frame='camera_base_z_up', calibration_valid=False, command=None,
        command_ready=False, flight_ready=False, geometry_ready=False,
        reason='invalid_rough_geometry_input', target_world=None, home_world=None,
        range_m=None, bbox_diameter_px=None, assumptions={}, uncertainty=None, path=None)
    box = _numbers(bbox, 4)
    size = _numbers(image_size, 2)
    optics = _numbers((diameter_m, hfov_deg, zoom), 3)
    home = _numbers(home_world, 3)
    angles = (_numbers(tuple(attitude.get(key) for key in ('yaw', 'pitch', 'roll')), 3)
              if isinstance(attitude, dict) else None)
    if (box is None or size is None or optics is None or home is None or angles is None
            or not 1. <= optics[2] <= 6. or not 0. < optics[1] < 180.
            or abs(angles[0]) > 360. or abs(angles[1]) > 90. or abs(angles[2]) > 180.
            or max(abs(v) for v in home) > 1000.):
        return result
    diameter, hfov, zoom = optics
    effective_hfov = math.degrees(2.*math.atan(math.tan(math.radians(hfov)/2.) / zoom))
    focal = size[0] / (2.*math.tan(math.radians(effective_hfov)/2.))
    referenced = effective_focal_px is not None
    if referenced:
        supplied = _numbers((effective_focal_px,), 1)
        if supplied is None or supplied[0] <= 0.:
            return result
        focal = supplied[0]
        effective_hfov = math.degrees(2.*math.atan(size[0]/(2.*focal)))
    observed = estimate_photo_range(box, size, diameter, effective_hfov)
    if observed is None:
        return result
    distance = observed['range_m']
    if distance > 1000.:
        result['reason'] = 'preview_computation_extent_exceeded'
        return result
    x, y, width, height = box
    image_width, image_height = size
    try:
        ray = pixel_ray_ned(x+width/2., y+height/2.,
            (image_width-1.)/2., (image_height-1.)/2., focal, *angles,
            rotation_order='zxy')
        target = ray*np.array([1., -1., -1.])*distance
        if not np.isfinite(target).all():
            return result
        # Deliberately assumed uncertainty floors; common size/optics errors
        # must not vanish through frame averaging or enter the calibrated UKF.
        common = (.10**2 + .10**2)*np.outer(target, target)
        frame = (2./width)**2*np.outer(target, target)
        frame += (distance*math.radians(2.))**2*np.eye(3)
        covariance = common + frame
        if not np.isfinite(covariance).all():
            return result
    except (TypeError, ValueError, OverflowError, FloatingPointError):
        return result
    result.update(target_world=target.tolist(), home_world=list(home), range_m=distance,
        bbox_diameter_px=width,
        assumptions=dict(diameter_m=diameter, hfov_deg=hfov,
            effective_hfov_deg=effective_hfov, effective_focal_px=focal,
            zoom=zoom, square_pixels=True,
            principal_point='image_center', lens_distortion='unmodeled',
            zoom_focal_relation=('per_zoom_single_distance_reference' if referenced else 'assumed_linear'),
            zoom_reference_applied=referenced,
            range_reference_basis=('single_distance_reference' if referenced else 'nominal_fov'),
            range_reference_distance_m=None, attitude_rotation_order='zxy',
            camera_mount_axes='assumed_not_surveyed', home_source='user_approximation',
            size_measurement='current_observed_box_width',
            range_interpretation='real_balloon_equivalent_not_phone_distance',
            controller_limits='display_only_legacy_not_validated_for_aircraft'),
        uncertainty=dict(basis='assumed_not_measured', diameter_rel_sigma=.10,
            focal_rel_sigma=.10, box_width_sigma_px=2., angle_sigma_deg=2.,
            common_covariance_m2=common.tolist(), frame_covariance_m2=frame.tolist(),
            covariance_m2=covariance.tolist()))
    result['reason'] = 'rough_target_estimated'
    return result


def build_rough_path(estimate, *, integer_target=False):
    """Build a display path only when its accepted target needs replacing."""
    result = dict(estimate, assumptions=dict(estimate['assumptions']))
    if result['target_world'] is None:
        return result
    target = np.asarray(result['target_world'], dtype=float)
    home = np.asarray(result['home_world'], dtype=float)
    covariance = np.asarray(result['uncertainty']['covariance_m2'], dtype=float)
    raw_rise = float(target[2]-home[2])
    if integer_target:
        result['raw_target_world'] = target.tolist()
        result['target_world'] = [round(float(value)) for value in target]
        target = np.asarray(result['target_world'], dtype=float)
        result['assumptions']['preview_goal_step_m'] = 1.
    rise = float(target[2]-home[2])
    if raw_rise <= .4 or rise <= .4:
        result['reason'] = 'target_too_low_for_preview_ascent'
        return result
    height = min(3., .5*rise)
    try:
        from jol_perception.static_flight_core import build_static_plan
        plan = build_static_plan(home, target, target_covariance=covariance,
            controller_profile='legacy', max_speed=1.5, max_acceleration=.6,
            max_jerk=1.2, takeoff_height=height, standoff=0.,
            target_is_virtual_waypoint=True, target_is_pass_through_gate=False,
            sample_period=max(.5, float(np.linalg.norm(target-np.asarray(home)))/80.))
        samples = plan['samples']
        indices = np.linspace(0, len(samples)-1, min(len(samples), 128), dtype=int)
        result.update(geometry_ready=True, reason='assumed_geometry_preview_only',
            path=dict(samples=[dict(position=samples[int(i)]['position']) for i in indices],
                duration_s=plan['duration_s'], takeoff_height_m=height, display_only=True))
    except (ImportError, TypeError, ValueError, OverflowError, FloatingPointError):
        result['reason'] = 'rough_preview_planner_rejected'
    return result


def estimate_rough_path(bbox, image_size, diameter_m, hfov_deg, zoom, attitude, *,
                       home_world=(3., 0., -1.)):
    """Compatibility entry point; retain full-precision geometry by default."""
    return build_rough_path(estimate_rough_target(bbox, image_size, diameter_m,
        hfov_deg, zoom, attitude, home_world=home_world))
