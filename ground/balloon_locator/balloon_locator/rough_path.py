"""Display-only path from nominal optics, observed box and SIYI attitude.

The local origin is the camera rotation centre, with x forward, y left and z
up at the assumed mount reference. It is neither GPS nor the FC frame, and
power-on does not survey its axes. A phone image gives an equivalent-size
range, not the distance to that phone. Nothing here creates a command draft.
"""
import math
from numbers import Real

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


def estimate_rough_path(bbox, image_size, diameter_m, hfov_deg, zoom, attitude, *,
                       home_world=(3., 0., -1.)):
    """Return a JSON-safe sketch, independent of calibrated mission readiness.

    ``bbox`` must be the current observed (x,y,width,height), before mirroring,
    not a predicted/smoothed box. The caller owns freshness and frame/attitude
    synchronization. ``attitude`` is the corrected SIYI yaw/pitch/roll in deg.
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
    observed = estimate_photo_range(box, size, diameter, effective_hfov)
    if observed is None:
        return result
    distance = observed['range_m']
    if distance > 1000.:
        result['reason'] = 'preview_computation_extent_exceeded'
        return result
    x, y, width, height = box
    image_width, image_height = size
    focal = image_width / (2.*math.tan(math.radians(effective_hfov)/2.))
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
            effective_hfov_deg=effective_hfov, zoom=zoom, square_pixels=True,
            principal_point='image_center', lens_distortion='unmodeled',
            zoom_focal_relation='assumed_linear', attitude_rotation_order='zxy',
            camera_mount_axes='assumed_not_surveyed', home_source='user_approximation',
            size_measurement='current_observed_box_width',
            range_interpretation='real_balloon_equivalent_not_phone_distance',
            controller_limits='display_only_legacy_not_validated_for_aircraft'),
        uncertainty=dict(basis='assumed_not_measured', diameter_rel_sigma=.10,
            focal_rel_sigma=.10, box_width_sigma_px=2., angle_sigma_deg=2.,
            common_covariance_m2=common.tolist(), frame_covariance_m2=frame.tolist(),
            covariance_m2=covariance.tolist()))
    rise = float(target[2]-home[2])
    if rise <= .4:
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
