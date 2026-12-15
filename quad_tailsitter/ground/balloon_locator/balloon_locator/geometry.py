"""픽셀 -> 방향 -> NED 위치. ROS 의존성 없음.

좌표 규약 (이 패키지 전용, 레거시 pantilt_system의 부호 규약과 무관):
  - NED: x=북, y=동, z=하(아래가 +)
  - 카메라 FRD: x=전방, y=오른쪽, z=아래. 픽셀 (u,v)에서 u 오른쪽+, v 아래+
  - 방위각 az: 북 기준 시계방향 +[deg], 고각 el: 위쪽 +[deg]
  - 일반 Euler 기본: Rz(az) @ Ry(el) @ Rx(roll)
  - SIYI SDK 312: Rz(az) @ Rx(roll) @ Ry(el), rotation_order='zxy'
"""
import math

import numpy as np


def focal_px(width_px: float, hfov_deg_at_1x: float, zoom: float) -> float:
    """핀홀 모델. 줌 배율은 초점거리에 비례."""
    if (not np.isfinite([width_px, hfov_deg_at_1x, zoom]).all()
            or width_px <= 0 or not 0 < hfov_deg_at_1x < 180 or zoom <= 0):
        raise ValueError('invalid_focal_geometry')
    return (width_px / 2.0) / math.tan(math.radians(hfov_deg_at_1x) / 2.0) * zoom


def calibrated_intrinsics(info):
    """Rectified CameraInfo dictionary -> (fx, fy, cx, cy).

    Nonzero distortion is rejected; the hardware input must first be rectified
    using its measured calibration. A nominal FOV is not a substitute for K.
    """
    try:
        k = np.asarray(info['k'], float).reshape(3, 3)
        d = np.asarray(info.get('d', []), float)
        width, height = float(info['width']), float(info['height'])
        if (not np.isfinite(k).all() or not np.isfinite(d).all()
                or not np.isfinite([width, height]).all() or min(width, height) <= 0
                or min(k[0, 0], k[1, 1]) <= 0
                or not np.allclose(k[2], [0., 0., 1.])
                or not np.allclose([k[0, 1], k[1, 0]], 0.)
                or not 0 <= k[0, 2] < width or not 0 <= k[1, 2] < height
                or info.get('binning_x', 0) not in (0, 1)
                or info.get('binning_y', 0) not in (0, 1)
                or any(info.get('roi_offset', (0, 0)))):
            raise ValueError('invalid_calibrated_intrinsics')
        if (np.any(np.abs(d) > 1e-12)
                or info.get('distortion_model', 'plumb_bob') not in ('plumb_bob', 'rational_polynomial')):
            raise ValueError('rectified_camera_required')
        return float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    except (KeyError, TypeError, OverflowError) as error:
        raise ValueError('invalid_calibrated_intrinsics') from error


def optical_ray(u, v, intrinsics):
    """Unit ray in optical XYZ (right, down, forward), using actual K."""
    fx, fy, cx, cy = map(float, intrinsics)
    if not np.isfinite([u, v, fx, fy, cx, cy]).all() or min(fx, fy) <= 0:
        raise ValueError('invalid_optical_ray')
    ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.])
    length = np.linalg.norm(ray)
    if not math.isfinite(float(length)):
        raise ValueError('invalid_optical_ray')
    return ray / length


def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def ned_from_cam(az_deg: float, el_deg: float, roll_deg=0., rotation_order='zyx') -> np.ndarray:
    if not np.isfinite([az_deg,el_deg,roll_deg]).all() or rotation_order not in ('zyx','zxy'):
        raise ValueError('invalid_gimbal_orientation')
    yaw, pitch, roll = rot_z(math.radians(az_deg)), rot_y(math.radians(el_deg)), rot_x(math.radians(roll_deg))
    return yaw @ (pitch @ roll if rotation_order == 'zyx' else roll @ pitch)


def gimbal_to_azel(yaw_deg, pitch_deg, base_heading_deg=0.0,
                   yaw_sign=1.0, yaw_zero_deg=0.0, pitch_sign=1.0, pitch_zero_deg=0.0):
    """짐벌 보고값 -> (방위각, 고각). 부호/영점은 실기에서 확인해 파라미터로 맞춘다."""
    az = base_heading_deg + yaw_sign * (yaw_deg - yaw_zero_deg)
    el = pitch_sign * (pitch_deg - pitch_zero_deg)
    return az, el


def pixel_ray_ned(u, v, cx, cy, f_px, az_deg, el_deg, roll_deg=0., rotation_order='zyx') -> np.ndarray:
    optical = optical_ray(u, v, (f_px, f_px, cx, cy))
    ray_cam = optical[[2, 0, 1]]
    if not np.isfinite([az_deg, el_deg]).all():
        raise ValueError('invalid_gimbal_orientation')
    return ned_from_cam(az_deg, el_deg, roll_deg, rotation_order) @ ray_cam


def range_from_diameter(diameter_px: float, diameter_m: float, f_px: float) -> float:
    """Legacy small-angle boresight approximation; not an off-axis sphere model."""
    if not np.isfinite([diameter_px, diameter_m, f_px]).all() or min(diameter_px, diameter_m, f_px) <= 0:
        raise ValueError('invalid_range_geometry')
    result = diameter_m * f_px / diameter_px
    if not math.isfinite(result):
        raise ValueError('invalid_range_geometry')
    return result


def sphere_optical_position(u, v, diameter_px, diameter_m, intrinsics):
    """Invert a known sphere's projected ellipse into optical XYZ.

    ``u,v`` are the fitted ellipse center, and ``diameter_px`` is the mean
    of its two full axes (the contour detector's contract), not a YOLO box.
    The rectified pinhole model supports unequal fx/fy. A real nonspherical
    balloon and calibration errors still require measured uncertainty.

    For sphere radius R and depth Z, let b=R/sqrt(Z²-R²), and t be the
    normalized ellipse center. Its normalized ellipse shape matrix is
    Q=b²(I+t*t.T/(1+b²)). Pixel semiaxes are sqrt(eigenvalues(F*Q*F)).
    Their sum equals the measured mean full-axis diameter. This monotone
    scalar equation is bracketed and inverted; no angular correction fit.
    """
    fx, fy, cx, cy = map(float, intrinsics)
    u, v, diameter_px, diameter_m = map(float, (u, v, diameter_px, diameter_m))
    if (not np.isfinite([u, v, diameter_px, diameter_m, fx, fy, cx, cy]).all()
            or min(diameter_px, diameter_m, fx, fy) <= 0.):
        raise ValueError('invalid_sphere_geometry')
    tx, ty = (u - cx) / fx, (v - cy) / fy
    t2 = tx * tx + ty * ty
    weighted = fx * fx * tx * tx + fy * fy * ty * ty
    lower, upper = 0., diameter_px / (2. * min(fx, fy))
    if (not all(math.isfinite(value) for value in (t2, weighted, upper, fx * fx + fy * fy))
            or upper <= 0.):
        raise ValueError('invalid_sphere_geometry')
    for _ in range(52):
        b = (lower + upper) / 2.
        divisor = 1. + b * b
        # sqrt(lambda1)+sqrt(lambda2) = sqrt(trace+2sqrt(det)).
        projected = b * math.sqrt(fx * fx + fy * fy + weighted / divisor
                                  + 2. * fx * fy * math.sqrt(1. + t2 / divisor))
        if not math.isfinite(projected):
            raise ValueError('invalid_sphere_geometry')
        if projected < diameter_px:
            lower = b
        else:
            upper = b
    b = (lower + upper) / 2.
    if b <= 0.:
        raise ValueError('invalid_sphere_geometry')
    factor = math.sqrt(1. + b * b)
    radius = diameter_m / 2.
    position = np.array([tx * radius / (b * factor), ty * radius / (b * factor), radius * factor / b])
    if not np.isfinite(position).all() or not math.isfinite(math.hypot(*position)):
        raise ValueError('invalid_sphere_geometry')
    return position


def sphere_measurement_covariance(u, v, diameter_px, diameter_m, intrinsics, *,
                                  pixel_sigma_px=1., diameter_rel_sigma=.05,
                                  focal_rel_sigma=0., angle_sigma_deg=.2):
    """First-order covariance of the same sphere inverse, in optical XYZ.

    Center-u, center-v and mean-axis errors are independent with the supplied
    pixel sigma. Size/focal errors are common calibration terms; callers must
    keep them separate from frame noise so averaging cannot erase them.
    This local propagation does not certify shape, blur or occlusion errors.
    """
    return _sphere_measurement_covariance(sphere_optical_position,
        u, v, diameter_px, diameter_m, intrinsics,
        pixel_sigma_px=pixel_sigma_px, diameter_rel_sigma=diameter_rel_sigma,
        focal_rel_sigma=focal_rel_sigma, angle_sigma_deg=angle_sigma_deg)


def _sphere_measurement_covariance(inverse, u, v, diameter_px, diameter_m, intrinsics, *,
                                   pixel_sigma_px=1., diameter_rel_sigma=.05,
                                   focal_rel_sigma=0., angle_sigma_deg=.2):
    """Same propagation; the locator can reuse inverse calls within one observation."""
    uncertainties = [pixel_sigma_px, diameter_rel_sigma, focal_rel_sigma, angle_sigma_deg]
    if not np.isfinite(uncertainties).all() or min(uncertainties) < 0.:
        raise ValueError('invalid_measurement_covariance')
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            position = inverse(u, v, diameter_px, diameter_m, intrinsics)
            observation = np.array([u, v, diameter_px], float)
            covariance = np.zeros((3, 3))
            if pixel_sigma_px:
                jacobian = np.empty((3, 3))
                for axis in range(3):
                    step = min(1e-3, diameter_px * 1e-3) if axis == 2 else 1e-3
                    delta = np.zeros(3); delta[axis] = step
                    high = inverse(*(observation + delta), diameter_m, intrinsics)
                    low = inverse(*(observation - delta), diameter_m, intrinsics)
                    jacobian[:, axis] = (high - low) / (2. * step)
                covariance += pixel_sigma_px ** 2 * (jacobian @ jacobian.T)
            covariance += diameter_rel_sigma ** 2 * np.outer(position, position)
            if focal_rel_sigma:
                fx, fy, cx, cy = intrinsics
                step = 1e-5
                high = inverse(u, v, diameter_px, diameter_m, (fx * (1. + step), fy * (1. + step), cx, cy))
                low = inverse(u, v, diameter_px, diameter_m, (fx * (1. - step), fy * (1. - step), cx, cy))
                derivative = (high - low) / (2. * step)
                covariance += focal_rel_sigma ** 2 * np.outer(derivative, derivative)
            distance = math.hypot(*position)
            ray = position / distance
            covariance += (distance * math.radians(angle_sigma_deg)) ** 2 * (np.eye(3) - np.outer(ray, ray))
            covariance = (covariance + covariance.T) / 2.
            if not np.isfinite(covariance).all():
                raise ValueError('invalid_measurement_covariance')
            return covariance
    except (FloatingPointError, OverflowError, ZeroDivisionError) as error:
        raise ValueError('invalid_measurement_covariance') from error


def measurement_covariance(ray: np.ndarray, range_m: float, diameter_px: float, f_px: float,
                           pixel_sigma_px=1.0, diameter_rel_sigma=0.05, angle_sigma_deg=0.2) -> np.ndarray:
    """시선 방향(거리 오차)과 직교 방향(각도 오차)을 분리한 3x3 공분산 [m^2]."""
    ray = np.asarray(ray, float)
    values = [range_m, diameter_px, f_px, pixel_sigma_px, diameter_rel_sigma, angle_sigma_deg]
    if (ray.shape != (3,) or not np.isfinite(ray).all() or not np.isfinite(values).all()
            or np.linalg.norm(ray) <= 0 or min(range_m, diameter_px, f_px) <= 0
            or min(pixel_sigma_px, diameter_rel_sigma, angle_sigma_deg) < 0):
        raise ValueError('invalid_measurement_covariance')
    ray = ray / np.linalg.norm(ray)
    rel_r = math.hypot(pixel_sigma_px / diameter_px, diameter_rel_sigma)
    sigma_r = range_m * rel_r
    sigma_lat = range_m * math.hypot(pixel_sigma_px / f_px, math.radians(angle_sigma_deg))
    outer = np.outer(ray, ray)
    return sigma_r ** 2 * outer + sigma_lat ** 2 * (np.eye(3) - outer)


def locate_balloon(u, v, diameter_px, *, width_px, height_px, hfov_deg_at_1x, zoom,
                   az_deg, el_deg, balloon_diameter_m, offset_ned=(0.0, 0.0, 0.0),
                   intrinsics=None, roll_deg=0., rotation_order='zyx', **sigma_kw):
    """한 프레임의 검출 -> (위치 NED[3], 공분산[3x3], 거리[m]). offset_ned = 카메라 회전중심의 NED 위치."""
    if intrinsics is None:
        f = focal_px(width_px, hfov_deg_at_1x, zoom)
        intrinsics = (f, f, width_px / 2.0, height_px / 2.0)
    optical = sphere_optical_position(u, v, diameter_px, balloon_diameter_m, intrinsics)
    optical_to_ned = ned_from_cam(az_deg, el_deg, roll_deg, rotation_order)[:, [1, 2, 0]]
    offset = np.asarray(offset_ned, float)
    if (offset.shape != (3,) or not np.isfinite(offset).all()
            or not np.isfinite([az_deg, el_deg]).all()):
        raise ValueError('invalid_target_pose')
    cov = sphere_measurement_covariance(u, v, diameter_px, balloon_diameter_m, intrinsics, **sigma_kw)
    return offset + optical_to_ned @ optical, optical_to_ned @ cov @ optical_to_ned.T, float(np.linalg.norm(optical))
