"""Camera optical coordinates from a measured balloon contour and supplied K.

No ROS, camera pose, GPS or flight state is inferred here. The projected-sphere
inverse is not an accuracy or physical calibration certificate. Inputs must
describe the same rectified image and the measured silhouette of a known sphere.
"""
from dataclasses import dataclass
import math

from .balloon_detector import Detection
from .geometry import sphere_optical_position


CAMERA_OPTICAL_FRAME = 'a8_camera_optical'


@dataclass(frozen=True)
class CameraPosition:
    valid: bool
    reason: str
    optical_xyz_m: tuple = None
    range_m: float = None


def estimate_camera_position(detection, intrinsics, balloon_diameter_m, *,
                             source='detected', target_mode='red-balloon', image_size=None):
    """Return optical XYZ (right, down, forward) in metres, or an invalid reason.

    ``detection`` must be the original contour Detection, never a tracker/YOLO
    rectangle. ``intrinsics`` is (fx, fy, cx, cy) for the rectified image;
    image_size, when supplied, is (width, height). Freshness is the caller's duty.
    """
    if target_mode != 'red-balloon':
        return CameraPosition(False,'target_not_red_balloon')
    if intrinsics is None:
        return CameraPosition(False,'calibration_missing')
    if balloon_diameter_m is None:
        return CameraPosition(False,'balloon_diameter_missing')
    if source != 'detected':
        return CameraPosition(False,'tracking_only_no_measured_diameter')
    if detection is None:
        return CameraPosition(False,'no_confirmed_detection')
    if not isinstance(detection,Detection):
        return CameraPosition(False,'contour_detection_required')
    try:
        fx,fy,cx,cy = map(float,intrinsics)
        u,v,diameter = detection.cx,detection.cy,detection.diameter_px
        if not all(math.isfinite(value) for value in (u,v,diameter,fx,fy,cx,cy,balloon_diameter_m)):
            raise ValueError('nonfinite_geometry')
        if image_size is not None:
            width,height = image_size
            if (not all(math.isfinite(value) and value > 0 for value in (width,height))
                    or not 0 <= cx < width or not 0 <= cy < height
                    or min(u-diameter/2,v-diameter/2) < 0
                    or u+diameter/2 > width or v+diameter/2 > height):
                return CameraPosition(False,'observation_outside_calibrated_image')
        position = sphere_optical_position(u,v,diameter,balloon_diameter_m,(fx,fy,cx,cy))
        xyz = tuple(float(value) for value in position)
        distance = math.hypot(*xyz)
        if not math.isfinite(distance):
            raise ValueError('nonfinite_coordinate_range')
        return CameraPosition(True,'estimated_from_supplied_calibration_and_diameter',xyz,float(distance))
    except (ValueError,TypeError,OverflowError):
        return CameraPosition(False,'invalid_coordinate_geometry')
