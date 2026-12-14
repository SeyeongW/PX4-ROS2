"""Display-only apparent range for a photo with an assumed size and lens.

A photograph's displayed balloon size is arbitrary. This estimate is the
equivalent range of a real object of the assumed diameter, not the distance to
the phone or a calibrated flight observation.
"""
import math


def estimate_photo_range(bbox, image_size, diameter_m, horizontal_fov_deg):
    """Return a pinhole estimate from an unclipped ``(x, y, w, h)`` box.

    Width represents transverse balloon diameter; image_size is (width, height).
    The assumed camera has square pixels and a centered principal point.
    """
    try:
        if len(bbox) != 4 or len(image_size) != 2:
            return None
        values = (*bbox, *image_size, diameter_m, horizontal_fov_deg)
        if any(isinstance(value, (bool, str, bytes)) for value in values):
            return None
        x, y, width, height, image_width, image_height, diameter, hfov = map(float, values)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not all(math.isfinite(value) for value in
                (x, y, width, height, image_width, image_height, diameter, hfov))
            or min(width, height, image_width, image_height, diameter) <= 0
            or not 0 < hfov < 180 or x <= 0 or y <= 0
            or x + width >= image_width or y + height >= image_height):
        return None
    half_fov_tan = math.tan(math.radians(hfov) / 2)
    if half_fov_tan <= 0:
        return None
    focal_px = image_width / (2 * half_fov_tan)
    if not math.isfinite(focal_px) or focal_px <= 0:
        return None
    depth = focal_px * diameter / width
    x_offset = (x + width / 2 - (image_width - 1) / 2) / focal_px
    y_offset = (y + height / 2 - (image_height - 1) / 2) / focal_px
    distance = depth * math.hypot(1., x_offset, y_offset)
    if not math.isfinite(distance) or not math.isfinite(depth) or min(distance, depth) <= 0:
        return None
    return dict(range_m=distance, depth_m=depth, diameter_m=diameter,
                horizontal_fov_deg=hfov, diameter_px=width,
                basis='assumed_size_and_fov_photo_test')
