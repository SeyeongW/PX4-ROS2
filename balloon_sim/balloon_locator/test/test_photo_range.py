"""Apparent photo range is an assumption-based display value, not calibration."""
import math

import pytest

from balloon_locator.photo_range import estimate_photo_range


def test_pinhole_photo_range_uses_width_and_preserves_assumptions():
    result = estimate_photo_range((449.5, 199.5, 100, 100), (1000, 500), .30, 90)
    assert result['depth_m'] == pytest.approx(1.5)
    assert result['range_m'] == pytest.approx(1.5)
    assert result['diameter_m'] == .30
    assert result['horizontal_fov_deg'] == 90
    assert result['diameter_px'] == 100
    assert result['basis'] == 'assumed_size_and_fov_photo_test'
    tall = estimate_photo_range((449.5, 149.5, 100, 200), (1000, 500), .30, 90)
    assert tall['range_m'] == pytest.approx(result['range_m'])
    offset = estimate_photo_range((549.5, 199.5, 100, 100), (1000, 500), .30, 90)
    assert offset['depth_m'] == pytest.approx(1.5)
    assert offset['range_m'] == pytest.approx(1.5 * math.hypot(1, .2))


@pytest.mark.parametrize('bbox,image_size,diameter,hfov', [
    ((0, 10, 10, 20), (100, 100), .3, 60),
    ((10, 0, 10, 20), (100, 100), .3, 60),
    ((90, 10, 10, 20), (100, 100), .3, 60),
    ((10, 80, 10, 20), (100, 100), .3, 60),
    ((10, 10, 0, 20), (100, 100), .3, 60),
    ((10, 10, 10, -20), (100, 100), .3, 60),
    ((10, 10, 10, 20), (100, 100), 0, 60),
    ((10, 10, 10, 20), (100, 100), .3, 0),
    ((10, 10, 10, 20), (100, 100), .3, 180),
    ((10, 10, 10, 20), (100, 100), .3, 1e-323),
    ((10, 10, 10, 20), (100, 100), .3, float('nan')),
    ((10, float('inf'), 10, 20), (100, 100), .3, 60),
    ((10, 10, 10, 20), (100, float('nan')), .3, 60),
    ((10, 10, 10, 20), (100, 100), True, 60),
    ((10, 10, 10, 20), (100, 100), '.3', 60),
    ((10, 10, 10), (100, 100), .3, 60),
    (None, (100, 100), .3, 60),
    ((10, 10, 10, 20), None, .3, 60),
])
def test_invalid_or_clipped_photo_range_is_not_displayed(bbox, image_size, diameter, hfov):
    assert estimate_photo_range(bbox, image_size, diameter, hfov) is None
