"""Independent sphere projections exercise the wide-angle coordinate model."""
import math
from functools import lru_cache

import numpy as np
import pytest

from balloon_locator.balloon_detector import detect_balloons, parse_hsv_ranges
from balloon_locator.geometry import sphere_optical_position, sphere_measurement_covariance
from balloon_locator.geometry import _sphere_measurement_covariance


def project_sphere(center, diameter_m, intrinsics):
    """Project the ray/sphere tangent conic, without calling the inverse model."""
    center = np.asarray(center, float)
    fx, fy, cx, cy = intrinsics
    tangent = np.outer(center, center) - (center @ center - (diameter_m / 2.) ** 2) * np.eye(3)
    linear = tangent[:2, :2]
    ellipse_center = -np.linalg.solve(linear, tangent[:2, 2])
    constant = tangent[2, 2] + tangent[:2, 2] @ ellipse_center
    shape = -constant * np.linalg.inv(linear)
    pixel_shape = np.diag([fx, fy]) @ shape @ np.diag([fx, fy])
    diameter = np.sqrt(np.linalg.eigvalsh(pixel_shape)).sum()
    return fx * ellipse_center[0] + cx, fy * ellipse_center[1] + cy, diameter


@pytest.mark.parametrize('center', [(0., 0., 3.), (4., 2., 7.), (-5., -3., 8.), (.4, .3, .5)])
@pytest.mark.parametrize('intrinsics', [(749., 749., 639.5, 359.5), (800., 600., 611., 347.)])
def test_exact_sphere_inverse_handles_offaxis_anisofocal_and_near_targets(center, intrinsics):
    observation = project_sphere(center, .3, intrinsics)
    np.testing.assert_allclose(sphere_optical_position(*observation, .3, intrinsics), center, atol=1e-10)


@pytest.mark.parametrize('angle', [0., 20., 25., 30., 34., 35.])
def test_rasterized_sphere_does_not_become_metres_closer_at_image_edge(angle):
    width, height = 1280, 720
    focal = width / (2. * math.tan(math.radians(40.5)))
    intrinsics = focal, focal, (width - 1.) / 2., (height - 1.) / 2.
    center = 7.95 * np.array([math.sin(math.radians(angle)), 0., math.cos(math.radians(angle))])
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack([(u - intrinsics[2]) / focal, (v - intrinsics[3]) / focal, np.ones_like(u)], axis=-1)
    projection = np.einsum('ijk,k->ij', rays, center)
    hit = projection ** 2 - (rays * rays).sum(axis=-1) * (center @ center - .15 ** 2) >= 0.
    image = np.zeros((height, width, 3), np.uint8)
    image[hit] = (0, 0, 255)
    ranges = parse_hsv_ranges([0, 120, 70, 10, 255, 255, 170, 120, 70, 180, 255, 255])
    detections = detect_balloons(image, ranges, scale=1.)
    assert len(detections) == 1
    measured = detections[0]
    estimate = sphere_optical_position(measured.cx, measured.cy, measured.diameter_px, .3, intrinsics)
    assert np.linalg.norm(estimate - center) < .09


def test_projection_covariance_matches_small_noise_and_preserves_common_size_error():
    k = 750., 700., 639.5, 359.5
    center = np.array([4., 2., 7.])
    observation = np.asarray(project_sphere(center, .3, k))
    covariance = sphere_measurement_covariance(*observation, .3, k,
        pixel_sigma_px=.05, diameter_rel_sigma=0., angle_sigma_deg=0.)
    rng = np.random.default_rng(45)
    positions = np.array([sphere_optical_position(*(observation + error), .3, k)
                         for error in rng.normal(0., .05, (3000, 3))])
    np.testing.assert_allclose(np.diag(np.cov(positions.T)), np.diag(covariance), rtol=.08)
    systematic = sphere_measurement_covariance(*observation, .3, k,
        pixel_sigma_px=0., diameter_rel_sigma=.05, angle_sigma_deg=0.)
    np.testing.assert_allclose(systematic, np.outer(center, center) * .05 ** 2, atol=1e-12)
    assert np.linalg.eigvalsh(covariance).min() > 0.


@pytest.mark.parametrize('diameter', [0., -1., float('nan')])
def test_invalid_sphere_observation_is_rejected(diameter):
    with pytest.raises(ValueError):
        sphere_optical_position(640., 360., diameter, .3, (750., 750., 640., 360.))


@pytest.mark.parametrize('focal,diameter,size', [
    (1e308, 30., .3), (750., 5e-324, .3), (750., 30., 1e308)])
def test_extreme_finite_geometry_fails_closed_without_numeric_warnings(focal, diameter, size):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(ValueError):
            sphere_optical_position(640., 360., diameter, size, (focal, focal, 640., 360.))


def test_extreme_covariance_fails_closed_instead_of_returning_infinity():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(ValueError):
            sphere_measurement_covariance(640., 360., 30., 1e306, (750., 750., 640., 360.))


@pytest.mark.parametrize('center', [(0., 0., 50.), (4., 2., 7.), (-5., -3., 8.), (.4, .3, .5)])
@pytest.mark.parametrize('intrinsics', [(749., 749., 639.5, 359.5), (800., 600., 611., 347.)])
def test_cached_inverse_preserves_separate_covariances_and_zero_uncertainty(center, intrinsics):
    observation = project_sphere(center, .3, intrinsics)
    inverse = lru_cache(maxsize=9)(sphere_optical_position)
    np.testing.assert_allclose(inverse(*observation, .3, intrinsics), center, atol=1e-10)
    models = [dict(pixel_sigma_px=1., diameter_rel_sigma=0., angle_sigma_deg=0.),
              dict(pixel_sigma_px=.25, diameter_rel_sigma=.05, focal_rel_sigma=.01, angle_sigma_deg=.2),
              dict(pixel_sigma_px=0., diameter_rel_sigma=0., focal_rel_sigma=0., angle_sigma_deg=0.)]
    for model in models:
        expected = sphere_measurement_covariance(*observation, .3, intrinsics, **model)
        actual = _sphere_measurement_covariance(inverse, *observation, .3, intrinsics, **model)
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual, np.zeros((3, 3)))
    assert inverse.cache_info().misses == 9


@pytest.mark.parametrize('observation,size,intrinsics', [
    ((640., 360., 0.), .3, (750., 750., 640., 360.)),
    ((640., 360., float('nan')), .3, (750., 750., 640., 360.)),
    ((float('inf'), 360., 30.), .3, (750., 750., 640., 360.)),
    ((640., 360., 30.), 0., (750., 750., 640., 360.)),
    ((640., 360., 30.), .3, (-750., 750., 640., 360.)),
    ((640., 360., 30.), 1e306, (750., 750., 640., 360.)),
])
def test_cached_inverse_keeps_invalid_geometry_rejection(observation, size, intrinsics):
    inverse = lru_cache(maxsize=9)(sphere_optical_position)
    with pytest.raises(ValueError) as expected:
        sphere_measurement_covariance(*observation, size, intrinsics)
    with pytest.raises(ValueError, match=str(expected.value)):
        _sphere_measurement_covariance(inverse, *observation, size, intrinsics)


@pytest.mark.parametrize('name', ['pixel_sigma_px', 'diameter_rel_sigma', 'focal_rel_sigma', 'angle_sigma_deg'])
@pytest.mark.parametrize('sigma', [-1., float('nan'), float('inf')])
def test_cached_inverse_still_rejects_invalid_uncertainty_before_geometry(name, sigma):
    inverse = lru_cache(maxsize=9)(sphere_optical_position)
    with pytest.raises(ValueError, match='invalid_measurement_covariance'):
        _sphere_measurement_covariance(inverse, 640., 360., 30., .3,
            (750., 750., 640., 360.), **{name: sigma})
    assert inverse.cache_info().misses == 0
