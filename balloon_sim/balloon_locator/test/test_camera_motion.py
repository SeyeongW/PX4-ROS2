"""Synthetic camera motion, never detector recall or calibrated world geometry."""
import json

import cv2
import numpy as np
import pytest

from balloon_locator.camera_motion import CameraMotionEstimator


def texture(width=960, height=540):
    rng = np.random.default_rng(27)
    gray = rng.integers(0, 256, (height, width), dtype=np.uint8)
    return cv2.cvtColor(cv2.GaussianBlur(gray, (5, 5), .8), cv2.COLOR_GRAY2BGR)


def warped(image, matrix):
    return cv2.warpAffine(image, np.asarray(matrix, np.float64),
                          (image.shape[1], image.shape[0]), borderMode=cv2.BORDER_REFLECT)


def displacement_error(actual, expected, shape):
    height, width = shape[:2]
    points = np.array([[.2*width, .2*height, 1], [.8*width, .2*height, 1],
                       [.2*width, .8*height, 1], [.8*width, .8*height, 1]])
    return np.max(np.linalg.norm(points @ (actual-expected).T, axis=1))


@pytest.mark.parametrize('size,shift', [((960, 540), (24., -12.)), ((641, 361), (-16., 8.))])
def test_motion_translation_returns_original_coordinates(size, shift):
    estimator = CameraMotionEstimator()
    image = texture(*size)
    expected = np.array([[1., 0., shift[0]], [0., 1., shift[1]]])
    assert estimator.estimate(image, 1.) is None
    assert not estimator.details['valid']
    actual = estimator.estimate(warped(image, expected), 1.1)
    assert actual is not None and actual.shape == (2, 3)
    assert displacement_error(actual, expected, image.shape) < 1.3
    assert estimator.details['valid'] and estimator.details['inliers'] >= 12
    assert estimator.details['matches'] >= estimator.details['inliers']
    assert estimator.details['residual_px'] >= 0 and estimator.details['processing_ms'] >= 0
    json.dumps(estimator.details, allow_nan=False)


def test_motion_rotation_and_small_scale_use_background_geometry():
    estimator = CameraMotionEstimator()
    image = texture()
    expected = cv2.getRotationMatrix2D((480., 270.), 4., 1.025)
    estimator.estimate(image, 1.)
    actual = estimator.estimate(warped(image, expected), 1.1)
    assert actual is not None
    assert displacement_error(actual, expected, image.shape) < 1.5


def test_still_textured_view_is_verified_identity_not_an_empty_fallback():
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    actual = estimator.estimate(image.copy(), 1.1)
    np.testing.assert_allclose(actual, [[1., 0., 0.], [0., 1., 0.]], atol=.01)
    assert estimator.details['valid'] and estimator.details['inliers'] >= 12


def test_moving_target_exclusion_leaves_background_motion(monkeypatch):
    image = texture(640, 360)
    bbox = (230., 130., 180., 90.)
    target = texture(180, 90)
    first = image.copy()
    first[130:220, 230:410] = target
    expected = np.array([[1., 0., 12.], [0., 1., -6.]])
    second = warped(image, expected)
    second[150:240, 260:440] = target
    select = cv2.goodFeaturesToTrack
    masks = []

    def inspect_mask(*args, **kwargs):
        masks.append(kwargs['mask'].copy())
        return select(*args, **kwargs)

    monkeypatch.setattr(cv2, 'goodFeaturesToTrack', inspect_mask)
    estimator = CameraMotionEstimator()
    estimator.estimate(first, 1.)
    actual = estimator.estimate(second, 1.1, exclude_bbox=bbox)
    assert actual is not None and displacement_error(actual, expected, first.shape) < 1.5
    assert masks and not masks[0][98:165, 173:307].any()
    assert masks[0].max() == 255


def test_blank_or_small_local_texture_cannot_claim_camera_motion():
    estimator = CameraMotionEstimator()
    blank = np.zeros((360, 640, 3), np.uint8)
    estimator.estimate(blank, 1.)
    assert estimator.estimate(blank, 1.1) is None
    assert not estimator.details['valid']
    estimator.reset()
    local = blank.copy()
    local[135:225, 260:380] = texture(120, 90)
    estimator.estimate(local, 2.)
    assert estimator.estimate(local.copy(), 2.1) is None
    assert not estimator.details['valid']


@pytest.mark.parametrize('next_stamp', [1., .9, 1.501])
def test_timestamp_discontinuity_rebases_without_returning_a_transform(next_stamp):
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    assert estimator.estimate(image, next_stamp) is None
    assert not estimator.details['valid']
    assert estimator.estimate(image, next_stamp+.1) is not None


def test_explicit_reset_and_shape_change_require_a_new_frame_pair():
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    assert estimator.estimate(image, 1.1) is not None
    estimator.reset()  # Caller uses this at zoom/source-generation changes.
    assert not estimator.details['valid']
    assert estimator.estimate(image, 1.2) is None
    smaller = texture(640, 360)
    assert estimator.estimate(smaller, 1.3) is None
    assert estimator.estimate(smaller, 1.4) is not None


@pytest.mark.parametrize('bad_image,bad_stamp', [(None, 1.), (np.zeros((8, 8)), 1.),
    (np.zeros((8, 8, 3), dtype=np.float32), 1.), (texture(40, 40), float('nan')),
    (texture(40, 40), True), (texture(40, 40), 10**1000)])
def test_invalid_input_never_claims_valid_motion(bad_image, bad_stamp):
    estimator = CameraMotionEstimator()
    assert estimator.estimate(bad_image, bad_stamp) is None
    assert not estimator.details['valid']
    json.dumps(estimator.details, allow_nan=False)


@pytest.mark.parametrize('bbox', [(0, 0, 0, 20), (0, float('nan'), 20, 20),
                                  (0, 0, True, 20), (0, 0, 20), '0,0,20,20',
                                  (np.complex128(1+1j), 0, 20, 20), (10**1000, 0, 20, 20)])
def test_invalid_exclusion_cannot_silently_disable_target_mask(bbox):
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    assert estimator.estimate(image, 1.1, exclude_bbox=bbox) is None
    assert not estimator.details['valid']


@pytest.mark.parametrize('matrix', [
    np.array([[1.2, 0., 0.], [0., 1.2, 0.]]),
    cv2.getRotationMatrix2D((240., 135.), 18., 1.),
    np.array([[1., 0., 160.], [0., 1., 0.]]),
    np.array([[1., 0., float('nan')], [0., 1., 0.]]),
])
def test_unreasonable_ransac_result_is_rejected(monkeypatch, matrix):
    def invalid_transform(source, target, **kwargs):
        return matrix, np.ones((len(source), 1), np.uint8)
    monkeypatch.setattr(cv2, 'estimateAffinePartial2D', invalid_transform)
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    assert estimator.estimate(image, 1.1) is None
    assert not estimator.details['valid']


@pytest.mark.parametrize('case', ['few_inliers', 'large_residual', 'opencv_error'])
def test_failed_fit_has_json_safe_diagnostics_and_no_verified_transform(monkeypatch, case):
    def fit(source, target, **kwargs):
        if case == 'opencv_error':
            raise cv2.error('test optical-flow fit failure')
        matrix = np.array([[1., 0., 4. if case == 'large_residual' else 0.], [0., 1., 0.]])
        inliers = np.ones((len(source), 1), np.uint8)
        if case == 'few_inliers':
            inliers[len(inliers)//2:] = 0
        return matrix, inliers
    monkeypatch.setattr(cv2, 'estimateAffinePartial2D', fit)
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    assert estimator.estimate(image, 1.1) is None
    assert not estimator.details['valid']
    json.dumps(estimator.details, allow_nan=False)


def test_feature_extraction_is_bounded_and_huge_outside_exclusion_is_clipped(monkeypatch):
    select = cv2.goodFeaturesToTrack
    def bounded(source, **kwargs):
        assert source.shape[1] <= 480 and kwargs['maxCorners'] == 120
        return select(source, **kwargs)
    monkeypatch.setattr(cv2, 'goodFeaturesToTrack', bounded)
    estimator = CameraMotionEstimator()
    image = texture()
    estimator.estimate(image, 1.)
    assert estimator.estimate(image, 1.1, exclude_bbox=(1e308, 1e308, 1e308, 1e308)) is not None
