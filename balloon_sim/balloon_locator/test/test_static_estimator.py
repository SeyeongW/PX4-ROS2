import numpy as np
import pytest

from balloon_locator.static_estimator import StaticTargetEstimator


def _feed(est, truth, n, rng, sigma=1.0):
    cov = np.eye(3) * sigma ** 2
    for _ in range(n):
        est.update(truth + rng.normal(0, sigma, 3), cov)


def test_converges_and_sigma_shrinks():
    rng = np.random.default_rng(0)
    truth = np.array([50.0, -20.0, -10.0])
    est = StaticTargetEstimator()
    _feed(est, truth, 10, rng)
    s10 = est.sigma
    _feed(est, truth, 190, rng)
    assert np.linalg.norm(est.mean - truth) < 0.5
    assert est.sigma < s10 / 3


def test_outlier_rejected():
    rng = np.random.default_rng(1)
    truth = np.array([10.0, 10.0, -5.0])
    est = StaticTargetEstimator()
    _feed(est, truth, 20, rng, sigma=0.5)
    before = est.mean.copy()
    assert est.update(truth + [30, 0, 0], np.eye(3) * 0.25) is False
    assert np.allclose(est.mean, before) and est.rejects == 1


def test_resets_when_target_really_moved():
    rng = np.random.default_rng(2)
    est = StaticTargetEstimator(reset_after_rejects=10)
    _feed(est, np.array([10.0, 0, 0]), 20, rng, sigma=0.3)
    moved = np.array([40.0, 0, 0])
    _feed(est, moved, 40, rng, sigma=0.3)
    assert np.linalg.norm(est.mean - moved) < 1.0


def test_rejects_nan():
    est = StaticTargetEstimator()
    assert est.update([np.nan, 0, 0], np.eye(3)) is False and est.n == 0


def test_common_bias_covariance_does_not_average_away():
    est = StaticTargetEstimator()
    systematic = np.diag([4., .04, .04])
    for _ in range(500):
        assert est.update([42., 0., 0.], np.eye(3)*.01,
                          systematic_covariance=systematic)
    assert est.sigma >= 2.
    np.testing.assert_allclose(est.mean, [42., 0., 0.])


def test_bad_covariance_is_rejected_without_corrupting_state():
    est = StaticTargetEstimator()
    for covariance in (np.zeros((3,3)), np.diag([-1.,1.,1.]),
                       np.array([[1.,2.,0.],[0.,1.,0.],[0.,0.,1.]])):
        assert not est.update([1.,2.,3.], covariance)
    assert est.n == 0
    assert not est.update([1.,2.,3.], np.eye(3), systematic_covariance=np.diag([-1.,0.,0.]))


@pytest.mark.parametrize('covariance', [np.eye(3)*.01, np.diag([.04, .0001, .0001])])
def test_timestamped_updates_preserve_full_covariance_and_common_error_floor(covariance):
    est = StaticTargetEstimator(forget=.88, min_gate_samples=8)
    common = np.diag([.16, .0025, .0025])
    for n in range(1, 301):
        assert est.update([8., 0., 0.], covariance, systematic_covariance=common, stamp=n/15.)
        np.testing.assert_allclose(est._P, est._P.T, atol=1e-12)
        assert np.linalg.eigvalsh(est._P).min() >= -1e-12
        assert np.linalg.eigvalsh(est.cov-common).min() >= -1e-12
    np.testing.assert_allclose(est.mean, [8., 0., 0.], atol=1e-9)
    assert est.sigma >= .4


@pytest.mark.parametrize('stamp', [1., .9, -1., float('nan'), float('inf')])
def test_duplicate_or_invalid_measurement_time_does_not_change_estimator(stamp):
    est = StaticTargetEstimator()
    assert est.update([8., 0., 0.], np.eye(3)*.01, stamp=1.)
    before = (est._x.copy(), est._P.copy(), est.n, est._last_stamp)
    assert not est.update([8.01, 0., 0.], np.eye(3)*.01, stamp=stamp)
    np.testing.assert_array_equal(est._x, before[0])
    np.testing.assert_array_equal(est._P, before[1])
    assert (est.n, est._last_stamp) == before[2:]


def _moving_target_estimator():
    est = StaticTargetEstimator()
    covariance = np.eye(3)*.0001
    for index in range(100):
        stamp = index*.1
        assert est.update([8., .1*stamp, 0.], covariance, stamp=stamp)
    return est, covariance


def test_moving_target_is_reacquired_after_measurement_gap():
    est, covariance = _moving_target_estimator()
    stamp = est._last_stamp+.7
    position = np.array([8., .1*stamp, 0.])

    assert est.update(position, covariance, stamp=stamp)
    assert est.rejects == 0 and est.n == 101
    np.testing.assert_allclose(est.mean, position, atol=.01)
    assert est._last_stamp == stamp


def test_gap_outlier_preserves_state_and_next_valid_measurement_is_accepted():
    est, covariance = _moving_target_estimator()
    before = (est._x.copy(), est._P.copy(), est.n, est._last_stamp)
    stamp = est._last_stamp+.7

    assert not est.update([8., 30., 0.], covariance, stamp=stamp)
    np.testing.assert_array_equal(est._x, before[0])
    np.testing.assert_array_equal(est._P, before[1])
    assert (est.n, est._last_stamp) == before[2:]
    assert est.rejects == 1 and est._consec_rejects == 1

    stamp += .1
    position = np.array([8., .1*stamp, 0.])
    assert est.update(position, covariance, stamp=stamp)
    np.testing.assert_allclose(est.mean, position, atol=.01)
    assert est.rejects == 1 and est._consec_rejects == 0


def _spherical_estimator(**options):
    est = StaticTargetEstimator(**options)
    for index in range(1, 8):
        assert est.update_spherical([0., 0., 0.], [1., 0., 0.], 30., 1000., .3,
                                    stamp=index*.1)
    return est


def test_spherical_gap_outliers_preserve_state_and_next_valid_update():
    est, baseline = _spherical_estimator(), _spherical_estimator()
    before = (est._x.copy(), est._P.copy(), est._systematic.copy(), est.n, est._last_stamp)
    # Invalid observations return before prediction; gated observations must
    # also leave the last accepted time and state together.
    for ray, diameter, stamp in (([1., 0., 0.], 30., .5),
                                ([0., 0., 0.], 30., .8),
                                ([1., 0., 0.], 0., .8),
                                ([0., 1., 0.], 30., .9),
                                ([0., 1., 0.], 30., 1.)):
        assert not est.update_spherical([0., 0., 0.], ray, diameter, 1000., .3, stamp=stamp)
        np.testing.assert_array_equal(est._x, before[0])
        np.testing.assert_array_equal(est._P, before[1])
        np.testing.assert_array_equal(est._systematic, before[2])
        assert (est.n, est._last_stamp) == before[3:]
    assert est.rejects == est._consec_rejects == 2

    for candidate in (est, baseline):
        assert candidate.update_spherical([0., 0., 0.], [1., 0., 0.], 30., 1000., .3, stamp=1.1)
    np.testing.assert_array_equal(est._x, baseline._x)
    np.testing.assert_array_equal(est._P, baseline._P)
    assert est._last_stamp == 1.1 and est.n == baseline.n == 8
    assert est.rejects == 2 and est._consec_rejects == 0


def test_spherical_rejection_limit_still_resets_for_reacquisition():
    est = _spherical_estimator(reset_after_rejects=2)
    for stamp in (.9, 1.):
        assert not est.update_spherical([0., 0., 0.], [0., 1., 0.], 30., 1000., .3, stamp=stamp)
    assert est.n == 0 and est._last_stamp is None
    assert est.rejects == est._consec_rejects == 0
    assert est.update_spherical([0., 0., 0.], [0., 1., 0.], 30., 1000., .3, stamp=1.1)
    np.testing.assert_allclose(est.mean, [0., 10., 0.])
