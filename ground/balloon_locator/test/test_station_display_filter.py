"""Pure display interpolation; no ROS, devices, transport, or flight commands."""
import math

import pytest

from balloon_locator.station_display_filter import LinearDisplayValue


def test_first_observation_is_immediate_and_unobserved_value_is_not_zero():
    f = LinearDisplayValue()
    assert f.sample(10.) == dict(value=None, age_sec=None, state='unavailable')
    assert f.observe(25., 10., now=10.)
    assert f.sample(10.) == dict(value=25., age_sec=0., state='held')
    f.reset()
    assert f.sample(11.)['value'] is None


def test_scalar_interpolation_is_linear_and_dropout_never_extrapolates():
    f = LinearDisplayValue()
    f.observe(-10., 10., now=10.)
    f.observe(10., 10.1, now=10.1)
    for now, expected in [(10.1, -10.), (10.2, -5.), (10.3, 0.), (10.4, 5.)]:
        result = f.sample(now)
        assert result['value'] == pytest.approx(expected)
        assert result['state'] == 'interpolating'
        assert result['age_sec'] == pytest.approx(now-10.1)
    for now in (10.6, 11., 40.):
        result = f.sample(now)
        assert result['value'] == 10.
        assert result['state'] == 'held'


def test_new_target_starts_from_current_display_without_jumping():
    f = LinearDisplayValue()
    f.observe(0., 10., now=10.)
    f.observe(10., 10.1, now=10.1)
    before = f.sample(10.3)['value']
    assert before == pytest.approx(5.)
    f.observe(-20., 10.3, now=10.3)
    assert f.sample(10.3)['value'] == before
    assert f.sample(10.5)['value'] == pytest.approx(-7.5)
    assert f.sample(10.8)['value'] == -20.


def test_angle_wrap_takes_short_arc_and_stops_at_measured_target():
    f = LinearDisplayValue(angular=True)
    f.observe(179., 10., now=10.)
    f.observe(-179., 10.1, now=10.1)
    assert f.sample(10.2)['value'] == pytest.approx(179.5)
    assert abs(f.sample(10.3)['value']) == pytest.approx(180.)
    assert f.sample(10.4)['value'] == pytest.approx(-179.5)
    assert f.sample(11.)['value'] == -179.


def test_duplicate_jump_and_out_of_order_samples_leave_target_unchanged():
    f = LinearDisplayValue()
    f.observe(5., 10., now=10.)
    f.observe(10., 10.1, now=10.1)
    assert not f.observe(-100., 10.1, now=10.2)
    assert not f.observe(-100., 10., now=10.2)
    assert f.sample(10.3)['value'] == pytest.approx(7.5)
    assert f.sample(11.)['value'] == 10.


@pytest.mark.parametrize('source_stamp', [15., 10.2])
def test_long_source_or_delivery_gap_does_not_animate_a_fake_continuation(source_stamp):
    f = LinearDisplayValue()
    f.observe(5., 10., now=10.)
    f.observe(10., 10.1, now=10.1)
    assert f.observe(-60., source_stamp, now=15.)
    assert f.sample(15.) == dict(value=-60., age_sec=15.-source_stamp, state='held')


def test_clock_rollback_clears_display_until_a_new_valid_observation():
    f = LinearDisplayValue()
    f.observe(5., 10., now=10.)
    f.sample(11.5)
    assert f.sample(11.4)['state'] == 'unavailable'
    assert f.sample(12.)['value'] is None
    assert f.observe(30., 12., now=12.)
    assert not f.observe(40., 11., now=11.)
    assert f.sample(13.)['state'] == 'unavailable'


def test_invalid_values_and_timestamps_do_not_make_measurements():
    f = LinearDisplayValue(angular=True)
    for value, stamp, now in [(math.nan, 10., 10.), (math.inf, 10., 10.),
                              (181., 10., 10.), (True, 10., 10.),
                              (0., math.inf, 10.), (0., 11., 10.), (0., -1., 10.)]:
        assert not f.observe(value, stamp, now=now)
        assert f.sample(10.)['value'] is None
    assert f.sample(math.nan)['state'] == 'unavailable'


def test_finite_large_scalars_do_not_overflow_the_interpolation():
    f = LinearDisplayValue()
    f.observe(-1e308, 10., now=10.)
    f.observe(1e308, 10.1, now=10.1)
    for now in (10.1, 10.2, 10.3, 10.4, 10.6):
        assert math.isfinite(f.sample(now)['value'])


@pytest.mark.parametrize('options', [dict(duration=0),dict(duration=-1),
                                    dict(duration=math.inf),dict(duration=True),dict(angular=1)])
def test_invalid_configuration_is_rejected(options):
    with pytest.raises(ValueError):
        LinearDisplayValue(**options)



def test_status_windows_count_one_actual_receive_and_expire_empty_windows():
    from balloon_locator.station_display_filter import StatusWindow
    window = StatusWindow()
    missing = {'fc': dict(state='unknown', text='수신 대기')}
    received = {'fc': dict(state='ok', text='정상')}
    assert window.update(missing, now=10.)['fc']['state'] == 'unknown'
    assert window.update(received, now=19.9, observation_ids={'fc': [0, 19.9]})['fc']['state'] == 'unknown'
    assert window.update(received, now=20.1, observation_ids={'fc': [0, 19.9]})['fc']['state'] == 'ok'
    # Repainting AND new JSON packets containing that same FC sample are not new RX.
    assert window.update(received, now=20.5, observation_ids={'fc': [0, 19.9]})['fc']['state'] == 'ok'
    assert window.update(missing, now=29.9)['fc']['state'] == 'ok'
    assert window.update(missing, now=30.)['fc']['state'] == 'unknown'
    window.update(received, now=30.1, observation_ids={'fc': [0, 30.1]})
    assert window.update(missing, now=40.)['fc']['state'] == 'ok'


def test_status_fault_and_explicit_revocation_win_without_changing_inputs():
    from balloon_locator.station_display_filter import StatusWindow
    window = StatusWindow()
    good = {'fc': dict(state='ok', text='정상')}
    fault = {'fc': dict(state='fault', text='오류')}
    missing = {'fc': dict(state='unknown', text='미확인')}
    window.update(good, now=10., observation_ids={'fc': 1})
    assert window.update(fault, now=11., observation_ids={'fc': 1})['fc']['state'] == 'fault'
    window.update(good, now=12., observation_ids={'fc': 2})
    assert window.update(missing, now=20.)['fc']['state'] == 'fault'
    window.update(good, now=21., observation_ids={'fc': 3})
    assert window.update(missing, now=30.)['fc']['state'] == 'ok'
    assert window.update(missing, now=31., invalidate=['fc'], observation_ids={'fc': 3})['fc']['state'] == 'unknown'
    assert good == {'fc': dict(state='ok', text='정상')}


@pytest.mark.parametrize('now', [9., 40., math.nan])
def test_status_clock_rollback_pause_and_invalid_clock_cannot_revive_receipts(now):
    from balloon_locator.station_display_filter import StatusWindow
    window = StatusWindow()
    good = {'fc': dict(state='ok', text='정상')}
    window.update(good, now=10., observation_ids={'fc': 1})
    assert window.update(good, now=now, observation_ids={'fc': 1})['fc']['state'] == 'unknown'


def test_kalman_predicts_only_within_horizon_then_holds():
    from balloon_locator.station_display_filter import KalmanDisplayValue, PREDICTION_HORIZON_SEC
    f = KalmanDisplayValue(accel_sigma=5., meas_sigma=.2, max_rate=40.)
    assert f.sample(0.)['state'] == 'unavailable'
    for i in range(8):  # 2 m/s ramp sampled at 2 Hz
        assert f.observe(i, i*.5, now=i*.5+.05)
    last = 3.5
    assert f.sample(last+.3)['state'] == 'tracking'
    predicted = f.sample(last+1.)
    assert predicted['state'] == 'predicted' and predicted['value'] == pytest.approx(9., abs=.2)
    before_end = f.sample(last+PREDICTION_HORIZON_SEC-1e-6)
    endpoint = f.sample(last+PREDICTION_HORIZON_SEC)
    assert endpoint['state'] == 'predicted' and endpoint['value'] == pytest.approx(10., abs=.2)
    assert endpoint['value'] == pytest.approx(before_end['value'], abs=1e-5)
    held = f.sample(last+PREDICTION_HORIZON_SEC+.1)
    assert held['state'] == 'held' and held['value'] == endpoint['value']
    later = f.sample(last+10.)
    assert later['value'] == held['value']  # no further extrapolation
    assert later['age_sec'] == 10.  # Holding never renews the source observation.


@pytest.mark.parametrize('gap', [2., 4.])
def test_kalman_new_observation_after_hold_uses_only_original_measurements(gap):
    from balloon_locator.station_display_filter import KalmanDisplayValue
    displayed, unpainted = (KalmanDisplayValue() for _ in range(2))
    for f in (displayed, unpainted):
        for index in range(8):
            assert f.observe(index, index*.5, now=index*.5)
    last = 3.5
    endpoint = displayed.sample(last+1.5)
    assert displayed.sample(last+1.6)['value'] == endpoint['value']
    assert displayed.sample(last+1.9)['state'] == 'held'
    for f in (displayed, unpainted):
        assert f.observe(-12., last+gap, now=last+gap)
    resumed = displayed.sample(last+gap)
    assert resumed == unpainted.sample(last+gap)
    assert resumed['state'] == 'tracking' and resumed['age_sec'] == 0.
    if gap > 3.:
        assert resumed['value'] == -12.  # Existing long-gap reset remains immediate.


def test_kalman_delivery_gap_resets_even_if_repaint_and_replay_continue():
    from balloon_locator.station_display_filter import KalmanDisplayValue
    f = KalmanDisplayValue()
    assert f.observe(20., 10., now=10.)
    assert not f.observe(999., 10., now=12.)
    assert not f.observe(999., 9., now=12.5)
    assert f.sample(13.)['state'] == 'held'
    # Only 2 s between source stamps, but 3.5 s between accepted deliveries.
    assert f.observe(0., 12., now=13.5)
    assert f.sample(13.5) == dict(value=0., age_sec=1.5, state='predicted')


def test_kalman_angles_wrap_and_duplicates_are_ignored():
    from balloon_locator.station_display_filter import KalmanDisplayValue
    f = KalmanDisplayValue(angular=True)
    assert f.observe(170., 0., now=0.) and f.observe(-170., .5, now=.5)
    assert not f.observe(-170., .5, now=.6)  # same source stamp
    value = f.sample(.6)['value']
    assert -180. <= value <= 180. and (value < -160. or value > 170.)
    with pytest.raises(ValueError):
        KalmanDisplayValue(meas_sigma=0.)
