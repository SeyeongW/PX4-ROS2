"""표시 필터 모델을 독립 계산 결과와 실제 시계열에 대조한다."""
import cmath
import math

import pytest

from balloon_locator.display_response import display_response
from balloon_locator.station_display_filter import KalmanDisplayValue, POSITION_FILTER, VELOCITY_FILTER


@pytest.mark.parametrize('tuning', [POSITION_FILTER, VELOCITY_FILTER])
def test_display_only_margins_over_reference_sample_rates(tuning):
    for rate in range(5, 31):
        model = display_response(tuning, rate)
        assert 30 <= model['margin_deg'] <= 60, rate
        assert model['gain_margin_db'] >= 6, rate
        assert model['bibo_stable'], rate


# 이전 설정의 python-control 0.10.2 및 리카티 방정식 독립 검산값도 보존한다.
REF_POSITION = (4., .3, 40.)
REF_VELOCITY = (8., .3, 40.)


# 교차주파수[Hz]와 위상여유[도]. 현 설정은 표시 필터의 계단 응답에서 역산했다.
@pytest.mark.parametrize('tuning, rate, crossover, margin', [
    (REF_POSITION, 5, .7131498384, 41.7361878),
    (REF_VELOCITY, 5, .9234307032, 35.4685588),
    (REF_POSITION, 10, .7986311313, 51.7379989),
    (REF_VELOCITY, 10, 1.0766327793, 47.2147899),
    (REF_POSITION, 20, .8479794385, 58.0621743),
    (REF_VELOCITY, 20, 1.1694423042, 55.3171176),
    (REF_POSITION, 30, .8656213560, 60.4122710),
    (REF_VELOCITY, 30, 1.2034402389, 58.4561533),
    (POSITION_FILTER, 5, .7651834747, 40.1520339),
    (VELOCITY_FILTER, 5, .8803967003, 36.7219298),
    (POSITION_FILTER, 10, .8651417318, 50.6425583),
    (VELOCITY_FILTER, 10, 1.0176575257, 48.1620953),
    (POSITION_FILTER, 20, .9235091825, 57.4129336),
    (VELOCITY_FILTER, 20, 1.0999522628, 55.9064790),
    (POSITION_FILTER, 30, .9444964844, 59.9534742),
    (VELOCITY_FILTER, 30, 1.1299413956, 58.8797679),
])
def test_display_model_matches_reference_and_actual_sine(tuning, rate, crossover, margin):
    model = display_response(tuning, rate)
    assert model['crossover_hz'] == pytest.approx(crossover, abs=1e-7)
    assert model['margin_deg'] == pytest.approx(margin, abs=1e-6)
    axis = KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1], max_rate=tuning[2])
    harmonic = 0j
    for i in range(20*rate):
        t = i / rate
        assert axis.observe(math.cos(math.tau*t), t, now=t)
        if i >= 10*rate:
            harmonic += axis.sample(t)['value'] * cmath.exp(-1j*math.tau*t)
    assert 2*harmonic/(10*rate) == pytest.approx(model['response_1hz'], abs=1e-7)


@pytest.mark.parametrize('rate', [0., 2., math.nan, math.inf, 61.])
def test_invalid_sample_rate_is_rejected(rate):
    with pytest.raises(ValueError):
        display_response(POSITION_FILTER, rate)


# 독립적으로 푼 이산 리카티 방정식의 극점과 주파수 응답을 사용한다.
@pytest.mark.parametrize('tuning, rate, gm_db, bandwidth, radius', [
    (REF_POSITION, 5, 7.95880017, 1.01059699, .60000000),
    (REF_VELOCITY, 5, 5.83509130, 1.36703014, .48920641),
    (REF_POSITION, 10, 12.87916441, 1.08432211, .77299168),
    (REF_VELOCITY, 10, 10.32775134, 1.48555695, .69548238),
    (REF_POSITION, 20, 18.34179564, 1.13342414, .87896521),
    (REF_VELOCITY, 20, 15.56302501, 1.57237510, .83333333),
    (REF_POSITION, 30, 21.67700359, 1.15227747, .91755775),
    (REF_VELOCITY, 30, 18.82131838, 1.60733836, .88546609),
    (POSITION_FILTER, 5, 7.37361023, 1.09468350, .57212246),
    (VELOCITY_FILTER, 5, 6.22187427, 1.29014003, .51145307),
    (POSITION_FILTER, 10, 12.19341227, 1.17873301, .75434286),
    (VELOCITY_FILTER, 10, 10.80681223, 1.39889499, .71182295),
    (POSITION_FILTER, 20, 17.60337452, 1.23596644, .86822553),
    (VELOCITY_FILTER, 20, 16.09193262, 1.47690407, .84317931),
    (POSITION_FILTER, 30, 20.92083049, 1.25819346, .91005884),
    (VELOCITY_FILTER, 30, 19.36715653, 1.50800209, .89244213),
])
def test_display_model_gain_margin_bandwidth_and_bibo(tuning, rate, gm_db, bandwidth, radius):
    model = display_response(tuning, rate)
    assert model['gain_margin_db'] == pytest.approx(gm_db, abs=1e-7)
    assert model['phase_cross_hz'] == rate/2
    assert model['bandwidth_hz'] == pytest.approx(bandwidth, abs=1e-7)
    assert max(map(abs, model['poles'])) == pytest.approx(radius, abs=1e-7)
    assert model['bibo_stable'] is True


def test_display_model_does_not_extrapolate_beyond_nyquist():
    assert display_response(REF_POSITION, 2.01)['bandwidth_hz'] < 2.01 / 2
    assert display_response(VELOCITY_FILTER, 2.01)['bandwidth_hz'] is None
    assert display_response(POSITION_FILTER, 2.01)['bandwidth_hz'] is None
    assert display_response(POSITION_FILTER, 2.2)['bandwidth_hz'] < 2.2 / 2


@pytest.mark.parametrize('tuning', [POSITION_FILTER, VELOCITY_FILTER])
@pytest.mark.parametrize('rate', [1, 2, 5, 10, 30])
def test_display_model_margin_check_from_filter_step(tuning, rate):
    """실제 표시 필터의 작은 계단 응답을 사용해 교차주파수를 이분 탐색한다."""
    from balloon_locator.display_response import margin_check
    model = display_response(tuning, rate, include_1hz=False)
    assert model['response_1hz'] is None
    axis = KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1], max_rate=tuning[2])
    for i in range(500):
        axis.observe(0., i/rate, now=i/rate)
    t = 500/rate
    axis.observe(.01, t, now=t)
    p = axis.sample(t)['value'] / .01
    d = axis.sample(t+1/rate)['value'] / .01 - p

    def loop(angle):
        z = cmath.exp(1j*angle)
        return ((p+d)*z - p)/(z-1)**2

    lo, hi = 0., math.pi
    for _ in range(64):
        mid = (lo + hi)/2
        if abs(loop(mid)) > 1:
            lo = mid
        else:
            hi = mid
    pm = math.degrees(cmath.phase(-loop(mid)))
    gm = -20*math.log10(abs(loop(math.pi)))
    assert model['margin_deg'] == pytest.approx(pm, abs=1e-8)
    assert model['gain_margin_db'] == pytest.approx(gm, abs=1e-8)
    assert (margin_check(model) == '충족') == (30 <= pm <= 60 and gm >= 6)
    assert model['bibo_stable']


@pytest.mark.parametrize('pm, gm, expected', [
    (30, 6, '충족'), (60, 6, '충족'), (60.1, 10, '위상 목표 초과'),
    (31, 5.999, '이득 부족'), (29, 5, '위상 부족 · 이득 부족'),
])
def test_display_model_limits_use_unrounded_margins(pm, gm, expected):
    from balloon_locator.display_response import margin_check
    assert margin_check(dict(margin_deg=pm, gain_margin_db=gm)) == expected


@pytest.mark.parametrize('tuning', [
    (1e-165, .3, 40.), (1e+18, 1., 40.), (4., 0., 40.), (4., .3, math.nan),
])
def test_display_model_rejects_unresolvable_or_invalid_inputs(tuning):
    with pytest.raises(ValueError):
        display_response(tuning, 10)


@pytest.mark.parametrize('rate', [3, 5, 10, 20, 30, 60])
@pytest.mark.parametrize('tuning', [POSITION_FILTER, VELOCITY_FILTER])
def test_display_model_boundary_against_actual_filter_step(tuning, rate):
    axis = KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1], max_rate=tuning[2])
    dt = 1 / rate
    for i in range(500):
        axis.observe(0., i*dt, now=i*dt)
    t = 500*dt
    axis.observe(.01, t, now=t)
    p = axis.sample(t)['value'] / .01
    d = axis.sample(t+dt)['value'] / .01 - p
    model = display_response(tuning, rate)
    gain = 10**(model['gain_margin_db']/20)

    def radius(scale):
        center = 1 - scale*(p+d)/2
        offset = cmath.sqrt(center**2 - 1 + scale*p)
        return max(abs(center + offset), abs(center - offset))

    assert radius(gain*.999) < 1 < radius(gain*1.001)
    assert radius(gain) == pytest.approx(1., abs=1e-10)
    z = cmath.exp(1j*math.tau*model['bandwidth_hz']/rate)
    response = z*(p*(z-1)+d) / ((z-1)**2 + p*(z-1) + d*z)
    assert 20*math.log10(abs(response)) == pytest.approx(-3., abs=1e-9)


@pytest.mark.parametrize('rate', [2.01, 5, 10, 15, 25, 60])
@pytest.mark.parametrize('tuning', [POSITION_FILTER, VELOCITY_FILTER])
def test_display_peak_matches_actual_filter_and_exceeds_nearby_gains(rate, tuning):
    """같은 크기의 실제 사인 입력으로 최대 진폭비와 그 양쪽을 확인한다."""
    model = display_response(tuning, rate)
    peak = model['peak_hz']
    assert 0 < peak < rate / 2

    def gain(hz):
        axis = KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1], max_rate=tuning[2])
        angle = math.tau * hz / rate
        # 마지막 입력이 cos(0)이 되게 맞춰 직전 표본과 함께 두 직교 성분을 복원한다.
        count = math.ceil(rate * 15)
        for i in range(count + 1):
            t = i / rate
            axis.observe(.1 * math.cos((i-count)*angle), t, now=t)
            if i == count-1:
                previous = axis.sample(t)['value']
        current = axis.sample(t)['value']
        quadrature = (current*math.cos(angle) - previous) / math.sin(angle)
        return math.hypot(current, quadrature) / .1

    measured = gain(peak)
    assert measured == pytest.approx(model['peak_gain'], abs=1e-8)
    assert measured > max(1., gain(.95*peak), gain(1.05*peak))


def test_display_model_superposition_has_a_limit():
    from balloon_locator.display_response import superposition_error
    for tuning in (POSITION_FILTER, VELOCITY_FILTER):
        assert superposition_error(tuning, .01, .02) < 1e-12
        assert superposition_error(tuning, 3., 3.) > 1.


@pytest.mark.parametrize('tuning', [POSITION_FILTER, VELOCITY_FILTER])
@pytest.mark.parametrize('rate', [5, 10, 20, 30])
def test_display_model_bounded_replays_with_gaps_and_jitter(tuning, rate):
    """유한 시계열 회귀 검사이며, 모든 유계 입력에 대한 안정성 증명은 아니다."""
    from balloon_locator.station_display_filter import PREDICTION_HORIZON_SEC
    axis = KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1], max_rate=tuning[2])
    t = 0.
    for i in range(1200):
        gap = i % 120 == 0
        t += 3.5 if gap else (1 + .3*math.sin(i*.71))/rate
        if i % 17 == 1:
            continue
        value = 3*math.cos(.4*t) + (1. if i % 2 else -1.)
        assert axis.observe(value, t, now=t)
        current = axis.sample(t)['value']
        assert math.isfinite(current)
        if gap:
            assert current == value
        if i % 120 == 119:
            limit = axis.sample(t+PREDICTION_HORIZON_SEC)['value']
            assert abs(limit-current) <= tuning[2]*PREDICTION_HORIZON_SEC + 1e-10
            assert axis.sample(t+3.)['value'] == limit
