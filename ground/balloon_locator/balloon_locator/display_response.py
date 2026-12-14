"""관제 표시 필터의 소신호 응답을 고정 주기로 계산한다. ROS·장치 입출력은 없다."""
import cmath
import math

from .station_display_filter import KalmanDisplayValue, POSITION_FILTER, VELOCITY_FILTER


def _bandwidth_hz(p, d, sample_hz):
    """측정→표시 응답에서 DC 대비 처음으로 정확히 3 dB 낮아지는 주파수."""
    # H(z) = z[p(z-1)+d] / [(z-1)²+p(z-1)+dz]. x = |z-1|² ∈ [0, 4].
    # |분모|² - 10^0.3 |분자|² = 0은 양근이 한 개인 이차식이다.
    ratio = 10**.3
    a = 1 - p
    b = p*(p+d) - 2*d - ratio*p*(p-d)
    c = (1-ratio)*d*d
    root = math.sqrt(b*b - 4*a*c)
    x = (-b+root)/(2*a) if b < 0 else -2*c/(b+root)
    if x > 4 and not math.isclose(x, 4., rel_tol=1e-13):
        return None
    return sample_hz * math.asin(min(1., math.sqrt(x)/2)) / math.pi


def display_response(tuning, sample_hz, *, include_1hz=True):
    """표시용 칼만 필터의 정상상태 혁신 피드백과 1 Hz 표시 응답.

    일정한 간격, 무지연, 비포화 조건이다. 보정 전 예측값을 되먹임하고
    보정한 값은 화면에 표시한다. 기체나 짐벌의 전달함수는 포함하지 않는다.
    """
    if type(sample_hz) not in (int, float) or not math.isfinite(sample_hz) or not 1. <= sample_hz <= 60.:
        raise ValueError('표시 모델의 표본 주파수는 1~60 Hz입니다.')
    if include_1hz and sample_hz <= 2.:
        raise ValueError('1 Hz 비교에 필요한 표본 주파수는 2 Hz 초과, 60 Hz 이하입니다.')
    accel, noise, limit = tuning
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (accel, noise, limit)):
        raise ValueError('표시 필터 설정은 유한한 양수여야 합니다.')
    dt = 1. / sample_hz
    # 이 필터의 등속도 모델과 구간별 가속도 잡음에 한정한 정상상태 리카티 해.
    # p=K₀, d=dt·K₁, (p+d/2)²=2d, d²=(σa·dt²/σm)²(1-p).
    u = 2 / (1 + math.sqrt(1 + 8*noise*sample_hz**2/accel))
    p, d = u*(2-u), 2*u*u
    # 계수 1-p가 0 또는 1로 반올림되면 경계 극점을 잘못 판정할 수 있다.
    if not 0 < 1-p < 1 or d <= 0:
        raise ValueError('표시 이득을 구분할 수 있는 수치 범위를 벗어났습니다.')

    # L(z) = ((p+d)z-p)/(z-1)². x = |z-1|²일 때 |L|=1은 x²-p(p+d)x-d²=0.
    a = p * (p+d)
    x = (a + math.hypot(a, 2*d)) / 2
    if not 0 < x < 4:
        raise ValueError('유효 주파수 범위에서 이득 교차점을 찾을 수 없습니다.')
    theta = 2 * math.asin(math.sqrt(x) / 2)

    def loop(angle):
        # |z-1|²를 사용해 저주파에서 작은 복소수끼리 빼는 오차를 피한다.
        distance = 4*math.sin(angle/2)**2
        return complex(-p/2 - d/distance, -p*math.sin(angle)/distance)

    def response(angle):
        value = loop(angle)
        return (value+p)/(1+value)

    # x=|z-1|²에서 |H|²의 극대 조건은 p(p-d)x² + 2d²x - 2d³ = 0.
    # 유효 구간의 해를 유리화하면 p=d인 경우에도 나눗셈이 안정적이다.
    peak_x = 2*d / (1 + math.sqrt((1-u)*(5-3*u)))
    peak_angle = 2 * math.asin(math.sqrt(peak_x) / 2)
    # DC의 중복 극점은 위상교차에서 제외한다. z=-1에서 L=-u이고,
    # 이득을 1/u배 하면 폐루프 극점 하나가 -1에 도달한다.
    center = 1-(p+d)/2
    offset = cmath.sqrt(center**2 - (1-p))
    poles = (center+offset, center-offset)
    return dict(crossover_hz=theta/(math.tau*dt),
                margin_deg=math.degrees(cmath.phase(-loop(theta))),
                gain_margin_db=-20*math.log10(u), phase_cross_hz=sample_hz/2,
                bandwidth_hz=_bandwidth_hz(p, d, sample_hz),
                peak_hz=peak_angle/(math.tau*dt), peak_gain=abs(response(peak_angle)),
                poles=poles, bibo_stable=all(abs(z) < 1 for z in poles),
                response_1hz=response(math.tau * dt) if include_1hz else None)


def margin_check(model):
    """지정된 설계 목표와 비교한다. 극점 안정성은 별도로 판정한다."""
    phase, gain = model['margin_deg'], model['gain_margin_db']
    if not math.isfinite(phase) or not math.isfinite(gain):
        return '판정 불가'
    issues = []
    if phase < 30.:
        issues.append('위상 부족')
    elif phase > 60.:
        issues.append('위상 목표 초과')
    if gain < 6.:
        issues.append('이득 부족')
    return ' · '.join(issues) or '충족'


def superposition_error(tuning, first, second):
    """10 Hz에서 같은 초기조건으로 계단 두 개를 합성하고 한 표본 뒤 오차를 구한다."""
    def run(step):
        axis = KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1], max_rate=tuning[2])
        axis.observe(0., 0., now=0.)
        axis.observe(step, .1, now=.1)
        return axis.sample(.2)['value']

    return abs(run(first+second) - run(first) - run(second))


def main():
    print('화면 숫자 표시용 칼만 필터 · 일정 주기, 전송 지연 없음, 소신호 모델')
    print('표시 필터 내부 목표는 위상여유 30~60°, 이득여유 6 dB 이상입니다.')
    print('표본율은 가정값입니다. 기체·짐벌 제어의 안정여유는 미측정입니다.')
    print('표시량  표본율   이득교차   위상여유   이득여유   −3 dB 대역폭   극점 최대크기  BIBO   여유 목표')
    for rate in (1, 2, 5, 10, 20, 30):
        for name, config in (('위치', POSITION_FILTER), ('속도', VELOCITY_FILTER)):
            model = display_response(config, rate, include_1hz=False)
            width = model['bandwidth_hz']
            bandwidth = f'{width:.3f} Hz' if width is not None else '범위 내 없음'
            print(f"{name}    {rate:2d} Hz    {model['crossover_hz']:.3f} Hz   "
                  f"{model['margin_deg']:5.2f}°     {model['gain_margin_db']:5.2f} dB    "
                  f"{bandwidth}       {max(map(abs, model['poles'])):.4f}       "
                  f"{'안정' if model['bibo_stable'] else '안정 미확인'}   {margin_check(model)}")
    print('10 Hz 표시 필터의 1 Hz 응답과 중첩 오차 · 작은 계단 0.01+0.02, 큰 계단 3+3')
    for name, unit, config in (('위치', 'm', POSITION_FILTER), ('속도', 'm/s', VELOCITY_FILTER)):
        model = display_response(config, 10)
        response = model['response_1hz']
        print(f"{name}  최대 진폭비 {model['peak_gain']:.3f}배 ({model['peak_hz']:.3f} Hz)"
              f'  1 Hz 진폭비 {abs(response):.3f}  위상 {math.degrees(cmath.phase(response)):+.1f}°'
              f'  소신호 {superposition_error(config, .01, .02):.2e} {unit}'
              f'  변화율 제한 작동 {superposition_error(config, 3., 3.):.3f} {unit}')


if __name__ == '__main__':
    main()
