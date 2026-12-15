"""PX4 SITL의 착륙 로그 또는 관제 임무 디렉터리를 읽기 전용으로 점검한다."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
from itertools import pairwise
import json
import math
from pathlib import Path
from statistics import mean, median
import struct


TOPICS = ('vehicle_status', 'vehicle_land_detected',
          'vehicle_local_position', 'vehicle_local_position_groundtruth')
VTOL_TOPIC = 'vtol_vehicle_status'  # 기종에 따라 없을 수 있다.
ALLOCATOR_TOPIC = 'control_allocator_status'
OPTIONAL_TOPICS = (VTOL_TOPIC, ALLOCATOR_TOPIC, 'vehicle_command', 'estimator_status_flags', 'actuator_motors')
VTOL_UNKNOWN = 'VTOL 표본 미확인 · 천이 미검증'
ARMED, DISARMED, AUTO_LAND = 2, 1, 18
NAV_TERMINATION, WOULD_FAILSAFE = 13, 2
# PX4 d6f12ad1c4f7의 Commander는 VehicleStatus 상수 대신 이벤트 번호를 기록한다.
# 확인되지 않은 이벤트 표의 숫자를 이 버전과 같은 뜻으로 해석하지 않는다.
SITL_EVENTS_SHA256 = '3e07d215b9591c01d9014acff13d780e310b058438b0d7f0423b23bc9fc1f59d'
SITL_EXTERNAL_DISARM, SITL_AUTO_DISARM_LAND = 4, 6
SITL_DISARM_WARNINGS = {7: '이륙 전 자동 해제', 8: '강제 해제', 9: '잠금에 따른 해제',
                        10: '고장 감지에 따른 해제', 11: '종료 요청', 14: '비상 대응에 따른 해제'}
SECOND = 1_000_000
BACK_ENTRY_US = 50_000
VTOL_MAX_GAP_US = 1_100_000
# 기존 50 Hz 시뮬 기준 위치와 추정치 사이의 비교 허용 시간이다.
MAX_SKEW_US = 12_000
COMMAND_MAX_GAP_NS = 100_000_000
GROUND_BAND_M = .02  # 시동 지면에 대한 시뮬 기준 고도 비교용
ALTITUDE_ERROR_M = .5  # 착륙 고도 대조용 경고 기준. 비행 제어에 사용하지 않는다.
DISPLACEMENT_LIMIT_M = .35  # 모의 관제의 출발점 착륙 비교값. 귀환 명령 여부는 로그만으로 알 수 없다.
RISE_WARNING_M = .5
# stl_mission의 비접촉 코스 정지 조건을 관제와 모의 기준에 동일하게 적용한다.
EXIT_DISTANCE_M = .25
EXIT_SPEED_M_S = .2


@dataclass(frozen=True)
class Landing:
    landed_s: float
    disarmed_s: float
    error_m: float
    rise_m: float
    skew_ms: float
    warnings: str
    peak_height_m: float
    landed_flag_clear_s: float
    first_above_ground_s: float | None
    repeated_status: int = 0
    airframe: str = '미확인'
    vtol: str = VTOL_UNKNOWN
    sample_skew_ms: float | None = None
    preland_span_m: float | None = None
    displacement_m: float | None = None
    estimate_change_m: float | None = None
    max_landed_displacement_m: float | None = None
    max_flight_radius_m: float | None = None
    peak_horizontal_speed_m_s: float | None = None
    ground_error_m: float | None = None
    back_transition: str = ''
    landing_requests: tuple[int, int, int] | None = None
    airborne_cycle: tuple[float, float, float, float] | None = None
    prearm_alignment_s: tuple[float, float] | None = None


def _times(stream, *, allow_repeated_status=False):
    times = list(map(int, stream['timestamp']))
    if not times or any(len(values) != len(times) for values in stream.values()):
        raise ValueError('표본 누락')
    for i, (a, b) in enumerate(pairwise(times)):
        if a < b:
            continue
        if a == b and allow_repeated_status and all(v[i] == v[i+1] for v in stream.values()):
            continue
        raise ValueError('표본 시각 역전 또는 중복')
    return times


def _coverage(times, start, end, gap):
    if (len(times) == 0 or times[0] > start+gap or times[-1] < end-gap
            or any(b-a > gap for a, b in pairwise(times))):
        raise ValueError('관측 구간 부족 또는 표본 공백')


def _flags(stream, name):
    values = stream[name]
    if any(value not in (0, 1) for value in values):
        raise ValueError(f'{name} 상태값 오류')
    return values


def _heights(pos, arm, start, end, *, ground_truth=False):
    times = _times(pos)
    lo, hi = bisect_left(times, arm-SECOND), bisect_left(times, arm)
    stop = bisect_left(times, end)
    # 시동 경계에서 공백을 두 구간으로 잘라 실제 간격을 놓치지 않는다.
    _coverage(times[lo:stop], arm-SECOND, end, 100_000)
    # 두 위치가 함께 끊기면 상호 시각 대조만으로는 공백을 발견할 수 없다.
    first = bisect_left(times, start)
    if first >= stop:
        raise ValueError('착륙 구간 표본 누락')
    # 경계를 가로지르는 간격만 포함한다. 경계에서 끝난 공백은 앞 구간에 속한다.
    begin = first if times[first] == start else max(lo, first-1)
    _coverage(times[begin:stop], start, end, 2*MAX_SKEW_US)
    flight_stop = stop
    # 해제 시각과 정확히 같은 표본은 마지막 비교의 상대값으로만 쓴다.
    if stop < len(times) and times[stop] == end:
        stop += 1
    # 기본 SITL의 기준 위치는 timestamp_sample이 전부 0이고 발행 시각만 있다.
    samples = list(map(int, pos.get('timestamp_sample', ())[lo:stop]))
    if ground_truth and not any(samples):
        samples = None
    elif (not samples or any(a >= b for a, b in pairwise(samples))
          or any(s <= 0 or not 0 <= t-s <= MAX_SKEW_US for t, s in zip(times[lo:stop], samples))):
        raise ValueError('위치 원자료 시각 누락·역전 또는 지연')
    z = list(map(float, pos['z'][lo:stop]))
    if (not all(map(math.isfinite, z)) or set(pos['z_valid'][lo:stop]) != {1}
            or len(set(pos['z_reset_counter'][lo:stop])) != 1):
        raise ValueError('고도 미확인 또는 기준점 변경')
    reference = mean(z[:hi-lo])
    landing = (times[begin:stop], [reference-value for value in z[begin-lo:]],
               samples[begin-lo:] if samples is not None else None)
    # landed 해제와 높이 변화는 별개의 사건이다. 첫 초과 전 공백을 보간하지 않는다.
    above = None
    if ground_truth:
        for i in range(hi, first):
            if times[i]-max(arm, times[i-1]) > 2*MAX_SKEW_US:
                break
            if reference-z[i-lo] > GROUND_BAND_M:
                if i > hi:
                    above = (times[i]-arm)/SECOND
                break
    peak = reference-min(z[hi-lo:flight_stop-lo]) if ground_truth else None
    return landing, peak, above


def _position_spacing(truth, lo, stop, *, include_z=False):
    """원점을 빼기 전 평가에 쓰는 위치축의 최대 float32 간격을 구한다."""
    if lo >= stop:
        return None
    for group in (('xy', 'z') if include_z else ('xy',)):
        valid, reset = group+'_valid', group+'_reset_counter'
        if (any(len(truth.get(k, ())) < stop for k in (*group, valid, reset))
                or len(set(truth[reset][lo:stop])) != 1
                or set(truth[valid][lo:stop]) != {1}):
            return None
    # float32 간격은 2의 거듭제곱 경계에서 달라진다. 시동 전 평균만 보면
    # 비행이나 착륙 중 정밀도가 낮아진 표본을 놓칠 수 있다.
    largest = 0.
    for axis in ('xyz' if include_z else 'xy'):
        for value in map(float, truth[axis][lo:stop]):
            if not math.isfinite(value):
                return None
            if abs(value) > largest:
                largest = abs(value)
    return math.ldexp(1., math.frexp(largest)[1]-24) if largest else 0.


def _displacements(truth, arm, landed, end, warnings):
    """시동 전 1초 평균 XY를 기준으로 해제 직전 이격, 착륙 후 최대 이격, 비행 반경을 구한다."""
    times = truth['timestamp']
    lo, hi, first, stop = (bisect_left(times, t) for t in (arm-SECOND, arm, landed, end))
    if not lo < hi <= first < stop:
        return None, None, None
    spacing = _position_spacing(truth, lo, stop)
    if spacing is None:
        return None, None, None
    if spacing >= DISPLACEMENT_LIMIT_M:
        warnings.append(f'모의 기준 XY 원점과 정밀도 확인({spacing:g} m 간격)')
        return None, None, None
    # 고도 검사에서 최종 착륙 감지부터 해제 직전까지 표본이 있음을 확인했다.
    origin = [mean(map(float, truth[k][lo:hi])) for k in ('x', 'y')]
    peak = radius = 0.
    for i in range(hi, stop):
        distance = math.dist(origin, (truth['x'][i], truth['y'][i]))
        radius = max(radius, distance)
        if i >= first:
            peak = max(peak, distance)
    return (distance, peak, radius) if math.isfinite(radius) else (None, None, None)


def _peak_speed(truth, arm, end):
    """위치와 속도 유효성은 별개다. 누락된 속도를 0으로 간주하지 않는다."""
    if not all(key in truth for key in ('vx','vy','v_xy_valid','vxy_reset_counter')):
        return None
    times = truth['timestamp']
    flight = slice(bisect_left(times, arm), bisect_left(times, end))
    if (set(truth['v_xy_valid'][flight]) != {1}
            or len(set(truth['vxy_reset_counter'][flight])) != 1):
        return None
    peak = 0.
    for vx, vy in zip(truth['vx'][flight], truth['vy'][flight]):
        speed = math.hypot(vx, vy)
        if not math.isfinite(speed):
            return None
        peak = max(peak, speed)
    return peak


def _closest(times, t):
    i = bisect_left(times, t)
    if i and (i == len(times) or t-times[i-1] <= times[i]-t):
        i -= 1
    return i


def _compare(series, other, start, end, ground_time):
    times, heights, samples = series
    other_times, other_heights, other_samples = other
    error = skew = 0
    ground_error = None
    raw_skew = None
    for j, t in enumerate(times):
        if not start <= t < end:
            continue
        i = _closest(other_times, t)
        skew = max(skew, abs(other_times[i]-t))
        if skew > MAX_SKEW_US:
            raise ValueError('고도 표본의 시각 대조 불가')
        if samples is not None and other_samples is not None:
            raw_skew = max(raw_skew or 0, abs(other_samples[i]-samples[j]))
            if raw_skew > MAX_SKEW_US:
                raise ValueError('고도 원자료 표본의 시각 대조 불가')
        delta = abs(other_heights[i]-heights[j])
        error = max(error, delta)
        if t >= ground_time and ground_time <= other_times[i] < end:
            ground_error = max(ground_error or 0., delta)
    return error, skew, raw_skew, ground_error


def _disarm_warning(reason, end, log):
    if log is None or log.msg_info_dict.get('metadata_events_sha256') != SITL_EVENTS_SHA256:
        return f'해제 사유 코드표 미확인(사유 {reason})'
    messages = [msg.message.strip() for msg in getattr(log, 'logged_messages', ())
                if msg.timestamp == end and msg.message.startswith('[commander] Disarmed by ')]
    if reason == SITL_EXTERNAL_DISARM and messages == ['[commander] Disarmed by external command']:
        return '외부 명령으로 시동 해제(사유 4) · 착륙 자동 해제 미확인'
    if reason != SITL_AUTO_DISARM_LAND:
        return SITL_DISARM_WARNINGS.get(reason, f'착륙 자동 해제 미확인(사유 {reason})')
    return '' if messages == ['[commander] Disarmed by landing'] else '착륙 해제 이벤트 미확인'


def _collect_status_warnings(status, times, arm, end, log, warnings):
    # 해제 사유는 전환 표본에서만 읽는다. 앞선 값은 이전 비행의 사유일 수 있다.
    flight = slice(bisect_left(times, arm), bisect_left(times, end)+1 if end is not None else None)
    if end is not None:
        if 'latest_disarming_reason' not in status:
            warnings.append('시동 해제 사유 미확인')
        else:
            warning = _disarm_warning(status['latest_disarming_reason'][flight.stop-1], end, log)
            if warning:
                warnings.append(warning)
    if NAV_TERMINATION in status['nav_state'][flight]:
        warnings.append('비행 종료 모드')
    if any(_flags(status, 'failsafe')[flight]):
        warnings.append('비상 상태')
    if 'failure_detector_status' not in status:
        warnings.append('고장 감지 상태 미확인')
    elif any(status['failure_detector_status'][flight]):
        warnings.append('고장 감지 신호')
    if 'failsafe_and_user_took_over' not in status:
        warnings.append('조종자 인계 상태 미확인')
    elif any(_flags(status, 'failsafe_and_user_took_over')[flight]):
        warnings.append('비상 상태 중 조종자 인계')
    if 'failsafe_defer_state' not in status:
        warnings.append('비상 대응 보류 상태 미확인')
    else:
        deferred = status['failsafe_defer_state'][flight]
        if any(value not in (0, 1, WOULD_FAILSAFE) for value in deferred):
            raise ValueError('failsafe_defer_state 상태값 오류')
        if WOULD_FAILSAFE in deferred:
            warnings.append('비상 대응 보류')


def _airframe(log, status, flight, end):
    # PX4 기본 기체와 프로젝트 기체가 같은 프로필을 쓰므로 모델까지 식별할 수 없다.
    required = {'SYS_AUTOSTART': 1045, 'CA_AIRFRAME': 4, 'CA_ROTOR_COUNT': 4}
    expected = dict(required, MAV_TYPE=20, VT_TYPE=0)
    params = getattr(log, 'initial_parameters', {})
    if any(params[key] != value for key, value in expected.items() if key in params):
        return '불일치'
    if any(t < end and key in expected and value != expected[key]
           for t, key, value in getattr(log, 'changed_parameters', ())):
        return '불일치'
    flags = [set(status.get(key, ())[flight]) for key in ('is_vtol', 'is_vtol_tailsitter')]
    # Commander의 system_type은 MAV_TYPE이며 vehicle_type은 현재 비행 방식이다.
    types = set(status.get('system_type', ())[flight])
    if any(0 in values for values in flags) or types - {0, expected['MAV_TYPE']}:
        return '불일치'
    if (types != {expected['MAV_TYPE']} or not all(key in params for key in required)
            or any(values != {1} for values in flags)):
        return '미확인'
    return '확인'


def _vtol_samples(stream, arm, end, warnings, status, status_flight):
    if stream is None:
        return VTOL_UNKNOWN
    flags = stream.get('fixed_wing_system_failure', ())
    try:
        # 모드 표본이 누락돼도 같은 시각의 유효한 고장 신호는 보존한다.
        times = _times({'timestamp': stream['timestamp']})
    except (KeyError, ValueError, TypeError, OverflowError):
        times = []
    flight = slice(bisect_left(times, arm), bisect_left(times, end) if end is not None else None)
    if not times or len(flags) != len(times):
        warnings.append('고정익 계통 이상 신호 · 발생 구간 미확인' if 1 in flags else '고정익 계통 상태 미확인')
    elif 1 in flags[flight]:
        warnings.append('고정익 계통 이상 신호')
    elif set(flags[flight]) != {0}:
        warnings.append('고정익 계통 상태 미확인')
    # PX4 VtolVehicleStatus 모드 표본은 천이 성공 여부를 증명하지 않는다.
    states = stream.get('vehicle_vtol_state', ())
    if len(states) != len(times):
        return VTOL_UNKNOWN
    modes = set(states[flight])
    if not modes or not modes <= {1, 2, 3, 4}:
        return VTOL_UNKNOWN
    # 두 주제의 발행 주기가 달라 한쪽에만 짧은 천이 표본이 남을 수 있다.
    transitions = [name for code, name in ((1, '전방 천이'), (2, '후방 천이')) if code in modes]
    observations = []
    if transitions:
        observations.append('·'.join(transitions)+' 표본')
    elif any(1 in status.get(key, ())[status_flight] for key in ('in_transition_mode', 'in_transition_to_fw')):
        observations.append('기체 상태의 천이 표본')
    if 4 in modes:
        observations.append('고정익 표본')
    elif 2 in status.get('vehicle_type', ())[status_flight]:
        observations.append('기체 상태의 고정익 표본')
    elif transitions:
        observations.append('고정익 미관측')
    if not observations:
        return 'VTOL 호버 표본만 · 정지비행 별도 확인 · 천이 미검증'
    if not transitions:
        observations.append('천이 미검증')
    return ' · '.join(observations)


def _prearm_alignment(stream, arm):
    """PX4 시계 기준 정렬 첫 보고. 시동 전 두 상태의 전환을 모두 관측한 경우만 비교한다."""
    if stream is None:
        return None
    try:
        times = _times(stream)
        stop = bisect_left(times, arm)
        aligned = []
        for field in ('cs_tilt_align', 'cs_yaw_align'):
            flags = _flags(stream, field)[:stop]
            first = next((i for i, flag in enumerate(flags) if flag), None)
            if not first or not all(flags[first:]):
                return None
            aligned.append(times[first]/SECOND)
    except (LookupError, TypeError, ValueError, OverflowError):
        return None
    tilt, yaw = aligned
    return (tilt, yaw) if 0 <= tilt <= yaw else None


def _airborne_cycle(stream, liftoff, touchdown):
    """한 번의 공중 천이 순서에서 전방·고정익·후방·회전익 최초 표본 시각을 읽는다."""
    try:
        states = stream['vehicle_vtol_state']
        times = _times({'timestamp': stream['timestamp'], 'state': states})
        lo, hi = bisect_left(times, liftoff), bisect_left(times, touchdown)
        _coverage(times[lo:hi], liftoff, touchdown, VTOL_MAX_GAP_US)
    except (LookupError, TypeError, ValueError, OverflowError):
        return None
    changes = [i for i in range(lo, hi) if i == lo or states[i] != states[i-1]]
    if [states[i] for i in changes] != [3, 1, 4, 2, 3]:
        return None
    return tuple(times[i]/SECOND for i in changes[1:])


def _f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


ALLOCATION_THRESHOLD_SQ = _f32(1e-6)


def _allocation_achieved(residual):
    """PX4 d6f12ad1c4f7 ControlAllocator.cpp의 Vector3f 제곱합과 비교한다."""
    squared = 0.
    for value in residual:
        v = _f32(value)
        squared = _f32(squared + _f32(v*v))
    return squared < ALLOCATION_THRESHOLD_SQ


def _checked_residuals(column, flags, warnings, kind, label):
    """시각이 대응하는 행의 모순은 다른 행이나 출력 채널의 손상과 분리한다."""
    try:
        if flags is None:
            return None
        axes = [column(f'unallocated_{kind}[{k}]') for k in range(3)]
        valid = True
        for flag, residual in zip(flags, zip(*axes)):
            if flag not in (0, 1) or not all(map(math.isfinite, residual)):
                valid = False
            elif _allocation_achieved(residual) != flag:
                warnings.append(f'후방 천이 {label} 판정과 3축 잔차 불일치')
                return None
        return axes if valid else None
    except (LookupError, TypeError, ValueError, OverflowError, struct.error):
        return None


def _allocation_summary(stream, start, stop, warnings, *, surfaces=False):
    # PX4 1.17 tailsitter allocator 0 drives the rotors. Inactive output slots
    # can also report saturation. Count only the four configured channels.
    unknown = '토크 배분 미확인' if surfaces else '추력 배분 미확인 · 토크 배분 미확인'
    try:
        stamps = _times({'timestamp': stream['timestamp']})
    except (LookupError, TypeError, OverflowError):
        return unknown
    except ValueError:
        # 순서가 깨진 기록은 정렬하거나 집계하지 않고, 구간 안의 원시 경고만 확인한다.
        stamps, times = stream['timestamp'], None
    else:
        lo, hi = bisect_left(stamps, start), bisect_left(stamps, stop)
        times = stamps[lo:hi]

    def column(key):
        # 원본 길이를 먼저 확인하고 천이 구간만 한 번씩 파이썬 값으로 읽는다.
        values = stream[key]
        if len(values) != len(stamps):
            raise ValueError('표본 누락')
        if times is None:
            return [v for t, v in zip(stamps, values) if start <= t < stop]
        part = values[lo:hi]
        return part.tolist() if hasattr(part, 'tolist') else part

    # 잔차나 출력 열이 깨져도 시각이 대응하는 0은 경고로 남긴다.
    def misses(key, label):
        try:
            flags = column(key)
            missed = [i for i, flag in enumerate(flags) if flag == 0]
            if missed:
                warnings.append(f'후방 천이 {label} 배분 불일치')
            return flags, missed
        except (LookupError, TypeError, ValueError):
            return None, None

    thrust_flags, missed = (None, None) if surfaces else misses('thrust_setpoint_achieved', '추력')
    torque_label = '배분기 1 토크' if surfaces else '토크'
    torque_flags, torque = misses('torque_setpoint_achieved', torque_label)
    if times is None:
        return unknown
    axes = _checked_residuals(column, thrust_flags, warnings, 'thrust', '추력')
    # 토크 잔차 세 열이 모두 없는 옛 로그에 한해 기록된 판정만 집계한다.
    has_torque = any(f'unallocated_torque[{k}]' in stream for k in range(3))
    if has_torque:
        if _checked_residuals(column, torque_flags, warnings, 'torque', torque_label) is None:
            torque = None
    elif torque_flags is not None and any(flag not in (0, 1) for flag in torque_flags):
        torque = None
    # 공백이 있어도 유효한 배분 불일치 신호는 남기고 전체 구간의 비율만 보류한다.
    try:
        _coverage(times, start, stop, 300_000)
    except ValueError:
        return unknown
    torque_text = '토크 배분 미확인' if torque is None else f'토크 배분 불일치 {len(torque)}/{len(times)}'
    if torque is not None and not has_torque:
        torque_text += ' (판정값만)'
    if surfaces:
        return torque_text
    if torque:
        torque_text += f' · 첫 로터 토크 불일치 +{(times[torque[0]]-start)/1000:g}ms'
    try:
        channels = [column(f'actuator_saturation[{k}]') for k in range(4)]
        if any(value not in (-2, -1, 0, 1, 2) for ch in channels for value in ch):
            raise ValueError('invalid allocation data')
        if torque:
            joint = sum({-2, 2} <= {ch[i] for ch in channels} for i in torque)
            torque_text += f' · 토크 불일치 중 상·하한 동시 {joint}행'
        if missed is None or axes is None:
            return f'추력 배분 미확인 · {torque_text}'
        lower = sum(any(ch[i] == -2 for ch in channels) for i in missed)
        per_channel = '/'.join(str(sum(int(ch[i] == -2) for i in missed)) for ch in channels)
        positive = sum(axes[2][i] > 0 for i in missed)
        negative = sum(axes[2][i] < 0 for i in missed)
    except (LookupError, TypeError, ValueError, OverflowError):
        return f'추력 배분 미확인 · {torque_text}'
    # 배분기와 모드의 발행 주기가 다르다. 50ms 경계와 회전익 복귀 시각은 제외한다.
    early = bisect_left(times, start+BACK_ENTRY_US)
    first_ms = (times[0]-start)/1000
    timing = f'천이 보고 후 첫 50ms 표본 {early}개 · 첫 기록 +{first_ms:g}ms · '
    if len(missed) > 1:
        first, last = ((stop-times[i])/SECOND for i in (missed[0], missed[-1]))
        timing += f'첫·마지막 추력 불일치 표본은 회전익 복귀 {first:.3f}초·{last:.3f}초 전 · '
    if missed:
        peak, lead = max((math.hypot(*(axis[i] for axis in axes)), stop-times[i]) for i in missed)
        timing += f'불일치 표본의 정규화 추력 잔차 최대 {peak:.6g} (복귀 {lead/SECOND:.3f}초 전) · '
    return (f'추력 배분 불일치 {len(missed)}/{len(times)}표본 · 출력 하한 동시 {lower}건 · '
            f'하한 동시 표본(채널 0~3) {per_channel} · '
            f'기체 Z 잔차 양수 {positive}건·음수 {negative}건 · {timing}{torque_text}')


def _motor_entry(data, start, stop, *, fw_start=None):
    """천이 보고와 같은 발행 시계를 쓴다. NaN 표본 사이의 지속 시간은 추정하지 않는다."""
    motors = data.get('actuator_motors')
    if motors is None:
        return ''
    status = data['vehicle_status']
    reports = zip(status['timestamp'], status.get('in_transition_mode', ()), status.get('in_transition_to_fw', ()))
    mode = next((int(t) for t, active, forward in reports
                 if start <= t < stop and active == 1 and forward == 0), None)
    delay = '미확인' if mode is None else f'+{(mode-start)/1000:g}ms'
    prefix = f' · FC 후방 천이 첫 표본 {delay} · 모터 명령 '
    try:
        times = _times(motors)
        channels = [motors[f'control[{i}]'] for i in range(4)]
        lo = bisect_left(times, start)
        end = bisect_left(times, stop, lo)
        hi = bisect_left(times, start+BACK_ENTRY_US, lo, end)
    except (LookupError, TypeError, ValueError, OverflowError):
        return prefix + '미확인'

    def window(left, right, *, entry=False):
        if left == right:
            return '첫 50ms 0행' if entry else '표본 없음'
        count, last = 0, None
        try:
            rows = zip(*(channel[left:right] for channel in channels))
            for i, values in enumerate(rows, left):
                if any(map(math.isinf, values)):
                    return '미확인'
                if any(map(math.isnan, values)):
                    count += 1
                    last = i
        except (TypeError, ValueError, OverflowError):
            return '미확인'
        if not entry:
            return f'NaN {count}/{right-left}행'
        text = f'첫 50ms {right-left}행 · NaN {count}행'
        if last is not None:
            after = f'+{(times[last+1]-start)/1000:g}ms' if last+1 < right else '미확인'
            text += f' · 마지막 +{(times[last]-start)/1000:g}ms · 이후 4채널 유한 {after}'
        if times[left] != start:
            text += f' · 첫 명령 표본 +{(times[left]-start)/1000:g}ms'
        return text

    before = '미확인' if fw_start is None else window(bisect_left(times, fw_start, 0, lo), lo)
    return (prefix + window(lo, hi, entry=True) + f' · 직전 고정익 {before}'
            f' · 진입 50ms부터 복귀 전 {window(hi, end)}')


def _transition_allocation(data, log, start, stop, warnings):
    allocation = '배분기 0 '+_allocation_summary(data.get(ALLOCATOR_TOPIC), start, stop, warnings)
    if log is None:
        return allocation
    # 테일시터의 두 번째 행렬은 조종면용이다. 로터의 추력·토크 건수에 합치지 않는다.
    surfaces = next((s.data for s in getattr(log, 'data_list', ())
                     if s.name == ALLOCATOR_TOPIC and s.multi_id == 1), None)
    key = 'CA_SV_CS_COUNT'
    count = getattr(log, 'initial_parameters', {}).get(key)
    unchanged = not any(t < stop and name == key and value != count
                        for t, name, value in getattr(log, 'changed_parameters', ()))
    label = f'조종면 설정 {count}개' if unchanged and type(count) is int and count >= 0 else '조종면 수 미확인'
    secondary = _allocation_summary(surfaces, start, stop, warnings, surfaces=True)
    return f'{allocation} · {label} · 배분기 1 {secondary}'


def _back_transition(data, arm, end, truth, estimate, warnings, *, log=None):
    """Compare one FW→back transition→MC sequence, never merge separate events."""
    unknown = '후방 천이 구간 미확인'
    try:
        vtol = data[VTOL_TOPIC]
        times = _times({'timestamp': vtol['timestamp'], 'state': vtol['vehicle_vtol_state']})
        rows = [(t, state) for t, state in zip(times, vtol['vehicle_vtol_state']) if arm <= t < end]
        indices = [i for i, (_, state) in enumerate(rows) if state == 2]
        if not indices:
            return ''
        lo, hi = indices[0], indices[-1]+1
        if (not lo or hi == len(rows) or hi-lo != len(indices)
                or rows[lo-1][1] != 4 or rows[hi][1] != 3
                or any(rows[i][0]-rows[i-1][0] > VTOL_MAX_GAP_US for i in range(lo, hi+1))):
            return unknown
        start, stop = rows[lo][0], rows[hi][0]
        allocation = _transition_allocation(data, log, start, stop, warnings)
        # Mode timestamps measure the reported interval, not aerodynamic trim.
        entry = lo-1
        while entry and rows[entry-1][1] == 4:
            entry -= 1
        duration = '미확인'
        fw_start = None
        if (entry and rows[entry-1][1] == 1
                and all(rows[i][0]-rows[i-1][0] <= VTOL_MAX_GAP_US for i in range(entry, lo))):
            fw_start = rows[entry][0]
            duration = f'{(start-fw_start)/SECOND:.3f}초'
        allocation += _motor_entry(data, start, stop, fw_start=fw_start)
        # Use the same peak window as the project log, including the transient
        # just after mode change. Both heights use the simulator peak time.
        def first_sample(stream, boundary):
            # 천이 전 측정이 뒤늦게 발행될 수 있다. 시각이 0인 SITL 기록은 발행 시각만 쓴다.
            i = bisect_left(stream['timestamp'], boundary)
            raw = stream.get('timestamp_sample', ())
            while i < len(raw) and 0 < raw[i] < boundary:
                i += 1
            return i

        stamps = truth['timestamp']

        def peak_time(i):
            samples = truth.get('timestamp_sample')
            return int(samples[i] if samples is not None and samples[i] else stamps[i])

        first = first_sample(truth, start)
        recovered = first_sample(truth, stop)
        transition_end = bisect_left(stamps, stop)
        # 중간에 모드가 끊기면 뒤에 들어온 호버 표본을 같은 구간으로 잇지 않는다.
        limit = stop+8*SECOND
        exit_mc = min(end, limit)
        last_mode = stop
        for t, state in rows[hi+1:]:
            if t >= exit_mc:
                break
            if t-last_mode > VTOL_MAX_GAP_US or state != 3:
                exit_mc = t
                break
            last_mode = t
        confirmed_until = min(exit_mc, last_mode+VTOL_MAX_GAP_US)
        window_end = min(stop+4*SECOND, confirmed_until)
        last = bisect_left(stamps, window_end)
        cutoff = '회전익 이탈로 관측 단축 · ' if exit_mc < min(stop+4*SECOND, end) else ''
        if confirmed_until < min(stop+4*SECOND, exit_mc):
            warnings.append('회전익 복귀 후 모드 기록 공백')
            cutoff = f'모드 기록 공백으로 관측 단축(복귀 후 {(window_end-stop)/SECOND:.3f}초 미만) · '
        if first >= transition_end:
            return unknown
        peak = min(range(first, last), key=truth['z'].__getitem__)
        rise = float(truth['z'][first])-float(truth['z'][peak])
        # A later descent cannot contribute to the climb to this peak.
        from_low = float(max(truth['z'][first:peak+1]))-float(truth['z'][peak])
        # Retain the original four-second metric. Report the following interval
        # separately because a later height change can include commanded motion.
        later = '복귀 4~8초 구간 미확인'
        after = bisect_left(stamps, limit)
        later_start = first_sample(truth, stop+4*SECOND)
        if limit <= confirmed_until and later_start < after and int(stamps[after-1]) >= limit-100_000:
            high = min(range(later_start, after), key=truth['z'].__getitem__)
            height = float(truth['z'][first])-float(truth['z'][high])
            delay = (peak_time(high)-stop)/SECOND
            later = f'복귀 4~8초 구간 최고 고도 변화 {height:+.3f} m (복귀 {delay:.3f}초 후)'
        drop = float(max(truth['z'][first:transition_end]))-float(truth['z'][first])
        at_mc = '미확인'
        if recovered < last:
            at_mc = f"{float(truth['z'][first])-float(truth['z'][recovered]):+.3f} m"
            recovery_gap_ms = (int(stamps[recovered])-stop)/1000
            if recovery_gap_ms:
                at_mc += f' (복귀 기준 표본 +{recovery_gap_ms:g}ms)'
        # 진입 표본 하나로는 속도 리셋을 알 수 없어 직전 표본과 축별로 비교한다.
        first_stamp = int(stamps[first])
        entry_gap_ms = (first_stamp-start)/1000
        baseline = f'진입 기준 표본 +{entry_gap_ms:g}ms · ' if entry_gap_ms else ''
        entry_speed = _peak_speed(truth, first_stamp, first_stamp+1)
        if (entry_speed is not None and first
                and truth['vxy_reset_counter'][first] != truth['vxy_reset_counter'][first-1]):
            entry_speed = None
        speed = '미확인' if entry_speed is None else f'{entry_speed:.2f} m/s'
        vertical = climb = '미확인'
        if {'vz', 'v_z_valid', 'vz_reset_counter'} <= truth.keys():
            vz, valid, resets = truth['vz'], truth['v_z_valid'], truth['vz_reset_counter']
            if (valid[first] == 1 and math.isfinite(vz[first])
                    and (not first or resets[first] == resets[first-1])):
                vertical = f"{-float(vz[first]):+.2f} m/s"
                if (set(valid[first:last]) == {1} and len(set(resets[first:last])) == 1
                        and all(map(math.isfinite, vz[first:last]))):
                    climb = f"{max(0., -float(min(vz[first:last]))):.2f} m/s"
        offset = peak_time(peak)-stop
        when = '시점'
        if offset:
            elapsed = '0.001초 미만' if abs(offset) < 1000 else f'{abs(offset)/SECOND:.3f}초'
            when = elapsed + (' 후' if offset > 0 else ' 전')
        # EKF도 같은 반열린 구간에서만 짝짓고, 하나의 표본으로 두 시각의 변화를 추정하지 않는다.
        ekf = estimate['timestamp']
        left = first_sample(estimate, start)
        inside = ekf[left:bisect_left(ekf, window_end)]
        delta = '미확인'

        def aligned(i, j):
            if abs(int(ekf[j])-int(stamps[i])) > MAX_SKEW_US:
                return False
            # 기본 SITL 기준 위치에는 원자료 시각이 없다. 있는 로그는 두 시계를 모두 대조한다.
            raw = truth.get('timestamp_sample')
            return (raw is None or not raw[i]
                    or abs(int(estimate['timestamp_sample'][j])-int(raw[i])) <= MAX_SKEW_US)

        if len(inside):
            a, b = (left+_closest(inside, int(stamps[i])) for i in (first, peak))
            if (first == peak or a < b) and aligned(first, a) and aligned(peak, b):
                change = float(estimate['z'][a])-float(estimate['z'][b])
                delta = f'{change:+.3f} m'
    except (LookupError, TypeError, ValueError, OverflowError):
        return unknown
    return (f'직전 고정익 모드 {duration} · 후방 천이 {(stop-start)/SECOND:.3f}초 · {baseline}'
            f'진입 수평속도 {speed} · 진입 수직속도 {vertical} · 최대 상승속도 {climb} · 최대 하강 {drop:.3f} m · '
            f'복귀 시 고도 변화 {at_mc} · {cutoff}후방 천이 상승 {rise:.3f} m · '
            f'저점부터 최고점까지 {from_low:.3f} m · '
            f'최고점은 회전익 복귀 {when} · 같은 시각 추정 변화 {delta} · {later} · {allocation}')


def _landing_requests(stream, arm, start, end):
    """Count recorded PX4 SITL mode requests, independently of vehicle_status."""
    if not stream or not {'timestamp', 'command', 'param2', 'param3'} <= stream.keys():
        return None
    # Multiple discrete commands can share a PX4 scheduler tick.
    times = stream['timestamp']
    if (not len(times) or any(len(stream[key]) != len(times) for key in ('command', 'param2', 'param3'))
            or any(t > u for t, u in pairwise(times))):
        return None
    # PX4 d6f12ad1c4f7 VehicleCommand.DO_SET_MODE and px4_custom_mode.h AUTO / LAND.
    requests = [int(t) for t, command, main, sub in zip(times, stream['command'], stream['param2'], stream['param3'])
                if arm <= t < end and (command, main, sub) == (176, 4, 6)]
    return len(requests), sum(t > start for t in requests), requests.count(start)


def _logger_warnings(log):
    # 시작 로그 일부만 ULog에 남을 수 있어 누락된 토픽의 총개수는 추정하지 않는다.
    messages = getattr(log, 'logged_messages', ())
    warnings = []
    prefix = '[logger] Too many subscriptions, failed to add:'
    failures = [msg.message[len(prefix):].split() for msg in messages if msg.message.startswith(prefix)]
    if failures:
        topics = sorted({f'{s[0]}[{s[1]}]' for s in failures
                         if len(s) == 2 and s[0].isidentifier() and s[1].isdecimal()})
        detail = ' (ULog에 남은 항목 '+', '.join(topics)+')' if topics else ''
        warnings.append('PX4 기록기 구독 한도 도달 · 일부 토픽 등록 실패'+detail)
    # 호스트에서 기다린 시간과 모의 시계의 표본 간격은 다르다.
    waits = [msg.timestamp for msg in messages if msg.message.startswith('[simulator_mavlink] poll timeout ')]
    if waits:
        warnings.append(f'SITL 통신 대기 시간 초과 {len(waits)}건 · 첫 기록 모의 시각 {min(waits)/SECOND:.3f}초')
    return warnings


def analyze(data, *, log=None):
    warnings = _logger_warnings(log)
    try:
        return _analyze(data, log, warnings)
    except ValueError as exc:
        # 판정 불가 사유와 이미 확인한 이상 신호를 함께 남긴다.
        if not warnings:
            raise
        raise ValueError(' · '.join([str(exc), *warnings])) from exc


def _analyze(data, log, warnings):
    status, land, estimate, truth = (data[name] for name in TOPICS)
    ts = _times(status, allow_repeated_status=True)
    repeated_status = sum(a == b for a, b in pairwise(ts))
    states = list(map(int, status['arming_state']))
    changes = [(t, s) for i, (t, s) in enumerate(zip(ts, states)) if not i or s != states[i-1]]
    sequence = [s for _, s in changes]
    if sequence not in ([DISARMED, ARMED], [DISARMED, ARMED, DISARMED]):
        raise ValueError('단일 시동·시동 해제 기록 미확인')
    arm = changes[1][0]
    end = changes[2][0] if len(changes) == 3 else None
    # 해제 전 기록이 끝나도 그때까지 각 주제에 남은 이상 신호는 보고한다.
    flight = slice(bisect_left(ts, arm), bisect_left(ts, end) if end is not None else None)
    tl = _times(land)
    if any(flag for t, flag in zip(tl, _flags(land, 'freefall')) if arm <= t and (end is None or t <= end)):
        warnings.append('자유낙하 신호')
    _collect_status_warnings(status, ts, arm, end, log, warnings)
    vtol = _vtol_samples(data.get(VTOL_TOPIC), arm, end, warnings, status, flight)
    if end is None:
        seen = AUTO_LAND in status['nav_state'][flight]
        raise ValueError('시동 해제 표본 없음 · 자동 착륙 모드 표본 ' + ('있음' if seen else '없음'))
    # 시동 직전과 해제 직후 첫 상태까지 포함해 경계에 걸친 공백을 놓치지 않는다.
    _coverage(ts[max(0, flight.start-1):flight.stop+1], arm, end, SECOND)
    # 고도·착륙의 검증 실패와 관계없이 시각이 확인된 배분 불일치 경고를 보존한다.
    airframe = _airframe(log, status, flight, end)
    transition = _back_transition(data, arm, end, truth, estimate, warnings, log=log) if airframe == '확인' else ''
    modes = [(t, mode) for t, mode in zip(ts, status['nav_state']) if arm <= t < end]
    start = next((t for t, mode in modes if mode == AUTO_LAND), None)
    if start is None or any(mode != AUTO_LAND for t, mode in modes if t > start):
        raise ValueError('연속 자동 착륙 구간 미확인')
    down = _flags(land, 'landed')
    before = bisect_left(tl, arm)
    # 시동 직전 마지막 지면 표본을 포함해 시동 경계에 걸친 공백도 확인한다.
    _coverage(tl[max(0, before-1):bisect_right(tl, end)], arm, end, 2*SECOND)
    if (not before or arm-tl[before-1] > 2*SECOND or not down[before-1]
            or any(not value for t, value in zip(tl, down) if arm-SECOND <= t <= arm)):
        raise ValueError('시동 전 지면 상태 미확인')
    events = [(t, value) for t, value in zip(tl, down) if arm <= t <= end]
    airborne = [t for t, landed in events if not landed]
    if not airborne or airborne[0] >= start or not events[-1][1]:
        raise ValueError('공중·착륙·시동 해제 순서 미확인')
    first_landed = next(t for t, down in events if down and t > airborne[0])
    landed = next(t for t, down in events if down and t > airborne[-1])

    estimated, _, _ = _heights(estimate, arm, start, end)
    reference, peak_height, above = _heights(truth, arm, start, end, ground_truth=True)
    # 기준 고도의 표본 유효성과 간격은 위에서 확인했다. VTOL 모드로 정지비행을 추정하지 않는다.
    preland_span = None
    if start - airborne[0] >= 5*SECOND:
        lo = bisect_left(truth['timestamp'], start - 5*SECOND)
        hi = bisect_left(truth['timestamp'], start)
        window = truth['z'][lo:hi]
        preland_span = float(max(window)) - float(min(window))
    tg, hg, _ = reference
    begin, stop = bisect_left(tg, start), bisect_left(tg, end)
    near = next((i for i in range(begin, stop) if abs(hg[i]) <= GROUND_BAND_M), None)
    if near is None or not any(h > GROUND_BAND_M for h in hg[begin:near]):
        raise ValueError('공중에서 시동 지면 높이까지 하강 미확인')
    # 착륙 신호는 실제 감속보다 늦을 수 있어 모의 기준 고도의 첫 지면 접근부터 따로 대조한다.
    forward = _compare(estimated, reference, start, end, tg[near])
    reverse = _compare(reference, estimated, start, end, tg[near])
    error, skew = max(forward[0], reverse[0]), max(forward[1], reverse[1])
    raw_skew = None if forward[2] is None else max(forward[2], reverse[2])/1000
    ground_error = max((x for x in (forward[3], reverse[3]) if x is not None), default=None)
    if not tg[near] <= first_landed <= landed < end:
        raise ValueError('지면 접근·착륙·시동 해제 순서 미확인')
    after_landing = hg[bisect_left(tg, landed):stop]
    if not after_landing:
        raise ValueError('착륙 후 시동 해제 전 지면 표본 없음')
    # 0.5 m는 과거 시험과 비교하는 관찰 기준이다. 비행 설정과 무관하다.
    # 지면 허용 구간을 한 표본 사이에 통과해 아래로 벗어날 수도 있다.
    entry = next(i for i in range(begin, near+1) if hg[i] <= GROUND_BAND_M)
    low = first = peak = entry
    rise = 0.
    for i in range(entry, stop):
        if hg[i] <= hg[low]:
            low = i
        elif hg[i]-hg[low] > rise:
            rise = hg[i]-hg[low]
            first, peak = low, i
    estimate_change = None
    if rise > GROUND_BAND_M:
        # 같은 표본 하나 또는 해제 경계 표본으로는 상승 중 추정치의 방향을 판정하지 않는다.
        times, heights, _ = estimated
        a, b = _closest(times, tg[first]), _closest(times, tg[peak])
        if a < b and start <= times[a] and times[b] < end:
            estimate_change = heights[b]-heights[a]
    displacement, max_landed, radius = _displacements(truth, arm, landed, end, warnings)
    if max_landed is not None and max_landed > DISPLACEMENT_LIMIT_M:
        warnings.append(f'착륙 후 수평 이격 기준 초과({DISPLACEMENT_LIMIT_M:g} m)')
    altitude_error = error > ALTITUDE_ERROR_M
    if altitude_error:
        warnings.append('고도 차이')
    # 작은 재상승은 기존 고도 경고의 방향만 설명하고 경고 기준은 바꾸지 않는다.
    if estimate_change is not None and (estimate_change < 0 and rise > RISE_WARNING_M
                                       or estimate_change < -GROUND_BAND_M and altitude_error):
        warnings.append('재상승 중 추정 고도 하강')
    elif rise > RISE_WARNING_M:
        warnings.append('재상승')
    if hg[low] < -GROUND_BAND_M:
        warnings.append('기준 고도가 시동 지면 아래')
    if any(abs(height) > GROUND_BAND_M for height in after_landing):
        warnings.append('착륙 후 지면 높이 불일치')
    if first_landed != landed:
        warnings.append('착륙 신호 해제')
    return Landing((landed-start)/SECOND, (end-start)/SECOND, error, rise,
                   skew/1000, ' · '.join(warnings), peak_height_m=peak_height,
                   landed_flag_clear_s=(airborne[0]-arm)/SECOND, first_above_ground_s=above,
                   repeated_status=repeated_status, airframe=airframe, vtol=vtol, sample_skew_ms=raw_skew,
                   preland_span_m=preland_span, displacement_m=displacement, estimate_change_m=estimate_change,
                   max_landed_displacement_m=max_landed, max_flight_radius_m=radius,
                   peak_horizontal_speed_m_s=_peak_speed(truth, arm, end), ground_error_m=ground_error,
                   back_transition=transition, airborne_cycle=_airborne_cycle(data.get(VTOL_TOPIC), airborne[0], first_landed),
                   landing_requests=_landing_requests(data.get('vehicle_command'), arm, start, end),
                   prearm_alignment_s=_prearm_alignment(data.get('estimator_status_flags'), arm))


def read_log(log):
    if log.msg_info_dict.get('ver_hw') != 'PX4_SITL':
        raise ValueError('PX4 SITL 기록만 지원')
    if log.file_corruption or log.dropouts:
        raise ValueError(' · '.join(['로그 손상 또는 누락 표식', *_logger_warnings(log)]))
    data = {}
    for name in (*TOPICS, *OPTIONAL_TOPICS):
        try:
            data[name] = log.get_dataset(name).data
        except (LookupError, ValueError) as exc:
            if name in OPTIONAL_TOPICS:
                continue
            raise ValueError(' · '.join([f'{name} 자료 없음', *_logger_warnings(log)])) from exc
    return analyze(data, log=log)


def _open_ulog(path):
    from pyulog import ULog
    if not path.is_file() or path.suffix != '.ulg':
        raise ValueError('ULog 파일 확인 필요')
    with path.open('rb') as stream:
        return ULog(stream, message_name_filter_list=[*TOPICS, *OPTIONAL_TOPICS])


def load_log(path):
    return read_log(_open_ulog(path))


def _same_run(paths):
    """종료 직후 실행기가 넘긴 전용 디렉터리의 단일 ULog만 연결한다."""
    if len(paths) != 2:
        return False
    try:
        log, mission = sorted((p.resolve(strict=True) for p in paths), key=Path.is_dir)
    except (OSError, RuntimeError):
        return False
    root = mission.parent
    return (log.is_file() and mission.is_dir() and mission.name == 'mission'
            and root.name.startswith('px4_balloon_')
            and list(root.glob('px4_rootfs_*/log/*/*.ulg')) == [log])


def _ros_elapsed(end, start):
    """JSON 초 단위 시각을 ROS의 정수 나노초로 복원한 뒤 간격을 잰다."""
    return (round(end*1e9)-round(start*1e9))/1e9


def _in_ros_interval(stamp, start, end):
    """두 경계 시각을 모두 포함한다."""
    return round(start*1e9) <= round(stamp*1e9) <= round(end*1e9)


def _ros_time_us(stamp):
    """관제 사건을 ULog 단위로 바꾸되 경계의 1ns 차이도 보존한다."""
    return round(stamp*1e9)/1000


def _check_crossing(gate, checkpoint, samples):
    """교차 부근의 측정점에서 실행 당시의 선분과 속력을 복원한다."""
    from jol_perception.static_flight_core import checkpoint_crossing

    if not samples or not isinstance(gate,dict) or gate.get('center_source')!='locked_sensor_estimate':
        raise ValueError('검사면 원시 표본 또는 센서 기준 누락')
    # 일반 선분 계산기는 반경 생략 시 점으로 본다. 기체의 통과 기록에는 치수가 필요하다.
    if any(not _finite(gate.get(k)) or gate[k] <= 0 for k in ('width_m', 'height_m', 'body_radius_m')):
        raise ValueError('검사면 치수 또는 기체 반경 누락·오류')
    # The historical right_world field stores +Z cross forward (left in ENU).
    # Orthogonality alone accepts reflected axes and a matching sign reversal.
    normal, lateral, up = (gate.get(k) for k in ('normal_world', 'right_world', 'up_world'))
    if (not all(map(_xyz, (normal, lateral, up))) or abs(normal[2]) > 1e-8
            or math.dist(up, (0., 0., 1.)) > 1e-8
            or math.dist(lateral, (-normal[1], normal[0], 0.)) > 1e-8):
        raise ValueError('검사면 축 방향 불일치')
    a = samples[0]
    plane = None
    for b in samples[1:]:
        dt = _ros_elapsed(b['own_stamp'], a['own_stamp'])
        if dt == 0 or plane and _ros_elapsed(b['own_stamp'], plane['own_stamp']) == 0:
            continue
        observed = (_ros_elapsed(plane['own_stamp'], a['own_stamp'])/dt, plane['position']) if plane else None
        crossing = checkpoint_crossing(gate, a['position'], b['position'], plane_sample=observed)
        if not crossing['valid'] or dt > .3:
            raise ValueError('검사면 원시 표본 간격 또는 위치 도약')
        if crossing['crossed']:
            break
        if abs(crossing['current_plane_distance_m']) < 1e-10:
            if plane:
                raise ValueError('검사면 원시 표본의 교차 시각 불명확')
            plane = b
        else:
            a, plane = b, None
    else:
        raise ValueError('검사면 원시 표본 교차 미확인')
    # 예전 요약에는 선분 정보가 없다. 기록한 경우에는 양 끝과 교차점까지 한 묶음으로 대조한다.
    segment = ('fraction', 'previous_plane_distance_m', 'current_plane_distance_m', 'measured_segment_length_m')
    if 'intersection_world' in checkpoint or any(k in checkpoint for k in segment):
        point = checkpoint.get('intersection_world')
        if (not _xyz(point) or math.dist(point, crossing['intersection_world']) > 1e-6
                or any(not _finite(checkpoint.get(k)) or abs(checkpoint[k]-crossing[k]) > 1e-6 for k in segment)):
            raise ValueError('검사면 교차 선분 누락 또는 원시 표본과 불일치')
    fraction = crossing['fraction']
    # 실행기와 같은 순서로 보간한 뒤 고정익 구간 판정과 같은 ns 단위로 비교한다.
    stamp = plane['own_stamp'] if plane else a['own_stamp']+fraction*(b['own_stamp']-a['own_stamp'])
    speed = (math.hypot(*plane['velocity']) if plane else
             math.hypot(*(v0+fraction*(v1-v0) for v0,v1 in zip(a['velocity'],b['velocity']))))
    values = dict(speed_m_s=speed,
                  lateral_offset_m=crossing['lateral_offset_m'],vertical_offset_m=crossing['vertical_offset_m'])
    if (_ros_elapsed(stamp, checkpoint['stamp']) != 0
            or crossing['passed'] != (checkpoint['outcome']=='passed')
            or any(checkpoint.get(k) is not crossing[k] for k in ('valid','crossed','passed','missed'))
            or any(not math.isclose(value,checkpoint[k],abs_tol=1e-6,rel_tol=0.) for k,value in values.items())):
        raise ValueError('검사면 원시 표본과 보고값 불일치')
    return b['stamp']  # 반대편 위치를 처음 확인한 관제 주기


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _xyz(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_finite, value))


def _check_crossing_clock(plan, samples, decision_stamp):
    """검사면 부근의 명령과 측정 시점 기준점을 각각 같은 경로에서 복원한다."""
    if plan.get('reference_clock_policy') != 'measured_EKF_path_progress' or 'segments' not in plan:
        return
    from jol_perception.observation_path import sample_plan

    duration = plan.get('duration_s')
    stamps, clocks, commands = [], [], []
    feedback_at = {}

    def append_command(row):
        command, feedback = row.get('reference_time_s'), row.get('trajectory_time_s')
        if (not _finite(duration) or not _finite(command) or not _finite(feedback)
                or not 0 <= feedback <= command <= duration or clocks and command < clocks[-1]):
            raise ValueError('검사면 경로 시각 누락·역행 또는 범위 오류')
        stamps.append(round(row['stamp']*1e9))
        clocks.append(command)
        # 창 앞쪽에 필요한 지령이 없으면 외삽하지 않는다.
        own = round(row['own_stamp']*1e9)
        if abs(feedback_at.setdefault(own, feedback)-feedback) > 1e-9:
            raise ValueError('검사면 경로 시각이 같은 측정에서 변경됨')
        if own >= stamps[0]:
            i = bisect_left(stamps, own)
            expected = clocks[i]
            if stamps[i] != own:
                fraction = (own-stamps[i-1])/(stamps[i]-stamps[i-1])
                expected = clocks[i-1]+fraction*(clocks[i]-clocks[i-1])
            if abs(expected-feedback) > 1e-9:
                raise ValueError('검사면 경로 시각과 측정 시각 보간 불일치')
        sample = sample_plan(plan, command)
        for key in ('position', 'velocity', 'acceleration'):
            value = row.get('desired_'+key)
            if not _xyz(value) or math.dist(value, sample[key]) > 1e-6:
                raise ValueError('검사면 경로와 관제 명령 불일치')
        reference = sample if command == feedback else sample_plan(plan, feedback)
        if math.dist(row['desired_position_at_feedback_stamp'], reference['position']) > 1e-6:
            raise ValueError('검사면 경로와 측정 시점 기준 위치 불일치')
        commands.append(row)

    for row in samples:
        tracking = row.get('phase') == 'spline_tracking'
        if row['stamp'] > decision_stamp:
            # 모의 교차가 EKF 판정보다 늦으면 같은 추종 구간에서만 보간을 연장한다.
            if not tracking or not stamps or round(row['stamp']*1e9)-stamps[-1] > COMMAND_MAX_GAP_NS:
                break
            try:
                append_command(row)
            except ValueError:
                # 판정 이후의 보조 표본 오류는 앞서 검증한 지령과 판정에 영향을 주지 않는다.
                break
        elif tracking:
            append_command(row)
        else:
            stamps.clear()
            clocks.clear()
            commands.clear()
            feedback_at.clear()
    return stamps[:len(commands)], commands


def _planned_crossing_speed(plan):
    """경로 시계 기준의 계획 교차점을 곡선에서 복원한다."""
    from jol_perception.observation_path import sample_plan

    gate = plan['gate']
    keys = ('planned_crossing_time_s', 'planned_crossing_world', 'planned_crossing_speed_m_s')
    if plan.get('target_is_pass_through_gate') is not True and not any(k in gate for k in keys):
        return None
    t, point, speed = (gate.get(k) for k in keys)
    if not (_finite(t) and _finite(plan.get('duration_s')) and 0 < t < plan['duration_s']
            and _xyz(point) and _finite(speed) and speed >= 0):
        raise ValueError('계획 교차 시각·위치·속력 누락 또는 오류')
    sample = sample_plan(plan, t)
    if (not _xyz(sample['position']) or not _xyz(sample['velocity'])
            or math.dist(point, gate['center_world']) > 1e-6
            or math.dist(point, sample['position']) > 1e-6
            or abs(speed - math.hypot(*sample['velocity'])) > 1e-6):
        raise ValueError('계획 교차 위치·속력과 경로 곡선 불일치')
    if sum(v*n for v,n in zip(sample['velocity'], gate['normal_world'])) <= 0:
        raise ValueError('계획 교차 방향이 검사면 정방향과 불일치')
    return speed


def _check_exit_plan(plan):
    """현재 SITL의 검사면 기준 출구와 실제로 기록된 경로 끝점을 대조한다."""
    gate = plan['gate']
    if not any(k in gate for k in ('exit_distance_m', 'hold_world', 'orientation_source')):
        return  # 이전 형식에는 출구를 독립적으로 복원할 정보가 없다.
    distance, hold, goal = gate.get('exit_distance_m'), gate.get('hold_world'), plan.get('goal')
    center, normal = gate['center_world'], gate['normal_world']
    dx, dy = (center[i]-plan['home'][i] for i in (0, 1))
    length = math.hypot(dx, dy)
    if (not _finite(distance) or distance <= 0 or not _xyz(hold) or not _xyz(goal)
            or not length or math.dist(normal, (dx/length, dy/length, 0.)) > 1e-8
            or math.dist(hold, goal) > 1e-6
            or math.dist(goal, [c+distance*n for c,n in zip(center,normal)]) > 1e-6):
        raise ValueError('검사면 방향·출구 거리·정지점 불일치')
    segments = plan.get('segments')
    if not isinstance(segments, list) or not segments or not isinstance(segments[-1], dict):
        raise ValueError('출구 경로 누락')
    points = segments[-1].get('control_points')
    if (not isinstance(points, list) or not points or not _xyz(points[-1])
            or math.dist(points[-1], goal) > 1e-6):
        raise ValueError('출구 경로 끝점 불일치')


def _braking_speed(plan, report, sampled_peak, truth, requested, takeoff, end, *, speed_at_peak):
    """감속 거리의 속도 가정을 관제 기록과 같은 실행의 모의 수평속도로 각각 대조한다."""
    check = report.get('braking_speed_check')
    dynamics = plan.get('dynamics_validation', {})
    if not isinstance(dynamics, dict):
        return '감속 가정 속도 미확인', False
    reserve = dynamics.get('post_gate_reserve')
    if reserve is None and check is None:
        return '', True  # 이 검사가 없는 과거 경로
    assumed = reserve.get('speed_m_s') if isinstance(reserve, dict) else None
    if not _finite(assumed) or assumed <= 0:
        return '감속 가정 속도 미확인', False
    parts = [f'감속 가정 {assumed:.3f} m/s']
    valid = False
    if not isinstance(check, dict):
        parts.append('관제 미확인')
    else:
        peak, stamp = check.get('peak_horizontal_m_s'), check.get('peak_own_stamp')
        gap = check.get('coverage_gap')
        # 관제는 발행 주기 사이의 측정값도 본다. 저장한 표본의 최댓값은 하한이다.
        if (not _finite(check.get('assumed_m_s')) or check['assumed_m_s'] != assumed
                or not _finite(peak) or peak < sampled_peak or not _finite(stamp)
                or (speed_at_peak is not None and peak != speed_at_peak)
                or requested is None or requested < 0 or _ros_elapsed(requested, takeoff) > 0
                or _ros_elapsed(stamp, requested) <= 0 or _ros_elapsed(end, stamp) < 0 or type(gap) is not bool):
            parts.append('관제 기록 불일치')
        elif peak > assumed:
            parts.append(f'관제 초과 {peak:.3f} m/s')
        elif gap:
            parts.append('관제 공백')
        elif check.get('exceeded') is not False:
            parts.append('관제 기록 불일치')
        else:
            parts.append(f'관제 최고 {peak:.3f} m/s')
            valid = True
    if truth is not None:
        start_us, stop_us = _ros_time_us(takeoff), _ros_time_us(end)
        times = truth.get('timestamp', ())
        try:
            _coverage(times[bisect_left(times, start_us):bisect_left(times, stop_us)], start_us, stop_us, 100_000)
            peak = _peak_speed(truth, start_us, stop_us)
        except ValueError:
            peak = None
        if peak is None:
            parts.append('모의 미확인')
            valid = False
        elif peak > assumed:
            parts.append(f'모의 초과 {peak:.3f} m/s')
            valid = False
        else:
            parts.append(f'모의 최고 {peak:.3f} m/s')
    return ' · '.join(parts), valid


def _check_fc_state(row, previous, number):
    """FC 상태 시각과 시동 순서를 확인하고 보고용 경과 시간을 반환한다."""
    now = row['stamp']
    for key, limit in (('controller_stamp', .3), ('fcu_state_stamp', 2.)):
        stamp = row.get(key)
        if (not _finite(stamp) or not 0 <= _ros_elapsed(now, stamp) <= limit
                or previous is not None and _ros_elapsed(stamp, previous[key]) < 0):
            raise ValueError(f'{number}행 FC 상태 시각 오류 · {key}')
    if type(row.get('armed')) is not bool:
        raise ValueError(f'{number}행 시동 상태 미확인')
    if previous and previous['armed'] != row['armed']:
        if _ros_elapsed(row['fcu_state_stamp'], previous['fcu_state_stamp']) == 0:
            raise ValueError(f'{number}행 같은 FC 시각에 시동 상태 변경')
        if row['armed']:
            raise ValueError(f'{number}행 시동 해제 후 재시동 · 단일 비행 확인 필요')
    return _ros_elapsed(now, row['fcu_state_stamp'])


def _check_attitude(row, number):
    """MAVROS 어댑터가 보낸 xyzw와 같은 시각의 기체 +Z축을 대조한다."""
    q, axis = row.get('attitude_quaternion_world'), row.get('nose_axis_world')
    if q is not None and not (isinstance(q, list) and len(q) == 4 and all(map(_finite, q))
                              and abs(math.hypot(*q)-1.) <= 1e-6):
        raise ValueError(f'{number}행 자세 쿼터니언 오류')
    if axis is not None and not _xyz(axis):
        raise ValueError(f'{number}행 기수축 오류')
    if q is None or axis is None:
        return False  # 과거 자동 귀환 기록에는 자세가 없다.
    x, y, z, w = q
    expected = (2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y))
    if math.dist(expected, axis) > 1e-6:
        raise ValueError(f'{number}행 자세와 기수축 불일치')
    return True


def _check_camera_source(snapshot, report, plan, events, takeoff):
    """Cross-check the frozen observation, never query scenario coordinates."""
    from jol_perception.static_flight_core import valid_estimate

    locks = [e.get('stamp') for e in events
             if e.get('phase') == 'locked' and e.get('reason', '') == '']
    if not locks or not _finite(locks[-1]) or locks[-1] <= 0 or _ros_elapsed(takeoff, locks[-1]) < 0:
        raise ValueError('좌표 락 시각 미확인')
    estimate = snapshot.get('estimate') if isinstance(snapshot, dict) else None
    if not isinstance(estimate, dict):
        raise ValueError('카메라 관측 자료 없음')
    controller = snapshot.get('controller')
    if (not isinstance(controller, dict) or controller.get('simulation_only') is not True
            or controller.get('own_pose_source') != 'mavros_px4_ekf'
            or controller.get('feedback_source') != 'mavros_px4_ekf'
            or report.get('own_pose_source') != 'mavros_px4_ekf'
            or report['checkpoint'].get('source') != 'mavros_px4_ekf_segment_plane_intersection'):
        raise ValueError('기체 위치 출처와 PX4 SITL 추정 기록 대조 실패')
    if (plan.get('contact_valid') is not False or report.get('contact_valid') is not False
            or type(plan.get('coarse_range_experiment')) is not bool
            or report.get('coarse_range_experiment') is not plan['coarse_range_experiment']):
        raise ValueError('비접촉 거리 추정 조건 누락 또는 불일치')
    evidence = estimate.get('evidence')
    stamp = estimate.get('stamp')
    variance = 25. if report.get('coarse_range_experiment') is True else .25
    if (report.get('target_source') != 'camera_monocular_size'
            or estimate.get('source') != report['target_source']
            or not _finite(stamp) or stamp <= 0
            or not valid_estimate(estimate, locks[-1], max_variance=variance)
            or not _xyz(estimate.get('position'))
            or estimate['position'] != plan['gate']['center_world']
            or not isinstance(evidence, dict) or evidence.get('ground_truth_used') is not False
            or evidence.get('lidar_used') is not False
            or any(not _finite(evidence.get(k)) or abs(evidence[k]-stamp) > 1e-6
                   for k in ('camera_tf_stamp','image_source_stamp','exposure_stamp'))):
        raise ValueError('카메라 관측 출처·시각·검사면 중심 대조 실패')
    # The preview may be prepared later than the lock. Its home is the
    # recorded preview pose, not the subsequently sampled launch position.
    own = snapshot.get('own')
    target_id = estimate.get('target_id', 1)
    if (plan.get('source') != estimate['source'] or plan.get('frame_id') != estimate['frame_id']
            or not _finite(plan.get('stamp')) or not _in_ros_interval(plan['stamp'], locks[-1], takeoff)
            or type(plan.get('target_id')) is not type(target_id) or plan['target_id'] != target_id
            or not _xyz(plan.get('target_world')) or plan['target_world'] != estimate['position']
            or not isinstance(own, dict) or not _xyz(own.get('position'))
            or not _xyz(plan.get('home')) or plan['home'] != own['position']):
        raise ValueError('경로 출처·좌표계·시각 또는 원본 위치 불일치')


def _reference_position(world, truth, takeoff, until=None):
    """종료된 SITL의 검사면과 출구에 동일한 월드 원점을 적용한다."""
    import xml.etree.ElementTree as ET

    if not truth:
        return None
    try:
        # 실행기가 기록한 월드와 같은 바이트에서만 기체 원점을 읽는다.
        launch, = (world.parent/'ros_log').glob('*/launch.log')
        with launch.open(errors='replace') as stream:
            model, = (line.strip() for line in stream if '[launch.user]: SITL 모델 입력 ' in line)
        content = world.read_bytes()
        if model.split()[-1] != 'world_sha256='+hashlib.sha256(content).hexdigest():
            return None
        pose, = ET.fromstring(content).findall("./world/model[@name='stl_pacer_quad']/pose")
        home = list(map(float, (pose.text or '').split()[:3]))
    except (OSError, ET.ParseError, ValueError):
        return None
    if not _xyz(home):
        return None
    try:
        times = _times(truth)
        end = _ros_time_us(takeoff)
        start = end-SECOND
        lo, hi = bisect_left(times, start), bisect_left(times, end)
        _coverage(times[lo:hi], start, end, 2*MAX_SKEW_US)
    except (KeyError, ValueError):
        return None
    stop = len(times) if until is None else bisect_right(times, _ros_time_us(until))
    spacing = _position_spacing(truth, lo, stop, include_z=True)
    if spacing is None or spacing >= EXIT_DISTANCE_M:
        return None
    # PX4 모의 지역 위치는 NED, 이 월드의 동·북·상은 각각 +X·+Y·+Z다.
    axes = (('y', 1.), ('x', 1.), ('z', -1.))
    base = [median(map(float, truth[key][lo:hi])) for key, _ in axes]
    def position(i):
        return [h+sign*(float(truth[key][i])-origin)
                for h, origin, (key, sign) in zip(home, base, axes)]
    return position


def _vector_at(vector, times, stamp, *, until=None):
    """같은 실행의 인접 표본만 보간하고 사건 뒤의 표본은 쓰지 않는다."""
    return _interpolate_vector(vector, times, _ros_time_us(stamp), max_gap=2*MAX_SKEW_US,
                               until=None if until is None else _ros_time_us(until))


def _interpolate_vector(vector, times, t, *, max_gap, until=None):
    """시간과 간격은 모두 호출부의 정수 단위로 비교한다."""
    i = bisect_left(times, t)
    if i == len(times) or (until is not None and int(times[i]) > until):
        return None
    point = vector(i)
    if times[i] != t:
        if not i or int(times[i])-int(times[i-1]) > max_gap:
            return None
        fraction = (t-int(times[i-1]))/(int(times[i])-int(times[i-1]))
        point = [a+fraction*(b-a) for a,b in zip(vector(i-1),point)]
    return point if _xyz(point) else None


def _command_speed(window, stamp):
    """관제 주기 시작 시각 기준이다. 실제 MAVROS 전송 시각은 별도 계측한다."""
    ticks, commands = window
    point = _interpolate_vector(lambda i: commands[i]['desired_velocity'], ticks, round(stamp*1e9),
                                max_gap=COMMAND_MAX_GAP_NS)
    return math.hypot(*point) if point is not None else None


def _transition_lateral_change(position, truth, axis, front, fw):
    """전방 천이 시작과 고정익 진입 시각에 맞춘 모의 위치의 횡변위."""
    window = _reference_window(truth, _ros_time_us(front), _ros_time_us(fw))
    if window is None:
        return None
    left, times = window
    offsets = []
    for stamp in (front, fw):
        point = _vector_at(lambda i: position(left+i), times, stamp)
        if point is None:
            return None
        offsets.append(sum(v*n for v,n in zip(point,axis)))
    return offsets[1]-offsets[0]


def _velocity_available(truth, window, *, exact_start=False):
    # 사건과 첫 표본이 겹칠 때만 직전 카운터까지 본다. 유효도는 사용한 표본에만 적용한다.
    resets = slice(window.start-1, window.stop) if exact_start and window.start > 0 else window
    return (all(k in truth and all(map(math.isfinite, truth[k][window])) for k in ('vx','vy','vz'))
            and all(set(truth.get(k, ())[window]) == {1} for k in ('v_xy_valid', 'v_z_valid'))
            and all(len(set(truth.get(k, ())[resets])) == 1 for k in ('vxy_reset_counter','vz_reset_counter')))


def _reference_times(truth):
    """기본 SITL처럼 원측정 시각이 없거나 모두 0일 때만 발행 시각을 쓴다."""
    published = truth.get('timestamp', ())
    raw = truth.get('timestamp_sample')
    if raw is not None and len(raw) != len(published):
        return None
    return raw if raw is not None and any(raw) else published


def _reference_window(truth, start, end):
    """보간에 필요한 시작 인덱스와 측정 시각(µs)을 반환한다."""
    published = truth.get('timestamp', ())
    times = _reference_times(truth)
    if times is None:
        return None
    left = max(0, bisect_right(published, start)-1)
    right = bisect_left(published, end)
    # 끝 시각에 발행된 표본이 더 일찍 측정됐다면 다음 측정까지 필요하다.
    while right < len(times) and 0 < times[right] < end:
        right += 1
    if right >= len(times) or left > right or times[left] > start:
        return None

    def continuous(stamps):
        return all(0 < int(b)-int(a) <= 2*MAX_SKEW_US for a, b in pairwise(stamps))

    stamps = published[left:right+1]
    if not continuous(stamps):
        return None
    if times is not published:
        samples = times[left:right+1]
        if not continuous(samples) or any(s <= 0 or not 0 <= int(t)-int(s) <= MAX_SKEW_US
                                          for t, s in zip(stamps, samples)):
            return None
        left = bisect_right(times, start, left, right+1)-1
    return left, times[left:right+1]


def _front_transition_speeds(truth, front, fw):
    """전방 천이 시작과 고정익 진입에서 각각 지면 기준 속도 벡터를 보간한다."""
    start_us = _ros_time_us(front)
    window = _reference_window(truth, start_us, _ros_time_us(fw))
    if window is None:
        return '미확인'
    left, times = window
    if not _velocity_available(truth, slice(left, left+len(times)), exact_start=times[0] == start_us):
        return '미확인'

    def velocity(i):
        return [float(truth[k][left+i]) for k in ('vx', 'vy', 'vz')]

    start = _vector_at(velocity, times, front)
    end = _vector_at(velocity, times, fw)
    if start is None or end is None:
        return '미확인'
    return f'{math.hypot(*start):.3f} → {math.hypot(*end):.3f} m/s'


def _reference_crossing(position, truth, gate, takeoff, stamp):
    from jol_perception.static_flight_core import checkpoint_crossing

    published = truth['timestamp']
    times = _reference_times(truth)
    if times is None:
        return None
    # 측정과 발행이 모두 관제 교차 전후 300ms 안에 있는 표본만 쓴다.
    start = _ros_time_us(max(takeoff, stamp-.3))
    first = bisect_left(published, start)
    end = bisect_right(published, _ros_time_us(stamp+.3))
    previous = before = None
    for i in range(first, end):
        if times is not published and (times[i] <= 0 or not 0 <= int(published[i])-int(times[i]) <= MAX_SKEW_US):
            return None
        if previous is None and times[i] < start:
            continue
        point = position(i)
        if previous is not None:
            if (not 0 < int(times[i])-int(times[i-1]) <= 2*MAX_SKEW_US
                    or not 0 < int(published[i])-int(published[i-1]) <= 2*MAX_SKEW_US):
                return None
            observed = None
            if i-before == 2:
                fraction = int(times[i-1]-times[before])/int(times[i]-times[before])
                observed = (fraction, position(i-1))
            crossing = checkpoint_crossing(gate, previous, point, plane_sample=observed)
            if not crossing['valid']:
                return None
            if crossing['crossed']:
                # 양쪽 표본으로 진행 방향을 확인하되 면 위의 실제 표본을 보간으로 덮지 않는다.
                if i-before == 2:
                    left = right = before+1
                    fraction = 0.
                else:
                    left, right = before, i
                    fraction = crossing['fraction']
                elapsed = int(times[right])-int(times[left])
                crossing_us = int(times[left]) + fraction*elapsed
                speed = None
                if (elapsed <= 2*MAX_SKEW_US
                        and _velocity_available(truth, slice(left, right+1), exact_start=left == right)):
                    # 위치 교차와 같은 선분에서 성분을 먼저 보간한 뒤 크기를 구한다.
                    velocity = [(1.-fraction)*float(truth[k][left])+fraction*float(truth[k][right])
                                for k in ('vx','vy','vz')]
                    if all(map(math.isfinite, velocity)):
                        speed = math.hypot(*velocity)
                return dict(crossing, stamp=crossing_us/SECOND, speed_m_s=speed)
            if abs(crossing['current_plane_distance_m']) < 1e-10:
                if observed is not None:
                    return None  # 면에 머물렀다면 이후에 물러나도 첫 교차 시각은 불명확하다.
                continue
        previous, before = point, i
    return None


def _exit_motion(position, truth, goal, first, end, start_us, stop_us):
    """첫 판정과 이후 관측 양쪽에 같은 표본 간격과 속도 유효성 기준을 적용한다."""
    window = slice(first, end)
    if end-first < 2 or not _velocity_available(truth, window):
        return None
    stamps = list(map(int, truth['timestamp'][window]))
    try:
        _coverage(stamps, start_us, stop_us, 2*MAX_SKEW_US)
    except ValueError:
        return None
    motion = []
    for i, stamp in enumerate(stamps, first):
        distance = math.dist(position(i), goal)
        speed = math.hypot(truth['vx'][i], truth['vy'][i], truth['vz'][i])
        if not (math.isfinite(distance) and math.isfinite(speed)):
            return None
        motion.append((stamp, distance, speed))
    return motion


def _exit_overrun(position, times, goal, normal, crossing, arrival):
    """모의 검사면 교차부터 첫 도달까지 출구면을 진행 방향으로 넘은 최대 거리."""
    start, stop = _ros_time_us(crossing), _ros_time_us(arrival)
    first, end = bisect_left(times, start), bisect_right(times, stop)
    try:
        _coverage(times[first:end], start, stop, 2*MAX_SKEW_US)
    except ValueError:
        return None
    peak = max(sum((p-g)*n for p,g,n in zip(position(i),goal,normal)) for i in range(first,end))
    return peak if peak > 1e-10 else 0.  # 검사면과 같은 평면상 반올림 오차


def _reference_stop(position, truth, goal, arrival, mc_since):
    """도달 시각을 넘기지 않는 마지막 1초 이상의 모의 위치·속도 표본을 읽는다."""
    if not _xyz(goal):
        return None
    times = truth['timestamp']
    stop = _ros_time_us(arrival)
    end = bisect_right(times, stop)
    if end == 0:
        return None
    first = bisect_left(times, int(times[end-1])-SECOND)-1
    if first < 0 or int(times[first]) < _ros_time_us(mc_since):
        return None
    motion = _exit_motion(position, truth, goal, first, end, int(times[first]), stop)
    if not motion:
        return None
    return max(d for _, d, _ in motion), max(v for _, _, v in motion)


def _post_arrival_hold(position, truth, goal, arrival, request):
    """귀환 요청 시각을 제외하고 최장·마지막 연속 시간과 전 구간 충족 여부를 구한다."""
    times = truth['timestamp']
    start, stop = _ros_time_us(arrival), _ros_time_us(request)
    first, end = bisect_left(times, start), bisect_left(times, stop)
    # 첫 정지의 마지막 표본까지 겹쳐 검사해 경계에서의 좌표 재설정도 구분한다.
    boundary = bisect_right(times, start)-1
    if boundary < 0:
        return None
    spacing = _position_spacing(truth, boundary, end, include_z=True)
    if spacing is None or spacing >= EXIT_DISTANCE_M:
        return None
    motion = _exit_motion(position, truth, goal, first, end, start, stop)
    if not motion:
        return None
    # 사건이 두 표본 사이면 양쪽 구간을 따로 검사할 때 공백과 속도 재설정을 놓칠 수 있다.
    if motion[0][0] > start and (first == 0 or motion[0][0]-int(times[first-1]) > 2*MAX_SKEW_US
                                  or not _velocity_available(truth, slice(first-1, first+1))):
        return None
    since = None
    longest = 0
    for stamp, distance, speed in motion:
        if distance >= EXIT_DISTANCE_M or speed >= EXIT_SPEED_M_S:
            since = None
            continue
        if since is None:
            since = stamp
        longest = max(longest, stamp-since)
    tail = None if since is None else (motion[-1][0]-since)/SECOND
    return longest/SECOND, tail, since == motion[0][0]


def _exit_value(value, limit):
    """경계로 반올림되는 값은 실제 비교 방향도 표시한다."""
    if round(value, 3) == limit and value != limit:
        return ('<' if value < limit else '>') + f'{limit:.3f}'
    return f'{value:.3f}'


def _exit_peaks(distance, speed):
    return (f'최대 이격 {_exit_value(distance, EXIT_DISTANCE_M)} m · '
            f'최대 속력 {_exit_value(speed, EXIT_SPEED_M_S)} m/s')


def _exit_stop(samples, plan, arrival):
    """첫 도달 사건까지의 측정만 사용한다. 도달 후 정지는 증거에 넣지 않는다."""
    goal, duration = plan.get('goal'), plan.get('duration_s')
    reserve = plan.get('exit_motion_reserve_s', 0.)
    if 'exit_motion_reserve_s' in plan and (not _finite(reserve) or reserve != 1.):
        return None
    if (not samples or not _xyz(goal) or _ros_elapsed(samples[-1]['stamp'], arrival) != 0
            or not _finite(duration) or duration <= 0):
        return None
    last = samples[-1]
    if last.get('phase') != 'arrived':
        return None
    newest = last['own_stamp']
    peak_distance = peak_speed = peak_motion = 0.
    for row in reversed(samples):
        own = row['own_stamp']
        # sample_plan의 명령 시각은 끝점에서 duration으로 고정된다.
        # 측정 시각용 trajectory_time_s는 별도 시계다.
        reference = row.get('reference_time_s')
        if (row.get('phase') not in ('spline_tracking', 'arrived')
                or not _finite(reference) or reference != duration
                or row.get('armed') is not True or row.get('vtol_state') != 3
                or row.get('pending_control_command') is not False or _ros_elapsed(row['stamp'], own) > .2
                or row.get('vtol_stage') != 'multicopter' or _ros_elapsed(newest, own) > .3):
            break
        newest = own
        # 새 계획의 정지 구간은 관제 명령도 출구에서 정지해야 한다.
        if reserve and (not all(_xyz(row.get(k)) for k in ('desired_position', 'desired_velocity',
                                                             'desired_acceleration'))
                        or row['desired_position'] != goal or any(row['desired_velocity'])
                        or any(row['desired_acceleration'])):
            break
        distance = math.dist(row['position'], goal)
        speed = math.hypot(*row['velocity'])
        # stl_mission의 정지 기준을 재검사한다. 중복 수신으로 관측 시간이 늘지 않는다.
        peak_motion = max(peak_motion, distance + speed*reserve)
        if peak_motion >= EXIT_DISTANCE_M or speed >= EXIT_SPEED_M_S:
            break
        peak_distance = max(peak_distance, distance)
        peak_speed = max(peak_speed, speed)
        span = _ros_elapsed(last['own_stamp'], own)
        if _ros_elapsed(arrival, row['stamp']) > 1. and span >= 1.:
            label = f'출구 정지 대조 {span:.3f}초 · '+_exit_peaks(peak_distance, peak_speed)
            if reserve:
                label += f' · 이격과 1초 이동거리 합 최대 {_exit_value(peak_motion, EXIT_DISTANCE_M)} m'
            return label
    return None


def _exit_position_difference(position, times, samples, arrival, goal):
    """도달 직전 측정 시각별 관제 위치에서 모의 위치를 뺀다. 판정에는 쓰지 않는다."""
    if not samples or _ros_elapsed(samples[-1]['stamp'], arrival) != 0 or samples[-1].get('phase') != 'arrived':
        return None
    last = samples[-1]['own_stamp']
    previous = None
    differences = []
    estimated_peak = reference_peak = 0.
    for row in reversed(samples):
        stamp = row['own_stamp']
        if previous is not None and _ros_elapsed(previous, stamp) == 0:
            continue
        if _ros_elapsed(row['stamp'], stamp) > .2 or (previous is not None and _ros_elapsed(previous, stamp) > .3):
            return None
        point = _vector_at(position, times, stamp, until=arrival)
        if point is None:
            return None
        differences.append([a-b for a,b in zip(row['position'],point)])
        estimated_peak = max(estimated_peak, math.dist(row['position'], goal))
        reference_peak = max(reference_peak, math.dist(point, goal))
        if _ros_elapsed(last, stamp) >= 1.:
            axes = ', '.join(f'{mean(axis):+.3f}' for axis in zip(*differences))
            return (f'출구 동시각 위치차 XYZ 평균 ({axes}) m · {len(differences)}표본 · '
                    f'동시각 출구 최대 이격 관제 {_exit_value(estimated_peak, EXIT_DISTANCE_M)} m · '
                    f'모의 {_exit_value(reference_peak, EXIT_DISTANCE_M)} m')
        previous = stamp
    return None


def _back_altitude_window(back, mc):
    # ROS 측정값은 구간 경계와 같은 마이크로초에 있는 다른 표본과 구분한다.
    return range(round(back*1e9), round(mc*1e9)+8_000_000_000)


def _record_height(heights, window, stamp_ns, height, *, plan=None, trajectory_time=None):
    if stamp_ns not in window:
        return
    if plan is not None and 'segments' in plan:
        # 관제와 같은 곡선을 측정 시점의 경로 시계로 평가한다. 과거 기록에는 곡선이 없다.
        from jol_perception.observation_path import sample_plan
        # sample_plan은 시작 전과 종료 후에도 끝점을 반환하므로 시계 범위를 먼저 검사한다.
        progress = plan.get('reference_clock_policy') == 'measured_EKF_path_progress'
        duration = plan.get('duration_s')
        if (not _finite(trajectory_time) or trajectory_time < 0
                or progress and (not _finite(duration) or trajectory_time > duration)):
            heights[stamp_ns] = None
            return
        try:
            expected = sample_plan(plan, trajectory_time)['position'][2]
            if not math.isclose(height, expected, rel_tol=0., abs_tol=1e-6):
                height = None
        except ValueError:
            height = None
    if heights.setdefault(stamp_ns, height) != height:
        heights[stamp_ns] = None  # 같은 측정 시각에 서로 다른 계획 고도가 기록됐다.


def _back_altitude_error(position, truth, heights, back, mc, arrival, *, request=None):
    """후방 천이부터 회전익 복귀 8초까지 모의 고도와 측정 시각의 경로 고도를 대조한다."""
    window = _back_altitude_window(back, mc)
    try:
        _coverage(list(heights), window.start, window.stop, 200_000_000)
    except ValueError:
        return None
    published = truth['timestamp']
    # 최초 도달까지는 _reference_position에서 검증했다. 이후 보간에 쓰는 표본까지 이어서 확인한다.
    boundary = bisect_right(published, _ros_time_us(arrival))-1
    support = _reference_window(truth, next(iter(heights))/1000, next(reversed(heights))/1000)
    if support is None:
        return None
    first, times = support
    last = first+len(times)-1
    if request is not None and published[last] > _ros_time_us(request):
        return None
    if last > boundary:
        if boundary < 0:
            return None
        spacing = _position_spacing(truth, boundary, last+1, include_z=True)
        if spacing is None or spacing >= EXIT_DISTANCE_M:
            return None
    low = high = None
    mc_ns = round(mc*1e9)
    for t, height in heights.items():
        point = _vector_at(lambda i: position(first+i), times, t/1e9)
        if point is None or height is None:
            return None
        error = point[2]-height
        if low is None or error < low:
            low, low_time = error, t
        if high is None or error > high:
            high, high_time = error, t
    return low, high, (low_time-mc_ns)/1e9, (high_time-mc_ns)/1e9


def _in_fixed_wing(stamp, fw, back):
    """고정익 진입은 포함하고 후방 천이 시작은 제외한다."""
    return _ros_elapsed(stamp, fw) >= 0 and _ros_elapsed(stamp, back) < 0


def _crossing_motion(position, truth, window, stamp, fw, back):
    """교차 전후 100ms의 위치 지령과 모의 위치에서 각각 3축 변위 크기/시간을 구한다."""
    center = round(stamp*1e9)
    begin, stop = center-100_000_000, center+100_000_000
    ticks, commands = window
    left, right = bisect_right(ticks, begin)-1, bisect_left(ticks, stop)
    # 양 끝을 보간할 때 쓰는 지령과 위치 표본도 고정익 구간 안에 있어야 한다.
    if (left < 0 or right >= len(ticks)
            or ticks[left] < round(fw*1e9) or ticks[right] >= round(back*1e9)
            or any(b-a > COMMAND_MAX_GAP_NS for a,b in pairwise(ticks[left:right+1]))):
        return None
    support = _reference_window(truth, begin/1000, stop/1000)
    if support is None:
        return None
    first, times = support
    if times[0] < _ros_time_us(fw) or truth['timestamp'][first+len(times)-1] >= _ros_time_us(back):
        return None
    desired = [_interpolate_vector(lambda i: commands[i]['desired_position'], ticks, t,
                                   max_gap=COMMAND_MAX_GAP_NS) for t in (begin, stop)]
    observed = [_vector_at(lambda i: position(first+i), times, t/1e9) for t in (begin, stop)]
    if None in desired or None in observed:
        return None
    return math.dist(*desired)/.2, math.dist(*observed)/.2


def _early_return_rise(world, truth, takeoff, request):
    """검사면 판정 전 귀환 요청부터 6초 동안의 모의 상승폭과 최고점까지 걸린 시간."""
    start = _ros_time_us(request)
    end = start+6*SECOND
    support = _reference_window(truth, start, end)
    if support is None:
        return None
    left, times = support
    # 보간에 쓰는 양 바깥 표본의 유효성과 기준 재설정도 확인한다.
    last_publication = truth['timestamp'][left+len(times)-1]
    position = _reference_position(world, truth, takeoff, int(last_publication)/SECOND)
    if position is None:
        return None
    def sample(i):
        return position(left+i)

    first = _vector_at(sample, times, request)
    last = _vector_at(sample, times, request+6.)
    if first is None or last is None:
        return None
    peak, when = first[2], start
    for i in range(1, len(times)-1):
        height = sample(i)[2]
        if height > peak:
            peak, when = height, int(times[i])
    if last[2] > peak:
        peak, when = last[2], end
    return peak-first[2], (when-start)/SECOND


def _review_reference(world, truth, cycle, plan, gate, takeoff, arrival, exit_samples, heights, request,
                      planned_speed=None, command_window=None):
    """같은 실행의 기체 모드·위치와 대조한다. 관제 판정 자체는 유지한다."""
    parts = []
    valid = True
    stop_after = gate['stamp']
    if cycle is not None:
        front, fw, back, mc = cycle
        stop_after = mc
        parts.append(f'ULog 전방 천이 {fw-front:.3f}초 · 고정익 모드 {back-fw:.3f}초 · 후방 천이 {mc-back:.3f}초')
        if not (_ros_elapsed(front, takeoff) >= 0 and _in_fixed_wing(gate['stamp'], fw, back)
                and (arrival is None or _ros_elapsed(arrival, mc) > 1.)):
            parts.append('ULog 천이와 관제 단계 시각 불일치')
            valid = False
    if truth is None:
        return parts, valid
    # 첫 도달 이후의 위치 품질은 귀환 요청 직전까지 별도로 검사한다.
    until = max(gate['stamp']+.3, arrival or 0.)
    position = _reference_position(world, truth, takeoff, until)
    if position:
        parts.append('실행 월드 SHA-256 일치')
    if cycle is not None and position and valid:
        shift = _transition_lateral_change(position, truth, plan['gate']['right_world'], front, fw)
        parts.append('전방 천이 중 횡변위 미확인' if shift is None else f'전방 천이 중 횡변위 {shift:+.3f} m')
        parts.append('전방 천이 모의 3축 속력 ' + _front_transition_speeds(truth, front, fw))
        if arrival is not None:
            limits = _back_altitude_error(position, truth, heights, back, mc, arrival, request=request)
            summary = '대조 보류'
            if limits:
                low, high, low_time, high_time = limits
                summary = (f'{low:+.3f}~{high:+.3f} m · 최소·최대 시각(복귀 기준) '
                           f'{low_time:+.3f}초 / {high_time:+.3f}초')
            parts.append('후방 천이~복귀 8초 모의−계획 고도 ' + summary)
    hit = position and _reference_crossing(position, truth, plan['gate'], takeoff, gate['stamp'])
    if hit is None:
        parts.append('모의 기준 대조 보류')
        valid = False
    else:
        parts.append('모의 기준 '+('통과' if hit['passed'] else '미통과')
                     +f" · 횡 {hit['lateral_offset_m']:+.3f} m · 높이 {hit['vertical_offset_m']:+.3f} m")
        parts.append(f"모의 교차 {hit['stamp']-takeoff:.3f}초")
        parts.append('모의 3축 속력 미확인' if hit['speed_m_s'] is None else f"모의 3축 속력 {hit['speed_m_s']:.3f} m/s")
        if planned_speed is not None and hit['speed_m_s'] is not None:
            parts.append(f"모의−계획 {hit['speed_m_s']-planned_speed:+.3f} m/s")
        if command_window is not None:
            speed = _command_speed(command_window, hit['stamp'])
            parts.append('관제 주기 지령 미확인' if speed is None else f'관제 주기 지령 {speed:.3f} m/s')
            if speed is not None and hit['speed_m_s'] is not None:
                parts.append(f"모의−관제 {hit['speed_m_s']-speed:+.3f} m/s")
            if cycle is not None and valid:
                motion = _crossing_motion(position, truth, command_window, hit['stamp'], fw, back)
                comparison = ('대조 보류' if motion is None else
                              f'위치 지령 {motion[0]:.3f} m/s · 모의 위치 {motion[1]:.3f} m/s')
                parts.append('교차 전후 각 100ms 변위/시간 · ' + comparison)
        if hit['passed'] != (gate['outcome']=='passed'):
            parts.append('EKF와 모의 기준 판정 불일치')
            valid = False
        if cycle is not None and not _in_fixed_wing(hit['stamp'], fw, back):
            mode, boundary = ('고정익 진입', fw) if _ros_elapsed(hit['stamp'], fw) < 0 else ('후방 천이', back)
            parts.append(f'모의 교차 시각이 고정익 구간 밖 · {mode} 보고 기준 '
                         f"모의 {_ros_elapsed(hit['stamp'], boundary)*1000:+.1f} ms, "
                         f"관제 {_ros_elapsed(gate['stamp'], boundary)*1000:+.1f} ms")
            valid = False
    if arrival is None:
        return parts, valid
    if hit and _xyz(plan.get('goal')):
        overrun = _exit_overrun(position, truth['timestamp'], plan['goal'], plan['gate']['normal_world'],
                                hit['stamp'], arrival)
        parts.append('첫 도달 전 출구 초과 '+('대조 보류' if overrun is None else f'{_exit_value(overrun, 0.)} m'))
    peaks = position and _reference_stop(position, truth, plan.get('goal'), arrival, stop_after)
    difference = peaks and _exit_position_difference(position, truth['timestamp'], exit_samples, arrival, plan['goal'])
    parts.append(difference or '출구 동시각 위치차 미확인')
    if peaks is None:
        parts.append('모의 출구 정지 대조 보류')
        valid = False
    else:
        distance, speed = peaks
        settled = distance < EXIT_DISTANCE_M and speed < EXIT_SPEED_M_S
        parts.append('모의 출구 정지 '+('확인' if settled else '미충족')+' · '+_exit_peaks(distance, speed))
        valid = valid and settled
    if request is not None and position and _xyz(plan.get('goal')):
        hold = _post_arrival_hold(position, truth, plan['goal'], arrival, request)
        if hold is None:
            parts.append('도달 후 모의 관측 보류')
            valid = False
        else:
            longest, tail, continuous = hold
            parts.append(f'도달 후 모의 관측 {request-arrival:.3f}초 · 조건 내 최장 {longest:.3f}초')
            parts.append('마지막 표본 조건 밖' if tail is None else f'마지막 연속 {tail:.3f}초')
            parts.append('귀환 요청 전 정지 유지 '+('확인' if continuous else '미충족'))
            valid = valid and continuous
    return parts, valid


def _px4_interval(times, start_ns, end_ns):
    """관제 공백 양 끝을 덮는 PX4 추정 위치의 기록 간격을 비교한다."""
    if times is None or start_ns >= end_ns:
        return ''
    # read_log가 같은 실행의 위치 시각 순서를 검증한 뒤에만 호출한다.
    first = bisect_right(times, start_ns/1000)-1
    last = bisect_left(times, end_ns/1000)
    interval = '미확인'
    if 0 <= first < last < len(times):
        gap = max(int(times[i+1])-int(times[i]) for i in range(first, last))
        interval = f'{gap/1000:g} ms (경계에 걸친 간격 포함)'
    return f' {start_ns/1e9:.3f}~{end_ns/1e9:.3f}초 · 해당 구간 PX4 위치 기록 최대 간격 {interval}'


def _landing_notes(events):
    """위치 기록 검사가 먼저 중단돼도 중단·착륙 당시의 관측은 남긴다."""
    notes = []
    for event in events:
        action = event.get('action')
        if action == 'abort' and event.get('success') is False:
            notes.append('중단 요청 거절')
        if action == 'tracking_error_exceeded':
            distance, limit = event.get('distance_m'), event.get('limit_m')
            metric, capped = event.get('metric'), event.get('advance_capped')
            detail = '거리 미확인'
            if (_finite(distance) and _finite(limit) and distance > limit > 0
                    and (metric == 'command_point' or metric == 'path_window' and type(capped) is bool)):
                name = '진행 구간' if metric == 'path_window' else '명령점'
                detail = f'{name} 거리 {distance:.3f} m · 한계 {limit:.3f} m'
                if metric == 'path_window' and capped:
                    detail += ' · 진행량 상한 도달'
            notes.append('추종 오차 중단 · '+detail)
        if action != 'emergency_local_landing':
            continue
        if event.get('return_response_pending') is True:
            notes.append('비상착륙 당시 귀환 응답 대기')
        feedback = event.get('feedback')
        if event.get('reason') != 'own_or_controller_lost_watchdog_descent' or not isinstance(feedback, dict):
            continue
        for key, name in (('own', '기체 위치'), ('controller', '제어기 상태')):
            sample = feedback.get(key)
            if isinstance(sample, dict) and sample.get('state') == 'stale':
                age = sample.get('age_s')
                if _finite(age) and age >= 0:
                    notes.append(f'비상착륙 판단 당시 {name} {age*1000:.0f} ms 경과')
    return notes


def _return_response(events, request):
    replies = [e for e in events if e.get('action') == 'return_response']
    if not replies:  # 이전 기록에는 응답 확인 시각이 없다.
        return '', True
    stamp, result = replies[0].get('stamp'), replies[0].get('result')
    end = next((e for e in events if e.get('action') == 'emergency_local_landing'
                or e.get('phase') == 'aborted'), events[-1])
    if (len(replies) == 1 and request is not None and _finite(stamp) and _finite(end.get('stamp'))
            and _in_ros_interval(stamp, request, end['stamp']) and end.get('return_response_pending') is not True):
        if result == 'accepted':
            return f'귀환 수락 응답 확인 {_ros_elapsed(stamp, request)*1000:.0f} ms', True
        if result == 'rejected':
            return '귀환 거절', False
        if result == 'error':
            return '귀환 응답 오류', False
    return '귀환 응답 기록 불일치', False


def review_mission(path, *, truth=None, airborne_cycle=None, px4_times=None):
    """종료된 단일 SITL 임무의 보고서·사건·원시 표본만 대조한다."""
    if __package__:
        from .station_record_quality import MAX_LINE, jsonl_rows, reject_constant
    else:  # balloon-sim check는 ROS 오버레이를 불러오지 않는다.
        from station_record_quality import MAX_LINE, jsonl_rows, reject_constant

    def read_json(file):
        return json.loads(file.read_text(encoding='utf-8'), parse_constant=reject_constant)

    report = read_json(path/'report.json')
    if (not isinstance(report, dict) or report.get('simulation_only') is not True
            or report.get('flight_backend') != 'mavros_px4'):
        raise ValueError('PX4 SITL 임무 보고서 확인 필요')
    gate = report.get('checkpoint')
    crossed = isinstance(gate, dict) and gate.get('outcome') in ('passed','missed')
    plan = read_json(path/'plan.json') if crossed else None
    events_path = path/'events.json'
    events = []
    if crossed or events_path.is_file():
        events = read_json(events_path)
        if not isinstance(events,list) or not all(isinstance(e,dict) for e in events):
            raise ValueError('사건 기록 구조 오류')
    requests = [e.get('stamp') for e in events if e.get('action') == 'return_to_takeoff']
    request = requests[0] if len(requests) == 1 and _finite(requests[0]) else None
    reply, reply_ok = _return_response(events, request)
    landing_notes = _landing_notes(events)
    if reply:
        landing_notes.append(reply)
    launches = [e.get('stamp') for e in events if e.get('action')=='launch' and e.get('success') is True]
    requested = launches[0] if len(launches)==1 and _finite(launches[0]) else None
    launch = report.get('launch_home_world')
    if launch is not None and not _xyz(launch):
        raise ValueError('보고서 귀환 원점 오류')
    radius = 0.
    crossing_stamp = gate.get('stamp') if isinstance(gate,dict) else None
    crossing_ns = round(crossing_stamp*1e9) if _finite(crossing_stamp) else None
    arrived = report.get('arrived') is True
    previous = origin = None
    recent_positions = {}
    crossing_samples = []
    exit_samples = deque()
    # 출구에서 오래 대기해도 고도 대조에 필요한 구간만 보존한다.
    height_window = (_back_altitude_window(*airborne_cycle[-2:])
                     if airborne_cycle and arrived and truth else range(0))
    heights = {}
    stop = None
    return_start = return_last = None
    landing_switch = None
    moved_home = False
    fixed_wing = False
    sampled_peak = 0.
    check = report.get('braking_speed_check')
    peak_stamp = check.get('peak_own_stamp') if isinstance(check, dict) else None
    peak_ns = round(peak_stamp*1e9) if _finite(peak_stamp) else None
    requested_ns = round(requested*1e9) if requested is not None else None
    speed_at_peak = None
    largest_gap = largest_own_gap_ns = peak_fc_age = count = 0
    previous_own_ns = previous_now_ns = gap_end_ns = None
    skewed = unverified = tracking_rows = attitude_rows = pose_rows = 0
    outbound_has_source = None
    with (path/'telemetry.jsonl').open('rb') as stream:
        for count, (row, error) in enumerate(jsonl_rows(stream, MAX_LINE), 1):
            if error or not isinstance(row, dict):
                raise ValueError(f'{count}행 {error or "구조 오류"}')
            now, own = row.get('stamp'), row.get('own_stamp')
            if not (_finite(now) and _finite(own)):
                raise ValueError(f'{count}행 위치 시각 확인 필요')
            now_ns, own_ns = round(now*1e9), round(own*1e9)
            age = (now_ns-own_ns)/1e9
            if not 0 <= age <= .3:
                detail = _px4_interval(px4_times, own_ns, now_ns)
                raise ValueError(' · '.join([f'{count}행 위치 시각 확인 필요'+detail, *landing_notes]))
            if previous:
                gap = (now_ns-previous_now_ns)/1e9
                if not 0 < gap <= .3 or own_ns < previous_own_ns:
                    detail = _px4_interval(px4_times, previous_now_ns, now_ns) if gap > .3 else ''
                    raise ValueError(' · '.join([f'{count}행 표본 간격 또는 순서 오류'+detail, *landing_notes]))
                largest_gap = max(largest_gap, gap)
                if own_ns-previous_own_ns > largest_own_gap_ns:
                    largest_own_gap_ns = own_ns-previous_own_ns
                    gap_end_ns = own_ns
            if crossing_ns is not None and abs(own_ns-crossing_ns) <= 300_000_000:
                crossing_samples.append(row)
            if (arrived and crossing_ns is not None and own_ns > crossing_ns
                    and (not exit_samples or exit_samples[-1].get('phase') != 'arrived')):
                exit_samples.append(row)
                # 한 번만 읽고 정지 시간과 양 끝의 표본 간격만큼만 보존한다.
                while _ros_elapsed(now, exit_samples[0]['stamp']) > 1.6:
                    exit_samples.popleft()
            if row.get('autopilot_connected') is not True:
                raise ValueError(f'{count}행 FC 연결 미확인')
            if 'flight_backend' in row and row['flight_backend'] != report['flight_backend']:
                raise ValueError(f'{count}행 비행 환경 불일치')
            # 과거 형식에서만 이륙부터 출구까지 전 구간에 출처 열이 없다.
            has_source = 'own_pose_source' in row
            returning = row.get('phase') == 'autopilot_landing'
            if returning and landing_switch is None:
                # 관제 주기 안의 자동 중단과 두 주기 사이의 귀환 서비스 요청을 모두 허용한다.
                # 첫 표본부터 귀환 중이면 전환 시각을 복원할 수 없다.
                landing_switch = (previous['stamp'], now) if previous is not None else ()
            if not returning and outbound_has_source is None:
                outbound_has_source = has_source
            if (has_source != (returning or outbound_has_source)
                    or has_source and row['own_pose_source'] != 'mavros_px4_ekf'):
                raise ValueError(f'{count}행 기체 위치 출처 미확인 또는 불일치')
            pose_rows += has_source
            peak_fc_age = max(peak_fc_age, _check_fc_state(row, previous, count))
            attitude_rows += _check_attitude(row, count)
            for key in ('position','velocity'):
                if not _xyz(row.get(key)):
                    raise ValueError(f'{count}행 {key} 누락 또는 오류')
                if own_ns == previous_own_ns and row[key] != previous[key]:
                    raise ValueError(f'{count}행 같은 측정 시각에 {key} 변경')
            if requested_ns is not None and own_ns > requested_ns:
                speed = math.hypot(*row['velocity'][:2])
                if age <= .2:
                    sampled_peak = max(sampled_peak, speed)
                # 최고값이 두 저장 시각 사이일 수도 있으므로 같은 측정만 대조한다.
                if own_ns == peak_ns:
                    speed_at_peak = speed
            if launch is not None:
                radius = max(radius, math.dist(row['position'][:2], launch[:2]))
            # 경로 추종은 명령 발행 시점이 아닌 측정 시점의 목표와 대조한다.
            # PX4 자동 착륙 중에는 해당 경로가 없어 이 오차가 기록되지 않는다.
            if (row.get('phase') in ('takeoff', 'spline_tracking', 'arrived')
                    or 'desired_position_at_feedback_stamp' in row or 'tracking_error_m' in row):
                reference = row.get('desired_position_at_feedback_stamp')
                tracking = row.get('tracking_error_m')
                if (not _xyz(reference) or not _finite(tracking) or tracking < 0
                        or not math.isclose(tracking, math.dist(row['position'], reference),
                                            abs_tol=1e-6, rel_tol=0.)):
                    raise ValueError(f'{count}행 측정 시점 추종 오차 누락 또는 불일치')
                tracking_rows += 1
                # 지연된 행은 새 표본으로 쓰지 않되 이미 채택한 측정 시각의 모순은 확인한다.
                if (height_window and (age <= .2 or own_ns in heights)
                        and row.get('phase') in ('spline_tracking', 'arrived')):
                    _record_height(heights, height_window, own_ns, reference[2],
                                   plan=plan, trajectory_time=row.get('trajectory_time_s'))
            # 일반 비행 표본에는 원점이 없다. 귀환 중에는 출발 시 고정한 원점을 유지한다.
            home_xyz = row.get('launch_home_world')
            distance_verified = False
            # Odometry와 제어 상태는 같은 EKF 위치의 두 전달 경로다.
            # 두 시각이 모두 지난 표본은 다시 오지 않으므로 보관하지 않는다.
            controller_ns = round(row['controller_stamp']*1e9)
            oldest_ns = min(own_ns, controller_ns)
            recent_positions = {t: p for t, p in recent_positions.items() if t >= oldest_ns}
            if recent_positions.setdefault(own_ns, row['position']) != row['position']:
                raise ValueError(f'{count}행 같은 시각에 귀환 위치 변경')
            if (origin is not None or row.get('return_stage') or home_xyz is not None
                    or row.get('return_home_error_m') is not None
                    or 'controller_position_world' in row):
                if not _xyz(home_xyz) or origin is not None and home_xyz != origin:
                    raise ValueError(f'{count}행 귀환 원점 오류 또는 변경')
                origin = home_xyz
                reported = row.get('return_home_error_m')
                if not _finite(reported) or reported < 0:
                    raise ValueError(f'{count}행 귀환 거리 오류')
                # 거리는 제어 상태의 위치에서 계산된다. 두 메시지의 시각이 다르면
                # 같은 행의 별도 Odometry 위치로 거리를 검증할 수 없다.
                skew = abs(controller_ns-own_ns) > 1_000
                skewed += skew
                if skew and 'controller_position_world' not in row:
                    unverified += 1  # 추가 위치가 없는 과거 기록
                else:
                    pos = row.get('controller_position_world', row['position'])
                    if (not _xyz(pos) or (not skew and pos != row['position'])
                            or not math.isclose(math.dist(pos[:2], origin[:2]), reported,
                                                abs_tol=1e-6, rel_tol=0.)):
                        raise ValueError(f'{count}행 귀환 거리와 위치 불일치')
                    if recent_positions.setdefault(controller_ns, pos) != pos:
                        raise ValueError(f'{count}행 같은 시각에 귀환 위치 변경')
                    distance_verified = True
                if (row.get('return_stage') == 'returning' and row.get('phase') == 'autopilot_landing'
                        and row.get('armed') is True):
                    # 같은 측정 시계의 위치로 귀환 경로 양 끝을 비교한다.
                    return_last = now, own, math.dist(row['position'][:2], origin[:2])
                    if return_start is None:
                        return_start = return_last
            fixed_wing |= row.get('vtol_state') == 4 and row.get('armed') is True
            previous_now_ns, previous_own_ns = now_ns, own_ns
            previous = row
    if type(report.get('samples')) is not int or report['samples'] != count:
        raise ValueError(f'행 수 불일치 · 원시 {count}행 · 보고서 {report.get("samples")}')
    if not count:
        raise ValueError('원시 표본 없음 · 원시 0행 · 보고서 0행')
    fields = ('armed','landed_state','return_stage','controller_stamp','fcu_state_stamp',
              'autopilot_connected','return_home_reached','return_landed_at_home',
              'launch_home_world','return_home_error_m')
    if 'pending_control_command' in report or 'pending_control_command' in previous:
        fields += ('pending_control_command',)
    if any(k not in report or k not in previous or previous[k] != report[k]
           or type(previous[k]) is not type(report[k]) for k in fields):
        raise ValueError('종료 상태 불일치')
    ended = (report['armed'] is False and type(report['landed_state']) is int and report['landed_state']==1)
    home = (ended and report['return_stage']=='complete' and report.get('return_home_reached') is True
            and report.get('return_landed_at_home') is True)
    parts = [f'원시 {count}행', f'최대 간격 {1000*largest_gap:.0f} ms',
             f'위치 측정 최대 간격 {largest_own_gap_ns/1e6:.0f} ms',
             f'FC 상태 최대 경과 {1000*peak_fc_age:.0f} ms', f'자세·기수축 대조 {attitude_rows}/{count}행',
             f'위치 출처 기록 {pose_rows}/{count}행']
    if px4_times is not None and largest_own_gap_ns > 200_000_000:
        parts.append('관제 위치 표본'+_px4_interval(px4_times, gap_end_ns-largest_own_gap_ns, gap_end_ns))
    commands_done = report.get('pending_control_command') is False
    if ended and not commands_done:
        parts.append('종료 시 명령 처리 미확인')
    if tracking_rows:
        parts.append(f'추종 오차 대조 {tracking_rows}행')
    if launch is not None:
        parts.append(f'출발점 기준 최대 추정 수평 반경 {radius:.3f} m')
    if skewed:
        parts.append(f'귀환 위치 시각차 {skewed}행 · 거리 대조 보류 {unverified}행')
    height_ok = False
    if home:
        if not distance_verified:
            raise ValueError('귀환 거리 근거 누락')
        distance = math.dist(previous['position'][:2], origin[:2])
        if max(distance, previous['return_home_error_m']) > DISPLACEMENT_LIMIT_M:
            raise ValueError('귀환 거리와 착륙 보고 불일치')
        parts.append(f'종료 시 추정 수평 이격 {distance:.3f} m')
        height = previous['position'][2]-origin[2]
        parts.append(f'종료 시 추정 높이차 {height:+.3f} m')
        height_ok = abs(height) <= ALTITUDE_ERROR_M
        if not height_ok:
            parts.append('착륙 높이 확인 필요')
    reason = report.get('reason')
    landing_timeout = reason in ('PX4_landing_timeout', 'PX4_landing_timeout_unverified')
    if landing_timeout:
        parts.append('착륙 확인 시간 초과')
    emergency = (report['return_stage'] == 'failed_emergency_landing'
                 or report.get('emergency_local_landing') is True
                 or isinstance(reason, str) and reason.endswith(('_watchdog_descent','emergency_local_landing')))
    passed = False
    emergency |= any(e.get('action') == 'emergency_local_landing' for e in events)
    parts.extend(landing_notes)
    start = [e.get('stamp') for e in events if e.get('phase')=='takeoff']
    if crossed:
        # The last sample is captured just before the terminal transition on
        # the same simulation tick. The two JSON files are replaced separately.
        if home and (not events or report.get('phase') != 'aborted'
                     or events[-1].get('phase') != report['phase']
                     or not isinstance(report.get('reason'), str)
                     or events[-1].get('reason') != report['reason']
                     or not _finite(events[-1].get('stamp'))
                     or _ros_elapsed(events[-1]['stamp'], previous['stamp']) != 0):
            raise ValueError('종료 사건과 보고서·마지막 표본 불일치')
        decisions = [e for e in events if 'checkpoint' in e]
        if len(decisions)!=1 or decisions[0]['checkpoint'] != gate or len(start)!=1:
            raise ValueError('검사면 기록 불일치')
        if report.get('fixed_wing_observed') is not fixed_wing:
            raise ValueError('고정익 기록 불일치')
        keys = ('stamp','elapsed_since_takeoff_s','speed_m_s','lateral_offset_m','vertical_offset_m')
        if not (_finite(start[0]) and all(_finite(gate.get(k)) for k in keys)
                and _in_ros_interval(gate['stamp'], start[0], previous['stamp']) and gate['speed_m_s'] >= 0
                and _ros_elapsed(gate['stamp']-start[0], gate['elapsed_since_takeoff_s']) == 0):
            raise ValueError('검사면 수치 또는 시간 오류')
        arrival = [e.get('stamp') for e in events if e.get('phase')=='arrived']
        if (report.get('arrived') is not bool(arrival) or len(arrival)>1
                or any(not _finite(t) or not _in_ros_interval(t, gate['stamp'], previous['stamp']) for t in arrival)):
            raise ValueError('출구 도달 기록 불일치')
        decision_stamp = _check_crossing(plan['gate'],gate,crossing_samples)
        command_window = None
        # 구형 임무는 두 시간 열 모두 명령 시각을 기록했다. 값의 일치만으로는 구분할 수 없다.
        if outbound_has_source or 'exit_motion_reserve_s' in plan:
            command_window = _check_crossing_clock(plan, crossing_samples, decision_stamp)
        if 'stamp' in decisions[0]:  # 이전 형식은 교차 시각만 기록했다.
            logged = decisions[0]['stamp']
            if not _finite(logged) or _ros_elapsed(logged, decision_stamp) != 0:
                raise ValueError('교차 판정 시각과 관제 표본 불일치')
        if arrival:
            stop = _exit_stop(exit_samples, plan, arrival[0])
            parts.append(stop or '출구 정지 미확인')
            if not stop and not any('pending_control_command' in row for row in exit_samples):
                parts.append('출구 제어 명령 대기 상태 기록 없음')
            if report.get('reason') == 'arrival_timeout':
                parts.append('출구 도달 후 시간 초과')
                stop = None
        earliest = arrival[0] if arrival else gate['stamp']
        # 귀환 요청 직후 비상착륙해도 요청 전까지의 출구 관측은 남는다.
        latest = return_start[1] if return_start is not None else previous['stamp']
        if request is not None and not _in_ros_interval(request, earliest, latest):
            request = None
        # 도달 이후까지 비교할 때만 귀환 구간과 구분할 수 있는 요청 시각이 필요하다.
        if (request is None and (requests or return_start or report['return_stage'])
                and height_window.stop > round(earliest*1e9)):
            heights.clear()
        if (request is not None and return_start is not None
                and _ros_elapsed(return_last[1], return_start[1]) > 0 and return_start[2] > return_last[2]):
            moved_home = True
            parts += [f'귀환 요청부터 경로 진입 {_ros_elapsed(return_start[0], request):.3f}초',
                      f'귀환 중 수평거리 {return_start[2]:.3f}→{return_last[2]:.3f} m']
        else:
            parts.append('귀환 이동 미확인')
        snapshot = read_json(path/'source_snapshot.json')
        _check_camera_source(snapshot, report, plan, events, start[0])
        _check_exit_plan(plan)
        parts.extend(('카메라 락 기록 일치', '횡 양수는 진행 기준 왼쪽'))
        passed = gate['outcome']=='passed'
        parts += ['EKF 검사면 '+('통과' if passed else '미통과'),
                  f"이륙 단계부터 {gate['elapsed_since_takeoff_s']:.3f}초",
                  f"3축 속력 {gate['speed_m_s']:.2f} m/s",
                  f"횡 {gate['lateral_offset_m']:+.3f} m · 높이 {gate['vertical_offset_m']:+.3f} m"]
        planned = _planned_crossing_speed(plan)
        if planned is not None:
            parts.append(f"계획 속력 {planned:.3f} m/s · EKF−계획 {gate['speed_m_s']-planned:+.3f} m/s")
        braking, speed_ok = _braking_speed(plan, report, sampled_peak, truth, requested, start[0], previous['stamp'],
                                           speed_at_peak=speed_at_peak)
        if braking:
            parts.append(braking)
        reference, verified = _review_reference(path.resolve().parent/'balloon.world', truth, airborne_cycle,
                                                 plan, gate, start[0], arrival[0] if arrival else None,
                                                 exit_samples, heights, request, planned_speed=planned,
                                                 command_window=command_window)
        parts.extend(reference)
        passed = passed and verified and speed_ok and reply_ok
    else:
        parts.append('검사면 통과 미확인')
        if truth is not None and requests:
            rise = None
            if (len(start) == 1 and _finite(start[0]) and request is not None
                    and landing_switch and _in_ros_interval(request, *landing_switch)
                    and _ros_elapsed(request, start[0]) >= 0 and _ros_elapsed(previous['stamp'], request) >= 6.
                    and (return_start is None or _ros_elapsed(return_start[1], request) >= 0)):
                rise = _early_return_rise(path.resolve().parent/'balloon.world', truth, start[0], request)
            parts.append('귀환 요청 후 6초간 모의 상승 ' + ('대조 보류' if rise is None else
                         f'{rise[0]:.3f} m · 요청 {rise[1]:.3f}초 후 최고점'))
    parts += ['고정익 관측' if report.get('fixed_wing_observed') is True else '고정익 미확인',
              '출구 도달 보고' if arrived else '출구 도달 미확인',
              '귀환 완료 보고' if home else '귀환 미완료',
              '착륙·시동 해제 보고' if ended else '착륙·시동 해제 미확인']
    if emergency:
        parts.append('현지 비상착륙 전환')
    complete = (home and height_ok and commands_done and moved_home and passed
                and stop is not None and fixed_wing and not emergency and not landing_timeout)
    return ' · '.join(parts), complete


def main(argv=None):
    parser = argparse.ArgumentParser(prog='balloon-sim check', description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+', metavar='파일.ulg|임무폴더')
    code = 0
    paths = parser.parse_args(argv).logs
    counts = Counter(path.name for path in paths)
    paired = _same_run(paths)
    truth = {} if paired else None
    cycle = px4_times = None
    if paired:
        # 같은 실험의 두 자료만 ULog부터 읽어 임무 판정에 기준 위치를 전달한다.
        paths.sort(key=Path.is_dir)
        print('같은 실행 폴더의 ULog와 관제 보고를 대조합니다. 모의 기체 위치는 종료 후 평가에만 사용합니다.')
    else:
        print('ULog 착륙 기록과 관제 임무 보고를 각각 점검합니다. ULog만으로는 프로젝트 기체 식별과 귀환 여부를 확정할 수 없습니다.')
    for path in paths:
        label = str(path) if counts[path.name] > 1 else path.name
        try:
            if path.is_dir():
                summary, complete = review_mission(path, truth=truth, airborne_cycle=cycle, px4_times=px4_times)
                print(f'{label} · {summary}')
                if paired:
                    complete = complete and cycle is not None and bool(truth)
                    status = '충족' if complete else '미충족 또는 근거 부족'
                    log_state = ('판정 불가' if code == 2 else '경고 있음' if code else '경고 없음')
                    print(f'  모의 임무 단계 {status} · ULog {log_state}')
                if not complete:code = max(code, 1)
                continue
            if paired:
                log = _open_ulog(path)
                result = read_log(log)
                cycle = result.airborne_cycle
                px4_times = log.get_dataset('vehicle_local_position').data['timestamp']
                if cycle is None:
                    print(f'{label} · ULog 공중 천이 순서 미확인')
                    code = max(code, 1)
                if result.airframe == '확인' and result.max_flight_radius_m is not None:
                    truth = log.get_dataset('vehicle_local_position_groundtruth').data
            else:
                result = load_log(path)
        except (ImportError, OSError, ValueError, TypeError, LookupError, EOFError, OverflowError, RecursionError, struct.error) as exc:
            print(f'{label} · 판정 불가 · {exc}')
            code = 2
            continue
        warning = result.warnings or ('기종 확인 필요' if result.airframe != '확인' else '')
        if warning:
            code = max(code, 1)
        repeated = f' · 동일 상태 중복 {result.repeated_status}건' if result.repeated_status else ''
        sample_time = ('기준 원자료 시각 없음' if result.sample_skew_ms is None
                       else f'최대 원자료 시각 차이 {result.sample_skew_ms:g} ms')
        span = '미확인' if result.preland_span_m is None else f'{result.preland_span_m:.3f} m'
        radius = '미확인' if result.max_flight_radius_m is None else f'{result.max_flight_radius_m:.3f} m'
        speed = ('미확인' if result.peak_horizontal_speed_m_s is None
                 else f'{result.peak_horizontal_speed_m_s:.3f} m/s')
        offset = '미확인' if result.displacement_m is None else f'{result.displacement_m:.3f} m'
        peak = ('미확인' if result.max_landed_displacement_m is None
                else f'{result.max_landed_displacement_m:.3f} m')
        change = ''
        ground = '미확인' if result.ground_error_m is None else f'{result.ground_error_m:.3f} m'
        if result.rise_m > GROUND_BAND_M:
            delta = '미확인' if result.estimate_change_m is None else f'{result.estimate_change_m:+.3f} m'
            change = f'같은 구간 추정 고도 변화 {delta} · '
        summary = warning or ('고도·해제만 대조' if result.displacement_m is None else '기록 대조 완료')
        above = '미확인' if result.first_above_ground_s is None else f'{result.first_above_ground_s:.3f}초'
        print(f'{label} · 4로터 테일시터 근거 {result.airframe} · 모델 출처 미확인 · {result.vtol} · '
              f'시동 후 착륙 신호 해제 {result.landed_flag_clear_s:.3f}초 · 모의 지면 +{GROUND_BAND_M*100:g} cm 첫 초과 {above} · '
              f'모의 기준 최고 수평속도 {speed} · 비행 중 최대 수평 반경 {radius} · 시동 지면 대비 최고 고도 {result.peak_height_m:.3f} m · '
              f'착륙 모드 직전 5초 기준 고도폭 {span} · '
              f'자동 착륙 모드부터 착륙 {result.landed_s:.2f}초 · 시동 해제 {result.disarmed_s:.2f}초 · '
              f'착륙 후 해제 {result.disarmed_s-result.landed_s:.3f}초 · '
              f'시동 전 대비 수평 이격 {offset} · 착륙 후 최대 수평 이격 {peak} · '
              f'착륙 구간 최대 고도 차이 {result.error_m:.3f} m · 지면 {GROUND_BAND_M*100:g} cm 진입 후 최대 차이 {ground} · '
              f'지면 근처 재상승 {result.rise_m:.3f} m · '
              f'{change}최대 발행 시각 차이 {result.skew_ms:g} ms · {sample_time}{repeated} · '
              f'{summary}')
        if result.prearm_alignment_s is not None:
            tilt, yaw = result.prearm_alignment_s
            print(f'  EKF 정렬 첫 보고 (PX4 시계) · 기울기 {tilt:.3f}초 · 기수 방향 {yaw:.3f}초')
        if result.landing_requests is None:
            print('  자동 착륙 요청 미확인')
        else:
            total, after, same = result.landing_requests
            timing = f' · 진입 보고와 같은 시각 {same}건(선후 미확인)' if same else ''
            print(f'  자동 착륙 요청 {total}건 · 모드 진입 후 {after}건{timing}')
        if result.back_transition:
            print('  ' + result.back_transition)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
