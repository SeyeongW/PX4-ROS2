#!/usr/bin/env python3
"""PX4 쿼드 인터셉터(테일시터) 자동 센서·파라미터 점검 승인 및 90° 천이 단독 비행 테스트.

지상국(ground) 표적 수신 없이 파이썬 MAVLink만으로 PX4 센서·EKF2·GPS·배터리·수직 기립 자세 및
90° 기동 필수 파라미터(FD_FAIL_P/R, 피토관 비활성)를 자동 검증한 뒤, 이상이 없으면 아래 순서로 비행합니다.

동작 단계 (State Machine):
  0) PREFLIGHT        : PX4 센서/EKF2/GPS/배터리/Pre-Arm/기립각 + FD_FAIL_P·R 파라미터 검증 -> 자동 승인
  1) TAKEOFF          : 수직 자세(0°) 스트리밍 -> OFFBOARD 진입 -> ARM(시동) -> 10m 수직 이륙
  2) TRANSITION       : 속도·고도 폐루프 가속으로 고도 침하 없이 최대 90° 수평 자세까지 점진 천이
  3) CRUISE           : 고도 10m 유지 + 속도·양력 연동 폐루프(최대 90°)로 100m 고속 직선 순항
  4) TS_BRAKE_TO_HOVER: 100m 도달 후 폐루프 수평 감속 + 고도 유지로 급상승(Ballooning) 없이 수직 호버 복귀
  5) RTL_MONITOR      : 정지 호버 안정화 후 Offboard 중단 -> PX4 AUTO.RTL 인계 확인 및 착륙 관측
"""
import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import struct
import sys
import time

os.environ.setdefault('MAVLINK20', '1')  # ESTIMATOR_STATUS, EXTENDED_SYS_STATE 등 MAVLink v2 활성화

import numpy as np
from pymavlink import mavutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CommandWatchdog, M, PX4_AUTO, PX4_AUTO_LOITER, PX4_OFFBOARD,
    command, home_position, horiz_dist_m, record_telemetry,
    request_streams, telemetry_fresh, wait_fcu,
)
from guidance import quat_to_rot  # noqa: E402
from tailsitter_onboard import (  # noqa: E402
    confirm_auto_mode, nose_dir_to_quat_frd, send_attitude_target,
)


# ── 파라미터 ───────────────────────────────────────────────────────────────
# 여기 값을 고치면 기본값이 바뀌며, 실행 시 CLI 옵션(--이름)을 주면 그 값이 우선합니다.
URL = 'udpin:0.0.0.0:14601'   # FCU 연결 경로 (실기체 USB: /dev/ttyACM0, UART: /dev/ttyTHS1, SITL: udpin:0.0.0.0:14540)
BAUD = 921600                 # 시리얼 통신 속도 [bps]
SYSTEM_ID = 1                 # 대상 PX4 MAVLink system ID
RATE = 100.0                  # 자세/추력 제어 루프 주기 [Hz] (PX4 순정 mc_pos_control 100Hz와 동일)
CONNECT_TIMEOUT = 10.0        # 초기 PX4 하트비트 수신 대기 제한 시간 [s]
TELEMETRY_TIMEOUT = 0.5       # 비행 중 핵심 텔레메트리 신선도 허용 한계 [s]

# 발진 승인(센서·파라미터 점검) 기준 파라미터
PREFLIGHT_TIMEOUT = 20.0      # 센서 및 파라미터 점검 통과 최대 대기 시간 [s]
PREFLIGHT_HOLD = 2.0          # 모든 점검 항목이 연속 정상으로 유지되어야 승인하는 시간 [s]
MIN_SATELLITES = 6            # 최소 요구 GPS 위성 수 [개]
MAX_HDOP = 2.5                # 최대 허용 수평 위치 정밀도 저하율 (HDOP = eph / 100)
MIN_BATTERY_PCT = 20          # 최소 요구 배터리 잔량 [%]
MIN_BATTERY_V = 0.0           # 최소 요구 배터리 전압 [V] (0.0이면 비활성, 예: 6S 운용 시 21.6 권장)
MAX_PAD_TILT_DEG = 15.0       # 이륙 패드 수직 기립 허용 기울기 [deg] (전도 및 SENS_BOARD_ROT 오설정 감지)
MAX_HOME_OFFSET_M = 5.0       # 현재 GPS와 HOME_POSITION 간 허용 수평 거리 [m]
MAX_GROUND_DRIFT_MPS = 0.5    # 지상 정지 상태에서 허용하는 최대 EKF 속도 드리프트 [m/s]

# 인터셉터 비행 프로파일 및 90° 폐루프 제어 파라미터
TAKEOFF_ALT = 10.0            # 수직 이륙 및 순항 유지 목표 상대고도 [m]
ALT_TOL = 0.8                 # 이륙 완료 판정 고도 허용 오차 [m]
TAKEOFF_TIMEOUT = 25.0        # 수직 이륙 제한 시간 [s]
TRANSITION_TIME = 2.0         # 전방 가속 명령 램프업 천이 시간 [s] (실제 기울기는 속도·고도 폐루프가 결정)
CRUISE_DIST = 100.0           # 천이 완료 후 전진 직선 순항 목표 거리 [m]
CRUISE_SPEED = 15.0           # 인터셉터 전진 순항 목표 속도 [m/s]
LIFT_CRUISE_SPEED = 14.2      # 동체/핀 양력이 중력을 지지하는 기준 속도 [m/s] (시뮬 tailsitter_guidance.py 동일 기준)
MAX_TILT_DEG = 90.0           # 최대 허용 기수 숙임 각도 [deg] (90° = 노즈콘 수평 정면 지향)
HOVER_THRUST = None           # None이면 이륙 전 PX4의 MPC_THR_HOVER 파라미터를 자동으로 읽어 사용
BRAKE_MIN_TIME = 2.5          # 역천이 최소 감속 시간 [s]
BRAKE_MAX_SPEED = 2.0         # AUTO.RTL 인계 허용 최대 잔여 수평 속도 [m/s]

# 안전 한계(지오펜스·고도 범위) 파라미터
MIN_SAFE_ALT = 3.0            # 순항/감속 중 최소 안전 고도 하한 [m]
MAX_ALT = 40.0                # 비행 중 최대 고도 상한 [m]
MAX_DIST = 250.0              # 이륙점 기준 최대 수평 비행 반경 지오펜스 [m]
RTL_TIMEOUT = 180.0           # AUTO.RTL 전환 후 착륙/DISARM 확인 대기 한계 [s]
PX4_AUTO_RTL = 5              # PX4 custom submode 번호 (4=AUTO, 5=AUTO.RTL)


# ── PX4 MAVLink 센서 및 EKF2 상태 비트마스크 (피토관 제외) ─────────────────
REQ_SENSORS = (
    getattr(M, 'MAV_SYS_STATUS_SENSOR_3D_GYRO', 0x01)             # 3축 자이로스코프
    | getattr(M, 'MAV_SYS_STATUS_SENSOR_3D_ACCEL', 0x02)          # 3축 가속도계
    | getattr(M, 'MAV_SYS_STATUS_SENSOR_3D_MAG', 0x04)            # 3축 자력계
    | getattr(M, 'MAV_SYS_STATUS_SENSOR_ABSOLUTE_PRESSURE', 0x08) # 기압계(고도)
    | getattr(M, 'MAV_SYS_STATUS_SENSOR_GPS', 0x20)               # GPS 모듈
)
PREARM_BIT = getattr(M, 'MAV_SYS_STATUS_PREARM_CHECK', 0x10000000)  # PX4 Commander Pre-Arm 통과 비트

REQ_EKF = (
    getattr(M, 'ESTIMATOR_ATTITUDE', 0x01)          # 자세 추정 수렴
    | getattr(M, 'ESTIMATOR_VELOCITY_HORIZ', 0x02)  # 수평 속도 수렴
    | getattr(M, 'ESTIMATOR_VELOCITY_VERT', 0x04)   # 수직 속도 수렴
    | getattr(M, 'ESTIMATOR_POS_HORIZ_REL', 0x08)   # 로컬 상대 수평위치 수렴
    | getattr(M, 'ESTIMATOR_POS_HORIZ_ABS', 0x10)   # 글로벌 절대 수평위치 수렴 (AUTO.RTL 필수)
    | getattr(M, 'ESTIMATOR_POS_VERT_ABS', 0x20)    # 절대 수직위치 수렴
)
BAD_EKF = (
    getattr(M, 'ESTIMATOR_CONST_POS_MODE', 0x80)    # 센서 상실 상수 위치 폴백 모드
    | getattr(M, 'ESTIMATOR_GPS_GLITCH', 0x400)     # GPS 글리치 감지
    | getattr(M, 'ESTIMATOR_ACCEL_ERROR', 0x800)    # 가속도계 추정 오류
)
REQ_PARAMS = ('FD_FAIL_P', 'FD_FAIL_R', 'SYS_HAS_NUM_ASPD', 'MPC_THR_HOVER')


def decode_px4_param(msg) -> float:
    """PX4 byte-wise PARAM_VALUE 디코딩 (INT8/16/32 정수 파라미터의 IEEE-754 비트 재해석 대응)."""
    raw = float(msg.param_value)
    ptype = getattr(msg, 'param_type', getattr(M, 'MAV_PARAM_TYPE_REAL32', 9))
    fmt = {1: '<B', 2: '<b', 3: '<H', 4: '<h', 5: '<I', 6: '<i'}.get(ptype)
    if fmt is None:
        return raw
    packed = struct.pack('<f', raw)
    return float(struct.unpack(fmt, packed[:struct.calcsize(fmt)])[0])


def compute_interceptor_cmd(
    pos_ned, vel_ned, origin, dir_xy, yaw, alt_des, speed_des,
    hover_thrust, lift_speed, max_tilt_deg, trans_alpha, alt_int,
):
    """인터셉터 속도·고도 폐루프 SO(3) 쿼터니언 및 추력 산출 (시뮬 tailsitter_guidance.py 원리 기반, 최대 90°).

    - 저속 구간에서는 중력 보상(a_up ≈ 9.81)이 유지되어 고도 침하 없이 ~50° 대각선 가속 수행
    - 전진 속도가 붙어 동체/핀 양력(lift_frac)이 커질수록 a_up이 감소하여 최대 90° 수평 자세로 자연 진입
    - 실기체 양력이 부족해 고도가 내려가려 하면 고도 PID(alt_err, alt_int)가 즉시 기수를 필요한 각도만큼만
      살짝 들어 올려(예: 75°~85°) 10m 저고도에서도 바닥 침하를 방지
    - 요구 비추력 벡터 f_cmd의 방향(쿼터니언)과 크기(추력)를 정확히 일치시켜 0°~90° 전 구간 가속도 정합 보장
    """
    alt = float(origin[2] - pos_ned[2])
    vz = -float(vel_ned[2])
    v_fwd = float(vel_ned[0] * dir_xy[0] + vel_ned[1] * dir_xy[1])

    # 1) 횡방향 직선 회랑 복원 가속도 (이륙점 기준 dir_xy 직선 유지)
    along = max(0.0, float(np.dot(pos_ned[:2] - origin[:2], dir_xy)))
    lat_pos_err = (origin[:2] + along * dir_xy) - pos_ned[:2]
    lat_vel = vel_ned[:2] - v_fwd * dir_xy
    a_lat_xy = np.clip(1.8 * lat_pos_err - 2.0 * lat_vel, -6.0, 6.0)

    # 2) 전방 가속도 요구량: 공기저항 피드포워드 + 목표 순항속도 추종
    a_drag_ff = 3.5 * ((max(0.0, v_fwd) / max(speed_des, 1.0)) ** 2) + 1.2
    a_fwd = float(np.clip(a_drag_ff + 1.8 * (speed_des - v_fwd), 1.2, 12.0)) * trans_alpha

    # 3) 상방(-D) 지지 가속도: 속도 제곱 양력 감산 + 고도 PID 피드백 (무양력 실기체에서도 1g 전량 적분 보상 가능)
    lift_frac = min(1.0, (max(0.0, v_fwd) / max(lift_speed, 1.0)) ** 2) if lift_speed > 0 else 0.0
    a_up = 9.81 * (1.0 - 0.94 * lift_frac) + 4.5 * (alt_des - alt) + 2.8 * alt_int - 3.4 * vz
    horiz_mag = math.hypot(a_fwd, float(np.linalg.norm(a_lat_xy * trans_alpha)))
    min_a_up = 0.0 if max_tilt_deg >= 90.0 else horiz_mag / max(math.tan(math.radians(max_tilt_deg)), 1e-3)
    a_up = float(np.clip(a_up, min_a_up, 15.0))

    # 4) 3차원 비추력 벡터 f_cmd -> Wings-Level(Roll=0°) 쿼터니언 및 크기 비례 추력
    a_horiz_xy = a_fwd * dir_xy + a_lat_xy * trans_alpha
    f_cmd = np.array([a_horiz_xy[0], a_horiz_xy[1], -a_up], dtype=float)
    f_mag = float(np.linalg.norm(f_cmd))
    nose_ned = f_cmd / f_mag if f_mag > 1e-3 else np.array([0.0, 0.0, -1.0])

    q_cmd = nose_dir_to_quat_frd(nose_ned, yaw_fallback=yaw)
    thrust = float(np.clip(hover_thrust * (f_mag / 9.81), 0.08, 0.94))
    tilt_deg = math.degrees(math.acos(float(np.clip(-nose_ned[2], -1.0, 1.0))))
    return q_cmd, thrust, tilt_deg


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--execute', action='store_true', help='센서·파라미터 자동 승인 통과 시 실제 시동·비행 실행')
    ap.add_argument('--preflight-only', action='store_true', help='시동 없이 PX4 센서 및 파라미터 상태만 점검')
    ap.add_argument('--url', default=URL, help='FCU MAVLink 연결 경로')
    ap.add_argument('--baud', type=int, default=BAUD)
    ap.add_argument('--system-id', type=int, default=SYSTEM_ID)
    ap.add_argument('--rate', type=float, default=RATE, help='제어 루프 주기 [Hz]')
    ap.add_argument('--connect-timeout', type=float, default=CONNECT_TIMEOUT)
    ap.add_argument('--telemetry-timeout', type=float, default=TELEMETRY_TIMEOUT)

    # 센서·파라미터 승인 옵션
    ap.add_argument('--preflight-timeout', type=float, default=PREFLIGHT_TIMEOUT)
    ap.add_argument('--preflight-hold', type=float, default=PREFLIGHT_HOLD)
    ap.add_argument('--min-satellites', type=int, default=MIN_SATELLITES)
    ap.add_argument('--max-hdop', type=float, default=MAX_HDOP)
    ap.add_argument('--min-battery-pct', type=float, default=MIN_BATTERY_PCT)
    ap.add_argument('--min-battery-v', type=float, default=MIN_BATTERY_V)
    ap.add_argument('--max-pad-tilt-deg', type=float, default=MAX_PAD_TILT_DEG)

    # 인터셉터 비행 프로파일 옵션
    ap.add_argument('--takeoff-alt', type=float, default=TAKEOFF_ALT, help='수직 이륙 및 순항 고도 [m]')
    ap.add_argument('--alt-tol', type=float, default=ALT_TOL)
    ap.add_argument('--transition-time', type=float, default=TRANSITION_TIME)
    ap.add_argument('--cruise-dist', type=float, default=CRUISE_DIST, help='천이 후 순항 거리 [m]')
    ap.add_argument('--cruise-speed', type=float, default=CRUISE_SPEED, help='순항 목표 속도 [m/s]')
    ap.add_argument('--lift-cruise-speed', type=float, default=LIFT_CRUISE_SPEED,
                    help='양력이 중력을 지지하는 기준 속도 [m/s] (양력 미확인 기체는 크게 주면 보수적 비행)')
    ap.add_argument('--max-tilt-deg', type=float, default=MAX_TILT_DEG, help='최대 기수 숙임 각도 [deg] (기본 90°)')
    ap.add_argument('--hover-thrust', type=float, default=HOVER_THRUST,
                    help='수동 지정 호버링 추력 [0.12~0.90]. 생략 시 PX4 MPC_THR_HOVER 자동 적용')
    ap.add_argument('--brake-time', type=float, default=BRAKE_MIN_TIME)
    ap.add_argument('--heading-deg', type=float, default=None, help='순항 방위각 [deg]. 미지정 시 패드 정면(+X_b) 유지')
    ap.add_argument('--min-safe-alt', type=float, default=MIN_SAFE_ALT)
    ap.add_argument('--max-alt', type=float, default=MAX_ALT)
    ap.add_argument('--max-dist', type=float, default=MAX_DIST)
    ap.add_argument('--rtl-timeout', type=float, default=RTL_TIMEOUT)
    ap.add_argument('--log', default='', help='로그 저장 파일 경로')
    a = ap.parse_args(argv)
    if a.execute and a.preflight_only:
        ap.error('cannot combine --execute and --preflight-only')
    if not (25.0 <= a.max_tilt_deg <= 90.0) or (a.hover_thrust is not None and not (0.12 <= a.hover_thrust <= 0.90)):
        ap.error('max_tilt_deg must be in [25, 90] and hover_thrust in [0.12, 0.90]')
    return a


def check_px4_preflight(now, a, rx_t, sens, params, pos_g, vel_ned, R_bn, home, landed):
    """PX4 발진 전 센서·EKF2·GPS·자세·90° 기동 파라미터 점검 -> 이상 항목 리스트 반환(빈 리스트면 승인)."""
    errs = []
    hb, ss, est, gps = (sens.get(k) for k in ('HEARTBEAT', 'SYS_STATUS', 'ESTIMATOR_STATUS', 'GPS_RAW_INT'))

    # 1) FCU 하트비트: PX4 펌웨어 여부, 지상 대기(STANDBY), 비무장 및 비-OFFBOARD 확인
    if hb is None or now - sens.get('HEARTBEAT_t', -9e9) > 2.0:
        errs.append('HEARTBEAT 미수신')
    else:
        if hb.autopilot != M.MAV_AUTOPILOT_PX4:
            errs.append('PX4 펌웨어 아님')
        if hb.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED:
            errs.append('이미 ARM 상태')
        if ((hb.custom_mode >> 16) & 0xFF) == PX4_OFFBOARD:
            errs.append('이미 OFFBOARD 상태')
        if hb.system_status != M.MAV_STATE_STANDBY:
            errs.append(f'STANDBY 아님(state={hb.system_status})')

    # 2) SYS_STATUS: 필수 센서(자이로/가속도/자력/기압/GPS, 피토관 제외) 건전성, Pre-Arm 비트, 배터리
    if ss is None or now - sens.get('SYS_STATUS_t', -9e9) > 2.5:
        errs.append('SYS_STATUS 미수신')
    else:
        ok_mask = ss.onboard_control_sensors_present & ss.onboard_control_sensors_enabled & ss.onboard_control_sensors_health
        if (ok_mask & REQ_SENSORS) != REQ_SENSORS:
            errs.append('필수 센서(IMU/MAG/BARO/GPS) 비정상')
        if ((ss.onboard_control_sensors_present & ss.onboard_control_sensors_enabled & PREARM_BIT)
                and not (ss.onboard_control_sensors_health & PREARM_BIT)):
            errs.append('PX4 Pre-Arm 실패')
        if 0 <= ss.battery_remaining < a.min_battery_pct:
            errs.append(f'배터리 잔량 부족({ss.battery_remaining}% < {a.min_battery_pct}%)')
        if a.min_battery_v > 0.0:
            vb = getattr(ss, 'voltage_battery', 65535)
            if vb in (0, 65535) or vb * 1e-3 < a.min_battery_v:
                errs.append(f'배터리 전압 부족({vb * 1e-3:.2f}V < {a.min_battery_v:.2f}V)')

    # 3) ESTIMATOR_STATUS: EKF2 자세/속도/위치 수렴 및 이노베이션 게이트 비율(< 1.0) 확인
    if est is None or now - sens.get('ESTIMATOR_STATUS_t', -9e9) > 2.5:
        errs.append('ESTIMATOR_STATUS 미수신')
    else:
        if (est.flags & REQ_EKF) != REQ_EKF or (est.flags & BAD_EKF):
            errs.append(f'EKF2 불량(flags=0x{est.flags:x})')
        if any(not math.isfinite(r) or r >= 1.0 for r in (est.vel_ratio, est.pos_horiz_ratio, est.pos_vert_ratio)):
            errs.append('EKF2 이노베이션 비율 초과(>=1.0)')

    # 4) GPS_RAW_INT: 3D Fix(3) 이상, 최소 위성 수, HDOP 기준 확인
    if gps is None or now - sens.get('GPS_RAW_INT_t', -9e9) > 2.5:
        errs.append('GPS 미수신')
    else:
        hdop_bad = 0 < getattr(gps, 'eph', 0) < 65535 and (gps.eph * 0.01 > a.max_hdop)
        if gps.fix_type < 3 or gps.satellites_visible < a.min_satellites or hdop_bad:
            errs.append(f'GPS 불량(fix={gps.fix_type}, sats={gps.satellites_visible})')

    # 5) 90° 인터셉터 기동 필수 PX4 파라미터 확인 (전복 오판 차단 & 피토관 비활성 확인)
    missing_p = [p for p in REQ_PARAMS if p not in params]
    if missing_p:
        errs.append(f'PX4 파라미터 조회 중({",".join(missing_p)})')
    else:
        fd_p, fd_r = params['FD_FAIL_P'], params['FD_FAIL_R']
        aspd, fc_hover = params['SYS_HAS_NUM_ASPD'], params['MPC_THR_HOVER']
        if int(round(aspd)) != 0:
            errs.append(f'피토관 미사용 설정 필요(SYS_HAS_NUM_ASPD={int(round(aspd))} -> 0으로 변경)')
        if a.hover_thrust is None and (not math.isfinite(fc_hover) or not (0.12 <= fc_hover <= 0.90)):
            errs.append(f'PX4 MPC_THR_HOVER 범위 비정상({fc_hover:.3f})')
        if a.max_tilt_deg >= 60.0 and not (fd_p == 0.0 or fd_p > a.max_tilt_deg + 5.0):
            errs.append(f'전복 감지 피치 제한 걸림(FD_FAIL_P={fd_p:.0f}° -> 0으로 비활성화 필요)')
        # Pitch -90° 부근에서는 ZYX 오일러 각 특이점으로 Roll 값도 ±180°로 튈 수 있으므로 FD_FAIL_R=0 필수
        if a.max_tilt_deg >= 80.0 and fd_r != 0.0:
            errs.append(f'90° 오일러 특이점 롤 오판 방지 필요(FD_FAIL_R={fd_r:.0f}° -> 0으로 비활성화 필요)')

    # 6) 로컬/글로벌 위치 신선도, 지면 착륙, HOME 정합성, 패드 수직 기립 각도 확인
    if not telemetry_fresh(rx_t, now, a.telemetry_timeout, attitude=True, local_position=True) or sens.get('n_loc', 0) < 5:
        errs.append('위치/자세 초기 텔레메트리 대기')
    if landed != M.MAV_LANDED_STATE_ON_GROUND:
        errs.append('지면 착륙 상태 아님')
    if home is None or pos_g is None or horiz_dist_m(home[0], home[1], pos_g[0], pos_g[1]) > MAX_HOME_OFFSET_M:
        errs.append('HOME 미확보 또는 현재 위치와 오차 과대')
    if float(np.linalg.norm(vel_ned)) > MAX_GROUND_DRIFT_MPS:
        errs.append('지상 정지 중 EKF 속도 드리프트 감지')

    tilt = math.degrees(math.acos(float(np.clip(R_bn[2, 2], -1.0, 1.0))))
    if tilt > a.max_pad_tilt_deg:
        errs.append(f'패드 수직 기립 기울기 초과({tilt:.1f}° > {a.max_pad_tilt_deg:.1f}°; 전도/SENS_BOARD_ROT 확인)')
    return errs


def run(a, resources):
    logf = resources.enter_context(open(a.log, 'w', encoding='utf-8')) if a.log else None

    def log(text):
        line = f'[{time.monotonic():.3f}] {text}'
        print(line, flush=True)
        if logf:
            logf.write(line + '\n')
            logf.flush()

    mav = mavutil.mavlink_connection(a.url, baud=a.baud, source_system=a.system_id, source_component=191)
    resources.callback(mav.close)
    wait_fcu(mav, timeout=a.connect_timeout, expected_system=a.system_id)
    log(f'FCU 연결 완료: sys={mav.target_system} comp={mav.target_component}')

    ctrl_hz = min(100, max(50, int(round(a.rate))))
    request_streams(mav, [
        (M.MAVLINK_MSG_ID_SYS_STATUS, 5),
        (M.MAVLINK_MSG_ID_ESTIMATOR_STATUS, 5),
        (M.MAVLINK_MSG_ID_GPS_RAW_INT, 5),
        (M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5),
        (M.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 25),
        (M.MAVLINK_MSG_ID_LOCAL_POSITION_NED, ctrl_hz),
        (M.MAVLINK_MSG_ID_ATTITUDE_QUATERNION, ctrl_hz),
    ])
    command(mav, M.MAV_CMD_REQUEST_MESSAGE, M.MAVLINK_MSG_ID_HOME_POSITION)
    for pname in REQ_PARAMS:
        mav.mav.param_request_read_send(mav.target_system, mav.target_component, pname.encode('ascii'), -1)

    cmds = CommandWatchdog(takeoff_timeout=TAKEOFF_TIMEOUT)
    rx_t, boot_t, sens, params = {}, {}, {'n_loc': 0}, {}
    pos_g = home = landed = origin = cruise_p0 = stream_t0 = pass_t0 = None
    pos_ned, vel_ned, R_bn = np.zeros(3), np.zeros(3), np.eye(3)
    armed = was_offboard = offboard_req = False
    yaw = vz_int = alt_int = t_next = t_cmd = t_hb = t_log = 0.0
    prev_ctrl_t = None
    hover_thr = a.hover_thrust or 0.50
    stage, stage_t0 = 'PREFLIGHT', time.monotonic()

    try:
        while True:
            # 1. MAVLink 수신 큐 처리
            for _ in range(128):
                msg = mav.recv_match(blocking=False)
                if msg is None:
                    break
                if (msg.get_srcSystem(), msg.get_srcComponent()) != (mav.target_system, mav.target_component):
                    continue
                now, typ = time.monotonic(), msg.get_type()
                if typ == 'COMMAND_ACK':
                    cmds.receive(msg)
                elif typ == 'PARAM_VALUE':
                     raw_id = msg.param_id.decode('ascii', 'ignore') if isinstance(msg.param_id, bytes) else str(msg.param_id)
                     params[raw_id.rstrip('\x00')] = decode_px4_param(msg)
                elif record_telemetry(msg, rx_t, boot_t, now):
                    cmds.observe(msg)
                    sens[typ], sens[f'{typ}_t'] = msg, now
                    if typ == 'GLOBAL_POSITION_INT':
                        pos_g = (msg.lat * 1e-7, msg.lon * 1e-7, msg.relative_alt * 1e-3)
                    elif typ == 'LOCAL_POSITION_NED':
                        pos_ned = np.array([msg.x, msg.y, msg.z], dtype=float)
                        vel_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=float)
                        sens['n_loc'] += 1
                    elif typ == 'ATTITUDE_QUATERNION':
                        R_bn = quat_to_rot(msg.q1, msg.q2, msg.q3, msg.q4)
                    elif typ == 'HOME_POSITION':
                        home, _ = home_position(msg)
                    elif typ == 'EXTENDED_SYS_STATE':
                        landed = msg.landed_state
                    elif typ == 'HEARTBEAT':
                        armed = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
                        main_m = (msg.custom_mode >> 16) & 0xFF
                        if stage != 'RTL_MONITOR':
                            if main_m == PX4_OFFBOARD and not offboard_req:
                                log('외부 제어기의 OFFBOARD 점유 감지 -> 안전 종료')
                                return 1
                            if was_offboard and main_m != PX4_OFFBOARD:
                                log('조종사 RC 모드 전환(OFFBOARD 해제) 감지 -> 제어권 즉시 반환')
                                return 0
                            was_offboard = was_offboard or (main_m == PX4_OFFBOARD)
                        elif main_m != PX4_AUTO:
                            log('RTL 중 조종사 수동 모드 개입 감지 -> 모니터링 종료')
                            return 0
                elif typ in ('SYS_STATUS', 'ESTIMATOR_STATUS', 'GPS_RAW_INT'):
                    sens[typ], sens[f'{typ}_t'] = msg, now

            now = time.monotonic()

            # 2. 1Hz 온보드 하트비트 전송 및 미수신 HOME / 파라미터 재요청
            if now - t_hb >= 1.0:
                t_hb = now
                mav.mav.heartbeat_send(M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0, 0)
                if home is None:
                    command(mav, M.MAV_CMD_REQUEST_MESSAGE, M.MAVLINK_MSG_ID_HOME_POSITION)
                if stage == 'PREFLIGHT':
                    for pname in REQ_PARAMS:
                        if pname not in params:
                            mav.mav.param_request_read_send(
                                mav.target_system, mav.target_component, pname.encode('ascii'), -1
                            )

            if now < t_next:
                time.sleep(0.001)
                continue
            dt_loop = float(np.clip(now - prev_ctrl_t, 1e-3, 0.05)) if prev_ctrl_t is not None else (1.0 / a.rate)
            prev_ctrl_t = now
            t_next = now + 1.0 / a.rate

            # ── STAGE 0: PX4 자동 센서·파라미터 점검 및 발진 승인 게이트 ───────
            if stage == 'PREFLIGHT':
                errs = check_px4_preflight(now, a, rx_t, sens, params, pos_g, vel_ned, R_bn, home, landed)
                if not errs:
                    if pass_t0 is None:
                        pass_t0 = now
                        log(f'센서·파라미터 1차 통과 -> {a.preflight_hold:.1f}초 연속 안정성 확인 중...')
                    if now - pass_t0 >= a.preflight_hold:
                        yaw = (math.radians(a.heading_deg) if a.heading_deg is not None
                               else (math.atan2(R_bn[1, 0], R_bn[0, 0]) if math.hypot(R_bn[0, 0], R_bn[1, 0]) > 0.2 else 0.0))
                        hover_thr = float(a.hover_thrust if a.hover_thrust is not None else params['MPC_THR_HOVER'])
                        thr_src = 'CLI' if a.hover_thrust is not None else 'PX4 MPC_THR_HOVER'
                        gps, ss = sens['GPS_RAW_INT'], sens['SYS_STATUS']
                        log(f'[PREFLIGHT APPROVED] 승인 완료! (위성={gps.satellites_visible}기, 배터리={ss.battery_remaining}%, '
                            f'호버추력={hover_thr:.3f}[{thr_src}], FD_FAIL_P/R={params["FD_FAIL_P"]:.0f}/{params["FD_FAIL_R"]:.0f}, '
                            f'최대천이각={a.max_tilt_deg:.0f}°, 방위각={(math.degrees(yaw) % 360):.1f}°)')
                        if a.preflight_only:
                            return 0
                        origin, stage, stage_t0 = pos_ned.copy(), 'TAKEOFF', now
                        log(f'[STAGE -> TAKEOFF] 수직 자세 스트리밍 시작 -> 시동 및 {a.takeoff_alt:.1f}m 이륙 개시')
                else:
                    pass_t0 = None
                    if now - t_log >= 1.0:
                        t_log = now
                        log(f'[PREFLIGHT 대기] {"; ".join(errs)}')
                    if now - stage_t0 > a.preflight_timeout:
                        log(f'[PREFLIGHT REJECTED] 제한시간 초과: {"; ".join(errs)}')
                        return 1
                continue

            # ── STAGE 5: PX4 AUTO.RTL 복귀 및 착륙 완료 관측 ───────────────────
            if stage == 'RTL_MONITOR':
                if not armed and landed == M.MAV_LANDED_STATE_ON_GROUND:
                    log('[MISSION COMPLETE] RTL 복귀·착륙 및 시동 정지(DISARM) 확인 완료!')
                    return 0
                if now - stage_t0 > a.rtl_timeout:
                    log(f'[RTL TIMEOUT] {a.rtl_timeout:.0f}s 내 착륙 미확인 (PX4 AUTO.RTL은 유지됨)')
                    return 1
                continue

            # ── 비행 중 공통 안전 감시 (명령 타임아웃, 텔레메트리 신선도, 지오펜스/고도) ──
            alt = float(origin[2] - pos_ned[2])
            hdist = math.hypot(float(pos_ned[0] - origin[0]), float(pos_ned[1] - origin[1]))
            err = cmds.failure(now)
            if (err or not telemetry_fresh(rx_t, now, a.telemetry_timeout, attitude=True, local_position=True)
                    or hdist > a.max_dist or alt > a.max_alt
                    or (stage in ('CRUISE', 'TS_BRAKE_TO_HOVER') and alt < a.min_safe_alt)):
                log(f'[SAFETY ABORT] {err or f"범위/텔레메트리 이탈(hdist={hdist:.1f}m, alt={alt:.1f}m)"} -> 즉시 복귀')
                if was_offboard or offboard_req or armed:
                    if not confirm_auto_mode(mav, PX4_AUTO_RTL, log):
                        confirm_auto_mode(mav, PX4_AUTO_LOITER, log)
                return 1

            dir_xy = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)

            # ── STAGE 1: OFFBOARD 진입, 시동(ARM) 및 10m 수직 이륙 ─────────────
            if stage == 'TAKEOFF':
                if not armed:
                    send_attitude_target(mav, nose_dir_to_quat_frd(np.array([0., 0., -1.]), yaw), 0.15)
                    if stream_t0 is None:
                        stream_t0 = now
                else:
                    kx = float(np.clip(-0.08 * (pos_ned[0] - origin[0]) - 0.12 * vel_ned[0], -0.15, 0.15))
                    ky = float(np.clip(-0.08 * (pos_ned[1] - origin[1]) - 0.12 * vel_ned[1], -0.15, 0.15))
                    vz_err = float(np.clip(0.8 * (a.takeoff_alt - alt), -1.5, 3.0)) - (-float(vel_ned[2]))
                    if landed == M.MAV_LANDED_STATE_IN_AIR:
                        vz_int = float(np.clip(vz_int + vz_err * dt_loop, -2.0, 2.0))
                    thr = float(np.clip(hover_thr + 0.06 * vz_err + 0.025 * vz_int,
                                        max(0.10, hover_thr * 0.50), min(0.92, hover_thr + 0.30)))
                    send_attitude_target(mav, nose_dir_to_quat_frd(np.array([kx, ky, -1.]), yaw), thr)

                if now - t_cmd >= 1.0:
                    if not was_offboard and now - stream_t0 >= 1.0:
                        if cmds.request(mav, now, M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_OFFBOARD):
                            offboard_req, t_cmd = True, now
                            log('PX4 OFFBOARD 모드 전환 요청')
                    elif was_offboard and not armed:
                        if cmds.request(mav, now, M.MAV_CMD_COMPONENT_ARM_DISARM, 1):
                            t_cmd = now
                            log('ARM 시동 요청 (쿼드 인터셉터 수직 이륙)')

                if armed and alt >= a.takeoff_alt - a.alt_tol:
                    stage, stage_t0, alt_int = 'TRANSITION', now, 0.0
                    log(f'[STAGE -> TRANSITION] 고도 {alt:.1f}m 도달 -> 폐루프 가속 천이 개시 (최대 {a.max_tilt_deg:.0f}°)')

            # ── STAGE 2: 속도·고도 폐루프 가속 천이 (0° -> 최대 90° 점진 전환) ──
            elif stage == 'TRANSITION':
                dt = now - stage_t0
                trans_alpha = min(1.0, dt / a.transition_time)
                alt_int = float(np.clip(alt_int + (a.takeoff_alt - alt) * dt_loop, -4.0, 4.5))
                q_cmd, thr, tilt_deg = compute_interceptor_cmd(
                    pos_ned, vel_ned, origin, dir_xy, yaw, a.takeoff_alt, a.cruise_speed,
                    hover_thr, a.lift_cruise_speed, a.max_tilt_deg, trans_alpha, alt_int,
                )
                send_attitude_target(mav, q_cmd, thr)

                if dt >= a.transition_time:
                    cruise_p0, stage, stage_t0 = pos_ned.copy(), 'CRUISE', now
                    spd = math.hypot(float(vel_ned[0]), float(vel_ned[1]))
                    log(f'[STAGE -> CRUISE] 천이 완료(속도={spd:.1f}m/s, 기울기={tilt_deg:.1f}°) '
                        f'-> {a.cruise_dist:.1f}m 직선 순항 시작')

            # ── STAGE 3: 고도 10m 유지 100m 고속 수평 순항 (최대 90° 허용) ──────
            elif stage == 'CRUISE':
                prog = float(np.dot(pos_ned[:2] - cruise_p0[:2], dir_xy))
                if prog >= a.cruise_dist:
                    stage, stage_t0 = 'TS_BRAKE_TO_HOVER', now
                    log(f'[STAGE -> TS_BRAKE_TO_HOVER] {prog:.1f}m 순항 완료(고도={alt:.2f}m) -> 폐루프 역천이 감속 개시')
                    continue

                alt_int = float(np.clip(alt_int + (a.takeoff_alt - alt) * dt_loop, -4.0, 4.5))
                q_cmd, thr, tilt_deg = compute_interceptor_cmd(
                    pos_ned, vel_ned, origin, dir_xy, yaw, a.takeoff_alt, a.cruise_speed,
                    hover_thr, a.lift_cruise_speed, a.max_tilt_deg, 1.0, alt_int,
                )
                send_attitude_target(mav, q_cmd, thr)

                if now - t_log >= 1.0:
                    t_log = now
                    spd = math.hypot(float(vel_ned[0]), float(vel_ned[1]))
                    log(f'[CRUISE] 거리={prog:5.1f}/{a.cruise_dist:.1f}m | 속도={spd:4.1f}m/s | '
                        f'고도={alt:4.2f}m | 기울기={tilt_deg:4.1f}°')

            # ── STAGE 4: 폐루프 역천이 감속(Ballooning 억제) -> AUTO.RTL 인계 ───
            elif stage == 'TS_BRAKE_TO_HOVER':
                dt = now - stage_t0
                v_fwd = float(vel_ned[0] * dir_xy[0] + vel_ned[1] * dir_xy[1])
                spd_horiz = math.hypot(float(vel_ned[0]), float(vel_ned[1]))
                vz = -float(vel_ned[2])

                # 잔여 전진 속도에 비례한 역방향 감속 가속도 + 급상승(Ballooning) 억제 고도 PD 제어
                a_brake_xy = -np.clip(2.2 * vel_ned[:2], -6.5, 6.5)
                lift_frac = min(1.0, (max(0.0, v_fwd) / max(a.lift_cruise_speed, 1.0)) ** 2)
                a_up = float(np.clip(9.81 * (1.0 - 0.85 * lift_frac) + 3.0 * (a.takeoff_alt - alt) - 2.8 * vz, 2.5, 14.0))
                f_brake = np.array([a_brake_xy[0], a_brake_xy[1], -a_up], dtype=float)
                f_mag = float(np.linalg.norm(f_brake))
                q_brake = nose_dir_to_quat_frd(f_brake / f_mag, yaw_fallback=yaw)
                thr = float(np.clip(hover_thr * (f_mag / 9.81), 0.10, 0.88))
                send_attitude_target(mav, q_brake, thr)

                # 최소 감속 시간 경과 & 수평 속도 안정화(또는 최대 +2초 경과) 시 AUTO.RTL 인계
                if (dt >= a.brake_time and spd_horiz <= BRAKE_MAX_SPEED) or dt >= a.brake_time + 2.0:
                    log(f'[STAGE -> RTL] 감속 완료(잔여속도={spd_horiz:.2f}m/s, 고도={alt:.2f}m) -> PX4 AUTO.RTL 인계')
                    if not confirm_auto_mode(mav, PX4_AUTO_RTL, log):
                        confirm_auto_mode(mav, PX4_AUTO_LOITER, log)
                        return 1
                    stage, stage_t0 = 'RTL_MONITOR', time.monotonic()

    except KeyboardInterrupt:
        log('[USER INTERRUPT] Ctrl+C 감지 -> Offboard 중단 및 복귀 전환')
        if stage != 'PREFLIGHT' and (was_offboard or offboard_req or armed):
            if not confirm_auto_mode(mav, PX4_AUTO_RTL, log):
                confirm_auto_mode(mav, PX4_AUTO_LOITER, log)
        return 130


def main(argv=None):
    a = parse_args(argv)
    if not a.execute and not a.preflight_only:
        print(f'오프라인 설정검사 통과 ({a.takeoff_alt:.0f}m 이륙 -> 최대 {a.max_tilt_deg:.0f}° 천이 '
              f'-> {a.cruise_dist:.0f}m 순항 -> RTL). 센서·파라미터 점검: --preflight-only / 실행: --execute')
        return 0
    with ExitStack() as resources:
        return run(a, resources)


if __name__ == '__main__':
    raise SystemExit(main())
