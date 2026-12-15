#!/usr/bin/env python3
"""Legacy 온보드 추적기. UI의 3m/Bézier 미션과 별개이며 기본은 오프라인 설정검사다.

명시적 --execute에서만 지상 웨이포인트 → ARM/이륙 → 기존 PN → RTL을 실행한다.

수신:
  COMMAND_INT (지상국 mavlink_bridge_node): 풍선 GPS 위치
  UDP 16B (onboard detector.py): [detected, dx_px, dy_px, radius_px]
동작:
  0) 지상 대기: 첫 유효 웨이포인트 수신 시 ARM → TAKEOFF
  1) 이륙고도 도달 후 OFFBOARD 진입, 웨이포인트로 접근 (position setpoint)
  2) 5m 이내 진입 시 웨이포인트 고정 (lock)
  3) 카메라에 풍선 보이면 PN 가이던스 (acceleration setpoint)
  4) 비전 끊겨도 coast_timeout 동안 마지막 방향 유지
  5) 최소거리에서 3m 이상 멀어지면 통과 판정 → RTL
안전:
  - OFFBOARD 해제 시 다시 뺏지 않고 종료
"""
import argparse
from contextlib import ExitStack
import math
import socket
import struct
import time

import numpy as np
from pymavlink import mavutil

from common import (
    JumpFilter, CommandWatchdog, add_execution_options, validate_flight_options,
    target_message_ok, home_position, record_telemetry, telemetry_fresh, command, dist3_m, request_streams,
    send_acc, send_setpoint, target_ok, wait_fcu,
    M, PX4_AUTO, PX4_AUTO_LOITER, PX4_OFFBOARD,
)
from guidance import BearingPN, quat_to_rot


# ── 파라미터 ───────────────────────────────────────────────────────────
# 여기 값을 고치면 기본값이 바뀐다. 실행 옵션(--이름)으로 주면 그 값이 우선한다.
URL = 'udpin:0.0.0.0:14601'
BAUD = 921600
GROUND_SYS = 250
UDP_PORT = 15760
RATE = 60.0
TIMEOUT = 1.0
LOST = 5.0
MAX_DIST = 150.0
MIN_ALT = 5.0
MAX_ALT = 60.0
MAX_JUMP = 10.0
CONFIRM = 10
ALT_OFFSET = 0.0
LOCK_DIST = 5.0
OVERSHOOT_DIST = 3.0
COAST_TIMEOUT = 1.0          # 비전 끊김 시 마지막 방향으로 유지하는 시간 [s]
PN_GAIN = 4.0
PN_AMAX = 15.0
PN_FORWARD_ACC = 5.0
FX = 470.0  # 카메라 수평 초점거리 [px]. Camera Module 3, detector.py 640x360 기준 (4.74mm/1.4um x 640/4608)
FY = 470.0  # 카메라 수직 초점거리 [px]. 해상도/카메라를 바꾸면 같이 바꿀 것
TAKEOFF_ALT = 5.0            # 최소 이륙 고도 [m]. 이 고도 도달 후 OFFBOARD 진입, 표적 고도는 비행 중 상승
LOG = ''                     # 비행 로그 파일 경로 (비어있으면 stdout만)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    add_execution_options(ap)
    ap.add_argument('--url', default=URL)
    ap.add_argument('--baud', type=int, default=BAUD)
    ap.add_argument('--ground-sys', type=int, default=GROUND_SYS)
    ap.add_argument('--udp-port', type=int, default=UDP_PORT)
    ap.add_argument('--rate', type=float, default=RATE)
    ap.add_argument('--timeout', type=float, default=TIMEOUT)
    ap.add_argument('--lost', type=float, default=LOST)
    ap.add_argument('--max-dist', type=float, default=MAX_DIST)
    ap.add_argument('--min-alt', type=float, default=MIN_ALT)
    ap.add_argument('--max-alt', type=float, default=MAX_ALT)
    ap.add_argument('--max-jump', type=float, default=MAX_JUMP)
    ap.add_argument('--confirm', type=int, default=CONFIRM)
    ap.add_argument('--alt-offset', type=float, default=ALT_OFFSET)
    ap.add_argument('--lock-dist', type=float, default=LOCK_DIST)
    ap.add_argument('--overshoot-dist', type=float, default=OVERSHOOT_DIST)
    ap.add_argument('--coast-timeout', type=float, default=COAST_TIMEOUT,
                    help='비전 끊김 시 마지막 방향으로 유지하는 시간 [s]')
    ap.add_argument('--pn-gain', type=float, default=PN_GAIN)
    ap.add_argument('--pn-amax', type=float, default=PN_AMAX)
    ap.add_argument('--pn-forward-acc', type=float, default=PN_FORWARD_ACC)
    ap.add_argument('--fx', type=float, default=FX)
    ap.add_argument('--fy', type=float, default=FY)
    ap.add_argument('--takeoff-alt', type=float, default=TAKEOFF_ALT,
                    help='최소 이륙 고도 [m]. 이 고도 도달 후 OFFBOARD 진입, 표적 고도는 비행 중 상승')
    ap.add_argument('--log', default=LOG, help='비행 로그 파일 경로 (비어있으면 stdout만)')
    a = ap.parse_args(argv)
    try:
        validate_flight_options(a)
        positive=('lock_dist','overshoot_dist','coast_timeout','pn_gain','pn_amax','fx','fy','takeoff_alt')
        if (any(not math.isfinite(getattr(a,key)) or getattr(a,key)<=0 for key in positive)
                or not 1<=a.udp_port<=65535 or not a.min_alt<=a.takeoff_alt<=a.max_alt
                or not math.isfinite(a.pn_forward_acc) or a.pn_forward_acc<0
                or a.coast_timeout>a.timeout):raise ValueError('invalid_legacy_interceptor_configuration')
    except ValueError as error:ap.error(str(error))
    return a


def main(argv=None):
    a=parse_args(argv)
    if not a.execute:
        print('오프라인 설정검사 통과. Legacy PN/자동 ARM은 실행하지 않았습니다. 실제 I/O는 --execute가 필요합니다.')
        return 0
    with ExitStack() as resources:
        return run(a,resources)


def run(a,resources):

    logf = resources.enter_context(open(a.log, 'w')) if a.log else None

    def log(text):
        line = f'[{time.monotonic():.3f}] {text}'
        print(line, flush=True)
        if logf:
            logf.write(line + '\n')
            logf.flush()

    mav = mavutil.mavlink_connection(a.url, baud=a.baud, source_system=a.system_id, source_component=191)
    resources.callback(mav.close)
    wait_fcu(mav,timeout=a.connect_timeout,expected_system=a.system_id)
    log(f'FCU sys {mav.target_system} comp {mav.target_component}')

    request_streams(mav, [
        (M.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 50),
        (M.MAVLINK_MSG_ID_ATTITUDE_QUATERNION, 60),
        (M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 2),
    ])

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    resources.callback(sock.close)
    sock.bind(('127.0.0.1', a.udp_port))
    sock.setblocking(False)

    jump = JumpFilter(a.max_jump, a.confirm)
    pn = BearingPN(a.pn_gain, a.fx, a.fy, a.pn_amax, a.pn_forward_acc)

    target, t_rx, hold = None, None, None
    locked_target = None
    min_dist_after_lock = math.inf

    pos = home = landed = None
    home_alt_amsl = None
    vel_ned = np.zeros(3)
    R_bn = np.eye(3)
    armed = False
    was_offboard = False
    offboard_requested = False
    received,boot_times={},{}
    commands=CommandWatchdog()
    stream_start=last_setpoint=None

    detected = 0.0
    dx = dy = 0.0
    t_vis = 0.0

    t_start = time.monotonic()
    t_next = t_cmd = t_hb = t_log = 0.0

    while True:
        # --- vision UDP 수신 ---
        for _ in range(64):
            try:
                data, peer = sock.recvfrom(64)
                if peer[0]!='127.0.0.1' or len(data)!=16:continue
                det_flag, _dx, _dy, radius = struct.unpack('<4f', data)
                if (not all(math.isfinite(v) for v in (det_flag,_dx,_dy,radius))
                        or det_flag not in (0.,1.) or radius<0 or det_flag==1. and radius<=0):continue
                t_vis = time.monotonic()
                detected, dx, dy = det_flag, _dx, _dy
            except BlockingIOError:
                break

        # --- MAVLink 수신 ---
        msg = mav.recv_match(blocking=False)
        now = time.monotonic()
        if msg is not None:
            typ = msg.get_type()
            from_fcu = (msg.get_srcSystem() == mav.target_system
                        and msg.get_srcComponent() == mav.target_component)

            if typ=='COMMAND_ACK' and from_fcu:
                commands.receive(msg)
            if from_fcu and typ!='COMMAND_ACK':
                from_fcu=record_telemetry(msg,received,boot_times,now)
                if from_fcu:commands.observe(msg)

            if typ=='COMMAND_INT' and target_message_ok(msg,a):
                if locked_target is None:
                    t = (msg.x * 1e-7, msg.y * 1e-7, msg.z + a.alt_offset)
                    if home is None:
                        pass
                    elif not target_ok(t, home, a.max_dist, a.min_alt, a.max_alt):
                        if now - t_log > 2.0:
                            log(f'범위 밖 표적 거부: {t}')
                            t_log = now
                    elif jump(t):
                        target, t_rx = t, now
                    elif now - t_log > 2.0:
                        log(f'점프 표적 보류: {t}')
                        t_log = now
                else:
                    t=(msg.x*1e-7,msg.y*1e-7,msg.z+a.alt_offset)
                    if target_ok(t,home,a.max_dist,a.min_alt,a.max_alt) and dist3_m(t,locked_target)<=a.max_jump:
                        t_rx=now

            elif from_fcu and typ == 'GLOBAL_POSITION_INT':
                pos = (msg.lat * 1e-7, msg.lon * 1e-7, msg.relative_alt * 1e-3)
                vel_ned = np.array([msg.vx * 1e-2, msg.vy * 1e-2, msg.vz * 1e-2])

            elif from_fcu and typ == 'ATTITUDE_QUATERNION':
                R_bn = quat_to_rot(msg.q1, msg.q2, msg.q3, msg.q4)

            elif from_fcu and typ == 'HOME_POSITION':
                next_home,next_alt=home_position(msg)
                if commands.started and home is not None and (next_home!=home or next_alt!=home_alt_amsl):
                    log('home_reference_changed_after_control_start_restart_required')
                    if was_offboard or landed==M.MAV_LANDED_STATE_IN_AIR:
                        command(mav,M.MAV_CMD_DO_SET_MODE,M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,PX4_AUTO,PX4_AUTO_LOITER)
                    return 1
                home,home_alt_amsl=next_home,next_alt

            elif from_fcu and typ == 'EXTENDED_SYS_STATE':
                landed = msg.landed_state

            elif from_fcu and typ == 'HEARTBEAT':
                armed = bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
                in_offboard = (msg.custom_mode >> 16) & 0xFF == PX4_OFFBOARD
                if in_offboard and not offboard_requested:
                    log('다른 제어기의 OFFBOARD 상태: 제어권을 획득하지 않고 종료')
                    return 1
                if was_offboard and not in_offboard:
                    log('OFFBOARD 해제됨, 종료')
                    return
                if in_offboard and not was_offboard:
                    log('OFFBOARD 진입')
                was_offboard = was_offboard or in_offboard

        # --- heartbeat / 초기 대기 ---
        if now - t_hb > 1.0:
            t_hb = now
            mav.mav.heartbeat_send(M.MAV_TYPE_ONBOARD_CONTROLLER, M.MAV_AUTOPILOT_INVALID, 0, 0, 0)
            if home is None or home_alt_amsl is None:
                command(mav, M.MAV_CMD_REQUEST_MESSAGE, M.MAVLINK_MSG_ID_HOME_POSITION)
            if now - t_start > 3.0 and None in (pos, home, landed):
                log(f'대기: GLOBAL_POSITION_INT={pos is not None}, '
                    f'HOME_POSITION={home is not None}, '
                    f'EXTENDED_SYS_STATE={landed is not None}')

        if now < t_next or pos is None or home is None or home_alt_amsl is None:
            if now-t_start>a.connect_timeout and (pos is None or home is None or home_alt_amsl is None):
                log('필수 위치/홈 AMSL telemetry 수신 시간 초과')
                return 1
            time.sleep(0.002)
            continue
        t_next = now + 1.0 / a.rate

        failure=commands.failure(now)
        feedback_ok=telemetry_fresh(received,now,a.telemetry_timeout,attitude=True)
        if failure or not feedback_ok:
            stream_start=last_setpoint=None
            if failure or was_offboard or commands.started or now-t_start>a.connect_timeout:
                log(failure or 'FCU telemetry stale: 제어 종료')
                if was_offboard or landed==M.MAV_LANDED_STATE_IN_AIR:
                    command(mav,M.MAV_CMD_DO_SET_MODE,M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,PX4_AUTO,PX4_AUTO_LOITER)
                return 1
            continue

        # A frozen waypoint must still have a fresh accepted source heartbeat.
        age=math.inf if t_rx is None else now-t_rx
        fresh=age<a.timeout

        # --- lock / overshoot 판정 ---
        active_target = locked_target or target
        if fresh and active_target is not None:
            d_curr = dist3_m(pos, active_target)
            if locked_target is None and d_curr <= a.lock_dist:
                locked_target = target
                min_dist_after_lock = d_curr
                log(f'{a.lock_dist}m 이내 (dist={d_curr:.2f}m): 표적 고정 {locked_target}')
            elif locked_target is not None:
                if d_curr < min_dist_after_lock:
                    min_dist_after_lock = d_curr
                elif d_curr - min_dist_after_lock >= a.overshoot_dist:
                    log(f'통과 판정: 최소 {min_dist_after_lock:.2f}m → 현재 {d_curr:.2f}m. RTL.')
                    command(mav, M.MAV_CMD_NAV_RETURN_TO_LAUNCH)
                    return

        # --- 가이던스 ---
        vis_fresh = (now - t_vis) < 0.2
        vis_coast = (now - t_vis) < a.coast_timeout

        if fresh and detected > 0.5 and vis_fresh and was_offboard:
            # 비전 PN 가이던스
            a_cmd = pn.update(dx, dy, R_bn, vel_ned, t_vis)
            if a_cmd is not None:
                send_acc(mav, a_cmd[0], a_cmd[1], a_cmd[2])
                continue
        elif fresh and vis_coast and pn.has_lock and was_offboard:
            # 비전 끊김 → coast: 마지막 방향으로 전진
            a_cmd = pn.coast()
            if a_cmd is not None:
                send_acc(mav, a_cmd[0], a_cmd[1], a_cmd[2])
                continue
        else:
            pn.reset()

        # --- 웨이포인트 가이던스 (lock 후에도 source timeout 유지) ---
        if fresh:
            sp, hold = active_target, None
        elif active_target is None:
            sp = pos
        else:
            hold = hold or pos
            sp = hold
        send_setpoint(mav, *sp)
        if last_setpoint is None or now-last_setpoint>.5:stream_start=now
        last_setpoint=now

        if now - t_cmd < 1.0:
            continue

        if was_offboard and age > a.lost:
            if commands.request(mav,now,M.MAV_CMD_DO_SET_MODE, M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                    PX4_AUTO, PX4_AUTO_LOITER):
                t_cmd=now;log(f'표적 {age:.1f}s 끊김, Hold 요청')
        elif fresh and not armed and landed == M.MAV_LANDED_STATE_ON_GROUND:
            # 첫 유효 웨이포인트 수신 + 지상 → ARM
            if commands.request(mav,now,M.MAV_CMD_COMPONENT_ARM_DISARM, 1):
                t_cmd=now;log('ARM 요청')
        elif fresh and armed and landed == M.MAV_LANDED_STATE_ON_GROUND:
            # ARM 완료, 아직 지상 → TAKEOFF
            # PX4 NAV_TAKEOFF param7 is AMSL; the monitored height stays relative.
            if commands.request(mav,now,M.MAV_CMD_NAV_TAKEOFF,
                    0, 0, 0, float('nan'), float('nan'), float('nan'), home_alt_amsl+a.takeoff_alt,
                    relative_altitude=a.takeoff_alt):
                t_cmd=now;log(f'TAKEOFF 요청 → 상대 {a.takeoff_alt:.1f}m / AMSL {home_alt_amsl+a.takeoff_alt:.1f}m')
        elif (fresh and not was_offboard
              and landed == M.MAV_LANDED_STATE_IN_AIR
              and pos[2] >= a.takeoff_alt - 1.0 and stream_start is not None and now-stream_start>1.):
            # 이륙고도 도달 → OFFBOARD
            if commands.request(mav,now,M.MAV_CMD_DO_SET_MODE,M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,PX4_OFFBOARD):
                offboard_requested=True;t_cmd=now;log(f'OFFBOARD 요청, 표적 {sp}')


if __name__ == '__main__':
    raise SystemExit(main())
