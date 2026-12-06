"""Unit and fake-FCU tests for drone/tailsitter_flight_test.py (90-deg interceptor mode)."""
import importlib.util
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ONBOARD = Path(__file__).resolve().parents[3] / 'drone'
if str(ONBOARD) not in sys.path:
    sys.path.insert(0, str(ONBOARD))
import common  # noqa: E402


def load_mod():
    spec = importlib.util.spec_from_file_location('tested_ts_flight', ONBOARD / 'tailsitter_flight_test.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def msg(kind, **kw):
    return SimpleNamespace(get_type=lambda: kind, get_srcSystem=lambda: 1, get_srcComponent=lambda: 1, **kw)


def px4_int32_param(name: str, val: int):
    """Encode INT32 parameter using PX4's byte-wise IEEE-754 float union."""
    fval = struct.unpack('<f', struct.pack('<i', int(val)))[0]
    return msg('PARAM_VALUE', param_id=name.encode('ascii'), param_value=fval, param_type=6)


def test_default_cli_opens_no_transport(monkeypatch):
    mod = load_mod()
    monkeypatch.setattr(mod.mavutil, 'mavlink_connection', lambda *a, **k: pytest.fail('opened I/O'))
    assert mod.main([]) == 0


@pytest.mark.parametrize('fault', [
    'none', 'gyro_bad', 'mag_bad', 'prearm_fail', 'ekf_const_pos', 'ekf_ratio',
    'gps_sats', 'gps_fix', 'batt_low', 'tilted_90deg', 'armed',
    'fd_fail_p_default60', 'fd_fail_r_default60', 'pitot_enabled',
])
def test_preflight_sensor_and_param_gate(monkeypatch, fault):
    mod = load_mod()
    clk, step, sent_att, param_q = [100.0], [0], [], []
    monkeypatch.setattr(mod, 'time', SimpleNamespace(
        monotonic=lambda: clk.__setitem__(0, clk[0] + 0.01) or clk[0], sleep=lambda _: None))

    base = mod.REQ_SENSORS | mod.PREARM_BIT
    health = (base & ~0x01 if fault == 'gyro_bad' else
              base & ~0x04 if fault == 'mag_bad' else
              base & ~mod.PREARM_BIT if fault == 'prearm_fail' else base)
    ekf = mod.REQ_EKF | (0x80 if fault == 'ekf_const_pos' else 0)
    quat = (math.sqrt(0.5), 0., math.sqrt(0.5), 0.) if fault == 'tilted_90deg' else (1., 0., 0., 0.)
    fd_p = 60 if fault == 'fd_fail_p_default60' else 0
    fd_r = 60 if fault == 'fd_fail_r_default60' else 0
    aspd = 1 if fault == 'pitot_enabled' else 0

    def req_param(_sys, _comp, name_bytes, _idx):
        pname = name_bytes.decode('ascii').rstrip('\x00')
        if pname == 'MPC_THR_HOVER':
            param_q.append(msg('PARAM_VALUE', param_id=b'MPC_THR_HOVER', param_value=0.62, param_type=9))
            return
        val = {'FD_FAIL_P': fd_p, 'FD_FAIL_R': fd_r, 'SYS_HAS_NUM_ASPD': aspd}[pname]
        param_q.append(px4_int32_param(pname, val))

    def recv_match(**_):
        if param_q:
            return param_q.pop(0)
        step[0] += 1
        s, t = step[0] % 9, step[0] * 10
        if s == 0:
            return msg('HEARTBEAT', autopilot=common.M.MAV_AUTOPILOT_PX4,
                       base_mode=common.M.MAV_MODE_FLAG_SAFETY_ARMED if fault == 'armed' else 0,
                       custom_mode=0, system_status=common.M.MAV_STATE_STANDBY)
        if s == 1:
            return msg('SYS_STATUS', onboard_control_sensors_present=base,
                       onboard_control_sensors_enabled=base, onboard_control_sensors_health=health,
                       voltage_battery=24200, battery_remaining=10 if fault == 'batt_low' else 85)
        if s == 2:
            return msg('ESTIMATOR_STATUS', flags=ekf,
                       vel_ratio=1.2 if fault == 'ekf_ratio' else 0.1, pos_horiz_ratio=0.1, pos_vert_ratio=0.1)
        if s == 3:
            return msg('GPS_RAW_INT', fix_type=2 if fault == 'gps_fix' else 3,
                       satellites_visible=4 if fault == 'gps_sats' else 11, eph=110)
        if s == 4:
            return msg('EXTENDED_SYS_STATE', landed_state=common.M.MAV_LANDED_STATE_ON_GROUND)
        if s == 5:
            return msg('HOME_POSITION', time_usec=t * 1000, latitude=375000000, longitude=1270000000, altitude=50000)
        if s == 6:
            return msg('GLOBAL_POSITION_INT', time_boot_ms=t, lat=375000000, lon=1270000000, relative_alt=0, vx=0, vy=0, vz=0)
        if s == 7:
            return msg('LOCAL_POSITION_NED', time_boot_ms=t, x=0., y=0., z=0., vx=0., vy=0., vz=0.)
        return msg('ATTITUDE_QUATERNION', time_boot_ms=t, q1=quat[0], q2=quat[1], q3=quat[2], q4=quat[3])

    mav = SimpleNamespace(
        target_system=1, target_component=1, recv_match=recv_match, close=lambda: None,
        mav=SimpleNamespace(srcSystem=1, srcComponent=191, command_long_send=lambda *_: None,
                            param_request_read_send=req_param, heartbeat_send=lambda *_: None,
                            set_attitude_target_send=lambda *p: sent_att.append(p)),
    )
    monkeypatch.setattr(mod.mavutil, 'mavlink_connection', lambda *a, **k: mav)
    monkeypatch.setattr(mod, 'wait_fcu', lambda *a, **k: None)

    rc = mod.main(['--preflight-only', '--preflight-timeout', '3.0', '--preflight-hold', '0.5'])
    assert not sent_att and rc == (0 if fault == 'none' else 1)


@pytest.mark.parametrize('fc_hover_thr', [0.62, 0.283])
@pytest.mark.parametrize('aero_lift_scale', [1.0, 0.0])
def test_interceptor_90deg_flight_with_and_without_wing_lift(monkeypatch, aero_lift_scale, fc_hover_thr):
    mod = load_mod()
    st = {'t': 0., 'pt': 0., 'pos': np.zeros(3), 'vel': np.zeros(3), 'q': np.array([1., 0., 0., 0.]),
          'armed': False, 'mode': 0, 'land': common.M.MAV_LANDED_STATE_ON_GROUND, 'slot': 0, 'rtl_t': None,
          'max_tilt_deg': 0., 'min_cruise_alt': 999., 'in_cruise': False}
    acks, param_q, logs, atts, modes = [], [], [], [], []

    def now():
        st['t'] += 0.004
        dt = st['t'] - st['pt']
        if dt >= 0.01:
            st['pt'] = st['t']
            mm, sm = (st['mode'] >> 16) & 0xFF, (st['mode'] >> 24) & 0xFF
            if st['armed'] and mm == common.PX4_OFFBOARD and atts:
                st['q'] = np.array(atts[-1][1], dtype=float)
                nose = -mod.quat_to_rot(*st['q'])[:, 2]
                tilt = math.degrees(math.acos(float(np.clip(-nose[2], -1.0, 1.0))))
                st['max_tilt_deg'] = max(st['max_tilt_deg'], tilt)
                spd = float(np.linalg.norm(st['vel']))
                lift = aero_lift_scale * min(1.0, (max(0.0, st['vel'][0]) / 14.2) ** 2)
                a_rot = (9.81 / fc_hover_thr) * atts[-1][2] * nose
                st['vel'] += (a_rot + [0., 0., 9.81 * (1.0 - 0.94 * lift)] - 0.022 * spd * st['vel']) * dt
                st['pos'] += st['vel'] * dt
                if st['pos'][2] > 0.:
                    st['pos'][2], st['vel'][2] = 0., min(0., st['vel'][2])
                if -st['pos'][2] > 0.2:
                    st['land'] = common.M.MAV_LANDED_STATE_IN_AIR
                if st['in_cruise']:
                    st['min_cruise_alt'] = min(st['min_cruise_alt'], -float(st['pos'][2]))
            elif mm == common.PX4_AUTO and sm == mod.PX4_AUTO_RTL and st['t'] - st['rtl_t'] > 1.0:
                st['pos'][:], st['vel'][:] = 0., 0.
                st['land'], st['armed'] = common.M.MAV_LANDED_STATE_ON_GROUND, False
        return st['t']

    def capture_log(s, **_):
        logs.append(s)
        if '[STAGE -> CRUISE]' in s:
            st['in_cruise'] = True
        elif '[STAGE -> TS_BRAKE_TO_HOVER]' in s:
            st['in_cruise'] = False

    monkeypatch.setattr(mod, 'time', SimpleNamespace(monotonic=now, sleep=lambda _: None))
    monkeypatch.setattr(mod, 'print', capture_log, raising=False)
    base = mod.REQ_SENSORS | mod.PREARM_BIT

    def req_param(_sys, _comp, name_bytes, _idx):
        pname = name_bytes.decode('ascii').rstrip('\x00')
        if pname == 'MPC_THR_HOVER':
            param_q.append(msg('PARAM_VALUE', param_id=b'MPC_THR_HOVER', param_value=fc_hover_thr, param_type=9))
        else:
            param_q.append(px4_int32_param(pname, 0))

    def recv_match(**_):
        if param_q:
            return param_q.pop(0)
        if acks:
            return acks.pop(0)
        st['slot'] += 1
        s, tm = st['slot'] % 9, int(st['t'] * 1000) + st['slot']
        if s == 0:
            return msg('HEARTBEAT', autopilot=common.M.MAV_AUTOPILOT_PX4,
                       base_mode=common.M.MAV_MODE_FLAG_SAFETY_ARMED if st['armed'] else 0, custom_mode=st['mode'],
                       system_status=common.M.MAV_STATE_ACTIVE if st['armed'] else common.M.MAV_STATE_STANDBY)
        if s == 1:
            return msg('SYS_STATUS', onboard_control_sensors_present=base, onboard_control_sensors_enabled=base,
                       onboard_control_sensors_health=base, voltage_battery=24800, battery_remaining=92)
        if s == 2:
            return msg('ESTIMATOR_STATUS', flags=mod.REQ_EKF, vel_ratio=0.1, pos_horiz_ratio=0.1, pos_vert_ratio=0.1)
        if s == 3:
            return msg('GPS_RAW_INT', fix_type=3, satellites_visible=12, eph=95)
        if s == 4:
            return msg('EXTENDED_SYS_STATE', landed_state=st['land'])
        if s == 5:
            return msg('HOME_POSITION', time_usec=tm * 1000, latitude=375000000, longitude=1270000000, altitude=50000)
        if s == 6:
            return msg('GLOBAL_POSITION_INT', time_boot_ms=tm,
                       lat=int((37.5 + math.degrees(st['pos'][0] / common.EARTH_R)) * 1e7),
                       lon=1270000000, relative_alt=int(-st['pos'][2] * 1000), vx=0, vy=0, vz=0)
        if s == 7:
            return msg('LOCAL_POSITION_NED', time_boot_ms=tm, x=float(st['pos'][0]), y=float(st['pos'][1]),
                       z=float(st['pos'][2]), vx=float(st['vel'][0]), vy=float(st['vel'][1]), vz=float(st['vel'][2]))
        return msg('ATTITUDE_QUATERNION', time_boot_ms=tm, q1=float(st['q'][0]), q2=float(st['q'][1]),
                   q3=float(st['q'][2]), q4=float(st['q'][3]))

    def send_cmd(*p):
        if p[2] == common.M.MAV_CMD_DO_SET_MODE:
            mm, sm = int(p[5]), int(p[6])
            st['mode'] = (mm << 16) | (sm << 24)
            modes.append((st['t'], mm, sm))
            if (mm, sm) == (common.PX4_AUTO, mod.PX4_AUTO_RTL):
                st['rtl_t'] = st['t']
            acks.append(msg('COMMAND_ACK', command=p[2], result=common.M.MAV_RESULT_ACCEPTED))
        elif p[2] == common.M.MAV_CMD_COMPONENT_ARM_DISARM:
            assert (st['mode'] >> 16) & 0xFF == common.PX4_OFFBOARD
            st['armed'] = bool(p[4])
            acks.append(msg('COMMAND_ACK', command=p[2], result=common.M.MAV_RESULT_ACCEPTED))

    mav = SimpleNamespace(
        target_system=1, target_component=1, recv_match=recv_match, close=lambda: None,
        mav=SimpleNamespace(srcSystem=1, srcComponent=191, command_long_send=send_cmd,
                            param_request_read_send=req_param, heartbeat_send=lambda *_: None,
                            set_attitude_target_send=lambda *p: atts.append((st['t'], p[4], p[8]))),
    )
    monkeypatch.setattr(mod.mavutil, 'mavlink_connection', lambda *a, **k: mav)
    monkeypatch.setattr(mod, 'wait_fcu', lambda *a, **k: None)

    assert mod.main(['--execute', '--preflight-hold', '1.0']) == 0
    joined = '\n'.join(logs)
    for tag in ('[PREFLIGHT APPROVED]', '[STAGE -> TAKEOFF]', '[STAGE -> TRANSITION]',
                '[STAGE -> CRUISE]', '[STAGE -> TS_BRAKE_TO_HOVER]', '[STAGE -> RTL]', '[MISSION COMPLETE]'):
        assert tag in joined
    if aero_lift_scale == 1.0:
        assert 85.0 <= st['max_tilt_deg'] <= 90.001, f'expected near-90deg cruise tilt, got {st["max_tilt_deg"]:.2f}'
    assert st['min_cruise_alt'] >= 8.0, f'excessive altitude loss in cruise: min_alt={st["min_cruise_alt"]:.2f}m'
