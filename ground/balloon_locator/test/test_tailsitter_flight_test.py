"""Unit and fake-FCU tests for drone/tailsitter_flight_test.py (3D x=40m, z=30m, 50m flight)."""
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
    fval = struct.unpack('<f', struct.pack('<i', int(val)))[0]
    return msg('PARAM_VALUE', param_id=name.encode('ascii'), param_value=fval, param_type=6)


@pytest.fixture
def preflight_check(monkeypatch):
    mod = load_mod()
    monkeypatch.setattr(mod, 'main', lambda *a, **k: pytest.fail('main must not run'))
    monkeypatch.setattr(mod, 'run', lambda *a, **k: pytest.fail('run must not run'))
    monkeypatch.setattr(mod.mavutil, 'mavlink_connection', lambda *a, **k: pytest.fail('opened I/O'))
    now = 100.
    base = mod.REQ_SENSORS | mod.PREARM_BIT
    sens = dict(HEARTBEAT=msg('HEARTBEAT', autopilot=mod.M.MAV_AUTOPILOT_PX4,
                    base_mode=0, custom_mode=0, system_status=mod.M.MAV_STATE_STANDBY),
        SYS_STATUS=msg('SYS_STATUS', onboard_control_sensors_present=base,
                    onboard_control_sensors_enabled=base, onboard_control_sensors_health=base,
                    battery_remaining=85, voltage_battery=16200),
        ESTIMATOR_STATUS=msg('ESTIMATOR_STATUS', flags=mod.REQ_EKF,
                    vel_ratio=.1, pos_horiz_ratio=.1, pos_vert_ratio=.1),
        GPS_RAW_INT=msg('GPS_RAW_INT', fix_type=3, satellites_visible=11, eph=110), n_loc=5)
    sens.update({kind+'_t': now for kind in tuple(sens) if kind != 'n_loc'})
    values = dict(now=now, a=mod.parse_args([]), sens=sens,
        rx_t={kind: now for kind in ('GLOBAL_POSITION_INT', 'LOCAL_POSITION_NED',
              'HEARTBEAT', 'EXTENDED_SYS_STATE', 'ATTITUDE_QUATERNION')},
        params=dict(FD_FAIL_P=0., FD_FAIL_R=0., SYS_HAS_NUM_ASPD=0., MPC_THR_HOVER=.62),
        pos_g=(37.5, 127., 0.), vel_ned=np.zeros(3), R_bn=np.eye(3),
        home=(37.5, 127., 0.), landed=mod.M.MAV_LANDED_STATE_ON_GROUND)
    return mod.check_px4_preflight, values


@pytest.mark.parametrize('field,value', [
    ('fix_type', 2), ('fix_type', 9), ('fix_type', 255), ('fix_type', None),
    ('fix_type', 3.), ('fix_type', True),
    ('satellites_visible', 5), ('satellites_visible', 255), ('satellites_visible', 256),
    ('satellites_visible', None), ('satellites_visible', 6.), ('satellites_visible', True),
    ('eph', 0), ('eph', -1), ('eph', 251), ('eph', 65535), ('eph', 65536),
    ('eph', None), ('eph', 100.), ('eph', True), ('eph', math.nan), ('eph', math.inf),
])
def test_preflight_gps_rejects_unknown_invalid_and_outside_quality_values(preflight_check, field, value):
    check, values = preflight_check
    if field == 'eph' and value in (65535, 65536):values['a'].max_hdop = 1000.
    assert check(**values) == []
    setattr(values['sens']['GPS_RAW_INT'], field, value)
    errors = check(**values)
    assert len(errors) == 1 and errors[0].startswith('GPS 불량')


@pytest.mark.parametrize('field', ['fix_type', 'satellites_visible', 'eph'])
def test_preflight_gps_missing_required_value_cannot_approve(preflight_check, field):
    check, values = preflight_check
    delattr(values['sens']['GPS_RAW_INT'], field)
    errors = check(**values)
    assert len(errors) == 1 and errors[0].startswith('GPS 불량')


@pytest.mark.parametrize('fix,satellites,eph,max_hdop', [
    (3,6,250,2.5), (4,11,110,2.5), (5,11,110,2.5), (6,11,110,2.5),
    (7,11,110,2.5), (8,254,1,2.5), (3,11,110,2.5), (3,11,65534,1000.),
])
def test_preflight_gps_accepts_defined_fix_and_known_quality_boundaries(preflight_check, fix, satellites, eph, max_hdop):
    check, values = preflight_check
    values['a'].max_hdop = max_hdop
    values['sens']['GPS_RAW_INT'] = msg('GPS_RAW_INT', fix_type=fix, satellites_visible=satellites, eph=eph)
    assert check(**values) == []


def test_default_cli_opens_no_transport(monkeypatch):
    mod = load_mod()
    monkeypatch.setattr(mod.mavutil, 'mavlink_connection', lambda *a, **k: pytest.fail('opened I/O'))
    assert mod.main([]) == 0


@pytest.fixture
def offline_cli(monkeypatch):
    mod = load_mod()
    monkeypatch.setattr(mod, 'run', lambda *a, **k: pytest.fail('reached transport/log setup'))
    monkeypatch.setattr(mod.mavutil, 'mavlink_connection', lambda *a, **k: pytest.fail('opened I/O'))
    return mod


@pytest.mark.parametrize('mode', ['--execute', '--preflight-only'])
@pytest.mark.parametrize('option,value', [
    ('rate', '0'), ('rate', 'nan'), ('transition-time', '0'),
    ('telemetry-timeout', 'inf'), ('preflight-hold', '-1'), ('heading-deg', 'nan'),
])
def test_invalid_cli_rejected_before_transport_or_log_setup(offline_cli, mode, option, value):
    with pytest.raises(SystemExit) as error:
        offline_cli.main([mode, '--log', '/never/open/flight.csv', f'--{option}={value}'])
    assert error.value.code == 2


@pytest.mark.parametrize('option', [
    'rate', 'connect-timeout', 'telemetry-timeout', 'preflight-timeout', 'preflight-hold',
    'max-hdop', 'min-battery-pct', 'min-battery-v', 'max-pad-tilt-deg', 'takeoff-alt',
    'alt-tol', 'target-horiz', 'target-alt', 'transition-time', 'cruise-speed',
    'lift-cruise-speed', 'max-tilt-deg', 'hover-thrust', 'brake-time', 'heading-deg',
    'min-safe-alt', 'max-alt', 'max-dist', 'rtl-timeout',
])
@pytest.mark.parametrize('value', ['nan', 'inf', '-inf'])
def test_all_numeric_cli_values_must_be_finite(offline_cli, option, value):
    with pytest.raises(SystemExit) as error:
        offline_cli.parse_args([f'--{option}={value}'])
    assert error.value.code == 2


@pytest.mark.parametrize('option', [
    'baud', 'rate', 'connect-timeout', 'telemetry-timeout', 'preflight-timeout',
    'preflight-hold', 'max-hdop', 'takeoff-alt', 'alt-tol', 'target-horiz', 'target-alt',
    'transition-time', 'cruise-speed', 'lift-cruise-speed', 'brake-time',
    'min-safe-alt', 'max-alt', 'max-dist', 'rtl-timeout',
])
@pytest.mark.parametrize('value', ['0', '-1'])
def test_required_positive_cli_values(offline_cli, option, value):
    with pytest.raises(SystemExit) as error:
        offline_cli.parse_args([f'--{option}={value}'])
    assert error.value.code == 2


@pytest.mark.parametrize('options', [
    ['--system-id=0'], ['--system-id=256'],
    ['--min-satellites=0'], ['--min-satellites=255'],
    ['--min-battery-pct=-1'], ['--min-battery-pct=101'], ['--min-battery-v=-1'],
    ['--max-pad-tilt-deg=-1'], ['--max-pad-tilt-deg=90'],
    ['--preflight-hold=21', '--preflight-timeout=20'],
    ['--alt-tol=2.5'], ['--alt-tol=5'],
    ['--execute', '--preflight-only'],
])
def test_cli_bounds_and_incompatible_thresholds(offline_cli, options):
    with pytest.raises(SystemExit) as error:
        offline_cli.parse_args(options)
    assert error.value.code == 2


def test_defaults_and_supported_numeric_boundaries_are_preserved(offline_cli):
    defaults = offline_cli.parse_args([])
    assert (defaults.rate, defaults.takeoff_alt, defaults.target_horiz, defaults.target_alt) == (100., 5., 40., 30.)
    assert defaults.hover_thrust is defaults.heading_deg is None
    assert defaults.preflight_hold == 2. and defaults.min_battery_v == 0.
    for options in (['--system-id=255', '--min-satellites=254', '--min-battery-pct=100'],
                    ['--min-battery-pct=0', '--min-battery-v=0', '--max-pad-tilt-deg=0'],
                    ['--preflight-hold=20', '--preflight-timeout=20'],
                    ['--target-alt=5', '--alt-tol=2.49', '--max-tilt-deg=25', '--hover-thrust=.12'],
                    ['--heading-deg=-450', '--cruise-dist=40', '--hover-thrust=.90'],
                    ['--heading-deg=720']):
        offline_cli.parse_args(options)
    assert offline_cli.main([]) == 0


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
                       voltage_battery=16200, battery_remaining=10 if fault == 'batt_low' else 85)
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
def test_diagonal_40m_30m_50m_interceptor_flight(monkeypatch, aero_lift_scale, fc_hover_thr):
    mod = load_mod()
    st = {'t': 0., 'pt': 0., 'pos': np.zeros(3), 'vel': np.zeros(3), 'q': np.array([1., 0., 0., 0.]),
          'armed': False, 'mode': 0, 'land': common.M.MAV_LANDED_STATE_ON_GROUND, 'slot': 0, 'rtl_t': None,
          'arrival_pos': None}
    acks, param_q, logs, atts, modes = [], [], [], [], []

    def now():
        st['t'] += 0.002
        dt = st['t'] - st['pt']
        if dt >= 0.01:
            st['pt'] = st['t']
            mm, sm = (st['mode'] >> 16) & 0xFF, (st['mode'] >> 24) & 0xFF
            if st['armed'] and mm == common.PX4_OFFBOARD and atts:
                st['q'] = np.array(atts[-1][1], dtype=float)
                nose = -mod.quat_to_rot(*st['q'])[:, 2]
                spd = float(np.linalg.norm(st['vel']))
                horiz_spd = math.hypot(float(st['vel'][0]), float(st['vel'][1]))
                lift = aero_lift_scale * min(1.0, (horiz_spd / 14.2) ** 2)
                a_rot = (9.81 / fc_hover_thr) * atts[-1][2] * nose
                st['vel'] += (a_rot + [0., 0., 9.81 * (1.0 - 0.94 * lift)] - 0.022 * spd * st['vel']) * dt
                st['pos'] += st['vel'] * dt
                if st['pos'][2] > 0.:
                    st['pos'][2], st['vel'][2] = 0., min(0., st['vel'][2])
                if -st['pos'][2] > 0.2:
                    st['land'] = common.M.MAV_LANDED_STATE_IN_AIR
            elif mm == common.PX4_AUTO and sm == mod.PX4_AUTO_RTL and st['t'] - st['rtl_t'] > 1.0:
                st['pos'][:], st['vel'][:] = 0., 0.
                st['land'], st['armed'] = common.M.MAV_LANDED_STATE_ON_GROUND, False
        return st['t']

    def capture_log(s, **_):
        logs.append(s)
        if '[STAGE -> TS_BRAKE_TO_HOVER]' in s:
            st['arrival_pos'] = st['pos'].copy()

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
        s, tm = st['slot'] % 10, int(st['t'] * 1000) + st['slot']
        if s == 9:
            return None
        if s == 0:
            return msg('HEARTBEAT', autopilot=common.M.MAV_AUTOPILOT_PX4,
                       base_mode=common.M.MAV_MODE_FLAG_SAFETY_ARMED if st['armed'] else 0, custom_mode=st['mode'],
                       system_status=common.M.MAV_STATE_ACTIVE if st['armed'] else common.M.MAV_STATE_STANDBY)
        if s == 1:
            return msg('SYS_STATUS', onboard_control_sensors_present=base, onboard_control_sensors_enabled=base,
                       onboard_control_sensors_health=base, voltage_battery=16400, battery_remaining=92)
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

    assert st['arrival_pos'] is not None
    arr_x = float(st['arrival_pos'][0])
    arr_z = -float(st['arrival_pos'][2])
    arr_disp = float(np.linalg.norm(st['arrival_pos']))
    assert abs(arr_x - 40.0) <= 1.5, f'expected x≈40m, got {arr_x:.2f}m'
    assert abs(arr_z - 30.0) <= 1.5, f'expected z≈30m, got {arr_z:.2f}m'
    assert abs(arr_disp - 50.0) <= 1.5, f'expected 50m displacement, got {arr_disp:.2f}m'
