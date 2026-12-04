"""Read-only MAVLink display: real codec, fake FC, no hardware or SSH access."""
import json
import inspect
import math
import os
import select
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_live_status as live


def packed(*messages, system=1, component=1):
    codec = M.MAVLink(None, srcSystem=system, srcComponent=component)
    return b''.join(message.pack(codec) for message in messages)


def heartbeat():
    return M.MAVLink_heartbeat_message(19, M.MAV_AUTOPILOT_PX4,
        M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4 << 16, M.MAV_STATE_STANDBY, 3)


def odometry(stamp=1000, reset=0, frame=M.MAV_FRAME_LOCAL_NED, x=1.):
    return M.MAVLink_odometry_message(stamp, frame, M.MAV_FRAME_LOCAL_NED,
        x, 2., -3., [1., 0., 0., 0.], .1, .2, .3, 0., 0., 0.,
        [0.] * 21, [0.] * 21, reset, M.MAV_ESTIMATOR_TYPE_AUTOPILOT, 100)


def estimator(stamp=1000, flags=None):
    if flags is None:
        flags = M.ESTIMATOR_VELOCITY_HORIZ | M.ESTIMATOR_POS_HORIZ_REL
    return M.MAVLink_estimator_status_message(stamp, flags, 0., 0., 0., 0., 0., 0., 0., 0.)


def sys_status(voltage=12000, current=125, remaining=80):
    return M.MAVLink_sys_status_message(0, 0, 0, 0, voltage, current, remaining,
                                      0, 0, 0, 0, 0, 0)


def test_type19_is_observed_without_flight_permission_and_units_are_explicit():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), sys_status(), estimator(), odometry()), 10.)
    state.feed(packed(odometry(2000), M.MAVLink_attitude_message(
        2000, math.pi/2, 0., -math.pi, 0., 0., 0.)), 10.1)
    packet = state.snapshot(10.2, '/dev/ttyACM0')
    assert packet['connected'] and packet['firmware'] == 'MAV_AUTOPILOT_PX4'
    assert packet['mavtype'] == 'MAV_TYPE_VTOL_DUOROTOR' and packet['armed'] is False
    assert packet['tx_bytes'] == 0 and packet['rx_bytes'] > 0
    assert packet['mode'] is None
    assert packet['battery']['voltage_v'] == 12.
    assert packet['battery']['current_a'] == 1.25
    assert packet['attitude']['roll_deg'] == pytest.approx(90.)
    assert packet['position']['frame'] == 'LOCAL_NED'
    assert packet['position']['xyz_m'] == pytest.approx([1., 2., -3.])
    assert packet['position']['valid'] and packet['horizontal_valid']
    assert 'can_start' not in packet and 'flight_ready' not in packet
    json.dumps(packet, allow_nan=False)


def test_missing_and_sentinel_fields_remain_unknown():
    state = live.FCStatus(1, 1)
    empty = state.snapshot(0., None)
    assert not empty['connected'] and empty['heartbeat_age_sec'] is None
    assert empty['battery'] is empty['attitude'] is empty['position'] is None
    assert empty['horizontal_valid'] is None
    state.feed(packed(sys_status(65535, -1, -1), M.MAVLink_attitude_message(
        1, float('nan'), 0., 0., 0., 0., 0.)), 1.)
    packet = state.snapshot(1., None)
    assert packet['battery'] == dict(voltage_v=None, current_a=None, remaining_pct=None, age_sec=0.)
    assert packet['attitude']['roll_deg'] is None
    json.dumps(packet, allow_nan=False)


@pytest.mark.parametrize('system,component', [(2, 1), (1, 2)])
def test_wrong_source_packets_never_become_status(system, component):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), sys_status(), odometry(), system=system, component=component), 1.)
    packet = state.snapshot(1., None)
    assert not packet['connected'] and packet['position'] is packet['battery'] is None
    assert packet['rx_bytes'] > 0 and packet['tx_bytes'] == 0


def test_each_message_ages_independently_and_replays_cannot_refresh_position():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), estimator(), odometry()), 1.)
    state.feed(packed(odometry(2000)), 1.1)
    assert state.snapshot(1.2, None)['position']['valid']
    state.feed(packed(heartbeat(), odometry(2000)), 2.)
    packet = state.snapshot(2., None)
    assert packet['connected'] and not packet['position']['valid']
    assert packet['position']['age_sec'] == pytest.approx(.9)
    packet = state.snapshot(4.1, None)
    assert not packet['connected'] and not packet['horizontal_valid']


@pytest.mark.parametrize('change', [dict(reset=1), dict(stamp=500), dict(frame=4), dict(x=float('nan'))])
def test_reset_wrong_frame_and_nonfinite_position_never_valid(change):
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), estimator(), odometry()), 1.)
    values = dict(stamp=2000)
    values.update(change)
    state.feed(packed(odometry(**values)), 1.1)
    packet = state.snapshot(1.1, None)
    assert not packet['position']['valid']
    assert packet['reset_changed'] == ('reset' in change or change.get('stamp', 2000) < 1000)
    json.dumps(packet, allow_nan=False)


def test_primary_battery_cells_and_unknown_values():
    state = live.FCStatus(1, 1)
    message = M.MAVLink_battery_status_message(0, 0, 0, 32767,
        [4000, 4100, 4200] + [65535]*7, -1, -1, -1, -1)
    state.feed(packed(message), 1.)
    assert state.snapshot(1., None)['battery']['voltage_v'] == pytest.approx(12.3)
    message.voltages = [65535]*10
    state.feed(packed(message), 2.)
    assert state.snapshot(2., None)['battery']['voltage_v'] is None


def test_busy_fc_is_skip_and_never_opens_either_serial_port(monkeypatch, capsys):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: ('skip', 'busy', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: pytest.fail('busy FC opened'))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: pytest.fail('radio opened'))
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['fc_port_state'] == 'skip' and packet['tx_bytes'] == 0


def test_bounded_probe_streams_and_closes_port_before_return(monkeypatch, capsys):
    now = [0.]
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    class Port:
        closed = False
        def __enter__(self): return self
        def __exit__(self, *unused): self.closed = True
        def read(self, size):
            now[0] += .05
            return packed(heartbeat())
        def write(self, value): pytest.fail('FC transmitted')
    port = Port()
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: ('pass', 'ready', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: port)
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packets = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert port.closed and 3. <= now[0] < 3.1
    assert 6 <= len(packets) <= 8
    assert all(packet['tx_bytes'] == 0 for packet in packets)
    assert packets[-1]['connected']


def test_interrupted_probe_closes_fc(monkeypatch):
    class Port:
        closed = False
        def __enter__(self): return self
        def __exit__(self, *unused): self.closed = True
        def read(self, size): raise KeyboardInterrupt()
    port = Port()
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda device: ('pass', '', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: port)
    with pytest.raises(KeyboardInterrupt):
        live.remote(dict(device=None, baud=115200, system_id=1, component_id=1))
    assert port.closed


@pytest.mark.parametrize('settings', [dict(device='/tmp/fc', baud=115200, system_id=1, component_id=1),
    dict(device=None, baud=True, system_id=1, component_id=1),
    dict(device=None, baud=115200, system_id=0, component_id=1),
    dict(device=None, baud=115200, system_id=1, component_id=1, extra=True)])
def test_remote_settings_rejected_before_port_check(settings, monkeypatch):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda *a: pytest.fail('invalid device checked'))
    with pytest.raises(ValueError):
        live.remote(settings)


def test_execution_config_selects_only_readonly_fc_settings(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(dict(fc=dict(device='/dev/ttyACM1', baud=57600,
        system_id=2, component_id=3, sender_system=252, sender_component=196))))
    assert live.fc_settings(str(path)) == dict(device='/dev/ttyACM1', baud=57600, system_id=2, component_id=3)


def test_bootstrap_and_ssh_are_memory_only_and_do_not_open_radio(monkeypatch):
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, execution_config=None)
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: pytest.fail('radio opened'))
    calls = []
    class Process:
        pid = 999999
        stdin = SimpleNamespace(write=lambda text: calls.append(text), close=lambda: None)
        def wait(self, timeout): return 0
        def poll(self): return 0
    def popen(argv, **kwargs):
        calls.append((argv, kwargs))
        return Process()
    monkeypatch.setattr(live.subprocess, 'Popen', popen)
    assert live.run(args) == 0
    argv, kwargs = calls[0]
    assert 'StrictHostKeyChecking=yes' in argv and '--remote-status' in argv[-1]
    assert kwargs['stdout'] is None
    assert 'M.MAVLink(None)' in calls[1]
    assert 'station_execution' not in inspect.getsource(live)


def test_same_timestamp_reset_change_still_invalidates_position():
    state = live.FCStatus(1, 1)
    state.feed(packed(heartbeat(), estimator(), odometry()), 1.)
    state.feed(packed(odometry(2000)), 1.1)
    state.feed(packed(odometry(2000, reset=1)), 1.2)
    packet = state.snapshot(1.2, None)
    assert packet['reset_changed'] and not packet['position']['valid']


def test_missing_codec_is_reported_without_retrying_the_failed_import(monkeypatch, capsys):
    import builtins
    original = builtins.__import__
    def missing(name, *args, **kwargs):
        if name.startswith('pymavlink'):
            raise ImportError('unavailable')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', missing)
    assert live.main(['--remote-status']) == 1
    packet = json.loads(capsys.readouterr().out)
    assert packet['fc_port_state'] == 'fail' and packet['tx_bytes'] == 0
    assert not packet['connected']


def test_local_position_without_valid_estimator_is_displayed_but_invalid():
    state = live.FCStatus(1, 1)
    for stamp in (1, 2):
        state.feed(packed(M.MAVLink_local_position_ned_message(stamp, 1., 2., 3., 0., 0., 0.)), stamp*.1)
    packet = state.snapshot(.2, None)
    assert packet['position']['xyz_m'] == [1., 2., 3.]
    assert packet['position']['valid'] is False and packet['position']['reset_counter'] is None
    state.feed(packed(estimator()), .2)
    assert state.snapshot(.2, None)['position']['valid'] is True


def test_mode_and_armed_are_decoded_without_commanding_a_change():
    message = heartbeat()
    message.base_mode = (M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | M.MAV_MODE_FLAG_MANUAL_INPUT_ENABLED
                         | M.MAV_MODE_FLAG_SAFETY_ARMED)
    message.custom_mode = 2 << 16
    state = live.FCStatus(1, 1)
    state.feed(packed(message), 1.)
    packet = state.snapshot(1., None)
    assert packet['mode'] == 'ALTCTL' and packet['armed'] is True
    assert packet['tx_bytes'] == 0


def test_ssh_timeout_reaps_the_helper(monkeypatch):
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, execution_config=None)
    closed, stopped = [], []
    process = SimpleNamespace(stdin=SimpleNamespace(write=lambda text: None,
        close=lambda: closed.append(True)), wait=lambda timeout: (_ for _ in ()).throw(
            subprocess.TimeoutExpired('fake-ssh', timeout)))
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(live.preflight, 'stop_process', lambda proc: stopped.append(proc))
    with pytest.raises(subprocess.TimeoutExpired):
        live.run(args)
    assert stopped == [process] and closed


def test_bootstrap_rejects_invalid_remote_settings_without_installed_package():
    env = {key: value for key, value in os.environ.items() if key != 'PYTHONPATH'}
    result = subprocess.run([sys.executable, '-', '--remote-status', '--fc-settings', '{}'],
        input=live.bootstrap(), text=True, capture_output=True, env=env, cwd='/tmp', timeout=5.)
    assert result.returncode == 1
    packet = json.loads(result.stdout)
    assert packet['fc_port_state'] == 'fail' and packet['tx_bytes'] == 0
    assert 'ModuleNotFoundError' not in result.stderr


@pytest.mark.parametrize('terminate', [False, True])
def test_pty_receiver_never_transmits_and_releases_exclusive_port(terminate):
    import serial
    master, slave = os.openpty()
    path = os.ttyname(slave)
    script = '''
import sys
from balloon_locator import station_live_status as live
live.preflight.fc_port_readiness = lambda device: ('pass', '', {'device': sys.argv[1]})
raise SystemExit(live.main(['--remote-status']))
'''
    process = subprocess.Popen([sys.executable, '-c', script, path], stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    try:
        assert select.select([process.stdout], [], [], 3.)[0]
        first = json.loads(process.stdout.readline())
        assert first['fc_port_state'] == 'pass'
        with pytest.raises(serial.SerialException):
            serial.Serial(path, exclusive=True)
        os.write(master, packed(heartbeat(), sys_status()))
        if terminate:
            process.send_signal(signal.SIGTERM)
        output, error = process.communicate(timeout=5.)
        assert process.returncode == (130 if terminate else 0), error.decode()
        assert not select.select([master], [], [], .05)[0], 'receiver wrote bytes to FC'
        if not terminate:
            assert any(json.loads(line)['connected'] for line in output.splitlines())
        with serial.Serial(path, exclusive=True):
            pass  # The helper must release the port before its exit is visible.
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        os.close(slave)
        os.close(master)

