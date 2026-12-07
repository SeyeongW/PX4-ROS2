"""Read-only MAVLink display: real codec, fake FC, no hardware or SSH access."""
import json
import inspect
import io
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


@pytest.mark.parametrize('state', ['fail', 'skip'])
def test_remote_usb_result_proves_ssh_without_claiming_fc_data(monkeypatch, capsys, state):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: (state, 'FC unavailable', {}))
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['ssh_state'] == 'pass'
    assert packet['fc_port_state'] == state and not packet['connected']


def test_remote_fc_open_failure_is_handled_protocol_response(monkeypatch, capsys):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness',
        lambda device: ('pass', 'ready', dict(device='/dev/ttyACM0')))
    def fail(*args):
        raise OSError('port unavailable')
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', fail)
    assert live.remote(dict(device=None, baud=115200, system_id=1, component_id=1)) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['ssh_state'] == 'pass' and packet['fc_port_state'] == 'fail'
    assert packet['device'] == '/dev/ttyACM0' and packet['tx_bytes'] == 0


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
    assert live.main(['--remote-status']) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['fc_port_state'] == 'fail' and packet['tx_bytes'] == 0
    assert packet['ssh_state'] == 'pass'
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


def test_rf_receiver_requires_this_session_marker_and_fc_source():
    receiver = live.TelemetryReceiver(dict(device=None, baud=115200, system_id=1, component_id=1), 123)
    receiver.feed(packed(heartbeat()), 10.)
    assert not receiver.status.snapshot(10., None)['connected']
    marker = M.MAVLink_ping_message(122, 0, 250, 196)
    receiver.feed(packed(marker, system=251, component=196), 10.1)
    receiver.feed(packed(heartbeat()), 10.1)
    assert not receiver.session_confirmed
    marker.time_usec = 123
    wire = packed(marker, system=251, component=196)
    receiver.feed(wire[:5], 10.2)
    receiver.feed(wire[5:], 10.2)
    receiver.feed(packed(heartbeat(), system=2), 10.3)
    assert not receiver.status.snapshot(10.3, None)['connected']
    receiver.feed(packed(heartbeat(), estimator(), odometry()), 10.4)
    receiver.feed(packed(odometry(2000)), 10.5)
    packet = receiver.status.snapshot(10.5, None)
    assert receiver.session_confirmed and receiver.fc_messages == 4
    assert packet['connected'] and packet['position']['valid']
    assert receiver.rx_bytes > packet['rx_bytes'] > 0 and packet['tx_bytes'] == 0
    receiver.feed(packed(odometry(2000)), 11.)
    assert not receiver.status.snapshot(11., None)['position']['valid']


def test_rf_forwarder_preserves_only_allowed_fc_frames_and_bounds_bandwidth():
    class Radio:
        def __init__(self): self.payloads = []
        def write(self, payload): self.payloads.append(bytes(payload)); return len(payload)
    radio = Radio()
    forwarder = live.TelemetryForwarder(radio, 57600)
    state = live.FCStatus(1, 1)
    forbidden = M.MAVLink_command_long_message(1, 1, M.MAV_CMD_COMPONENT_ARM_DISARM,
        0, 1., 0., 0., 0., 0., 0., 0.)
    for index in range(100):
        now = index*.01
        messages = state.feed(packed(heartbeat(), estimator(index+1), odometry(index+1), forbidden), now)
        forwarder.forward(messages, now)
    wire = b''.join(radio.payloads)
    parsed = M.MAVLink(None).parse_buffer(wire)
    counts = {kind: sum(m.get_type() == kind for m in parsed) for kind in live.RF_RATES}
    assert 0 < len(wire) <= 2048
    assert 0 < counts['HEARTBEAT'] <= 2 and 0 < counts['ODOMETRY'] <= 5
    assert all(m.get_type() in live.RF_RATES and m.get_srcSystem() == 1 for m in parsed)
    assert forwarder.tx_bytes == len(wire)


def test_rf_bad_crc_and_wrong_marker_do_not_prove_connection():
    receiver = live.TelemetryReceiver(dict(device=None, baud=115200, system_id=1, component_id=1), 123)
    marker = M.MAVLink_ping_message(123, 0, 250, 196)
    receiver.feed(packed(marker, system=1), 0.)
    damaged = bytearray(packed(heartbeat()))
    damaged[-1] ^= 1
    receiver.feed(bytes(damaged), .1)
    assert not receiver.session_confirmed and not receiver.fc_messages


@pytest.mark.parametrize('change', [dict(frame=4), dict(x=float('nan'))])
def test_unusable_odometry_does_not_suppress_valid_local_position(change):
    wire = bytearray()
    radio = SimpleNamespace(write=lambda payload: (wire.extend(payload), len(payload))[1])
    sender = live.FCStatus(1, 1)
    forwarder = live.TelemetryForwarder(radio, 57600)
    for stamp, now in ((1000, 1.), (2000, 1.21)):
        local = M.MAVLink_local_position_ned_message(stamp, 1., 2., 3., .1, .2, .3)
        forwarder.forward(sender.feed(packed(heartbeat(), estimator(stamp), odometry(stamp, **change), local), now), now)
    parsed = M.MAVLink(None).parse_buffer(bytes(wire))
    assert all(message.get_type() != 'ODOMETRY' for message in parsed)
    received = live.FCStatus(1, 1)
    received.feed(bytes(wire), 2.)
    assert received.snapshot(2., None)['position']['valid']
    assert received.snapshot(2., None)['position']['xyz_m'] == [1., 2., 3.]


@pytest.mark.parametrize('drop_first_marker', [False, True])
def test_remote_rf_uses_only_radio_writes_and_reports_closed_after_both_ports(monkeypatch, drop_first_marker):
    now, packets = [0.], []
    marker_times, writes = [], []
    receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    class Port:
        def __init__(self, role): self.role, self.closed = role, False
        def __enter__(self): return self
        def __exit__(self, *unused): self.closed = True
        def read(self, size):
            assert self.role == 'fc'
            now[0] += .05
            return packed(heartbeat(), sys_status())
        def write(self, value):
            assert self.role == 'radio', 'FC write attempted'
            value = bytes(value)
            writes.append((now[0], len(value)))
            message = M.MAVLink(None).parse_buffer(value)[0]
            if message.get_type() == 'PING':
                marker_times.append(now[0])
                assert live.preflight.ping_matches(message, 123, 0)
                if drop_first_marker and len(marker_times) == 1:
                    return len(value)
            receiver.feed(value, now[0])
            return len(value)
    fc, radio = Port('fc'), Port('radio')
    def emit(packet):
        if packet['state'] == 'closed': assert fc.closed and radio.closed
        packets.append(packet)
    monkeypatch.setattr(live, 'emit', emit)
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda device: ('pass', '', dict(device='/dev/ttyACM0')))
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: fc)
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: radio)
    assert live.remote_telemetry(dict(device=None, baud=115200, system_id=1, component_id=1),
        live.preflight.DEFAULT_DEVICE, 57600, 123) == 0
    assert fc.closed and radio.closed and 3. <= now[0] < 3.1
    assert [packet['state'] for packet in packets] == ['ready', 'closed']
    assert all('connected' not in packet and 'battery' not in packet for packet in packets)
    assert receiver.session_confirmed and receiver.status.snapshot(now[0], None)['connected']
    assert 5 <= len(marker_times) <= 6 and marker_times[0] == 0.
    assert all(.5 <= b-a < .56 for a, b in zip(marker_times, marker_times[1:]))
    assert marker_times[-1] < 3.
    window_start, window_bytes = None, 0
    for stamp, size in writes:
        if window_start is None or stamp-window_start >= 1.:
            window_start, window_bytes = stamp, 0
        window_bytes += size
        assert window_bytes <= 2048  # Includes every marker retry.
    assert packets[-1]['radio_tx_bytes'] == sum(size for _, size in writes)


def test_repeated_rf_marker_does_not_refresh_or_replay_fc_observations():
    receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
    marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
    receiver.feed(marker+packed(heartbeat(), estimator(), odometry()), 10.)
    receiver.feed(packed(odometry(2000)), 10.1)
    assert receiver.status.snapshot(10.1, None)['position']['valid']
    receiver.feed(marker+packed(odometry(2000)), 10.6)
    packet = receiver.status.snapshot(10.6, None)
    assert not packet['position']['valid']
    assert packet['position']['age_sec'] == pytest.approx(.5)
    assert packet['heartbeat_age_sec'] == pytest.approx(.6)
    receiver.feed(marker, 12.1)
    assert not receiver.status.snapshot(12.1, None)['connected']


def test_remote_rf_busy_fc_never_opens_or_writes_any_port(monkeypatch, capsys):
    monkeypatch.setattr(live.preflight, 'fc_port_readiness', lambda device: ('skip', 'busy', {}))
    monkeypatch.setattr(live.preflight, 'open_fc_readonly', lambda *a: pytest.fail('FC opened'))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: pytest.fail('RF opened'))
    assert live.remote_telemetry(dict(device=None, baud=115200, system_id=1, component_id=1),
        live.preflight.DEFAULT_DEVICE, 57600, 123) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['event'] == 'rf_bridge' and packet['state'] == 'skip'
    assert 'connected' not in packet and 'position' not in packet


def test_local_rf_busy_never_starts_ssh(monkeypatch, capsys):
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None, transport='telemetry',
        pi_telemetry_device=None, pi_telemetry_baud=None)
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('skip', 'RF busy', {}))
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH started'))
    assert live.run(args) == 0
    packet = json.loads(capsys.readouterr().out)
    assert packet['transport'] == 'telemetry' and packet['radio_rx_bytes'] == 0
    assert packet['ssh_state'] == 'unknown' and not packet['connected']


@pytest.mark.parametrize('receive', [False, True])
def test_local_rf_status_uses_radio_bytes_not_ssh_values_and_closes_before_return(monkeypatch, capsys, receive):
    now, closed, stopped = [0.], [], []
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(live.secrets, 'randbits', lambda size: 123)
    marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
    class Radio:
        def __enter__(self): return self
        def __exit__(self, *unused): closed.append(True)
        def reset_input_buffer(self): pass
        def write(self, payload): pytest.fail('local radio transmitted')
        def read(self, size):
            now[0] += .05
            return marker+packed(heartbeat(), sys_status()) if receive else b''
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(), wait=lambda timeout: 0)
    finish = dict(event='rf_bridge', state='closed', radio_tx_bytes=123, budget_dropped_messages=0)
    # Even forged measurement fields in SSH startup metadata cannot populate FC status.
    ready = dict(event='rf_bridge', state='ready', device='/dev/ttyACM0', connected=True,
                 battery=dict(voltage_v=99), position=dict(xyz_m=[999,999,999]))
    monkeypatch.setattr(live, 'bridge_reply', lambda proc: (ready, json.dumps(finish).encode()+b'\n'))
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: Radio())
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: process)
    monkeypatch.setattr(live.preflight, 'stop_process', lambda proc: stopped.append(proc))
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None, transport='telemetry')
    assert live.run(args) == 0
    packet = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert packet['transport'] == 'telemetry' and packet['ssh_state'] == 'pass'
    assert packet['connected'] is receive and packet['radio_session_confirmed'] is receive
    assert (packet['radio_rx_bytes'] > 0) is receive
    assert packet['tx_bytes'] == packet['radio_tx_bytes'] == 0
    assert packet['position'] is None
    assert packet['battery']['voltage_v'] == 12. if receive else packet['battery'] is None
    assert packet['remote_bridge_state'] == 'closed' and packet['remote_radio_tx_bytes'] == 123
    assert closed and stopped == [process] and process.stdin.closed and process.stdout.closed


def test_pi_off_failure_is_rf_failure_without_ssh_measurement_fallback(monkeypatch, capsys):
    closed, calls = [], []
    class Radio:
        def __enter__(self): return self
        def __exit__(self, *unused): closed.append(True)
        def reset_input_buffer(self): pass
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO())
    monkeypatch.setattr(live.preflight, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(live.preflight, 'open_radio', lambda *a: Radio())
    monkeypatch.setattr(live.subprocess, 'Popen', lambda argv, **k: (calls.append(argv), process)[1])
    monkeypatch.setattr(live, 'bridge_reply', lambda proc: (_ for _ in ()).throw(TimeoutError('Pi off')))
    monkeypatch.setattr(live.preflight, 'stop_process', lambda proc: None)
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=live.preflight.DEFAULT_DEVICE,
        telemetry_baud=57600, execution_config=None, transport='telemetry')
    assert live.run(args) == 1
    packet = json.loads(capsys.readouterr().out)
    assert packet['transport'] == 'telemetry' and packet['remote_bridge_state'] == 'fail'
    assert packet['ssh_state'] == 'fail' and not packet['connected'] and packet['radio_rx_bytes'] == 0
    assert len(calls) == 1 and '--remote-telemetry' in calls[0][-1]
    assert closed and process.stdin.closed and process.stdout.closed


def test_bridge_ready_preserves_coalesced_closed_reply():
    read, write = os.pipe()
    ready = dict(event='rf_bridge', state='ready')
    closed = json.dumps(dict(event='rf_bridge', state='closed')).encode()+b'\n'
    try:
        os.write(write, json.dumps(ready).encode()+b'\n'+closed)
        with os.fdopen(read, 'rb') as output:
            process = SimpleNamespace(stdout=output, poll=lambda: None)
            assert live.bridge_reply(process) == (ready, closed)
    finally:
        os.close(write)


def test_remote_radio_uses_execution_config_not_laptop_enumeration(tmp_path):
    path = tmp_path/'config.json'
    path.write_text(json.dumps(dict(radio=dict(device='/dev/ttyUSB9', baud=115200))))
    args = SimpleNamespace(pi_host='balloon-pi', execution_config=str(path),
        telemetry_device='/dev/ttyUSB1', telemetry_baud=57600,
        pi_telemetry_device='/dev/ttyUSB2', pi_telemetry_baud=9600)
    assert live.remote_radio_settings(args) == dict(device='/dev/ttyUSB9', baud=115200)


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



@pytest.mark.parametrize('terminate, drop_first_marker', [(False, False), (True, False), (False, True)])
def test_pty_rf_bridge_transmits_only_to_radio_and_releases_both_ports(terminate, drop_first_marker):
    import serial
    fc_master, fc_slave = os.openpty()
    rf_master, rf_slave = os.openpty()
    fc_path, rf_path = os.ttyname(fc_slave), os.ttyname(rf_slave)
    script = '''
import sys
from balloon_locator import station_live_status as live
fc_path, rf_path = sys.argv[1:]
open_radio = live.preflight.open_radio
live.preflight.fc_port_readiness = lambda device: ('pass', '', {'device': fc_path})
live.preflight.port_readiness = lambda device: ('pass', '', {})
live.preflight.open_radio = lambda device, baud: open_radio(rf_path, baud)
raise SystemExit(live.main(['--remote-telemetry', '--nonce', '123']))
'''
    process = subprocess.Popen([sys.executable, '-c', script, fc_path, rf_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    try:
        assert select.select([process.stdout], [], [], 3.)[0]
        first = json.loads(process.stdout.readline())
        assert first['state'] == 'ready'
        for path in (fc_path, rf_path):
            with pytest.raises(serial.SerialException):
                serial.Serial(path, exclusive=True)
        if drop_first_marker:
            assert select.select([rf_master], [], [], 1.)[0]
            marker = packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196)
            assert os.read(rf_master, len(marker)) == marker  # Simulated RF loss.
        os.write(fc_master, packed(heartbeat(), sys_status(), estimator(), odometry()))
        if drop_first_marker:
            # Fresh FC frames after the retry must recover; old frames are not queued.
            live.time.sleep(.65)
            os.write(fc_master, packed(heartbeat(), sys_status(), estimator(2000), odometry(2000)))
        if terminate:
            process.send_signal(signal.SIGTERM)
        output, error = process.communicate(timeout=5.)
        assert process.returncode == (130 if terminate else 0), error.decode()
        assert not select.select([fc_master], [], [], .05)[0], 'relay wrote to FC'
        if not terminate:
            finish = json.loads(output.splitlines()[-1])
            assert finish['state'] == 'closed'
            assert finish['radio_tx_bytes'] > 26
            assert select.select([rf_master], [], [], .1)[0]
            receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
            receiver.feed(os.read(rf_master, 4096), 10000.)
            # SYS_STATUS remains rate-limited to 1 Hz; recovery must not replay it.
            assert receiver.session_confirmed and receiver.fc_messages >= (3 if drop_first_marker else 4)
            if drop_first_marker:
                assert receiver.status.stamps['ODOMETRY'] == 2000
            assert receiver.status.snapshot(10000., None)['connected']
        for path in (fc_path, rf_path):
            with serial.Serial(path, exclusive=True):
                pass
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
        for fd in (fc_master, fc_slave, rf_master, rf_slave):
            os.close(fd)
