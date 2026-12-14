"""Default status/preflight use the persistent RF relay, without SSH or FC writes."""
import json
import threading
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_live_status as live
from balloon_locator import station_preflight as preflight
from test_station_live_status import packed, heartbeat, gps, home, global_position


def args(**extra):
    return SimpleNamespace(pi_host='must-not-use-ssh', telemetry_device='/dev/ttyUSB99',
        telemetry_baud=57600, execution_config=None, status_topic='/balloon/usb_status', **extra)


class RelayRadio:
    def __init__(self, now, receive=True, drop_first=False):
        self.now, self.receive, self.drop_first = now, receive, drop_first
        self.parser = M.MAVLink(None)
        self.pending = bytearray()
        self.writes, self.closed = [], False
        self.sequence = 0

    def __enter__(self): return self
    def __exit__(self, *unused): self.closed = True
    def reset_input_buffer(self): self.pending.clear()

    def write(self, data):
        self.writes.append(data)
        for message in self.parser.parse_buffer(data) or ():
            assert message.get_type() == 'PING', 'Only non-flight PING may leave the local RF probe'
            assert (message.get_srcSystem(), message.get_srcComponent()) == (250, 196)
            assert (message.target_system, message.target_component) == (251, 196)
            if self.receive and not (self.drop_first and len(self.writes) == 1):
                self.pending.extend(packed(M.MAVLink_ping_message(message.time_usec,
                    message.seq, 250, 196), system=251, component=196))
        return len(data)

    def read(self, size):
        self.now[0] += .05
        if self.receive:
            self.sequence += 1
            self.pending.extend(packed(heartbeat(), gps(self.sequence), home(stamp=1),
                global_position(self.sequence)))
        payload = bytes(self.pending[:size])
        del self.pending[:size]
        return payload


def install_radio(monkeypatch, receive=True, drop_first=False):
    now, opened = [0.], []
    radio = RelayRadio(now, receive, drop_first)
    monkeypatch.setattr(live.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(live.secrets, 'randbits', lambda count: 123)
    monkeypatch.setattr(preflight, 'port_readiness', lambda *a: ('pass', 'local RF', {}))
    monkeypatch.setattr(preflight, 'open_radio', lambda *a: (opened.append(a), radio)[1])
    monkeypatch.setattr(preflight, 'open_fc_readonly', lambda *a: pytest.fail('second FC port opened'))
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: pytest.fail('subprocess/SSH started'))
    for name in ('check_ssh', 'check_fc', 'check_wifi', 'check_clock', 'check_telemetry'):
        monkeypatch.setattr(preflight, name, lambda *a: pytest.fail('legacy network helper called'))
    return now, radio, opened


@pytest.mark.parametrize('receive', [False, True])
def test_default_status_uses_rf_only_and_records_ping_bytes(monkeypatch, capsys, receive):
    now, radio, opened = install_radio(monkeypatch, receive)
    assert live.run(args()) == 0
    packets = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    packet = packets[-1]
    assert packet['ssh_state'] == 'disabled' and packet['transport'] == 'telemetry'
    assert packet['connected'] is receive and packet['radio_session_confirmed'] is receive
    assert packet['tx_bytes'] == 0 and packet['radio_tx_bytes'] == sum(map(len, radio.writes))
    assert len(opened) == 1 and radio.closed and 3. <= now[0] < 3.1
    if receive:
        assert packet['home_relative']['altitude_m'] == 10.
    else:
        assert packet['home_relative']['altitude_m'] is None


def test_watch_keeps_one_session_reports_startup_and_expires_lost_fc(monkeypatch):
    now, radio, opened = install_radio(monkeypatch, receive=False)
    reports, original_read = [], radio.read
    monkeypatch.setattr(live, 'emit', lambda packet: reports.append((now[0], packet)))

    def read(size):
        if now[0] >= 8.2:
            raise KeyboardInterrupt()
        radio.receive = 1.1 <= now[0] < 4.1
        return original_read(size)

    monkeypatch.setattr(radio, 'read', read)
    with pytest.raises(KeyboardInterrupt):
        live.run(args(watch=True))
    assert len(opened) == 1 and radio.closed
    assert reports[0][0] < .6 and not reports[0][1]['connected']
    assert not reports[0][1]['radio_session_confirmed']
    assert any(t > 3.5 and packet['connected'] for t, packet in reports)
    last_time, last = reports[-1]
    assert last_time > 7.5 and not last['connected']
    assert last['heartbeat_age_sec'] > 3. and not last['home_relative']['valid']
    assert last['fc_port_state'] == 'unknown' and not last['radio_session_confirmed']
    assert last['remote_bridge_state'] == 'unknown' and last['radio_session_age_sec'] > 4.
    assert max(b[0]-a[0] for a, b in zip(reports, reports[1:])) <= .56
    messages = M.MAVLink(None).parse_buffer(b''.join(radio.writes))
    assert len(messages) >= 14
    assert {message.get_type() for message in messages} == {'PING'}
    assert {message.time_usec for message in messages} == {123}


@pytest.mark.parametrize('watch,expected_exit,expected_alarm', [(False, 130, 10), (True, 0, 0)])
def test_watch_cancellation_is_clean_handoff_without_local_alarm(monkeypatch, watch, expected_exit, expected_alarm):
    alarms = []
    monkeypatch.setattr(live.signal, 'alarm', alarms.append)
    monkeypatch.setattr(live, 'run', lambda args: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert live.main(['--watch'] if watch else []) == expected_exit
    assert alarms == [expected_alarm, 0]


def test_watch_is_local_only(monkeypatch):
    monkeypatch.setattr(live, 'remote', lambda *a: pytest.fail('remote status opened'))
    with pytest.raises(SystemExit) as stopped:
        live.main(['--watch', '--remote-status'])
    assert stopped.value.code == 2


def test_watch_live_fc_does_not_prove_fresh_round_trip_without_ping_reply(monkeypatch):
    now, radio, _ = install_radio(monkeypatch)
    reports, original_write, original_read = [], radio.write, radio.read
    monkeypatch.setattr(live, 'emit', lambda packet: reports.append(packet))

    def write(data):
        radio.receive = now[0] < 1.
        result = original_write(data)
        radio.receive = True
        return result

    def read(size):
        if now[0] >= 6.:
            raise KeyboardInterrupt()
        return original_read(size)

    monkeypatch.setattr(radio, 'write', write)
    monkeypatch.setattr(radio, 'read', read)
    with pytest.raises(KeyboardInterrupt):
        live.run(args(watch=True))
    last = reports[-1]
    assert last['connected'] and last['home_relative']['valid']
    assert not last['radio_session_confirmed'] and last['remote_bridge_state'] == 'unknown'
    assert last['radio_session_age_sec'] > 4. and radio.closed


@pytest.mark.parametrize('operation', ['read', 'write'])
def test_watch_io_failure_overrides_recent_ping_proof_and_releases_radio(monkeypatch, operation):
    now, radio, opened = install_radio(monkeypatch)
    reports, original = [], getattr(radio, operation)
    monkeypatch.setattr(live, 'emit', lambda packet: reports.append(packet))

    def fail_after_connection(value):
        if now[0] >= 1.:
            raise OSError('simulated_radio_io_failure')
        return original(value)

    monkeypatch.setattr(radio, operation, fail_after_connection)
    assert live.run(args(watch=True)) == 1
    assert any(packet['radio_session_confirmed'] for packet in reports[:-1])
    last = reports[-1]
    assert last['radio_session_age_sec'] < 1. and last['connected']
    assert last['fc_port_state'] == 'fail' and last['remote_bridge_state'] == 'fail'
    assert not last['radio_session_confirmed']
    assert len(opened) == 1 and radio.closed


def test_default_preflight_shares_ping_and_fc_status_on_one_port(monkeypatch, capsys):
    _, radio, opened = install_radio(monkeypatch)
    monkeypatch.setattr(preflight, 'check_video', lambda *a: ('pass', 'video', {}))
    assert preflight.run(args()) == 0
    packets = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    checks = {packet['check']: packet for packet in packets if 'check' in packet}
    assert len(opened) == 1 and radio.closed and len(radio.writes) == preflight.PROBES
    assert checks['telemetry']['metrics']['received'] == 5
    assert checks['telemetry']['metrics']['loss_percent'] == 0.
    assert checks['fc']['metrics']['fc_status']['home_relative']['altitude_m'] == 10.
    assert checks['fc']['metrics']['tx_bytes'] == 0 and not checks['fc']['metrics']['fc_ready']
    assert 'VTOL' in checks['fc']['detail'] and '미지원' in checks['fc']['detail']
    for key in ('wifi', 'ssh', 'clock'):
        assert checks[key]['state'] == 'skip' and checks[key]['metrics']['required'] is False
    assert packets[-1]['connection_ready'] and packets[-1]['flight_ready'] is False


def test_video_and_rf_checks_overlap_and_do_not_hide_each_others_failure(monkeypatch, capsys):
    video_started = threading.Event()
    radio_started = threading.Event()

    def video(*args):
        video_started.set()
        assert radio_started.wait(1.)
        raise RuntimeError('camera unavailable')

    def radio(*args):
        radio_started.set()
        assert video_started.wait(1.)
        return ('pass', 'PING', {}), ('fail', 'no FC', {})

    monkeypatch.setattr(preflight, 'check_video', video)
    monkeypatch.setattr(preflight, 'check_relay', radio)
    assert preflight.run(args()) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    results = {r['check']: r['state'] for r in rows if 'check' in r}
    assert (results['video'], results['telemetry'], results['fc']) == ('fail', 'pass', 'fail')
    assert not rows[-1]['connection_ready'] and not rows[-1]['flight_ready']


def test_relay_check_reports_live_samples_without_extra_traffic_or_renewing_ping(monkeypatch, capsys):
    _, radio, opened = install_radio(monkeypatch)
    monkeypatch.setattr(preflight, 'check_video', lambda *a: ('pass', 'video', {}))
    assert preflight.run(args()) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    reports = [p['metrics'] for p in rows if p.get('check') == 'fc' and 'fc_status' in p['metrics']]
    assert len(opened) == 1 and len(radio.writes) == 5 and radio.closed
    samples = [r['sample_monotonic'] for r in reports]
    assert samples[0] <= .6 and samples[-1] >= 3.
    assert max(b-a for a,b in zip(samples, samples[1:])) <= .56
    assert all(r['fc_status']['tx_bytes'] == 0 and r['fc_status']['connected'] for r in reports)
    assert all(not r['fc_ready'] and not r['flight_ready'] for r in reports)
    last = reports[-1]['fc_status']
    assert last['radio_session_age_sec'] > 2.
    assert last['radio_observation_id'] == reports[-2]['fc_status']['radio_observation_id']


def test_preflight_interruption_closes_camera_observer(monkeypatch, capsys):
    finished = threading.Event()

    def video(topic, image_topic, cancelled):
        assert cancelled.wait(1.)
        finished.set()

    def radio(*args):
        raise KeyboardInterrupt()

    monkeypatch.setattr(preflight, 'check_video', video)
    monkeypatch.setattr(preflight, 'check_relay', radio)
    with pytest.raises(KeyboardInterrupt):
        preflight.run(args())
    assert finished.is_set()
    assert '"event": "complete"' not in capsys.readouterr().out


def test_airframe_reporting_agrees_with_the_installed_executor_types():
    from balloon_locator.field_fc_link import _MULTICOPTERS
    for value, entry in M.enums['MAV_TYPE'].items():
        status = dict(firmware='MAV_AUTOPILOT_PX4', mavtype=entry.name)
        assert bool(preflight.airframe_issue(status)) == (value not in _MULTICOPTERS)
    assert '미확인' in preflight.airframe_issue({})
    assert '미확인' in preflight.airframe_issue(dict(mavtype=[]))
    assert '미지원' in preflight.airframe_issue(dict(firmware='MAV_AUTOPILOT_ARDUPILOTMEGA',
                                                   mavtype='MAV_TYPE_QUADROTOR'))


def test_rf_first_ping_loss_does_not_hide_fc_status_or_pass_loss_check(monkeypatch, capsys):
    _, radio, opened = install_radio(monkeypatch, drop_first=True)
    monkeypatch.setattr(preflight, 'check_video', lambda *a: ('pass', 'video', {}))
    assert preflight.run(args()) == 1
    packets = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    checks = {packet['check']: packet for packet in packets if 'check' in packet}
    assert checks['telemetry']['metrics']['loss_percent'] == 20.
    assert checks['fc']['metrics']['connected'] is True
    assert not packets[-1]['connection_ready'] and len(opened) == 1 and radio.closed


def test_ssh_transport_is_rejected_before_opening_any_connection(monkeypatch):
    monkeypatch.setattr(live.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH started'))
    monkeypatch.setattr(preflight, 'open_radio', lambda *a: pytest.fail('RF opened'))
    with pytest.raises(ValueError, match='SSH_disabled'):
        live.run(args(transport='ssh'))
    with pytest.raises(SystemExit) as stopped:
        live.main(['--transport', 'ssh'])
    assert stopped.value.code == 2
