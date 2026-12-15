"""RF rehearsal uses synthetic positions and never a flight protocol."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from balloon_locator import station_rehearsal as rehearsal


NONCE = '0123456789abcdef'


def request(seq, operation, **data):
    return dict(n=NONCE, q=seq, o=operation, **data)


def handshake(receiver):
    response = receiver.handle(request(0, 'pose', f=rehearsal.FRAME, s=rehearsal.SOURCE))
    assert response['ok'] and response['p'] == rehearsal.HOME


def points():
    return [[float(i), float(i), 0., .5] for i in range(rehearsal.POINTS)]


def upload(receiver, rows):
    handshake(receiver)
    assert receiver.handle(request(1, 'begin', c=len(rows), h=rehearsal.digest(rows)))['ok']
    for index, point in enumerate(rows):
        assert receiver.handle(request(index + 2, 'point', i=index, p=point))['ok']


def test_complete_path_hash_and_simulated_position_agree():
    receiver, rows = rehearsal.Receiver(NONCE), points()
    upload(receiver, rows)
    response = receiver.handle(request(34, 'commit'))
    assert response['ok'] and response['h'] == rehearsal.digest(rows) and response['c'] == 32
    assert receiver.handle(request(35, 'start', h=rehearsal.digest(rows)))['s'] == 'test_started'
    assert receiver.handle(request(36, 'sample', i=31))['p'] == rows[31]
    assert receiver.handle(request(37, 'hold'))['s'] == 'test_hold'
    assert receiver.handle(request(38, 'finish'))['ok'] and receiver.finished


def test_duplicate_ack_is_idempotent_and_conflicts_or_reordering_are_rejected():
    receiver = rehearsal.Receiver(NONCE)
    packet = request(0, 'pose', f=rehearsal.FRAME, s=rehearsal.SOURCE)
    first = receiver.handle(packet)
    assert receiver.handle(packet) is first
    assert receiver.handle(dict(packet, f='world'))['e'] == 'sequence_conflict'
    assert receiver.handle(request(2, 'commit'))['e'] == 'sequence_order'
    assert receiver.handle(dict(packet, n='wrong')) is None
    assert receiver.handle(dict(packet, q=True)) is None
    assert len(receiver.cache) == 1


@pytest.mark.parametrize('frame,source', [('world', rehearsal.SOURCE), (rehearsal.FRAME, 'fc')])
def test_actual_position_frame_or_source_cannot_enter_rehearsal(frame, source):
    receiver = rehearsal.Receiver(NONCE)
    response = receiver.handle(request(0, 'pose', f=frame, s=source))
    assert not response['ok'] and response['e'] == 'invalid_frame_or_source'
    assert not receiver.handle(request(1, 'begin', c=32, h='a' * 64))['ok']
    assert not receiver.started


@pytest.mark.parametrize('point', [[0., 1., 0., .5], [0., 0., 0., float('nan')],
                                  [0., True, 0., .5], [-1., 0., 0., .5]])
def test_invalid_start_and_nonfinite_points_are_rejected(point):
    receiver = rehearsal.Receiver(NONCE)
    handshake(receiver)
    receiver.handle(request(1, 'begin', c=32, h='a' * 64))
    assert not receiver.handle(request(2, 'point', i=0, p=point))['ok']
    assert not receiver.points


class Buffer:
    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        self.data.extend(data)
        return len(data)


@pytest.mark.parametrize('operation', [[], {}])
def test_malformed_operation_returns_wire_error_ack_and_still_accepts_cancel(operation):
    receiver = rehearsal.Receiver(NONCE)
    upload(receiver, points())
    outgoing, incoming = Buffer(), Buffer()
    local = rehearsal.codec(outgoing, rehearsal.preflight.LOCAL_ID)
    remote = rehearsal.codec(incoming, rehearsal.preflight.REMOTE_ID)

    def roundtrip(packet):
        outgoing.data.clear()
        incoming.data.clear()
        rehearsal.send(local, packet, rehearsal.preflight.REMOTE_ID)
        request_message, = remote.parse_buffer(bytes(outgoing.data))
        response = receiver.handle(rehearsal.decode(request_message, remote=True))
        rehearsal.send(remote, response, rehearsal.preflight.LOCAL_ID)
        response_message, = local.parse_buffer(bytes(incoming.data))
        return rehearsal.decode(response_message)

    invalid = request(34, operation)
    response = roundtrip(invalid)
    assert response == dict(n=NONCE, q=34, ok=False, e='invalid_fields')
    assert roundtrip(invalid) == response  # A retried bad packet has the same ACK.
    assert not receiver.test_started and receiver.points == points()
    assert roundtrip(request(99, 'cancel')) == dict(n=NONCE, q=99, ok=True)
    assert receiver.cancelled and not receiver.points


def test_real_mavlink2_tunnel_roundtrip_and_all_payloads_fit():
    receiver, wire = rehearsal.Receiver(NONCE), Buffer()
    local = rehearsal.codec(wire, rehearsal.preflight.LOCAL_ID)
    remote = rehearsal.codec(None, rehearsal.preflight.REMOTE_ID)
    rows = points()
    packets = [request(0, 'pose', f=rehearsal.FRAME, s=rehearsal.SOURCE),
               request(1, 'begin', c=32, h=rehearsal.digest(rows))]
    packets.extend(request(i + 2, 'point', i=i, p=row) for i, row in enumerate(rows))
    packets.extend([request(34, 'commit'), request(35, 'start', h=rehearsal.digest(rows)),
                    request(36, 'sample', i=31), request(37, 'hold'), request(38, 'finish')])
    for packet in packets:
        wire.data.clear()
        rehearsal.send(local, packet, rehearsal.preflight.REMOTE_ID)
        messages = remote.parse_buffer(bytes(wire.data))
        assert len(messages) == 1 and messages[0].get_type() == 'TUNNEL'
        assert rehearsal.decode(messages[0], remote=True) == packet
        response = receiver.handle(packet)
        assert response['ok']
        assert len(rehearsal.compact(response).encode()) <= 128
        assert rehearsal.decode(messages[0], remote=False) is None
    with pytest.raises(ValueError, match='128'):
        rehearsal.send(local, {'large': 'x' * 128}, rehearsal.preflight.REMOTE_ID)


def test_decoder_rejects_wrong_address_payload_type_nan_and_oversize():
    fields = dict(get_type=lambda: 'TUNNEL', get_srcSystem=lambda: 251,
                  get_srcComponent=lambda: 196, target_system=250, target_component=196,
                  payload_type=32768, payload_length=2, payload=list(b'{}'))
    assert rehearsal.decode(SimpleNamespace(**fields)) == {}
    for key, value in [('target_system', 1), ('target_component', 1), ('payload_type', 0),
                       ('payload_length', 129)]:
        assert rehearsal.decode(SimpleNamespace(**dict(fields, **{key: value}))) is None
    malformed = b'{"x":NaN}'
    assert rehearsal.decode(SimpleNamespace(**dict(fields, payload=list(malformed),
                                                   payload_length=len(malformed)))) is None


class Loopback:
    """Full pymavlink wire roundtrip, no serial device or SSH is opened."""
    def __init__(self, drop_sequence=None):
        self.receiver = rehearsal.Receiver(NONCE)
        self.remote = rehearsal.codec(None, rehearsal.preflight.REMOTE_ID)
        self.output = Buffer()
        self.encoder = rehearsal.codec(self.output, rehearsal.preflight.REMOTE_ID)
        self.drop_sequence, self.dropped = drop_sequence, False
        self.sent_types = []

    def write(self, data):
        for message in self.remote.parse_buffer(data) or ():
            self.sent_types.append(message.get_type())
            packet = rehearsal.decode(message, remote=True)
            response = self.receiver.handle(packet)
            if response is not None:
                if packet['q'] == self.drop_sequence and not self.dropped:
                    self.dropped = True
                else:
                    rehearsal.send(self.encoder, response, rehearsal.preflight.LOCAL_ID)
        return len(data)

    def read(self, size):
        data = bytes(self.output.data[:size])
        del self.output.data[:size]
        return data


@pytest.mark.parametrize('drop_sequence', [None, 2, 34, 35, 41, 42])
def test_real_planner_and_codec_exchange_all_points_and_retries(drop_sequence, capsys):
    port = Loopback(drop_sequence)
    result = rehearsal.exchange(rehearsal.Client(port, NONCE, timeout=.002))
    assert result['success']
    assert result['acknowledged_points'] == result['transmitted_points'] == 32
    assert len(result['path']['samples']) > 32
    assert len(result['transport_points']) == len(port.receiver.points) == 32
    assert result['home_world'] == rehearsal.HOME
    assert result['path']['home'] == rehearsal.HOME
    assert result['path']['goal'] != rehearsal.TARGET  # MC gate exit is 5 m beyond target.
    assert result['remote_positions'][-1]['position'] == pytest.approx(result['path']['goal'], abs=1e-5)
    assert len(result['remote_positions']) == 5
    assert result['plan_sha256'] == rehearsal.digest(port.receiver.points)
    assert result['plan_sha256'] != result['path']['samples_sha256']
    assert result['retries'] == int(drop_sequence is not None)
    assert result['start_requested'] and result['start_acknowledged'] and result['hold_acknowledged']
    assert port.receiver.finished and set(port.sent_types) == {'TUNNEL'}
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    plan = next(event for event in events if event['event'] == 'plan')
    assert plan['path'] == result['path'] and plan['plan_sha256'] == result['plan_sha256']
    assert plan['transport_points'] == result['transport_points']
    assert all(plan[key] == value for key, value in rehearsal.test_metadata().items())
    assert events.index(plan) < next(i for i, event in enumerate(events) if event.get('stage') == 'path')
    assert {'start', 'hold'} <= {event.get('stage') for event in events}
    ready = next(event for event in events if event['event'] == 'ready')
    assert ready['plan_sha256'] == result['plan_sha256'] and ready['acknowledged_points'] == 32
    assert ready['transport_points'] == result['transport_points'] and 'path' not in ready
    for event in [*events, dict(result, **rehearsal.test_metadata(), event='complete')]:
        assert len(json.dumps(event, separators=(',', ':'), ensure_ascii=False).encode()) + 1 <= 65536


def test_hash_mismatch_rejects_commit_and_progress():
    receiver = rehearsal.Receiver(NONCE)
    upload(receiver, points())
    receiver.points[-1][1] += .01
    assert receiver.handle(request(34, 'commit'))['e'] == 'path_mismatch'
    assert receiver.handle(request(35, 'sample', i=0))['e'] == 'invalid_sample'


def test_mock_start_requires_committed_hash_and_is_applied_only_once():
    unprepared = rehearsal.Receiver(NONCE)
    handshake(unprepared)
    assert unprepared.handle(request(1, 'start', h='a' * 64))['e'] == 'start_not_ready'
    assert not unprepared.test_started
    receiver, rows = rehearsal.Receiver(NONCE), points()
    upload(receiver, rows)
    assert receiver.handle(request(34, 'commit'))['ok']
    assert receiver.handle(request(35, 'start', h='a' * 64))['e'] == 'start_not_ready'
    assert not receiver.test_started
    packet = request(36, 'start', h=rehearsal.digest(rows))
    accepted = receiver.handle(packet)
    assert accepted['s'] == 'test_started' and receiver.test_started
    assert receiver.handle(packet) is accepted and len(receiver.cache) == 37
    assert receiver.handle(request(37, 'start', h=rehearsal.digest(rows)))['e'] == 'start_not_ready'
    assert receiver.handle(request(38, 'hold'))['s'] == 'test_hold'
    assert receiver.handle(request(39, 'sample', i=31))['e'] == 'invalid_sample'
    assert receiver.handle(request(40, 'finish'))['ok']
    assert receiver.handle(packet)['e'] == 'finished'
    assert receiver.handle(request(41, 'start', h=rehearsal.digest(rows)))['e'] == 'finished'
    assert receiver.handle(request(99, 'cancel'))['ok']
    assert receiver.handle(packet)['e'] == 'cancelled' and not receiver.test_started


@pytest.mark.parametrize('operation', ['start', 'hold'])
def test_exchange_rejects_wrong_state_ack(operation):
    port = Loopback()
    client = rehearsal.Client(port, NONCE, timeout=.002)
    actual_request = client.request
    def wrong_ack(name, **values):
        response = actual_request(name, **values)
        return dict(response, s='unexpected') if name == operation else response
    client.request = wrong_ack
    with pytest.raises(ValueError, match='ACK'):
        rehearsal.exchange(client)
    assert not port.receiver.finished


def test_cancel_is_nonce_bound_idempotent_and_clears_partial_path():
    receiver = rehearsal.Receiver(NONCE)
    upload(receiver, points())
    assert receiver.handle(dict(n='wrong', q=99, o='cancel')) is None
    assert len(receiver.points) == 32
    assert receiver.handle(request(99, 'cancel'))['ok']
    assert receiver.handle(request(99, 'cancel'))['ok']
    assert receiver.cancelled and receiver.finished and not receiver.points
    assert receiver.handle(request(34, 'commit'))['e'] == 'cancelled'


def test_client_timeout_has_only_three_transmissions():
    port = SimpleNamespace(write=lambda data: sent.append(data), read=lambda size: b'')
    sent = []
    with pytest.raises(TimeoutError):
        rehearsal.Client(port, NONCE, timeout=.001).request('pose', f=rehearsal.FRAME, s=rehearsal.SOURCE)
    assert len(sent) == 3


def test_bootstrap_imports_without_remote_package(tmp_path):
    result = subprocess.run([sys.executable, '-', '--remote-respond', '--nonce', '0'],
        input=rehearsal.bootstrap(), text=True, capture_output=True, cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': '', 'PYTHONDONTWRITEBYTECODE': '1'}, timeout=5)
    assert result.returncode != 0 and 'invalid nonce' in result.stderr
    assert 'ModuleNotFoundError' not in result.stderr
    assert not list(tmp_path.iterdir())


def test_rf_only_run_cancellation_sends_only_cancel_and_closes_radio(monkeypatch):
    events = []
    class Port:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append('port_closed')

        def write(self, data):
            parser = rehearsal.codec(None, rehearsal.preflight.REMOTE_ID)
            packet = rehearsal.decode(parser.parse_buffer(data)[0], remote=True)
            assert packet['o'] == 'cancel' and packet['q'] == 99
            events.append('cancel_sent')
            return len(data)

    monkeypatch.setattr(rehearsal.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(rehearsal.preflight, 'open_radio', lambda *args: Port())
    monkeypatch.setattr(rehearsal.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH/process started'))
    monkeypatch.setattr(rehearsal.preflight, 'read_remote_ready', lambda *a: pytest.fail('SSH handshake attempted'))
    def cancel(*a, **k):
        raise KeyboardInterrupt()
    monkeypatch.setattr(rehearsal, 'exchange', cancel)
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=rehearsal.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, wait_for_start=False)
    with pytest.raises(KeyboardInterrupt):
        rehearsal.run(args)
    assert events == ['cancel_sent', 'port_closed']


def test_rf_only_run_success_uses_existing_relay_and_closes_radio(monkeypatch, capsys):
    class Radio(Loopback):
        closed = False
        def __enter__(self): return self
        def __exit__(self, *args): self.closed = True
    radio = Radio()
    monkeypatch.setattr(rehearsal.secrets, 'randbits', lambda bits: int(NONCE, 16))
    monkeypatch.setattr(rehearsal.preflight, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(rehearsal.preflight, 'open_radio', lambda *a: radio)
    monkeypatch.setattr(rehearsal.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH/process started'))
    monkeypatch.setattr(rehearsal.preflight, 'read_remote_ready', lambda *a: pytest.fail('SSH handshake attempted'))
    result = rehearsal.run(SimpleNamespace(pi_host='unused', telemetry_device='/dev/ttyUSB99',
        telemetry_baud=57600, wait_for_start=False))
    assert result['success'] and result['start_acknowledged'] and radio.closed
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    ready = next(row for row in rows if row.get('event') == 'ready')
    assert ready['test_only'] and ready['flight_ready'] is False
    assert ready['actual_fc_position_observed'] is False
    assert set(radio.sent_types) == {'TUNNEL'} and radio.receiver.finished


def test_cli_failure_has_explicit_synthetic_contract_and_cancellation_no_success(monkeypatch, capsys):
    def fail(args):
        raise RuntimeError('test missing port')
    monkeypatch.setattr(rehearsal, 'run', fail)
    assert rehearsal.main([]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result['event'] == 'complete' and result['success'] is False
    assert result['test_only'] is True and result['flight_ready'] is False
    assert result['actual_fc_position_observed'] is False
    assert result['vehicle_source'] == rehearsal.SOURCE and result['frame_id'] == rehearsal.FRAME
    def cancel(args):
        raise KeyboardInterrupt()
    monkeypatch.setattr(rehearsal, 'run', cancel)
    assert rehearsal.main([]) == 130
    assert not capsys.readouterr().out


def test_remote_inactivity_closes_radio_and_keeps_no_daemon(monkeypatch, capsys):
    events = []
    class Port:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            events.append('closed')

        def read(self, size):
            return b''
    stamps = iter([0., 0., 4.1])
    monkeypatch.setattr(rehearsal.time, 'monotonic', lambda: next(stamps))
    monkeypatch.setattr(rehearsal.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(rehearsal.preflight, 'open_radio', lambda *args: Port())
    args = SimpleNamespace(telemetry_device=rehearsal.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, nonce=123)
    assert rehearsal.remote_respond(args) == 1
    assert events == ['closed'] and json.loads(capsys.readouterr().out)['state'] == 'ready'


def test_rehearsal_matches_current_mc_profile_with_full_display_samples(monkeypatch):
    from balloon_locator.stl_airframe import load_profile
    from jol_perception import static_flight_core
    profile = load_profile(Path(rehearsal.__file__).resolve().parents[1] / 'config' / 'stl_pacer_quad.json')
    actual_build, options_seen = static_flight_core.build_static_plan, []
    def build(home, target, **options):
        options_seen.append(options.copy())
        return actual_build(home, target, **options)
    monkeypatch.setattr(static_flight_core, 'build_static_plan', build)
    transport, path = rehearsal.preview_path(rehearsal.HOME)
    expected = {key: value for key, value in profile['flight_parameters'].items()
                if key in rehearsal.PLANNER_KEYS}
    assert options_seen[0] == dict(expected, target_covariance=[[.01, 0., 0.], [0., .01, 0.], [0., 0., .01]])
    assert 'vision_vel_gain' not in options_seen[0] and 'heading_offset_rad' not in options_seen[0]
    assert path['max_speed_m_s'] == 8. and path['takeoff_height_m'] == 3.
    assert path['continuous_takeoff'] and path['controller_profile'] == 'aggressive_multicopter'
    assert path['gate']['center_world'] == rehearsal.TARGET and path['gate']['exit_distance_m'] == 5.
    assert path['gate']['hold_world'] == path['goal']
    full = [[row['time_s'], *row['position']] for row in path['samples']]
    assert len(full) > len(transport) == 32
    assert path['samples_sha256'] == rehearsal.digest(full) != rehearsal.digest(transport)
    assert path['duration_s'] == full[-1][0]


def ready_client():
    port = Loopback()
    rows = points()
    upload(port.receiver, rows)
    assert port.receiver.handle(request(34, 'commit'))['ok']
    client = rehearsal.Client(port, NONCE, timeout=.002)
    client.sequence = 35
    return client, port, rehearsal.digest(rows)


def test_manual_callback_observes_ready_and_runs_before_any_start(capsys):
    port, calls = Loopback(), []
    def approve(client, expected_hash):
        assert port.receiver.committed and not port.receiver.test_started
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert events[-1]['event'] == 'ready' and events[-1]['plan_sha256'] == expected_hash
        assert client.request('ready', h=expected_hash)['s'] == 'test_ready'
        assert not port.receiver.test_started
        calls.append(expected_hash)
    result = rehearsal.exchange(rehearsal.Client(port, NONCE, timeout=.002), await_start=approve)
    assert calls == [result['plan_sha256']] and result['start_acknowledged']


def test_cancelled_callback_sends_no_start(capsys):
    port = Loopback()
    def cancel(client, expected_hash):
        raise KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        rehearsal.exchange(rehearsal.Client(port, NONCE, timeout=.002), await_start=cancel)
    assert port.receiver.committed and not port.receiver.test_started
    assert all(json.loads(content).get('o') != 'start' for content, reply in port.receiver.cache.values())


@pytest.mark.parametrize('action,hash_value,expected_error', [
    ('start', None, None), ('start', 'a' * 64, ValueError),
    ('cancel', None, ValueError), (None, None, RuntimeError)])
def test_stdin_start_requires_current_hash_and_rejects_eof(action, hash_value, expected_error):
    client, port, expected_hash = ready_client()
    read_fd, write_fd = os.pipe()
    try:
        if action is not None:
            os.write(write_fd, (json.dumps(dict(action=action, plan_sha256=hash_value or expected_hash)) + '\n').encode())
    finally:
        os.close(write_fd)
    with os.fdopen(read_fd, 'rb', buffering=0) as stream:
        if expected_error:
            with pytest.raises(expected_error):
                rehearsal.wait_for_start(client, expected_hash, input_stream=stream, timeout=.1)
        else:
            rehearsal.wait_for_start(client, expected_hash, input_stream=stream, timeout=.1)
    assert not port.receiver.test_started
    assert client.sequence == 36  # One ready keepalive, no START inside stdin reader.


def test_stdin_timeout_keeps_session_ready_without_start():
    client, port, expected_hash = ready_client()
    read_fd, write_fd = os.pipe()
    try:
        with os.fdopen(read_fd, 'rb', buffering=0) as stream:
            with pytest.raises(TimeoutError):
                rehearsal.wait_for_start(client, expected_hash, input_stream=stream, timeout=.02)
    finally:
        os.close(write_fd)
    assert not port.receiver.test_started and client.sequence == 36


def test_keepalive_is_idempotent_and_rejects_hash_or_started_state():
    client, port, expected_hash = ready_client()
    packet = request(35, 'ready', h=expected_hash)
    first = port.receiver.handle(packet)
    assert first['s'] == 'test_ready' and not port.receiver.test_started
    assert port.receiver.handle(packet) is first
    assert port.receiver.handle(request(36, 'ready', h='0' * 64))['ok'] is False
    assert port.receiver.handle(request(37, 'start', h=expected_hash))['s'] == 'test_started'
    assert port.receiver.handle(request(38, 'ready', h=expected_hash))['ok'] is False


def test_jsonl_output_enforces_64_kib_bound(capsys):
    with pytest.raises(ValueError, match='64 KiB'):
        rehearsal.emit(dict(event='plan', oversized='x' * 65536))
    assert not capsys.readouterr().out
