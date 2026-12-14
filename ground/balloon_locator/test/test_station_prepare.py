"""Exact local preview staging uses only TUNNEL; no hardware or SSH is opened."""
from copy import deepcopy
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from balloon_locator import station_prepare as prepare
from balloon_locator import station_rehearsal as rehearsal
from balloon_locator.stl_airframe import load_profile
from jol_perception.observation_path import sample_plan
from jol_perception.static_flight_core import build_static_plan

NONCE = '0123456789abcdef'


@pytest.fixture
def proposal():
    profile = load_profile(Path(__file__).resolve().parents[1] / 'config' / 'stl_pacer_quad.json')
    options = {key: value for key, value in profile['flight_parameters'].items() if key in rehearsal.PLANNER_KEYS}
    return dict(action='prepare', field_profile_revision='field_test_01', home_source='manual_user',
                frame_id='world_z_up', target_source='camera_size_estimate',
                target_stamp_sec=1234567890.25, home_world=[3., 0., -1.], target_world=[30., 12., 10.],
                local_geometry_ready=True, command_ready=False,
                plan=build_static_plan([3., 0., -1.], [30., 12., 10.], **options))


def packet(seq, operation, **values):
    return dict(n=NONCE, q=seq, o=operation, **values)


def upload(receiver, proposal):
    envelope = prepare.normalize(proposal)
    data = prepare.compact(envelope).encode()
    assert receiver.handle(packet(0, 'begin', b=len(data), h=prepare.digest(envelope)))['ok']
    chunks = [data[i:i+prepare.CHUNK_BYTES] for i in range(0, len(data), prepare.CHUNK_BYTES)]
    for index, chunk in enumerate(chunks, 1):
        assert receiver.handle(packet(index, 'part', d=base64.b64encode(chunk).decode()))['ok']
    return len(chunks)+1


def test_exact_path_reconstructed_at_all_source_samples_without_sampling_loss(proposal):
    envelope = prepare.normalize(proposal)
    assert prepare.normalize(envelope) == envelope
    assert len(prepare.compact(envelope)) < len(prepare.compact(proposal)) / 20
    assert 'samples' not in envelope['plan']
    for row in proposal['plan']['samples']:
        actual = sample_plan(envelope['plan'], row['time_s'])
        for field in ('position', 'velocity', 'acceleration', 'jerk'):
            assert actual[field] == pytest.approx(row[field], abs=1e-10)
    assert envelope['home_source'] == 'manual_user'
    assert envelope['frame_id'] == 'world_z_up'
    assert envelope['home_world'] == [3., 0., -1.]
    assert not envelope['command_ready']


def test_default_quintic_timing_reconstructs_the_existing_stop_at_join_plan(proposal):
    proposal['plan'] = json.loads(json.dumps(build_static_plan(proposal['home_world'], proposal['target_world'],
                                       max_speed=1.5, max_acceleration=.6, max_jerk=1.2,
                                       takeoff_height=3., standoff=1., controller_profile='legacy')))
    assert all('time_control_points' not in part for part in proposal['plan']['segments'])
    envelope = prepare.normalize(proposal)
    for row in proposal['plan']['samples'][::20]:
        actual = sample_plan(envelope['plan'], row['time_s'])
        assert actual['position'] == pytest.approx(row['position'], abs=1e-10)
        assert actual['velocity'] == pytest.approx(row['velocity'], abs=1e-10)


def test_normalized_plan_keeps_its_own_target_provenance(proposal):
    envelope = prepare.normalize(proposal)
    assert envelope['plan']['target_world'] == proposal['plan']['target_world']
    assert prepare.normalize(envelope) == envelope


def test_changed_envelope_target_cannot_relabel_an_unchanged_curve(proposal):
    envelope = prepare.normalize(proposal)
    original_plan = deepcopy(envelope['plan'])
    envelope['target_world'][1] += 20.
    assert envelope['plan'] == original_plan
    with pytest.raises(ValueError, match='target_mismatch'):
        prepare.normalize(envelope)


@pytest.mark.parametrize('normalized', [False, True])
def test_missing_plan_target_is_rejected_without_inventing_provenance(proposal, normalized):
    envelope = prepare.normalize(proposal) if normalized else proposal
    envelope['plan'].pop('target_world', None)
    with pytest.raises(ValueError, match='invalid_plan_target_world'):
        prepare.normalize(envelope)


def test_receiver_rejects_rehashed_target_change_for_an_unchanged_curve(proposal):
    envelope = prepare.normalize(proposal)
    envelope['target_world'][1] += 20.
    data = prepare.compact(envelope).encode()
    receiver = prepare.Receiver(NONCE)
    assert receiver.handle(packet(0, 'begin', b=len(data), h=prepare.digest(envelope)))['ok']
    chunks = [data[i:i+prepare.CHUNK_BYTES] for i in range(0, len(data), prepare.CHUNK_BYTES)]
    for index, chunk in enumerate(chunks, 1):
        assert receiver.handle(packet(index, 'part', d=base64.b64encode(chunk).decode()))['ok']
    reply = receiver.handle(packet(len(chunks)+1, 'commit'))
    assert reply['ok'] is False and reply['e'] == 'target_mismatch'
    assert receiver.envelope is None and receiver.finished is False


@pytest.mark.parametrize('field,value', [
    ('action', 'start'), ('home_source', 'fc'), ('frame_id', 'local_ned'), ('frame_id', 'camera_local_z_up'),
    ('local_geometry_ready', False), ('command_ready', 1), ('field_profile_revision', ''),
    ('target_source', None), ('target_stamp_sec', float('nan')),
    ('home_world', [3., False, -1.]), ('target_world', [float('inf'), 0., 0.]),
    ('target_world', [10**1000, 0., 0.]),
])
def test_invalid_contract_fields_reject_without_transport(proposal, field, value):
    proposal[field] = value
    with pytest.raises(ValueError):
        prepare.normalize(proposal)


@pytest.mark.parametrize('alter', [
    lambda p: p.update(model='linear'),
    lambda p: p.update(frame_id='local_ned'),
    lambda p: p.update(valid=False),
    lambda p: p.update(home=[0., 0., 0.]),
    lambda p: p.update(target_world=[0., 0., 10.]),
    lambda p: p.update(duration_s=p['duration_s']+1.),
    lambda p: p.update(goal=[0., 0., 0.]),
    lambda p: p.update(segments=[]),
    lambda p: p['segments'][0].update(start_time_s=.1),
    lambda p: p['segments'][0].update(duration_s=0.),
    lambda p: p['segments'][0].update(control_points=[[0., 0., 0.]]*4),
    lambda p: p['segments'][0].update(time_control_points=[0., .8, .1, .9, .99, 1.]),
    lambda p: p['segments'][0].update(time_control_points=[0., 0., 1.]),
])
def test_malformed_exact_curve_is_rejected(proposal, alter):
    alter(proposal['plan'])
    with pytest.raises(ValueError):
        prepare.normalize(proposal)


def test_every_metadata_and_time_law_change_changes_plan_hash(proposal):
    original = prepare.normalize(proposal)
    expected = prepare.digest(original)
    for field, value in [('field_profile_revision', 'revision2'), ('target_stamp_sec', 1234567891.),
                         ('target_source', 'another_estimator')]:
        changed = deepcopy(original)
        changed[field] = value
        assert prepare.digest(prepare.normalize(changed)) != expected
    changed = deepcopy(original)
    changed['plan']['segments'][0]['time_control_points'][2] += .001
    assert prepare.digest(prepare.normalize(changed)) != expected


def test_receiver_checks_full_hash_then_cancellation_removes_memory(proposal):
    receiver = prepare.Receiver(NONCE)
    commit_seq = upload(receiver, proposal)
    commit = packet(commit_seq, 'commit')
    ack = receiver.handle(commit)
    assert ack['ok'] and ack['h'] == prepare.digest(prepare.normalize(proposal))
    assert ack['c'] == len(proposal['plan']['segments'])
    assert ack['v'] == 1  # Remote finite PVAJ / C2 check, not FC readiness.
    assert receiver.handle(commit) is ack
    assert receiver.envelope == prepare.normalize(proposal)
    assert receiver.handle(packet(commit_seq+1, 'start'))['e'] == 'finished'
    assert receiver.handle(packet(prepare.CANCEL_SEQUENCE, 'cancel'))['ok']
    assert receiver.cancelled and receiver.envelope is None
    assert not receiver.data and not receiver.cache and receiver.expected_hash is None
    assert receiver.handle(commit)['e'] == 'cancelled'


def test_receiver_rejects_exactly_hashed_but_nonstationary_path(proposal):
    proposal['plan']['segments'][0]['time_control_points'] = [0., .1, .2, .6, .9, 1.]
    receiver = prepare.Receiver(NONCE)
    seq = upload(receiver, proposal)
    response = receiver.handle(packet(seq, 'commit'))
    assert not response['ok']
    assert receiver.envelope is None and not receiver.finished


@pytest.mark.parametrize('version', [None, 0, 2, True, '1'])
def test_client_requires_remote_curve_evaluation(proposal, version):
    class Client:
        retries = 0

        def request(self, operation, **values):
            return dict(h=prepare.digest(prepare.normalize(proposal)),
                        c=len(proposal['plan']['segments']), v=version)

    with pytest.raises(ValueError, match='곡선'):
        prepare.exchange(Client(), proposal)


def test_receiver_duplicates_order_nonce_and_conflicting_requests(proposal):
    receiver = prepare.Receiver(NONCE)
    begin = packet(0, 'begin', b=1, h='a'*64)
    ack = receiver.handle(begin)
    assert receiver.handle(begin) is ack
    assert receiver.handle(dict(begin, b=2))['e'] == 'sequence_conflict'
    assert receiver.handle(packet(2, 'commit'))['e'] == 'sequence_order'
    assert receiver.handle(dict(begin, q=True)) is None
    assert receiver.handle(dict(begin, n='another_nonce')) is None
    assert receiver.handle(packet(1, 'start'))['e'] == 'invalid_fields'


def test_corrupted_complete_bytes_never_commit(proposal):
    receiver = prepare.Receiver(NONCE)
    seq = upload(receiver, proposal)
    receiver.data[-2] ^= 1
    ack = receiver.handle(packet(seq, 'commit'))
    assert not ack['ok'] and ack['e'] == 'hash_mismatch'
    assert receiver.envelope is None and not receiver.finished


def test_full_hash_without_valid_geometry_does_not_commit(proposal):
    data = prepare.compact(dict(prepare.normalize(proposal), home_source='fc')).encode()
    receiver = prepare.Receiver(NONCE)
    assert receiver.handle(packet(0, 'begin', b=len(data), h=prepare.hashlib.sha256(data).hexdigest()))['ok']
    chunks = [data[i:i+prepare.CHUNK_BYTES] for i in range(0, len(data), prepare.CHUNK_BYTES)]
    for i, row in enumerate(chunks, 1):
        assert receiver.handle(packet(i, 'part', d=base64.b64encode(row).decode()))['ok']
    assert not receiver.handle(packet(len(chunks)+1, 'commit'))['ok']
    assert receiver.envelope is None


@pytest.mark.parametrize('terminal', ['cancelled', 'link_lost', 'hold_expired'])
def test_held_plan_expires_before_cached_ack_and_never_revives(proposal, terminal):
    now = [100.]
    receiver = prepare.Receiver(NONCE, hold=True, clock=lambda: now[0])
    seq = upload(receiver, proposal)
    commit = packet(seq, 'commit')
    receiver.handle(commit)
    expected_hash = prepare.digest(prepare.normalize(proposal))
    keep = packet(seq+1, 'keep', h=expected_hash)
    assert receiver.handle(keep)['r'] == 30000
    assert receiver.envelope is not None and not receiver.finished
    if terminal == 'cancelled':
        assert receiver.handle(packet(prepare.CANCEL_SEQUENCE, 'cancel'))['s'] == 'cleared'
    elif terminal == 'link_lost':
        now[0] += prepare.LEASE_SECONDS
    else:
        for index in range(1, 30):
            now[0] = 100.+index
            assert receiver.handle(packet(seq+1+index, 'keep', h=expected_hash))['ok']
        now[0] = 130.
    assert receiver.handle(commit)['e'] == terminal
    assert receiver.handle(keep)['e'] == terminal
    assert receiver.handle(packet(0, 'begin', b=1, h='a'*64))['e'] == terminal
    assert receiver.finished and receiver.envelope is None and receiver.expected_hash is None
    assert not receiver.data and not receiver.cache


def test_only_new_valid_hold_requests_renew_lease(proposal):
    now = [100.]
    receiver = prepare.Receiver(NONCE, hold=True, clock=lambda: now[0])
    seq = upload(receiver, proposal)
    receiver.handle(packet(seq, 'commit'))
    expected_hash = prepare.digest(receiver.envelope)
    now[0] = 101.
    keep = packet(seq+1, 'keep', h=expected_hash)
    ack = receiver.handle(keep)
    assert receiver.last_request == 101.
    now[0] = 103.
    assert receiver.handle(keep) is ack
    assert not receiver.handle(packet(seq+2, 'keep', h='a'*64))['ok']
    assert receiver.handle(dict(keep, n='old_session')) is None
    assert not receiver.handle(packet(seq+3, 'start'))['ok']
    assert receiver.last_request == 101.
    now[0] = 105.
    receiver.expire()
    assert receiver.release_reason == 'link_lost' and receiver.envelope is None


def test_upload_lease_does_not_renew_on_duplicate_begin():
    now = [100.]
    receiver = prepare.Receiver(NONCE, hold=True, clock=lambda: now[0])
    begin = packet(0, 'begin', b=1, h='a'*64)
    assert receiver.handle(begin)['ok']
    now[0] = 103.9
    assert receiver.handle(begin)['ok']
    now[0] = 104.
    assert receiver.handle(begin)['e'] == 'link_lost'


class Buffer:
    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        self.data.extend(data)
        return len(data)


class Loopback:
    def __init__(self, drop_operation=None, *, hold=False, clock=None):
        self.receiver = prepare.Receiver(NONCE, hold=hold, clock=clock)
        self.remote = prepare.codec(None, prepare.preflight.REMOTE_ID)
        self.output = Buffer()
        self.encoder = prepare.codec(self.output, prepare.preflight.REMOTE_ID)
        self.drop_operation, self.dropped = drop_operation, False
        self.sent_types, self.payload_types, self.operations = [], [], []

    def write(self, data):
        for message in self.remote.parse_buffer(data) or ():
            self.sent_types.append(message.get_type())
            self.payload_types.append(message.payload_type)
            value = prepare.decode(message, remote=True)
            self.operations.append(value['o'])
            response = self.receiver.handle(value)
            if response is not None:
                if value['o'] == self.drop_operation and not self.dropped:
                    self.dropped = True
                else:
                    prepare.send(self.encoder, response, prepare.preflight.LOCAL_ID)
        return len(data)

    def read(self, size):
        data = bytes(self.output.data[:size])
        del self.output.data[:size]
        return data


@pytest.mark.parametrize('drop_operation', [None, 'begin', 'part', 'commit'])
def test_actual_mavlink_wire_roundtrip_with_lost_ack_and_no_flight_message(proposal, drop_operation, capsys):
    port = Loopback(drop_operation)
    result = prepare.exchange(prepare.Client(port, NONCE, timeout=.002), proposal)
    assert result['success'] and result['state'] == 'preview_staged'
    assert result['plan_sha256'] == prepare.digest(port.receiver.envelope)
    assert result['acknowledged_segments'] == len(proposal['plan']['segments'])
    assert result['acknowledged_bytes'] == len(prepare.compact(port.receiver.envelope).encode())
    assert result['retries'] == int(drop_operation is not None)
    assert result['curve_validation'] == 'finite_pvaj_c2_v1'
    assert not result['flight_ready'] and not result['actual_fc_position_observed']
    assert not result['execution_enabled'] and not result['retained_after_exit']
    assert set(port.sent_types) == {'TUNNEL'}
    assert set(port.payload_types) == {prepare.PAYLOAD_TYPE}
    assert set(port.operations) == {'begin', 'part', 'commit'}
    assert json.loads(capsys.readouterr().out)['stage'] == 'prepare'


@pytest.mark.parametrize('elapsed', [2., 0., -1., float('nan'), float('inf')])
def test_upload_goodput_uses_only_exact_payload_bytes_and_upload_clock(proposal, monkeypatch, elapsed):
    envelope = prepare.normalize(proposal)
    digest = prepare.digest(envelope)
    operations = []

    class DirectClient:
        retries = 0

        def request(self, operation, **values):
            operations.append(operation)
            return dict(h=digest, c=len(envelope['plan']['segments']), v=1) if operation == 'commit' else {}

    ticks = iter([100., 100.+elapsed])

    def clock():
        # Start before begin, end directly after commit; no other stage is timed.
        assert not operations or operations[-1] == 'commit'
        return next(ticks)

    monkeypatch.setattr(prepare, 'time', SimpleNamespace(monotonic=clock))
    if elapsed != 2.:
        with pytest.raises(ValueError, match='invalid_upload_elapsed'):
            prepare.exchange(DirectClient(), proposal)
        return
    result = prepare.exchange(DirectClient(), proposal)
    payload_bytes = len(prepare.compact(envelope).encode())
    assert result['upload_elapsed_s'] == 2.
    assert result['payload_bytes_per_sec'] == payload_bytes / 2.
    assert result['payload_bits_per_sec'] == 8. * payload_bytes / 2.


def test_decoder_excludes_synthetic_rehearsal_and_bad_json():
    fields = dict(get_type=lambda: 'TUNNEL', get_srcSystem=lambda: 251,
                  get_srcComponent=lambda: 196, target_system=250, target_component=196,
                  payload_type=prepare.PAYLOAD_TYPE, payload_length=2, payload=list(b'{}'))
    assert prepare.decode(SimpleNamespace(**fields)) == {}
    for key, value in [('target_system', 1), ('target_component', 1), ('payload_type', rehearsal.PAYLOAD_TYPE),
                       ('payload_length', 129)]:
        assert prepare.decode(SimpleNamespace(**dict(fields, **{key: value}))) is None
    for malformed in (b'{"a":NaN}', b'{"a":1,"a":2}'):
        assert prepare.decode(SimpleNamespace(**dict(fields, payload=list(malformed),
                                                     payload_length=len(malformed)))) is None
    with pytest.raises(ValueError, match='128'):
        prepare.send(prepare.codec(Buffer(), 250), {'large': 'x'*128}, 251)


def test_client_timeout_is_bounded_and_honors_cancel():
    port = Buffer()
    port.read = lambda size: b''
    client = prepare.Client(port, NONCE, timeout=.001)
    with pytest.raises(TimeoutError):
        client.request('begin', b=1, h='a'*64)
    assert client.retries == 2
    def cancel():
        raise KeyboardInterrupt()
    client = prepare.Client(port, NONCE, check_cancel=cancel)
    before = len(port.data)
    with pytest.raises(KeyboardInterrupt):
        client.request('commit')
    assert len(port.data) == before


def test_stdin_prepare_then_cancel_in_same_read(proposal):
    read_fd, write_fd = os.pipe()
    normalized = prepare.normalize(proposal)
    data = (prepare.compact(normalized)+'\n{"action":"cancel"}\n').encode()
    assert len(data) < 4096
    os.write(write_fd, data)
    os.close(write_fd)
    with os.fdopen(read_fd, 'rb') as stream:
        reader = prepare.Input(stream)
        assert reader.read_prepare() == normalized
        with pytest.raises(KeyboardInterrupt):
            reader.check_cancel()


def test_invalid_prepare_does_not_open_radio_or_ssh(monkeypatch, proposal):
    def forbidden(*args, **kwargs):
        raise AssertionError('transport opened before validation')
    monkeypatch.setattr(prepare.preflight, 'port_readiness', forbidden)
    monkeypatch.setattr(prepare.subprocess, 'Popen', forbidden)
    proposal['action'] = 'start'
    with pytest.raises(ValueError):
        prepare.run(SimpleNamespace(), proposal)


def test_bootstrap_is_self_contained_and_creates_no_installation():
    result = subprocess.run([sys.executable, '-I', '-B', '-', '--help'], input=prepare.bootstrap(),
                            text=True, capture_output=True, timeout=5,
                            env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    assert result.returncode == 0, result.stderr
    assert '--pi-host' in result.stdout


def test_bootstrap_reports_missing_numpy_before_opening_a_device():
    block_numpy = '''
import builtins
original_import = builtins.__import__
def checked_import(name, *args, **kwargs):
    if name == 'numpy' or name.startswith('numpy.'):
        raise ImportError('numpy deliberately unavailable')
    return original_import(name, *args, **kwargs)
builtins.__import__ = checked_import
'''
    result = subprocess.run([sys.executable, '-I', '-B', '-', '--remote-respond', '--nonce', '1'],
                            input=block_numpy+prepare.bootstrap(), text=True,
                            capture_output=True, timeout=5)
    assert result.returncode == 1
    reply = json.loads(result.stdout)
    assert reply['state'] == 'fail' and 'numpy' in reply['detail']


@pytest.mark.parametrize('kind', ['success', 'timeout', 'cancel'])
def test_rf_only_run_releases_radio_and_sends_only_cancel_on_failure(monkeypatch, proposal, kind):
    class Port(Buffer):
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            self.closed = True

    port = Port()
    monkeypatch.setattr(prepare.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(prepare.preflight, 'open_radio', lambda *args: port)
    monkeypatch.setattr(prepare.preflight, 'read_remote_ready', lambda *a: pytest.fail('SSH handshake attempted'))
    monkeypatch.setattr(prepare.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH/process started'))

    def exchange(client, envelope):
        if kind == 'timeout':
            raise TimeoutError('mock timeout')
        if kind == 'cancel':
            raise KeyboardInterrupt()
        return {'success': True}

    monkeypatch.setattr(prepare, 'exchange', exchange)
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=prepare.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600)
    if kind == 'success':
        assert prepare.run(args, proposal)['success']
        assert not port.data
    else:
        with pytest.raises(TimeoutError if kind == 'timeout' else KeyboardInterrupt):
            prepare.run(args, proposal)
        messages = prepare.codec(None, 251).parse_buffer(port.data)
        assert len(messages) == 1 and messages[0].get_type() == 'TUNNEL'
        value = prepare.decode(messages[0], remote=True)
        assert value['o'] == 'cancel' and value['q'] == prepare.CANCEL_SEQUENCE
    assert port.closed


def test_maximum_transport_payloads_fit_mavlink_and_sequence_bound():
    packets = [packet(0, 'begin', b=prepare.MAX_PLAN, h='a'*64),
               packet(342, 'part', d='a'*64),
               dict(n=NONCE, q=343, ok=True, h='a'*64, c=32, v=1),
               packet(prepare.CANCEL_SEQUENCE, 'cancel'),
               packet(399, 'keep', h='a'*64),
               dict(n=NONCE, q=399, ok=True, h='a'*64, r=30000),
               dict(n=NONCE, q=prepare.CANCEL_SEQUENCE, ok=True, s='cleared')]
    assert all(len(prepare.compact(value).encode()) <= 128 for value in packets)
    maximum_upload_requests = (prepare.MAX_PLAN+prepare.CHUNK_BYTES-1)//prepare.CHUNK_BYTES+2
    assert maximum_upload_requests + int(prepare.HOLD_SECONDS) < prepare.MAX_SEQUENCE


def test_closed_input_after_prepare_is_allowed_but_partial_second_command_is_not(proposal):
    for suffix in (b'', b'{"action":"start"}'):
        read_fd, write_fd = os.pipe()
        os.write(write_fd, prepare.compact(prepare.normalize(proposal)).encode()+b'\n'+suffix)
        os.close(write_fd)
        with os.fdopen(read_fd, 'rb') as stream:
            reader = prepare.Input(stream)
            reader.read_prepare()
            if suffix:
                with pytest.raises(ValueError, match='incomplete_cancel_input'):
                    reader.check_cancel()
            else:
                reader.check_cancel()


def test_hold_stdin_eof_cancels_instead_of_renewing_the_plan(proposal):
    read_fd, write_fd = os.pipe()
    os.write(write_fd, prepare.compact(prepare.normalize(proposal)).encode()+b'\n')
    os.close(write_fd)
    with os.fdopen(read_fd, 'rb') as stream:
        reader = prepare.Input(stream, eof_cancels=True)
        reader.read_prepare()
        with pytest.raises(KeyboardInterrupt):
            reader.check_cancel()


class FakeClock:
    def __init__(self):
        self.now = 100.

    def monotonic(self):
        return self.now

    def sleep(self, elapsed):
        self.now += elapsed


class HeldLoopback(Loopback):
    def __init__(self, clock, drop_operation=None, *, drop_all=False):
        super().__init__(drop_operation, hold=True, clock=clock.monotonic)
        self.clock, self.drop_all, self.closed = clock, drop_all, False

    def read(self, size):
        self.clock.sleep(.001)
        data = super().read(size)
        return b'' if self.drop_all else data

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.closed = True


@pytest.mark.parametrize('drop_operation', [None, 'keep', 'cancel'])
def test_hold_wire_ack_renewal_is_bounded_and_cancel_is_confirmed(proposal, monkeypatch, capsys, drop_operation):
    clock = FakeClock()
    monkeypatch.setattr(prepare, 'time', clock)
    port = HeldLoopback(clock, drop_operation)
    client = prepare.Client(port, NONCE, timeout=.003)
    result = prepare.exchange(client, proposal)
    started = clock.now
    assert prepare.wait_held(client, result, SimpleNamespace(poll=lambda: None)) == 'hold_expired'
    assert clock.now-started <= prepare.HOLD_SECONDS
    assert client.cancel()
    assert port.receiver.envelope is None and not port.receiver.data and not port.receiver.cache
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    held = [row for row in rows if row['event'] == 'held']
    assert 1 <= len(held) <= 30
    assert [row['heartbeat_seq'] for row in held] == list(range(1, len(held)+1))
    assert all(row['held'] and row['lease_seconds'] == 4. and 0 < row['hold_remaining_s'] <= 30.
               and row['plan_sha256'] == result['plan_sha256']
               and not any(row[key] for key in ('flight_ready', 'actual_fc_position_observed',
                                               'execution_enabled', 'retained_after_exit')) for row in held)
    assert all(a['hold_remaining_s'] > b['hold_remaining_s'] for a, b in zip(held, held[1:]))
    assert client.retries == int(drop_operation is not None)
    assert set(port.sent_types) == {'TUNNEL'}
    assert set(port.operations) == {'begin', 'part', 'commit', 'keep', 'cancel'}


def test_missing_keep_ack_cannot_emit_held_or_confirm_remote_clear(proposal, monkeypatch, capsys):
    clock = FakeClock()
    monkeypatch.setattr(prepare, 'time', clock)
    port = HeldLoopback(clock)
    client = prepare.Client(port, NONCE, timeout=.003)
    result = prepare.exchange(client, proposal)
    capsys.readouterr()
    port.drop_all = True
    with pytest.raises(TimeoutError):
        prepare.wait_held(client, result, SimpleNamespace(poll=lambda: None))
    assert not capsys.readouterr().out
    with pytest.raises(TimeoutError):
        client.cancel()
    # The receiver did clear its memory, but the caller has no acknowledgement.
    assert port.receiver.envelope is None and client.retries == 3


@pytest.mark.parametrize('failure,reason', [(KeyboardInterrupt, 'cancelled'),
                                          (TimeoutError, 'link_lost'), (ValueError, 'failed')])
@pytest.mark.parametrize('drop_cancel', [False, True])
def test_hold_run_reports_only_rf_confirmed_release(proposal, monkeypatch, capsys, failure, reason, drop_cancel):
    clock = FakeClock()
    monkeypatch.setattr(prepare, 'time', clock)
    monkeypatch.setattr(prepare.secrets, 'randbits', lambda bits: int(NONCE, 16))
    port = HeldLoopback(clock)
    monkeypatch.setattr(prepare.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(prepare.preflight, 'open_radio', lambda *args: port)
    monkeypatch.setattr(prepare.preflight, 'read_remote_ready', lambda *a: pytest.fail('SSH handshake attempted'))

    def wait_held(*args):
        port.drop_all = drop_cancel
        raise failure()

    monkeypatch.setattr(prepare.subprocess, 'Popen', lambda *a, **k: pytest.fail('SSH/process started'))
    monkeypatch.setattr(prepare, 'wait_held', wait_held)
    args = SimpleNamespace(pi_host='balloon-pi', telemetry_device=prepare.preflight.DEFAULT_DEVICE,
                           telemetry_baud=57600, hold=True)
    result = prepare.run(args, proposal)
    assert result['state'] == 'released' and result['held'] is False and result['reason'] == reason
    assert result['remote_cleared'] is (not drop_cancel)
    assert result['plan_sha256'] == prepare.digest(prepare.normalize(proposal))
    assert port.closed
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[-1] == dict(result, event='released')
    assert port.operations[-1] == 'cancel'


def test_remote_loop_duplicate_keep_does_not_stop_idle_expiry(proposal, monkeypatch, capsys):
    clock = FakeClock()
    monkeypatch.setattr(prepare, 'time', clock)
    envelope = prepare.normalize(proposal)
    data, expected_hash = prepare.compact(envelope).encode(), prepare.digest(envelope)
    packets = [packet(0, 'begin', b=len(data), h=expected_hash)]
    for index, offset in enumerate(range(0, len(data), prepare.CHUNK_BYTES), 1):
        packets.append(packet(index, 'part', d=base64.b64encode(data[offset:offset+prepare.CHUNK_BYTES]).decode()))
    packets.append(packet(len(packets), 'commit'))
    keep = packet(len(packets), 'keep', h=expected_hash)
    packets.append(keep)

    def wire(value):
        buffer = Buffer()
        prepare.send(prepare.codec(buffer, prepare.preflight.LOCAL_ID), value, prepare.preflight.REMOTE_ID)
        return bytes(buffer.data)

    scheduled = [(100.+index*.01, wire(value)) for index, value in enumerate(packets)]
    last_new = scheduled[-1][0]
    scheduled.extend((last_new+delay, wire(keep)) for delay in (1., 2., 3., 4.1, 5.))

    class Radio(Buffer):
        closed = False

        def __enter__(self):
            return self

        def __exit__(self, *unused):
            self.closed = True

        def read(self, size):
            clock.sleep(.01)
            if scheduled and scheduled[0][0] <= clock.now:
                return scheduled.pop(0)[1]
            return b''

    radio = Radio()
    monkeypatch.setattr(prepare.preflight, 'port_readiness', lambda device: ('pass', '', {}))
    monkeypatch.setattr(prepare.preflight, 'open_radio', lambda *args: radio)
    released_at = []
    original_emit = prepare.emit

    def emit(value):
        if value.get('event') == 'remote_released':
            released_at.append(clock.now)
        original_emit(value)

    monkeypatch.setattr(prepare, 'emit', emit)
    args = SimpleNamespace(telemetry_device=prepare.preflight.DEFAULT_DEVICE, telemetry_baud=57600,
                           nonce=int(NONCE, 16), hold=True)
    assert prepare.remote_respond(args) == 1
    assert radio.closed and len(released_at) == 1
    assert last_new+4. <= released_at[0] < last_new+4.1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[-1] == dict(event='remote_released', reason='link_lost', held=False, memory_cleared=True)
    messages = prepare.codec(None, prepare.preflight.LOCAL_ID).parse_buffer(bytes(radio.data))
    replies = [prepare.decode(message) for message in messages]
    assert any(row.get('h') == expected_hash and row.get('r') is not None for row in replies)
    assert replies[-1]['e'] == 'link_lost'
