"""Native RTL command and handover tests; encoded MAVLink in memory, no hardware."""
from io import BytesIO
from contextlib import nullcontext
import json
import os
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator.field_fc_link import FieldFCLink
from balloon_locator.station_execution import ExecutionClient
from balloon_locator.station_rtl import run_radio
from test_field_fc_link import heartbeat, ack, outgoing, sample, wire
from test_field_execution import inputs
from test_field_session import SessionHarness, NONCE
from test_station_execution_transport import config_for


def connection():
    output = BytesIO()
    conn = SimpleNamespace(mav=M.MAVLink(output, srcSystem=250, srcComponent=191),
        target_system=1, target_component=1, portdead=False, recv_msg=lambda: None)
    return FieldFCLink(conn), output


def test_native_rtl_requires_selected_fresh_px4_without_relaxing_vtol_path_gate():
    link, output = connection()
    assert not link.native_rtl.request(10.)
    link.receive(heartbeat(source=(2, 1)), 10.)
    assert not link.native_rtl.request(10.1)
    link.receive(heartbeat(autopilot=M.MAV_AUTOPILOT_ARDUPILOTMEGA), 10.2)
    assert not link.native_rtl.request(10.3)
    assert not link.receive(heartbeat(vehicle=M.MAV_TYPE_VTOL_QUADROTOR), 11.)
    assert not link.feedback(11.)['connected']  # Existing MC executor still rejects VTOL.
    assert not link.native_rtl.request(13.1)
    link.receive(heartbeat(vehicle=M.MAV_TYPE_VTOL_QUADROTOR), 13.2)
    assert link.native_rtl.request(13.3)
    packets = outgoing(output)
    assert len(packets) == 1 and packets[0].command == M.MAV_CMD_NAV_RETURN_TO_LAUNCH
    assert (packets[0].target_system, packets[0].target_component) == (1, 1)


def test_rtl_ack_and_later_mode_are_separate_and_replay_never_resends():
    link, output = connection()
    link.receive(heartbeat(armed=True), 10.)
    assert link.native_rtl.request(10.1)
    outgoing(output)
    link.receive(heartbeat(mode=4, submode=5, armed=True), 10.2)
    assert not link.native_rtl.status(10.2)['mode_observed']
    link.receive(ack(M.MAV_CMD_NAV_RETURN_TO_LAUNCH, source=(2, 1)), 10.3)
    link.receive(ack(M.MAV_CMD_NAV_RETURN_TO_LAUNCH, target=(99, 191)), 10.31)
    assert not link.native_rtl.status(10.31)['accepted']
    link.receive(ack(M.MAV_CMD_NAV_RETURN_TO_LAUNCH), 10.4)
    result = link.native_rtl.status(10.4)
    assert result['accepted'] and not result['mode_observed'] and not result['terminal']
    link.receive(heartbeat(mode=4, submode=5, armed=True), 10.5)
    result = link.native_rtl.status(10.5)
    assert result['mode_observed'] and result['terminal'] and not result['landing_verified']
    assert link.native_rtl.request(10.6)
    assert outgoing(output) == []


@pytest.mark.parametrize('outcome', ['denied', 'timeout', 'short_write'])
def test_rtl_failure_never_falls_back_to_arm_land_or_previous_path(outcome):
    link, output = connection()
    link.receive(heartbeat(armed=True), 10.)
    if outcome == 'short_write':
        link._writer = SimpleNamespace(write=lambda data: 1)
    assert link.native_rtl.request(10.1)
    outgoing(output)
    if outcome == 'denied':
        link.receive(ack(M.MAV_CMD_NAV_RETURN_TO_LAUNCH, M.MAV_RESULT_DENIED), 10.2)
    result = link.native_rtl.status(19.)
    assert result['state'] == {'denied':'rejected', 'timeout':'timeout', 'short_write':'send_failed'}[outcome]
    assert result['terminal'] and not result['landing_verified']
    for event in (dict(kind='mode', value='AUTO.LAND'), dict(kind='mode', value='OFFBOARD'),
                  dict(kind='arm', value=True), dict(kind='arm', value=False)):
        assert not link.send_command(event, 19.)
    assert not link.send_setpoint(sample(), 19.)
    assert outgoing(output) == []


def test_active_session_rtl_is_idempotent_and_lease_stop_cannot_override(inputs):
    harness = SessionHarness(inputs)
    harness.ready()
    link = harness.peer.link
    request = dict(n=NONCE, q=-2, o='rtl')
    before = len(harness.peer.commands)
    reply = harness.session.handle(request)
    assert reply['ok'] and reply['s'] == 'rtl_requested'
    harness.peer.apply_outgoing()
    assert len(harness.peer.commands) == before+1
    assert harness.peer.commands[-1].command == M.MAV_CMD_NAV_RETURN_TO_LAUNCH
    assert harness.session.handle(request)['ok']
    assert not harness.request('approval')['ok']
    assert harness.request('status')['ok']
    harness.session.shutdown('link_lost')
    assert not harness.session._stop_reason
    harness.session.handle(dict(n=NONCE, q=-1, o='stop'))
    harness.now += 9.
    harness.session.tick()
    harness.peer.apply_outgoing()
    assert len(harness.peer.commands) == before+1
    assert harness.session.status()['phase'] == 'rtl_timeout'
    assert harness.session.can_exit  # Observer release, explicitly not landing evidence.


def test_rtl_without_a_plan_uses_same_nonce_and_no_upload_gate(inputs):
    harness = SessionHarness(inputs)
    assert harness.session.handle(dict(n='f'*16, q=-2, o='rtl')) is None
    result = harness.session.handle(dict(n=NONCE, q=-2, o='rtl'))
    assert result['ok'] and result['s'] == 'rtl_requested'
    assert len(json.dumps(result, separators=(',', ':')).encode()) <= 128
    harness.peer.link.native_rtl.state = 'send_failed'
    harness.peer.link.native_rtl.reason = 'x'*256
    response = harness.session._reply(2**31-1, ok=True, **harness.session._wire_status())
    assert response['ok'] and len(json.dumps(response, separators=(',', ':')).encode()) <= 128


def test_rtl_rf_request_is_out_of_band_without_touching_path_sequence():
    client = ExecutionClient(BytesIO(), NONCE)
    client.sequence = 42
    calls = []
    client._exchange = lambda packet, **kwargs: calls.append((packet, kwargs)) or {'ok':True}
    assert client.rtl()['ok']
    assert client.sequence == 42
    assert calls == [(dict(n=NONCE, q=-2, o='rtl'), dict(attempts=2, cancellable=False))]


def test_execution_hello_checks_exact_config_and_keeps_path_sequence():
    client = ExecutionClient(BytesIO(), NONCE)
    calls = []
    client._exchange = lambda packet: calls.append(packet) or dict(ok=True, c='a'*64)
    assert client.open('a'*64)['ok']
    assert client.sequence == 0
    assert calls == [dict(n=NONCE, q=-3, o='hello', c='a'*64)]
    with pytest.raises(ValueError, match='config_mismatch'):
        client.open('b'*64)


@pytest.mark.parametrize('lost_reply', [False, True])
def test_ground_uses_persistent_rf_owner_and_rtl_never_finally_sends_stop(inputs, monkeypatch, capsys, lost_reply):
    from balloon_locator import station_ground as ground
    calls = []
    class Client:
        def __init__(self, *args, **kwargs): pass
        def open(self, config_hash):
            calls.append('hello')
            assert config_hash == ground.config_digest(config_for(inputs))
        def stage(self, request): return {}
        def rtl(self):
            calls.append('rtl')
            if lost_reply: raise TimeoutError('synthetic_lost_RTL_reply')
        def status(self): return dict(s='rtl_confirmed', r=False, x=True, k=True, t=True, e='')
        def pose(self): return dict(v=False)
        def stop(self): raise AssertionError('STOP must not override RTL')
    commands = SimpleNamespace(rtl=dict(action='rtl', nonce=NONCE), start=None, stop_reason='', check=lambda: None)
    commands.stop = lambda reason: setattr(commands, 'stop_reason', reason)
    monkeypatch.setattr(ground.prepare.preflight, 'port_readiness', lambda _: ('pass', '', {}))
    monkeypatch.setattr(ground.prepare.preflight, 'open_radio', lambda *args: nullcontext(BytesIO()))
    monkeypatch.setattr(ground.execution, 'ExecutionClient', Client)
    monkeypatch.setattr(ground.secrets, 'randbits', lambda _: int(NONCE, 16))
    assert not hasattr(ground, 'launch')  # No network/process startup path remains.
    args = SimpleNamespace(pi_host='unused', telemetry_device='/dev/ttyUSB987654', telemetry_baud=57600)
    result = ground.run(args, inputs[0], config_for(inputs), commands)
    assert calls == ['hello', 'rtl']
    assert result['rtl_requested'] and result['landing_verified'] is False
    assert result.get('rtl_mode_observed', False) is not lost_reply
    capsys.readouterr()


def test_explicit_rtl_read_before_ui_eof_is_not_replaced_with_stop():
    from balloon_locator.station_ground import Commands
    read, write = os.pipe()
    try:
        os.write(write, (json.dumps(dict(action='rtl', nonce=NONCE))+'\n').encode())
        os.close(write)
        write = None
        with os.fdopen(read, 'rb') as stream:
            commands = Commands(stream)
            commands.check()
            assert commands.rtl == dict(action='rtl', nonce=NONCE)
            commands.rtl = None
            with pytest.raises(KeyboardInterrupt):
                commands.check()
    finally:
        if write is not None: os.close(write)


@pytest.mark.parametrize('nonce_ok', [True, False])
def test_idle_rf_needs_nonce_echo_and_fc_then_only_sends_rtl(monkeypatch, capsys, nonce_ok):
    from balloon_locator import station_execution, station_preflight, station_rtl
    queue, sent, closed = [], [], []
    tick = [10.]
    def clock():
        tick[0] += .01
        return tick[0]
    def write(packet):
        message = M.MAVLink(None).parse_char(packet)
        sent.append(message)
        if message.get_type() == 'PING':
            echo = M.MAVLink_ping_message(message.time_usec if nonce_ok else 7, 0, 250, 196)
            queue.extend([wire(echo, source=(251, 196)),
                          heartbeat(vehicle=M.MAV_TYPE_VTOL_QUADROTOR), None])
        else:
            assert message.command == M.MAV_CMD_NAV_RETURN_TO_LAUNCH
            queue.extend([ack(M.MAV_CMD_NAV_RETURN_TO_LAUNCH, target=(250, 196)), None,
                          heartbeat(mode=4, submode=5, vehicle=M.MAV_TYPE_VTOL_QUADROTOR), None])
        return len(packet)
    port = SimpleNamespace(reset_input_buffer=lambda: queue.clear(), write=write)
    conn = SimpleNamespace(mav=M.MAVLink(port, srcSystem=250, srcComponent=196),
        target_system=1, target_component=1, portdead=False, port=port,
        recv_msg=lambda: queue.pop(0) if queue else None, close=lambda: closed.append(True))
    monkeypatch.setattr(station_preflight, 'port_readiness', lambda _: ('pass', '', {}))
    monkeypatch.setattr(station_execution, '_open_fc', lambda config: conn)
    monkeypatch.setattr(station_rtl.time, 'monotonic', clock)
    monkeypatch.setattr(station_rtl.time, 'sleep', lambda _: None)
    result = run_radio(dict(system_id=1, component_id=1), '/dev/ttyFAKE', 57600, NONCE)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert closed == [True]
    commands = [message for message in sent if message.get_type() == 'COMMAND_LONG']
    assert len(commands) == int(nonce_ok)
    assert result == (0 if nonce_ok else 2)
    assert events[-1]['mode_observed'] is nonce_ok
    assert events[-1]['transport'] == 'telemetry'
    assert events[-1]['landing_verified'] is False


def statustext(text, *, source=(1, 1)):
    return wire(M.MAVLink_statustext_message(M.MAV_SEVERITY_INFO, text.encode()), source)


def test_level_calibration_only_when_disarmed_and_sends_one_board_level_command():
    from balloon_locator.station_rtl import NativeLevelCalibration
    link, output = connection()
    level = NativeLevelCalibration(link)
    assert not level.request(10.)  # no heartbeat yet
    level.receive(heartbeat(armed=True), 10.)
    assert not level.request(10.1)  # armed: refused, nothing sent
    assert not outgoing(output)
    level.receive(heartbeat(source=(2, 1)), 10.2)  # other vehicle ignored
    assert not level.request(10.3)
    level.receive(heartbeat(), 10.4)
    assert level.request(10.5) and level.request(10.6)  # second call never re-sends
    packets = outgoing(output)
    assert len(packets) == 1 and packets[0].command == M.MAV_CMD_PREFLIGHT_CALIBRATION
    assert (packets[0].param1, packets[0].param2, packets[0].param3, packets[0].param4,
            packets[0].param5, packets[0].param6) == (0., 0., 0., 0., 2., 0.)


@pytest.mark.parametrize(('events', 'state'), [
    ([('ack', M.MAV_RESULT_ACCEPTED), ('text', '[cal] calibration started: 2 level'),
      ('text', '[cal] progress <40>'), ('text', '[cal] calibration done: level')], 'confirmed'),
    ([('ack', M.MAV_RESULT_ACCEPTED), ('text', '[cal] calibration failed: level')], 'failed'),
    ([('ack', M.MAV_RESULT_DENIED)], 'rejected'),
    ([('ack', M.MAV_RESULT_ACCEPTED), ('armed', None)], 'armed'),
])
def test_level_calibration_result_comes_from_fc_ack_and_statustext(events, state):
    from balloon_locator.station_rtl import NativeLevelCalibration
    link, output = connection()
    level = NativeLevelCalibration(link)
    level.receive(heartbeat(), 10.)
    assert level.request(10.1)
    now = 10.2
    for kind, value in events:
        now += .1
        message = (ack(M.MAV_CMD_PREFLIGHT_CALIBRATION, value) if kind == 'ack' else
                   statustext(value) if kind == 'text' else heartbeat(armed=True))
        level.receive(message, now)
    result = level.status(now)
    assert result['state'] == state and result['terminal']
    assert result['confirmed'] == (state == 'confirmed')
    if state == 'confirmed':
        assert result['progress'] == 100
    assert len(outgoing(output)) == 1  # never retried


def test_level_calibration_times_out_without_result():
    from balloon_locator.station_rtl import LEVEL_TIMEOUT_SEC, NativeLevelCalibration
    link, _ = connection()
    level = NativeLevelCalibration(link)
    level.receive(heartbeat(), 10.)
    level.request(10.1)
    level.receive(ack(M.MAV_CMD_PREFLIGHT_CALIBRATION), 10.2)
    for second in range(11, 50):
        level.receive(heartbeat(), float(second))
    assert not level.status(10.1+LEVEL_TIMEOUT_SEC-.1)['terminal']
    result = level.status(10.2+LEVEL_TIMEOUT_SEC)
    assert result['state'] == 'timeout' and result['reason'] == 'result_unconfirmed'


@pytest.mark.parametrize('invalid', ['no_ack', 'no_start', 'other_calibration',
    'before_request', 'wrong_source', 'wrong_ack_target', 'side_done', 'old_done_format'])
def test_level_requires_transaction_ack_and_exact_level_start_then_completion(invalid):
    from balloon_locator.station_rtl import NativeLevelCalibration
    link, _ = connection()
    level = NativeLevelCalibration(link)
    level.receive(heartbeat(), 10.)
    if invalid == 'before_request':
        level.receive(statustext('[cal] calibration started: 2 level'), 10.05)
        level.receive(statustext('[cal] calibration done: level'), 10.06)
    level.request(10.1)
    if invalid != 'no_ack':
        level.receive(ack(M.MAV_CMD_PREFLIGHT_CALIBRATION,
            target=(99, 191) if invalid == 'wrong_ack_target' else (250, 191)), 10.2)
    if invalid not in ('no_start', 'before_request'):
        level.receive(statustext('[cal] calibration started: 2 '+
            ('gyro' if invalid == 'other_calibration' else 'level'),
            source=(2, 1) if invalid == 'wrong_source' else (1, 1)), 10.3)
    text = {'side_done': '[cal] down side done, rotate to a different side',
            'old_done_format': '[cal] level calibration: done',
            'other_calibration': '[cal] calibration done: gyro'}.get(invalid, '[cal] calibration done: level')
    level.receive(statustext(text), 10.4)
    assert not level.status(10.4)['confirmed']
    assert not level.status(10.4)['terminal']


@pytest.mark.parametrize('failure', ['stale_heartbeat', 'clock_reversed', 'portdead'])
def test_level_stale_transaction_cannot_confirm_from_delayed_text(failure):
    from balloon_locator.station_rtl import NativeLevelCalibration
    link, _ = connection()
    level = NativeLevelCalibration(link)
    level.receive(heartbeat(), 10.)
    level.request(10.1)
    level.receive(ack(M.MAV_CMD_PREFLIGHT_CALIBRATION), 10.2)
    level.receive(statustext('[cal] calibration started: 2 level'), 10.3)
    if failure == 'portdead':
        link.mav.portdead = True
    now = 12.1 if failure == 'stale_heartbeat' else 10.2 if failure == 'clock_reversed' else 10.4
    level.receive(statustext('[cal] calibration done: level'), now)
    assert level.status(now)['state'] == 'link_lost'
    assert not level.status(now)['confirmed']


@pytest.mark.parametrize('valid_result', [True, False])
def test_level_radio_client_requires_ordered_evidence_and_closes_owner(monkeypatch, capsys, valid_result):
    from balloon_locator import station_execution, station_preflight, station_rtl
    queue, sent, closed = [], [], []
    tick = [10.]
    def clock():
        tick[0] += .01
        return tick[0]
    def write(packet):
        message = M.MAVLink(None).parse_char(packet)
        sent.append(message)
        if message.get_type() == 'PING':
            queue.extend([wire(M.MAVLink_ping_message(message.time_usec, 0, 250, 196), (251, 196)),
                          heartbeat(), None])
        else:
            assert message.command == M.MAV_CMD_PREFLIGHT_CALIBRATION and message.param5 == 2.
            if valid_result:
                queue.extend([ack(M.MAV_CMD_PREFLIGHT_CALIBRATION, target=(250, 196)),
                    statustext('[cal] calibration started: 2 level')])
            queue.extend([statustext('[cal] calibration done: level'), None])
        return len(packet)
    port = SimpleNamespace(reset_input_buffer=lambda: queue.clear(), write=write)
    conn = SimpleNamespace(mav=M.MAVLink(port, srcSystem=250, srcComponent=196),
        target_system=1, target_component=1, portdead=False, port=port,
        recv_msg=lambda: queue.pop(0) if queue else None, close=lambda: closed.append(True))
    monkeypatch.setattr(station_preflight, 'port_readiness', lambda _: ('pass', '', {}))
    monkeypatch.setattr(station_execution, '_open_fc', lambda config: conn)
    monkeypatch.setattr(station_rtl.time, 'monotonic', clock)
    monkeypatch.setattr(station_rtl.time, 'sleep', lambda _: None)
    result = run_radio(dict(system_id=1, component_id=1), '/dev/ttyFAKE', 57600, NONCE, 'level')
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert closed == [True]
    assert len([message for message in sent if message.get_type() == 'COMMAND_LONG']) == 1
    assert result == (0 if valid_result else 2)
    assert events[-1]['confirmed'] is valid_result
    assert events[-1]['state'] == ('confirmed' if valid_result else 'timeout')
