"""Private PTYs and encoded fake FC traffic only; never physical serial devices."""
from collections import deque
import base64
import json
import os
import select
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_prepare as prepare
from balloon_locator import station_rehearsal as rehearsal
from balloon_locator.station_relay import Relay, devices, config_digest
from balloon_locator.station_execution import PAYLOAD_TYPE as EXECUTION
from test_field_execution import inputs


NONCE = '0123456789abcdef'


class Buffer:
    def __init__(self):
        self.data = bytearray()

    def write(self, data):
        self.data.extend(data)
        return len(data)


class Connection(Buffer):
    def __init__(self):
        super().__init__()
        self.messages = deque()
        self.mav = M.MAVLink(self, srcSystem=251, srcComponent=196)
        self.portdead = False

    def recv_msg(self):
        return self.messages.popleft() if self.messages else None


class Radio:
    def __init__(self):
        self.read_fd, self.write_fd = os.pipe()
        os.set_blocking(self.read_fd, False)
        os.set_blocking(self.write_fd, False)

    def read(self, count):
        return b''

    def fileno(self):
        return self.write_fd

    def drain(self):
        try:
            return os.read(self.read_fd, 65536)
        except BlockingIOError:
            return b''

    def close(self):
        os.close(self.read_fd)
        os.close(self.write_fd)


def wire(message, system=250, component=196):
    return bytes(message.pack(M.MAVLink(None, srcSystem=system, srcComponent=component)))


def decoded(message, system=1, component=1):
    return M.MAVLink(None).parse_buffer(wire(message, system, component))[0]


def heartbeat(armed=False):
    return M.MAVLink_heartbeat_message(M.MAV_TYPE_QUADROTOR, M.MAV_AUTOPILOT_PX4,
        M.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0, 3 << 16, M.MAV_STATE_STANDBY, 3)


def ping(nonce=123):
    return M.MAVLink_ping_message(nonce, 0, 251, 196)


def command(command=M.MAV_CMD_NAV_RETURN_TO_LAUNCH, target=1):
    return M.MAVLink_command_long_message(target, 1, command, 0, 0., 0., 0., 0., 0., 0., 0.)


@pytest.fixture
def rig():
    radio = Radio()
    connection = Connection()
    now = [10.]
    relay = Relay(connection, radio, dict(system_id=1, component_id=1, radio_baud=57600),
                  clock=lambda: now[0])
    yield relay, connection, radio, now
    radio.close()


def exchange(relay, radio, packet, payload_type=prepare.PAYLOAD_TYPE):
    output = Buffer()
    prepare.send(prepare.codec(output, 250), packet, 251, payload_type=payload_type)
    relay.receive_radio(output.data, relay.clock())
    relay.output.flush()
    messages = M.MAVLink(None).parse_buffer(radio.drain()) or []
    return [prepare.decode(m, payload_type=payload_type) for m in messages
            if m.get_type() == 'TUNNEL'][-1]


def display_ready(relay, now, *, nonce=123):
    message = heartbeat()
    message.type = M.MAV_TYPE_VTOL_DUOROTOR  # Observed FC type 19 is not an MC gate.
    relay.observe(decoded(message), now)
    relay.receive_radio(wire(ping(nonce)), now)


def fc_commands(connection):
    return M.MAVLink(None).parse_buffer(bytes(connection.data)) or []


def test_display_requests_only_missing_observations_with_boot_budget(rig, capsys):
    relay, connection, radio, now = rig
    for index in range(10):
        now[0] = 10.+10.*index
        display_ready(relay, now[0], nonce=123+index)
        relay.tick()
        radio.drain()
        relay.tick()  # Never a second request in this tick/time slot.
        radio.drain()
    messages = fc_commands(connection)
    assert [message.param1 for message in messages] == [24., 242., 24., 242., 24., 242.]
    for message in messages:
        assert message.get_type() == 'COMMAND_LONG'
        assert (message.get_srcSystem(), message.get_srcComponent()) == (251, 196)
        assert (message.target_system, message.target_component) == (1, 1)
        assert message.command == M.MAV_CMD_REQUEST_MESSAGE and message.confirmation == 0
        assert all(getattr(message, 'param'+str(i)) == 0. for i in range(2, 8))
    assert relay.display_request_count == 6 and relay.fc_tx == 0
    assert 'GPS_RAW_INT' not in relay.status.last and 'HOME_POSITION' not in relay.status.last
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events) == 6 and events[-1]['fc_request_attempts'] == 6
    assert all(event['state'] == 'attempted' for event in events)


def test_display_request_interval_applies_across_nonce_changes(rig):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    relay.tick()
    for elapsed in (.1, 2., 4., 9.999, 10.):
        now[0] = 10.+elapsed
        display_ready(relay, now[0], nonce=124+int(elapsed*1000))
        relay.tick()
        radio.drain()
        assert relay.display_request_count == (2 if elapsed == 10. else 1)


@pytest.mark.parametrize('guard', ['no_heartbeat', 'wrong_FC', 'non_PX4', 'GCS',
    'stale_heartbeat', 'no_ping', 'wrong_ping_source', 'stale_ping', 'clock_reversed',
    'upload', 'execution', 'RTL', 'dead_port', 'RF_failed', 'restart'])
def test_display_requires_live_selected_FC_nonce_and_idle_owner(rig, guard):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    if guard in ('no_heartbeat', 'wrong_FC'):
        relay.fc_latest.clear()
        if guard == 'wrong_FC':
            relay.observe(decoded(heartbeat(), system=2), now[0])
    elif guard in ('non_PX4', 'GCS'):
        message = heartbeat()
        if guard == 'non_PX4':
            message.autopilot = M.MAV_AUTOPILOT_ARDUPILOTMEGA
        else:
            message.type = M.MAV_TYPE_GCS
        relay.observe(decoded(message), now[0])
    elif guard == 'stale_heartbeat':
        now[0] += 2.1
        relay.receive_radio(wire(ping()), now[0])
    elif guard in ('no_ping', 'wrong_ping_source'):
        relay.ping_nonce = None
        if guard == 'wrong_ping_source':
            relay.receive_radio(wire(ping(), system=249), now[0])
    elif guard == 'stale_ping':
        now[0] += 4.1
        relay.observe(decoded(heartbeat()), now[0])
    elif guard == 'clock_reversed':
        now[0] -= .1
    elif guard == 'upload':
        relay.owner = (prepare.PAYLOAD_TYPE, NONCE)
    elif guard == 'execution':
        relay.session = object()
    elif guard == 'RTL':
        relay.rtl = SimpleNamespace(active=True)
    elif guard == 'dead_port':
        connection.portdead = True
    elif guard == 'RF_failed':
        relay.radio_failed = True
    elif guard == 'restart':
        relay.status._restart_candidate = object()
    relay._request_display(now[0])
    assert not connection.data and relay.display_request_count == 0


def test_px4_gps_loss_survives_relay_and_laptop_decoder_without_replay(rig):
    from balloon_locator.station_live_status import FCStatus
    relay, connection, radio, now = rig
    laptop = FCStatus(1, 1)
    for stamp, fix, expected in ((1000000, 3, 3), (0, 0, 0),
                                  (0, 0, 0), (999999, 3, 0), (2000000, 3, 3)):
        display_ready(relay, now[0])
        message = M.MAVLink_gps_raw_int_message(stamp, fix, 370000000, 1270000000, 50000,
            125 if fix else 65535, 170 if fix else 65535, 0, 65535, 12 if fix else 255)
        relay.observe(decoded(message), now[0])
        relay.output.flush()
        for _ in range(3):relay._forward_display(now[0])
        laptop.feed(radio.drain(), now[0])
        packet = laptop.snapshot(now[0], None)
        assert packet['gps']['fix_type'] == expected
        assert packet['gps']['valid'] is (expected == 3)
        now[0] += 1.1
    assert not connection.data  # No command or stream request sent to the FC.


def test_display_observation_presence_never_fabricates_or_upgrades_no_fix(rig):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    gps = decoded(M.MAVLink_gps_raw_int_message(123456, 0, 0, 0, 0,
        65535, 65535, 65535, 65535, 255))
    relay.observe(gps, now[0])
    relay.tick()
    assert [message.param1 for message in fc_commands(connection)] == [242.]
    assert relay.status.last['GPS_RAW_INT'].fix_type == 0
    home = decoded(M.MAVLink_home_position_message(370000000, 1270000000, 100000,
        0., 0., 0., [1., 0., 0., 0.], 0., 0., 0., time_usec=123456))
    relay.observe(home, now[0])
    now[0] += 60.
    display_ready(relay, now[0], nonce=456)
    relay.tick()
    assert len(fc_commands(connection)) == 1
    assert relay.status.received['GPS_RAW_INT'] == 10.
    assert relay.status.received['HOME_POSITION'] == 10.


@pytest.mark.parametrize('result', [M.MAV_RESULT_ACCEPTED, M.MAV_RESULT_DENIED])
def test_display_ACK_without_data_does_not_create_observations(rig, result):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    relay.tick()
    ack = decoded(M.MAVLink_command_ack_message(M.MAV_CMD_REQUEST_MESSAGE, result,
        target_system=251, target_component=196))
    relay.observe(ack, now[0]+.1)
    assert not relay.display_disabled
    assert 'GPS_RAW_INT' not in relay.status.last
    now[0] += 10.
    display_ready(relay, now[0])
    relay.tick()
    assert [message.param1 for message in fc_commands(connection)] == [24., 242.]


@pytest.mark.parametrize('mismatch', ['source', 'target', 'component', 'late', 'command'])
def test_display_rejects_unrelated_ACK(rig, mismatch):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    relay.tick()
    ack = M.MAVLink_command_ack_message(M.MAV_CMD_REQUEST_MESSAGE, M.MAV_RESULT_UNSUPPORTED,
        target_system=251, target_component=196)
    if mismatch == 'target':
        ack.target_system = 250
    elif mismatch == 'component':
        ack.target_component = 195
    elif mismatch == 'command':
        ack.command = M.MAV_CMD_SET_MESSAGE_INTERVAL
    relay.observe(decoded(ack, system=2 if mismatch == 'source' else 1),
                  now[0]+(2.1 if mismatch == 'late' else .1))
    assert not relay.display_disabled


def test_unsupported_display_request_stops_until_confirmed_FC_reboot(rig):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    attitude = lambda stamp: decoded(M.MAVLink_attitude_message(stamp, .1, .2, .3, 0., 0., 0.))
    relay.observe(attitude(100000), now[0])
    relay.tick()
    ack = decoded(M.MAVLink_command_ack_message(M.MAV_CMD_REQUEST_MESSAGE, M.MAV_RESULT_UNSUPPORTED,
        target_system=251, target_component=196))
    relay.observe(ack, now[0]+.1)
    now[0] += 10.
    display_ready(relay, now[0], nonce=456)
    relay.tick()
    assert relay.display_disabled and relay.display_request_count == 1
    relay.observe(attitude(100), now[0])
    assert relay.status.restart_pending
    for stamp in (200, 400):
        now[0] += .11
        relay.observe(attitude(stamp), now[0])
    assert relay.status.epoch == 1 and not relay.display_disabled
    display_ready(relay, now[0], nonce=789)
    relay.tick()
    assert relay.display_request_count == 2
    assert relay.display_attempts == dict(GPS_RAW_INT=1, HOME_POSITION=0)


@pytest.mark.parametrize('failure', ['exception', 'portdead'])
def test_optional_display_write_error_stops_only_display_requests(rig, monkeypatch, failure):
    relay, connection, radio, now = rig
    def failed(*_args):
        if failure == 'exception':
            raise OSError('fake')
        connection.portdead = True
        return -1
    monkeypatch.setattr(connection, 'write', failed)
    display_ready(relay, now[0])
    assert relay.tick()
    assert relay.display_disabled and relay.display_request_count == 1
    assert relay.session is None and not relay.radio_failed
    now[0] += 20.
    display_ready(relay, now[0])
    relay.tick()
    assert relay.display_request_count == 1 and not connection.data


def test_ping_source_target_and_no_unsolicited_FC_commands(rig):
    relay, connection, radio, now = rig
    relay.receive_radio(wire(ping()), now[0])
    relay.output.flush()
    reply, = M.MAVLink(None).parse_buffer(radio.drain())
    assert prepare.preflight.ping_matches(reply, 123, 0)
    relay.receive_radio(wire(ping(), 249), now[0])
    assert not relay.output.pending
    relay.tick()
    assert connection.data == b''


def test_RTL_requires_fresh_identity_and_nonce_preserves_wire_and_ACK(rig):
    relay, connection, radio, now = rig
    payload = wire(command())
    relay.receive_radio(payload, now[0])
    assert not connection.data
    relay.observe(decoded(heartbeat()), now[0])
    relay.receive_radio(wire(ping()), now[0])
    relay.output.pending.clear()
    relay.receive_radio(wire(command(M.MAV_CMD_COMPONENT_ARM_DISARM)), now[0])
    relay.receive_radio(wire(command(target=2)), now[0])
    assert not connection.data
    relay.receive_radio(payload, now[0])
    relay.receive_radio(payload, now[0]+.1)
    assert bytes(connection.data) == payload
    now[0] += .1
    ack = decoded(M.MAVLink_command_ack_message(M.MAV_CMD_NAV_RETURN_TO_LAUNCH,
        M.MAV_RESULT_ACCEPTED, target_system=250, target_component=196))
    relay.observe(ack, now[0])
    relay.output.flush()
    assert radio.drain() == bytes(ack.get_msgbuf())
    assert relay.rtl.status(now[0])['accepted']


def test_stale_heartbeat_blocks_RTL(rig):
    relay, connection, radio, now = rig
    relay.observe(decoded(heartbeat()), now[0]-2.1)
    relay.receive_radio(wire(ping()), now[0])
    relay.receive_radio(wire(command()), now[0])
    assert not connection.data


def level_command():
    return M.MAVLink_command_long_message(1, 1, M.MAV_CMD_PREFLIGHT_CALIBRATION,
        0, 0., 0., 0., 0., 2., 0., 0.)


def level_ack(result=M.MAV_RESULT_ACCEPTED):
    return decoded(M.MAVLink_command_ack_message(M.MAV_CMD_PREFLIGHT_CALIBRATION,
        result, target_system=250, target_component=196))


def cal_text(text):
    return decoded(M.MAVLink_statustext_message(M.MAV_SEVERITY_INFO, text.encode()))


def test_level_exact_request_and_transaction_evidence_roundtrip(rig):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    relay.output.pending.clear()
    payload = wire(level_command())
    relay.receive_radio(payload, now[0])
    relay.receive_radio(payload, now[0]+.01)
    assert bytes(connection.data) == payload
    ignored = [cal_text('[cal] calibration done: level'),
        cal_text('[cal] calibration started: 2 level'),
        decoded(M.MAVLink_command_ack_message(M.MAV_CMD_PREFLIGHT_CALIBRATION,
            M.MAV_RESULT_ACCEPTED, target_system=99, target_component=196))]
    for message in ignored:
        relay.observe(message, now[0]+.1)
    assert not relay.output.pending
    accepted = [level_ack(), cal_text('[cal] calibration started: 2 level'),
        cal_text('[cal] progress <40>'), cal_text('[cal] calibration done: level')]
    for message in accepted:
        now[0] += .2
        relay.observe(message, now[0])
        relay.observe(message, now[0]+.01)  # Duplicates do not flood RF.
    relay.output.flush()
    assert radio.drain() == b''.join(bytes(message.get_msgbuf()) for message in accepted)
    assert relay.level.status(now[0]+.01)['confirmed']
    relay.receive_radio(payload, now[0]+.02)
    assert bytes(connection.data) == payload


@pytest.mark.parametrize('guard', ['no_ping', 'stale_ping', 'future_ping', 'no_heartbeat',
    'stale_heartbeat', 'armed', 'wrong_fc', 'wrong_sender', 'wrong_target', 'wrong_component',
    'confirmation', 'gyro_param', 'accel_param', 'nan_param', 'upload', 'execution', 'RTL',
    'restart', 'dead_port', 'RF_failed'])
def test_level_relay_is_exact_idle_disarmed_nonce_gated(rig, guard):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    request = level_command()
    if guard == 'no_ping': relay.ping_nonce = None
    elif guard == 'stale_ping': relay.last_ping -= 4.1
    elif guard == 'future_ping': relay.last_ping += 1.
    elif guard == 'no_heartbeat': relay.fc_latest.clear()
    elif guard == 'stale_heartbeat': now[0] += 2.1
    elif guard == 'armed': relay.observe(decoded(heartbeat(armed=True)), now[0])
    elif guard == 'wrong_fc':
        relay.fc_latest.clear()
        relay.observe(decoded(heartbeat(), system=2), now[0])
    elif guard == 'wrong_target': request.target_system = 2
    elif guard == 'wrong_component': request.target_component = 2
    elif guard == 'confirmation': request.confirmation = 1
    elif guard == 'gyro_param': request.param1 = 1.
    elif guard == 'accel_param': request.param5 = 1.
    elif guard == 'nan_param': request.param7 = float('nan')
    elif guard == 'upload': relay.owner = (prepare.PAYLOAD_TYPE, NONCE)
    elif guard == 'execution': relay.session = object()
    elif guard == 'RTL': relay.rtl = SimpleNamespace(active=True)
    elif guard == 'restart': relay.status._restart_candidate = {}
    elif guard == 'dead_port': connection.portdead = True
    elif guard == 'RF_failed': relay.radio_failed = True
    relay.receive_radio(wire(request, system=249 if guard == 'wrong_sender' else 250), now[0])
    assert not connection.data and relay.level is None


@pytest.mark.parametrize('payload_type', [prepare.PAYLOAD_TYPE, rehearsal.PAYLOAD_TYPE, EXECUTION])
def test_level_blocks_new_session_and_optional_display_requests(rig, payload_type):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    relay.receive_radio(wire(level_command()), now[0])
    reply = exchange(relay, radio, dict(n=NONCE, q=0, o='begin'), payload_type)
    assert reply['ok'] is False and reply['e'] == 'busy'
    relay._request_display(now[0])
    assert len(fc_commands(connection)) == 1
    assert relay.owner is relay.session is None


@pytest.mark.parametrize('failure', ['restart', 'nonce_changed', 'RTL', 'stale_heartbeat'])
def test_level_invalidated_transaction_does_not_forward_late_completion(rig, failure):
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    relay.receive_radio(wire(level_command()), now[0])
    relay.observe(level_ack(), now[0]+.1)
    relay.observe(cal_text('[cal] calibration started: 2 level'), now[0]+.2)
    relay.output.pending.clear()
    now[0] += .3
    if failure == 'restart':
        relay.status._restart_candidate = {}
        relay.observe(decoded(heartbeat()), now[0])
    elif failure == 'nonce_changed':
        relay.receive_radio(wire(ping(456)), now[0])
        relay.output.pending.clear()
    elif failure == 'RTL':
        relay.receive_radio(wire(command()), now[0])
        assert [m.command for m in fc_commands(connection)] == [M.MAV_CMD_PREFLIGHT_CALIBRATION,
            M.MAV_CMD_NAV_RETURN_TO_LAUNCH]
    else:
        now[0] += 3.
    relay.observe(cal_text('[cal] calibration done: level'), now[0]+.1)
    assert relay.level.status(now[0]+.1)['state'] == 'link_lost'
    assert not relay.output.pending


@pytest.mark.parametrize('failure', ['nonce_changed', 'stale_heartbeat', 'partial_write'])
def test_unconfirmed_level_keeps_busy_until_existing_transaction_deadline(rig, failure):
    from balloon_locator.station_rtl import LEVEL_TIMEOUT_SEC
    relay, connection, radio, now = rig
    display_ready(relay, now[0])
    if failure == 'partial_write':
        connection.write = lambda payload: 1  # It is unknown how much reached the FC.
    relay.receive_radio(wire(level_command()), now[0])
    first = relay.level
    if failure == 'stale_heartbeat':
        now[0] += 2.1
        assert first.status(now[0])['terminal']
    relay.receive_radio(wire(ping(456)), now[0])
    relay.observe(decoded(heartbeat()), now[0])
    relay.receive_radio(wire(level_command()), now[0])
    assert relay.level is first
    request = dict(n=NONCE, q=0, o='begin', b=100, h='0'*64)
    assert exchange(relay, radio, request)['e'] == 'busy'
    now[0] = first.started+LEVEL_TIMEOUT_SEC+.1
    assert exchange(relay, radio, request)['ok']


def test_raw_RTL_handover_stops_existing_execution_owner_and_does_not_land(rig, inputs):
    from test_field_session import SessionHarness
    relay, connection, radio, now = rig
    harness = SessionHarness(inputs)
    harness.ready()
    relay.connection, relay.link, relay.session = harness.peer.port, harness.peer.link, harness.session
    now[0] = harness.now
    relay.observe(decoded(heartbeat()), now[0])
    relay.receive_radio(wire(ping()), now[0])
    relay.receive_radio(wire(command()), now[0])
    emitted = list(harness.peer.port.outgoing)
    assert len(emitted) == 1 and emitted[0].command == M.MAV_CMD_NAV_RETURN_TO_LAUNCH
    assert (emitted[0].get_srcSystem(), emitted[0].get_srcComponent()) == (250, 196)
    assert relay.link.native_rtl is relay.rtl
    assert relay.link._pending is relay.link._origin_query is None
    harness.peer.port.outgoing.clear()
    harness.session.shutdown('radio_disconnected')
    harness.now += 9.
    harness.session.tick()
    assert harness.session.status()['phase'] == 'rtl_timeout'
    assert not harness.peer.port.outgoing  # No delayed LAND, ARM, mode or old path.


def test_static_HOME_is_repeated_for_new_query_without_changing_source_time(rig):
    relay, connection, radio, now = rig
    home = decoded(M.MAVLink_home_position_message(370000000, 1270000000, 100000,
        0., 0., 0., [1., 0., 0., 0.], 0., 0., 0., time_usec=123456))
    relay.observe(home, now[0])
    relay.latest.clear()
    now[0] += 20.
    relay.observe(decoded(heartbeat()), now[0])
    relay.receive_radio(wire(ping()), now[0])
    assert relay.latest['HOME_POSITION'][0].time_usec == 123456
    assert relay.status.received['HOME_POSITION'] == 10.


def test_FC_restart_drops_queued_HOME_and_execution_cache_until_new_observations(rig):
    relay, connection, radio, now = rig
    home = decoded(M.MAVLink_home_position_message(370000000, 1270000000, 100000,
        0., 0., 0., [1., 0., 0., 0.], 0., 0., 0., time_usec=123456))
    attitude = lambda stamp: decoded(M.MAVLink_attitude_message(stamp, .1, .2, .3, 0., 0., 0.))
    relay.observe(decoded(heartbeat()), now[0])
    relay.observe(home, now[0])
    relay.observe(attitude(100000), now[0])
    relay.observe(decoded(M.MAVLink_extended_sys_state_message(0, M.MAV_LANDED_STATE_ON_GROUND)), now[0])
    assert 'EXTENDED_SYS_STATE' in relay.fc_latest
    now[0] += 3.
    relay.observe(decoded(heartbeat()), now[0])
    relay.observe(attitude(100), now[0])
    assert relay.status.restart_pending
    assert set(relay.latest) <= {'HEARTBEAT'}
    assert set(relay.fc_latest) <= {'HEARTBEAT'}
    relay.receive_radio(wire(ping()), now[0])
    assert 'HOME_POSITION' not in relay.latest
    now[0] += .11
    relay.observe(attitude(200), now[0])
    now[0] += .11
    relay.observe(attitude(400), now[0])
    assert relay.status.epoch == 1 and not relay.status.restart_pending
    assert not relay.fc_latest and not relay._heartbeat(now[0])
    assert 'HOME_POSITION' not in relay.status.last
    assert 'HOME_POSITION' not in relay.latest
    relay.observe(decoded(heartbeat()), now[0])
    relay.receive_radio(wire(ping(124)), now[0])
    assert 'HOME_POSITION' not in relay.latest
    relay.observe(home, now[0])
    assert 'HOME_POSITION' in relay.latest
    assert not connection.data


def test_path_receipt_session_cannot_be_stolen_or_replayed(rig):
    relay, connection, radio, now = rig
    request = dict(n=NONCE, q=0, o='begin', b=100, h='0'*64)
    assert exchange(relay, radio, request)['ok']
    other = dict(request, n='1123456789abcdef')
    assert exchange(relay, radio, other)['e'] == 'busy'
    assert exchange(relay, radio, request)['ok']
    now[0] += 4.1
    assert exchange(relay, radio, request)['e'] == 'session_expired'
    assert exchange(relay, radio, other)['ok']
    assert not connection.data


@pytest.mark.parametrize('delayed', ['begin', 'part'])
def test_prepare_expiry_clears_memory_before_releasing_owner(rig, monkeypatch, delayed):
    relay, connection, radio, now = rig
    handle = prepare.Receiver.handle

    def delayed_handle(receiver, request):
        if request['o'] == delayed:
            now[0] += .020  # Tick started before the receiver accepted the packet.
        return handle(receiver, request)

    monkeypatch.setattr(prepare.Receiver, 'handle', delayed_handle)
    request = dict(n=NONCE, q=0, o='begin', b=1, h='0'*64)
    assert exchange(relay, radio, request)['ok']
    if delayed == 'part':
        assert exchange(relay, radio, dict(n=NONCE, q=1, o='part', d='YQ=='))['ok']
    receiver = relay.receiver
    now[0] = receiver.last_request + prepare.LEASE_SECONDS - .010
    relay.tick()
    assert relay.receiver is receiver and receiver.cache
    now[0] += .020
    relay.tick()
    assert receiver.release_reason == 'link_lost'
    assert not receiver.data and not receiver.cache and receiver.expected_hash is None
    assert relay.owner is relay.receiver is None
    assert exchange(relay, radio, request)['e'] == 'session_expired'
    assert not connection.data


def test_unconfigured_execution_refuses_without_FC_write(rig):
    relay, connection, radio, now = rig
    packet = dict(n=NONCE, q=-3, o='hello', c='0'*64)
    assert exchange(relay, radio, packet, EXECUTION)['e'] == 'execution_disabled'
    assert not connection.data


def test_exact_curve_upload_commit_keep_cancel_is_receipt_only(rig, inputs):
    relay, connection, radio, now = rig
    envelope = prepare.normalize(inputs[0])
    data = prepare.compact(envelope).encode()
    hash_value = prepare.digest(envelope)
    seq = 0
    def request(operation, **fields):
        nonlocal seq
        result = exchange(relay, radio, dict(n=NONCE, q=seq, o=operation, **fields))
        seq += 1
        return result
    assert request('begin', b=len(data), h=hash_value)['ok']
    for offset in range(0, len(data), prepare.CHUNK_BYTES):
        assert request('part', d=base64.b64encode(data[offset:offset+prepare.CHUNK_BYTES]).decode())['ok']
    committed = request('commit')
    assert committed['ok'] and committed['h'] == hash_value
    assert request('keep', h=hash_value)['ok']
    assert relay.receiver.envelope == envelope
    assert exchange(relay, radio, dict(n=NONCE, q=999, o='cancel'))['ok']
    assert relay.receiver.envelope is None
    assert not connection.data and relay.session is None


def test_complete_synthetic_rehearsal_first_pose_and_start_never_reach_FC(rig):
    relay, connection, radio, now = rig
    points = [[float(index), *rehearsal.HOME] for index in range(rehearsal.POINTS)]
    hash_value = rehearsal.digest(points)
    seq = 0
    def request(operation, **fields):
        nonlocal seq
        result = exchange(relay, radio, dict(n=NONCE, q=seq, o=operation, **fields), rehearsal.PAYLOAD_TYPE)
        seq += 1
        return result
    assert request('pose', f=rehearsal.FRAME, s=rehearsal.SOURCE)['p'] == rehearsal.HOME
    assert request('begin', c=32, h=hash_value)['ok']
    for index, point in enumerate(points):
        assert request('point', i=index, p=point)['i'] == index
    assert request('commit')['h'] == hash_value
    assert request('ready', h=hash_value)['s'] == 'test_ready'
    assert request('start', h=hash_value)['s'] == 'test_started'
    for index in (0, 15, 31):
        assert request('sample', i=index)['p'] == points[index]
    assert request('hold')['s'] == 'test_hold'
    assert request('finish')['ok']
    assert not connection.data and relay.session is None


def test_execution_hello_requires_matching_config_and_disarmed_FC(rig, inputs):
    relay, connection, radio, now = rig
    envelope, reference, limits = inputs
    reference = dict(reference)
    reference.pop('fc_epoch')
    config = dict(schema_version=1, field_profile_revision=envelope['field_profile_revision'],
        reference=reference, limits=limits,
        fc=dict(device='/dev/ttyACM0', baud=115200, system_id=1, component_id=1,
                sender_system=251, sender_component=196),
        radio=dict(device='/dev/ttyUSB0', baud=57600))
    relay.config, relay.config_hash = config, config_digest(config)
    packet = dict(n=NONCE, q=-3, o='hello', c=relay.config_hash)
    assert exchange(relay, radio, packet, EXECUTION)['e'] == 'fresh_disarmed_FC_required'
    relay.observe(decoded(heartbeat(armed=True)), now[0])
    assert exchange(relay, radio, packet, EXECUTION)['e'] == 'fresh_disarmed_FC_required'
    relay.observe(decoded(heartbeat()), now[0])
    assert exchange(relay, radio, dict(packet, c='0'*64), EXECUTION)['e'] == 'execution_config_mismatch'
    assert exchange(relay, radio, packet, EXECUTION) == dict(n=NONCE, q=-3, ok=True, c=relay.config_hash)
    assert relay.session is None and not connection.data


def test_same_device_alias_refused(tmp_path):
    alias = tmp_path/'tty'
    alias.symlink_to('/dev/ttyUSB0')
    # Both permitted /dev forms resolve to the same physical path.
    with pytest.raises(ValueError, match='separate_FC'):
        devices('/dev/ttyUSB0', '/dev/ttyUSB0')


def test_display_budget_and_latest_only_are_bounded(rig):
    relay, connection, radio, now = rig
    total = 0
    for index in range(100):
        now[0] = 10.+index*.005
        message = decoded(M.MAVLink_attitude_message(index+1, .1, .2, .3, 0., 0., 0.))
        relay.observe(message, now[0])
        relay.tick()
        total += len(radio.drain())
        assert len(relay.latest) <= 1
    assert 0 < total <= 2048
    assert not connection.data


@pytest.mark.parametrize('action', ['rtl', 'level'])
def test_cli_two_real_PTY_ports_ping_HOME_RTL_ACK_and_exclusive_lock(action):
    import serial
    import tty
    fc_master, fc_slave = os.openpty()
    rf_master, rf_slave = os.openpty()
    process = None
    try:
        tty.setraw(fc_slave)
        tty.setraw(rf_slave)
        os.set_blocking(fc_master, False)
        os.set_blocking(rf_master, False)
        process = subprocess.Popen([sys.executable, '-m', 'balloon_locator.station_relay',
            '--fc-device', os.ttyname(fc_slave), '--radio-device', os.ttyname(rf_slave)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert select.select([process.stdout], [], [], 8.)[0]
        ready = json.loads(process.stdout.readline())
        assert ready['state'] == 'ready' and not ready['execution_enabled']
        with pytest.raises(serial.SerialException):
            prepare.preflight.open_radio(os.ttyname(rf_slave), 57600)
        os.write(fc_master, wire(heartbeat(), 1, 1))
        home = M.MAVLink_home_position_message(370000000, 1270000000, 100000,
            0., 0., 0., [1., 0., 0., 0.], 0., 0., 0., time_usec=123456)
        os.write(fc_master, wire(home, 1, 1))
        os.write(rf_master, wire(ping()))
        parser = M.MAVLink(None)
        received = []
        deadline = time.monotonic()+2.
        while time.monotonic() < deadline and not {'PING', 'HOME_POSITION', 'HEARTBEAT'} <= {m.get_type() for m in received}:
            if select.select([rf_master], [], [], .1)[0]:
                received.extend(parser.parse_buffer(os.read(rf_master, 4096)) or [])
        assert {'PING', 'HOME_POSITION', 'HEARTBEAT'} <= {m.get_type() for m in received}
        assert select.select([fc_master], [], [], 2.)[0]
        request, = M.MAVLink(None).parse_buffer(os.read(fc_master, 4096))
        assert request.get_type() == 'COMMAND_LONG'
        assert request.command == M.MAV_CMD_REQUEST_MESSAGE and request.param1 == 24.
        assert all(getattr(request, 'param'+str(i)) == 0. for i in range(2, 8))
        assert ready['display_read_requests'] and ready['fc_request_attempts'] == 0
        original = wire(command() if action == 'rtl' else level_command())
        os.write(rf_master, original)
        assert select.select([fc_master], [], [], 2.)[0]
        assert os.read(fc_master, 4096) == original
        command_id = M.MAV_CMD_NAV_RETURN_TO_LAUNCH if action == 'rtl' else M.MAV_CMD_PREFLIGHT_CALIBRATION
        ack = wire(M.MAVLink_command_ack_message(command_id,
            M.MAV_RESULT_ACCEPTED, target_system=250, target_component=196), 1, 1)
        os.write(fc_master, ack)
        deadline = time.monotonic()+2.
        received = []
        while time.monotonic() < deadline and not any(m.get_type() == 'COMMAND_ACK' for m in received):
            if select.select([rf_master], [], [], .1)[0]:
                received.extend(parser.parse_buffer(os.read(rf_master, 4096)) or [])
        assert any(m.get_type() == 'COMMAND_ACK' and m.target_system == 250 for m in received)
        if action == 'level':
            texts = [cal_text('[cal] calibration started: 2 level'),
                     cal_text('[cal] calibration done: level')]
            os.write(fc_master, b''.join(bytes(message.get_msgbuf()) for message in texts))
            received = []
            deadline = time.monotonic()+2.
            while time.monotonic() < deadline and len(received) < 2:
                if select.select([rf_master], [], [], .1)[0]:
                    received.extend(message for message in
                        (parser.parse_buffer(os.read(rf_master, 4096)) or [])
                        if message.get_type() == 'STATUSTEXT')
            assert [message.text for message in received] == [message.text for message in texts]
        process.terminate()
        process.communicate(timeout=3.)
        assert process.returncode == 0
        with prepare.preflight.open_radio(os.ttyname(rf_slave), 57600):
            pass
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.communicate()
        for fd in (fc_master, fc_slave, rf_master, rf_slave):
            os.close(fd)


def test_relay_retries_missing_or_lost_ports_until_they_work(monkeypatch, capsys):
    from balloon_locator import station_relay
    outcomes = [OSError('could not open port /dev/ttyACM0'), ValueError('PX4_USB_not_found'), 2, 0]
    calls, sleeps = [], []

    def serve(settings, execution_config=None):
        calls.append(settings)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(station_relay, 'serve', serve)
    monkeypatch.setattr(station_relay.time, 'sleep', sleeps.append)
    assert station_relay.main(['--fc-device', '/dev/ttyACM0', '--radio-device', '/dev/ttyUSB0',
                               '--retry-sec', '3']) == 0
    assert len(calls) == 4 and sleeps == [3., 3., 3.]
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith('{')]
    assert [event['state'] for event in events] == ['retrying']*3
    assert events[2]['detail'] == 'radio_link_lost' and not any(event['flight_ready'] for event in events)


@pytest.mark.parametrize('error', ['separate_FC_and_radio_ports_required', 'invalid_execution_config_schema',
                                   'relay_execution_ports_or_identity_mismatch'])
def test_relay_retry_stops_on_errors_that_cannot_fix_themselves(monkeypatch, error):
    from balloon_locator import station_relay
    calls = []

    def serve(settings, execution_config=None):
        calls.append(1)
        raise ValueError(error)
    monkeypatch.setattr(station_relay, 'serve', serve)
    monkeypatch.setattr(station_relay.time, 'sleep', lambda _s: pytest.fail('must not retry'))
    assert station_relay.main(['--radio-device', '/dev/ttyUSB0', '--retry-sec', '3']) == 2
    assert calls == [1]


def test_relay_without_retry_exits_on_first_port_failure(monkeypatch):
    from balloon_locator import station_relay
    monkeypatch.setattr(station_relay, 'serve', lambda settings, execution_config=None: 2)
    monkeypatch.setattr(station_relay.time, 'sleep', lambda _s: pytest.fail('must not retry'))
    assert station_relay.main(['--radio-device', '/dev/ttyUSB0']) == 2
