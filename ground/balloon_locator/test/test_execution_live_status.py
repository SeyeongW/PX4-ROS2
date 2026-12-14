"""FC status shares the execution RF owner; real MAVLink, no hardware/network."""
from collections import deque
import json
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_execution as execution
from balloon_locator import station_ground as ground
from balloon_locator import station_prepare as prepare
from balloon_locator.field_fc_link import FieldFCLink, poll_fc
from test_station_live_status import packed, heartbeat, gps, home, global_position


NONCE = '0123456789abcdef'


class StatusRadio:
    def __init__(self):
        self.parser = prepare.codec(None, prepare.preflight.REMOTE_ID)
        self.pending = bytearray()
        self.frames = b''
        self.wrong_nonce = False
        self.commands = []

    def write(self, payload):
        for message in self.parser.parse_buffer(payload) or ():
            request = prepare.decode(message, remote=True, payload_type=execution.PAYLOAD_TYPE)
            self.commands.append(request)
            response = dict(n='f'*16 if self.wrong_nonce else request['n'], q=request['q'], ok=True)
            if request['o'] == 'pose':
                response.update(v=False, p=None)
            else:
                response.update(s='waiting', r=False, x=False)
            reply = bytearray()
            writer = SimpleNamespace(write=lambda data: (reply.extend(data), len(data))[1])
            prepare.send(prepare.codec(writer, prepare.preflight.REMOTE_ID), response,
                prepare.preflight.LOCAL_ID, payload_type=execution.PAYLOAD_TYPE)
            self.pending.extend(self.frames+reply)
        return len(payload)

    def read(self, size):
        result = bytes(self.pending[:size])
        del self.pending[:size]
        return result


def test_execution_raw_fc_frames_require_matching_session_then_keep_source_units_and_ages(monkeypatch):
    now = [1.]
    monkeypatch.setattr(execution.time, 'monotonic', lambda: now[0])
    radio = StatusRadio()
    radio.frames = packed(heartbeat(), gps(), home(), global_position(),
        M.MAVLink_attitude_message(1000, .1, -.2, .3, 0., 0., 0.))
    client = execution.ExecutionClient(radio, NONCE)
    client.status()
    initial = client.fc_status()
    assert initial['radio_session_confirmed'] and not initial['connected']
    assert initial['attitude'] is initial['home'] is None  # Pre-handshake frames discarded.
    now[0] = 2.
    result = ground.observe(client)
    status = result['fc_status']
    assert status['transport'] == 'telemetry' and status['ssh_state'] == 'disabled'
    assert status['connected'] and status['radio_rx_bytes'] > status['rx_bytes'] > 0
    assert status['home_relative']['altitude_m'] == 10.
    assert status['attitude']['pitch_deg'] == pytest.approx(-11.4591559)
    assert status['motors'] is None and status['tx_bytes'] == 0
    assert not result['can_start'] and not result['position_valid']
    now[0] = 4.1
    radio.frames = packed(heartbeat())  # Live link cannot make stale attitude fresh.
    result = ground.observe(client)
    assert result['fc_status']['connected']
    assert result['fc_status']['attitude']['age_sec'] == pytest.approx(2.1)
    assert not result['fc_status']['home_relative']['valid']
    json.dumps(result, allow_nan=False)
    assert {value['o'] for value in radio.commands} <= {'status', 'pose'}


def test_display_reply_time_only_renews_on_a_matched_response(monkeypatch):
    now = [10.]
    monkeypatch.setattr(execution.time, 'monotonic', lambda: now[0])
    radio = StatusRadio()
    client = execution.ExecutionClient(radio, NONCE)
    client.status()
    first = client.fc_status()
    assert first['radio_observation_id'] == 10.
    assert first['radio_session_age_sec'] == 0.
    assert first['fc_port_state'] == 'unknown'
    now[0] = 14.
    assert client.fc_status()['radio_session_confirmed']
    now[0] = 14.01
    old = client.fc_status()
    assert not old['radio_session_confirmed']
    assert old['radio_observation_id'] == first['radio_observation_id']
    assert old['radio_session_age_sec'] == pytest.approx(4.01)
    client.status()
    assert client.fc_status()['radio_session_confirmed']
    assert client.fc_status()['radio_observation_id'] == 14.01


def test_execution_bad_nonce_and_new_session_never_reuse_previous_fc_status():
    radio = StatusRadio()
    radio.frames = packed(heartbeat(), gps(), home(), global_position())
    radio.wrong_nonce = True
    client = execution.ExecutionClient(radio, NONCE, timeout=.001)
    with pytest.raises(TimeoutError):
        client.status()
    assert not client.fc_status()['radio_session_confirmed']
    assert not client.fc_status()['connected']
    radio.wrong_nonce = False
    client.status()
    client.status()
    assert client.fc_status()['connected']
    fresh = execution.ExecutionClient(radio, '0123456789abcdee', timeout=.001)
    assert fresh.fc_status()['home'] is None and not fresh.fc_status()['radio_session_confirmed']
    fresh.status()
    assert not fresh.fc_status()['connected']


def test_execution_uses_configured_fc_identity_and_ignores_other_aircraft():
    radio = StatusRadio()
    client = execution.ExecutionClient(radio, NONCE, fc_source=(2, 3))
    client.status()
    radio.frames = packed(heartbeat(), gps(), home(), global_position())
    client.status()
    assert not client.fc_status()['connected']
    radio.frames = packed(heartbeat(), gps(), home(), global_position(), system=2, component=3)
    client.status()
    assert client.fc_status()['connected'] and client.fc_status()['home_relative']['valid']


def test_execution_forwarder_gives_commands_priority_and_limits_latest_only_display_bytes():
    output = SimpleNamespace(pending=bytearray())
    output.write = lambda payload: (output.pending.extend(payload), len(payload))[1]
    telemetry = execution._ExecutionTelemetry(output,
        dict(fc=dict(system_id=1, component_id=1), radio=dict(baud=57600)))
    wire = bytearray()
    for index in range(100):
        now, stamp = index*.01, index+1
        parser = M.MAVLink(None)
        messages = parser.parse_buffer(packed(heartbeat(), gps(stamp), home(stamp=1),
            global_position(stamp), M.MAVLink_attitude_message(stamp, .1, 0., 0., 0., 0., 0.)))
        for message in messages:
            telemetry.observe(message, now)
        output.pending.extend(b'command ACK')
        telemetry.forward(now)
        assert output.pending == b'command ACK'
        output.pending.clear()
        telemetry.forward(now)
        if output.pending:
            frames = M.MAVLink(None).parse_buffer(bytes(output.pending))
            assert len(frames) == 1
            assert frames[0].get_type() not in ('ODOMETRY', 'LOCAL_POSITION_NED', 'TUNNEL')
        wire.extend(output.pending)
        output.pending.clear()
        assert len(telemetry.latest) <= 9
    assert 0 < len(wire) <= 768
    kinds = {message.get_type() for message in M.MAVLink(None).parse_buffer(bytes(wire))}
    assert {'HEARTBEAT', 'ATTITUDE', 'GPS_RAW_INT', 'HOME_POSITION', 'GLOBAL_POSITION_INT'} <= kinds
    telemetry.forward(10.)
    assert output.pending == b'' and not telemetry.latest


def test_poll_observes_existing_fc_read_without_writes_and_display_failure_is_isolated():
    messages = deque(M.MAVLink(None).parse_buffer(packed(heartbeat(), gps(), home())))
    connection = SimpleNamespace(recv_msg=lambda: messages.popleft() if messages else None,
        mav=SimpleNamespace(srcSystem=250, srcComponent=196), target_system=1, target_component=1)
    link = FieldFCLink(connection, system_id=1, component_id=1)
    seen = []
    link.message_observer = lambda message, now: seen.append((message.get_type(), now))
    assert poll_fc(link, 1.) == ''
    assert seen == [('HEARTBEAT', 1.), ('GPS_RAW_INT', 1.), ('HOME_POSITION', 1.)]
    messages.extend(M.MAVLink(None).parse_buffer(packed(heartbeat())))
    link.message_observer = lambda *args: (_ for _ in ()).throw(ValueError('display failure'))
    assert poll_fc(link, 1.1) == ''
    assert link.message_observer is None and link.message_observer_error == 'ValueError'


def test_execution_forwarder_drops_old_home_during_confirmed_fc_reboot():
    output = SimpleNamespace(pending=bytearray())
    output.write = lambda payload: (output.pending.extend(payload), len(payload))[1]
    telemetry = execution._ExecutionTelemetry(output,
        dict(fc=dict(system_id=1, component_id=1), radio=dict(baud=57600)))
    def observe(now, *messages):
        for message in M.MAVLink(None).parse_buffer(packed(*messages)):
            telemetry.observe(message, now)
    observe(1., heartbeat(), home(stamp=10000000), global_position(10000))
    observe(5., heartbeat(), home(stamp=10000000), global_position(100))
    assert telemetry.status.restart_pending and not telemetry.latest
    observe(5.1, global_position(200))
    observe(5.3, global_position(400))
    assert telemetry.status.epoch == 1
    assert set(telemetry.latest) == {'GLOBAL_POSITION_INT'}
    assert 'HOME_POSITION' not in telemetry.status.last
