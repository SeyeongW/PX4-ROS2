"""Execution RF isolation and real CLI over private PTYs; no physical IO."""
from collections import deque
from copy import deepcopy
import json
import os
import select
import signal
import subprocess
import sys
import termios
import threading
import time
import tty

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_prepare as prepare
from test_field_execution import inputs


EXECUTION_PAYLOAD = 32770
NONCE = '0123456789abcdef'


class Loopback:
    def __init__(self, payload_type, reject_first=False):
        self.payload_type = payload_type
        self.reject_first = reject_first
        self.sequences = []
        self.replies = deque()
        self.receiver = prepare.codec(None, prepare.preflight.REMOTE_ID)

    def write(self, data):
        for message in self.receiver.parse_buffer(data) or ():
            # Receipt-only and execution services must never share requests.
            assert prepare.decode(message, remote=True) is None
            packet = prepare.decode(message, remote=True, payload_type=self.payload_type)
            self.sequences.append(packet['q'])
            reply = dict(n=packet['n'], q=packet['q'], ok=True, s='prepared')
            if self.reject_first and packet['q'] == 0:
                reply = dict(n=packet['n'], q=packet['q'], ok=False, e='not_prepared')
            buffer = Buffer()
            prepare.send(prepare.codec(buffer, prepare.preflight.REMOTE_ID), reply,
                         prepare.preflight.LOCAL_ID, payload_type=self.payload_type)
            self.replies.append(buffer.data)
        return len(data)

    def read(self, count):
        return self.replies.popleft() if self.replies else b''


class Buffer:
    def __init__(self):
        self.data = b''

    def write(self, value):
        self.data += value
        return len(value)


def test_execution_requests_and_replies_use_separate_tunnel_type():
    port = Loopback(EXECUTION_PAYLOAD)
    client = prepare.Client(port, NONCE, timeout=.01, payload_type=EXECUTION_PAYLOAD)
    assert client.request('status') == dict(n=NONCE, q=0, ok=True, s='prepared')
    assert client.sequence == 1 and client.retries == 0


def test_execution_decoder_rejects_receipt_only_packet():
    buffer = Buffer()
    packet = dict(n=NONCE, q=0, o='begin', b=100, h='0'*64)
    prepare.send(prepare.codec(buffer, prepare.preflight.LOCAL_ID), packet,
                 prepare.preflight.REMOTE_ID)
    message, = prepare.codec(None, prepare.preflight.REMOTE_ID).parse_buffer(buffer.data)
    assert prepare.decode(message, remote=True) == packet
    assert prepare.decode(message, remote=True, payload_type=EXECUTION_PAYLOAD) is None


def test_matching_negative_ack_consumes_sequence_but_timeout_does_not():
    from balloon_locator.station_execution import ExecutionClient
    port = Loopback(EXECUTION_PAYLOAD, reject_first=True)
    client = ExecutionClient(port, NONCE, timeout=.001)
    with pytest.raises(prepare.RemoteRejection):
        client.status()
    assert client.status()['ok'] is True
    assert port.sequences == [0, 1]
    port.read = lambda count: b''
    with pytest.raises(TimeoutError):
        client.status()
    assert client.sequence == 2


class MasterPort:
    """Local end of an actual PTY, compatible with the production RF client."""
    def __init__(self, fd):
        self.fd = fd

    def write(self, value):
        return os.write(self.fd, value)

    def read(self, count):
        return os.read(self.fd, count) if select.select([self.fd], [], [], .02)[0] else b''


class SerialFC:
    """Encoded PX4-like peer; copies setpoints, never models flight dynamics."""
    def __init__(self, master):
        self.master = master
        self.encoder = M.MAVLink(MasterPort(master), srcSystem=1, srcComponent=1)
        self.parser = M.MAVLink(None)
        self.parser.robust_parsing = True
        self.armed, self.landed, self.main, self.sub = False, True, 3, 0
        self.position, self.velocity = [0., 0., 0.], [0., 0., 0.]
        self.commands, self.points, self.errors = [], [], []
        self.started = time.monotonic()
        self.allow_landing, self.land_requested = threading.Event(), threading.Event()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def handle(self, message):
        if message.get_type() == 'COMMAND_LONG':
            self.commands.append(message)
            if (message.command == M.MAV_CMD_REQUEST_MESSAGE
                    and int(message.param1) == M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN):
                self.encoder.gps_global_origin_send(473977420, 85455673, 488204, 1_000_000)
            # PX4 owns the constant 1 Hz heartbeat and rejects interval changes.
            result = (M.MAV_RESULT_FAILED if message.command == M.MAV_CMD_SET_MESSAGE_INTERVAL
                      and int(message.param1) == M.MAVLINK_MSG_ID_HEARTBEAT else M.MAV_RESULT_ACCEPTED)
            self.encoder.command_ack_send(message.command, result,
                target_system=message.get_srcSystem(), target_component=message.get_srcComponent())
            if message.command == M.MAV_CMD_DO_SET_MODE:
                self.main, self.sub = int(message.param2), int(message.param3)
                if (self.main, self.sub) == (4, 6):
                    self.land_requested.set()
                    self.velocity = [0., 0., 0.]
            elif message.command == M.MAV_CMD_COMPONENT_ARM_DISARM:
                self.armed = bool(message.param1)
        elif message.get_type() == 'SET_POSITION_TARGET_LOCAL_NED':
            self.points.append(message)
            if self.armed and self.main == 6:
                self.position = [message.x, message.y, message.z]
                self.velocity = [message.vx, message.vy, message.vz]
                self.landed = message.z >= -.001
        else:
            assert message.get_type() == 'HEARTBEAT', message.get_type()

    def run(self):
        try:
            while not self.stopped.is_set():
                if select.select([self.master], [], [], 0)[0]:
                    for message in self.parser.parse_buffer(os.read(self.master, 4096)) or ():
                        self.handle(message)
                if self.land_requested.is_set() and self.allow_landing.is_set():
                    self.armed, self.landed = False, True
                    self.position[2], self.velocity = 0., [0., 0., 0.]
                self.encoder.heartbeat_send(M.MAV_TYPE_QUADROTOR, M.MAV_AUTOPILOT_PX4,
                    M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (M.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0),
                    self.main << 16 | self.sub << 24,
                    M.MAV_STATE_ACTIVE if self.armed else M.MAV_STATE_STANDBY)
                self.encoder.extended_sys_state_send(M.MAV_VTOL_STATE_UNDEFINED,
                    M.MAV_LANDED_STATE_ON_GROUND if self.landed else M.MAV_LANDED_STATE_IN_AIR)
                self.encoder.odometry_send(int((100.+time.monotonic()-self.started)*1e6),
                    M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED, *self.position, [1., 0., 0., 0.],
                    *self.velocity, 0., 0., 0., [float('nan')]*21, [float('nan')]*21,
                    0, M.MAV_ESTIMATOR_TYPE_AUTOPILOT, 0)
                self.stopped.wait(.02)
        except BaseException as error:
            self.errors.append(repr(error))


def config_for(inputs, fc='/dev/ttyFAKE_FC', radio='/dev/ttyFAKE_RADIO'):
    _, reference, limits = deepcopy(inputs)
    reference.pop('fc_epoch')
    return dict(schema_version=1, field_profile_revision='field_test_01', reference=reference,
        limits=limits, fc=dict(device=fc, baud=115200, system_id=1, component_id=1,
                              sender_system=1, sender_component=191),
        radio=dict(device=radio, baud=57600))


def until(predicate, timeout=5.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('condition not observed before deadline')


def test_config_check_never_opens_ports_and_requires_explicit_execute(inputs, tmp_path):
    source = tmp_path / 'execution.json'
    source.write_text(json.dumps(config_for(inputs)))
    command = [sys.executable, '-m', 'balloon_locator.station_execution', '--config', str(source)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10.)
    assert result.returncode == 0, result.stderr + result.stdout
    assert json.loads(result.stdout)['hardware_tested'] is False
    result = subprocess.run(command+['--serve', '--nonce', NONCE], capture_output=True, text=True, timeout=10.)
    assert result.returncode != 0


@pytest.mark.parametrize('bad', ['same_device', 'same_ids', 'epoch', 'unverified', 'extra'])
def test_config_rejects_ambiguous_or_unverified_settings(inputs, bad):
    from balloon_locator.station_execution import validate_config
    value = config_for(inputs)
    if bad == 'same_device': value['radio']['device'] = value['fc']['device']
    elif bad == 'same_ids': value['fc']['sender_component'] = 1
    elif bad == 'epoch': value['reference']['fc_epoch'] = 'invented'
    elif bad == 'unverified': value['reference']['verified'] = False
    else: value['extra'] = True
    with pytest.raises(ValueError):
        validate_config(value)


def test_fc_lock_failure_preserves_existing_serial_configuration(inputs):
    import serial
    from balloon_locator.station_execution import _open_fc
    master, slave = os.openpty()
    try:
        device = os.ttyname(slave)
        with serial.Serial(device, baudrate=9600, exclusive=True) as occupied:
            previous = termios.tcgetattr(occupied.fileno())
            with pytest.raises(serial.SerialException):
                _open_fc(config_for(inputs, fc=device)['fc'])
            assert termios.tcgetattr(occupied.fileno()) == previous
    finally:
        os.close(master)
        os.close(slave)


@pytest.mark.parametrize('stop_kind', ['operator', 'signal', 'lease'])
def test_actual_service_upload_start_and_stop_waits_for_new_landing(inputs, tmp_path, stop_kind):
    from balloon_locator.station_execution import ExecutionClient
    pairs = [os.openpty(), os.openpty()]
    child, peer = None, None
    try:
        for _, slave in pairs:
            tty.setraw(slave)
        fc_path, radio_path = [os.ttyname(slave) for _, slave in pairs]
        source = tmp_path / 'execution.json'
        source.write_text(json.dumps(config_for(inputs, fc_path, radio_path)))
        child = subprocess.Popen([sys.executable, '-u', '-m', 'balloon_locator.station_execution',
            '--config', str(source), '--serve', '--execute', '--nonce', NONCE],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        assert select.select([child.stdout], [], [], 8.)[0], 'no service startup response'
        ready = json.loads(child.stdout.readline())
        assert ready['event'] == 'ready', ready
        peer = SerialFC(pairs[0][0])
        peer.thread.start()
        client = ExecutionClient(MasterPort(pairs[1][0]), NONCE, timeout=.4)
        # Actual fresh wire observations, including two distinct odometry samples.
        time.sleep(.15)
        request = deepcopy(inputs[0])
        request['target_stamp_sec'] = time.time()
        receipt = client.stage(request)
        assert receipt['plan_sha256'] == prepare.digest(prepare.normalize(request))
        assert not peer.armed
        status = until(lambda: (s if (s := client.status()).get('r') is True else None))
        assert status['s'] == 'prepared'
        streams = [m for m in peer.commands if m.command == M.MAV_CMD_SET_MESSAGE_INTERVAL]
        assert {int(m.param1) for m in streams} == {M.MAVLINK_MSG_ID_ODOMETRY,
            M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN}
        queries = [m for m in peer.commands if m.command == M.MAV_CMD_REQUEST_MESSAGE]
        assert len(queries) == 1 and int(queries[0].param1) == M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN
        assert all(m.command in (M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_CMD_REQUEST_MESSAGE)
                   for m in peer.commands)
        approval = client.approval()
        assert len(approval['a']) == 43
        assert client.pose()['v'] is True
        client.start(approval['a'])
        until(lambda: peer.armed and not peer.landed)
        until(lambda: any(abs(m.vz) > .01 for m in peer.points))
        if stop_kind == 'operator':
            reply = client.stop()
            assert reply['ok'] is True
        elif stop_kind == 'signal':
            child.send_signal(signal.SIGTERM)
        # In lease case the client sends nothing further. The Pi loop must stop
        # through its own lease, without depending on the UI/SSH process.
        until(peer.land_requested.is_set, timeout=6.)
        time.sleep(.4)
        assert child.poll() is None, 'LAND ACK alone must not terminate the service'
        assert peer.armed and not peer.landed
        peer.allow_landing.set()
        code = child.wait(timeout=6.)
        output, errors = child.communicate()
        assert code == 0, (output, errors)
        final = json.loads(output.splitlines()[-1])
        assert final['can_exit'] is True, final
        assert not peer.armed and peer.landed
        assert sum(m.command == M.MAV_CMD_COMPONENT_ARM_DISARM and m.param1 == 1
                   for m in peer.commands) == 1
        assert not peer.errors
    finally:
        # Only this test's local PTY process is force-cleaned on assertion failure.
        # No production process or physical controller is addressed by this test.
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=3.)
        if peer is not None:
            peer.stopped.set()
            peer.thread.join(timeout=2.)
            assert not peer.thread.is_alive()
        for pair in pairs:
            for fd in pair:
                os.close(fd)
