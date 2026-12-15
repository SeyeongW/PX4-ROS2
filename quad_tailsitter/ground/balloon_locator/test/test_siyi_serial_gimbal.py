"""Actual SDK framing with an in-memory UART; never opens a physical device."""
import struct
import threading

import pytest

from balloon_locator import siyi_protocol as sp
from balloon_locator import siyi_serial_gimbal as control


class FakeSerial:
    def __init__(self, **options):
        self.options = options
        self.incoming = bytearray()
        self.outgoing = []
        self.closed = self.short_write = False
        self.open_error = self.read_error = None
        self.open_count = 0
        self.opened = threading.Event()
        self.disconnected = threading.Event()
        self.zero_written = threading.Event()

    def open(self):
        self.open_count += 1
        if self.open_error is not None:
            raise self.open_error
        self.closed = False
        self.opened.set()
        assert self.options['port'] is None
        assert self.options['exclusive'] is True
        assert self.options['write_timeout'] == .2
        assert self.dtr is self.rts is False

    def reset_input_buffer(self):
        self.incoming.clear()

    @property
    def in_waiting(self):
        return len(self.incoming)

    def read(self, size):
        if self.read_error is not None:
            raise self.read_error
        data = bytes(self.incoming[:size])
        del self.incoming[:size]
        return data

    def write(self, data):
        if self.closed:
            raise OSError('fake UART is disconnected')
        if self.short_write:
            return 0
        frame = sp.parse_frame(data)
        self.outgoing.append(frame)
        if frame.cmd_id == sp.CMD_ROTATE and frame.data == b'\0\0':
            self.zero_written.set()
        return len(data)

    def close(self):
        self.closed = True
        self.disconnected.set()


def reply(command, data, sequence=100):
    wire = bytearray(sp.build_frame(command, data, sequence))
    wire[2] = 2
    wire[-2:] = struct.pack('<H', sp.crc16_xmodem(wire[:-2]))
    return wire


def attitude(yaw=-1.4, raw_pitch=180., roll=0.):
    return struct.pack('<hhhhhh', round(yaw * 10), round(raw_pitch * 10),
                       round(roll * 10), 0, 0, 0)


@pytest.fixture
def client(monkeypatch, request):
    monkeypatch.setattr(control.serial, 'Serial', FakeSerial)
    clock = [100.]
    monkeypatch.setattr(control.time, 'monotonic', lambda: clock[0])
    instance = control.SiyiSerialGimbalClient('fake-only', max_rate=getattr(request, 'param', 6),
                                             _start_thread=False)
    instance.clock = clock
    yield instance
    instance.close()


def ready(client, *, sequence=100, yaw=-1.4, raw_pitch=180.):
    client._step()
    client._serial.incoming.extend(reply(control.CMD_CONFIG, bytes([0, 0, 0, 0, 1, 2, 0]), sequence))
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(yaw, raw_pitch), sequence + 1))
    client._step()
    assert client.snapshot()['ready']


def rates(client):
    return [struct.unpack('<bb', frame.data) for frame in client._serial.outgoing
            if frame.cmd_id == sp.CMD_ROTATE]


def test_query_only_start_and_bench_frame_mapping(client):
    assert not client.snapshot()['ready']
    assert client.snapshot()['command_yaw'] is client.snapshot()['command_pitch'] is None
    assert not client.set_rates(1, 1)
    ready(client)
    state = client.snapshot()
    assert not rates(client)
    assert state['yaw'] == -1.4 and state['pitch'] == 0 and state['roll'] == 0
    assert state['raw_pitch'] == 180 and state['mounting_dir'] == 2
    assert state['rate_units'] == 'siyi_sdk'
    assert {f.cmd_id for f in client._serial.outgoing} == {10, 13, 22, 24}


def test_unanswered_query_retries_at_reply_timeout_but_answered_polls_normally(client):
    client._step()
    config_queries = lambda: [f for f in client._serial.outgoing
                              if f.cmd_id == control.CMD_CONFIG]
    assert len(config_queries()) == 1
    client.clock[0] += .29
    client._step()
    assert len(config_queries()) == 1
    client.clock[0] += .02
    client._step()
    assert len(config_queries()) == 2
    ready(client)
    client.clock[0] += .4
    client._step()
    assert len(config_queries()) == 2
    client.clock[0] += .61
    client._step()
    assert len(config_queries()) == 3


@pytest.mark.parametrize('rates_in,expected', [((.001, -100), (6, -6)),
                                            ((0, 1), (0, 6)), ((0, 0), (0, 0))])
def test_quantized_rate_wire_and_zero(client, rates_in, expected):
    ready(client)
    assert client.set_rates(*rates_in)
    assert rates(client)[-1] == expected
    state = client.snapshot()
    assert (state['command_yaw'], state['command_pitch']) == expected
    assert state['rate_units'] == 'siyi_sdk'


@pytest.mark.parametrize('maximum', [0, 5, 6.5, 23.5, 24, float('nan')])
def test_invalid_rate_caps_rejected_before_open(maximum, monkeypatch):
    monkeypatch.setattr(control.serial, 'Serial', lambda **kwargs: pytest.fail('must not open'))
    with pytest.raises(ValueError):
        control.SiyiSerialGimbalClient('fake-only', max_rate=maximum)


def test_endstop_margin_allows_only_inward_motion(client):
    ready(client, yaw=133., raw_pitch=157.)
    assert client.snapshot()['pitch'] == 23.
    assert client.set_rates(1, 1)
    assert rates(client)[-1] == (0, 0)
    assert client.snapshot()['command_yaw'] == client.snapshot()['command_pitch'] == 0
    assert client.set_rates(-1, -1)
    assert rates(client)[-1] == (-6, -6)


@pytest.mark.parametrize('data', [bytes([0, 0, 0, 0, 0, 2, 0]),
                                 bytes([0, 0, 0, 0, 1, 1, 0]), b'bad'])
def test_bad_or_changed_configuration_stops(client, data):
    ready(client)
    assert client.set_rates(1, 0)
    client._pending[control.CMD_CONFIG] = client.clock[0]
    client._serial.incoming.extend(reply(control.CMD_CONFIG, data, 102))
    client._step()
    assert not client.snapshot()['ready']
    assert rates(client)[-1] == (0, 0)


def test_fragmented_crc_resynchronization_and_unsolicited_frames(client):
    client._step()
    corrupt = reply(control.CMD_CONFIG, b'\0\0\0\0\1\2\0')
    corrupt[-1] ^= 1
    good = reply(control.CMD_CONFIG, b'\0\0\0\0\1\2\0', 101)
    client._serial.incoming.extend(b'noise\xfd' + corrupt + good[:5])
    client._step()
    assert not client.snapshot()['ready']
    client._serial.incoming.extend(good[5:] + reply(sp.CMD_ATTITUDE, attitude(), 102))
    client._step()
    assert client.snapshot()['ready']
    stamp = client.snapshot()['monotonic']
    client.clock[0] += .02
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(20), 103))
    client._step()
    assert client.snapshot()['monotonic'] == stamp
    assert client.snapshot()['yaw'] == -1.4


def test_duplicate_never_refreshes_and_wrap_is_accepted(client):
    ready(client, sequence=65534)
    stamp = client.snapshot()['monotonic']
    client.clock[0] += .11
    client._step()
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(20), 65535))
    client._step()
    assert client.snapshot()['monotonic'] == stamp
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(2), 0))
    client._step()
    assert client.snapshot()['yaw'] == 2
    assert client.snapshot()['monotonic'] == client.clock[0]


def test_sequence_reversal_latches_and_stops(client):
    ready(client)
    client.set_rates(1, 0)
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 99))
    client._step()
    assert 'sequence reversed' in client.snapshot()['reason']
    assert rates(client)[-1] == (0, 0)
    assert not client.set_rates(1, 1)


@pytest.mark.parametrize('client', [6, 23], indirect=True)
@pytest.mark.parametrize('elapsed', [.31, .6, 2.1])
def test_watchdog_and_stale_telemetry_stop(client, elapsed):
    ready(client)
    assert client.set_rates(1, 0)
    client.clock[0] += elapsed
    client._step()
    assert rates(client)[-1] == (0, 0)
    assert client.snapshot()['command_yaw'] == client.snapshot()['command_pitch'] == 0
    assert not client.snapshot()['rate_active']
    if elapsed > .5:
        assert not client.set_rates(1, 0)


def test_delayed_reply_not_new_measurement(client):
    client._step()
    client.clock[0] += .31
    client._serial.incoming.extend(reply(control.CMD_CONFIG, b'\0\0\0\0\1\2\0'))
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 101))
    client._step()
    assert not client.snapshot()['ready']
    assert client.snapshot()['monotonic'] is None


@pytest.mark.parametrize('client', [6, 23], indirect=True)
def test_independent_thread_watchdog_stops_stalled_caller(client):
    ready(client)
    client.set_rates(1, 0)
    client._serial.zero_written.clear()
    client.clock[0] += .31
    client._thread.start()
    assert client._serial.zero_written.wait(1.)
    assert rates(client)[-1] == (0, 0)


@pytest.mark.parametrize('client', [6, 23], indirect=True)
def test_write_fault_reconnect_sends_zero_and_requires_new_telemetry(client):
    ready(client)
    assert client.set_rates(8, -8)
    client._serial.short_write = True
    assert not client.set_rates(1, 1)
    assert client.snapshot()['stop_pending']
    assert client.snapshot()['command_yaw'] is client.snapshot()['command_pitch'] is None
    assert not client.snapshot()['connected']
    assert 'serial transport error' in client.snapshot()['reason']
    client._serial.short_write = False
    client.clock[0] += control.RECONNECT_INTERVAL
    client._step()
    assert rates(client)[-1] == (0, 0)
    assert client.snapshot()['command_yaw'] == client.snapshot()['command_pitch'] == 0
    assert not client.snapshot()['stop_pending']
    assert client.snapshot()['connected']
    assert 'fresh SIYI configuration' in client.snapshot()['reason']
    assert not client.set_rates(1, 1)


@pytest.mark.parametrize('closing', [False, True])
def test_failed_stop_or_close_clears_previous_command_snapshot(client, closing):
    ready(client)
    assert client.set_rates(1, 1)
    client._serial.short_write = True
    if closing:
        client.close()
    else:
        assert not client.stop()
    state = client.snapshot()
    assert state['command_yaw'] is state['command_pitch'] is None
    assert state['stop_pending']


def test_rejected_command_stops_and_close_repeats_zero(client):
    ready(client)
    client.set_rates(1, 0)
    client._serial.incoming.extend(reply(sp.CMD_ROTATE, b'\0', 105))
    client._step()
    assert 'rejected' in client.snapshot()['reason']
    assert rates(client)[-1] == (0, 0)
    client.close()
    assert rates(client)[-2:] == [(0, 0), (0, 0)]
    assert client.snapshot()['command_yaw'] == client.snapshot()['command_pitch'] == 0
    assert client._serial.closed and not client.set_rates(1, 1)


def zoom_reply(client, command, value, sequence):
    client._serial.incoming.extend(reply(command, sp.encode_absolute_zoom(value), sequence))


def zoom_commands(client):
    return [f for f in client._serial.outgoing if f.cmd_id == sp.CMD_ABSOLUTE_ZOOM]


def test_zoom_requires_actual_maximum_and_does_not_clamp(client):
    ready(client)
    assert not client.set_zoom(3)
    assert not zoom_commands(client)
    assert client.snapshot()['ready']  # Unknown zoom capability does not disable initial aiming.
    zoom_reply(client, control.CMD_MAX_ZOOM, 5.5, 110)
    client._step()
    assert client.snapshot()['zoom_max'] == 5.5
    assert not client.set_zoom(6)
    assert not zoom_commands(client)
    assert client.set_zoom(3)
    assert zoom_commands(client)[-1].data == b'\3\0'
    assert not client.snapshot()['ready']
    assert client.snapshot()['telemetry_ready']
    assert rates(client)[-1] == (0, 0)


@pytest.mark.parametrize('client', [6, 23], indirect=True)
def test_zoom_ack_and_one_readback_do_not_confirm_stable_fov(client):
    ready(client)
    zoom_reply(client, control.CMD_MAX_ZOOM, 6, 110)
    client._step()
    assert client.set_zoom(3)
    client._step()
    client._serial.incoming.extend(reply(sp.CMD_ABSOLUTE_ZOOM, b'\1', 112))
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 3, 113)
    client._step()
    assert not client.snapshot()['zoom_confirmed']
    assert not client.set_rates(1, 0)
    client.clock[0] += .26
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 3, 114)
    client._step()
    state = client.snapshot()
    assert state['zoom_confirmed'] and not state['zoom_pending'] and state['ready']
    assert state['zoom'] == state['zoom_requested'] == 3
    assert state['zoom_completed_monotonic'] == client.clock[0]
    sent = len(zoom_commands(client))
    assert client.set_zoom(3)
    assert len(zoom_commands(client)) == sent


def test_zoom_retry_bounded_and_timeout_requires_new_request(client):
    ready(client)
    assert client.set_zoom(1)
    for index in range(1, 8):
        client.clock[0] += .51
        # Supply fresh attitude/config only: the zoom readback remains absent.
        client._pending[sp.CMD_ATTITUDE] = client.clock[0]
        client._pending[control.CMD_CONFIG] = client.clock[0]
        client._serial.incoming.extend(reply(control.CMD_CONFIG, b'\0\0\0\0\1\2\0', 120 + index))
        client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 120 + index))
        client._step()
    assert len(zoom_commands(client)) == 3
    assert not client.snapshot()['zoom_pending']
    assert 'timed out' in client.snapshot()['zoom_error']
    assert not client.snapshot()['ready']
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 1, 140)
    client._step()
    assert not client.snapshot()['zoom_confirmed']
    assert 'timed out' in client.snapshot()['zoom_error']
    assert client.set_zoom(1)  # Only a new explicit request clears the failed transition.


def test_rejected_zoom_does_not_resume_aiming(client):
    ready(client)
    assert client.set_zoom(1)
    client._serial.incoming.extend(reply(sp.CMD_ABSOLUTE_ZOOM, b'\0', 110))
    client._step()
    assert 'rejected' in client.snapshot()['zoom_error']
    assert not client.set_rates(1, 0)


def test_zoom_duplicate_reply_does_not_settle_or_renew_freshness(client):
    ready(client)
    assert client.set_zoom(1)
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 1, 110)
    client._step()
    stamp = client.snapshot()['zoom_monotonic']
    client.clock[0] += .26
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 1, 110)
    client._step()
    assert client.snapshot()['zoom_monotonic'] == stamp
    assert not client.snapshot()['zoom_confirmed']


@pytest.mark.parametrize('client', [15, 23], indirect=True)
def test_rate_cap_preserves_slow_centering_and_zero(client):
    ready(client)
    assert client.set_rates(8, -100)
    assert rates(client)[-1] == (8, -client.max_rate)
    assert client.set_rates(.01, 0)
    assert rates(client)[-1] == (6, 0)
    assert client.set_rates(0, 0)
    assert rates(client)[-1] == (0, 0)


@pytest.mark.parametrize('client,yaw,pitch', [(6, 132., 22.), (15, 129., 19.), (23, 127., 17.)],
                         indirect=['client'])
@pytest.mark.parametrize('direction', [-1, 1])
@pytest.mark.parametrize('inset', [0., .1])
def test_rate_cap_endstop_margin_allows_only_inward_motion(client, yaw, pitch, direction, inset):
    ready(client, yaw=direction*(yaw-inset), raw_pitch=180.-direction*(pitch-inset))
    rate = direction * client.max_rate
    assert client.set_rates(rate, rate)
    assert rates(client)[-1] == ((rate, rate) if inset else (0, 0))
    assert client.set_rates(-rate, -rate)
    assert rates(client)[-1] == (-rate, -rate)


def test_zoom_one_decimal_readback_tolerance_keeps_actual_value(client):
    ready(client)
    zoom_reply(client, control.CMD_MAX_ZOOM, 6, 110)
    client._step()
    assert client.set_zoom(3)
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 2.9, 111)
    client._step()
    client.clock[0] += .26
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 3., 112)
    client._step()
    assert client.snapshot()['zoom_confirmed']
    completion = client.snapshot()['zoom_completed_monotonic']
    client._pending[sp.CMD_CURRENT_ZOOM] = client.clock[0]
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 2.9, 113)
    client._step()
    assert client.snapshot()['zoom_confirmed']
    assert client.snapshot()['zoom'] == 2.9
    assert client.snapshot()['zoom_completed_monotonic'] == completion
    client._pending[sp.CMD_CURRENT_ZOOM] = client.clock[0]
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 2.8, 114)
    client._step()
    assert not client.snapshot()['zoom_confirmed']
    assert not client.snapshot()['ready']


def test_zoom_5_5_supported_at_current_camera_maximum(client):
    ready(client)
    zoom_reply(client, control.CMD_MAX_ZOOM, 5.5, 110)
    client._step()
    assert not client.set_zoom(6)
    assert not zoom_commands(client)
    assert client.set_zoom(5.5)
    assert zoom_commands(client)[-1].data == b'\5\5'
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 5.5, 111)
    client._step()
    client.clock[0] += .26
    client._step()
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 5.5, 112)
    client._step()
    state = client.snapshot()
    assert state['zoom_requested'] == state['zoom'] == 5.5
    assert state['zoom_confirmed'] and state['ready']


def confirm_reconnected_telemetry(client):
    """A new session may restart SDK reply sequence; require two zoom samples."""
    client._serial.incoming.extend(reply(control.CMD_CONFIG, b'\0\0\0\0\1\2\0', 1))
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 2))
    zoom_reply(client, control.CMD_MAX_ZOOM, 5.5, 3)
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 5.5, 4)
    client._step()
    assert client.snapshot()['telemetry_ready']
    assert not client.snapshot()['ready']
    assert not client.set_rates(6, 0)
    client.clock[0] += .51
    client._step()
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 5))
    zoom_reply(client, sp.CMD_CURRENT_ZOOM, 5.5, 6)
    client._step()
    assert client.snapshot()['ready']


def test_missing_initial_device_waits_and_retries_only_configured_path(monkeypatch):
    clock = [100.]
    monkeypatch.setattr(control.time, 'monotonic', lambda: clock[0])
    ports = []
    def factory(**kwargs):
        port = FakeSerial(**kwargs)
        port.open_error = FileNotFoundError('not connected')
        ports.append(port)
        return port
    monkeypatch.setattr(control.serial, 'Serial', factory)
    client = control.SiyiSerialGimbalClient('/dev/serial/by-id/configured-only', _start_thread=False)
    client.clock = clock
    try:
        uart = ports[0]
        assert not client.snapshot()['connected'] and not client.snapshot()['ready']
        assert not uart.outgoing and uart.open_count == 1
        for _ in range(5):
            clock[0] += .1
            client._step()
        assert uart.open_count == 1
        clock[0] += 1.
        client._step()
        assert uart.open_count == 2 and not client.snapshot()['connected']
        uart.open_error = None
        clock[0] += 1.
        client._step()
        assert len(ports) == 1 and uart.port == '/dev/serial/by-id/configured-only'
        assert client.snapshot()['connected'] and rates(client) == [(0, 0)]
        confirm_reconnected_telemetry(client)
        assert not zoom_commands(client) and rates(client) == [(0, 0)]
    finally:
        client.close()
    opens = uart.open_count
    clock[0] += 2.
    client._step()
    assert uart.open_count == opens


@pytest.mark.parametrize('active', ['rotation', 'zoom'])
def test_runtime_disconnect_cancels_old_commands_and_requires_new_session_measurements(client, active):
    ready(client)
    if active == 'rotation':
        assert client.set_rates(6, -6)
    else:
        zoom_reply(client, control.CMD_MAX_ZOOM, 5.5, 110)
        client._step()
        assert client.set_zoom(3)
    generation = client.snapshot()['connection_generation']
    client._serial.read_error = OSError('device removed')
    client._step()
    lost = client.snapshot()
    assert not lost['connected'] and not lost['ready']
    assert lost['connection_generation'] > generation
    assert lost['monotonic'] is lost['zoom'] is lost['zoom_requested'] is None
    assert not lost['zoom_pending'] and lost['stop_pending']
    assert not client.set_rates(6, 0) and not client.set_zoom(3)
    old_count = len(client._serial.outgoing)
    client._serial.read_error = None
    client.clock[0] += 1.
    client._step()
    assert client.snapshot()['connection_generation'] > lost['connection_generation']
    confirm_reconnected_telemetry(client)
    writes = client._serial.outgoing[old_count:]
    assert not [f for f in writes if f.cmd_id == sp.CMD_ABSOLUTE_ZOOM]
    assert [f.data for f in writes if f.cmd_id == sp.CMD_ROTATE] == [b'\0\0']


@pytest.mark.parametrize('fault', ['sequence', 'rejection'])
def test_transport_reconnect_does_not_clear_latched_protocol_fault(client, fault):
    ready(client)
    command, data, seq = ((sp.CMD_ATTITUDE, attitude(), 99) if fault == 'sequence'
                         else (sp.CMD_ROTATE, b'\0', 102))
    client._serial.incoming.extend(reply(command, data, seq))
    client._step()
    reason = client.snapshot()['reason']
    assert ('sequence reversed' if fault == 'sequence' else 'rejected') in reason
    client._serial.read_error = OSError('device removed')
    client._step()
    client._serial.read_error = None
    client.clock[0] += 1.
    client._step()
    assert client.snapshot()['connected']
    assert client.snapshot()['reason'] == reason and not client.snapshot()['ready']
    assert not client.set_rates(6, 0) and not client.set_zoom(1)


def test_reconnected_device_still_requires_verified_mount(client):
    ready(client)
    client._serial.read_error = OSError('device removed')
    client._step()
    client._serial.read_error = None
    client.clock[0] += 1.
    client._step()
    client._serial.incoming.extend(reply(control.CMD_CONFIG, b'\0\0\0\0\1\1\0', 1))
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 2))
    client._step()
    assert 'unverified SIYI mode/mount' in client.snapshot()['reason']
    assert not client.set_rates(6, 0) and not client.set_zoom(1)


def test_receiver_thread_survives_transport_loss_and_reopens_same_uart(client):
    ready(client)
    client._serial.opened.clear()
    client._serial.read_error = OSError('device removed')
    client._thread.start()
    assert client._serial.disconnected.wait(1.)
    assert client._thread.is_alive() and not client.snapshot()['connected']
    client._serial.read_error = None
    client.clock[0] += 1.
    assert client._serial.opened.wait(1.)
    assert client._serial.zero_written.wait(1.)
    assert client._thread.is_alive() and client.snapshot()['connected']
    assert not client.snapshot()['ready']


def test_reconnect_does_not_clear_explicit_zoom_rejection(client):
    ready(client)
    assert client.set_zoom(1)
    client._serial.incoming.extend(reply(sp.CMD_ABSOLUTE_ZOOM, b'\0', 110))
    client._step()
    rejection = client.snapshot()['zoom_error']
    assert 'rejected' in rejection
    client._serial.read_error = OSError('device removed')
    client._step()
    client._serial.read_error = None
    client.clock[0] += 1.
    client._step()
    assert client.snapshot()['zoom_requested'] is None
    assert 'rejected' in client.snapshot()['zoom_error']
    assert 'restart after checking device' in client.snapshot()['zoom_error']
    client._serial.incoming.extend(reply(control.CMD_CONFIG, b'\0\0\0\0\1\2\0', 1))
    client._serial.incoming.extend(reply(sp.CMD_ATTITUDE, attitude(), 2))
    client._step()
    assert client.snapshot()['reason'] == client.snapshot()['zoom_error']
    assert not client.snapshot()['ready'] and not client.set_rates(6, 0)
