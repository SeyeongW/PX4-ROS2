"""No hardware access: fake UDP/serial prove the optional command gate."""
import json
import math
import struct
import time
from types import SimpleNamespace

import pytest
import rclpy
from rclpy.context import Context
from rclpy.node import Node
from vision_msgs.msg import Detection2D, Detection2DArray

from balloon_locator import siyi_protocol as sp
from balloon_locator import usb_gimbal_control as control


class FakeSocket:
    def __init__(self):
        self.sent = []
        self.received = []
        self.closed = False

    def setblocking(self, _):
        pass

    def sendto(self, frame, address):
        self.sent.append((sp.parse_frame(frame), address))
        return len(frame)

    def recvfrom(self, _):
        if self.received:
            return self.received.pop(0)
        raise BlockingIOError

    def close(self):
        self.closed = True


@pytest.fixture
def owner():
    context = Context()
    rclpy.init(args=['--ros-args', '-p', 'enable_search:=true',
                     '-p', 'ip:=203.0.113.99', '-p', 'max_rate:=95.0'], context=context)
    node = Node('usb_control_test', context=context, use_global_arguments=False)
    yield node
    node.destroy_node()
    context.shutdown()


@pytest.fixture
def session(owner, monkeypatch):
    sock = FakeSocket()
    monkeypatch.setattr(control, 'direct_route', lambda _: 'eno1')
    monkeypatch.setattr('balloon_locator.siyi_gimbal_node.socket.socket',
                        lambda *a, **kw: sock)
    gate = control.GimbalControl(owner, ip='192.168.144.25')
    yield gate, sock
    gate.close()


def observation(gate, *, empty=False):
    if gate._serial:
        gate.set_video_receipt(time.monotonic())
    msg = Detection2DArray()
    msg.header.stamp = gate.tracker.get_clock().now().to_msg()
    if not empty:
        det = Detection2D()
        det.bbox.center.position.x = 1800.
        det.bbox.center.position.y = 800.
        msg.detections = [det]
    return msg


def attitude(gate, sock):
    gate.driver._send(sp.CMD_ATTITUDE)
    sequence = getattr(sock, 'reply_sequence', 0) + 1
    sock.reply_sequence = sequence
    response = bytearray(sp.build_frame(sp.CMD_ATTITUDE, struct.pack('<hhhhhh',
                         0, 100, 0, 0, 0, 0), seq=sequence))
    response[2] = 2
    response[-2:] = struct.pack('<H', sp.crc16_xmodem(response[:-2]))
    sock.received.append((bytes(response), gate.driver.addr))
    gate.driver._poll()


def rotations(sock):
    return [struct.unpack('<bb', frame.data) for frame, _ in sock.sent
            if frame.cmd_id == sp.CMD_ROTATE]


def confirm_target(gate):
    for _ in range(3):
        gate.submit(observation(gate))
        gate.tracker._tick()


def test_requires_three_current_frames_before_first_rotation(session):
    gate, sock = session
    attitude(gate, sock)
    for index in range(3):
        gate.submit(observation(gate))
        gate.tracker._tick()
        assert rotations(sock)[-1] == ((15, -15) if index == 2 else (0, 0))


def test_multiple_observations_stop_and_require_reconfirmation(session):
    gate, sock = session
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)
    msg = observation(gate)
    msg.detections.append(Detection2D())
    gate.submit(msg)
    gate.tracker._tick()
    assert rotations(sock)[-1] == (0, 0)
    for index in range(3):
        gate.submit(observation(gate))
        gate.tracker._tick()
        assert rotations(sock)[-1] == ((15, -15) if index == 2 else (0, 0))


@pytest.mark.parametrize('loss', ['target', 'attitude'])
def test_loss_requires_three_new_frames_before_rotation_resumes(session, loss):
    gate, sock = session
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)
    if loss == 'target':
        gate.submit(observation(gate, empty=True))
    else:
        gate.tracker.last_att_time = time.monotonic() - 2.
    gate.tracker._tick()
    assert rotations(sock)[-1] == (0, 0)
    attitude(gate, sock)
    for index in range(3):
        gate.submit(observation(gate))
        gate.tracker._tick()
        assert rotations(sock)[-1] == ((15, -15) if index == 2 else (0, 0))


def test_disabled_never_routes_or_opens_socket(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('disabled control touched the network')
    monkeypatch.setattr(control, 'direct_route', forbidden)
    monkeypatch.setattr('balloon_locator.siyi_gimbal_node.socket.socket', forbidden)
    gate = control.GimbalControl(None)
    gate.submit(Detection2DArray())
    gate.update()
    assert gate.status == 'disabled'
    gate.close()


def test_missing_direct_route_never_opens_socket(monkeypatch):
    monkeypatch.setattr(control, 'direct_route', lambda _: None)
    monkeypatch.setattr('balloon_locator.siyi_gimbal_node.socket.socket',
                        lambda *a, **kw: pytest.fail('UDP opened without direct route'))
    gate = control.GimbalControl(None, ip='192.168.144.25')
    assert gate.status == 'waiting'
    gate.update()
    gate.close()


@pytest.mark.parametrize('route, expected', [
    ({'dev': 'eno1', 'dst': '192.168.144.25', 'prefsrc': '192.168.144.30'}, 'eno1'),
    ({'dev': 'wlo1', 'gateway': '192.168.0.1'}, None),
    ({'dev': 'lo', 'type': 'local'}, None),
    ({'dev': 'eno1', 'type': 'local'}, None),
    ({}, None),
])
def test_route_only_accepts_direct_nonlocal_path(monkeypatch, route, expected):
    monkeypatch.setattr(control.subprocess, 'run',
                        lambda *a, **kw: SimpleNamespace(stdout=json.dumps([route])))
    assert control.direct_route('192.168.144.25') == expected


def test_global_arguments_and_external_ros_inputs_cannot_enable_search(session):
    gate, sock = session
    assert gate.driver.addr == ('192.168.144.25', 37260)
    assert gate.driver.get_parameter('enable_control').value
    assert not gate.tracker.get_parameter('enable_search').value
    assert gate.tracker.get_parameter('max_rate').value == 15.
    assert gate.tracker.get_parameter('image_width').value == 1920.
    assert not list(gate.driver.subscriptions)
    assert not list(gate.driver.services)
    assert not list(gate.tracker.subscriptions)
    gate.tracker._tick()
    assert not rotations(sock)


def test_nonzero_requires_parsed_attitude_and_is_conservatively_limited(session):
    gate, sock = session
    gate.submit(observation(gate))
    gate.tracker._tick()
    assert not rotations(sock)
    # Wrong sender and malformed CRC cannot enable tracking.
    good = sp.build_frame(sp.CMD_ATTITUDE, struct.pack('<hhh', 0, 0, 0))
    sock.received.extend([(good, ('203.0.113.7', 37260)),
                          (good[:-1] + bytes([good[-1] ^ 1]), gate.driver.addr)])
    gate.driver._poll()
    gate.tracker._tick()
    assert not rotations(sock)
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] == (15, -15)
    gate.update()
    assert gate.status == 'tracking'


def test_target_loss_and_stale_attitude_stop_then_fresh_receipt_recovers(session):
    gate, sock = session
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)
    gate.submit(observation(gate, empty=True))
    assert rotations(sock)[-1] == (0, 0)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)
    gate.tracker.last_att_time = time.monotonic() - 2.
    gate.update()
    assert rotations(sock)[-1] == (0, 0)
    assert gate.status == 'waiting'
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)


def test_route_loss_suppresses_udp_until_link_and_telemetry_return(session, monkeypatch):
    gate, sock = session
    attitude(gate, sock)
    confirm_target(gate)
    count = len(sock.sent)
    monkeypatch.setattr(control, 'direct_route', lambda _: None)
    gate.update()
    gate.driver._poll()
    assert len(sock.sent) == count
    assert gate.status == 'waiting'
    monkeypatch.setattr(control, 'direct_route', lambda _: 'eno1')
    gate.update()
    gate.driver._poll()
    assert rotations(sock)[-1] == (0, 0)
    assert not gate._attitude_fresh()
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)


def test_no_new_frames_stops_even_with_fresh_attitude(session):
    gate, sock = session
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)
    gate.tracker.last_time = time.monotonic() - 2.
    gate.tracker._tick()
    gate.update()
    assert rotations(sock)[-1] == (0, 0)
    assert gate.status == 'ready'


def test_repeated_old_udp_attitude_cannot_keep_motion_enabled(session):
    gate, sock = session
    attitude(gate, sock)
    confirm_target(gate)
    assert rotations(sock)[-1] != (0, 0)
    received_at = gate.tracker.last_att_time
    gate.tracker.last_att_time = time.monotonic() - 2.
    sock.reply_sequence -= 1  # Resend the last accepted ACK sequence.
    attitude(gate, sock)
    assert gate.tracker.last_att_time < received_at
    gate.update()
    assert rotations(sock)[-1] == (0, 0)
    assert gate.status == 'waiting'


def test_close_attempts_zero_once_and_closes_socket(session):
    gate, sock = session
    gate.close()
    assert rotations(sock) == [(0, 0)]
    assert sock.closed
    count = len(sock.sent)
    gate.close()
    assert len(sock.sent) == count


class FakeSerialGimbal:
    def __init__(self, device, **kwargs):
        self.device, self.kwargs = device, kwargs
        self.state = dict(ready=True, reason='fresh gimbal telemetry', yaw=0.,
                          connected=True, connection_generation=1,
                          pitch=0., roll=0., monotonic=time.monotonic(),
                          rate_active=False, stop_pending=False, telemetry_ready=True,
                          zoom=1., zoom_requested=None, zoom_confirmed=True,
                          zoom_pending=False, zoom_error=None, zoom_max=5.5,
                          command_yaw=0., command_pitch=0.,
                          zoom_completed_monotonic=time.monotonic())
        self.rates = []
        self.zooms = []
        self.closed = 0

    def snapshot(self):
        return dict(self.state)

    def set_rates(self, yaw, pitch):
        self.rates.append((yaw, pitch))
        self.state['rate_active'] = bool(yaw or pitch)
        self.state.update(command_yaw=yaw, command_pitch=pitch)
        return True

    def stop(self):
        return self.set_rates(0., 0.)

    def set_zoom(self, zoom):
        self.zooms.append(zoom)
        self.state.update(zoom_requested=zoom, zoom_pending=True,
                          zoom_confirmed=False, ready=False)
        self.stop()
        return True

    def confirm_zoom(self):
        self.state.update(zoom=self.state['zoom_requested'], zoom_pending=False,
                          zoom_confirmed=True, ready=True,
                          zoom_completed_monotonic=time.monotonic(),
                          monotonic=time.monotonic())

    def close(self):
        self.stop()
        self.closed += 1


@pytest.fixture
def serial_session(owner, monkeypatch):
    monkeypatch.setattr(control, 'SiyiSerialGimbalClient', FakeSerialGimbal)
    monkeypatch.setattr(control, 'direct_route',
                        lambda *a: pytest.fail('serial queried network route'))
    monkeypatch.setattr(control, 'SiyiGimbalNode',
                        lambda *a, **kw: pytest.fail('serial opened SDK UDP driver'))
    gate = control.GimbalControl(owner, serial_device='/dev/fake-gimbal',
                                 max_rate=6.)
    gate.set_video_receipt(time.monotonic())
    gate.update()
    yield gate, gate.driver
    gate.close()


def test_serial_choice_is_private_and_requires_three_frames(serial_session):
    gate, client = serial_session
    assert client.device == '/dev/fake-gimbal'
    assert client.kwargs == dict(baud=115200, max_rate=6., attitude_timeout=.5)
    assert not list(gate.tracker.subscriptions)
    assert not list(gate.tracker.services)
    assert not gate.tracker.get_parameter('enable_search').value
    assert gate.tracker.get_parameter('max_rate').value == 6.
    assert gate.tracker.get_parameter('kp_yaw').value == 18.
    for index in range(3):
        gate.submit(observation(gate))
        gate.tracker._tick()
        expected = (6., -6.) if index == 2 else (0., 0.)
        assert client.rates[-1] == pytest.approx(expected)
    gate.update()
    assert gate.phase == 'centering'
    assert 'not automatically certified' in gate.reason


def test_serial_center_deadband_outputs_zero_before_sdk_quantization(serial_session):
    gate, client = serial_session
    for _ in range(2):
        msg = observation(gate)
        msg.detections[0].bbox.center.position.x = 970.
        msg.detections[0].bbox.center.position.y = 545.
        gate.submit(msg)
        gate.tracker._tick()
    assert client.rates[-1] == (0., 0.)
    assert not client.zooms


def test_serial_receipt_age_is_preserved_and_duplicate_snapshot_does_not_refresh(serial_session):
    gate, client = serial_session
    # Reset only to model the first sample arriving to this adapter already aged.
    gate._last_serial_attitude = None
    gate.tracker.last_att_stamp = None
    client.state['monotonic'] = time.monotonic() - .25
    gate.update()
    assert gate.tracker.last_att_time == client.state['monotonic']
    ros_age = gate.tracker._now() - gate.tracker.last_att_stamp
    assert .25 <= ros_age < .4
    stamp, received_at = gate.tracker.last_att_stamp, gate.tracker.last_att_time
    gate.update()
    assert gate.tracker.last_att_stamp == stamp
    assert gate.tracker.last_att_time == received_at


@pytest.mark.parametrize('fault', ['stale', 'limits', 'missing'])
def test_serial_bad_attitude_stops_and_requires_fresh_reconfirmation(serial_session, fault):
    gate, client = serial_session
    confirm_target(gate)
    assert client.rates[-1] != (0., 0.)
    if fault == 'stale':
        client.state['monotonic'] = time.monotonic() - 2.
    elif fault == 'missing':
        client.state['monotonic'] = None
    else:
        client.state.update(ready=False, reason='outside mechanical limits')
    gate.update()
    assert client.rates[-1] == (0., 0.)
    assert gate.status == 'waiting'
    assert gate.tracker.current_att is None
    assert not gate.tracker.locked
    assert gate.tracker.det_streak == 0
    client.state.update(ready=True, monotonic=time.monotonic())
    gate.update()
    for index in range(3):
        gate.submit(observation(gate))
        gate.tracker._tick()
        assert (client.rates[-1] != (0., 0.)) == (index == 2)


def test_serial_empty_observation_stops_and_cannot_hold_old_target(serial_session):
    gate, client = serial_session
    confirm_target(gate)
    gate.submit(observation(gate, empty=True))
    assert client.rates[-1] == (0., 0.)
    assert gate.phase == 'reacquiring'
    gate.tracker._tick()
    assert not gate.tracker.active
    assert not gate.tracker.locked


def test_serial_close_uses_client_shutdown_once(serial_session):
    gate, client = serial_session
    confirm_target(gate)
    gate.close()
    assert client.rates[-1] == (0., 0.)
    assert client.closed == 1
    count = len(client.rates)
    gate.close()
    gate.update()
    gate.submit(Detection2DArray())
    assert len(client.rates) == count
    assert gate.status == 'disabled'


def test_serial_close_error_still_destroys_tracker(serial_session, monkeypatch):
    gate, client = serial_session
    destroyed = []
    original = gate.tracker.destroy_node
    def destroy():
        destroyed.append(True)
        original()
    def fail_close():
        raise OSError('serial unplugged')
    monkeypatch.setattr(gate.tracker, 'destroy_node', destroy)
    monkeypatch.setattr(client, 'close', fail_close)
    with pytest.raises(OSError, match='unplugged'):
        gate.close()
    assert destroyed == [True]
    assert gate.status == 'disabled'


@pytest.mark.parametrize('kwargs', [
    {'serial_device': '/dev/fake', 'ip': '192.168.144.25', 'max_rate': 6.},
    {'serial_device': '/dev/fake', 'max_rate': 24.},
    {'serial_device': '/dev/fake', 'max_rate': 6.5},
    {'serial_device': '/dev/fake', 'max_rate': 5.},
    {'serial_device': '', 'max_rate': 6.},
])
def test_invalid_serial_configuration_never_opens_transport(monkeypatch, kwargs):
    monkeypatch.setattr(control, 'SiyiSerialGimbalClient',
                        lambda *a, **kw: pytest.fail('invalid config opened serial'))
    with pytest.raises(ValueError):
        control.GimbalControl(None, **kwargs)


def centered_frames(gate, count=3):
    for _ in range(count):
        msg = observation(gate)
        msg.detections[0].bbox.center.position.x = 960.
        msg.detections[0].bbox.center.position.y = 540.
        gate.submit(msg)
        gate.tracker._tick()


def confirm_zoom(gate, client):
    client.confirm_zoom()
    gate.set_video_receipt(time.monotonic())
    gate.update()


def patrol_pose(gate, client, yaw, pitch):
    client.state.update(yaw=yaw, pitch=pitch, monotonic=time.monotonic())
    gate._sync_serial_attitude()
    gate.submit(observation(gate, empty=True))
    gate._on_rate(control.Vector3())
    return client.rates[-1]


def test_patrol_requires_real_fresh_video_and_reverses_inside_mechanical_limits(serial_session):
    gate, client = serial_session
    assert gate.request('patrol')
    msg = observation(gate, empty=True)
    gate.set_video_receipt(None)
    gate.submit(msg)  # A newly stamped empty ROS message is not a live image.
    gate.update()
    gate.tracker._tick()
    assert not any(yaw or pitch for yaw, pitch in client.rates)
    assert gate.phase == 'waiting'
    assert patrol_pose(gate, client, 0., 0.) == (0., -6.)
    assert patrol_pose(gate, client, 0., -10.) == (0., 0.)
    gate._on_rate(control.Vector3())  # Duplicate attitude is not a second arrival.
    assert gate.details()['patrol_step'] == 'align'
    assert patrol_pose(gate, client, 0., -10.) == (0., 0.)
    assert patrol_pose(gate, client, 0., -10.) == (6., 0.)
    assert patrol_pose(gate, client, 121., -10.) == (0., 0.)
    assert gate.details()['patrol_row'] == 1
    assert patrol_pose(gate, client, 121., -10.) == (0., 6.)
    for _ in range(2):
        assert patrol_pose(gate, client, 121., 15.) == (0., 0.)
    assert patrol_pose(gate, client, 121., 15.) == (-6., 0.)
    assert patrol_pose(gate, client, -121., 15.) == (0., 0.)
    assert gate.details()['patrol_row'] == 0


def test_initial_nonunit_zoom_is_returned_to_one_before_patrol(serial_session):
    gate, client = serial_session
    client.state.update(zoom=3., zoom_requested=3.)
    assert gate.request('patrol')
    gate.set_video_receipt(time.monotonic())
    gate.update()
    gate.tracker._tick()
    assert client.zooms == [1.]
    assert gate.phase == 'zooming'
    assert client.rates[-1] == (0., 0.)
    confirm_zoom(gate, client)
    gate.submit(observation(gate, empty=True))
    gate.tracker._tick()
    assert gate.phase == 'patrolling'


def test_center_then_three_zoom_then_lock_five_point_five_requires_new_observations(serial_session):
    gate, client = serial_session
    assert not gate.request('lock')
    initial_generation = gate.zoom_generation
    centered_frames(gate, 2)
    assert not client.zooms
    centered_frames(gate, 1)
    assert client.zooms == [3.]
    assert gate.phase == 'zooming'
    assert gate.zoom_generation == initial_generation+1
    assert not gate.details()['can_lock']
    centered_frames(gate)
    assert client.rates[-1] == (0., 0.)
    confirm_zoom(gate, client)
    assert gate.zoom_generation == initial_generation+2
    assert gate.tracker.zoom == 3.
    assert not gate.request('lock')
    centered_frames(gate)
    assert gate.phase == 'tracking' and gate.details()['can_lock']
    assert gate.request('lock')
    gate.update()
    assert client.zooms == [3., 5.5]
    assert gate.phase == 'zooming'
    confirm_zoom(gate, client)
    centered_frames(gate, 2)
    assert gate.phase == 'centering'
    centered_frames(gate, 1)
    assert gate.phase == 'locked'
    assert not gate.details()['can_lock']
    generation = gate.zoom_generation
    gate.update()
    assert gate.zoom_generation == generation


@pytest.mark.parametrize('previous_lock_confirmed', [False, True])
def test_patrol_restart_allows_another_explicit_lock_after_fresh_reconfirmation(
        serial_session, previous_lock_confirmed):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    offset_frames(gate, .02, 3, x=1000.)
    assert gate.request('lock')
    if previous_lock_confirmed:
        centered_frames(gate)
        confirm_zoom(gate, client)
        centered_frames(gate)
        assert gate.phase == 'locked'
    else:
        assert gate.phase == 'tracking' and client.zooms == [3.]
    assert gate.request('patrol')
    assert not gate.lock_requested and not gate._lock_confirmed
    assert gate.tracker.last_det is None and not gate.tracker.locked
    assert gate._centered_count == 0 and not gate.details()['can_lock']
    gate.update()
    assert client.zooms[-1] == 1.
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert client.zooms[-1] == 3.
    confirm_zoom(gate, client)
    centered_frames(gate, 2)
    assert not gate.details()['can_lock']
    centered_frames(gate, 1)
    assert gate.details()['can_lock'] and gate.request('lock')
    gate.update()
    assert client.zooms[-1] == 5.5
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.phase == 'locked' and gate._lock_confirmed


def continuity_frame(gate, client, now, *, empty=False, x=1000., y=540., continuity_ok=True, dt=.05):
    now[0] += dt
    client.state['monotonic'] = now[0]
    gate._sync_serial_attitude()
    msg = observation(gate, empty=empty)
    if not empty:
        msg.detections[0].bbox.center.position.x = x
        msg.detections[0].bbox.center.position.y = y
    gate.submit(msg, continuity_ok=continuity_ok)
    gate.tracker._tick()
    return msg


def test_short_same_target_misses_keep_lock_intent_but_never_move_or_zoom(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for index in range(3):
        continuity_frame(gate, client, now)
        assert gate.details()['can_lock'] is (index == 2)
    continuity_frame(gate, client, now, empty=True)
    assert gate.tracker.last_det is None and not gate.tracker.locked
    assert not gate._observation_fresh()
    assert gate.details()['can_lock'] and gate.request('lock')
    assert client.rates[-1] == (0., 0.) and client.zooms == [3.]
    for index in range(3):
        continuity_frame(gate, client, now, x=960.)
        if index < 2:
            assert gate.tracker.locked and client.zooms == [3.]
            continuity_frame(gate, client, now, empty=True)
            assert gate.lock_requested
            assert client.rates[-1] == (0., 0.) and client.zooms == [3.]
    assert client.zooms == [3., 5.5]
    assert gate.phase == 'zooming'  # No synthetic post-zoom confirmation.
    confirm_zoom(gate, client)
    for index in range(3):
        continuity_frame(gate, client, now, x=960., continuity_ok=False)
        assert gate.phase == ('centering' if index < 2 else 'locked')
    assert gate.phase == 'locked' and gate._lock_confirmed


def test_confirmation_memory_does_not_cancel_zoom_promotion_while_capability_is_pending(
        serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for _ in range(3):
        continuity_frame(gate, client, now, x=960.)
    client.state['zoom_max'] = None
    assert gate.request('lock')
    gate.update()
    assert gate.phase == 'waiting' and gate._zoom_target == 5.5
    gate.update()
    assert gate.lock_requested and gate._zoom_target == 5.5
    client.state['zoom_max'] = 5.5
    gate.update()
    assert gate.phase == 'zooming' and client.zooms == [3., 5.5]


def test_empty_frames_cannot_extend_three_zoom_confirmation_memory(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for _ in range(3):
        continuity_frame(gate, client, now)
    for _ in range(7):
        continuity_frame(gate, client, now, empty=True, dt=.1)
        assert gate.details()['can_lock']
    assert gate.request('lock')
    continuity_frame(gate, client, now, empty=True, dt=.11)
    assert not gate.lock_requested and not gate.details()['can_lock']
    assert client.rates[-1] == (0., 0.) and client.zooms == [3.]
    continuity_frame(gate, client, now)
    assert not gate.tracker.locked and not gate.details()['can_lock']


def test_same_confirmed_target_accumulates_real_observations_across_misses(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for index in range(3):
        continuity_frame(gate, client, now, dt=.1)
        assert gate.details()['can_lock'] is (index == 2)
        last_seen = gate._last_seen
        continuity_frame(gate, client, now, empty=True, dt=.1)
        assert gate.details()['can_lock'] is (index == 2)
        assert gate._last_seen == last_seen and gate.tracker.last_det is None
        assert client.rates[-1] == (0., 0.) and client.zooms == [3.]
    assert gate.request('lock')
    for _ in range(5):
        continuity_frame(gate, client, now, empty=True, dt=.1)
        assert gate.lock_requested and gate.details()['can_lock'] is False
        assert gate.tracker.last_det is None and client.zooms == [3.]
        assert client.rates[-1] == (0., 0.)


def test_sparse_real_observations_do_not_accumulate_outside_confirmation_window(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for _ in range(5):
        continuity_frame(gate, client, now, dt=.35)
        assert not gate.details()['can_lock'] and not gate.tracker.locked
        continuity_frame(gate, client, now, empty=True, dt=.1)
    assert not gate.request('lock')
    assert client.rates[-1] == (0., 0.) and client.zooms == [3.]


def test_short_confirmation_memory_preserves_pitch_centering_hysteresis(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for _ in range(3):
        continuity_frame(gate, client, now, x=960., y=640.)
    assert gate.request('lock')
    continuity_frame(gate, client, now, empty=True)
    continuity_frame(gate, client, now, x=960., y=595.)
    assert gate._pitch_moving and gate._centered_count == 0
    assert client.zooms == [3.]


@pytest.mark.parametrize('interrupt', ['continuity', 'video', 'patrol'])
def test_three_zoom_confirmation_memory_does_not_survive_discontinuity(
        serial_session, monkeypatch, interrupt):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for _ in range(3):
        continuity_frame(gate, client, now)
    assert gate.request('lock')
    if interrupt == 'continuity':
        continuity_frame(gate, client, now, continuity_ok=False)
    elif interrupt == 'video':
        gate.set_video_receipt(None)
    else:
        assert gate.request('patrol')
    assert not gate.lock_requested and not gate.details()['can_lock']
    assert not gate.tracker.locked


@pytest.mark.parametrize('invalid', ['predicted', 'multiple', 'nonfinite'])
def test_invalid_nonempty_boxes_cannot_use_short_confirmation_memory(
        serial_session, monkeypatch, invalid):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for _ in range(3):
        continuity_frame(gate, client, now)
    assert gate.request('lock')
    msg = observation(gate)
    if invalid == 'predicted':
        msg.detections[0].id = 'yolo_predicted'
    elif invalid == 'multiple':
        msg.detections.append(Detection2D())
    else:
        msg.detections[0].bbox.center.position.x = math.nan
    # A new receipt is required even when the ROS stamp advances.
    now[0] += .01
    gate.set_video_receipt(now[0])
    gate.submit(msg, continuity_ok=True)
    assert not gate.lock_requested and not gate.details()['can_lock']
    assert gate.tracker.last_det is None and client.rates[-1] == (0., 0.)


def test_zoom_change_rejects_old_image_even_with_new_ros_message_stamp(serial_session):
    gate, client = serial_session
    centered_frames(gate)
    old_receipt = time.monotonic()
    confirm_zoom(gate, client)
    msg = observation(gate)
    gate.set_video_receipt(old_receipt)
    gate.submit(msg)
    gate.tracker._tick()
    assert gate.tracker.last_det is None
    assert gate.tracker.det_streak == 0
    assert client.rates[-1] == (0., 0.)


def test_same_image_cannot_supply_three_center_confirmations(serial_session):
    gate, client = serial_session
    receipt = time.monotonic()
    for _ in range(4):
        msg = observation(gate)
        msg.detections[0].bbox.center.position.x = 960.
        msg.detections[0].bbox.center.position.y = 540.
        gate.set_video_receipt(receipt)
        gate.submit(msg)
        gate.tracker._tick()
    assert gate.tracker.det_streak == 1
    assert not client.zooms


def test_zoom_rejection_latches_without_automatic_resend_and_unlock_recovers(serial_session):
    gate, client = serial_session
    centered_frames(gate)
    client.state.update(zoom_error='camera rejected zoom', zoom_pending=False)
    for _ in range(5):
        gate.update()
    assert client.zooms == [3.]
    assert gate.phase == 'blocked'
    assert gate.request('unlock')
    gate.update()
    assert client.zooms == [3., 1.]


def test_lock_zoom_not_silently_clamped_to_lower_camera_maximum(serial_session):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    client.state['zoom_max'] = 5.
    assert gate.request('lock')
    gate.update()
    assert client.zooms == [3.]
    assert gate.phase == 'blocked'
    assert '5x' in gate.reason
    assert client.rates[-1] == (0., 0.)


def test_locked_camera_loss_does_not_select_a_new_identity(serial_session):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.request('lock')
    gate.update()
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.phase == 'locked'
    gate.set_video_receipt(None)
    gate.update()
    confirm_target(gate)
    gate.update()
    assert gate.phase == 'lock_lost'
    assert client.rates[-1] == (0., 0.)
    assert gate.request('unlock')
    gate.update()
    assert client.zooms[-1] == 1.


def test_unlocked_loss_waits_then_zoom_out_before_resuming_patrol(serial_session, monkeypatch):
    gate, client = serial_session
    gate.patrol_enabled = True
    centered_frames(gate)
    confirm_zoom(gate, client)
    confirm_target(gate)
    gate.submit(observation(gate, empty=True))
    assert gate.phase == 'reacquiring'
    now = time.monotonic()+2.1
    monkeypatch.setattr(control.time, 'monotonic', lambda: now)
    client.state['monotonic'] = now
    gate.set_video_receipt(now)
    gate.update()
    assert client.zooms[-1] == 1.
    assert gate.phase == 'zooming'
    assert client.rates[-1] == (0., 0.)


def test_stop_cancels_patrol_and_new_observations_cannot_restart_it(serial_session):
    gate, client = serial_session
    gate.request('patrol')
    gate.submit(observation(gate, empty=True))
    gate.update()
    gate.tracker._tick()
    assert client.rates[-1] == (0., -6.)
    assert gate.request('stop')
    confirm_target(gate)
    gate.update()
    assert gate.phase == 'idle'
    assert not gate.patrol_enabled
    assert client.rates[-1] == (0., 0.)
    assert not gate.request('unknown_action')


def test_patrol_and_unlock_ack_reason_describes_the_new_request(serial_session):
    gate, client = serial_session
    for action in ('patrol', 'unlock'):
        assert gate.request('stop')
        assert gate.reason == 'observation control stopped'
        phase, status = gate.phase, gate.status
        rates, zooms = list(client.rates), list(client.zooms)
        assert gate.request(action)
        assert gate.reason == f'{action} requested; waiting for control update'
        assert (gate.phase, gate.status) == (phase, status)
        assert client.rates == rates and client.zooms == zooms


def test_zoom_readback_rounding_does_not_reset_generation_or_prevent_lock(serial_session):
    gate, client = serial_session
    centered_frames(gate)
    client.confirm_zoom()
    client.state['zoom'] = 2.9
    gate.set_video_receipt(time.monotonic())
    gate.update()
    assert gate.tracker.zoom == pytest.approx(2.9)
    generation = gate.zoom_generation
    centered_frames(gate)
    assert gate.details()['can_lock']
    client.state['zoom'] = 3.
    gate.update()
    assert gate.zoom_generation == generation
    assert gate.details()['can_lock']


def test_patrol_waits_for_post_zoom_processed_image_and_stops_when_processing_stalls(serial_session):
    gate, client = serial_session
    gate.request('patrol')
    gate.set_video_receipt(time.monotonic())
    gate.update()
    assert gate.phase == 'waiting'
    assert not any(yaw or pitch for yaw, pitch in client.rates)
    gate.submit(observation(gate, empty=True))
    gate.update()
    assert client.rates[-1] == (0., -6.)
    count = len(client.rates)
    gate.submit(observation(gate, empty=True))
    assert len(client.rates) == count  # Blank live images do not pulse STOP.
    gate.tracker.last_frame_time = time.monotonic()-1.
    gate.set_video_receipt(time.monotonic())
    gate.update()
    assert gate.phase == 'waiting'
    assert client.rates[-1] == (0., 0.)


def test_faster_sdk_limit_is_used_at_one_zoom_but_lock_zoom_is_capped(owner, monkeypatch):
    monkeypatch.setattr(control, 'SiyiSerialGimbalClient', FakeSerialGimbal)
    gate = control.GimbalControl(owner, serial_device='/dev/fake', patrol=True)
    client = gate.driver
    try:
        gate.set_video_receipt(time.monotonic())
        gate.update()
        gate.submit(observation(gate, empty=True))
        gate.update()
        assert client.kwargs['max_rate'] == 23.
        assert client.rates[-1] == (0., -23.)
        gate.submit(observation(gate))
        assert client.rates[-1] == (0., 0.)  # Stop patrol before confirmation.
        confirm_target(gate)
        assert client.rates[-1] == (23., -23.)
        gate._zoom_target, gate.lock_requested = 5.5, True
        client.state.update(zoom_requested=5.5, zoom=5.5, zoom_confirmed=True,
                            zoom_completed_monotonic=time.monotonic())
        gate.update()
        now = [time.monotonic()]
        monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
        for _ in range(3):
            now[0] += .08
            gate.submit(observation(gate))
            gate.tracker._tick()
        assert all(abs(value) <= 6. for value in client.rates[-1])
        assert max(map(abs, client.rates[-1])) == 6.
    finally:
        gate.close()


def test_locked_target_loss_returns_to_three_and_reacquires_without_relocking(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    gate.request('lock')
    gate.update()
    confirm_zoom(gate, client)
    centered_frames(gate)
    gate.submit(observation(gate, empty=True))
    assert gate.phase == 'reacquiring'
    assert client.zooms == [3., 5.5]
    now = [time.monotonic()+2.1]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    client.state['monotonic'] = now[0]
    gate.set_video_receipt(now[0])
    gate.update()
    assert gate.phase == 'zooming'
    assert client.zooms == [3., 5.5, 3.]
    assert not gate.lock_requested and not gate._lock_confirmed and not gate._lock_lost
    assert client.rates[-1] == (0., 0.)
    gate.update()
    assert client.zooms == [3., 5.5, 3.]  # No repeated zoom requests.
    confirm_zoom(gate, client)
    gate.patrol_enabled = True
    for _ in range(4):
        now[0] += 1.
        client.state['monotonic'] = now[0]
        gate.submit(observation(gate, empty=True))
        gate.update()
        assert gate.phase == 'reacquiring'
        assert client.rates[-1] == (0., 0.)
        assert client.zooms == [3., 5.5, 3.]  # Keep the wider view at the last aim.
    for _ in range(3):
        now[0] += .01
        centered_frames(gate, 1)
    assert gate.phase == 'tracking'
    assert gate.details()['can_lock']
    assert not gate.lock_requested and not gate._lock_confirmed
    assert client.zooms == [3., 5.5, 3.]


@pytest.mark.parametrize('lost_seconds', [.2, .8, 1.8])
def test_confirmed_lock_stays_reacquiring_until_three_new_frames(serial_session, monkeypatch, lost_seconds):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.request('lock')
    gate.update()
    confirm_zoom(gate, client)
    centered_frames(gate)
    confirmed_at, generation = gate._last_seen, gate.zoom_generation
    now = [confirmed_at+.01]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    gate.submit(observation(gate, empty=True))
    for index in range(3):
        now[0] = confirmed_at+lost_seconds+index*.01
        client.state['monotonic'] = now[0]
        gate._sync_serial_attitude()
        centered_frames(gate, 1)
        assert gate.phase == ('locked' if index == 2 else 'reacquiring')
        assert gate.tracker.locked is (index == 2)
        assert gate.lock_requested and gate._lock_confirmed
        assert gate.zoom_generation == generation and client.zooms == [3., 5.5]
        if index < 2:
            assert gate._last_seen == confirmed_at
            assert client.rates[-1] == (0., 0.)
    assert gate._last_seen > confirmed_at


@pytest.mark.parametrize('late_third_frame, frame_age', [(False, 0.), (True, 0.), (True, .1)])
def test_unconfirmed_recovery_frames_cannot_extend_locked_loss_deadline(serial_session, monkeypatch,
                                                                    late_third_frame, frame_age):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.request('lock')
    gate.update()
    confirm_zoom(gate, client)
    centered_frames(gate)
    confirmed_at = gate._last_seen
    now = [confirmed_at+.01]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    gate.submit(observation(gate, empty=True))
    arrivals = (1.8, 1.9, 2.05) if late_third_frame else (.4, .8, 1.2, 1.6, 2.05)
    for elapsed in arrivals:
        now[0] = confirmed_at+elapsed
        client.state['monotonic'] = now[0]
        gate._sync_serial_attitude()
        if frame_age and elapsed >= 2.:
            message = observation(gate)
            message.detections[0].bbox.center.position.x = 960.
            message.detections[0].bbox.center.position.y = 540.
            gate.set_video_receipt(now[0]-frame_age)
            gate.submit(message)
            gate.tracker._tick()
        else:
            centered_frames(gate, 1)
        if not late_third_frame and elapsed < 2.:
            now[0] += .01
            gate.submit(observation(gate, empty=True))
    assert gate.phase == 'zooming'
    assert client.zooms == [3., 5.5, 3.]
    assert not gate.lock_requested and not gate._lock_confirmed
    assert gate._lock_recovery and not gate.tracker.locked


def test_details_reports_stable_zoom_completion_cutoff_for_result_rejection(serial_session):
    gate, client = serial_session
    assert control.GimbalControl(None).details()['zoom_completed_monotonic'] is None
    before = gate.details()['zoom_completed_monotonic']
    assert math.isfinite(before)
    centered_frames(gate)
    assert gate.details()['zoom_completed_monotonic'] == before
    confirm_zoom(gate, client)
    completed = gate.details()['zoom_completed_monotonic']
    assert completed > before
    gate.update()
    assert gate.details()['zoom_completed_monotonic'] == completed


@pytest.mark.parametrize('action', ['stop', 'patrol', 'unlock'])
def test_operator_action_exits_three_zoom_lock_recovery(serial_session, monkeypatch, action):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    now = [time.monotonic()+2.1]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    client.state['monotonic'] = now[0]
    gate.submit(observation(gate, empty=True))
    gate.update()
    assert client.zooms[-1] == 3.
    confirm_zoom(gate, client)
    assert gate.request(action)
    now[0] += .01
    gate.submit(observation(gate, empty=True))
    gate.update()
    assert not gate._lock_recovery
    if action == 'stop':
        assert gate.phase == 'idle'
        assert client.rates[-1] == (0., 0.)
    else:
        assert client.zooms[-1] == 1.


def test_three_zoom_lock_recovery_failure_stops_without_retry_storm(serial_session, monkeypatch):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    now = time.monotonic()+2.1
    monkeypatch.setattr(control.time, 'monotonic', lambda: now)
    client.state['monotonic'] = now
    gate.submit(observation(gate, empty=True))
    client.state.update(zoom_error='camera rejected zoom', zoom_pending=False)
    for _ in range(5):
        gate.update()
    assert client.zooms == [3., 5.5, 3.]
    assert gate.phase == 'blocked'
    assert client.rates[-1] == (0., 0.)
    assert not gate.lock_requested


def offset_frames(gate, pitch_fraction, count=1, *, x=1200.):
    """Pitch error is a fraction of the full image height, not half-height."""
    for _ in range(count):
        msg = observation(gate)
        msg.detections[0].bbox.center.position.x = x
        msg.detections[0].bbox.center.position.y = 540.+1080.*pitch_fraction
        gate.submit(msg)
        gate.tracker._tick()


def test_serial_pitch_hysteresis_holds_small_changes_and_preserves_yaw(serial_session):
    gate, client = serial_session
    offset_frames(gate, .08, 3)
    assert client.rates[-1][1] < 0.
    for fraction in (.035, .05, -.05):
        offset_frames(gate, fraction)
        assert client.rates[-1][1] == 0.
        assert client.rates[-1][0] > 0.
    offset_frames(gate, -.08)
    assert client.rates[-1][1] > 0.
    offset_frames(gate, -.05)
    assert client.rates[-1][1] > 0.  # Moving state persists until the stop band.
    offset_frames(gate, -.035)
    assert client.rates[-1][1] == 0.


def test_serial_pitch_hold_band_also_allows_zoom_center_confirmation(serial_session):
    gate, client = serial_session
    offset_frames(gate, .05, 3, x=960.)
    assert client.zooms == [3.]
    assert client.rates[-1] == (0., 0.)
    confirm_zoom(gate, client)
    offset_frames(gate, -.05, 3, x=960.)
    assert gate.request('lock')
    gate.update()
    assert client.zooms == [3., 5.5]


@pytest.mark.parametrize('zoom', [3., 5.5])
def test_serial_near_pitch_pulse_expires_between_tracker_ticks_and_dwells(
        serial_session, monkeypatch, zoom):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    if zoom == 5.5:
        centered_frames(gate)
        assert gate.request('lock')
        gate.update()
        confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    # At 5.5x both directions require three receipts over at least 150 ms.
    for _ in range(3):
        now[0] += .08 if zoom == 5.5 else .001
        offset_frames(gate, .08)
    assert client.rates[-1][1] == -6.
    yaw = client.rates[-1][0]
    assert yaw > 0.
    monkeypatch.setattr(gate.executor, 'spin_once', lambda **kw: None)
    now[0] += .06
    gate.update()  # No tracker callback: the app's update still ends the pulse.
    assert client.rates[-1] == (yaw, 0.)
    now[0] += .10
    offset_frames(gate, .08)
    assert client.rates[-1][1] == 0.
    now[0] += .21 if zoom == 5.5 else .11
    client.state['monotonic'] = now[0]
    gate._sync_serial_attitude()
    offset_frames(gate, .08)
    assert client.rates[-1][1] == -6.
    gate.set_video_receipt(None)
    gate.update()
    assert client.rates[-1] == (0., 0.)


def test_serial_high_zoom_far_pitch_is_not_pulsed(serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    offset_frames(gate, .20, 3)
    assert client.rates[-1][1] < 0.
    expected = client.rates[-1]
    now = time.monotonic()+.08
    monkeypatch.setattr(control.time, 'monotonic', lambda: now)
    monkeypatch.setattr(gate.executor, 'spin_once', lambda **kw: None)
    gate.update()
    assert client.rates[-1] == expected


@pytest.mark.parametrize('change', ['reverse', 'late_update'])
def test_serial_pitch_must_dwell_before_reversing_or_restarting_late_pulse(
        serial_session, monkeypatch, change):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(gate.executor, 'spin_once', lambda **kw: None)
    for _ in range(3):
        now[0] += .001
        offset_frames(gate, .08)
    assert client.rates[-1][1] == -6.
    now[0] += .01 if change == 'reverse' else .31
    if change == 'reverse':
        offset_frames(gate, -.08)
    else:
        gate.update()
    assert client.rates[-1][1] == 0.
    now[0] += .01
    offset_frames(gate, -.08 if change == 'reverse' else .08)
    assert client.rates[-1][1] == 0.


def enter_lock_zoom(gate, client):
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.request('lock')
    gate.update()
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.phase == 'locked'


def timed_offset(gate, client, now, x, y, *, dt=.08, tick=True):
    now[0] += dt
    client.state['monotonic'] = now[0]
    gate._sync_serial_attitude()
    msg = observation(gate)
    msg.detections[0].bbox.center.position.x = 960.+1920.*x
    msg.detections[0].bbox.center.position.y = 540.+1080.*y
    gate.submit(msg)
    if tick:
        gate.tracker._tick()
    return msg


def test_lock_zoom_holds_two_seconds_of_both_axis_boundary_noise(serial_session, monkeypatch):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    for index in range(50):
        error = (.039, .05, .061, .05, -.061, -.05)[index % 6]
        timed_offset(gate, client, now, error, -error, dt=.04)
        assert client.rates[-1] == (0., 0.)
    assert gate.phase == 'locked'


def test_lock_zoom_requires_three_new_frames_and_elapsed_receipt_time(serial_session, monkeypatch):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    msg = timed_offset(gate, client, now, .08, .08, dt=.01)
    for _ in range(5):
        msg.header.stamp = gate.tracker.get_clock().now().to_msg()
        gate.submit(msg)  # Same camera receipt, despite newer ROS timestamps.
        gate.tracker._tick()
    assert client.rates[-1] == (0., 0.)
    for _ in range(2):
        timed_offset(gate, client, now, .08, .08, dt=.03)
    assert client.rates[-1] == (0., 0.)  # Three frames spanning only 60 ms.
    timed_offset(gate, client, now, .08, .08, dt=.10)
    assert client.rates[-1] == (6., -6.)
    timed_offset(gate, client, now, -.08, -.08, dt=.01)
    assert client.rates[-1] == (0., 0.)
    for _ in range(2):
        timed_offset(gate, client, now, -.08, -.08, dt=.08)
        assert client.rates[-1] == (0., 0.)  # The reversal also waits out the dwell.
    timed_offset(gate, client, now, -.08, -.08, dt=.20)
    assert client.rates[-1] == (-6., 6.)


def test_lock_zoom_expiry_never_resurrects_axis_that_new_observation_holds(serial_session, monkeypatch):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(gate.executor, 'spin_once', lambda **kw: None)
    for _ in range(3):
        timed_offset(gate, client, now, .08, .08)
    assert client.rates[-1] == (6., -6.)
    timed_offset(gate, client, now, .03, .08, dt=.06, tick=False)
    count = len(client.rates)
    gate.update()
    assert client.rates[count:] == [(0., 0.)]


def test_lock_zoom_large_error_remains_continuous_but_bounded(serial_session, monkeypatch):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    now = [time.monotonic()]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(gate.executor, 'spin_once', lambda **kw: None)
    for _ in range(3):
        timed_offset(gate, client, now, .25, -.25)
    assert all(0. < abs(value) <= 6. for value in client.rates[-1])
    now[0] += .08
    count = len(client.rates)
    gate.update()
    assert len(client.rates) == count  # No near-center pulse expiry.


def test_patrol_initial_candidate_stops_both_axes_and_resume_realigns(serial_session, monkeypatch):
    gate, client = serial_session
    assert gate.request('patrol')
    for _ in range(3):
        patrol_pose(gate, client, 30., -10.)
    assert client.rates[-1] == (6., 0.)
    gate.submit(observation(gate))
    assert client.rates[-1] == (0., 0.)  # First candidate, not three-frame lock.
    assert not gate.tracker.locked
    assert gate.details()['patrol_step'] == 'align'
    gate.submit(observation(gate, empty=True))
    now = time.monotonic()+2.1
    monkeypatch.setattr(control.time, 'monotonic', lambda: now)
    assert patrol_pose(gate, client, 30., 2.) == (0., -6.)
    assert gate.details()['patrol_row'] == 0
    assert gate.details()['patrol_step'] == 'align'
    gate.set_video_receipt(None)
    gate.update()
    assert client.rates[-1] == (0., 0.)
    assert gate.details()['patrol_row'] == 0


def test_two_row_patrol_commands_are_finite_bounded_and_slow_near_row_end(owner, monkeypatch):
    monkeypatch.setattr(control, 'SiyiSerialGimbalClient', FakeSerialGimbal)
    gate = control.GimbalControl(owner, serial_device='/dev/fake', patrol=True)
    client = gate.driver
    try:
        gate.set_video_receipt(time.monotonic())
        gate.update()
        assert patrol_pose(gate, client, 0., 0.) == (0., -23.)
        assert patrol_pose(gate, client, 0., -6.) == (0., -6.)
        for _ in range(3):
            patrol_pose(gate, client, 0., -10.)
        assert client.rates[-1] == (23., 0.)
        assert patrol_pose(gate, client, 112., -10.) == (6., 0.)
        assert patrol_pose(gate, client, 120., -10.) == (0., 0.)
        for _ in range(4):
            gate._on_rate(control.Vector3())
            assert gate.details()['patrol_row'] == 1  # No repeated endpoint toggle.
            assert client.rates[-1] == (0., 23.)
        assert patrol_pose(gate, client, 120., 10.) == (0., 6.)
        for _ in range(3):
            patrol_pose(gate, client, 120., 15.)
        assert client.rates[-1] == (-23., 0.)
        assert patrol_pose(gate, client, -112., 15.) == (-6., 0.)
        assert patrol_pose(gate, client, -120., 15.) == (0., 0.)
        assert gate.details()['patrol_target_pitch'] == -10.
        assert all(math.isfinite(rate) and abs(rate) <= 23.
                   for pair in client.rates for rate in pair)
        details = gate.details()
        assert (details['yaw_deg'], details['pitch_deg']) == (-120., 15.)
        assert (details['command_yaw'], details['command_pitch']) == client.rates[-1]
        assert details['rate_units'] == 'siyi_sdk'
    finally:
        gate.close()


def test_details_reports_uninitialized_angles_as_json_null(serial_session):
    gate, client = serial_session
    client.state.update(yaw=math.nan, pitch=-math.inf, ready=False)
    details = gate.details()
    assert details['yaw_deg'] is None and details['pitch_deg'] is None
    json.dumps(details, allow_nan=False)


@pytest.mark.parametrize('loss', ['empty', 'camera', 'stale_observation'])
def test_pending_three_zoom_lock_loss_cancels_request_and_allows_new_tracking(
        serial_session, monkeypatch, loss):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    offset_frames(gate, .08, 3)
    assert gate.phase == 'tracking'
    assert gate.request('lock')
    gate.update()
    assert client.zooms == [3.]  # Target is not centered; 5.5x not requested yet.
    if loss == 'empty':
        gate.submit(observation(gate, empty=True))
    elif loss == 'camera':
        gate.set_video_receipt(None)
    else:
        now = [time.monotonic()+.6]
        monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
        client.state['monotonic'] = now[0]
        gate.set_video_receipt(now[0])
    gate.update()
    assert not gate.lock_requested
    assert not gate._lock_lost
    assert client.rates[-1] == (0., 0.)
    assert 'pending lock cancelled' in gate.reason
    if loss == 'stale_observation':
        for _ in range(3):
            now[0] += .01
            offset_frames(gate, -.08)
    else:
        offset_frames(gate, -.08, 3)
    assert gate.phase == 'tracking'
    assert client.rates[-1][1] > 0.
    assert not gate.lock_requested
    assert gate.details()['can_lock']  # A new explicit request is required.


def test_unconfirmed_five_point_five_view_waits_then_returns_to_three_not_lock_lost(
        serial_session, monkeypatch):
    gate, client = serial_session
    centered_frames(gate)
    confirm_zoom(gate, client)
    centered_frames(gate)
    assert gate.request('lock')
    gate.update()
    confirm_zoom(gate, client)
    gate.set_video_receipt(time.monotonic())
    gate.update()
    assert gate.lock_requested  # New zoom's initial image/processing wait is expected.
    assert not gate._lock_confirmed
    gate.submit(observation(gate, empty=True))
    assert gate.lock_requested
    assert client.zooms == [3., 5.5]  # First blank magnified frame cannot cause zoom cycling.
    now = [time.monotonic()+2.1]
    monkeypatch.setattr(control.time, 'monotonic', lambda: now[0])
    client.state['monotonic'] = now[0]
    gate.set_video_receipt(now[0])
    gate.update()
    assert not gate.lock_requested
    assert not gate._lock_lost
    assert client.zooms[-1] == 3.
    confirm_zoom(gate, client)
    for _ in range(3):
        now[0] += .01
        offset_frames(gate, .08)
    assert gate.phase == 'tracking'


@pytest.mark.parametrize('active', ['locked', 'zooming', 'patrol'])
def test_serial_reconnect_invalidates_actions_and_never_resumes_without_new_patrol(serial_session, active):
    gate, client = serial_session
    if active == 'locked':
        enter_lock_zoom(gate, client)
    elif active == 'zooming':
        centered_frames(gate)
        assert gate.phase == 'zooming'
    else:
        assert gate.request('patrol')
        gate.submit(observation(gate, empty=True))
        gate.update()
        assert gate.phase == 'patrolling'
    generation = gate.zoom_generation
    client.state.update(connected=False, connection_generation=2, ready=False,
                        telemetry_ready=False, monotonic=None, zoom=None,
                        zoom_confirmed=False, zoom_requested=None, zoom_pending=False,
                        rate_active=False, stop_pending=True, reason='serial transport error')
    gate.update()
    assert gate.zoom_generation > generation
    assert not gate._workflow_enabled and gate.details()['resume_required']
    assert not gate.lock_requested and not gate._lock_confirmed and not gate.patrol_enabled
    assert gate.tracker.last_det is None and gate.tracker.current_att is None
    assert gate._last_seen is gate._zoom_seen is None and not gate._zoom_sent
    assert not gate.request('patrol') and not gate.request('unlock') and not gate.request('lock')
    sent = len(client.rates), len(client.zooms)
    for _ in range(3):
        gate.submit(observation(gate))
        gate.update()
    assert sent == (len(client.rates), len(client.zooms))

    client.state.update(connected=True, connection_generation=3, stop_pending=False)
    gate.update()
    assert gate.phase == 'waiting' and not gate.request('patrol')
    client.state.update(ready=True, telemetry_ready=True, zoom=5.5, zoom_confirmed=True,
                        monotonic=time.monotonic(), reason='fresh gimbal telemetry')
    for _ in range(3):
        gate.submit(observation(gate))
        gate.update()
    assert gate.phase == 'idle' and gate.details()['resume_required']
    assert sent == (len(client.rates), len(client.zooms))  # No zoom restoration or motion replay.
    assert not gate.request('unlock') and not gate.request('lock')
    assert gate.request('patrol')
    assert not gate.details()['resume_required']
    gate.set_video_receipt(time.monotonic())
    gate.update()
    assert client.zooms[-1] == 1. and gate.phase == 'zooming'
    assert client.rates[-1] == (0., 0.)


@pytest.mark.parametrize('entry', ['details', 'submit', 'request'])
def test_fast_serial_session_change_cannot_reuse_lock_between_update_ticks(serial_session, entry):
    gate, client = serial_session
    enter_lock_zoom(gate, client)
    old_generation = gate.zoom_generation
    client.state.update(connection_generation=3, monotonic=time.monotonic())
    if entry == 'details':
        state = gate.details()
        assert not state['lock_requested'] and not state['can_lock']
    elif entry == 'submit':
        gate.submit(observation(gate))
    else:
        assert not gate.request('lock')
    assert gate.zoom_generation > old_generation
    assert not gate.lock_requested and not gate._workflow_enabled
    assert gate.tracker.last_det is None and gate._zoom_seen is None


@pytest.mark.parametrize('already_reconnected', [False, True])
def test_serial_absent_at_start_discards_startup_patrol(owner, monkeypatch, already_reconnected):
    def missing(*args, **kwargs):
        client = FakeSerialGimbal(*args, **kwargs)
        client.state.update(connected=already_reconnected, connection_generation=int(already_reconnected),
                            reconnect_required=already_reconnected, ready=False,
                            telemetry_ready=False, monotonic=None, zoom=None,
                            zoom_confirmed=False, reason='serial transport error')
        return client
    monkeypatch.setattr(control, 'SiyiSerialGimbalClient', missing)
    gate = control.GimbalControl(owner, serial_device='/dev/fake', patrol=True)
    try:
        assert gate.status == 'waiting' and not gate.patrol_enabled
        assert gate.details()['resume_required'] and not gate._workflow_enabled
        assert not gate.request('patrol')
        gate.driver.state.update(connected=True, connection_generation=1, ready=True,
                                 telemetry_ready=True, zoom=1., zoom_confirmed=True,
                                 monotonic=time.monotonic())
        gate.submit(observation(gate))
        gate.update()
        assert gate.phase == 'idle' and not gate.driver.rates and not gate.driver.zooms
        assert gate.request('patrol')
    finally:
        gate.close()
