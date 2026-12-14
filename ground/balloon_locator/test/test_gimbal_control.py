"""Gimbal commands require current observations; fake UDP never touches hardware."""
import signal
import struct
import time
from types import SimpleNamespace

import pytest
import rclpy
from geometry_msgs.msg import Vector3, Vector3Stamped
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import Float32
from vision_msgs.msg import Detection2D, Detection2DArray

from balloon_locator.gimbal_tracker_node import GimbalTrackerNode
from balloon_locator.siyi_gimbal_node import SiyiGimbalNode
from balloon_locator import siyi_protocol as sp


@pytest.mark.parametrize('signum', (signal.SIGINT, signal.SIGTERM))
@pytest.mark.parametrize('entry', ['gimbal_tracker_node', 'balloon_locator_node', 'gazebo_bridge', 'balloon_detector_node'])
def test_shutdown_finishes_callback_and_restores_handlers(monkeypatch, signum, entry):
    from importlib import import_module
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    before = signal.getsignal(signum)
    calls = []
    destroy = Node.destroy_node

    def check_destroy(self):
        try:
            assert rclpy.ok()
            assert self.executor is None
            assert not rclpy.get_global_executor().get_nodes()
            calls.append('destroy')
        finally:
            destroy(self)

    def receive(self, timeout_sec=None):
        assert timeout_sec is not None and not calls
        signal.raise_signal(signum)
        assert rclpy.ok()
        calls.append('callback')

    monkeypatch.setattr(SingleThreadedExecutor, 'spin_once', receive)
    monkeypatch.setattr(Node, 'destroy_node', check_destroy)
    args = ['--ros-args', '-p', 'use_sim_time:=true']
    if entry == 'balloon_locator_node':
        args += ['-p', 'pose_source:=tf']
    import_module('balloon_locator.' + entry).main(args=args)
    assert calls == ['callback', 'destroy'] and not rclpy.ok()
    assert signal.getsignal(signum) == before


def test_shutdown_restores_context_and_signals_after_destroy_error():
    from rclpy.node import Node
    from balloon_locator.ros_utils import spin_node

    class BrokenCleanup(Node):
        def destroy_node(self):
            super().destroy_node()
            raise RuntimeError('cleanup error')

    def factory():
        node = BrokenCleanup('cleanup_test')
        signal.raise_signal(signal.SIGTERM)
        return node

    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(RuntimeError, match='cleanup error'):
        spin_node(factory, args=[])
    assert not rclpy.ok()
    assert signal.getsignal(signal.SIGTERM) == before


def ack_frame(command, data, seq=7):
    frame = bytearray(sp.build_frame(command, data, seq=seq))
    frame[2] = 2  # SDK CTRL bit 1 marks an ACK, independently of request SEQ.
    frame[-2:] = struct.pack('<H', sp.crc16_xmodem(frame[:-2]))
    return bytes(frame)


@pytest.fixture
def driver(monkeypatch):
    sent, queued, attitudes, zooms = [], [], [], []
    def receive(_):
        if queued:
            return queued.pop(0)
        raise BlockingIOError
    sock = SimpleNamespace(setblocking=lambda _: None, close=lambda: None,
        sendto=lambda frame, addr: sent.append(sp.parse_frame(frame)) or len(frame),
        recvfrom=receive)
    monkeypatch.setattr('balloon_locator.siyi_gimbal_node.socket.socket', lambda *a: sock)
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = SiyiGimbalNode()
    node.get_clock().set_ros_time_override(Time(nanoseconds=2000000000))
    node.pub_att = SimpleNamespace(publish=attitudes.append)
    node.pub_zoom = SimpleNamespace(publish=zooms.append)
    try:
        yield node, sent, queued, attitudes, zooms
    finally:
        node.sock.close()
        node.destroy_node()
        rclpy.shutdown()


def test_driver_default_disables_all_motion_but_keeps_telemetry(driver):
    node, sent, _, _, _ = driver
    node._on_rate(Vector3(x=10.))
    node._on_zoom(Float32(data=2.))
    assert not node._on_center(None, SimpleNamespace()).success
    # Includes the shutdown stop path and lower-level callers.
    for command in (sp.CMD_ROTATE, sp.CMD_CENTER, sp.CMD_MANUAL_ZOOM,
                    sp.CMD_ABSOLUTE_ZOOM):
        assert not node._send(command, b'\x00\x00')
    node._poll()
    assert [frame.cmd_id for frame in sent] == [sp.CMD_ATTITUDE]


@pytest.mark.parametrize('name, value', [
    ('ip', '192.168.144.99'), ('port', 37261), ('poll_hz', 25.),
    ('cmd_timeout_sec', .05), ('attitude_latency_sec', .2),
])
def test_driver_cached_configuration_rejects_runtime_changes(driver, name, value):
    node, _, _, _, _ = driver
    before = node.get_parameter(name).value
    result = node.set_parameters([Parameter(name, value=value)])[0]
    assert not result.successful
    assert node.get_parameter(name).value == before
    assert node.addr == ('192.168.144.25', 37260)
    assert node.cmd_timeout == .3 and node.latency == 0.
    assert sorted(timer.timer_period_ns for timer in node.timers) == [50_000_000, 500_000_000]


def test_driver_startup_overrides_configure_actual_endpoint_and_timing(driver):
    # The fixture replaces UDP; no executor or real camera is involved.
    node = SiyiGimbalNode(cli_args=['--ros-args', '-r', '__node:=startup_gimbal_test'],
        parameter_overrides=[Parameter(name, value=value) for name, value in (
            ('ip', '192.168.144.99'), ('port', 37261), ('poll_hz', 25.),
            ('cmd_timeout_sec', .05), ('attitude_latency_sec', .2))])
    try:
        assert node.addr == ('192.168.144.99', 37261)
        assert node.cmd_timeout == .05 and node.latency == .2
        assert sorted(timer.timer_period_ns for timer in node.timers) == [40_000_000, 500_000_000]
        assert not node.enable_control
    finally:
        node.destroy_node()


@pytest.mark.parametrize('payload', [bytes([2, 0, 99]), bytes([1, 10]), bytes([2, 255])])
def test_driver_invalid_zoom_reply_never_updates_optics_and_valid_retry_recovers(driver, payload):
    node, _, queued, _, zooms = driver
    node._send(sp.CMD_CURRENT_ZOOM)
    queued.append((ack_frame(sp.CMD_CURRENT_ZOOM, payload, seq=7), node.addr))
    node._poll()
    assert not zooms
    queued.append((ack_frame(sp.CMD_CURRENT_ZOOM, bytes([2, 0]), seq=8), node.addr))
    node._poll()
    assert len(zooms) == 1 and zooms[0].data == 2.


def test_driver_rejects_duplicate_ack_without_requiring_request_seq_echo(driver):
    node, sent, queued, attitudes, _ = driver
    node._poll()
    assert sent[-1].seq != 7
    response = ack_frame(sp.CMD_ATTITUDE, struct.pack('<hhhhhh', 10, 20, 30, 0, 0, 0))
    queued.append((response, node.addr))
    node._poll()
    assert len(attitudes) == 1
    for _ in range(3):
        queued.append((response, node.addr))
        node._poll()
    assert len(attitudes) == 1


def test_repeated_poll_does_not_extend_request_or_retimestamp_reply(driver, monkeypatch):
    node, sent, queued, attitudes, _ = driver
    now = [100.]
    monkeypatch.setattr('balloon_locator.siyi_gimbal_node.time.monotonic', lambda: now[0])
    node._poll()
    node.get_clock().set_ros_time_override(Time(nanoseconds=2200000000))
    now[0] = 100.2
    node._poll()
    assert len(sent) == 1
    queued.append((ack_frame(sp.CMD_ATTITUDE, bytes(12)), node.addr))
    node._poll()
    assert attitudes[0].header.stamp.sec == 2
    assert attitudes[0].header.stamp.nanosec == 0
    # A new sequence with the same values is valid: a stationary camera is normal.
    queued.append((ack_frame(sp.CMD_ATTITUDE, bytes(12), seq=8), node.addr))
    now[0] = 100.6
    node._poll()
    assert len(attitudes) == 1  # No repeated poll could extend the second request.


def test_reply_history_rejects_interleaved_duplicates_but_allows_counter_wrap(driver):
    node, _, queued, attitudes, _ = driver
    node._poll()
    for seq in (65535, 0, 65535, 1, 0):
        queued.append((ack_frame(sp.CMD_ATTITUDE, bytes(12), seq=seq), node.addr))
        node._poll()
    assert len(attitudes) == 3


@pytest.mark.parametrize('fault', ['not_ack', 'six_bytes', 'unsolicited', 'expired'])
def test_driver_rejects_unverified_attitude(driver, fault):
    node, _, queued, attitudes, _ = driver
    data = struct.pack('<hhhhhh', 10, 20, 30, 0, 0, 0)
    if fault != 'unsolicited':
        node._poll()
    if fault == 'expired':
        sent_at, stamp = node._pending_requests[sp.CMD_ATTITUDE]
        node._pending_requests[sp.CMD_ATTITUDE] = (sent_at - 1., stamp)
    if fault == 'six_bytes':
        data = data[:6]
    response = (sp.build_frame(sp.CMD_ATTITUDE, data, seq=7) if fault == 'not_ack'
                else ack_frame(sp.CMD_ATTITUDE, data))
    queued.append((response, node.addr))
    node._poll()
    assert not attitudes


def test_driver_poll_is_bounded_even_with_continuous_datagrams(driver):
    node, _, _, _, _ = driver
    calls = []
    def flooding(_):
        calls.append(1)
        assert len(calls) <= 64, 'unbounded receive loop starves the watchdog'
        return b'invalid', ('203.0.113.5', 37260)
    node.sock.recvfrom = flooding
    node._poll()
    assert 0 < len(calls) <= 32


def test_queued_unsolicited_reply_cannot_attach_to_new_request(driver):
    node, sent, queued, attitudes, _ = driver
    queued.extend([(b'invalid', ('203.0.113.5', 37260))] * 32)
    queued.append((ack_frame(sp.CMD_ATTITUDE, bytes(12)), node.addr))
    node._poll()
    assert not sent
    node._poll()
    assert not attitudes
    assert len(sent) == 1


def test_no_search_hardware_tracking_requires_attitude_and_recovers(tracker):
    node, commands = tracker
    assert all(result.successful for result in node.set_parameters([
        Parameter('require_attitude', value=True), Parameter('lock_confirm_frames', value=1)]))
    assert not node.get_parameter('enable_search').value
    node._on_det(detection(2.))
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    node._on_att(attitude())
    node.get_clock().set_ros_time_override(Time(nanoseconds=2010000000))
    node._on_det(detection(2.01))
    node._tick()
    assert commands[-1].x > 0.
    node.last_att_time = time.monotonic() - 2.
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    node.get_clock().set_ros_time_override(Time(nanoseconds=2100000000))
    node._on_att(attitude(2.1))
    node._on_det(detection(2.1))
    node._tick()
    assert commands[-1].x > 0.


@pytest.mark.parametrize('search', [False, True])
def test_hardware_requires_confirmed_detections_before_steering(tracker, search):
    node, commands = tracker
    locks = []
    node.pub_locked = SimpleNamespace(publish=locks.append)
    assert all(result.successful for result in node.set_parameters([
        Parameter('require_attitude', value=True), Parameter('enable_search', value=search)]))
    node._on_att(attitude())
    for index in range(3):
        stamp = 2. + index * .01
        node.get_clock().set_ros_time_override(Time(nanoseconds=round(stamp * 1e9)))
        node._on_det(detection(stamp))
        node._tick()
        assert (commands[-1].x != 0.) is (index == 2)
        assert node.locked is (index == 2)
        assert locks[-1].data is (index == 2)
    node.get_clock().set_ros_time_override(Time(nanoseconds=2100000000))
    node._on_det(empty_detection(2.1))
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    if not search:
        node.get_clock().set_ros_time_override(Time(nanoseconds=2200000000))
        node._on_det(detection(2.2))
        node._tick()
        assert commands[-1].x == commands[-1].y == 0.
        assert not node.locked


@pytest.mark.parametrize('loss', ['empty', 'invalid', 'gap'])
def test_hardware_loss_between_control_ticks_still_requires_reconfirmation(tracker, loss):
    node, commands = tracker
    node.set_parameters([Parameter('require_attitude', value=True)])
    node._on_att(attitude())
    for stamp in (2., 2.01, 2.02):
        node.get_clock().set_ros_time_override(Time(nanoseconds=round(stamp * 1e9)))
        node._on_det(detection(stamp))
    node._tick()
    assert commands[-1].x > 0.
    node.get_clock().set_ros_time_override(Time(nanoseconds=2100000000))
    if loss == 'empty':
        node._on_det(empty_detection(2.1))
    elif loss == 'invalid':
        node._on_det(detection(2.1, float('nan')))
    # Deliberately no control tick between the loss and the first new candidate.
    stamp = 3. if loss == 'gap' else 2.2
    node.get_clock().set_ros_time_override(Time(nanoseconds=round(stamp * 1e9)))
    node._on_att(attitude(stamp))
    node._on_det(detection(stamp))
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert not node.locked


@pytest.mark.parametrize('mode,stream', [('plain','image'), ('hardware','image'),
    ('hardware','attitude'), ('search','image'), ('search','attitude')])
def test_small_clock_lead_waits_without_losing_confirmed_target(tracker, mode, stream):
    node, commands = tracker
    locks = []
    node.pub_locked = SimpleNamespace(publish=locks.append)
    assert all(result.successful for result in node.set_parameters([
        Parameter('require_attitude', value=mode == 'hardware'),
        Parameter('enable_search', value=mode == 'search')]))
    for stamp in (2., 2.01, 2.02):
        node.get_clock().set_ros_time_override(Time(nanoseconds=round(stamp * 1e9)))
        node._on_att(attitude(stamp))
        node._on_det(detection(stamp))
    node._tick()
    assert node.locked and commands[-1].x > 0.
    if stream == 'image':
        node._on_det(detection(2.025))
    else:
        node._on_att(attitude(2.025))
    confirmed_frames = node.det_streak
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert not node.active and not locks[-1].data
    assert node.locked and node.det_streak == confirmed_frames
    node.get_clock().set_ros_time_override(Time(nanoseconds=2026000000))
    node._tick()  # No replacement image or another three-frame confirmation.
    assert node.active and node.locked and node.det_streak == confirmed_frames
    assert commands[-1].x > 0.


@pytest.mark.parametrize('search', [False, True])
@pytest.mark.parametrize('fault', ['image_wall', 'attitude_wall', 'image_age',
                                  'attitude_age', 'missing_attitude'])
def test_clock_lead_does_not_hide_stale_or_missing_feedback(tracker, search, fault):
    node, commands = tracker
    assert all(result.successful for result in node.set_parameters([
        Parameter('require_attitude', value=True), Parameter('enable_search', value=search)]))
    node._on_att(attitude(2.005))
    node._on_det(detection(2.005))
    node.locked = True
    node.det_streak = 3
    if fault == 'image_wall':
        node.last_frame_time = time.monotonic() - 2.
    elif fault == 'attitude_wall':
        node.last_att_time = time.monotonic() - 2.
    elif fault == 'image_age':
        node.last_stamp = 1.
    elif fault == 'attitude_age':
        node.last_att_stamp = 1.
    else:
        node.current_att = None
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert not node.active and not node.locked and node.det_streak == 0


def test_plain_tracker_clock_wait_expires_on_wall_time(tracker):
    node, commands = tracker
    node._on_det(detection(2.005))
    node.last_frame_time = time.monotonic() - 2.
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert not node.active and not node.locked and node.det_streak == 0


@pytest.fixture
def tracker():
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true'])
    node = GimbalTrackerNode()
    commands = []
    node.pub = SimpleNamespace(publish=commands.append)
    node.get_clock().set_ros_time_override(Time(nanoseconds=2000000000))
    try:
        yield node, commands
    finally:
        node.destroy_node()
        rclpy.shutdown()


def detection(stamp, x=1200., y=540.):
    msg = Detection2DArray()
    msg.header.stamp = Time(nanoseconds=round(stamp * 1e9)).to_msg()
    det = Detection2D()
    det.bbox.center.position.x = x
    det.bbox.center.position.y = y
    msg.detections = [det]
    return msg


@pytest.mark.parametrize('stamp,x', [(1.,1200.), (3.,1200.), (2.100000001,1200.), (2.,float('nan'))])
def test_tracker_ignores_stale_future_and_nonfinite_detection(tracker, stamp, x):
    node, commands = tracker
    node._on_det(detection(stamp, x))
    node._tick()
    assert not commands


def test_tracker_replay_does_not_reverse_command(tracker):
    node, commands = tracker
    node._on_det(detection(2.))
    node._tick()
    assert commands[-1].x > 0
    node._on_det(detection(1.9, 100.))
    node._tick()
    assert commands[-1].x > 0


@pytest.mark.parametrize('key,value',[('image_width',1280.),('image_height',720.)])
def test_tracker_geometry_change_requires_restart_without_false_steer(tracker,key,value):
    node,commands=tracker
    before=node.get_parameter(key).value
    node._on_det(detection(2.,960.,540.))
    node._tick()
    assert commands[-1].x==commands[-1].y==0.
    result=node.set_parameters([Parameter(key,value=value)])[0]
    node._tick()  # The same centred target must stay centred after a rejected update.
    assert not result.successful and key+'_requires_restart' in result.reason
    assert node.get_parameter(key).value==before
    assert commands[-1].x==commands[-1].y==0.


@pytest.mark.parametrize('key',['image_width','image_height'])
def test_tracker_geometry_same_value_is_accepted(tracker,key):
    node,_=tracker
    value=node.get_parameter(key).value
    assert node.set_parameters([Parameter(key,value=value)])[0].successful


@pytest.mark.parametrize('cause', ['no_detection', 'wall_timeout', 'clock_reset'])
def test_tracker_stops_on_loss_pause_and_clock_reset(tracker, cause):
    node, commands = tracker
    node._on_det(detection(2.))
    node._tick()
    if cause == 'no_detection':
        node.get_clock().set_ros_time_override(Time(nanoseconds=2100000000))
        msg = detection(2.1)
        msg.detections = []
        node._on_det(msg)
    elif cause == 'wall_timeout':
        node.last_time = time.monotonic() - 2.
    else:
        node.get_clock().set_ros_time_override(Time(nanoseconds=1000000000))
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.


def test_siyi_malformed_payload_does_not_stop_polling(driver):
    node, _, queued, _, zooms = driver
    node._send(sp.CMD_CURRENT_ZOOM)
    node._poll()
    queued.extend([(ack_frame(sp.CMD_ATTITUDE, b'\x00'), node.addr),
                   (ack_frame(sp.CMD_CURRENT_ZOOM, bytes([2, 0])), node.addr)])
    node._poll()
    assert len(zooms) == 1 and zooms[0].data == 2.


def test_siyi_nonfinite_rate_cannot_reach_hardware():
    sent = []
    fake = SimpleNamespace(enable_control=True, _send=lambda *args:sent.append(args))
    SiyiGimbalNode._on_rate(fake, Vector3(x=float('nan')))
    assert not sent


def test_siyi_receive_error_recovers_on_next_poll():
    errors = []
    def receive(_):
        raise ConnectionResetError('simulated UDP receive failure')
    fake = SimpleNamespace(enable_control=False, rate_active=False, _send=lambda *args:None,
        sock=SimpleNamespace(recvfrom=receive),
        get_logger=lambda:SimpleNamespace(warn=lambda *args, **kwargs:errors.append(args)))
    SiyiGimbalNode._poll(fake)
    assert len(errors) == 1
    def empty(_):
        raise BlockingIOError
    fake.sock.recvfrom = empty
    SiyiGimbalNode._poll(fake)
    assert len(errors) == 1


def attitude(stamp=2., yaw=0., pitch=20.):
    msg = Vector3Stamped()
    msg.header.stamp = Time(nanoseconds=round(stamp * 1e9)).to_msg()
    msg.vector = Vector3(x=yaw, y=pitch)
    return msg


def empty_detection(stamp=2.):
    msg = detection(stamp)
    msg.detections = []
    return msg


def enable_search(node):
    assert node.set_parameters([Parameter('enable_search', value=True)])[0].successful
    locks = []
    node.pub_locked = SimpleNamespace(publish=locks.append)
    return locks


@pytest.mark.parametrize('missing', ['both', 'image', 'attitude'])
def test_search_requires_current_image_processing_and_attitude(tracker, missing):
    node, commands = tracker
    locks = enable_search(node)
    if missing == 'image':
        node._on_att(attitude())
    if missing == 'attitude':
        node._on_det(empty_detection())
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert not locks[-1].data


def test_fresh_empty_detection_permits_search_without_fabricated_lock(tracker):
    node, commands = tracker
    locks = enable_search(node)
    node._on_att(attitude())
    node._on_det(empty_detection())
    node._tick()
    assert commands[-1].x != 0. or commands[-1].y != 0.
    assert not locks[-1].data


@pytest.mark.parametrize('fault', ['image_age', 'attitude_age', 'image_wall',
                                  'attitude_wall', 'attitude_nan', 'clock_reset'])
def test_search_sensor_fault_stops_and_clears_lock(tracker, fault):
    node, commands = tracker
    locks = enable_search(node)
    node._on_att(attitude())
    node._on_det(detection(2.))
    node.locked = True
    node._tick()
    assert commands[-1].x != 0.
    if fault in ('image_age', 'attitude_age'):
        node.get_clock().set_ros_time_override(Time(nanoseconds=2700000000))
        if fault == 'image_age':
            node._on_att(attitude(2.7))
        else:
            node._on_det(detection(2.7))
    elif fault == 'image_wall':
        node.last_frame_time = time.monotonic() - 2.
    elif fault == 'attitude_wall':
        node.last_att_time = time.monotonic() - 2.
    elif fault == 'attitude_nan':
        node._on_att(attitude(2.01, yaw=float('nan')))
    else:
        node.get_clock().set_ros_time_override(Time(nanoseconds=1000000000))
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert not locks[-1].data and not node.locked


def test_siyi_watchdog_retries_failed_stop_on_next_poll():
    sent = []
    def send(cmd, data=b''):
        sent.append((cmd, data))
        return len([item for item in sent if item[0] == sp.CMD_ROTATE]) >= 2
    def empty(_):
        raise BlockingIOError
    fake = SimpleNamespace(enable_control=True, rate_active=True, rate_cmd=(10., 0.),
        rate_cmd_time=time.monotonic() - 2., cmd_timeout=.3,
        _send=send, sock=SimpleNamespace(recvfrom=empty),
        get_logger=lambda:SimpleNamespace(warn=lambda *args, **kwargs:None))
    SiyiGimbalNode._poll(fake)
    assert fake.rate_active
    SiyiGimbalNode._poll(fake)
    assert not fake.rate_active
    assert [item for item in sent if item[0] == sp.CMD_ROTATE] == [
        (sp.CMD_ROTATE, sp.encode_rotate(0, 0))] * 2


@pytest.mark.parametrize('success', [False, True])
def test_siyi_center_reports_only_send_result(success):
    fake = SimpleNamespace(enable_control=True, _send=lambda *args:success)
    response = SiyiGimbalNode._on_center(fake, None, SimpleNamespace())
    assert response.success is success
    assert 'unconfirmed' in response.message


@pytest.mark.parametrize('key,value', [
    ('search_yaw_rate', float('nan')), ('search_pitch_rate', 101.),
    ('search_period_sec', 0.), ('search_yaw_limit_deg', 181.),
    ('search_pitch_min_deg', 50.), ('search_pitch_max_deg', -91.),
    ('search_resume_timeout_sec', -1.), ('lock_confirm_frames', 0),
])
def test_runtime_rejects_invalid_search_configuration(tracker, key, value):
    node, _ = tracker
    before = node.get_parameter(key).value
    result = node.set_parameters([Parameter(key, value=value)])[0]
    assert not result.successful
    assert node.get_parameter(key).value == before


@pytest.mark.parametrize('search', [False, True])
def test_low_max_rate_preserves_tracking_and_clamps_search(tracker, search):
    node, commands = tracker
    assert node.set_parameters([Parameter('max_rate', value=10.)])[0].successful
    if search:
        enable_search(node)
        node._on_att(attitude())
        node._on_det(empty_detection())
    else:
        node._on_det(detection(2.))
    node._tick()
    assert commands[-1].x == 10.
    assert abs(commands[-1].y) <= 10.


@pytest.mark.parametrize('stamp', [0., 1., 3., 2.100000001])
def test_search_rejects_unstamped_old_or_future_attitude(tracker, stamp):
    node, commands = tracker
    enable_search(node)
    node._on_att(attitude(stamp))
    node._on_det(empty_detection())
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.


@pytest.mark.parametrize('stream', ['image', 'attitude'])
def test_replayed_stream_cannot_refresh_wall_watchdog(tracker, stream):
    node, commands = tracker
    enable_search(node)
    node._on_att(attitude())
    node._on_det(empty_detection())
    node._tick()
    if stream == 'image':
        node.last_frame_time = time.monotonic() - 2.
        node._on_det(empty_detection())
    else:
        node.last_att_time = time.monotonic() - 2.
        node._on_att(attitude())
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.


def test_new_empty_frames_resume_search_after_target_loss_grace(tracker):
    node, commands = tracker
    locks = enable_search(node)
    node._on_att(attitude())
    node._on_det(detection(2.))
    node.locked = True
    node._tick()
    node.get_clock().set_ros_time_override(Time(nanoseconds=2100000000))
    node._on_det(empty_detection(2.1))
    node._tick()
    assert commands[-1].x == commands[-1].y == 0. and locks[-1].data
    node.last_time = time.monotonic() - 3.
    node._tick()
    assert commands[-1].x != 0. or commands[-1].y != 0.
    assert not locks[-1].data


@pytest.mark.parametrize('outcome', ['success', 'oserror', 'short'])
def test_siyi_send_result_uses_actual_datagram_result(outcome):
    frames = []
    def sendto(frame, address):
        frames.append((sp.parse_frame(frame), address))
        if outcome == 'oserror':
            raise OSError('fake network down')
        return len(frame) if outcome == 'success' else len(frame) - 1
    fake = SimpleNamespace(enable_control=True, seq=65535, addr=('192.168.144.25', 37260),
        sock=SimpleNamespace(sendto=sendto),
        get_logger=lambda:SimpleNamespace(warn=lambda *args, **kwargs:None))
    assert SiyiGimbalNode._send(fake, sp.CMD_ROTATE, sp.encode_rotate(0, 0)) is (outcome == 'success')
    assert frames[0][0].seq == 0 and frames[0][1] == fake.addr


def test_failed_direct_stop_cannot_be_overwritten_by_motion_before_retry():
    sent = []
    def send(cmd, data=b''):
        sent.append((cmd, data))
        return len(sent) > 1
    def empty(_):
        raise BlockingIOError
    fake = SimpleNamespace(enable_control=True, stop_pending=False, rate_active=True, cmd_timeout=.3,
        _send=send, sock=SimpleNamespace(recvfrom=empty))
    SiyiGimbalNode._on_rate(fake, Vector3())
    assert fake.stop_pending
    SiyiGimbalNode._on_rate(fake, Vector3(x=20.))
    assert len(sent) == 1
    SiyiGimbalNode._poll(fake)
    assert not fake.stop_pending and not fake.rate_active
    assert sent[:2] == [(sp.CMD_ROTATE, sp.encode_rotate(0, 0))] * 2


def test_siyi_ignores_foreign_sender_before_parsing():
    packets = iter([(sp.build_frame(sp.CMD_CURRENT_ZOOM, bytes([2, 0])),
                     ('192.168.144.99', 37260))])
    def receive(_):
        try:
            return next(packets)
        except StopIteration:
            raise BlockingIOError
    zooms = []
    fake = SimpleNamespace(enable_control=False, rate_active=False, addr=('192.168.144.25', 37260),
        _send=lambda *args:True, sock=SimpleNamespace(recvfrom=receive),
        pub_zoom=SimpleNamespace(publish=zooms.append))
    SiyiGimbalNode._poll(fake)
    assert not zooms


@pytest.mark.parametrize('identity', ['yolo_predicted', 'yolo_tracked'])
def test_tracker_rejects_predicted_or_carried_visual_boxes(tracker, identity):
    node, commands = tracker
    node._on_det(detection(2.))
    node._tick()
    assert commands[-1].x > 0.
    node.get_clock().set_ros_time_override(Time(nanoseconds=2100000000))
    msg = detection(2.1)
    msg.detections[0].id = identity
    node._on_det(msg)
    node._tick()
    assert commands[-1].x == commands[-1].y == 0.
    assert node.last_det is None


def test_tracker_topic_is_startup_only(tracker):
    node, _ = tracker
    assert node.get_parameter('detections_topic').value == '/balloon/detections'
    result = node.set_parameters([Parameter('detections_topic', value='/balloon/aiming_target')])[0]
    assert not result.successful
    assert node.get_parameter('detections_topic').value == '/balloon/detections'
