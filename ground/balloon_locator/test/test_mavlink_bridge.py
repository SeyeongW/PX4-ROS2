"""Hardware configuration checks without opening UDP or serial connections."""
import pytest
import rclpy

from balloon_locator.mavlink_bridge_node import MavlinkBridgeNode, mavutil


@pytest.mark.parametrize('bad_setting',[
    'cam_lat_deg:=91.0', 'cam_lon_deg:=181.0', 'rate_hz:=0.0',
    'max_age_sec:=0.0', 'target_system:=0',
])
def test_invalid_settings_fail_before_opening_hardware(monkeypatch,bad_setting):
    def forbidden_connection(*args,**kwargs):
        pytest.fail('configuration error reached a hardware connection')
    monkeypatch.setattr(mavutil,'mavlink_connection',forbidden_connection)
    rclpy.init(args=['--ros-args','-p','cam_lat_deg:=37.0','-p','cam_lon_deg:=127.0',
                    '-p','cam_height_above_home_m:=1.5','-p',bad_setting])
    try:
        with pytest.raises(RuntimeError,match='invalid_camera_reference'):
            MavlinkBridgeNode()
    finally:
        rclpy.shutdown()


@pytest.fixture
def bridge(monkeypatch, request):
    from types import SimpleNamespace
    from collections import deque
    from rclpy.time import Time
    import balloon_locator.mavlink_bridge_node as module
    sent, diagnostics, incoming = [], [], deque()
    clock = [100.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    connection = SimpleNamespace(
        mav=SimpleNamespace(command_int_send=lambda *args: sent.append(args), heartbeat_send=lambda *args: None),
        recv_match=lambda **kwargs: incoming.popleft() if incoming else None,
        close=lambda: None)
    monkeypatch.setattr(mavutil, 'mavlink_connection', lambda *a, **k: connection)
    args = ['--ros-args']
    if hasattr(request, 'param'):
        from pathlib import Path
        args += ['--params-file', str(Path(__file__).parents[1] / 'config/balloon_locator.yaml')]
        if request.param is not None:
            args += ['-p', f'min_samples:={request.param}']
    args += ['-p','cam_lat_deg:=37.0','-p','cam_lon_deg:=127.0',
             '-p','cam_height_above_home_m:=1.5','-p','require_launch_approval:=true',
             '-p','approval_timeout_sec:=2.0','-p','use_sim_time:=true']
    rclpy.init(args=args)
    node = MavlinkBridgeNode()
    node.get_clock().set_ros_time_override(Time(nanoseconds=10_000_000_000))
    node.pub_status = SimpleNamespace(publish=lambda msg: diagnostics.append(__import__('json').loads(msg.data)))
    node.point, node.point_stamp = (40.,0.,-10.), 9.9
    node.t_point = node.t_status = clock[0]
    node.status = dict(valid=True, frame_id='local_ned', pose_source='gimbal', measurement_stamp=9.9,
        measurement_wall_age=.1,n=30,sigma_m=.3,calibration_valid=True,calibration_revision='calibration-a',
        station_offset_ned=[0.,0.,0.])
    try:
        yield node, sent, diagnostics, clock, incoming
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.mark.parametrize(('bridge', 'accepted'), [(None, True), (10, False), (29, False)], indirect=['bridge'])
def test_configured_bridge_quality_matches_onboard_default_and_preserves_overrides(bridge, accepted):
    from argparse import ArgumentParser
    from pathlib import Path
    from runpy import run_path
    from types import SimpleNamespace
    from std_msgs.msg import Bool

    common = run_path(str(Path(__file__).resolve().parents[3] / 'drone/common.py'))
    parser = ArgumentParser()
    parser.add_argument('--ground-sys', type=int, default=250)
    common['add_execution_options'](parser)
    receiver = parser.parse_args([])
    node, sent, _, _, _ = bridge
    node.status['n'] = node.min_samples
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 1
    # Approval freezes quality too: later samples cannot repair a low-count lock.
    node.status['n'] = 100
    node._send()
    assert len(sent) == 2 and sent[0] == sent[1]
    target_system, target_component, frame, command, _, _, samples, sigma, *_ = sent[-1]
    packet = SimpleNamespace(target_system=target_system, target_component=target_component,
        frame=frame, command=command, param1=samples, param2=sigma,
        get_srcSystem=lambda:250, get_srcComponent=lambda:191)
    assert common['target_message_ok'](packet, receiver) is accepted


def test_approval_cancel_expiry_and_repeated_true_cannot_renew(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, clock, _ = bridge
    node._send()
    assert not sent and not node.launch_approved
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 1 and statuses[-1]['broadcasting']
    clock[0] += .5
    node._on_approval(Bool(data=True))
    clock[0] += 1.6
    node.t_point = node.t_status = clock[0]
    node._send()
    assert not node.launch_approved and statuses[-1]['approval_state'] == 'expired'
    assert len(sent) == 1
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 1  # held/repeated true cannot re-approve after expiry
    node._on_approval(Bool(data=False))
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 2
    node._on_approval(Bool(data=False))
    node._send()
    assert len(sent) == 2 and statuses[-1]['approval_state'] == 'cancelled'


def test_stale_or_invalid_coordinate_cannot_accept_or_resume_approval(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, clock, _ = bridge
    node.status['measurement_wall_age'] = 5.
    node._on_approval(Bool(data=True))
    assert not node.launch_approved
    node.status['measurement_wall_age'] = .1
    node._send()
    assert not sent
    node._on_approval(Bool(data=False))
    node._on_approval(Bool(data=True))
    node.status['calibration_valid'] = False
    node._send()
    assert not sent and not node.launch_approved
    node.status['calibration_valid'] = True
    node._send()
    assert not sent


def test_fc_heartbeat_source_and_age_do_not_imply_flight(bridge):
    from types import SimpleNamespace
    node, _, statuses, clock, incoming = bridge
    def heartbeat(system, component, armed):
        return SimpleNamespace(get_srcSystem=lambda:system,get_srcComponent=lambda:component,
            base_mode=128 if armed else 0,autopilot=12,type=2)
    incoming.extend([heartbeat(2,1,True),heartbeat(1,191,True)])
    node._send()
    assert statuses[-1]['fc']['armed'] is None
    incoming.append(heartbeat(1,1,True))
    node._send()
    assert statuses[-1]['fc']['heartbeat_fresh']
    assert statuses[-1]['fc']['armed'] is True
    assert 'airborne' not in statuses[-1]['fc']
    clock[0] += 4.
    node._send()
    assert statuses[-1]['fc']['armed'] is None


def test_transport_failure_revokes_approval_without_retrying(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node._on_approval(Bool(data=True))
    def failed(*args):
        raise OSError('disconnected')
    node.mav.mav.command_int_send = failed
    node._send()
    assert statuses[-1]['approval_state'] == 'transport_error'
    assert not node.launch_approved and not statuses[-1]['broadcasting']
    node.mav.mav.command_int_send = lambda *args: sent.append(args)
    node._send()
    assert not sent


@pytest.mark.parametrize('failed_send', ['coordinate', 'heartbeat'])
@pytest.mark.parametrize('approval_required', [True, False])
@pytest.mark.parametrize('failure', ['SerialException', 'SerialTimeoutException'])
def test_serial_write_failure_revokes_and_reopen_cannot_resume_old_approval(
        bridge, monkeypatch, failed_send, approval_required, failure):
    import serial
    from std_msgs.msg import Bool

    class FakeSerial:
        def __init__(self):
            self.fail = False
            self.attempts = 0
            self.written = []

        def inWaiting(self):
            return 0

        def read(self, size):
            return b''

        def write(self, data):
            self.attempts += 1
            if self.fail:
                raise getattr(serial, failure)('USB write failed')
            self.written.append(data)
            return len(data)

        def close(self):
            pass

    port = FakeSerial()
    monkeypatch.setattr(serial, 'Serial', lambda *args, **kwargs: port)
    node, _, statuses, _, _ = bridge
    # Keep pymavlink's actual serial write and generated MAVLink send methods.
    # Only the OS serial endpoint is fake; receive stays idle during TX failure.
    node.mav = mavutil.mavserial('fake-usb', source_system=250, source_component=191)
    assert node.mav.autoreconnect is False
    try:
        node.require_approval = approval_required
        if approval_required:
            node._on_approval(Bool(data=True))
        else:
            node.approval_state = 'not_required'
        node._send()
        assert statuses[-1]['broadcasting'] and len(port.written) == 1

        port.fail = True
        (node._send if failed_send == 'coordinate' else node._heartbeat)()
        assert node.mav.portdead  # mavserial swallowed SerialException and returned -1.
        assert node.approval_state == 'transport_error' and not node.launch_approved
        node._send()
        node._heartbeat()
        assert not statuses[-1]['broadcasting'] and port.attempts == 2

        # Simulate a successful explicit reopen, never an automatic device probe.
        port.fail = False
        assert node.mav.reset() and not node.mav.portdead
        node._send()
        if approval_required:
            node._on_approval(Bool(data=True))  # A held True cannot renew the old lease.
            node._send()
        assert len(port.written) == 1 and not statuses[-1]['broadcasting']
        node._on_approval(Bool(data=False))
        node._on_approval(Bool(data=True))
        node._send()
        assert len(port.written) == 2 and statuses[-1]['broadcasting']
    finally:
        node.mav.close()


@pytest.mark.parametrize('reject_timeout', [False, True])
def test_serial_constructor_bounds_writes_or_closes_failed_transport(bridge, monkeypatch, reject_timeout):
    import serial

    class FakeSerial:
        def __init__(self):
            self._write_timeout = None  # pyserial's default can wait forever.
            self.closed = False

        @property
        def write_timeout(self):
            return self._write_timeout

        @write_timeout.setter
        def write_timeout(self, value):
            if reject_timeout:
                raise serial.SerialException('cannot configure write timeout')
            self._write_timeout = value

        def close(self):
            self.closed = True

    port = FakeSerial()
    monkeypatch.setattr(serial, 'Serial', lambda *args, **kwargs: port)
    # Exercise the normal node constructor with the real pymavlink serial class;
    # only its OS endpoint is fake. No serial device or UDP socket is opened.
    monkeypatch.setattr(mavutil, 'mavlink_connection',
                        lambda *args, **kwargs: mavutil.mavserial(*args, **kwargs))
    if reject_timeout:
        with pytest.raises(serial.SerialException, match='cannot configure'):
            MavlinkBridgeNode()
        assert port.closed
    else:
        node = MavlinkBridgeNode()
        try:
            assert isinstance(node.mav, mavutil.mavserial)
            assert port.write_timeout == .2
            assert node.mav.autoreconnect is False
        finally:
            node.mav.close()
            node.destroy_node()


def test_nonserial_constructor_keeps_transport_unchanged(bridge, monkeypatch):
    from types import SimpleNamespace

    connection = bridge[0].mav
    connection.port = SimpleNamespace(write_timeout=None)
    monkeypatch.setattr(mavutil, 'mavlink_connection', lambda *args, **kwargs: connection)
    node = MavlinkBridgeNode()
    try:
        assert connection.port.write_timeout is None
    finally:
        node.destroy_node()


@pytest.mark.parametrize('value', ['0.0', '-1.0', '.nan', '.inf'])
def test_invalid_approval_timeout_never_opens_transport(monkeypatch, value):
    monkeypatch.setattr(mavutil, 'mavlink_connection', lambda *a, **k: pytest.fail('opened transport'))
    rclpy.init(args=['--ros-args','-p','cam_lat_deg:=37.0','-p','cam_lon_deg:=127.0',
                    '-p','cam_height_above_home_m:=1.5','-p',f'approval_timeout_sec:={value}'])
    try:
        with pytest.raises(RuntimeError, match='invalid_camera_reference'):
            MavlinkBridgeNode()
    finally:
        rclpy.shutdown()


def test_restart_resets_approval_even_with_valid_coordinates(bridge):
    from std_msgs.msg import Bool
    node, _, _, _, _ = bridge
    node._on_approval(Bool(data=True))
    assert node.launch_approved
    restarted = MavlinkBridgeNode()
    try:
        assert not restarted.launch_approved
        assert restarted.approval_state == 'waiting'
        assert restarted.approval_deadline == 0.
        assert restarted.point is None and restarted.status is None
    finally:
        restarted.destroy_node()


def test_false_cancels_before_expiry_and_receive_error_is_visible(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 1
    node._on_approval(Bool(data=False))
    node._send()
    assert len(sent) == 1 and statuses[-1]['approval_state'] == 'cancelled'
    node._on_approval(Bool(data=True))
    def disconnected(**kwargs):
        raise OSError('serial unplugged')
    node.mav.recv_match = disconnected
    node._send()
    assert len(sent) == 1 and statuses[-1]['approval_state'] == 'transport_error'
    assert not statuses[-1]['fc']['heartbeat_fresh']


@pytest.mark.parametrize('first', ['point', 'status'])
def test_coordinate_callbacks_in_either_order_pause_without_cancelling(bridge, first):
    import json
    from geometry_msgs.msg import PointStamped
    from rclpy.time import Time
    from std_msgs.msg import Bool, String
    node, sent, statuses, _, _ = bridge
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 1
    point = PointStamped()
    point.header.frame_id = node.expect_frame
    point.header.stamp = Time(nanoseconds=9_950_000_000).to_msg()
    point.point.x, point.point.y, point.point.z = node.point
    packet = dict(node.status, measurement_stamp=9.95)
    updates = dict(point=lambda: node._on_point(point),
                   status=lambda: node._on_status(String(data=json.dumps(packet))))
    updates[first]()
    node._send()
    assert node.launch_approved  # normal asynchronous callbacks must not revoke
    assert len(sent) == 1 and not statuses[-1]['broadcasting']
    updates['status' if first == 'point' else 'point']()
    node._send()
    assert node.launch_approved and len(sent) == 2
    assert statuses[-1]['broadcasting']


def test_unmatched_pair_cannot_hide_stale_point_or_invalid_status(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node._on_approval(Bool(data=True))
    node.point_stamp = 8.0  # receipt looks fresh but exposure is stale
    node._send()
    assert not node.launch_approved and not sent
    assert statuses[-1]['approval_state'] == 'coordinates_invalid'


def update_coordinate(bridge, elapsed, point, *, revision='calibration-a'):
    """Advance source/receipt clocks together; no real transport or sensors."""
    from rclpy.time import Time
    node, _, _, clock, _ = bridge
    clock[0] = 100. + elapsed
    node.get_clock().set_ros_time_override(Time(nanoseconds=round((10. + elapsed) * 1e9)))
    node.point, node.point_stamp = tuple(point), 9.9 + elapsed
    node.t_point = node.t_status = clock[0]
    node.status = dict(node.status, measurement_stamp=node.point_stamp,
                       calibration_revision=revision, measurement_wall_age=.1)


def test_static_approval_freezes_point_uncertainty_and_zero_velocity(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node.status['velocity_ned'] = [2., -3., .2]
    node._on_approval(Bool(data=True))
    node._send()
    first = sent[-1]
    update_coordinate(bridge, .2, (40.2, .1, -10.1))
    node.status.update(n=100, sigma_m=.1)
    node._send()
    assert sent[-1] == first  # even confidence belongs to the locked snapshot
    assert first[8:10] == (0., 0.)
    assert statuses[-1]['locked_ned'] == [40., 0., -10.]
    assert statuses[-1]['live_ned'] == [40.2, .1, -10.1]
    assert statuses[-1]['target_lock_state'] == 'locked'
    assert statuses[-1]['target_drift_m'] == pytest.approx(.2449489743)


def test_drift_pauses_immediately_but_one_measurement_cannot_revoke(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, clock, _ = bridge
    node._on_approval(Bool(data=True))
    node._send()
    update_coordinate(bridge, .1, (41., 0., -10.))  # equality is outside
    node._send()
    assert len(sent) == 1 and node.launch_approved
    assert statuses[-1]['target_lock_state'] == 'drift_pending'
    clock[0] += .6  # repeated timer ticks are not new observations
    node._send()
    assert node.launch_approved and len(sent) == 1
    update_coordinate(bridge, .8, (40.1, 0., -10.))
    node._send()
    assert len(sent) == 2 and sent[0] == sent[1]
    assert statuses[-1]['target_lock_state'] == 'locked'


def test_sustained_drift_requires_reapproval_and_never_retargets(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node._on_approval(Bool(data=True))
    node._send()
    for elapsed in (.1, .3, .6):
        update_coordinate(bridge, elapsed, (41.2, 0., -10.))
        node._send()
    assert len(sent) == 1 and not node.launch_approved
    assert statuses[-1]['approval_state'] == 'target_drift_exceeded'
    assert statuses[-1]['target_lock_state'] == 'reapproval_required'
    update_coordinate(bridge, .7, (40.1, 0., -10.))
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 1
    assert statuses[-1]['target_drift_m'] == pytest.approx(.1)
    node._on_approval(Bool(data=False))
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 2
    assert statuses[-1]['locked_ned'] == [40.1, 0., -10.]


def test_calibration_revision_change_revokes_even_before_matching_point(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node._on_approval(Bool(data=True))
    node._send()
    node.status.update(calibration_revision='calibration-b', measurement_stamp=9.95)
    node._send()
    assert not node.launch_approved and len(sent) == 1
    assert statuses[-1]['approval_state'] == 'calibration_changed'


def test_drift_source_time_alone_does_not_confirm_motion(bridge):
    from rclpy.time import Time
    from std_msgs.msg import Bool
    node, sent, statuses, clock, _ = bridge
    node._on_approval(Bool(data=True))
    node._send()
    update_coordinate(bridge, .1, (41.2, 0., -10.))
    node._send()
    update_coordinate(bridge, .7, (41.2, 0., -10.))
    clock[0] = node.t_point = node.t_status = 100.2  # source jumped, receipt did not
    node._send()
    assert node.launch_approved and len(sent) == 1
    clock[0] = 100.7
    node.get_clock().set_ros_time_override(Time(nanoseconds=10_700_000_000))
    node._send()  # old exposure cannot become confirmation through timer ticks
    assert node.launch_approved and statuses[-1]['target_lock_state'] == 'drift_pending'


def test_bypass_loses_lock_on_stale_coordinates_and_does_not_auto_resume(bridge):
    node, sent, statuses, clock, _ = bridge
    node.require_approval = False
    node.approval_state = 'not_required'
    node._send()
    clock[0] += 1.1
    node._send()
    assert statuses[-1]['approval_state'] == 'coordinates_invalid'
    update_coordinate(bridge, 1.2, (40., 0., -10.))
    node._send()
    assert len(sent) == 1 and statuses[-1]['target_lock_state'] == 'reapproval_required'


@pytest.mark.parametrize('revision', [None, '', 123])
def test_missing_calibration_revision_cannot_be_approved(bridge, revision):
    from std_msgs.msg import Bool
    node, sent, _, _, _ = bridge
    node.status['calibration_revision'] = revision
    node._on_approval(Bool(data=True))
    node._send()
    assert not sent and not node.launch_approved


def test_no_approval_mode_still_latches_and_cannot_auto_resume_after_drift(bridge):
    from std_msgs.msg import Bool
    node, sent, statuses, _, _ = bridge
    node.require_approval = False
    node.approval_state = 'not_required'
    node._send()
    update_coordinate(bridge, .1, (40.2, 0., -10.))
    node._send()
    assert sent[0] == sent[1]
    for elapsed in (.2, .8):
        update_coordinate(bridge, elapsed, (42., 0., -10.))
        node._send()
    assert len(sent) == 2 and statuses[-1]['approval_state'] == 'target_drift_exceeded'
    update_coordinate(bridge, .9, (40., 0., -10.))
    node._send()
    assert len(sent) == 2
    node._on_approval(Bool(data=False))
    node._send()
    assert len(sent) == 2 and statuses[-1]['locked_ned'] is None
    node._on_approval(Bool(data=True))
    node._send()
    assert len(sent) == 3


@pytest.mark.parametrize('parameter', ['target_drift_tolerance_m', 'target_drift_confirm_sec'])
@pytest.mark.parametrize('value', ['0.0', '-1.0', '.nan', '.inf'])
def test_invalid_static_lock_settings_never_open_transport(monkeypatch, parameter, value):
    monkeypatch.setattr(mavutil, 'mavlink_connection', lambda *a, **k: pytest.fail('opened transport'))
    rclpy.init(args=['--ros-args','-p','cam_lat_deg:=37.0','-p','cam_lon_deg:=127.0',
                    '-p','cam_height_above_home_m:=1.5','-p',f'{parameter}:={value}'])
    try:
        with pytest.raises(RuntimeError, match='invalid_camera_reference'):
            MavlinkBridgeNode()
    finally:
        rclpy.shutdown()
