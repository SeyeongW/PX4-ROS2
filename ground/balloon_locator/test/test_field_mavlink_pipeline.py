"""Exact curve -> controller -> real MAVLink bytes -> idealised FC observations.

No sockets, serial devices, ROS or physical aircraft. This peer copies the last
setpoint into its next observation; it does NOT model flight dynamics or prove
arrival accuracy. The test exercises the actual protocol boundary and lifecycle.
"""
from collections import deque
from copy import deepcopy

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator.field_execution import FieldExecution
from balloon_locator.field_fc_link import FieldFCLink, drive_execution
from balloon_locator.field_trajectory import sample_fc
from test_field_execution import inputs


class MemoryConnection:
    def __init__(self):
        self.target_system = self.target_component = 1
        self.incoming, self.outgoing = deque(), deque()
        self.read_count = 0
        self.fail_write = False
        self.mav = M.MAVLink(self, srcSystem=1, srcComponent=191)
        self.fc_encoder = M.MAVLink(None, srcSystem=1, srcComponent=1)
        self.fc_parser = M.MAVLink(None)
        self.pi_parser = M.MAVLink(None)

    def write(self, packet):
        if self.fail_write:
            raise OSError('test write failure')
        self.outgoing.extend(self.fc_parser.parse_buffer(packet) or [])
        return len(packet)

    def recv_msg(self):
        self.read_count += 1
        return self.incoming.popleft() if self.incoming else None

    def receive_from_fc(self, message):
        packet = message.pack(self.fc_encoder)
        self.fc_encoder.seq = (self.fc_encoder.seq+1) % 256
        self.incoming.extend(self.pi_parser.parse_buffer(packet) or [])


class Peer:
    def __init__(self, *, revalidate=False):
        self.port = MemoryConnection()
        self.revalidate = revalidate
        reference_limits = (dict(reference_tolerance_m=.3, reference_acceleration_m_s2=.6)
                            if revalidate else {})
        self.link = FieldFCLink(self.port, system_id=1, component_id=1, **reference_limits)
        self.armed, self.landed, self.main, self.sub = False, True, 3, 0
        self.position, self.velocity = [0., 0., 0.], [0., 0., 0.]
        self.reset_counter = 0
        self.commands, self.points, self.pending_ack = [], [], []
        self.drop_ack = set()
        self.odometry_enabled = True
        self.stop_ping_enabled = False
        self.disarmed_status = M.MAV_STATE_STANDBY
        self.origin = (473977420, 85455673, 488204, 1_000_000)
        self.origin_delay_steps = 0
        self.origin_requests = []

    def observe(self, now):
        queued, self.origin_requests = self.origin_requests, []
        for ticks in queued:
            if ticks:
                self.origin_requests.append(ticks-1)
            else:
                self.port.receive_from_fc(M.MAVLink_gps_global_origin_message(*self.origin))
                self.port.receive_from_fc(M.MAVLink_command_ack_message(
                    M.MAV_CMD_REQUEST_MESSAGE, M.MAV_RESULT_ACCEPTED,
                    target_system=1, target_component=191))
        for command in self.pending_ack:
            if command not in self.drop_ack:
                self.port.receive_from_fc(M.MAVLink_command_ack_message(
                    command, M.MAV_RESULT_ACCEPTED, target_system=1, target_component=191))
        self.pending_ack.clear()
        self.port.receive_from_fc(M.MAVLink_heartbeat_message(
            M.MAV_TYPE_QUADROTOR, M.MAV_AUTOPILOT_PX4,
            M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (M.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0),
            self.main << 16 | self.sub << 24,
            M.MAV_STATE_ACTIVE if self.armed else self.disarmed_status, 3))
        self.port.receive_from_fc(M.MAVLink_extended_sys_state_message(
            M.MAV_VTOL_STATE_UNDEFINED,
            M.MAV_LANDED_STATE_ON_GROUND if self.landed else M.MAV_LANDED_STATE_IN_AIR))
        if self.odometry_enabled:
            self.port.receive_from_fc(M.MAVLink_odometry_message(
                int(round((100.+now)*1e6)), M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED,
                *self.position, [1., 0., 0., 0.], *self.velocity, 0., 0., 0.,
                [float('nan')]*21, [float('nan')]*21,
                self.reset_counter, M.MAV_ESTIMATOR_TYPE_AUTOPILOT, 0))

    def apply_outgoing(self):
        while self.port.outgoing:
            message = self.port.outgoing.popleft()
            if message.get_type() == 'COMMAND_LONG':
                self.commands.append(message)
                if message.command == M.MAV_CMD_REQUEST_MESSAGE:
                    assert int(message.param1) == M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN
                    self.origin_requests.append(self.origin_delay_steps)
                else:
                    self.pending_ack.append(message.command)
                if message.command == M.MAV_CMD_DO_SET_MODE:
                    self.main, self.sub = int(message.param2), int(message.param3)
                    if (self.main, self.sub) == (4, 6):
                        self.armed, self.landed = False, True
                        self.position[2], self.velocity = 0., [0., 0., 0.]
                elif message.command == M.MAV_CMD_COMPONENT_ARM_DISARM:
                    self.armed = bool(message.param1)
            elif message.get_type() == 'SET_POSITION_TARGET_LOCAL_NED':
                self.points.append(message)
                if self.armed and self.main == 6:
                    self.position = [message.x, message.y, message.z]
                    self.velocity = [message.vx, message.vy, message.vz]
                    self.landed = message.z >= -.001
            elif message.get_type() == 'PING':
                if self.stop_ping_enabled:
                    self.port.receive_from_fc(M.MAVLink_ping_message(
                        message.time_usec, message.seq, 1, 191))
            else:
                pytest.fail('unexpected outgoing message '+message.get_type())

    def prime(self):
        for index in range(10 if self.revalidate else 2):
            now = 1.+index*.02
            self.observe(now)
            while self.port.incoming:
                self.link.receive(self.port.recv_msg(), now)
            if self.revalidate:
                self.link.request_observations(now)
                self.apply_outgoing()
        assert self.link.feedback(now)['fc_epoch']
        return now

    def tick(self, execution, now):
        self.observe(now)
        result = drive_execution(execution, self.link, now, 1000.+now)
        self.apply_outgoing()
        return result


def prepared(inputs, *, revalidate=False):
    peer = Peer(revalidate=revalidate)
    ready_at = peer.prime()
    envelope, reference, limits = deepcopy(inputs)
    reference['fc_epoch'] = peer.link.feedback(ready_at)['fc_epoch']
    execution = FieldExecution(envelope, reference, limits, now=ready_at)
    for index in range(61):
        now = ready_at+.02+index*.02
        result = peer.tick(execution, now)
        assert result['phase'] == 'prepared'
    assert result['can_start']
    assert all(message.command in (M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_CMD_REQUEST_MESSAGE)
               for message in peer.commands)
    assert execution.start(execution.approval_sha256, now, peer.link.feedback(now), 1000.+now)
    return peer, execution, now


def test_encoded_curve_offboard_arm_return_and_land(inputs):
    peer, execution, now = prepared(inputs)
    phases = {execution.phase}
    for _ in range(12000):
        now += .02
        result = peer.tick(execution, now)
        phases.add(result['phase'])
        if result['phase'] in ('completed', 'cancelled', 'failed'):
            break
    assert result['phase'] == 'completed', (result, peer.link.feedback(now))
    assert {'arming', 'tracking', 'braking', 'returning', 'landing', 'completed'} <= phases
    assert [message.command for message in peer.commands] == [
        M.MAV_CMD_DO_SET_MODE, M.MAV_CMD_COMPONENT_ARM_DISARM, M.MAV_CMD_DO_SET_MODE]
    assert peer.commands[0].param2 == 6
    assert peer.commands[1].param1 == 1
    assert (peer.commands[-1].param2, peer.commands[-1].param3) == (4, 6)
    assert not peer.armed and peer.landed
    assert all(point.coordinate_frame == M.MAV_FRAME_LOCAL_NED for point in peer.points)
    assert all(point.type_mask == (M.POSITION_TARGET_TYPEMASK_YAW_IGNORE |
                                  M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE) for point in peer.points)
    assert any(point.z < -3. for point in peer.points)
    assert any(abs(point.vx) > .1 for point in peer.points)
    assert any(abs(point.afx) > .01 for point in peer.points)


def test_origin_query_roundtrip_preserves_approved_curve_after_one_bounded_reset(inputs):
    peer, execution, now = prepared(inputs, revalidate=True)
    for _ in range(30):
        now += .02
        result = peer.tick(execution, now)
    assert result['phase'] == 'tracking'
    epoch, route_start = execution.reference['fc_epoch'], execution.route_start
    sent_at = execution.last_setpoint_sent
    peer.origin_delay_steps = 2
    peer.reset_counter += 1
    paused = 0
    for _ in range(8):
        now += .02
        result = peer.tick(execution, now)
        feedback = peer.link.feedback(now)
        assert feedback['fc_epoch'] == epoch
        assert execution.route_start == route_start
        assert result['phase'] == 'tracking'
        if feedback['reference_pending']:
            paused += 1
            assert not result['feedback_valid'] and not result['setpoint_sent']
            assert result['setpoint'] is None and not result['commands']
            assert execution.last_setpoint_sent == sent_at
        elif feedback['reference_reset_count'] == 1:
            assert result['setpoint_sent'] and now-sent_at < .2
            expected = sample_fc(execution.envelope['plan'], now-route_start, execution.reference)
            for key in ('position', 'velocity', 'acceleration'):
                assert result['setpoint'][key] == pytest.approx(expected[key])
            break
    assert paused >= 2 and feedback['reference_reset_count'] == 1
    for _ in range(12000):
        now += .02
        result = peer.tick(execution, now)
        if result['phase'] in ('completed', 'failed', 'cancelled'):
            break
    assert result['phase'] == 'completed', result
    assert not peer.armed and peer.landed
    assert sum(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 1
               for message in peer.commands) == 1


@pytest.mark.parametrize('failure', ['origin_changed', 'late_origin', 'another_reset',
                                   'large_position_change', 'operator_stop'])
def test_pending_origin_proof_cannot_resume_after_failure_or_stop(inputs, failure):
    peer, execution, now = prepared(inputs, revalidate=True)
    for _ in range(30):
        now += .02
        result = peer.tick(execution, now)
    peer.origin_delay_steps = 8 if failure == 'late_origin' else 2
    peer.reset_counter += 1
    now += .02
    result = peer.tick(execution, now)
    assert peer.link.feedback(now)['reference_pending']
    assert result['phase'] == 'tracking' and not result['setpoint_sent']
    points = len(peer.points)
    if failure == 'origin_changed':
        peer.origin = (peer.origin[0]+1, *peer.origin[1:])
    elif failure == 'another_reset':
        peer.reset_counter += 1
    elif failure == 'large_position_change':
        peer.position[0] += 2.
    elif failure == 'operator_stop':
        execution.stop('user_stop', now=now)
    for _ in range(40):
        now += .02
        result = peer.tick(execution, now)
    feedback = peer.link.feedback(now)
    assert not feedback['fc_epoch'] and not feedback['reference_pending']
    assert feedback['reference_reset_count'] == 0
    assert len(peer.points) == points
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)
    assert result['phase'] in ('cancelled', 'failed')
    assert any(message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in peer.commands)
    assert not any(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 0
                   for message in peer.commands)


@pytest.mark.parametrize('failure', ['reset', 'odometry_stale'])
def test_reference_loss_stops_curve_and_cannot_resume_old_approval(inputs, failure):
    peer, execution, now = prepared(inputs)
    for _ in range(30):
        now += .02
        result = peer.tick(execution, now)
    assert result['phase'] == 'tracking'
    previous_epoch = execution.reference['fc_epoch']
    previous_session = peer.link.feedback(now)['fc_session_id']
    if failure == 'reset':
        peer.reset_counter += 1
    else:
        peer.odometry_enabled = False
    for _ in range(20):
        now += .02
        result = peer.tick(execution, now)
    assert result['phase'] == ('failed' if failure == 'reset' else 'landing')
    count = len(peer.points)
    peer.odometry_enabled = True
    for _ in range(40):
        now += .02
        result = peer.tick(execution, now)
    feedback = peer.link.feedback(now)
    assert feedback['fc_epoch'] != previous_epoch
    assert feedback['fc_session_id'] == previous_session
    assert len(peer.points) == count
    assert not execution.start(execution.approval_sha256, now, peer.link.feedback(now), 1000.+now)
    assert any(message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in peer.commands)
    assert not peer.armed and peer.landed
    # A reset invalidates the path, but same-boot native auto-disarm may prove
    # safe termination. A gap loses boot continuity even after ODOM resumes.
    assert feedback['boot_continuity_valid'] is (failure == 'reset')
    assert result['phase'] == ('failed' if failure == 'reset' else 'landing')
    assert not result['feedback_valid'] and not result['can_start']
    assert not any(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 0
                   for message in peer.commands)


def test_dropped_arm_ack_does_not_prevent_compensating_stop(inputs):
    peer, execution, now = prepared(inputs)
    peer.drop_ack.add(M.MAV_CMD_COMPONENT_ARM_DISARM)
    for _ in range(15):
        now += .02
        result = peer.tick(execution, now)
    assert peer.armed
    execution.stop('user_stop', now=now)
    for _ in range(220):
        now += .02
        result = peer.tick(execution, now)
    assert result['phase'] == 'cancelled', (result, peer.link.feedback(now))
    assert any(message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in peer.commands)
    assert not peer.armed


def test_progress_only_arm_reply_cannot_complete_stop_without_final_disarm_ack(inputs):
    peer, execution, now = prepared(inputs)
    peer.drop_ack.add(M.MAV_CMD_COMPONENT_ARM_DISARM)
    for _ in range(20):
        now += .02
        peer.tick(execution, now)
        if peer.commands[-1].command == M.MAV_CMD_COMPONENT_ARM_DISARM:
            break
    assert peer.commands[-1].param1 == 1
    # Model an ARM that is still processing, with fresh disarmed/ground reports.
    # Current PX4 ARM is synchronous; this exercises the protocol boundary.
    peer.armed = False
    execution.stop('user_stop', now=now)
    peer.port.receive_from_fc(M.MAVLink_command_ack_message(
        M.MAV_CMD_COMPONENT_ARM_DISARM, M.MAV_RESULT_IN_PROGRESS,
        target_system=1, target_component=191))
    for _ in range(170):
        now += .02
        result = peer.tick(execution, now)
    assert result['phase'] == 'landing', (result, peer.link.feedback(now))
    assert [(message.command, message.param1) for message in peer.commands] == [
        (M.MAV_CMD_DO_SET_MODE, 1.),
        (M.MAV_CMD_COMPONENT_ARM_DISARM, 1.),
        (M.MAV_CMD_COMPONENT_ARM_DISARM, 0.)]
    peer.port.receive_from_fc(M.MAVLink_command_ack_message(
        M.MAV_CMD_COMPONENT_ARM_DISARM, M.MAV_RESULT_ACCEPTED,
        target_system=1, target_component=191))
    now += .02
    assert peer.tick(execution, now)['phase'] == 'landing'
    now += .02
    assert peer.tick(execution, now)['phase'] == 'landing'
    now += .02
    assert peer.tick(execution, now)['phase'] == 'cancelled'


def test_failed_prestream_write_never_enables_start(inputs):
    peer = Peer()
    peer.prime()
    envelope, reference, limits = deepcopy(inputs)
    reference['fc_epoch'] = peer.link.feedback(1.02)['fc_epoch']
    execution = FieldExecution(envelope, reference, limits, now=1.02)
    peer.port.fail_write = True
    result = peer.tick(execution, 1.04)
    assert execution.last_setpoint_sent is None
    assert not peer.commands
    assert execution.phase == 'landing'
    assert not result['can_start']


@pytest.mark.parametrize('failure', ['read_error', 'endless_queue'])
def test_persistent_receive_failure_still_attempts_stop_on_working_sender(inputs, monkeypatch, failure):
    peer, execution, now = prepared(inputs)
    for _ in range(30):
        now += .02
        result = peer.tick(execution, now)
    assert result['phase'] == 'tracking'
    points = len(peer.points)
    command_count = len(peer.commands)
    peer.observe(now+.01)
    heartbeat = next(message for message in peer.port.incoming if message.get_type() == 'HEARTBEAT')

    def broken_receive():
        peer.port.read_count += 1
        if failure == 'read_error':
            raise OSError('test RX broken while TX still works')
        return heartbeat

    monkeypatch.setattr(peer.port, 'recv_msg', broken_receive)
    for _ in range(200):
        before = peer.port.read_count
        now += .02
        result = peer.tick(execution, now)
        assert peer.port.read_count-before <= 65
    assert execution.phase == 'landing'
    assert len(peer.points) == points
    stopping = peer.commands[command_count:]
    assert stopping
    assert all(message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in stopping)
