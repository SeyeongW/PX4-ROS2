"""Session protocol with encoded, idealised FC observations; no real IO/flight."""
import base64
from copy import deepcopy

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator import station_prepare as prepare
from balloon_locator.field_fc_link import FieldFCLink
from balloon_locator.field_session import ExecutionSession
from test_field_execution import inputs
from test_field_mavlink_pipeline import Peer


NONCE = '0123456789abcdef'


class SessionHarness:
    def __init__(self, inputs, *, revalidate=False):
        self.peer = Peer(revalidate=revalidate)
        self.now, self.sequence = self.peer.prime(), 0
        self.envelope, self.reference, self.limits = deepcopy(inputs)
        del self.reference['fc_epoch']
        self.session = ExecutionSession(NONCE, self.peer.link, self.reference, self.limits,
            profile_revision=self.envelope['field_profile_revision'],
            clock=lambda: self.now, wall_clock=lambda: 1000.+self.now)

    def request(self, operation, **fields):
        result = self.session.handle(dict(n=NONCE, q=self.sequence, o=operation, **fields))
        self.sequence += 1
        return result

    def step(self, *, observe=True, apply=True):
        self.now = round(self.now+.02, 8)
        if observe:
            self.peer.observe(self.now)
        result = self.session.tick()
        if apply:
            self.peer.apply_outgoing()
        return result

    def upload(self):
        normalized = prepare.normalize(self.envelope)
        data = prepare.compact(normalized).encode()
        assert self.request('begin', b=len(data), h=prepare.digest(normalized))['ok']
        for index in range(0, len(data), prepare.CHUNK_BYTES):
            assert self.request('part', d=base64.b64encode(data[index:index+prepare.CHUNK_BYTES]).decode())['ok']
        commit = dict(n=NONCE, q=self.sequence, o='commit')
        reply = self.session.handle(commit)
        assert reply['ok'] and reply['v'] == 1
        self.sequence = 0
        return commit, reply

    def ready(self):
        self.upload()
        for _ in range(61):
            self.step()
        assert self.session.last_result['can_start']
        assert all(message.command in (M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_CMD_REQUEST_MESSAGE)
                   for message in self.peer.commands)
        return self.request('approval')['a']

    def start(self):
        approval = self.ready()
        assert self.request('start', a=approval)['ok']
        return approval


@pytest.fixture
def harness(inputs):
    return SessionHarness(inputs)


def test_exact_upload_binds_observed_epoch_once_and_never_autostarts(harness):
    before = deepcopy(harness.envelope)
    original_reference = deepcopy(harness.reference)
    commit, reply = harness.upload()
    assert reply['h'] == prepare.digest(prepare.normalize(before))
    assert harness.session.handle(commit) == reply
    for _ in range(61):
        harness.step()
    execution = harness.session.execution
    assert execution.phase == 'prepared' and harness.session.last_result['can_start']
    assert execution.reference['fc_epoch'] == harness.peer.link.feedback(harness.now)['fc_epoch']
    assert execution.envelope == prepare.normalize(before)
    assert harness.envelope == before and harness.reference == original_reference
    assert not harness.peer.commands
    assert not harness.session.can_exit


def test_approval_is_full_hash_in_compact_wire_encoding_and_all_replies_fit_tunnel(harness):
    approval = harness.ready()
    assert len(approval) == 43
    decoded = base64.urlsafe_b64decode(approval+'=').hex()
    assert decoded == harness.session.execution.approval_sha256
    for operation in ('status', 'pose', 'keep', 'approval'):
        reply = harness.request(operation)
        assert reply['ok']
        assert len(prepare.compact(reply).encode()) <= 128
    assert not harness.peer.commands


@pytest.mark.parametrize('invalid', ['wrong_nonce', 'wrong_hash', 'missing_hash', 'wrong_order'])
def test_start_rejects_wrong_identity_approval_or_sequence(harness, invalid):
    approval = harness.ready()
    packet = dict(n=NONCE, q=harness.sequence, o='start', a=approval)
    if invalid == 'wrong_nonce':
        packet['n'] = 'fedcba9876543210'
    elif invalid == 'wrong_hash':
        packet['a'] = 'A'*43
    elif invalid == 'missing_hash':
        del packet['a']
    else:
        packet['q'] += 1
    reply = harness.session.handle(packet)
    assert reply is None or not reply['ok']
    assert harness.session.execution.phase == 'prepared'
    harness.step()
    assert not harness.peer.commands


def test_last_control_duplicate_is_idempotent_but_conflict_and_older_sequence_reject(harness):
    harness.upload()
    packet = dict(n=NONCE, q=0, o='status')
    first = harness.session.handle(packet)
    assert harness.session.handle(packet) == first
    conflict = harness.session.handle(dict(n=NONCE, q=0, o='approval'))
    assert not conflict['ok']
    assert harness.session.handle(dict(n=NONCE, q=1, o='status'))['ok']
    assert not harness.session.handle(packet)['ok']
    assert not harness.peer.commands


def test_control_sequence_exceeds_upload_limit_without_unbounded_replay_acceptance(harness):
    harness.upload()
    for index in range(451):
        reply = harness.session.handle(dict(n=NONCE, q=index, o='status'))
        assert reply['ok']
    assert not harness.session.handle(dict(n=NONCE, q=0, o='status'))['ok']
    assert harness.session.handle(dict(n=NONCE, q=451, o='keep'))['ok']


@pytest.mark.parametrize('sequence', [-2, True, 2**31])
def test_invalid_control_sequence_cannot_change_execution(harness, sequence):
    harness.upload()
    before = harness.session.execution
    reply = harness.session.handle(dict(n=NONCE, q=sequence, o='status'))
    assert reply is None or not reply['ok']
    assert harness.session.execution is before
    assert not harness.peer.commands


def test_mismatched_profile_can_ack_receipt_but_never_authorize_execution(harness):
    harness.envelope['field_profile_revision'] = 'unapproved_profile_revision'
    _, reply = harness.upload()
    assert reply['ok'] and reply['v'] == 1  # Receipt is distinct from execution approval.
    harness.step()
    assert harness.session.execution is None
    assert harness.request('status')['s'] in ('stopping', 'cancelled')
    assert not harness.request('approval')['ok']
    assert not harness.peer.commands


def test_duplicate_packets_do_not_renew_control_lease(harness):
    harness.ready()
    packet = dict(n=NONCE, q=harness.sequence, o='keep')
    assert harness.session.handle(packet)['ok']
    started = harness.now
    while harness.now-started < 4.2:
        harness.step()
        if round((harness.now-started)*100) % 50 == 0:
            harness.session.handle(packet)
    assert harness.session.execution.phase in ('landing', 'cancelled', 'failed')
    assert not harness.session.last_result['can_start']
    assert not any(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 1
                   for message in harness.peer.commands)


def test_radio_lease_expiry_cancels_pending_origin_review_and_waits_for_landing(inputs):
    harness = SessionHarness(inputs, revalidate=True)
    harness.start()
    started = harness.now
    for _ in range(198):
        harness.step()
    assert harness.now-started == pytest.approx(3.96)
    assert harness.session.execution.phase == 'tracking'
    harness.peer.origin_delay_steps = 2
    harness.peer.reset_counter += 1
    result = harness.step()
    assert harness.peer.link.feedback(harness.now)['reference_pending']
    assert result['phase'] == 'tracking' and not result['setpoint_sent']
    point_count = len(harness.peer.points)

    # The RF lease expires before the origin query's 0.1 s deadline. Leave
    # LAND unapplied to prove that transmitting it is not landing evidence.
    for _ in range(3):
        result = harness.step(apply=False)
    feedback = harness.peer.link.feedback(harness.now)
    assert harness.session.execution.reason == 'link_lost'
    assert result['phase'] == 'landing' and not harness.session.can_exit
    assert harness.peer.armed and not feedback['reference_pending']
    assert not feedback['fc_epoch'] and feedback['reference_reset_count'] == 0
    assert feedback['pending_control_command']
    assert len(harness.peer.points) == point_count
    assert any(message.get_type() == 'COMMAND_LONG'
               and message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in harness.peer.port.outgoing)
    harness.peer.apply_outgoing()
    for _ in range(5):
        harness.step()
    assert harness.session.execution.phase == 'cancelled'
    assert harness.session.can_exit and not harness.peer.armed


def test_pose_reply_is_observed_ned_and_stale_pose_is_not_reported_valid(harness):
    harness.upload()
    harness.peer.position = [.123456, -.234567, -.125678]
    harness.step()
    reply = harness.request('pose')
    assert reply['ok'] and reply['v']
    assert reply['p'] == [.123, -.235, -.126]
    for _ in range(17):
        harness.step(observe=False)
    reply = harness.request('pose')
    assert not reply['v'] and 'p' not in reply


@pytest.mark.parametrize('bad_key', ['fc_epoch', 'reference_revision'])
def test_configuration_cannot_supply_live_epoch_or_omit_reference_identity(inputs, bad_key):
    peer = Peer()
    _, reference, limits = deepcopy(inputs)
    if bad_key == 'reference_revision':
        del reference['fc_epoch']
        del reference['reference_revision']
    with pytest.raises(ValueError):
        ExecutionSession(NONCE, peer.link, reference, limits, profile_revision='field_test_01',
                         clock=lambda: 1., wall_clock=lambda: 1001.)
    assert not peer.port.outgoing


def test_prepared_expiry_is_not_extended_by_keepalive(harness):
    harness.upload()
    uploaded = harness.now
    for index in range(1510):
        harness.step()
        if index % 50 == 0:
            harness.request('keep')
    assert harness.now-uploaded > 30.
    assert harness.session.execution.phase in ('landing', 'cancelled', 'failed')
    assert not harness.session.last_result['can_start']
    assert not any(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 1
                   for message in harness.peer.commands)


def test_active_execution_survives_prepared_expiry_with_fresh_keepalive(harness):
    harness.start()
    started = harness.now
    for index in range(1510):
        harness.step()
        if index % 50 == 0:
            assert harness.request('keep')['ok']
    assert harness.now-started > 30.
    assert harness.session.execution.phase == 'tracking'
    assert not harness.session.can_exit


@pytest.mark.parametrize('stop_source', ['operator', 'host_shutdown', 'lease'])
def test_stop_during_pending_arm_keeps_running_until_observed_safe_termination(harness, stop_source):
    # Delay OFFBOARD acknowledgement so ARM remains pending when the 4s lease
    # expires; an ARM with no reply otherwise times out before that lease.
    harness.peer.drop_ack.update((M.MAV_CMD_DO_SET_MODE, M.MAV_CMD_COMPONENT_ARM_DISARM))
    approval = harness.start()
    started = harness.now
    for _ in range(76):
        harness.step()
    harness.peer.drop_ack.remove(M.MAV_CMD_DO_SET_MODE)
    harness.peer.pending_ack.append(M.MAV_CMD_DO_SET_MODE)
    for _ in range(5):
        harness.step()
    assert harness.peer.armed
    assert harness.peer.link.feedback(harness.now)['pending_control_command']
    harness.peer.landed = False
    if stop_source == 'operator':
        reply = harness.session.handle(dict(n=NONCE, q=-1, o='stop'))
        assert reply['ok']
    elif stop_source == 'host_shutdown':
        harness.session.shutdown('host_shutdown')
    else:
        while harness.now-started < 4.02:
            harness.step()
    assert not harness.session.can_exit
    assert harness.peer.link.feedback(harness.now)['pending_control_command']
    points = len(harness.peer.points)
    harness.step()
    assert not harness.session.can_exit and len(harness.peer.points) == points
    for _ in range(260):
        harness.step()
        if harness.session.can_exit:
            break
    assert harness.session.can_exit
    assert not harness.peer.armed and harness.peer.landed
    assert harness.session.execution.phase in ('cancelled', 'failed')
    assert any(message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in harness.peer.commands)
    assert not harness.request('start', a=approval)['ok']


def test_epoch_loss_during_stop_exits_only_after_same_boot_native_auto_disarm(harness):
    approval = harness.start()
    for _ in range(30):
        harness.step()
    previous_session = harness.peer.link.feedback(harness.now)['fc_session_id']
    points = len(harness.peer.points)
    harness.peer.reset_counter += 1
    harness.session.shutdown('host_shutdown')
    harness.step()  # LAND was sent; FC's new grounded state is not received yet.
    assert harness.session.execution.phase == 'landing' and not harness.session.can_exit
    harness.step()  # ACK and grounded/disarmed reports received at the same time.
    assert harness.session.execution.phase == 'landing' and not harness.session.can_exit
    harness.step()  # New heartbeat completes the acknowledged mode transaction.
    assert harness.session.execution.phase == 'landing' and not harness.session.can_exit
    assert not harness.peer.link.feedback(harness.now)['pending_control_command']
    harness.step()  # Both state reports now follow ACK and transaction completion.
    assert not harness.peer.armed and harness.peer.landed
    feedback = harness.peer.link.feedback(harness.now)
    assert not feedback['fc_epoch'] and feedback['fc_session_id'] == previous_session
    assert feedback['boot_continuity_valid']
    assert min(feedback['state_received'], feedback['landed_received']) > max(
        feedback['last_control_ack'], feedback['last_control_finished'])
    assert harness.session.execution.phase == 'failed' and harness.session.can_exit
    assert not harness.session.last_result['can_start']
    assert len(harness.peer.points) == points
    assert not harness.request('start', a=approval)['ok']


@pytest.mark.parametrize('failure', ['stale_odometry', 'boot_reversal', 'changed_session', 'armed'])
def test_reference_lost_stop_rejects_missing_continuity_or_armed_fc(harness, failure):
    harness.start()
    for _ in range(30):
        harness.step()
    previous_session = harness.peer.link.feedback(harness.now)['fc_session_id']
    points = len(harness.peer.points)
    harness.peer.reset_counter += 1
    harness.session.shutdown('host_shutdown')
    harness.step()  # Native LAND submitted; all following evidence is still required.
    if failure == 'stale_odometry':
        harness.peer.odometry_enabled = False
        harness.now += .31
    elif failure == 'boot_reversal':
        harness.peer.port.receive_from_fc(M.MAVLink_odometry_message(
            1_000_000, M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED,
            *harness.peer.position, [1., 0., 0., 0.], *harness.peer.velocity, 0., 0., 0.,
            [float('nan')]*21, [float('nan')]*21,
            harness.peer.reset_counter, M.MAV_ESTIMATOR_TYPE_AUTOPILOT, 0))
    elif failure == 'changed_session':
        replacement = FieldFCLink(harness.peer.port, system_id=1, component_id=1)
        harness.peer.link = harness.session.link = replacement
    for index in range(80):
        if failure == 'armed':
            # A ground report while actually armed must not bypass the origin
            # requirement for issuing DISARM. LAND's idealised peer is overridden.
            harness.peer.armed, harness.peer.landed = True, True
        harness.step()
        assert not harness.session.can_exit
        if failure == 'stale_odometry' and index == 20:
            harness.peer.odometry_enabled = True
    feedback = harness.peer.link.feedback(harness.now)
    if failure == 'changed_session':
        assert feedback['fc_session_id'] != previous_session
        assert feedback['boot_continuity_valid']
    elif failure == 'armed':
        assert feedback['armed'] and feedback['landed']
    else:
        assert not feedback['boot_continuity_valid']
    assert harness.session.execution.phase == 'landing'
    assert not harness.session.last_result['can_start']
    assert len(harness.peer.points) == points
    assert not any(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 0
                   for message in harness.peer.commands)


def test_gap_recovery_reports_exit_block_without_restoring_old_approval(harness):
    approval = harness.start()
    for _ in range(30):
        harness.step()
    harness.peer.odometry_enabled = False
    for _ in range(20):
        harness.step()
    harness.peer.odometry_enabled = True
    for _ in range(10):
        harness.step()
    feedback = harness.peer.link.feedback(harness.now)
    assert feedback['landed'] and not feedback['armed']
    assert not feedback['boot_continuity_valid'] and not feedback['fc_epoch']
    reply = harness.request('status')
    assert reply['ok'] and reply['s'] == 'stopping'
    assert reply['e'] == 'FC_boot_unknown'
    assert not reply['r'] and not reply['x']
    largest = harness.session._reply(2**31-1, ok=True, **harness.session._wire_status())
    assert largest['ok'] and len(prepare.compact(largest).encode()) <= 128
    assert not harness.request('start', a=approval)['ok']
    assert not harness.request('pose')['v']


@pytest.mark.parametrize('disarmed_status', [M.MAV_STATE_STANDBY, M.MAV_STATE_UNINIT])
def test_odometry_only_gap_can_confirm_stop_without_restoring_flight(harness, disarmed_status):
    approval = harness.start()
    harness.peer.stop_ping_enabled = True
    for _ in range(30):
        harness.step()
    assert harness.session.execution.phase == 'tracking'
    harness.peer.disarmed_status = disarmed_status
    harness.peer.odometry_enabled = False
    for _ in range(50):
        harness.step()
    assert not harness.session.can_exit
    points = len(harness.peer.points)
    harness.peer.odometry_enabled = True
    for _ in range(150):
        harness.request('keep')
        harness.step()
        if harness.session.can_exit:
            break
    feedback = harness.peer.link.feedback(harness.now)
    assert harness.session.can_exit
    assert harness.session.execution.phase == 'failed'
    assert feedback['stop_confirmed'] is True
    assert not feedback['boot_continuity_valid'] and not feedback['fc_epoch']
    status = harness.request('status')
    commands = len(harness.peer.commands)
    assert harness.session.execution.reason == 'FC_feedback_or_reference_lost'
    assert not harness.request('start', a=approval)['ok']
    harness.step()
    after = harness.request('status')
    assert all(after[key] == status[key] for key in ('s', 'e', 'r', 'x'))
    assert len(harness.peer.commands) == commands
    assert harness.session.execution.reason == 'FC_feedback_or_reference_lost'
    assert not harness.request('pose')['v']
    assert len(harness.peer.points) == points
    assert not any(m.command == M.MAV_CMD_COMPONENT_ARM_DISARM and m.param1 == 0
                   for m in harness.peer.commands)
    commands = len(harness.peer.commands)
    for _ in range(30):
        harness.step()
    assert len(harness.peer.commands) == commands


def test_missing_stop_ping_echo_resumes_land_instead_of_waiting_forever(harness):
    harness.start()
    for _ in range(30):harness.step()
    harness.peer.odometry_enabled = False
    for _ in range(50):harness.step()
    harness.peer.odometry_enabled = True
    for _ in range(5):harness.step()
    assert harness.peer.link.feedback(harness.now)['stop_confirmation_pending']
    commands = len(harness.peer.commands)
    for _ in range(70):
        harness.request('keep')
        harness.step()
    assert len(harness.peer.commands) > commands
    assert not harness.session.can_exit
    assert not harness.peer.link.feedback(harness.now)['stop_confirmed']


def test_stop_cannot_exit_on_old_ground_snapshot_or_arm_ack_without_new_state(harness):
    harness.start()
    for _ in range(15):
        harness.step()
        if any(message.command == M.MAV_CMD_COMPONENT_ARM_DISARM and message.param1 == 1
               for message in harness.peer.commands):
            break
    assert harness.peer.armed
    # ARM has been delivered, while the last received heartbeat still reports
    # disarmed/grounded. The next genuine FC observation has not arrived yet.
    feedback = harness.peer.link.feedback(harness.now)
    assert not feedback['armed'] and feedback['landed']
    assert feedback['pending_control_command']
    harness.session.shutdown('host_shutdown')
    harness.step(observe=False)
    assert not harness.session.can_exit
    harness.peer.port.receive_from_fc(M.MAVLink_command_ack_message(
        M.MAV_CMD_COMPONENT_ARM_DISARM, M.MAV_RESULT_ACCEPTED,
        target_system=1, target_component=191))
    harness.step(observe=False)
    assert not harness.session.can_exit
    assert harness.session.execution.phase == 'landing'


def receive_encoded(peer, message, now):
    """Cross the real MAVLink byte codec without opening a transport."""
    peer.port.receive_from_fc(message)
    return peer.link.receive(peer.port.recv_msg(), now)


def heartbeat():
    return M.MAVLink_heartbeat_message(
        M.MAV_TYPE_QUADROTOR, M.MAV_AUTOPILOT_PX4,
        M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 3 << 16, M.MAV_STATE_STANDBY, 3)


@pytest.mark.parametrize('heartbeat_age', [None, 2.01])
def test_observation_requests_require_fresh_selected_heartbeat(heartbeat_age):
    peer = Peer()
    if heartbeat_age is not None:
        assert receive_encoded(peer, heartbeat(), 1.)
    assert not peer.link.request_observations(1. if heartbeat_age is None else 1.+heartbeat_age)
    assert not peer.port.outgoing


def test_observation_requests_have_exact_rates_and_ack_does_not_create_readiness():
    peer = Peer()
    assert receive_encoded(peer, heartbeat(), 1.)
    assert peer.link.request_observations(1.02)
    messages = list(peer.port.outgoing)
    assert len(messages) == 2
    assert all(message.get_type() == 'COMMAND_LONG' and
               message.command == M.MAV_CMD_SET_MESSAGE_INTERVAL and
               (message.target_system, message.target_component) == (1, 1)
               for message in messages)
    assert [message.param1 for message in messages] == [
        M.MAVLINK_MSG_ID_ODOMETRY, M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE]
    assert [message.param2 for message in messages] == pytest.approx([1e6/30., 1e6/5.])
    before = peer.link.feedback(1.02)
    assert not before['fc_epoch'] and before['position_received'] is None
    assert not before['pending_control_command'] and not before['mode_ack']
    assert before['last_control_ack'] == before['last_control_finished'] == 0.
    assert receive_encoded(peer, M.MAVLink_command_ack_message(
        M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_RESULT_ACCEPTED,
        target_system=1, target_component=191), 1.04)
    after = peer.link.feedback(1.04)
    for key in ('fc_epoch', 'position_received', 'landed_received', 'pending_control_command',
                'mode_ack', 'mode_ack_received', 'last_control_ack', 'last_control_finished'):
        assert after[key] == before[key]
    assert peer.link.request_observations(1.04)
    assert list(peer.port.outgoing) == messages


@pytest.mark.parametrize('event', [dict(kind='mode', value='OFFBOARD'), dict(kind='arm', value=True)])
def test_first_observation_request_cannot_overlap_pending_control(event):
    peer = Peer()
    peer.prime()
    assert peer.link.send_command(event, 1.04)
    peer.port.outgoing.clear()
    before = peer.link.feedback(1.04)
    assert not peer.link.request_observations(1.06)
    assert not peer.port.outgoing
    assert not receive_encoded(peer, M.MAVLink_command_ack_message(
        M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_RESULT_ACCEPTED,
        target_system=1, target_component=191), 1.08)
    after = peer.link.feedback(1.08)
    assert after['pending_control_command']
    assert not after['mode_ack']
    assert (after['last_control_ack'], after['last_control_finished']) == (
        before['last_control_ack'], before['last_control_finished'])


def test_completed_observation_request_is_idempotent_during_pending_control():
    peer = Peer()
    peer.prime()
    assert peer.link.request_observations(1.04)
    peer.port.outgoing.clear()
    assert peer.link.send_command(dict(kind='arm', value=True), 1.06)
    peer.port.outgoing.clear()
    assert peer.link.request_observations(1.08)
    assert not peer.port.outgoing
    assert receive_encoded(peer, M.MAVLink_command_ack_message(
        M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_RESULT_ACCEPTED,
        target_system=1, target_component=191), 1.10)
    feedback = peer.link.feedback(1.10)
    assert feedback['pending_control_command'] and not feedback['mode_ack']
    assert feedback['last_control_ack'] == feedback['last_control_finished'] == 0.


def test_status_revokes_cached_can_start_when_telemetry_ages_without_tick(harness):
    harness.ready()
    assert harness.session.last_result['can_start']
    harness.now += .32
    assert not harness.session.status()['can_start']
    reply = harness.request('status')
    assert reply['ok'] and not reply['r']
    assert not harness.peer.commands


def test_precommit_stop_sender_exception_keeps_session_alive_until_confirmed_stop(harness, monkeypatch):
    harness.peer.armed, harness.peer.landed = True, False
    original_send = harness.peer.link.send_command
    attempts = []

    def failed_send(event, now):
        attempts.append((event, now))
        raise OSError('synthetic stop transport failure')

    monkeypatch.setattr(harness.peer.link, 'send_command', failed_send)
    for _ in range(27):
        result = harness.step()
        assert result['phase'] == 'landing'
        assert not harness.session.can_exit
    assert len(attempts) >= 2
    assert all(event == dict(kind='mode', value='AUTO.LAND') for event, _ in attempts)
    assert harness.session.execution is None
    monkeypatch.setattr(harness.peer.link, 'send_command', original_send)
    for _ in range(60):
        harness.step()
        if harness.session.can_exit:
            break
    assert harness.session.can_exit
    assert not harness.peer.armed and harness.peer.landed
    assert any(message.command == M.MAV_CMD_DO_SET_MODE and message.param3 == 6
               for message in harness.peer.commands)


def test_shutdown_and_stop_preserve_observed_completed_session(harness):
    harness.start()
    for index in range(12000):
        result = harness.step()
        if result['phase'] == 'completed':
            break
        if index % 50 == 0:
            harness.request('keep')
    assert result['phase'] == 'completed' and harness.session.can_exit
    reason = harness.session.status()['reason']
    commands = len(harness.peer.commands)
    harness.session.shutdown('host_shutdown')
    reply = harness.session.handle(dict(n=NONCE, q=-1, o='stop'))
    assert reply['ok'] and reply['s'] == 'completed'
    result = harness.step()
    assert result['phase'] == 'completed' and result['reason'] == reason
    assert harness.session.can_exit and len(harness.peer.commands) == commands
