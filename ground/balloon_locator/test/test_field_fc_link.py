"""Real MAVLink 2 encode/decode in memory; no ports, FC or flight physics."""
from copy import deepcopy
from io import BytesIO
from itertools import count
import math
from types import SimpleNamespace

import pytest
from pymavlink.dialects.v20 import common as M

from balloon_locator.field_fc_link import FieldFCLink


SEQUENCES = count()
OFFBOARD = dict(kind='mode', value='OFFBOARD')
LAND = dict(kind='mode', value='AUTO.LAND')
ARM = dict(kind='arm', value=True)
DISARM = dict(kind='arm', value=False)


class MemoryWriter(BytesIO):
    """Controllable byte-count result, even when the adapter captures write()."""
    write_behavior = None

    def write(self, data):
        if self.write_behavior is not None:
            return self.write_behavior(data)
        return super().write(data)


def wire(message, source=(1, 1)):
    encoder = M.MAVLink(None, srcSystem=source[0], srcComponent=source[1])
    encoder.seq = next(SEQUENCES) % 256
    packet = message.pack(encoder)
    assert packet[0] == 0xFD
    decoded = M.MAVLink(None).parse_char(packet)
    assert decoded is not None
    return decoded


def heartbeat(*, mode=3, submode=0, armed=False, vehicle=M.MAV_TYPE_QUADROTOR,
              autopilot=M.MAV_AUTOPILOT_PX4, source=(1, 1), system_status=None):
    flags = M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (M.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0)
    if system_status is None:
        system_status = M.MAV_STATE_ACTIVE if armed else M.MAV_STATE_STANDBY
    return wire(M.MAVLink_heartbeat_message(vehicle, autopilot, flags,
        (mode << 16) | (submode << 24), system_status, 3), source)


def landed(value=M.MAV_LANDED_STATE_ON_GROUND, *, source=(1, 1)):
    return wire(M.MAVLink_extended_sys_state_message(M.MAV_VTOL_STATE_UNDEFINED, value), source)


def odometry(boot=1_000_000, *, source=(1, 1), **changes):
    fields = dict(time_usec=boot, frame_id=M.MAV_FRAME_LOCAL_NED,
        child_frame_id=M.MAV_FRAME_LOCAL_NED, x=0., y=0., z=0., q=[1., 0., 0., 0.],
        vx=.1, vy=-.2, vz=.3, rollspeed=0., pitchspeed=0., yawspeed=0.,
        pose_covariance=[math.nan]+[0.]*20, velocity_covariance=[math.nan]+[0.]*20,
        reset_counter=0, estimator_type=M.MAV_ESTIMATOR_TYPE_AUTOPILOT, quality=0)
    fields.update(changes)
    return wire(M.MAVLink_odometry_message(**fields), source)


def ack(command=M.MAV_CMD_DO_SET_MODE, result=M.MAV_RESULT_ACCEPTED,
        *, source=(1, 1), target=(250, 191)):
    return wire(M.MAVLink_command_ack_message(command, result,
        target_system=target[0], target_component=target[1]), source)


def outgoing(buffer):
    parser = M.MAVLink(None)
    messages = parser.parse_buffer(buffer.getvalue()) or []
    buffer.seek(0)
    buffer.truncate()
    return messages


@pytest.fixture
def transport():
    buffer = MemoryWriter()
    connection = SimpleNamespace(mav=M.MAVLink(buffer, srcSystem=250, srcComponent=191),
                                 target_system=1, target_component=1, portdead=False)
    return connection, buffer


@pytest.fixture
def link(transport):
    return FieldFCLink(transport[0], system_id=1, component_id=1)


def establish(link):
    assert link.receive(heartbeat(), 10.)
    assert link.receive(landed(), 10.)
    assert link.receive(odometry(), 10.)
    assert not link.feedback(10.)['fc_epoch']
    assert link.receive(odometry(1_020_000), 10.02)
    feedback = link.feedback(10.02)
    assert feedback['fc_epoch']
    return feedback


def keep_alive(link, now, *, mode=3, armed=False, **heartbeat_changes):
    link.receive(heartbeat(mode=mode, armed=armed, **heartbeat_changes), now)
    link.receive(landed(M.MAV_LANDED_STATE_IN_AIR if armed else M.MAV_LANDED_STATE_ON_GROUND), now)
    link.receive(odometry(round((now-9.)*1e6)), now)


def sample():
    return dict(frame_id='local_ned', position=[1.25, -2.5, -3.75],
                velocity=[.125, -.25, .5], acceleration=[.0625, 0., -.125],
                jerk=[.1, -.2, .3])


def origin(*, source=(1, 1), **changes):
    fields = dict(latitude=473_977_420, longitude=85_455_940, altitude=488_000, time_usec=500_000)
    fields.update(changes)
    return wire(M.MAVLink_gps_global_origin_message(**fields), source)


@pytest.fixture
def reference_link(transport):
    return FieldFCLink(transport[0], reference_tolerance_m=.3, reference_acceleration_m_s2=.6)


def establish_reference(link, buffer):
    assert link.receive(heartbeat(), 10.)
    assert link.receive(landed(), 10.)
    assert link.receive(odometry(), 10.)
    assert link.receive(odometry(1_020_000), 10.02)
    assert not link.feedback(10.02)['fc_epoch']
    assert link.request_observations(10.04)
    messages = outgoing(buffer)
    assert [int(m.param1) for m in messages if m.command == M.MAV_CMD_SET_MESSAGE_INTERVAL] == [
        M.MAVLINK_MSG_ID_ODOMETRY, M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN]
    assert [m.param2 for m in messages if m.command == M.MAV_CMD_SET_MESSAGE_INTERVAL] == pytest.approx([
        1e6/30., 1e6/5., 1e6])
    assert sum(m.command == M.MAV_CMD_REQUEST_MESSAGE for m in messages) == 1
    assert link.receive(origin(), 10.06)
    assert not link.feedback(10.06)['fc_epoch']
    assert link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.08)
    assert link.feedback(10.08)['fc_epoch']
    return link.feedback(10.08)['fc_epoch']


def begin_reset(link):
    assert link.receive(heartbeat(mode=6, armed=True), 10.10)
    assert link.receive(landed(M.MAV_LANDED_STATE_IN_AIR), 10.10)
    assert link.receive(odometry(1_120_000, vx=0., vy=0., vz=0.), 10.12)
    assert link.receive(odometry(1_140_000, vx=0., vy=0., vz=0., reset_counter=1), 10.14)


def test_reference_anchor_and_bounded_reset_require_separate_origin_ack(reference_link, transport):
    link = reference_link
    epoch = establish_reference(link, transport[1])
    begin_reset(link)
    pending = link.feedback(10.14)
    assert pending['fc_epoch'] == epoch and pending['reference_pending'] is True
    assert pending['reference_pending_since'] == 10.14 and pending['reference_reset_count'] == 0
    messages = outgoing(transport[1])
    assert len(messages) == 1 and messages[0].command == M.MAV_CMD_REQUEST_MESSAGE
    assert not link.send_setpoint(sample(), 10.15)
    assert not link.send_command(ARM, 10.15)
    assert not outgoing(transport[1])
    assert link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.16)
    assert link.feedback(10.16)['reference_pending']
    assert link.receive(origin(), 10.18)
    feedback = link.feedback(10.18)
    assert feedback['fc_epoch'] == epoch and not feedback['reference_pending']
    assert feedback['reference_pending_since'] is None and feedback['reference_reset_count'] == 1
    assert feedback['last_control_ack'] == feedback['last_control_finished'] == 0.
    assert link.send_setpoint(sample(), 10.20)
    assert link.receive(odometry(1_220_000, vx=0., vy=0., vz=0., reset_counter=2), 10.22)
    assert not link.feedback(10.22)['fc_epoch']


@pytest.mark.parametrize('values', [(None, .6), (.3, None), (0., .6), (.3, 0.),
    (-.3, .6), (True, .6), (.3, math.nan), (math.inf, .6)])
def test_reference_policy_requires_both_positive_finite_limits(transport, values):
    with pytest.raises(ValueError):
        FieldFCLink(transport[0], reference_tolerance_m=values[0], reference_acceleration_m_s2=values[1])
    assert not transport[1].getvalue()


def start_baseline(link, buffer):
    assert link.receive(heartbeat(), 10.)
    assert link.receive(landed(), 10.)
    assert link.receive(odometry(), 10.)
    assert link.receive(odometry(1_020_000), 10.02)
    assert link.request_observations(10.04)
    outgoing(buffer)


@pytest.mark.parametrize('first', ['origin', 'ack'])
def test_origin_query_accepts_either_response_order_and_is_not_duplicated(reference_link, transport, first):
    link = reference_link
    start_baseline(link, transport[1])
    messages = [origin(), ack(command=M.MAV_CMD_REQUEST_MESSAGE)]
    if first == 'ack':messages.reverse()
    assert link.receive(messages[0], 10.06)
    assert not link.feedback(10.06)['fc_epoch']
    assert link.request_observations(10.07)
    assert not outgoing(transport[1])
    assert link.receive(messages[1], 10.08)
    assert link.feedback(10.08)['fc_epoch']
    assert link.request_observations(10.10)
    assert not outgoing(transport[1])
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.12)


@pytest.mark.parametrize('missing', ['origin', 'ack', 'both'])
def test_missing_baseline_proof_times_out_once_and_late_proof_cannot_restore(reference_link, transport, missing):
    link = reference_link
    start_baseline(link, transport[1])
    if missing == 'origin':assert link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.06)
    if missing == 'ack':assert link.receive(origin(), 10.06)
    for index in range(1, 11):
        now = 10.04+index*.1
        assert link.receive(odometry(round((now-9.)*1e6)), now)
    assert not link.feedback(11.05)['fc_epoch']
    assert 'timeout' in link.feedback(11.05)['observation_error']
    assert not link.receive(origin(), 11.06)
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 11.08)
    assert not link.request_observations(11.10)
    assert not outgoing(transport[1])


@pytest.mark.parametrize('reset', [False, True])
@pytest.mark.parametrize('failure', ['denied', 'send'])
def test_origin_query_failure_is_permanent_and_never_control_ack(reference_link, transport, reset, failure):
    link = reference_link
    if reset:
        establish_reference(link, transport[1])
    elif failure == 'send':
        # Stream writes succeed; only the subsequent baseline query write fails.
        assert link.receive(heartbeat(), 10.)
        assert link.request_observations(10.)
        assert link.receive(landed(), 10.)
        assert link.receive(odometry(), 10.)
        assert link.receive(odometry(1_020_000), 10.02)
        outgoing(transport[1])
    else:
        start_baseline(link, transport[1])
    if failure == 'send':transport[1].write_behavior = lambda data: 0
    if reset:begin_reset(link)
    elif failure == 'send':assert not link.request_observations(10.04)
    if failure == 'denied':
        assert link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE, result=M.MAV_RESULT_DENIED), 10.16)
    transport[1].write_behavior = None
    feedback = link.feedback(10.18)
    assert not feedback['fc_epoch'] and feedback['epoch_error']
    assert bool(feedback['observation_error']) is not reset
    assert feedback['last_control_ack'] == feedback['last_control_finished'] == 0.
    assert not link.receive(origin(), 10.20)
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.22)


@pytest.mark.parametrize('changes', [dict(latitude=900_000_001), dict(longitude=-1_800_000_001),
    dict(time_usec=0), dict(time_usec=1_700_000_000_000_000), dict(time_usec=2_000_000)])
def test_invalid_origin_proof_cannot_anchor(reference_link, transport, changes):
    link = reference_link
    start_baseline(link, transport[1])
    assert not link.receive(origin(**changes), 10.06)
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.08)
    assert not link.feedback(10.08)['fc_epoch']


def test_foreign_or_same_timestamp_origin_ack_cannot_anchor(reference_link, transport):
    link = reference_link
    start_baseline(link, transport[1])
    assert not link.receive(origin(), 10.04)
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.04)
    assert not link.receive(origin(source=(2, 1)), 10.06)
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE, target=(250, 192)), 10.06)
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE, source=(2, 1)), 10.06)
    assert not link.feedback(10.06)['fc_epoch']
    assert link.receive(origin(), 10.08)
    assert link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.10)
    assert link.feedback(10.10)['fc_epoch']


@pytest.mark.parametrize('changes', [dict(latitude=473_977_421), dict(time_usec=500_001)])
def test_origin_notification_change_revokes_epoch_and_preserves_boot(reference_link, transport, changes):
    link = reference_link
    establish_reference(link, transport[1])
    assert link.receive(origin(**changes), 10.10)
    feedback = link.feedback(10.10)
    assert not feedback['fc_epoch'] and feedback['boot_continuity_valid']
    assert feedback['epoch_error'] == 'FC_global_origin_changed'


@pytest.mark.parametrize('failure', ['position', 'velocity', 'second_reset', 'frame', 'invalid',
    'timeout', 'origin_change', 'boot_reverse', 'stop', 'lost_mode', 'command_error'])
def test_pending_reset_rejects_discontinuity_and_late_proof(reference_link, transport, failure):
    link = reference_link
    establish_reference(link, transport[1])
    begin_reset(link)
    assert link.feedback(10.14)['reference_pending']
    changes = dict(vx=0., vy=0., vz=0., reset_counter=1)
    if failure == 'position':changes['x'] = .2
    elif failure == 'velocity':changes['vx'] = .3
    elif failure == 'second_reset':changes['reset_counter'] = 2
    elif failure == 'frame':changes['child_frame_id'] = M.MAV_FRAME_BODY_FRD
    elif failure == 'invalid':changes['x'] = math.nan
    if failure in ('position', 'velocity', 'second_reset', 'frame', 'invalid', 'boot_reverse'):
        link.receive(odometry(900_000 if failure == 'boot_reverse' else 1_160_000, **changes), 10.16)
    elif failure == 'timeout':
        link.feedback(10.241)
    elif failure == 'origin_change':link.receive(origin(latitude=473_977_421), 10.16)
    elif failure == 'stop':assert link.send_command(LAND, 10.16)
    elif failure == 'lost_mode':link.receive(heartbeat(mode=3, armed=True), 10.16)
    else:
        link.command_error = 'synthetic_prior_send_failure'
        link.feedback(10.16)
    now = 10.26
    feedback = link.feedback(now)
    assert not feedback['fc_epoch'] and not feedback['reference_pending']
    assert feedback['reference_pending_since'] is None and feedback['reference_reset_count'] == 0
    assert not link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), now+.01)
    link.receive(origin(), now+.02)
    assert not link.feedback(now+.02)['fc_epoch']


def test_pending_reset_uses_fixed_anchor_not_small_incremental_steps(reference_link, transport):
    link = reference_link
    establish_reference(link, transport[1])
    begin_reset(link)
    assert link.receive(odometry(1_160_000, x=.04, vx=0., vy=0., vz=0., reset_counter=1), 10.16)
    assert link.feedback(10.16)['reference_pending']
    assert link.receive(odometry(1_180_000, x=.08, vx=0., vy=0., vz=0., reset_counter=1), 10.18)
    assert not link.feedback(10.18)['fc_epoch']


def test_bounded_reset_accounts_for_constant_velocity_from_fixed_anchor(reference_link, transport):
    link = reference_link
    epoch = establish_reference(link, transport[1])
    assert link.receive(heartbeat(mode=6, armed=True), 10.10)
    assert link.receive(odometry(1_120_000, vx=.8, vy=0., vz=0.), 10.12)
    assert link.receive(odometry(1_140_000, x=.016, vx=.8, vy=0., vz=0., reset_counter=1), 10.14)
    assert link.feedback(10.14)['reference_pending']
    assert link.receive(odometry(1_200_000, x=.064, vx=.8, vy=0., vz=0., reset_counter=1), 10.20)
    assert link.receive(origin(), 10.21)
    assert link.receive(ack(command=M.MAV_CMD_REQUEST_MESSAGE), 10.22)
    assert link.feedback(10.22)['fc_epoch'] == epoch
    assert link.feedback(10.22)['reference_reset_count'] == 1


@pytest.mark.parametrize(('changes', 'allowed'), [
    (dict(x=.0501), True), (dict(x=.0502), False),
    (dict(vx=.111), True), (dict(vx=.113), False),
    (dict(time_usec=1_430_000), False), (dict(time_usec=1_120_000), False)])
def test_bounded_reset_position_velocity_and_boot_delta_limits(reference_link, transport, changes, allowed):
    link = reference_link
    establish_reference(link, transport[1])
    assert link.receive(heartbeat(mode=6, armed=True), 10.10)
    assert link.receive(odometry(1_120_000, vx=0., vy=0., vz=0.), 10.12)
    fields = dict(vx=0., vy=0., vz=0., reset_counter=1)
    fields.update(changes)
    assert link.receive(odometry(1_140_000, **fields), 10.14)
    assert link.feedback(10.14)['reference_pending'] is allowed
    assert bool(link.feedback(10.14)['fc_epoch']) is allowed


@pytest.mark.parametrize(('speed', 'allowed'), [(1.18, True), (1.20, False), (2.40, False)])
def test_reset_motion_budget_covers_full_point_two_second_pva_gap(reference_link, transport, speed, allowed):
    link = reference_link
    establish_reference(link, transport[1])
    assert link.receive(heartbeat(mode=6, armed=True), 10.10)
    assert link.receive(odometry(1_120_000, vx=speed, vy=0., vz=0.), 10.12)
    assert link.receive(odometry(1_140_000, x=speed*.02, vx=speed, vy=0., vz=0., reset_counter=1), 10.14)
    # At tolerance .3 m: .2*v + .5*.6*.2**2 + .05 <= .3 permits at most 1.19 m/s.
    assert link.feedback(10.14)['reference_pending'] is allowed
    assert bool(link.feedback(10.14)['fc_epoch']) is allowed


@pytest.mark.parametrize('reason', ['speed', 'disarmed', 'mode', 'control_pending'])
def test_reset_revalidation_does_not_start_outside_bounded_context(reference_link, transport, reason):
    link = reference_link
    establish_reference(link, transport[1])
    speed = 3. if reason == 'speed' else 0.
    assert link.receive(heartbeat(mode=3 if reason == 'mode' else 6, armed=reason != 'disarmed'), 10.10)
    assert link.receive(odometry(1_120_000, vx=speed, vy=0., vz=0.), 10.12)
    if reason == 'control_pending':assert link.send_command(LAND, 10.13)
    outgoing(transport[1])
    assert link.receive(odometry(1_140_000, x=speed*.02, vx=speed, vy=0., vz=0., reset_counter=1), 10.14)
    assert not link.feedback(10.14)['fc_epoch']
    assert not link.feedback(10.14)['reference_pending']
    assert not outgoing(transport[1])


def test_constructor_performs_no_send_or_fabricated_observation(link, transport):
    feedback = link.feedback(0.)
    assert transport[1].getvalue() == b''
    assert not feedback['connected'] and not feedback['fc_epoch']
    assert not feedback['mode_ack'] and not feedback['pending_control_command']
    assert feedback.get('position_received') is None
    assert feedback.get('landed_received') is None


def stop_probe(link, transport, *, enabling_failure=None):
    """Actual encoded enabling ACK/state, ODOM-only gap, LAND ACK, then PING."""
    establish(link)
    assert link.request_observations(10.02)
    assert link.send_command(OFFBOARD, 10.04)
    assert link.receive(ack(), 10.06)
    assert link.receive(heartbeat(mode=6), 10.08)
    assert link.send_command(ARM, 10.10)
    if enabling_failure != 'pending_arm':
        assert link.receive(ack(M.MAV_CMD_COMPONENT_ARM_DISARM), 10.12)
    keep_alive(link, 10.14, mode=6, armed=True)
    if enabling_failure == 'past_error':
        link.command_error = 'FC_command_timeout'
    link.feedback(10.46)
    if enabling_failure is None:
        assert link.send_command(LAND, 10.46)
        assert link.receive(ack(), 10.48)
    keep_alive(link, 10.50)
    return [msg for msg in outgoing(transport[1]) if msg.get_type() == 'PING']


def echo_stop_ping(link, ping, now=10.52, **changes):
    fields = dict(time_usec=ping.time_usec, seq=ping.seq, target_system=250, target_component=191)
    source = changes.pop('source', (1, 1))
    fields.update(changes)
    return link.receive(wire(M.MAVLink_ping_message(**fields), source), now)


@pytest.mark.parametrize('status', [M.MAV_STATE_UNINIT, M.MAV_STATE_STANDBY])
@pytest.mark.parametrize('mode,submode', [(3, 0), (6, 0), (4, 6)])
def test_stop_confirmation_requires_echo_and_post_echo_state_span(link, transport, status, mode, submode):
    ping, = stop_probe(link, transport)
    assert (ping.target_system, ping.target_component) == (0, 0)
    assert not link.feedback(10.50)['stop_confirmed']
    assert echo_stop_ping(link, ping)
    state = dict(mode=mode, submode=submode, system_status=status)
    keep_alive(link, 10.52, **state)  # Same batch as PING cannot begin the interval.
    keep_alive(link, 10.54, **state)
    for index in range(1, 11):
        keep_alive(link, 10.54+index*.099, **state)
        assert not link.feedback(10.54+index*.099)['stop_confirmed']
    keep_alive(link, 11.55, **state)
    feedback = link.feedback(11.55)
    assert feedback['stop_confirmed']
    assert not feedback['fc_epoch'] and not feedback['boot_continuity_valid']
    assert not feedback['pending_control_command']
    assert not link.send_command(ARM, 11.56)
    assert not link.send_command(OFFBOARD, 11.56)


@pytest.mark.parametrize('failure', ['pending_arm', 'past_error'])
def test_uncertain_enabling_transaction_cannot_start_stop_probe(link, transport, failure):
    assert stop_probe(link, transport, enabling_failure=failure) == []
    assert not link.feedback(10.50)['stop_confirmation_pending']
    if failure == 'pending_arm':
        assert link.receive(ack(M.MAV_CMD_COMPONENT_ARM_DISARM), 10.52)
        keep_alive(link, 10.54, mode=6, armed=True)
        assert link.send_command(LAND, 10.56)
        assert link.receive(ack(), 10.58)
        keep_alive(link, 10.60)
        assert not link.feedback(10.60)['stop_confirmation_pending']


@pytest.mark.parametrize('changes', [dict(time_usec=0), dict(seq=0), dict(target_system=1),
    dict(target_component=1), dict(source=(2, 1))])
def test_stop_confirmation_rejects_unmatched_echo(link, transport, changes):
    ping, = stop_probe(link, transport)
    # Use a guaranteed mismatch instead of depending on a random nonzero seq.
    if 'seq' in changes:changes = dict(seq=ping.seq ^ 1)
    if 'time_usec' in changes:changes = dict(time_usec=ping.time_usec ^ 1)
    assert not echo_stop_ping(link, ping, **changes)
    for index in range(1, 12):
        keep_alive(link, 10.52+index*.1)
    assert not link.feedback(11.62)['stop_confirmed']
    assert not link.feedback(11.62)['stop_confirmation_pending']


@pytest.mark.parametrize('failure', ['armed', 'airborne', 'startup', 'odometry_gap',
    'portdead', 'receive_error', 'identity', 'frame', 'boot_reversal', 'clock',
    'rejected_land', 'stream_error', 'new_command'])
def test_negative_observation_discards_stop_probe(link, transport, failure):
    ping, = stop_probe(link, transport)
    assert echo_stop_ping(link, ping)
    keep_alive(link, 10.54)
    now = 10.56
    if failure == 'armed':link.receive(heartbeat(armed=True), now)
    elif failure == 'airborne':link.receive(landed(M.MAV_LANDED_STATE_IN_AIR), now)
    elif failure == 'startup':link.receive(heartbeat(mode=1, system_status=0), now)
    elif failure == 'odometry_gap':
        now = 10.86
        link.feedback(now)
    elif failure == 'portdead':
        transport[0].portdead = True
        link.feedback(now)
        transport[0].portdead = False
    elif failure == 'receive_error':link.invalidate('FC_receive_error:OSError')
    elif failure == 'identity':link.receive(heartbeat(autopilot=M.MAV_AUTOPILOT_ARDUPILOTMEGA), now)
    elif failure == 'frame':link.receive(odometry(1_560_000, frame_id=M.MAV_FRAME_BODY_FRD), now)
    elif failure == 'boot_reversal':link.receive(odometry(1_000_000), now)
    elif failure == 'clock':link.feedback(10.53)
    elif failure == 'rejected_land':link.receive(ack(result=M.MAV_RESULT_DENIED), now)
    elif failure == 'stream_error':
        link.request_observations(now)
        link.receive(ack(M.MAV_CMD_SET_MESSAGE_INTERVAL, M.MAV_RESULT_DENIED), now+.001)
    else:
        # Current LAND is observed complete; the next control invalidates proof.
        link.receive(heartbeat(mode=4, submode=6), now)
        assert link.send_command(LAND, now+.001)
    for index in range(1, 15):
        keep_alive(link, now+index*.1)
    feedback = link.feedback(now+1.4)
    assert not feedback['stop_confirmed'] and not feedback['stop_confirmation_pending']
    assert not echo_stop_ping(link, ping, now+1.41)
    assert not feedback['fc_epoch'] and not feedback['boot_continuity_valid']


@pytest.mark.parametrize('mode,submode', [(3, 0), (6, 0), (4, 6)])
@pytest.mark.parametrize('failure', ['armed', 'airborne', 'odometry_gap'])
def test_uninit_stop_candidate_still_requires_ground_disarm_and_fresh_odometry(
        link, transport, mode, submode, failure):
    ping, = stop_probe(link, transport)
    assert echo_stop_ping(link, ping)
    state = dict(mode=mode, submode=submode, system_status=M.MAV_STATE_UNINIT)
    keep_alive(link, 10.54, **state)
    assert link.feedback(10.54)['stop_confirmation_pending']
    now = 10.56
    if failure == 'armed':link.receive(heartbeat(armed=True, **state), now)
    elif failure == 'airborne':link.receive(landed(M.MAV_LANDED_STATE_IN_AIR), now)
    else:
        now = 10.86
        link.feedback(now)
    for index in range(1, 15):
        keep_alive(link, now+index*.1, **state)
    feedback = link.feedback(now+1.4)
    assert not feedback['stop_confirmed'] and not feedback['stop_confirmation_pending']
    assert not feedback['fc_epoch'] and not feedback['boot_continuity_valid']


def test_stop_probe_timeout_does_not_hide_land_command_timeout(link, transport):
    ping, = stop_probe(link, transport)
    assert echo_stop_ping(link, ping)
    keep_alive(link, 10.54)
    # No further heartbeat: ODOM and land packets alone cannot confirm stop.
    for index in range(1, 62):
        now = 10.54+index*.1
        link.receive(odometry(round((now-9.)*1e6)), now)
        link.receive(landed(), now)
    feedback = link.feedback(now)
    assert feedback['command_error'] == 'FC_command_timeout'
    assert not feedback['stop_confirmed'] and not feedback['stop_confirmation_pending']


def test_fc_session_id_is_fixed_per_link_and_boot_evidence_requires_observation(link, transport):
    before = link.feedback(0.)
    assert before['fc_session_id']
    assert before['boot_continuity_valid'] is False
    other = FieldFCLink(transport[0])
    assert other.feedback(0.)['fc_session_id'] != before['fc_session_id']
    establish(link)
    after = link.feedback(10.02)
    assert after['fc_session_id'] == before['fc_session_id']
    assert after['boot_continuity_valid'] is True


@pytest.mark.parametrize('changes', [dict(source=(2, 1)), dict(child_frame_id=M.MAV_FRAME_BODY_FRD),
    dict(estimator_type=M.MAV_ESTIMATOR_TYPE_VISION), dict(quality=-1), dict(x=math.nan),
    dict(time_usec=0), dict(time_usec=1_700_000_000_000_000)])
def test_invalid_or_foreign_odometry_cannot_prove_boot_continuity(link, changes):
    assert not link.receive(odometry(**changes), 10.)
    assert link.feedback(10.)['boot_continuity_valid'] is False


def test_coordinate_reset_keeps_only_fresh_boot_evidence_without_restoring_epoch(link):
    before = establish(link)
    assert link.receive(odometry(1_040_000, reset_counter=1), 10.04)
    after = link.feedback(10.04)
    assert after['fc_session_id'] == before['fc_session_id']
    assert not after['fc_epoch'] and after['epoch_error']
    assert after['boot_continuity_valid'] is True
    assert link.receive(odometry(1_060_000, reset_counter=1), 10.06)
    after = link.feedback(10.06)
    assert after['boot_continuity_valid'] is True
    assert not after['fc_epoch']


@pytest.mark.parametrize('check_before_receive', [False, True])
def test_odometry_gap_after_coordinate_reset_permanently_revokes_boot_evidence(link, check_before_receive):
    establish(link)
    assert link.receive(odometry(1_040_000, reset_counter=1), 10.04)
    assert link.feedback(10.04)['boot_continuity_valid'] is True
    if check_before_receive:
        assert link.feedback(10.35)['boot_continuity_valid'] is False
    # receive() must detect the gap before overwriting its previous receipt time.
    assert link.receive(odometry(1_360_000, reset_counter=1), 10.36)
    assert link.feedback(10.36)['boot_continuity_valid'] is False
    assert link.receive(odometry(1_380_000, reset_counter=1), 10.38)
    assert link.feedback(10.38)['boot_continuity_valid'] is False
    assert not link.feedback(10.38)['fc_epoch']


@pytest.mark.parametrize('established', [False, True])
def test_fc_boot_reversal_revokes_boot_evidence_even_before_epoch_and_never_recovers(link, established):
    if established:
        establish(link)
    else:
        assert link.receive(odometry(), 10.)
    assert link.receive(odometry(900_000), 10.04)
    assert link.feedback(10.04)['boot_continuity_valid'] is False
    keep_alive(link, 10.06)
    keep_alive(link, 10.08)
    assert link.feedback(10.08)['boot_continuity_valid'] is False


@pytest.mark.parametrize('failure', ['clock', 'receive', 'portdead', 'identity', 'frame', 'gap'])
def test_observation_failure_revokes_boot_evidence_stickily(link, transport, failure):
    establish(link)
    now = 10.04
    if failure == 'clock':
        link.feedback(10.01)
    elif failure == 'receive':
        link.invalidate('FC_receive_error:OSError')
    elif failure == 'portdead':
        transport[0].portdead = True
        link.feedback(now)
        transport[0].portdead = False
    elif failure == 'identity':
        link.receive(heartbeat(autopilot=M.MAV_AUTOPILOT_ARDUPILOTMEGA), now)
    elif failure == 'frame':
        link.receive(odometry(1_040_000, child_frame_id=M.MAV_FRAME_BODY_FRD), now)
    else:
        now = 10.35
        link.feedback(now)
    assert link.feedback(now)['boot_continuity_valid'] is False
    keep_alive(link, now+.02)
    keep_alive(link, now+.04)
    assert link.feedback(now+.04)['boot_continuity_valid'] is False


def test_two_increasing_autopilot_odometries_establish_epoch_with_unknown_quality(link):
    feedback = establish(link)
    assert feedback['connected'] and not feedback['armed'] and feedback['landed']
    assert feedback['mode'] == 'POSCTL' and feedback['system_status'] == 3
    assert feedback['position_ned'] == [0., 0., 0.]
    assert feedback['velocity_ned'] == pytest.approx([.1, -.2, .3])
    assert feedback['position_received'] == feedback['velocity_received'] == 10.02
    assert feedback['mode_service_ready'] and feedback['arm_service_ready']
    feedback['position_ned'][0] = 999.
    assert link.feedback(10.02)['position_ned'] == [0., 0., 0.]


@pytest.mark.parametrize('status', [M.MAV_STATE_UNINIT, M.MAV_STATE_BOOT, M.MAV_STATE_CALIBRATING])
def test_initial_estimator_reset_is_accepted_before_standby_but_not_after_epoch(link, status):
    assert link.receive(heartbeat(system_status=status), 10.)
    assert link.receive(landed(), 10.)
    assert link.receive(odometry(), 10.)
    assert link.receive(odometry(1_020_000), 10.02)
    assert not link.feedback(10.02)['fc_epoch']
    assert link.receive(odometry(1_040_000, reset_counter=1), 10.04)
    assert link.feedback(10.04)['epoch_error'] == ''
    assert link.receive(heartbeat(), 10.06)
    assert not link.feedback(10.06)['fc_epoch']
    assert link.receive(odometry(1_080_000, reset_counter=1), 10.08)
    assert link.feedback(10.08)['fc_epoch']
    assert link.receive(odometry(1_100_000, reset_counter=2), 10.10)
    assert not link.feedback(10.10)['fc_epoch']
    assert link.feedback(10.10)['epoch_error'] == 'FC_odometry_reset_or_boot_reversed'
    assert link.receive(heartbeat(), 10.12)
    assert link.receive(odometry(1_120_000, reset_counter=2), 10.12)
    assert not link.feedback(10.12)['fc_epoch']


@pytest.mark.parametrize('changes', [dict(vehicle=M.MAV_TYPE_FIXED_WING),
    dict(vehicle=M.MAV_TYPE_VTOL_DUOROTOR), dict(vehicle=M.MAV_TYPE_GCS),
    dict(autopilot=M.MAV_AUTOPILOT_ARDUPILOTMEGA), dict(source=(2, 1)), dict(source=(1, 191))])
def test_only_selected_px4_multicopter_heartbeat_can_establish_link(link, changes):
    assert not link.receive(heartbeat(**changes), 10.)
    link.receive(landed(), 10.)
    link.receive(odometry(), 10.)
    link.receive(odometry(1_020_000), 10.02)
    feedback = link.feedback(10.02)
    assert not feedback['connected'] and not feedback['fc_epoch']


@pytest.mark.parametrize('changes', [dict(frame_id=M.MAV_FRAME_LOCAL_ENU),
    dict(child_frame_id=M.MAV_FRAME_BODY_FRD), dict(estimator_type=M.MAV_ESTIMATOR_TYPE_VISION),
    dict(quality=-1), dict(x=math.nan), dict(vy=math.inf), dict(source=(2, 1))])
def test_invalid_or_foreign_odometry_cannot_establish_epoch(link, changes):
    link.receive(heartbeat(), 10.)
    link.receive(landed(), 10.)
    assert not link.receive(odometry(**changes), 10.)
    assert not link.receive(odometry(1_020_000, **changes), 10.02)
    assert not link.feedback(10.02)['fc_epoch']


def test_duplicate_odometry_does_not_refresh_receipt_time_or_position(link):
    before = establish(link)
    assert not link.receive(odometry(1_020_000, x=999.), 10.10)
    after = link.feedback(10.10)
    assert after['fc_epoch'] == before['fc_epoch']
    assert after['position_received'] == 10.02 and after['position_ned'] == [0., 0., 0.]


@pytest.mark.parametrize('failure', ['reset', 'backward_boot', 'frame', 'odometry_gap'])
def test_epoch_invalidates_stickily_after_reference_discontinuity(link, failure):
    establish(link)
    now = 10.40 if failure == 'odometry_gap' else 10.04
    changed = {
        'reset': odometry(1_040_000, reset_counter=1),
        'backward_boot': odometry(900_000),
        'frame': odometry(1_040_000, child_frame_id=M.MAV_FRAME_BODY_FRD),
        'odometry_gap': odometry(1_400_000),
    }[failure]
    link.receive(changed, now)
    assert not link.feedback(now)['fc_epoch']
    for index in range(1, 4):
        keep_alive(link, now+index*.02)
    assert not link.feedback(now+.06)['fc_epoch']


def test_heartbeat_timeout_revokes_connection_and_epoch_without_auto_recovery(link):
    establish(link)
    for index in range(1, 22):
        now = 10.02+index*.1
        link.receive(odometry(round((now-9.)*1e6)), now)
    feedback = link.feedback(now)
    assert not feedback['connected'] and not feedback['fc_epoch']
    keep_alive(link, now+.02)
    assert not link.feedback(now+.02)['fc_epoch']


def test_observation_requests_work_with_px4_fixed_heartbeat_interval(link, transport):
    establish(link)
    assert link.request_observations(10.04)
    for message in outgoing(transport[1]):
        assert message.command == M.MAV_CMD_SET_MESSAGE_INTERVAL
        result = (M.MAV_RESULT_FAILED if message.param1 == M.MAVLINK_MSG_ID_HEARTBEAT
                  else M.MAV_RESULT_ACCEPTED)
        assert link.receive(ack(command=message.command, result=result), 10.06)
    feedback = link.feedback(10.06)
    assert feedback['observation_error'] == ''
    assert feedback['fc_epoch'] and feedback['last_control_ack'] == 0.


def test_rejected_required_observation_request_remains_a_latched_error(link):
    establish(link)
    assert link.request_observations(10.04)
    assert link.receive(ack(command=M.MAV_CMD_SET_MESSAGE_INTERVAL,
                            result=M.MAV_RESULT_FAILED), 10.06)
    error = f'FC_observation_request_rejected:{M.MAV_RESULT_FAILED}'
    assert link.feedback(10.06)['observation_error'] == error
    assert link.receive(ack(command=M.MAV_CMD_SET_MESSAGE_INTERVAL), 10.08)
    assert link.feedback(10.08)['observation_error'] == error
    assert not link.request_observations(10.08)


def test_local_clock_reversal_revokes_epoch_and_enabling_commands(link):
    establish(link)
    assert not link.feedback(10.01)['fc_epoch']
    keep_alive(link, 10.04)
    keep_alive(link, 10.06)
    assert not link.feedback(10.06)['fc_epoch']
    assert not link.send_command(OFFBOARD, 10.08)


@pytest.mark.parametrize('boot', [0, 1_700_000_000_000_000])
def test_epoch_or_zero_odometry_timestamp_cannot_be_used_as_fc_boot_clock(link, boot):
    link.receive(heartbeat(), 10.)
    link.receive(landed(), 10.)
    assert not link.receive(odometry(boot), 10.)
    assert not link.feedback(10.)['fc_epoch']


def test_local_position_without_reset_counter_is_not_an_odometry_substitute(link):
    link.receive(heartbeat(), 10.)
    link.receive(landed(), 10.)
    message = wire(M.MAVLink_local_position_ned_message(1000, 1., 2., -3., .1, .2, .3))
    assert not link.receive(message, 10.02)
    feedback = link.feedback(10.02)
    assert not feedback['fc_epoch'] and feedback['position_received'] is None


def test_mavutil_target_changes_do_not_reroute_exact_pva(link, transport):
    establish(link)
    connection, buffer = transport
    connection.target_system, connection.target_component = 42, 195
    point = sample()
    before = deepcopy(point)
    assert link.send_setpoint(point, 10.04)
    messages = outgoing(buffer)
    assert len(messages) == 1
    message = messages[0]
    assert message.get_type() == 'SET_POSITION_TARGET_LOCAL_NED'
    assert (message.target_system, message.target_component) == (1, 1)
    assert message.coordinate_frame == M.MAV_FRAME_LOCAL_NED
    assert message.type_mask == M.POSITION_TARGET_TYPEMASK_YAW_IGNORE | M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
    assert [message.x, message.y, message.z] == point['position']
    assert [message.vx, message.vy, message.vz] == point['velocity']
    assert [message.afx, message.afy, message.afz] == point['acceleration']
    assert 'jerk' not in message.to_dict() and point == before


def test_existing_signing_configuration_produces_verifiable_signed_pva(link, transport):
    establish(link)
    connection, buffer = transport
    fake_key = bytes(range(32))  # Synthetic fixture only; never load credentials.
    connection.mav.signing.secret_key = fake_key
    connection.mav.signing.sign_outgoing = True
    connection.mav.signing.link_id = 7
    connection.mav.signing.timestamp = 123456
    assert link.send_setpoint(sample(), 10.04)
    packet = buffer.getvalue()
    assert packet[2] & M.MAVLINK_IFLAG_SIGNED
    decoder = M.MAVLink(None)
    decoder.signing.secret_key = fake_key
    decoded = decoder.parse_char(packet)
    assert decoded.get_type() == 'SET_POSITION_TARGET_LOCAL_NED'
    assert [decoded.x, decoded.y, decoded.z] == sample()['position']
    wrong_decoder = M.MAVLink(None)
    wrong_decoder.signing.secret_key = bytes(reversed(range(32)))
    with pytest.raises(M.MAVError, match='signature'):
        wrong_decoder.parse_char(packet)


@pytest.mark.parametrize(('key', 'value'), [('frame_id', 'world_z_up'),
    ('position', [0., 0.]), ('velocity', [0., math.nan, 0.]),
    ('acceleration', [True, 0., 0.]), ('jerk', [0., math.inf, 0.])])
def test_invalid_setpoint_is_rejected_before_any_write(link, transport, key, value):
    establish(link)
    point = sample()
    point[key] = value
    with pytest.raises(ValueError):
        link.send_setpoint(point, 10.04)
    assert outgoing(transport[1]) == []


def test_send_failure_is_not_reported_as_success_or_actual_ack(link, transport):
    establish(link)
    before = link.feedback(10.02)['last_control_ack']
    def fail_write(data):
        raise OSError('synthetic write failure')
    transport[1].write_behavior = fail_write
    assert not link.send_setpoint(sample(), 10.04)
    feedback = link.feedback(10.04)
    assert feedback['command_error']
    assert feedback['last_control_ack'] == before


@pytest.mark.parametrize('kind', ['setpoint', 'command'])
def test_serial_writer_portdead_failure_is_not_a_successful_send(link, transport, kind):
    establish(link)
    connection, buffer = transport
    def fail_write(data):
        # mavserial can swallow an OSError and expose it through portdead.
        connection.portdead = True
        return len(data)
    buffer.write_behavior = fail_write
    sent = (link.send_setpoint(sample(), 10.04) if kind == 'setpoint'
            else link.send_command(OFFBOARD, 10.04))
    assert not sent
    feedback = link.feedback(10.04)
    assert feedback['command_error'] and not feedback['pending_control_command']
    assert feedback['last_control_ack'] == 0.


@pytest.mark.parametrize('kind', ['setpoint', 'command'])
@pytest.mark.parametrize('reported', ['zero', 'short', 'negative', 'none'])
def test_unconfirmed_byte_count_never_becomes_success_or_pending_ack(link, transport, kind, reported):
    establish(link)
    transport[1].write_behavior = lambda data: {
        'zero': 0, 'short': len(data)-1, 'negative': -1, 'none': None,
    }[reported]
    sent = (link.send_setpoint(sample(), 10.04) if kind == 'setpoint'
            else link.send_command(OFFBOARD, 10.04))
    assert not sent
    feedback = link.feedback(10.04)
    assert feedback['command_error'] and not feedback['pending_control_command']
    assert feedback['last_control_ack'] == 0.
    assert feedback['last_control_finished'] == (10.04 if kind == 'command' else 0.)


def test_pva_failure_preserves_pending_arm_until_its_timeout_then_allows_stop(link, transport):
    establish(link)
    assert link.send_command(ARM, 10.04)
    outgoing(transport[1])
    before = link.feedback(10.04)
    transport[1].write_behavior = lambda data: 0
    assert not link.send_setpoint(sample(), 10.06)
    feedback = link.feedback(10.06)
    assert feedback['pending_control_command']
    assert feedback['last_control_finished'] == before['last_control_finished']
    assert feedback['last_control_ack'] == before['last_control_ack']
    transport[1].write_behavior = None
    assert not link.send_command(LAND, 10.08)
    assert link.feedback(10.08)['last_control_finished'] == before['last_control_finished']
    for index in range(1, 32):
        now = 10.08+index*.1
        keep_alive(link, now)
        feedback = link.feedback(now)
    assert not feedback['pending_control_command']
    assert feedback['last_control_finished'] >= 13.04
    assert feedback['last_control_ack'] == before['last_control_ack']
    assert link.send_command(LAND, now+.02)
    command = outgoing(transport[1])[0]
    assert command.command == M.MAV_CMD_DO_SET_MODE
    assert command.param2 == 4. and command.param3 == 6.


def test_offboard_ack_is_not_mode_or_arm_feedback(link, transport):
    establish(link)
    assert link.send_command(OFFBOARD, 10.04)
    command = outgoing(transport[1])[0]
    assert command.command == M.MAV_CMD_DO_SET_MODE
    assert (command.target_system, command.target_component) == (1, 1)
    assert command.param1 == M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED and command.param2 == 6.
    assert link.receive(ack(), 10.06)
    feedback = link.feedback(10.06)
    assert feedback['mode_ack'] and feedback['mode_ack_received'] == 10.06
    assert feedback['mode'] == 'POSCTL' and not feedback['armed']
    assert feedback['pending_control_command']
    assert link.receive(heartbeat(mode=6), 10.08)
    feedback = link.feedback(10.08)
    assert feedback['mode'] == 'OFFBOARD' and not feedback['armed']
    assert not feedback['pending_control_command']
    assert feedback['last_control_ack'] == 10.06 and feedback['last_control_finished'] == 10.08


@pytest.mark.parametrize('reset_epoch', [False, True])
def test_land_ack_completes_on_new_actual_landing_even_if_px4_mode_has_changed(link, reset_epoch):
    establish(link)
    if reset_epoch:
        assert link.receive(odometry(1_030_000, reset_counter=1), 10.03)
        assert not link.feedback(10.03)['fc_epoch']
    assert link.send_command(LAND, 10.04)
    assert link.receive(ack(), 10.06)
    assert link.receive(landed(), 10.08)
    assert link.receive(odometry(1_100_000, reset_counter=int(reset_epoch)), 10.10)
    assert link.receive(heartbeat(mode=6), 10.12)
    feedback = link.feedback(10.12)
    assert feedback['mode'] == 'OFFBOARD' and not feedback['armed'] and feedback['landed']
    assert not feedback['pending_control_command']
    assert feedback['last_control_ack'] == 10.06 and feedback['last_control_finished'] == 10.12
    assert feedback['command_error'] == ''


@pytest.mark.parametrize('missing', ['ack', 'post_ack_state', 'post_ack_landed', 'landed_same_ack',
    'landed', 'disarmed', 'boot_continuity', 'fresh_odometry', 'fresh_landed'])
def test_land_transaction_stays_pending_without_all_actual_landing_evidence(link, missing):
    establish(link)
    assert link.send_command(LAND, 10.04)
    if missing != 'ack':
        assert link.receive(ack(), 10.06)
    if missing == 'post_ack_state':
        assert link.receive(landed(), 10.06)
        assert link.receive(heartbeat(mode=6), 10.06)
        assert link.feedback(10.06)['pending_control_command']
        return
    if missing == 'landed_same_ack':
        assert link.receive(landed(), 10.06)
    elif missing != 'post_ack_landed':
        assert link.receive(landed(M.MAV_LANDED_STATE_IN_AIR if missing == 'landed'
                                   else M.MAV_LANDED_STATE_ON_GROUND), 10.08)
    if missing == 'boot_continuity':
        link.invalidate('FC_receive_error:OSError')
    now = 10.12
    if missing == 'fresh_landed':
        for index in range(1, 22):
            now = 10.08+index*.1
            assert link.receive(odometry(round((now-9.)*1e6)), now)
            assert link.receive(heartbeat(mode=6, armed=True), now)
        now += .02
    elif missing == 'fresh_odometry':
        now = 10.36
    else:
        assert link.receive(odometry(1_100_000), 10.10)
    assert link.receive(heartbeat(mode=6, armed=missing == 'disarmed'), now)
    assert link.feedback(now)['pending_control_command']
    assert link.feedback(now)['last_control_finished'] == 0.


def test_landing_observed_before_land_ack_does_not_complete_transaction(link):
    establish(link)
    assert link.send_command(LAND, 10.04)
    assert link.receive(landed(), 10.06)
    assert link.receive(heartbeat(mode=6), 10.08)
    assert link.receive(ack(), 10.10)
    assert link.receive(heartbeat(mode=6), 10.12)
    assert link.feedback(10.12)['pending_control_command']


def test_rejected_land_ack_is_not_converted_into_success_by_landing(link):
    establish(link)
    assert link.send_command(LAND, 10.04)
    assert link.receive(ack(result=M.MAV_RESULT_DENIED), 10.06)
    assert link.receive(landed(), 10.08)
    assert link.receive(heartbeat(mode=6), 10.10)
    feedback = link.feedback(10.10)
    assert feedback['command_error']
    assert feedback['last_control_finished'] == feedback['last_control_ack'] == 10.06


@pytest.mark.parametrize('event', [OFFBOARD, ARM])
def test_actual_landing_cannot_substitute_for_enabling_command_observation(link, event):
    establish(link)
    assert link.send_command(event, 10.04)
    command = M.MAV_CMD_DO_SET_MODE if event == OFFBOARD else M.MAV_CMD_COMPONENT_ARM_DISARM
    assert link.receive(ack(command=command), 10.06)
    assert link.receive(landed(), 10.08)
    assert link.receive(heartbeat(mode=3), 10.10)
    assert link.feedback(10.10)['pending_control_command']


def test_actual_mode_observed_before_ack_does_not_finish_command(link):
    establish(link)
    assert link.send_command(OFFBOARD, 10.04)
    assert link.receive(heartbeat(mode=6), 10.06)
    assert link.receive(ack(), 10.08)
    feedback = link.feedback(10.08)
    assert feedback['mode'] == 'OFFBOARD' and feedback['pending_control_command']
    assert link.receive(heartbeat(mode=6), 10.10)
    assert not link.feedback(10.10)['pending_control_command']


def test_accepted_ack_times_out_if_requested_mode_is_never_observed(link):
    establish(link)
    assert link.send_command(OFFBOARD, 10.04)
    assert link.receive(ack(), 10.06)
    for index in range(1, 52):
        now = 10.06+index*.1
        keep_alive(link, now)
        feedback = link.feedback(now)
    assert feedback['mode'] == 'POSCTL'
    assert feedback['command_error'] and not feedback['pending_control_command']
    assert feedback['last_control_ack'] == 10.06
    assert feedback['last_control_finished'] >= 15.04
    assert link.send_command(LAND, now+.02)


@pytest.mark.parametrize('changes', [dict(source=(2, 1)), dict(source=(1, 191)),
    dict(target=(251, 191)), dict(target=(250, 192)), dict(command=M.MAV_CMD_COMPONENT_ARM_DISARM)])
def test_unrelated_ack_does_not_complete_or_confirm_pending_command(link, changes):
    establish(link)
    before = link.feedback(10.02)['last_control_ack']
    assert link.send_command(OFFBOARD, 10.04)
    assert not link.receive(ack(**changes), 10.06)
    feedback = link.feedback(10.06)
    assert feedback['pending_control_command'] and not feedback['mode_ack']
    assert feedback['last_control_ack'] == before


@pytest.mark.parametrize('result', [M.MAV_RESULT_DENIED, M.MAV_RESULT_UNSUPPORTED])
def test_rejected_command_records_actual_reply_without_mode_approval_and_allows_land(link, transport, result):
    establish(link)
    assert link.send_command(OFFBOARD, 10.04)
    outgoing(transport[1])
    assert link.receive(ack(result=result), 10.06)
    feedback = link.feedback(10.06)
    assert not feedback['pending_control_command'] and feedback['command_error']
    assert not feedback['mode_ack']
    assert feedback['last_control_ack'] == feedback['last_control_finished'] == 10.06
    assert link.send_command(LAND, 10.08)
    command = outgoing(transport[1])[0]
    assert command.command == M.MAV_CMD_DO_SET_MODE
    assert command.param2 == 4. and command.param3 == 6.


@pytest.mark.parametrize('progress_ack', [False, True])
def test_ack_timeout_releases_pending_without_fake_ack_and_ignores_late_ack(link, progress_ack):
    establish(link)
    before = link.feedback(10.02)['last_control_ack']
    assert link.send_command(ARM, 10.04)
    for index in range(1, 32):
        now = 10.04+index*.1
        keep_alive(link, now)
        if progress_ack and index == 20:
            link.receive(ack(M.MAV_CMD_COMPONENT_ARM_DISARM, M.MAV_RESULT_IN_PROGRESS), now)
        feedback = link.feedback(now)
    assert not feedback['pending_control_command'] and feedback['command_error']
    # IN_PROGRESS proves receipt, not a final disposition of the ARM request.
    actual_ack = before
    assert feedback['last_control_finished'] >= 13.04 and feedback['last_control_ack'] == actual_ack
    assert not link.receive(ack(M.MAV_CMD_COMPONENT_ARM_DISARM), now+.01)
    assert link.feedback(now+.01)['last_control_ack'] == actual_ack
    assert link.send_command(DISARM, now+.02)


@pytest.mark.parametrize('event,command', [
    (OFFBOARD, M.MAV_CMD_DO_SET_MODE), (ARM, M.MAV_CMD_COMPONENT_ARM_DISARM),
    (DISARM, M.MAV_CMD_COMPONENT_ARM_DISARM),
])
def test_progress_reply_is_not_final_control_ack(link, event, command):
    establish(link)
    previous = link.feedback(10.02)['last_control_ack']
    assert link.send_command(event, 10.04)
    assert link.receive(ack(command, M.MAV_RESULT_IN_PROGRESS), 10.06)
    feedback = link.feedback(10.06)
    assert feedback['pending_control_command']
    assert feedback['last_control_ack'] == previous
    assert not feedback['mode_ack']
    assert link.receive(ack(command), 10.08)
    feedback = link.feedback(10.08)
    assert feedback['last_control_ack'] == 10.08
    assert feedback['pending_control_command']  # A new state observation is still required.


@pytest.mark.parametrize(('system', 'component'), [(0, 1), (1, 0), (256, 1), (1, 256), (True, 1)])
def test_invalid_selected_source_ids_fail_without_io(transport, system, component):
    with pytest.raises(ValueError):
        FieldFCLink(transport[0], system_id=system, component_id=component)
    assert transport[1].getvalue() == b''


@pytest.mark.parametrize('event', [{}, dict(kind='arm', value=1),
    dict(kind='mode', value='POSCTL'), dict(kind='vtol', value='FW')])
def test_non_contract_command_cannot_write_any_packet(link, transport, event):
    establish(link)
    with pytest.raises(ValueError):
        link.send_command(event, 10.04)
    assert outgoing(transport[1]) == []


@pytest.mark.parametrize('now', [-1., math.nan, math.inf, True])
def test_invalid_local_clock_cannot_send(link, transport, now):
    with pytest.raises(ValueError):
        link.send_setpoint(sample(), now)
    assert transport[1].getvalue() == b''
