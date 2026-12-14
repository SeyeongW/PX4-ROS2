"""Pure fake-FC contract checks; no ROS, transport, hardware or flight physics.

The route follower below copies the previous requested point into fake feedback.
It tests decisions and exact-curve reuse, never vehicle tracking performance.
"""
from copy import deepcopy
import math

import pytest

from balloon_locator.field_execution import FieldExecution
from balloon_locator.field_trajectory import sample_fc
from balloon_locator.station_prepare import normalize
from jol_perception.observation_path import build_plan


DT = .02
LAND = dict(kind='mode', value='AUTO.LAND')
OFFBOARD = dict(kind='mode', value='OFFBOARD')
ARM = dict(kind='arm', value=True)
DISARM = dict(kind='arm', value=False)


@pytest.fixture
def inputs():
    home, target = [3., 0., -1.], [15., 0., 7.]
    limits = dict(max_speed=1.5, max_acceleration=.6, max_jerk=1.2,
                  horizontal_limit_m=65., height_limit_m=25.,
                  start_tolerance_m=.3, arrival_tolerance_m=.3,
                  max_target_age_s=30.)
    envelope = normalize(dict(action='prepare', field_profile_revision='field_test_01',
        home_source='manual_user', frame_id='world_z_up', target_source='camera_size_estimate',
        target_stamp_sec=1000., home_world=home, target_world=target,
        local_geometry_ready=True, command_ready=False,
        plan=dict(build_plan(home, target, takeoff_height=3., max_speed=1.5,
                             max_acceleration=.6, max_jerk=1.2), target_world=list(target))))
    reference = dict(schema_version=1, world_frame='world_z_up', fc_frame='local_ned',
                     origin_world=home, north_yaw_world_rad=0., ground_z_world_m=-1.2,
                     reference_revision='ref1', fc_epoch='boot1', verified=True)
    return envelope, reference, limits


def fake_feedback(now, **changes):
    """Explicit fake FC observations, with independent receipt times."""
    result = dict(fc_epoch='boot1', position_ned=[0., 0., 0.], velocity_ned=[0., 0., 0.],
                  position_received=now, velocity_received=now,
                  state_received=now, landed_received=now,
                  connected=True, armed=False, mode='POSCTL', system_status=3,
                  landed=True, mode_ack=False, mode_ack_received=now, command_error='',
                  mode_service_ready=True, arm_service_ready=True,
                  pending_control_command=False, last_control_ack=max(0., now-DT),
                  last_control_finished=max(0., now-DT))
    result.update(changes)
    return result


def tick(execution, now, **changes):
    """Fake successful sender: acknowledge only an actually returned point."""
    result = execution.tick(now, fake_feedback(now, **changes), wall_time=1000.+now)
    if result['setpoint'] is not None:
        execution.observe_setpoint_sent(now)
    return result


def prestream(execution):
    for index in range(61):
        now = index*DT
        result = tick(execution, now)
        assert result['phase'] == 'prepared'
        assert result['commands'] == []
    assert result['can_start']
    return now, result


def begin_tracking(execution, *, arm_ack_observed=True):
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    now += DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    now += DT
    result = tick(execution, now, mode='OFFBOARD', mode_ack=True)
    assert result['phase'] == 'arming' and result['commands'] == [ARM]
    now += DT
    changes = dict(mode='OFFBOARD', mode_ack=True, armed=True, landed=False, system_status=4)
    if not arm_ack_observed:
        changes.update(last_control_ack=now-2.*DT, last_control_finished=now-DT)
    result = tick(execution, now, **changes)
    assert result['phase'] == 'tracking'
    return now, result


def test_prepared_holds_exact_start_but_never_autostarts(inputs):
    before = deepcopy(inputs)
    execution = FieldExecution(*inputs, now=0.)
    expected = sample_fc(inputs[0]['plan'], 0., inputs[1])
    result = tick(execution, 0.)
    assert not result['can_start']
    assert result['feedback_valid']
    for index in range(1, 251):
        result = tick(execution, index*DT)
        assert result['phase'] == 'prepared' and result['commands'] == []
        assert result['setpoint']['frame_id'] == 'local_ned'
        assert result['setpoint']['position'] == expected['position']
        for key in ('velocity', 'acceleration', 'jerk'):
            assert result['setpoint'][key] == [0., 0., 0.]
    assert result['can_start']
    assert result['approval_sha256'] == execution.approval_sha256
    assert inputs == before


def test_mismatched_plan_target_is_rejected_before_execution_approval(inputs):
    envelope, reference, limits = deepcopy(inputs)
    envelope['target_world'][1] += 20.
    with pytest.raises(ValueError, match='target_mismatch'):
        FieldExecution(envelope, reference, limits)


def test_missing_fc_feedback_cannot_become_ready(inputs):
    execution = FieldExecution(*inputs)
    for index in range(61):
        result = execution.tick(index*DT, {}, wall_time=1000.+index*DT)
        assert not result['can_start']
        assert not result['feedback_valid']
        assert result['commands'] == []
    assert not execution.start(execution.approval_sha256, 1.2, {}, 1001.2)


@pytest.mark.parametrize('changes', [
    dict(position_received=-1.), dict(state_received=-2.), dict(landed_received=-2.),
    dict(position_received=2.), dict(state_received=2.), dict(landed_received=2.),
    dict(connected=False), dict(landed=False), dict(armed=True), dict(system_status=4),
    dict(fc_epoch='boot2'), dict(position_ned=[.31, 0., 0.]), dict(velocity_ned=[.11, 0., 0.]),
    dict(position_ned=[math.nan, 0., 0.]), dict(velocity_ned=[math.inf, 0., 0.]),
])
def test_start_requires_fresh_matching_stationary_ground_fc(inputs, changes):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert not execution.start(execution.approval_sha256, now,
                               fake_feedback(now, **changes), 1000.+now)
    assert execution.phase != 'arming'
    assert ARM not in tick(execution, now+DT, **changes)['commands']


@pytest.mark.parametrize('wall_time', [999., 1031., math.nan, math.inf])
def test_start_rejects_future_old_or_nonfinite_target_age(inputs, wall_time):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert not execution.start(execution.approval_sha256, now, fake_feedback(now), wall_time)


def test_start_requires_continuous_prestream_and_exact_approval(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert not execution.start('0'*64, now, fake_feedback(now), 1000.+now)
    now += .21
    result = tick(execution, now)
    assert not result['can_start']
    assert not execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)


@pytest.mark.parametrize('velocity_stamp', [None, -.31, .01, -.11])
def test_start_rejects_missing_old_future_or_unsynchronized_velocity(inputs, velocity_stamp):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    feedback = fake_feedback(now)
    if velocity_stamp is None:
        del feedback['velocity_received']
    else:
        feedback['velocity_received'] = now+velocity_stamp
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)
    assert execution.phase == 'prepared'


@pytest.mark.parametrize(('key', 'value'), [
    ('mode_service_ready', False), ('arm_service_ready', False),
    ('mode_service_ready', None), ('arm_service_ready', None),
    ('pending_control_command', True), ('pending_control_command', None),
])
def test_start_rejects_unready_or_unspecified_command_channels(inputs, key, value):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    feedback = fake_feedback(now)
    if value is None:
        del feedback[key]
    else:
        feedback[key] = value
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)
    assert execution.phase == 'prepared'


def test_generated_but_unsent_setpoints_do_not_count_as_prestream(inputs):
    execution = FieldExecution(*inputs)
    for index in range(101):
        now = index*DT
        # Deliberately omit the sender's observe_setpoint_sent callback.
        result = execution.tick(now, fake_feedback(now), wall_time=1000.+now)
        assert result['setpoint'] is not None
    assert not result['can_start']
    assert not execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)


@pytest.mark.parametrize('invalid', ['missing_finished', 'future_finished', 'ack_after_finished'])
def test_start_requires_explicit_ordered_command_completion_times(inputs, invalid):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    feedback = fake_feedback(now)
    if invalid == 'missing_finished':
        del feedback['last_control_finished']
    elif invalid == 'future_finished':
        feedback['last_control_finished'] = now+DT
    else:
        feedback['last_control_ack'] = now
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)
    assert execution.phase == 'prepared'


def test_ack_while_awaiting_actual_state_is_fresh_but_not_idle(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    feedback = fake_feedback(now, pending_control_command=True,
                             last_control_ack=now, last_control_finished=now-DT)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['feedback_valid']
    assert not result['can_start']
    assert result['commands'] == []
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)


def test_recorded_command_failure_blocks_new_start(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    feedback = fake_feedback(now, command_error='command_ack_timeout:176')
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)
    assert execution.phase == 'prepared'
    assert not execution.pending


@pytest.mark.parametrize('alter', ['path', 'reference', 'limits', 'provenance'])
def test_approval_binds_path_reference_limits_and_provenance(inputs, alter):
    original = FieldExecution(*inputs)
    changed = deepcopy(inputs)
    if alter == 'path':
        changed[0]['plan']['segments'][1]['control_points'][1][0] += .01
    elif alter == 'reference':
        changed[1]['reference_revision'] = 'ref2'
    elif alter == 'limits':
        changed[2]['horizontal_limit_m'] = 64.
    else:
        changed[0]['field_profile_revision'] = 'field_test_02'
    other = FieldExecution(*changed)
    assert len(original.approval_sha256) == 64
    assert original.approval_sha256 != other.approval_sha256
    now, _ = prestream(other)
    assert not other.start(original.approval_sha256, now, fake_feedback(now), 1000.+now)


def test_mode_ack_is_not_actual_mode_or_actual_arming(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    assert execution.phase == 'arming'
    now += DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    for _ in range(10):
        now += DT
        result = tick(execution, now, mode_ack=True)
        assert result['phase'] == 'arming' and result['commands'] == []
    now += DT
    result = tick(execution, now, mode_ack=True, mode='OFFBOARD')
    assert result['phase'] == 'arming' and result['commands'] == [ARM]
    for _ in range(10):
        now += DT
        result = tick(execution, now, mode_ack=True, mode='OFFBOARD')
        assert result['phase'] == 'arming' and result['commands'] == []
    now += DT
    result = tick(execution, now, mode='OFFBOARD', mode_ack=True, armed=True,
                  landed=False, system_status=4)
    assert result['phase'] == 'tracking'
    assert not execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)


@pytest.mark.parametrize('ack_offset', [-1., 0., 1.])
def test_stale_equal_or_future_mode_ack_cannot_authorize_arm(inputs, ack_offset):
    execution = FieldExecution(*inputs)
    approved, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, approved, fake_feedback(approved), 1000.+approved)
    now = approved+DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    for _ in range(10):
        now += DT
        result = tick(execution, now, mode='OFFBOARD', mode_ack=True,
                      mode_ack_received=approved+ack_offset)
        assert result['phase'] == 'arming'
        assert result['commands'] == []
    now += DT
    result = tick(execution, now, mode='OFFBOARD', mode_ack=True, mode_ack_received=now)
    assert result['phase'] == 'arming' and result['commands'] == [ARM]


def test_preapproval_fc_state_cannot_confirm_new_mode_or_arm(inputs):
    execution = FieldExecution(*inputs)
    approved, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, approved, fake_feedback(approved), 1000.+approved)
    now = approved+DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    for _ in range(10):
        now += DT
        result = tick(execution, now, mode='OFFBOARD', mode_ack=True, armed=True,
                      state_received=approved, landed=False, system_status=4)
        assert result['phase'] == 'arming' and result['commands'] == []
        assert result['setpoint']['position'] == [0., 0., 0.]


def test_tracking_reuses_received_exact_pvaj_and_isolates_input_mutation(inputs):
    before = deepcopy(inputs)
    execution = FieldExecution(*inputs)
    started, result = begin_tracking(execution)
    # Mutating the caller's dictionaries must not alter the approved execution.
    inputs[0]['plan']['segments'][1]['control_points'][1][0] += 500.
    inputs[1]['origin_world'][0] += 100.
    inputs[2]['max_speed'] = 100.
    for index in range(1, 301):
        now = started+index*DT
        result = tick(execution, now, position_ned=result['setpoint']['position'],
                      velocity_ned=result['setpoint']['velocity'], armed=True,
                      mode='OFFBOARD', landed=False, system_status=4)
        assert result['phase'] == 'tracking'
        expected = sample_fc(before[0]['plan'], now-started, before[1])
        for key in ('position', 'velocity', 'acceleration', 'jerk'):
            assert result['setpoint'][key] == pytest.approx(expected[key], abs=1e-10)


@pytest.mark.parametrize('failure', ['stale_position', 'stale_velocity', 'stale_state', 'stale_landed',
                                    'future_position', 'future_velocity', 'future_state', 'future_landed',
                                    'velocity_skew',
                                    'epoch', 'control_gap', 'mode_lost',
                                    'disconnected', 'command_error'])
def test_live_fault_requests_native_land_and_cannot_resume(inputs, failure):
    execution = FieldExecution(*inputs)
    now, result = begin_tracking(execution)
    changes = dict(armed=True, mode='OFFBOARD', landed=False, system_status=4)
    now += .25 if failure == 'control_gap' else DT
    changes.update({
        'stale_position': dict(position_received=now-.31),
        'stale_velocity': dict(velocity_received=now-.31),
        'stale_state': dict(state_received=now-2.01),
        'stale_landed': dict(landed_received=now-2.01),
        'future_position': dict(position_received=now+.01),
        'future_velocity': dict(velocity_received=now+.01),
        'future_state': dict(state_received=now+.01),
        'future_landed': dict(landed_received=now+.01),
        'velocity_skew': dict(velocity_received=now-.11),
        'epoch': dict(fc_epoch='boot2'), 'control_gap': {},
        'mode_lost': dict(mode='POSCTL'), 'disconnected': dict(connected=False),
        'command_error': dict(command_error='mode_rejected'),
    }[failure])
    result = tick(execution, now, **changes)
    assert LAND in result['commands']
    assert result['phase'] in ('landing', 'cancelled', 'failed')
    assert not result['can_start'] and result['setpoint'] is None
    for _ in range(5):
        now += DT
        result = tick(execution, now, armed=True, mode='OFFBOARD', mode_ack=True,
                      landed=False, system_status=4)
        assert result['phase'] not in ('prepared', 'arming', 'tracking', 'returning')
        assert not result['can_start'] and result['setpoint'] is None
        assert ARM not in result['commands'] and OFFBOARD not in result['commands']
    assert not execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)


@pytest.mark.parametrize('arm_already_requested', [False, True])
def test_stop_is_irreversible_even_when_mode_or_arm_ack_arrives_late(inputs, arm_already_requested):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    now += DT
    tick(execution, now)
    if arm_already_requested:
        now += DT
        assert ARM in tick(execution, now, mode='OFFBOARD', mode_ack=True)['commands']
    execution.stop()
    now += DT
    result = tick(execution, now, mode='OFFBOARD', mode_ack=True, armed=True,
                  landed=False, system_status=4)
    assert LAND in result['commands']
    for _ in range(20):
        now += DT
        result = tick(execution, now, mode='OFFBOARD', mode_ack=True, armed=True,
                      landed=False, system_status=4)
        assert result['phase'] in ('landing', 'cancelled', 'failed')
        assert result['setpoint'] is None
        assert ARM not in result['commands'] and OFFBOARD not in result['commands']


def test_stop_clears_queued_offboard_and_grounded_disarmed_cancels_without_arm(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    execution.stop()
    result = tick(execution, now+DT)
    assert result['phase'] == 'landing'
    assert ARM not in result['commands'] and OFFBOARD not in result['commands']
    result = tick(execution, now+2.*DT)
    assert result['phase'] == 'cancelled'
    assert result['commands'] == [] and result['setpoint'] is None
    assert not result['can_start']


def test_stop_after_arm_does_not_finish_from_pre_stop_ground_snapshot(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    now += DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    now += DT
    old_ground = fake_feedback(now, mode='OFFBOARD', mode_ack=True)
    assert execution.tick(now, old_ground, 1000.+now)['commands'] == [ARM]
    execution.stop()
    now += DT
    result = execution.tick(now, old_ground, 1000.+now)
    assert result['phase'] == 'landing'
    assert not result['can_start'] and result['setpoint'] is None
    # The ARM request may reach the FC after Stop. Keep observing until a newer
    # FC snapshot confirms termination; old disarmed state cannot close the loop.
    now += DT
    result = tick(execution, now, mode='OFFBOARD', mode_ack=True, armed=True,
                  landed=False, system_status=4)
    assert result['phase'] == 'landing'
    assert result['setpoint'] is None and ARM not in result['commands']


def test_stop_waits_for_pending_command_ack_then_new_state_and_landed_reports(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    now += DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    now += DT
    assert tick(execution, now, mode='OFFBOARD', mode_ack=True)['commands'] == [ARM]
    arm_issued = now
    execution.stop(now=now+DT/2.)
    now += DT
    result = tick(execution, now, pending_control_command=True,
                  last_control_ack=arm_issued-DT)
    assert result['phase'] == 'landing' and result['commands'] == []
    now += DT
    result = tick(execution, now, last_control_ack=arm_issued-DT)
    assert result['phase'] == 'landing'
    now += DT
    acknowledged = now
    result = tick(execution, now, last_control_ack=acknowledged,
                  last_control_finished=acknowledged)
    assert result['phase'] == 'landing'
    for old_report in ('state_received', 'landed_received'):
        now += DT
        result = tick(execution, now, last_control_ack=acknowledged,
                      **{old_report: acknowledged})
        assert result['phase'] == 'landing'
    now += DT
    result = tick(execution, now, last_control_ack=acknowledged)
    assert result['phase'] == 'cancelled'
    assert result['setpoint'] is None and not result['can_start']


def test_queued_land_is_reselected_as_disarm_after_pending_arm_finishes_on_ground(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    now += DT
    assert tick(execution, now)['commands'] == [OFFBOARD]
    now += DT
    assert tick(execution, now, mode='OFFBOARD', mode_ack=True)['commands'] == [ARM]
    arm_issued = now
    execution.stop(now=now+DT/2.)
    now += DT
    result = tick(execution, now, armed=True, landed=False, mode='OFFBOARD',
                  pending_control_command=True, last_control_ack=arm_issued-DT,
                  last_control_finished=arm_issued-DT)
    assert result['phase'] == 'landing' and result['commands'] == []
    now += DT
    result = tick(execution, now, armed=True, landed=True, mode='OFFBOARD',
                  last_control_ack=arm_issued, last_control_finished=arm_issued)
    assert result['phase'] == 'landing' and result['commands'] == [DISARM]
    assert result['setpoint'] is None


def test_lost_arm_ack_timeout_releases_command_channel_for_native_land(inputs):
    execution = FieldExecution(*inputs)
    now, _ = begin_tracking(execution, arm_ack_observed=False)
    old_ack = now-2.*DT  # OFFBOARD acknowledged; subsequent ARM ACK was lost.
    execution.stop(now=now+DT/2.)
    now += DT
    result = tick(execution, now, armed=True, landed=False, mode='OFFBOARD',
                  last_control_ack=old_ack, last_control_finished=now-DT)
    assert result['phase'] == 'landing' and result['commands'] == [LAND]
    assert result['setpoint'] is None and not result['can_start']


def test_ground_after_lost_arm_ack_requires_compensating_disarm_ack_and_new_reports(inputs):
    execution = FieldExecution(*inputs)
    now, _ = begin_tracking(execution, arm_ack_observed=False)
    old_ack = now-2.*DT
    execution.stop(now=now+DT/2.)
    now += DT
    result = tick(execution, now, armed=False, landed=True, last_control_ack=old_ack,
                  last_control_finished=now-DT)
    assert result['phase'] == 'landing' and result['commands'] == [DISARM]
    disarm_issued = now
    now += DT
    result = tick(execution, now, armed=False, landed=True, last_control_ack=old_ack,
                  last_control_finished=now)
    assert result['phase'] == 'landing'  # Timeout completion is not an actual ACK.
    acknowledged = now
    now += DT
    result = tick(execution, now, armed=False, landed=True,
                  last_control_ack=acknowledged, last_control_finished=now,
                  state_received=acknowledged, landed_received=acknowledged)
    assert acknowledged > disarm_issued
    assert result['phase'] == 'landing'  # Reports must also follow completion.
    finished = now
    now += DT
    result = tick(execution, now, armed=False, landed=True,
                  last_control_ack=acknowledged, last_control_finished=finished)
    assert result['phase'] == 'cancelled'
    assert result['commands'] == [] and result['setpoint'] is None


def reference_lost_execution(inputs, **binding):
    """Bind while reference is usable, then lose pose and send native LAND."""
    execution = FieldExecution(*inputs)
    now, _ = begin_tracking(execution)
    proof = dict(fc_session_id='connection1', boot_continuity_valid=True)
    proof.update(binding)
    now += DT
    tick(execution, now, armed=True, landed=False, mode='OFFBOARD',
         system_status=4, **proof)
    now += DT
    result = tick(execution, now, armed=True, landed=False, mode='OFFBOARD',
                  system_status=4, fc_epoch=None, **proof)
    assert result['phase'] == 'landing' and result['commands'] == [LAND]
    return execution, now


def stopped_without_pose(now, **changes):
    feedback = fake_feedback(now, fc_epoch=None, position_ned=[float('nan')]*3,
        velocity_ned=[float('nan')]*3, mode='AUTO.LAND',
        fc_session_id='connection1', boot_continuity_valid=True)
    feedback.update(changes)
    return feedback


def test_native_auto_disarm_after_reference_loss_can_confirm_stopped_session(inputs):
    execution, land_sent = reference_lost_execution(inputs)
    now = land_sent + DT
    # Receiving LAND's ACK is not itself a new grounded/disarmed observation.
    feedback = stopped_without_pose(now, last_control_ack=now, last_control_finished=now)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['phase'] == 'landing'
    now += DT
    result = execution.tick(now, stopped_without_pose(now), 1000.+now)
    assert result['phase'] == 'failed'  # Safe termination, not successful mission.
    assert not result['feedback_valid'] and not result['can_start']
    assert result['commands'] == [] and result['setpoint'] is None


@pytest.mark.parametrize('changes', [dict(armed=True), dict(landed=False),
    dict(fc_session_id='other_connection'), dict(state_received=0.),
    dict(position_received=0.), dict(system_status=0, mode='PX4_1_0'),
    dict(system_status=False), dict(system_status=2), dict(system_status=8)])
def test_stop_probe_pending_cannot_suppress_land_with_invalid_state(inputs, changes):
    execution, land_sent = reference_lost_execution(inputs)
    now = land_sent+.6
    changes = dict(changes)
    if 'state_received' in changes:changes['state_received'] = now-2.1
    feedback = stopped_without_pose(now, boot_continuity_valid=False,
        stop_confirmation_pending=True, **changes)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['phase'] == 'landing'
    assert result['commands'] == [LAND] and result['setpoint'] is None


def test_pending_stop_check_is_only_a_wait_not_exit_permission(inputs):
    execution, land_sent = reference_lost_execution(inputs)
    now = land_sent+.6
    feedback = stopped_without_pose(now, boot_continuity_valid=False,
        stop_confirmation_pending=True)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['phase'] == 'landing' and not result['can_start']
    assert result['commands'] == [] and result['setpoint'] is None


@pytest.mark.parametrize('changes', [
    dict(fc_session_id=None), dict(fc_session_id=''), dict(fc_session_id=True),
    dict(fc_session_id='connection2'), dict(boot_continuity_valid=False),
    dict(boot_continuity_valid=1), dict(boot_continuity_valid=None),
    dict(connected=False), dict(connected=1), dict(armed=True), dict(armed=0),
    dict(landed=False), dict(landed=1), dict(state_received=0.),
    dict(landed_received=0.), dict(state_received=99.), dict(landed_received=99.),
    dict(position_received=0.), dict(velocity_received=0.),
    dict(position_received=99.), dict(velocity_received=99.),
    dict(position_received=float('nan')), dict(velocity_received=float('nan')),
    dict(position_received=True), dict(velocity_received=True),
    dict(state_received=float('nan')), dict(landed_received=float('nan')),
    dict(state_received=True), dict(landed_received=True),
    dict(last_control_ack=99.), dict(last_control_finished=99.),
    dict(last_control_ack=float('nan')), dict(last_control_finished=float('nan')),
    dict(last_control_ack=True), dict(last_control_finished=True),
    dict(last_control_ack=0.), dict(last_control_finished=0.),
    dict(pending_control_command=True),
])
def test_reference_lost_stop_requires_same_boot_fresh_ground_and_control_proof(inputs, changes):
    execution, land_sent = reference_lost_execution(inputs)
    now = land_sent+3.
    result = execution.tick(now, stopped_without_pose(now, **changes), 1000.+now)
    assert result['phase'] == 'landing'
    assert result['setpoint'] is None and DISARM not in result['commands']


@pytest.mark.parametrize('binding', [
    dict(fc_session_id=None), dict(fc_session_id=''), dict(fc_session_id='   '),
    dict(fc_session_id=True), dict(boot_continuity_valid=False),
    dict(boot_continuity_valid=1), dict(boot_continuity_valid=None),
])
def test_session_proof_cannot_first_bind_after_reference_loss(inputs, binding):
    execution, land_sent = reference_lost_execution(inputs, **binding)
    now = land_sent+DT
    result = execution.tick(now, stopped_without_pose(now), 1000.+now)
    assert result['phase'] == 'landing'
    assert DISARM not in result['commands']


def test_reference_lost_ground_proof_still_requires_reports_after_stop_and_ack(inputs):
    for report in ('state_received', 'landed_received'):
        execution, land_sent = reference_lost_execution(inputs)
        now = land_sent+DT
        result = execution.tick(now, stopped_without_pose(now, **{report: land_sent}), 1000.+now)
        assert result['phase'] == 'landing'
        assert DISARM not in result['commands']


@pytest.mark.parametrize('missing', ['fc_session_id', 'boot_continuity_valid',
                                    'position_received', 'velocity_received'])
def test_reference_lost_stop_does_not_infer_absent_session_proof(inputs, missing):
    execution, land_sent = reference_lost_execution(inputs)
    now = land_sent+DT
    feedback = stopped_without_pose(now)
    feedback.pop(missing)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['phase'] == 'landing'
    assert DISARM not in result['commands']


def test_execution_does_not_rebind_a_different_connection_for_stop(inputs):
    execution, land_sent = reference_lost_execution(inputs)
    now = land_sent+DT
    # Even a claimed valid old reference cannot replace the original binding.
    tick(execution, now, fc_session_id='connection2', boot_continuity_valid=True,
         armed=True, landed=False, mode='AUTO.LAND', system_status=4)
    now += DT
    result = execution.tick(now, stopped_without_pose(now, fc_session_id='connection2'), 1000.+now)
    assert result['phase'] == 'landing'
    assert DISARM not in result['commands']


def tracking_with_session(inputs):
    execution = FieldExecution(*inputs)
    now, _ = begin_tracking(execution)
    now += DT
    tick(execution, now, **tracking_observation())
    return execution, now


def tracking_observation(**changes):
    values = dict(armed=True, landed=False, mode='OFFBOARD', system_status=4,
                  fc_session_id='connection1', boot_continuity_valid=True)
    values.update(changes)
    return values


def reset_review(since, **changes):
    values = tracking_observation(reference_pending=True,
        reference_pending_since=since, reference_reset_count=0)
    values.update(changes)
    return values


@pytest.mark.parametrize('review_time', [.08, .1])
def test_bounded_reference_review_skips_pva_then_resumes_original_route_time(inputs, review_time):
    execution, now = tracking_with_session(inputs)
    plan = execution.envelope['plan']
    # Exercise the curve's highest-speed portion, not a zero-velocity endpoint.
    peak = max((index*plan['duration_s']/1000. for index in range(1001)),
               key=lambda t: sum(v*v for v in sample_fc(plan, t, execution.reference)['velocity']))
    while now-execution.route_start < peak:
        now += DT
        observed = sample_fc(plan, now-execution.route_start, execution.reference)
        result = tick(execution, now, **tracking_observation(
            position_ned=observed['position'], velocity_ned=observed['velocity']))
        assert result['phase'] == 'tracking'
    route_start, return_start = execution.route_start, execution.return_start
    last_sent = execution.last_setpoint_sent
    since = now+DT
    for offset in (0., review_time/2., review_time):
        now = since+offset
        observed = sample_fc(plan, now-route_start, execution.reference)
        result = tick(execution, now, **reset_review(since,
            position_ned=observed['position'], velocity_ned=observed['velocity']))
        assert result['phase'] == 'tracking'
        assert result['setpoint'] is None and result['commands'] == []
        assert not result['feedback_valid'] and not result['can_start']
        assert execution.last_setpoint_sent == last_sent
        assert (execution.route_start, execution.return_start) == (route_start, return_start)
    now += DT
    observed = sample_fc(plan, now-route_start, execution.reference)
    result = tick(execution, now, **tracking_observation(reference_pending=False,
        reference_pending_since=None, reference_reset_count=1,
        position_ned=observed['position'], velocity_ned=observed['velocity']))
    assert result['phase'] == 'tracking' and result['setpoint'] == observed
    assert sum(v*v for v in result['setpoint']['velocity']) > .5
    assert execution.last_setpoint_sent == now and execution.route_start == route_start


@pytest.mark.parametrize('phase', ['tracking', 'braking', 'returning'])
def test_reference_review_clears_arrival_dwell_without_transition_or_clock_change(inputs, phase):
    execution, now = tracking_with_session(inputs)
    endpoint = sample_fc(execution.envelope['plan'], 1e3, execution.reference)['position']
    execution.phase, execution.hold = phase, endpoint
    execution.route_start = execution.return_start = now-execution.envelope['plan']['duration_s']
    execution.return_plan = execution.envelope['plan']
    execution.braking_start, execution.dwell = now-2., now-1.1
    original = execution.route_start, execution.return_start, execution.braking_start
    now += DT
    result = tick(execution, now, **reset_review(now, position_ned=endpoint))
    assert result['phase'] == phase and execution.dwell is None
    assert result['setpoint'] is None and result['commands'] == []
    assert (execution.route_start, execution.return_start, execution.braking_start) == original


@pytest.mark.parametrize('changes', [
    dict(reference_pending=1), dict(reference_pending_since=None),
    dict(reference_pending_since=True), dict(reference_pending_since=float('nan')),
    dict(reference_pending_since=99.), dict(reference_pending_since=0.),
    dict(reference_reset_count=None), dict(reference_reset_count=True), dict(reference_reset_count=1),
    dict(fc_session_id='other'), dict(fc_session_id=True), dict(fc_session_id=None),
    dict(boot_continuity_valid=False), dict(boot_continuity_valid=1),
    dict(fc_epoch='old'), dict(position_received=0.), dict(velocity_received=0.),
    dict(armed=False), dict(mode='AUTO.LAND'), dict(pending_control_command=True),
    dict(last_control_finished=0.), dict(command_error='rejected'),
    dict(position_ned=[66., 0., 0.]), dict(mode_service_ready=False),
])
def test_reference_review_requires_complete_current_idle_fc_proof(inputs, changes):
    execution, now = tracking_with_session(inputs)
    now += DT
    result = tick(execution, now, **reset_review(now, **changes))
    assert result['phase'] == 'landing'
    assert result['setpoint'] is None and ARM not in result['commands']


@pytest.mark.parametrize('missing', ['reference_pending_since', 'reference_reset_count',
                                    'fc_session_id', 'boot_continuity_valid'])
def test_reference_review_does_not_infer_missing_metadata(inputs, missing):
    execution, now = tracking_with_session(inputs)
    now += DT
    feedback = fake_feedback(now, **reset_review(now))
    feedback.pop(missing)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['phase'] == 'landing' and result['setpoint'] is None


@pytest.mark.parametrize('failure', ['deadline', 'send_gap', 'loop_gap', 'user_stop'])
def test_pending_reference_review_does_not_suspend_stop_or_clock_limits(inputs, failure):
    execution, now = tracking_with_session(inputs)
    if failure == 'send_gap':
        # Live decisions without actual successful writes must not renew stream.
        for _ in range(7):
            now += DT
            execution.tick(now, fake_feedback(now, **tracking_observation()), 1000.+now)
    since = now+DT
    now = since
    result = tick(execution, now, **reset_review(since))
    assert result['phase'] == 'tracking' and result['setpoint'] is None
    if failure == 'user_stop':
        execution.stop('user_stop', now=now)
        now += DT
    elif failure == 'loop_gap':
        now += .201
        since = now  # A fresh review timestamp cannot bypass the actual loop gap.
    else:
        now += .081 if failure == 'send_gap' else .10001
    result = tick(execution, now, **reset_review(since))
    assert result['phase'] == 'landing' and result['setpoint'] is None
    assert result['commands'] == [LAND]


def test_pending_reference_blocks_start_and_cannot_defer_arming_stop(inputs):
    execution = FieldExecution(*inputs)
    now, _ = prestream(execution)
    feedback = fake_feedback(now, **reset_review(now, armed=False, landed=True, mode='POSCTL'))
    assert not execution.start(execution.approval_sha256, now, feedback, 1000.+now)
    result = execution.tick(now, feedback, 1000.+now)
    assert result['phase'] == 'prepared' and not result['can_start']
    assert result['setpoint'] is None
    # Restore a normal prestream, approve, then inject pending while arming.
    for _ in range(61):
        now += DT
        tick(execution, now)
    assert execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
    now += DT
    result = tick(execution, now, **reset_review(now))
    assert result['phase'] == 'landing' and result['commands'] == [LAND]


@pytest.mark.parametrize('position_ned', [[65.01, 0., 0.], [0., -65.01, 0.],
                                        [0., 0., -24.81], [0., 0., .21]])
def test_actual_position_outside_approved_envelope_stops_tracking(inputs, position_ned):
    execution = FieldExecution(*inputs)
    now, _ = begin_tracking(execution)
    result = tick(execution, now+DT, position_ned=position_ned, armed=True,
                  mode='OFFBOARD', landed=False, system_status=4)
    assert result['phase'] == 'landing'
    assert LAND in result['commands']
    assert result['setpoint'] is None and not result['can_start']


def test_actual_tracking_error_stops_inside_geometric_envelope(inputs):
    execution = FieldExecution(*inputs)
    now, _ = begin_tracking(execution)
    result = tick(execution, now+DT, position_ned=[3., 0., 0.], armed=True,
                  mode='OFFBOARD', landed=False, system_status=4)
    assert result['phase'] == 'landing' and LAND in result['commands']
    assert result['setpoint'] is None


def test_successful_setpoint_sender_loss_stops_despite_live_ticks_and_feedback(inputs):
    execution = FieldExecution(*inputs)
    started, result = begin_tracking(execution)
    commands = []
    for index in range(1, 14):
        now = started+index*DT
        # Keep feedback and the control loop alive, but acknowledge no sends.
        result = execution.tick(now, fake_feedback(now, armed=True, landed=False,
            mode='OFFBOARD', system_status=4), wall_time=1000.+now)
        commands.extend(result['commands'])
    assert result['phase'] == 'landing'
    assert LAND in commands
    assert result['setpoint'] is None and not result['can_start']


@pytest.mark.parametrize('not_arrived', ['far', 'moving'])
def test_path_end_holds_standoff_until_actual_arrival_speed_and_dwell(inputs, not_arrived):
    envelope, reference, _ = inputs
    envelope['plan'] = build_plan(envelope['home_world'], [12., 0., 7.],
        takeoff_height=3., max_speed=1.5, max_acceleration=.6, max_jerk=1.2)
    envelope['plan']['target_world'] = list(envelope['target_world'])
    # Rotated reference and an offset goal ensure target coordinates are not
    # silently substituted for the accepted standoff curve endpoint.
    reference['north_yaw_world_rad'] = math.pi/2.
    execution = FieldExecution(*inputs)
    now, result = begin_tracking(execution)
    started = now
    endpoint = sample_fc(envelope['plan'], envelope['plan']['duration_s'], reference)['position']
    until = started+envelope['plan']['duration_s']+2.
    while now < until:
        now += DT
        after_end = now-started >= envelope['plan']['duration_s']
        position = (list(endpoint) if after_end else result['setpoint']['position'])
        velocity = ([0., 0., 0.] if after_end else result['setpoint']['velocity'])
        if after_end and not_arrived == 'far':
            position[0] += 1.  # Outside arrival tolerance, inside tracking-error limit.
        if after_end and not_arrived == 'moving':
            velocity = [.5, 0., 0.]
        result = tick(execution, now, armed=True, landed=False, mode='OFFBOARD', system_status=4,
                      position_ned=position, velocity_ned=velocity)
        assert result['phase'] == 'tracking'
    assert result['setpoint']['position'] == pytest.approx(endpoint)
    for key in ('velocity', 'acceleration', 'jerk'):
        assert result['setpoint'][key] == [0., 0., 0.]
    for _ in range(40):
        now += DT
        result = tick(execution, now, armed=True, landed=False, mode='OFFBOARD', system_status=4,
                      position_ned=endpoint)
        assert result['phase'] == 'tracking'
    for _ in range(20):
        now += DT
        result = tick(execution, now, armed=True, landed=False, mode='OFFBOARD', system_status=4,
                      position_ned=endpoint)
    assert result['phase'] == 'braking'


def test_full_mock_route_returns_then_completes_only_on_fresh_actual_landing(inputs):
    execution = FieldExecution(*inputs)
    now, result = begin_tracking(execution)
    phases = [result['phase']]
    commands = []
    deadline = now+inputs[0]['plan']['duration_s']+120.
    while now < deadline and result['phase'] != 'landing':
        previous = result['setpoint']
        assert previous is not None
        now += DT
        result = tick(execution, now, position_ned=previous['position'],
                      velocity_ned=previous['velocity'], armed=True,
                      mode='OFFBOARD', landed=False, system_status=4)
        commands.extend(result['commands'])
        if result['phase'] != phases[-1]:
            phases.append(result['phase'])
    assert phases == ['tracking', 'braking', 'returning', 'landing']
    assert commands.count(LAND) == 1
    assert result['setpoint'] is None and not result['can_start']
    for _ in range(20):
        now += DT
        result = tick(execution, now, armed=True, landed=False, mode='AUTO.LAND', system_status=4)
        assert result['phase'] != 'completed'
    for changes in (dict(armed=False, landed=False),
                    dict(armed=False, landed=True, landed_received=now-3.),
                    dict(armed=False, landed=True, state_received=now-3.),
                    dict(armed=False, landed=True, fc_epoch='boot2')):
        now += DT
        result = tick(execution, now, mode='AUTO.LAND', **changes)
        assert result['phase'] != 'completed'
    now += DT
    result = tick(execution, now, armed=True, landed=True, mode='AUTO.LAND', system_status=4)
    assert result['phase'] != 'completed'
    now += DT
    result = tick(execution, now, armed=False, landed=True, mode='AUTO.LAND')
    assert result['phase'] == 'completed'
    assert result['setpoint'] is None and not result['can_start']
    assert not execution.start(execution.approval_sha256, now, fake_feedback(now), 1000.+now)
