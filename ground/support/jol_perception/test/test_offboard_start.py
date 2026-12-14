"""The same start gate and arming order serve simulation and field callers."""
import pytest

from jol_perception.offboard_start import arming_action, start_block_reason


@pytest.mark.parametrize('changes,reason', [
    ({}, ''),
    ({'ready': False, 'armed': True, 'mode_service_ready': False},
     'fresh_landed_EKF_reference_and_prestream_required'),
    ({'landed': False}, 'fresh_landed_EKF_reference_and_prestream_required'),
    ({'armed': True, 'mode_service_ready': False}, 'duplicate_start_or_airborne_vehicle'),
    *[({'phase': phase}, 'duplicate_start_or_airborne_vehicle')
      for phase in ('arming', 'tracking', 'landing')],
    ({'mode_service_ready': False}, 'MAVROS_mode_and_arming_services_required'),
    ({'arm_service_ready': False}, 'MAVROS_mode_and_arming_services_required'),
])
def test_start_guard_priority_and_services(changes, reason):
    state = dict(ready=True, landed=True, armed=False, phase='standby',
                 mode_service_ready=True, arm_service_ready=True)
    state.update(changes)
    assert start_block_reason(**state) == reason


@pytest.mark.parametrize('changes,action', [
    ({}, 'request_arm'),
    ({'mode_ack': False}, 'wait'),
    ({'mode': 'POSCTL'}, 'wait'),
    ({'arm_requested': True}, 'wait'),
    ({'armed': True, 'mode_ack': False}, 'tracking'),
    ({'armed': True, 'arm_requested': True}, 'tracking'),
    ({'now': 60.}, 'request_arm'),
    ({'now': 60.000001, 'armed': True}, 'land'),
    ({'fresh': False, 'armed': True}, 'land'),
    ({'now': 49.999}, 'land'),
    ({'now': float('nan')}, 'land'),
    ({'now': float('inf')}, 'land'),
    ({'start_time': None}, 'land'),
    ({'start_time': float('nan')}, 'land'),
    ({'start_time': float('-inf')}, 'land'),
])
def test_arming_waits_for_mode_ack_and_observed_state_with_timeout_first(changes, action):
    state = dict(now=51., start_time=50., fresh=True, armed=False,
                 mode='OFFBOARD', mode_ack=True, arm_requested=False)
    state.update(changes)
    reason = 'PX4_arming_timeout_or_feedback_lost' if action == 'land' else ''
    assert arming_action(**state) == (action, reason)
