"""Real mission/planner replay: camera noise cannot rewrite an approved path.

The controller feedback and ROS I/O are fakes. No camera, Gazebo, PX4 or
physical flight is started by these tests.
"""
from copy import deepcopy
import json
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from balloon_locator import stl_mission
from test_stl_mission import flying_gate_state, source_method, source_tick


def mission_state():
    state = flying_gate_state()
    state.target_source = 'camera_monocular_size'
    state.lock_revision_changed = False
    state.return_future = None
    state.autopilot_land_start = state.clock
    state.autopilot_landing_complete = lambda now: False
    state.locked.update(stamp=state.clock, covariance=(np.eye(3)*.01).tolist())
    state.locked['evidence']['gimbal_centered'] = True
    state.estimates.clear()
    # Use the actual receive/freshness/matching/guard code rather than claiming
    # that a stubbed coordinate_matches=True proves noise rejection.
    for name in ('receive_estimate', 'estimate', 'coordinate_matches',
                 'calibration_changed', 'launch_block_reason', 'plan_time', 'check_gate'):
        setattr(state, name, MethodType(source_method(name), state))
    return state


def camera_packet(state, offset=(0., 0., 0.), *, stamp=None, revision=None):
    packet = deepcopy(state.locked)
    packet['stamp'] = state.clock if stamp is None else stamp
    packet['position'] = (np.array(state.locked['position'])+offset).tolist()
    if revision is not None:
        packet['calibration_revision'] = revision
    state.receive_estimate(SimpleNamespace(data=json.dumps(packet)))
    return packet


def advance_feedback(state, seconds=.05):
    state.clock += seconds
    reference = stl_mission.sample_plan(state.plan, state.clock-state.start)
    state.own.update(stamp=state.clock, position=reference['position'],
                     velocity=reference['velocity'])
    return reference


def test_repeated_camera_jitter_keeps_locked_coordinate_bezier_and_commands():
    state = mission_state()
    frozen_target, frozen_plan = deepcopy(state.locked), deepcopy(state.plan)
    # Alternating bias and near-boundary excursions, not merely one unchanged
    # observation; no world truth is supplied to the estimator/mission.
    jitter = ((.02, -.03, .01), (-.12, .08, -.04), (.4, -.3, .2),
              (-.6, .5, -.2), (.999, 0., 0.))
    tick = source_tick()
    for offset in jitter*4:
        reference = advance_feedback(state)
        camera_packet(state, offset)
        assert state.coordinate_matches(state.clock)
        tick(state)
        assert state.phase == 'spline_tracking'
        assert state.locked == frozen_target and state.plan == frozen_plan
        for field in ('position', 'velocity', 'acceleration'):
            np.testing.assert_allclose(state.commands[-1][field], reference[field])
    assert len(state.commands) == 20
    assert not state.landing_reasons and not state.reset_requests


@pytest.mark.parametrize('seed',[12,37,93])
def test_seeded_half_metre_sway_and_observation_noise_do_not_chatter_path(seed):
    """Controller-only replay; synthetic coordinates are not camera accuracy.

    The motion seed is independent of the Gazebo world generator. Fixed knots
    and quintic interpolation avoid teleporting the artificial balloon, while
    clipped 2 cm sigma noise tests an assumed measurement error, not a measured
    detector error budget. Aircraft feedback follows the exact planned curve.
    """
    state=mission_state()
    state.locked['evidence']['target_is_static']=False
    frozen_target,frozen_plan=deepcopy(state.locked),deepcopy(state.plan)
    rng=np.random.default_rng(seed)
    knots=np.r_[0.,rng.uniform(-.5,.5,5)]
    offsets=[]
    tick=source_tick()
    for elapsed in np.arange(.05,10.,.05):
        index=int(elapsed/2.)
        fraction=elapsed/2.-index
        weight=fraction**3*(10.-15.*fraction+6.*fraction**2)
        lateral=knots[index]+weight*(knots[index+1]-knots[index])
        assert abs(lateral)<=.5
        noise=np.clip(rng.normal(0.,.02,3),-.06,.06)
        offset=noise+np.array([lateral,0.,0.])
        offsets.append(offset)
        reference=advance_feedback(state)
        camera_packet(state,offset)
        assert state.coordinate_matches(state.clock)
        tick(state)
        assert state.phase=='spline_tracking'
        assert state.locked==frozen_target and state.plan==frozen_plan
        for field in ('position','velocity','acceleration','jerk'):
            np.testing.assert_array_equal(state.commands[-1][field],reference[field])
    assert np.ptp(np.asarray(offsets)[:,0])>.3
    assert len(state.commands)==199
    assert not state.landing_reasons and not state.reset_requests


@pytest.mark.parametrize('lock_side',[-1.,1.])
@pytest.mark.parametrize('noise_m',[-.02,0.,.02])
def test_opposite_sway_extreme_exposes_one_metre_guard_without_retargeting(lock_side,noise_m):
    """A ±50 cm envelope spans 1 m if acquisition locks at an extreme."""
    state=mission_state()
    state.clock=float(int(state.clock)+1)
    state.locked['position'][0]=lock_side*.5
    state.locked['evidence']['target_is_static']=False
    state.plan=stl_mission.build_static_plan([-2.,0.,.2],state.locked['position'],**state.options)
    advance_feedback(state,0.)
    frozen_target,frozen_plan=deepcopy(state.locked),deepcopy(state.plan)
    tick=source_tick()
    for index in range(9):
        reference=advance_feedback(state,.125 if index else 0.)
        camera_packet(state,(-lock_side*(1.+noise_m),0.,0.))
        assert state.coordinate_matches(state.clock)==(noise_m<0.)
        tick(state)
        assert state.locked==frozen_target and state.plan==frozen_plan
        if noise_m<0. or index<8:
            assert state.phase=='spline_tracking'
            np.testing.assert_array_equal(state.commands[-1]['position'],reference['position'])
        else:
            assert state.phase=='autopilot_landing'
            assert state.landing_reasons==['sensor_coordinate_mismatch']
    assert not state.reset_requests


@pytest.mark.parametrize('change', ['one_metre', 'large_jump', 'stale', 'revision'])
def test_invalid_camera_update_never_replans_and_triggers_existing_flight_guard(change):
    state = mission_state()
    frozen_target, frozen_plan = deepcopy(state.locked), deepcopy(state.plan)

    def observation():
        if change == 'stale':
            camera_packet(state, stamp=state.clock-.801)
        elif change == 'revision':
            camera_packet(state, revision='sim2')
        else:
            camera_packet(state, (1. if change == 'one_metre' else 1.2, 0., 0.))

    observation()
    assert not state.coordinate_matches(state.clock)
    tick = source_tick()
    tick(state)
    if change != 'revision':
        # Existing watchdog grace does not become approval to change the path.
        assert state.phase == 'spline_tracking' and not state.landing_reasons
        advance_feedback(state, 1.01)
        observation()
        tick(state)
    assert state.phase == 'autopilot_landing'
    assert state.landing_reasons == [
        'calibration_changed_return_to_takeoff' if change == 'revision'
        else 'sensor_coordinate_unavailable' if change == 'stale'
        else 'sensor_coordinate_mismatch']
    assert state.locked == frozen_target and state.plan == frozen_plan
    assert not state.reset_requests


@pytest.mark.parametrize('fault', ['outlier', 'invalid', 'malformed'])
def test_single_bad_packet_masks_previous_estimate_but_recovery_clears_grace(fault):
    state = mission_state()
    state.clock = float(int(state.clock)+1)
    advance_feedback(state, 0.)
    frozen_target, frozen_plan = deepcopy(state.locked), deepcopy(state.plan)
    good = camera_packet(state)
    assert state.estimate(state.clock) == good
    advance_feedback(state, .125)
    if fault == 'outlier':
        bad = camera_packet(state, (1.2, 0., 0.))
        assert state.estimate(state.clock) == bad
    elif fault == 'invalid':
        bad = dict(good, stamp=state.clock, valid=False, reason='no_detection')
        state.receive_estimate(SimpleNamespace(data=json.dumps(bad)))
        # The prior good packet still exists, but must not hide sensor failure.
        assert state.estimates[0] == good and state.estimate(state.clock) is None
    else:
        state.receive_estimate(SimpleNamespace(data='{'))
        assert not state.estimates and state.estimate(state.clock) is None
    assert not state.coordinate_matches(state.clock)
    tick = source_tick()
    tick(state)
    first_loss = state.clock
    assert state.sensor_unavailable_since == first_loss
    assert state.phase == 'spline_tracking' and not state.landing_reasons

    # Keep controller feedback live while only camera observations are missing.
    for _ in range(6):
        advance_feedback(state, .125)
        tick(state)
        assert state.phase == 'spline_tracking' and not state.landing_reasons
    reference = advance_feedback(state, .125)
    camera_packet(state, (.1, -.05, .02))
    tick(state)
    assert state.sensor_unavailable_since is None
    assert state.terminal_loss_position is state.terminal_loss_eligible is None
    np.testing.assert_allclose(state.commands[-1]['position'], reference['position'])
    # A later isolated outlier starts a new grace interval, not the old one.
    advance_feedback(state, .25)
    camera_packet(state, (1.2, 0., 0.))
    tick(state)
    assert state.clock-first_loss > 1.
    assert state.sensor_unavailable_since == state.clock
    assert state.phase == 'spline_tracking' and not state.landing_reasons
    assert state.locked == frozen_target and state.plan == frozen_plan


def test_short_silent_dropout_ages_original_stamp_and_recovers_without_replanning():
    state = mission_state()
    state.clock = float(int(state.clock)+1)
    advance_feedback(state, 0.)
    frozen_target, frozen_plan = deepcopy(state.locked), deepcopy(state.plan)
    observed = camera_packet(state)
    tick = source_tick()
    for _ in range(6):
        advance_feedback(state, .125)
        tick(state)
    assert state.coordinate_matches(state.clock)
    assert state.sensor_unavailable_since is None
    advance_feedback(state, .125)  # Original measurement is now older than .8 s.
    tick(state)
    assert state.estimate(state.clock) is None
    assert state.estimates[-1]['stamp'] == observed['stamp']
    assert state.sensor_unavailable_since == state.clock
    for _ in range(3):
        advance_feedback(state, .125)
        tick(state)
        assert state.phase == 'spline_tracking' and not state.landing_reasons
    advance_feedback(state, .125)
    camera_packet(state)
    tick(state)
    assert state.sensor_unavailable_since is None
    assert state.phase == 'spline_tracking' and not state.landing_reasons
    assert state.locked == frozen_target and state.plan == frozen_plan


def test_persistent_conflict_lands_at_exact_one_second_without_replanning():
    state = mission_state()
    state.clock = float(int(state.clock)+1)
    advance_feedback(state, 0.)
    frozen_target, frozen_plan = deepcopy(state.locked), deepcopy(state.plan)
    loss_started = state.clock
    tick = source_tick()
    for index in range(9):
        # Binary-exact timestamps exercise the >= 1 s boundary without epsilon.
        advance_feedback(state, .125 if index else 0.)
        camera_packet(state, (1.2, 0., 0.))
        tick(state)
        assert state.sensor_unavailable_since == loss_started
        assert state.locked == frozen_target and state.plan == frozen_plan
        if index < 8:
            assert state.phase == 'spline_tracking' and not state.landing_reasons
        else:
            assert state.clock-loss_started == 1.
            assert state.phase == 'autopilot_landing'
            assert state.landing_reasons == ['sensor_coordinate_mismatch']


@pytest.mark.parametrize('change', ['small_jitter', 'large_jump', 'stale', 'revision'])
def test_prelaunch_guard_checks_noise_freshness_and_latches_calibration_change(change):
    state = mission_state()
    state.phase, state.reason = 'preview_ready', ''
    state.active = lambda: False
    state.grounded = lambda now: True
    state.own.update(position=list(state.plan['home']), velocity=[0., 0., 0.])
    state.controller['armed'] = False
    state.start_client = SimpleNamespace(service_is_ready=lambda: True)
    state.invalidate_plan = lambda: setattr(state, 'plan', None)
    frozen_target, frozen_plan = deepcopy(state.locked), deepcopy(state.plan)
    camera_packet(state,
        (.05, -.03, .01) if change == 'small_jitter' else
        (1.2, 0., 0.) if change == 'large_jump' else (0., 0., 0.),
        stamp=state.clock-.801 if change == 'stale' else None,
        revision='sim2' if change == 'revision' else None)
    reason = state.launch_block_reason(state.clock)
    assert reason == (
        '' if change == 'small_jitter' else
        'calibration_changed_unlock_and_relock_required' if change == 'revision' else
        'fresh_coordinate_for_locked_target_required')
    source_tick()(state)
    assert state.locked == frozen_target
    if change == 'revision':
        assert state.plan is None and state.phase == 'locked'
        # A later old-revision packet may not silently restore approval.
        camera_packet(state)
        assert state.launch_block_reason(state.clock) == 'calibration_changed_unlock_and_relock_required'
    else:
        assert state.plan == frozen_plan and state.phase == 'preview_ready'
