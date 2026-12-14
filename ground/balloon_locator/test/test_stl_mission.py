"""A final static-point occlusion may not hide stale control or target changes."""
import ast
import inspect
import json
import signal
from collections import deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import numpy as np

from balloon_locator import stl_mission


@pytest.mark.parametrize('signum', (signal.SIGINT, signal.SIGTERM))
def test_mission_shutdown_saves_last_callback_before_context_closes(tmp_path, monkeypatch, signum):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    scene = tmp_path/'scene.json'
    scene.write_text('{"obstacles":[]}')
    output = tmp_path/'mission'
    previous = signal.getsignal(signum)

    def receive(executor, timeout_sec=None):
        assert timeout_sec is not None
        node, = executor.get_nodes()
        signal.raise_signal(signum)
        assert rclpy.ok()
        node.samples.append({'stamp': 1.5})

    monkeypatch.setattr(SingleThreadedExecutor, 'spin_once', receive)
    stl_mission.main(['--ros-args', '-p', 'use_sim_time:=true',
                      '-p', f'scene_file:={scene}', '-p', f'output_dir:={output}'])
    assert json.loads((output/'report.json').read_text())['samples'] == 1
    assert json.loads((output/'telemetry.jsonl').read_text()) == {'stamp': 1.5}
    assert not rclpy.ok() and signal.getsignal(signum) == previous


def scenario():
    return dict(now=20., phase='spline_tracking', aircraft_type='stl_pacer_quad',
        options={'target_is_virtual_waypoint': True, 'target_is_pass_through_gate': False},
        locked=dict(valid=True, source='camera_monocular_size', frame_id='world', target_id=1,
                    position=[0., -40., 10.], calibration_revision='sim1', evidence={'target_is_static': True}),
        plan={'goal': [0., -40., 10.]},
        own={'stamp': 20., 'position': [0., -39.5, 10.], 'velocity': [0., -.1, 0.]},
        loss_since=19., loss_position=[0., -39.3, 10.],
        latest_estimate=dict(stamp=20., valid=False, frame_id='world', target_id=1,
                             source='camera_monocular_size', reason='no_detection'))


def test_only_frozen_terminal_coordinate_is_used_without_relabeling_measurement():
    data = scenario()
    before = deepcopy(data)
    assert stl_mission.terminal_static_hold_allowed(**data)
    assert data == before
    assert data['latest_estimate']['valid'] is False


@pytest.mark.parametrize('change', [
    'far', 'loss_started_far', 'timeout', 'takeoff', 'gate', 'physical_target',
    'moving_target', 'different_goal', 'wrong_aircraft', 'stale_own', 'future_own',
    'fresh_conflict', 'target_id', 'sensor_frame', 'calibration', 'reset', 'no_start', 'tf',
])
def test_terminal_exception_rejects_unsafe_or_unrelated_cases(change):
    data = scenario()
    if change == 'far': data['own']['position'][1] = -38.9
    elif change == 'loss_started_far': data['loss_position'][1] = -38.9
    elif change == 'timeout': data['loss_since'] = 4.9
    elif change == 'takeoff': data['phase'] = 'takeoff'
    elif change == 'gate': data['plan']['gate'] = {'width_m': 1.2}
    elif change == 'physical_target': data['options']['target_is_virtual_waypoint'] = False
    elif change == 'moving_target': data['locked']['evidence']['target_is_static'] = False
    elif change == 'different_goal': data['plan']['goal'][1] = -41.
    elif change == 'wrong_aircraft': data['aircraft_type'] = 'tailsitter20cm_reference'
    elif change == 'stale_own': data['own']['stamp'] = 19.7
    elif change == 'future_own': data['own']['stamp'] = 20.1
    elif change == 'fresh_conflict': data['latest_estimate']['valid'] = True
    elif change == 'target_id': data['latest_estimate']['target_id'] = 2
    elif change == 'sensor_frame': data['latest_estimate']['frame_id'] = 'local_ned'
    elif change == 'calibration': data['latest_estimate']['reason'] = 'balloon_calibration_unconfirmed'
    elif change == 'reset': data['latest_estimate']['reason'] = 'camera_acquisition_reset'
    elif change == 'no_start': data['latest_estimate']['reason'] = 'waiting_for_acquisition_start'
    elif change == 'tf': data['latest_estimate']['reason'] = 'camera_tf_unavailable'
    assert not stl_mission.terminal_static_hold_allowed(**data)


@pytest.mark.parametrize('distance,speed,expected', [(.4, .1, True), (.6, .1, False), (.4, .3, False)])
def test_arrived_can_hold_only_inside_goal_region_at_low_speed(distance, speed, expected):
    data = scenario()
    data.update(phase='arrived', loss_since=1.)
    data['own'].update(position=[0., -40.+distance, 10.], velocity=[speed, 0., 0.])
    assert bool(stl_mission.terminal_static_hold_allowed(**data)) is expected


def _compile_mission_methods():
    """Read the same snapshot as the module imported at collection time."""
    tree = ast.parse(Path(stl_mission.__file__).read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    cls = next(n for n in main.body if isinstance(n, ast.ClassDef) and n.name == 'Mission')
    return {node.name: compile(ast.Module(body=[node], type_ignores=[]), stl_mission.__file__, 'exec')
            for node in cls.body if isinstance(node, ast.FunctionDef)}


_MISSION_METHODS = _compile_mission_methods()


def source_method(name):
    """Reuse compiled code, keeping injected globals local to each call."""
    namespace = dict(vars(stl_mission))
    namespace['Trigger'] = SimpleNamespace(Request=lambda: object(),Response=lambda: SimpleNamespace())
    exec(_MISSION_METHODS[name], namespace)
    return namespace[name]


def source_tick():
    return source_method('tick')


def test_reported_mass_comes_from_current_simulation_profile():
    metadata = source_method('aircraft_metadata')
    stub = SimpleNamespace(aircraft_type='stl_pacer_quad', controller=None, vtol_stage=None,
                           physics_profile={'mass_kg': 2.4, 'native_vtol': True}, fw_observed=False)
    assert metadata(stub)['simulation_mass_kg'] == 2.4
    stub.physics_profile = {}
    assert metadata(stub)['simulation_mass_kg'] is None


@pytest.mark.parametrize('abort_on_overspeed', [True, False])
def test_native_overspeed_experiment_records_state_without_forcing_abort(abort_on_overspeed):
    state = SimpleNamespace(controller={'vtol_state':4}, vtol_future=None,
        vtol_stage='fixed_wing', plan={'goal':[0.,200.,10.], 'gate':{}},
        reference_flight={'abort_on_fw_overspeed':abort_on_overspeed,
                          'max_speed':20., 'back_transition_duration_s':5.},
        options={'max_acceleration':5., 'max_jerk':12.}, checkpoint={'outcome':'pending'}, events=[])
    state.plan['gate']={'width_m':1.2}
    errors=[];requests=[]
    state.begin_landing=errors.append
    state.request_vtol_stage=lambda *args: requests.append(args)
    source_method('update_vtol')(state,np.array([0.,0.,10.]),np.array([0.,21.,0.]),30.)
    assert errors == (['measured_speed_limit_exceeded'] if abort_on_overspeed else [])
    assert requests == []
    assert state.controller['vtol_state'] == 4


def test_native_back_transition_reports_remaining_distance_not_disabled_speed_limit():
    state = SimpleNamespace(controller={'vtol_state':4}, vtol_future=None,
        vtol_stage='fixed_wing', plan={'goal':[0.,100.,10.], 'gate':{'width_m':1.2}},
        reference_flight={'abort_on_fw_overspeed':False, 'max_speed':20.,
                          'back_transition_duration_s':5.},
        options={'max_acceleration':5., 'max_jerk':12.}, checkpoint={'outcome':'passed'}, events=[])
    errors=[];requests=[]
    state.begin_landing=errors.append
    state.request_vtol_stage=lambda *args: requests.append(args)
    source_method('update_vtol')(state,np.array([0.,0.,10.]),np.array([0.,21.,0.]),30.)
    assert not errors and requests == [(3,30.)]
    assert state.events[-1]['back_transition_trigger']=='measured_stopping_distance'


@pytest.mark.parametrize('remaining, speed, passed, expect', [
    (157.505, 15., True, False), (157.503, 15., True, True),
    (157.503, 15., False, False), (159., 17., True, True),
])
def test_tailsitter_exit_keeps_larger_of_planned_and_observed_reserve(remaining, speed, passed, expect):
    state = SimpleNamespace(controller={'vtol_state':4}, vtol_future=None, vtol_stage='fixed_wing',
        plan={'goal':[0.,remaining,10.], 'gate':{'width_m':1.2},
              'dynamics_validation':{'post_gate_reserve':{'required_distance_m':155.504}}},
        reference_flight={'abort_on_fw_overspeed':False, 'back_transition_duration_s':7.35},
        options={'max_acceleration':5., 'max_jerk':12., 'body_radius':.3},
        checkpoint={'outcome':'passed' if passed else 'pending'}, events=[])
    requests = []
    state.request_vtol_stage = lambda *args: requests.append(args)
    source_method('update_vtol')(state,np.array([0.,0.,10.]),np.array([0.,speed,0.]),30.)
    assert requests == ([(3,30.)] if expect else [])
    if expect:
        assert state.events[-1]['required_braking_reserve_m'] >= 155.504
        assert state.events[-1]['back_transition_trigger'] == (
            'planned_stopping_distance' if speed < 16.8 else 'measured_stopping_distance')


@pytest.mark.parametrize('remaining,passed,entry_limit,expected', [
    (157.505, True, None, 'continue'),
    (157.503, True, None, 'transition'),
    (157.503, False, None, 'continue'),
    (157.503, True, 15., 'waiting_for_measured_speed'),
    (155.503, True, 15., 'infeasible'),
])
def test_runtime_braking_reserve_includes_jerk_body_and_two_metre_margin(
        remaining, passed, entry_limit, expected):
    # 123.48 m transition + 31.724 m jerk-limited braking + 0.3 m body.
    state = SimpleNamespace(controller={'vtol_state': 4}, vtol_future=None,
        vtol_stage='fixed_wing', plan={'goal': [0., remaining, 10.], 'gate': {'width_m': 1.2}},
        reference_flight={'abort_on_fw_overspeed': False, 'back_transition_duration_s': 7.35,
                          'back_entry_ground_speed_m_s': entry_limit},
        options={'max_acceleration': 5., 'max_jerk': 12., 'body_radius': .3},
        checkpoint={'outcome': 'passed' if passed else 'pending'}, events=[])
    errors, requests = [], []
    state.begin_landing = errors.append
    state.request_vtol_stage = lambda *args: requests.append(args)
    source_method('update_vtol')(state, np.array([0., 0., 10.]), np.array([0., 16.8, 0.]), 30.)
    assert requests == ([(3, 30.)] if expected == 'transition' else [])
    assert errors == (['back_transition_entry_speed_or_distance_infeasible'] if expected == 'infeasible' else [])
    if expected in ('infeasible', 'waiting_for_measured_speed'):
        assert state.events[-1]['back_transition_guard'] == expected
        assert state.events[-1]['required_braking_reserve_m'] == pytest.approx(155.504)
    if expected == 'continue':
        assert not state.events


@pytest.mark.parametrize('remaining,expected', [
    (157., 'waiting_for_measured_speed'), (150., 'waiting_for_measured_speed'),
    (130., 'infeasible'),
])
def test_planned_trigger_does_not_override_measured_entry_guard(remaining, expected):
    state = SimpleNamespace(controller={'vtol_state':4}, vtol_future=None, vtol_stage='fixed_wing',
        plan={'goal':[0.,remaining,10.], 'gate':{'width_m':1.2},
              'dynamics_validation':{'post_gate_reserve':{'required_distance_m':155.504}}},
        reference_flight={'abort_on_fw_overspeed':False, 'back_transition_duration_s':7.35,
                          'back_entry_ground_speed_m_s':14.},
        options={'max_acceleration':5., 'max_jerk':12., 'body_radius':.3},
        checkpoint={'outcome':'passed'}, events=[])
    errors = []
    state.begin_landing = errors.append
    source_method('update_vtol')(state,np.array([0.,0.,10.]),np.array([0.,15.,0.]),30.)
    assert state.events[-1]['back_transition_guard'] == expected
    assert state.events[-1]['required_braking_reserve_m'] == pytest.approx(136.175)
    assert errors == (['back_transition_entry_speed_or_distance_infeasible'] if expected == 'infeasible' else [])


def test_front_transition_return_to_mc_is_not_a_successful_fixed_wing_leg():
    state = SimpleNamespace(controller={}, vtol_future=None, vtol_stage='transition_to_fw',
        vtol_stage_start=20., fw_observed=False, front_observed=False,
        plan={'goal':[0.,200.,10.], 'gate':{'width_m':1.2}},
        reference_flight={'front_transition_duration_s':1.5, 'back_transition_duration_s':7.35},
        options={'max_acceleration':5., 'max_jerk':12.}, checkpoint={'outcome':'passed'}, events=[])
    errors = []
    state.begin_landing = errors.append
    update = source_method('update_vtol')
    for now, mode in [(20.1, 3), (20.2, 1), (26.5, 3)]:
        assert not errors
        state.controller['vtol_state'] = mode
        update(state, np.array([0., 30., 10.]), np.array([0., 11., 0.]), now)
    assert not state.fw_observed
    assert errors == ['VTOL_front_transition_reverted_to_MC']


def test_front_transition_retains_space_for_jerk_limited_braking():
    state = SimpleNamespace(controller={'vtol_state': 3}, vtol_future=None,
        vtol_stage='accelerating_for_fw', plan={'goal': [0., 32., 10.], 'gate': {'width_m': 1.2}},
        reference_flight={'back_transition_duration_s': 7.35, 'front_transition_duration_s': 1.5,
                          'fw_min_airspeed_m_s': 14., 'front_entry_ground_speed_m_s': 3.,
                          'front_entry_planned_speed_m_s': 3.},
        options={'max_acceleration': 5., 'max_jerk': 12., 'body_radius': .3}, events=[])
    state.request_vtol_stage = lambda *args: pytest.fail('Not enough braking space')
    velocity = np.array([0., 3., 0.])
    source_method('update_vtol')(state, np.array([0., 0., 10.]), velocity, 30., velocity)
    assert state.vtol_stage == 'skipped_no_transition_space'
    assert state.events[-1]['required_transition_reserve_m'] == pytest.approx(32.575)


def reset_state(height=.4076, backend='mavros'):
    state = SimpleNamespace(backend=backend, phase='landed', locked={'target_id': 1},
        plan={'goal': [0., -40., 10.]}, events=[], start=1., landing=object())
    state.now = lambda: 20.
    state.own_history = [dict(stamp=20., position=[2., .2, height], velocity=[0., 0., .055])]
    state.controller_history = [dict(stamp=20., connected=True, armed=False,
        controller_ready=True, landed=True, landed_state=1, fcu_state_stamp=20.)]
    state.active = lambda: False
    state.grounded = lambda now: source_method('grounded')(state, now)
    state.invalidate_plan = lambda: setattr(state, 'plan', None)
    state.estimate = lambda now: None
    state.transition = lambda phase: setattr(state, 'phase', phase)
    state.publish_status = lambda now: None
    state.save = lambda: None
    return state


@pytest.mark.parametrize('own,controller,expected', [
    (10.2,10.4,True), (10.4,10.1,True), (10.2,10.1,True),
    (10.2-1e-9,10.4,False), (10.4,10.1-1e-9,False),
    (10.4+1e-9,10.4,False), (10.4,10.4+1e-9,False),
])
def test_sim_feedback_accepts_only_inclusive_ros_windows(own,controller,expected):
    state=reset_state()
    state.own_history[-1]['stamp']=own
    state.controller_history[-1].update(stamp=controller,fcu_state_stamp=10.1)
    assert source_method('ready')(state,10.4) is expected
    assert state.grounded(10.4) is expected


@pytest.mark.parametrize('height', [.4076, 3.5])
def test_mavros_grounded_reset_uses_fresh_landed_feedback_not_absolute_altitude(height):
    state = reset_state(height)
    own_before = deepcopy(state.own_history)
    assert state.grounded(20.)
    response = source_method('action')(state, 'reset', SimpleNamespace())
    assert response.success, response.message
    assert state.phase == 'detecting'
    assert state.locked is state.plan is state.start is state.landing is None
    assert state.own_history == own_before  # Reset must never move the aircraft.


@pytest.mark.parametrize('condition', [
    'stale_controller', 'future_controller', 'missing_controller', 'disconnected',
    'not_ready', 'armed', 'airborne', 'unknown_landed', 'expired_extended',
    'stale_fcu', 'future_fcu', 'missing_fcu_stamp', 'moving', 'stale_own', 'future_own',
])
def test_mavros_grounded_and_reset_reject_unverified_landing_even_near_world_ground(condition):
    state = reset_state(.1)
    controller = state.controller_history[-1]
    own = state.own_history[-1]
    if condition == 'stale_controller': controller['stamp'] = 19.69
    elif condition == 'future_controller': controller['stamp'] = 20.01
    elif condition == 'missing_controller': state.controller_history.clear()
    elif condition == 'disconnected': controller['connected'] = False
    elif condition == 'not_ready': controller['controller_ready'] = False
    elif condition == 'armed': controller['armed'] = True
    elif condition == 'airborne': controller.update(landed=False, landed_state=2)
    elif condition == 'unknown_landed': controller['landed_state'] = 0
    elif condition == 'expired_extended': controller['landed'] = False
    elif condition == 'stale_fcu': controller['fcu_state_stamp'] = 17.99
    elif condition == 'future_fcu': controller['fcu_state_stamp'] = 20.01
    elif condition == 'missing_fcu_stamp': controller.pop('fcu_state_stamp')
    elif condition == 'moving': own['velocity'] = [.151, 0., 0.]
    elif condition == 'stale_own': own['stamp'] = 19.79
    elif condition == 'future_own': own['stamp'] = 20.01
    assert not state.grounded(20.)
    response = source_method('action')(state, 'reset', SimpleNamespace())
    assert not response.success
    assert response.message == 'reset_requires_grounded_vehicle_no_pose_teleport'
    assert state.phase == 'landed' and state.plan and state.locked


@pytest.mark.parametrize('height,expected', [(.1, True), (.4076, False), (3.5, False)])
def test_native_grounded_reset_retains_height_guard(height, expected):
    state = reset_state(height, backend='native')
    state.controller_history.clear()
    assert state.grounded(20.) is expected
    response = source_method('action')(state, 'reset', SimpleNamespace())
    assert response.success is expected


def test_reset_still_rejects_active_mission_with_landed_feedback():
    state = reset_state()
    state.active = lambda: True
    response = source_method('action')(state, 'reset', SimpleNamespace())
    assert not response.success
    assert response.message == 'abort_and_land_before_reset'


@pytest.mark.parametrize('phase', ['coordinate_ready', 'preview_ready'])
def test_continuous_path_never_implies_operator_lock_or_launch(phase):
    state = tick_state()
    state.phase = phase
    state.locked = None
    state.options['continuous_takeoff'] = True
    state.estimate = lambda now: {'valid': True}
    state.lock_block_reason = lambda now: ''
    state.can_launch = lambda now: True
    calls = []
    state.lock_estimate = lambda now: calls.append('lock')
    state.start_client = SimpleNamespace(call_async=lambda request: calls.append('arm'))
    source_tick()(state)
    assert state.phase == phase
    assert calls == []


def patrol_state(tmp_path):
    """Use actual mission guards/actions; substitute ROS IO and path preview only."""
    state=reset_state();state.phase='detecting';state.reason='';state.locked=state.plan=None
    state.patrol_auto_launch=True;state.patrol_auto_state='acquiring';state.flight_launched=False
    state.target_source='camera_monocular_size';state.reference_flight={}
    state.options=dict(target_is_virtual_waypoint=True,standoff=0.)
    estimate=dict(scenario()['locked'],stamp=20.,covariance=(np.eye(3)*.01).tolist())
    estimate['evidence']['gimbal_centered']=True
    state.estimates=deque([estimate]);state.controller=dict(armed=False)
    state.ready=lambda now:True
    state.output=tmp_path;state.arm_requests=[]
    state.start_client=SimpleNamespace(service_is_ready=lambda:True,
        call_async=lambda request:state.arm_requests.append(request))
    state.begin_new_recording=lambda:None
    def transition(phase,reason=''):
        state.phase=phase;state.reason=reason
    state.transition=transition
    def preview(now):
        state.plan={'home':state.own['position'],'goal':state.locked['position']}
        state.transition('preview_ready')
    state.begin_preview=preview
    for name in ('estimate','active','lock_estimate','lock_block_reason','coordinate_matches',
                 'calibration_changed','can_launch','launch_block_reason','action','advance_patrol_auto_launch'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    return state


def test_automatic_patrol_locks_camera_coordinate_and_launches_exactly_once(tmp_path):
    state=patrol_state(tmp_path)
    state.advance_patrol_auto_launch(20.)
    assert state.phase=='preview_ready' and state.patrol_auto_state=='locked'
    assert state.locked['position']==state.estimates[-1]['position']
    assert not state.arm_requests  # Preview and launch occupy separate timer ticks.
    state.advance_patrol_auto_launch(20.)
    assert state.phase=='arming' and state.patrol_auto_state=='launched'
    for _ in range(50):state.advance_patrol_auto_launch(20.)
    assert len(state.arm_requests)==1
    # Even a later landing/reset-like state cannot implicitly re-arm automatic flight.
    state.phase='coordinate_ready';state.locked=None;state.flight_launched=False
    state.advance_patrol_auto_launch(20.)
    assert len(state.arm_requests)==1 and state.locked is None


@pytest.mark.parametrize('problem',['invalid','stale','future','source','uncertain','uncentered','not_ready'])
def test_automatic_patrol_cannot_lock_bad_camera_or_controller_state(tmp_path,problem):
    state=patrol_state(tmp_path);estimate=state.estimates[-1]
    if problem=='invalid':estimate['valid']=False
    elif problem=='stale':estimate['stamp']=19.
    elif problem=='future':estimate['stamp']=20.1
    elif problem=='source':estimate['source']='ground_truth'
    elif problem=='uncertain':estimate['covariance']=(np.eye(3)*.26).tolist()
    elif problem=='uncentered':estimate['evidence']['gimbal_centered']=False
    else:state.ready=lambda now:False
    for _ in range(3):state.advance_patrol_auto_launch(20.)
    assert state.patrol_auto_state=='acquiring' and state.locked is None
    assert not state.arm_requests and not state.events


@pytest.mark.parametrize('action',['abort','unlock','reset'])
def test_operator_intervention_cancels_automatic_launch_until_process_restart(tmp_path,action):
    state=patrol_state(tmp_path)
    state.advance_patrol_auto_launch(20.)
    state.action(action,SimpleNamespace())
    for _ in range(3):state.advance_patrol_auto_launch(20.)
    assert state.patrol_auto_state=='cancelled' and not state.arm_requests


def test_automatic_patrol_waits_for_fresh_lock_then_never_retries_failed_launch(tmp_path):
    state=patrol_state(tmp_path);state.advance_patrol_auto_launch(20.)
    state.estimates[-1]['valid']=False
    state.advance_patrol_auto_launch(20.)
    assert not state.arm_requests
    state.estimates[-1]['valid']=True
    attempts=[]
    state.action=lambda action,response:(attempts.append(action) or SimpleNamespace(success=False))
    for _ in range(4):state.advance_patrol_auto_launch(20.)
    assert attempts==['launch'] and state.patrol_auto_state=='blocked'


def coarse_observation(stamp=20., radial=0., transverse=0., radial_variance=16.):
    """Distinct camera exposures, with depth uncertainty along an oblique ray."""
    packet=deepcopy(scenario()['locked'])
    ray=np.array(packet['position']);ray/=np.linalg.norm(ray)
    packet.update(stamp=stamp,position=(np.array(packet['position'])+radial*ray+
        np.array([transverse,0.,0.])).tolist(),covariance=(radial_variance*np.outer(ray,ray)+
        .04*(np.eye(3)-np.outer(ray,ray))).tolist())
    packet['evidence'].update(camera_origin_world=[0.,0.,0.],gimbal_centered=True,target_is_static=False)
    return packet


def coarse_patrol_state(tmp_path):
    state=patrol_state(tmp_path);state.coarse_range_experiment=True
    state.estimates=deque([coarse_observation(17.+.2*i) for i in range(16)],maxlen=100)
    return state


@pytest.mark.parametrize('coarse',[False,True])
def test_coarse_coordinate_policy_preserves_covariance_and_transverse_bound(tmp_path,coarse):
    state=coarse_patrol_state(tmp_path) if coarse else patrol_state(tmp_path)
    covariance=deepcopy(coarse_observation()['covariance'])
    for packet in state.estimates:packet['covariance']=deepcopy(covariance)
    state.advance_patrol_auto_launch(20.)
    assert state.estimates[-1]['covariance']==covariance
    if not coarse:
        assert state.locked is None and not state.arm_requests
        return
    assert state.locked['covariance']==covariance and state.phase=='preview_ready'
    state.estimates[-1]['position'][0]=state.locked['position'][0]+.999
    assert state.coordinate_matches(20.)
    state.estimates[-1]['position'][0]=state.locked['position'][0]+1.001
    assert not state.coordinate_matches(20.)
    state.advance_patrol_auto_launch(20.)
    assert not state.arm_requests


@pytest.mark.parametrize('problem',['stale','future','source','uncertain','uncentered','not_ready'])
def test_coarse_coordinates_still_require_fresh_camera_and_controller(tmp_path,problem):
    state=coarse_patrol_state(tmp_path)
    estimate=state.estimates[-1]
    if problem=='stale':estimate['stamp']=19.
    elif problem=='future':estimate['stamp']=20.1
    elif problem=='source':estimate['source']='ground_truth'
    elif problem=='uncertain':estimate['covariance']=np.diag([25.01,.04,.04]).tolist()
    elif problem=='uncentered':estimate['evidence']['gimbal_centered']=False
    else:state.ready=lambda now:False
    state.advance_patrol_auto_launch(20.)
    assert state.locked is None and not state.arm_requests


def test_coarse_plan_records_experimental_quality_without_shrinking_observation(tmp_path):
    state=coarse_patrol_state(tmp_path)
    state.advance_patrol_auto_launch(20.)
    original=deepcopy(state.locked)
    profile=json.loads((Path(stl_mission.__file__).parents[1]/'config/stl_pacer_quad.json').read_text())
    state.options={k:v for k,v in profile['flight_parameters'].items()
                   if k in inspect.signature(stl_mission.build_static_plan).parameters}
    state.scene={'obstacles':[]};state.publish_plan=lambda:None
    state.controller=dict(controller_ready=True,setpoint_frame='jol/flight_ned',
        origin_world=[0.,0.,0.],north_yaw_world_rad=0.,horizontal_limit_m=65.,height_limit_m=20.)
    source_method('prepare_plan')(state,20.)
    assert state.plan['coarse_range_experiment'] is True and state.plan['contact_valid'] is False
    assert state.plan['coordinate_quality']=='coarse_monocular_experiment'
    snapshot=json.loads((tmp_path/'source_snapshot.json').read_text())
    assert snapshot['estimate']==original and state.locked==original


@pytest.mark.parametrize('radial,transverse,coarse,expected', [
    (.999,0.,False,True),(1.001,0.,False,False),(0.,1.,False,False),(1.87,0.,False,False),
    (1.87,0.,True,True),(-1.87,0.,True,True),(0.,1.01,True,False),
    (0.,1.,True,False),(4.,0.,True,False),
])
def test_coordinate_consistency_relaxes_only_bounded_camera_depth(radial,transverse,coarse,expected):
    locked=coarse_observation();latest=coarse_observation(radial=radial,transverse=transverse)
    before=deepcopy((locked,latest))
    result=stl_mission.coordinate_consistency(locked,latest,coarse)
    assert result['matches'] is expected
    assert result['distance_m']==pytest.approx(np.hypot(radial,transverse))
    if coarse:
        assert result['radial_delta_m']==pytest.approx(radial)
        assert result['transverse_delta_m']==pytest.approx(abs(transverse))
        assert result['radial_tolerance_m']==pytest.approx(4.)
        assert result['transverse_tolerance_m']==1.
    assert (locked,latest)==before  # Never mutate the frozen target or its covariance.


@pytest.mark.parametrize('locked_variance,latest_variance,expected',[(.01,.01,1.),(1.,16.,4.),(100.,100.,5.)])
def test_coordinate_consistency_uses_projected_uncertainty_with_one_to_five_metre_bounds(
        locked_variance,latest_variance,expected):
    locked=coarse_observation(radial_variance=locked_variance)
    latest=coarse_observation(radial=expected-.001,radial_variance=latest_variance)
    assert stl_mission.coordinate_consistency(locked,latest,True)['matches']
    result=stl_mission.coordinate_consistency(locked,
        coarse_observation(radial=expected+.001,radial_variance=latest_variance),True)
    assert not result['matches'] and result['reason']=='radial_change_exceeded'
    assert result['radial_tolerance_m']==pytest.approx(expected)


@pytest.mark.parametrize('problem',[
    'no_locked','no_latest','missing_origin','nan_origin','zero_ray','nan_position',
    'missing_covariance','nan_covariance','negative_covariance','asymmetric_covariance',
])
def test_coarse_coordinate_consistency_fails_closed_for_invalid_geometry(problem):
    locked=coarse_observation();latest=coarse_observation()
    if problem=='no_locked':locked=None
    elif problem=='no_latest':latest=None
    elif problem=='missing_origin':locked['evidence'].pop('camera_origin_world')
    elif problem=='nan_origin':locked['evidence']['camera_origin_world'][0]=float('nan')
    elif problem=='zero_ray':locked['evidence']['camera_origin_world']=locked['position'][:]
    elif problem=='nan_position':latest['position'][0]=float('nan')
    elif problem=='missing_covariance':latest.pop('covariance')
    elif problem=='nan_covariance':latest['covariance'][0][0]=float('nan')
    elif problem=='negative_covariance':latest['covariance'][0][0]=-1.
    elif problem=='asymmetric_covariance':latest['covariance'][0][1]=1.
    result=stl_mission.coordinate_consistency(locked,latest,True)
    assert result['matches'] is False and result['reason']=='invalid_coordinate_geometry'


def test_coarse_lock_uses_latest_actual_exposure_after_three_seconds_without_averaging(tmp_path):
    state=coarse_patrol_state(tmp_path)
    # A bounded 1.87m depth discrepancy from trial41 is allowed during settling.
    state.estimates[0]=coarse_observation(17.,radial=1.87)
    original=deepcopy(list(state.estimates))
    assert stl_mission.coarse_lock_stable(state.estimates,state.estimates[-1],20.)
    assert state.lock_estimate(20.) is state.estimates[-1]
    state.advance_patrol_auto_launch(20.)
    assert state.locked==original[-1] and list(state.estimates)==original
    state.advance_patrol_auto_launch(20.)
    for _ in range(5):state.advance_patrol_auto_launch(20.)
    assert len(state.arm_requests)==1 and state.patrol_auto_state=='launched'


@pytest.mark.parametrize('problem',[
    'short_history','duplicate_frames','missing_frames','invalid_frame','uncentered',
    'id','calibration','ground_truth','uncertain','radial_jump','transverse_jump',
    'latest_stale','latest_future',
])
def test_coarse_lock_requires_continuous_real_camera_history(tmp_path,problem):
    state=coarse_patrol_state(tmp_path);now=20.
    if problem=='short_history':state.estimates.popleft()
    elif problem=='duplicate_frames':state.estimates=deque([coarse_observation(20.) for _ in range(100)])
    elif problem=='missing_frames':del state.estimates[1];del state.estimates[1]
    elif problem=='invalid_frame':state.estimates[5]['valid']=False
    elif problem=='uncentered':state.estimates[5]['evidence']['gimbal_centered']=False
    elif problem=='id':state.estimates[5]['target_id']=2
    elif problem=='calibration':state.estimates[5]['calibration_revision']='sim2'
    elif problem=='ground_truth':state.estimates[5]['source']='ground_truth'
    elif problem=='uncertain':state.estimates[5]['covariance']=(np.eye(3)*25.01).tolist()
    elif problem=='radial_jump':state.estimates[5]=coarse_observation(18.,radial=2.01)
    elif problem=='transverse_jump':state.estimates[5]=coarse_observation(18.,transverse=1.01)
    elif problem=='latest_stale':now=20.81
    elif problem=='latest_future':now=19.99
    assert not stl_mission.coarse_lock_stable(state.estimates,state.estimates[-1],now)
    if problem not in ('latest_stale','latest_future'):
        assert state.lock_block_reason(now)=='coarse_coordinate_settling_required'
        state.advance_patrol_auto_launch(now)
        assert state.locked is None and not state.arm_requests


@pytest.mark.parametrize('change',['id','calibration','stale','future','invalid','revision_latched'])
def test_coarse_depth_tolerance_never_overrides_locked_identity_or_freshness(tmp_path,change):
    state=coarse_patrol_state(tmp_path);state.advance_patrol_auto_launch(20.)
    state.estimates.append(coarse_observation(radial=1.87))
    if change=='id':state.estimates[-1]['target_id']=2
    elif change=='calibration':state.estimates[-1]['calibration_revision']='sim2'
    elif change=='stale':state.estimates=deque([coarse_observation(19.,radial=1.87)])
    elif change=='future':state.estimates=deque([coarse_observation(20.1,radial=1.87)])
    elif change=='invalid':state.estimates[-1]['valid']=False
    else:state.lock_revision_changed=True
    assert not state.coordinate_matches(20.)
    state.advance_patrol_auto_launch(20.)
    assert not state.arm_requests


def tick_state():
    data = scenario()
    state = SimpleNamespace(**{k: v for k, v in data.items()
        if k not in ('now', 'loss_since', 'loss_position', 'latest_estimate')})
    state.clock = 20.
    state.now = lambda: state.clock
    state.last_now = 20.
    state.own_history = [state.own]
    state.estimates = deque([data['latest_estimate']])
    state.sensor_unavailable_since = None
    state.terminal_loss_position = state.terminal_loss_eligible = None
    state.advance_preview_reference = state.retry_ground_reference_preview = lambda now: None
    state.estimate = lambda now: None
    state.coordinate_matches = state.calibration_changed = lambda now: False
    state.active = lambda: False
    state.landing_reasons = []
    state.begin_landing = lambda reason: state.landing_reasons.append(reason)
    state.publish_status = lambda now, sample: None
    state.last_save = 20.
    state.save = state.publish_plan = lambda: None
    state.saved_samples = 0
    record = source_method('record_sample')
    state.record_sample = lambda row: record(state, row)
    landing_record = source_method('record_landing_sample')
    state.record_landing_sample = lambda now: landing_record(state, now)
    state.backend_metadata = lambda: {}
    return state


def test_real_tick_retains_outage_deadline_and_never_revives_aged_conflict():
    tick = source_tick()
    state = tick_state()
    state.estimates[-1]['valid'] = True  # A fresh, nonmatching coordinate.
    tick(state)
    assert state.terminal_loss_eligible is False
    state.clock = state.own['stamp'] = 21.1
    tick(state)  # The conflicting observation is now stale, but remains disqualifying.
    assert state.coordinate_mode == 'unavailable'
    assert state.sensor_unavailable_since == 20.
    assert state.landing_reasons == ['sensor_coordinate_unavailable']


def test_real_tick_terminal_mode_still_executes_controller_loss_watchdog():
    state = tick_state()
    state.active = lambda: True
    state.ready = lambda now: False
    state.backend = 'native'
    state.begin_emergency_landing = lambda reason: state.landing_reasons.append(reason)
    source_tick()(state)
    assert state.coordinate_mode == 'locked_static_terminal'
    assert state.landing_reasons == ['own_or_controller_lost_watchdog_descent']


def completed_landing_state():
    """Actual completion/watchdog methods, with no live ROS service calls."""
    state=tick_state();state.phase='autopilot_landing';state.backend='mavros'
    state.clock=116.55;state.last_now=state.last_save=116.50
    state.own.update(stamp=116.52,position=[-2.,0.,.4],velocity=[0.,0.,0.])
    state.controller=dict(stamp=116.52,connected=True,armed=False,landed=True,
        landed_state=1,adapter_phase='standby',pending_control_command=False,
        fcu_state_stamp=116.52,fcu_system_status=0,controller_ready=False,
        return_stage='complete')
    state.controller_history=deque([state.controller]);state.return_future=None
    state.autopilot_land_start=80.;state.emergency_local_landing=False
    state.reason='user_abort';state.events=[];state.stop_requests=[]
    state.samples=[];state.flown=deque(maxlen=2000);state.flown_pub=None
    state.publish_path=lambda *args:None
    state.stop_client=SimpleNamespace(service_is_ready=lambda:True,
        call_async=lambda request:state.stop_requests.append(request))
    def transition(phase,reason=''):
        state.phase=phase;state.reason=reason
        state.events.append(dict(phase=phase,reason=reason))
    state.transition=transition
    for name in ('active','ready','autopilot_landing_complete','autopilot_stop','begin_emergency_landing','backend_metadata'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    return state


@pytest.mark.parametrize('controller_ready',[False,True])
def test_confirmed_landing_finishes_before_readiness_watchdog_and_never_sends_stop(controller_ready):
    state=completed_landing_state();state.controller['controller_ready']=controller_ready
    source_tick()(state)
    assert state.phase=='aborted' and state.reason=='user_abort'
    assert state.stop_requests==[] and not state.emergency_local_landing
    assert state.events==[dict(phase='aborted',reason='user_abort')]
    source_tick()(state)
    assert len(state.events)==1 and state.stop_requests==[]  # Terminal state stays terminal.


@pytest.mark.parametrize('stamp,valid', [
    (30.2,True), (30.2-1e-9,False), (32.2+1e-9,False), (float('nan'),False), (True,False),
])
def test_fcu_window_matches_at_ground_reset_and_landing(stamp,valid):
    state=completed_landing_state()
    state.own_history[-1]['stamp']=32.2
    state.controller.update(stamp=32.2,controller_ready=True,fcu_state_stamp=stamp)
    assert source_method('grounded')(state,32.2) is valid
    assert state.autopilot_landing_complete(32.2) is valid


@pytest.mark.parametrize('reply', ['accepted','rejected','error'])
@pytest.mark.parametrize('ready', [True,False])
def test_return_response_and_disarm_in_same_tick(reply,ready):
    state=completed_landing_state()
    state.controller['controller_ready']=ready
    state.return_requested=True
    state.return_future=SimpleNamespace(done=lambda:True,
        exception=lambda:RuntimeError() if reply=='error' else None,
        result=lambda:SimpleNamespace(success=reply=='accepted'))
    source_tick()(state)
    assert state.return_future is None and state.phase=='aborted'
    assert state.events[0]==dict(stamp=state.clock,action='return_response',result=reply)
    if reply=='accepted':
        assert state.reason=='user_abort' and state.return_requested
        assert not state.emergency_local_landing and not state.stop_requests
    else:
        assert state.reason.endswith('return_rejected_emergency_local_landing')
        assert state.emergency_local_landing and not state.return_requested
        assert len(state.stop_requests)==1


def test_landing_sample_keeps_extra_position_only_for_different_source_times():
    state = completed_landing_state()
    metadata = source_method('backend_metadata')
    state.backend_metadata = lambda: metadata(state)
    state.controller.update(position=[-1.9, 0., .4], launch_home_world=[-2.,0.,.4], return_home_error_m=.1)
    state.controller['stamp'] -= .032
    state.record_landing_sample(state.clock)
    assert state.samples[-1]['controller_position_world'] == [-1.9,0.,.4]
    assert state.samples[-1]['position'] == [-2.,0.,.4]
    state.controller.update(stamp=state.own['stamp'], position=state.own['position'], return_home_error_m=0.)
    state.record_landing_sample(state.clock)
    assert 'controller_position_world' not in state.samples[-1]


def test_landing_retains_controller_attitude_without_filling_missing_values():
    state = completed_landing_state()
    metadata = source_method('backend_metadata')
    state.backend_metadata = lambda: metadata(state)
    observed = dict(vtol_state=3, attitude_quaternion_world=[0., 0., 0., 1.],
                    nose_axis_world=[0., 0., 1.], airspeed_m_s=0.)
    state.controller.update(observed)
    state.controller['stamp'] -= .032
    state.record_landing_sample(state.clock)
    row = state.samples[-1]
    assert {k: row[k] for k in observed} == observed
    assert row['controller_stamp'] == state.controller['stamp'] != row['own_stamp']
    assert 'desired_velocity' not in row and 'tracking_error_m' not in row
    for key in observed:
        state.controller.pop(key)
    state.record_landing_sample(state.clock)
    assert all(state.samples[-1].get(key) is None for key in observed)


@pytest.mark.parametrize('takeoff_height', [3., 7.])
@pytest.mark.parametrize('subscribers', [0, 1])
def test_terminal_status_refreshes_controller_before_reporting_landed_feedback(monkeypatch, takeoff_height, subscribers):
    state=completed_landing_state();latest=state.controller_history[-1]
    state.controller=dict(latest,armed=True,landed_state=2,return_stage='landing')
    state.locked=state.plan=None;state.options.update(standoff=0.,takeoff_height=takeoff_height)
    state.target_source='camera_monocular_size'
    state.lock_block_reason=lambda now:'no_valid_sensor_coordinate'
    state.launch_block_reason=Mock(return_value='lock_required_with_fresh_coordinate')
    state.aircraft_metadata=lambda:{}
    packets=[]
    state.status_pub=SimpleNamespace(get_subscription_count=lambda:subscribers,
                                     publish=lambda msg:packets.append(json.loads(msg.data)))
    monkeypatch.setattr(stl_mission,'String',lambda **kwargs:SimpleNamespace(**kwargs),raising=False)
    for name in ('publish_status','backend_metadata','grounded','can_launch'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    source_tick()(state)
    assert state.controller is latest
    if not subscribers:
        assert not packets
        state.launch_block_reason.assert_not_called()
        state.status_pub.get_subscription_count=lambda:1
        state.publish_status(state.clock)
    assert packets[-1]['phase']=='aborted' and packets[-1]['controller_ready'] is False
    assert packets[-1]['armed'] is False and packets[-1]['landed_state']==1
    assert packets[-1]['return_stage']=='complete' and not state.stop_requests
    assert packets[-1]['takeoff_height']==takeoff_height
    assert packets[-1]['emergency_local_landing'] is False
    state.launch_block_reason.assert_called_once_with(state.clock)
    assert not packets[-1]['can_launch']
    assert packets[-1]['launch_block_reason']==state.launch_block_reason.return_value
    state.emergency_local_landing=True
    state.publish_status(state.clock)
    assert packets[-1]['emergency_local_landing'] is True
    assert packets[-1]['can_reset'] is False
    latest['controller_ready']=True
    state.publish_status(state.clock)
    assert packets[-1]['can_reset'] is True
    state.phase='autopilot_landing'
    state.publish_status(state.clock)
    assert packets[-1]['can_reset'] is False


@pytest.mark.parametrize('stage,at_home,error',[
    ('complete',True,'return_home_arrived'),
    ('failed_emergency_landing',False,'return_measured_position_outside_flight_envelope'),
    ('failed_emergency_landing',None,'return_measured_position_outside_flight_envelope'),
])
def test_terminal_report_uses_the_disarm_feedback_that_proved_landing(tmp_path,stage,at_home,error):
    state=completed_landing_state();latest=state.controller_history[-1]
    state.flight_launched=True
    latest.update(return_stage=stage,return_landed_at_home=at_home,error=error,
                  fcu_state_stamp=116.43, mode='AUTO.LAND')
    state.controller=dict(latest,armed=True,adapter_phase='landing',return_stage='landing',error='')
    state.output=tmp_path;state.plan=state.locked=None
    state.target_source='camera_monocular_size';state.aircraft_metadata=lambda:{}
    messages=[]
    state.get_logger=lambda:SimpleNamespace(info=messages.append)
    for name in ('transition','save'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    source_tick()(state)
    report=json.loads((tmp_path/'report.json').read_text())
    assert report['phase']=='aborted' and report['armed'] is False
    assert report['landed_state']==1 and report['return_stage']==stage
    assert report['emergency_local_landing'] is False
    assert report['reason']=='user_abort' and report['return_landed_at_home'] is at_home
    assert report['samples']==1
    row=json.loads((tmp_path/'telemetry.jsonl').read_text())
    assert row['stamp']==state.clock and row['own_stamp']==state.own['stamp']
    assert row['controller_stamp']==report['controller_stamp']==latest['stamp']
    assert row['fcu_state_stamp']==report['fcu_state_stamp']==116.43
    assert row['autopilot_mode']=='AUTO.LAND' and row['armed'] is False
    assert row['return_stage']==stage and row['return_landed_at_home'] is at_home
    assert messages[-1].startswith('Static flight aborted: user_abort')
    assert 'return_stage='+stage in messages[-1] and 'controller_error='+error in messages[-1]
    assert 'return_landed_at_home='+str(at_home) in messages[-1]
    assert not report['arrived'] and not state.stop_requests
    # A delayed reset or expired feedback must not rewrite the completed sortie.
    assert not state.ready(state.clock+2.1) and state.controller is None
    assert state.backend_metadata()['armed'] is None
    state.save()
    assert json.loads((tmp_path/'report.json').read_text()) == report
    assert json.loads((tmp_path/'telemetry.jsonl').read_text()) == row
    state.transition('detecting')
    source_method('begin_new_recording')(state)
    archive=next((tmp_path/'flights').iterdir())
    assert json.loads((archive/'report.json').read_text()) == report
    state.save()
    assert json.loads((tmp_path/'report.json').read_text())['phase']=='detecting'


@pytest.mark.parametrize('offset', [-.21, .01])
def test_terminal_fc_record_survives_missing_causal_pose_without_emitting_fake_position(tmp_path, offset):
    state = completed_landing_state()
    state.own['stamp'] = state.clock+offset
    state.controller.update(return_landed_at_home=True, fcu_state_stamp=116.42)
    state.output = tmp_path
    state.plan = state.locked = None
    state.flight_launched = True
    state.target_source = 'camera_monocular_size'
    state.aircraft_metadata = lambda: {}
    state.get_logger = lambda: SimpleNamespace(info=lambda message: None)
    for name in ('transition', 'save'):
        method = source_method(name)
        setattr(state, name, lambda *args, method=method: method(state, *args))
    source_tick()(state)
    assert state.phase == 'aborted' and not state.stop_requests
    assert not (tmp_path/'telemetry.jsonl').read_text()
    report = json.loads((tmp_path/'report.json').read_text())
    assert report['samples'] == 0 and report['armed'] is False
    assert report['controller_stamp'] == 116.52 and report['fcu_state_stamp'] == 116.42
    assert report['landed_state'] == 1 and report['return_landed_at_home'] is True


@pytest.mark.parametrize('reported', [4, 2, 3, 0, None])
def test_return_sample_separates_reported_vtol_state_from_request(reported):
    state=completed_landing_state()
    state.controller.update(armed=True,landed=False,landed_state=2,adapter_phase='returning',
        controller_ready=True,return_stage='transition_mc',vtol_requested_state=3)
    if reported is not None:
        state.controller['vtol_state']=reported
    state.vtol_stage='fixed_wing'
    source_tick()(state)
    assert state.samples[-1]['vtol_requested_state']==3
    assert state.samples[-1]['vtol_state']==reported
    assert state.samples[-1]['controller_stamp']==state.controller['stamp']
    assert state.phase=='autopilot_landing' and not state.stop_requests


@pytest.mark.parametrize('problem',[
    'stale_packet','future_packet','stale_fcu','future_fcu','missing_fcu_stamp',
    'disconnected','armed','airborne','stale_extended_state','missing_landed',
    'adapter_landing','pending_command','missing_pending_command','pending_return',
])
def test_landing_completion_requires_fresh_disarm_and_completed_control_state(problem):
    state=completed_landing_state();packet=state.controller
    if problem=='stale_packet':packet['stamp']=116.24
    elif problem=='future_packet':packet['stamp']=116.56
    elif problem=='stale_fcu':packet['fcu_state_stamp']=114.54
    elif problem=='future_fcu':packet['fcu_state_stamp']=116.56
    elif problem=='missing_fcu_stamp':packet.pop('fcu_state_stamp')
    elif problem=='disconnected':packet['connected']=False
    elif problem=='armed':packet['armed']=True
    elif problem=='airborne':packet['landed_state']=2
    elif problem=='stale_extended_state':packet['landed']=False
    elif problem=='missing_landed':packet.pop('landed')
    elif problem=='adapter_landing':packet['adapter_phase']='landing'
    elif problem=='pending_command':packet['pending_control_command']=True
    elif problem=='missing_pending_command':packet.pop('pending_control_command')
    else:state.return_future=object()
    assert not state.autopilot_landing_complete(state.clock)


@pytest.mark.parametrize('phase',['takeoff','spline_tracking','autopilot_landing'])
def test_airborne_readiness_loss_still_issues_one_emergency_stop_and_waits_for_landing(phase):
    state=completed_landing_state();state.phase=phase
    state.controller.update(armed=True,landed=False,landed_state=2,
        adapter_phase='landing',return_stage='landing')
    source_tick()(state)
    assert state.phase=='autopilot_landing' and state.emergency_local_landing
    assert len(state.stop_requests)==1
    assert any(event.get('reason')=='own_or_controller_lost_watchdog_descent' for event in state.events)
    source_tick()(state)
    assert state.phase=='autopilot_landing' and len(state.stop_requests)==1


@pytest.mark.parametrize('fault,own,controller,ready', [
    ('rt154','stale','current',True),
    ('rt228','stale','current',True),
    ('future','future_only','current',True),
    ('missing','current','missing',None),
    ('both','stale','stale',None),
    ('not_ready','current','current',False),
])
def test_airborne_loss_records_feedback_at_first_watchdog_decision(fault,own,controller,ready):
    state=completed_landing_state()
    state.phase='arrived'
    state.controller.update(armed=True,landed=False,landed_state=2,controller_ready=fault!='not_ready')
    if fault in ('rt154','rt228','both'):
        age={'rt154':.227,'rt228':.203,'both':.31}[fault]
        state.own['stamp']=state.controller['stamp']=state.clock-age
        state.own_history.append(dict(state.own,stamp=state.clock+.01))
    elif fault=='future':
        state.own['stamp']=state.clock+.01
    elif fault=='missing':
        state.controller_history.clear()
    source_tick()(state)
    source_tick()(state)
    [feedback]=[e['feedback'] for e in state.events if e.get('action')=='emergency_local_landing']
    assert state.phase=='autopilot_landing' and len(state.stop_requests)==1
    assert feedback['checked_at']==state.clock
    assert feedback['own']['state']==own and feedback['controller']['state']==controller
    assert feedback['controller_ready'] is ready
    if fault in ('rt154','rt228'):
        assert feedback['own']['age_s']==pytest.approx(age)
        assert feedback['controller']['age_s']==pytest.approx(age)


@pytest.mark.parametrize('accepted',[True,False])
def test_return_watchdog_keeps_request_and_distinguishes_pending_reply(accepted):
    state=completed_landing_state()
    state.controller.update(armed=True,landed=False,landed_state=2,controller_ready=True)
    state.own['stamp']=state.controller['stamp']=state.clock-.209
    state.return_requested=True
    state.events.append(dict(stamp=state.clock-.19,action='return_to_takeoff'))
    cancelled=[]
    state.return_future=SimpleNamespace(done=lambda:accepted,exception=lambda:None,
        result=lambda:SimpleNamespace(success=True),cancel=lambda:cancelled.append(True))
    source_tick()(state)
    source_tick()(state)
    [event]=[e for e in state.events if e.get('action')=='emergency_local_landing']
    assert event['home_return_requested'] and event['return_response_pending'] is not accepted
    assert event['feedback']['own']['age_s']==pytest.approx(.209)
    assert [e['result'] for e in state.events if e.get('action')=='return_response']==(
        ['accepted'] if accepted else [])
    assert cancelled==([] if accepted else [True])
    assert len(state.stop_requests)==1


def test_late_return_rejection_and_expiry_issue_one_stop():
    state=completed_landing_state()
    state.autopilot_land_start=state.clock-94.
    state.controller.update(armed=True,landed=False,landed_state=2,controller_ready=True,
                            adapter_phase='landing',return_stage='landing')
    state.return_requested=True
    state.return_future=SimpleNamespace(done=lambda:True,exception=lambda:None,
                                        result=lambda:SimpleNamespace(success=False))
    source_tick()(state)
    assert len(state.stop_requests)==1
    assert state.emergency_local_landing and not state.return_requested
    assert state.phase=='aborted' and state.reason=='PX4_landing_timeout'
    assert any(e.get('reason')=='return_rejected_emergency_local_landing' for e in state.events)


def test_return_plan_written_once_per_sortie(tmp_path,monkeypatch):
    state=completed_landing_state()
    state.output=tmp_path
    state.return_plan_saved=False
    state.controller.update(armed=True,landed=False,landed_state=2,controller_ready=True,
                            adapter_phase='returning',return_stage='returning')
    tick=source_tick()
    path=tmp_path/'return_plan.json'
    tick(state)
    assert not path.exists()
    state.controller['return_plan']={'goal':[0.,0.,3.]}
    tick(state)
    first=path.read_bytes()
    assert json.loads(first)==state.controller['return_plan']
    with monkeypatch.context() as patch:
        patch.setattr(Path,'exists',Mock(side_effect=AssertionError('repeated path check')))
        patch.setitem(tick.__globals__,'_write_snapshot',Mock(side_effect=AssertionError('duplicate write')))
        tick(state)
    state.flight_launched=True
    source_method('begin_new_recording')(state)
    assert not path.exists() and not state.return_plan_saved
    assert next((tmp_path/'flights').glob('*/return_plan.json')).read_bytes()==first
    state.controller['return_plan']={'goal':[0.,0.,4.]}
    tick(state)
    assert json.loads(path.read_bytes())==state.controller['return_plan']


@pytest.mark.parametrize('returning,age,expired', [
    (False, 91., True), (True, 94., False), (True, 151., True),
])
def test_landing_keeps_original_deadline_when_controller_goes_stale(returning, age, expired):
    state = completed_landing_state()
    state.autopilot_land_start = state.clock-age
    state.return_requested = returning
    state.controller_history.clear()
    source_tick()(state)
    assert len(state.stop_requests) == 1
    assert state.phase == ('aborted' if expired else 'autopilot_landing')
    if not expired:
        state.controller_history.append(dict(stamp=state.clock, fcu_state_stamp=state.clock,
            connected=True, armed=False, landed_state=1, landed=True, adapter_phase='standby',
            pending_control_command=False, return_stage='complete'))
        source_tick()(state)
        assert state.phase == 'aborted' and state.reason == 'user_abort'
        assert len(state.stop_requests) == 1


def test_landing_with_expired_extended_feedback_does_not_end_even_if_disarmed():
    state=completed_landing_state();state.controller['landed']=False
    source_tick()(state)
    assert state.phase=='autopilot_landing' and len(state.stop_requests)==1
    state.controller['landed']=True
    source_tick()(state)
    assert state.phase=='aborted' and len(state.stop_requests)==1


def test_real_tick_terminal_timeout_aborts_without_refreshing_deadline():
    tick = source_tick()
    state = tick_state()
    tick(state)
    assert state.coordinate_mode == 'locked_static_terminal'
    state.clock = state.own['stamp'] = 35.1
    state.estimates[-1]['stamp'] = 35.1
    tick(state)
    assert state.sensor_unavailable_since == 20.
    assert state.coordinate_mode == 'unavailable'
    assert state.landing_reasons == ['sensor_coordinate_unavailable']


@pytest.mark.parametrize('mismatch',[False,True])
def test_coarse_flight_keeps_one_second_sensor_watchdog_and_explains_mismatch(mismatch):
    state=tick_state();state.phase='takeoff';state.coarse_range_experiment=True
    state.target_source='camera_monocular_size';state.locked=coarse_observation()
    state.estimates=deque([coarse_observation(transverse=1.01)])
    if not mismatch:state.estimates[-1]['valid']=False
    for name in ('estimate','coordinate_matches'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    tick_at(state,20.)
    assert state.sensor_unavailable_since==20. and not state.landing_reasons
    state.estimates[-1]['stamp']=20.99
    tick_at(state,20.99)
    assert not state.landing_reasons  # Tolerance must not shorten or extend the deadline.
    state.estimates[-1]['stamp']=21.
    tick_at(state,21.)
    reason='sensor_coordinate_mismatch' if mismatch else 'sensor_coordinate_unavailable'
    assert state.landing_reasons==[reason]
    assert state.coordinate_mode==('live' if mismatch else 'unavailable')


def test_coarse_recovery_resets_watchdog_only_with_a_matching_live_observation():
    state=tick_state();state.phase='takeoff';state.coarse_range_experiment=True
    state.target_source='camera_monocular_size';state.locked=coarse_observation()
    state.estimates=deque([coarse_observation(transverse=1.01)])
    for name in ('estimate','coordinate_matches'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    tick_at(state,20.)
    state.estimates.append(coarse_observation(20.5,radial=1.87))
    tick_at(state,20.5)
    assert state.sensor_unavailable_since is None
    state.estimates.append(coarse_observation(21.,transverse=1.01))
    tick_at(state,21.)
    assert state.sensor_unavailable_since==21. and not state.landing_reasons


def start_future(message='fresh_landed_EKF_reference_and_prestream_required', *, success=False, error=None, done=True):
    return SimpleNamespace(done=lambda: done, exception=lambda: error,
        result=lambda: SimpleNamespace(success=success, message=message))


def arming_state():
    state = tick_state()
    state.phase = 'arming'
    state.active = lambda: True
    state.backend = 'mavros'
    state.ready = state.grounded = lambda now: True
    state.controller = dict(origin_world=[0., 0., 0.], north_yaw_world_rad=1.57,
        armed=False, fcu_system_status=3, landed_state=1, mode='STANDBY')
    state.lock_frame = dict(origin_world=[0., 0., 0.], north_yaw_world_rad=1.57)
    state.arm_requested = 20.
    state.arm_retry_count = 0
    state.arm_retry_at = None
    state.arm_future = start_future()
    state.events = []
    state.start_requests = []

    def start(request):
        state.start_requests.append(state.clock)
        return start_future()

    state.start_client = SimpleNamespace(service_is_ready=lambda: True, call_async=start)
    method = source_method('retry_transient_start')
    state.retry_transient_start = lambda now, message: method(state, now, message)
    return state


def tick_at(state, time):
    state.clock = state.own['stamp'] = time
    source_tick()(state)


def test_real_tick_retries_only_explicit_prearm_refusal_with_bounded_spacing():
    state = arming_state()
    tick_at(state, 20.)
    assert state.arm_retry_at == pytest.approx(20.35)
    tick_at(state, 20.2)
    assert not state.start_requests
    tick_at(state, 20.36)
    tick_at(state, 20.40)
    tick_at(state, 20.76)
    tick_at(state, 20.80)
    tick_at(state, 21.16)
    tick_at(state, 21.20)
    assert state.start_requests == [20.36, 20.76, 21.16]
    assert state.arm_retry_count == 3
    assert state.arm_requested == 20.  # Original launch deadline never restarts.
    assert state.landing_reasons == ['PX4_start_rejected: fresh_landed_EKF_reference_and_prestream_required']


@pytest.mark.parametrize('condition', ['armed', 'unhealthy', 'airborne', 'not_grounded', 'service_missing', 'late'])
def test_retry_never_bypasses_current_preflight_conditions(condition):
    state = arming_state()
    if condition == 'armed': state.controller['armed'] = True
    elif condition == 'unhealthy': state.controller['fcu_system_status'] = 2
    elif condition == 'airborne': state.controller['landed_state'] = 2
    elif condition == 'not_grounded': state.grounded = lambda now: False
    elif condition == 'service_missing': state.start_client.service_is_ready = lambda: False
    tick_at(state, 23. if condition == 'late' else 20.)
    assert not state.start_requests and state.arm_retry_at is None
    assert state.landing_reasons == ['PX4_start_rejected: fresh_landed_EKF_reference_and_prestream_required']


@pytest.mark.parametrize('message,error', [
    ('duplicate_start_or_airborne_vehicle', None),
    ('MAVROS_mode_and_arming_services_required', None),
    ('PX4_arm_rejected', None),
    ('', RuntimeError('start_service_disconnected')),
])
def test_real_tick_retains_rejection_reason_and_never_retries_other_failures(message, error):
    state = arming_state()
    state.arm_future = start_future(message, error=error)
    tick_at(state, 20.)
    assert not state.start_requests and state.arm_retry_at is None
    assert state.landing_reasons == ['PX4_start_rejected: '+(str(error) if error else message)]


def test_accepted_start_is_not_repeated_and_original_15s_timeout_remains():
    state = arming_state()
    state.arm_future = start_future('OFFBOARD_arming_requested_wait_for_armed_state', success=True)
    tick_at(state, 20.)
    assert not state.start_requests and not state.landing_reasons
    tick_at(state, 35.01)
    assert not state.start_requests
    assert state.landing_reasons == ['PX4_arming_timeout']


def flying_gate_state():
    """Actual planner and tick methods, with ROS publishers/services replaced."""
    state = tick_state()
    state.options.update(continuous_takeoff=True, takeoff_join_speed=.15,
                         target_is_pass_through_gate=True, max_speed=4.,
                         max_acceleration=2., max_jerk=6., body_radius=.3,
                         gate_exit_distance=5., standoff=0., controller_profile='aggressive_multicopter')
    state.plan = stl_mission.build_static_plan([-2., 0., .2], [0., -40., 10.], **state.options)
    state.start = 20.
    state.clock = state.start + state.plan['segments'][0]['duration_s'] + .5
    sample = stl_mission.sample_plan(state.plan, state.clock-state.start)
    state.own.update(stamp=state.clock, position=sample['position'], velocity=sample['velocity'])
    state.phase = 'spline_tracking'
    state.backend = 'mavros'
    state.active = state.ready = lambda *args: True
    state.coordinate_matches = lambda now: True
    state.estimate = lambda now: dict(state.locked, stamp=now)
    state.controller = dict(origin_world=[0., 0., 0.], north_yaw_world_rad=1.57,
                            controller_ready=True, setpoint_frame='jol/flight_ned',
                            armed=True, mode='OFFBOARD')
    state.lock_frame = dict(origin_world=[0., 0., 0.], north_yaw_world_rad=1.57)
    state.reference_flight = {}
    state.reference_history = deque()
    state.transfer_start = state.clock
    state.checkpoint = dict(outcome='pending')
    state.gate_feedback = None
    state.dwell = None
    state.events, state.samples, state.flown = [], [], deque(maxlen=2000)
    state.commands, state.return_requests, state.reset_requests = [], [], []
    state.vision_last_target = None
    state.return_client = SimpleNamespace(service_is_ready=lambda: True,
                                         call_async=lambda _: state.return_requests.append(True))
    state.balloon_reset_client = SimpleNamespace(service_is_ready=lambda: True,
                                                call_async=lambda _: state.reset_requests.append(True))
    state.command = lambda sample: state.commands.append(deepcopy(sample))
    state.publish_status = lambda now, sample=None: None
    state.aircraft_metadata = lambda: {}
    state.publish_path = lambda *args: None
    state.flown_pub = None
    def transition(phase, reason=''):
        state.phase, state.reason, state.dwell = phase, reason, None
        state.events.append(dict(phase=phase, reason=reason))
    state.transition = transition
    def landing(reason):
        state.landing_reasons.append(reason)
        transition('autopilot_landing', reason)
    state.begin_landing = landing
    state.plan_time = lambda now: source_method('plan_time')(state, now)
    state.check_gate = lambda now: source_method('check_gate')(state, now)
    return state


@pytest.mark.parametrize('age,valid', [(.3,True),(.300000001,False),(-1e-9,False)])
def test_return_requires_a_causal_position_including_exact_window(age,valid):
    state=flying_gate_state()
    state.clock=10.4
    state.own['stamp']=10.1 if age==.3 else state.clock-age
    state.autopilot_stop=lambda: state.commands.append('stop')
    source_method('begin_landing')(state,'user_abort')
    assert state.return_requested is valid
    assert state.return_requests == ([True] if valid else [])
    assert state.commands == ([] if valid else ['stop'])


@pytest.mark.parametrize('stamp, valid', [(30.3, True), (30.300000001, False)])
def test_gate_feedback_uses_exact_ros_gap_limit(stamp, valid):
    state = flying_gate_state()
    gate = state.plan['gate']
    center, normal = (np.asarray(gate[key]) for key in ('center_world', 'normal_world'))
    for t, dx in ((30., -.25), (stamp, .25)):
        state.own.update(stamp=t, position=(center+dx*normal).tolist(), velocity=normal.tolist())
        state.check_gate(t)
    assert state.landing_reasons == ([] if valid else ['checkpoint_feedback_gap'])
    assert state.checkpoint['outcome'] == ('passed' if valid else 'pending')


@pytest.mark.parametrize('offset,expected', [(0., 'passed'), (1., 'missed')])
def test_checkpoint_reports_measured_speed_and_elapsed_even_on_miss(offset, expected):
    state = flying_gate_state()
    gate = state.plan['gate']
    center = np.asarray(gate['center_world']) + offset*np.asarray(gate['right_world'])
    normal = np.asarray(gate['normal_world'])
    for t, distance, velocity in [(10., -.25, 10.), (10.1, .75, 12.)]:
        state.own.update(stamp=state.start+t, position=(center+distance*normal).tolist(),
                         velocity=(velocity*normal).tolist())
        state.check_gate(state.start+t+.08)
    assert state.checkpoint['outcome'] == expected
    assert state.checkpoint['elapsed_since_takeoff_s'] == pytest.approx(10.025)
    assert state.checkpoint['speed_m_s'] == pytest.approx(10.5)
    assert state.events[0]['checkpoint'] == state.checkpoint


@pytest.mark.parametrize('side,outcome', [(0.08,'passed'),(0.312,'missed')])
def test_ekf_plane_observation_takes_priority_after_direction_confirmed(side,outcome):
    state=flying_gate_state()
    gate=state.plan['gate']
    gate.update(width_m=1.2,body_radius_m=.3)
    center,normal,left=(np.asarray(gate[key]) for key in ('center_world','normal_world','right_world'))
    # 표본 시각은 양끝의 중간이 아니다. 동일 관측을 두 번 읽어도 한 번만 처리한다.
    for t,x,y,v in [(30.,-.5,0.,10.),(30.04,0.,side,9.),(30.04,0.,side,9.),(30.1,.5,0.,12.)]:
        state.own.update(stamp=t,position=(center+x*normal+y*left).tolist(),velocity=(v*normal).tolist())
        state.check_gate(t+.01)
        if x<=0:assert state.checkpoint['outcome']=='pending'
    assert state.checkpoint['outcome']==outcome
    assert state.checkpoint['stamp']==30.04
    assert state.checkpoint['speed_m_s']==pytest.approx(9.)
    assert state.checkpoint['fraction']==pytest.approx(.4)
    assert state.checkpoint['lateral_offset_m']==pytest.approx(side)
    np.testing.assert_allclose(state.checkpoint['intersection_world'],center+side*left)


def test_ekf_plane_dwell_cannot_establish_unique_crossing():
    state=flying_gate_state()
    center,normal=(np.asarray(state.plan['gate'][k]) for k in ('center_world','normal_world'))
    for i,x in enumerate((-.5,0.,0.,.5)):
        t=30.+.05*i
        state.own.update(stamp=t,position=(center+x*normal).tolist(),velocity=normal.tolist())
        state.check_gate(t)
        if state.landing_reasons:break
    assert not state.checkpoint.get('passed')
    assert state.landing_reasons==['checkpoint_crossing_unobserved_return_to_takeoff']


def native_progress_state():
    state = flying_gate_state()
    profile = json.loads((Path(__file__).parents[1]/'config/stl_pacer_tailsitter.json').read_text())
    state.reference_flight = profile['flight_parameters']
    arguments = inspect.signature(stl_mission.build_static_plan).parameters
    state.options = {key:value for key,value in state.reference_flight.items() if key in arguments}
    state.plan = stl_mission.build_static_plan(profile['home_world'], [30., 0., 10.], **state.options)
    state.plan['reference_clock_policy']='measured_EKF_path_progress'
    return state


@pytest.mark.parametrize('stage,mode,observed,delta,dt,expected', [
    ('multicopter',3,True,.2,.05,.05),
    ('multicopter',3,True,.2,.004,.004),
    ('multicopter',3,True,.2,0.,0.),
    ('multicopter',3,True,-.1,.05,0.),
    ('multicopter',3,False,.2,.05,.2),
    ('fixed_wing',4,True,.2,.05,.2),
    ('transition_to_mc',2,True,.2,.05,.2),
    ('transition_to_mc',3,True,.2,.05,.05),
])
def test_native_exit_clock_advances_only_with_observed_progress_and_time(stage,mode,observed,delta,dt,expected):
    state = native_progress_state()
    state.progress_time = state.plan['duration_s']-2.
    state.clock = state.start+state.progress_time
    state.transfer_start = state.start+state.plan['segments'][0]['duration_s']
    lead = state.reference_flight['path_lookahead_s']
    before = state.progress_time+lead
    state.reference_history.append((state.clock-dt,before))
    sample = stl_mission.sample_plan(state.plan,state.progress_time+delta)
    state.own.update(stamp=state.clock,position=sample['position'],velocity=sample['velocity'])
    state.checkpoint = {'outcome':'passed'}
    state.fw_observed = observed
    state.vtol_stage = stage
    state.controller.update(vtol_state=mode,pending_control_command=False)
    state.vtol_future = None
    state.vtol_stage_start = state.clock - 1.
    state.request_vtol_stage = lambda *args:None
    state.update_vtol = lambda *args:source_method('update_vtol')(state,*args)
    source_tick()(state)
    assert state.phase == 'spline_tracking' and not state.landing_reasons
    if mode == 3:
        assert state.vtol_stage == 'multicopter'
    assert state.commands[-1]['time_s']-before == pytest.approx(expected,abs=.002)


@pytest.mark.parametrize('cross_track_offset,lag', [(0., .1), (6., .1), (0., 1.)])
def test_native_progress_guard_excludes_guidance_lead_but_rejects_path_departure(cross_track_offset, lag):
    state = native_progress_state()
    lead = state.reference_flight['path_lookahead_s']
    times = np.linspace(state.plan['segments'][0]['duration_s']+1., state.plan['duration_s']-lead, 100)
    def command_distance(time):
        return np.linalg.norm(np.array(stl_mission.sample_plan(state.plan,time+lead)['position'])
                              -stl_mission.sample_plan(state.plan,time)['position'])
    time = max(times, key=command_distance)
    assert command_distance(time)>5.  # Even perfect tracking used to trip the guard.
    actual = stl_mission.sample_plan(state.plan,time)
    position = np.array(actual['position']);position[1]+=cross_track_offset
    state.clock = state.start+time
    state.own.update(stamp=state.clock,position=position,velocity=actual['velocity'])
    state.progress_time = time-lag
    state.reference_history.append((state.clock-.05,state.progress_time+lead))
    state.transfer_start = state.start+state.plan['segments'][0]['duration_s']
    state.checkpoint = {'outcome':'passed'}
    state.fw_observed = True
    state.controller['vtol_state'] = 4
    state.update_vtol = lambda *args:None  # Isolate path tracking from the transition service.
    state.reason = ''
    state.target_source = 'camera_monocular_size'
    state.lock_block_reason = lambda now: ''
    state.launch_block_reason = lambda now: 'valid_preview_required'
    packets = []
    state.status_pub = SimpleNamespace(get_subscription_count=lambda:1,
                                       publish=lambda msg: packets.append(json.loads(msg.data)))
    state.locked['stamp'] = state.start - .1
    publish = source_method('publish_status')
    publish.__globals__['String'] = SimpleNamespace
    state.publish_status = lambda *args: publish(state, *args)
    source_tick()(state)
    assert packets[-1]['target_stamp'] == state.locked['stamp'] != state.clock
    position = np.asarray(state.own['position'])
    assert packets[-1]['position_world'] == position.tolist()
    assert packets[-1]['arrival_error_m'] == pytest.approx(np.linalg.norm(position-state.plan['goal']))
    assert packets[-1]['target_surface_distance_m'] == pytest.approx(np.linalg.norm(position-state.locked['position']))
    trips = [e for e in state.events if e.get('action') == 'tracking_error_exceeded']
    if cross_track_offset or lag == 1.:
        assert state.phase=='autopilot_landing'
        assert state.landing_reasons==['tracking_error_exceeded']
        assert not state.commands
        assert 'path_cross_track_error_m' not in packets[-1]
        trip, = trips
        assert trip['stamp'] == state.clock and trip['own_stamp'] == state.own['stamp']
        assert trip['metric'] == 'path_window'
        assert trip['distance_m'] > trip['limit_m'] == 5.
        assert trip['advance_capped'] is (lag == 1.)
        assert trip['path_time_s'] == state.progress_time
    else:
        assert not trips
        assert state.phase=='spline_tracking' and not state.landing_reasons
        assert state.commands
        assert state.samples[-1]['path_cross_track_error_m']<.01
        assert state.samples[-1]['tracking_error_m']>5.  # Preserve distance to actual sent lead.
        for field in ('tracking_error_m', 'path_cross_track_error_m'):
            assert packets[-1][field] == state.samples[-1][field]
        state.publish_status(state.clock)
        assert 'path_cross_track_error_m' not in packets[-1] and 'tracking_error_m' not in packets[-1]


def recorded_flight_state(tmp_path):
    state = flying_gate_state()
    state.output = tmp_path
    state.target_source = 'camera_monocular_size'
    state.reason = ''
    state.saved_samples = 0
    state.backend_metadata = lambda: {}
    save, plan_time = source_method('save'), source_method('plan_time')
    state.save = lambda: save(state)
    state.plan_time = lambda now: plan_time(state, now)
    return state


@pytest.mark.parametrize('source', ['mavros_px4_ekf', 'ideal_gazebo_self_odometry', None])
def test_outbound_telemetry_records_controller_and_heartbeat_at_their_own_times(tmp_path, source):
    state = recorded_flight_state(tmp_path)
    if source is not None:
        state.controller['own_pose_source'] = source
    state.controller.update(connected=True, landed_state=2, mode='OFFBOARD', armed=True,
                            stamp=state.clock-.01, fcu_state_stamp=state.clock-.35,
                            vtol_requested_state=4, pending_control_command=True)
    source_tick()(state)
    state.save()
    row = json.loads((tmp_path/'telemetry.jsonl').read_text())
    assert row['controller_stamp'] == state.clock-.01
    assert row['fcu_state_stamp'] == state.clock-.35
    assert row['autopilot_mode'] == 'OFFBOARD' and row['armed'] is True
    assert row['autopilot_connected'] is True and row['landed_state'] == 2
    assert row['vtol_requested_state'] == 4
    assert row['pending_control_command'] is True
    assert row['own_pose_source'] == source


def test_reference_clock_matches_full_interpolation_with_rollover_and_duplicate_time():
    plan_time = source_method('plan_time')
    entries = deque([(i*.05, .1*(i//3)) for i in range(4111)], maxlen=4000)
    entries.extend([(206., 140.), (206., 141.), (207., 142.)])
    state = SimpleNamespace(start=0., reference_history=entries, plan={
        'segments':[{'duration_s':1.}], 'reference_clock_policy':'measured_EKF_path_progress'})
    stamps, values = zip(*entries)
    for stamp in (0., stamps[0], 8.41, 135.016, 205.013, 205.99, 206., 206.4, 207., 207.1):
        assert plan_time(state, stamp) == np.interp(stamp, stamps, values)
    state.reference_history = deque([(7., .125)])
    for stamp in (6.99, 7., 7.05):
        assert plan_time(state, stamp) == .125


@pytest.mark.parametrize('phase', ['takeoff', 'spline_tracking'])
def test_recorded_plan_clocks_reproduce_command_and_delayed_feedback_positions(tmp_path, phase):
    state = recorded_flight_state(tmp_path)
    state.phase = phase
    state.plan['reference_clock_policy'] = 'measured_EKF_path_progress'
    if phase == 'takeoff':
        # The initial command at launch is not in the progress history yet.
        state.clock = state.start+.05
        previous = state.start, 0.
        state.own.update(position=state.plan['home'], velocity=[0., 0., 0.])
    else:
        state.reference_flight = dict(progress_control=True, path_lookahead_s=.3)
        state.transfer_start = state.clock-1.2
        state.progress_time = state.clock-state.start-.1
        previous = state.clock-.05, state.progress_time+.3
        state.reference_history.append(previous)
        state.update_vtol = lambda *args: None
    state.own['stamp'] = state.clock-.031
    source_tick()(state)
    state.save()
    row = json.loads((tmp_path/'telemetry.jsonl').read_text())
    assert row['reference_time_s'] == state.commands[-1]['time_s']
    expected = np.interp(row['own_stamp'], [previous[0], row['stamp']],
                         [previous[1], row['reference_time_s']])
    assert row['trajectory_time_s'] == pytest.approx(expected)
    assert row['trajectory_time_s'] < row['reference_time_s']
    command = stl_mission.sample_plan(state.plan, row['reference_time_s'])
    feedback = stl_mission.sample_plan(state.plan, row['trajectory_time_s'])
    assert row['desired_position'] == command['position']
    assert row['desired_position_at_feedback_stamp'] == feedback['position']
    error = np.linalg.norm(np.subtract(row['position'], feedback['position']))
    assert row['tracking_error_m'] == pytest.approx(error)


def test_unsubscribed_status_keeps_feedback_current_without_building_a_packet():
    state = completed_landing_state()
    state.status_pub = SimpleNamespace(get_subscription_count=lambda:0)
    publish = source_method('publish_status')
    state.estimate = Mock(side_effect=AssertionError('unexpected UI refresh'))
    state.controller = None
    publish(state, state.clock)
    assert state.controller is state.controller_history[-1]
    publish(state, state.clock+.31)
    assert state.controller is None
    state.estimate.assert_not_called()


def test_path_rendering_skips_only_unsubscribed_outputs(monkeypatch):
    messages=[]
    plan_pub=SimpleNamespace(publish=messages.append, get_subscription_count=lambda:0)
    path_pub=SimpleNamespace(publish=messages.append, get_subscription_count=lambda:0)
    state=SimpleNamespace(plan={'samples':[{'position':[1., 2., 3.]}]},
                          plan_pub=plan_pub, path_pub=path_pub, now=lambda:1.)
    monkeypatch.setattr(stl_mission,'String',SimpleNamespace,raising=False)
    path=source_method('publish_path')
    state.publish_path=lambda *args:path(state,*args)
    publish=source_method('publish_plan')
    path.__globals__.update(
        RosPath=lambda:SimpleNamespace(header=SimpleNamespace(),poses=[]),
        PoseStamped=lambda:SimpleNamespace(pose=SimpleNamespace(
            orientation=SimpleNamespace(),position=SimpleNamespace())))
    state.get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:42))
    publish(state)
    assert not messages
    plan_pub.get_subscription_count=lambda:1
    publish(state)
    assert json.loads(messages.pop().data)==dict(state.plan,stamp=1.)
    assert not messages
    path_pub.get_subscription_count=lambda:1
    plan_pub.get_subscription_count=lambda:0
    publish(state)
    assert len(messages)==1 and messages[0].poses[0].pose.position.z==3.


def test_speed_assumption_checked_across_flushes_without_changing_the_plan(tmp_path):
    state = recorded_flight_state(tmp_path)
    state.flight_launched = True
    state.plan['dynamics_validation'] = {'post_gate_reserve': {'speed_m_s': 20.}}
    state.speed_observation = stl_mission.SpeedObservation(state.clock)
    def summary():
        state.save()
        return json.loads((tmp_path/'report.json').read_text())['braking_speed_check']
    assert summary()['exceeded'] is None
    for velocity, peak in (([12., 16., 9.], 20.), ([0., -23., 0.], 23.), ([0., 0., 0.], 23.)):
        state.clock += .05
        state.own.update(stamp=state.clock, velocity=velocity)
        state.speed_observation.observe(state.own_history, state.clock)
        check = summary()
        assert check['assumed_m_s']==20. and check['peak_horizontal_m_s']==peak
        assert check['exceeded'] is (peak>20.)
    assert state.plan['dynamics_validation']['post_gate_reserve']=={'speed_m_s':20.}
    warnings=[]
    state.get_logger=lambda:SimpleNamespace(warning=warnings.append)
    state.phase='aborted'
    state.save();state.save()
    assert len(warnings)==1 and '23.00' in warnings[0] and '20.00' in warnings[0]
    source_method('begin_new_recording')(state)
    state.phase='detecting'
    assert summary()['peak_horizontal_m_s'] is None


def test_speed_at_abort_is_observed_before_return_feedback(tmp_path):
    state=recorded_flight_state(tmp_path)
    state.flight_launched=True
    state.plan['dynamics_validation']={'post_gate_reserve': {'speed_m_s':20.}}
    state.speed_observation=stl_mission.SpeedObservation(state.clock-.1)
    state.own.update(velocity=[23.,0.,0.])
    state.check_gate=lambda now: state.begin_landing('checkpoint_missed_return_to_takeoff')
    tick=source_tick()
    tick(state)
    assert state.phase=='autopilot_landing' and not state.commands
    state.autopilot_landing_complete=lambda now:False
    state.autopilot_land_start=state.clock
    state.return_future=None
    state.clock+=.05
    state.own.update(stamp=state.clock,velocity=[18.,0.,0.])
    tick(state)
    state.save()
    report=json.loads((tmp_path/'report.json').read_text())
    check=report['braking_speed_check']
    assert check['exceeded'] is True and check['peak_horizontal_m_s']==23.
    assert check['peak_own_stamp']==state.autopilot_land_start
    rows=[json.loads(line) for line in (tmp_path/'telemetry.jsonl').read_text().splitlines()]
    assert [r['velocity'][0] for r in rows]==[23.,18.]
    assert all('desired_velocity' not in r for r in rows)


def test_speed_uses_fresh_intermediate_positions_and_marks_unobserved_intervals():
    observation=stl_mission.SpeedObservation(10.)
    def row(stamp,speed):
        return dict(stamp=stamp, velocity=[speed,0.,0.])
    history=[row(9.99,60.),row(10.01,18.),row(10.02,19.),row(10.03,17.),row(10.2,25.)]
    observation.observe(history,10.05)
    observation.observe(history,10.05)
    assert observation.summary(20.)['exceeded'] is False
    assert observation.summary(20.)['peak_horizontal_m_s']==19.
    observation.observe(history,10.45)
    assert observation.summary(20.)['exceeded'] is None
    observation.observe([row(10.46,21.)],10.5)
    check=observation.summary(20.)
    assert check['exceeded'] is True and check['coverage_gap']
    assert check['peak_own_stamp']==10.46


@pytest.mark.parametrize('reverse,split', [(False,False),(True,False),(True,True)])
def test_speed_peak_does_not_depend_on_fresh_packet_order(reverse,split):
    observation=stl_mission.SpeedObservation(10.)
    rows=[dict(stamp=10.02,velocity=[21.,0.,0.]),dict(stamp=10.05,velocity=[10.,0.,0.])]
    if reverse: rows.reverse()
    if split: observation.observe(rows[:1],10.05)
    observation.observe(rows,10.06)
    check=observation.summary(20.)
    assert check['peak_horizontal_m_s']==21. and check['peak_own_stamp']==10.02
    assert check['exceeded'] is True and not check['coverage_gap']
    observation.observe(rows,10.250000001)
    assert observation.summary(20.)['coverage_gap']


@pytest.mark.parametrize('delay', [0., 1e-9])
def test_speed_window_uses_ros_nanoseconds(delay):
    observation=stl_mission.SpeedObservation(10.)
    observation.observe([dict(stamp=10.4,velocity=[10.,0.,0.]),
                         dict(stamp=10.2,velocity=[21.,0.,0.])],10.4+delay)
    check=observation.summary(20.)
    if delay:
        assert check['peak_horizontal_m_s']==10. and check['coverage_gap']
    else:
        assert check['peak_horizontal_m_s']==21. and not check['coverage_gap']


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_speed_invalid_sample_cannot_hide_a_later_exceedance_or_pollute_report(bad):
    observation=stl_mission.SpeedObservation(10.)
    observation.observe([dict(stamp=10.01,velocity=[0.,bad,0.]),
                         dict(stamp=10.02,velocity=[18.,0.,0.])],10.03)
    check=observation.summary(20.)
    assert check['coverage_gap'] and check['exceeded'] is None
    assert check['peak_horizontal_m_s']==18.
    json.dumps(check,allow_nan=False)
    observation.observe([dict(stamp=10.04,velocity=[21.,0.,0.])],10.05)
    assert observation.summary(20.)['exceeded'] is True


@pytest.mark.parametrize('age_ns,speed,peak,gap', [
    (200_000_000, 21., 21., False),
    (200_000_001, 21., 10., False),
    (200_000_000, float('nan'), 10., True),
    (200_000_001, float('nan'), 10., False),
])
def test_receive_own_checks_speed_before_next_tick(age_ns,speed,peak,gap):
    # 10.010초 표본이 10.200초 집계 직후 도착하고 다음 집계 전에 만료된다.
    state=SimpleNamespace(own_history=deque([dict(stamp=10.18,velocity=[10.,0.,0.])]),
        speed_observation=stl_mission.SpeedObservation(10.), report_finalized=False,
        now=lambda:10.01+age_ns*1e-9)
    state.speed_observation.observe(state.own_history,10.2)
    msg=SimpleNamespace(header=SimpleNamespace(frame_id='world',stamp=SimpleNamespace(sec=10,nanosec=10_000_000)),
        child_frame_id='jol/observer_body',
        pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=1.,y=2.,z=3.),
            orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=1.))),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=speed,y=0.,z=33.))))
    receive=source_method('receive_own')
    receive(state,msg)
    assert len(state.own_history)==(2 if np.isfinite(speed) else 1)
    before=state.speed_observation.summary(20.)
    assert before['peak_horizontal_m_s']==peak and before['coverage_gap'] is gap
    assert before['exceeded'] is (None if gap else peak>20.)
    state.speed_observation.observe(state.own_history,10.25)
    assert state.speed_observation.summary(20.)==before
    state.report_finalized=True
    msg.header.stamp.nanosec=200_000_000
    msg.twist.twist.linear.x=50.
    receive(state,msg)
    assert state.speed_observation.summary(20.)==before


def test_long_arrived_hold_keeps_all_telemetry_without_repeated_stationary_path(tmp_path):
    state = recorded_flight_state(tmp_path)
    state.phase = 'arrived'
    state.clock = state.start + state.plan['duration_s'] + 5.
    state.own.update(position=state.plan['goal'], velocity=[0., 0., 0.])
    paths = []
    state.publish_path = lambda publisher, positions: paths.append(list(positions))
    tick = source_tick()
    pending_peak = 0
    stamps = []
    for _ in range(1200):
        state.clock += .05
        state.own['stamp'] = state.clock
        stamps.append(state.clock)
        tick(state)
        pending_peak = max(pending_peak, len(state.samples))
    state.save(); state.save()  # A repeated flush must not duplicate any row.
    rows = [json.loads(line) for line in (tmp_path/'telemetry.jsonl').read_text().splitlines()]
    assert [row['stamp'] for row in rows] == stamps
    assert all(row['phase'] == 'arrived' for row in rows)
    assert json.loads((tmp_path/'report.json').read_text())['samples'] == 1200
    assert state.saved_samples == 1200 and state.samples == [] and pending_peak <= 41
    assert len(state.commands) == 1200 and state.phase == 'arrived' and not state.landing_reasons
    assert paths == [[state.plan['goal']]]


def test_visual_path_is_bounded_without_discarding_moving_telemetry(tmp_path):
    state = recorded_flight_state(tmp_path)
    paths = []
    state.publish_path = lambda publisher, positions: paths.append(len(positions))
    record = source_method('record_sample')
    for i in range(10000):
        record(state, dict(stamp=i*.05, position=[i*.02, 0., 0.], phase='spline_tracking'))
        if i % 40 == 0:state.save()
    state.save()
    assert paths[0] == 1 and max(paths) <= 2000 and len(state.flown) == 2000
    assert state.flown[-1] == [9999*.02, 0., 0.]
    rows = [json.loads(line) for line in (tmp_path/'telemetry.jsonl').read_text().splitlines()]
    assert len(rows) == state.saved_samples == 10000
    assert [row['stamp'] for row in rows] == [i*.05 for i in range(10000)]
    assert json.loads((tmp_path/'report.json').read_text())['samples'] == 10000


@pytest.mark.parametrize('name', ['events.json','report.json'])
def test_snapshot_publish_failure_preserves_last_readable_json(tmp_path, monkeypatch, name):
    state = recorded_flight_state(tmp_path)
    state.save()
    old = (tmp_path/name).read_bytes()
    files = set(tmp_path.iterdir())
    state.events.append(dict(phase='takeoff',stamp=1.))
    state.samples = [dict(stamp=1.)]
    replace = Path.replace
    def interrupt(path, destination):
        if destination.name == name:
            assert json.loads(path.read_text())
            raise OSError('test interrupted publish')
        return replace(path, destination)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'replace', interrupt)
        with pytest.raises(OSError, match='interrupted publish'):
            state.save()
    assert (tmp_path/name).read_bytes() == old and set(tmp_path.iterdir()) == files
    state.save()
    assert json.loads((tmp_path/'report.json').read_text())['samples'] == 1
    assert json.loads((tmp_path/'telemetry.jsonl').read_text()) == dict(stamp=1.)


def test_serialization_error_cannot_duplicate_the_start_of_a_pending_batch(tmp_path):
    state = recorded_flight_state(tmp_path)
    state.samples = [dict(stamp=1.)]
    state.save()
    state.samples = [dict(stamp=2.),dict(stamp=object())]
    with pytest.raises(TypeError):
        state.save()
    assert len(state.samples) == 2 and state.saved_samples == 1
    state.samples[-1]['stamp'] = 3.
    state.save()
    rows = (tmp_path/'telemetry.jsonl').read_text().splitlines()
    assert [json.loads(row)['stamp'] for row in rows] == [1., 2., 3.]
    assert json.loads((tmp_path/'report.json').read_text())['samples'] == len(rows)


def test_postflight_reset_cannot_rewrite_the_archived_flight_events(tmp_path):
    state = recorded_flight_state(tmp_path)
    state.flight_launched = True
    state.transition('aborted','test_landed')
    state.save()
    state.transition('detecting','operator_reset')
    state.save()
    source_method('begin_new_recording')(state)
    archive = next((tmp_path/'flights').iterdir())
    assert json.loads((archive/'report.json').read_text())['phase'] == 'aborted'
    assert json.loads((archive/'events.json').read_text()) == [
        dict(phase='aborted',reason='test_landed')]


def test_failed_telemetry_flush_retains_pending_rows(tmp_path, monkeypatch):
    state = recorded_flight_state(tmp_path)
    state.samples = [dict(stamp=1., position=[0., 0., 0.])]
    original = deepcopy(state.samples)
    path_open = Path.open
    def fail_telemetry(path, *args, **kwargs):
        if path.name == 'telemetry.jsonl':raise OSError('test write failure')
        return path_open(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, 'open', fail_telemetry)
        with pytest.raises(OSError, match='test write failure'):state.save()
    assert state.samples == original and state.saved_samples == 0
    state.save()
    assert state.samples == [] and state.saved_samples == 1
    assert json.loads((tmp_path/'telemetry.jsonl').read_text()) == original[0]


def test_new_flight_preserves_previous_rows_and_restarts_sample_count(tmp_path):
    state = recorded_flight_state(tmp_path)
    state.flight_launched = True
    state.record_sample(dict(stamp=1., position=[0., 0., 0.]))
    state.save()
    state.record_sample(dict(stamp=2., position=[1., 0., 0.]))
    source_method('begin_new_recording')(state)
    archive = next((tmp_path/'flights').iterdir())
    assert [json.loads(line)['stamp'] for line in (archive/'telemetry.jsonl').read_text().splitlines()] == [1., 2.]
    assert json.loads((archive/'report.json').read_text())['samples'] == 2
    assert state.saved_samples == 0 and state.samples == [] and not state.flown
    assert not state.flight_launched
    state.record_sample(dict(stamp=3., position=[2., 0., 0.]))
    state.save()
    assert json.loads((tmp_path/'telemetry.jsonl').read_text())['stamp'] == 3.
    assert json.loads((tmp_path/'report.json').read_text())['samples'] == 1


def test_fresh_ground_estimate_keeps_actual_spline_and_locked_gate():
    state = flying_gate_state()
    original = deepcopy(state.plan)
    expected = stl_mission.sample_plan(state.plan, state.clock-state.start)
    source_tick()(state)
    assert state.phase == 'spline_tracking'
    assert state.plan == original
    assert state.checkpoint['outcome'] == 'pending'
    assert not state.reset_requests
    np.testing.assert_allclose(state.commands[-1]['position'], expected['position'])


def test_coarse_depth_noise_preserves_approved_spline_and_original_covariance():
    state=flying_gate_state();state.coarse_range_experiment=True
    state.target_source='camera_monocular_size';state.locked=coarse_observation()
    state.estimates=deque([coarse_observation(state.clock,radial=1.87)])
    for name in ('estimate','coordinate_matches'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    original_plan,original_lock,original_latest=deepcopy((state.plan,state.locked,state.estimates[-1]))
    expected=stl_mission.sample_plan(state.plan,state.clock-state.start)
    source_tick()(state)
    assert state.phase=='spline_tracking' and not state.landing_reasons
    assert state.sensor_unavailable_since is None and state.coordinate_mode=='live'
    assert (state.plan,state.locked,state.estimates[-1])==(original_plan,original_lock,original_latest)
    np.testing.assert_allclose(state.commands[-1]['position'],expected['position'])


@pytest.mark.parametrize('checkpoint', ['pending', 'passed'])
def test_goal_proximity_requires_observed_gate_pass(checkpoint):
    state = flying_gate_state()
    state.clock = state.start + state.plan['duration_s'] + .1
    state.own.update(stamp=state.clock, position=list(state.plan['goal']), velocity=[0., 0., 0.])
    state.checkpoint = dict(outcome=checkpoint)
    tick_at(state, state.clock)
    assert state.phase == 'spline_tracking'
    for _ in range(12):
        tick_at(state, state.clock + .1)
        if state.phase != 'spline_tracking':
            break
    if checkpoint == 'passed':
        assert state.phase == 'arrived'
    else:
        assert state.phase == 'autopilot_landing'
        assert state.landing_reasons == ['checkpoint_crossing_unobserved_return_to_takeoff']
    assert not state.reset_requests


def test_exit_dwell_exact_ros_second_is_not_more_than_one_second():
    state = flying_gate_state()
    state.start = 63.1 - state.plan['duration_s'] - .1
    state.own.update(position=list(state.plan['goal']), velocity=[0., 0., 0.])
    state.checkpoint = dict(outcome='passed')
    for step in range(11):
        tick_at(state, (631+step)*100_000_000*1e-9)
    assert state.phase == 'spline_tracking'
    tick_at(state, 64.15)
    assert state.phase == 'arrived'


@pytest.mark.parametrize('fault', ['delayed','gap','reversed','pending','unknown','motion'])
def test_exit_dwell_requires_one_second_of_consecutive_measurements(fault):
    state = flying_gate_state()
    state.reference_flight = dict(progress_control=False)
    state.fw_observed = True
    state.vtol_stage = 'multicopter'
    state.vtol_future = None
    state.controller.update(vtol_state=3, pending_control_command=False)
    state.controller_history = deque([state.controller])
    state.ready = lambda now: source_method('ready')(state,now)
    state.update_vtol = lambda *args: source_method('update_vtol')(state,*args)
    origin = state.start + state.plan['duration_s'] + .1
    state.plan['exit_motion_reserve_s'] = 1.
    state.own.update(position=list(state.plan['goal']), velocity=[0., 0., 0.])
    state.checkpoint = dict(outcome='passed')
    for step in range(22):
        if fault=='gap' and 5<=step<13:
            continue
        state.clock = origin + .05*step
        state.controller['stamp'] = state.clock
        if fault in ('pending','unknown'):
            state.controller['pending_control_command'] = (True if fault=='pending' else None) if step==12 else False
        state.own['stamp'] = state.clock
        if fault=='delayed':
            state.own['stamp'] = min(state.clock,origin+.90)
        if fault=='reversed' and step==12:
            state.own['stamp'] -= .08
        if fault=='motion':
            # 거리와 속력은 각각 통과하지만 한 표본에서 1초 이동 여유가 없다.
            # 고도 10m에서 정확히 표현되는 0.125m로 경계값을 만든다.
            state.own['position'] = (np.asarray(state.plan['goal']) + [0.,0.,.125]).tolist()
            state.own['velocity'] = [0.,-.125 if step==12 else -.10,0.]
        source_tick()(state)
    assert state.phase == 'spline_tracking' and not state.landing_reasons
    for step in range(22,46):
        state.controller['stamp'] = origin + .05*step
        tick_at(state, origin + .05*step)
        if state.phase=='arrived':
            break
    assert state.phase == 'arrived'
    assert not state.return_requests


def test_arrived_holds_five_metres_beyond_gate_without_automatic_rtl():
    state = flying_gate_state()
    state.phase = 'arrived'
    state.checkpoint = dict(outcome='passed')
    state.clock = state.start + state.plan['duration_s'] + .1
    state.own.update(stamp=state.clock, position=list(state.plan['goal']), velocity=[0., 0., 0.])
    # A prior camera field must not replace the planned post-gate hold point.
    state.vision_last_target = np.array(state.locked['position'])
    tick_at(state, state.clock)
    tick_at(state, state.clock + 5.1)
    assert state.phase == 'arrived'
    assert not state.return_requests
    assert np.linalg.norm(np.array(state.plan['goal'])-state.locked['position']) == pytest.approx(5.)
    for command in state.commands:
        np.testing.assert_allclose(command['position'], state.plan['goal'])
        np.testing.assert_allclose(command['velocity'], [0., 0., 0.])


def profile_gate_plan(**overrides):
    profile = json.loads((Path(__file__).parents[1]/'config/stl_pacer_quad.json').read_text())
    arguments = inspect.signature(stl_mission.build_static_plan).parameters
    options = {key: value for key, value in profile['flight_parameters'].items() if key in arguments}
    options.update(overrides)
    return profile, stl_mission.build_static_plan(profile['home_world'], [0., -40., 10.], **options)


def test_faster_racing_profile_preserves_vertical_takeoff_c2_and_motion_limits():
    profile, plan = profile_gate_plan()
    join = plan['segments'][0]['duration_s']
    left, right = [stl_mission.sample_plan(plan, join+offset) for offset in (-1e-6, 1e-6)]
    for field, tolerance in [('position', 2e-6), ('velocity', 1e-8), ('acceleration', 1e-5)]:
        np.testing.assert_allclose(left[field], right[field], atol=tolerance, rtol=0.)
    endpoint = stl_mission.sample_plan(plan, join)
    np.testing.assert_allclose(endpoint['position'], np.array(profile['home_world'])+[0., 0., 3.])
    assert endpoint['velocity'][2] > .5  # The curve starts without stopping in air.
    for sample in (stl_mission.sample_plan(plan, time) for time in np.linspace(0., join, 25)):
        np.testing.assert_allclose(sample['position'][:2], profile['home_world'][:2], atol=1e-10)
    assert plan['motion_validation']['passed']
    bounds = plan['motion_validation']['continuous_upper_bounds']
    for field, limit in plan['limits'].items():
        assert bounds[field] <= limit
    # The declared motor table only bounds this nominal force map, not hardware or tracking.
    accelerations = np.array([sample['acceleration'] for sample in plan['samples']])
    specific_force = accelerations+[0., 0., 9.80665]
    assert specific_force[:, 2].min() > 0.
    available_thrust = 4*max(row[1] for row in profile['motor']['rpm_thrust_torque_samples']
                            if row[0] <= profile['motor']['max_rpm'])
    assert profile['mass_kg']*np.linalg.norm(specific_force, axis=1).max() < available_thrust


def test_faster_racing_timing_requests_more_tilt_without_forcing_the_firmware_limit():
    profile, faster = profile_gate_plan()
    _, previous = profile_gate_plan(max_speed=4., max_acceleration=2., max_jerk=6.,
                                   takeoff_min_duration=6., takeoff_join_speed=.15)
    assert faster['duration_s'] < .65*previous['duration_s']
    np.testing.assert_allclose(faster['segments'][1]['control_points'],
                               previous['segments'][1]['control_points'])
    tilts = []
    for plan in (previous, faster):
        acceleration = np.array([sample['acceleration'] for sample in plan['samples']])
        tilts.append(float(np.degrees(np.arctan2(np.linalg.norm(acceleration[:, :2], axis=1),
                                               9.80665+acceleration[:, 2])).max()))
    assert tilts[1] > 2*tilts[0]
    tilt_limit = profile['px4_parameters']['MPC_TILTMAX_AIR']
    assert tilts[1] < tilt_limit <= 89.  # PX4 v1.17 numerical ceiling, not a commanded attitude.
    assert tilt_limit > 25.  # Remove the former profile cap, not takeoff/landing constraints.
    assert faster['motion_validation']['continuous_upper_bounds']['speed_m_s'] < profile['px4_parameters']['MPC_XY_VEL_MAX']
