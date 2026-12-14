"""A final static-point occlusion may not hide stale control or target changes."""
import ast
import inspect
import json
from collections import deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import numpy as np

from balloon_locator import stl_mission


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


def source_method(name):
    """Execute the actual nested method without starting ROS, PX4 or Gazebo."""
    tree = ast.parse(Path(stl_mission.__file__).read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    cls = next(n for n in main.body if isinstance(n, ast.ClassDef) and n.name == 'Mission')
    tick = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(vars(stl_mission))
    namespace['Trigger'] = SimpleNamespace(Request=lambda: object(),Response=lambda: SimpleNamespace())
    exec(compile(ast.Module(body=[tick], type_ignores=[]), stl_mission.__file__, 'exec'), namespace)
    return namespace[name]


def source_tick():
    return source_method('tick')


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
    state.backend_metadata=lambda:{};state.publish_path=lambda *args:None
    state.stop_client=SimpleNamespace(service_is_ready=lambda:True,
        call_async=lambda request:state.stop_requests.append(request))
    def transition(phase,reason=''):
        state.phase=phase;state.reason=reason
        state.events.append(dict(phase=phase,reason=reason))
    state.transition=transition
    for name in ('active','ready','autopilot_landing_complete','autopilot_stop','begin_emergency_landing'):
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


def test_terminal_status_refreshes_controller_before_reporting_landed_feedback(monkeypatch):
    state=completed_landing_state();latest=state.controller_history[-1]
    state.controller=dict(latest,armed=True,landed_state=2,return_stage='landing')
    state.locked=state.plan=None;state.options['standoff']=0.
    state.target_source='camera_monocular_size'
    state.lock_block_reason=lambda now:'no_valid_sensor_coordinate'
    state.can_launch=lambda now:False
    state.launch_block_reason=lambda now:'lock_required_with_fresh_coordinate'
    state.aircraft_metadata=lambda:{}
    packets=[];state.status_pub=SimpleNamespace(publish=lambda msg:packets.append(json.loads(msg.data)))
    monkeypatch.setattr(stl_mission,'String',lambda **kwargs:SimpleNamespace(**kwargs),raising=False)
    for name in ('publish_status','backend_metadata'):
        method=source_method(name)
        setattr(state,name,lambda *args,method=method:method(state,*args))
    source_tick()(state)
    assert state.controller is latest
    assert packets[-1]['phase']=='aborted' and packets[-1]['controller_ready'] is False
    assert packets[-1]['armed'] is False and packets[-1]['landed_state']==1
    assert packets[-1]['return_stage']=='complete' and not state.stop_requests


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
