"""Exercise the real adapter methods without connecting ROS or a flight controller."""
import ast
from collections import deque
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from jol_perception import mavros_adapter


def command(position=(1., 2., -3.), velocity=(.3, .4, -.5), acceleration=(.01, .02, -.03)):
    xyz = lambda value:NS(x=value[0], y=value[1], z=value[2])
    return NS(header=NS(frame_id='jol/flight_ned', stamp=NS(sec=50, nanosec=0)), points=[NS(
        transforms=[NS(translation=xyz(position))], velocities=[NS(linear=xyz(velocity))],
        accelerations=[NS(linear=xyz(acceleration))])])


@pytest.fixture(scope='module')
def adapter_code():
    tree = ast.parse(Path(mavros_adapter.__file__).read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
    cls = next(node for node in main.body if isinstance(node, ast.ClassDef)); cls.bases = []
    return compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                   mavros_adapter.__file__, 'exec')


@pytest.fixture
def adapter(adapter_code):
    namespace = dict(vars(mavros_adapter))
    namespace['Rotation'] = Rotation
    namespace['SetMode'] = namespace['CommandBool'] = NS(Request=lambda:NS())
    namespace['ExtendedState'] = NS(LANDED_STATE_ON_GROUND=1)
    namespace['CommandVtolTransition']=NS(Request=lambda:NS())
    class PositionTarget(NS):
        IGNORE_PX=1;IGNORE_PY=2;IGNORE_PZ=4
        IGNORE_VX=8;IGNORE_VY=16;IGNORE_VZ=32
        IGNORE_AFX=64;IGNORE_AFY=128;IGNORE_AFZ=256
        IGNORE_YAW=1024;IGNORE_YAW_RATE=2048;FRAME_LOCAL_NED=1
        def __init__(self):super().__init__(header=NS(),position=NS(),velocity=NS(),acceleration_or_force=NS())
    namespace['PositionTarget']=PositionTarget
    exec(adapter_code, namespace)
    obj = namespace['Adapter'].__new__(namespace['Adapter'])
    obj.now = lambda:50.
    obj.pose = dict(stamp=49.99, position=np.zeros(3), rotation=Rotation.identity())
    obj.velocity = dict(stamp=49.99, velocity=np.zeros(3))
    obj.pending_odometry = {}
    obj.last_input_stamp = -np.inf
    obj.fcu = dict(connected=True, armed=False, mode='POSCTL', system_status=3, received=49.9)
    obj.extended = dict(landed=True, landed_state=1, received=49.9)
    obj.reference = dict(origin_world=[-5., -6., .1], initial_local_enu=[0., 0., 0.], north_yaw_world_rad=np.pi/2)
    obj.reference_samples = deque(maxlen=100)
    obj.ground_reference_revision=0;obj.ground_reference_pose_stamp=None;obj.ground_reference_source=None
    obj.home = np.array([-5., -6., .1]); obj.home_yaw = 0.
    obj.horizontal=65.;obj.height=20.
    obj.aircraft_type='iris_proxy';obj.profile={};obj.flight={}
    obj.vtol_pending=None;obj.vtol_requested_state=None;obj.vtol_requested_at=None
    obj.route_goal=None;obj.route_yaw=0.;obj.airspeed=None
    obj.launch_home=None;obj.return_stage=None;obj.return_requested=None;obj.return_plan=None
    obj.return_start=obj.return_stage_start=obj.return_dwell=None;obj.return_hold=None
    obj.return_entry_z=None
    obj.return_setpoint=None
    obj.return_home_reached=False;obj.return_landed_at_home=None;obj.route_obstacles=[];obj.route_clearance=.75
    obj.vtol_client=NS(service_is_ready=lambda:True)
    obj.phase = 'standby'; obj.reason = ''; obj.command = None; obj.clock_fault = False
    obj.stream_start = 48.; obj.last_now = 49.98; obj.start_time = obj.armed_time = None
    obj.last_setpoint_sent=49.98
    obj.arm_pending = obj.mode_pending = None; obj.mode_ack = obj.arm_requested = False
    obj.last_disarm_state = None
    obj.last_home_land_state = None
    obj.stop_requested = None; obj.last_control_ack = -1.
    obj.mode_client = obj.arm_client = NS(service_is_ready=lambda:True)
    obj.mode_calls = []; obj.arm_calls = []
    obj.request_mode = lambda mode:obj.mode_calls.append(mode) or True
    obj.request_arm = lambda armed:obj.arm_calls.append(armed) or True
    obj.publish_setpoint = lambda now:None; obj.publish_feedback = lambda now:None
    obj.get_clock=lambda:NS(now=lambda:NS(to_msg=lambda:NS(sec=50,nanosec=0)))
    obj.setpoints=[];obj.setpoint_pub=NS(publish=obj.setpoints.append)
    return obj


def reference_adapter(adapter, aircraft_type='tailsitter20cm_reference'):
    adapter.aircraft_type=aircraft_type
    adapter.profile=mavros_adapter.aircraft_profile('tailsitter20cm_reference',
        Path(__file__).resolve().parent/'fixtures/tailsitter_20cm_reference.json')
    if aircraft_type=='stl_pacer_quad':adapter.profile['native_vtol']=True
    adapter.flight=adapter.profile['flight_parameters']
    adapter.phase='tracking';adapter.fcu.update(armed=True,mode='OFFBOARD')
    adapter.extended.update(landed=False,landed_state=2,vtol_state=3)
    adapter.command=dict(stamp=50.);adapter.armed_time=49.9
    adapter.vtol_calls=[];adapter.vtol_reply=Future()
    def call(request):
        adapter.vtol_calls.append(request.state)
        return adapter.vtol_reply
    adapter.vtol_client=NS(service_is_ready=lambda:True,call_async=call)
    return adapter


def advance_reference(adapter,now,state):
    adapter.now=lambda:now
    adapter.pose['stamp']=adapter.velocity['stamp']=now-.01
    adapter.fcu['received']=now-.01
    adapter.extended.update(vtol_state=state,received=now-.01)
    adapter.command=dict(stamp=now)


def test_reference_profile_is_explicit_and_enables_distinct_command_bounds():
    with pytest.raises(ValueError,match='reference_physics_profile_required'):
        mavros_adapter.aircraft_profile('tailsitter20cm_reference')
    profile=mavros_adapter.aircraft_profile('tailsitter20cm_reference',
        Path(__file__).resolve().parent/'fixtures/tailsitter_20cm_reference.json')
    assert profile['data_status']=='reference_scaled_not_measured'
    msg=command(velocity=(8.,0.,0.),acceleration=(3.5,0.,0.))
    with pytest.raises(ValueError,match='flight_envelope'):
        mavros_adapter.read_command(msg,50.,[-5.,-6.,.1],65.,20.)
    packet=mavros_adapter.read_command(msg,50.,[-5.,-6.,.1],65.,20.,9.,4.)
    np.testing.assert_allclose(packet['velocity'],[0.,8.,0.])


@pytest.mark.parametrize('key,value', [
    ('heading_turn_min_height_m',0.),('heading_turn_min_height_m',3.1),
    ('heading_max_rate_deg_s',0.),('heading_max_rate_deg_s',90.1),
    ('heading_max_rate_deg_s',float('nan')),('heading_max_rate_deg_s',True)])
def test_reference_heading_limits_reject_invalid_configuration(tmp_path, key, value):
    import json
    profile=json.loads((Path(__file__).resolve().parent/'fixtures/tailsitter_20cm_reference.json').read_text())
    profile['flight_parameters'][key]=value
    path=tmp_path/'profile.json';path.write_text(json.dumps(profile))
    with pytest.raises(ValueError,match='invalid_reference_flight_parameter_'+key):
        mavros_adapter.aircraft_profile('tailsitter20cm_reference',path)


@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
def test_vtol_command_ack_does_not_claim_observed_fixed_wing_state(adapter, aircraft_type):
    reference_adapter(adapter, aircraft_type)
    reply=adapter.transition_service(4,NS())
    assert reply.success and adapter.vtol_calls==[4]
    adapter.vtol_reply.set_result(NS(success=True,result=0))
    adapter.tick()
    assert adapter.vtol_state(50.)==3 and adapter.vtol_requested_state==4
    advance_reference(adapter,50.2,1);adapter.tick()
    assert adapter.vtol_requested_state==4
    advance_reference(adapter,50.4,4);adapter.tick()
    assert adapter.vtol_state(50.4)==4 and adapter.vtol_requested_state is None


@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
def test_reference_stop_requests_mc_and_waits_for_observed_mc_before_auto_land(adapter, aircraft_type):
    reference_adapter(adapter, aircraft_type);adapter.extended['vtol_state']=4
    adapter.begin_land('user_stop')
    assert adapter.vtol_calls==[3] and adapter.mode_calls==[]
    adapter.vtol_reply.set_result(NS(success=True,result=0))
    advance_reference(adapter,50.2,2);adapter.tick()
    assert adapter.mode_calls==[]
    advance_reference(adapter,50.4,3);adapter.tick()
    assert adapter.mode_calls==['AUTO.LAND'] and adapter.vtol_requested_state is None


@pytest.mark.parametrize('invalid', ['missing', 'old', 'future', 'offline', 'clock', 'no_origin'])
def test_landing_report_cannot_turn_missing_evidence_into_home_or_away(adapter, invalid):
    adapter.phase = adapter.return_stage = 'landing'
    adapter.return_home_reached = True
    adapter.launch_home = np.zeros(3)
    if invalid == 'missing':
        adapter.pose = None
    elif invalid == 'old':
        adapter.pose['stamp'] -= 1.
    elif invalid == 'future':
        adapter.pose['stamp'] += 1.
    elif invalid == 'offline':
        adapter.fcu['connected'] = False
    elif invalid == 'clock':
        adapter.clock_fault = True
    elif invalid == 'no_origin':
        adapter.launch_home = None
    adapter.tick()
    assert adapter.phase == 'standby'
    assert adapter.return_stage == 'landing_position_unknown'
    assert adapter.return_landed_at_home is None
    assert not adapter.mode_calls and not adapter.arm_calls
    # A later valid pose cannot reconstruct the position at disarm.
    adapter.pose = dict(stamp=49.99, position=np.zeros(3), rotation=Rotation.identity())
    adapter.fcu['connected'] = True
    adapter.tick()
    assert adapter.return_landed_at_home is None


@pytest.mark.parametrize('distance,expected', [(0., True), (123.87, False), (None, None)])
def test_emergency_landing_records_disarm_location_without_rewriting_return_failure(adapter, distance, expected):
    adapter.phase = 'landing'
    adapter.return_stage = 'failed_emergency_landing'
    adapter.launch_home = np.zeros(3)
    if distance is None:
        adapter.pose['stamp'] -= 1.
    else:
        adapter.pose['position'][0] = distance
    adapter.tick()
    assert adapter.phase == 'standby'
    assert adapter.return_stage == 'failed_emergency_landing'
    assert adapter.return_home_reached is False
    assert adapter.return_landed_at_home is expected
    adapter.pose.update(stamp=49.99, position=np.zeros(3))
    adapter.tick()
    assert adapter.return_landed_at_home is expected
    assert not adapter.mode_calls and not adapter.arm_calls


def test_return_records_actual_launch_and_lands_only_after_measured_home_arrival(adapter):
    adapter.pose['position']=np.array([.15,-.10,.02])
    assert adapter.start(None,NS()).success
    np.testing.assert_allclose(adapter.launch_home,[.15,-.10,.02])
    adapter.pose['position']=np.array([20.,5.,5.])
    reference_adapter(adapter)
    response=adapter.return_home(None,NS())
    assert response.success and adapter.phase=='returning'
    assert adapter.return_home(None,NS()).success  # A mission can attach to the watchdog's same return.
    adapter.tick()
    assert adapter.return_stage=='braking' and adapter.mode_calls==['OFFBOARD']
    advance_reference(adapter,50.1,3);adapter.tick()
    advance_reference(adapter,50.7,3);adapter.tick()
    assert adapter.return_stage=='returning' and adapter.return_plan['motion_validation']['passed']
    np.testing.assert_allclose(adapter.return_requested,[.15,-.10,5.])
    assert 'AUTO.LAND' not in adapter.mode_calls
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.publish_setpoint(51.)
    assert adapter.setpoints[-1].position.x>adapter.launch_home[0]
    sent=adapter.setpoints[-1]
    np.testing.assert_allclose(adapter.return_setpoint['position'],
        np.array(adapter.reference['origin_world'])+[sent.position.x,sent.position.y,sent.position.z])
    np.testing.assert_allclose(adapter.return_setpoint['velocity'],[sent.velocity.x,sent.velocity.y,sent.velocity.z])
    assert adapter.return_setpoint['stamp']==51.
    assert adapter.return_setpoint['type_mask']==sent.type_mask
    adapter.pose['position']=adapter.return_requested.copy()
    advance_reference(adapter,51.,3);adapter.tick()
    assert 'AUTO.LAND' not in adapter.mode_calls
    advance_reference(adapter,52.1,3);adapter.tick()
    assert adapter.return_home_reached and adapter.return_stage=='landing'
    assert adapter.phase=='landing' and adapter.mode_calls[-1]=='AUTO.LAND'
    adapter.extended.update(landed=True,landed_state=1);adapter.fcu['armed']=False
    advance_reference(adapter,53.,3);adapter.tick()
    assert adapter.return_stage=='complete' and adapter.return_landed_at_home is True


def test_return_landing_requires_tight_home_alignment_and_low_actual_speed(adapter):
    reference_adapter(adapter);adapter.launch_home=np.zeros(3)
    adapter.phase='returning';adapter.return_stage='returning';adapter.return_start=49.
    adapter.return_stage_start=49.;adapter.return_requested=np.array([0.,0.,5.])
    adapter.pose['position']=np.array([.2,0.,5.]);adapter.velocity['velocity']=np.zeros(3)
    adapter.tick()
    assert adapter.return_dwell is None and adapter.mode_calls==[]
    adapter.pose['position']=np.array([.08,0.,5.]);adapter.velocity['velocity']=np.array([.13,0.,0.])
    advance_reference(adapter,50.5,3);adapter.tick()
    assert adapter.return_dwell is None and adapter.mode_calls==[]
    adapter.velocity['velocity']=np.array([.11,0.,0.])
    advance_reference(adapter,51.,3);adapter.tick()
    assert adapter.return_dwell==51. and adapter.mode_calls==[]
    advance_reference(adapter,52.1,3);adapter.tick()
    assert adapter.return_home_reached and adapter.mode_calls[-1]=='AUTO.LAND'
    # Final landed accuracy is assessed again; hover alignment cannot hide ground drift.
    adapter.pose['position']=np.array([.36,0.,0.])
    adapter.extended.update(landed=True,landed_state=1);adapter.fcu['armed']=False
    advance_reference(adapter,53.,3);adapter.tick()
    assert adapter.return_landed_at_home is False and adapter.return_stage=='landed_away_from_takeoff'


@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
def test_reference_return_waits_for_mc_then_brakes_before_translating(adapter, aircraft_type):
    reference_adapter(adapter, aircraft_type);adapter.launch_home=np.zeros(3)
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.extended['vtol_state']=4;adapter.pose['position']=np.array([30.,10.,8.])
    adapter.velocity['velocity']=np.array([8.,0.,0.])
    assert adapter.return_home(None,NS()).success
    assert adapter.vtol_calls==[3] and adapter.mode_calls==[]
    adapter.tick();assert adapter.return_stage=='transition_mc'
    adapter.vtol_reply.set_result(NS(success=True,result=0))
    advance_reference(adapter,50.2,2);adapter.tick()
    assert adapter.return_stage=='transition_mc'
    assert adapter.setpoints[-1].type_mask==(2335 if aircraft_type=='stl_pacer_quad' else 2552)
    advance_reference(adapter,50.4,3);adapter.tick()
    assert adapter.return_stage=='braking' and adapter.return_plan is None
    assert adapter.setpoints[-1].type_mask==2048
    advance_reference(adapter,51.,3);adapter.tick()
    assert adapter.return_stage=='braking' and adapter.mode_calls==[]


@pytest.mark.parametrize('restore,expected', [(True, 8.), (False, 10.)])
def test_sitl_recovery_returns_to_entry_height_only_after_braking(adapter, restore, expected):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.flight['restore_pretransition_height'] = restore
    adapter.launch_home = np.zeros(3)
    adapter.extended['vtol_state'] = 4
    adapter.pose['position'] = np.array([30., 10., 8.])
    assert adapter.return_home(None, NS()).success
    adapter.vtol_reply.set_result(NS(success=True, result=0))
    advance_reference(adapter, 50.2, 2)
    adapter.tick()
    adapter.pose['position'] = np.array([40., 10., 10.])
    advance_reference(adapter, 50.4, 3)
    adapter.tick()
    assert adapter.return_stage == 'braking' and adapter.return_hold[2] == 10.
    for stamp in (50.5, 51.1):
        advance_reference(adapter, stamp, 3)
        adapter.tick()
    assert adapter.return_stage == 'returning'
    assert adapter.return_plan['motion_validation']['passed']
    assert adapter.return_requested[2] == pytest.approx(expected)
    if restore:
        lower, home = adapter.return_plan['segments']
        assert lower['phase'] == 'restore_height'
        np.testing.assert_allclose(lower['control_points'][-1], [35., 4., 8.1])
        assert home['control_points'][0] == lower['control_points'][-1]


def test_return_rejects_missing_home_and_feedback_loss_uses_explicit_emergency_land(adapter):
    reference_adapter(adapter)
    assert not adapter.return_home(None,NS()).success
    adapter.launch_home=np.zeros(3)
    assert adapter.return_home(None,NS()).success
    adapter.pose['stamp']=49.
    adapter.tick()
    assert adapter.phase=='landing' and adapter.return_stage=='failed_emergency_landing'
    assert adapter.reason=='return_pose_stale'
    assert adapter.mode_calls and all(mode=='AUTO.LAND' for mode in adapter.mode_calls)
    assert not adapter.return_home_reached


@pytest.mark.parametrize('stage', ['braking', 'returning'])
@pytest.mark.parametrize('state', [0, 2, 4, 'stale'])
def test_return_requires_observed_mc_after_back_transition(adapter, stage, state):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.launch_home = np.zeros(3)
    assert adapter.return_home(None, NS()).success
    adapter.return_stage = stage
    if state == 'stale':
        adapter.extended['received'] = 47.9
    else:
        adapter.extended['vtol_state'] = state
    adapter.tick_return(50.)
    assert adapter.return_stage == 'failed_emergency_landing'
    assert adapter.reason == 'return_MC_feedback_lost'
    assert adapter.vtol_calls == [3] and not adapter.mode_calls


def test_unreachable_return_is_rejected_before_starting_translation(adapter):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.launch_home = np.zeros(3)
    adapter.horizontal = 250.
    adapter.height = 40.
    adapter.pose['position'] = np.array([0., -188., 39.])
    assert adapter.return_home(None, NS()).success
    adapter.return_entry_z = 10.
    for now in (50., 50.1, 50.7):
        advance_reference(adapter, now, 3)
        adapter.tick()
    assert adapter.return_stage == 'failed_emergency_landing'
    assert adapter.reason == 'return_plan_exceeds_remaining_time'
    assert adapter.return_plan is None and adapter.mode_calls == ['AUTO.LAND']


@pytest.mark.parametrize('stage', ['reacquire_offboard','transition_mc','braking','returning'])
@pytest.mark.parametrize('origin,position', [
    ([1000.,-2000.,0.],[40.,53.,5.]),  # Radial local XY limit, not per-axis/world XY.
    ([0.,0.,0.],[0.,0.,100.]),
    ([1000.,-2000.,6.],[0.,0.,14.001]),  # Absolute world-Z ceiling after translation.
])
def test_return_measured_envelope_exits_every_stage_before_hold_or_planning(adapter, stage, origin, position):
    reference_adapter(adapter,'stl_pacer_quad');adapter.launch_home=np.zeros(3)
    adapter.reference['origin_world']=origin
    assert adapter.return_home(None,NS()).success
    adapter.return_stage=stage
    if stage=='reacquire_offboard':adapter.fcu['mode']='AUTO.LOITER'
    adapter.pose['position']=np.asarray(position)
    adapter.tick_return(50.)
    assert adapter.phase=='landing' and adapter.return_stage=='failed_emergency_landing'
    assert adapter.reason=='return_measured_position_outside_flight_envelope'
    assert adapter.mode_calls==['AUTO.LAND'] and adapter.return_plan is None
    assert not adapter.return_home_reached


@pytest.mark.parametrize('origin,position', [
    ([1000.,-2000.,0.],[39.,52.,5.]),  # Exact horizontal boundary is allowed.
    ([1000.,-2000.,6.],[0.,0.,14.]),  # Exact absolute height boundary is allowed.
    ([0.,0.,-100.],[0.,0.,99.]),  # No new floor or local-Z ceiling.
    ([1000.,-2000.,6.],[1.,2.,3.]),
])
def test_return_envelope_preserves_inside_boundary_and_translated_origins_without_speed_guard(adapter, origin, position):
    reference_adapter(adapter,'stl_pacer_quad');adapter.launch_home=np.zeros(3)
    adapter.reference['origin_world']=origin;adapter.pose['position']=np.asarray(position)
    adapter.velocity['velocity']=np.array([50.,0.,0.])
    assert adapter.return_home(None,NS()).success
    adapter.return_stage='braking'
    adapter.tick_return(50.)
    assert adapter.phase=='returning' and adapter.return_stage=='braking'
    assert adapter.mode_calls==[] and adapter.vtol_calls==[] and adapter.return_plan is None


@pytest.mark.parametrize('condition,expected', [
    ('stale_pose','pose_stale'), ('future_pose','pose_future'),
    ('stale_velocity','velocity_stale'), ('unarmed','disarmed'),
    ('skew','pose_velocity_skew'), ('heartbeat','heartbeat_lost'),
    ('missing','odometry_missing')])
def test_return_feedback_guard_precedes_measured_envelope(adapter, condition, expected):
    reference_adapter(adapter,'stl_pacer_quad');adapter.launch_home=np.zeros(3)
    assert adapter.return_home(None,NS()).success
    adapter.pose['position']=np.array([0.,0.,100.])
    if condition=='stale_pose':adapter.pose['stamp']=49.
    elif condition=='future_pose':adapter.pose['stamp']=50.01
    elif condition=='stale_velocity':adapter.velocity['stamp']=49.
    elif condition=='unarmed':adapter.fcu['armed']=False
    elif condition=='skew':adapter.velocity['stamp']=49.886
    elif condition=='heartbeat':adapter.fcu['connected']=False
    elif condition=='missing':adapter.pose=None
    adapter.tick_return(50.)
    assert adapter.phase=='landing' and adapter.return_stage=='failed_emergency_landing'
    assert adapter.reason=='return_'+expected


@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
def test_offboard_loss_streams_hold_and_requires_real_ack_and_new_mode_feedback(adapter, aircraft_type):
    reference_adapter(adapter, aircraft_type);adapter.launch_home=np.zeros(3)
    adapter.pose['position']=np.array([30.,10.,8.]);adapter.extended['vtol_state']=4
    adapter.fcu['mode']='AUTO.LOITER';adapter.tick()
    assert adapter.phase=='returning' and adapter.return_stage=='reacquire_offboard'
    assert adapter.return_home(None,NS()).success and adapter.vtol_calls==[]
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.publish_setpoint(50.)
    np.testing.assert_allclose([adapter.setpoints[-1].position.x,adapter.setpoints[-1].position.y,
                               adapter.setpoints[-1].position.z],[30.,10.,8.])
    reply=Future();requests=[]
    adapter.mode_client=NS(service_is_ready=lambda:True,call_async=lambda request:requests.append(request) or reply)
    adapter.request_mode=type(adapter).request_mode.__get__(adapter,type(adapter))
    advance_reference(adapter,50.5,4);adapter.tick();assert requests==[]
    advance_reference(adapter,51.1,4);adapter.tick()
    assert [request.custom_mode for request in requests]==['OFFBOARD'] and not adapter.mode_ack
    reply.set_result(NS(mode_sent=True))
    advance_reference(adapter,51.2,4);adapter.tick()
    assert adapter.return_stage=='reacquire_offboard' and adapter.vtol_calls==[]
    adapter.fcu['mode']='OFFBOARD';adapter.fcu['received']=51.1;adapter.tick()
    assert adapter.return_stage=='reacquire_offboard'  # Old mode feedback cannot confirm the ACK.
    advance_reference(adapter,51.4,4);adapter.tick()
    assert adapter.return_stage=='transition_mc' and adapter.vtol_calls==[3]


@pytest.mark.parametrize('now,state,stage', [
    (62.3, 2, 'transition_mc'), (62.3, 3, 'braking'),
    (67.1, 2, 'failed_emergency_landing'), (67.1, 3, 'braking'),
])
def test_return_transition_deadline_after_offboard_recovery(adapter, now, state, stage):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.launch_home = np.zeros(3)
    adapter.phase = 'returning'
    adapter.return_start = 50.
    adapter.return_stage = 'transition_mc'
    adapter.return_stage_start = 55.
    advance_reference(adapter, now, state)
    adapter.tick()
    assert adapter.return_stage == stage
    if stage == 'failed_emergency_landing':
        assert adapter.reason == 'return_observed_MC_timeout'
        assert adapter.phase == 'landing' and not adapter.mode_calls
        assert adapter.vtol_calls == [3]
        adapter.vtol_reply.set_result(NS(success=True, result=0))
        advance_reference(adapter, now + .2, 3)
        adapter.tick()
        assert adapter.mode_calls == ['AUTO.LAND']
    else:
        assert adapter.phase == 'returning' and not adapter.mode_calls
        assert adapter.vtol_calls == ([3] if state == 2 else [])


def test_failed_offboard_reacquisition_has_deadline_and_explicit_local_landing(adapter):
    reference_adapter(adapter);adapter.launch_home=np.zeros(3);adapter.fcu['mode']='AUTO.LOITER'
    adapter.tick()
    advance_reference(adapter,51.1,3);adapter.tick()
    assert adapter.mode_calls==['OFFBOARD'] and adapter.return_stage=='reacquire_offboard'
    advance_reference(adapter,56.1,3);adapter.tick()
    assert adapter.phase=='landing' and adapter.return_stage=='failed_emergency_landing'
    assert adapter.reason=='return_OFFBOARD_reacquisition_failed_emergency_local_landing'
    assert 'AUTO.LAND' in adapter.mode_calls and not adapter.return_home_reached


def test_home_return_geometry_preserves_height_and_certifies_obstacles():
    plan,goal=mavros_adapter.home_return_plan([40.,10.,8.],[-2.,0.,.1],[-2.,0.,.1],65.,20.)
    np.testing.assert_allclose(goal,[-2.,0.,8.])
    assert plan['motion_validation']['passed']
    with pytest.raises(ValueError,match='controller_envelope'):
        mavros_adapter.home_return_plan([40.,10.,21.],[-2.,0.,.1],[-2.,0.,.1],65.,20.)
    with pytest.raises(ValueError,match='obstacle'):
        mavros_adapter.home_return_plan([40.,10.,8.],[-2.,0.,.1],[-2.,0.,.1],65.,20.,
            obstacles=[dict(min=[18.,3.,7.],max=[22.,7.,9.])])


def test_sitl_long_return_leaves_time_for_settling_and_landing(adapter):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.flight['restore_pretransition_height'] = True
    adapter.horizontal = 250.
    adapter.launch_home = np.zeros(3)
    adapter.pose['position'] = np.array([0., -188., 10.])
    assert adapter.return_home(None, NS()).success
    for stamp in (50., 50.1, 50.7):
        advance_reference(adapter, stamp, 3)
        adapter.tick()
    plan = adapter.return_plan
    assert plan['duration_s'] < 80.
    assert plan['motion_validation']['passed']
    bounds = plan['motion_validation']['continuous_upper_bounds']
    assert bounds['speed_m_s'] <= 2.7 + 1e-9
    assert bounds['acceleration_m_s2'] <= .7 + 1e-9
    assert plan['limits'] == dict(speed_m_s=3., acceleration_m_s2=1., jerk_m_s3=2.)
    assert len(plan['segments']) == 3
    for segment in plan['segments'][1:]:
        split = segment['start_time_s']
        before, after = (mavros_adapter.sample_plan(plan, split + dt) for dt in (-1e-7, 1e-7))
        for field in ('position', 'velocity', 'acceleration'):
            np.testing.assert_allclose(before[field], after[field], atol=1e-6)
    np.testing.assert_allclose(plan['samples'][-1]['position'], plan['goal'])
    np.testing.assert_allclose(plan['samples'][-1]['velocity'], np.zeros(3))
    # The field caller keeps its original single segment.
    old, _ = mavros_adapter.home_return_plan([0., -188., 10.], [0., 0., .1], [0., 0., .1], 250., 20.)
    assert len(old['segments']) == 1 and old['duration_s'] == pytest.approx(117.5)


def test_sitl_long_return_checks_obstacles_even_between_display_samples():
    for y in (-184., -102.88, -2.):
        obstacle = dict(min=[-.02, y, 9.99], max=[.02, y+.01, 10.01])
        with pytest.raises(ValueError, match='obstacle'):
            mavros_adapter.home_return_plan([0., -188., 10.], [0., 0., .1], [0., 0., .1],
                250., 20., obstacles=[obstacle], clearance=0., sitl_cruise=True)


def test_height_recovery_checks_vertical_segment_and_home_clearance():
    args = ([40., 10., 8.], [-2., 0., .1], [-2., 0., .1], 65., 20.)
    plan, goal = mavros_adapter.home_return_plan(*args, restore_z_world_m=1.)
    assert goal[2] == pytest.approx(3.1)
    assert plan['segments'][0]['continuous_bounds']['speed_m_s'] <= 1.
    with pytest.raises(ValueError, match='obstacle'):
        mavros_adapter.home_return_plan(*args, restore_z_world_m=4.,
            obstacles=[dict(min=[39., 9., 5.], max=[41., 11., 6.])])
    with pytest.raises(ValueError, match='invalid_return_height'):
        mavros_adapter.home_return_plan(*args, restore_z_world_m=float('nan'))
    plan, goal = mavros_adapter.home_return_plan(*args, restore_z_world_m=9.)
    assert goal[2] == 8. and len(plan['segments']) == 1


def test_home_return_accepts_explicit_negative_ground_without_changing_absolute_ceiling():
    plan, goal = mavros_adapter.home_return_plan([40., 10., -5.], [-2., 0., -9.9], [-2., 0., -9.9],
                                                65., -2., ground_z_world_m=-10.)
    np.testing.assert_allclose(goal, [-2., 0., -5.])
    assert plan['motion_validation']['passed']
    with pytest.raises(ValueError, match='controller_envelope'):
        mavros_adapter.home_return_plan([40., 10., -9.96], [-2., 0., -9.9], [-2., 0., -9.9],
                                       65., -2., ground_z_world_m=-10.)
    with pytest.raises(ValueError, match='controller_envelope'):
        mavros_adapter.home_return_plan([40., 10., 120.], [-2., 0., 100.1], [-2., 0., 100.1],
                                       65., 120., ground_z_world_m=100.)


@pytest.mark.parametrize('ground', [float('nan'), float('inf'), True, '0', 10**1000])
def test_home_return_rejects_invalid_ground(ground):
    with pytest.raises(ValueError, match='ground_z_world_m'):
        mavros_adapter.home_return_plan([40., 10., 8.], [-2., 0., .1], [-2., 0., .1],
                                       65., 20., ground_z_world_m=ground)


def test_reference_pva_sets_ros_enu_route_yaw_and_keeps_legacy_yaw_ignored(adapter):
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.publish_setpoint(50.)
    assert adapter.setpoints[-1].type_mask & 1024
    reference_adapter(adapter);adapter.route_goal=np.array([3.,0.,8.])
    adapter.launch_home=np.zeros(3);adapter.pose['position']=np.array([0.,0.,1.])
    adapter.command=dict(stamp=50.,position=np.zeros(3),velocity=np.zeros(3),acceleration=np.zeros(3))
    adapter.publish_setpoint(50.)
    msg=adapter.setpoints[-1]
    assert msg.type_mask==2048
    assert msg.yaw==pytest.approx(0.)  # No elapsed send time, so no yaw step.
    adapter.command['velocity']=np.array([3.,4.,0.])
    adapter.publish_setpoint(50.02)
    assert adapter.setpoints[-1].yaw==pytest.approx(np.deg2rad(45.)*.02)


@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
@pytest.mark.parametrize('state', [1, 2, 4])
@pytest.mark.parametrize('phase', ['tracking', 'returning', 'landing'])
def test_native_vtol_zero_horizontal_velocity_preserves_state_policy_and_yaw(adapter, aircraft_type, state, phase):
    reference_adapter(adapter, aircraft_type)
    adapter.phase=phase;adapter.extended['vtol_state']=state
    adapter.route_yaw=.37;adapter.pose['rotation']=Rotation.from_euler('z',.37)
    adapter.return_hold=np.array([3.,4.,5.])
    adapter.command=dict(stamp=50.,position=np.array([1.,2.,6.]),
                         velocity=np.array([0.,0.,1.]),acceleration=np.array([.2,.3,.4]))
    type(adapter).publish_setpoint(adapter,50.)
    sent=adapter.setpoints[-1]
    expected_mask=(2335 if aircraft_type=='stl_pacer_quad' and state==2 else
                   2048+8+16+32+64+128+256)
    assert sent.type_mask==expected_mask
    assert sent.yaw==pytest.approx(.37)
    expected=(adapter.command['position'] if phase=='tracking' else
              adapter.return_hold if phase=='returning' else adapter.pose['position'])
    np.testing.assert_allclose([sent.position.x,sent.position.y,sent.position.z],expected)


@pytest.mark.parametrize('phase', ['tracking', 'returning', 'landing'])
@pytest.mark.parametrize('horizontal_velocity', [0., 3.])
def test_native_backtransition_uses_acceleration_xy_and_velocity_z_then_restores_mc_pva(
        adapter, monkeypatch, phase, horizontal_velocity):
    # Real ROS message fields/types, without initializing ROS or any transport.
    PositionTarget=pytest.importorskip('mavros_msgs.msg').PositionTarget
    Time=pytest.importorskip('builtin_interfaces.msg').Time
    monkeypatch.setitem(type(adapter).publish_setpoint.__globals__,'PositionTarget',PositionTarget)
    adapter.get_clock=lambda:NS(now=lambda:NS(to_msg=lambda:Time(sec=50)))
    reference_adapter(adapter,'stl_pacer_quad')
    adapter.phase=phase;adapter.extended['vtol_state']=2
    adapter.route_yaw=.37;adapter.pose['rotation']=Rotation.from_euler('z',.37)
    adapter.return_hold=np.array([3.,4.,5.])
    adapter.command=dict(stamp=50.,position=np.array([1.,2.,6.]),
                         velocity=np.array([horizontal_velocity,0.,1.]),acceleration=np.array([.2,.3,.4]))
    original={key:value.copy() for key,value in adapter.command.items() if key!='stamp'}
    type(adapter).publish_setpoint(adapter,50.)
    sent=adapter.setpoints[-1]
    assert isinstance(sent,PositionTarget) and sent.coordinate_frame==PositionTarget.FRAME_LOCAL_NED
    assert sent.type_mask==2335  # Ignore Pxyz, Vxy, Az, yaw rate; retain Axy and Vz.
    assert sent.type_mask & (PositionTarget.IGNORE_VZ|PositionTarget.IGNORE_AFX|PositionTarget.IGNORE_AFY)==0
    assert sent.velocity.z==sent.acceleration_or_force.x==sent.acceleration_or_force.y==0.
    assert sent.yaw==pytest.approx(.37)
    for key,value in original.items():np.testing.assert_array_equal(adapter.command[key],value)
    if phase=='returning':
        assert adapter.return_setpoint['type_mask']==2335
        assert adapter.return_setpoint['velocity'][2]==0.
    adapter.extended['vtol_state']=3
    type(adapter).publish_setpoint(adapter,50.)
    restored=adapter.setpoints[-1]
    assert restored.type_mask==PositionTarget.IGNORE_YAW_RATE
    for field,key in (('velocity','velocity'),('acceleration_or_force','acceleration')):
        value=getattr(restored,field)
        np.testing.assert_allclose([value.x,value.y,value.z],original[key] if phase=='tracking' else np.zeros(3))
    expected_position=(original['position'] if phase=='tracking' else
                       adapter.return_hold if phase=='returning' else adapter.pose['position'])
    np.testing.assert_allclose([restored.position.x,restored.position.y,restored.position.z],expected_position)


@pytest.mark.parametrize('condition,expected_mask', [
    ('stale',2048),('future',2048),('missing_flag',2048),('false',2048),('integer',2048),
    ('string',2048),('iris',3072),('reference',2552),
])
def test_backtransition_policy_requires_fresh_state_and_explicit_native_profile(adapter, condition, expected_mask):
    reference_adapter(adapter,'stl_pacer_quad')
    adapter.extended['vtol_state']=2
    if condition=='stale':adapter.extended['received']=47.
    elif condition=='future':adapter.extended['received']=50.01
    elif condition=='missing_flag':adapter.profile.pop('native_vtol')
    elif condition=='false':adapter.profile['native_vtol']=False
    elif condition=='integer':adapter.profile['native_vtol']=1
    elif condition=='string':adapter.profile['native_vtol']='true'
    elif condition=='iris':adapter.aircraft_type='iris_proxy'
    elif condition=='reference':reference_adapter(adapter);adapter.extended['vtol_state']=2
    adapter.command=dict(stamp=50.,position=np.array([1.,2.,6.]),
                         velocity=np.array([0.,0.,1.]),acceleration=np.array([.2,.3,.4]))
    type(adapter).publish_setpoint(adapter,50.)
    sent=adapter.setpoints[-1]
    assert sent.type_mask==expected_mask
    for field,key in (('position','position'),('velocity','velocity'),('acceleration_or_force','acceleration')):
        value=getattr(sent,field)
        np.testing.assert_allclose([value.x,value.y,value.z],adapter.command[key])


@pytest.fixture
def feedback_packets(adapter, monkeypatch):
    namespace=type(adapter).publish_feedback.__globals__
    monkeypatch.setitem(namespace,'Odometry',lambda:NS(header=NS(stamp=NS()),
        pose=NS(pose=NS(position=NS(),orientation=NS())),twist=NS(twist=NS(linear=NS()))))
    monkeypatch.setitem(namespace,'String',lambda **values:NS(**values))
    adapter.acceleration=np.zeros(3);adapter.last_odom_stamp=50.
    packets=[];adapter.state_pub=NS(publish=lambda msg:packets.append(namespace['json'].loads(msg.data)))
    return packets


def test_feedback_reuses_pose_stamp_only_for_state(adapter, feedback_packets, monkeypatch):
    namespace = type(adapter).publish_feedback.__globals__
    odometry = Mock(wraps=namespace['Odometry'])
    monkeypatch.setitem(namespace, 'Odometry', odometry)
    monkeypatch.setitem(namespace, 'TransformStamped', lambda: NS(transform=NS(translation=NS())))
    adapter.pose['rotation'] = Mock(wraps=adapter.pose['rotation'])
    adapter.odom_pub, adapter.tf = Mock(), Mock()
    adapter.last_odom_stamp = -1.
    for stamp, count in ((49.99, 1), (49.99, 1), (50., 2)):
        adapter.pose['stamp'] = adapter.velocity['stamp'] = stamp
        type(adapter).publish_feedback(adapter, 50.)
        assert odometry.call_count == adapter.pose['rotation'].inv.call_count == count
        assert adapter.odom_pub.publish.call_count == adapter.tf.sendTransform.call_count == count
    assert [packet['stamp'] for packet in feedback_packets] == [49.99, 49.99, 50.]


def local_odom(x, q=(0., 0., 0., 1.)):
    return NS(header=NS(stamp=NS(sec=49,nanosec=950000000)),
              pose=NS(pose=NS(position=NS(x=1.,y=2.,z=3.),
                              orientation=NS(x=q[0],y=q[1],z=q[2],w=q[3]))),
              twist=NS(twist=NS(linear=NS(x=x,y=0.,z=0.))))


def test_odom_pairs_pose_and_velocity_in_enu(adapter):
    adapter.pose = adapter.velocity = None
    adapter.receive_odometry(local_odom(4., Rotation.from_euler('z',90.,degrees=True).as_quat()))
    assert adapter.fresh(50.)
    assert adapter.pose['stamp'] == adapter.velocity['stamp'] == 49.95
    np.testing.assert_allclose(adapter.pose['position'], [1.,2.,3.])
    np.testing.assert_allclose(adapter.velocity['velocity'], [0.,4.,0.], atol=1e-12)
    assert not adapter.fresh(50.26)
    adapter.stamp=lambda _:49.99
    adapter.receive_odometry(local_odom(2., (0.,0.,0.,0.)))
    assert adapter.pose is adapter.velocity is adapter.acceleration is None
    assert not adapter.fresh(50.)


def test_return_defers_odom_until_clock_catches_up_without_restamping(adapter):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.launch_home=np.zeros(3)
    assert adapter.return_home(None,NS()).success
    adapter.pose['stamp']=adapter.velocity['stamp']=49.917
    adapter.stamp=lambda _:50.013
    adapter.receive_odometry(local_odom(.96))
    adapter.tick()
    assert adapter.phase=='returning'
    assert adapter.pose['stamp']==adapter.velocity['stamp']==49.917
    assert adapter.velocity['velocity'][0]==0.
    adapter.now=lambda:50.02
    adapter.tick()
    assert adapter.phase=='returning'
    assert adapter.pose['stamp']==adapter.velocity['stamp']==50.013
    assert adapter.velocity['velocity'][0]==.96
    assert adapter.acceleration[0]==pytest.approx(10.)


def test_pending_odom_cannot_cover_a_stale_observation(adapter):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.launch_home=np.zeros(3)
    assert adapter.return_home(None,NS()).success
    adapter.stamp=lambda _:50.015
    adapter.receive_odometry(local_odom(.96))
    adapter.pose['stamp']=adapter.velocity['stamp']=49.69
    adapter.tick()
    assert adapter.phase=='landing' and adapter.reason=='return_pose_stale'


def test_pending_odom_never_replaces_newer_sample_or_survives_invalid_data(adapter):
    adapter.stamp=lambda _:50.01
    adapter.receive_odometry(local_odom(.5))
    adapter.now=lambda:50.02
    adapter.stamp=lambda _:50.02
    adapter.receive_odometry(local_odom(1.))
    adapter.tick()
    assert adapter.pose['stamp']==50.02 and adapter.velocity['velocity'][0]==1.
    adapter.stamp=lambda _:50.03
    adapter.receive_odometry(local_odom(.5))
    adapter.receive_odometry(local_odom(float('nan')))
    adapter.now=lambda:50.04
    adapter.tick()
    assert adapter.pose is adapter.velocity is None


@pytest.mark.parametrize('delay', [0., .01, .34])
def test_out_of_order_or_duplicate_odom_cannot_rewind_clock(adapter,delay):
    for stamp in (50.24,50.01):
        adapter.stamp=lambda _:stamp
        adapter.receive_odometry(local_odom(1.))
    adapter.now=lambda:50.02
    adapter.tick()
    assert adapter.pose['stamp']==50.01
    adapter.stamp=lambda _:50.01-delay
    adapter.receive_odometry(local_odom(4.))
    adapter.receive_odometry(local_odom(float('nan')))
    assert adapter.pose['stamp']==adapter.velocity['stamp']==50.01
    assert adapter.velocity['velocity'][0]==1.


@pytest.mark.parametrize('gap', [.5, .0005, None])
def test_velocity_gap_does_not_restamp_old_acceleration(adapter, feedback_packets, gap):
    def send(stamp, x):
        adapter.stamp = lambda msg: stamp
        adapter.receive_odometry(local_odom(x))
    def feedback():
        type(adapter).publish_feedback(adapter, 50.)
        return feedback_packets[-1]
    adapter.pose = adapter.velocity = None
    send(49.45, 0.)
    assert adapter.acceleration is None
    send(49.55, .2)
    np.testing.assert_allclose(adapter.acceleration, [2., 0., 0.])
    if gap is None:
        send(49.6, float('nan'))
        assert adapter.velocity is None
    else:
        adapter.pose['stamp'] = adapter.velocity['stamp'] = 49.95 - gap
    send(49.95, .4)
    packet = feedback()
    assert packet['velocity_stamp'] == 49.95
    assert packet['acceleration_stamp'] is None and packet['acceleration_world'] is None
    send(50., .55)
    packet = feedback()
    assert packet['acceleration_stamp'] == 50.
    np.testing.assert_allclose(packet['acceleration_world'], [3., 0., 0.])


@pytest.mark.parametrize('received,expected', [(48., 1), (47.99, 0), (50.01, 0)])
def test_landing_state_expires_together_with_landed_flag(adapter, feedback_packets, received, expected):
    adapter.extended['received'] = received
    type(adapter).publish_feedback(adapter, 50.)
    assert feedback_packets[-1]['landed'] is (expected == 1)
    assert feedback_packets[-1]['landed_state'] == expected


@pytest.mark.parametrize('state,recorded_mask', [(2,2335),(3,2048),(3,None)])
def test_return_feedback_records_which_setpoint_fields_are_ignored(adapter, feedback_packets, state, recorded_mask):
    reference_adapter(adapter,'stl_pacer_quad')
    adapter.phase='returning';adapter.return_hold=np.array([3.,4.,5.])
    adapter.extended['vtol_state']=state
    type(adapter).publish_setpoint(adapter,50.)
    if recorded_mask is None:adapter.return_setpoint=None
    type(adapter).publish_feedback(adapter,50.)
    assert feedback_packets[-1]['return_setpoint_type_mask']==recorded_mask


@pytest.mark.parametrize('condition', ['mc', 'unknown', 'stale', 'future', 'stl_mc', 'legacy', 'moving', 'slow_moving'])
def test_position_only_fallback_does_not_change_other_setpoints(adapter, condition):
    reference_adapter(adapter,'stl_pacer_quad')
    adapter.extended['vtol_state']=4
    if condition=='mc':adapter.extended['vtol_state']=3
    elif condition=='unknown':adapter.extended['vtol_state']=0
    elif condition=='stale':adapter.extended['received']=47.
    elif condition=='future':adapter.extended['received']=50.01
    elif condition=='stl_mc':adapter.profile['native_vtol']=False
    elif condition=='legacy':adapter.aircraft_type='iris_proxy'
    adapter.command=dict(stamp=50.,position=np.array([1.,2.,6.]),
                         velocity=np.array([3. if condition=='moving' else 1e-8 if condition=='slow_moving' else 0.,0.,1.]),
                         acceleration=np.array([.2,.3,.4]))
    type(adapter).publish_setpoint(adapter,50.)
    sent=adapter.setpoints[-1]
    assert sent.type_mask==(3072 if condition=='legacy' else 2048)
    for field, key in (('position','position'),('velocity','velocity'),('acceleration_or_force','acceleration')):
        value=getattr(sent,field)
        np.testing.assert_allclose([value.x,value.y,value.z],adapter.command[key])


@pytest.mark.parametrize('stage', ['transition_mc','braking','returning'])
def test_native_return_hold_does_not_face_the_outbound_goal(adapter,stage):
    reference_adapter(adapter,'stl_pacer_quad')
    adapter.phase='returning';adapter.return_stage=stage
    adapter.launch_home=np.zeros(3);adapter.pose['position'][2]=7.
    adapter.return_hold=adapter.pose['position'].copy()
    adapter.route_goal=np.array([0.,-190.,10.])
    adapter.route_yaw=1.5
    type(adapter).publish_setpoint(adapter,50.)
    assert adapter.setpoints[-1].yaw==pytest.approx(1.5)


def test_reference_preview_and_arming_preserve_measured_ground_heading(adapter):
    reference_adapter(adapter)
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.phase='standby';adapter.fcu['armed']=False
    adapter.extended.update(landed=True,landed_state=1)
    adapter.pose['rotation']=Rotation.from_euler('z',.37)
    adapter.route_goal=np.array([0.,-40.,8.])
    adapter.publish_setpoint(50.)
    assert adapter.setpoints[-1].yaw==pytest.approx(.37)
    assert adapter.start(None,NS()).success
    adapter.pose['rotation']=Rotation.from_euler('z',.4)
    adapter.publish_setpoint(50.02)
    assert adapter.phase=='arming' and adapter.setpoints[-1].yaw==pytest.approx(.37)
    adapter.phase='landing';adapter.publish_setpoint(50.04)
    assert adapter.setpoints[-1].yaw==pytest.approx(.4)


@pytest.mark.parametrize('blocked', ['low','landed','unknown','stale','future','unarmed','no_home','future_pose'])
def test_reference_heading_turn_requires_actual_fresh_airborne_clearance(adapter, blocked):
    reference_adapter(adapter)
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.launch_home=np.zeros(3);adapter.pose['position']=np.array([0.,0.,.7])
    adapter.route_goal=np.array([0.,-40.,8.]);adapter.route_yaw=.3
    adapter.command=dict(stamp=50.,position=np.zeros(3),velocity=np.array([0.,0.,1.]),acceleration=np.zeros(3))
    if blocked=='low':adapter.pose['position'][2]=.01  # A premature IN_AIR report is insufficient.
    elif blocked=='landed':adapter.extended.update(landed=True,landed_state=1)
    elif blocked=='unknown':adapter.extended['landed_state']=0
    elif blocked=='stale':adapter.extended['received']=47.
    elif blocked=='future':adapter.extended['received']=50.001
    elif blocked=='unarmed':adapter.fcu['armed']=False
    elif blocked=='no_home':adapter.launch_home=None
    elif blocked=='future_pose':adapter.pose['stamp']=50.001
    adapter.publish_setpoint(50.)
    assert adapter.setpoints[-1].yaw==pytest.approx(.3)


def test_stl_heading_waits_for_measured_clearance_without_changing_pva(adapter):
    adapter.aircraft_type='stl_pacer_quad';adapter.phase='tracking'
    adapter.flight={'heading_turn_min_height_m':3.0}
    adapter.fcu.update(armed=True,mode='OFFBOARD')
    adapter.extended.update(landed=False,landed_state=2)
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.launch_home=np.array([0.,0.,.2]);adapter.route_yaw=0.
    adapter.command=dict(stamp=50.,position=np.array([0.,0.,10.]),
                         velocity=np.array([0.,1.,.5]),acceleration=np.array([0.,.1,0.]))
    for now, height, yaw in ((50.,2.99,0.),(50.02,3.01,np.deg2rad(45.)*.02)):
        adapter.pose.update(stamp=now,position=adapter.launch_home+[0.,0.,height])
        adapter.velocity['stamp']=adapter.fcu['received']=adapter.extended['received']=now
        adapter.command['stamp']=now
        adapter.publish_setpoint(now)
        sent=adapter.setpoints[-1]
        assert sent.yaw==pytest.approx(yaw)
        for field, key in (('position','position'),('velocity','velocity'),
                           ('acceleration_or_force','acceleration')):
            value=getattr(sent,field)
            np.testing.assert_allclose([value.x,value.y,value.z],adapter.command[key])


@pytest.mark.parametrize('phase', ['tracking','returning'])
def test_reference_turns_gradually_during_vertical_flight_without_changing_pva(adapter, phase):
    reference_adapter(adapter);adapter.phase=phase
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.launch_home=np.zeros(3);adapter.pose['position']=np.array([0.,0.,.6])
    adapter.route_goal=np.array([-5.,-46.,8.]);adapter.route_yaw=0.
    adapter.command=dict(stamp=50.,position=np.array([0.,0.,.6]),velocity=np.array([0.,0.,1.]),acceleration=np.zeros(3))
    adapter.last_setpoint_sent=50.
    for i in range(1,6):
        now=50.+i*.02
        adapter.pose['stamp']=adapter.velocity['stamp']=now
        adapter.fcu['received']=adapter.extended['received']=now
        adapter.publish_setpoint(now)
        sent=adapter.setpoints[-1]
        assert sent.yaw==pytest.approx(-np.deg2rad(45.)*i*.02)
        assert sent.velocity.x==0. and sent.velocity.y==0.
        if phase=='tracking':assert sent.velocity.z==1.


@pytest.mark.parametrize('sign', [-1.,1.])
def test_reference_yaw_slew_uses_shortest_wraparound_and_clamps_elapsed_time(adapter, sign):
    reference_adapter(adapter)
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.launch_home=np.zeros(3);adapter.pose['position']=np.array([0.,0.,1.])
    adapter.route_yaw=sign*np.deg2rad(179.)
    desired=-sign*np.deg2rad(179.)
    direction=np.array([np.cos(desired),np.sin(desired),0.])
    adapter.command=dict(stamp=50.,position=np.zeros(3),velocity=direction,acceleration=np.zeros(3))
    adapter.last_setpoint_sent=49.98
    adapter.publish_setpoint(50.)
    delta=np.arctan2(np.sin(adapter.route_yaw-sign*np.deg2rad(179.)),
                     np.cos(adapter.route_yaw-sign*np.deg2rad(179.)))
    assert delta==pytest.approx(sign*np.deg2rad(.9))
    adapter.route_yaw=0.;adapter.last_setpoint_sent=40.
    adapter.publish_setpoint(50.)
    assert adapter.route_yaw==pytest.approx(-sign*np.deg2rad(4.5))


@pytest.mark.parametrize('change', ['legacy','unarmed','mode','grounded','stale'])
@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
def test_reference_transition_service_requires_real_fresh_offboard_airborne_state(adapter,change,aircraft_type):
    reference_adapter(adapter, aircraft_type)
    if change=='legacy':adapter.aircraft_type='iris_proxy'
    elif change=='unarmed':adapter.fcu['armed']=False
    elif change=='mode':adapter.fcu['mode']='POSCTL'
    elif change=='grounded':adapter.extended['landed']=True
    elif change=='stale':adapter.pose['stamp']=49.
    assert not adapter.transition_service(4,NS()).success
    assert adapter.vtol_calls==[]


@pytest.mark.parametrize('flag', [None, False, 1, 'true'])
def test_stl_mc_profile_cannot_request_vtol_without_explicit_boolean_opt_in(adapter, flag):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.profile.pop('native_vtol')
    if flag is not None:adapter.profile['native_vtol']=flag
    assert adapter.flight  # MC flight limits alone are not VTOL authorization.
    assert not adapter.transition_service(4,NS()).success
    assert adapter.vtol_calls==[]
    adapter.begin_land('user_stop')
    assert adapter.mode_calls==['AUTO.LAND'] and adapter.vtol_calls==[]


@pytest.mark.parametrize('aircraft_type', ['tailsitter20cm_reference', 'stl_pacer_quad'])
@pytest.mark.parametrize('problem', ['unknown_state', 'fw_state', 'missing_service', None])
def test_native_vtol_start_requires_observed_mc_and_transition_service(adapter, aircraft_type, problem):
    reference_adapter(adapter, aircraft_type)
    adapter.phase='standby';adapter.fcu.update(armed=False,mode='POSCTL')
    adapter.extended.update(landed=True,landed_state=1)
    if problem=='unknown_state':adapter.extended['vtol_state']=0
    elif problem=='fw_state':adapter.extended['vtol_state']=4
    elif problem=='missing_service':adapter.vtol_client.service_is_ready=lambda:False
    response=adapter.start(None,NS())
    assert response.success is (problem is None)
    assert adapter.mode_calls==(['OFFBOARD'] if problem is None else [])


def test_ned_pva_is_converted_once_to_mavros_ros_enu():
    result = mavros_adapter.read_command(command(), 50., [-5., -6., .1], 65., 20.)
    np.testing.assert_allclose(result['position'], [2., 1., 3.])
    np.testing.assert_allclose(result['velocity'], [.4, .3, .5])
    np.testing.assert_allclose(result['acceleration'], [.02, .01, .03])
    # The MAVROS local_cb ENU->NED transform then restores the original desired NED.
    np.testing.assert_allclose(mavros_adapter.ned_to_enu(result['position']), [1., 2., -3.])


def test_reference_uses_surveyed_spawn_and_ekf_translation_without_rotating_world():
    samples = [dict(stamp=i*.1, position=[2., 3., -.2], velocity=[0., 0., 0.], yaw=.3) for i in range(11)]
    result = mavros_adapter.reference_from_samples(samples, [-5., -6., .1], .1)
    np.testing.assert_allclose(result['origin_world'], [-7., -9., .3])
    assert result['north_yaw_world_rad'] == np.pi/2
    assert result['initial_yaw_error_rad'] == pytest.approx(.2)
    samples[-1]['velocity'] = [.11, 0., 0.]
    with pytest.raises(ValueError, match='stationary_reference_required'):
        mavros_adapter.reference_from_samples(samples, [-5., -6., .1], .1)


@pytest.mark.parametrize('mutation,reason', [
    (lambda msg:setattr(msg.header, 'frame_id', 'world'), 'single_NED'),
    (lambda msg:setattr(msg.header.stamp, 'sec', 49), 'fresh_setpoint'),
    (lambda msg:setattr(msg.points[0], 'accelerations', []), 'complete_PVA'),
    (lambda msg:setattr(msg.points[0].transforms[0].translation, 'x', float('nan')), 'finite_XYZ'),
    (lambda msg:setattr(msg.points[0].transforms[0].translation, 'x', 80.), 'flight_envelope'),
])
def test_command_input_guards(mutation, reason):
    msg = command(); mutation(msg)
    with pytest.raises(ValueError, match=reason):
        mavros_adapter.read_command(msg, 50., [-5., -6., .1], 65., 20.)


def test_startup_only_prestreams_and_never_arms(adapter):
    adapter.tick()
    assert adapter.phase == 'standby' and adapter.ready(50.)
    assert adapter.mode_calls == [] and adapter.arm_calls == []


def test_fresh_ekf_cannot_enable_start_before_px4_preflight_health_pass(adapter):
    adapter.receive_state(NS(connected=True,armed=False,mode='POSCTL',system_status=0))
    assert adapter.fresh(50.) and not adapter.ready(50.)
    assert not adapter.start(None,NS()).success
    assert adapter.arm_calls==[] and adapter.mode_calls==[]
    adapter.receive_state(NS(connected=True,armed=False,mode='POSCTL',system_status=3))
    assert adapter.ready(50.)


@pytest.mark.parametrize('system_status', [0, 2])
def test_initial_reference_discards_preflight_samples_and_restarts_healthy_warmup(adapter, system_status):
    adapter.reference = None
    adapter.reference_samples.extend(dict(stamp=48.+i*.1, position=[2.,3.,-.2],
        velocity=[0.,0.,0.], yaw=.3) for i in range(11))
    adapter.fcu['system_status'] = system_status
    adapter.tick()
    assert adapter.reference is None and not adapter.reference_samples
    assert adapter.arm_calls == [] and adapter.mode_calls == []
    adapter.fcu['system_status'] = 3
    for i in range(11):
        now = 50.+i*.1
        adapter.now = lambda now=now:now
        adapter.pose.update(stamp=now, position=np.array([2.,3.,-.2]),
                            rotation=Rotation.from_euler('z',.3))
        adapter.velocity['stamp'] = now
        adapter.fcu['received'] = adapter.extended['received'] = now
        adapter.tick()
        if i < 10:assert adapter.reference is None
    assert adapter.reference['reference_sample_count'] == 11
    np.testing.assert_allclose(adapter.reference['origin_world'], [-7.,-9.,.3])
    assert adapter.reference['north_yaw_world_rad'] == np.pi/2
    assert adapter.reference['initial_yaw_error_rad'] == pytest.approx(.3)


def test_initial_reference_warmup_requires_continuous_causal_feedback(adapter):
    adapter.reference = None
    for i in range(6):
        now = 50.+i*.1
        adapter.now = lambda now=now:now
        adapter.pose['stamp'] = adapter.velocity['stamp'] = now
        adapter.fcu['received'] = adapter.extended['received'] = now
        adapter.tick()
    assert adapter.reference is None and len(adapter.reference_samples) == 6
    adapter.pose['stamp'] = 50.501  # A future pose cannot enter the calibration window.
    adapter.tick()
    assert adapter.reference is None and not adapter.reference_samples
    adapter.pose['stamp'] = 50.5
    adapter.tick()
    assert len(adapter.reference_samples) == 1
    assert adapter.reference_samples[0]['stamp'] == 50.5


def test_preflight_reference_corrects_only_ground_z_with_current_stationary_pose(adapter):
    original = dict(adapter.reference)
    for i in range(11):
        now = 50.+i*.1
        adapter.now = lambda now=now:now
        adapter.pose.update(stamp=now, position=np.array([.02,-.03,-.08]))
        adapter.velocity['stamp'] = now
        adapter.fcu['received'] = adapter.extended['received'] = now
        adapter.tick()
    assert adapter.reference == original  # Rolling samples alone never move the frame.
    adapter.now = lambda:51.1
    adapter.pose.update(stamp=51.1,position=np.array([.02,-.03,-.09]))
    adapter.velocity['stamp'] = 51.1
    adapter.command = dict(stamp=51.)
    reply = adapter.prepare_reference(None,NS())
    assert reply.success and adapter.reference_samples[-1]['stamp'] == 51.1
    np.testing.assert_allclose(adapter.reference['origin_world'][:2],original['origin_world'][:2])
    assert adapter.reference['north_yaw_world_rad'] == original['north_yaw_world_rad']
    expected_z = adapter.home[2]-np.mean([s['position'][2] for s in adapter.reference_samples])
    assert adapter.reference['origin_world'][2] == pytest.approx(expected_z)
    assert .05 <= adapter.reference['origin_world'][2]+adapter.pose['position'][2] <= .15
    np.testing.assert_allclose(adapter.reference['initial_local_enu'],adapter.pose['position'])
    assert adapter.ground_reference_revision == 1 and adapter.ground_reference_pose_stamp == 51.1
    assert adapter.ground_reference_source == 'declared_flat_simulation_ground_and_stationary_EKF'
    assert adapter.command is None and adapter.arm_calls == [] and adapter.mode_calls == []


@pytest.mark.parametrize('blocked', ['armed','stale','moving','busy','pending'])
def test_preflight_reference_rejects_unsafe_updates_without_changing_frame(adapter, blocked):
    adapter.reference_samples.extend(dict(stamp=48.9+i*.1,position=np.zeros(3),
        velocity=np.zeros(3),yaw=0.) for i in range(11))
    original = dict(adapter.reference)
    if blocked == 'armed':adapter.fcu['armed'] = True
    elif blocked == 'stale':adapter.pose['stamp'] = 49.
    elif blocked == 'moving':adapter.velocity['velocity'] = np.array([.11,0.,0.])
    elif blocked == 'busy':adapter.phase = 'arming'
    elif blocked == 'pending':adapter.mode_pending = Future()
    assert not adapter.prepare_reference(None,NS()).success
    assert adapter.reference == original and adapter.ground_reference_revision == 0
    assert adapter.arm_calls == [] and adapter.mode_calls == []


def test_preflight_frame_remains_fixed_after_arming_and_in_flight(adapter):
    adapter.reference_samples.extend(dict(stamp=48.9+i*.1,position=np.zeros(3),
        velocity=np.zeros(3),yaw=0.) for i in range(11))
    assert adapter.prepare_reference(None,NS()).success
    original = dict(adapter.reference)
    reference_adapter(adapter)
    adapter.pose['position'] = np.array([3.,4.,8.])
    advance_reference(adapter,50.2,3)
    adapter.tick()
    assert not adapter.reference_samples
    assert not adapter.prepare_reference(None,NS()).success
    assert adapter.reference == original and adapter.ground_reference_revision == 1


def test_explicit_start_requires_fresh_grounded_feedback_and_pre_stream(adapter):
    adapter.stream_start = 49.5
    response = adapter.start(None, NS())
    assert not response.success and adapter.arm_calls == [] and adapter.mode_calls == []
    adapter.stream_start = 48.
    response = adapter.start(None, NS())
    assert response.success and adapter.phase == 'arming'
    assert adapter.mode_calls == ['OFFBOARD'] and adapter.arm_calls == []
    assert not adapter.start(None, NS()).success
    adapter.fcu['mode'] = 'OFFBOARD'; adapter.mode_ack = True
    adapter.tick()
    assert adapter.arm_calls == [True]
    assert adapter.phase == 'arming'  # Command ACK is not proof of actual arming.
    adapter.fcu['armed'] = True; adapter.tick()
    assert adapter.phase == 'tracking'


def test_shared_start_guard_handles_missing_fcu_feedback(adapter):
    adapter.fcu = None
    response = adapter.start(None, NS())
    assert not response.success
    assert response.message == 'fresh_landed_EKF_reference_and_prestream_required'
    assert adapter.phase == 'standby' and adapter.mode_calls == [] and adapter.arm_calls == []


@pytest.mark.parametrize('missing_feedback', [False, True])
def test_shared_arming_guard_lands_before_accepting_armed_state(adapter, missing_feedback):
    adapter.phase = 'arming'; adapter.start_time = 39.9
    adapter.fcu.update(armed=True, mode='OFFBOARD'); adapter.extended['landed'] = False
    if missing_feedback:adapter.fcu = None
    adapter.tick()
    assert adapter.phase == 'landing' and adapter.reason == 'PX4_arming_timeout_or_feedback_lost'
    assert adapter.armed_time is None and True not in adapter.arm_calls


def test_shared_arming_guard_retries_only_an_unsent_arm_request(adapter):
    assert adapter.start(None, NS()).success
    adapter.fcu['mode'] = 'OFFBOARD'; adapter.mode_ack = True
    adapter.request_arm = lambda armed:adapter.arm_calls.append(armed) or len(adapter.arm_calls) > 1
    adapter.tick()
    assert not adapter.arm_requested and adapter.arm_calls == [True]
    adapter.tick(); adapter.tick()
    assert adapter.arm_requested and adapter.arm_calls == [True, True]
    assert adapter.phase == 'arming' and adapter.armed_time is None


def test_stale_trajectory_requests_px4_autonomous_landing(adapter):
    adapter.phase = 'tracking'; adapter.fcu.update(armed=True, mode='OFFBOARD')
    adapter.extended['landed'] = False; adapter.armed_time = 48.
    adapter.command = dict(stamp=49.5)
    adapter.tick()
    assert adapter.phase == 'landing' and adapter.reason == 'trajectory_setpoint_watchdog'
    assert 'AUTO.LAND' in adapter.mode_calls and True not in adapter.arm_calls


def test_stop_and_late_arming_never_restart_tracking(adapter):
    adapter.phase = 'arming'; adapter.arm_pending = object()
    adapter.stop(None, NS()); adapter.tick()
    assert adapter.phase == 'landing'
    adapter.arm_pending = None; adapter.tick()
    assert adapter.phase == 'landing'  # Old disarmed heartbeat predates Stop.
    adapter.now = lambda:51.; adapter.fcu['received'] = 50.9
    adapter.extended['received'] = 50.9
    adapter.pose['stamp'] = adapter.velocity['stamp'] = 50.99
    adapter.tick()
    assert adapter.phase == 'standby'
    adapter.fcu['armed'] = True; adapter.extended['landed'] = False
    adapter.tick()
    assert adapter.phase == 'landing' and 'AUTO.LAND' in adapter.mode_calls
    assert True not in adapter.arm_calls


def test_landing_keeps_uninterrupted_hold_stream_ready(adapter):
    adapter.phase = 'landing'
    adapter.tick()
    assert adapter.phase == 'standby' and adapter.stream_start == 48.
    assert adapter.ready(50.)


def test_short_future_feedback_tick_does_not_publish_or_erase_actual_stream_warmup(adapter):
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.publish_setpoint(50.)
    count=len(adapter.setpoints);adapter.pose['stamp']=50.001
    adapter.tick()
    assert len(adapter.setpoints)==count and not adapter.ready(50.)
    assert adapter.stream_start==48. and adapter.last_setpoint_sent==50.
    adapter.now=lambda:50.02;adapter.pose['stamp']=adapter.velocity['stamp']=50.01
    adapter.tick()
    assert adapter.stream_start==48. and adapter.ready(50.02)
    assert adapter.last_setpoint_sent==50.02


def test_real_setpoint_stream_gap_requires_new_prestream_warmup(adapter):
    adapter.publish_setpoint=type(adapter).publish_setpoint.__get__(adapter,type(adapter))
    adapter.publish_setpoint(50.)
    adapter.now=lambda:50.3;adapter.pose['stamp']=50.301
    adapter.tick()
    assert adapter.stream_start is None and adapter.last_setpoint_sent==50.
    adapter.now=lambda:50.32;adapter.pose['stamp']=adapter.velocity['stamp']=50.31
    adapter.tick()
    assert adapter.stream_start==50.32 and not adapter.ready(50.32)


def test_landing_completion_waits_for_heartbeat_after_last_control_ack(adapter):
    adapter.begin_land('user_stop'); adapter.last_control_ack = 50.5
    adapter.now = lambda:51.; adapter.fcu['received'] = 50.4
    adapter.extended['received'] = 50.9
    adapter.pose['stamp'] = adapter.velocity['stamp'] = 50.99
    adapter.tick()
    assert adapter.phase == 'landing'
    adapter.fcu['received'] = 50.9
    adapter.tick()
    assert adapter.phase == 'standby' and adapter.ready(51.)


def test_feedback_staleness_and_clock_rewind_remove_readiness(adapter):
    adapter.pose['stamp'] = 49.
    assert not adapter.ready(50.)
    adapter.pose['stamp'] = 49.99; adapter.last_now = 51.
    adapter.tick()
    assert adapter.clock_fault and not adapter.ready(50.)


@pytest.mark.parametrize('next_event', ['observed', 'retry', 'stale', 'stop', 'rejected', 'exception', 'new_while_pending'])
def test_native_home_landing_waits_for_feedback_without_hiding_faults(adapter, next_event):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.return_home_reached = True
    adapter.return_stage = 'landing'
    adapter.request_mode = type(adapter).request_mode.__get__(adapter, type(adapter))
    replies = []
    def send(request):
        assert request.custom_mode == 'AUTO.LAND'
        replies.append(Future())
        return replies[-1]
    adapter.mode_client.call_async = send
    def heartbeat(mode):
        adapter.receive_state(NS(connected=True, armed=True, mode=mode, system_status=3))

    adapter.begin_land('return_home_arrived')
    adapter.tick()
    assert len(replies) == 1
    if next_event == 'new_while_pending':
        heartbeat('OFFBOARD')
    if next_event == 'exception':
        replies[0].set_exception(RuntimeError('transport'))
    else:
        replies[0].set_result(NS(mode_sent=next_event != 'rejected'))
    if next_event in ('rejected', 'exception', 'new_while_pending'):
        adapter.tick()
        assert len(replies) == 2
        return
    for tick in range(1, 41):
        adapter.now = lambda: 50. + .02*tick
        adapter.tick()
    assert len(replies) == 1 and adapter.phase == 'landing'
    if next_event == 'stop':
        adapter.begin_land('user_stop')
    elif next_event == 'stale':
        adapter.fcu['received'] = 48.
    else:
        heartbeat('AUTO.LAND' if next_event == 'observed' else 'OFFBOARD')
    adapter.tick()
    assert len(replies) == (1 if next_event == 'observed' else 2)


@pytest.mark.parametrize('auto_disarm', [False, True])
def test_native_sitl_home_landing_waits_for_px4_disarm_with_fallback(adapter, auto_disarm):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.launch_home = np.zeros(3)
    adapter.return_home_reached = True
    adapter.return_stage = 'landing'
    adapter.begin_land('return_home_arrived')
    adapter.fcu['mode'] = 'AUTO.LAND'
    for now, on_ground in ((51., True), (52., False), (53., True), (55., True)):
        adapter.extended.update(landed=on_ground, landed_state=1 if on_ground else 2)
        advance_reference(adapter, now, 3)
        adapter.tick()
        assert not adapter.arm_calls
        assert adapter.phase == 'landing'
    adapter.fcu['armed'] = not auto_disarm
    advance_reference(adapter, 56.1, 3)
    adapter.tick()
    if auto_disarm:
        assert not adapter.arm_calls and adapter.return_stage == 'complete'
    else:
        assert adapter.arm_calls == [False] and adapter.phase == 'landing'


@pytest.mark.parametrize('fault', ['offline', 'old', 'future'])
def test_normal_touchdown_requires_current_heartbeat_before_disarm_fallback(adapter, fault):
    reference_adapter(adapter, 'stl_pacer_quad')
    adapter.return_home_reached = True
    adapter.return_stage = 'landing'
    adapter.fcu['mode'] = 'AUTO.LAND'
    adapter.extended.update(landed=True, landed_state=1)
    adapter.begin_land('return_home_arrived')
    assert not adapter.arm_calls
    adapter.tick()
    advance_reference(adapter, 53.2, 3)
    if fault == 'offline':
        adapter.fcu['connected'] = False
    else:
        adapter.fcu['received'] = 50. if fault == 'old' else 54.
    adapter.tick()
    assert not adapter.arm_calls and adapter.phase == 'landing'


def test_landing_waits_for_updated_fcu_state_before_repeating_disarm(adapter):
    del adapter.request_arm  # Exercise the actual asynchronous service wrapper.
    calls = []
    def send(request):
        calls.append(request.value)
        result = Future()
        result.set_result(NS(success=True, result=0))
        return result
    adapter.arm_client.call_async = send
    adapter.fcu['armed'] = True
    adapter.begin_land('user_stop')
    for _ in range(30):
        adapter.tick()
    assert calls == [False] and adapter.phase == 'landing'
    adapter.receive_state(NS(connected=True, armed=True, mode='AUTO.LAND', system_status=3))
    adapter.tick()
    assert calls == [False, False]
    adapter.now = lambda: 50.1
    adapter.receive_state(NS(connected=True, armed=False, mode='AUTO.LAND', system_status=3))
    adapter.tick()
    assert calls == [False, False] and adapter.phase == 'standby'


def test_actual_landed_state_is_preserved_and_ground_disarm_is_not_arming(adapter):
    adapter.receive_extended(NS(landed_state=2))
    assert adapter.extended['landed_state'] == 2 and not adapter.landed(50.)
    adapter.receive_extended(NS(landed_state=1)); adapter.fcu['armed'] = True
    adapter.begin_land('user_stop')
    assert adapter.arm_calls == [False]
    source = Path(mavros_adapter.__file__).read_text()
    assert 'landed_state=self.extended' in source
    assert '/gazebo/set_entity_state' not in source and '/gazebo/model_states' not in source
