"""Direct launch defaults and consistency checks for the simulation presets."""
import inspect
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
from launch import LaunchContext


LAUNCH = Path(__file__).parents[1] / 'launch/gazebo.launch.py'


@pytest.mark.parametrize('transparency', ['0.0', '0.84'])
def test_exterior_view_ignores_old_cutaway_launch_override(tmp_path, monkeypatch, transparency):
    from launch.actions import ExecuteProcess
    from launch.utilities import perform_substitutions
    launch = run_path(str(LAUNCH))
    context = LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity, 'default_value'):
            context.launch_configurations[entity.name] = ''.join(s.perform(context) for s in entity.default_value)
    assert context.launch_configurations['camera_profile']=='a8_mini_720p'
    context.launch_configurations.update(static_output=str(tmp_path), airframe_transparency=transparency)
    # Generate the real world without preparing or starting a flight controller.
    monkeypatch.setitem(launch['setup'].__globals__, 'start_stl_mavros', lambda *args, **kwargs: [])
    messages = []
    monkeypatch.setitem(launch['setup'].__globals__, 'LogInfo', lambda msg: messages.append(msg))
    actions = launch['setup'](context)
    server = next(action for action in actions if type(action) is ExecuteProcess
                  and perform_substitutions(context, action.cmd[0]) == 'gzserver')
    cmd = [perform_substitutions(context, arg) for arg in server.cmd]
    assert str(tmp_path/'balloon.world') in cmd and 'libgazebo_ros_init.so' in cmd
    assert 'libgazebo_ros_factory.so' not in cmd
    world_hash = hashlib.sha256((tmp_path/'balloon.world').read_bytes()).hexdigest()
    assert any('world_sha256='+world_hash in msg for msg in messages)
    assert Path(context.launch_configurations['physics_profile_path']).name == 'stl_pacer_quad.json'
    model = ET.parse(tmp_path / 'balloon.world').getroot().find("world/model[@name='stl_pacer_quad']")
    assert model is not None
    shells = [v for v in model.iter('visual') if v.find('transparency') is not None]
    assert len(shells) == 8
    assert all(float(v.findtext('transparency')) == 0.0 for v in shells)


def test_onboard_mount_tf_uses_model_pose_and_ekf_body_frame():
    from launch.utilities import perform_substitutions
    from scipy.spatial.transform import Rotation
    context=LaunchContext()
    report={'onboard_camera':{'optical_position_body_m':[0.,0.,.1997],
                              'frame_name':'jol/onboard_camera_optical'}}
    node=run_path(str(LAUNCH))['onboard_camera_transform'](report)
    command=[]
    for arg in node.cmd[1:]:
        item=perform_substitutions(context,arg)
        if item=='--ros-args':break
        command.append(item)
    def value(flag):return command[command.index(flag)+1]
    assert value('--frame-id')=='jol/observer_body'
    assert value('--child-frame-id')=='jol/onboard_camera_optical'
    assert float(value('--z'))==pytest.approx(.1997)
    rotation=Rotation.from_euler('xyz',[float(value('--roll')),float(value('--pitch')),float(value('--yaw'))])
    np.testing.assert_allclose(rotation.as_matrix(),np.eye(3),atol=1e-12)


@pytest.mark.parametrize('key,value', [
    ('scenario', 'multi'), ('flight_backend', 'native'), ('aircraft_type', 'iris_proxy'),
])
def test_incompatible_model_or_controller_fails_before_launch(key, value):
    context = LaunchContext()
    context.launch_configurations.update(scenario='static_flight', flight_backend='mavros',
                                        aircraft_type='stl_pacer_quad')
    context.launch_configurations[key] = value
    with pytest.raises(ValueError, match='balloon_gazebo_requires_' + key):
        run_path(str(LAUNCH))['setup'](context)


def test_default_path_keeps_3m_c2_takeoff_and_crosses_sensor_gate():
    from jol_perception.static_flight_core import build_static_plan
    from jol_perception.observation_path import sample_plan

    description = run_path(str(LAUNCH))['generate_launch_description']()
    context = LaunchContext()
    defaults = {entity.name: ''.join(s.perform(context) for s in entity.default_value)
                for entity in description.entities if hasattr(entity, 'default_value')}
    assert defaults['mode'] == 'mission' and defaults['experimental_tailsitter'] == 'false'
    assert [float(defaults[k]) for k in ('target_range','target_height','target_azimuth')] == [40.,10.,-90.]
    assert defaults['physics_profile_path'] == ''
    from ament_index_python.packages import get_package_share_directory
    profile_path=Path(get_package_share_directory('balloon_locator'))/'config/stl_pacer_quad.json'
    profile = json.loads(profile_path.read_text())
    # Delay the route turn past the Classic EKF's early in-air yaw reset.
    from balloon_locator.stl_runtime import multicopter_profile
    adapter_profile = multicopter_profile(profile_path, keep_flight_parameters=True)
    assert adapter_profile['flight_parameters']['heading_turn_min_height_m'] == 3.0
    options = {k: v for k, v in profile['flight_parameters'].items()
               if k in inspect.signature(build_static_plan).parameters}
    plan = build_static_plan(profile['home_world'], [0., -40., 10.],
                             vertical_handle=float(defaults['vertical_handle']), **options)
    takeoff, curve = plan['segments']
    join = takeoff['duration_s']
    left, right = sample_plan(plan, join - 1e-6), sample_plan(plan, join + 1e-6)
    for field in ('position', 'velocity', 'acceleration'):
        np.testing.assert_allclose(left[field], right[field], atol=2e-5)
    assert left['velocity'][2] == pytest.approx(profile['flight_parameters']['takeoff_join_speed'],abs=2e-5)
    np.testing.assert_allclose(np.array(curve['control_points'])[0] - plan['home'], [0., 0., 3.])
    points = np.array(curve['control_points'])
    u = plan['gate']['cubic_parameter_at_center']
    crossing = (1-u)**3*points[0]+3*(1-u)**2*u*points[1]+3*(1-u)*u*u*points[2]+u**3*points[3]
    np.testing.assert_allclose(crossing, [0.,-40.,10.], atol=1e-9)
    assert np.linalg.norm(np.array(plan['goal'])-[0.,-40.,10.]) == pytest.approx(5.)
    assert plan['gate']['crossing_policy'] == 'forward_measured_segment_plane_intersection_with_body_margin'
    assert plan['motion_validation']['passed']


@pytest.mark.parametrize('mode,experimental,native', [
    ('pymav','false',False),('mission','true',False),('mission','false',True),
    ('pymav','true',True),('vision_center','false',False)])
def test_controller_and_physics_mismatch_rejected(monkeypatch,mode,experimental,native):
    launch = run_path(str(LAUNCH))
    context = LaunchContext()
    context.launch_configurations.update(scenario='static_flight',flight_backend='mavros',
        aircraft_type='stl_pacer_quad',mode=mode,experimental_tailsitter=experimental,
        physics_profile_path='/explicit/profile.json')
    monkeypatch.setitem(launch['setup'].__globals__,'load_profile',lambda path:{'native_vtol':native})
    with pytest.raises(ValueError):
        launch['setup'](context)


@pytest.mark.parametrize('mode,experimental,filename', [
    ('mission','false','stl_pacer_quad.json'),
    ('mission','true','stl_pacer_tailsitter.json'),
    ('pymav','true','stl_pacer_quad.json')])
@pytest.mark.parametrize('explicit', [False,True])
def test_profile_selection_reaches_matching_model_without_starting_processes(
        tmp_path,monkeypatch,mode,experimental,filename,explicit):
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    selected=str(tmp_path/'custom profile.json') if explicit else ''
    context.launch_configurations.update(static_output=str(tmp_path),mode=mode,
        experimental_tailsitter=experimental,physics_profile_path=selected)
    native=filename=='stl_pacer_tailsitter.json'
    monkeypatch.setitem(launch['setup'].__globals__,'load_profile',lambda path:{'native_vtol':native})
    captured={}
    def model(*args,**kwargs):
        captured.update(path=args[4],experimental=kwargs['experimental_tailsitter'])
        raise RuntimeError('model_reached_without_execution')
    monkeypatch.setitem(launch['setup'].__globals__,'build_model',model)
    with pytest.raises(RuntimeError,match='model_reached_without_execution'):
        launch['setup'](context)
    assert captured['experimental'] is (experimental=='true')
    assert captured['path']==context.launch_configurations['physics_profile_path']
    assert captured['path']==selected if explicit else Path(captured['path']).name==filename
    assert not (tmp_path/'balloon.world').exists()


@pytest.mark.parametrize('flight,limits', [({},(65.,20.)),
    ({'horizontal_limit_m':250.,'height_limit_m':40.},(250.,40.))])
def test_adapter_envelope_uses_selected_profile_with_mc_defaults(tmp_path,monkeypatch,flight,limits):
    launch=run_path(str(LAUNCH));context=LaunchContext()
    binary=tmp_path/'px4';binary.touch()
    (tmp_path/'build/px4_sitl_default/etc').mkdir(parents=True)
    context.launch_configurations.update(px4_root=str(tmp_path),px4_binary=str(binary),
        static_output=str(tmp_path),physics_profile_path='/chosen/profile.json')
    nodes=[]
    monkeypatch.setitem(launch['start_stl_mavros'].__globals__,'Node',lambda **kwargs:nodes.append(kwargs) or kwargs)
    report=dict(px4_parameters={'SYS_AUTOSTART':1001},px4_sim_model='test',home_world=[0.,0.,0.],home_yaw_world=0.)
    launch['start_stl_mavros'](context,report,tmp_path,
        {'prepare_px4_parameter_overrides':lambda etc,*args:etc},lambda node:node,flight=flight)
    params=next(node for node in nodes if node['executable']=='stl_mavros_adapter')['parameters'][0]
    assert (params['horizontal_limit_m'],params['height_limit_m'])==limits


@pytest.mark.parametrize('auto_launch',[False,True])
def test_random_patrol_world_preserves_sampled_center_and_sway(tmp_path, monkeypatch,auto_launch):
    from balloon_locator.sensor_sim_scene import sample_target
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    context.launch_configurations.update(static_output=str(tmp_path),random_target='true',target_seed='11',
        patrol_mode='true',patrol_auto_launch=str(auto_launch).lower(),ui='true',sway_amplitude='.5',sway_period='3')
    monkeypatch.setitem(launch['setup'].__globals__,'start_stl_mavros',lambda *args,**kwargs:[])
    nodes=[]
    original_node=launch['setup'].__globals__['Node']
    def node(**kwargs):
        nodes.append(kwargs)
        return original_node(**kwargs)
    monkeypatch.setitem(launch['setup'].__globals__,'Node',node)
    launch['setup'](context)
    truth=sample_target(seed=11)
    world=ET.parse(tmp_path/'balloon.world').getroot().find('world')
    target=world.find("model[@name='static_target']")
    np.testing.assert_allclose(np.fromstring(target.findtext('pose'),sep=' ')[:3],truth['target_world'])
    assert target.findtext('link/visual/material/diffuse')=='1 0 0 1'
    plugin=world.find("plugin[@name='jol_scenario']")
    assert float(plugin.findtext('sway_amplitude'))==.5
    assert int(plugin.findtext('sway_seed'))==11
    rig=world.find("model[@name='fixed_turret']")
    assert float(rig.findtext("joint[@name='gimbal_pitch_joint']/axis/limit/lower"))==pytest.approx(-np.pi/2)
    assert float(rig.findtext("plugin[@name='jol_gimbal']/pitch_max"))==pytest.approx(np.pi/2)
    bridge=next(n for n in nodes if n.get('executable')=='gazebo_bridge')['parameters'][0]
    assert bridge['search_raster'] is True and bridge['gimbal_pitch_limit_deg']==90.
    assert bridge['target_is_static'] is False
    assert bridge['auto_start'] is auto_launch  # Explicit automatic mode also starts with a visible UI.
    mission=next(n for n in nodes if n.get('executable')=='stl_static_flight')['parameters'][0]
    assert mission['patrol_auto_launch'] is auto_launch and mission['patrol_mode'] is True
    locator=next(n for n in nodes if n.get('executable')=='balloon_locator_node')['parameters'][0]
    assert locator['require_camera_info'] is True and locator['max_sigma_m']==.5
    lens=rig.findtext("link[@name='gimbal_pitch']/sensor[@name='d435_rgb']/pose")
    assert locator['camera_mount_xyz']==list(map(float,lens.split()[:3]))
    # Truth is scene/evaluation metadata, never a mission/estimator input.
    placement={'target_world','target_seed','target_range','target_azimuth','target_height','ground_truth'}
    assert not {'vision_center_node','detection_viewer_node','gimbal_tracker_node'} & {
        node.get('executable') for node in nodes}
    for node_config in nodes:
        if node_config.get('executable') in ('balloon_detector_node','balloon_locator_node',
                'gazebo_bridge','stl_static_flight'):
            parameters=node_config['parameters'][0]
            assert placement.isdisjoint(parameters)
            assert not any(callable(value) for value in parameters.values())
    onboard=next(n for n in nodes if n.get('name')=='onboard_detector_node')
    assert ('/balloon/aiming_target','/balloon/onboard/aiming_target') in onboard['remappings']


def test_random_patrol_requires_standard_mission_before_authoring(tmp_path):
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    context.launch_configurations.update(static_output=str(tmp_path),random_target='true',
        mode='pymav',experimental_tailsitter='true')
    with pytest.raises(ValueError,match='random_patrol_requires_standard_mission'):
        launch['setup'](context)
    assert not (tmp_path/'balloon.world').exists()


@pytest.mark.parametrize('mode,experimental,patrol',[
    ('mission','false','false'),('pymav','true','true')])
def test_automatic_launch_requires_standard_patrol_mode(tmp_path,mode,experimental,patrol):
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    assert context.launch_configurations['patrol_auto_launch']=='false'
    context.launch_configurations.update(static_output=str(tmp_path),patrol_auto_launch='true',
        patrol_mode=patrol,mode=mode,experimental_tailsitter=experimental)
    with pytest.raises(ValueError,match='patrol_auto_launch_requires_standard_patrol'):
        launch['setup'](context)
    assert not (tmp_path/'balloon.world').exists()


def test_yolo_launch_uses_explicit_interpreter_and_keeps_onboard_aiming_separate(tmp_path,monkeypatch):
    import sys
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    weights=tmp_path/'local.pt';weights.write_bytes(b'configuration-only; never loaded')
    context.launch_configurations.update(static_output=str(tmp_path),detector_backend='yolo_opencv',
        yolo_model_path=str(weights),yolo_class_id='0',yolo_device='0',yolo_acquisition_tiles='true',yolo_batch_rois='true',
        detector_python=sys.executable)
    monkeypatch.setitem(launch['setup'].__globals__,'start_stl_mavros',lambda *args,**kwargs:[])
    nodes=[];original=launch['setup'].__globals__['Node']
    def capture(**kwargs):
        nodes.append(kwargs)
        return original(**kwargs)
    monkeypatch.setitem(launch['setup'].__globals__,'Node',capture)
    launch['setup'](context)
    detector=next(n for n in nodes if n.get('executable')=='balloon_detector_node' and 'name' not in n)
    import shlex
    assert shlex.split(detector['prefix'])==[sys.executable]
    parameters=detector['parameters'][0]
    assert parameters['detector_backend']=='yolo_opencv' and parameters['yolo_device']=='0'
    assert parameters['yolo_model_path']==str(weights) and parameters['yolo_class_id']==0
    assert parameters['yolo_acquisition_tiles'] is True
    assert parameters['yolo_batch_rois'] is True
    # Compare parsed settings without opening a camera or loading the model.
    from balloon_locator.balloon_detector_node import DETECTOR_CONFIGURATION_PARAMETERS, PARAMS
    from balloon_locator.usb_balloon_tracker import arguments
    usb = arguments(['--detector-backend','yolo_opencv','--yolo-model-path',str(weights),
                     '--yolo-class-id','0','--yolo-device','0','--yolo-batch-rois'])
    simulated = {**PARAMS, **parameters}
    assert {k:simulated[k] for k in DETECTOR_CONFIGURATION_PARAMETERS} == {
        k:getattr(usb,k) for k in DETECTOR_CONFIGURATION_PARAMETERS}
    ui=next(n for n in nodes if n.get('executable')=='stl_experiment_ui')
    assert ui['parameters'][0]['mirror_view'] is False
    assert parameters['hsv_ranges']==[0,120,70,10,255,255,170,120,70,180,255,255]
    onboard=next(n for n in nodes if n.get('name')=='onboard_detector_node')
    assert 'prefix' not in onboard and 'detector_backend' not in onboard['parameters'][0]
    assert onboard['parameters'][0]['require_output_subscriber'] is True
    assert not parameters.get('require_output_subscriber',False)
    assert ('/balloon/aiming_target','/balloon/onboard/aiming_target') in onboard['remappings']


def test_coarse_range_is_explicit_1080p_simulation_policy(tmp_path,monkeypatch):
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    context.launch_configurations.update(static_output=str(tmp_path),patrol_mode='true',
        coarse_range_experiment='true',camera_profile='a8_mini_1080p')
    monkeypatch.setitem(launch['setup'].__globals__,'start_stl_mavros',lambda *args,**kwargs:[])
    nodes=[];original=launch['setup'].__globals__['Node']
    def capture(**kwargs):
        nodes.append(kwargs)
        return original(**kwargs)
    monkeypatch.setitem(launch['setup'].__globals__,'Node',capture)
    launch['setup'](context)
    locator=next(n for n in nodes if n.get('executable')=='balloon_locator_node')['parameters'][0]
    assert locator['min_diameter_px']==6. and locator['max_sigma_m']==5.
    assert locator['pixel_sigma_px']==1. and locator['diameter_rel_sigma']==.05
    for executable in ('gazebo_bridge','stl_static_flight'):
        params=next(n for n in nodes if n.get('executable')==executable)['parameters'][0]
        assert params['coarse_range_experiment'] is True


@pytest.mark.parametrize('profile,patrol,mode,experimental',[
    ('a8_mini_720p','true','mission','false'),
    ('telephoto_reference','true','mission','false'),
    ('a8_mini_1080p','false','mission','false'),
    ('a8_mini_1080p','false','pymav','true')])
def test_coarse_range_refuses_other_optics_or_controller_before_world_creation(tmp_path,profile,patrol,mode,experimental):
    launch=run_path(str(LAUNCH));context=LaunchContext()
    for entity in launch['generate_launch_description']().entities:
        if hasattr(entity,'default_value'):
            context.launch_configurations[entity.name]=''.join(s.perform(context) for s in entity.default_value)
    assert context.launch_configurations['coarse_range_experiment']=='false'
    context.launch_configurations.update(static_output=str(tmp_path),coarse_range_experiment='true',
        camera_profile=profile,patrol_mode=patrol,mode=mode,experimental_tailsitter=experimental)
    with pytest.raises(ValueError,match='coarse_range_requires_standard_1080p_patrol'):
        launch['setup'](context)
    assert not (tmp_path/'balloon.world').exists()
