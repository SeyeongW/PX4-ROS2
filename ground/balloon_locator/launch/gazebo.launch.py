"""Self-contained camera-only STL/PX4 simulation; no SIYI hardware IO."""
import hashlib
import json
import math
import os
import shlex
import tempfile
from pathlib import Path
from runpy import run_path
from ament_index_python.packages import get_package_prefix,get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument,ExecuteProcess,LogInfo,OpaqueFunction,SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from balloon_locator.balloon_detector import RED_HSV_RANGES
from balloon_locator.gazebo_scene import GROUND_CAMERA_PROFILES, OPTICAL_MOUNT_XYZ_M, make_world
from balloon_locator.detector_backend import validate_backend_configuration
from balloon_locator.sensor_sim_scene import sample_target,validate_sway
from balloon_locator.stl_airframe import build_model,load_profile
from balloon_locator.runtime_paths import runtime_paths


def onboard_camera_transform(report):
    """Mount calibration only; the existing MAVROS adapter supplies the EKF body TF."""
    camera=report['onboard_camera']
    xyz=camera['optical_position_body_m']
    return Node(package='tf2_ros',executable='static_transform_publisher',
        name='onboard_camera_mount',output='screen',parameters=[{'use_sim_time':True}],
        arguments=['--x',str(xyz[0]),'--y',str(xyz[1]),'--z',str(xyz[2]),
                   '--roll','0','--pitch','0','--yaw','0',
                   '--frame-id','jol/observer_body','--child-frame-id',camera['frame_name']])


def start_stl_mavros(context,report,perception,existing,watch,*,flight,mavros_enabled=True):
    """One model report supplies both Gazebo physics and the MC rotor allocation."""
    value=lambda key:LaunchConfiguration(key).perform(context)
    root=Path(value('px4_root')).resolve();binary=Path(value('px4_binary')).resolve()
    etc=root/'build/px4_sitl_default/etc'
    if not binary.is_file() or not etc.is_dir():raise ValueError('Local PX4 SITL build required')
    rootfs=Path(tempfile.mkdtemp(prefix='px4_rootfs_',dir=value('static_output')))
    autostart=str(report['px4_parameters']['SYS_AUTOSTART'])
    sim_model=report['px4_sim_model']
    etc=existing['prepare_px4_parameter_overrides'](etc,rootfs,autostart+'_'+sim_model,report['px4_parameters'])
    px4=ExecuteProcess(cmd=[str(binary),'-d',str(etc)],cwd=str(rootfs),output='screen',
        additional_env={'PX4_SIM_MODEL':sim_model,'PX4_SYS_AUTOSTART':autostart})
    if not mavros_enabled:
        return [watch(px4),px4]
    # MAVROS 2 creates its own /mavros UAS namespace inside the container.
    mavros=Node(package='mavros',executable='mavros_node',namespace='',output='screen',
        parameters=[str(perception/'config/mavros_sitl.yaml')])
    adapter=Node(package='balloon_locator',executable='stl_mavros_adapter',output='screen',parameters=[{
        'use_sim_time':True,'home_world':report['home_world'],'home_yaw_world':report['home_yaw_world'],
        'horizontal_limit_m':flight.get('horizontal_limit_m',65.),'height_limit_m':flight.get('height_limit_m',20.),
        'aircraft_type':'stl_pacer_quad','physics_profile_path':value('physics_profile_path')}])
    return [*[watch(p) for p in (px4,mavros,adapter)],px4,mavros,adapter]


def setup(context):
    value=lambda key:LaunchConfiguration(key).perform(context)
    enabled=lambda key:value(key).lower() in ('true','1','yes')
    for key,expected in (('scenario','static_flight'),('flight_backend','mavros')):
        if value(key)!=expected:
            raise ValueError(f'balloon_gazebo_requires_{key}={expected}')
    aircraft=value('aircraft_type')
    if aircraft != 'stl_pacer_quad':
        raise ValueError('balloon_gazebo_requires_aircraft_type=stl_pacer_quad (legacy VTOL assets are not bundled)')
    mode=value('mode')
    experimental=value('experimental_tailsitter').lower() in ('true','1','yes')
    if mode not in ('mission','pymav'):
        raise ValueError('sensor_racing_requires_mission_or_explicit_experimental_pymav')
    if mode=='pymav' and not experimental:
        raise ValueError('pymav_requires_experimental_tailsitter_true')
    if not value('physics_profile_path'):
        filename='stl_pacer_tailsitter.json' if mode=='mission' and experimental else 'stl_pacer_quad.json'
        context.launch_configurations['physics_profile_path']=str(Path(get_package_share_directory('balloon_locator'))/'config'/filename)
    profile=load_profile(value('physics_profile_path'))
    native_vtol=profile.get('native_vtol') is True
    if mode=='mission' and experimental!=native_vtol:
        raise ValueError('mission_experimental_tailsitter_requires_matching_native_vtol_profile')
    if native_vtol and mode!='mission':
        raise ValueError('native_vtol_profile_requires_mission')
    random_target=enabled('random_target');patrol=enabled('patrol_mode')
    coarse_range=enabled('coarse_range_experiment')
    if coarse_range and (mode!='mission' or not patrol or value('camera_profile')!='a8_mini_1080p'):
        raise ValueError('coarse_range_requires_standard_1080p_patrol')
    auto_launch=enabled('patrol_auto_launch')
    if auto_launch and (not patrol or mode!='mission'):
        raise ValueError('patrol_auto_launch_requires_standard_patrol')
    sway_amplitude=float(value('sway_amplitude'));sway_period=float(value('sway_period'))
    validate_sway(sway_amplitude,sway_period)
    if (random_target or patrol or sway_amplitude>0) and mode!='mission':
        raise ValueError('random_patrol_requires_standard_mission')
    placement=sample_target(seed=int(value('target_seed')) if value('target_seed') else None,
        radius_m=float(value('target_radius')),height_min_m=float(value('target_height_min')),
        height_max_m=float(value('target_height_max'))) if random_target else None
    detection={name:value(name) for name in ('detector_backend','yolo_model_path','yolo_device')}
    detection.update(yolo_class_id=int(value('yolo_class_id')),yolo_imgsz=int(value('yolo_imgsz')),
        yolo_confidence=float(value('yolo_confidence')),
        yolo_color_candidate_rois=enabled('yolo_color_candidate_rois'),
        yolo_acquisition_tiles=enabled('yolo_acquisition_tiles'),yolo_batch_rois=enabled('yolo_batch_rois'))
    validate_backend_configuration(detection['detector_backend'],**{k:detection[k] for k in
        ('yolo_model_path','yolo_class_id','yolo_confidence','yolo_imgsz','yolo_device')})
    python=value('detector_python')
    if python and (not Path(python).is_file() or not os.access(python,os.X_OK)):
        raise ValueError('detector_python_must_be_an_executable_file')
    detector_prefix={'prefix':shlex.quote(python)} if python else {}
    red_balloon=bool(random_target or patrol or detection['detector_backend']=='yolo_opencv')
    hsv=list(RED_HSV_RANGES) if red_balloon else [3,100,70,28,255,255]
    camera_profile=value('camera_profile')
    if camera_profile not in GROUND_CAMERA_PROFILES:raise ValueError('unknown_ground_camera_profile')
    optics=GROUND_CAMERA_PROFILES[camera_profile]
    locator_policy=dict(optics['locator'])
    if coarse_range:locator_policy.update(min_diameter_px=6.,max_sigma_m=5.)
    sim=Path(get_package_share_directory('jol_sim'));perception=Path(get_package_share_directory('jol_perception'))
    if not value('static_output') or not Path(value('static_output')).is_absolute():
        raise ValueError('Use tools/run_gazebo.sh for private temporary output, or set absolute static_output explicitly')
    output=Path(value('static_output'));output.mkdir(parents=True,exist_ok=True)
    local=Path(get_package_share_directory('balloon_locator'))
    # Old cutaway command lines must not expose the interior in experiment view.
    model,report=build_model(sim,value('px4_root'),value('px4_plugin_dir'),value('px4_aero_plugin_dir'),
        value('physics_profile_path'),local/'meshes/stl_airframe',
        shell_transparency=0.0,experimental_tailsitter=experimental)
    world=make_world(sim,value('px4_root'),value('px4_plugin_dir'),value('px4_aero_plugin_dir'),value('physics_profile_path'),
        range_m=float(value('target_range')),height_m=float(value('target_height')),
        azimuth_deg=placement['azimuth_deg'] if placement else float(value('target_azimuth')),
        aircraft_model=model,camera_profile=camera_profile,
        target_world=placement['target_world'] if placement else None,red_balloon=red_balloon,patrol_mode=patrol,
        sway_amplitude_m=sway_amplitude,sway_period_sec=sway_period,
        sway_seed=placement['seed'] if placement else 0)
    world_path=output/'balloon.world';world_path.write_text(world,encoding='utf-8')
    clock_path=output/'clock.yaml';clock_path.write_text(json.dumps({'/gazebo':{'ros__parameters':{'publish_rate':100.}}}))
    existing=run_path(str(perception/'launch/monitor.launch.py'))
    watch=run_path(str(sim/'launch/required_process.py'))['watch_required_process']
    # All entities are already in balloon.world. Only ROS initialization and /clock are needed.
    server=ExecuteProcess(cmd=['gzserver','--verbose','--lockstep','--seed','360',str(world_path),
        '-s','libgazebo_ros_init.so','--ros-args','--params-file',str(clock_path),'--'],output='screen')
    detector=Node(package='balloon_locator',executable='balloon_detector_node',output='screen',**detector_prefix,parameters=[{
        'use_sim_time':True,'process_scale':1.0,'hsv_ranges':hsv,**detection}],
        remappings=[('/camera/image_raw','/jol/camera/image_raw')])
    locator=Node(package='balloon_locator',executable='balloon_locator_node',output='screen',parameters=[{
        'use_sim_time':True,'pose_source':'tf','fixed_frame':'world','camera_info_topic':'/jol/camera/camera_info',
        'calibration_valid':True,'require_camera_info':True,'balloon_diameter_m':0.3,**locator_policy,'min_samples':3,
        'image_width':float(optics['width']),'image_height':float(optics['height']),
        'hfov_deg_at_1x':optics['hfov_deg'],
        'max_measurement_age_sec':2.0,'center_tolerance_deg':2.5,'forget':0.88,'min_gate_samples':8,
        'camera_mount_parent':'',
        'camera_mount_child':'',
        'camera_mount_xyz':list(OPTICAL_MOUNT_XYZ_M),
        'camera_mount_rpy':[-math.pi/2,0.,-math.pi/2]}])
    auto_start=auto_launch or value('ui').lower() not in ('true','1','yes')
    vfov=math.degrees(2*math.atan(math.tan(math.radians(optics['hfov_deg']/2))*optics['height']/optics['width']))
    bridge=Node(package='balloon_locator',executable='gazebo_bridge',output='screen',parameters=[{
        'use_sim_time':True,'auto_start':auto_start,'target_is_static':sway_amplitude==0.,
        'coarse_range_experiment':coarse_range,
        'search_raster':patrol,'search_vertical_fov_deg':vfov,'gimbal_pitch_limit_deg':90. if patrol else 30.}])
    flight=profile['flight_parameters']
    mission=Node(package='balloon_locator',executable='stl_static_flight',output='screen',parameters=[{
        'use_sim_time':True,'output_dir':str(output/'mission'),'scene_file':str(perception/'config/static_flight_scene.json'),
        'flight_backend':'mavros','aircraft_type':aircraft,'physics_profile_path':value('physics_profile_path'),
        'target_source':'camera_monocular_size','takeoff_height':3.,'vertical_handle':float(value('vertical_handle')),
        'patrol_mode':patrol,'patrol_auto_launch':auto_launch,'coarse_range_experiment':coarse_range,**flight}])
    onboard_detector=Node(package='balloon_locator',executable='balloon_detector_node',
        name='onboard_detector_node',output='screen',parameters=[{
        'use_sim_time':True,'process_scale':1.0,
        'require_output_subscriber':mode=='mission',
        'hsv_ranges':hsv,
        'min_diameter_px':3.0}],
        remappings=[('/camera/image_raw','/jol/onboard_camera/image_raw'),
                    ('/balloon/detections','/balloon/onboard/detections'),
                    ('/balloon/aiming_target','/balloon/onboard/aiming_target')])
    ui=Node(package='balloon_locator',executable='stl_experiment_ui',output='screen',condition=IfCondition(LaunchConfiguration('ui')),
        parameters=[{'use_sim_time':True,'static_flight_mode':True,'auto_record':False,'mirror_view':False,
                     'record_dir':str(output/'ui')}])
    rviz=Node(package='rviz2',executable='rviz2',output='screen',condition=IfCondition(LaunchConfiguration('rviz')),
        arguments=['-d',str(perception/'config/static_flight.rviz')],parameters=[{'use_sim_time':True}])
    # GazeboBridge가 관절 위치를 직접 발행한다. 속도 명령 노드는 실물 짐벌 전용이다.
    watched=[server,detector,locator,bridge]
    if mode=='pymav':
        tgt_range=float(value('target_range'));tgt_az=math.radians(float(value('target_azimuth')));tgt_h=float(value('target_height'))
        target_world=[tgt_range*math.cos(tgt_az),tgt_range*math.sin(tgt_az),tgt_h]
        hover_alt=min(tgt_h-2.0,5.0) if tgt_h>4.0 else tgt_h*0.5
        workspace_root=os.environ.get('BALLOON_WORKSPACE_ROOT','')
        fly_script=Path(workspace_root)/'tools/tailsitter_guidance.py' if workspace_root else None
        fly_to_target=ExecuteProcess(
            cmd=['python3',str(fly_script)],output='screen',
            additional_env={
                'FLY_TARGET_X':str(target_world[0]),'FLY_TARGET_Y':str(target_world[1]),
                'FLY_TARGET_Z':str(target_world[2]),'FLY_HOVER_ALT':str(hover_alt),
                'FLY_STARTUP_DELAY':'15','PYTHONUNBUFFERED':'1',
                'FLY_EXPERIMENTAL_TAILSITTER':'1' if experimental else '0',
            }) if fly_script and fly_script.is_file() else None
        detection_viewer=Node(package='balloon_locator',executable='detection_viewer_node',output='screen',parameters=[{
            'use_sim_time':True,'simulation_mode':True,
            'simulation_approval_file':'/tmp/balloon_launch_approved'}])
        watched.append(onboard_detector)
        ground_nodes=watched+[detection_viewer]+([fly_to_target] if fly_to_target else [])
    else:
        watched.extend([mission,onboard_detector])
        ground_nodes=watched+[onboard_camera_transform(report)]
    return [LogInfo(msg=f'Balloon locator mode={mode}, camera_profile={camera_profile}: '
        f"{optics['width']}x{optics['height']}, HFOV {optics['hfov_deg']} deg, {optics['rate_hz']} Hz. "
        'Ideal Gazebo rendering; hardware distortion, codec, exposure and latency are unmeasured.'),
        LogInfo(msg=f"SITL 모델 입력 {report['vehicle_kind']} {report['total_mass_kg']:g}kg "
            f"{Path(report['physics_profile_path']).name} profile_sha256={report['profile_sha256']} "
            f"stl_sha256={report['stl_sha256']} world_sha256={hashlib.sha256(world.encode('utf-8')).hexdigest()}"),
        *([LogInfo(msg='COARSE RANGE EXPERIMENT: 1080p, minimum6px, position sigma<=5m; '
            'original covariance retained, 3s settling, radial tolerance1..5m/transverse1m; '
            'contact accuracy NOT validated, fresh-loss/FC/envelope guards unchanged.')]
          if coarse_range else []),
        *([LogInfo(msg='RANDOM_FLIGHT_SCENARIO '+json.dumps(dict(placement,
            sway_amplitude_m=sway_amplitude,sway_period_sec=sway_period,
            yaw_policy='virtual_continuous_360_not_A8_hardware',patrol_enabled=patrol),allow_nan=False))]
          if placement else []),
        *([LogInfo(msg='EXPERIMENTAL: PX4 native tailsitter transition mission; unmeasured aerodynamics, hardware/contact unvalidated.'
            if native_vtol else 'EXPERIMENTAL: legacy pymav tailsitter controller; unmeasured aerodynamics, hardware/contact unvalidated.')]
          if experimental else []),
        *([LogInfo(msg='SITL IMU 전송 플러그인 ' + report['mavlink_interface_path']),
           LogInfo(msg='SITL 자력계 플러그인 ' + str(report.get('magnetometer_plugin_path') or '미확인'))]
          if native_vtol else []),
        *([LogInfo(msg='Exterior view: ignoring legacy airframe_transparency; the black shell hides internal parts.')]
          if float(value('airframe_transparency'))!=0.0 else []),
        SetEnvironmentVariable('GAZEBO_PLUGIN_PATH',str(Path(get_package_prefix('jol_sim'))/'lib')+os.pathsep+os.environ.get('GAZEBO_PLUGIN_PATH','/opt/ros/humble/lib')),
        *start_stl_mavros(context,report,perception,existing,watch,flight=flight,mavros_enabled=mode=='mission'),
        *[watch(node) for node in watched],
        *ground_nodes,ui,rviz,
        ExecuteProcess(cmd=['gzclient'],output='screen',condition=IfCondition(LaunchConfiguration('gui')))]


def generate_launch_description():
    paths=runtime_paths()
    defaults=dict(gui='true',ui='true',rviz='true',mode='mission',experimental_tailsitter='false',camera_profile='a8_mini_720p',
        target_range='40.0',target_height='10.0',target_azimuth='-90.0',
        random_target='false',target_seed='',target_radius='50.',target_height_min='5.',target_height_max='20.',
        patrol_mode='false',patrol_auto_launch='false',coarse_range_experiment='false',sway_amplitude='0.',sway_period='3.',
        detector_backend='opencv',detector_python='',yolo_model_path='',yolo_class_id='-1',
        yolo_confidence='.5',yolo_imgsz='640',yolo_device='cpu',yolo_color_candidate_rois='true',
        yolo_acquisition_tiles='false',yolo_batch_rois='false',
        vertical_handle='4.0',airframe_transparency='0.0',scenario='static_flight',flight_backend='mavros',aircraft_type='stl_pacer_quad',
        static_output=os.environ.get('BALLOON_RUNTIME_DIR',''),px4_root=str(paths['px4_root']),
        px4_binary=str(paths['px4_binary']),
        physics_profile_path='',
        px4_plugin_dir=str(paths['px4_plugin_dir']),
        px4_aero_plugin_dir=str(paths['px4_aero_plugin_dir']))
    return LaunchDescription([*[DeclareLaunchArgument(k,default_value=v) for k,v in defaults.items()],OpaqueFunction(function=setup)])
