"""Coordinate/frame and authored-scene contracts; no flight or hardware side effects."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pytest
from balloon_locator.gazebo_bridge import mission_estimate
from balloon_locator.gazebo_scene import GROUND_CAMERA_PROFILES,make_world


def sample():
    return dict(valid=True,frame_id='local_ned',measurement_stamp=4.,pose_source='tf',station_origin_world=[0.,0.,0.],
        north_yaw_world_rad=math.pi/2,ned=[-40.,0.,-10.],covariance=np.diag([.04,.01,.09]).tolist(),
        bbox=[620.,460.,40.,40.],image_size=[1280,960],camera_centered=True,alignment_error_deg=.01,
        calibration_revision='calibrated-sim',calibration_valid=True,measurement_wall_age=.1,
        camera_origin_world=[0.,0.,.8],camera_tf_stamp=4.,ground_truth_used=False)


@pytest.mark.parametrize('change',[{}, {'ground_truth_used':True}, {'ground_truth_used':0},
                                    {'ground_truth_used':'false'}, {'ground_truth_used':None},
                                    {'ground_truth_used':False,'lidar_used':True}])
def test_bridge_never_overwrites_unverified_sensor_source(change):
    status=sample()
    del status['ground_truth_used']
    status.update(change)
    with pytest.raises(ValueError,match='camera_only_source_unverified'):
        mission_estimate(status,4.1,3.)


def test_station_ned_is_transformed_to_world_before_px4_alignment():
    result=mission_estimate(sample(),4.1,3.)
    assert result['position']==[0.,-40.,10.]
    np.testing.assert_allclose(result['covariance'],np.diag([.01,.04,.09]))
    assert result['stamp']==4. and result['evidence']['estimator']=='balloon_locator'
    assert not result['evidence']['ground_truth_used']
    assert result['evidence']['camera_tf_stamp']==4.
    assert result['evidence']['target_is_static'] is True


def test_coarse_coordinate_requires_explicit_variance_limit_and_keeps_real_uncertainty():
    from copy import deepcopy
    status=sample();status['covariance']=np.diag([16.,.04,.09]).tolist()
    original=deepcopy(status)
    with pytest.raises(ValueError,match='balloon_coordinate_uncertainty'):
        mission_estimate(status,4.1,3.)
    with pytest.raises(ValueError,match='balloon_coordinate_uncertainty'):
        mission_estimate(status,4.1,3.,max_var=6.25)
    packet=mission_estimate(status,4.1,3.,max_var=25.,coarse_range_experiment=True)
    assert status==original
    np.testing.assert_allclose(packet['covariance'],np.diag([.04,16.,.09]))
    assert packet['maximum_position_std_m']==4.
    assert packet['coarse_range_experiment'] is packet['evidence']['coarse_range_experiment'] is True
    assert packet['coordinate_quality']==packet['evidence']['coordinate_quality']=='coarse_simulation_only'
    assert not packet['evidence']['ground_truth_used']
    normal=mission_estimate(sample(),4.1,3.)
    assert normal['coarse_range_experiment'] is False
    assert normal['coordinate_quality']=='standard_simulation'


@pytest.mark.parametrize('limit',[0.,-1.,float('nan'),float('inf'),True,None,'25'])
def test_invalid_bridge_variance_limit_cannot_disable_coordinate_guard(limit):
    with pytest.raises(ValueError,match='invalid_coordinate_variance_limit'):
        mission_estimate(sample(),4.1,3.,max_var=limit)


@pytest.mark.parametrize('coarse',[False,True])
def test_bridge_tick_uses_opt_in_cap_without_changing_covariance(coarse):
    import json,time,rclpy
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true',
                    '-p','coarse_range_experiment:='+str(coarse).lower()])
    node=None
    try:
        node=GazeboBridge();node.now=lambda:4.1
        node.started=True;node.start_stamp=3.;node.joints=[0.,0.];node.joint_stamp=4.
        node.status=sample();node.status['covariance']=np.diag([16.,.04,.09]).tolist()
        node.status_wall=time.monotonic();node.command=lambda position:None
        packets=[]
        node.estimate_pub=SimpleNamespace(publish=lambda msg:packets.append(json.loads(msg.data)))
        node.tick()
        assert packets[-1]['valid'] is coarse
        assert packets[-1]['coarse_range_experiment'] is coarse
        if coarse:
            np.testing.assert_allclose(packets[-1]['covariance'],np.diag([.04,16.,.09]))
            assert packets[-1]['maximum_position_std_m']==4.
        else:assert packets[-1]['reason']=='balloon_coordinate_uncertainty'
    finally:
        if node is not None:node.destroy_node()
        rclpy.shutdown()


def test_swaying_target_is_not_eligible_for_static_terminal_occlusion_exception():
    from balloon_locator.stl_mission import terminal_static_hold_allowed
    from test_stl_mission import scenario
    packet=mission_estimate(sample(),4.1,3.,target_is_static=False)
    assert packet['evidence']['target_is_static'] is False
    assert packet['position']==mission_estimate(sample(),4.1,3.)['position']
    state=scenario()
    assert terminal_static_hold_allowed(**state)
    state['locked']['evidence']=packet['evidence']
    assert not terminal_static_hold_allowed(**state)


@pytest.mark.parametrize('value',[None,0,1,'false'])
def test_target_motion_contract_requires_explicit_boolean(value):
    with pytest.raises(ValueError,match='target_is_static_must_be_boolean'):
        mission_estimate(sample(),4.1,3.,target_is_static=value)


@pytest.mark.parametrize('change',['stale','before_start','invalid','wrong_frame','frame_label','uncertain'])
def test_invalid_coordinate_cannot_reach_the_mission(change):
    status=sample();now=4.1;start=3.
    if change=='stale':now=5.
    if change=='before_start':start=4.05
    if change=='invalid':status['valid']=False
    if change=='wrong_frame':status['north_yaw_world_rad']=0.
    if change=='frame_label':status['frame_id']='flight_ned'
    if change=='uncertain':status['covariance']=(np.eye(3)*.3).tolist()
    with pytest.raises(ValueError):mission_estimate(status,now,start)


@pytest.mark.parametrize('placement,expected_position', [
    ({}, [10., 0., 4.]),
    (dict(range_m=40., height_m=10., azimuth_deg=-90.), [0., -40., 10.]),
])
@pytest.mark.parametrize('camera_profile', ['a8_mini_1080p','telephoto_reference'])
def test_world_has_one_balloon_at_requested_position_no_lidar_and_native_motors(placement, expected_position, camera_profile):
    from balloon_locator.runtime_paths import runtime_paths
    from balloon_locator.stl_airframe import build_model
    workspace=Path(__file__).resolve().parents[2]
    paths=runtime_paths(workspace);sim=workspace/'support/jol_sim'
    if not paths['px4_root'].is_dir() or not paths['px4_plugin_dir'].is_dir():
        pytest.skip('external PX4/Gazebo dependency build unavailable')
    profile=workspace/'balloon_locator/config/stl_pacer_quad.json'
    model,_=build_model(sim,paths['px4_root'],paths['px4_plugin_dir'],paths['px4_plugin_dir'],
        profile,workspace/'balloon_locator/meshes/stl_airframe')
    world=make_world(sim,paths['px4_root'],paths['px4_plugin_dir'],paths['px4_plugin_dir'],profile,
                     aircraft_model=model, camera_profile=camera_profile, **placement)
    root=ET.fromstring(world);target=root.find("world/model[@name='static_target']")
    physics = root.find("world/physics[@name='default_physics']")
    assert physics is not None and physics.get('type') == 'ode'
    assert float(physics.findtext('max_step_size')) == .001
    assert int(physics.findtext('real_time_update_rate')) == 1000
    np.testing.assert_allclose(np.fromstring(target.findtext('pose'),sep=' ')[:3],expected_position,atol=1e-10)
    assert float(target.findtext('link/visual/geometry/sphere/radius'))==.15
    assert not root.findall(".//plugin[@name='jol_mid360']")
    assert len(root.findall("world/model[@name='stl_pacer_quad']"))==1
    assert len([p for p in root.findall('.//plugin') if p.get('filename','').endswith('libgazebo_motor_model.so')])==4
    assert target.findtext('link/collision/surface/contact/collide_without_contact')=='true'
    sensor=root.find("world/model[@name='fixed_turret']/link[@name='gimbal_pitch']/sensor[@name='d435_rgb']")
    optics=GROUND_CAMERA_PROFILES[camera_profile]
    assert int(sensor.findtext('camera/image/width'))==optics['width']
    assert int(sensor.findtext('camera/image/height'))==optics['height']
    assert float(sensor.findtext('camera/horizontal_fov'))==pytest.approx(math.radians(optics['hfov_deg']))
    assert float(sensor.findtext('update_rate'))==optics['rate_hz']
    assert float(sensor.findtext('plugin/cx'))==(optics['width']-1)/2
    assert float(sensor.findtext('plugin/cy'))==(optics['height']-1)/2


@pytest.mark.parametrize('camera_profile', ['a8_mini_1080p','telephoto_reference'])
def test_gimbal_visual_servo_uses_received_intrinsics_not_old_telephoto_constant(camera_profile):
    from collections import deque
    from types import SimpleNamespace
    from sensor_msgs.msg import CameraInfo,Image
    from vision_msgs.msg import Detection2D,Detection2DArray
    from rclpy.time import Time
    from balloon_locator.gazebo_bridge import GazeboBridge
    optics=GROUND_CAMERA_PROFILES[camera_profile]
    fx=optics['width']/(2*math.tan(math.radians(optics['hfov_deg'])/2))
    cx,cy=(optics['width']-1)/2,(optics['height']-1)/2
    info=CameraInfo(width=optics['width'],height=optics['height'],distortion_model='plumb_bob')
    info.header.frame_id='optical';info.k=[fx,0.,cx,0.,fx,cy,0.,0.,1.]
    publisher=SimpleNamespace(publish=lambda msg:None)
    state=SimpleNamespace(now=lambda:10.,last_aiming_stamp=None,last_visual=None,images=[],
        image_receipts=deque(maxlen=12),last_annotation=None,display_after_stamp=0.,
        restoring=False,start_stamp=None,
        joints=[0.,0.],joint_stamp=9.9,track_yaw=None,track_pitch=None,camera_info=deque(maxlen=12),
        detection_pub=publisher,annotated_pub=publisher)
    message=Detection2DArray();message.header.frame_id='optical';message.header.stamp=Time(seconds=9.7).to_msg()
    det=Detection2D(id='opencv_observed');det.bbox.center.position.x=cx+32.;det.bbox.center.position.y=cy
    det.bbox.size_x=det.bbox.size_y=8.2;message.detections=[det]
    GazeboBridge.receive_aiming(state,message)
    assert state.track_yaw is None  # No nominal-K fallback before CameraInfo.
    info.header.stamp=Time(seconds=9.8).to_msg()
    GazeboBridge.receive_camera_info(state,info)
    message.header.stamp=info.header.stamp;GazeboBridge.receive_aiming(state,message)
    assert state.track_yaw is None  # CameraInfo alone cannot prove image dimensions.
    info.header.stamp=Time(seconds=9.9).to_msg();GazeboBridge.receive_camera_info(state,info)
    message.header.stamp=info.header.stamp
    original=Image(width=info.width,height=info.height,encoding='rgb8',step=info.width*3,
        data=bytes(info.width*info.height*3))
    original.header.frame_id='optical';original.header.stamp=message.header.stamp
    GazeboBridge.receive_image(state,original)
    # A newer calibration and then an older callback cannot overwrite the
    # matching exposure's K, even though both arrive before its detection.
    info.k=[fx*2,0.,cx,0.,fx*2,cy,0.,0.,1.]
    for stamp in (10.,9.85):
        info.header.stamp=Time(seconds=stamp).to_msg();GazeboBridge.receive_camera_info(state,info)
    GazeboBridge.receive_aiming(state,message)
    assert state.track_yaw==pytest.approx(-.65*math.atan2(32.,fx))
    assert state.track_pitch==0.
    info.k=[0.]*9;GazeboBridge.receive_camera_info(state,info)
    assert not state.camera_info


@pytest.mark.parametrize('mismatch',['width','height','frame','old','future','other_exposure'])
def test_visual_servo_rejects_camera_info_without_matching_image(mismatch):
    from collections import deque
    from types import SimpleNamespace
    from sensor_msgs.msg import CameraInfo,Image
    from vision_msgs.msg import Detection2D,Detection2DArray
    from rclpy.time import Time
    from balloon_locator.gazebo_bridge import GazeboBridge
    publisher=SimpleNamespace(publish=lambda msg:None)
    state=SimpleNamespace(now=lambda:10.,last_aiming_stamp=None,last_visual=None,images=[],
        image_receipts=deque(maxlen=12),last_annotation=None,display_after_stamp=0.,
        restoring=False,start_stamp=None,
        joints=[0.,0.],joint_stamp=9.9,track_yaw=None,track_pitch=None,camera_info=deque(maxlen=12),
        detection_pub=publisher,annotated_pub=publisher)
    info=CameraInfo(width=640,height=480,distortion_model='plumb_bob')
    info.header.frame_id='optical';info.header.stamp=Time(seconds=9.9).to_msg()
    info.k=[400.,0.,319.5,0.,400.,239.5,0.,0.,1.]
    image=Image(width=640,height=480,encoding='rgb8',step=1920,data=bytes(640*480*3))
    image.header.frame_id='optical';image.header.stamp=Time(seconds=9.9).to_msg()
    GazeboBridge.receive_image(state,image)
    if mismatch=='width':info.width=1280
    elif mismatch=='height':info.height=960
    elif mismatch=='frame':info.header.frame_id='another_camera'
    else:info.header.stamp=Time(seconds={'old':7.,'future':11.,'other_exposure':9.8}[mismatch]).to_msg()
    GazeboBridge.receive_camera_info(state,info)
    message=Detection2DArray();message.header=image.header
    det=Detection2D(id='opencv_observed');det.bbox.center.position.x=350.;det.bbox.center.position.y=239.5
    det.bbox.size_x=det.bbox.size_y=8.2;message.detections=[det]
    GazeboBridge.receive_aiming(state,message)
    assert state.track_yaw is None and state.track_pitch is None


def test_physical_nominal_small_target_cannot_average_away_common_range_error():
    from balloon_locator.geometry import focal_px,measurement_covariance
    from balloon_locator.static_estimator import StaticTargetEstimator
    optics=GROUND_CAMERA_PROFILES['a8_mini_1080p'];parameters=optics['locator']
    focal=focal_px(optics['width'],optics['hfov_deg'],1.)
    distance=math.hypot(40.,10.);diameter=.3*focal/distance;ray=np.array([1.,0.,0.])
    assert diameter==pytest.approx(8.17841466)
    common=measurement_covariance(ray,distance,diameter,focal,pixel_sigma_px=.25,
        diameter_rel_sigma=math.hypot(parameters['diameter_rel_sigma'],parameters['focal_rel_sigma']),
        angle_sigma_deg=parameters['angle_sigma_deg'])
    random=measurement_covariance(ray,distance,diameter,focal,pixel_sigma_px=parameters['pixel_sigma_px'],
        diameter_rel_sigma=0.,angle_sigma_deg=0.)+np.eye(3)*1e-10
    estimator=StaticTargetEstimator()
    for i in range(100):estimator.update(ray*distance,random,systematic_covariance=common,stamp=1.+i*.04)
    assert parameters['max_sigma_m']==.5
    assert estimator.sigma>2.45>parameters['max_sigma_m']


def test_delayed_start_response_cannot_undo_a_user_reset():
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    reset_state=SimpleNamespace(reset_generation=2,started=False,stage='resetting')
    GazeboBridge.started_after_reset(reset_state,SimpleNamespace(),1)
    assert not reset_state.started and reset_state.stage=='resetting'


def test_future_and_reordered_images_cannot_drive_gimbal_search_state():
    from types import SimpleNamespace
    from vision_msgs.msg import Detection2DArray
    from rclpy.time import Time
    from balloon_locator.gazebo_bridge import GazeboBridge
    packets=[]
    state=SimpleNamespace(now=lambda:10.,last_detection_stamp=None,last_visual=None,images=[],
        detection_pub=SimpleNamespace(publish=packets.append))
    message=Detection2DArray();message.header.stamp=Time(seconds=20.).to_msg()
    GazeboBridge.receive_detection(state,message)
    assert not packets and state.last_detection_stamp is None
    message.header.stamp=Time(seconds=9.9).to_msg()
    GazeboBridge.receive_detection(state,message)
    assert len(packets)==1
    message.header.stamp=Time(seconds=9.8).to_msg()
    GazeboBridge.receive_detection(state,message)
    assert len(packets)==1 and state.last_detection_stamp==pytest.approx(9.9)


@pytest.mark.parametrize('change',['uncalibrated','bad_bbox','bad_alignment','bad_origin','wall_stale'])
def test_unusable_camera_evidence_does_not_reach_flight_or_crash_ui(change):
    status=sample()
    if change=='uncalibrated':status['calibration_valid']=False
    if change=='bad_bbox':status['bbox'][2]=float('nan')
    if change=='bad_alignment':status['alignment_error_deg']=float('nan')
    if change=='bad_origin':status['camera_origin_world']=[0.,0.]
    if change=='wall_stale':status['measurement_wall_age']=1.
    with pytest.raises(ValueError):mission_estimate(status,4.1,3.)


def test_invalid_detection_is_not_visual_evidence_or_json_nan():
    import json
    from types import SimpleNamespace
    from vision_msgs.msg import Detection2D,Detection2DArray
    from rclpy.time import Time
    from balloon_locator.gazebo_bridge import GazeboBridge
    packets=[]
    state=SimpleNamespace(now=lambda:10.,last_detection_stamp=None,last_visual=None,images=[],
        detection_pub=SimpleNamespace(publish=packets.append))
    message=Detection2DArray();message.header.stamp=Time(seconds=9.9).to_msg()
    det=Detection2D();det.bbox.size_x=float('nan');det.bbox.size_y=40.
    message.detections=[det]
    GazeboBridge.receive_detection(state,message)
    assert state.last_visual is None
    assert json.loads(packets[-1].data)['detections']==[]


def test_truncated_image_is_discarded_before_overlay_reshape():
    from types import SimpleNamespace
    from sensor_msgs.msg import Image
    from balloon_locator.gazebo_bridge import GazeboBridge
    published=[];state=SimpleNamespace(images=[],annotated_pub=SimpleNamespace(publish=published.append))
    image=Image(width=2,height=2,encoding='rgb8',step=6,data=[0]*9)
    GazeboBridge.receive_image(state,image)
    assert not state.images and not published


@pytest.fixture
def display_bridge(monkeypatch):
    from collections import deque
    from types import SimpleNamespace
    from sensor_msgs.msg import Image
    from vision_msgs.msg import Detection2D, Detection2DArray
    from rclpy.time import Time
    from balloon_locator import gazebo_bridge
    clock=SimpleNamespace(sim=10.,wall=100.)
    monkeypatch.setattr(gazebo_bridge.time,'monotonic',lambda:clock.wall)
    frames=[];packets=[]
    state=SimpleNamespace(now=lambda:clock.sim,images=deque(maxlen=12),last_detection_stamp=None,
        image_receipts=deque(maxlen=12),last_annotation=None,display_after_stamp=0.,
        restoring=False,start_stamp=None,annotated_pub=SimpleNamespace(publish=frames.append),
        detection_pub=SimpleNamespace(publish=packets.append))
    def image(stamp,value=0):
        msg=Image(width=20,height=20,encoding='bgr8',step=60,data=bytes([value])*1200)
        msg.header.frame_id='ground_optical';msg.header.stamp=Time(seconds=stamp).to_msg()
        return msg
    def detect(source,empty=False):
        box=Detection2D();box.bbox.center.position.x=box.bbox.center.position.y=10.
        box.bbox.size_x=box.bbox.size_y=6.
        gazebo_bridge.GazeboBridge.receive_detection(state,
            Detection2DArray(header=source.header,detections=[] if empty else [box]))
    return state,clock,frames,packets,image,detect


def test_display_keeps_same_exposure_annotation_between_detection_results(display_bridge):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,_,image,detect=display_bridge
    original=image(10.,11);GazeboBridge.receive_image(state,original);detect(original)
    annotated=frames[-1]
    assert annotated.header==original.header and annotated.data!=original.data
    assert bytes(original.data)==bytes([11])*1200
    clock.sim=10.07;clock.wall=100.07
    newer=image(10.07,22);GazeboBridge.receive_image(state,newer)
    assert len(frames)==2 and frames[-1] is annotated
    detect(newer)
    assert len(frames)==3 and frames[-1].header==newer.header
    assert frames[-1].data[0]==22  # Box belongs to the new exposure, not a carried image.


def test_empty_detection_immediately_replaces_previous_box(display_bridge):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,_,image,detect=display_bridge
    original=image(10.);GazeboBridge.receive_image(state,original);detect(original)
    clock.sim=10.07;clock.wall=100.07
    clear=image(10.07,22);GazeboBridge.receive_image(state,clear);detect(clear,empty=True)
    assert frames[-1].header==clear.header and frames[-1].data==clear.data
    assert state.last_annotation is None


def test_empty_results_never_hold_or_republish_unmarked_frames(display_bridge):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,packets,image,detect=display_bridge
    for i in range(4):
        clock.sim,clock.wall=10.+i*.04,100.+i*.04
        frame=image(clock.sim,i)
        GazeboBridge.receive_image(state,frame)
        assert frames[-1] is frame
        detect(frame,empty=True)
    assert len(frames)==len(packets)==4


def test_delayed_empty_result_clears_box_with_newest_raw_frame(display_bridge):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,_,image,detect=display_bridge
    first=image(10.);GazeboBridge.receive_image(state,first);detect(first)
    older=image(10.04);newest=image(10.08)
    for current in (older,newest):
        clock.sim+=.04;clock.wall+=.04
        GazeboBridge.receive_image(state,current)
    detect(older,empty=True)
    assert frames[-1] is newest and state.last_annotation is None


def test_padded_rgb_overlay_keeps_original_message_intact(display_bridge):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,_,frames,_,image,detect=display_bridge
    original=image(10.)
    original.encoding='rgb8';original.step=62
    raw=(bytes([9,19,29])*20+b'xx')*20
    original.data=raw
    GazeboBridge.receive_image(state,original);detect(original)
    result=frames[-1]
    assert result.header==original.header and bytes(original.data)==raw
    assert result.encoding=='bgr8' and result.step==60
    assert bytes(result.data[:3])==bytes([29,19,9])


@pytest.mark.parametrize('expiry',['source','wall'])
def test_detector_silence_restores_unannotated_live_video(display_bridge,expiry):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,_,image,detect=display_bridge
    original=image(10.);GazeboBridge.receive_image(state,original);detect(original)
    clock.sim=10.3 if expiry=='source' else 10.07
    clock.wall=100.3 if expiry=='wall' else 100.07
    current=image(clock.sim,22);GazeboBridge.receive_image(state,current)
    assert frames[-1] is current and frames[-1].data==current.data
    assert state.last_annotation is None


@pytest.mark.parametrize('delay',['source','wall_while_paused'])
def test_delayed_detection_does_not_rewind_live_video_or_change_metric_packet(display_bridge,delay):
    import json
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,packets,image,detect=display_bridge
    old=image(10.);GazeboBridge.receive_image(state,old)
    clock.sim=10.3 if delay=='source' else 10.07;clock.wall=100.3
    current=image(clock.sim,22);GazeboBridge.receive_image(state,current);detect(old)
    assert frames[-1] is current and len(frames)==2
    assert len(json.loads(packets[-1].data)['detections'])==1


@pytest.mark.parametrize('event',['reset','start','clock_rollback'])
def test_display_reset_clears_overlay_and_cannot_replay_pre_reset_box(display_bridge,event):
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,clock,frames,_,image,detect=display_bridge
    original=image(10.);GazeboBridge.receive_image(state,original);detect(original)
    pending=image(10.03);GazeboBridge.receive_image(state,pending)
    state.reset_generation=0;state.pending_reset=None;state.status={};state.reason='waiting'
    state._clear_aiming=lambda:None
    state.reset_client=SimpleNamespace(service_is_ready=lambda:False)
    clock.sim=10.05;clock.wall=100.05
    if event=='reset':
        GazeboBridge.reset(state,None,SimpleNamespace())
    elif event=='start':
        future=SimpleNamespace(exception=lambda:None,result=lambda:SimpleNamespace(success=True))
        GazeboBridge.started_after_reset(state,future,0)
    else:
        clock.sim=1.;state.last_clock=10.;state.auto_start=False
        state.target_is_static=True;state.camera_info=[];state.joints=None;state.joint_stamp=None
        state.status_wall=100.;state.stage='waiting_start'
        state.estimate_pub=state.status_pub=SimpleNamespace(publish=lambda msg:None)
        GazeboBridge.tick(state)
    assert state.last_annotation is None
    current=image(clock.sim,22);GazeboBridge.receive_image(state,current)
    detect(pending)
    assert frames[-1] is current


def test_status_queue_delay_counts_toward_measurement_wall_age():
    with pytest.raises(ValueError,match='wall_stale'):
        mission_estimate(sample(),4.1,3.,status_age=.75)


@pytest.mark.parametrize('tf_stamp',[None,1.1,4.1,float('nan')])
def test_mission_requires_actual_exposure_time_tf_evidence(tf_stamp):
    status=sample();status['camera_tf_stamp']=tf_stamp
    with pytest.raises(ValueError,match='camera_tf'):
        mission_estimate(status,4.1,3.)


def test_bridge_tf_origin_matches_static_rig_rotation_center():
    from runpy import run_path
    from types import SimpleNamespace
    from builtin_interfaces.msg import Time
    from balloon_locator.gazebo_bridge import GazeboBridge

    share = Path(__file__).resolve().parents[2] / 'support/jol_sim'
    factory = run_path(str(share/'launch/sim.launch.py'))['static_sensor_rig']
    rig = ET.fromstring(factory(share, 0, camera_only=True))
    sent = []
    state = SimpleNamespace(gimbal_tf_br=SimpleNamespace(sendTransform=sent.append))
    GazeboBridge._broadcast_gimbal_tf(state, .5, -.2, Time(sec=4))
    translation = sent[0].transform.translation
    center = rig.findtext("link[@name='gimbal_yaw']/pose")
    assert [translation.x, translation.y, translation.z] == list(map(float, center.split()[:3]))


def test_tick_does_not_refresh_timestamp_of_old_gimbal_feedback():
    import time
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    broadcasts=[]
    publisher=SimpleNamespace(publish=lambda msg:None)
    state=SimpleNamespace(now=lambda:4.1,last_clock=4.,auto_start=False,started=False,target_is_static=True,
        restoring=False,joints=[0.,0.],joint_stamp=4.,status={},status_wall=time.monotonic(),
        stage='waiting_start',reason='waiting_for_acquisition_start',command=lambda position:None,
        _broadcast_gimbal_tf=lambda *args:broadcasts.append(args),
        estimate_pub=publisher,status_pub=publisher)
    GazeboBridge.tick(state)
    assert not broadcasts


def test_search_can_find_right_side_target_without_truth_and_stale_joints_cannot_drive():
    import time
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    commands=[];publisher=SimpleNamespace(publish=lambda msg:None)
    state=SimpleNamespace(now=lambda:1.,last_clock=1.,auto_start=False,started=True,target_is_static=True,
        start_stamp=1.,restoring=False,joints=[-.36,-.14],joint_stamp=1.,status={},status_wall=time.monotonic(),
        last_visual=None,track_yaw=None,track_pitch=None,search_yaw=-.36,search_pitch=-.14,search_yaw_speed=.3,
        stage='camera_search',reason='searching',command=commands.append,estimate_pub=publisher,status_pub=publisher)
    for stamp in np.arange(1.,23.,.1):
        state.now=lambda:float(stamp);state.joint_stamp=float(stamp)
        GazeboBridge.tick(state)
    yaw,pitch=np.asarray(commands).T
    assert yaw.min()<-3. and yaw.max()>3.
    assert np.all(np.abs(pitch)<=math.pi/6)
    # Generic search sees the requested right-side, 40 m / 10 m marker;
    # neither the bridge state nor the search receives the marker position.
    elevation=math.atan2(10.-.760,40.-.145)
    assert np.any((np.abs(yaw+math.pi/2)<math.radians(5.))
        & (np.abs(pitch+elevation)<math.radians(4.)))
    count=len(commands);state.now=lambda:24.
    GazeboBridge.tick(state)
    assert len(commands)==count


@pytest.fixture
def aiming_bridge():
    from collections import deque
    from types import SimpleNamespace
    from sensor_msgs.msg import CameraInfo, Image
    from rclpy.time import Time
    from vision_msgs.msg import Detection2D, Detection2DArray
    from balloon_locator.gazebo_bridge import GazeboBridge
    packets=[];publisher=SimpleNamespace(publish=lambda message:None)
    state=SimpleNamespace(now=lambda:10.,last_detection_stamp=None,last_aiming_stamp=None,
        image_receipts=deque(maxlen=12),last_annotation=None,display_after_stamp=0.,
        restoring=False,start_stamp=None,target_is_static=True,
        last_visual=None,last_servo_stamp=None,images=deque(maxlen=12),camera_info=deque(maxlen=12),
        joints=[0.,0.],joint_stamp=9.9,track_yaw=None,track_pitch=None,
        reason='searching',
        detection_pub=SimpleNamespace(publish=packets.append),annotated_pub=publisher)
    state._clear_aiming=lambda:GazeboBridge._clear_aiming(state)
    image=Image(width=640,height=480,encoding='rgb8',step=1920,data=bytes(640*480*3))
    image.header.frame_id='ground_optical';image.header.stamp=Time(seconds=9.9).to_msg()
    info=CameraInfo(header=image.header,width=640,height=480,distortion_model='plumb_bob',
        k=[400.,0.,319.5,0.,400.,239.5,0.,0.,1.])
    GazeboBridge.receive_image(state,image);GazeboBridge.receive_camera_info(state,info)
    det=Detection2D(id='yolo_observed');det.bbox.center.position.x=351.5;det.bbox.center.position.y=239.5
    det.bbox.size_x=det.bbox.size_y=5.
    message=Detection2DArray(header=image.header,detections=[det])
    return state,message,packets


@pytest.mark.parametrize('metric_first',[False,True])
def test_small_visual_observation_aims_without_creating_metric_detection(aiming_bridge,metric_first):
    import json
    from vision_msgs.msg import Detection2DArray
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,message,packets=aiming_bridge
    empty=Detection2DArray(header=message.header)
    if metric_first:GazeboBridge.receive_detection(state,empty)
    GazeboBridge.receive_aiming(state,message)
    if not metric_first:GazeboBridge.receive_detection(state,empty)
    assert state.track_yaw==pytest.approx(-.65*math.atan2(32.,400.))
    assert state.last_servo_stamp==pytest.approx(9.9)
    assert len(packets)==1 and json.loads(packets[0].data)['detections']==[]


def test_metric_detection_never_updates_visual_servo_state(aiming_bridge):
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,message,packets=aiming_bridge
    GazeboBridge.receive_detection(state,message)
    assert len(packets)==1
    assert state.track_yaw is state.track_pitch is state.last_visual is state.last_aiming_stamp is None


@pytest.mark.parametrize('fault',['empty','multiple','predicted','tracked','unknown_id','nan','outside','zero_size'])
def test_unusable_ground_aiming_clears_lock(aiming_bridge,fault):
    from copy import deepcopy
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,message,_=aiming_bridge
    state.track_yaw=.2;state.track_pitch=.1;state.last_visual=state.last_servo_stamp=9.8
    if fault=='empty':message.detections=[]
    elif fault=='multiple':message.detections.append(deepcopy(message.detections[0]))
    elif fault in ('predicted','tracked','unknown_id'):
        message.detections[0].id={'predicted':'yolo_predicted','tracked':'yolo_tracked','unknown_id':''}[fault]
    elif fault=='nan':message.detections[0].bbox.center.position.x=float('nan')
    elif fault=='outside':message.detections[0].bbox.center.position.x=639.
    else:message.detections[0].bbox.size_x=0.
    GazeboBridge.receive_aiming(state,message)
    assert state.track_yaw is state.track_pitch is state.last_visual is state.last_servo_stamp is None


@pytest.mark.parametrize('fault',['foreign_frame','foreign_empty','no_image','no_info','stale','future','duplicate','reordered'])
def test_unmatched_aiming_cannot_own_stamp_or_clear_existing_ground_lock(aiming_bridge,fault):
    from copy import deepcopy
    from rclpy.time import Time
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,message,_=aiming_bridge
    state.track_yaw=.2;state.track_pitch=.1;state.last_visual=state.last_servo_stamp=9.8
    state.last_aiming_stamp=9_800_000_000
    message=deepcopy(message)
    if fault.startswith('foreign'):
        message.header.frame_id='onboard_optical'
        if fault=='foreign_empty':message.detections=[]
    elif fault=='no_image':state.images.clear()
    elif fault=='no_info':state.camera_info.clear()
    elif fault in ('duplicate','reordered'):
        state.last_aiming_stamp=9_900_000_000 if fault=='duplicate' else 9_950_000_000
    else:message.header.stamp=Time(seconds=9. if fault=='stale' else 11.).to_msg()
    previous_stamp=state.last_aiming_stamp
    GazeboBridge.receive_aiming(state,message)
    assert state.last_aiming_stamp==previous_stamp
    assert (state.track_yaw,state.track_pitch,state.last_servo_stamp)==(.2,.1,9.8)


@pytest.mark.parametrize('event',['reset','start','clock_rollback'])
def test_sim_reset_discards_aiming_and_old_camera_evidence(aiming_bridge,event):
    import time
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,_,_=aiming_bridge
    state.track_yaw=.2;state.track_pitch=.1;state.last_visual=state.last_servo_stamp=9.9
    state.last_aiming_stamp=9_900_000_000;state.reset_generation=0;state.pending_reset=None
    state.reset_client=SimpleNamespace(service_is_ready=lambda:False)
    if event=='reset':GazeboBridge.reset(state,None,SimpleNamespace())
    elif event=='start':
        future=SimpleNamespace(exception=lambda:None,result=lambda:SimpleNamespace(success=True))
        GazeboBridge.started_after_reset(state,future,0)
    else:
        state.last_clock=11.;state.auto_start=False;state.restoring=False
        state.status_wall=time.monotonic();state.joint_stamp=None
        publisher=SimpleNamespace(publish=lambda message:None)
        state.command=lambda position:None;state.estimate_pub=state.status_pub=publisher
        GazeboBridge.tick(state)
        assert not state.images and not state.camera_info
    assert state.last_aiming_stamp is state.last_visual is state.last_servo_stamp is None
    assert state.track_yaw is state.track_pitch is None


@pytest.mark.parametrize('coarse',[False,True])
def test_sim_nodes_subscribe_to_aiming_separately_from_metric_detections(coarse):
    import rclpy
    from balloon_locator.gazebo_bridge import GazeboBridge
    from balloon_locator.sensor_sim_observer import SensorObserver
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true','-p','target_is_static:=false',
                    '-p','coarse_range_experiment:='+str(coarse).lower()])
    nodes=[]
    try:
        nodes.append(GazeboBridge())
        assert '/gimbal/cmd_rate' not in {sub.topic_name for sub in nodes[0].subscriptions}
        assert nodes[0].target_is_static is False
        assert nodes[0].coarse_range_experiment is coarse
        nodes.append(SensorObserver(dict(seed=1,camera_profile='test',target_world=[1.,2.,3.])))
        for node in nodes:
            topics={sub.topic_name for sub in node.subscriptions}
            assert {'/balloon/aiming_target','/balloon/detections'} <= topics
            assert ('/jol/ground_truth' in topics) == isinstance(node, SensorObserver)
    finally:
        for node in reversed(nodes):node.destroy_node()
        rclpy.shutdown()


def test_expired_aiming_does_not_keep_commanding_old_lock(aiming_bridge):
    import time
    from types import SimpleNamespace
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,message,_=aiming_bridge
    GazeboBridge.receive_aiming(state,message)
    old_target=[state.track_yaw,state.track_pitch]
    commands=[];publisher=SimpleNamespace(publish=lambda msg:None)
    state.now=lambda:10.6
    state.last_clock=10.5;state.auto_start=False;state.started=True
    state.start_stamp=9.;state.restoring=False;state.joint_stamp=10.6
    state.status={};state.status_wall=time.monotonic();state.stage='visual_centering'
    state.search_yaw=-.36;state.search_pitch=-.14;state.search_yaw_speed=.3
    state.command=commands.append;state.estimate_pub=state.status_pub=publisher
    GazeboBridge.tick(state)
    assert commands and commands[-1]!=old_target


@pytest.mark.parametrize('event',['reset','start'])
def test_delayed_prestart_aiming_cannot_reacquire_reset_lock(aiming_bridge,event):
    from types import SimpleNamespace
    from rclpy.time import Time
    from balloon_locator.gazebo_bridge import GazeboBridge
    state,message,_=aiming_bridge
    state.reset_generation=0;state.pending_reset=None
    state.reset_client=SimpleNamespace(service_is_ready=lambda:False)
    if event=='reset':GazeboBridge.reset(state,None,SimpleNamespace())
    else:
        future=SimpleNamespace(exception=lambda:None,result=lambda:SimpleNamespace(success=True))
        GazeboBridge.started_after_reset(state,future,0)
    GazeboBridge.receive_aiming(state,message)  # Image and K still match this old exposure.
    assert state.last_aiming_stamp is state.last_servo_stamp is state.track_yaw is None
    if event=='start':
        state.now=lambda:10.1;state.joint_stamp=10.1
        message.header.stamp=Time(seconds=10.01).to_msg()  # Shared with the cached source image.
        state.camera_info[0].update(stamp=10.01,stamp_ns=10_010_000_000)
        GazeboBridge.receive_aiming(state,message)
        assert state.last_aiming_stamp==10_010_000_000 and state.track_yaw is not None
