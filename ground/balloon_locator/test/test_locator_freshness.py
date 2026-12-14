"""Real locator methods: measured exposure time, TF, calibration and expiry."""
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped,Vector3Stamped
from sensor_msgs.msg import CameraInfo
from vision_msgs.msg import Detection2D,Detection2DArray

from balloon_locator.balloon_locator_node import BalloonLocatorNode


def test_composed_profile_parameters_override_global_ros_arguments_and_are_immutable():
    rclpy.init(args=['--ros-args','-p','pose_source:=tf','-p','base_heading_deg:=90.'])
    node=BalloonLocatorNode(parameter_overrides=[
        Parameter('field_profile_revision',value='profile-content-hash'),
        Parameter('base_heading_deg',value=17.),Parameter('pose_source',value='gimbal')])
    statuses=[]
    node.pub_status=SimpleNamespace(publish=lambda msg:statuses.append(json.loads(msg.data)))
    try:
        assert node.pose_source=='gimbal' and node.value('base_heading_deg')==17.
        node._publish()
        assert statuses[-1]['field_profile_revision']=='profile-content-hash'
        assert statuses[-1]['calibration_revision'] is None
        assert statuses[-1]['calibration_valid'] is False
        for name,value in [('base_heading_deg',42.),('calibration_valid',True),('field_profile_revision','other')]:
            result=node.set_parameters([Parameter(name,value=value)])[0]
            assert not result.successful and result.reason=='field_profile_requires_restart'
    finally:
        node.destroy_node();rclpy.shutdown()


@pytest.fixture
def locator():
    rclpy.init(args=['--ros-args','-p','use_sim_time:=true','-p','pose_source:=tf',
        '-p','calibration_valid:=true','-p','diameter_rel_sigma:=0.0',
        '-p','focal_rel_sigma:=0.0','-p','pixel_sigma_px:=0.5'])
    node=BalloonLocatorNode();points=[];statuses=[]
    node.pub_pt=SimpleNamespace(publish=points.append)
    node.pub_est=SimpleNamespace(publish=lambda msg:None)
    node.pub_status=SimpleNamespace(publish=lambda msg:statuses.append(json.loads(msg.data)))
    info=CameraInfo();info.header.frame_id='optical';info.width=1280;info.height=960
    info.k=[6000.,0.,639.5,0.,6000.,479.5,0.,0.,1.];info.d=[0.]*5;info.distortion_model='plumb_bob'
    node._on_info(info)
    tf=TransformStamped();tf.header.frame_id='world';tf.child_frame_id='optical'
    tf.transform.rotation.w=1.;tf.transform.translation.x=1.;tf.transform.translation.z=2.
    node.tf.set_transform_static(tf,'fixture')
    try:yield node,points,statuses
    finally:node.destroy_node();rclpy.shutdown()


def feed(node,stamp,diameter=45.):
    node.get_clock().set_ros_time_override(Time(nanoseconds=round(stamp*1e9)))
    msg=Detection2DArray();msg.header.frame_id='optical';msg.header.stamp=Time(nanoseconds=round(stamp*1e9)).to_msg()
    det=Detection2D();det.bbox.center.position.x=639.5;det.bbox.center.position.y=479.5
    det.bbox.size_x=det.bbox.size_y=diameter;msg.detections=[det]
    node._on_det(msg);node._process_pending();node._publish()
    return msg


def test_exposure_tf_to_station_ned_and_expiration_keep_source_time(locator):
    node,points,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert statuses[-1]['valid']
    assert statuses[-1]['measurement_stamp']==pytest.approx(2.2)
    assert statuses[-1]['camera_tf_stamp']==pytest.approx(2.2)
    np.testing.assert_allclose(statuses[-1]['ned'],[0.,1.,-2.-np.hypot(40.,.15)],atol=1e-6)
    assert points[-1].header.stamp==Time(nanoseconds=2200000000).to_msg()
    assert statuses[-1]['camera_centered'] and statuses[-1]['ground_truth_used'] is False
    count=len(points)
    node.get_clock().set_ros_time_override(Time(nanoseconds=3200000000));node._publish()
    assert len(points)==count and not statuses[-1]['valid']
    assert statuses[-1]['reason']=='measurement_stale'
    assert statuses[-1]['measurement_stamp']==pytest.approx(2.2)


def test_each_locator_observation_reuses_only_its_own_nine_inverse_inputs(locator, monkeypatch):
    from balloon_locator import balloon_locator_node as module
    node, _, _ = locator
    node.set_parameters([Parameter(name, value=value) for name, value in {
        'pixel_sigma_px': 1., 'diameter_rel_sigma': .05, 'focal_rel_sigma': .01,
        'diameter_bias_sigma_px': .25}.items()])
    original = module.sphere_optical_position
    calls = []
    def counted(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(module, 'sphere_optical_position', counted)
    for index, stamp in enumerate((2., 2.1), start=1):
        feed(node, stamp)
        assert node.measurement['stamp'] == stamp
        assert len(calls) == 9 * index
        assert len(set(calls[-9:])) == 9
    # Identical pixels at a new timestamp still get a fresh local cache.
    assert calls[:9] == calls[9:]


def test_wall_stale_clock_pause_and_calibration_loss_are_invalid(locator):
    node,points,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    node.measurement['received']=time.monotonic()-2.
    node._publish();assert not statuses[-1]['valid']
    node.set_parameters([Parameter('calibration_valid',value=False)])
    node._publish();assert not statuses[-1]['valid'] and statuses[-1]['reason']=='calibration_not_confirmed'


def test_explicit_reset_discards_camera_and_pose_evidence_before_same_calibration_returns(locator):
    from std_srvs.srv import Trigger
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):message=feed(node,stamp)
    old_info=dict(node.info)
    node.att.append((2.2,0.,0.,0.))
    node.get_clock().set_ros_time_override(Time(seconds=2.25))
    response=node._on_reset(Trigger.Request(),Trigger.Response())
    assert response.success and node.est.n==0
    assert node.info is None and not node.info_stamps and not node.att
    assert node.measurement is None and node.pending is None and node.revision is None
    assert node.last_seen_stamp is None and node.last_published_stamp is None
    # Same optics cannot revive the old exposure, even if it was queued by DDS.
    stale_info=CameraInfo(width=old_info['width'],height=old_info['height'],k=old_info['k'],
                          d=old_info['d'],distortion_model=old_info['distortion_model'])
    stale_info.header=message.header
    node._on_info(stale_info);node._on_det(message)
    node._process_pending();node._publish()
    assert node.est.n==0 and node.info is None and not statuses[-1]['valid']
    stale_info.header.stamp=Time(seconds=2.3).to_msg()
    node.get_clock().set_ros_time_override(Time(seconds=2.3));node._on_info(stale_info)
    feed(node,2.3)
    assert node.est.n==1 and not statuses[-1]['valid']


def test_old_and_future_detections_cannot_refresh_measurement(locator):
    node,points,statuses=locator
    msg=feed(node,2.)
    node._on_det(msg)
    assert node.skipped['stale']==1
    msg.header.stamp=Time(nanoseconds=3000000000).to_msg()
    node._on_det(msg)
    assert node.skipped['stale']==2
    assert node.measurement['stamp']==2.


def test_calibration_reconfirmation_requires_new_measurements(locator):
    node,points,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert statuses[-1]['valid']
    node.set_parameters([Parameter('calibration_valid',value=False)])
    node._publish()
    node.set_parameters([Parameter('calibration_valid',value=True)])
    feed(node,2.3)
    assert node.est.n==1
    assert not statuses[-1]['valid'] and statuses[-1]['reason']=='insufficient_samples'


@pytest.mark.parametrize('name,value', [('balloon_diameter_m',.6),
    ('base_heading_deg',90.),('pixel_sigma_px',10.),('image_width',1280.),
    ('image_height',720.),('require_camera_info',False)])
def test_calibration_parameter_change_invalidates_before_next_detection(locator,name,value):
    node,points,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert statuses[-1]['valid']
    count=len(points)
    assert node.set_parameters([Parameter(name,value=value)])[0].successful
    node._publish()
    assert not statuses[-1]['valid'] and statuses[-1]['calibration_revision'] is None
    assert node.est.n==0 and node.measurement is None and node.pending is None
    assert len(points)==count
    feed(node,2.3)
    assert node.est.n==1 and not statuses[-1]['valid']


def test_calibration_reconfirmation_between_timer_ticks_clears_old_evidence(locator):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert statuses[-1]['valid']
    for confirmed in (False,True):
        assert node.set_parameters([Parameter('calibration_valid',value=confirmed)])[0].successful
    feed(node,2.3)
    assert node.est.n==1 and not statuses[-1]['valid']


def test_calibration_same_value_keeps_evidence(locator):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    revision=statuses[-1]['calibration_revision']
    assert node.set_parameters([Parameter('balloon_diameter_m',value=.3)])[0].successful
    node._publish()
    assert statuses[-1]['valid'] and node.est.n==3
    assert statuses[-1]['calibration_revision']==revision


@pytest.mark.parametrize('name,value', [
    ('pose_source','gimbal'),('frame_id','world'),('fixed_frame','map'),
    ('camera_info_topic','/new/camera_info'),('position_topic','/new/position'),
    ('forget',.8),('min_gate_samples',10),('camera_mount_parent','base_link'),
    ('camera_mount_child','new_optical'),('camera_mount_xyz',[1.,0.,0.]),
    ('camera_mount_rpy',[0.,0.,1.])])
def test_locator_startup_configuration_cannot_relabel_or_reuse_live_evidence(locator,name,value):
    node,points,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    original=node.value(name);revision=node.revision
    assert node.set_parameters([Parameter(name,value=original)])[0].successful
    result=node.set_parameters([Parameter(name,value=value)])[0]
    assert not result.successful and 'requires_restart' in result.reason
    assert node.value(name)==original and node.est.n==3 and node.revision==revision
    feed(node,2.3)
    assert statuses[-1]['valid'] and statuses[-1]['frame_id']=='local_ned'
    assert statuses[-1]['pose_source']=='tf' and node.est.n==4
    np.testing.assert_allclose([points[-1].point.x,points[-1].point.y,points[-1].point.z],
                               [0.,1.,-2.-np.hypot(40.,.15)],atol=1e-6)


@pytest.mark.parametrize('name,value', [
    ('pixel_sigma_px',-1.),('pixel_sigma_px',float('nan')),('min_samples',0),
    ('balloon_diameter_m',0.),('max_sigma_m',float('inf')),('max_measurement_age_sec',0.),
    ('diameter_rel_sigma',-.1),('camera_time_std_s',-.1),('gimbal_rotation_order','xyz'),
    ('roll_sign',0.),('yaw_sign',0.),('pitch_sign',0.),('roll_zero_deg',float('nan')),
    ('base_heading_deg',float('inf')),('hfov_deg_at_1x',180.),('max_attitude_gap_sec',0.),
    ('offset_ned',[1.,2.]),('offset_ned',[0.,0.,float('nan')])])
def test_invalid_runtime_configuration_does_not_clear_valid_estimate(locator,name,value):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    original=node.value(name);measurement=node.measurement;revision=node.revision
    result=node.set_parameters([Parameter(name,value=value)])[0]
    assert not result.successful
    assert node.value(name)==original and node.measurement is measurement
    assert node.est.n==3 and node.revision==revision and node.calibration_change_stamp is None
    node._publish();assert statuses[-1]['valid']


@pytest.mark.parametrize('invalid', [('pose_source','gimbal'),('min_samples',0)])
def test_atomic_locator_configuration_rejection_preserves_parameters_and_evidence(locator,invalid):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    measurement=node.measurement;revision=node.revision
    result=node.set_parameters_atomically([Parameter('balloon_diameter_m',value=.6),
                                           Parameter(invalid[0],value=invalid[1])])
    assert not result.successful
    assert node.value('balloon_diameter_m')==.3 and node.measurement is measurement
    assert node.est.n==3 and node.revision==revision and node.calibration_change_stamp is None
    node._publish();assert statuses[-1]['valid']


def test_valid_runtime_quality_threshold_updates_still_apply(locator):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert node.set_parameters([Parameter('min_samples',value=4)])[0].successful
    node._publish()
    assert not statuses[-1]['valid'] and statuses[-1]['reason']=='insufficient_samples'
    feed(node,2.3)
    assert statuses[-1]['valid'] and node.est.n==4


@pytest.mark.parametrize('delayed_stamp',[2.4,2.5])
def test_delayed_frame_before_parameter_change_cannot_use_new_calibration(locator,delayed_stamp):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):message=feed(node,stamp)
    node.get_clock().set_ros_time_override(Time(seconds=2.5))
    assert node.set_parameters([Parameter('balloon_diameter_m',value=.6)])[0].successful
    message.header.stamp=Time(seconds=delayed_stamp).to_msg()
    node._on_det(message);node._process_pending();node._publish()
    assert node.est.n==0 and node.measurement is None and not statuses[-1]['valid']
    feed(node,2.6)
    assert node.est.n==1


def test_parameter_change_cutoff_resets_with_simulation_clock(locator):
    node,_,_=locator
    feed(node,2.)
    node.set_parameters([Parameter('balloon_diameter_m',value=.6)])
    node.get_clock().set_ros_time_override(Time(seconds=1.))
    node._on_info(camera_info(1.))
    assert node.calibration_change_stamp is None
    feed(node,1.)
    assert node.est.n==1


def test_pending_exposure_waits_for_late_attitude_without_new_frames_starving_it(locator):
    node,_,statuses=locator
    node.pose_source='gimbal'
    def attitude(stamp):
        msg=Vector3Stamped();msg.header.stamp=Time(seconds=stamp).to_msg()
        node._on_att(msg)
    attitude(1.9)
    feed(node,2.)
    assert node.reason=='waiting_for_exposure_attitude'
    assert statuses[-1]['tf_wait']==dict(exposures=0,recovered=0,expired=0,pending=0,discarded=0)
    feed(node,2.1)  # A newer image arrives before the earlier exposure's pose.
    assert node.pending[0].header.stamp==Time(seconds=2.).to_msg()
    attitude(2.05)
    feed(node,2.2)
    assert node.est.n==1 and node.measurement['stamp']==pytest.approx(2.)
    assert node.pending[0].header.stamp==Time(seconds=2.2).to_msg()
    # A missing pose can hold only one frame and only within the existing age limit.
    feed(node,3.1)
    assert node.pending[0].header.stamp==Time(seconds=3.1).to_msg()


def test_multiple_targets_invalidate_estimate_and_reacquire_from_new_samples(locator):
    from copy import deepcopy
    node,points,statuses=locator
    for stamp in (2.,2.1,2.2):message=feed(node,stamp)
    assert statuses[-1]['valid']
    count=len(points)
    node.get_clock().set_ros_time_override(Time(seconds=2.3))
    message.header.stamp=Time(seconds=2.3).to_msg()
    message.detections.append(deepcopy(message.detections[0]))
    message.detections[-1].bbox.center.position.x+=100.
    node._on_det(message);node._process_pending();node._publish()
    assert node.est.n==0 and node.measurement is None and len(points)==count
    assert not statuses[-1]['valid'] and statuses[-1]['reason']=='ambiguous_targets'
    feed(node,2.4)
    assert node.est.n==1 and not statuses[-1]['valid']
    feed(node,2.5);feed(node,2.6)
    assert statuses[-1]['valid']


def test_tf_locator_uses_same_offaxis_sphere_model_and_reports_raw_measurement(locator):
    node,_,statuses=locator
    fx,fy,cx,cy=749.,710.,639.5,479.5
    info=camera_info(0.,fx=fx);info.k[4]=fy
    node._on_info(info)
    center=np.array([4.,2.,7.]);radius=.15
    q=center[2]**2-radius**2
    ellipse_center=center[:2]*center[2]/q
    shape=radius**2/q*(np.eye(2)+np.outer(center[:2],center[:2])/q)
    pixel_shape=np.diag([fx,fy])@shape@np.diag([fx,fy])
    diameter=float(np.sqrt(np.linalg.eigvalsh(pixel_shape)).sum())
    for stamp in (2.,2.1,2.2):
        node.get_clock().set_ros_time_override(Time(seconds=stamp))
        msg=Detection2DArray();msg.header.frame_id='optical';msg.header.stamp=Time(seconds=stamp).to_msg()
        det=Detection2D();det.bbox.center.position.x=cx+fx*ellipse_center[0]
        det.bbox.center.position.y=cy+fy*ellipse_center[1]
        det.bbox.size_x=det.bbox.size_y=diameter;msg.detections=[det]
        node._on_det(msg);node._process_pending();node._publish()
    assert statuses[-1]['valid'] and not statuses[-1]['camera_centered']
    assert statuses[-1]['geometry_model']=='known_sphere_perspective'
    np.testing.assert_allclose(statuses[-1]['raw_ned'],[2.,5.,-9.],atol=1e-10)
    np.testing.assert_allclose(statuses[-1]['ned'],[2.,5.,-9.],atol=1e-9)


def camera_info(stamp,fx=6000.,frame='optical'):
    info=CameraInfo(width=1280,height=960,distortion_model='plumb_bob')
    info.header.frame_id=frame
    info.header.stamp=Time(nanoseconds=round(stamp*1e9)).to_msg()
    info.k=[fx,0.,639.5,0.,fx,479.5,0.,0.,1.];info.d=[0.]*5
    return info


def test_calibration_change_immediately_invalidates_estimate_and_rejects_previous_frame(locator):
    node,points,statuses=locator
    for stamp in (2.,2.05,2.1):
        node._on_info(camera_info(stamp))
        old=feed(node,stamp)
    assert statuses[-1]['valid'] and node.measurement['range_m']==pytest.approx(np.hypot(40.,.15))
    node.get_clock().set_ros_time_override(Time(seconds=2.2))
    node._on_info(camera_info(2.2,fx=1200.))
    node._publish()
    assert node.est.n==0 and node.measurement is None and not statuses[-1]['valid']
    old.header.stamp=Time(seconds=2.15).to_msg()
    node._on_det(old);node._process_pending();node._publish()
    assert node.est.n==0 and node.measurement is None
    assert statuses[-1]['reason']=='camera_info_generation_mismatch'
    feed(node,2.2)
    assert node.est.n==1 and node.measurement['range_m']==pytest.approx(np.hypot(8.,.15))


def test_identical_camera_info_preserves_delayed_matching_frames_and_accumulation(locator):
    node,_,_=locator
    node._on_info(camera_info(2.))
    old=feed(node,2.)
    node.get_clock().set_ros_time_override(Time(seconds=2.3))
    for stamp in (2.1,2.2,2.3):node._on_info(camera_info(stamp))
    old.header.stamp=Time(seconds=2.1).to_msg()
    node._on_det(old);node._process_pending()
    assert node.est.n==2 and node.measurement['stamp']==pytest.approx(2.1)
    assert node.measurement['range_m']==pytest.approx(np.hypot(40.,.15))


def test_dynamic_camera_info_requires_exact_stamp_but_may_arrive_after_detection(locator):
    node,_,_=locator
    node._on_info(camera_info(2.))
    feed(node,2.)
    feed(node,2.1)
    assert node.est.n==1 and node.pending is not None
    assert node.reason=='waiting_for_matching_camera_info'
    node._on_info(camera_info(2.1));node._process_pending()
    assert node.est.n==2 and node.measurement['stamp']==pytest.approx(2.1)


@pytest.mark.parametrize('fault',['invalid','different_frame','invalid_projection'])
def test_bad_or_different_camera_info_cannot_leave_old_estimate_valid(locator,fault):
    node,_,statuses=locator
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert statuses[-1]['valid']
    changed=camera_info(2.3,fx=0. if fault=='invalid' else 6000.,
                        frame='optical' if fault=='invalid' else 'other_camera')
    if fault=='invalid_projection':
        changed.header.frame_id='optical';changed.p[0]=float('nan')
    node._on_info(changed);node._publish()
    assert node.est.n==0 and node.measurement is None and not statuses[-1]['valid']
    if fault!='different_frame':assert node.info is None


def test_static_zero_stamp_is_timeless_only_within_its_calibration_generation(locator):
    node,_,statuses=locator
    old=feed(node,2.)  # Fixture's zero-stamped CameraInfo applies at later times.
    node.get_clock().set_ros_time_override(Time(seconds=2.2))
    node._on_info(camera_info(0.,fx=1200.))
    old.header.stamp=Time(seconds=2.1).to_msg()
    node._on_det(old);node._process_pending();node._publish()
    assert node.est.n==0 and statuses[-1]['reason']=='camera_info_generation_mismatch'
    feed(node,2.2)
    assert node.est.n==1 and node.measurement['range_m']==pytest.approx(np.hypot(8.,.15))


def test_late_previous_calibration_cannot_roll_current_generation_back(locator):
    node,_,_=locator
    node._on_info(camera_info(2.));feed(node,2.)
    node._on_info(camera_info(2.2,fx=1200.));feed(node,2.2)
    assert node.measurement['range_m']==pytest.approx(np.hypot(8.,.15))
    node._on_info(camera_info(2.1))
    assert node.est.n==0 and node.measurement is None
    assert node.reason=='out_of_order_camera_info'
    node._on_info(camera_info(2.3,fx=1200.));feed(node,2.3)
    assert node.est.n==1 and node.measurement['range_m']==pytest.approx(np.hypot(8.,.15))


def test_no_camera_info_opt_out_retains_explicit_nominal_geometry_path(locator):
    node,_,_=locator
    node.info=None;node.pose_source='gimbal'
    node.set_parameters([Parameter('require_camera_info',value=False)])
    for stamp in (1.9,2.1):
        attitude=Vector3Stamped();attitude.header.stamp=Time(seconds=stamp).to_msg()
        node._on_att(attitude)
    feed(node,2.)
    assert node.est.n==1 and node.measurement is not None


def test_exposure_attitude_includes_roll_and_wraps_shortest_arc(locator):
    node,_,_=locator
    for stamp,yaw,roll in ((2.,170.,170.),(2.2,-170.,-170.)):
        attitude=Vector3Stamped();attitude.header.stamp=Time(nanoseconds=round(stamp*1e9)).to_msg()
        attitude.vector.x=yaw;attitude.vector.y=10.;attitude.vector.z=roll
        node._on_att(attitude)
    assert node._attitude_at(2.1)==pytest.approx((180.,10.,180.))
    attitude.header.stamp=Time(nanoseconds=2300000000).to_msg();attitude.vector.z=float('nan')
    node._on_att(attitude)
    assert len(node.att)==2


def test_hardware_locator_applies_roll_calibration_and_siyi_rotation_order(locator):
    node,_,statuses=locator
    node.pose_source='gimbal'
    node.set_parameters([Parameter('roll_sign',value=-1.),Parameter('roll_zero_deg',value=10.),
        Parameter('base_heading_deg',value=90.),Parameter('yaw_sign',value=-1.)])
    for stamp in (1.9,2.1):
        attitude=Vector3Stamped();attitude.header.stamp=Time(nanoseconds=round(stamp*1e9)).to_msg()
        attitude.vector.x=30.;attitude.vector.y=30.;attitude.vector.z=30.
        node._on_att(attitude)
    feed(node,2.)
    yaw,pitch,roll=np.radians([60.,30.,-20.])
    expected=np.hypot(40.,.15)*np.array([np.cos(yaw)*np.cos(pitch)-np.sin(yaw)*np.sin(roll)*np.sin(pitch),
        np.sin(yaw)*np.cos(pitch)+np.cos(yaw)*np.sin(roll)*np.sin(pitch),
        -np.cos(roll)*np.sin(pitch)])
    np.testing.assert_allclose(statuses[-1]['ned'],expected,atol=1e-9)
    assert statuses[-1]['station_offset_ned']==[0.,0.,0.]


def test_hardware_requires_calibrated_intrinsics_instead_of_nominal_fov(locator):
    node, points, statuses = locator
    node.pose_source = 'gimbal'
    node.info = None
    feed(node, 2.)
    assert not points and not statuses[-1]['valid']
    assert statuses[-1]['reason'] == 'waiting_for_camera_info'


def test_hardware_rejects_intrinsics_from_another_camera_frame(locator):
    node, points, statuses = locator
    node.pose_source = 'gimbal'
    node.info['frame_id'] = 'another_camera'
    feed(node, 2.)
    assert not points and not statuses[-1]['valid']
    assert statuses[-1]['reason'] == 'camera_frame_mismatch'


def test_old_dynamic_tf_cannot_be_disguised_as_exposure_time(locator,monkeypatch):
    from tf2_ros import Buffer
    from balloon_locator import balloon_locator_node as module
    node,points,statuses=locator
    node.tf=Buffer()
    calls=[]
    inverse=module.sphere_optical_position
    def counted(*args):
        calls.append(args)
        return inverse(*args)
    monkeypatch.setattr(module,'sphere_optical_position',counted)
    transform=TransformStamped();transform.header.frame_id='world';transform.child_frame_id='optical'
    transform.header.stamp=Time(seconds=1.1).to_msg();transform.transform.rotation.w=1.
    node.tf.set_transform(transform,'old_gimbal_feedback')
    for stamp in (2.,2.1,2.2):feed(node,stamp)
    assert not points and not statuses[-1]['valid'] and node.est.n==0
    assert statuses[-1]['reason']=='waiting_for_exposure_tf'
    assert statuses[-1]['tf_wait']==dict(exposures=1,recovered=0,expired=0,pending=1,discarded=0)
    assert node.skipped['tf']>1 and node.skipped['pending_busy']==2
    assert not calls
    # A delayed transform completes the first pending exposure, kept within its
    # original deadline instead of being replaced by every newer image.
    for stamp in (1.9,2.1):
        transform.header.stamp=Time(seconds=stamp).to_msg()
        node.tf.set_transform(transform,'delayed_gimbal_feedback')
    node._process_pending();node._publish()
    assert node.est.n==1
    assert calls and len(calls)==len(set(calls))
    assert statuses[-1]['camera_tf_stamp']==pytest.approx(2.0)
    assert statuses[-1]['tf_wait']==dict(exposures=1,recovered=1,expired=0,pending=0,discarded=0)


def test_waiting_exposure_expires_once_without_counting_retries_as_frames(locator):
    from tf2_ros import Buffer
    node,_,statuses=locator
    node.tf=Buffer()
    feed(node,2.)
    for _ in range(5):node._process_pending()
    assert node.skipped['tf']==6
    node.get_clock().set_ros_time_override(Time(seconds=3.+node.value('max_measurement_age_sec')))
    node._process_pending();node._process_pending();node._publish()
    assert statuses[-1]['tf_wait']==dict(exposures=1,recovered=0,expired=1,pending=0,discarded=0)
    assert node.skipped['stale']==1 and node.skipped['pending_busy']==0
    node.reset_observations()
    node._on_info(camera_info(0.))
    feed(node,4.+node.value('max_measurement_age_sec'))
    assert statuses[-1]['tf_wait']==dict(exposures=2,recovered=0,expired=1,pending=1,discarded=0)


@pytest.mark.parametrize('outcome',['no_detection','ambiguous_targets','measurement_rejected','reset'])
def test_tf_wait_discard_is_counted_once_when_pending_exposure_is_cleared(locator,outcome):
    from tf2_ros import Buffer
    node,_,statuses=locator
    if outcome=='measurement_rejected':
        for i in range(node.est.min_gate_samples,0,-1):feed(node,2.-i*.05)
    original_tf=node.tf
    node.tf=Buffer()
    feed(node,2.,diameter=90.)
    assert statuses[-1]['tf_wait']['pending']==1
    if outcome=='reset':
        node.reset_observations()
    elif outcome=='measurement_rejected':
        node.tf=original_tf
        node._process_pending()
        assert node.est.rejects==1
    else:
        node.get_clock().set_ros_time_override(Time(seconds=2.1))
        msg=Detection2DArray()
        msg.header.stamp=node.get_clock().now().to_msg()
        if outcome=='ambiguous_targets':msg.detections=[Detection2D(),Detection2D()]
        node._on_det(msg)
    assert node.reason==outcome and node.pending is None
    node._publish();node._publish()
    assert statuses[-1]['tf_wait']==dict(exposures=1,recovered=0,expired=0,pending=0,discarded=1)


def test_hardware_camera_time_uncertainty_uses_measured_gimbal_rate(locator):
    node,_,_=locator
    node.pose_source='gimbal'
    def covariance(rate,time_std):
        node.est.reset();node.measurement=node.last_seen_stamp=None;node.att.clear()
        exposure=node._now()+.2
        node.set_parameters([Parameter('camera_time_std_s',value=time_std)])
        for stamp in (exposure-.1,exposure+.1):
            attitude=Vector3Stamped();attitude.header.stamp=Time(seconds=stamp).to_msg()
            attitude.vector.x=(stamp-exposure)*rate
            node._on_att(attitude)
        feed(node,exposure)
        assert node.est.n==1
        return node.est.cov.copy()
    baseline=covariance(0.,.02)
    low=covariance(18.,.01)-baseline
    high=covariance(18.,.02)-baseline
    np.testing.assert_allclose(low[1,1],(np.hypot(40.,.15)*np.radians(18.)*.01)**2,rtol=1e-6)
    np.testing.assert_allclose(high,4.*low,atol=1e-10)
    np.testing.assert_allclose(covariance(0.,.2),baseline,atol=1e-10)


def test_camera_range_is_continuous_at_24_pixel_diameter(locator):
    node,_,_=locator
    ranges=[]
    for stamp,diameter in ((2.,23.999),(2.1,24.),(2.2,24.001)):
        feed(node,stamp,diameter)
        ranges.append(node.measurement['range_m'])
        assert ranges[-1]==pytest.approx(np.hypot(.3*6000./diameter,.15))
    assert max(ranges)-min(ranges)<.01


def test_mavlink_bridge_uses_source_age_not_repeated_receipt_time():
    from balloon_locator.mavlink_bridge_node import MavlinkBridgeNode
    from types import MethodType
    sent=[];now=time.monotonic()
    fake=SimpleNamespace(point=(40.,0.,-8.),point_stamp=9.9,t_point=now,t_status=now,
        max_age=1.,min_samples=30,max_sigma=2.,expect_frame='local_ned',cam=(37.,127.,1.5),decl=0.,target=(1,191),
        get_clock=lambda:SimpleNamespace(now=lambda:Time(nanoseconds=10000000000)),
        get_logger=lambda:SimpleNamespace(info=lambda *a,**k:None),
        require_approval=False,launch_approved=False,approval_state='not_required',approval_deadline=0.,
        locked_point=None,locked_status=None,drift_since=None,drift_last_stamp=None,target_drift=None,
        drift_tolerance=1.,drift_confirm=.5,
        fc_component=1,fc_timeout=3.,fc_heartbeat_time=None,fc_armed=None,
        pub_status=SimpleNamespace(publish=lambda msg:None),
        _send_mavlink=lambda sender,*args:sender(*args),
        mav=SimpleNamespace(recv_match=lambda **kw:None,
            mav=SimpleNamespace(command_int_send=lambda *args:sent.append(args))))
    for name in ('_poll_fc', '_coordinates_valid', '_coordinate_state', '_revoke',
                 '_lock_target', '_locked_target_matches'):
        setattr(fake, name, MethodType(getattr(MavlinkBridgeNode, name), fake))
    fake.status=dict(valid=True,frame_id='local_ned',pose_source='gimbal',measurement_stamp=9.9,
        measurement_wall_age=.1,n=30,sigma_m=.3,calibration_valid=True,
        calibration_revision='test_calibration',station_offset_ned=[0.,0.,0.])
    MavlinkBridgeNode._send(fake)
    assert len(sent)==1
    # Both ROS receipts look fresh, but the camera measurement is now old.
    fake.point_stamp=1.;fake.status['measurement_stamp']=1.
    MavlinkBridgeNode._send(fake)
    assert len(sent)==1
    fake.point_stamp=9.9;fake.status['measurement_stamp']=9.9
    fake.status['measurement_wall_age']=2.
    MavlinkBridgeNode._send(fake)
    assert len(sent)==1
    fake.status['measurement_wall_age']=.1
    fake.status['station_offset_ned']=[10.,0.,0.]
    MavlinkBridgeNode._send(fake)
    assert len(sent)==1  # The GPS bridge adds the camera origin exactly once.
    fake.status['station_offset_ned']=[0.,0.,0.];fake.status['calibration_valid']=False
    MavlinkBridgeNode._send(fake)
    assert len(sent)==1
