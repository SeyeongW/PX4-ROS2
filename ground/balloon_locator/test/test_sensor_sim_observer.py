import pytest
import json
import time
from collections import Counter, deque
from types import MethodType, SimpleNamespace
from balloon_locator.sensor_sim_observer import SensorObserver, position_error, truth_at


def test_evaluation_swaps_north_east_and_down_independently_of_estimator():
    assert position_error([12.,-4.,-7.],[-4.,12.,7.])==0.
    assert position_error([12.,-4.,-7.],[-4.,12.,10.])==3.


def test_evaluation_rejects_missing_or_nonfinite_coordinate():
    with pytest.raises(ValueError):position_error([1,2,float('nan')],[1,2,3])


def observer_state():
    state=SimpleNamespace(scenario=dict(seed=11,camera_profile='test',target_world=[1.,2.,3.]),
        truth=[1.,2.,3.],images=1,image_first=0.,image_last=0.,
        truth_updates=0,truth_history=deque(maxlen=200),pending_evaluations={},
        unmatched_truth={},observed_valid_stamps=set(),sway_offsets=[],motion_envelope_error=0.,center_error=None,
        clock_reset_seen=False,
        image_received=0.,status_received=0.,
        view=False,image_headers=deque(maxlen=12),info=deque(maxlen=8),aiming_stamps=set(),
        aiming_messages=0,aiming_observed_frames=0,stamp=SensorObserver.stamp,
        first_aiming_stamp=None,first_metric_stamp=None,first_valid_stamp=None,
        get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(nanoseconds=10_000_000_000)),
        detection_messages=0,detected_frames=0,camera_geometry_samples=0,diameters=[],
        status={},reasons=Counter(),errors=[],sigmas=[],valid_stamps=set(),worst_valid_sample=None,
        candidate_errors=[],candidate_stamps=set(),acquisition_started=False,
        centered_stamps=set(),after_start_stamps=set(),lock_start=None,lock_last=None,
        longest_lock_seconds=0.,max_error_m=1.)
    state.evaluate_status=MethodType(SensorObserver.evaluate_status,state)
    return state


def observe(state,t,valid=True):
    state.image_last=t
    state.image_received=time.monotonic()
    SensorObserver.on_status(state,SimpleNamespace(data=json.dumps(dict(
        measurement_stamp=t,ned=[2.,1.,-3.],valid=valid,sigma_m=.1,
        camera_centered=True,reason='ready' if valid else 'measurement_stale'))))


def test_coordinate_samples_without_started_tracking_do_not_pass():
    state=observer_state()
    for i in range(120):observe(state,i/10.)
    result=SensorObserver.result(state)
    assert result['coordinate_passed']
    assert not result['passed']


def test_short_lock_or_loss_at_end_cannot_pass_sustained_tracking():
    state=observer_state();state.acquisition_started=True
    for i in range(15):observe(state,i/10.)
    assert not SensorObserver.result(state)['passed']
    for i in range(15,120):observe(state,i/10.)
    assert SensorObserver.result(state)['passed']
    observe(state,12.,False)
    assert not SensorObserver.result(state)['passed']


def test_repeated_measurement_stamp_does_not_extend_lock():
    state=observer_state();state.acquisition_started=True
    for _ in range(150):observe(state,1.)
    assert state.longest_lock_seconds==0.
    assert not SensorObserver.result(state)['passed']


def test_paused_video_and_status_cannot_keep_passed_state(monkeypatch):
    state=observer_state();state.acquisition_started=True
    for i in range(120):observe(state,i/10.)
    assert SensorObserver.result(state)['passed']
    stopped=time.monotonic()
    monkeypatch.setattr('balloon_locator.sensor_sim_observer.time.monotonic',lambda:stopped+2.)
    assert not SensorObserver.result(state)['passed']


def test_worst_sample_diagnostic_preserves_valid_failure_and_excludes_rejected_candidate():
    state=observer_state()
    for stamp,error,valid in [(1.,.1,True),(2.,1.9,True),(3.,.2,True),(4.,20.,False)]:
        packet=dict(measurement_stamp=stamp,ned=[2.+error,1.,-3.],valid=valid,
                    sigma_m=.3,n=3,camera_centered=False,alignment_error_deg=33.,
                    observed_diameter_px=37.,reason='ready' if valid else 'uncertainty_exceeded')
        SensorObserver.on_status(state,SimpleNamespace(data=json.dumps(packet)))
    worst=SensorObserver.result(state)['worst_valid_sample']
    assert worst['error_m']==pytest.approx(1.9)
    assert worst['measurement_stamp']==2.
    assert worst['alignment_error_deg']==33.
    assert not worst['camera_centered']
    assert state.truth==[1.,2.,3.]


@pytest.fixture
def visual_observer():
    from sensor_msgs.msg import CameraInfo, Image
    from rclpy.time import Time
    from vision_msgs.msg import Detection2D, Detection2DArray
    state=observer_state()
    image=Image(width=640,height=480)
    image.header.frame_id='ground_optical';image.header.stamp=Time(seconds=9.9).to_msg()
    info=CameraInfo(header=image.header,width=640,height=480)
    SensorObserver.on_image(state,image);SensorObserver.on_info(state,info)
    det=Detection2D(id='yolo_observed');det.bbox.center.position.x=320.;det.bbox.center.position.y=240.
    det.bbox.size_x=det.bbox.size_y=5.
    return state,Detection2DArray(header=image.header,detections=[det])


def test_unique_aiming_observation_is_counted_without_metric_or_coordinate_success(visual_observer):
    state,message=visual_observer
    SensorObserver.on_aiming(state,message);SensorObserver.on_aiming(state,message)
    result=SensorObserver.result(state)
    assert result['aiming_messages']==result['aiming_observed_frames']==1
    assert result['detection_messages']==result['detected_frames']==result['valid_coordinate_samples']==0
    assert not result['coordinate_passed'] and not result['passed']


def test_first_exposure_stamps_distinguish_aiming_metric_and_valid_coordinates(visual_observer):
    from copy import deepcopy
    from rclpy.time import Time
    state,message=visual_observer
    result=SensorObserver.result(state)
    assert all(result[name] is None for name in
               ('first_aiming_stamp','first_metric_stamp','first_valid_stamp'))
    SensorObserver.on_aiming(state,message)
    result=SensorObserver.result(state)
    assert result['first_aiming_stamp']==pytest.approx(9.9)
    assert result['first_metric_stamp'] is result['first_valid_stamp'] is None
    metric=deepcopy(message);metric.header.stamp=Time(seconds=10.2).to_msg()
    SensorObserver.on_detection(state,metric)
    observe(state,10.3,valid=False)
    assert SensorObserver.result(state)['first_valid_stamp'] is None
    observe(state,10.4)
    # Subsequent frames and duplicated messages must not move the first event.
    SensorObserver.on_aiming(state,message)
    metric.header.stamp=Time(seconds=10.5).to_msg()
    SensorObserver.on_detection(state,metric);observe(state,10.6)
    result=SensorObserver.result(state)
    assert result['first_aiming_stamp']==pytest.approx(9.9)
    assert result['first_metric_stamp']==pytest.approx(10.2)
    assert result['first_valid_stamp']==pytest.approx(10.4)


@pytest.mark.parametrize('fault',['foreign_frame','no_image','no_info','info_dimensions','info_exposure','stale','future'])
def test_aiming_statistics_ignore_other_source_or_unmatched_metadata(visual_observer,fault):
    from copy import deepcopy
    from rclpy.time import Time
    state,message=visual_observer
    message=deepcopy(message)
    if fault=='foreign_frame':message.header.frame_id='onboard_optical'
    elif fault=='no_image':state.image_headers.clear()
    elif fault=='no_info':state.info.clear()
    elif fault=='info_dimensions':state.info[0].width=1280
    elif fault=='info_exposure':
        state.info[0]=deepcopy(state.info[0]);state.info[0].header.stamp=Time(seconds=9.8).to_msg()
    else:message.header.stamp=Time(seconds=9. if fault=='stale' else 11.).to_msg()
    SensorObserver.on_aiming(state,message)
    assert state.aiming_messages==state.aiming_observed_frames==0
    assert state.first_aiming_stamp is None


@pytest.mark.parametrize('fault',['empty','multiple','predicted','tracked','outside'])
def test_processed_aiming_frame_is_separate_from_usable_observation(visual_observer,fault):
    from copy import deepcopy
    state,message=visual_observer
    if fault=='empty':message.detections=[]
    elif fault=='multiple':message.detections.append(deepcopy(message.detections[0]))
    elif fault in ('predicted','tracked'):message.detections[0].id='yolo_'+fault
    else:message.detections[0].bbox.center.position.x=640.
    SensorObserver.on_aiming(state,message)
    assert state.aiming_messages==1 and state.aiming_observed_frames==0
    assert state.first_aiming_stamp is None


def test_moving_truth_is_interpolated_at_exposure_and_never_extrapolated():
    history=deque([(1.,[1.,2.,3.]),(1.05,[1.,2.5,3.])])
    assert truth_at(history,1.025)==pytest.approx([1.,2.25,3.])
    assert truth_at(history,1.05)==[1.,2.5,3.]
    assert truth_at(history,.99) is None
    assert truth_at(history,1.06) is None
    assert truth_at([(1.,[0,0,0]),(2.,[1,0,0])],1.5) is None
    assert truth_at(history,float('nan')) is None


def moving_truth(state,stamp,position):
    SensorObserver.on_truth(state,SimpleNamespace(data=json.dumps(dict(
        stamp=stamp,evaluation_only=True,objects=[dict(position=position)],
        target_center_world=[1.,2.,3.]))))


def test_late_truth_scores_delayed_image_at_exposure_not_latest_position():
    state=observer_state()
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    moving_truth(state,1.,[1.,2.,3.])
    packet=dict(measurement_stamp=1.025,ned=[2.25,1.,-3.],valid=True,
                sigma_m=.1,camera_centered=True,reason='ready')
    SensorObserver.on_status(state,SimpleNamespace(data=json.dumps(packet)))
    assert not state.errors and len(state.pending_evaluations)==1
    moving_truth(state,1.05,[1.,2.5,3.])
    assert state.errors==pytest.approx([0.])
    assert not state.pending_evaluations
    assert state.worst_valid_sample['truth_world']==pytest.approx([1.,2.25,3.])
    assert SensorObserver.result(state)['motion_envelope_passed']
    assert SensorObserver.result(state)['spawn_error_m']==0.


def test_dynamic_envelope_checks_all_samples_not_only_final_pose():
    state=observer_state()
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    moving_truth(state,1.,[1.,2.5,3.])
    moving_truth(state,1.05,[1.,1.5,3.])
    assert SensorObserver.result(state)['motion_envelope_passed']
    moving_truth(state,1.1,[1.1,2.,3.])
    moving_truth(state,1.15,[1.,2.,3.])
    result=SensorObserver.result(state)
    assert not result['motion_envelope_passed']
    assert result['motion_envelope_error_m']==pytest.approx(.1)
    assert (result['observed_sway_min_m'],result['observed_sway_max_m'])==(-.5,.5)


@pytest.mark.parametrize('fault',['list','missing_center','bad_center','nested_position','nan_stamp'])
def test_malformed_motion_truth_cannot_enter_scoring_history(fault):
    state=observer_state()
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    moving_truth(state,1.,[1.,2.,3.])
    packet=dict(stamp=1.05,evaluation_only=True,objects=[dict(position=[1.,2.5,3.])],
                target_center_world=[1.,2.,3.])
    if fault=='list':packet=[]
    elif fault=='missing_center':packet.pop('target_center_world')
    elif fault=='bad_center':packet['target_center_world']=[float('nan'),2.,3.]
    elif fault=='nested_position':packet['objects'][0]['position']=[[1.],[2.],[3.]]
    else:packet['stamp']=float('nan')
    SensorObserver.on_truth(state,SimpleNamespace(data=json.dumps(packet)))
    assert list(state.truth_history)==[(1.,[1.,2.,3.])]
    assert state.truth==[1.,2.,3.] and state.truth_updates==1


def test_clock_rewind_cannot_reuse_prior_epoch_to_pass():
    state=observer_state();state.acquisition_started=True
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    for i in range(120):
        moving_truth(state,i/10.,[1.,2.,3.])
        observe(state,i/10.)
    assert SensorObserver.result(state)['passed']
    moving_truth(state,.01,[1.,2.,3.]);observe(state,.01)
    assert SensorObserver.result(state)['clock_reset_seen']
    assert not SensorObserver.result(state)['passed']


@pytest.mark.parametrize('packet',[[],dict(valid=True,measurement_stamp=1.,ned=[2.,1.,-3.]),
    dict(valid=True,measurement_stamp=1.,ned=[2.,1.,-3.],sigma_m=float('nan'))])
def test_malformed_status_cannot_count_as_valid_measurement(packet):
    state=observer_state()
    SensorObserver.on_status(state,SimpleNamespace(data=json.dumps(packet)))
    assert not state.errors and not state.valid_stamps


def matched_moving_observer():
    state=observer_state();state.acquisition_started=True
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    for i in range(120):
        moving_truth(state,i/10.,[1.,2.,3.]);observe(state,i/10.)
    assert SensorObserver.result(state)['passed']
    return state


def test_valid_coordinate_waiting_for_truth_blocks_pass_until_original_exposure_is_matched():
    state=matched_moving_observer()
    observe(state,11.95)
    result=SensorObserver.result(state)
    assert result['tracking_passed'] and not result['coordinate_passed'] and not result['passed']
    assert result['truth_unmatched_valid_samples']==1
    moving_truth(state,12.,[1.,2.,3.])
    result=SensorObserver.result(state)
    assert result['passed'] and result['truth_unmatched_valid_samples']==0
    assert len(state.errors)==121


@pytest.mark.parametrize('coordinate',[{},dict(ned=None)])
def test_valid_status_without_coordinate_cannot_keep_successful_evaluation(coordinate):
    state=matched_moving_observer()
    state.image_last=12.;state.image_received=time.monotonic()
    packet=dict(measurement_stamp=12.,valid=True,sigma_m=.1,
                camera_centered=True,reason='ready',**coordinate)
    SensorObserver.on_status(state,SimpleNamespace(data=json.dumps(packet)))
    result=SensorObserver.result(state)
    assert result['tracking_passed']
    assert not result['coordinate_passed'] and not result['passed']
    assert result['observed_valid_coordinate_samples']==121
    assert result['truth_unmatched_valid_samples']==1


def test_scored_candidate_can_be_promoted_to_valid_at_the_same_exposure():
    state=observer_state()
    observe(state,1.,valid=False)
    assert len(state.candidate_errors)==1 and not state.errors
    observe(state,1.,valid=True)
    observe(state,1.,valid=False)
    observe(state,1.,valid=True)
    assert len(state.candidate_errors)==len(state.errors)==1
    assert state.valid_stamps==state.observed_valid_stamps=={1.}
    assert SensorObserver.result(state)['truth_unmatched_valid_samples']==0


@pytest.mark.parametrize('valid',[False,True])
def test_permanent_missing_truth_separates_rejected_candidate_from_valid_coverage(valid):
    state=matched_moving_observer()
    state.truth_history=deque([(11.8,[1.,2.,3.]),(11.9,[1.,2.,3.])],maxlen=200)
    # An unscored old exposure, not a duplicate of the baseline's tenths.
    observe(state,1.025,valid=valid)
    for i in range(120,240):
        moving_truth(state,i/10.,[1.,2.,3.]);observe(state,i/10.)
    result=SensorObserver.result(state)
    assert result['passed'] is (not valid)
    assert result['truth_unmatched_valid_samples']==int(valid)
    assert result['truth_unmatched_samples']==1
    assert result['truth_unmatched_reasons']['history_expired']==1


def test_already_scored_exposure_republished_after_history_expiry_is_not_new_loss():
    state=matched_moving_observer()
    state.truth_history=deque([(11.8,[1.,2.,3.]),(11.9,[1.,2.,3.])],maxlen=200)
    for _ in range(5):observe(state,1.)
    assert SensorObserver.result(state)['truth_unmatched_samples']==0
    assert len(state.errors)==120


def test_pending_duplicate_does_not_overwrite_valid_with_invalid_or_consume_capacity():
    state=observer_state()
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    moving_truth(state,1.,[1.,2.,3.])
    for valid in (False,True,False,True,False):observe(state,1.025,valid=valid)
    assert len(state.pending_evaluations)==1
    moving_truth(state,1.05,[1.,2.,3.])
    assert len(state.errors)==len(state.candidate_errors)==1
    assert SensorObserver.result(state)['truth_unmatched_samples']==0


@pytest.mark.parametrize('moving',[False,True])
def test_coordinate_before_first_truth_is_kept_and_scored_once_truth_arrives(moving):
    state=observer_state();state.truth=None
    if moving:state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    observe(state,.05)
    assert len(state.pending_evaluations)==1
    assert SensorObserver.result(state)['truth_unmatched_valid_samples']==1
    moving_truth(state,0.,[1.,2.,3.]);moving_truth(state,.1,[1.,2.,3.])
    assert state.errors==[0.] and not state.pending_evaluations
    assert SensorObserver.result(state)['truth_unmatched_valid_samples']==0


def test_closed_truth_gap_is_reported_without_repeated_future_wait():
    state=observer_state()
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    moving_truth(state,1.,[1.,2.,3.]);moving_truth(state,1.3,[1.,2.,3.])
    for _ in range(3):observe(state,1.1)
    assert not state.pending_evaluations
    result=SensorObserver.result(state)
    assert result['truth_unmatched_samples']==result['truth_unmatched_valid_samples']==1
    assert result['truth_unmatched_reasons']['truth_gap']==1


def test_pending_overflow_keeps_missing_valid_exposure_in_final_coverage(monkeypatch):
    monkeypatch.setattr('balloon_locator.sensor_sim_observer.MAX_PENDING_EVALUATIONS',2,raising=False)
    state=observer_state();state.truth=None
    state.scenario['sway']=dict(amplitude_m=.5,axis_world=[0.,1.,0.])
    for stamp in (.01,.02,.03):observe(state,stamp)
    assert len(state.pending_evaluations)==2
    moving_truth(state,0.,[1.,2.,3.]);moving_truth(state,.05,[1.,2.,3.])
    result=SensorObserver.result(state)
    assert len(state.errors)==2
    assert result['truth_unmatched_valid_samples']==1
    assert result['truth_unmatched_reasons']['pending_overflow']==1
    assert not result['coordinate_passed']
