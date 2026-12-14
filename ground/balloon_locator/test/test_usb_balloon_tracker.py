"""In-memory checks only: no camera, GUI, network, or synthetic demo process."""
import json
import math
from concurrent.futures import Future, ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rclpy

from balloon_locator.balloon_detector import Detection, detect_balloons, parse_hsv_ranges
from balloon_locator.detector_backend import YoloProposal
from balloon_locator.usb_balloon_tracker import (
    FrameFreshness, LocalPreview, TargetConfirmation, TargetContinuity, TrackingTarget, UsbBalloonTracker, arguments,
    detection_message, target_ranges, yolo_proposal_message,
)
from balloon_locator.ros_utils import bgr_to_image, image_to_bgr
from balloon_locator.usb_gimbal_control import GimbalControl as RealGimbalControl


@pytest.mark.parametrize('with_profile,failure', [(False,None),(True,None),(True,'tracker'),(True,'spin')])
def test_main_owns_single_executor_and_cleans_both_nodes(monkeypatch, with_profile, failure):
    from balloon_locator import usb_balloon_tracker as module
    from balloon_locator import balloon_locator_node as locator_module
    events = []
    profile = SimpleNamespace(locator_parameters={'field_profile_revision':'profile-test'}) if with_profile else None
    args = SimpleNamespace(loaded_field_profile=profile,check=False,no_view=True,seconds=0.,
                           device='/never/open',target='red-balloon')
    class Tracker:
        control=SimpleNamespace(status='mock')
        def __init__(self, _args, *, reset_locator=None):
            events.append('tracker')
            assert (reset_locator is not None) == with_profile
            if failure == 'tracker':
                raise RuntimeError('mock failure')
        def close(self):events.append('tracker_closed')
    class Locator:
        def __init__(self, *, parameter_overrides):
            events.append('locator')
            assert parameter_overrides[0].value == 'profile-test'
        def destroy_node(self):events.append('locator_destroyed')
        def reset_observations(self, reason='reset'):events.append(('reset_locator',reason))
    class Executor:
        def __init__(self):events.append('executor')
        def add_node(self,node):events.append(('add',type(node).__name__))
        def spin_once(self,**kwargs):
            events.append('spin')
            if failure == 'spin':raise RuntimeError('mock failure')
        def shutdown(self):events.append('executor_shutdown')
    monkeypatch.setattr(module,'arguments',lambda _:args)
    monkeypatch.setattr(module,'UsbBalloonTracker',Tracker)
    monkeypatch.setattr(locator_module,'BalloonLocatorNode',Locator)
    monkeypatch.setattr(module,'SingleThreadedExecutor',Executor)
    monkeypatch.setattr(module.rclpy,'init',lambda **_:events.append('init'))
    monkeypatch.setattr(module.rclpy,'ok',lambda:True)
    monkeypatch.setattr(module.rclpy,'shutdown',lambda:events.append('shutdown'))
    monkeypatch.setattr(module.signal,'signal',lambda *_:None)
    # Stop a successful loop without creating a viewer or any ROS executor.
    args.seconds=.01
    ticks=iter([0.,0.,1.])
    monkeypatch.setattr(module.time,'monotonic',lambda:next(ticks))
    for name in ('ROS_LOG_DIR','XDG_CONFIG_HOME','XDG_CACHE_HOME'):
        monkeypatch.setenv(name,'/tmp/mock-preserved')
    if failure:
        with pytest.raises(RuntimeError,match='mock failure'):module.main([])
    else:
        module.main([])
    assert events.count('executor') == 1
    assert events.count(('add','Locator')) == int(with_profile)
    assert events.count(('add','Tracker')) == int(failure != 'tracker')
    assert events.count('tracker_closed') == int(failure != 'tracker')
    assert events.count('locator_destroyed') == int(with_profile)
    assert events[-1] == 'shutdown' and 'executor_shutdown' in events



class InlineExecutor:
    """Keep existing algorithm checks deterministic; separate tests use the real worker."""
    def __init__(self, **_):
        pass

    def submit(self, function, *args):
        future = Future()
        try:
            future.set_result(function(*args))
        except BaseException as error:
            future.set_exception(error)
        return future

    def shutdown(self, **_):
        pass


def candidate(x=100., diameter=30., score=.9):
    return Detection(x,100.,diameter,.9,score,(x-15.,85.,30.,30.))


def test_confirmation_continuity_and_immediate_loss():
    clock = [10.]
    selector = TargetConfirmation(clock=lambda:clock[0])
    for i in range(3):
        clock[0] += .1
        chosen = selector.update([candidate(100.+i)],clock[0])
        assert (chosen is not None) == (i == 2)
    clock[0] += .1
    assert selector.update([candidate(103.),candidate(400.,score=1.)],clock[0]).cx == 103.
    clock[0] += .1
    assert selector.update([],clock[0]) is None
    clock[0] += .1
    assert selector.update([candidate(103.)],clock[0]) is None


def test_alternating_targets_never_confirm():
    clock = [10.]
    selector = TargetConfirmation(clock=lambda:clock[0])
    for x in [100.,400.]*4:
        clock[0] += .1
        assert selector.update([candidate(x)],clock[0]) is None


@pytest.mark.parametrize('stamp',[9.,11.,float('nan'),10.])
def test_old_future_invalid_and_duplicate_time_clear_target(stamp):
    selector = TargetConfirmation(confirm_frames=1,clock=lambda:10.)
    assert selector.update([candidate()],10.) is not None
    assert selector.update([candidate()],stamp) is None
    assert selector.previous is None


def test_gap_restarts_confirmation():
    clock=[10.]
    selector=TargetConfirmation(confirm_frames=2,clock=lambda:clock[0])
    selector.update([candidate()],clock[0])
    clock[0]=11.
    assert selector.update([candidate()],clock[0]) is None


def test_repeated_and_stale_frames_clear_freshness_then_changed_image_recovers():
    check=FrameFreshness(2.)
    pixels=np.zeros((100,100,3),np.uint8)
    assert check.update(pixels,10.,10.)
    assert not check.update(pixels,12.1,12.1)
    assert check.update(pixels+1,12.2,12.2)
    assert not check.update(pixels+2,12.3,13.)


def test_freshness_preserves_tiny_motion_in_full_resolution_frames():
    check=FrameFreshness(2.)
    for index in range(8):
        pixels=np.zeros((720,1280,3),np.uint8)
        cv2.circle(pixels,(8+8*index,40),2,(0,0,255),-1)
        stamp=10.+.4*index
        assert check.update(pixels,stamp,stamp)


def test_freshness_rejects_identical_frames_after_repeat_timeout():
    check=FrameFreshness(2.)
    pixels=np.zeros((720,1280,3),np.uint8)
    assert check.update(pixels,10.,10.)
    assert check.update(pixels.copy(),11.,11.)
    assert not check.update(pixels.copy(),12.,12.)


def test_freshness_copies_reused_capture_buffer_before_in_place_changes():
    check=FrameFreshness(2.)
    pixels=np.zeros((720,1280,3),np.uint8)
    assert check.update(pixels,10.,10.)
    pixels[40,8]=(0,0,255)
    assert check.update(pixels,12.1,12.1)
    assert not check.update(pixels,14.2,14.2)


def test_red_hsv_defaults_match_ros_usb_and_saved_video():
    from balloon_locator.balloon_detector_node import PARAMS
    from balloon_locator.zoom_review import RED

    assert isinstance(PARAMS['hsv_ranges'], list)
    assert parse_hsv_ranges(PARAMS['hsv_ranges']) == target_ranges('red-balloon') == RED


def test_small_red_spot_is_not_an_indoor_balloon_target():
    pixels=np.zeros((200,300,3),np.uint8)
    ranges=target_ranges('red-balloon')
    cv2.circle(pixels,(100,100),5,(0,0,255),-1)
    assert not detect_balloons(pixels,ranges,min_diameter_px=24.,scale=.5)
    cv2.circle(pixels,(200,100),25,(0,0,255),-1)
    detections=detect_balloons(pixels,ranges,min_diameter_px=24.,scale=.5)
    assert len(detections)==1 and abs(detections[0].cx-200)<1.


def test_black_ring_test_is_separate_from_red_balloon_mode():
    image=np.full((240,320,3),230,np.uint8)
    cv2.circle(image,(160,120),45,(20,20,20),-1)
    cv2.circle(image,(160,120),12,(230,230,230),-1)
    assert not detect_balloons(image,target_ranges('red-balloon'),min_diameter_px=24.)
    detections=detect_balloons(image,target_ranges('black-round'),min_diameter_px=24.)
    assert len(detections)==1 and abs(detections[0].cx-160)<1.
    msg=detection_message(detections[0],1_000_000_000,'black_round_test_object')
    assert msg.detections[0].results[0].hypothesis.class_id=='black_round_test_object'


def test_message_preserves_source_timestamp_and_pixel_coordinates():
    msg=detection_message(candidate(),2_000_000_123)
    assert msg.header.stamp.sec==2 and msg.header.stamp.nanosec==123
    assert msg.detections[0].bbox.center.position.x==100.
    assert not detection_message(None,2_000_000_124).detections
    pixels=np.arange(90,dtype=np.uint8).reshape(5,6,3)[:,::2,:]
    image=bgr_to_image(pixels,msg.header.stamp,msg.header.frame_id)
    np.testing.assert_array_equal(image_to_bgr(image),pixels)


def test_yolo_display_message_preserves_boxes_confidence_and_source_header():
    proposal = YoloProposal((81., 15., 18., 24.), .91, 'red')
    message = yolo_proposal_message([proposal], 2_000_000_123, 'test_optical')
    assert message.header.frame_id == 'test_optical'
    assert message.header.stamp.sec == 2 and message.header.stamp.nanosec == 123
    detection = message.detections[0]
    assert detection.id == 'yolo_proposal' and detection.header == message.header
    assert (detection.bbox.center.position.x, detection.bbox.center.position.y) == (90., 27.)
    assert (detection.bbox.size_x, detection.bbox.size_y) == (18., 24.)
    assert detection.results[0].hypothesis.class_id == 'red'
    assert detection.results[0].hypothesis.score == .91


@pytest.mark.parametrize('argv',[['--process-fps','31'],['--freeze-sec','nan'],['--max-rate','101'],['--seconds','-1'],['--min-diameter','1001'],
                               ['--track-grace-sec','-1'],['--track-grace-sec','2.1'],['--track-grace-sec','nan'],
                               ['--balloon-diameter-m','0'],['--balloon-diameter-m','-0.3'],['--balloon-diameter-m','nan'],
                               ['--input-format','unknown']])
def test_bad_cli_parameters_are_rejected(argv):
    with pytest.raises(SystemExit):arguments(argv)


@pytest.mark.parametrize('integrated',[False,True])
@pytest.mark.parametrize('pixel_format',['mjpeg','nv12'])
@pytest.mark.parametrize('start_paused',[False,True])
def test_app_real_detector_contract_and_camera_loss(monkeypatch,integrated,pixel_format,start_paused):
    from balloon_locator import usb_capture,usb_gimbal_control,usb_balloon_tracker
    monkeypatch.setattr(usb_balloon_tracker,'ThreadPoolExecutor',InlineExecutor)
    frame=[None]
    capture_options=[]
    startup=[]
    class Capture:
        status='live'
        def __init__(self,*_,**kwargs):capture_options.append(kwargs)
        def start(self):startup.append('capture')
        def latest(self):return frame[0]
        def close(self):pass
    class Control:
        status='disabled';reason='not configured'
        def __init__(self,*_,**__):self.messages=[]
        def request(self,action):startup.append(action);return True
        def submit(self,message,*,continuity_ok=False):self.messages.append(message)
        def update(self):pass
        def details(self):return {}
        def set_video_receipt(self, stamp):pass
        def close(self):pass
    monkeypatch.setattr(usb_capture,'UsbCapture',Capture)
    monkeypatch.setattr(usb_gimbal_control,'GimbalControl',Control)
    argv=['--width','320','--height','240','--no-view']
    if start_paused:
        argv+=['--gimbal-serial','/offline/fake-gimbal','--gimbal-start-paused']
    if pixel_format != 'mjpeg':
        argv+=['--input-format',pixel_format]
    if integrated:
        argv+=['--allow-integrated-camera','--device','/dev/v4l/by-id/usb-HP_True_Vision_FHD_Camera-video-index0']
    args=arguments(argv)
    rclpy.init(args=[])
    node=UsbBalloonTracker(args)
    previews=[]
    node.preview=lambda image,header,label,**_:previews.append(label)
    try:
        assert startup == (['stop','capture'] if start_paused else ['capture'])
        for sequence in range(1,4):
            image=np.zeros((240,320,3),np.uint8)
            cv2.circle(image,(150+sequence,150),30,(0,0,255),-1)
            frame[0]=SimpleNamespace(image=image,sequence=sequence,received_monotonic=time.monotonic(),received_ns=time.time_ns())
            node.process()
        assert len(node.control.messages[-1].detections)==1
        assert 'TARGET CONFIRMED' in previews[-1]
        assert ('LIVE LAPTOP CAMERA TEST' if integrated else 'LIVE A8') in previews[-1]
        expected_options={'input_format':pixel_format}
        if integrated:
            expected_options['allow_integrated_camera']=True
        assert capture_options==[expected_options]
        assert node.control.messages[-1].header.frame_id==('webcam_optical' if integrated else 'a8_camera_optical')
        assert not node.position.valid and node.args.gimbal_ip is None
        frame[0]=None
        node.process()
        assert not node.control.messages[-1].detections
        assert node.selector.previous is None
        assert 'DISCONNECTED' in previews[-1]
    finally:
        node.close()
        rclpy.shutdown()


@pytest.mark.parametrize('argv', [
    ['--gimbal-start-paused'],
    ['--gimbal-serial', '/offline/fake-gimbal', '--gimbal-start-paused', '--gimbal-patrol'],
])
def test_paused_start_requires_serial_and_cannot_auto_patrol(argv):
    with pytest.raises(SystemExit):
        arguments(argv)


def test_control_cleanup_error_still_releases_camera_and_node():
    released=[]
    def fail():
        released.append('control')
        raise RuntimeError('stop failure')
    node=SimpleNamespace(control=SimpleNamespace(close=fail),
                         capture=SimpleNamespace(close=lambda:released.append('capture')),
                         _detector_worker=SimpleNamespace(shutdown=lambda **_:released.append('worker')),
                         destroy_node=lambda:released.append('node'))
    with pytest.raises(RuntimeError,match='stop failure'):
        UsbBalloonTracker.close(node)
    assert released==['control','capture','worker','node']


def scene(mode='red-balloon', center=(160,120), size=(240,320), radius=30):
    image=np.full((*size,3),230,np.uint8)
    color=(0,0,255) if mode=='red-balloon' else (20,20,20)
    cv2.circle(image,center,radius,color,-1)
    return image


class FakeTracker:
    def init(self,image,bbox):
        self.shape,self.box=image.shape,bbox
        self.ok=True
        self.updates=0
    def update(self,image):
        self.updates+=1
        return self.ok,self.box


def confirmed_tracking(mode='red-balloon', image=None, grace=.8):
    clock=[10.]
    trackers=[]
    def factory():
        tracker=FakeTracker()
        trackers.append(tracker)
        return tracker
    image=scene(mode) if image is None else image
    ranges=target_ranges(mode)
    detections=detect_balloons(image,ranges,min_diameter_px=24.)
    assert len(detections)==1
    selector=TargetConfirmation(clock=lambda:clock[0])
    continuity=TargetContinuity(selector,ranges,grace,clock=lambda:clock[0],tracker_factory=factory)
    for index in range(3):
        clock[0]=10.+index*.1
        target=continuity.update(image,detections,clock[0])
        assert (target is not None)==(index==2)
    return continuity,clock,trackers,image,detections


@pytest.mark.parametrize('mode',['red-balloon','black-round'])
def test_fresh_tracker_box_restores_source_coordinates_and_has_no_measured_diameter(mode):
    image=scene(mode,center=(900,500),size=(1080,1920),radius=60)
    continuity,clock,trackers,_,detections=confirmed_tracking(mode,image)
    tracker=trackers[0]
    assert tracker.shape==(540,960,3)
    x,y,w,h=tracker.box
    tracker.box=(x+5,y+3,w,h)
    clock[0]+=.1
    target=continuity.update(scene(mode,(910,506),(1080,1920),60),[],clock[0])
    assert target.source=='tracked' and target.observed_diameter_px is None
    assert target.bbox==((x+5)*2,(y+3)*2,w*2,h*2)
    msg=detection_message(target,123)
    assert msg.detections[0].bbox.size_x==w*2 and msg.detections[0].bbox.size_y==h*2
    assert msg.detections[0].results[0].hypothesis.class_id=='balloon_tracked'
    assert len(trackers)==1 and tracker.updates==1


def test_dropout_deadline_and_far_candidate_do_not_extend_original_confirmation():
    continuity,clock,trackers,image,detections=confirmed_tracking()
    last=clock[0]
    for step in range(1,8):
        clock[0]=last+step*.1
        target=continuity.update(image,[candidate(500.)],clock[0])
        assert target.source=='tracked'
        assert continuity.last_confirmed==last
    clock[0]=last+.8001
    assert continuity.update(image,[],clock[0]) is None
    assert continuity.tracker is None and continuity.selector.previous is None
    for index in range(3):
        clock[0]+=.1
        reacquired=continuity.update(image,detections,clock[0])
        assert (reacquired is not None)==(index==2)
    assert len(trackers)==2


def test_continuous_strict_detections_update_csrt_without_reinitializing():
    continuity,clock,trackers,image,detections=confirmed_tracking()
    for _ in range(12):
        clock[0]+=.1
        target=continuity.update(image,detections,clock[0])
        assert target.source=='detected' and target.observed_diameter_px==detections[0].diameter_px
    assert len(trackers)==1 and trackers[0].updates==12


def test_continuity_resizes_only_confirmed_target_or_active_tracker(monkeypatch):
    image = scene(center=(900,500),size=(1080,1920),radius=60)
    resized = []
    resize = TargetContinuity._small
    monkeypatch.setattr(TargetContinuity, '_small', staticmethod(
        lambda frame: (resized.append(frame.shape), resize(frame))[1]))
    clock = [10.]
    continuity = TargetContinuity(TargetConfirmation(clock=lambda:clock[0]),
        target_ranges('red-balloon'), clock=lambda:clock[0], tracker_factory=FakeTracker)
    assert continuity.update(image, [], clock[0]) is None
    detections = detect_balloons(image, continuity.ranges, min_diameter_px=24.)
    for step in range(1,4):
        clock[0] += .1
        target = continuity.update(image, detections, clock[0])
        assert bool(resized) == (step == 3)
    assert target.source == 'detected' and len(resized) == 1
    clock[0] += .1
    assert continuity.update(image, [], clock[0]).source == 'tracked'
    assert len(resized) == 2 and continuity.tracker.updates == 1


def test_nearby_nonoverlapping_contour_cannot_extend_tracking_grace():
    continuity,clock,_,image,_=confirmed_tracking()
    last=continuity.last_confirmed
    adjacent=Detection(215.,120.,61.,.9,.9,(185.,90.,61.,61.))
    assert continuity._near(adjacent.bbox,continuity.bbox)
    assert continuity._overlap(adjacent.bbox,continuity.bbox)<.3
    clock[0]+=.1
    target=continuity.update(image,[adjacent],clock[0])
    assert target.source=='tracked' and continuity.last_confirmed==last


def test_detection_topic_keeps_measured_ellipse_contract_and_tracking_uses_actual_box():
    measurements,tracking,commands=[],[],[]
    node=SimpleNamespace(args=SimpleNamespace(target='red-balloon'),
                         detections=SimpleNamespace(publish=measurements.append),
                         tracking_targets=SimpleNamespace(publish=tracking.append),
                         control=SimpleNamespace(submit=commands.append))
    observation=Detection(101.,102.,31.,.9,.8,(84.,85.,34.,36.))
    target=TargetContinuity._detected(observation)
    UsbBalloonTracker.emit(node,target,123)
    measured=measurements[-1].detections[0].bbox
    actual=tracking[-1].detections[0].bbox
    assert (measured.center.position.x,measured.center.position.y)==(101.,102.)
    assert measured.size_x==measured.size_y==31.
    assert (actual.center.position.x,actual.center.position.y)==(101.,103.)
    assert (actual.size_x,actual.size_y)==(34.,36.)
    UsbBalloonTracker.emit(node,TrackingTarget((90.,90.,35.,36.),0.,'tracked'),124)
    assert not measurements[-1].detections
    assert tracking[-1].detections and commands[-1] is tracking[-1]
    assert tracking[-1].detections[0].results[0].hypothesis.class_id=='balloon_tracked'


@pytest.mark.parametrize('box',[(-1,90,61,61),(130,90,float('nan'),61),
                              (0,0,300,220),(250,170,61,61)])
def test_invalid_or_implausible_tracker_box_is_immediately_lost(box):
    continuity,clock,trackers,image,detections=confirmed_tracking()
    trackers[0].box=box
    clock[0]+=.1
    assert continuity.update(image,detections,clock[0]) is None
    assert continuity.tracker is None and continuity.selector.streak==0


def test_tracker_failure_requires_three_new_detections_even_when_contours_exist():
    continuity,clock,trackers,image,detections=confirmed_tracking()
    trackers[0].ok=False
    clock[0]+=.1
    assert continuity.update(image,detections,clock[0]) is None
    for index in range(3):
        clock[0]+=.1
        target=continuity.update(image,detections,clock[0])
        assert (target is not None)==(index==2)
    assert len(trackers)==2


@pytest.mark.parametrize('mode',['red-balloon','black-round'])
@pytest.mark.parametrize('appearance',['missing','all_background','too_little'])
def test_tracking_rejects_lost_color_and_uniform_target_colored_background(mode,appearance):
    continuity,clock,_,image,_=confirmed_tracking(mode)
    if appearance=='all_background':
        image[:]=(0,0,255) if mode=='red-balloon' else (20,20,20)
    else:
        image[:]=230
        if appearance=='too_little':
            cv2.circle(image,(160,120),6,(0,0,255) if mode=='red-balloon' else (20,20,20),-1)
    clock[0]+=.1
    assert continuity.update(image,[],clock[0]) is None
    assert continuity.tracker is None


@pytest.mark.parametrize('fault',['stale','duplicate','gap','processing_delay'])
def test_tracking_never_refreshes_stale_duplicate_or_delayed_input(fault):
    continuity,clock,trackers,image,_=confirmed_tracking()
    stamp=clock[0]+.1
    if fault=='duplicate':stamp=clock[0]
    if fault=='gap':stamp=clock[0]+.6
    clock[0]=stamp+(.6 if fault=='stale' else 0)
    if fault=='processing_delay':
        def slow(_):
            clock[0]+=.6
            return True,trackers[0].box
        trackers[0].update=slow
    assert continuity.update(image,[],stamp) is None
    assert continuity.tracker is None


def test_zero_grace_keeps_strict_confirmation_and_never_creates_tracker():
    continuity,clock,trackers,image,_=confirmed_tracking(grace=0)
    assert not trackers
    clock[0]+=.1
    assert continuity.update(image,[],clock[0]) is None


def test_installed_csrt_tracks_translated_in_memory_object_without_contour_reconfirmation():
    clock=[10.]
    ranges=target_ranges('red-balloon')
    selector=TargetConfirmation(clock=lambda:clock[0])
    continuity=TargetContinuity(selector,ranges,clock=lambda:clock[0])
    image=scene()
    detections=detect_balloons(image,ranges,min_diameter_px=24.)
    for index in range(3):
        clock[0]=10.+index*.1
        target=continuity.update(image,detections,clock[0])
    assert target.source=='detected'
    for offset in (4,8,12):
        clock[0]+=.1
        target=continuity.update(scene(center=(160+offset,120)),[],clock[0])
        assert target is not None and target.source=='tracked'
        x,y,w,h=target.bbox
        assert abs(x+w/2-(160+offset))<8 and abs(y+h/2-120)<8


@pytest.fixture
def calibrated_app(monkeypatch,tmp_path):
    from balloon_locator import usb_capture,usb_gimbal_control,usb_balloon_tracker
    monkeypatch.setattr(usb_balloon_tracker,'ThreadPoolExecutor',InlineExecutor)
    path=tmp_path/'measured_camera.yaml'
    path.write_text(json.dumps(dict(image_width=320,image_height=240,distortion_model='plumb_bob',
        camera_matrix=dict(rows=3,cols=3,data=[200.,0.,160.,0.,200.,120.,0.,0.,1.]),
        distortion_coefficients=dict(rows=1,cols=5,data=[.12,0.,0.,0.,0.]),
        rectification_matrix=dict(rows=3,cols=3,data=np.eye(3).ravel().tolist()),
        projection_matrix=dict(rows=3,cols=4,data=[200.,0.,160.,0.,0.,200.,120.,0.,0.,0.,1.,0.]))))
    frame=[None]
    options=[]
    class Capture:
        status='fake capture for offline test'
        def __init__(self,*_,**kwargs):options.append(kwargs)
        def start(self):pass
        def latest(self):return frame[0]
        def close(self):pass
    class Control:
        status='disabled';reason='offline test; no network'
        def __init__(self,*_,**__):self.messages=[]
        def submit(self,message,*,continuity_ok=False):self.messages.append(message)
        def update(self):pass
        def details(self):return {}
        def set_video_receipt(self, stamp):pass
        def close(self):pass
    monkeypatch.setattr(usb_capture,'UsbCapture',Capture)
    monkeypatch.setattr(usb_gimbal_control,'GimbalControl',Control)
    rclpy.init(args=[])
    node=UsbBalloonTracker(arguments(['--width','320','--height','240','--confirm-frames','1',
                                     '--track-grace-sec','0','--no-view',
                                     '--calibration-file',str(path),'--balloon-diameter-m','.3']))
    images,info,positions,previews=[],[],[],[]
    node.raw=SimpleNamespace(get_subscription_count=lambda:1,publish=images.append)
    node.camera_info=SimpleNamespace(publish=info.append)
    node.position_pub=SimpleNamespace(publish=positions.append)
    node.preview=lambda image,header,label,**_:previews.append((image,header,label))
    try:
        yield node,frame,images,info,positions,previews,options
    finally:
        node.close()
        rclpy.shutdown()
        path.unlink(missing_ok=True)


@pytest.mark.parametrize('photo_test', [False, True])
def test_ambiguous_result_clears_continuity_photo_coordinates_and_control(
        calibrated_app, monkeypatch, photo_test):
    node, _, _, _, positions, previews, _ = calibrated_app
    frame = SimpleNamespace(sequence=1, received_monotonic=time.monotonic(), received_ns=time.time_ns())
    node.apply_detection(frame, scene(), ([candidate()], None, [], {}))
    assert node.position.valid and len(positions) == 1
    node.args.photo_test = photo_test
    node.photo_range = {'range_m': 3.}
    visual = SimpleNamespace(bbox=(85.,85.,30.,30.), confidence=.9,
                             class_id='red', source='detected', age_sec=0.)
    node.last_visual_target = visual
    resets, packets = [], []
    monkeypatch.setattr(node.continuity, 'reset', lambda: resets.append(True))
    monkeypatch.setattr(node.continuity, 'update',
                        lambda *_: pytest.fail('ambiguous target must not reach CSRT/confirmation'))
    node.status_pub = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    node.last_status_time = 0.
    frame.sequence += 1
    node.apply_detection(frame, scene(), ([candidate()], visual,
        [YoloProposal(visual.bbox,.9,'red')], {'tracking_ambiguous': True}))
    assert resets and len(positions) == 1
    assert node.photo_range is None and node.last_visual_target is None
    assert node.last_yolo_proposals == [] and node._last_target is None
    assert not node.control.messages[-1].detections
    assert not node.position.valid and node.position.reason == 'tracking_ambiguous'
    assert node.processing_state == 'tracking_ambiguous'
    assert packets[-1]['visual_state'] == 'ambiguous'
    assert 'AMBIGUOUS' in previews[-1][2]


def test_calibrated_detection_raw_preview_and_coordinates_share_rectified_image_header(calibrated_app,monkeypatch):
    from balloon_locator import detector_backend as implementation
    node,frame,images,info,positions,previews,options=calibrated_app
    image=scene(center=(220,155))
    expected=node.calibration.rectify(image)
    observed=[]
    detector=implementation.detect_balloons
    def inspect(pixels,*args,**kwargs):
        observed.append(pixels.copy())
        return detector(pixels,*args,**kwargs)
    monkeypatch.setattr(implementation,'detect_balloons',inspect)
    stamp=time.time_ns()
    frame[0]=SimpleNamespace(image=image,sequence=1,received_monotonic=time.monotonic(),
                             received_ns=stamp,native_size=(320,240))
    node.process()
    assert options==[{'require_native_size':True,'input_format':'mjpeg'}]
    assert node.position.valid and len(positions)==len(info)==len(images)==1
    np.testing.assert_array_equal(observed[0],expected)
    np.testing.assert_array_equal(image_to_bgr(images[0]),expected)
    # The preview uses the same corrected background; only contour annotations differ.
    np.testing.assert_array_equal(previews[0][0][:50],expected[:50])
    assert positions[0].header==info[0].header==images[0].header==previews[0][1]
    assert positions[0].header.frame_id=='a8_camera_optical'
    assert positions[0].header.stamp.sec*1_000_000_000+positions[0].header.stamp.nanosec==stamp
    assert list(info[0].d)==[0.]*5
    assert positions[0].point.x>0 and positions[0].point.y>0 and positions[0].point.z>0


@pytest.mark.parametrize('failure', ['disconnect', 'repeated', 'calibration', 'processing_delay'])
def test_yolo_only_display_never_becomes_measurement_control_or_range_and_clears(calibrated_app, monkeypatch, failure):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, _, _, positions, _, _ = calibrated_app
    proposals, measurements, reports = [], [], []
    node.yolo_proposals_pub = SimpleNamespace(publish=proposals.append)
    node.detections = SimpleNamespace(publish=measurements.append)
    node.status_pub = SimpleNamespace(publish=lambda message: reports.append(json.loads(message.data)))
    clock = [time.monotonic()]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    def infer(*_, **__):
        node.detector.last_proposals = [YoloProposal((140., 110., 40., 50.), .91, 'red')]
        return []
    node.detector.backend = 'yolo_opencv'
    monkeypatch.setattr(node.detector, 'detect', infer)
    frame[0] = SimpleNamespace(image=np.zeros((240, 320, 3), np.uint8), sequence=1,
                               received_monotonic=clock[0], received_ns=time.time_ns(), native_size=(320, 240))
    node.process()
    assert len(proposals[-1].detections) == 1
    assert proposals[-1].header == measurements[-1].header
    assert not measurements[-1].detections and not node.control.messages[-1].detections
    assert not positions and not node.position.valid
    assert reports[-1]['yolo_proposals'] == 1 and reports[-1]['yolo_confidence_max'] == .91
    clock[0] += 3.
    if failure == 'disconnect':
        frame[0] = None
    else:
        frame[0].sequence += 1
        frame[0].received_monotonic = clock[0]
        frame[0].received_ns += 3_000_000_000
        if failure == 'calibration':
            frame[0].native_size = None
        elif failure == 'processing_delay':
            frame[0].image += 20
            def delayed(*args, **kwargs):
                result = infer(*args, **kwargs)
                clock[0] += .6
                return result
            monkeypatch.setattr(node.detector, 'detect', delayed)
    node.process()
    assert not proposals[-1].detections and node.last_yolo_proposals == []
    assert not measurements[-1].detections and not node.control.messages[-1].detections
    assert not positions and not node.position.valid
    assert reports[-1]['yolo_proposals'] == 0 and reports[-1]['yolo_confidence_max'] is None


@pytest.mark.parametrize('native_size',[None,(640,480)])
def test_unverified_or_mismatched_native_input_blocks_all_calibrated_observations(calibrated_app,native_size):
    node,frame,images,info,positions,previews,_=calibrated_app
    frame[0]=SimpleNamespace(image=scene(),sequence=1,received_monotonic=time.monotonic(),
                             received_ns=time.time_ns(),native_size=native_size)
    node.process()
    assert not node.position.valid and node.position.reason=='native_resolution_unverified_or_mismatch'
    assert not images and not info and not positions
    assert not node.control.messages[-1].detections and 'BLOCKED' in previews[-1][2]
    assert node.preview_received_ns is None  # The generated diagnostic is not a camera frame.


def test_processing_over_freshness_limit_reports_delay_and_never_emits_coordinates(calibrated_app,monkeypatch):
    from balloon_locator import usb_balloon_tracker as implementation
    node,frame,_,_,positions,previews,_=calibrated_app
    clock=[time.monotonic()]
    reports=[]
    node.report=lambda video,*_:reports.append(video)
    monkeypatch.setattr(implementation.time,'monotonic',lambda:clock[0])
    image=scene()
    observation=detect_balloons(image,node.ranges,min_diameter_px=24.)[0]
    def delayed_tracking(*_):
        clock[0]+=.6
        return TargetContinuity._detected(observation)
    monkeypatch.setattr(node.continuity,'update',delayed_tracking)
    frame[0]=SimpleNamespace(image=image,sequence=1,received_monotonic=clock[0],
                             received_ns=time.time_ns(),native_size=(320,240))
    node.process()
    assert not node.control.messages[-1].detections and not positions
    assert not node.position.valid and node.position.reason=='processing_stale'
    assert reports==['live'] and node.processing_state=='processing_stale'
    assert 'PROCESSING DELAY' in previews[-1][2]


def test_tracking_only_and_camera_loss_never_republish_previous_metric_position(calibrated_app,monkeypatch):
    node,frame,_,_,positions,_,_=calibrated_app
    image=scene()
    for sequence in (1,2):
        frame[0]=SimpleNamespace(image=image,sequence=sequence,received_monotonic=time.monotonic(),
                                 received_ns=time.time_ns(),native_size=(320,240))
        if sequence==2:
            monkeypatch.setattr(node.continuity,'update',lambda *_:TrackingTarget((130.,90.,61.,61.),0.,'tracked'))
        node.process()
    assert len(positions)==1
    assert not node.position.valid and node.position.reason=='tracking_only_no_measured_diameter'
    frame[0]=None
    node.process()
    assert len(positions)==1 and node.position.reason=='no_fresh_image'


def test_calibration_options_preserve_unconfigured_pixel_defaults():
    args=arguments([])
    assert args.calibration_file is None and args.balloon_diameter_m is None and args.gimbal_ip is None
    assert args.loaded_field_profile is None
    assert not args.allow_integrated_camera
    assert args.viewer=='dashboard' and not args.no_view
    assert (args.width,args.height,args.process_fps)==(1280,720,30)
    assert arguments(['--viewer','rqt']).viewer=='rqt'
    assert not arguments(['--viewer','rqt']).mirror_view
    assert arguments(['--no-view']).no_view
    assert args.mirror_view
    assert not arguments(['--no-mirror-view']).mirror_view
    assert arguments(['--mirror-view']).mirror_view
    with pytest.raises(SystemExit):
        arguments(['--mirror-view','--viewer','rqt'])


@pytest.mark.parametrize('verified', [None, False, True])
def test_report_exposes_only_explicit_profile_calibration_declaration(calibrated_app, verified):
    node, *_ = calibrated_app
    reports = []
    node.args.loaded_field_profile = (None if verified is None else
        SimpleNamespace(locator_parameters={'calibration_valid': verified}))
    node.status_pub = SimpleNamespace(publish=lambda msg: reports.append(json.loads(msg.data)))
    node.last_status_time = -float('inf')
    node.report('live')
    assert reports[-1]['field_calibration_valid'] is (verified is True)
    assert reports[-1]['locator_enabled'] is (verified is not None)


def test_serial_yolo_aiming_is_explicit_and_keeps_metric_calibration_unset():
    args = arguments(['--detector-backend','yolo_opencv','--gimbal-serial','/test/gimbal'])
    assert args.gimbal_serial == '/test/gimbal' and args.gimbal_ip is None
    assert args.max_rate == 23. and args.gimbal_baud == 115200
    assert arguments(['--gimbal-ip','192.168.144.25']).max_rate == 15.
    assert arguments(['--gimbal-serial','/test/gimbal','--max-rate','15']).max_rate == 15.
    assert args.calibration_file is None and args.balloon_diameter_m is None
    assert arguments(['--input-fps','10']).process_fps == 10
    for extra in (['--max-rate','24'], ['--max-rate','7.5'], ['--max-rate','nan'], ['--max-rate','5'],
                  ['--gimbal-baud','0'], ['--gimbal-ip','192.168.144.25']):
        with pytest.raises(SystemExit):
            arguments(['--gimbal-serial','/test/gimbal',*extra])


@pytest.mark.parametrize('case',['fresh','predicted_only','ambiguous','multiple','stale','outside','weak'])
def test_yolo_aiming_uses_current_box_without_metric_or_predicted_target(calibrated_app, case):
    node, _, _, _, positions, _, _ = calibrated_app
    node.args.detector_backend = 'yolo_opencv'
    node.args.photo_test = True
    proposal = dict(bbox=(180.,80.,40.,50.),confidence=.9)
    status = dict(aiming_proposals=[proposal])
    if case == 'predicted_only': status['aiming_proposals'] = []
    if case == 'ambiguous': status['tracking_ambiguous'] = True
    if case == 'multiple': status['aiming_proposals'] = [proposal, proposal]
    if case == 'outside': proposal['bbox'] = (300.,80.,40.,50.)
    if case == 'weak': proposal['confidence'] = .2
    now = time.monotonic()
    frame = SimpleNamespace(sequence=5, received_monotonic=now-(.6 if case=='stale' else 0),
                            received_ns=time.time_ns())
    node.apply_detection(frame,scene(),([],None,[],status))
    assert len(node.control.messages) == 1  # No empty metric message resets lock first.
    command = node.control.messages[-1]
    assert bool(command.detections) == (case == 'fresh')
    assert not positions and not node.position.valid
    if case == 'fresh':
        detected = command.detections[0]
        assert detected.id == 'yolo_observed'
        assert detected.bbox.center.position.x == 200.
        assert detected.bbox.center.position.y == 105.
        assert detected.results[0].hypothesis.class_id == 'balloon'
        assert command.header.stamp == rclpy.time.Time(nanoseconds=frame.received_ns).to_msg()


@pytest.mark.parametrize('case', ['strong', 'miss', 'longer_miss', 'slower_frame', 'associated_weak', 'new', 'ambiguous', 'gmc_unknown',
    'gmc_disabled', 'reacquired', 'temporal_disabled', 'stale', 'future', 'replayed',
    'sequence_replayed', 'frame_gap', 'different_raw_box', 'multiple', 'weak',
    'old_prediction', 'prediction_with_proposal', 'missing_snapshot'])
def test_gimbal_continuity_requires_current_existing_visual_identity(calibrated_app, case):
    node, _, _, _, positions, _, _ = calibrated_app
    node.args.detector_backend = 'yolo_opencv'
    node.args.photo_test = True
    now = time.monotonic()
    node._result_frame = SimpleNamespace(sequence=4, received_monotonic=now-.05)
    box = (180., 80., 40., 50.)
    visual = SimpleNamespace(bbox=box, confidence=.9, class_id='balloon', source='detected', age_sec=0.)
    status = dict(visual_control_continuity=True, visual_observed_bbox=box,
        visual_observation_age_sec=0., aiming_proposals=[dict(bbox=box, confidence=.9)],
        camera_motion=dict(enabled=True, valid=True), tracking_ambiguous=False, visual_reacquired=False)
    if case in ('miss', 'longer_miss', 'old_prediction'):
        visual.source, visual.age_sec = 'predicted', {'miss': .1, 'longer_miss': .6, 'old_prediction': .81}[case]
        status['aiming_proposals'] = []
        status['visual_observation_age_sec'] = visual.age_sec
    if case == 'prediction_with_proposal': visual.source, visual.age_sec = 'predicted', .1
    if case == 'associated_weak':
        visual.confidence, status['aiming_proposals'] = .2, []
    if case == 'sequence_replayed': node._result_frame.sequence = 5
    if case == 'frame_gap': node._result_frame.received_monotonic = now-.51
    if case == 'slower_frame': node._result_frame.received_monotonic = now-.35
    if case == 'new': status['visual_control_continuity'] = False
    if case == 'missing_snapshot': status.pop('visual_control_continuity')
    if case == 'ambiguous': status['tracking_ambiguous'] = True
    if case == 'gmc_unknown': status['camera_motion']['valid'] = False
    if case == 'gmc_disabled': status['camera_motion']['enabled'] = False
    if case == 'reacquired': status['visual_reacquired'] = True
    if case == 'temporal_disabled': node.args.yolo_temporal_tracking = False
    if case == 'different_raw_box': status['visual_observed_bbox'] = (181., 80., 40., 50.)
    if case == 'multiple': status['aiming_proposals'] *= 2
    if case == 'weak': status['aiming_proposals'][0]['confidence'] = .2
    age = {'stale': .6, 'future': -.6, 'replayed': .05}.get(case, 0.)
    frame = SimpleNamespace(sequence=5, received_monotonic=now-age, received_ns=time.time_ns())
    sent = []
    node.control.submit = lambda message, *, continuity_ok=False: sent.append((message, continuity_ok))
    node.apply_detection(frame, scene(), ([], visual, [], status))
    assert len(sent) == 1
    assert sent[0][1] is (case in ('strong', 'miss', 'longer_miss', 'slower_frame', 'associated_weak'))
    if case in ('miss', 'longer_miss', 'associated_weak', 'old_prediction', 'ambiguous', 'multiple', 'weak', 'stale', 'future'):
        assert not sent[0][0].detections  # Predictions never become aiming observations.
    assert not positions and not node.position.valid


def test_infer_snapshots_existing_confirmed_track_before_association(calibrated_app):
    from balloon_locator.visual_tracking import TemporalVisualTracker
    node, *_ = calibrated_app
    tracker = TemporalVisualTracker(confirm_frames=3)
    proposal = YoloProposal((140., 100., 40., 40.), .9, 'balloon')
    model = SimpleNamespace(visual_tracker=tracker, last_proposals=[proposal], last_aiming_proposals=[proposal],
        last_camera_motion=dict(enabled=True, valid=True), last_visual_target=None, reset_before_detection=False)
    def detect(image, _ranges, *, stamp, **_):
        if model.reset_before_detection:
            tracker.reset()
        tracker.begin(image.shape[:2], stamp, camera_motion=np.eye(2, 3),
                      camera_motion_unknown=not model.last_camera_motion['valid'])
        model.last_visual_target = tracker.update(model.last_proposals)
        model.last_tracking_ambiguous, model.last_reacquired = tracker.ambiguous, tracker.reacquired
        model.last_observed_bbox = tracker.last_observed_bbox
        return []
    model.detect = detect
    node.detector = model
    flags = [node.infer(scene(), 10.+i*.05)[3].get('visual_control_continuity') for i in range(4)]
    assert flags == [False, False, False, True]
    model.last_proposals = model.last_aiming_proposals = []
    assert node.infer(scene(), 10.2)[3]['visual_control_continuity'] is True
    model.last_proposals = model.last_aiming_proposals = [proposal]
    assert node.infer(scene(), 10.25)[3]['visual_control_continuity'] is True
    model.last_camera_motion['valid'] = False
    assert node.infer(scene(), 10.3)[3]['visual_control_continuity'] is False
    model.last_camera_motion['valid'] = True
    tracker.confirm_frames = 1
    model.reset_before_detection = True
    assert node.infer(scene(), 10.35)[3]['visual_control_continuity'] is False


def test_confirmed_yolo_metrics_do_not_depend_on_failing_csrt(calibrated_app, monkeypatch, tmp_path):
    """Real pipeline/association/contours with an injected CPU-only YOLO response."""
    from balloon_locator.detector_backend import DetectionPipeline
    node, _, _, _, positions, _, _ = calibrated_app
    clock = [time.monotonic()]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    node.args.detector_backend = 'yolo_opencv'
    node.args.confirm_frames = 3
    node.selector = TargetConfirmation(3, clock=lambda: clock[0])
    trackers = []
    class FailedTracker(FakeTracker):
        def __init__(self): trackers.append(self)
        def update(self, image):
            self.updates += 1
            return False, self.box
    node.continuity = TargetContinuity(node.selector, node.ranges, .8,
        clock=lambda: clock[0], tracker_factory=FailedTracker)
    class Array:
        def __init__(self, values): self.values = np.asarray(values)
        def numpy(self): return self.values
    class CpuModel:
        names, task = {0: 'balloon'}, 'detect'
        confidence = .9
        def predict(self, **kwargs):
            pixels = kwargs['source']
            contours = detect_balloons(pixels, node.ranges, min_diameter_px=24.)
            boxes = SimpleNamespace(
                xyxy=Array(np.asarray([[x,y,x+w,y+h] for x,y,w,h in
                    (d.bbox for d in contours)]).reshape(-1,4)),
                conf=Array([self.confidence]*len(contours)), cls=Array([0]*len(contours)))
            boxes.cpu = lambda: boxes
            return [SimpleNamespace(boxes=boxes, orig_shape=pixels.shape[:2])]
    path = tmp_path/'injected.pt'
    path.write_bytes(b'not loaded; model factory is injected')
    node.detector = DetectionPipeline('yolo_opencv', yolo_model_path=str(path), yolo_class_id=0,
        model_factory=lambda _: CpuModel(), temporal_tracking=True, confirm_frames=3)
    image = scene()
    metrics = []
    for index in range(15):
        clock[0] += .01
        frame = SimpleNamespace(sequence=index, received_monotonic=clock[0],
                                received_ns=time.time_ns()+index*10_000_000)
        before = len(positions)
        result = node.infer(image, frame.received_monotonic)
        assert len(result[0]) == 1
        node.apply_detection(frame, image, result)
        metrics.append(len(positions) > before)
    assert metrics == [False, False]+[True]*13
    assert not trackers  # YOLO already owns temporal association; no second CSRT gate.
    assert len(node.control.messages) == 15 and all(m.detections for m in node.control.messages)
    assert node._last_target.observed_detection is result[0][0]
    assert node._last_target.observed_diameter_px == result[0][0].diameter_px
    # A strong contour elsewhere must not become the old target's measurement.
    clock[0] += .51  # Make the real periodic overview due; keep association alive.
    jumped = scene(center=(270,120))
    result = node.infer(jumped, clock[0])
    assert len(node.detector.last_proposals) == 1  # Unrelated object remains diagnostic only.
    assert not node.detector.last_aiming_proposals
    assert not result[0] and result[1].source == 'predicted'
    frame = SimpleNamespace(sequence=16,received_monotonic=clock[0],received_ns=time.time_ns())
    node.apply_detection(frame,jumped,result)
    assert len(positions) == 13
    # Reacquisition uses the new original contour; weak observations and blank
    # frames may retain a visual box but never renew metric coordinates.
    for index, confidence in enumerate((.9,.2,None)):
        clock[0] += .01
        node.detector.model.confidence = confidence or .9
        pixels = image if confidence is not None else np.full_like(image,230)
        result = node.infer(pixels,clock[0])
        frame = SimpleNamespace(sequence=17+index,received_monotonic=clock[0],received_ns=time.time_ns())
        node.apply_detection(frame,pixels,result)
        assert len(positions) == 14
        assert (node._last_target is not None) == (confidence == .9)
    clock[0] += .51
    competing = image.copy()
    cv2.circle(competing,(220,120),25,(0,0,255),-1)
    result = node.infer(competing,clock[0])
    assert result[3]['tracking_ambiguous']
    frame = SimpleNamespace(sequence=20,received_monotonic=clock[0],received_ns=time.time_ns())
    node.apply_detection(frame,competing,result)
    assert len(positions) == 14 and not node.control.messages[-1].detections
    assert not trackers


@pytest.mark.parametrize('case', ['fresh', 'pending', 'prediction', 'weak', 'wrong_association',
    'multiple_proposals', 'multiple_contours', 'unrelated_contour', 'stale', 'future', 'replayed',
    'ambiguous', 'temporal_disabled'])
def test_yolo_metric_requires_unique_current_associated_contour(calibrated_app, case):
    node, _, _, _, positions, _, _ = calibrated_app
    node.args.detector_backend = 'yolo_opencv'
    image = scene()
    contours = detect_balloons(image, node.ranges, min_diameter_px=24.)
    observed = contours[0].bbox
    # Smoothed visual width deliberately differs: it must never be the diameter.
    visual = SimpleNamespace(bbox=(120.,80.,81.,81.), confidence=.9,
                             class_id='balloon', source='detected', age_sec=0.)
    proposal = dict(bbox=observed, confidence=.9)
    status = dict(aiming_proposals=[proposal], visual_observed_bbox=observed,
                  visual_observation_age_sec=0.)
    if case == 'pending': visual = None
    if case == 'prediction': visual.source, visual.age_sec = 'predicted', .1
    if case == 'weak': proposal['confidence'] = .2
    if case == 'wrong_association': status['visual_observed_bbox'] = (20.,20.,61.,61.)
    if case == 'multiple_proposals': status['aiming_proposals'] += [dict(bbox=(20.,20.,61.,61.),confidence=.9)]
    if case == 'multiple_contours': contours += [candidate(50.)]
    if case == 'unrelated_contour': contours = [candidate(50.)]
    if case == 'ambiguous': status['tracking_ambiguous'] = True
    if case == 'temporal_disabled': node.args.yolo_temporal_tracking = False
    received = time.monotonic()+({'stale':-.6,'future':.6}.get(case,0.))
    frame = SimpleNamespace(sequence=1, received_monotonic=received, received_ns=time.time_ns())
    if case == 'replayed': node._result_frame = frame
    node.apply_detection(frame, image, (contours,visual,[],status))
    assert bool(positions) == (case in ('fresh', 'temporal_disabled'))
    if case in ('fresh', 'temporal_disabled'):
        assert node._last_target.observed_detection is contours[0]
        assert node._last_target.observed_diameter_px == contours[0].diameter_px
        assert node._last_target.bbox == contours[0].bbox


def test_photo_test_requires_explicit_size_and_keeps_fov_assumption_separate():
    args = arguments(['--detector-backend', 'yolo_opencv', '--photo-test',
                      '--balloon-diameter-m', '.30', '--photo-test-hfov-deg', '60'])
    assert args.photo_test and args.yolo_temporal_tracking
    assert args.balloon_diameter_m == .30 and args.photo_test_hfov_deg == 60
    assert args.calibration_file is None and args.gimbal_ip is None
    for extra in ([], ['--balloon-diameter-m', '.3', '--photo-test-hfov-deg', 'nan'],
                  ['--balloon-diameter-m', '.3', '--photo-test-hfov-deg', '180']):
        with pytest.raises(SystemExit):
            arguments(['--detector-backend', 'yolo_opencv', '--photo-test', *extra])


def test_photo_test_requires_native_capture_before_assuming_full_image_fov(monkeypatch):
    from balloon_locator import usb_capture,usb_balloon_tracker
    options=[]
    class CaptureBoundaryReached(Exception):
        pass
    def capture(*args,**kwargs):
        options.append((args,kwargs))
        raise CaptureBoundaryReached  # Inspect the contract without opening any device.
    monkeypatch.setattr(usb_capture,'UsbCapture',capture)
    monkeypatch.setattr(usb_balloon_tracker,'DetectionPipeline',lambda *a,**k:SimpleNamespace())
    args=arguments(['--detector-backend','yolo_opencv','--photo-test',
                    '--balloon-diameter-m','.3','--width','1280','--height','720','--no-view'])
    assert args.calibration_file is None
    rclpy.init(args=[])
    try:
        with pytest.raises(CaptureBoundaryReached):
            UsbBalloonTracker(args)
    finally:rclpy.shutdown()
    assert options[0][0][1:3]==(1280,720)
    assert options[0][1].get('require_native_size') is True


def test_visual_target_message_marks_prediction_without_becoming_metric():
    from balloon_locator.usb_balloon_tracker import visual_target_message
    target = SimpleNamespace(bbox=(100., 90., 40., 60.), confidence=.8,
                             class_id='red', source='predicted', age_sec=.2)
    msg = visual_target_message(target, 1234567890, 'webcam_optical')
    assert msg.header.frame_id == 'webcam_optical'
    assert msg.header.stamp.sec == 1 and msg.header.stamp.nanosec == 234567890
    assert msg.detections[0].id == 'yolo_predicted'
    assert msg.detections[0].bbox.size_x == 40.
    assert msg.detections[0].results[0].hypothesis.class_id == 'red'
    assert not visual_target_message(None, 1234567890, 'webcam_optical').detections


@pytest.mark.parametrize('failure', ['disconnect', 'repeated', 'processing_delay'])
def test_photo_visual_prediction_and_range_never_publish_metric_coordinates(calibrated_app, monkeypatch, failure):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, _, _, positions, _, _ = calibrated_app
    node.args.photo_test = True
    node.args.photo_test_hfov_deg = 60.
    node.detector.backend = 'yolo_opencv'
    visual, measurements = [], []
    node.visual_targets_pub = SimpleNamespace(publish=visual.append)
    node.detections = SimpleNamespace(publish=measurements.append)
    clock = [time.monotonic()]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    state = ['detected']
    def infer(*_, **__):
        node.detector.last_proposals = []
        node.detector.last_observed_bbox = (140., 110., 40., 50.)
        node.detector.last_observation_age_sec = 0. if state[0] == 'detected' else .1
        node.detector.last_visual_target = SimpleNamespace(
            bbox=(140., 110., 40., 50.), confidence=.91, class_id='red',
            source=state[0], age_sec=0. if state[0] == 'detected' else .1)
        return [candidate()]
    monkeypatch.setattr(node.detector, 'detect', infer)
    frame[0] = SimpleNamespace(image=np.zeros((240, 320, 3), np.uint8), sequence=1,
        received_monotonic=clock[0], received_ns=time.time_ns(), native_size=(320, 240))
    node.process()
    assert node.photo_range['range_m'] > 0 and node.photo_range['diameter_m'] == .3
    assert node.photo_range['frame_id'] == 'a8_camera_optical'
    assert visual[-1].detections[0].id == 'yolo_detected'
    assert not positions and not measurements[-1].detections and not node.control.messages[-1].detections
    assert not node.position.valid and node.position.reason == 'photo_test_not_metric'
    clock[0] += .1
    frame[0].sequence += 1
    frame[0].received_monotonic = clock[0]
    frame[0].received_ns += 100_000_000
    frame[0].image += 1
    state[0] = 'predicted'
    node.process()
    assert visual[-1].detections[0].id == 'yolo_predicted'
    assert node.photo_range is None and not positions and not measurements[-1].detections
    clock[0] += 3.
    if failure == 'disconnect':
        frame[0] = None
    else:
        frame[0].sequence += 1
        frame[0].received_monotonic = clock[0]
        frame[0].received_ns += 3_000_000_000
        if failure == 'processing_delay':
            frame[0].image += 1
            def delayed(*args, **kwargs):
                out = infer(*args, **kwargs)
                clock[0] += .6
                return out
            monkeypatch.setattr(node.detector, 'detect', delayed)
    node.process()
    assert not visual[-1].detections and node.photo_range is None
    assert not positions and not measurements[-1].detections and not node.control.messages[-1].detections


def test_photo_range_uses_current_raw_box_not_motion_adjusted_display_box(calibrated_app):
    node = calibrated_app[0]
    node.args.photo_test = True
    node.args.photo_test_hfov_deg = 60.
    node._detector_status.update(visual_observed_bbox=(140.,110.,40.,50.),
                                 visual_observation_age_sec=0.)
    values = []
    for box in [(140.,110.,40.,50.), (120.,90.,80.,100.)]:
        node.emit_visual_target(SimpleNamespace(bbox=box, confidence=.9, class_id='balloon',
                                source='detected', age_sec=0.), 1_000_000_000)
        values.append(node.photo_range)
    assert values[0] == values[1]
    assert values[0]['diameter_px'] == 40.
    node._detector_status['visual_observation_age_sec'] = .1
    node.emit_visual_target(SimpleNamespace(bbox=(120.,90.,80.,100.), confidence=.9,
                            class_id='balloon', source='detected', age_sec=0.), 1_100_000_000)
    assert node.photo_range is None


def rough_preview_app(node, monkeypatch):
    from balloon_locator import usb_balloon_tracker as implementation
    clock = [time.monotonic()]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    node.args.rough_path_preview = True
    node.args.rough_hfov_deg = 81.
    node.args.rough_home = [3., 0., -1.]
    node.args.gimbal_serial = '/offline/gimbal'
    state = dict(ready=True, yaw=0., pitch=0., roll=0., monotonic=clock[0],
                 zoom=3., zoom_confirmed=True)
    details = dict(phase='centering', zoom=3., zoom_confirmed=True, lock_requested=False)
    node.control.driver = SimpleNamespace(snapshot=lambda: dict(state))
    monkeypatch.setattr(node.control, 'details', lambda: dict(details))
    node._detector_status.update(visual_observed_bbox=(140., 100., 40., 40.),
        visual_observation_age_sec=0., tracking_ambiguous=False)
    visual = SimpleNamespace(bbox=(100., 80., 100., 100.), confidence=.9,
        class_id='balloon', source='detected', age_sec=0.)
    frame = SimpleNamespace(sequence=1, received_monotonic=clock[0], received_ns=time.time_ns())
    return clock, state, details, visual, frame


def test_rough_preview_uses_raw_box_and_fresh_pose_without_metric_or_mission(calibrated_app, monkeypatch):
    node, _, _, _, positions, _, _ = calibrated_app
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    original_mission = dict(node.mission)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    result = node.rough_preview_status()
    assert result['geometry_ready'] and result['fresh'] and not result['frozen']
    assert result['bbox_diameter_px'] == 40.
    assert result['home_world'] == [3., 0., -1.]
    assert result['command'] is None and not result['flight_ready']
    assert node.mission == original_mission and positions == []
    assert result['source_sequence'] == 1
    assert result['assumptions']['attitude_time_basis'] == 'host_receive_near_frame'
    packets = []
    node.status_pub = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    node.last_status_time = 0.
    node.report('live')
    assert packets[-1]['rough_preview']['fresh']
    assert packets[-1]['mission'] == original_mission


def test_rough_preview_throttles_but_locked_path_updates_after_five_metre_drift(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    original = node.rough_preview['target_world'][:]
    state['yaw'] = 20.
    clock[0] += .2
    frame.received_monotonic = state['monotonic'] = clock[0]
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview['target_world'] == original
    clock[0] += 1.
    frame.received_monotonic = state['monotonic'] = clock[0]
    details.update(phase='locked', lock_requested=True, zoom=5.5)
    state['zoom'] = 5.5
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    frozen = node.rough_preview['target_world'][:]
    raw_frozen = node.rough_preview['raw_target_world'][:]
    assert frozen != original and node.rough_preview_status()['frozen']
    clock[0] += 1.
    frame.received_monotonic = state['monotonic'] = clock[0]
    state['yaw'] = -20.
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert math.dist(node.rough_preview['raw_target_world'], raw_frozen) > 5.
    assert node.rough_preview['target_world'] != frozen
    assert node.rough_preview_status()['frozen']
    assert node.rough_preview_status()['fresh']
    clock[0] += .6
    assert not node.rough_preview_status()['fresh']
    assert node.rough_preview_status()['stale']


def test_current_rough_observation_moves_while_five_metre_path_anchor_holds(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    anchor = json.dumps(node.rough_preview, sort_keys=True)
    first = node.rough_observation_status()
    clock[0] += .1
    frame.sequence += 1
    frame.received_ns += 100_000_000
    frame.received_monotonic = state['monotonic'] = clock[0]
    state['yaw'] = 5.
    node.update_rough_preview(frame, visual)
    # report() runs before the 100 Hz consumer: keep the previous still-fresh
    # observation during that small handoff, with its original age/sequence.
    pending = node.rough_observation_status()
    assert pending['source_sequence'] == first['source_sequence']
    assert pending['age_sec'] == pytest.approx(.1)
    node.process_rough_preview()
    latest = node.rough_observation_status()
    assert json.dumps(node.rough_preview, sort_keys=True) == anchor
    assert latest['target_world'] != first['target_world']
    assert 0 < math.dist(latest['target_world'], first['target_world']) <= 5.
    assert latest['frame'] == 'camera_base_z_up' and latest['display_only'] is True
    assert latest['source_sequence'] == 2 and latest['age_sec'] == 0.
    assert latest['stamp'] > first['stamp'] and latest['range_m'] > 0
    assert latest['stamp'] == frame.received_ns*1e-9
    assert latest['timestamp_basis'] == 'host_receive_unix'
    assert not {'path', 'uncertainty', 'command', 'assumptions'} & latest.keys()
    packets = []
    node.status_pub = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    node.last_status_time = 0.
    node.report('live')
    assert packets[-1]['rough_observation'] == latest
    clock[0] += .51
    assert node.rough_observation_status() is None
    assert node.rough_preview is not None


@pytest.mark.parametrize('failure', ['predicted', 'missing_box', 'zoom', 'session',
    'usb_session', 'stop', 'diameter', 'visual_reset'])
def test_current_rough_observation_clears_without_reusing_old_geometry(calibrated_app, monkeypatch, failure):
    from std_msgs.msg import String
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_observation_status() is not None
    clock[0] += .05
    frame.sequence += 1
    frame.received_monotonic = state['monotonic'] = clock[0]
    if failure in ('predicted', 'missing_box'):
        if failure == 'predicted': visual.source = 'predicted'
        else: node._detector_status['visual_observed_bbox'] = None
        node.update_rough_preview(frame, visual)
        node.process_rough_preview()
    elif failure == 'zoom':
        details['zoom_confirmed'] = False
    elif failure == 'session':
        details['zoom_generation'] = 1
        assert node.sync_zoom_generation()
    elif failure == 'usb_session':
        node.usb_session_id = 'new-offline-session'
    elif failure == 'visual_reset':
        node.update_rough_preview(frame, visual)
        node.clear_visual_tracking(frame.received_ns)
        node.process_rough_preview()
    elif failure == 'stop':
        monkeypatch.setattr(node.control, 'request', lambda _: True, raising=False)
        node.on_usb_command(String(data=json.dumps(dict(action='stop', sequence=1,
            session_id=node.usb_session_id, stamp=node.get_clock().now().nanoseconds*1e-9))))
    else:
        assert node.set_balloon_diameter(.2)[0]
    assert node.rough_observation_status() is None


def test_duplicate_and_expired_pending_frames_do_not_refresh_rough_observation(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    clock[0] += .3
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_observation_status()['age_sec'] == pytest.approx(.3)
    clock[0] += .21
    assert node.rough_observation_status() is None
    frame.sequence += 1
    frame.received_monotonic = state['monotonic'] = clock[0]
    node.update_rough_preview(frame, visual)
    clock[0] += .51
    node.process_rough_preview()
    assert node.rough_observation_status() is None


def test_rough_observation_age_preserves_older_pose_expiry_at_ui(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    state['monotonic'] -= .25  # Largest permitted pose/frame gap.
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    clock[0] += .24
    packet = node.rough_observation_status()
    assert packet is not None
    assert packet['age_sec'] == pytest.approx(.49)
    # The UI adds its packet-receipt elapsed time; a newer frame must not
    # extend the older pose's 0.5 s lifetime.
    ui_elapsed = .1
    assert clock[0] - frame.received_monotonic + ui_elapsed < .5
    assert packet['age_sec'] + ui_elapsed > .5


def test_first_fresh_55x_lock_freezes_without_waiting_for_preview_throttle(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    state['zoom'] = 5.5
    details.update(phase='centering', zoom=5.5, lock_requested=True)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview['geometry_ready'] and not node.rough_preview['frozen']
    before = node.rough_preview['raw_target_world'][:]
    clock[0] += .1
    frame.sequence += 1
    frame.received_monotonic = state['monotonic'] = clock[0]
    state['yaw'] = 5.
    details['phase'] = 'locked'
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview_status()['frozen']
    assert node.rough_preview['source_sequence'] == frame.sequence
    assert node.rough_preview['raw_target_world'] != before
    frozen = node.rough_preview['target_world'][:]
    clock[0] += .1
    frame.received_monotonic = state['monotonic'] = clock[0]
    state['yaw'] = 10.
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview['target_world'] == frozen
    assert not node.rough_preview['command_ready'] and node.rough_preview['command'] is None


def test_rejected_first_lock_sample_does_not_disable_preview_rate_limit(calibrated_app, monkeypatch):
    from balloon_locator import rough_path
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    original = rough_path.build_rough_path
    calls = []
    def compute(*args, **kwargs):
        calls.append(clock[0])
        return original(*args, **kwargs)
    monkeypatch.setattr(rough_path, 'build_rough_path', compute)
    state.update(zoom=5.5, pitch=-20.)
    details.update(zoom=5.5, lock_requested=True)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert not node.rough_preview['geometry_ready']
    details['phase'] = 'locked'
    for _ in range(5):
        clock[0] += .1
        frame.received_monotonic = state['monotonic'] = clock[0]
        node.update_rough_preview(frame, visual)
        node.process_rough_preview()
    assert len(calls) == 2  # Periodic preview plus one immediate lock attempt.
    assert not node.rough_preview['frozen'] and not node.rough_preview['command_ready']
    clock[0] += 1.
    frame.received_monotonic = state['monotonic'] = clock[0]
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert len(calls) == 3
    node.clear_rough_preview()
    assert not node._rough_lock_computed


def test_real_gimbal_workflow_tracking_phase_restores_3x_preview_after_zoom(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    details.update(phase='zooming', zoom_generation=1, zoom_confirmed=False)
    assert node.sync_zoom_generation() and node.rough_preview is None
    # Exercise the production workflow's normal confirmed-3x branch with no
    # serial IO. This phase is different from pre-confirmation centering.
    gate = object.__new__(RealGimbalControl)
    gate.driver = SimpleNamespace(snapshot=lambda: dict(state))
    gate._sync_serial_session = lambda _: None
    gate._workflow_enabled = True
    gate.phase = 'centering'
    gate._zoom_seen = gate._zoom_target = 3.
    gate._zoom_sent = gate._lock_lost = gate._lock_confirmed = False
    gate._confirmation_memory = None
    gate.lock_requested = gate._pending_lock_cancelled = False
    gate._last_seen = gate._video_at = clock[0]
    gate._after_zoom_at = gate._zoom_completed_at = clock[0]-.1
    gate._observation_fresh = gate._video_fresh = gate._attitude_fresh = lambda: True
    gate._ensure_zoom = lambda _: True
    gate.tracker = SimpleNamespace(locked=True)
    gate._update_workflow()
    assert gate.phase == 'tracking'
    details.update(phase=gate.phase, zoom_confirmed=True)
    node._detector_status.update(visual_observed_bbox=(140., 100., 40., 40.),
                                visual_observation_age_sec=0.)
    clock[0] += .1
    frame.received_monotonic = state['monotonic'] = clock[0]
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    result = node.rough_preview_status()
    assert result is not None and result['geometry_ready'] and result['fresh']
    assert result['frozen'] is False and result['command_ready'] is False


def test_rough_frozen_path_is_stale_when_current_raw_box_is_clipped(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    state['zoom'] = 5.5
    details.update(phase='locked', zoom=5.5, lock_requested=True)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview_status()['frozen']
    clock[0] += .05
    frame.received_monotonic = state['monotonic'] = clock[0]
    node._detector_status['visual_observed_bbox'] = (0., 100., 40., 40.)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview_status()['stale']


@pytest.mark.parametrize('failure', ['predicted', 'stale_pose', 'pose_frame_gap', 'zoom_unconfirmed',
    'stale_frame', 'ambiguous', 'raw_box_missing', 'idle', 'missing_roll', 'zoom_changed_snapshot'])
def test_rough_preview_rejects_unmeasured_or_unsynchronized_input(calibrated_app, monkeypatch, failure):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    if failure == 'predicted': visual.source = 'predicted'
    if failure == 'stale_pose': state['monotonic'] -= .6
    if failure == 'pose_frame_gap': frame.received_monotonic -= .3
    if failure == 'zoom_unconfirmed': state['zoom_confirmed'] = False
    if failure == 'stale_frame': frame.received_monotonic -= .6
    if failure == 'ambiguous': node._detector_status['tracking_ambiguous'] = True
    if failure == 'raw_box_missing': node._detector_status['visual_observed_bbox'] = None
    if failure == 'idle': details['phase'] = 'idle'
    if failure == 'missing_roll': del state['roll']
    if failure == 'zoom_changed_snapshot': state['zoom'] = 5.5
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview is None
    assert node.rough_preview_status() is None


@pytest.mark.parametrize('action', ['patrol', 'unlock', 'stop', 'lock'])
def test_observation_command_clears_rough_preview_without_touching_flight(calibrated_app, monkeypatch, action):
    from std_msgs.msg import String
    node = calibrated_app[0]
    _, _, _, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview is not None
    monkeypatch.setattr(node.control, 'request', lambda _: True, raising=False)
    node.on_usb_command(String(data=json.dumps(dict(action=action, sequence=1,
        session_id=node.usb_session_id, stamp=node.get_clock().now().nanoseconds*1e-9))))
    assert node.rough_preview is None
    assert node.mission['command_ready'] is False


def test_rough_preview_cli_is_explicit_and_serial_yolo_only():
    assert arguments([]).rough_path_preview is False
    args = arguments(['--rough-path-preview', '--gimbal-serial', '/offline',
                      '--detector-backend', 'yolo_opencv', '--balloon-diameter-m', '.30'])
    assert args.rough_hfov_deg == 81. and args.rough_home == [3., 0., -1.]
    for extra in ([], ['--gimbal-serial', '/offline'], ['--rough-hfov-deg', 'nan'],
                  ['--rough-home', '3', '0', 'inf']):
        with pytest.raises(SystemExit): arguments(['--rough-path-preview', *extra])


@pytest.fixture
def rough_reference_cli(tmp_path):
    path = tmp_path/'reference.json'
    path.write_text(json.dumps(dict(schema_version=1, image_size=[1920, 1080],
        device='/offline/video', reference_distance_m=3.15, reference_diameter_m=.20,
        focal_px_by_zoom={'3.0': 2102.7973879186175, '5.5': 5442.602439920427},
        basis='single_distance_reference')))
    return path, ['--rough-path-preview', '--gimbal-serial', '/offline/gimbal',
        '--device', '/offline/video', '--width', '1920', '--height', '1080',
        '--detector-backend', 'yolo_opencv', '--balloon-diameter-m', '.2',
        '--rough-zoom-reference', str(path)]


@pytest.mark.parametrize('option', ['--field-profile', '--mission-context', '--calibration-file', '--photo-test'])
def test_rough_reference_cannot_mix_calibration_mission_or_photo(rough_reference_cli, option, capsys):
    _, cli = rough_reference_cli
    with pytest.raises(SystemExit):
        arguments([*cli, option, *([] if option == '--photo-test' else ['/does/not/exist'])])
    assert '--rough-zoom-reference' in capsys.readouterr().err


@pytest.mark.parametrize('extra', [
    ['--no-rough-path-preview'], ['--device', '/different/video'], ['--width', '1280'],
])
def test_rough_reference_requires_matching_preview_source(rough_reference_cli, extra):
    _, cli = rough_reference_cli
    with pytest.raises(SystemExit):
        arguments([*cli, *extra])


def test_rough_reference_loads_once_and_explicit_disable_overrides_default(rough_reference_cli):
    path, cli = rough_reference_cli
    args = arguments(cli)
    path.unlink()
    assert args.loaded_rough_zoom_reference['focal_px_by_zoom'][3.] == 2102.7973879186175
    disabled = arguments([*cli, '--no-rough-zoom-reference'])
    assert disabled.rough_zoom_reference is disabled.loaded_rough_zoom_reference is None
    assert arguments([]).loaded_rough_zoom_reference is None


@pytest.mark.parametrize('zoom,applied', [(3., True), (3.005, True), (5.5, True), (1., False), (4., False), (3.011, False)])
def test_cached_rough_reference_applies_only_matching_zoom_without_metric_output(
        calibrated_app, monkeypatch, rough_reference_cli, zoom, applied):
    from balloon_locator.rough_path import estimate_rough_target
    node, _, _, _, positions, _, _ = calibrated_app
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    path, cli = rough_reference_cli
    options = arguments(cli)
    node.args.loaded_rough_zoom_reference = options.loaded_rough_zoom_reference
    node.args.width, node.args.height, node.args.device = options.width, options.height, options.device
    node.args.balloon_diameter_m = .2
    node.calibration = node.intrinsics = None
    state['zoom'] = details['zoom'] = zoom
    state['zoom_requested'] = details['zoom_requested'] = zoom
    box = (892.7438355, 472.7438355, 133.512329, 133.512329)
    node._detector_status['visual_observed_bbox'] = box
    nominal = estimate_rough_target(box, (1920, 1080), .2, 81., zoom, state)
    path.unlink()  # Updating frames must use the cached data, never reopen the file.
    original_mission = dict(node.mission)
    node.update_rough_preview(frame, visual)
    result = node._rough_pending[0]
    assumptions = result['assumptions']
    assert assumptions['zoom_reference_applied'] is applied
    assert assumptions['range_reference_basis'] == ('single_distance_reference' if applied else 'nominal_fov')
    assert assumptions['range_reference_distance_m'] == (3.15 if applied else None)
    assert assumptions['reference_zoom'] == (5.5 if zoom == 5.5 else 3. if applied else None)
    assert (result['range_m'] != pytest.approx(nominal['range_m'])) is applied
    assert not result['calibration_valid'] and not result['flight_ready'] and result['command'] is None
    assert node.mission == original_mission and not positions
    node.process_rough_preview()
    assert node.rough_preview['assumptions']['zoom_reference_applied'] is applied
    if applied:
        old_range = result['range_m']
        assert node.set_balloon_diameter(.3)[0]
        assert node.rough_preview is None and node._rough_pending is None
        clock[0] += .1
        state['monotonic'] = frame.received_monotonic = clock[0]
        frame.sequence += 1
        node.update_rough_preview(frame, visual)
        assert node._rough_pending[0]['range_m'] == pytest.approx(old_range*1.5)
        assert node.args.loaded_rough_zoom_reference['reference_diameter_m'] == .2


def test_reference_uses_confirmed_request_without_jumping_on_sdk_decimal_readback(
        calibrated_app, monkeypatch, rough_reference_cli):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    _, cli = rough_reference_cli
    options = arguments(cli)
    node.args.loaded_rough_zoom_reference = options.loaded_rough_zoom_reference
    node.args.width, node.args.height, node.args.device = options.width, options.height, options.device
    node.args.balloon_diameter_m = .2
    node.calibration = node.intrinsics = None
    state['zoom_requested'] = details['zoom_requested'] = 3.
    node._detector_status['visual_observed_bbox'] = (892.7438355, 472.7438355, 133.512329, 133.512329)
    ranges = []
    for readback in (3., 2.9, 3.):
        clock[0] += .1
        state['monotonic'] = frame.received_monotonic = clock[0]
        frame.sequence += 1
        state['zoom'] = details['zoom'] = readback
        node.update_rough_preview(frame, visual)
        result = node._rough_pending[0]
        ranges.append(result['range_m'])
        assert result['assumptions']['zoom_reference_applied'] is True
        assert result['assumptions']['reference_zoom'] == 3.
        assert result['assumptions']['zoom'] == readback
    assert ranges == pytest.approx([ranges[0]]*3)
    # A real request for 2.9x must not be rounded to the 3x reference anchor.
    state['zoom_requested'] = details['zoom_requested'] = 2.9
    clock[0] += .1
    state['monotonic'] = frame.received_monotonic = clock[0]
    frame.sequence += 1
    node.update_rough_preview(frame, visual)
    assert node._rough_pending[0]['assumptions']['zoom_reference_applied'] is False


@pytest.mark.parametrize('drift,changed', [(4.99, False), (5., False), (5.01, True)])
def test_rough_path_deadband_uses_raw_committed_target_before_integer_rounding(
        calibrated_app, monkeypatch, drift, changed):
    from balloon_locator import rough_path
    node = calibrated_app[0]
    clock, state, _, visual, frame = rough_preview_app(node, monkeypatch)
    original = rough_path.estimate_rough_target
    offset = [0.]
    def project(*args, **kwargs):
        result = original(*args, **kwargs)
        result['target_world'] = [10.2 + offset[0], 0., 2.]
        return result
    monkeypatch.setattr(rough_path, 'estimate_rough_target', project)
    node.update_rough_preview(frame, visual)
    assert node.rough_preview is None  # The 100 Hz consumer owns path acceptance.
    node.process_rough_preview()
    accepted = node.rough_preview
    assert accepted['target_world'] == [10, 0, 2]
    assert accepted['raw_target_world'] == [10.2, 0., 2.]
    clock[0] += 1.1
    frame.sequence += 1
    frame.received_monotonic = state['monotonic'] = clock[0]
    offset[0] = drift
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert (node.rough_preview is not accepted) is changed
    assert node.rough_preview['target_world'] == ([15, 0, 2] if changed else [10, 0, 2])
    assert not node.rough_preview['command_ready']


def test_rough_pending_candidate_expires_without_becoming_a_path(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, _, _, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    clock[0] += .51
    node.process_rough_preview()
    assert node.rough_preview is None and node._rough_pending is None


def test_rough_consumer_timer_is_100hz_without_changing_camera_or_control_rates(calibrated_app):
    args = SimpleNamespace(**vars(calibrated_app[0].args))
    args.rough_path_preview = True
    node = UsbBalloonTracker(args)
    try:
        assert sorted(timer.timer_period_ns for timer in node.timers) == [10000000, 20000000, 33333333]
        assert args.process_fps == args.input_fps == 30
    finally:
        node.close()


def test_rough_consumer_preserves_existing_zoom_snapshot_tolerance(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    _, state, _, visual, frame = rough_preview_app(node, monkeypatch)
    state['zoom'] = 3.005
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview['geometry_ready']
    assert node.rough_preview['assumptions']['zoom'] == 3.005


def test_rough_path_accumulates_small_steps_from_accepted_anchor_and_skips_duplicates(
        calibrated_app, monkeypatch):
    from balloon_locator import rough_path
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    state['zoom'] = 5.5
    details.update(phase='locked', zoom=5.5, lock_requested=True)
    original_project, original_build = rough_path.estimate_rough_target, rough_path.build_rough_path
    offset, projections, builds = [0.], [], []
    def project(*args, **kwargs):
        projections.append(frame.received_monotonic)
        result = original_project(*args, **kwargs)
        result['target_world'] = [10.2 + offset[0], 0., 2.]
        return result
    def build(*args, **kwargs):
        builds.append(clock[0])
        return original_build(*args, **kwargs)
    monkeypatch.setattr(rough_path, 'estimate_rough_target', project)
    monkeypatch.setattr(rough_path, 'build_rough_path', build)
    node.update_rough_preview(frame, visual)
    pending = node._rough_pending
    node.update_rough_preview(frame, visual)
    assert node._rough_pending is pending and len(projections) == 1
    node.process_rough_preview()
    first = node.rough_preview
    for drift in (1., 2., 3., 4., 5., 5.01):
        clock[0] += 1.1
        frame.sequence += 1
        frame.received_monotonic = state['monotonic'] = clock[0]
        offset[0] = drift
        node.update_rough_preview(frame, visual)
        node.process_rough_preview()
        assert (node.rough_preview is first) is (drift <= 5.)
    assert len(builds) == 2 and len(projections) == 7
    assert node.rough_preview['raw_target_world'] == pytest.approx([15.21, 0., 2.])
    assert node.rough_preview['target_world'] == [15, 0, 2]
    assert node.rough_preview['frozen'] and not node.rough_preview['command_ready']
    for _ in range(100):
        node.process_rough_preview()
    assert len(builds) == 2 and len(projections) == 7


def test_rough_path_rate_limit_consumes_only_latest_candidate(calibrated_app, monkeypatch):
    from balloon_locator import rough_path
    node = calibrated_app[0]
    clock, state, _, visual, frame = rough_preview_app(node, monkeypatch)
    original = rough_path.estimate_rough_target
    target = [10.2, 0., 2.]
    def project(*args, **kwargs):
        result = original(*args, **kwargs)
        result['target_world'] = list(target)
        return result
    monkeypatch.setattr(rough_path, 'estimate_rough_target', project)
    def observe(dt, x):
        clock[0] += dt
        frame.sequence += 1
        frame.received_monotonic = state['monotonic'] = clock[0]
        target[0] = x
        node.update_rough_preview(frame, visual)
        node.process_rough_preview()
    observe(0., 10.2)
    first = node.rough_preview
    observe(.1, 20.2)
    assert node.rough_preview is first and node._rough_pending is not None
    observe(.1, 12.2)
    assert node.rough_preview is first and node._rough_pending is None
    observe(1., 20.2)
    assert node.rough_preview['target_world'] == [20, 0, 2]
    assert node.rough_preview['source_sequence'] == frame.sequence


@pytest.mark.parametrize('reset', ['prediction', 'diameter', 'zoom', 'stop'])
def test_rough_pending_candidate_cannot_survive_observation_or_generation_reset(
        calibrated_app, monkeypatch, reset):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    assert node._rough_pending is not None
    clock[0] += .01
    if reset == 'prediction':
        frame.received_monotonic = state['monotonic'] = clock[0]
        visual.source = 'predicted'
        node.update_rough_preview(frame, visual)
    elif reset == 'diameter':
        assert node.set_balloon_diameter(.2)[0]
    elif reset == 'zoom':
        details['zoom_generation'] = 1
        assert node.sync_zoom_generation()
    else:
        details['phase'] = 'idle'
    node.process_rough_preview()
    assert node._rough_pending is None and node.rough_preview is None


def test_rejected_new_rough_path_preserves_last_accepted_anchor(calibrated_app, monkeypatch):
    from balloon_locator import rough_path
    node = calibrated_app[0]
    clock, state, _, visual, frame = rough_preview_app(node, monkeypatch)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    accepted = node.rough_preview
    original = rough_path.estimate_rough_target
    def below_home(*args, **kwargs):
        result = original(*args, **kwargs)
        result['target_world'] = [20., 0., -2.]
        return result
    monkeypatch.setattr(rough_path, 'estimate_rough_target', below_home)
    clock[0] += 1.1
    frame.received_monotonic = state['monotonic'] = clock[0]
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    assert node.rough_preview is accepted and not node.rough_preview['command_ready']


def test_photo_sequence_integrates_roi_reacquisition_and_bounded_loss(calibrated_app, monkeypatch, tmp_path):
    """Scripted image detector: integration check, not learned-model accuracy."""
    from balloon_locator import usb_balloon_tracker as implementation
    from balloon_locator.detector_backend import DetectionPipeline
    node, frame, _, _, positions, _, _ = calibrated_app
    node.args.photo_test = True
    node.args.photo_test_hfov_deg = 60.
    class Tensor:
        def __init__(self, values): self.values = np.asarray(values)
        def cpu(self): return self
        def numpy(self): return self.values
    class Model:
        names = {0: 'red'}
        task = 'detect'
        def predict(self, source, **_):
            mask = ((source[:, :, 2] > 150) & (source[:, :, 1] < 100)).astype(np.uint8)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = []
            for contour in contours:
                x,y,w,h = cv2.boundingRect(contour)
                boxes.append([x,y,x+w,y+h])
            data = SimpleNamespace(xyxy=Tensor(np.array(boxes).reshape(-1,4)),
                                   conf=Tensor([.9]*len(boxes)), cls=Tensor([0]*len(boxes)))
            data.cpu = lambda: data
            return [SimpleNamespace(boxes=data, orig_shape=source.shape[:2])]
    weights = tmp_path/'scripted_detector.pt'
    weights.write_bytes(b'injected test factory only')
    node.detector = DetectionPipeline('yolo_opencv', yolo_model_path=str(weights), yolo_class_id=0,
        temporal_tracking=True, confirm_frames=3, track_grace_sec=.8, model_factory=lambda _: Model())
    messages, measurements, states, ranges, crops = [], [], [], [], []
    node.visual_targets_pub = SimpleNamespace(publish=messages.append)
    node.detections = SimpleNamespace(publish=measurements.append)
    clock = [time.monotonic()]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    for step in range(25):
        pixels = np.full((240,320,3),step+20,np.uint8)
        if step < 6 or 9 <= step < 13:
            cv2.rectangle(pixels,(100+2*step,90),(140+2*step,170),(0,0,255),-1)
        clock[0] += .1
        frame[0] = SimpleNamespace(image=pixels,sequence=step+1,received_monotonic=clock[0],
            received_ns=time.time_ns(),native_size=(320,240))
        node.process()
        states.append(messages[-1].detections[0].id if messages[-1].detections else 'lost')
        ranges.append(node.photo_range)
        crops.append(node.detector.search_roi)
    assert states[2] == 'yolo_detected'
    assert states[6:9] == ['yolo_predicted']*3
    assert states[9] == 'yolo_detected'  # First returning observation recovers the same target.
    assert all(value is None for value in ranges[6:9])
    assert ranges[9]['range_m'] > 0
    assert states[-1] == 'lost' and ranges[-1] is None
    assert any(crop is not None for crop in crops)
    assert not positions and all(not m.detections for m in measurements)
    assert all(not m.detections for m in node.control.messages)


def test_dashboard_command_preserves_mirror_choice_and_separates_sensor_mode():
    from balloon_locator.usb_balloon_tracker import viewer_command
    for flag in ('--mirror-view','--no-mirror-view'):
        command=viewer_command(arguments([flag]))
        assert command[1:]==['-m','balloon_locator.hardware_ui','--mode','usb',flag,
                            '--status-transport','telemetry']
    command = viewer_command(arguments(['--status-transport','telemetry']))
    assert command[-2:] == ['--status-transport','telemetry']
    with pytest.raises(SystemExit) as rejected:
        arguments(['--status-transport','ssh'])
    assert rejected.value.code == 2
    assert viewer_command(arguments(['--viewer','rqt']))[-1]=='/balloon/image_annotated'


def test_mirrored_local_view_preserves_raw_annotations_coordinates_and_control(calibrated_app):
    node,frame,images,_,positions,_,_=calibrated_app
    node.args.no_view=False
    node.args.viewer='opencv'
    node.preview=UsbBalloonTracker.preview.__get__(node)
    annotations=[]
    node.preview_raw=SimpleNamespace(get_subscription_count=lambda:1,publish=annotations.append)
    image=scene(center=(220,155))
    original=image.copy()
    views=[]
    for sequence,mirrored in enumerate((False,True),1):
        node.args.mirror_view=mirrored
        frame[0]=SimpleNamespace(image=image,sequence=sequence,received_monotonic=time.monotonic(),
                                received_ns=time.time_ns(),native_size=(320,240))
        node.process()
        views.append(node.latest_preview[0].copy())
    assert len(positions)==2 and positions[0].point==positions[1].point
    assert positions[1].point.x>0  # Original target remains right of the optical centre.
    boxes=[message.detections[0].bbox for message in node.control.messages[-2:]]
    assert boxes[0]==boxes[1] and boxes[1].center.position.x>160
    np.testing.assert_array_equal(image,original)
    np.testing.assert_array_equal(image_to_bgr(images[0]),image_to_bgr(images[1]))
    np.testing.assert_array_equal(image_to_bgr(annotations[0]),image_to_bgr(annotations[1]))
    np.testing.assert_array_equal(views[0][119:],image_to_bgr(annotations[0])[119:])
    np.testing.assert_array_equal(views[1][119:],views[0][119:,::-1])
    assert not np.array_equal(views[1][119:],views[0][119:])
    # Status text is painted after flipping, so its left-to-right direction stays intact.
    np.testing.assert_array_equal(views[1][40:119],views[0][40:119])


def test_calibration_rejects_wrong_actual_array_shape_even_if_metadata_claims_match(calibrated_app):
    node,frame,images,info,positions,_,_=calibrated_app
    frame[0]=SimpleNamespace(image=np.zeros((480,640,3),np.uint8),sequence=1,
                             received_monotonic=time.monotonic(),received_ns=time.time_ns(),native_size=(320,240))
    node.process()
    assert node.position.reason=='image_resolution_does_not_match_calibration'
    assert not node.position.valid and not images and not info and not positions


@pytest.fixture
def fake_highgui(monkeypatch):
    from balloon_locator import usb_balloon_tracker as implementation
    calls=dict(images=[],labels=[],events=0,closed=[])
    clock=[10.]
    key=[-1]
    monkeypatch.setattr(cv2,'namedWindow',lambda *_:None)
    monkeypatch.setattr(cv2,'resizeWindow',lambda *_:None)
    monkeypatch.setattr(cv2,'imshow',lambda _,image:calls['images'].append(image.copy()))
    monkeypatch.setattr(cv2,'putText',lambda image,text,*_:calls['labels'].append(text))
    monkeypatch.setattr(cv2,'destroyWindow',calls['closed'].append)
    def event(_):
        calls['events']+=1
        return key[0]
    monkeypatch.setattr(cv2,'waitKey',event)
    def forbidden(*_):raise AssertionError('GTK visibility property is not a valid close signal')
    monkeypatch.setattr(cv2,'getWindowProperty',forbidden)
    monkeypatch.setattr(implementation.time,'monotonic',lambda:clock[0])
    monkeypatch.setattr(implementation.time,'time_ns',lambda:round(clock[0]*1e9))
    return calls,clock,key


def test_direct_preview_counts_only_new_displayed_frames_and_refreshes_receive_age(fake_highgui):
    calls,clock,key=fake_highgui
    viewer=LocalPreview(320,240)
    image=np.full((240,320,3),90,np.uint8)
    original=image.copy()
    assert viewer.update(None) and calls['events']==1
    for sequence in range(1,21):
        clock[0]=10.+sequence*.04
        assert viewer.update((image,sequence,round((clock[0]-.025)*1e9)))
    assert len(calls['images'])==20
    assert 'FRAME 20' in calls['labels'][-1] and 'displayed 20 fps' in calls['labels'][-1]
    assert 'host_receive age 25 ms' in calls['labels'][-1]
    clock[0]+=1.1
    assert viewer.update((image,20,10_775_000_000))
    assert 'displayed 0 fps' in calls['labels'][-1] and '1125 ms' in calls['labels'][-1]
    np.testing.assert_array_equal(image,original)
    key[0]=ord('q')
    assert not viewer.update((image,20,10_775_000_000))
    viewer.close()
    assert calls['closed']==[viewer.window]


def test_escape_works_before_camera_frame_and_blank_is_not_counted_as_camera_fps(fake_highgui):
    calls,clock,key=fake_highgui
    viewer=LocalPreview(320,240)
    viewer.update((np.zeros((240,320,3),np.uint8),-1,None))
    assert 'displayed 0 fps' in calls['labels'][-1]
    assert 'host_receive age unavailable' in calls['labels'][-1]
    key[0]=27
    assert not viewer.update(None)
    viewer.close()


def test_preview_retains_only_latest_image_and_encodes_jpeg_only_for_subscribers(monkeypatch):
    from balloon_locator.camera_coordinates import CameraPosition
    compressed=[]
    encoded=[]
    subscribers=[0]
    def encode(*args):
        encoded.append(args)
        return True,np.array([1,2,3],np.uint8)
    monkeypatch.setattr(cv2,'imencode',encode)
    node=SimpleNamespace(args=arguments(['--viewer','opencv','--no-mirror-view']),control=SimpleNamespace(status='disabled'),
        position=CameraPosition(False,'calibration_missing'),frame_id='a8_camera_optical',last_seq=1,
        preview_received_ns=123,latest_preview=None,
        preview_raw=SimpleNamespace(get_subscription_count=lambda:0),
        images=SimpleNamespace(get_subscription_count=lambda:subscribers[0],publish=compressed.append))
    header=detection_message(None,123).header
    first=np.zeros((240,320,3),np.uint8)
    UsbBalloonTracker.preview(node,first,header,'first')
    assert node.latest_preview[0] is not first and node.latest_preview[1:]==(1,123)
    assert not first.any()  # Preview annotation must not mutate the capture frame.
    assert not encoded and not compressed
    second=np.ones((240,320,3),np.uint8)
    node.last_seq=2
    subscribers[0]=1
    UsbBalloonTracker.preview(node,second,header,'second')
    assert node.latest_preview[0] is not second and node.latest_preview[1]==2
    assert np.all(second==1)
    assert len(encoded)==len(compressed)==1
    assert compressed[0].header==header
    node.args.no_view=True
    node.latest_preview=None
    UsbBalloonTracker.preview(node,second,header,'headless')
    assert node.latest_preview is None


@pytest.mark.parametrize('viewer,no_view', [('dashboard',False), ('opencv',True)])
def test_no_preview_consumer_skips_image_work_but_keeps_detection_state(
        calibrated_app, monkeypatch, viewer, no_view):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, _, _, positions, _, _ = calibrated_app
    node.args.viewer, node.args.no_view = viewer, no_view
    node.preview = UsbBalloonTracker.preview.__get__(node)
    statuses, detections = [], []
    node.status_pub = SimpleNamespace(publish=lambda msg:statuses.append(json.loads(msg.data)))
    node.detections = SimpleNamespace(publish=detections.append)
    node.images = node.preview_raw = SimpleNamespace(get_subscription_count=lambda:0)
    def forbidden(*_, **__):
        raise AssertionError('no consumer must not allocate, copy, or draw a preview')
    class NoPreviewCopy(np.ndarray):
        copy = forbidden
    pixels = scene().view(NoPreviewCopy)
    frame[0] = SimpleNamespace(sequence=7, received_monotonic=time.monotonic(),
                               received_ns=123_000_000)
    monkeypatch.setattr(cv2, 'rectangle', forbidden)
    monkeypatch.setattr(cv2, 'putText', forbidden)
    monkeypatch.setattr(cv2, 'imencode', forbidden)
    node.apply_detection(frame[0], pixels, ([candidate()],None,[],{}))
    assert node.position.valid and len(positions) == 1
    assert detections[-1].detections and node.control.messages[-1].detections
    assert node._last_target is not None and node._result_frame.sequence == 7
    assert statuses[-1]['coordinate_valid'] and node.latest_preview is None
    frame[0] = None
    node.last_status_time = 0.
    monkeypatch.setattr(implementation.np, 'zeros', forbidden)
    node.process()
    assert node.position.reason == 'no_fresh_image' and not detections[-1].detections
    assert statuses[-1]['video'] == 'waiting' and node.latest_preview is None


@pytest.mark.parametrize('consumer', ['opencv','raw','jpeg'])
def test_preview_consumers_receive_original_stamp_without_mutating_source(calibrated_app, consumer):
    node, *_ = calibrated_app
    node.args.viewer, node.args.no_view, node.args.mirror_view = 'opencv', consumer != 'opencv', False
    node.preview = UsbBalloonTracker.preview.__get__(node)
    raw, jpeg = [], []
    node.preview_raw = SimpleNamespace(get_subscription_count=lambda:int(consumer=='raw'),publish=raw.append)
    node.images = SimpleNamespace(get_subscription_count=lambda:int(consumer=='jpeg'),publish=jpeg.append)
    pixels = scene()
    original = pixels.copy()
    stamp = 123_000_000
    frame = SimpleNamespace(sequence=7, received_monotonic=time.monotonic(),received_ns=stamp)
    target = Detection(160.,170.,30.,.9,.9,(145.,155.,30.,30.))
    node.apply_detection(frame,pixels,([target],None,[],{}))
    np.testing.assert_array_equal(pixels,original)
    if consumer == 'opencv':
        shown, sequence, received = node.latest_preview
        assert (sequence, received) == (7, stamp)
    elif consumer == 'raw':
        assert raw[-1].header == detection_message(None,stamp).header
        shown = image_to_bgr(raw[-1])
    else:
        assert jpeg[-1].header == detection_message(None,stamp).header
        shown = cv2.imdecode(np.frombuffer(jpeg[-1].data,np.uint8),cv2.IMREAD_COLOR)
    blue,green,red = map(int,shown[155,145])
    assert green > max(blue,red)+100  # Confirmed target reaches every supported consumer.


def test_live_without_overlays_ignores_annotated_subscribers(calibrated_app,monkeypatch):
    node, *_ = calibrated_app
    node.preview = UsbBalloonTracker.preview.__get__(node)
    node.images = node.preview_raw = SimpleNamespace(get_subscription_count=lambda:1)
    def forbidden(*_, **__):
        raise AssertionError('live non-overlay image has no local consumer')
    class NoPreviewCopy(np.ndarray):
        copy = forbidden
    monkeypatch.setattr(cv2,'rectangle',forbidden)
    node.preview(scene().view(NoPreviewCopy),detection_message(None,123).header,'live',overlays=False)
    assert node.latest_preview is None


def test_small_target_acquisition_can_be_disabled_without_changing_photo_range_contract():
    args = arguments(['--detector-backend', 'yolo_opencv', '--photo-test',
                      '--balloon-diameter-m', '.30'])
    assert args.yolo_acquisition_tiles and args.yolo_temporal_tracking
    assert (args.width, args.height) == (1280, 720)
    disabled = arguments(['--no-yolo-acquisition-tiles'])
    assert not disabled.yolo_acquisition_tiles and disabled.yolo_temporal_tracking
    assert not disabled.photo_test and disabled.calibration_file is None


def test_yolo_color_support_default_and_validation():
    assert arguments([]).yolo_color_candidate_rois
    assert not arguments(['--no-yolo-color-candidate-rois']).yolo_color_candidate_rois
    assert arguments([]).yolo_min_color_fraction == .1
    assert arguments(['--yolo-min-color-fraction', '0']).yolo_min_color_fraction == 0
    for value in ('-0.1', '1.1', 'nan', 'inf'):
        with pytest.raises(SystemExit):
            arguments(['--yolo-min-color-fraction', value])


@pytest.mark.parametrize('backend,flags,enabled', [
    ('yolo_opencv', [], False),
    ('yolo_opencv', ['--yolo-batch-rois'], True),
    ('yolo_opencv', ['--yolo-batch-rois', '--no-yolo-batch-rois'], False),
    ('opencv', ['--yolo-batch-rois'], False),
])
def test_roi_batch_option_reaches_only_yolo_pipeline(monkeypatch, backend, flags, enabled):
    from balloon_locator import usb_balloon_tracker as implementation

    class StopBeforeHardware(Exception):
        pass

    def detector(selected, **kwargs):
        assert selected == backend
        assert kwargs['batch_rois'] is enabled
        raise StopBeforeHardware

    monkeypatch.setattr(implementation, 'DetectionPipeline', detector)
    with pytest.raises(StopBeforeHardware):
        UsbBalloonTracker._configure(SimpleNamespace(), arguments([
            '--detector-backend', backend, *flags]))


@pytest.mark.parametrize('backend,flags,enabled', [
    ('yolo_opencv', ['--gimbal-serial', '/dev/test-gimbal'], True),
    ('yolo_opencv', [], False),
    ('yolo_opencv', ['--gimbal-serial', '/dev/test-gimbal', '--no-yolo-temporal-tracking'], False),
    ('opencv', ['--gimbal-serial', '/dev/test-gimbal'], False),
])
def test_camera_motion_enabled_only_for_temporal_gimbal_pipeline(monkeypatch, backend, flags, enabled):
    from balloon_locator import usb_balloon_tracker as implementation

    class StopBeforeHardware(Exception):
        pass

    def detector(selected, **kwargs):
        assert kwargs['camera_motion_compensation'] is enabled
        raise StopBeforeHardware

    monkeypatch.setattr(implementation, 'DetectionPipeline', detector)
    with pytest.raises(StopBeforeHardware):
        UsbBalloonTracker._configure(SimpleNamespace(), arguments([
            '--detector-backend', backend, *flags]))


def test_slow_inference_keeps_raw_live_and_skips_superseded_frames(calibrated_app, monkeypatch):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, images, info, positions, _, _ = calibrated_app
    node._detector_worker = ThreadPoolExecutor(max_workers=1)
    started, release = threading.Event(), threading.Event()
    clock = [100.]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    node.selector.clock = node.continuity.clock = lambda: clock[0]
    observed = []
    detector = node.detector.detect
    def slow(image, *args, **kwargs):
        observed.append(kwargs['stamp'])
        if len(observed) == 1:
            started.set()
            assert release.wait(2.)
        return detector(image, *args, **kwargs)
    monkeypatch.setattr(node.detector, 'detect', slow)
    def receive(sequence):
        pixels = scene()
        pixels[:20] = sequence * 10
        frame[0] = SimpleNamespace(image=pixels, sequence=sequence, received_monotonic=clock[0],
            received_ns=sequence * 100_000_000, native_size=(320, 240))
    try:
        receive(1)
        node.process()
        assert started.wait(1.)
        for sequence in (2, 3):
            clock[0] += .1
            receive(sequence)
            node.process()
        assert len(images) == len(info) == 3
        assert [message.header.stamp.nanosec for message in images] == [100_000_000, 200_000_000, 300_000_000]
        assert observed == [100.] and not positions  # Neither a queue nor a concurrent detector.
        release.set()
        node._pending_detection[0].result(timeout=2.)
        node.process()
        if node._pending_detection is not None:
            node._pending_detection[0].result(timeout=2.)
            node.process()
        assert observed == pytest.approx([100., 100.2])  # Intermediate frame 2 was never queued.
        assert len(images) == 3  # Completion did not republish or re-stamp old raw images.
        assert [message.header.stamp.nanosec for message in positions] == [100_000_000, 300_000_000]
        assert node._result_frame.sequence == 3
    finally:
        release.set()


@pytest.mark.parametrize('input_state', ['fresh', 'stale', 'disconnected'])
def test_completed_worker_wakes_executor_without_waiting_for_next_capture_tick(
        calibrated_app, monkeypatch, input_state):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, _, _, positions, _, _ = calibrated_app
    for timer in node.timers:
        timer.cancel()
    node._detector_worker = ThreadPoolExecutor(max_workers=1)
    started, release = threading.Event(), threading.Event()
    clock = [100.]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    node.selector.clock = node.continuity.clock = lambda: clock[0]
    detector = node.detector.detect
    applied_on = []
    apply = node.apply_detection
    def record_apply(*args):
        applied_on.append(threading.get_ident())
        return apply(*args)
    node.apply_detection = record_apply
    def slow(*args, **kwargs):
        started.set()
        assert release.wait(2.)
        return detector(*args, **kwargs)
    monkeypatch.setattr(node.detector, 'detect', slow)
    frame[0] = SimpleNamespace(image=scene(), sequence=1, received_monotonic=100.,
        received_ns=100_000_000, native_size=(320,240))
    try:
        node.process()
        assert started.wait(1.)
        pending = node._pending_detection[0]
        if input_state == 'disconnected':
            frame[0] = None
        elif input_state == 'stale':
            clock[0] += .6
        release.set()
        pending.result(timeout=2.)
        # No process() call and no polling timer: only executor notification.
        for _ in range(4):
            rclpy.spin_once(node, timeout_sec=.05)
            if node._pending_detection is None:
                break
        assert node._pending_detection is None
        assert applied_on == ([threading.get_ident()] if input_state == 'fresh' else [])
        assert bool(positions) == (input_state == 'fresh')
        if input_state != 'fresh':
            assert not node.position.valid and not node.control.messages[-1].detections
    finally:
        release.set()


@pytest.mark.parametrize('photo_test', [False, True])
def test_only_photo_mode_skips_metric_contour_measurement(calibrated_app, monkeypatch, photo_test):
    node, *_ = calibrated_app
    node.args.photo_test = photo_test
    options = []
    def detect(*_, **kwargs):
        options.append(kwargs)
        return []
    monkeypatch.setattr(node.detector, 'detect', detect)
    node.infer(scene(), 100.)
    assert options[0]['measure'] is not photo_test
    assert options[0]['stamp'] == 100.


@pytest.mark.parametrize('change,focused', [
    ({}, True), ({'phase': 'centering'}, True), ({'phase': 'reacquiring'}, True),
    ({'lock_requested': False}, False), ({'zoom': 3.}, False),
    ({'zoom_confirmed': False}, False), ({'phase': 'zooming'}, False),
    ({'phase': 'waiting'}, False), ({'connected': False}, False),
    ({'resume_required': True}, False), ({'zoom': None}, False),
])
def test_locked_focus_requires_current_confirmed_lock_zoom(change, focused):
    state = dict(phase='locked', lock_requested=True, zoom=5.5, zoom_confirmed=True,
                 connected=True, resume_required=False)
    state.update(change)
    node = SimpleNamespace(args=SimpleNamespace(gimbal_serial='/fake',
        detector_backend='yolo_opencv', yolo_imgsz=640),
        control=SimpleNamespace(details=lambda: state), _detector_status={}, _result_frame=None)
    frame = SimpleNamespace(received_monotonic=100.)
    options = UsbBalloonTracker.inference_focus(node, frame, (1080,1920))
    assert options == (((0,0,1920,1080), 960) if focused else (None,None))


def test_locked_focus_uses_post_zoom_observation_and_keeps_generous_native_roi():
    state = dict(phase='locked', lock_requested=True, zoom=5.5, zoom_confirmed=True,
                 connected=True, resume_required=False)
    node = SimpleNamespace(args=SimpleNamespace(gimbal_serial='/fake',
        detector_backend='yolo_opencv', yolo_imgsz=1280),
        control=SimpleNamespace(details=lambda: state),
        _detector_status=dict(visual_observed_bbox=(1700.,800.,100.,100.),
                              visual_observation_age_sec=.3),
        _result_frame=SimpleNamespace(received_monotonic=99.9))
    frame = SimpleNamespace(received_monotonic=100.)
    # Shift/clamp the crop without truncating it at the image edge.
    assert UsbBalloonTracker.inference_focus(node,frame,(1080,1920)) == ((960,540,960,540),1280)
    # A zoom reset clears the frame; the old bbox must not steer the new crop.
    node._result_frame = None
    assert UsbBalloonTracker.inference_focus(node,frame,(1080,1920)) == ((0,0,1920,1080),1280)
    node._detector_status['tracking_ambiguous'] = True
    assert UsbBalloonTracker.inference_focus(node,frame,(1080,1920)) == (None,None)
    node._detector_status.clear()
    node.args.gimbal_serial = ''
    assert UsbBalloonTracker.inference_focus(node,frame,(1080,1920)) == (None,None)


def test_locked_focus_policy_is_snapshotted_before_worker_submission(calibrated_app, monkeypatch):
    node, frame, *_ = calibrated_app
    state = dict(phase='locked', lock_requested=True, zoom=5.5, zoom_confirmed=True,
                 connected=True, resume_required=False, zoom_generation=0)
    node.args.gimbal_serial = '/fake'
    node.args.detector_backend = 'yolo_opencv'
    node.control.details = lambda: state
    frame[0] = SimpleNamespace(image=scene(),sequence=1,received_monotonic=time.monotonic(),
                              received_ns=time.time_ns(),native_size=(320,240))
    calls=[]
    def detect(*_,**kwargs):
        calls.append(kwargs)
        return []
    monkeypatch.setattr(node.detector,'detect',detect)
    class DelayedWorker(InlineExecutor):
        def submit(self,function,*args):
            # A worker must use its submitted snapshot, not access live control.
            state.update(lock_requested=False,zoom=3.)
            return super().submit(function,*args)
    node._detector_worker = DelayedWorker()
    node.process()
    assert len(calls) == 1
    assert calls[0]['focus_roi'] == (0,0,320,240)
    assert calls[0]['inference_imgsz'] == 960
    node.infer(scene(),frame[0].received_monotonic)
    assert calls[-1].get('focus_roi') is None
    assert calls[-1].get('inference_imgsz') is None


def test_first_zoomed_search_cannot_clip_a_large_centered_balloon():
    state = dict(phase='centering', lock_requested=True, zoom=5.5, zoom_confirmed=True,
                 connected=True, resume_required=False)
    node = SimpleNamespace(args=SimpleNamespace(gimbal_serial='/fake',
        detector_backend='yolo_opencv', yolo_imgsz=640),
        control=SimpleNamespace(details=lambda:state), _detector_status={}, _result_frame=None)
    roi, size = UsbBalloonTracker.inference_focus(
        node, SimpleNamespace(received_monotonic=100.), (1080,1920))
    # A centered 600px object at 3x can exceed 1100px at 5.5x.
    # Bootstrap on the entire current zoomed image; only a new observation can narrow it.
    x,y,w,h=roi
    assert x < 410 and x+w > 1510
    assert size == 960


def test_disconnect_during_inference_discards_result_without_concurrent_reset(calibrated_app, monkeypatch):
    node, frame, _, _, positions, _, _ = calibrated_app
    node._detector_worker = ThreadPoolExecutor(max_workers=1)
    started, release = threading.Event(), threading.Event()
    resets = []
    def slow(*_, **__):
        started.set()
        assert release.wait(2.)
        node.detector.last_proposals = [YoloProposal((100., 90., 40., 40.), .9, 'red')]
        return [candidate()]
    reset = node.detector.reset_tracking
    def checked_reset(**kwargs):
        assert release.is_set()
        assert kwargs == {'preserve_ambiguity': True}
        resets.append(True)
        reset(**kwargs)
    monkeypatch.setattr(node.detector, 'detect', slow)
    monkeypatch.setattr(node.detector, 'reset_tracking', checked_reset)
    frame[0] = SimpleNamespace(image=scene(), sequence=1, received_monotonic=time.monotonic(),
                               received_ns=time.time_ns(), native_size=(320, 240))
    try:
        node.process()
        assert started.wait(1.)
        frame[0] = None
        node.process()
        assert not resets and not positions
        assert node._discard_detection and not node.control.messages[-1].detections
        release.set()
        node._pending_detection[0].result(timeout=2.)
        node.process()
        assert resets and node._pending_detection is None
        assert not positions and not node.last_yolo_proposals and node.last_visual_target is None
        assert node.position.reason == 'no_fresh_image'
    finally:
        release.set()


def test_worker_exception_reaches_main_thread_and_shutdown_joins(calibrated_app, monkeypatch):
    node, frame, _, _, positions, _, _ = calibrated_app
    worker = ThreadPoolExecutor(max_workers=1)
    node._detector_worker = worker
    def fail(*_, **__):
        raise RuntimeError('test detector failure')
    monkeypatch.setattr(node.detector, 'detect', fail)
    frame[0] = SimpleNamespace(image=scene(), sequence=1, received_monotonic=time.monotonic(),
                               received_ns=time.time_ns(), native_size=(320, 240))
    with pytest.raises(RuntimeError, match='test detector failure'):
        node.process()
        if node._pending_detection is not None:
            # The future's exception is consumed on the next normal timer callback.
            while not node._pending_detection[0].done():
                threading.Event().wait(.001)
            node.process()
    assert not positions
    worker.shutdown(wait=True, cancel_futures=True)
    assert all(not thread.is_alive() for thread in worker._threads)


def test_expired_async_result_keeps_capture_live_and_cannot_publish_coordinates(calibrated_app, monkeypatch):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, images, _, positions, _, _ = calibrated_app
    node._detector_worker = ThreadPoolExecutor(max_workers=1)
    started, release, second_started, second_release = (threading.Event() for _ in range(4))
    clock = [100.]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    node.selector.clock = node.continuity.clock = lambda: clock[0]
    reports = []
    node.args.photo_test = True  # Also checks no apparent photo distance survives the stale result.
    node.status_pub = SimpleNamespace(publish=lambda message: reports.append(json.loads(message.data)))
    count = []
    def slow(*_, **__):
        count.append(1)
        if len(count) == 1:
            started.set()
            assert release.wait(2.)
        else:
            second_started.set()
            assert second_release.wait(2.)
        node.detector.last_visual_target = SimpleNamespace(bbox=(140.,110.,40.,50.), confidence=.9,
            class_id='red', source='detected', age_sec=0.)
        node.detector.last_proposals = [YoloProposal((140.,110.,40.,50.),.9,'red')]
        return [candidate()]
    monkeypatch.setattr(node.detector, 'detect', slow)
    frame[0] = SimpleNamespace(image=scene(), sequence=1, received_monotonic=100.,
                               received_ns=100_000_000, native_size=(320,240))
    try:
        node.process()
        assert started.wait(1.)
        clock[0] += .6
        frame[0] = SimpleNamespace(image=scene(center=(180,120)), sequence=2,
            received_monotonic=clock[0], received_ns=700_000_000, native_size=(320,240))
        release.set()
        node._pending_detection[0].result(timeout=2.)
        node.process()
        assert second_started.wait(1.)
        assert len(images) == 2 and not positions and node.photo_range is None
        assert not node.control.messages[-1].detections and node.position.reason == 'processing_stale'
        stale = [packet for packet in reports if packet['processing_state'] == 'processing_stale']
        assert stale and stale[-1]['video'] == 'live' and stale[-1]['result_source_sequence'] == 1
        assert stale[-1]['source_sequence'] == 2 and stale[-1]['result_age_sec'] == pytest.approx(.6)
        assert not stale[-1]['coordinate_valid'] and stale[-1]['photo_range'] is None
    finally:
        release.set()
        second_release.set()


@pytest.mark.parametrize('completion_age', [.2, .3])
def test_opencv_async_result_uses_original_frame_and_only_briefly_delays_live_preview(
        calibrated_app, monkeypatch, completion_age):
    from balloon_locator import usb_balloon_tracker as implementation
    node, frame, images, _, _, _, _ = calibrated_app
    node.args.no_view = False
    node.args.viewer = 'opencv'
    node.args.mirror_view = False
    node.preview = UsbBalloonTracker.preview.__get__(node)
    node._detector_worker = ThreadPoolExecutor(max_workers=1)
    started, release, second_started, second_release = (threading.Event() for _ in range(4))
    clock = [100.]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    node.selector.clock = node.continuity.clock = lambda: clock[0]
    count = []
    def slow(*_, **__):
        count.append(1)
        if len(count) == 1:
            started.set()
            assert release.wait(2.)
        else:
            second_started.set()
            assert second_release.wait(2.)
        node.detector.last_visual_target = SimpleNamespace(bbox=(100.,130.,40.,50.), confidence=.9,
            class_id='red', source='detected', age_sec=0.)
        return []
    monkeypatch.setattr(node.detector, 'detect', slow)
    def receive(sequence):
        pixels = np.full((240,320,3),30*sequence,np.uint8)
        frame[0] = SimpleNamespace(image=pixels, sequence=sequence, received_monotonic=clock[0],
            received_ns=sequence*100_000_000, native_size=(320,240))
    try:
        receive(1)
        node.process()
        assert started.wait(1.)
        clock[0] += .1
        receive(2)
        node.process()
        assert node.latest_preview[1:] == (2, 200_000_000)
        clock[0] = 100. + completion_age
        receive(3)
        release.set()
        node._pending_detection[0].result(timeout=2.)
        node.process()
        assert second_started.wait(1.)
        assert len(images) == 3
        shown, sequence, received_ns = node.latest_preview
        expected_sequence = 1 if completion_age <= .25 else 3
        assert (sequence, received_ns) == (expected_sequence, expected_sequence*100_000_000)
        original = image_to_bgr(images[expected_sequence-1])
        np.testing.assert_array_equal(shown[200:,180:230],original[200:,180:230])
        # The observed green box survives on its own frame, never on a newer one.
        assert np.array_equal(shown[150,100],(60,230,100)) == (completion_age <= .25)
        clock[0] += .1
        receive(4)
        node.process()
        assert node.latest_preview[1:] == (4,400_000_000)  # Live refresh resumes on the next frame.
    finally:
        release.set()
        second_release.set()


def test_patrol_requires_serial_and_calibration_zoom_is_explicit():
    with pytest.raises(SystemExit):
        arguments(['--gimbal-patrol'])
    for zoom in ('nan', '0', '7'):
        with pytest.raises(SystemExit):
            arguments(['--calibration-zoom', zoom])
    args = arguments(['--gimbal-serial', '/test/gimbal', '--gimbal-patrol',
                      '--calibration-zoom', '5.5'])
    assert args.gimbal_patrol and args.max_rate == 23. and args.calibration_zoom == 5.5


def test_calibration_and_frame_must_match_confirmed_zoom_epoch(calibrated_app):
    node, *_ = calibrated_app
    node.args.gimbal_serial = '/test/gimbal'
    node.args.calibration_zoom = 5.5
    state = dict(zoom=5.5, zoom_confirmed=True, phase='locked', zoom_completed_monotonic=10.)
    node.control.details = lambda: state
    assert node.calibration_matches_zoom()
    assert not node.frame_matches_zoom(SimpleNamespace(received_monotonic=10.))
    assert node.frame_matches_zoom(SimpleNamespace(received_monotonic=10.01))
    state['zoom'] = 3.
    assert not node.calibration_matches_zoom()
    state.update(zoom=5.5, phase='zooming', zoom_confirmed=False)
    assert not node.calibration_matches_zoom()
    assert not node.frame_matches_zoom(SimpleNamespace(received_monotonic=10.01))


def test_cached_pre_zoom_frame_cannot_publish_metric_or_photo_result(calibrated_app):
    node, frame, images, info, positions, *_ = calibrated_app
    node.args.gimbal_serial = '/test/gimbal'
    now = time.monotonic()
    state = dict(zoom=1., zoom_confirmed=True, phase='waiting', zoom_generation=1,
                 zoom_completed_monotonic=now)
    node.control.details = lambda: state
    node.last_visual_target = None
    node.args.photo_test = True
    frame[0] = SimpleNamespace(image=scene(), sequence=17, native_size=(320,240),
                               received_monotonic=now-.1, received_ns=time.time_ns())
    node.process()
    assert node._pending_detection is None
    assert not positions and not info and node.photo_range is None
    assert node.last_visual_target is None and not node.position.valid
    # An already completed old-frame result must also be rejected independently.
    node.apply_detection(frame[0], frame[0].image, ([], None, [], {}))
    assert not positions and node.position.reason == 'frame_before_zoom_confirmation'


def test_lock_loss_zoom_recovery_discards_old_measurement_roi_and_prepared_command(
        calibrated_app, monkeypatch):
    from std_msgs.msg import String
    node, _, _, _, positions, *_ = calibrated_app
    node.args.gimbal_serial = '/test/gimbal'
    node.args.calibration_zoom = 5.5
    state = dict(zoom=5.5, zoom_confirmed=True, phase='locked', zoom_generation=0,
                 lock_requested=True)
    node.control.details = lambda: state
    image = scene()
    old_frame = SimpleNamespace(sequence=17, received_monotonic=time.monotonic()-.1,
                                received_ns=time.time_ns())
    proposal = YoloProposal((85.,85.,30.,30.),.9,'red')
    old_result = ([candidate()], None, [proposal], {'search_roi': (60,60,100,100)})
    node.apply_detection(old_frame, image, old_result)
    assert node.position.valid and len(positions) == 1 and node._metric_frame_stamps
    node._mission_observation = {'valid': True, 'measurement_stamp': old_frame.received_ns*1e-9}
    node.mission = dict(state='prepared', command_ready=True, command={'target': [1,2,3]},
                        path={'samples': [[1,2,3]]})
    node.rough_preview = {'frozen': True}
    node._latest_image = image
    node.detector.search_roi = old_result[3]['search_roi']
    future = Future()  # A 5.5x inference is still running when recovery begins.
    node._pending_detection = (future, old_frame, image)

    state.update(zoom=3., zoom_confirmed=False, phase='zooming', zoom_generation=1,
                 lock_requested=False)
    assert node.sync_zoom_generation()
    assert not node._metric_frame_stamps and node._mission_observation is None
    assert node.mission['state'] == 'waiting' and not node.mission['command_ready']
    assert node.mission.get('command') is None and node.mission['path'] is None
    assert node.rough_preview is None
    assert not node.position.valid and node._result_frame is None and node._latest_image is None
    assert node._last_target is None and node.last_visual_target is None
    assert node.selector.previous is None and not node.last_yolo_proposals
    assert node._detector_status['search_roi'] is None
    assert node._detector_status['aiming_proposals'] == []
    assert node._discard_detection
    future.set_result(old_result)
    assert node.finish_detection() is None
    assert node.detector.search_roi is None and node._pending_detection is None
    assert len(positions) == 1 and not node.position.valid
    assert not node.sync_zoom_generation()  # One invalidation per physical zoom request.

    monkeypatch.setattr(node, 'prepare_mission',
                        lambda: pytest.fail('3x recovery must not automatically prepare a route'))
    for phase in ('zooming', 'reacquiring'):
        state.update(phase=phase, zoom_confirmed=phase == 'reacquiring',
                     zoom_completed_monotonic=node._zoom_frame_cutoff)
        assert not node.frame_matches_zoom(old_frame)
        node.on_mission_observation(String(data=json.dumps({'valid': True,
            'calibration_valid': True, 'measurement_stamp': time.time()})))
        assert node.mission['state'] == 'waiting' and not node.mission['command_ready']
    assert not node.calibration_matches_zoom()


def test_usb_command_session_sequence_age_and_prepare_gate(calibrated_app):
    from std_msgs.msg import String
    node, *_ = calibrated_app
    actions = []
    node.control.request = lambda action: actions.append(action) or action == 'patrol'
    def send(sequence=1, session=None, age=0., action='patrol'):
        now = node.get_clock().now().nanoseconds * 1e-9
        node.on_usb_command(String(data=json.dumps(dict(
            session_id=session or node.usb_session_id, sequence=sequence,
            stamp=now-age, action=action))))
    send(session='another-session')
    send(age=3.)
    send(age=-1.)
    assert not actions
    send()
    assert actions == ['patrol'] and node.usb_command_ack['accepted']
    send()
    assert actions == ['patrol']
    send(sequence=2, action='prepare')
    assert not node.usb_command_ack['accepted']
    assert not node.mission['command_ready']


def diameter_command(node, value, sequence=1, **overrides):
    from std_msgs.msg import String
    request = dict(action='set_diameter', diameter_m=value, sequence=sequence,
        session_id=node.usb_session_id, stamp=node.get_clock().now().nanoseconds*1e-9)
    request.update(overrides)
    node.on_usb_command(String(data=json.dumps(request)))


def test_diameter_command_invalidates_old_size_geometry_without_resetting_track(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    old_identity = object()
    node.last_visual_target = old_identity
    node.photo_range = {'range_m': 4.}
    node.rough_preview = {'frozen': True, 'path': {'samples': [1]}}
    node.mission.update(state='prepared', command_ready=True, command={'action': 'START'}, path={'old': True})
    node._mission_observation = {'valid': True}
    node._metric_frame_stamps.append(1.)
    monkeypatch.setattr(node.control, 'request', lambda *_: pytest.fail('diameter is not a gimbal action'), raising=False)
    monkeypatch.setattr(node.detector, 'reset_tracking', lambda **_: pytest.fail('identity must survive'))
    monkeypatch.setattr(node.continuity, 'reset', lambda: pytest.fail('identity must survive'))
    diameter_command(node, .2)
    assert node.usb_command_ack['accepted'] and node.args.balloon_diameter_m == .2
    assert node.last_visual_target is old_identity
    assert node.photo_range is node.rough_preview is node._mission_observation is None
    assert not node._metric_frame_stamps and not node.position.valid
    assert node.mission['state'] == 'waiting' and node.mission['path'] is None
    assert not node.mission['command_ready'] and node.mission.get('command') is None


@pytest.mark.parametrize('value', [None, True, False, '0.2', .009, 5.001, float('nan'), float('inf'), -.2,
                                 10**400], ids=lambda value: 'huge_integer' if type(value) is int and value > 5 else None)
def test_diameter_command_rejects_invalid_values(calibrated_app, value):
    node = calibrated_app[0]
    diameter_command(node, value)
    assert node.usb_command_ack['accepted'] is False
    assert node.args.balloon_diameter_m == .3


@pytest.mark.parametrize('value', [.01, 5])
def test_diameter_command_accepts_range_boundaries(calibrated_app, value):
    node = calibrated_app[0]
    diameter_command(node, value)
    assert node.usb_command_ack['accepted'] and node.args.balloon_diameter_m == value


def test_diameter_command_is_profile_guarded_and_same_value_is_noop(calibrated_app):
    node = calibrated_app[0]
    old = node.rough_preview = {'frozen': True}
    diameter_command(node, .3)
    assert node.usb_command_ack['accepted'] and node.rough_preview is old
    node.args.loaded_field_profile = SimpleNamespace(locator_parameters={})
    diameter_command(node, .2, sequence=2)
    assert not node.usb_command_ack['accepted'] and node.args.balloon_diameter_m == .3
    assert node.rough_preview is old


def test_diameter_command_rejects_legacy_external_locator_context(calibrated_app):
    node = calibrated_app[0]
    node.mission_context = {}
    node.mission.update(state='prepared', path={'old_diameter': .3})
    diameter_command(node, .2)
    assert not node.usb_command_ack['accepted'] and node.args.balloon_diameter_m == .3
    assert node.mission['path'] == {'old_diameter': .3}
    packets = []
    node.status_pub = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    node.report('live')
    assert packets[-1]['diameter_editable'] is False


def test_diameter_command_keeps_session_and_replay_guards(calibrated_app):
    node = calibrated_app[0]
    diameter_command(node, .2, session_id='other')
    diameter_command(node, .2, stamp=node.get_clock().now().nanoseconds*1e-9-3.)
    assert node.args.balloon_diameter_m == .3 and node.usb_command_ack is None
    diameter_command(node, .2)
    diameter_command(node, .4)
    assert node.args.balloon_diameter_m == .2 and node.usb_command_ack['accepted']


def test_diameter_change_scales_fresh_optical_range_and_rejects_pending_old_frame(calibrated_app, monkeypatch):
    from balloon_locator import usb_balloon_tracker as implementation
    node, _, _, _, positions, _, _ = calibrated_app
    clock = [100.]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: clock[0])
    node.continuity.clock = node.selector.clock = lambda: clock[0]
    frame = SimpleNamespace(sequence=1, received_monotonic=100., received_ns=time.time_ns())
    node.apply_detection(frame, scene(), ([candidate()], None, [], {}))
    original = node.position
    assert original.valid
    clock[0] = 100.1
    diameter_command(node, .2)
    node.apply_detection(frame, scene(), ([candidate()], None, [], {}))
    assert not node.position.valid and len(positions) == 1
    assert not node._metric_frame_stamps
    clock[0] = 100.2
    fresh = SimpleNamespace(sequence=2, received_monotonic=100.2, received_ns=frame.received_ns+200000000)
    node.apply_detection(fresh, scene(), ([candidate()], None, [], {}))
    assert node.position.valid and len(positions) == 2
    assert node.position.range_m == pytest.approx(original.range_m*2/3)
    assert node.position.optical_xyz_m == pytest.approx(np.asarray(original.optical_xyz_m)*2/3)


def test_diameter_change_recomputes_photo_and_frozen_rough_path_only_on_new_frame(calibrated_app, monkeypatch):
    node = calibrated_app[0]
    clock, state, details, visual, frame = rough_preview_app(node, monkeypatch)
    node.args.photo_test = True
    state['zoom'] = 5.5
    details.update(phase='locked', zoom=5.5, lock_requested=True)
    node.emit_visual_target(visual, frame.received_ns)
    node.update_rough_preview(frame, visual)
    node.process_rough_preview()
    old_photo, old_rough = node.photo_range, node.rough_preview
    assert old_photo and old_rough['frozen']
    result = ([], visual, [], dict(node._detector_status))
    clock[0] += .05
    diameter_command(node, .2)
    node.apply_detection(frame, scene(), result)
    assert node.photo_range is None and node.rough_preview is None
    clock[0] += .05
    state['monotonic'] = clock[0]
    fresh = SimpleNamespace(sequence=2, received_monotonic=clock[0], received_ns=frame.received_ns+100000000)
    node.apply_detection(fresh, scene(), result)
    node.process_rough_preview()
    assert node.photo_range['range_m'] == pytest.approx(old_photo['range_m']*2/3)
    assert node.rough_preview['range_m'] == pytest.approx(old_rough['range_m']*2/3)
    assert node.rough_preview['frozen']
    assert node.rough_preview['raw_target_world'] == pytest.approx(np.asarray(old_rough['raw_target_world'])*2/3)
    assert node.rough_preview['target_world'] == [round(v) for v in node.rough_preview['raw_target_world']]


@pytest.mark.parametrize('period,expected', [(.06, [0,4,8,12,13]), (.2, list(range(14)))])
def test_metric_status_keeps_up_with_fresh_frames_and_reports_loss(calibrated_app, monkeypatch, period, expected):
    from balloon_locator import usb_balloon_tracker as module
    node = calibrated_app[0]
    packets = []
    node.status_pub = SimpleNamespace(publish=lambda msg: packets.append(json.loads(msg.data)))
    clock = [1000.]
    monkeypatch.setattr(module, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    node.continuity.clock = node.selector.clock = module.time.monotonic
    start = clock[0]
    stamps = [10**9 + seq*round(period*1e9) for seq in range(14)]
    for seq in range(14):
        clock[0] = start + seq*period
        frame = SimpleNamespace(sequence=seq, received_monotonic=clock[0]-.05,
                                received_ns=stamps[seq])
        node.apply_detection(frame, scene(), ([candidate()] if seq<13 else [], None, [], {}))
        packet = packets[-1]
        assert packet['result_received_ns'] == stamps[packet['result_source_sequence']]
        if seq < 13:
            age = packet['result_age_sec'] + (seq-packet['result_source_sequence'])*period
            assert packet['coordinate_valid'] and age < .5, (seq, packet['coordinate_reason'], age)
        else:
            assert not packet['coordinate_valid'] and packet['result_source_sequence'] == seq
    assert [msg['result_source_sequence'] for msg in packets] == expected


def test_capture_receipt_and_reader_id_are_reported_independently_of_result(calibrated_app):
    node, frame = calibrated_app[:2]
    packets = []
    node.status_pub = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    frame[0] = SimpleNamespace(image=np.zeros((240,320,3),np.uint8), sequence=12,
        received_monotonic=time.monotonic()-.1, received_ns=time.time_ns(), native_size=(320,240),
        capture_session=4)
    node.process()
    node._result_frame = None
    node.last_status_time = 0.
    node.report('live')
    assert packets[-1]['capture_session'] == 4 and packets[-1]['source_sequence'] == 12
    assert .09 <= packets[-1]['source_age_sec'] < .5
    assert packets[-1]['result_age_sec'] is None
    assert packets[-1]['result_received_ns'] is None
    frame[0] = None
    node.last_status_time = 0.
    node.process()
    assert packets[-1]['source_age_sec'] is None and packets[-1]['video'] == 'waiting'


def test_usb_status_reports_current_diameter_and_profile_editability(calibrated_app):
    node = calibrated_app[0]
    packets = []
    node.status_pub = SimpleNamespace(publish=lambda message: packets.append(json.loads(message.data)))
    node.report('live')
    assert packets[-1]['balloon_diameter_m'] == .3 and packets[-1]['diameter_editable'] is True
    node.args.loaded_field_profile = SimpleNamespace(locator_parameters={})
    node.last_status_time = 0.
    node.report('live')
    assert packets[-1]['diameter_editable'] is False


def test_zoom_failure_keeps_fresh_visual_detection_available(calibrated_app):
    node, *_ = calibrated_app
    node.args.gimbal_serial = '/test/gimbal'
    node.control.details = lambda: dict(phase='blocked', zoom=5.2, zoom_confirmed=False,
                                        zoom_completed_monotonic=10.)
    assert node.frame_matches_zoom(SimpleNamespace(received_monotonic=11.))
    assert not node.calibration_matches_zoom()
    assert not node.frame_matches_zoom(SimpleNamespace(received_monotonic=9.))


def test_explicit_new_search_resets_ambiguity_at_worker_boundary(calibrated_app):
    from concurrent.futures import Future
    node, *_ = calibrated_app
    reset = []
    node.detector.reset_tracking = lambda **kw: reset.append(kw['preserve_ambiguity'])
    future = Future()
    node._pending_detection = (future, None, None)
    node.clear_visual_tracking(1, preserve_ambiguity=False)
    node.clear_visual_tracking(2)  # Later zoom/capture reset cannot undo explicit reselection.
    assert not reset
    future.set_result(([], None, [], {}))
    node.finish_detection()
    assert reset == [False]
    assert node._discard_preserve_ambiguity


def test_locked_observation_preparation_reuses_current_metric_frames(calibrated_app, monkeypatch):
    from balloon_locator import usb_mission
    from std_msgs.msg import String
    node, *_ = calibrated_app
    node.args.gimbal_serial = '/test/gimbal'
    node.args.calibration_zoom = 5.5
    state = dict(phase='locked', lock_requested=True, zoom=5.5, zoom_confirmed=True)
    node.control.details = lambda: state
    node._metric_frame_stamps.extend([100., 100.1])
    node.mission_context = {'world_frame': 'world_z_up'}
    calls = []
    def prepare(context, observation, **kw):
        calls.append((context, observation, kw))
        return dict(state='prepared', reason='draft', missing=[], command_ready=True, command={},
                    measurement_stamp=100., expires_at=float('inf'), calibration_revision='test')
    monkeypatch.setattr(usb_mission, 'prepare_from_observation', prepare)
    node.on_mission_observation(String(data=json.dumps({'measurement_stamp': 100.1,
        'valid': True, 'calibration_valid': True, 'calibration_revision': 'test'})))
    assert calls[0][2]['accepted_frame_stamps'] == [100., 100.1]
    assert calls[0][2]['zoom'] == 5.5
    assert node.mission['state'] == 'prepared'
    node.on_mission_observation(String(data=json.dumps({'measurement_stamp': 100.2,
        'valid': True, 'calibration_valid': True, 'calibration_revision': 'test'})))
    assert len(calls) == 1  # Freeze this draft until an explicit preparation request/unlock.
    node.args.photo_test = True
    node.prepare_mission()
    assert not node.mission['command_ready'] and node.mission['command'] is None
    assert 'real_balloon_measurement' in node.mission['missing']


@pytest.mark.parametrize('manual_local', [False, True])
def test_55x_lock_builds_real_plan_then_preserves_it_through_sway_and_expiry(
        calibrated_app, monkeypatch, manual_local):
    from pymavlink import mavutil
    from std_msgs.msg import String
    node, *_ = calibrated_app
    monkeypatch.setattr(mavutil, 'mavlink_connection',
        lambda *a, **k: pytest.fail('mission preparation must not open a transport'))
    clock = [100.1]
    monkeypatch.setattr(node, 'get_clock', lambda: SimpleNamespace(
        now=lambda: SimpleNamespace(nanoseconds=round(clock[0] * 1e9))))
    node.args.gimbal_serial = '/test/gimbal'
    node.args.calibration_zoom = 5.5
    node.control.details = lambda: dict(
        phase='locked', lock_requested=True, zoom=5.5, zoom_confirmed=True)
    node.mission_context = dict(world_frame='world_z_up', home_world=[0., 0., .5],
        plan_options=dict(controller_profile='legacy', max_speed=1.5, max_acceleration=.6,
            max_jerk=1.2, takeoff_height=3., standoff=1.,
            target_is_virtual_waypoint=False, target_is_pass_through_gate=False),
        ned_reference=dict(frame_id='local_ned', origin_role='camera_rotation_center',
            origin_world=[2., 3., 1.5], north_yaw_world_rad=0.),
        command_context=dict(cam_lat_deg=37., cam_lon_deg=127.,
            cam_height_above_home_m=1., declination_deg=0., target_system=1, target_component=191))
    observation = dict(valid=True, frame_id='local_ned', pose_source='gimbal',
        calibration_valid=True, calibration_revision='synthetic-55x-survey',
        station_offset_ned=[0., 0., 0.], n=30, sigma_m=.1,
        measurement_stamp=100., measurement_wall_age=.1,
        ground_truth_used=False, zoom=5.5, ned=[28., -9., -8.5],
        covariance=(np.eye(3) * .01).tolist())
    if manual_local:
        node.mission_context.pop('command_context')
        node.mission_context.update(home_world=[3.,0.,-1.], home_source='manual_user',
                                    field_profile_revision='profile-content-hash')
        observation['field_profile_revision']='profile-content-hash'
    expected_state='preview_only' if manual_local else 'prepared'
    node._metric_frame_stamps.append(observation['measurement_stamp'])
    node.on_mission_observation(String(data=json.dumps(observation)))
    assert node.mission['state'] == expected_state
    assert node.mission['geometry_ready'] and node.mission['command_ready'] is (not manual_local)
    if manual_local:
        assert node.mission['home_source']=='manual_user' and not node.mission['launch_ready']
        assert node.mission['field_profile_revision']=='profile-content-hash'
    assert node.mission['actual_sent'] is False
    assert node.mission['target_world'] == pytest.approx([30., 12., 10.])
    plan = node.mission['path']
    assert plan['home'] == node.mission_context['home_world'] and len(plan['samples']) > 2
    frozen_plan = json.dumps(plan, sort_keys=True)
    command = node.mission['command']

    # Fresh observations keep arriving, but sway must not move the prepared route.
    clock[0] = 100.3
    observation.update(measurement_stamp=100.2, ned=[28.1, -9.1, -8.5])
    node._metric_frame_stamps.append(observation['measurement_stamp'])
    node.on_mission_observation(String(data=json.dumps(observation)))
    assert node.mission['state'] == expected_state
    assert node.mission['command_ready'] is (not manual_local)
    assert node.mission['path'] is plan and node.mission['command'] is command
    assert json.dumps(plan, sort_keys=True) == frozen_plan

    # The original command lease expires even with a fresh, valid new observation.
    clock[0] = 100.6
    observation.update(measurement_stamp=100.5, ned=[28.2, -9.1, -8.5])
    node._metric_frame_stamps.append(observation['measurement_stamp'])
    node.on_mission_observation(String(data=json.dumps(observation)))
    assert node.mission['state'] == 'expired' and not node.mission['command_ready']
    assert node.mission['command'] is None and node.mission['actual_sent'] is False
    assert node.mission['path'] is plan and json.dumps(plan, sort_keys=True) == frozen_plan
    clock[0] = 100.8
    observation['measurement_stamp'] = 100.7
    node._metric_frame_stamps.append(observation['measurement_stamp'])
    node.on_mission_observation(String(data=json.dumps(observation)))
    assert node.mission['state'] == 'expired' and node.mission['path'] is plan


@pytest.mark.parametrize('state', ['prepared','preview_only'])
@pytest.mark.parametrize('failure',
                         ['expired', 'invalid', 'revision', 'unlocked', 'photo', 'zooming', 'reacquiring'])
def test_prepared_command_revoked_without_replanning_on_invalidity(calibrated_app, monkeypatch, failure, state):
    from std_msgs.msg import String
    node, *_ = calibrated_app
    now = node.get_clock().now().nanoseconds*1e-9
    phase = {'unlocked': 'tracking', 'zooming': 'zooming',
             'reacquiring': 'reacquiring'}.get(failure, 'locked')
    node.control.details = lambda: dict(phase=phase)
    node._mission_observation = dict(valid=failure != 'invalid', calibration_valid=True,
        calibration_revision='changed' if failure == 'revision' else 'test')
    node.args.photo_test = failure == 'photo'
    path = {'samples': []}
    node.mission = dict(state=state, command_ready=state=='prepared', command={}, path=path,
                        calibration_revision='test', measurement_stamp=now-.2,
                        expires_at=now-.1 if failure == 'expired' else now+.3)
    node.validate_prepared_mission()
    assert node.mission['state'] == 'expired' and not node.mission['command_ready']
    assert node.mission['command'] is None and node.mission['path'] is path
    monkeypatch.setattr(node, 'prepare_mission', lambda: pytest.fail('expired route must not be replaced'))
    node.on_mission_observation(String(data=json.dumps(node._mission_observation)))
    assert node.mission['state'] == 'expired' and node.mission['path'] is path


def test_control_disconnect_timer_revokes_old_coordinates_without_waiting_for_a_camera_frame(
        calibrated_app, monkeypatch):
    node, _, _, _, positions, *_ = calibrated_app
    node.args.gimbal_serial = '/fake-only'
    node.args.calibration_zoom = 5.5
    state = dict(zoom=5.5, zoom_confirmed=True, phase='locked', zoom_generation=0,
                 lock_requested=True)
    node.control.details = lambda: state
    image = scene()
    frame = SimpleNamespace(sequence=9, received_monotonic=time.monotonic()-.1,
                            received_ns=time.time_ns())
    result = ([candidate()], None, [], {'search_roi': (60,60,100,100)})
    node.apply_detection(frame, image, result)
    assert node.position.valid and node._metric_frame_stamps and len(positions) == 1
    node._mission_observation = {'valid': True}
    node._published_attitude_at = time.monotonic()
    node.mission = dict(state='prepared', command_ready=True, command={'target': [1,2,3]},
                        path={'samples': [[1,2,3]]})
    future = Future()
    node._pending_detection = (future, frame, image)
    node.control.update = lambda: state.update(zoom=None, zoom_confirmed=False, phase='waiting',
                                               zoom_generation=1, lock_requested=False)
    monkeypatch.setattr(node.capture, 'latest',
                        lambda: pytest.fail('revocation must not wait for image processing'))
    node.update_control()
    assert node.mission['state'] == 'waiting' and not node.mission['command_ready']
    assert node.mission['path'] is None and node.mission.get('command') is None
    assert not node._metric_frame_stamps and node._mission_observation is None
    assert node._published_attitude_at is None
    assert not node.position.valid and node.last_visual_target is None
    assert node._detector_status['search_roi'] is None
    assert node._discard_detection and node.last_status_time == 0.
    future.set_result(result)
    assert node.finish_detection() is None
    assert len(positions) == 1 and not node.position.valid
