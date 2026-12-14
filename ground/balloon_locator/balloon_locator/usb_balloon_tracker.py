"""Real HDMI–USB video, red-balloon candidates, and optional SIYI tracking.

Uses receive times, not calibrated camera exposure times. No flight nodes.
"""
import argparse
import array
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from geometry_msgs.msg import PointStamped, Vector3Stamped
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import Float32, String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .balloon_detector import RED_HSV_RANGES, parse_hsv_ranges
from .detector_backend import DetectionPipeline
from .camera_calibration import CameraCalibration
from .camera_coordinates import CAMERA_OPTICAL_FRAME, CameraPosition, estimate_camera_position
from .photo_range import estimate_photo_range
from .ros_utils import bgr_to_image


class TargetConfirmation:
    """Follow a nearby red candidate; never keep a lost target alive."""
    def __init__(self, confirm_frames=3, max_age=.5, clock=time.monotonic):
        self.confirm_frames, self.max_age, self.clock = confirm_frames, max_age, clock
        self.reset()

    def reset(self):
        self.previous = None
        self.stamp = None
        self.streak = 0

    def update(self, detections, stamp):
        if (not math.isfinite(stamp) or not 0 <= self.clock() - stamp <= self.max_age
                or self.stamp is not None and stamp <= self.stamp):
            self.reset()
            return None
        if self.stamp is not None and stamp - self.stamp > self.max_age:
            self.reset()
        if not detections:
            self.reset()
            return None
        matches = []
        if self.previous is not None:
            p = self.previous
            matches = [d for d in detections if .5 <= d.diameter_px / p.diameter_px <= 2.
                       and math.hypot(d.cx - p.cx, d.cy - p.cy) <= max(24., p.diameter_px)]
        if matches:
            chosen = min(matches, key=lambda d: math.hypot(d.cx-self.previous.cx, d.cy-self.previous.cy))
            self.streak += 1
        else:
            chosen = max(detections, key=lambda d: d.score * d.diameter_px)
            self.streak = 1
        self.previous, self.stamp = chosen, stamp
        return chosen if self.streak >= self.confirm_frames else None


@dataclass(frozen=True)
class TrackingTarget:
    bbox: tuple
    score: float
    source: str
    observed_diameter_px: float = None
    observed_detection: object = None


class TargetContinuity:
    """Confirm a contour first, then bridge short gaps using fresh CSRT updates.

    Tracking boxes are for image pointing only, never diameter measurements.
    Every loss requires the existing consecutive contour confirmation again.
    """
    def __init__(self, selector, ranges, grace_sec=.8, clock=time.monotonic, tracker_factory=None):
        if not math.isfinite(grace_sec) or not 0 <= grace_sec <= 2:
            raise ValueError('track grace must be between 0 and 2 seconds')
        self.selector, self.ranges, self.grace_sec = selector, ranges, grace_sec
        self.clock, self.tracker_factory = clock, tracker_factory
        self.reset()

    def reset(self):
        self.selector.reset()
        self.tracker = self.bbox = self.shape = self.last_stamp = None
        self.last_confirmed = self.confirmed_area = self.initial_coverage = None

    @staticmethod
    def _valid_box(box, shape):
        try:
            x,y,w,h = map(float,box)
            return (all(math.isfinite(v) for v in (x,y,w,h)) and min(w,h) >= 2
                    and min(x,y) >= 0 and x+w <= shape[1] and y+h <= shape[0])
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _near(box, previous):
        x,y,w,h = box
        px,py,pw,ph = previous
        return (.5 <= w*h/(pw*ph) <= 2.
                and math.hypot(x+w/2-px-pw/2,y+h/2-py-ph/2) <= max(48.,1.5*math.hypot(pw,ph)))

    @staticmethod
    def _overlap(box, previous):
        x,y,w,h = box
        px,py,pw,ph = previous
        intersection = max(0.,min(x+w,px+pw)-max(x,px))*max(0.,min(y+h,py+ph)-max(y,py))
        return intersection/(w*h+pw*ph-intersection)

    @staticmethod
    def _small(image):
        if image.shape[1] <= 960:
            return image
        return cv2.resize(image,(960,max(2,round(image.shape[0]*960/image.shape[1]))),
                          interpolation=cv2.INTER_AREA)

    def _coverage(self, image, box):
        x,y,w,h = box
        x0,y0 = max(0,math.floor(x-w/4)),max(0,math.floor(y-h/4))
        x1,y1 = min(image.shape[1],math.ceil(x+1.25*w)),min(image.shape[0],math.ceil(y+1.25*h))
        hsv = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2],np.uint8)
        for low,high in self.ranges:
            mask |= cv2.inRange(hsv,np.array(low,np.uint8),np.array(high,np.uint8))
        left,top = max(0,round(x)-x0),max(0,round(y)-y0)
        right,bottom = min(mask.shape[1],round(x+w)-x0),min(mask.shape[0],round(y+h)-y0)
        inside = mask[top:bottom,left:right]
        if not inside.size:
            return 0.,1.
        count = np.count_nonzero(inside)
        ring_pixels = mask.size-inside.size
        ring = (np.count_nonzero(mask)-count)/ring_pixels if ring_pixels else 1.
        return count/inside.size,ring

    def _appearance(self, image, box, initial=False):
        coverage,background = self._coverage(image,box)
        minimum = .2 if initial else max(.15,.35*self.initial_coverage)
        return coverage if minimum <= coverage < .98 and background < .85 else None

    @staticmethod
    def _detected(target):
        return TrackingTarget(tuple(target.bbox),float(target.score),'detected',float(target.diameter_px),target)

    def update(self, image, detections, received):
        if (image is None or not math.isfinite(received) or not 0 <= self.clock()-received <= .5
                or self.last_stamp is not None and not 0 < received-self.last_stamp <= .5):
            self.reset()
            return None
        self.last_stamp = received
        if not self.grace_sec:
            chosen = self.selector.update(detections,received)
            return self._detected(chosen) if chosen is not None else None
        if self.tracker is None:
            chosen = self.selector.update(detections,received)
            if chosen is None:
                return None
            if not self._valid_box(chosen.bbox,image.shape):
                self.reset()
                return None
        elif image.shape != self.shape:
            self.reset()
            return None
        small = self._small(image)
        sx,sy = image.shape[1]/small.shape[1],image.shape[0]/small.shape[0]
        if self.tracker is None:
            x,y,w,h = chosen.bbox
            box = (round(x/sx),round(y/sy),round(w/sx),round(h/sy))
            if not self._valid_box(box,small.shape):
                self.reset()
                return None
            coverage = self._appearance(small,box,initial=True)
            if coverage is None:
                self.reset()
                return None
            try:
                tracker = (self.tracker_factory or cv2.TrackerCSRT_create)()
                initialized = tracker.init(small,box)
            except (cv2.error,ValueError,AttributeError):
                self.reset()
                return None
            if initialized is False or self.clock()-received > .5:
                self.reset()
                return None
            self.tracker,self.bbox,self.shape = tracker,tuple(chosen.bbox),image.shape
            self.last_confirmed,self.confirmed_area = received,w*h
            self.initial_coverage = coverage
            return self._detected(chosen)
        try:
            ok,box = self.tracker.update(small)
        except (cv2.error,ValueError):
            ok,box = False,None
        if not ok or not self._valid_box(box,small.shape):
            self.reset()
            return None
        x,y,w,h = map(float,box)
        source_box = (x*sx,y*sy,w*sx,h*sy)
        if (not self._near(source_box,self.bbox)
                or not .35 <= source_box[2]*source_box[3]/self.confirmed_area <= 2.5
                or self._appearance(small,box) is None or self.clock()-received > .5):
            self.reset()
            return None
        self.bbox = source_box
        matches = [d for d in detections if self._valid_box(d.bbox,image.shape)
                   and self._near(d.bbox,source_box) and self._overlap(d.bbox,source_box) >= .3]
        if matches:
            cx,cy = source_box[0]+source_box[2]/2,source_box[1]+source_box[3]/2
            chosen = min(matches,key=lambda d:math.hypot(d.cx-cx,d.cy-cy))
            self.last_confirmed = received
            self.confirmed_area = chosen.bbox[2]*chosen.bbox[3]
            return self._detected(chosen)
        if received-self.last_confirmed > self.grace_sec:
            self.reset()
            return None
        # CSRT supplies no confidence or measured silhouette diameter.
        return TrackingTarget(source_box,0.,'tracked')


class FrameFreshness:
    """Conservative repeated-image check; not proof of sensor exposure freshness."""
    def __init__(self, freeze_sec=2.):
        self.freeze_sec = freeze_sec
        self.reset()

    def reset(self):
        self.previous = None
        self.changed = None

    def update(self, image, received, now):
        if not 0 <= now - received <= .5:
            self.reset()
            return False
        # Downsampling can erase motion of distant targets a few pixels wide.
        if self.previous is None or not np.array_equal(image, self.previous):
            self.changed = received
        self.previous = image.copy()
        return received - self.changed < self.freeze_sec


def target_ranges(mode):
    if mode == 'black-round':
        return parse_hsv_ranges([0,0,0,180,255,85])
    return parse_hsv_ranges(RED_HSV_RANGES)


def detection_message(target, stamp_ns, class_id='balloon', *, measured=False, frame_id=CAMERA_OPTICAL_FRAME):
    msg = Detection2DArray()
    msg.header.stamp.sec = stamp_ns // 1_000_000_000
    msg.header.stamp.nanosec = stamp_ns % 1_000_000_000
    msg.header.frame_id = frame_id
    if target is not None:
        det = Detection2D()
        det.header = msg.header
        if measured:
            observation = getattr(target,'observed_detection',target)
            if observation is None:
                return msg
            det.bbox.center.position.x,det.bbox.center.position.y = observation.cx,observation.cy
            det.bbox.size_x = det.bbox.size_y = observation.diameter_px
        else:
            x,y,w,h = target.bbox
            det.bbox.center.position.x, det.bbox.center.position.y = x+w/2,y+h/2
            det.bbox.size_x, det.bbox.size_y = w,h
        hypothesis = ObjectHypothesisWithPose()
        source = getattr(target,'source','detected')
        hypothesis.hypothesis.class_id = class_id + ('_tracked' if source == 'tracked' else '')
        hypothesis.hypothesis.score = float(target.score)
        det.results.append(hypothesis)
        msg.detections.append(det)
    return msg


def yolo_proposal_message(proposals, stamp_ns, frame_id=CAMERA_OPTICAL_FRAME):
    """Separate display topic: its boxes must never enter metric/control paths."""
    message = detection_message(None, stamp_ns, frame_id=frame_id)
    for proposal in proposals:
        detection = Detection2D(header=message.header, id='yolo_proposal')
        x, y, width, height = proposal.bbox
        detection.bbox.center.position.x = x + width/2
        detection.bbox.center.position.y = y + height/2
        detection.bbox.size_x, detection.bbox.size_y = width, height
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = proposal.class_id
        hypothesis.hypothesis.score = proposal.confidence
        detection.results.append(hypothesis)
        message.detections.append(detection)
    return message


def visual_target_message(target, stamp_ns, frame_id=CAMERA_OPTICAL_FRAME):
    """Image-only temporal target; separate from steering and metric topics."""
    message = yolo_proposal_message([target] if target is not None else [], stamp_ns, frame_id)
    if target is not None:
        if target.source not in ('detected', 'predicted'):
            raise ValueError('invalid_visual_target_source')
        message.detections[0].id = 'yolo_' + target.source
    return message


def draw_visual_box(image, target, *, mirror=False, approximate_range=None):
    x,y,w,h = target.bbox
    if mirror:
        x = image.shape[1]-x-w
    x,y,w,h = map(round,(x,y,w,h))
    predicted = target.source == 'predicted'
    color = (0,180,255) if predicted else (60,230,100)
    if predicted:
        for start in range(0,w,16):
            for yy in (y,y+h):
                cv2.line(image,(x+start,yy),(x+min(start+8,w),yy),color,2)
        for start in range(0,h,16):
            for xx in (x,x+w):
                cv2.line(image,(xx,y+start),(xx,y+min(start+8,h)),color,2)
    else:
        cv2.rectangle(image,(x,y),(x+w,y+h),color,2)
    label = f'ballon {target.confidence:.0%} / ' + ('PREDICTED' if predicted else 'DETECTED')
    if approximate_range is not None:
        label += f" / APPROX {approximate_range['range_m']:.2f} m"
    cv2.putText(image,label,(max(0,x),max(135,y-7)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)


class LocalPreview:
    """Main-thread HighGUI display; one latest image, no ROS transport or queue."""
    def __init__(self,width,height):
        self.window='Camera detection - Direct preview (Q / Esc to close)'
        self.displayed=deque(maxlen=120)
        self.last_sequence=None
        self.last_image=None
        self.last_paint=0.
        cv2.namedWindow(self.window,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window,min(width,1280),round(height*min(width,1280)/width))

    def update(self,latest):
        now=time.monotonic()
        while self.displayed and now-self.displayed[0]>=1.:
            self.displayed.popleft()
        if latest is not None:
            image,sequence,received_ns=latest
            new_frame=received_ns is not None and sequence!=self.last_sequence
            if new_frame:
                self.displayed.append(now)
                self.last_sequence=sequence
            if image is not self.last_image or new_frame or now-self.last_paint>=.1:
                shown=image.copy()
                age=(time.time_ns()-received_ns)/1e6 if received_ns is not None else None
                age_label=f'{age:.0f} ms' if age is not None and age>=0 else 'unavailable'
                label=(f'FRAME {sequence} | displayed {len(self.displayed):.0f} fps (last 1 s)'
                       f' | host_receive age {age_label} | Q / Esc: quit')
                cv2.rectangle(shown,(0,max(0,shown.shape[0]-35)),(shown.shape[1],shown.shape[0]),(20,20,20),-1)
                cv2.putText(shown,label,(12,shown.shape[0]-12),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
                cv2.imshow(self.window,shown)
                self.last_image,self.last_paint=image,now
        # Always pump GUI events, including before the first camera frame.
        # OpenCV 4.5.4 GTK returns -1 for unsupported WND_PROP_VISIBLE: use keys.
        return cv2.waitKey(1)&0xff not in (ord('q'),ord('Q'),27)

    def close(self):
        try:cv2.destroyWindow(self.window)
        except cv2.error:pass


class UsbBalloonTracker(Node):
    def __init__(self, args, *, reset_locator=None):
        super().__init__('usb_balloon_tracker', use_global_arguments=False)
        self._reset_locator=reset_locator
        self.capture = self.control = self._detector_worker = None
        self._pending_detection = None
        self._discard_detection = False
        self._discard_preserve_ambiguity = True
        try:
            self._configure(args)
        except Exception:
            self.close()
            raise

    def _configure(self, args):
        from .usb_capture import UsbCapture
        from .usb_gimbal_control import GimbalControl
        if args.detector_backend == 'yolo_opencv' and args.gimbal_ip:
            raise ValueError('USB yolo_opencv is observation-only; --gimbal-ip requires the separate ROS detector/control processes')
        self.args = args
        self.detector = DetectionPipeline(args.detector_backend,
            temporal_tracking=args.detector_backend == 'yolo_opencv' and args.yolo_temporal_tracking,
            camera_motion_compensation=bool(args.gimbal_serial and args.yolo_temporal_tracking
                                            and args.detector_backend == 'yolo_opencv'),
            acquisition_tiles=(args.detector_backend == 'yolo_opencv'
                               and args.yolo_temporal_tracking and args.yolo_acquisition_tiles),
            visual_color_min_fraction=args.yolo_min_color_fraction,
            color_candidate_rois=args.detector_backend == 'yolo_opencv' and args.yolo_color_candidate_rois,
            batch_rois=args.detector_backend == 'yolo_opencv' and args.yolo_batch_rois,
            track_grace_sec=args.track_grace_sec, confirm_frames=args.confirm_frames,
            **{name: getattr(args, name) for name in
               ('yolo_model_path', 'yolo_class_id', 'yolo_confidence', 'yolo_imgsz', 'yolo_device')})
        self.frame_id = 'webcam_optical' if args.allow_integrated_camera else CAMERA_OPTICAL_FRAME
        profile = getattr(args, 'loaded_field_profile', None)
        self.calibration = (profile.calibration if profile is not None else
                            CameraCalibration(args.calibration_file) if args.calibration_file else None)
        if self.calibration is not None and (args.width,args.height) != (self.calibration.width,self.calibration.height):
            raise ValueError('requested_capture_resolution_does_not_match_calibration')
        self.intrinsics = ((float(self.calibration.k[0,0]),float(self.calibration.k[1,1]),
                            float(self.calibration.k[0,2]),float(self.calibration.k[1,2]))
                           if self.calibration is not None else None)
        self.position = estimate_camera_position(None,self.intrinsics,args.balloon_diameter_m,target_mode=args.target)
        # A full-image FOV assumption also requires native geometry: letterbox
        # padding would inflate the focal length used by the photo-only estimate.
        capture_options = (dict(require_native_size=True)
                           if self.calibration is not None or args.photo_test or args.rough_path_preview else {})
        capture_options['input_format'] = args.input_format
        if args.allow_integrated_camera:
            capture_options['allow_integrated_camera'] = True
        self.capture = UsbCapture(args.device,args.width,args.height,args.input_fps,args.process_fps,**capture_options)
        self.control = GimbalControl(self, ip=args.gimbal_ip, serial_device=args.gimbal_serial,
                                     baud=args.gimbal_baud,
                                     width=args.width, height=args.height, max_rate=args.max_rate,
                                     yaw_sign=args.yaw_sign, pitch_sign=args.pitch_sign,
                                     patrol=args.gimbal_patrol)
        if args.gimbal_start_paused:
            self.control.request('stop')
        self.usb_session_id = uuid4().hex
        self.usb_command_ack = None
        self._command_sequence = -1
        self._zoom_generation = 0
        self._zoom_frame_cutoff = -math.inf
        self._diameter_frame_cutoff = -math.inf
        self.mission = self._empty_mission()
        self.clear_rough_preview()
        self._metric_frame_stamps = deque(maxlen=16)
        self._mission_observation = None
        self.mission_context = profile.mission_context if profile is not None else None
        if args.mission_context and profile is None:
            with open(args.mission_context, encoding='utf-8') as source:
                self.mission_context = json.load(source)
            if not isinstance(self.mission_context, dict):
                raise ValueError('mission context must be a measured configuration object')
        self.create_subscription(String, '/balloon/usb_command', self.on_usb_command, 10)
        self.create_subscription(String, '/balloon/status', self.on_mission_observation, 1)
        self.gimbal_attitude_pub = self.create_publisher(Vector3Stamped, '/gimbal/attitude', 10)
        self.gimbal_zoom_pub = self.create_publisher(Float32, '/gimbal/zoom', 10)
        self._published_attitude_at = None
        self.selector = TargetConfirmation(args.confirm_frames)
        self.freshness = FrameFreshness(args.freeze_sec)
        self.ranges = target_ranges(args.target)
        self.continuity = TargetContinuity(self.selector,self.ranges,args.track_grace_sec)
        self.images = self.create_publisher(CompressedImage, '/balloon/image_annotated/compressed', QoSProfile(depth=1))
        self.preview_raw = self.create_publisher(Image, '/balloon/image_annotated', QoSProfile(depth=1))
        self.raw = self.create_publisher(Image, '/camera/image_raw', qos_profile_sensor_data)
        self.camera_info = self.create_publisher(CameraInfo, '/camera/camera_info', qos_profile_sensor_data)
        self.position_pub = self.create_publisher(PointStamped, '/balloon/position_camera', 10)
        self.detections = self.create_publisher(Detection2DArray, '/balloon/detections', 10)
        self.tracking_targets = self.create_publisher(Detection2DArray, '/balloon/tracking_target', 10)
        self.yolo_proposals_pub = self.create_publisher(Detection2DArray, '/balloon/yolo_proposals', QoSProfile(depth=1))
        self.last_yolo_proposals = []
        self.visual_targets_pub = self.create_publisher(Detection2DArray, '/balloon/visual_target', QoSProfile(depth=1))
        self.last_visual_target = None
        self.photo_range = None
        self.status_pub = self.create_publisher(String, '/balloon/usb_status', 1)
        self.last_seq = -1
        self._capture_session = None
        self._source_received = None
        self.frames = 0
        self.last_status_time = 0.
        self._reported_metric_valid = False
        self.last_blank = 0.
        self.latest_preview = None
        self.preview_received_ns = None
        self._last_detection_seq = -1
        self._latest_image = None
        self._latest_fresh = False
        self._result_frame = None
        self._last_target = None
        self.processing_state = 'idle'
        self._detector_status = self.detector_status()
        # A finished inference wakes the ROS thread instead of waiting for the
        # next capture tick. The worker never publishes or mutates UI state.
        self._detection_ready = self.create_guard_condition(self.process)
        self._detector_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='balloon_detect')
        self.capture.start()
        self.create_timer(.02, self.update_control)
        self.create_timer(1. / args.process_fps, self.process)
        if args.rough_path_preview:
            self.create_timer(.01, self.process_rough_preview)

    @staticmethod
    def _empty_mission():
        return dict(state='waiting', reason='좌표 락 후 교정된 좌표·기체 시작점 확인 필요',
                    target_world=None, target_ned=None, path=None, command_ready=False,
                    missing=['calibrated_world_target', 'vehicle_home_world', 'command_context'])

    def on_usb_command(self, message):
        """Session-scoped observation commands. Never publishes flight approval."""
        try:
            request = json.loads(message.data)
            sequence = request['sequence']
            stamp = request['stamp']
            if (request.get('session_id') != self.usb_session_id or type(sequence) is not int
                    or sequence <= self._command_sequence or type(stamp) not in (float, int)
                    or not math.isfinite(stamp)
                    or not 0 <= self.get_clock().now().nanoseconds*1e-9-stamp <= 2.):
                return
            self._command_sequence = sequence
            action = request.get('action')
            if action == 'set_diameter':
                accepted, reason = self.set_balloon_diameter(request.get('diameter_m'))
            elif action == 'prepare':
                accepted = self.control.details().get('lock_requested', False)
                if accepted:
                    self.prepare_mission()
                reason = self.mission['reason']
            else:
                accepted = self.control.request(action)
                if accepted and action in ('patrol', 'unlock', 'stop', 'lock'):
                    self.mission = self._empty_mission()
                    self.clear_rough_preview()
                if accepted and action in ('patrol', 'unlock'):
                    self.continuity.reset()
                    self.clear_visual_tracking(self.get_clock().now().nanoseconds,
                                               preserve_ambiguity=False)
                reason = self.control.reason
            self.usb_command_ack = dict(sequence=sequence, accepted=bool(accepted),
                                        reason=reason)
            self.last_status_time = 0.
        except (ValueError, TypeError, KeyError):
            return

    def set_balloon_diameter(self, value):
        """Change measurement scale without disturbing visual identity or aiming."""
        if getattr(self.args, 'loaded_field_profile', None) is not None or self.mission_context is not None:
            return False, '교정 프로필·실측 경로 설정의 풍선 지름은 해당 설정에서 변경하세요'
        if type(value) not in (int, float) or not .01 <= value <= 5. or not math.isfinite(value):
            return False, '풍선 지름은 1~500 cm의 유한한 숫자여야 합니다'
        if value == self.args.balloon_diameter_m:
            return True, '풍선 지름 유지'
        self.args.balloon_diameter_m = float(value)
        # Pending inference carries pixels, not metres. Keep it for tracking,
        # but only frames captured after this change may restore geometry.
        self._diameter_frame_cutoff = time.monotonic()
        self.photo_range = None
        self.position = CameraPosition(False, 'diameter_changed_waiting_for_fresh_frame')
        self.clear_rough_preview()
        self.mission = self._empty_mission()
        self.mission['reason'] = '풍선 지름 변경 · 새 관측으로 경로 재계산 대기'
        self._mission_observation = None
        self._metric_frame_stamps.clear()
        return True, '풍선 지름 적용 · 새 관측으로 거리·경로 재계산'

    def prepare_mission(self):
        # The existing calibrated locator owns NED estimation. Never reinterpret
        # this app's optical XYZ as world XYZ or load a target from a config file.
        from .usb_mission import prepare_from_observation
        state = self.control.details()
        self.mission = prepare_from_observation(self.mission_context, self._mission_observation,
            current_stamp=self.get_clock().now().nanoseconds*1e-9,
            accepted_frame_stamps=list(self._metric_frame_stamps),
            zoom=state.get('zoom') if state.get('zoom_confirmed') else None)
        local_missing = []
        if not self.calibration_matches_zoom():
            local_missing.append('calibration_at_current_zoom')
        if self.args.photo_test:
            local_missing.append('real_balloon_measurement')
        if state.get('phase') != 'locked':
            local_missing.append('fresh_locked_observation')
        self.mission['missing'][:0] = local_missing
        if local_missing or self.mission['missing'] and not self.mission.get('geometry_ready'):
            self.mission.update(state='blocked', geometry_ready=False, command_ready=False, command=None)

    def on_mission_observation(self, message):
        try:
            observation = json.loads(message.data)
            if not isinstance(observation, dict):
                return
            self._mission_observation = observation
            self.validate_prepared_mission()
            if (self.control.details().get('phase') == 'locked'
                    and self.mission['state'] in ('waiting', 'blocked')):
                self.prepare_mission()
        except (ValueError, TypeError):
            return

    def validate_prepared_mission(self):
        if self.mission['state'] not in ('prepared', 'preview_only'):
            return
        now = self.get_clock().now().nanoseconds*1e-9
        observation = self._mission_observation or {}
        valid = (self.mission.get('measurement_stamp', math.inf) <= now
                 <= self.mission.get('expires_at', -math.inf)
                 and self.control.details().get('phase') == 'locked'
                 and self.calibration_matches_zoom() and not self.args.photo_test
                 and observation.get('valid') is True
                 and observation.get('calibration_valid') is True
                 and observation.get('calibration_revision') == self.mission.get('calibration_revision'))
        if self.mission_context and self.mission_context.get('field_profile_revision'):
            valid = (valid and observation.get('field_profile_revision') ==
                     self.mission_context['field_profile_revision'] == self.mission.get('field_profile_revision'))
        if not valid:
            # Keep the frozen geometry for inspection, but never keep an expired
            # command ready or silently replace its target with a newer estimate.
            self.mission.update(state='expired', command_ready=False, command=None,
                                reason='관측·교정 유효기간 종료 · 경로 준비를 다시 눌러 확인')
            self.last_status_time = 0.

    def update_control(self):
        self.control.update()
        self.sync_zoom_generation()  # Revoke old coordinates even while camera frames are absent.
        if not self.args.gimbal_serial or not self.mission_context:
            return
        state = self.control.driver.snapshot()
        stamp = state.get('monotonic')
        if not state.get('ready') or stamp is None or stamp == self._published_attitude_at:
            return
        age = time.monotonic()-stamp
        if not 0 <= age <= .5:
            return
        self._published_attitude_at = stamp
        message = Vector3Stamped()
        ns = self.get_clock().now().nanoseconds - round(age*1e9)
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(ns, 10**9)
        message.vector.x, message.vector.y, message.vector.z = state['yaw'], state['pitch'], state['roll']
        self.gimbal_attitude_pub.publish(message)
        if state.get('zoom_confirmed'):
            self.gimbal_zoom_pub.publish(Float32(data=float(state['zoom'])))

    def calibration_matches_zoom(self):
        if self.calibration is None:
            return False
        if not self.args.gimbal_serial:
            return True
        state = self.control.details()
        return (state.get('zoom_confirmed', False) and state.get('zoom') is not None
                and math.isclose(state['zoom'], self.args.calibration_zoom, abs_tol=.11))

    def sync_zoom_generation(self):
        generation = self.control.details().get('zoom_generation', 0)
        if generation == self._zoom_generation:
            return False
        self._zoom_generation = generation
        self.clear_rough_preview()
        self._zoom_frame_cutoff = time.monotonic()
        if self._reset_locator is not None:
            self._reset_locator('usb_source_generation_changed')
        self._metric_frame_stamps.clear()
        self._mission_observation = None
        self.continuity.reset()
        self.clear_visual_tracking(self.get_clock().now().nanoseconds)
        self.emit_yolo_proposals([], self.get_clock().now().nanoseconds)
        self.position = CameraPosition(False, 'zoom_changed_new_measurement_required')
        self._result_frame = None
        self._detector_status.update(search_roi=None, aiming_proposals=[])
        self._latest_image = None
        self.last_seq = -1
        self._last_detection_seq = -1
        self.mission = self._empty_mission()
        self._published_attitude_at = None
        self.last_status_time = 0.
        return True

    def frame_matches_zoom(self, frame):
        if not self.args.gimbal_serial:
            return True
        state = self.control.details()
        cutoff = state.get('zoom_completed_monotonic')
        cutoff = max(cutoff if cutoff is not None else -math.inf, self._zoom_frame_cutoff)
        # A failed zoom must stop motion/metric output, not blind the operator.
        # Fresh visual detections may resume once the zoom transition has ended.
        return state.get('phase') != 'zooming' and frame.received_monotonic > cutoff

    def emit(self, target, stamp_ns, *, control=True):
        class_id = 'balloon' if self.args.target == 'red-balloon' else 'black_round_test_object'
        frame_id = getattr(self,'frame_id',CAMERA_OPTICAL_FRAME)
        msg = detection_message(target,stamp_ns,class_id,frame_id=frame_id)
        measured = None if target is not None and target.source == 'tracked' else target
        self.detections.publish(detection_message(measured,stamp_ns,class_id,measured=True,frame_id=frame_id))
        self.tracking_targets.publish(msg)
        if control:
            self.control.submit(msg)
        return msg.header

    def emit_yolo_proposals(self, proposals, stamp_ns):
        self.last_yolo_proposals = list(proposals)
        self.yolo_proposals_pub.publish(yolo_proposal_message(
            self.last_yolo_proposals, stamp_ns, self.frame_id))

    def emit_visual_target(self, target, stamp_ns, *, range_allowed=True):
        self.last_visual_target = target
        self.photo_range = None
        observed = self._detector_status.get('visual_observed_bbox')
        if (range_allowed and self.args.photo_test and target is not None and target.source == 'detected'
                and observed is not None and self._detector_status.get('visual_observation_age_sec') == 0.
                and (not self.args.gimbal_serial or self.control.details().get('zoom_confirmed'))):
            zoom = self.control.details().get('zoom') if self.args.gimbal_serial else 1.
            hfov = math.degrees(2*math.atan(math.tan(math.radians(self.args.photo_test_hfov_deg)/2)/zoom))
            # Display smoothing/GMC must not change even a photo's assumed-size range.
            self.photo_range = estimate_photo_range(observed, (self.args.width,self.args.height),
                self.args.balloon_diameter_m,hfov)
            if self.photo_range is not None:
                self.photo_range.update(stamp=stamp_ns*1e-9,frame_id=self.frame_id)
        self.visual_targets_pub.publish(visual_target_message(target, stamp_ns, self.frame_id))

    def clear_rough_preview(self):
        self.rough_preview = None
        self._rough_observation = None
        self._rough_computed_at = -math.inf
        self._rough_plan_attempted_at = -math.inf
        self._rough_observed_at = None
        self._rough_lock_computed = False
        self._rough_pending = None
        self._rough_frame_at = -math.inf

    def update_rough_preview(self, frame, visual):
        """Queue one fresh projection; never update the mission or locator."""
        if not self.args.rough_path_preview or frame.received_monotonic <= self._diameter_frame_cutoff:
            return
        if frame.received_monotonic <= self._rough_frame_at:
            return  # The same camera exposure is not a new coordinate observation.
        now = time.monotonic()
        control = self.control.details()
        if self.rough_preview and self.rough_preview.get('frozen') and not control.get('lock_requested'):
            self.clear_rough_preview()
        state = self.control.driver.snapshot() if self.args.gimbal_serial else {}
        pose_stamp = state.get('monotonic')
        self._rough_pending = None
        self._rough_observed_at = None
        values = (pose_stamp, frame.received_monotonic, state.get('zoom'), control.get('zoom'),
                  state.get('yaw'), state.get('pitch'), state.get('roll'))
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in values)
                or not state.get('ready') or not state.get('zoom_confirmed')
                or not control.get('zoom_confirmed')
                or not 1. <= state['zoom'] <= 6.
                or not math.isclose(state['zoom'], control['zoom'], abs_tol=.01)
                or control.get('phase') not in ('centering', 'tracking', 'reacquiring', 'locked')
                or not 0 <= now-pose_stamp <= .5
                or not 0 <= now-frame.received_monotonic <= .5
                or abs(pose_stamp-frame.received_monotonic) > .25
                or visual is None or visual.source != 'detected' or visual.age_sec != 0.
                or self._detector_status.get('tracking_ambiguous')
                or self._detector_status.get('visual_observation_age_sec') != 0.
                or self._detector_status.get('visual_observed_bbox') is None):
            self._rough_observation = None
            return
        from .rough_path import estimate_rough_target
        reference = self.args.loaded_rough_zoom_reference
        reference_zoom, focal = None, None
        requested = control.get('zoom_requested')
        if reference and type(requested) in (int, float) and math.isfinite(requested):
            from .siyi_serial_gimbal import ZOOM_READBACK_TOLERANCE
            state_requested = state.get('zoom_requested')
            if (type(state_requested) in (int, float)
                    and math.isclose(requested, state_requested, rel_tol=0., abs_tol=.01)
                    and abs(state['zoom']-requested) <= ZOOM_READBACK_TOLERANCE):
                reference_zoom, focal = next(((zoom, value)
                    for zoom, value in reference['focal_px_by_zoom'].items()
                    if math.isclose(zoom, requested, rel_tol=0., abs_tol=.01)), (None, None))
        result = estimate_rough_target(self._detector_status['visual_observed_bbox'],
            (self.args.width, self.args.height), self.args.balloon_diameter_m,
            self.args.rough_hfov_deg, state['zoom'], state, home_world=self.args.rough_home,
            effective_focal_px=focal)
        if result['target_world'] is None:
            self._rough_observation = None
            return
        self._rough_observed_at = frame.received_monotonic
        self._rough_frame_at = frame.received_monotonic
        result.update(stamp=frame.received_ns*1e-9, source_sequence=frame.sequence)
        result['assumptions'].update(attitude_time_basis='host_receive_near_frame',
            attitude_frame_gap_sec=abs(pose_stamp-frame.received_monotonic),
            target_update_deadband_m=5., target_check_hz=100., path_max_hz=1.,
            reference_zoom=reference_zoom)
        if focal is not None:
            result['assumptions'].update(range_reference_distance_m=reference['reference_distance_m'],
                range_reference_diameter_m=reference['reference_diameter_m'])
        self._rough_pending = (result, frame.received_monotonic, pose_stamp,
                               control.get('zoom_generation', 0))

    def process_rough_preview(self):
        """100 Hz lightweight consumer; only new accepted targets build a path."""
        if self._rough_pending is None:
            return
        estimate, frame_at, pose_at, generation = self._rough_pending
        now = time.monotonic()
        control = self.control.details()
        if (not 0 <= now-frame_at <= .5 or not 0 <= now-pose_at <= .5
                or frame_at <= max(self._diameter_frame_cutoff, self._zoom_frame_cutoff)
                or generation != control.get('zoom_generation', 0)
                or not control.get('zoom_confirmed')
                or type(control.get('zoom')) not in (int, float)
                or not math.isclose(control['zoom'], estimate['assumptions']['zoom'], abs_tol=.01)
                or control.get('phase') not in ('centering', 'tracking', 'reacquiring', 'locked')
                or estimate['assumptions']['diameter_m'] != self.args.balloon_diameter_m):
            self._rough_pending = None
            self._rough_observation = None
            return
        # Preserve the current observation separately from the held path anchor.
        # CapturedFrame.received_ns is host time.time_ns(), not sensor exposure.
        if self._rough_observation is None or self._rough_observation[1] != frame_at:
            observation = dict(frame=estimate['frame'], target_world=list(estimate['target_world']),
                range_m=estimate['range_m'], stamp=estimate['stamp'],
                source_sequence=estimate['source_sequence'], timestamp_basis='host_receive_unix',
                display_only=True)
            self._rough_observation = (observation, frame_at, pose_at, generation,
                                      estimate['assumptions']['zoom'], self.usb_session_id)
        locked = (control.get('lock_requested') and control.get('phase') == 'locked'
                  and math.isclose(control['zoom'], 5.5, abs_tol=.11))
        first_lock = locked and not self._rough_lock_computed
        accepted = self.rough_preview
        if (accepted and accepted.get('geometry_ready') and not first_lock
                and math.dist(estimate['target_world'], accepted['raw_target_world']) <= 5.):
            self._rough_pending = None
            return  # Do not move the reference on small steps: cumulative drift matters.
        if 0 <= now-self._rough_plan_attempted_at < 1. and not first_lock:
            return  # Keep only the latest still-fresh candidate until the 1 Hz limit.
        self._rough_pending = None
        self._rough_lock_computed |= bool(locked)
        self._rough_plan_attempted_at = now
        from .rough_path import build_rough_path
        result = build_rough_path(estimate, integer_target=True)
        result['frozen'] = bool(result['geometry_ready'] and locked)
        if result['geometry_ready'] or not (accepted and accepted.get('geometry_ready')):
            self.rough_preview = result
            self._rough_computed_at = now

    def rough_observation_status(self):
        if self._rough_observation is None:
            return None
        observation, frame_at, pose_at, generation, zoom, session = self._rough_observation
        now, control = time.monotonic(), self.control.details()
        if (not 0 <= now-frame_at <= .5 or not 0 <= now-pose_at <= .5
                or frame_at <= max(self._diameter_frame_cutoff, self._zoom_frame_cutoff)
                or session != self.usb_session_id or generation != control.get('zoom_generation', 0)
                or not control.get('zoom_confirmed')
                or type(control.get('zoom')) not in (int, float)
                or not math.isclose(control['zoom'], zoom, abs_tol=.01)
                or control.get('phase') not in ('centering', 'tracking', 'reacquiring', 'locked')):
            self._rough_observation = None
            return None
        # UI receipt delay must expire the older of the frame and pose, rather
        # than extending an older pose's lifetime to the newer frame's age.
        return dict(observation, target_world=list(observation['target_world']),
                    age_sec=max(now-frame_at, now-pose_at))

    def rough_preview_status(self):
        if self.rough_preview is None:
            return None
        now = time.monotonic()
        age = now-self._rough_computed_at
        observed_age = now-self._rough_observed_at if self._rough_observed_at is not None else None
        fresh = observed_age is not None and 0 <= observed_age <= .5
        return dict(self.rough_preview, age_sec=max(0., age), observation_age_sec=observed_age,
                    fresh=fresh, stale=not fresh)

    def clear_visual_tracking(self, stamp_ns, *, preserve_ambiguity=True):
        self._rough_observation = None
        self._rough_pending = None
        if self._pending_detection is not None:
            self._discard_detection = True
            self._discard_preserve_ambiguity &= preserve_ambiguity
        else:
            self.detector.reset_tracking(preserve_ambiguity=preserve_ambiguity)
        self._last_target = None
        self._detector_status.update(focus_roi=None, inference_imgsz=self.args.yolo_imgsz,
            camera_motion={'enabled': bool(self.args.gimbal_serial and self.args.yolo_temporal_tracking
                                            and self.args.detector_backend == 'yolo_opencv'),
                           'valid': False, 'reason': 'reset'})
        self.emit_visual_target(None, stamp_ns)

    def preview(self, image, header, label, *, overlays=True, update_local=True, source_frame=None,
                candidates=(), target=None):
        local_view = update_local and not self.args.no_view and self.args.viewer=='opencv'
        raw_view = overlays and self.preview_raw.get_subscription_count() > 0
        jpeg_view = overlays and self.images.get_subscription_count() > 0
        if not (local_view or raw_view or jpeg_view):
            return
        # The dashboard draws raw frames and messages itself. Allocate/annotate
        # only for actual image consumers, without modifying the capture buffer.
        image = (image.copy() if image is not None else
                 np.zeros((self.args.height,self.args.width,3),np.uint8))
        for detection in candidates:
            x,y,w,h = map(round,detection.bbox)
            cv2.rectangle(image,(x,y),(x+w,y+h),(0,190,255),2)
        if target is not None:
            x,y,w,h = map(round,target.bbox)
            cv2.rectangle(image,(x,y),(x+w,y+h),(0,255,0),3)
        # Mirror the annotated picture only; ROS images, measurements and steering
        # retain the original optical frame. Paint readable labels after flipping.
        local_image = cv2.flip(image,1) if local_view and self.args.mirror_view else image
        control_label = 'Gimbal: ' + self.control.status
        if self.control.status == 'disabled':
            control_label += ' | HDMI/USB video only; Ethernet control not configured'
        if not overlays:
            coordinate_label = 'Live image | detection runs separately; no box from another frame'
        elif self.position.valid:
            x,y,z = self.position.optical_xyz_m
            coordinate_label = (f'{self.frame_id}: X(right)={x:.2f} Y(down)={y:.2f} Z(forward)={z:.2f} m'
                                f' | range={self.position.range_m:.2f} m | host_receive')
        else:
            coordinate_label = f'Optical coordinates invalid: {self.position.reason} | host_receive'
        if overlays and getattr(self.args,'photo_test',False):
            distance = getattr(self,'photo_range',None)
            value = f"APPROX {distance['range_m']:.2f} m" if distance else 'waiting for observed box'
            coordinate_label = (f'PHOTO TEST {value} | D={self.args.balloon_diameter_m:.2f}m '
                                f'HFOV={self.args.photo_test_hfov_deg:g}deg ASSUMED')
        views = ((image,local_image) if local_image is not image and (raw_view or jpeg_view)
                 else (local_image,))
        for shown in views:
            visual = getattr(self,'last_visual_target',None) if overlays else None
            if visual is not None:
                draw_visual_box(shown,visual,mirror=shown is not image,
                                approximate_range=getattr(self,'photo_range',None))
            for proposal in (() if not overlays or visual is not None else getattr(self, 'last_yolo_proposals', ())):
                x, y, width, height = proposal.bbox
                if shown is not image:
                    x = shown.shape[1] - x - width
                x, y, width, height = map(round, (x, y, width, height))
                cv2.rectangle(shown, (x, y), (x+width, y+height), (255, 170, 0), 2)
                cv2.putText(shown, f'ballon {proposal.confidence:.2f} / NO RANGE',
                            (x, max(135, y-7)), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 170, 0), 2)
            shown_label = label + (' | MIRRORED VIEW' if shown is not image else '')
            cv2.rectangle(shown, (0, 0), (shown.shape[1], 118), (20,20,20), -1)
            cv2.putText(shown,shown_label,(14,32),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
            cv2.putText(shown,control_label,(14,67),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1)
            cv2.putText(shown,coordinate_label,(14,103),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,230,230),1)
        if local_view:
            self.latest_preview=(local_image,
                source_frame.sequence if source_frame is not None else self.last_seq,
                source_frame.received_ns if source_frame is not None else self.preview_received_ns)
        if raw_view:
            self.preview_raw.publish(bgr_to_image(image, header.stamp, header.frame_id))
        if jpeg_view:
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,95])
            if ok:
                msg = CompressedImage(header=header, format='bgr8; jpeg compressed bgr8')
                msg.data = array.array('B', encoded.tobytes())
                self.images.publish(msg)

    def report(self, video, candidates=0, target=None):
        now = time.monotonic()
        profile = getattr(self.args, 'loaded_field_profile', None)
        self.validate_prepared_mission()
        # A 500 ms heartbeat outlives the UI's 500 ms exposure limit once
        # processing time is included. Keep the original exposure age intact.
        interval = .2 if self.position.valid else .5
        lost = self._reported_metric_valid and not self.position.valid
        # Compare at clock precision so a 5 Hz source cannot lose alternate updates.
        if not self.args.photo_test and not lost and round(now - self.last_status_time, 9) < interval:
            return
        self.last_status_time = now
        self._reported_metric_valid = self.position.valid
        if (self.mission['state'] in ('prepared', 'preview_only')
                and self.control.details().get('phase') != 'locked'):
            self.mission = self._empty_mission()
            self.mission['reason'] = '관측 락 유실 · 좌표·명령 준비 취소'
        data = dict(video=video, capture=self.capture.status, device=self.args.device,
                    width=self.args.width, height=self.args.height, frames=self.frames,
                    target_mode=self.args.target, detector_backend=self.detector.backend, candidates=candidates,
                    balloon_diameter_m=self.args.balloon_diameter_m,
                    diameter_editable=profile is None and self.mission_context is None,
                    yolo_proposals=len(self.last_yolo_proposals),
                    yolo_confidence_max=max((p.confidence for p in self.last_yolo_proposals), default=None),
                    target_confirmed=target is not None and target.source == 'detected',
                    target_source=target.source if target is not None else 'none',
                    observed_diameter_px=target.observed_diameter_px if target is not None else None,
                    gimbal=self.control.status, gimbal_reason=self.control.reason,
                    gimbal_control=self.control.details(), usb_session_id=self.usb_session_id,
                    usb_command_ack=self.usb_command_ack, mission=self.mission,
                    rough_preview=self.rough_preview_status(),
                    rough_observation=self.rough_observation_status() if video == 'live' else None,
                    field_profile_revision=(self.mission_context or {}).get('field_profile_revision'),
                    field_calibration_valid=(profile is not None and
                        profile.locator_parameters.get('calibration_valid') is True),
                    locator_enabled=profile is not None,
                    timestamp_basis='host_receive', source_sequence=self.last_seq,
                    capture_session=self._capture_session,
                    source_age_sec=now-self._source_received if self._source_received is not None else None,
                    result_source_sequence=self._result_frame.sequence if self._result_frame is not None else None,
                    result_received_ns=getattr(self._result_frame, 'received_ns', None),
                    result_age_sec=now-self._result_frame.received_monotonic if self._result_frame is not None else None,
                    processing_state=self.processing_state, yolo_device=self.args.yolo_device,
                    yolo_imgsz=self.args.yolo_imgsz,
                    yolo_batch_rois=self.detector.batch_rois,
                    coordinate_valid=self.position.valid,coordinate_reason=self.position.reason,
                    coordinate_frame=self.frame_id,optical_xyz_m=self.position.optical_xyz_m,
                    integrated_camera_opt_in=self.args.allow_integrated_camera,
                    preview_mirrored=self.args.mirror_view and not self.args.no_view,
                    range_m=self.position.range_m,coordinate_basis='supplied_calibration_and_balloon_diameter')
        visual = self.last_visual_target
        data.update(visual_state=('ambiguous' if self._detector_status.get('tracking_ambiguous')
                                  and self.processing_state != 'processing_stale'
                                  else visual.source if visual is not None else 'lost'),
                    visual_age_sec=visual.age_sec if visual is not None else None,
                    **self._detector_status,
                    photo_test=self.args.photo_test,photo_range=self.photo_range,
                    photo_test_diameter_m=self.args.balloon_diameter_m if self.args.photo_test else None,
                    photo_test_hfov_deg=self.args.photo_test_hfov_deg if self.args.photo_test else None)
        self.status_pub.publish(String(data=json.dumps(data)))

    def detector_status(self):
        # Snapshot on the detector's owning thread; report never reads mutable
        # pipeline diagnostics while inference is in progress.
        status = {name: getattr(self.detector, attr, default) for name, attr, default in (
            ('search_roi', 'search_roi', None),
            ('acquisition_tile_count', 'last_acquisition_tile_count', 0),
            ('color_rejected', 'last_color_rejected', 0),
            ('color_candidate_count', 'last_color_candidate_count', 0),
            ('color_roi_count', 'last_color_roi_count', 0),
            ('inference_calls', 'last_inference_calls', 0),
            ('processing_ms', 'last_processing_ms', 0.),
            ('focus_roi', 'last_focus_roi', None),
            ('inference_imgsz', 'last_inference_imgsz', self.args.yolo_imgsz),
            ('camera_motion', 'last_camera_motion', {'enabled': False, 'valid': False, 'reason': 'disabled'}),
            ('tracking_ambiguous', 'last_tracking_ambiguous', False),
            ('visual_reacquired', 'last_reacquired', False),
            ('visual_observed_bbox', 'last_observed_bbox', None),
            ('visual_observation_age_sec', 'last_observation_age_sec', None),
            ('visual_residual_px', 'last_visual_residual_px', None))}
        status['raw_yolo_candidates'] = len(self.detector.last_proposals)
        return status

    def inference_focus(self, frame, shape):
        """Snapshot a generous native-pixel search crop, never a metric observation."""
        if self.args.detector_backend != 'yolo_opencv' or not self.args.gimbal_serial:
            return None, None
        state = self.control.details()
        zoom = state.get('zoom')
        if (not state.get('lock_requested') or not state.get('connected')
                or state.get('resume_required') or not state.get('zoom_confirmed')
                or state.get('phase') not in ('locked', 'centering', 'reacquiring')
                or not isinstance(zoom, (int, float)) or not math.isfinite(zoom)
                or not math.isclose(zoom, 5.5, abs_tol=.11)
                or self._detector_status.get('tracking_ambiguous')):
            return None, None
        height, width = shape[:2]
        center_x, center_y = width/2, height/2
        # Bootstrap on the whole *current zoomed* view so a newly enlarged
        # object cannot be cut in half before its first post-zoom observation.
        crop_w, crop_h = width, height
        # Generation changes clear _result_frame: pre-zoom pixels must never
        # choose a post-zoom crop. Brief misses may retain the last observed box.
        age = self._detector_status.get('visual_observation_age_sec')
        box = self._detector_status.get('visual_observed_bbox')
        if (self._result_frame is not None
                and 0 <= frame.received_monotonic-self._result_frame.received_monotonic <= .5
                and isinstance(age, (int, float)) and 0 <= age <= 2.
                and box is not None and len(box) == 4 and all(math.isfinite(v) for v in box)
                and box[2] > 0 and box[3] > 0):
            x, y, w, h = box
            center_x, center_y = x+w/2, y+h/2
            crop_w = max(192, math.ceil(width/2), math.ceil(3*w))
            crop_h = max(192, math.ceil(height/2), math.ceil(3*h))
        crop_w, crop_h = min(width, crop_w), min(height, crop_h)
        left = max(0, min(width-crop_w, math.floor(center_x-crop_w/2)))
        top = max(0, min(height-crop_h, math.floor(center_y-crop_h/2)))
        return (left, top, crop_w, crop_h), max(960, self.args.yolo_imgsz)

    def infer(self, image, received, focus_roi=None, inference_imgsz=None):
        visual_tracker = getattr(self.detector, 'visual_tracker', None)
        previous = ((visual_tracker.count, visual_tracker.last_stamp)
                    if visual_tracker is not None and visual_tracker.confirmed else None)
        candidates = self.detector.detect(image, self.ranges, stamp=received,
                                           focus_roi=focus_roi, inference_imgsz=inference_imgsz,
                                           measure=not self.args.photo_test,
                                           min_diameter_px=self.args.min_diameter, scale=.5)
        status = self.detector_status()
        visual = self.detector.last_visual_target
        motion = status['camera_motion']
        # Preserve only the tracker's existing association, never infer identity
        # again from nearby boxes. Reset/reacquisition starts confirmation anew.
        status['visual_control_continuity'] = bool(
            previous is not None and visual_tracker is getattr(self.detector, 'visual_tracker', None)
            and visual_tracker.confirmed and visual is not None
            and 0 < received-previous[1] <= .5
            and motion.get('enabled') and motion.get('valid')
            and not status['tracking_ambiguous'] and not status['visual_reacquired']
            and (visual.source == 'detected' and visual_tracker.count > previous[0]
                 or visual.source == 'predicted' and visual_tracker.count == previous[0]))
        # Snapshot current full YOLO observations on the owning worker. A KF
        # display prediction or a diameter measurement never becomes a command.
        status['aiming_proposals'] = [dict(bbox=tuple(proposal.bbox), confidence=float(proposal.confidence))
                                     for proposal in self.detector.last_aiming_proposals]
        return (candidates, visual,
                list(self.detector.last_proposals), status)

    def finish_detection(self):
        if self._pending_detection is None or not self._pending_detection[0].done():
            return None
        future, frame, image = self._pending_detection
        self._pending_detection = None
        result = future.result()  # Preserve failures; never silently replace a failed model.
        if self._discard_detection:
            self._discard_detection = False
            self.detector.reset_tracking(preserve_ambiguity=self._discard_preserve_ambiguity)
            self._discard_preserve_ambiguity = True
            self.processing_state = 'idle'
            return None
        self.apply_detection(frame, image, result)
        return frame.sequence

    def process(self):
        self.sync_zoom_generation()
        frame = self.capture.latest()
        now = time.monotonic()
        if frame is None or not 0 <= now-frame.received_monotonic <= .5:
            self._source_received = None
            self.control.set_video_receipt(None)
            self.preview_received_ns = None
            self.continuity.reset()
            self.freshness.reset()
            self.position = CameraPosition(False,'no_fresh_image')
            self.clear_visual_tracking(self.get_clock().now().nanoseconds)
            self.finish_detection()  # Reap only after marking an in-flight result invalid.
            self.emit_yolo_proposals([], self.get_clock().now().nanoseconds)
            header = self.emit(None, self.get_clock().now().nanoseconds)
            if now - self.last_blank >= .5:
                self.last_blank = now
                self.preview(None, header,
                             'CAMERA DISCONNECTED / waiting for the same USB device')
            self.report('waiting')
            return
        new_frame = frame.sequence != self.last_seq
        self._capture_session = getattr(frame, 'capture_session', 0)
        self._source_received = frame.received_monotonic
        if new_frame:
            self.last_seq = frame.sequence
            self.preview_received_ns = frame.received_ns
            self.frames += 1
            image = frame.image
            if self.calibration_matches_zoom() and self.frame_matches_zoom(frame):
                try:
                    if getattr(frame,'native_size',None) != (self.calibration.width,self.calibration.height):
                        raise ValueError('native_resolution_unverified_or_mismatch')
                    image = self.calibration.rectify(image)
                except (ValueError,cv2.error) as error:
                    self.control.set_video_receipt(None)
                    self.continuity.reset()
                    self.freshness.reset()
                    self.preview_received_ns = None
                    self.position = CameraPosition(False,str(error))
                    self.clear_visual_tracking(frame.received_ns)
                    self.finish_detection()
                    self.emit_yolo_proposals([], frame.received_ns)
                    header = self.emit(None,frame.received_ns)
                    self.preview(None,header,
                                 'CALIBRATED INPUT BLOCKED / source size must match calibration')
                    self.report('calibration_input_blocked')
                    self._latest_image = None
                    return
            self._latest_image = image
            self._latest_fresh = self.freshness.update(image,frame.received_monotonic,now)
            header = detection_message(None,frame.received_ns,frame_id=self.frame_id).header
            if self.calibration_matches_zoom() and self.frame_matches_zoom(frame):
                self.camera_info.publish(self.calibration.message(header.stamp,header.frame_id))
            if self.raw.get_subscription_count():
                self.raw.publish(bgr_to_image(image, header.stamp, header.frame_id))
        image = self._latest_image
        if image is None:
            return
        if not self._latest_fresh:
            self.control.set_video_receipt(None)
            self.continuity.reset()
            self.clear_visual_tracking(frame.received_ns)
            self.finish_detection()
            self.emit_yolo_proposals([], frame.received_ns)
            self.position = CameraPosition(False,'repeated_image')
            header = self.emit(None,frame.received_ns)
            if new_frame:
                self.preview(image,header,'REPEATED IMAGE / target cleared')
            self.report('repeated_image')
            return
        self.control.set_video_receipt(frame.received_monotonic)
        if not self.frame_matches_zoom(frame):
            self.clear_visual_tracking(frame.received_ns)
            self.finish_detection()
            self.position = CameraPosition(False, 'zoom_transition')
            self.report('live')
            return
        if (self._result_frame is not None and now-self._result_frame.received_monotonic > .5
                and (self.last_visual_target is not None or self._last_target is not None
                     or self.last_yolo_proposals or self.position.valid)):
            self.continuity.reset()
            self.emit_visual_target(None,frame.received_ns)
            self.emit_yolo_proposals([],frame.received_ns)
            self.emit(None,frame.received_ns)
            self._last_target = None
            self.position = CameraPosition(False,'processing_stale')
        completed = self.finish_detection()
        if self._pending_detection is None and frame.sequence != self._last_detection_seq:
            self._last_detection_seq = frame.sequence
            self.processing_state = 'running'
            # No executor queue: the capture object already holds only the latest frame.
            self._pending_detection = (self._detector_worker.submit(
                self.infer, image, frame.received_monotonic,
                *self.inference_focus(frame, image.shape)), frame, image)
            self._pending_detection[0].add_done_callback(lambda _: self._detection_ready.trigger())
            completed = self.finish_detection() or completed
        show_completed = (completed is not None and not self.args.no_view and self.args.viewer == 'opencv'
                          and self._result_frame is not None
                          and 0 <= time.monotonic()-self._result_frame.received_monotonic <= .25)
        if new_frame and completed != frame.sequence and not show_completed:
            header = detection_message(None,frame.received_ns,frame_id=self.frame_id).header
            self.preview(image,header,
                         f'LIVE {self.args.width}x{self.args.height} | detection running separately',
                         overlays=False)
            self.report('live', target=self._last_target)

    def associated_yolo_measurement(self, frame, image, candidates, visual):
        """Use one current contour belonging to the confirmed raw YOLO box.

        The detector has already checked the original silhouette inside every
        strong proposal. Requiring one proposal and one contour makes that
        relationship unambiguous; neither smoothed nor predicted box sizes are
        measurements. A second CSRT association would discard valid contours
        whenever its appearance tracker fails.
        """
        observations = self._detector_status.get('aiming_proposals', [])
        observed_box = self._detector_status.get('visual_observed_bbox')
        if (visual is None or visual.source != 'detected' or visual.age_sec != 0.
                or len(candidates) != 1 or len(observations) != 1 or observed_box is None
                or self._result_frame is not None
                and frame.received_monotonic <= self._result_frame.received_monotonic):
            return None
        proposal, contour = observations[0], candidates[0]
        box, confidence = proposal['bbox'], proposal['confidence']
        if (tuple(box) != tuple(observed_box) or not TargetContinuity._valid_box(box, image.shape)
                or not math.isfinite(confidence) or not self.args.yolo_confidence <= confidence <= 1.
                or not TargetContinuity._valid_box(contour.bbox, image.shape)):
            return None
        x, y, width, height = box
        if not x <= contour.cx <= x+width or not y <= contour.cy <= y+height:
            return None
        return TargetContinuity._detected(contour)

    def gimbal_visual_continuity(self, frame, visual, observations, aiming):
        """Same confirmed visual identity; predictions remain empty commands."""
        status = self._detector_status
        motion = status.get('camera_motion', {})
        previous = self._result_frame
        if (not self.args.yolo_temporal_tracking or visual is None
                or status.get('visual_control_continuity') is not True
                or status.get('tracking_ambiguous') or status.get('visual_reacquired')
                or not motion.get('enabled') or not motion.get('valid')
                or previous is None or frame.sequence <= previous.sequence
                or not 0 < frame.received_monotonic-previous.received_monotonic <= .5):
            return False
        if visual.source == 'predicted':
            return (not observations and not aiming.detections
                    and 0 <= visual.age_sec <= .8)
        observed_box = status.get('visual_observed_bbox')
        if (visual.source == 'detected' and visual.age_sec == 0.
                and status.get('visual_observation_age_sec') == 0.
                and observed_box is not None and not observations and not aiming.detections
                and math.isfinite(visual.confidence) and 0 < visual.confidence < self.args.yolo_confidence):
            # An associated weak observation only retains the existing intent;
            # the empty command cannot refresh confirmation, position or motion.
            return True
        return (visual.source == 'detected' and visual.age_sec == 0.
                and status.get('visual_observation_age_sec') == 0.
                and len(observations) == len(aiming.detections) == 1
                and observed_box is not None
                and tuple(observations[0]['bbox']) == tuple(observed_box))

    def apply_detection(self, frame, image, result):
        if not self.frame_matches_zoom(frame):
            self.position = CameraPosition(False, 'frame_before_zoom_confirmation')
            return
        self.control.set_video_receipt(frame.received_monotonic)
        candidates, visual, proposals, self._detector_status = result
        ambiguous = self._detector_status.get('tracking_ambiguous', False)
        if ambiguous:
            # An empty contour list alone can keep CSRT alive on the wrong identity.
            self.continuity.reset()
            target = visual = None
            candidates, proposals = [], []
        elif (not self.args.photo_test and self.args.detector_backend == 'yolo_opencv'
              and self.args.yolo_temporal_tracking):
            target = self.associated_yolo_measurement(frame, image, candidates, visual)
        elif not self.args.photo_test:
            target = self.continuity.update(image,candidates,frame.received_monotonic)
        else:
            self.continuity.reset()
            target = None
        # Processing delay must not refresh an old target into a current command.
        processing_stale = not 0 <= time.monotonic() - frame.received_monotonic <= .5
        diameter_current = frame.received_monotonic > self._diameter_frame_cutoff
        if processing_stale:
            self.continuity.reset()
            target = None
        if not processing_stale:
            self.emit_visual_target(visual,frame.received_ns, range_allowed=diameter_current)
        else:
            self.clear_visual_tracking(frame.received_ns)
        self.emit_yolo_proposals(proposals if not processing_stale else [],
                                 frame.received_ns)
        yolo_aiming = self.args.detector_backend == 'yolo_opencv'
        header = self.emit(target, frame.received_ns, control=not yolo_aiming)
        if yolo_aiming:
            aiming = Detection2DArray(header=header)
            observations = self._detector_status.get('aiming_proposals', [])
            if not processing_stale and not ambiguous and len(observations) == 1:
                proposal = observations[0]
                box = proposal['bbox']
                confidence = proposal['confidence']
                if (TargetContinuity._valid_box(box, image.shape)
                        and math.isfinite(confidence) and self.args.yolo_confidence <= confidence <= 1.):
                    x, y, width, height = map(float, box)
                    observed = Detection2D(header=header, id='yolo_observed')
                    observed.bbox.center.position.x, observed.bbox.center.position.y = x+width/2, y+height/2
                    observed.bbox.size_x, observed.bbox.size_y = width, height
                    hypothesis = ObjectHypothesisWithPose()
                    hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = 'balloon', float(confidence)
                    observed.results.append(hypothesis)
                    aiming.detections.append(observed)
            self.control.submit(aiming, continuity_ok=(not processing_stale
                and self.gimbal_visual_continuity(frame, visual, observations, aiming)))
        if self.sync_zoom_generation():
            return
        self.update_rough_preview(frame, visual if not processing_stale else None)
        self.position = estimate_camera_position(
            target.observed_detection if target is not None else None,
            self.intrinsics if self.calibration_matches_zoom() else None,self.args.balloon_diameter_m,
            source=target.source if target is not None else 'detected',target_mode=self.args.target,
            image_size=(self.args.width,self.args.height))
        if processing_stale:
            self.position = CameraPosition(False,'processing_stale')
        elif not diameter_current:
            self.position = CameraPosition(False,'diameter_changed_waiting_for_fresh_frame')
        elif ambiguous:
            self.position = CameraPosition(False,'tracking_ambiguous')
        elif self.args.photo_test:
            self.position = CameraPosition(False,'photo_test_not_metric')
        elif self.calibration is not None and not self.calibration_matches_zoom():
            self.position = CameraPosition(False,'zoom_calibration_mismatch')
        if self.position.valid:
            self._metric_frame_stamps.append(frame.received_ns*1e-9)
            position = PointStamped(header=header)
            position.point.x,position.point.y,position.point.z = self.position.optical_xyz_m
            self.position_pub.publish(position)
        camera_label = 'LAPTOP CAMERA TEST' if self.args.allow_integrated_camera else 'A8'
        label = f'LIVE {camera_label} {self.args.width}x{self.args.height} | {self.args.target}: {len(candidates)}'
        if self.detector.backend == 'yolo_opencv':
            label += f' | YOLO: {len(self.last_yolo_proposals)}'
        label += (' | TRACKING (fresh CSRT / no diameter)' if target is not None and target.source == 'tracked'
                  else ' | TARGET CONFIRMED' if target is not None else ' | waiting for target')
        if processing_stale:
            label = 'PROCESSING DELAY > 500 ms / stale target cleared'
        elif ambiguous:
            label = 'AMBIGUOUS TARGET / coordinates and commands held'
        self._last_target = target
        self._result_frame = frame
        if self.control.details().get('phase') == 'locked' and self.mission['state'] == 'waiting':
            self.prepare_mission()
        self.processing_state = ('processing_stale' if processing_stale else
                                 'tracking_ambiguous' if ambiguous else 'ready')
        # Annotate only the image which produced this result. A newer live frame
        # is rendered separately, without relabelling these boxes as current.
        self.preview(image,header,label,
                     update_local=0 <= time.monotonic()-frame.received_monotonic <= .25,
                     source_frame=frame,
                     candidates=() if self.args.photo_test or processing_stale else candidates[:8],
                     target=target)
        self.report('live',len(candidates),target)

    def close(self):
        try:
            if self.control is not None:
                self.control.close()
        finally:
            try:
                if self.capture is not None:
                    self.capture.close()
            finally:
                try:
                    worker = getattr(self, '_detector_worker', None)
                    if worker is not None:
                        worker.shutdown(wait=True, cancel_futures=True)
                finally:
                    self.destroy_node()


def arguments(argv=None):
    from .usb_capture import INPUT_FORMATS
    parser = argparse.ArgumentParser(description='실제 USB 카메라 빨간 풍선 검출·SIYI 짐벌 추적',
                                     allow_abbrev=False)
    parser.add_argument('--device',default='/dev/v4l/by-id/usb-MACROSILICON_USB_Video-video-index0')
    parser.add_argument('--allow-integrated-camera',action='store_true',
                        help='--device로 명시한 내장 카메라만 임시시험 허용(자동 대체 없음)')
    parser.add_argument('--width',type=int,default=1280)
    parser.add_argument('--height',type=int,default=720)
    parser.add_argument('--input-fps',type=int,default=30)
    parser.add_argument('--input-format',choices=INPUT_FORMATS,default='mjpeg',
                        help='장치 지원 입력 형식. GC553는 nv12, 기존 MacroSilicon/웹캠은 기본 mjpeg')
    parser.add_argument('--process-fps',type=int,default=None,
                        help='영상·탐지 처리 상한(기본 입력 FPS, 최대30); 추론 중에는 최신 프레임만 유지')
    parser.add_argument('--min-diameter',type=float,default=24.,help='실내 시험 최소 지름(px), 원거리8px 조건과 다름')
    parser.add_argument('--detector-backend',choices=('opencv','yolo_opencv'),default='opencv')
    parser.add_argument('--yolo-model-path',default='',help='선택 YOLO 검출: 학습한 로컬 .pt 경로(다운로드 없음)')
    parser.add_argument('--yolo-class-id',type=int,default=-1,help='학습 모델의 풍선 클래스 번호를 명시')
    parser.add_argument('--yolo-confidence',type=float,default=.5)
    parser.add_argument('--yolo-min-color-fraction',type=float,default=.1,
                        help='YOLO 후보 원본 박스의 최소 빨강 픽셀 비율(기본0.1, 0이면 색상 검증 해제)')
    parser.add_argument('--yolo-imgsz',type=int,default=640,help='추론 크기(32 배수); 작은 원거리 표적은 별도 검증 필요')
    parser.add_argument('--yolo-device',default='cpu',help='Ultralytics 추론 장치(cpu 또는 설치된 GPU 번호)')
    parser.add_argument('--yolo-batch-rois',action=argparse.BooleanOptionalAction,default=False,
                        help='같은 프레임·같은 크기의 독립 YOLO ROI를 함께 추론(기본 끔)')
    parser.add_argument('--yolo-temporal-tracking',action=argparse.BooleanOptionalAction,default=True,
                        help='YOLO 영상 추적·예측 ROI 재탐색(거리 측정·제어와 별도)')
    parser.add_argument('--yolo-acquisition-tiles',action=argparse.BooleanOptionalAction,default=True,
                        help='최초·소실 표적 탐색에 원본 픽셀 분할 탐지 추가(확정 후 ROI 추적)')
    parser.add_argument('--yolo-color-candidate-rois',action=argparse.BooleanOptionalAction,default=True,
                        help='원본 빨강·형상 후보 crop을 확대해 YOLO 확인; 미확인 시 전체/타일 검색')
    parser.add_argument('--confirm-frames',type=int,default=3)
    parser.add_argument('--track-grace-sec',type=float,default=.8,
                        help='실검출 누락 시 박스 유지 시간(YOLO KF/OpenCV CSRT, 0..2초, 0 비활성)')
    parser.add_argument('--target',choices=('red-balloon','black-round'),default='red-balloon',
                        help='기본 빨간 풍선 / 검은 원형 물체(케이블 릴) 시험')
    parser.add_argument('--calibration-file',help='현재 원본 해상도·렌즈 설정의 실제 ROS camera_calibration YAML')
    parser.add_argument('--balloon-diameter-m',type=float,
                        help='실측 풍선 지름(m); 보정파일과 함께 명시해야 광학좌표 추정 활성')
    parser.add_argument('--photo-test',action='store_true',
                        help='사진 시험: 참고 거리만 표시하며 metric 좌표 비활성; 별도 USB 짐벌 조준은 가능')
    parser.add_argument('--photo-test-hfov-deg',type=float,default=60.,
                        help='사진 시험 전용 수평 화각 가정(deg), 보정값이 아님; 기본60')
    parser.add_argument('--rough-path-preview', action=argparse.BooleanOptionalAction, default=False,
                        help='명목 광학·짐벌 자세로 표시용 근사 경로 계산; 좌표 송신·비행 승인과 별개')
    parser.add_argument('--rough-hfov-deg', type=float, default=81.,
                        help='근사 경로의 1배 수평 화각 가정; 실측 교정값 아님')
    parser.add_argument('--rough-zoom-reference',
                        help='표시용 단일 거리·줌별 참조 JSON; 렌즈 교정·비행 승인과 별개')
    parser.add_argument('--no-rough-zoom-reference', dest='rough_zoom_reference',
                        action='store_const', const=None, help='기본 줌 참조를 끄고 명목 화각 사용')
    parser.add_argument('--rough-home', nargs=3, type=float, default=[3., 0., -1.],
                        metavar=('X', 'Y', 'Z'), help='카메라 기준 근사 출발점 XYZ(m), FC/GPS 좌표 아님')
    parser.add_argument('--freeze-sec',type=float,default=2.)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument('--gimbal-ip',help='SIYI SDK Ethernet 제어 IP')
    transport.add_argument('--gimbal-serial',help='SIYI SDK 짐벌 전용 USB-UART by-id 경로; 텔레메트리 포트와 구분')
    parser.add_argument('--gimbal-baud',type=int,default=115200)
    parser.add_argument('--gimbal-patrol',action='store_true',
                        help='전용 USB-UART 짐벌로 아래−10°/위+15°의 ±120° 두 행 순찰→중앙 정렬→3배 줌')
    parser.add_argument('--gimbal-start-paused',action='store_true',
                        help='시작 시 짐벌 정지; UI의 순찰 버튼으로 추적 시작')
    parser.add_argument('--calibration-zoom',type=float,default=1.,
                        help='제공된 실측 보정파일의 줌 배율; 다른 배율의 좌표는 차단')
    parser.add_argument('--mission-context',
                        help='실측 world/NED 기준·기체 시작점·GPS 설정 JSON. /balloon/status의 현재 교정 관측과 결합해 초안만 준비')
    parser.add_argument('--field-profile',
                        help='공통 실측 JSON: USB 광학·UKF·수동 출발점·경로 설정을 함께 적용')
    parser.add_argument('--execution-config',
                        help='선택 Pi/FC 실행 설정 JSON; 현장 프로필과 대시보드가 필요하며 출발은 UI에서 별도 요청')
    parser.add_argument('--check', action='store_true',
                        help='현장 프로필 로드 검사만 수행; ROS·영상·짐벌·UI를 시작하지 않음')
    parser.add_argument('--max-rate',type=float,default=None,
                        help='SIYI SDK 명령 단위(도/초 아님): USB 기본23·정수6..23, Ethernet 기본15; 고배율 미세 보정은 별도 제한')
    parser.add_argument('--yaw-sign',type=float,choices=(-1.,1.),default=1.)
    parser.add_argument('--pitch-sign',type=float,choices=(-1.,1.),default=-1.)
    parser.add_argument('--viewer',choices=('dashboard','opencv','rqt'),default='dashboard',
                        help='기본 시뮬 공통 대시보드 / 선택적 OpenCV·RQT 표시')
    parser.add_argument('--status-transport', choices=('telemetry',), default='telemetry',
                        help='대시보드 FC 상태: 상시 Pi 중계기의 텔레메트리 수신')
    parser.add_argument('--mirror-view',action=argparse.BooleanOptionalAction,default=None,
                        help='표시창 좌우반전(기본 켬, RQT 제외). ROS 영상·검출·좌표·짐벌 제어는 원본 유지')
    parser.add_argument('--no-view',action='store_true',help='영상 표시 창 없이 실행')
    parser.add_argument('--seconds',type=float,default=0.,help='0이면 창을 닫거나 Ctrl+C까지 실행')
    tokens = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(tokens)
    args.loaded_field_profile = None
    args.loaded_rough_zoom_reference = None
    if args.rough_zoom_reference:
        if (not args.rough_path_preview or args.field_profile or args.mission_context
                or args.calibration_file or args.photo_test):
            parser.error('--rough-zoom-reference는 교정·임무·사진 시험과 분리된 근사 경로 전용입니다.')
        from .rough_path import load_rough_zoom_reference
        try:
            args.loaded_rough_zoom_reference = load_rough_zoom_reference(args.rough_zoom_reference,
                device=args.device, image_size=(args.width, args.height))
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
    if args.check and not args.field_profile:
        parser.error('--check에는 --field-profile이 필요합니다. 미측정 값은 자동으로 채우지 않습니다.')
    if args.field_profile:
        if args.rough_path_preview:
            parser.error('--field-profile와 --rough-path-preview는 별도 실행 모드입니다.')
        from .field_profile import PROFILE_CLI_OPTIONS, load_field_profile
        conflicts = [token.split('=', 1)[0] for token in tokens
                     if token.split('=', 1)[0] in PROFILE_CLI_OPTIONS]
        if conflicts:
            parser.error('--field-profile와 독립 교정·좌표 옵션을 함께 쓸 수 없습니다: ' + ', '.join(conflicts))
        if args.photo_test or args.allow_integrated_camera or not args.gimbal_serial or args.target != 'red-balloon':
            parser.error('--field-profile는 실제 빨간 풍선·USB 짐벌용이며 사진·내장카메라 시험과 함께 쓸 수 없습니다.')
        try:
            args.loaded_field_profile = load_field_profile(args.field_profile)
        except ValueError as error:
            parser.error(str(error))
        for name, value in args.loaded_field_profile.tracker_options.items():
            setattr(args, name, value)
    if args.execution_config:
        if args.loaded_field_profile is None or args.viewer != 'dashboard' or args.no_view:
            parser.error('--execution-config에는 --field-profile과 dashboard 표시가 필요합니다.')
        from .station_execution import load_config
        try:
            execution = load_config(args.execution_config)
            if (execution['field_profile_revision'] != args.loaded_field_profile.revision
                    or args.loaded_field_profile.locator_parameters['calibration_valid'] is not True):
                raise ValueError('실행 설정과 검증된 현장 프로필 revision이 일치해야 합니다.')
        except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
            parser.error(str(error))
    if args.process_fps is None:
        args.process_fps = min(args.input_fps, 30)
    if args.max_rate is None:
        args.max_rate = 23. if args.gimbal_serial else 15.
    if (args.gimbal_baud <= 0 or args.gimbal_serial and
            (not 6. <= args.max_rate <= 23. or not args.max_rate.is_integer())):
        parser.error('USB 짐벌 baud와 SDK 명령 크기(정수6..23)를 확인하세요.')
    if args.gimbal_patrol and not args.gimbal_serial:
        parser.error('--gimbal-patrol에는 --gimbal-serial 연결이 필요합니다.')
    if args.gimbal_start_paused and (not args.gimbal_serial or args.gimbal_patrol):
        parser.error('--gimbal-start-paused는 USB 짐벌 전용이며 --gimbal-patrol과 함께 쓸 수 없습니다.')
    if not math.isfinite(args.calibration_zoom) or not 1. <= args.calibration_zoom <= 6.:
        parser.error('--calibration-zoom은 실측 보정파일의 1..6배 배율이어야 합니다.')
    if args.detector_backend == 'yolo_opencv' and args.gimbal_ip:
        parser.error('USB yolo_opencv는 관측 전용입니다. --gimbal-ip 제어는 별도 ROS 탐지·제어 프로세스를 사용하세요.')
    if args.detector_backend == 'yolo_opencv' and args.target != 'red-balloon':
        parser.error('yolo_opencv는 빨간 풍선용이며 검은 물체 시험은 opencv를 사용합니다.')
    if args.photo_test and (args.detector_backend != 'yolo_opencv' or args.balloon_diameter_m is None):
        parser.error('--photo-test는 YOLO와 --balloon-diameter-m 입력이 필요합니다.')
    if args.rough_path_preview and (args.detector_backend != 'yolo_opencv' or not args.gimbal_serial
            or args.allow_integrated_camera or args.balloon_diameter_m is None):
        parser.error('--rough-path-preview에는 YOLO·USB 짐벌·풍선 지름이 필요합니다.')
    if (not math.isfinite(args.rough_hfov_deg) or not 0 < args.rough_hfov_deg < 180
            or not all(math.isfinite(value) and abs(value) <= 1000. for value in args.rough_home)):
        parser.error('근사 화각·출발점은 유한한 표시용 범위 안이어야 합니다.')
    if not math.isfinite(args.photo_test_hfov_deg) or not 0 < args.photo_test_hfov_deg < 180:
        parser.error('--photo-test-hfov-deg는 0보다 크고180보다 작은 유한 각도여야 합니다.')
    if not math.isfinite(args.yolo_min_color_fraction) or not 0 <= args.yolo_min_color_fraction <= 1:
        parser.error('--yolo-min-color-fraction은 0부터1 사이의 유한 비율이어야 합니다.')
    if args.mirror_view is None:
        args.mirror_view = args.viewer != 'rqt'
    if args.mirror_view and args.viewer=='rqt':
        parser.error('--mirror-view는 --viewer dashboard 또는 opencv에서만 사용합니다.')
    positive = (args.width,args.height,args.input_fps,args.process_fps,args.min_diameter,
                args.confirm_frames,args.freeze_sec,args.max_rate)
    if (any(not math.isfinite(x) or x <= 0 for x in positive) or args.max_rate>100
            or args.min_diameter>1000 or args.width>4096 or args.height>2160 or args.input_fps>60
            or args.process_fps>args.input_fps or not math.isfinite(args.seconds) or args.seconds<0
            or not math.isfinite(args.track_grace_sec) or not 0 <= args.track_grace_sec <= 2
            or args.balloon_diameter_m is not None and
               (not math.isfinite(args.balloon_diameter_m) or args.balloon_diameter_m <= 0)):
        parser.error('해상도·속도·검출 조건은 유효한 양수여야 합니다.')
    return args


def viewer_command(args):
    if args.viewer == 'dashboard':
        command = [sys.executable, '-m', 'balloon_locator.hardware_ui', '--mode', 'usb',
                   '--mirror-view' if args.mirror_view else '--no-mirror-view',
                   '--status-transport', args.status_transport]
        if getattr(args, 'execution_config', None):
            command += ['--execution-config', args.execution_config]
        return command
    return ['ros2', 'run', 'rqt_image_view', 'rqt_image_view', '/balloon/image_annotated']


def main(argv=None):
    args = arguments(argv)
    if args.check:
        profile = args.loaded_field_profile
        verified = profile.locator_parameters['calibration_valid']
        print(json.dumps(dict(profile_loaded=True,
            calibration_declared_verified=verified, hardware_tested=False, flight_ready=False,
            field_profile_revision=profile.revision, capture_size=[args.width, args.height],
            calibration_zoom=args.calibration_zoom,
            home_source=profile.mission_context['home_source'],
            home_world=profile.mission_context['home_world'],
            detail='프로필 로드 확인. 실제 교정·영상·짐벌·통신·FC 및 목표별 경로는 별도 검사 필요.'),
            ensure_ascii=False, allow_nan=False), flush=True)
        return 0 if verified else 2
    cv2.setNumThreads(2)
    with tempfile.TemporaryDirectory(prefix='usb_balloon_',dir=os.environ.get('XDG_RUNTIME_DIR')) as runtime:
        os.environ.update(ROS_LOG_DIR=runtime,XDG_CONFIG_HOME=runtime,XDG_CACHE_HOME=runtime)
        rclpy.init(args=[])
        running = True
        def stop(*_):
            nonlocal running
            running = False
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,stop)
        node = locator = viewer = local_view = executor = None
        try:
            executor = SingleThreadedExecutor()
            if args.loaded_field_profile is not None:
                from .balloon_locator_node import BalloonLocatorNode
                locator = BalloonLocatorNode(parameter_overrides=[Parameter(name, value=value)
                    for name, value in args.loaded_field_profile.locator_parameters.items()])
                executor.add_node(locator)
            node = UsbBalloonTracker(args, reset_locator=locator.reset_observations if locator is not None else None)
            executor.add_node(node)
            if not args.no_view:
                if args.viewer=='opencv':
                    local_view=LocalPreview(args.width,args.height)
                else:
                    # Hash the resolved input files in the dashboard process, outside the capture loop.
                    env = None
                    if args.viewer == 'dashboard':
                        env = dict(os.environ,
                            BALLOON_RECORD_MODEL=args.yolo_model_path if args.detector_backend == 'yolo_opencv' else '',
                            BALLOON_RECORD_CALIBRATION=args.calibration_file or '')
                    viewer = subprocess.Popen(viewer_command(args), start_new_session=True, env=env)
            print(f'실제 카메라: {args.device}\n대상: {args.target} / 짐벌: {node.control.status}\n'
                  '종료: 표시창 닫기 또는 터미널 Ctrl+C. 영상 저장 없음.',flush=True)
            started = time.monotonic()
            while running and rclpy.ok() and (not args.seconds or time.monotonic()-started<args.seconds):
                if viewer is not None and viewer.poll() is not None:
                    break
                executor.spin_once(timeout_sec=.02)
                if local_view is not None and not local_view.update(node.latest_preview):
                    break
        finally:
            # Stop steering before waiting for any GUI or capture process.
            try:
                if node is not None:
                    node.close()
            finally:
                try:
                    if local_view is not None:
                        local_view.close()
                    if viewer is not None:
                        try:
                            os.killpg(viewer.pid,signal.SIGTERM)
                            # Execution UI watches actual Pi STOP/landing status
                            # for up to 12 s; its detached FC loop outlives this UI.
                            viewer.wait(timeout=15 if getattr(args, 'execution_config', None) else 5)
                        except (ProcessLookupError,subprocess.TimeoutExpired):
                            pass
                        finally:
                            # ros2 run may exit before its Qt child does.
                            try:
                                os.killpg(viewer.pid,signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            viewer.wait(timeout=3)
                finally:
                    try:
                        try:
                            if executor is not None:
                                executor.shutdown()
                        finally:
                            if locator is not None:
                                locator.destroy_node()
                    finally:
                        if rclpy.ok():
                            rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
