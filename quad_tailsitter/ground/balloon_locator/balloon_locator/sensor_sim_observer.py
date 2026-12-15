"""Read-only evaluation/UI. Gazebo truth never feeds perception or steering."""
import json
import math
import time
from collections import Counter, deque

import cv2
import numpy as np
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from .camera_coordinates import estimate_camera_position
from .balloon_detector import Detection
from .geometry import calibrated_intrinsics
from .gazebo_bridge import AIMING_MAX_AGE_SEC, observed_aiming_box
from .ros_utils import image_to_bgr


MAX_PENDING_EVALUATIONS = 200


def position_error(ned, truth_world):
    """Station NED uses world ENU with a common origin, not camera-relative XYZ."""
    ned=np.asarray(ned,float);truth=np.asarray(truth_world,float)
    if ned.shape!=(3,) or truth.shape!=(3,) or not np.isfinite([ned,truth]).all():
        raise ValueError('invalid_evaluation_position')
    return float(np.linalg.norm(ned[[1,0,2]]*np.array([1.,1.,-1.])-truth))


def truth_at(history, stamp):
    """Interpolate evaluation truth at exposure time; never extrapolate a gap."""
    if type(stamp) not in (int, float) or not math.isfinite(stamp):return None
    for index in range(len(history)-1, -1, -1):
        before, position = history[index]
        if abs(stamp-before)<1e-8:return list(position)
        if before<stamp:
            if index+1==len(history):return None
            after, following = history[index+1]
            if not 0<after-before<=.11:return None
            weight=(stamp-before)/(after-before)
            return (np.asarray(position)*(1-weight)+np.asarray(following)*weight).tolist()
    return None


class SensorObserver(Node):
    def __init__(self, scenario, *, view=False, max_error_m=1.):
        super().__init__('balloon_sim_evaluator',use_global_arguments=False,
            parameter_overrides=[Parameter('use_sim_time',value=True)])
        self.scenario=scenario;self.view=view;self.max_error_m=max_error_m
        self.frames=deque(maxlen=4);self.info=deque(maxlen=8)
        self.image_headers=deque(maxlen=12);self.aiming_stamps=set()
        self.aiming_messages=0;self.aiming_observed_frames=0
        self.images=0;self.detection_messages=0;self.detected_frames=0
        self.first_aiming_stamp=self.first_metric_stamp=self.first_valid_stamp=None
        self.image_first=self.image_last=None;self.truth=None;self.truth_updates=0
        self.truth_history=deque(maxlen=200);self.pending_evaluations={}
        self.unmatched_truth={};self.observed_valid_stamps=set()
        self.clock_reset_seen=False
        self.sway_offsets=[];self.motion_envelope_error=0.;self.center_error=None
        self.image_received=0.
        self.last_detection=None;self.status={};self.status_received=0.
        self.reasons=Counter();self.errors=[];self.sigmas=[];self.valid_stamps=set()
        self.worst_valid_sample=None
        self.candidate_errors=[];self.candidate_stamps=set()
        self.acquisition_started=False;self.centered_stamps=set();self.after_start_stamps=set()
        self.lock_start=self.lock_last=None;self.longest_lock_seconds=0.
        self.camera_position=None;self.camera_geometry_samples=0
        self.diameters=[];self.quit=False
        self.window='SIMULATION - Balloon detection and coordinates'
        self.create_subscription(Image,'/jol/camera/image_raw',self.on_image,qos_profile_sensor_data)
        self.create_subscription(CameraInfo,'/jol/camera/camera_info',self.on_info,qos_profile_sensor_data)
        self.create_subscription(Detection2DArray,'/balloon/detections',self.on_detection,10)
        self.create_subscription(Detection2DArray,'/balloon/aiming_target',self.on_aiming,10)
        self.create_subscription(String,'/balloon/status',self.on_status,10)
        self.create_subscription(String,'/jol/static_target/status',self.on_acquisition,10)
        self.create_subscription(String,'/jol/ground_truth',self.on_truth,10)
        if view:
            cv2.namedWindow(self.window,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window,1280,800)
            self.create_timer(.2,self.render)

    @staticmethod
    def stamp(header):return header.stamp.sec+header.stamp.nanosec*1e-9

    def on_image(self,msg):
        self.images+=1
        self.image_received=time.monotonic()
        stamp=self.stamp(msg.header)
        if self.image_first is None:self.image_first=stamp
        self.image_last=stamp
        self.image_headers.append((msg.header,msg.width,msg.height))
        if self.view:self.frames.append(msg)

    def on_info(self,msg):self.info.append(msg)

    def on_aiming(self,msg):
        stamp=self.stamp(msg.header);now=self.get_clock().now().nanoseconds*1e-9
        key=(msg.header.stamp.sec,msg.header.stamp.nanosec,msg.header.frame_id)
        if (not msg.header.frame_id or not 0<stamp<=now+.1 or now-stamp>AIMING_MAX_AGE_SEC
                or key in self.aiming_stamps):return
        image=next((item for item in reversed(self.image_headers) if item[0]==msg.header),None)
        if image is None:return
        _,width,height=image
        if not any(info.header==msg.header and (info.width,info.height)==(width,height)
                   for info in self.info):return
        self.aiming_stamps.add(key);self.aiming_messages+=1
        if observed_aiming_box(msg,width,height) is not None:
            self.aiming_observed_frames+=1
            if self.first_aiming_stamp is None:self.first_aiming_stamp=stamp

    def on_acquisition(self,msg):
        try:
            self.acquisition_started=json.loads(msg.data).get('acquisition',{}).get('started') is True
        except (ValueError,TypeError,AttributeError):self.acquisition_started=False

    def on_truth(self,msg):
        try:
            packet=json.loads(msg.data)
            if not isinstance(packet,dict) or packet.get('evaluation_only') is not True:return
            p=packet['objects'][0]['position']
            if np.asarray(p).shape!=(3,) or not np.isfinite(p).all():return
            stamp=packet.get('stamp')
            sway=self.scenario.get('sway',{})
            moving=sway.get('amplitude_m',0)>0
            if moving:
                if type(stamp) not in (int,float) or not math.isfinite(stamp) or stamp<0:return
                center=np.asarray(packet['target_center_world'],float)
                if center.shape!=(3,) or not np.isfinite(center).all():return
            self.truth=p;self.truth_updates+=1
            if type(stamp) in (int,float) and math.isfinite(stamp):
                if self.truth_history and stamp<self.truth_history[-1][0]:
                    self.clock_reset_seen=True
                    self.lock_start=self.lock_last=None
                    self.truth_history.clear()
                    self.unmatched_truth.update((stamp,'clock_reset') for stamp in self.pending_evaluations)
                    self.pending_evaluations.clear()
                if not self.truth_history or stamp>self.truth_history[-1][0]:
                    self.truth_history.append((stamp,p))
            if moving:
                delta=np.asarray(p)-self.scenario['target_world']
                axis=np.asarray(sway['axis_world'])
                offset=float(delta@axis)
                self.sway_offsets.append(offset)
                self.motion_envelope_error=max(self.motion_envelope_error,
                    float(np.linalg.norm(delta-offset*axis)),abs(offset)-sway['amplitude_m'])
                error=float(np.linalg.norm(center-self.scenario['target_world']))
                self.center_error=max(self.center_error or 0.,error)
            pending=list(self.pending_evaluations.values());self.pending_evaluations.clear()
            for status in pending:self.evaluate_status(status)
        except (ValueError,KeyError,IndexError,TypeError):return

    def on_detection(self,msg):
        self.detection_messages+=1;self.last_detection=msg;self.camera_position=None
        if not msg.detections:return
        self.detected_frames+=1
        if self.first_metric_stamp is None:self.first_metric_stamp=self.stamp(msg.header)
        b=msg.detections[0].bbox
        diameter=(b.size_x+b.size_y)/2.
        self.diameters.append(diameter)
        info=next((i for i in reversed(self.info) if i.header.frame_id==msg.header.frame_id
                   and abs(self.stamp(i.header)-self.stamp(msg.header))<1e-6),None)
        if info is None:return
        try:
            k=calibrated_intrinsics(dict(k=info.k,d=info.d,width=info.width,height=info.height,
                distortion_model=info.distortion_model,binning_x=info.binning_x,
                binning_y=info.binning_y,roi_offset=(info.roi.x_offset,info.roi.y_offset)))
            det=Detection(b.center.position.x,b.center.position.y,diameter,1.,1.,
                (b.center.position.x-diameter/2,b.center.position.y-diameter/2,diameter,diameter))
            self.camera_position=estimate_camera_position(det,k,.30,image_size=(info.width,info.height))
            if self.camera_position.valid:self.camera_geometry_samples+=1
        except ValueError:return

    def on_status(self,msg):
        try:
            status=json.loads(msg.data)
            if not isinstance(status,dict):return
            stamp=status.get('measurement_stamp')
            if stamp is not None and (type(stamp) not in (int,float)
                    or not math.isfinite(stamp) or stamp<0):return
            if status.get('valid') is True:
                sigma=status.get('sigma_m')
                if type(sigma) not in (int,float) or not math.isfinite(sigma) or sigma<0:return
            self.status=status;self.status_received=time.monotonic()
            self.reasons[str(status.get('reason'))]+=1
            stamp=status.get('measurement_stamp')
            centered=(status.get('valid') is True and status.get('camera_centered') is True
                      and self.acquisition_started and stamp is not None)
            if centered:
                if self.lock_last is None or not 0<=stamp-self.lock_last<=.5:self.lock_start=stamp
                self.lock_last=stamp
                self.longest_lock_seconds=max(self.longest_lock_seconds,stamp-self.lock_start)
            else:self.lock_start=self.lock_last=None
            self.evaluate_status(status)
        except (ValueError,KeyError,TypeError):return

    def evaluate_status(self,status):
        """Score observations against time-aligned truth, separate from tracking."""
        try:
            stamp=status.get('measurement_stamp')
            if stamp is None:return
            if type(stamp) not in (int,float) or not math.isfinite(stamp) or stamp<0:return
            valid=status.get('valid') is True
            if valid:self.observed_valid_stamps.add(stamp)
            if status.get('ned') is None:return
            # A republished observation must not become a new loss after its
            # truth history expires. An invalid -> valid upgrade still needs scoring.
            if stamp in self.valid_stamps or not valid and stamp in self.candidate_stamps:return
            truth=self.truth
            if self.scenario.get('sway',{}).get('amplitude_m',0)>0:
                truth=truth_at(self.truth_history,stamp)
            if truth is None:
                if self.truth_history and stamp<self.truth_history[-1][0]:
                    self.unmatched_truth[stamp]=('history_expired' if stamp<self.truth_history[0][0]
                                                 else 'truth_gap')
                elif stamp not in self.unmatched_truth:
                    if stamp not in self.pending_evaluations and len(self.pending_evaluations)>=MAX_PENDING_EVALUATIONS:
                        expired=next(iter(self.pending_evaluations))
                        self.pending_evaluations.pop(expired)
                        self.unmatched_truth[expired]='pending_overflow'
                    if stamp not in self.pending_evaluations or valid:
                        self.pending_evaluations[stamp]=dict(status)
                return
            error=position_error(status['ned'],truth)
            self.pending_evaluations.pop(stamp,None)
            self.unmatched_truth.pop(stamp,None)
            if stamp not in self.candidate_stamps:
                self.candidate_stamps.add(stamp);self.candidate_errors.append(error)
            if status.get('valid') is True and stamp not in self.valid_stamps:
                self.valid_stamps.add(stamp);self.errors.append(error)
                if self.first_valid_stamp is None:self.first_valid_stamp=stamp
                self.sigmas.append(float(status['sigma_m']))
                if self.worst_valid_sample is None or error>self.worst_valid_sample['error_m']:
                    # A bounded diagnostic makes failures actionable without
                    # recording frames or feeding truth back into estimation.
                    self.worst_valid_sample=dict(error_m=error,measurement_stamp=stamp,
                        estimated_ned=list(status['ned']),truth_world=list(truth),
                        raw_ned=status.get('raw_ned'),sigma_m=status['sigma_m'],
                        samples=status.get('n'),alignment_error_deg=status.get('alignment_error_deg'),
                        camera_centered=status.get('camera_centered'),
                        diameter_px=status.get('observed_diameter_px'))
            if status.get('valid') is True and self.acquisition_started:
                self.after_start_stamps.add(stamp)
                if status.get('camera_centered') is True:self.centered_stamps.add(stamp)
        except (ValueError,KeyError,TypeError):return

    def result(self):
        duration=(self.image_last-self.image_first) if self.image_first is not None else 0.
        placement_error=(float(np.linalg.norm(np.asarray(self.truth)-self.scenario['target_world']))
                         if self.truth is not None else None)
        moving=self.scenario.get('sway',{}).get('amplitude_m',0)>0
        if moving:placement_error=self.center_error
        envelope_passed=not moving or bool(self.sway_offsets and self.motion_envelope_error<1e-4)
        unmatched_valid=self.observed_valid_stamps-self.valid_stamps
        truth_alignment_passed=not unmatched_valid
        coordinate_passed=bool(len(self.errors)>=5 and max(self.errors)<=self.max_error_m
                    and placement_error is not None and placement_error<1e-4 and envelope_passed
                    and truth_alignment_passed)
        now=time.monotonic()
        tracking_fresh=(now-self.status_received<=1.5 and now-self.image_received<=1.5
                        and self.status.get('valid') is True and self.lock_last is not None
                        and self.image_last is not None and 0<=self.image_last-self.lock_last<=1.5)
        tracking_passed=bool(self.longest_lock_seconds>=10. and tracking_fresh)
        passed=coordinate_passed and tracking_passed and not self.clock_reset_seen
        return dict(seed=self.scenario['seed'],camera_profile=self.scenario['camera_profile'],
            target_world_m=self.truth,spawn=self.scenario,spawn_error_m=placement_error,
            motion_envelope_passed=envelope_passed,
            motion_envelope_error_m=self.motion_envelope_error,
            observed_sway_min_m=min(self.sway_offsets) if self.sway_offsets else None,
            observed_sway_max_m=max(self.sway_offsets) if self.sway_offsets else None,
            truth_unmatched_samples=len(self.unmatched_truth.keys() | self.pending_evaluations.keys()),
            truth_pending_samples=len(self.pending_evaluations),
            truth_unmatched_reasons=dict(Counter(self.unmatched_truth.values())),
            observed_valid_coordinate_samples=len(self.observed_valid_stamps),
            truth_unmatched_valid_samples=len(unmatched_valid),
            truth_unmatched_valid_stamps=sorted(unmatched_valid)[:5],
            truth_alignment_passed=truth_alignment_passed,
            truth_alignment='exposure_time_interpolation' if moving else 'static_position',
            clock_reset_seen=self.clock_reset_seen,
            frames=self.images,image_rate_per_sim_second=(self.images-1)/duration if duration>0 else None,
            detection_messages=self.detection_messages,detected_frames=self.detected_frames,
            aiming_messages=self.aiming_messages,aiming_observed_frames=self.aiming_observed_frames,
            first_aiming_stamp=self.first_aiming_stamp,first_metric_stamp=self.first_metric_stamp,
            first_valid_stamp=self.first_valid_stamp,
            camera_geometry_samples=self.camera_geometry_samples,
            observed_diameter_px_median=float(np.median(self.diameters)) if self.diameters else None,
            valid_coordinate_samples=len(self.errors),
            valid_after_acquisition_samples=len(self.after_start_stamps),
            centered_valid_samples=len(self.centered_stamps),coordinate_passed=coordinate_passed,
            longest_centered_lock_seconds=self.longest_lock_seconds,tracking_passed=tracking_passed,
            position_error_m_median=float(np.median(self.errors)) if self.errors else None,
            position_error_m_max=max(self.errors) if self.errors else None,
            worst_valid_sample=self.worst_valid_sample,
            position_rmse_m=float(np.sqrt(np.mean(np.square(self.errors)))) if self.errors else None,
            sigma_m_median=float(np.median(self.sigmas)) if self.sigmas else None,
            rejected_candidate_samples=len(self.candidate_errors)-len(self.errors),
            candidate_error_m_median=float(np.median(self.candidate_errors)) if self.candidate_errors else None,
            locator_reasons=dict(self.reasons),last_locator_reason=self.status.get('reason'),
            pass_criterion=f'all valid exposures truth-matched, >=5 valid coordinates, >=10s continuous centered lock after acquisition and fresh at end, max 3D error <= {self.max_error_m:g}m, spawn center and motion envelope error <0.1mm',
            passed=passed,ground_truth_used_by_estimator=False,hardware_validated=False)

    def render(self):
        if not self.frames:return
        source=self.frames[-1];det=self.last_detection
        if det is not None:
            match=next((x for x in reversed(self.frames) if x.header==det.header),None)
            if match is not None:source=match
            else:det=None
        shown=image_to_bgr(source).copy()
        if det is not None:
            for d in det.detections:
                b=d.bbox;x=round(b.center.position.x-b.size_x/2);y=round(b.center.position.y-b.size_y/2)
                cv2.rectangle(shown,(x,y),(round(x+b.size_x),round(y+b.size_y)),(0,255,0),2)
        shown=cv2.resize(shown,(1280,round(1280*shown.shape[0]/shown.shape[1])))
        panel=np.zeros((172,1280,3),np.uint8)
        status=self.status
        fresh=time.monotonic()-self.status_received<2.
        valid=status.get('valid') is True and fresh
        lines=[f"SIMULATION ONLY | {self.scenario['camera_profile']} | seed {self.scenario['seed']} | RED balloon 0.30m",
            f"Spawn: within {self.scenario['maximum_radius_m']:g}m disk, height {self.scenario['height_m']:.2f}m | pixels detected: {len(det.detections) if det else 0}",
            f"Position: {status.get('reason','waiting') if fresh else 'waiting / stale'}" if not valid else
                'Estimated N,E,D [m]: '+', '.join(f'{v:.2f}' for v in status['ned'])+f" | sigma {status['sigma_m']:.2f}m",
            ('Approx. N,E,D [m] (NOT ACCEPTED): '+', '.join(f'{v:.2f}' for v in status['ned'])+
             f" | sigma {status['sigma_m']:.2f}m") if not valid and fresh and status.get('ned') is not None
                else 'Optical XYZ: '+(', '.join(f'{v:.2f}' for v in self.camera_position.optical_xyz_m)+' m'
                    if self.camera_position is not None and self.camera_position.valid else 'waiting for measured contour'),
            'Truth is evaluation only | '+(f'Latest valid 3D error: {self.errors[-1]:.3f}m' if self.errors else 'No accepted world coordinate yet')+' | Q: quit']
        for i,line in enumerate(lines):cv2.putText(panel,line,(12,27+32*i),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,230,230),1)
        cv2.imshow(self.window,np.vstack((panel,shown)))
        if cv2.waitKey(1)&0xff in (ord('q'),27):self.quit=True
        # OpenCV 4.5.4 GTK lacks a portable window-visibility query; use Q/ESC.

    def destroy_node(self):
        if self.view:
            try:cv2.destroyWindow(self.window)
            except cv2.error:pass
        return super().destroy_node()
