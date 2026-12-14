#!/usr/bin/env python3
"""Static balloon observations with exposure-time pose and honest source freshness.

Hardware uses the configured gimbal bearing. TF mode uses calibrated, rectified
CameraInfo and world<-optical at exposure time; its station NED is [world_y,
world_x,-world_z], origin world(0,0,0), north world+Y. No truth input exists.
"""
import bisect
import hashlib
import json
import math
import time
from collections import deque
from functools import lru_cache

import numpy as np
from geometry_msgs.msg import PointStamped, PoseWithCovarianceStamped, Vector3Stamped
from rcl_interfaces.msg import SetParametersResult
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import Float32, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener, StaticTransformBroadcaster
from vision_msgs.msg import Detection2DArray

from .ros_utils import spin_node
from .geometry import (calibrated_intrinsics, focal_px, gimbal_to_azel,
                       ned_from_cam, sphere_optical_position,
                       _sphere_measurement_covariance)
from .static_estimator import StaticTargetEstimator

CALIBRATION_PARAMETERS = ('image_width','image_height','balloon_diameter_m','diameter_rel_sigma',
    'focal_rel_sigma','diameter_bias_sigma_px','angle_sigma_deg','extrinsic_translation_std_m',
    'hfov_deg_at_1x','base_heading_deg','yaw_sign','yaw_zero_deg','pitch_sign','pitch_zero_deg',
    'roll_sign','roll_zero_deg','gimbal_rotation_order','offset_ned','camera_time_std_s','pixel_sigma_px')
STARTUP_PARAMETERS = ('pose_source','frame_id','fixed_frame','position_topic','camera_info_topic',
    'forget','min_gate_samples','camera_mount_parent','camera_mount_child','camera_mount_xyz','camera_mount_rpy',
    'field_profile_revision')


# ── 파라미터 기본값 ─────────────────────────────────────────────────────
# 여기 값을 고치면 노드 기본값이 바뀐다. launch/YAML(config/balloon_locator.yaml)에 같은 이름이 있으면 그 값이 우선한다.
PARAMS = {
    'image_width': 1920.0,
    'image_height': 1080.0,
    'hfov_deg_at_1x': 81.0,
    'balloon_diameter_m': .30,
    'base_heading_deg': 0.0,
    'yaw_sign': 1.0,
    'yaw_zero_deg': 0.0,
    'pitch_sign': 1.0,
    'pitch_zero_deg': 0.0,
    'roll_sign': 1.0,
    'roll_zero_deg': 0.0,
    'gimbal_rotation_order': 'zxy',
    'offset_ned': [0.,0.,0.],
    'pixel_sigma_px': 1.0,
    'diameter_rel_sigma': .05,
    'focal_rel_sigma': .01,
    'diameter_bias_sigma_px': .25,
    'angle_sigma_deg': .2,
    'extrinsic_translation_std_m': .02,
    'camera_time_std_s': .001,
    'max_range_m': 300.0,
    'min_diameter_px': 8.0,
    'max_attitude_gap_sec': .3,
    'forget': 1.0,
    'min_gate_samples': 5,
    'position_topic': '/balloon/position_ned',
    'frame_id': 'local_ned',
    'pose_source': 'gimbal',
    'fixed_frame': 'world',
    'camera_info_topic': '/camera/camera_info',
    'max_measurement_age_sec': .8,
    'min_samples': 3,
    'max_sigma_m': .5,
    'center_tolerance_deg': 1.0,
    'calibration_valid': False,
    'require_camera_info': True,
    'field_profile_revision': '',
}

# pose_source='tf'일 때만 선언되는 카메라 장착 TF 파라미터
CAMERA_MOUNT_PARAMS = {
    'camera_mount_parent': '',
    'camera_mount_child': '',
    'camera_mount_xyz': [0., 0., 0.],
    'camera_mount_rpy': [0., 0., 0.],
}


class BalloonLocatorNode(Node):
    def __init__(self, *, parameter_overrides=None):
        # Composed field mode owns its parameters; independent ROS CLI overrides
        # must not silently split tracker optics from the locator survey.
        super().__init__('balloon_locator_node', parameter_overrides=parameter_overrides,
                         use_global_arguments=parameter_overrides is None)
        for name,value in PARAMS.items():self.declare_parameter(name,value)
        self.pose_source=self.value('pose_source')
        self._validate_configuration()
        self.est=StaticTargetEstimator(forget=self.value('forget'),min_gate_samples=int(self.value('min_gate_samples')))
        self.att=deque(maxlen=200);self.zoom=1.;self.info=None
        self.info_stamps=deque(maxlen=128)
        self.info_static=False;self.info_start_ns=0;self.info_latest_ns=0
        self.pending=None;self.measurement=None;self.last_seen_stamp=None;self.last_clock=None
        self.last_published_stamp=None;self.revision=None;self.reason='waiting_for_detection'
        self.calibration_change_stamp=None
        self.skipped=dict(no_att=0,range=0,small=0,stale=0,invalid=0,tf=0,pending_busy=0)
        self.tf_wait=dict(exposures=0,recovered=0,expired=0)
        self.pending_waited_for_tf=False
        self.pub_pt=self.create_publisher(PointStamped,self.value('position_topic'),10)
        self.pub_est=self.create_publisher(PoseWithCovarianceStamped,'/balloon/estimate',10)
        self.pub_vel=self.create_publisher(Vector3Stamped,'/balloon/estimated_velocity',10)
        self.pub_status=self.create_publisher(String,'/balloon/status',10)
        self.create_subscription(Detection2DArray,'/balloon/detections',self._on_det,10)
        self.create_subscription(Vector3Stamped,'/gimbal/attitude',self._on_att,50)
        self.create_subscription(Float32,'/gimbal/zoom',self._on_zoom,10)
        self.create_subscription(CameraInfo,self.value('camera_info_topic'),self._on_info,qos_profile_sensor_data)
        self.create_service(Trigger,'/balloon/reset',self._on_reset)
        self.tf=Buffer(cache_time=Duration(seconds=10.)) if self.pose_source=='tf' else None
        self.listener=TransformListener(self.tf,self) if self.tf else None
        self._inject_camera_mount_tf()
        self.add_on_set_parameters_callback(self._on_parameters)
        self.create_timer(.02,self._process_pending)
        self.create_timer(.1,self._publish)

    def _inject_camera_mount_tf(self):
        if not self.tf:return
        for name,value in CAMERA_MOUNT_PARAMS.items():self.declare_parameter(name,value)
        parent=self.get_parameter('camera_mount_parent').value
        child=self.get_parameter('camera_mount_child').value
        if not parent or not child:return
        xyz=self.get_parameter('camera_mount_xyz').value
        rpy=self.get_parameter('camera_mount_rpy').value
        from geometry_msgs.msg import TransformStamped
        import math as _m
        cr,sr=_m.cos(rpy[0]/2),_m.sin(rpy[0]/2)
        cp,sp=_m.cos(rpy[1]/2),_m.sin(rpy[1]/2)
        cy,sy=_m.cos(rpy[2]/2),_m.sin(rpy[2]/2)
        qw=cr*cp*cy+sr*sp*sy;qx=sr*cp*cy-cr*sp*sy
        qy=cr*sp*cy+sr*cp*sy;qz=cr*cp*sy-sr*sp*cy
        t=TransformStamped()
        t.header.frame_id=parent;t.child_frame_id=child
        t.transform.translation.x=float(xyz[0])
        t.transform.translation.y=float(xyz[1])
        t.transform.translation.z=float(xyz[2])
        t.transform.rotation.x=qx;t.transform.rotation.y=qy
        t.transform.rotation.z=qz;t.transform.rotation.w=qw
        self.tf.set_transform_static(t,'balloon_locator_mount')
        self._static_br=StaticTransformBroadcaster(self)
        self._static_br.sendTransform(t)
        self.get_logger().info(f'Injected camera mount TF: {parent} -> {child}')

    def value(self,name):return self.get_parameter(name).value

    def _validate_configuration(self,overrides=None):
        overrides=overrides or {}
        value=lambda name:overrides[name] if name in overrides else self.value(name)
        positive=('image_width','image_height','balloon_diameter_m','pixel_sigma_px',
                  'max_range_m','min_diameter_px','max_measurement_age_sec','max_sigma_m',
                  'max_attitude_gap_sec')
        nonnegative=('diameter_rel_sigma','focal_rel_sigma','diameter_bias_sigma_px',
                     'angle_sigma_deg','extrinsic_translation_std_m','camera_time_std_s','center_tolerance_deg')
        angles=('base_heading_deg','yaw_zero_deg','pitch_zero_deg','roll_zero_deg')
        offset=value('offset_ned')
        if (any(not math.isfinite(value(n)) or value(n)<=0 for n in positive)
                or any(not math.isfinite(value(n)) or value(n)<0 for n in nonnegative)
                or any(not math.isfinite(value(n)) for n in angles)
                or not 0<value('hfov_deg_at_1x')<180
                or not 0<value('forget')<=1
                or value('min_samples')<1 or value('min_gate_samples')<0
                or value('pose_source') not in ('gimbal','tf')
                or value('gimbal_rotation_order') not in ('zxy','zyx')
                or any(value(n) not in (-1.,1.) for n in ('yaw_sign','pitch_sign','roll_sign'))
                or len(offset)!=3 or not all(math.isfinite(v) for v in offset)):
            raise ValueError('invalid_locator_configuration')

    def _on_parameters(self,parameters):
        changed={p.name:p.value for p in parameters if p.value!=self.value(p.name)}
        if changed and self.value('field_profile_revision'):
            return SetParametersResult(successful=False,reason='field_profile_requires_restart')
        if any(name in STARTUP_PARAMETERS for name in changed):
            return SetParametersResult(successful=False,reason='locator_configuration_requires_restart')
        try:self._validate_configuration(changed)
        except (ValueError,TypeError,OverflowError) as error:
            return SetParametersResult(successful=False,reason=str(error))
        if any(name in (*CALIBRATION_PARAMETERS,'calibration_valid','require_camera_info') for name in changed):
            # Stop using old evidence before the next timer or image callback.
            # Exposure predating the change cannot be reinterpreted with new calibration.
            self.calibration_change_stamp=self._now()
            self._invalidate_camera_estimate('calibration_parameters_changed')
        return SetParametersResult(successful=True)

    def _now(self):
        current=self.get_clock().now().nanoseconds*1e-9
        if self.last_clock is not None and current<self.last_clock-.001:
            self.est.reset();self.pending=self.measurement=self.last_seen_stamp=None
            self.last_published_stamp=None;self.att.clear();self.reason='clock_reset'
            self.info=None;self.info_stamps.clear();self.info_start_ns=self.info_latest_ns=0
            self.calibration_change_stamp=None
        self.last_clock=current
        return current

    def _on_reset(self,_req,resp):
        self.reset_observations()
        resp.success=True;resp.message='reset';return resp

    def reset_observations(self, reason='reset'):
        """Discard a source generation, including queued pre-reset evidence."""
        self.calibration_change_stamp=self._now()
        self._invalidate_camera_estimate(reason)
        self.last_seen_stamp=None
        self.att.clear()
        self.info=None;self.info_stamps.clear()
        self.info_static=False;self.info_start_ns=self.info_latest_ns=0
        self.zoom=1.

    def _invalidate_camera_estimate(self,reason):
        self.est.reset();self.pending=self.measurement=None;self.last_published_stamp=None
        self.revision=None;self.reason=reason

    def _on_info(self,msg):
        current=self._now()
        info=dict(k=list(msg.k),d=list(msg.d),r=list(msg.r),p=list(msg.p),width=msg.width,height=msg.height,
            frame_id=msg.header.frame_id,distortion_model=msg.distortion_model,
            binning_x=msg.binning_x,binning_y=msg.binning_y,
            roi_offset=[msg.roi.x_offset,msg.roi.y_offset],
            roi_size=[msg.roi.width,msg.roi.height],roi_rectify=msg.roi.do_rectify)
        try:
            stamp_ns=Time.from_msg(msg.header.stamp).nanoseconds
            if (stamp_ns and self.calibration_change_stamp is not None
                    and stamp_ns<=round(self.calibration_change_stamp*1e9)):
                return
            if (stamp_ns<0 or not info['frame_id'] or not np.isfinite(info['r']+info['p']).all()):
                raise ValueError('invalid_camera_info')
            calibrated_intrinsics(info)
        except (ValueError,TypeError,OverflowError):
            self.info=None;self.info_stamps.clear()
            self._invalidate_camera_estimate('invalid_camera_info')
            return
        static=stamp_ns==0
        changed=info!=self.info or static!=self.info_static
        if stamp_ns and stamp_ns<=self.info_latest_ns and (
                changed or stamp_ns<self.info_start_ns):
            self._invalidate_camera_estimate('out_of_order_camera_info')
            return
        if changed:
            if self.info is not None or self.measurement is not None:
                self._invalidate_camera_estimate('camera_calibration_changed')
            self.info_stamps.clear()
            # Zero-stamped CameraInfo is an explicit static calibration. A
            # replacement applies only from receipt, never to older detections.
            self.info_start_ns=stamp_ns if stamp_ns else round(current*1e9)
            self.info_static=static
        self.info=info
        if stamp_ns:
            self.info_latest_ns=max(self.info_latest_ns,stamp_ns)
            self.info_stamps.append(stamp_ns)

    def _on_zoom(self,msg):
        if math.isfinite(msg.data) and msg.data>=1.:self.zoom=float(msg.data)

    def _on_att(self,msg):
        stamp=Time.from_msg(msg.header.stamp).nanoseconds*1e-9
        if (np.isfinite([stamp,msg.vector.x,msg.vector.y,msg.vector.z]).all() and stamp>0
                and (self.calibration_change_stamp is None or stamp>self.calibration_change_stamp)
                and (not self.att or stamp>self.att[-1][0])):
            self.att.append((stamp,msg.vector.x,msg.vector.y,msg.vector.z))

    def _attitude_at(self,t,with_rate=False):
        if len(self.att)<2:return None
        i=bisect.bisect_left([a[0] for a in self.att],t)
        if i==0:
            if abs(self.att[0][0]-t)>=1e-9:return None
            i=1
        if i>=len(self.att):return None
        (t0,y0,p0,r0),(t1,y1,p1,r1)=self.att[i-1],self.att[i]
        if t1-t0>self.value('max_attitude_gap_sec'):return None
        a=(t-t0)/(t1-t0);dy=(y1-y0+180.)%360.-180.
        dr=(r1-r0+180.)%360.-180.
        pose=(y0+a*dy,p0+a*(p1-p0),r0+a*dr)
        rate=np.array([dy,p1-p0,dr])/(t1-t0)
        return (pose,rate) if with_rate else pose

    def _on_det(self,msg):
        current=self._now();stamp=Time.from_msg(msg.header.stamp).nanoseconds*1e-9
        if (not 0<stamp<=current+.1 or current-stamp>self.value('max_measurement_age_sec')
                or self.calibration_change_stamp is not None and stamp<=self.calibration_change_stamp
                or self.last_seen_stamp is not None and stamp<=self.last_seen_stamp):
            self.skipped['stale']+=1;return
        self.last_seen_stamp=stamp
        if not msg.detections:
            self.pending=None;self.reason='no_detection';return
        if len(msg.detections)!=1:
            # No persistent/user-selected target identity exists yet. Never let
            # score ordering silently merge several balloons into one estimate.
            self.est.reset();self.pending=self.measurement=None;self.last_published_stamp=None
            self.reason='ambiguous_targets';return
        if self.pending is not None:
            # An exposure needs a later pose sample for interpolation. Replacing
            # it on every image can starve estimation when telemetry arrives late.
            self._process_pending()
            if self.pending is not None:
                self.skipped['pending_busy']+=1
                return
        self.pending=(msg,time.monotonic())
        self.pending_waited_for_tf=False

    @staticmethod
    def _matrix(transform):
        p,q=transform.transform.translation,transform.transform.rotation
        x,y,z,w=q.x,q.y,q.z,q.w
        if not np.isfinite([p.x,p.y,p.z,x,y,z,w]).all() or abs(x*x+y*y+z*z+w*w-1.)>1e-3:
            raise ValueError('invalid_camera_transform')
        rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
            [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
            [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        return rotation,np.array([p.x,p.y,p.z])

    def _tf_pose(self,frame,stamp):
        if not frame or frame==self.value('fixed_frame'):raise ValueError('optical_frame_required')
        if not math.isfinite(stamp) or stamp<=0:raise ValueError('invalid_camera_tf_time')
        transform=self.tf.lookup_transform(self.value('fixed_frame'),frame,
            Time(nanoseconds=round(stamp*1e9)))
        tf_stamp=Time.from_msg(transform.header.stamp).nanoseconds*1e-9
        if abs(tf_stamp-stamp)>1e-6:raise ValueError('camera_tf_time_mismatch')
        rotation,origin=self._matrix(transform)
        return rotation,origin,tf_stamp

    def _calibration_ready(self):
        if self.value('calibration_valid'):return True
        # Reconfirming calibration requires new evidence, never old accumulated
        # samples that happened to precede the calibration loss.
        self.est.reset();self.pending=self.measurement=None;self.last_published_stamp=None
        self.reason='calibration_not_confirmed'
        return False

    def _process_pending(self):
        current=self._now()
        if not self._calibration_ready():return
        if self.pending is None:return
        msg,received=self.pending;stamp_ns=Time.from_msg(msg.header.stamp).nanoseconds;stamp=stamp_ns*1e-9
        age=self.value('max_measurement_age_sec')
        if current-stamp>age or time.monotonic()-received>age:
            if self.pending_waited_for_tf:self.tf_wait['expired']+=1
            self.pending=None;self.reason='stale_detection';self.skipped['stale']+=1;return
        if stamp>current:return
        if self.measurement and (stamp-self.measurement['stamp']>age
                or received-self.measurement['received']>age):
            self.est.reset();self.measurement=None;self.last_published_stamp=None
        try:
            det=msg.detections[0];u=det.bbox.center.position.x;v=det.bbox.center.position.y
            diameter=(det.bbox.size_x+det.bbox.size_y)/2
            if (not np.isfinite([u,v,diameter,det.bbox.size_x,det.bbox.size_y]).all()
                    or min(det.bbox.size_x,det.bbox.size_y)<=0
                    or not .65<=det.bbox.size_x/det.bbox.size_y<=1.5):raise ValueError('invalid_detection')
            if diameter<self.value('min_diameter_px'):
                self.skipped['small']+=1;raise ValueError('target_too_small')
            intrinsics=calibrated_intrinsics(self.info) if self.info else None
            if (self.pose_source=='tf' or self.value('require_camera_info')) and intrinsics is None:
                self.reason='waiting_for_camera_info';return
            if self.info and (not self.info['frame_id'] or self.info['frame_id']!=msg.header.frame_id):
                raise ValueError('camera_frame_mismatch')
            if self.info:
                if stamp_ns<self.info_start_ns:raise ValueError('camera_info_generation_mismatch')
                if not self.info_static and stamp_ns not in self.info_stamps:
                    self.reason='waiting_for_matching_camera_info';return
            width,height=(self.info['width'],self.info['height']) if self.info else (int(self.value('image_width')),int(self.value('image_height')))
            if min(u-diameter/2,v-diameter/2)<0 or u+diameter/2>width or v+diameter/2>height:
                raise ValueError('clipped_detection')
            # A delayed transform leaves this exposure pending. Avoid repeating
            # calibration hashing and the sphere inverse on each timer tick.
            origin_world=tf_stamp=None
            if self.pose_source=='tf':
                rotation,origin_world,tf_stamp=self._tf_pose(msg.header.frame_id,stamp)
                old_rotation,old_origin,_=self._tf_pose(msg.header.frame_id,stamp-.02)
            calibration=dict(info=self.info,pose_source=self.pose_source,geometry_model='known_sphere_perspective',
                zoom=self.zoom if intrinsics is None else None,
                configuration={name:self.value(name) for name in CALIBRATION_PARAMETERS})
            revision=hashlib.sha256(json.dumps(calibration,sort_keys=True).encode()).hexdigest()
            if self.revision and revision!=self.revision:
                self.est.reset();self.measurement=None;self.last_published_stamp=None
            self.revision=revision
            focal=(intrinsics[0]+intrinsics[1])/2 if intrinsics else focal_px(width,self.value('hfov_deg_at_1x'),self.zoom)
            if intrinsics is None:intrinsics=(focal,focal,width/2.,height/2.)
            # Position and the two uncertainty models share nine inverse inputs.
            # Cache only this observation; random/common covariances stay separate.
            sphere_inverse=lru_cache(maxsize=9)(sphere_optical_position)
            optical=sphere_inverse(u,v,diameter,self.value('balloon_diameter_m'),intrinsics)
            rng=float(np.linalg.norm(optical))
            if rng>self.value('max_range_m'):
                self.skipped['range']+=1;raise ValueError('target_out_of_range')
            alignment=math.degrees(math.acos(np.clip(optical[2]/rng,-1.,1.)))
            if self.pose_source=='tf':
                world=origin_world+rotation@optical
                enu_ned=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
                optical_to_ned=enu_ned@rotation;pos=enu_ned@world
                # Differentiate the same measured optical lever, including both
                # camera-origin motion and image-pose timing during a slew.
                motion=(origin_world-old_origin+(rotation-old_rotation)@optical)/.02
                motion=enu_ned@motion
                timing=np.outer(motion,motion)*self.value('camera_time_std_s')**2
            else:
                attitude=self._attitude_at(stamp,with_rate=True)
                if attitude is None:self.reason='waiting_for_exposure_attitude';self.skipped['no_att']+=1;return
                ya,rate=attitude
                def optical_rotation(angles):
                    az,el=gimbal_to_azel(angles[0],angles[1],self.value('base_heading_deg'),self.value('yaw_sign'),
                        self.value('yaw_zero_deg'),self.value('pitch_sign'),self.value('pitch_zero_deg'))
                    # SIYI 312: the calibrated yaw/roll/pitch signs and zeros also
                    # apply to the timing derivative below.
                    roll=self.value('roll_sign')*(angles[2]-self.value('roll_zero_deg'))
                    return ned_from_cam(az,el,roll,self.value('gimbal_rotation_order'))[:,[1,2,0]]
                optical_to_ned=optical_rotation(ya)
                pos=np.asarray(self.value('offset_ned'))+optical_to_ned@optical
                # Differentiate the measured interpolation segment, including all
                # three calibrated rotation axes. Timing jitter is not zero during slew.
                step=1e-4
                motion=((optical_rotation(np.asarray(ya)+rate*step)
                         -optical_rotation(np.asarray(ya)-rate*step))@optical)/(2*step)
                timing=np.outer(motion,motion)*self.value('camera_time_std_s')**2
            random=_sphere_measurement_covariance(sphere_inverse,u,v,diameter,self.value('balloon_diameter_m'),intrinsics,
                pixel_sigma_px=self.value('pixel_sigma_px'),diameter_rel_sigma=0.,angle_sigma_deg=0.)
            random=optical_to_ned@random@optical_to_ned.T+timing+np.eye(3)*1e-10
            common=_sphere_measurement_covariance(sphere_inverse,u,v,diameter,self.value('balloon_diameter_m'),intrinsics,
                pixel_sigma_px=self.value('diameter_bias_sigma_px'),diameter_rel_sigma=self.value('diameter_rel_sigma'),
                focal_rel_sigma=self.value('focal_rel_sigma'),angle_sigma_deg=self.value('angle_sigma_deg'))
            common=optical_to_ned@common@optical_to_ned.T
            common+=np.eye(3)*self.value('extrinsic_translation_std_m')**2
            if self.est.update(pos,random,systematic_covariance=common,stamp=stamp):
                if self.pending_waited_for_tf:self.tf_wait['recovered']+=1
                self.measurement=dict(stamp=stamp,received=received,bbox=[u-diameter/2,v-diameter/2,diameter,diameter],
                    image_size=[int(width),int(height)],camera_centered=alignment<=self.value('center_tolerance_deg'),
                    alignment_error_deg=alignment,camera_origin_world=origin_world.tolist() if origin_world is not None else None,
                    observed_diameter_px=diameter,range_m=rng,camera_tf_stamp=tf_stamp,
                    raw_ned=pos.tolist(),geometry_model='known_sphere_perspective')
                self.reason='ready'
            else:
                self.reason='measurement_rejected'
                self.get_logger().warn(f'LOC_REJECT: measurement_rejected pos={pos.tolist()} sigma={self.est.sigma:.3f} n={self.est.n} (sim_t={current:.2f})')
            self.pending=None
        except TransformException as te:
            self.reason='waiting_for_exposure_tf';self.skipped['tf']+=1
            if not self.pending_waited_for_tf:
                self.pending_waited_for_tf=True
                self.tf_wait['exposures']+=1
                if self.tf_wait['exposures']==1 or self.tf_wait['exposures']%100==0:
                    self.get_logger().warn(f'LOC_TF_WAIT: {te} (sim_t={current:.2f} tf_waits={self.skipped["tf"]} '
                        f'exposures={self.tf_wait["exposures"]} recovered={self.tf_wait["recovered"]} '
                        f'expired={self.tf_wait["expired"]} pending_busy={self.skipped["pending_busy"]})')
        except (ValueError,TypeError,KeyError,np.linalg.LinAlgError) as error:
            self.reason=str(error);self.pending=None;self.skipped['invalid']+=1

    def _publish(self):
        current=self._now();calibrated=self._calibration_ready();measurement=self.measurement
        source_stamp=measurement['stamp'] if measurement else None
        wall_age=time.monotonic()-measurement['received'] if measurement else None
        valid=bool(measurement and calibrated and self.est.n>=self.value('min_samples')
            and 0<=current-source_stamp<=self.value('max_measurement_age_sec')
            and wall_age<=self.value('max_measurement_age_sec') and self.est.sigma<=self.value('max_sigma_m'))
        reason=('ready' if valid else 'calibration_not_confirmed' if not self.value('calibration_valid') else
            'measurement_stale' if measurement and (current-source_stamp>self.value('max_measurement_age_sec')
                or wall_age>self.value('max_measurement_age_sec')) else
            'uncertainty_exceeded' if self.est.n and self.est.sigma>self.value('max_sigma_m') else
            'insufficient_samples' if measurement and self.est.n<self.value('min_samples') else self.reason)
        mean,cov=self.est.mean,self.est.cov
        vel=getattr(self.est,'velocity',None)
        if valid and source_stamp!=self.last_published_stamp:
            pt=PointStamped();pt.header.stamp=Time(nanoseconds=round(source_stamp*1e9)).to_msg()
            pt.header.frame_id=self.value('frame_id');pt.point.x,pt.point.y,pt.point.z=map(float,mean)
            self.pub_pt.publish(pt)
            pc=PoseWithCovarianceStamped();pc.header=pt.header;pc.pose.pose.position=pt.point;pc.pose.pose.orientation.w=1.
            full=np.zeros((6,6));full[:3,:3]=cov;pc.pose.covariance=full.flatten().tolist();self.pub_est.publish(pc)
            if vel is not None:
                vv=Vector3Stamped();vv.header=pt.header
                vv.vector.x,vv.vector.y,vv.vector.z=map(float,vel)
                self.pub_vel.publish(vv)
            self.last_published_stamp=source_stamp
        # Only one exposure can remain queued. Account for all other closed
        # waits without attributing a cause to resets or discarded observations.
        tf_wait=dict(self.tf_wait,pending=int(self.pending is not None and self.pending_waited_for_tf))
        tf_wait['discarded']=tf_wait['exposures']-tf_wait['recovered']-tf_wait['expired']-tf_wait['pending']
        status=dict(stamp=current,valid=valid,reason=reason,measurement_stamp=source_stamp,
            measurement_wall_age=wall_age,n=self.est.n,sigma_m=self.est.sigma if self.est.n else None,
            rejects=self.est.rejects,skipped=self.skipped,tf_wait=tf_wait,zoom=self.zoom,ned=mean.tolist() if mean is not None else None,
            velocity_ned=vel.tolist() if vel is not None else None,
            covariance=cov.tolist() if cov is not None else None,frame_id=self.value('frame_id'),
            calibration_revision=self.revision,calibration_valid=bool(self.value('calibration_valid')),
            field_profile_revision=self.value('field_profile_revision'),
            pose_source=self.pose_source,ground_truth_used=False,
            station_offset_ned=self.value('offset_ned') if self.pose_source=='gimbal' else None,
            station_origin_world=[0.,0.,0.] if self.pose_source=='tf' else None,
            north_yaw_world_rad=math.pi/2 if self.pose_source=='tf' else None)
        if measurement:status.update({k:v for k,v in measurement.items() if k not in ('stamp','received')})
        self.pub_status.publish(String(data=json.dumps(status,allow_nan=False)))


def main(args=None):
    spin_node(BalloonLocatorNode, args)


if __name__=='__main__':main()
