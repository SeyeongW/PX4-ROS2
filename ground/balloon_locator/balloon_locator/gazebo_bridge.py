"""Simulation adapter: balloon_locator station NED -> existing UI/flight interface.

This node never derives a target range, reads Gazebo truth or commands flight.
PX4-local NED conversion remains in the existing flight mission, using its EKF origin.
"""
from collections import deque
import json
import math
import time
import cv2
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import Marker,MarkerArray
from rclpy.duration import Duration
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
from .ros_utils import bgr_to_image, image_to_bgr, spin_node
from .geometry import calibrated_intrinsics
from .gazebo_scene import GIMBAL_ORIGIN_WORLD

NED_TO_WORLD=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
AIMING_MAX_AGE_SEC=.5
ANNOTATED_MAX_AGE_SEC=.25


def observed_aiming_box(message,width,height):
    """A single current source box for aiming; never a metric measurement."""
    if len(message.detections)!=1:return None
    detection=message.detections[0]
    if (detection.id not in ('yolo_observed','opencv_observed')
            or any(r.hypothesis.class_id.endswith('_tracked') for r in detection.results)):
        return None
    box=detection.bbox
    cx,cy,w,h=box.center.position.x,box.center.position.y,box.size_x,box.size_y
    if (not np.isfinite([cx,cy,w,h]).all() or min(w,h)<=0
            or cx-w/2<0 or cy-h/2<0 or cx+w/2>width or cy+h/2>height):return None
    return cx,cy,w,h


def raster_search(elapsed, vertical_fov_deg, *, yaw_speed=.6, max_elevation_deg=90.):
    """Truth-free full-azimuth search with overlapping elevation bands."""
    if (not np.isfinite([elapsed,vertical_fov_deg,yaw_speed,max_elevation_deg]).all()
            or elapsed<0 or not 0<vertical_fov_deg<180 or not 0<yaw_speed<=1.2
            or not 0<max_elevation_deg<=90):
        raise ValueError('invalid_raster_search')
    step=.75*vertical_fov_deg
    bands=math.ceil(max_elevation_deg/step)+1
    period=2*math.pi/yaw_speed+2.0  # Allow pitch to settle before each sweep.
    band=int(elapsed/period)%bands
    phase=max(0.,elapsed%period-2.)
    return [math.remainder(-.36-yaw_speed*phase,2*math.pi),
            -math.radians(min(max_elevation_deg,band*step))]


def mission_estimate(status,now,started_at,status_age=0.,max_age=.8,max_var=.25,*,target_is_static=True,
                     coarse_range_experiment=False):
    """Reject stale/unready coordinates before adapting the documented station basis."""
    if type(target_is_static) is not bool:raise ValueError('target_is_static_must_be_boolean')
    if type(coarse_range_experiment) is not bool:raise ValueError('coarse_range_experiment_must_be_boolean')
    if (isinstance(max_var,(bool,np.bool_)) or not isinstance(max_var,(int,float,np.integer,np.floating))
            or not math.isfinite(max_var) or max_var<=0):raise ValueError('invalid_coordinate_variance_limit')
    quality='coarse_simulation_only' if coarse_range_experiment else 'standard_simulation'
    if status.get('valid') is not True:raise ValueError(status.get('reason','balloon_coordinate_invalid'))
    # 관측 노드의 출처를 확인한 뒤에만 단안 카메라 임무 자료로 전달한다.
    if status.get('ground_truth_used') is not False or status.get('lidar_used',False) is not False:
        raise ValueError('camera_only_source_unverified')
    stamp=float(status['measurement_stamp'])
    if not started_at<=stamp<=now or now-stamp>max_age:raise ValueError('balloon_measurement_stale')
    wall_age=float(status['measurement_wall_age'])
    if not 0<=status_age<=max_age or not 0<=wall_age+status_age<=max_age:
        raise ValueError('balloon_measurement_wall_stale')
    if (status.get('calibration_valid') is not True or not isinstance(status.get('calibration_revision'),str)
            or not status['calibration_revision']):raise ValueError('balloon_calibration_unconfirmed')
    if status.get('frame_id')!='local_ned':raise ValueError('station_frame_label_mismatch')
    if status.get('pose_source')!='tf':raise ValueError('simulation_requires_measured_camera_tf')
    tf_stamp=status.get('camera_tf_stamp')
    if (type(tf_stamp) not in (int,float) or not math.isfinite(tf_stamp)
            or abs(tf_stamp-stamp)>1e-6):raise ValueError('camera_tf_not_at_exposure')
    if status.get('station_origin_world')!=[0.,0.,0.] or not math.isclose(status.get('north_yaw_world_rad',0.),math.pi/2):
        raise ValueError('station_frame_unconfirmed')
    point=np.asarray(status['ned'],float);cov=np.asarray(status['covariance'],float)
    if point.shape!=(3,) or cov.shape!=(3,3) or not np.isfinite(point).all() or not np.isfinite(cov).all():
        raise ValueError('invalid_balloon_coordinate')
    if not np.allclose(cov,cov.T):
        raise ValueError('balloon_coordinate_uncertainty')
    variances=np.linalg.eigvalsh(cov)
    if variances.min()<0 or variances.max()>max_var:
        raise ValueError('balloon_coordinate_uncertainty')
    # These fields also reach UI drawing and allow_nan=False JSON publication.
    for name,size in (('bbox',4),('image_size',2),('camera_origin_world',3)):
        value=np.asarray(status[name],float)
        if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError('invalid_camera_'+name)
    x,y,width,height=status['bbox'];image_width,image_height=status['image_size']
    alignment=float(status['alignment_error_deg'])
    if (min(width,height,image_width,image_height)<=0 or min(x,y)<0
            or x+width>image_width or y+height>image_height
            or type(status['camera_centered']) is not bool or not math.isfinite(alignment) or alignment<0):
        raise ValueError('invalid_camera_alignment_or_bbox')
    diameter=status.get('observed_diameter_px')
    if diameter is not None and (not math.isfinite(diameter) or diameter<=0):raise ValueError('invalid_camera_diameter')
    return dict(valid=True,reason='ready',stamp=stamp,publication_stamp=now,frame_id='world',target_id=1,
        position=(NED_TO_WORLD@point).tolist(),covariance=(NED_TO_WORLD@cov@NED_TO_WORLD.T).tolist(),
        source='camera_monocular_size',position_semantics='known_sphere_center',bbox=status['bbox'],
        coarse_range_experiment=coarse_range_experiment,coordinate_quality=quality,
        calibration_revision=status['calibration_revision'],calibration_source='gazebo_balloon_locator_camera_info_tf',
        maximum_position_std_m=float(np.sqrt(variances.max())),
        observed_diameter_px=status.get('observed_diameter_px'),
        evidence=dict(estimator='balloon_locator',image_size=status['image_size'],
            coarse_range_experiment=coarse_range_experiment,coordinate_quality=quality,
            gimbal_centered=status['camera_centered'],gimbal_tracking=True,
            camera_alignment_error_deg=status['alignment_error_deg'],camera_tf_stamp=tf_stamp,
            image_source_stamp=stamp,exposure_stamp=stamp,target_is_static=target_is_static,
            lidar_used=False,ground_truth_used=status['ground_truth_used'],camera_origin_world=status.get('camera_origin_world')))


class GazeboBridge(Node):
    def __init__(self):
        super().__init__('balloon_gazebo_bridge')
        if not self.get_parameter('use_sim_time').value:raise ValueError('gazebo_bridge_requires_simulation_time')
        self.declare_parameter('auto_start',False)
        self.auto_start=self.get_parameter('auto_start').value
        self.target_is_static=self.declare_parameter('target_is_static',True).value
        self.coarse_range_experiment=self.declare_parameter('coarse_range_experiment',False).value
        self.declare_parameter('search_raster',False)
        self.declare_parameter('search_vertical_fov_deg',45.)
        self.declare_parameter('gimbal_pitch_limit_deg',30.)
        self.search_raster=self.get_parameter('search_raster').value
        self.search_vertical_fov_deg=self.get_parameter('search_vertical_fov_deg').value
        self.pitch_limit=math.radians(self.get_parameter('gimbal_pitch_limit_deg').value)
        if not 0<self.pitch_limit<=math.pi/2:raise ValueError('invalid_gimbal_pitch_limit')
        raster_search(0.,self.search_vertical_fov_deg)
        self.started=False;self.start_stamp=None;self.restoring=False;self.initial=None
        self.joints=None;self.joint_stamp=None;self.status={};self.status_wall=0.
        self.last_visual=None
        self.reset_generation=0;self.pending_reset=None;self.last_clock=None;self.stage='waiting_start';self.reason='waiting_for_acquisition_start'
        self.images=deque(maxlen=12);self.last_detection_stamp=None;self.camera_info=deque(maxlen=12)
        self.image_receipts=deque(maxlen=12);self.last_annotation=None;self.display_after_stamp=0.
        self.last_aiming_stamp=None
        self.search_yaw=-0.36;self.search_pitch=-0.14;self.search_yaw_speed=0.3
        self.track_yaw=None;self.track_pitch=None;self.last_servo_stamp=None
        self.gimbal_tf_br=TransformBroadcaster(self)
        self.estimate_pub=self.create_publisher(String,'/jol/static_target/estimate',10)
        self.status_pub=self.create_publisher(String,'/jol/static_target/status',10)
        self.marker_pub=self.create_publisher(MarkerArray,'/jol/static_target/markers',10)
        self.command_pub=self.create_publisher(JointState,'/jol/gimbal/command',10)
        self.annotated_pub=self.create_publisher(Image,'/jol/camera/annotated',qos_profile_sensor_data)
        self.detection_pub=self.create_publisher(String,'/jol/camera/detections',10)
        self.reset_client=self.create_client(Trigger,'/balloon/reset')
        self.create_subscription(String,'/balloon/status',self.receive_status,10)
        self.create_subscription(JointState,'/jol/gimbal/joint_states',self.receive_joints,10)
        self.create_subscription(Image,'/jol/camera/image_raw',self.receive_image,qos_profile_sensor_data)
        self.create_subscription(CameraInfo,'/jol/camera/camera_info',self.receive_camera_info,qos_profile_sensor_data)
        self.create_subscription(Detection2DArray,'/balloon/detections',self.receive_detection,10)
        self.create_subscription(Detection2DArray,'/balloon/aiming_target',self.receive_aiming,10)
        self.create_service(Trigger,'/jol/static_target/start_acquisition',self.start)
        self.create_service(Trigger,'/jol/static_target/reset_acquisition',self.reset)
        self.create_timer(.05,self.tick)

    def now(self):return self.get_clock().now().nanoseconds*1e-9
    def receive_status(self,msg):
        try:
            packet=json.loads(msg.data)
            if not isinstance(packet,dict):raise ValueError('status_must_be_object')
            self.status=packet;self.status_wall=time.monotonic()
        except(ValueError,TypeError):self.status={}
    def _broadcast_gimbal_tf(self,yaw,pitch,stamp_msg):
        if not hasattr(self,'gimbal_tf_br') or self.gimbal_tf_br is None:return
        t=TransformStamped()
        t.header.stamp=stamp_msg
        t.header.frame_id='world';t.child_frame_id='jol/ground_gimbal'
        t.transform.translation.x=float(GIMBAL_ORIGIN_WORLD[0])
        t.transform.translation.y=float(GIMBAL_ORIGIN_WORLD[1])
        t.transform.translation.z=float(GIMBAL_ORIGIN_WORLD[2])
        hy,hp=yaw/2,pitch/2
        chy,shy=math.cos(hy),math.sin(hy)
        chp,shp=math.cos(hp),math.sin(hp)
        t.transform.rotation.w=chy*chp;t.transform.rotation.x=-shy*shp
        t.transform.rotation.y=chy*shp;t.transform.rotation.z=shy*chp
        self.gimbal_tf_br.sendTransform(t)
    def receive_joints(self,msg):
        values=dict(zip(msg.name,msg.position))
        if all(k in values and math.isfinite(values[k]) for k in ('gimbal_yaw_joint','gimbal_pitch_joint')):
            self.joints=[values['gimbal_yaw_joint'],values['gimbal_pitch_joint']]
            self.joint_stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            if self.initial is None:self.initial=self.joints.copy()
            self._broadcast_gimbal_tf(self.joints[0],self.joints[1],msg.header.stamp)
    def receive_image(self,msg):
        if (msg.encoding not in ('rgb8','bgr8') or min(msg.width,msg.height)<=0
                or msg.step<msg.width*3 or len(msg.data)!=msg.height*msg.step):return
        wall=time.monotonic()
        self.images.append(msg);self.image_receipts.append((msg,wall))
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        previous=self.last_annotation
        # Keep a recent processed exposure on screen between detector callbacks.
        # A paused/failed detector must give way to live, unannotated video.
        if (previous is not None and msg.header.frame_id==previous[2]
                and 0<=stamp-previous[0]<=ANNOTATED_MAX_AGE_SEC
                and 0<=wall-previous[1]<=ANNOTATED_MAX_AGE_SEC):return
        self.last_annotation=None
        self.annotated_pub.publish(msg)
    def receive_camera_info(self,msg):
        try:
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
            now=self.now()
            if not 0<stamp<=now+.1 or now-stamp>2.:return
            intrinsics=calibrated_intrinsics(dict(k=msg.k,d=msg.d,width=msg.width,height=msg.height,
                distortion_model=msg.distortion_model,binning_x=msg.binning_x,binning_y=msg.binning_y,
                roi_offset=(msg.roi.x_offset,msg.roi.y_offset)))
            if not msg.header.frame_id:raise ValueError('camera_frame_missing')
            self.camera_info.append(dict(frame_id=msg.header.frame_id,stamp=stamp,
                stamp_ns=msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec,
                width=msg.width,height=msg.height,intrinsics=intrinsics))
        except (ValueError,TypeError):self.camera_info.clear()
    def _clear_aiming(self):
        self.last_aiming_stamp=self.last_visual=self.last_servo_stamp=None
        self.track_yaw=self.track_pitch=None
    def receive_aiming(self,msg):
        stamp_ns=msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        stamp=stamp_ns*1e-9;now=self.now()
        if (self.restoring or self.start_stamp is not None and stamp<self.start_stamp
                or not msg.header.frame_id or not 0<stamp<=now+.1 or now-stamp>AIMING_MAX_AGE_SEC
                or self.last_aiming_stamp is not None and stamp_ns<=self.last_aiming_stamp):return
        original=next((image for image in reversed(self.images) if image.header==msg.header),None)
        if original is None:return
        info=next((info for info in reversed(self.camera_info)
            if info['frame_id']==msg.header.frame_id and info['stamp_ns']==stamp_ns
            and (info['width'],info['height'])==(original.width,original.height)),None)
        if info is None:return
        # Another detector shares this topic in the flight simulation. Only a
        # matched ground-camera exposure may own the stamp or clear its lock.
        self.last_aiming_stamp=stamp_ns
        box=observed_aiming_box(msg,original.width,original.height)
        if (box is None or self.joints is None or self.joint_stamp is None
                or not 0<=now-self.joint_stamp<=.3):
            self.last_visual=self.last_servo_stamp=None
            self.track_yaw=self.track_pitch=None
            return
        cx,cy,_,_=box
        fx,fy,principal_x,principal_y=info['intrinsics']
        ex_px,ey_px=cx-principal_x,cy-principal_y
        if math.hypot(ex_px,ey_px)>10.0 or self.track_yaw is None:
            self.track_yaw=math.remainder(self.joints[0]-.65*math.atan2(ex_px,fx),2*math.pi)
            limit=getattr(self,'pitch_limit',math.pi/6)
            self.track_pitch=max(-limit,min(limit,self.joints[1]+.65*math.atan2(ey_px,fy)))
        self.last_visual=self.last_servo_stamp=stamp
    def receive_detection(self,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        now=self.now()
        if (not 0<stamp<=now+.1 or now-stamp>2.0
                or self.last_detection_stamp is not None and stamp<=self.last_detection_stamp):return
        self.last_detection_stamp=stamp
        rows=[]
        for det in msg.detections:
            b=det.bbox;score=det.results[0].hypothesis.score if det.results else 1.
            if (not np.isfinite([b.center.position.x,b.center.position.y,b.size_x,b.size_y,score]).all()
                    or min(b.size_x,b.size_y)<=0 or not 0<=score<=1.):continue
            rows.append(dict(bbox=[b.center.position.x-b.size_x/2,b.center.position.y-b.size_y/2,b.size_x,b.size_y],
                confidence=score,class_name='balloon'))
        self.detection_pub.publish(String(data=json.dumps(dict(stamp=stamp,frame_id=msg.header.frame_id,detections=rows),allow_nan=False)))
        original=next((image for image in reversed(self.images)
            if abs(stamp-(image.header.stamp.sec+image.header.stamp.nanosec*1e-9))<=1e-6
            and image.header.frame_id==msg.header.frame_id),None)
        if original is not None:
            received=next((wall for image,wall in reversed(self.image_receipts) if image is original),None)
            latest=self.images[-1].header
            latest_stamp=latest.stamp.sec+latest.stamp.nanosec*1e-9
            # Display freshness is separate from metric/servo validity above.
            # Never paint an old box onto a newer image or rewind raw fallback.
            if (self.restoring or stamp<self.display_after_stamp or received is None
                    or latest.frame_id!=msg.header.frame_id
                    or not 0<=latest_stamp-stamp<=ANNOTATED_MAX_AGE_SEC
                    or not -.1<=now-stamp<=ANNOTATED_MAX_AGE_SEC
                    or not 0<=time.monotonic()-received<=ANNOTATED_MAX_AGE_SEC):return
            if not rows:
                # Raw frames already flow from receive_image unless a box was held.
                if self.last_annotation is not None:
                    self.last_annotation=None
                    self.annotated_pub.publish(self.images[-1])
                return
            pixels=image_to_bgr(original)
            if original.encoding=='bgr8':
                pixels=pixels.copy()  # BGR is a view into the cached ROS message.
            for row in rows:
                x,y,w,h=map(round,row['bbox']);cv2.rectangle(pixels,(x,y),(x+w,y+h),(60,235,80),2)
            self.annotated_pub.publish(bgr_to_image(pixels,original.header.stamp,original.header.frame_id))
            self.last_annotation=(stamp,received,msg.header.frame_id)
    def start(self,request,response):
        if self.started:response.success=True;response.message='acquisition_already_started';return response
        if self.restoring or self.pending_reset is not None or not self.reset_client.service_is_ready():
            response.success=False;response.message='balloon_reset_or_gimbal_not_ready';return response
        self.reset_generation+=1;generation=self.reset_generation
        self.status={};self.stage='starting';self.pending_reset=self.reset_client.call_async(Trigger.Request())
        self.pending_reset.add_done_callback(lambda future:self.started_after_reset(future,generation))
        response.success=True;response.message='balloon_reset_then_camera_search';return response
    def started_after_reset(self,future,generation):
        if generation!=self.reset_generation:return
        self.pending_reset=None
        if future.exception() or not future.result().success:self.stage='waiting_start';return
        self.started=True;self.start_stamp=self.now();self.stage='camera_search';self._clear_aiming()
        self.last_annotation=None;self.display_after_stamp=self.start_stamp
    def reset(self,request,response):
        self.reset_generation+=1;self.pending_reset=None
        self.started=False;self.start_stamp=None;self.restoring=True;self.status={};self.stage='resetting'
        self.last_annotation=None;self.display_after_stamp=self.now()
        self._clear_aiming()
        if self.reset_client.service_is_ready():self.reset_client.call_async(Trigger.Request())
        response.success=True;response.message='camera_acquisition_reset';return response
    def command(self,position):
        message=JointState();message.header.stamp=self.get_clock().now().to_msg()
        message.name=['gimbal_yaw_joint','gimbal_pitch_joint'];message.position=list(position)
        self.command_pub.publish(message)
    def tick(self):
        now=self.now();wall=time.monotonic()
        coarse=getattr(self,'coarse_range_experiment',False)
        quality='coarse_simulation_only' if coarse else 'standard_simulation'
        if self.last_clock is not None and now<self.last_clock:
            self.reset_generation+=1;self.pending_reset=None;self.started=False;self.stage='waiting_start';self.status={}
            self.last_detection_stamp=self.last_visual=self.start_stamp=None
            self._clear_aiming();self.images.clear();self.camera_info.clear()
            self.image_receipts.clear();self.last_annotation=None;self.display_after_stamp=now
        self.last_clock=now
        if (self.auto_start and not self.started and not self.restoring
                and self.pending_reset is None and self.stage=='waiting_start'
                and now>10.0 and self.reset_client.service_is_ready()):
            self.reset_generation+=1;generation=self.reset_generation
            self.status={};self.stage='starting';self.pending_reset=self.reset_client.call_async(Trigger.Request())
            self.pending_reset.add_done_callback(lambda future:self.started_after_reset(future,generation))
            self.get_logger().info('auto_start: ground camera sky search & UKF acquisition triggered')
        joint_fresh=bool(self.joints is not None and self.joint_stamp is not None and 0<=now-self.joint_stamp<=.3)
        if not self.started and not self.restoring and joint_fresh:
            # 탐색 시작 전에는 풍선이 없는 좌측 하단(-20.6°, 앙각 +8.0°) 방향을 바라보며 대기
            self.command([-0.36,-0.14])
        if self.restoring and joint_fresh:
            if max(abs(math.remainder(self.initial[0]-self.joints[0],2*math.pi)),abs(self.initial[1]-self.joints[1]))<math.radians(1):
                self.restoring=False;self.stage='waiting_start'
            else:self.command(self.initial)
        if self.started and joint_fresh:
            servo_stamp=getattr(self,'last_servo_stamp',None)
            visual_fresh=bool(self.last_visual is not None and 0<=now-self.last_visual<=AIMING_MAX_AGE_SEC
                              and servo_stamp is not None and 0<=now-servo_stamp<=AIMING_MAX_AGE_SEC)
            if visual_fresh and self.track_yaw is not None and self.track_pitch is not None:
                self.command([self.track_yaw,self.track_pitch])
            else:
                # Continuous yaw is supported by the rig; a narrow +/-20 degree
                # sweep never sees a marker beside the station. Search uses no truth.
                t_search=max(0.,now-(self.start_stamp or now))
                if getattr(self,'search_raster',False):
                    self.command(raster_search(t_search,self.search_vertical_fov_deg,
                        max_elevation_deg=math.degrees(self.pitch_limit)))
                else:
                    cmd_yaw=math.remainder(self.search_yaw-self.search_yaw_speed*t_search,2*math.pi)
                    cmd_pitch=self.search_pitch-(math.pi/6+self.search_pitch)*(1-math.cos(.15*t_search))/2
                    self.command([cmd_yaw,max(-math.pi/6,min(math.pi/6,cmd_pitch))])
        try:
            if not self.started:raise ValueError('waiting_for_acquisition_start')
            if wall-self.status_wall>2.0:raise ValueError('balloon_status_wall_stale')
            if not joint_fresh:raise ValueError('gimbal_feedback_stale')
            packet=mission_estimate(self.status,now,self.start_stamp,wall-self.status_wall,max_age=2.0,
                max_var=25. if coarse else 6.25,target_is_static=self.target_is_static,
                coarse_range_experiment=coarse)
            self.reason='ready';self.stage='ready' if packet['evidence']['gimbal_centered'] else 'visual_centering'
        except(ValueError,KeyError,TypeError)as error:
            prev=self.reason;self.reason=str(error)
            if prev=='ready':
                loc_reason=self.status.get('reason','?');loc_skip=self.status.get('skipped',{})
                m_stamp=self.status.get('measurement_stamp')
                m_age=f'{now-m_stamp:.2f}' if m_stamp else '?'
                self.get_logger().warn(f'BRIDGE_REJECT: {self.reason} (sim_t={now:.2f} meas_age={m_age} loc_reason={loc_reason} skipped={loc_skip})')
            packet=dict(valid=False,reason=self.reason,stamp=now,publication_stamp=now,frame_id='world',
                target_id=1,source='camera_monocular_size',position=None,covariance=None,
                coarse_range_experiment=coarse,coordinate_quality=quality)
        if packet['valid']:
            marker=Marker();marker.header.frame_id='world';marker.header.stamp=self.get_clock().now().to_msg()
            marker.ns='balloon_locator';marker.id=1;marker.type=Marker.SPHERE;marker.action=Marker.ADD
            marker.pose.position.x,marker.pose.position.y,marker.pose.position.z=packet['position'];marker.pose.orientation.w=1.
            marker.scale.x=marker.scale.y=marker.scale.z=.3
            marker.color.r,marker.color.g,marker.color.b,marker.color.a=.1,.9,1.,1.
            marker.lifetime=Duration(seconds=.8).to_msg();self.marker_pub.publish(MarkerArray(markers=[marker]))
        self.estimate_pub.publish(String(data=json.dumps(packet,allow_nan=False)))
        self.status_pub.publish(String(data=json.dumps(dict(stamp=now,ready=packet['valid'],reason=self.reason,
            coarse_range_experiment=coarse,coordinate_quality=quality,
            calibration_valid=True,calibration_source='gazebo_camera_info_tf_exact_sphere',ground_truth_used=False,
            estimator='balloon_locator',acquisition=dict(started=self.started,stage=self.stage,requires_start=True,
                returning_to_initial=self.restoring)),allow_nan=False)))


def main(args=None):
    cv2.setNumThreads(1)
    spin_node(GazeboBridge, args)
