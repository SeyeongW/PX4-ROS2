#!/usr/bin/env python3
"""영상 -> 풍선 검출 -> vision_msgs/Detection2DArray. bbox 크기는 지름(px)."""
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .balloon_detector import parse_hsv_ranges
from .detector_backend import DetectionPipeline
from .ros_utils import image_to_bgr


# Sensor and /clock messages travel independently. This bounds delivery skew,
# not exposure-time correction: retain the original stamp. The locator queues
# a slightly future observation until its clock catches up.
MAX_CLOCK_LEAD_SEC = .05
DETECTOR_CONFIGURATION_PARAMETERS = (
    'detector_backend', 'yolo_model_path', 'yolo_class_id', 'yolo_confidence', 'yolo_imgsz',
    'yolo_device', 'yolo_color_candidate_rois', 'yolo_min_color_fraction', 'yolo_acquisition_tiles',
    'yolo_batch_rois')


class BalloonDetectorNode(Node):
    def __init__(self, **node_kwargs):
        super().__init__('balloon_detector_node', **node_kwargs)
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('detections_topic', '/balloon/detections')
        self.declare_parameter('aiming_topic', '/balloon/aiming_target')
        if self.get_parameter('detections_topic').value == self.get_parameter('aiming_topic').value:
            raise ValueError('aiming_topic_must_differ_from_metric_detections_topic')
        # 기본값: 빨강 풍선 (색상이 0/180에서 갈라지므로 범위 2개). 풍선 색에 맞게 바꿀 것.
        self.declare_parameter('hsv_ranges', [0, 120, 70, 10, 255, 255, 170, 120, 70, 180, 255, 255])
        self.declare_parameter('min_diameter_px', 6.0)
        self.declare_parameter('max_diameter_px', 1000.0)
        self.declare_parameter('min_circularity', 0.6)
        self.declare_parameter('min_fill', 0.55)
        self.declare_parameter('process_scale', 0.5)   # 4K 같은 큰 영상은 줄여서 처리
        self.declare_parameter('max_detections', 3)
        for name, default in dict(detector_backend='opencv', yolo_model_path='', yolo_class_id=-1,
                                  yolo_confidence=.5, yolo_imgsz=640, yolo_device='cpu',
                                  yolo_color_candidate_rois=True, yolo_min_color_fraction=.1,
                                  yolo_acquisition_tiles=False, yolo_batch_rois=False,
                                  max_image_age_sec=.5).items():
            self.declare_parameter(name, default)

        self.ranges = parse_hsv_ranges(self.get_parameter('hsv_ranges').value)
        self.detector = DetectionPipeline(self.get_parameter('detector_backend').value,
            color_candidate_rois=self.get_parameter('yolo_color_candidate_rois').value,
            visual_color_min_fraction=self.get_parameter('yolo_min_color_fraction').value,
            acquisition_tiles=self.get_parameter('yolo_acquisition_tiles').value,
            batch_rois=self.get_parameter('yolo_batch_rois').value,
            **{name: self.get_parameter(name).value for name in
               ('yolo_model_path', 'yolo_class_id', 'yolo_confidence', 'yolo_imgsz', 'yolo_device')})
        self.max_image_age_sec = float(self.get_parameter('max_image_age_sec').value)
        if not math.isfinite(self.max_image_age_sec) or not 0 < self.max_image_age_sec <= .5:
            raise ValueError('max_image_age_sec_must_be_in_0_to_0_5')
        selected = {name:self.get_parameter(name).value for name in DETECTOR_CONFIGURATION_PARAMETERS}
        if self.detector.backend == 'yolo_opencv':
            selected['yolo_model_path'] = str(Path(selected['yolo_model_path']).expanduser().resolve())
        selected['temporal_tracking'] = False  # The ROS camera/gimbal may move.
        self.get_logger().info('DETECTOR_CONFIGURATION ' + json.dumps(selected, allow_nan=False))
        self.last_stamp_ns = None
        self.last_clock_ns = None
        self.pub = self.create_publisher(Detection2DArray, str(self.get_parameter('detections_topic').value), 10)
        self.aiming_pub = self.create_publisher(Detection2DArray, str(self.get_parameter('aiming_topic').value), 10)
        self.create_subscription(Image, str(self.get_parameter('image_topic').value), self._on_image,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.add_on_set_parameters_callback(self._validate_parameters)

    def _validate_parameters(self, parameters):
        topics = ('image_topic', 'detections_topic', 'aiming_topic')
        changed = [p.name for p in parameters if p.name in topics
                   and p.value != self.get_parameter(p.name).value]
        if changed:
            return SetParametersResult(successful=False, reason='topics_require_restart')
        fixed = (*DETECTOR_CONFIGURATION_PARAMETERS, 'hsv_ranges', 'max_image_age_sec')
        changed = [p.name for p in parameters if p.name in fixed
                   and p.value != self.get_parameter(p.name).value]
        return SetParametersResult(successful=not changed,
                                   reason='detector_configuration_requires_restart' if changed else '')

    def _on_image(self, msg: Image):
        p = self.get_parameter
        stamp_ns = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        now_ns = self.get_clock().now().nanoseconds
        if self.last_clock_ns is not None and now_ns < self.last_clock_ns:
            self.last_stamp_ns = None  # Gazebo reset starts a new source-time epoch.
        self.last_clock_ns = now_ns
        age = (now_ns-stamp_ns)*1e-9
        if (stamp_ns <= 0 or not -MAX_CLOCK_LEAD_SEC <= age <= self.max_image_age_sec
                or self.last_stamp_ns is not None and stamp_ns <= self.last_stamp_ns):
            return
        self.last_stamp_ns = stamp_ns
        started = time.monotonic()
        try:
            frame = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        dets = self.detector.detect(
            frame, self.ranges, stamp=stamp_ns*1e-9, min_diameter_px=p('min_diameter_px').value,
            max_diameter_px=p('max_diameter_px').value, min_circularity=p('min_circularity').value,
            min_fill=p('min_fill').value, scale=p('process_scale').value)
        # Keep the exposure/source stamp. Slow inference must never refresh an
        # old observation into a current target, even with a paused sim clock.
        age = (self.get_clock().now().nanoseconds-stamp_ns)*1e-9
        fresh = (-MAX_CLOCK_LEAD_SEC <= age <= self.max_image_age_sec
                 and time.monotonic()-started <= self.max_image_age_sec)
        if not fresh:
            dets = []
            self.detector.reset_tracking(preserve_ambiguity=True)
        out = Detection2DArray()
        out.header = msg.header
        for d in dets[:int(p('max_detections').value)]:
            det = Detection2D()
            det.header = msg.header
            det.bbox.center.position.x = d.cx
            det.bbox.center.position.y = d.cy
            det.bbox.size_x = det.bbox.size_y = d.diameter_px
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = 'balloon'
            hyp.hypothesis.score = float(d.score)
            det.results.append(hyp)
            out.detections.append(det)
        self.pub.publish(out)
        aiming = Detection2DArray(header=msg.header)
        if fresh and self.detector.backend == 'yolo_opencv':
            proposals = self.detector.last_aiming_proposals
            # One unambiguous, complete current observation. Confirmation across
            # frames belongs to the attitude-gated tracker, not a camera-static KF.
            if len(proposals) == 1:
                proposal = proposals[0]
                x, y, width, height = proposal.bbox
                observed = Detection2D(header=msg.header, id='yolo_observed')
                observed.bbox.center.position.x = x + width/2
                observed.bbox.center.position.y = y + height/2
                observed.bbox.size_x, observed.bbox.size_y = width, height
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = 'balloon'
                hyp.hypothesis.score = proposal.confidence
                observed.results.append(hyp)
                aiming.detections.append(observed)
        elif fresh and len(dets) == 1 and out.detections:
            observed = deepcopy(out.detections[0])
            observed.id = 'opencv_observed'
            aiming.detections.append(observed)
        self.aiming_pub.publish(aiming)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = BalloonDetectorNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__ == '__main__':
    main()
