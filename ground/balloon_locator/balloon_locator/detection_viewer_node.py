#!/usr/bin/env python3
"""지상 짐벌 관측 카메라(좌측) + 드론 온보드 노즈콘 카메라(우측) + 출격 승인 트리거 통합 뷰어.

조작 키 (뷰어 창 클릭 후 입력):
  - [SPACE]/[ENTER]/[y]: 유효한 좌표 송신 승인 요청
  - [c]/[ESC]: 좌표 송신 승인 취소 요청 (FC 비행 중단 명령이 아님)
"""
from collections import deque
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2DArray

from .ros_utils import image_to_bgr

PARAMS = dict(image_topic='/jol/onboard_camera/image_raw',
    detection_topic='/balloon/onboard/detections', ground_image_topic='/jol/camera/image_raw',
    ground_detection_topic='/balloon/detections', ukf_status_topic='/balloon/status',
    bridge_status_topic='/balloon/bridge_status', max_age_sec=1.0,
    simulation_mode=False, simulation_approval_file='')


class DetectionViewerNode(Node):
    def __init__(self):
        super().__init__('detection_viewer_node')
        for name, value in PARAMS.items():
            self.declare_parameter(name, value)
        self.max_age = self.get_parameter('max_age_sec').value
        if not math.isfinite(self.max_age) or self.max_age <= 0:
            raise ValueError('max_age_sec must be finite and positive')
        self.simulation_mode = bool(self.get_parameter('simulation_mode').value)
        flag_path = self.get_parameter('simulation_approval_file').value
        self.simulation_flag = Path(flag_path) if self.simulation_mode and flag_path else None

        self.detection_batches = {name: deque(maxlen=3) for name in ('ground', 'onboard')}
        self.image_headers = {}
        self._last_preview_ns = None
        self.ground_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.onboard_frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.ukf_status = {}
        self.frame_count = 0
        self.ukf_rx_count = 0
        self.ukf_hz = 0.0
        self._last_ukf_wall = None
        self.approval_requested = False
        self.cancel_requested = False
        self.bridge_status = {}
        self.t_bridge = None
        self.t_ground = self.t_onboard = None
        approval_topic = '/mission/approve_launch' if self.simulation_mode else '/balloon/launch_approved'
        self.approve_pub = self.create_publisher(Bool, approval_topic, 10)

        self.create_subscription(
            Image,
            self.get_parameter('image_topic').value,
            self._on_image, qos_profile_sensor_data)
        self.create_subscription(
            Detection2DArray,
            self.get_parameter('detection_topic').value,
            self._on_detection, 10)
        self.create_subscription(
            Image,
            self.get_parameter('ground_image_topic').value,
            self._on_ground_image, qos_profile_sensor_data)
        self.create_subscription(
            Detection2DArray,
            self.get_parameter('ground_detection_topic').value,
            self._on_ground_detection, 10)
        self.create_subscription(
            String,
            self.get_parameter('ukf_status_topic').value,
            self._on_ukf_status, 10)
        self.create_subscription(Bool, approval_topic, self._on_approve_msg, 10)
        self.create_subscription(String, self.get_parameter('bridge_status_topic').value,
                                 self._on_bridge_status, 10)
        # Keep clearing expired previews even while simulation time is paused.
        self.create_timer(0.05, self._render_dashboard,
                          clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _on_approve_msg(self, msg):
        # This is a request, never evidence that the bridge accepted or FC flew.
        self.approval_requested = bool(msg.data)
        self.cancel_requested = not msg.data

    def _on_bridge_status(self, msg):
        try:
            packet = json.loads(msg.data)
            if not isinstance(packet, dict):
                raise ValueError('bridge status must be an object')
            self.bridge_status = packet
            self.t_bridge = time.monotonic()
        except (ValueError, TypeError):
            self.bridge_status = {}
            self.t_bridge = None

    def _bridge_fresh(self):
        stamp = self.bridge_status.get('stamp')
        now = self.get_clock().now().nanoseconds * 1e-9
        return (self.t_bridge is not None and 0 <= time.monotonic() - self.t_bridge <= self.max_age
                and type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= now - stamp <= self.max_age)

    def _coordinate_ready(self):
        if not self.simulation_mode:
            return self._bridge_fresh() and self.bridge_status.get('coordinate_valid') is True
        stamp = self.ukf_status.get('measurement_stamp')
        current = self.get_clock().now().nanoseconds * 1e-9
        return (self.ukf_status.get('valid') is True and self._last_ukf_wall is not None
                and 0 <= time.monotonic() - self._last_ukf_wall <= self.max_age
                and type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= current - stamp <= self.max_age)

    def _request_approval(self, approve):
        if approve and (self.approval_requested or not self._coordinate_ready()):
            return False
        if self.simulation_flag is not None:
            try:
                if approve:
                    self.simulation_flag.write_text('approved\n')
                else:
                    self.simulation_flag.unlink(missing_ok=True)
            except OSError as exc:
                self.get_logger().error(f'Simulation approval file failed: {exc}')
                return False
        self.approve_pub.publish(Bool(data=approve))
        self.approval_requested = approve
        self.cancel_requested = not approve
        self.get_logger().info('Coordinate approval requested' if approve else
                               'Coordinate approval cancellation requested; FC flight stop is NOT confirmed')
        return True

    def _status_lines(self):
        fc_line = 'FC STATUS UNKNOWN | Flight / stop not confirmed'
        prefix = 'SIMULATION ' if self.simulation_mode else ''
        state = self.bridge_status.get('approval_state') if self._bridge_fresh() else None
        if self.simulation_mode:
            action = 'CANCEL REQUEST SENT' if self.cancel_requested else ('APPROVAL REQUEST SENT' if self.approval_requested else 'NO REQUEST')
            return prefix + action + ' | Simulation flight / stop not confirmed', fc_line + ' | SPACE: request, C/ESC: cancel request'
        if self.cancel_requested and state != 'cancelled':
            line = 'CANCEL REQUEST SENT | Awaiting bridge confirmation; FC flight stop not confirmed'
        elif self.approval_requested and state in (None, 'waiting'):
            line = 'APPROVAL REQUEST SENT | Awaiting bridge confirmation'
        elif state is not None:
            sending = 'TRANSMITTING (local send only)' if self.bridge_status.get('broadcasting') is True else 'PAUSED'
            line = f'APPROVAL {str(state).upper()} | COORDINATE BROADCAST {sending}'
        else:
            line = 'NO CURRENT BRIDGE CONFIRMATION'
        if self._bridge_fresh():
            fc = self.bridge_status.get('fc')
            if isinstance(fc, dict) and fc.get('heartbeat_fresh') is True and type(fc.get('armed')) is bool:
                armed = 'ARMED' if fc['armed'] else 'DISARMED'
                fc_line = f'FC HEARTBEAT: {armed} | Flight / stop not confirmed'
        return prefix + line, fc_line + ' | SPACE: request, C/ESC: cancel coordinate broadcast'

    def _on_detection(self, msg):
        self.detection_batches['onboard'].append((msg, time.monotonic()))

    def _on_ground_detection(self, msg):
        self.detection_batches['ground'].append((msg, time.monotonic()))

    def _on_ukf_status(self, msg):
        try:
            data = json.loads(msg.data)
            if not isinstance(data, dict):
                raise ValueError('status must be an object')
            self.ukf_status = data
            now_w = time.monotonic()
            if self._last_ukf_wall is not None and now_w > self._last_ukf_wall:
                inst_hz = 1.0 / (now_w - self._last_ukf_wall)
                self.ukf_hz = 0.8 * self.ukf_hz + 0.2 * inst_hz if self.ukf_hz > 0 else inst_hz
            self._last_ukf_wall = now_w
            if data.get('ned') is not None:
                self.ukf_rx_count += 1
        except (ValueError, TypeError):
            self.ukf_status = {}
            self._last_ukf_wall = None

    def _preview_clock_ns(self):
        now = self.get_clock().now().nanoseconds
        if self._last_preview_ns is not None and now < self._last_preview_ns:
            # Both panels belong to the same ROS clock epoch.
            self.image_headers.clear()
            self.t_ground = self.t_onboard = None
        self._last_preview_ns = now
        return now

    def _current_exposure(self, stamp, now_ns):
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        # Match the main camera display's 50 ms tolerance for clock skew.
        return stamp_ns > 0 and -50_000_000 <= now_ns - stamp_ns <= self.max_age * 1e9

    def _preview_image(self, channel, msg):
        stamp = msg.header.stamp
        if not self._current_exposure(stamp, self._preview_clock_ns()):
            return None
        previous = self.image_headers.get(channel)
        if previous and previous[0].frame_id == msg.header.frame_id:
            prior = previous[0].stamp
            if (stamp.sec, stamp.nanosec) <= (prior.sec, prior.nanosec):
                return None
        try:
            frame = image_to_bgr(msg)
        except ValueError:
            return None
        # Resize into separate storage before drawing on a native-size BGR8 frame.
        frame = cv2.resize(frame, (640, 360))
        self.image_headers[channel] = (msg.header, msg.width, msg.height)
        return frame

    def _on_ground_image(self, msg):
        g_vis = self._preview_image('ground', msg)
        if g_vis is None:
            return

        # 중앙 조준선(Crosshair) 표시
        cv2.drawMarker(g_vis, (320, 180), (140, 140, 140), cv2.MARKER_CROSS, 28, 1)

        cv2.putText(g_vis, '1. GROUND GIMBAL CAMERA',
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 230, 255), 2)

        ned = self.ukf_status.get('ned')
        sigma = self.ukf_status.get('sigma_m')
        ukf_n = self.ukf_status.get('n', 0)
        ukf_valid = self._coordinate_ready()
        if (isinstance(ned, list) and len(ned) == 3
                and all(type(v) in (int, float) and math.isfinite(v) for v in ned)
                and type(sigma) in (int, float) and math.isfinite(sigma)):
            wx, wy, wz = ned[1], ned[0], -ned[2]
            sig_str = f'{sigma:.2f}m' if sigma is not None else '?'
            tag = 'LOCKED' if ukf_valid else 'CONVERGING'
            col = (60, 255, 60) if ukf_valid else (0, 215, 255)
            cv2.putText(
                g_vis,
                f'UKF[{tag}] World=({wx:.1f}, {wy:.1f}, {wz:.1f})m | n={ukf_n} | s={sig_str}',
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)
            cv2.putText(
                g_vis,
                f'Local estimator input: {self.ukf_hz:.1f} Hz (rx={self.ukf_rx_count} pkts)',
                (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 255, 220), 1)
        else:
            cv2.putText(
                g_vis,
                f'Scanning sky sector for balloon... (n={ukf_n})',
                (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 200, 255), 1)

        self.ground_frame = g_vis
        self.t_ground = time.monotonic()

    def _on_image(self, msg):
        frame = self._preview_image('onboard', msg)
        if frame is None:
            return

        cv2.drawMarker(frame, (320, 180), (120, 120, 120), cv2.MARKER_CROSS, 24, 1)
        self.frame_count += 1
        cv2.putText(frame, '2. DRONE ONBOARD CAMERA',
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 255, 120), 2)
        self.onboard_frame = frame
        self.t_onboard = time.monotonic()
        self._render_dashboard()

    def _draw_detections(self, panel, channel, now):
        header, width, height = self.image_headers[channel]
        # A neighbouring batch may arrive out of order. Choose the newest
        # response for this exact image, including an explicitly empty one.
        batch, received = next(((msg, rx) for msg, rx in reversed(self.detection_batches[channel])
                                if msg.header == header), (None, None))
        stamp_ns = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
        matched = (batch is not None and header.frame_id
                   and stamp_ns > 0 and 0 <= now - received <= self.max_age
                   and 0 <= self.get_clock().now().nanoseconds - stamp_ns <= self.max_age * 1e9)
        sx, sy = panel.shape[1] / width, panel.shape[0] / height
        ground = channel == 'ground'
        color = (0, 255, 255) if ground else (0, 255, 0)
        count = 0
        detections = batch.detections if matched else ()
        for det in detections:
            box = det.bbox
            x, y = box.center.position.x, box.center.position.y
            if not (0 <= x < width and 0 <= y < height
                    and 0 < box.size_x <= width and 0 < box.size_y <= height):
                continue
            count += 1
            cx, cy = int(x * sx), int(y * sy)
            radius = max(4, round((box.size_x * sx + box.size_y * sy) / 4))
            cv2.circle(panel, (cx, cy), radius, color, 2)
            if ground:
                cv2.drawMarker(panel, (cx, cy), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 12, 1)
            label = 'DETECTION'
            if det.results:
                label += f' {det.results[0].hypothesis.score:.2f}'
            cv2.putText(panel, label, (max(2, cx-radius), max(16, cy-radius-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1)
        if not ground:
            summary = f'Detections={count}' if matched else 'No matching observation'
            cv2.putText(panel, f'{summary}  Frame={self.frame_count}', (10, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1)

    def _render_dashboard(self):
        ros_now = self._preview_clock_ns()
        now = time.monotonic()
        canvas = np.empty((428, 1280, 3), dtype=np.uint8)
        feeds = (('ground', self.ground_frame, self.t_ground),
                 ('onboard', self.onboard_frame, self.t_onboard))
        for index, (channel, frame, received) in enumerate(feeds):
            panel = canvas[:360, index*640:(index+1)*640]
            if (received is None or not 0 <= now - received <= self.max_age
                    or not self._current_exposure(self.image_headers[channel][0].stamp, ros_now)):
                panel.fill(0)
                cv2.putText(panel, 'IMAGE UNAVAILABLE / STALE', (30, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, .7, (180, 200, 255), 1)
            else:
                # Compose on a copy so a late match or empty result can update
                # the current overlay without modifying or rewinding the image.
                panel[:] = frame
                self._draw_detections(panel, channel, now)
        banner = canvas[360:]
        banner[:] = (45, 35, 25)
        for i, line in enumerate(self._status_lines()):
            cv2.putText(banner, line, (14, 25 + i * 27),
                        cv2.FONT_HERSHEY_SIMPLEX, .53, (200, 210, 255), 1)
        cv2.imshow('onboard', canvas)
        key = cv2.waitKey(1) & 0xFF
        if key in (32, 13, 10, ord('y'), ord('Y')):
            self._request_approval(True)
        elif key in (27, ord('c'), ord('C')):
            self._request_approval(False)


def main(args=None):
    rclpy.init(args=args)
    node = DetectionViewerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
