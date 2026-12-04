"""Real ROS topic/executor integration; synthetic pixels and an in-memory SDK peer.

This checks station wiring and local command generation, never a physical camera,
networked gimbal, measured calibration, flight controller or motion response.
"""
from collections import deque
import json
import struct
import time
from types import SimpleNamespace

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, Vector3, Vector3Stamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from balloon_locator import siyi_gimbal_node as driver_module
from balloon_locator import siyi_protocol as sp
from balloon_locator.balloon_detector_node import BalloonDetectorNode
from balloon_locator.balloon_locator_node import BalloonLocatorNode
from balloon_locator.gimbal_tracker_node import GimbalTrackerNode
from balloon_locator.ros_utils import bgr_to_image


class MemoryPeer:
    """Reply to real encoded requests without constructing any UDP socket."""
    def __init__(self):
        self.sent = []
        self.queued = deque()
        self.telemetry = False
        self.sequence = 1000
        self.closed = False

    def setblocking(self, _):
        pass

    def sendto(self, packet, peer):
        frame = sp.parse_frame(packet)
        self.sent.append((time.monotonic(), frame))
        if self.telemetry and frame.cmd_id in (sp.CMD_ATTITUDE, sp.CMD_CURRENT_ZOOM):
            data = bytes(12) if frame.cmd_id == sp.CMD_ATTITUDE else bytes((1, 0))
            self.sequence += 1
            reply = bytearray(sp.build_frame(frame.cmd_id, data, self.sequence))
            reply[2] = 2
            reply[-2:] = struct.pack('<H', sp.crc16_xmodem(reply[:-2]))
            self.queued.append((bytes(reply), peer))
        return len(packet)

    def recvfrom(self, _):
        if self.queued:
            return self.queued.popleft()
        raise BlockingIOError

    def close(self):
        self.closed = True

    def rotations(self, since=0.):
        return [(stamp, struct.unpack('<bb', frame.data)) for stamp, frame in self.sent
                if stamp >= since and frame.cmd_id == sp.CMD_ROTATE]


def test_station_topics_confirm_target_gate_coordinates_and_stop_on_sensor_loss(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_DOMAIN_ID', '195')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path / 'ros'))
    peers = []

    def socket_factory(*_):
        peer = MemoryPeer()
        peers.append(peer)
        return peer

    # Replace only this driver's socket module, leaving ROS transport untouched.
    monkeypatch.setattr(driver_module, 'socket', SimpleNamespace(
        AF_INET=2, SOCK_DGRAM=2, socket=socket_factory))
    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    nodes = []

    def add(node):
        nodes.append(node)
        executor.add_node(node)
        return node

    try:
        probe = add(Node('station_pipeline_probe'))
        image_pub = probe.create_publisher(Image, '/camera/image_raw', 10)
        info_pub = probe.create_publisher(CameraInfo, '/camera/camera_info', 10)
        detections, attitudes, commands, positions, statuses = [], [], [], [], []
        probe.create_subscription(Detection2DArray, '/balloon/detections', detections.append, 10)
        probe.create_subscription(Vector3Stamped, '/gimbal/attitude', attitudes.append, 10)
        probe.create_subscription(Vector3, '/gimbal/cmd_rate', commands.append, 10)
        probe.create_subscription(PointStamped, '/balloon/position_ned', positions.append, 10)
        probe.create_subscription(String, '/balloon/status',
                                  lambda msg: statuses.append(json.loads(msg.data)), 10)
        detector = add(BalloonDetectorNode())
        tracker = add(GimbalTrackerNode(parameter_overrides=[
            Parameter('image_width', value=640.), Parameter('image_height', value=480.),
            Parameter('require_attitude', value=True), Parameter('enable_search', value=False),
            Parameter('lock_confirm_frames', value=3),
            Parameter('lost_timeout_sec', value=.25), Parameter('attitude_timeout_sec', value=.25)]))
        locator = add(BalloonLocatorNode())
        disabled = add(driver_module.SiyiGimbalNode(parameter_overrides=[Parameter('ip', value='127.0.0.1')]))
        active = add(driver_module.SiyiGimbalNode(
            cli_args=['--ros-args', '-r', '__node:=station_enabled_driver'],
            parameter_overrides=[Parameter('enable_control', value=True),
                                 Parameter('ip', value='127.0.0.1'), Parameter('cmd_timeout_sec', value=.2)]))
        disabled_peer, active_peer = peers
        active_peer.telemetry = True
        assert not disabled.enable_control and active.enable_control

        def pump(duration=0., until=None, publish=None):
            deadline = time.monotonic() + duration
            next_image = 0.
            while time.monotonic() < deadline:
                if publish is not None and time.monotonic() >= next_image:
                    publish()
                    next_image = time.monotonic() + .07
                executor.spin_once(timeout_sec=.01)
                if until is not None and until():
                    return
            if until is not None:
                assert until(), f'pipeline timeout; latest status: {statuses[-1:]}'

        pump(3., until=lambda: image_pub.get_subscription_count() >= 1
             and info_pub.get_subscription_count() >= 1 and detector.pub.get_subscription_count() >= 3
             and tracker.pub.get_subscription_count() >= 3 and len(attitudes) >= 2)
        image = np.full((480, 640, 3), (200, 140, 60), dtype=np.uint8)
        cv2.circle(image, (336, 240), 20, (0, 0, 220), -1)
        source_stamps = set()

        def publish_frame(with_info=False):
            stamp = probe.get_clock().now().to_msg()
            source_stamps.add((stamp.sec, stamp.nanosec))
            if with_info:
                # Deliberately synthetic fixture, never an A8/webcam calibration.
                info = CameraInfo(width=640, height=480, distortion_model='plumb_bob',
                    k=[1000., 0., 320., 0., 1000., 240., 0., 0., 1.], d=[0.] * 5,
                    r=np.eye(3).ravel().tolist(),
                    p=[1000., 0., 320., 0., 0., 1000., 240., 0., 0., 0., 1., 0.])
                info.header.stamp, info.header.frame_id = stamp, 'synthetic_optical'
                info_pub.publish(info)
            image_pub.publish(bgr_to_image(image, stamp, 'synthetic_optical'))
            return stamp

        # Actual detector messages, not injected boxes, must confirm three frames.
        for index in range(3):
            stamp = publish_frame()
            pump(.2, until=lambda: any(d.header.stamp == stamp for d in detections))
            pump(.065)
            assert detections[-1].detections
            if index < 2:
                assert not any(rate != (0, 0) for _, rate in active_peer.rotations())
        pump(.3, until=lambda: any(rate != (0, 0) for _, rate in active_peer.rotations()))
        assert commands and any(msg.x > 0 for msg in commands)
        assert not positions
        assert statuses[-1]['reason'] == 'calibration_not_confirmed'

        # A confirmation flag alone cannot replace a matching CameraInfo.
        assert locator.set_parameters([Parameter('calibration_valid', value=True)])[0].successful
        pump(.3, publish=publish_frame)
        assert not positions and statuses[-1]['valid'] is False
        pump(2., until=lambda: bool(positions), publish=lambda: publish_frame(True))
        point = positions[-1]
        point_ns = point.header.stamp.sec * 1_000_000_000 + point.header.stamp.nanosec
        # Locator stores float seconds; retain source association within its 1us tolerance.
        assert min(abs(point_ns - sec * 1_000_000_000 - ns) for sec, ns in source_stamps) <= 1000
        assert point.header.frame_id == 'local_ned'
        assert 7. < point.point.x < 8. and 0.08 < point.point.y < .16
        assert abs(point.point.z) < .05
        assert statuses[-1]['ground_truth_used'] is False

        # Fresh ACKs continue, but loss of image publications must stop rotation.
        stopped_images = time.monotonic()
        pump(.7, until=lambda: any(rate == (0, 0) for _, rate in active_peer.rotations(stopped_images)))
        pump(.1)
        assert active_peer.rotations()[-1][1] == (0, 0)

        resumed = time.monotonic()
        pump(1., until=lambda: any(rate != (0, 0) for _, rate in active_peer.rotations(resumed)),
             publish=lambda: publish_frame(True))
        active_peer.telemetry = False
        active_peer.queued.clear()
        stopped_attitude = time.monotonic()
        before = len(detections)
        pump(.7, until=lambda: any(rate == (0, 0) for _, rate in active_peer.rotations(stopped_attitude)),
             publish=lambda: publish_frame(True))
        pump(.1, publish=lambda: publish_frame(True))
        assert len(detections) > before and active_peer.rotations()[-1][1] == (0, 0)
        assert not any(frame.cmd_id in driver_module.MOTION_COMMANDS
                       for _, frame in disabled_peer.sent)
    finally:
        executor.shutdown()
        for node in reversed(nodes):
            if isinstance(node, driver_module.SiyiGimbalNode):
                node._send(sp.CMD_ROTATE, sp.encode_rotate(0, 0))
                node.sock.close()
            node.destroy_node()
        rclpy.shutdown()
    assert all(peer.closed for peer in peers)


def test_tiny_yolo_aiming_topics_confirm_and_stop_without_metric_or_udp(monkeypatch, tmp_path):
    """Exercise actual ROS callbacks/SDK encoding, with model boxes and UDP mocked."""
    from balloon_locator import balloon_detector_node as detector_module
    from balloon_locator.detector_backend import DetectionPipeline
    from vision_msgs.msg import Detection2D

    monkeypatch.setenv('ROS_DOMAIN_ID', '196')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path / 'ros'))
    peer = MemoryPeer()
    peer.telemetry = True
    monkeypatch.setattr(driver_module, 'socket', SimpleNamespace(
        AF_INET=2, SOCK_DGRAM=2, socket=lambda *_: peer))

    class Tensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        def cpu(self):
            return self

        def numpy(self):
            return self.values

    class ProposalModel:
        names, task = {0: 'balloon'}, 'detect'
        boxes, confidence = [[476., 196., 484., 204.]], .9

        def predict(self, **kwargs):
            boxes = SimpleNamespace(xyxy=Tensor(np.asarray(self.boxes).reshape(-1, 4)),
                conf=Tensor([self.confidence]*len(self.boxes)), cls=Tensor([0.]*len(self.boxes)))
            boxes.cpu = lambda: boxes
            return [SimpleNamespace(boxes=boxes, orig_shape=kwargs['source'].shape[:2])]

    weights = tmp_path / 'injected.pt'
    weights.write_bytes(b'injected model fixture, never loaded')
    model = ProposalModel()
    monkeypatch.setattr(detector_module, 'DetectionPipeline',
        lambda *args, **kwargs: DetectionPipeline(*args, **kwargs, model_factory=lambda _: model))
    rclpy.init(args=[])
    executor, nodes = SingleThreadedExecutor(), []

    def add(node):
        nodes.append(node)
        executor.add_node(node)
        return node

    try:
        probe = add(Node('tiny_aiming_pipeline_probe'))
        image_pub = probe.create_publisher(Image, '/camera/image_raw', 10)
        info_pub = probe.create_publisher(CameraInfo, '/camera/camera_info', 10)
        injected_aim_pub = probe.create_publisher(Detection2DArray, '/balloon/aiming_target', 10)
        metrics, aiming, attitudes, positions = [], [], [], []
        probe.create_subscription(Detection2DArray, '/balloon/detections', metrics.append, 10)
        probe.create_subscription(Detection2DArray, '/balloon/aiming_target', aiming.append, 10)
        probe.create_subscription(Vector3Stamped, '/gimbal/attitude', attitudes.append, 10)
        probe.create_subscription(PointStamped, '/balloon/position_ned', positions.append, 10)
        detector = add(BalloonDetectorNode(parameter_overrides=[
            Parameter('detector_backend', value='yolo_opencv'),
            Parameter('yolo_model_path', value=str(weights)), Parameter('yolo_class_id', value=0),
            Parameter('yolo_color_candidate_rois', value=False),
            Parameter('min_diameter_px', value=24.), Parameter('process_scale', value=1.)]))
        tracker = add(GimbalTrackerNode(parameter_overrides=[
            Parameter('detections_topic', value='/balloon/aiming_target'),
            Parameter('image_width', value=640.), Parameter('image_height', value=480.),
            Parameter('require_attitude', value=True), Parameter('lock_confirm_frames', value=3),
            Parameter('lost_timeout_sec', value=.25), Parameter('attitude_timeout_sec', value=.25)]))
        locator = add(BalloonLocatorNode())
        assert locator.set_parameters([Parameter('calibration_valid', value=True)])[0].successful
        driver = add(driver_module.SiyiGimbalNode(parameter_overrides=[
            Parameter('enable_control', value=True), Parameter('ip', value='127.0.0.1'),
            Parameter('cmd_timeout_sec', value=.2)]))
        for name in ('image_topic', 'detections_topic', 'aiming_topic'):
            assert not detector.set_parameters([Parameter(name, value='/changed')])[0].successful
        assert not tracker.set_parameters([Parameter('detections_topic', value='/changed')])[0].successful

        def pump(duration, until=None, publish=None):
            deadline, next_frame = time.monotonic()+duration, 0.
            while time.monotonic() < deadline:
                if publish is not None and time.monotonic() >= next_frame:
                    publish()
                    next_frame = time.monotonic()+.07
                executor.spin_once(timeout_sec=.01)
                if until is not None and until():
                    return
            if until is not None:
                assert until(), f'aiming pipeline timeout: metric={len(metrics)}, aiming={len(aiming)}'

        pump(3., until=lambda: image_pub.get_subscription_count() >= 1
             and detector.pub.get_subscription_count() >= 2
             and detector.aiming_pub.get_subscription_count() >= 2
             and tracker.pub.get_subscription_count() >= 1 and len(attitudes) >= 2)
        pixels = np.zeros((480, 640, 3), np.uint8)
        cv2.circle(pixels, (480, 200), 4, (0, 0, 255), -1)
        cv2.circle(pixels, (400, 200), 4, (0, 0, 255), -1)  # Second eligible colour in ambiguity test.

        def publish_frame(stale=False):
            clock = probe.get_clock().now()
            stamp = clock.to_msg()
            if stale:
                stamp.sec -= 2
            info = CameraInfo(width=640, height=480, distortion_model='plumb_bob',
                k=[1000., 0., 320., 0., 1000., 240., 0., 0., 1.], d=[0.]*5,
                r=np.eye(3).ravel().tolist(),
                p=[1000., 0., 320., 0., 0., 1000., 240., 0., 0., 0., 1., 0.])
            info.header.stamp, info.header.frame_id = stamp, 'synthetic_optical'
            info_pub.publish(info)
            image_pub.publish(bgr_to_image(pixels, stamp, 'synthetic_optical'))
            return stamp

        def acquire():
            model.boxes, model.confidence = [[476., 196., 484., 204.]], .9
            since = time.monotonic()
            for index in range(3):
                stamp = publish_frame()
                pump(.2, until=lambda: any(m.header.stamp == stamp for m in aiming))
                pump(.015)
                observed = aiming[-1].detections
                assert len(observed) == 1 and observed[0].id == 'yolo_observed'
                assert observed[0].bbox.size_x == observed[0].bbox.size_y == 8.
                if index < 2:
                    assert not any(rate != (0, 0) for _, rate in peer.rotations(since))
            pump(.2, until=lambda: any(rate != (0, 0) for _, rate in peer.rotations(since)))
            assert tracker.locked

        # No metric circle is large enough, but three fresh observed centres aim.
        acquire()
        assert metrics and all(not msg.detections for msg in metrics) and not positions
        for fault in ('missing', 'ambiguous', 'partial', 'weak', 'predicted', 'stale'):
            since = time.monotonic()
            if fault == 'predicted':
                msg = Detection2DArray()
                msg.header.stamp = probe.get_clock().now().to_msg()
                det = Detection2D(id='yolo_predicted')
                det.bbox.center.position.x, det.bbox.center.position.y = 480., 200.
                msg.detections.append(det)
                injected_aim_pub.publish(msg)
            elif fault == 'stale':
                publish_frame(stale=True)
            else:
                if fault == 'missing':
                    model.boxes = []
                elif fault == 'ambiguous':
                    model.boxes.append([396., 196., 404., 204.])
                elif fault == 'partial':
                    model.boxes = [[0., 196., 8., 204.]]
                else:
                    model.confidence = .2
                stamp = publish_frame()
                pump(.2, until=lambda: any(m.header.stamp == stamp for m in aiming))
                assert aiming[-1].detections == []
            pump(.7, until=lambda: any(rate == (0, 0) for _, rate in peer.rotations(since)))
            assert not tracker.locked
            acquire()

        # Image observations stay fresh while actual decoded attitude replies stop.
        peer.telemetry = False
        peer.queued.clear()
        before, since = len(aiming), time.monotonic()
        pump(.7, until=lambda: any(rate == (0, 0) for _, rate in peer.rotations(since)),
             publish=publish_frame)
        pump(.1, publish=publish_frame)
        assert len(aiming) > before and peer.rotations()[-1][1] == (0, 0)
        assert not tracker.locked
        assert all(not msg.detections for msg in metrics) and not positions
        assert all(frame.cmd_id in (sp.CMD_ATTITUDE, sp.CMD_CURRENT_ZOOM, sp.CMD_ROTATE)
                   for _, frame in peer.sent)
    finally:
        executor.shutdown()
        for node in reversed(nodes):
            if isinstance(node, driver_module.SiyiGimbalNode):
                node._send(sp.CMD_ROTATE, sp.encode_rotate(0, 0))
                node.sock.close()
            node.destroy_node()
        rclpy.shutdown()
    assert peer.closed
