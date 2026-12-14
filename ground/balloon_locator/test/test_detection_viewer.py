"""Offline approval UI checks; no camera, OpenCV window, serial or FC."""
import json
from types import SimpleNamespace

import pytest
import rclpy
from rclpy.time import Time
from std_msgs.msg import Bool, String

from balloon_locator.detection_viewer_node import DetectionViewerNode


@pytest.fixture
def viewer(monkeypatch, tmp_path):
    import balloon_locator.detection_viewer_node as module
    clock = [100.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    # Even an explicitly configured stale simulation flag must not affect hardware UI.
    flag = tmp_path / 'legacy_approval'
    flag.write_text('approved\n')
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true', '-p',
                    f'simulation_approval_file:={flag}'])
    node = DetectionViewerNode()
    node.get_clock().set_ros_time_override(Time(nanoseconds=10_000_000_000))
    sent = []
    node.approve_pub = SimpleNamespace(publish=lambda msg: sent.append(msg.data))
    try:
        yield node, sent, clock, flag
    finally:
        node.destroy_node()
        rclpy.shutdown()


def status(node, **updates):
    packet = dict(stamp=10., approval_state='waiting', coordinate_valid=True,
                  broadcasting=False, fc=dict(heartbeat_fresh=False, armed=None))
    packet.update(updates)
    node._on_bridge_status(String(data=json.dumps(packet)))


def test_request_is_not_confirmed_broadcast_or_flight_and_cancel_is_false(viewer):
    node, sent, _, flag = viewer
    assert 'UNKNOWN' in node._status_lines()[1]
    assert not node._request_approval(True)
    assert not sent
    status(node)
    assert node._request_approval(True)
    assert sent == [True]
    line, fc = node._status_lines()
    assert 'REQUEST SENT' in line and 'UNKNOWN' in fc
    assert flag.read_text() == 'approved\n'
    status(node, approval_state='approved', broadcasting=True,
           fc=dict(heartbeat_fresh=True, armed=True))
    line, fc = node._status_lines()
    assert 'TRANSMITTING' in line and 'ARMED' in fc and 'not confirmed' in fc
    node._request_approval(False)
    assert sent == [True, False]
    line, _ = node._status_lines()
    assert 'CANCEL REQUEST SENT' in line
    status(node, approval_state='cancelled')
    line, _ = node._status_lines()
    assert 'CANCELLED' in line and 'PAUSED' in line


def test_stale_malformed_bridge_status_cannot_enable_or_claim_state(viewer):
    node, sent, clock, _ = viewer
    status(node, approval_state='approved', broadcasting=True, fc=dict(heartbeat_fresh=True, armed=False))
    clock[0] += 2.
    assert not node._request_approval(True)
    assert 'UNKNOWN' in node._status_lines()[1]
    node._on_bridge_status(String(data='[]'))
    assert not node._request_approval(True)
    assert not sent


def test_approval_bool_means_request_only_and_restart_does_not_reuse_flag(viewer):
    node, _, _, _ = viewer
    node._on_approve_msg(Bool(data=True))
    line, fc = node._status_lines()
    assert 'REQUEST' in line and 'UNKNOWN' in fc
    node._on_approve_msg(Bool(data=False))
    assert not node.approval_requested
    assert not node.simulation_mode
    assert 'TRANSMITTING' not in node._status_lines()[0]


def test_viewer_restart_does_not_reuse_approval_request_or_flag(viewer):
    node, _, _, _ = viewer
    node._on_approve_msg(Bool(data=True))
    restarted = DetectionViewerNode()
    try:
        assert not restarted.approval_requested
        assert not restarted._coordinate_ready()
        assert 'NO CURRENT BRIDGE' in restarted._status_lines()[0]
    finally:
        restarted.destroy_node()


def test_explicit_simulation_topic_does_not_publish_hardware_approval():
    rclpy.init(args=['--ros-args', '-p', 'simulation_mode:=true', '-p', 'use_sim_time:=true'])
    node = DetectionViewerNode()
    try:
        assert node.approve_pub.topic_name == '/mission/approve_launch'
        assert node.simulation_mode
        assert node.simulation_flag is None
        assert 'SIMULATION' in node._status_lines()[0]
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def preview(viewer, monkeypatch):
    import cv2
    from sensor_msgs.msg import Image

    node, _, clock, _ = viewer
    pixels = []
    monkeypatch.setattr(cv2, 'imshow', lambda _, canvas: pixels.append(
        (canvas[290, 120, 0], canvas[290, 760, 0])))
    monkeypatch.setattr(cv2, 'waitKey', lambda _: -1)

    def send(channel, stamp_ns, value, *, malformed=False):
        image = Image(height=2, width=2, step=6, encoding='bgr8',
                      data=bytes([value]) * (11 if malformed else 12))
        image.header.frame_id = channel
        image.header.stamp = Time(nanoseconds=stamp_ns).to_msg()
        (node._on_ground_image if channel == 'ground' else node._on_image)(image)

    def display(*, refresh=True):
        if refresh:
            node._render_dashboard()
        return pixels[-1]

    return node, clock, send, display


def test_preview_titles_do_not_claim_unreported_optics(preview, monkeypatch):
    import cv2
    _, _, send, _ = preview
    labels = []
    monkeypatch.setattr(cv2, 'putText', lambda img, text, *args: labels.append(text))
    for channel in ('ground', 'onboard'):
        send(channel, 10_000_000_000, 100)
    assert '1. GROUND GIMBAL CAMERA' in labels
    assert '2. DRONE ONBOARD CAMERA' in labels


@pytest.mark.parametrize('channel,index', [('ground', 0), ('onboard', 1)])
def test_preview_cannot_rewind_or_refresh_from_replay(preview, channel, index):
    node, clock, send, display = preview
    stamp = 10_000_000_000
    send(channel, stamp - 2_000_000_000, 80)
    send(channel, stamp + 1_000_000_000, 90)
    assert display()[index] == 0
    send(channel, stamp - 1, 100)
    send(channel, stamp, 110, malformed=True)
    assert display()[index] == 100
    send(channel, stamp, 120)
    clock[0] += .6
    send(channel, stamp - 1, 130)
    send(channel, stamp, 140)
    assert display()[index] == 120
    clock[0] += .5
    assert display()[index] == 0
    send(channel, stamp, 150)
    assert display()[index] == 0
    assert node.frame_count == (2 if index else 0)


def test_preview_timer_expires_both_feeds_while_ros_time_is_paused(preview):
    node, clock, send, display = preview
    stamp = node.get_clock().now().nanoseconds
    send('ground', stamp, 100)
    send('onboard', stamp, 120)
    # Exclude a pending tick from the fixture's initial ROS clock jump.
    next(timer for timer in node.timers if timer.callback == node._render_dashboard).reset()
    assert display(refresh=False) == (100, 120)
    clock[0] += node.max_age + .1
    for _ in range(4):
        rclpy.spin_once(node, timeout_sec=.1)
        if display(refresh=False) == (0, 0):
            break
    assert node.get_clock().now().nanoseconds == stamp
    assert display(refresh=False) == (0, 0)


def test_preview_clock_jump_expires_both_feeds_and_allows_restart(preview):
    node, _, send, display = preview
    send('ground', 9_800_000_000, 100)
    send('onboard', 9_800_000_000, 120)
    assert display() == (100, 120)
    node.get_clock().set_ros_time_override(Time(nanoseconds=9_900_000_000))
    assert display() == (0, 0)
    send('onboard', 9_700_000_000, 130)
    send('ground', 9_700_000_000, 110)
    assert display() == (110, 130)
    node.get_clock().set_ros_time_override(Time(seconds=11))
    assert display() == (0, 0)
    send('ground', 11_000_000_000, 140)
    node.get_clock().set_ros_time_override(Time(seconds=1))
    send('onboard', 1_000_000_000, 160)
    assert display() == (0, 160)


@pytest.mark.parametrize('channel', ['ground', 'onboard'])
@pytest.mark.parametrize('order', ['image_first', 'detections_first'])
def test_overlay_only_on_corresponding_camera_exposure(viewer, monkeypatch, channel, order):
    import cv2
    import numpy as np
    from sensor_msgs.msg import Image
    from vision_msgs.msg import Detection2D, Detection2DArray

    node, sent, clock, _ = viewer
    shown = []
    monkeypatch.setattr(cv2, 'imshow', lambda _, canvas: shown.append(canvas.copy()))
    monkeypatch.setattr(cv2, 'waitKey', lambda _: -1)
    node.get_clock().set_ros_time_override(Time(seconds=11))
    image = Image(height=360, width=640, step=1920, encoding='bgr8', data=bytes(360*1920))
    image.header.frame_id = channel + '_optical'
    image.header.stamp.sec = 11
    det = Detection2D()
    det.bbox.center.position.x, det.bbox.center.position.y = 160., 120.
    det.bbox.size_x = det.bbox.size_y = 20.
    batch = Detection2DArray(detections=[det])
    batch.header.frame_id = image.header.frame_id
    batch.header.stamp.sec = 11
    receive_image = node._on_ground_image if channel == 'ground' else node._on_image
    receive_detection = node._on_ground_detection if channel == 'ground' else node._on_detection
    offset = 0 if channel == 'ground' else 640

    def marked():
        node._render_dashboard()
        return np.any(shown[-1][110:135, offset+146:offset+176, 1])

    if order == 'image_first':
        receive_image(image)
        assert not marked()
        receive_detection(batch)
    else:
        receive_detection(batch)
        receive_image(image)
    assert marked()
    assert not any(image.data), 'drawing must not modify the acquired BGR8 buffer'

    # A late result from the previous exposure cannot erase a current mark.
    old = Detection2DArray(detections=[det])
    old.header.frame_id = image.header.frame_id
    old.header.stamp.sec = 10
    receive_detection(old)
    assert marked()

    # An explicit empty result for the displayed image clears a painted box.
    empty = Detection2DArray(header=image.header)
    receive_detection(empty)
    assert not marked()
    for stamp, nsec, camera in [(1, 0, image.header.frame_id), (11, 1, image.header.frame_id),
                                 (11, 0, 'other_camera'), (11, 0, '')]:
        mismatch = Detection2DArray(detections=[det])
        mismatch.header.stamp.sec = stamp
        mismatch.header.stamp.nanosec = nsec
        mismatch.header.frame_id = camera
        receive_detection(mismatch)
        assert not marked()
    receive_detection(batch)
    assert marked()
    newer = Image(height=360, width=640, step=1920, encoding='bgr8', data=bytes(360*1920))
    newer.header.frame_id = image.header.frame_id
    newer.header.stamp.sec = 11
    newer.header.stamp.nanosec = 1
    receive_image(newer)
    assert not marked()
    receive_detection(batch)
    assert not marked(), 'a late detection cannot rewind the displayed image'
    clock[0] += node.max_age + .1
    receive_image(image)
    assert not marked(), 'a repeated timestamp must not revive an expired detection'
    assert not sent
