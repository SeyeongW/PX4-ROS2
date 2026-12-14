"""Offscreen passive views: concurrent feeds, raw fallback and honest freshness."""
import json
import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
import rclpy
from PyQt5 import QtCore, QtWidgets
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String

from balloon_locator.camera_display import camera_dashboard, camera_node
from balloon_locator.stl_runtime import aircraft_dashboard, aircraft_experiment_node
from jol_perception.experiment_ui import Dashboard, ExperimentNode


@pytest.fixture
def screen():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rclpy.init(args=['--ros-args', '-p', 'use_sim_time:=true', '-p', 'static_flight_mode:=true'])
    node = camera_node(aircraft_experiment_node(ExperimentNode))()
    node.get_clock().set_ros_time_override(Time(seconds=10))
    window = camera_dashboard(aircraft_dashboard(Dashboard))(node, start_timer=False)
    window.show()
    app.processEvents()
    try:
        yield node, window
    finally:
        window.close()
        # Offscreen tests have no app.exec() loop to release the Qt canvas.
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(window, QtCore.QEvent.DeferredDelete)
        node.destroy_node()
        rclpy.shutdown()


def frame(value=100, stamp=10):
    image = Image()
    image.header.stamp = Time(seconds=stamp).to_msg()
    image.width, image.height = 40, 30
    image.encoding, image.step = 'rgb8', 120
    image.data = bytes([value] * 3600)
    return image


def test_ros_pump_skips_idle_polls_but_drains_next_batch(screen, monkeypatch):
    from rclpy.executors import SingleThreadedExecutor, TimeoutException
    node, window = screen
    polls, events = [], []

    def callback():
        events.append('callback')

    callback.exception = lambda: None

    def next_ready(self, timeout_sec):
        assert timeout_sec == 0.
        polls.append(None)
        if len(polls) in (1, 3):
            return callback, None, node
        raise TimeoutException()

    monkeypatch.setattr(SingleThreadedExecutor, 'wait_for_ready_callbacks', next_ready)
    monkeypatch.setattr(node, 'poll_command', lambda: events.append('poll'))
    window.pump_ros()
    assert events == ['callback', 'callback', 'poll']
    assert len(polls) == 5
    window.pump_ros()
    assert len(polls) == 6
    assert events[-2:] == ['poll', 'poll']


def test_both_camera_panels_refresh_during_ros_pump(screen, monkeypatch):
    node, window = screen
    ground, onboard = frame(130), frame(70)
    messages = iter((ground, onboard))

    def dispatch(**kwargs):
        for msg in messages:
            if msg is ground:
                node.receive_image(msg)
            else:
                node.receive_onboard_image('raw', msg)

    monkeypatch.setattr(window.executor, 'spin_once', dispatch)
    window.pump_ros()
    assert window.rendered_image is ground
    assert window.onboard_panel.message is onboard
    monkeypatch.setattr(window.onboard_panel, 'update_feed', lambda *args: pytest.fail('중복 갱신'))
    window.pump_ros()


def test_both_cameras_and_existing_controls_are_visible_without_lock(screen):
    node, window = screen
    node.receive_image(frame())
    raw = frame(200)
    node.receive_onboard_image('raw', raw)
    window.refresh()
    assert window.camera_label.pixmap() is not None
    assert window.onboard_panel.image.pixmap() is not None
    assert window.camera_label.isVisible() and window.onboard_panel.isVisible()
    assert window.flight_3d.isVisible()
    assert {'static_lock', 'static_preview', 'static_launch', 'static_abort'} <= window.static_buttons.keys()
    assert '원본 영상' in window.onboard_panel.summary.text()
    assert '검출 주석 대기' not in window.onboard_panel.summary.text()
    assert '영상 모니터 전용' in window.onboard_panel.summary.text()
    assert '검출 상태 미확인' in window.onboard_panel.summary.text()
    # Repainting retains the original message reference; callbacks have no copies/queues.
    original_key = window.onboard_panel.image.pixmap().cacheKey()
    window.refresh()
    assert window.onboard_panel.message is raw
    assert window.onboard_panel.image.pixmap().cacheKey() == original_key
    window.onboard_panel.image.setFixedSize(320, 240)
    window.refresh()
    assert window.onboard_panel.image.pixmap().width() == 320
    assert len(node.onboard_frames) == 1


@pytest.mark.parametrize('detected,label', [(False, '풍선 미검출'), (True, '풍선 후보 검출')])
def test_fresh_annotated_is_preferred_and_stale_annotation_falls_back_to_raw(screen, detected, label):
    node, window = screen
    raw, annotated = frame(100), frame(200)
    node.receive_onboard_image('raw', raw)
    node.receive_onboard_image('annotated', annotated)
    node.receive_onboard_observation(String(data=json.dumps(dict(
        observation_stamp=10., frame_fresh=True, detected=detected))))
    window.refresh()
    assert window.onboard_panel.message is annotated
    assert label in window.onboard_panel.summary.text()
    node.onboard_frames['annotated'] = (annotated, time.monotonic_ns() - 3_000_000_000)
    window.refresh()
    assert window.onboard_panel.message is raw
    assert '검출 상태 미확인' in window.onboard_panel.summary.text()


def test_live_raw_video_wins_when_annotation_processing_lags(screen):
    node, window = screen
    raw, annotated = frame(100), frame(200, stamp=9.5)
    node.receive_onboard_image('raw', raw)
    node.receive_onboard_image('annotated', annotated)
    window.refresh()
    assert window.onboard_panel.message is raw


@pytest.mark.parametrize('source', ['ground', 'raw', 'annotated'])
def test_simulation_preview_rejects_replays_but_accepts_clock_reset(screen, source):
    node, window = screen

    def receive(msg):
        if source == 'ground':
            node.receive_image(msg)
        else:
            node.receive_onboard_image(source, msg)

    def shown():
        window.refresh()
        return window.camera_label.pixmap() if source == 'ground' else window.onboard_panel.image.pixmap()

    receive(frame(150))
    broken = frame(80)
    broken.step = 1
    receive(broken)
    assert shown().toImage().pixelColor(1, 1).red() == 150
    receive(frame(20, 9.9))
    assert shown().toImage().pixelColor(1, 1).red() == 150
    if source == 'ground':
        node.received['image'] -= 3_000_000_000
    else:
        msg, received = node.onboard_frames[source]
        node.onboard_frames[source] = (msg, received - 3_000_000_000)
    receive(frame(40))
    assert shown() is None
    node.get_clock().set_ros_time_override(Time(seconds=1))
    receive(frame(80, 1))
    assert shown().toImage().pixelColor(1, 1).red() == 80


def test_malformed_feed_cannot_hide_valid_other_feed(screen):
    node, window = screen
    good = frame(150, 9.6)
    broken = frame(220)
    broken.data = b''
    node.receive_onboard_image('raw', good)
    node.receive_onboard_image('annotated', broken)
    window.refresh()
    assert window.onboard_panel.message is good
    assert '원본 영상' in window.onboard_panel.summary.text()
    node.receive_onboard_image('raw', broken)
    node.receive_onboard_image('annotated', frame(210))
    window.refresh()
    assert window.onboard_panel.image.pixmap().toImage().pixelColor(1, 1).red() == 210
    node.get_clock().set_ros_time_override(Time(seconds=11))
    malformed = frame(75, 11)
    malformed.step = 1
    node.receive_onboard_image('raw', malformed)
    window.refresh()
    assert window.onboard_panel.image.pixmap().toImage().pixelColor(1, 1).red() == 210


@pytest.mark.parametrize('bad_status', [
    {'observation_stamp': 9., 'frame_fresh': True, 'detected': True},
    {'observation_stamp': 10., 'frame_fresh': False, 'detected': True},
    {'observation_stamp': True, 'frame_fresh': True, 'detected': True},
    {'observation_stamp': 10**400, 'frame_fresh': True, 'detected': True},
    [],
])
def test_unmatched_or_invalid_diagnostic_never_claims_a_current_detection(screen, bad_status):
    node, window = screen
    node.receive_onboard_image('annotated', frame())
    node.receive_onboard_observation(String(data=json.dumps(bad_status)))
    window.refresh()
    assert '검출 상태 미확인' in window.onboard_panel.summary.text()


def test_unrepresentable_coordinates_do_not_interrupt_the_next_display(screen):
    node, window = screen
    packet = dict(stamp=10., valid=True, ned=[1, 2, 10**400], raw_ned=[1, 2, 3])
    node.receive_coordinate_status('observation', String(data=json.dumps(packet)))
    node.receive_coordinate_status('lock', String(data=json.dumps(dict(stamp=10., target_drift_m=-(10**400)))))
    window.refresh()
    text = window.coordinate_summary.text()
    assert '필터 관측 NED: 미제공' in text and '고정점 편차: 미제공' in text
    assert '유효하지 않은 후보' in text
    assert '원시 관측 NED: 1.000, 2.000, 3.000 m' in text
    packet['ned'] = [4, 5, 6]
    node.receive_coordinate_status('observation', String(data=json.dumps(packet)))
    window.refresh()
    assert '필터 관측 NED: 4.000, 5.000, 6.000 m' in window.coordinate_summary.text()


def test_malformed_ground_frame_does_not_light_up_video_badges(screen):
    node, window = screen
    status = dict(stamp=10., simulation_only=True, phase='detecting', coordinate_valid=True,
                  target_world=[0., 1., 2.], locked=False, plan_ready=False,
                  controller_ready=False, can_launch=False)
    node.receive_packet('static_status', String(data=json.dumps(status)))
    node.receive_packet('static_estimate', String(data=json.dumps(dict(stamp=10., valid=True))))
    broken = frame()
    broken.step = 1
    node.receive_image(broken)
    window.refresh()
    assert window.camera_label.pixmap() is None
    assert '형식 오류' in window.camera_summary.text()
    for key in ('image', 'camera'):
        assert window.health_labels[key].property('tone') != 'good'
    node.receive_image(frame())
    window.refresh()
    assert window.camera_label.pixmap() is not None
    for key in ('image', 'camera'):
        assert window.health_labels[key].property('tone') == 'good'


def test_expired_preview_drops_cached_pixels_without_repainting_until_recovery(screen, monkeypatch):
    node, window = screen
    node.receive_image(frame())
    window.refresh()
    assert window.pixmap and window._preview_scaled
    node.received['image'] -= 3_000_000_000
    with monkeypatch.context() as check:
        check.setattr(window.camera_label, 'setPixmap', lambda _: pytest.fail('redrew expired frame'))
        window.refresh()
        window.refresh()
    assert window.rendered_image is window.pixmap is window._preview_scaled is None
    assert window.rendered_received_ns is None
    assert '과거' in window.camera_label.text()
    node.get_clock().set_ros_time_override(Time(seconds=11))
    latest = frame(220, stamp=11)
    node.receive_image(latest)
    window.refresh()
    assert window.rendered_image is latest
    assert window.camera_label.pixmap().toImage().pixelColor(1, 1).red() == 220


def test_exposure_or_receipt_staleness_hides_both_frozen_images(screen):
    node, window = screen
    node.receive_image(frame())
    node.receive_onboard_image('raw', frame())
    window.refresh()
    # Paused ROS time must not keep a dead stream apparently live.
    node.received['image'] -= 3_000_000_000
    message, received = node.onboard_frames['raw']
    node.onboard_frames['raw'] = (message, received - 3_000_000_000)
    window.refresh()
    assert window.camera_label.pixmap() is None
    assert window.onboard_panel.image.pixmap() is None
    assert '과거' in window.onboard_panel.image.text()
    # Newly received old exposures remain stale too.
    node.receive_onboard_image('raw', frame(stamp=7))
    window.refresh()
    assert window.onboard_panel.image.pixmap() is None


def test_clock_reset_and_invalid_image_clear_previous_view(screen):
    node, window = screen
    node.receive_onboard_image('raw', frame(stamp=9.9))
    window.refresh()
    malformed = frame()
    malformed.step = 1
    node.receive_onboard_image('raw', malformed)
    window.refresh()
    assert window.onboard_panel.image.pixmap() is None
    assert '형식 오류' in window.onboard_panel.image.text()
    node.get_clock().set_ros_time_override(Time(seconds=1))
    node.check_clock()
    assert node.onboard_frames == {}
    window.refresh()
    assert '수신 대기' in window.onboard_panel.image.text()


def test_recovery_at_time_boundary_keeps_the_reported_aircraft_and_failure(screen):
    node, window = screen
    status = dict(stamp=10.05, simulation_only=True, phase='aborted', coordinate_valid=False,
                  locked=False, plan_ready=False, controller_ready=False, can_launch=False,
                  aircraft_type='stl_pacer_quad', native_vtol=True, flight_backend='mavros_px4',
                  autopilot_connected=True, autopilot_mode='AUTO.LAND', armed=False, landed_state=1,
                  return_stage='landed_away_from_takeoff', return_landed_at_home=False)
    node.receive_packet('static_status', String(data=json.dumps(status)))
    window.refresh()
    text = window.observer_policy.text()
    assert '귀환 실패' in text and '4로터 테일시터' in text and 'Iris' not in text
    assert not window.static_buttons['static_launch'].isEnabled()
    status['stamp'] = 10.050000001
    node.receive_packet('static_status', String(data=json.dumps(status)))
    window.refresh()
    assert '귀환 실패' not in window.observer_policy.text()
    assert '4로터 테일시터' not in window.observer_policy.text()


def test_sim_repeated_status_expires_on_display_and_returns_after_rewind(screen, monkeypatch):
    node, window = screen
    now = [time.monotonic_ns()]
    monkeypatch.setattr(time, 'monotonic_ns', lambda: now[0])

    def receive(stamp, native=True, mass=None):
        status = dict(stamp=stamp, simulation_only=True, phase='detecting',
                      coordinate_valid=True, target_world=[1., 2., 3.], locked=False, plan_ready=False,
                      controller_ready=False, can_launch=False, aircraft_type='stl_pacer_quad',
                      native_vtol=native, simulation_mass_kg=mass, flight_backend='mavros_px4',
                      autopilot_connected=True, vtol_state=4)
        node.receive_packet('static_status', String(data=json.dumps(status)))
        window.refresh()
        return window.observer_policy.text()

    first = receive(10, mass=2.4)
    assert 'VTOL FW' in first and '설정 2.4 kg' in first
    assert window.table.rowCount() == 1
    assert window.health_labels['camera'].property('tone') == 'neutral'
    now[0] += int((node.stale_timeout + .1)*1e9)
    label = receive(10)
    assert node.state_fresh('static_status')  # 원래 수신 판정과 버튼 조건은 그대로 둔다.
    assert '새 상태 대기' in label and 'VTOL FW' not in label
    assert window.table.rowCount() == 0
    assert node.recording_context()['sim_airframe'] is None
    node.get_clock().set_ros_time_override(Time(seconds=1))
    reset = receive(1, native=False)
    assert '일반 멀티콥터' in reset and '질량 미확인' in reset and '2.4 kg' not in reset
    assert node.recording_context()['sim_airframe'] == 'multicopter'


def send_sim_profile(node, native):
    status = dict(stamp=node.clocks()['sim_stamp'], simulation_only=True, phase='detecting',
                  coordinate_valid=False, locked=False, plan_ready=False, controller_ready=False,
                  can_launch=False, aircraft_type='stl_pacer_quad', native_vtol=native)
    node.receive_packet('static_status', String(data=json.dumps(status)))


def test_recording_remembers_first_profile_without_camera_and_after_expiry(screen, tmp_path, monkeypatch):
    node, _ = screen
    assert node.start_recording(tmp_path)
    path = node.recorder.directory/'manifest.json'
    send_sim_profile(node, True)
    assert json.loads(path.read_text())['context']['sim_airframe'] == 'quadtailsitter'
    first_write = path.stat().st_ino
    with monkeypatch.context() as patch:
        patch.setattr(node, 'recording_context', lambda: pytest.fail('unchanged profile rebuilt context'))
        send_sim_profile(node, True)
    assert path.stat().st_ino == first_write
    node.get_clock().set_ros_time_override(Time(seconds=14))
    assert node.recording_context()['sim_airframe'] is None
    node.receive_packet('camera', String(data=json.dumps(dict(stamp=14, model='test'))))
    node.stop_recording()
    context = json.loads(path.read_text())['context']
    assert context['reported_model'] == 'test'
    assert context['sim_airframe'] == 'quadtailsitter'
    assert node.start_recording(tmp_path)
    node.stop_recording()
    assert json.loads((node.recorder.directory/'manifest.json').read_text())['context']['sim_airframe'] is None


def test_recording_preserves_mixed_profiles_across_clock_reset(screen, tmp_path):
    from balloon_locator.station_log_summary import _read_session
    node, _ = screen
    send_sim_profile(node, True)
    assert node.start_recording(tmp_path)
    node.get_clock().set_ros_time_override(Time(seconds=1))
    send_sim_profile(node, False)
    node.receive_packet('camera', String(data=json.dumps(dict(stamp=1))))
    node.stop_recording()
    folder = node.recorder.directory
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['context']['sim_airframe'] == 'mixed'
    assert node.recording_context()['sim_airframe'] == 'multicopter'
    assert _read_session(folder/manifest['telemetry_file'])['모의 기종', '혼재'] == 1


def test_static_screen_keeps_its_table_and_never_shows_the_lidar_panel(screen, monkeypatch):
    node, window = screen
    status = dict(stamp=10., simulation_only=True, phase='detecting',
                  coordinate_valid=True, target_world=[0., 1., 2.], locked=False,
                  plan_ready=False, controller_ready=False, can_launch=False)
    node.receive_packet('static_status', String(data=json.dumps(status)))
    window.refresh()
    assert window.table.rowCount() == 1
    cell = window.table.item(0, 2)
    with monkeypatch.context() as check:
        check.setattr(window.arm_feedback, 'setVisible', lambda _: pytest.fail('hidden LiDAR panel'))
        check.setattr(window.table, 'setItem', lambda *_: pytest.fail('replaced a retained cell'))
        check.setattr(window.tabs, 'setTabText', lambda *_: pytest.fail('unchanged tab'))
        window.refresh()
        status['target_world'][0] = 5.
        status['stamp'] = 10.01
        node.receive_packet('static_status', String(data=json.dumps(status)))
        window.refresh()
    assert cell.text() == '5.000'
    node.received['static_status'] -= 3_000_000_000
    window.refresh()
    assert window.table.rowCount() == 0


def test_sim_held_coordinates_do_not_confirm_a_live_camera_detection(screen):
    node, window = screen
    node.receive_image(frame())
    status = dict(stamp=10., simulation_only=True, phase='locked',
                  coordinate_valid=True, target_world=[0., 1., 2.], locked=True, plan_ready=False,
                  coordinate_mode='locked_static_terminal', controller_ready=False, can_launch=False)
    node.receive_packet('static_status', String(data=json.dumps(status)))
    window.refresh()
    assert window.table.rowCount() == 1
    assert '좌표 유지' in window.camera_summary.text()
    assert window.health_labels['camera'].property('tone') == 'neutral'
    node.received['image'] -= 3_000_000_000
    window.refresh()
    assert '검출 상태 미확인' in window.camera_summary.text()
    assert window.health_labels['camera'].property('tone') == 'neutral'


def test_sim_coordinate_display_replay_and_first_packet_after_rewind(screen, monkeypatch):
    node, window = screen
    now = [time.monotonic_ns()]
    monkeypatch.setattr(time, 'monotonic_ns', lambda: now[0])

    def receive(kind, stamp):
        data = dict(stamp=stamp, valid=True, ned=[stamp, 0, 0], locked_ned=[stamp, 0, 0])
        node.receive_coordinate_status(kind, String(data=json.dumps(data)))

    receive('observation', 10)
    receive('lock', 10)
    receive('observation', 9.9)
    assert node.coordinate_status()[0]['stamp'] == 10
    now[0] += int((node.stale_timeout + .1)*1e9)
    receive('observation', 10)
    receive('lock', 10)
    assert node.coordinate_status() == ({}, {})
    node.get_clock().set_ros_time_override(Time(seconds=1))
    receive('observation', 1)
    window.refresh()
    observation, lock = node.coordinate_status()
    assert observation['stamp'] == 1 and not lock
    assert '1.000, 0.000, 0.000 m' in window.coordinate_summary.text()
