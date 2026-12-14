"""Offscreen shared UI checks with messages only; no camera or transport IO."""
import json
import hashlib
import importlib.util
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import rclpy
from PyQt5 import QtCore, QtGui, QtWidgets
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from balloon_locator.hardware_ui import (ConnectionCheck, PathOverview, RehearsalCheck, StationDashboard, StationNode,
                                        arguments, clear_opencv_qt_environment)
from balloon_locator.camera_display import coordinate_status_text
from balloon_locator.camera_display import image_stamp


def _qt_application():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def screen():
    app = _qt_application()
    rclpy.init(args=[])
    nodes, windows = [], []
    def make(mode='usb', ui_timers=False, **kwargs):
        node = StationNode(mode, **kwargs)
        nodes.append(node)
        window = StationDashboard(node, start_timer=ui_timers)
        windows.append(window)
        window.show()
        app.processEvents()
        return node, window
    yield make
    for window in windows:
        window.close()
        # This offscreen fixture has no app.exec() loop to dispose of closed widgets.
        window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(window, QtCore.QEvent.DeferredDelete)
    for node in nodes:
        node.destroy_node()
    rclpy.shutdown()


def frame(node):
    message = Image()
    message.header.stamp = node.get_clock().now().to_msg()
    message.header.frame_id = 'camera_optical'
    message.width, message.height = 40, 30
    message.encoding, message.step = 'rgb8', 120
    message.data = bytes([255, 0, 0] * 20 + [0, 0, 255] * 20) * 30
    return message


def test_defaults_keep_display_mirror_separate_from_camera_input():
    assert arguments(['--mode', 'usb']).mirror_view is True
    assert arguments(['--mode', 'usb', '--no-mirror-view']).mirror_view is False
    assert arguments(['--mode', 'ethernet']).aiming_topic == '/balloon/aiming_target'
    assert arguments(['--mode', 'usb']).status_transport == 'telemetry'
    with pytest.raises(SystemExit):
        arguments(['--mode', 'usb', '--status-transport', 'ssh'])


@pytest.mark.parametrize('mode, preview', [
    ('usb', False), ('ethernet', False), ('ethernet', True), ('sensor-sim', False)])
def test_preview_renders_newest_frame_after_ros_pump_without_waiting_for_status(screen, monkeypatch, mode, preview):
    node, window = screen(mode)
    first, newest = frame(node), frame(node)
    newest.header.stamp = Time(nanoseconds=Time.from_msg(first.header.stamp).nanoseconds+1).to_msg()
    incoming = iter((first, newest))
    receive = node.receive_preview if preview else node.receive_image

    def dispatch(**kwargs):
        for message in incoming:
            receive(message)

    monkeypatch.setattr(window.executor, 'spin_once', dispatch)
    window.pump_ros()
    assert window.rendered_image is newest
    if mode == 'usb':
        assert window.refresh_timer.interval() == 100
    monkeypatch.setattr(window, 'render_image', lambda: pytest.fail('redrew idle camera'))
    window.pump_ros()


def test_preview_reopening_does_not_count_the_same_image_again(screen, monkeypatch):
    node, window = screen('sensor-sim')
    ns = [10_000_000_000]
    monkeypatch.setattr(time, 'monotonic_ns', lambda: ns[0])
    node.receive_image(frame(node))
    window.render_image()
    ns[0] += 10_000_000
    window.camera_label.repaint()
    timing = window.preview_timing
    assert timing.latencies_ms() == [10.]
    window.camera_label.hide()
    ns[0] += 290_000_000
    window.camera_label.show()
    window.camera_label.repaint()
    assert not timing.paint_times and not timing.latencies_ms()


def test_preview_history_uses_own_receipt_and_expires_during_pause(screen, monkeypatch):
    node, window = screen('sensor-sim')
    node.stale_timeout = 1.
    node.get_clock().set_ros_time_override(Time(seconds=10))
    ns = [10_000_000_000]
    monkeypatch.setattr(time, 'monotonic_ns', lambda: ns[0])
    old = frame(node)
    old.header.stamp = Time(nanoseconds=9_950_000_000).to_msg()
    node.receive_image(old)
    ns[0] += 300_000_000
    latest = frame(node)
    node.receive_image(latest)
    node.receive_detections(Detection2DArray(header=old.header))
    window.render_image()
    window.camera_label.repaint()
    assert window.rendered_image is old
    assert window.preview_timing.latencies_ms() == [300.]
    node.sensor_detections = None
    window.render_image()
    window.camera_label.repaint()
    node.receive_detections(Detection2DArray(header=old.header))
    window.render_image()
    window.camera_label.repaint()
    assert window.preview_timing.latencies_ms() == [300., 0.]
    ns[0] += 800_000_000
    assert node.display_image() is latest


def test_preview_clock_restart_separates_statistics_without_empty_paint(screen):
    node, window = screen('sensor-sim')
    for second in (10, 1):
        node.get_clock().set_ros_time_override(Time(seconds=second))
        node.receive_image(frame(node))
        window.render_image()
        window.camera_label.repaint()
        assert len(window.preview_timing.paint_times) == 1
        assert len(window.preview_timing.latencies_ms()) == 1


def test_field_fps_counts_visible_new_paints_independently_of_status_refresh(screen, monkeypatch):
    node, window = screen()
    label = window.camera_label
    start = time.monotonic()
    clock = [start]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])

    def paint(tick):
        clock[0] = start + tick / 30
        msg = frame(node)
        node.receive_image(msg)
        window.render_image()
        label.repaint()
        label.repaint()  # Repainting the same image does not add a frame.
        if tick % 3 == 0:
            window._refresh_field(msg, {})
        return msg

    for tick in range(31):
        paint(tick)
    assert '30 FPS' in window.field_video_meta.text()

    label.hide()
    for tick in range(31, 52):
        paint(tick)
    assert 'FPS' not in window.field_video_meta.text()
    label.show()
    latest = paint(52)
    window._refresh_field(latest, {})
    assert 'FPS' not in window.field_video_meta.text()
    for tick in range(53, 73):
        paint(tick)
    assert '30 FPS' in window.field_video_meta.text()

    window._refresh_field(None, {})
    assert 'FPS' not in window.field_video_meta.text()
    latest = paint(73)
    window._refresh_field(latest, {})
    assert 'FPS' not in window.field_video_meta.text()


@pytest.mark.parametrize('mode', ['sensor-sim', 'usb', 'ethernet'])
def test_receive_to_paint_uses_the_rendered_frame_once_and_clears_after_gap(screen, mode, monkeypatch):
    node, window = screen(mode)
    clock = [10.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(time, 'monotonic_ns', lambda: round(clock[0]*1e9))
    receive = node.receive_preview if mode == 'ethernet' else node.receive_image
    receive(frame(node))
    window.render_image()
    clock[0] += .004
    # A new ROS callback can arrive before Qt paints the previous buffer.
    msg = frame(node)
    msg.header.stamp.nanosec += 1
    receive(msg)
    clock[0] += .009
    window.camera_label.repaint()
    clock[0] += .030
    window.camera_label.repaint()
    assert window.preview_timing.latencies_ms() == pytest.approx([13.])
    window.render_image()
    window.camera_label.repaint()
    assert window.preview_timing.latencies_ms() == pytest.approx([13., 39.])
    window.refresh()
    assert 'P95 39.0 ms' in window.camera_label.toolTip()
    clock[0] += 2.1
    window.refresh()
    assert not window.preview_timing.latencies_ms()
    assert '39.0' not in window.camera_label.toolTip()


@pytest.mark.parametrize('rate', [2, 30, 60])
def test_field_fps_includes_time_since_last_paint(screen, monkeypatch, rate):
    node, window = screen()
    clock = [0.]
    monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
    viewport = window.camera_viewport
    for tick in range(rate * 3 + 1):
        clock[0] = tick / rate
        msg = frame(node)
        node.receive_image(msg)
        window.render_image()
        window.camera_label.repaint()
        if clock[0] < .5:
            assert viewport.display_fps(True) is None
    window._refresh_field(msg, {})
    assert window.field_video_meta.text().endswith(f'표시 {rate} FPS')

    # The two-second window includes the quiet tail, even though this image
    # is still current. A regularly arriving 2 Hz stream can be between paints.
    for pause in (.4, .5, 1.):
        clock[0] = 3. + pause
        remaining = sum(1 for tick in range(rate * 3 + 1) if tick / rate > clock[0] - 2)
        window._refresh_field(msg, {})
        assert viewport.display_fps(True) == pytest.approx(remaining / 2)
        assert window.field_video_meta.text().endswith(f'표시 {remaining / 2:.0f} FPS')


def pump_until(predicate, timeout=2.):
    deadline = time.monotonic() + timeout
    app = QtWidgets.QApplication.instance()
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.005)
    app.processEvents()
    assert predicate()


def process_check(program):
    return ConnectionCheck(command=[sys.executable, '-u', '-c', program])


@pytest.mark.parametrize('mode', ['usb', 'ethernet'])
def test_field_layout_uses_only_gimbal_video_with_collapsed_details(screen, mode):
    node, window = screen(mode)
    window.resize(1366, 768)
    QtWidgets.QApplication.processEvents()
    assert 280 <= window.camera_label.width() < .45 * window.width()
    assert window.camera_label.width() / window.camera_label.height() == pytest.approx(16 / 9, abs=.02)
    assert window.path_tabs.currentWidget() is window.field_map and window.field_map.isVisible()
    assert window.station_status.horizon.isVisible() and not window.side_panel.isVisible()
    window.path_tabs.setCurrentWidget(window.field_path)
    QtWidgets.QApplication.processEvents()
    assert window.field_path.isVisible()
    assert window.field_splitter.orientation() == QtCore.Qt.Horizontal
    assert window.field_splitter.widget(0).isAncestorOf(window.field_path)
    assert window.field_path.canvas.visibleRegion().boundingRect() == window.field_path.canvas.rect()
    assert not window.onboard_panel.isVisible()
    topics = {subscription.topic_name for subscription in node.subscriptions}
    assert '/jol/onboard_camera/image_raw' not in topics
    assert '/jol/onboard_camera/annotated' not in topics
    assert window.windowTitle() == 'Hummingbird'
    assert not window.field_details.isVisible()
    assert not window.turret_feedback.isVisible()
    assert not window.target_card.isVisible()
    assert window.static_buttons['static_launch'].isVisible()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert not window.table.isVisible()
    assert window.camera_label.height() >= 157
    window.details_button.click()
    assert window.field_details.isVisible()
    assert window.field_details.tabText(1) == '경로 조건'
    assert not window.field_details.widget(1).isAncestorOf(window.field_path)
    assert window.field_path.isVisible()
    window.field_details.setCurrentIndex(3)
    assert window.turret_feedback.isVisible()


def test_field_video_and_path_splitter_remains_user_resizable(screen):
    _, window = screen()
    before = window.field_media_splitter.sizes()
    window.field_media_splitter.setSizes([350, 950])
    QtWidgets.QApplication.processEvents()
    assert window.field_media_splitter.sizes()[0] < before[0]
    assert window.field_map.isVisible() and window.camera_label.isVisible()


def drag_resize_handle(handle, dx, dy):
    start = handle.mapToGlobal(handle.rect().center())
    end = start + QtCore.QPoint(dx, dy)
    for kind, point, button, buttons in (
            (QtCore.QEvent.MouseButtonPress, start, QtCore.Qt.LeftButton, QtCore.Qt.LeftButton),
            (QtCore.QEvent.MouseMove, end, QtCore.Qt.NoButton, QtCore.Qt.LeftButton),
            (QtCore.QEvent.MouseButtonRelease, end, QtCore.Qt.LeftButton, QtCore.Qt.NoButton)):
        event = QtGui.QMouseEvent(kind, QtCore.QPointF(handle.mapFromGlobal(point)),
                                 QtCore.QPointF(point), button, buttons, QtCore.Qt.NoModifier)
        QtWidgets.QApplication.sendEvent(handle, event)
        QtWidgets.QApplication.processEvents()


@pytest.mark.parametrize('size', [(1366, 768), (2528, 1525)])
def test_attitude_corner_drag_resizes_only_overlay_and_keeps_path_clear(screen, size):
    _, window = screen()
    window.resize(*size)
    window.path_tabs.setCurrentWidget(window.field_path)
    QtWidgets.QApplication.processEvents()
    overlay, horizon = window.attitude_overlay, window.station_status.horizon
    before = horizon.size()
    drag_resize_handle(overlay.grip, -120, 100)
    assert horizon.width() >= before.width() + 60
    assert horizon.height() >= before.height() + 60
    assert window.size() == QtCore.QSize(*size)
    assert window.field_path.reserve_right_px == overlay.width() + 8
    assert overlay.geometry().right() == overlay.parentWidget().width() - 1
    assert horizon.visibleRegion().boundingRect() == horizon.rect()
    expanded = horizon.size()
    window.resize(size[0] + 100, size[1] + 100)
    QtWidgets.QApplication.processEvents()
    assert horizon.size() == expanded
    window.resize(1024, 768)
    window.fc_button.click()
    QtWidgets.QApplication.processEvents()
    assert overlay.parentWidget().rect().contains(overlay.geometry())
    assert horizon.visibleRegion().boundingRect() == horizon.rect()
    drag_resize_handle(overlay.grip, 1000, -1000)
    assert overlay.size() == overlay.minimumSize()
    assert not horizon.geometry().intersects(overlay.grip.geometry())
    assert window.path_tabs.tabBar().isVisible()
    assert window.static_buttons['static_abort'].isVisible()


@pytest.mark.parametrize('size', [(1366, 768), (2528, 1525)])
def test_panel_boundaries_resize_camera_status_and_instruments(screen, size):
    _, window = screen()
    window.resize(*size)
    QtWidgets.QApplication.processEvents()
    before = window.field_media_splitter.sizes()
    drag_resize_handle(window.field_media_splitter.handle(1), 80, 0)
    assert window.field_media_splitter.sizes()[0] > before[0]
    window.fc_button.click()
    QtWidgets.QApplication.processEvents()
    before = window.field_splitter.sizes()
    drag_resize_handle(window.field_splitter.handle(1), -60, 0)
    assert window.field_splitter.sizes()[1] > before[1]
    panel = window.station_status
    before = panel.content_splitter.sizes()
    # Grow or shrink the model depending on the available table space.
    delta = -50 if before[0] > 210 else 50
    drag_resize_handle(panel.content_splitter.handle(1), 0, delta)
    assert panel.content_splitter.sizes()[0] != before[0]
    assert panel.home_metrics.visibleRegion().boundingRect() == panel.home_metrics.rect()
    assert panel.rtl_button.isVisible() and panel.scroll.isVisible()
    assert window.camera_label.isVisible() and window.station_status.horizon.isVisible()
    assert window.size() == QtCore.QSize(*size)
    window.details_button.click()
    QtWidgets.QApplication.processEvents()
    assert window.field_details.height() > 400  # details use the full side-panel height


def test_top_view_names_drone_and_balloon_without_hiding_coincident_goal(screen):
    screen()
    plot = PathOverview()
    points = [[3., 0., -1.], [6.75, -13.46, 3.71]]
    plot.set_path({'samples': [{'position': p} for p in points]}, points[-1])
    assert '위에서 본 경로' in plot.xy.get_title(loc='left')
    assert '입체 경로' in plot.xyz.get_title(loc='left')
    assert plot.xy.get_aspect() == 1.
    assert list(plot.xy_line.get_xdata()) == [p[0] for p in points]
    labels = plot.xy.get_legend_handles_labels()[1]
    assert '드론 출발점' in labels and '풍선 목표' in labels
    target, endpoint = plot.markers[1][0], plot.markers[2][0]
    assert target.get_zorder() > endpoint.get_zorder()
    assert endpoint.get_markerfacecolor() == 'none'
    plot.close()


def test_three_path_views_share_samples_and_profile_uses_distance_not_time(screen):
    screen()
    plot = PathOverview()
    points = [[0., 0., 0.], [3., 4., 0.], [3., 4., 12.]]
    plan = dict(samples=[dict(position=p, time_s=i*10.) for i, p in enumerate(points)])
    plot.set_path(plan, [3., 4., 6.])
    assert len(plot.canvas.figure.axes) == 3
    assert list(plot.altitude_line.get_xdata()) == [0., 5., 17.]
    assert list(plot.altitude_line.get_ydata()) == [0., 0., 12.]
    assert plot.altitude.get_ylabel() == 'Z [m]'
    assert '거리' in plot.altitude.get_xlabel() and '고도' in plot.altitude.get_title(loc='left')
    assert list(plot.altitude_markers[1].get_xdata()) == [11.]
    assert list(plot.altitude_markers[1].get_ydata()) == [6.]
    assert '예상 이동 20.0 s' in plot.summary.text()
    plot.set_path(plan, [6., 8., 6.])
    assert '투영' in plot.summary.text()
    plot.set_path({})
    assert not len(plot.altitude_line.get_xdata())
    assert all(not len(line.get_xdata()) for line in plot.altitude_markers)
    plot.close()


def test_camera_origin_only_changes_xy_and_xyz_extent_not_path_or_altitude(screen):
    screen()
    plot = PathOverview()
    points = [[3., 4., 2.], [8., 10., 6.]]
    plan = dict(samples=[dict(position=point) for point in points])
    plot.set_path(plan, points[-1])
    profile = tuple(list(values) for values in plot.altitude_line.get_data())
    profile_limits = plot.altitude.get_xlim(), plot.altitude.get_ylim()
    summary = plot.summary.text()
    assert not len(plot.camera_markers[0].get_xdata())
    assert 'C</b> 카메라' not in plot.legend.text()
    plot.set_path(plan, points[-1], show_camera=True)
    plot.canvas.draw()
    assert plot.planned == points
    assert tuple(list(values) for values in plot.altitude_line.get_data()) == profile
    assert (plot.altitude.get_xlim(), plot.altitude.get_ylim()) == profile_limits
    assert plot.summary.text() == summary
    assert list(plot.camera_markers[0].get_xdata()) == [0.]
    assert all(list(values) == [0.] for values in plot.camera_markers[1].get_data_3d())
    assert 'C</b> 카메라' in plot.legend.text()
    for bounds in (plot.xy.get_xlim(), plot.xy.get_ylim(), plot.xyz.get_xlim(),
                   plot.xyz.get_ylim(), plot.xyz.get_zlim()):
        assert bounds[0] <= 0. <= bounds[1]
    assert (plot.xyz.elev, plot.xyz.azim) == (24, -60)
    plot.set_path(plan, points[-1])
    assert all(not len(values) for values in plot.camera_markers[1].get_data_3d())
    plot.set_path({}, show_camera=True)
    assert not len(plot.camera_markers[0].get_xdata())
    assert 'C</b> 카메라' not in plot.legend.text()
    plot.close()


def test_three_dimensional_view_rotates_with_left_drag_and_keeps_grid_cube(screen):
    from matplotlib.backend_bases import MouseEvent
    from balloon_locator.hardware_ui import XYZ_GRID_CELLS, XYZ_VIEW
    screen()
    plot = PathOverview()
    plot.resize(700, 600)
    plot.show()
    plot.set_path(dict(samples=[dict(position=p) for p in ([0., 0., 0.], [10., 20., 5.])]))
    QtWidgets.QApplication.processEvents()
    plot.canvas.draw()
    assert (plot.xyz.elev, plot.xyz.azim) == XYZ_VIEW
    limits = plot.xyz.get_w_lims()
    sides = [high-low for low, high in (plot.xyz.get_xlim(), plot.xyz.get_ylim(), plot.xyz.get_zlim())]
    assert sides[0] == pytest.approx(sides[1]) == pytest.approx(sides[2])  # one grid cube
    assert plot.xyz.get_zlim()[0] <= 0. and plot.xyz.get_ylim()[1] >= 20.
    assert len(plot.xyz.zaxis.get_majorticklocs()) <= XYZ_GRID_CELLS+1
    x, y = plot.xyz.bbox.get_points().mean(axis=0)

    def drag(button):
        for name, dx, dy in (('button_press_event', 0, 0), ('motion_notify_event', 40, 30),
                             ('button_release_event', 40, 30)):
            plot.canvas.callbacks.process(name, MouseEvent(name, plot.canvas, x+dx, y+dy, button=button))
    drag(3)  # right button: no zoom, grid unchanged
    assert (plot.xyz.elev, plot.xyz.azim) == XYZ_VIEW and plot.xyz.get_w_lims() == limits
    drag(2)  # middle button: no pan, including Matplotlib 3.5's hard-coded handler
    assert (plot.xyz.elev, plot.xyz.azim) == XYZ_VIEW and plot.xyz.get_w_lims() == limits
    drag(1)  # left button: rotates the view only
    rotated = (plot.xyz.elev, plot.xyz.azim)
    assert rotated != XYZ_VIEW and plot.xyz.get_w_lims() == limits
    plot.resize(800, 700)
    plot.set_path(dict(samples=[dict(position=p) for p in ([0., 0., 0.], [-30., 10., 20.])]))
    QtWidgets.QApplication.processEvents()
    assert (plot.xyz.elev, plot.xyz.azim) == rotated  # path updates keep the operator's view
    plot.canvas.callbacks.process('button_press_event', MouseEvent(
        'button_press_event', plot.canvas, x, y, button=1, dblclick=True))
    assert (plot.xyz.elev, plot.xyz.azim) == XYZ_VIEW
    assert not plot.findChildren(QtWidgets.QPushButton)
    assert '드래그: 회전' in plot.legend.toolTip()
    plot.close()


def test_sensor_sim_preserves_existing_layout_without_preflight(screen):
    node, window = screen('sensor-sim')
    topics = {subscription.topic_name for subscription in node.subscriptions}
    assert '/jol/onboard_camera/image_raw' in topics
    assert '/jol/onboard_camera/annotated' in topics
    assert not hasattr(window, 'preflight')
    assert window.content_splitter.widget(0).count() == 3
    assert '센서 시뮬레이션' in window.windowTitle()


def test_startup_check_waits_for_both_live_status_and_actual_video_once(screen, monkeypatch):
    node, window = screen(ui_timers=True)
    starts = []
    monkeypatch.setattr(window.preflight, 'start', lambda: starts.append(time.monotonic()) or True)
    assert 9. <= window._auto_check_deadline - time.monotonic() <= 10.
    until = time.monotonic() + .65
    pump_until(lambda: time.monotonic() >= until)
    assert starts == []  # GPU/camera startup can take longer than the old 600 ms.
    usb_workflow(node, video='live', capture='streaming', result_age_sec=.1)
    window._start_when_video_ready()
    assert starts == []  # A status packet alone is not an image.
    node.receive_image(frame(node))
    pump_until(lambda: len(starts) == 1)
    assert window._auto_check_deadline is None and not window._auto_check_timer.isActive()
    window._start_when_video_ready()
    assert len(starts) == 1


@pytest.mark.parametrize('age', [None, True, '0.1', -1., 1.01, float('nan'), float('inf')])
def test_startup_check_waits_for_fresh_first_inference_but_keeps_deadline(screen, monkeypatch, age):
    node, window = screen(ui_timers=True)
    starts = []
    monkeypatch.setattr(window.preflight, 'start', lambda: starts.append(True) or True)
    usb_workflow(node, video='live', capture='streaming', result_age_sec=age)
    node.receive_image(frame(node))
    window._start_when_video_ready()
    assert starts == []
    window._auto_check_deadline = time.monotonic() - .01
    window._start_when_video_ready()
    assert starts == [True]


@pytest.mark.parametrize('source,result,elapsed', [
    (.4, .45, .2), (.01, .9, .2), (None, .01, 0.), (True, .01, 0.), (-.1, .01, .15)])
def test_startup_check_counts_time_since_the_status_arrived(screen, monkeypatch, source, result, elapsed):
    node, window = screen(ui_timers=True)
    starts = []
    monkeypatch.setattr(window.preflight, 'start', lambda: starts.append(True) or True)
    usb_workflow(node, video='live', capture='streaming', source_age_sec=source, result_age_sec=result)
    node.usb_received -= int(elapsed * 1e9)
    node.receive_image(frame(node))
    window._start_when_video_ready()
    assert not starts
    usb_workflow(node, video='live', capture='streaming', source_age_sec=.01, result_age_sec=.04)
    window._start_when_video_ready()
    assert starts == [True]


def test_startup_check_has_bounded_wait_even_if_camera_never_arrives(screen, monkeypatch):
    _, window = screen(ui_timers=True)
    starts = []
    monkeypatch.setattr(window.preflight, 'start', lambda: starts.append(True) or True)
    window._auto_check_deadline = time.monotonic() - .01
    window._start_when_video_ready()
    assert starts == [True]
    assert not window._auto_check_timer.isActive()


def test_manual_check_consumes_startup_check_without_later_duplicate(screen, monkeypatch):
    node, window = screen(ui_timers=True)
    starts = []
    monkeypatch.setattr(window.preflight, 'start', lambda: starts.append(True) or True)
    window.start_connection_check()
    usb_workflow(node, video='live', capture='streaming')
    node.receive_image(frame(node))
    window._start_when_video_ready()
    assert starts == [True]
    assert window._auto_check_deadline is None and not window._auto_check_timer.isActive()


def test_closing_before_camera_ready_cancels_automatic_check(screen, monkeypatch):
    _, window = screen(ui_timers=True)
    starts = []
    monkeypatch.setattr(window.preflight, 'start', lambda: starts.append(True) or True)
    window.close()
    assert window._auto_check_deadline is None and not window._auto_check_timer.isActive()
    window._start_when_video_ready()
    window.start_connection_check()
    assert starts == []


@pytest.mark.parametrize('mode,timers', [('usb', False), ('ethernet', False), ('ethernet', True)])
def test_disabled_timers_and_ethernet_never_schedule_usb_startup_check(screen, mode, timers):
    _, window = screen(mode, ui_timers=timers)
    assert window._auto_check_deadline is None
    assert not window._auto_check_timer.isActive()


def test_preflight_host_overrides_are_configuration_not_passwords(monkeypatch):
    monkeypatch.setenv('BALLOON_PI_HOST', 'field-pi')
    monkeypatch.setenv('BALLOON_TELEMETRY_DEVICE', '/dev/serial/by-id/test-modem')
    monkeypatch.setenv('BALLOON_TELEMETRY_BAUD', '115200')
    opts = arguments(['--mode', 'usb'])
    assert opts.pi_host == 'field-pi'
    assert opts.telemetry_device == '/dev/serial/by-id/test-modem'
    assert opts.telemetry_baud == 115200


def test_qprocess_preflight_reads_split_json_lines_and_bounds_stderr(screen):
    screen()
    check = process_check("""
import json, sys, time
sys.stdout.write('{"check":"video",'); sys.stdout.flush(); time.sleep(.03)
sys.stdout.write('"state":"running","detail":"수신 점검"}\\n'); sys.stdout.flush()
for key in ('video','wifi','ssh','clock','telemetry','fc'):
    print(json.dumps(dict(check=key,state='pass',detail='응답 확인',metrics={'sample':2})),flush=True)
sys.stderr.write('x'*8000); sys.stderr.flush()
print(json.dumps(dict(event='complete', connection_ready=True, flight_ready=False)),flush=True)
""")
    changed = []
    check.changed.connect(lambda: changed.append(dict(check.results)))
    assert check.start() and not check.start()
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert check.connection_ready
    assert any(row.get('video', {}).get('state') == 'running' for row in changed)
    assert check.results['telemetry']['metrics'] == {'sample': 2}
    assert len(check._stderr) == 4096
    assert not check.deadline.isActive()


@pytest.mark.parametrize('value', [None, 'a' * 63, 'g' * 64, 42, 'b' * 64])
def test_preflight_config_identity_is_validated_and_reset_on_retry(screen, value):
    screen()
    check = process_check("pass")
    check._handle_packet(dict(event='complete', connection_ready=True, flight_ready=False,
                              config_sha256=value))
    assert check.checked_config_hash == (value if value == 'b' * 64 else None)
    check.checked_config_hash = 'b' * 64
    assert check.start()
    assert check.checked_config_hash is None
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert not check.connection_ready and check.checked_config_hash is None


@pytest.mark.parametrize('ending', [
    "print('{}',flush=True)",
    "print('{\"event\":\"complete\",\"connection_ready\":false,\"flight_ready\":false}',flush=True)",
    "print('{\"event\":\"complete\",\"connection_ready\":true,\"flight_ready\":true}',flush=True)",
    "raise SystemExit(1)"])
def test_qprocess_missing_or_invalid_completion_never_claims_connection_ready(screen, ending):
    screen()
    check = process_check("""import json
for key in ('video','wifi','ssh','clock','telemetry','fc'):
    print(json.dumps(dict(check=key,state='pass',detail='확인')),flush=True)
""" + ending)
    check.start()
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert not check.connection_ready


def test_clock_skew_is_visible_separately_from_successful_ssh_and_rf(screen):
    node, window = screen()
    checked = time.monotonic()
    window.preflight.results = {key: dict(state='pass', detail='응답 확인', checked_at=checked)
                                for key in ('video', 'wifi', 'ssh', 'clock', 'telemetry', 'fc')}
    window.preflight.results['clock'].update(state='fail', detail='Pi−노트북 +6000~+6100 ms · 시간차 초과')
    window.preflight.completed_at = checked
    window.details_button.setChecked(True)
    window.field_details.setCurrentIndex(0)
    window._refresh_connection_checks()
    assert window.connection_labels['ssh'].text() == 'SSH 확인'
    assert window.connection_labels['telemetry'].text() == '텔레메트리 확인'
    assert window.connection_labels['clock'].text() == '시간차 실패'
    assert '+6000~+6100' in window.check_detail_labels['clock'].text()
    assert window.check_detail_labels['clock'].isVisible()
    assert window.check_summary.text() == '마지막 점검 결과 · 미완료'
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('kind,expected', [
    ('MAV_TYPE_VTOL_DUOROTOR', '2로터 VTOL'),
    ('MAV_TYPE_VTOL_TAILSITTER_QUADROTOR', '4로터 VTOL'),
    ('MAV_TYPE_VTOL_QUADROTOR', '4로터 VTOL'),
    ('MAV_TYPE_QUADROTOR', ''),
    (None, '기체 형식 미확인'),
])
def test_radio_heartbeat_does_not_claim_flight_readiness(screen, kind, expected):
    node, window = screen()
    node.receive_image(frame(node))
    for name in ('video', 'wifi', 'ssh', 'clock', 'telemetry'):
        window.preflight._handle_packet(dict(check=name, state='pass', detail='연결 확인'))
    status = dict(connected=True, firmware='MAV_AUTOPILOT_PX4', mavtype=kind)
    window.preflight._handle_packet(dict(check='fc', state='pass', detail='FC heartbeat 수신',
        metrics=dict(connected=True, fc_ready=False, flight_ready=False, fc_status=status)))
    window.preflight.completed_at = time.monotonic()
    window.preflight.connection_ready = True
    window.refresh()
    assert '모두 통과' not in window.check_summary.text()
    assert 'FC 준비 확인' not in window.connection_labels['fc'].text()
    if expected:
        assert expected in window.flight_connection.text()
        assert window.connection_labels['fc'].property('checkState') != 'pass'
    else:
        assert window.connection_labels['fc'].text() == 'FC 수신 이력'
        assert window.connection_labels['fc'].property('checkState') != 'pass'
    assert window.preflight.connection_ready
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('state,expected', [
    ('MAV_STATE_CRITICAL', '위험'), ('MAV_STATE_EMERGENCY', '비상'),
    ('MAV_STATE_POWEROFF', '전원 종료'), ('MAV_STATE_FLIGHT_TERMINATION', '비행 종료'),
])
def test_fc_alert_overrides_past_radio_check_then_expires(screen, state, expected):
    from test_station_status_ui import packet
    _, window = screen()
    checked = dict(packet('telemetry'), mavtype='MAV_TYPE_QUADROTOR', system_status='MAV_STATE_STANDBY')
    window.preflight._handle_packet(dict(check='fc', state='pass', detail='heartbeat',
        metrics=dict(fc_ready=False, fc_status=checked)))
    window.monitor.accept(dict(checked, system_status=state))
    window._station_status_at = 0.
    window.refresh()
    label = window.connection_labels['fc']
    assert expected in label.text() and expected in window.flight_connection.text()
    assert label.property('checkState') == 'fail'
    assert '현재' in label.toolTip() and '마지막 점검' in label.toolTip()
    window.monitor.received_at -= 8.
    window._station_status_at = 0.
    window.refresh()
    assert label.text() == 'FC 수신 이력' and label.property('checkState') != 'pass'
    assert expected not in window.flight_connection.text()
    assert not window.static_buttons['static_launch'].isEnabled()


def test_replaced_fc_does_not_inherit_incompatible_type_from_history(screen):
    from test_station_status_ui import packet
    _, window = screen()
    checked = packet('telemetry')
    window.preflight._handle_packet(dict(check='fc', state='pass', detail='2로터 VTOL · 실행기 미지원',
        metrics=dict(fc_ready=False, fc_status=checked)))
    window.monitor.accept(dict(checked, mavtype='MAV_TYPE_QUADROTOR'))
    window._station_status_at = 0.
    window.refresh()
    label = window.connection_labels['fc']
    assert '재점검' in label.text() and '2로터 VTOL' in label.toolTip()
    assert '미지원' not in window.flight_connection.text()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('kind,reason', [
    ('MAV_TYPE_QUADROTOR', '기종 불일치'),
    ('MAV_TYPE_VTOL_DUOROTOR', '기종 불일치 · 2로터 VTOL'),
    ('MAV_TYPE_VTOL_QUADROTOR', '4로터 VTOL · 실행기 미지원'),
])
def test_field_dashboard_shows_intended_tailsitter_separately_from_fc_type(screen, monkeypatch, kind, reason):
    from test_station_status_ui import packet
    monkeypatch.setenv('BALLOON_FIELD_AIRFRAME', 'quadtailsitter')
    _, window = screen()
    assert any('기준 기체 · 4로터 테일시터' in label.text() for label in window.findChildren(QtWidgets.QLabel))
    window.monitor.accept(dict(packet('telemetry'), mavtype=kind))
    window._station_status_at = 0.
    window.refresh()
    assert reason in window.flight_connection.text()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window.connection_labels['fc'].property('checkState') == 'fail'


@pytest.mark.parametrize('kind,label', [
    ('MAV_TYPE_QUADROTOR', '일반 쿼드'),
    ('MAV_TYPE_VTOL_DUOROTOR', '2로터 테일시터'),
    ('MAV_TYPE_VTOL_TAILSITTER_DUOROTOR', '2로터 테일시터'),
    ('MAV_TYPE_VTOL_QUADROTOR', '4로터 테일시터'),
    ('MAV_TYPE_VTOL_TAILSITTER_QUADROTOR', '4로터 테일시터'),
    ('MAV_TYPE_VTOL_TILTROTOR', '틸트로터 VTOL'),
    (None, '미확인'),
])
def test_field_airframe_label_tracks_live_report_only(screen, monkeypatch, kind, label):
    from test_station_status_ui import packet
    monkeypatch.setenv('BALLOON_FIELD_AIRFRAME', 'quadtailsitter')
    node, window = screen()
    field = window.station_status.values['airframe']
    assert field.text() == '—'
    monkeypatch.delenv('BALLOON_FIELD_AIRFRAME')
    assert node.recording_context()['expected_airframe'] == 'quadtailsitter'
    window.monitor.accept(dict(packet('telemetry'), mavtype=kind))
    window._station_status_at = 0.
    window.refresh()
    assert field.text() == label and not window.static_buttons['static_launch'].isEnabled()
    window.monitor.received_at -= 8.
    window._station_status_at = 0.
    window.refresh()
    assert field.text() == '—'
    assert node.recording_context()['expected_airframe'] == 'quadtailsitter'


def test_camera_only_sim_never_inherits_field_airframe(screen, monkeypatch):
    monkeypatch.setenv('BALLOON_FIELD_AIRFRAME', 'quadtailsitter')
    node, _ = screen('sensor-sim')
    context = node.recording_context()
    assert context['run_kind'] == 'simulation' and not context.get('expected_airframe')


def test_live_vtol_warning_appears_without_a_manual_check_and_expires(screen):
    node, window = screen()
    from test_station_status_ui import packet
    sample = packet('telemetry')
    sample.update(mavtype='MAV_TYPE_VTOL_QUADROTOR', ssh_state='disabled')
    window.monitor.accept(sample)
    window._station_status_at = 0.
    window.refresh()
    assert '4로터 VTOL' in window.flight_connection.text()
    assert '미지원' in window.flight_connection.text()
    assert '미지원' in window.connection_labels['fc'].text()
    assert not window.static_buttons['static_launch'].isEnabled()
    window.monitor.received_at -= 8.
    window._station_status_at = 0.
    window.refresh()
    assert '4로터 VTOL' not in window.flight_connection.text()
    assert not window.static_buttons['static_launch'].isEnabled()


def test_fc_failure_is_visible_even_when_radio_and_ssh_pass(screen):
    _, window = screen()
    for key in ('video', 'wifi', 'ssh', 'clock', 'telemetry'):
        window.preflight._handle_packet(dict(check=key, state='pass', detail='응답 확인'))
    window.preflight._handle_packet(dict(check='fc', state='fail',
        detail='PX4 응답 · VTOL 기체 설정 · 수평 위치 추정 미준비',
        metrics=dict(connected=True, armed=False, rx_bytes=100, tx_bytes=0)))
    window.preflight.completed_at = time.monotonic()
    window.details_button.setChecked(True)
    window.field_details.setCurrentIndex(0)
    window._refresh_connection_checks()
    assert window.connection_labels['fc'].text() == 'FC 준비 미완료'
    assert '수평 위치' in window.check_detail_labels['fc'].text()
    assert window.check_detail_labels['fc'].isVisible()
    assert window.preflight.results['fc']['metrics']['tx_bytes'] == 0
    assert not window.static_buttons['static_launch'].isEnabled()


def test_live_video_badge_does_not_retain_startup_failure_or_rewrite_preflight(screen, monkeypatch):
    node, window = screen()
    window.preflight._handle_packet(dict(check='video', state='fail', detail='시작 시 영상 미수신'))
    original = dict(window.preflight.results['video'])
    monkeypatch.setattr(node, 'display_image', lambda: object())
    window._refresh_connection_checks()
    label = window.connection_labels['video']
    assert label.text() == '영상 수신' and label.property('checkState') == 'pass'
    assert '시작 시 영상 미수신' in label.toolTip()
    assert window.preflight.results['video'] == original
    assert not window.preflight.connection_ready and not window.static_buttons['static_launch'].isEnabled()
    monkeypatch.setattr(node, 'display_image', lambda: None)
    window._refresh_connection_checks()
    assert label.text() == '영상 실패' and label.property('checkState') == 'fail'


def test_legacy_five_checks_without_fc_cannot_claim_connection_ready(screen):
    screen()
    check = process_check("""
import json
for key in ('video','wifi','ssh','clock','telemetry'):
    print(json.dumps(dict(check=key,state='pass')),flush=True)
print(json.dumps(dict(event='complete',connection_ready=True,flight_ready=False)),flush=True)
""")
    assert check.start()
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert not check.connection_ready
    assert check.results['fc']['state'] == 'fail'


def test_qprocess_start_failure_and_timeout_are_visible_without_blocking(screen):
    screen()
    missing = ConnectionCheck(command=['/does-not-exist/balloon-check'])
    missing.start()
    pump_until(lambda: missing.completed_at is not None)
    assert all(value['state'] == 'fail' for value in missing.results.values())
    check = process_check('import time; time.sleep(30)')
    check.start()
    check.deadline.start(50)
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert not check.connection_ready
    assert '시간 초과' in check.results['ssh']['detail']


def test_qprocess_oversized_output_is_rejected_and_reaped(screen):
    screen()
    check = process_check("import sys,time;sys.stdout.write('x'*70000);sys.stdout.flush();time.sleep(30)")
    check.start()
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert check.results['video']['state'] == 'fail'
    assert len(check._buffer) <= 65536


def test_qprocess_keeps_64k_line_limit_when_multiple_valid_lines_arrive_together(screen):
    screen()
    check = process_check("""import json,sys
packets=[dict(check=key,state='pass',padding='x'*20000) for key in ('video','wifi','ssh','clock','telemetry','fc')]
packets.append(dict(event='complete',connection_ready=True,flight_ready=False))
sys.stdout.write('\\n'.join(json.dumps(packet) for packet in packets)+'\\n');sys.stdout.flush()
""")
    check.start()
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert check.connection_ready and len(check._buffer) <= 65536


def rehearsal_result(**updates):
    transport = [[float(i), 30. * i / 31, 12. * i / 31, .5 + 9.5 * i / 31] for i in range(32)]
    result = dict(event='complete', test_only=True, flight_ready=False, success=True,
        vehicle_source='synthetic_test', frame_id='world_z_up_test', actual_fc_position_observed=False,
        home_world=[0., 0., .5], target_world=[30., 12., 10.],
        path=dict(samples=[dict(position=[0., 0., .5]), dict(position=[30., 12., 10.])],
                  home=[0., 0., .5], goal=[30., 12., 10.]),
        transmitted_points=32, acknowledged_points=32, transport_points=transport,
        plan_sha256=hashlib.sha256(json.dumps(transport, separators=(',', ':')).encode()).hexdigest(),
        start_requested=True, start_acknowledged=True, hold_acknowledged=True,
        remote_positions=[dict(index=0, time_s=0., position=[0., 0., .5])], detail='수신 확인')
    result.update(updates)
    return result


def rehearsal_program(result, completion=None):
    ready = {key: value for key, value in result.items() if key not in ('path', 'home_world', 'target_world')}
    ready['event'] = 'ready'
    return ("import json,sys;print(json.dumps(" + repr(dict(result, event='plan')) + "),flush=True);"
            "print(json.dumps(" + repr(ready) + "),flush=True);"
            "line=sys.stdin.readline();request=json.loads(line);"
            "assert request==" + repr(dict(action='start', plan_sha256=result['plan_sha256'])) + ";"
            "print(json.dumps(" + repr(result if completion is None else completion) + "),flush=True)")


def test_rehearsal_is_manual_and_displays_only_separate_synthetic_path(screen):
    node, window = screen()
    assert not window.rehearsal.running and window.rehearsal.completed_at is None
    assert window.rehearsal_path is None
    assert window.rehearsal.timeout_ms == 75000
    result = rehearsal_result()
    window.rehearsal.command = [sys.executable, '-u', '-c', rehearsal_program(result)]
    before = dict(node.current_usb_status())
    assert window.start_rehearsal()
    pump_until(lambda: window.rehearsal.ready_hash is not None)
    assert not window.rehearsal.success and window.rehearsal_start_button.isEnabled()
    assert '30초 안에 모의 출발' in window.rehearsal_summary.text()
    window.rehearsal_start_button.click()
    assert not window.rehearsal.request_start()  # One stdin start request per run.
    pump_until(lambda: window.rehearsal.completed_at is not None and not window.rehearsal.running)
    assert window.rehearsal.success
    assert window.rehearsal_summary.text() == '경로 32/32 · 모의 출발 ACK · 정지 ACK'
    assert window.field_details.isVisible()
    assert window.field_details.currentIndex() == window.rehearsal_tab
    assert window.rehearsal_path.planned == [[0., 0., .5], [30., 12., 10.]]
    assert list(window.rehearsal_path.xy_line.get_xdata()) == [0., 30.]
    assert window.rehearsal_path.actual == []
    assert window.field_path.planned == []
    assert node.current_usb_status() == before
    assert not window.static_buttons['static_launch'].isEnabled()
    assert '실행 설정 없음' in window.flight_connection.text()
    assert not window.rehearsal_start_button.isEnabled() and not window.rehearsal_cancel_button.isEnabled()
    window.resize(1440, 900)
    window.details_button.setChecked(True)
    window.field_details.setCurrentIndex(2)
    QtWidgets.QApplication.processEvents()
    window.rehearsal_path.canvas.draw()
    assert window.rehearsal_path.canvas.height() >= 300
    # Only the 3-D view is drawn; the 2-D views are kept for data but hidden.
    assert not window.rehearsal_path.xy.get_visible()
    assert window.rehearsal_path.xyz.get_tightbbox(window.rehearsal_path.canvas.get_renderer()).y0 >= 0
    scroll = window.field_details.widget(window.rehearsal_tab)
    assert isinstance(scroll, QtWidgets.QScrollArea)
    assert scroll.verticalScrollBar().maximum() > 0
    scroll.ensureWidgetVisible(window.rehearsal_path.summary)
    QtWidgets.QApplication.processEvents()
    assert not window.rehearsal_path.summary.visibleRegion().isEmpty()


@pytest.mark.parametrize('updates', [
    dict(test_only=False), dict(flight_ready=True), dict(success=False),
    dict(vehicle_source='gps'), dict(frame_id='world'), dict(actual_fc_position_observed=True),
    dict(transmitted_points=1), dict(acknowledged_points=1), dict(acknowledged_points=True),
    dict(transport_points=[]),
    dict(start_requested=False), dict(start_acknowledged=False), dict(hold_acknowledged=False),
    dict(start_acknowledged=1), dict(hold_acknowledged=None),
    dict(plan_sha256='not-a-digest'), dict(home_world=[True, 0, 0]),
    dict(target_world=[float('nan'), 0, 0]), dict(remote_positions=[]),
    dict(remote_positions=[dict(index=0, time_s=0., position=[float('inf'), 0, 0])]),
    dict(path=dict(samples=[dict(position=[0, 0, 0])], home=[0, 0, 0], goal=[1, 0, 0]))])
def test_rehearsal_rejects_non_test_or_malformed_complete_metadata(updates):
    assert not RehearsalCheck.valid_result(rehearsal_result(**updates))


def test_rehearsal_plan_shows_before_ack_without_claiming_completion_and_clears_on_cancel(screen):
    node, window = screen()
    plan = {key: value for key, value in rehearsal_result(event='plan').items()
            if key not in ('success', 'transmitted_points', 'acknowledged_points', 'remote_positions',
                           'start_requested', 'start_acknowledged', 'hold_acknowledged')}
    program = ('import json,time;print(json.dumps(' + repr(plan) + '),flush=True);time.sleep(30)')
    window.rehearsal.command = [sys.executable, '-u', '-c', program]
    assert window.start_rehearsal()
    pump_until(lambda: window.rehearsal.preview is not None)
    assert window.field_details.isVisible() and window.field_details.currentIndex() == window.rehearsal_tab
    assert window.rehearsal.running and not window.rehearsal.success
    assert window.rehearsal.result is None and window.rehearsal.completed_at is None
    assert window.rehearsal_summary.text() == '모의 경로 2점 · Pi 수신 대기'
    assert window.rehearsal_path.planned == [[0., 0., .5], [30., 12., 10.]]
    assert window.field_path.planned == [] and not node.static_action_allowed('static_launch')
    window.rehearsal.stop()
    pump_until(lambda: not window.rehearsal.running)
    assert window.rehearsal.preview is None and window.rehearsal.result is None
    assert window.rehearsal_path.planned == []
    assert 'ACK' not in window.rehearsal_summary.text()


@pytest.mark.parametrize('updates', [dict(test_only=False), dict(flight_ready=True),
    dict(vehicle_source='gps'), dict(frame_id='world'), dict(actual_fc_position_observed=True),
    dict(plan_sha256='bad'), dict(home_world=[True, 0, 0]), dict(target_world=[float('nan'), 0, 0])])
def test_rehearsal_plan_preview_rejects_non_test_or_invalid_geometry(updates):
    assert not RehearsalCheck.valid_preview(rehearsal_result(event='plan', **updates))


@pytest.mark.parametrize('updates', [dict(plan_sha256='b'*64), dict(acknowledged_points=31),
    dict(test_only=False), dict(actual_fc_position_observed=None), dict(transport_points=[])])
def test_rehearsal_invalid_ready_never_enables_manual_start(screen, updates):
    _, window = screen()
    plan = rehearsal_result(event='plan')
    ready = rehearsal_result(event='ready', **updates)
    window.rehearsal.command = [sys.executable, '-u', '-c',
        'import json,time;print(json.dumps(' + repr(plan) + '),flush=True);'
        'print(json.dumps(' + repr(ready) + '),flush=True);time.sleep(30)']
    window.start_rehearsal()
    pump_until(lambda: '출발 차단' in window.rehearsal.detail)
    assert not window.rehearsal_start_button.isEnabled()
    assert not window.rehearsal.request_start()
    window.rehearsal_cancel_button.click()
    pump_until(lambda: not window.rehearsal.running)
    assert window.rehearsal.ready_hash is None and not window.rehearsal.start_sent


def test_rehearsal_transport_must_match_hash_and_returned_index_position_time():
    result = rehearsal_result()
    assert RehearsalCheck.valid_result(result)
    result['remote_positions'][0]['time_s'] = 1.
    assert not RehearsalCheck.valid_result(result)
    result = rehearsal_result()
    result['remote_positions'][0]['position'][0] = 1.
    assert not RehearsalCheck.valid_result(result)
    result = rehearsal_result()
    result['transport_points'][1][1] += 1.
    assert not RehearsalCheck.valid_result(result)


@pytest.mark.parametrize('changed', ['plan_sha256', 'path', 'home_world', 'target_world'])
def test_rehearsal_completion_must_match_the_plan_approved_by_manual_start(screen, changed):
    _, window = screen()
    original = rehearsal_result()
    altered = json.loads(json.dumps(original))
    if changed == 'plan_sha256':
        altered['transport_points'][-1][1] += 1.
        altered['plan_sha256'] = hashlib.sha256(json.dumps(altered['transport_points'], separators=(',', ':')).encode()).hexdigest()
    elif changed == 'path':
        altered['path']['samples'][-1]['position'][0] += 1.
    else:
        altered[changed][0] += 1.
    assert RehearsalCheck.valid_result(altered)  # Individually valid, but not the approved plan.
    window.rehearsal.command = [sys.executable, '-u', '-c', rehearsal_program(original, altered)]
    window.start_rehearsal()
    pump_until(lambda: window.rehearsal.ready_hash is not None)
    window.rehearsal_start_button.click()
    pump_until(lambda: window.rehearsal.completed_at is not None and not window.rehearsal.running)
    assert not window.rehearsal.success and window.rehearsal.result is None
    assert window.rehearsal_path.planned == []


def test_field_path_overview_retains_all_samples_and_uses_equal_xy_units(screen):
    screen()
    plot = PathOverview()
    points = [[i / 2., (i / 4.) ** 2, .5 + i / 10.] for i in range(65)]
    plan = dict(samples=[dict(position=p, time_s=i*.1) for i, p in enumerate(points)], planning_ms=3.2)
    plot.resize(660, 600)
    plot.show()
    plot.set_path(plan, [32.5, 260., 7.], '모의 좌표')
    QtWidgets.QApplication.processEvents()
    assert len(plot.xy_line.get_xdata()) == 65 and len(plot.xyz_line.get_data_3d()[0]) == 65
    assert plot.xy.get_aspect() == 1.
    assert plot.xyz.get_zlabel() == 'Z [m]'
    assert list(plot.xyz_line.get_data_3d()[2]) == [p[2] for p in points]
    assert all(word in plot.summary.text() for word in ('길이', '고도', '예상 이동 6.4 s', '계산 3.2 ms'))
    plot.set_path(dict(samples=[dict(position=p) for p in
                  ([0., 0., 0.], [5., 0., 1.], [10., 0., 2.])]), [5., 0., 1.])
    assert tuple(list(axis) for axis in plot.markers[1][1].get_data_3d()) == ([5.], [0.], [1.])
    plot.set_path({})
    assert not len(plot.xy_line.get_xdata()) and not len(plot.xyz_line.get_data_3d()[0])
    assert all(not len(line.get_data_3d()[0]) for _, line in plot.markers)
    plot.close()


@pytest.mark.parametrize('details', [False, True])
@pytest.mark.parametrize('points', [
    [[3., 0., -1.], [3., 0., 2.], [45., 20., 18.]],
    [[-1200., -800., -20.], [-1200., -800., 45.]],
])
def test_visible_xy_and_xyz_axes_fit_laptop_viewport(screen, points, details):
    node, window = screen()
    packet = rough_path_packet()
    packet['path'] = dict(samples=[dict(position=p) for p in points])
    packet['target_world'] = points[-1]
    usb_workflow(node, rough_preview=packet)
    window.resize(1366, 768)
    window.details_button.setChecked(details)
    window.field_details.setCurrentIndex(window.path_tab)
    window.path_tabs.setCurrentWidget(window.field_path)
    window.refresh()
    QtWidgets.QApplication.processEvents()
    plot = window.field_path
    plot.canvas.draw()
    renderer = plot.canvas.get_renderer()
    bounds = plot.canvas.figure.bbox
    assert not plot.xy.get_visible() and not plot.altitude.get_visible()  # 3-D only
    for axes in (plot.xyz,):
        assert axes.get_visible()
        ticks = axes.get_xticklabels()
        assert any(tick.get_visible() and tick.get_text() for tick in ticks)
        extent = axes.get_tightbbox(renderer)
        assert extent.x0 >= bounds.x0 - 1 and extent.x1 <= bounds.x1 + 1
        assert extent.y0 >= bounds.y0 - 1 and extent.y1 <= bounds.y1 + 1
    assert plot.canvas.visibleRegion().boundingRect() == plot.canvas.rect()
    assert window.size() == QtCore.QSize(1366, 768)


@pytest.mark.parametrize('size', [(1366, 768), (1440, 900)])
@pytest.mark.parametrize('details', [False, True])
@pytest.mark.parametrize('points', [
    [[3., 0., -1.], [3., 0., 2.], [12., 5., 8.]],
    [[3., 0., -1.], [3., 0., 2.], [-12., -5., -8.]],
    [[3., 0., -1.], [3., 0., 2.], [45., 20., 18.]],
    [[-1200., -800., -20.], [-1200., -800., 45.]],
])
def test_projected_3d_tick_labels_do_not_overlap_in_laptop_viewport(screen, size, details, points):
    node, window = screen()
    packet = rough_path_packet(path=dict(samples=[dict(position=p) for p in points]),
                               target_world=points[-1])
    usb_workflow(node, rough_preview=packet)
    window.resize(*size)
    window.details_button.setChecked(details)
    window.field_details.setCurrentIndex(window.path_tab)
    window.path_tabs.setCurrentWidget(window.field_path)
    window.refresh()
    QtWidgets.QApplication.processEvents()
    plot = window.field_path
    plot.canvas.draw()
    renderer = plot.canvas.get_renderer()
    all_bounds = []
    for name, axis in zip('XYZ', (plot.xyz.xaxis, plot.xyz.yaxis, plot.xyz.zaxis)):
        low, high = axis.get_view_interval()
        # Every grid line keeps its tick; labels that would overlap are blanked.
        labels = [tick.label1 for tick in axis.get_major_ticks()
                  if low <= tick.get_loc() <= high and tick.label1.get_visible() and tick.label1.get_text()]
        assert labels
        bounds = [label.get_window_extent(renderer) for label in labels]
        all_bounds.extend(bounds)
        for left, right in zip(bounds, bounds[1:]):
            assert not left.overlaps(right), (name, [label.get_text() for label in labels])
    for index, bounds in enumerate(all_bounds):
        assert not any(bounds.overlaps(other) for other in all_bounds[index+1:])
    assert (plot.xyz.elev, plot.xyz.azim) == (24, -60)
    assert tuple(list(values) for values in plot.xyz_line.get_data_3d()) == tuple(map(list, zip(*[(-p[1], p[0], p[2]) for p in points])))


def test_projected_3d_ticks_return_when_more_space_is_available(screen):
    node, window = screen()
    usb_workflow(node, rough_preview=rough_path_packet())
    window.resize(1366, 768)
    window.details_button.setChecked(True)
    window.field_details.setCurrentIndex(window.path_tab)
    window.path_tabs.setCurrentWidget(window.field_path)
    window.refresh()
    QtWidgets.QApplication.processEvents()
    plot = window.field_path
    plot.canvas.draw()
    axes = (plot.xyz.xaxis, plot.xyz.yaxis, plot.xyz.zaxis)
    small_counts = [len(axis.get_majorticklocs()) for axis in axes]
    limits = (plot.xyz.get_xlim(), plot.xyz.get_ylim(), plot.xyz.get_zlim())
    # Use the actual full-screen viewport for expansion.
    window.resize(2528, 1525)
    window.details_button.setChecked(False)
    QtWidgets.QApplication.processEvents()
    plot.canvas.draw()
    large_counts = [len(axis.get_majorticklocs()) for axis in axes]
    from balloon_locator.hardware_ui import XYZ_GRID_CELLS
    # Labels sit on the grid lines; a larger view only removes thinning, never adds off-grid labels.
    assert all(2 <= count <= XYZ_GRID_CELLS+1 for count in large_counts)
    assert sum(large_counts) >= sum(small_counts)
    assert (plot.xyz.get_xlim(), plot.xyz.get_ylim(), plot.xyz.get_zlim()) == limits
    assert (plot.xyz.elev, plot.xyz.azim) == (24, -60)


def test_hardware_path_does_not_redraw_hidden_legacy_views(screen, monkeypatch):
    node, window = screen()
    usb_workflow(node, rough_preview=rough_path_packet())
    def forbidden(*args, **kwargs):
        pytest.fail('hidden legacy path redraw duplicates hardware plots')
    monkeypatch.setattr(window.flight_3d, 'set_path', forbidden)
    monkeypatch.setattr(window.plot, 'update', forbidden)
    window.refresh()
    assert window.field_path.planned


def test_unchanged_path_is_validated_once_but_new_or_stale_status_replaces_it(screen, monkeypatch):
    import balloon_locator.hardware_ui as ui
    node, window = screen()
    points = [[3. + i * .05, 0., 2.] for i in range(1132)]
    mission = dict(state='preview_only', geometry_ready=True, command_ready=False,
                   target_world=points[-1], path=dict(samples=[dict(position=p) for p in points]))
    usb_workflow(node, mission=mission)
    positions = {id(row['position']) for row in node.usb_status['mission']['path']['samples'][1:-1]}
    checked = []
    original = ui.vector

    def count_validation(value):
        if id(value) in positions:
            checked.append(value)
        return original(value)

    monkeypatch.setattr(ui, 'vector', count_validation)
    window.refresh()
    assert len(checked) == len(points) - 2  # Endpoints also supply the plot markers.
    assert window.field_path.planned == points
    checked.clear()
    for _ in range(5):
        window.refresh()
    assert checked == []  # Video repaint must not rescan the same incoming path.

    mission['path']['samples'][0]['position'] = [3., None, 2.]
    usb_workflow(node, mission=mission)
    window.refresh()
    assert window.field_path.planned == []
    mission['path']['samples'][0]['position'] = points[0]
    usb_workflow(node, mission=mission)
    window.refresh()
    assert window.field_path.planned == points
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert window.field_path.planned == []


def test_rehearsal_start_ack_without_hold_never_leaves_success_display(screen):
    _, window = screen()
    result = rehearsal_result(hold_acknowledged=False)
    program = 'import json;print(json.dumps(' + repr(result) + '),flush=True)'
    window.rehearsal.command = [sys.executable, '-u', '-c', program]
    window.start_rehearsal()
    pump_until(lambda: window.rehearsal.completed_at is not None and not window.rehearsal.running)
    assert not window.rehearsal.success and window.rehearsal.result is None
    assert window.rehearsal_path is None
    assert window.rehearsal_summary.text().startswith('시험 미완료')
    assert '모의 출발 ACK · 정지 ACK' not in window.rehearsal_summary.text()


@pytest.mark.parametrize('ending', ['raise SystemExit(1)', "print('{}',flush=True)"])
def test_rehearsal_requires_normal_exit_and_valid_complete_event(screen, ending):
    screen()
    good = ('import json;print(json.dumps(' + repr(rehearsal_result()) + '),flush=True);'
            if 'SystemExit' in ending else '')
    check = RehearsalCheck(command=[sys.executable, '-u', '-c', good + ending])
    check.start()
    pump_until(lambda: check.completed_at is not None and not check.running)
    assert not check.success and check.result is None


def test_rehearsal_progress_does_not_freeze_ui_and_serial_checks_are_exclusive(screen):
    node, window = screen(ui_timers=True)
    node.receive_image(frame(node))
    usb_workflow(node, gimbal_control=dict(phase='locked', lock_requested=True))
    program = "import time;print('{\"event\":\"progress\",\"stage\":\"send\",\"detail\":\"전송 중\"}',flush=True);time.sleep(30)"
    window.rehearsal.command = [sys.executable, '-u', '-c', program]
    assert window.start_rehearsal()
    pump_until(lambda: window.rehearsal.detail == '전송 중')
    assert not window.rehearsal_button.isEnabled() and not window.check_button.isEnabled()
    assert window._auto_check_deadline is None
    window.start_connection_check()
    assert not window.preflight.running
    window.refresh()
    assert window.camera_label.pixmap() is not None
    assert window.static_buttons['static_abort'].isEnabled()
    assert window.static_buttons['static_unlock'].isEnabled()
    window.rehearsal.stop()
    pump_until(lambda: not window.rehearsal.running)
    window.preflight.command = [sys.executable, '-u', '-c', 'import time;time.sleep(30)']
    window.start_connection_check()
    pump_until(lambda: window.preflight.running)
    assert not window.start_rehearsal()
    assert not window.rehearsal_button.isEnabled()
    window.preflight.stop()
    pump_until(lambda: not window.preflight.running)


def test_rehearsal_timeout_and_window_close_reap_process(screen):
    _, window = screen()
    window.rehearsal.command = [sys.executable, '-u', '-c', 'import time;time.sleep(30)']
    window.start_rehearsal()
    window.rehearsal.deadline.start(50)
    pump_until(lambda: window.rehearsal.completed_at is not None and not window.rehearsal.running)
    assert not window.rehearsal.success and '시간 초과' in window.rehearsal_summary.text()
    window.start_rehearsal()
    pump_until(lambda: window.rehearsal.running)
    before = time.monotonic()
    window.close()
    assert time.monotonic() - before < .1
    pump_until(lambda: not window.rehearsal.running and not window.isVisible(), timeout=3.)


def test_failed_and_aged_checks_never_hide_local_video_or_disable_stop_unlock(screen):
    node, window = screen()
    image = frame(node)
    node.receive_image(image)
    usb_workflow(node, gimbal_control=dict(phase='locked', lock_requested=True))
    checked = time.monotonic()
    window.preflight.results = {key:dict(state='pass',detail='응답 확인',checked_at=checked)
                                for key in ('video','wifi','ssh','clock','telemetry','fc')}
    window.preflight.results['ssh']['state'] = 'fail'
    window.preflight.completed_at = checked
    window.refresh()
    assert window.connection_labels['ssh'].text() == 'SSH 실패'
    assert window.camera_label.pixmap() is not None
    assert window.static_buttons['static_abort'].isEnabled()
    assert window.static_buttons['static_unlock'].isEnabled()
    assert window.static_buttons['static_preview'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()
    window.preflight.results['wifi']['checked_at'] -= 61
    window.refresh()
    assert window.connection_labels['wifi'].text() == '네트워크 확인'
    assert '마지막 점검 결과' in window.connection_labels['wifi'].toolTip()
    assert window.check_summary.text() == '마지막 점검 결과 · 미완료'
    node.received['image'] -= 3_000_000_000
    window.refresh()
    assert window.connection_labels['video'].text() == '영상 실패'
    assert window.camera_label.pixmap() is None


def test_completed_connection_checks_remain_history_after_sixty_seconds(screen):
    node, window = screen()
    node.receive_image(frame(node))
    checked = time.monotonic()-61.
    window.preflight.results = {key: dict(state='pass', detail='응답 확인', checked_at=checked)
                                for key in ('video', 'wifi', 'ssh', 'clock', 'telemetry', 'fc')}
    window.preflight.completed_at = checked
    window.preflight.connection_ready = True
    window.refresh()
    assert window.check_summary.text() == '마지막 연결 점검 · 수신 확인, 비행 미검증'
    assert all(label.property('checkState') == 'pass'
               for key, label in window.connection_labels.items() if key not in ('fc', 'telemetry'))
    assert window.connection_labels['telemetry'].text() == '텔레메트리 점검 이력'
    assert window.connection_labels['telemetry'].property('checkState') != 'pass'
    assert window.connection_labels['fc'].text() == 'FC 점검 이력'
    assert window.connection_labels['fc'].property('checkState') != 'pass'
    assert all('마지막 점검 결과' in label.toolTip() for label in window.connection_labels.values())
    assert not window.static_buttons['static_launch'].isEnabled()  # Checks alone never authorize flight.


def test_radio_badge_uses_reply_age_separately_from_fc_heartbeat(screen):
    from test_station_status_ui import packet
    _, window = screen()
    old = dict(state='pass', detail='점검 완료', checked_at=time.monotonic() - 12.)
    window.preflight.results['telemetry'] = old
    sample = dict(packet('telemetry'), heartbeat_age_sec=3., radio_session_age_sec=.5)
    window.monitor.accept(sample)
    window._station_status_at = 0.
    window.refresh()
    label = window.connection_labels['telemetry']
    assert label.text() == '텔레메트리 수신'
    assert label.property('checkState') == 'pass'
    assert window._live_fc_status is None
    window.monitor.received_at -= 3.8
    window._station_status_at = 0.
    window.refresh()
    assert label.text() == '텔레메트리 점검 이력'
    assert label.property('checkState') != 'pass'
    assert window.preflight.results['telemetry'] == old


def test_preflight_status_is_display_only_and_uses_original_local_time(screen):
    from test_station_status_ui import packet
    _, window = screen()
    sample = dict(packet('telemetry'), radio_session_age_sec=.2, heartbeat_age_sec=.1)
    def status(stamp):
        window.preflight._handle_packet(dict(check='fc', state='running', detail='RF 점검',
            metrics=dict(fc_status=sample, sample_monotonic=stamp, flight_ready=False)))
        window._station_status_at = 0.
        window.refresh()
    status(time.monotonic())
    assert window._live_fc_status is not None and window._live_rf
    assert not window.preflight.connection_ready and not window.static_buttons['static_launch'].isEnabled()
    assert window.monitor.packet is None
    status(time.monotonic()-3.)
    assert window._live_fc_status is None and window._live_rf
    status(time.monotonic()-5.)
    assert window._live_fc_status is None and not window._live_rf
    status(time.monotonic()+5.)
    assert window._live_fc_status is None and not window._live_rf
    window.monitor.accept(dict(sample, mode='NEWER'))
    status(time.monotonic()-1.)
    assert window._live_fc_status['mode'] == 'NEWER'


def test_window_close_terminates_unresponsive_check_without_gui_wait(screen):
    _, window = screen()
    window.preflight.command = [sys.executable, '-u', '-c',
        "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);print('{}',flush=True);time.sleep(30)"]
    window.start_connection_check()
    pump_until(lambda: window.preflight.process.state() == QtCore.QProcess.Running)
    # Wait until the child installed its SIGTERM handler.
    until = time.monotonic() + .12
    pump_until(lambda: time.monotonic() >= until)
    heartbeat = []
    timer = QtCore.QTimer()
    timer.timeout.connect(lambda: heartbeat.append(time.monotonic()))
    timer.start(10)
    before = time.monotonic()
    window.close()
    assert time.monotonic() - before < .1
    pump_until(lambda: not window.preflight.running and not window.isVisible(), timeout=3.)
    timer.stop()
    assert len(heartbeat) >= 20


@pytest.mark.parametrize('quit_signal', [signal.SIGINT, signal.SIGTERM, None])
@pytest.mark.parametrize('runner', ['preflight', 'rehearsal', 'prepare'])
def test_actual_ui_signal_shutdown_allows_runner_to_reap_child(quit_signal, runner):
    """Use a local probe process, never SSH, serial or the real preflight."""
    with tempfile.TemporaryDirectory(prefix='balloon-ui-shutdown-') as temporary:
        ready, cleaned = Path(temporary, 'ready'), Path(temporary, 'cleaned')
        probe = f'''
import os, signal, subprocess, sys, time
from pathlib import Path
def cancel(*_):
    raise KeyboardInterrupt()
signal.signal(signal.SIGTERM, cancel)
child = subprocess.Popen([sys.executable, '-c', 'import time;time.sleep(30)'], start_new_session=True)
try:
    Path({str(ready)!r}).write_text(str(child.pid))
    time.sleep(30)
except KeyboardInterrupt:
    pass
finally:
    child.terminate()
    child.wait(timeout=1)
    Path({str(cleaned)!r}).write_text('reaped')
'''
        request = dict(action='prepare', field_profile_revision='shutdown-test', home_source='manual_user',
                       frame_id='world_z_up', target_source='usb_ukf', target_stamp_sec=1.,
                       home_world=[0., 0., 0.], target_world=[1., 0., 0.], local_geometry_ready=True,
                       command_ready=False, plan=dict(model='cubic_bezier_quintic_v1', frame_id='world',
                       target_world=[1., 0., 0.],
                       home=[0., 0., 0.], goal=[1., 0., 0.], duration_s=1., segments=[dict(phase='approach',
                       start_time_s=0., duration_s=1., control_points=[[0., 0., 0.]]*2+[[1., 0., 0.]]*2)]))
        starter = {'preflight': 'self.start_connection_check', 'rehearsal': 'self.start_rehearsal',
                   'prepare': 'lambda: self.prepare.start(' + repr(request) + ')'}[runner]
        program = f'''
import sys
import balloon_locator.hardware_ui as ui
original = ui.StationDashboard
class LocalProbeDashboard(original):
    def __init__(self, node, **kwargs):
        kwargs[{runner + '_command'!r}] = [sys.executable, '-u', '-c', {probe!r}]
        kwargs['monitor_command'] = None
        super().__init__(node, **kwargs)
        ui.QtCore.QTimer.singleShot(20, {starter})
        if {quit_signal is None!r}:
            ui.QtCore.QTimer.singleShot(1200, ui.QtWidgets.QApplication.instance().quit)
ui.StationDashboard = LocalProbeDashboard
raise SystemExit(ui.main(['--mode', 'usb']))
'''
        env = dict(os.environ, QT_QPA_PLATFORM='offscreen', ROS_DOMAIN_ID='230',
                   ROS_LOCALHOST_ONLY='1', ROS_LOG_DIR=temporary)
        proc = subprocess.Popen([sys.executable, '-u', '-c', program], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        child_pid = None
        try:
            until = time.monotonic() + 8
            while not ready.exists() and proc.poll() is None and time.monotonic() < until:
                time.sleep(.01)
            assert ready.exists(), (proc.returncode, proc.communicate(timeout=1)[1]) if proc.poll() is not None else 'UI probe did not start'
            child_pid = int(ready.read_text())
            if quit_signal is not None:
                proc.send_signal(quit_signal)
            _, stderr = proc.communicate(timeout=5)
            assert proc.returncode == 0, stderr
            assert cleaned.read_text() == 'reaped'
            assert not Path(f'/proc/{child_pid}').exists()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)
            if child_pid is not None and Path(f'/proc/{child_pid}').exists():
                os.killpg(child_pid, signal.SIGKILL)


def test_usb_gimbal_status_describes_commands_and_expires(screen):
    node, window = screen()
    for state, label in [('disabled', '영상만'), ('waiting', '제어 대기'),
                         ('ready', '제어 연결'), ('tracking', '조준 명령 중')]:
        node.receive_usb_status(String(data=json.dumps(dict(gimbal=state,
            gimbal_reason='attitude received; physical tracking not verified'))))
        window.refresh()
        assert label in window.turret_feedback.text()
        assert '실제 중앙 정렬은 영상으로 확인' in window.turret_feedback.text()
        assert '화면 반전은 제어축을 바꾸지 않음' in window.turret_feedback.text()
        assert label in window.operation_status.toolTip()
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert '상태 수신 대기' in window.turret_feedback.text()
    assert '조준 명령 중' not in window.turret_feedback.text()


def usb_workflow(node, **updates):
    packet = dict(usb_session_id='camera-session', gimbal='ready',
                  gimbal_control=dict(phase='tracking', can_lock=True, lock_requested=False),
                  mission=dict(state='waiting', reason='calibration_missing', command_ready=False))
    packet.update(updates)
    node.receive_usb_status(String(data=json.dumps(packet)))
    return packet


def fixed_local_path(node, **mission_changes):
    home, target = [3., 0., 0.], [12., 5., 8.]
    plan = dict(model='cubic_bezier_quintic_v1', frame_id='world', home=home, goal=target,
                target_world=list(target),
                duration_s=5., segments=[dict(phase='approach', start_time_s=0., duration_s=5.,
                control_points=[home, [6., 0., 3.], [9., 4., 7.], target])],
                samples=[dict(position=home), dict(position=target)])
    stamp = node.get_clock().now().nanoseconds * 1e-9 - 5.
    mission = dict(state='expired', geometry_ready=True, command_ready=False,
                   home_source='manual_user', field_profile_revision='field-test',
                   calibration_revision='cal-test', measurement_stamp=stamp, expires_at=stamp+.5,
                   target_world=target, path=plan)
    mission.update(mission_changes)
    # Synthetic camera reference: world origin, north along +X; not FC home.
    x, y, z = mission['target_world']
    mission.setdefault('target_ned', [x, -y, -z])
    return usb_workflow(node, mission=mission, field_profile_revision='field-test', video='live', capture='streaming',
                        gimbal_control=dict(phase='locked', lock_requested=True, zoom_generation=2))


def prepare_result(request, **changes):
    from balloon_locator.station_prepare import compact, digest, metadata, normalize
    envelope = normalize(request)
    result = dict(event='complete', success=True, state='preview_staged', plan_sha256=digest(envelope),
                  curve_validation='finite_pvaj_c2_v1',
                  acknowledged_segments=len(envelope['plan']['segments']),
                  acknowledged_bytes=len(compact(envelope).encode()), retries=0, **metadata(envelope))
    result.update(upload_elapsed_s=2., payload_bytes_per_sec=result['acknowledged_bytes']/2.,
                  payload_bits_per_sec=result['acknowledged_bytes']*4.)
    result.update(changes)
    return result


def prepare_program(request, result=None, ending=''):
    from balloon_locator.station_prepare import normalize
    complete = prepare_result(request) if result is None else result
    return ('import json,sys,time;request=json.loads(sys.stdin.readline());'
            'assert request==' + repr(normalize(request)) + ';assert sys.stdin.read()=="";'
            'print(json.dumps(dict(event="progress",stage="prepare")),flush=True);'
            'print(json.dumps(' + repr(complete) + '),flush=True);' + ending)


def held_result(request, **changes):
    return prepare_result(request, event='held', held=True, lease_seconds=4.,
                          hold_remaining_s=30., heartbeat_seq=1, **changes)


def released_result(request, **changes):
    result = prepare_result(request, event='released', state='released', held=False,
                            remote_cleared=True, reason='cancelled')
    result.update(changes)
    return result


def holding_program(request, release=None, ending='time.sleep(30)'):
    from balloon_locator.station_prepare import normalize
    released = released_result(request) if release is None else release
    return ('import json,sys,time,signal\n'
            'request=json.loads(sys.stdin.readline())\n'
            f'assert request=={normalize(request)!r}\n'
            'def cancel(*_):\n'
            f'    print(json.dumps({released!r}),flush=True)\n'
            '    raise SystemExit(130)\n'
            'signal.signal(signal.SIGTERM,cancel)\n'
            f'print(json.dumps({held_result(request)!r}),flush=True)\n' + ending)


def start_holding(window, request, **kwargs):
    window.prepare.command = [sys.executable, '-u', '-c', holding_program(request, **kwargs), '--hold']
    assert window.start_prepare()
    pump_until(lambda: window.prepare.held)


def test_prepare_hold_keeps_process_and_cancel_alive_without_enabling_flight(screen):
    node, window = screen()
    original = fixed_local_path(node)
    assert '--hold' in window.prepare.command
    request = window._prepare_input()
    start_holding(window, request)
    assert window.prepare.running and window.prepare.success
    assert window.prepare_cancel_button.isEnabled()
    assert not window.prepare_button.isEnabled() and not window.check_button.isEnabled()
    assert not window.rehearsal_button.isEnabled()
    assert window.prepare_summary.text().startswith('Pi 경로 보관 · 곡선 검사 통과 · 비행 미준비 · 30초')
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window.prepare.request['target_stamp_sec'] == original['mission']['measurement_stamp']
    # Only a fresh, increasing RF acknowledgement extends the local lease.
    next_packet = dict(held_result(request), heartbeat_seq=2, hold_remaining_s=29.)
    window.prepare._handle_packet(next_packet)
    assert window.prepare._heartbeat_seq == 2 and '29초' in window.prepare_summary.text()
    window.prepare_cancel_button.click()
    assert not window.prepare.held and not window.prepare.success
    pump_until(lambda: not window.prepare.running)
    assert window.prepare.release['remote_cleared'] is True
    assert 'Pi 폐기 확인' in window.prepare_summary.text()
    assert node.current_usb_status() == original


def test_prepare_hold_expiry_preserves_only_receipt_history(screen):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    release = released_result(request, reason='hold_expired')
    ending = (f'time.sleep(.1)\nprint(json.dumps({release!r}),flush=True)\n'
              f'print(json.dumps({dict(release, event="complete")!r}),flush=True)')
    start_holding(window, request, ending=ending)
    pump_until(lambda: not window.prepare.running)
    assert window.prepare.success and window.prepare.result is not None
    assert not window.prepare.held and not window.prepare_cancel_button.isEnabled()
    assert '보관 종료' in window.prepare_summary.text() and '경로 수신 확인 이력' in window.prepare_summary.text()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('action,expected_command', [('static_abort', 'stop'), ('static_unlock', 'unlock')])
@pytest.mark.parametrize('stage', ['uploading', 'holding', 'receipt'])
def test_camera_stop_or_unlock_revokes_pi_path_before_camera_ack(screen, action, expected_command, stage):
    node, window = screen()
    original = fixed_local_path(node)
    request = window._prepare_input()
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(
        (json.loads(message.data), window.prepare.held, window.prepare.success)))
    if stage == 'holding':
        start_holding(window, request)
    else:
        window.prepare.command = [sys.executable, '-u', '-c', prepare_program(
            request, result={'event': 'progress', 'stage': 'prepare'} if stage == 'uploading' else None,
            ending='time.sleep(30)' if stage == 'uploading' else '')]
        assert window.start_prepare()
        if stage == 'uploading':
            pump_until(lambda: '고정 경로 전달 확인 중' in window.prepare.detail and window.prepare.running)
        else:
            pump_until(lambda: window.prepare.success and not window.prepare.running)
    window.refresh()
    assert window.static_buttons[action].isEnabled()
    window.static_buttons[action].click()
    assert window.prepare._aborted and not window.prepare.held and not window.prepare.success
    assert window.prepare.result is None
    assert sent and sent[-1][0]['action'] == expected_command
    assert sent[-1][1:] == (False, False)  # Revoked before publishing the camera request.
    # Continued old locked status and even a missing camera ACK cannot restore
    # a path the user has just cancelled.
    node.receive_usb_status(String(data=json.dumps(original)))
    node.usb_pending['deadline'] = time.monotonic() - 1.
    node.poll_command()
    window.refresh()
    assert not window.prepare.held and not window.prepare.success
    pump_until(lambda: not window.prepare.running)
    assert not window.prepare.success and not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('detail', ['텔레메트리 USB 없음', '텔레메트리 포트 접근 권한 없음', 'Pi SSH 기동 실패'])
def test_prepare_hold_failure_before_first_ack_preserves_backend_reason(screen, detail):
    from balloon_locator.station_prepare import metadata
    node, window = screen()
    fixed_local_path(node)
    failure = dict(metadata(), event='complete', state='failed', success=False, detail=detail)
    program = ('import json,sys;json.loads(sys.stdin.readline());'
               f'print(json.dumps({failure!r}),flush=True);raise SystemExit(1)')
    window.prepare.command = [sys.executable, '-u', '-c', program, '--hold']
    assert window.start_prepare()
    pump_until(lambda: not window.prepare.running)
    assert detail in window.prepare_summary.text()
    assert not window.prepare.held and not window.prepare.success and window.prepare.result is None
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('success', [False, True])
def test_prepare_hold_complete_without_release_immediately_revokes_acknowledged_hold(screen, success):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    start_holding(window, request)
    packet = prepare_result(request, success=success, state='preview_staged' if success else 'failed',
                            detail='조기 완료 응답')
    window.prepare._handle_packet(packet)
    assert not window.prepare.held and not window.prepare.success and window.prepare.result is None
    assert window.prepare._aborted
    pump_until(lambda: not window.prepare.running)
    assert not window.prepare.success


@pytest.mark.parametrize('changes', [dict(held=False), dict(lease_seconds=True), dict(lease_seconds=5.),
    dict(hold_remaining_s=-1.), dict(hold_remaining_s=31.), dict(hold_remaining_s=float('nan')),
    dict(heartbeat_seq=True), dict(heartbeat_seq=1), dict(heartbeat_seq=0), dict(plan_sha256='wrong'),
    dict(execution_enabled=True)])
def test_prepare_hold_invalid_or_replayed_ack_cannot_extend_lease(screen, changes):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    start_holding(window, request)
    packet = dict(held_result(request), heartbeat_seq=2)
    packet.update(changes)
    window.prepare._handle_packet(packet)
    assert not window.prepare.held and window.prepare._aborted
    pump_until(lambda: not window.prepare.running)
    assert not window.prepare.success


@pytest.mark.parametrize('failure', ['stale_ack', 'exit_without_release', 'link_lost'])
def test_prepare_hold_loss_never_leaves_current_memory_claim(screen, failure):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    release = released_result(request, reason='link_lost', remote_cleared=False)
    ending = ('time.sleep(.1)' if failure == 'exit_without_release' else
              f'time.sleep(.1)\nprint(json.dumps({release!r}),flush=True)' if failure == 'link_lost' else
              'time.sleep(30)')
    start_holding(window, request, release=release, ending=ending)
    if failure == 'stale_ack':
        window.prepare._held_at -= 4.
        window.refresh()
        assert not window.prepare.held and '응답 끊김' in window.prepare_summary.text()
    pump_until(lambda: not window.prepare.running)
    assert not window.prepare.held and not window.prepare.success
    assert '해제 미확인' in window.prepare_summary.text()
    assert not window.static_buttons['static_launch'].isEnabled()


def test_prepare_hold_timer_revokes_state_without_a_dashboard_refresh(screen):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    window.prepare.hold_ack_timeout_s = .05
    start_holding(window, request)
    pump_until(lambda: not window.prepare.running)
    assert not window.prepare.held and not window.prepare.success
    assert '응답 끊김' in window.prepare_summary.text()
    assert 'Pi 폐기 확인' in window.prepare_summary.text()


@pytest.mark.parametrize('change', ['session', 'profile', 'lock_lost'])
def test_prepare_binding_change_immediately_revokes_held_path_then_accepts_clear_ack(screen, change):
    node, window = screen()
    packet = fixed_local_path(node)
    request = window._prepare_input()
    start_holding(window, request)
    if change == 'session':
        packet['usb_session_id'] = 'new-session'
    elif change == 'profile':
        packet['field_profile_revision'] = 'new-profile'
    else:
        packet['gimbal_control']['phase'] = 'lock_lost'
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert not window.prepare.held and not window.prepare.success
    pump_until(lambda: not window.prepare.running)
    assert 'Pi 폐기 확인' in window.prepare_summary.text()
    window.prepare._handle_packet(dict(held_result(request), heartbeat_seq=2))
    assert not window.prepare.held


def test_prepare_cleanup_allows_cancel_ack_and_ssh_reap_before_forcing_exit(screen):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    # Match a slow RF cancellation followed by the SSH child cleanup budget.
    program = holding_program(request).replace('raise SystemExit(130)', 'time.sleep(2.1); raise SystemExit(130)')
    window.prepare.command = [sys.executable, '-u', '-c', program, '--hold']
    assert window.start_prepare()
    pump_until(lambda: window.prepare.held)
    assert window.prepare.stop_timeout_ms == 3500
    assert window.preflight.stop_timeout_ms == window.rehearsal.stop_timeout_ms == 2000
    window.prepare.stop()
    pump_until(lambda: not window.prepare.running, timeout=3.)
    assert window.prepare.process.exitStatus() == QtCore.QProcess.NormalExit
    assert window.prepare.release['remote_cleared'] is True


@pytest.mark.parametrize('changes', [dict(plan_sha256='wrong'), dict(remote_cleared=1),
    dict(held=True), dict(reason='unknown'), dict(state='preview_staged'), dict(flight_ready=True)])
def test_prepare_cancel_requires_valid_release_even_after_stop(screen, changes):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    start_holding(window, request, release=released_result(request, **changes))
    window.prepare_cancel_button.click()
    pump_until(lambda: not window.prepare.running)
    assert window.prepare.release is None and not window.prepare.held
    assert '해제 미확인' in window.prepare_summary.text()
    assert 'Pi 폐기 확인' not in window.prepare_summary.text()


def test_prepare_exact_expired_fixed_path_receipt_never_approves_flight(screen):
    node, window = screen()
    original = fixed_local_path(node)
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(json.loads(message.data)))
    window.refresh()
    request = window._prepare_input()
    assert request['frame_id'] == 'world_z_up'
    assert request['target_stamp_sec'] == original['mission']['measurement_stamp']
    window.prepare.command = [sys.executable, '-u', '-c', prepare_program(request)]
    assert window.prepare_button.isEnabled() and window.prepare.timeout_ms == 125000
    window.prepare_button.click()
    pump_until(lambda: window.prepare.completed_at is not None and not window.prepare.running)
    assert window.prepare.success
    assert window.prepare_summary.text().startswith('Pi 수신·경로 일치 확인 · 비행 미준비 / 종료 후 보관 안 함')
    assert f"경로 {window.prepare.result['payload_bytes_per_sec']:.0f} B/s · 업로드 2.00 s" in window.prepare_summary.text()
    assert '초기화·종료 대기는 제외' in window.prepare_summary.toolTip()
    assert '물리 RF 모뎀의 설정 속도가 아닙니다' in window.prepare_summary.toolTip()
    assert window.field_details.isVisible() and window.field_details.currentIndex() == window.path_tab
    assert window.field_path.planned == [sample['position'] for sample in original['mission']['path']['samples']]
    assert '재검증 필요' in window.world_summary.text()
    assert node.current_usb_status() == original and sent == []
    assert not node.static_action_allowed('static_launch') and not window.static_buttons['static_launch'].isEnabled()
    assert window.rehearsal.result is None and window.rehearsal.preview is None
    window.resize(1280, 800)
    window.path_tabs.setCurrentWidget(window.field_path)
    QtWidgets.QApplication.processEvents()
    for widget in (window.prepare_button, window.prepare_summary, window.world_summary, window.field_path):
        assert widget.isVisible() and widget.parentWidget().rect().contains(widget.geometry())


def test_prepare_stdin_uses_exact_coefficients_without_large_display_samples(screen):
    node, window = screen()
    packet = fixed_local_path(node)
    packet['mission']['path']['samples'] *= 20000
    node.receive_usb_status(String(data=json.dumps(packet)))
    request = window._prepare_input()
    assert len(json.dumps(request)) > 262144
    window.prepare.command = [sys.executable, '-u', '-c', prepare_program(request)]
    assert window.start_prepare()
    pump_until(lambda: window.prepare.completed_at is not None and not window.prepare.running)
    assert window.prepare.success and len(window.prepare._payload) < 16384
    assert 'samples' not in window.prepare.request['plan']
    assert window.prepare.request['plan']['segments'][0]['control_points'] == request['plan']['segments'][0]['control_points']


@pytest.mark.parametrize('changes', [dict(success=False), dict(state='ready'), dict(plan_sha256='0'*64),
    dict(curve_validation=None), dict(curve_validation='receipt_only'),
    dict(acknowledged_segments=2), dict(acknowledged_segments=True), dict(acknowledged_bytes=0),
    dict(flight_ready=True), dict(execution_enabled=True), dict(retained_after_exit=True),
    dict(actual_fc_position_observed=None), dict(field_profile_revision='other'),
    dict(home_source='fc'), dict(frame_id='camera_local_z_up'), dict(target_source='mock'),
    dict(target_stamp_sec=0.), dict(home_world=[0., 0., 0.]), dict(target_world=[1., 2., 3.])])
def test_prepare_rejects_incomplete_ack_or_different_plan_provenance(screen, changes):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    result = prepare_result(request, **changes)
    window.prepare.command = [sys.executable, '-u', '-c', prepare_program(request, result)]
    assert window.start_prepare()
    pump_until(lambda: window.prepare.completed_at is not None and not window.prepare.running)
    assert not window.prepare.success and window.prepare.result is None
    assert '수신·경로 일치 확인' not in window.prepare_summary.text()


@pytest.mark.parametrize('key', ['upload_elapsed_s', 'payload_bytes_per_sec', 'payload_bits_per_sec'])
@pytest.mark.parametrize('value', [None, True, 0., -1., float('nan'), float('inf'), 10**400, 1.])
def test_prepare_rejects_missing_nonfinite_or_inconsistent_goodput(screen, key, value):
    from balloon_locator.station_prepare import compact, digest, normalize
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    check = window.prepare
    check.envelope = normalize(request)
    check.expected_hash = digest(check.envelope)
    check.expected_bytes = len(compact(check.envelope).encode())
    valid = prepare_result(request)
    assert check._valid_result(valid)
    invalid = dict(valid, **{key: value})
    if value is None:
        invalid.pop(key)
    assert not check._valid_result(invalid)


@pytest.mark.parametrize('ending', ['raise SystemExit(1)', 'missing_complete', 'wrong_progress_hash'])
def test_prepare_success_needs_normal_exit_and_complete_ack(screen, ending):
    node, window = screen()
    fixed_local_path(node)
    request = window._prepare_input()
    if ending == 'missing_complete':
        program = prepare_program(request, {})
    elif ending == 'wrong_progress_hash':
        program = prepare_program(request, dict(event='progress', stage='prepare', plan_sha256='wrong'), 'time.sleep(30)')
    else:
        program = prepare_program(request, ending=ending)
    window.prepare.command = [sys.executable, '-u', '-c', program]
    window.start_prepare()
    pump_until(lambda: window.prepare.completed_at is not None and not window.prepare.running)
    assert not window.prepare.success and window.prepare.result is None


@pytest.mark.parametrize('changes', [dict(state='blocked'), dict(state='waiting'),
    dict(geometry_ready=False), dict(geometry_ready=1), dict(home_source='mock'),
    dict(field_profile_revision='different'), dict(calibration_revision=''),
    dict(measurement_stamp=None), dict(path={})])
def test_prepare_requires_valid_local_geometry_and_profile_without_starting_a_process(screen, changes):
    node, window = screen()
    fixed_local_path(node, **changes)
    window.prepare.command = ['/no-such-command-test-only']
    assert not window.start_prepare() and not window.prepare.running
    assert window.prepare.completed_at is None


@pytest.mark.parametrize('change', ['expiry_only', 'session', 'profile', 'calibration', 'target',
                                    'curve', 'timing', 'zoom', 'unlock', 'geometry_revoked', 'stale_status',
                                    'waiting', 'lock_lost', 'idle', 'video_lost', 'reacquiring'])
def test_prepare_preserves_fixed_expired_plan_but_cancels_changed_binding(screen, change):
    node, window = screen()
    packet = fixed_local_path(node, state='preview_only', command_ready=True)
    window.prepare.command = [sys.executable, '-u', '-c',
        'import json,sys,time;json.loads(sys.stdin.readline());sys.stdin.read();'
        'print(json.dumps(dict(event="progress",stage="prepare")),flush=True);time.sleep(30)']
    assert window.start_prepare()
    pump_until(lambda: '고정 경로 전달 확인 중' in window.prepare.detail and window.prepare.running)
    if change == 'expiry_only':
        packet['mission'].update(state='expired', command_ready=False, expires_at=0.)
    elif change == 'session':
        packet['usb_session_id'] = 'new-session'
    elif change == 'profile':
        packet['field_profile_revision'] = packet['mission']['field_profile_revision'] = 'new-profile'
    elif change == 'calibration':
        packet['mission']['calibration_revision'] = 'new-calibration'
    elif change == 'target':
        packet['mission']['target_world'] = [12., 5., 9.]
    elif change == 'curve':
        packet['mission']['path']['segments'][0]['control_points'][1][1] += 1.
    elif change == 'timing':
        packet['mission']['path']['segments'][0]['time_control_points'] = [0., 0., .1, .9, 1., 1.]
    elif change == 'zoom':
        packet['gimbal_control']['zoom_generation'] += 1
    elif change == 'unlock':
        packet['gimbal_control']['lock_requested'] = False
    elif change == 'geometry_revoked':
        packet['mission']['geometry_ready'] = False
    elif change in ('waiting', 'lock_lost', 'idle', 'reacquiring'):
        packet['gimbal_control']['phase'] = change
        packet['mission'].update(state='expired', command_ready=False)
    elif change == 'video_lost':
        packet['video'] = 'waiting'
    node.receive_usb_status(String(data=json.dumps(packet)))
    if change == 'stale_status':
        node.usb_received -= 3_000_000_000
    window.refresh()
    if change in ('expiry_only', 'reacquiring'):
        assert window.prepare.running and not window.prepare._aborted
        assert window.prepare.request['target_stamp_sec'] == packet['mission']['measurement_stamp']
        window.prepare_cancel_button.click()
    else:
        assert window.prepare._aborted and '경로 확인 취소' in window.prepare.detail
    pump_until(lambda: not window.prepare.running)
    assert not window.prepare.success and window.prepare.result is None


def test_prepare_radio_exclusion_is_bidirectional_and_timeout_close_reap_process(screen):
    node, window = screen()
    sleeping = [sys.executable, '-u', '-c', 'import time;time.sleep(30)']
    for check in (window.prepare, window.preflight, window.rehearsal):
        check.command = sleeping
    fixed_local_path(node)
    assert window.start_prepare()
    assert not window.start_prepare() and not window.start_rehearsal()
    window.start_connection_check()
    assert not window.preflight.running and not window.check_button.isEnabled()
    assert not window.rehearsal_button.isEnabled()
    window.prepare.deadline.start(50)
    pump_until(lambda: not window.prepare.running)
    assert '시간 초과' in window.prepare_summary.text() and not window.prepare.success
    for check, starter in ((window.preflight, window.start_connection_check),
                           (window.rehearsal, window.start_rehearsal)):
        starter()
        assert check.running and not window.start_prepare() and not window.prepare_button.isEnabled()
        check.stop()
        pump_until(lambda: not check.running)
    fixed_local_path(node)
    assert window.start_prepare()
    before = time.monotonic()
    window.close()
    assert time.monotonic()-before < .1
    pump_until(lambda: not window.prepare.running and not window.isVisible(), timeout=3.)


def test_prepare_failed_process_start_keeps_flight_disabled(screen):
    node, window = screen()
    fixed_local_path(node)
    window.prepare.command = ['/no-such-command-test-only']
    assert window.start_prepare()
    pump_until(lambda: window.prepare.completed_at is not None and not window.prepare.running)
    assert not window.prepare.success and '시작할 수 없습니다' in window.prepare_summary.text()
    assert not node.static_action_allowed('static_launch')


def test_prepare_previous_success_is_revoked_on_new_session_without_changing_mission(screen):
    node, window = screen()
    packet = fixed_local_path(node)
    window.prepare.command = [sys.executable, '-u', '-c', prepare_program(window._prepare_input())]
    assert window.start_prepare()
    pump_until(lambda: window.prepare.success and not window.prepare.running)
    packet['usb_session_id'] = 'new-camera-session'
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert not window.prepare.success and window.prepare.result is None
    assert '경로 확인 취소' in window.prepare_summary.text()
    assert node.current_usb_status() == packet
    assert not node.static_action_allowed('static_launch')


@pytest.mark.parametrize('button,action,locked', [
    ('static_start_acquisition', 'patrol', False), ('static_abort', 'stop', False),
    ('static_lock', 'lock', False), ('static_unlock', 'unlock', True),
    ('static_preview', 'prepare', True)])
def test_usb_workflow_commands_only_address_current_camera_session(screen, button, action, locked):
    node, window = screen()
    usb_workflow(node, gimbal_control=dict(can_lock=True, lock_requested=locked),
                 usb_command_ack=dict(sequence=8, accepted=True, reason='previous'))
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(json.loads(message.data)))
    for client in node.control_clients.values():
        client.call_async = lambda *_: pytest.fail('No aircraft service request is permitted')
    window.refresh()
    assert window.static_buttons[button].isEnabled()
    window.static_buttons[button].click()
    assert len(sent) == 1
    request = sent[0]
    assert request == dict(session_id='camera-session', sequence=9, action=action, stamp=request['stamp'])
    assert abs(request['stamp'] - node.get_clock().now().nanoseconds * 1e-9) < .5
    assert node.pending is None and node.usb_pending['sequence'] == 9
    for forbidden in ('static_launch', 'static_reset'):
        node.send_command(forbidden)
    assert len(sent) == 1


def test_usb_ack_requires_pending_sequence_and_current_session(screen):
    node, window = screen()
    usb_workflow(node)
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(json.loads(message.data)))
    node.request_command('static_lock')
    usb_workflow(node, usb_command_ack=dict(sequence=999, accepted=True, reason='foreign'))
    assert node.usb_pending is not None
    assert not node.static_action_allowed('static_lock')
    assert node.static_action_allowed('static_abort')
    usb_workflow(node, usb_command_ack=dict(sequence=1, accepted=False, reason='zoom_pending'))
    assert node.usb_pending is None and '요청 거부' in node.command_message
    assert 'zoom_pending' in node.command_message
    node.request_command('static_start_acquisition')
    assert sent[-1]['sequence'] == 2
    usb_workflow(node, usb_session_id='new-session',
                 usb_command_ack=dict(sequence=2, accepted=True, reason='old'))
    assert node.usb_pending is None and '세션 변경' in node.command_message


def test_diameter_edit_uses_centimeters_and_waits_for_camera_ack(screen):
    node, window = screen()
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(json.loads(message.data)))
    packet = usb_workflow(node, balloon_diameter_m=.3, diameter_editable=True)
    window.refresh()
    assert window.diameter_input.value() == 30. and window.diameter_apply.isEnabled()
    window.diameter_input.setValue(20.)
    window.refresh()
    assert window.diameter_input.value() == 20.  # Polling must not overwrite an edit.
    window.diameter_apply.click()
    assert len(sent) == 1 and sent[0]['action'] == 'set_diameter'
    assert sent[0]['diameter_m'] == .2 and sent[0]['session_id'] == 'camera-session'
    assert '적용 중' in window.diameter_applied.text() and not window.diameter_apply.isEnabled()
    assert node.current_usb_status()['balloon_diameter_m'] == .3
    packet.update(balloon_diameter_m=.2,
                  usb_command_ack=dict(sequence=sent[0]['sequence'], accepted=True, reason='applied'))
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert window.diameter_applied.text() == '적용 20 cm' and window.diameter_apply.isEnabled()
    assert node.pending is None and node.usb_pending is None
    assert not window.static_buttons['static_launch'].isEnabled()


def test_diameter_can_be_set_when_usb_session_has_no_previous_size(screen):
    node, window = screen()
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(json.loads(message.data)))
    usb_workflow(node, balloon_diameter_m=None, diameter_editable=True)
    window.refresh()
    assert window.diameter_applied.text() == '미확인' and window.diameter_apply.isEnabled()
    window.diameter_input.setValue(20.)
    window.diameter_apply.click()
    assert sent[0]['diameter_m'] == .2


def test_diameter_ack_pending_blocks_preparing_the_old_size_path(screen):
    node, window = screen()
    packet = fixed_local_path(node)
    packet.update(balloon_diameter_m=.3, diameter_editable=True)
    node.receive_usb_status(String(data=json.dumps(packet)))
    assert window._prepare_input() is not None
    node.usb_command_pub = SimpleNamespace(publish=lambda message: None)
    assert node.request_diameter(.2)
    assert window._prepare_input() is None and not window.start_prepare()
    assert not window.prepare.running


@pytest.mark.parametrize('state', ['stale', 'profile', 'pending', 'prepare', 'execution', 'ethernet'])
def test_diameter_edit_is_blocked_without_current_editable_idle_session(screen, state):
    node, window = screen('ethernet' if state == 'ethernet' else 'usb')
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(message))
    usb_workflow(node, balloon_diameter_m=.2, diameter_editable=state != 'profile')
    if state == 'stale': node.usb_received -= 5_000_000_000
    if state == 'pending': node.usb_pending = dict(action='lock', sequence=1, deadline=time.monotonic()+3.)
    if state in ('prepare', 'execution'):
        owner = SimpleNamespace(running=True)
        if state == 'prepare': window.prepare, previous = owner, window.prepare
        else: window.execution, previous = owner, window.execution
    try:
        window._refresh_diameter()
        assert not window.diameter_apply.isEnabled()
        if state in ('prepare', 'execution'):
            window.apply_diameter()
        else:
            assert not node.request_diameter(.3)
        assert sent == []
    finally:
        if state == 'prepare': window.prepare = previous
        if state == 'execution': window.execution = previous


def test_lock_request_progress_is_visible_before_physical_zoom_confirmation(screen):
    node, window = screen()
    usb_workflow(node, gimbal_control=dict(phase='tracking', can_lock=True,
        lock_requested=False, zoom=3., zoom_confirmed=True))
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda msg: sent.append(json.loads(msg.data)))
    window.refresh()
    window.static_buttons['static_lock'].click()
    assert len(sent) == 1 and sent[0]['action'] == 'lock'
    assert '락 요청 중' in window.operation_status.text()
    assert '응답 대기' in window.operation_status.text()
    assert not window.static_buttons['static_lock'].isEnabled()
    usb_workflow(node, usb_command_ack=dict(sequence=sent[0]['sequence'], accepted=True, reason='accepted'),
        gimbal_control=dict(phase='zooming', can_lock=False, lock_requested=True,
                            zoom=3., zoom_requested=5.5, zoom_confirmed=False))
    window.refresh()
    assert '락 수락' in window.operation_status.text() and '줌 확인 대기' in window.operation_status.text()
    assert '락 확인' not in window.operation_status.text()
    usb_workflow(node, gimbal_control=dict(phase='locked', can_lock=False,
        lock_requested=True, zoom=5.5, zoom_confirmed=True))
    window.refresh()
    assert '관측 락 확인' in window.operation_status.text()
    assert not window._prepare_input() and not window.static_buttons['static_launch'].isEnabled()
    assert not window.field_details.isVisible()


@pytest.mark.parametrize('failure', ['rejected', 'timeout'])
def test_lock_request_failure_is_visible_without_opening_details(screen, failure):
    node, window = screen()
    usb_workflow(node)
    node.usb_command_pub = SimpleNamespace(publish=lambda msg: None)
    window.refresh()
    window.static_buttons['static_lock'].click()
    if failure == 'rejected':
        usb_workflow(node, usb_command_ack=dict(sequence=node.usb_pending['sequence'],
                     accepted=False, reason='zoom_pending'))
        expected = '요청 거부'
    else:
        node.usb_pending['deadline'] = time.monotonic() - 1
        node.poll_command()
        expected = '응답 시간 초과'
    window.refresh()
    assert expected in window.operation_status.text()
    assert not window.field_details.isVisible()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('phase,expected', [('blocked', '락 중단'), ('lock_lost', '표적 유실'),
    ('waiting', '짐벌 응답 대기'), ('tracking', '중앙 정렬 대기')])
def test_accepted_lock_distinguishes_blocked_lost_waiting_and_centering(screen, phase, expected):
    node, window = screen()
    reason = 'absolute zoom rejected; new explicit zoom request required'
    usb_workflow(node, gimbal_control=dict(phase=phase, lock_requested=True,
                 zoom=3., zoom_confirmed=False, reason=reason))
    window.refresh()
    assert expected in window.operation_status.text()
    assert '줌 확인 대기' not in window.operation_status.text()
    assert reason in window.operation_status.toolTip()
    assert not window.static_buttons['static_launch'].isEnabled()


def test_observed_lock_confirmation_supersedes_old_request_timeout(screen):
    node, window = screen()
    usb_workflow(node)
    node.usb_command_pub = SimpleNamespace(publish=lambda msg: None)
    window.refresh()
    window.static_buttons['static_lock'].click()
    sequence = node.usb_pending['sequence']
    node.usb_pending['deadline'] = time.monotonic() - 1
    node.poll_command()
    usb_workflow(node, usb_command_ack=dict(sequence=sequence, accepted=True, reason='accepted'),
        gimbal_control=dict(phase='locked', lock_requested=True, zoom=5.5, zoom_confirmed=True))
    window.refresh()
    assert '관측 락 확인' in window.operation_status.text()
    assert '응답 시간 초과' not in window.operation_status.text()
    assert '응답 시간 초과' in window.operation_status.toolTip()
    assert not window._prepare_input() and not window.static_buttons['static_launch'].isEnabled()


def test_launch_disabled_explains_configuration_calibration_and_known_fc_blockers(screen):
    node, window = screen()
    usb_workflow(node, rough_preview=rough_path_packet(), field_calibration_valid=False)
    window.preflight._handle_packet(dict(check='fc', state='fail',
        detail='현재 PX4 멀티콥터 코드에서 VTOL 기체 형식 미지원',
        metrics={'reasons': ['multicopter']}))
    window.preflight._handle_packet(dict(check='clock', state='fail', detail='Pi 시간차 -571986초'))
    window.refresh()
    window.resize(1366, 768)
    QtWidgets.QApplication.processEvents()
    text = window.flight_connection.text()
    assert '실행 설정 없음' in text and '카메라 교정 미완료' in text
    assert '실행기 기체 형식 미지원' in text and '시간차' in text
    assert '미구현' not in text
    assert 'VTOL' in window.static_buttons['static_launch'].toolTip()
    assert '-571986' in window.static_buttons['static_launch'].toolTip()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window._prepare_input() is None and window._execution_binding is None
    assert not window.field_details.isVisible()
    assert window.size() == QtCore.QSize(1366, 768)
    assert window.flight_connection.visibleRegion().boundingRect() == window.flight_connection.rect()


@pytest.mark.parametrize('phase', ['waiting', 'ready', 'tracking', 'idle', 'patrolling',
    'centering', 'zooming', 'locked', 'blocked', 'lock_lost', 'reacquiring'])
def test_actual_gimbal_phases_keep_stop_and_locked_actions_available(screen, phase):
    node, window = screen()
    usb_workflow(node, gimbal=phase,
                 gimbal_control=dict(phase=phase, can_lock=False, lock_requested=True))
    window.refresh()
    assert '짐벌 상태 수신 대기' not in window.turret_feedback.text()
    for action in ('static_abort', 'static_unlock', 'static_preview'):
        assert window.static_buttons[action].isEnabled()
    node.usb_pending = dict(sequence=1)
    assert node.static_action_allowed('static_abort')
    assert not node.static_action_allowed('static_preview')
    node.usb_pending = None
    usb_workflow(node, gimbal=phase,
                 gimbal_control=dict(phase=phase, can_lock=True, lock_requested=False))
    assert node.static_action_allowed('static_lock')
    assert node.static_action_allowed('static_start_acquisition')


@pytest.mark.parametrize('state', ['disabled', None, 'unknown'])
def test_unconfigured_gimbal_cannot_send_workflow_requests(screen, state):
    node, _ = screen()
    usb_workflow(node, gimbal=state)
    assert not any(node.static_action_allowed(action) for action in
        ('static_abort', 'static_unlock', 'static_preview', 'static_start_acquisition', 'static_lock'))


def test_usb_workflow_rejects_stale_status_and_times_out_without_inventing_ack(screen):
    node, window = screen()
    usb_workflow(node)
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(message))
    node.request_command('static_start_acquisition')
    node.usb_pending['deadline'] = time.monotonic() - 1
    node.poll_command()
    assert node.usb_pending is None and '적용 여부 미확인' in node.command_message
    node.usb_received -= 3_000_000_000
    window.refresh()
    for action in ('static_start_acquisition', 'static_abort', 'static_lock', 'static_unlock', 'static_preview'):
        assert not window.static_buttons[action].isEnabled()
        node.request_command(action)
    assert len(sent) == 1


def test_last_camera_view_separates_readback_from_inference_window(screen):
    node, window = screen()
    control = dict(phase='tracking', zoom_requested=3., zoom_confirmed=False)
    report = dict(gimbal_control=control, video='live', width=1920, height=1080,
                  focus_roi=[100, 120, 960, 540], result_source_sequence=1)
    usb_workflow(node, **report)
    window.refresh()
    assert '3× 추적' not in window.turret_feedback.text()
    assert '960×540' not in window.turret_feedback.text()
    control.update(zoom=3., zoom_confirmed=True)
    usb_workflow(node, **report)
    window.refresh()
    assert '실제 줌 3.0× 확인' in window.turret_feedback.text()
    assert '최근 검사 960×540' in window.turret_feedback.text()
    for update in (dict(video='stale'), dict(focus_roi=[1600, 0, 960, 540]),
                   dict(processing_state='processing_stale'), dict(result_source_sequence=None)):
        usb_workflow(node, **dict(report, **update))
        window.refresh()
        assert '960×540' not in window.turret_feedback.text()
    usb_workflow(node, **dict(report, focus_roi=None))
    window.refresh()
    assert '전용 ROI 없음' in window.turret_feedback.text()


def test_usb_zoom_request_does_not_claim_readback_or_metric_coordinate_lock(screen):
    node, window = screen()
    control = dict(phase='zooming', can_lock=False, lock_requested=True,
                   zoom=3., zoom_requested=5.5, zoom_confirmed=False)
    usb_workflow(node, gimbal_control=control,
                 mission=dict(state='blocked', command_ready=False, reason='calibration_missing',
                              missing=['camera_calibration', 'station_pose']))
    window.refresh()
    assert '5.5× 요청 · 실제 줌 확인 대기' in window.turret_feedback.text()
    assert '실제 줌 5.5× 확인' not in window.turret_feedback.text()
    assert 'calibration_missing' in window.coordinate_summary.text()
    assert 'camera_calibration, station_pose' in window.coordinate_summary.text()
    assert window.static_buttons['static_preview'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window.field_path.planned == []
    control.update(phase='locked', zoom=5.5, zoom_confirmed=True)
    usb_workflow(node, gimbal_control=control)
    window.refresh()
    assert '실제 줌 5.5× 확인' in window.turret_feedback.text()
    assert '실측 좌표 검증 후 경로 준비' in window.turret_feedback.text()
    assert window.field_path.planned == []


def rough_path_packet(**updates):
    home, target = [3., 0., -1.], [12., 5., 8.]
    result = dict(state='rough_preview', geometry_ready=True, command_ready=False,
        calibration_valid=False, target_world=target, home_world=home, frame='camera_base_z_up',
        path=dict(samples=[dict(position=point) for point in (home, [3., 0., 2.], target)]),
        range_m=15.26, assumptions=dict(diameter_m=.30, hfov_deg=81., zoom=3.),
        reason='nominal optics and manual home', frozen=False, fresh=True)
    result.update(updates)
    return result


@pytest.mark.parametrize('frame_name', [None, 'LOCAL_NED', 'world', 'camera_base_z_up'])
def test_only_camera_frame_rough_path_labels_origin_as_camera(screen, frame_name):
    node, window = screen()
    usb_workflow(node, rough_preview=rough_path_packet(frame=frame_name))
    window.refresh()
    assert window.field_path.planned
    expected = frame_name == 'camera_base_z_up'
    assert bool(len(window.field_path.camera_markers[0].get_xdata())) is expected
    assert ('C</b> 카메라' in window.field_path.legend.text()) is expected
    assert ('카메라 원점 (0, 0, 0) m' in window.world_summary.text()) is expected
    assert len(window.field_path.altitude_markers) == 3


def test_camera_frame_description_is_available_before_path_but_not_before_observation(screen):
    node, window = screen()
    usb_workflow(node)
    window.refresh()
    assert '카메라 원점' not in window.world_summary.text()
    rough = rough_path_packet(state='blocked', geometry_ready=False, path={},
                              reason='target_too_low_for_preview_ascent')
    usb_workflow(node, rough_preview=rough)
    window.refresh()
    assert not window.field_path.planned
    assert not len(window.field_path.camera_markers[0].get_xdata())
    text = window.world_summary.text()
    assert '카메라 원점 (0, 0, 0) m' in text and '화면 X 오른쪽 / Y 정면 / Z 위' in text
    assert 'FC·GPS 위치 아님' in text
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('home, description', [
    ([3., 0., -1.], '카메라 앞 3 m · 아래 1 m'),
    ([-2., 1., .5], '카메라 뒤 2 m · 왼쪽 1 m · 위 0.5 m'),
])
def test_rough_start_is_manual_camera_offset_independent_of_fc_connection(screen, home, description):
    node, window = screen()
    rough = rough_path_packet(home_world=home)
    rough['path']['samples'][0]['position'] = home
    usb_workflow(node, rough_preview=rough)
    fc = dict(event='fc_status', transport='ssh', fc_port_state='pass', connected=True,
              tx_bytes=0, rx_bytes=100, heartbeat_age_sec=0., horizontal_valid=True,
              estimator_age_sec=0., position=dict(valid=True, frame='LOCAL_NED',
                  xyz_m=[9., 8., -7.], velocity_m_s=[0., 0., 0.], age_sec=0.))
    for connected in (True, False):
        window.monitor.accept(dict(fc, connected=connected,
                                   fc_port_state='pass' if connected else 'fail'))
        window._station_status_at = 0.
        window.refresh()
        assert window.field_path.planned[0] == home
        assert description in window.world_summary.text()
        assert '수동 가정, FC 위치 아님' in window.world_summary.text()
        assert 'SSH·텔레메트리로 측정한 위치가 아닙니다' in window.world_summary.toolTip()
        if connected:
            assert '9.00 / 8.00 / -7.00' in window.station_status.values['position'].text()


def test_rough_path_shows_geometry_without_becoming_mission_or_pi_prepare(screen):
    node, window = screen()
    rough = rough_path_packet()
    packet = usb_workflow(node, rough_preview=rough, video='live', capture='streaming',
        gimbal_control=dict(phase='locked', lock_requested=True),
        mission=dict(state='blocked', reason='실측 교정 대기', command_ready=False,
                     missing=['camera_calibration', 'home_world']))
    original = json.dumps(node.usb_status, sort_keys=True)
    window.refresh()
    assert window.field_path.planned == [row['position'] for row in rough['path']['samples']]
    assert window.field_path.target == rough['target_world']
    assert list(window.field_path.camera_markers[0].get_xdata()) == [0.]
    assert 'C</b> 카메라' in window.field_path.legend.text()
    assert window.plot.actual_path == []
    for text in (window.world_summary.text(), window.field_path.summary.text()):
        assert '추정 경로' in text and '미교정' in text and '전송 불가' in text
    assert '경로 기준 거리 15.26 m' in window.world_summary.text()
    assert '카메라 기준 15.26m' in window.field_path.summary.text()
    assert '경로 목표 XYZ -5, 12, 8 m' in window.world_summary.text()
    assert '지름 0.30 m' in window.world_summary.text()
    assert 'HFOV 81' in window.world_summary.text() and '3×' in window.world_summary.text()
    assert 'FC 위치 아님' in window.world_summary.text()
    assert '카메라 교정' in window.path_requirements.toPlainText()
    window.path_tabs.setCurrentWidget(window.field_path)
    assert window.field_path.isVisible() and not window.field_details.isVisible()
    assert window._prepare_input() is None and window._current_prepare_binding() is None
    assert not window.prepare_button.isEnabled() and not window.start_prepare()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window.execution is None and window._execution_binding is None
    assert json.dumps(node.usb_status, sort_keys=True) == original
    assert not window.onboard_panel.isVisible()
    window.resize(1280, 800)
    QtWidgets.QApplication.processEvents()
    assert window.camera_label.width() < .5 * window.width()
    assert window.field_path.rect().contains(window.field_path.summary.geometry())
    assert window.field_path.canvas.height() >= 180

    # A later packet or stale/fresh cycle must not reopen details after user closes it.
    window.details_button.setChecked(False)
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert not window.field_details.isVisible()
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert not window.field_path.planned
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert window.field_path.planned and not window.field_details.isVisible()


@pytest.mark.parametrize('reference, shown', [
    ({}, False),
    (dict(zoom_reference_applied=True, range_reference_basis='single_distance_reference',
          range_reference_distance_m=3.15), True),
    (dict(zoom_reference_applied=False, range_reference_basis='single_distance_reference',
          range_reference_distance_m=3.15), False),
    (dict(zoom_reference_applied=1, range_reference_basis='single_distance_reference',
          range_reference_distance_m=3.15), False),
    (dict(zoom_reference_applied=True, range_reference_basis='nominal',
          range_reference_distance_m=3.15), False),
    *[(dict(zoom_reference_applied=True, range_reference_basis='single_distance_reference',
            range_reference_distance_m=value), False)
      for value in (None, True, '3.15', 0., -1., float('nan'), float('inf'))],
])
def test_rough_path_names_only_applied_valid_single_distance_reference(screen, reference, shown):
    node, window = screen()
    rough = rough_path_packet(frozen=True)
    rough['assumptions'].update(reference)
    usb_workflow(node, rough_preview=rough)
    window.refresh()
    text = window.world_summary.text()
    assert ('단일거리 보정(3.15m 기준)' in text) is shown
    assert ('단일거리 보정' in text) is shown
    assert '경로 기준 거리 15.26 m' in text
    assert all(label in text for label in ('미교정', '전송 불가', '5m 이내 유지'))
    assert '마지막 채택 경로의 카메라–목표 직선거리' in window.world_summary.toolTip()
    assert '실시간 관측 거리와 다를 수 있습니다' in window.world_summary.toolTip()
    assert '경로 길이' in window.field_path.summary.text()
    assert window.field_path.planned == [row['position'] for row in rough['path']['samples']]
    assert not window.static_buttons['static_launch'].isEnabled()


def test_calibrated_mission_path_takes_precedence_over_rough_preview(screen):
    node, window = screen()
    packet = fixed_local_path(node)
    packet['rough_preview'] = rough_path_packet(target_world=[50., 1., 5.])
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert window.field_path.planned == [row['position'] for row in packet['mission']['path']['samples']]
    assert not len(window.field_path.camera_markers[0].get_xdata())
    assert 'C</b> 카메라' not in window.field_path.legend.text()
    assert '카메라 원점' not in window.world_summary.text()
    assert window.field_path.target == packet['mission']['target_world']
    assert '추정 경로' not in window.world_summary.text()
    assert '카메라 기준' not in window.field_path.summary.text()
    assert not window.details_button.isChecked()
    assert window._prepare_input()['target_world'] == packet['mission']['target_world']


def test_low_rough_target_explains_empty_path_without_enabling_flight(screen):
    node, window = screen()
    rough = rough_path_packet(state='waiting', geometry_ready=False, path=None,
                              reason='target_too_low_for_preview_ascent')
    usb_workflow(node, rough_preview=rough)
    window.refresh()
    assert '추정 목표 높이가 상승 경로 조건보다 낮음' in window.field_path.summary.text()
    assert '미교정' in window.field_path.summary.text()
    assert not window.field_path.planned and not window._prepare_input()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('fresh, frozen', [(True, True), (False, True), (False, False)])
def test_rough_path_labels_frozen_geometry_and_observation_loss(screen, fresh, frozen):
    node, window = screen()
    usb_workflow(node, rough_preview=rough_path_packet(fresh=fresh, frozen=frozen))
    window.refresh()
    assert bool('5m 이내 유지' in window.world_summary.text()) == frozen
    assert bool('관측 유실' in window.world_summary.text()) == (not fresh)
    assert window._prepare_input() is None


@pytest.mark.parametrize('change', [dict(geometry_ready=1), dict(state='prepared'),
    dict(command_ready=True), dict(calibration_valid=True), dict(target_world=[True, 1., 2.]),
    dict(path={'samples': [dict(position=[1., 2., 3.])]}),
    dict(path={'samples': [dict(position=[1., 2., 3.]), dict(position=[float('nan'), 2., 3.])]}),
    dict(range_m=float('nan'))])
def test_malformed_rough_path_does_not_reach_display_or_execution(screen, change):
    node, window = screen()
    usb_workflow(node, rough_preview=rough_path_packet(**change))
    window.refresh()
    assert not window.field_path.planned and not window.plot.observation_path
    assert window._prepare_input() is None and not window.static_buttons['static_launch'].isEnabled()


def test_usb_prepared_plan_is_preview_only_and_clears_when_stale_or_blocked(screen):
    node, window = screen()
    points = [[0., 0., 0.], [0., 0., 3.], [4., 5., 6.]]
    mission = dict(state='prepared', reason='validated inputs', command_ready=True,
                   target_world=points[-1], target_ned=[5., 4., -6.],
                   path=dict(samples=[dict(position=point) for point in points], home=points[0], goal=points[-1]))
    usb_workflow(node, mission=mission)
    window.refresh()
    assert window.field_path.planned == points
    assert window.plot.observation_path == points
    assert window.plot.actual_path == []
    assert '5.000, 4.000, -6.000 m' in window.coordinate_summary.text()
    assert '기체 명령 전송 없음' in window.field_path.summary.text()
    assert not window.static_buttons['static_launch'].isEnabled()
    usb_workflow(node, mission=dict(mission, state='expired', command_ready=False))
    window.refresh()
    assert window.field_path.planned == points
    assert '재검증 필요' in window.field_path.summary.text()
    assert '재검증 필요' in window.world_summary.text()
    assert not node.static_action_allowed('static_launch')
    usb_workflow(node, mission=dict(mission, state='blocked'))
    window.refresh()
    assert window.field_path.planned == [] and window.plot.observation_path == []
    usb_workflow(node, mission=mission)
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert window.field_path.planned == [] and window.plot.observation_path == []


@pytest.mark.parametrize('expiration', ['receipt_age', 'reported_age'])
def test_measurement_expiry_marks_retained_path_for_revalidation(screen, expiration):
    node, window = screen()
    packet = fixed_local_path(node, state='prepared', command_ready=True)
    packet.update(coordinate_valid=True, result_age_sec=.05)
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert window.observation_card.value.text() == '경로 준비됨'
    assert '준비 경로 미리보기' in window.world_summary.text()
    points = list(window.field_path.planned)
    original = json.dumps(node.usb_status['mission'], sort_keys=True)

    if expiration == 'receipt_age':
        node.usb_received -= 600_000_000
    else:
        packet['result_age_sec'] = .6
        node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert node.current_usb_status()['coordinate_valid'] is False
    assert window.observation_card.value.text() == '경로 재검증 필요'
    assert '재검증 필요' in window.world_summary.text()
    assert '재검증 필요' in window.field_path.summary.text()
    assert window.field_path.planned == points
    assert json.dumps(node.usb_status['mission'], sort_keys=True) == original
    assert not window.static_buttons['static_launch'].isEnabled()

    # A new current observation restores the label, never replaces the plan.
    packet['result_age_sec'] = .05
    node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert window.observation_card.value.text() == '경로 준비됨'
    assert window.field_path.planned == points
    assert json.dumps(node.usb_status['mission'], sort_keys=True) == original
    assert not window.static_buttons['static_launch'].isEnabled()


def test_path_tab_explains_missing_measurements_separately_from_connection_loss(screen):
    node, window = screen()
    assert '연결 점검 필요' in window.world_summary.text()
    usb_workflow(node, mission=dict(state='blocked', reason='현재 줌의 교정된 실측 관측·현장 기준 대기',
        missing=['calibrated_world_target', 'vehicle_home_world', 'command_context'], command_ready=False))
    window.refresh()
    assert '실측 경로 대기' in window.world_summary.text()
    assert '교정된 실측 관측' in window.world_summary.text()
    assert '실측 표적 좌표, 기체 시작 위치, 좌표 전송 기준값' in window.world_summary.text()
    assert 'calibrated_world_target, vehicle_home_world, command_context' in window.world_summary.toolTip()
    assert '연결 점검 필요' not in window.world_summary.text()
    window.details_button.setChecked(True)
    window.field_details.setCurrentIndex(1)
    window.resize(1280, 800)
    QtWidgets.QApplication.processEvents()
    assert window.world_summary.isVisible()
    assert window.world_summary.parentWidget().rect().contains(window.world_summary.geometry())
    assert window.field_path.planned == []
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert '연결 점검 필요' in window.world_summary.text()


def test_path_prepare_opens_real_path_tab_and_keeps_blocked_inputs_visible(screen):
    node, window = screen()
    usb_workflow(node, gimbal_control=dict(phase='locked', lock_requested=True),
                 mission=dict(state='blocked', reason='현장 입력 확인', missing=['home_world']))
    sent = []
    node.usb_command_pub = SimpleNamespace(publish=lambda message: sent.append(json.loads(message.data)))
    window.refresh()
    assert not window.field_details.isVisible()
    window.static_buttons['static_preview'].click()
    QtWidgets.QApplication.processEvents()
    assert window.details_button.isChecked() and window.field_details.isVisible()
    assert window.field_details.tabText(window.field_details.currentIndex()) == '경로 조건'
    assert window.path_requirements.isVisible()
    assert '기체 시작 위치' in window.path_requirements.toPlainText()
    assert '수동 출발점' in window.path_requirements.toPlainText()
    assert [request['action'] for request in sent] == ['prepare']
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window.rehearsal.preview is None and window.field_path.planned == []


@pytest.mark.parametrize('geometry_ready', [True, False, None, 1])
def test_local_path_preview_requires_explicit_geometry_and_marks_manual_home(screen, geometry_ready):
    node, window = screen()
    points = [[0., 3., 0.], [0., 3., 3.], [15., 10., 5.]]
    mission = dict(state='preview_only', geometry_ready=geometry_ready, command_ready=False,
                   home_source='manual_user', reason='FC 연결 대기', target_world=points[-1],
                   path=dict(samples=[dict(position=point) for point in points], home=points[0], goal=points[-1]),
                   missing=['command_context.target_system'])
    usb_workflow(node, mission=mission)
    window.refresh()
    if geometry_ready is True:
        assert window.field_path.planned == points
        for text in (window.world_summary.text(), window.field_path.summary.text()):
            assert '로컬 경로 초안' in text and '기체 전송 미준비' in text
            assert '수동 출발점' in text and 'FC 위치 아님' in text
    else:
        assert window.field_path.planned == []
    assert window.plot.actual_path == [] and window.rehearsal.preview is None
    assert not window.static_buttons['static_launch'].isEnabled()
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert window.field_path.planned == []


def test_missing_input_guidance_distinguishes_quality_location_and_aircraft_identity(screen):
    node, window = screen()
    missing = ['command_context.n', 'command_context.sigma_m', 'command_context.cam_lat_deg',
               'command_context.cam_lon_deg', 'command_context.target_system',
               'command_context.target_component', 'observation.freshness',
               'calibration_at_current_zoom', 'plan_options.max_speed', 'unknown.future_field']
    usb_workflow(node, mission=dict(state='blocked', reason='입력 대기', missing=missing))
    window.refresh()
    text = window.path_requirements.toPlainText()
    for label in ('관측 수', '위치 불확실도', '카메라 위도', '카메라 경도',
                  '기체 시스템 ID', '기체 컴포넌트 ID', '관측 신선도',
                  '현재 줌 교정', '최대 속도', 'unknown.future_field'):
        assert label in text
    assert '30' in text and '2 m' in text and '0.5초' in text
    assert all(key in window.world_summary.toolTip() for key in missing)
    assert not window.field_path.planned
    window.details_button.setChecked(True)
    window.field_details.setCurrentIndex(window.path_tab)
    window.path_tabs.setCurrentWidget(window.field_path)
    window.resize(1280, 800)
    QtWidgets.QApplication.processEvents()
    assert window.world_summary.isVisible() and window.path_requirements.isVisible()
    assert window.path_requirements.verticalScrollBar().maximum() > 0
    assert window.world_summary.parentWidget().rect().contains(window.world_summary.geometry())
    assert window.path_requirements.parentWidget().rect().contains(window.path_requirements.geometry())
    usb_workflow(node, mission=dict(state='waiting', reason='관측 대기', missing=[]))
    window.refresh()
    assert not window.path_requirements.isVisible() and not window.path_requirements.toPlainText()


@pytest.mark.parametrize('enabled', [True, False, None])
def test_optional_profile_and_locator_fields_describe_configuration_not_live_fc(screen, enabled):
    node, window = screen()
    packet = dict(field_profile_revision='field-revision-test')
    if enabled is not None:
        packet['locator_enabled'] = enabled
    usb_workflow(node, **packet)
    window.refresh()
    text = window.world_summary.text()
    assert 'field-revision-test' in text
    if enabled is True:
        assert '좌표 추정 사용 설정' in text
    elif enabled is False:
        assert '좌표 추정 꺼짐' in text
    else:
        assert '좌표 추정 꺼짐' not in text
    assert 'FC 연결됨' not in text and not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('change', ['expired', 'blocked', 'waiting'])
def test_local_preview_keeps_expired_geometry_but_drops_revoked_session_path(screen, change):
    node, window = screen()
    points = [[0., 3., 0.], [0., 3., 3.], [15., 10., 5.]]
    mission = dict(state='preview_only', geometry_ready=True, command_ready=False,
                   home_source='manual_user', target_world=points[-1],
                   path=dict(samples=[dict(position=point) for point in points]))
    usb_workflow(node, mission=mission)
    window.refresh()
    assert window.field_path.planned == points
    usb_workflow(node, mission=dict(mission, state=change))
    window.refresh()
    assert window.field_path.planned == (points if change == 'expired' else [])
    if change == 'expired':
        assert '재검증 필요' in window.world_summary.text()
        assert '수동 출발점' in window.world_summary.text()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('samples', [None, [], [dict(position=[0., 0., 0.])],
    [dict(position=[0., 0., 0.]), dict(position=[float('nan'), 1., 2.])],
    [dict(position=[0., 0., 0.]), dict(position=[True, 1., 2.])],
    [dict(position=[0., 0., 0.]), dict(other=[1., 2., 3.])]])
def test_usb_malformed_prepared_path_cannot_reach_plot(screen, samples):
    node, window = screen()
    usb_workflow(node, mission=dict(state='prepared', command_ready=True,
                 target_world=[1., 2., 3.], path=dict(samples=samples)))
    window.refresh()
    assert window.field_path.planned == [] and window.plot.observation_path == []


def test_ethernet_uncalibrated_preview_is_fallback_without_measurement_boxes(screen):
    node, window = screen('ethernet')
    preview = frame(node)
    preview.header.frame_id = 'camera_preview'
    stamp = node.get_clock().now().nanoseconds * 1e-9
    node.receive_coordinate_status('lock', String(data=json.dumps(dict(stamp=stamp,
        coordinate_valid=True, approval_state='waiting'))))
    node.receive_preview(preview)
    assert not node.static_action_allowed('static_lock')  # No preceding UI refresh.
    window.refresh()
    assert node.display_image() is preview and node.preview_fallback_active
    assert not window.tracking_only_box_drawn and not window.visual_target_box_drawn
    assert '보정 영상' in window.camera_status.text()
    assert '/camera/preview' in window.camera_status.text()
    assert '보정된 좌표 관측 대기' in window.coordinate_summary.text()
    assert not node.static_action_allowed('static_lock')
    calibrated = frame(node)
    node.receive_image(calibrated)
    window.refresh()
    assert node.display_image() is calibrated and not node.preview_fallback_active
    node.received['image'] -= 3_000_000_000
    assert node.display_image() is preview
    node.preview_received -= 3_000_000_000
    assert node.display_image() is None


@pytest.mark.parametrize('imported', [True, False])
@pytest.mark.parametrize('custom_key', [None, 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'])
def test_remove_only_opencv_wheel_qt_paths(monkeypatch, tmp_path, custom_key, imported):
    cv2_root = tmp_path / 'cv2'
    cv2_file = str(cv2_root / '__init__.py')
    if imported:
        monkeypatch.setitem(sys.modules, 'cv2', SimpleNamespace(__file__=cv2_file))
    else:
        monkeypatch.delitem(sys.modules, 'cv2', raising=False)
        monkeypatch.setattr(importlib.util, 'find_spec', lambda name: SimpleNamespace(origin=cv2_file))
    paths = {'QT_QPA_PLATFORM_PLUGIN_PATH': str(cv2_root / 'qt/plugins'),
             'QT_QPA_FONTDIR': str(cv2_root / 'qt/fonts')}
    for key, value in paths.items():
        monkeypatch.setenv(key, str(tmp_path / 'user-selected') if key == custom_key else value)
    clear_opencv_qt_environment()
    for key in paths:
        assert os.environ.get(key) == (str(tmp_path / 'user-selected') if key == custom_key else None)


@pytest.mark.parametrize('mode', ['usb', 'ethernet', 'sensor-sim'])
def test_same_layout_never_exposes_flight_commands(screen, mode):
    node, window = screen(mode)
    assert window.flight_3d is not None
    assert window.coordinate_summary.objectName() == 'coordinateStabilitySummary'
    assert window.onboard_panel is not None
    for action in ('static_launch', 'static_abort', 'static_preview', 'static_reset', 'static_start_acquisition'):
        assert not window.static_buttons[action].isEnabled()
        assert not node.static_action_allowed(action)
        node.send_command(action)
        assert node.pending is None
    assert ('최신 짐벌 상태' if mode == 'usb' else '연결되어 있지') in node.command_message
    if mode != 'ethernet':
        assert node.approve_pub is None
        assert not window.static_buttons['static_lock'].isEnabled()


def test_mirror_is_display_only_and_stale_image_is_hidden(screen):
    node, window = screen()
    message = frame(node)
    original = bytes(message.data)
    node.receive_image(message)
    window.refresh()
    assert window.pixmap.toImage().pixelColor(0, 0).blue() == 255
    assert bytes(message.data) == original
    assert '좌우반전' in window.camera_summary.text()
    node.received['image'] -= 3_000_000_000
    window.refresh()
    assert window.camera_label.pixmap() is None
    assert window._preview_scaled is window.rendered_received_ns is None
    assert '과거' in window.camera_label.text()


@pytest.mark.parametrize('mode', ['sensor-sim', 'usb', 'ethernet'])
def test_preview_reuses_only_the_clean_scaled_image_and_resizes(screen, mode):
    node, window = screen(mode)
    window.camera_label.setFixedSize(320, 240)
    msg = frame(node)
    node.receive_image(msg)
    window.render_image()
    key = window.camera_label.pixmap().cacheKey()
    window.render_image()
    assert window.camera_label.pixmap().cacheKey() == key
    painted = window.scaled_camera_image(msg)
    painted.fill(QtGui.QColor('green'))
    window.render_image()
    assert window.camera_label.pixmap().toImage().pixelColor(1, 1).blue() == 255
    window.camera_label.setFixedSize(240, 180)
    window.render_image()
    shown = window.camera_label.pixmap()
    assert shown.size() == QtCore.QSize(240, 180) and shown.cacheKey() != key
    node.mirror_view = False
    window.render_image()
    assert window.camera_label.pixmap().toImage().pixelColor(1, 1).red() == 255


@pytest.mark.parametrize('encoding, pixel, rgb', [
    ('bgr8', b'\x05\x27\x51', (81, 39, 5)),
    ('rgb8', b'\x05\x27\x51', (5, 39, 81)),
    ('mono8', b'\x27', (39, 39, 39)),
])
def test_preview_accepts_padded_camera_rows_without_changing_source(screen, encoding, pixel, rgb):
    node, window = screen()
    msg = frame(node)
    msg.encoding = encoding
    row = pixel * msg.width + b'\xff' * 8
    msg.step = len(row)
    original = row * msg.height
    msg.data = original
    node.receive_image(msg)
    window.render_image()
    shown = window.camera_label.pixmap().toImage()
    assert shown.pixelColor(1, shown.height()-1).getRgb()[:3] == rgb
    assert bytes(msg.data) == original


def test_ethernet_approval_is_bridge_only_and_requires_fresh_coordinates(screen):
    node, window = screen('ethernet')
    sent = []
    node.approve_pub = type('Publisher', (), {'publish': lambda self, msg: sent.append(msg.data)})()
    node.request_command('static_lock')
    assert not sent
    stamp = node.get_clock().now().nanoseconds * 1e-9
    node.receive_coordinate_status('lock', String(data=json.dumps(dict(stamp=stamp,
        coordinate_valid=True, approval_state='waiting', target_lock_state='unlocked'))))
    window.refresh()
    assert window.static_buttons['static_lock'].isEnabled()
    node.request_command('static_lock')
    node.request_command('static_lock')
    assert sent == [True]
    node.request_command('static_unlock')
    assert sent == [True, False]
    assert '기체 비행 중단 명령은 아님' in node.command_message


def test_coordinate_panel_never_conflates_live_and_locked_targets():
    text = coordinate_status_text(dict(raw_ned=[1, 2, 3], ned=[1.1, 2.1, 3.1]),
        dict(locked_ned=[1, 2, 3], target_drift_m=.173, target_lock_state='locked'))
    assert '원시 관측 NED: 1.000, 2.000, 3.000 m' in text
    assert '필터 관측 NED: 1.100, 2.100, 3.100 m' in text
    assert '경로 고정 NED: 1.000, 2.000, 3.000 m' in text
    assert '0.173 m' in text


def test_usb_optical_coordinates_do_not_populate_ned_or_path(screen):
    node, window = screen()
    node.receive_usb_status(String(data=json.dumps(dict(coordinate_valid=True,
        optical_xyz_m=[1, 2, 3], range_m=3.74, coordinate_reason='ready', result_age_sec=.1))))
    window.refresh()
    assert '카메라 광학' in window.coordinate_summary.text()
    assert '1.000, 2.000, 3.000 m' in window.coordinate_summary.text()
    assert '최근 교정 관측 거리 미확인' in window.coordinate_summary.text()  # Missing calibration provenance.
    assert window.plot.tracks == []
    assert window.plot.observation_path == []
    node.usb_received -= 3_000_000_000
    window.refresh()
    assert '1.000, 2.000, 3.000 m' not in window.coordinate_summary.text()


def test_usb_coordinate_display_expires_with_result_age_while_video_stays_live(screen,monkeypatch):
    from balloon_locator import hardware_ui
    node,window=screen()
    clock=[time.monotonic_ns()]
    monkeypatch.setattr(hardware_ui.time,'monotonic_ns',lambda:clock[0])
    node.receive_image(frame(node))
    node.receive_usb_status(String(data=json.dumps(dict(video='live',coordinate_valid=True,
        optical_xyz_m=[1.,2.,3.],range_m=3.74,coordinate_reason='ready',result_age_sec=.49,
        coordinate_basis='supplied_calibration_and_balloon_diameter'))))
    window.refresh()
    assert '1.000, 2.000, 3.000 m' in window.coordinate_summary.text()
    assert '최근 교정 관측 거리 ≈ 3.74 m' in window.coordinate_summary.text()
    clock[0]+=20_000_000  # The packet is recent, but its measurement is now 510 ms old.
    node.receive_image(frame(node))
    window.refresh()
    assert node.display_image() is not None
    assert not node.current_usb_status()['coordinate_valid']
    assert '1.000, 2.000, 3.000 m' not in window.coordinate_summary.text()
    assert '최근 교정 관측 거리 미확인' in window.coordinate_summary.text()
    assert node.current_usb_status()['optical_xyz_m'] is None
    assert node.current_usb_status()['range_m'] is None
    assert node.usb_status['coordinate_valid'] is True  # Do not mutate the received packet.


@pytest.mark.parametrize('age',[None,-.1,float('nan'),float('inf'),True,'0.1'])
def test_usb_coordinate_display_requires_a_valid_result_age(screen,age):
    node,window=screen()
    node.receive_usb_status(String(data=json.dumps(dict(coordinate_valid=True,
        optical_xyz_m=[1.,2.,3.],coordinate_reason='ready',result_age_sec=age))))
    window.refresh()
    assert not node.current_usb_status()['coordinate_valid']
    assert '1.000, 2.000, 3.000 m' not in window.coordinate_summary.text()


def test_raw_subscription_is_unique_and_usb_detection_never_rewinds_video(screen):
    node, window = screen()
    image_topics = [sub.topic_name for sub in node.subscriptions if sub.msg_type is Image]
    assert '/jol/camera/annotated' not in image_topics
    assert image_topics.count('/camera/image_raw') == 1
    first = frame(node)
    node.receive_image(first)
    second = frame(node)
    second.header.stamp = Time(nanoseconds=Time.from_msg(first.header.stamp).nanoseconds + 20_000_000).to_msg()
    node.receive_image(second)
    detections = Detection2DArray(header=first.header)
    node.receive_detections(detections)
    assert node.display_image() is second
    assert node.image_history.maxlen == 3


def test_repeated_usb_images_are_not_presented_as_live(screen):
    node, window = screen()
    node.receive_image(frame(node))
    node.receive_usb_status(String(data=json.dumps(dict(video='repeated_image', coordinate_valid=False))))
    window.refresh()
    assert node.display_image() is None
    assert window.camera_label.pixmap() is None
    assert '반복 영상' in window.mode_label.text()


@pytest.mark.parametrize('mode', ['usb', 'ethernet'])
@pytest.mark.parametrize('age_source', ['receipt', 'stamp'])
def test_field_camera_expires_at_half_second_and_uses_current_preview(screen, mode, age_source):
    node, window = screen(mode)
    main = frame(node)
    if age_source == 'stamp':
        main.header.stamp = Time(nanoseconds=Time.from_msg(main.header.stamp).nanoseconds-700_000_000).to_msg()
    node.receive_image(main)
    if age_source == 'receipt':
        node.received['image'] -= 700_000_000
    if mode == 'ethernet':
        preview = frame(node)
        preview.header.frame_id = 'camera_preview'
        node.receive_preview(preview)
    window.refresh()
    if mode == 'ethernet':
        assert window.rendered_image is preview and node.preview_fallback_active
    else:
        assert window.rendered_image is None and window.camera_label.pixmap() is None
        assert window.connection_labels['video'].property('checkState') != 'pass'
    fresh = frame(node)
    node.receive_image(fresh)
    assert node.display_image() is fresh and not node.preview_fallback_active


@pytest.mark.parametrize('video,capture', [
    ('waiting', 'USB capture disconnected'), ('repeated_image', 'streaming'),
    ('live', 'USB capture frame stale')])
def test_usb_video_fault_requires_live_status_then_a_new_frame(screen, video, capture):
    node, window = screen()
    node.receive_image(frame(node))
    usb_workflow(node, video=video, capture=capture)
    assert node.display_image() is None
    node.usb_received -= 3_000_000_000
    node.receive_image(frame(node))
    assert not node.current_usb_status() and node.display_image() is None
    node.receive_usb_status(String(data='{}'))
    assert node.display_image() is None
    delayed = frame(node)
    usb_workflow(node, video='live', capture='streaming')
    node.receive_image(delayed)
    window.refresh()
    assert window.rendered_image is None and window.camera_label.pixmap() is None
    new = frame(node)
    node.receive_image(new)
    assert node.display_image() is new
    usb_workflow(node, video='live', capture='streaming')
    assert node.display_image() is new  # Normal periodic reports must not hide a current frame.


def test_camera_reopen_without_waiting_packet_clears_previous_preview(screen):
    node, window = screen()
    usb_workflow(node, video='live', capture='streaming', capture_session=1)
    previous = frame(node)
    node.receive_image(previous)
    assert node.display_image() is previous
    usb_workflow(node, video='live', capture='streaming', capture_session=2)
    window.refresh()
    assert window.rendered_image is None
    recent = frame(node)
    node.receive_image(recent)
    assert node.display_image() is recent


@pytest.mark.parametrize('new_id,reader', [('camera-session', 2), ('new-camera-app', 1)])
def test_new_capture_needs_its_own_connection_check(screen, new_id, reader):
    node, window = screen()
    usb_workflow(node, video='live', capture='streaming', capture_session=1)
    node.receive_image(frame(node))
    metrics = dict(usb_session_id='camera-session', capture_session=1)
    window.preflight._handle_packet(dict(check='video', state='pass', detail='연속 영상 수신', metrics=metrics))
    window._refresh_connection_checks()
    label = window.connection_labels['video']
    assert label.text() == '영상 수신'
    usb_workflow(node, video='live', capture='streaming', capture_session=reader, usb_session_id=new_id)
    node.receive_image(frame(node))
    window.refresh()
    assert node.display_image() is not None
    assert label.text() == '영상 재점검' and label.property('checkState') != 'pass'
    assert '현재 영상 수신 중' in label.toolTip() and '연결 변경' in label.toolTip()
    assert window.preflight.results['video']['metrics'] == metrics
    assert not window.static_buttons['static_launch'].isEnabled()
    window.preflight._handle_packet(dict(check='video', state='pass', detail='연속 영상 수신',
        metrics=dict(usb_session_id=new_id, capture_session=reader)))
    assert label.text() == '영상 수신' and label.property('checkState') == 'pass'


def test_camera_status_outage_alone_does_not_hide_continuous_images(screen):
    node, window = screen()
    usb_workflow(node, video='live', capture='streaming', capture_session=1)
    node.receive_image(frame(node))
    window.preflight._handle_packet(dict(check='video', state='pass', detail='연속 영상 수신',
        metrics=dict(usb_session_id='camera-session', capture_session=1)))
    node.usb_received -= 11_000_000_000
    new = frame(node)
    node.receive_image(new)
    window.refresh()
    assert node.display_image() is new
    assert not window._camera_check_matches()
    assert window.connection_labels['video'].text() == '영상 재점검'
    assert '카메라 상태 미수신' in window.connection_labels['video'].toolTip()


def test_camera_reopen_image_before_status_does_not_flash_old_session(screen):
    node, window = screen()
    usb_workflow(node, video='live', capture='streaming', capture_session=1)
    node.receive_image(frame(node))
    assert node.display_image() is not None
    node.usb_received -= 11_000_000_000
    node.received['image'] -= 11_000_000_000
    node.receive_image(frame(node))
    assert node.display_image() is None
    node.receive_usb_status(String(data='{}'))
    assert node.display_image() is None
    usb_workflow(node, video='live', capture='streaming', capture_session=2)
    assert node.display_image() is None
    new = frame(node)
    node.receive_image(new)
    assert node.display_image() is new


@pytest.mark.parametrize('capture, expected', [
    ('USB capture: Device or resource busy', '사용 중'),
    ('USB capture unavailable: [Errno 13] Permission denied', '권한'),
    ('USB capture: Input/output error', '입출력'),
    ('USB capture disconnected', '연결 끊김'),
    ('USB capture stalled: no complete frame', '수신 정지'),
    ('USB capture frame stale', '수신 지연'),
    ('USB capture EOF before a new complete frame', '입력 종료'),
    ('USB capture identity changed', '장치 변경'),
    ('USB capture identity unavailable', '장치 정보 미확인'),
    ('native source size not verified', '원본 해상도'),
])
def test_field_shows_only_current_capture_problem(screen, capture, expected):
    node, window = screen()
    usb_workflow(node, video='waiting', capture=capture)
    window.refresh()
    assert expected in window.camera_label.text()
    assert expected in window.field_video_meta.text()
    node.usb_received -= 10_000_000_000
    window.refresh()
    assert expected not in window.camera_label.text()
    assert expected not in window.field_video_meta.text()
    usb_workflow(node, video='live', capture='streaming')
    node.receive_image(frame(node))
    window.refresh()
    assert window.camera_label.pixmap() is not None
    assert '40 × 30' in window.field_video_meta.text()


def test_sim_clock_rollback_clears_both_views_without_another_callback(screen, monkeypatch):
    node, window = screen('sensor-sim')
    msg = frame(node)
    clock = [image_stamp(msg)]
    monkeypatch.setattr(node, 'clocks', lambda: dict(sim_stamp=clock[0]))
    node.receive_image(msg)
    node.receive_onboard_image('raw', msg)
    window.refresh()
    assert window.camera_label.pixmap() is not None
    assert window.onboard_panel.image.pixmap() is not None
    clock[0] -= .001
    window.refresh()
    assert window.camera_label.pixmap() is None
    assert window.onboard_panel.image.pixmap() is None


@pytest.mark.parametrize('preview', [False, True])
def test_camera_replays_cannot_rewind_or_refresh_the_display(screen, preview, monkeypatch):
    node, _ = screen('ethernet' if preview else 'usb')
    receive = node.receive_preview if preview else node.receive_image
    submitted = []
    monkeypatch.setattr(node.video_recorder, 'submit', submitted.append)
    stamp_ns = node.get_clock().now().nanoseconds - 20_000_000

    def packet(offset=0, source='camera_optical'):
        msg = frame(node)
        msg.header.frame_id = source
        msg.header.stamp = Time(nanoseconds=stamp_ns + offset).to_msg()
        return msg

    first = packet()
    receive(first)
    receive(packet(60_000_000_000))
    receive(packet(-15_000_000))
    assert node.display_image() is first
    newer = packet(1)
    receive(newer)
    assert node.display_image() is newer
    if preview:
        node.preview_received -= 3_000_000_000
    else:
        node.received['image'] -= 3_000_000_000
    receive(packet(1))
    assert node.display_image() is None
    other = packet(-1, 'replacement_camera')
    receive(other)
    assert node.display_image() is other
    assert submitted == ([] if preview else [first, newer, other])


def test_clock_rollback_resets_both_camera_inputs(screen, monkeypatch):
    node, _ = screen('ethernet')
    msg = frame(node)
    clock = [image_stamp(msg)]
    monkeypatch.setattr(node, 'clocks', lambda: dict(sim_stamp=clock[0]))
    node.receive_image(msg)
    node.receive_preview(msg)
    clock[0] -= .001
    node.check_clock()
    assert node.display_image() is None
    msg.header.stamp = Time(nanoseconds=Time.from_msg(msg.header.stamp).nanoseconds - 1_000_000).to_msg()
    node.receive_preview(msg)
    assert node.display_image() is msg and node.preview_fallback_active


def test_retransmission_can_repair_a_malformed_exposure_only_once(screen):
    node, _ = screen('usb')
    broken, fixed, duplicate = frame(node), frame(node), frame(node)
    fixed.header.stamp = duplicate.header.stamp = broken.header.stamp
    broken.data = b''
    node.receive_image(broken)
    assert node.display_image() is None and node.image_format_error
    node.receive_image(fixed)
    assert node.display_image() is fixed
    node.receive_image(duplicate)
    assert node.display_image() is fixed


@pytest.mark.parametrize('fault', ['encoding', 'truncated', 'stride'])
def test_invalid_camera_frame_is_not_reported_as_live_and_recovers(screen, fault):
    node, window = screen()
    node.receive_image(frame(node))
    window.refresh()
    assert window.camera_label.pixmap() is not None
    bad = frame(node)
    if fault == 'encoding':
        bad.encoding = '16UC1'
    elif fault == 'stride':
        bad.step -= 1
    else:
        bad.data = b'\x00'
    node.receive_image(bad)
    window.refresh()
    assert node.display_image() is None
    assert window.camera_label.pixmap() is None and window.rendered_image is None
    assert all('형식 오류' in label.text() for label in
               (window.camera_label, window.mode_label, window.camera_summary, window.field_video_meta))
    assert window.connection_labels['video'].property('checkState') == 'fail'
    node.received['image'] -= 3_000_000_000
    window.refresh()
    assert '형식 오류' not in window.mode_label.text()
    good = frame(node)
    node.receive_image(good)
    window.refresh()
    assert window.rendered_image is good and window.camera_label.pixmap() is not None
    assert window.mode_label.text() == '실시간 영상 수신'
    assert window.connection_labels['video'].property('checkState') == 'pass'


def test_ethernet_uses_valid_preview_when_primary_image_is_malformed(screen):
    node, window = screen('ethernet')
    primary, preview = frame(node), frame(node)
    primary.data = b''
    node.receive_image(primary)
    node.receive_preview(preview)
    window.refresh()
    assert node.display_image() is preview and node.preview_fallback_active
    assert window.rendered_image is preview and '형식 오류' not in window.mode_label.text()
    preview.data = b''
    window.refresh()
    assert node.display_image() is None and not node.preview_fallback_active
    assert '형식 오류' in window.camera_label.text()


def test_invalid_candidate_and_ekf_frame_are_explicit():
    text = coordinate_status_text(dict(ned=[1, 2, 3], valid=False),
        dict(target_ned=[40, 50, -10], locked=True))
    assert '유효하지 않은 후보' in text
    assert '경로 고정 기체 EKF NED: 40.000, 50.000, -10.000 m' in text
    unlocked = coordinate_status_text({}, dict(target_ned=[40, 50, -10], locked=False))
    assert '40.000' not in unlocked


def test_usb_refresh_keeps_final_labels_until_the_source_changes(screen, monkeypatch):
    node, window = screen()
    node.receive_usb_status(String(data=json.dumps(dict(processing_state='idle'))))
    window.refresh()
    for label in (window.observer_policy, window.observer_detail, window.world_summary,
                  window.observation_card.value, window.observation_card.detail, window.camera_status):
        original = label.setText

        def check(value, widget=label, write=original):
            assert value == widget.text()
            write(value)

        monkeypatch.setattr(label, 'setText', check)
    window.refresh()


def test_csrt_only_box_remains_visible_without_metric_detection(screen):
    node, window = screen()
    image = frame(node)
    node.receive_image(image)
    empty = Detection2DArray(header=image.header)
    node.receive_detections(empty)
    target = Detection2D()
    target.bbox.center.position.x, target.bbox.center.position.y = 20., 15.
    target.bbox.size_x, target.bbox.size_y = 12., 12.
    tracked = Detection2DArray(header=image.header, detections=[target])
    node.receive_tracking_targets(tracked)
    node.receive_usb_status(String(data=json.dumps(dict(video='live', coordinate_valid=False,
        coordinate_reason='tracking_only', target_source='tracked'))))
    window.refresh()
    assert window.tracking_only_box_drawn is True
    assert node.sensor_detections.detections == []
    assert window.plot.tracks == []
    assert '미설정 / 유효하지 않음' in window.coordinate_summary.text()


@pytest.mark.parametrize('count, expected', [
    (0, '0개'), (3, '3개'), (None, '미확인'), (True, '미확인'), (-1, '미확인')])
def test_camera_reports_roi_count_without_guessing_enabled_state(screen, count, expected):
    node, window = screen()
    node.receive_usb_status(String(data=json.dumps(dict(
        detector_backend='yolo_opencv', yolo_batch_rois=True, color_roi_count=count,
        processing_state='idle'))))
    window.refresh()
    assert f'색상 ROI {expected}' in window.camera_status.text()
    assert 'YOLO 0회' not in window.camera_status.text()
    assert 'YOLO 후보 0' not in window.camera_summary.text()


@pytest.mark.parametrize('mode', ['sensor-sim', 'ethernet'])
def test_camera_diagnostics_do_not_mix_in_usb_backend(screen, mode):
    node, window = screen(mode)
    node.receive_usb_status(String(data=json.dumps(dict(
        detector_backend='yolo_opencv', color_roi_count=3, processing_state='running'))))
    window.refresh()
    assert 'YOLO' not in window.camera_status.text()
    assert '색상 ROI' not in window.camera_status.text()


@pytest.mark.parametrize('mirror', [True, False])
def test_yolo_candidate_is_visible_but_never_a_measurement_or_control_target(screen, mirror):
    node, window = screen()
    node.mirror_view = mirror
    image = frame(node)
    node.receive_image(image)
    node.receive_detections(Detection2DArray(header=image.header))
    target = Detection2D()
    target.bbox.center.position.x, target.bbox.center.position.y = 10., 15.
    target.bbox.size_x, target.bbox.size_y = 8., 10.
    hypothesis = ObjectHypothesisWithPose()
    hypothesis.hypothesis.class_id, hypothesis.hypothesis.score = 'red', .9058
    target.results.append(hypothesis)
    node.receive_yolo_proposals(Detection2DArray(header=image.header, detections=[target]))
    node.receive_usb_status(String(data=json.dumps(dict(video='live', coordinate_valid=False,
        detector_backend='yolo_opencv', yolo_proposals=1, yolo_confidence_max=.9058))))
    window.refresh()
    assert window.yolo_proposal_box_drawn is True
    assert 'YOLO 후보 1 · 윤곽 측정 0' in window.camera_summary.text()
    assert 'YOLO + OpenCV · 색상 ROI 미확인' in window.camera_status.text()
    rendered = window.camera_label.pixmap().toImage()
    x = round((26. if mirror else 6.) * rendered.width() / image.width)
    y = round(15. * rendered.height() / image.height)
    assert any(rendered.pixelColor(x + delta, y).name() == '#66b8ff' for delta in (-2, -1, 0, 1, 2))
    assert node.sensor_detections.detections == []
    assert node.sensor_tracking_targets is None
    assert window.plot.tracks == []
    assert '미설정 / 유효하지 않음' in window.coordinate_summary.text()
    assert not window.static_buttons['static_lock'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('mismatch', ['stamp', 'frame', 'stale', 'empty'])
def test_yolo_candidate_is_not_drawn_on_a_different_or_stale_image(screen, mismatch):
    node, window = screen()
    image = frame(node)
    node.receive_image(image)
    proposal = Detection2D()
    proposal.bbox.center.position.x, proposal.bbox.center.position.y = 10., 15.
    proposal.bbox.size_x, proposal.bbox.size_y = 8., 10.
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id, result.hypothesis.score = 'red', .9
    proposal.results.append(result)
    message = Detection2DArray(detections=[] if mismatch == 'empty' else [proposal])
    message.header.frame_id = 'wrong' if mismatch == 'frame' else image.header.frame_id
    message.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds
                                - (20_000_000 if mismatch == 'stamp' else 0)).to_msg()
    node.receive_yolo_proposals(message)
    if mismatch == 'stale':
        node.received['image'] -= 3_000_000_000
    window.refresh()
    assert window.yolo_proposal_box_drawn is False


def visual_message(image, predicted=False):
    target = Detection2D()
    target.id = 'yolo_predicted' if predicted else 'yolo_detected'
    target.bbox.center.position.x, target.bbox.center.position.y = 10., 15.
    target.bbox.size_x, target.bbox.size_y = 8., 10.
    result = ObjectHypothesisWithPose()
    result.hypothesis.class_id, result.hypothesis.score = 'red', .9
    target.results.append(result)
    return Detection2DArray(header=image.header, detections=[target])


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('observed_id', ['yolo_observed', 'opencv_observed'])
def test_ethernet_observation_is_mirrored_but_never_a_coordinate_or_approval(screen, mirror, observed_id):
    node, window = screen('ethernet', aiming_topic='/custom/aiming')
    topics = [sub.topic_name for sub in node.subscriptions]
    assert '/custom/aiming' in topics
    assert '/balloon/visual_target' not in topics
    node.mirror_view = mirror
    image = frame(node)
    node.receive_image(image)
    target = visual_message(image)
    target.detections[0].id = observed_id
    node.receive_visual_target(target)
    window.refresh()
    assert window.visual_target_box_drawn
    assert window.visual_target_label == 'ballon 90.0% / OBSERVED / NO RANGE'
    rendered = window.camera_label.pixmap().toImage()
    x = round((26. if mirror else 6.) * rendered.width() / image.width)
    ys = range(round(11 * rendered.height() / image.height), round(19 * rendered.height() / image.height))
    assert any(rendered.pixelColor(x + delta, y).name() == '#72d6aa'
               for delta in (-2, -1, 0, 1, 2) for y in ys)
    assert node.sensor_detections is None
    assert node.sensor_tracking_targets is None
    assert node.display_detections() == (None, False)
    assert window.plot.tracks == []
    assert not window.static_buttons['static_lock'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()
    node.request_command('static_lock')
    assert node.pending_broadcast_request is None


@pytest.mark.parametrize('invalid', ['stamp', 'frame', 'stale', 'expired_source', 'expired_receipt',
                                   'empty', 'ambiguous', 'predicted', 'confirmed'])
def test_ethernet_aiming_requires_one_current_observation(screen, invalid):
    node, window = screen('ethernet')
    image = frame(node)
    node.receive_image(image)
    target = visual_message(image)
    target.detections[0].id = 'yolo_observed'
    target.header = type(image.header)()
    target.header.frame_id = 'wrong' if invalid == 'frame' else image.header.frame_id
    target.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds
                             - (20_000_000 if invalid == 'stamp' else 0)).to_msg()
    if invalid == 'stale':
        node.received['image'] -= 3_000_000_000
    elif invalid == 'empty':
        target.detections = []
    elif invalid == 'ambiguous':
        target.detections.append(target.detections[0])
    elif invalid in ('predicted', 'confirmed'):
        target.detections[0].id = 'yolo_predicted' if invalid == 'predicted' else 'yolo_detected'
    node.receive_visual_target(target)
    if invalid == 'expired_source':
        image.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds - 600_000_000).to_msg()
        target.header.stamp = image.header.stamp
    elif invalid == 'expired_receipt':
        node.received['aiming'] -= 600_000_000
    window.refresh()
    assert not window.visual_target_box_drawn
    assert node.display_detections() == (None, False)


def test_ethernet_observation_uses_matching_history_without_freezing_video(screen):
    node, window = screen('ethernet')
    first = frame(node)
    first.header.stamp = Time(nanoseconds=node.get_clock().now().nanoseconds - 300_000_000).to_msg()
    node.receive_image(first)
    target = visual_message(first)
    target.detections[0].id = 'yolo_observed'
    node.receive_visual_target(target)
    second = frame(node)
    second.header.stamp = Time(nanoseconds=Time.from_msg(first.header.stamp).nanoseconds + 20_000_000).to_msg()
    node.receive_image(second)
    assert node.display_image() is first
    later = frame(node)
    node.receive_image(later)
    assert node.display_image() is later
    window.refresh()
    assert not window.visual_target_box_drawn


@pytest.mark.parametrize('metric_state', ['matching', 'old_stamp', 'wrong_frame', 'empty'])
def test_ethernet_aiming_label_does_not_contradict_same_frame_metric_detection(screen, metric_state):
    node, window = screen('ethernet')
    image = frame(node)
    node.receive_image(image)
    target = visual_message(image)
    target.detections[0].id = 'yolo_observed'
    node.receive_visual_target(target)
    metric = visual_message(image)
    metric.header = type(image.header)()
    metric.header.frame_id = 'wrong' if metric_state == 'wrong_frame' else image.header.frame_id
    metric.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds
                             - (20_000_000 if metric_state == 'old_stamp' else 0)).to_msg()
    if metric_state == 'empty':
        metric.detections = []
    node.receive_detections(metric)
    window.refresh()
    assert window.visual_target_box_drawn
    assert window.visual_target_label == ('ballon 90.0% / OBSERVED / '
                                          + ('AIMING' if metric_state == 'matching' else 'NO RANGE'))
    assert not window.static_buttons['static_lock'].isEnabled()
    assert node.pending_broadcast_request is None


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('overlay,color', [
    ('proposal', '#66b8ff'), ('metric', '#72d6aa'), ('tracked', '#ffca28'),
    ('detected', '#72d6aa'), ('predicted', '#ffca28')])
def test_box_edges_align_with_displayed_mask(screen, mirror, overlay, color):
    node, window = screen()
    node.mirror_view = mirror
    image = frame(node)
    # Pixel cells [6, 14) x [10, 20) have the same continuous edges as the box.
    image.data = bytes(channel for y in range(image.height) for x in range(image.width)
                       for channel in ((255, 0, 0) if 6 <= x < 14 and 10 <= y < 20 else (0, 0, 0)))
    node.receive_image(image)
    target = visual_message(image, predicted=overlay == 'predicted')
    {'proposal': node.receive_yolo_proposals, 'metric': node.receive_detections,
     'tracked': node.receive_tracking_targets, 'detected': node.receive_visual_target,
     'predicted': node.receive_visual_target}[overlay](target)
    # Enlarge each source pixel so a one-pixel shift cannot hide under the pen.
    window.camera_label.setFixedSize(400, 300)
    window.refresh()
    mask = window.pixmap.toImage()
    occupied = [x for x in range(mask.width()) if mask.pixelColor(x, 15).red() == 255]
    rendered = window.camera_label.pixmap().toImage()
    sx, sy = rendered.width() / image.width, rendered.height() / image.height
    for edge in (min(occupied), max(occupied) + 1):
        assert any(rendered.pixelColor(round(edge * sx), y).name() == color
                   for y in range(round(12 * sy), round(18 * sy)))


@pytest.mark.parametrize('predicted', [False, True])
@pytest.mark.parametrize('mirror', [False, True])
def test_visual_target_is_mirrored_display_only_and_suppresses_duplicate_proposal(screen, predicted, mirror):
    node, window = screen()
    node.mirror_view = mirror
    image = frame(node)
    node.receive_image(image)
    node.receive_detections(Detection2DArray(header=image.header))
    target = visual_message(image, predicted)
    node.receive_yolo_proposals(target)
    node.receive_visual_target(target)
    window.refresh()
    assert window.visual_target_box_drawn
    assert not window.yolo_proposal_box_drawn
    assert window.visual_target_label == 'ballon 90.0% / ' + ('박스 예측' if predicted else '영상 관측')
    rendered = window.camera_label.pixmap().toImage()
    x = round((26. if mirror else 6.) * rendered.width() / image.width)
    ys = range(round(11 * rendered.height() / image.height), round(19 * rendered.height() / image.height))
    assert any(rendered.pixelColor(x + delta, y).name() == ('#ffca28' if predicted else '#72d6aa')
               for delta in (-2, -1, 0, 1, 2) for y in ys)
    assert node.sensor_tracking_targets is None
    assert node.display_detections()[0].detections == []
    assert window.plot.tracks == []
    assert not window.static_buttons['static_lock'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('invalid', ['stamp', 'future', 'frame', 'stale', 'expired_receipt',
                                   'empty', 'unknown', 'nan', 'outside', 'score'])
def test_visual_target_invalid_or_stale_is_hidden(screen, invalid):
    node, window = screen()
    image = frame(node)
    node.receive_image(image)
    target = visual_message(image)
    # Separate header; mutating it must not mutate the input image header.
    target.header = type(image.header)()
    target.header.frame_id = 'wrong' if invalid == 'frame' else image.header.frame_id
    target.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds
                             - (251_000_000 if invalid == 'stamp' else
                                -20_000_000 if invalid == 'future' else 0)).to_msg()
    if invalid == 'stale':
        node.received['image'] -= 3_000_000_000
    elif invalid == 'empty':
        target.detections = []
    elif invalid == 'unknown':
        target.detections[0].id = 'other'
    elif invalid == 'nan':
        target.detections[0].bbox.size_x = float('nan')
    elif invalid == 'outside':
        target.detections[0].bbox.center.position.x = -10.
    elif invalid == 'score':
        target.detections[0].results[0].hypothesis.score = float('nan')
    node.receive_visual_target(target)
    if invalid == 'expired_receipt':
        node.received['aiming'] -= 600_000_000
    window.refresh()
    assert not window.visual_target_box_drawn


def test_visual_target_uses_latest_usb_video_and_expired_prediction_is_hidden(screen):
    node, window = screen()
    first = frame(node)
    first.header.stamp = Time(nanoseconds=node.get_clock().now().nanoseconds - 300_000_000).to_msg()
    node.receive_image(first)
    node.receive_visual_target(visual_message(first, predicted=True))
    second = frame(node)
    second.header.stamp = Time(nanoseconds=Time.from_msg(first.header.stamp).nanoseconds + 20_000_000).to_msg()
    node.receive_image(second)
    assert node.display_image() is second
    later = frame(node)
    node.receive_image(later)
    assert node.display_image() is later
    window.refresh()
    assert not window.visual_target_box_drawn


@pytest.mark.parametrize('predicted', [False, True])
def test_delayed_usb_visual_box_does_not_rewind_video_or_refresh_measurement(screen, predicted):
    node, window = screen()
    start = node.get_clock().now().nanoseconds - 350_000_000
    def at(offset_ms):
        image = frame(node)
        image.header.stamp = Time(nanoseconds=start + offset_ms * 1_000_000).to_msg()
        return image
    first, second, third = at(0), at(100), at(300)
    node.receive_image(first)
    node.receive_image(second)
    window.refresh()
    assert window.rendered_image is second
    target = visual_message(first, predicted)
    node.receive_visual_target(target)
    node.receive_detections(visual_message(first))
    node.receive_usb_status(String(data=json.dumps(dict(video='live', coordinate_valid=False,
        photo_test=True, photo_range=dict(range_m=2.34, basis='assumed_size_and_fov_photo_test',
        frame_id=first.header.frame_id, stamp=image_stamp(first))))))
    window.refresh()
    assert window.rendered_image is second and node.display_image() is second
    assert window.visual_target_box_drawn and window.visual_target_label.endswith('/ +100 ms')
    assert node.current_photo_range(second) is None
    assert image_stamp(target) == image_stamp(first)
    node.receive_image(third)
    window.refresh()
    assert window.rendered_image is third and not window.visual_target_box_drawn
    node.receive_visual_target(visual_message(second, predicted))
    window.refresh()
    assert window.rendered_image is third and window.visual_target_box_drawn
    assert window.visual_target_label.endswith('/ +200 ms')
    assert image_stamp(node.sensor_detections) == image_stamp(first)
    assert node.display_detections()[0] is node.sensor_detections
    assert not window.tracking_only_box_drawn and window.plot.tracks == []
    assert not window.static_buttons['static_lock'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('delay_ms', [151, 230, 250])
def test_usb_visual_box_tolerates_brief_inference_jitter_without_new_measurement(screen, delay_ms):
    node, window = screen()
    image = frame(node)
    target = visual_message(frame(node))
    target.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds
                              - delay_ms * 1_000_000).to_msg()
    node.receive_image(image)
    node.receive_visual_target(target)
    window.refresh()
    assert window.rendered_image is image and window.visual_target_box_drawn
    assert window.visual_target_label.endswith(f'/ +{delay_ms} ms')
    assert node.sensor_detections is None and node.sensor_tracking_targets is None
    assert not window.static_buttons['static_lock'].isEnabled()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('change', ['session', 'zoom', 'empty'])
def test_usb_display_box_is_cleared_when_its_observation_context_changes(screen, change):
    node, window = screen()
    packet = dict(video='live', usb_session_id='old', gimbal_control=dict(zoom_generation=3))
    node.receive_usb_status(String(data=json.dumps(packet)))
    image = frame(node)
    node.receive_image(image)
    node.receive_visual_target(visual_message(image))
    window.refresh()
    assert window.visual_target_box_drawn
    if change == 'empty':
        node.receive_visual_target(Detection2DArray(header=image.header))
    else:
        if change == 'session': packet['usb_session_id'] = 'new'
        else: packet['gimbal_control']['zoom_generation'] += 1
        node.receive_usb_status(String(data=json.dumps(packet)))
    window.refresh()
    assert not window.visual_target_box_drawn
    if change == 'session':
        assert node.display_image() is None and window.camera_label.pixmap() is None
        fresh = frame(node)
        node.receive_image(fresh)
        assert node.display_image() is fresh
    else:
        assert node.display_image() is image


@pytest.mark.parametrize('state', ['fresh', 'prediction', 'old_stamp', 'old_box', 'different_exposure', 'wrong_frame', 'stale_status', 'invalid_range'])
def test_photo_assumption_range_is_fresh_display_only(screen, state):
    node, window = screen()
    image = frame(node)
    node.receive_image(image)
    box_image = image
    if state in ('old_box', 'different_exposure'):
        box_image = frame(node)
        lag_ns = 100_000_000 if state == 'old_box' else 1
        box_image.header.stamp = Time(nanoseconds=Time.from_msg(image.header.stamp).nanoseconds - lag_ns).to_msg()
    node.receive_visual_target(visual_message(box_image, predicted=state == 'prediction'))
    photo = dict(range_m=2.34, depth_m=2.30, diameter_m=.30, horizontal_fov_deg=60.,
                 basis='assumed_size_and_fov_photo_test', stamp=image_stamp(image),
                 frame_id=image.header.frame_id)
    if state == 'old_stamp':
        photo['stamp'] -= .1
    elif state == 'wrong_frame':
        photo['frame_id'] = 'wrong'
    elif state == 'invalid_range':
        photo['range_m'] = float('nan')
    node.receive_usb_status(String(data=json.dumps(dict(video='live', coordinate_valid=False,
        coordinate_reason='calibration_missing', photo_test=True, photo_test_diameter_m=.30,
        photo_test_hfov_deg=60., photo_range=photo))))
    if state == 'stale_status':
        node.usb_received -= 3_000_000_000
    window.refresh()
    text = window.coordinate_summary.text()
    assert ('가정 거리 ≈ 2.34 m' in text) == (state == 'fresh')
    if state != 'stale_status':
        assert '지름 0.30 m · HFOV 60° 가정' in text
        assert '휴대폰까지의 실측 거리 아님' in text
    assert node.sensor_tracking_targets is None
    assert node.sensor_detections is None
    assert window.plot.tracks == []
    assert '미설정 / 유효하지 않음' in text
    assert not window.static_buttons['static_lock'].isEnabled()


@pytest.mark.parametrize('state', ['target_drift_exceeded', 'expired', 'coordinates_invalid',
                                  'rejected_coordinates', 'calibration_changed', 'transport_error', 'not_required'])
def test_revoked_approval_cannot_be_rearmed_by_another_true(screen, state):
    node, window = screen('ethernet')
    stamp = node.get_clock().now().nanoseconds * 1e-9
    node.receive_coordinate_status('lock', String(data=json.dumps(dict(stamp=stamp,
        coordinate_valid=True, approval_state=state))))
    window.refresh()
    assert not window.static_buttons['static_lock'].isEnabled()
    assert window.static_buttons['static_unlock'].isEnabled()
    node.request_command('static_lock')
    assert '취소 확인 후 재승인' in node.command_message


def test_cancel_requires_new_cancelled_confirmation_before_reapproval(screen):
    node, window = screen('ethernet')
    sent = []
    node.approve_pub = type('Publisher', (), {'publish': lambda self, msg: sent.append(msg.data)})()
    old_stamp = node.get_clock().now().nanoseconds * 1e-9
    def status(stamp, state):
        node.receive_coordinate_status('lock', String(data=json.dumps(dict(stamp=stamp,
            coordinate_valid=True, approval_state=state))))
    status(old_stamp, 'cancelled')
    node.request_command('static_lock')
    # The old cancelled state remains cached until the bridge processes True.
    window.refresh()
    assert not node.static_action_allowed('static_lock')
    node.request_command('static_unlock')
    status(old_stamp, 'cancelled')
    window.refresh()
    assert not node.static_action_allowed('static_lock')
    assert node.pending_broadcast_request == 'cancel'
    status(node.get_clock().now().nanoseconds * 1e-9, 'approved')
    window.refresh()
    assert not node.static_action_allowed('static_lock')
    status(node.get_clock().now().nanoseconds * 1e-9, 'cancelled')
    window.refresh()
    assert node.static_action_allowed('static_lock')
    node.request_command('static_lock')
    assert sent == [True, False, True]
    assert node.pending_broadcast_request == 'approve'


@pytest.mark.parametrize('mode', ['usb', 'sensor-sim'])
def test_foreign_bridge_and_station_coordinates_cannot_leak_across_modes(screen, mode):
    node, window = screen(mode)
    stamp = node.get_clock().now().nanoseconds * 1e-9
    node.receive_coordinate_status('observation', String(data=json.dumps(dict(stamp=stamp,
        valid=True, ned=[900., 800., -700.]))))
    node.receive_coordinate_status('lock', String(data=json.dumps(dict(stamp=stamp,
        coordinate_valid=True, approval_state='approved', broadcasting=True, locked_ned=[901., 802., -703.]))))
    node.receive_usb_status(String(data=json.dumps(dict(coordinate_valid=True, optical_xyz_m=[1., 2., 3.]))))
    observation, lock = node.station_packets()
    assert lock == {}
    window.refresh()
    assert '901.000' not in window.coordinate_summary.text()
    assert not window.static_buttons['static_lock'].isEnabled()
    if mode == 'usb':
        assert observation == {}
        assert window.plot.tracks == []
        assert '900.000' not in window.coordinate_summary.text()


def test_disabled_recorder_skips_record_only_metadata_and_timestamps(screen, monkeypatch):
    node, _ = screen('usb')
    clock = node.clocks()
    message = String(data=json.dumps(dict(stamp=clock['sim_stamp'], valid=False)))
    monkeypatch.setattr(node, 'recording_context', lambda: pytest.fail('inactive recording metadata'))
    node.receive_packet('camera', message)
    monkeypatch.setattr(node, 'clocks', lambda: pytest.fail('inactive recording timestamp'))
    node.receive_usb_status(message)
    node.receive_coordinate_status('observation', message)
    assert node.usb_status['stamp'] == node.coordinate_packets['observation'][0]['stamp']


def test_compressed_recording_preserves_rows_and_labels_file_identity(screen, tmp_path, monkeypatch):
    import gzip
    from balloon_locator import station_log_summary as summary
    model = tmp_path/'weights.bin'
    model.write_bytes(b'demo file for digest only')
    monkeypatch.setenv('BALLOON_RECORD_MODEL', str(model))
    monkeypatch.setenv('BALLOON_RECORD_CALIBRATION', str(tmp_path/'missing.json'))
    monkeypatch.setenv('BALLOON_LOG_GZIP', '1')
    monkeypatch.setenv('BALLOON_FIELD_AIRFRAME', 'quadtailsitter')
    monkeypatch.setenv('BALLOON_TRIAL_ID', 'test-001')
    monkeypatch.setenv('BALLOON_RECORD_COMMIT', 'a'*40)
    node, _ = screen('usb')
    assert node.start_recording(tmp_path)
    folder = node.recorder.directory
    packets = [dict(coordinate_valid=True, optical_xyz_m=[0., 1., 2.], result_source_sequence=i,
                    mission=dict(path=dict(samples=[{'x': i}]*41)), detail='수신') for i in range(3)]
    for packet in packets:
        node.receive_usb_status(String(data=json.dumps(packet)))
    node.stop_recording()
    meta = json.loads((folder/'manifest.json').read_text())
    assert meta['recording_id'] == folder.name and meta['trial_id'] == 'test-001'
    assert meta['format_version'] == 5 and meta['telemetry_file'] == 'telemetry.jsonl.gz'
    assert meta['telemetry_topics']['rtl'] == 'local/rtl_status'
    assert meta['context']['run_kind'] == 'unverified'
    assert meta['context']['expected_airframe'] == 'quadtailsitter'
    assert meta['context']['model_sha256'] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert meta['context']['calibration_sha256'] is None
    assert len(meta['context']['station_ui_sha256']) == 64
    assert 'weights.bin' not in json.dumps(meta)
    assert not (folder/'telemetry.jsonl').exists()
    with gzip.open(folder/meta['telemetry_file'], 'rt', encoding='utf-8') as stream:
        assert [json.loads(line)['data'] for line in stream] == packets
    counts = summary._read_session(folder/meta['telemetry_file'])
    assert counts['USB 상태'] == 3 and counts['이벤트'] == 2
    assert counts['기록 ID'] == counts['실험 ID'] == counts['코드 버전'] == counts['모델 해시'] == 1
    assert not counts['교정 출처'] and not counts['미선언 행'] and not counts['동반 오류']


def test_recorded_coordinate_reason_distinguishes_missing_invalid_and_waiting(screen):
    node, _ = screen('usb')
    def recorded(**packet):
        return node.station_recording_row(packet, {}, None)[0]
    assert recorded()['coordinate_reason'] == 'status_stale_or_waiting'
    missing = recorded(coordinate_valid=True, coordinate_reason='ready')
    assert missing['coordinate_reason'] == 'optical_xyz_missing'
    assert not missing['coordinate_valid'] and 'optical_x_m' not in missing
    assert recorded(coordinate_valid=True, optical_xyz_m=[0., False, 2.])['coordinate_reason'] == 'optical_xyz_invalid'
    assert recorded(coordinate_valid=True, optical_xyz_m=[0., 1., 2.])['coordinate_reason'] == 'valid'
    for old_stamp in (None, False, -1, '123', 10**100):
        legacy = recorded(coordinate_valid=True, optical_xyz_m=[0., 1., 2.],
                          timestamp_basis='host_receive', result_received_ns=old_stamp)
        assert legacy.get('position_stamp') is None and legacy.get('position_source_age_s') is None
    assert recorded(coordinate_valid=False, coordinate_reason='calibration_missing')['coordinate_reason'] == 'calibration_missing'
    assert recorded(coordinate_valid=False)['coordinate_reason'] == 'invalid_unreported'
    other, _ = screen('ethernet')
    observation = dict(valid=True, measurement_stamp=other.clocks()['sim_stamp'], reason='ready')
    row, _ = other.station_recording_row({}, observation, None)
    assert not row['coordinate_valid'] and row['coordinate_reason'] == 'ned_missing'


def test_video_badge_waits_for_first_frame_and_skips_unchanged_updates(screen, monkeypatch):
    node, window = screen()
    recorder = SimpleNamespace(active=True, error='', rows=5, directory='test')
    video = SimpleNamespace(active=True, prepared=False, error='', directory='test')
    monkeypatch.setattr(node, 'recorder', recorder)
    monkeypatch.setattr(node, 'video_recorder', video)
    window.refresh_recording()
    assert window.record_badge.property('tone') == 'warning'
    video.prepared = True
    window.refresh_recording()
    assert window.record_badge.property('tone') == 'good'
    with monkeypatch.context() as check:
        for label in (window.record_badge, window.record_label):
            check.setattr(label, 'setText', lambda _: pytest.fail('unchanged video status'))
        recorder.rows += 1
        window.refresh_recording()


@pytest.mark.parametrize('active', [True, False])
def test_video_error_overrides_recording_badge_until_recovery(screen, monkeypatch, active):
    node, window = screen()
    recorder = SimpleNamespace(active=active, error='', rows=5, directory='test')
    monkeypatch.setattr(node, 'recorder', recorder)
    node.video_recorder.error = 'video disk error'
    window.refresh_recording()
    assert window.record_badge.property('tone') == 'error'
    assert 'video disk error' in window.record_label.text()
    assert window.directory_input.isEnabled() is not active
    recorder.error = 'csv disk error'
    window.refresh_recording()
    assert 'video disk error' in window.record_label.text()
    assert 'csv disk error' in window.record_label.text()
    node.video_recorder.error = recorder.error = ''
    window.refresh_recording()
    assert window.record_badge.property('tone') == ('good' if active else 'neutral')
    assert 'disk error' not in window.record_label.text()


@pytest.mark.parametrize('mode', ['usb', 'ethernet'])
def test_station_record_button_saves_coordinates_and_stale_state_only_when_enabled(screen, tmp_path, mode):
    import csv
    node, window = screen(mode)
    root = tmp_path / 'explicit-recording'
    window.directory_input.setText(str(root))

    def receive(index):
        image = frame(node)
        node.receive_image(image)
        if mode == 'usb':
            node.receive_usb_status(String(data=json.dumps(dict(video='live', coordinate_valid=True,
                timestamp_basis='host_receive', result_received_ns=round((image_stamp(image)-.08)*1e9),
                optical_xyz_m=[1. + index, 2., 3.], coordinate_frame='a8_optical',
                coordinate_reason='ready', result_age_sec=.01, result_source_sequence=index, range_m=4.))))
        else:
            stamp = image_stamp(image)
            node.receive_coordinate_status('observation', String(data=json.dumps(dict(stamp=stamp,
                measurement_stamp=stamp, valid=True, reason='ready', ned=[1. + index, 2., -3.]))))

    receive(0)
    window.refresh()
    assert not node.auto_record and not node.recorder.active and not root.exists()
    window.record_button.click()
    directory = node.recorder.directory
    assert node.recorder.active and '종료' in window.record_button.text()
    if mode == 'usb':
        assert window.refresh_timer.interval() == 33
    assert '기록 중' in window.record_badge.text() and str(directory) in window.record_label.text()
    assert not window.directory_input.isEnabled()
    for index in range(1, 4):
        receive(index)
        window.last_csv_write = 0
        window.refresh()
    count = node.recorder.rows
    window.last_csv_write = 0
    for _ in range(5):
        window.refresh()
    assert node.recorder.rows == count  # Timer ticks are not new observations.
    if mode == 'usb':
        node.usb_received -= 3_000_000_000
    else:
        packet, received = node.coordinate_packets['observation']
        node.coordinate_packets['observation'] = (packet, received - 3_000_000_000)
    window.refresh()
    window.record_button.click()
    assert not node.recorder.active and '시작' in window.record_button.text()
    if mode == 'usb':
        assert window.refresh_timer.interval() == 100
    assert '대기' in window.record_badge.text() and window.directory_input.isEnabled()
    sizes = {path.name: path.stat().st_size for path in directory.iterdir()}
    receive(4)
    window.last_csv_write = 0
    window.refresh()
    assert sizes == {path.name: path.stat().st_size for path in directory.iterdir()}

    with (directory / 'selected_target.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    measured = [row for row in rows if row['coordinate_valid'] == 'True']
    field = 'optical_x_m' if mode == 'usb' else 'ned_x_m'
    assert [float(row[field]) for row in measured][-3:] == [2., 3., 4.]
    for row in measured:
        stamp = float(row['position_stamp'])
        assert float(row['position_source_age_s']) == pytest.approx(float(row['sim_stamp'])-stamp)
        if mode == 'usb':
            index = int(row['result_source_sequence'])
            assert float(row['optical_x_m']) == 1. + index
    assert all(row['x_m'] == '' for row in rows)  # Do not change generic world-coordinate semantics.
    assert measured[-1]['coordinate_frame'] == ('a8_optical' if mode == 'usb' else 'NED')
    assert measured[-1]['ned_x_m' if mode == 'usb' else 'optical_x_m'] == ''
    assert rows[-1]['coordinate_valid'] == 'False' and rows[-1][field] == ''
    telemetry = [json.loads(line) for line in (directory / 'telemetry.jsonl').read_text().splitlines()]
    topic = '/balloon/usb_status' if mode == 'usb' else '/balloon/status'
    assert [row['topic'] for row in telemetry] == [topic] * 3
    assert [row['data']['optical_xyz_m' if mode == 'usb' else 'ned'][0] for row in telemetry] == [2., 3., 4.]
    if mode == 'usb':
        for row, event in zip(measured[-3:], telemetry):
            assert float(row['position_stamp']) == event['data']['result_received_ns'] * 1e-9
    manifest = json.loads((directory / 'manifest.json').read_text())
    assert manifest['format_version'] == 4 and manifest['context']['station_mode'] == mode
    from balloon_locator.station_record_quality import scan_companions
    counts = scan_companions(directory, manifest)
    assert counts['좌표 유효'] == len(measured) and not counts['좌표 불일치']
    assert 'local/execution_status' in manifest['context']['aircraft_control_source']
    assert set(row['topic'] for row in telemetry) <= set(manifest['telemetry_topics'].values())
    assert manifest['telemetry_topics']['usb'] == '/balloon/usb_status'
    assert manifest['telemetry_topics']['observation'] == '/balloon/status'
    assert manifest['telemetry_topics']['lock'] == '/balloon/bridge_status'


@pytest.mark.parametrize('state', ['observed', 'predicted', 'nonfinite'])
def test_recorded_photo_range_stays_separate_from_metric_coordinates(screen, tmp_path, state):
    import csv
    node, window = screen()
    window.directory_input.setText(str(tmp_path))
    window.record_button.click()
    image = frame(node)
    node.receive_image(image)
    node.receive_visual_target(visual_message(image, predicted=state == 'predicted'))
    node.receive_usb_status(String(data=json.dumps(dict(video='live', coordinate_valid=False,
        coordinate_reason='calibration_missing', photo_test=True, result_source_sequence=7,
        photo_range=dict(range_m=float('nan') if state == 'nonfinite' else 12.5,
            basis='assumed_size_and_fov_photo_test', stamp=image_stamp(image), frame_id=image.header.frame_id)))))
    window.last_csv_write = 0
    window.refresh()
    assert not node.recorder.error
    directory = node.recorder.directory
    window.record_button.click()
    with (directory / 'selected_target.csv').open() as stream:
        row = list(csv.DictReader(stream))[-1]
    assert row['coordinate_valid'] == 'False' and row['position_observed'] == 'False'
    assert row['photo_range_m'] == ('12.5' if state == 'observed' else '')
    assert row['optical_x_m'] == row['ned_x_m'] == row['range_m'] == ''


@pytest.mark.parametrize('measurement_age', [None, 3., -.2])
def test_invalid_ethernet_measurement_stamp_is_not_recorded_as_valid(screen, tmp_path, measurement_age):
    import csv
    node, window = screen('ethernet')
    window.directory_input.setText(str(tmp_path))
    window.record_button.click()
    node.receive_coordinate_status('observation', String(data=json.dumps(dict(
        stamp=node.clocks()['sim_stamp'], measurement_stamp=(float('nan') if measurement_age is None
            else node.clocks()['sim_stamp'] - measurement_age), valid=True, ned=[1., 2., 3.]))))
    window.last_csv_write = 0
    window.refresh()
    assert node.recorder.active and not node.recorder.error
    directory = node.recorder.directory
    window.record_button.click()
    with (directory / 'selected_target.csv').open() as stream:
        row = list(csv.DictReader(stream))[-1]
    assert row['coordinate_valid'] == 'False' and row['ned_x_m'] == ''


def test_shared_flight_camera_recorder_declares_actual_balloon_topics(tmp_path):
    from balloon_locator.camera_display import camera_node
    from jol_perception.experiment_ui import ExperimentNode, TOPICS
    rclpy.init(args=[])
    node = camera_node(ExperimentNode)()
    try:
        assert node.start_recording(str(tmp_path))
        for kind in ('observation', 'lock'):
            node.receive_coordinate_status(kind, String(data=json.dumps(dict(stamp=node.clocks()['sim_stamp']))))
        directory = node.recorder.directory
        node.stop_recording()
        manifest = json.loads((directory / 'manifest.json').read_text())
        telemetry = [json.loads(line) for line in (directory / 'telemetry.jsonl').read_text().splitlines()]
        assert {row['topic'] for row in telemetry} == {'/balloon/status', '/balloon/bridge_status'}
        assert all(manifest['telemetry_topics'][key] == value for key, value in TOPICS.items())
        assert {row['topic'] for row in telemetry} <= set(manifest['telemetry_topics'].values())
        assert '/balloon/usb_status' not in manifest['telemetry_topics'].values()
        assert sum(sub.topic_name == '/balloon/status' for sub in node.subscriptions) == 1
    finally:
        node.recorder.close()
        node.destroy_node()
        rclpy.shutdown()


class FakeLaunchVideo:
    def __init__(self, fails=False):
        self.active = self.prepared = False
        self.directory = None
        self.error = ''
        self.fails = fails
        self.starts = self.closes = self.submitted = 0

    def start(self, directory, image, *, wait=True):
        assert not wait  # The Qt callback must keep ROS and FC status processing alive.
        self.starts += 1
        self.directory = directory
        self.active = not self.fails
        self.error = 'synthetic encoder failure' if self.fails else ''
        return self.active

    def close(self):
        self.closes += 1
        self.active = False

    def submit(self, image):
        if self.active:
            self.submitted += 1

    def context(self):
        return dict(file='gimbal_video.mkv', error=self.error or None)


def mock_recorded_launch(screen, tmp_path, monkeypatch, *, manual=False, fail_video=False):
    from balloon_locator import hardware_ui
    node, window = screen()
    node.receive_image(frame(node))
    usb_workflow(node, video='live')
    window.directory_input.setText(str(tmp_path))
    video = FakeLaunchVideo(fail_video)
    monkeypatch.setattr(hardware_ui, 'StationVideoRecorder', lambda: video)
    if manual:
        assert node.start_recording(str(tmp_path))
    else:
        node.video_recorder = video
    requested = []
    execution = SimpleNamespace(running=False, status=None, received_at=None, detail='모의 준비',
        start_sent=False, stop_requested=False, exit_confirmed=False,
        config_matches=lambda: True, request_start=lambda: requested.append('start') or True,
        stop=lambda reason: None)
    window.execution = execution
    window._execution_binding = dict(target_ned=[1., 2., -3.], field_profile_revision='mock')
    monkeypatch.setattr(window, '_execution_ready', lambda: True)
    monkeypatch.setattr(window, '_execution_observation', lambda:
        (dict(ned=[1., 2., -3.], measurement_stamp=node.clocks()['sim_stamp']), time.monotonic()))
    monkeypatch.setattr(window, '_refresh_connection_checks', lambda: None)
    monkeypatch.setattr(window, 'refresh', window.refresh_recording)
    return node, window, video, execution, requested


@pytest.mark.parametrize('manual', [False, True])
def test_launch_records_before_start_reuses_session_and_stops_on_record_button(screen, tmp_path, monkeypatch, manual):
    node, window, video, execution, requested = mock_recorded_launch(screen, tmp_path, monkeypatch, manual=manual)
    previous = node.recorder.directory
    window.command('static_launch')
    directory = node.recorder.directory
    assert node.recorder.active and video.starts == 1 and not requested
    if manual:
        assert directory == previous
    window.command('static_launch')
    assert video.starts == 1
    video.prepared = True
    window._finish_recorded_launch()
    assert requested == ['start'] and window._launch_recording_pending is None
    node.receive_image(frame(node))
    assert video.submitted == 1
    window.record_button.click()
    assert not video.active and not node.recorder.active
    events = [json.loads(line) for line in (directory / 'events.jsonl').read_text().splitlines()]
    assert any(row['phase'] == 'recording_prepare' and row['binding']['target_ned'] == [1., 2., -3.] for row in events)
    assert any(row['phase'] == 'request_result' and row['success'] is True for row in events)


@pytest.mark.parametrize('manual', [False, True])
@pytest.mark.parametrize('failure', ['video', 'freshness', 'binding', 'request', 'cancel'])
def test_failed_launch_never_starts_or_discards_existing_manual_session(screen, tmp_path, monkeypatch, manual, failure):
    node, window, video, execution, requested = mock_recorded_launch(
        screen, tmp_path, monkeypatch, manual=manual, fail_video=failure == 'video')
    window.command('static_launch')
    if failure == 'freshness':
        monkeypatch.setattr(window, '_execution_ready', lambda: False)
    elif failure == 'binding':
        window._execution_binding = dict(target_ned=[9., 9., -9.])
    elif failure == 'request':
        execution.request_start = lambda: False
    elif failure == 'cancel':
        window._cancel_recorded_launch('모의 사용자 중지')
    video.prepared = True
    window._finish_recorded_launch()
    assert not requested and window._launch_recording_pending is None
    assert node.recorder.active is manual
    assert not video.active and '출발 보류' in execution.detail


def test_rf_gps_record_matches_display_source_across_outage(screen, tmp_path):
    from test_station_live_status import M, packed, heartbeat, gps, live
    node, window = screen()
    window.directory_input.setText(str(tmp_path))
    window.record_button.click()
    directory = node.recorder.directory
    assert node.recorder.active
    receiver = live.TelemetryReceiver(dict(system_id=1, component_id=1), 123)
    receiver.feed(packed(M.MAVLink_ping_message(123, 0, 250, 196), system=251, component=196), 10.)
    expected = []
    for now, messages, label in [
        (10., (), '미수신'),
        (11., (gps(1000000),), '위성 12'),
        (12., (gps(0, fix=0, satellites=255, eph=65535),), 'NO_GPS'),
        (13., (gps(2000000),), '위성 12'),
        (15.1, (), '갱신 중단'),
    ]:
        receiver.feed(packed(heartbeat(), *messages), now)
        packet = receiver.status.snapshot(now, None)
        packet.update(transport='telemetry', ssh_state='disabled', remote_bridge_state='ready',
                      radio_rx_bytes=receiver.rx_bytes, radio_session_confirmed=receiver.session_confirmed)
        expected.append(packet['gps'])
        window.monitor.feed((json.dumps(packet, allow_nan=False)+'\n').encode())
        window.station_status.update_status(window.monitor.packet, window.monitor.received_at)
        window._refresh_status_strip()
        assert label in window.strip_values['gps'].text()
        window._record_station_status()
        window._record_station_status()
    window.record_button.click()
    rows = [json.loads(line) for line in (directory / 'telemetry.jsonl').read_text().splitlines()]
    saved = [row['data']['gps'] for row in rows if row['topic'] == 'local/fc_status' and row['data']]
    assert saved == expected
    assert [g and g['reason'] for g in saved] == [None, 'ok', 'no_gps', 'ok', 'stale']
    assert saved[1]['hdop'] == 1.25 and saved[2]['hdop'] is None


def test_recorded_fc_and_execution_packets_are_source_distinct_and_not_repeated(screen, tmp_path, monkeypatch):
    node, window, video, execution, _ = mock_recorded_launch(screen, tmp_path, monkeypatch)
    window.command('static_launch')
    directory = node.recorder.directory
    packet = dict(event='fc_status', transport='ssh', ssh_state='fail', fc_port_state='fail',
                  rx_bytes=0, tx_bytes=0, connected=False)
    window.monitor.accept(packet)
    displayed_packet = window.monitor.packet
    reader_session = displayed_packet['_display_reader_session']
    execution.status = dict(phase='prepared', position_valid=False)
    execution.received_at = time.monotonic()
    window._record_station_status()
    rows = node.recorder.rows
    for _ in range(5):
        window._record_station_status()
    assert node.recorder.rows == rows
    assert window.monitor.packet is displayed_packet
    assert displayed_packet['_display_reader_session'] == reader_session
    assert '_display_reader_session' not in packet
    window._cancel_recorded_launch('모의 종료')
    records = [json.loads(line) for line in (directory / 'telemetry.jsonl').read_text().splitlines()]
    assert any(row['topic'] == 'local/fc_status' and row['data'] == packet for row in records)
    assert any(row['topic'] == 'local/execution_status' and row['data'] == execution.status for row in records)


def test_video_is_closed_after_log_failure(screen, tmp_path, monkeypatch):
    node, window, video, _, _ = mock_recorded_launch(screen, tmp_path, monkeypatch)
    window.command('static_launch')
    node.recorder.fail(OSError('synthetic full disk'))
    window.refresh_recording()
    assert not video.active
    window._finish_recorded_launch()
    assert window._launch_recording_pending is None


def test_window_close_requests_execution_stop_before_encoder_flush(screen, tmp_path, monkeypatch):
    node, window, video, execution, requested = mock_recorded_launch(screen, tmp_path, monkeypatch)
    window.command('static_launch')
    order = []
    execution.running = True
    def stop():
        order.append('stop')
        execution.running = False
    execution.stop = stop
    monkeypatch.setattr(window, '_radio_checks', lambda: [execution])
    video.close = lambda: order.append('video_flush')
    window.close()
    assert order[0] == 'stop' and 'video_flush' in order and not requested


def test_node_destroy_finalizes_video_even_after_session_failure(tmp_path):
    rclpy.init(args=[])
    node = StationNode('usb')
    try:
        assert node.start_recording(str(tmp_path))
        video = FakeLaunchVideo()
        video.active = True
        node.video_recorder = video
        node.recorder.fail(OSError('synthetic log failure'))
    finally:
        node.destroy_node()
        rclpy.shutdown()
    assert not video.active and video.closes > 0


def test_map_projection_round_trips_and_reads_camera_reference(tmp_path):
    from balloon_locator.hardware_ui import lonlat_to_world_px, map_reference_from_config, world_px_to_lonlat
    x, y = lonlat_to_world_px(37.5665, 126.978, 17)
    assert world_px_to_lonlat(x, y, 17) == pytest.approx((37.5665, 126.978), abs=1e-9)
    config = tmp_path/'locator.yaml'
    config.write_text('mavlink_bridge_node:\n  ros__parameters:\n    cam_lat_deg: 37.5\n    cam_lon_deg: 127.0\n'
                      '    declination_deg: -8.5\n')
    assert map_reference_from_config(config) == dict(lat=37.5, lon=127., declination_deg=-8.5)
    config.write_text('mavlink_bridge_node:\n  ros__parameters:\n    cam_lat_deg: .nan\n    cam_lon_deg: 127.0\n')
    assert map_reference_from_config(config) is None  # unsurveyed camera: no estimate track
    assert map_reference_from_config(tmp_path/'missing.yaml') is None


def test_map_disk_cache_obeys_the_same_memory_limit_as_downloads(tmp_path, monkeypatch):
    from balloon_locator import hardware_ui as ui
    _ = _qt_application()  # Keep the application alive for the standalone widget.
    monkeypatch.setattr(ui, 'tile_url', lambda *args: None)
    plot = ui.SatelliteMap()
    image = tmp_path / 'tile.ppm'
    image.write_bytes(b'P6\n1 1\n255\n\xff\x00\x00')
    monkeypatch.setattr(plot, '_tile_path', lambda *args: image)
    for i in range(801):
        assert plot._tile(12, i, 0) is not None
    assert len(plot._tiles) == 401
    assert (12, 0, 0) not in plot._tiles
    assert plot._tile(12, 800, 0) is plot._tiles[12, 800, 0]
    plot.close()


@pytest.mark.parametrize('mode', ['monitor', 'shared_fc', 'execution', 'no_return'])
def test_map_reuses_panel_status_only_for_same_fc_mode(monkeypatch, mode):
    from balloon_locator import station_status_ui as ui
    from test_station_status_ui import home_packet
    _ = _qt_application()
    panel = ui.StationStatusPanel()
    packet = home_packet()
    packet.update(transport='telemetry', radio_rx_bytes=512, radio_session_confirmed=True)
    packet['global_position'].update(latitude_deg=37.5, longitude_deg=127.)
    now = time.monotonic()
    monitor = SimpleNamespace(advance=lambda blocked: None, packet=packet, received_at=now, detail='')
    execution = None
    if mode in ('shared_fc', 'execution'):
        status = {'fc_status': packet} if mode == 'shared_fc' else packet
        execution = SimpleNamespace(running=True, status=status, received_at=now, detail='')
    if mode == 'no_return':
        monkeypatch.setattr(panel, 'update_status', lambda *args, **kwargs: None)
    calls, vehicles = [], []
    interpret = ui.status_values

    def count(*args, **kwargs):
        calls.append(kwargs.get('execution', False))
        return interpret(*args, **kwargs)

    monkeypatch.setattr(ui, 'status_values', count)
    window = SimpleNamespace(station_status=panel, execution=execution, monitor=monitor,
        preflight=SimpleNamespace(results={}), _close_pending=False, _radio_checks=lambda: (),
        _monitor_execution_active=execution is not None, _refresh_status_strip=lambda: None,
        _refresh_rtl=lambda: None, node=None, _station_status_at=0.,
        field_map=SimpleNamespace(set_vehicle=lambda drone, home: vehicles.append(drone)))
    window._refresh_map = lambda *args, **kwargs: StationDashboard._refresh_map(window, *args, **kwargs)
    monkeypatch.setattr(time, 'monotonic', lambda: now)
    n = 100 if mode == 'monitor' else 1
    for _ in range(n):
        now += .5
        monitor.received_at = now
        StationDashboard._refresh_station_status(window)
    assert vehicles == [dict(lat=37.5, lon=127., heading_deg=3.)] * n
    assert calls == ([True, False] if mode == 'execution' else [False] * n)
    panel.close()


def test_map_shows_fc_position_and_camera_relative_estimate_track(screen):
    from test_station_status_ui import home_packet
    node, window = screen()
    assert window.path_tabs.currentWidget() is window.field_map
    window.configure_map(dict(lat=37.5, lon=127., declination_deg=0.))
    window.monitor.packet = home_packet()
    window.monitor.packet['global_position'].update(latitude_deg=37.5001, longitude_deg=127.0002)
    window.monitor.packet['home'].update(latitude_deg=37.5, longitude_deg=127.0001)
    window.monitor.packet['attitude']['yaw_deg'] = 30.
    window.monitor.received_at = time.monotonic()
    estimates = iter([[10., 0., -5.], [10., 0., -5.]] + [[10., 20., -5.]]*2)
    observation = lambda: dict(valid=True, frame_id='local_ned', ned=next(estimates), measurement_stamp=1.,
                               station_offset_ned=[0., 0., 0.])
    node.coordinate_status = lambda: (observation(), None)
    for _ in range(3):
        window._refresh_map(window.monitor.packet, window.monitor.received_at)
    plot = window.field_map
    assert plot.drone == dict(lat=37.5001, lon=127.0002, heading_deg=30.) and plot.home['lon'] == 127.0001
    assert len(plot.track) == 2  # repeated estimate is not appended twice
    assert plot.track[0][0] > 37.5 and plot.track[0][1] == pytest.approx(127.)  # 10 m north of the camera
    assert plot.track[1][1] > 127.  # then 20 m east
    window.monitor.received_at = time.monotonic() - 10.
    window._refresh_map(window.monitor.packet, window.monitor.received_at)
    assert plot.drone is None and plot.home is None  # stale FC telemetry is not drawn


def test_side_panel_buttons_open_one_page_at_a_time(screen):
    _, window = screen()
    assert not window.side_panel.isVisible() and window.status_strip.isVisible()
    window.fc_button.click()
    assert window.side_panel.isVisible() and window.station_status.isVisible() and not window.field_details.isVisible()
    window.details_button.click()
    assert not window.fc_button.isChecked() and window.field_details.isVisible() and not window.station_status.isVisible()
    window.details_button.click()
    assert not window.side_panel.isVisible()
    window.station_status.values['mode'].setText('POSCTL')
    window._refresh_status_strip()
    assert window.strip_values['mode'].text() == 'POSCTL'


def test_status_strip_preserves_held_observation_age_and_provenance(screen, monkeypatch):
    _, window = screen()
    source = window.station_status.values['battery']
    source.setText('FC 보고 · 16.2 V')
    source.setProperty('observationHeld', True)
    source.setToolTip('FC 보고 · 16.2 V · 이전 30.0초 전')
    window._refresh_status_strip()
    shown = window.strip_values['battery']
    assert shown.text() == source.text()
    assert shown.property('observationHeld') is True
    assert shown.toolTip() == source.toolTip()
    with monkeypatch.context() as check:
        check.setattr(shown, 'setToolTip', lambda _: pytest.fail('unchanged tooltip'))
        window._refresh_status_strip()
    source.setProperty('observationHeld', False)
    source.setToolTip('FC 보고 · 16.3 V · 0.1초 전')
    window._refresh_status_strip()
    assert shown.property('observationHeld') is False
    assert shown.toolTip() == source.toolTip()


@pytest.mark.parametrize('change,elapsed,drone,heading,home', [
    ({}, .2, True, 30., True),
    ({}, 3., False, None, True),
    ({'connected': False}, .2, False, None, True),
    ({'global_position': {'age_sec': 2.}}, .2, False, None, True),
    ({'global_position': {'age_sec': None}}, .2, False, None, True),
    ({'global_position': {'valid': False}}, .2, False, None, True),
    ({'attitude': {'age_sec': 1.}}, .2, True, None, True),
    ({'attitude': {'yaw_deg': None}}, .2, True, None, True),
    ({'home': {'valid': False}}, .2, True, 30., False),
])
def test_map_uses_current_raw_fc_position_and_independent_heading_age(
        screen, monkeypatch, change, elapsed, drone, heading, home):
    from test_station_status_ui import home_packet
    from balloon_locator import hardware_ui as ui
    _, window = screen()
    p = home_packet()
    p['global_position'].update(latitude_deg=37.5001, longitude_deg=127.0002)
    p['attitude']['yaw_deg'] = 30.
    for key, value in change.items():
        if isinstance(value, dict):
            p[key].update(value)
        else:
            p[key] = value
    now = time.monotonic()
    window.monitor.packet = p
    window.monitor.received_at = now-elapsed
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now)
    window._station_status_at = 0.
    window._refresh_station_status()
    assert (window.field_map.drone is not None) is drone
    if drone:
        assert window.field_map.drone == dict(lat=37.5001, lon=127.0002, heading_deg=heading)
    assert (window.field_map.home is not None) is home
