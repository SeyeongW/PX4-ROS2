"""Camera layout coordinates are a view, never a change to the flight plan."""
from copy import deepcopy
import time

import pytest
from PyQt5 import QtWidgets

from balloon_locator.hardware_ui import PathOverview
from jol_perception.experiment_ui import FlightPath3D
from test_hardware_ui import screen, rough_path_packet, usb_workflow


def xyz(line):
    return tuple(list(axis) for axis in line.get_data_3d())


@pytest.mark.parametrize('view', [FlightPath3D, PathOverview])
def test_resized_3d_canvas_keeps_last_pixel_row_and_column(screen, view):
    plot = view()
    plot.show()
    for width, height in ((870, 435), (600, 500), (870, 435)):
        plot.canvas.setFixedSize(width, height)
        QtWidgets.QApplication.processEvents()
        figure = plot.canvas.figure
        assert tuple(map(int, figure.bbox.size)) == (
            int(width * plot.canvas.device_pixel_ratio), int(height * plot.canvas.device_pixel_ratio))
    plot.close()


def test_path_timing_and_state_change_without_rendering_the_same_plot(screen):
    plot = PathOverview()
    plot.resize(780, 540)
    plot.show()
    source = rough_path_packet()
    plan, target = source['path'], source['target_world']
    plan['planning_ms'] = 3.
    for i, row in enumerate(plan['samples']):
        row['time_s'] = float(i)
    plot.set_path(plan, target)
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()
    draws = []
    plot.canvas.mpl_connect('draw_event', lambda event: draws.append(1))
    plan['planning_ms'] = 110.
    plot.set_path(plan, target)
    assert '계산 110.0 ms' in plot.summary.text()
    plan['samples'][-1]['time_s'] = 9.
    plot.set_path(plan, target, '대기')
    QtWidgets.QApplication.processEvents()
    assert '예상 이동 9.0 s' in plot.summary.text()
    assert plot.summary.text().endswith('대기')
    assert plot.summary.text() in plot.summary.toolTip()
    assert not draws
    plot.close()


def test_hidden_path_defers_render_and_clears_on_reopen(screen):
    plot = PathOverview()
    plot.resize(780, 540)
    plot.show()
    source = rough_path_packet()
    plan, target = source['path'], source['target_world']
    plot.set_path(plan, target, camera_axes=True)
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()
    draws = []
    plot.canvas.mpl_connect('draw_event', lambda event: draws.append(xyz(plot.xyz_line)))
    for x in (6., 8.):
        plot.set_path(plan, target, camera_axes=True, observation=[x, 1., 3.])
        QtWidgets.QApplication.processEvents()
    assert len(draws) == 2
    assert xyz(plot.observation_markers[1]) == ([-1.], [8.], [3.])
    plot.hide()
    draws.clear()
    plan['samples'][1]['position'][0] = 4.
    plot.set_path(plan, target, camera_axes=True)
    QtWidgets.QApplication.processEvents()
    assert not draws
    assert xyz(plot.xyz_line)[1][1] == 4.
    plot.show()
    QtWidgets.QApplication.processEvents()
    assert draws and draws[-1][1][1] == 4.
    plot.hide()
    draws.clear()
    plot.set_path({}, state='입력 대기')
    QtWidgets.QApplication.processEvents()
    assert not draws and plot.summary.text() == '입력 대기'
    plot.show()
    QtWidgets.QApplication.processEvents()
    assert draws and draws[-1] == ([], [], [])
    plot.close()


def test_observation_outside_the_held_path_expands_and_restores_axes(screen):
    plot = PathOverview()
    source = rough_path_packet()
    plan, target = source['path'], source['target_world']
    plot.set_path(plan, target, camera_axes=True)
    initial = plot.xy.get_xlim(), plot.xy.get_ylim(), plot.xyz.get_w_lims()
    plot.set_path(plan, target, camera_axes=True, observation=[60., -50., 28.])
    assert plot.xy.get_xlim()[1] >= 50. and plot.xy.get_ylim()[1] >= 60.
    assert plot.xyz.get_xlim()[1] >= 50. and plot.xyz.get_ylim()[1] >= 60.
    assert plot.xyz.get_zlim()[1] >= 28.
    plot.set_path(plan, target, camera_axes=True)
    assert (plot.xy.get_xlim(), plot.xy.get_ylim(), plot.xyz.get_w_lims()) == initial
    assert xyz(plot.observation_markers[1]) == ([], [], [])
    plot.close()


def test_camera_view_places_drone_ahead_and_left_balloon_at_negative_x(screen):
    screen()
    plot = PathOverview()
    source = rough_path_packet()
    plan, target = source['path'], source['target_world']
    original = deepcopy(source)
    plot.set_path(plan, target)
    distances = list(plot.altitude_line.get_xdata())
    plot.set_path(plan, target, show_camera=True, camera_axes=True)
    assert xyz(plot.camera_markers[1]) == ([0.], [0.], [0.])
    assert xyz(plot.markers[0][1]) == ([0.], [3.], [-1.])
    assert xyz(plot.markers[1][1]) == ([-5.], [12.], [8.])
    assert list(plot.xy_line.get_xdata()) == [0., 0., -5.]
    assert list(plot.xy_line.get_ydata()) == [3., 3., 12.]
    assert list(plot.altitude_line.get_xdata()) == pytest.approx(distances)
    assert list(plot.altitude_line.get_ydata()) == [-1., 2., 8.]
    assert plot.planned == [row['position'] for row in plan['samples']]
    assert plot.target == target and source == original
    assert (plot.xyz.elev, plot.xyz.azim) == (24, -60)
    plot.set_path(plan, target)  # Same numbers, different frame: restore all labels/data.
    assert xyz(plot.markers[0][1]) == ([3.], [0.], [-1.])
    assert xyz(plot.markers[1][1]) == ([12.], [5.], [8.])
    assert plot.xy.get_xlabel() == 'X [m]'
    assert plot.xyz.get_ylabel() == 'Y [m]'
    plot.close()


@pytest.mark.parametrize('frame', ['camera_base_z_up', 'LOCAL_NED', 'world', None])
def test_dashboard_transforms_only_camera_frame_numbers_and_markers(screen, frame):
    node, window = screen()
    rough = rough_path_packet(frame=frame)
    usb_workflow(node, rough_preview=rough)
    window.refresh()
    if frame == 'camera_base_z_up':
        assert '경로 목표 XYZ -5, 12, 8' in window.world_summary.text()
        assert '수동 출발점 0, 3, -1' in window.world_summary.text()
        assert '앞 3 m' in window.world_summary.text() and '아래 1 m' in window.world_summary.text()
        assert xyz(window.field_path.markers[0][1]) == ([0.], [3.], [-1.])
    else:
        assert '경로 목표 XYZ 12, 5, 8' in window.world_summary.text()
        assert xyz(window.field_path.markers[0][1]) == ([3.], [0.], [-1.])
    assert rough['home_world'] == [3., 0., -1.]
    assert node.current_usb_status()['rough_preview']['target_world'] == [12., 5., 8.]


def test_live_observation_moves_without_moving_the_held_path_and_expires(screen):
    node, window = screen()
    rough = rough_path_packet(frozen=True)
    observation = dict(frame='camera_base_z_up', target_world=[13., 3., 8.], range_m=15.56,
                       stamp=1., age_sec=0., source_sequence=10, display_only=True)
    usb_workflow(node, rough_preview=rough, rough_observation=observation)
    window.refresh()
    path = deepcopy(window.field_path.planned)
    assert xyz(window.field_path.observation_markers[1]) == ([-3.], [13.], [8.])
    assert xyz(window.field_path.markers[1][1]) == ([-5.], [12.], [8.])
    assert '현재 관측 XYZ -3.00, 13.00, 8.00 m' in window.world_summary.text()
    assert '경로 목표 XYZ -5, 12, 8' in window.world_summary.text()
    usb_workflow(node, rough_preview=rough, rough_observation=dict(observation, target_world=[13., 2., 8.]))
    window.refresh()
    assert xyz(window.field_path.observation_markers[1]) == ([-2.], [13.], [8.])
    assert window.field_path.planned == path
    node.usb_received = time.monotonic_ns() - 600_000_000
    window.refresh()
    assert xyz(window.field_path.observation_markers[1]) == ([], [], [])
    assert '현재 관측 없음' in window.world_summary.text()
    assert window.field_path.planned == path


@pytest.mark.parametrize('change', [
    {'age_sec': .6}, {'age_sec': -1.}, {'age_sec': float('nan')},
    {'display_only': False}, {'frame': 'LOCAL_NED'}, {'target_world': [float('nan'), 0., 0.]},
])
def test_invalid_or_foreign_observation_cannot_be_a_current_camera_point(screen, change):
    node, window = screen()
    observation = dict(frame='camera_base_z_up', target_world=[13., 3., 8.], age_sec=0., display_only=True)
    observation.update(change)
    usb_workflow(node, rough_preview=rough_path_packet(), rough_observation=observation)
    window.refresh()
    assert xyz(window.field_path.observation_markers[1]) == ([], [], [])
