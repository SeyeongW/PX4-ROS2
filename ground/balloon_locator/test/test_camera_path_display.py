"""Camera layout coordinates are a view, never a change to the flight plan."""
from copy import deepcopy
import time

import pytest

from balloon_locator.hardware_ui import PathOverview
from test_hardware_ui import screen, rough_path_packet, usb_workflow


def xyz(line):
    return tuple(list(axis) for axis in line.get_data_3d())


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
