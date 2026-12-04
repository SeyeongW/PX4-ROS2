"""Nominal camera geometry is a display preview, never a flight command."""
import json
import math

import numpy as np
import pytest

from balloon_locator.rough_path import estimate_rough_path


def estimate(**updates):
    values = dict(bbox=(449.5, 199.5, 100., 100.), image_size=(1000, 500),
                  diameter_m=.30, hfov_deg=90., zoom=1.,
                  attitude=dict(yaw=0., pitch=0., roll=0.))
    values.update(updates)
    return estimate_rough_path(**values)


def test_center_geometry_and_display_path_do_not_authorize_execution():
    result = estimate()
    assert result['state'] == 'rough_preview'
    assert result['basis'] == 'assumed_intrinsics_and_gimbal'
    assert result['frame'] == 'camera_base_z_up'
    assert result['geometry_ready'] is True
    assert result['target_world'] == pytest.approx([1.5, 0., 0.])
    assert result['home_world'] == [3., 0., -1.]
    assert result['range_m'] == pytest.approx(1.5)
    assert result['bbox_diameter_px'] == 100.
    assert result['command'] is None
    assert result['command_ready'] is result['flight_ready'] is result['calibration_valid'] is False
    path = result['path']
    assert path['display_only'] is True
    assert path['samples'][0]['position'] == [3., 0., -1.]
    assert path['samples'][-1]['position'] == pytest.approx(result['target_world'])
    assert path['takeoff_height_m'] == .5
    assert 'segments' not in path
    assert all(set(point) == {'position'} for point in path['samples'])
    json.dumps(result, allow_nan=False)


def test_right_and_up_pixels_map_to_negative_y_and_positive_z():
    result = estimate(bbox=(549.5, 149.5, 100., 100.))
    assert result['target_world'] == pytest.approx([1.5, -.30, .15])
    assert result['range_m'] == pytest.approx(math.sqrt(1.5**2 + .3**2 + .15**2))


@pytest.mark.parametrize('attitude,expected', [
    (dict(yaw=90., pitch=0., roll=0.), [0., -1.5, 0.]),
    (dict(yaw=-90., pitch=0., roll=0.), [0., 1.5, 0.]),
    (dict(yaw=0., pitch=30., roll=0.), [1.5*math.cos(math.pi/6), 0., .75]),
    (dict(yaw=0., pitch=0., roll=90.), [1.5, 0., 0.]),
])
def test_attitude_signs(attitude, expected):
    assert estimate(attitude=attitude)['target_world'] == pytest.approx(expected)


def test_siyi_rotation_order_applies_roll_after_pitch():
    result = estimate(attitude=dict(yaw=0., pitch=30., roll=90.))
    assert result['target_world'] == pytest.approx([1.5*math.cos(math.pi/6), -.75, 0.])


def test_zoom_and_box_growth_keep_equivalent_range():
    wide = estimate()
    zoomed = estimate(zoom=3., bbox=(349.5, 99.5, 300., 300.))
    assert zoomed['target_world'] == pytest.approx(wide['target_world'])
    assert zoomed['assumptions']['effective_hfov_deg'] < wide['assumptions']['effective_hfov_deg']


def test_below_home_target_is_not_lifted_to_make_a_path():
    result = estimate(attitude=dict(yaw=0., pitch=-60., roll=0.))
    assert result['geometry_ready'] is False
    assert result['path'] is None
    assert result['target_world'][2] == pytest.approx(-1.5*math.sin(math.pi/3))
    assert result['reason'] == 'target_too_low_for_preview_ascent'


def test_far_path_keeps_actual_endpoints_and_bounded_display_samples():
    result = estimate(bbox=(499.3, 249.3, .4, .4),
                      attitude=dict(yaw=25., pitch=20., roll=0.))
    assert result['geometry_ready']
    assert 2 <= len(result['path']['samples']) <= 128
    assert result['path']['samples'][0]['position'] == result['home_world']
    assert result['path']['samples'][-1]['position'] == pytest.approx(result['target_world'])


def test_assumed_common_uncertainty_is_separate_and_not_measured():
    result = estimate()
    uncertainty = result['uncertainty']
    assert uncertainty['basis'] == 'assumed_not_measured'
    common = np.asarray(uncertainty['common_covariance_m2'])
    noise = np.asarray(uncertainty['frame_covariance_m2'])
    total = np.asarray(uncertainty['covariance_m2'])
    assert np.allclose(total, common + noise)
    assert common[0, 0] >= 1.5**2*(.1**2 + .1**2)
    assert np.linalg.eigvalsh(total).min() > 0


def test_planner_failure_preserves_estimate_but_has_no_path(monkeypatch):
    from jol_perception import static_flight_core

    def reject(*args, **kwargs):
        raise ValueError('rejected')

    monkeypatch.setattr(static_flight_core, 'build_static_plan', reject)
    result = estimate()
    assert result['target_world'] == pytest.approx([1.5, 0., 0.])
    assert result['geometry_ready'] is False
    assert result['path'] is None
    assert result['reason'] == 'rough_preview_planner_rejected'


@pytest.mark.parametrize('updates', [
    dict(bbox=None), dict(bbox=(0, 20, 100, 100)),
    dict(bbox=(900, 20, 100, 100)), dict(bbox=(20, 0, 100, 100)),
    dict(bbox=(20, 400, 100, 100)), dict(bbox=(20, 20, -1, 100)),
    dict(bbox=(20, 20, float('nan'), 100)), dict(bbox=(20, 20, True, 100)),
    dict(diameter_m=True), dict(diameter_m=0), dict(hfov_deg=180),
    dict(hfov_deg=float('nan')), dict(image_size=(0, 500)),
    dict(zoom=True), dict(zoom=.99), dict(zoom=6.01), dict(zoom=float('inf')),
    dict(attitude=None), dict(attitude=dict(yaw=0., pitch=0.)),
    dict(attitude=dict(yaw=True, pitch=0., roll=0.)),
    dict(attitude=dict(yaw=0., pitch=91., roll=0.)),
    dict(attitude=dict(yaw=0., pitch=0., roll=float('nan'))),
    dict(home_world=(3., 0., float('inf'))), dict(home_world=(True, 0., -1.)),
    dict(bbox=(499.49, 249.49, .02, .02)),
])
def test_invalid_input_never_produces_a_command_or_nonfinite_json(updates):
    result = estimate(**updates)
    assert result['geometry_ready'] is False
    assert result['path'] is None
    assert result['command'] is None
    assert result['command_ready'] is result['flight_ready'] is False
    assert result['reason']
    json.dumps(result, allow_nan=False)
