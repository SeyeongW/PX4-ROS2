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


def test_lightweight_projection_does_not_call_planner_and_integer_preview_keeps_raw_geometry(monkeypatch):
    from balloon_locator.rough_path import estimate_rough_target, build_rough_path
    from jol_perception import static_flight_core
    original = static_flight_core.build_static_plan
    calls = []
    monkeypatch.setattr(static_flight_core, 'build_static_plan',
                        lambda *args, **kwargs: (calls.append(args), original(*args, **kwargs))[1])
    projected = estimate_rough_target((549.5, 149.5, 100., 100.), (1000, 500),
                                     .30, 90., 1., dict(yaw=0., pitch=0., roll=0.))
    assert not calls and projected['path'] is None
    result = build_rough_path(projected, integer_target=True)
    assert len(calls) == 1
    assert result['raw_target_world'] == pytest.approx([1.5, -.3, .15])
    assert result['target_world'] == [2, 0, 0]
    assert result['path']['samples'][-1]['position'] == pytest.approx([2, 0, 0])
    assert any(any(v != round(v) for v in p['position']) for p in result['path']['samples'][1:-1])
    assert projected['target_world'] == pytest.approx([1.5, -.3, .15])
    assert result['uncertainty'] == projected['uncertainty']
    assert not result['command_ready'] and result['command'] is None


def test_integer_preview_rounding_cannot_raise_target_to_pass_ascent_gate():
    from balloon_locator.rough_path import estimate_rough_target, build_rough_path
    projected = estimate_rough_target((449.5, 199.5, 100., 100.), (1000, 500),
                                     .30, 90., 1., dict(yaw=0., pitch=0., roll=0.),
                                     home_world=(3., 0., -.2))
    result = build_rough_path(projected, integer_target=True)
    assert not result['geometry_ready'] and result['path'] is None
    assert result['reason'] == 'target_too_low_for_preview_ascent'


def test_integer_preview_rounding_too_low_for_ascent_fails_without_planner():
    from balloon_locator.rough_path import estimate_rough_target, build_rough_path
    projected = estimate_rough_target((449.5, 199.5, 100., 100.), (1000, 500),
                                     .30, 90., 1., dict(yaw=0., pitch=-20., roll=0.))
    assert projected['target_world'][2] - projected['home_world'][2] > .4
    result = build_rough_path(projected, integer_target=True)
    assert result['target_world'][2] == result['home_world'][2]
    assert not result['geometry_ready'] and result['path'] is None
    assert result['reason'] == 'target_too_low_for_preview_ascent'


@pytest.mark.parametrize('zoom,width,dx,dy,focal,nominal_range', [
    (3., 133.512329, 10.302, 2.954, 2102.7973879186175, 5.05131),
    (5.5, 345.565613, 20.484, 7.817, 5442.602439920427, 3.57798),
])
def test_single_distance_focal_reference_fits_sample_not_lens_calibration(
        zoom, width, dx, dy, focal, nominal_range):
    from balloon_locator.rough_path import estimate_rough_target
    box = (959.5+dx-width/2., 539.5+dy-width/2., width, width)
    args = (box, (1920, 1080), .20, 81., zoom, dict(yaw=0., pitch=0., roll=0.))
    nominal = estimate_rough_target(*args)
    fitted = estimate_rough_target(*args, effective_focal_px=focal)
    assert nominal['range_m'] == pytest.approx(nominal_range, abs=.00001)
    assert fitted['range_m'] == pytest.approx(3.15, abs=.00001)
    assert fitted['assumptions']['effective_focal_px'] == focal
    assert fitted['assumptions']['zoom_reference_applied'] is True
    assert fitted['assumptions']['zoom_focal_relation'] == 'per_zoom_single_distance_reference'
    assert not fitted['calibration_valid'] and not fitted['flight_ready']
    assert fitted['command'] is None and not fitted['command_ready']
    # A fitted residual at the reference point is not independent uncertainty.
    assert fitted['uncertainty']['basis'] == nominal['uncertainty']['basis'] == 'assumed_not_measured'
    assert fitted['uncertainty']['focal_rel_sigma'] == nominal['uncertainty']['focal_rel_sigma'] == .1


def test_reference_uses_same_focal_for_off_axis_range_and_ray():
    from balloon_locator.rough_path import estimate_rough_target
    # Independent forward projection of a .2m fronto-parallel disk at FLU (4,-.8,.4).
    focal, depth, diameter = 1200., 4., .2
    u, v = 959.5+focal*.8/depth, 539.5-focal*.4/depth
    width = focal*diameter/depth
    result = estimate_rough_target((u-width/2., v-width/2., width, width),
        (1920, 1080), diameter, 81., 3., dict(yaw=0., pitch=0., roll=0.),
        effective_focal_px=focal)
    assert result['target_world'] == pytest.approx([4., -.8, .4])
    assert result['range_m'] == pytest.approx(math.sqrt(16.+.64+.16))


@pytest.mark.parametrize('focal', [True, '2100', 0., -1., float('nan'), float('inf')])
def test_invalid_reference_focal_cannot_silently_fall_back(focal):
    from balloon_locator.rough_path import estimate_rough_target
    result = estimate_rough_target((449.5, 199.5, 100., 100.), (1000, 500),
        .3, 90., 3., dict(yaw=0., pitch=0., roll=0.), effective_focal_px=focal)
    assert result['target_world'] is None and result['path'] is None
    assert result['command'] is None and not result['flight_ready']


def reference_payload(**updates):
    payload = dict(schema_version=1, image_size=[1920, 1080], device='/offline/video',
        reference_distance_m=3.15, reference_diameter_m=.20,
        focal_px_by_zoom={'3.0': 2102.7973879186175, '5.5': 5442.602439920427},
        basis='single_distance_reference')
    payload.update(updates)
    return payload


def test_reference_loader_binds_source_size_and_keeps_reference_diameter(tmp_path):
    from balloon_locator import rough_path
    path = tmp_path/'reference.json'
    path.write_text(json.dumps(reference_payload()))
    loaded = rough_path.load_rough_zoom_reference(path, device='/offline/video', image_size=(1920, 1080))
    assert loaded['reference_distance_m'] == 3.15 and loaded['reference_diameter_m'] == .20
    assert loaded['focal_px_by_zoom'] == {3.: 2102.7973879186175, 5.5: 5442.602439920427}
    assert loaded['basis'] == 'single_distance_reference'


@pytest.mark.parametrize('updates', [
    dict(schema_version=2), dict(schema_version=True), dict(image_size=[1920., 1080.]),
    dict(image_size=[True, 1080]), dict(device='/other/video'),
    dict(reference_distance_m=0), dict(reference_distance_m=float('inf')),
    dict(reference_diameter_m=-.2), dict(reference_diameter_m=True),
    dict(basis='calibrated'), dict(focal_px_by_zoom={}),
    dict(focal_px_by_zoom={'3.0': -1}), dict(focal_px_by_zoom={'3.0': True}),
    dict(focal_px_by_zoom={'nan': 2100}), dict(focal_px_by_zoom={'6.1': 2100}),
    dict(focal_px_by_zoom={'3.0': 2100, '3': 2100}),
    dict(focal_px_by_zoom={'3.0': 2100, '3.01': 2100}),
])
def test_invalid_or_wrong_device_reference_is_rejected(tmp_path, updates):
    from balloon_locator import rough_path
    path = tmp_path/'reference.json'
    path.write_text(json.dumps(reference_payload(**updates)))
    with pytest.raises(ValueError):
        rough_path.load_rough_zoom_reference(path, device='/offline/video', image_size=(1920, 1080))


@pytest.mark.parametrize('contents', ['[]', '{}', 'not json'])
def test_incomplete_reference_is_rejected(tmp_path, contents):
    from balloon_locator import rough_path
    path = tmp_path/'reference.json'
    path.write_text(contents)
    with pytest.raises(ValueError):
        rough_path.load_rough_zoom_reference(path, device='/offline/video', image_size=(1920, 1080))


def test_reference_resolution_mismatch_is_not_rescaled(tmp_path):
    from balloon_locator import rough_path
    path = tmp_path/'reference.json'
    path.write_text(json.dumps(reference_payload()))
    with pytest.raises(ValueError):
        rough_path.load_rough_zoom_reference(path, device='/offline/video', image_size=(1280, 720))


@pytest.mark.parametrize('duplicate', ['schema_version', '3.0'])
def test_reference_rejects_duplicate_json_keys_before_last_value_wins(tmp_path, duplicate):
    from balloon_locator import rough_path
    contents = json.dumps(reference_payload())
    marker = ('"schema_version": 1' if duplicate == 'schema_version'
              else '"3.0": 2102.7973879186175')
    path = tmp_path/'reference.json'
    path.write_text(contents.replace(marker, marker+', '+marker))
    with pytest.raises(ValueError, match='duplicate_json_key'):
        rough_path.load_rough_zoom_reference(path, device='/offline/video', image_size=(1920, 1080))
