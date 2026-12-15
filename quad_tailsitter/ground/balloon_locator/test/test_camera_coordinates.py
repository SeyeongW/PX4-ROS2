"""Pure optical geometry checks; no camera, ROS runtime, GUI or device commands."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from balloon_locator.balloon_detector import Detection
from balloon_locator.camera_coordinates import estimate_camera_position


K=(1000.,1000.,960.,540.)
OBSERVATION=Detection(960.,540.,100.,.9,.8,(910.,490.,101.,101.))


def test_center_and_offset_optical_coordinates_use_right_down_forward_and_range():
    center=estimate_camera_position(OBSERVATION,K,.3,image_size=(1920,1080))
    depth=np.hypot(3.,.15)
    assert center.valid and center.range_m==pytest.approx(depth)
    assert center.optical_xyz_m==pytest.approx((0.,0.,depth))
    expected=np.array([.6,.3,3.])
    q=expected[2]**2-.15**2
    ellipse_center=expected[:2]*expected[2]/q
    minor=.15/np.sqrt(q)
    major=minor*np.sqrt(1.+np.dot(expected[:2],expected[:2])/q)
    observed=replace(OBSERVATION,cx=960.+1000.*ellipse_center[0],
        cy=540.+1000.*ellipse_center[1],diameter_px=1000.*(minor+major))
    right_below=estimate_camera_position(observed,K,.3)
    assert right_below.optical_xyz_m==pytest.approx(expected)
    assert np.linalg.norm(right_below.optical_xyz_m)==pytest.approx(right_below.range_m)


def test_coordinate_depth_uses_measured_contour_diameter_not_bounding_box():
    wide_box=replace(OBSERVATION,bbox=(700.,300.,500.,400.))
    result=estimate_camera_position(wide_box,K,.3)
    assert result.valid and result.range_m==pytest.approx(np.hypot(3.,.15))
    half_diameter=estimate_camera_position(replace(wide_box,diameter_px=50.),K,.3)
    assert half_diameter.range_m==pytest.approx(np.hypot(6.,.15))


@pytest.mark.parametrize('changes,reason',[
    ({'intrinsics':None},'calibration_missing'),
    ({'balloon_diameter_m':None},'balloon_diameter_missing'),
    ({'source':'tracked'},'tracking_only_no_measured_diameter'),
    ({'target_mode':'black-round'},'target_not_red_balloon'),
    ({'detection':None},'no_confirmed_detection'),
    ({'detection':SimpleNamespace(cx=960,cy=540,diameter_px=100)},'contour_detection_required'),
    ({'detection':replace(OBSERVATION,diameter_px=float('nan'))},'invalid_coordinate_geometry'),
    ({'balloon_diameter_m':0.},'invalid_coordinate_geometry'),
    ({'detection':replace(OBSERVATION,cx=20.),'image_size':(1920,1080)},'observation_outside_calibrated_image'),
])
def test_unmeasured_tracked_missing_or_invalid_inputs_produce_no_coordinates(changes,reason):
    args=dict(detection=OBSERVATION,intrinsics=K,balloon_diameter_m=.3)
    args.update(changes)
    result=estimate_camera_position(**args)
    assert not result.valid and result.reason==reason
    assert result.optical_xyz_m is None and result.range_m is None


def test_extreme_finite_intrinsics_fail_closed_and_large_finite_range_does_not_overflow():
    bad=estimate_camera_position(OBSERVATION,(1e308,1e308,960.,540.),.3)
    assert not bad.valid and bad.reason=='invalid_coordinate_geometry'
    large=estimate_camera_position(OBSERVATION,K,1e306)
    assert large.valid and np.isfinite(large.range_m)
    assert large.range_m==pytest.approx(np.hypot(1e307,5e305))
