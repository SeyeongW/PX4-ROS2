"""Pure geometry/SDF checks: no simulator, camera, network or flight process."""
import math
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import pytest

from balloon_locator import sensor_sim_scene as scene


SHARE = Path(__file__).resolve().parents[2] / 'support/jol_sim'


def test_uniform_disk_sampling_uses_square_root_and_gimbal_origin():
    sample = scene.sample_target(seed=42)
    rng = random.Random(42)
    radius = 50. * math.sqrt(rng.random())
    azimuth = rng.uniform(-math.pi, math.pi)
    height = rng.uniform(5., 20.)
    assert sample == scene.sample_target(seed=42)
    assert sample['horizontal_radius_m'] == radius
    assert sample['target_world'] == pytest.approx([
        .25 + radius * math.cos(azimuth), -.145 + radius * math.sin(azimuth), height])
    assert sample['maximum_radius_m'] == 50.
    assert sample['distribution'] == 'uniform_area_disk'
    assert sample['diameter_m'] == .30


def test_system_random_seed_is_returned_for_exact_reproduction(monkeypatch):
    monkeypatch.setattr(scene.secrets, 'randbits', lambda bits: 91)
    assert scene.sample_target() == scene.sample_target(seed=91)


def test_disk_samples_cover_interior_and_valid_height_without_origin_shift():
    radii = []
    for seed in range(100):
        sample = scene.sample_target(seed=seed)
        x, y, height = sample['target_world']
        radius = math.hypot(x - .25, y + .145)
        assert radius == pytest.approx(sample['horizontal_radius_m'])
        assert 0 <= radius <= 50. and 5. <= height <= 20.
        assert -180. <= sample['azimuth_deg'] <= 180.
        assert 0. < sample['elevation_deg'] <= 90.
        radii.append(radius)
    assert min(radii) < 10. and max(radii) > 45.


@pytest.mark.parametrize('kwargs', [
    {'seed': -1}, {'seed': True}, {'seed': 2**32}, {'seed': 1.5},
    {'radius_m': 0.}, {'radius_m': float('nan')}, {'radius_m': 501.},
    {'height_min_m': 0.}, {'height_min_m': 21.}, {'height_max_m': float('inf')},
    {'height_min_m': '5'}, {'height_max_m': True},
])
def test_invalid_geometry_is_rejected_before_world_generation(kwargs):
    with pytest.raises(ValueError):
        scene.sample_target(**kwargs)


@pytest.mark.parametrize('profile', ['a8_mini_720p', 'a8_mini_1080p', 'telephoto_reference'])
def test_sensor_world_has_one_red_balloon_and_no_aircraft_or_flight_plugins(profile):
    xml, truth = scene.make_sensor_world(SHARE, seed=7, camera_profile=profile)
    world = ET.fromstring(xml).find('world')
    assert {model.get('name') for model in world.findall('model')} == {
        'ground', 'static_target', 'fixed_turret'}
    target = world.find("model[@name='static_target']")
    assert list(map(float, target.findtext('pose').split()))[:3] == truth['target_world']
    assert target.findtext('static') == 'true'
    assert [float(r.text) for r in target.findall('.//sphere/radius')] == [.15, .15]
    visual = target.find("link/visual[@name='red_balloon']")
    assert visual.findtext('material/ambient') == visual.findtext('material/diffuse') == '1 0 0 1'
    assert {plugin.get('filename') for plugin in world.iter('plugin')} == {
        'libjol_turret.so', 'libgazebo_ros_camera.so', 'libjol_scenario.so'}
    assert not world.findall('.//include')
    assert not world.findall(".//link[@name='lidar_head']")
    assert not world.findall(".//sensor[@type='ray']")
    evaluator = world.find("plugin[@name='jol_scenario']")
    assert evaluator.findtext('scenario') == 'static_flight'
    assert evaluator.findtext('speed') == '0'
    assert truth['truth_use'] == 'world_placement_and_separate_evaluation_only'


@pytest.mark.parametrize('profile', ['a8_mini_720p', 'a8_mini_1080p', 'telephoto_reference'])
def test_nominal_camera_info_and_true_optical_mount_are_preserved(profile):
    xml, truth = scene.make_sensor_world(SHARE, seed=7, camera_profile=profile)
    rig = ET.fromstring(xml).find("world/model[@name='fixed_turret']")
    optics = scene.GROUND_CAMERA_PROFILES[profile]
    sensor = rig.find("link[@name='gimbal_pitch']/sensor[@name='d435_rgb']")
    assert list(map(float, sensor.findtext('pose').split())) == [.084, 0., 0., 0., 0., 0.]
    assert list(map(float, rig.findtext("link[@name='gimbal_pitch']/pose").split()))[:3] == [.25, -.145, .760]
    assert float(sensor.findtext('camera/horizontal_fov')) == pytest.approx(math.radians(optics['hfov_deg']))
    assert float(sensor.findtext('update_rate')) == optics['rate_hz']
    assert sensor.findtext('plugin/frame_name') == truth['optical_frame'] == 'jol/camera_optical'
    assert {e.text for e in sensor.findall('plugin/ros/remapping')} == {
        'image_raw:=/jol/camera/image_raw', 'camera_info:=/jol/camera/camera_info'}
    for axis, dimension in (('cx', 'width'), ('cy', 'height')):
        assert int(sensor.findtext('camera/image/' + dimension)) == optics[dimension]
        assert float(sensor.findtext('plugin/' + axis)) == (optics[dimension] - 1) / 2
    assert rig.findtext("plugin[@name='jol_gimbal']/camera_pose") == '.084 0 0 0 0 0'


def test_virtual_full_yaw_and_pitch_bounds_match_plugin_and_cover_near_high_targets():
    xml, truth = scene.make_sensor_world(SHARE, seed=139, radius_m=2., height_min_m=20.)
    assert truth['elevation_deg'] > 80.
    assert truth['yaw_policy'] == 'virtual_continuous_360_not_A8_hardware'
    rig = ET.fromstring(xml).find("world/model[@name='fixed_turret']")
    plugin = rig.find("plugin[@name='jol_gimbal']")
    assert plugin.findtext('motion') == plugin.findtext('survey') == 'false'
    yaw = rig.find("joint[@name='gimbal_yaw_joint']/axis/limit")
    assert float(yaw.findtext('lower')) < -2 * math.pi
    assert float(yaw.findtext('upper')) > 2 * math.pi
    pitch = rig.find("joint[@name='gimbal_pitch_joint']/axis/limit")
    assert float(pitch.findtext('lower')) == float(plugin.findtext('pitch_min')) == -math.pi / 2
    assert float(pitch.findtext('upper')) == float(plugin.findtext('pitch_max')) == math.pi / 2


def test_bad_camera_profile_does_not_read_any_source_or_build_a_world():
    with pytest.raises(ValueError, match='unknown_ground_camera_profile'):
        scene.make_sensor_world('/does/not/exist', camera_profile='unknown')


def test_720p_default_retains_wide_angle_and_hardware_uncertainty_limits():
    from balloon_locator.sensor_sim import arguments
    args=arguments([])
    assert args.profile=='a8_mini_720p' and args.mirror_view
    optics=scene.GROUND_CAMERA_PROFILES[args.profile]
    assert (optics['width'],optics['height'],optics['hfov_deg'])==(1280,720,81.)
    assert optics['locator']==scene.GROUND_CAMERA_PROFILES['a8_mini_1080p']['locator']
    assert not arguments(['--no-mirror-view']).mirror_view


def test_allowed_far_high_target_is_not_clipped_when_camera_centers_it():
    xml, truth = scene.make_sensor_world(
        SHARE, seed=2, radius_m=500., height_min_m=200., height_max_m=200.)
    sensor = ET.fromstring(xml).find(
        "world/model[@name='fixed_turret']/link[@name='gimbal_pitch']/sensor")
    distance = math.dist(truth['target_world'], truth['gimbal_origin_world']) - .084
    assert distance > 500.  # Reproduces clipping by the old constant far plane.
    assert float(sensor.findtext('camera/clip/far')) > distance + truth['diameter_m'] / 2


def test_optional_sway_keeps_spawn_center_and_moves_only_along_camera_lateral_axis():
    original, static_truth = scene.make_sensor_world(SHARE, seed=42)
    xml, truth = scene.make_sensor_world(SHARE, seed=42, sway_amplitude_m=.5, sway_period_sec=3.)
    sway = truth['sway']
    assert static_truth['sway']['amplitude_m'] == 0.
    assert truth['target_world'] == static_truth['target_world'] == sway['center_world']
    axis = sway['axis_world']
    bearing = [p-o for p, o in zip(truth['target_world'], truth['gimbal_origin_world'])]
    assert sum(a*b for a, b in zip(axis, bearing)) == pytest.approx(0., abs=1e-12)
    assert sum(a*a for a in axis) == pytest.approx(1.) and axis[2] == 0.
    assert sway['seed'] == 42 and sway['amplitude_m'] == .5 and sway['period_sec'] == 3.
    assert sway['time_basis'] == 'simulation_seconds'
    world = ET.fromstring(xml).find('world')
    plugin = world.find("plugin[@name='jol_scenario']")
    assert float(plugin.findtext('sway_amplitude')) == .5
    assert float(plugin.findtext('sway_period')) == 3.
    assert int(plugin.findtext('sway_seed')) == 42
    assert [float(plugin.findtext('sway_axis_'+key)) for key in ('x','y')] == axis[:2]
    assert ET.tostring(world.find("model[@name='static_target']")) == ET.tostring(
        ET.fromstring(original).find("world/model[@name='static_target']"))


@pytest.mark.parametrize('kwargs', [
    {'sway_amplitude_m': -.1}, {'sway_amplitude_m': 2.1}, {'sway_amplitude_m': float('nan')},
    {'sway_amplitude_m': True}, {'sway_period_sec': .49}, {'sway_period_sec': 61.},
    {'sway_period_sec': float('inf')}, {'sway_period_sec': '3'},
])
def test_invalid_sway_fails_before_reading_world_sources(kwargs):
    with pytest.raises(ValueError, match='sway amplitude'):
        scene.make_sensor_world('/does/not/exist', **kwargs)
