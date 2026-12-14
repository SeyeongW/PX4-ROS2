"""Camera-only scene authoring; sampled truth is for placement/evaluation only.

The virtual continuous-yaw/+-90 degree pitch rig is deliberately wider than
the real A8 mini mechanism. Nominal A8 image optics are not hardware calibration.
"""
import math
from pathlib import Path
import random
from runpy import run_path
import secrets
from string import Template
import xml.etree.ElementTree as ET

from .gazebo_scene import GIMBAL_ORIGIN_WORLD, GROUND_CAMERA_PROFILES, OPTICAL_MOUNT_XYZ_M


BALLOON_DIAMETER_M = .30
PITCH_LIMITS_RAD = (-math.pi / 2, math.pi / 2)


def sample_target(*, seed=None, radius_m=50., height_min_m=5., height_max_m=20.):
    """Uniform area inside a horizontal disk; independent uniform height.

    Returning the chosen seed makes the default system-random placement
    reproducible. This function supplies no input to a sensor-based estimator.
    """
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError('seed must be an unsigned 32-bit integer or None')
    try:
        valid = (all(math.isfinite(v) and not isinstance(v, bool)
                     for v in (radius_m, height_min_m, height_max_m))
                 and 1. < radius_m <= 500.
                 and BALLOON_DIAMETER_M / 2 < height_min_m <= height_max_m <= 200.)
    except TypeError:
        valid = False
    if not valid:
        raise ValueError('invalid sensor-only balloon geometry')
    if seed is None:
        seed = secrets.randbits(32)
    rng = random.Random(seed)
    radius = float(radius_m) * math.sqrt(rng.random())
    azimuth = rng.uniform(-math.pi, math.pi)
    height = rng.uniform(float(height_min_m), float(height_max_m))
    x, y, z = GIMBAL_ORIGIN_WORLD
    return dict(
        seed=seed, distribution='uniform_area_disk',
        target_world=[x + radius * math.cos(azimuth), y + radius * math.sin(azimuth), height],
        gimbal_origin_world=list(GIMBAL_ORIGIN_WORLD),
        horizontal_radius_m=radius, maximum_radius_m=float(radius_m),
        azimuth_deg=math.degrees(azimuth), height_m=height,
        height_bounds_m=[float(height_min_m), float(height_max_m)],
        elevation_deg=math.degrees(math.atan2(height - z, radius)),
        diameter_m=BALLOON_DIAMETER_M,
        truth_use='world_placement_and_separate_evaluation_only')


def validate_sway(amplitude_m, period_sec):
    try:
        valid = (all(math.isfinite(v) and not isinstance(v, bool)
                     for v in (amplitude_m, period_sec))
                 and 0. <= amplitude_m <= 2. and .5 <= period_sec <= 60.)
    except TypeError:
        valid = False
    if not valid:
        raise ValueError('sway amplitude must be 0..2m and period .5..60s')


def make_sensor_world(share, *, seed=None, radius_m=50., height_min_m=5.,
                      height_max_m=20., camera_profile='a8_mini_720p',
                      sway_amplitude_m=0., sway_period_sec=3.):
    """Return (SDF XML, placement metadata), with no aircraft or flight plugin.

    The reused scenario plugin's ``static_flight`` branch only observes the
    authored sphere and publishes /jol/ground_truth for a separate evaluator.
    Its optional sway moves only the sphere, never a flight controller.
    """
    if camera_profile not in GROUND_CAMERA_PROFILES:
        raise ValueError('unknown_ground_camera_profile')
    validate_sway(sway_amplitude_m, sway_period_sec)
    truth = sample_target(seed=seed, radius_m=radius_m, height_min_m=height_min_m,
                          height_max_m=height_max_m)
    share = Path(share)
    helpers = run_path(str(share / 'launch/sim.launch.py'))
    target = ET.fromstring(helpers['static_target_model'](truth['azimuth_deg'], balloon=True))
    target.find('pose').text = ' '.join(map(str, truth['target_world'])) + ' 0 0 0'
    visual = target.find('link/visual')
    visual.set('name', 'red_balloon')
    for field, value in (('ambient', '1 0 0 1'), ('diffuse', '1 0 0 1'),
                         ('emissive', '.1 0 0 1')):
        visual.find('material/' + field).text = value
    for radius in target.findall('.//sphere/radius'):
        radius.text = str(BALLOON_DIAMETER_M / 2)
    parameters = dict(
        CAMERA='', CAMERA_MOUNT='gimbal', LIDAR='', LIDAR_MOUNT_MODE='payload', ARM='',
        TURRET_MOTION='false', TURRET_SURVEY='false', TURRET_YAW_AMPLITUDE=0,
        TURRET_PITCH_AMPLITUDE=0, TURRET_PERIOD=8, TURRET_SURVEY_ELEVATION=0,
        OCCLUDER='', DRONES=ET.tostring(target, encoding='unicode'), OBSERVER='',
        SCENARIO='static_flight', TRAJECTORY='nonlinear', RADIUS=radius_m, SPEED=0,
        ALTITUDE=truth['height_m'], EMPTY_SECONDS=0, WAIT_BACKGROUND='false',
        SCENARIO_START_SECONDS=0)
    tree = ET.fromstring(Template((share / 'worlds/monitor.world.in').read_text()).substitute(parameters))
    world = tree.find('world')
    world.set('name', 'balloon_sensor_only')
    angle = math.radians(truth['azimuth_deg'])
    sway_axis = [-math.sin(angle), math.cos(angle), 0.]
    scenario_plugin = world.find("plugin[@name='jol_scenario']")
    for tag, value in (('sway_amplitude', sway_amplitude_m), ('sway_period', sway_period_sec),
                       ('sway_seed', truth['seed']), ('sway_axis_x', sway_axis[0]),
                       ('sway_axis_y', sway_axis[1])):
        ET.SubElement(scenario_plugin, tag).text = str(value)
    # Keep this coordinate check free of accidental occlusion by old scenery.
    for name in ('fixed_turret', 'background_crate', 'background_column'):
        model = world.find(f"model[@name='{name}']")
        if model is not None:
            world.remove(model)
    rig = ET.fromstring(helpers['static_sensor_rig'](share, truth['seed'], camera_only=True))
    optics = GROUND_CAMERA_PROFILES[camera_profile]
    sensor = rig.find("link[@name='gimbal_pitch']/sensor[@name='d435_rgb']")
    sensor.find('camera/horizontal_fov').text = str(math.radians(optics['hfov_deg']))
    sensor.find('update_rate').text = str(optics['rate_hz'])
    height_offset = max(abs(height_min_m - GIMBAL_ORIGIN_WORLD[2]),
                        abs(height_max_m - GIMBAL_ORIGIN_WORLD[2]))
    sensor.find('camera/clip/far').text = str(
        max(500., math.hypot(radius_m, height_offset) + BALLOON_DIAMETER_M))
    for axis, dimension in (('cx', 'width'), ('cy', 'height')):
        sensor.find('camera/image/' + dimension).text = str(optics[dimension])
        sensor.find('plugin/' + axis).text = str((optics[dimension] - 1) / 2)
    pitch_limit = rig.find("joint[@name='gimbal_pitch_joint']/axis/limit")
    plugin = rig.find("plugin[@name='jol_gimbal']")
    for tag, key, value in (('lower', 'pitch_min', PITCH_LIMITS_RAD[0]),
                            ('upper', 'pitch_max', PITCH_LIMITS_RAD[1])):
        pitch_limit.find(tag).text = str(value)
        ET.SubElement(plugin, key).text = str(value)
    # The helper's yaw limit +/-1e16 represents continuous virtual revolutions.
    # Do not substitute A8's physical +/-160 degree yaw stops into this scene.
    world.append(rig)
    truth.update(
        sway=dict(amplitude_m=float(sway_amplitude_m), period_sec=float(sway_period_sec),
                  seed=truth['seed'], axis_world=sway_axis, center_world=list(truth['target_world']),
                  profile='seeded_quintic_waypoints', time_basis='simulation_seconds'),
        camera_profile=camera_profile,
        image_size=[optics['width'], optics['height']], hfov_deg=optics['hfov_deg'],
        optical_mount_xyz_m=list(OPTICAL_MOUNT_XYZ_M),
        optical_frame='jol/camera_optical',
        yaw_policy='virtual_continuous_360_not_A8_hardware',
        pitch_limits_deg=[-90., 90.],
        ground_truth_topic='/jol/ground_truth',
        scene_kind='sensor_only_no_aircraft_no_flight_controller')
    return ET.tostring(tree, encoding='unicode'), truth


def make_camera_world(share, *, image_topic, empty=False, stadium_dir=None, diameter_m=BALLOON_DIAMETER_M):
    """수평 고정 카메라의 영상 시험 장면만 만든다. 배치 정보는 반환하지 않는다."""
    if not isinstance(image_topic, str) or not image_topic.startswith('/') or image_topic == '/':
        raise ValueError('영상 토픽은 절대 경로여야 합니다.')
    xml, _ = make_sensor_world(share, seed=0, camera_profile='a8_mini_1080p')
    tree = ET.fromstring(xml)
    world = tree.find('world')
    world.remove(world.find("plugin[@name='jol_scenario']"))
    rig = world.find("model[@name='fixed_turret']")
    sensor = rig.find("link[@name='gimbal_pitch']/sensor[@name='d435_rgb']")
    world.remove(rig)

    if stadium_dir is None:
        x, y, z = (a+b for a, b in zip(GIMBAL_ORIGIN_WORLD, OPTICAL_MOUNT_XYZ_M))
        yaw = 0
    else:
        stadium_dir = Path(stadium_dir)
        venue = ET.parse(stadium_dir/'stadium.world.in').find('world')
        stadium = venue.find("model[@name='cju_stadium']")
        link = stadium.find('link')
        desk = link.find("visual[@name='seated_station']")
        mark = link.find("visual[@name='ground_mark']")
        x, y, deck = map(float, desk.findtext('pose').split()[:3])
        mx, my = map(float, mark.findtext('pose').split()[:2])
        yaw = math.atan2(my-y, mx-x)
        z = deck + 1.03  # desk.obj의 상판 위 렌즈 중심까지 추정한 높이
        # 배치도용 카메라 모형과 눈금은 영상에서 제외한다.
        link.remove(desk)
        link.remove(mark)
        for uri in stadium.findall('.//mesh/uri'):
            uri.text = (stadium_dir/uri.text.removeprefix('file://')).resolve(strict=True).as_uri()
        for tag in ('scene', 'light', "model[@name='ground']"):
            world.remove(world.find(tag))
        world.extend([venue.find('scene'), venue.find('light'), stadium])

    camera = ET.SubElement(world, 'model', name='fixed_camera')
    ET.SubElement(camera, 'pose').text = f'{x} {y} {z} 0 0 {yaw}'
    ET.SubElement(camera, 'static').text = 'true'
    ET.SubElement(camera, 'link', name='lens').append(sensor)
    sensor.find('pose').text = '0 0 0 0 0 0'
    # gazebo_ros_camera는 상대 토픽 이름 앞에 camera_name을 붙인다.
    for rule in sensor.findall('plugin/ros/remapping'):
        name = rule.text.split(':=')[0]
        topic = image_topic if name == 'image_raw' else image_topic + '/camera_info'
        rule.text = f'camera/{name}:={topic}'

    balloon = world.find("model[@name='static_target']")
    if empty:
        world.remove(balloon)
    else:
        for radius in balloon.findall('.//sphere/radius'):
            radius.text = str(diameter_m / 2)
        angle = yaw + math.radians(random.SystemRandom().uniform(-28., 28.))
        height = 10.
        horizontal = math.sqrt(30.**2 - (height-z)**2)
        balloon.find('pose').text = (
            f'{x + horizontal*math.cos(angle)} {y + horizontal*math.sin(angle)} {height} 0 0 0')
    return ET.tostring(tree, encoding='unicode')
