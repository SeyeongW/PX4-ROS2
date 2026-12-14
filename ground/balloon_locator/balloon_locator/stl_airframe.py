"""Local STL airframe on the official PX4 force/torque simulation.

Geometry is user-supplied; mass, inertia, motor reaction torque and rotor mounting
remain profile assumptions. Native VTOL explicitly opts into unmeasured lift/drag;
neither mode uses a set-pose actuator.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
from runpy import run_path
import struct
from sys import float_info
import xml.etree.ElementTree as ET

import numpy as np

ASSET_NAMES = (
    'A_lower_body_x1', 'B_upper_tube_x1', 'C_nose_cone_x1',
    'D_electronics_module_x1', 'G_camera_bracket_x1',
    'H_pod_cap_1', 'H_pod_cap_2', 'H_pod_cap_3', 'H_pod_cap_4',
    'I_battery_hatch_x1',
)
# Slight reflectance keeps black surfaces legible in the existing Gazebo lighting.
EXTERIOR_BLACK = '.16 .16 .16 1'
WING_NAME = 'tailsitter_wing_pitch'
FIN_NAME = 'tailsitter_fin_yaw'


def _finite_number(value):
    return type(value) in (int, float) and abs(value) <= float_info.max


def _array(value, shape, name):
    # Validate the JSON types before NumPy can promote booleans or numeric strings.
    array = np.asarray(value, dtype=object)
    if array.shape != shape or not all(map(_finite_number, array.flat)):
        raise ValueError('finite_shape_required: ' + name)
    return array.astype(float)


def _positive(value, name):
    if not _finite_number(value) or value <= 0:
        raise ValueError('positive_finite_required: ' + name)
    return float(value)


def load_profile(path):
    """Read a complete local profile; never fill missing physical inputs with Iris values."""
    return _validated_profile(Path(path).read_bytes())


def _validated_profile(data):
    config = json.loads(data)
    if not isinstance(config, dict):
        raise ValueError('physics_JSON_object_required')
    if type(config.get('schema_version')) is not int or config['schema_version'] != 1:
        raise ValueError('unsupported_stl_airframe_schema')
    if config.get('aircraft') != 'stl_pacer_quad':
        raise ValueError('stl_pacer_quad_profile_required')
    for key in ('mass_kg', 'rotor_mass_kg'):
        _positive(config[key], key)
    for key in ('center_of_mass_body_m', 'home_world'):
        _array(config[key], (3,), key)
    for key in ('inertia_body_kg_m2', 'rotor_inertia_kg_m2'):
        a = _array(config[key], (3, 3), key)
        if (not np.allclose(a, a.T, atol=1e-12, rtol=0)
                or np.linalg.eigvalsh(a).min() <= 0
                or np.linalg.eigvalsh(np.trace(a)*np.eye(3)/2-a).min() < -1e-12):
            raise ValueError('physical_positive_inertia_required: ' + key)
    _array(config['rotor_positions_body_m'], (4, 3), 'rotor_positions_body_m')
    axes = _array(config['rotor_axes_body'], (4, 3), 'rotor_axes_body')
    # Both MC and tailsitter use four parallel rotors; the whole body rotates.
    if not np.allclose(axes, np.tile([0., 0., 1.], (4, 1)), atol=1e-9, rtol=0):
        raise ValueError('multicopter_positive_body_z_rotor_axes_required')
    spins = config['rotor_spin_directions']
    if len(spins) != 4 or any(s not in ('cw', 'ccw') for s in spins):
        raise ValueError('four_cw_ccw_rotor_directions_required')
    if 4*config['rotor_mass_kg'] >= config['mass_kg']:
        raise ValueError('component_mass_exceeds_total_mass')
    motor = config['motor']
    for key in ('max_rpm', 'time_constant_up_s', 'time_constant_down_s'):
        _positive(motor[key], 'motor.'+key)
    if not _finite_number(config.get('home_yaw_world', 0.)):
        raise ValueError('finite_home_yaw_required')
    geometry = config['geometry']
    _positive(geometry['stl_scale_m'], 'stl_scale_m')
    _positive(geometry['propeller_diameter_m'], 'propeller_diameter_m')
    _array(geometry['stl_origin_source'], (3,), 'stl_origin_source')
    flight = config.get('flight_parameters', {})
    if type(config.get('native_vtol', False)) is not bool:
        raise ValueError('native_vtol_must_be_boolean')
    if config.get('native_vtol'):
        aero = config['aerodynamics']
        _positive(config['air_density_kg_m3'], 'air_density_kg_m3')
        _positive(aero['wing_area_m2'], 'wing_area_m2')
        _positive(aero['CL_max'], 'CL_max')
        surfaces = aero.get('surfaces')
        if not isinstance(surfaces, list) or not surfaces:
            raise ValueError('native_tailsitter_requires_explicit_aerodynamics')
        named = {}
        for surface in surfaces:
            name = surface.get('name') if isinstance(surface, dict) else None
            if name not in (WING_NAME, FIN_NAME) or name in named:
                raise ValueError('invalid_aerodynamic_surface_names')
            named[name] = surface
            _array(surface.get('cp'), (3,), 'aerodynamics.cp')
            axes = []
            for key in ('forward', 'upward'):
                axis = _array(surface.get(key), (3,), 'aerodynamics.'+key)
                axes.append(axis / _positive(math.hypot(*axis), 'aerodynamic_axes.'+key))
            if abs(axes[0] @ axes[1]) > 1e-9:
                raise ValueError('orthogonal_aerodynamic_axes_required')
            _positive(surface.get('area'), 'aerodynamics.area')
            for key in ('a0', 'cla', 'cda', 'cma', 'alpha_stall', 'cla_stall', 'cda_stall', 'cma_stall'):
                if not _finite_number(surface.get(key)):
                    raise ValueError('finite_aerodynamic_coefficient_required: '+key)
            if not 0 < surface['alpha_stall'] <= math.pi/2:
                raise ValueError('invalid_alpha_stall_rad')
        if len(named) != 2:
            raise ValueError('invalid_aerodynamic_surface_names')
        wing = named[WING_NAME]
        if (not math.isclose(wing['area'], aero['wing_area_m2'])
                or not math.isclose(wing['cla']*wing['alpha_stall'], aero['CL_max'])):
            raise ValueError('planner_and_simulator_lift_model_must_match')
    for key, maximum in (('max_speed', 20.), ('max_acceleration', 25.), ('max_jerk', 50.),
                         ('heading_turn_min_height_m', 3.), ('heading_max_rate_deg_s', 90.)):
        if key in flight and _positive(flight[key], key) > maximum:
            raise ValueError('unvalidated_multicopter_envelope: '+key)
    if 'heading_offset_rad' in flight and (type(flight['heading_offset_rad']) not in (int, float)
            or not math.isfinite(flight['heading_offset_rad'])):
        raise ValueError('finite_numeric_required: heading_offset_rad')
    for key in ('body_radius', 'takeoff_height', 'takeoff_min_duration', 'takeoff_join_speed'):
        if key in flight:
            _positive(flight[key], key)
    for key in ('continuous_takeoff', 'target_is_virtual_waypoint', 'target_is_pass_through_gate'):
        if key in flight and type(flight[key]) is not bool:
            raise ValueError('boolean_flight_option_required: '+key)
    camera = config.get('onboard_camera')
    if camera is not None:
        for key in ('pcb_center_source_mm', 'pcb_size_mm', 'optical_center_source_mm'):
            _array(camera[key], (3,), 'onboard_camera.'+key)
        if min(camera['pcb_size_mm']) <= 0:
            raise ValueError('positive_camera_PCB_dimensions_required')
        for key in ('horizontal_fov_deg', 'update_rate_hz', 'near_clip_m', 'far_clip_m'):
            _positive(camera[key], 'onboard_camera.'+key)
        if camera['horizontal_fov_deg'] >= 180 or camera['near_clip_m'] >= camera['far_clip_m']:
            raise ValueError('valid_camera_FOV_and_clipping_required')
        for key in ('width', 'height'):
            if type(camera[key]) is not int or not 1 <= camera[key] <= 4096:
                raise ValueError('valid_camera_image_dimensions_required')
    for component in config.get('internal_visuals', {}).get('boxes_source_mm', []):
        _array(component['center'], (3,), 'internal_visual.center')
        if (_array(component['size'], (3,), 'internal_visual.size') <= 0).any():
            raise ValueError('positive_internal_visual_dimensions_required')
    return config


def _mesh_bounds(path, origin, scale, *, digest=None):
    data = path.read_bytes()
    if digest is not None:
        digest.update(data)
    if len(data) < 84:
        raise ValueError('invalid_binary_STL: '+str(path))
    count = struct.unpack('<I', data[80:84])[0]
    if count == 0 or len(data) != 84+50*count:
        raise ValueError('invalid_binary_STL: '+str(path))
    dtype = np.dtype([('normal', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attribute', '<u2')])
    vertices = np.frombuffer(data[84:], dtype=dtype)['v'].reshape(-1, 3).astype(float)
    if not np.isfinite(vertices).all():
        raise ValueError('nonfinite_STL_vertices: '+str(path))
    vertices = (vertices-origin)*scale
    vertices = vertices[:, [0, 2, 1]] * [1, -1, 1]
    return vertices.min(axis=0), vertices.max(axis=0), float(np.linalg.norm(vertices[:, :2], axis=1).max()), count


def _shape(parent, tag, name, shape, values, pose=(0, 0, 0, 0, 0, 0)):
    element = ET.SubElement(parent, tag, name=name)
    ET.SubElement(element, 'pose').text = ' '.join(map(str, pose))
    geometry = ET.SubElement(element, 'geometry')
    primitive = ET.SubElement(geometry, shape)
    for key, value in values.items():
        ET.SubElement(primitive, key).text = str(value)
    return element


def _material(visual, color, specular='.12 .12 .12 1'):
    material = ET.SubElement(visual, 'material')
    for key in ('ambient', 'diffuse'):
        ET.SubElement(material, key).text = color
    ET.SubElement(material, 'specular').text = specular


def _propeller_visuals(rotor, radius, spin):
    """Illustrative blade silhouettes only; no aero, mass or contact changes."""
    # Native SDF polylines avoid another mesh asset. These rounded, swept outlines
    # are cosmetic, not a manufacturer propeller section or identified airfoil.
    outline = ((.06, -.05), (.26, -.09), (.52, -.10), (.76, -.08),
               (.93, -.04), (.985, -.005), (.98, .035), (.91, .065),
               (.73, .095), (.49, .10), (.26, .07), (.06, .045))
    handedness = -1 if spin == 'cw' else 1
    for blade in range(3):
        visual = _shape(rotor, 'visual', f'blade_{blade}', 'polyline',
                        dict(height=.0015), (0, 0, -.00075, 0, 0, blade*2*math.pi/3))
        polyline = visual.find('geometry/polyline')
        for x, y in (*outline, outline[0]):
            ET.SubElement(polyline, 'point').text = f'{x*radius} {handedness*y*radius}'
        _material(visual, EXTERIOR_BLACK, '.22 .22 .22 1')
    for name, r, length, z in (
            ('propeller_hub', .006, .004, 0.),
            ('propeller_fastener', .0025, .0015, -.00275)):
        visual = _shape(rotor, 'visual', name, 'cylinder',
                        dict(radius=r, length=length), (0, 0, z, 0, 0, 0))
        _material(visual, EXTERIOR_BLACK, '.22 .22 .22 1')


def _onboard_visuals(body, config):
    """Camera geometry is included in the configured total mass."""
    scale = config['geometry']['stl_scale_m']
    origin = np.asarray(config['geometry']['stl_origin_source'])

    def position(raw):
        delta = (np.asarray(raw)-origin)*scale
        return delta[[0, 2, 1]]*[1, -1, 1]

    def box(name, center, size, color):
        # Source +Y is the nose direction; body +Z points toward the nose.
        dimensions = np.asarray(size)[[0, 2, 1]]*scale
        visual = _shape(body, 'visual', name, 'box',
                        dict(size=' '.join(map(str, dimensions))), (*position(center), 0, 0, 0))
        _material(visual, color)

    def cylinder(name, center, radius, length, color):
        visual = _shape(body, 'visual', name, 'cylinder',
                        dict(radius=radius*scale, length=length*scale), (*position(center), 0, 0, 0))
        _material(visual, color)

    for component in config.get('internal_visuals', {}).get('boxes_source_mm', []):
        box(component['name'], component['center'], component['size'], component['color'])
    camera = config.get('onboard_camera')
    if camera is None:
        return None
    box('onboard_camera_pcb', camera['pcb_center_source_mm'], camera['pcb_size_mm'], EXTERIOR_BLACK)
    # Mechanical layout follows the official standard module drawing. The two
    # rails adapt the old bracket hole pattern, avoiding its rear connector.
    box('onboard_camera_lens_housing', [0, 1208.0575, 0], [10.8, 3.875, 10.8], EXTERIOR_BLACK)
    cylinder('onboard_camera_lens_barrel', [0, 1211.5075, 0], 2.875, 3.025, EXTERIOR_BLACK)
    cylinder('onboard_camera_lens_glass', [0, 1213.06, 0], 2.375, .08, EXTERIOR_BLACK)
    box('onboard_camera_rear_connector', [0, 1203.625, 6.607], [19.61, 2.75, 5.71], '.76 .73 .63 1')
    # Short cable tail only; the complete cable route through the old bracket
    # and avionics needs a mechanical redesign, not a guessed solid intersection.
    box('onboard_camera_ribbon_tail', [0, 1203.5, 10.5], [12, .2, 2.1], '.72 .43 .16 1')
    for side, x in enumerate((-10.5, 10.5)):
        box(f'onboard_camera_adapter_rail_{side}', [x, 1202.5, -6.15], [3, 1, 15.5], EXTERIOR_BLACK)
        cylinder(f'onboard_camera_adapter_anchor_{side}', [x, 1202.5, -5], .8, 1, EXTERIOR_BLACK)
        for index, z in enumerate((-12.4, .1)):
            cylinder(f'onboard_camera_standoff_{side}_{index}', [x, 1204, z], 1.5, 2, EXTERIOR_BLACK)
            cylinder(f'onboard_camera_screw_{side}_{index}', [x, 1206.45, z], 1.5, .66, EXTERIOR_BLACK)
    optical_position = position(camera['optical_center_source_mm']).tolist()
    sensor = ET.SubElement(body, 'sensor', name='onboard_camera_rgb', type='camera')
    # Gazebo +X looks out of the nose (+Z body); image right/down follow body +X/+Y,
    # matching the physical PCB's 25 mm horizontal edge and the optical TF.
    sensor_rpy = [math.pi/2, -math.pi/2, 0]
    ET.SubElement(sensor, 'pose').text = ' '.join(map(str, [*optical_position, *sensor_rpy]))
    for key, value in (('always_on', 'true'), ('update_rate', camera['update_rate_hz']), ('visualize', 'false')):
        ET.SubElement(sensor, key).text = str(value)
    optics = ET.SubElement(sensor, 'camera')
    ET.SubElement(optics, 'horizontal_fov').text = str(math.radians(camera['horizontal_fov_deg']))
    image = ET.SubElement(optics, 'image')
    for key, value in (('width', camera['width']), ('height', camera['height']), ('format', 'R8G8B8')):
        ET.SubElement(image, key).text = str(value)
    clip = ET.SubElement(optics, 'clip')
    for key in ('near', 'far'):
        ET.SubElement(clip, key).text = str(camera[key+'_clip_m'])
    plugin = ET.SubElement(sensor, 'plugin', name='jol_onboard_camera', filename='libgazebo_ros_camera.so')
    ros = ET.SubElement(plugin, 'ros')
    ET.SubElement(ros, 'namespace').text = camera['namespace']
    topic_root = camera['namespace'].rstrip('/')+'/'+camera['camera_name']
    for topic in ('image_raw', 'camera_info'):
        ET.SubElement(ros, 'remapping').text = f'{topic}:={topic_root}/{topic}'
    for key in ('camera_name', 'frame_name'):
        ET.SubElement(plugin, key).text = camera[key]
    for key, dimension in (('cx', 'width'), ('cy', 'height')):
        ET.SubElement(plugin, key).text = str((camera[dimension]-1)/2)
    return dict(optical_position_body_m=optical_position, sensor_rpy_rad=sensor_rpy,
                frame_name=camera['frame_name'], image_topic=topic_root+'/image_raw',
                camera_info_topic=topic_root+'/camera_info', data_status='ideal_pinhole_concept_mount',
                added_mass_kg=0., total_mass_policy='Included in configured total mass. Component mass is unmeasured.')


def build_model(sim_share, px4_root, plugins, aero_plugins, profile_path, assets_dir, *, shell_transparency=0.0,
                experimental_tailsitter=False):
    """Return an SDF model and explicit provenance report; build does not prove flight."""
    profile_data = Path(profile_path).read_bytes()
    config = _validated_profile(profile_data)
    if type(shell_transparency) not in (int, float) or not math.isfinite(shell_transparency) or not 0 <= shell_transparency <= 1:
        raise ValueError('shell_transparency_between_zero_and_one_required')
    helpers = run_path(str(Path(sim_share)/'launch/tailsitter_model.py'))
    physics = run_path(str(Path(sim_share)/'launch/tailsitter_physics.py'))
    put = helpers['set_value']
    motor_config = config['motor']
    fit = physics['motor_fit'](motor_config['rpm_thrust_torque_samples'], motor_config['max_rpm'])
    mass = config['mass_kg']
    center = np.array(config['center_of_mass_body_m'])
    inertia = np.array(config['inertia_body_kg_m2'])
    positions = np.array(config['rotor_positions_body_m'])
    axes = np.array(config['rotor_axes_body'])
    spins = config['rotor_spin_directions']
    signs = np.array([-1 if s == 'ccw' else 1 for s in spins])
    torques = np.cross(positions-center, axes)+fit['moment_constant_m']*signs[:, None]*axes
    allocation = np.vstack((axes[:, 2], torques.T))
    if np.linalg.matrix_rank(allocation) != 4:
        raise ValueError('independent_hover_and_three_torques_required')
    weight = mass*9.80665
    maximum_thrust = 4*fit['thrust_coefficient']*fit['max_omega_rad_s']**2
    if maximum_thrust <= weight:
        raise ValueError('insufficient_static_hover_thrust')
    model, source = helpers['template_model'](px4_root, 'iris')
    model.set('name', 'stl_pacer_quad')
    home = config['home_world']
    yaw = float(config.get('home_yaw_world', 0.))
    put(model, 'pose', ' '.join(map(str, [*home, 0, 0, yaw])))
    # Remove Iris geometry and numerical IMU mass; reuse actual PX4 sensor plugins.
    for item in list(model):
        if (item.tag == 'include'
                or item.tag == 'link' and item.get('name') not in ('base_link', *(f'rotor_{i}' for i in range(4)))
                or item.tag == 'joint' and not item.get('name', '').startswith('rotor_')):
            model.remove(item)
    body = model.find("link[@name='base_link']")
    for link in model.findall('link'):
        for item in list(link):
            if item.tag in ('visual', 'collision'):
                link.remove(item)
    geometry_config = config['geometry']
    scale = float(geometry_config['stl_scale_m'])
    origin = np.array(geometry_config['stl_origin_source'])
    translation = np.array([-origin[0], origin[2], -origin[1]])*scale
    bounds = []
    faces = 0
    mesh_digest = hashlib.sha256()
    for name in ASSET_NAMES:
        path = Path(assets_dir).resolve()/(name+'.stl')
        low, high, radius, count = _mesh_bounds(path, origin, scale, digest=mesh_digest)
        bounds.append((low, high, radius)); faces += count
        visual = _shape(body, 'visual', name, 'mesh',
                        dict(uri=path.as_uri(), scale=f'{scale} {scale} {scale}'),
                        (*translation, math.pi/2, 0, 0))
        # Keep the black finish; shell transparency controls the interior view.
        _material(visual, EXTERIOR_BLACK, '.22 .22 .22 1')
        if name.startswith(('A_', 'B_', 'C_', 'H_', 'I_')):
            ET.SubElement(visual, 'transparency').text = str(shell_transparency)
    onboard_camera = _onboard_visuals(body, config)
    low = np.min([b[0] for b in bounds], axis=0)
    high = np.max([b[1] for b in bounds], axis=0)
    # Keep the full planning envelope. Only the native model uses the four
    # lower-body ribs as ground contacts instead of rocking on a cylinder rim.
    collision_radius_xy = max(b[2] for b in bounds)
    foot_height = .015 if config.get('native_vtol') else 0.
    bottom = float(low[2])+foot_height
    collision = _shape(body, 'collision', 'stl_conservative_envelope', 'cylinder',
                       dict(radius=collision_radius_xy, length=float(high[2]-bottom)),
                       (0, 0, float((bottom+high[2])/2), 0, 0, 0))
    ode = ET.SubElement(ET.SubElement(ET.SubElement(collision, 'surface'), 'contact'), 'ode')
    stiffness = float(config.get('physics_numerics', {}).get('contact_stiffness_N_m', 1e4))
    damping = float(config.get('physics_numerics', {}).get('contact_damping_N_s_m', 4*math.sqrt(mass*stiffness)))
    _positive(stiffness, 'contact_stiffness_N_m'); _positive(damping, 'contact_damping_N_s_m')
    for key, value in dict(kp=stiffness, kd=damping, max_vel=.05, min_depth=0).items():
        put(ode, key, value)
    if foot_height:
        # A_lower_body_x1 spans radii 65–85 mm at the lowest STL plane.
        for i in range(4):
            foot_yaw = math.pi/4 + i*math.pi/2
            foot = _shape(body, 'collision', f'tail_support_{i}', 'box',
                          dict(size=f'0.020 0.003 {foot_height}'),
                          (.075*math.cos(foot_yaw), .075*math.sin(foot_yaw),
                           low[2]+foot_height/2, 0, 0, foot_yaw))
            foot.append(deepcopy(collision.find('surface')))
    rotor_mass = config['rotor_mass_kg']
    rotor_inertia = np.array(config['rotor_inertia_kg_m2'])
    prop_radius = float(geometry_config['propeller_diameter_m'])/2
    parts = []
    for index, position in enumerate(positions):
        rotor = model.find(f"link[@name='rotor_{index}']")
        put(rotor, 'pose', ' '.join(map(str, [*position, 0, 0, 0])))
        helpers['set_inertial'](rotor, rotor_mass, [0, 0, 0], rotor_inertia)
        joint = model.find(f"joint[@name='rotor_{index}_joint']")
        put(joint, 'pose', '0 0 0 0 0 0')
        put(joint.find('axis'), 'xyz', '0 0 1')
        put(joint.find('axis'), 'use_parent_model_frame', 0)
        _propeller_visuals(rotor, prop_radius, spins[index])
        parts.append((rotor_mass, position, rotor_inertia))
    # Preserve the official noisy GPS sensor while accounting for every gram.
    partition = .001
    gps = deepcopy(ET.parse(source/'models/gps/gps.sdf').getroot().find('model/link'))
    gps.set('name', 'gps_link'); put(gps, 'pose', ' '.join(map(str, [*center, 0, 0, 0])))
    for visual in gps.findall('visual'):
        gps.remove(visual)
    put(gps.find('sensor/plugin'), 'topic', 'gps')
    helpers['set_inertial'](gps, mass*partition, [0, 0, 0], inertia*partition)
    model.append(gps)
    model.append(ET.fromstring('<joint name="gps_joint" type="fixed"><parent>base_link</parent><child>gps_link</child></joint>'))
    parts.append((mass*partition, center, inertia*partition))
    if config.get('native_vtol'):
        airspeed = deepcopy(ET.parse(source/'models/airspeed/airspeed.sdf').getroot().find('model/link'))
        airspeed.set('name', 'airspeed_link')
        # The official plugin measures parent-link +X, not the sensor pose.
        # Rotate that axis onto the tailsitter nose (+Z in the body FLU frame).
        put(airspeed, 'pose', ' '.join(map(str, [*center, 0, -math.pi/2, 0])))
        rotation = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
        for visual in airspeed.findall('visual'):
            airspeed.remove(visual)
        put(airspeed.find('sensor/plugin'), 'topic', 'airspeed')
        helpers['set_inertial'](airspeed, mass*partition, [0, 0, 0],
                                rotation.T @ inertia @ rotation*partition)
        model.append(airspeed)
        model.append(ET.fromstring('<joint name="airspeed_joint" type="fixed"><parent>base_link</parent><child>airspeed_link</child></joint>'))
        # Numerical sensor mass is partitioned from the existing total, as GPS is.
        parts.append((mass*partition, center, inertia*partition))
    base_mass = mass-sum(p[0] for p in parts)
    if base_mass <= 0:
        raise ValueError('component_mass_exceeds_total_mass')
    base_center = (mass*center-sum(m*p for m, p, _ in parts))/base_mass
    parallel = lambda d: np.dot(d, d)*np.eye(3)-np.outer(d, d)
    base_inertia = inertia-sum(t+m*parallel(p-center) for m, p, t in parts)-base_mass*parallel(base_center-center)
    physics['inertia'](base_inertia.tolist(), 'body_inertia_after_component_subtraction')
    helpers['set_inertial'](body, base_mass, base_center, base_inertia)
    model.find("plugin[@filename='libgazebo_imu_plugin.so']/linkName").text = 'base_link'
    for motor in model.findall("plugin[@filename='libgazebo_motor_model.so']"):
        index = int(motor.findtext('motorNumber'))
        for key, value in dict(motorConstant=fit['thrust_coefficient'], momentConstant=fit['moment_constant_m'],
                               maxRotVelocity=fit['max_omega_rad_s'], turningDirection=spins[index],
                               timeConstantUp=motor_config['time_constant_up_s'], timeConstantDown=motor_config['time_constant_down_s'],
                               rotorDragCoefficient=0., rollingMomentCoefficient=0., maxRelativeAirspeed=1e30,
                               rotorVelocitySlowdownSim=50).items():
            put(motor, key, value)
    put(model.find("plugin[@name='rosbag']"), 'rotorVelocitySlowdownSim', 50)
    mavlink = model.find("plugin[@name='mavlink_interface']")
    channels = mavlink.find('control_channels')
    for channel in list(channels):
        if int(channel.findtext('input_index')) >= 4:
            channels.remove(channel)
        else:
            put(channel, 'input_scaling', fit['max_omega_rad_s'])
            if config.get('native_vtol'):
                # As in PX4 quadtailsitter, map the full normalized range to
                # [0, max_omega]. Iris otherwise adds 100 rad/s even at zero.
                put(channel, 'zero_position_armed', 0)
    helpers['add_rotor_joint_observer'](model)
    helpers['body_observer'](model, 'stl_quad_truth')
    helpers['plugin_paths'](model, plugins, aero_plugins)
    workspace = os.environ.get('BALLOON_WORKSPACE_ROOT')
    magnetometer = model.find("plugin[@name='magnetometer_plugin']")
    if config.get('magnetic_field_model', 'classic') != 'classic':
        if config['magnetic_field_model'] != 'px4_sitl' or config.get('native_vtol') is not True:
            raise ValueError('invalid_magnetic_field_model')
        recovery = Path(workspace or '.')/'build/balloon_recovery'
        plugin = recovery/'plugins/libgazebo_magnetometer_plugin.so'
        if (not workspace or not plugin.is_file() or magnetometer is None
                or (recovery/'px4').resolve() != Path(px4_root).resolve()):
            raise ValueError('matching_PX4_SITL_magnetometer_plugin_required')
        magnetometer.set('filename', str(plugin.resolve()))
    if config.get('native_vtol') and workspace:
        overlay = Path(workspace)/'build/balloon_imu'
        bridge = overlay/'plugins/libgazebo_mavlink_interface.so'
        if bridge.is_file() and (overlay/'px4').resolve() == Path(px4_root).resolve():
            mavlink.set('filename', str(bridge.resolve()))
    liftdrag_lib = '/usr/lib/x86_64-linux-gnu/gazebo-11/plugins/libLiftDragPlugin.so'
    if not Path(liftdrag_lib).is_file():
        liftdrag_lib = 'libLiftDragPlugin.so'
    if type(experimental_tailsitter) is not bool:
        raise ValueError('experimental_tailsitter_must_be_boolean')
    if config.get('native_vtol') and not experimental_tailsitter:
        raise ValueError('native_tailsitter_profile_requires_tailsitter_model')
    for ld_name, ld_cfg in ((
        (WING_NAME, dict(
            a0=0.14, cla=4.8, cda=0.45, cma=-0.15,
            alpha_stall=0.45, cla_stall=-3.5, cda_stall=1.2, cma_stall=0.0,
            cp='0 0 -0.02', area=0.20, air_density=1.2041,
            forward='0 0 1', upward='-1 0 0', link_name='base_link', robotNamespace='')),
        (FIN_NAME, dict(
            a0=0.0, cla=3.5, cda=0.35, cma=-0.15,
            alpha_stall=0.45, cla_stall=-3.0, cda_stall=1.0, cma_stall=0.0,
            cp='0 0 -0.04', area=0.15, air_density=1.2041,
            forward='0 0 1', upward='0 1 0', link_name='base_link', robotNamespace='')),
    ) if experimental_tailsitter else ()):
        if config.get('native_vtol'):
            surface = next(s for s in config['aerodynamics']['surfaces'] if s['name'] == ld_name)
            ld_cfg.update({k: (' '.join(map(str, v)) if isinstance(v, list) else v)
                           for k, v in surface.items() if k != 'name'})
            ld_cfg['air_density'] = config['air_density_kg_m3']
        ld_plugin = ET.SubElement(model, 'plugin', name=ld_name, filename=liftdrag_lib)
        for k, v in ld_cfg.items():
            put(ld_plugin, k, v)
    autostart, allocation = (1045, 4) if experimental_tailsitter else (10015, 0)
    sim_model = 'gazebo-classic_quadtailsitter' if experimental_tailsitter else 'gazebo-classic_iris'
    parameters = dict(SYS_AUTOSTART=autostart, CA_AIRFRAME=allocation, CA_ROTOR_COUNT=4, CA_SV_CS_COUNT=0)
    flu_to_frd = np.array([1., -1., -1.])
    for index in range(4):
        for axis, value in zip('XYZ', (positions[index]-center)*flu_to_frd):
            parameters[f'CA_ROTOR{index}_P{axis}'] = float(value)
        for axis, value in zip('XYZ', axes[index]*flu_to_frd):
            parameters[f'CA_ROTOR{index}_A{axis}'] = float(value)
        parameters[f'CA_ROTOR{index}_KM'] = fit['moment_constant_m']*(1 if spins[index] == 'ccw' else -1)
    overrides = config.get('px4_parameters', {})
    for key, value in overrides.items():
        if key.startswith('CA_') or key == 'SYS_AUTOSTART':
            if key not in parameters or value != parameters[key]:
                raise ValueError('rotor_geometry_or_multicopter_configuration_override: '+key)
    parameters.update(overrides)
    if parameters['SYS_AUTOSTART'] != autostart or parameters['CA_AIRFRAME'] != allocation:
        raise ValueError('stl_airframe_requires_matching_autostart_and_allocation')
    # The planner envelope includes conservative contacts and rotating propellers.
    envelope = math.hypot(collision_radius_xy, max(abs(low[2]), abs(high[2])))
    envelope = max(envelope, max(math.hypot(np.linalg.norm(p[:2])+prop_radius, abs(p[2])) for p in positions))
    planning_radius = config.get('flight_parameters', {}).get('body_radius')
    if planning_radius is not None and planning_radius < envelope:
        raise ValueError('planning_body_radius_smaller_than_actual_collision_envelope')
    report = dict(model_name='stl_pacer_quad', vehicle_kind='tailsitter' if experimental_tailsitter else 'multicopter',
                  mavlink_interface_path=mavlink.get('filename'),
                  magnetometer_plugin_path=magnetometer.get('filename') if magnetometer is not None else None,
                  px4_sim_model=sim_model, experimental_unmeasured_aerodynamics=experimental_tailsitter,
                  px4_parameters=parameters, home_world=home, home_yaw_world=yaw,
                  total_mass_kg=mass, body_mass_kg=base_mass, payload_mass_kg=config.get('payload_mass_kg'),
                  center_of_mass_body_m=center.tolist(), inertia_body_kg_m2=inertia.tolist(),
                  collision_bounding_sphere_radius_m=envelope, geometry_bounds_body_m=[low.tolist(), high.tolist()],
                  geometry_triangle_count=faces, motor_fit=fit, max_static_thrust_to_weight=maximum_thrust/weight,
                  hover_allocation_rank=4, fixed_sensor_numerical_mass_partition_fraction=partition,
                  bench_only=False, flight_verified=False, physics_calibrated=False, vehicle_pose_actuation=False,
                  data_status=config.get('data_status'), input_sources=config.get('sources', {}),
                  physics_profile_path=str(Path(profile_path).resolve()),
                  profile_sha256=hashlib.sha256(profile_data).hexdigest(), stl_sha256=mesh_digest.hexdigest(),
                  rotor_joint_state_topic='/jol/sim_observer/rotor_joints',
                  vehicle_rotation_actuation='PX4 differential rotor forces and reaction torques',
                  onboard_camera=onboard_camera, shell_transparency=shell_transparency,
                  limitations=[
                      'STL unit is assumed millimetres; all original source vertices are preserved.',
                      'Mass/CG/inertia and motor reaction torque are assumptions, not identified hardware.',
                      'P2207 V3 diameter 28.1 mm exceeds the approximately 27 mm pod bore; physical mounting is unresolved.',
                      ('Cylinder and four support boxes approximate ground contact. Rotor collisions are not modeled.'
                       if foot_height else 'Conservative cylinder contact envelope; rotor collisions are not modeled.'),
                      'Rounded blade silhouettes and hubs are visual-only, not manufacturer geometry or calibrated airfoils.',
                      'Camera/avionics primitives are visual-only within the assumed total mass; mounting and cable route are unverified.',
                      'No calibrated body drag, wing lift, propwash or fixed-wing transition model.',
                      'Static thrust fit and official Iris GPS/IMU noise do not certify real flight.'])
    return model, report
