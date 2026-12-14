"""Reuse the bundled support aircraft/rig helpers, author one camera-only balloon scene."""
import json
import math
from pathlib import Path
from runpy import run_path
from string import Template
import xml.etree.ElementTree as ET


# static_sensor_rig.sdf.in의 회전축 중심(월드 좌표)과 렌즈 오프셋(피치 링크 좌표), m.
GIMBAL_ORIGIN_WORLD = (.25, -.145, .760)
OPTICAL_MOUNT_XYZ_M = (.084, 0., 0.)

# A8 mini manufacturer nominal optics, not a measured RTSP/calibration model:
# https://www.siyi.biz/en/product/tri-axis-single-camera-gimbal/a8-mini/spec/
# Its zoom is digital; narrowing HFOV here would invent optical resolution.
GROUND_CAMERA_PROFILES = {
    'a8_mini_720p': dict(width=1280, height=720, hfov_deg=81., rate_hz=15.,
        locator=dict(diameter_rel_sigma=.05, focal_rel_sigma=.01, pixel_sigma_px=1.,
                     angle_sigma_deg=.2, max_sigma_m=.5)),
    'a8_mini_1080p': dict(width=1920, height=1080, hfov_deg=81., rate_hz=25.,
        locator=dict(diameter_rel_sigma=.05, focal_rel_sigma=.01, pixel_sigma_px=1.,
                     angle_sigma_deg=.2, max_sigma_m=.5)),
    'telephoto_reference': dict(width=1280, height=960, hfov_deg=12., rate_hz=15.,
        locator=dict(diameter_rel_sigma=0., focal_rel_sigma=0., pixel_sigma_px=.5,
                     angle_sigma_deg=.1, max_sigma_m=2.5)),
}


def make_world(share,px4_root,plugins,aero_plugins,profile,*,range_m=10.,height_m=4.,azimuth_deg=0.,aircraft_model=None,
               camera_profile='a8_mini_720p',target_world=None,red_balloon=False,patrol_mode=False,
               sway_amplitude_m=0.,sway_period_sec=3.,sway_seed=0):
    if not (math.isfinite(range_m) and 2<range_m<=500 and math.isfinite(height_m) and 3<height_m<=200
            and math.isfinite(azimuth_deg) and -180<=azimuth_deg<=180):
        raise ValueError('invalid_balloon_experiment_geometry')
    if target_world is not None:
        if (len(target_world)!=3 or not all(math.isfinite(v) for v in target_world)
                or math.hypot(*target_world[:2])>501. or not .15<target_world[2]<=200.):
            raise ValueError('invalid_balloon_world_position')
    if (not math.isfinite(sway_amplitude_m) or not 0<=sway_amplitude_m<=2
            or not math.isfinite(sway_period_sec) or not .5<=sway_period_sec<=60
            or type(sway_seed) is not int or not 0<=sway_seed<2**32):
        raise ValueError('invalid_balloon_sway')
    if camera_profile not in GROUND_CAMERA_PROFILES:raise ValueError('unknown_ground_camera_profile')
    optics=GROUND_CAMERA_PROFILES[camera_profile]
    share=Path(share);helpers=run_path(str(share/'launch/sim.launch.py'))
    target=ET.fromstring(helpers['static_target_model'](azimuth_deg,balloon=True))
    angle=math.radians(azimuth_deg)
    position=target_world if target_world is not None else [range_m*math.cos(angle),range_m*math.sin(angle),height_m]
    target.find('pose').text=' '.join(map(str,position))+' 0 0 0'
    if red_balloon:
        visual=target.find('link/visual');visual.set('name','red_balloon')
        for field,value in (('ambient','1 0 0 1'),('diffuse','1 0 0 1'),('emissive','.1 0 0 1')):
            visual.find('material/'+field).text=value
    for sphere in target.iter('sphere'):
        r=sphere.find('radius')
        if r is not None:r.text='0.15'
    parameters=dict(CAMERA='',CAMERA_MOUNT='gimbal',LIDAR='',LIDAR_MOUNT_MODE='payload',ARM='',
        TURRET_MOTION='false',TURRET_SURVEY='false',TURRET_YAW_AMPLITUDE=0,TURRET_PITCH_AMPLITUDE=0,
        TURRET_PERIOD=8,TURRET_SURVEY_ELEVATION=0,OCCLUDER='',DRONES=ET.tostring(target,encoding='unicode'),
        OBSERVER='',SCENARIO='static_flight',TRAJECTORY='nonlinear',RADIUS=range_m,SPEED=0,ALTITUDE=height_m,
        EMPTY_SECONDS=0,WAIT_BACKGROUND='false',SCENARIO_START_SECONDS=0)
    tree=ET.fromstring(Template((share/'worlds/monitor.world.in').read_text()).substitute(parameters))
    world=tree.find('world');world.remove(world.find("model[@name='fixed_turret']"))
    scenario=world.find("plugin[@name='jol_scenario']")
    for tag,value in (('sway_amplitude',sway_amplitude_m),('sway_period',sway_period_sec),
                      ('sway_seed',sway_seed),('sway_axis_x',-math.sin(angle)),('sway_axis_y',math.cos(angle))):
        ET.SubElement(scenario,tag).text=str(value)
    rig=ET.fromstring(helpers['static_sensor_rig'](share,360,camera_only=True))
    if patrol_mode:
        pitch_limit=rig.find("joint[@name='gimbal_pitch_joint']/axis/limit")
        gimbal=rig.find("plugin[@name='jol_gimbal']")
        for tag,key,value in (('lower','pitch_min',-math.pi/2),('upper','pitch_max',math.pi/2)):
            pitch_limit.find(tag).text=str(value)
            ET.SubElement(gimbal,key).text=str(value)
    sensor=rig.find("link[@name='gimbal_pitch']/sensor[@name='d435_rgb']")
    sensor.find('camera/horizontal_fov').text=str(math.radians(optics['hfov_deg']))
    sensor.find('update_rate').text=str(optics['rate_hz'])
    for axis, dimension in (('cx','width'),('cy','height')):
        sensor.find('camera/image/'+dimension).text=str(optics[dimension])
        sensor.find('plugin/'+axis).text=str((optics[dimension]-1)/2)
    world.append(rig)
    # Ground infrastructure is a neutral color, not a second orange candidate.
    material=world.find("model[@name='background_crate']/link/visual/material")
    for field in ('ambient','diffuse'):
        element=material.find(field)
        if element is None:element=ET.SubElement(material,field)
        element.text='.45 .45 .45 1'
    if aircraft_model is None:
        model,report=helpers['TAILSITTER_MODEL']['build_model'](share,px4_root,plugins,aero_plugins,profile,
            requested_speed=json.loads(Path(profile).read_text())['flight_parameters']['max_speed'])
    else:
        model=aircraft_model
    world.append(model)
    turret=world.find("model[@name='fixed_turret']")
    if turret is not None:
        for limit in turret.iter('limit'):
            lo=limit.find('lower');hi=limit.find('upper')
            if lo is not None and hi is not None:
                try:
                    if abs(float(lo.text))<2.:lo.text=str(-math.pi/2);hi.text=str(math.pi/2)
                except ValueError:pass
        for clip in turret.iter('clip'):
            far_el=clip.find('far')
            if far_el is not None:far_el.text='500'
    collision=world.find("model[@name='static_target']/link/collision")
    ET.SubElement(ET.SubElement(ET.SubElement(collision,'surface'),'contact'),'collide_without_contact').text='true'
    return ET.tostring(tree,encoding='unicode')
