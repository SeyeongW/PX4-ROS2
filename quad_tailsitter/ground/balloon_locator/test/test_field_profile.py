"""Field settings are explicit, content bound, and never a live FC position."""
import json

import pytest

from balloon_locator.field_profile import load_field_profile


def write_profile(tmp_path):
    calibration = dict(image_width=320, image_height=240, distortion_model='plumb_bob',
        camera_matrix=dict(rows=3, cols=3, data=[200.,0.,160.,0.,200.,120.,0.,0.,1.]),
        distortion_coefficients=dict(rows=1, cols=5, data=[0.] * 5),
        rectification_matrix=dict(rows=3, cols=3, data=[1.,0.,0.,0.,1.,0.,0.,0.,1.]),
        projection_matrix=dict(rows=3, cols=4, data=[200.,0.,160.,0.,0.,200.,120.,0.,0.,0.,1.,0.]))
    (tmp_path / 'camera.yaml').write_text(json.dumps(calibration))
    document = dict(schema_version=1,
        camera=dict(calibration_file='camera.yaml', calibration_zoom=5.5,
                    balloon_diameter_m=.3, verified=True),
        locator=dict(base_heading_deg=25., yaw_sign=1., yaw_zero_deg=2., pitch_sign=-1.,
                     pitch_zero_deg=3., roll_sign=1., roll_zero_deg=4.,
                     gimbal_rotation_order='zxy', offset_ned=[0.,0.,0.], pixel_sigma_px=1.,
                     diameter_rel_sigma=.05, focal_rel_sigma=.01, diameter_bias_sigma_px=.25,
                     angle_sigma_deg=.2, extrinsic_translation_std_m=.02, camera_time_std_s=.005),
        mission_context=dict(world_frame='world_z_up', home_world=[3.,0.,.2], home_source='manual_user',
            ned_reference=dict(frame_id='local_ned', origin_role='camera_rotation_center',
                               origin_world=[0.,0.,1.1], north_yaw_world_rad=1.3),
            plan_options=dict(controller_profile='legacy', max_speed=1.5, max_acceleration=.6,
                              max_jerk=1.2, takeoff_height=3., standoff=1.,
                              target_is_virtual_waypoint=False, target_is_pass_through_gate=False)))
    path = tmp_path / 'field.json'
    path.write_text(json.dumps(document))
    return path, document


def test_profile_shares_exact_geometry_and_content_revision_without_fc_claim(tmp_path):
    path, document = write_profile(tmp_path)
    profile = load_field_profile(path)
    assert profile.tracker_options == dict(calibration_file=str(tmp_path / 'camera.yaml'),
        calibration_zoom=5.5, balloon_diameter_m=.3, width=320, height=240)
    assert profile.locator_parameters['balloon_diameter_m'] == .3
    assert profile.locator_parameters['base_heading_deg'] == 25.
    assert profile.mission_context['ned_reference']['north_yaw_world_rad'] == 1.3
    assert profile.locator_parameters['offset_ned'] == [0.,0.,0.]
    assert profile.mission_context['home_source'] == 'manual_user'
    assert profile.mission_context['home_world'] == [3.,0.,.2]
    assert profile.mission_context['actual_fc_position_observed'] is False
    assert profile.mission_context['flight_ready'] is False
    assert 'command_context' not in profile.mission_context
    assert profile.locator_parameters['calibration_valid'] is True
    assert profile.locator_parameters['require_camera_info'] is True
    assert profile.revision == profile.locator_parameters['field_profile_revision']
    assert profile.revision == profile.mission_context['field_profile_revision']
    # Formatting is not a different survey, changed optics are.
    path.write_text(json.dumps(document, indent=2))
    assert load_field_profile(path).revision == profile.revision
    calibration = tmp_path / 'camera.yaml'
    calibration.write_text(calibration.read_text().replace('200.0', '201.0'))
    assert load_field_profile(path).revision != profile.revision


def test_unverified_profile_cannot_enable_calibration(tmp_path):
    path, document = write_profile(tmp_path)
    document['camera']['verified'] = False
    path.write_text(json.dumps(document))
    assert load_field_profile(path).locator_parameters['calibration_valid'] is False


@pytest.mark.parametrize('section,key,value,error', [
    ('camera', 'verified', 'yes', 'camera.verified'),
    ('camera', 'calibration_zoom', 6.1, 'calibration_zoom'),
    ('camera', 'balloon_diameter_m', 0., 'balloon_diameter_m'),
    ('camera', 'calibration_file', 'missing.yaml', 'calibration_file'),
    ('locator', 'offset_ned', [0.,1.,0.], 'offset_ned'),
    ('locator', 'yaw_sign', 0., 'yaw_sign'),
    ('locator', 'angle_sigma_deg', -.1, 'angle_sigma_deg'),
    ('locator', 'min_samples', 1.5, 'min_samples'),
    ('locator', 'pose_source', 'tf', 'unsupported parameters'),
    ('mission_context', 'home_world', [3.,0.,None], 'home_world'),
    ('mission_context', 'home_source', 'fc', 'home_source'),
    ('mission_context', 'world_frame', 'optical', 'world_frame'),
])
def test_profile_rejects_invalid_measurements(tmp_path, section, key, value, error):
    path, document = write_profile(tmp_path)
    document[section][key] = value
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=error):
        load_field_profile(path)


@pytest.mark.parametrize('section,key', [('camera', 'verified'), ('camera', 'calibration_file'),
    ('camera', 'calibration_zoom'), ('camera', 'balloon_diameter_m'), ('locator', 'base_heading_deg'),
    ('locator', 'camera_time_std_s'), ('locator', 'roll_zero_deg'),
    ('mission_context', 'home_world'), ('mission_context', 'ned_reference')])
def test_profile_does_not_fill_missing_measurements(tmp_path, section, key):
    path, document = write_profile(tmp_path)
    del document[section][key]
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=section + '.' + key):
        load_field_profile(path)


def test_profile_read_errors_name_configuration_file(tmp_path):
    with pytest.raises(ValueError, match='cannot read JSON'):
        load_field_profile(tmp_path / 'absent.json')
    path = tmp_path / 'malformed.json'
    path.write_text('{')
    with pytest.raises(ValueError, match='cannot read JSON'):
        load_field_profile(path)


def test_profile_names_missing_path_policy_before_runtime_starts(tmp_path):
    path, document=write_profile(tmp_path)
    document['mission_context']['plan_options'].pop('max_speed')
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError,match='mission_context.plan_options.max_speed'):
        load_field_profile(path)


@pytest.mark.parametrize('zoom', [1., 3., 5.4, 6.])
def test_field_profile_requires_calibration_for_the_fixed_coordinate_lock_zoom(tmp_path, zoom):
    path, document = write_profile(tmp_path)
    document['camera']['calibration_zoom'] = zoom
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='calibration_zoom.*5.5'):
        load_field_profile(path)


@pytest.mark.parametrize('verified', [True, False])
def test_field_config_check_exits_without_starting_ros_capture_or_ui(tmp_path, monkeypatch, capsys, verified):
    from balloon_locator import usb_balloon_tracker as tracker
    path, document = write_profile(tmp_path)
    document['camera']['verified'] = verified
    path.write_text(json.dumps(document))

    def forbidden(*args, **kwargs):
        pytest.fail('offline configuration check started runtime IO')

    monkeypatch.setattr(tracker.rclpy, 'init', forbidden)
    monkeypatch.setattr(tracker, 'UsbBalloonTracker', forbidden)
    monkeypatch.setattr(tracker.subprocess, 'Popen', forbidden)
    result = tracker.main(['--check', '--field-profile', str(path),
                           '--gimbal-serial', '/not/a/device'])
    report = json.loads(capsys.readouterr().out)
    assert result == (0 if verified else 2)
    assert report['profile_loaded'] is True
    assert report['calibration_declared_verified'] is verified
    assert report['flight_ready'] is False and report['hardware_tested'] is False
    assert report['capture_size'] == [320, 240]
    assert report['home_source'] == 'manual_user'
    assert report['home_world'] == document['mission_context']['home_world']
    assert report['field_profile_revision'] == load_field_profile(path).revision


def test_field_config_check_requires_an_explicit_profile(monkeypatch, capsys):
    from balloon_locator import usb_balloon_tracker as tracker
    monkeypatch.setattr(tracker.rclpy, 'init', lambda **_: pytest.fail('must not start ROS'))
    with pytest.raises(SystemExit) as error:
        tracker.main(['--check'])
    assert error.value.code == 2
    assert '--check에는 --field-profile이 필요' in capsys.readouterr().err


def test_profile_cli_owns_optics_but_control_axis_sign_is_independent(tmp_path):
    from balloon_locator.usb_balloon_tracker import arguments
    path, _ = write_profile(tmp_path)
    args = arguments(['--field-profile', str(path), '--gimbal-serial', '/not/a/real/device',
                      '--pitch-sign', '1'])
    assert args.width == 320 and args.height == 240 and args.calibration_zoom == 5.5
    assert args.loaded_field_profile is not None
    assert args.pitch_sign == 1 and args.loaded_field_profile.locator_parameters['pitch_sign'] == -1.


@pytest.mark.parametrize('option', ['--calibration-file=other.yaml', '--calibration-zoom=3',
    '--balloon-diameter-m=.6', '--mission-context=other.json', '--width=320', '--height=240'])
def test_profile_rejects_independent_cli_overrides_before_opening_devices(tmp_path, option):
    from balloon_locator.usb_balloon_tracker import arguments
    path, _ = write_profile(tmp_path)
    with pytest.raises(SystemExit):
        arguments(['--field-profile', str(path), '--gimbal-serial', '/not/a/real/device', option])


@pytest.mark.parametrize('extra', [[], ['--allow-integrated-camera'], ['--photo-test'], ['--target', 'black-round']])
def test_profile_cannot_mix_camera_sources_or_photo_assumptions(tmp_path, extra):
    from balloon_locator.usb_balloon_tracker import arguments
    path, _ = write_profile(tmp_path)
    args = ['--field-profile', str(path)]
    if extra:
        args += ['--gimbal-serial', '/not/a/real/device'] + extra
    with pytest.raises(SystemExit):
        arguments(args)


def test_composed_usb_topics_reach_existing_ukf_without_second_capture_or_detector(tmp_path, monkeypatch):
    import time
    from types import SimpleNamespace
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter
    from rclpy.time import Time
    from geometry_msgs.msg import Vector3Stamped
    from std_msgs.msg import Float32
    from vision_msgs.msg import Detection2D, Detection2DArray
    from balloon_locator import usb_capture, usb_gimbal_control, usb_balloon_tracker
    from balloon_locator.balloon_locator_node import BalloonLocatorNode
    created=[]
    class Capture:
        status='synthetic test only'
        def __init__(self,*_,**__):created.append('capture')
        def start(self):pass
        def latest(self):return None
        def close(self):pass
    class Control:
        status='test';reason='synthetic, no hardware'
        driver=SimpleNamespace(snapshot=lambda:{'ready':False})
        def __init__(self,*_,**__):created.append('control')
        def details(self):return dict(phase='tracking',zoom=5.5,zoom_confirmed=True)
        def update(self):pass
        def submit(self,*_):pass
        def set_video_receipt(self,*_):pass
        def close(self):pass
    detector=usb_balloon_tracker.DetectionPipeline
    def counted_detector(*args,**kwargs):
        created.append('detector')
        return detector(*args,**kwargs)
    monkeypatch.setattr(usb_capture,'UsbCapture',Capture)
    monkeypatch.setattr(usb_gimbal_control,'GimbalControl',Control)
    monkeypatch.setattr(usb_balloon_tracker,'DetectionPipeline',counted_detector)
    path, document=write_profile(tmp_path)
    document['locator']['max_sigma_m']=2.
    path.write_text(json.dumps(document))
    args=usb_balloon_tracker.arguments(['--field-profile',str(path),
                                     '--gimbal-serial','/never/open','--no-view'])
    rclpy.init(args=[])
    executor=SingleThreadedExecutor()
    locator=BalloonLocatorNode(parameter_overrides=[Parameter(name,value=value)
        for name,value in args.loaded_field_profile.locator_parameters.items()])
    app=usb_balloon_tracker.UsbBalloonTracker(args,reset_locator=locator.reset_observations)
    # Publish synthetic optical observations explicitly; the absent mock camera
    # must not race them with its normal no-frame detection messages.
    for timer in app.timers:timer.cancel()
    executor.add_node(locator);executor.add_node(app)
    def spin(duration):
        deadline=time.monotonic()+duration
        while time.monotonic()<deadline:executor.spin_once(timeout_sec=.005)
    def publish_observation(diameter=12.,stamp=None):
        stamp=stamp if stamp is not None else app.get_clock().now().nanoseconds-50_000_000
        app.camera_info.publish(app.calibration.message(Time(nanoseconds=stamp).to_msg(),app.frame_id))
        for offset in (-10_000_000,10_000_000):
            pose=Vector3Stamped()
            pose.header.stamp=Time(nanoseconds=stamp+offset).to_msg()
            pose.vector.x=2.;pose.vector.y=3.;pose.vector.z=4.
            app.gimbal_attitude_pub.publish(pose)
        app.gimbal_zoom_pub.publish(Float32(data=5.5))
        msg=Detection2DArray()
        msg.header.stamp=Time(nanoseconds=stamp).to_msg();msg.header.frame_id=app.frame_id
        det=Detection2D();det.bbox.center.position.x=160.;det.bbox.center.position.y=120.
        det.bbox.size_x=det.bbox.size_y=diameter;msg.detections=[det]
        app.detections.publish(msg)
        return stamp
    try:
        spin(.2)
        for _ in range(8):
            stamp=publish_observation()
            spin(.04)
        spin(.12)
        observed=app._mission_observation
        assert observed is not None and observed['valid'] and observed['n']>=3, observed
        assert observed['pose_source']=='gimbal' and observed['ground_truth_used'] is False
        assert observed['field_profile_revision']==args.loaded_field_profile.revision
        assert observed['calibration_revision'] != observed['field_profile_revision']
        assert observed['station_offset_ned']==[0.,0.,0.]
        assert observed['zoom']==5.5 and len(observed['ned'])==3
        assert sorted(created)==['capture','control','detector']
        # A fast return to exactly the same zoom/K/profile is still a new source
        # generation. No .8-second stale timeout is needed to discard its UKF.
        app.control.details=lambda:dict(phase='tracking',zoom=5.5,zoom_confirmed=True,zoom_generation=1)
        assert app.sync_zoom_generation()
        assert locator.est.n==0 and locator.est.mean is None and locator.est.cov is None
        assert locator.measurement is None and locator.pending is None and locator.revision is None
        assert locator.last_seen_stamp is None and not locator.att
        assert locator.info is None and not locator.info_stamps
        publish_observation(stamp=stamp)  # DDS messages already queued before reset.
        spin(.08)
        assert locator.est.n==0 and not locator.att and locator.info is None
        publish_observation(diameter=18.)
        spin(.05)
        assert locator.est.n==1 and locator.revision==observed['calibration_revision']
        assert locator.value('field_profile_revision')==observed['field_profile_revision']
        assert not app.sync_zoom_generation()  # Do not clear every callback in the same generation.
        assert locator.est.n==1
        import numpy as np
        assert np.linalg.norm(locator.est.mean)==pytest.approx(np.hypot(200.*.3/18.,.15))
    finally:
        app.close();executor.shutdown();locator.destroy_node();rclpy.shutdown()
