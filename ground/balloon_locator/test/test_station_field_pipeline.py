"""Synthetic camera/pose -> real USB metric gate/ROS/UKF/UI -> private Pi/FC.

No physical camera/gimbal/FC, YOLO inference, SSH host or RF modem is exercised.
Calibration/boxes and the encoded fake FC are fixtures, not measured accuracy.
"""
import copy
import gc
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5 import QtCore
from geometry_msgs.msg import Vector3Stamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.time import Time
from std_msgs.msg import Float32

from balloon_locator import station_prepare as prepare
from balloon_locator import usb_balloon_tracker, usb_capture, usb_gimbal_control
from balloon_locator.balloon_detector import Detection
from balloon_locator.balloon_locator_node import BalloonLocatorNode
from balloon_locator.field_trajectory import sample_fc
from balloon_locator.hardware_ui import CONNECTION_CHECKS, StationDashboard
from balloon_locator.ros_utils import bgr_to_image
from balloon_locator.station_execution import ExecutionClient
from jol_perception.observation_path import sample_plan
from test_field_execution import inputs
from test_field_profile import write_profile
from test_hardware_ui import pump_until, screen
import test_station_ground as ground_tests
from test_station_execution_transport import M
from test_station_prepare_transport import (
    assert_cleared, assert_no_flight, isolated_environment, transport)


@pytest.fixture
def field_observer(screen, monkeypatch, tmp_path):
    # Collect earlier Qt/ROS test cycles before starting the wall-clock PTY peer.
    gc.collect()
    state = SimpleNamespace(app=None, locator=None, timer=None, executor=None,
                            video=True, sequence=0, created=[], errors=[])

    class Capture:
        status = 'streaming'
        def __init__(self, *_, **__): state.created.append('capture')
        def start(self): pass
        def latest(self): return None
        def close(self): pass

    class Control:
        status, reason = 'test', 'synthetic pose and lock, no device'
        driver = SimpleNamespace(snapshot=lambda: {'ready': False})
        def __init__(self, *_, **__): state.created.append('control')
        def details(self):
            return dict(phase='locked', lock_requested=True, zoom=5.5,
                        zoom_confirmed=True, zoom_generation=0)
        def update(self): pass
        def submit(self, *_): pass
        def set_video_receipt(self, *_): pass
        def close(self): pass

    monkeypatch.setattr(usb_capture, 'UsbCapture', Capture)
    monkeypatch.setattr(usb_gimbal_control, 'GimbalControl', Control)

    # The persistent test relay reads its configuration once, before the UI starts.
    path, document = write_profile(tmp_path)
    document['mission_context']['home_world'] = [3., 0., -1.]
    document['mission_context']['plan_options']['standoff'] = 3.
    document['locator'].update(min_samples=30, max_sigma_m=2.)
    path.write_text(json.dumps(document))
    args = usb_balloon_tracker.arguments(['--field-profile', str(path),
        '--gimbal-serial', '/never/open', '--no-view', '--track-grace-sec', '0'])
    state.profile = args.loaded_field_profile

    def start(node):
        state.locator = BalloonLocatorNode(parameter_overrides=[Parameter(name, value=value)
            for name, value in args.loaded_field_profile.locator_parameters.items()])
        state.app = app = usb_balloon_tracker.UsbBalloonTracker(args,
            reset_locator=state.locator.reset_observations)
        for timer in app.timers:
            timer.cancel()
        state.executor = executor = SingleThreadedExecutor()
        for member in (node, state.locator, app):
            executor.add_node(member)
        image = np.zeros((240, 320, 3), np.uint8)
        detection = Detection(160., 120., 8., .95, .95, (156., 116., 8., 8.))
        next_frame = [0.]

        def tick():
            try:
                if state.video and time.monotonic() >= next_frame[0]:
                    next_frame[0] = time.monotonic() + .06
                    state.sequence += 1
                    stamp = app.get_clock().now().nanoseconds - 50_000_000
                    message_stamp = Time(nanoseconds=stamp).to_msg()
                    app.camera_info.publish(app.calibration.message(message_stamp, app.frame_id))
                    app.raw.publish(bgr_to_image(image, message_stamp, app.frame_id))
                    for offset in (-10_000_000, 10_000_000):
                        pose = Vector3Stamped()
                        pose.header.stamp = Time(nanoseconds=stamp+offset).to_msg()
                        pose.vector.x, pose.vector.y, pose.vector.z = 2., -17., 4.
                        app.gimbal_attitude_pub.publish(pose)
                    app.gimbal_zoom_pub.publish(Float32(data=5.5))
                    frame = usb_capture.CapturedFrame(image, state.sequence,
                        time.monotonic()-.05, stamp, (320, 240))
                    app.apply_detection(frame, image, ([detection], None, [], {}))
                for _ in range(12):
                    executor.spin_once(timeout_sec=0.)
            except BaseException as error:
                state.errors.append(error)
                state.timer.stop()

        state.timer = QtCore.QTimer()
        state.timer.timeout.connect(tick)
        state.timer.start(10)
        try:
            pump_until(lambda: state.errors or (node.current_usb_status().get('mission', {}).get(
                'geometry_ready') is True), timeout=8.)
        except AssertionError:
            pytest.fail(repr(dict(mission=app.mission, observation=app._mission_observation,
                                 position=app.position, errors=state.errors)))
        assert not state.errors, state.errors
        observed = app._mission_observation
        assert observed['n'] >= 30 and observed['valid']
        assert observed['ground_truth_used'] is False and observed['pose_source'] == 'gimbal'
        assert np.linalg.norm(observed['ned']) == pytest.approx(np.hypot(7.5, .15), rel=.01)
        assert app._metric_frame_stamps and app.position.valid
        assert app.mission['home_source'] == 'manual_user'
        assert app.mission['path']['home'] == [3., 0., -1.]
        assert app.mission['command_ready'] is False and app.mission['actual_sent'] is False
        state.fixed_mission = copy.deepcopy(app.mission)
        return node.current_usb_status()

    state.start = start
    try:
        yield state
    finally:
        del state.start
        if state.timer is not None:
            state.timer.stop()
            state.timer.timeout.disconnect()
        if state.executor is not None:
            state.executor.shutdown()
        if state.app is not None:
            state.app.close()
        if state.locator is not None:
            state.locator.destroy_node()


@pytest.fixture
def prepare_source(field_observer):
    return field_observer.start


def test_observed_fixed_path_reaches_pi_hold_and_camera_loss_cancels(transport, field_observer):
    node, window, _, bridge, rows, wait = transport
    app, frozen = field_observer.app, field_observer.fixed_mission
    request = window._prepare_binding['request']
    assert window.prepare.result['plan_sha256'] == prepare.digest(request)
    assert request['target_source'] == 'usb_ukf'
    assert request['target_world'] == frozen['target_world']
    assert request['target_stamp_sec'] == frozen['measurement_stamp']
    assert app.mission['path'] == frozen['path']  # New observations did not replan.
    assert app._mission_observation['measurement_stamp'] > frozen['measurement_stamp']
    for row in frozen['path']['samples'][::20]:
        decoded = sample_plan(request['plan'], row['time_s'])
        for field in ('position', 'velocity', 'acceleration', 'jerk'):
            assert decoded[field] == pytest.approx(row[field], abs=1e-10)
    assert field_observer.created == ['capture', 'control']

    field_observer.video = False
    app.last_status_time = 0.
    app.process()  # The real no-frame path publishes loss; no UI status is injected.
    wait(lambda: node.current_usb_status().get('video') == 'waiting')
    window.refresh()
    wait(lambda: not window.prepare.running)
    assert window.prepare.release['remote_cleared'] is True
    assert_cleared(rows, 'cancelled')
    assert_no_flight(window, bridge)
    assert not field_observer.errors


@pytest.mark.parametrize('ending', ['video_loss', 'nominal'])
def test_observed_path_ui_manual_start_and_land(
        screen, field_observer, inputs, monkeypatch, tmp_path, ending):
    """Synthetic optics/5.5x/profile -> real UKF/UI/executor, only private FC IO."""
    # Delay the existing encoded FC until the ground runner starts: no unread
    # PTY telemetry accumulates while ROS gathers its first valid coordinates.
    start_peer = threading.Event()

    class DelayedFC(ground_tests.SerialFC):
        point_count_at_land = land_received_at = None

        def handle(self, message):
            if (self.point_count_at_land is None and message.get_type() == 'COMMAND_LONG'
                    and message.command == M.MAV_CMD_DO_SET_MODE
                    and (int(message.param2), int(message.param3)) == (4, 6)):
                # Observe the first decoded LAND before its ACK/side effects;
                # later UI status latency cannot hide subsequent PVA packets.
                self.point_count_at_land = len(self.points)
                self.land_received_at = time.monotonic()
            super().handle(message)

        def run(self):
            while not start_peer.wait(.02):
                if self.stopped.is_set():
                    return
            super().run()

    monkeypatch.setattr(ground_tests, 'SerialFC', DelayedFC)
    rig_owner = ground_tests.ground_rig.__wrapped__(inputs, tmp_path, field_profile=field_observer.profile)
    rig = next(rig_owner)
    peer, window, pulse = rig['peer'], None, QtCore.QTimer()
    try:
        node, initial_window = screen()
        initial_window.close()
        window = StationDashboard(node, start_timer=False,
            execution_config=rig['config_path'], execution_command=rig['command'])
        execution = window.execution
        environment = QtCore.QProcessEnvironment()
        for key, value in rig['environment'].items():
            environment.insert(key, value)
        execution.process.setProcessEnvironment(environment)
        execution.process.started.connect(start_peer.set)
        window.show()
        pulse.timeout.connect(window.refresh)
        pulse.start(100)
        assert not window.start_prepare()  # No source, no path, no subprocess.
        assert not execution.running and not start_peer.is_set()
        assert not window.static_buttons['static_launch'].isEnabled()

        field_observer.start(node)
        app, frozen = field_observer.app, field_observer.fixed_mission
        config = json.loads(Path(rig['config_path']).read_text())
        assert config['field_profile_revision'] == frozen['field_profile_revision']
        assert config['reference']['origin_world'] == frozen['path']['home']
        assert config['reference']['north_yaw_world_rad'] == app.mission_context['ned_reference']['north_yaw_world_rad']
        window.refresh()
        assert window.field_path.planned == [row['position'] for row in frozen['path']['samples']]
        assert window.field_path.target == frozen['target_world']
        assert node.display_image() is not None
        window.prepare_button.click()
        pump_until(execution.ready, timeout=12.)
        assert execution.config_hash == ground_tests.ground.config_digest(config)
        request = window._execution_binding['request']
        expected_hash = prepare.digest(request)
        assert request['target_world'] == frozen['target_world']
        assert request['target_stamp_sec'] == frozen['measurement_stamp']
        assert request['target_source'] == 'usb_ukf'
        for row in frozen['path']['samples'][::20]:
            decoded = sample_plan(request['plan'], row['time_s'])
            for field in ('position', 'velocity', 'acceleration', 'jerk'):
                assert decoded[field] == pytest.approx(row[field], abs=1e-10)
        assert execution.expected_hash == expected_hash
        assert not peer.armed and not execution.start_sent
        assert not window._execution_ready()  # No preflight evidence yet.
        window.command('static_launch')
        assert not execution.start_sent

        # Only preflight observations are synthetic here. The source, metric
        # validity, pose/zoom binding and coordinate ages are actual app output.
        now = time.monotonic()
        window.preflight.connection_ready = True
        window.preflight.checked_config_hash = execution.config_hash
        window.preflight.completed_at = now
        window.preflight.results = {key: dict(state='pass', checked_at=now,
            detail='private mock transport; synthetic field profile') for key in CONNECTION_CHECKS}
        pid = int(rig['pidfile'].read_text())
        assert ground_tests.process_alive(pid) and os.getsid(pid) == pid
        phases, phase_rows, finished = set(), [], []

        def observe_phase():
            status = execution.status
            if status and (not phase_rows or status['phase'] != phase_rows[-1]['phase']):
                phase_rows.append(dict(status))
                phases.add(status['phase'])

        execution.changed.connect(observe_phase)
        execution.process.finished.connect(lambda code, status: finished.append(dict(
            code=code, normal=status == QtCore.QProcess.NormalExit,
            can_exit=execution.exit_confirmed, armed=peer.armed, landed=peer.landed,
            completed_age=time.monotonic()-execution.completed_at)))
        stop_reasons, stop_states, original_stop = [], [], execution.stop

        def observe_stop(*args, **kwargs):
            stop_reasons.append(args[0] if args else kwargs.get('detail'))
            stop_states.append(dict(status=execution.status, exit_confirmed=execution.exit_confirmed,
                running=execution.running, received_age=(time.monotonic()-execution.received_at
                    if execution.received_at is not None else None)))
            return original_stop(*args, **kwargs)

        monkeypatch.setattr(execution, 'stop', observe_stop)
        # Check the button and the current observation immediately before a single click.
        button = window.static_buttons['static_launch']
        pump_until(lambda: field_observer.errors or (button.isEnabled() and window._execution_ready()), timeout=3.)
        assert not field_observer.errors, field_observer.errors
        evidence = window._execution_observation()
        assert evidence and evidence[0]['ground_truth_used'] is False
        assert evidence[0]['measurement_stamp'] >= frozen['measurement_stamp']
        started_at = time.monotonic()
        button.click()
        # Encoder startup and the second observation check run asynchronously.
        assert window._launch_recording_pending or execution.start_sent, execution.detail
        pump_until(lambda: not window._launch_recording_pending, timeout=4.)
        assert execution.start_sent, (execution.detail, node.video_recorder.error,
            node.current_usb_status().get('coordinate_reason'), tuple(stop_reasons))
        # Save the last live status before window cleanup requests its own stop.
        def tracking():
            return peer.armed and not peer.landed and len(peer.points) > 60 and 'tracking' in phases

        try:
            pump_until(lambda: tracking() or finished or peer.land_requested.is_set(), timeout=6.)
            assert tracking() and not execution.stop_requested and not peer.land_requested.is_set()
        except AssertionError as exc:
            raise AssertionError(dict(phases=[(r['phase'], r.get('reason')) for r in phase_rows],
                armed=peer.armed, landed=peer.landed, points=len(peer.points),
                land_request=peer.land_requested.is_set(), errors=list(peer.errors),
                detail=execution.detail, stops=list(stop_reasons), finished=list(finished))) from exc
        assert not window.static_buttons['static_launch'].isEnabled()
        assert app.mission['path'] == frozen['path']
        assert execution.expected_hash == expected_hash
        assert window._execution_binding['request'] == request
        assert execution.status['phase'] == 'tracking'
        arrival_error = return_error = None
        if ending == 'video_loss':
            field_observer.video = False
            app.last_status_time = 0.
            app.process()  # Real no-frame path; no direct UI/UKF status injection.
            pump_until(lambda: node.current_usb_status().get('video') == 'waiting')
            window.refresh()
            assert window._execution_observation() is None
            assert not window._execution_ready()
            assert not window.static_buttons['static_launch'].isEnabled()
            pump_until(lambda: execution.stop_requested and peer.land_requested.is_set(), timeout=4.)
            assert stop_reasons[0] == '세션·교정·관측 락 또는 경로 변경 · Pi 정지 요청'
        else:
            # Keep real wall clocks, the original accepted target stamp/limits,
            # and continuous synthetic camera observations throughout the route.
            pump_until(peer.land_requested.is_set, timeout=request['plan']['duration_s']+120.)
            pump_until(lambda: 'stopping' in phases, timeout=2.)
            assert not stop_reasons and not execution.stop_requested, (stop_reasons, stop_states)
            route_phases = [row['phase'] for row in phase_rows if row['phase'] != 'prepared']
            assert route_phases == ['arming', 'tracking', 'braking', 'returning', 'stopping'], [
                (row['phase'], row.get('reason')) for row in phase_rows]
            braking = next(row for row in phase_rows if row['phase'] == 'braking')
            landing = next(row for row in phase_rows if row['phase'] == 'stopping')
            assert landing['reason'] == 'return_home_arrived'[:16]
            assert braking['position_valid'] and landing['position_valid']
            # Geometry-only mock epoch; production bound its own received FC epoch.
            reference = dict(inputs[1], **config['reference'])
            endpoint = sample_fc(request['plan'], request['plan']['duration_s'], reference)['position']
            arrival_error = float(np.linalg.norm(np.asarray(braking['position_ned'])-endpoint))
            assert arrival_error <= config['limits']['arrival_tolerance_m']+.002
            # The mock origin is launch home: return at its XY, retaining height
            # or ascending to home+3 m before native LAND, never balloon contact.
            return_ned = [0., 0., min(endpoint[2], -3.)]
            return_error = float(np.linalg.norm(np.asarray(landing['position_ned'])-return_ned))
            assert return_error <= .102  # 0.1 m return-XY gate plus wire rounding.
        assert ground_tests.process_alive(pid) and peer.armed and not peer.landed
        assert not execution.exit_confirmed
        point_count_at_land = peer.point_count_at_land
        assert type(point_count_at_land) is int
        land_ack = time.monotonic()
        pump_until(lambda: time.monotonic()-land_ack >= .3)
        assert execution.running and not execution.exit_confirmed
        assert len(peer.points) == point_count_at_land
        peer.allow_landing.set()
        pump_until(lambda: bool(finished), timeout=8.)
        assert finished == [dict(code=0, normal=True, can_exit=True, armed=False,
                                 landed=True, completed_age=pytest.approx(0., abs=.1))]
        assert not execution.running and execution.exit_confirmed
        assert phase_rows[-1]['phase'] == ('completed' if ending == 'nominal' else 'cancelled')
        # The observation process exits. The same relay must release the old
        # session and answer a new config-bound hello on the private PTY.
        assert ground_tests.process_alive(pid)
        with prepare.preflight.open_radio(rig['local_radio'], config['radio']['baud']) as radio:
            assert execution.nonce != ground_tests.NONCE
            client = ExecutionClient(radio, ground_tests.NONCE, timeout=.4)
            def released():
                try:
                    return client.open(execution.config_hash)['ok']
                except prepare.RemoteRejection as error:
                    if 'busy' not in str(error):
                        raise
                    return False
            ground_tests.until(released, timeout=5.)
        assert ground_tests.process_alive(pid) and not peer.armed and peer.landed
        assert execution.expected_hash == expected_hash
        assert prepare.digest(window._execution_binding['request']) == expected_hash
        assert window._execution_binding['request']['target_stamp_sec'] == frozen['measurement_stamp']
        assert app.mission['path'] == frozen['path']
        assert not peer.errors and not field_observer.errors
        assert all(point.coordinate_frame == M.MAV_FRAME_LOCAL_NED
            and point.type_mask == 3072 and np.isfinite(
            [point.x, point.y, point.z, point.vx, point.vy, point.vz,
             point.afx, point.afy, point.afz]).all() for point in peer.points)
        if ending == 'nominal':
            assert not stop_reasons and not execution.stop_requested, (stop_reasons, stop_states)
        assert len(peer.points) == point_count_at_land
        print('FIELD_UI_PIPELINE '+json.dumps(dict(ending=ending,
            elapsed_s=time.monotonic()-started_at, plan_duration_s=request['plan']['duration_s'],
            phases=[row['phase'] for row in phase_rows], pva_count=len(peer.points),
            pva_at_land=point_count_at_land, land_received_s=peer.land_received_at-started_at,
            pva_after_land=len(peer.points)-point_count_at_land,
            mock_endpoint_error_m=arrival_error, mock_return_error_m=return_error,
            final_phase=phase_rows[-1]['phase'], service_alive=ground_tests.process_alive(pid))))
    finally:
        pulse.stop()
        peer.allow_landing.set()
        if window is not None:
            window.close()
            window.execution.shutdown_after_event_loop()
            window.close()
            window.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(window, QtCore.QEvent.DeferredDelete)
        # Stop the owned peer before draining its own slave, including failure
        # cleanup when the detached service no longer reads its FC channel.
        peer.stopped.set()
        slave = rig_owner.gi_frame.f_locals['pairs'][0][1]
        blocking = os.get_blocking(slave)
        os.set_blocking(slave, False)
        try:
            deadline = time.monotonic()+2.
            while peer.thread.is_alive() and time.monotonic() < deadline:
                try:
                    os.read(slave, 8192)
                except BlockingIOError:
                    pass
                peer.thread.join(.01)
        finally:
            os.set_blocking(slave, blocking)
            rig_owner.close()
