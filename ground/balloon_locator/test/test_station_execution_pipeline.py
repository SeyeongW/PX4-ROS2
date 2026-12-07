"""Real Qt buttons → local mock SSH → RF PTYs → fake FC; no flight physics."""
from copy import deepcopy
import json
import os
import time

import pytest
import rclpy
from PyQt5 import QtCore, QtWidgets
from std_msgs.msg import String

from balloon_locator.hardware_ui import CONNECTION_CHECKS, StationDashboard, StationNode
from balloon_locator.station_execution import load_config
from balloon_locator.station_prepare import digest
from jol_perception.observation_path import sample_plan
from test_field_execution import inputs
from test_hardware_ui import fixed_local_path, frame, pump_until
from test_station_ground import ground_rig, process_alive
from test_station_execution_ui import observe_locked_target
from test_usb_gimbal_control import owner, serial_session, enter_lock_zoom, centered_frames, observation


@pytest.mark.parametrize('ending', ['button', 'close', 'reacquire', 'zoom_loss', 'drift_start',
                                    'drift_runtime', 'ukf_loss'])
def test_dashboard_path_start_and_stop_reaches_detached_fc_loop(ground_rig, serial_session, ending):
    rig = ground_rig
    gate, client = serial_session  # Actual gimbal state machine, fake serial only.
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rclpy.init(args=[])
    node = StationNode('usb')
    window = StationDashboard(node, start_timer=False, execution_config=rig['config_path'],
                              execution_command=rig['command'])
    pulse = QtCore.QTimer()
    try:
        environment = QtCore.QProcessEnvironment()
        for key, value in rig['environment'].items():
            environment.insert(key, value)
        window.execution.process.setProcessEnvironment(environment)
        request = rig['request']
        plan = deepcopy(request['plan'])
        plan['samples'] = [dict(time_s=t, position=sample_plan(plan, t)['position'])
                           for t in [plan['duration_s'] * i / 40 for i in range(41)]]
        packet = fixed_local_path(node, state='preview_only', path=plan,
            target_world=request['target_world'], measurement_stamp=request['target_stamp_sec'],
            field_profile_revision=request['field_profile_revision'])
        packet.update(field_profile_revision=request['field_profile_revision'],
                      field_calibration_valid=True, result_age_sec=.05)
        # Cold Qt startup can outlive the fixture's initial attitude sample.
        # Supply fresh fake telemetry before the helper supplies camera frames.
        client.state['monotonic'] = time.monotonic()
        gate._sync_serial_attitude()
        enter_lock_zoom(gate, client)
        camera = dict(detected=True, ukf_valid=True, lateral=0.)

        def feed():
            # Explicit synthetic camera and preflight observations. No network
            # or physical camera assertion is made by this integration test.
            client.state['monotonic'] = time.monotonic()
            gate._sync_serial_attitude()
            if camera['detected']:
                centered_frames(gate, count=1)
            else:
                gate.submit(observation(gate, empty=True))
            packet['gimbal_control'] = gate.details()
            packet.update(target_confirmed=camera['detected'], coordinate_valid=camera['detected'])
            target = request['target_world']
            observe_locked_target(node, packet, valid=camera['detected'] and camera['ukf_valid'],
                                  ned=[target[0], -target[1]-camera['lateral'], -target[2]])
            node.receive_usb_status(String(data=json.dumps(packet)))
            node.receive_image(frame(node))
            window.refresh()

        now = time.monotonic()
        window.preflight.connection_ready = True
        window.preflight.checked_config_hash = digest(load_config(rig['config_path']))
        window.preflight.completed_at = now
        window.preflight.results = {key: dict(state='pass', checked_at=now, detail='synthetic')
                                    for key in CONNECTION_CHECKS}
        pulse.timeout.connect(feed)
        pulse.start(100)
        feed()
        window.show()
        app.processEvents()
        assert len(window.field_path.planned) == 41
        assert not window.static_buttons['static_launch'].isEnabled()
        window.prepare_button.click()
        pump_until(lambda: window.static_buttons['static_launch'].isEnabled(), timeout=12.)
        assert window.execution.ready(), window.execution.detail
        assert not rig['peer'].armed
        pid = int(rig['pidfile'].read_text())
        assert process_alive(pid) and os.getsid(pid) == pid
        if ending == 'drift_start':
            binding = deepcopy(window._execution_binding)
            plan_hash = window.execution.expected_hash
            camera['lateral'] = 1.2
            feed()
            # A direct callback rechecks the observation, even if the button
            # was enabled one refresh earlier. No START reaches the Pi.
            window.command('static_launch')
            until = time.monotonic()+.4
            pump_until(lambda: time.monotonic() >= until)
            assert not window.execution.start_sent and not rig['peer'].armed
            assert not window.static_buttons['static_launch'].isEnabled()
            assert not window.execution.stop_requested
            assert window._current_prepare_binding() == binding
            camera['lateral'] = .5
            feed()
            assert window.static_buttons['static_launch'].isEnabled()
            assert window._current_prepare_binding() == binding
            assert window.execution.expected_hash == plan_hash
        window.static_buttons['static_launch'].click()
        pump_until(lambda: rig['peer'].armed and not rig['peer'].landed, timeout=6.)
        assert window.execution.start_sent
        assert not window.static_buttons['static_launch'].isEnabled()
        pump_until(lambda: len(rig['peer'].points) > 60, timeout=3.)
        if ending in ('reacquire', 'zoom_loss'):
            binding = deepcopy(window._execution_binding)
            plan_hash = window.execution.expected_hash
            point_count = len(rig['peer'].points)
            pulse.stop()
            for lateral in (.5, -.5, .2, -.2):
                camera['lateral'] = lateral
                feed()
                until = time.monotonic()+.1
                pump_until(lambda: time.monotonic() >= until)
                assert window._current_prepare_binding() == binding
                assert window.execution.expected_hash == plan_hash
                assert not window.execution.stop_requested
            assert len(rig['peer'].points) > point_count+5
            camera['detected'] = False
            feed()
            lost_at = time.monotonic()
            pump_until(lambda: time.monotonic()-lost_at >= .2)
            if ending == 'reacquire':
                camera['detected'] = True
                for index in range(3):
                    feed()
                    assert gate.phase == ('reacquiring' if index < 2 else 'locked')
                    assert window._current_prepare_binding() == binding
                    assert window.execution.expected_hash == plan_hash
                    assert not window.execution.stop_requested
                    assert not rig['peer'].land_requested.is_set()
                pulse.start(100)
                pump_until(lambda: len(rig['peer'].points) > point_count+20, timeout=2.)
                window.static_buttons['static_abort'].click()
            else:
                # UKF measurement age and the gimbal's last-seen deadline are
                # distinct. Either may request STOP first; verify both limits.
                pulse.start(100)
                pump_until(lambda: time.monotonic()-gate._last_seen >= 1.8, timeout=2.)
                assert 1.8 <= time.monotonic()-gate._last_seen < 2.
                assert not window.execution.stop_requested
                assert gate.zoom_generation == binding['zoom_generation']
                pump_until(lambda: window.execution.stop_requested, timeout=3.)
                pump_until(lambda: client.zooms[-1] == 3., timeout=1.)
                assert time.monotonic()-gate._last_seen >= 2.
                assert gate.zoom_generation != binding['zoom_generation']
                assert window.execution.expected_hash == plan_hash
        elif ending in ('drift_runtime', 'ukf_loss'):
            binding = deepcopy(window._execution_binding)
            plan_hash = window.execution.expected_hash
            point_count = len(rig['peer'].points)
            if ending == 'drift_runtime':
                # A single distant measurement must not cancel a flight. A
                # subsequent matching observation ends that disagreement.
                pulse.stop()
                camera['lateral'] = 1.2
                feed()
                until = time.monotonic()+.2
                pump_until(lambda: time.monotonic() >= until)
                window.refresh()
                assert not window.execution.stop_requested
                camera['lateral'] = .5
                feed()
                pulse.start(100)
                until = time.monotonic()+.55
                pump_until(lambda: time.monotonic() >= until)
                assert not window.execution.stop_requested
                assert not rig['peer'].land_requested.is_set()
                assert len(rig['peer'].points) > point_count+10
                camera['lateral'] = 1.2
                divergent_at = time.monotonic()
                feed()
                # The running feed now supplies distinct fresh UKF samples.
                pump_until(lambda: window.execution.stop_requested, timeout=1.4)
                assert time.monotonic()-divergent_at >= .5
            else:
                # Optical detection and 5.5x tracking remain good; UKF alone
                # becomes invalid. Repeated invalid packets cannot renew the
                # last matching measurement's 2 s recovery budget.
                feed()
                observed, received = node.coordinate_packets['observation']
                received_age = time.monotonic()-received*1e-9+observed['measurement_wall_age']
                measurement_age = node.get_clock().now().nanoseconds*1e-9-observed['measurement_stamp']
                matching_at = time.monotonic()-max(received_age, measurement_age)
                camera['ukf_valid'] = False
                feed()
                pump_until(lambda: time.monotonic()-matching_at >= 1.8, timeout=2.)
                assert not window.execution.stop_requested
                assert not rig['peer'].land_requested.is_set()
                assert len(rig['peer'].points) > point_count+10
                pump_until(lambda: window.execution.stop_requested, timeout=1.)
                assert 2. <= time.monotonic()-matching_at < 2.4
            assert gate.phase == 'locked'
            assert client.zooms[-1] == 5.5
            assert gate.zoom_generation == binding['zoom_generation']
            assert window._current_prepare_binding() == binding
            assert window.execution.expected_hash == plan_hash
        elif ending in ('button', 'drift_start'):
            window.static_buttons['static_abort'].click()
        else:
            window.close()
        pump_until(rig['peer'].land_requested.is_set, timeout=4.)
        assert process_alive(pid), 'LAND ACK must not finish the Pi service'
        assert rig['peer'].armed and not rig['peer'].landed
        assert not window.execution.exit_confirmed
        rig['peer'].allow_landing.set()
        pump_until(lambda: not window.execution.running, timeout=8.)
        assert window.execution.exit_confirmed, window.execution.detail
        assert not rig['peer'].armed and rig['peer'].landed
        assert process_alive(pid), 'persistent relay must survive session completion'
        assert not rig['peer'].errors
    finally:
        pulse.stop()
        rig['peer'].allow_landing.set()
        window.close()
        window.execution.shutdown_after_event_loop()
        window.close()
        node.destroy_node()
        rclpy.shutdown()
