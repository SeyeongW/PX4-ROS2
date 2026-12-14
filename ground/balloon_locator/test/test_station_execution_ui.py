"""Opt-in UI execution with synthetic JSONL peers; no SSH, serial or flight."""
import json
import sys
import time

import pytest
import rclpy
from PyQt5 import QtWidgets
from std_msgs.msg import String

from balloon_locator.hardware_ui import CONNECTION_CHECKS, StationDashboard, StationNode, arguments
from balloon_locator.station_execution import load_config
from balloon_locator.station_prepare import digest
from test_field_execution import inputs
from test_hardware_ui import FakeLaunchVideo, fixed_local_path, frame, pump_until
from test_station_execution_transport import config_for


NONCE = '0123456789abcdef'
APPROVAL = 'a' * 64


def observe_locked_target(node, packet, **changes):
    """Synthetic locator evidence, distinct from the immutable plan stamp."""
    now = node.get_clock().now().nanoseconds * 1e-9
    observation = dict(stamp=now, measurement_stamp=now-.05, measurement_wall_age=.05,
        valid=True, calibration_valid=True, frame_id='local_ned', pose_source='gimbal',
        station_offset_ned=[0., 0., 0.], zoom=5.5, ground_truth_used=False,
        ned=list(packet['mission']['target_ned']),
        calibration_revision=packet['mission']['calibration_revision'],
        field_profile_revision=packet['field_profile_revision'])
    observation.update(changes)
    node.receive_coordinate_status('observation', String(data=json.dumps(observation)))
    return observation


@pytest.fixture
def execution_screen(tmp_path, inputs, monkeypatch):
    from balloon_locator import hardware_ui
    class PreparedVideo(FakeLaunchVideo):
        def start(self, *args, **kwargs):
            result = super().start(*args, **kwargs)
            self.prepared = result
            return result
    monkeypatch.setattr(hardware_ui, 'StationVideoRecorder', PreparedVideo)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    rclpy.init(args=[])
    config = config_for(inputs)
    config['field_profile_revision'] = 'field-test'
    path = tmp_path / 'execution.json'
    path.write_text(json.dumps(config))
    node = StationNode('usb')
    window = StationDashboard(node, start_timer=False, execution_config=str(path))
    window.directory_input.setText(str(tmp_path / 'recordings'))
    window.show()
    app.processEvents()
    packet = fixed_local_path(node)
    packet['field_calibration_valid'] = True
    packet.update(target_confirmed=True, coordinate_valid=True, result_age_sec=.05)
    packet['gimbal_control'].update(zoom=5.5, zoom_confirmed=True)
    node.receive_usb_status(String(data=json.dumps(packet)))
    observe_locked_target(node, packet)
    node.receive_image(frame(node))
    now = time.monotonic()
    window.preflight.connection_ready = True
    window.preflight.checked_config_hash = digest(load_config(path))
    window.preflight.completed_at = now
    window.preflight.results = {key: dict(state='pass', checked_at=now, detail='synthetic peer')
                                for key in CONNECTION_CHECKS}
    yield node, window, packet, path, tmp_path
    window.close()
    pump_until(lambda: not window.execution.running, 5.)
    node.destroy_node()
    rclpy.shutdown()


def fake_runner(window, directory, *, finish=True):
    """Keep a real local subprocess open; tests inject synthetic status packets."""
    commands = directory / 'commands.jsonl'
    program = f'''import json,sys,time
request = json.loads(sys.stdin.readline())
for line in sys.stdin:
 with open({str(commands)!r}, 'a') as stream: stream.write(line)
 if json.loads(line)['action'] == 'cancel':
  {'break' if finish else 'time.sleep(30)'}
'''
    window.execution.command = [sys.executable, '-u', '-c', program]
    assert window.start_prepare()
    pump_until(lambda: window.execution.process.state() == window.execution.process.Running)
    return commands


def staged(check, **changes):
    packet = dict(event='staged', event_seq=check.event_seq + 1, nonce=NONCE, config_sha256=check.config_hash,
                  plan_sha256=check.expected_hash, field_profile_revision=check.profile_revision)
    packet.update(changes)
    check._handle_packet(packet)


def status(check, **changes):
    packet = dict(event='execution_status', nonce=NONCE, config_sha256=check.config_hash,
        plan_sha256=check.expected_hash, field_profile_revision=check.profile_revision,
        event_seq=check.event_seq + 1, phase='prepared', can_start=True, can_exit=False,
        approval_sha256=APPROVAL, position_valid=True, position_ned=[0., 0., 0.], stop_requested=False)
    packet.update(changes)
    check._handle_packet(packet)


def ready(screen):
    node, window, packet, path, directory = screen
    commands = fake_runner(window, directory)
    staged(window.execution)
    assert not window._execution_ready()  # A receipt is never START authority.
    status(window.execution)
    observe_locked_target(node, packet)
    window.refresh()
    assert window.static_buttons['static_launch'].isEnabled()
    return commands


def test_exit_block_reason_is_visible_without_claiming_landing_or_reenabling_start(execution_screen):
    _, window, _, _, _ = execution_screen
    ready(execution_screen)
    status(window.execution, phase='stopping', can_start=False, can_exit=False,
           position_valid=False, position_ned=None, reason='FC_boot_unknown')
    window.refresh()
    assert 'FC 부팅 연속성 미확인' in window.execution.detail
    assert '종료 보류' in window.execution.detail
    assert not window.execution.exit_confirmed
    assert not window.static_buttons['static_launch'].isEnabled()
    assert not window.execution.request_start()
    check = window.execution
    check._handle_packet(dict(event='finished', event_seq=check.event_seq+1, nonce=NONCE,
        config_sha256=check.config_hash, plan_sha256=check.expected_hash,
        field_profile_revision=check.profile_revision, can_exit=False, reason='user_stop'))
    assert 'FC 부팅 연속성 미확인' in check.detail
    assert '종료 보류' in check.detail and not check.exit_confirmed


def test_default_execution_is_opt_in_and_config_schema_is_checked_before_process(execution_screen):
    _, window, _, path, _ = execution_screen
    assert arguments(['--mode', 'usb']).execution_config is None
    assert window.execution is not None
    path.write_text('{}')
    assert not window.start_prepare()
    assert not window.execution.running
    assert not window.static_buttons['static_launch'].isEnabled()


def test_opt_in_stages_without_automatic_start_then_binds_one_click_and_stop(execution_screen, monkeypatch):
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    assert not commands.exists()
    assert not node.static_action_allowed('static_launch')
    called = []
    monkeypatch.setattr(node, 'send_command', lambda *args: called.append(args))
    window.static_buttons['static_launch'].click()
    pump_until(commands.exists)
    action, = [json.loads(line) for line in commands.read_text().splitlines()]
    assert action == dict(action='start', nonce=NONCE, approval_sha256=APPROVAL)
    assert window.execution.start_sent and not window.static_buttons['static_launch'].isEnabled()
    assert called == []  # This does not call a simulator/camera START service.
    window.command('static_launch')
    assert len(commands.read_text().splitlines()) == 1
    node.usb_status = {}
    window.command('static_abort')
    pump_until(lambda: not window.execution.running)
    assert json.loads(commands.read_text().splitlines()[-1]) == dict(action='cancel')
    assert not window.execution.exit_confirmed and '미확인' in window.execution.detail


@pytest.mark.parametrize('check', list(CONNECTION_CHECKS))
def test_completed_preflight_does_not_expire_when_live_execution_is_ready(execution_screen, check):
    _, window, _, _, _ = execution_screen
    commands = ready(execution_screen)
    window.preflight.results[check]['checked_at'] -= 61.
    window.preflight.completed_at -= 61.
    window.command('static_launch')
    pump_until(commands.exists)
    assert window.execution.start_sent
    assert json.loads(commands.read_text().splitlines()[0])['action'] == 'start'


@pytest.mark.parametrize('stamp', [None, True, -1., float('nan'), float('inf'), 'future'])
def test_invalid_preflight_receipt_cannot_authorize_start(execution_screen, stamp):
    _, window, _, _, _ = execution_screen
    commands = ready(execution_screen)
    window.preflight.results['fc']['checked_at'] = time.monotonic()+1. if stamp == 'future' else stamp
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    assert not window.static_buttons['static_launch'].isEnabled()


@pytest.mark.parametrize('checked_hash', [None, '0' * 64])
def test_start_requires_preflight_for_the_execution_config(execution_screen, checked_hash):
    _, window, _, _, _ = execution_screen
    commands = ready(execution_screen)
    window.preflight.checked_config_hash = checked_hash
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    assert not window.static_buttons['static_launch'].isEnabled()


def test_radio_change_between_check_and_prepare_requires_recheck(execution_screen):
    node, window, packet, path, directory = execution_screen
    checked_hash = window.preflight.checked_config_hash
    config = json.loads(path.read_text())
    config['radio']['baud'] = 115200
    path.write_text(json.dumps(config))
    commands = fake_runner(window, directory)
    staged(window.execution)
    status(window.execution)
    observe_locked_target(node, packet)
    assert window.execution.config_hash != checked_hash
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    assert not window.static_buttons['static_launch'].isEnabled()


def test_dashboard_binds_preflight_to_the_same_config_path(execution_screen):
    _, window, _, path, _ = execution_screen
    command = window.preflight.command
    assert command[-2:] == ['--execution-config', str(path)]
    assert window.execution.config_path == str(path)


@pytest.mark.parametrize('invalid', ['stale_status', 'missing_pose', 'video', 'calibration', 'binding', 'config'])
def test_start_rechecks_observation_and_binding_at_click(execution_screen, invalid):
    node, window, packet, path, _ = execution_screen
    commands = ready(execution_screen)
    # A completed check is history; live Pi/FC and optical evidence still gate START.
    for result in window.preflight.results.values():
        result['checked_at'] -= 61.
    assert window._execution_ready()
    if invalid == 'stale_status':
        window.execution.received_at -= 2.1
    elif invalid == 'missing_pose':
        status(window.execution, position_valid=False, position_ned=None)
    elif invalid == 'video':
        node.display_image = lambda: None
    elif invalid == 'calibration':
        packet['field_calibration_valid'] = False
        node.receive_usb_status(String(data=json.dumps(packet)))
    elif invalid == 'binding':
        packet['gimbal_control']['zoom_generation'] += 1
        node.receive_usb_status(String(data=json.dumps(packet)))
    elif invalid == 'config':
        config = json.loads(path.read_text())
        config['limits']['max_speed'] += .1
        path.write_text(json.dumps(config))
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()


@pytest.mark.parametrize('missing', ['reacquiring', 'no_detection', 'prediction',
                                   'invalid_coordinate', 'aged_result', 'aged_receipt'])
def test_missing_current_measurement_blocks_start_without_replacing_fixed_path(
        execution_screen, missing):
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    binding = window._current_prepare_binding()
    if missing == 'reacquiring':
        packet['gimbal_control']['phase'] = 'reacquiring'
    elif missing == 'no_detection':
        packet['target_confirmed'] = False
    elif missing == 'prediction':
        packet.pop('target_confirmed')
    elif missing == 'invalid_coordinate':
        packet['coordinate_valid'] = False
    elif missing == 'aged_result':
        packet['result_age_sec'] = .501
    node.receive_usb_status(String(data=json.dumps(packet)))
    if missing == 'aged_receipt':
        node.usb_received -= 500_000_000
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window._current_prepare_binding() == binding
    assert not window.execution.stop_requested  # Holding a draft is not START.

    # A new confirmed measurement restores eligibility; it cannot rewrite the
    # already uploaded curve or refresh its target timestamp/hash.
    packet['gimbal_control']['phase'] = 'locked'
    packet.update(target_confirmed=True, coordinate_valid=True, result_age_sec=.05)
    node.receive_usb_status(String(data=json.dumps(packet)))
    node.receive_image(frame(node))
    observe_locked_target(node, packet)
    status(window.execution)
    window.refresh()
    assert window._execution_ready()
    assert window._current_prepare_binding() == binding


@pytest.mark.parametrize('change', ['missing', 'invalid', 'revision', 'profile', 'frame',
    'pose', 'ground_truth', 'offset', 'zoom', 'zoom_unconfirmed', 'calibration',
    'measurement_age', 'wall_age', 'receipt_age', 'overflow', 'bool_offset'])
def test_start_requires_current_locator_evidence_for_the_frozen_calibration(execution_screen, change):
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    binding = window._current_prepare_binding()
    invalid = {
        'invalid': dict(valid=False), 'revision': dict(calibration_revision='replacement'),
        'profile': dict(field_profile_revision='other'), 'frame': dict(frame_id='camera_optical'),
        'pose': dict(pose_source='tf'), 'ground_truth': dict(ground_truth_used=True),
        'offset': dict(station_offset_ned=[1., 0., 0.]), 'zoom': dict(zoom=3.),
        'calibration': dict(calibration_valid=False), 'wall_age': dict(measurement_wall_age=.501),
        'measurement_age': dict(measurement_stamp=node.get_clock().now().nanoseconds*1e-9-.501),
        'overflow': dict(measurement_wall_age=10**400),
        'bool_offset': dict(station_offset_ned=[False, 0., 0.]),
    }
    observe_locked_target(node, packet, **invalid.get(change, {}))
    if change == 'missing':
        node.coordinate_packets.clear()
    elif change == 'receipt_age':
        observed, received = node.coordinate_packets['observation']
        node.coordinate_packets['observation'] = (observed, received-500_000_000)
    elif change == 'zoom_unconfirmed':
        packet['gimbal_control']['zoom_confirmed'] = False
        node.receive_usb_status(String(data=json.dumps(packet)))
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    assert window._current_prepare_binding() == binding
    assert not window.execution.stop_requested


@pytest.mark.parametrize('changes', [dict(nonce='0'*16), dict(nonce='bad'), dict(plan_sha256='b'*64),
                                   dict(config_sha256='b'*64), dict(field_profile_revision='other')])
def test_staged_identity_mismatch_cannot_become_flight_ready(execution_screen, changes):
    _, window, _, _, directory = execution_screen
    fake_runner(window, directory)
    staged(window.execution, **changes)
    assert window.execution.stop_requested and not window._execution_ready()


@pytest.mark.parametrize('changes', [dict(nonce='b'*16), dict(plan_sha256='b'*64),
    dict(config_sha256='b'*64), dict(field_profile_revision='other'), dict(approval_sha256='bad'),
    dict(event_seq=True), dict(event_seq=0), dict(position_ned=[float('nan'), 0., 0.]),
    dict(position_valid=True, position_ned=None), dict(can_start=1)])
def test_status_identity_replay_and_malformed_fields_stop_execution(execution_screen, changes):
    _, window, _, _, _ = execution_screen
    ready(execution_screen)
    status(window.execution, **changes)
    assert window.execution.stop_requested and not window._execution_ready()


@pytest.mark.parametrize('change', ['unlock', 'stop', 'path', 'session', 'close', 'expired_status'])
def test_revocation_is_independent_of_camera_accepting_commands(execution_screen, change):
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    if change in ('unlock', 'stop'):
        node.request_command = lambda *_: False
        window.command('static_unlock' if change == 'unlock' else 'static_abort')
    elif change == 'close':
        window.close()
    elif change == 'expired_status':
        window.execution.received_at -= 2.1
        window.execution.check_status()
    else:
        if change == 'path':
            packet['mission']['measurement_stamp'] += .1
        else:
            packet['usb_session_id'] = 'replacement'
        node.receive_usb_status(String(data=json.dumps(packet)))
        window.refresh()
    pump_until(lambda: not window.execution.running)
    assert json.loads(commands.read_text().splitlines()[-1]) == dict(action='cancel')
    assert not window.execution.exit_confirmed and '미확인' in window.execution.detail


def test_radio_owners_exclude_each_other_during_execution(execution_screen):
    _, window, _, _, _ = execution_screen
    ready(execution_screen)
    window.start_connection_check()
    assert not window.preflight.running and not window.start_rehearsal() and not window.start_prepare()
    window._refresh_connection_checks()
    assert not window.check_button.isEnabled() and not window.rehearsal_button.isEnabled()
    assert window.prepare_cancel_button.isEnabled()


def test_close_reaps_only_local_runner_and_does_not_claim_landing(execution_screen):
    _, window, _, _, directory = execution_screen
    fake_runner(window, directory, finish=False)
    staged(window.execution)
    status(window.execution)
    window.execution.stop_timeout_ms = 40
    window.close()
    pump_until(lambda: not window.execution.running)
    assert not window.execution.exit_confirmed
    assert '미확인' in window.execution.detail


def test_startup_error_before_staged_keeps_cause_without_exit_approval(execution_screen):
    _, window, _, _, directory = execution_screen
    commands = fake_runner(window, directory, finish=False)
    check = window.execution
    check.stop_timeout_ms = 100
    reason = 'Pi_startup_failed: FileNotFoundError: FC serial port missing'
    check._handle_packet(dict(event='error', reason=reason, can_exit=False))
    check._handle_packet(dict(event='finished', event_seq=0, nonce=NONCE,
        config_sha256=check.config_hash, plan_sha256=check.expected_hash,
        field_profile_revision=check.profile_revision, can_exit=False, reason=reason))
    assert check.nonce is None and not check.start_sent and not check.exit_confirmed
    assert reason in check.detail and not check.request_start()
    pump_until(lambda: not check.running)
    assert reason in check.detail and '미확인' in check.detail
    if commands.exists():
        assert all(json.loads(line)['action'] == 'cancel' for line in commands.read_text().splitlines())


def test_stop_ack_is_not_landed_but_verified_terminal_status_can_confirm_exit(execution_screen):
    _, window, _, _, directory = execution_screen
    fake_runner(window, directory, finish=False)
    staged(window.execution)
    status(window.execution)
    window.execution.stop_timeout_ms = 100
    window.execution.stop()
    status(window.execution, phase='stopping', can_start=False, stop_requested=True)
    assert not window.execution.exit_confirmed
    status(window.execution, phase='cancelled', can_start=False, can_exit=True, stop_requested=True)
    assert window.execution.exit_confirmed
    window.execution._handle_packet(dict(event='finished', event_seq=window.execution.event_seq + 1, nonce=NONCE,
        config_sha256=window.execution.config_hash, plan_sha256=window.execution.expected_hash,
        field_profile_revision=window.execution.profile_revision, can_exit=True, reason='user_stop'))
    pump_until(lambda: not window.execution.running)
    assert window.execution.exit_confirmed and 'Pi 종료 조건 확인' in window.execution.detail


@pytest.mark.parametrize('ned', [None, [1., 2.], [True, 0., 0.],
    [float('nan'), 0., 0.], [10**400, 0., 0.],
    [13., -5., -8.], [12.8, -5.8, -8.], [32., -5., -8.]])
def test_changed_or_missing_coordinate_cannot_start_frozen_path(execution_screen, ned):
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    binding = window._current_prepare_binding()
    observe_locked_target(node, packet, ned=ned)
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    assert not window.static_buttons['static_launch'].isEnabled()
    assert window._current_prepare_binding() == binding
    assert not window.execution.stop_requested
    # Original target and timestamp remain frozen; a fresh matching observation
    # restores START eligibility without rebuilding the staged trajectory.
    observe_locked_target(node, packet)
    window.refresh()
    assert window._execution_ready()
    assert window._current_prepare_binding() == binding


@pytest.mark.parametrize('offset', [-.5, .5, .999])
def test_start_uses_camera_ned_within_existing_one_metre_boundary(execution_screen, offset):
    node, window, packet, _, _ = execution_screen
    ready(execution_screen)
    binding = window._current_prepare_binding()
    target = packet['mission']['target_ned']
    observe_locked_target(node, packet, ned=[target[0]+offset, *target[1:]])
    window.refresh()
    assert window._execution_ready()
    assert window._current_prepare_binding() == binding
    assert target != packet['mission']['target_world']  # Do not compare NED to z-up.


def test_frozen_camera_ned_cannot_be_replaced_to_hide_target_drift(execution_screen):
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    packet['mission']['target_ned'][0] += 20.
    node.receive_usb_status(String(data=json.dumps(packet)))
    observe_locked_target(node, packet)
    window.command('static_launch')
    assert not window.execution.start_sent and not commands.exists()
    window._validate_prepare_binding()
    assert window.execution.stop_requested


@pytest.mark.parametrize('target', ['missing', [float('nan'), 0., 0.], [True, 0., 0.]])
def test_missing_or_invalid_frozen_camera_ned_cannot_prepare(execution_screen, target):
    node, window, packet, _, _ = execution_screen
    # If the guard regresses, only a local no-op can run; never default SSH.
    window.execution.command = [sys.executable, '-c', 'pass']
    if target == 'missing':
        packet['mission'].pop('target_ned')
    else:
        packet['mission']['target_ned'] = target
    node.receive_usb_status(String(data=json.dumps(packet)))
    assert window._current_prepare_binding() is None
    assert not window.start_prepare()
    assert not window.execution.running


@pytest.fixture
def active_execution(execution_screen, monkeypatch, request):
    """Real dashboard/START callback with a deterministic local evidence clock."""
    from types import SimpleNamespace
    from balloon_locator import hardware_ui, camera_display, station_execution_ui
    from jol_perception import experiment_ui
    node, window, packet, _, _ = execution_screen
    commands = ready(execution_screen)
    mono = time.monotonic()
    ros_ns = node.get_clock().now().nanoseconds
    elapsed = [0.]
    clock = SimpleNamespace(monotonic=lambda: mono+elapsed[0],
                            monotonic_ns=lambda: round((mono+elapsed[0])*1e9))
    with monkeypatch.context() as patch:
        for module in (hardware_ui, camera_display, station_execution_ui, experiment_ui):
            patch.setattr(module, 'time', clock)
        patch.setattr(node, 'get_clock', lambda: SimpleNamespace(
            now=lambda: rclpy.time.Time(nanoseconds=ros_ns+round(elapsed[0]*1e9))))
        ages = getattr(request, 'param', {})
        observe_locked_target(node, packet,
            measurement_stamp=ros_ns*1e-9-ages.get('ros_age', .05),
            measurement_wall_age=ages.get('wall_age', .05))
        node.receive_usb_status(String(data=json.dumps(packet)))
        node.receive_image(frame(node))
        status(window.execution)
        window.command('static_launch')
        pump_until(lambda: window.execution.start_sent)
        binding = window._current_prepare_binding()

        def feed(at, *, offset=0., valid=True, stamp=None, phase='tracking', optical=True):
            elapsed[0] = at
            target = packet['mission']['target_ned']
            changes = dict(valid=valid, ned=[target[0]+offset, *target[1:]])
            if stamp is not None:
                changes['measurement_stamp'] = stamp
            observed = observe_locked_target(node, packet, **changes)
            packet.update(target_confirmed=optical, coordinate_valid=optical)
            node.receive_usb_status(String(data=json.dumps(packet)))
            node.receive_image(frame(node))
            status(window.execution, phase=phase, can_start=False)
            window._validate_prepare_binding()
            assert window._current_prepare_binding() == binding
            return observed

        yield node, window, packet, feed, commands, mono, ros_ns*1e-9


def test_sustained_fresh_coordinate_drift_stops_without_replacing_path(active_execution):
    _, window, _, feed, _, _, _ = active_execution
    frozen = window._execution_binding
    feed(.1, offset=1.2)
    feed(.4, offset=1.2)
    assert not window.execution.stop_requested
    feed(.61, offset=1.2)
    assert window.execution.stop_requested
    assert window._execution_binding == frozen


def test_single_drift_and_new_matching_observation_keep_original_path(active_execution):
    _, window, _, feed, _, _, _ = active_execution
    feed(.1, offset=1.2)
    feed(.4, offset=.5)
    feed(.7, offset=1.2)
    feed(1.1, offset=1.2)
    assert not window.execution.stop_requested
    feed(1.21, offset=1.2)
    assert window.execution.stop_requested


@pytest.mark.parametrize('late_recovery', [False, True])
def test_ukf_loss_deadline_cannot_be_erased_by_late_recovery(active_execution, late_recovery):
    _, window, _, feed, _, _, _ = active_execution
    # Optical tracking remains healthy. Only current world UKF evidence fails.
    feed(.1, valid=False)
    feed(1.8, valid=False)
    assert not window.execution.stop_requested
    feed(1.96, valid=late_recovery)  # Initial observation was already .05 s old.
    assert window.execution.stop_requested


def test_old_matching_stamp_cannot_clear_sustained_drift(active_execution):
    _, window, _, feed, _, _, ros = active_execution
    feed(.1, offset=1.2)
    feed(.4, stamp=ros-.05)  # Still fresh, but older than the far observation.
    assert not window.execution.stop_requested
    feed(.61, offset=1.2)
    assert window.execution.stop_requested


def test_repeated_far_stamp_is_not_sustained_motion_but_cannot_extend_loss(active_execution):
    _, window, _, feed, _, _, _ = active_execution
    first = feed(.1, offset=1.2)
    feed(.4, offset=1.2, stamp=first['measurement_stamp'])
    feed(.7, offset=1.2, stamp=first['measurement_stamp'])
    assert not window.execution.stop_requested
    feed(1.96, offset=1.2, stamp=first['measurement_stamp'])
    assert window.execution.stop_requested


def test_start_sent_prepared_status_is_already_monitored(active_execution):
    _, window, _, feed, _, _, _ = active_execution
    feed(.1, offset=1.2, phase='prepared')
    feed(.61, offset=1.2, phase='prepared')
    assert window.execution.stop_requested


@pytest.mark.parametrize('phase', ['braking', 'returning', 'landing'])
def test_fresh_return_phase_does_not_cancel_on_camera_disconnect(active_execution, phase):
    node, window, _, _, _, _, _ = active_execution
    status(window.execution, phase=phase, can_start=False)
    node.receive_usb_status(String(data='{}'))
    window._validate_prepare_binding()
    assert not window.execution.stop_requested
    # A user STOP is independent of the observation exception.
    window.command('static_abort')
    assert window.execution.stop_requested


@pytest.mark.parametrize('phase', ['completed', 'cancelled', 'failed'])
@pytest.mark.parametrize('can_exit', [True, False])
def test_terminal_message_before_process_exit_keeps_confirmed_completion(active_execution, can_exit, phase):
    node, window, _, _, _, mono, _ = active_execution
    check = window.execution
    status(check, phase=phase, can_start=False, can_exit=can_exit)
    assert ('종료 미확인' in check.detail) is (not can_exit)
    assert ('임무 종료 확인' in check.detail) is (can_exit and phase == 'completed')
    check._handle_packet(dict(event='finished', event_seq=check.event_seq+1, nonce=NONCE,
        config_sha256=check.config_hash, plan_sha256=check.expected_hash,
        field_profile_revision=check.profile_revision, can_exit=can_exit, reason=phase))
    assert check.running and check.status is None  # JSON arrives before process exit.
    window._target_last_match = mono-3.
    window._validate_prepare_binding()
    assert check.stop_requested is (not can_exit)


def test_stale_return_phase_cannot_bypass_observation_binding(active_execution):
    node, window, _, _, _, _, _ = active_execution
    status(window.execution, phase='returning', can_start=False)
    window.execution.received_at -= 2.01
    node.receive_usb_status(String(data='{}'))
    window._validate_prepare_binding()
    assert window.execution.stop_requested


@pytest.mark.parametrize('active_execution', [dict(ros_age=.4, wall_age=.05),
    dict(ros_age=.05, wall_age=.4)], indirect=True)
def test_older_of_ros_or_wall_measurement_age_limits_recovery(active_execution):
    _, window, _, feed, _, _, _ = active_execution
    feed(1.59, valid=False)
    assert not window.execution.stop_requested
    feed(1.61, valid=True)
    assert window.execution.stop_requested
