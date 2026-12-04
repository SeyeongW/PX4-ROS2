"""Execution is explicit and bound to the camera profile before device startup."""
import json

import pytest

from balloon_locator.field_profile import load_field_profile
from balloon_locator.usb_balloon_tracker import arguments, viewer_command
from test_field_execution import inputs
from test_field_profile import write_profile
from test_station_execution_transport import config_for


def configured(tmp_path, inputs):
    profile, _ = write_profile(tmp_path)
    config = config_for(inputs)
    config['field_profile_revision'] = load_field_profile(profile).revision
    execution = tmp_path / 'execution.json'
    execution.write_text(json.dumps(config))
    argv = ['--field-profile', str(profile), '--gimbal-serial', '/dev/ttyFAKE_GIMBAL',
            '--execution-config', str(execution)]
    return argv, execution, config


def test_default_viewer_does_not_enable_execution():
    options = arguments([])
    assert options.execution_config is None
    assert '--execution-config' not in viewer_command(options)


def test_matching_execution_config_is_forwarded_without_starting_any_service(tmp_path, inputs, monkeypatch):
    from balloon_locator import station_preflight
    monkeypatch.setattr(station_preflight, 'open_radio', lambda *_: pytest.fail('device access'))
    argv, execution, _ = configured(tmp_path, inputs)
    options = arguments(argv + ['--check'])
    command = viewer_command(options)
    assert command[-2:] == ['--execution-config', str(execution)]
    assert '--execute' not in command


@pytest.mark.parametrize('extra', [['--viewer', 'rqt'], ['--viewer', 'opencv'], ['--no-view']])
def test_execution_requires_interactive_dashboard(tmp_path, inputs, extra):
    argv, _, _ = configured(tmp_path, inputs)
    with pytest.raises(SystemExit):
        arguments(argv + extra)


def test_execution_requires_profile_before_loading_config():
    with pytest.raises(SystemExit):
        arguments(['--execution-config', '/missing.json'])


def test_execution_rejects_mismatched_profile_before_devices(tmp_path, inputs):
    argv, execution, config = configured(tmp_path, inputs)
    config['field_profile_revision'] = 'different-profile'
    execution.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        arguments(argv)


def test_execution_rejects_unverified_camera_even_with_matching_content_revision(tmp_path, inputs):
    argv, execution, config = configured(tmp_path, inputs)
    profile_path = tmp_path / 'field.json'
    profile = json.loads(profile_path.read_text())
    profile['camera']['verified'] = False
    profile_path.write_text(json.dumps(profile))
    config['field_profile_revision'] = load_field_profile(profile_path).revision
    execution.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        arguments(argv)
