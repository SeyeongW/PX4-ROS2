"""Exercise launcher wiring with shell stubs; never source ROS or open devices."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
from runpy import run_path

import pytest


def test_ros_nodes_inherit_the_launch_interpreter():
    from launch import LaunchContext
    from launch.utilities import perform_substitutions
    from launch_ros.actions import Node

    package = Path(__file__).parents[1]
    module = run_path(str(package / 'launch/ground_station.launch.py'))
    context = LaunchContext()
    context.launch_configurations.update(config=str(package / 'config/balloon_locator.yaml'), mode='track')
    nodes = [action for action in module['setup'](context) if isinstance(action, Node)]
    commands = [[perform_substitutions(context, item) for item in node.cmd[:3]] for node in nodes]
    assert len(commands) == 5
    assert all(command[:2] == [sys.executable, '-m'] for command in commands)
    assert {command[2] for command in commands} == {
        'balloon_locator.' + name for name in ('siyi_camera_node', 'siyi_gimbal_node',
            'balloon_detector_node', 'gimbal_tracker_node', 'balloon_locator_node')}


@pytest.mark.parametrize('argument,code', [('--help', 0), ('-h', 0), ('--typo', 2),
                                        ('--config=', 2), ('--mode=wrong', 2)])
def test_help_and_invalid_arguments_do_not_start_hardware(tmp_path, argument, code):
    calls = tmp_path / 'calls'
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { echo sourced > "$CALL_LOG"; return 99; }\n')
    script = Path(__file__).parents[2] / 'tools/run_hardware_gcs.sh'
    result = subprocess.run(['bash', str(script), argument], text=True,
                            capture_output=True, timeout=5,
                            env=dict(os.environ, BASH_ENV=str(stub), CALL_LOG=str(calls)))
    assert result.returncode == code, result.stderr
    assert not calls.exists(), 'Help/invalid input must exit before loading or starting ROS'


@pytest.mark.parametrize('installation', ['missing', 'wrong_overlay', 'local'])
@pytest.mark.parametrize('check_result', [0, 2])
def test_launcher_uses_local_install_and_stops_on_failed_check(tmp_path, installation, check_result):
    root = tmp_path / 'balloon sim'
    (root / 'tools').mkdir(parents=True)
    (root / 'balloon_locator').mkdir()
    script = root / 'tools/run_hardware_gcs.sh'
    shutil.copyfile(Path(__file__).parents[2] / 'tools/run_hardware_gcs.sh', script)
    if installation != 'missing':
        (root / 'install').mkdir()
        (root / 'install/local_setup.bash').touch()
    calls = tmp_path / 'calls'
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { printf \'source %s\\n\' "$1" >> "$CALL_LOG"; }\n')
    fake_bin = root / 'venv bin'
    fake_bin.mkdir()
    python = fake_bin / 'chosen python'
    python.write_text('''#!/usr/bin/python3
import os, sys
with open(os.environ['CALL_LOG'], 'a') as log:
    log.write('python ' + sys.argv[0] + ' ' + ' '.join(sys.argv[1:]) + '\\n')
if sys.argv[1:3] == ['-m', 'balloon_locator.hardware_check']:
    sys.exit(int(os.environ['CHECK_RESULT']))
if sys.argv[1] == '-c':
    print('/a8/image_raw\\n/a8/aiming')
if sys.argv[2:4] == ['pkg', 'prefix']:
    print(os.environ['FAKE_PREFIX'])
''')
    python.chmod(0o700)
    ros = fake_bin / 'ros2'
    ros.write_text('#!/bin/sh\nexit 99\n')  # Must be opened by the chosen interpreter, never directly.
    ros.chmod(0o700)
    config = root / 'config with spaces.yaml'
    result = subprocess.run(['bash', str(script), '--mode=locate', '--with-bridge'], text=True,
                            capture_output=True, timeout=10,
                            env=dict(os.environ, BASH_ENV=str(stub), CALL_LOG=str(calls), CHECK_RESULT=str(check_result),
                                     BALLOON_PYTHON=str(python), CONFIG_FILE=str(config),
                                     PATH=str(fake_bin) + os.pathsep + os.environ['PATH'],
                                     FAKE_PREFIX=str(root / 'install/balloon_locator')
                                     if installation == 'local' else '/old/install/balloon_locator'))
    log = calls.read_text() if calls.exists() else ''
    assert all(line.startswith(f'python {python} ') for line in log.splitlines()
               if not line.startswith('source '))
    assert 'source ' + str(tmp_path / 'install') not in log
    assert 'source ' + str(root / 'install/setup.bash') not in log
    if check_result != 0:
        assert result.returncode == check_result
        assert 'balloon_locator.hardware_check' in log
        assert 'source ' not in log and 'pkg prefix' not in log
    elif installation == 'local':
        assert result.returncode == 0, result.stderr
        assert 'balloon_locator.hardware_check' in log and '--mode locate --bridge' in log
        assert '-m balloon_locator.hardware_ui --mode ethernet --image-topic /a8/image_raw --aiming-topic /a8/aiming' in log
        assert '-m balloon_locator.mavlink_bridge_node --ros-args --params-file ' + str(config) in log
        assert f'launch {root}/balloon_locator/launch/ground_station.launch.py' in log
        assert 'mode:=locate' in log
    else:
        assert result.returncode != 0
        assert '-m balloon_locator.mavlink_bridge_node' not in log and 'mode:=' not in log


@pytest.mark.parametrize('interpreter', ['', '/missing/python'])
def test_invalid_python_fails_before_ros_or_devices(tmp_path, interpreter):
    script = Path(__file__).parents[2] / 'tools/run_hardware_gcs.sh'
    calls = tmp_path / 'calls'
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { echo sourced > "$CALL_LOG"; return 99; }\n')
    result = subprocess.run(['bash', str(script), '--check'], text=True, capture_output=True,
                            timeout=5, env=dict(os.environ, BALLOON_PYTHON=interpreter,
                                                BASH_ENV=str(stub), CALL_LOG=str(calls)))
    assert result.returncode == 2 and 'BALLOON_PYTHON' in result.stderr
    assert not calls.exists()


def test_check_mode_uses_current_configuration_without_ros_install_or_devices(tmp_path):
    script = Path(__file__).parents[2] / 'tools/run_hardware_gcs.sh'
    calls = tmp_path / 'calls'
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { echo sourced > "$CALL_LOG"; return 99; }\n')
    env = dict(os.environ, BASH_ENV=str(stub), CALL_LOG=str(calls))
    preview = subprocess.run(['bash', str(script), '--check'], text=True,
                             capture_output=True, timeout=5, env=env)
    assert preview.returncode == 0, preview.stderr
    assert '"requested_mode": "preview"' in preview.stdout
    assert '"hardware_connected": false' in preview.stdout
    assert not calls.exists()
    locate = subprocess.run(['bash', str(script), '--mode=locate', '--check'], text=True,
                            capture_output=True, timeout=5, env=env)
    assert locate.returncode == 2
    assert '"mode_configured": false' in locate.stdout
    assert not calls.exists()


def test_viewer_exit_stops_the_remaining_process_group_and_removes_runtime(tmp_path):
    root = tmp_path / 'station'
    for directory in ('tools', 'balloon_locator', 'install', 'bin', 'runtime'):
        (root / directory).mkdir(parents=True)
    script = root / 'tools/run_hardware_gcs.sh'
    shutil.copyfile(Path(__file__).parents[2] / 'tools/run_hardware_gcs.sh', script)
    (root / 'install/local_setup.bash').touch()
    stub = root / 'shell_stubs'
    stub.write_text('source() { :; }\n')
    ros = root / 'bin/ros2'
    ros.write_text('''#!/usr/bin/python3
import os, signal, subprocess, sys, time
from pathlib import Path
root=Path(os.environ['FAKE_STATION'])
if sys.argv[1:3]==['-m','balloon_locator.hardware_check']:sys.exit(0)
if sys.argv[1]=='-c':print('/camera/image_raw\\n/balloon/aiming_target');sys.exit(0)
if sys.argv[2:4]==['pkg','prefix']:
    print(root/'install/balloon_locator');sys.exit(0)
marker=root/'child_pid'
if 'balloon_locator.hardware_ui' in sys.argv:
    deadline=time.monotonic()+3
    while not marker.exists() and time.monotonic()<deadline:time.sleep(.02)
    sys.exit(7)
signal.signal(signal.SIGINT,signal.SIG_IGN)
signal.signal(signal.SIGTERM,signal.SIG_IGN)
child=subprocess.Popen(['/usr/bin/python3','-c',
    'import signal,time;signal.signal(signal.SIGINT,signal.SIG_IGN);signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(60)'])
marker.write_text(str(child.pid))
time.sleep(60)
''')
    ros.chmod(0o700)
    shutil.copyfile(ros, root / 'bin/python3')
    (root / 'bin/python3').chmod(0o700)
    env = dict(os.environ, BASH_ENV=str(stub), FAKE_STATION=str(root),
               BALLOON_PYTHON=str(root / 'bin/python3'),
               PATH=str(root / 'bin') + os.pathsep + os.environ['PATH'],
               XDG_RUNTIME_DIR=str(root / 'runtime'))
    try:
        result = subprocess.run(['bash', str(script)], text=True, capture_output=True,
                                timeout=12, env=env)
        assert result.returncode == 7, result.stderr
        assert not list((root / 'runtime').iterdir())
        pid = int((root / 'child_pid').read_text())
        status = Path(f'/proc/{pid}/stat')
        assert not status.exists() or status.read_text().split()[2] == 'Z'
    finally:
        marker = root / 'child_pid'
        if marker.exists():
            try:
                os.kill(int(marker.read_text()), 9)
            except ProcessLookupError:
                pass
