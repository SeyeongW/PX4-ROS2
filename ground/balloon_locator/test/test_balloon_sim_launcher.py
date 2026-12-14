"""Check short simulation presets with a fake child; never start Gazebo or hardware."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import site
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import pytest


LAUNCHER = Path(__file__).resolve().parents[2] / 'tools/run_balloon_sim.sh'
PATH_KEYS = ('BALLOON_PX4_ROOT', 'BALLOON_PX4_BINARY', 'BALLOON_PX4_PLUGIN_DIR',
             'BALLOON_YOLO_PYTHON', 'BALLOON_YOLO_MODEL', 'BALLOON_PX4_AERO_PLUGIN_DIR')


def test_check_runs_offline_even_from_an_unrelated_directory(tmp_path):
    log = tmp_path/'bad input.ulg'
    log.write_bytes(b'bad')
    result = subprocess.run([str(LAUNCHER), 'check', str(log)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 2 and '판정 불가' in result.stdout
    assert 'Traceback' not in result.stderr


@pytest.fixture
def simulation(tmp_path):
    workspace = tmp_path / 'workspace with spaces'
    tools = workspace / 'tools'
    tools.mkdir(parents=True)
    launcher = tools / LAUNCHER.name
    shutil.copy2(LAUNCHER, launcher)
    child = tools / 'run_gazebo.sh'
    child.write_text(f'#!{sys.executable}\nimport json,os,sys\n'
                     f'keys={PATH_KEYS!r}\n'
                     'print(json.dumps(dict(argv=sys.argv[1:], '
                     'env={k:os.environ.get(k) for k in keys})))\n')
    child.chmod(0o700)
    home = tmp_path / 'home with spaces'
    home.mkdir()
    env = dict(os.environ, HOME=str(home))
    for key in PATH_KEYS:
        env.pop(key, None)
    return launcher, home, env


def invoke(launcher, env, *args):
    result = subprocess.run([str(launcher), *args], env=env, text=True,
                            capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.parametrize('name', ['run_tailsitter_sim.sh', 'run_vision_center.sh'])
def test_legacy_aliases_forward_the_same_tailsitter_preset(simulation, name):
    launcher, _, env = simulation
    for wrapper in ('run_tailsitter_sim.sh', 'run_vision_center.sh'):
        shutil.copy2(LAUNCHER.with_name(wrapper), launcher.with_name(wrapper))
    alias = launcher.with_name(name)
    default = invoke(launcher, env)
    assert 'experimental_tailsitter:=true' in default['argv']
    assert invoke(alias, env) == default
    for args in (('--far', 'gui:=false'), ('--mc', 'ui:=false')):
        assert invoke(alias, env, *args) == invoke(launcher, env, *args)


def test_recovery_requires_matched_simulator_and_keeps_default_unchanged(simulation):
    launcher, home, env = simulation
    root = home/'PX4-Autopilot'
    root.mkdir()
    workspace = launcher.parents[1]
    recovery = workspace/'build/balloon_recovery'
    imu = workspace/'build/balloon_imu'
    (imu/'plugins').mkdir(parents=True)
    (imu/'plugins/libgazebo_mavlink_interface.so').touch()
    (imu/'px4').symlink_to(root)
    (recovery/'bin').mkdir(parents=True)
    (recovery/'px4').symlink_to(root)
    binary = recovery/'bin/px4'
    binary.touch(mode=0o700)
    profile = recovery/'profile.json'
    profile.write_text('{}')
    args = invoke(launcher, env, 'recovery', 'gui:=false')['argv']
    assert 'recovery' not in args and 'experimental_tailsitter:=true' in args
    assert f'px4_binary:={binary}' in args and f'physics_profile_path:={profile}' in args
    relative = dict(env, BALLOON_PX4_ROOT=os.path.relpath(root))
    assert f'px4_root:={root}' in invoke(launcher, relative, 'recovery')['argv']
    conflict = subprocess.run([str(launcher), 'recovery'], env=dict(env, BALLOON_PX4_BINARY='other'),
                              capture_output=True, timeout=5)
    assert conflict.returncode == 2 and not conflict.stdout
    assert not any('balloon_recovery' in a for a in invoke(launcher, env)['argv'])
    for arg in ('--mc', '--near', 'px4_binary:=other', 'physics_profile_path:=other',
                'experimental_tailsitter:=false', 'px4_root:=other', 'mode:=other',
                'aircraft_type:=other'):
        result = subprocess.run([str(launcher), 'recovery', arg], env=env, text=True,
                                capture_output=True, timeout=5)
        assert result.returncode == 2 and not result.stdout
    (imu/'px4').unlink()
    result = subprocess.run([str(launcher), 'recovery'], env=env, text=True,
                            capture_output=True, timeout=5)
    assert result.returncode and not result.stdout


def test_replay_is_offline_and_does_not_forward_pytest_options(simulation):
    launcher, home, env = simulation
    (launcher.parents[1]/'balloon_locator').symlink_to(LAUNCHER.parents[1]/'balloon_locator')
    cache = home/'temp'
    cache.mkdir()
    # Keep user-installed Python dependencies visible under the fixture's temporary HOME.
    env.update(TMPDIR=str(cache), PYTHONUSERBASE=site.getuserbase(),
               PYTEST_ADDOPTS='--collect-only', PYTEST_PLUGINS='missing_plugin')
    result = subprocess.run([str(launcher), 'replay'], cwd=home, env=env,
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '기종 불일치' in result.stdout and 'GPS 미감지' in result.stdout
    assert '재연결' in result.stdout and '비행 미검증' in result.stdout
    assert not list(cache.iterdir())


@pytest.mark.parametrize('command, args', [
    ('replay', ('replay', '--mc')), ('replay', ('--far', 'replay')),
    ('replay', ('replay', '-k', 'unknown')), ('replay', ('--replay',)),
    ('camera', ('--stadium',)), ('camera', ('recovery', '--stadium')),
    ('camera', ('--far', '--stadium')), ('camera', ('--headless', 'camera')),
    ('camera', ('--empty',)), ('camera', ('--balloon-diameter-m', '0.2')),
    ('camera', ('--balloon-diameter-m=0.2',)), ('camera', ('--camera',)),
    ('camera', ('recovery', 'camera')), ('check', ('--check', 'log.ulg')),
    ('check', ('--far', 'check', 'log.ulg')), ('check', ('--check=log.ulg',)),
    ('check', ('recovery', 'check', 'log.ulg')),
    ('check', ('--help', 'check', 'log.ulg')),
])
def test_misplaced_subcommand_never_starts_mission(simulation, command, args):
    launcher, home, env = simulation
    result = subprocess.run([str(launcher), *args], cwd=home, env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 2 and not result.stdout
    assert f'balloon-sim {command}' in result.stderr


def test_stadium_view_is_static_and_uses_local_meshes(simulation):
    launcher, home, env = simulation
    (launcher.parents[1]/'balloon_locator').symlink_to(LAUNCHER.parents[1]/'balloon_locator')
    # Inspect the generated world in the launcher's working directory without starting Gazebo.
    stub = home/'unshare'
    stub.write_text('#!/bin/bash\npwd\ncat "${!#}"\n')
    stub.chmod(0o700)
    env['PATH'] = str(home) + os.pathsep + env['PATH']
    poses = set()
    for args in [(), ('setup',), ('overview',), ('top',)]:
        result = subprocess.run([str(launcher), 'stadium', *args], cwd=home, env=env,
                                capture_output=True, text=True, check=True, timeout=5)
        directory, xml = result.stdout.split('\n', 1)
        world = ET.fromstring(xml).find('world')
        assert world.findtext('model/static') == 'true'
        assert world.find('.//plugin') is None and world.find('.//sensor') is None
        meshes = [uri.text.removeprefix('file://') for uri in world.iter('uri')]
        assert meshes and all((Path(directory)/name).is_file() for name in meshes)
        station = world.findtext(".//visual[@name='seated_station']/pose")
        mark = world.findtext(".//visual[@name='ground_mark']/pose")
        x, y, z, *_ = map(float, station.split())
        mx, my, mz, *_ = map(float, mark.split())
        assert (x - mx, y - my, z - mz) == pytest.approx((0, 3, 1.14))
        poses.add(tuple(map(float, world.findtext('gui/camera/pose').split())))
    assert len(poses) == 4


def test_stadium_stops_its_viewer_before_removing_temporary_files(simulation):
    launcher, home, env = simulation
    (launcher.parents[1]/'balloon_locator').symlink_to(LAUNCHER.parents[1]/'balloon_locator')
    stub = home/'unshare'
    stub.write_text(f'#!{sys.executable}\n'
                    'import os, signal, sys\nfrom pathlib import Path\n'
                    'world = Path(sys.argv[-1])\n'
                    'assert world.parent == Path(os.environ["TMPDIR"])\n'
                    'signal.alarm(5)\n'
                    'signal.signal(signal.SIGINT, lambda *_: sys.exit(0))\n'
                    'try:\n'
                    '    Path(__file__).with_name("ready").touch()\n'
                    '    signal.pause()\n'
                    'finally: Path(__file__).with_name("stopped").write_text(world.read_text())\n')
    stub.chmod(0o700)
    temp = home/'temp'
    temp.mkdir()
    # The launcher changes directories after creating its scratch directory.
    env.update(PATH=str(home) + os.pathsep + env['PATH'], TMPDIR=temp.name)
    with subprocess.Popen([str(launcher), 'stadium'], cwd=home, env=env) as proc:
        deadline = time.monotonic()+3
        while not (home/'ready').exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(.01)
        proc.terminate()
        assert proc.wait(timeout=4) == 128 + signal.SIGTERM
    assert 'cju_stadium' in (home/'stopped').read_text()
    assert not list(temp.iterdir())


def test_camera_preset_stays_in_sensor_only_launcher(simulation):
    launcher, home, env = simulation
    sensor = launcher.with_name('run_sensor_sim.sh')
    sensor.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    sensor.chmod(0o700)
    result = invoke(launcher, env, 'camera', '--seconds', '12', '--headless')
    assert result == ['--image-only', '--model', str(home/'balloon/best.pt'),
                      '--device', 'cpu', '--seconds', '12', '--headless']
    assert invoke(launcher, env, 'camera', '--stadium', '--empty') == result[:5]+['--stadium','--empty']


@pytest.mark.parametrize('through_alias', [False, True])
@pytest.mark.parametrize('preset', ['', '--far', '--near'])
def test_preset_keeps_argument_overrides_and_environment(simulation, tmp_path, through_alias, preset):
    launcher, home, env = simulation
    env.update({key: str(home / key / 'path with spaces') for key in PATH_KEYS})
    entry = launcher
    if through_alias:
        entry = tmp_path / 'balloon-sim'
        entry.symlink_to(launcher)
    overrides = ['target_seed:=123', 'sway_amplitude:=0',
                 'coarse_range_experiment:=false', 'yolo_device:=0',
                 'yolo_model_path:=/chosen model/best.pt', 'rviz:=true']
    result = invoke(entry, env, *([preset] if preset else []), *overrides)
    assert result['env'] == {key: env[key] for key in PATH_KEYS}
    assert result['argv'][-len(overrides):] == overrides
    defaults = dict(arg.split(':=', 1) for arg in result['argv'][:-len(overrides)])
    expected = dict(
        mode='mission', aircraft_type='stl_pacer_quad', experimental_tailsitter='true',
        target_radius='50',
        target_height_min='5', target_height_max='20', patrol_mode='true',
        sway_period='3', camera_profile='a8_mini_1080p',
        detector_backend='yolo_opencv', detector_python=env['BALLOON_YOLO_PYTHON'],
        yolo_model_path=env['BALLOON_YOLO_MODEL'], yolo_class_id='0',
        yolo_device='cpu', yolo_batch_rois='false', yolo_acquisition_tiles='true',
        px4_aero_plugin_dir=env['BALLOON_PX4_AERO_PLUGIN_DIR'],rviz='false')
    if preset == '--near':
        expected.update(experimental_tailsitter='false', random_target='true', target_seed='2124', sway_amplitude='0',
                        coarse_range_experiment='false')
    else:
        expected.update(random_target='false',
                        target_range='49.368642246384' if preset == '--far' else '28.773778458048',
                        target_height='10', target_azimuth='-90', sway_amplitude='0.5',
                        coarse_range_experiment='true')
    assert defaults == expected


@pytest.mark.parametrize('options', [
    ['target_range:=31', '--far', 'target_range:=32', '--mc'],
    ['--mc', 'target_range:=31', '--far', 'target_range:=32'],
])
def test_options_anywhere_keep_last_explicit_launch_value(simulation, options):
    launcher, home, env = simulation
    result = invoke(launcher, env, *options)
    effective = dict(arg.split(':=', 1) for arg in result['argv'])
    assert effective['experimental_tailsitter'] == 'false'
    assert effective['target_range'] == '32'
    assert effective['target_height'] == '10'


@pytest.mark.parametrize('options', [['--near', '--far'], ['--far', 'rviz:=true', '--near']])
def test_conflicting_distance_presets_fail_before_child(simulation, options):
    launcher, home, env = simulation
    launcher.with_name('run_gazebo.sh').unlink()
    result = subprocess.run([str(launcher), *options], env=env, text=True,
                            capture_output=True, timeout=5)
    assert result.returncode == 2
    assert '--near' in result.stderr and '--far' in result.stderr


@pytest.mark.parametrize('seeds,expected', [
    (['target_seed:='], None),
    (['target_seed:=123', 'target_seed:='], None),
    (['target_seed:=', 'target_seed:=123'], '123'),
])
def test_empty_seed_uses_launch_default_without_malformed_ros_argument(simulation, seeds, expected):
    launcher, home, env = simulation
    result = invoke(launcher, env, '--near', *seeds)
    assert 'target_seed:=' not in result['argv']
    effective = dict(arg.split(':=', 1) for arg in result['argv'])
    assert effective.get('target_seed') == expected


@pytest.mark.parametrize('overrides,expected', [
    (['target_seed:='], None),
    (['target_seed:=123', 'target_seed:='], None),
    (['target_seed:=', 'target_seed:=456'], '456'),
])
def test_installed_ros_parser_accepts_seed_reset_and_last_override(simulation, overrides, expected):
    launch_api = pytest.importorskip('ros2launch.api.api')
    launcher, home, env = simulation
    result = invoke(launcher, env, '--near', *overrides, 'experimental_tailsitter:=true',
                    'target_range:=31', 'target_range:=32')
    effective = dict(launch_api.parse_launch_arguments(result['argv']))
    assert effective.get('target_seed') == expected
    assert effective['experimental_tailsitter'] == 'true'
    assert effective['target_range'] == '32'


@pytest.mark.parametrize('options', [['--show-args', '--near'], ['--far', '--show-args']])
def test_ros_show_args_is_forwarded_without_leaking_preset_options(simulation, options):
    launcher, home, env = simulation
    result = invoke(launcher, env, *options)
    assert '--show-args' in result['argv']
    effective = dict(arg.split(':=', 1) for arg in result['argv'] if arg != '--show-args')
    assert effective['experimental_tailsitter'] == ('false' if '--near' in options else 'true')
    assert effective['random_target'] == ('true' if '--near' in options else 'false')


@pytest.mark.parametrize('flag', ['--show-args', '--show-arguments', '-s'])
def test_installed_ros_cli_accepts_show_args_before_overrides(simulation, flag):
    launch_command = pytest.importorskip('ros2launch.command.launch')
    launcher, home, env = simulation
    result = invoke(launcher, env, flag, '--near', 'target_range:=32', '--mc')
    parser = argparse.ArgumentParser()
    launch_command.LaunchCommand().add_arguments(parser, 'ros2 launch')
    parsed = parser.parse_args(['balloon_locator', 'gazebo.launch.py', *result['argv']])
    assert parsed.show_args
    assert parsed.launch_arguments[-1] == 'target_range:=32'


@pytest.mark.parametrize('options', [['--mc'], ['--mc','--far'], ['--near','--mc']])
def test_mc_fallback_preserves_distance_preset_and_explicit_native_override(simulation, options):
    launcher, home, env = simulation
    result = invoke(launcher, env, *options, 'experimental_tailsitter:=true',
                    'physics_profile_path:=/custom native/profile.json')
    assert result['argv'][-2:] == ['experimental_tailsitter:=true',
                                  'physics_profile_path:=/custom native/profile.json']
    defaults = dict(arg.split(':=',1) for arg in result['argv'][:-2])
    assert defaults['experimental_tailsitter'] == 'false'
    assert 'physics_profile_path' not in defaults  # Launch resolves only an unspecified profile.
    if '--near' in options:
        assert defaults['target_seed'] == '2124'
    else:
        assert defaults['target_range'] == ('49.368642246384' if '--far' in options else '28.773778458048')


@pytest.mark.parametrize('layout', ['local', 'workspace', 'missing'])
@pytest.mark.parametrize('gpu', [False, True])
def test_existing_dependency_paths_and_gpu_selection(simulation, layout, gpu):
    launcher, home, env = simulation
    local_px4 = home / 'PX4-Autopilot'
    local_plugins = home / 'ros2_rm/standalone/fixed_path_demo/.runtime_px4/gazebo_plugins'
    if layout != 'missing':
        local_px4.mkdir()
        local_plugins.mkdir(parents=True)
    if layout == 'workspace':
        (launcher.parent.parent / 'external/PX4-Autopilot/build/balloon_gazebo_classic').mkdir(parents=True)
    gpu_python = home / '.venvs/balloon-cu128/bin/python'
    if gpu:
        gpu_python.parent.mkdir(parents=True)
        gpu_python.touch(mode=0o700)
    result = invoke(launcher, env)
    assert result['env']['BALLOON_PX4_ROOT'] == (str(local_px4) if layout == 'local' else None)
    assert result['env']['BALLOON_PX4_PLUGIN_DIR'] == (str(local_plugins) if layout == 'local' else None)
    args = dict(arg.split(':=', 1) for arg in result['argv'])
    assert args['detector_python'] == str(gpu_python if gpu else home / '.venvs/balloon/bin/python')
    assert args['yolo_model_path'] == str(home / 'balloon/best.pt')
    assert args['yolo_device'] == ('0' if gpu else 'cpu')
    assert args['yolo_batch_rois'] == ('true' if gpu else 'false')


@pytest.mark.parametrize('selection', ['main','reference','explicit','missing'])
def test_airspeed_plugin_selection_preserves_explicit_environment_and_cli(simulation,selection):
    launcher,home,env=simulation
    main=home/'main plugins';main.mkdir()
    reference=home/'ros2_nub/build/tailsitter_plugins_reference';reference.mkdir(parents=True)
    env['BALLOON_PX4_PLUGIN_DIR']=str(main)
    if selection!='missing':
        (reference/'libgazebo_airspeed_plugin.so').touch()
    if selection in ('main','explicit'):
        (main/'libgazebo_airspeed_plugin.so').touch()
    if selection=='explicit':
        env['BALLOON_PX4_AERO_PLUGIN_DIR']=str(home/'explicit aero')
    result=invoke(launcher,env,'px4_aero_plugin_dir:=/chosen aero')
    defaults=dict(arg.split(':=',1) for arg in result['argv'][:-1])
    expected=(home/'explicit aero' if selection=='explicit' else reference if selection=='reference' else main)
    assert defaults['px4_aero_plugin_dir']==str(expected)
    assert result['argv'][-1]=='px4_aero_plugin_dir:=/chosen aero'


@pytest.mark.parametrize('options', [['--help'], ['-h'], ['--far', '--help'], ['--near', '--help']])
def test_help_needs_no_child_or_runtime_dependencies(simulation, options):
    launcher, home, env = simulation
    launcher.with_name('run_gazebo.sh').unlink()
    result = subprocess.run([str(launcher), *options], env=env, text=True,
                            capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert 'MC' in result.stdout and '실물 I/O·자동 녹화 없음' in result.stdout
