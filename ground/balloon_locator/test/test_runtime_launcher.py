"""Exercise the launcher supervisor with a fake ROS command, never an aircraft."""
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import pytest


LAUNCHER = Path(__file__).resolve().parents[2] / 'tools/run_gazebo.sh'
VIDEO_PROFILE = LAUNCHER.parent.parent / 'balloon_locator/config/fastdds_local_video.xml'
USER_DDS_PROFILE_VARS = (
    'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE',
    'FASTDDS_ENVIRONMENT_FILE',
)


def test_saved_zoom_review_uses_local_model_without_field_services(tmp_path):
    home = tmp_path/'offline home'
    config = home/'.config/balloon-station'
    config.mkdir(parents=True)
    (config/'map.env').write_text('exit 99\n')
    model = home/'balloon/best.pt'
    model.parent.mkdir()
    model.touch()
    python = home/'.venvs/balloon-cu128/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    python.chmod(0o700)
    args = ['sample image.png', '--zoom', '5.5', '--profile', 'usb', '--check']
    run = subprocess.run(['bash', str(LAUNCHER.with_name('run_field_station.sh')), 'view', *args],
                         env=dict(HOME=str(home), PATH=os.environ['PATH']), cwd=tmp_path,
                         text=True, capture_output=True, timeout=5, check=True)
    assert json.loads(run.stdout) == ['-B', '-m', 'balloon_locator.zoom_review',
                                      '--model', str(model), '--device', '0', *args]


@pytest.mark.parametrize('option', ['logs', '--logs'])
def test_field_station_logs_read_only_without_ros_or_map_config(tmp_path, option):
    home = tmp_path / 'offline home'
    directory = home / 'Videos/balloon-station/sample session'
    directory.mkdir(parents=True)
    config = home / '.config/balloon-station/map.env'
    config.parent.mkdir(parents=True)
    config.write_text('exit 71\n')
    entry = tmp_path / 'balloon-station'
    entry.symlink_to(LAUNCHER.with_name('run_field_station.sh'))
    env = dict(HOME=str(home), PATH='/usr/bin:/bin', LANG='C.UTF-8')

    def run(*args):
        return subprocess.run(['bash', str(entry), option, *args], cwd=tmp_path,
            env=env, capture_output=True, text=True, timeout=5)

    empty = run()
    assert empty.returncode == 1 and '기록이 없습니다' in empty.stdout
    log = directory / 'telemetry.jsonl'
    log.write_text(json.dumps(dict(topic='local/fc_status', data=dict(gps=dict(valid=True))))+'\n')
    result = run()
    assert result.returncode == 0, result.stderr
    assert '읽은 파일 1개' in result.stdout and 'GPS 유효 1' in result.stdout
    other = tmp_path / 'other log.jsonl'
    other.write_text(json.dumps(dict(topic='local/fc_status', data=dict(gps=None)))+'\n')
    selected = run(other.name)
    assert selected.returncode == 0 and 'GPS=null 1' in selected.stdout
    assert 'GPS 유효 1' not in selected.stdout
    assert run('missing.jsonl').returncode == 1


@pytest.mark.parametrize('through_alias', [False, True])
@pytest.mark.parametrize('mirror_options', [[], ['--mirror-view'], ['--no-mirror-view']])
def test_field_station_starts_video_and_ui_with_gimbal_paused(tmp_path, through_alias, mirror_options):
    workspace = tmp_path / 'field station with spaces'
    tools = workspace / 'tools'
    tools.mkdir(parents=True)
    launcher = tools / 'run_field_station.sh'
    shutil.copyfile(LAUNCHER.with_name(launcher.name), launcher)
    wrapper = tools / 'run_usb_balloon_yolo.sh'
    wrapper.write_text(f'#!{sys.executable}\nimport json,sys,os\n'
                       'assert os.environ.get("BALLOON_FIELD_AIRFRAME") == "quadtailsitter"\n'
                       'print(json.dumps([os.environ["BALLOON_LOG_GZIP"], sys.argv[1:]]))\n')
    wrapper.chmod(0o700)
    entry = launcher
    if through_alias:
        entry = tmp_path / 'balloon-station'
        entry.symlink_to(launcher)
    device = '/offline/gimbal with spaces'
    env = dict(os.environ, BALLOON_GIMBAL_DEVICE=device, BALLOON_ROUGH_ZOOM_REFERENCE='',
               XDG_CONFIG_HOME=str(tmp_path / 'config'))
    env.pop('BALLOON_LOG_GZIP', None)
    if through_alias:
        env['BALLOON_LOG_GZIP'] = '0'
    result = subprocess.run(['bash', str(entry), '--width', '1280', '--height', '720',
                             '--balloon-diameter-m', '0.45', *mirror_options],
        env=env,
        text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    gzip_setting, arguments = json.loads(result.stdout)
    assert gzip_setting == ('0' if through_alias else '1')
    assert arguments == [
        '--width', '1920', '--height', '1080', '--input-fps', '30', '--viewer', 'dashboard',
        '--no-mirror-view',
        '--gimbal-serial', device, '--gimbal-start-paused', '--max-rate', '23',
        '--rough-path-preview', '--balloon-diameter-m', '0.20',
        '--width', '1280', '--height', '720', '--balloon-diameter-m', '0.45', *mirror_options]


@pytest.mark.parametrize('use_xdg', [False, True])
@pytest.mark.parametrize('selection', ['absent', 'empty', 'explicit', 'missing_file'])
def test_field_station_loads_local_map_key_without_overriding_environment(tmp_path, use_xdg, selection):
    tools = tmp_path / 'tools'
    tools.mkdir()
    launcher = tools / 'run_field_station.sh'
    shutil.copyfile(LAUNCHER.with_name(launcher.name), launcher)
    wrapper = tools / 'run_usb_balloon_yolo.sh'
    wrapper.write_text(f'#!{sys.executable}\nimport json,os\n'
                       'print(json.dumps(os.environ.get("VWORLD_API_KEY")))\n')
    wrapper.chmod(0o700)
    home = tmp_path / 'home with spaces'
    config = tmp_path / 'xdg with spaces' if use_xdg else home / '.config'
    map_env = config / 'balloon-station/map.env'
    map_env.parent.mkdir(parents=True)
    if selection != 'missing_file':
        map_env.write_text("export VWORLD_API_KEY='fake-local-key'\n")
        map_env.chmod(0o600)
    env = dict(os.environ, HOME=str(home))
    env.pop('VWORLD_API_KEY', None)
    env.pop('XDG_CONFIG_HOME', None)
    if use_xdg:
        env['XDG_CONFIG_HOME'] = str(config)
    if selection == 'empty':
        env['VWORLD_API_KEY'] = ''
    elif selection == 'explicit':
        env['VWORLD_API_KEY'] = 'fake-explicit-key'
        # An explicit key must bypass the file entirely, not source then restore it.
        map_env.write_text('exit 71\n')
    result = subprocess.run(['bash', str(launcher)], env=env,
                            text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    expected = ('fake-explicit-key' if selection == 'explicit' else
                None if selection == 'missing_file' else 'fake-local-key')
    assert json.loads(result.stdout) == expected


@pytest.mark.parametrize('selection', ['argument', 'equals', 'environment'])
def test_field_profile_owns_capture_size_without_launcher_override(tmp_path, selection):
    tools = tmp_path / 'tools'
    tools.mkdir()
    launcher = tools / 'run_field_station.sh'
    shutil.copyfile(LAUNCHER.with_name(launcher.name), launcher)
    wrapper = tools / 'run_usb_balloon_yolo.sh'
    wrapper.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    wrapper.chmod(0o700)
    profile = '/field with spaces/profile.json'
    options = (['--field-profile', profile] if selection == 'argument' else
               ['--field-profile=' + profile] if selection == 'equals' else [])
    env = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path / 'config'))
    env.pop('BALLOON_FIELD_PROFILE', None)
    if selection == 'environment':
        env['BALLOON_FIELD_PROFILE'] = profile
    result = subprocess.run(['bash', str(launcher), *options], env=env,
                            text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert '--width' not in args and '--height' not in args
    assert ('--field-profile=' + profile in args or
            args[args.index('--field-profile') + 1] == profile)
    assert '--gimbal-start-paused' in args
    assert '--rough-path-preview' not in args and '--balloon-diameter-m' not in args


@pytest.mark.parametrize('setting', [None, '0', '1'])
def test_field_launcher_disables_ssh_preview_even_with_legacy_environment(tmp_path, setting):
    launcher = tmp_path / 'tools/run_field_station.sh'
    launcher.parent.mkdir()
    shutil.copyfile(LAUNCHER.with_name(launcher.name), launcher)
    wrapper = launcher.with_name('run_usb_balloon_yolo.sh')
    wrapper.write_text(f'#!{sys.executable}\nimport os\n'
                       'print(os.environ["BALLOON_ONBOARD_PREVIEW"])\n')
    wrapper.chmod(0o700)
    env = dict(os.environ, XDG_CONFIG_HOME=str(tmp_path / 'config'))
    env.pop('BALLOON_ONBOARD_PREVIEW', None)
    if setting is not None:
        env['BALLOON_ONBOARD_PREVIEW'] = setting
    result = subprocess.run(['bash', str(launcher), '--help'], env=env,
                            text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '0'


@pytest.mark.parametrize('selection, options', [
    ('default', []),
    ('absent', []),
    ('disabled', ['--no-rough-zoom-reference']),
    ('explicit', ['--rough-zoom-reference', '/another/reference.json']),
    ('profile', ['--field-profile', '/field/profile.json']),
    ('default', ['--device', '/dev/v4l/by-id/usb-MACROSILICON_USB_Video-video-index0',
                 '--width=1920', '--height', '1080']),
    ('default', ['--width', '1280', '--width=1920']),
    ('changed', ['--device', '/other/camera with spaces']),
    ('changed', ['--device=/other/camera']),
    ('changed', ['--width', '1280']),
    ('changed', ['--height=720']),
    ('absent', ['--height=720']),
    ('disabled', ['--width=1280', '--no-rough-zoom-reference']),
    ('explicit', ['--height', '720', '--rough-zoom-reference', '/another/reference.json']),
    ('environment', ['--device=/other/camera']),
    ('profile', ['--device=/other/camera', '--field-profile', '/field/profile.json']),
])
def test_field_station_loads_only_local_preview_reference(tmp_path, selection, options):
    tools = tmp_path / 'tools'
    tools.mkdir()
    launcher = tools / 'run_field_station.sh'
    shutil.copyfile(LAUNCHER.with_name(launcher.name), launcher)
    wrapper = tools / 'run_usb_balloon_yolo.sh'
    wrapper.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    wrapper.chmod(0o700)
    config = tmp_path / 'config with spaces'
    reference = config / 'balloon-station/preview_range_reference.json'
    reference.parent.mkdir(parents=True)
    if selection != 'absent':
        reference.write_text('{}')  # Parsing belongs to the tracker, not the shell.
    env = dict(os.environ, XDG_CONFIG_HOME=str(config))
    env.pop('BALLOON_ROUGH_ZOOM_REFERENCE', None)
    env.pop('BALLOON_FIELD_PROFILE', None)
    if selection == 'environment':
        env['BALLOON_ROUGH_ZOOM_REFERENCE'] = str(reference)
    result = subprocess.run(['bash', str(launcher), *options], env=env,
                            text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    if options:
        assert args[-len(options):] == options
    if selection in ('default', 'environment'):
        assert args[args.index('--rough-zoom-reference')+1] == str(reference)
    elif selection == 'explicit':
        assert args.count('--rough-zoom-reference') == 1
        assert args[args.index('--rough-zoom-reference')+1] == '/another/reference.json'
    else:
        assert '--rough-zoom-reference' not in args
    assert ('미리보기 참조' in result.stderr) == (selection == 'changed')
    assert '--gimbal-start-paused' in args


def test_yolo_launcher_reports_missing_model_without_starting_capture(tmp_path):
    result = subprocess.run(['bash', str(LAUNCHER.with_name('run_usb_balloon_yolo.sh'))],
        env=dict(os.environ, BALLOON_YOLO_PYTHON=sys.executable,
                 BALLOON_YOLO_MODEL=str(tmp_path / 'missing model.pt'),
                 BALLOON_LAUNCH_GUI_ERRORS='0'),
        text=True, capture_output=True, timeout=5)
    assert result.returncode == 2
    assert 'Local YOLO model was not found:' in result.stderr
    assert not result.stdout


def test_launch_error_remains_terminal_only_without_a_display():
    env = dict(os.environ, BALLOON_LAUNCH_GUI_ERRORS='1')
    env.pop('DISPLAY', None)
    env.pop('WAYLAND_DISPLAY', None)
    result = subprocess.run([sys.executable, str(LAUNCHER.with_name('launch_error.py')), '연결 대기'],
                            env=env, text=True, capture_output=True, timeout=5)
    assert result.returncode == 0
    assert result.stderr.strip() == '연결 대기'


def copy_video_transport(workspace):
    tools = workspace / 'tools'
    tools.mkdir(parents=True)
    shutil.copyfile(LAUNCHER.with_name('local_video_transport.bash'), tools / 'local_video_transport.bash')
    profile = workspace / 'balloon_locator/config' / VIDEO_PROFILE.name
    profile.parent.mkdir(parents=True)
    return shutil.copyfile(VIDEO_PROFILE, profile)


@pytest.mark.parametrize('selection', ['default', 'selected', 'missing', 'empty'])
def test_sensor_sim_uses_explicit_python_without_silent_fallback(tmp_path, selection):
    workspace = tmp_path / 'workspace with spaces'
    copy_video_transport(workspace)
    launcher = workspace / 'tools/run_sensor_sim.sh'
    shutil.copyfile(LAUNCHER.with_name('run_sensor_sim.sh'), launcher)
    fallback = tmp_path / 'python3'
    fallback.write_text(f'#!{sys.executable}\n'
                        'import json, os, sys\n'
                        'print(json.dumps({"python":sys.argv[0], "argv":sys.argv[1:], '
                        '"pythonpath":os.environ["PYTHONPATH"], '
                        '"workspace":os.environ["BALLOON_WORKSPACE_ROOT"]}))\n')
    fallback.chmod(0o700)
    selected = tmp_path / 'Python with spaces'
    shutil.copyfile(fallback, selected)
    selected.chmod(0o700)
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { :; }\n')
    env = dict(os.environ, BASH_ENV=str(stub), PYTHONPATH='/existing/python/path',
               PATH=str(tmp_path) + os.pathsep + os.environ['PATH'])
    env.pop('BALLOON_PYTHON', None)
    if selection != 'default':
        env['BALLOON_PYTHON'] = (str(selected) if selection == 'selected' else
                                 str(tmp_path / 'missing-python') if selection == 'missing' else '')
    options = ['--headless', '--detector-backend', 'yolo_opencv', '--yolo-model-path', '/model with spaces.pt']
    result = subprocess.run(['bash', str(launcher), *options], env=env,
                            capture_output=True, text=True, timeout=5)
    if selection in ('missing', 'empty'):
        assert result.returncode != 0
        assert result.stdout == '', 'an explicit invalid interpreter must not run the PATH fallback'
    else:
        assert result.returncode == 0, result.stderr
        invocation = json.loads(result.stdout)
        assert invocation['python'] == str(selected if selection == 'selected' else fallback)
        assert invocation['argv'] == ['-m', 'balloon_locator.sensor_sim', *options]
        assert invocation['workspace'] == str(workspace)
        assert invocation['pythonpath'] == ':'.join((str(workspace / 'balloon_locator'),
            str(workspace / 'support/jol_perception'), str(workspace / '..'), '/existing/python/path'))


def test_installed_fc_adapter_includes_shared_drone_utilities(tmp_path):
    package = Path(__file__).resolve().parents[1]
    built = tmp_path / 'lib'
    result = subprocess.run([sys.executable, 'setup.py', 'egg_info', '--egg-base', str(tmp_path),
                             'build_py', '--build-lib', str(built)], cwd=package,
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    # Isolate imports from the repository and any old source overlay.
    code = (f'import sys; sys.path.insert(0, {str(built)!r}); '
            'from drone.common import _ack_addressed_to; '
            'from balloon_locator import field_fc_link; '
            'assert field_fc_link._ack_addressed_to is _ack_addressed_to')
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=dict(os.environ, PYTHONPATH=str(built)),
                            text=True, capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr


@pytest.fixture
def runtime_dir():
    with tempfile.TemporaryDirectory(prefix='balloon_launcher_test_') as folder:
        yield Path(folder)


def running(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


@pytest.mark.parametrize('exit_code', [0, 7])
def test_launcher_reviews_private_sim_log_before_cleanup_without_changing_exit(runtime_dir, exit_code):
    fake = runtime_dir / 'ros2'
    fake.write_text(f'#!{sys.executable}\n'
                    'import os\nfrom pathlib import Path\n'
                    'p = Path(os.environ["BALLOON_RUNTIME_DIR"])/"px4_rootfs_test/log/date"\n'
                    'p.mkdir(parents=True)\n(p/"test.ulg").write_bytes(b"bad")\n'
                    'd = Path(os.environ["BALLOON_RUNTIME_DIR"])/"mission"\n'
                    'd.mkdir()\n(d/"report.json").write_text("{}")\n'
                    f'raise SystemExit({exit_code})\n')
    fake.chmod(0o700)
    source = LAUNCHER.read_text().split("<<'PY'\n", 1)[1].rsplit('\nPY', 1)[0]
    result = subprocess.run([sys.executable, '-c', source], cwd=LAUNCHER.parents[1], text=True,
        capture_output=True, timeout=10,
        env=dict(os.environ, PATH=f'{runtime_dir}:{os.environ["PATH"]}', TMPDIR=str(runtime_dir)))
    assert result.returncode == exit_code
    assert 'test.ulg · 판정 불가' in result.stdout
    assert 'mission · 판정 불가 · PX4 SITL 임무' in result.stdout
    assert not list(runtime_dir.glob('px4_balloon_*'))


@pytest.mark.parametrize('child, parent, expected', [
    (1, 0, 1), (2, 7, 7), (-6, 0, 1), (-11, 7, 7),
    (0, 0, 0), (-1, 0, 0), (-2, 0, 0), (-15, 0, 0),
])
def test_launcher_reports_ros_crashes_even_without_a_flight_log(runtime_dir, child, parent, expected):
    fake = runtime_dir/'ros2'
    line = f"123.45 [ERROR] [gzserver-4]: process has died [pid 14, exit code {child}, cmd 'private args'].\n"
    fake.write_text(f'#!{sys.executable}\n'
                    'import os\nfrom pathlib import Path\n'
                    'p = Path(os.environ["ROS_LOG_DIR"])/"run"\np.mkdir(parents=True)\n'
                    f'(p/"launch.log").write_text({line!r})\n'
                    f'raise SystemExit({parent})\n')
    fake.chmod(0o700)
    source = LAUNCHER.read_text().split("<<'PY'\n", 1)[1].rsplit('\nPY', 1)[0]
    result = subprocess.run([sys.executable, '-c', source], cwd=runtime_dir, text=True,
        capture_output=True, timeout=10,
        env=dict(os.environ, PATH=f'{runtime_dir}:{os.environ["PATH"]}', TMPDIR=str(runtime_dir)))
    assert result.returncode == expected
    assert (f'비정상 종료 · gzserver-4 ({child})' in result.stderr) == bool(expected)
    assert 'private args' not in result.stderr
    assert not list(runtime_dir.glob('px4_balloon_*'))


def test_launcher_lets_noninteractive_ros_forward_one_interrupt(runtime_dir):
    child = runtime_dir/'node.py'
    child.write_text("""import signal,time
from pathlib import Path
def interrupted(*args):
    with Path('signals').open('a') as out:
        out.write('I')
signal.signal(signal.SIGINT, interrupted)
Path('ready').touch()
while not Path('done').exists():
    time.sleep(.01)
""")
    fake = runtime_dir/'ros2'
    fake.write_text(f'#!{sys.executable}\n'+"""import signal,subprocess,sys,time
from pathlib import Path
def shutdown(*args):
    time.sleep(.1)
    node.send_signal(signal.SIGINT)
    time.sleep(.1)
    Path('done').touch()
    node.wait(timeout=2)
    sys.exit(0)
signal.signal(signal.SIGINT, shutdown)
node=subprocess.Popen([sys.executable,'node.py'])
signal.pause()
""")
    fake.chmod(0o700)
    source = LAUNCHER.read_text().split("<<'PY'\n", 1)[1].rsplit('\nPY', 1)[0]
    process = subprocess.Popen([sys.executable,'-c',source],cwd=runtime_dir,
        env=dict(os.environ, PATH=f'{runtime_dir}:{os.environ["PATH"]}', TMPDIR=str(runtime_dir)))
    try:
        deadline = time.monotonic()+3
        while not (runtime_dir/'ready').exists() and time.monotonic()<deadline:
            time.sleep(.01)
        assert (runtime_dir/'ready').exists()
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=8)
    assert process.returncode == 130
    assert (runtime_dir/'signals').read_text() == 'I'
    assert not list(runtime_dir.glob('px4_balloon_*'))


@pytest.mark.parametrize('parent_exits', [True, False])
def test_supervisor_stops_descendants_before_removing_runtime(runtime_dir, parent_exits):
    # A ROS launch process can exit/crash while a descendant still owns files.
    fake = runtime_dir / 'ros2'
    fake.write_text(f'#!{sys.executable}\n'
                    'import os,subprocess,sys\n'
                    'from pathlib import Path\n'
                    'p=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"])\n'
                    'Path(os.environ["PID_FILE"]).write_text(str(p.pid))\n'
                    + ('' if parent_exits else 'import time;time.sleep(60)\n'))
    fake.chmod(0o700)
    source = LAUNCHER.read_text().split("<<'PY'\n", 1)[1].rsplit('\nPY', 1)[0]
    marker = runtime_dir / 'child.pid'
    process = subprocess.Popen([sys.executable, '-c', source], text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env=dict(os.environ, PATH=f'{runtime_dir}:{os.environ["PATH"]}',
                                        TMPDIR=str(runtime_dir), PID_FILE=str(marker)))
    child = None
    try:
        if not parent_exits:
            deadline = time.monotonic() + 3
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(.01)
            assert marker.exists(), 'fake ROS launch did not start'
            process.terminate()
        stdout, stderr = process.communicate(timeout=8)
        assert process.returncode == (0 if parent_exits else 143), stderr
        child = int(marker.read_text())
        assert not running(child), 'ROS launch exited but its descendant is still running'
        runtime = Path(stdout.split('Private simulation runtime (removed on exit): ', 1)[1].splitlines()[0])
        assert not runtime.exists()
    finally:
        if process.poll() is None:
            process.kill(); process.wait()
        if child is None and marker.exists():
            child = int(marker.read_text())
        if child is not None and running(child):
            os.kill(child, signal.SIGKILL)


@pytest.mark.parametrize('custom', [False, True])
def test_gazebo_video_profile_preserves_namespace_and_user_config(tmp_path, custom):
    root = tmp_path / 'simulation workspace'
    profile = copy_video_transport(root)
    launcher = shutil.copy(LAUNCHER, root/'tools')
    (root/'install').mkdir()
    (root/'install/local_setup.bash').touch()
    stub = tmp_path/'shell_stubs'
    stub.write_text('source() { :; }\nros2() { echo "$PWD/install/$3"; }\n')
    unshare = tmp_path/'unshare'
    unshare.write_text('#!/bin/sh\nprintf "%s\\n" "$*" "$ROS_LOCALHOST_ONLY" "$FASTRTPS_DEFAULT_PROFILES_FILE"\n')
    unshare.chmod(0o700)
    env = dict(BASH_ENV=str(stub), PATH=f'{tmp_path}:{os.environ["PATH"]}', JOL_NVIDIA='0')
    if custom:
        env['FASTRTPS_DEFAULT_PROFILES_FILE'] = '/custom profile'
    run = subprocess.run([launcher, '--exec', 'true'], text=True, capture_output=True,
                         env=env, timeout=5)
    assert run.returncode == 0, run.stderr
    command, localhost, selected = run.stdout.split('\n')[:3]
    assert '--net' in command and 'ip link set lo up' in command and localhost == '1'
    assert selected == ('/custom profile' if custom else str(profile))


def test_project_lock_rejects_second_launcher_without_starting_ros(tmp_path):
    # Exercise a real directory lock without contending with an active user's simulator.
    launcher = tmp_path / 'tools' / LAUNCHER.name
    launcher.parent.mkdir()
    shutil.copy(LAUNCHER, launcher)
    descriptor = os.open(tmp_path, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([str(launcher), '--exec', 'true'], text=True,
                                capture_output=True, timeout=10)
        assert result.returncode == 75
        assert 'already running' in result.stderr
    finally:
        os.close(descriptor)


def test_usb_preview_rejects_duplicate_without_opening_camera(tmp_path):
    workspace = tmp_path / 'workspace'
    copy_video_transport(workspace)
    launcher = workspace / 'tools/run_usb_balloon.sh'
    shutil.copyfile(LAUNCHER.with_name('run_usb_balloon.sh'), launcher)
    launcher.chmod(0o700)
    marker = tmp_path / 'ready'
    fake_python = tmp_path / 'python3'
    fake_python.write_text(f'#!{sys.executable}\n'
                           'import os,sys,time\n'
                           'from pathlib import Path\n'
                           'if "--help" in sys.argv: sys.exit(0)\n'
                           'Path(os.environ["READY_FILE"]).touch()\n'
                           'time.sleep(30)\n')
    fake_python.chmod(0o700)
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { :; }\n')
    env = dict(os.environ, BASH_ENV=str(stub), READY_FILE=str(marker),
               PATH=str(tmp_path)+os.pathsep+os.environ['PATH'])
    first = subprocess.Popen(['bash', str(launcher)], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists(), 'fake preview did not start'
        result = subprocess.run([str(launcher), '--seconds', '1'], text=True,
                                capture_output=True, timeout=5, env=env)
        assert result.returncode == 75
        assert 'Camera preview is already running' in result.stderr
    finally:
        first.terminate()
        first.communicate(timeout=5)
    # The inherited lock is released when the preview exits.
    result = subprocess.run([str(launcher), '--help'], env=env, timeout=5,
                            capture_output=True)
    assert result.returncode == 0


@pytest.mark.parametrize('mode', ['run', 'help_without_model', 'missing_model', 'missing_python'])
def test_yolo_usb_wrapper_uses_selected_python_and_local_model(tmp_path, mode):
    workspace = tmp_path / 'workspace with spaces'
    copy_video_transport(workspace)
    for name in ('run_usb_balloon.sh', 'run_usb_balloon_yolo.sh'):
        launcher = workspace / 'tools' / name
        shutil.copyfile(LAUNCHER.with_name(name), launcher)
        launcher.chmod(0o700)
    fake_python = tmp_path / 'Python with spaces'
    fake_python.write_text(f'#!{sys.executable}\n'
                           'import json,os,sys\n'
                           'print(json.dumps({"argv":sys.argv[1:], "env":{k:os.environ[k] '
                           'for k in ("YOLO_AUTOINSTALL","YOLO_OFFLINE","OMP_NUM_THREADS",'
                           '"OPENBLAS_NUM_THREADS")}}))\n')
    fake_python.chmod(0o700)
    model = tmp_path / 'balloon model.pt'
    model.touch()
    if mode in ('help_without_model', 'missing_model'):
        model.unlink()
    elif mode == 'missing_python':
        fake_python.unlink()
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { :; }\n')
    env = dict(os.environ, BASH_ENV=str(stub), BALLOON_YOLO_PYTHON=str(fake_python),
               BALLOON_YOLO_MODEL=str(model), BALLOON_PYTHON='/must/not/run',
               OMP_NUM_THREADS='', OPENBLAS_NUM_THREADS='')
    extra = (['--help'] if mode == 'help_without_model'
             else ['--device', '/video path', '--yolo-device', '0', '--seconds', '1'])
    result = subprocess.run([str(workspace / 'tools/run_usb_balloon_yolo.sh'), *extra],
                            env=env, capture_output=True, text=True, timeout=5)
    if mode in ('missing_model', 'missing_python'):
        assert result.returncode == 2
        assert result.stdout == ''
        assert ('model was not found' if mode == 'missing_model' else 'not executable') in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        invocation = json.loads(result.stdout)
        assert invocation['argv'] == [
            '-m', 'balloon_locator.usb_balloon_tracker', '--detector-backend', 'yolo_opencv',
            '--yolo-model-path', str(model), '--yolo-class-id', '0', '--yolo-device', 'cpu', *extra]
        assert invocation['env'] == {'YOLO_AUTOINSTALL': 'False', 'YOLO_OFFLINE': 'True',
                                     'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1'}


@pytest.mark.parametrize('gpu_available', [True, False])
@pytest.mark.parametrize('override_cpu', [True, False])
def test_yolo_wrapper_prefers_installed_gpu_environment_and_keeps_cpu_override(
        tmp_path, gpu_available, override_cpu):
    workspace = tmp_path / 'workspace'
    (workspace / 'tools').mkdir(parents=True)
    gpu = tmp_path / 'gpu python'
    cpu = tmp_path / 'cpu python'
    for executable in ([cpu, gpu] if gpu_available else [cpu]):
        executable.touch()
        executable.chmod(0o700)
    wrapper = workspace / 'tools/run_usb_balloon_yolo.sh'
    # Substitute only installation locations; execute the real selection logic.
    source = LAUNCHER.with_name(wrapper.name).read_text()
    source = source.replace('$HOME/.venvs/balloon-cu128/bin/python', str(gpu))
    source = source.replace('$HOME/.venvs/balloon/bin/python', str(cpu))
    wrapper.write_text(source)
    wrapper.chmod(0o700)
    capture = workspace / 'tools/run_usb_balloon.sh'
    capture.write_text(f'#!{sys.executable}\nimport os,sys,json\n'
                       'print(json.dumps(dict(python=os.environ["BALLOON_PYTHON"], '
                       'argv=sys.argv[1:])))\n')
    capture.chmod(0o700)
    model = tmp_path / 'model.pt'
    model.touch()
    env = dict(os.environ, BALLOON_YOLO_MODEL=str(model))
    env.pop('BALLOON_YOLO_PYTHON', None)
    args = ['--yolo-device', 'cpu', '--no-yolo-batch-rois'] if override_cpu else []
    result = subprocess.run([str(wrapper), *args], env=env, capture_output=True,
                            text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    invocation = json.loads(result.stdout)
    assert invocation['python'] == str(gpu if gpu_available else cpu)
    argv = invocation['argv']
    devices = [argv[i+1] for i, value in enumerate(argv) if value == '--yolo-device']
    assert devices[-1] == ('cpu' if override_cpu or not gpu_available else '0')
    batches = [value for value in argv if value in ('--yolo-batch-rois', '--no-yolo-batch-rois')]
    assert (batches[-1] == '--yolo-batch-rois' if batches else False) is (gpu_available and not override_cpu)


@pytest.fixture(params=['run_usb_balloon.sh', 'run_sensor_sim.sh'])
def video_transport_launcher(tmp_path, request):
    workspace = tmp_path / 'workspace with spaces'
    profile = copy_video_transport(workspace)
    launcher = workspace / 'tools' / request.param
    shutil.copyfile(LAUNCHER.with_name(request.param), launcher)
    launcher.chmod(0o700)
    fake_python = tmp_path / 'Python with spaces'
    fake_python.write_text(f'#!{sys.executable}\n'
                           'import json,os,sys\n'
                           f'keys={(*USER_DDS_PROFILE_VARS, "RMW_IMPLEMENTATION", "ROS_LOCALHOST_ONLY")!r}\n'
                           'print(json.dumps({"argv":sys.argv[1:], "env":{k:os.environ[k] '
                           'for k in keys if k in os.environ}}))\n')
    fake_python.chmod(0o700)
    stub = tmp_path / 'shell_stubs'
    stub.write_text('source() { :; }\n')
    env = dict(os.environ, BASH_ENV=str(stub), BALLOON_PYTHON=str(fake_python))
    for key in (*USER_DDS_PROFILE_VARS, 'RMW_IMPLEMENTATION', 'ROS_LOCALHOST_ONLY'):
        env.pop(key, None)
    return launcher, profile, env


@pytest.mark.parametrize('rmw', [None, '', 'rmw_fastrtps_cpp'])
def test_preview_uses_local_large_frame_transport_by_default(video_transport_launcher, rmw):
    launcher, profile, env = video_transport_launcher
    if rmw is not None:
        env['RMW_IMPLEMENTATION'] = rmw
    # The XML enforces local transport; ROS_LOCALHOST_ONLY=1 must not override
    # its loopback transport and shared-memory sizing in Fast DDS.
    env['ROS_LOCALHOST_ONLY'] = '1'
    if launcher.name == 'run_sensor_sim.sh':
        module, options = 'balloon_locator.sensor_sim', ['--headless']
    else:
        module, options = 'balloon_locator.usb_balloon_tracker', ['--device', '/video path']
    result = subprocess.run([str(launcher), *options], env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    invocation = json.loads(result.stdout)
    assert invocation['argv'] == ['-m', module, *options]
    assert invocation['env']['FASTRTPS_DEFAULT_PROFILES_FILE'] == str(profile)
    assert invocation['env']['ROS_LOCALHOST_ONLY'] == '0'
    assert all(key not in invocation['env'] for key in USER_DDS_PROFILE_VARS[1:])


@pytest.mark.parametrize(('overrides', 'localhost'), [
    *[({key: value}, '1') for key in USER_DDS_PROFILE_VARS for value in ('', '/custom profile')],
    ({'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp'}, '1'),
    ({'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp', 'ROS_LOCALHOST_ONLY': '0'}, '0'),
    ({'RMW_IMPLEMENTATION': 'rmw_cyclonedds_cpp', 'ROS_LOCALHOST_ONLY': ''}, '1'),
    ({'FASTRTPS_DEFAULT_PROFILES_FILE': '/custom profile', 'ROS_LOCALHOST_ONLY': '0'}, '0'),
])
def test_preview_preserves_user_transport(video_transport_launcher, overrides, localhost):
    launcher, profile, env = video_transport_launcher
    env.update(overrides)
    # A custom transport must remain usable without the automatic profile.
    profile.unlink()
    result = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)['env']
    assert actual['ROS_LOCALHOST_ONLY'] == ('1' if launcher.name == 'run_sensor_sim.sh' else localhost)
    for key in (*USER_DDS_PROFILE_VARS, 'RMW_IMPLEMENTATION'):
        if key in overrides:
            assert actual[key] == overrides[key]
        else:
            assert key not in actual


@pytest.mark.parametrize('file_state', ['missing', 'empty'])
def test_preview_rejects_invalid_default_transport_profile(video_transport_launcher, file_state):
    launcher, profile, env = video_transport_launcher
    if file_state == 'missing':
        profile.unlink()
    else:
        profile.write_bytes(b'')
    result = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert result.stdout == '', 'the camera must not start without its required transport profile'
    assert profile.name in result.stderr


@pytest.mark.parametrize('localhost', [None, '0'])
def test_preview_preserves_working_directory_dds_profile(video_transport_launcher, localhost):
    launcher, profile, env = video_transport_launcher
    workspace = launcher.parent.parent
    (workspace / 'DEFAULT_FASTRTPS_PROFILES.xml').write_text('<profiles/>')
    profile.unlink()  # The automatic profile is not required for a custom transport.
    if localhost is not None:
        env['ROS_LOCALHOST_ONLY'] = localhost
    result = subprocess.run([str(launcher)], cwd=workspace, env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)['env']
    assert actual['ROS_LOCALHOST_ONLY'] == ('1' if launcher.name == 'run_sensor_sim.sh' else localhost or '1')
    assert all(key not in actual for key in USER_DDS_PROFILE_VARS)


def test_video_profile_limits_udp_to_loopback_and_sizes_shared_memory_for_720p_and_1080p():
    root = ET.parse(VIDEO_PROFILE).getroot()
    # Ignore only the XML namespace, keeping the actual transport relationships.
    for element in root.iter():
        element.tag = element.tag.rsplit('}', 1)[-1]
    transports = {element.findtext('transport_id'): element
                  for element in root.findall('.//transport_descriptor')}
    assert {element.findtext('type') for element in transports.values()} == {'UDPv4', 'SHM'}
    for element in transports.values():
        if element.findtext('type') == 'UDPv4':
            assert [item.text for item in element.findall('interfaceWhiteList/address')] == ['127.0.0.1']
        else:
            segment_bytes = int(element.findtext('segment_size'))
            assert segment_bytes >= 32 * 1024 * 1024
            assert segment_bytes > 2 * 1920 * 1080 * 3
            assert 1920 * 1080 * 3 <= int(element.findtext('maxMessageSize')) < segment_bytes
    participants = root.findall('.//participant')
    assert len(participants) == 1
    participant = participants[0]
    assert participant.get('is_default_profile') == 'true'
    assert participant.findtext('rtps/useBuiltinTransports') == 'false'
    assert {item.text for item in participant.findall('rtps/userTransports/transport_id')} == set(transports)
