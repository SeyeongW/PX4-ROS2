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
USB_VIDEO_PROFILE = LAUNCHER.parent.parent / 'balloon_locator/config/fastdds_local_video.xml'
USER_DDS_PROFILE_VARS = (
    'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE',
    'FASTDDS_ENVIRONMENT_FILE',
)


@pytest.mark.parametrize('through_alias', [False, True])
def test_field_station_starts_video_and_ui_with_gimbal_paused(tmp_path, through_alias):
    workspace = tmp_path / 'field station with spaces'
    tools = workspace / 'tools'
    tools.mkdir(parents=True)
    launcher = tools / 'run_field_station.sh'
    shutil.copyfile(LAUNCHER.with_name(launcher.name), launcher)
    wrapper = tools / 'run_usb_balloon_yolo.sh'
    wrapper.write_text(f'#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    wrapper.chmod(0o700)
    entry = launcher
    if through_alias:
        entry = tmp_path / 'balloon-station'
        entry.symlink_to(launcher)
    device = '/offline/gimbal with spaces'
    result = subprocess.run(['bash', str(entry), '--width', '1280', '--height', '720',
                             '--balloon-diameter-m', '0.45'],
        env=dict(os.environ, BALLOON_GIMBAL_DEVICE=device, BALLOON_ROUGH_ZOOM_REFERENCE=''),
        text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        '--width', '1920', '--height', '1080', '--input-fps', '30', '--viewer', 'dashboard',
        '--gimbal-serial', device, '--gimbal-start-paused', '--max-rate', '23',
        '--rough-path-preview', '--balloon-diameter-m', '0.20',
        '--width', '1280', '--height', '720', '--balloon-diameter-m', '0.45']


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
    env = dict(os.environ)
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
    env = dict(os.environ)
    env.pop('BALLOON_ONBOARD_PREVIEW', None)
    if setting is not None:
        env['BALLOON_ONBOARD_PREVIEW'] = setting
    result = subprocess.run(['bash', str(launcher), '--help'], env=env,
                            text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '0'


@pytest.mark.parametrize('selection', ['default', 'absent', 'disabled', 'explicit', 'profile'])
def test_field_station_loads_only_local_preview_reference(tmp_path, selection):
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
    options = {'disabled': ['--no-rough-zoom-reference'],
               'explicit': ['--rough-zoom-reference', '/another/reference.json'],
               'profile': ['--field-profile', '/field/profile.json']}.get(selection, [])
    env = dict(os.environ, XDG_CONFIG_HOME=str(config))
    env.pop('BALLOON_ROUGH_ZOOM_REFERENCE', None)
    env.pop('BALLOON_FIELD_PROFILE', None)
    result = subprocess.run(['bash', str(launcher), *options], env=env,
                            text=True, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    if selection == 'default':
        assert args[args.index('--rough-zoom-reference')+1] == str(reference)
    elif selection == 'explicit':
        assert args.count('--rough-zoom-reference') == 1
        assert args[args.index('--rough-zoom-reference')+1] == '/another/reference.json'
    else:
        assert '--rough-zoom-reference' not in args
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


@pytest.mark.parametrize('selection', ['default', 'selected', 'missing', 'empty'])
def test_sensor_sim_uses_explicit_python_without_silent_fallback(tmp_path, selection):
    workspace = tmp_path / 'workspace with spaces'
    (workspace / 'tools').mkdir(parents=True)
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


def test_project_lock_rejects_second_launcher_without_starting_ros():
    descriptor = os.open(LAUNCHER.parent.parent, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = subprocess.run([str(LAUNCHER), '--exec', 'true'], text=True,
                                capture_output=True, timeout=10)
        assert result.returncode == 75
        assert 'already running' in result.stderr
    finally:
        os.close(descriptor)


def test_usb_preview_rejects_duplicate_without_opening_camera(tmp_path):
    workspace = tmp_path / 'workspace'
    (workspace / 'tools').mkdir(parents=True)
    (workspace / 'balloon_locator').mkdir()
    (workspace / 'balloon_locator/config').mkdir()
    shutil.copyfile(USB_VIDEO_PROFILE, workspace / 'balloon_locator/config' / USB_VIDEO_PROFILE.name)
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
    (workspace / 'tools').mkdir(parents=True)
    (workspace / 'balloon_locator').mkdir()
    (workspace / 'balloon_locator/config').mkdir()
    shutil.copyfile(USB_VIDEO_PROFILE, workspace / 'balloon_locator/config' / USB_VIDEO_PROFILE.name)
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


@pytest.fixture
def usb_transport_launcher(tmp_path):
    workspace = tmp_path / 'workspace with spaces'
    (workspace / 'tools').mkdir(parents=True)
    (workspace / 'balloon_locator/config').mkdir(parents=True)
    launcher = workspace / 'tools/run_usb_balloon.sh'
    shutil.copyfile(LAUNCHER.with_name('run_usb_balloon.sh'), launcher)
    launcher.chmod(0o700)
    profile = workspace / 'balloon_locator/config' / USB_VIDEO_PROFILE.name
    shutil.copyfile(USB_VIDEO_PROFILE, profile)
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
def test_usb_preview_uses_local_large_frame_transport_by_default(usb_transport_launcher, rmw):
    launcher, profile, env = usb_transport_launcher
    if rmw is not None:
        env['RMW_IMPLEMENTATION'] = rmw
    # The XML enforces local transport; ROS_LOCALHOST_ONLY=1 must not override
    # its loopback transport and shared-memory sizing in Fast DDS.
    env['ROS_LOCALHOST_ONLY'] = '1'
    result = subprocess.run([str(launcher), '--device', '/video path'], env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    invocation = json.loads(result.stdout)
    assert invocation['argv'] == ['-m', 'balloon_locator.usb_balloon_tracker',
                                  '--device', '/video path']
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
def test_usb_preview_preserves_user_transport(usb_transport_launcher, overrides, localhost):
    launcher, profile, env = usb_transport_launcher
    env.update(overrides)
    # A custom transport must remain usable without the automatic profile.
    profile.unlink()
    result = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)['env']
    assert actual['ROS_LOCALHOST_ONLY'] == localhost
    for key in (*USER_DDS_PROFILE_VARS, 'RMW_IMPLEMENTATION'):
        if key in overrides:
            assert actual[key] == overrides[key]
        else:
            assert key not in actual


def test_usb_preview_rejects_missing_default_transport_profile(usb_transport_launcher):
    launcher, profile, env = usb_transport_launcher
    profile.unlink()
    result = subprocess.run([str(launcher)], env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 2
    assert result.stdout == '', 'the camera must not start without its required transport profile'
    assert profile.name in result.stderr


@pytest.mark.parametrize('localhost', [None, '0'])
def test_usb_preview_preserves_working_directory_dds_profile(usb_transport_launcher, localhost):
    launcher, profile, env = usb_transport_launcher
    workspace = launcher.parent.parent
    (workspace / 'DEFAULT_FASTRTPS_PROFILES.xml').write_text('<profiles/>')
    profile.unlink()  # The automatic profile is not required for a custom transport.
    if localhost is not None:
        env['ROS_LOCALHOST_ONLY'] = localhost
    result = subprocess.run([str(launcher)], cwd=workspace, env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    actual = json.loads(result.stdout)['env']
    assert actual['ROS_LOCALHOST_ONLY'] == (localhost or '1')
    assert all(key not in actual for key in USER_DDS_PROFILE_VARS)


def test_usb_video_profile_limits_udp_to_loopback_and_sizes_shared_memory_for_720p():
    root = ET.parse(USB_VIDEO_PROFILE).getroot()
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
            assert segment_bytes > 2 * 1280 * 720 * 3
            assert 1280 * 720 * 3 <= int(element.findtext('maxMessageSize')) < segment_bytes
    participants = root.findall('.//participant')
    assert len(participants) == 1
    participant = participants[0]
    assert participant.get('is_default_profile') == 'true'
    assert participant.findtext('rtps/useBuiltinTransports') == 'false'
    assert {item.text for item in participant.findall('rtps/userTransports/transport_id')} == set(transports)
