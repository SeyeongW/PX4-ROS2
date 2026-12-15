"""Real prepare CLI/receiver/UI over two PTYs; no USB, SSH, FC or flight IO."""
import json
import os
from contextlib import closing
from pathlib import Path
import select
import shutil
import signal
import sys
import tempfile
import threading
import time
import tty

import pytest
from std_msgs.msg import String

from balloon_locator import station_prepare as prepare
from test_hardware_ui import fixed_local_path, pump_until, screen


# Only device identity/path and SSH transport are substituted. Profiling observes
# the real Receiver after calls return; it cannot renew a lease or clear memory.
RUNNER = r'''
import json, os, shlex, sys, time
from pathlib import Path
from balloon_locator import station_prepare as prepare

role = sys.argv.pop(1)
root = Path(os.environ['PREPARE_TEST_ROOT'])
diagnostics = open(root / (role + '.jsonl'), 'a', buffering=1)

def record(event, **values):
    diagnostics.write(json.dumps(dict(event=event, at=time.monotonic(), pid=os.getpid(), **values))+'\n')

record('started')
real_open = prepare.preflight.open_radio
def open_pty(device, baud):
    assert device == prepare.preflight.DEFAULT_DEVICE
    return real_open(os.environ['PREPARE_TEST_' + role.upper() + '_PTY'], baud)

def pty_identity(device):
    assert device == prepare.preflight.DEFAULT_DEVICE
    return 'pass', 'test CH340 mapped to private PTY', {}

prepare.preflight.port_readiness = pty_identity
prepare.preflight.open_radio = open_pty
real_ssh_args = prepare.preflight.ssh_args
def local_transport(*args):
    remote_command = real_ssh_args(*args)[-1]
    return [sys.executable, '-u', __file__, 'remote', remote_command]
prepare.preflight.ssh_args = local_transport

def observe(frame, event, result):
    is_prepare = frame.f_globals.get('PAYLOAD_TYPE') == prepare.PAYLOAD_TYPE
    if event == 'call' and is_prepare and frame.f_code.co_name == 'remote_respond':
        # The real stdin bootstrap creates fresh modules. Substitute only device
        # discovery/opening before its remote responder runs, never its math.
        frame.f_globals['preflight'].port_readiness = pty_identity
        frame.f_globals['preflight'].open_radio = open_pty
    if (event == 'call' and frame.f_code.co_name == 'cancel'
            and is_prepare
            and 'signum' in frame.f_locals):
        record('received_signal', signum=frame.f_locals['signum'])
    if event != 'return':
        return
    owner = frame.f_locals.get('self')
    receiver_type = frame.f_globals.get('Receiver') if is_prepare else None
    if isinstance(receiver_type, type) and isinstance(owner, receiver_type):
        if frame.f_code.co_name == 'handle' and isinstance(result, dict):
            request = frame.f_locals['request']
            record('handled', operation=request.get('o'), sequence=request.get('q'),
                   ok=result.get('ok'), last_request=owner.last_request)
        elif frame.f_code.co_name == 'release':
            record('memory_cleared', reason=owner.release_reason, last_request=owner.last_request,
                   envelope=owner.envelope, data_bytes=len(owner.data), cache_entries=len(owner.cache),
                   expected_hash=owner.expected_hash, byte_count=owner.byte_count, finished=owner.finished)
    elif is_prepare and frame.f_code.co_name == 'emit':
        record('emitted', packet=frame.f_locals['value'])

if role == 'remote':
    source = sys.stdin.read()
    assert source == prepare.bootstrap()
    arguments = shlex.split(sys.argv[1])[2:]
else:
    assert role == 'local'
    arguments = sys.argv[1:]
sys.setprofile(observe)
try:
    if role == 'remote':
        sys.argv = [sys.argv[0], *arguments]
        exec(compile(source, '<ssh-stdin>', 'exec'), {'__name__': '__main__'})
        raise AssertionError('bootstrap must exit through main')
    else:
        code = prepare.main(arguments)
finally:
    sys.setprofile(None)
    record('exited')
    diagnostics.close()
sys.exit(code)
'''


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, tmp_path):
    monkeypatch.setenv('ROS_DOMAIN_ID', '230')
    monkeypatch.setenv('ROS_LOCALHOST_ONLY', '1')
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    monkeypatch.setenv('PYTHONDONTWRITEBYTECODE', '1')
    monkeypatch.setenv('ROS_LOG_DIR', str(tmp_path / 'ros-log'))
    yield
    shutil.rmtree(tmp_path, ignore_errors=True)


class RadioBridge:
    def __init__(self):
        self.ends = [os.openpty(), os.openpty()]
        for _, slave in self.ends:
            tty.setraw(slave)
        self.paths = [os.ttyname(slave) for _, slave in self.ends]
        self.disconnected = threading.Event()
        self.stopped = threading.Event()
        self.packets, self.errors = [], []
        self.thread = threading.Thread(target=self.forward, daemon=True)
        self.thread.start()

    def forward(self):
        masters = [master for master, _ in self.ends]
        decoders = [prepare.codec(None, prepare.preflight.LOCAL_ID) for _ in masters]
        try:
            while not self.stopped.is_set():
                for source in select.select(masters, [], [], .01)[0]:
                    index = masters.index(source)
                    data = os.read(source, 4096)
                    forwarded = not self.disconnected.is_set()
                    for message in decoders[index].parse_buffer(data) or ():
                        self.packets.append(dict(direction=('request', 'response')[index],
                            forwarded=forwarded, kind=message.get_type(),
                            payload_type=getattr(message, 'payload_type', None),
                            packet=prepare.decode(message, remote=index == 0)))
                    if forwarded:
                        assert os.write(masters[1-index], data) == len(data)
        except BaseException as error:
            self.errors.append(repr(error))

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=1.)
        for pair in self.ends:
            for fd in pair:
                os.close(fd)
        assert not self.thread.is_alive()
        assert not self.errors


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture
def prepare_source():
    return fixed_local_path


@pytest.fixture
def transport(screen, prepare_source, monkeypatch, tmp_path):
    node, window = screen()
    packet = prepare_source(node)
    with closing(RadioBridge()) as bridge, tempfile.TemporaryDirectory(prefix='prepare-', dir=tmp_path) as temporary:
        root = Path(temporary)
        runner = root / 'runner.py'
        runner.write_text(RUNNER)
        monkeypatch.setenv('PREPARE_TEST_ROOT', temporary)
        for role, path in zip(('LOCAL', 'REMOTE'), bridge.paths):
            monkeypatch.setenv('PREPARE_TEST_' + role + '_PTY', path)
        window.prepare.command = [sys.executable, '-u', str(runner), 'local', '--hold']

        def rows(role):
            path = root / (role + '.jsonl')
            # The child can be in the middle of a line while the UI pumps events.
            lines = path.read_text().splitlines(keepends=True) if path.exists() else []
            return [json.loads(line) for line in lines if line.endswith('\n')]

        deadline = time.monotonic() + 15.

        def wait(predicate):
            try:
                pump_until(predicate, timeout=max(0., deadline-time.monotonic()))
            except AssertionError:
                pytest.fail(repr(dict(detail=window.prepare.detail, stderr=window.prepare._stderr,
                                      local=rows('local'), remote=rows('remote'))))

        try:
            assert window.start_prepare()
            wait(lambda: window.prepare.held or not window.prepare.running)
            assert window.prepare.held, (window.prepare.detail, window.prepare._stderr)
            assert window.prepare._heartbeat_seq == 1
            assert window.prepare.success and window.prepare.running
            assert not window.static_buttons['static_launch'].isEnabled()
            yield node, window, packet, bridge, rows, wait
        finally:
            try:
                window.prepare.shutdown_after_event_loop()
                assert not window.prepare.running
            finally:
                # SIGKILL leaves the remote in its own session. Tests await its
                # lease/exit above; this forced cleanup is only a failure fallback.
                remote = rows('remote')
                if remote:
                    pid = remote[0]['pid']
                    if alive(pid):
                        os.killpg(pid, signal.SIGTERM)
                        until = time.monotonic() + .7
                        while alive(pid) and time.monotonic() < until:
                            time.sleep(.01)
                        if alive(pid):
                            os.killpg(pid, signal.SIGKILL)
                            until = time.monotonic() + 1.
                            while alive(pid) and time.monotonic() < until:
                                time.sleep(.01)
                    assert not alive(pid)


def assert_cleared(rows, reason, *, allow_parent_cleanup=False):
    cleared = next(row for row in rows('remote') if row['event'] == 'memory_cleared')
    elapsed = cleared['at'] - cleared['last_request']
    if allow_parent_cleanup and cleared['reason'] == 'failed':
        # RF is cut but the control process is alive: its TERM/finally cleanup
        # may safely clear memory before the independent receiver lease expires.
        assert any(row['event'] == 'received_signal' and row['signum'] == signal.SIGTERM
                   and row['at'] <= cleared['at'] for row in rows('remote'))
        assert 0. < elapsed <= prepare.LEASE_SECONDS + .5
    else:
        assert cleared['reason'] == reason, cleared
        if reason == 'link_lost':
            assert prepare.LEASE_SECONDS <= elapsed < prepare.LEASE_SECONDS + .5
    assert cleared['envelope'] is None and cleared['expected_hash'] is None
    assert cleared['byte_count'] is None and cleared['finished'] is True
    assert cleared['data_bytes'] == cleared['cache_entries'] == 0
    return cleared


def assert_no_flight(window, bridge):
    assert not window.prepare.held and not window.prepare.success
    assert window.prepare.result is None
    assert not window.static_buttons['static_launch'].isEnabled()
    assert bridge.packets and not bridge.errors
    assert {row['kind'] for row in bridge.packets} == {'TUNNEL'}
    assert {row['payload_type'] for row in bridge.packets} == {prepare.PAYLOAD_TYPE}
    assert {row['packet'].get('o') for row in bridge.packets if row['direction'] == 'request'} <= {
        'begin', 'part', 'commit', 'keep', 'cancel'}


def test_bidirectional_radio_loss_revokes_ui_and_clears_real_receiver(transport):
    _, window, _, bridge, rows, wait = transport
    bridge.disconnected.set()
    wait(lambda: not window.prepare.held)
    assert not window.prepare.success
    wait(lambda: not window.prepare.running)
    assert window.prepare.release['remote_cleared'] is False
    assert '해제 미확인' in window.prepare_summary.text()
    assert_cleared(rows, 'link_lost', allow_parent_cleanup=True)
    cancel = [row for row in bridge.packets if row['packet'].get('o') == 'cancel']
    assert cancel and not any(row['forwarded'] for row in cancel)
    assert not any(row['direction'] == 'response' and row['packet'].get('q') == prepare.CANCEL_SEQUENCE
                   for row in bridge.packets)
    assert_no_flight(window, bridge)


@pytest.mark.parametrize('cause', ['video_lost', 'lock_lost', 'static_abort', 'static_unlock', 'close'])
def test_binding_loss_or_user_stop_clears_remote_via_real_rf_cancel(transport, cause):
    node, window, packet, bridge, rows, wait = transport
    if cause == 'video_lost':
        packet['video'] = 'lost'
    elif cause == 'lock_lost':
        packet['gimbal_control']['phase'] = 'lock_lost'
    if cause in ('video_lost', 'lock_lost'):
        node.receive_usb_status(String(data=json.dumps(packet)))
        window.refresh()
    elif cause == 'close':
        window.close()
    else:
        window.refresh()
        assert window.static_buttons[cause].isEnabled()
        window.static_buttons[cause].click()
    assert not window.prepare.held and not window.prepare.success
    wait(lambda: not window.prepare.running)
    assert window.prepare.release['remote_cleared'] is True
    assert 'Pi 폐기 확인' in window.prepare_summary.text()
    assert_cleared(rows, 'cancelled')
    assert any(row['direction'] == 'response' and row['forwarded']
               and row['packet'].get('q') == prepare.CANCEL_SEQUENCE
               and row['packet'].get('s') == 'cleared' for row in bridge.packets)
    assert_no_flight(window, bridge)


def test_client_sigkill_revokes_ui_and_remote_lease_exits_without_cancel(transport):
    _, window, _, bridge, rows, wait = transport
    remote_pid = rows('remote')[0]['pid']
    os.kill(int(window.prepare.process.processId()), signal.SIGKILL)
    wait(lambda: not window.prepare.running)
    assert window.prepare.release is None
    assert '해제 미확인' in window.prepare_summary.text()
    assert_no_flight(window, bridge)
    wait(lambda: any(row['event'] == 'exited' for row in rows('remote')))
    wait(lambda: not alive(remote_pid))
    assert_cleared(rows, 'link_lost')
    assert not any(row['event'] == 'received_signal' for row in rows('remote'))
    assert not any(row['packet'].get('o') == 'cancel' for row in bridge.packets)
