"""Detached local Pi emulator + private PTYs; no hardware, network or physics."""
import base64
from copy import deepcopy
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import threading
import time
import tty
from types import SimpleNamespace

import pytest

from balloon_locator import station_ground as ground
from balloon_locator import station_prepare as prepare
from test_field_execution import inputs
from test_station_execution_transport import config_for, SerialFC, until


NONCE = '0123456789abcdef'
APPROVAL = 'a'*64


def test_default_only_checks_config_without_hardware(inputs, tmp_path):
    source = tmp_path/'config.json'
    config = config_for(inputs)
    source.write_text(json.dumps(config))
    result = subprocess.run([sys.executable, '-m', 'balloon_locator.station_ground',
                             '--config', str(source)], capture_output=True, text=True, timeout=8.)
    assert result.returncode == 0, result.stderr
    reply = json.loads(result.stdout)
    assert reply['event'] == 'config_checked'
    assert reply['config_sha256'] == ground.config_digest(config)
    assert reply['hardware_tested'] is reply['execution_enabled'] is reply['flight_ready'] is False


def test_buffered_start_then_cancel_cannot_escape_stop():
    read, write = os.pipe()
    try:
        with os.fdopen(read, 'rb') as stream:
            commands = ground.Commands(stream)
            # Both rows were read with the initial prepare line, so no further
            # fd readiness is available. The buffered cancellation must win.
            commands.pending.extend((json.dumps(dict(action='start', nonce=NONCE,
                approval_sha256=APPROVAL))+'\n'+json.dumps(dict(action='cancel'))+'\n').encode())
            with pytest.raises(KeyboardInterrupt):
                commands.check()
            assert commands.stop_reason == 'user_stop' and commands.start is None
    finally:
        os.close(write)


@pytest.mark.parametrize('payload', [dict(action='start'), dict(action='start', nonce=NONCE,
    approval_sha256=APPROVAL, extra=True), dict(action='start', nonce=NONCE, approval_sha256='oops')])
def test_invalid_command_requests_stop(payload):
    read, write = os.pipe()
    try:
        with os.fdopen(read, 'rb') as stream:
            commands = ground.Commands(stream)
            os.write(write, (json.dumps(payload)+'\n').encode())
            with pytest.raises(KeyboardInterrupt):
                commands.check()
            assert commands.stop_reason == 'invalid_ground_command'
    finally:
        os.close(write)


def test_eof_cancels_pending_start():
    read, write = os.pipe()
    os.close(write)
    with os.fdopen(read, 'rb') as stream:
        commands = ground.Commands(stream)
        commands.start = dict(action='start', nonce=NONCE, approval_sha256=APPROVAL)
        with pytest.raises(KeyboardInterrupt):
            commands.check()
        assert commands.stop_reason == 'stdin_closed' and commands.start is None


def test_duplicate_buffered_start_is_rejected():
    read, write = os.pipe()
    try:
        with os.fdopen(read, 'rb') as stream:
            commands = ground.Commands(stream)
            row = json.dumps(dict(action='start', nonce=NONCE, approval_sha256=APPROVAL))+'\n'
            commands.pending.extend((row+row).encode())
            with pytest.raises(KeyboardInterrupt):
                commands.check()
            assert commands.stop_reason == 'invalid_ground_command' and commands.start is None
    finally:
        os.close(write)


@pytest.mark.parametrize('safe, expected', [(True, 0), (False, 2)])
def test_embedded_service_uses_actual_safe_exit_for_exit_code(inputs, safe, expected):
    config = config_for(inputs)
    tail = '\n'.join(line.lstrip() for line in ground.service_source(config, NONCE).splitlines()
                     if line.lstrip().startswith(('result = helper.serve(',
                                                  'raise SystemExit(0 if result.get(')))
    calls = []

    def serve(value, nonce):
        calls.append((value, nonce))
        return dict(can_exit=safe)

    with pytest.raises(SystemExit) as ended:
        exec(tail, dict(helper=SimpleNamespace(serve=serve), json=json))
    assert ended.value.code == expected
    assert calls == [(ground.execution.validate_config(config), NONCE)]


@pytest.mark.parametrize('failure', ['dependency', 'fc_port', None])
def test_detached_startup_reports_initial_errors_or_ready_only(inputs, tmp_path, monkeypatch, failure):
    # Exercise the generated source and launcher locally. No actual SSH or port
    # is used; the real detached lifecycle is covered by ground_rig below.
    source, pidfile = tmp_path/'startup_module.py', tmp_path/'startup.pid'
    body = ('import json, os, pathlib, time\n'
            f'pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\n')
    if failure == 'dependency':
        body += 'raise ModuleNotFoundError("missing startup dependency")\n'
    else:
        body += ('def _report(value):\n'
                 ' print(json.dumps(value), flush=True)\n'
                 ' return True\n'
                 'def serve(config, nonce):\n')
        if failure == 'fc_port':
            body += ' raise OSError("mock FC port is busy")\n'
        else:
            body += (' _report(dict(event="ready", state="ready", nonce=nonce, execution_enabled=True, flight_ready=False))\n'
                     ' time.sleep(.3)\n'
                     ' _report(dict(event="finished", can_exit=True))\n'
                     ' return dict(can_exit=True)\n')
    source.write_text(body)
    monkeypatch.setattr(ground, '_MODULES', ('balloon_locator.station_execution',))
    monkeypatch.setattr(ground, 'import_module', lambda name: SimpleNamespace(__file__=str(source)))
    popen = subprocess.Popen
    monkeypatch.setattr(ground.subprocess, 'Popen', lambda argv, **kw: popen([sys.executable, '-u', '-'], **kw))
    options = SimpleNamespace(pi_host='private-test', telemetry_device='/dev/ttyUSB987654', telemetry_baud=57600)
    try:
        if failure:
            with pytest.raises(RuntimeError, match='missing startup dependency|mock FC port is busy') as error:
                ground.launch(options, config_for(inputs), NONCE)
            assert str(error.value).count('Pi_execution_startup_failed') == 1
            cause = 'missing startup dependency' if failure == 'dependency' else 'mock FC port is busy'
            assert cause in ('RuntimeError: '+str(error.value))[:128]
        else:
            reply = ground.launch(options, config_for(inputs), NONCE)
            assert reply == dict(event='spawned', nonce=NONCE, pid=int(pidfile.read_text()),
                                 startup_ready=True, flight_ready=False)
            assert process_alive(reply['pid']), 'SSH launcher completion must not wait for service exit'
        until(lambda: pidfile.exists() and not process_alive(int(pidfile.read_text())), timeout=4.)
    finally:
        if pidfile.exists() and process_alive(int(pidfile.read_text())):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)


@pytest.mark.parametrize('failure', ['malformed', 'nonce', 'oversized', 'timeout'])
def test_startup_handshake_is_bounded_and_never_kills_detached_child(inputs, tmp_path, monkeypatch, failure):
    pidfile = tmp_path/'handshake.pid'
    source = ('import json, os, pathlib, time\n'
              f'pathlib.Path({str(pidfile)!r}).write_text(str(os.getpid()))\n')
    if failure == 'malformed':
        source += 'print("not-json", flush=True)\n'
    elif failure == 'nonce':
        source += 'print(json.dumps(dict(event="ready", state="ready", nonce="0"*16, execution_enabled=True, flight_ready=False)), flush=True)\n'
    elif failure == 'oversized':
        source += 'print("x"*4097, flush=True)\n'
    source += 'time.sleep(5)\n'
    monkeypatch.setattr(ground, 'service_source', lambda *a: source)
    monkeypatch.setattr(ground, 'STARTUP_TIMEOUT_SECONDS', .1, raising=False)
    popen = subprocess.Popen
    monkeypatch.setattr(ground.subprocess, 'Popen', lambda argv, **kw: popen([sys.executable, '-u', '-'], **kw))
    options = SimpleNamespace(pi_host='private-test', telemetry_device='/dev/ttyUSB987654', telemetry_baud=57600)
    started = time.monotonic()
    try:
        with pytest.raises((RuntimeError, ValueError), match='startup'):
            ground.launch(options, config_for(inputs), NONCE)
        assert time.monotonic()-started < 2.
        assert process_alive(int(pidfile.read_text())), 'startup failure must not kill the detached process'
    finally:
        if pidfile.exists() and process_alive(int(pidfile.read_text())):
            os.kill(int(pidfile.read_text()), signal.SIGKILL)


def test_pre_stage_startup_failure_reports_cause_before_finished(inputs, monkeypatch, capsys):
    class Port:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    class Client:
        def __init__(self, *args, **kwargs): pass
        def stop(self): return dict(s='cancelled', x=True)
        def stage(self, *args): pytest.fail('startup failure must not stage or START')
    commands = SimpleNamespace(check=lambda: None, stop_reason='')
    commands.stop = lambda reason: setattr(commands, 'stop_reason', reason)
    monkeypatch.setattr(ground.prepare.preflight, 'port_readiness', lambda *a: ('pass', 'mock', {}))
    monkeypatch.setattr(ground.prepare.preflight, 'open_radio', lambda *a: Port())
    monkeypatch.setattr(ground.execution, 'ExecutionClient', Client)
    monkeypatch.setattr(ground, 'launch', lambda *a: (_ for _ in ()).throw(RuntimeError('mock FC port is busy')))
    options = SimpleNamespace(pi_host='private-test', telemetry_device='/dev/ttyUSB987654', telemetry_baud=57600)
    ground.run(options, inputs[0], config_for(inputs), commands)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]['event'] == 'error'
    assert events[0]['reason'] == 'RuntimeError: mock FC port is busy'
    assert events[0]['can_exit'] is False
    assert events[-1]['event'] == 'finished'
    assert events[-1]['reason'] == events[0]['reason']
    assert not any(row['event'] == 'staged' for row in events)


class Observations:
    def __init__(self):
        self.ready = True
        self.valid = True
        self.approvals = 0

    def status(self):
        return dict(s='prepared', r=self.ready, x=False, e='')

    def pose(self):
        return dict(v=self.valid, p=[0., 0., 0.])

    def approval(self):
        self.approvals += 1
        return dict(a=base64.urlsafe_b64encode(bytes.fromhex(APPROVAL)).decode().rstrip('='))


def test_ready_requires_fresh_pose_and_hash_and_stop_is_irreversible():
    client = Observations()
    state = ground.observe(client)
    assert state['can_start'] and state['approval_sha256'] == APPROVAL
    client.valid = False
    assert ground.observe(client)['can_start'] is False
    client.valid = True
    assert ground.observe(client, stopping=True)['can_start'] is False
    assert client.approvals == 1
    client.ready = False
    assert ground.observe(client)['can_start'] is False


def test_missing_safe_exit_bit_is_not_accepted():
    client = Observations()
    client.status = lambda: dict(s='prepared', r=True)
    with pytest.raises(ValueError, match='invalid_RF_status'):
        ground.observe(client)


class Lines:
    def __init__(self, process):
        self.process, self.pending, self.events = process, b'', []

    def next(self, predicate, timeout=10.):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            while b'\n' in self.pending:
                line, self.pending = self.pending.split(b'\n', 1)
                event = json.loads(line)
                self.events.append(event)
                if predicate(event):
                    return event
            if select.select([self.process.stdout], [], [], .05)[0]:
                chunk = os.read(self.process.stdout.fileno(), 4096)
                if not chunk:
                    raise AssertionError('ground output closed: '+repr(self.events))
                self.pending += chunk
        raise AssertionError('ground event timeout: '+repr(self.events))


def process_alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except FileNotFoundError:
        return False


@pytest.fixture
def ground_rig(inputs, tmp_path):
    """Private transport rig; caller owns/stops its ground subprocess or QProcess."""
    pairs = [os.openpty() for _ in range(3)]  # FC, ground radio, Pi radio.
    peer = bridge = None
    bridge_stop = threading.Event()
    try:
        for _, slave in pairs:
            tty.setraw(slave)
        fc_path, local_path, remote_path = [os.ttyname(slave) for _, slave in pairs]
        source = tmp_path/'execution.json'
        source.write_text(json.dumps(config_for(inputs, fc_path, remote_path)))
        # This local executable consumes the actual production SSH bootstrap.
        # Its spawned service runs the embedded source, outside the checkout.
        mockbin = tmp_path/'bin'
        mockbin.mkdir()
        pidfile = tmp_path/'detached.pid'
        ssh = mockbin/'ssh'
        ssh.write_text('#!'+sys.executable+'\nimport os, pathlib, sys\n'
            'assert sys.argv[-1] == "python3 -"\n'
            'os.environ.pop("PYTHONPATH", None)\n'
            'exec(compile(sys.stdin.read(), "<mockSSH>", "exec"))\n'
            f'pathlib.Path({str(pidfile)!r}).write_text(str(child.pid))\n')
        ssh.chmod(0o700)

        def bridge_loop():
            fds = [pairs[1][0], pairs[2][0]]
            while not bridge_stop.is_set():
                for fd in select.select(fds, [], [], .02)[0]:
                    packet = os.read(fd, 8192)
                    if packet:
                        os.write(fds[1] if fd == fds[0] else fds[0], packet)

        bridge = threading.Thread(target=bridge_loop, daemon=True)
        bridge.start()
        peer = SerialFC(pairs[0][0])
        peer.thread.start()
        # The only substituted checks map an explicitly fake local USB path to
        # the PTY. The source sent to the detached Pi is not monkeypatched.
        wrapper = ('import sys\nfrom balloon_locator import station_ground as g\n'
            'original = g.prepare.preflight.open_radio\n'
            'g.prepare.preflight.port_readiness = lambda device: ("pass", "test PTY", {})\n'
            f'g.prepare.preflight.open_radio = lambda device, baud: original({local_path!r}, baud)\n'
            'raise SystemExit(g.main())\n')
        environment = dict(os.environ, PATH=str(mockbin)+os.pathsep+os.environ['PATH'],
            PYTHONPATH=os.pathsep.join(str(Path(value).resolve())
                for value in os.environ.get('PYTHONPATH', '').split(os.pathsep) if value))
        command = [sys.executable, '-u', '-c', wrapper, '--config', str(source),
            '--execute', '--pi-host', 'private-test', '--telemetry-device', '/dev/ttyUSB987654']
        request = deepcopy(inputs[0])
        request['target_stamp_sec'] = time.time()
        yield dict(command=command, environment=environment, peer=peer, config_path=str(source),
                   pidfile=pidfile, request=request, directory=tmp_path)
    finally:
        # Test-local cleanup only: no PID or path comes from any real host.
        if 'pidfile' in locals() and pidfile.exists():
            service_pid = int(pidfile.read_text())
            if process_alive(service_pid):
                os.kill(service_pid, signal.SIGKILL)
        if peer is not None:
            peer.stopped.set()
            peer.thread.join(timeout=2.)
            assert not peer.thread.is_alive()
        bridge_stop.set()
        if bridge is not None:
            bridge.join(timeout=2.)
            assert not bridge.is_alive()
        for pair in pairs:
            for fd in pair:
                os.close(fd)


@pytest.mark.parametrize('ending', ['stdin', 'process_loss', 'wrong_hash', 'prequeued_start', 'unconfirmed'])
def test_actual_ground_bootstrap_start_and_independent_landing(ground_rig, ending):
    rig, child = ground_rig, None
    peer, command = rig['peer'], list(rig['command'])
    if ending == 'unconfirmed':
        command[3] = command[3].replace('raise SystemExit(g.main())',
            'g.STOP_WATCH_SECONDS = .1\nraise SystemExit(g.main())')
    try:
        child = subprocess.Popen(command,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=rig['environment'], start_new_session=True, cwd=rig['directory'])
        request = dict(rig['request'])
        request['target_stamp_sec'] = time.time()
        initial = json.dumps(request)+'\n'
        if ending == 'prequeued_start':
            initial += json.dumps(dict(action='start', nonce=NONCE, approval_sha256=APPROVAL))+'\n'
        child.stdin.write(initial.encode())
        child.stdin.flush()
        lines = Lines(child)
        staged = lines.next(lambda value: value.get('event') == 'staged')
        assert staged['field_profile_revision'] == 'field_test_01'
        service_pid = int(rig['pidfile'].read_text())
        assert os.getsid(service_pid) == service_pid
        assert os.getsid(service_pid) != os.getsid(child.pid)
        assert process_alive(service_pid)
        if ending == 'prequeued_start':
            finished = lines.next(lambda value: value.get('event') == 'finished')
            assert finished['can_exit'] and 'stale_or_unready_start' in finished['reason']
            assert not peer.armed
            assert child.wait(timeout=4.) == 0
            until(lambda: not process_alive(service_pid), timeout=6.)
            return
        ready = lines.next(lambda value: value.get('event') == 'execution_status' and value['can_start'])
        assert ready['position_valid'] and ready['position_ned'] == [0., 0., 0.]
        assert ready['config_sha256'] == staged['config_sha256']
        assert ready['plan_sha256'] == staged['plan_sha256']
        assert not peer.armed, 'upload/readiness must never automatically ARM'
        approval = ready['approval_sha256'] if ending != 'wrong_hash' else '0'*64
        child.stdin.write((json.dumps(dict(action='start', nonce=ready['nonce'],
                                          approval_sha256=approval))+'\n').encode())
        child.stdin.flush()
        if ending == 'wrong_hash':
            finished = lines.next(lambda value: value.get('event') == 'finished')
            assert finished['can_exit'] and 'stale_or_unready_start' in finished['reason']
            assert not peer.armed
        else:
            until(lambda: peer.armed and not peer.landed)
            if ending in ('stdin', 'unconfirmed'):
                child.stdin.close()
            else:
                child.kill()  # Only this test's ground process, never the Pi.
                child.wait(timeout=2.)
            until(peer.land_requested.is_set, timeout=6.)
            time.sleep(.3)
            assert process_alive(service_pid), 'LAND ACK alone must not end detached Pi loop'
            assert peer.armed and not peer.landed
            if ending == 'unconfirmed':
                finished = lines.next(lambda value: value.get('event') == 'finished')
                assert finished['can_exit'] is False and finished['stop_requested']
                assert child.wait(timeout=4.) == 2
                assert process_alive(service_pid), 'ground timeout must leave Pi landing loop alive'
            peer.allow_landing.set()
            if ending == 'stdin':
                finished = lines.next(lambda value: value.get('event') == 'finished')
                assert finished['can_exit'] and finished['stop_requested']
                assert finished['nonce'] == ready['nonce'] and finished['reason'] == 'stdin_closed'
        if ending not in ('process_loss', 'unconfirmed'):
            assert child.wait(timeout=4.) == 0, child.stderr.read().decode()
        until(lambda: not process_alive(service_pid), timeout=6.)
        assert not peer.errors
        sequences = [v['event_seq'] for v in lines.events if 'event_seq' in v]
        assert sequences == sorted(set(sequences))
    finally:
        # Test-local cleanup only: no PID or path comes from any real host.
        if child is not None:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=3.)
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is not None and not stream.closed:
                    stream.close()
