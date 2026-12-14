import argparse
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest
from balloon_locator import station_preflight as check
from test_field_execution import inputs
from test_station_execution_transport import config_for


def frame(seq, session='a', **changes):
    return dict(video='live', capture='streaming', usb_session_id=session,
                source_sequence=seq, result_age_sec=.05, width=1920, height=1080, **changes)


def args():
    return argparse.Namespace(pi_host='balloon-pi', telemetry_device=check.DEFAULT_DEVICE,
                              telemetry_baud=57600, status_topic='/balloon/usb_status')


def test_video_requires_current_continuous_same_session_frames():
    window = check.VideoWindow()
    for n in range(5):
        window.accept(frame(n), n*.5)
    assert window.ready(2.1)
    assert not window.ready(3.)
    window.accept(frame(5, 'restart'), 2.5)
    assert not window.ready(2.5)
    for n in range(1, 5):
        window.accept(frame(5+n, 'restart'), 2.5+n*.5)
    assert window.ready(4.6)
    window.accept(frame(9, 'restart'), 5.)  # Replay does not count as a new frame.
    assert not window.ready(5.)
    window.accept(frame(1, 'restart'), 5.5)  # Sequence rollback resets window.
    assert not window.ready(5.5)


@pytest.mark.parametrize('field,value', [('result_age_sec', 2.), ('result_age_sec', float('nan')),
                                       ('source_sequence', True), ('video', 'waiting'),
                                       ('capture', 'disconnected'), ('usb_session_id', '')])
def test_video_rejects_stale_invalid_samples(field, value):
    window = check.VideoWindow()
    for n in range(5):
        data = frame(n)
        data[field] = value
        window.accept(data, n*.5)
    assert not window.ready(2.)


def test_camera_reopen_breaks_continuity_even_if_the_app_and_counter_survive():
    window = check.VideoWindow()
    for n in range(5):
        window.accept(frame(n, capture_session=1 if n < 3 else 2, source_age_sec=.01), n*.5)
    assert not window.ready(2.) and window.samples == 2
    for n in range(5, 8):
        window.accept(frame(n, capture_session=2, source_age_sec=.01), n*.5)
    assert window.ready(3.5)


@pytest.mark.parametrize('source_age,result_age,message', [
    (.65, .01, '원본'), (-1., .05, '원본'), (.04, None, '처리'), (.02, 1.5, '처리')])
def test_capture_delay_is_distinct_from_processing_delay(source_age, result_age, message):
    window = check.VideoWindow()
    for n in range(5):
        sample = frame(n, capture_session=1, source_age_sec=source_age)
        sample['result_age_sec'] = result_age
        window.accept(sample, n*.5)
    assert not window.ready(2.)
    assert message in window.issue


def test_ethernet_images_need_valid_payload_advancing_stamp_and_fresh_receipt():
    window = check.ImageWindow()
    image = SimpleNamespace(encoding='bgr8', width=4, height=2, step=12, data=bytes(24),
                            header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)))
    for n in range(5):
        image.header.stamp.sec = n+1
        window.accept_image(image, n*.5, (n+1)*1000000000 + 50000000)
    assert window.ready(2.1)
    assert not window.ready(3.1)
    window.accept_image(image, 2.5, 5050000000)
    assert not window.ready(2.5)  # Replayed timestamp, even with fresh receipt.
    image.data = bytes(3)
    image.header.stamp.sec += 1
    window.accept_image(image, 3., 6050000000)
    assert window.samples == 0


@pytest.mark.parametrize('age_ns', [500000001, 2000000000, 365*86400*1000000000, -100000000])
def test_ethernet_rejects_old_replayed_or_future_source_stamps(age_ns):
    window = check.ImageWindow()
    image = SimpleNamespace(encoding='bgr8', width=4, height=2, step=12, data=bytes(24),
                            header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)))
    for n in range(5):
        image.header.stamp.sec = n+1
        window.accept_image(image, n*.5, (n+1)*1000000000 + age_ns)
    assert not window.ready(2.) and window.samples == 0


def test_image_check_expires_when_transport_and_wait_together_exceed_preview_limit():
    window = check.ImageWindow()
    image = SimpleNamespace(encoding='bgr8', width=4, height=2, step=12, data=bytes(24),
                            header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)))
    for n in range(5):
        image.header.stamp.sec = n + 1
        window.accept_image(image, n*.5, (n+1)*1000000000 + 250000000)
    assert window.ready(2.25)
    assert not window.ready(2.26)


def test_video_observer_uses_its_own_ros_context_and_cleans_up(monkeypatch):
    calls = []
    context = SimpleNamespace(shutdown=lambda: calls.append('context shutdown'))
    node = SimpleNamespace(create_subscription=lambda *a: None,
                           destroy_node=lambda: calls.append('node destroyed'))
    class Executor:
        def __init__(self, **kwargs):
            assert kwargs['context'] is context
        def add_node(self, added):
            assert added is node
        def spin_once(self, **kwargs):
            calls.append('spin')
        def shutdown(self):
            calls.append('executor shutdown')
    fake = SimpleNamespace(context=SimpleNamespace(Context=lambda: context),
                           init=lambda **k: None, create_node=lambda *a, **k: node,
                           executors=SimpleNamespace(SingleThreadedExecutor=Executor))
    monkeypatch.setitem(sys.modules, 'rclpy', fake)
    monkeypatch.setitem(sys.modules, 'std_msgs.msg', SimpleNamespace(String=object))
    clock = iter(n*.25 for n in range(100))
    monkeypatch.setattr(check.time, 'monotonic', lambda: next(clock))
    assert check.check_video('/test/no_hardware')[0] == 'fail'
    assert 'spin' in calls
    assert calls[-3:] == ['executor shutdown', 'node destroyed', 'context shutdown']


@pytest.mark.parametrize('device,kind', [('wlan0', 'wifi'), ('enp3s0', 'ethernet')])
def test_network_accepts_connected_wifi_or_ethernet_with_usable_address(monkeypatch, device, kind):
    responses = iter([(0, f'{device}:{kind}:connected\n', ''),
                      (0, 'fe80\\:\\:1234/64\n192.168.1.4/24\n', '')])
    calls = []
    monkeypatch.setattr(check, 'command', lambda argv, **k: calls.append(argv) or next(responses))
    state, _, metrics = check.check_wifi()
    assert state == 'pass' and metrics == dict(interface=device, addresses=['192.168.1.4'])
    assert calls[-1][-1] == device


@pytest.mark.parametrize('status_rc,row,address_rc,addresses', [
    (1, 'enp3s0:ethernet:connected', 0, '192.168.1.4/24'),
    (0, 'enp3s0:ethernet:disconnected', 0, '192.168.1.4/24'),
    (0, 'docker0:bridge:connected', 0, '172.17.0.1/16'),
    (0, 'enp3s0:ethernet:connected', 1, '192.168.1.4/24'),
    (0, 'enp3s0:ethernet:connected', 0, ''),
    (0, 'enp3s0:ethernet:connected', 0, '127.0.0.1/8\n169.254.1.4/16\n0.0.0.0/0\nbad'),
])
def test_network_rejects_disconnected_virtual_or_addressless_links(
        monkeypatch, status_rc, row, address_rc, addresses):
    responses = iter([(status_rc, row + '\n', ''), (address_rc, addresses, '')])
    monkeypatch.setattr(check, 'command', lambda *a, **k: next(responses))
    assert check.check_wifi()[0] == 'fail'


@pytest.mark.parametrize('failed_check', [None, 'ssh', 'fc'])
def test_ethernet_keeps_preflight_protocol_and_independent_ssh_fc_checks(monkeypatch, capsys, failed_check):
    responses = iter([(0, 'enp3s0:ethernet:connected\n', ''), (0, '192.168.1.4/24\n', '')])
    monkeypatch.setattr(check, 'command', lambda *a, **k: next(responses))
    for name in ('video', 'ssh', 'clock', 'fc', 'telemetry'):
        state = 'fail' if name == failed_check else 'pass'
        monkeypatch.setattr(check, 'check_' + name, lambda *a, state=state: (state, 'mock', {}))
    assert check.run_ssh(args()) == (1 if failed_check else 0)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    network = next(event for event in events if event.get('check') == 'wifi' and event['state'] != 'running')
    assert network['state'] == 'pass' and network['metrics']['interface'] == 'enp3s0'
    assert events[-1] == dict(event='complete', connection_ready=failed_check is None,
                             flight_ready=False, config_sha256=None)


@pytest.mark.parametrize('host,device', [('-oProxyCommand=bad', check.DEFAULT_DEVICE),
                                      ('pi;id', check.DEFAULT_DEVICE),
                                      ('balloon-pi', '/dev/ttyUSB0;id'),
                                      ('balloon-pi', '/dev/../etc/passwd')])
def test_reject_shell_options_and_non_device_paths(host, device):
    with pytest.raises(ValueError):
        check.validate_inputs(host, device, 57600)


def configure_port(monkeypatch, identities):
    from serial.tools import list_ports
    ports = [SimpleNamespace(device='/dev/ttyUSB'+str(n), vid=vid, pid=pid)
             for n, (vid, pid) in enumerate(identities)]
    monkeypatch.setattr(list_ports, 'comports', lambda: ports)
    monkeypatch.setattr(check.os.path, 'exists', lambda value: True)
    monkeypatch.setattr(check.os.path, 'realpath', lambda value: '/dev/ttyUSB0' if value == check.DEFAULT_DEVICE else value)


@pytest.mark.parametrize('identities', [[(0x10c4, 0xea60)], [(None, None)],
                                       [(0x1a86, 0x7523), (0x1a86, 0x7523)]])
def test_refuse_gimbal_unknown_or_ambiguous_device(monkeypatch, identities):
    configure_port(monkeypatch, identities)
    monkeypatch.setattr(check, 'command', lambda *a, **k: pytest.fail('must not check/open wrong port'))
    assert check.port_readiness(check.DEFAULT_DEVICE)[0] == 'fail'


def test_busy_port_skips_without_terminating_owner(monkeypatch):
    configure_port(monkeypatch, [(0x1a86, 0x7523)])
    monkeypatch.setattr(check, 'command', lambda *a, **k: (0, '1234', '/dev/ttyUSB0:'))
    assert check.port_readiness(check.DEFAULT_DEVICE)[0] == 'skip'


def test_ssh_uses_strict_noninteractive_bounded_connection(monkeypatch):
    calls = []
    monkeypatch.setattr(check, 'command', lambda argv, **kw: (calls.append((argv, kw)) or
                        (0, json.dumps(dict(hostname='swRP', serial_state='pass')), '')))
    assert check.check_ssh(args())[0] == 'pass'
    argv, kw = calls[0]
    assert 'BatchMode=yes' in argv and 'StrictHostKeyChecking=yes' in argv
    assert 'ConnectTimeout=4' in argv and 'ConnectionAttempts=1' in argv
    assert kw['timeout'] == 7 and 'def remote_info' in kw['input']


@pytest.mark.parametrize('failure', ['auth', 'timeout', 'malformed'])
def test_ssh_failure_never_runs_rf_or_claims_flight_ready(monkeypatch, capsys, failure):
    monkeypatch.setattr(check, 'check_video', lambda *a: ('pass', 'video', {}))
    monkeypatch.setattr(check, 'check_wifi', lambda: ('pass', 'wifi', {}))
    def command(*a, **kw):
        if failure == 'timeout':
            raise subprocess.TimeoutExpired('ssh', 7)
        return (255, '', 'auth failed') if failure == 'auth' else (0, 'garbage', '')
    monkeypatch.setattr(check, 'command', command)
    monkeypatch.setattr(check, 'check_telemetry', lambda *a: pytest.fail('RF must not run'))
    assert check.run_ssh(args()) == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-2]['check'] == 'telemetry' and events[-2]['state'] == 'skip'
    assert events[-1] == dict(event='complete', connection_ready=False, flight_ready=False, config_sha256=None)


def test_ping_real_codec_rejects_wrong_source_target_nonce_and_sequence():
    stream = io.BytesIO()
    sender = check.codec(stream, check.REMOTE_ID)
    receiver = check.codec(None, check.LOCAL_ID)
    sender.ping_send(123456, 2, check.LOCAL_ID, check.COMPONENT)
    message = receiver.parse_buffer(stream.getvalue())[0]
    assert check.ping_matches(message, 123456, 2)
    assert not check.ping_matches(message, 123457, 2)
    assert not check.ping_matches(message, 123456, 1)
    assert not check.ping_matches(message, 123456, 2, remote=True)
    message.target_system = 0  # Broadcasts never qualify.
    assert not check.ping_matches(message, 123456, 2)
    message.target_system = check.LOCAL_ID
    message.target_component = 1
    assert not check.ping_matches(message, 123456, 2)


class FakeRadio:
    def __init__(self):
        self.response = b''
        self.closed = False
    def write(self, data):
        parser = check.codec(None, check.REMOTE_ID)
        message = parser.parse_buffer(data)[0]
        assert message.get_type() == 'PING'
        assert check.ping_matches(message, message.time_usec, message.seq, remote=True)
        output = io.BytesIO()
        check.codec(output, check.REMOTE_ID).ping_send(message.time_usec, message.seq,
                                                     check.LOCAL_ID, check.COMPONENT)
        self.response += output.getvalue()
        return len(data)
    def read(self, size):
        result, self.response = self.response, b''
        return result
    def __enter__(self):
        return self
    def __exit__(self, *args):
        self.closed = True


def test_five_unique_ping_round_trips_only():
    result = check.probe_radio(FakeRadio(), 9912345)
    assert result['sent'] == result['received'] == 5
    assert result['loss_percent'] == 0
    assert result['rtt_median_ms'] >= 0


@pytest.mark.parametrize('configured', [False, True])
def test_execution_config_binds_both_remote_checks_to_one_snapshot(
        tmp_path, inputs, monkeypatch, capsys, configured):
    from balloon_locator import station_execution
    from balloon_locator.station_prepare import digest
    options = args()
    options.telemetry_device = '/dev/ttyUSB2'
    path = tmp_path / 'execution.json'
    config = config_for(inputs, radio='/dev/ttyUSB8')
    config['radio']['baud'] = 115200
    path.write_text(json.dumps(config))
    options.execution_config = str(path) if configured else None
    expected_hash = digest(station_execution.load_config(path)) if configured else None
    expected_remote = ('/dev/ttyUSB8', '115200') if configured else ('/dev/ttyUSB2', '57600')
    loaded, ssh, inspected, opened, stopped = [], [], [], [], []
    load_config = station_execution.load_config
    def load(filename):
        loaded.append(filename)
        return load_config(filename)
    monkeypatch.setattr(station_execution, 'load_config', load)
    def video(*unused):
        # A later file edit must not relabel the ports actually inspected.
        config['radio'] = dict(device='/dev/ttyUSB9', baud=230400)
        path.write_text(json.dumps(config))
        return 'pass', 'video', {}
    monkeypatch.setattr(check, 'check_video', video)
    monkeypatch.setattr(check, 'check_wifi', lambda: ('pass', 'wifi', {}))
    monkeypatch.setattr(check, 'check_clock', lambda remote: ('pass', 'clock', {}))
    def command(argv, **kwargs):
        ssh.append(shlex.split(argv[-1]))
        if '--remote-fc' in argv[-1]:
            return 0, json.dumps(['pass', 'FC', dict(connected=True, fc_ready=True, flight_ready=False, tx_bytes=0)]), ''
        return 0, json.dumps(dict(hostname='mock-pi', serial_state='pass')), ''
    monkeypatch.setattr(check, 'command', command)
    proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO())
    monkeypatch.setattr(check.subprocess, 'Popen', lambda argv, **kw: ssh.append(shlex.split(argv[-1])) or proc)
    monkeypatch.setattr(check, 'port_readiness', lambda device: inspected.append(device) or ('pass', '', {}))
    radio = FakeRadio()
    monkeypatch.setattr(check, 'open_radio', lambda device, baud: opened.append((device, baud)) or radio)
    monkeypatch.setattr(check, 'read_remote_ready', lambda *a: None)
    monkeypatch.setattr(check, 'stop_process', lambda child: stopped.append(child))
    assert check.run_ssh(options) == 0
    assert len(ssh) == 3
    assert [argv[2] for argv in ssh] == ['--remote-info', '--remote-fc', '--remote-respond']
    assert all((argv[argv.index('--telemetry-device')+1],
                argv[argv.index('--telemetry-baud')+1]) == expected_remote for argv in ssh)
    assert all('--execution-config' not in argv for argv in ssh)
    fc_command = ssh[1]
    if configured:
        assert json.loads(fc_command[fc_command.index('--fc-settings')+1]) == {
            key: config['fc'][key] for key in ('device', 'baud', 'system_id', 'component_id')}
    else:
        assert '--fc-settings' not in fc_command
    assert inspected == ['/dev/ttyUSB2'] and opened == [('/dev/ttyUSB2', 57600)]
    assert loaded == ([str(path)] if configured else [])
    assert radio.closed and stopped == [proc] and proc.stdout.closed
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-2]['metrics']['received'] == 5
    assert events[-1] == dict(event='complete', connection_ready=True,
                              flight_ready=False, config_sha256=expected_hash)


@pytest.mark.parametrize('invalid', ['missing', 'malformed', 'unverified', 'device', 'baud'])
def test_invalid_execution_config_fails_before_any_check(tmp_path, inputs, monkeypatch, capsys, invalid):
    options = args()
    path = tmp_path / 'execution.json'
    options.execution_config = str(path)
    config = config_for(inputs, radio='/dev/ttyUSB8')
    if invalid == 'unverified':
        config['reference']['verified'] = False
    elif invalid == 'device':
        config['radio']['device'] = '/dev/ttyACM0'  # Outside preflight's existing CH340 contract.
    elif invalid == 'baud':
        config['radio']['baud'] = 921600
    if invalid != 'missing':
        path.write_text('{' if invalid == 'malformed' else json.dumps(config))
    for name in ('check_video', 'check_wifi', 'check_ssh', 'check_clock', 'check_fc', 'check_telemetry'):
        monkeypatch.setattr(check, name, lambda *a: pytest.fail('invalid config must stop before IO'))
    assert check.run_ssh(options) == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[-1] == dict(event='complete', connection_ready=False,
                              flight_ready=False, config_sha256=None)
    assert any(row.get('state') == 'fail' for row in events)


@pytest.mark.parametrize('mode', ['--remote-info', '--remote-fc', '--remote-respond'])
def test_execution_config_is_rejected_for_remote_standalone_handlers(monkeypatch, mode):
    monkeypatch.setattr(check, 'remote_info', lambda *a: pytest.fail('remote handler ran'))
    monkeypatch.setattr(check, 'remote_responder', lambda *a: pytest.fail('remote handler ran'))
    with pytest.raises(SystemExit) as error:
        check.main([mode, '--execution-config', '/not/read.json'])
    assert error.value.code == 2


def test_cli_forwards_optional_execution_config_to_local_check(monkeypatch):
    observed = []
    monkeypatch.setattr(check.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(check.signal, 'alarm', lambda *a: None)
    monkeypatch.setattr(check, 'run', lambda options: observed.append(options) or 1)
    monkeypatch.setenv('ROS_LOG_DIR', 'unused-before-temporary-check')
    monkeypatch.setenv('RCUTILS_LOGGING_USE_STDOUT', '1')
    assert check.main(['--execution-config', '/configuration-only.json']) == 1
    assert observed[0].execution_config == '/configuration-only.json'


def test_radio_loss_is_bounded_and_not_pass(monkeypatch):
    clock = iter(n*.2 for n in range(1000))
    monkeypatch.setattr(check.time, 'monotonic', lambda: next(clock))
    radio = FakeRadio()
    radio.read = lambda size: b''
    result = check.probe_radio(radio, 1)
    assert result['received'] == 0 and result['loss_percent'] == 100
    assert result['rtt_median_ms'] is None


def test_responder_start_failure_always_closes_port_and_process(monkeypatch):
    radio = FakeRadio()
    proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO())
    stopped = []
    monkeypatch.setattr(check, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(check, 'open_radio', lambda *a: radio)
    monkeypatch.setattr(check.subprocess, 'Popen', lambda *a, **k: proc)
    monkeypatch.setattr(check, 'stop_process', lambda p: stopped.append(p))
    monkeypatch.setattr(check, 'read_remote_ready', lambda *a: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(TimeoutError):
        check.check_telemetry(args(), dict(serial_state='pass'))
    assert radio.closed and stopped == [proc] and proc.stdout.closed


def test_command_timeout_reaps_child_process(monkeypatch):
    popen = check.subprocess.Popen
    children = []
    def spawn(*args, **kwargs):
        proc = popen(*args, **kwargs)
        children.append(proc)
        return proc
    monkeypatch.setattr(check.subprocess, 'Popen', spawn)
    with pytest.raises(subprocess.TimeoutExpired):
        check.command([sys.executable, '-c', 'import time; time.sleep(30)'], timeout=.05)
    assert len(children) == 1 and children[0].poll() is not None


def test_partial_remote_ready_line_cannot_block_timeout():
    proc = subprocess.Popen([sys.executable, '-c',
                             'import sys,time;sys.stdout.write("{");sys.stdout.flush();time.sleep(30)'],
                            stdout=subprocess.PIPE, start_new_session=True)
    try:
        with pytest.raises(TimeoutError):
            check.read_remote_ready(proc, timeout=.1)
    finally:
        check.stop_process(proc)
        proc.stdout.close()
    assert proc.poll() is not None


def test_remote_busy_never_opens_local_radio(monkeypatch):
    monkeypatch.setattr(check, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(check, 'open_radio', lambda *a: pytest.fail('port must stay closed'))
    result = check.check_telemetry(args(), dict(serial_state='skip', serial_detail='사용 중'))
    assert result[0] == 'skip'


def test_responder_only_answers_current_nonce_addressed_unique_pings(monkeypatch, capsys):
    pending = io.BytesIO()
    sender = check.codec(pending, check.LOCAL_ID)
    sender.ping_send(1, 0, check.REMOTE_ID, check.COMPONENT)  # Previous run.
    sender.ping_send(99, 0, 0, 0)  # Broadcast.
    sender.ping_send(99, 0, check.REMOTE_ID, check.COMPONENT)
    sender.ping_send(99, 0, check.REMOTE_ID, check.COMPONENT)  # Duplicate.
    for seq in range(1, 5):
        sender.ping_send(99, seq, check.REMOTE_ID, check.COMPONENT)
    radio = FakeRadio()
    radio.response = pending.getvalue()
    replies = []
    def write(data):
        messages = check.codec(None, check.LOCAL_ID).parse_buffer(data)
        replies.extend(messages)
        return len(data)
    radio.write = write
    monkeypatch.setattr(check, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(check, 'open_radio', lambda *a: radio)
    alarms = []
    monkeypatch.setattr(check.signal, 'alarm', lambda n: alarms.append(n))
    check.remote_responder(check.DEFAULT_DEVICE, 57600, 99)
    assert radio.closed and alarms == [15]
    assert len(replies) == 5
    assert all(check.ping_matches(message, 99, seq) for seq, message in enumerate(replies))
    assert json.loads(capsys.readouterr().out) == dict(state='ready')


def test_responder_signal_cancellation_closes_radio(monkeypatch):
    radio = FakeRadio()
    radio.read = lambda size: (_ for _ in ()).throw(KeyboardInterrupt())
    monkeypatch.setattr(check, 'port_readiness', lambda *a: ('pass', '', {}))
    monkeypatch.setattr(check, 'open_radio', lambda *a: radio)
    monkeypatch.setattr(check.signal, 'alarm', lambda n: None)
    with pytest.raises(KeyboardInterrupt):
        check.remote_responder(check.DEFAULT_DEVICE, 57600, 99)
    assert radio.closed


def test_every_connection_pass_still_is_not_flight_ready(monkeypatch, capsys):
    for name in ('check_video', 'check_wifi', 'check_ssh', 'check_clock', 'check_fc', 'check_telemetry'):
        monkeypatch.setattr(check, name, lambda *a: ('pass', 'ok', {}))
    assert check.run_ssh(args()) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1]) == dict(
        event='complete', connection_ready=True, flight_ready=False, config_sha256=None)


def clock_exchange(offset=0., transit=.05, processing=2., ntp=False):
    """Both hosts run at the same rate; only offset/network delay vary."""
    epoch = 1700000000.
    return dict(ntp_synchronized=ntp,
                clock=dict(receive_wall=epoch+transit+offset,
                           send_wall=epoch+transit+processing+offset,
                           elapsed_monotonic=processing),
                clock_exchange=dict(send_wall=epoch, receive_wall=epoch+2*transit+processing,
                                    elapsed_monotonic=2*transit+processing))


@pytest.mark.parametrize('ntp', [True, False, None])
def test_clock_checks_actual_offset_not_ntp_flag_and_excludes_pi_processing(ntp):
    state, detail, metrics = check.check_clock(clock_exchange(offset=.1, ntp=ntp))
    assert state == 'pass' and '0.5초' in detail
    assert metrics['offset_min_ms'] == pytest.approx(50.)
    assert metrics['offset_max_ms'] == pytest.approx(150.)
    assert metrics['exchange_ms'] == pytest.approx(2100.)
    assert metrics['uncertainty_ms'] == pytest.approx(100.)
    assert metrics['pi_ntp_synchronized'] is ntp


@pytest.mark.parametrize('offset', [-6*86400., 6*86400., -.7, .7])
def test_clock_rejects_measured_offset_even_when_ntp_claims_synced(offset):
    state, detail, _ = check.check_clock(clock_exchange(offset=offset, ntp=True))
    assert state == 'fail' and '시간차' in detail


def test_clock_long_ssh_delay_is_unknown_not_a_false_offset_or_pass():
    state, detail, _ = check.check_clock(clock_exchange(transit=1.))
    assert state == 'skip' and '지연' in detail


@pytest.mark.parametrize('host', ['clock', 'clock_exchange'])
@pytest.mark.parametrize('jump', [-1., 1.])
def test_clock_rejects_wall_clock_jump_on_either_host(host, jump):
    remote = clock_exchange()
    remote[host]['send_wall' if host == 'clock' else 'receive_wall'] += jump
    assert check.check_clock(remote)[0] == 'fail'


@pytest.mark.parametrize('changes', [None, {}, dict(receive_wall=0., send_wall=1., elapsed_monotonic=1.),
    dict(receive_wall=1000., send_wall=float('nan'), elapsed_monotonic=1.),
    dict(receive_wall=True, send_wall=1001., elapsed_monotonic=1.),
    dict(receive_wall=1001., send_wall=1000., elapsed_monotonic=-1.)])
def test_clock_missing_or_invalid_remote_timing_never_passes(changes):
    remote = clock_exchange()
    remote['clock'] = changes
    assert check.check_clock(remote)[0] != 'pass'


@pytest.mark.parametrize('host', ['clock', 'clock_exchange'])
@pytest.mark.parametrize('oversized', [10**400, 1e308])
def test_clock_oversized_json_number_is_a_failed_check_not_an_exception(host, oversized):
    remote = clock_exchange()
    remote[host]['receive_wall'] = oversized
    state, detail, _ = check.check_clock(json.loads(json.dumps(remote)))
    assert state == 'fail' and '시간 측정값 오류' in detail


def test_clock_failure_keeps_ssh_and_rf_result_separate(monkeypatch, capsys):
    monkeypatch.setattr(check, 'check_video', lambda *a: ('pass', 'video', {}))
    monkeypatch.setattr(check, 'check_wifi', lambda *a: ('pass', 'wifi', {}))
    monkeypatch.setattr(check, 'check_ssh', lambda *a: ('pass', 'ssh', clock_exchange(offset=6*86400.)))
    monkeypatch.setattr(check, 'check_telemetry', lambda *a: ('pass', 'RF', {}))
    monkeypatch.setattr(check, 'check_fc', lambda *a: ('pass', 'FC', {}))
    assert check.run_ssh(args()) == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    completed = {row['check']: row for row in events if row.get('state') != 'running' and 'check' in row}
    assert completed['ssh']['state'] == completed['telemetry']['state'] == 'pass'
    assert completed['clock']['state'] == 'fail'
    assert events[-1] == dict(event='complete', connection_ready=False, flight_ready=False, config_sha256=None)


def test_ssh_records_local_wall_and_monotonic_bracket_from_actual_command(monkeypatch):
    wall, mono = iter((1000., 1002.)), iter((50., 52.))
    monkeypatch.setattr(check.time, 'time', lambda: next(wall))
    monkeypatch.setattr(check.time, 'monotonic', lambda: next(mono))
    remote = dict(hostname='swRP', clock=dict(receive_wall=1000.1, send_wall=1001.9,
                                           elapsed_monotonic=1.8),
                  clock_exchange=dict(send_wall=1., receive_wall=1., elapsed_monotonic=0.))
    monkeypatch.setattr(check, 'command', lambda *a, **k: (0, json.dumps(remote), ''))
    state, _, received = check.check_ssh(args())
    assert state == 'pass'
    assert received['clock_exchange'] == dict(send_wall=1000., receive_wall=1002., elapsed_monotonic=2.)
    assert check.check_clock(received)[0] == 'pass'


def test_remote_info_brackets_port_and_ntp_inspection_with_both_clocks(monkeypatch):
    wall, mono = iter((1000., 1002.)), iter((50., 52.))
    monkeypatch.setattr(check.time, 'time', lambda: next(wall))
    monkeypatch.setattr(check.time, 'monotonic', lambda: next(mono))
    monkeypatch.setattr(check, 'port_readiness', lambda *a: ('pass', 'ready', {}))
    monkeypatch.setattr(check, 'command', lambda *a, **k: (0, 'no\n', ''))
    result = check.remote_info(check.DEFAULT_DEVICE)
    assert result['clock'] == dict(receive_wall=1000., send_wall=1002., elapsed_monotonic=2.)
    assert result['ntp_synchronized'] is False


@pytest.mark.parametrize('missing,port_state', [
    (None, 'pass'), (None, 'skip'), (None, 'fail'),
    ('numpy', 'pass'), ('serial', 'pass'), ('pymavlink.mavutil', 'pass'),
    ('pymavlink.dialects.v10.common', 'pass'), ('pymavlink.dialects.v20.common', 'pass'),
])
def test_remote_script_checks_executor_dependencies_without_opening_devices(tmp_path, missing, port_state):
    # Match the SSH launcher: python3 receives source over stdin, without the
    # checkout/PYTHONPATH or ROS. Only host inspection is replaced; imports run.
    script = (
        'import importlib.abc, json, sys, types\n'
        'class MissingDependency(importlib.abc.MetaPathFinder):\n'
        ' def find_spec(self, fullname, path=None, target=None):\n'
        f'  if fullname == {missing!r}:\n'
        '   raise ModuleNotFoundError("missing dependency: " + fullname, name=fullname)\n'
        'sys.meta_path.insert(0, MissingDependency())\n'
        'module = types.ModuleType("remote_preflight")\n'
        f'exec(compile({Path(check.__file__).read_text()!r}, "<remote_preflight>", "exec"), module.__dict__)\n'
        f'module.port_readiness = lambda device: ({port_state!r}, "port inspection", {{"mock": True}})\n'
        'module.command = lambda *args, **kwargs: (0, "no", "")\n'
        'def forbidden(*args, **kwargs): raise AssertionError("device access")\n'
        'module.open_radio = forbidden\n'
        f'print(json.dumps(module.remote_info({check.DEFAULT_DEVICE!r})))\n'
    )
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    environment.pop('PYTHONPATH', None)
    process = subprocess.run(['python3', '-'], input=script, text=True,
                             capture_output=True, cwd=tmp_path, env=environment, timeout=10.)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result['serial_state'] == ('fail' if missing else port_state)
    if missing:
        assert missing in result['serial_detail']
    else:
        assert result['serial_detail'] == 'port inspection'
        assert result['serial_metrics'] == {'mock': True}
    assert result['ntp_synchronized'] is False
    assert result['clock']['send_wall'] >= result['clock']['receive_wall']


def fc_bytes(*, system=1, component=1, mavtype=2, firmware=12, armed=False,
             status=3, flags=15, resets=(4, 4), frame=1, quality=0, boot_step=100000):
    from pymavlink.dialects.v20 import common as M
    output = io.BytesIO()
    sender = M.MAVLink(output, srcSystem=system, srcComponent=component)
    sender.heartbeat_send(mavtype, firmware, 128 if armed else 1, 3 << 16, status)
    sender.extended_sys_state_send(0, M.MAV_LANDED_STATE_ON_GROUND)
    for n, reset in enumerate(resets):
        sender.odometry_send(1000000+n*boot_step, frame, 1, 1., 2., -1., [1., 0., 0., 0.],
                             0., 0., 0., 0., 0., 0., [float('nan')]*21,
                             [float('nan')]*21, reset, M.MAV_ESTIMATOR_TYPE_AUTOPILOT, quality)
    sender.estimator_status_send(1200000, flags, 0., 0., 0., 0., 0., 0., 0., 0.)
    return output.getvalue()


def mock_fc_clock_and_port(monkeypatch, payload):
    # A new sample is received near the end, without any real device or sleep.
    clock = iter(n*.05 for n in range(1000))
    monkeypatch.setattr(check.time, 'monotonic', lambda: next(clock))
    class ReceiveOnly:
        calls = 0
        def read(self, size):
            self.calls += 1
            return payload if self.calls == 28 else b''
    return ReceiveOnly()


def test_fc_rx_only_parser_distinguishes_ready_observation_from_flight_permission(monkeypatch):
    state, detail, metrics = check.probe_fc(mock_fc_clock_and_port(monkeypatch, fc_bytes()), 1, 1)
    assert state == 'pass' and metrics['connected'] and metrics['fc_ready']
    assert metrics['flight_ready'] is False and metrics['tx_bytes'] == 0
    assert metrics['rx_bytes'] > 0 and metrics['message_counts']['HEARTBEAT'] > 0
    assert metrics['firmware'] == 'MAV_AUTOPILOT_PX4'
    assert metrics['mavtype'] == 'MAV_TYPE_QUADROTOR' and metrics['armed'] is False
    assert metrics['odometry']['quality'] == 0  # Unknown, not a measured 0% confidence.
    assert 'world' not in metrics and 'position' not in metrics


@pytest.mark.parametrize('changes,reason', [
    (dict(mavtype=19, status=0, flags=165), 'multicopter'),
    (dict(flags=165), 'horizontal'),
    (dict(resets=(4, 5)), 'reset'),
    (dict(armed=True), 'armed'),
    (dict(frame=4), 'odometry'),
    (dict(boot_step=0), 'odometry'),
    (dict(boot_step=-1), 'reset'),
    (dict(quality=-1), 'odometry'),
    (dict(system=2), 'heartbeat'),
])
def test_fc_present_but_incompatible_or_unready_never_passes(monkeypatch, changes, reason):
    state, detail, metrics = check.probe_fc(mock_fc_clock_and_port(monkeypatch, fc_bytes(**changes)), 1, 1)
    assert state == 'fail' and reason in metrics['reasons']
    assert metrics['connected'] == (changes.get('system', 1) == 1)
    assert metrics['fc_ready'] is metrics['flight_ready'] is False
    assert metrics['tx_bytes'] == 0


@pytest.mark.parametrize('identities', [[], [(0x1a86, 0x7523)],
    [(0x1b8c, 0x0036), (0x1b8c, 0x0036)]])
def test_fc_discovery_never_selects_missing_wrong_or_ambiguous_usb(monkeypatch, identities):
    configure_port(monkeypatch, identities)
    monkeypatch.setattr(check, 'command', lambda *a, **k: pytest.fail('no candidate may be opened'))
    assert check.fc_port_readiness(None)[0] == 'fail'


def test_fc_discovery_busy_port_skips_without_open(monkeypatch):
    configure_port(monkeypatch, [(0x1b8c, 0x0036)])
    monkeypatch.setattr(check, 'command', lambda *a, **k: (0, '1234', '/dev/ttyUSB0:'))
    monkeypatch.setattr(check, 'open_fc_readonly', lambda *a: pytest.fail('busy port opened'))
    state, detail, metrics = check.remote_fc(None, 115200, 1, 1)
    assert state == 'skip' and metrics['flight_ready'] is False


def test_fc_open_sets_dtr_rts_before_exclusive_open_and_always_closes(monkeypatch):
    import serial
    calls = []
    class Port:
        def __init__(self, **kwargs):
            assert kwargs['port'] is None and kwargs['exclusive'] is True
            calls.append(kwargs)
            self.is_open = False
        def open(self):
            assert self.dtr is self.rts is False and self.port == '/dev/ttyACM0'
            self.is_open = True
        def close(self):
            self.is_open = False
        def __enter__(self): return self
        def __exit__(self, *unused): self.close()
    monkeypatch.setattr(serial, 'Serial', Port)
    monkeypatch.setattr(check, 'fc_port_readiness', lambda device: ('pass', '', dict(device='/dev/ttyACM0')))
    observed = []
    def probe(port, *unused):
        observed.append(port)
        raise KeyboardInterrupt()
    monkeypatch.setattr(check, 'probe_fc', probe)
    with pytest.raises(KeyboardInterrupt):
        check.remote_fc(None, 115200, 1, 1)
    assert calls and not observed[0].is_open


def test_fc_initial_samples_are_stale_at_end_of_probe(monkeypatch):
    clock = iter(n*.05 for n in range(1000))
    monkeypatch.setattr(check.time, 'monotonic', lambda: next(clock))
    packets = iter([fc_bytes()])
    port = SimpleNamespace(read=lambda size: next(packets, b''))
    state, detail, metrics = check.probe_fc(port, 1, 1)
    assert state == 'fail' and metrics['connected'] and not metrics['fc_ready']
    assert {'heartbeat', 'odometry', 'horizontal'} <= set(metrics['reasons'])


def test_fc_explicit_path_never_falls_back_to_detected_fc(monkeypatch):
    configure_port(monkeypatch, [(0x1b8c, 0x0036)])
    monkeypatch.setattr(check, 'command', lambda *a, **k: pytest.fail('wrong device selected'))
    assert check.fc_port_readiness('/dev/ttyACM9')[0] == 'fail'


@pytest.mark.parametrize('identity', [(0x1a86, 0x7523), (0x10c4, 0xea60), (None, None)])
def test_fc_explicit_path_cannot_open_radio_gimbal_or_unverified_device(monkeypatch, identity):
    configure_port(monkeypatch, [identity])
    monkeypatch.setattr(check, 'command', lambda *a, **k: pytest.fail('non-FC device inspected'))
    assert check.fc_port_readiness('/dev/ttyUSB0')[0] == 'fail'


@pytest.mark.parametrize('reply', [
    ['pass', 'bad', dict(flight_ready=False, tx_bytes=0)],
    ['pass', 'bad', dict(flight_ready=False, tx_bytes=0, connected=False, fc_ready=False)],
    ['pass', 'bad', dict(flight_ready=True, tx_bytes=0, connected=True, fc_ready=True)],
    ['pass', 'bad', dict(flight_ready=False, tx_bytes=1, connected=True, fc_ready=True)],
    {'state': 'pass'},
])
def test_fc_remote_response_cannot_claim_success_without_required_evidence(monkeypatch, reply):
    calls = []
    def command(argv, **kwargs):
        calls.append((argv, kwargs))
        return 0, json.dumps(reply), ''
    monkeypatch.setattr(check, 'command', command)
    assert check.check_fc(args())[0] == 'fail'
    argv, kwargs = calls[0]
    assert '--remote-fc' in argv[-1] and kwargs['timeout'] == 7
    assert 'StrictHostKeyChecking=yes' in argv and 'M.MAVLink(None)' in kwargs['input']


def test_fc_failure_does_not_hide_ssh_rf_but_blocks_connection_ready(monkeypatch, capsys):
    for name in ('check_video', 'check_wifi', 'check_ssh', 'check_clock', 'check_telemetry'):
        monkeypatch.setattr(check, name, lambda *a: ('pass', 'ok', {}))
    monkeypatch.setattr(check, 'check_fc', lambda *a: ('fail', 'VTOL unsupported', dict(connected=True)))
    assert check.run_ssh(args()) == 1
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    completed = {r['check']: r for r in rows if 'check' in r and r['state'] != 'running'}
    assert completed['ssh']['state'] == completed['telemetry']['state'] == 'pass'
    assert completed['fc']['state'] == 'fail'
    assert rows[-1]['connection_ready'] is rows[-1]['flight_ready'] is False


def test_remote_fc_cli_transfers_configured_ids_but_never_loads_package(monkeypatch, capsys):
    observed = []
    monkeypatch.setattr(check.signal, 'signal', lambda *a: None)
    alarms = []
    monkeypatch.setattr(check.signal, 'alarm', alarms.append)
    def remote(**settings):
        observed.append(settings)
        return 'fail', 'mock', dict(flight_ready=False, tx_bytes=0)
    monkeypatch.setattr(check, 'remote_fc', remote)
    settings = dict(device='/dev/ttyACM0', baud=230400, system_id=42, component_id=3)
    assert check.main(['--remote-fc', '--fc-settings', json.dumps(settings)]) == 0
    assert observed == [settings] and alarms == [6]
    assert json.loads(capsys.readouterr().out)[0] == 'fail'
