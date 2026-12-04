"""Explicit UI-to-Pi execution link; a closed ground process requests STOP.

SSH only starts the isolated Pi loop. RF carries the path, fresh FC status and
hash-bound START. The Pi owns its stop/landing loop independently of this process;
neither a STOP acknowledgement nor an SSH exit proves a safe aircraft state.
"""
import argparse
import base64
import hashlib
from importlib import import_module
import math
import os
from pathlib import Path
import re
import secrets
import signal
import subprocess
import sys
import time

from . import station_execution as execution
from . import station_prepare as prepare


POLL_SECONDS = .5
STOP_WATCH_SECONDS = 8.
STARTUP_TIMEOUT_SECONDS = 8.
STARTUP_MAX_BYTES = 4096
_MODULES = ('balloon_locator.station_preflight', 'jol_perception.observation_path',
            'jol_perception.static_flight_core', 'jol_perception.offboard_start',
            'jol_perception.mavros_adapter', 'balloon_locator.field_trajectory',
            'balloon_locator.station_prepare', 'onboard.common',
            'balloon_locator.field_fc_link', 'balloon_locator.field_execution',
            'balloon_locator.field_session', 'balloon_locator.station_execution')


def config_digest(config):
    return hashlib.sha256(prepare.compact(execution.validate_config(config)).encode()).hexdigest()


def service_source(config, nonce):
    """Package the current dependency closure, without remote files or argv data."""
    config, nonce = execution.validate_config(config), execution._nonce(nonce)
    lines = ['import sys, types, json, os', '_startup_complete = False',
             'def _startup_report(value):',
             ' global _startup_complete',
             ' if value.get("event") != "ready":',
             '  return _original_report(value)',
             ' try:',
             '  return _original_report(value)',
             ' finally:',
             '  _startup_complete = True',
             '  sink = os.open(os.devnull, os.O_WRONLY)',
             '  try: os.dup2(sink, 1)',
             '  finally: os.close(sink)']
    startup = []
    for name in ('balloon_locator', 'jol_perception', 'onboard'):
        startup += [f'package = types.ModuleType({name!r}); package.__path__ = []',
                  f'sys.modules[{name!r}] = package']
    for name in _MODULES:
        source = Path(import_module(name).__file__).read_text()
        startup += [f'helper = types.ModuleType({name!r})',
                  f'helper.__package__ = {name.rpartition(".")[0]!r}',
                  f'helper.__file__ = {"<detached/"+name+">"!r}',
                  'sys.modules[helper.__name__] = helper',
                  f'exec(compile({source!r}, helper.__file__, "exec"), helper.__dict__)']
    startup += ['_original_report = helper._report', 'helper._report = _startup_report',
                f'result = helper.serve(json.loads({prepare.compact(config)!r}), {nonce!r})']
    lines += ['try:'] + [' '+line for line in startup] + [
        'except Exception as error:',
        ' if not _startup_complete:',
        '  try:',
        f'   print(json.dumps(dict(event="startup_error", nonce={nonce!r}, '
        'reason=(type(error).__name__+": "+str(error))[:384], flight_ready=False)), flush=True)',
        '  except (BrokenPipeError, OSError): pass',
        ' raise SystemExit(2)',
        'raise SystemExit(0 if result.get("can_exit") is True else 2)']
    return '\n'.join(lines)+'\n'


def bootstrap(config, nonce):
    """Read one bounded initialization result, never FC approval or flight status."""
    source = service_source(config, nonce)
    return ('import json, os, select, subprocess, sys, time\n'
            'child = subprocess.Popen([sys.executable, "-u", "-"], stdin=subprocess.PIPE,\n'
            '    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)\n'
            'try:\n'
            f' child.stdin.write({source.encode()!r})\n'
            ' child.stdin.close()\n'
            ' data = bytearray()\n'
            f' deadline = time.monotonic()+{STARTUP_TIMEOUT_SECONDS!r}\n'
            ' while b"\\n" not in data:\n'
            '  remaining = deadline-time.monotonic()\n'
            '  if remaining <= 0 or not select.select([child.stdout], [], [], remaining)[0]:\n'
            '   raise TimeoutError("Pi_execution_startup_timeout")\n'
            f'  packet = os.read(child.stdout.fileno(), {STARTUP_MAX_BYTES+1}-len(data))\n'
            '  if not packet: raise RuntimeError("Pi_execution_startup_eof")\n'
            '  data.extend(packet)\n'
            f'  if len(data) > {STARTUP_MAX_BYTES}: raise ValueError("Pi_execution_startup_oversized")\n'
            ' value = json.loads(data)\n'
            f' if not isinstance(value, dict) or value.get("nonce") != {nonce!r}:\n'
            '  raise ValueError("Pi_execution_startup_identity")\n'
            ' if value.get("event") == "startup_error":\n'
            '  if not isinstance(value.get("reason"), str) or value.get("flight_ready") is not False:\n'
            '   raise ValueError("Pi_execution_startup_invalid_error")\n'
            f'  reply = dict(event="startup_error", nonce={nonce!r}, pid=child.pid,\n'
            '      reason=value["reason"][:384], flight_ready=False)\n'
            ' else:\n'
            '  if (value.get("event") != "ready" or value.get("state") != "ready"\n'
            '      or value.get("execution_enabled") is not True or value.get("flight_ready") is not False):\n'
            '   raise ValueError("Pi_execution_startup_invalid_ready")\n'
            f'  reply = dict(event="spawned", nonce={nonce!r}, pid=child.pid,\n'
            '      startup_ready=True, flight_ready=False)\n'
            ' print(json.dumps(reply), flush=True)\n'
            'except Exception as error:\n'
            f' print(json.dumps(dict(event="startup_error", nonce={nonce!r}, pid=child.pid,\n'
            '     reason=(type(error).__name__+": "+str(error))[:384], flight_ready=False)), flush=True)\n'
            'finally:\n'
            ' child.stdin.close()\n'
            ' child.stdout.close()\n')


class Commands(prepare.Input):
    """One bounded START, or irreversible STOP; pipelined buffered input is read."""
    def __init__(self, stream):
        super().__init__(stream, eof_cancels=True)
        self.start = None
        self.stop_reason = ''

    def stop(self, reason):
        self.stop_reason = self.stop_reason or reason
        self.start = None

    def check(self):
        # Bound commands per call as well as bytes; a flooded input cannot
        # postpone the RF lease indefinitely.
        for _ in range(16):
            value = self.line()
            if value is None:
                value = self.poll()
            if value is None:
                break
            if value == {'action': 'cancel'}:
                self.stop('user_stop')
            elif (isinstance(value, dict) and set(value) == {'action', 'nonce', 'approval_sha256'}
                  and value['action'] == 'start' and isinstance(value['nonce'], str)
                  and re.fullmatch('[0-9a-f]{16}', value['nonce'])
                  and isinstance(value['approval_sha256'], str)
                  and re.fullmatch('[0-9a-f]{64}', value['approval_sha256'])
                  and self.start is None and not self.stop_reason):
                self.start = value
            else:
                self.stop('invalid_ground_command')
        else:
            self.stop('ground_command_flood')
        if self.closed:
            self.stop('stdin_closed')
        if self.stop_reason:
            raise KeyboardInterrupt(self.stop_reason)


def _approval(value):
    if not isinstance(value, str) or not re.fullmatch('[A-Za-z0-9_-]{43}', value):
        raise ValueError('invalid_RF_approval')
    raw = base64.urlsafe_b64decode(value+'=')
    if base64.urlsafe_b64encode(raw).decode().rstrip('=') != value:
        raise ValueError('noncanonical_RF_approval')
    return raw.hex()


def observe(client, *, stopping=False):
    status = client.status()
    if (not isinstance(status.get('s'), str) or type(status.get('r')) is not bool
            or type(status.get('x')) is not bool):
        raise ValueError('invalid_RF_status')
    pose = client.pose()
    valid, position = pose.get('v'), pose.get('p')
    if type(valid) is not bool or (valid and (not isinstance(position, list) or len(position) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in position))):
        raise ValueError('invalid_RF_pose')
    approval = None
    if status['s'] == 'prepared' and status['r'] and valid and not stopping:
        approval = _approval(client.approval().get('a'))
    return dict(phase=status['s'], can_start=bool(status['r'] and valid and approval and not stopping),
                can_exit=status['x'], approval_sha256=approval, position_valid=valid,
                position_ned=position if valid else None, stop_requested=stopping,
                reason=str(status.get('e', '')))


def launch(args, config, nonce):
    argv = prepare.preflight.ssh_args(args.pi_host, args.telemetry_device,
                                     args.telemetry_baud, '--unused')
    argv[-1] = 'python3 -'
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        output, _ = process.communicate(bootstrap(config, nonce).encode(), timeout=12.)
        if process.returncode != 0 or len(output) > STARTUP_MAX_BYTES:
            raise RuntimeError('Pi_execution_spawn_failed')
        reply = prepare.parse_json(output)
        if (isinstance(reply, dict) and reply.get('event') == 'startup_error'
                and reply.get('nonce') == nonce and reply.get('flight_ready') is False
                and isinstance(reply.get('reason'), str)):
            raise RuntimeError('Pi_execution_startup_failed: '+reply['reason'][:384])
        if (not isinstance(reply, dict) or reply.get('event') != 'spawned'
                or reply.get('nonce') != nonce or type(reply.get('pid')) is not int
                or reply['pid'] <= 0 or reply.get('startup_ready') is not True
                or reply.get('flight_ready') is not False):
            raise ValueError('invalid_Pi_spawn_response')
        return reply
    finally:
        # This is only the SSH launcher, never the detached FC executor. Its
        # exit does not report or cause landing; RF lease loss requests STOP.
        prepare.preflight.stop_process(process)


def run(args, request, config, commands):
    config, request = execution.validate_config(config), prepare.normalize(request)
    if request['field_profile_revision'] != config['field_profile_revision']:
        raise ValueError('profile_revision_mismatch')
    prepare.preflight.validate_inputs(args.pi_host, args.telemetry_device, args.telemetry_baud)
    state, detail, _ = prepare.preflight.port_readiness(args.telemetry_device)
    if state != 'pass':
        raise RuntimeError(detail)
    nonce = f'{secrets.randbits(63) or 1:016x}'
    identity = dict(nonce=nonce, config_sha256=config_digest(config),
                    plan_sha256=prepare.digest(request),
                    field_profile_revision=config['field_profile_revision'])
    event_seq, output_open = 0, True

    def report(event, **value):
        nonlocal event_seq, output_open
        event_seq += 1
        result = dict(value, **identity, event=event, event_seq=event_seq)
        if output_open:
            try:
                prepare.emit(result)
            except (BrokenPipeError, OSError):
                output_open = False
                commands.stop('stdout_closed')
        return result

    current = dict(phase='unknown', can_start=False, can_exit=False, approval_sha256=None,
                   position_valid=False, position_ned=None, stop_requested=False, reason='')
    reason, staged = '', False
    with prepare.preflight.open_radio(args.telemetry_device, args.telemetry_baud) as port:
        client = execution.ExecutionClient(port, nonce, check_cancel=commands.check)
        try:
            commands.check()
            launch(args, config, nonce)
            commands.check()
            receipt = client.stage(request)
            staged = True
            report('staged', **receipt)
            while True:
                commands.check()
                current = observe(client)
                report('execution_status', **current)
                commands.check()
                if current['can_exit']:
                    reason = current['reason'] or current['phase']
                    break
                if commands.start is not None:
                    action, commands.start = commands.start, None
                    # A user action is not approval by itself. Re-observe the
                    # current FC/epoch-bound hash immediately before RF START;
                    # the Pi independently repeats its actual FC checks.
                    current = observe(client)
                    if (action['nonce'] != nonce or not current['can_start']
                            or action['approval_sha256'] != current['approval_sha256']):
                        raise ValueError('stale_or_unready_start')
                    commands.check()
                    client.start(action['approval_sha256'])
                    current = observe(client)
                    report('execution_status', **current)
                deadline = time.monotonic()+POLL_SECONDS
                while time.monotonic() < deadline:
                    commands.check()
                    time.sleep(min(.05, max(0., deadline-time.monotonic())))
        except (Exception, KeyboardInterrupt) as error:
            reason = commands.stop_reason or type(error).__name__+': '+str(error)
            commands.stop(reason)
            if isinstance(error, Exception):
                report('error', reason=reason, can_exit=False)
        finally:
            if not current['can_exit']:
                commands.stop(reason or 'ground_stopped')
                # Never let pending stdin cancellation prevent the out-of-band
                # STOP or the subsequent actual safe-exit observation.
                client.check_cancel = lambda: None
                deadline = time.monotonic()+STOP_WATCH_SECONDS
                current.update(can_start=False, approval_sha256=None,
                               position_valid=False, position_ned=None, stop_requested=True)
                while time.monotonic() < deadline:
                    try:
                        reply = client.stop()
                        if type(reply.get('x')) is not bool:
                            raise ValueError('missing_safe_exit_observation')
                        current.update(phase=reply.get('s', 'unknown'), can_exit=reply['x'])
                        if staged:
                            current = observe(client, stopping=True)
                        report('execution_status', **current)
                        if current['can_exit']:
                            break
                    except (Exception, KeyboardInterrupt):
                        current.update(phase='unknown', can_exit=False,
                                       position_valid=False, position_ned=None)
                    time.sleep(POLL_SECONDS)
        return report('finished', **dict(current, reason=reason or current['reason']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--pi-host', default='balloon-pi')
    parser.add_argument('--telemetry-device', default=prepare.preflight.DEFAULT_DEVICE)
    parser.add_argument('--telemetry-baud', type=int, default=57600)
    args = parser.parse_args(argv)
    handlers = {}
    try:
        config = execution.load_config(args.config)
        if not args.execute:
            prepare.emit(dict(event='config_checked', state='pass', hardware_tested=False,
                execution_enabled=False, flight_ready=False, config_sha256=config_digest(config),
                field_profile_revision=config['field_profile_revision']))
            return 0
        commands = Commands(sys.stdin)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[number] = signal.signal(number, lambda number, _frame: commands.stop('signal_'+str(number)))
        request = commands.read_prepare()
        result = run(args, request, config, commands)
        return 0 if result['can_exit'] else 2
    except (Exception, KeyboardInterrupt) as error:
        try:
            prepare.emit(dict(event='error', can_exit=False, reason=type(error).__name__+': '+str(error)))
        except (BrokenPipeError, OSError):
            pass
        return 2
    finally:
        for number, handler in handlers.items():
            signal.signal(number, handler)


if __name__ == '__main__':
    raise SystemExit(main())
