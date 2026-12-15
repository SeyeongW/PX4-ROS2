"""Explicit RF UI-to-Pi execution link; a closed ground process requests STOP.

An installed persistent Pi relay owns its FC loop. RF carries the path, fresh FC status and
hash-bound START. The Pi owns its stop/landing loop independently of this process;
neither a STOP acknowledgement nor a ground-process exit proves a safe aircraft state.
"""
import argparse
import base64
import hashlib
import math
import re
import secrets
import signal
import sys
import time

from . import station_execution as execution
from . import station_prepare as prepare


POLL_SECONDS = .5
STOP_WATCH_SECONDS = 8.

def config_digest(config):
    return hashlib.sha256(prepare.compact(execution.validate_config(config)).encode()).hexdigest()


class Commands(prepare.Input):
    """Bounded START/RTL/STOP actions; pipelined buffered input is read."""
    def __init__(self, stream):
        super().__init__(stream, eof_cancels=True)
        self.start = None
        self.rtl = None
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
            elif (isinstance(value, dict) and set(value) == {'action', 'nonce'}
                  and value['action'] == 'rtl' and isinstance(value['nonce'], str)
                  and re.fullmatch('[0-9a-f]{16}', value['nonce'])):
                self.rtl, self.start = value, None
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
        if self.closed and self.rtl is None:
            self.stop('stdin_closed')
        if self.stop_reason and self.rtl is None:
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
    result = dict(phase=status['s'], can_start=bool(status['r'] and valid and approval and not stopping),
                can_exit=status['x'], approval_sha256=approval, position_valid=valid,
                position_ned=position if valid else None, stop_requested=stopping,
                reason=str(status.get('e', '')))
    if status['s'].startswith('rtl_'):
        if any(type(status.get(key)) is not bool for key in ('k', 't')):
            raise ValueError('invalid_RTL_evidence')
        result.update(rtl_requested=True, rtl_ack_accepted=status['k'], rtl_mode_observed=status['t'],
                      landing_verified=False)
    if hasattr(client, 'fc_status'):
        result['fc_status'] = client.fc_status()
    return result


def run(args, request, config, commands):
    config, request = execution.validate_config(config), prepare.normalize(request)
    if request['field_profile_revision'] != config['field_profile_revision']:
        raise ValueError('profile_revision_mismatch')
    prepare.preflight.validate_inputs('balloon-pi', args.telemetry_device, args.telemetry_baud)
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
    reason, staged, rtl_requested = '', False, False
    with prepare.preflight.open_radio(args.telemetry_device, args.telemetry_baud) as port:
        client = execution.ExecutionClient(port, nonce, check_cancel=commands.check,
            fc_source=(config['fc']['system_id'], config['fc']['component_id']))
        try:
            commands.check()
            client.open(identity['config_sha256'])
            commands.check()
            receipt = client.stage(request)
            staged = True
            report('staged', **receipt)
            while True:
                commands.check()
                if commands.rtl is not None:
                    action, commands.rtl = commands.rtl, None
                    if action['nonce'] != nonce:
                        raise ValueError('RTL_session_mismatch')
                    # Set before transmit: a lost reply cannot authorize LAND.
                    rtl_requested = True
                    commands.start = None
                    client.rtl()
                current = observe(client)
                report('execution_status', **current)
                commands.check()
                if current['can_exit']:
                    reason = current['reason'] or current['phase']
                    break
                if commands.start is not None and not rtl_requested:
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
            if not current['can_exit'] and not rtl_requested:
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
        if rtl_requested:
            current.update(rtl_requested=True, landing_verified=False)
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
