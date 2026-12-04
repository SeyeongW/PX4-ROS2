"""Transfer one exact local preview to Pi memory; never issue a flight command.

The complete Bezier geometry and time laws are hashed, not display samples.
The temporary SSH responder validates RF delivery and evaluates finite PVAJ and
C2 joins, then discards its memory on exit. This is not an executable mission,
a continuous dynamics certification, or an observation of live FC position.
"""
import argparse
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import signal
import subprocess
import sys
import time

from . import station_preflight as preflight

PAYLOAD_TYPE = 32769  # Separate from the synthetic station_rehearsal protocol.
MODEL = 'cubic_bezier_quintic_v1'
MAX_INPUT, MAX_PLAN, CHUNK_BYTES = 262144, 16384, 48
MAX_SEQUENCE, CANCEL_SEQUENCE = 400, 999
HOLD_SECONDS, LEASE_SECONDS, KEEPALIVE_SECONDS = 30., 4., 1.
DEFAULT_TIMING = [0., 0., 0., 1., 1., 1.]
INPUT_KEYS = {'action', 'field_profile_revision', 'home_source', 'frame_id', 'target_source',
              'target_stamp_sec', 'home_world', 'target_world', 'local_geometry_ready',
              'command_ready', 'plan'}


def compact(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)


def parse_json(data):
    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError('duplicate_json_key')
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def number(value, name, low=-10000., high=10000.):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and low <= value <= high
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError('invalid_' + name)
    return float(value)


def vector(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError('invalid_' + name)
    return [number(item, name) for item in value]


def label(value, name):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,96}', value):
        raise ValueError('invalid_' + name)
    return value


def normalize(request):
    """Retain every exact curve/time coefficient and explicit local provenance.

    Display samples and planner diagnostics are not transport geometry. Only a
    manually supplied start is currently accepted; neither endpoint is an FC fix.
    """
    if not isinstance(request, dict) or set(request) != INPUT_KEYS:
        raise ValueError('invalid_prepare_fields')
    if (request['action'] != 'prepare' or request['home_source'] != 'manual_user'
            or request['local_geometry_ready'] is not True
            or type(request['command_ready']) is not bool):
        raise ValueError('invalid_prepare_state')
    frame = label(request['frame_id'], 'frame_id')
    if frame != 'world_z_up':
        raise ValueError('unsupported_local_frame')
    home, target = (vector(request[key], key) for key in ('home_world', 'target_world'))
    plan = request['plan']
    if (not isinstance(plan, dict) or plan.get('model') != MODEL
            or plan.get('frame_id') != 'world' or plan.get('valid', True) is not True):
        raise ValueError('invalid_curve_model')
    if vector(plan.get('home'), 'plan_home') != home:
        raise ValueError('home_mismatch')
    if 'target_world' in plan and vector(plan['target_world'], 'plan_target') != target:
        raise ValueError('target_mismatch')
    goal = vector(plan.get('goal'), 'goal')
    duration = number(plan.get('duration_s'), 'duration', 1e-6, 3600.)
    source_segments = plan.get('segments')
    if not isinstance(source_segments, list) or not 1 <= len(source_segments) <= 32:
        raise ValueError('invalid_segments')
    segments, end, position = [], 0., home
    for segment in source_segments:
        if not isinstance(segment, dict):
            raise ValueError('invalid_segment')
        start = number(segment.get('start_time_s'), 'segment_start', 0., 3600.)
        length = number(segment.get('duration_s'), 'segment_duration', 1e-6, 3600.)
        if not math.isclose(start, end, rel_tol=0., abs_tol=1e-8):
            raise ValueError('discontinuous_segment_time')
        points = segment.get('control_points')
        if not isinstance(points, list) or len(points) != 4:
            raise ValueError('invalid_control_points')
        points = [vector(point, 'control_point') for point in points]
        if any(abs(a-b) > 1e-8 for a, b in zip(points[0], position)):
            raise ValueError('discontinuous_segment_position')
        timing = segment.get('time_control_points', DEFAULT_TIMING)
        if not isinstance(timing, list) or len(timing) != 6:
            raise ValueError('invalid_time_controls')
        timing = [number(value, 'time_control', 0., 1.) for value in timing]
        if timing[0] != 0. or timing[-1] != 1. or any(b < a-1e-12 for a, b in zip(timing, timing[1:])):
            raise ValueError('invalid_time_controls')
        segments.append(dict(phase=label(segment.get('phase'), 'phase'), start_time_s=start,
                             duration_s=length, control_points=points, time_control_points=timing))
        end, position = start + length, points[-1]
    if not math.isclose(end, duration, rel_tol=0., abs_tol=1e-8) or position != goal:
        raise ValueError('path_endpoint_mismatch')
    normalized = dict(action='prepare', field_profile_revision=label(request['field_profile_revision'], 'field_profile_revision'),
                      home_source='manual_user', frame_id=frame,
                      target_source=label(request['target_source'], 'target_source'),
                      target_stamp_sec=number(request['target_stamp_sec'], 'target_stamp', 0., 1e11),
                      home_world=home, target_world=target, local_geometry_ready=True,
                      command_ready=request['command_ready'],
                      plan=dict(model=MODEL, frame_id='world', home=home, goal=goal,
                                duration_s=duration, segments=segments))
    if len(compact(normalized).encode()) > MAX_PLAN:
        raise ValueError('prepared_plan_too_large')
    return normalized


def digest(envelope):
    return hashlib.sha256(compact(envelope).encode()).hexdigest()


def metadata(envelope=None):
    result = dict(flight_ready=False, actual_fc_position_observed=False,
                  execution_enabled=False, retained_after_exit=False)
    if envelope is not None:
        result.update({key: envelope[key] for key in ('field_profile_revision', 'home_source', 'frame_id',
                      'target_source', 'target_stamp_sec', 'home_world', 'target_world')})
    return result


class Receiver:
    """One nonce-scoped memory receipt. No start, pose or actuator operations."""
    def __init__(self, nonce, *, hold=False, clock=None):
        self.nonce, self.cache, self.data = nonce, {}, bytearray()
        self.byte_count = self.expected_hash = self.envelope = None
        self.finished = self.cancelled = False
        self.hold, self.clock = hold, clock or time.monotonic
        self.last_request = self.clock()
        self.hold_deadline = self.release_reason = None

    def release(self, reason):
        self.data.clear()
        self.cache.clear()
        self.byte_count = self.expected_hash = self.envelope = None
        self.finished = True
        self.cancelled = reason == 'cancelled'
        self.release_reason = self.release_reason or reason

    def expire(self):
        """Run before replay lookup, including when the radio receives nothing."""
        if not self.hold or self.release_reason is not None:
            return
        now = self.clock()
        if self.hold_deadline is not None and now >= self.hold_deadline:
            self.release('hold_expired')
        elif now - self.last_request >= LEASE_SECONDS:
            self.release('link_lost')

    def handle(self, request):
        self.expire()
        if not isinstance(request, dict) or request.get('n') != self.nonce:
            return None
        seq = request.get('q')
        if type(seq) is not int or not (0 <= seq < MAX_SEQUENCE or seq == CANCEL_SEQUENCE):
            return None
        reply = dict(n=self.nonce, q=seq, ok=False)
        if request == dict(n=self.nonce, q=CANCEL_SEQUENCE, o='cancel'):
            self.release('cancelled')
            return dict(reply, ok=True, s='cleared')
        if self.release_reason is not None:
            return dict(reply, e=self.release_reason)
        try:
            content = compact(request)
        except (ValueError, TypeError, OverflowError):
            return dict(reply, e='invalid_payload')
        if seq in self.cache:
            previous, response = self.cache[seq]
            return response if previous == content else dict(reply, e='sequence_conflict')
        if self.finished:
            return dict(reply, e='finished')
        if seq != len(self.cache):
            return dict(reply, e='sequence_order')
        try:
            operation = request.get('o')
            fields = {'begin': {'b', 'h'}, 'part': {'d'}, 'commit': set()}
            if self.hold:
                fields['keep'] = {'h'}
            if operation not in fields or set(request) != {'n', 'q', 'o'} | fields[operation]:
                raise ValueError('invalid_fields')
            if self.envelope is not None and operation != 'keep':
                raise ValueError('already_committed')
            if operation == 'begin':
                if (seq != 0 or type(request['b']) is not int or not 1 <= request['b'] <= MAX_PLAN
                        or not isinstance(request['h'], str)
                        or re.fullmatch('[0-9a-f]{64}', request['h']) is None):
                    raise ValueError('invalid_begin')
                self.byte_count, self.expected_hash = request['b'], request['h']
            elif operation == 'part':
                if self.byte_count is None or not isinstance(request['d'], str):
                    raise ValueError('not_begun')
                try:
                    data = base64.b64decode(request['d'], validate=True)
                except (ValueError, TypeError):
                    raise ValueError('invalid_chunk') from None
                remaining = self.byte_count - len(self.data)
                if len(data) != min(CHUNK_BYTES, remaining) or not data:
                    raise ValueError('invalid_chunk_size')
                self.data.extend(data)
            elif operation == 'commit':
                if (self.byte_count != len(self.data)
                        or hashlib.sha256(self.data).hexdigest() != self.expected_hash):
                    raise ValueError('hash_mismatch')
                envelope = normalize(parse_json(self.data))
                if compact(envelope).encode() != self.data:
                    raise ValueError('noncanonical_plan')
                from .field_trajectory import validate_samples
                validate_samples(envelope['plan'])
                self.envelope, self.finished = envelope, not self.hold
                if self.hold:
                    self.hold_deadline = self.clock() + HOLD_SECONDS
                reply.update(h=self.expected_hash, c=len(envelope['plan']['segments']), v=1)
            else:
                if self.envelope is None or request['h'] != self.expected_hash:
                    raise ValueError('not_held_or_hash_mismatch')
                remaining = max(0, math.floor((self.hold_deadline-self.clock()) * 1000))
                reply.update(h=self.expected_hash, r=remaining)
            reply['ok'] = True
            self.last_request = self.clock()
        except (ValueError, KeyError, TypeError, UnicodeError, OverflowError) as error:
            reply['e'] = str(error)[:40]
        self.cache[seq] = (content, reply)
        return reply


def codec(port, system):
    from pymavlink.dialects.v20 import common
    parser = common.MAVLink(port, srcSystem=system, srcComponent=preflight.COMPONENT)
    parser.robust_parsing = True
    return parser


def send(parser, packet, target, *, payload_type=PAYLOAD_TYPE):
    payload = compact(packet).encode()
    if len(payload) > 128:
        raise ValueError('RF payload exceeds 128 bytes')
    parser.tunnel_send(target, preflight.COMPONENT, payload_type, len(payload),
                       list(payload) + [0] * (128-len(payload)))


def decode(message, *, remote=False, payload_type=PAYLOAD_TYPE):
    source, target = ((preflight.LOCAL_ID, preflight.REMOTE_ID) if remote
                      else (preflight.REMOTE_ID, preflight.LOCAL_ID))
    if (message.get_type() != 'TUNNEL' or message.get_srcSystem() != source
            or message.get_srcComponent() != preflight.COMPONENT
            or message.target_system != target or message.target_component != preflight.COMPONENT
            or message.payload_type != payload_type or not 0 < message.payload_length <= 128):
        return None
    try:
        value = parse_json(bytes(message.payload[:message.payload_length]))
        return value if isinstance(value, dict) else None
    except (ValueError, UnicodeError, TypeError, RecursionError):
        return None


class RemoteRejection(RuntimeError):
    """A matching negative ACK, distinct from timeout or local cancellation."""


class Client:
    def __init__(self, port, nonce, *, timeout=.7, check_cancel=None, payload_type=PAYLOAD_TYPE):
        self.port, self.nonce, self.timeout = port, nonce, timeout
        self.payload_type = payload_type
        self.parser = codec(port, preflight.LOCAL_ID)
        self.sequence = self.retries = 0
        self.check_cancel = check_cancel or (lambda: None)

    def request(self, operation, **values):
        packet = dict(n=self.nonce, q=self.sequence, o=operation, **values)
        response = self._exchange(packet)
        self.sequence += 1
        return response

    def cancel(self):
        """Only a matching RF acknowledgement proves remote memory was cleared."""
        response = self._exchange(dict(n=self.nonce, q=CANCEL_SEQUENCE, o='cancel'),
                                  attempts=2, cancellable=False)
        return response.get('s') == 'cleared'

    def _exchange(self, packet, *, attempts=3, cancellable=True):
        for attempt in range(attempts):
            if cancellable:
                self.check_cancel()
            if attempt:
                self.retries += 1
            send(self.parser, packet, preflight.REMOTE_ID, payload_type=self.payload_type)
            deadline = time.monotonic() + (self.timeout if cancellable else min(self.timeout, .7))
            while time.monotonic() < deadline:
                if cancellable:
                    self.check_cancel()
                for message in self.parser.parse_buffer(self.port.read(512)) or ():
                    response = decode(message, payload_type=self.payload_type)
                    if (response is None or response.get('n') != self.nonce
                            or type(response.get('q')) is not int or response['q'] != packet['q']):
                        continue
                    if response.get('ok') is not True:
                        raise RemoteRejection('Pi 준비본 거절: ' + str(response.get('e', 'invalid_response')))
                    return response
        raise TimeoutError('RF 준비본 응답 시간 초과: ' + packet['o'])


def emit(value):
    print(json.dumps(value, separators=(',', ':'), ensure_ascii=False, allow_nan=False), flush=True)


def exchange(client, request):
    envelope = normalize(request)
    data, expected_hash = compact(envelope).encode(), digest(envelope)
    emit(dict(metadata(envelope), event='progress', stage='prepare', plan_sha256=expected_hash,
              bytes_total=len(data), segment_count=len(envelope['plan']['segments'])))
    upload_started = time.monotonic()
    client.request('begin', b=len(data), h=expected_hash)
    for index in range(0, len(data), CHUNK_BYTES):
        client.request('part', d=base64.b64encode(data[index:index+CHUNK_BYTES]).decode())
    response = client.request('commit')
    upload_elapsed = time.monotonic() - upload_started
    if (response.get('h') != expected_hash or type(response.get('c')) is not int
            or response['c'] != len(envelope['plan']['segments'])):
        raise ValueError('Pi 준비본 해시·구간 수 불일치')
    if type(response.get('v')) is not int or response['v'] != 1:
        raise ValueError('Pi 곡선 계산 검증 응답 없음')
    if not math.isfinite(upload_elapsed) or upload_elapsed <= 0.:
        raise ValueError('invalid_upload_elapsed')
    # Useful canonical bytes, excluding protocol overhead and SSH setup/exit.
    # This is observed application goodput, not the modem's configured RF baud.
    payload_bytes_per_sec = len(data) / upload_elapsed
    if not math.isfinite(payload_bytes_per_sec * 8.):
        raise ValueError('invalid_upload_rate')
    return dict(metadata(envelope), success=True, state='preview_staged', plan_sha256=expected_hash,
                curve_validation='finite_pvaj_c2_v1',
                acknowledged_segments=response['c'], acknowledged_bytes=len(data), retries=client.retries,
                upload_elapsed_s=upload_elapsed, payload_bytes_per_sec=payload_bytes_per_sec,
                payload_bits_per_sec=payload_bytes_per_sec * 8.,
                detail='Pi 곡선 수신·PVAJ·구간 연결 확인 · 비행 실행 없음')


def wait_held(client, result, process):
    """Keep only this acknowledged path in memory; there is no start operation."""
    deadline = time.monotonic() + HOLD_SECONDS
    for heartbeat in range(1, int(HOLD_SECONDS / KEEPALIVE_SECONDS)+1):
        client.check_cancel()
        if process.poll() is not None:
            raise ConnectionError('Pi 준비본 응답기 연결 종료')
        started = time.monotonic()
        if started >= deadline:
            break
        response = client.request('keep', h=result['plan_sha256'])
        remaining = response.get('r')
        if (response.get('h') != result['plan_sha256'] or type(remaining) is not int
                or not 0 <= remaining <= int(HOLD_SECONDS * 1000)):
            raise ValueError('Pi 대기 ACK 해시·남은 시간 불일치')
        # A replayed ACK cannot add time. Subtract the complete local exchange
        # time conservatively; no comparison between the hosts' clocks is used.
        deadline = min(deadline, started + remaining / 1000.)
        now = time.monotonic()
        if now >= deadline:
            break
        emit(dict(result, event='held', held=True, lease_seconds=LEASE_SECONDS,
                  hold_remaining_s=deadline-now, heartbeat_seq=heartbeat,
                  detail='Pi 경로 메모리 보관 중 · 최대 30초 · 비행 실행 불가'))
        next_request = min(deadline, started + KEEPALIVE_SECONDS)
        while time.monotonic() < next_request:
            client.check_cancel()
            if process.poll() is not None:
                raise ConnectionError('Pi 준비본 응답기 연결 종료')
            time.sleep(min(.05, max(0., next_request-time.monotonic())))
    return 'hold_expired'


def bootstrap():
    # Send the same local evaluator used by simulation, without a Pi install or
    # another approximation of the curve. NumPy must already exist on the Pi.
    from importlib import import_module
    names = ('balloon_locator.station_preflight', 'jol_perception.observation_path',
             'jol_perception.static_flight_core', 'balloon_locator.field_trajectory')
    lines = ['import sys, types, json', 'try:']
    for package in ('balloon_locator', 'jol_perception'):
        lines.extend([f' package = types.ModuleType({package!r}); package.__path__ = []',
                      f' sys.modules[{package!r}] = package'])
    for name in names:
        module_source = Path(import_module(name).__file__).read_text()
        lines.extend([f' helper = types.ModuleType({name!r})',
                      f' helper.__package__ = {name.rpartition(".")[0]!r}',
                      ' sys.modules[helper.__name__] = helper',
                      f' exec(compile({module_source!r}, {name!r}, "exec"), helper.__dict__)'])
    lines.extend(['except ImportError as error:',
                  ' print(json.dumps(dict(state="fail", detail="Pi curve evaluator dependency: "+str(error))), flush=True)',
                  ' raise SystemExit(1)'])
    source = Path(__file__).read_text()
    lines.append(f'exec(compile({source!r}, "<prepare>", "exec"), '
                 '{"__name__": "__main__", "__package__": "balloon_locator"})')
    return '\n'.join(lines)+'\n'


def remote_respond(args):
    from .field_trajectory import validate_samples  # Check dependencies before opening RF.
    state, detail, _ = preflight.port_readiness(args.telemetry_device)
    if state != 'pass':
        emit(dict(state=state, detail=detail))
        return 1
    with preflight.open_radio(args.telemetry_device, args.telemetry_baud) as port:
        receiver = Receiver(f'{args.nonce:016x}', hold=getattr(args, 'hold', False))
        parser = codec(port, preflight.REMOTE_ID)
        emit(dict(state='ready'))
        finish_deadline, last_request = None, time.monotonic()
        release_reported = False
        try:
            while finish_deadline is None or time.monotonic() < finish_deadline:
                receiver.expire()
                if receiver.hold and receiver.release_reason is not None and not release_reported:
                    emit(dict(event='remote_released', reason=receiver.release_reason,
                              held=False, memory_cleared=True))
                    release_reported = True
                    finish_deadline = time.monotonic() + 2.5
                if not receiver.hold and time.monotonic() - last_request > LEASE_SECONDS:
                    return 1
                for message in parser.parse_buffer(port.read(512)) or ():
                    response = receiver.handle(decode(message, remote=True))
                    if response is None:
                        continue
                    send(parser, response, preflight.LOCAL_ID)
                    if response.get('ok'):
                        last_request = time.monotonic()
                    if receiver.cancelled and not receiver.hold:
                        return 130
                    if receiver.finished and not receiver.hold and finish_deadline is None:
                        finish_deadline = time.monotonic() + 2.5
            return 130 if receiver.cancelled else (1 if receiver.release_reason == 'link_lost' else 0)
        finally:
            if receiver.hold:
                receiver.release(receiver.release_reason or 'failed')
                if not release_reported:
                    emit(dict(event='remote_released', reason=receiver.release_reason,
                              held=False, memory_cleared=True))


class Input:
    """Read one bounded JSON line, then accept only cancellation while uploading."""
    def __init__(self, stream, *, eof_cancels=False):
        self.fd, self.pending, self.closed = stream.fileno(), bytearray(), False
        self.eof_cancels = eof_cancels

    def poll(self, timeout=0.):
        if self.closed or not select.select([self.fd], [], [], timeout)[0]:
            return None
        data = os.read(self.fd, 4096)
        if not data:
            self.closed = True
            return None
        self.pending.extend(data)
        if len(self.pending) > MAX_INPUT:
            raise ValueError('prepare_input_too_large')
        return self.line()

    def line(self):
        if b'\n' not in self.pending:
            return None
        row, remaining = bytes(self.pending).split(b'\n', 1)
        self.pending[:] = remaining
        return parse_json(row)

    def read_prepare(self):
        deadline = time.monotonic() + 10.
        while time.monotonic() < deadline:
            value = self.poll(.1)
            if value is not None:
                return normalize(value)
            if self.closed:
                raise ValueError('prepare_input_closed')
        raise TimeoutError('prepare_input_timeout')

    def check_cancel(self):
        value = self.line()
        if value is None:
            value = self.poll()
        if value == {'action': 'cancel'}:
            raise KeyboardInterrupt()
        if value is not None:
            raise ValueError('only_cancel_allowed_after_prepare')
        if self.closed and self.pending.strip():
            raise ValueError('incomplete_cancel_input')
        if self.closed and self.eof_cancels:
            raise KeyboardInterrupt()


def run(args, request, *, check_cancel=None):
    request = normalize(request)  # Validate before opening a device or SSH.
    state, detail, _ = preflight.port_readiness(args.telemetry_device)
    if state != 'pass':
        raise RuntimeError(detail)
    nonce = secrets.randbits(63) or 1
    hold = getattr(args, 'hold', False)
    emit(dict(metadata(request), event='progress', stage='connect', detail='Pi 준비본 검증 연결'))
    with preflight.open_radio(args.telemetry_device, args.telemetry_baud) as port:
        argv = preflight.ssh_args(args.pi_host, args.telemetry_device,
                                  args.telemetry_baud, '--remote-respond', nonce)
        if hold:
            argv[-1] += ' --hold'
        process = subprocess.Popen(argv, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        client = None
        result, reason, error_detail = None, 'failed', ''
        try:
            client = Client(port, f'{nonce:016x}', check_cancel=check_cancel)
            process.stdin.write(bootstrap())
            process.stdin.close()
            preflight.read_remote_ready(process)
            result = exchange(client, request)
            if hold:
                reason = wait_held(client, result, process)
            else:
                if check_cancel:
                    check_cancel()
                if process.wait(timeout=4) != 0:
                    raise RuntimeError('Pi 준비본 응답기 종료 오류')
                if check_cancel:
                    check_cancel()
                return result
        except BaseException as error:
            if not hold:
                try:
                    send(codec(port, preflight.LOCAL_ID), dict(n=f'{nonce:016x}', q=CANCEL_SEQUENCE, o='cancel'),
                         preflight.REMOTE_ID)
                except (OSError, ValueError):
                    pass
                raise
            reason = ('cancelled' if isinstance(error, KeyboardInterrupt) else
                      'link_lost' if isinstance(error, OSError) else 'failed')
            error_detail = str(error)
        finally:
            try:
                if hold:
                    try:
                        remote_cleared = client.cancel() if client is not None else False
                    except (OSError, ValueError, RuntimeError, KeyboardInterrupt):
                        remote_cleared = False
                    result = dict(result or metadata(request), success=reason == 'hold_expired',
                                  state='released', held=False, plan_sha256=digest(request),
                                  remote_cleared=remote_cleared, reason=reason,
                                  detail=error_detail or 'Pi 경로 대기 종료 · 비행 실행 없음')
                    emit(dict(result, event='released'))
            finally:
                preflight.stop_process(process)
                process.stdin.close()
                process.stdout.close()
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pi-host', default='balloon-pi')
    parser.add_argument('--telemetry-device', default=preflight.DEFAULT_DEVICE)
    parser.add_argument('--telemetry-baud', type=int, default=57600)
    parser.add_argument('--hold', action='store_true', help='수신 경로를 최대 30초 보관 · 비행 실행 불가')
    parser.add_argument('--remote-respond', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--nonce', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    preflight.validate_inputs(args.pi_host, args.telemetry_device, args.telemetry_baud)

    def cancel(signum, frame):
        if signum == signal.SIGALRM:
            raise TimeoutError('prepare_session_timeout')
        raise KeyboardInterrupt()

    previous = {sig: signal.signal(sig, cancel) for sig in
                (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM)}
    signal.alarm(120)
    try:
        if args.remote_respond:
            if not 0 < args.nonce < 2**63:
                raise ValueError('invalid nonce')
            return remote_respond(args)
        stream = Input(sys.stdin, eof_cancels=args.hold)
        result = run(args, stream.read_prepare(), check_cancel=stream.check_cancel)
        emit(dict(result, event='complete'))
        if args.hold:
            return 130 if result['reason'] == 'cancelled' else (0 if result['reason'] == 'hold_expired' else 1)
        return 0
    except KeyboardInterrupt:
        if not args.remote_respond:
            emit(dict(metadata(), event='complete', success=False, state='cancelled', detail='준비본 전달 취소'))
        return 130
    except (OSError, ValueError, RuntimeError, ImportError, RecursionError, subprocess.TimeoutExpired) as error:
        if args.remote_respond:
            emit(dict(state='fail', detail=str(error)))
        else:
            emit(dict(metadata(), event='complete', success=False, state='failed', detail=str(error)))
        return 1
    finally:
        signal.alarm(0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    sys.exit(main())
