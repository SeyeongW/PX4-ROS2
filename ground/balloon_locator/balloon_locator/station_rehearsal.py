"""Bounded RF path rehearsal; synthetic positions, no FC or flight messages.

The Pi receives a 32-point preview and reports samples from that preview. This
checks transport and path agreement, not physical flight or tracking dynamics.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import select
import signal
import subprocess
import sys
import time

from . import station_preflight as preflight

FRAME, SOURCE = 'world_z_up_test', 'synthetic_test'
HOME, TARGET = [0., 0., .5], [30., 12., 10.]
POINTS, PAYLOAD_TYPE = 32, 32768
PLANNER_KEYS = ('path_kind', 'takeoff_height', 'standoff', 'vertical_handle', 'approach_handle',
                'min_duration', 'max_speed', 'max_acceleration', 'max_jerk', 'clearance',
                'sample_period', 'body_radius', 'takeoff_min_duration', 'controller_profile',
                'continuous_takeoff', 'takeoff_join_speed', 'overrun_distance',
                'target_is_virtual_waypoint', 'target_is_pass_through_gate', 'gate_width',
                'gate_height', 'gate_exit_distance', 'gate_crossing_speed',
                'gate_crossing_tangential_acceleration')


def compact(value):
    return json.dumps(value, separators=(',', ':'), sort_keys=True, allow_nan=False)


def digest(points):
    return hashlib.sha256(compact(points).encode()).hexdigest()


def finite_vector(value, length):
    return (isinstance(value, list) and len(value) == length
            and all(type(item) in (int, float) and math.isfinite(item)
                    and abs(item) <= 10000 for item in value))


class Receiver:
    """One memory-only test session; duplicates cannot apply a point twice."""
    def __init__(self, nonce):
        self.nonce, self.cache, self.points = nonce, {}, []
        self.identified = self.started = self.committed = self.finished = False
        self.cancelled = False
        self.test_started = self.held = False
        self.expected_hash = None

    def handle(self, request):
        if not isinstance(request, dict) or request.get('n') != self.nonce:
            return None
        seq = request.get('q')
        if type(seq) is not int or not 0 <= seq < 100:
            return None
        reply = dict(n=self.nonce, q=seq, ok=False)
        try:
            content = compact(request)
        except (ValueError, TypeError, OverflowError):
            return dict(reply, e='invalid_payload')
        # Reserved cancellation is independent of a possibly lost final ACK.
        if request == dict(n=self.nonce, q=99, o='cancel'):
            self.points.clear()
            self.cancelled = self.finished = True
            self.committed = self.test_started = False
            return dict(reply, ok=True)
        if self.cancelled:
            return dict(reply, e='cancelled')
        if self.finished and request.get('o') != 'finish':
            return dict(reply, e='finished')
        if seq in self.cache:
            previous, response = self.cache[seq]
            return response if previous == content else dict(reply, e='sequence_conflict')
        if seq != len(self.cache):
            return dict(reply, e='sequence_order')
        try:
            operation = request.get('o')
            fields = {'pose': {'f', 's'}, 'begin': {'c', 'h'}, 'point': {'i', 'p'},
                      'commit': set(), 'ready': {'h'}, 'start': {'h'}, 'sample': {'i'},
                      'hold': set(), 'finish': set()}
            if (not isinstance(operation, str) or operation not in fields
                    or set(request) != {'n', 'q', 'o'} | fields[operation]):
                raise ValueError('invalid_fields')
            if operation == 'pose':
                if seq != 0 or request['f'] != FRAME or request['s'] != SOURCE:
                    raise ValueError('invalid_frame_or_source')
                self.identified = True
                reply.update(p=HOME, f=FRAME, s=SOURCE)
            elif operation == 'begin':
                if (not self.identified or seq != 1 or type(request['c']) is not int
                        or request['c'] != POINTS):
                    raise ValueError('invalid_count')
                value = request['h']
                if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                    raise ValueError('invalid_hash')
                self.expected_hash, self.started = value, True
            elif operation == 'point':
                index, point = request['i'], request['p']
                if (not self.started or self.committed or type(index) is not int
                        or index != len(self.points) or index >= POINTS
                        or not finite_vector(point, 4) or point[0] < 0):
                    raise ValueError('invalid_point')
                if not self.points and (point[0] != 0 or point[1:] != HOME):
                    raise ValueError('invalid_start')
                if self.points and point[0] <= self.points[-1][0]:
                    raise ValueError('invalid_time')
                self.points.append(point)
                reply['i'] = index
            elif operation == 'commit':
                if (len(self.points) != POINTS or self.committed
                        or digest(self.points) != self.expected_hash):
                    raise ValueError('path_mismatch')
                self.committed = True
                reply.update(c=POINTS, h=self.expected_hash)
            elif operation in ('ready', 'start'):
                if (not self.committed or self.test_started or self.held
                        or request['h'] != self.expected_hash):
                    raise ValueError('start_not_ready')
                if operation == 'start':
                    self.test_started = True  # Memory only; no flight executor exists here.
                reply['s'] = 'test_started' if operation == 'start' else 'test_ready'
            elif operation == 'sample':
                index = request['i']
                if (not self.test_started or self.held or type(index) is not int
                        or not 0 <= index < POINTS):
                    raise ValueError('invalid_sample')
                reply.update(i=index, p=self.points[index])
            elif operation == 'hold':
                if not self.test_started or self.held:
                    raise ValueError('hold_not_ready')
                self.held = True
                reply['s'] = 'test_hold'
            else:
                if not self.held:
                    raise ValueError('not_held')
                self.finished = True
            reply['ok'] = True
        except (ValueError, KeyError) as error:
            reply['e'] = str(error)
        self.cache[seq] = (content, reply)
        return reply


def codec(port, system):
    from pymavlink.dialects.v20 import common
    parser = common.MAVLink(port, srcSystem=system, srcComponent=preflight.COMPONENT)
    parser.robust_parsing = True
    return parser


def send(parser, packet, target):
    payload = compact(packet).encode()
    if len(payload) > 128:
        raise ValueError('RF payload exceeds 128 bytes')
    parser.tunnel_send(target, preflight.COMPONENT, PAYLOAD_TYPE, len(payload),
                       list(payload) + [0] * (128 - len(payload)))


def decode(message, *, remote=False):
    source, target = ((preflight.LOCAL_ID, preflight.REMOTE_ID) if remote
                      else (preflight.REMOTE_ID, preflight.LOCAL_ID))
    if (message.get_type() != 'TUNNEL' or message.get_srcSystem() != source
            or message.get_srcComponent() != preflight.COMPONENT
            or message.target_system != target or message.target_component != preflight.COMPONENT
            or message.payload_type != PAYLOAD_TYPE or not 0 < message.payload_length <= 128):
        return None
    try:
        packet = json.loads(bytes(message.payload[:message.payload_length]).decode(),
                            parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        return packet if isinstance(packet, dict) else None
    except (ValueError, UnicodeError, TypeError):
        return None


class Client:
    def __init__(self, port, nonce, *, timeout=.7):
        self.port, self.nonce, self.timeout = port, nonce, timeout
        self.parser = codec(port, preflight.LOCAL_ID)
        self.sequence = self.retries = 0

    def request(self, operation, **values):
        packet = dict(n=self.nonce, q=self.sequence, o=operation, **values)
        for attempt in range(3):
            if attempt:
                self.retries += 1
            send(self.parser, packet, preflight.REMOTE_ID)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                for message in self.parser.parse_buffer(self.port.read(512)) or ():
                    response = decode(message)
                    if (response is None or response.get('n') != self.nonce
                            or type(response.get('q')) is not int
                            or response['q'] != self.sequence):
                        continue
                    if response.get('ok') is not True:
                        raise RuntimeError('Pi 경로 거절: ' + str(response.get('e', 'invalid_response')))
                    self.sequence += 1
                    return response
        raise TimeoutError('RF 응답 시간 초과: ' + operation)


def preview_path(home):
    from jol_perception.static_flight_core import build_static_plan
    from .stl_airframe import load_profile
    if not finite_vector(home, 3) or home != HOME:
        raise ValueError('invalid synthetic start position')
    # Rehearsal only: use the current MC simulation profile, never hardware defaults.
    profile = load_profile(Path(__file__).resolve().parents[1] / 'config' / 'stl_pacer_quad.json')
    options = {key: value for key, value in profile['flight_parameters'].items() if key in PLANNER_KEYS}
    plan = build_static_plan(home, TARGET, **options,
                            target_covariance=[[.01, 0., 0.], [0., .01, 0.], [0., 0., .01]])
    samples = plan['samples']
    if len(samples) < POINTS:
        raise ValueError('too few path samples')
    indices = [round(index * (len(samples) - 1) / (POINTS - 1)) for index in range(POINTS)]
    points = [[round(float(samples[index]['time_s']), 5),
               *[round(float(value), 5) for value in samples[index]['position']]] for index in indices]
    if points[0] != [0., *home] or any(b[0] <= a[0] for a, b in zip(points, points[1:])):
        raise ValueError('invalid preview sequence')
    full_points = [[float(row['time_s']), *map(float, row['position'])] for row in samples]
    return points, dict(home=list(home), goal=full_points[-1][1:], target_world=TARGET,
                        standoff_m=plan['standoff_m'], controller_profile=plan['controller_profile'],
                        max_speed_m_s=options['max_speed'], duration_s=plan['duration_s'],
                        takeoff_height_m=options['takeoff_height'],
                        continuous_takeoff=options['continuous_takeoff'], gate=plan.get('gate'),
                        command_limits=plan['command_limits'], samples_sha256=digest(full_points),
                        samples=[dict(time_s=row[0], position=row[1:]) for row in full_points])


def emit(packet):
    line = json.dumps(packet, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    if len(line.encode()) + 1 > 65536:
        raise ValueError('UI event exceeds 64 KiB')
    print(line, flush=True)


def progress(stage, detail):
    emit(dict(event='progress', stage=stage, detail=detail))


def test_metadata():
    return dict(test_only=True, flight_ready=False, vehicle_source=SOURCE,
                frame_id=FRAME, actual_fc_position_observed=False)


def wait_for_start(client, expected_hash, *, input_stream=None, timeout=30.):
    """Bounded UI stdin wait; RF keepalives maintain only this synthetic session."""
    stream = sys.stdin if input_stream is None else input_stream
    deadline, next_keepalive = time.monotonic() + timeout, time.monotonic()
    pending, keepalives = bytearray(), 0
    while time.monotonic() < deadline:
        now = time.monotonic()
        if now >= next_keepalive:
            if keepalives >= 30:
                break
            if client.request('ready', h=expected_hash).get('s') != 'test_ready':
                raise ValueError('Pi 모의 대기 ACK 불일치')
            keepalives += 1
            next_keepalive = time.monotonic() + 1.
        if time.monotonic() >= deadline:
            break
        readable, _, _ = select.select([stream], [], [], max(0., min(.1, deadline-time.monotonic())))
        if not readable:
            continue
        data = os.read(stream.fileno(), 1024)
        if not data:
            raise RuntimeError('모의 출발 입력 종료')
        pending.extend(data)
        if len(pending) > 1024:
            raise ValueError('모의 출발 입력 길이 오류')
        if b'\n' in pending:
            line, remainder = bytes(pending).split(b'\n', 1)
            value = json.loads(line)
            if remainder.strip() or value != dict(action='start', plan_sha256=expected_hash):
                raise ValueError('모의 출발 요청·경로 해시 불일치')
            return
    raise TimeoutError('모의 출발 대기 30초 초과')


def exchange(client, await_start=None):
    progress('position', 'Pi 모의 시작 위치 수신')
    response = client.request('pose', f=FRAME, s=SOURCE)
    home = response.get('p')
    if response.get('f') != FRAME or response.get('s') != SOURCE or home != HOME:
        raise ValueError('Pi 모의 위치 기준 불일치')
    points, path = preview_path(home)
    expected_hash = digest(points)
    emit(dict(test_metadata(), event='plan', path=path, home_world=home,
              target_world=TARGET, plan_sha256=expected_hash, transport_points=points))
    client.request('begin', c=POINTS, h=expected_hash)
    progress('path', '모의 경로 32점 RF 전송')
    for index, point in enumerate(points):
        response = client.request('point', i=index, p=point)
        if type(response.get('i')) is not int or response['i'] != index:
            raise ValueError('Pi 경로 순번 불일치')
    response = client.request('commit')
    if response.get('h') != expected_hash or type(response.get('c')) is not int or response['c'] != POINTS:
        raise ValueError('Pi 경로 해시·개수 불일치')
    emit(dict(test_metadata(), event='ready', plan_sha256=expected_hash,
              transmitted_points=POINTS, acknowledged_points=POINTS, transport_points=points))
    if await_start is not None:
        await_start(client, expected_hash)
    progress('start', 'Pi 모의 출발 요청 · 비행 명령 없음')
    if client.request('start', h=expected_hash).get('s') != 'test_started':
        raise ValueError('Pi 모의 출발 ACK 불일치')
    progress('progress', 'Pi 수신 경로의 모의 위치 왕복 확인')
    positions = []
    for index in (0, 8, 16, 24, 31):
        response = client.request('sample', i=index)
        if (type(response.get('i')) is not int or response['i'] != index
                or not finite_vector(response.get('p'), 4) or response['p'] != points[index]):
            raise ValueError('Pi 모의 경로 진행 위치 불일치')
        positions.append(dict(index=index, time_s=response['p'][0], position=response['p'][1:]))
    progress('hold', 'Pi 모의 정지 ACK 확인')
    if client.request('hold').get('s') != 'test_hold':
        raise ValueError('Pi 모의 정지 ACK 불일치')
    client.request('finish')
    return dict(success=True, home_world=home, target_world=TARGET, path=path,
                transport_points=points,
                transmitted_points=POINTS, acknowledged_points=POINTS,
                plan_sha256=expected_hash, remote_positions=positions, retries=client.retries,
                start_requested=True, start_acknowledged=True, hold_acknowledged=True,
                detail='MC 시뮬 경로·RF 32점·모의 출발/정지 ACK · 표적 통과 후 5m 정지 · 실제 추종 아님')


def bootstrap():
    """Only two local sources are carried through trusted SSH stdin."""
    helper_source = Path(preflight.__file__).read_text()
    source = Path(__file__).read_text()
    return ('import sys, types\n'
            'package = types.ModuleType("balloon_locator"); package.__path__ = []\n'
            'sys.modules["balloon_locator"] = package\n'
            'helper = types.ModuleType("balloon_locator.station_preflight")\n'
            'sys.modules[helper.__name__] = helper\n'
            f'exec(compile({helper_source!r}, "<preflight>", "exec"), helper.__dict__)\n'
            f'exec(compile({source!r}, "<rehearsal>", "exec"), '
            '{"__name__": "__main__", "__package__": "balloon_locator"})\n')


def remote_respond(args):
    state, detail, _ = preflight.port_readiness(args.telemetry_device)
    if state != 'pass':
        print(json.dumps(dict(state=state, detail=detail)), flush=True)
        return 1
    with preflight.open_radio(args.telemetry_device, args.telemetry_baud) as port:
        receiver = Receiver(f'{args.nonce:016x}')
        parser = codec(port, preflight.REMOTE_ID)
        print(json.dumps(dict(state='ready')), flush=True)
        finish_deadline = None
        last_request = time.monotonic()
        while finish_deadline is None or time.monotonic() < finish_deadline:
            if time.monotonic() - last_request > 4.:
                return 1
            for message in parser.parse_buffer(port.read(512)) or ():
                packet = decode(message, remote=True)
                response = receiver.handle(packet)
                if response is not None:
                    send(parser, response, preflight.LOCAL_ID)
                    if response.get('ok'):
                        last_request = time.monotonic()
                    if receiver.cancelled:
                        return 130
                    # Reply to a lost final ACK retry before naturally exiting.
                    if receiver.finished and finish_deadline is None:
                        finish_deadline = time.monotonic() + 2.5
        return 0


def run(args):
    state, detail, _ = preflight.port_readiness(args.telemetry_device)
    if state != 'pass':
        raise RuntimeError(detail)
    nonce = secrets.randbits(63) or 1
    progress('connect', 'Pi 모의 경로 응답기 연결')
    with preflight.open_radio(args.telemetry_device, args.telemetry_baud) as port:
        process = subprocess.Popen(preflight.ssh_args(args.pi_host, args.telemetry_device,
            args.telemetry_baud, '--remote-respond', nonce), stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, start_new_session=True)
        try:
            process.stdin.write(bootstrap())
            process.stdin.close()
            preflight.read_remote_ready(process)
            result = exchange(Client(port, f'{nonce:016x}'),
                              await_start=wait_for_start if args.wait_for_start else None)
            # Let the remote responder release its radio itself after final ACK.
            if process.wait(timeout=4) != 0:
                raise RuntimeError('Pi 모의 응답기 종료 오류')
            return result
        except BaseException:
            # One best-effort application cancellation; no wait during shutdown.
            # A lost cancellation is bounded by the Pi's 4 s inactivity timeout.
            try:
                send(codec(port, preflight.LOCAL_ID), dict(n=f'{nonce:016x}', q=99, o='cancel'),
                     preflight.REMOTE_ID)
            except (OSError, ValueError):
                pass
            raise
        finally:
            preflight.stop_process(process)
            process.stdin.close()
            process.stdout.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pi-host', default='balloon-pi')
    parser.add_argument('--telemetry-device', default=preflight.DEFAULT_DEVICE)
    parser.add_argument('--telemetry-baud', type=int, default=57600)
    parser.add_argument('--wait-for-start', action='store_true', help='경로 준비 후 UI 모의 출발 입력 대기')
    parser.add_argument('--remote-respond', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--nonce', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    preflight.validate_inputs(args.pi_host, args.telemetry_device, args.telemetry_baud)

    def cancel(signum, frame):
        raise KeyboardInterrupt()

    previous = {sig: signal.signal(sig, cancel) for sig in
                (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM)}
    signal.alarm(60)
    try:
        if args.remote_respond:
            if not 0 < args.nonce < 2**63:
                raise ValueError('invalid nonce')
            return remote_respond(args)
        result = dict(success=False, home_world=None, target_world=TARGET, path=None,
                      transport_points=[],
                      transmitted_points=0, acknowledged_points=0, plan_sha256=None, remote_positions=[],
                      start_requested=False, start_acknowledged=False, hold_acknowledged=False)
        try:
            result.update(run(args))
        except (OSError, ValueError, RuntimeError, TimeoutError, subprocess.TimeoutExpired) as error:
            result['detail'] = str(error)
        result.update(test_metadata(), event='complete')
        emit(result)
        return 0 if result['success'] else 1
    except KeyboardInterrupt:
        return 130
    finally:
        signal.alarm(0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    sys.exit(main())
