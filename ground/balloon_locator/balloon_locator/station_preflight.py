"""Bounded station checks. PING probes never arm or command an aircraft.

The same source is sent to the trusted SSH host's Python stdin; no remote
installation, persistent responder, or results directory is created.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

DEFAULT_DEVICE = '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'
LOCAL_ID, REMOTE_ID, COMPONENT = 250, 251, 196
PROBES = 5
# Same upper bound as usb_mission's observation freshness. This is only a
# preflight clock screen: transport/processing still consume that age budget.
CLOCK_OFFSET_LIMIT_S = .5
CLOCK_STEP_TOLERANCE_S = .02
SUPPORTED_MULTICOPTERS = frozenset((
    'MAV_TYPE_QUADROTOR', 'MAV_TYPE_HEXAROTOR', 'MAV_TYPE_OCTOROTOR',
    'MAV_TYPE_TRICOPTER', 'MAV_TYPE_DODECAROTOR', 'MAV_TYPE_DECAROTOR',
))


def airframe_issue(status):
    """Report compatibility with field_fc_link separately from RF reception."""
    kind, firmware = status.get('mavtype'), status.get('firmware')
    if not all(isinstance(value, str) and value for value in (kind, firmware)):
        return '기체 형식 미확인'
    if firmware != 'MAV_AUTOPILOT_PX4':
        return 'FC 펌웨어 미지원'
    if kind in SUPPORTED_MULTICOPTERS:
        return ''
    if kind.startswith('MAV_TYPE_VTOL_'):
        # Different dialect revisions use both VTOL_ and VTOL_TAILSITTER_.
        rotors = {'DUOROTOR': '2로터 ', 'QUADROTOR': '4로터 '}.get(kind.rsplit('_', 1)[-1], '')
        return rotors + 'VTOL · 실행기 미지원'
    return '실행기 기체 형식 미지원'


def emit(check, state, detail, **metrics):
    print(json.dumps(dict(check=check, state=state, detail=detail, metrics=metrics),
                     ensure_ascii=False, allow_nan=False), flush=True)


def stop_process(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=.5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=1)


def command(argv, *, timeout=3, input=None):
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True, env={**os.environ, 'LC_ALL': 'C'})
    try:
        stdout, stderr = proc.communicate(input, timeout=timeout)
        return proc.returncode, stdout, stderr
    finally:
        stop_process(proc)


def video_age_issue(status, elapsed=0.):
    """Age the original status values, including time spent waiting in the UI."""
    source = status.get('source_age_sec')
    result = status.get('result_age_sec')
    if 'source_age_sec' in status and not (
            type(source) in (int, float) and 0 <= source <= .5 and 0 <= elapsed <= .5 - source):
        return '영상 원본 수신 지연 또는 시각 무효'
    if not (type(result) in (int, float) and 0 <= result <= 1. and 0 <= elapsed <= 1. - result):
        return '영상 원본 수신 · 처리 결과 대기' if source is not None else '영상 처리 결과 갱신 필요'
    return ''


class VideoWindow:
    """Require current stream frames to advance throughout one observation window."""
    def __init__(self):
        self.session = None
        self.seq = None
        self.start = None
        self.last = None
        self.samples = 0
        self.dimensions = (None, None)
        self.issue = ''

    def accept(self, status, now):
        session, seq = status.get('usb_session_id'), status.get('source_sequence')
        reader = status.get('capture_session', 0)
        valid = (status.get('video') == 'live' and status.get('capture') == 'streaming'
                 and isinstance(session, str) and bool(session)
                 and type(reader) is int and reader >= 0 and type(seq) is int and seq >= 0)
        if not valid:
            self.__init__()
            return
        issue = video_age_issue(status)
        if issue:
            self.__init__()
            self.issue = issue
            return
        self.issue = ''
        session = (session, reader)
        if (session != self.session or self.seq is None or seq <= self.seq
                or self.last is None or now - self.last > 1.):
            self.start, self.samples = now, 0
        self.session, self.seq, self.last = session, seq, now
        self.samples += 1
        self.dimensions = (status.get('width'), status.get('height'))

    def ready(self, now):
        return (self.start is not None and self.last is not None
                and self.last - self.start >= 2. and now - self.last <= .75
                and self.samples >= 3)


class ImageWindow(VideoWindow):
    """Ethernet input: validate the image payload and advancing source stamps."""
    def __init__(self):
        super().__init__()
        self.fresh_until = 0.

    def ready(self, now):
        return super().ready(now) and now <= self.fresh_until

    def accept_image(self, message, now, ros_now_ns):
        channels = {'bgr8': 3, 'rgb8': 3, 'bgra8': 4, 'rgba8': 4, 'mono8': 1,
                    'mono16': 2, '8UC1': 1, '8UC3': 3}.get(message.encoding)
        stamp = message.header.stamp
        source_ns = stamp.sec * 1000000000 + stamp.nanosec
        source_age = (ros_now_ns - source_ns) / 1e9
        if (channels is None or message.width <= 0 or message.height <= 0
                or message.step < message.width * channels
                or len(message.data) != message.step * message.height
                or stamp.sec < 0 or not 0 <= stamp.nanosec < 1000000000
                or source_ns <= 0 or not -.05 <= source_age <= .5):
            self.accept({}, now)
            return
        # Receipt cannot restart the preview's half-second source lifetime.
        self.fresh_until = now + (.5 - max(0., source_age))
        self.accept(dict(video='live', capture='streaming', usb_session_id='image',
                         source_sequence=source_ns, result_age_sec=max(0., source_age),
                         width=message.width, height=message.height), now)


def check_video(topic, image_topic=None, cancelled=None):
    import rclpy
    from std_msgs.msg import String
    context = rclpy.context.Context()
    rclpy.init(context=context)
    node = rclpy.create_node('station_preflight_' + str(os.getpid()), context=context,
                            enable_rosout=False, start_parameter_services=False)
    executor = rclpy.executors.SingleThreadedExecutor(context=context)
    executor.add_node(node)
    window = ImageWindow() if image_topic else VideoWindow()

    def receive(message):
        try:
            data = json.loads(message.data)
            if isinstance(data, dict):
                window.accept(data, time.monotonic())
        except (TypeError, ValueError):
            pass

    if image_topic:
        from sensor_msgs.msg import Image
        from rclpy.qos import qos_profile_sensor_data
        node.create_subscription(Image, image_topic,
                                 lambda msg: window.accept_image(msg, time.monotonic(),
                                                                 node.get_clock().now().nanoseconds),
                                 qos_profile_sensor_data)
    else:
        node.create_subscription(String, topic, receive, 1)
    try:
        deadline = time.monotonic() + 3.
        while time.monotonic() < deadline and not (cancelled and cancelled.is_set()):
            executor.spin_once(timeout_sec=.1)
        ok = window.ready(time.monotonic())
        metrics = dict(width=window.dimensions[0], height=window.dimensions[1],
                       advancing_samples=window.samples)
        if ok and not image_topic:
            metrics.update(usb_session_id=window.session[0], capture_session=window.session[1])
        return ('pass' if ok else 'fail', '연속 영상 수신' if ok else window.issue or '영상 프레임 갱신 확인 필요',
                metrics)
    finally:
        executor.shutdown()
        node.destroy_node()
        context.shutdown()


def check_wifi():
    """Keep the existing check key; Pi SSH can use Wi-Fi or wired LAN."""
    rc, text, _ = command(['nmcli', '-t', '--escape', 'no', '-f', 'DEVICE,TYPE,STATE',
                           'device', 'status'])
    if rc:
        return 'fail', '네트워크 상태 조회 실패', {}
    devices = [row.split(':')[0] for row in text.splitlines()
               if row.endswith((':wifi:connected', ':ethernet:connected'))]
    for device in devices:
        rc, addresses, _ = command(['nmcli', '-g', 'IP4.ADDRESS,IP6.ADDRESS', 'device', 'show', device])
        usable = []
        for value in addresses.splitlines():
            try:
                address = ipaddress.ip_interface(value.replace('\\:', ':')).ip
                if not address.is_loopback and not address.is_link_local and not address.is_unspecified:
                    usable.append(str(address))
            except ValueError:
                pass
        if rc == 0 and usable:
            return 'pass', '네트워크 연결됨', dict(interface=device, addresses=usable)
    return 'fail', 'Wi-Fi/LAN 연결 또는 IP 확인 필요', {}


def validate_inputs(host, device, baud):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.@-]{0,252}', host):
        raise ValueError('SSH 호스트 형식 오류')
    if not re.fullmatch(r'/dev/(?:serial/by-id/[A-Za-z0-9_.:+-]+|ttyUSB[0-9]+)', device):
        raise ValueError('텔레메트리 장치 경로 오류')
    if baud not in (9600, 19200, 38400, 57600, 115200, 230400):
        raise ValueError('지원하지 않는 baud')


def port_readiness(device):
    """Identity and owner checks only; never open a camera/gimbal serial port."""
    from serial.tools import list_ports
    resolved = os.path.realpath(device)
    if not os.path.exists(device):
        return 'fail', '텔레메트리 USB 없음', {}
    ports = list(list_ports.comports())
    matches = [p for p in ports if os.path.realpath(p.device) == resolved]
    if len(matches) != 1 or (matches[0].vid, matches[0].pid) != (0x1a86, 0x7523):
        return 'fail', '지정된 CH340 장치 확인 실패', {}
    # The existing by-id has no unique serial. Refuse ambiguity instead of
    # choosing between two matching radios by enumeration order.
    if sum((p.vid, p.pid) == (0x1a86, 0x7523) for p in ports) != 1:
        return 'fail', 'CH340 여러 대: 대상 구분 필요', {}
    rc, owners, error = command(['fuser', resolved], timeout=2)
    if rc == 0 and owners.strip():
        return 'skip', '텔레메트리 포트 사용 중', dict(device=resolved)
    if rc != 1 or error.strip():
        return 'fail', '포트 점유 확인 실패', dict(device=resolved)
    return 'pass', '텔레메트리 USB 준비', dict(device=resolved)


def open_radio(device, baud):
    import serial
    port = serial.Serial(port=None, baudrate=baud, timeout=.05, write_timeout=.3,
                         exclusive=True, xonxoff=False, rtscts=False, dsrdtr=False)
    port.dtr = False
    port.rts = False
    port.port = device
    try:
        port.open()
        return port
    except BaseException:
        port.close()
        raise


def ping_matches(message, nonce, sequence, *, remote=False):
    source, target = (LOCAL_ID, REMOTE_ID) if remote else (REMOTE_ID, LOCAL_ID)
    return (message.get_type() == 'PING' and message.get_srcSystem() == source
            and message.get_srcComponent() == COMPONENT
            and message.target_system == target and message.target_component == COMPONENT
            and message.time_usec == nonce and message.seq == sequence)


def codec(port, system):
    from pymavlink.dialects.v10 import common
    parser = common.MAVLink(port, srcSystem=system, srcComponent=COMPONENT)
    parser.robust_parsing = True
    return parser


def remote_info(device):
    receive_wall, receive_monotonic = time.time(), time.monotonic()
    try:
        # The detached executor uses this same SSH `python3`, without ROS.
        import numpy  # noqa: F401
        import serial  # noqa: F401
        import pymavlink.mavutil  # noqa: F401
        import pymavlink.dialects.v20.common  # noqa: F401
        import pymavlink.dialects.v10.common  # noqa: F401
        state, detail, metrics = port_readiness(device)
    except (ImportError, OSError, subprocess.TimeoutExpired) as error:
        state, detail, metrics = ('fail', 'Pi 실행·통신 환경 확인 필요 · '
                                  + type(error).__name__ + ': ' + str(error)[:256], {})
    try:
        rc, ntp, _ = command(['timedatectl', 'show', '-p', 'NTPSynchronized', '--value'], timeout=1)
        synced = ntp.strip() == 'yes' if rc == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        synced = None
    send_wall, send_monotonic = time.time(), time.monotonic()
    return dict(hostname=socket.gethostname(), serial_state=state, serial_detail=detail,
                serial_metrics=metrics, ntp_synchronized=synced,
                clock=dict(receive_wall=receive_wall, send_wall=send_wall,
                           elapsed_monotonic=send_monotonic-receive_monotonic))


def remote_responder(device, baud, nonce):
    # Also bounds a responder after laptop/UI/SSH death; no daemon is spawned.
    signal.alarm(15)
    state, detail, _ = port_readiness(device)
    if state != 'pass':
        print(json.dumps(dict(state=state, detail=detail)), flush=True)
        return
    with open_radio(device, baud) as port:
        parser = codec(port, REMOTE_ID)
        print(json.dumps(dict(state='ready')), flush=True)
        seen = set()
        deadline = time.monotonic() + 12.
        while time.monotonic() < deadline and len(seen) < PROBES:
            for message in parser.parse_buffer(port.read(512)) or ():
                seq = getattr(message, 'seq', -1)
                if seq in range(PROBES) and ping_matches(message, nonce, seq, remote=True) and seq not in seen:
                    parser.ping_send(nonce, seq, LOCAL_ID, COMPONENT)
                    seen.add(seq)


def fc_port_readiness(device=None):
    """Only inspect the observed FC USB identity; explicit paths never fall back."""
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    matches = ([p for p in ports if (p.vid, p.pid) == (0x1b8c, 0x0036)] if device is None else
               [p for p in ports if os.path.realpath(p.device) == os.path.realpath(device)])
    if len(matches) != 1:
        return 'fail', 'FC USB 없음 또는 여러 대 · 실행 설정 확인 필요', {}
    if (matches[0].vid, matches[0].pid) != (0x1b8c, 0x0036):
        return 'fail', '확인되지 않은 FC USB · 라디오·짐벌 포트는 열지 않음', {}
    device = device or matches[0].device
    if not os.path.exists(device):
        return 'fail', 'FC 직렬 장치 없음', {}
    metrics = dict(device=device, usb_vid=matches[0].vid, usb_pid=matches[0].pid)
    rc, owners, error = command(['fuser', os.path.realpath(device)], timeout=1)
    if rc == 0 and owners.strip():
        return 'skip', 'FC 포트 사용 중 · 기존 수신 프로그램 확인 필요', metrics
    if rc != 1 or error.strip():
        return 'fail', 'FC 포트 점유 확인 실패', metrics
    return 'pass', 'FC 직렬 장치 확인', metrics


def open_fc_readonly(device, baud):
    import serial
    port = serial.Serial(port=None, baudrate=baud, timeout=.05, write_timeout=0,
                         exclusive=True, xonxoff=False, rtscts=False, dsrdtr=False)
    port.dtr = port.rts = False
    port.port = device
    try:
        port.open()
        return port
    except BaseException:
        port.close()
        raise


def probe_fc(port, system_id, component_id):
    """Three seconds of unsolicited RX only. No stream request or command writer."""
    from pymavlink.dialects.v20 import common as M
    parser = M.MAVLink(None)
    parser.robust_parsing = True
    last, counts, received = {}, {}, {}
    rx_bytes, previous_odom, odom_advances = 0, None, 0
    reset_changed, boot_reversed = False, False
    started = time.monotonic()
    while time.monotonic() - started < 3.:
        payload = port.read(4096)
        rx_bytes += len(payload)
        now = time.monotonic()
        for message in parser.parse_buffer(payload) or ():
            if (message.get_srcSystem(), message.get_srcComponent()) != (system_id, component_id):
                continue
            kind = message.get_type()
            counts[kind] = counts.get(kind, 0) + 1
            if kind == 'ODOMETRY':
                current = (message.time_usec, message.reset_counter)
                if previous_odom is not None:
                    reset_changed |= current[1] != previous_odom[1]
                    boot_reversed |= current[0] < previous_odom[0]
                    if current[0] == previous_odom[0]:
                        continue  # Replayed source time cannot refresh position readiness.
                previous_odom = current
                odom_advances += 1
            last[kind], received[kind] = message, now
    now = time.monotonic()
    fresh = lambda kind, age: kind in last and now-received[kind] <= age
    name = lambda group, value: (M.enums[group][value].name if value in M.enums[group] else str(value))
    heartbeat, odom, estimator = (last.get(kind) for kind in ('HEARTBEAT', 'ODOMETRY', 'ESTIMATOR_STATUS'))
    metrics = dict(connected=heartbeat is not None, fc_ready=False, flight_ready=False,
                   system_id=system_id, component_id=component_id, rx_bytes=rx_bytes, tx_bytes=0,
                   message_counts=counts, firmware=None, mavtype=None, armed=None,
                   reset_changed=reset_changed, boot_reversed=boot_reversed)
    reasons = []
    if not fresh('HEARTBEAT', 2.):
        reasons.append('heartbeat')
    if heartbeat is not None:
        metrics.update(firmware=name('MAV_AUTOPILOT', heartbeat.autopilot),
                       mavtype=name('MAV_TYPE', heartbeat.type),
                       armed=bool(heartbeat.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED),
                       system_status=name('MAV_STATE', heartbeat.system_status))
        if airframe_issue(metrics):
            reasons.append('multicopter')
        if metrics['armed']:
            reasons.append('armed')
        if heartbeat.system_status != M.MAV_STATE_STANDBY:
            reasons.append('state')
    extended = last.get('EXTENDED_SYS_STATE')
    if not fresh('EXTENDED_SYS_STATE', 2.) or extended.landed_state != M.MAV_LANDED_STATE_ON_GROUND:
        reasons.append('landed')
    odom_valid = False
    if odom is not None:
        metrics['odometry'] = dict(frame_id=odom.frame_id, child_frame_id=odom.child_frame_id,
            estimator_type=odom.estimator_type, quality=odom.quality, reset_counter=odom.reset_counter)
        values = [odom.x, odom.y, odom.z, odom.vx, odom.vy, odom.vz, *odom.q]
        odom_valid = (fresh('ODOMETRY', .3) and odom_advances >= 2
            and (odom.frame_id, odom.child_frame_id) == (M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED)
            and odom.estimator_type == M.MAV_ESTIMATOR_TYPE_AUTOPILOT
            and 0 <= odom.quality <= 100 and 0 < odom.time_usec < 10**15
            and all(math.isfinite(value) for value in values)
            and abs(sum(value*value for value in odom.q)-1.) <= .01)
    if not odom_valid:
        reasons.append('odometry')
    if reset_changed or boot_reversed:
        reasons.append('reset')
    flags = estimator.flags if estimator is not None else 0
    metrics['estimator_flags'] = flags if estimator is not None else None
    if (not fresh('ESTIMATOR_STATUS', 2.) or not flags & M.ESTIMATOR_VELOCITY_HORIZ
            or not flags & (M.ESTIMATOR_POS_HORIZ_REL | M.ESTIMATOR_POS_HORIZ_ABS)
            or flags & M.ESTIMATOR_CONST_POS_MODE):
        reasons.append('horizontal')
    version = last.get('AUTOPILOT_VERSION')
    if version is not None:
        metrics['flight_sw_version'] = version.flight_sw_version
    metrics.update(reasons=reasons, fc_ready=not reasons)
    labels = dict(heartbeat='heartbeat 미수신 또는 오래됨', multicopter='현재 PX4 멀티콥터 코드에서 이 기체 형식 미지원 · VTOL 기체 설정 대조 필요',
                  armed='기체 armed 상태', state='FC STANDBY 아님', landed='지상 상태 미확인',
                  odometry='유효한 연속 LOCAL_NED ODOMETRY 없음', reset='관측 중 위치 추정 리셋',
                  horizontal='수평 위치·속도 추정 유효하지 않음')
    detail = ('FC 연결됨 · ' if heartbeat is not None else 'FC 연결 미확인 · ')
    detail += ' / '.join(labels[reason] for reason in reasons) if reasons else '관측 조건 확인 · 비행 승인 아님'
    return ('fail' if reasons else 'pass'), detail, metrics


def remote_fc(device, baud, system_id, component_id):
    state, detail, metrics = fc_port_readiness(device)
    metrics.update(connected=False, fc_ready=False, flight_ready=False, tx_bytes=0)
    if state != 'pass':
        return state, detail, metrics
    with open_fc_readonly(metrics['device'], baud) as port:
        state, detail, observed = probe_fc(port, system_id, component_id)
    metrics.update(observed)
    return state, detail, metrics


def check_fc(args):
    argv = ssh_args(args.pi_host, args.telemetry_device, args.telemetry_baud, '--remote-fc')
    fc = getattr(args, 'fc', None)
    if fc is not None:
        argv[-1] += ' ' + shlex.join(['--fc-settings', json.dumps(fc, separators=(',', ':'))])
    rc, stdout, _ = command(argv, timeout=7, input=Path(__file__).read_text())
    if rc:
        return 'fail', 'Pi FC 점검 실행 실패', {}
    try:
        result = json.loads(stdout)
        if (not isinstance(result, list) or len(result) != 3 or result[0] not in ('pass', 'fail', 'skip')
                or not isinstance(result[1], str) or not isinstance(result[2], dict)
                or result[2].get('flight_ready') is not False or result[2].get('tx_bytes') != 0
                or (result[0] == 'pass' and (result[2].get('connected') is not True
                                           or result[2].get('fc_ready') is not True))):
            raise ValueError('invalid_fc_response')
    except (ValueError, TypeError):
        return 'fail', 'Pi FC 점검 응답 오류', {}
    return tuple(result)


def ssh_args(host, device, baud, mode, nonce=0):
    validate_inputs(host, device, baud)
    remote = shlex.join(['python3', '-', mode, '--telemetry-device', device,
                         '--telemetry-baud', str(baud), '--nonce', str(nonce)])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectionAttempts=1', '-o', 'ConnectTimeout=4',
            '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=1', host, remote]


def check_ssh(args):
    send_wall, send_monotonic = time.time(), time.monotonic()
    rc, stdout, _ = command(ssh_args(args.pi_host, args.telemetry_device, args.telemetry_baud,
                                   '--remote-info'), timeout=7, input=Path(__file__).read_text())
    receive_wall, receive_monotonic = time.time(), time.monotonic()
    if rc:
        return 'fail', 'Pi SSH 접속 실패', {}
    try:
        info = json.loads(stdout)
        if not isinstance(info, dict) or not isinstance(info.get('hostname'), str):
            raise ValueError()
    except ValueError:
        return 'fail', 'Pi 점검 응답 오류', {}
    info['clock_exchange'] = dict(send_wall=send_wall, receive_wall=receive_wall,
                                 elapsed_monotonic=receive_monotonic-send_monotonic)
    return 'pass', 'Pi SSH 연결됨', info


def check_clock(remote):
    """Bound Pi-minus-laptop offset without assuming symmetric SSH latency.

    The remote receive/send stamps exclude the Pi's port/NTP inspection time.
    A wide interval is unknown, not proof of clock skew or synchronization.
    Neither a passing sample nor NTP status authorizes aircraft commands.
    """
    local, pi = remote.get('clock_exchange'), remote.get('clock')
    ntp = remote.get('ntp_synchronized')
    metrics = dict(pi_ntp_synchronized=ntp if type(ntp) is bool else None,
                   offset_limit_ms=CLOCK_OFFSET_LIMIT_S*1000.)
    for sample, title in ((local, '노트북'), (pi, 'Pi')):
        if not isinstance(sample, dict):
            return 'skip', title + ' 시간 측정값 없음 · 재점검 필요', metrics
        values = [sample.get(key) for key in ('receive_wall', 'send_wall', 'elapsed_monotonic')]
        try:
            finite = all(type(value) in (int, float) and math.isfinite(value)
                         and math.isfinite(value*1000.) for value in values)
        except OverflowError:
            finite = False  # A valid JSON integer can exceed Python float range.
        if not finite or min(values[:2]) <= 0 or values[2] < 0:
            return 'fail', title + ' 시간 측정값 오류', metrics
        elapsed_wall = ((sample['receive_wall']-sample['send_wall']) if sample is local
                        else (sample['send_wall']-sample['receive_wall']))
        if elapsed_wall < 0 or abs(elapsed_wall-sample['elapsed_monotonic']) > CLOCK_STEP_TOLERANCE_S:
            return 'fail', title + ' 시계 변경 감지 · 안정화 후 재점검', metrics
    lower = pi['send_wall']-local['receive_wall']
    upper = pi['receive_wall']-local['send_wall']
    if lower > upper:
        return 'fail', '시간 왕복 측정 순서 오류 · 재점검 필요', metrics
    metrics.update(offset_min_ms=round(lower*1000., 3), offset_max_ms=round(upper*1000., 3),
                   exchange_ms=round(local['elapsed_monotonic']*1000., 3),
                   uncertainty_ms=round((upper-lower)*1000., 3))
    interval = f'Pi−노트북 {lower*1000.:+.0f}~{upper*1000.:+.0f} ms'
    if max(abs(lower), abs(upper))+CLOCK_STEP_TOLERANCE_S <= CLOCK_OFFSET_LIMIT_S:
        return 'pass', interval + ' · ±0.5초 범위 확인 (동기화 수행 아님)', metrics
    if lower > CLOCK_OFFSET_LIMIT_S or upper < -CLOCK_OFFSET_LIMIT_S:
        return 'fail', interval + ' · 시간차 초과 · 두 장치 시간 동기화 필요', metrics
    return 'skip', interval + ' · SSH 지연으로 판정 미확인 · 재점검 필요', metrics


def read_remote_ready(proc, timeout=5.):
    deadline = time.monotonic() + timeout
    data = b''
    while time.monotonic() < deadline:
        readable, _, _ = select.select([proc.stdout], [], [], min(.1, max(0., deadline-time.monotonic())))
        if readable:
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError('Pi 응답기 시작 실패')
            data += chunk
            if len(data) > 4096:
                raise ValueError('Pi 응답 형식 오류')
            if b'\n' not in data:
                continue
            reply = json.loads(data.split(b'\n', 1)[0])
            if reply.get('state') != 'ready':
                raise RuntimeError(reply.get('detail', 'Pi 포트 사용 불가'))
            return
        if proc.poll() is not None:
            break
    raise TimeoutError('Pi 응답기 시작 시간 초과')


def probe_radio(port, nonce, *, observe=None):
    parser = codec(port, LOCAL_ID)
    delays = []
    for seq in range(PROBES):
        start = time.monotonic()
        parser.ping_send(nonce, seq, REMOTE_ID, COMPONENT)
        matched = False
        while time.monotonic() - start < 1.2 and not matched:
            payload = port.read(512)
            received = time.monotonic()
            if observe is not None:
                observe(payload, received)
            for message in parser.parse_buffer(payload) or ():
                if ping_matches(message, nonce, seq):
                    delays.append((received - start) * 1000.)
                    matched = True
                    break
    return dict(sent=PROBES, received=len(delays), loss_percent=100.*(PROBES-len(delays))/PROBES,
                rtt_median_ms=round(statistics.median(delays), 2) if delays else None,
                rtt_max_ms=round(max(delays), 2) if delays else None)


def check_telemetry(args, remote, remote_args=None):
    state, detail, metrics = port_readiness(args.telemetry_device)
    if state != 'pass':
        return state, detail, metrics
    if remote.get('serial_state') != 'pass':
        return remote.get('serial_state', 'fail'), 'Pi: ' + remote.get('serial_detail', 'USB 확인 필요'), {}
    nonce = secrets.randbits(63) or 1
    remote_args = args if remote_args is None else remote_args
    with open_radio(args.telemetry_device, args.telemetry_baud) as port:
        proc = subprocess.Popen(ssh_args(remote_args.pi_host, remote_args.telemetry_device,
                                        remote_args.telemetry_baud,
                                        '--remote-respond', nonce), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, start_new_session=True)
        try:
            proc.stdin.write(Path(__file__).read_text())
            proc.stdin.close()
            read_remote_ready(proc)
            metrics = probe_radio(port, nonce)
            ok = metrics['received'] == PROBES
            return 'pass' if ok else 'fail', ('RF 왕복 5/5' if ok else
                   'RF 왕복 {}/5'.format(metrics['received'])), metrics
        finally:
            stop_process(proc)
            proc.stdout.close()


def check_relay(args, settings):
    """One local RF owner receives both RTT probes and raw FC status."""
    from .station_live_status import TelemetryReceiver
    state, detail, metrics = port_readiness(args.telemetry_device)
    if state != 'pass':
        return (state, detail, metrics), ('skip', 'RF 포트 연결 후 확인', {})
    nonce = secrets.randbits(63) or 1
    receiver = TelemetryReceiver(settings, nonce, sequences=range(PROBES))

    def sample(now):
        status = receiver.snapshot(now, settings['device'])
        return dict(connected=status['connected'], fc_ready=False, flight_ready=False,
                    tx_bytes=0, fc_status=status, sample_monotonic=now)

    def observe(payload, now):
        nonlocal next_report
        receiver.feed(payload, now)
        if now >= next_report:
            emit('fc', 'running', 'RF 점검 중 · FC 수신 상태', **sample(now))
            next_report = now + .5

    with open_radio(args.telemetry_device, args.telemetry_baud) as port:
        port.reset_input_buffer()
        started = time.monotonic()
        next_report = started + .5
        metrics = probe_radio(port, nonce, observe=observe)
        while time.monotonic()-started < 3.:
            observe(port.read(4096), time.monotonic())
    final = sample(time.monotonic())
    status = final['fc_status']
    ok = metrics['received'] == PROBES
    radio_result = ('pass' if ok else 'fail',
        f'RF 왕복 {metrics["received"]}/{PROBES}', metrics)
    fc_result = ('pass' if status['connected'] else 'fail',
        'FC heartbeat 수신 · ' + (airframe_issue(status) or '비행 준비 미검증')
        if status['connected'] else 'RF에서 FC heartbeat 미수신', final)
    return radio_result, fc_result


def run(args):
    """Local camera and persistent RF relay checks; no SSH/Wi-Fi dependency."""
    config_sha256 = None
    settings = dict(device=None, baud=115200, system_id=1, component_id=1)
    config_path = getattr(args, 'execution_config', None)
    if config_path is not None:
        try:
            from .station_execution import load_config
            from .station_prepare import digest
            config = load_config(config_path)
            config_sha256 = digest(config)
            settings = {key: config['fc'][key] for key in settings}
        except (OSError, ValueError, TypeError, KeyError, OverflowError, ImportError) as error:
            emit('telemetry', 'fail', '실행 설정 확인 필요 · '+type(error).__name__)
            print(json.dumps(dict(event='complete', connection_ready=False, flight_ready=False,
                config_sha256=None)), flush=True)
            return 1
    states = {}
    emit('video', 'running', '점검 중')
    for check, detail in (('wifi', 'RF 통신 사용 · Wi-Fi 불필요'),
                          ('ssh', '사용 안 함 · Pi 상시 중계'),
                          ('clock', 'RF 수신시각 사용 · 기기간 시계 동기화 미검증')):
        emit(check, 'skip', detail, required=False)
    emit('telemetry', 'running', 'Pi 상시 RF 중계 확인 중')
    emit('fc', 'running', '같은 RF 포트에서 FC 상태 수신 중')
    # The main thread stays the sole serial owner and JSONL writer. The camera
    # uses its own ROS context and can release it promptly on a UI cancellation.
    cancelled = threading.Event()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='video_check') as worker:
        video = worker.submit(check_video, args.status_topic, getattr(args, 'image_topic', None), cancelled)
        try:
            try:
                radio_result, fc_result = check_relay(args, settings)
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                radio_result = 'fail', 'RF 점검 실패 · '+type(error).__name__, {}
                fc_result = 'skip', 'RF 연결 후 FC 확인', {}
            for check, result in (('telemetry', radio_result), ('fc', fc_result)):
                state, detail, metrics = result
                states[check] = state
                emit(check, state, detail, **metrics)
            try:
                state, detail, metrics = video.result()
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                state, detail, metrics = 'fail', '영상 점검 실패 · '+type(error).__name__, {}
            states['video'] = state
            emit('video', state, detail, **metrics)
        finally:
            cancelled.set()
    ready = all(value == 'pass' for value in states.values())
    print(json.dumps(dict(event='complete', connection_ready=ready, flight_ready=False,
        config_sha256=config_sha256)), flush=True)
    return 0 if ready else 1


def run_ssh(args):
    """Legacy explicit API retained for old diagnostics, never the UI/default."""
    remote_args = argparse.Namespace(**vars(args))
    config_sha256 = None
    config_path = getattr(args, 'execution_config', None)
    if config_path is not None:
        try:
            # Only the local checker needs the package. The source sent over
            # SSH remains standalone and receives these resolved serial values.
            from .station_execution import load_config
            from .station_prepare import digest
            config = load_config(config_path)
            radio = config['radio']
            validate_inputs(args.pi_host, radio['device'], radio['baud'])
            remote_args.telemetry_device, remote_args.telemetry_baud = radio['device'], radio['baud']
            config_sha256 = digest(config)
            remote_args.fc = {key: config['fc'][key] for key in ('device', 'baud', 'system_id', 'component_id')}
        except (OSError, ValueError, TypeError, KeyError, OverflowError, ImportError) as exc:
            emit('telemetry', 'fail', '실행 설정 확인 필요 · ' + type(exc).__name__)
            print(json.dumps(dict(event='complete', connection_ready=False, flight_ready=False,
                                  config_sha256=None)), flush=True)
            return 1
    states, remote = {}, {}
    for check in ('video', 'wifi', 'ssh', 'clock', 'fc', 'telemetry'):
        emit(check, 'running', '점검 중')
        try:
            if check == 'video':
                result = check_video(args.status_topic, getattr(args, 'image_topic', None))
            elif check == 'wifi':
                result = check_wifi()
            elif check == 'ssh':
                result = check_ssh(remote_args)
                remote = result[2]
            elif states.get('ssh') != 'pass':
                result = ('skip', 'Pi SSH 연결 후 재점검', {})
            elif check == 'clock':
                result = check_clock(remote)
            elif check == 'fc':
                result = check_fc(remote_args)
            else:
                result = check_telemetry(args, remote, remote_args)
        except (OSError, RuntimeError, ValueError, ImportError, subprocess.TimeoutExpired) as exc:
            result = ('fail', '점검 시간 초과' if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
                      else '점검 실패: ' + type(exc).__name__, {})
        state, detail, metrics = result
        states[check] = state
        emit(check, state, detail, **metrics)
    ready = all(value == 'pass' for value in states.values())
    print(json.dumps(dict(event='complete', connection_ready=ready, flight_ready=False,
                          config_sha256=config_sha256)), flush=True)
    return 0 if ready else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pi-host', default='balloon-pi')
    parser.add_argument('--telemetry-device', default=DEFAULT_DEVICE)
    parser.add_argument('--telemetry-baud', type=int, default=57600)
    parser.add_argument('--execution-config', help='Pi RF port from the validated execution configuration')
    parser.add_argument('--status-topic', default='/balloon/usb_status')
    parser.add_argument('--image-topic', help='Ethernet sensor_msgs/Image topic (instead of USB status)')
    parser.add_argument('--remote-info', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--remote-respond', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--remote-fc', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--fc-settings', help=argparse.SUPPRESS)
    parser.add_argument('--nonce', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.execution_config is not None and (args.remote_info or args.remote_respond or args.remote_fc):
        parser.error('--execution-config is only available for local checks')
    validate_inputs(args.pi_host, args.telemetry_device, args.telemetry_baud)
    if args.fc_settings is not None and not args.remote_fc:
        parser.error('--fc-settings is only available for remote FC checks')

    def cancel(signum, frame):
        raise KeyboardInterrupt()

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, cancel)
    try:
        if args.remote_fc:
            signal.alarm(6)
            settings = (json.loads(args.fc_settings) if args.fc_settings else
                        dict(device=None, baud=115200, system_id=1, component_id=1))
            if (not isinstance(settings, dict) or set(settings) != {'device', 'baud', 'system_id', 'component_id'}
                    or type(settings['baud']) is not int or not 1200 <= settings['baud'] <= 4000000
                    or any(type(settings[key]) is not int or not 1 <= settings[key] <= 255
                           for key in ('system_id', 'component_id'))
                    or (settings['device'] is not None and (not isinstance(settings['device'], str)
                        or not settings['device'].startswith('/dev/') or '\x00' in settings['device']
                        or any(part in ('.', '..') for part in settings['device'].split('/'))))):
                raise ValueError('invalid_fc_settings')
            print(json.dumps(remote_fc(**settings), allow_nan=False), flush=True)
            return 0
        if args.remote_info:
            signal.alarm(6)
            print(json.dumps(remote_info(args.telemetry_device)), flush=True)
            return 0
        if args.remote_respond:
            if not 0 < args.nonce < 2**63:
                raise ValueError('invalid nonce')
            remote_responder(args.telemetry_device, args.telemetry_baud, args.nonce)
            return 0
        # Runtime logs, if the installed RCL backend creates any, are temporary.
        signal.alarm(40)
        with tempfile.TemporaryDirectory(prefix='balloon-preflight-') as temporary:
            os.environ['ROS_LOG_DIR'] = temporary
            os.environ['RCUTILS_LOGGING_USE_STDOUT'] = '0'
            return run(args)
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
