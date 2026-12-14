"""Opt-in Qt process owner for the independently supervised Pi executor."""
import math
import sys
import time

from PyQt5 import QtCore

from .hardware_ui import ConnectionCheck
from .station_execution import load_config
from .station_prepare import MAX_INPUT, compact, digest, normalize


_BOOT_UNKNOWN_DETAIL = 'FC 부팅 연속성 미확인 · 종료 보류'


def _hex(value, length):
    return (isinstance(value, str) and len(value) == length
            and all(char in '0123456789abcdef' for char in value))


class ExecutionCheck(ConnectionCheck):
    """No START from receipt, timeout, process exit, or remembered UI state."""
    stop_timeout_ms = 12000  # Ground runner watches STOP for 8 s plus bounded RF exchanges.
    status_timeout_s = 2.

    def __init__(self, config_path, parent=None, command=None):
        super().__init__(parent, command or [sys.executable, '-m', 'balloon_locator.station_ground',
                                            '--config', config_path, '--execute'])
        self.config_path = config_path
        self.config_hash = self.expected_hash = self.profile_revision = None
        self.nonce = self.status = self.received_at = self.staged_at = None
        self.event_seq = -1
        self.start_sent = self.stop_requested = self.exit_confirmed = False
        self.rtl_requested = False
        self.detail = '실행 설정 지정됨 · Pi·FC 검증 대기'
        self._payload = b''
        self.watch = QtCore.QTimer(self)
        self.watch.setInterval(250)
        self.watch.timeout.connect(self.check_status)
        self.process.started.connect(self._send_request)

    def config_matches(self):
        try:
            return digest(load_config(self.config_path)) == self.config_hash
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return False

    def start(self, request):
        if self.running:
            return False
        self.nonce = self.status = self.received_at = self.staged_at = None
        self.event_seq = -1
        self.start_sent = self.stop_requested = self.exit_confirmed = False
        self.rtl_requested = False
        try:
            config = load_config(self.config_path)
            envelope = normalize(request)
            if config['field_profile_revision'] != envelope['field_profile_revision']:
                raise ValueError('profile_revision_mismatch')
            self.config_hash, self.expected_hash = digest(config), digest(envelope)
            self.profile_revision = config['field_profile_revision']
            self._payload = (compact(envelope) + '\n').encode()
            if len(self._payload) > MAX_INPUT:
                raise ValueError('prepared_input_too_large')
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            self._finish_results('실행 설정·경로 확인 필요 · ' + str(exc))
            return False
        self.detail = 'Pi 실행기 연결 중 · 출발 대기'
        started = super().start()
        self.watch.start()
        return started

    def _send_request(self):
        if not self.stop_requested and self.process.write(self._payload) != len(self._payload):
            self.stop('실행 경로 전달 실패')

    def _identity(self, packet):
        return (packet.get('config_sha256') == self.config_hash
                and packet.get('plan_sha256') == self.expected_hash
                and packet.get('field_profile_revision') == self.profile_revision)

    def _handle_packet(self, packet):
        event = packet.get('event')
        if event in ('staged', 'execution_status', 'finished'):
            sequence = packet.get('event_seq')
            if type(sequence) is not int or sequence <= self.event_seq:
                self.exit_confirmed = False
                self.stop('실행 상태 순서 불일치 · 정지 완료 미확인')
                return
            self.event_seq = sequence
        if event == 'staged':
            nonce = packet.get('nonce')
            if (self.nonce is not None or not _hex(nonce, 16) or int(nonce, 16) == 0
                    or not self._identity(packet)):
                self.stop('Pi 경로·설정·세션 응답 불일치')
                return
            self.nonce, self.staged_at = nonce, time.monotonic()
            self.deadline.stop()
            self.detail = 'Pi 경로 수신 · 실제 FC 위치·출발 조건 확인 중'
        elif event == 'execution_status':
            approval = packet.get('approval_sha256')
            point = packet.get('position_ned')
            valid_point = (isinstance(point, list) and len(point) == 3
                           and all(type(x) in (int, float) and math.isfinite(x) for x in point))
            valid = (self.nonce is not None and packet.get('nonce') == self.nonce
                and self._identity(packet)
                and isinstance(packet.get('phase'), str) and 0 < len(packet['phase']) <= 32
                and all(type(packet.get(key)) is bool for key in
                        ('can_start', 'can_exit', 'position_valid', 'stop_requested'))
                and (approval is None or _hex(approval, 64))
                and (valid_point if packet.get('position_valid') else point is None))
            if not valid:
                self.stop('FC 상태 응답 불일치 · 정지 요청')
                return
            self.status, self.received_at = dict(packet), time.monotonic()
            self.stop_requested = self.stop_requested or packet['stop_requested']
            self.exit_confirmed = packet['can_exit']
            phase = {'prepared': '출발 조건 확인', 'arming': '시동 확인', 'tracking': '경로 추종',
                     'braking': '감속', 'returning': '복귀', 'landing': '착륙 확인 중',
                     'stopping': '정지·착륙 확인 중',
                     'completed': '임무 종료 확인' if self.exit_confirmed else '완료 보고 · 종료 미확인',
                     'cancelled': '중단 확인' if self.exit_confirmed else '중단 보고 · 종료 미확인',
                     'failed': '실행 종료' if self.exit_confirmed else '실패 보고 · 종료 미확인',
                     }.get(packet['phase'], packet['phase'])
            self.detail = 'Pi 실행기 · ' + phase
            if packet['phase'].startswith('rtl_'):
                from .station_rtl_ui import rtl_detail
                if any(type(packet.get(key)) is not bool for key in ('rtl_ack_accepted', 'rtl_mode_observed')):
                    self.stop('RTL 응답 형식 오류 · 결과 미확인')
                    return
                self.rtl_requested = True
                self.detail = rtl_detail(packet['phase'][4:], accepted=packet['rtl_ack_accepted'],
                    observed=packet['rtl_mode_observed'], reason=packet.get('reason', ''), transport='RF')
            if packet.get('reason') == 'FC_boot_unknown' and not packet['can_exit']:
                self.detail += ' · ' + _BOOT_UNKNOWN_DETAIL
            if packet['position_valid']:
                self.detail += ' · FC NED ' + ', '.join(f'{x:.2f}' for x in point) + ' m'
            if packet['stop_requested'] and not packet['can_exit']:
                self.stop(self.detail)
        elif event == 'finished':
            if (self.nonce is not None and packet.get('nonce') == self.nonce
                    and self._identity(packet) and type(packet.get('can_exit')) is bool):
                last_reason = (self.status or {}).get('reason')
                self.exit_confirmed = packet['can_exit']
                self.status = None
                self.detail = (self.detail if self.rtl_requested else
                               'Pi 종료 조건 확인' if self.exit_confirmed else '정지 완료 미확인')
                self.detail += ' · ' + str(packet.get('reason', ''))[:128]
                if not self.exit_confirmed and last_reason == 'FC_boot_unknown':
                    self.detail += ' · ' + _BOOT_UNKNOWN_DETAIL
            else:
                self.exit_confirmed = False
                self.stop('실행 종료 응답 불일치 · 정지 완료 미확인')
                return
        elif event == 'error':
            self.stop('실행기 오류 · ' + str(packet.get('reason', packet.get('detail', '')))[:128])
            return
        self.changed.emit()

    def ready(self, now=None):
        now = time.monotonic() if now is None else now
        packet = self.status or {}
        return (self.running and not self.start_sent and not self.stop_requested and not self.rtl_requested
                and self.received_at is not None and 0 <= now - self.received_at <= self.status_timeout_s
                and packet.get('phase') == 'prepared' and packet.get('can_start') is True
                and packet.get('position_valid') is True and packet.get('can_exit') is False
                and _hex(packet.get('approval_sha256'), 64))

    def request_start(self):
        if not self.ready() or not self.config_matches():
            return False
        payload = (compact(dict(action='start', nonce=self.nonce,
                               approval_sha256=self.status['approval_sha256'])) + '\n').encode()
        if self.process.write(payload) != len(payload):
            self.stop('출발 요청 전달 실패 · 정지 요청')
            return False
        self.start_sent = True
        self.detail = '출발 요청 전달 · FC 응답 대기'
        self.changed.emit()
        return True

    def check_status(self):
        if not self.running or self.stop_requested or self.rtl_requested:
            return
        stamp = self.received_at if self.received_at is not None else self.staged_at
        if stamp is not None and time.monotonic() - stamp > self.status_timeout_s:
            self.stop('FC 상태 응답 끊김 · 정지 완료 미확인')
        elif not self.config_matches():
            self.stop('실행 설정 변경 · 정지 요청')

    def stop(self, detail='사용자 중단 · 정지 확인 중'):
        if self._stopping or not self.running:
            return
        # Continue reading the status stream after STOP; an ACK is not landing.
        self.stop_requested = self._stopping = True
        self.detail = detail
        self.deadline.stop()
        if not self.rtl_requested:
            self.process.write(b'{"action":"cancel"}\n')
        self.process.closeWriteChannel()
        # Only this ground process is reaped. The detached Pi loop owns landing.
        self.kill_timer.start(self.stop_timeout_ms)
        self.changed.emit()

    def can_request_rtl(self):
        return self.running and self.nonce is not None and not self.rtl_requested and not self._stopping

    def request_rtl(self):
        if not self.can_request_rtl():
            return False
        payload = (compact(dict(action='rtl', nonce=self.nonce))+'\n').encode()
        # Latch before writing: a partial/uncertain write cannot trigger LAND.
        self.rtl_requested = True
        self.detail = 'RF · RTL 요청 · 기존 경로 명령 중지'
        if self.process.write(payload) != len(payload):
            self.detail = 'RF · RTL 전달 결과 미확인'
            self.changed.emit()
            return False
        self.changed.emit()
        return True

    def _finish_results(self, detail):
        self.completed_at = time.monotonic()
        self.status = None
        self.detail = detail
        self.changed.emit()

    def _error(self, error):
        super()._error(error)
        if error == QtCore.QProcess.FailedToStart:
            self.watch.stop()

    def _finished(self, exit_code, exit_status):
        self._read_stdout()
        self._read_stderr()
        self.deadline.stop()
        self.kill_timer.stop()
        self.watch.stop()
        self.completed_at = time.monotonic()
        self.status = None
        if not self.exit_confirmed and not self.rtl_requested:
            self.detail += ' · 정지 완료 미확인 (Pi 상태 재확인 필요)'
        elif self.rtl_requested:
            self.detail += ' · 복귀·착륙 완료 미확인'
        self.changed.emit()
        self.stopped.emit()
