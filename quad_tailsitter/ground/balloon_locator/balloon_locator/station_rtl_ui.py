"""Explicit-click, bounded RF native RTL owner; construction opens nothing."""
import secrets
import sys
import time

from .hardware_ui import ConnectionCheck
from .station_preflight import DEFAULT_DEVICE, validate_inputs


def rtl_detail(state, *, accepted=False, observed=False, reason='', transport='RF'):
    if observed:
        text = 'FC AUTO.RTL 확인 · 복귀·착륙 완료 미확인'
    elif accepted:
        text = 'FC RTL 수락 · AUTO.RTL 미확인'
    else:
        text = {'requested': 'RTL 전달 · FC 응답 대기', 'idle': 'FC 확인 중',
                'rejected': 'FC RTL 거절', 'failed': 'RTL 실패',
                'timeout': 'RTL 응답 시간 초과', 'send_failed': 'RTL 전송 결과 미확인',
                'link_lost': 'FC 연결 끊김'}.get(state, 'RTL 결과 미확인')
    return f'{transport} · {text}'+(' · '+str(reason)[:160] if reason else '')


class RtlCheck(ConnectionCheck):
    timeout_ms = 22000
    start_detail = 'RF · Pi 중계·FC 확인 후 RTL 요청'
    action_args = ()   # extra station_rtl arguments, added before the process starts

    def __init__(self, parent=None, command=None):
        super().__init__(parent, command)
        self._configured_command = command
        self.nonce = self.status = None
        self.detail = 'RTL 대기 · 텔레메트리 전송'

    def start(self, pi_host, device=None, baud=57600, execution_config=None):
        if self.running:
            return False
        try:
            validate_inputs('balloon-pi', device or DEFAULT_DEVICE, baud)
        except ValueError as error:
            self._finish_results('RTL 설정 오류 · '+str(error))
            return False
        self.nonce, self.status = f'{secrets.randbits(63) or 1:016x}', None
        self.command = (list(self._configured_command) if self._configured_command is not None else
            [sys.executable, '-m', 'balloon_locator.station_rtl', '--execute',
             '--telemetry-device', device or DEFAULT_DEVICE, '--telemetry-baud', str(baud),
             '--nonce', self.nonce])
        if self._configured_command is None and execution_config:
            self.command += ['--execution-config', str(execution_config)]
        if self._configured_command is None:
            self.command += list(self.action_args)
        self.detail = self.start_detail
        return super().start()

    def _handle_packet(self, packet):
        if (packet.get('event') != 'rtl' or packet.get('nonce') != self.nonce
                or packet.get('transport') != 'telemetry' or not isinstance(packet.get('state'), str)
                or any(type(packet.get(key)) is not bool for key in
                       ('accepted', 'mode_observed', 'terminal', 'landing_verified'))
                or packet['landing_verified'] or packet['mode_observed'] and not packet['accepted']):
            return
        self.status = dict(packet)
        self.detail = rtl_detail(packet['state'], accepted=packet['accepted'],
            observed=packet['mode_observed'], reason=packet.get('reason', ''))
        self.changed.emit()

    def _finish_results(self, detail):
        self.completed_at = time.monotonic()
        self.detail = detail
        self.changed.emit()

    def _finished(self, exit_code, exit_status):
        self._read_stdout()
        self._read_stderr()
        self.deadline.stop()
        self.kill_timer.stop()
        self.completed_at = time.monotonic()
        if self.status is None or not self.status.get('terminal'):
            self.detail = 'RF · RTL 결과 미확인 · 복귀·착륙 완료 미확인'
        self.changed.emit()
        self.stopped.emit()

    def stop(self, detail='RTL 응답 관측 종료 · FC 복귀·착륙 결과 미확인'):
        # This only reaps the RF observer. It does not send cancel/LAND/ARM.
        return super().stop(detail)


def level_detail(state, *, progress=None, reason='', transport='RF'):
    text = {'requested': '수평 교정 전달 · FC 응답 대기', 'accepted': '수평 교정 중 · 기체를 움직이지 마세요',
            'confirmed': '수평 교정 완료', 'failed': '수평 교정 실패', 'rejected': 'FC 수평 교정 거절',
            'armed': 'ARM 상태 · 수평 교정 중단', 'timeout': '수평 교정 응답 시간 초과',
            'send_failed': '수평 교정 전송 결과 미확인', 'link_lost': 'FC 연결 끊김',
            'idle': 'FC 확인 중'}.get(state, '수평 교정 결과 미확인')
    if state == 'accepted' and progress is not None:
        text += f' · {progress}%'
    return f'{transport} · {text}'+(' · '+str(reason)[:160] if reason else '')


class LevelCheck(RtlCheck):
    """Explicit-click accelerometer level calibration over the RF relay (FC must be DISARMED)."""
    timeout_ms = 60000
    start_detail = 'RF · Pi 중계·FC(DISARMED) 확인 후 수평 교정 요청'
    action_args = ('--action', 'level')

    def __init__(self, parent=None, command=None):
        super().__init__(parent, command)
        self.detail = '수평 교정 대기 · 기체를 기준 자세로 고정'

    def _handle_packet(self, packet):
        if (packet.get('event') != 'level' or packet.get('nonce') != self.nonce
                or packet.get('transport') != 'telemetry' or not isinstance(packet.get('state'), str)
                or any(type(packet.get(key)) is not bool for key in ('accepted', 'terminal', 'confirmed'))):
            return
        self.status = dict(packet)
        progress = packet.get('progress')
        self.detail = level_detail(packet['state'], progress=progress if type(progress) is int else None,
                                   reason=packet.get('reason', ''))
        self.changed.emit()

    def _finished(self, exit_code, exit_status):
        super()._finished(exit_code, exit_status)
        if self.status is None or not self.status.get('terminal'):
            self.detail = 'RF · 수평 교정 결과 미확인'
            self.changed.emit()

    def stop(self, detail='수평 교정 응답 관측 종료 · 결과 미확인'):
        return super().stop(detail)
