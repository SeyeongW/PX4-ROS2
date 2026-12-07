"""Explicit UI-click RTL tests; fake local child and fake QProcess, no device IO."""
import json
import sys
from types import SimpleNamespace

from PyQt5 import QtCore, QtWidgets

from balloon_locator.station_execution_ui import ExecutionCheck
from balloon_locator.station_rtl_ui import RtlCheck
from test_hardware_ui import pump_until


NONCE = '0123456789abcdef'


def test_standalone_is_idle_until_explicit_start_and_observes_synthetic_child(monkeypatch):
    from balloon_locator import station_rtl_ui
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(station_rtl_ui.secrets, 'randbits', lambda _: int(NONCE, 16))
    packet = dict(event='rtl', nonce=NONCE, transport='telemetry', state='confirmed',
        accepted=True, mode_observed=True, terminal=True, landing_verified=False, reason='')
    check = RtlCheck(command=[sys.executable, '-c', 'print('+repr(json.dumps(packet))+')'])
    assert not check.running and check.status is None
    assert check.start('balloon-pi')
    assert not check.start('balloon-pi')
    pump_until(lambda: check.completed_at is not None)
    assert check.status['mode_observed'] and 'AUTO.RTL' in check.detail
    assert '착륙 완료 미확인' in check.detail
    check.shutdown_after_event_loop()


def test_standalone_wrong_nonce_or_fake_landing_is_not_accepted():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    check = RtlCheck()
    check.nonce = NONCE
    packet = dict(event='rtl', nonce='f'*16, transport='telemetry', state='confirmed',
        accepted=True, mode_observed=True, terminal=True, landing_verified=False)
    check._handle_packet(packet)
    assert check.status is None
    packet.update(nonce=NONCE, landing_verified=True)
    check._handle_packet(packet)
    assert check.status is None


def test_active_execution_sends_only_rtl_and_never_cancel_after_request():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    check = ExecutionCheck('/no/config/needed/for/RTL')
    writes, closes = [], []
    check.process = SimpleNamespace(state=lambda: QtCore.QProcess.Running,
        write=lambda data: writes.append(bytes(data)) or len(data), closeWriteChannel=lambda: closes.append(True))
    check.nonce = NONCE
    assert check.can_request_rtl() and check.request_rtl()
    assert not check.can_request_rtl() and not check.request_start()
    check.stop()
    check.kill_timer.stop()
    check.watch.stop()
    assert writes == [(json.dumps(dict(action='rtl', nonce=NONCE), separators=(',', ':'), sort_keys=True)+'\n').encode()]
    assert closes == [True]
