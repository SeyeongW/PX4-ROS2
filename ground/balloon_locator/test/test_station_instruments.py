"""Dashboard transport ownership checks: local fakes, no hardware commands."""
import time
from types import SimpleNamespace

import pytest
from PyQt5 import QtCore

from test_hardware_ui import screen
from test_station_status_ui import home_packet
from balloon_locator.hardware_ui import CONNECTION_CHECKS, ConnectionCheck


def test_rtl_is_inert_until_configured_and_passes_selected_rf_port(screen, monkeypatch):
    _, window = screen()
    assert not window.rtl.running and not window.station_status.rtl_button.isEnabled()
    calls = []
    monkeypatch.setattr(window.rtl, 'start', lambda **kwargs: calls.append(kwargs) or True)
    window.configure_rtl('unused-legacy-host', '/local/config.json', '/dev/test-radio', 115200)
    assert not calls
    window.station_status.rtl_button.click()
    assert calls == [dict(pi_host='unused-legacy-host', execution_config='/local/config.json',
                          device='/dev/test-radio', baud=115200)]
    window._close_pending = True
    assert not window.request_rtl()
    assert len(calls) == 1
    window._close_pending = False


def test_active_execution_uses_its_owner_for_rtl_and_fc_instruments(screen, monkeypatch):
    _, window = screen()
    now = time.monotonic()
    status = dict(home_packet(), transport='telemetry', ssh_state='disabled',
                  radio_rx_bytes=180, radio_session_confirmed=True)
    status['global_position'].update(latitude_deg=37.5001, longitude_deg=127.0002)
    calls = []
    execution = SimpleNamespace(running=True, rtl_requested=False, detail='RF 수신',
        status=dict(fc_status=status), received_at=now,
        can_request_rtl=lambda: True, request_rtl=lambda: calls.append('active') or True)
    original = window.execution
    window.execution = execution
    monkeypatch.setattr(window.rtl, 'start', lambda **kwargs: pytest.fail('second RF owner'))
    monkeypatch.setattr(window.monitor, 'advance', lambda busy: calls.append(('monitor', busy)))
    try:
        window._station_status_at = 0.
        window._refresh_station_status()
        assert window.station_status.horizon.live
        assert window.station_status.values['home_distance'].text() == '24.6 m'
        assert window.field_map.drone == dict(lat=37.5001, lon=127.0002, heading_deg=3.)
        assert window.field_map.home == dict(lat=37., lon=127.)
        assert 'RF' in window.station_status.toolTip()
        assert window.station_status.values['pi'].text() == '수신 대기'
        assert ('monitor', True) in calls
        assert window.request_rtl() and calls[-1] == 'active'
    finally:
        window.execution = original


@pytest.mark.parametrize('optional', [True, False])
def test_rf_preflight_skips_only_explicitly_optional_network_checks(screen, optional):
    screen()
    check = ConnectionCheck()
    for key in CONNECTION_CHECKS:
        skip = key in ('wifi', 'ssh', 'clock')
        check._handle_packet(dict(check=key, state='skip' if skip else 'pass',
                                  metrics=dict(required=not optional) if skip else {}))
    check._handle_packet(dict(event='complete', connection_ready=True, flight_ready=False))
    check._finished(0, QtCore.QProcess.NormalExit)
    assert check.connection_ready is optional


def test_missing_fc_is_not_made_optional_by_rf_preflight(screen):
    screen()
    check = ConnectionCheck()
    for key in CONNECTION_CHECKS:
        check._handle_packet(dict(check=key, state='skip', metrics=dict(required=False)))
    check._handle_packet(dict(event='complete', connection_ready=True, flight_ready=False))
    check._finished(0, QtCore.QProcess.NormalExit)
    assert not check.connection_ready


def test_rf_connection_summary_ignores_unused_ssh_clock_and_wifi(screen):
    from test_hardware_ui import frame
    node, window = screen()
    node.receive_image(frame(node))
    for key in CONNECTION_CHECKS:
        optional = key in ('wifi', 'ssh', 'clock')
        window.preflight._handle_packet(dict(check=key, state='skip' if optional else 'pass',
                                             metrics=dict(required=False) if optional else {}))
    window.preflight._handle_packet(dict(event='complete', connection_ready=True, flight_ready=False))
    window.preflight._finished(0, QtCore.QProcess.NormalExit)
    window._refresh_connection_checks()
    assert window.preflight.connection_ready
    assert window.check_summary.text() == '마지막 연결 점검 · 수신 확인, 비행 미검증'
    assert window.connection_labels['ssh'].text() == 'SSH 사용 안 함'


@pytest.mark.parametrize('success', [False, True])
def test_rtl_monitor_handoff_reports_unsent_on_failure_and_sends_once_on_success(screen, monkeypatch, success):
    import json
    import sys
    from test_hardware_ui import pump_until
    _, window = screen()
    calls = []
    monkeypatch.setattr(window.rtl, 'start', lambda **kwargs: calls.append(kwargs) or True)
    window.configure_rtl('unused-legacy-host')
    code = ('import time;time.sleep(.05);'
            + ('print('+repr(json.dumps(home_packet()))+')' if success else 'raise SystemExit(1)'))
    window.monitor.command = [sys.executable, '-c', code]
    assert window.monitor.advance(False)
    assert window.request_rtl()
    assert not window.request_rtl()  # A repeated click cannot replace the queued owner.
    assert window._rtl_waiting and window.monitor.pending and not calls
    pump_until(lambda: not window.monitor.running)
    window._refresh_rtl()
    assert not window._rtl_waiting
    if success:
        assert len(calls) == 1 and '미전송' not in window.station_status.rtl_detail.text()
    else:
        assert not calls and not window.rtl.running
        assert 'RTL 미전송' in window.station_status.rtl_detail.text()
        assert '다시 요청' in window.station_status.rtl_detail.text()
        window._refresh_rtl()
        assert 'RTL 미전송' in window.station_status.rtl_detail.text()
        assert window.request_rtl() and len(calls) == 1
        assert '미전송' not in window.station_status.rtl_detail.text()
