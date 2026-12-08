"""Offscreen FC display/ownership checks; fake JSONL children, no hardware IO."""
import json
import math
import sys
import time
from types import SimpleNamespace

import pytest
from PyQt5 import QtCore, QtWidgets


def packet(transport='ssh'):
    result = dict(event='fc_status', transport=transport, fc_port_state='pass', device='/dev/test',
        detail='FC 순수 수신', rx_bytes=2345, tx_bytes=0, connected=True,
        heartbeat_age_sec=.1, firmware='MAV_AUTOPILOT_PX4', mavtype='MAV_TYPE_VTOL_DUOROTOR',
        armed=False, mode='MANUAL', system_status='MAV_STATE_UNINIT',
        battery=dict(voltage_v=16.2, current_a=1.4, remaining_pct=80, age_sec=.1),
        attitude=dict(roll_deg=1., pitch_deg=2., yaw_deg=3., age_sec=.1),
        position=dict(frame='LOCAL_NED', xyz_m=[1.,2.,-3.], velocity_m_s=[.1,.2,.3],
            age_sec=.1, valid=True, reset_counter=4), horizontal_valid=True,
        estimator_age_sec=.1, reset_changed=True)
    if transport == 'telemetry':
        result.update(ssh_state='pass', radio_rx_bytes=2345, telemetry_device='/dev/radio',
                      telemetry_baud=57600, remote_bridge_state='ready',
                      radio_session_confirmed=True, radio_fc_messages=5, radio_tx_bytes=0)
    return result


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def wait(app, predicate, timeout=2.):
    until=time.monotonic()+timeout
    while not predicate() and time.monotonic()<until:
        app.processEvents(); time.sleep(.005)
    app.processEvents()
    assert predicate()


def test_real_values_and_rf_check_are_distinct(app):
    from balloon_locator.station_status_ui import status_values
    values, detail = status_values(packet(), 10., now=10.2,
        radio=dict(state='pass', checked_at=8., metrics={'loss_pct': 0.}))
    assert '수신' in values['pi'] and '연결' in values['fc']
    assert values['armed'] == 'DISARMED' and values['system'] == 'UNINIT'
    assert values['position'] == '1.00 / 2.00 / -3.00 m'
    assert '16.2 V' in values['battery'] and '80%' in values['battery']
    assert '점검 확인' in values['radio'] and '2초' in values['radio']
    assert '리셋 4' in values['estimate'] and '변경 관측' in values['estimate']
    assert 'SSH' in detail and 'RF' in detail and '비행 승인' in detail


def test_explicit_rf_io_failure_overrides_nonzero_old_byte_counter(app):
    from balloon_locator.station_status_ui import status_values
    p = dict(packet('telemetry'), remote_bridge_state='fail', radio_session_confirmed=False,
             ssh_state='disabled', fc_port_state='fail')
    values, _ = status_values(p, 10., now=10.1)
    assert values['radio'] == 'RF 중계 실패'
    assert '연결' not in values['fc'] and values['pi'] == 'RF 중계 응답 대기'


def test_battery_display_identifies_report_and_preserves_raw_provenance(app):
    p = packet('telemetry')
    p['battery'].update(source_message='SYS_STATUS',
                        raw_fields=dict(voltage_battery=16200, current_battery=140, battery_remaining=80))
    p['sensor_health'] = dict(age_sec=.1, components=dict(
        battery=dict(present=False, enabled=False, healthy=True)))
    from balloon_locator.station_status_ui import status_values
    values, detail = status_values(p,10.,now=10.2)
    assert 'FC 보고' in values['battery'] and '잔량 추정 80%' in values['battery']
    assert '센서 미확인' in values['battery']
    assert 'SYS_STATUS' in detail and '16200' in detail and 'current_battery' in detail


@pytest.mark.parametrize('age,healthy,label', [(.1,False,'센서 이상'), (6.,True,'센서 미확인')])
def test_battery_numeric_report_does_not_override_sensor_fault_or_old_health(app, age, healthy, label):
    from balloon_locator.station_status_ui import status_values
    p = packet('telemetry')
    p['sensor_health'] = dict(age_sec=age, components=dict(
        battery=dict(present=True, enabled=True, healthy=healthy)))
    values, _ = status_values(p, 10., now=10.2)
    assert label in values['battery']
    assert 'FC 보고' in values['battery'] and '16.2 V' in values['battery']


def test_kalman_display_does_not_replace_raw_angles_or_repeat_same_sample(app):
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=0., pitch_deg=0., age_sec=0., source_time_boot_ms=100))
    indicator.update_observation(p,10.,True,now=10.)
    p['attitude'].update(roll_deg=10.,source_time_boot_ms=400)
    indicator.update_observation(p,10.3,True,now=10.3)
    before = indicator.display_angles
    # Filtered display follows the new sample; the raw FC angles are kept unchanged.
    assert indicator.angles == (10.,0.) and 0. < before[0] <= 10.
    assert indicator.display_state == 'tracking'
    # Same source sample in another JSON poll cannot train the filter twice.
    indicator.update_observation(p,10.3,True,now=10.3)
    assert indicator.display_angles == before
    indicator.update_observation(None,None,False,now=11.2)
    assert indicator.display_state == 'predicted'  # 0.9 s after the last sample: inside the 1.5 s horizon
    indicator.update_observation(None,None,False,now=12.)
    held = indicator.display_angles
    assert not indicator.live and indicator.display_state == 'held'
    indicator.update_observation(None,None,False,now=13.)
    assert indicator.display_angles == held and indicator.angles == (10.,0.)
    indicator.clear()
    assert indicator.display_angles is None and indicator.angles is None


@pytest.mark.parametrize('transport', ['ssh', 'telemetry'])
@pytest.mark.parametrize('case', ['empty','stale','future_receipt','invalid_horizontal','old_estimator',
    'old_position','invalid_position','bad_frame','nonfinite','missing_battery','old_battery','old_attitude'])
def test_unknown_invalid_and_old_values_are_not_live(app, case, transport):
    from balloon_locator.station_status_ui import status_values
    p=packet(transport); now=10.2
    if case=='empty': p=None
    if case=='stale': now=15.
    if case=='future_receipt': now=9.
    if case=='invalid_horizontal': p['horizontal_valid']=False
    if case=='old_estimator': p['estimator_age_sec']=3.
    if case=='old_position': p['position']['age_sec']=1.
    if case=='invalid_position': p['position']['valid']=False
    if case=='bad_frame': p['position']['frame']='GLOBAL'
    if case=='nonfinite': p['position']['xyz_m'][0]=math.nan
    if case=='missing_battery': p['battery']=None
    if case=='old_battery': p['battery']['age_sec']=6.
    if case=='old_attitude': p['attitude']['age_sec']=3.
    values,_=status_values(p,10.,now=now)
    if case not in ('missing_battery','old_battery','old_attitude'):
        assert values['position']=='—' and values['velocity']=='—'
    if case in ('empty','stale','future_receipt','missing_battery','old_battery'):
        assert values['battery']=='—'
    if case in ('empty','stale','future_receipt','old_attitude'):
        assert values['attitude']=='—'
    assert '점검 확인' not in values['radio']


def test_telemetry_observation_separates_rf_data_from_ssh_management(app):
    from balloon_locator.station_status_ui import status_values
    p = packet('telemetry')
    values, detail = status_values(p, 10., now=10.2,
        radio=dict(state='fail', checked_at=8.))
    assert 'SSH 관리' in values['pi']
    assert '연결' in values['fc'] and 'RF' in values['fc']
    assert 'RF 조회 수신 2345 B' in values['radio']
    assert '마지막 점검 실패' in values['radio']
    assert values['position'] == '1.00 / 2.00 / -3.00 m'
    assert 'FC → Pi 중계 → RF' in detail
    assert '/dev/radio' in detail and '57600' in detail
    # Reaching the remote bridge says nothing about receiving FC packets over RF.
    p.update(radio_rx_bytes=0, connected=False, heartbeat_age_sec=None)
    waiting, _ = status_values(p, 10., now=10.2)
    assert 'SSH 관리' in waiting['pi'] and waiting['radio'] == 'RF 수신 대기'
    assert '연결' not in waiting['fc'] and waiting['position'] == '—'


@pytest.mark.parametrize('ssh_state', [None, 'fail'])
def test_rf_fc_data_does_not_infer_ssh_management_success(app, ssh_state):
    from balloon_locator.station_status_ui import status_values
    p = dict(packet('telemetry'), ssh_state=ssh_state)
    values, _ = status_values(p, 10., now=10.2)
    assert '연결' in values['fc'] and values['armed'] == 'DISARMED'
    assert '연결' not in values['pi']
    assert values['pi'] == ('수신 대기' if ssh_state is None else 'SSH 조회 실패')


def test_monitor_accepts_rf_protocol_but_requires_zero_fc_transmission_and_real_rx_count(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    m = LiveStatusMonitor()
    for values in ({'radio_rx_bytes': True}, {'radio_rx_bytes': -1}, {'radio_rx_bytes': None},
                   {'radio_rx_bytes': 10**13}, {'tx_bytes': 1}, {'remote_bridge_state': 'invented'},
                   {'radio_session_confirmed': 1}, {'radio_session_confirmed': None}):
        m.accept(dict(packet('telemetry'), **values))
        assert m.packet is None
    p = packet('telemetry')
    m.accept(p)
    assert m.packet == p and m.packet is not p
    m.shutdown_after_event_loop()


def test_rf_history_is_marked_and_never_promotes_ssh_or_stale_position(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = packet('telemetry')
    panel.update_status(p, 10.)
    assert panel.title.text() == '기체 · MAVLink / RF'
    now[0] = 16.
    panel.update_status(None, None)
    assert panel.values['radio'].text() == 'RF 수신 대기'
    assert '6.0초 전' in panel.values['radio'].toolTip()
    assert '이전' not in panel.values['position'].text()
    assert panel.values['position'].property('observationHeld') is True
    assert '연결' not in panel.values['pi'].text() and '연결' not in panel.values['fc'].text()
    empty = dict(p, radio_rx_bytes=0, connected=False, heartbeat_age_sec=None,
                 position=None, ssh_state=None)
    panel.update_status(empty, 16.)
    assert panel.values['radio'].text() == 'RF 수신 대기'
    assert panel.values['pi'].text() == '수신 대기'
    assert '6.1초' in panel.values['position'].toolTip()
    # Switching to another transport must not relabel the old measurements.
    panel.update_status(dict(packet(), connected=False, heartbeat_age_sec=None), 16.)
    assert panel.values['position'].text() == '—' and panel.values['radio'].text() == 'RF 수신 대기'
    assert panel.title.text() == '기체 · MAVLink / SSH'


@pytest.mark.parametrize('radio_bytes', [0, None, -1, True])
def test_no_rf_bytes_cannot_claim_fc_live_even_if_other_fields_look_valid(app, radio_bytes):
    from balloon_locator.station_status_ui import status_values
    values, _ = status_values(dict(packet('telemetry'), radio_rx_bytes=radio_bytes), 10., now=10.1)
    assert '연결' not in values['fc']
    assert values['position'] == values['armed'] == values['battery'] == '—'


@pytest.mark.parametrize('confirmed', [None, False, 1])
def test_rf_session_confirmation_is_required_for_live_fc_values(app, confirmed):
    from balloon_locator.station_status_ui import status_values
    values, _ = status_values(dict(packet('telemetry'), radio_session_confirmed=confirmed), 10., now=10.1)
    assert 'RF 조회 수신 2345 B' in values['radio']
    assert '연결' not in values['fc']
    assert values['position'] == values['armed'] == values['battery'] == '—'


def test_rf_final_closed_packet_is_retained_and_handoff_waits_for_child_exit(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    p = dict(packet('telemetry'), remote_bridge_state='closed', remote_radio_tx_bytes=2800)
    code = 'import time; print('+repr(json.dumps(p))+',flush=True); time.sleep(.15)'
    monitor = LiveStatusMonitor(command=[sys.executable, '-c', code])
    called = []
    assert monitor.advance(False)
    assert monitor.wait_for_idle(lambda: called.append(monitor.running))
    wait(app, lambda: monitor.packet is not None)
    assert monitor.packet['remote_bridge_state'] == 'closed'
    assert monitor.running and not called
    wait(app, lambda: bool(called))
    assert called == [False] and monitor.packet['remote_radio_tx_bytes'] == 2800
    monitor.shutdown_after_event_loop()


def test_execution_packet_only_uses_fields_it_really_has(app):
    from balloon_locator.station_status_ui import status_values
    p=dict(phase='tracking',position_valid=True,position_ned=[2.,3.,-4.],can_start=False)
    values,detail=status_values(p,10.,now=10.1,execution=True)
    assert values['position']=='2.00 / 3.00 / -4.00 m'
    assert values['armed']==values['battery']==values['attitude']==values['mode']=='—'
    assert '실행기' in detail and 'RF' in detail
    stale,_=status_values(p,10.,now=13.,execution=True)
    assert stale['position']=='—'


def test_monitor_is_disabled_by_default_and_rejects_foreign_or_oversized_data(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    m=LiveStatusMonitor()
    assert not m.advance(False) and not m.running
    for p in (dict(packet(),tx_bytes=1),dict(packet(),transport='rf'),dict(packet(),event='other')):
        m.accept(p)
        assert m.packet is None
    m.accept(packet()); assert m.packet['rx_bytes']==2345
    m.feed(b'x'*65537)
    assert m.packet is None and '너무' in m.detail
    m.shutdown_after_event_loop()


@pytest.mark.parametrize('transport', ['ssh', 'telemetry'])
def test_monitor_waits_for_process_exit_before_queued_action(app, transport):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    code='import time; print('+repr(json.dumps(packet(transport)))+',flush=True); time.sleep(.12)'
    m=LiveStatusMonitor(command=[sys.executable,'-c',code])
    called=[]
    assert m.advance(False)
    assert m.wait_for_idle(lambda:called.append(m.running))
    assert not m.wait_for_idle(lambda:called.append('duplicate'))
    assert not called
    wait(app,lambda:bool(called))
    assert called==[False] and not m.running
    assert not m.advance(True)
    m.shutdown_after_event_loop()


@pytest.mark.parametrize('early', [False, True])
def test_watch_handoff_closes_owner_before_dispatch_even_during_startup(app, tmp_path, early):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    marker = tmp_path / 'port-owned'
    code = '\n'.join([
        'import signal,time,pathlib',
        'p=pathlib.Path('+repr(str(marker))+')',
        'p.write_text("owned")',
        'def stop(*_): raise SystemExit(0)',
        'signal.signal(signal.SIGTERM,stop)',
        'try:',
        ' time.sleep(.1)',
        ' print('+repr(json.dumps(packet('telemetry')))+',flush=True)',
        ' while True: time.sleep(.01)',
        'finally: p.unlink()'])
    m = LiveStatusMonitor(command=[sys.executable,'-u','-c',code,'--watch'])
    calls = []
    try:
        assert m.advance(False)
        if not early: wait(app,lambda:m.packet is not None)
        assert m.wait_for_idle(lambda:calls.append((m.running,marker.exists())))
        wait(app,lambda:bool(calls))
        assert calls == [(False,False)] and not m.pending
        assert not m._failed
    finally:
        m.shutdown_after_event_loop()


def test_watch_progress_extends_watchdog_without_restarting_child(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    code='import time\nwhile True:\n print('+repr(json.dumps(packet('telemetry')))+',flush=True)\n time.sleep(.03)'
    m=LiveStatusMonitor(command=[sys.executable,'-u','-c',code,'--watch'])
    try:
        m.advance(False);wait(app,lambda:m.packet is not None)
        pid=m.process.processId();stamp=m.received_at
        m.deadline.start(500)
        wait(app,lambda:m.received_at!=stamp)
        assert m.deadline.remainingTime()>9000 and m.process.processId()==pid
        assert m.running and not m.advance(False) and not m._failed
    finally:
        m.shutdown_after_event_loop()


def test_watch_forced_close_never_dispatches_command(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    code='import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); print('+repr(json.dumps(packet('telemetry')))+',flush=True); time.sleep(5)'
    m=LiveStatusMonitor(command=[sys.executable,'-u','-c',code,'--watch'])
    calls=[]
    try:
        m.advance(False);wait(app,lambda:m.packet is not None)
        assert m.wait_for_idle(lambda:calls.append(True))
        m.kill_timer.start(20)
        wait(app,lambda:not m.running)
        assert not calls and m.packet is None
    finally:
        m.shutdown_after_event_loop()


def test_monitor_cancelled_pending_action_never_runs_and_close_reaps(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    m=LiveStatusMonitor(command=[sys.executable,'-c','import time; time.sleep(.1)'])
    called=[]; m.advance(False); m.wait_for_idle(lambda:called.append(True));m.cancel_pending()
    wait(app,lambda:not m.running)
    assert not called
    m.next_poll=0.;m.advance(False);m.wait_for_idle(lambda:called.append(True));m.close()
    wait(app,lambda:not m.running)
    assert not called and not m.advance(False)
    m.shutdown_after_event_loop()


def test_monitor_timeout_cancels_action_instead_of_overlapping_ports(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    m=LiveStatusMonitor(command=[sys.executable,'-c','import time; time.sleep(.15)'])
    called=[];m.advance(False);m.wait_for_idle(lambda:called.append(True));m.wait_deadline.start(10)
    wait(app,lambda:'종료 대기' in m.detail)
    assert m.running and not called
    wait(app,lambda:not m.running)
    assert not called
    m.shutdown_after_event_loop()


def test_monitor_jsonl_child_uses_local_receipt_and_clears_failure(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    p=packet();p['monotonic']=1e15
    m=LiveStatusMonitor(command=[sys.executable,'-c','print('+repr(json.dumps(p))+')'])
    before=time.monotonic();m.advance(False);wait(app,lambda:m.packet is not None)
    assert before<=m.received_at<=time.monotonic()
    wait(app,lambda:not m.running)
    assert m.packet is not None and m.next_poll>time.monotonic()
    m.shutdown_after_event_loop()


@pytest.fixture
def station(app):
    import rclpy
    from balloon_locator.hardware_ui import StationNode, StationDashboard
    rclpy.init(args=[])
    node=StationNode('usb');window=StationDashboard(node,start_timer=False)
    window.show();app.processEvents()
    yield node,window
    window.monitor.shutdown_after_event_loop();window.close();node.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('size',[(2528,1525),(1440,900),(1366,768),(1280,800),(1024,768)])
@pytest.mark.parametrize('details',[False,True])
def test_status_layout_keeps_camera_three_axes_and_buttons_in_window(station,app,size,details):
    node,w=station
    assert w.monitor.command is None and not w.monitor.running
    assert not w.side_panel.isVisible() and not w.station_status.isVisible()  # clean default: panels closed
    assert w.path_tabs.currentWidget() is w.field_map and w.station_status.horizon.isVisible()
    w.resize(*size)
    # Side panel shows one page: details tabs, or the FC status page.
    (w.details_button if details else w.fc_button).setChecked(True)
    w.path_tabs.setCurrentWidget(w.field_path);app.processEvents()
    assert (w.width(),w.height())==size
    assert w.side_panel.isVisible() and w.field_path.isVisible() and w.camera_label.isVisible()
    assert w.station_status.isVisible()!=details and w.field_details.isVisible()==details
    assert w.field_media_splitter.count()==2
    assert w.field_splitter.widget(0).isAncestorOf(w.camera_label)
    assert w.field_splitter.widget(0).isAncestorOf(w.field_path)
    assert w.field_splitter.widget(1).isAncestorOf(w.station_status)
    assert w.field_splitter.widget(1).isAncestorOf(w.field_details)
    assert w.field_splitter.sizes()[0]>w.field_splitter.sizes()[1]  # main view wider than side panel
    assert w.camera_label.mapTo(w,QtCore.QPoint(w.camera_label.width(),0)).x()<w.field_path.mapTo(w,QtCore.QPoint()).x()
    assert w.station_status.horizon.visibleRegion().boundingRect()==w.station_status.horizon.rect()
    if details:
        w.details_button.setChecked(False);w.fc_button.setChecked(True);app.processEvents()
        assert w.station_status.isVisible() and not w.field_details.isVisible()
    assert w.station_status.home_metrics.y()>w.station_status.scroll.y()
    assert w.station_status.home_metrics.visibleRegion().boundingRect()==w.station_status.home_metrics.rect()
    assert len(w.field_path.canvas.figure.axes)==3
    assert w.field_path.xyz.elev==24 and w.field_path.xyz.azim==-60
    assert not w.static_buttons['static_launch'].isEnabled()
    assert w.field_path.canvas.visibleRegion().boundingRect()==w.field_path.canvas.rect()
    assert w.station_status.visibleRegion().boundingRect()==w.station_status.rect()
    assert w.station_status.airframe.isVisible()
    assert w.station_status.airframe.visibleRegion().boundingRect()==w.station_status.airframe.rect()
    assert w.station_status.horizon.visibleRegion().boundingRect()==w.station_status.horizon.rect()
    if size[0]>=2500:
        assert w.station_status.airframe.width()>=800
        assert 200<=w.station_status.horizon.width()<=420
        assert 150<=w.station_status.horizon.height()<=320
        assert w.station_status.airframe.width()>w.station_status.horizon.width()
        names=[label for label in w.station_status.findChildren(QtWidgets.QLabel) if label.property('statusName')]
        assert len(names)==len(w.station_status.values)
        assert all(label.font().pixelSize()>=round(w.station_status.values['mode'].font().pixelSize()*.8) for label in names)
        assert w.station_status._display_font_size>=18  # side panel is ~35% of the window
    assert w.station_status.values['home_distance'].fontMetrics().height()>w.station_status.values['mode'].fontMetrics().height()
    w.field_path.set_path({'samples':[{'position':[3,0,-1]},{'position':[8,12,5]}]},[8,12,5])
    w.field_path.canvas.draw();renderer=w.field_path.canvas.get_renderer()
    bounds=w.field_path.canvas.figure.bbox
    for axes in w.field_path.canvas.figure.axes:
        if not axes.get_visible():continue  # hidden 2D views (kept for data) draw nothing
        box=axes.get_tightbbox(renderer)
        assert box.x0>=-1 and box.y0>=-1 and box.x1<=bounds.width+1 and box.y1<=bounds.height+1


def test_window_defers_and_cancels_rehearsal_without_starting_fc_or_rf_twice(station,app,monkeypatch):
    _,w=station;m=w.monitor
    m.command=[sys.executable,'-c','import time; print('+repr(json.dumps(packet()))+',flush=True); time.sleep(.15)'];m.advance(False)
    calls=[];monkeypatch.setattr(w.rehearsal,'start',lambda:calls.append(m.running) or True)
    assert w.start_rehearsal() and not w.start_connection_check()
    assert not calls and m.pending
    wait(app,lambda:bool(calls));assert calls==[False]
    m.next_poll=0.;m.advance(False);assert w.start_rehearsal();w.cancel_rehearsal()
    wait(app,lambda:not m.running);assert calls==[False]


def test_execution_display_discards_ssh_cache_and_never_launches_monitor(station,app,monkeypatch):
    _,w=station;m=w.monitor;m.accept(packet());calls=[]
    m.command=[sys.executable,'-c','raise RuntimeError("must not run")']
    execution=SimpleNamespace(running=True,status=dict(phase='prepared',position_valid=True,
        position_ned=[4.,5.,6.]),received_at=time.monotonic(),detail='실행기 RF 상태',
        rtl_requested=False,can_request_rtl=lambda:False)
    w.execution=execution;w._station_status_at=0.
    monkeypatch.setattr(m,'advance',lambda blocked:calls.append(blocked))
    w._refresh_station_status()
    assert calls==[True] and m.packet is None and m.received_at is None
    assert w.station_status.values['position'].text()=='4.00 / 5.00 / 6.00 m'
    assert w.station_status.values['armed'].text()==w.station_status.values['battery'].text()=='—'
    execution.running=False;w._station_status_at=0.;w._refresh_station_status()
    assert w.station_status.values['position'].text()=='—'
    w.execution=None


def test_failed_monitor_does_not_handoff_even_when_process_exits(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    m=LiveStatusMonitor(command=[sys.executable,'-c','import time; time.sleep(.1); raise SystemExit(1)'])
    calls=[];m.advance(False);m.wait_for_idle(lambda:calls.append(True))
    wait(app,lambda:not m.running)
    assert not calls and m.packet is None
    m.shutdown_after_event_loop()


def test_radio_result_is_last_check_not_a_live_link_or_sixty_second_expiry(app):
    from balloon_locator.station_status_ui import status_values
    values,_=status_values(None,None,now=1000.,radio=dict(state='pass',checked_at=1.))
    assert values['radio']=='마지막 점검 확인 · 999초 전'
    assert values['fc']=='미수신 / 오래됨'


def test_monitor_without_current_valid_protocol_response_cannot_handoff(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    m=LiveStatusMonitor(command=[sys.executable,'-c','import time; time.sleep(.1); print("no status")'])
    m.accept(packet())  # An older invocation cannot prove the current one completed.
    called=[];m.advance(False);m.wait_for_idle(lambda:called.append(True))
    wait(app,lambda:not m.running)
    assert not called and m.packet is None
    m.shutdown_after_event_loop()


def test_html_like_status_is_plain_text_and_does_not_change_start(station,app):
    _,w=station
    p=packet();p.update(mode='<b>ARM</b>',detail='<img src="file:///x">')
    w.station_status.update_status(p,time.monotonic())
    assert w.station_status.values['mode'].text()=='<b>ARM</b>'
    assert w.station_status.values['mode'].textFormat()==QtCore.Qt.PlainText
    assert '&lt;img' in w.station_status.toolTip() and '<img' not in w.station_status.toolTip()
    assert not w.static_buttons['static_launch'].isEnabled()


def test_local_ssh_failure_never_claims_connected_and_survives_exit(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor, status_values
    p=dict(event='fc_status',transport='ssh',ssh_state='fail',fc_port_state='fail',device=None,
        detail='FC 상태 수신 실패 · RuntimeError',rx_bytes=0,tx_bytes=0,connected=False)
    m=LiveStatusMonitor(command=[sys.executable,'-c',
        'import sys; print('+repr(json.dumps(p))+',flush=True); sys.exit(1)'])
    calls=[];m.advance(False);m.wait_for_idle(lambda:calls.append(True))
    wait(app,lambda:not m.running)
    values,_=status_values(m.packet,m.received_at)
    assert values['pi']=='SSH 조회 실패'
    assert values['armed']==values['position']==values['battery']=='—'
    assert not calls
    m.shutdown_after_event_loop()


def test_handoff_allows_three_second_read_plus_ssh_startup(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    code='import time; time.sleep(3.2); print('+repr(json.dumps(packet()))+',flush=True)'
    m=LiveStatusMonitor(command=[sys.executable,'-c',code])
    calls=[];m.advance(False);m.wait_for_idle(lambda:calls.append(m.running))
    try:
        wait(app,lambda:not m.running,timeout=5.)
        assert calls==[False]
    finally:
        m.shutdown_after_event_loop()


def test_remote_fc_failure_keeps_ssh_connection_distinct(app):
    from balloon_locator.station_status_ui import status_values
    p = dict(packet(), ssh_state='pass', fc_port_state='fail', connected=False,
             heartbeat_age_sec=None, device=None)
    values, _ = status_values(p, 10., now=10.1)
    assert '연결' in values['pi'] and '실패' not in values['pi']
    assert values['usb'] == '미확인'
    assert '미수신' in values['fc']
    assert values['radio'] == '미점검'


def test_panel_preserves_last_numbers_as_history_during_next_query(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    panel.update_status(packet(), 10.)
    now[0] = 11.5
    empty = dict(packet(), ssh_state='pass', connected=False, heartbeat_age_sec=None,
                 battery=None, attitude=None, position=None, horizontal_valid=None,
                 estimator_age_sec=None, armed=None, mode=None, system_status=None)
    panel.update_status(empty, 11.5)
    assert '16.2 V' in panel.values['battery'].text()
    assert '1.0 / 2.0 / 3.0' in panel.values['attitude'].text()
    assert '1.00 / 2.00 / -3.00' in panel.values['position'].text()
    for key in ('battery', 'attitude', 'position', 'armed', 'mode'):
        assert '이전' not in panel.values[key].text() and '1.6초' in panel.values[key].toolTip()
        assert panel.values[key].property('observationHeld') is True
        assert '초 전' not in panel.values[key].text()
    assert '연결' not in panel.values['fc'].text()
    now[0] = 15.5
    panel.update_status(None, None)
    assert '5.6초' in panel.values['position'].toolTip()
    # This visual history never changes the current protocol packet.
    assert empty['position'] is None and empty['connected'] is False


def test_history_cannot_mask_invalid_current_position_or_cross_execution(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    monkeypatch.setattr(ui.time, 'monotonic', lambda: 10.2)
    panel = ui.StationStatusPanel()
    panel.update_status(packet(), 10.)
    invalid = dict(packet(), horizontal_valid=False)
    panel.update_status(invalid, 10.1)
    assert '이전' not in panel.values['position'].text()
    assert panel.values['position'].property('observationHeld') is True
    assert '무효' in panel.values['estimate'].text()
    panel.update_status(dict(position_valid=False), 10.2, execution=True)
    assert panel.values['position'].text() == '—'
    assert panel.values['battery'].text() == '—'
    panel.update_status(None, None)
    assert panel.values['position'].text() == '—'


def test_display_history_is_cleared_when_fc_device_changes(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    monkeypatch.setattr(ui.time, 'monotonic', lambda: 10.2)
    panel = ui.StationStatusPanel()
    panel.update_status(packet(), 10.)
    other = dict(packet(), device='/dev/other', connected=False, heartbeat_age_sec=None)
    panel.update_status(other, 10.1)
    assert panel.values['battery'].text() == '—'


def test_link_history_survives_poll_gap_without_claiming_current_connection(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = dict(packet(), ssh_state='pass')
    panel.update_status(p, 10.)
    now[0] = 16.
    panel.update_status(p, 10.)
    assert panel.values['pi'].text() == '수신 대기'
    assert panel.values['usb'].text() == '미확인'
    assert panel.values['fc'].text() == '수신 대기'
    assert '6.1초' in panel.values['fc'].toolTip()
    for key in ('pi', 'usb', 'fc'):
        assert '연결' not in panel.values[key].text()
    now[0] = 16.1
    empty = dict(p, heartbeat_age_sec=None, connected=False)
    panel.update_status(empty, 16.1)
    assert panel.values['pi'].text() == '수신 대기'
    assert panel.values['fc'].text() == '수신 대기'
    assert '6.2초' in panel.values['fc'].toolTip()


def test_explicit_link_failure_wins_over_success_history(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    panel.update_status(dict(packet(), ssh_state='pass'), 10.)
    fail = dict(packet(), ssh_state='fail', fc_port_state='fail', connected=False,
                heartbeat_age_sec=None, device=None)
    now[0] = 11.
    panel.update_status(fail, 11.)
    assert panel.values['pi'].text() == '수신 오류'
    assert panel.values['usb'].text() == '수신 오류'
    assert '재조회 대기' not in panel.values['fc'].text()
    now[0] = 17.
    panel.update_status(fail, 11.)
    assert panel.values['pi'].text() == '수신 오류'
    assert 'SSH 조회 실패' in panel.values['pi'].toolTip()
    assert panel.values['usb'].text() == '수신 오류'
    assert 'FC 확인 실패' in panel.values['usb'].toolTip()
    assert '연결' not in panel.values['pi'].text()


def home_packet():
    p = packet()
    p.update(
        gps=dict(fix_name='3D_FIX', fix_type=3, satellites=12, hdop=.8, age_sec=.1, valid=True),
        home=dict(latitude_deg=37., longitude_deg=127., altitude_msl_m=50., age_sec=600., valid=True),
        global_position=dict(ground_speed_m_s=4.2, age_sec=.1, valid=True),
        home_relative=dict(horizontal_distance_m=24.6, altitude_m=8.3, age_sec=.1, valid=True, reason=''),
        motors=None)
    return p


def test_home_instruments_use_fc_home_not_local_or_camera_origin(app):
    from balloon_locator.station_status_ui import status_values
    values, _ = status_values(home_packet(), 10., now=10.2)
    assert values['home_distance'] == '24.6 m'
    assert values['home_altitude'] == '+8.3 m'
    assert values['position'] == '1.00 / 2.00 / -3.00 m'
    assert values['speed'] == '4.2 m/s'
    assert values['gps'] == '3D_FIX · 위성 12 · HDOP 0.8'
    assert values['armed'] == 'DISARMED' and values['motors'] == '실측 미수신'
    p = home_packet();p['armed'] = True
    values, _ = status_values(p, 10., now=10.2)
    assert values['armed'] == 'ARMED' and values['motors'] == '실측 미수신'


@pytest.mark.parametrize('change', [dict(valid=False),dict(age_sec=3.),dict(altitude_m=math.nan),
                                   dict(horizontal_distance_m=-1.),dict(horizontal_distance_m=True)])
def test_invalid_or_stale_home_never_becomes_current_distance(app, change):
    from balloon_locator.station_status_ui import status_values
    p = home_packet();p['home_relative'].update(change)
    values, _ = status_values(p, 10., now=10.2)
    assert values['home_distance'] == values['home_altitude'] == '—'


def test_home_history_ages_without_fabricating_valid_current_measurement(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2];monkeypatch.setattr(ui.time,'monotonic',lambda:now[0])
    panel = ui.StationStatusPanel();p = home_packet()
    panel.update_status(p,10.)
    assert panel.values['home_distance'].text() == '24.6 m'
    assert panel.horizon.live
    now[0] = 13.
    panel.update_status(p,10.)
    assert panel.values['home_distance'].text() == '24.6 m'
    assert panel.values['home_distance'].property('observationHeld') is True
    assert '3.1초' in panel.values['home_distance'].toolTip()
    assert panel.values['home_altitude'].text() == '+8.3 m'
    assert panel.values['home_altitude'].property('observationHeld') is True
    assert not panel.horizon.live and panel.horizon.angles == (1.,2.)
    assert panel.horizon.age_sec == pytest.approx(3.1)
    assert p['home_relative']['valid'] is True and p['home_relative']['age_sec'] == .1
    panel.update_status(dict(position_valid=False),13.,execution=True)
    assert panel.values['home_distance'].text() == '—' and panel.horizon.angles is None


def test_horizon_has_correct_bank_and_pitch_sign_and_marks_stale(app):
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    assert indicator.angles is None and not indicator.live
    p = packet();p['attitude'].update(roll_deg=30.,pitch_deg=10.)
    indicator.update_observation(p,10.,True,now=10.2)
    rotation = indicator.body_to_ned()
    assert rotation[2][0] < 0.  # Nose up: body +x (nose) points up (negative NED down).
    assert rotation[2][1] > 0.  # Right bank: body +y (right side) points down.
    waiting = indicator.grab().toImage()
    indicator.update_observation(p,10.,True,now=13.)
    assert not indicator.live and indicator.angles == (30.,10.)
    assert '이전' in indicator.accessibleDescription()
    assert waiting == indicator.grab().toImage()
    indicator.update_observation(p,10.,True,now=20.2)
    assert indicator.display_live and not indicator.live
    checked = indicator.grab().toImage()
    assert checked != waiting
    indicator.update_observation(None,None,False,now=30.2)
    assert not indicator.display_live
    p['attitude']['pitch_deg'] = math.nan
    indicator.update_observation(p,30.3,True,now=30.3)
    assert not indicator.live and indicator.angles == (30.,10.)


def test_rtl_button_is_explicit_disabled_until_wired_and_emits_only_request(app):
    from balloon_locator.station_status_ui import StationStatusPanel
    panel = StationStatusPanel();requests = []
    panel.rtl_requested.connect(lambda:requests.append('rtl'))
    assert not panel.rtl_button.isEnabled() and 'HOME' in panel.rtl_detail.text()
    panel.rtl_button.click();assert not requests
    panel.set_rtl_state(True,'FC 연결 · HOME 확인')
    panel.rtl_button.click();assert requests == ['rtl']
    panel.set_rtl_state(False,'FC 미수신')
    panel.rtl_button.click();assert requests == ['rtl']
    assert panel.rtl_detail.text() == 'FC 미수신'
    assert '모터 정지 버튼이 아닙니다' in panel.rtl_button.toolTip()


def test_airframe_receives_same_current_fc_observation_and_clears_for_execution(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2];monkeypatch.setattr(ui.time,'monotonic',lambda:now[0])
    panel = ui.StationStatusPanel()
    p = dict(home_packet(),ssh_state='pass')
    panel.update_status(p,10.)
    assert panel.horizon.live and panel.airframe.states['fc']['state']=='unknown'
    assert panel.airframe.states['M1']['state']=='unknown'
    now[0] = 16.;panel.update_status(p,10.)
    assert not panel.horizon.live
    assert all(item['state']=='unknown' for item in panel.airframe.states.values())
    now[0] = 20.2
    panel.update_status(p,20.2)
    assert panel.airframe.states['fc']['state']=='ok'
    panel.update_status(dict(position_valid=True,position_ned=[1.,2.,3.]),16.,execution=True)
    assert panel.horizon.angles is None
    assert all(item['state']=='unknown' for item in panel.airframe.states.values())


@pytest.mark.parametrize('sign', [-1., 1.])
def test_horizon_accepts_float32_pi_boundary_without_accepting_invalid_angles(app, sign):
    import struct
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = packet()
    p['attitude'].update(roll_deg=math.degrees(struct.unpack('f', struct.pack('f', sign*math.pi))[0]),
        pitch_deg=math.degrees(struct.unpack('f', struct.pack('f', sign*math.pi/2))[0]))
    indicator.update_observation(p, 10., True, now=10.2)
    assert indicator.live and indicator.angles == (sign*180., sign*90.)
    p['attitude']['pitch_deg'] = 90.1
    indicator.update_observation(p, 10., True, now=10.2)
    assert not indicator.live


def test_rf_only_panel_does_not_infer_ssh_and_ages_relay_history(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.2]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = dict(home_packet(), transport='telemetry', ssh_state='disabled',
             radio_rx_bytes=180, radio_session_confirmed=True)
    panel.update_status(p, 10.)
    assert panel.values['pi'].text() == '수신 대기' and 'SSH' not in panel.toolTip()
    assert panel.horizon.live
    now[0] = 16.
    panel.update_status(None, None)
    assert panel.values['pi'].text() == '수신 대기'
    assert 'RF 중계 응답' in panel.values['pi'].toolTip()
    assert not panel.horizon.live


def test_monitor_shows_pi_rf_reply_even_without_fc_heartbeat(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor, status_values
    monitor = LiveStatusMonitor()
    p = dict(packet('telemetry'), fc_port_state='unknown', ssh_state='disabled',
             connected=False, heartbeat_age_sec=None)
    monitor.accept(p)
    assert monitor.packet is not None
    values, _ = status_values(monitor.packet, monitor.received_at)
    assert '중계 응답' in values['pi'] and '연결' not in values['fc']



@pytest.mark.parametrize('refresh_ping', [False, True])
def test_panel_checks_every_ten_seconds_and_deduplicates_republished_sources(app, monkeypatch, refresh_ping):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    panel.update_status(None, None)
    p = dict(packet('telemetry'), ssh_state='disabled', radio_observation_id=1,
             observation_ids={'HEARTBEAT': [0, 1]})
    now[0] = 19.9
    panel.update_status(p, 19.9)
    assert panel.values['fc'].text() == '수신 대기'
    now[0] = 20.1
    if refresh_ping:
        p['radio_observation_id'] = 2  # Pi answers again, FC sample remains unchanged.
    panel.update_status(p, 20.1)  # Newly received JSON, SAME original MAVLink sample.
    for key in ('pi', 'usb', 'radio', 'fc'):
        assert panel.values[key].text().startswith('정상')
    now[0] = 25.
    panel.update_status(None, None)
    assert panel.values['fc'].text().startswith('정상')
    # Rendering a window summary did not relax raw FC freshness or position validity.
    raw, _ = ui.status_values(p, 20.1, now=25.)
    assert not raw['fc'].startswith('연결') and raw['position'] == '—'
    now[0] = 30.1
    panel.update_status(None, None)
    for key in ('pi', 'usb', 'radio', 'fc'):
        assert panel.values[key].text().startswith('정상') == (refresh_ping and key in ('pi', 'radio'))


def test_horizon_status_is_windowed_but_angles_keep_updating(app):
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=1., pitch_deg=2., age_sec=0., source_time_boot_ms=100))
    indicator.update_observation(p, 10., True, now=10.)
    assert indicator.live and not indicator.display_live
    indicator.update_observation(None, None, False, now=20.)
    assert indicator.display_live and not indicator.live
    p['attitude'].update(roll_deg=3., source_time_boot_ms=200)
    indicator.update_observation(p, 20.1, True, now=20.1)
    assert indicator.angles == (3., 2.) and indicator.display_live
    indicator.update_observation(None, None, False, now=31.)
    assert indicator.display_live
    indicator.update_observation(None, None, False, now=40.)
    assert not indicator.display_live and indicator.angles == (3., 2.)


def test_attitude_view_stands_tailsitter_up_in_level_fc_hover(app):
    """FC mounted pitched 90 deg: level FC reading = hover, fuselage nose pointing up."""
    import numpy as np
    from balloon_locator.airframe_status_ui import MESH_NOSE, MESH_TO_BODY
    from balloon_locator.station_status_ui import attitude_matrix
    nose = np.asarray(attitude_matrix(0., 0.)) @ np.asarray(MESH_TO_BODY) @ np.asarray(MESH_NOSE)
    assert nose == pytest.approx([0., 0., -1.])  # NED up
    forward = np.asarray(attitude_matrix(0., -90.)) @ np.asarray(MESH_TO_BODY) @ np.asarray(MESH_NOSE)
    assert forward == pytest.approx([1., 0., 0.], abs=1e-9)  # pitched over: nose along heading
