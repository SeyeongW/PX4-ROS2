"""Offscreen FC display/ownership checks; fake JSONL children, no hardware IO."""
import json
import math
import sys
import time
from types import SimpleNamespace

import pytest
from PyQt5 import QtCore, QtWidgets


def packet():
    return dict(event='fc_status', transport='ssh', fc_port_state='pass', device='/dev/test',
        detail='FC 순수 수신', rx_bytes=2345, tx_bytes=0, connected=True,
        heartbeat_age_sec=.1, firmware='MAV_AUTOPILOT_PX4', mavtype='MAV_TYPE_VTOL_DUOROTOR',
        armed=False, mode='MANUAL', system_status='MAV_STATE_UNINIT',
        battery=dict(voltage_v=16.2, current_a=1.4, remaining_pct=80, age_sec=.1),
        attitude=dict(roll_deg=1., pitch_deg=2., yaw_deg=3., age_sec=.1),
        position=dict(frame='LOCAL_NED', xyz_m=[1.,2.,-3.], velocity_m_s=[.1,.2,.3],
            age_sec=.1, valid=True, reset_counter=4), horizontal_valid=True,
        estimator_age_sec=.1, reset_changed=True)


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


@pytest.mark.parametrize('case', ['empty','stale','future_receipt','invalid_horizontal','old_estimator',
    'old_position','invalid_position','bad_frame','nonfinite','missing_battery','old_battery','old_attitude'])
def test_unknown_invalid_and_old_values_are_not_live(app, case):
    from balloon_locator.station_status_ui import status_values
    p=packet(); now=10.2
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
    assert '확인' not in values['radio']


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


def test_monitor_waits_for_process_exit_before_queued_action(app):
    from balloon_locator.station_status_ui import LiveStatusMonitor
    code='import time; print('+repr(json.dumps(packet()))+',flush=True); time.sleep(.12)'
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


@pytest.mark.parametrize('size',[(1440,900),(1366,768),(1280,800),(1024,768)])
@pytest.mark.parametrize('details',[False,True])
def test_status_layout_keeps_camera_three_axes_and_buttons_in_window(station,app,size,details):
    node,w=station
    assert w.monitor.command is None and not w.monitor.running
    w.resize(*size);w.details_button.setChecked(details);app.processEvents()
    assert (w.width(),w.height())==size
    assert w.station_status.isVisible() and w.field_path.isVisible() and w.camera_label.isVisible()
    assert w.field_right_splitter.count()==2
    assert len(w.field_path.canvas.figure.axes)==3
    assert w.field_path.xyz.elev==24 and w.field_path.xyz.azim==-60
    assert not w.static_buttons['static_launch'].isEnabled()
    assert w.field_path.canvas.visibleRegion().boundingRect()==w.field_path.canvas.rect()
    assert w.station_status.visibleRegion().boundingRect()==w.station_status.rect()
    w.field_path.set_path({'samples':[{'position':[3,0,-1]},{'position':[8,12,5]}]},[8,12,5])
    w.field_path.canvas.draw();renderer=w.field_path.canvas.get_renderer()
    bounds=w.field_path.canvas.figure.bbox
    for axes in w.field_path.canvas.figure.axes:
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
        position_ned=[4.,5.,6.]),received_at=time.monotonic(),detail='실행기 RF 상태')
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
    p=dict(event='fc_status',transport='ssh',fc_port_state='fail',device=None,
        detail='FC 상태 수신 실패 · RuntimeError',rx_bytes=0,tx_bytes=0,connected=False)
    m=LiveStatusMonitor(command=[sys.executable,'-c',
        'import sys; print('+repr(json.dumps(p))+',flush=True); sys.exit(1)'])
    calls=[];m.advance(False);m.wait_for_idle(lambda:calls.append(True))
    wait(app,lambda:not m.running)
    values,_=status_values(m.packet,m.received_at)
    assert values['pi']=='SSH/FC 조회 실패'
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
