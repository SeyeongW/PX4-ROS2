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


@pytest.mark.parametrize('age,elapsed,current', [
    (3.75, .25, True), (3.75, .26, False), (-.1, 0., False), (None, .1, False),
    (float('nan'), .1, False), (False, .1, False), ('0', .1, False)])
def test_radio_age_includes_wait_in_ui_and_matches_airframe(age, elapsed, current):
    from balloon_locator.station_status_ui import status_values
    from balloon_locator.airframe_status_ui import component_states
    p = dict(packet('telemetry'), ssh_state='disabled', radio_session_age_sec=age)
    raw, _ = status_values(p, 10., now=10.+elapsed)
    components = component_states(p, 10., now=10.+elapsed)
    assert raw['fc'].startswith('연결') is current
    assert (raw['battery'] != '—') is current
    assert (raw['pi'].startswith('중계 응답')) is current
    for key in ('fc', 'pi', 'radio'):
        assert (components[key]['state'] == 'ok') is current


def test_legacy_execution_session_without_reply_time_is_not_current():
    from balloon_locator.station_status_ui import status_values
    p = dict(packet('telemetry'), ssh_state='disabled', fc_messages=3)
    p.pop('radio_fc_messages')
    values, _ = status_values(p, 10., now=10.)
    assert not values['fc'].startswith('연결')


def test_status_refresh_only_updates_changed_tooltips(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    panel = ui.StationStatusPanel()
    panel.update_status(None, None)
    changed = []
    original = QtWidgets.QWidget.setToolTip

    def record(widget, value):
        changed.append(widget)
        original(widget, value)

    for widget in (panel, *panel.values.values()):
        monkeypatch.setattr(widget, 'setToolTip', lambda value, w=widget: record(w, value))
    panel.update_status(None, None)
    assert not changed
    panel.update_status(None, None, detail='점검 중')
    assert changed == [panel]
    assert '점검 중' in panel.toolTip()
    panel.update_status(packet(), time.monotonic())
    assert panel.values['battery'] in changed
    assert '16.2 V' in panel.values['battery'].toolTip()


def test_timed_rf_summary_separates_last_window_from_live_and_reset(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = dict(packet('telemetry'), ssh_state='disabled', radio_session_age_sec=0.,
             radio_observation_id=10., _display_reader_session='a', gps=home_packet()['gps'])
    panel.update_status(p, 10.)
    now[0] = 20.1
    stale = dict(p, radio_session_age_sec=10.1, radio_session_confirmed=False)
    panel.update_status(stale, now[0])
    assert panel.values['radio'].property('observationHeld')
    assert '구간 수신' in panel.values['radio'].text() and '정상' not in panel.values['radio'].text()
    assert '마지막 응답 10.1초 전' in panel.values['radio'].toolTip()
    assert panel.airframe.states['radio']['text'] == '구간 수신'
    assert panel.values['armed'].text() == panel.values['mode'].text() == '미확인'
    assert 'DISARMED' in panel.values['armed'].toolTip()
    assert '위성 12' in panel.values['gps'].toolTip()
    now[0] += .1
    panel.update_status(dict(stale, _display_reader_session='b', gps=None), now[0])
    assert '구간 수신' not in panel.values['radio'].text()
    assert '위성 12' not in panel.values['gps'].toolTip()
    assert panel.horizon.angles is None
    panel.close()


def test_execution_handoff_clears_prior_gps_and_link_summary(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = dict(packet('telemetry'), ssh_state='disabled', radio_session_age_sec=0.,
             gps=home_packet()['gps'], device=None, telemetry_device=None)
    panel.update_status(p, 10.)
    now[0] = 20.
    panel.update_status(p, 20.)
    assert panel.values['radio'].text().startswith('정상')
    other = dict(p, fc_messages=0, gps=None, connected=False, radio_session_confirmed=False)
    other.pop('radio_fc_messages')
    panel.update_status(other, 20.)
    assert panel.values['radio'].text() == 'RF 수신 대기'
    assert '위성 12' not in panel.values['gps'].toolTip()
    assert panel.airframe.states['fc']['state'] == 'unknown'
    panel.close()


@pytest.mark.parametrize('present,enabled,text', [
    (False, False, 'FC 미감지'), (True, False, 'FC 비활성'), (True, True, '미수신')])
def test_gps_absence_uses_only_fresh_fc_sensor_flags(app, monkeypatch, present, enabled, text):
    from balloon_locator import station_status_ui as ui
    monkeypatch.setattr(ui.time, 'monotonic', lambda: 10.)
    panel = ui.StationStatusPanel()
    gps = dict(present=present, enabled=enabled, healthy=False)
    p = dict(packet('telemetry'), sensor_health=dict(age_sec=.2, components={'gps': gps}))
    panel.update_status(p, 10.)
    assert text in panel.values['gps'].text()
    assert '위성 —' in panel.values['gps'].text()
    p['sensor_health']['age_sec'] = 5.1
    panel.update_status(p, 10.)
    assert '미수신' in panel.values['gps'].text()
    p['sensor_health']['age_sec'] = .2
    panel.update_status(dict(p, connected=False), 10.)
    assert '미수신' in panel.values['gps'].text()
    panel.close()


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


@pytest.mark.parametrize('reported', [-.02, -1., 0., 1.25])
def test_battery_display_keeps_signed_decoded_current_and_precision(app, reported):
    from balloon_locator.station_status_ui import StationStatusPanel
    panel = StationStatusPanel()
    panel.update_status(packet(), time.monotonic())
    p = packet()
    p['battery'] = dict(age_sec=.1, voltage_v=None, remaining_pct=None, current_a=reported)
    panel.update_status(p, time.monotonic())
    label = panel.values['battery']
    assert f'{reported:.2f} A' in label.text() and '16.2 V' not in label.text()
    assert label.property('observationHeld') is False
    panel.close()


def test_unknown_new_battery_report_clears_old_numbers_and_shows_fault(app):
    from balloon_locator.station_status_ui import StationStatusPanel
    panel = StationStatusPanel()
    panel.update_status(packet(), time.monotonic())
    p = packet()
    p['battery'] = dict(age_sec=.1, voltage_v=None, remaining_pct=None, current_a=None,
                        source_message='SYS_STATUS', raw_fields=dict(current_battery=-1))
    p['sensor_health'] = dict(age_sec=.1, components=dict(
        battery=dict(present=True, enabled=True, healthy=False)))
    panel.update_status(p, time.monotonic())
    label = panel.values['battery']
    assert '16.2 V' not in label.text() and '80%' not in label.text()
    assert '센서 이상' in label.text() and '미제공' in label.text()
    assert 'current_battery' in panel.toolTip()
    panel.update_status(None, None)
    assert '16.2 V' not in label.text()
    panel.update_status(packet(), time.monotonic())
    assert '16.2 V' in label.text() and '센서 이상' not in label.text()
    panel.close()


@pytest.mark.parametrize('state,mask,label', [(2,0,'저전력'), (3,0,'위험'), (4,0,'비상'),
    (5,4,'고장'), (6,0,'이상'), (1,4,'고장'), (7,0,'충전 중')])
def test_battery_warning_overrides_healthy_sensor_and_expires(state, mask, label):
    from balloon_locator.station_status_ui import status_values
    p = packet('telemetry')
    p['sensor_health'] = dict(age_sec=.1, components=dict(
        battery=dict(present=True, enabled=True, healthy=True)))
    p['battery_status'] = dict(charge_state=state, fault_bitmask=mask, age_sec=4.8)
    values, detail = status_values(p, 10., now=10.1)
    assert label in values['battery'] and '16.2 V' in values['battery']
    assert 'BATTERY_STATUS' in detail and 'fault_bitmask' in detail
    expired, _ = status_values(p, 10., now=10.3)
    assert label not in expired['battery']
    assert '16.2 V' in expired['battery']


def test_primary_battery_warning_is_history_only_when_link_disappears(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    monkeypatch.setattr(ui.time, 'monotonic', lambda: 10.2)
    panel = ui.StationStatusPanel()
    p = packet('telemetry')
    p['battery_status'] = dict(charge_state=5, fault_bitmask=4, age_sec=.1)
    panel.update_status(p, 10.)
    assert panel.values['battery'].text().startswith('고장')
    panel.update_status(None, None)
    assert panel.values['battery'].text().startswith('마지막 보고')
    panel.update_status(dict(packet('telemetry'), device='/dev/other'), 10.1)
    assert '고장' not in panel.values['battery'].text()
    panel.close()


@pytest.mark.parametrize('age,healthy,label', [(.1,False,'센서 이상'), (6.,True,'센서 미확인')])
def test_battery_numeric_report_does_not_override_sensor_fault_or_old_health(app, age, healthy, label):
    from balloon_locator.station_status_ui import status_values
    p = packet('telemetry')
    p['sensor_health'] = dict(age_sec=age, components=dict(
        battery=dict(present=True, enabled=True, healthy=healthy)))
    values, _ = status_values(p, 10., now=10.2)
    assert label in values['battery']
    assert 'FC 보고' in values['battery'] and '16.2 V' in values['battery']


@pytest.mark.parametrize('components,label', [
    ([], '센서 미확인'), (['battery'], '센서 미확인'), ('invalid', '센서 미확인'),
    (1, '센서 미확인'), (None, '센서 미확인'), ({}, '센서 미확인'),
    ({'battery': dict(present=True, enabled=True, healthy=True)}, None),
    ({'battery': dict(present=True, enabled=True, healthy=False)}, '센서 이상'),
])
def test_battery_components_type_preserves_fc_values_and_raw_packet(app, components, label):
    from balloon_locator.station_status_ui import StationStatusPanel, status_values
    p = packet('telemetry')
    p['battery'].update(source_message='SYS_STATUS',
                       raw_fields=dict(voltage_battery=16200, current_battery=140, battery_remaining=80))
    p['sensor_health'] = dict(age_sec=.1, components=components)
    original = json.dumps(p, sort_keys=True)
    received_at = time.monotonic()
    values, detail = status_values(p, received_at, now=received_at+.2)
    panel = StationStatusPanel()
    panel.update_status(p, received_at)
    assert panel.values['battery'].text() == values['battery']
    assert 'FC 보고' in values['battery'] and '16.2 V' in values['battery'] and '80%' in values['battery']
    assert (label in values['battery']) if label else ('센서' not in values['battery'])
    assert 'SYS_STATUS' in detail and '16200' in detail and 'current_battery' in detail
    assert json.dumps(p, sort_keys=True) == original
    panel.close()


def test_interpolated_display_does_not_replace_raw_angles_or_repeat_same_sample(app):
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=0., pitch_deg=0., age_sec=0., source_time_boot_ms=100))
    indicator.update_observation(p,10.,True,now=10.)
    p['attitude'].update(roll_deg=10.,source_time_boot_ms=400)
    indicator.update_observation(p,10.3,True,now=10.3)
    before = indicator.display_angles
    # The display starts at the prior rotation and reaches the new observation.
    assert indicator.angles == (10.,0.) and before[0] == pytest.approx(0.)
    assert indicator.display_state == 'interpolating'
    # Same source sample in another JSON poll cannot train the filter twice.
    indicator.update_observation(p,10.3,True,now=10.3)
    assert indicator.display_angles == before
    indicator.update_observation(None,None,False,now=11.2)
    assert indicator.display_angles == pytest.approx((10., 0.))
    assert indicator.display_state == 'tracking'
    indicator.update_observation(None,None,False,now=12.)
    held = indicator.display_angles
    assert not indicator.live and indicator.display_state == 'held'
    indicator.update_observation(None,None,False,now=13.)
    assert indicator.display_angles == held and indicator.angles == (10.,0.)
    indicator.clear()
    assert indicator.display_angles is None and indicator.angles is None


def test_attitude_stationary_step_never_overshoots_or_reverses(app):
    import copy
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=0., pitch_deg=0., yaw_deg=0., age_sec=0.))
    shown = []
    for index, angle in enumerate((0., 5., 5., 5.)):
        received = 10.+index*.5
        p['attitude'].update(roll_deg=angle, source_time_boot_ms=1000+500*index)
        original = copy.deepcopy(p)
        indicator.update_observation(p, received, True, now=received)
        for offset in (0., .1, .2, .3, .4):
            indicator._sample_display(received+offset)
            shown.append(indicator.display_angles[0])
        assert p == original and indicator.angles == (angle, 0.)
    assert all(-1e-10 <= value <= 5.+1e-10 for value in shown)
    assert all(b >= a-1e-10 for a, b in zip(shown, shown[1:]))
    assert shown[-1] == pytest.approx(5.)


def test_attitude_pitch_stops_at_observation_during_gap(app):
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=0., pitch_deg=60., yaw_deg=0., age_sec=0., source_time_boot_ms=100))
    indicator.update_observation(p, 10., True, now=10.)
    p['attitude'].update(pitch_deg=80., source_time_boot_ms=600)
    indicator.update_observation(p, 10.5, True, now=10.5)
    for now in (10.6, 10.8, 10.9, 11.5, 12., 20.):
        indicator.update_observation(None, None, False, now=now)
        assert 60.-1e-10 <= indicator.display_angles[1] <= 80.+1e-10
    assert indicator.display_angles[1] == pytest.approx(80.)
    assert indicator.display_state == 'held'


@pytest.mark.parametrize('sign', [-1., 1.])
def test_attitude_yaw_wrap_uses_shortest_rotation(app, sign):
    import numpy as np
    from balloon_locator.station_status_ui import AttitudeIndicator, attitude_matrix
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=0., pitch_deg=0., yaw_deg=sign*179., age_sec=0., source_time_boot_ms=100))
    indicator.update_observation(p, 10., True, now=10.)
    p['attitude'].update(yaw_deg=-sign*179., source_time_boot_ms=600)
    indicator.update_observation(p, 10.5, True, now=10.5)
    indicator._sample_display(10.7)
    assert abs(indicator.display_yaw) == pytest.approx(180.)
    assert np.asarray(indicator.body_to_ned()) == pytest.approx(np.asarray(attitude_matrix(0., 0., 180.)))
    indicator._sample_display(10.9)
    assert indicator.display_yaw == pytest.approx(-sign*179.)


@pytest.mark.parametrize('pitch', [-89.9, 89.9])
def test_attitude_euler_pole_change_is_a_small_continuous_rotation(app, pitch):
    import numpy as np
    from balloon_locator.station_status_ui import AttitudeIndicator, attitude_matrix
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=0., pitch_deg=pitch, yaw_deg=0., age_sec=0., source_time_boot_ms=100))
    indicator.update_observation(p, 10., True, now=10.)
    start = np.asarray(indicator.body_to_ned())
    p['attitude'].update(roll_deg=180., yaw_deg=180., source_time_boot_ms=600)
    indicator.update_observation(p, 10.5, True, now=10.5)
    for now in (10.5, 10.6, 10.7, 10.8, 10.9, 15.):
        indicator._sample_display(now)
        rotation = np.asarray(indicator.body_to_ned())
        delta = math.degrees(math.acos(max(-1., min(1., (np.trace(start.T @ rotation)-1.)/2.))))
        assert delta <= .200001
        assert rotation.T @ rotation == pytest.approx(np.eye(3), abs=1e-12)
    assert rotation == pytest.approx(np.asarray(attitude_matrix(180., pitch, 180.)), abs=1e-12)


@pytest.mark.parametrize('pitch', [-90., -89.9, 0., 89.9, 90.])
def test_attitude_matrix_and_numbers_describe_same_fc_rotation_at_poles(app, pitch):
    import numpy as np
    from balloon_locator.station_status_ui import AttitudeIndicator, attitude_matrix
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=30., pitch_deg=pitch, yaw_deg=-20., age_sec=0.))
    indicator.update_observation(p, 10., True, now=10.)
    expected = np.asarray(attitude_matrix(30., pitch, -20.))
    assert indicator.angles == (30., pitch) and indicator.yaw == -20.
    assert np.asarray(indicator.body_to_ned()) == pytest.approx(expected, abs=1e-12)
    displayed = np.asarray(attitude_matrix(*indicator.display_angles, indicator.display_yaw))
    assert displayed == pytest.approx(expected, abs=1e-12)


def test_attitude_source_deduplicates_reordering_and_resets_only_for_epoch(app):
    from balloon_locator.station_status_ui import AttitudeIndicator
    indicator = AttitudeIndicator()
    p = dict(attitude=dict(roll_deg=1., pitch_deg=2., yaw_deg=3., age_sec=.1, source_time_boot_ms=1000),
             observation_ids={'ATTITUDE': [0, 1.]})
    indicator.update_observation(p, 10., True, now=10.)
    observed_at = indicator.observed_at
    p['attitude'].update(roll_deg=50.)  # Republished identity cannot learn again or renew source age.
    indicator.update_observation(p, 10.2, True, now=10.2)
    assert indicator.angles == (1., 2.) and indicator.observed_at == observed_at
    p['attitude']['source_time_boot_ms'] = 900
    indicator.update_observation(p, 10.3, True, now=10.3)
    assert indicator.angles == (1., 2.) and indicator.observed_at == observed_at
    p['observation_ids']['ATTITUDE'] = [1, .1]
    p['attitude']['source_time_boot_ms'] = 100
    indicator.update_observation(p, 10.4, True, now=10.4)
    assert indicator.angles == (50., 2.) and indicator.display_angles == pytest.approx((50., 2.))
    # A local monotonic clock reset also discards prior interpolation state.
    p['attitude'].update(roll_deg=7., source_time_boot_ms=200)
    indicator.update_observation(p, 2., True, now=2.)
    assert indicator.display_angles == pytest.approx((7., 2.))
    indicator.clear()
    p['attitude'].update(roll_deg=9., source_time_boot_ms=50)
    indicator.update_observation(p, 3., True, now=3.)
    assert indicator.display_angles == pytest.approx((9., 2.))


def test_panel_attitude_reuses_same_display_and_keeps_position_velocity_kalman(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    from balloon_locator.station_display_filter import KalmanDisplayValue
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = packet()
    p['attitude'].update(roll_deg=0., pitch_deg=0., yaw_deg=0., source_time_boot_ms=100)
    panel.update_status(p, 10.)
    now[0] = 10.5
    p['attitude'].update(roll_deg=5., source_time_boot_ms=600)
    panel.update_status(p, 10.5)
    now[0] = 10.7
    panel.update_status(p, 10.7)  # Repackaged source with a different receipt clock.
    shown = (*panel.horizon.display_angles, panel.horizon.display_yaw)
    assert panel.values['attitude'].text() == ' / '.join(f'{value:.1f}' for value in shown)+' °'
    assert 0. < shown[0] < 5.
    now[0] = 11.
    panel.update_status(p, 11.)
    assert panel.values['attitude'].text() == '5.0 / 0.0 / 0.0 °'
    assert panel.horizon.observed_at == pytest.approx(10.4)
    for key, tuning in (('position', ui.POSITION_FILTER), ('velocity', ui.VELOCITY_FILTER)):
        axes = panel._numeric_display[key]
        assert all(isinstance(axis, KalmanDisplayValue) for axis in axes)
        assert all((axis.q, axis.r, axis.max_rate) == (tuning[0]**2, tuning[1]**2, tuning[2]) for axis in axes)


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
    assert m.packet is not p and '_display_reader_session' not in p
    assert {key: value for key, value in m.packet.items() if key != '_display_reader_session'} == p
    m.shutdown_after_event_loop()


def test_monitor_restart_resets_attitude_boot_clock_without_accepting_replay(app):
    import copy
    from balloon_locator.station_status_ui import LiveStatusMonitor, StationStatusPanel
    first = packet()
    first['attitude'].update(age_sec=0., source_time_boot_ms=3600000)
    first['observation_ids'] = {'ATTITUDE': [0, 100.]}
    fresh = copy.deepcopy(first)
    fresh['attitude'].update(roll_deg=20., source_time_boot_ms=1000)
    fresh['observation_ids']['ATTITUDE'] = [0, .1]  # A new FCStatus reader starts epoch zero again.
    newer = copy.deepcopy(fresh)
    newer['attitude'].update(roll_deg=30., source_time_boot_ms=2000)
    old = copy.deepcopy(newer)
    old['attitude'].update(roll_deg=80., source_time_boot_ms=1500)

    def command(*packets):
        return [sys.executable, '-c', '\n'.join('print('+repr(json.dumps(p))+',flush=True)' for p in packets)]

    monitor = LiveStatusMonitor(command=command(first))
    panel = StationStatusPanel()
    monitor.changed.connect(lambda: panel.update_status(monitor.packet, monitor.received_at))
    try:
        assert monitor.advance(False)
        wait(app, lambda: monitor.packet is not None and not monitor.running)
        assert panel.horizon.angles == (1., 2.)
        first_session = monitor.packet.get('_display_reader_session')
        monitor.command = command(fresh, newer, old)
        monitor.next_poll = 0.
        assert monitor.advance(False)
        wait(app, lambda: monitor.packet is not None and not monitor.running
             and monitor.packet['attitude']['source_time_boot_ms'] == 1500)
        assert panel.horizon.angles == (30., 2.)  # Accept the new session, reject its reordered sample.
        assert panel.horizon._sample_key[-1] == 2000
        assert monitor.packet['_display_reader_session'] != first_session
        assert '_display_reader_session' not in first and '_display_reader_session' not in fresh
    finally:
        monitor.shutdown_after_event_loop()
        panel.horizon._repaint_timer.stop()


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


def test_panel_speed_resumes_from_new_report_after_long_delivery_gap(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = packet()
    p['global_position'] = dict(valid=True, ground_speed_m_s=20., age_sec=0.)
    panel.update_status(p, now[0])
    assert panel.values['speed'].text() == '20.0 m/s'
    now[0] = 13.
    panel.update_status(None, None)
    now[0] = 13.5
    p['global_position'].update(ground_speed_m_s=0., age_sec=1.5)
    panel.update_status(p, now[0])
    # 3.5초 중단으로 필터는 초기화되지만 새 패킷도 이미 1.5초 지난 측정이다.
    assert panel.values['speed'].text() == 'EST · 0.0 m/s'
    assert p['global_position']['age_sec'] == 1.5
    now[0] += .1
    p['global_position']['age_sec'] = 0.
    panel.update_status(p, now[0])
    assert panel.values['speed'].text() == '0.0 m/s'
    panel.close()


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


def test_gps_history_is_only_in_tooltip_until_new_report(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    packet = home_packet()
    label = panel.values['gps']
    panel.update_status(packet, now[0])
    assert '위성 12' in label.text()
    now[0] += 2.1
    for gps in (dict(packet['gps'], age_sec=2.1), None):
        panel.update_status(dict(packet, gps=gps), now[0])
        assert '갱신 중단' in label.text() and '3D_FIX' not in label.text()
        assert '위성 12' not in label.text() and '위성 12' in label.toolTip()
    panel.update_status(packet, now[0])
    assert '위성 12' in label.text() and not label.property('observationHeld')
    panel.close()


def test_attitude_view_reuses_the_fixed_projection_across_resizes(app, monkeypatch):
    import numpy as np
    from balloon_locator.station_status_ui import AttitudeIndicator
    horizon = AttitudeIndicator()
    points = np.eye(3)
    initial = horizon._project(points)
    with monkeypatch.context() as patch:
        patch.setattr(np, 'cross', lambda *_: pytest.fail('fixed view axes recomputed'))
        horizon.resize(420, 290)
        np.testing.assert_array_equal(horizon._project(points), initial)
        np.testing.assert_array_equal(horizon._project(2 * points), 2 * np.asarray(initial))
    horizon.close()


def test_stationary_attitude_skips_duplicate_repaints_but_times_out(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    horizon = ui.AttitudeIndicator()
    calls = []
    monkeypatch.setattr(horizon, 'update', lambda: calls.append(horizon.display_state))
    p = packet()
    for _ in range(100):
        horizon.update_observation(p, 10., True, now=10.)
    monkeypatch.setattr(ui.time, 'monotonic', lambda: 11.1)
    horizon._tick()
    assert calls == ['tracking', 'held']
    horizon.clear()
    assert calls[-1] == 'unavailable'
    horizon.close()


@pytest.mark.parametrize('reason,text', [('no_fix', '미확정'), ('no_gps', 'NO_GPS'),
    ('missing_timestamp', '시각 무효'), ('invalid_coordinates', '좌표 범위 오류')])
def test_gps_display_reports_reason_when_available(reason, text):
    from balloon_locator.station_status_ui import status_values
    p = home_packet()
    p['gps'].update(valid=False, reason=reason)
    values, _ = status_values(p, 10., now=10.1)
    assert text in values['gps']


def test_gps_invalid_coordinates_cannot_look_like_a_valid_fix():
    from balloon_locator.station_status_ui import status_values
    p = home_packet()
    p['gps']['valid'] = False
    values, _ = status_values(p, 10., now=10.1)
    assert '위치 무효' in values['gps'] and '위성 12' in values['gps']


def test_numeric_display_distinguishes_prediction_and_hold_with_recent_heartbeat(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    p['global_position']['ground_speed_m_s'] = 2.
    panel.update_status(p, 10.)
    now[0] = 10.5
    p['global_position']['ground_speed_m_s'] = 4.
    panel.update_status(p, 10.5)
    label = panel.values['speed']
    assert label.text().startswith('EST · ') and '4.0 m/s' in label.toolTip()
    now[0] = 11.4
    panel.update_status(p, 10.5)
    assert label.text().startswith('EST · ') and '4.0 m/s' in label.toolTip()
    now[0] = 12.1
    panel.update_status(p, 10.5)
    assert label.property('observationHeld') and '유지' in label.toolTip()
    assert label.text() == '4.0 m/s'
    now[0] = 13.
    panel.update_status(None, None)
    assert label.text() == '4.0 m/s' and label.property('observationHeld')
    panel.close()


@pytest.mark.parametrize('event', ['reset', 'restart_pending', 'restart', 'gap'])
def test_local_display_does_not_extrapolate_across_origin_reset(app, monkeypatch, event):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = packet('telemetry')
    p['reset_changed'] = False
    for x in (0., 10.):
        p['position'].update(xyz_m=[x, 0., 0.], velocity_m_s=[x, 0., 0.], age_sec=0.)
        p['observation_ids'] = {'ODOMETRY': [0, now[0]]}
        panel.update_status(p, now[0])
        now[0] += .5
    if event == 'restart_pending':
        p['home_relative'] = dict(valid=False, reason='fc_restart_unconfirmed')
    elif event == 'restart':
        p.update(reset_changed=True, position=None)
    else:
        p['reset_changed'] = event == 'reset'
        p['position'].update(valid=False, reset_counter=5 if event == 'reset' else 4)
    raw = panel.update_status(p, now[0])
    assert raw['position'] == raw['velocity'] == '—'
    assert ('좌표 기준 재확인' in raw['estimate']) is (event != 'gap')
    for when in (11., 11.5, 12.2):
        now[0] = when
        if when != 11.:
            panel.update_status(None, None)
        for key in ('position', 'velocity'):
            label = panel.values[key]
            if event == 'gap':
                assert label.property('observationHeld') and label.text() != '—'
            else:
                assert label.text() == label.toolTip() == '—'
                assert not label.property('observationHeld')
    if event != 'gap':
        now[0] += .1
        recovered = dict(packet('telemetry'), reset_changed=False, observation_ids=p['observation_ids'])
        panel.update_status(recovered, now[0])
        assert panel.values['position'].text() == '1.00 / 2.00 / -3.00 m'
        assert panel.values['velocity'].text() == '0.10 / 0.20 / 0.30 m/s'
    panel.close()


def test_current_estimator_rejection_stops_local_prediction_but_keeps_last_report(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = dict(packet('telemetry'), reset_changed=False)
    for x in (0., 10.):
        p['position'].update(xyz_m=[x, 0., 0.], velocity_m_s=[x, 0., 0.], age_sec=0.)
        panel.update_status(p, now[0])
        now[0] += .5
    p['horizontal_valid'] = p['position']['valid'] = False
    raw = panel.update_status(p, now[0])
    assert '무효' in raw['estimate']
    for key in ('position', 'velocity'):
        assert raw[key] == '—'
        assert panel.values[key].property('observationHeld')
        assert panel.values[key].text().startswith('10.00 / ')
    now[0] += .5
    panel.update_status(None, None)
    assert panel.values['position'].text().startswith('10.00 / ')
    now[0] += .1
    panel.update_status(dict(packet('telemetry'), reset_changed=False), now[0])
    assert panel.values['position'].text() == '1.00 / 2.00 / -3.00 m'
    panel.close()


def test_numeric_display_separates_position_time_from_older_fix_evidence(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    p['global_position'].update(ground_speed_m_s=5., age_sec=0., source_age_sec=0.)
    p['home_relative'].update(altitude_m=10., age_sec=0.)
    panel.update_status(p, 10.)
    now[0] = 10.5
    p['global_position'].update(ground_speed_m_s=10., age_sec=.5)
    p['home_relative'].update(altitude_m=14., age_sec=.5)
    panel.update_status(p, 10.5)
    assert panel.values['speed'].text() == '10.0 m/s'
    assert panel.values['home_altitude'].text() == '+14.0 m'
    p['global_position'].update(ground_speed_m_s=50., age_sec=2.1)
    p['home_relative'].update(altitude_m=60., age_sec=2.1)
    now[0] = 11.
    panel.update_status(p, 11.)
    assert panel.values['speed'].property('observationHeld')
    assert '60.0' not in panel.values['home_altitude'].text()
    panel.close()


def test_numeric_display_repacked_samples_do_not_refresh_source(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    p['observation_ids'] = {'GLOBAL_POSITION_INT': [0, 100.], 'ODOMETRY': [0, 100.]}
    panel.update_status(p, 10.)
    now[0] = 10.02
    panel.update_status(p, 10.02)
    for axes in panel._numeric_display.values():
        assert all(axis.sample(10.02)['age_sec'] == pytest.approx(.12) for axis in axes)
    now[0] = 10.5
    p['_display_reader_session'] = 'new'
    p['global_position']['ground_speed_m_s'] = 35.
    panel.update_status(p, 10.5)
    assert panel.values['speed'].text() == '35.0 m/s'
    panel.close()


def test_home_change_rebases_display_without_new_global_sample(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    p['observation_ids'] = {'GLOBAL_POSITION_INT': [0, 9.9], 'HOME_POSITION': [0, 9.]}
    panel.update_status(p, now[0])
    # Repeating the same HOME reference must not renew the position measurement.
    now[0] = 10.05
    p['observation_ids']['HOME_POSITION'] = [0, 10.05]
    p['home']['age_sec'] = 0.
    panel.update_status(p, now[0])
    for key in ('home_distance', 'home_altitude'):
        assert panel._numeric_display[key][0].sample(now[0])['age_sec'] == pytest.approx(.15)
    now[0] = 10.1
    p['observation_ids']['HOME_POSITION'] = [0, 10.1]
    p['home'].update(latitude_deg=37.000221, altitude_msl_m=58.)
    p['home_relative'].update(horizontal_distance_m=0., altitude_m=.3)
    panel.update_status(p, now[0])
    assert panel.values['home_distance'].text() == '0.0 m'
    assert panel.values['home_altitude'].text() == '+0.3 m'
    assert panel._numeric_display['speed'][0].sample(now[0])['age_sec'] == pytest.approx(.2)
    panel.close()


def test_panel_allocates_numeric_filters_once_per_device(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    from balloon_locator.station_display_filter import KalmanDisplayValue
    monkeypatch.setattr(ui.time, 'monotonic', lambda: 10.)
    init = KalmanDisplayValue.__init__
    allocations = 0

    def count_init(self, **kwargs):
        nonlocal allocations
        allocations += 1
        init(self, **kwargs)

    monkeypatch.setattr(KalmanDisplayValue, '__init__', count_init)
    panel = ui.StationStatusPanel()
    p = home_packet()
    for _ in range(100):
        panel.update_status(p, 10.)
    assert allocations == 9  # NED position and velocity, home distance and altitude, speed.
    panel.update_status(dict(p, device='/dev/other'), 10.)
    assert allocations == 18
    panel.close()


def test_panel_bounds_only_speed_and_horizontal_distance_for_display(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    p['position']['velocity_m_s'][0] = -.1
    p['home_relative']['altitude_m'] = -2.
    panel.update_status(p, now[0])
    now[0] = 11.
    p['global_position']['ground_speed_m_s'] = 0.
    p['home_relative']['horizontal_distance_m'] = 0.
    panel.update_status(p, now[0])
    labels = panel.values
    assert (labels['speed'].text(), labels['home_distance'].text()) == ('0.0 m/s', '0.0 m')
    assert labels['position'].text() == '1.00 / 2.00 / -3.00 m'
    assert labels['velocity'].text() == '-0.10 / 0.20 / 0.30 m/s'
    assert labels['home_altitude'].text() == '-2.0 m'
    now[0] = 11.8
    panel.update_status(None, None)
    assert (labels['speed'].text(), labels['home_distance'].text()) == ('EST · 0.0 m/s', 'EST · 0.0 m')
    panel.close()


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
    assert panel.values['fc'].text() == '구간 수신 · 현재 미확인'
    assert panel.values['fc'].property('observationHeld') is True
    # Rendering a window summary did not relax raw FC freshness or position validity.
    raw, _ = ui.status_values(p, 20.1, now=25.)
    assert not raw['fc'].startswith('연결') and raw['position'] == '—'
    now[0] = 30.1
    panel.update_status(None, None)
    for key in ('pi', 'usb', 'radio', 'fc'):
        assert not panel.values[key].text().startswith('정상')
        assert ('구간 수신' in panel.values[key].text()) == (refresh_ping and key in ('pi', 'radio'))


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


@pytest.mark.parametrize('present,enabled,label', [
    (False, False, 'FC 미감지'), (True, False, 'FC 비활성'), (True, True, '센서 이상')])
def test_current_gps_health_trumps_cached_fix(present, enabled, label):
    from balloon_locator.station_status_ui import status_values
    p = home_packet()
    flags = dict(present=present, enabled=enabled, healthy=False)
    p['sensor_health'] = dict(age_sec=.1, components={'gps': flags})
    values, _ = status_values(p, 10., now=10.2)
    assert label in values['gps'] and '3D_FIX' not in values['gps']
    p['sensor_health']['age_sec'] = 4.9
    values, _ = status_values(p, 10., now=10.2)
    assert '3D_FIX' in values['gps']


@pytest.mark.parametrize('reason', [
    'home_invalid', 'global_position_invalid', 'global_position_unconfirmed', 'fc_restart_unconfirmed'])
def test_geographic_revocation_clears_interpolation_and_history(app, monkeypatch, reason):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    panel.update_status(p, now[0])
    assert panel.values['home_distance'].text() == '24.6 m'
    p['home_relative'].update(valid=False, reason=reason)
    if reason == 'home_invalid':
        p['home']['valid'] = False
    elif reason == 'fc_restart_unconfirmed':
        p['global_position'] = None
    else:
        p['global_position'].update(valid=False, reason=reason)
    now[0] += .2
    panel.update_status(p, now[0])
    for tick in (0., 11.):
        if tick:
            now[0] += tick
            panel.update_status(None, None)
        for key in ('home_distance', 'home_altitude'):
            assert panel.values[key].text() == '—'
            assert not panel.values[key].property('observationHeld')
        assert (panel.values['speed'].text() == '—') is (reason != 'home_invalid')
    panel.close()


def test_old_global_evidence_preserves_held_measurement_on_simple_gap(app, monkeypatch):
    from balloon_locator import station_status_ui as ui
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    panel = ui.StationStatusPanel()
    p = home_packet()
    panel.update_status(p, now[0])
    now[0] += 3.
    for key in ('global_position', 'home_relative'):
        p[key].update(valid=False, reason='global_position_unconfirmed', age_sec=3.1)
    panel.update_status(p, now[0])
    assert panel.values['home_distance'].text() == '24.6 m'
    assert panel.values['home_distance'].property('observationHeld') is True
    panel.close()
