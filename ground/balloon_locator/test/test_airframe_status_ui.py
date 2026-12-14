"""Component evidence and cached STL rendering; no physical FC or commands."""
import math

import pytest
from PyQt5 import QtCore, QtWidgets

from balloon_locator.airframe_status_ui import AirframeStatusWidget, COLORS, PODS, component_states


def packet():
    return dict(transport='telemetry', radio_session_confirmed=True, radio_rx_bytes=1200,
        remote_bridge_state='ready', connected=True, fc_port_state='pass', heartbeat_age_sec=.1,
        sensor_health=dict(age_sec=.1, components={key: dict(present=True, enabled=True, healthy=True)
            for key in ('gyro', 'accel', 'mag', 'baro', 'gps', 'rc', 'battery', 'motor_outputs')}),
        gps=dict(age_sec=.1, valid=True, fix_type=3), motors=None, armed=True,
        actuator_outputs=[1500, 1500, 1500, 1500])


def test_fresh_evidence_shows_received_links_and_reported_health():
    states = component_states(packet(), 10., now=10.1)
    assert all(states[k]['state'] == 'ok' for k in ('fc', 'pi', 'radio', 'gps', 'battery', 'imu', 'rc', 'motor_outputs'))
    assert states['fc']['text'] == '수신'
    assert all(states[k]['state'] == 'unknown' for k in (*PODS, 'camera', 'esc'))
    assert COLORS['unknown'] == '#c9a75a'
    assert 'FC 출력 health와 별개' in states['esc']['reason']
    assert '매핑' in states['M1']['reason']


def complete_good_window(widget, p=None):
    widget.update_status(p or packet(), 10., now=10.)
    assert widget.states['fc']['state'] == 'unknown'
    widget.update_status(None, None, now=20.)
    assert widget.states['fc']['state'] == 'ok'


@pytest.mark.parametrize('change,state', [('fault', 'fault'), ('critical', 'fault'),
    ('charging', 'unknown'), ('unmeasured', 'unknown'), ('stale', 'unknown'), ('invalid', 'unknown')])
def test_primary_battery_evidence_can_revoke_healthy_sensor_immediately(app, change, state):
    widget = AirframeStatusWidget()
    complete_good_window(widget)
    p = packet()
    p['battery'] = dict(age_sec=.1, voltage_v=12., current_a=1., remaining_pct=80)
    p['battery_status'] = dict(age_sec=.1, charge_state=1, fault_bitmask=0)
    if change == 'fault': p['battery_status']['fault_bitmask'] = 4
    if change == 'critical': p['battery_status']['charge_state'] = 3
    if change == 'charging': p['battery_status']['charge_state'] = 7
    if change == 'unmeasured': p['battery'] = dict(age_sec=.1, voltage_v=None, current_a=None, remaining_pct=None)
    if change == 'invalid': p['battery'] = dict(age_sec=.1, voltage_v=-1., current_a=None, remaining_pct=101)
    if change == 'stale': p['battery']['age_sec'] = 6.
    assert component_states(p, 21., now=21.)['battery']['state'] == state
    widget.update_status(p, 21., now=21.)
    assert widget.states['battery']['state'] == state
    widget.close()


def test_ten_second_window_keeps_one_valid_receipt_without_changing_raw_gates():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = AirframeStatusWidget()
    p = packet()
    widget.update_status(p, 10., now=10.)
    assert all(value['state'] == 'unknown' for value in widget.states.values())
    waiting = dict(p, radio_session_confirmed=False, radio_rx_bytes=0, connected=False,
                   sensor_health=None, gps=None)
    widget.update_status(waiting, 11., now=11.)
    assert widget.states['fc']['state'] == 'unknown'
    widget.update_status(waiting, 19.9, now=19.9)
    assert widget.states['fc']['state'] == 'unknown'
    widget.update_status(waiting, 20., now=20.)
    assert widget.states['fc']['state'] == 'ok'
    # Pure evidence and caller packet remain unknown, even while UI shows history.
    assert component_states(waiting, 20., now=20.)['fc']['state'] == 'unknown'
    assert waiting['connected'] is False
    widget.update_status(waiting, 29.9, now=29.9)
    assert widget.states['fc']['state'] == 'ok'
    widget.update_status(waiting, 30., now=30.)
    assert widget.states['fc']['state'] == widget.states['imu']['state'] == 'unknown'
    assert all(widget.states[k]['state'] == 'unknown' for k in PODS)
    assert '10초 구간' in widget.toolTip()
    widget.close()


def test_watch_expired_radio_ack_is_unknown_sample_not_explicit_failure(app):
    widget = AirframeStatusWidget()
    widget.update_status(packet(), 10., now=10.)
    p = dict(packet(), radio_session_confirmed=False, radio_session_age_sec=4.1)
    widget.update_status(p, 11., now=11.)
    assert all(widget.states[k]['state'] == 'unknown' for k in ('pi','radio','fc','imu'))
    widget.update_status(p, 20., now=20.)
    assert all(widget.states[k]['state'] == 'ok' for k in ('pi','radio','fc','imu'))
    assert all(component_states(p, 20., now=20.)[k]['state'] == 'unknown'
               for k in ('pi','radio','fc','imu'))
    widget.update_status(p, 30., now=30.)
    assert all(widget.states[k]['state'] == 'unknown' for k in ('pi','radio','fc','imu'))
    widget.close()


@pytest.mark.parametrize('change', ['absent', 'disabled', 'fault', 'failed_port', 'failed_RF',
                                   'source', 'execution', 'clock'])
def test_display_history_never_masks_explicit_change(change):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = AirframeStatusWidget()
    p = dict(packet(), device='/dev/fc1')
    complete_good_window(widget, p)
    q = dict(packet(), device='/dev/fc1')
    if change == 'absent': q['sensor_health']['components']['battery']['present'] = False
    if change == 'disabled': q['sensor_health']['components']['battery']['enabled'] = False
    if change == 'fault': q['sensor_health']['components']['battery']['healthy'] = False
    if change == 'failed_port': q['fc_port_state'] = 'fail'
    if change == 'failed_RF': q.update(remote_bridge_state='fail', radio_session_confirmed=False)
    if change == 'source': q.update(device='/dev/fc2', connected=False)
    live = False if change == 'execution' else None
    widget.update_status(q, 21., now=9. if change == 'clock' else 21., live=live)
    assert widget.states['battery']['state'] == ('fault' if change == 'fault' else 'unknown')
    if change == 'failed_RF':
        assert widget.states['radio']['state'] == 'fault'
    widget.close()


@pytest.mark.parametrize('reason', ['missing_timestamp', 'invalid_coordinates', 'invalid_fix',
                                    'fc_restart_unconfirmed'])
def test_gps_rejection_cancels_green_history_even_with_fix_type_3(app, reason):
    widget = AirframeStatusWidget()
    complete_good_window(widget)
    p = packet()
    if reason == 'fc_restart_unconfirmed':
        p.update(gps=None, home_relative=dict(valid=False, reason=reason))
    else:
        p['gps'].update(valid=False, reason=reason)
    widget.update_status(p, 21., now=21.)
    assert widget.states['gps']['state'] == 'unknown'
    widget.update_status(None, None, now=30.)
    assert widget.states['gps']['state'] == 'unknown'
    widget.close()


@pytest.mark.parametrize('change', ['battery_fault', 'gps_no_fix'])
def test_fresh_negative_evidence_revokes_history_even_with_stale_heartbeat(app, change):
    widget = AirframeStatusWidget()
    complete_good_window(widget)
    p = packet()
    p['heartbeat_age_sec'] = 3.
    key = 'battery' if change == 'battery_fault' else 'gps'
    if change == 'battery_fault':
        p['sensor_health']['components']['battery']['healthy'] = False
    else:
        p['gps'].update(valid=False, fix_type=1)
    widget.update_status(p, 21., now=21.)
    assert widget.states[key]['state'] != 'ok'
    widget.close()


@pytest.mark.parametrize('change', ['fault', 'disabled', 'no_fix'])
def test_revoked_success_requires_a_new_good_window_to_recover(app, change):
    widget = AirframeStatusWidget()
    complete_good_window(widget)
    p = packet()
    key = 'gps' if change == 'no_fix' else 'battery'
    if change == 'fault': p['sensor_health']['components']['battery']['healthy'] = False
    if change == 'disabled': p['sensor_health']['components']['battery']['enabled'] = False
    if change == 'no_fix': p['gps'].update(fix_type=1, valid=False)
    widget.update_status(p, 21., now=21.)
    revoked = 'unknown' if change == 'disabled' else 'fault'
    assert widget.states[key]['state'] == revoked
    widget.update_status(packet(), 22., now=22.)
    assert widget.states[key]['state'] == revoked
    widget.update_status(packet(), 30., now=30.)
    assert widget.states[key]['state'] == revoked
    widget.update_status(None, None, now=40.)
    assert widget.states[key]['state'] == 'ok'
    assert all(widget.states[k]['state'] == 'unknown' for k in (*PODS, 'esc', 'camera'))
    widget.close()


def test_long_ui_gap_does_not_revive_older_window(app):
    widget = AirframeStatusWidget()
    widget.update_status(packet(), 10., now=10.)
    widget.update_status(None, None, now=40.)
    assert all(item['state'] == 'unknown' for item in widget.states.values())
    widget.close()


def test_same_receipt_cannot_count_in_two_display_windows(app):
    widget = AirframeStatusWidget()
    widget.update_status(None, None, now=10.)
    p = packet()
    widget.update_status(p, 19.9, now=19.9)
    widget.update_status(p, 19.9, now=20.1)
    assert widget.states['fc']['state'] == 'ok'
    widget.update_status(p, 19.9, now=30.1)
    assert all(item['state'] == 'unknown' for item in widget.states.values())
    widget.close()


def test_repackaged_source_ids_do_not_count_as_new_component_observations(app):
    widget = AirframeStatusWidget()
    widget.update_status(None, None, now=10.)
    p = dict(packet(), observation_ids={kind: [0, 19.9]
        for kind in ('HEARTBEAT', 'SYS_STATUS', 'GPS_RAW_INT')}, radio_observation_id=19.9)
    widget.update_status(p, 19.9, now=19.9)
    widget.update_status(p, 20.1, now=20.1)  # New JSON, identical source observations.
    assert widget.states['fc']['state'] == widget.states['imu']['state'] == 'ok'
    newer = dict(p, observation_ids=dict(p['observation_ids'], HEARTBEAT=[0, 21.]))
    widget.update_status(newer, 21., now=21.)
    widget.update_status(None, None, now=30.1)
    assert widget.states['fc']['state'] == 'ok'
    assert all(widget.states[key]['state'] == 'unknown'
               for key in ('pi', 'radio', 'gps', 'battery', 'imu', 'rc', 'motor_outputs'))
    widget.close()


@pytest.mark.parametrize('flag', ['healthy', 'present', 'enabled'])
def test_fresh_gps_health_revocations_survive_stopped_fix_stream(app, flag):
    widget = AirframeStatusWidget()
    p = dict(packet(), observation_ids={kind: [0, 10.]
        for kind in ('HEARTBEAT', 'SYS_STATUS', 'GPS_RAW_INT')}, radio_observation_id=10.)
    complete_good_window(widget, p)
    for stamp in (21., 31., 41.):
        q = dict(packet(), observation_ids={'HEARTBEAT': [0, stamp],
            'SYS_STATUS': [0, stamp], 'GPS_RAW_INT': [0, 10.]}, radio_observation_id=stamp)
        q['gps']['age_sec'] = stamp-10.
        q['sensor_health']['components']['gps'][flag] = False
        widget.update_status(q, stamp, now=stamp)
        assert widget.states['gps']['state'] == ('fault' if flag == 'healthy' else 'unknown')
        assert 'SYS_STATUS' in widget.states['gps']['reason']
    widget.close()


def test_new_healthy_sys_status_does_not_recount_an_unchanged_gps_fix(app):
    widget = AirframeStatusWidget()
    widget.update_status(None, None, now=10.)
    p = dict(packet(), observation_ids={kind: [0, 19.9]
        for kind in ('HEARTBEAT', 'SYS_STATUS', 'GPS_RAW_INT')}, radio_observation_id=19.9)
    widget.update_status(p, 19.9, now=19.9)
    widget.update_status(p, 20.1, now=20.1)
    assert widget.states['gps']['state'] == 'ok'
    q = dict(packet(), observation_ids={'HEARTBEAT': [0, 21.],
        'SYS_STATUS': [0, 21.], 'GPS_RAW_INT': [0, 19.9]}, radio_observation_id=21.)
    q['gps']['age_sec'] = 1.1  # Still fresh, but not a new GPS observation.
    widget.update_status(q, 21., now=21.)
    widget.update_status(None, None, now=30.1)
    assert widget.states['imu']['state'] == 'ok'
    assert widget.states['gps']['state'] == 'unknown'
    widget.close()


@pytest.mark.parametrize('change', ['disabled', 'failed_RF', 'no_fix'])
def test_same_source_id_cannot_hide_new_explicit_revocation(app, change):
    widget = AirframeStatusWidget()
    p = dict(packet(), observation_ids={kind: [0, 10.]
        for kind in ('HEARTBEAT', 'SYS_STATUS', 'GPS_RAW_INT')}, radio_observation_id=10.)
    complete_good_window(widget, p)
    key = 'battery'
    if change == 'disabled': p['sensor_health']['components']['battery']['enabled'] = False
    if change == 'failed_RF':
        p.update(remote_bridge_state='fail', radio_session_confirmed=False)
        key = 'radio'
    if change == 'no_fix':
        p['gps'].update(valid=False, fix_type=1)
        key = 'gps'
    widget.update_status(p, 21., now=21.)
    assert widget.states[key]['state'] == ('unknown' if change == 'disabled' else 'fault')
    widget.close()


@pytest.mark.parametrize('change', ['stale_packet', 'future_packet', 'bad_time', 'stale_hb', 'no_nonce', 'fake_nonce', 'no_rx'])
def test_unknown_or_old_receipts_do_not_appear_healthy(change):
    p, stamp, now = packet(), 10., 10.1
    if change == 'stale_packet': now = 16.
    if change == 'future_packet': now = 9.
    if change == 'bad_time': stamp = math.nan
    if change == 'stale_hb': p['heartbeat_age_sec'] = 2.
    if change == 'no_nonce': p['radio_session_confirmed'] = False
    if change == 'fake_nonce': p['radio_session_confirmed'] = 1
    if change == 'no_rx': p['radio_rx_bytes'] = 0
    states = component_states(p, stamp, now=now)
    assert all(states[k]['state'] == 'unknown' for k in ('fc', 'battery', 'imu', 'gps', *PODS))


@pytest.mark.parametrize('key', ['gyro', 'accel', 'rc', 'battery', 'motor_outputs'])
def test_fault_requires_present_enabled_and_explicit_failed_health(key):
    p = packet()
    p['sensor_health']['components'][key]['healthy'] = False
    assert component_states(p, 10., now=10.1)[key]['state'] == 'fault'
    p['sensor_health']['components'][key]['enabled'] = False
    assert component_states(p, 10., now=10.1)[key]['state'] == 'unknown'
    p['sensor_health']['components'][key].update(enabled=True, present=False, healthy=True)
    assert component_states(p, 10., now=10.1)[key]['state'] == 'unknown'


def test_sensor_health_ages_independently_of_heartbeat():
    p = packet()
    p['sensor_health']['age_sec'] = 5.
    states = component_states(p, 10., now=10.1)
    assert states['fc']['state'] == 'ok'
    assert states['battery']['state'] == states['imu']['state'] == 'unknown'


def test_gps_no_fix_and_sensor_fault_override_healthy_bits_or_position():
    p = packet()
    p['gps'].update(valid=False, fix_type=1)
    assert component_states(p, 10., now=10.1)['gps']['state'] == 'fault'
    p['gps'].update(valid=True, fix_type=3)
    p['sensor_health']['components']['gps']['healthy'] = False
    assert component_states(p, 10., now=10.1)['gps']['state'] == 'fault'
    p['sensor_health']['components']['gps']['healthy'] = True
    p['gps']['age_sec'] = 3.
    assert component_states(p, 10., now=10.1)['gps']['state'] == 'unknown'


def test_execution_only_fields_never_fabricate_airframe_state():
    states = component_states(dict(phase='running', armed=True, position_valid=True), 10., now=10.1)
    assert all(value['state'] == 'unknown' for value in states.values())


@pytest.mark.parametrize('flag', ['present', 'enabled'])
def test_current_absent_or_disabled_gps_is_not_promoted_by_fix(flag):
    p = packet()
    p['sensor_health']['components']['gps'][flag] = False
    assert component_states(p, 10., now=10.1)['gps']['state'] == 'unknown'
    # Once the explicit health observation expires, a newer valid fix stands alone.
    p['sensor_health']['age_sec'] = 6.
    assert component_states(p, 10., now=10.1)['gps']['state'] == 'ok'


def test_explicit_rf_failure_overrides_a_previous_nonce_and_byte_counter():
    p = packet()
    p['remote_bridge_state'] = 'fail'
    states = component_states(p, 10., now=10.1)
    assert states['radio']['state'] == 'fault'
    assert states['pi']['state'] == states['fc']['state'] == 'unknown'
    assert states['imu']['state'] == 'unknown'


def test_fc_query_failure_does_not_claim_a_hardware_port_failure():
    p = packet()
    p.update(fc_port_state='fail', connected=False)
    states = component_states(p, 10., now=10.1)
    assert states['fc']['state'] == 'fault'
    assert states['fc']['text'] == '조회 실패'
    assert '원인 미확정' in states['fc']['reason']


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.mark.parametrize('size', [(250, 160), (500, 400), (800, 450), (800, 160)])
def test_real_user_stl_cached_once_and_no_timers(app, size):
    one = AirframeStatusWidget()
    two = AirframeStatusWidget()
    assert one.mesh_error is None
    assert one.image is two.image and not one.image.isNull()
    assert set(one.anchors) == set(PODS)
    p1, p2, p3, p4 = (one.anchors[key] for key in ('M1', 'M2', 'M3', 'M4'))
    assert p1[0] < p2[0] and p4[0] < p3[0] and p3[1] < p1[1]
    assert p1[1] == pytest.approx(p2[1]) and p3[1] == pytest.approx(p4[1])
    assert min(math.dist(a, b) for i, a in enumerate(one.anchors.values())
               for b in list(one.anchors.values())[i+1:]) > 150.
    assert not one.findChildren(QtCore.QTimer)
    one.resize(*size)
    one.update_status(packet(), 10., now=10.1)
    original = one.image
    one.show()
    app.processEvents()
    assert not one.grab().isNull()
    one.update_status(packet(), 10., now=16.)
    assert one.image is original
    assert all(value['state'] == 'unknown' for value in one.states.values())
    assert 'FC 모터 번호' in one.toolTip()
    assert '투시 배치 개략도' in one.toolTip()
    assert '40°' in one.toolTip()
    one.close()
    two.close()


def test_missing_assets_are_explicit_not_an_invented_airframe(app, tmp_path):
    widget = AirframeStatusWidget(mesh_dir=tmp_path)
    assert widget.image is None and widget.mesh_error
    assert '도면 없음' in widget.toolTip()
    widget.update_status(packet(), 10., live=False, now=10.1)
    assert all(value['state'] == 'unknown' for value in widget.states.values())
    widget.resize(250, 160)
    assert not widget.grab().isNull()
    widget.close()
