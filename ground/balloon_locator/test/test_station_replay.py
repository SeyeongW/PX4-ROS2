"""과거 집계로 만든 모의 관제 입력. 원본 시계열과 비행 명령은 사용하지 않는다."""
from collections import Counter
import io
import json
from pathlib import Path
import random

import pytest
from PyQt5 import QtWidgets

from balloon_locator import station_log_summary, station_status_ui as ui
from balloon_locator.station_live_status import FCStatus
from balloon_locator.stl_runtime import SIM_AIRFRAMES, sim_airframe
from test_station_live_status import M, estimator, heartbeat, odometry, packed, sys_status
from test_station_status_ui import home_packet, packet


@pytest.fixture
def panel():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    widget = ui.StationStatusPanel()
    yield widget
    widget.close()


def test_previous_fc_report_and_current_simulation_model(panel):
    path = Path(__file__).resolve().parents[1]/'config/stl_pacer_tailsitter.json'
    profile = json.loads(path.read_text())
    model = sim_airframe(dict(aircraft_type=profile['aircraft'], native_vtol=profile['native_vtol']))
    assert model == 'quadtailsitter' and profile['mass_kg'] == 2
    # 12월 7일 FC 보고. 숫자가 있더라도 무효였던 위치를 유효값으로 쓰지 않는다.
    p = dict(packet('telemetry'), mavtype='MAV_TYPE_VTOL_DUOROTOR', mode='LOITER',
             horizontal_valid=False, reset_changed=False, attitude=None,
             battery=dict(voltage_v=15.569, current_a=2.85, remaining_pct=70, age_sec=.1))
    p['position']['valid'] = False
    raw = panel.update_status(p, ui.time.monotonic())
    assert raw['position'] == raw['home_distance'] == '—'
    assert '15.6 V' in raw['battery'] and '2.85 A' in raw['battery']
    assert raw['airframe'] == '2로터 테일시터' and raw['airframe'] != SIM_AIRFRAMES[model]
    print(f"기종 불일치 확인 · 12월 7일 FC 보고 {raw['airframe']} / 모의 {SIM_AIRFRAMES[model]}")


@pytest.mark.parametrize('seed', [371, 372, 373])
def test_missing_gps_from_recorded_message_counts(panel, seed):
    # 12월 8일 12.02초의 수신 건수와 GPS 미감지만 실측 근거가 있다.
    # 도착 시각·추정기 유효성·자세 등은 합성한다. 패킷은 메모리에서만 해석한다.
    counts = dict(PING=24, HEARTBEAT=12, SYS_STATUS=12, ESTIMATOR_STATUS=12,
                  ATTITUDE=34, ODOMETRY=57, BATTERY_STATUS=6)
    rng = random.Random(seed)
    events = sorted(((i+rng.uniform(.1, .9))*12.02/n, kind, i)
                    for kind, n in counts.items() for i in range(n))
    state = FCStatus(1, 1)
    decoded = Counter()
    for t, kind, i in events:
        stamp = 1_000_000 + int(t*1e6)
        if kind == 'PING':
            msg = M.MAVLink_ping_message(stamp, i, 250, 196)
        elif kind == 'HEARTBEAT':
            msg = heartbeat()
        elif kind == 'SYS_STATUS':
            msg = sys_status()
        elif kind == 'ESTIMATOR_STATUS':
            msg = estimator(stamp=stamp, flags=0)
        elif kind == 'ATTITUDE':
            msg = M.MAVLink_attitude_message(stamp//1000, 0., 0., 0., 0., 0., 0.)
        elif kind == 'ODOMETRY':
            msg = odometry(stamp=stamp)
        else:
            msg = M.MAVLink_battery_status_message(0, 0, 0, 32767, [65535]*10, -1, -1, -1, -1)
        decoded.update(item.get_type() for item in state.feed(packed(msg), 100+t))
    # PING은 링크 응답이다. FC 상태 표본으로 중복 집계하지 않는다.
    assert decoded == {key: n for key, n in counts.items() if key != 'PING'}
    snap = state.snapshot(112.02, None)
    assert snap['tx_bytes'] == 0 and snap['connected'] and snap['attitude']
    assert snap['gps'] is None and snap['global_position'] is None
    assert snap['home_relative']['valid'] is False
    # 7일의 형식 보고를 8일에 그대로 대입하지 않는다.
    p = dict(packet('telemetry'), **snap)
    p.update(mavtype=None, mode=None, armed=None, ssh_state='disabled', radio_session_age_sec=.1)
    raw = panel.update_status(p, ui.time.monotonic())
    assert raw['airframe'] == '미확인' and raw['attitude'] != '—'
    assert raw['position'] == raw['home_distance'] == raw['home_altitude'] == '—'
    assert 'FC 미감지' in panel.values['gps'].text()
    print(f"시드 {seed} · FC 상태 {sum(decoded.values())}건 / PING 입력 {counts['PING']}건 · GPS 미감지 · 홈 미확인")


def test_same_session_recovers_link_before_gps_and_home(panel, monkeypatch):
    now = [10.]
    monkeypatch.setattr(ui.time, 'monotonic', lambda: now[0])
    full = home_packet()
    full.update(packet('telemetry'), ssh_state='disabled', radio_session_age_sec=.1)
    first = panel.update_status(full, now[0])
    assert '위성 12' in first['gps'] and first['home_distance'] == '24.6 m'
    now[0] += 6
    gap = panel.update_status(full, 10.)
    assert gap['airframe'] == gap['home_distance'] == '—'
    assert '위성 12' not in panel.values['gps'].text()
    now[0] += 1
    link = dict(packet('telemetry'), ssh_state='disabled', radio_session_age_sec=.1,
                attitude=None, position=None, battery=None, horizontal_valid=False,
                sensor_health=dict(age_sec=.1, components=dict(gps=dict(present=False, enabled=False))))
    partial = panel.update_status(link, now[0])
    assert partial['fc'].startswith('연결') and partial['home_distance'] == '—'
    assert 'FC 미감지' in panel.values['gps'].text()
    assert panel.values['home_distance'].property('observationHeld')
    now[0] += 1
    full['gps']['satellites'] = 9
    full['home_relative']['horizontal_distance_m'] = 11.
    restored = panel.update_status(full, now[0])
    assert '위성 9' in panel.values['gps'].text()
    assert restored['home_distance'] == panel.values['home_distance'].text() == '11.0 m'
    assert not panel.values['home_distance'].property('observationHeld')
    print('재연결 확인 · 6초 공백 → FC만 복구 → 새 GPS·홈 보고')


def test_pause_and_rewind_keep_only_the_latest_simulation_segment():
    rows = []
    for i, stamp in enumerate((90., 91., 91., 91., 0., 0., 1.)):
        status = dict(simulation_only=True, stamp=stamp)
        if stamp == 91.:
            status.update(return_landed_at_home=True, phase='aborted')
        rows.append(json.dumps(dict(topic='/jol/static_flight/status', data=status,
                                    sim_stamp=stamp, monotonic_ns=i*10**9)))
    counts = station_log_summary.scan(io.BytesIO('\n'.join(rows).encode()))
    assert counts['시뮬 시각 역행'] == 1 and counts['발행 시각 반복'] == 3
    assert counts['중단 보고'] == counts['착륙 위치 표본', '출발점'] == 1
    assert counts['마지막 구간 중단 보고'] == 0
    assert counts['마지막 구간 착륙', '미확인'] == 1
    print('시뮬 시계 확인 · 같은 시각 반복 3회 · 역행 1회 · 새 구간 착륙 위치 미확인')
