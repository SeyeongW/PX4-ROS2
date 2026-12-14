"""저장된 관제 상태의 비식별 집계 검사."""
import io
import gzip
import json
from pathlib import Path
import runpy

import pytest

from balloon_locator import station_log_summary as summary


def row(data, topic='local/fc_status'):
    return (json.dumps(dict(topic=topic, data=data))+'\n').encode()


def marker(revision='field_test_01', size=41):
    mission = dict(calibration_revision='cal-test', field_profile_revision=revision,
                   path=dict(samples=[{}]*size))
    return row(dict(mission=mission), '/balloon/usb_status')


def test_monitor_and_nested_status_do_not_merge_missing_or_false_values():
    data = row(None) + row({}) + row(dict(gps=None))
    for valid in [True, False, 0, None, 'true']:
        data += row(dict(gps=dict(valid=valid)))
    for outer in [None, {}, dict(fc_status=None), dict(fc_status=dict(gps=dict(valid=False)))]:
        data += row(outer, 'local/execution_status')
    counts = summary.scan(io.BytesIO(data))
    assert counts['행'] == 12
    assert counts['일반', 'data=null'] == counts['일반', 'GPS 누락'] == counts['일반', 'GPS=null'] == 1
    assert counts['일반', 'GPS 유효'] == counts['일반', 'GPS 무효'] == 1
    assert counts['일반', '유효성 미상'] == 3
    assert counts['중첩', 'data=null'] == counts['중첩', 'FC 누락'] == counts['중첩', 'FC=null'] == 1
    assert counts['중첩', 'GPS 무효'] == 1 and counts['중첩', 'GPS 유효'] == 0
    assert not counts['구조 오류']


def test_reported_types_are_counted_by_session_independently_of_gps(tmp_path, capsys):
    old = dict(connected=True, heartbeat_age_sec=.1, mavtype='MAV_TYPE_VTOL_QUADROTOR')
    new = dict(old, mavtype='MAV_TYPE_VTOL_TAILSITTER_QUADROTOR', gps=None)
    nested = 'local/execution_status'
    one, two = tmp_path/'a', tmp_path/'b'
    one.write_bytes(row(old) * 3 + row(dict(fc_status=new), nested))
    two.write_bytes(row(old) + row(dict(fc_status=dict(old, mavtype='MAV_TYPE_QUADROTOR')), nested))
    assert summary.main([str(one), str(two)]) == 0
    text = capsys.readouterr().out
    assert 'FC 보고 기종' in text and '4로터 테일시터 1개' in text and '혼재 1개' in text
    assert '일반 기종 기록 4행' in text and '중첩 기종 기록 2행' in text


@pytest.mark.parametrize('override', [
    dict(mavtype=['private']), dict(mavtype='MAV_TYPE_PRIVATE'), dict(connected=False),
    dict(heartbeat_age_sec=True), dict(heartbeat_age_sec=2.1), dict(heartbeat_age_sec=None),
])
def test_field_reference_is_never_an_fc_report(tmp_path, capsys, override):
    data = dict(connected=True, heartbeat_age_sec=.1, mavtype='MAV_TYPE_QUADROTOR')
    path = tmp_path/'telemetry.jsonl'
    path.write_bytes(row(dict(data, **override)))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(context=dict(
        station_mode='usb', run_kind='unverified', expected_airframe='quadtailsitter'))))
    (tmp_path/'events.jsonl').touch()
    (tmp_path/'selected_target.csv').write_text('mode,coordinate_valid\nusb,False\n')
    assert summary.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '출처 미확정' in out and '기준 기종  4로터 테일시터 1개' in out
    assert 'FC 보고 기종  미확인 1개' in out and 'private' not in out.lower()


def test_native_simulation_context_does_not_require_sensor_sim_csv(tmp_path, capsys):
    path = tmp_path/'telemetry.jsonl'
    path.write_bytes(row(None))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(context=dict(
        run_kind='simulation', sim_airframe='quadtailsitter'))))
    (tmp_path/'events.jsonl').touch()
    (tmp_path/'selected_target.csv').write_text('mode,coordinate_valid\nstatic_flight,\n')
    assert summary.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '모의 모드 1개' in out and '모의 기종  4로터 테일시터 1개' in out
    assert 'FC 보고 기종  미확인 1개' in out and '모드 불일치' not in out


def test_static_simulation_status_mixed_with_usb_context_is_not_field_evidence(tmp_path, capsys):
    path = tmp_path/'telemetry.jsonl'
    path.write_bytes(row(dict(aircraft_type='stl_pacer_quad', simulation_only=True,
                              native_vtol=False), '/jol/static_flight/status'))
    (tmp_path/'manifest.json').write_text(json.dumps(dict(context=dict(
        station_mode='usb', expected_airframe='quadtailsitter'))))
    (tmp_path/'events.jsonl').touch()
    (tmp_path/'selected_target.csv').write_text('mode,coordinate_valid\nusb,False\n')
    assert summary.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '표식 혼재 1개' in out and '기준 기종  4로터 테일시터 1개' in out
    assert '모의 기종  일반 멀티콥터 1개' in out and 'FC 보고 기종  미확인 1개' in out


def test_simulation_status_cannot_be_confused_with_a_field_report(tmp_path, capsys):
    status = dict(aircraft_type='stl_pacer_quad', simulation_only=True, native_vtol=True)
    path = tmp_path/'one'
    topic = '/jol/static_flight/status'
    path.write_bytes(row(status, topic) + row(dict(status, native_vtol=False), topic))
    assert summary.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '모의 모드 1개' in out and '모의 기종  혼재 1개' in out
    assert 'FC 보고 기종  미확인 1개' in out
    path.write_bytes(row(dict(status, native_vtol=1), topic))
    assert summary.main([str(path)]) == 0
    assert '모의 기종  미확인 1개' in capsys.readouterr().out
    path.write_bytes(row(dict(status, simulation_only=False), topic))
    assert summary.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '출처 미확정' in out and '4로터 테일시터' not in out


def test_aborts_and_reported_home_landing_are_distinct_per_session(tmp_path, capsys):
    topic = '/jol/static_flight/status'
    def status(**fields):
        return row(dict(simulation_only=True, **fields), topic)

    abort = status(phase='aborted', armed=False, return_home_reached=False)
    arrived = status(phase='arrived', return_home_reached=True)
    home = status(return_landed_at_home=True)
    away = status(return_landed_at_home=False)
    cases = [abort*4, arrived, home*2, away*3, home + away, abort + home,
             status(return_landed_at_home=1), status(return_landed_at_home='false')]
    paths = []
    for i, data in enumerate(cases):
        path = tmp_path / str(i)
        path.write_bytes(data)
        paths.append(str(path))
    assert summary.main(paths) == 0
    text = capsys.readouterr().out
    assert '모의 비행 상태 8개 · 중단 보고 2개' in text
    assert '착륙 위치 보고  출발점 2개 · 그 외 1개 · 혼재 1개 · 미확인 4개' in text
    assert '귀환 성공' not in text


def sim_row(clock, published, **fields):
    status = dict(simulation_only=True, stamp=published, aircraft_type='stl_pacer_quad', **fields)
    return (json.dumps(dict(topic='/jol/static_flight/status', sim_stamp=clock, data=status))+'\n').encode()


def test_return_failure_and_unknown_landing_are_independent_per_file_and_segment(tmp_path, capsys):
    rejected = 'user_abort; return_rejected_emergency_local_landing'
    refusal = sim_row(8, 8, phase='autopilot_landing', reason=rejected)
    emergency = sim_row(2, 2, phase='aborted', return_stage='failed_emergency_landing')
    unknown = sim_row(1, 1, phase='aborted', return_stage='landing_position_unknown', return_landed_at_home=None)
    away = sim_row(3, 3, phase='aborted', return_stage='landed_away_from_takeoff', return_landed_at_home=False)
    other = sim_row(4, 4, phase='aborted', reason=rejected+'_other')
    paths = []
    for i, content in enumerate((refusal*3 + unknown*2, emergency*2, away, other)):
        path = tmp_path / str(i)
        path.write_bytes(content)
        paths.append(str(path))
    assert summary.main(paths) == 0
    text = capsys.readouterr().out
    assert '귀환 실패 3개 · 그중 요청 거부 1개 · 착륙 위치 미확인 보고 1개' in text
    assert '마지막 구간 귀환 실패 0개 · 그중 요청 거부 0개 · 착륙 위치 미확인 보고 1개' in text
    assert '착륙 위치 보고  출발점 0개 · 그 외 1개 · 혼재 0개 · 미확인 3개' in text
    assert '귀환 성공' not in text


def test_sim_clock_boundaries_include_interleaved_topics_and_keep_file_evidence(tmp_path, capsys):
    path = tmp_path/'session.gz'
    other = b'{"topic":"/other","sim_stamp":0,"data":{}}\n'
    first = sim_row(91, 91, native_vtol=False, phase='aborted', return_landed_at_home=True)
    middle = sim_row(6, 6, native_vtol=False, return_landed_at_home=False)
    final = sim_row(9, 9, native_vtol=True)
    path.write_bytes(gzip.compress(first + other + middle + other + final))
    assert summary.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert '모의 기종  혼재 1개' in out and '그 외 0개 · 혼재 1개' in out
    assert '시뮬 시각 역행 2회 · 해당 파일 1개' in out
    assert '마지막 구간 기종  4로터 테일시터 1개' in out
    assert '마지막 구간 중단 보고 0개' in out
    assert '마지막 구간 착륙  미확인 1개' in out


def test_publisher_reordering_alone_is_not_a_world_reset():
    rows = sim_row(2, 2) + sim_row(2.1, 1) + sim_row(2.2, 2)
    rows += sim_row(None, None) + sim_row(True, True) + sim_row(-1, -1)
    counts = summary.scan(io.BytesIO(rows))
    assert counts['시뮬 시각 역행'] == counts['역행 파일'] == 0
    assert counts['발행 시각 역행'] == counts['발행 시각 반복'] == 1
    assert counts['모의 시각 미상'] == 3


@pytest.mark.parametrize('clock', [0., .29, 1., 2., 10., 100.])
def test_segment_accepts_exactly_50ms_but_not_one_nanosecond_more(clock):
    accepted = sim_row(clock, round(clock+.05, 9), return_landed_at_home=True)
    rejected = sim_row(clock, round(clock+.050000001, 9), phase='aborted')
    counts = summary.scan(io.BytesIO(sim_row(150., 150.) + accepted + rejected))
    assert counts['발행 시각 선행'] == 1
    assert counts['마지막 구간 착륙', '출발점'] == 1
    assert not counts['마지막 구간 중단 보고']


def test_oversized_integer_timestamps_do_not_interrupt_or_reset_the_log():
    rows = sim_row(10**400, 1.) + sim_row(2., 10**400) + sim_row(3., 3.) * 2
    counts = summary.scan(io.BytesIO(rows))
    assert counts['모의 시각 미상'] == 2
    assert counts['시뮬 시각 역행'] == 0
    assert counts['발행 시각 반복'] == 1


def test_oversized_integer_coordinates_are_excluded_without_losing_next_row():
    rows = b''.join(row(dict(valid=True, ned=[x, 0, 1]), '/balloon/status')
                    for x in (-10**400, 10**400, 2.5))
    counts = summary.scan(io.BytesIO(rows))
    assert counts['NED 상태'] == 3
    assert counts['NED 유효 표시'] == 1


def test_event_clock_check_is_per_file_and_does_not_infer_missing_boundaries(tmp_path, capsys):
    paths = []
    event = dict(action='clock_reset', phase='observed', method='ros_clock',
                 previous_stamp=2., current_stamp=0.)
    for name, clocks in [('skipped', (2., 2.1)), ('match', (2., 0.)),
                         ('partial', (2., 0., 1., 0.))]:
        folder = tmp_path/name
        folder.mkdir()
        path = folder/'telemetry.jsonl'
        path.write_bytes(b''.join(sim_row(t, t, native_vtol=True) for t in clocks))
        events = [event, dict(event, phase='requested'), dict(event, method='other')]
        (folder/'events.jsonl').write_text(''.join(json.dumps(item)+'\n' for item in events))
        paths.append(str(path))
    assert summary.main(paths) == 0
    out = capsys.readouterr().out
    # 합계가 같아도 파일별로는 두 곳에서 서로 어긋난다.
    assert '시뮬 시각 역행 3회 · 해당 파일 2개' in out
    assert '시계 초기화 이벤트 3건 · 시각 역행 횟수 불일치 2개' in out
    assert '마지막 구간 기종  4로터 테일시터 1개' in out


def test_clock_comparison_excludes_sessions_without_a_sim_status(tmp_path, capsys):
    event = dict(action='clock_reset', phase='observed', method='ros_clock',
                 previous_stamp=2., current_stamp=0.)
    paths = []
    for name, data in [('sim', sim_row(2., 2.) + sim_row(0., 0.)),
                       ('other', row({}, '/other'))]:
        folder = tmp_path/name
        folder.mkdir()
        path = folder/'telemetry.jsonl'
        path.write_bytes(data)
        (folder/'manifest.json').write_text('{"context":{"station_mode":"sensor-sim"}}')
        (folder/'selected_target.csv').write_text('mode,coordinate_valid\n')
        (folder/'events.jsonl').write_text(json.dumps(event)+'\n')
        paths.append(str(path))
    assert summary.main(paths) == 0
    out = capsys.readouterr().out
    assert '시계 초기화 이벤트 1건 · 시각 역행 횟수 불일치 0개' in out
    assert '이벤트 2건' in out and '구간 집계 파일 1개' in out
    plain = tmp_path/'plain.jsonl'
    plain.write_bytes(sim_row(3., 3.) + sim_row(0., 0.))
    assert summary.main([*paths, str(plain)]) == 0
    out = capsys.readouterr().out
    assert '시뮬 시각 역행 2회' in out and '구간 집계 파일 2개' in out
    assert '시계 대조 가능 파일 1개 · 해당 파일 역행 1회' in out


def test_legacy_clock_event_is_count_only_and_contradiction_blocks_segment(tmp_path, capsys):
    log = tmp_path/'telemetry.jsonl'
    log.write_bytes(sim_row(2., 2.) + sim_row(0., 0., return_landed_at_home=True))
    event = dict(action='clock_reset', phase='observed', method='ros_clock')
    events = tmp_path/'events.jsonl'
    events.write_text(json.dumps(event)+'\n')
    assert summary.main([str(log)]) == 0
    text = capsys.readouterr().out
    assert '시각 미기록 1건' in text and '횟수만 대조' in text
    assert '마지막 구간 착륙  출발점 1개' in text
    events.write_text(json.dumps(event)+'\n'+json.dumps(dict(event, previous_stamp=1, current_stamp=2)))
    assert summary.main([str(log)]) == 1
    text = capsys.readouterr().out
    assert '시계 초기화 시각 오류 1건' in text and '마지막 구간 착륙' not in text
    assert '착륙 위치 보고  출발점 1개' in text


def test_segment_ignores_future_packets_and_counts_new_reports_only_once():
    past = sim_row(90, 90, native_vtol=True, return_landed_at_home=True)
    delayed = sim_row(0, 90, native_vtol=True, return_landed_at_home=True)
    no_time = sim_row(None, 1, native_vtol=True, return_landed_at_home=True)
    current = sim_row(1, 1, native_vtol=False, return_landed_at_home=False, phase='aborted')
    counts = summary.scan(io.BytesIO(past + delayed + no_time + current*3))
    assert counts['마지막 구간 착륙', '그 외'] == 1
    assert counts['마지막 구간 중단 보고'] == counts['역행 파일'] == 1
    assert counts['마지막 구간 기종', '일반 멀티콥터'] == 1
    assert counts['발행 시각 선행'] == 1


def test_return_fields_from_unidentified_input_are_not_simulation_evidence(tmp_path, capsys):
    path = tmp_path/'input'
    path.write_bytes(row(dict(phase='aborted', return_landed_at_home=True), '/jol/static_flight/status'))
    assert summary.main([str(path)]) == 0
    assert '착륙 위치 보고' not in capsys.readouterr().out


@pytest.fixture
def flight_plot():
    return runpy.run_path(str(Path(__file__).resolve().parents[2]/'tools/plot_flight_data.py'))


def test_flight_plot_preserves_missing_commands_and_uses_horizontal_speed(flight_plot):
    import numpy as np

    rows = [
        dict(own_stamp=1., velocity=[0., 1., 0.], desired_velocity=[0., 0., 0.]),
        dict(own_stamp=1.1, velocity=[0., 0., 3.], desired_velocity=None),
        dict(own_stamp=1.2, velocity=[.3, .4, 4.]),
        dict(own_stamp=1.3, velocity=[1., 0., 3.], desired_velocity=[3., 4., 0.]),
    ]
    data = flight_plot['extract_arrays'](rows)
    np.testing.assert_allclose(data['des_speed'], [0., np.nan, np.nan, 5.])
    assert np.isnan(data['des_vel'][1:3]).all()
    assert data['speed'][1] == 3. and np.isnan(data['heading']).all()
    np.testing.assert_allclose(data['velocity_heading'], [90., np.nan, np.nan, 0.])


def test_flight_plot_keeps_missing_samples_and_separate_feedback_times(flight_plot):
    import numpy as np

    q = [0., 0., 0., 1.]
    rows = [
        dict(stamp=5.05, own_stamp=5., controller_stamp=4.99,
             attitude_quaternion_world=q, tracking_error_m=.2),
        dict(stamp=5.15, own_stamp=5.1, controller_stamp=5.08, tracking_error_m=None),
        dict(stamp=5.25, own_stamp=5.2, controller_stamp=5.21,
             attitude_quaternion_world=q, tracking_error_m=0.),
        dict(stamp=8., attitude_quaternion_world=q, tracking_error_m=.3),
    ]
    data = flight_plot['extract_arrays'](rows)
    np.testing.assert_allclose(data['t'], [5., 5.1, 5.2, 8.])
    np.testing.assert_allclose(data['heading_t'], [4.99, 5.08, 5.21, 8.])
    for clock, key, expected in [('t', 'err', [.2, np.nan, 0., np.nan, .3]),
                                 ('heading_t', 'heading', [0., np.nan, 0., np.nan, 0.])]:
        times, values = flight_plot['plot_series'](data[clock], data[key])
        np.testing.assert_allclose(values, expected)
        assert np.isnan(times[3]) and len(data[key]) == len(rows)


def test_flight_plot_breaks_on_clock_reset_but_keeps_one_second_intervals(flight_plot):
    import numpy as np

    times, values = flight_plot['plot_series'](np.array([7., 8., 1.]), np.array([3., 2., 1.]))
    np.testing.assert_allclose(times, [7., 8., np.nan, 1.])
    np.testing.assert_allclose(values, [3., 2., np.nan, 1.])


def test_flight_plot_breaks_feedback_gaps_without_dropping_raw_rows(flight_plot):
    import numpy as np

    stamps = np.array([54.673, 54.673, 55.041, 55.291])
    positions = np.arange(12., dtype=float).reshape(4, 3)
    times, values = flight_plot['plot_series'](stamps, positions, max_gap_s=.2)
    np.testing.assert_allclose(times, [54.673, 54.673, np.nan, 55.041, np.nan, 55.291])
    assert np.isnan(values[[2,4]]).all()
    np.testing.assert_equal(values[[0,1,3,5]], positions)
    heading_t, _ = flight_plot['plot_series'](stamps, positions[:,0], angular=True, max_gap_s=.3)
    np.testing.assert_allclose(heading_t, [54.673, 54.673, np.nan, 55.041, 55.291])


def test_flight_plot_keeps_path_and_reference_distances_separate(flight_plot):
    import numpy as np

    rows = [dict(own_stamp=1., tracking_error_m=4.3, path_cross_track_error_m=1.8),
            dict(own_stamp=2., tracking_error_m=0., path_cross_track_error_m=None),
            dict(own_stamp=3.)]
    data = flight_plot['extract_arrays'](rows)
    np.testing.assert_allclose(data['err'], [4.3, 0., np.nan])
    np.testing.assert_allclose(data['cross_track'], [1.8, np.nan, np.nan])
    for field in ('tracking_error_m', 'path_cross_track_error_m'):
        for bad in (-1., False, '0', np.inf):
            with pytest.raises(ValueError, match=field):
                flight_plot['extract_arrays']([{'own_stamp': 1., field: bad}])


def test_flight_plot_separates_angle_wrap_without_discarding_rows(flight_plot):
    import numpy as np
    t = np.array([0., .1, .2, .3])
    yaw = np.array([170., 179., -179., -165.])
    times, values = flight_plot['plot_series'](t, yaw, angular=True)
    np.testing.assert_allclose(times, [0., .1, np.nan, .2, .3])
    np.testing.assert_allclose(values, [170., 179., np.nan, -179., -165.])
    np.testing.assert_allclose(flight_plot['plot_series'](t, yaw)[1], yaw)


def test_flight_plot_no_telemetry_writes_nothing(flight_plot, tmp_path):
    (tmp_path/'plan.json').write_text('{}')
    (tmp_path/'telemetry.jsonl').touch()
    out = tmp_path/'output'
    with pytest.raises(SystemExit) as error:
        flight_plot['main'](['--mission', str(tmp_path), '--output', str(out)])
    assert error.value.code == 2 and not out.exists()


def test_flight_plot_shows_only_enabled_return_axes_on_their_own_clock(flight_plot):
    import numpy as np

    rows = [dict(own_stamp=1., stamp=1.04, desired_velocity=[3.,4.,0.])]
    for i, mask in enumerate((2048, 2335, 2552)):
        rows.append(dict(phase='autopilot_landing', stamp=2.04+i, own_stamp=2.+i,
                         return_setpoint_stamp=2.02+i, return_setpoint_type_mask=mask,
                         desired_position=[1.,2.,3.], desired_velocity=[3.,4.,0.],
                         desired_acceleration=[0.,0.,0.]))
    rows.append(dict(phase='autopilot_landing', stamp=5.04, own_stamp=5., return_setpoint_stamp=None))
    data = flight_plot['extract_arrays'](rows)
    np.testing.assert_allclose(data['desired_t'], [1.04, 2.02, 3.02, 4.02, np.nan])
    np.testing.assert_allclose(data['t'], [1., 2., 3., 4., 5.])
    np.testing.assert_allclose(data['des_speed'], [5., 5., np.nan, np.nan, np.nan])
    np.testing.assert_allclose(data['des_vel'][2], [np.nan, np.nan, 0.])
    np.testing.assert_allclose(data['des_acc'][2], [0., 0., np.nan])
    np.testing.assert_allclose(data['des_pos'][3], [1., 2., 3.])
    assert np.isnan(data['des_pos'][2]).all()
    assert rows[2]['desired_velocity'] == [3., 4., 0.]


def test_mission_summary_preserves_aborted_false_and_missing_report(tmp_path, flight_plot):
    (tmp_path/'plan.json').write_text('{}')
    (tmp_path/'telemetry.jsonl').touch()

    def fields():
        return flight_plot['report_fields'](flight_plot['load_mission'](tmp_path)[-1])

    missing = fields()
    assert not missing['report_present'] and missing['return_home_reached'] is None
    report = tmp_path/'report.json'
    report.write_text(json.dumps(dict(phase='aborted', reason='timeout',
                                      return_home_reached=False, return_landed_at_home='false')))
    data = fields()
    assert data['report_present'] and data['report_phase'] == 'aborted'
    assert data['report_reason'] == 'timeout' and data['report_outcome'] is None
    assert data['return_home_reached'] is False and data['return_landed_at_home'] is None
    report.write_text('null')
    with pytest.raises(ValueError, match='report.json'):
        fields()


def test_truncated_malformed_and_oversize_lines_recover(monkeypatch):
    monkeypatch.setattr(summary, 'MAX_LINE', 128)
    data = (b'{"bad":\n\xff\nNaN\n[]\n{}\n' + row(dict(gps=5)) +
            row(dict(gps=None, speed=float('inf'))) + b'\xef\xbb\xbf' + row(None) +
            b'x'*530+b'\n' + row(dict(gps=dict(valid=True))).rstrip())
    counts = summary.scan(io.BytesIO(data))
    assert counts['행'] == 10
    assert counts['JSON 오류'] == 5 and counts['구조 오류'] == 3
    assert counts['길이 초과'] == 1 and counts['일반', 'GPS 유효'] == 1


def test_event_and_telemetry_reject_the_same_nonfinite_rows(tmp_path):
    log = tmp_path/'telemetry.jsonl'
    invalid = b''.join(
        b'{"topic":"local/fc_status","action":"recording","phase":"stop","data":{"x":'
        + token + b'}}\n' for token in (b'NaN', b'Infinity', b'-Infinity'))
    start = b'{"topic":"local/fc_status","action":"recording","phase":"start","data":{}}\n'
    final = b'{"topic":"local/fc_status","action":"note","data":{"x":"NaN"}}'
    records = start + invalid + final
    log.write_bytes(records)
    (tmp_path/'events.jsonl').write_bytes(records)
    counts = summary._read_session(log)
    assert counts['동반 오류'] == counts['JSON 오류'] == 3
    assert counts['이벤트'] == counts['일반', 'GPS 누락'] == 2
    assert counts['기록 종료 미확인'] == 1


def test_same_row_marker_groups_earlier_rows_and_never_prints_contents(tmp_path, capsys):
    first = tmp_path/'private-a'
    second = tmp_path/'private-b'
    first.write_bytes(row(dict(gps=None)) + marker() + marker())
    second.write_bytes(marker('other') + marker(size=40) + row(dict(gps=dict(valid=False, name='private'))))
    assert summary.main([str(first), str(second)]) == 0
    text = capsys.readouterr().out
    assert 'private' not in text and 'cal-test' not in text
    marked, unknown = text.split('출처 미확정')
    assert '모의 표식 일치 1개' in marked and 'GPS=null 1' in marked
    assert 'GPS 무효 1' in unknown and 'GPS=null 0' in unknown


def test_unreadable_file_and_damaged_rows_have_nonzero_exit(tmp_path, capsys):
    bad = tmp_path/'private'
    bad.write_bytes(b'private\n')
    assert summary.main([str(bad), str(tmp_path/'private-missing')]) == 1
    text = capsys.readouterr().out
    assert '읽기 실패 1개' in text and 'JSON 오류 1' in text and 'private' not in text


def test_empty_files_are_visible_even_alongside_valid_reports(tmp_path, capsys):
    good, empty, zipped = (tmp_path/name for name in ('one.jsonl', 'blank.jsonl', 'blank.jsonl.gz'))
    good.write_bytes(row({}))
    empty.write_bytes(b'')
    zipped.write_bytes(gzip.compress(b''))
    assert summary.main([str(empty)]) == 1
    assert '빈 기록 1개' in capsys.readouterr().out
    assert summary.main([str(good), str(empty), str(zipped)]) == 1
    text = capsys.readouterr().out
    assert '전체 1행' in text and '빈 기록 2개' in text


def test_companions_archives_and_duplicate_session_without_identifying_contents(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HOME', str(tmp_path))
    d = tmp_path/'Videos/balloon-station/private'
    d.mkdir(parents=True)
    log = d/'telemetry.jsonl.gz'
    status = dict(coordinate_valid=True)
    data = (row(status, '/balloon/usb_status')
            + row(dict(status, optical_xyz_m=[0., 1., 2.]), '/balloon/usb_status')
            + row(dict(valid=True, ned=[0., 2., -1.]), '/balloon/status')
            + row(None, 'local/rtl_status')
            + b'{"topic":"/balloon/usb_status","data":{},"snapshot_at_launch":true}\n')
    log.write_bytes(gzip.compress(data))
    (d/'manifest.json').write_text(json.dumps(dict(telemetry_topics={'a':'/balloon/usb_status', 'b':'/balloon/status'},
        context=dict(station_mode='sensor-sim'), recording_id='private')))
    (d/'events.jsonl').write_text('{"action":"private"}\n')
    (d/'selected_target.csv').write_text('mode,coordinate_valid\nsensor-sim,False\n')
    assert summary.main([]) == 0
    text = capsys.readouterr().out
    assert '모의 모드 1개' in text and '전체 5행' in text and '미선언 행 1' in text
    assert '검출 모델 해시 0' in text
    assert '광학 좌표 결손 1행' in text and '별도 스냅샷 1행' in text and 'NED 상태 1행' in text
    assert '좌표 무효 1' in text and '이벤트 1건' in text and 'private' not in text
    (d/'telemetry.jsonl').write_bytes(data)
    assert summary.main([]) == 0 and capsys.readouterr().out == text
    manifest = json.loads((d/'manifest.json').read_text())
    manifest['telemetry_file'] = 'telemetry.jsonl.gz'
    (d/'manifest.json').write_text(json.dumps(manifest))
    (d/'telemetry.jsonl').write_bytes(b'partial')
    assert summary.main([]) == 0 and capsys.readouterr().out == text
    assert summary.main([str(d/'telemetry.jsonl')]) == 1


@pytest.mark.parametrize('declared', ['telemetry.jsonl.gz', '../private', '', None, ['telemetry.jsonl']])
def test_auto_requires_manifest_log_but_explicit_recovery_is_allowed(tmp_path, monkeypatch, capsys, declared):
    monkeypatch.setenv('HOME', str(tmp_path))
    folder = tmp_path/'Videos/balloon-station/session'
    folder.mkdir(parents=True)
    (folder/'manifest.json').write_text(json.dumps(dict(telemetry_file=declared)))
    (folder/'events.jsonl').write_text('')
    (folder/'selected_target.csv').write_text('mode,coordinate_valid\n')
    plain = folder/'telemetry.jsonl'
    plain.write_bytes(row(dict(gps=dict(valid=True))))
    if declared != 'telemetry.jsonl.gz':
        (folder/'telemetry.jsonl.gz').write_bytes(gzip.compress(row({})))
    assert summary.main([]) == 1
    text = capsys.readouterr().out
    assert '읽기 실패 1개' in text and '전체 0행' in text and 'private' not in text
    assert summary.main([str(plain)]) == 0
    assert 'GPS 유효 1' in capsys.readouterr().out


def test_legacy_session_can_still_use_archive_when_plain_log_is_empty(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HOME', str(tmp_path))
    folder = tmp_path/'Videos/balloon-station/session'
    folder.mkdir(parents=True)
    (folder/'manifest.json').write_text('{}')
    (folder/'events.jsonl').write_text('')
    (folder/'selected_target.csv').write_text('mode,coordinate_valid\n')
    (folder/'telemetry.jsonl').touch()
    (folder/'telemetry.jsonl.gz').write_bytes(gzip.compress(row({})))
    assert summary.main([]) == 0
    assert '읽은 파일 1개 · 읽기 실패 0개 · 전체 1행' in capsys.readouterr().out


def test_sim_session_does_not_merge_with_usb_marker_or_mismatched_csv(tmp_path, capsys):
    path = tmp_path/'telemetry.jsonl'
    (tmp_path/'manifest.json').write_text(json.dumps(dict(context=dict(station_mode='sensor-sim'))))
    (tmp_path/'events.jsonl').write_text('')
    coords = tmp_path/'selected_target.csv'
    coords.write_text('mode,coordinate_valid,optical_x_m,optical_y_m,optical_z_m\nusb,True,1,2,3\n')
    path.write_bytes(row({}))
    assert summary.main([str(path)]) == 1
    text = capsys.readouterr().out
    assert '표식 혼재 1개' in text and '모드 불일치 1' in text
    assert '좌표 유효 0' in text and '좌표 미상 1' in text
    coords.write_text('mode,coordinate_valid\nsensor-sim,False\n')
    snapshot = dict(json.loads(marker()), snapshot_at_launch=True)
    path.write_text(json.dumps(snapshot)+'\n')
    assert summary.main([str(path)]) == 0
    text = capsys.readouterr().out
    assert '표식 혼재 1개' in text and '모의 표식 일치' not in text


@pytest.mark.parametrize('damage', ['crc', 'truncated'])
def test_damaged_archive_keeps_last_segment(tmp_path, capsys, damage):
    log = tmp_path/'mock.jsonl.gz'
    first = sim_row(10, 10, native_vtol=False, phase='aborted')
    final = sim_row(1, 1, native_vtol=True, return_landed_at_home=True)
    archive = bytearray(gzip.compress(first + final))
    if damage == 'crc':
        archive[-8] ^= 1
    else:
        del archive[-4:]
    log.write_bytes(archive)
    assert summary.main([str(log)]) == 1
    text = capsys.readouterr().out
    assert '압축 검증 실패 1개' in text and '전체 2행' in text
    assert '마지막 구간 기종  4로터 테일시터 1개' in text
    assert '마지막 구간 착륙  출발점 1개' in text


@pytest.mark.parametrize('prefix', [b'', row(None)])
def test_truncated_archive_counts_confirmed_oversize_line(tmp_path, monkeypatch, prefix):
    monkeypatch.setattr(summary, 'MAX_LINE', 128)
    log = tmp_path/'mock.jsonl.gz'
    log.write_bytes(gzip.compress(prefix + b'x'*145)[:-4])
    counts = summary._read_session(log)
    assert counts['행'] == (2 if prefix else 1)
    assert counts['길이 초과'] == counts['압축 검증 실패'] == 1


def test_bad_archive_or_manifest_is_not_silent(tmp_path, capsys):
    log = tmp_path/'telemetry.jsonl.gz'
    data = gzip.compress(marker()+marker('other'))
    log.write_bytes(data[:-4])
    assert summary.main([str(log)]) == 1
    text = capsys.readouterr().out
    assert '압축 검증 실패 1개' in text and '전체 2행' in text
    log.write_bytes(data)
    (tmp_path/'manifest.json').write_bytes(b'{')
    assert summary.main([str(log)]) == 1
    text = capsys.readouterr().out
    assert '표식 혼재 1개' in text and '동반 오류 1' in text


def test_missing_telemetry_is_visible_and_backwards_clock_breaks_history(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('HOME', str(tmp_path))
    folder = tmp_path/'Videos/balloon-station/unreadable'
    folder.mkdir(parents=True)
    (folder/'manifest.json').write_text('{}')
    assert summary.main([]) == 1 and '읽기 실패 1개' in capsys.readouterr().out
    stream = io.BytesIO()
    for stamp, age in [(100, 0.), (50, 10.)]:
        packet = dict(transport='telemetry', radio_session_age_sec=age, radio_session_confirmed=True, radio_rx_bytes=1)
        stream.write((json.dumps(dict(topic='local/fc_status', data=packet, monotonic_ns=stamp))+'\n').encode())
    stream.seek(0)
    counts = summary.scan(stream)
    assert counts['기록 시각 역전'] == 1 and not counts['일반', '만료 전환']


def test_link_history_counts_transitions_only_with_adjacent_known_snapshots():
    def report(age, *, nested=False):
        data = dict(transport='telemetry', radio_session_age_sec=age,
                    radio_session_confirmed=age <= 4., radio_rx_bytes=23)
        return row({'fc_status': data}, 'local/execution_status') if nested else row(data)
    legacy = row(dict(transport='telemetry', radio_session_confirmed=True, radio_rx_bytes=200))
    history = (report(4.) + report(4.01) + report(9.) + report(0.) + legacy +
               report(9.) + b'bad\n' + report(0.) + report(5., nested=True))
    counts = summary.scan(io.BytesIO(history))
    assert counts['일반', '최근 응답'] == counts['일반', '응답 만료'] == 3
    assert counts['일반', '판정 불가'] == 1
    assert counts['일반', '만료 전환'] == counts['일반', '복구 전환'] == 1
    assert counts['중첩', '응답 만료'] == 1 and counts['중첩', '만료 전환'] == 0


def test_republished_radio_id_counts_as_a_status_row_not_another_observation(tmp_path, capsys):
    p = dict(transport='telemetry', radio_session_age_sec=.1, radio_session_confirmed=True,
             radio_rx_bytes=23, radio_observation_id=10.)
    stream = row(p) + row({'fc_status': p}, 'local/execution_status') + row(p)
    stream += row(dict(p, radio_observation_id=False)) + row(p) + row(dict(p, radio_observation_id=11.))
    path = tmp_path/'rf.jsonl'
    path.write_bytes(stream)
    assert summary.main([str(path)]) == 0
    text = capsys.readouterr().out
    assert '일반 RF 상태 행' in text and '최근 응답 5' in text
    assert '일반 RF 관측 ID  연속 반복 1 · ID 미상 1' in text
    assert '중첩 RF 관측 ID  연속 반복 0 · ID 미상 0' in text
    counts = summary.scan(io.BytesIO(row(p) + b'bad\n' + row(p)))
    assert not counts['일반', '연속 반복']
