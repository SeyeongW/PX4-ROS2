"""관제 기록 품질 집계는 장비에 접근하거나 기록 내용을 출력하지 않는다."""
from collections import Counter
import json

from balloon_locator.station_record_quality import quality_lines, scan_companions


def test_long_event_is_counted_once_and_reading_resumes_at_next_line(tmp_path, monkeypatch):
    limit = 128
    monkeypatch.setattr('balloon_locator.station_record_quality.MAX_LINE', limit)
    event = b'{"action":"recording"}'
    exact = event.ljust(limit - 1) + b'\n'
    (tmp_path/'events.jsonl').write_bytes(exact + b'x'*(limit + 1) + event + b'\n' + event)
    counts = scan_companions(tmp_path)
    assert counts['동반 오류'] == 1
    assert counts['이벤트'] == 2


def test_clock_reset_requires_a_decrease_or_a_legacy_event_without_timestamps(tmp_path):
    base = dict(action='clock_reset', phase='observed', method='ros_clock')
    events = [base, dict(base, previous_stamp=2., current_stamp=0.)]
    invalid = [(None, None), (2., True), (1., 1.), (1., 2.), (2., -1.), (10**400, 0)]
    events.extend(dict(base, previous_stamp=a, current_stamp=b) for a, b in invalid)
    events.append(dict(base, previous_stamp=2.))
    (tmp_path/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    counts = scan_companions(tmp_path)
    assert counts['이벤트'] == len(events)
    assert counts['시계 초기화 이벤트'] == 2
    assert counts['시계 초기화 시각 미기록'] == 1
    assert counts['시계 초기화 시각 오류'] == counts['동반 오류'] == len(invalid) + 1


def test_coordinates_are_checked_in_their_own_frame(tmp_path):
    (tmp_path/'selected_target.csv').write_text(
        'mode,coordinate_valid,optical_x_m,optical_y_m,optical_z_m,ned_x_m,ned_y_m,ned_z_m\n'
        'usb,True,0,1,2,,,\n'
        'ethernet,True,,,,3,4,5\n'
        'sensor-sim,True,,,,3,4,5\n'
        'usb,True,,,,3,4,5\n'
        'sensor-sim,True,,,,nan,4,5\n'
        'usb,False,,,,,,\n'
        'usb,,,,,,,\n')
    counts = scan_companions(tmp_path)
    assert counts['좌표 행'] == 7
    assert counts['좌표 유효'] == 3 and counts['좌표 무효'] == counts['좌표 미상'] == 1
    assert counts['좌표 불일치'] == counts['동반 오류'] == 2
    assert not counts['동반 누락']


def test_explicit_frame_and_measurement_age_must_agree_with_coordinates(tmp_path):
    (tmp_path/'selected_target.csv').write_text(
        'mode,coordinate_valid,coordinate_frame,optical_x_m,optical_y_m,optical_z_m,'
        'ned_x_m,ned_y_m,ned_z_m,sim_stamp,position_stamp,position_source_age_s\n'
        'usb,True,a8_camera_optical,1,2,3,,,,10,9.8,.2\n'
        'usb,True,webcam_optical,1,2,3,,,,10,,\n'
        'sensor-sim,True,NED,,,,1,2,3,10,10.01,-.01\n'
        'usb,True,NED,1,2,3,,,,10,9.8,.2\n'
        'ethernet,True,world,,,,1,2,3,10,9.8,.2\n'
        'usb,True,a8_camera_optical,1,2,3,,,,10,9.8,.02\n'
        'sensor-sim,True,NED,,,,1,2,3,10,,.2\n'
        'usb,True,camera_optical,1,2,3,,,,10,9.8,nan\n')
    counts = scan_companions(tmp_path)
    assert counts['좌표 유효'] == 3
    assert counts['좌표 불일치'] == counts['동반 오류'] == 5


def test_static_world_coordinates_distinguish_frozen_values_from_observations(tmp_path):
    (tmp_path/'selected_target.csv').write_text(
        'mode,coordinate_valid,coordinate_frame,coordinate_reason,position_observed,x_m,y_m,z_m\n'
        'static_flight,True,world,valid,True,0,1,2\n'
        'static_flight,True,world,locked_snapshot,False,0,1,2\n'
        'static_flight,True,world,locked_snapshot,True,0,1,2\n'
        'static_flight,True,NED,valid,True,0,1,2\n'
        'static_flight,True,world,valid,True,0,1,nan\n'
        'static_flight,False,world,status_stale_or_waiting,False,,,\n'
        'static_flight,,,,,0,1,2\n')
    counts = scan_companions(tmp_path)
    assert counts['좌표 행'] == 7
    assert counts['좌표 유효'] == counts['좌표 고정'] == 1
    assert counts['좌표 미상'] == counts['좌표 무효'] == 1
    assert counts['좌표 불일치'] == counts['동반 오류'] == 3
    assert '좌표 고정 1' in '\n'.join(quality_lines(counts))


def test_frame_totals_exclude_repeats_and_use_counters_once(tmp_path):
    (tmp_path/'gimbal_frames.csv').write_text(
        'frame,repeat_at_stop,rate_limited_total\n1,False,2\n2,False,2\n3,True,2\n')
    (tmp_path/'events.jsonl').write_text('{"action":"private"}\n')
    (tmp_path/'selected_target.csv').write_text('mode,coordinate_valid\n')
    video = dict(frames=3, queue_dropped=0, rate_limited=2)
    counts = scan_companions(tmp_path, {'context': {'gimbal_video': video}})
    assert counts['영상 색인'] == 3 and counts['반복 제외'] == 2 and counts['종료 반복'] == 1
    assert counts['기록 속도 제한'] == 2 and counts['큐 누락'] == 0
    assert counts['이벤트'] == 1 and not counts['동반 오류'] and not counts['동반 누락']
    assert 'private' not in ' '.join(quality_lines(counts))


def test_missing_or_corrupt_files_cannot_masquerade_as_no_drops(tmp_path):
    assert not quality_lines(scan_companions(tmp_path))
    assert scan_companions(tmp_path, {'context': {'gimbal_video': None}})['동반 누락'] == 2
    (tmp_path/'events.jsonl').write_bytes(b'bad\n{"action":"recording"}\n')
    (tmp_path/'selected_target.csv').write_bytes(b'\xff\n')
    (tmp_path/'gimbal_frames.csv').write_text('frame,repeat_at_stop\n1,False\n')
    video = dict(frames=3, queue_dropped=False)
    counts = scan_companions(tmp_path, {'context': {'gimbal_video': video}})
    assert counts['이벤트'] == counts['영상 불일치'] == 1
    assert counts['동반 오류'] >= 3
    assert '큐 누락 0' not in '\n'.join(quality_lines(counts))
    assert '큐 누락 0' not in '\n'.join(quality_lines(Counter()))


def test_live_video_has_no_final_frame_totals_until_stop(tmp_path):
    (tmp_path/'selected_target.csv').write_text('mode,coordinate_valid\n')
    events = tmp_path/'events.jsonl'
    events.write_text('{"action":"recording","phase":"start"}\n')
    index = tmp_path/'gimbal_frames.csv'
    index.write_text('frame,repeat_at_stop\n1,False\n2,False\n')
    manifest = {'context': {'gimbal_video': dict(frames=1, queue_dropped=0)}}
    counts = scan_companions(tmp_path, manifest)
    assert counts['기록 종료 미확인'] and not counts['동반 오류']
    assert not counts['영상 보고'] and counts['영상 색인'] == 2
    events.write_text(events.read_text()+'{"action":"recording","phase":"stop"}\n')
    assert scan_companions(tmp_path, manifest)['영상 불일치'] == 1
    index.write_text('frame,repeat_at_stop\n2,False\n')
    assert scan_companions(tmp_path, manifest)['색인 순서 오류'] == 1


def test_recorded_frames_require_nonempty_video_only_after_stop(tmp_path):
    (tmp_path/'selected_target.csv').write_text('mode,coordinate_valid\n')
    (tmp_path/'gimbal_frames.csv').write_text('frame,repeat_at_stop\n1,False\n')
    events = tmp_path/'events.jsonl'
    events.write_text('{"action":"recording","phase":"start"}\n')
    video = tmp_path/'gimbal_video.mkv'
    video.touch()
    manifest = {'context': {'gimbal_video': dict(frames=1, file=video.name)}}
    live = scan_companions(tmp_path, manifest)
    assert live['기록 종료 미확인'] and not live['동반 오류']
    events.write_text(events.read_text()+'{"action":"recording","phase":"stop"}\n')
    closed = scan_companions(tmp_path, manifest)
    assert closed['동반 오류'] == closed['영상 불일치'] == 1
    assert '영상 불일치 1' in '\n'.join(quality_lines(closed))
    video.write_bytes(b'nonempty')
    assert not scan_companions(tmp_path, manifest)['동반 오류']
    video.unlink()
    assert scan_companions(tmp_path, manifest)['동반 누락'] == 1


def test_failure_categories_and_incomplete_rows_do_not_leak_values(tmp_path):
    (tmp_path/'selected_target.csv').write_text(
        'mode,coordinate_valid,position_observed,optical_x_m,optical_y_m,optical_z_m,coordinate_reason\n'
        'usb,True,,1,2,3,ready\n'
        'usb,True,False,1,2,3,ready\n'
        'usb,False,False,,,,optical_xyz_missing\n'
        'usb,False,False,,,,private\n'
        'usb,False,False,,,,status_stale_or_waiting\n'
        'usb,True,True,1\n'
        'usb,True,True,1,2,3,ready\n')
    counts = scan_companions(tmp_path)
    assert counts['좌표 유효'] == 1 and counts['좌표 무효'] == 3
    assert counts['좌표 불일치'] == 2 and counts['동반 오류'] == 3
    assert counts['기타'] == counts['광학 좌표 누락'] == counts['상태 만료·대기'] == 1
    assert 'private' not in '\n'.join(quality_lines(counts))
