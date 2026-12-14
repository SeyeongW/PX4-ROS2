"""Synthetic frames only; files live in pytest's private temporary directory."""
import csv
import json
import shutil
import subprocess
import time
from types import SimpleNamespace as NS

import pytest

from balloon_locator.station_video_recorder import StationVideoRecorder


def frame(value=50, width=64, height=48, padding=0):
    row = bytes([value]) * width * 3 + b'\0' * padding
    return NS(width=width, height=height, step=len(row), encoding='rgb8', data=row * height,
              header=NS(frame_id='camera_optical', stamp=NS(sec=value, nanosec=0)))


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg required')
def test_real_encoder_preserves_gap_and_final_pending_frame_without_overwriting(tmp_path):
    recorder = StationVideoRecorder()
    assert recorder.start(tmp_path, frame(padding=8)), recorder.error
    assert recorder.prepared
    time.sleep(.09)
    recorder.submit(frame(90, padding=8))
    time.sleep(.3)
    recorder.submit(frame(180, padding=8))
    recorder.close()  # The just-submitted last real frame must not be discarded.
    assert not recorder.error and not recorder.active and not recorder._thread.is_alive()
    report = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_frames', '-show_streams', '-show_entries',
        'frame=best_effort_timestamp_time:stream=width,height,codec_name', '-of', 'json',
        str(tmp_path / 'gimbal_video.mkv')]))
    stamps = [float(row['best_effort_timestamp_time']) for row in report['frames']]
    assert max(b - a for a, b in zip(stamps, stamps[1:])) >= .24
    assert .35 <= stamps[-1] <= .8
    stream = report['streams'][0]
    assert (stream['width'], stream['height'], stream['codec_name']) == (64, 48, 'h264')
    rows = list(csv.DictReader((tmp_path / 'gimbal_frames.csv').open()))
    assert [float(row['source_ros_stamp_s']) for row in rows if row['repeat_at_stop'] == 'False'] == [50., 90., 180.]
    assert rows[-1]['repeat_at_stop'] == 'True' and float(rows[-1]['source_ros_stamp_s']) == 180.
    original = (tmp_path / 'gimbal_video.mkv').read_bytes()
    assert not recorder.start(tmp_path, frame())
    assert '기존 영상 파일 보존' in recorder.error
    assert (tmp_path / 'gimbal_video.mkv').read_bytes() == original


@pytest.mark.skipif(not shutil.which('ffmpeg') or not shutil.which('ffprobe'), reason='FFmpeg required')
@pytest.mark.parametrize('failure', ['csv_write', 'truncated_image'])
def test_recording_failure_finalizes_video_and_allows_new_session(tmp_path, monkeypatch, failure):
    real_writer = csv.writer

    def failing_writer(*args, **kwargs):
        writer = real_writer(*args, **kwargs)

        def write_row(row):
            if row[0] == 2:
                raise OSError('synthetic CSV write failure')
            return writer.writerow(row)

        return NS(writerow=write_row)

    recorder = StationVideoRecorder()
    second = frame(90)
    if failure == 'truncated_image':
        second.data = second.data[:-1]
    with monkeypatch.context() as patch:
        if failure == 'csv_write':
            patch.setattr(csv, 'writer', failing_writer)
        try:
            assert recorder.start(tmp_path, frame()), recorder.error
            time.sleep(.09)
            recorder.submit(second)
        finally:
            recorder.close()
    expected = 'synthetic CSV write failure' if failure == 'csv_write' else '지원하지 않는 영상 형식 또는 크기'
    assert recorder.error == expected
    assert not recorder.active and not recorder.prepared and recorder._process is None
    decoded = subprocess.check_output([
        'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_read_frames', '-of', 'csv=p=0',
        str(tmp_path / 'gimbal_video.mkv')], text=True, timeout=5.)
    assert int(decoded) == 2

    fresh = tmp_path / 'next'
    fresh.mkdir()
    try:
        assert recorder.start(fresh, frame()), recorder.error
        assert recorder.prepared and not recorder.error
    finally:
        recorder.close()
    assert not recorder.error and not recorder._thread.is_alive()


def test_queue_has_one_frame_and_accounts_for_throttling_and_replacement(monkeypatch):
    from balloon_locator import station_video_recorder as module
    now = [10.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: now[0])
    recorder = StationVideoRecorder()
    recorder._thread = NS(is_alive=lambda: True)
    first, last = frame(50), frame(180)
    recorder.submit(first)
    now[0] += .01
    recorder.submit(frame(90))
    assert recorder.throttled == 1 and recorder._pending[0] is first
    now[0] += .1
    recorder.submit(last)
    assert recorder.dropped == 1 and recorder._pending[0] is last
    recorder._geometry = recorder._pending[3]
    recorder.submit(frame(width=128))
    assert '형식 변경' in recorder.error and recorder._stop.is_set()
    recorder._thread = None


@pytest.mark.parametrize('failure', ['missing_encoder', 'missing_directory', 'encoder_start', 'invalid_image'])
def test_prepare_failure_never_reports_ready_or_leaves_worker(tmp_path, monkeypatch, failure):
    from balloon_locator import station_video_recorder as module
    if failure == 'missing_encoder':
        monkeypatch.setattr(module.shutil, 'which', lambda _: None)
    if failure == 'encoder_start':
        def fail(*args, **kwargs):
            raise OSError('synthetic encoder failure')
        monkeypatch.setattr(module.subprocess, 'Popen', fail)
    recorder = StationVideoRecorder()
    directory = tmp_path / 'absent' if failure == 'missing_directory' else tmp_path
    assert not recorder.start(directory, None if failure == 'invalid_image' else frame())
    assert recorder.error and not recorder.prepared
    recorder.close()
    assert not recorder.active
