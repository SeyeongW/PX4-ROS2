"""저장 영상의 화면 배율별 검사 범위. 외부 장치와 ROS를 사용하지 않는다."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from balloon_locator import zoom_review as review


@pytest.mark.parametrize('zoom,w,h', [(1., 1920, 1080), (3., 640, 360), (5.5, 349, 196)])
@pytest.mark.parametrize('options, minimum, scale', [({}, 24., .5), ({'profile': 'sim'}, 6., 1.)])
def test_only_displayed_pixels_reach_the_detector(zoom, w, h, options, minimum, scale):
    frame = np.full((1080, 1920, 3), 255, np.uint8)
    x, y = (1920-w)//2, (1080-h)//2
    frame[y:y+h, x:x+w] = 0
    before = frame.copy()
    calls = []

    def observe(image, ranges, **kwargs):
        assert image.shape == (h, w, 3)
        assert (image is frame) == (zoom == 1.)
        assert not image.any() and image.flags.c_contiguous
        assert kwargs['min_diameter_px'] == minimum and kwargs['scale'] == scale
        calls.append(zoom)
        return []

    detector = SimpleNamespace(detect=observe, last_aiming_proposals=[SimpleNamespace(bbox=(6, 6, 15, 15))])
    preview, found, contours = review.inspect_frame(frame, zoom, detector, **options)
    assert found and not contours and calls == [zoom]
    assert preview.shape == (720, 1280, 3)
    assert preview.any() and np.array_equal(frame, before)


def test_zoom_change_excludes_old_frame_and_empty_view_never_retries_outside():
    frame = np.zeros((101, 201, 3), np.uint8)
    frame[0, 0] = 255
    detector = SimpleNamespace()
    seen = []

    def observe(image, ranges, **kwargs):
        seen.append(bool(image.any()))
        detector.last_aiming_proposals = [SimpleNamespace(bbox=(0, 0, 4, 4))] if image.any() else []
        assert kwargs['min_diameter_px'] == 24. and kwargs['scale'] == .5
        return detector.last_aiming_proposals

    detector.detect = observe
    for zoom in (1., 3., 5.5, 1.):
        _, found, contours = review.inspect_frame(frame, zoom, detector, profile='usb')
        assert found == (zoom == 1.)
        assert found == contours
    assert seen == [True, False, False, True]


def test_review_rejects_invalid_media_before_initializing_yolo(tmp_path):
    bad = tmp_path/'empty.mkv'
    bad.touch()
    with pytest.raises(ValueError):
        next(review.frames(bad))
    for name in ('/dev/video0', 'missing.png', 'map.env'):
        with pytest.raises(ValueError):
            next(review.frames(tmp_path/name))


def test_review_one_still_frame(tmp_path):
    image = np.full((25, 35, 3), (20, 100, 245), np.uint8)
    path = tmp_path/'test image.png'
    assert cv2.imwrite(str(path), image)
    result = list(review.frames(path))
    assert len(result) == 1 and np.array_equal(result[0], image)


@pytest.fixture
def video_check(tmp_path, monkeypatch):
    def run(index, name='gimbal_video.mkv'):
        path = tmp_path/name
        path.write_bytes(b'mocked video')
        if index is not None:
            (tmp_path/'gimbal_frames.csv').write_text('frame,repeat_at_stop\n' + index)
        stream = iter([(True, False), (True, True), (True, True), (False, None)])
        capture = SimpleNamespace(read=lambda: next(stream), release=lambda: None)
        monkeypatch.setattr(cv2, 'VideoCapture', lambda *_: capture)
        monkeypatch.setattr(review, 'DetectionPipeline', lambda *a, **k: None)
        monkeypatch.setattr(review, 'inspect_frame', lambda value, *a, **k: (None, value, value))
        return review.main([str(path), '--model', 'unused', '--check'])
    return run


def test_check_excludes_only_indexed_stop_repeat(video_check, capsys):
    assert video_check('1,False\n2,False\n3,True\n') == 0
    text = capsys.readouterr().out
    assert text.startswith('usb ·')
    assert '후보 1/2프레임' in text and '윤곽 통과 1/2프레임' in text and '종료 반복 1' in text
    assert video_check('1,False\n2,False\n3,False\n') == 0
    text = capsys.readouterr().out
    assert '후보 2/3프레임' in text and '종료 반복 0' in text


@pytest.mark.parametrize('index', [
    '1,False\n2,False\n3,False\n4,True\n', '1,False\n2,True\n', '',
    '1,True\n', '1,False\n2,False,True\n3,False\n',
    '1,False\n3,False\n3,True\n', '1,False\n2,True\n3,False\n', '1,False\n2,False\n3,?\n'])
def test_check_rejects_incomplete_or_invalid_index_without_summary(video_check, capsys, index):
    with pytest.raises(SystemExit, match='2'):
        video_check(index)
    streams = capsys.readouterr()
    assert '색인' in streams.err and 'YOLO 후보' not in streams.out


@pytest.mark.parametrize('name,index', [('gimbal_video.mkv', None), ('other.mkv', '1,False\n')])
def test_check_unindexed_video_uses_decoded_frames_only(video_check, capsys, name, index):
    assert video_check(index, name) == 0
    text = capsys.readouterr().out
    assert '후보 2/3프레임' in text and '읽은 프레임 기준' in text
