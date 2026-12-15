"""Hailo crop integration: real temporal tracker, no camera, accelerator or UDP I/O."""
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ONBOARD = Path(__file__).resolve().parents[3] / 'drone'
sys.path.insert(0, str(ONBOARD))
import detector
from roi_tracking import OnboardRoiTracker


class Boxes:
    def __init__(self):
        self.boxes = [(280., 140., 320., 180., .9, 0)]
        self.images = []

    def detect(self, image):
        self.images.append(image.copy())
        return self.boxes


class VerifiedMotion:
    details = {'valid': True, 'reason': 'background_verified'}

    def estimate(self, image, stamp, exclude_bbox=None):
        return np.array([[1., 0., 0.], [0., 1., 0.]])


def setup_tracker():
    backend = Boxes()
    pipeline = OnboardRoiTracker(backend, confidence=.3, min_radius=10., max_radius=400.)
    pipeline.camera_motion = VerifiedMotion()
    return pipeline, backend


def frame():
    # Coordinate pixels let the fake accelerator find crop offsets without using tracker internals.
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image[..., 0] = np.arange(640, dtype=np.uint16)[None, :] % 251
    image[..., 1] = np.arange(360, dtype=np.uint16)[:, None] % 251
    return image


def confirmed(pipeline, backend):
    image = frame()
    first = pipeline.process(image, 0.)
    assert first.measurement is None
    for stamp in (.1, .2):
        def detect(crop):
            x, y = int(crop[0, 0, 0]), int(crop[0, 0, 1])
            backend.images.append(crop.copy())
            return [(280.-x, 140.-y, 320.-x, 180.-y, .9, 0)]
        backend.detect = detect
        result = pipeline.process(image, stamp)
    assert result.measurement is not None
    return result


def packet(result):
    return struct.unpack('<4f', detector.detection_payload(result.measurement, (360, 640)))


def test_crop_restores_original_measurement_and_confirmation_gates_udp():
    pipeline, backend = setup_tracker()
    result = confirmed(pipeline, backend)
    assert result.search_roi is not None
    assert backend.images[-1].shape[:2] != (360, 640)
    assert result.measurement.bbox == (280., 140., 40., 40.)
    assert packet(result) == pytest.approx((1., -20., 20., 20.))
    assert result.target.source == 'detected'


def test_periodic_full_frame_and_miss_prediction_never_send_detected():
    pipeline, backend = setup_tracker()
    confirmed(pipeline, backend)
    backend.detect = lambda image: []
    predicted = pipeline.process(frame(), .3)
    assert predicted.target.source == 'predicted'
    assert predicted.state == 'predicted'
    assert packet(predicted) == (0., 0., 0., 0.)
    assert pipeline.process(frame(), .51).search_roi is None
    expired = pipeline.process(frame(), 1.1)
    assert expired.target is None
    assert packet(expired) == (0., 0., 0., 0.)


def test_unknown_motion_searches_full_frame_and_cannot_reuse_old_prediction():
    pipeline, backend = setup_tracker()
    confirmed(pipeline, backend)
    pipeline.camera_motion.estimate = lambda *a, **k: None
    pipeline.camera_motion.details = {'valid': False, 'reason': 'insufficient_background_features'}
    backend.detect = lambda image: []
    result = pipeline.process(frame(), .3)
    assert result.search_roi is None
    assert result.target is None
    assert result.camera_motion['reason'] == 'insufficient_background_features'
    assert packet(result) == (0., 0., 0., 0.)


@pytest.mark.parametrize('change', ['gap', 'size', 'reversed_time'])
def test_frame_discontinuity_requires_new_confirmation(change):
    pipeline, backend = setup_tracker()
    confirmed(pipeline, backend)
    image, stamp = frame(), .3
    if change == 'gap':
        stamp = 1.1
    elif change == 'size':
        image = image[:300, :600]
    else:
        stamp = .1
    backend.detect = lambda image: [(280., 140., 320., 180., .9, 0)]
    result = pipeline.process(image, stamp)
    assert result.search_roi is None
    assert result.measurement is None
    assert pipeline.tracker.count == 1


@pytest.mark.parametrize('box', [
    (0., 20., 40., 60., .9, 0),  # a crop boundary fragment is not a whole balloon
    (-10., 20., 40., 60., .9, 0),
    (20., 20., float('nan'), 60., .9, 0),
    (20., 20., 60., 60., float('inf'), 0),
    (20., 20., 60., 60., .9, -1),
    (20., 20., 60., 60., .9, .5),
    (20., 20., 24., 24., .9, 0),  # existing radius floor survives crop resizing
])
def test_invalid_or_partial_crop_cannot_update_or_emit_measurement(box):
    pipeline, backend = setup_tracker()
    confirmed(pipeline, backend)
    backend.detect = lambda image: [box]
    result = pipeline.process(frame(), .3)
    assert result.search_roi is not None
    assert not result.observations
    assert result.measurement is None
    assert packet(result) == (0., 0., 0., 0.)


def test_competing_nearby_candidates_latch_ambiguity_and_block_udp():
    pipeline, backend = setup_tracker()
    confirmed(pipeline, backend)
    def competing(crop):
        x, y = int(crop[0, 0, 0]), int(crop[0, 0, 1])
        return [(280.-x, 140.-y, 320.-x, 180.-y, .9, 0),
                (310.-x, 140.-y, 350.-x, 180.-y, .8, 0)]
    backend.detect = competing
    result = pipeline.process(frame(), .3)
    assert result.state == 'ambiguous'
    assert result.measurement is None
    assert packet(result) == (0., 0., 0., 0.)
    assert pipeline.process(frame(), .4).search_roi is None


def test_default_and_roi_configuration_checks_never_open_hardware(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('configuration check opened hardware')
    monkeypatch.setattr(detector.socket, 'socket', forbidden)
    monkeypatch.setattr(detector.cv2, 'VideoCapture', forbidden)
    assert detector.main([]) == 0
    assert detector.main(['--roi-tracking']) == 0
    with pytest.raises(SystemExit):
        detector.main(['--roi-tracking', '--detector', 'hsv'])


def test_udp_uses_raw_observation_not_smoothed_track_box():
    pipeline, backend = setup_tracker()
    confirmed(pipeline, backend)
    def moving(crop):
        x, y = int(crop[0, 0, 0]), int(crop[0, 0, 1])
        return [(292.-x, 140.-y, 332.-x, 180.-y, .9, 0)]
    backend.detect = moving
    result = pipeline.process(frame(), .3)
    assert result.measurement.bbox == (292., 140., 40., 40.)
    assert result.target.bbox != result.measurement.bbox
    assert packet(result) == pytest.approx((1., -8., 20., 20.))


def test_blank_background_real_motion_estimator_stays_full_search():
    backend = Boxes()
    pipeline = OnboardRoiTracker(backend)
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    for stamp in (0., .1, .2):
        result = pipeline.process(blank, stamp)
        assert result.search_roi is None
    assert result.camera_motion['reason'] == 'insufficient_background_features'
    backend.boxes = []
    result = pipeline.process(blank, .3)
    assert result.measurement is None and result.target is None


def test_detector_loop_gates_udp_and_keeps_overlays_out_of_inference(monkeypatch, tmp_path):
    import roi_tracking
    sent, shown, closed, windows = [], [], [], []
    calls = [0]
    backend = Boxes()
    def infer(crop):
        calls[0] += 1
        if calls[0] == 4:
            return []
        x, y = int(crop[0, 0, 0]), int(crop[0, 0, 1])
        assert not np.any(crop[..., 2])  # no overlay colour enters inference or motion baseline
        return [(280.-x, 140.-y, 320.-x, 180.-y, .9, 0)]
    backend.detect = infer
    backend.close = lambda: closed.append('hailo')
    cap = SimpleNamespace(read=lambda: (True, frame()), release=lambda: closed.append('camera'))
    sock = SimpleNamespace(sendto=lambda payload, dst: sent.append(struct.unpack('<4f', payload)),
                           close=lambda: closed.append('socket'))
    ticks = iter(np.arange(1., 2., .05))
    keys = iter([-1, -1, -1, ord('q')])
    monkeypatch.setattr(detector, 'HailoYolo', lambda *a, **k: backend)
    monkeypatch.setattr(detector, 'Picamera2Capture', lambda *a: cap)
    monkeypatch.setattr(detector.socket, 'socket', lambda *a: sock)
    monkeypatch.setattr(detector.time, 'monotonic', lambda: float(next(ticks)))
    monkeypatch.setattr(roi_tracking, 'CameraMotionEstimator', VerifiedMotion)
    monkeypatch.setattr(detector.cv2, 'namedWindow', lambda *a: windows.append(a))
    monkeypatch.setattr(detector.cv2, 'resizeWindow', lambda *a: windows.append(a))
    monkeypatch.setattr(detector.cv2, 'imshow', lambda name, image: shown.append(image.copy()))
    monkeypatch.setattr(detector.cv2, 'waitKey', lambda delay: next(keys))
    monkeypatch.setattr(detector.cv2, 'destroyAllWindows', lambda: closed.append('display'))
    model = tmp_path/'fake.hef'
    model.write_bytes(b'fake')
    detector.main(['--execute', '--display', '--roi-tracking', '--hef', str(model)])
    assert [p[0] for p in sent] == [0., 0., 1., 0.]
    assert sent[2] == pytest.approx((1., -20., 20., 20.))
    assert set(closed) == {'hailo', 'camera', 'socket', 'display'}
    assert windows == [('balloon detector', detector.cv2.WINDOW_NORMAL | detector.cv2.WINDOW_GUI_NORMAL),
                       ('balloon detector', 960, 540)]
    assert len(shown) == 4
    assert np.any(np.all(shown[-1] == (0, 255, 255), axis=2))  # predicted box is yellow
