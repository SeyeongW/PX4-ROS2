"""No model download, inference dependency, camera, or flight controller needed."""
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
import pytest

from balloon_locator.balloon_detector import detect_balloons, parse_hsv_ranges
from balloon_locator.detector_backend import DetectionPipeline, validate_backend_configuration


RANGES = parse_hsv_ranges([0, 120, 70, 10, 255, 255, 170, 120, 70, 180, 255, 255])


def image():
    pixels = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(pixels, (220, 145), 20, (0, 0, 255), -1)
    return pixels


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Boxes(SimpleNamespace):
    def cpu(self):
        return self


class Model:
    names = {0: 'balloon', 1: 'other'}
    task = 'detect'

    def __init__(self, boxes, scores=None, classes=None):
        self.boxes = Boxes(xyxy=Tensor(np.asarray(boxes).reshape(-1, 4)),
                                     conf=Tensor(scores if scores is not None else [.9]*len(boxes)),
                                     cls=Tensor(classes if classes is not None else [0]*len(boxes)))
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return [SimpleNamespace(boxes=self.boxes, orig_shape=kwargs['source'].shape[:2])]


class BatchModel:
    """Only opt-in batching tests accept an Ultralytics list source."""
    names, task = Model.names, Model.task

    def __init__(self, model):
        self.model, self.calls = model, []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        sources = kwargs['source'] if isinstance(kwargs['source'], list) else [kwargs['source']]
        return [result for source in sources
                for result in self.model.predict(**dict(kwargs, source=source))]


@pytest.fixture
def local_weights(tmp_path):
    path = tmp_path/'trained.pt'
    path.write_bytes(b'fake model for injected factory only')
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def pipeline(path, model):
    def load(local_path):
        assert Path(local_path).is_absolute() and Path(local_path) == path.resolve()
        return model
    return DetectionPipeline('yolo_opencv', yolo_model_path=str(path), yolo_class_id=0, model_factory=load)


def test_default_is_exact_existing_opencv_without_importing_model(monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    pixels = image()
    assert DetectionPipeline().detect(pixels, RANGES, scale=.5) == detect_balloons(pixels, RANGES, scale=.5)


@pytest.mark.parametrize('color_rois', [False, True])
def test_warmup_never_becomes_an_observation_or_cached_proposal(local_weights, color_rois):
    DetectionPipeline().warmup()
    model = Model([[22., 14., 50., 40.]])
    detector = pipeline(local_weights, model)
    detector.color_candidate_rois = color_rois
    detector.warmup()
    assert len(model.calls) == 1 + int(color_rois)
    frame = model.calls[0]['source']
    assert not frame.any() and frame.shape == (detector.imgsz*9//16, detector.imgsz, 3)
    if color_rois:
        square = model.calls[1]['source']
        assert not square.any() and square.shape == (96, 96, 3)
    assert detector.last_inference_calls == detector.last_processing_ms == 0
    assert detector.last_aiming_proposals == detector.last_proposals == []
    assert detector.last_visual_target is None and not detector._inference_cache
    detector.detect(frame.copy(), RANGES)
    assert len(model.calls) == 2 + int(color_rois)


def test_visual_only_opencv_skips_metric_measurement(monkeypatch):
    def forbidden(*_, **__):
        pytest.fail('visual-only processing must not measure a metric contour')
    monkeypatch.setattr('balloon_locator.detector_backend.detect_balloons', forbidden)
    detector = DetectionPipeline()
    assert detector.detect(image(), RANGES, measure=False) == []
    assert detector.last_proposals == detector.last_aiming_proposals == []
    assert detector.last_visual_target is None


def test_visual_only_keeps_observation_prediction_aiming_and_photo_range(local_weights, monkeypatch):
    from balloon_locator.photo_range import estimate_photo_range

    frames = [([[195, 120, 245, 170]], [.9])]*3
    frames += [([[195, 120, 245, 170]], [.25]), ([], [])]
    measured = temporal_pipeline(local_weights, frames, visual_color_min_fraction=.1)
    visual = temporal_pipeline(local_weights, frames, visual_color_min_fraction=.1)

    def forbidden(*_, **__):
        pytest.fail('visual-only processing must not measure a metric contour')
    for index in range(len(frames)):
        detections = measured.detect(image(), RANGES, stamp=1.+index*.1)
        assert bool(detections) is (index < 3)
        with monkeypatch.context() as patch:
            patch.setattr('balloon_locator.detector_backend.detect_balloons', forbidden)
            assert visual.detect(image(), RANGES, stamp=1.+index*.1, measure=False) == []
        assert visual.last_proposals == measured.last_proposals
        assert visual.last_aiming_proposals == measured.last_aiming_proposals
        assert visual.last_visual_target == measured.last_visual_target
        assert visual.search_roi == measured.search_roi
        if visual.last_visual_target is not None:
            assert estimate_photo_range(visual.last_visual_target.bbox, (320, 240), .3, 81.) == \
                estimate_photo_range(measured.last_visual_target.bbox, (320, 240), .3, 81.)
    assert visual.last_visual_target.source == 'predicted'


def test_visual_only_still_rejects_non_red_yolo_proposal(local_weights, monkeypatch):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])],
                                 visual_color_min_fraction=.1)
    def forbidden(*_, **__):
        pytest.fail('visual-only processing must not measure a metric contour')
    monkeypatch.setattr('balloon_locator.detector_backend.detect_balloons', forbidden)
    assert detector.detect(np.zeros_like(image()), RANGES, stamp=1., measure=False) == []
    assert detector.last_color_rejected == 1
    assert detector.last_proposals == detector.last_aiming_proposals == []
    assert detector.last_visual_target is None


def test_metric_measurement_failure_leaves_no_aiming_observation(local_weights, monkeypatch):
    detector = pipeline(local_weights, Model([[175, 110, 270, 185]]))
    detector.detect(image(), RANGES)
    assert detector.last_aiming_proposals

    def failed_measurement(*_, **__):
        raise ValueError('measurement_failed')
    monkeypatch.setattr('balloon_locator.detector_backend.detect_balloons', failed_measurement)
    with pytest.raises(ValueError, match='measurement_failed'):
        detector.detect(image(), RANGES)
    assert detector.last_aiming_proposals == []


def test_yolo_proposal_uses_original_contour_and_unmirrored_offsets(local_weights):
    model = Model([[175, 110, 270, 185]])  # Deliberately much larger than the balloon.
    pixels = image()
    original = pixels.copy()
    result = pipeline(local_weights, model).detect(pixels, RANGES, scale=.5)
    assert len(result) == 1
    assert result[0].cx == pytest.approx(220, abs=.1)
    assert result[0].cy == pytest.approx(145, abs=.1)
    assert result[0].diameter_px == pytest.approx(40, abs=1)
    assert result[0].diameter_px != 95
    assert result[0].bbox == (200., 125., 41., 41.)
    np.testing.assert_array_equal(pixels, original)
    assert model.calls[0]['source'] is pixels
    assert model.calls[0]['classes'] == [0]
    assert model.calls[0]['save'] is model.calls[0]['stream'] is False


@pytest.mark.parametrize('boxes', [[], [[195, 120, 245, 170]]])
def test_yolo_boxes_move_to_cpu_once_before_reading_fields(local_weights, boxes, monkeypatch):
    model = Model(boxes)
    host_boxes = model.boxes
    transfers = []

    def to_cpu():
        transfers.append(True)
        return host_boxes

    def forbidden(_):
        pytest.fail('individual fields must already be on the CPU')

    # The device object exposes no fields: read the returned CPU Boxes object.
    model.boxes = SimpleNamespace(cpu=to_cpu)
    monkeypatch.setattr(Tensor, 'cpu', forbidden)
    detector = pipeline(local_weights, model)
    detector.detect(image(), RANGES, measure=False)
    assert transfers == [True]
    assert len(detector.last_proposals) == len(boxes)
    if boxes:
        assert detector.last_proposals[0].bbox == (195., 120., 50., 50.)
        assert detector.last_proposals[0].confidence == .9
        assert detector.last_proposals[0].class_id == 'balloon'


def test_proposal_without_complete_round_red_contour_never_becomes_diameter(local_weights):
    detector = pipeline(local_weights, Model([[175, 110, 270, 185]]))
    blank = np.zeros((240, 320, 3), np.uint8)
    assert detector.detect(blank, RANGES) == []
    assert len(detector.last_proposals) == 1
    assert detector.last_proposals[0].bbox == (175., 110., 95., 75.)
    assert detector.last_proposals[0].confidence == .9
    assert detector.last_proposals[0].class_id == 'balloon'
    cv2.rectangle(blank, (200, 125), (240, 165), (0, 0, 255), -1)
    assert detector.detect(blank, RANGES) == []


def test_display_proposals_are_clipped_and_nonfinite_or_outside_boxes_rejected(local_weights):
    model = Model([[-10, -20, 100, 80], [400, 20, 500, 80], [3, 4, 2, 8],
                   [1, 2, float('inf'), 20], [float('nan'), 2, 10, 20]])
    detector = pipeline(local_weights, model)
    assert detector.detect(np.zeros((240, 320, 3), np.uint8), RANGES) == []
    assert [p.bbox for p in detector.last_proposals] == [(0., 0., 100., 80.)]


def test_display_proposals_clear_on_each_call_including_failed_input(local_weights):
    detector = pipeline(local_weights, Model([[175, 110, 270, 185]]))
    detector.detect(image(), RANGES)
    assert detector.last_proposals
    with pytest.raises(ValueError, match='invalid_detector_input'):
        detector.detect(None, RANGES)
    assert detector.last_proposals == []
    detector.model = Model([])
    assert detector.detect(image(), RANGES) == [] and detector.last_proposals == []


@pytest.mark.parametrize('box', [[215, 140, 225, 150], [0, 0, 30, 50]])
def test_truncated_roi_or_image_edge_is_not_metric_measurement(local_weights, box):
    pixels = image()
    if box[0] == 0:
        pixels[:] = 0
        cv2.circle(pixels, (0, 25), 20, (0, 0, 255), -1)
    assert pipeline(local_weights, Model([box])).detect(pixels, RANGES) == []


def test_overlapping_proposals_deduplicate_but_keep_two_balloons(local_weights):
    pixels = image()
    cv2.circle(pixels, (90, 80), 16, (0, 0, 255), -1)
    model = Model([[185, 110, 255, 180], [190, 115, 250, 175], [65, 55, 115, 105]])
    results = pipeline(local_weights, model).detect(pixels, RANGES)
    assert len(results) == 2
    assert sorted(round(d.cx) for d in results) == [90, 220]


@pytest.mark.parametrize('scores,classes', [([.4], [0]), ([.9], [1]), ([float('nan')], [0])])
def test_class_confidence_and_nonfinite_results_are_filtered(local_weights, scores, classes):
    assert pipeline(local_weights, Model([[175, 110, 270, 185]], scores, classes)).detect(image(), RANGES) == []


def test_padding_does_not_admit_nearby_unproposed_balloon(local_weights):
    # Its centre is inside the padding, but outside the model's candidate box.
    assert pipeline(local_weights, Model([[180, 120, 215, 170]])).detect(image(), RANGES) == []


def test_empty_model_output_is_empty(local_weights):
    assert pipeline(local_weights, Model([])).detect(image(), RANGES) == []


@pytest.mark.parametrize('measure', [True, False])
@pytest.mark.parametrize('batch', [True, False])
def test_same_frame_identical_context_crops_share_inference_only(local_weights, measure, batch):
    pixels = np.zeros((96, 96, 3), np.uint8)
    for center in ((30, 30), (65, 65)):
        cv2.circle(pixels, center, 7, (0, 0, 255), -1)
    model = Model([[23, 23, 38, 38], [58, 58, 73, 73]])
    detector = DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights),
        yolo_class_id=0, color_candidate_rois=True, batch_rois=batch, model_factory=lambda _: model)
    first = detector.detect(pixels, RANGES, stamp=1., measure=measure)
    assert len(first) == (2 if measure else 0)
    assert len(detector.last_proposals) == len(detector.last_aiming_proposals) == 2
    assert detector.last_color_roi_count == 2
    assert len(model.calls) == 1
    assert detector.last_inference_calls == 1
    assert detector.last_processing_ms >= 0
    # Reuse stops at the frame boundary: new pixels must reach the model.
    detector.detect(pixels.copy(), RANGES, stamp=1.1, measure=measure)
    assert len(model.calls) == 2 and detector.last_inference_calls == 1


@pytest.mark.parametrize('invalid', [1, 0, 'true', None])
def test_invalid_roi_batch_mode_fails_before_model_load(local_weights, invalid):
    def forbidden(_):
        pytest.fail('must validate batch mode before loading the model')
    with pytest.raises(ValueError, match='batch_rois_must_be_boolean'):
        DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0,
                          batch_rois=invalid, model_factory=forbidden)


@pytest.mark.parametrize('mixed_shapes', [False, True])
def test_batch_groups_equal_shapes_restores_order_and_reuses_duplicate_keys(local_weights, mixed_shapes):
    model = BatchModel(Model([[2, 3, 8, 9]]))
    detector = DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0,
                                 batch_rois=True, model_factory=lambda _: model)
    pixels = np.zeros((100, 300, 3), np.uint8)
    rois = [(10, 10, 30, 30), (60, 20, 40 if mixed_shapes else 30, 30),
            (120, 30, 30, 30), (10, 10, 30, 30)]
    results = detector._infer_proposal_windows(pixels, rois, .5)
    assert [result[0][0].bbox for result in results] == [
        (float(x+2), float(y+3), 6., 6.) for x, y, _, _ in rois]
    assert all(result[0][1] for result in results)
    assert results[0] is results[3]
    assert detector.last_inference_calls == len(model.calls) == (2 if mixed_shapes else 1)
    first_sources = model.calls[0]['source']
    assert isinstance(first_sources, list) and len(first_sources) == (2 if mixed_shapes else 3)
    assert all(source.shape == (30, 30, 3) for source in first_sources)
    if mixed_shapes:
        assert isinstance(model.calls[1]['source'], np.ndarray)
        assert model.calls[1]['source'].shape == (30, 40, 3)
    assert detector._infer_proposal_windows(pixels, list(reversed(rois)), .5) == list(reversed(results))
    assert detector._infer_proposals(pixels, rois[0], .5) is results[0]
    assert len(model.calls) == (2 if mixed_shapes else 1)


def test_batch_cache_separates_weak_and_strong_thresholds(local_weights):
    model = BatchModel(Model([[2, 3, 8, 9]], [.25]))
    detector = DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0,
                                 batch_rois=True, model_factory=lambda _: model)
    pixels = np.zeros((80, 100, 3), np.uint8)
    rois = [(10, 10, 30, 30), (60, 20, 30, 30)]
    assert detector._infer_proposal_windows(pixels, rois, .5) == [[], []]
    weak = detector._infer_proposal_windows(pixels, rois, .15)
    assert all(result[0][0].confidence == .25 for result in weak)
    assert [call['conf'] for call in model.calls] == [.5, .15]
    assert detector.last_inference_calls == 2
    assert detector._infer_proposal_windows(pixels, rois, .5) == [[], []]
    assert len(model.calls) == 2


@pytest.mark.parametrize('path', ['', 'yolo26n.pt', 'https://example.org/model.pt', '/tmp/model.onnx'])
def test_no_model_name_url_or_missing_file_can_trigger_download(path):
    def forbidden(*_):
        pytest.fail('must not call model loader')
    with pytest.raises(ValueError, match='existing_local_pt_file'):
        DetectionPipeline('yolo_opencv', yolo_model_path=path, yolo_class_id=0, model_factory=forbidden)


def test_missing_optional_dependency_is_explicit_and_does_not_fallback(local_weights, monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    with pytest.raises(RuntimeError, match='requires_ultralytics_and_torch'):
        DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0)


def test_offline_configuration_check_does_not_require_model_runtime(local_weights, monkeypatch):
    monkeypatch.setitem(sys.modules, 'ultralytics', None)
    assert validate_backend_configuration('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0) is None


@pytest.mark.parametrize('invalid', [dict(yolo_confidence=float('nan')), dict(yolo_confidence=True),
                                    dict(yolo_confidence='0.5'), dict(yolo_imgsz=641),
                                    dict(yolo_imgsz=0), dict(yolo_device='')])
def test_invalid_inference_settings_fail_offline(local_weights, invalid):
    with pytest.raises(ValueError, match='invalid_yolo'):
        validate_backend_configuration('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0, **invalid)


def test_bad_yolo_configuration_fails_before_usb_capture(monkeypatch):
    from balloon_locator import usb_capture
    from balloon_locator.usb_balloon_tracker import UsbBalloonTracker, arguments

    def forbidden(*_, **__):
        pytest.fail('capture must not be opened before validating the requested detector')
    monkeypatch.setattr(usb_capture, 'UsbCapture', forbidden)
    args = arguments(['--detector-backend', 'yolo_opencv'])
    with pytest.raises(ValueError, match='existing_local_pt_file'):
        UsbBalloonTracker._configure(SimpleNamespace(), args)


def test_usb_yolo_control_is_rejected_at_cli_and_before_any_device(monkeypatch, capsys):
    from balloon_locator import usb_capture, usb_gimbal_control
    from balloon_locator.usb_balloon_tracker import UsbBalloonTracker, arguments

    with pytest.raises(SystemExit):
        arguments(['--detector-backend', 'yolo_opencv', '--gimbal-ip', '192.168.1.25'])
    assert '관측 전용' in capsys.readouterr().err

    def forbidden(*_, **__):
        pytest.fail('unsafe detector/control combination must not open a device')
    monkeypatch.setattr(usb_capture, 'UsbCapture', forbidden)
    monkeypatch.setattr(usb_gimbal_control, 'GimbalControl', forbidden)
    # Programmatic callers cannot bypass the CLI restriction.
    args = arguments(['--detector-backend', 'yolo_opencv'])
    args.gimbal_ip = '192.168.1.25'
    with pytest.raises(ValueError, match='observation-only'):
        UsbBalloonTracker._configure(SimpleNamespace(), args)
    assert arguments(['--gimbal-ip', '192.168.1.25']).detector_backend == 'opencv'


@pytest.mark.parametrize('class_id', [-1, True, 0.5])
def test_selected_class_must_be_explicit_integer(local_weights, class_id):
    with pytest.raises(ValueError, match='explicit_nonnegative_integer'):
        DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=class_id)


def test_model_class_or_task_mismatch_fails_startup(local_weights):
    model = Model([])
    model.names = {1: 'not_selected'}
    with pytest.raises(ValueError, match='selected_class'):
        pipeline(local_weights, model)
    model.names = {0: 'balloon'}
    model.task = 'classify'
    with pytest.raises(ValueError, match='detection_boxes'):
        pipeline(local_weights, model)


def test_wrong_coordinate_space_fails_instead_of_using_resized_boxes(local_weights):
    model = Model([])
    model.predict = lambda **_: [SimpleNamespace(boxes=model.boxes, orig_shape=(640, 640))]
    with pytest.raises(ValueError, match='original_image'):
        pipeline(local_weights, model).detect(image(), RANGES)


def test_usb_defaults_and_explicit_yolo_cli():
    from balloon_locator.usb_balloon_tracker import arguments
    assert arguments([]).detector_backend == 'opencv'
    args = arguments(['--detector-backend', 'yolo_opencv', '--yolo-model-path', '/tmp/trained.pt',
                      '--yolo-class-id', '2', '--yolo-imgsz', '1280'])
    assert args.yolo_class_id == 2 and args.yolo_imgsz == 1280
    with pytest.raises(SystemExit):
        arguments(['--detector-backend', 'yolo_opencv', '--target', 'black-round'])


@pytest.mark.parametrize('delay_kind', ['none', 'source_clock', 'wall_clock'])
@pytest.mark.parametrize('source_stamp', [1_000_000_000, 1_105_000_000, 1_150_000_000])
def test_ros_retains_source_header_and_drops_late_inference(monkeypatch, delay_kind, source_stamp):
    from balloon_locator import balloon_detector_node as implementation
    from balloon_locator.ros_utils import bgr_to_image
    from rclpy.time import Time

    wall, source_now = [10.], [1_100_000_000]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: wall[0])
    pixels = image()
    message = bgr_to_image(pixels, Time(nanoseconds=source_stamp).to_msg(), 'camera_optical')
    messages = []
    parameters = dict(min_diameter_px=6., max_diameter_px=1000., min_circularity=.6,
                      min_fill=.55, process_scale=.5, max_detections=3)

    def infer(*args, **kwargs):
        assert kwargs.pop('stamp') == pytest.approx(source_stamp*1e-9)
        if delay_kind == 'source_clock':
            source_now[0] += 600_000_000
        if delay_kind == 'wall_clock':
            wall[0] += .6
        return detect_balloons(*args, **kwargs)

    node = SimpleNamespace(get_parameter=lambda name: SimpleNamespace(value=parameters[name]),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=source_now[0])),
                           max_image_age_sec=.5, last_stamp_ns=None, last_clock_ns=None, ranges=RANGES,
                           require_output_subscriber=False,
                           detector=SimpleNamespace(detect=infer, backend='opencv', reset_tracking=lambda **_: None),
                           pub=SimpleNamespace(publish=messages.append), aiming_pub=SimpleNamespace(publish=lambda _: None))
    implementation.BalloonDetectorNode._on_image(node, message)
    assert len(messages) == 1 and messages[0].header == message.header
    assert bool(messages[0].detections) == (delay_kind == 'none')
    # A queued duplicate is not a second independent observation.
    implementation.BalloonDetectorNode._on_image(node, message)
    assert len(messages) == 1


@pytest.mark.parametrize('source_stamp', [0, 400_000_000, 1_150_000_001, 1_200_000_000])
def test_ros_invalid_old_or_future_source_never_runs_inference(source_stamp):
    from balloon_locator.balloon_detector_node import BalloonDetectorNode
    from balloon_locator.ros_utils import bgr_to_image
    from rclpy.time import Time

    node = SimpleNamespace(get_parameter=lambda _: None,
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_100_000_000)),
                           max_image_age_sec=.5, last_stamp_ns=None, last_clock_ns=None)
    message = bgr_to_image(image(), Time(nanoseconds=source_stamp).to_msg(), 'camera_optical')
    BalloonDetectorNode._on_image(node, message)
    assert node.last_stamp_ns is None


@pytest.mark.parametrize('subscribers', [None, (1, 0), (0, 1)])
def test_ros_clock_reset_accepts_new_epoch_but_still_rejects_duplicate_stamp(subscribers, monkeypatch):
    from balloon_locator import balloon_detector_node as implementation
    from balloon_locator.balloon_detector_node import BalloonDetectorNode
    from balloon_locator.ros_utils import bgr_to_image
    from rclpy.time import Time

    now = [10_100_000_000]
    messages = []
    parameters = dict(min_diameter_px=6., max_diameter_px=1000., min_circularity=.6,
                      min_fill=.55, process_scale=.5, max_detections=3)
    counts = list(subscribers or (0, 0))
    node = SimpleNamespace(get_parameter=lambda name: SimpleNamespace(value=parameters[name]),
                           get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
                           max_image_age_sec=.5, last_stamp_ns=None, last_clock_ns=None, ranges=RANGES,
                           require_output_subscriber=subscribers is not None, detector=DetectionPipeline(),
                           pub=SimpleNamespace(publish=messages.append, get_subscription_count=lambda: counts[0]),
                           aiming_pub=SimpleNamespace(publish=lambda _: None, get_subscription_count=lambda: counts[1]))
    old = bgr_to_image(image(), Time(nanoseconds=10_000_000_000).to_msg(), 'camera_optical')
    BalloonDetectorNode._on_image(node, old)
    assert len(messages) == 1 and messages[-1].detections
    if subscribers:
        counts[:] = [0, 0]
        now[0] = 900_000_000
        idle = bgr_to_image(image(), Time(nanoseconds=850_000_000).to_msg(), 'camera_optical')
        with monkeypatch.context() as patch:
            patch.setattr(implementation, 'image_to_bgr', lambda _: pytest.fail('converted idle frame'))
            BalloonDetectorNode._on_image(node, idle)
        assert node.last_stamp_ns == 850_000_000
        counts[:] = subscribers
        BalloonDetectorNode._on_image(node, idle)
        assert len(messages) == 1
    now[0] = 1_100_000_000
    fresh = bgr_to_image(image(), Time(nanoseconds=1_000_000_000).to_msg(), 'camera_optical')
    BalloonDetectorNode._on_image(node, fresh)
    assert len(messages) == 2 and messages[-1].header == fresh.header and messages[-1].detections
    now[0] += 10_000_000
    BalloonDetectorNode._on_image(node, fresh)
    assert len(messages) == 2 and node.last_stamp_ns == 1_000_000_000


class ReplayModel(Model):
    """Replay original-image observations through the model's crop-coordinate API."""
    def __init__(self, frames):
        super().__init__([])
        self.frames = iter(frames)
        self.detector = None

    def predict(self, **kwargs):
        boxes, scores = next(self.frames)
        roi = self.detector.search_roi
        x, y = (0, 0) if roi is None else roi[:2]
        local = [[left-x, top-y, right-x, bottom-y] for left, top, right, bottom in boxes]
        self.boxes = Model(local, scores).boxes
        return super().predict(**kwargs)


def temporal_pipeline(path, frames, **kwargs):
    model = ReplayModel(frames)
    detector = DetectionPipeline('yolo_opencv', yolo_model_path=str(path), yolo_class_id=0,
                                 temporal_tracking=True, model_factory=lambda _: model, **kwargs)
    model.detector = detector
    return detector


@pytest.mark.parametrize('measure', [False, True])
def test_ambiguous_visual_identity_blocks_metric_and_aiming(local_weights, monkeypatch, measure):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])])

    def ambiguous(proposals):
        assert proposals
        detector.visual_tracker.ambiguous = True
        return SimpleNamespace(bbox=proposals[0].bbox, source='detected')

    monkeypatch.setattr(detector.visual_tracker, 'update', ambiguous)
    monkeypatch.setattr('balloon_locator.detector_backend.detect_balloons',
                        lambda *_args, **_kwargs: pytest.fail('ambiguous identity cannot measure range'))
    assert detector.detect(image(), RANGES, stamp=1., measure=measure) == []
    assert detector.last_proposals  # Raw candidates remain diagnostic evidence.
    assert detector.last_visual_target is None
    assert detector.last_aiming_proposals == []
    assert detector.last_tracking_ambiguous is True
    detector.reset_tracking()
    assert detector.last_tracking_ambiguous is False


def test_tracking_diagnostics_distinguish_observation_from_prediction(local_weights):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])]*3 + [([], [])])
    for index in range(3):
        detector.detect(image(), RANGES, stamp=1.+index*.1, measure=False)
    assert detector.last_observed_bbox == (195., 120., 50., 50.)
    assert detector.last_visual_residual_px == pytest.approx(0.)
    assert detector.last_observation_age_sec == pytest.approx(0.)
    detector.detect(image(), RANGES, stamp=1.3, measure=False)
    assert detector.last_observation_age_sec == pytest.approx(.1)
    assert detector.last_visual_residual_px is None
    assert not detector.last_reacquired and not detector.last_tracking_ambiguous
    detector.reset_tracking()
    assert detector.last_observed_bbox is detector.last_observation_age_sec is None


def test_temporal_yolo_confirms_without_contour_and_preserves_crop_offsets(local_weights):
    frames = [([[300+i*10, 200, 340+i*10, 240]], [.9]) for i in range(5)]
    detector = temporal_pipeline(local_weights, frames)
    blank = np.zeros((720, 1280, 3), np.uint8)
    for i in range(5):
        assert detector.detect(blank, RANGES, stamp=1.+i*.1) == []
        assert detector.last_proposals[0].bbox == (300.+i*10, 200., 40., 40.)
        if i < 2:
            assert detector.last_visual_target is None
    assert detector.search_roi is not None
    assert detector.model.calls[-1]['source'].shape[1] < blank.shape[1]
    assert detector.last_visual_target.source == 'detected'
    assert detector.last_visual_target.bbox[0] == pytest.approx(340., abs=3.)


def test_temporal_weak_and_missing_observations_never_create_metric_diameter(local_weights):
    frames = [([[195, 120, 245, 170]], [.9])]*3
    frames += [([[195, 120, 245, 170]], [.25]), ([], [])]
    detector = temporal_pipeline(local_weights, frames)
    for i in range(3):
        assert len(detector.detect(image(), RANGES, stamp=1.+i*.1)) == 1
    assert detector.detect(image(), RANGES, stamp=1.3) == []
    assert detector.last_visual_target.source == 'detected'
    assert detector.last_visual_target.confidence == .25
    assert detector.last_proposals[0].confidence == .25
    assert detector.detect(image(), RANGES, stamp=1.4) == []
    assert detector.last_visual_target.source == 'predicted'
    assert detector.last_proposals == []
    detector.reset_tracking()
    assert detector.last_visual_target is None and detector.search_roi is None


def test_temporal_crop_boundary_box_is_visual_only_even_with_complete_original_contour(local_weights):
    frames = [([[195, 120, 245, 170]], [.9])]*4
    detector = temporal_pipeline(local_weights, frames)
    for i in range(3):
        detector.detect(image(), RANGES, stamp=1.+i*.1)
    original_begin = detector.visual_tracker.begin

    def tight_search(shape, stamp):
        original_begin(shape, stamp)
        # Force a search edge across the balloon so the cropped observation
        # would still satisfy the track's centre/scale association gates.
        return 196, 100, 80, 100
    detector.visual_tracker.begin = tight_search
    original_predict = detector.model.predict

    def clipped(**kwargs):
        result = original_predict(**kwargs)
        # YOLO proposal is cut at the search crop's interior left boundary.
        result[0].boxes.xyxy.values[0, 0] = 0.
        return result
    detector.model.predict = clipped
    assert detector.detect(image(), RANGES, stamp=1.3) == []
    assert detector.search_roi is not None and detector.search_roi[0] > 0
    assert detector.last_proposals
    assert detector.last_visual_target.source == 'predicted'
    assert detector.last_visual_target.age_sec == pytest.approx(.1)
    assert detector.last_visual_target.bbox[2] == pytest.approx(50.)


def test_temporal_invalid_image_clears_prediction_and_proposals(local_weights):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])]*3)
    for i in range(3):
        detector.detect(image(), RANGES, stamp=1.+i*.1)
    assert detector.last_visual_target
    with pytest.raises(ValueError, match='invalid_detector_input'):
        detector.detect(None, RANGES, stamp=1.3)
    assert detector.last_visual_target is None and detector.last_proposals == []


class TinyScaleModel(Model):
    """Tiny object is invisible after full-frame shrink, visible in native crops."""
    def __init__(self, confidence=.9):
        super().__init__([])
        self.confidence = confidence

    def predict(self, **kwargs):
        source = kwargs['source']
        ys, xs = np.nonzero(source[:, :, 1] == 255)
        visible = len(xs) and max(source.shape[:2]) <= 640
        boxes = [[xs.min(), ys.min(), xs.max()+1, ys.max()+1]] if visible else []
        self.boxes = Model(boxes, [self.confidence]*len(boxes)).boxes
        return super().predict(**kwargs)


def tile_pipeline(path, model=None):
    model = TinyScaleModel() if model is None else model
    return DetectionPipeline('yolo_opencv', yolo_model_path=str(path), yolo_class_id=0,
                             temporal_tracking=True, acquisition_tiles=True,
                             model_factory=lambda _: model)


def test_tiny_cold_start_uses_tiles_then_pending_roi_without_metric_fabrication(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:262, 638:650, 1] = 255  # Crosses one tile edge, complete in overlap.
    detector = tile_pipeline(local_weights)
    assert detector.detect(pixels, RANGES, stamp=1.) == []
    assert len(detector.model.calls) == 7  # One overview plus six bounded tiles.
    assert detector.last_acquisition_tile_count == 6
    assert len(detector.last_proposals) == 1
    assert detector.last_proposals[0].bbox == (638., 250., 12., 12.)
    assert detector.last_visual_target is None
    for stamp in [1.1, 1.2]:
        assert detector.detect(pixels, RANGES, stamp=stamp) == []
        assert detector.search_roi is not None
        assert detector.last_acquisition_tile_count == 0
    assert len(detector.model.calls) == 9
    assert detector.last_visual_target.source == 'detected'
    assert detector.last_visual_target.bbox == pytest.approx((638., 250., 12., 12.))
    detector.detect(pixels, RANGES, stamp=1.6)
    assert detector.last_acquisition_tile_count == 0  # Confirmed track skips tiles.


def test_batched_acquisition_keeps_complete_overlap_geometry_and_temporal_policy(local_weights):
    serial = tile_pipeline(local_weights, TinyScaleModel())
    batched = tile_pipeline(local_weights, BatchModel(TinyScaleModel()))
    batched.batch_rois = True
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:262, 638:650, 1] = 255  # Fragment in one tile; complete in overlap.
    for index, stamp in enumerate([1., 1.1, 1.2]):
        assert serial.detect(pixels, RANGES, stamp=stamp) == batched.detect(pixels, RANGES, stamp=stamp) == []
        assert serial.last_proposals == batched.last_proposals
        assert serial.last_aiming_proposals == batched.last_aiming_proposals
        assert serial.last_visual_target == batched.last_visual_target
        assert serial.last_acquisition_tile_count == batched.last_acquisition_tile_count
        if index == 0:
            assert serial.last_inference_calls == 7
            assert batched.last_inference_calls == 2
            assert len(batched.model.calls[1]['source']) == 6
        else:
            assert serial.last_inference_calls == batched.last_inference_calls == 1
    assert batched.last_visual_target.bbox == pytest.approx((638., 250., 12., 12.))
    pixels[:] = 0
    for detector in [serial, batched]:
        assert detector.detect(pixels, RANGES, stamp=1.3) == []
        assert detector.last_visual_target.source == 'predicted'
        assert detector.last_aiming_proposals == []
    assert serial.last_visual_target == batched.last_visual_target


def test_cold_tiles_are_rate_limited_and_reset_restores_initial_search(local_weights):
    detector = tile_pipeline(local_weights)
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for stamp, count in [(1., 6), (1.1, 0), (1.49, 0), (1.5, 6)]:
        detector.detect(pixels, RANGES, stamp=stamp)
        assert detector.last_acquisition_tile_count == count
    detector.reset_tracking()
    detector.detect(pixels, RANGES, stamp=1.6)
    assert detector.last_acquisition_tile_count == 6


def test_tiles_keep_strong_threshold_and_do_not_start_on_weak_candidates(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:262, 638:650, 1] = 255
    detector = tile_pipeline(local_weights, TinyScaleModel(.4))
    for stamp in [1., 1.5, 2.]:
        assert detector.detect(pixels, RANGES, stamp=stamp) == []
        assert detector.last_proposals == [] and detector.last_visual_target is None
    assert all(call['conf'] == .5 for call in detector.model.calls)


def test_tile_windows_cover_720p_with_overlap_and_large_frames_rotate_bounded_work(local_weights):
    detector = tile_pipeline(local_weights, Model([]))
    coverage = np.zeros((720, 1280), np.uint8)
    windows = detector._acquisition_windows((720, 1280))
    assert len(windows) == 6
    for x, y, width, height in windows:
        assert width <= 640 and height <= 640
        coverage[y:y+height, x:x+width] += 1
    assert coverage.min() >= 1 and coverage.max() > 1
    windows = detector._acquisition_windows((1080, 1920))
    assert len(windows) > 6
    pixels = np.zeros((1080, 1920, 3), np.uint8)
    detector.detect(pixels, RANGES, stamp=1.)
    first_cursor = detector._tile_cursor
    assert detector.last_acquisition_tile_count == 6
    detector.detect(pixels, RANGES, stamp=1.5)
    assert detector.last_acquisition_tile_count == 6
    assert detector._tile_cursor != first_cursor


def test_tile_inference_failure_clears_pending_state_and_all_observations(local_weights):
    model = Model([])
    detector = tile_pipeline(local_weights, model)
    original = model.predict

    def failed_tile(**kwargs):
        result = original(**kwargs)
        if max(kwargs['source'].shape[:2]) <= 640:
            result[0].orig_shape = (12, 12)
        return result
    model.predict = failed_tile
    with pytest.raises(ValueError, match='original_image'):
        detector.detect(np.zeros((720, 1280, 3), np.uint8), RANGES, stamp=1.)
    assert detector.last_proposals == [] and detector.last_visual_target is None
    assert detector.last_acquisition_tile_count == 0


def test_overview_candidate_does_not_suppress_unconfirmed_tile_search(local_weights):
    model = TinyScaleModel()
    original = model.predict

    def overview_false_positive(**kwargs):
        result = original(**kwargs)
        if max(kwargs['source'].shape[:2]) > 640:
            result[0].boxes = Model([[100, 100, 120, 120]], [.95]).boxes
        return result
    model.predict = overview_false_positive
    detector = tile_pipeline(local_weights, model)
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:262, 638:650, 1] = 255
    detector.detect(pixels, RANGES, stamp=1.)
    assert detector.last_acquisition_tile_count == 6
    assert {p.bbox for p in detector.last_proposals} == {
        (100., 100., 20., 20.), (638., 250., 12., 12.)}


def test_high_confidence_edge_fragment_cannot_suppress_complete_overlap_box(local_weights):
    model = TinyScaleModel(.7)
    original = model.predict

    def fragment_confidence(**kwargs):
        result = original(**kwargs)
        if (kwargs['source'][:, 0, 1] == 255).any():
            result[0].boxes.conf.values[:] = .99
        return result
    model.predict = fragment_confidence
    detector = tile_pipeline(local_weights, model)
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:262, 638:650, 1] = 255
    detector.detect(pixels, RANGES, stamp=1.)
    assert len(detector.last_proposals) == 1
    assert detector.last_proposals[0].bbox == (638., 250., 12., 12.)
    assert detector.last_proposals[0].confidence == .7


def test_tile_metric_uses_original_complete_contour_once(local_weights):
    model = TinyScaleModel()
    original = model.predict

    def red_circle(**kwargs):
        result = original(**kwargs)
        ys, xs = np.nonzero(kwargs['source'][:, :, 2] == 255)
        if len(xs) and max(kwargs['source'].shape[:2]) <= 640:
            result[0].boxes = Model([[xs.min(), ys.min(), xs.max()+1, ys.max()+1]]).boxes
        return result
    model.predict = red_circle
    detector = tile_pipeline(local_weights, model)
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (640, 260), 10, (0, 0, 255), -1)
    measured = detector.detect(pixels, RANGES, stamp=1., scale=.5)
    assert len(measured) == 1
    assert measured[0].cx == pytest.approx(640., abs=.1)
    assert measured[0].cy == pytest.approx(260., abs=.1)
    assert measured[0].diameter_px == pytest.approx(20., abs=1.)


def test_original_image_edge_fragment_does_not_refresh_smoothed_visual_width(local_weights):
    frames = [([[20, 200, 120, 300]], [.9])]*3+ [([[0, 200, 90, 300]], [.9])]
    detector = temporal_pipeline(local_weights, frames)
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for stamp in [1., 1.1, 1.2]:
        detector.detect(pixels, RANGES, stamp=stamp)
    assert detector.last_visual_target.source == 'detected'
    detector.detect(pixels, RANGES, stamp=1.5)
    assert detector.last_proposals[0].bbox == (0., 200., 90., 100.)
    assert detector.last_visual_target.source == 'predicted'
    assert detector.last_visual_target.age_sec == pytest.approx(.3)
    assert detector.last_visual_target.bbox[2] == pytest.approx(100.)


def test_visual_color_gate_rejects_high_confidence_gray_chair_without_starting_track(local_weights):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.99])]*3,
                                 visual_color_min_fraction=.1)
    gray = np.full((240, 320, 3), 100, np.uint8)
    for stamp in [1., 1.1, 1.2]:
        assert detector.detect(gray, RANGES, stamp=stamp) == []
        assert detector.last_proposals == [] and detector.last_visual_target is None
        assert detector.last_color_rejected == 1


@pytest.mark.parametrize('tiny', [False, True])
def test_visual_color_gate_accepts_red_ellipse_and_tiny_photo_without_metric_requirement(local_weights, tiny):
    pixels = np.zeros((240, 320, 3), np.uint8)
    if tiny:
        pixels[132:135, 212:215, 2] = 255  # 9/64 native pixels > 10%; do not erode.
        box = [210, 130, 218, 138]
    else:
        cv2.ellipse(pixels, (220, 145), (12, 30), 0, 0, 360, (0, 0, 255), -1)
        box = [205, 110, 235, 180]
    detector = temporal_pipeline(local_weights, [([box], [.9])]*3,
                                 visual_color_min_fraction=.1)
    for stamp in [1., 1.1, 1.2]:
        assert detector.detect(pixels, RANGES, stamp=stamp) == []
        assert len(detector.last_proposals) == 1 and detector.last_color_rejected == 0
    assert detector.last_visual_target.source == 'detected'


@pytest.mark.parametrize('hue,accepted', [(0, True), (5, True), (175, True), (179, True), (90, False)])
def test_visual_color_gate_hue_wrap_uses_both_configured_ranges(local_weights, hue, accepted):
    pixels = np.zeros((240, 320, 3), np.uint8)
    pixels[120:170, 195:245] = cv2.cvtColor(np.full((50, 50, 3), (hue, 255, 255), np.uint8),
                                         cv2.COLOR_HSV2BGR)
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])],
                                 visual_color_min_fraction=.1)
    detector.detect(pixels, RANGES, stamp=1.)
    assert bool(detector.last_proposals) == accepted
    assert detector.last_color_rejected == int(not accepted)


def test_visual_color_gate_zero_preserves_previous_proposal_behavior(local_weights):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])],
                                 visual_color_min_fraction=0.)
    detector.detect(np.zeros((240, 320, 3), np.uint8), RANGES, stamp=1.)
    assert len(detector.last_proposals) == 1 and detector.last_color_rejected == 0


@pytest.mark.parametrize('fraction', [-.1, 1.1, float('nan'), float('inf'), True, '0.1'])
def test_invalid_visual_color_fraction_is_rejected_before_model_load(local_weights, fraction):
    def forbidden(_):
        pytest.fail('invalid color fraction must fail before loading weights')
    with pytest.raises(ValueError, match='visual_color_min_fraction'):
        DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0,
                          visual_color_min_fraction=fraction, model_factory=forbidden)


def test_visual_color_loss_predicts_briefly_then_expires_without_new_metric(local_weights):
    detector = temporal_pipeline(local_weights, [([[195, 120, 245, 170]], [.9])]*6,
                                 visual_color_min_fraction=.1)
    for stamp in [1., 1.1, 1.2]:
        assert detector.detect(image(), RANGES, stamp=stamp)
    gray = np.zeros((240, 320, 3), np.uint8)
    for stamp in [1.3, 1.5]:
        assert detector.detect(gray, RANGES, stamp=stamp) == []
        assert detector.last_proposals == [] and detector.last_color_rejected == 1
        assert detector.last_visual_target.source == 'predicted'
    assert detector.detect(gray, RANGES, stamp=2.1) == []
    assert detector.last_visual_target is None
    detector.reset_tracking()
    assert detector.last_color_rejected == 0


def test_visual_color_filter_preserves_lower_confidence_red_box_inside_gray_candidate(local_weights):
    pixels = np.zeros((240, 320, 3), np.uint8)
    pixels[120:140, 120:160, 2] = 255
    detector = temporal_pipeline(local_weights,
                                 [([[100, 100, 200, 200], [110, 110, 190, 190]], [.99, .7])],
                                 visual_color_min_fraction=.1)
    detector.detect(pixels, RANGES, stamp=1.)
    assert len(detector.last_proposals) == 1
    assert detector.last_proposals[0].bbox == (110., 110., 80., 80.)
    assert detector.last_proposals[0].confidence == .7
    assert detector.last_color_rejected == 1


class ColorCropModel(Model):
    """Deterministic crop-coordinate stub, not evidence of trained YOLO recall."""
    def __init__(self, *, max_side=192, inflate=0, shift=0):
        super().__init__([])
        self.max_side, self.inflate, self.shift = max_side, inflate, shift

    def predict(self, **kwargs):
        pixels = kwargs['source']
        mask = cv2.inRange(pixels, (0, 0, 255), (0, 0, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        if max(pixels.shape[:2]) <= self.max_side:
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                boxes.append([x-self.inflate+self.shift, y-self.inflate,
                              x+w+self.inflate+self.shift, y+h+self.inflate])
        self.boxes = Model(boxes).boxes
        return super().predict(**kwargs)


def color_pipeline(path, model=None, **kwargs):
    return DetectionPipeline('yolo_opencv', yolo_model_path=str(path), yolo_class_id=0,
                             color_candidate_rois=True, model_factory=lambda _: model or ColorCropModel(),
                             **kwargs)


def test_focus_roi_uses_one_native_crop_and_excludes_outside_distractors(local_weights, monkeypatch):
    pixels = image()
    cv2.circle(pixels, (70, 70), 30, (0, 0, 255), -1)
    roi = (170, 95, 100, 100)
    model = ColorCropModel(max_side=400)
    detector = color_pipeline(local_weights, model, temporal_tracking=True,
                              acquisition_tiles=True, visual_color_min_fraction=.1, batch_rois=True)
    original_cvt = cv2.cvtColor
    inspected_shapes = []

    def bounded_colour(source, *args, **kwargs):
        inspected_shapes.append(source.shape[:2])
        assert source.shape[0] <= roi[3] and source.shape[1] <= roi[2]
        return original_cvt(source, *args, **kwargs)

    monkeypatch.setattr(cv2, 'cvtColor', bounded_colour)
    for index in range(3):
        detector.detect(pixels, RANGES, stamp=1.+index*.1, measure=False,
                        focus_roi=roi, inference_imgsz=960)
        assert detector.last_inference_calls == 1
        assert detector.search_roi == detector.last_focus_roi == roi
        assert detector.last_inference_imgsz == 960 and detector.imgsz == 640
        assert detector.last_acquisition_tile_count == detector.last_color_roi_count == 0
        assert detector.last_color_candidate_count == 1
        assert [p.bbox for p in detector.last_aiming_proposals] == [(200., 125., 41., 41.)]
    assert inspected_shapes and len(model.calls) == 3
    assert all(c['imgsz'] == 960 and c['source'].shape == (100, 100, 3) for c in model.calls)
    assert detector.last_visual_target.source == 'detected'
    assert detector.last_visual_target.bbox == pytest.approx((200., 125., 41., 41.))


def test_focus_high_resolution_keeps_original_metric_and_next_call_base_size(local_weights):
    pixels = image()
    model = ColorCropModel(max_side=400)
    detector = pipeline(local_weights, model)
    focused = detector.detect(pixels, RANGES, focus_roi=(170, 95, 100, 100),
                              inference_imgsz=960, scale=1.)
    normal = detector.detect(pixels, RANGES, scale=1.)
    assert focused == normal and len(focused) == 1
    assert focused[0].cx == pytest.approx(220., abs=.1)
    assert focused[0].cy == pytest.approx(145., abs=.1)
    assert focused[0].diameter_px == pytest.approx(40., abs=1.)
    assert [call['imgsz'] for call in model.calls] == [960, 640]
    assert detector.imgsz == detector.last_inference_imgsz == 640
    assert detector.last_focus_roi is None and detector._inference_cache == {}


@pytest.mark.parametrize('case', ['edge', 'non_red', 'ambiguity'])
def test_focus_keeps_colour_fragment_and_identity_rejection(local_weights, case):
    detector = color_pipeline(local_weights, Model([[30, 30, 71, 71]]),
                              temporal_tracking=True, visual_color_min_fraction=.1)
    pixels = image()
    roi = (170, 95, 100, 100)
    for index in range(3):
        detector.detect(pixels, RANGES, stamp=1.+index*.1, focus_roi=roi)
    assert detector.last_aiming_proposals
    if case == 'edge':
        detector.model = Model([[0, 30, 71, 71]])
    elif case == 'non_red':
        pixels[:] = 0
    else:
        detector.visual_tracker.ambiguous = True
    assert detector.detect(pixels, RANGES, stamp=1.3, focus_roi=roi) == []
    assert detector.last_aiming_proposals == []
    if case == 'ambiguity':
        assert detector.last_tracking_ambiguous and detector.last_visual_target is None


def test_focus_inference_failure_does_not_leak_high_resolution_or_cache(local_weights):
    model = ColorCropModel(max_side=400)
    detector = color_pipeline(local_weights, model, temporal_tracking=True)
    detector.detect(image(), RANGES, stamp=1., focus_roi=(170, 95, 100, 100), inference_imgsz=960)
    predict = model.predict

    def fail(**kwargs):
        assert kwargs['imgsz'] == 960
        raise RuntimeError('focused_inference_failed')

    model.predict = fail
    with pytest.raises(RuntimeError, match='focused_inference_failed'):
        detector.detect(image(), RANGES, stamp=1.1, focus_roi=(170, 95, 100, 100), inference_imgsz=960)
    assert detector.imgsz == detector.last_inference_imgsz == 640
    assert detector.last_focus_roi is None and detector._inference_cache == {}
    assert detector.last_aiming_proposals == []
    model.predict = predict
    before = len(model.calls)
    detector.detect(image(), RANGES, stamp=1.2)
    assert model.calls[before:] and all(c['imgsz'] == 640 for c in model.calls[before:])


def test_inference_cache_separates_per_call_resolution(local_weights):
    detector = pipeline(local_weights, Model([[3, 3, 10, 10]]))
    roi = (20, 20, 40, 40)
    first = detector._infer_proposal_windows(image(), [roi], .5, inference_imgsz=960)
    detector._infer_proposal_windows(image(), [roi], .5)
    assert [c['imgsz'] for c in detector.model.calls] == [960, 640]
    assert detector._infer_proposal_windows(image(), [roi], .5, inference_imgsz=960) == first
    assert len(detector.model.calls) == 2 and detector.imgsz == 640


@pytest.mark.parametrize('kwargs', [
    {'focus_roi': (170, 95, 0, 100)}, {'focus_roi': (-1, 95, 100, 100)},
    {'focus_roi': (170, 95, 200, 100)}, {'focus_roi': (170, 200, 100, 100)},
    {'focus_roi': (170., 95, 100, 100)}, {'focus_roi': (True, 95, 100, 100)},
    {'focus_roi': (170, float('nan'), 100, 100)}, {'focus_roi': (170, 95, 100)},
    {'focus_roi': (np.int64(2**63-1), 95, np.int64(2**63-1), 100)},
    {'focus_roi': '170,95,100,100'}, {'inference_imgsz': 0}, {'inference_imgsz': 641},
    {'inference_imgsz': 960.}, {'inference_imgsz': True}, {'inference_imgsz': float('inf')},
    {'inference_imgsz': 4128},
])
def test_invalid_focus_inputs_fail_before_inference_and_clear_observation(local_weights, kwargs):
    detector = pipeline(local_weights, ColorCropModel(max_side=400))
    detector.detect(image(), RANGES)
    assert detector.last_aiming_proposals
    before = len(detector.model.calls)
    with pytest.raises(ValueError, match='invalid_focus_roi|invalid_inference_imgsz'):
        detector.detect(image(), RANGES, **kwargs)
    assert len(detector.model.calls) == before
    assert detector.last_aiming_proposals == [] and detector._inference_cache == {}
    assert detector.last_focus_roi is None and detector.last_inference_imgsz == detector.imgsz


class MarkedTargetModel(Model):
    """Return the labelled test target, independently of red background contours."""
    def __init__(self):
        super().__init__([])

    def predict(self, **kwargs):
        ys, xs = np.nonzero(kwargs['source'][:, :, 0] == 1)
        boxes = ([[xs.min(), ys.min(), xs.max()+1, ys.max()+1]] if len(xs) else [])
        self.boxes = Model(boxes).boxes
        return super().predict(**kwargs)


@pytest.mark.parametrize('radius', [1, 4, 9])
@pytest.mark.parametrize('enclosed', [False, True])
def test_independent_small_foreground_inside_red_ring_is_acquired(local_weights, radius, enclosed):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), radius, (1, 0, 255), -1)
    if enclosed:
        cv2.circle(pixels, (820, 255), max(15, 3*radius), (0, 0, 255), 2)
    original = pixels.copy()
    detector = color_pipeline(local_weights, MarkedTargetModel(), temporal_tracking=True,
                              acquisition_tiles=True, visual_color_min_fraction=.1)
    expected = (820.-radius, 255.-radius, float(2*radius+1), float(2*radius+1))
    for index, stamp in enumerate([1., 1.1, 1.2]):
        # A crop may confirm the 2D target, but cannot enlarge its metric diameter.
        assert detector.detect(pixels, RANGES, stamp=stamp, min_diameter_px=24.) == []
        assert detector.last_color_candidate_count == 1+int(enclosed)
        assert detector.last_color_roi_count <= 3
        assert [p.bbox for p in detector.last_aiming_proposals] == [expected]
        assert (detector.last_visual_target is not None) == (index == 2)
    assert detector.last_visual_target.source == 'detected'
    assert detector.last_visual_target.bbox == pytest.approx(expected)
    np.testing.assert_array_equal(pixels, original)


def test_empty_red_ring_does_not_create_a_foreground_candidate_for_its_hole(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), 15, (0, 0, 255), 2)
    detector = color_pipeline(local_weights, MarkedTargetModel(), temporal_tracking=True,
                              acquisition_tiles=True, visual_color_min_fraction=.1)
    detector.detect(pixels, RANGES, stamp=1., measure=False)
    assert detector._frame_color_candidates == [(804, 239, 33, 33)]
    assert detector.last_color_candidate_count == detector.last_color_roi_count == 1
    assert detector.last_proposals == detector.last_aiming_proposals == []
    assert detector.last_visual_target is None


def test_touching_red_background_is_not_guessed_apart_for_small_target(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), 4, (1, 0, 255), -1)
    cv2.rectangle(pixels, (825, 251), (833, 259), (0, 0, 255), -1)
    detector = color_pipeline(local_weights, MarkedTargetModel(), temporal_tracking=True,
                              acquisition_tiles=True, visual_color_min_fraction=.1)
    for stamp in [1., 1.1, 1.2]:
        assert detector.detect(pixels, RANGES, stamp=stamp, min_diameter_px=24.) == []
        assert detector._frame_color_candidates == [(816, 251, 18, 9)]
        assert detector.last_proposals == detector.last_aiming_proposals == []
        assert detector.last_visual_target is None


@pytest.mark.parametrize('radii', [(3, 4, 7), (3, 20, 3)])
@pytest.mark.parametrize('measure', [False, True])
def test_batched_color_crops_match_serial_original_geometry_and_photo_boxes(local_weights, radii, measure):
    from balloon_locator.photo_range import estimate_photo_range

    pixels = np.zeros((720, 1280, 3), np.uint8)
    for center, radius in zip([(100, 200), (640, 260), (1100, 400)], radii):
        cv2.circle(pixels, center, radius, (0, 0, 255), -1)
    serial = color_pipeline(local_weights, ColorCropModel(), temporal_tracking=True,
                            acquisition_tiles=True, visual_color_min_fraction=.1)
    batched = color_pipeline(local_weights, BatchModel(ColorCropModel()), temporal_tracking=True,
                             acquisition_tiles=True, visual_color_min_fraction=.1, batch_rois=True)
    for index, stamp in enumerate([1., 1.1, 1.2]):
        expected = serial.detect(pixels, RANGES, stamp=stamp, measure=measure)
        assert batched.detect(pixels, RANGES, stamp=stamp, measure=measure) == expected
        assert serial.last_proposals == batched.last_proposals
        assert serial.last_aiming_proposals == batched.last_aiming_proposals
        assert serial.last_visual_target == batched.last_visual_target
        assert serial.last_color_candidate_count == batched.last_color_candidate_count == 3
        assert serial.last_color_roi_count == batched.last_color_roi_count == 3
        assert serial.last_color_rejected == batched.last_color_rejected == 0
        assert serial.last_acquisition_tile_count == batched.last_acquisition_tile_count == 0
        assert serial.last_inference_calls == 3 + (index == 0)
        assert batched.last_inference_calls == (2 if radii[1] == 20 else 1) + (index == 0)
        assert [estimate_photo_range(p.bbox, (1280, 720), .3, 81.) for p in serial.last_proposals] == [
            estimate_photo_range(p.bbox, (1280, 720), .3, 81.) for p in batched.last_proposals]
    for call in batched.model.calls:
        if isinstance(call['source'], list):
            assert len({source.shape for source in call['source']}) == 1


def test_batched_color_failure_preserves_later_overview_then_bounded_tile_stage(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for x in [100, 640, 1100]:
        cv2.circle(pixels, (x, 260), 3, (0, 0, 255), -1)
    model = BatchModel(Model([]))
    detector = color_pipeline(local_weights, model, acquisition_tiles=True, batch_rois=True)
    assert detector.detect(pixels, RANGES, stamp=1.) == []
    assert detector.last_proposals == detector.last_aiming_proposals == []
    assert detector.last_color_roi_count == 3 and detector.last_acquisition_tile_count == 2
    assert detector.last_inference_calls == len(model.calls) == 3
    assert [source.shape for source in model.calls[0]['source']] == [(96, 96, 3)]*3
    assert model.calls[1]['source'] is pixels
    assert [source.shape for source in model.calls[2]['source']] == [(640, 640, 3)]*2


@pytest.mark.parametrize('failure', ['missing', 'extra', 'shape', 'boxes', 'exception'])
def test_batched_result_failure_clears_observations_cache_and_scheduler(local_weights, failure):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for x in [100, 640, 1100]:
        cv2.circle(pixels, (x, 260), 3, (0, 0, 255), -1)
    model = BatchModel(ColorCropModel())
    detector = color_pipeline(local_weights, model, acquisition_tiles=True,
                              temporal_tracking=True, batch_rois=True)
    detector.detect(pixels, RANGES, stamp=1., measure=False)
    assert detector.last_aiming_proposals
    original = model.predict

    def failed_batch(**kwargs):
        results = original(**kwargs)
        assert isinstance(kwargs['source'], list)
        if failure == 'missing':
            return results[:-1]
        if failure == 'extra':
            return results + results[:1]
        if failure == 'shape':
            results[-1].orig_shape = (12, 12)
        elif failure == 'boxes':
            results[-1].boxes.conf = Tensor([])
        else:
            raise RuntimeError('inference_failed')
        return results

    model.predict = failed_batch
    with pytest.raises((ValueError, RuntimeError)):
        detector.detect(pixels, RANGES, stamp=1.1, measure=False)
    assert detector.last_proposals == detector.last_aiming_proposals == []
    assert detector.last_visual_target is detector.search_roi is None
    assert detector.last_color_roi_count == detector.last_acquisition_tile_count == 0
    assert detector._inference_cache == {}
    assert detector._color_cursor == detector._tile_cursor == 0
    assert detector._color_input_stamp is detector._last_color_full_stamp is None


def test_color_mask_is_shared_only_within_current_frame_and_ranges(local_weights, monkeypatch):
    pixels = np.zeros((96, 96, 3), np.uint8)
    model = Model([[30, 30, 61, 61]])
    detector = color_pipeline(local_weights, model, visual_color_min_fraction=.1)
    conversions = []
    original = cv2.cvtColor

    def count_conversions(source, code):
        conversions.append(source.shape)
        return original(source, code)

    monkeypatch.setattr(cv2, 'cvtColor', count_conversions)
    green_ranges = parse_hsv_ranges([40, 120, 70, 80, 255, 255])
    for index, (red, ranges) in enumerate([(True, RANGES), (False, RANGES),
                                         (True, green_ranges), (True, RANGES)]):
        pixels[:] = 0  # Reuse the same image allocation with different content.
        if red:
            cv2.circle(pixels, (45, 45), 15, (0, 0, 255), -1)
        assert detector.detect(pixels, ranges, stamp=1.+index*.1, measure=False) == []
        assert bool(detector.last_proposals) == (red and ranges is RANGES)
        assert detector.last_aiming_proposals == detector.last_proposals
        assert conversions == [pixels.shape]*(index+1)
    with pytest.raises(ValueError, match='invalid_detector_input'):
        detector.detect(None, RANGES)
    detector.detect(pixels, green_ranges, stamp=2., measure=False)
    assert detector.last_proposals == detector.last_aiming_proposals == []
    assert conversions == [pixels.shape]*5


def test_color_gate_without_candidate_rois_converts_only_proposal_crop(local_weights, monkeypatch):
    detector = pipeline(local_weights, Model([[195, 120, 245, 170]]))
    detector.visual_color_min_fraction = .1
    conversions = []
    original = cv2.cvtColor

    def count_conversions(source, code):
        conversions.append(source.shape)
        return original(source, code)

    monkeypatch.setattr(cv2, 'cvtColor', count_conversions)
    detector.detect(image(), RANGES, measure=False)
    assert len(detector.last_aiming_proposals) == 1
    assert conversions == [(50, 50, 3)]


@pytest.mark.parametrize('bbox', [(2.3, 3.7, 18.6, 15.9), (-2.5, -1.2, 10., 9.),
                                 (21.1, 17.5, 30., 30.), (6., 7., 1., 1.),
                                 (50., 50., 2., 2.)])
def test_shared_color_mask_matches_crop_conversion_exactly(local_weights, bbox):
    pixels = np.random.default_rng(42).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    detector = color_pipeline(local_weights)
    _, mask = detector._color_candidate_windows(pixels, RANGES)
    assert detector._color_fraction(pixels, bbox, RANGES, mask) == \
        detector._color_fraction(pixels, bbox, RANGES)


@pytest.mark.parametrize('side', [3, 5, 8])
def test_color_candidates_cold_tiny_native_pixels_restore_original_coordinates(local_weights, side):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[253:253+side, 819:819+side, 2] = 255
    detector = color_pipeline(local_weights, temporal_tracking=True, acquisition_tiles=True)
    original = pixels.copy()
    for stamp in [1., 1.1, 1.2]:
        # Native metric threshold stays strict even if the crop is enlarged.
        assert detector.detect(pixels, RANGES, stamp=stamp, min_diameter_px=24.) == []
        assert detector.last_color_candidate_count == detector.last_color_roi_count == 1
        assert detector.last_proposals[0].bbox == (819., 253., float(side), float(side))
    assert detector.model.calls[0]['source'].shape == (96, 96, 3)
    assert detector.model.calls[0]['imgsz'] == 640
    assert detector.last_visual_target.source == 'detected'
    assert len(detector.model.calls) == 4  # Three crops and the initial overview.
    np.testing.assert_array_equal(pixels, original)


@pytest.mark.parametrize('options', [dict(shift=20), dict(inflate=20)])
def test_color_candidate_rejects_unrelated_or_oversized_yolo_box(local_weights, options):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:255, 820:825, 2] = 255
    detector = color_pipeline(local_weights, ColorCropModel(**options))
    assert detector.detect(pixels, RANGES, stamp=1.) == []
    assert detector.last_color_roi_count == 1
    assert detector.last_proposals == []


def test_color_candidates_allow_small_box_quantization_without_expanding_metric(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), 20, (0, 0, 255), -1)
    detector = color_pipeline(local_weights, ColorCropModel(inflate=3))
    detections = detector.detect(pixels, RANGES, stamp=1.)
    assert len(detections) == 1
    assert detector.last_proposals[0].bbox[2] == 47.
    assert detections[0].diameter_px == pytest.approx(40., abs=1.)
    assert detections[0].cx == pytest.approx(820., abs=.1)
    assert detections[0].cy == pytest.approx(255., abs=.1)


def test_color_candidate_work_rotates_and_bounds_crops_and_fallback(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for x in [100, 300, 500, 700, 900]:
        pixels[250:255, x:x+5, 2] = 255
    detector = color_pipeline(local_weights, Model([]), acquisition_tiles=True)
    first_sources = []
    for stamp in [1., 1.1]:
        before = len(detector.model.calls)
        detector.detect(pixels, RANGES, stamp=stamp)
        assert detector.last_color_candidate_count == 5
        assert detector.last_color_roi_count == 3
        calls = detector.model.calls[before:]
        assert len(calls) <= 6
        # Pointer offsets identify distinct native crops, without image copies.
        first_sources.append({call['source'].__array_interface__['data'][0]
                              for call in calls if call['source'].shape[:2] == (96, 96)})
    assert len(first_sources[0] | first_sources[1]) == 5
    assert detector.last_acquisition_tile_count == 0  # 0.5 s fallback budget.
    detector.reset_tracking()
    assert detector.last_color_candidate_count == detector.last_color_roi_count == 0
    detector.detect(pixels, RANGES, stamp=1.2)
    assert detector.last_acquisition_tile_count == 2


def test_color_success_retains_periodic_full_overview_without_perframe_overview(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:255, 820:825, 2] = 255
    detector = color_pipeline(local_weights)
    for stamp in [1., 1.1, 1.49, 1.5]:
        detector.detect(pixels, RANGES, stamp=stamp)
    shapes = [call['source'].shape[:2] for call in detector.model.calls]
    assert shapes.count((720, 1280)) == 2
    assert shapes.count((96, 96)) == 4


@pytest.mark.parametrize('distractor', [False, True])
@pytest.mark.parametrize('weak', [False, True])
@pytest.mark.parametrize('measure', [False, True])
def test_unrelated_strong_color_candidate_does_not_starve_confirmed_target_roi(local_weights, distractor, weak, measure):
    class ConfidenceByMarker(Model):
        weakened = False

        def predict(self, **kwargs):
            pixels = kwargs['source']
            mask = ((pixels[:, :, 2] == 255) & (pixels[:, :, 1] == 0)).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes, scores = [], []
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                marked = np.any(pixels[y:y+h, x:x+w, 0] == 1)
                score = .25 if marked and self.weakened else .9
                if score >= kwargs['conf']:
                    boxes.append([x, y, x+w, y+h])
                    scores.append(score)
            self.boxes = Model(boxes, scores=scores).boxes
            return super().predict(**kwargs)

    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (300, 250), 10, (1, 0, 255), -1)
    model = ConfidenceByMarker([])
    detector = color_pipeline(local_weights, model, temporal_tracking=True,
                              acquisition_tiles=True, visual_color_min_fraction=.1)
    for stamp in (1., 1.1, 1.2):
        detector.detect(pixels, RANGES, stamp=stamp, measure=False)
    assert detector.visual_tracker.confirmed and detector.visual_tracker.count == 3
    expected = detector.visual_tracker.last_observed_bbox
    model.weakened = weak
    if distractor:
        cv2.circle(pixels, (1000, 250), 10, (0, 0, 255), -1)
    before = len(model.calls)
    measured = detector.detect(pixels, RANGES, stamp=1.3, measure=measure, scale=1., min_diameter_px=6.)
    assert len(measured) == int(measure and not weak)
    if measured:
        assert measured[0].cx == pytest.approx(300., abs=.1)
        assert measured[0].cy == pytest.approx(250., abs=.1)
    assert detector.last_visual_target.source == 'detected'
    assert detector.last_visual_target.confidence == (.25 if weak else .9)
    assert detector.visual_tracker.count == 4 and detector.last_observation_age_sec == 0.
    assert detector.visual_tracker.last_observed_bbox == expected
    assert detector.visual_tracker.last_strong == (1.2 if weak else 1.3)
    calls = model.calls[before:]
    assert len(calls) == 1 + int(distractor) + int(weak)
    assert sum(call['conf'] == .15 for call in calls) == int(weak)
    assert all(call['source'] is not pixels for call in calls)  # No extra full-frame pass.
    assert detector.last_acquisition_tile_count == 0
    assert all(p.confidence >= .5 for p in detector.last_aiming_proposals)
    assert [p.bbox for p in detector.last_aiming_proposals] == ([] if weak else [expected])
    assert len(detector.last_proposals) == 1 + int(distractor)


@pytest.mark.parametrize('measure', [False, True])
def test_missing_confirmed_identity_blocks_distractor_until_track_expires(local_weights, measure):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (300, 250), 10, (0, 0, 255), -1)
    detector = color_pipeline(local_weights, temporal_tracking=True)
    for stamp in (1., 1.1, 1.2):
        detector.detect(pixels, RANGES, stamp=stamp, measure=False)
    expected = detector.visual_tracker.last_observed_bbox
    pixels[:] = 0
    cv2.circle(pixels, (1000, 250), 10, (0, 0, 255), -1)
    for stamp in (1.3, 1.6, 1.9):
        assert detector.detect(pixels, RANGES, stamp=stamp, measure=measure,
                               scale=1., min_diameter_px=6.) == []
        assert detector.last_visual_target.source == 'predicted'
        assert detector.visual_tracker.last_observed_bbox == expected
        assert detector.last_aiming_proposals == []
        assert detector.last_proposals  # Keep current diagnostic evidence.
    for index, stamp in enumerate((2.1, 2.2, 2.3)):
        measured = detector.detect(pixels, RANGES, stamp=stamp, measure=measure,
                                   scale=1., min_diameter_px=6.)
        assert len(measured) == int(measure)
        assert len(detector.last_aiming_proposals) == 1  # Normal fresh acquisition resumes.
        assert detector.last_aiming_proposals[0].bbox == (990., 240., 21., 21.)
        assert detector.visual_tracker.count == index + 1
        assert detector.visual_tracker.confirmed is (index == 2)


@pytest.mark.parametrize('has_candidate', [False, True])
def test_color_misses_keep_overview_and_bounded_tile_fallback(local_weights, has_candidate):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    if has_candidate:
        pixels[250:255, 820:825, 2] = 255
    detector = color_pipeline(local_weights, Model([]), acquisition_tiles=True)
    detector.detect(pixels, RANGES, stamp=1.)
    assert detector.last_color_candidate_count == int(has_candidate)
    assert any(call['source'] is pixels for call in detector.model.calls)
    assert detector.last_acquisition_tile_count == 2
    assert len(detector.model.calls) == 3 + int(has_candidate)


def test_color_rejected_crop_keeps_periodic_acquisition_fallback_and_rejection_count(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), 20, (0, 0, 255), 1)
    detector = color_pipeline(local_weights, ColorCropModel(), acquisition_tiles=True,
                              visual_color_min_fraction=.1)
    for stamp, tile_count in [(1., 2), (1.1, 0), (1.5, 2)]:
        before = len(detector.model.calls)
        assert detector.detect(pixels, RANGES, stamp=stamp) == []
        assert detector.last_color_candidate_count == detector.last_color_roi_count == 1
        assert detector.last_proposals == [] and detector.last_color_rejected == 1
        assert detector.last_acquisition_tile_count == tile_count
        calls = detector.model.calls[before:]
        assert any(call['source'] is pixels for call in calls)
        assert len(calls) == 2 + tile_count  # Crop, overview and bounded tiles, each only once.


def test_rejected_color_crop_quota_cannot_hide_a_tiny_target_from_tiles(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for x in (100, 300, 500):
        cv2.circle(pixels, (x, 100), 20, (0, 0, 255), 1)
    cv2.circle(pixels, (820, 255), 2, (0, 0, 255), -1)
    detector = color_pipeline(local_weights, ColorCropModel(max_side=640), acquisition_tiles=True,
                              visual_color_min_fraction=.1)
    assert detector.detect(pixels, RANGES, stamp=1., min_diameter_px=24.) == []
    assert detector.last_color_candidate_count == 4 and detector.last_color_roi_count == 3
    assert detector.last_acquisition_tile_count == 2
    assert detector.last_color_rejected >= 3
    assert [proposal.bbox for proposal in detector.last_aiming_proposals] == [(818., 253., 5., 5.)]
    assert len(detector.model.calls) == 6


def test_color_candidates_keep_three_pixel_disc_but_reject_speckles_and_long_line(local_weights):
    pixels = np.zeros((240, 320, 3), np.uint8)
    cv2.circle(pixels, (100, 100), 1, (0, 0, 255), -1)
    pixels[30, 30, 2] = 255
    pixels[50:52, 50:52, 2] = 255
    pixels[180:183, 30:130, 2] = 255
    detector = color_pipeline(local_weights)
    detector.detect(pixels, RANGES, stamp=1.)
    assert detector.last_color_candidate_count == 1
    assert detector.last_color_roi_count == 1


@pytest.mark.parametrize('invalid', [1, 'true', None])
def test_invalid_color_candidate_mode_fails_before_model_load(local_weights, invalid):
    def forbidden(_):
        pytest.fail('must validate mode before loading model')
    with pytest.raises(ValueError, match='color_candidate_rois'):
        DetectionPipeline('yolo_opencv', yolo_model_path=str(local_weights), yolo_class_id=0,
                          color_candidate_rois=invalid, model_factory=forbidden)


def test_color_priority_does_not_starve_last_candidate_with_confirmed_track(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    for x in [100, 300, 500, 700, 900, 1100]:
        pixels[250:255, x:x+5, 2] = 255
    detector = color_pipeline(local_weights, temporal_tracking=True)
    # Hold a confirmed identity near candidate 1; every other candidate must
    # still enter the bounded search, including the last item of a multiple of 3.
    detector.visual_tracker.state = np.array([102.5, 252.5, 0., 0.])
    selected = set()
    for _ in range(3):
        windows, _ = detector._color_candidate_windows(pixels, RANGES)
        assert len(windows) == 3 and windows[0][0][0] == 100
        selected.update(candidate[0] for candidate, _ in windows)
    assert selected == {100, 300, 500, 700, 900, 1100}


@pytest.mark.parametrize('stamp', [.5, 1.2, 2.01])
def test_color_stale_duplicate_or_clock_reset_restarts_search_and_confirmation(local_weights, stamp):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:255, 820:825, 2] = 255
    detector = color_pipeline(local_weights, temporal_tracking=True)
    for initial_stamp in [1., 1.1, 1.2]:
        detector.detect(pixels, RANGES, stamp=initial_stamp)
    assert detector.last_visual_target is not None
    before = len(detector.model.calls)
    detector.detect(pixels, RANGES, stamp=stamp)
    assert detector.last_visual_target is None
    assert detector.visual_tracker.count == 1
    assert any(call['source'] is pixels for call in detector.model.calls[before:])
    detector.reset_tracking()
    assert detector._color_cursor == 0
    assert detector._color_input_stamp is detector._last_color_full_stamp is detector._color_shape is None


@pytest.mark.parametrize('stamp', [.5, 1.2, 2.01, float('nan')])
def test_color_input_discontinuity_cannot_clear_ambiguous_identity(local_weights, stamp):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:255, 820:825, 2] = 255
    detector = color_pipeline(local_weights, temporal_tracking=True)
    for initial_stamp in (1., 1.1, 1.2):
        detector.detect(pixels, RANGES, stamp=initial_stamp, measure=False)
    detector.visual_tracker.ambiguous = True
    assert detector.detect(pixels, RANGES, stamp=stamp) == []
    assert detector.last_tracking_ambiguous and detector.visual_tracker.ambiguous
    assert detector.last_visual_target is None and detector.last_aiming_proposals == []
    detector.reset_tracking()
    assert not detector.visual_tracker.ambiguous


def test_color_crop_inference_failure_resets_counters_and_scheduler(local_weights):
    model = Model([])
    detector = color_pipeline(local_weights, model)
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:255, 820:825, 2] = 255
    model.predict = lambda **_: [SimpleNamespace(boxes=model.boxes, orig_shape=(640, 640))]
    with pytest.raises(ValueError, match='original_image'):
        detector.detect(pixels, RANGES, stamp=1.)
    assert detector.last_color_candidate_count == detector.last_color_roi_count == 0
    assert detector._color_cursor == 0 and detector._color_input_stamp is None


def test_color_overview_cannot_bypass_match_with_higher_confidence_oversized_box(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), 20, (0, 0, 255), -1)
    model = ColorCropModel()
    original = model.predict

    def broad_overview(**kwargs):
        results = original(**kwargs)
        if kwargs['source'] is pixels:
            results[0].boxes = Model([[780, 215, 860, 295]], [.99]).boxes
        return results
    model.predict = broad_overview
    detector = color_pipeline(local_weights, model, temporal_tracking=True)
    detector.detect(pixels, RANGES, stamp=1.)
    assert len(detector.last_proposals) == 1
    assert detector.last_proposals[0].bbox == (800., 235., 41., 41.)
    assert detector.visual_tracker.size == pytest.approx([41., 41.])


def test_color_overview_still_works_where_no_eligible_color_component_exists(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    pixels[250:255, 820:825, 2] = 255
    model = Model([])
    original = model.predict

    def other_overview(**kwargs):
        results = original(**kwargs)
        if kwargs['source'] is pixels:
            results[0].boxes = Model([[100, 100, 140, 150]]).boxes
        return results
    model.predict = other_overview
    detector = color_pipeline(local_weights, model)
    detector.detect(pixels, RANGES, stamp=1.)
    assert [proposal.bbox for proposal in detector.last_proposals] == [(100., 100., 40., 50.)]


def test_color_metric_rejects_second_contour_inside_same_yolo_proposal(local_weights):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    cv2.circle(pixels, (820, 255), 10, (0, 0, 255), -1)
    cv2.circle(pixels, (837, 255), 4, (0, 0, 255), -1)
    model = Model([])
    original = model.predict

    def proposal_around_main(**kwargs):
        results = original(**kwargs)
        # Use native red location to restore a deliberate broad proposal around
        # only the 20px balloon. It contains the centre of a separate 8px blob.
        mask = cv2.inRange(kwargs['source'], (0, 0, 255), (0, 0, 255))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) > 100]
        if large:
            x, y, w, h = large[0]
            results[0].boxes = Model([[x-8, y-8, x+w+8, y+h+8]]).boxes
        return results
    model.predict = proposal_around_main
    detector = color_pipeline(local_weights, model)
    measured = detector.detect(pixels, RANGES, stamp=1., scale=1., min_diameter_px=6.)
    assert detector.last_color_candidate_count == 2
    assert len(detector.last_proposals) == 1
    assert len(measured) == 1
    assert measured[0].cx == pytest.approx(820., abs=.1)
    assert measured[0].diameter_px == pytest.approx(20., abs=1.)


def test_aiming_proposals_are_raw_strong_complete_current_and_not_metric(local_weights):
    frames = [([[195, 120, 245, 170]], [.9])]*3
    frames += [([[195, 120, 245, 170]], [.25]), ([], [])]
    detector = temporal_pipeline(local_weights, frames)
    for index in range(3):
        assert detector.detect(image(), RANGES, stamp=1.+index*.1, min_diameter_px=100.) == []
        assert [p.bbox for p in detector.last_aiming_proposals] == [(195., 120., 50., 50.)]
    assert detector.detect(image(), RANGES, stamp=1.3) == []
    assert detector.last_visual_target is not None
    assert detector.last_aiming_proposals == []
    detector.detect(image(), RANGES, stamp=1.4)
    assert detector.last_visual_target.source == 'predicted'
    assert detector.last_aiming_proposals == []
    detector.reset_tracking()
    assert detector.last_aiming_proposals == []


@pytest.mark.parametrize('case', ['edge', 'colour', 'invalid', 'inference_failure'])
def test_aiming_proposals_clear_on_rejection_and_failure(local_weights, case):
    detector = pipeline(local_weights, Model([[175, 110, 270, 185]]))
    detector.detect(image(), RANGES)
    assert detector.last_aiming_proposals
    if case == 'invalid':
        with pytest.raises(ValueError):
            detector.detect(None, RANGES)
    elif case == 'inference_failure':
        detector.model.predict = lambda **_: (_ for _ in ()).throw(RuntimeError('failed inference'))
        with pytest.raises(RuntimeError):
            detector.detect(image(), RANGES)
    elif case == 'edge':
        detector.model = Model([[0, 110, 270, 185]])
        detector.detect(image(), RANGES)
    else:
        detector.visual_color_min_fraction = .9
        detector.detect(image(), RANGES)
    assert detector.last_aiming_proposals == []


@pytest.mark.parametrize('count', [0, 1, 2])
@pytest.mark.parametrize('late', [False, True])
def test_ros_aiming_is_single_observed_bbox_with_source_stamp_not_a_diameter(local_weights, monkeypatch, count, late):
    from balloon_locator import balloon_detector_node as implementation
    from balloon_locator.ros_utils import bgr_to_image
    from rclpy.time import Time

    model = Model([[218, 143, 222, 147], [88, 78, 92, 82]][:count])
    detector = pipeline(local_weights, model)
    wall = [1.]
    monkeypatch.setattr(implementation.time, 'monotonic', lambda: wall[0])
    original = detector.detect

    def infer(*args, **kwargs):
        result = original(*args, **kwargs)
        wall[0] += .6 if late else 0.
        return result

    monkeypatch.setattr(detector, 'detect', infer)
    parameters = dict(min_diameter_px=24., max_diameter_px=1000., min_circularity=.6,
                      min_fill=.55, process_scale=1., max_detections=3)
    metric, aiming = [], []
    node = SimpleNamespace(get_parameter=lambda name: SimpleNamespace(value=parameters[name]),
                           get_clock=lambda: SimpleNamespace(now=lambda: Time(nanoseconds=2_100_000_000)),
                           max_image_age_sec=.5, last_stamp_ns=None, last_clock_ns=None, ranges=RANGES,
                           require_output_subscriber=False,
                           detector=detector, pub=SimpleNamespace(publish=metric.append),
                           aiming_pub=SimpleNamespace(publish=aiming.append))
    msg = bgr_to_image(image(), Time(nanoseconds=2_000_000_000).to_msg(), 'original_optical')
    implementation.BalloonDetectorNode._on_image(node, msg)
    assert len(metric) == len(aiming) == 1
    assert metric[0].detections == []
    assert metric[0].header == aiming[0].header == msg.header
    assert bool(aiming[0].detections) == (count == 1 and not late)
    if aiming[0].detections:
        observed = aiming[0].detections[0]
        assert observed.id == 'yolo_observed'
        assert observed.bbox.center.position.x == 220.
        assert observed.bbox.center.position.y == 145.
        assert observed.bbox.size_x == observed.bbox.size_y == 4.
    if late:
        assert detector.last_aiming_proposals == []


@pytest.mark.parametrize('red, fraction, accepted', [(False, None, False), (True, None, True), (False, 0., True)])
def test_ros_yolo_aiming_defaults_to_red_support_and_allows_explicit_comparison(local_weights, monkeypatch, red, fraction, accepted):
    import rclpy
    from rclpy.parameter import Parameter
    from balloon_locator import balloon_detector_node as implementation
    from balloon_locator.ros_utils import bgr_to_image

    model = Model([[175, 110, 270, 185]])
    monkeypatch.setattr(implementation, 'DetectionPipeline',
        lambda *args, **kwargs: DetectionPipeline(*args, **kwargs, model_factory=lambda _: model))
    parameters = [Parameter('detector_backend', value='yolo_opencv'),
                  Parameter('yolo_model_path', value=str(local_weights)), Parameter('yolo_class_id', value=0),
                  Parameter('yolo_color_candidate_rois', value=False), Parameter('min_diameter_px', value=100.)]
    if fraction is not None:
        parameters.append(Parameter('yolo_min_color_fraction', value=fraction))
    rclpy.init(args=[])
    node = None
    try:
        node = implementation.BalloonDetectorNode(parameter_overrides=parameters)
        assert node.detector.visual_color_min_fraction == (.1 if fraction is None else fraction)
        metrics, aiming = [], []
        node.pub = SimpleNamespace(publish=metrics.append)
        node.aiming_pub = SimpleNamespace(publish=aiming.append)
        pixels = image() if red else np.zeros((240, 320, 3), np.uint8)
        node._on_image(bgr_to_image(pixels, node.get_clock().now().to_msg(), 'test_optical'))
        assert len(metrics) == len(aiming) == 1
        assert not metrics[0].detections
        assert bool(aiming[0].detections) is accepted
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


def test_ros_cannot_publish_aiming_boxes_onto_metric_topic():
    import rclpy
    from rclpy.parameter import Parameter
    from balloon_locator.balloon_detector_node import BalloonDetectorNode

    rclpy.init(args=[])
    try:
        with pytest.raises(ValueError, match='aiming_topic_must_differ'):
            BalloonDetectorNode(parameter_overrides=[Parameter('aiming_topic', value='/balloon/detections')])
    finally:
        rclpy.shutdown()


def test_gmc_moves_focus_with_prediction_without_rewriting_observations(local_weights):
    # Large pan after confirmation; two misses must accumulate motion instead
    # of repeatedly warping the same raw observation from two frames ago.
    pixels = np.zeros((720, 1280, 3), np.uint8)
    detector = temporal_pipeline(local_weights,
        [([[300, 300, 340, 340]], [.9])]*3 + [([], [])]*2,
        camera_motion_compensation=True)

    class Motion:
        details = {'valid': True, 'reason': 'ok'}
        matrix = np.array([[1., 0., 0.], [0., 1., 0.]])
        excluded = []
        def estimate(self, image, stamp, exclude_bbox=None):
            self.excluded.append(exclude_bbox)
            return self.matrix
        def reset(self):
            pass

    motion = detector.camera_motion = Motion()
    for index in range(3):
        detector.detect(pixels, RANGES, stamp=1.+index*.1, measure=False)
    raw = detector.last_observed_bbox
    for index in range(2):
        motion.matrix = np.array([[1., 0., 100.], [0., 1., 20.]])
        detector.detect(pixels, RANGES, stamp=1.3+index*.1, measure=False,
                        focus_roi=(0, 140, 640, 360), inference_imgsz=960)
        assert detector.last_focus_roi == (100*(index+1), 160+20*index, 640, 360)
        assert detector.last_visual_target.source == 'predicted'
        assert detector.last_observed_bbox == raw
        assert detector.last_observation_age_sec == pytest.approx(.1*(index+1))
        assert detector.last_aiming_proposals == []
        assert detector.last_inference_calls == 1
    assert motion.excluded[-1] == pytest.approx((400, 320, 40, 40))


@pytest.mark.parametrize('focused', [False, True])
def test_gmc_invalid_motion_widens_search_and_reset_discards_history(local_weights, focused):
    pixels = np.zeros((720, 1280, 3), np.uint8)
    detector = temporal_pipeline(local_weights, [([[300,300,340,340]], [.9])]*3 + [([],[])],
                                 camera_motion_compensation=True)
    for index in range(3):
        detector.detect(pixels, RANGES, stamp=1.+index*.1, measure=False)
    detector.detect(pixels, RANGES, stamp=1.3, measure=False,
                    focus_roi=(0,140,640,360) if focused else None,
                    inference_imgsz=960 if focused else None)
    assert not detector.last_camera_motion['valid']
    assert detector.search_roi == ((0,0,1280,720) if focused else None)
    assert detector.last_focus_roi == ((0,0,1280,720) if focused else None)
    assert detector.last_aiming_proposals == []
    detector.reset_tracking()
    assert not detector.last_camera_motion['valid']
    # Same frame after epoch reset must bootstrap, never reuse a past transform.
    assert detector.camera_motion.estimate(pixels, 2.) is None


def test_gmc_does_not_shrink_full_view_zoom_bootstrap(local_weights):
    detector = temporal_pipeline(local_weights, [([],[])], camera_motion_compensation=True)
    detector.camera_motion = SimpleNamespace(
        details={'valid': True, 'reason': 'ok'},
        estimate=lambda *_args, **_kwargs: np.array([[1.,0.,50.],[0.,1.,20.]]))
    detector.detect(image(), RANGES, stamp=1., measure=False,
                    focus_roi=(0,0,320,240), inference_imgsz=960)
    assert detector.last_focus_roi == (0,0,320,240)
    assert detector.last_inference_calls == 1


def test_gmc_is_opt_in_and_never_runs_without_visual_tracker(local_weights):
    assert pipeline(local_weights, Model([])).camera_motion is None
    assert DetectionPipeline(camera_motion_compensation=True).camera_motion is None


def test_gmc_failure_and_miss_cannot_reuse_old_frame_coordinates_on_recovery(local_weights):
    pixels = np.zeros((720,1280,3), np.uint8)
    detector = temporal_pipeline(local_weights, [([[300,300,340,340]], [.9])]*3 + [([],[])]*2,
                                 camera_motion_compensation=True)
    motion = SimpleNamespace(details={'valid':True},
        estimate=lambda *_args, **_kwargs: np.array([[1.,0.,0.],[0.,1.,0.]]))
    detector.camera_motion = motion
    for i in range(3):
        detector.detect(pixels, RANGES, stamp=1.+i*.1, measure=False)
    # A large unmeasured pan+miss: next affine describes a different frame pair.
    motion.estimate = lambda *_args, **_kwargs: None
    motion.details = {'valid':False}
    detector.detect(pixels, RANGES, stamp=1.3, measure=False, focus_roi=(0,140,640,360))
    motion.estimate = lambda *_args, **_kwargs: np.array([[1.,0.,100.],[0.,1.,0.]])
    motion.details = {'valid':True}
    detector.detect(pixels, RANGES, stamp=1.4, measure=False, focus_roi=(0,140,640,360))
    assert detector.last_focus_roi == (0,0,1280,720)
    assert detector.last_visual_target is None
    assert detector.last_aiming_proposals == []
