"""Shared OpenCV measurements, optionally restricted by local YOLO proposals.

YOLO boxes locate candidates only. A complete original-pixel colour contour is
still required for every returned metric diameter; no model is downloaded.
"""
from dataclasses import dataclass, replace
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .balloon_detector import detect_balloons
from .camera_motion import CameraMotionEstimator
from .visual_tracking import TemporalVisualTracker


@dataclass(frozen=True)
class YoloProposal:
    """Original-image proposal; never a diameter or range measurement."""
    bbox: tuple
    confidence: float
    class_id: str


def validate_backend_configuration(backend='opencv', *, yolo_model_path='', yolo_class_id=-1,
                                   yolo_confidence=.5, yolo_imgsz=640, yolo_device='cpu'):
    """Offline validation only: never import a model runtime or open a device."""
    if backend not in ('opencv', 'yolo_opencv'):
        raise ValueError('detector_backend_must_be_opencv_or_yolo_opencv')
    if backend == 'opencv':
        return
    if not isinstance(yolo_model_path, str) or not yolo_model_path:
        raise ValueError('yolo_model_path_requires_existing_local_pt_file')
    path = Path(yolo_model_path).expanduser()
    if path.suffix.lower() != '.pt' or not path.is_file():
        raise ValueError('yolo_model_path_requires_existing_local_pt_file')
    if isinstance(yolo_class_id, bool) or not isinstance(yolo_class_id, int) or yolo_class_id < 0:
        raise ValueError('yolo_class_id_requires_explicit_nonnegative_integer')
    if (isinstance(yolo_confidence, bool) or not isinstance(yolo_confidence, (int, float))
            or not math.isfinite(yolo_confidence) or not 0 < yolo_confidence <= 1
            or isinstance(yolo_imgsz, bool) or not isinstance(yolo_imgsz, int)
            or not 32 <= yolo_imgsz <= 4096 or yolo_imgsz % 32
            or not isinstance(yolo_device, str) or not yolo_device.strip()):
        raise ValueError('invalid_yolo_confidence_imgsz_or_device')


class DetectionPipeline:
    MIN_COLOR_ROI_SIDE = 96

    def __init__(self, backend='opencv', *, yolo_model_path='', yolo_class_id=-1,
                 yolo_confidence=.5, yolo_imgsz=640, yolo_device='cpu', model_factory=None,
                 temporal_tracking=False, track_grace_sec=.8, confirm_frames=3,
                 acquisition_tiles=False, visual_color_min_fraction=0.0,
                 color_candidate_rois=False, batch_rois=False, camera_motion_compensation=False):
        validate_backend_configuration(backend, yolo_model_path=yolo_model_path,
                                       yolo_class_id=yolo_class_id, yolo_confidence=yolo_confidence,
                                       yolo_imgsz=yolo_imgsz, yolo_device=yolo_device)
        if (isinstance(visual_color_min_fraction, bool)
                or not isinstance(visual_color_min_fraction, (int, float))
                or not math.isfinite(visual_color_min_fraction)
                or not 0 <= visual_color_min_fraction <= 1):
            raise ValueError('visual_color_min_fraction_must_be_finite_between_zero_and_one')
        if not isinstance(color_candidate_rois, bool):
            raise ValueError('color_candidate_rois_must_be_boolean')
        if not isinstance(batch_rois, bool):
            raise ValueError('batch_rois_must_be_boolean')
        if not isinstance(camera_motion_compensation, bool):
            raise ValueError('camera_motion_compensation_must_be_boolean')
        self.backend, self.model = backend, None
        self.imgsz, self.device = yolo_imgsz, yolo_device
        self.last_focus_roi, self.last_inference_imgsz = None, self.imgsz
        self.batch_rois = batch_rois
        self.last_inference_calls = 0
        self.last_processing_ms = 0.
        self._inference_cache = {}
        self.color_candidate_rois = color_candidate_rois
        self._frame_color_candidates = []
        self.last_color_candidate_count = self.last_color_roi_count = 0
        self._color_cursor = 0
        self._color_shape = self._color_input_stamp = self._last_color_full_stamp = None
        self.visual_color_min_fraction = float(visual_color_min_fraction)
        self.last_color_rejected = 0
        self.last_proposals = []
        self.last_aiming_proposals = []
        self.last_visual_target = self.search_roi = None
        self.last_tracking_ambiguous = self.last_reacquired = False
        self.last_observed_bbox = self.last_observation_age_sec = self.last_visual_residual_px = None
        self.acquisition_tiles = acquisition_tiles
        self.last_acquisition_tile_count = 0
        self._last_tiles_stamp = self._tile_input_stamp = self._tile_shape = None
        self._tile_cursor = 0
        self.visual_tracker = (TemporalVisualTracker(confidence=yolo_confidence,
                               grace_sec=track_grace_sec, confirm_frames=confirm_frames)
                               if temporal_tracking and backend == 'yolo_opencv' else None)
        self.camera_motion = (CameraMotionEstimator()
                              if camera_motion_compensation and self.visual_tracker is not None else None)
        self.last_camera_motion = {'enabled': self.camera_motion is not None, 'valid': False,
                                   'reason': 'initializing' if self.camera_motion is not None else 'disabled'}
        if backend == 'opencv':
            return  # OpenCV requires neither torch nor a model file.
        path = Path(yolo_model_path).expanduser()
        if model_factory is None:
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError('yolo_opencv_requires_ultralytics_and_torch; no_OpenCV_fallback') from error
            model_factory = YOLO
        # Absolute existing local weights avoid Ultralytics' named-model download.
        self.model = model_factory(str(path.resolve()))
        names = self.model.names
        if (self.model.task not in ('detect', 'segment')
                or not isinstance(names, (dict, list, tuple))
                or (yolo_class_id not in names if isinstance(names, dict) else yolo_class_id >= len(names))):
            raise ValueError('yolo_model_requires_detection_boxes_and_selected_class')
        self.class_id, self.confidence = yolo_class_id, yolo_confidence

    def warmup(self):
        """Prepare full-frame and enabled crop shapes without recording observations."""
        if self.model is None:
            return
        blank = np.zeros((self.imgsz*9//16, self.imgsz, 3), np.uint8)
        calls = self.last_inference_calls
        try:
            self._infer_proposals(blank, None, self.confidence)
            if self.color_candidate_rois:
                side = self.MIN_COLOR_ROI_SIDE
                self._infer_proposals(np.zeros((side, side, 3), np.uint8), None, self.confidence)
        finally:
            self._inference_cache.clear()
            self.last_inference_calls = calls

    def reset_tracking(self, *, preserve_ambiguity=False):
        """Reset search; automatic input recovery must preserve disputed identity."""
        self._frame_color_candidates = []
        self.last_proposals = []
        self.last_aiming_proposals = []
        self.last_visual_target = self.search_roi = None
        self.last_focus_roi, self.last_inference_imgsz = None, self.imgsz
        self.last_tracking_ambiguous = self.last_reacquired = False
        self.last_observed_bbox = self.last_observation_age_sec = self.last_visual_residual_px = None
        self.last_acquisition_tile_count = 0
        self.last_color_rejected = 0
        self.last_color_candidate_count = self.last_color_roi_count = 0
        self._color_cursor = 0
        self._color_shape = self._color_input_stamp = self._last_color_full_stamp = None
        self._last_tiles_stamp = self._tile_input_stamp = self._tile_shape = None
        self._tile_cursor = 0
        if self.camera_motion is not None:
            self.camera_motion.reset()
            self.last_camera_motion = dict(self.camera_motion.details, enabled=True)
        if self.visual_tracker is not None:
            self.visual_tracker.reset(preserve_ambiguity=preserve_ambiguity)
            self.last_tracking_ambiguous = self.visual_tracker.ambiguous

    def detect(self, image, ranges, *, stamp=None, measure=True, focus_roi=None,
               inference_imgsz=None, **measurement_options):
        """Share crops per frame; ``measure=False`` retains visual tracking only."""
        self.last_inference_calls = 0
        self._inference_cache.clear()
        started = time.perf_counter()
        try:
            return self._detect(image, ranges, stamp=stamp, measure=measure, focus_roi=focus_roi,
                                inference_imgsz=inference_imgsz, **measurement_options)
        finally:
            self.last_processing_ms = (time.perf_counter() - started) * 1000.
            self._inference_cache.clear()

    def _detect(self, image, ranges, *, stamp=None, measure=True, focus_roi=None,
                inference_imgsz=None, **measurement_options):
        self.last_proposals = []
        self.last_aiming_proposals = []
        self.last_visual_target = self.search_roi = None
        self.last_focus_roi, self.last_inference_imgsz = None, self.imgsz
        self.last_tracking_ambiguous = self.last_reacquired = False
        self.last_observed_bbox = self.last_observation_age_sec = self.last_visual_residual_px = None
        self.last_acquisition_tile_count = 0
        self.last_color_rejected = 0
        self.last_color_candidate_count = self.last_color_roi_count = 0
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2):
            self.reset_tracking(preserve_ambiguity=True)
            raise ValueError('invalid_detector_input')
        if self.model is None:
            return detect_balloons(image, ranges, **measurement_options) if measure else []
        if focus_roi is not None:
            if (not isinstance(focus_roi, (list, tuple)) or len(focus_roi) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in focus_roi)):
                self.reset_tracking(preserve_ambiguity=True)
                raise ValueError('invalid_focus_roi')
            focus_roi = tuple(int(v) for v in focus_roi)
            if (min(focus_roi[:2]) < 0 or min(focus_roi[2:]) <= 0
                    or focus_roi[0]+focus_roi[2] > image.shape[1]
                    or focus_roi[1]+focus_roi[3] > image.shape[0]):
                self.reset_tracking(preserve_ambiguity=True)
                raise ValueError('invalid_focus_roi')
        if inference_imgsz is not None and (
                isinstance(inference_imgsz, bool) or not isinstance(inference_imgsz, (int, np.integer))
                or not 32 <= inference_imgsz <= 4096 or inference_imgsz % 32):
            self.reset_tracking(preserve_ambiguity=True)
            raise ValueError('invalid_inference_imgsz')
        inference_imgsz = self.imgsz if inference_imgsz is None else int(inference_imgsz)
        if self.color_candidate_rois:
            valid_stamp = (not isinstance(stamp, bool) and isinstance(stamp, (int, float))
                           and math.isfinite(stamp))
            if (not valid_stamp or self._color_shape != image.shape[:2]
                    or (self._color_input_stamp is not None
                        and not 0 < stamp-self._color_input_stamp <= .8)):
                self.reset_tracking(preserve_ambiguity=True)
            self._color_shape = image.shape[:2]
            self._color_input_stamp = float(stamp) if valid_stamp else None
        motion = None
        if self.camera_motion is not None:
            motion = self.camera_motion.estimate(image, stamp,
                exclude_bbox=self.visual_tracker.search_bbox)
            self.last_camera_motion = dict(self.camera_motion.details, enabled=True)
            if motion is not None:
                self.last_camera_motion['affine'] = motion.tolist()
        if self.visual_tracker is not None:
            self.search_roi = (self.visual_tracker.begin(image.shape[:2], stamp, camera_motion=motion,
                                                        camera_motion_unknown=motion is None)
                               if self.camera_motion is not None else
                               self.visual_tracker.begin(image.shape[:2], stamp))
        if self.camera_motion is not None:
            if motion is None:
                self.search_roi = None  # Unknown camera motion: search broadly, not at an old crop.
            if focus_roi is not None:
                full_view = (0, 0, image.shape[1], image.shape[0])
                box = self.visual_tracker.search_bbox
                if motion is None or box is None or focus_roi == full_view:
                    focus_roi = full_view
                else:
                    # The worker owns the cumulative current-frame prediction.
                    # Rewarping a GUI snapshot of the last raw box loses motion
                    # across consecutive missed detections.
                    x, y, w, h = box
                    crop_w = min(image.shape[1], max(focus_roi[2], math.ceil(3*w)))
                    crop_h = min(image.shape[0], max(focus_roi[3], math.ceil(3*h)))
                    left = max(0, min(image.shape[1]-crop_w, math.floor(x+w/2-crop_w/2)))
                    top = max(0, min(image.shape[0]-crop_h, math.floor(y+h/2-crop_h/2)))
                    focus_roi = (left, top, crop_w, crop_h)
        self.last_focus_roi, self.last_inference_imgsz = focus_roi, inference_imgsz
        if focus_roi is not None:
            self.search_roi = focus_roi
        inference_confidence = (min(.15, self.confidence) if self.visual_tracker is not None
                                and self.visual_tracker.confirmed else self.confidence)
        color_proposals = []
        color_mask = None
        try:
            if focus_roi is not None:
                if self.color_candidate_rois:
                    x, y, width, height = focus_roi
                    # Reuse native colour validation inside the selected view;
                    # no overview scan or additional colour-crop inference.
                    self._color_candidate_windows(image[y:y+height, x:x+width], ranges)
                    self._frame_color_candidates = [(cx+x, cy+y, w, h)
                        for cx, cy, w, h in self._frame_color_candidates]
                proposals = self._infer_proposals(image, focus_roi, inference_confidence,
                                                  inference_imgsz=inference_imgsz)
                tiles = []
            elif self.color_candidate_rois:
                color_windows, color_mask = self._color_candidate_windows(image, ranges)
                color_results = self._infer_proposal_windows(image, [roi for _, roi in color_windows],
                                                             self.confidence, inference_imgsz=inference_imgsz)
                for (candidate, _), result in zip(color_windows, color_results):
                    self.last_color_roi_count += 1
                    color_proposals.extend((proposal, complete) for proposal, complete in
                                           result
                                           if complete and self._matches_color_candidate(proposal.bbox, candidate))
                color_proposals = self._supported_proposals(image, ranges, color_proposals, color_mask)
                color_confirmed = bool(color_proposals)
                if color_confirmed and self.visual_tracker is not None and self.visual_tracker.confirmed:
                    # A different strong red object must not suppress the low-
                    # confidence search around our existing confirmed identity.
                    color_confirmed = self.visual_tracker._associate(
                        [proposal for proposal, complete in color_proposals if complete]) is not None
                proposals = []
                full_due = (self._color_input_stamp is None or self._last_color_full_stamp is None
                            or stamp-self._last_color_full_stamp >= .5)
                if full_due or not color_confirmed:
                    roi = None if full_due else self.search_roi
                    proposals.extend(self._infer_proposals(image, roi, inference_confidence,
                                                          inference_imgsz=inference_imgsz))
                    if roi is None:
                        self._last_color_full_stamp = self._color_input_stamp
                tiles = ([] if color_confirmed else
                         self._scheduled_tiles(image.shape[:2], stamp, max_count=2))
            else:
                proposals = self._infer_proposals(image, self.search_roi, inference_confidence,
                                                  inference_imgsz=inference_imgsz)
                tiles = self._scheduled_tiles(image.shape[:2], stamp)
            for result in self._infer_proposal_windows(image, tiles, self.confidence,
                                                      inference_imgsz=inference_imgsz):
                # Acquisition always uses the strong threshold. Internal-edge
                # fragments are discarded before cross-window suppression.
                proposals.extend((proposal, complete) for proposal, complete in
                                 result if complete)
                self.last_acquisition_tile_count += 1
            proposals = color_proposals + self._supported_proposals(image, ranges, proposals, color_mask)
        except Exception:
            self.reset_tracking(preserve_ambiguity=True)
            raise
        if self.last_acquisition_tile_count or self.last_color_roi_count:
            unique = []
            for proposal, complete in sorted(proposals, key=lambda p: (p[1], p[0].confidence), reverse=True):
                if not any(self._iou(proposal.bbox, previous.bbox) > .5 for previous, _ in unique):
                    unique.append((proposal, complete))
            proposals = unique
        self.last_proposals = [proposal for proposal, _ in proposals]
        tracking_proposals = [proposal for proposal, complete in proposals if complete]
        measured_proposals = [proposal for proposal in tracking_proposals if proposal.confidence >= self.confidence]
        if self.visual_tracker is not None:
            # A search-edge fragment must not shrink the filtered box and then
            # masquerade as a complete observed width in photo-range previews.
            self.last_visual_target = self.visual_tracker.update(tracking_proposals)
            tracker = self.visual_tracker
            self.last_tracking_ambiguous = bool(getattr(tracker, 'ambiguous', False))
            self.last_reacquired = bool(getattr(tracker, 'reacquired', False))
            self.last_observed_bbox = tracker.last_observed_bbox
            if tracker.last_observed is not None:
                self.last_observation_age_sec = max(0., tracker.last_stamp-tracker.last_observed)
            if self.last_tracking_ambiguous:
                self.last_visual_target = None
                return []  # No identity: neither metric nor fresh aiming may select a competing object.
            if tracker.confirmed:
                # Diagnostics may list other objects, but measurement and aiming
                # belong only to this frame's accepted, strong observation.
                measured_proposals = [proposal for proposal in measured_proposals
                    if self.last_visual_target is not None and self.last_visual_target.source == 'detected'
                    and proposal.bbox == self.last_observed_bbox and proposal.class_id == tracker.class_id]
            if self.last_visual_target is not None and self.last_visual_target.source == 'detected':
                x, y, w, h = self.last_observed_bbox
                fx, fy, fw, fh = self.last_visual_target.bbox
                self.last_visual_residual_px = math.hypot(fx+fw/2-x-w/2, fy+fh/2-y-h/2)
        # These are current, unsmoothed observations only. Physical gimbal
        # aiming must not reuse motion-compensated predictions or metric sizes.
        if not measure:
            self.last_aiming_proposals = measured_proposals
            return []
        out = []
        for proposal in measured_proposals:
            matched_candidates = ([candidate for candidate in self._frame_color_candidates
                                   if self._matches_color_candidate(proposal.bbox, candidate)]
                                  if self.color_candidate_rois else [])
            left, top, width, height = proposal.bbox
            right, bottom = left+width, top+height
            padding = max(4., .1 * max(right-left, bottom-top))
            x0, y0 = max(0, math.floor(left-padding)), max(0, math.floor(top-padding))
            x1, y1 = min(image.shape[1], math.ceil(right+padding)), min(image.shape[0], math.ceil(bottom+padding))
            if min(x1-x0, y1-y0) < 2:
                continue
            # Measurement always uses original pixels, never the inference resize.
            for detection in detect_balloons(image[y0:y1, x0:x1], ranges, **measurement_options):
                x, y, width, height = detection.bbox
                measured = replace(detection, cx=detection.cx+x0, cy=detection.cy+y0,
                                   bbox=(x+x0, y+y0, width, height))
                if not left <= measured.cx <= right or not top <= measured.cy <= bottom:
                    continue
                if (matched_candidates and not any(self._matches_color_candidate(measured.bbox, candidate)
                                                   for candidate in matched_candidates)):
                    continue  # A neighbouring red contour was not this YOLO-confirmed component.
                if any(self._iou(measured.bbox, previous.bbox) > .5 for previous in out):
                    continue
                out.append(measured)
        self.last_aiming_proposals = measured_proposals
        return sorted(out, key=lambda d: d.score*d.diameter_px, reverse=True)

    def _supported_proposals(self, image, ranges, proposals, color_mask=None):
        # Apply the same policy once to crops and once to fallback proposals.
        # Rejected crops must not suppress acquisition or return via an overview.
        if self.color_candidate_rois:
            proposals = [(proposal, complete) for proposal, complete in proposals
                         if self._consistent_with_color_candidates(proposal.bbox)]
        if self.visual_color_min_fraction > 0:
            supported = [(proposal, complete) for proposal, complete in proposals
                         if self._color_fraction(image, proposal.bbox, ranges, color_mask)
                         >= self.visual_color_min_fraction]
            self.last_color_rejected += len(proposals)-len(supported)
            proposals = supported
        return proposals

    def _infer_proposals(self, image, roi, inference_confidence, *, inference_imgsz=None):
        return self._infer_proposal_windows(image, [roi], inference_confidence,
                                            inference_imgsz=inference_imgsz)[0]

    def _infer_proposal_windows(self, image, rois, inference_confidence, *, inference_imgsz=None):
        """Batch only independent same-shape crops; preserve request order/cache."""
        inference_imgsz = self.imgsz if inference_imgsz is None else inference_imgsz
        keys, pending, groups = [], set(), {}
        for roi in rois:
            x, y, width, height = roi or (0, 0, image.shape[1], image.shape[0])
            key = (x, y, width, height, inference_confidence, inference_imgsz)
            keys.append(key)
            if key in self._inference_cache or key in pending:
                continue
            source = image if roi is None else image[y:y+height, x:x+width]
            # Equal native shapes retain the single-image letterbox policy.
            group = source.shape if self.batch_rois else key
            groups.setdefault(group, []).append((key, source))
            pending.add(key)
        for entries in groups.values():
            sources = [source for _, source in entries]
            self.last_inference_calls += 1
            results = self.model.predict(source=sources if len(sources) > 1 else sources[0],
                                         classes=[self.class_id], conf=inference_confidence,
                                         imgsz=inference_imgsz, device=self.device, max_det=20,
                                         verbose=False, stream=False, save=False)
            if len(results) != len(entries):
                raise ValueError('yolo_result_must_match_original_image')
            for (key, source), result in zip(entries, results):
                if tuple(result.orig_shape) != tuple(source.shape[:2]):
                    raise ValueError('yolo_result_must_match_original_image')
                self._inference_cache[key] = self._parse_proposals(result.boxes, key)
        return [self._inference_cache[key] for key in keys]

    def _parse_proposals(self, boxes, key):
        x_offset, y_offset, crop_width, crop_height, inference_confidence = key[:5]
        if boxes is None:
            return []
        boxes = boxes.cpu()
        xyxy = np.asarray(boxes.xyxy.numpy(), dtype=float)
        scores = np.asarray(boxes.conf.numpy(), dtype=float)
        classes = np.asarray(boxes.cls.numpy(), dtype=float)
        if xyxy.shape != (len(scores), 4) or classes.shape != scores.shape or scores.ndim != 1:
            raise ValueError('invalid_yolo_boxes')
        proposals = []
        for box, confidence, class_id in zip(xyxy[:20], scores[:20], classes[:20]):
            if (not np.isfinite([*box, confidence, class_id]).all()
                    or class_id != self.class_id or not inference_confidence <= confidence <= 1):
                continue
            left, top, right, bottom = box
            # Both search-crop and original-image edges can truncate the object.
            # Reject them before filtering can move a partial box into the image
            # and make its smoothed width look like a complete observation.
            truncated = (left <= 1. or top <= 1.
                         or right >= crop_width-1. or bottom >= crop_height-1.)
            left, right = np.clip([left, right], 0., float(crop_width))+x_offset
            top, bottom = np.clip([top, bottom], 0., float(crop_height))+y_offset
            if right <= left or bottom <= top:
                continue
            proposal = YoloProposal(
                (float(left), float(top), float(right-left), float(bottom-top)),
                float(confidence), str(self.model.names[self.class_id]))
            proposals.append((proposal, not truncated))
        return proposals

    @staticmethod
    def _matches_color_candidate(box, candidate):
        """Confirm the selected component, not another object in its context crop."""
        x, y, w, h = box
        cx, cy, cw, ch = candidate
        intersection = max(0., min(x+w, cx+cw)-max(x, cx))*max(0., min(y+h, cy+ch)-max(y, cy))
        return (intersection >= .6*cw*ch
                and .5*cw <= w <= max(1.8*cw, cw+6.)
                and .5*ch <= h <= max(1.8*ch, ch+6.)
                and abs(x+w/2-cx-cw/2) <= max(3., .3*cw)
                and abs(y+h/2-cy-ch/2) <= max(3., .3*ch))

    def _consistent_with_color_candidates(self, box):
        x, y, w, h = box
        related = []
        for candidate in self._frame_color_candidates:
            cx, cy, cw, ch = candidate
            intersection = max(0., min(x+w, cx+cw)-max(x, cx))*max(0., min(y+h, cy+ch)-max(y, cy))
            if intersection >= .2*min(w*h, cw*ch):
                related.append(candidate)
        return not related or any(self._matches_color_candidate(box, candidate) for candidate in related)

    def _color_candidate_windows(self, image, ranges):
        """Loose native-pixel colour proposals; no diameter or range measurement.

        A 3px disc must survive: do not resize or morphologically open this mask.
        At most three context crops reach YOLO per frame; rotate to avoid starving
        small components behind bigger red distractors. This is a colour prior,
        so the independent overview/tile fallback must remain available. Return
        the original mask for this frame's colour checks without recomputing it.
        """
        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mask = np.zeros((height, width), np.uint8)
        for lo, hi in ranges:
            mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for index, contour in enumerate(contours):
            # CCOMP keeps independent foreground inside another component's
            # hole at the top level; the hole boundary itself is not a target.
            if hierarchy[0][index][3] >= 0:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            area, perimeter = cv2.contourArea(contour), cv2.arcLength(contour, True)
            if (min(w, h) < 3 or min(w, h)/max(w, h) < .3 or area < 2.
                    or area/(w*h) < .2 or perimeter <= 0
                    or 4*math.pi*area/perimeter**2 < .2):
                continue
            candidates.append((x, y, w, h))
        candidates.sort(key=lambda box: (box[1], box[0]))
        self._frame_color_candidates = candidates
        self.last_color_candidate_count = len(candidates)
        if not candidates:
            return [], mask
        priority = []
        if self.visual_tracker is not None and self.visual_tracker.state is not None:
            center = self.visual_tracker.state[:2]
            nearest = min(candidates, key=lambda b: math.hypot(b[0]+b[2]/2-center[0], b[1]+b[3]/2-center[1]))
            if math.hypot(nearest[0]+nearest[2]/2-center[0], nearest[1]+nearest[3]/2-center[1]) <= 48.:
                priority = [nearest]
        remaining = [candidate for candidate in candidates if candidate not in priority]
        count = min(3-len(priority), len(remaining))
        selected = priority + [remaining[(self._color_cursor+i) % len(remaining)] for i in range(count)]
        self._color_cursor = (self._color_cursor+count) % len(remaining) if remaining else 0
        windows = []
        for candidate in selected:
            x, y, w, h = candidate
            side = max(self.MIN_COLOR_ROI_SIDE, 4*max(w, h))
            crop_w, crop_h = min(width, side), min(height, side)
            left = int(np.clip(math.floor(x+w/2-crop_w/2), 0, width-crop_w))
            top = int(np.clip(math.floor(y+h/2-crop_h/2), 0, height-crop_h))
            windows.append((candidate, (left, top, crop_w, crop_h)))
        return windows, mask

    @staticmethod
    def _color_fraction(image, bbox, ranges, color_mask=None):
        """Colour evidence only: retain tiny/elliptical photo candidates as 2D boxes.

        Use native pixels without morphology or resizing. Geometry and calibrated
        diameter remain the responsibility of the separate contour measurement.
        """
        x, y, width, height = bbox
        x0, y0 = max(0, math.floor(x)), max(0, math.floor(y))
        x1 = min(image.shape[1], math.ceil(x+width))
        y1 = min(image.shape[0], math.ceil(y+height))
        if x1 <= x0 or y1 <= y0:
            return 0.
        if color_mask is None:
            hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        else:
            mask = color_mask[y0:y1, x0:x1]
        return float(np.count_nonzero(mask))/mask.size

    def _acquisition_windows(self, shape):
        """Native <=640px windows, 25% nominal overlap, no resized tile mosaic."""
        height, width = shape
        side = min(640, self.imgsz)
        stride = side*3//4

        def starts(length):
            end = max(0, length-side)
            positions = list(range(0, end+1, stride))
            if positions[-1] != end:
                positions.append(end)
            return positions

        return [(x, y, min(side, width), min(side, height))
                for y in starts(height) for x in starts(width)]

    def _scheduled_tiles(self, shape, stamp, max_count=6):
        if not self.acquisition_tiles:
            return []
        valid_stamp = (not isinstance(stamp, bool) and isinstance(stamp, (int, float))
                       and math.isfinite(stamp))
        shape = tuple(shape)
        if (not valid_stamp or self._tile_shape != shape
                or (self._tile_input_stamp is not None and stamp <= self._tile_input_stamp)):
            self._last_tiles_stamp, self._tile_cursor = None, 0
        self._tile_shape = shape
        self._tile_input_stamp = float(stamp) if valid_stamp else None
        if (not valid_stamp or self.search_roi is not None
                or (self.visual_tracker is not None and self.visual_tracker.confirmed)
                or (self._last_tiles_stamp is not None and stamp-self._last_tiles_stamp < .5)):
            return []
        windows = self._acquisition_windows(shape)
        if len(windows) == 1:
            return []  # The overview already preserves every native pixel.
        # 720p is covered by six windows. Larger images rotate through at most
        # six per pass: bounded CPU work, not a claim of full-frame coverage.
        count = min(max_count, len(windows))
        selected = [windows[(self._tile_cursor+i) % len(windows)] for i in range(count)]
        self._tile_cursor = (self._tile_cursor+count) % len(windows)
        self._last_tiles_stamp = float(stamp)
        return selected

    @staticmethod
    def _iou(a, b):
        x, y, w, h = a
        xx, yy, ww, hh = b
        intersection = max(0., min(x+w, xx+ww)-max(x, xx))*max(0., min(y+h, yy+hh)-max(y, yy))
        return intersection/(w*h+ww*hh-intersection)
