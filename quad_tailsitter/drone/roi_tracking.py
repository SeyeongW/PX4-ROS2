"""온보드 Hailo 검출에 지상국의 ROI/시간 추적을 적용한다.

추적 예측은 검색·표시 전용이다. UDP용 관측은 확정된 현재 프레임의
원본 검출 좌표에서만 만들며, 평활·예측 박스를 관측으로 바꾸지 않는다.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Optional

import numpy as np

# 직접 `python drone/detector.py` 실행과 임의 작업 디렉터리에서도 같은 순수 모듈을 사용한다.
GROUND_PACKAGE = Path(__file__).resolve().parents[1] / 'ground' / 'balloon_locator'
if str(GROUND_PACKAGE) not in sys.path:
    sys.path.insert(0, str(GROUND_PACKAGE))
from balloon_locator.camera_motion import CameraMotionEstimator
from balloon_locator.visual_tracking import TemporalVisualTracker, VisualTarget
from balloon_detector import Detection


@dataclass(frozen=True)
class _Proposal:
    bbox: tuple
    confidence: float
    class_id: str

    def measurement(self):
        x, y, width, height = self.bbox
        return Detection(x+width/2, y+height/2, (width+height)/2,
                         1., self.confidence, self.bbox)


@dataclass(frozen=True)
class RoiResult:
    measurement: Optional[Detection]
    observations: tuple
    target: Optional[VisualTarget]
    search_roi: Optional[tuple]
    state: str
    camera_motion: dict


class OnboardRoiTracker:
    def __init__(self, detector, *, confidence=.3, min_radius=10., max_radius=400.):
        if (not all(math.isfinite(v) for v in (min_radius, max_radius))
                or not 0 < min_radius < max_radius):
            raise ValueError('invalid_radius_limits')
        self.detector = detector
        self.min_radius, self.max_radius = min_radius, max_radius
        self.tracker = TemporalVisualTracker(confidence=confidence, grace_sec=.8, confirm_frames=3)
        self.camera_motion = CameraMotionEstimator()

    def process(self, frame, stamp):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 2):
            self.tracker.reset(preserve_ambiguity=True)
            self.camera_motion.reset()
            raise ValueError('invalid_detector_input')
        # 화면 주석을 그리기 전 원본에서만 배경 이동을 계산한다.
        motion = self.camera_motion.estimate(frame, stamp, exclude_bbox=self.tracker.search_bbox)
        roi = self.tracker.begin(frame.shape[:2], stamp, camera_motion=motion,
                                 camera_motion_unknown=motion is None)
        x, y, width, height = roi or (0, 0, frame.shape[1], frame.shape[0])
        image = frame if roi is None else frame[y:y+height, x:x+width]
        proposals = []
        for box in self.detector.detect(image):
            if len(box) != 6 or not np.isfinite(box).all():
                continue
            left, top, right, bottom, score, class_id = map(float, box)
            if (not self.tracker.confidence <= score <= 1. or class_id < 0
                    or not class_id.is_integer() or right <= left or bottom <= top):
                continue
            # 내부 ROI 경계와 센서 영상 경계 모두 부분 잘림 가능성이 있다.
            # 경계 좌표를 clip해 정상 관측으로 되살리지 않는다.
            if left <= 1. or top <= 1. or right >= width-1. or bottom >= height-1.:
                continue
            diameter = ((right-left)+(bottom-top))/2.
            if not self.min_radius*2 <= diameter <= self.max_radius*2:
                continue
            proposals.append(_Proposal((left+x, top+y, right-left, bottom-top),
                                       score, str(int(class_id))))
        target = self.tracker.update(proposals)
        measured = None
        if target is not None and target.source == 'detected' and not self.tracker.ambiguous:
            # last_observed_bbox는 받아들인 원본 검출이다. target.bbox는 필터 결과다.
            measured = next((p.measurement() for p in proposals
                             if p.class_id == target.class_id
                             and p.bbox == self.tracker.last_observed_bbox), None)
        state = ('ambiguous' if self.tracker.ambiguous else
                 target.source if target is not None else
                 'confirming' if self.tracker.count else 'searching')
        return RoiResult(measured, tuple(p.measurement() for p in proposals), target,
                         roi, state, dict(self.camera_motion.details))
