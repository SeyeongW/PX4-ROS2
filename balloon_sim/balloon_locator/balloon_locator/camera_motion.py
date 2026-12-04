"""Bounded image-to-image background motion for search/display prediction only.

No camera calibration, metric geometry, target observation or aiming authority
is inferred here. The caller resets at zoom and source-generation changes.
"""
import math
from numbers import Real
import time

import cv2
import numpy as np


def _finite_number(value):
    try:
        return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)
    except OverflowError:
        return False


class CameraMotionEstimator:
    def __init__(self):
        self.reset()

    def reset(self):
        self._gray = self._stamp = self._shape = None
        self.details = dict(valid=False, reason='reset', inliers=0, matches=0,
                            residual_px=None, processing_ms=0.)

    def estimate(self, image, stamp, exclude_bbox=None):
        """Return a native-pixel previous→current 2×3 matrix, or None.

        ``exclude_bbox`` describes the previous image's target (x, y, w, h).
        A failed estimate is never returned as an unverified identity matrix.
        """
        started = time.perf_counter()
        self.details = dict(valid=False, reason='unavailable', inliers=0, matches=0,
                            residual_px=None, processing_ms=0.)
        try:
            return self._estimate(image, stamp, exclude_bbox)
        except cv2.error:
            self.reset()
            self.details['reason'] = 'opencv_error'
            return None
        finally:
            self.details['processing_ms'] = (time.perf_counter()-started)*1000.

    def _reject(self, reason):
        self.details['reason'] = reason
        return None

    def _estimate(self, image, stamp, exclude_bbox):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 2
                or not _finite_number(stamp)):
            self.reset()
            return self._reject('invalid_input')
        height, width = image.shape[:2]
        small_width = min(480, width)
        small_height = max(2, round(height*small_width/width))
        small = (image if width == small_width else
                 cv2.resize(image, (small_width, small_height), interpolation=cv2.INTER_AREA))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        previous, previous_stamp, previous_shape = self._gray, self._stamp, self._shape
        # Every valid image becomes the next baseline, even if motion fails.
        self._gray, self._stamp, self._shape = gray, float(stamp), image.shape[:2]
        if previous is None:
            return self._reject('first_frame')
        if previous_shape != self._shape:
            return self._reject('shape_changed')
        if not 0 < stamp-previous_stamp <= .5:
            return self._reject('timestamp_discontinuity')
        mask = np.full(gray.shape, 255, np.uint8)
        sx, sy = gray.shape[1]/width, gray.shape[0]/height
        if exclude_bbox is not None:
            if (not isinstance(exclude_bbox, (tuple, list)) or len(exclude_bbox) != 4
                    or not all(_finite_number(v) for v in exclude_bbox)
                    or min(exclude_bbox[2:]) <= 0):
                return self._reject('invalid_exclusion')
            x, y, w, h = map(float, exclude_bbox)
            padding = max(8., .25*max(w, h))
            left, right = np.clip([x-padding, x+w+padding], 0., float(width))*sx
            top, bottom = np.clip([y-padding, y+h+padding], 0., float(height))*sy
            x0, x1 = math.floor(left), math.ceil(right)
            y0, y1 = math.floor(top), math.ceil(bottom)
            mask[y0:y1, x0:x1] = 0
        points = cv2.goodFeaturesToTrack(previous, maxCorners=120, qualityLevel=.02,
                                        minDistance=8, mask=mask, blockSize=7)
        if points is None or len(points) < 12:
            return self._reject('insufficient_background_features')
        options = dict(winSize=(21, 21), maxLevel=3,
                       criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 20, .03))
        forward, forward_ok, forward_error = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **options)
        if forward is None:
            return self._reject('forward_flow_failed')
        backward, backward_ok, _ = cv2.calcOpticalFlowPyrLK(gray, previous, forward, None, **options)
        if backward is None:
            return self._reject('backward_flow_failed')
        source, target = points.reshape(-1, 2), forward.reshape(-1, 2)
        back = backward.reshape(-1, 2)
        errors = forward_error.reshape(-1)
        valid = (forward_ok.ravel().astype(bool) & backward_ok.ravel().astype(bool)
                 & np.isfinite(target).all(axis=1) & np.isfinite(back).all(axis=1)
                 & np.isfinite(errors) & (errors <= 30.)
                 & (np.linalg.norm(source-back, axis=1) <= 1.)
                 & (target[:, 0] >= 0) & (target[:, 0] < gray.shape[1])
                 & (target[:, 1] >= 0) & (target[:, 1] < gray.shape[0]))
        source, target = source[valid], target[valid]
        self.details['matches'] = len(source)
        if len(source) < 12:
            return self._reject('insufficient_consistent_matches')
        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=1.5,
            maxIters=500, confidence=.99, refineIters=5)
        if matrix is None or inlier_mask is None or not np.isfinite(matrix).all():
            return self._reject('transform_unavailable')
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        angle = abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        if (not .9 <= scale <= 1.1 or angle > 15.
                or abs(matrix[0, 2]) > .25*gray.shape[1]
                or abs(matrix[1, 2]) > .25*gray.shape[0]):
            return self._reject('excessive_motion')
        inliers = inlier_mask.ravel().astype(bool)
        count = int(np.count_nonzero(inliers))
        self.details['inliers'] = count
        if count < 12 or count/len(source) < .65:
            return self._reject('insufficient_inlier_support')
        background = source[inliers]
        spread = np.ptp(background, axis=0)/[gray.shape[1], gray.shape[0]]
        cells = np.floor(3*background/[gray.shape[1], gray.shape[0]]).astype(int)
        if min(spread) < .25 or len(np.unique(cells, axis=0)) < 4:
            return self._reject('background_not_spread')
        differences = background @ matrix[:, :2].T+matrix[:, 2]-target[inliers]
        residual = np.linalg.norm(differences, axis=1)
        self.details['residual_px'] = float(np.median(np.linalg.norm(differences/[sx, sy], axis=1)))
        if np.median(residual) > 1. or np.percentile(residual, 90) > 2.:
            return self._reject('excessive_residual')
        resize = np.diag([sx, sy])
        native = np.column_stack((np.linalg.solve(resize, matrix[:, :2] @ resize),
                                  np.linalg.solve(resize, matrix[:, 2])))
        self.details.update(valid=True, reason='background_verified')
        return native
