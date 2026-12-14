"""Single visual target with bounded constant-velocity prediction, never range.

All coordinates refer to the original, unmirrored image. Optional background
motion moves the search prediction, never a measured observation. Reconnects,
zoom changes and stale frames must reset it. Its uncertainty is an
association/search heuristic, not metric covariance.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class VisualTarget:
    bbox: tuple
    confidence: float
    class_id: str
    source: str
    age_sec: float


class TemporalVisualTracker:
    def __init__(self, *, confidence=.5, grace_sec=.8, confirm_frames=3):
        if (isinstance(grace_sec, bool) or not isinstance(grace_sec, (int, float))
                or not math.isfinite(grace_sec) or grace_sec < 0
                or isinstance(confirm_frames, bool) or not isinstance(confirm_frames, int)
                or confirm_frames < 1 or isinstance(confidence, bool)
                or not isinstance(confidence, (int, float)) or not math.isfinite(confidence)
                or not 0 < confidence <= 1):
            raise ValueError('invalid_visual_tracking_configuration')
        self.confidence = confidence
        self.grace_sec = min(float(grace_sec), 2.)
        self.confirm_frames = confirm_frames
        self.reset()

    def reset(self, *, preserve_ambiguity=False):
        # Input discontinuities must not silently choose a new identity. An
        # explicit reset clears this latch; class_id survives an internal reset.
        self.ambiguous = preserve_ambiguity and getattr(self, 'ambiguous', False)
        self.reacquired = False
        self._ambiguity_empty_since = self._pending_reacquire = None
        self.target = self.state = self.covariance = None
        self.last_stamp = self.last_observed = self.last_strong = None
        self.last_observed_bbox = self.search_reference_bbox = None
        self._size_axes = self._search_corners = None
        self.last_full_search = None
        self.shape = None
        self.count = 0
        self.ready = False
        self._camera_motion_unknown = False

    @property
    def confirmed(self):
        return self.state is not None and self.count >= self.confirm_frames

    @property
    def search_bbox(self):
        """Unclipped current prediction; never an observed diameter."""
        if self.state is None or self.ambiguous or self._camera_motion_unknown:
            return None
        return tuple(map(float, np.r_[self.state[:2]-self.size/2, self.size]))

    def _apply_camera_motion(self, motion):
        if motion is None:
            return
        try:
            if np.iscomplexobj(motion):
                return
            motion = np.asarray(motion, dtype=float)
            if motion.shape != (2, 3) or not np.isfinite(motion).all():
                return
            linear, translation = motion[:, :2], motion[:, 2]
            scales = np.linalg.svd(linear, compute_uv=False)
            if (scales.min() < .5 or scales.max() > 2. or np.linalg.det(linear) <= 0.
                    or np.max(np.abs(translation)) > np.hypot(*self.shape)):
                return
        except (TypeError, ValueError, OverflowError, np.linalg.LinAlgError):
            return
        self.state[:2] = linear @ self.state[:2]+translation
        self.state[2:] = linear @ self.state[2:]  # Residual object motion, never translation/dt.
        jacobian = np.zeros((4, 4))
        jacobian[:2, :2] = jacobian[2:, 2:] = linear
        self.covariance = jacobian @ self.covariance @ jacobian.T
        self.covariance[:2, :2] += np.eye(2)*4.  # Bounded 2 px GMC uncertainty; not metric calibration.
        # Keep transformed axes/corners across misses. Re-warping an AABB would
        # inflate it on every rotation even when the camera turns back again.
        self._size_axes = linear @ self._size_axes
        self.size = np.abs(self._size_axes).sum(axis=1)
        self._search_corners = self._search_corners @ linear.T+translation
        low, high = self._search_corners.min(axis=0), self._search_corners.max(axis=0)
        self.search_reference_bbox = tuple(map(float, np.r_[low, high-low]))

        def warp_box(box):
            if box is None:
                return None
            x, y, width, height = box
            center = linear @ np.array([x+width/2, y+height/2])+translation
            size = np.abs(linear) @ np.array([width, height])
            return tuple(map(float, np.r_[center-size/2, size]))

        self._pending_reacquire = warp_box(self._pending_reacquire)

    def begin(self, shape, stamp, camera_motion=None, camera_motion_unknown=False):
        """Predict once per fresh image and return an optional original-pixel ROI."""
        self.ready = False
        self.reacquired = False
        if (isinstance(stamp, bool) or not isinstance(stamp, (int, float))
                or not math.isfinite(stamp)):
            self.reset(preserve_ambiguity=True)
            return None
        shape = tuple(shape[:2])
        if (self.shape != shape or (self.last_stamp is not None
                and (stamp <= self.last_stamp or stamp-self.last_stamp > max(.8, self.grace_sec)))
                or (not self.ambiguous and self.grace_sec > 0 and self.last_observed is not None
                    and stamp-self.last_observed > self.grace_sec)):
            self.reset(preserve_ambiguity=True)
        dt = 0. if self.last_stamp is None else stamp-self.last_stamp
        self.last_stamp, self.shape, self.ready = float(stamp), shape, True
        self._camera_motion_unknown = bool(camera_motion_unknown)
        if self.ambiguous:
            return None  # Search broadly without advancing a disputed identity.
        if self.state is not None:
            transition = np.eye(4)
            transition[0, 2] = transition[1, 3] = dt
            acceleration = np.array([[dt*dt/2, 0], [0, dt*dt/2], [dt, 0], [0, dt]])
            self.state = transition @ self.state
            self.covariance = (transition @ self.covariance @ transition.T
                               + acceleration @ acceleration.T * 120.**2)
            if not self._camera_motion_unknown:
                self._apply_camera_motion(camera_motion)
        if self._camera_motion_unknown:
            self.last_full_search = stamp
            return None
        if (self.state is None or self.last_full_search is None
                or stamp-self.last_full_search >= .5):
            self.last_full_search = stamp
            return None
        # A first strong candidate also gets a crop: otherwise a tiny object
        # discovered by periodic tiles cannot get consecutive confirmations.
        # Native-pixel crop is resized only by YOLO. Covariance and elapsed misses
        # enlarge it; full-frame inference every 0.5 s keeps recovery bounded.
        height, width = shape
        std = np.sqrt(np.maximum(0., np.diag(self.covariance)[:2]))
        span = np.maximum(192., self.size*3. + 6.*std)
        crop_w, crop_h = min(width, math.ceil(span[0])), min(height, math.ceil(span[1]))
        x = int(np.clip(math.floor(self.state[0]-crop_w/2), 0, width-crop_w))
        y = int(np.clip(math.floor(self.state[1]-crop_h/2), 0, height-crop_h))
        if crop_w == width and crop_h == height:
            self.last_full_search = stamp
            return None
        return x, y, crop_w, crop_h

    def _set_observed_box(self, box):
        self.last_observed_bbox = self.search_reference_bbox = box
        self._camera_motion_unknown = False
        self._size_axes = np.diag(self.size)
        x, y, width, height = box
        self._search_corners = np.array([[x, y], [x+width, y],
                                        [x+width, y+height], [x, y+height]])

    def _start(self, proposal):
        x, y, width, height = proposal.bbox
        self.state = np.array([x+width/2, y+height/2, 0., 0.])
        self.covariance = np.diag([8.**2, 8.**2, 120.**2, 120.**2])
        self.size = np.array([width, height])
        self.class_id, self.score = proposal.class_id, proposal.confidence
        self.last_observed = self.last_strong = self.last_stamp
        self._set_observed_box(proposal.bbox)
        self.count = 1

    def _associate(self, proposals):
        best, best_cost = None, float('inf')
        for proposal in proposals:
            x, y, width, height = proposal.bbox
            ratio = np.array([width, height])/self.size
            weak = proposal.confidence < self.confidence
            if (proposal.class_id != self.class_id or np.any(ratio < .5) or np.any(ratio > 2.)
                    or (weak and (not self.confirmed
                                  or self.last_stamp-self.last_strong > self.grace_sec))):
                continue
            delta = np.array([x+width/2, y+height/2])-self.state[:2]
            noise = max(3., .05*max(self.size))**2/max(proposal.confidence, .15)
            innovation = self.covariance[:2, :2]+np.eye(2)*noise
            cost = float(delta @ np.linalg.solve(innovation, delta))
            # Covariance growth must not permit a distant distractor to steal
            # the existing identity during a brief occlusion.
            if cost > 9.21 or np.linalg.norm(delta) > max(48., max(self.size)*1.5):
                continue
            # Rank size and aspect continuity as well as center proximity. A
            # doubled/halved side contributes 4; this is a soft image-space
            # heuristic, not another gate, so genuine scale changes can pass.
            size_change = np.log2(ratio)
            cost += 4.*float(size_change @ size_change)
            cost += .25*(1.-proposal.confidence)
            if cost < best_cost:
                best, best_cost = proposal, cost
        return best

    def _recent_overlap(self, proposals):
        # A direction reversal can disagree with a confident velocity estimate.
        # Only a recent, overlapping strong observation may reset that estimate;
        # ordinary association always gets first choice.
        if (not self.confirmed or self.search_reference_bbox is None
                or self.last_stamp-self.last_observed > min(.3, self.grace_sec)):
            return None
        px, py, pw, ph = self.search_reference_bbox
        previous_center = np.array([px+pw/2, py+ph/2])
        bound = max(48., max(self.size)*1.5)
        best, best_overlap = None, .25
        for proposal in proposals:
            x, y, width, height = proposal.bbox
            ratio = np.array([width, height])/self.size
            center = np.array([x+width/2, y+height/2])
            if (proposal.confidence < self.confidence or proposal.class_id != self.class_id
                    or np.any(ratio < .5) or np.any(ratio > 2.)
                    or np.linalg.norm(center-previous_center) > bound
                    or np.linalg.norm(center-self.state[:2]) > bound):
                continue
            intersection = (max(0., min(x+width, px+pw)-max(x, px))
                            * max(0., min(y+height, py+ph)-max(y, py)))
            overlap = intersection/(width*height+pw*ph-intersection)
            if overlap >= best_overlap:
                best, best_overlap = proposal, overlap
        return best

    def _nearby_strong(self, proposals):
        """Distinct similar candidates near the last observation or prediction."""
        if not self.confirmed or self.search_reference_bbox is None:
            return []
        px, py, pw, ph = self.search_reference_bbox
        previous = np.array([px+pw/2, py+ph/2])
        bound = max(48., max(self.size)*1.5)
        nearby = []
        for proposal in proposals:
            x, y, width, height = proposal.bbox
            ratio = np.array([width, height])/self.size
            center = np.array([x+width/2, y+height/2])
            if (proposal.confidence < self.confidence or proposal.class_id != self.class_id
                    or np.any(ratio < .75) or np.any(ratio > 4./3.)
                    or min(np.linalg.norm(center-previous),
                           np.linalg.norm(center-self.state[:2])) > bound):
                continue
            duplicate = False
            for other in nearby:
                ox, oy, ow, oh = other.bbox
                intersection = (max(0., min(x+width, ox+ow)-max(x, ox))
                                * max(0., min(y+height, oy+oh)-max(y, oy)))
                if intersection/(width*height+ow*oh-intersection) > .5:
                    duplicate = True
                    break
            if not duplicate:
                nearby.append(proposal)
        return nearby

    def _consecutive_reversal(self, nearby):
        """Two bounded fresh strong observations may replace a bad velocity."""
        pending, self._pending_reacquire = self._pending_reacquire, None
        if len(nearby) != 1 or self.last_stamp-self.last_observed > min(.3, self.grace_sec):
            return None
        proposal = nearby[0]
        x, y, width, height = proposal.bbox
        center = np.array([x+width/2, y+height/2])
        px, py, pw, ph = self.search_reference_bbox
        bound = max(48., max(self.size)*1.5)
        if np.linalg.norm(center-[px+pw/2, py+ph/2]) > bound:
            return None
        if pending is not None:
            px, py, pw, ph = pending
            ratio = np.array([width/pw, height/ph])
            if (np.all(ratio >= .75) and np.all(ratio <= 4./3.)
                    and np.linalg.norm(center-[px+pw/2, py+ph/2]) <= bound):
                return proposal
        # The first candidate must be near both the observation and prediction.
        # A second consistent observation can correct a velocity now diverging
        # after a sudden slowdown; its distance from the last observation is
        # still bounded above, and competing candidates are rejected by update.
        if np.linalg.norm(center-self.state[:2]) <= bound:
            self._pending_reacquire = proposal.bbox
        return None

    def update(self, proposals):
        self.target = None
        if not self.ready:
            return None
        self.ready = False
        if self.ambiguous:
            # One survivor is not proof of identity. Weak detections do not
            # prolong the latch, but fresh strong same-class candidates do.
            if any(p.class_id == self.class_id and p.confidence >= self.confidence for p in proposals):
                self._ambiguity_empty_since = None
            else:
                if self._ambiguity_empty_since is None:
                    self._ambiguity_empty_since = self.last_stamp
                if self.last_stamp-self._ambiguity_empty_since >= self.grace_sec:
                    self.reset()
            return None
        nearby = self._nearby_strong(proposals)
        if len(nearby) > 1:
            self.ambiguous = True
            self._pending_reacquire = None
            return None
        accepted = self._associate(proposals) if self.state is not None else None
        reanchor = self._camera_motion_unknown
        if self.state is not None and accepted is None:
            accepted = self._recent_overlap(proposals)
            if accepted is None:
                accepted = self._consecutive_reversal(nearby)
            reanchor = accepted is not None
        if self._camera_motion_unknown and self.state is not None and accepted is None:
            # GMC's next pair starts at this frame. Without a current target
            # observation, old geometry cannot be carried into that new epoch.
            self.reset(preserve_ambiguity=True)
            return None
        if self.state is not None and accepted is not None:
            self._pending_reacquire = None
            x, y, width, height = accepted.bbox
            if reanchor:
                self.reacquired = True
                self.state = np.array([x+width/2, y+height/2, 0., 0.])
                self.covariance = np.diag([8.**2, 8.**2, 120.**2, 120.**2])
            else:
                noise = np.eye(2)*max(3., .05*max(self.size))**2/max(accepted.confidence, .15)
                gain = np.linalg.solve(self.covariance[:2, :2]+noise, self.covariance[:2, :]).T
                self.state += gain @ (np.array([x+width/2, y+height/2])-self.state[:2])
                residual = np.eye(4)
                residual[:, :2] -= gain
                # Joseph form preserves positive semidefiniteness after many updates.
                self.covariance = residual @ self.covariance @ residual.T+gain @ noise @ gain.T
            self.size = .55*self.size+.45*np.array([width, height])
            self.last_observed, self.score = self.last_stamp, accepted.confidence
            self._set_observed_box(accepted.bbox)
            if accepted.confidence >= self.confidence:
                self.last_strong = self.last_stamp
            self.count += 1
        elif not self.confirmed:
            self.state = self.covariance = None
            self.count = 0
            strong = [p for p in proposals if p.confidence >= self.confidence]
            if strong:
                accepted = max(strong, key=lambda p: p.confidence)
                self._start(accepted)
        if not self.confirmed:
            return None
        age = self.last_stamp-self.last_observed
        if age > self.grace_sec:
            self.reset()
            return None
        height, width = self.shape
        left, top = np.maximum(0., self.state[:2]-self.size/2)
        right, bottom = np.minimum([width, height], self.state[:2]+self.size/2)
        if right <= left or bottom <= top:
            self.reset()
            return None
        self.target = VisualTarget((float(left), float(top), float(right-left), float(bottom-top)),
                                   float(self.score), self.class_id,
                                   'detected' if accepted is not None else 'predicted', float(age))
        return self.target
