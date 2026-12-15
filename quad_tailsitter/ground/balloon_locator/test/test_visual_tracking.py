"""Deterministic observation replay: predictions never become measurements."""
from types import SimpleNamespace

import numpy as np
import pytest

from balloon_locator.visual_tracking import TemporalVisualTracker


def proposal(x, confidence=.9, y=200., size=40.):
    return SimpleNamespace(bbox=(x, y, size, size), confidence=confidence, class_id='red')


def step(tracker, stamp, observations=(), shape=(720, 1280)):
    roi = tracker.begin(shape, stamp)
    return roi, tracker.update(observations)


def confirmed():
    tracker = TemporalVisualTracker()
    for stamp, x in [(1., 300.), (1.1, 310.), (1.2, 320.)]:
        _, target = step(tracker, stamp, [proposal(x)])
    assert target is not None and target.source == 'detected'
    return tracker


def test_three_real_observations_confirm_then_short_miss_predicts_motion():
    tracker = confirmed()
    previous = tracker.target
    roi, target = step(tracker, 1.3)
    assert roi is not None and roi[2] >= 192
    assert target.source == 'predicted' and target.age_sec == pytest.approx(.1)
    assert target.bbox[0] > previous.bbox[0]
    assert np.isfinite(target.bbox).all()
    _, recovered = step(tracker, 1.4, [proposal(340.)])
    assert recovered.source == 'detected' and recovered.age_sec == 0.


def test_first_strong_candidate_uses_roi_before_confirmation():
    tracker = TemporalVisualTracker()
    assert step(tracker, 1., [proposal(300.)]) == (None, None)
    roi, target = step(tracker, 1.1, [proposal(310.)])
    assert roi is not None and target is None
    roi, target = step(tracker, 1.2, [proposal(320.)])
    assert roi is not None and target.source == 'detected'


def test_roi_expands_during_misses_and_full_frame_search_is_periodic():
    tracker = confirmed()
    first, _ = step(tracker, 1.3)
    expanded, _ = step(tracker, 1.4)
    assert expanded[2] >= first[2] and expanded[3] >= first[3]
    full, target = step(tracker, 1.8)
    assert full is None and target.source == 'predicted'


def test_weak_observations_recover_only_existing_track():
    unconfirmed = TemporalVisualTracker()
    for stamp in [1., 1.1, 1.2, 1.3]:
        assert step(unconfirmed, stamp, [proposal(300., .25)])[1] is None
    tracker = confirmed()
    _, target = step(tracker, 1.3, [proposal(330., .25)])
    assert target.source == 'detected' and target.confidence == .25


def test_far_distractor_cannot_replace_track_and_expiry_requires_reconfirmation():
    tracker = confirmed()
    _, target = step(tracker, 1.3, [proposal(1100., .99)])
    assert target.source == 'predicted' and target.bbox[0] < 400
    roi, target = step(tracker, 2.1, [proposal(1100., .99)])
    assert roi is None and target is None
    assert step(tracker, 2.2, [proposal(1100.)])[1] is None
    assert step(tracker, 2.3, [proposal(1100.)])[1].source == 'detected'


@pytest.mark.parametrize('distractor_bbox', [(280., 180., 80., 80.),
                                          (280., 210., 80., 20.)])
@pytest.mark.parametrize('reverse_order', [False, True])
def test_centered_large_or_distorted_box_does_not_steal_consistent_target(
        distractor_bbox, reverse_order):
    tracker = TemporalVisualTracker()
    for stamp in [1., 1.1, 1.2]:
        step(tracker, stamp, [proposal(300.)])
    observations = [proposal(310.), SimpleNamespace(
        bbox=distractor_bbox, confidence=.8, class_id='red')]
    if reverse_order:
        observations.reverse()
    _, target = step(tracker, 1.3, observations)
    assert target.source == 'detected' and target.confidence == .9
    assert target.bbox[2:] == pytest.approx((40., 40.))
    assert target.bbox[0] > 300.


@pytest.mark.parametrize('scale', [1.1, 1./1.1])
def test_approaching_or_receding_target_keeps_observed_track(scale):
    tracker = TemporalVisualTracker()
    for stamp in [1., 1.1, 1.2]:
        step(tracker, stamp, [proposal(300.)])
    previous_width = tracker.target.bbox[2]
    for index in range(1, 11):
        size = 40.*scale**index
        _, target = step(tracker, 1.2+.1*index,
                         [proposal(320.-size/2, y=220.-size/2, size=size)])
        assert target.source == 'detected' and target.age_sec == 0.
        assert (target.bbox[2]-previous_width)*(scale-1.) > 0
        previous_width = target.bbox[2]


def test_size_cost_does_not_reject_only_candidate_within_existing_gate():
    tracker = TemporalVisualTracker()
    for stamp in [1., 1.1, 1.2]:
        step(tracker, stamp, [proposal(300.)])
    _, target = step(tracker, 1.3, [proposal(280., y=180., size=80.)])
    assert target.source == 'detected' and target.age_sec == 0.
    assert target.bbox[2:] == pytest.approx((58., 58.))


@pytest.mark.parametrize('stamp,shape', [(1.1, (720, 1280)), (1.2, (720, 1280)),
                                       (1.3, (480, 640)), (5., (720, 1280))])
def test_clock_rollback_duplicate_shape_change_or_long_gap_resets(stamp, shape):
    tracker = confirmed()
    roi, target = step(tracker, stamp, [proposal(320.)], shape)
    assert roi is None and target is None


@pytest.mark.parametrize('stamp', [None, float('nan'), float('inf'), True])
def test_invalid_stamp_resets_without_producing_a_track(stamp):
    tracker = confirmed()
    assert step(tracker, stamp, [proposal(320.)]) == (None, None)


def test_pending_track_requires_consecutive_observations_and_reset_clears_it():
    tracker = TemporalVisualTracker()
    step(tracker, 1., [proposal(300.)])
    step(tracker, 1.1)
    assert step(tracker, 1.2, [proposal(300.)])[1] is None
    assert step(tracker, 1.3, [proposal(300.)])[1] is None
    tracker.reset()
    assert tracker.target is None
    assert step(tracker, 1.4, [proposal(300.)])[1] is None


def test_grace_is_bounded_and_config_values_checked():
    assert TemporalVisualTracker(grace_sec=8.).grace_sec == 2.
    for kwargs in [dict(grace_sec=-.1), dict(grace_sec=float('nan')),
                   dict(confirm_frames=0), dict(confirm_frames=True),
                   dict(confidence=True), dict(confidence=float('nan')),
                   dict(confidence=float('inf')), dict(confidence='0.5')]:
        with pytest.raises(ValueError):
            TemporalVisualTracker(**kwargs)


def test_zero_grace_keeps_observed_confirmation_but_never_extrapolates():
    tracker = TemporalVisualTracker(grace_sec=0.)
    for stamp in [1., 1.1, 1.2]:
        _, target = step(tracker, stamp, [proposal(300.)])
    assert target is not None and target.source == 'detected'
    assert step(tracker, 1.3, [proposal(300.)])[1].source == 'detected'
    assert step(tracker, 1.4)[1] is None
    assert step(tracker, 1.5, [proposal(300.)])[1] is None


def test_zero_grace_still_resets_a_long_input_gap():
    tracker = TemporalVisualTracker(grace_sec=0., confirm_frames=2)
    step(tracker, 1., [proposal(300.)])
    assert step(tracker, 1.1, [proposal(300.)])[1] is not None
    assert step(tracker, 3., [proposal(300.)])[1] is None


def test_repeated_weak_background_cannot_extend_identity_forever():
    tracker = confirmed()
    targets = []
    for stamp in np.arange(1.3, 3.31, .1):
        _, target = step(tracker, float(stamp), [proposal(330., .25)])
        targets.append(target)
    assert targets[0] is not None
    assert targets[-1] is None


def test_long_irregular_replay_preserves_finite_positive_covariance():
    tracker = TemporalVisualTracker()
    stamp = 1.
    for i in range(200):
        stamp += [.07, .12, .09][i % 3]
        _, target = step(tracker, stamp, [proposal(300.+10.*np.sin(stamp))])
        assert np.isfinite(tracker.covariance).all()
        assert np.linalg.eigvalsh(tracker.covariance).min() >= -1.e-8
        if i >= 2:
            assert target.source == 'detected'


@pytest.mark.parametrize('changing_aspect', [False, True])
def test_swaying_confirmed_target_keeps_current_observations(changing_aspect):
    tracker = TemporalVisualTracker()
    observed = 0
    for index in range(100):
        phase = 2.*np.pi*index*.1/1.2
        width = 40.+(6.*np.sin(phase) if changing_aspect else 0.)
        height = 40.+(6.*np.cos(phase) if changing_aspect else 0.)
        candidate = SimpleNamespace(
            bbox=(320.+40.*np.sin(phase)-width/2, 220.-height/2, width, height),
            confidence=.9, class_id='red')
        _, target = step(tracker, 1.+index*.1, [candidate])
        if index >= 2:
            assert target is not None and target.source == 'detected'
            assert target.age_sec == 0.
            observed += 1
        assert np.linalg.eigvalsh(tracker.covariance).min() >= -1.e-8
    assert observed == 98


def moving_confirmed():
    tracker = TemporalVisualTracker()
    for index in range(20):
        step(tracker, 1.+index*.1, [proposal(300.+index*8.)])
    assert tracker.target.source == 'detected'
    return tracker


@pytest.mark.parametrize('gap', [.1, .2, .29])
def test_recent_strong_reversal_reanchors_without_losing_confirmation(gap):
    tracker = moving_confirmed()
    count, size = tracker.count, tracker.size.copy()
    if gap > .1:
        assert step(tracker, 3.)[1].source == 'predicted'
    _, target = step(tracker, 2.9+gap, [proposal(437.)])
    assert target.source == 'detected' and target.age_sec == 0.
    assert tracker.count == count+1 and tracker.confirmed
    assert tracker.state == pytest.approx([457., 220., 0., 0.])
    assert tracker.covariance == pytest.approx(np.diag([64., 64., 14400., 14400.]))
    assert tracker.size == pytest.approx(size)
    assert tracker.last_strong == pytest.approx(2.9+gap)


@pytest.mark.parametrize('kind', ['weak', 'class', 'no_overlap', 'shape_jump',
                                 'old_observation', 'far_prediction'])
def test_reversal_reacquisition_remains_bounded(kind):
    tracker = moving_confirmed()
    candidate = proposal(437.)
    stamp = 3.
    if kind == 'weak':
        candidate.confidence = .25
    elif kind == 'class':
        candidate.class_id = 'other'
    elif kind == 'no_overlap':
        candidate.bbox = (427., 200., 40., 40.)
    elif kind == 'shape_jump':
        candidate.bbox = (437., 200., 19., 40.)
    elif kind == 'old_observation':
        stamp = 3.21
    elif kind == 'far_prediction':
        tracker.state[0] += 100.
    _, target = step(tracker, stamp, [candidate])
    assert target.source == 'predicted'
    assert tracker.count == 20 and tracker.last_observed == pytest.approx(2.9)


def test_competing_strong_reversal_and_forward_candidates_hold_identity():
    tracker = moving_confirmed()
    _, target = step(tracker, 3., [proposal(437., .99), proposal(460., .8)])
    assert target is None and tracker.ambiguous
    assert tracker.last_observed == pytest.approx(2.9)


def test_reanchor_preserves_size_smoothing_and_reset_clears_raw_observation():
    tracker = moving_confirmed()
    candidate = SimpleNamespace(bbox=(437., 200., 36., 44.),
                                confidence=.9, class_id='red')
    _, target = step(tracker, 3., [candidate])
    assert target.source == 'detected'
    assert tracker.state == pytest.approx([455., 222., 0., 0.])
    assert tracker.size == pytest.approx([38.2, 41.8])
    assert tracker.last_observed_bbox == candidate.bbox
    tracker.reset()
    assert tracker.last_observed_bbox is None


def small_moving_confirmed(size=4., fps=10.):
    tracker = TemporalVisualTracker()
    for index in range(20):
        step(tracker, 1.+index/fps, [proposal(300.+index*12., size=size)])
    assert tracker.target.source == 'detected'
    return tracker


@pytest.mark.parametrize('size', [4., 8.])
@pytest.mark.parametrize('fps', [10., 30.])
def test_small_fast_reversal_reanchors_after_two_fresh_unique_observations(size, fps):
    tracker = small_moving_confirmed(size, fps)
    count = tracker.count
    _, first = step(tracker, 1.+20/fps, [proposal(516., size=size)])
    assert first.source == 'predicted'
    _, second = step(tracker, 1.+21/fps, [proposal(504., size=size)])
    assert second.source == 'detected' and second.age_sec == 0.
    assert tracker.reacquired and not tracker.ambiguous
    assert tracker.count == count+1
    assert tracker.state == pytest.approx([504.+size/2, 200.+size/2, 0., 0.])
    assert tracker.last_observed_bbox == proposal(504., size=size).bbox
    step(tracker, 1.+22/fps, [proposal(492., size=size)])
    assert not tracker.reacquired


def decelerating_small_target():
    # Replay the 10 Hz screen-return simulation's 40 -> 5 px/frame slowdown.
    tracker = TemporalVisualTracker()
    for index in range(7):
        step(tracker, 1.+index*.1, [proposal(1238.-40.*index, size=4.)])
    assert tracker.confirmed and tracker.target.source == 'detected'
    return tracker


def test_two_strong_slowdown_observations_override_diverging_velocity_prediction():
    tracker = decelerating_small_target()
    count = tracker.count
    _, first = step(tracker, 1.7, [proposal(993., size=4.)])
    assert first.source == 'predicted' and not tracker.reacquired
    _, second = step(tracker, 1.8, [proposal(988., size=4.)])
    assert second.source == 'detected' and second.age_sec == 0.
    assert tracker.reacquired and not tracker.ambiguous
    assert tracker.count == count+1
    assert tracker.state == pytest.approx([990., 202., 0., 0.])
    for index in range(1, 11):
        _, target = step(tracker, 1.8+index*.1, [proposal(988.-5.*index, size=4.)])
        assert target.source == 'detected' and target.age_sec == 0.


@pytest.mark.parametrize('first_x,second_x', [(1008., 1008.), (993., 1050.), (993., 1042.)])
def test_slowdown_reanchor_still_requires_bounded_first_and_consistent_second(first_x, second_x):
    tracker = decelerating_small_target()
    count = tracker.count
    # Respectively: first far from prediction, second far from last observation,
    # or second far from pending despite still being near the last observation.
    for stamp, x in ((1.7, first_x), (1.8, second_x)):
        _, target = step(tracker, stamp, [proposal(x, size=4.)])
        assert target.source == 'predicted' and not tracker.reacquired
        assert tracker.count == count


@pytest.mark.parametrize('interruption', ['miss', 'weak', 'class', 'size', 'far', 'duplicate'])
def test_pending_small_reversal_requires_fresh_consistent_strong_observations(interruption):
    tracker = small_moving_confirmed()
    step(tracker, 3., [proposal(516., size=4.)])
    candidate = proposal(504., size=4.)
    stamp = 3.1
    if interruption == 'weak':
        candidate.confidence = .25
    elif interruption == 'class':
        candidate.class_id = 'other'
    elif interruption == 'size':
        candidate.bbox = (504., 200., 12., 12.)
    elif interruption == 'far':
        candidate.bbox = (1100., 200., 4., 4.)
    elif interruption == 'duplicate':
        stamp = 3.
    _, target = step(tracker, stamp, [] if interruption == 'miss' else [candidate])
    assert not tracker.reacquired
    assert target is None or target.source == 'predicted'
    # A later valid candidate must not reuse the interrupted first sample.
    _, target = step(tracker, 3.2, [proposal(516., size=4.)])
    assert not tracker.reacquired
    assert target is None or target.source == 'predicted'


@pytest.mark.parametrize('reverse_order', [False, True])
def test_competing_small_targets_latch_ambiguity_beyond_track_timeout(reverse_order):
    tracker = small_moving_confirmed()
    choices = [proposal(516., size=4.), proposal(540., .99, size=4.)]
    if reverse_order:
        choices.reverse()
    assert step(tracker, 3., choices)[1] is None
    assert tracker.ambiguous and not tracker.reacquired
    # A single surviving candidate, even after a long gap, is not proof of identity.
    for stamp in (3.1, 3.8, 4.7, 6.):
        assert step(tracker, stamp, [proposal(540., size=4.)])[1] is None
        assert tracker.ambiguous
    tracker.reset()
    assert not tracker.ambiguous and not tracker.reacquired


@pytest.mark.parametrize('bad_stamp,shape', [(3., (720,1280)), (2., (720,1280)),
                                          (float('nan'), (720,1280)), (3.1, (480,640))])
def test_invalid_or_replayed_input_cannot_release_ambiguity(bad_stamp, shape):
    tracker = small_moving_confirmed()
    step(tracker, 3., [proposal(516., size=4.), proposal(540., size=4.)])
    assert step(tracker, bad_stamp, [proposal(540., size=4.)], shape)[1] is None
    assert tracker.ambiguous
    assert step(tracker, 3.1, [proposal(540., size=4.)])[1] is None
    assert tracker.ambiguous


def test_ambiguity_requires_continuous_strong_candidate_absence_then_reconfirmation():
    tracker = small_moving_confirmed()
    step(tracker, 3., [proposal(516., size=4.), proposal(540., size=4.)])
    step(tracker, 3.1)
    step(tracker, 3.5, [proposal(540., size=4.)])  # Restart the absence interval.
    for stamp in (3.6, 3.9, 4.3):
        assert step(tracker, stamp, [proposal(540., .25, size=4.)])[1] is None
        assert tracker.ambiguous
    assert step(tracker, 4.5)[1] is None
    assert not tracker.ambiguous
    assert step(tracker, 4.6, [proposal(540., size=4.)])[1] is None
    assert step(tracker, 4.7, [proposal(540., size=4.)])[1] is None
    assert step(tracker, 4.8, [proposal(540., size=4.)])[1].source == 'detected'


def test_duplicate_boxes_do_not_create_target_ambiguity():
    tracker = small_moving_confirmed()
    _, target = step(tracker, 3., [proposal(540., size=4.), proposal(540.2, .8, size=4.)])
    assert target.source == 'detected' and not tracker.ambiguous


def test_input_gap_is_not_evidence_of_continuous_candidate_absence():
    tracker = small_moving_confirmed()
    step(tracker, 3., [proposal(516., size=4.), proposal(540., size=4.)])
    assert step(tracker, 4.)[1] is None and tracker.ambiguous
    assert step(tracker, 4.5)[1] is None and tracker.ambiguous
    assert step(tracker, 4.9)[1] is None and not tracker.ambiguous


def stationary_confirmed():
    tracker = TemporalVisualTracker()
    for stamp in (1., 1.1, 1.2):
        step(tracker, stamp, [proposal(300.)])
    return tracker


def test_camera_translation_keeps_large_shift_association_and_no_velocity_at_stop():
    tracker = stationary_confirmed()
    for index in range(1, 5):
        tracker.begin((720, 1280), 1.2+index*.1,
                      camera_motion=np.array([[1., 0., 100.], [0., 1., -15.]]))
        target = tracker.update([proposal(300.+100*index, y=200.-15*index)])
        assert target.source == 'detected' and target.age_sec == 0.
        assert tracker.state[2:] == pytest.approx([0., 0.], abs=1.e-10)
    expected = target.bbox
    tracker.begin((720, 1280), 1.7, camera_motion=np.array([[1., 0., 0.], [0., 1., 0.]]))
    predicted = tracker.update([])
    assert predicted.source == 'predicted' and predicted.bbox == pytest.approx(expected)
    assert tracker.search_bbox == pytest.approx(expected)


def test_camera_motion_across_misses_moves_search_reference_not_raw_observation():
    tracker = stationary_confirmed()
    original = tracker.last_observed_bbox
    count, observed, strong = tracker.count, tracker.last_observed, tracker.last_strong
    for index in range(1, 4):
        tracker.begin((720, 1280), 1.2+.1*index,
                      camera_motion=((1., 0., 80.), (0., 1., 10.)))
        target = tracker.update([])
        assert target.source == 'predicted' and target.age_sec == pytest.approx(.1*index)
        assert tracker.search_reference_bbox == pytest.approx((300.+80*index, 200.+10*index, 40., 40.))
        assert tracker.search_bbox == pytest.approx(tracker.search_reference_bbox)
        assert tracker.last_observed_bbox == original
        assert (tracker.count, tracker.last_observed, tracker.last_strong) == (count, observed, strong)
    tracker.begin((720, 1280), 1.6, camera_motion=((1., 0., 80.), (0., 1., 10.)))
    current = proposal(620., y=240.)
    assert tracker.update([current]).source == 'detected'
    assert tracker.search_reference_bbox == tracker.last_observed_bbox == current.bbox
    tracker.begin((720, 1280), 2.5, camera_motion=((1., 0., 80.), (0., 1., 10.)))
    assert tracker.update([]) is None
    assert tracker.search_bbox is tracker.search_reference_bbox is tracker.last_observed_bbox is None


def test_camera_affine_transforms_residual_velocity_size_and_keeps_covariance_psd():
    tracker = moving_confirmed()
    state, size, covariance = tracker.state.copy(), tracker.size.copy(), tracker.covariance.copy()
    linear = np.array([[1.02, -.08], [.08, 1.02]])
    shift = np.array([20., -10.])
    motion = np.column_stack((linear, shift))
    transition = np.eye(4)
    transition[0, 2] = transition[1, 3] = .1
    tracker.begin((720, 1280), 3., camera_motion=motion)
    assert tracker.state[:2] == pytest.approx(linear @ (transition @ state)[:2]+shift)
    assert tracker.state[2:] == pytest.approx(linear @ state[2:])
    assert tracker.size == pytest.approx(np.abs(linear) @ size)
    assert np.isfinite(tracker.covariance).all()
    assert np.linalg.eigvalsh(tracker.covariance).min() >= -1.e-8
    assert np.trace(tracker.covariance) > np.trace(covariance)
    assert tracker.update([]).source == 'predicted'


def test_alternating_camera_rotation_does_not_inflate_unobserved_box():
    tracker = stationary_confirmed()
    tracker.grace_sec = 2.
    center = tracker.state[:2].copy()
    observed = tracker.last_observed_bbox
    size = tracker.size.copy()
    for index in range(20):
        angle = np.deg2rad(5. if index % 2 == 0 else -5.)
        linear = np.array([[np.cos(angle), -np.sin(angle)],
                           [np.sin(angle), np.cos(angle)]])
        tracker.begin((720, 1280), 1.2+(index+1)*.09,
                      camera_motion=np.column_stack((linear, center-linear @ center)))
        predicted = tracker.update([])
        assert predicted.source == 'predicted'
        assert tracker.last_observed_bbox == observed
        if index % 2:
            assert tracker.size == pytest.approx(size)
            assert tracker.search_reference_bbox == pytest.approx(observed)
            assert tracker.search_bbox == pytest.approx(observed)
    assert predicted.age_sec == pytest.approx(1.8) and tracker.count == 3
    candidate = proposal(300.)
    tracker.begin((720, 1280), 3.1)
    assert tracker.update([candidate]).source == 'detected'


def test_camera_shift_keeps_reversal_reference_and_pending_candidate_in_current_view():
    tracker = small_moving_confirmed()
    tracker.begin((720, 1280), 3., camera_motion=((1., 0., 100.), (0., 1., 0.)))
    assert tracker.update([proposal(616., size=4.)]).source == 'predicted'
    assert tracker._pending_reacquire == proposal(616., size=4.).bbox
    tracker.begin((720, 1280), 3.1, camera_motion=((1., 0., 100.), (0., 1., 0.)))
    target = tracker.update([proposal(704., size=4.)])
    assert target.source == 'detected' and tracker.reacquired
    assert tracker.search_reference_bbox == tracker.last_observed_bbox == proposal(704., size=4.).bbox


@pytest.mark.parametrize('motion', [
    [[1., 0.], [0., 1.]], [[1., 0., float('nan')], [0., 1., 0.]],
    [[1., 0., 0.], [0., 0., 0.]], [[-1., 0., 0.], [0., 1., 0.]],
    [[3., 0., 0.], [0., 3., 0.]], [[.1, 0., 0.], [0., .1, 0.]],
    [[1., 0., 1.e200], [0., 1., 0.]], 'invalid',
])
def test_invalid_camera_motion_is_ignored_without_refreshing_observation(motion):
    tracker, reference = stationary_confirmed(), stationary_confirmed()
    tracker.begin((720, 1280), 1.3, camera_motion=motion)
    reference.begin((720, 1280), 1.3)
    assert tracker.update([]) == reference.update([])
    assert tracker.state == pytest.approx(reference.state)
    assert tracker.covariance == pytest.approx(reference.covariance)
    assert tracker.last_observed == 1.2 and tracker.count == 3


def test_unknown_camera_motion_and_miss_cannot_reuse_old_coordinate_epoch():
    tracker = stationary_confirmed()
    assert tracker.begin((720, 1280), 1.3, camera_motion_unknown=True) is None
    assert tracker.search_bbox is None
    assert tracker.update([]) is None
    assert tracker.state is tracker.last_observed_bbox is tracker.search_reference_bbox is None
    tracker.begin((720, 1280), 1.4, camera_motion=((1., 0., 100.), (0., 1., 0.)))
    assert tracker.update([]) is None
    for index in range(3):
        _, target = step(tracker, 1.5+index*.1, [proposal(700.)])
        assert (target is not None) is (index == 2)


def test_unknown_camera_motion_with_actual_observations_confirms_without_fake_velocity():
    tracker = TemporalVisualTracker()
    for index in range(8):
        stamp = 1.+index*.1
        current = proposal(300.+10*index)
        assert tracker.begin((720, 1280), stamp, camera_motion_unknown=True) is None
        target = tracker.update([current])
        assert (target is not None) is (index >= 2)
        assert tracker.count == index+1 and tracker.last_observed == stamp
        assert tracker.state == pytest.approx([320.+10*index, 220., 0., 0.])
        assert tracker.search_reference_bbox == tracker.last_observed_bbox == current.bbox
        assert tracker.search_bbox == pytest.approx(current.bbox)
        if target is not None:
            assert target.source == 'detected' and target.age_sec == 0.
