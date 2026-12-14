"""Execute an accepted MC curve against explicit FC feedback, without device IO.

The caller supplies monotonic receipt times and sends returned command events.
After each successful setpoint send it calls observe_setpoint_sent. Feedback
includes actual mode/arm channel readiness, pending_control_command for all
unresolved sends, last_control_ack from actual final command replies (not
IN_PROGRESS), and
last_control_finished when a send completes or fails (including timeout). These
transport observations must not be synthesized from returned command events.
No FC connection, ARM, or mode change occurs merely by importing this module.
Simulation and this controller share the OFFBOARD start decisions and sampler.
"""
from copy import deepcopy
import hashlib
import math

import numpy as np

from jol_perception.mavros_adapter import home_return_plan
from jol_perception.offboard_start import arming_action, start_block_reason
from jol_perception.static_flight_core import flight_frame

from .field_trajectory import sample_fc, validate_execution_plan
from .station_prepare import compact, normalize


class FieldExecution:
    """One approved curve and FC reference, never replaced during its execution.

    Invoke tick at 50 Hz on the Pi. This state machine does not certify hardware
    readiness: its feedback must come from a validated FC receiver, not defaults.
    """

    def __init__(self, envelope, reference, limits, *, now=0.):
        self.envelope = normalize(envelope)
        self.reference, self.limits = deepcopy(reference), deepcopy(limits)
        validate_execution_plan(self.envelope['plan'], self.reference, self.limits)
        self.origin, self.rotation = flight_frame(dict(self.reference,
            controller_ready=True, setpoint_frame='jol/flight_ned'))
        self.approval_sha256 = hashlib.sha256(compact(dict(envelope=self.envelope,
            reference=self.reference, limits=self.limits)).encode()).hexdigest()
        self.created = self._time(now)
        self.phase, self.reason = 'prepared', ''
        self.last_tick = self.stream_start = self.start_time = self.route_start = None
        self.last_setpoint_sent = self.last_command_issued = self.mode_requested_at = None
        self.arm_requested = False
        self.hold = self.launch_home = self.return_plan = None
        self.dwell = self.braking_start = self.return_start = None
        self.last_stop_request = None
        self.stop_requested = None
        self.outcome = 'completed'
        self.pending = []
        self._fc_session_id = None

    @staticmethod
    def _time(value):
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0.
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError('finite_nonnegative_clock_required')
        return float(value)

    def _feedback(self, value, now, *, allow_pending=False):
        """Receipt freshness is independent of target wall time and camera origin."""
        try:
            if not isinstance(value, dict) or value.get('fc_epoch') != self.reference['fc_epoch']:
                return False
            pending = value.get('reference_pending', False)
            if pending is not False and not (allow_pending and pending is True):
                return False
            for key, age in (('position_received', .3), ('velocity_received', .3),
                             ('state_received', 2.), ('landed_received', 2.)):
                if not 0. <= now-self._time(value[key]) <= age:
                    return False
            if abs(value['position_received']-value['velocity_received']) > .1:
                return False
            if (any(type(value[key]) is not bool for key in ('connected', 'armed', 'landed', 'mode_ack',
                    'mode_service_ready', 'arm_service_ready', 'pending_control_command'))
                    or value['connected'] is not True or type(value['system_status']) is not int
                    or not isinstance(value['mode'], str)
                    or self._time(value['last_control_ack']) > now
                    or self._time(value['last_control_finished']) > now
                    or (not value['pending_control_command']
                        and value['last_control_ack'] > value['last_control_finished'])):
                return False
            for key in ('position_ned', 'velocity_ned'):
                row = value[key]
                if (not isinstance(row, (list, tuple)) or len(row) != 3
                        or any(type(x) not in (int, float) or not math.isfinite(x) for x in row)):
                    return False
            session_id = value.get('fc_session_id')
            if (pending is False and self._fc_session_id is None
                    and type(session_id) is str and session_id.strip()
                    and value.get('boot_continuity_valid') is True):
                self._fc_session_id = session_id
            return True
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _reference_review(self, feedback, now):
        """Allow one short receiver review without issuing an unverified PVA."""
        try:
            since = self._time(feedback['reference_pending_since'])
            return (self.phase in ('tracking', 'braking', 'returning')
                    and feedback.get('reference_pending') is True
                    and type(feedback.get('reference_reset_count')) is int
                    and feedback['reference_reset_count'] == 0
                    and since <= now <= since+.1
                    and self._fc_session_id is not None
                    and type(feedback.get('fc_session_id')) is str
                    and feedback['fc_session_id'] == self._fc_session_id
                    and feedback.get('boot_continuity_valid') is True
                    and self._feedback(feedback, now, allow_pending=True)
                    and feedback['armed'] and feedback['mode'] == 'OFFBOARD'
                    and not self.pending and self._control_idle(feedback, now))
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _observed_ground(self, feedback, now):
        # No disarm based on a stale pose, old FC epoch or absent landed report.
        return self._feedback(feedback, now) and feedback['landed']

    def _observed_disarmed_without_pose(self, feedback, now, *, confirming=False):
        """Native auto-disarm can finish Stop after an estimator origin reset/gap.

        This proof permits termination only, never a DISARM command or setpoint.
        The FC connection must match the previous reference. After an ODOM-only
        gap, the adapter's separate stop handshake can replace boot continuity
        for termination only; the coordinate reference remains invalid.
        """
        try:
            if not isinstance(feedback, dict):return False
            proof = (feedback.get('stop_confirmation_pending') is True if confirming else
                     feedback.get('boot_continuity_valid') is True
                     or feedback.get('stop_confirmed') is True)
            if (self._fc_session_id is None
                    or type(feedback.get('fc_session_id')) is not str
                    or feedback['fc_session_id'] != self._fc_session_id
                    or not proof
                    or feedback.get('connected') is not True
                    or feedback.get('armed') is not False or feedback.get('landed') is not True
                    or type(feedback.get('pending_control_command')) is not bool):
                return False
            if ((confirming or feedback.get('boot_continuity_valid') is not True)
                    and (type(feedback.get('system_status')) is not int
                         or feedback['system_status'] not in (0, 3)
                         or feedback.get('mode') not in ('OFFBOARD', 'AUTO.LAND', 'POSCTL'))):
                return False
            if any(not 0. <= now-self._time(feedback[key]) <= age
                   for key, age in (('position_received', .3), ('velocity_received', .3),
                                    ('state_received', 2.), ('landed_received', 2.))):
                return False
            ack, finished = (self._time(feedback[key])
                             for key in ('last_control_ack', 'last_control_finished'))
            return (max(ack, finished) <= now
                    and (feedback['pending_control_command'] or ack <= finished))
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def _control_idle(self, feedback, now):
        try:
            finished = self._time(feedback['last_control_finished'])
            return (feedback['pending_control_command'] is False and finished <= now
                    and (self.last_command_issued is None or finished >= self.last_command_issued))
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    def observe_setpoint_sent(self, now):
        """Called by the transport only after it successfully sends a setpoint."""
        now = self._time(now)
        if (self.stream_start is None or self.last_setpoint_sent is None
                or not 0. <= now-self.last_setpoint_sent <= .2):
            self.stream_start = now
        self.last_setpoint_sent = now

    def _start_reason(self, now, feedback, wall_time):
        fresh = self._feedback(feedback, now)
        if self.phase != 'prepared':
            return 'already_started_or_released'
        if now-self.created > 30.:
            return 'prepared_execution_expired'
        if not fresh:
            return 'fresh_matching_FC_reference_required'
        if feedback.get('command_error'):
            return 'FC_command_channel_failed'
        target_age = self._time(wall_time)-self.envelope['target_stamp_sec']
        if not 0. <= target_age <= self.limits['max_target_age_s']:
            return 'target_observation_expired_or_future'
        home = sample_fc(self.envelope['plan'], 0., self.reference)['position']
        if np.linalg.norm(np.array(home)-feedback['position_ned']) > self.limits['start_tolerance_m']:
            return 'observed_FC_start_does_not_match_path'
        if np.linalg.norm(feedback['velocity_ned']) > .1:
            return 'stationary_FC_start_required'
        ready = (feedback['system_status'] == 3 and self.stream_start is not None
                 and now-self.stream_start >= 1. and self.last_setpoint_sent is not None
                 and 0. <= now-self.last_setpoint_sent <= .2
                 and self._control_idle(feedback, now))
        return start_block_reason(ready=ready, landed=feedback['landed'],
            armed=feedback['armed'], phase=self.phase,
            mode_service_ready=feedback['mode_service_ready'],
            arm_service_ready=feedback['arm_service_ready'])

    def start(self, approval_sha256, now, feedback, wall_time):
        try:
            now = self._time(now)
            reason = ('execution_approval_hash_mismatch' if approval_sha256 != self.approval_sha256
                      else self._start_reason(now, feedback, wall_time))
        except (ValueError, TypeError, OverflowError):
            reason = 'invalid_start_clock'
        if reason:
            if self.phase == 'prepared':self.reason = reason
            return False
        self.phase, self.reason, self.start_time = 'arming', '', now
        self.launch_home = self.origin + self.rotation.T @ np.array(feedback['position_ned'])
        self.hold = list(feedback['position_ned'])
        self.pending.append(dict(kind='mode', value='OFFBOARD'))
        return True

    def stop(self, reason='user_stop', *, now=None):
        if self.phase != 'landing':
            self.stop_requested = self._time(now) if now is not None else None
        self.pending.clear()  # A queued ARM/OFFBOARD must not survive Stop.
        self.phase, self.reason = 'landing', reason
        self.outcome = 'cancelled' if reason in ('user_stop', 'cancelled', 'link_lost') else 'failed'
        self.last_stop_request = None

    def _hold_sample(self):
        if self.hold is None:
            return None
        return dict(frame_id='local_ned', position=list(self.hold),
                    velocity=[0., 0., 0.], acceleration=[0., 0., 0.], jerk=[0., 0., 0.])

    def _arrived(self, feedback, point, now, *, returning=False):
        distance = np.linalg.norm(np.array(feedback['position_ned'])-point)
        settled = (distance <= self.limits['arrival_tolerance_m']
                   and np.linalg.norm(feedback['velocity_ned']) <= .12)
        if returning:
            world = self.origin + self.rotation.T @ np.array(feedback['position_ned'])
            settled = settled and np.linalg.norm((world-self.launch_home)[:2]) <= .1
        self.dwell = (self.dwell if self.dwell is not None else now) if settled else None
        return self.dwell is not None and now-self.dwell >= 1.

    def tick(self, now, feedback, wall_time):
        now = self._time(now)
        fresh = self._feedback(feedback, now)
        reviewing = not fresh and self._reference_review(feedback, now)
        active = self.phase in ('arming', 'tracking', 'braking', 'returning')
        gap = None if self.last_tick is None else now-self.last_tick
        if gap is not None and (gap < 0. or gap > .2):
            self.stream_start = None
            if active:
                self.stop('execution_clock_or_setpoint_gap', now=now)
        self.last_tick = now
        if active and (self.last_setpoint_sent is None or not 0. <= now-self.last_setpoint_sent <= .2):
            self.stop('execution_clock_or_setpoint_gap', now=now)
        if active and not (fresh or reviewing):
            self.stop('FC_feedback_or_reference_lost', now=now)
        if active and isinstance(feedback, dict) and feedback.get('command_error'):
            self.stop('FC_command_rejected', now=now)
        if active and (fresh or reviewing):
            position = self.origin + self.rotation.T @ np.array(feedback['position_ned'])
            height = position[2]-self.reference['ground_z_world_m']
            if (np.linalg.norm((position-self.origin)[:2]) > self.limits['horizontal_limit_m']
                    or not 0. <= height <= self.limits['height_limit_m']):
                self.stop('observed_FC_position_outside_execution_envelope', now=now)
            elif not feedback['mode_service_ready'] or not feedback['arm_service_ready']:
                self.stop('FC_command_channel_unavailable', now=now)
        if self.phase in ('prepared', 'completed', 'cancelled', 'failed') and fresh and feedback['armed']:
            self.stop('unexpected_armed_state', now=now)

        setpoint = None
        if self.phase == 'prepared' and fresh:
            if self.hold is None:
                self.hold = list(feedback['position_ned'])
            setpoint = self._hold_sample()
        elif self.phase == 'prepared':
            self.stream_start = None
        elif self.phase == 'arming':
            # Fresh state received after this approval is required. A preexisting
            # mode/armed report is not evidence that the new request completed.
            observed = (fresh and self.mode_requested_at is not None
                        and feedback['state_received'] > self.mode_requested_at)
            ack_time = feedback.get('mode_ack_received')
            ack_fresh = (type(ack_time) in (int, float)
                         and self.mode_requested_at is not None
                         and self.mode_requested_at <= ack_time <= now)
            action, reason = arming_action(now=now, start_time=self.start_time, fresh=fresh,
                armed=feedback['armed'] if observed else False,
                mode=feedback['mode'] if observed else '',
                mode_ack=feedback['mode_ack'] if observed and ack_fresh else False,
                arm_requested=self.arm_requested)
            if action == 'land':
                self.stop(reason, now=now)
            elif action == 'request_arm':
                self.pending.append(dict(kind='arm', value=True))
                self.arm_requested = True
            elif action == 'tracking':
                self.phase, self.route_start = 'tracking', now
            setpoint = self._hold_sample()

        if self.phase in ('tracking', 'braking', 'returning'):
            if reviewing:
                # Keep the curve clock running; resume with one current sample.
                # No sender receipt, arrival dwell or phase change is inferred.
                self.dwell = None
            elif not fresh or not feedback['armed'] or feedback['mode'] != 'OFFBOARD':
                self.stop('FC_tracking_state_lost', now=now)
            elif self.phase == 'tracking':
                elapsed = now-self.route_start
                setpoint = sample_fc(self.envelope['plan'], elapsed, self.reference)
                if elapsed >= self.envelope['plan']['duration_s']:
                    if self._arrived(feedback, setpoint['position'], now):
                        self.phase, self.braking_start, self.dwell = 'braking', now, None
                        self.hold = list(feedback['position_ned'])
                    elif elapsed > self.envelope['plan']['duration_s']+30.:
                        self.stop('target_arrival_timeout', now=now)
            elif self.phase == 'braking':
                setpoint = self._hold_sample()
                if self._arrived(feedback, self.hold, now):
                    position = self.origin + self.rotation.T @ np.array(feedback['position_ned'])
                    try:
                        self.return_plan, goal = home_return_plan(position, self.launch_home, self.origin,
                            self.limits['horizontal_limit_m'],
                            self.reference['ground_z_world_m']+self.limits['height_limit_m'],
                            max_speed=min(3., .7*self.limits['max_speed']),
                            max_acceleration=min(1., .7*self.limits['max_acceleration']),
                            max_jerk=min(2., .7*self.limits['max_jerk']),
                            ground_z_world_m=self.reference['ground_z_world_m'])
                        if self.return_plan is not None:
                            validate_execution_plan(self.return_plan, self.reference, self.limits)
                        self.hold = (self.rotation @ (goal-self.origin)).tolist()
                        self.phase, self.return_start, self.dwell = 'returning', now, None
                    except (ValueError, TypeError, KeyError):
                        self.stop('return_curve_rejected', now=now)
                elif now-self.braking_start > 30.:
                    self.stop('return_braking_timeout', now=now)
            else:
                elapsed = now-self.return_start
                duration = self.return_plan['duration_s'] if self.return_plan is not None else 0.
                setpoint = (sample_fc(self.return_plan, elapsed, self.reference)
                            if self.return_plan is not None else self._hold_sample())
                if elapsed >= duration and self._arrived(feedback, self.hold, now, returning=True):
                    self.phase, self.reason = 'landing', 'return_home_arrived'
                    self.last_stop_request = None
                    self.stop_requested = now
                elif elapsed > duration+30.:
                    self.stop('return_arrival_timeout', now=now)

        if self.phase in ('tracking', 'braking', 'returning') and setpoint is not None:
            if np.linalg.norm(np.array(feedback['position_ned'])-setpoint['position']) > (
                    5. if self.limits['max_speed'] > 5. else 2.):
                self.stop('tracking_error_exceeded', now=now)

        if self.phase == 'landing':
            setpoint = None  # Native FC landing; never publish old trajectory.
            if self.stop_requested is None:
                self.stop_requested = now
            grounded = self._observed_ground(feedback, now)
            disarmed_ground = ((grounded and not feedback['armed'])
                               or self._observed_disarmed_without_pose(feedback, now))
            acknowledged = (self.last_command_issued is None or (disarmed_ground
                            and feedback['last_control_ack'] >= self.last_command_issued))
            if disarmed_ground and acknowledged:
                self.pending.clear()
                if (self._control_idle(feedback, now)
                        and min(feedback['state_received'], feedback['landed_received'])
                        > max(self.stop_requested, feedback['last_control_ack'],
                              feedback['last_control_finished'])):
                    self.phase = self.outcome
            elif self._observed_disarmed_without_pose(feedback, now, confirming=True):
                # The adapter only reports this while fresh observations say
                # disarmed/on-ground. Any stale or contrary state resumes LAND.
                self.pending.clear()
            elif self.pending or self.last_stop_request is None or now-self.last_stop_request >= .5:
                self.pending = [dict(kind='arm', value=False) if grounded else
                                dict(kind='mode', value='AUTO.LAND')]
                self.last_stop_request = now
        commands = []
        if self.pending and self._control_idle(feedback, now):
            command = self.pending[0]
            if feedback.get(command['kind']+'_service_ready') is True:
                commands = [self.pending.pop(0)]
                self.last_command_issued = now
                if command == dict(kind='mode', value='OFFBOARD'):
                    self.mode_requested_at = now
        try:
            can_start = not self._start_reason(now, feedback, wall_time) if self.phase == 'prepared' else False
        except (ValueError, TypeError, OverflowError):
            can_start = False
        return dict(phase=self.phase, reason=self.reason, setpoint=setpoint, commands=commands,
                    can_start=can_start, approval_sha256=self.approval_sha256,
                    feedback_valid=fresh)
