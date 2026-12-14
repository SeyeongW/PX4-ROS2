"""One RF upload, observed FC epoch and explicit approval; no device opening."""
import base64
from copy import deepcopy
import re
import time

from .field_execution import FieldExecution
from .field_fc_link import _time, drive_execution, poll_fc
from .field_trajectory import _LIMIT_KEYS, _positive, _reference
from .station_prepare import Receiver, compact, label


def validate_setup(reference, limits, profile_revision):
    """Validate explicit configuration without opening a transport or observing FC."""
    if not isinstance(reference, dict) or 'fc_epoch' in reference:
        raise ValueError('reference_must_not_supply_FC_epoch')
    reference = _reference(dict(deepcopy(reference), fc_epoch='pending'))
    reference.pop('fc_epoch')
    if not isinstance(limits, dict) or set(limits) != _LIMIT_KEYS:
        raise ValueError('explicit_execution_limits_required')
    limits = {key: _positive(value, key) for key, value in limits.items()}
    return reference, limits, label(profile_revision, 'profile_revision')


class ExecutionSession:
    def __init__(self, nonce, link, reference, limits, *, profile_revision,
                 clock=time.monotonic, wall_clock=time.time):
        if not isinstance(nonce, str) or re.fullmatch('[0-9a-f]{16}', nonce) is None:
            raise ValueError('invalid_session_nonce')
        self.reference, self.limits, self.profile_revision = validate_setup(reference, limits, profile_revision)
        self.nonce, self.link, self.clock, self.wall_clock = nonce, link, clock, wall_clock
        self.receiver = Receiver(nonce, hold=True, clock=clock)
        self.envelope = self.execution = None
        self.feedback = {}
        self.last_result = dict(phase='uploading', reason='', can_start=False)
        self._last_request = self._last_now = _time(clock())
        self._committed_at = self._commit_cache = self._last_control = None
        self._next_sequence = 0
        self._stop_reason = ''
        self._stop_at = self._stop_sent = None
        self._control_issued = False
        self.feedback = self.link.feedback(self._last_now)

    def _expire(self, now):
        if self.link.native_rtl.active:return
        if now < self._last_now:self.shutdown('session_clock_reversed')
        self._last_now = now
        if self._stop_reason:return
        if self.envelope is None:
            self.receiver.expire()
            if self.receiver.release_reason:self.shutdown(self.receiver.release_reason)
        elif now-self._last_request >= 4.:
            self.shutdown('link_lost')
        elif (self.execution is None or self.execution.phase == 'prepared') and now-self._committed_at >= 30.:
            self.shutdown('prepared_execution_expired')

    def shutdown(self, reason):
        # A UI disconnect or expired path lease must never turn native RTL into
        # the older STOP/LAND sequence. PX4 owns the return after this handover.
        if self.link.native_rtl.active:return
        if self._stop_reason:return
        if self.execution is not None and self.execution.phase in ('completed', 'cancelled', 'failed'):return
        self._stop_reason, self._stop_at = str(reason), _time(self.clock())
        if self.execution is not None:
            self.execution.stop(self._stop_reason, now=self._stop_at)
        elif self.envelope is None:
            self.receiver.release(self._stop_reason)

    def _fresh_state(self, now):
        stamp = self.feedback.get('state_received')
        return (self.feedback.get('connected') is True and type(stamp) in (int, float)
                and 0. <= now-stamp <= 2.)

    @property
    def can_exit(self):
        if self.link.native_rtl.active:
            return self.link.native_rtl.status(_time(self.clock()))['terminal']
        if self.feedback.get('armed') is True or self.feedback.get('pending_control_command', False):return False
        if self.execution is not None and self.execution.phase in ('completed', 'cancelled', 'failed'):
            return True
        if not self._stop_reason:return False
        issued = self._control_issued or (self.execution is not None and self.execution.last_command_issued is not None)
        if issued:return False
        return (self.feedback.get('state_received') is None or
                (self._fresh_state(_time(self.clock())) and self.feedback.get('armed') is False))

    def status(self):
        if self.link.native_rtl.active:
            rtl = self.link.native_rtl.status(_time(self.clock()))
            return dict(phase='rtl_'+rtl['state'], reason=rtl['reason'], can_start=False,
                        can_exit=rtl['terminal'], rtl=rtl)
        result = dict(self.last_result)
        if self.execution is not None:
            result.update(phase=self.execution.phase, reason=self.execution.reason)
            try:
                result['can_start'] = (self.execution.phase == 'prepared' and not self._stop_reason
                    and not self.execution._start_reason(_time(self.clock()), self.feedback, self.wall_clock()))
            except (ValueError, TypeError, OverflowError):result['can_start'] = False
        if self._stop_reason and result['phase'] not in ('completed', 'cancelled', 'failed'):
            result.update(phase='cancelled' if self.can_exit else 'landing',
                          reason=self._stop_reason, can_start=False)
        result['can_exit'] = self.can_exit
        return result

    def _wire_status(self):
        result = self.status()
        if 'rtl' in result:
            rtl = result['rtl']
            return dict(s=result['phase'], r=False, x=result['can_exit'],
                        e=result['reason'].replace('FC_result_', 'FC_')[:10],
                        k=rtl['accepted'], t=rtl['mode_observed'])
        reason = str(result.get('reason', ''))[:16]
        if (result['phase'] == 'landing' and not result['can_exit']
                and self.feedback.get('boot_continuity_valid') is False
                and self.feedback.get('stop_confirmed') is not True):
            # Report the exit blocker without restoring the expired FC reference.
            reason = 'FC_boot_unknown'
        return dict(s='stopping' if result['phase'] == 'landing' else result['phase'],
                    r=bool(result.get('can_start', False)), x=bool(result['can_exit']),
                    e=reason)

    def _reply(self, seq, **values):
        result = dict(n=self.nonce, q=seq, **values)
        if len(compact(result).encode()) > 128:
            return dict(n=self.nonce, q=seq, ok=False, e='response_size')
        return result

    def handle(self, request):
        now = _time(self.clock())
        self._expire(now)
        if not isinstance(request, dict) or request.get('n') != self.nonce:return None
        seq, operation = request.get('q'), request.get('o')
        if type(seq) is not int or not -2 <= seq <= 2**31-1:return None
        if request == dict(n=self.nonce, q=-2, o='rtl'):
            # Out-of-band, idempotent within this nonce; no path, approval hash,
            # calibration or multicopter gate is needed for native return.
            if poll_fc(self.link, now):
                return self._reply(seq, ok=False, e='FC_receive_error')
            if not self.link.native_rtl.request(now):
                return self._reply(seq, ok=False, e='FC_not_ready')
            return self._reply(seq, ok=True, **self._wire_status())
        if request == dict(n=self.nonce, q=-1, o='stop'):
            self.shutdown('user_stop')
            return self._reply(-1, ok=True, **self._wire_status())
        if operation == 'cancel' and request == dict(n=self.nonce, q=999, o='cancel'):
            self.shutdown('cancelled')
            return self._reply(999, ok=True, **self._wire_status())
        if self.link.native_rtl.active and operation in ('begin', 'part', 'commit'):
            return self._reply(seq, ok=False, e='native_RTL_active')
        if operation in ('begin', 'part', 'commit'):
            if self._commit_cache is not None:
                previous, response = self._commit_cache
                return deepcopy(response) if request == previous else self._reply(seq, ok=False, e='committed')
            response = self.receiver.handle(request)
            if response and response.get('ok') and operation == 'commit':
                self.envelope = deepcopy(self.receiver.envelope)
                self.receiver.hold = False
                self._committed_at = self._last_request = now
                self._next_sequence, self._last_control = 0, None
                self._commit_cache = (deepcopy(request), deepcopy(response))
                if self.envelope['field_profile_revision'] != self.profile_revision:
                    self.shutdown('profile_revision_mismatch')
            return response
        if type(seq) is not int or not 0 <= seq <= 2**31-1:return None
        try:content = compact(request)
        except (TypeError, ValueError, OverflowError):return self._reply(seq, ok=False, e='invalid_payload')
        if len(content.encode()) > 128:return self._reply(seq, ok=False, e='invalid_payload')
        if self._last_control is not None and seq == self._last_control[0]:
            return (deepcopy(self._last_control[2]) if content == self._last_control[1]
                    else self._reply(seq, ok=False, e='sequence_conflict'))
        if seq != self._next_sequence:return self._reply(seq, ok=False, e='sequence_order')
        try:
            expected = {'n', 'q', 'o'} | ({'a'} if operation == 'start' else set())
            if operation not in ('approval', 'status', 'pose', 'start', 'keep', 'stop') or set(request) != expected:
                raise ValueError('invalid_fields')
            if self.envelope is None:raise ValueError('not_committed')
            if self.link.native_rtl.active and operation in ('approval', 'start'):
                raise ValueError('native_RTL_active')
            self.feedback = self.link.feedback(now)
            if operation == 'stop':
                self.shutdown('user_stop')
                payload = self._wire_status()
            elif operation in ('status', 'keep'):
                payload = self._wire_status()
            elif operation == 'pose':
                valid = (not self.link.native_rtl.active and self.execution is not None
                         and self.execution._feedback(self.feedback, now))
                payload = dict(v=bool(valid))
                if valid:payload['p'] = [round(value, 3) for value in self.feedback['position_ned']]
            elif operation == 'approval':
                if self._stop_reason or self.execution is None or self.execution.phase != 'prepared':
                    raise ValueError('not_prepared')
                payload = dict(a=base64.urlsafe_b64encode(bytes.fromhex(self.execution.approval_sha256)).decode().rstrip('='))
            else:
                token = request['a']
                if (not isinstance(token, str) or re.fullmatch('[A-Za-z0-9_-]{43}', token) is None
                        or self._stop_reason or self.execution is None):
                    raise ValueError('invalid_approval')
                expected_token = base64.urlsafe_b64encode(bytes.fromhex(self.execution.approval_sha256)).decode().rstrip('=')
                if token != expected_token:raise ValueError('invalid_approval')
                if not self.execution.start(self.execution.approval_sha256, now, self.feedback, self.wall_clock()):
                    raise ValueError('start_rejected')
                payload = self._wire_status()
            response = self._reply(seq, ok=True, **payload)
            if response['ok']:self._last_request = now
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            response = self._reply(seq, ok=False, e=str(error)[:16])
        self._last_control, self._next_sequence = (seq, content, deepcopy(response)), seq+1
        return response

    def _stop_without_plan(self, now):
        feedback = self.feedback
        fresh = self._fresh_state(now)
        landed_stamp = feedback.get('landed_received')
        grounded = (fresh and feedback.get('landed') is True and type(landed_stamp) in (int, float)
                    and 0. <= now-landed_stamp <= 2.)
        idle = not feedback.get('pending_control_command', True)
        if (self._control_issued and grounded and feedback['armed'] is False and idle
                and feedback['last_control_ack'] >= self._stop_sent
                and min(feedback['state_received'], landed_stamp)
                > max(self._stop_at, feedback['last_control_ack'], feedback['last_control_finished'])):
            self._control_issued = False
        elif not self.can_exit and idle and (self._stop_sent is None or now-self._stop_sent >= .5):
            self._control_issued, self._stop_sent = True, now
            try:
                self.link.send_command(dict(kind='arm', value=False) if grounded else
                                       dict(kind='mode', value='AUTO.LAND'), now)
            except Exception:
                self._stop_reason = 'FC_stop_send_failed'
        self.last_result = dict(phase='cancelled' if self.can_exit else 'landing',
                                reason=self._stop_reason, can_start=False)

    def tick(self):
        now = _time(self.clock())
        if self.link.native_rtl.active:
            poll_fc(self.link, now)
            self.feedback = self.link.feedback(now)
            self.last_result = self.status()
            return self.last_result
        self._expire(now)
        bound_now = False
        if self.execution is None:
            error = poll_fc(self.link, now)
            self.feedback = self.link.feedback(now)
            if error:self.shutdown(error)
            if self._fresh_state(now) and self.feedback.get('armed') is True:
                self.shutdown('unexpected_armed_state')
            if self._stop_reason:
                self._stop_without_plan(now)
            elif self.envelope is not None and self.feedback.get('fc_epoch') and self.feedback.get('connected'):
                try:
                    self.execution = FieldExecution(self.envelope,
                        dict(self.reference, fc_epoch=self.feedback['fc_epoch']), self.limits, now=now)
                    bound_now = True
                    self.last_result = dict(phase='prepared', reason='', can_start=False)
                except (ValueError, TypeError, KeyError):self.shutdown('execution_plan_rejected')
        if self.execution is not None and not bound_now:
            self.last_result = drive_execution(self.execution, self.link, now, self.wall_clock())
            self.feedback = self.link.feedback(now)
            self._control_issued |= self.execution.last_command_issued is not None
        return self.status()
