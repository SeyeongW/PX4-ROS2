"""Selected-FC MAVLink boundary; construction opens and transmits nothing.

The caller owns an already-open connection and a nonblocking receive loop.
This adapter exclusively writes that connection and requires complete byte-count
returns (for example UART/USB); pymavlink's uncounted UDP writer is unsupported.
The required HEARTBEAT, EXTENDED_SYS_STATE and ODOMETRY streams must be configured
separately; this module does not automatically request streams or change modes.
An epoch identifies one observed, uninterrupted local estimate, not calibration.
MAVLink COMMAND_ACK has no request nonce: a delayed ACK for a repeated command
cannot be distinguished perfectly. Serial requests and post-ACK actual state
are required here; an ACK alone never proves mode, arming, or landing.
"""
import math
from types import SimpleNamespace
import uuid

from pymavlink.dialects.v20 import common as M

from drone.common import _ack_addressed_to, command
from .station_rtl import NativeRTL


_MULTICOPTERS = {M.MAV_TYPE_QUADROTOR, M.MAV_TYPE_HEXAROTOR, M.MAV_TYPE_OCTOROTOR,
                M.MAV_TYPE_TRICOPTER, M.MAV_TYPE_DODECAROTOR, M.MAV_TYPE_DECAROTOR}
_PVA_MASK = M.POSITION_TARGET_TYPEMASK_YAW_IGNORE | M.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE
_FLOAT32_MAX = 3.4028234663852886e38


def _time(value):
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and value >= 0.
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError('finite_nonnegative_clock_required')
    return float(value)


def _vector(value, length=3):
    try:
        valid = (isinstance(value, (list, tuple)) and len(value) == length
                 and all(type(x) in (int, float) and math.isfinite(x)
                         and abs(x) <= _FLOAT32_MAX for x in value))
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError('finite_float32_vector_required')
    return list(value)


class FieldFCLink:
    def __init__(self, mav, *, system_id=1, component_id=1,
                 reference_tolerance_m=None, reference_acceleration_m_s2=None):
        if reference_tolerance_m is not None or reference_acceleration_m_s2 is not None:
            if (_time(reference_tolerance_m) <= 0. or _time(reference_acceleration_m_s2) <= 0.):
                raise ValueError('positive_reference_tolerance_and_acceleration_required')
        try:
            sender = (mav.mav.srcSystem, mav.mav.srcComponent)
        except AttributeError as error:
            raise ValueError('MAVLink_connection_and_sender_required') from error
        if (any(type(x) is not int or not 1 <= x <= 255
                for x in (system_id, component_id, *sender))
                or sender == (system_id, component_id)):
            raise ValueError('distinct_valid_FC_and_sender_ids_required')
        self.mav, self.system_id, self.component_id, self.sender = mav, system_id, component_id, sender
        self._writer = getattr(mav.mav, 'file', None)
        self._encoder = M.MAVLink(self, srcSystem=sender[0], srcComponent=sender[1])
        if hasattr(mav.mav, 'signing'):self._encoder.signing = mav.mav.signing
        self._command_connection = SimpleNamespace(mav=self._encoder,
            target_system=system_id, target_component=component_id)
        self._nonce = uuid.uuid4().hex
        self._boot_continuity_lost = False
        self._epoch = self.epoch_error = self.command_error = ''
        self._last_now = self._heartbeat = self._landed = self._odometry = None
        self._odom_count = 0
        self._pending = None
        self.mode_ack, self.mode_ack_received = False, 0.
        self.last_control_ack = self.last_control_finished = 0.
        self._observations_requested = False
        self.observation_error, self.observation_ack_received = '', 0.
        self._reference_tolerance = reference_tolerance_m
        self._reference_acceleration = reference_acceleration_m_s2
        self._origin_anchor = self._origin_query = None
        self._reference_reset_count = 0
        self._gap_exit_allowed = False
        self._stop_probe = None
        self._last_stop_probe = -math.inf
        self._land_ack = None
        self.native_rtl = NativeRTL(self)
        self.message_observer = None
        self.message_observer_error = ''

    @staticmethod
    def _fresh(observation, now, age):
        return observation is not None and 0. <= now-observation['received'] <= age

    def invalidate(self, reason, *, preserve_boot=False):
        """A caller-detected receive failure also permanently revokes this epoch."""
        self._epoch = ''
        self.epoch_error = self.epoch_error or str(reason)
        self._origin_query = None
        if not preserve_boot:
            self._boot_continuity_lost = True
            self._gap_exit_allowed = False
            self._stop_probe = None

    def _advance(self, now):
        now = _time(now)
        if self._last_now is not None and now < self._last_now:
            self.invalidate('receiver_clock_reversed')
        self._last_now = now
        if getattr(self.mav, 'portdead', False):
            self.invalidate('FC_connection_lost')
        odometry_gap = self._odometry is not None and not self._fresh(self._odometry, now, .3)
        # Only an ODOM-only gap during established, acknowledged OFFBOARD flight
        # permits a later stop check. A timed-out enabling command, changed link,
        # or identity failure cannot be repaired by a PING.
        exit_check = (odometry_gap and bool(self._epoch) and not self._boot_continuity_lost
            and self._pending is None and not self.command_error and self.mode_ack
            and self._fresh(self._heartbeat, now, 2.) and self._heartbeat['armed']
            and self._heartbeat['mode'] == 'OFFBOARD' and self._fresh(self._landed, now, 2.))
        if odometry_gap:
            self._boot_continuity_lost = True
        if self._epoch and (not self._fresh(self._heartbeat, now, 2.)
                            or not self._fresh(self._odometry, now, .3)):
            self.invalidate('FC_heartbeat_or_odometry_gap')
            self._gap_exit_allowed = bool(exit_check)
        if self._gap_exit_allowed and (not self._fresh(self._heartbeat, now, 2.)
                                      or not self._fresh(self._landed, now, 2.)):
            self._gap_exit_allowed = False
        if (self._stop_probe is not None and (not self._stop_candidate(now)
                or self._stop_probe['echo'] is None and now-self._stop_probe['started'] > 1.
                or self._stop_probe['echo'] is not None and not self._stop_confirmed(now)
                and now-self._stop_probe['echo'] > 4.)):
            self._stop_probe = None
            self._land_ack = None  # Let LAND run again before another challenge.
        if self._pending:
            pending = self._pending
            limit = 5. if pending['accepted'] is not None else 3.
            if now-pending['started'] > limit:
                self.command_error = self.command_error or 'FC_command_timeout'
                self.last_control_finished = now
                self._pending = None
        if self.command_error or self.observation_error:
            self._gap_exit_allowed = False
            self._stop_probe = None
        self._check_origin_query(now)
        return now

    def _stop_candidate(self, now):
        return (self._gap_exit_allowed and not self.command_error and not self.observation_error
            and self._land_ack is not None
            and self._fresh(self._heartbeat, now, 2.) and not self._heartbeat['armed']
            # PX4 reports UNINIT after disarming if its next preflight checks
            # fail. That is not evidence of motion. Exclude the default MANUAL
            # startup snapshot; ACK, challenge and actual ground remain required.
            and self._heartbeat['system_status'] in (M.MAV_STATE_UNINIT, M.MAV_STATE_STANDBY)
            and self._heartbeat['mode'] in ('OFFBOARD', 'AUTO.LAND', 'POSCTL')
            and self._fresh(self._landed, now, 2.) and self._landed['landed']
            and self._fresh(self._odometry, now, .3))

    def _stop_confirmed(self, now):
        probe = self._stop_probe
        return bool(probe is not None and probe['first_state'] is not None
            and self._stop_candidate(now)
            and self._heartbeat['received']-probe['first_state'] >= 1.)

    def _check_stop_confirmation(self, now):
        """Confirm current stop, never restore a boot identity or flight epoch.

        PX4 echoes an untargeted PING; it is a receiver liveness fence, not a
        Commander ACK. A prior accepted LAND and completed enabling transactions
        are also required. Two post-echo disarmed heartbeats span >=1 s, with new
        ODOM and landed observations. Same-batch and startup defaults do not count.
        This assumes the same directly connected FC and exclusive command writer.
        """
        if not self._stop_candidate(now):
            if self._stop_probe is not None:self._land_ack = None
            self._stop_probe = None
            return
        if self._stop_probe is None:
            if now-self._last_stop_probe < 1.:return
            self._last_stop_probe = now
            probe = dict(token=int(now*1e6), seq=uuid.uuid4().int & (2**32-1),
                         started=now, echo=None, first_state=None)
            try:
                self._address()
                self._encoder.ping_send(probe['token'], probe['seq'], 0, 0)
            except Exception:
                self._gap_exit_allowed = False
                return
            self._stop_probe = probe
        probe = self._stop_probe
        if (probe['echo'] is not None and probe['first_state'] is None
                and min(self._heartbeat['received'], self._landed['received'],
                        self._odometry['received']) > probe['echo']):
            probe['first_state'] = self._heartbeat['received']

    def _initial_reference_ready(self, now):
        return (not self._epoch and not self.epoch_error and self._odom_count >= 2
                and self._fresh(self._heartbeat, now, 2.) and not self._heartbeat['armed']
                and self._heartbeat['system_status'] == M.MAV_STATE_STANDBY
                and self._fresh(self._landed, now, 2.) and self._landed['landed']
                and self._fresh(self._odometry, now, .3))

    def _latch_epoch(self, now):
        if (self._initial_reference_ready(now)
                and (self._reference_tolerance is None or self._origin_anchor is not None)):
            self._epoch = f'fc{self.system_id}.{self.component_id}:{self._nonce}:{self._odometry["boot"]}'

    def _fail_origin_query(self, reason):
        if self._origin_query is not None and self._origin_query['anchor'] is None:
            self.observation_error = self.observation_error or reason
        self.invalidate(reason, preserve_boot=True)

    def _start_origin_query(self, now, *, anchor=None, reset=None):
        # REQUEST_MESSAGE/COMMAND_ACK have no nonce. Only one query may be pending;
        # time bounds and post-request observations cannot identify a delayed duplicate perfectly.
        if self._origin_query is not None or self._pending is not None or self.epoch_error:
            return False
        self._origin_query = dict(started=now, anchor=anchor, reset=reset, accepted=None, origin=None)
        try:
            self._address()
            command(self._command_connection, M.MAV_CMD_REQUEST_MESSAGE, M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN)
        except Exception as error:
            self._fail_origin_query('FC_reference_send_error:'+type(error).__name__)
            return False
        return True

    def _reset_within_bound(self, anchor, observation):
        dt = (observation['boot']-anchor['boot'])/1e6
        margin = min(.05, self._reference_tolerance/4.)
        acceleration = self._reference_acceleration
        speed = max(math.hypot(*anchor['velocity']), math.hypot(*observation['velocity']))
        prediction = [p+v*dt for p, v in zip(anchor['position'], anchor['velocity'])]
        return (0. < dt <= .3
                # Budget the full allowed PVA send gap, not only the .1 s query.
                and speed*.2+.5*acceleration*.2**2+margin <= self._reference_tolerance
                and math.dist(observation['position'], prediction) <= margin+.5*acceleration*dt**2
                and math.dist(observation['velocity'], anchor['velocity']) <= .1+acceleration*dt)

    def _reset_context_valid(self, now):
        return (not self._boot_continuity_lost and self._fresh(self._odometry, now, .3)
                and self._fresh(self._heartbeat, now, 2.) and self._heartbeat['armed']
                and self._heartbeat['mode'] == 'OFFBOARD' and self._pending is None
                and not self.command_error and not self.observation_error)

    def _check_origin_query(self, now):
        query = self._origin_query
        if query is None:return
        reset = query['anchor'] is not None
        if now-query['started'] > (.1 if reset else 1.):
            self._fail_origin_query('FC_reference_query_timeout')
            return
        if reset and (not self._reset_context_valid(now)
                      or (self._odometry['boot'] != query['anchor']['boot']
                          and (self._odometry['reset'] != query['reset']
                               or not self._reset_within_bound(query['anchor'], self._odometry)))):
            self._fail_origin_query('FC_reference_reset_bounds_exceeded')
            return
        if query['accepted'] is None or query['origin'] is None:return
        if reset:
            if self._odometry['boot'] == query['anchor']['boot']:return
            self._reference_reset_count += 1
        elif not self._initial_reference_ready(now) or self._boot_continuity_lost:
            self._fail_origin_query('FC_reference_initial_state_changed')
            return
        else:
            self._origin_anchor = query['origin']
        self._origin_query = None

    def receive(self, msg, now):
        now = self._advance(now)
        kind = ''
        try:
            if (msg.get_srcSystem(), msg.get_srcComponent()) != (self.system_id, self.component_id):
                return False
            kind = msg.get_type()
            # Native RTL accepts PX4 VTOL too; the path execution gate below
            # remains multicopter-only. Both consume the same owned receiver.
            self.native_rtl.receive(msg, now)
            if kind == 'HEARTBEAT':
                if (msg.autopilot != M.MAV_AUTOPILOT_PX4 or msg.type not in _MULTICOPTERS
                        or type(msg.base_mode) is not int or not 0 <= msg.base_mode <= 255
                        or type(msg.custom_mode) is not int or not 0 <= msg.custom_mode < 2**32
                        or type(msg.system_status) is not int or not 0 <= msg.system_status <= 8):
                    self._boot_continuity_lost = True
                    self._gap_exit_allowed = False
                    self._stop_probe = None
                    if self._epoch:self.invalidate('FC_heartbeat_identity_changed')
                    return False
                main, sub = (msg.custom_mode >> 16) & 255, (msg.custom_mode >> 24) & 255
                mode = ('OFFBOARD' if (main, sub) == (6, 0) else
                        'AUTO.LAND' if (main, sub) == (4, 6) else
                        'POSCTL' if main == 3 else f'PX4_{main}_{sub}')
                self._heartbeat = dict(received=now, mode=mode, system_status=msg.system_status,
                    armed=bool(msg.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED))
                self._complete_observed_command(now)
            elif kind == 'EXTENDED_SYS_STATE':
                if msg.landed_state not in (M.MAV_LANDED_STATE_ON_GROUND, M.MAV_LANDED_STATE_IN_AIR,
                                            M.MAV_LANDED_STATE_TAKEOFF, M.MAV_LANDED_STATE_LANDING):
                    self._stop_probe = None
                    return False
                self._landed = dict(received=now, landed=msg.landed_state == M.MAV_LANDED_STATE_ON_GROUND)
            elif kind == 'ODOMETRY':
                boot, reset = msg.time_usec, msg.reset_counter
                frames = (msg.frame_id, msg.child_frame_id)
                if (any(type(frame) is not int for frame in frames)
                        or frames != (M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED)):
                    self._boot_continuity_lost = True
                    self._gap_exit_allowed = False
                    self._stop_probe = None
                    if self._epoch:self.invalidate('FC_odometry_frame_changed')
                    return False
                # This boundary requires boot time, not contemporary Unix time
                # (ODOMETRY itself permits either). Bound uptime to <31 years.
                if (type(boot) is not int or not 0 < boot < 10**15
                        or type(reset) is not int or not 0 <= reset <= 255
                        or msg.estimator_type != M.MAV_ESTIMATOR_TYPE_AUTOPILOT
                        or type(msg.quality) is not int or not 0 <= msg.quality <= 100):
                    self._stop_probe = None
                    if self._origin_query is not None and self._origin_query['anchor'] is not None:
                        self._fail_origin_query('FC_reference_invalid_odometry')
                    return False
                position = _vector([msg.x, msg.y, msg.z])
                velocity = _vector([msg.vx, msg.vy, msg.vz])
                quaternion = _vector(msg.q, 4)
                if abs(sum(x*x for x in quaternion)-1.) > .01:
                    self._stop_probe = None
                    if self._origin_query is not None and self._origin_query['anchor'] is not None:
                        self._fail_origin_query('FC_reference_invalid_odometry')
                    return False
                observation = dict(received=now, boot=boot, reset=reset, position=position, velocity=velocity)
                if self._odometry:
                    old = self._odometry
                    if boot < old['boot']:
                        self._boot_continuity_lost = True
                        self._gap_exit_allowed = False
                        self._stop_probe = None
                    if reset != old['reset'] or boot < old['boot']:
                        if self._epoch:
                            review = (self._reference_tolerance is not None and self._origin_anchor is not None
                                and self._reference_reset_count == 0 and self._origin_query is None
                                and self._reset_context_valid(now) and self._reset_within_bound(old, observation))
                            if review:
                                self._start_origin_query(now, anchor=old, reset=reset)
                            else:
                                self.invalidate('FC_odometry_reset_or_boot_reversed', preserve_boot=boot >= old['boot'])
                        self._odom_count = 0
                    elif boot == old['boot']:
                        return False
                if not self._fresh(self._odometry, now, .3):self._odom_count = 0
                self._odometry = observation
                self._odom_count += 1
            elif kind == 'PING':
                probe = self._stop_probe
                if (probe is None or probe['echo'] is not None or now <= probe['started']
                        or (msg.time_usec, msg.seq) != (probe['token'], probe['seq'])
                        or (msg.target_system, msg.target_component) != self.sender):
                    return False
                probe['echo'] = now
            elif kind == 'GPS_GLOBAL_ORIGIN':
                if self._reference_tolerance is None:return False
                value = (msg.latitude, msg.longitude, msg.altitude, msg.time_usec)
                if (any(type(x) is not int for x in value) or not -900_000_000 <= value[0] <= 900_000_000
                        or not -1_800_000_000 <= value[1] <= 1_800_000_000
                        or not -(2**31) <= value[2] < 2**31 or not 0 < value[3] < 10**15
                        or self._odometry is None or value[3] > self._odometry['boot']):
                    if self._origin_query is not None or self._origin_anchor is not None:
                        self._fail_origin_query('FC_global_origin_invalid')
                    return False
                query = self._origin_query
                if (self._origin_anchor is not None and value != self._origin_anchor
                        or query is not None and query['origin'] is not None and value != query['origin']):
                    self._fail_origin_query('FC_global_origin_changed')
                    return True
                if query is None or now <= query['started']:return False
                query['origin'] = value
            elif kind == 'COMMAND_ACK':
                if msg.command == M.MAV_CMD_REQUEST_MESSAGE:
                    query = self._origin_query
                    if (query is None or now <= query['started'] or not _ack_addressed_to(msg, *self.sender)
                            or type(msg.result) is not int or not 0 <= msg.result < M.MAV_RESULT_ENUM_END):
                        return False
                    if msg.result == M.MAV_RESULT_ACCEPTED:
                        query['accepted'] = now
                    elif msg.result != M.MAV_RESULT_IN_PROGRESS:
                        self._fail_origin_query(f'FC_reference_query_rejected:{msg.result}')
                    self._check_origin_query(now)
                    self._latch_epoch(now)
                    return True
                if msg.command == M.MAV_CMD_SET_MESSAGE_INTERVAL:
                    if (not self._observations_requested or not _ack_addressed_to(msg, *self.sender)
                            or type(msg.result) is not int or not 0 <= msg.result < M.MAV_RESULT_ENUM_END):
                        return False
                    self.observation_ack_received = now
                    if msg.result not in (M.MAV_RESULT_ACCEPTED, M.MAV_RESULT_IN_PROGRESS):
                        self.observation_error = f'FC_observation_request_rejected:{msg.result}'
                    return True  # Stream-request ACKs are never control/arming evidence.
                pending = self._pending
                if (pending is None or msg.command != pending['command']
                        or not _ack_addressed_to(msg, *self.sender) or now <= pending['started']):
                    return False
                if type(msg.result) is not int or not 0 <= msg.result < M.MAV_RESULT_ENUM_END:
                    return False
                # Progress is not a final reply. A later timeout must not make
                # STOP treat an unresolved ARM as acknowledged and complete.
                if msg.result != M.MAV_RESULT_IN_PROGRESS:
                    self.last_control_ack = now
                if msg.result == M.MAV_RESULT_ACCEPTED:
                    pending['accepted'] = now
                    if pending['event'] == dict(kind='mode', value='AUTO.LAND'):
                        self._land_ack = now
                    if pending['event'] == dict(kind='mode', value='OFFBOARD'):
                        self.mode_ack, self.mode_ack_received = True, now
                elif msg.result != M.MAV_RESULT_IN_PROGRESS:
                    self.command_error = self.command_error or f'FC_command_rejected:{msg.command}:{msg.result}'
                    self.last_control_finished = now
                    self._pending = None
            else:
                return False
            self._check_origin_query(now)
            self._latch_epoch(now)
            self._check_stop_confirmation(now)
            return True
        except (AttributeError, TypeError, ValueError, OverflowError):
            if kind in ('HEARTBEAT', 'EXTENDED_SYS_STATE', 'ODOMETRY'):
                self._stop_probe = None
            if kind == 'ODOMETRY' and self._origin_query is not None and self._origin_query['anchor'] is not None:
                self._fail_origin_query('FC_reference_invalid_odometry')
            elif kind == 'GPS_GLOBAL_ORIGIN' and (self._origin_query is not None or self._origin_anchor is not None):
                self._fail_origin_query('FC_global_origin_invalid')
            return False

    def _complete_observed_command(self, now):
        pending = self._pending
        if (pending is None or pending['accepted'] is None
                or now <= max(pending['accepted'], self.last_control_ack)):
            return
        event = pending['event']
        land_completed = (event == dict(kind='mode', value='AUTO.LAND')
            and (not self._boot_continuity_lost or self._stop_confirmed(now))
            and self._fresh(self._odometry, now, .3)
            and self._fresh(self._heartbeat, now, 2.) and not self._heartbeat['armed']
            and self._heartbeat['received'] > max(pending['accepted'], self.last_control_ack)
            and self._fresh(self._landed, now, 2.) and self._landed['landed']
            and self._landed['received'] > max(pending['accepted'], self.last_control_ack))
        if (self._heartbeat['armed' if event['kind'] == 'arm' else 'mode'] == event['value']
                or land_completed):
            self.last_control_finished = now
            self._pending = None

    def _send_ready(self, method):
        return bool(self._heartbeat is not None and not getattr(self.mav, 'portdead', False)
                    and callable(getattr(self._writer, 'write', None))
                    and callable(getattr(self._encoder, method, None)))

    def write(self, packet):
        """Exclusive counted-write transport; uncounted MAVUDP is unsupported.

        pymavlink's generated send() ignores write results. Check the underlying
        writer here before reporting any setpoint/command transmission success.
        """
        count = self._writer.write(packet)
        if type(count) is not int or count != len(packet) or getattr(self.mav, 'portdead', False):
            raise OSError('MAVLink_complete_counted_write_required')
        return count

    def feedback(self, now):
        now = self._advance(now)
        heartbeat, landed, odometry = self._heartbeat or {}, self._landed or {}, self._odometry or {}
        ready = self._send_ready('command_long_send')
        query = self._origin_query
        reference_pending = query is not None and query['anchor'] is not None
        return dict(fc_epoch=self._epoch, fc_session_id=self._nonce,
            boot_continuity_valid=not self._boot_continuity_lost and self._fresh(self._odometry, now, .3),
            stop_confirmed=self._stop_confirmed(now),
            stop_confirmation_pending=self._stop_probe is not None and not self._stop_confirmed(now),
            reference_pending=reference_pending,
            reference_pending_since=query['started'] if reference_pending else None,
            reference_reset_count=self._reference_reset_count,
            connected=self._fresh(self._heartbeat, now, 2.),
            armed=heartbeat.get('armed', False), mode=heartbeat.get('mode', ''),
            system_status=heartbeat.get('system_status', 0), state_received=heartbeat.get('received'),
            landed=landed.get('landed', False), landed_received=landed.get('received'),
            position_ned=list(odometry.get('position', [])), velocity_ned=list(odometry.get('velocity', [])),
            position_received=odometry.get('received'), velocity_received=odometry.get('received'),
            mode_ack=self.mode_ack, mode_ack_received=self.mode_ack_received,
            mode_service_ready=ready, arm_service_ready=ready,
            pending_control_command=self._pending is not None, last_control_ack=self.last_control_ack,
            last_control_finished=self.last_control_finished, command_error=self.command_error,
            epoch_error=self.epoch_error, observation_error=self.observation_error)

    def _address(self):
        if (self.mav.mav.srcSystem, self.mav.mav.srcComponent) != self.sender:
            raise ValueError('MAVLink_sender_identity_changed')
        # mavutil auto-discovery may have changed these while draining another FC.
        self.mav.target_system, self.mav.target_component = self.system_id, self.component_id

    def request_observations(self, now):
        """Explicit one-time rate requests; only subsequent telemetry proves readiness."""
        now = self._advance(now)
        if self.native_rtl.active:return True
        if self.observation_error:return False
        if not self._observations_requested:
            if self._pending is not None:return False
            if not self._fresh(self._heartbeat, now, 2.) or not self._send_ready('command_long_send'):
                return False
            self._address()
            try:
                # PX4 emits HEARTBEAT at 1 Hz and rejects requests to change its rate.
                streams = [(M.MAVLINK_MSG_ID_ODOMETRY, 30.), (M.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5.)]
                if self._reference_tolerance is not None:streams.append((M.MAVLINK_MSG_ID_GPS_GLOBAL_ORIGIN, 1.))
                for message, hz in streams:
                    command(self._command_connection, M.MAV_CMD_SET_MESSAGE_INTERVAL, message, 1e6/hz)
            except Exception as error:
                self.observation_error = 'FC_observation_send_error:'+type(error).__name__
                return False
            self._observations_requested = True
        if (self._reference_tolerance is not None and self._origin_anchor is None
                and self._origin_query is None and self._initial_reference_ready(now)):
            return self._start_origin_query(now)
        return True

    def send_command(self, event, now):
        now = self._advance(now)
        if self.native_rtl.active:return False
        if not isinstance(event, dict) or set(event) != {'kind', 'value'}:
            raise ValueError('mode_or_arm_event_required')
        if event['kind'] == 'mode' and event['value'] in ('OFFBOARD', 'AUTO.LAND'):
            cmd = M.MAV_CMD_DO_SET_MODE
            params = (M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 6, 0) if event['value'] == 'OFFBOARD' else (
                M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, 4, 6)
        elif event['kind'] == 'arm' and type(event['value']) is bool:
            cmd, params = M.MAV_CMD_COMPONENT_ARM_DISARM, (int(event['value']),)
        else:
            raise ValueError('mode_or_arm_event_required')
        enabling = event == dict(kind='mode', value='OFFBOARD') or event == dict(kind='arm', value=True)
        if self._origin_query is not None:
            if enabling:return False
            self._fail_origin_query('FC_reference_query_cancelled_by_stop')
        if self._pending is not None:
            return False
        if (not self._send_ready('command_long_send')
                or (enabling and (not self._epoch or self.command_error))):
            self.last_control_finished = now
            self.command_error = self.command_error or 'FC_command_not_submitted'
            return False
        self._address()
        self._stop_probe = None
        self._land_ack = None
        try:
            command(self._command_connection, cmd, *params)
        except Exception as error:
            self.command_error = self.command_error or f'FC_command_send_error:{type(error).__name__}'
            self.last_control_finished = now
            return False
        self._pending = dict(command=cmd, event=dict(event), started=now, accepted=None)
        if event == dict(kind='mode', value='OFFBOARD'):
            self.mode_ack, self.mode_ack_received = False, 0.
        return True

    def send_setpoint(self, sample, now):
        now = self._advance(now)
        if self.native_rtl.active:return False
        if not isinstance(sample, dict) or sample.get('frame_id') != 'local_ned':
            raise ValueError('local_ned_PVA_required')
        try:
            position, velocity, acceleration = [_vector(sample[key])
                                               for key in ('position', 'velocity', 'acceleration')]
            if 'jerk' in sample:_vector(sample['jerk'])
        except KeyError as error:
            raise ValueError('local_ned_PVA_required') from error
        if (not self._epoch or self._origin_query is not None or self.command_error
                or not self._send_ready('set_position_target_local_ned_send')):
            return False
        self._address()
        boot_ms = int((self._odometry['boot']/1e6 + now-self._odometry['received'])*1000.) % 2**32
        try:
            self._encoder.set_position_target_local_ned_send(boot_ms, self.system_id, self.component_id,
                M.MAV_FRAME_LOCAL_NED, _PVA_MASK, *position, *velocity, *acceleration, 0., 0.)
        except Exception as error:
            self.command_error = self.command_error or f'FC_setpoint_send_error:{type(error).__name__}'
            return False
        return True


def poll_fc(link, now, *, max_messages=64):
    """Drain a bounded nonblocking batch, revoking the epoch on receive failure."""
    now = _time(now)
    if type(max_messages) is not int or not 1 <= max_messages <= 4096:
        raise ValueError('bounded_positive_receive_limit_required')
    receive_error = ''
    try:
        for _ in range(max_messages):
            msg = link.mav.recv_msg()
            if msg is None:break
            link.receive(msg, now)
            if link.message_observer is not None:
                try:
                    link.message_observer(msg, now)
                except Exception as error:
                    # An optional display sink must not take down the FC control loop.
                    link.message_observer_error = type(error).__name__
                    link.message_observer = None
        else:
            if link.mav.recv_msg() is not None:
                receive_error = 'FC_receive_backlog_exceeded'
    except Exception as error:
        receive_error = 'FC_receive_error:'+type(error).__name__
    if receive_error:
        link.invalidate(receive_error)
    return receive_error


def drive_execution(execution, link, now, wall_time, *, max_messages=64):
    """One bounded, nonblocking IO/control iteration; never starts execution."""
    now = _time(now)
    receive_error = poll_fc(link, now, max_messages=max_messages)
    if receive_error:
        execution.stop(receive_error, now=now)
        # Even persistent RX failure must advance pending-command deadlines and
        # permit best-effort STOP on a still-writable, previously selected link.
    result = execution.tick(now, link.feedback(now), wall_time)
    result.update(setpoint_sent=False, commands_sent=[])
    try:
        if result['setpoint'] is not None:
            if not link.send_setpoint(result['setpoint'], now):
                raise RuntimeError('setpoint_send_failed')
            execution.observe_setpoint_sent(now)
            result['setpoint_sent'] = True
        for event in result['commands']:
            if not link.send_command(event, now):
                raise RuntimeError('command_send_failed')
            result['commands_sent'].append(event)
    except Exception:
        if result['commands'] and link._pending is None:
            # A failed PVA write can prevent a queued control event from ever
            # reaching send_command. Resolve only that unsent local output;
            # an earlier unresolved ARM stays pending until its own completion.
            link.last_control_finished = now
        execution.stop('FC_output_send_failed', now=now)
        result.update(phase=execution.phase, reason=execution.reason, setpoint=None, commands=[], can_start=False)
    return result
