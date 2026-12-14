"""Persistent Pi FC/RF serial owner. No SSH, video transport, or auto ARM.

Only explicitly addressed RTL and idle, disarmed board-level calibration are
forwarded to the FC. Missing GPS/HOME display
observations may be requested individually, with bounded attempts and no rate or
parameter changes. Path receipts and synthetic rehearsals stay in memory.
Flight execution additionally requires a local validated
configuration, matching laptop configuration hash and the existing START contract.
"""
import argparse
import hashlib
import math
import os
import re
import signal
import time
from types import SimpleNamespace

from . import station_preflight as preflight
from . import station_prepare as prepare
from . import station_rehearsal as rehearsal
from .station_execution import _open_fc, _RadioOutput, load_config, validate_config, PAYLOAD_TYPE as EXECUTION
from .station_live_status import FCStatus, TelemetryForwarder


_DISPLAY_MESSAGES = {'GPS_RAW_INT': 24, 'HOME_POSITION': 242}
_DISPLAY_INTERVAL = 10.
_DISPLAY_ATTEMPTS = 3


def config_digest(config):
    return hashlib.sha256(prepare.compact(validate_config(config)).encode()).hexdigest()


def devices(fc_device, radio_device):
    """Resolve explicit roles, never infer FC/radio from tty enumeration order."""
    if fc_device is None:
        state, detail, metrics = preflight.fc_port_readiness(None)
        if state != 'pass':
            raise ValueError(detail)
        fc_device = metrics['device']
    for value in (fc_device, radio_device):
        if (not isinstance(value, str) or not value.startswith('/dev/')
                or '\x00' in value or any(part in ('.', '..') for part in value.split('/'))):
            raise ValueError('absolute_device_path_required')
    if os.path.realpath(fc_device) == os.path.realpath(radio_device):
        raise ValueError('separate_FC_and_radio_ports_required')
    return fc_device, radio_device


class Relay:
    """One bounded receive loop; latest display samples cannot delay commands."""
    def __init__(self, connection, radio, settings, *, execution_config=None, clock=time.monotonic):
        from pymavlink.dialects.v20 import common as M
        self.M, self.clock = M, clock
        self.connection, self.radio, self.settings = connection, radio, settings
        self.output = _RadioOutput(radio)
        self.parser = prepare.codec(self.output, preflight.REMOTE_ID)
        self.status = FCStatus(settings['system_id'], settings['component_id'])
        self.forwarder = TelemetryForwarder(self.output, settings['radio_baud'])
        self.latest, self.fc_latest = {}, {}
        self.last_ping = -math.inf
        self.ping_nonce = None
        self.rtl = None
        self.rtl_nonce = None
        self.level = None
        self.level_nonces = []
        self.owner = self.receiver = None
        self.owner_at = -math.inf
        self.recent_sessions = []
        self.config = validate_config(execution_config) if execution_config is not None else None
        self.config_hash = config_digest(self.config) if self.config is not None else None
        self.session = self.link = None
        self.radio_failed = False
        self.radio_rx = self.fc_rx = self.fc_tx = 0
        # Nonce rotation does not restart this boot-scoped, six-attempt budget.
        self.display_request_count = 0
        self.display_attempts = dict.fromkeys(_DISPLAY_MESSAGES, 0)
        self.display_last_request = -math.inf
        self.display_pending = None
        self.display_disabled = False

    def observe(self, message, now):
        if (message.get_srcSystem(), message.get_srcComponent()) != self.status.source:
            return
        kind = message.get_type()
        epoch = self.status.epoch
        accepted = self.status.feed(bytes(message.get_msgbuf()), now)
        if self.level is not None and (self.status.epoch != epoch or self.status.restart_pending):
            self.level.invalidate('FC_restart_unconfirmed')
        if self.status.epoch != epoch:
            self.latest.clear()
            self.fc_latest.clear()
            self.display_attempts = dict.fromkeys(_DISPLAY_MESSAGES, 0)
            self.display_pending = None
            self.display_disabled = False
        if self.status.restart_pending:
            # Keep the new heartbeat visible, but do not re-age an old HOME or
            # prime a new execution owner with observations from the old boot.
            self.latest = {k: v for k, v in self.latest.items() if k == 'HEARTBEAT'}
            self.fc_latest = {k: v for k, v in self.fc_latest.items() if k == 'HEARTBEAT'}
        if (kind in ('HEARTBEAT', 'EXTENDED_SYS_STATE', 'ODOMETRY', 'ESTIMATOR_STATUS')
                and (not self.status.restart_pending or kind == 'HEARTBEAT')):
            self.fc_latest[kind] = (message, now)
        if self.rtl is not None:
            self.rtl.receive(message, now)
        if self.level is not None and self.level.receive(message, now):
            # Only this selected FC transaction's new ACK/start/progress/result;
            # never add generic COMMAND_ACK or STATUSTEXT forwarding.
            self.output.write(bytes(message.get_msgbuf()))
        self._display_ack(message, now)
        if (kind == 'COMMAND_ACK' and message.command == self.M.MAV_CMD_NAV_RETURN_TO_LAUNCH
                and getattr(message, 'target_system', 0) in (0, preflight.LOCAL_ID)
                and getattr(message, 'target_component', 0) in (0, preflight.COMPONENT)
                and self.rtl is not None and self.rtl.active):
            self.output.write(bytes(message.get_msgbuf()))
        for observed in accepted:
            self.latest[observed.get_type()] = (observed, now)

    def _display_event(self, kind, state, **fields):
        try:
            prepare.emit(dict(event='display_request', state=state, message=kind,
                message_id=_DISPLAY_MESSAGES[kind], attempt=self.display_attempts[kind],
                fc_epoch=self.status.epoch, fc_request_attempts=self.display_request_count,
                **fields))
        except OSError:
            pass  # Optional stdout diagnostics must not interrupt the FC owner.

    def _display_ack(self, message, now):
        # COMMAND_ACK contains no requested message ID. One outstanding request,
        # a short ACK window and long spacing keep it separate from flight ACKs.
        if (message.get_type() != 'COMMAND_ACK'
                or message.command != self.M.MAV_CMD_REQUEST_MESSAGE
                or self.display_pending is None):
            return
        kind, sent = self.display_pending
        encoder = self.connection.mav
        if (not 0. <= now-sent <= 2.
                or getattr(message, 'target_system', 0) not in (0, encoder.srcSystem)
                or getattr(message, 'target_component', 0) not in (0, encoder.srcComponent)):
            return
        if message.result == self.M.MAV_RESULT_IN_PROGRESS:
            return
        self.display_pending = None
        if message.result == self.M.MAV_RESULT_UNSUPPORTED:
            self.display_disabled = True  # This FC does not support command 512.
        self._display_event(kind, 'ack', result=message.result)

    def _request_display(self, now):
        """Read-only one-shot requests; never grant flight or synthesize GPS/HOME."""
        if (self.display_disabled or self.radio_failed or self.status.restart_pending
                or self.session is not None or self.owner is not None
                or (self.rtl is not None and self.rtl.active)
                or self._level_busy(now)
                or getattr(self.connection, 'portdead', False)
                or not self._heartbeat(now) or self.ping_nonce is None
                or not 0. <= now-self.last_ping <= 4.
                or now-self.display_last_request < _DISPLAY_INTERVAL):
            return
        missing = [kind for kind in _DISPLAY_MESSAGES if kind not in self.status.last
                   and self.display_attempts[kind] < _DISPLAY_ATTEMPTS]
        if not missing:
            return
        kind = min(missing, key=self.display_attempts.get)
        self.display_attempts[kind] += 1
        self.display_request_count += 1
        self.display_last_request, self.display_pending = now, (kind, now)
        try:
            # Reuse the sole FC connection/encoder. 512 is a single-instance
            # request, unlike the flight owner's SET_MESSAGE_INTERVAL bundle.
            self.connection.mav.command_long_send(*self.status.source,
                self.M.MAV_CMD_REQUEST_MESSAGE, 0, float(_DISPLAY_MESSAGES[kind]),
                0., 0., 0., 0., 0., 0.)
            if getattr(self.connection, 'portdead', False):
                raise OSError('FC_port_write_failed')
        except Exception as error:
            self.display_disabled, self.display_pending = True, None
            self._display_event(kind, 'write_failed', error=type(error).__name__)
            return
        # pymavlink's send API does not confirm receipt (or partial serial writes).
        # Count attempts separately from forwarded RTL bytes and real observations.
        self._display_event(kind, 'attempted')

    def _heartbeat(self, now, *, disarmed=False):
        value = self.fc_latest.get('HEARTBEAT')
        if value is None:
            return False
        message, received = value
        from .station_rtl import _VEHICLES
        return (0. <= now-received <= 2. and message.autopilot == self.M.MAV_AUTOPILOT_PX4
                and message.type in _VEHICLES
                and (not disarmed or not message.base_mode & self.M.MAV_MODE_FLAG_SAFETY_ARMED))

    def _native_rtl(self, message, now):
        if (message.command != self.M.MAV_CMD_NAV_RETURN_TO_LAUNCH
                or (message.target_system, message.target_component) != self.status.source
                or message.confirmation != 0
                or any(getattr(message, 'param'+str(i)) != 0. for i in range(1, 8))
                or now-self.last_ping > 4. or not self._heartbeat(now)
                or self.rtl_nonce == self.ping_nonce):
            return
        from .station_rtl import NativeRTL
        wire = bytes(message.get_msgbuf())

        def send(*_args):
            count = self.connection.write(wire)
            if count != len(wire):
                raise OSError('partial_FC_write')
            self.fc_tx += count

        # Preserve the original laptop source and bytes, including ACK addressing.
        owner = SimpleNamespace(system_id=self.settings['system_id'],
            component_id=self.settings['component_id'], sender=(preflight.LOCAL_ID, preflight.COMPONENT),
            mav=self.connection, _address=lambda: None,
            _encoder=SimpleNamespace(command_long_send=send))
        transaction = NativeRTL(owner)
        heartbeat, received = self.fc_latest['HEARTBEAT']
        transaction.receive(heartbeat, received)
        if not transaction.ready(now):
            return
        if self.link is not None:
            # Same FC owner hands control to RTL; an old LAND/setpoint loop must stop.
            self.link._pending = self.link._origin_query = None
            self.link.native_rtl = transaction
        self.rtl, self.rtl_nonce = transaction, self.ping_nonce
        if self.level is not None:
            self.level.invalidate('RTL_requested')  # Explicit RTL keeps its existing priority.
        transaction.request(now)

    def _level_busy(self, now):
        if self.level is None or not self.level.active:
            return False
        from .station_rtl import LEVEL_TIMEOUT_SEC
        result = self.level.status(now)
        if result['state'] in ('confirmed', 'failed') or (
                result['state'] == 'rejected' and not result['accepted']):
            return False
        # Losing the observer/nonce does not cancel an FC calibration. Keep its
        # original bounded reservation; never issue another command as recovery.
        return now-self.level.started <= LEVEL_TIMEOUT_SEC

    def _native_level(self, message, now):
        if (message.command != self.M.MAV_CMD_PREFLIGHT_CALIBRATION
                or (message.target_system, message.target_component) != self.status.source
                or message.confirmation != 0
                or any(getattr(message, 'param'+str(i)) != (2. if i == 5 else 0.)
                       for i in range(1, 8))
                or self.ping_nonce is None or self.ping_nonce in self.level_nonces
                or not 0. <= now-self.last_ping <= 4.
                or not self._heartbeat(now, disarmed=True)
                or self.status.restart_pending or self.radio_failed
                or self.owner is not None or self.session is not None or self.link is not None
                or (self.rtl is not None and self.rtl.active)
                or self._level_busy(now)):
            return
        from .station_rtl import NativeLevelCalibration
        wire = bytes(message.get_msgbuf())

        def send(*_args):
            count = self.connection.write(wire)
            if count != len(wire):
                raise OSError('partial_FC_write')
            self.fc_tx += count

        owner = SimpleNamespace(system_id=self.settings['system_id'],
            component_id=self.settings['component_id'], sender=(preflight.LOCAL_ID, preflight.COMPONENT),
            mav=self.connection, _address=lambda: None,
            _encoder=SimpleNamespace(command_long_send=send))
        transaction = NativeLevelCalibration(owner)
        heartbeat, received = self.fc_latest['HEARTBEAT']
        transaction.receive(heartbeat, received)
        if not transaction.ready(now):
            return
        self.level = transaction
        self.level_nonces = (self.level_nonces+[self.ping_nonce])[-16:]
        transaction.request(now)

    def _release(self):
        if self.owner is not None:
            self.recent_sessions.append(self.owner)
            self.recent_sessions = self.recent_sessions[-16:]
        self.owner = self.receiver = None
        self.session = self.link = None

    def _expired(self, now):
        if self.session is not None:
            return  # ExecutionSession alone decides safe exit / link-loss action.
        if isinstance(self.receiver, prepare.Receiver):
            self.receiver.expire()
            # The tick can precede packet acceptance. The receiver owns its
            # lease and must clear the held bytes before we drop the reference.
            if self.receiver.release_reason is None:
                return
        if self.owner is not None and now-self.owner_at > 4.:
            self._release()

    def _start_execution(self, request, now):
        from .field_fc_link import FieldFCLink, _MULTICOPTERS
        from .field_session import ExecutionSession
        if (not self._heartbeat(now, disarmed=True)
                or self.fc_latest['HEARTBEAT'][0].type not in _MULTICOPTERS):
            return 'disarmed_MC_FC_required'
        if request.get('q') != 0 or request.get('o') != 'begin':
            return 'begin_required'
        # Validate the first upload packet before constructing an active FC owner.
        trial = prepare.Receiver(request['n'], hold=True, clock=self.clock)
        result = trial.handle(request)
        if result is None or result.get('ok') is not True:
            return result.get('e', 'invalid_begin') if result else 'invalid_begin'
        limits = self.config['limits']
        self.link = FieldFCLink(self.connection, system_id=self.settings['system_id'],
            component_id=self.settings['component_id'],
            reference_tolerance_m=min(limits['start_tolerance_m'], limits['arrival_tolerance_m']),
            reference_acceleration_m_s2=limits['max_acceleration'])
        self.link.message_observer = self.observe
        for message, received in sorted(self.fc_latest.values(), key=lambda row: row[1]):
            if now-received <= .3:
                self.link.receive(message, received)
        self.session = ExecutionSession(request['n'], self.link, self.config['reference'], limits,
            profile_revision=self.config['field_profile_revision'], clock=self.clock)
        return None

    def _tunnel(self, message, now):
        payload_type = message.payload_type
        if payload_type not in (prepare.PAYLOAD_TYPE, rehearsal.PAYLOAD_TYPE, EXECUTION):
            return
        request = prepare.decode(message, remote=True, payload_type=payload_type)
        if request is None:
            return
        nonce, seq = request.get('n'), request.get('q')
        if (not isinstance(nonce, str) or not re.fullmatch(r'[0-9a-f]{16}', nonce)
                or int(nonce, 16) == 0 or type(seq) is not int):
            return
        key = (payload_type, nonce)
        reply = dict(n=nonce, q=seq, ok=False)
        self._expired(now)
        if self._level_busy(now) or (self.owner is not None and self.owner != key):
            reply['e'] = 'busy'
        elif self.owner is None and key in self.recent_sessions:
            reply['e'] = 'session_expired'
        elif payload_type == EXECUTION:
            if self.config is None:
                reply['e'] = 'execution_disabled'
            elif request.get('o') == 'hello':
                if (set(request) != {'n', 'q', 'o', 'c'} or seq != -3
                        or request['c'] != self.config_hash):
                    reply['e'] = 'execution_config_mismatch'
                elif self.owner == key or self._heartbeat(now, disarmed=True):
                    self.owner, self.owner_at = key, now
                    reply.update(ok=True, c=self.config_hash)
                else:
                    reply['e'] = 'fresh_disarmed_FC_required'
            elif self.owner != key:
                reply['e'] = 'hello_required'
            else:
                error = None if self.session is not None else self._start_execution(request, now)
                if error:
                    reply['e'] = error
                else:
                    reply = self.session.handle(request)
                    self.owner_at = now
        else:
            start_operation = 'begin' if payload_type == prepare.PAYLOAD_TYPE else 'pose'
            if self.owner is None:
                if seq != 0 or request.get('o') != start_operation:
                    reply['e'] = 'begin_required'
                else:
                    receiver = (prepare.Receiver(nonce, hold=True, clock=self.clock)
                                if payload_type == prepare.PAYLOAD_TYPE else rehearsal.Receiver(nonce))
                    reply = receiver.handle(request)
                    if reply is not None and reply.get('ok'):
                        self.owner, self.receiver, self.owner_at = key, receiver, now
            else:
                reply = self.receiver.handle(request)
                if reply is not None and reply.get('ok'):
                    self.owner_at = now
        if reply is not None:
            prepare.send(self.parser, reply, preflight.LOCAL_ID, payload_type=payload_type)

    def receive_radio(self, payload, now):
        self.radio_rx += len(payload)
        for message in self.parser.parse_buffer(payload) or ():
            if (message.get_srcSystem(), message.get_srcComponent()) != (preflight.LOCAL_ID, preflight.COMPONENT):
                continue
            kind = message.get_type()
            if (kind == 'PING' and message.target_system == preflight.REMOTE_ID
                    and message.target_component == preflight.COMPONENT
                    and 0 < message.time_usec < 2**63):
                if self.level is not None and message.time_usec != self.ping_nonce:
                    self.level.invalidate('radio_session_changed')
                self.last_ping, self.ping_nonce = now, message.time_usec
                self.parser.ping_send(message.time_usec, message.seq, preflight.LOCAL_ID, preflight.COMPONENT)
                # HOME is normally emitted once; a new laptop query still needs
                # that static reference. Preserve its original MAVLink timestamp.
                if (self._heartbeat(now) and not self.status.restart_pending
                        and 'HOME_POSITION' in self.status.last):
                    self.latest['HOME_POSITION'] = (self.status.last['HOME_POSITION'], now)
            elif kind == 'COMMAND_LONG':
                if message.command == self.M.MAV_CMD_PREFLIGHT_CALIBRATION:
                    self._native_level(message, now)
                else:
                    self._native_rtl(message, now)
            elif kind == 'TUNNEL':
                self._tunnel(message, now)

    def tick(self, *, stopping=False):
        now = self.clock()
        if self.session is not None:
            if stopping:
                self.session.shutdown('relay_stopped')
            self.session.tick()
            # Session reads its own clock. Reusing this tick's older timestamp
            # would falsely revoke the FC epoch as receiver_clock_reversed.
            now = self.clock()
            if (self.session.feedback.get('connected') is True
                    and not self.link.native_rtl.active):
                self.link.request_observations(now)
            if self.link.feedback(now).get('observation_error'):
                self.session.shutdown('FC_stream_request_failed')
            if self.session.can_exit and now-self.owner_at > 2.5:
                self._release()
        else:
            for _ in range(64):
                message = self.connection.recv_msg()
                if message is None:
                    break
                self.fc_rx += len(message.get_msgbuf())
                self.observe(message, now)
        self._expired(now)
        if self.radio_failed or stopping:
            return self.session is None
        try:
            self.receive_radio(self.radio.read(4096), now)
            self.output.flush()
            self._forward_display(now)
            self._request_display(now)
        except (OSError, BufferError) as error:
            if self.session is None:
                raise
            self.radio_failed = True
            self.output.pending.clear()
            self.session.shutdown('radio_'+type(error).__name__)
        return self.session is None

    def _forward_display(self, now):
        if not self.output.pending:
            for kind in sorted(self.latest, key=lambda value: value not in ('HEARTBEAT', 'ESTIMATOR_STATUS')):
                message, received = self.latest[kind]
                if now-received > 1.:
                    del self.latest[kind]
                    continue
                before = self.forwarder.tx_bytes
                self.forwarder.forward([message], now)
                if self.forwarder.tx_bytes > before:
                    del self.latest[kind]
                    break
            self.output.flush()


def serve(settings, *, execution_config=None):
    settings = dict(settings)
    settings['device'], radio_device = devices(settings['device'], settings['radio_device'])
    if execution_config is not None:
        execution_config = validate_config(execution_config)
        configured_fc, configured_radio = execution_config['fc'], execution_config['radio']
        if (os.path.realpath(configured_fc['device']) != os.path.realpath(settings['device'])
                or os.path.realpath(configured_radio['device']) != os.path.realpath(radio_device)
                or configured_fc['baud'] != settings['baud']
                or configured_radio['baud'] != settings['radio_baud']
                or (configured_fc['system_id'], configured_fc['component_id']) !=
                   (settings['system_id'], settings['component_id'])):
            raise ValueError('relay_execution_ports_or_identity_mismatch')
        settings.update(sender_system=configured_fc['sender_system'],
                        sender_component=configured_fc['sender_component'])
    else:
        settings.update(sender_system=preflight.REMOTE_ID, sender_component=preflight.COMPONENT)
    connection = radio = None
    handlers, stopping = {}, []
    try:
        radio = preflight.open_radio(radio_device, settings['radio_baud'])
        radio.timeout = radio.write_timeout = 0
        os.set_blocking(radio.fileno(), False)
        connection = _open_fc(settings)
        relay = Relay(connection, radio, settings, execution_config=execution_config)
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[number] = signal.signal(number, lambda number, frame: stopping.append(number))
        prepare.emit(dict(event='relay', state='ready', fc_device=settings['device'],
            radio_device=radio_device, execution_enabled=execution_config is not None,
            flight_ready=False, telemetry_budget_bytes_s=relay.forwarder.budget,
            display_read_requests=True, display_request_interval_sec=_DISPLAY_INTERVAL,
            display_request_limit_per_message=_DISPLAY_ATTEMPTS, fc_request_attempts=0))
        while True:
            try:
                idle = relay.tick(stopping=bool(stopping))
            except Exception:
                if relay.session is None:
                    raise
                relay.session.shutdown('relay_runtime_error')
                time.sleep(.02)
                continue
            if idle and (stopping or relay.radio_failed):
                return 0 if not relay.radio_failed else 2
            time.sleep(.02)
    finally:
        for number, previous in handlers.items():
            signal.signal(number, previous)
        if connection is not None:
            connection.close()
        if radio is not None:
            radio.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fc-device', help='Explicit FC tty/by-id; omit only for unambiguous PX4 USB discovery')
    parser.add_argument('--radio-device', required=True, help='Pi RF modem tty/by-id, distinct from FC')
    parser.add_argument('--fc-baud', type=int, default=115200)
    parser.add_argument('--radio-baud', type=int, default=57600)
    parser.add_argument('--system-id', type=int, default=1)
    parser.add_argument('--component-id', type=int, default=1)
    parser.add_argument('--execution-config', help='Opt-in measured reference/limits; absent means receipt-only')
    parser.add_argument('--retry-sec', type=float, default=0.,
                        help='Keep retrying every N s while the FC or RF port is missing, busy or lost (0: exit)')
    args = parser.parse_args(argv)
    if (not 1200 <= args.fc_baud <= 4000000 or not 1200 <= args.radio_baud <= 4000000
            or not 1 <= args.system_id <= 255 or not 1 <= args.component_id <= 255):
        parser.error('invalid_baud_or_FC_identity')
    if not 0. <= args.retry_sec <= 3600.:
        parser.error('invalid_retry_sec')
    try:
        config = load_config(args.execution_config) if args.execution_config else None
    except (ValueError, OSError) as error:
        prepare.emit(dict(event='relay', state='failed', detail=str(error)[:256], flight_ready=False))
        return 2
    settings = dict(device=args.fc_device, baud=args.fc_baud, system_id=args.system_id,
                    component_id=args.component_id, radio_device=args.radio_device, radio_baud=args.radio_baud)
    while True:
        try:
            result = serve(dict(settings), execution_config=config)
            detail = 'radio_link_lost'
        except (ValueError, OSError, ImportError) as error:
            result, detail = 2, str(error)[:256]
            # Wrong arguments or configuration never fix themselves; missing/busy/lost ports may.
            if isinstance(error, ImportError) or (isinstance(error, ValueError) and _permanent(detail)):
                prepare.emit(dict(event='relay', state='failed', detail=detail, flight_ready=False))
                return 2
        if result != 2 or not args.retry_sec:
            if result == 2:
                prepare.emit(dict(event='relay', state='failed', detail=detail, flight_ready=False))
            return result
        prepare.emit(dict(event='relay', state='retrying', detail=detail, retry_sec=args.retry_sec,
                          flight_ready=False))
        time.sleep(args.retry_sec)


def _permanent(detail):
    return (detail in ('absolute_device_path_required', 'separate_FC_and_radio_ports_required')
            or detail.startswith('relay_execution') or detail.startswith('invalid_'))


if __name__ == '__main__':
    raise SystemExit(main())
