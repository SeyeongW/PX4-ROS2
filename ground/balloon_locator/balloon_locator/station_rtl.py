"""Explicit native PX4 commands over the RF relay: RTL, and level (horizon) calibration.

RTL: no ARM, fallback LAND or path commands.

Idle commands use RF and the persistent Pi relay. Active execution routes RTL
through its existing RF owner instead. An accepted ACK and
a later AUTO.RTL heartbeat are separate evidence; neither proves arrival/landing.
"""
import argparse
import re
import time

from pymavlink.dialects.v20 import common as M
from drone.common import _ack_addressed_to


_VEHICLES = {M.MAV_TYPE_FIXED_WING, M.MAV_TYPE_QUADROTOR, M.MAV_TYPE_COAXIAL,
             M.MAV_TYPE_HELICOPTER, M.MAV_TYPE_HEXAROTOR, M.MAV_TYPE_OCTOROTOR,
             M.MAV_TYPE_TRICOPTER, M.MAV_TYPE_DODECAROTOR, M.MAV_TYPE_DECAROTOR,
             M.MAV_TYPE_VTOL_DUOROTOR, M.MAV_TYPE_VTOL_QUADROTOR,
             M.MAV_TYPE_VTOL_TILTROTOR, M.MAV_TYPE_VTOL_RESERVED2,
             M.MAV_TYPE_VTOL_RESERVED3, M.MAV_TYPE_VTOL_RESERVED4,
             M.MAV_TYPE_VTOL_RESERVED5}


class NativeRTL:
    """One bounded command on an already-owned transport; never auto-retry flight.

COMMAND_ACK has no nonce, so a delayed ACK cannot prove which repeated request
it acknowledges. One send per owner plus a later heartbeat limits this ambiguity.
The latch remains set after rejection/timeout: the old route must not restart.
"""
    def __init__(self, link):
        self.link = link
        self.heartbeat = None
        self.started = self.accepted_at = self.observed_at = None
        self.state, self.reason = 'idle', ''

    @property
    def active(self):
        return self.started is not None

    @property
    def terminal(self):
        return self.state in ('confirmed', 'rejected', 'timeout', 'send_failed', 'link_lost')

    def ready(self, now):
        return (not self.active and self.heartbeat is not None
                and 0. <= now-self.heartbeat['received'] <= 2.
                and not getattr(self.link.mav, 'portdead', False))

    def request(self, now):
        if self.active:
            return True  # RF retries never submit another FC command.
        if not self.ready(now):
            return False
        self.started, self.state = now, 'requested'
        self.link._pending = None
        self.link._origin_query = None
        try:
            self.link._address()
            self.link._encoder.command_long_send(self.link.system_id, self.link.component_id,
                M.MAV_CMD_NAV_RETURN_TO_LAUNCH, 0, 0., 0., 0., 0., 0., 0., 0.)
        except Exception as error:
            # Even partial/uncertain writes must not resume the previous path.
            self.state, self.reason = 'send_failed', type(error).__name__
        return True

    def receive(self, message, now):
        if (message.get_srcSystem(), message.get_srcComponent()) != (self.link.system_id, self.link.component_id):
            return
        kind = message.get_type()
        if kind == 'HEARTBEAT':
            if (message.autopilot != M.MAV_AUTOPILOT_PX4 or message.type not in _VEHICLES
                    or type(message.custom_mode) is not int or not 0 <= message.custom_mode < 2**32
                    or type(message.base_mode) is not int or not 0 <= message.base_mode <= 255):
                self.heartbeat = None
                if self.active and not self.terminal:
                    self.state, self.reason = 'link_lost', 'FC_identity_changed'
                return
            self.heartbeat = dict(received=now, rtl=((message.custom_mode >> 16) & 255,
                                                  (message.custom_mode >> 24) & 255) == (4, 5))
            if (not self.terminal and self.accepted_at is not None
                    and now > self.accepted_at and self.heartbeat['rtl']):
                self.observed_at, self.state = now, 'confirmed'
        elif (kind == 'COMMAND_ACK' and self.active and not self.terminal
                and message.command == M.MAV_CMD_NAV_RETURN_TO_LAUNCH
                and now > self.started and _ack_addressed_to(message, *self.link.sender)
                and type(message.result) is int and 0 <= message.result < M.MAV_RESULT_ENUM_END):
            if message.result == M.MAV_RESULT_ACCEPTED:
                if self.accepted_at is None:
                    self.accepted_at, self.state = now, 'accepted'
            elif message.result != M.MAV_RESULT_IN_PROGRESS:
                self.state, self.reason = 'rejected', 'FC_result_'+str(message.result)

    def status(self, now):
        if self.active and not self.terminal and now-self.started > 8.:
            self.state, self.reason = 'timeout', ('mode_unconfirmed' if self.accepted_at is not None else 'ACK_unconfirmed')
        return dict(state=self.state, accepted=self.accepted_at is not None,
                    mode_observed=self.observed_at is not None, reason=self.reason,
                    terminal=self.terminal, landing_verified=False)


LEVEL_TIMEOUT_SEC = 40.   # PX4 level calibration normally finishes in a few seconds


class NativeLevelCalibration:
    """One PX4 board-level (accelerometer horizon) calibration; only while the FC reports DISARMED.

    MAV_CMD_PREFLIGHT_CALIBRATION param5=2.
    Success requires its ACK, followed by PX4's level-start and level-done texts.
    COMMAND_ACK/STATUSTEXT have no transaction nonce; one bounded send and exact
    message ordering reduce ambiguity but do not authenticate delayed FC messages.
    The vehicle must stand still in its reference (hover-level) attitude while it runs.
    """
    def __init__(self, link):
        self.link = link
        self.heartbeat = None
        self.started = self.accepted_at = None
        self.level_started_at = self.last_received = None
        self.state, self.reason, self.progress = 'idle', '', None

    @property
    def active(self):
        return self.started is not None

    @property
    def terminal(self):
        return self.state in ('confirmed', 'failed', 'rejected', 'timeout', 'send_failed', 'link_lost', 'armed')

    def ready(self, now):
        return (not self.active and self.heartbeat is not None and not self.heartbeat['armed']
                and 0. <= now-self.heartbeat['received'] <= 2.
                and not getattr(self.link.mav, 'portdead', False))

    def request(self, now):
        if self.active:
            return True
        if not self.ready(now):
            return False
        self.started, self.state = now, 'requested'
        try:
            self.link._address()
            self.link._encoder.command_long_send(self.link.system_id, self.link.component_id,
                M.MAV_CMD_PREFLIGHT_CALIBRATION, 0, 0., 0., 0., 0., 2., 0., 0.)
        except Exception as error:
            self.state, self.reason = 'send_failed', type(error).__name__
        return True

    def receive(self, message, now):
        """Return true only for new ACK/text evidence belonging to this transaction."""
        if (message.get_srcSystem(), message.get_srcComponent()) != (self.link.system_id, self.link.component_id):
            return False
        self.status(now)
        self.last_received = now
        before = (self.state, self.accepted_at, self.level_started_at, self.progress)
        kind = message.get_type()
        if kind == 'HEARTBEAT':
            if (message.autopilot != M.MAV_AUTOPILOT_PX4 or message.type not in _VEHICLES
                    or type(message.base_mode) is not int or not 0 <= message.base_mode <= 255):
                self.heartbeat = None
                if self.active and not self.terminal:
                    self.state, self.reason = 'link_lost', 'FC_identity_changed'
                return False
            armed = bool(message.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED)
            self.heartbeat = dict(received=now, armed=armed)
            if armed and self.active and not self.terminal:
                self.state, self.reason = 'armed', 'FC_armed_during_calibration'
        elif (kind == 'COMMAND_ACK' and self.active and not self.terminal
                and message.command == M.MAV_CMD_PREFLIGHT_CALIBRATION
                and now > self.started and _ack_addressed_to(message, *self.link.sender)
                and type(message.result) is int and 0 <= message.result < M.MAV_RESULT_ENUM_END):
            if message.result in (M.MAV_RESULT_ACCEPTED, M.MAV_RESULT_IN_PROGRESS):
                if self.accepted_at is None:
                    self.accepted_at, self.state = now, 'accepted'
            else:
                self.state, self.reason = 'rejected', 'FC_result_'+str(message.result)
        elif (kind == 'STATUSTEXT' and self.active and not self.terminal
                and self.accepted_at is not None and now > self.started):
            text = str(getattr(message, 'text', '')).strip().lower()
            if text == '[cal] calibration started: 2 level':
                if self.level_started_at is None:
                    self.level_started_at = now
            elif text == '[cal] calibration failed: level':
                self.state, self.reason = 'failed', text
            elif self.level_started_at is None:
                return False
            elif text == '[cal] calibration done: level':
                self.state, self.progress = 'confirmed', 100
            elif text == '[cal] calibration cancelled':
                self.state, self.reason = 'failed', text
            else:
                progress = re.fullmatch(r'\[cal\] progress <(\d{1,3})>', text)
                if (progress and 0 <= int(progress[1]) <= 100
                        and (self.progress is None or int(progress[1]) > self.progress)):
                    self.progress = int(progress[1])
        return (kind in ('COMMAND_ACK', 'STATUSTEXT') and
                before != (self.state, self.accepted_at, self.level_started_at, self.progress))

    def invalidate(self, reason):
        if self.active and not self.terminal:
            self.state, self.reason = 'link_lost', reason

    def status(self, now):
        if self.active and not self.terminal and now-self.started > LEVEL_TIMEOUT_SEC:
            self.state, self.reason = 'timeout', ('result_unconfirmed' if self.accepted_at is not None else 'ACK_unconfirmed')
        if self.active and not self.terminal:
            if now < max(self.started, self.last_received or self.started):
                self.invalidate('receiver_clock_reversed')
            elif getattr(self.link.mav, 'portdead', False):
                self.invalidate('FC_port_closed')
            elif self.heartbeat is None or not 0. <= now-self.heartbeat['received'] <= 2.:
                self.invalidate('FC_heartbeat_stale')
        return dict(state=self.state, accepted=self.accepted_at is not None, progress=self.progress,
                    reason=self.reason, terminal=self.terminal, confirmed=self.state == 'confirmed')


def run_radio(settings, device, baud, nonce, action='rtl'):
    """Use the existing persistent Pi relay; no SSH startup or second FC owner."""
    from .station_execution import _open_fc
    from .field_fc_link import FieldFCLink
    from . import station_preflight as preflight
    from .station_prepare import emit
    connection = link = command = None
    def report(**value):
        emit(dict(event=action, nonce=nonce, transport='telemetry', **value))
    try:
        state, detail, _ = preflight.port_readiness(device)
        if state != 'pass':
            raise RuntimeError(detail)
        config = dict(device=device, baud=baud, system_id=settings['system_id'],
            component_id=settings['component_id'], sender_system=preflight.LOCAL_ID,
            sender_component=preflight.COMPONENT)
        connection = _open_fc(config)
        connection.port.reset_input_buffer()
        link = FieldFCLink(connection, system_id=settings['system_id'], component_id=settings['component_id'])
        command = link.native_rtl if action == 'rtl' else NativeLevelCalibration(link)
        challenge = int(nonce, 16)
        deadline, next_ping, last = time.monotonic()+4., 0., None
        confirmed = False
        while True:
            now = time.monotonic()
            if (not confirmed or action == 'level') and now >= next_ping:
                link._encoder.ping_send(challenge, 0, preflight.REMOTE_ID, preflight.COMPONENT)
                next_ping = now+.7
            for _ in range(64):
                message = connection.recv_msg()
                if message is None:
                    break
                if preflight.ping_matches(message, challenge, 0):
                    confirmed = True
                elif confirmed:
                    link.receive(message, now)
                    if command is not link.native_rtl:
                        command.receive(message, now)
            else:
                raise RuntimeError('RF_receive_backlog_exceeded')
            if not command.active:
                if confirmed and command.ready(now):
                    command.request(now)
                elif now >= deadline:
                    if action == 'level' and command.heartbeat is not None and command.heartbeat['armed']:
                        raise RuntimeError('FC_armed_level_calibration_refused')
                    raise TimeoutError('fresh_relay_nonce_and_PX4_heartbeat_missing')
            result = command.status(now)
            if result != last:
                report(**result)
                last = result
            if result['terminal']:
                return 0 if result.get('mode_observed') or result.get('confirmed') else 2
            time.sleep(.02)
    except Exception as error:
        if command is not None:
            result = command.status(time.monotonic())
        elif action == 'rtl':
            result = dict(accepted=False, mode_observed=False, landing_verified=False)
        else:
            result = dict(accepted=False, progress=None, confirmed=False)
        result.update(state='failed', reason=str(error)[:256], terminal=True)
        report(**result)
        return 2
    finally:
        if connection is not None:
            connection.close()


def main(argv=None):
    from . import station_preflight as preflight
    from .station_live_status import fc_settings
    from .station_execution import _nonce
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--telemetry-device', default=preflight.DEFAULT_DEVICE)
    parser.add_argument('--telemetry-baud', type=int, default=57600)
    parser.add_argument('--execution-config')
    parser.add_argument('--nonce', required=True)
    parser.add_argument('--action', choices=('rtl', 'level'), default='rtl',
                        help='rtl: native return-to-launch, level: accelerometer level calibration (disarmed only)')
    args = parser.parse_args(argv)
    _nonce(args.nonce)
    if not args.execute:
        parser.error('explicit_execute_required')
    if not 0 < int(args.nonce, 16) < 2**63:
        parser.error('63_bit_relay_nonce_required')
    preflight.validate_inputs('balloon-pi', args.telemetry_device, args.telemetry_baud)
    settings = fc_settings(args.execution_config)
    return run_radio(settings, args.telemetry_device, args.telemetry_baud, args.nonce, args.action)


if __name__ == '__main__':
    raise SystemExit(main())
