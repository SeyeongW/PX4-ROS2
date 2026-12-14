"""Opt-in Pi USB/UART execution service; configuration checks open no devices.

The RF path receipt is not flight approval. A fresh FC observation and a separate
hash-bound START are required. Losing RF or receiving a process stop requests
landing; the FC loop remains alive until the session confirms a safe exit.
This module does not deploy over SSH or enable the hardware UI's flight button.
"""
import argparse
import base64
import os
from pathlib import Path
import re
import signal
import time

from . import station_prepare as prepare


PAYLOAD_TYPE = 32770
PERIOD_SECONDS = .02
TERMINAL_GRACE_SECONDS = 2.5
MAX_CONFIG_BYTES = 16384
MAX_RADIO_BYTES = 4096


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('invalid_' + name)
    return value


def _serial_config(value, *, fc=False):
    keys = {'device', 'baud'}
    if fc:
        keys |= {'system_id', 'component_id', 'sender_system', 'sender_component'}
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError('invalid_serial_fields')
    device = value['device']
    if (not isinstance(device, str) or not device.startswith('/dev/')
            or not 6 <= len(device) <= 4096 or '\x00' in device
            or any(part in ('.', '..') for part in device.split('/'))
            or not os.path.realpath(device).startswith('/dev/')):
        raise ValueError('absolute_dev_serial_path_required')
    result = dict(device=device, baud=_integer(value['baud'], 1200, 4000000, 'baud'))
    for key in keys - {'device', 'baud'}:
        result[key] = _integer(value[key], 1, 255, key)
    if fc and ((result['system_id'], result['component_id'])
               == (result['sender_system'], result['sender_component'])):
        raise ValueError('distinct_FC_and_sender_ids_required')
    return result


def validate_config(value):
    """Validate measured reference and explicit ports without opening either."""
    from .field_session import validate_setup
    keys = {'schema_version', 'field_profile_revision', 'reference', 'limits', 'fc', 'radio'}
    if (not isinstance(value, dict) or set(value) != keys
            or type(value.get('schema_version')) is not int or value['schema_version'] != 1):
        raise ValueError('invalid_execution_config_schema')
    reference, limits, revision = validate_setup(value['reference'], value['limits'],
                                                  value['field_profile_revision'])
    fc, radio = _serial_config(value['fc'], fc=True), _serial_config(value['radio'])
    if os.path.realpath(fc['device']) == os.path.realpath(radio['device']):
        raise ValueError('separate_FC_and_radio_ports_required')
    return dict(schema_version=1, field_profile_revision=revision, reference=reference,
                limits=limits, fc=fc, radio=radio)


def load_config(path):
    with Path(path).open('rb') as stream:
        data = stream.read(MAX_CONFIG_BYTES + 1)
    if len(data) > MAX_CONFIG_BYTES:
        raise ValueError('execution_config_too_large')
    return validate_config(prepare.parse_json(data))


def _nonce(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{16}', value) or int(value, 16) == 0:
        raise ValueError('nonzero_16_hex_nonce_required')
    return value


class ExecutionClient(prepare.Client):
    """Low-rate RF client; STOP acknowledgement never means landing completed."""
    def __init__(self, port, nonce, *, timeout=.7, check_cancel=None, fc_source=(1, 1)):
        from .station_live_status import FCStatus
        super().__init__(port, _nonce(nonce), timeout=timeout, check_cancel=check_cancel,
                         payload_type=PAYLOAD_TYPE)
        self._staged = False
        self._fc_status = FCStatus(*fc_source)
        self._fc_session_confirmed = False
        self._last_display_reply = None
        self._radio_rx_bytes = self._fc_messages = 0

    def read_messages(self):
        payload = self.port.read(512)
        self._radio_rx_bytes += len(payload)
        messages = self.parser.parse_buffer(payload) or ()
        if self._fc_session_confirmed:
            now = time.monotonic()
            for message in messages:
                self._fc_messages += len(self._fc_status.feed(bytes(message.get_msgbuf()), now))
        return messages

    def _exchange(self, packet, **kwargs):
        # Only a nonce/sequence/source-matched TUNNEL reply proves this RF session.
        try:
            response = super()._exchange(packet, **kwargs)
        except prepare.RemoteRejection:
            self._fc_session_confirmed = True
            self._last_display_reply = time.monotonic()
            raise
        self._fc_session_confirmed = True
        self._last_display_reply = time.monotonic()
        return response

    def fc_status(self):
        from .station_live_status import RF_REPLY_MAX_AGE_SEC
        now = time.monotonic()
        age = None if self._last_display_reply is None else now-self._last_display_reply
        packet = self._fc_status.snapshot(now, None,
            detail='실행 RF 소유자의 FC 수신 · 비행 승인 아님')
        packet.update(transport='telemetry', ssh_state='disabled',
            fc_port_state='pass' if packet['connected'] else 'unknown',
            radio_session_confirmed=age is not None and 0. <= age <= RF_REPLY_MAX_AGE_SEC,
            radio_session_age_sec=age, radio_observation_id=self._last_display_reply,
            radio_rx_bytes=self._radio_rx_bytes, fc_messages=self._fc_messages)
        return packet

    def request(self, operation, **values):
        try:
            return super().request(operation, **values)
        except prepare.RemoteRejection:
            # A negative ACK consumed this sequence; a timeout did not prove so.
            self.sequence += 1
            raise

    def stage(self, request):
        if self._staged or self.sequence != 0:
            raise ValueError('one_path_per_execution_session')
        result = prepare.exchange(self, request)
        self._staged, self.sequence = True, 0
        return result

    def open(self, config_hash):
        """Bind the persistent Pi RF owner to this nonce and exact local config."""
        if not isinstance(config_hash, str) or re.fullmatch('[0-9a-f]{64}', config_hash) is None:
            raise ValueError('execution_config_SHA256_required')
        reply = self._exchange(dict(n=self.nonce, q=-3, o='hello', c=config_hash))
        if reply.get('c') != config_hash:
            raise ValueError('Pi_execution_config_mismatch')
        return reply

    def approval(self):
        return self.request('approval')

    def status(self):
        return self.request('status')

    def pose(self):
        return self.request('pose')

    def start(self, approval_hash):
        if isinstance(approval_hash, str) and re.fullmatch(r'[0-9a-f]{64}', approval_hash):
            approval_hash = base64.urlsafe_b64encode(bytes.fromhex(approval_hash)).decode().rstrip('=')
        if (not isinstance(approval_hash, str)
                or not re.fullmatch(r'[A-Za-z0-9_-]{43}', approval_hash)
                or base64.urlsafe_b64encode(base64.urlsafe_b64decode(approval_hash + '=')).decode().rstrip('=') != approval_hash):
            raise ValueError('SHA256_approval_required')
        return self.request('start', a=approval_hash)

    def keep(self):
        return self.request('keep')

    def rtl(self):
        return self._exchange(dict(n=self.nonce, q=-2, o='rtl'), attempts=2, cancellable=False)

    def stop(self):
        return self._exchange(dict(n=self.nonce, q=-1, o='stop'), attempts=2, cancellable=False)

    def cancel(self):
        """Override receipt-only cancellation: request STOP and return its ACK."""
        return self.stop()


class _RadioOutput:
    """Bounded MAVLink byte queue; a blocked RF writer cannot stall FC ticks."""
    def __init__(self, port):
        self.port, self.pending = port, bytearray()

    def write(self, data):
        if len(self.pending) + len(data) > MAX_RADIO_BYTES:
            raise BufferError('radio_output_overflow')
        self.pending.extend(data)
        return len(data)

    def flush(self):
        if self.pending:
            try:
                count = os.write(self.port.fileno(), self.pending)
            except (BlockingIOError, InterruptedError):
                return
            if count <= 0:
                raise OSError('radio_write_failed')
            del self.pending[:count]


class _ExecutionTelemetry:
    """Latest FC display frames only; command responses own the RF queue first."""
    def __init__(self, output, config):
        from .station_live_status import FCStatus, TelemetryForwarder
        self.output = output
        self.status = FCStatus(config['fc']['system_id'], config['fc']['component_id'])
        self.forwarder = TelemetryForwarder(output, config['radio']['baud'])
        self.forwarder.budget = min(self.forwarder.budget, 768)
        self.latest = {}

    def observe(self, message, now):
        epoch = self.status.epoch
        messages = self.status.feed(bytes(message.get_msgbuf()), now)
        if self.status.epoch != epoch or self.status.restart_pending:
            self.latest.clear()
        for accepted in messages:
            kind = accepted.get_type()
            # The execution pose reply already supplies local position. Avoid heavy duplicates.
            if kind not in ('ODOMETRY', 'LOCAL_POSITION_NED'):
                self.latest[kind] = (accepted, now)

    def forward(self, now):
        if self.output.pending:
            return  # Never queue display data behind pending command acknowledgements.
        for kind in sorted(self.latest, key=lambda value: value not in ('HEARTBEAT', 'ESTIMATOR_STATUS')):
            message, received = self.latest[kind]
            if now-received > 1.:
                del self.latest[kind]
                continue
            sent = self.forwarder.tx_bytes
            self.forwarder.forward([message], now)
            if self.forwarder.tx_bytes > sent:
                del self.latest[kind]
                break  # At most one small frame per control tick, no display backlog.


def _open_fc(config):
    from pymavlink import mavutil

    class CountedSerial(mavutil.mavfile):
        # Reuse the existing exclusive serial opener before configuring baud.
        # mavserial opens/configures the port before its caller can request that
        # lock. MAVLink parsing, source discovery and wire versions stay upstream.
        def recv(self, n=None):
            return self.port.read(self.mav.bytes_needed() if n is None else n)

        def write(self, packet):
            try:
                return self.port.write(bytes(packet))
            except Exception:
                self.portdead = True
                return -1

        def close(self):
            self.port.close()

    port = prepare.preflight.open_radio(config['device'], config['baud'])
    try:
        port.timeout, port.write_timeout = 0, .01
        connection = CountedSerial(port.fileno(), config['device'],
                                   source_system=config['sender_system'],
                                   source_component=config['sender_component'])
        connection.port = port
        return connection
    except BaseException:
        port.close()
        raise


def _report(value):
    try:
        prepare.emit(value)
        return True
    except (BrokenPipeError, OSError):
        return False


def serve(config, nonce):
    """Run the explicitly requested service until actual safe-exit confirmation.

    SIGINT/TERM/HUP are stop requests, not permission to kill an active FC loop.
    No fixed runtime, process alarm or automatic restart is installed. RF silence
    is governed by ExecutionSession's lease; stdout is never the FC control path.
    """
    config, nonce = validate_config(config), _nonce(nonce)
    # Resolve all dependencies before opening either device.
    import serial  # noqa: F401
    from pymavlink import mavutil  # noqa: F401
    from .field_fc_link import FieldFCLink
    from .field_session import ExecutionSession

    radio = prepare.preflight.open_radio(config['radio']['device'], config['radio']['baud'])
    connection = session = None
    handlers = {}
    try:
        radio.timeout, radio.write_timeout = 0, 0
        os.set_blocking(radio.fileno(), False)
        connection = _open_fc(config['fc'])
        link = FieldFCLink(connection, system_id=config['fc']['system_id'],
                           component_id=config['fc']['component_id'],
                           reference_tolerance_m=min(config['limits']['start_tolerance_m'],
                                                     config['limits']['arrival_tolerance_m']),
                           reference_acceleration_m_s2=config['limits']['max_acceleration'])
        session = ExecutionSession(nonce, link, config['reference'], config['limits'],
                                   profile_revision=config['field_profile_revision'])
        output = _RadioOutput(radio)
        telemetry = _ExecutionTelemetry(output, config)
        link.message_observer = telemetry.observe
        parser = prepare.codec(output, prepare.preflight.REMOTE_ID)
        signals = []

        def stopping(number, _frame):
            if not signals:
                signals.append(number)

        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            handlers[number] = signal.signal(number, stopping)
        if not _report(dict(event='ready', state='ready', nonce=nonce,
                            execution_enabled=True, flight_ready=False)):
            session.shutdown('stdout_closed')
        finish_deadline = None
        radio_failed = False
        next_tick = time.monotonic()
        while True:
            if signals:
                session.shutdown('signal_' + str(signals[0]))
            try:
                session.tick()
                if session.feedback.get('connected') is True and not link.native_rtl.active:
                    now = time.monotonic()
                    if not link.request_observations(now) and link.feedback(now).get('observation_error'):
                        session.shutdown('FC_stream_request_failed')
                if link.feedback(time.monotonic()).get('observation_error'):
                    session.shutdown('FC_stream_request_failed')
            except Exception as error:
                # Do not turn a runtime failure into an abrupt process exit while
                # arming/landing may still be pending. The next tick drives STOP.
                session.shutdown('runtime_' + type(error).__name__)
            if not radio_failed:
                try:
                    for message in parser.parse_buffer(radio.read(MAX_RADIO_BYTES)) or ():
                        request = prepare.decode(message, remote=True, payload_type=PAYLOAD_TYPE)
                        if request is not None:
                            response = session.handle(request)
                            if response is not None:
                                prepare.send(parser, response, prepare.preflight.LOCAL_ID,
                                             payload_type=PAYLOAD_TYPE)
                    output.flush()
                    telemetry.forward(time.monotonic())
                    output.flush()
                except Exception as error:
                    radio_failed = True
                    output.pending.clear()
                    session.shutdown('radio_' + type(error).__name__)
            now = time.monotonic()
            if session.can_exit:
                if finish_deadline is None:
                    finish_deadline = now + TERMINAL_GRACE_SECONDS
                if now >= finish_deadline:
                    result = session.status()
                    _report(dict(result, event='finished', state=result['phase']))
                    return result
            else:
                finish_deadline = None
            # Avoid catch-up bursts; an overrun remains visible to FC's send-gap
            # guard instead of masking stale control with several instant ticks.
            next_tick = max(next_tick + PERIOD_SECONDS, now)
            time.sleep(max(0., next_tick - time.monotonic()))
    finally:
        for number, previous in handlers.items():
            signal.signal(number, previous)
        if connection is not None:
            connection.close()
        radio.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Measured reference, limits and Pi serial ports JSON')
    parser.add_argument('--serve', action='store_true', help='Run the Pi execution service')
    parser.add_argument('--execute', action='store_true', help='Explicitly allow FC device opening and commands')
    parser.add_argument('--nonce', help='Fresh nonzero 16-character lowercase hexadecimal session nonce')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        if not args.serve:
            if args.execute or args.nonce is not None:
                raise ValueError('serve_and_execute_required_together')
            _report(dict(event='config_checked', state='pass', hardware_tested=False,
                         execution_enabled=False, flight_ready=False,
                         field_profile_revision=config['field_profile_revision']))
            return 0
        if not args.execute:
            raise ValueError('explicit_execute_required')
        result = serve(config, _nonce(args.nonce))
        return 0 if result.get('can_exit') is True else 2
    except (ValueError, OSError, ImportError, TypeError, RecursionError) as error:
        _report(dict(event='error', state='fail', detail=str(error), flight_ready=False))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
