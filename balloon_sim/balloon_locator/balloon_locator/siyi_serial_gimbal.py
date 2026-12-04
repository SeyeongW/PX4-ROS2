"""A8 mini USB/UART SDK control, using the mount tested on this bench.

Rates are SIYI scalar units, NOT degrees/s. Default +/-6 produced approximately
4--5 degrees/s in short bench pulses. A higher cap (up to 23) is explicit and
needs hardware commissioning; this is not a calibrated continuous rate curve.
Absolute digital zoom is confirmed by readback, never by the command ACK alone.
No home, mode, mounting or flight writes are sent.
"""
import math
import struct
import threading
import time

import serial

from . import siyi_protocol as sp


CMD_CONFIG = 0x0A
CMD_MAX_ZOOM = 0x16
REPLY_TIMEOUT = .3
CONFIG_TIMEOUT = 2.
ZOOM_FRESHNESS = 1.5
ZOOM_SETTLE_TIME = .25
ZOOM_READBACK_TOLERANCE = .11  # One decimal SDK readback alternates 2.9/3.0 at requested 3x.
ZOOM_REQUEST_TIMEOUT = 3.
RECONNECT_INTERVAL = 1.


def wrap_degrees(value):
    return (value + 180.) % 360. - 180.


class SiyiSerialGimbalClient:
    """Independent RX/watchdog; snapshot timestamps bound host query time only.

    The tested SDK reports FOLLOW mode, mounting=2, pitch near +/-180 at level.
    Canonical pitch is -wrap(raw_pitch+180), yaw/roll retain their SDK values.
    No quaternion or arbitrary yaw offset is used. Hardware/world calibration
    remains separate. A successful write or SDK ACK does not prove a stop.
    """

    def __init__(self, device, *, baud=115200, max_rate=6., attitude_timeout=.5,
                 command_timeout=.3, _start_thread=True):
        if (not math.isfinite(max_rate) or not 6 <= max_rate <= 23 or max_rate != int(max_rate)
                or not isinstance(baud, int) or baud <= 0
                or not all(math.isfinite(v) and 0 < v <= 1.
                           for v in (attitude_timeout, command_timeout))):
            raise ValueError('serial A8 requires integer SDK rate cap 6..23 and finite timing bounds')
        self.max_rate = int(max_rate)
        self.attitude_timeout, self.command_timeout = attitude_timeout, command_timeout
        self._lock = threading.RLock()
        self._quit = threading.Event()
        self._closed = False
        self._error = None
        self._transport_error = None
        self._connected = False
        self._connection_generation = 0
        self._next_connect = -math.inf
        self._reconnect_required = False
        self._zoom_rejected = False
        self._reset_session()
        self._serial = serial.Serial(port=None, baudrate=baud, timeout=.02,
                                     write_timeout=.2, exclusive=True,
                                     xonxoff=False, rtscts=False, dsrdtr=False)
        self._serial.dtr = self._serial.rts = False
        self._serial.port = device
        self._thread = threading.Thread(target=self._run,
                                        name='gimbal-siyi-uart', daemon=True)
        self._try_connect()
        if _start_thread:
            self._thread.start()

    def _reset_session(self):
        """Discard old wire replies and commands, never a latched protocol fault."""
        self._buffer = bytearray()
        self._tx_seq = 0
        self._rx_sequences = {}
        self._pending = {}
        self._last_query = dict.fromkeys(
            (sp.CMD_ATTITUDE, CMD_CONFIG, sp.CMD_CURRENT_ZOOM, CMD_MAX_ZOOM), -math.inf)
        self._raw_attitude = self._attitude = self._config = None
        self._attitude_at = self._config_at = None
        self._last_command = -math.inf
        self._command_rates = (None, None)
        self._zoom = self._zoom_at = self._zoom_max = self._zoom_max_at = None
        self._zoom_requested = self._zoom_started = self._zoom_match_at = None
        self._zoom_completed_at = None
        self._zoom_pending = self._zoom_stable = False
        if not self._zoom_rejected:
            self._zoom_error = None
        else:
            self._zoom_error = 'absolute zoom rejected before serial reconnection; restart after checking device'
        self._zoom_attempts = 0
        self._zoom_last_send = -math.inf
        self.rate_active = self.stop_pending = self._reconnect_required

    def _disconnect(self, exc):
        if self._connected:
            self._connection_generation += 1
        self._connected = False
        self._transport_error = 'serial transport error: ' + str(exc)
        self._reconnect_required = True
        self._next_connect = time.monotonic() + RECONNECT_INTERVAL
        self._reset_session()
        try:
            self._serial.close()
        except OSError:
            pass

    def _try_connect(self):
        if self._closed or self._quit.is_set() or time.monotonic() < self._next_connect:
            return False
        try:
            self._serial.open()
            self._serial.reset_input_buffer()
        except OSError as exc:
            self._disconnect(exc)
            return False
        self._connected = True
        self._transport_error = None
        self._connection_generation += 1
        self._reset_session()
        if self._reconnect_required:
            self.stop()  # Zero only; no prior rotation or zoom is replayed.
        return self._connected

    def _send(self, command, data=b''):
        if not self._connected or self._closed:
            return False
        self._tx_seq = (self._tx_seq + 1) & 0xffff
        packet = sp.build_frame(command, data, self._tx_seq)
        try:
            if self._serial.write(packet) != len(packet):
                raise OSError('short gimbal serial write')
            if command == sp.CMD_ROTATE:
                self._command_rates = struct.unpack('<bb', data)
            return True
        except OSError as exc:
            self._disconnect(exc)
            return False

    def _reason(self, now, *, check_zoom=True):
        if self._closed:
            return 'closed; physical stop unconfirmed'
        if self._error:
            return self._error
        if not self._connected:
            return self._transport_error or 'waiting for configured SIYI serial device'
        if self._config_at is None or not 0 <= now - self._config_at <= CONFIG_TIMEOUT:
            return 'waiting for fresh SIYI configuration'
        if self._config[4:6] != (1, 2):
            return 'unverified SIYI mode/mount; requires FOLLOW=1 and mounting=2'
        if (self._attitude_at is None or self._attitude is None
                or not 0 <= now - self._attitude_at <= self.attitude_timeout):
            return 'waiting for fresh SIYI attitude'
        yaw, pitch, roll = self._attitude
        if not (-135. <= yaw <= 135. and -25. <= pitch <= 25. and abs(roll) <= 30.):
            return 'attitude outside conservative tested-mount limits'
        if self.stop_pending:
            return 'stop transmission pending; physical stop unconfirmed'
        if check_zoom and self._reconnect_required:
            if self._zoom_error:
                return self._zoom_error
            if not self._zoom_confirmed(now):
                return 'waiting for fresh stable zoom after serial reconnection'
            if self._zoom_max_at is None or not 0 <= now - self._zoom_max_at <= 10.:
                return 'waiting for fresh zoom capability after serial reconnection'
        if check_zoom and self._zoom_requested is not None:
            if self._zoom_error:
                return self._zoom_error
            if not self._zoom_confirmed(now):
                return 'waiting for stable zoom readback'
        return None

    def _zoom_confirmed(self, now):
        return (self._zoom_stable and not self._zoom_error and self._zoom_at is not None
                and 0 <= now - self._zoom_at <= ZOOM_FRESHNESS)

    def snapshot(self):
        """Command fields report the last successful SDK write, not angular velocity."""
        with self._lock:
            now = time.monotonic()
            reason = self._reason(now)
            telemetry_reason = self._reason(now, check_zoom=False)
            yaw, pitch, roll = self._attitude or (math.nan,) * 3
            raw = self._raw_attitude or (math.nan,) * 3
            return dict(ready=reason is None, reason=reason or 'fresh SIYI SDK telemetry',
                        connected=self._connected, connection_generation=self._connection_generation,
                        reconnect_required=self._reconnect_required,
                        telemetry_ready=telemetry_reason is None,
                        telemetry_reason=telemetry_reason or 'fresh SIYI SDK telemetry',
                        yaw=yaw, pitch=pitch, roll=roll, monotonic=self._attitude_at,
                        raw_yaw=raw[0], raw_pitch=raw[1], raw_roll=raw[2],
                        motion_mode=self._config[4] if self._config else None,
                        mounting_dir=self._config[5] if self._config else None,
                        rate_units='siyi_sdk', rate_active=self.rate_active,
                        command_yaw=self._command_rates[0], command_pitch=self._command_rates[1],
                        stop_pending=self.stop_pending,
                        zoom=self._zoom, zoom_monotonic=self._zoom_at,
                        zoom_max=self._zoom_max, zoom_max_monotonic=self._zoom_max_at,
                        zoom_requested=self._zoom_requested,
                        zoom_confirmed=self._zoom_confirmed(now),
                        zoom_pending=self._zoom_pending, zoom_error=self._zoom_error,
                        zoom_completed_monotonic=self._zoom_completed_at,
                        limits=((-135., 135.), (-25., 25.)))

    def set_zoom(self, zoom):
        """Request 1/3/5.5/6x digital zoom; True means sent, not visually confirmed.

        Current camera mode limits come from 0x16 (e.g. 1080p can cap at 5.5x).
        Repeated calls for an active request do not reset its bounded retry timer.
        """
        with self._lock:
            if zoom not in (1., 3., 5.5, 6.):
                return False
            now = time.monotonic()
            if self._reason(now, check_zoom=False) is not None:
                return False
            if zoom != 1. and (self._zoom_max_at is None or
                              not 0 <= now - self._zoom_max_at <= 10. or zoom > self._zoom_max):
                self._zoom_error = 'requested zoom exceeds current camera maximum or maximum is unknown'
                return False
            if self._zoom_requested == zoom and (self._zoom_pending or self._zoom_confirmed(now)):
                return True
            if not self.stop():
                return False
            self._zoom_requested, self._zoom_started = float(zoom), now
            self._zoom_pending, self._zoom_stable = True, False
            self._zoom_rejected = False
            self._zoom_error = self._zoom_match_at = self._zoom_at = None
            self._zoom_completed_at = None
            self._pending.pop(sp.CMD_CURRENT_ZOOM, None)
            self._last_query[sp.CMD_CURRENT_ZOOM] = -math.inf
            self._zoom_attempts, self._zoom_last_send = 1, now
            return self._send(sp.CMD_ABSOLUTE_ZOOM, sp.encode_absolute_zoom(zoom))

    def set_rates(self, yaw, pitch):
        """Preserve zero; use at least raw 6 to avoid the measured dead zone."""
        with self._lock:
            if not all(math.isfinite(v) for v in (yaw, pitch)):
                self.stop()
                return False
            if yaw == 0. and pitch == 0.:
                return self.stop()
            now = time.monotonic()
            if self._reason(now) is not None:
                if self.rate_active or self.stop_pending:
                    self.stop()
                return False
            rates = []
            margin = 8. if self.max_rate > 15 else 6. if self.max_rate > 6 else 3.
            for rate, angle, (low, high) in zip(
                    (yaw, pitch), self._attitude, ((-135., 135.), (-25., 25.))):
                magnitude = max(6, min(self.max_rate, round(abs(rate))))
                rate = 0 if rate == 0 else (magnitude if rate > 0 else -magnitude)
                if (rate < 0 and angle <= low + margin) or (rate > 0 and angle >= high - margin):
                    rate = 0
                rates.append(rate)
            sent = self._send(sp.CMD_ROTATE, sp.encode_rotate(*rates))
            self._last_command = now
            self.rate_active = not sent or any(rates)
            self.stop_pending = not sent
            return sent

    def stop(self):
        with self._lock:
            if self._closed:
                return False
            sent = self._send(sp.CMD_ROTATE, sp.encode_rotate(0, 0))
            self.rate_active = self.stop_pending = not sent
            return sent

    def _accept(self, frame, now):
        if not frame.ctrl & 2 or frame.cmd_id not in (
                CMD_CONFIG, sp.CMD_ATTITUDE, sp.CMD_ROTATE, CMD_MAX_ZOOM,
                sp.CMD_CURRENT_ZOOM, sp.CMD_ABSOLUTE_ZOOM):
            return
        previous = self._rx_sequences.get(frame.cmd_id)
        if previous is not None:
            delta = (frame.seq - previous) & 0xffff
            if delta == 0:
                return
            if delta >= 0x8000:
                self._error = 'SIYI reply sequence reversed; restart after checking device'
                return
        self._rx_sequences[frame.cmd_id] = frame.seq
        if frame.cmd_id == sp.CMD_ROTATE:
            if frame.data == b'\x00':
                self._error = 'SIYI rejected rotation; physical stop unconfirmed'
            return  # ACK is not measured motion and cannot renew the watchdog.
        if frame.cmd_id == sp.CMD_ABSOLUTE_ZOOM:
            if self._zoom_pending and frame.data != b'\x01':
                self._zoom_rejected = True
                self._zoom_error = 'absolute zoom rejected; new explicit zoom request required'
                self._zoom_pending = False
            return  # Success ACK cannot confirm magnification or renew freshness.
        requested_at = self._pending.pop(frame.cmd_id, None)
        if requested_at is None or not 0 <= now - requested_at <= REPLY_TIMEOUT:
            return
        if frame.cmd_id in (sp.CMD_CURRENT_ZOOM, CMD_MAX_ZOOM):
            try:
                zoom = sp.decode_zoom(frame.data)
                if not 1. <= zoom <= 6.:
                    raise sp.ProtocolError('A8 digital zoom outside 1..6')
            except sp.ProtocolError:
                if frame.cmd_id == sp.CMD_CURRENT_ZOOM:
                    self._zoom_at, self._zoom_stable = None, False
                else:
                    self._zoom_max_at = None
                return
            if frame.cmd_id == CMD_MAX_ZOOM:
                self._zoom_max, self._zoom_max_at = zoom, requested_at
                return
            matches = (self._zoom_requested is None
                       or abs(zoom - self._zoom_requested) <= ZOOM_READBACK_TOLERANCE)
            unchanged = (self._zoom is not None
                         and abs(zoom - self._zoom) <= ZOOM_READBACK_TOLERANCE)
            if not matches or (self._zoom_requested is None and not unchanged):
                self._zoom_match_at, self._zoom_stable = None, False
                self._zoom_completed_at = None
            self._zoom, self._zoom_at = zoom, requested_at
            if matches and not self._zoom_error:
                if self._zoom_match_at is None:
                    self._zoom_match_at = requested_at
                elif requested_at - self._zoom_match_at >= ZOOM_SETTLE_TIME:
                    if not self._zoom_stable:
                        self._zoom_completed_at = now
                    self._zoom_stable, self._zoom_pending = True, False
            elif not matches and not self._zoom_pending and not self._zoom_error:
                self._zoom_error = 'zoom changed outside requested setting'
            return
        if frame.cmd_id == CMD_CONFIG:
            self._config_at = None
            if len(frame.data) != 7:
                return
            config = tuple(frame.data)
            if self._config is None or self._config[4:6] != config[4:6]:
                self._attitude_at = None
            self._config, self._config_at = config, requested_at
        else:
            self._attitude_at = None
            try:
                raw = sp.decode_attitude(frame.data)
            except sp.ProtocolError:
                return
            self._raw_attitude = raw
            if self._config is None or self._config[4:6] != (1, 2):
                return
            self._attitude = (raw[0], -wrap_degrees(raw[1] + 180.), raw[2])
            self._attitude_at = requested_at

    def _parse(self, data, now):
        self._buffer.extend(data)
        if len(self._buffer) > 8192:
            self._buffer = self._buffer[-4096:]
        for _ in range(64):
            start = self._buffer.find(sp.STX)
            if start < 0:
                self._buffer = self._buffer[-1:] if self._buffer.endswith(b'\x55') else bytearray()
                return
            del self._buffer[:start]
            if len(self._buffer) < sp.HEADER_LEN:
                return
            length = self._buffer[3] | self._buffer[4] << 8
            if length > 64:
                del self._buffer[0]
                continue
            total = sp.HEADER_LEN + length + 2
            if len(self._buffer) < total:
                return
            try:
                frame = sp.parse_frame(bytes(self._buffer[:total]))
            except sp.ProtocolError:
                del self._buffer[0]
                continue
            del self._buffer[:total]
            self._accept(frame, now)

    def _step(self):
        with self._lock:
            if self._closed:
                return
            if not self._connected and not self._try_connect():
                return
            try:
                self._receive_step()
            except OSError as exc:
                self._disconnect(exc)

    def _receive_step(self):
        data = self._serial.read(min(4096, max(1, self._serial.in_waiting)))
        now = time.monotonic()
        self._parse(data, now)
        if self.rate_active or self.stop_pending:
            if self._reason(now) is not None or now - self._last_command > self.command_timeout:
                self.stop()
        if not self._connected or self._error or self._serial.in_waiting:
            return
        if self._zoom_pending:
            if self._reason(now, check_zoom=False) is not None:
                self._zoom_error = 'gimbal telemetry lost during zoom; new explicit request required'
                self._zoom_pending = False
            elif now - self._zoom_started > ZOOM_REQUEST_TIMEOUT:
                self._zoom_error = 'zoom readback timed out; new explicit zoom request required'
                self._zoom_pending = False
            elif self._zoom_attempts < 3 and now - self._zoom_last_send >= .5:
                self._zoom_attempts += 1
                self._zoom_last_send = now
                self._send(sp.CMD_ABSOLUTE_ZOOM, sp.encode_absolute_zoom(self._zoom_requested))
        if not self._connected:
            return
        for command, interval in ((CMD_CONFIG, 1.), (sp.CMD_ATTITUDE, .1),
                                  (CMD_MAX_ZOOM, 5.),
                                  (sp.CMD_CURRENT_ZOOM, .25 if self._zoom_pending else .5)):
            pending = self._pending.get(command)
            if pending is not None and now - pending <= REPLY_TIMEOUT:
                continue
            if pending is not None or now - self._last_query[command] >= interval:
                self._pending.pop(command, None)
                self._last_query[command] = now
                if self._send(command):
                    self._pending[command] = now
                else:
                    return

    def _run(self):
        try:
            while not self._quit.is_set():
                self._step()
                self._quit.wait(.005)
        except Exception as exc:
            with self._lock:
                self._error = 'serial receive error: ' + str(exc)
                if self.rate_active or self.stop_pending:
                    self.stop()

    def close(self):
        self._quit.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout=.6)
        with self._lock:
            if self._closed:
                return
            try:
                self.stop()
                self.stop()  # Repeat zero once; neither send proves physical stop.
            finally:
                self._closed = True
                self._connected = False
                self._serial.close()
