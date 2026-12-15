"""Optional Ethernet or dedicated SIYI SDK serial control for the USB video app.

The existing tracker and SIYI protocol driver own steering and packet parsing.
This session only isolates their ROS inputs and requires fresh attitude before
forwarding a rate. Both transports use SDK units, not degrees per second.
Serial uses a minimum nonzero SDK step 6 and a selected cap up to 23.
Yaw/pitch signs and the mounting reference need real-hardware verification.
"""
import ipaddress
import json
import math
import subprocess
import time
from types import SimpleNamespace
from uuid import uuid4

from geometry_msgs.msg import Vector3, Vector3Stamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import Float32

from .gimbal_tracker_node import GimbalTrackerNode
from .siyi_gimbal_node import SiyiGimbalNode
from .siyi_serial_gimbal import SiyiSerialGimbalClient
from . import siyi_protocol as sp


def direct_route(ip):
    """Return a direct interface, rejecting local IPs and routed/default paths."""
    address = ipaddress.IPv4Address(ip)
    if address.is_loopback or address.is_unspecified or address.is_multicast:
        raise ValueError('gimbal IP must be a remote unicast IPv4 address')
    try:
        result = subprocess.run(
            ['ip', '-j', 'route', 'get', str(address)], check=True,
            capture_output=True, text=True, timeout=.2)
        routes = json.loads(result.stdout)
        route = (routes[0] if isinstance(routes, list) and len(routes) == 1
                 and isinstance(routes[0], dict) else {})
        if (route.get('dev') and route['dev'] != 'lo'
                and not route.get('gateway') and not route.get('via')
                and route.get('type', 'unicast') == 'unicast'):
            return route['dev']
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError):
        pass
    return None


class GimbalControl:
    """Call submit() for each processed frame, update() at >=20 Hz, then close().

    With neither ``ip`` nor ``serial_device``, control is entirely inert.
    An IP with no direct route remains waiting without opening a UDP socket;
    restart after connecting Ethernet.
    While open, route loss suppresses all UDP sends, and telemetry loss sends
    zero when transport is available. Neither send success nor status asserts
    physical motion/stop. Serial telemetry and command timeout use the client's
    background receiver; this adapter's methods run on the caller's one thread.
    """

    def __init__(self, owner_node, *, ip=None, width=1920, height=1080,
                 max_rate=None, yaw_sign=1., pitch_sign=-1., attitude_timeout=.5,
                 serial_device=None, baud=115200, patrol=False):
        self.status = 'disabled'
        self.reason = 'video only; gimbal control not enabled'
        self.driver = self.tracker = self.executor = None
        self._closed = False
        self._route_ok = False
        self._ip = ip
        self._serial = serial_device is not None
        if max_rate is None:
            max_rate = 23. if self._serial else 15.
        self._last_serial_attitude = None
        self._connection_generation = None
        self._resume_required = False
        self.phase = 'idle'
        self.patrol_enabled = bool(patrol)
        self.lock_requested = False
        self._lock_confirmed = False
        self._lock_recovery = False
        self._pending_lock_cancelled = False
        self.zoom_generation = 0
        self._workflow_enabled = True
        self._video_at = self._observation_at = self._last_seen = None
        self._last_submitted_at = None
        self._centered_count = 0
        self._confirmation_memory = None
        self._pitch_moving = False
        self._pitch_error = 0.
        self._pulse_until = [-math.inf, -math.inf]
        self._resume_at = [-math.inf, -math.inf]
        self._lock_correction = [dict(moving=False, direction=0, count=0, since=None, error=0.)
                                 for _ in range(2)]
        self._serial_yaw = self._serial_pitch = 0.
        self._patrol_direction = 1.
        self._patrol_row = 0
        self._patrol_step = 'align'
        self._patrol_arrivals = 0
        self._patrol_attitude_at = None
        self._last_patrol_command = -math.inf
        self._lock_lost = False
        self._zoom_target = 1.
        self._zoom_sent = False
        self._zoom_seen = None
        self._zoom_completed_at = -math.inf
        self._zoom_failed = None
        self._after_zoom_at = None
        self._max_rate = float(max_rate)
        if patrol and not self._serial:
            raise ValueError('USB patrol requires the dedicated serial gimbal')
        if ip is not None and self._serial:
            raise ValueError('choose either Ethernet or serial gimbal control')
        if ip is None and not self._serial:
            return
        if (not all(math.isfinite(v) for v in
                    (width, height, max_rate, yaw_sign, pitch_sign, attitude_timeout))
                or width <= 0 or height <= 0 or not 0 < max_rate <= 100
                or yaw_sign not in (-1., 1.) or pitch_sign not in (-1., 1.)
                or attitude_timeout <= 0):
            raise ValueError('invalid USB gimbal control configuration')
        if self._serial and (not serial_device or not 6. <= max_rate <= 23.
                             or not float(max_rate).is_integer()):
            raise ValueError('serial gimbal requires a device and SDK limit 6..23')
        self.status = 'waiting'
        self.reason = 'no direct camera route; connect Ethernet and restart'
        if not self._serial and not direct_route(ip):
            return
        self._route_ok = not self._serial
        private = '/usb_gimbal_' + uuid4().hex
        topics = ('/gimbal/cmd_rate', '/gimbal/cmd_zoom', '/gimbal/center',
                  '/gimbal/attitude', '/gimbal/zoom', '/balloon/detections',
                  '/balloon/tracking_locked')
        args = ['--ros-args']
        for topic in topics:
            args.extend(['-r', topic + ':=' + private + topic])
        kwargs = dict(context=owner_node.context, use_global_arguments=False,
                      start_parameter_services=False, cli_args=args)
        parameters = dict(image_width=float(width), image_height=float(height),
                          max_rate=float(max_rate), yaw_sign=float(yaw_sign),
                          pitch_sign=float(pitch_sign), enable_search=False, require_attitude=True,
                          attitude_timeout_sec=float(attitude_timeout))
        if self._serial:
            # SDK scalar commands, not a calibrated degrees/second curve.
            parameters.update(kp_yaw=3.*max_rate, kp_pitch=3.*max_rate)
        try:
            self.tracker = GimbalTrackerNode(
                parameter_overrides=[Parameter(k, value=v) for k, v in parameters.items()],
                **kwargs)
            if self._serial:
                self.driver = SiyiSerialGimbalClient(
                    serial_device, baud=baud, max_rate=max_rate,
                    attitude_timeout=attitude_timeout)
            else:
                self.driver = SiyiGimbalNode(
                    parameter_overrides=[Parameter('ip', value=ip),
                                         Parameter('enable_control', value=True)], **kwargs)
            # The gate is the only command path, even in a shared ROS domain.
            nodes = (self.tracker,) if self._serial else (self.tracker, self.driver)
            for node in nodes:
                for sub in list(node.subscriptions):
                    node.destroy_subscription(sub)
                for service in list(node.services):
                    node.destroy_service(service)
            self.tracker.pub = SimpleNamespace(publish=self._on_rate)
            if not self._serial:
                self.driver.pub_att = SimpleNamespace(publish=self.tracker._on_att)
                self.driver.pub_zoom = SimpleNamespace(publish=self.tracker._on_zoom)
                self._send_udp = self.driver._send
                self.driver._send = self._send_if_routed
            self.executor = SingleThreadedExecutor(context=owner_node.context)
            for node in ((self.tracker,) if self._serial else (self.driver, self.tracker)):
                self.executor.add_node(node)
            self.reason = 'waiting for valid gimbal attitude'
            if self._serial:
                state = self.driver.snapshot()
                self._connection_generation = state.get('connection_generation', 0)
                if not state.get('connected', True) or state.get('reconnect_required', False):
                    self._invalidate_serial_session(state)
        except Exception:
            self.close()
            raise

    def _send_if_routed(self, command, data=b''):
        return self._route_ok and self._send_udp(command, data)

    def _attitude_fresh(self):
        t = self.tracker
        timeout = t.get_parameter('attitude_timeout_sec').value
        now = t._now()
        transport_ready = (self.driver.snapshot()['ready'] if self._serial
                           else self._route_ok)
        return (transport_ready and t.current_att is not None
                and t.last_att_stamp is not None
                and 0 <= now - t.last_att_stamp <= timeout
                and 0 <= time.monotonic() - t.last_att_time <= timeout)

    def _stop(self):
        if self._serial:
            self._serial_yaw = self._serial_pitch = 0.
            self._pulse_until[:] = self._resume_at[:] = [-math.inf, -math.inf]
            state = self.driver.snapshot()
            if state['rate_active'] and not state['stop_pending']:
                self.driver.stop()
        elif self.driver.rate_active and not self.driver.stop_pending:
            self.driver._on_rate(Vector3())

    def _set_serial_rates(self, yaw, pitch):
        if self.driver.set_rates(yaw, pitch):
            self._serial_yaw, self._serial_pitch = yaw, pitch
        else:
            self._serial_yaw = self._serial_pitch = 0.

    def _expire_pulses(self, *, emit=True):
        now = time.monotonic()
        rates = [self._serial_yaw, self._serial_pitch]
        changed = False
        for axis in (0, 1):
            if math.isfinite(self._pulse_until[axis]) and now >= self._pulse_until[axis]:
                self._pulse_until[axis] = -math.inf
                # Late caller updates must stop before starting another pulse.
                dwell = .30 if self._zoom_seen == 5.5 else .20
                self._resume_at[axis] = max(self._resume_at[axis], now+dwell)
                changed |= bool(rates[axis])
                rates[axis] = 0.
        if self._zoom_seen == 5.5:
            rates = [rate if self._lock_correction[axis]['moving'] else 0.
                     for axis, rate in enumerate(rates)]
        if changed and emit:
            self._set_serial_rates(*rates)

    def _pulse_rate(self, axis, command, dwell):
        if not command:
            self._pulse_until[axis] = self._resume_at[axis] = -math.inf
            return 0.
        now = time.monotonic()
        previous = (self._serial_yaw, self._serial_pitch)[axis]
        if now < self._pulse_until[axis]:
            if previous*command >= 0.:
                return math.copysign(6., command)
            self._pulse_until[axis] = -math.inf
            self._resume_at[axis] = now+dwell
        if now < self._resume_at[axis]:
            return 0.
        self._pulse_until[axis], self._resume_at[axis] = now+.05, now+.05+dwell
        return math.copysign(6., command)

    def _pitch_rate(self, command):
        """SDK minimum step 6 needs a hold band and short near-center pulses."""
        if not self._pitch_moving or not command:
            return self._pulse_rate(1, 0., .20)
        if self._zoom_seen != 3. or self._pitch_error > .12:
            self._pulse_until[1] = self._resume_at[1] = -math.inf
            return command
        return self._pulse_rate(1, command, .20)

    def _observe_lock_error(self, axis, error):
        correction = self._lock_correction[axis]
        correction['error'] = abs(error)
        direction = 1 if error > 0. else -1
        if abs(error) <= .04 or direction != correction['direction']:
            correction.update(moving=False, direction=direction, count=0, since=None)
        if abs(error) > .06:
            if correction['since'] is None:
                correction['since'] = self._video_at
            correction['count'] += 1
            correction['moving'] = (correction['count'] >= 3
                                    and self._video_at-correction['since'] >= .15)
        elif not correction['moving']:
            correction.update(count=0, since=None)

    def _locked_rate(self, axis, command):
        correction = self._lock_correction[axis]
        if not correction['moving'] or not command:
            if (self._serial_yaw, self._serial_pitch)[axis]:
                self._resume_at[axis] = max(self._resume_at[axis], time.monotonic()+.30)
            self._pulse_until[axis] = -math.inf
            return 0.
        if time.monotonic() < self._resume_at[axis] and not math.isfinite(self._pulse_until[axis]):
            return 0.
        if correction['error'] > .12:
            self._pulse_until[axis] = self._resume_at[axis] = -math.inf
            return command  # Large displacements still catch up, capped at SDK 6.
        return self._pulse_rate(axis, command, .30)

    def _align_patrol(self):
        self._patrol_step = 'align'
        self._patrol_arrivals = 0
        self._patrol_attitude_at = None

    def _patrol_rates(self, state):
        """Two bounded rows; SDK positive pitch raises this verified mount."""
        target = (-10., 15.)[self._patrol_row]
        error = target-state['pitch']
        if self._patrol_step == 'align':
            stamp = state['monotonic']
            if self._patrol_attitude_at is None or stamp > self._patrol_attitude_at:
                self._patrol_attitude_at = stamp
                self._patrol_arrivals = self._patrol_arrivals+1 if abs(error) <= 1.5 else 0
            if self._patrol_arrivals >= 2:
                self._patrol_step = 'sweep'
            if abs(error) <= 1.5:
                return 0., 0.
            return 0., math.copysign(6. if abs(error) <= 6. else self._max_rate, error)
        if self._patrol_direction*state['yaw'] >= 120.:
            self._patrol_row = 1-self._patrol_row
            self._patrol_direction *= -1.
            self._align_patrol()
            return 0., 0.
        if abs(error) > 3.:
            self._align_patrol()
            return 0., 0.
        distance = 120.-self._patrol_direction*state['yaw']
        return self._patrol_direction*(6. if distance <= 10. else self._max_rate), 0.

    def _on_rate(self, command):
        if self._serial:
            self._update_workflow()
            if self.phase == 'patrolling':
                self._set_serial_rates(*self._patrol_rates(self.driver.snapshot()))
                self._last_patrol_command = time.monotonic()
                return
            if self.phase not in ('centering', 'tracking', 'locked'):
                self._stop()
                return
        if not self._attitude_fresh():
            self._stop()
            return
        if self._serial:
            self._expire_pulses(emit=False)  # Publish the newly computed pair only.
            limit = 6. if self._zoom_seen == 5.5 else self._max_rate
            rates = [max(-limit, min(limit, value)) for value in (command.x, command.y)]
            if self._zoom_seen == 5.5:
                rates = [self._locked_rate(axis, rate) for axis, rate in enumerate(rates)]
            else:
                rates[1] = self._pitch_rate(rates[1])
            self._set_serial_rates(*rates)
        else:
            self.driver._on_rate(command)

    def _sync_serial_attitude(self):
        """Preserve original host receipt age; repeated snapshots are not RX."""
        state = self.driver.snapshot()
        self._sync_serial_session(state)
        stamp = state['monotonic']
        age = time.monotonic() - stamp if stamp is not None else math.inf
        timeout = self.tracker.get_parameter('attitude_timeout_sec').value
        if not state['ready'] or not 0 <= age <= timeout:
            self.tracker.current_att = None
            self.tracker.locked = False
            self.tracker.det_streak = 0
            for correction in self._lock_correction:
                correction.update(moving=False, count=0, since=None)
            return
        if self._last_serial_attitude is not None and stamp <= self._last_serial_attitude:
            return
        self._last_serial_attitude = stamp
        msg = Vector3Stamped()
        ros_ns = self.tracker.get_clock().now().nanoseconds - int(age * 1e9)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(ros_ns, 10**9)
        msg.vector.x, msg.vector.y, msg.vector.z = (
            float(state['yaw']), float(state['pitch']), float(state['roll']))
        previous = self.tracker.last_att_stamp
        self.tracker._on_att(msg)
        if self.tracker.current_att is not None and self.tracker.last_att_stamp != previous:
            self.tracker.last_att_time = stamp

    def _sync_serial_session(self, state):
        generation = state.get('connection_generation', 0)
        if generation != self._connection_generation:
            self._connection_generation = generation
            self._invalidate_serial_session(state)

    def _invalidate_serial_session(self, state):
        """A new UART session cannot inherit any previous observation or action."""
        self._resume_required = True
        self._workflow_enabled = self.patrol_enabled = self.lock_requested = False
        self._lock_confirmed = self._lock_recovery = self._lock_lost = False
        self._pending_lock_cancelled = False
        self._video_at = self._last_seen = self._last_submitted_at = None
        self._last_serial_attitude = None
        self._zoom_target, self._zoom_seen, self._zoom_sent = 1., None, False
        self._zoom_failed = self._after_zoom_at = None
        self._zoom_completed_at = time.monotonic()
        self._clear_confirmation()
        self.tracker.current_att = self.tracker.last_att_stamp = None
        self._align_patrol()
        self._stop()
        self.zoom_generation += 1  # Also invalidates pixels, coordinates and prepared missions.
        self.phase, self.status, self.reason = 'waiting', 'waiting', state['reason']

    def _clear_confirmation(self):
        self._centered_count = 0
        self._confirmation_memory = None
        self._pitch_moving = False
        self._pitch_error = 0.
        for correction in self._lock_correction:
            correction.update(moving=False, direction=0, count=0, since=None, error=0.)
        self._observation_at = None
        if self.tracker is not None:
            self.tracker.last_det = None
            self.tracker.last_frame_time = None
            self.tracker.locked = self.tracker.active = False
            self.tracker.det_streak = 0

    def set_video_receipt(self, received_monotonic):
        """Actual image receipt only; synthetic empty ROS messages are not video."""
        self._video_at = received_monotonic
        if received_monotonic is None:
            self._clear_confirmation()
            if self._lock_confirmed:
                self._lock_lost = True
            else:
                self._cancel_pending_lock()
            if self.driver is not None and self._serial:
                self._stop()

    def _video_fresh(self):
        return (self._video_at is not None and math.isfinite(self._video_at)
                and 0 <= time.monotonic()-self._video_at <= .5)

    def _observation_fresh(self):
        return (self._observation_at is not None and self._video_fresh()
                and 0 <= time.monotonic()-self._observation_at <= .5
                and self._observation_at > self._zoom_completed_at
                and self.tracker.last_det is not None)

    def _can_lock(self, state):
        return (self._workflow_enabled and not self.lock_requested
                and not self._lock_lost and state['ready']
                and (self._observation_fresh() and self.tracker.locked
                     or self._confirmation_remembered()
                     and self._confirmation_memory['confirmed'])
                and self._zoom_seen == 3. and self._zoom_matches(state, 3.))

    def _confirmation_remembered(self):
        memory = self._confirmation_memory
        return (memory is not None and self._zoom_seen == self._zoom_target == 3.
                and not self._zoom_sent and self._video_fresh()
                and 0 <= time.monotonic()-memory['stamp'] <= .8
                and 0 <= self._video_at-memory['stamp'] <= .8)

    @staticmethod
    def _zoom_matches(state, target):
        value = state.get('zoom')
        return (state.get('zoom_confirmed', False) and value is not None
                and math.isfinite(value) and abs(value-target) <= .11)

    def details(self):
        state = self.driver.snapshot() if self._serial and self.driver is not None else {}
        if state:
            self._sync_serial_session(state)
        yaw, pitch = (value if value is not None and math.isfinite(value) else None
                      for value in (state.get('yaw'), state.get('pitch')))
        return dict(phase=self.phase, patrol_enabled=self.patrol_enabled,
                    patrol_step=self._patrol_step, patrol_row=self._patrol_row,
                    patrol_target_pitch=(-10., 15.)[self._patrol_row],
                    yaw_deg=yaw, pitch_deg=pitch,
                    command_yaw=state.get('command_yaw'), command_pitch=state.get('command_pitch'),
                    rate_units='siyi_sdk',
                    lock_requested=self.lock_requested,
                    can_lock=bool(state and self._can_lock(state)),
                    zoom=state.get('zoom'), zoom_requested=state.get('zoom_requested'),
                    zoom_confirmed=state.get('zoom_confirmed', False),
                    connected=state.get('connected'),
                    connection_generation=state.get('connection_generation'),
                    resume_required=self._resume_required,
                    zoom_completed_monotonic=(self._zoom_completed_at
                                              if math.isfinite(self._zoom_completed_at) else None),
                    zoom_generation=self.zoom_generation, reason=self.reason)

    def _select_zoom(self, target):
        if target != self._zoom_target or self._zoom_failed:
            self._confirmation_memory = None
            self._zoom_target = target
            self._zoom_sent = False
            self._zoom_failed = None

    def _cancel_pending_lock(self, *, observation_loss=False):
        if self.lock_requested and not self._lock_confirmed:
            if observation_loss and self._zoom_seen == 5.5:
                last_seen = max(t for t in (self._last_seen, self._after_zoom_at, -math.inf)
                                if t is not None)
                if time.monotonic()-last_seen < 2.:
                    return  # Let the newly magnified view reacquire before zooming back.
            self.lock_requested = False
            self._pending_lock_cancelled = True
            self._select_zoom(3.)
            self._stop()

    def request(self, action):
        """Local observation controls only. No flight or metric-coordinate lock."""
        if not self._serial or self.driver is None or self._closed:
            return False
        state = self.driver.snapshot()
        self._sync_serial_session(state)
        if self._resume_required and action != 'stop':
            if action != 'patrol' or not state['ready']:
                return False
            self._resume_required = False
        if action == 'lock':
            if not self._can_lock(self.driver.snapshot()):
                return False
            self.lock_requested = True
            self._lock_recovery = False
            self._lock_confirmed = self._pending_lock_cancelled = False
        elif action == 'stop':
            self._workflow_enabled = self.patrol_enabled = self.lock_requested = False
            self._lock_recovery = False
            self._lock_confirmed = self._pending_lock_cancelled = False
            self._clear_confirmation()
            self._stop()
            self.phase, self.status, self.reason = 'idle', 'ready', 'observation control stopped'
        elif action in ('patrol', 'unlock'):
            have_target = self._observation_fresh()
            self._confirmation_memory = None
            self._workflow_enabled = True
            self.lock_requested = self._lock_lost = False
            self._lock_recovery = False
            self._lock_confirmed = self._pending_lock_cancelled = False
            if action == 'patrol':
                self.patrol_enabled = True
                self._patrol_row, self._patrol_direction = 0, 1.
                self._align_patrol()
                self._last_seen = None
                self._clear_confirmation()
            self._select_zoom(3. if action == 'unlock' and have_target else 1.)
            self.reason = f'{action} requested; waiting for control update'
        else:
            return False
        return True

    def _ensure_zoom(self, state):
        target = self._zoom_target
        if (self._zoom_matches(state, target)
                and self._zoom_seen == target and not self._zoom_sent):
            return True
        if self._zoom_failed:
            self.phase, self.reason = 'blocked', self._zoom_failed
            return False
        if self._zoom_sent:
            if state.get('zoom_error'):
                self._zoom_failed = state['zoom_error']
                self.phase, self.reason = 'blocked', self._zoom_failed
            else:
                self.phase, self.reason = 'zooming', 'waiting for stable zoom readback'
            return False
        if not state.get('telemetry_ready', state['ready']):
            self.phase, self.reason = 'waiting', state.get('telemetry_reason', state['reason'])
            return False
        maximum = state.get('zoom_max')
        if target != 1. and maximum is None:
            self.phase, self.reason = 'waiting', 'waiting for camera zoom capability'
            return False
        if target != 1. and maximum < target:
            self._zoom_failed = f'camera reports maximum {maximum:g}x; requested {target:g}x unavailable'
            self.phase, self.reason = 'blocked', self._zoom_failed
            return False
        self._stop()
        self.zoom_generation += 1
        self._clear_confirmation()
        self._zoom_sent = True
        if not self.driver.set_zoom(target):
            self._zoom_failed = self.driver.snapshot().get('zoom_error') or 'zoom request not accepted'
            self.phase, self.reason = 'blocked', self._zoom_failed
        else:
            self.phase, self.reason = 'zooming', 'waiting for stable zoom readback'
        return False

    def _update_workflow(self):
        state = self.driver.snapshot()
        self._sync_serial_session(state)
        now = time.monotonic()
        if self._confirmation_memory is not None and (
                not self._confirmation_remembered() or not state['ready']):
            self._clear_confirmation()
            self._cancel_pending_lock()
        was_patrolling = self.phase == 'patrolling'
        if not self._workflow_enabled:
            self.phase, self.status = ('idle', 'ready') if state['ready'] else ('waiting', 'waiting')
            self.reason = ('serial reconnected; explicitly start patrol to resume'
                           if self._resume_required and state['ready'] else
                           'observation control stopped' if state['ready'] else state['reason'])
            return
        if (self._zoom_matches(state, self._zoom_target)
                and (self._zoom_seen != self._zoom_target or self._zoom_sent)):
            self._zoom_seen = self._zoom_target
            self._zoom_sent = False
            self._zoom_completed_at = now
            self._after_zoom_at = now
            self.zoom_generation += 1
            self._clear_confirmation()
            self.tracker._on_zoom(Float32(data=float(state['zoom'])))
        lost_at = max(t for t in (self._last_seen, self._after_zoom_at, -math.inf) if t is not None)
        # Zoom confirmation intentionally clears old detections. Give the new
        # view its normal freshness window before declaring observation loss.
        if (not self._zoom_sent and not self._observation_fresh()
                and not self._confirmation_remembered() and now-lost_at > .5):
            self._cancel_pending_lock(observation_loss=True)
        if not self._video_fresh():
            self._clear_confirmation()
            if self._lock_confirmed:
                self._lock_lost = True
            else:
                self._cancel_pending_lock()
            self.phase, self.reason = 'waiting', 'waiting for a fresh camera frame'
        elif self._video_at <= self._zoom_completed_at:
            self._clear_confirmation()
            self.phase, self.reason = 'waiting', 'waiting for an image after zoom confirmation'
        elif self._lock_lost:
            self.phase, self.reason = 'lock_lost', 'locked observation lost; unlock or patrol to select again'
        elif not self._ensure_zoom(state):
            pass
        elif not self._attitude_fresh():
            self.phase, self.reason = 'waiting', state['reason']
        elif (self._observation_fresh()
              and not (self._lock_confirmed and self._zoom_seen == 5.5
                       and (not self.tracker.locked or now-lost_at >= 2.))):
            if self._zoom_seen == 1. and self.tracker.locked and self._centered_count >= 3:
                self._select_zoom(3.)
                self._ensure_zoom(state)
            elif (self._zoom_seen == 3. and self.lock_requested
                  and self.tracker.locked and self._centered_count >= 3):
                self._select_zoom(5.5)
                self._ensure_zoom(state)
            else:
                self.phase = ('locked' if self._zoom_seen == 5.5 and self.lock_requested
                              and self.tracker.locked else
                              'tracking' if self._zoom_seen == 3. and self.tracker.locked else 'centering')
                if self.phase == 'locked':
                    self._lock_confirmed = True
                if self.tracker.locked:
                    self._pending_lock_cancelled = False
                    self._lock_recovery = False
                self.reason = 'fresh observed target; physical centering not automatically certified'
        else:
            if self._lock_recovery:
                self.phase, self.reason = 'reacquiring', 'locked target lost; searching the wider 3x view'
            elif now-lost_at < 2. and self._last_seen is not None:
                self.phase, self.reason = 'reacquiring', 'target lost; stopped for local reacquisition'
            elif self._lock_confirmed:
                self.lock_requested = self._lock_confirmed = False
                self._lock_recovery = True
                self._select_zoom(3.)
                self._ensure_zoom(state)  # Invalidates old pixels/coordinates through zoom_generation.
            elif self._zoom_seen != 1.:
                self._select_zoom(1.)
                self._ensure_zoom(state)
            elif self.patrol_enabled:
                if (self.tracker.last_frame_time is None
                        or not 0 <= now-self.tracker.last_frame_time <= .5):
                    self.phase, self.reason = 'waiting', 'waiting for a fresh processed image'
                else:
                    self.phase = 'patrolling'
                    self.reason = f"two-row patrol: {self._patrol_step}, pitch {(-10., 15.)[self._patrol_row]:g} deg"
            else:
                self.phase, self.reason = 'idle', 'waiting for a fresh target'
        self.status = self.phase
        if self._pending_lock_cancelled:
            self.reason = 'pending lock cancelled; ' + self.reason
        if was_patrolling and self.phase != 'patrolling':
            self._align_patrol()  # Preserve row/direction, re-align after any interruption.
        if (self.phase not in ('patrolling', 'centering', 'tracking', 'locked')
                or self.phase == 'centering' and not self.tracker.locked):
            self._stop()

    def submit(self, detections, *, continuity_ok=False):
        """Empty frames stop motion; trusted identity may retain 3x intent for .8s."""
        if self.tracker is not None and not self._closed:
            if self._serial:
                self._sync_serial_session(self.driver.snapshot())
            if self._serial and (not self._workflow_enabled or not self._video_fresh()
                                 or self._video_at <= self._zoom_completed_at
                                 or self._zoom_sent or self._lock_lost):
                self._clear_confirmation()
                self._stop()
                return
            if self._serial:
                if self._last_submitted_at is not None and self._video_at <= self._last_submitted_at:
                    return
                self._last_submitted_at = self._video_at
            memory = self._confirmation_memory if self._serial else None
            if memory is not None and (continuity_ok is not True
                                       or not self._confirmation_remembered()):
                self._clear_confirmation()
                self._cancel_pending_lock()
                memory = None
            previous = self.tracker.last_stamp
            self.tracker._on_det(detections)
            if self._serial and self.tracker.last_stamp != previous:
                if self.tracker.last_det is not None:
                    if memory is not None:
                        # Only this new accepted observation resumes confirmation;
                        # the retained identity never supplies pixels or motion.
                        samples = [stamp for stamp in memory['samples']
                                   if 0 <= self._video_at-stamp <= .8]
                        confirm = self.tracker.get_parameter('lock_confirm_frames').value
                        self.tracker.det_streak = max(self.tracker.det_streak, len(samples)+1)
                        self.tracker.locked = memory['confirmed'] or self.tracker.det_streak >= confirm
                        self._centered_count = memory['centered_count']
                        self._pitch_moving = memory['pitch_moving']
                    self._observation_at = self._video_at
                    # Reconfirmation must finish inside the original loss window;
                    # isolated frames cannot renew an already confirmed 5.5x lock.
                    if (not self._lock_confirmed or self._zoom_seen != 5.5
                            or self.tracker.locked and self._last_seen is not None
                            and 0 <= time.monotonic()-self._last_seen < 2.):
                        self._last_seen = self._video_at
                    x, y = self.tracker.last_det
                    p = self.tracker.get_parameter
                    for axis, (value, size) in enumerate(((x, p('image_width').value),
                                                          (y, p('image_height').value))):
                        self._observe_lock_error(axis, (value-size/2)/size)
                    self._pitch_error = abs(y-p('image_height').value/2)/p('image_height').value
                    # Fractions of FULL height: 29 px stop / 43 px restart at 720p.
                    if self._pitch_error <= .04:
                        self._pitch_moving = False
                    elif self._pitch_error > .06:
                        self._pitch_moving = True
                    centered = (abs(x-p('image_width').value/2) < .03*p('image_width').value/2
                                and not self._pitch_moving and self._pitch_error <= .06)
                    self._centered_count = self._centered_count+1 if centered else 0
                    if continuity_ok is True and self._zoom_seen == 3.:
                        samples = ([] if memory is None else
                                   [stamp for stamp in memory['samples'] if 0 <= self._video_at-stamp <= .8])
                        self._confirmation_memory = dict(stamp=self._video_at,
                            samples=samples+[self._video_at], confirmed=self.tracker.locked,
                            centered_count=self._centered_count,
                            pitch_moving=self._pitch_moving)
                else:
                    self._observation_at = None
                    self._centered_count = 0
                    self._pitch_moving = False
                    for correction in self._lock_correction:
                        correction.update(moving=False, direction=0, count=0, since=None, error=0.)
                    if detections.detections or not self._confirmation_remembered():
                        self._confirmation_memory = None
                        self._cancel_pending_lock(observation_loss=True)
                self._update_workflow()
            if not detections.detections:
                if not self._serial or self.phase != 'patrolling':
                    self._stop()
                if not self._serial and self._attitude_fresh():
                    self.status = 'ready'

    def update(self):
        if self.executor is None or self._closed:
            return
        if self._serial:
            self._sync_serial_attitude()
            self._update_workflow()
            self._expire_pulses()
            for _ in range(4):
                self.executor.spin_once(timeout_sec=0.)
            # An inactive non-search tracker intentionally publishes no rate on
            # empty images. Patrol is the sole extra producer, at at most 20 Hz.
            if self.phase == 'patrolling' and time.monotonic()-self._last_patrol_command >= .05:
                self._on_rate(Vector3())
            return
        else:
            self._route_ok = bool(direct_route(self._ip))
        if not self._attitude_fresh():
            self._stop()
            self.status = 'waiting'
            self.reason = (self.driver.snapshot()['reason'] if self._serial else
                           'waiting for fresh SIYI attitude' if self._route_ok else
                           'camera route lost; physical stop unconfirmed')
            if not self._serial and not self._route_ok:
                self.tracker.current_att = None
        for _ in range(4):
            self.executor.spin_once(timeout_sec=0.)
        if self._attitude_fresh():
            stop_pending = (self.driver.snapshot()['stop_pending'] if self._serial
                            else self.driver.stop_pending)
            self.status = ('tracking' if self.tracker.active
                           and not stop_pending else 'ready')
            self.reason = 'attitude received; physical tracking not verified'

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self.driver is not None:
                if self._serial:
                    self.driver.close()
                else:
                    self._route_ok = bool(direct_route(self._ip))
                    self.driver._send(sp.CMD_ROTATE, sp.encode_rotate(0, 0))
        finally:
            if self.executor is not None:
                self.executor.shutdown(timeout_sec=0.)
            if self.driver is not None and not self._serial:
                self.driver.sock.close()
                self.driver.destroy_node()
            if self.tracker is not None:
                self.tracker.destroy_node()
            self.status = 'disabled'
            self.reason = 'closed; physical stop unconfirmed'
