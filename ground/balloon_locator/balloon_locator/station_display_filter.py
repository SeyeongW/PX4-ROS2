"""Display-only smoothing; never use this for flight, path or freshness decisions.

LinearDisplayValue moves the rendered value towards each new measurement over a
short fixed interval (no prediction). KalmanDisplayValue tracks value and rate
and may predict for at most PREDICTION_HORIZON_SEC after the last source sample,
reporting state='predicted' so the UI can mark the value as an estimate.
"""
import math
import time

# 화면 표시용 (가속도 표준편차, 측정 표준편차, 변화율 상한).
# 5~30 Hz 고정 주기에서 검산한 표시용 가정값. 센서 실측치와 FC 설정은 별도다.
POSITION_FILTER = (4.8, .3, 40.)     # m/s², m, m/s
VELOCITY_FILTER = (7., .3, 40.)      # m/s³, m/s, m/s²


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _wrap(angle):
    return (angle + 180.) % 360. - 180.


def display_source(packet):
    """Distinguish a receiver restart or handoff from a temporary reporting gap."""
    if not packet.get('transport'):
        return None
    return (packet['transport'], packet.get('device'), packet.get('telemetry_device'),
            packet.get('_display_reader_session'), 'fc_messages' in packet)


class StatusWindow:
    """Display each 10-second window's evidence; never change live validity.

    One positive observation wins over missing samples in the same window.
    Explicit faults/revocations take effect immediately and win that window.
    """

    interval = 10.

    def __init__(self):
        self.clear()

    def clear(self):
        self._deadline = self._last_now = None
        self._pending, self._shown = {}, {}
        self._seen = {}

    @staticmethod
    def _unknown(item):
        return dict(item, state='unknown', text=item.get('unknown_text', '미확인'),
                    reason='10초 점검 구간에서 정상 응답 미수신')

    def update(self, states, *, now=None, invalidate=(), observation_ids=None):
        now = time.monotonic() if now is None else now
        if not _finite(now) or now < 0.:
            self.clear()
            return {key: self._unknown(item) for key, item in states.items()}
        if self._last_now is not None and now < self._last_now:
            self.clear()
        self._last_now = now
        if self._deadline is None:
            self._deadline = now+self.interval
        elif now >= self._deadline:
            # A suspended UI must not revive an observation several windows old.
            expired = now >= self._deadline+self.interval
            self._shown = {key: dict(self._unknown(item) if expired else
                                    self._pending.get(key, self._unknown(item)))
                           for key, item in states.items()}
            self._pending = {}
            self._deadline += (math.floor((now-self._deadline)/self.interval)+1)*self.interval
        for key, item in states.items():
            self._shown.setdefault(key, self._unknown(item))
            # Source identities are opaque: never compare clocks across hosts.
            # Repainting or republishing a sample cannot credit a later window.
            token = (observation_ids or {}).get(key)
            if token is not None and (item['state'] != 'unknown' or key in invalidate):
                token = (token, item['state'], key in invalidate)
                if key in self._seen and token == self._seen[key]:
                    continue
                self._seen[key] = token
            if item['state'] == 'fault' or key in invalidate:
                self._shown[key] = dict(item)
                self._pending[key] = dict(item, _revoked=True)
            elif not self._pending.get(key, {}).get('_revoked'):
                previous = self._pending.get(key)
                if previous is None or item['state'] == 'ok' or previous['state'] != 'ok':
                    self._pending[key] = dict(item)
        return {key: {k: v for k, v in value.items() if k != '_revoked'}
                for key, value in self._shown.items() if key in states}


class LinearDisplayValue:
    """One display value, optionally a wrapped angle in [-180, 180] degrees."""

    def __init__(self, *, angular=False, duration=.4):
        if type(angular) is not bool or not _finite(duration) or duration <= 0.:
            raise ValueError('angular must be bool and duration must be positive and finite')
        self.angular = angular
        self.duration = float(duration)
        self.reset()

    def reset(self):
        self._stamp = None
        self._last_now = None
        self._start = self._target = self._started = None

    def _clock_ok(self, now):
        if not _finite(now) or now < 0.:
            return False
        if self._last_now is not None and now < self._last_now:
            self.reset()
            return False
        self._last_now = now
        return True

    def _value_at(self, now):
        fraction = max(0., min(1., (now-self._started)/self.duration))
        if self.angular:
            return _wrap(self._start + fraction*_wrap(self._target-self._start))
        # Convex weighting avoids overflow from subtracting opposite large values.
        return (1.-fraction)*self._start + fraction*self._target

    def observe(self, value, observed_at, *, now=None):
        """Accept one new source sample; duplicates and replayed timestamps do nothing."""
        now = time.monotonic() if now is None else now
        if not (_finite(now) and _finite(observed_at) and _finite(value)):
            return False
        if not 0. <= observed_at <= now or self.angular and abs(value) > 180.:
            return False
        if not self._clock_ok(now):
            return False
        if self._stamp is not None and observed_at <= self._stamp:
            return False
        target = _wrap(value) if self.angular else float(value)
        if (self._stamp is None or observed_at-self._stamp > 3.
                or now-self._started > 3.):
            start = target
        else:
            start = self._value_at(now)
        self._start, self._target = start, target
        self._stamp, self._started = float(observed_at), now
        return True

    def sample(self, now=None):
        """Return value/age_sec/state; source age is unchanged by interpolation."""
        now = time.monotonic() if now is None else now
        if not self._clock_ok(now) or self._stamp is None:
            return dict(value=None, age_sec=None, state='unavailable')
        moving = self._start != self._target and now-self._started < self.duration
        return dict(value=self._value_at(now), age_sec=now-self._stamp,
                    state='interpolating' if moving else 'held')


# ── Kalman display filter parameters ────────────────────────────────────
PREDICTION_HORIZON_SEC = 1.5   # longest gap bridged by prediction; afterwards the value is held
TRACKING_AGE_SEC = .7          # source age up to which the value counts as tracking (not predicted)
RESET_GAP_SEC = 3.             # a gap longer than this restarts the filter at the next sample


class KalmanDisplayValue:
    """Constant-rate Kalman filter for one display value (optionally a wrapped angle in degrees).

    States reported by sample(): 'unavailable', 'tracking' (fresh source sample),
    'predicted' (gap <= PREDICTION_HORIZON_SEC, value extrapolated) and 'held'
    (gap longer than the horizon: prediction endpoint, no further extrapolation).
    """

    def __init__(self, *, angular=False, accel_sigma=50., meas_sigma=.5, max_rate=360.):
        if (type(angular) is not bool or not all(_finite(v) and v > 0. for v in (accel_sigma, meas_sigma, max_rate))):
            raise ValueError('angular must be bool and sigmas/max_rate must be positive and finite')
        self.angular = angular
        self.q, self.r, self.max_rate = float(accel_sigma)**2, float(meas_sigma)**2, float(max_rate)
        self.reset()

    def reset(self):
        self._stamp = self._accepted_at = self._last_now = None
        self._x = self._v = None
        self._p = None

    def _clock_ok(self, now):
        if not _finite(now) or now < 0.:
            return False
        if self._last_now is not None and now < self._last_now:
            self.reset()
            return False
        self._last_now = now
        return True

    def _value_at(self, dt):
        x = self._x + self._v*dt
        return _wrap(x) if self.angular else x

    def _predict(self, dt):
        """Return (x, v, P) propagated by dt seconds without changing the filter."""
        (p00, p01), (p10, p11) = self._p
        q = self.q
        p00, p01, p10, p11 = (p00 + dt*(p10+p01) + dt*dt*p11 + q*dt**4/4., p01 + dt*p11 + q*dt**3/2.,
                              p10 + dt*p11 + q*dt**3/2., p11 + q*dt*dt)
        return self._value_at(dt), self._v, ((p00, p01), (p10, p11))

    def observe(self, value, observed_at, *, now=None):
        """Accept one new source sample; duplicates and replayed timestamps do nothing."""
        now = time.monotonic() if now is None else now
        if not (_finite(now) and _finite(observed_at) and _finite(value)):
            return False
        if not 0. <= observed_at <= now or self.angular and abs(value) > 180.:
            return False
        if not self._clock_ok(now):
            return False
        if self._stamp is not None and observed_at <= self._stamp:
            return False
        z = _wrap(value) if self.angular else float(value)
        # Late delivery can hide a long gap in the source timestamps. Repaints
        # and rejected samples must not renew the last accepted delivery.
        if (self._stamp is None or observed_at-self._stamp > RESET_GAP_SEC
                or now-self._accepted_at > RESET_GAP_SEC):
            self._x, self._v = z, 0.
            self._p = ((self.r, 0.), (0., (self.max_rate/2.)**2))
        else:
            x, v, ((p00, p01), (p10, p11)) = self._predict(observed_at-self._stamp)
            innovation = _wrap(z-x) if self.angular else z-x
            s = p00 + self.r
            k0, k1 = p00/s, p10/s
            x, v = x + k0*innovation, v + k1*innovation
            self._x = _wrap(x) if self.angular else x
            self._v = max(-self.max_rate, min(self.max_rate, v))
            self._p = ((p00 - k0*p00, p01 - k0*p01), (p10 - k1*p00, p11 - k1*p01))
        self._stamp, self._accepted_at = float(observed_at), now
        return True

    def sample(self, now=None):
        """Return value/age_sec/state for display; never feed this back into flight data."""
        now = time.monotonic() if now is None else now
        if not self._clock_ok(now) or self._stamp is None:
            return dict(value=None, age_sec=None, state='unavailable')
        age = now-self._stamp
        value = self._value_at(min(age, PREDICTION_HORIZON_SEC))
        if age > PREDICTION_HORIZON_SEC:
            return dict(value=value, age_sec=age, state='held')
        return dict(value=value, age_sec=age, state='tracking' if age <= TRACKING_AGE_SEC else 'predicted')
