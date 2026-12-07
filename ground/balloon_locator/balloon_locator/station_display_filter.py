"""Display-only linear interpolation; never use this for flight or freshness.

New measurements move the rendered value towards their measured target over a
short fixed interval. There is no prediction, velocity estimate or extrapolation.
"""
import math
import time


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _wrap(angle):
    return (angle + 180.) % 360. - 180.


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
