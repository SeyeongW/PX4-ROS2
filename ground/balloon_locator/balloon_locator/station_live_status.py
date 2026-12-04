"""Three seconds of FC receive-only status over trusted SSH; never flight approval.

No radio is opened, no MAVLink writer is attached, and no remote file is installed.
The UI schedules subsequent observations after this process releases the FC port.
"""
import argparse
import json
import math
from pathlib import Path
import re
import shlex
import signal
import subprocess
import time

from . import station_preflight as preflight


def emit(packet):
    print(json.dumps(packet, ensure_ascii=False, allow_nan=False), flush=True)


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def vector(values):
    return list(values) if all(number(value) is not None for value in values) else None


def empty_status(device=None, *, state='pass', detail='FC 수신 관측 · 비행 승인 아님'):
    return dict(event='fc_status', transport='ssh', fc_port_state=state, device=device,
        detail=detail, rx_bytes=0, tx_bytes=0, heartbeat_age_sec=None, connected=False,
        firmware=None, mavtype=None, armed=None, mode=None, system_status=None,
        battery=None, attitude=None, position=None, horizontal_valid=None,
        estimator_age_sec=None, reset_changed=False)


class FCStatus:
    """Display observations, preserving source identity and per-message age."""
    def __init__(self, system_id, component_id):
        from pymavlink.dialects.v20 import common as M
        self.M = M
        self.parser = M.MAVLink(None)
        self.parser.robust_parsing = True
        self.source = system_id, component_id
        self.last, self.received, self.stamps, self.advances = {}, {}, {}, {}
        self.rx_bytes = 0
        self.reset_changed = False

    def feed(self, payload, now):
        self.rx_bytes += len(payload)
        for message in self.parser.parse_buffer(payload) or ():
            if (message.get_srcSystem(), message.get_srcComponent()) != self.source:
                continue
            kind = message.get_type()
            if kind not in ('HEARTBEAT', 'SYS_STATUS', 'BATTERY_STATUS', 'ATTITUDE',
                            'ODOMETRY', 'LOCAL_POSITION_NED', 'ESTIMATOR_STATUS'):
                continue
            if kind == 'BATTERY_STATUS' and message.id != 0:
                continue  # The display describes the primary battery, not a sum of packs.
            if kind == 'ODOMETRY' and kind in self.last:
                self.reset_changed |= message.reset_counter != self.last[kind].reset_counter
            stamp = getattr(message, 'time_usec', getattr(message, 'time_boot_ms', None))
            if stamp is not None:
                previous = self.stamps.get(kind)
                if previous is not None:
                    if stamp < previous and kind in ('ODOMETRY', 'LOCAL_POSITION_NED'):
                        self.reset_changed = True
                    if stamp <= previous:
                        continue
                self.stamps[kind] = stamp
                self.advances[kind] = self.advances.get(kind, 0) + 1
            self.last[kind], self.received[kind] = message, now

    def age(self, kind, now):
        return max(0., now-self.received[kind]) if kind in self.received else None

    def snapshot(self, now, device, *, state='pass', detail='FC 수신 관측 · 비행 승인 아님'):
        from pymavlink import mavutil
        M = self.M
        name = lambda group, value: M.enums[group][value].name if value in M.enums[group] else None
        hb = self.last.get('HEARTBEAT')
        hb_age = self.age('HEARTBEAT', now)
        mode = mavutil.mode_string_v10(hb) if hb else None
        if mode == 'UNKNOWN' or isinstance(mode, str) and mode.startswith('Mode('):
            mode = None
        packet = empty_status(device, state=state, detail=detail)
        packet.update(rx_bytes=self.rx_bytes,
            heartbeat_age_sec=hb_age, connected=hb_age is not None and hb_age <= 2.,
            firmware=name('MAV_AUTOPILOT', hb.autopilot) if hb else None,
            mavtype=name('MAV_TYPE', hb.type) if hb else None,
            armed=bool(hb.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED) if hb else None,
            mode=mode,
            system_status=name('MAV_STATE', hb.system_status) if hb else None,
            estimator_age_sec=self.age('ESTIMATOR_STATUS', now), reset_changed=self.reset_changed)
        battery_kind = max((kind for kind in ('SYS_STATUS', 'BATTERY_STATUS') if kind in self.last),
                           key=lambda kind: self.received[kind], default=None)
        if battery_kind:
            battery = self.last[battery_kind]
            if battery_kind == 'SYS_STATUS':
                voltage = battery.voltage_battery / 1000. if battery.voltage_battery != 65535 else None
            else:
                cells = [value for value in battery.voltages if value != 65535]
                cells += [value for value in battery.voltages_ext if value not in (0, 65535)]
                voltage = sum(cells)/1000. if cells else None
            packet['battery'] = dict(voltage_v=voltage,
                current_a=battery.current_battery/100. if battery.current_battery != -1 else None,
                remaining_pct=battery.battery_remaining if 0 <= battery.battery_remaining <= 100 else None,
                age_sec=self.age(battery_kind, now))
        attitude = self.last.get('ATTITUDE')
        if attitude:
            packet['attitude'] = {axis+'_deg': math.degrees(value) if number(value) is not None else None
                                  for axis, value in ((axis, getattr(attitude, axis))
                                                      for axis in ('roll', 'pitch', 'yaw'))}
            packet['attitude']['age_sec'] = self.age('ATTITUDE', now)
        estimator = self.last.get('ESTIMATOR_STATUS')
        if estimator:
            flags = estimator.flags
            packet['horizontal_valid'] = bool(packet['estimator_age_sec'] <= 2.
                and flags & M.ESTIMATOR_VELOCITY_HORIZ
                and flags & (M.ESTIMATOR_POS_HORIZ_REL | M.ESTIMATOR_POS_HORIZ_ABS)
                and not flags & M.ESTIMATOR_CONST_POS_MODE)
        position_kind = max((kind for kind in ('ODOMETRY', 'LOCAL_POSITION_NED') if kind in self.last),
                            key=lambda kind: self.received[kind], default=None)
        if position_kind:
            position = self.last[position_kind]
            xyz, velocity = vector((position.x, position.y, position.z)), vector((position.vx, position.vy, position.vz))
            age = self.age(position_kind, now)
            valid = (xyz is not None and velocity is not None and age <= .3
                     and self.advances[position_kind] >= 2 and not self.reset_changed
                     and packet['horizontal_valid'] is True and self.stamps[position_kind] > 0)
            reset = None
            if position_kind == 'ODOMETRY':
                frame_ok = (position.frame_id, position.child_frame_id) == (M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED)
                if not frame_ok:
                    xyz = velocity = None  # Never label another coordinate frame as NED.
                reset = position.reset_counter
                valid = (valid and frame_ok and 0 < position.time_usec < 10**15
                         and position.estimator_type == M.MAV_ESTIMATOR_TYPE_AUTOPILOT
                         and 0 <= position.quality <= 100 and vector(position.q) is not None
                         and abs(sum(value*value for value in position.q)-1.) <= .01)
            packet['position'] = dict(frame='LOCAL_NED', xyz_m=xyz, velocity_m_s=velocity,
                                      age_sec=age, valid=bool(valid), reset_counter=reset)
        return packet


def validate_fc(settings):
    if (not isinstance(settings, dict) or set(settings) != {'device', 'baud', 'system_id', 'component_id'}
            or type(settings['baud']) is not int or not 1200 <= settings['baud'] <= 4000000
            or any(type(settings[key]) is not int or not 1 <= settings[key] <= 255
                   for key in ('system_id', 'component_id'))
            or (settings['device'] is not None and (not isinstance(settings['device'], str)
                or not re.fullmatch(r'/dev/(?:serial/by-id/[A-Za-z0-9_.:+-]+|tty(?:ACM|USB)[0-9]+)', settings['device'])))):
        raise ValueError('invalid_fc_settings')
    return settings


def fc_settings(path=None):
    settings = dict(device=None, baud=115200, system_id=1, component_id=1)
    if path is not None:
        with Path(path).open('rb') as stream:
            data = stream.read(16385)
        if len(data) > 16384:
            raise ValueError('execution_config_too_large')
        value = json.loads(data)
        if not isinstance(value, dict) or not isinstance(value.get('fc'), dict):
            raise ValueError('missing_fc_settings')
        settings = {key: value['fc'][key] for key in settings}
    return validate_fc(settings)


def remote(settings):
    validate_fc(settings)
    status = FCStatus(settings['system_id'], settings['component_id'])
    state, detail, metrics = preflight.fc_port_readiness(settings['device'])
    device = metrics.get('device', settings['device'])
    if state != 'pass':
        emit(status.snapshot(time.monotonic(), device, state=state, detail=detail))
        return 0
    with preflight.open_fc_readonly(device, settings['baud']) as port:
        started = time.monotonic()
        next_emit = started
        while time.monotonic()-started < 3.:
            payload = port.read(4096)
            now = time.monotonic()
            status.feed(payload, now)
            if now >= next_emit:
                emit(status.snapshot(now, device))
                next_emit = now+.5
        emit(status.snapshot(time.monotonic(), device))
    return 0


def bootstrap():
    helper_source = Path(preflight.__file__).read_text()
    source = Path(__file__).read_text()
    return ('import sys, types\n'
        'package = types.ModuleType("balloon_locator"); package.__path__ = []\n'
        'sys.modules["balloon_locator"] = package\n'
        'helper = types.ModuleType("balloon_locator.station_preflight")\n'
        'sys.modules[helper.__name__] = helper\n'
        f'exec(compile({helper_source!r}, "<preflight>", "exec"), helper.__dict__)\n'
        f'exec(compile({source!r}, "<live-status>", "exec"), '
        '{"__name__": "__main__", "__package__": "balloon_locator"})\n')


def run(args):
    settings = fc_settings(args.execution_config)
    argv = preflight.ssh_args(args.pi_host, args.telemetry_device, args.telemetry_baud, '--remote-status')
    argv[-1] += ' ' + shlex.join(['--fc-settings', json.dumps(settings, separators=(',', ':'))])
    # Inherit stdout: JSONL reaches the UI as it arrives, without buffering a trial.
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=None,
        stderr=subprocess.DEVNULL, text=True, start_new_session=True)
    try:
        process.stdin.write(bootstrap())
        process.stdin.close()
        result = process.wait(timeout=8)
        if result:
            raise RuntimeError('Pi FC status process failed')
        return 0
    finally:
        preflight.stop_process(process)
        process.stdin.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pi-host', default='balloon-pi')
    parser.add_argument('--telemetry-device', default=preflight.DEFAULT_DEVICE)
    parser.add_argument('--telemetry-baud', type=int, default=57600)
    parser.add_argument('--execution-config')
    parser.add_argument('--remote-status', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--fc-settings', help=argparse.SUPPRESS)
    parser.add_argument('--nonce', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    preflight.validate_inputs(args.pi_host, args.telemetry_device, args.telemetry_baud)
    if args.remote_status and args.execution_config or args.fc_settings and not args.remote_status:
        parser.error('FC settings are remote-only; execution config is local-only')

    def cancel(signum, frame):
        raise KeyboardInterrupt()

    previous = {sig: signal.signal(sig, cancel) for sig in
                (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)}
    signal.alarm(6 if args.remote_status else 10)
    try:
        if args.remote_status:
            settings = validate_fc(json.loads(args.fc_settings)) if args.fc_settings else fc_settings()
            return remote(settings)
        return run(args)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, subprocess.TimeoutExpired) as error:
        emit(empty_status(state='fail', detail='FC 상태 수신 실패 · '+type(error).__name__))
        return 1
    finally:
        signal.alarm(0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
