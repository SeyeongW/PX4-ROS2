"""Bounded or continuous FC status over the already-running Pi RF relay.

The normal command and UI use RF only. Explicit legacy SSH helpers remain for
diagnostics; status queries do not send FC flight commands or grant approval.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import signal
import subprocess
import time

from . import station_preflight as preflight

RF_RATES = dict(HEARTBEAT=2., SYS_STATUS=1., BATTERY_STATUS=1., ATTITUDE=3.,
    ODOMETRY=5., LOCAL_POSITION_NED=5., ESTIMATOR_STATUS=2., GPS_RAW_INT=1.,
    GLOBAL_POSITION_INT=1., HOME_POSITION=1.)
RF_REPLY_MAX_AGE_SEC = 4.


def reported_airframe(kind):
    """Display the heartbeat type only. Old and new MAVLink names share a value."""
    if not isinstance(kind, str):
        return '미확인'
    if kind in ('MAV_TYPE_VTOL_QUADROTOR', 'MAV_TYPE_VTOL_TAILSITTER_QUADROTOR'):
        return '4로터 테일시터'
    if kind in ('MAV_TYPE_VTOL_DUOROTOR', 'MAV_TYPE_VTOL_TAILSITTER_DUOROTOR'):
        return '2로터 테일시터'
    if kind == 'MAV_TYPE_QUADROTOR':
        return '일반 쿼드'
    if kind in preflight.SUPPORTED_MULTICOPTERS:
        return '기타 멀티콥터'
    if kind == 'MAV_TYPE_VTOL_TILTROTOR':
        return '틸트로터 VTOL'
    if kind == 'MAV_TYPE_VTOL_TAILSITTER':
        return '테일시터 · 로터 수 미확인'
    if kind == 'MAV_TYPE_FIXED_WING':
        return '고정익'
    return '미확인'


def rf_reply_current(packet, elapsed):
    """Display evidence only. Age the original reply, not its JSON wrapper."""
    count = packet.get('radio_rx_bytes')
    if (packet.get('transport') != 'telemetry' or packet.get('remote_bridge_state') == 'fail'
            or packet.get('radio_session_confirmed') is not True
            or type(count) is not int or not 0 < count <= 10**12):
        return False
    # Older execution snapshots only confirmed a reply sometime in the session.
    age = packet.get('radio_session_age_sec', None if 'fc_messages' in packet else 0.)
    return (type(age) in (int, float) and 0 <= age <= RF_REPLY_MAX_AGE_SEC
            and 0 <= elapsed and age+elapsed <= RF_REPLY_MAX_AGE_SEC)


def emit(packet):
    print(json.dumps(packet, ensure_ascii=False, allow_nan=False), flush=True)


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def battery_notice(packet, elapsed):
    """주 배터리의 경고는 별도 보고 시각으로 판단한다. 0은 미보고다."""
    status = packet.get('battery_status')
    if status is None:
        return None
    if not isinstance(status, dict):
        return 'unknown', '상태 미확인'
    age, charge, faults = (status.get(k) for k in ('age_sec', 'charge_state', 'fault_bitmask'))
    if (type(age) not in (int, float) or not 0 <= age <= 5. or not 0 <= elapsed or age+elapsed > 5.
            or type(charge) is not int or type(faults) is not int or not 0 <= faults < 2**32):
        return 'unknown', '상태 미확인'
    # MAV_BATTERY_CHARGE_STATE와 MAV_BATTERY_FAULT는 독립적으로 보고된다.
    if faults or charge == 5:
        return 'fault', '고장'
    if charge in (2, 3, 4, 6):
        return 'fault', {2: '저전력', 3: '위험', 4: '비상', 6: '이상'}[charge]
    if charge not in (0, 1):
        return 'unknown', '충전 중' if charge == 7 else '상태 미확인'
    return None


def vector(values):
    return list(values) if all(number(value) is not None for value in values) else None


def gps_sensor_issue(packet, elapsed=0.):
    """Only explicit, recent SYS_STATUS flags can contradict a displayed GPS fix."""
    health = packet.get('sensor_health')
    if not isinstance(health, dict):
        return None
    age = health.get('age_sec')
    components = health.get('components')
    gps = components.get('gps') if isinstance(components, dict) else None
    if (not isinstance(gps, dict) or type(age) not in (int, float)
            or not (0 <= age <= 5. and 0 <= elapsed <= 5.-age)):
        return None
    if gps.get('present') is False:
        return 'gps_absent'
    if gps.get('enabled') is False:
        return 'gps_disabled'
    if gps.get('present') is True and gps.get('enabled') is True and gps.get('healthy') is False:
        return 'gps_fault'
    return None


def geographic_position(latitude, longitude, altitude):
    """MAVLink degE7 and millimetres MSL; never a camera/local origin."""
    return dict(latitude_deg=latitude/1e7 if -900000000 <= latitude <= 900000000 else None,
        longitude_deg=longitude/1e7 if -1800000000 <= longitude <= 1800000000 else None,
        altitude_msl_m=altitude/1000. if altitude not in (-2147483648, 2147483647) else None)


def horizontal_distance(home, position):
    """Great-circle separation, not accumulated travel or 3-D slant range."""
    lat1, lat2 = map(math.radians, (home['latitude_deg'], position['latitude_deg']))
    dlon = math.radians(position['longitude_deg']-home['longitude_deg'])
    a = math.sin((lat2-lat1)/2.)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2.)**2
    return 12742000. * math.asin(math.sqrt(max(0., min(1., a))))


def home_reference(message):
    # NaN surface orientation is permitted; normalize it for repeat detection.
    return tuple(number(value) for value in (message.latitude, message.longitude,
        message.altitude, message.x, message.y, message.z, *message.q,
        message.approach_x, message.approach_y, message.approach_z))


def usable_odometry(message):
    from pymavlink.dialects.v20 import common as M
    return ((message.frame_id, message.child_frame_id) == (M.MAV_FRAME_LOCAL_NED, M.MAV_FRAME_LOCAL_NED)
        and 0 < message.time_usec < 10**15 and message.estimator_type == M.MAV_ESTIMATOR_TYPE_AUTOPILOT
        and 0 <= message.quality <= 100 and vector(message.q) is not None
        and abs(sum(value*value for value in message.q)-1.) <= .01
        and vector((message.x, message.y, message.z, message.vx, message.vy, message.vz)) is not None)


def empty_status(device=None, *, state='pass', detail='FC 수신 관측 · 비행 승인 아님',
                 ssh_state='unknown'):
    return dict(event='fc_status', transport='ssh', ssh_state=ssh_state,
        fc_port_state=state, device=device,
        detail=detail, rx_bytes=0, tx_bytes=0, heartbeat_age_sec=None, connected=False,
        firmware=None, mavtype=None, armed=None, mode=None, system_status=None,
        battery=None, attitude=None, position=None, horizontal_valid=None,
        estimator_age_sec=None, reset_changed=False, observation_ids={},
        gps=None, home=None, global_position=None, sensor_health=None,
        # Installed common dialect has no ESC feedback. ARM/PWM is not measured RPM.
        motors=None, home_relative=dict(horizontal_distance_m=None, altitude_m=None,
            age_sec=None, valid=False, reason='home_unavailable'))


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
        self.epoch = 0
        self._last_source_at = self._gap_at = self._restart_candidate = None

    @property
    def restart_pending(self):
        return self._restart_candidate is not None

    def _boot_restart(self, message, now):
        """Require a receive gap plus progressing boot clock, never one old packet.

        Optional time_usec fields may be UNIX time; only explicit time_boot_ms
        establishes this evidence. Until confirmed, no old HOME is made current.
        """
        if self._last_source_at is not None and now-self._last_source_at > 2.:
            self._gap_at = now
        self._last_source_at = now
        kind = message.get_type()
        stamp = getattr(message, 'time_boot_ms', None)
        previous = self.stamps.get(kind)
        if stamp is None or previous is None:
            return False
        candidate = self._restart_candidate
        if candidate is not None:
            if kind != candidate['kind']:
                return False
            if stamp >= previous:
                # The original clock resumed: the lower packet was out of order.
                if stamp > previous:
                    self._restart_candidate = self._gap_at = None
            elif stamp > candidate['last']:
                candidate['last'], candidate['count'] = stamp, candidate['count']+1
                if (candidate['count'] >= 3 and now-candidate['at'] >= .2
                        and stamp-candidate['first'] >= 200):
                    self.last.clear()
                    self.received.clear()
                    self.stamps.clear()
                    self.advances.clear()
                    self._restart_candidate = self._gap_at = None
                    self.reset_changed = True
                    self.epoch += 1
                    return True
            elif stamp < candidate['last']:
                candidate.update(first=stamp, last=stamp, count=1, at=now)
        elif (stamp < previous and self._gap_at is not None
                and 0. <= now-self._gap_at <= 3.):
            self._restart_candidate = dict(kind=kind, first=stamp, last=stamp, count=1, at=now)
            # Continuity is uncertain even if the next sample overtakes the old
            # clock. Require a newly received HOME; never resurrect its cache.
            for cache in (self.last, self.received, self.stamps, self.advances):
                cache.pop('HOME_POSITION', None)
        return False

    def feed(self, payload, now):
        self.rx_bytes += len(payload)
        accepted = []
        for message in self.parser.parse_buffer(payload) or ():
            if (message.get_srcSystem(), message.get_srcComponent()) != self.source:
                continue
            kind = message.get_type()
            if kind not in RF_RATES:
                continue
            if kind == 'BATTERY_STATUS' and message.id != 0:
                continue  # The display describes the primary battery, not a sum of packs.
            if self._boot_restart(message, now):
                accepted.clear()  # Do not forward pre-reset samples from this batch.
            if self.restart_pending and kind != 'HEARTBEAT':
                continue
            if kind == 'ODOMETRY' and kind in self.last:
                self.reset_changed |= message.reset_counter != self.last[kind].reset_counter
            stamp = getattr(message, 'time_usec', getattr(message, 'time_boot_ms', None))
            if kind == 'GPS_RAW_INT' and stamp == 0 and message.fix_type == self.M.GPS_FIX_TYPE_NO_GPS:
                # PX4 emits an unstamped NO_GPS status when sensor updates stop.
                # Revoke the old fix, but retain its high-water mark against replay.
                stamp = None
            if (kind == 'HOME_POSITION' and kind in self.last
                    and stamp == self.last[kind].time_usec
                    and home_reference(message) == home_reference(self.last[kind])):
                # Retry static HOME over lossy RF, without pretending it is a new observation.
                accepted.append(message)
                continue
            # HOME is a static reference; older senders omit its optional timestamp.
            # A changed home must still replace the previous reference in that case.
            if kind == 'HOME_POSITION' and stamp == 0:
                if kind in self.stamps:
                    continue  # Do not replace a timestamped reference with an unorderable replay.
                stamp = None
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
            accepted.append(message)
        return ([message for message in accepted if message.get_type() == 'HEARTBEAT']
                if self.restart_pending else accepted)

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
        packet = empty_status(device, state=state, detail=detail, ssh_state='pass')
        # Opaque equality tokens for UI deduplication, not cross-host timestamps
        # or alternate freshness evidence. Repacking a snapshot cannot renew them.
        packet.update(rx_bytes=self.rx_bytes,
            observation_ids={kind: [self.epoch, received] for kind, received in self.received.items()},
            heartbeat_age_sec=hb_age, connected=hb_age is not None and hb_age <= 2.,
            firmware=name('MAV_AUTOPILOT', hb.autopilot) if hb else None,
            mavtype=name('MAV_TYPE', hb.type) if hb else None,
            armed=bool(hb.base_mode & M.MAV_MODE_FLAG_SAFETY_ARMED) if hb else None,
            mode=mode,
            system_status=name('MAV_STATE', hb.system_status) if hb else None,
            estimator_age_sec=self.age('ESTIMATOR_STATUS', now), reset_changed=self.reset_changed)
        sys_status = self.last.get('SYS_STATUS')
        if sys_status is not None:
            bits = dict(gyro=M.MAV_SYS_STATUS_SENSOR_3D_GYRO,
                accel=M.MAV_SYS_STATUS_SENSOR_3D_ACCEL, mag=M.MAV_SYS_STATUS_SENSOR_3D_MAG,
                baro=M.MAV_SYS_STATUS_SENSOR_ABSOLUTE_PRESSURE,
                gps=M.MAV_SYS_STATUS_SENSOR_GPS, rc=M.MAV_SYS_STATUS_SENSOR_RC_RECEIVER,
                battery=M.MAV_SYS_STATUS_SENSOR_BATTERY, motor_outputs=M.MAV_SYS_STATUS_SENSOR_MOTOR_OUTPUTS)
            # Raw flags: absent/disabled is not an OK verdict; output status is not RPM.
            packet['sensor_health'] = dict(age_sec=self.age('SYS_STATUS', now), components={
                key: dict(present=bool(sys_status.onboard_control_sensors_present & bit),
                    enabled=bool(sys_status.onboard_control_sensors_enabled & bit),
                    healthy=bool(sys_status.onboard_control_sensors_health & bit))
                for key, bit in bits.items()})

        # SYS_STATUS가 더 최신이어도 주 배터리의 고장 보고를 덮어쓰지 않는다.
        pack = self.last.get('BATTERY_STATUS')
        if pack is not None:
            packet['battery_status'] = dict(age_sec=self.age('BATTERY_STATUS', now),
                                            charge_state=pack.charge_state, fault_bitmask=pack.fault_bitmask)

        def battery_priority(kind):
            # 한 번에 수신한 두 보고만 측정값 유무로 구분한다. 동률이면 기존 SYS_STATUS 우선.
            report = self.last[kind]
            voltage_known = (report.voltage_battery != 65535 if kind == 'SYS_STATUS'
                             else any(value != 65535 for value in report.voltages))
            measured = voltage_known or report.current_battery != -1 or 0 <= report.battery_remaining <= 100
            return self.received[kind], measured

        battery_kind = max((kind for kind in ('SYS_STATUS', 'BATTERY_STATUS') if kind in self.last),
                           key=battery_priority, default=None)
        if battery_kind:
            battery = self.last[battery_kind]
            raw = dict(current_battery=battery.current_battery,
                       battery_remaining=battery.battery_remaining)
            if battery_kind == 'SYS_STATUS':
                raw['voltage_battery'] = battery.voltage_battery
                voltage = battery.voltage_battery / 1000. if battery.voltage_battery != 65535 else None
            else:
                raw.update(voltages=list(battery.voltages), voltages_ext=list(battery.voltages_ext))
                cells = [value for value in battery.voltages if value != 65535]
                # Extension cells exist only after ten valid base cells. A pack
                # total in voltages[0] must not acquire stray extension voltages.
                if len(cells) == 10:
                    cells += [value for value in battery.voltages_ext if value not in (0, 65535)]
                voltage = sum(cells)/1000. if cells else None
            # Keep all values and evidence from one actual message. Never fill
            # missing fields from the other, older battery message. Signed current
            # other than the -1 sentinel remains an FC report, not a charging claim.
            packet['battery'] = dict(voltage_v=voltage,
                current_a=battery.current_battery/100. if battery.current_battery != -1 else None,
                remaining_pct=battery.battery_remaining if 0 <= battery.battery_remaining <= 100 else None,
                age_sec=self.age(battery_kind, now), source_message=battery_kind,
                source_message_id=M.MAVLINK_MSG_ID_SYS_STATUS if battery_kind == 'SYS_STATUS'
                    else M.MAVLINK_MSG_ID_BATTERY_STATUS,
                source_system_id=battery.get_srcSystem(), source_component_id=battery.get_srcComponent(),
                battery_id=battery.id if battery_kind == 'BATTERY_STATUS' else None,
                raw_fields=raw)
        attitude = self.last.get('ATTITUDE')
        if attitude:
            packet['attitude'] = {axis+'_deg': math.degrees(value) if number(value) is not None else None
                                  for axis, value in ((axis, getattr(attitude, axis))
                                                      for axis in ('roll', 'pitch', 'yaw'))}
            packet['attitude']['age_sec'] = self.age('ATTITUDE', now)
            packet['attitude']['source_time_boot_ms'] = attitude.time_boot_ms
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
                valid = valid and usable_odometry(position)
            packet['position'] = dict(frame='LOCAL_NED', xyz_m=xyz, velocity_m_s=velocity,
                                      age_sec=age, valid=bool(valid), reset_counter=reset)
        self.add_geographic_status(packet, now)
        return packet

    def add_geographic_status(self, packet, now):
        """Read-only display estimates, never flight permission or a new home."""
        if self.restart_pending:
            packet['home_relative']['reason'] = 'fc_restart_unconfirmed'
            return
        M = self.M
        gps = self.last.get('GPS_RAW_INT')
        if gps:
            fix_name = M.enums['GPS_FIX_TYPE'].get(gps.fix_type) if 0 <= gps.fix_type <= 8 else None
            age = self.age('GPS_RAW_INT', now)
            geo = geographic_position(gps.lat, gps.lon, gps.alt)
            in_range = all(value is not None for value in geo.values())
            if age > 2.:
                reason = 'stale'
            elif 0 <= gps.fix_type < 3:
                reason = ('no_gps', 'no_fix', 'fix_2d')[gps.fix_type]
            elif not 3 <= gps.fix_type <= 8:
                reason = 'invalid_fix'
            elif gps.time_usec <= 0:
                reason = 'missing_timestamp'
            elif not in_range:
                reason = 'invalid_coordinates'
            else:
                reason = gps_sensor_issue(packet) or 'ok'
            packet['gps'] = dict(fix_type=gps.fix_type if fix_name else None,
                fix_name=fix_name.name if fix_name else None,
                satellites=gps.satellites_visible if gps.satellites_visible != 255 else None,
                hdop=gps.eph/100. if gps.eph != 65535 else None,
                vdop=gps.epv/100. if gps.epv != 65535 else None,
                # Zero-filled MAVLink 1/absent extensions do not mean perfect accuracy.
                horizontal_accuracy_m=gps.h_acc/1000. if 0 < gps.h_acc < 4294967295 else None,
                vertical_accuracy_m=gps.v_acc/1000. if 0 < gps.v_acc < 4294967295 else None,
                source_time_usec=gps.time_usec, coordinates_in_range=in_range,
                age_sec=age, valid=reason == 'ok', reason=reason)
        home = self.last.get('HOME_POSITION')
        if home:
            geo = geographic_position(home.latitude, home.longitude, home.altitude)
            packet['home'] = dict(geo, age_sec=self.age('HOME_POSITION', now),
                valid=all(value is not None for value in geo.values()))
        position = self.last.get('GLOBAL_POSITION_INT')
        if position:
            geo = geographic_position(position.lat, position.lon, position.alt)
            age = self.age('GLOBAL_POSITION_INT', now)
            estimator = self.last.get('ESTIMATOR_STATUS')
            if estimator is not None:
                # A raw GPS fix must not override a fused estimator's invalid status.
                flags = estimator.flags
                absolute_valid = bool(packet['estimator_age_sec'] <= 2.
                    and flags & M.ESTIMATOR_POS_HORIZ_ABS and flags & M.ESTIMATOR_POS_VERT_ABS
                    and not flags & (M.ESTIMATOR_CONST_POS_MODE | M.ESTIMATOR_GPS_GLITCH))
                evidence_age = packet['estimator_age_sec']
            else:
                absolute_valid = bool(packet['gps'] and packet['gps']['valid'])
                evidence_age = packet['gps']['age_sec'] if packet['gps'] else age
            if not all(value is not None for value in geo.values()) or position.time_boot_ms == 0:
                reason = 'global_position_invalid'
            elif age > 2.:
                reason = 'global_position_stale'
            elif not absolute_valid:
                reason = 'global_position_unconfirmed'
            else:
                reason = 'ok'
            packet['global_position'] = dict(geo,
                relative_altitude_m=position.relative_alt/1000.
                    if position.relative_alt not in (-2147483648, 2147483647) else None,
                ground_speed_m_s=math.hypot(position.vx, position.vy)/100.,
                vertical_speed_m_s=-position.vz/100.,  # Display positive-up; MAVLink vz is down.
                heading_deg=position.hdg/100. if 0 <= position.hdg < 36000 else None,
                age_sec=max(age, evidence_age), source_age_sec=age,
                valid=reason == 'ok', reason=reason)
        home, position = packet['home'], packet['global_position']
        relative = packet['home_relative']
        if home is None:
            return
        if not home['valid']:
            relative['reason'] = 'home_invalid'
        elif position is None:
            relative['reason'] = 'global_position_unavailable'
        else:
            # A later UI repaint must age the validity evidence as well as position.
            evidence = (packet['estimator_age_sec'] if 'ESTIMATOR_STATUS' in self.last
                else packet['gps']['age_sec'] if packet['gps'] else position['age_sec'])
            relative['age_sec'] = max(position['age_sec'], evidence)
            if not packet['connected']:
                relative['reason'] = 'fc_stale'
            elif not position['valid']:
                relative['reason'] = position['reason']
            else:
                relative.update(horizontal_distance_m=horizontal_distance(home, position),
                    altitude_m=position['altitude_msl_m']-home['altitude_msl_m'],
                    valid=True, reason='ok')


class TelemetryForwarder:
    """Forward validated original frames with no queue or reverse FC channel."""
    def __init__(self, radio, baud):
        self.radio = radio
        self.budget = min(2048, baud//20)  # At most half of an 8N1 UART's capacity.
        self.window_at = None
        self.window_bytes = self.tx_bytes = self.budget_dropped_messages = 0
        self.sent = {}
        self.odometry_at = -math.inf

    def write(self, payload, now, *, priority=False):
        if self.window_at is None or now-self.window_at >= 1.:
            self.window_at, self.window_bytes = now, 0
        limit = self.budget if priority else self.budget-96
        if self.window_bytes+len(payload) > limit:
            self.budget_dropped_messages += 1
            return False
        written = self.radio.write(payload)
        if written != len(payload):
            raise OSError('partial_radio_write')
        self.window_bytes += written
        self.tx_bytes += written
        return True

    def forward(self, messages, now):
        # An unusable ODOM must neither suppress LOCAL_NED nor shadow it at RX.
        messages = [m for m in messages if m.get_type() != 'ODOMETRY' or usable_odometry(m)]
        if any(m.get_type() == 'ODOMETRY' for m in messages):
            self.odometry_at = now
        for message in sorted(messages, key=lambda m: m.get_type() not in ('HEARTBEAT', 'ESTIMATOR_STATUS')):
            kind = message.get_type()
            if (kind not in RF_RATES or now-self.sent.get(kind, -math.inf) < 1./RF_RATES[kind]
                    or kind == 'LOCAL_POSITION_NED' and now-self.odometry_at <= .4):
                continue
            if self.write(bytes(message.get_msgbuf()), now, priority=kind in ('HEARTBEAT', 'ESTIMATOR_STATUS')):
                self.sent[kind] = now


class TelemetryReceiver:
    """A query nonce gates RF data; no SSH observation enters this parser."""
    def __init__(self, settings, nonce, *, sequences=(0,)):
        from pymavlink.dialects.v20 import common as M
        self.parser = M.MAVLink(None)
        self.parser.robust_parsing = True
        self.status = FCStatus(settings['system_id'], settings['component_id'])
        self.nonce, self.session_confirmed = nonce, False
        self.last_ping_received_at = None
        self.sequences = tuple(sequences)
        self.rx_bytes = self.fc_messages = 0

    def feed(self, payload, now):
        self.rx_bytes += len(payload)
        for message in self.parser.parse_buffer(payload) or ():
            if any(preflight.ping_matches(message, self.nonce, sequence) for sequence in self.sequences):
                self.session_confirmed = True
                self.last_ping_received_at = now
            elif (self.session_confirmed and message.get_type() in RF_RATES
                    and (message.get_srcSystem(), message.get_srcComponent()) == self.status.source):
                self.fc_messages += len(self.status.feed(bytes(message.get_msgbuf()), now))

    def snapshot(self, now, device, *, state=None, detail='FC → Pi → RF 수신 · 비행 승인 아님'):
        packet = self.status.snapshot(now, device, detail=detail)
        ping_age = None if self.last_ping_received_at is None else now-self.last_ping_received_at
        # One-way FC data cannot renew the round-trip observation.
        fresh = state != 'fail' and ping_age is not None and 0. <= ping_age <= RF_REPLY_MAX_AGE_SEC
        packet.update(transport='telemetry', ssh_state='disabled',
            fc_port_state=state or ('pass' if packet['connected'] else 'unknown'),
            remote_bridge_state='fail' if state == 'fail' else 'ready' if fresh else 'unknown',
            radio_rx_bytes=self.rx_bytes, radio_fc_messages=self.fc_messages,
            radio_session_confirmed=fresh, radio_session_age_sec=ping_age,
            radio_observation_id=self.last_ping_received_at, age_basis='local_radio_receipt_not_fc_capture')
        return packet


def remote_telemetry(settings, device, baud, nonce):
    validate_fc(settings)
    preflight.validate_inputs('balloon-pi', device, baud)
    if type(nonce) is not int or not 0 < nonce < 2**63:
        raise ValueError('invalid_relay_nonce')
    fc_device = settings['device']
    try:
        state, detail, metrics = preflight.fc_port_readiness(fc_device)
        fc_state = state
        fc_device = metrics.get('device', fc_device)
        if state == 'pass':
            state, detail, _ = preflight.port_readiness(device)
        if state != 'pass':
            emit(dict(event='rf_bridge', state=state, fc_port_state=fc_state, device=fc_device, detail=detail))
            return 0
        if os.path.realpath(fc_device) == os.path.realpath(device):
            raise ValueError('separate_FC_and_radio_ports_required')
        status = FCStatus(settings['system_id'], settings['component_id'])
        with preflight.open_fc_readonly(fc_device, settings['baud']) as fc:
            with preflight.open_radio(device, baud) as radio:
                forwarder = TelemetryForwarder(radio, baud)
                started = time.monotonic()
                marker = status.M.MAVLink_ping_message(nonce, 0, preflight.LOCAL_ID, preflight.COMPONENT)
                codec = status.M.MAVLink(None, srcSystem=preflight.REMOTE_ID, srcComponent=preflight.COMPONENT)
                emit(dict(event='rf_bridge', state='ready', fc_port_state='pass', device=fc_device,
                          detail='FC 순수 수신 · RF 단방향 중계'))
                marker_wire = marker.pack(codec)
                forwarder.write(marker_wire, started, priority=True)
                next_marker = started+.5
                while time.monotonic()-started < 3.:
                    payload = fc.read(4096)
                    now = time.monotonic()
                    if next_marker <= now < started+3.:
                        # Recover a lost query marker without replaying FC data.
                        # Retries share the existing RF budget; no catch-up burst.
                        forwarder.write(marker_wire, now, priority=True)
                        next_marker = now+.5
                    forwarder.forward(status.feed(payload, now), now)
        # Report completion only AFTER both remote descriptors are released.
        emit(dict(event='rf_bridge', state='closed', device=fc_device,
                  radio_tx_bytes=forwarder.tx_bytes, budget_dropped_messages=forwarder.budget_dropped_messages))
    except (OSError, ImportError, RuntimeError, ValueError) as error:
        emit(dict(event='rf_bridge', state='fail', device=fc_device,
                  detail='Pi RF 중계 실패 · '+type(error).__name__))
    return 0


def remote_radio_settings(args):
    values = dict(device=preflight.DEFAULT_DEVICE, baud=57600)
    if args.execution_config is not None:
        with Path(args.execution_config).open('rb') as stream:
            data = stream.read(16385)
        if len(data) > 16384:
            raise ValueError('execution_config_too_large')
        config = json.loads(data)
        if not isinstance(config, dict) or not isinstance(config.get('radio'), dict):
            raise ValueError('missing_remote_radio_settings')
        values = {key: config['radio'][key] for key in values}
    else:
        values['device'] = getattr(args, 'pi_telemetry_device', None) or values['device']
        values['baud'] = getattr(args, 'pi_telemetry_baud', None) or values['baud']
    preflight.validate_inputs(args.pi_host, values['device'], values['baud'])
    return values


def bridge_reply(process, *, timeout=4.5):
    deadline, data = time.monotonic()+timeout, b''
    while time.monotonic() < deadline:
        if select.select([process.stdout], [], [], .05)[0]:
            chunk = os.read(process.stdout.fileno(), 4096)
            if not chunk:
                break
            data += chunk
            if len(data) > 4096:
                raise ValueError('bridge_response_too_large')
            if b'\n' in data:
                packet = json.loads(data.split(b'\n', 1)[0])
                if not isinstance(packet, dict) or packet.get('event') != 'rf_bridge' or packet.get('state') not in ('ready', 'skip', 'fail'):
                    raise ValueError('invalid_bridge_response')
                return packet, data.split(b'\n', 1)[1]
        if process.poll() is not None:
            break
    raise TimeoutError('RF_bridge_start_timeout')


def run_telemetry(args):
    """Query an already-running Pi relay over local RF only, without SSH."""
    settings = fc_settings(args.execution_config)
    receiver = TelemetryReceiver(settings, secrets.randbits(63) or 1)
    watch = getattr(args, 'watch', False)
    radio_tx_bytes = 0

    def report(state=None, detail='FC → Pi → RF 수신 · 비행 승인 아님'):
        packet = receiver.snapshot(time.monotonic(), settings['device'], state=state, detail=detail)
        packet.update(telemetry_device=args.telemetry_device, telemetry_baud=args.telemetry_baud,
                      radio_tx_bytes=radio_tx_bytes)
        emit(packet)

    try:
        state, detail, _ = preflight.port_readiness(args.telemetry_device)
        if state != 'pass':
            report('fail', detail)
            return 0
        with preflight.open_radio(args.telemetry_device, args.telemetry_baud) as radio:
            radio.reset_input_buffer()
            M = receiver.status.M
            codec = M.MAVLink(None, srcSystem=preflight.LOCAL_ID, srcComponent=preflight.COMPONENT)
            marker = M.MAVLink_ping_message(receiver.nonce, 0, preflight.REMOTE_ID, preflight.COMPONENT).pack(codec)
            started, next_ping, next_emit = time.monotonic(), 0., 0.
            while watch or time.monotonic()-started < 3.:
                now = time.monotonic()
                if now >= next_ping:
                    written = radio.write(marker)
                    if written != len(marker):
                        raise OSError('partial_radio_write')
                    radio_tx_bytes += written
                    next_ping = now+.5
                receiver.feed(radio.read(4096), time.monotonic())
                now = time.monotonic()
                # Bounded probes suppress their empty startup collector. A watch
                # has no restart gap and reports unknown too, so the UI can tell
                # an alive reader with absent FC data from a hung process.
                if (now >= next_emit and (watch or receiver.session_confirmed
                        and 'HEARTBEAT' in receiver.status.last)):
                    report()
                    next_emit = now+.5
        report(detail=('FC → Pi → RF 수신 완료 · 비행 승인 아님' if receiver.fc_messages else
            'Pi RF 연결됨 · FC 상태 미수신' if receiver.session_confirmed else 'Pi RF 응답 미수신'))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        report('fail', 'RF 상태 조회 실패 · '+type(error).__name__)
        return 1


def run_telemetry_ssh(args):
    """Legacy explicit diagnostic API; normal status never starts SSH."""
    settings, remote_radio = fc_settings(args.execution_config), remote_radio_settings(args)
    receiver = TelemetryReceiver(settings, secrets.randbits(63) or 1)
    device, ssh_state, bridge_state = settings['device'], 'unknown', 'unknown'

    def report(state='pass', detail='FC → Pi → RF 순수 수신 · 비행 승인 아님', **extra):
        packet = receiver.status.snapshot(time.monotonic(), device, state=state, detail=detail)
        packet.update(transport='telemetry', ssh_state=ssh_state, remote_bridge_state=bridge_state,
            telemetry_device=args.telemetry_device, telemetry_baud=args.telemetry_baud,
            radio_rx_bytes=receiver.rx_bytes, radio_tx_bytes=0, radio_fc_messages=receiver.fc_messages,
            radio_session_confirmed=receiver.session_confirmed,
            age_basis='local_radio_receipt_not_fc_capture', **extra)
        emit(packet)

    process = None
    try:
        state, detail, _ = preflight.port_readiness(args.telemetry_device)
        if state != 'pass':
            report('fail', detail)  # Local RF ownership says nothing about Pi FC USB.
            return 0
        with preflight.open_radio(args.telemetry_device, args.telemetry_baud) as radio:
            radio.reset_input_buffer()
            argv = preflight.ssh_args(args.pi_host, remote_radio['device'], remote_radio['baud'],
                                      '--remote-telemetry', receiver.nonce)
            argv[-1] += ' '+shlex.join(['--fc-settings', json.dumps(settings, separators=(',', ':'))])
            process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, start_new_session=True)
            process.stdin.write(bootstrap().encode())
            process.stdin.close()
            ready, pending_reply = bridge_reply(process)
            ssh_state = 'pass'
            bridge_state = 'ready' if ready['state'] == 'ready' else 'fail'
            device = ready.get('device', device)
            if ready['state'] != 'ready':
                report(ready.get('fc_port_state', 'fail'), str(ready.get('detail', 'Pi 중계 준비 실패')))
                process.wait(timeout=1.)
                return 0
            started, next_emit = time.monotonic(), 0.
            while time.monotonic()-started < 3.:
                payload = radio.read(4096)
                now = time.monotonic()
                receiver.feed(payload, now)
                if now >= next_emit:
                    report()
                    next_emit = now+.5
            result = process.wait(timeout=1.)
            closed = pending_reply+process.stdout.read(4097)
            replies = [json.loads(line) for line in closed.splitlines()]
            finish = replies[-1] if replies else {}
            if (result or len(closed) > 4096 or finish.get('event') != 'rf_bridge'
                    or finish.get('state') != 'closed'):
                raise RuntimeError('remote_bridge_close_unconfirmed')
            bridge_state = 'closed'
            report(detail=('FC → Pi → RF 수신 완료 · 비행 승인 아님' if receiver.fc_messages
                           else 'RF FC 상태 미수신 · SSH 관리 연결 확인'),
                   remote_radio_tx_bytes=finish.get('radio_tx_bytes'),
                   remote_budget_dropped_messages=finish.get('budget_dropped_messages'))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, subprocess.TimeoutExpired) as error:
        bridge_state = 'fail'
        if ssh_state == 'unknown' and process is not None:
            ssh_state = 'fail'
        report('fail', 'RF 상태 조회 실패 · '+type(error).__name__)
        return 1
    finally:
        if process is not None:
            preflight.stop_process(process)
            process.stdin.close()
            process.stdout.close()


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
    device = settings['device']
    try:
        status = FCStatus(settings['system_id'], settings['component_id'])
        state, detail, metrics = preflight.fc_port_readiness(device)
        device = metrics.get('device', device)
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
    except (OSError, ImportError, RuntimeError) as error:
        # A handled FC problem still proves that the Pi answered over SSH.
        # Exit normally after this protocol response so the laptop does not
        # overwrite it with a second, misleading SSH failure.
        emit(empty_status(device, state='fail', ssh_state='pass',
                          detail='Pi 연결됨 · FC 조회 실패 · '+type(error).__name__))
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
    if getattr(args, 'transport', 'telemetry') == 'telemetry':
        return run_telemetry(args)
    raise ValueError('SSH_disabled_use_persistent_RF_relay')


def run_ssh(args):
    """Legacy explicit API only; the normal command and UI never invoke this."""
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
    parser.add_argument('--transport', choices=('telemetry',), default='telemetry')
    parser.add_argument('--watch', action='store_true',
        help='Keep the local RF receiver open until interrupted')
    parser.add_argument('--pi-telemetry-device')
    parser.add_argument('--pi-telemetry-baud', type=int)
    parser.add_argument('--execution-config')
    remote_mode = parser.add_mutually_exclusive_group()
    remote_mode.add_argument('--remote-status', action='store_true', help=argparse.SUPPRESS)
    remote_mode.add_argument('--remote-telemetry', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--fc-settings', help=argparse.SUPPRESS)
    parser.add_argument('--nonce', type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    preflight.validate_inputs(args.pi_host, args.telemetry_device, args.telemetry_baud)
    remote_requested = args.remote_status or args.remote_telemetry
    if remote_requested and args.execution_config or args.fc_settings and not remote_requested:
        parser.error('FC settings are remote-only; execution config is local-only')
    if remote_requested and args.watch:
        parser.error('--watch is local-only')

    def cancel(signum, frame):
        raise KeyboardInterrupt()

    previous = {sig: signal.signal(sig, cancel) for sig in
                (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGALRM)}
    signal.alarm(0 if args.watch else 6 if remote_requested else 10)
    try:
        if remote_requested:
            settings = validate_fc(json.loads(args.fc_settings)) if args.fc_settings else fc_settings()
            if args.remote_telemetry:
                return remote_telemetry(settings, args.telemetry_device, args.telemetry_baud, args.nonce)
            return remote(settings)
        return run(args)
    except KeyboardInterrupt:
        # open_radio's context has closed before a clean UI ownership handoff.
        return 0 if args.watch else 130
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, subprocess.TimeoutExpired) as error:
        if args.remote_telemetry:
            emit(dict(event='rf_bridge', state='fail', detail='RF 중계 실패 · '+type(error).__name__))
        else:
            packet = empty_status(state='fail', ssh_state='pass' if args.remote_status else 'fail',
                                  detail='FC 상태 수신 실패 · '+type(error).__name__)
            if args.transport == 'telemetry' and not args.remote_status:
                packet.update(transport='telemetry', ssh_state='disabled', remote_bridge_state='fail',
                    telemetry_device=args.telemetry_device, telemetry_baud=args.telemetry_baud,
                    radio_rx_bytes=0, radio_tx_bytes=0, radio_fc_messages=0, radio_session_confirmed=False,
                    age_basis='local_radio_receipt_not_fc_capture')
            emit(packet)
        return 1
    finally:
        signal.alarm(0)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
