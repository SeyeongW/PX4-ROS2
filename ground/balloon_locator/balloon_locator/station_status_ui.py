"""Read-only, bounded FC observations. These values never authorize flight."""
from functools import cached_property
import json
import html
import math
import re
import time

from PyQt5 import QtCore, QtGui, QtWidgets
from scipy.spatial.transform import Rotation

from .station_display_filter import LinearDisplayValue, POSITION_FILTER, StatusWindow, VELOCITY_FILTER, display_source
from .station_live_status import battery_notice, gps_sensor_issue, reported_airframe, rf_reply_current


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _vector(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(v) for v in value)


def _text(value):
    return value[:96] if isinstance(value, str) and value else '—'


def _rf_received(packet):
    count = packet.get('radio_rx_bytes')
    return packet.get('transport') == 'telemetry' and type(count) is int and 0 < count <= 10**12


_GPS_HEALTH_LABELS = {'gps_absent': 'FC 미감지', 'gps_disabled': 'FC 비활성', 'gps_fault': '센서 이상'}


def _missing_gps_text(packet, elapsed, held):
    """A missing message alone says nothing about the receiver's physical state."""
    issue = gps_sensor_issue(packet, elapsed)
    missing = '갱신 중단' if held else '미수신'
    if issue == 'gps_fault':
        return _GPS_HEALTH_LABELS[issue] + ' · ' + missing
    return _GPS_HEALTH_LABELS.get(issue, missing)


def _local_reference_revoked(packet):
    """An estimator reset or a possible FC restart invalidates the old local frame."""
    relative = packet.get('home_relative')
    if isinstance(relative, dict) and relative.get('reason') == 'fc_restart_unconfirmed':
        return True
    if packet.get('reset_changed') is not True:
        return False
    position = packet.get('position')
    if isinstance(position, dict):
        return position.get('valid') is not True
    return packet.get('connected') is True


def _revoked_geography(packet):
    """A rejected observation invalidates its history. A quiet link does not."""
    relative = packet.get('home_relative')
    reason = relative.get('reason') if isinstance(relative, dict) else None
    position = packet.get('global_position')
    position = position if isinstance(position, dict) else {}
    age = position.get('age_sec')
    # A stale GPS/estimator can also yield "unconfirmed" as reports stop.
    rejected = (position.get('reason') == 'global_position_unconfirmed'
                and _number(age) and 0 <= age <= 2.)
    if rejected or position.get('reason') == 'global_position_invalid' or reason == 'fc_restart_unconfirmed':
        return ('home_distance', 'home_altitude', 'speed')
    if reason == 'home_invalid':
        return ('home_distance', 'home_altitude')
    return ()


def _measurement_age(packet, source):
    """유효성은 status_values에서 검사하고, 표시에는 위치 원본 시각을 사용한다."""
    item = packet.get(source)
    age = item.get('age_sec') if isinstance(item, dict) else None
    position = packet.get('global_position')
    if source in ('global_position', 'home_relative') and isinstance(position, dict):
        sample_age = position.get('source_age_sec')
        if _number(age) and _number(sample_age) and 0 <= sample_age <= age:
            return sample_age
    return age


def status_values(packet, received_at, *, now=None, radio=None, execution=False):
    """Age remote durations with LOCAL receipt time; never compare host clocks."""
    now = time.monotonic() if now is None else now
    elapsed = now-received_at if _number(received_at) else math.inf
    p = packet if isinstance(packet, dict) and 0 <= elapsed <= 5. else {}
    values = {key: '—' for key in ('pi', 'usb', 'fc', 'radio', 'system', 'airframe', 'armed', 'mode',
                                  'battery', 'attitude', 'position', 'velocity', 'estimate',
                                  'home_distance', 'home_altitude', 'speed', 'gps', 'motors')}
    values['motors'] = '실측 미수신'
    def fresh(age, limit):
        return _number(age) and 0 <= age and age+elapsed <= limit
    def vector_text(value):
        return ' / '.join(f'{v:.2f}' for v in value)
    detail = 'FC → Pi → SSH 순수 수신 · RF는 별도 점검 결과 · 비행 승인 아님'
    if execution:
        detail = '기존 실행기 상태 · RF 수신 · 추가 FC 포트 조회 없음 · 비행 승인 아님'
        valid = bool(p) and elapsed <= 2.
        values['pi'] = f'실행기 수신 {elapsed:.1f}초' if valid else '실행기 상태 없음'
        values['fc'] = '실행기 보고' if valid else '미수신'
        if valid and p.get('position_valid') is True and _vector(p.get('position_ned')):
            values['position'] = vector_text(p['position_ned'])+' m'
            values['estimate'] = '실행기 위치 유효 · '+_text(p.get('phase'))
    else:
        rf = p.get('transport') == 'telemetry'
        if rf:
            detail = 'FC → Pi 중계 → RF 수신 · 비행 승인 아님'
        proof = rf_reply_current(p, elapsed)
        live = ((p.get('transport') == 'ssh' or proof)
                and p.get('fc_port_state') == 'pass'
                and p.get('connected') is True and fresh(p.get('heartbeat_age_sec'), 2.))
        # FC absence/busy/error is independent of reaching the onboard computer.
        ssh = p.get('ssh_state')
        if ssh is None and p.get('transport') == 'ssh' and p.get('fc_port_state') in ('pass', 'skip'):
            ssh = 'pass'  # Older successful remote protocol packets.
        values['pi'] = (f"연결 · SSH {'관리' if rf else '수신'} {elapsed:.1f}초" if ssh == 'pass' else
                        'SSH 조회 실패' if ssh == 'fail' else '수신 대기')
        if rf and ssh == 'disabled':
            values['pi'] = (f"중계 응답 · RF {elapsed+p.get('radio_session_age_sec', 0.):.1f}초" if proof else
                            'RF 중계 응답 대기')
        values['usb'] = ('인식 · 사용 중' if p.get('fc_port_state') == 'skip' else
                         '인식됨' if p.get('fc_port_state') == 'pass' else '미확인')
        values['fc'] = ('연결 · '+('RF ' if rf else '')+'HB '+f"{p['heartbeat_age_sec']+elapsed:.1f}초" if live else
                        '포트 점유 / 조회 대기' if p.get('fc_port_state') == 'skip' else '미수신 / 오래됨')
        if p:
            detail += '\n'+_text(p.get('detail'))+'\n'+_text(p.get('device'))
            detail += '\n'+_text(p.get('firmware'))+' / '+_text(p.get('mavtype'))
            detail += f" · RX {p.get('rx_bytes', 0)} B / TX 0 B"
            if rf:
                detail += '\nRF '+_text(p.get('telemetry_device'))+f" / {p.get('telemetry_baud')} baud"
                detail += ' · 중계 '+_text(p.get('remote_bridge_state'))
        if live:
            values['airframe'] = reported_airframe(p.get('mavtype'))
            values['armed'] = 'ARMED' if p.get('armed') is True else 'DISARMED' if p.get('armed') is False else '—'
            values['system'] = _text(p.get('system_status')).removeprefix('MAV_STATE_')
            values['mode'] = _text(p.get('mode'))
            battery = p.get('battery')
            if isinstance(battery, dict) and fresh(battery.get('age_sec'), 5.):
                parts = []
                voltage, current = battery.get('voltage_v'), battery.get('current_a')
                if _number(voltage) and voltage >= 0:
                    parts.append(f'{voltage:.1f} V')
                # The decoder maps a raw -1 to None and preserves signed centiamps.
                if _number(current):
                    parts.append(f'{current:.2f} A')
                remaining = battery.get('remaining_pct')
                if _number(remaining) and 0 <= remaining <= 100: parts.append(f'잔량 추정 {remaining:g}%')
                # A fresh report with no measurements supersedes any held values.
                values['battery'] = 'FC 보고 · '+(' · '.join(parts) if parts else '측정값 미제공')
                health = p.get('sensor_health')
                components = health.get('components') if isinstance(health, dict) else None
                item = components.get('battery') if isinstance(components, dict) else None
                sensor_reported = (isinstance(item, dict) and item.get('present') is True
                                   and item.get('enabled') is True and fresh(health.get('age_sec'), 5.))
                if sensor_reported and item.get('healthy') is False:
                    values['battery'] += ' · 센서 이상'
                elif not (sensor_reported and item.get('healthy') is True):
                    values['battery'] += ' · 센서 미확인'
                detail += '\n배터리는 FC 보고값이며 센서 교정·실물 잔량 검증과 별개입니다.'
                if battery.get('source_message'):
                    detail += '\n배터리 출처: '+str(battery['source_message'])
                    detail += ' · 원본 '+json.dumps(battery.get('raw_fields', {}), ensure_ascii=False)
            notice = battery_notice(p, elapsed)
            if notice and (notice[0] == 'fault' or values['battery'] != '—'):
                values['battery'] = notice[1]+' · '+values['battery']
                detail += '\n주 배터리 BATTERY_STATUS · '+json.dumps(p.get('battery_status'), ensure_ascii=False)
            attitude = p.get('attitude')
            if isinstance(attitude, dict) and fresh(attitude.get('age_sec'), 1.):
                angles = [attitude.get(k) for k in ('roll_deg','pitch_deg','yaw_deg')]
                if _vector(angles): values['attitude'] = ' / '.join(f'{v:.1f}' for v in angles)+' °'
            position = p.get('position')
            horizontal = p.get('horizontal_valid') is True and fresh(p.get('estimator_age_sec'), 2.)
            values['estimate'] = '수평 추정 유효' if horizontal else '수평 추정 무효 / 미수신'
            if _local_reference_revoked(p):
                horizontal = False
                values['estimate'] = '좌표 기준 재확인'
            if isinstance(position, dict):
                reset = position.get('reset_counter')
                if type(reset) is int and 0 <= reset <= 255:
                    values['estimate'] += f' · 리셋 {reset}'
                if (horizontal and position.get('valid') is True and position.get('frame') == 'LOCAL_NED'
                        and fresh(position.get('age_sec'), .5) and _vector(position.get('xyz_m'))
                        and _vector(position.get('velocity_m_s'))):
                    values['position'] = vector_text(position['xyz_m'])+' m'
                    values['velocity'] = vector_text(position['velocity_m_s'])+' m/s'
            if p.get('reset_changed') is True: values['estimate'] += ' · 변경 관측'
            gps = p.get('gps')
            issue = gps_sensor_issue(p, elapsed)
            gps_current = isinstance(gps, dict) and fresh(gps.get('age_sec'), 2.)
            if gps_current and issue:
                values['gps'] = _GPS_HEALTH_LABELS[issue] + ' · 위성 — · HDOP —'
            elif gps_current:
                parts = [_text(gps.get('fix_name'))]
                if gps.get('valid') is False:
                    reason = gps.get('reason')
                    label = {'no_gps': 'FC · NO_GPS', 'no_fix': '위치 미확정', 'fix_2d': '2D · 고도 미확정',
                             'invalid_fix': '상태 코드 오류', 'missing_timestamp': '시각 무효',
                             'invalid_coordinates': '좌표 범위 오류',
                             **_GPS_HEALTH_LABELS}.get(reason) if isinstance(reason, str) else None
                    parts = [label] if label else ['위치 무효', *parts]
                satellites = gps.get('satellites')
                if type(satellites) is int and 0 <= satellites < 255:
                    parts.append(f'위성 {satellites}')
                hdop = gps.get('hdop')
                if _number(hdop) and hdop >= 0: parts.append(f'HDOP {hdop:.1f}')
                values['gps'] = ' · '.join(parts)
            relative = p.get('home_relative')
            if (isinstance(relative, dict) and relative.get('valid') is True
                    and fresh(relative.get('age_sec'), 2.)):
                distance, altitude = relative.get('horizontal_distance_m'), relative.get('altitude_m')
                if _number(distance) and distance >= 0 and _number(altitude):
                    values['home_distance'] = f'{distance:.1f} m'
                    values['home_altitude'] = f'{altitude:+.1f} m'
            global_position = p.get('global_position')
            if (isinstance(global_position, dict) and global_position.get('valid') is True
                    and fresh(global_position.get('age_sec'), 2.)):
                speed = global_position.get('ground_speed_m_s')
                if _number(speed) and speed >= 0: values['speed'] = f'{speed:.1f} m/s'
    radio = radio if isinstance(radio, dict) else {}
    stamp = radio.get('checked_at')
    age = now-stamp if _number(stamp) else math.inf
    if 0 <= age < math.inf and radio.get('state') in ('pass','fail'):
        values['radio'] = ('마지막 점검 확인' if radio['state']=='pass' else '마지막 점검 실패')+f' · {age:.0f}초 전'
    else: values['radio'] = '미점검'
    if not execution and p.get('transport') == 'telemetry':
        current = 'RF 수신 대기'
        if p.get('remote_bridge_state') == 'fail':
            current = 'RF 중계 실패'
        elif _rf_received(p):
            reply_age = p.get('radio_session_age_sec')
            if 'radio_session_age_sec' in p or 'fc_messages' in p:
                reply = (f'마지막 응답 {elapsed+reply_age:.1f}초 전'
                         if _number(reply_age) and reply_age >= 0. else '응답 시각 미확인')
                current = f"RF 누적 {p['radio_rx_bytes']} B · {reply}"
            else:
                current = f"RF 조회 수신 {p['radio_rx_bytes']} B · {elapsed:.1f}초 전"
        values['radio'] = current + (' · '+values['radio'] if values['radio'] != '미점검' else '')
    return values, detail


# ── 3-D attitude view ──
NUMBER_FONT = 'JetBrains Mono'       # fixed-width digits for live values (bundled, loaded by hardware_ui)
NUMERIC_KEYS = ('speed', 'attitude', 'position', 'velocity')   # status rows that are numbers only
ATTITUDE_VIEW_AZIMUTH_DEG = 35.      # fixed NED camera: looking north, rotated right
ATTITUDE_VIEW_ELEVATION_DEG = 22.    # and looking down from above
ATTITUDE_REPAINT_MS = 100            # ~10 Hz repaint while interpolating/tracking


def attitude_matrix(roll_deg, pitch_deg, yaw_deg=0.):
    """Body FRD -> local NED rotation for ZYX Euler angles (yaw, pitch, roll)."""
    r, p, y = (math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return ((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
            (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
            (-sp, cp*sr, cp*cr))


class AttitudeIndicator(QtWidgets.QWidget):
    """FC orientation in a fixed NED view, with display-only interpolation.

    Quaternion interpolation moves toward observations without extrapolation or
    Euler pole flips. Nothing here feeds flight, path, calibration or freshness.
    """
    STATE_LABELS = {'tracking': 'LIVE', 'interpolating': 'LIVE', 'held': 'HOLD', 'unavailable': 'NO DATA'}

    def __init__(self, parent=None, mesh_dir=None):
        super().__init__(parent)
        self._filters = tuple(LinearDisplayValue() for _ in range(4))
        self._sample_key = None
        self._last_view = None
        self._last_now = self._display_quaternion = self._display_rotation = None
        self.display_angles = None
        self.display_yaw = None
        self.display_state = 'unavailable'
        self.setMinimumSize(200, 150)
        self.setAccessibleName('FC 자세 3D')
        self.setToolTip('FC R/P/Y 관측 자세 · 고정 NED 시점 · yaw 포함 · 0.4초 표시 보간')
        self.angles = None
        self.yaw = None
        self.observed_at = None
        self.live = False
        self._status_window = StatusWindow()
        self.display_live = False
        self.age_sec = None
        self.mesh = None
        try:
            from .airframe_status_ui import _mesh_directory, attitude_mesh
            self.mesh = attitude_mesh(str(mesh_dir or _mesh_directory()))
        except (OSError, ValueError):
            self.mesh = None
        # Repaint between RF packets; no motion beyond the observed orientation.
        self._repaint_timer = QtCore.QTimer(self)
        self._repaint_timer.setInterval(ATTITUDE_REPAINT_MS)
        self._repaint_timer.timeout.connect(self._tick)

    def clear(self):
        self.angles = self.yaw = self.observed_at = self.age_sec = None
        self.display_angles = self.display_yaw = self._sample_key = None
        self._last_now = self._display_quaternion = self._display_rotation = None
        self.display_state = 'unavailable'
        for axis in self._filters:
            axis.reset()
        self.live = False
        self._status_window.clear()
        self.display_live = False
        self._repaint_timer.stop()
        self._refresh_view()

    def _refresh_view(self):
        # Keep sampling the freshness clock even when the mesh is stationary.
        view = (self.display_angles, self.display_yaw, self.display_state,
                self.display_live, self.angles is not None)
        if view != self._last_view:
            self._last_view = view
            self.update()

    def _sample_display(self, now):
        if self._last_now is not None and now < self._last_now:
            self.clear()
        self._last_now = now
        samples = [axis.sample(now) for axis in self._filters]
        if any(item['value'] is None for item in samples):
            return
        # Normalize the linear quaternion blend; sign alignment below selects the short arc.
        rotation = Rotation.from_quat([item['value'] for item in samples])
        self._display_quaternion = rotation.as_quat()
        matrix = self._display_rotation = rotation.as_matrix()
        horizontal = math.hypot(matrix[0, 0], matrix[1, 0])
        pitch = math.atan2(-matrix[2, 0], horizontal)
        roll = math.atan2(matrix[2, 1], matrix[2, 2]) if horizontal > 1e-10 else math.atan2(-matrix[1, 2], matrix[1, 1])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0]) if horizontal > 1e-10 else 0.
        self.display_angles = tuple(math.degrees(angle) or 0. for angle in (roll, pitch))
        self.display_yaw = math.degrees(yaw) if self.yaw is not None else None
        self.display_state = ('interpolating' if any(item['state'] == 'interpolating' for item in samples)
                              else 'tracking' if samples[0]['age_sec'] <= 1. else 'held')

    def _tick(self):
        self._sample_display(time.monotonic())
        if self.display_state not in ('tracking', 'interpolating'):
            self._repaint_timer.stop()
        self._refresh_view()

    def update_observation(self, packet, received_at, live, *, now=None):
        now = time.monotonic() if now is None else now
        self._sample_display(now)
        item = packet.get('attitude') if isinstance(packet, dict) else None
        self.live = False
        if isinstance(item, dict) and live:
            roll, pitch, age = (item.get(key) for key in ('roll_deg', 'pitch_deg', 'age_sec'))
            if (all(_number(v) for v in (roll, pitch, age, received_at))
                    and abs(roll) <= 180.00001 and abs(pitch) <= 90.00001
                    and age >= 0 and 0 <= now-received_at and age+now-received_at <= 1.):
                source_stamp = item.get('source_time_boot_ms')
                ids = packet.get('observation_ids')
                token = ids.get('ATTITUDE') if isinstance(ids, dict) else None
                epoch = token[0] if isinstance(token, (list, tuple)) and len(token) == 2 else None
                # FCStatus epochs restart at zero when its reader process restarts.
                epoch = (packet.get('_display_reader_session'), epoch)
                key = (('boot', epoch, source_stamp) if type(source_stamp) is int else
                       ('receipt', epoch, received_at-age))
                previous = self._sample_key
                same_epoch = previous is not None and key[:2] == previous[:2]
                if not same_epoch or key[2] > previous[2]:
                    if previous is not None and not same_epoch:
                        for axis in self._filters:
                            axis.reset()
                    # MAVLink float32 radians can round valid boundaries slightly past ±90/180°.
                    angles = (max(-180., min(180., roll)), max(-90., min(90., pitch)))
                    yaw = item.get('yaw_deg')
                    yaw = max(-180., min(180., yaw)) if _number(yaw) and abs(yaw) <= 180.00001 else None
                    quaternion = Rotation.from_euler('xyz', (*angles, yaw or 0.), degrees=True).as_quat()
                    if self._display_quaternion is not None and sum(quaternion*self._display_quaternion) < 0.:
                        quaternion = -quaternion
                    accepted = [axis.observe(float(value), received_at-age, now=now)
                                for axis, value in zip(self._filters, quaternion)]
                    if all(accepted):
                        self.angles, self.yaw, self.observed_at = angles, yaw, received_at-age
                        self._sample_key = key
                self.live = key == self._sample_key and 0 <= now-self.observed_at <= 1.
        self._sample_display(now)
        self.age_sec = (max(0., now-self.observed_at) if self.observed_at is not None else None)
        state = dict(state='ok' if self.live else 'unknown', text='자세 수신')
        self.display_live = self._status_window.update(
            {'attitude': state}, now=now,
            observation_ids={'attitude': self._sample_key})['attitude']['state'] == 'ok'
        self.setAccessibleDescription(('FC 자세 수신 중' if self.live else '자세 미수신 / 이전 값')
                                      + ' · 표시 전용 0.4초 보간 후 유지')
        if self.display_state in ('tracking', 'interpolating') and not self._repaint_timer.isActive():
            self._repaint_timer.start()
        self._refresh_view()

    def body_to_ned(self):
        """Use the complete observed orientation; the FC mesh mounting stays in MESH_TO_BODY."""
        return self._display_rotation if self._display_rotation is not None else attitude_matrix(0., 0.)

    @cached_property
    def _shades(self):
        return {i: QtGui.QBrush(QtGui.QColor(i, i+2, i+5)) for i in range(70, 191)}

    @cached_property
    def _view_axes(self):
        """The fixed camera basis is independent of aircraft attitude and widget size."""
        import numpy as np
        az, el = math.radians(ATTITUDE_VIEW_AZIMUTH_DEG), math.radians(ATTITUDE_VIEW_ELEVATION_DEG)
        forward = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        right = np.cross(forward, (0., 0., -1.)); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        return right, up, forward

    def _project(self, points):
        """NED points -> (screen x, screen y, depth) for a chase camera behind and above."""
        right, up, forward = self._view_axes
        return points @ right, -(points @ up), points @ forward

    def paintEvent(self, event):
        import numpy as np
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        bounds = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        painter.fillRect(bounds, QtGui.QColor('#1e2124'))
        painter.setPen(QtGui.QPen(QtGui.QColor('#45484d'), 1.))
        painter.drawRect(bounds)
        cx, cy = bounds.center().x(), bounds.center().y()+bounds.height()*.04
        scale = min(bounds.width(), bounds.height())*.62
        # Ground grid 0.9 model-lengths below the centre gives the attitude reference.
        grid = np.linspace(-1.6, 1.6, 9)
        painter.setPen(QtGui.QPen(QtGui.QColor('#34373b'), 1.))
        for value in grid:
            for line in (np.array([[value, grid[0], .9], [value, grid[-1], .9]]),
                         np.array([[grid[0], value, .9], [grid[-1], value, .9]])):
                x, y, _ = self._project(line)
                painter.drawLine(QtCore.QPointF(cx+x[0]*scale, cy+y[0]*scale), QtCore.QPointF(cx+x[1]*scale, cy+y[1]*scale))
        rotation = np.asarray(self.body_to_ned())
        if self.mesh is not None and (self.display_angles or self.angles) is not None:
            vertices, triangles = self.mesh
            world = vertices @ rotation.T
            x, y, depth = self._project(world)
            corners = world[triangles]
            normals = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-12)[:, None]
            light = np.abs(normals @ np.array([-.35, .25, -.9]))
            order = np.argsort(-depth[triangles].mean(axis=1))
            sx, sy = cx+x*scale, cy+y*scale
            painter.setPen(QtCore.Qt.NoPen)
            # Adjacent faces share projected vertices. Keep the original depth and shade order.
            points = list(map(QtCore.QPointF, sx, sy))
            shades = (70 + 120*light[order]).astype(int)
            palette = self._shades
            for (a, b, c), shade in zip(triangles[order].tolist(), shades.tolist()):
                painter.setBrush(palette[shade])
                painter.drawPolygon(QtGui.QPolygonF((points[a], points[b], points[c])))
            # Fuselage nose (STL +Y) marker.
            from .airframe_status_ui import MESH_NOSE, MESH_TO_BODY
            nose_body = np.asarray(MESH_TO_BODY, float) @ np.asarray(MESH_NOSE, float)
            nose = np.array([[0., 0., 0.], .72*nose_body]) @ rotation.T
            x, y, _ = self._project(nose)
            painter.setPen(QtGui.QPen(QtGui.QColor('#f5f5f5'), 2.))
            painter.drawLine(QtCore.QPointF(cx+x[0]*scale, cy+y[0]*scale), QtCore.QPointF(cx+x[1]*scale, cy+y[1]*scale))
        elif self.mesh is None:
            painter.setPen(QtGui.QColor('#aaaaaa'))
            painter.drawText(bounds, QtCore.Qt.AlignCenter, '기체 STL 없음')
        if not self.display_live:
            painter.fillRect(bounds, QtGui.QColor(30, 33, 36, 170))
        font = QtGui.QFont(NUMBER_FONT); font.setPixelSize(max(11, min(15, round(bounds.height()/14)))); painter.setFont(font)
        painter.setPen(QtGui.QColor('#aaaaaa'))
        text_box = bounds.adjusted(8, 6, -8, -6)
        painter.drawText(text_box, QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft, 'ATTITUDE')
        # Same rule as the dimmed overlay: only a confirmed live window shows LIVE/HOLD.
        state = (self.STATE_LABELS.get(self.display_state, 'NO DATA') if self.display_live else
                 'NO DATA' if self.angles is None else 'WAIT')
        painter.setPen(QtGui.QColor({'LIVE': '#f5f5f5', 'HOLD': '#ff4136'}.get(state, '#767676')))
        painter.drawText(text_box, QtCore.Qt.AlignTop | QtCore.Qt.AlignRight, state)
        painter.setPen(QtGui.QColor('#f5f5f5'))
        if self.angles is None:
            label = '자세 미수신'
        elif not self.display_live:
            label = '수신 대기 · 표시 유지'
        else:
            roll, pitch = self.display_angles or self.angles
            yaw = self.display_yaw if self.display_yaw is not None else self.yaw
            label = f'R {roll:+6.1f}°   P {pitch:+6.1f}°' + (f'   Y {yaw % 360.:5.1f}°' if yaw is not None else '')
        painter.drawText(text_box, QtCore.Qt.AlignBottom | QtCore.Qt.AlignHCenter, label)


class StationStatusPanel(QtWidgets.QFrame):
    rtl_requested = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setProperty('role', 'panel')
        self.setMinimumHeight(244)
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(8,6,8,6);layout.setSpacing(4)
        header=QtWidgets.QHBoxLayout()
        self.title=QtWidgets.QLabel('기체 · MAVLink');self.title.setObjectName('stationStatusTitle')
        header.addWidget(self.title,1)
        self.rtl_button=QtWidgets.QPushButton('RTL · 복귀');self.rtl_button.setObjectName('rtlButton')
        self.rtl_button.setAccessibleName('RTL 복귀 요청')
        self.rtl_button.clicked.connect(self.rtl_requested.emit)
        header.addWidget(self.rtl_button);layout.addLayout(header)
        self.rtl_detail=QtWidgets.QLabel();self.rtl_detail.setTextFormat(QtCore.Qt.PlainText)
        self.rtl_detail.setProperty('role','muted');self.rtl_detail.setWordWrap(True)
        layout.addWidget(self.rtl_detail)
        self.set_rtl_state(False,'FC 연결 · HOME 확인 대기')
        from .airframe_status_ui import AirframeStatusWidget
        self.content_splitter=QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.content_splitter.setChildrenCollapsible(False)
        self.content_splitter.setHandleWidth(6)
        layout.addWidget(self.content_splitter,1)
        self.instruments=QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.instruments.setChildrenCollapsible(False)
        self.instruments.setHandleWidth(6)
        self.horizon=AttitudeIndicator()
        self.horizon.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        self.instruments.addWidget(self.horizon)
        self.airframe=AirframeStatusWidget(self)
        self.instruments.addWidget(self.airframe)
        self.instruments.setStretchFactor(0,2);self.instruments.setStretchFactor(1,3)
        self.instruments.setMinimumHeight(160)
        self.content_splitter.addWidget(self.instruments)

        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumHeight(100)
        body=QtWidgets.QWidget();body.setObjectName('stationStatusBody')
        grid=QtWidgets.QGridLayout(body)
        grid.setContentsMargins(0,0,0,0);grid.setHorizontalSpacing(0);grid.setVerticalSpacing(2)
        self.values={}
        self._observations={}
        self._numeric_display={}
        self._numeric_sources={}
        self._connection_window=StatusWindow()
        self._source=None
        self._transport=None
        self._execution=False
        rows=[(('mode','모드'),('armed','ARM')), (('battery','배터리'),('gps','GPS')),
              (('speed','지상 속도'),('motors','모터 / ESC')),
              (('system','FC 상태'),('airframe','FC 보고 기종')),
              (('fc','MAVLink'),('radio','RF 수신 / 점검')), (('pi','Pi 중계'),('usb','FC 포트')),
              (('attitude','자세 R/P/Y'),), (('position','위치 N/E/D'),),
              (('velocity','속도 N/E/D'),), (('estimate','위치 추정'),)]
        for row, pairs in enumerate(rows):
            for column,(key,label) in enumerate(pairs):
                name=QtWidgets.QLabel(label);name.setProperty('role','muted')
                name.setProperty('statusName',True)
                value=QtWidgets.QLabel('—');value.setTextFormat(QtCore.Qt.PlainText)
                value.setProperty('role','statusValue')
                value.setProperty('numeric',key in NUMERIC_KEYS)
                value.setWordWrap(True);value.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
                value.setAccessibleName(label);self.values[key]=value
                for widget in (name,value):
                    widget.setProperty('statusBand','even' if row%2==0 else 'odd')
                    widget.setAlignment(QtCore.Qt.AlignLeft|QtCore.Qt.AlignVCenter)
                name.setProperty('secondColumn',column==1)
                grid.addWidget(name,row,column*2)
                grid.addWidget(value,row,column*2+1,1,3 if len(pairs)==1 else 1)
            grid.setRowStretch(row,1)
        grid.setColumnStretch(1,1);grid.setColumnStretch(3,1)
        self.scroll.setWidget(body);self.content_splitter.addWidget(self.scroll)

        self.home_metrics=QtWidgets.QWidget()
        home_grid=QtWidgets.QGridLayout(self.home_metrics)
        home_grid.setContentsMargins(0,4,0,0);home_grid.setHorizontalSpacing(8);home_grid.setVerticalSpacing(0)
        for column,(key,label) in enumerate((('home_distance','HOME 수평거리'),('home_altitude','HOME 상대고도'))):
            name=QtWidgets.QLabel(label);name.setProperty('role','muted')
            name.setProperty('statusName',True)
            value=QtWidgets.QLabel('—');value.setTextFormat(QtCore.Qt.PlainText)
            value.setProperty('role','homeValue');value.setWordWrap(True)
            value.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
            value.setAccessibleName(label);self.values[key]=value
            for widget in (name,value):
                widget.setProperty('homeColumn','distance' if column==0 else 'altitude')
                widget.setAlignment(QtCore.Qt.AlignLeft|QtCore.Qt.AlignVCenter)
            home_grid.addWidget(name,0,column);home_grid.addWidget(value,1,column)
            home_grid.setColumnStretch(column,1)
        self.home_metrics.setToolTip('HOME 수평거리: 홈에서 현재 위치까지의 수평 직선거리 (누적 이동거리 아님).\nHOME 상대고도: FC 홈 고도 기준, 위가 +. 카메라 원점과 별개.')
        self.home_metrics.setMinimumHeight(80)
        self.content_splitter.addWidget(self.home_metrics)
        for index, stretch in enumerate((4,4,1)):
            self.content_splitter.setStretchFactor(index,stretch)
        self.content_splitter.setSizes([240,240,90])
        self._display_font_size=None

    def resizeEvent(self,event):
        # Resize-only typography; the existing 5 Hz status update stays unchanged.
        size=max(14,min(23,int(min(self.width()/45.,self.height()/45.))))
        if size!=self._display_font_size:
            self._display_font_size=size
            padding=3 if size>=18 else 2
            self.setStyleSheet(
                'QWidget#stationStatusBody { background:#26292d; } '
                f'QLabel#stationStatusTitle {{ background:transparent; color:#aaaaaa; padding:6px 2px; font-size:{size}px; '
                'font-weight:600; border-bottom:1px solid #45484d; } '
                f'QLabel[statusName="true"] {{ color:#aaaaaa; font-size:{max(13,round(size*.9))}px; font-weight:600; }} '
                f'QLabel[role="statusValue"] {{ color:#f5f5f5; font-size:{size}px; font-weight:500; }} '
                f'QLabel[role="statusValue"][numeric="true"] {{ font-family:"{NUMBER_FONT}"; }} '
                f'QLabel[statusBand] {{ padding:{padding}px 8px; }} '
                'QLabel[statusBand="even"] { background:#2a2d31; } '
                'QLabel[statusBand="odd"] { background:#26292d; } '
                'QLabel[secondColumn="true"] { border-left:6px solid #1e2124; } '
                'QLabel[homeColumn="distance"] { background:#2a2d31; padding:4px 10px; } '
                'QLabel[homeColumn="altitude"] { background:#2f3236; padding:4px 10px; } '
                f'QLabel[role="homeValue"] {{ color:#f5f5f5; font-family:"{NUMBER_FONT}"; font-size:{size*2+4}px; font-weight:400; }} '
                'QLabel[observationHeld="true"] { color:#8d8d8d; } '
                'QPushButton#rtlButton { color:#ff4136; border:1px solid #ff4136; } '
                'QPushButton#rtlButton:hover { background:rgba(255,65,54,0.12); } '
                'QPushButton#rtlButton:disabled { color:#767676; border-color:#34373b; background:transparent; }')
        super().resizeEvent(event)

    def set_rtl_state(self, enabled, detail):
        self.rtl_button.setEnabled(enabled is True)
        self.rtl_detail.setText(str(detail)[:240])
        self.rtl_button.setToolTip('FC 설정에 따른 복귀를 요청합니다. 모터 정지 버튼이 아닙니다.\n'+str(detail)[:240])

    def update_status(self, packet, received_at, *, radio=None, execution=False, detail=''):
        values,tooltip=status_values(packet,received_at,radio=radio,execution=execution)
        raw_values = dict(values)
        p = packet if isinstance(packet, dict) else {}
        transport = p.get('transport')
        source = display_source(p)
        if (execution != self._execution or source and self._source and source != self._source):
            self._observations.clear()
            self._numeric_display.clear()
            self._numeric_sources.clear()
            self._connection_window.clear()
            self.horizon.clear()
            self.airframe.clear_history()
            self._source = None
        self._execution=execution
        if source:
            self._source = source
            self._transport = transport
        connection_display = {} if execution else self._connection_display(packet, received_at, raw_values)
        self.horizon.update_observation(packet,received_at,not execution and values['attitude']!='—')
        self.airframe.update_status(None if execution else packet,received_at,live=False if execution else None)
        if not execution:
            self._show_observations(values,packet,received_at)
        tooltips = dict(values)
        if not execution:
            self._interpolate_values(values,raw_values,packet,received_at)
        for key,label in self.values.items():
            # Numbers remain continuous; link labels summarize 10-second windows.
            # Source age/history stays in tooltips, never disguised as a live fix.
            link = key in connection_display
            value = connection_display[key]['text'] if link else values[key]
            held = (connection_display[key].get('held', False) if link else
                    (raw_values[key] == '—' and value != '—' or '이전' in value))
            text = re.sub(r'\s*·?\s*\d+(?:\.\d+)?초 전', '', value)
            text = re.sub(r'\s+\d+(?:\.\d+)?초', '', text)
            text = text.replace('이전 · ', '').replace(' · 이전', '').removeprefix('이전 ')
            if key == 'gps' and raw_values[key] == '—':
                elapsed = time.monotonic()-received_at if raw_values['fc'].startswith('연결') else math.inf
                text = _missing_gps_text(p, elapsed, held) + ' · 위성 — · HDOP —'
            if held and key == 'battery':
                text = '마지막 보고 · '+text.removeprefix('FC 보고 · ')
            if held and key in ('armed', 'mode', 'system'):
                text = '미확인'
            if label.text()!=text: label.setText(text)
            if label.property('observationHeld') != held:
                label.setProperty('observationHeld', held)
                label.style().unpolish(label);label.style().polish(label)
            hint = ('10초 구간 수신 이력 · 현재 미확인\n' if link and held else
                    '10초 구간 수신 점검 · 구간 내 응답 1회 이상 집계\n' if link else
                    '추정값 · 마지막 보고\n' if value.startswith('EST · ') else
                    '유지값 · 마지막 보고\n' if held else '')
            # 표시 문자가 같아도 수신 경과 시간 등 도움말은 달라질 수 있다.
            tip = hint + tooltips[key]
            if label.toolTip() != tip:
                label.setToolTip(tip)
        self.title.setText('기체 · 실행기 RF 상태' if execution else
                          '기체 · MAVLink / '+('SSH' if self._transport=='ssh' else 'RF')
                          +(' · 조회 종료 대기' if '종료 대기' in detail else ''))
        tip = '<qt>'+html.escape(tooltip+('\n'+detail if detail else '')).replace('\n','<br>')+'</qt>'
        if self.toolTip() != tip:
            self.setToolTip(tip)
        return raw_values

    def _connection_display(self, packet, received_at, raw):
        now = time.monotonic()
        p = packet if isinstance(packet, dict) and _number(received_at) and 0 <= now-received_at <= 5. else {}
        rf = p.get('transport') == 'telemetry'
        proof = bool(p) and rf_reply_current(p, now-received_at)
        bridge_failed = p.get('remote_bridge_state') == 'fail'
        port_failed = p.get('fc_port_state') == 'fail'
        states = {}
        for key, ok, failed, normal, waiting in (
            ('pi', proof if rf else p.get('ssh_state') == 'pass',
             bridge_failed if rf else p.get('ssh_state') == 'fail', '정상 · 중계 응답', '수신 대기'),
            ('usb', p.get('fc_port_state') in ('pass','skip') and (not rf or proof),
             port_failed, '정상 · 인식', '미확인'),
            ('fc', raw['fc'].startswith('연결'), bridge_failed or port_failed, '정상 · FC 수신', '수신 대기'),
            ('radio', proof, bridge_failed, '정상 · RF 수신', 'RF 수신 대기')):
            state = 'fault' if failed else 'ok' if ok else 'unknown'
            states[key] = dict(state=state, text='수신 오류' if failed else normal if ok else waiting,
                               unknown_text=waiting, reason=raw[key])
        ids = p.get('observation_ids')
        ids = ids if isinstance(ids, dict) else {}
        ping = p.get('radio_observation_id', received_at)
        observation_ids = dict(pi=ping if rf else received_at,
                               usb=ids.get('HEARTBEAT', received_at) if rf else received_at,
                               fc=ids.get('HEARTBEAT', received_at), radio=ping)
        shown = self._connection_window.update(states, now=now, observation_ids=observation_ids)
        # Keep the ten-second count, but do not call an expired reply a live link.
        for key, item in shown.items():
            if item['state'] == 'ok' and states[key]['state'] != 'ok':
                item.update(text='구간 수신 · 현재 미확인', held=True)
        return shown

    def _interpolate_values(self, values, raw, packet, received_at):
        """Only presentation values; predictions never go back into FC/path state.

        Attitude shares the interpolated 3-D orientation. Position/speed Kalman
        predictions are prefixed 'EST'; longer gaps show the held '이전' value.
        """
        from .station_display_filter import KalmanDisplayValue
        p = packet if isinstance(packet, dict) else {}
        now = time.monotonic()
        # Reuse the 3-D orientation and source identity, rather than learning each poll again.
        if self.horizon.display_angles is not None and self.horizon.display_yaw is not None:
            angles = (*self.horizon.display_angles, self.horizon.display_yaw)
            values['attitude'] = ('' if self.horizon.live else '이전 · ')+' / '.join(f'{v:.1f}' for v in angles)+' °'
        specs = {   # key: (source, fields, format, unit, (accel_sigma, meas_sigma, max_rate))
            'position': ('position', ('xyz_m',), '.2f', 'm', POSITION_FILTER),
            'velocity': ('position', ('velocity_m_s',), '.2f', 'm/s', VELOCITY_FILTER),
            'home_distance': ('home_relative', ('horizontal_distance_m',), '.1f', 'm', POSITION_FILTER),
            'home_altitude': ('home_relative', ('altitude_m',), '+.1f', 'm', POSITION_FILTER),
            'speed': ('global_position', ('ground_speed_m_s',), '.1f', 'm/s', VELOCITY_FILTER),
        }
        ids = p.get('observation_ids')
        ids = ids if isinstance(ids, dict) else {}
        home = p.get('home')
        home_reference = ((home.get('latitude_deg'), home.get('longitude_deg'), home.get('altitude_msl_m'))
                          if isinstance(home, dict) else None)
        for key, (source, fields, fmt, unit, tuning) in specs.items():
            item = p.get(source)
            item = item if isinstance(item, dict) else {}
            sample = [item.get(field) for field in fields]
            if len(sample) == 1 and isinstance(sample[0], (list, tuple)):
                sample = list(sample[0])
            age = _measurement_age(p, source)
            fresh = raw[key] != '—' and all(_number(v) for v in sample)
            axes = self._numeric_display.get(key)
            if fresh and _number(age) and _number(received_at) and 0 <= age <= 5.:
                if axes is None:
                    axes = [KalmanDisplayValue(accel_sigma=tuning[0], meas_sigma=tuning[1],
                                               max_rate=tuning[2]) for _ in sample]
                    self._numeric_display[key] = axes
                # 동일 FC 표본을 여러 상태 패킷으로 받아도 한 번만 반영한다.
                kind = ('GLOBAL_POSITION_INT' if source != 'position' else
                        'ODOMETRY' if item.get('reset_counter') is not None else 'LOCAL_POSITION_NED')
                token = ids.get(kind)
                epoch = token[0] if isinstance(token, (list, tuple)) and len(token) == 2 else None
                session = (p.get('_display_reader_session'), epoch, kind, item.get('reset_counter'))
                # HOME 재전송은 무시하되 기준점이 바뀌면 같은 위치 표본도 다시 표시한다.
                if source == 'home_relative':
                    session += (home_reference,)
                previous = self._numeric_sources.get(key)
                if previous is not None and session != previous[0]:
                    for axis in axes:
                        axis.reset()
                if token is None or previous != (session, token):
                    accepted = [axis.observe(value, received_at-age, now=now)
                                for axis, value in zip(axes, sample)]
                    if all(accepted):
                        self._numeric_sources[key] = (session, token)
            if not axes:
                continue
            samples = [axis.sample(now) for axis in axes]
            shown = [item['value'] for item in samples]
            if any(value is None for value in shown):
                continue
            if key in ('speed', 'home_distance'):
                shown[0] = max(0., shown[0])
            text = ' / '.join(format(value, fmt) for value in shown)+' '+unit
            if any(item['state'] == 'held' for item in samples):
                # 예측 종료 후에는 외삽 결과 대신 마지막 원본 보고값을 유지한다.
                previous = self._observations.get(key)
                values[key] = '이전 · ' + previous[0] if previous else '—'
            elif text != raw[key] or any(item['state'] == 'predicted' for item in samples):
                values[key] = 'EST · ' + text
            else:
                values[key] = text

    def _show_observations(self, values, packet, received_at):
        """Keep display-only history; never put it back into monitor/flight data."""
        now=time.monotonic()
        p=packet if isinstance(packet,dict) else {}
        elapsed=now-received_at if _number(received_at) else math.inf
        current=p if 0<=elapsed<=5. else {}
        revoked = _revoked_geography(current)
        local_reset = _local_reference_revoked(current)
        if local_reset:
            revoked += ('position', 'velocity')
        for key in revoked:
            self._observations.pop(key, None)
        # Same frame, but the estimator explicitly rejected horizontal position.
        # Retain the last report as history and discard its extrapolation.
        age = current.get('estimator_age_sec')
        if (not local_reset and current.get('horizontal_valid') is False
                and _number(age) and 0 <= age <= 2.):
            revoked += ('position', 'velocity')
        for key in revoked:
            self._numeric_display.pop(key, None)
            self._numeric_sources.pop(key, None)
        ssh=current.get('ssh_state')
        if ssh is None and current.get('transport')=='ssh' and current.get('fc_port_state') in ('pass','skip'):
            ssh='pass'
        link_results={
            'pi':{'pass':'SSH 응답','fail':'SSH 조회 실패'}.get(ssh),
            'usb':{'pass':'USB 확인','skip':'USB 확인 · 사용 중',
                   'fail':'FC 확인 실패'}.get(current.get('fc_port_state'))}
        proof = rf_reply_current(current, elapsed)
        if current.get('transport') == 'telemetry' and ssh == 'disabled':
            link_results['pi'] = 'RF 중계 응답' if proof else None
        for key,result in link_results.items():
            if result:
                age = current.get('radio_session_age_sec', 0.) if key == 'pi' and proof else 0.
                self._observations[key]=(result,received_at-age)
            else:
                previous=self._observations.get(key)
                if previous and now>=previous[1]:
                    values[key]=f'이전 {previous[0]} · {now-previous[1]:.1f}초 전'
        if proof:
            self._observations['radio']=(f"RF 조회 수신 {current['radio_rx_bytes']} B",
                                         received_at-current.get('radio_session_age_sec', 0.))
        elif not current and self._transport=='telemetry':
            previous=self._observations.get('radio')
            if previous and now>=previous[1]:
                history=f'이전 {previous[0]} · {now-previous[1]:.1f}초 전'
                values['radio']=history+(' · '+values['radio'] if values['radio']!='미점검' else '')
        ages={key:p.get('heartbeat_age_sec') for key in ('system','armed','mode')}
        for key,source in (('battery','battery'),('attitude','attitude'),
                           ('position','position'),('velocity','position'),('gps','gps'),
                           ('home_distance','home_relative'),('home_altitude','home_relative'),
                           ('speed','global_position')):
            ages[key] = _measurement_age(p, source)
        for key,age in ages.items():
            if values[key]!='—' and _number(age) and age>=0 and 0<=elapsed<=5.:
                self._observations[key]=(values[key],received_at-age)
            previous=self._observations.get(key)
            if previous and 0<=now-previous[1]:
                age=now-previous[1]
                if values[key]=='—':
                    values[key]=f'{previous[0]} · 이전 {age:.1f}초 전'
                elif key in ('battery','attitude','position','velocity','gps','speed'):
                    values[key]+=f' · {age:.1f}초 전'
        hb=p.get('heartbeat_age_sec')
        if ((p.get('transport')=='ssh' or proof)
                and p.get('fc_port_state')=='pass'
                and p.get('connected') is True and _number(hb) and hb>=0
                and 0<=elapsed and hb+elapsed<=2.):
            self._observations['heartbeat']=('',received_at-hb)
        previous=self._observations.get('heartbeat')
        if previous and not values['fc'].startswith('연결') and now>=previous[1]:
            recent=f'최근 HB {now-previous[1]:.1f}초 전'
            if ssh=='fail' or current.get('fc_port_state')=='fail':
                values['fc']+=' · '+recent
            else:
                values['fc']=recent+' · 재조회 대기'


class LiveStatusMonitor(QtCore.QObject):
    """One RF reader; a watch yields its port before any queued command."""
    changed=QtCore.pyqtSignal()
    stopped=QtCore.pyqtSignal()

    def __init__(self, parent=None, command=None):
        super().__init__(parent)
        self.command=command
        self.packet=self.received_at=None
        self.detail='FC 조회 대기'
        self.next_poll=0.
        self._buffer=b'';self._pending=None;self._closed=False;self._failed=False
        self._received_current=False
        self._handoff_stopping=False
        self._reader_generation=0
        self.process=QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(lambda:self.process.readAllStandardError())
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.deadline=QtCore.QTimer(self);self.deadline.setSingleShot(True)
        self.deadline.timeout.connect(lambda:self._fail('FC 조회 시간 초과'))
        self.kill_timer=QtCore.QTimer(self);self.kill_timer.setSingleShot(True)
        self.kill_timer.timeout.connect(self.process.kill)
        self.wait_deadline=QtCore.QTimer(self);self.wait_deadline.setSingleShot(True)
        self.wait_deadline.timeout.connect(self._handoff_timeout)

    @property
    def running(self): return self.process.state()!=QtCore.QProcess.NotRunning

    @property
    def pending(self): return self._pending is not None

    @property
    def continuous(self): return bool(self.command and '--watch' in self.command)

    def advance(self, blocked):
        if not self.command or self._closed or blocked or self.running or self.pending or time.monotonic()<self.next_poll:
            return False
        self._buffer=b'';self._failed=False;self._received_current=False;self._handoff_stopping=False
        self.detail='FC 연속 수신 중' if self.continuous else 'FC 순수 수신 조회 중'
        self.deadline.start(10000)
        self._reader_generation+=1
        self.process.start(self.command[0],self.command[1:])
        return True

    def accept(self, packet):
        if (self._closed or self._failed or not isinstance(packet,dict) or packet.get('event')!='fc_status'
                or packet.get('transport') not in ('ssh','telemetry') or type(packet.get('tx_bytes')) is not int
                or packet['tx_bytes']!=0 or packet.get('fc_port_state') not in ('pass','skip','fail','unknown')
                or type(packet.get('rx_bytes')) is not int or not 0<=packet['rx_bytes']<=10**12):
            return
        if packet['transport']=='telemetry' and (type(packet.get('radio_rx_bytes')) is not int
                or not 0<=packet['radio_rx_bytes']<=10**12
                or type(packet.get('radio_session_confirmed')) is not bool
                or packet.get('remote_bridge_state') not in ('ready','closed','fail','unknown')):
            return
        # Local display identity only: the original packet and FC fields stay untouched.
        self.packet=dict(packet, _display_reader_session=f'{id(self)}:{self._reader_generation}')
        self.received_at=time.monotonic();self._received_current=True
        if self.continuous and self.running and not self.pending:
            self.deadline.start(10000)  # Child progress watchdog, not a session limit.
        if self.continuous and self.pending:
            self._stop_for_handoff()
        self.detail=_text(packet.get('detail'));self.changed.emit()

    def feed(self, data):
        if len(self._buffer)+len(data)>65536:
            self._fail('FC 응답이 너무 큽니다');return
        self._buffer+=data
        while b'\n' in self._buffer:
            line,self._buffer=self._buffer.split(b'\n',1)
            try: packet=json.loads(line,parse_constant=lambda _:None)
            except (ValueError,UnicodeDecodeError): continue
            self.accept(packet)

    def _read(self):
        while self.process.bytesAvailable():
            self.feed(bytes(self.process.read(min(4096,self.process.bytesAvailable()))))

    def wait_for_idle(self, callback):
        if self._closed or self.pending or not self.running: return False
        self._pending=callback;self.detail='FC 조회 종료 대기 · 포트 반납 후 진행'
        # Finite legacy queries finish naturally. A watch closes explicitly, and
        # its finished signal (after serial close) alone may dispatch the action.
        self.wait_deadline.start(max(1,self.deadline.remainingTime()))
        if self.continuous and self._received_current:
            self._stop_for_handoff()
        self.changed.emit();return True

    def _stop_for_handoff(self):
        if self._handoff_stopping or not self.running:
            return
        self._handoff_stopping=True
        self.deadline.stop()
        self.wait_deadline.start(3000)
        self.process.terminate()
        self.kill_timer.start(2000)

    def cancel_pending(self):
        self._pending=None;self.wait_deadline.stop()

    def _handoff_timeout(self):
        self.cancel_pending();self.detail='FC 조회 종료 대기 초과 · 다시 요청하세요';self.changed.emit()

    def _fail(self, detail):
        self._failed=True;self.packet=self.received_at=None;self.detail=detail
        self.cancel_pending();self.deadline.stop()
        if self.running: self.process.terminate();self.kill_timer.start(2000)
        self.changed.emit()

    def _error(self, error):
        if error==QtCore.QProcess.FailedToStart:
            self._fail('FC 조회 프로그램 실행 실패');self.next_poll=time.monotonic()+1.;self.stopped.emit()

    def _finished(self, code, status):
        self._read()  # QProcess retains the last JSONL after finished.
        self.deadline.stop();self.kill_timer.stop();self.wait_deadline.stop()
        callback=self._pending;self._pending=None
        normal=code==0 and status==QtCore.QProcess.NormalExit and not self._failed and self._received_current
        if not normal:
            # Preserve only this query's explicit failure, never stale successful
            # measurements, so a local serial error remains visible after exit.
            if not (self._received_current and isinstance(self.packet,dict)
                    and self.packet.get('fc_port_state')=='fail'):
                self.packet=self.received_at=None
            self.detail='FC 조회 종료 오류 · 재조회 대기'
        self.next_poll=time.monotonic()+1.
        self.changed.emit();self.stopped.emit()
        if normal and not self._closed and callback is not None: callback()

    def close(self):
        self._closed=True;self.cancel_pending();self.deadline.stop()
        if self.running: self.process.terminate();self.kill_timer.start(2000)

    def shutdown_after_event_loop(self):
        self.close()
        if self.running and not self.process.waitForFinished(2000):
            self.process.kill();self.process.waitForFinished(1000)
