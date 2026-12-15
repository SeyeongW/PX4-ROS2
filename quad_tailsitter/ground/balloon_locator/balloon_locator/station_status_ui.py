"""Read-only, bounded FC observations. These values never authorize flight."""
import json
import html
import math
import re
import time

from PyQt5 import QtCore, QtGui, QtWidgets

from .station_display_filter import PREDICTION_HORIZON_SEC, StatusWindow

PREDICTION_HORIZON_TEXT = f'{PREDICTION_HORIZON_SEC:g}초'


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


def status_values(packet, received_at, *, now=None, radio=None, execution=False):
    """Age remote durations with LOCAL receipt time; never compare host clocks."""
    now = time.monotonic() if now is None else now
    elapsed = now-received_at if _number(received_at) else math.inf
    p = packet if isinstance(packet, dict) and 0 <= elapsed <= 5. else {}
    values = {key: '—' for key in ('pi', 'usb', 'fc', 'radio', 'system', 'armed', 'mode',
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
        live = ((p.get('transport') == 'ssh' or _rf_received(p) and p.get('radio_session_confirmed') is True)
                and p.get('fc_port_state') == 'pass'
                and p.get('connected') is True and fresh(p.get('heartbeat_age_sec'), 2.))
        # FC absence/busy/error is independent of reaching the onboard computer.
        ssh = p.get('ssh_state')
        if ssh is None and p.get('transport') == 'ssh' and p.get('fc_port_state') in ('pass', 'skip'):
            ssh = 'pass'  # Older successful remote protocol packets.
        values['pi'] = (f"연결 · SSH {'관리' if rf else '수신'} {elapsed:.1f}초" if ssh == 'pass' else
                        'SSH 조회 실패' if ssh == 'fail' else '수신 대기')
        if rf and ssh == 'disabled':
            values['pi'] = (f'중계 응답 · RF {elapsed:.1f}초' if p.get('radio_session_confirmed') is True else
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
            values['armed'] = 'ARMED' if p.get('armed') is True else 'DISARMED' if p.get('armed') is False else '—'
            values['system'] = _text(p.get('system_status')).removeprefix('MAV_STATE_')
            values['mode'] = _text(p.get('mode'))
            battery = p.get('battery')
            if isinstance(battery, dict) and fresh(battery.get('age_sec'), 5.):
                parts = [f'{battery[k]:.1f} {unit}' for k, unit in (('voltage_v','V'),('current_a','A'))
                         if _number(battery.get(k)) and battery[k] >= 0]
                remaining = battery.get('remaining_pct')
                if _number(remaining) and 0 <= remaining <= 100: parts.append(f'잔량 추정 {remaining:g}%')
                values['battery'] = ('FC 보고 · '+' · '.join(parts)) if parts else '—'
                health = p.get('sensor_health')
                item = (health.get('components') or {}).get('battery') if isinstance(health, dict) else None
                sensor_reported = (isinstance(item, dict) and item.get('present') is True
                                   and item.get('enabled') is True and fresh(health.get('age_sec'), 5.))
                if parts and sensor_reported and item.get('healthy') is False:
                    values['battery'] += ' · 센서 이상'
                elif parts and not (sensor_reported and item.get('healthy') is True):
                    values['battery'] += ' · 센서 미확인'
                detail += '\n배터리는 FC 보고값이며 센서 교정·실물 잔량 검증과 별개입니다.'
                if battery.get('source_message'):
                    detail += '\n배터리 출처: '+str(battery['source_message'])
                    detail += ' · 원본 '+json.dumps(battery.get('raw_fields', {}), ensure_ascii=False)
            attitude = p.get('attitude')
            if isinstance(attitude, dict) and fresh(attitude.get('age_sec'), 1.):
                angles = [attitude.get(k) for k in ('roll_deg','pitch_deg','yaw_deg')]
                if _vector(angles): values['attitude'] = ' / '.join(f'{v:.1f}' for v in angles)+' °'
            position = p.get('position')
            horizontal = p.get('horizontal_valid') is True and fresh(p.get('estimator_age_sec'), 2.)
            values['estimate'] = '수평 추정 유효' if horizontal else '수평 추정 무효 / 미수신'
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
            if isinstance(gps, dict) and fresh(gps.get('age_sec'), 2.):
                parts = [_text(gps.get('fix_name'))]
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
        current = ('RF 중계 실패' if p.get('remote_bridge_state') == 'fail' else
                   f"RF 조회 수신 {p['radio_rx_bytes']} B · {elapsed:.1f}초 전" if _rf_received(p) else 'RF 수신 대기')
        values['radio'] = current + (' · '+values['radio'] if values['radio'] != '미점검' else '')
    return values, detail


# ── Display filter tuning: (process accel sigma, measurement sigma, max rate) ──
ATTITUDE_FILTER = (200., .5, 360.)   # deg/s², deg, deg/s
POSITION_FILTER = (4., .3, 40.)      # m/s², m, m/s
VELOCITY_FILTER = (8., .3, 40.)      # m/s³, m/s, m/s²
# ── 3-D attitude view ──
ATTITUDE_PITCH_OFFSET_DEG = 0.       # extra display pitch; the 90 deg FC mounting is in airframe_status_ui.MESH_TO_BODY
NUMBER_FONT = 'JetBrains Mono'       # fixed-width digits for live values (bundled, loaded by hardware_ui)
NUMERIC_KEYS = ('speed', 'attitude', 'position', 'velocity')   # status rows that are numbers only
ATTITUDE_VIEW_AZIMUTH_DEG = 35.      # chase camera: looking north (heading), rotated right
ATTITUDE_VIEW_ELEVATION_DEG = 22.    # and looking down from above
ATTITUDE_REPAINT_MS = 100            # ~10 Hz repaint while tracking/predicting


def attitude_matrix(roll_deg, pitch_deg, yaw_deg=0.):
    """Body FRD -> local NED rotation for ZYX Euler angles (yaw, pitch, roll)."""
    r, p, y = (math.radians(v) for v in (roll_deg, pitch_deg, yaw_deg))
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return ((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
            (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
            (-sp, cp*sr, cp*cr))


class AttitudeIndicator(QtWidgets.QWidget):
    """Live 3-D airframe attitude from FC roll/pitch (heading-locked chase view) plus numbers.

    A Kalman display filter bridges RF gaps up to the prediction horizon; predicted
    frames are labelled EST. Display only: nothing here feeds flight or path logic.
    """
    STATE_LABELS = {'tracking': 'LIVE', 'predicted': 'EST', 'held': 'HOLD', 'unavailable': 'NO DATA'}

    def __init__(self, parent=None, mesh_dir=None):
        super().__init__(parent)
        from .station_display_filter import KalmanDisplayValue
        tuning = dict(accel_sigma=ATTITUDE_FILTER[0], meas_sigma=ATTITUDE_FILTER[1], max_rate=ATTITUDE_FILTER[2])
        self._filters = (KalmanDisplayValue(angular=True, **tuning), KalmanDisplayValue(**tuning),
                         KalmanDisplayValue(angular=True, **tuning))
        self._sample_key = None
        self.display_angles = None
        self.display_yaw = None
        self.display_state = 'unavailable'
        self.setMinimumSize(200, 150)
        self.setMaximumSize(420, 320)
        self.setAccessibleName('FC 자세 3D')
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
        # Repaint between RF packets so the Kalman prediction moves smoothly.
        self._repaint_timer = QtCore.QTimer(self)
        self._repaint_timer.setInterval(ATTITUDE_REPAINT_MS)
        self._repaint_timer.timeout.connect(self._tick)

    def clear(self):
        self.angles = self.yaw = self.observed_at = self.age_sec = None
        self.display_angles = self.display_yaw = self._sample_key = None
        self.display_state = 'unavailable'
        for axis in self._filters:
            axis.reset()
        self.live = False
        self._status_window.clear()
        self.display_live = False
        self._repaint_timer.stop()
        self.update()

    def _sample_display(self, now):
        samples = [axis.sample(now) for axis in self._filters]
        self.display_angles = (tuple(item['value'] for item in samples[:2])
                               if all(item['value'] is not None for item in samples[:2]) else None)
        self.display_yaw = samples[2]['value']
        self.display_state = samples[0]['state']

    def _tick(self):
        self._sample_display(time.monotonic())
        if self.display_state not in ('tracking', 'predicted'):
            self._repaint_timer.stop()
        self.update()

    def update_observation(self, packet, received_at, live, *, now=None):
        now = time.monotonic() if now is None else now
        item = packet.get('attitude') if isinstance(packet, dict) else None
        self.live = False
        if isinstance(item, dict) and live:
            roll, pitch, age = (item.get(key) for key in ('roll_deg', 'pitch_deg', 'age_sec'))
            if (all(_number(v) for v in (roll, pitch, age, received_at))
                    and abs(roll) <= 180.00001 and abs(pitch) <= 90.00001
                    and age >= 0 and 0 <= now-received_at and age+now-received_at <= 1.):
                # MAVLink float32 radians can round a valid ±pi/2 slightly past 90°.
                self.angles = (max(-180., min(180., roll)), max(-90., min(90., pitch)))
                yaw = item.get('yaw_deg')
                self.yaw = max(-180., min(180., yaw)) if _number(yaw) and abs(yaw) <= 180.00001 else None
                self.observed_at = received_at-age
                self.live = True
                source_stamp = item.get('source_time_boot_ms')
                key = (('boot', source_stamp) if type(source_stamp) is int else
                       ('receipt', self.observed_at))
                if key != self._sample_key:
                    if (self._sample_key is not None and key[0] == self._sample_key[0] == 'boot'
                            and key[1] < self._sample_key[1]):
                        for axis in self._filters:
                            axis.reset()
                    for axis, angle in zip(self._filters, (*self.angles, self.yaw)):
                        if angle is not None:
                            axis.observe(angle, self.observed_at, now=now)
                    self._sample_key = key
        self._sample_display(now)
        self.age_sec = (max(0., now-self.observed_at) if self.observed_at is not None else None)
        state = dict(state='ok' if self.live else 'unknown', text='자세 수신')
        self.display_live = self._status_window.update(
            {'attitude': state}, now=now,
            observation_ids={'attitude': self._sample_key})['attitude']['state'] == 'ok'
        self.setAccessibleDescription(('FC 자세 수신 중' if self.live else '자세 미수신 / 이전 값')
                                      + f' · 표시 전용 칼만 예측 최대 {PREDICTION_HORIZON_TEXT}')
        if self.display_state in ('tracking', 'predicted') and not self._repaint_timer.isActive():
            self._repaint_timer.start()
        self.update()

    def body_to_ned(self):
        """Rotation used for the drawing: displayed roll/pitch, heading locked to the view."""
        roll, pitch = self.display_angles or self.angles or (0., 0.)
        return attitude_matrix(roll, pitch+ATTITUDE_PITCH_OFFSET_DEG, 0.)

    def _project(self, points):
        """NED points -> (screen x, screen y, depth) for a chase camera behind and above."""
        import numpy as np
        az, el = math.radians(ATTITUDE_VIEW_AZIMUTH_DEG), math.radians(ATTITUDE_VIEW_ELEVATION_DEG)
        forward = np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])
        right = np.cross(forward, (0., 0., -1.)); right /= np.linalg.norm(right)
        up = np.cross(right, forward)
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
            for index in order:
                a, b, c = triangles[index]
                shade = int(70+120*light[index])
                painter.setBrush(QtGui.QColor(shade, shade+2, shade+5))
                painter.drawPolygon(QtGui.QPolygonF((QtCore.QPointF(sx[a], sy[a]), QtCore.QPointF(sx[b], sy[b]),
                                                     QtCore.QPointF(sx[c], sy[c]))))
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
        # Same rule as the dimmed overlay: only a confirmed live window shows LIVE/EST/HOLD.
        state = (self.STATE_LABELS.get(self.display_state, 'NO DATA') if self.display_live else
                 'NO DATA' if self.angles is None else 'WAIT')
        painter.setPen(QtGui.QColor({'LIVE': '#f5f5f5', 'EST': '#c9a75a', 'HOLD': '#ff4136'}.get(state, '#767676')))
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
        self.instruments=QtWidgets.QWidget()
        instruments=QtWidgets.QHBoxLayout(self.instruments)
        instruments.setContentsMargins(0,0,0,0);instruments.setSpacing(12)
        self.horizon=AttitudeIndicator()
        self.horizon.setMinimumSize(200,150);self.horizon.setMaximumSize(420,320)
        self.horizon.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Expanding)
        instruments.addWidget(self.horizon,2)
        self.airframe=AirframeStatusWidget(self)
        instruments.addWidget(self.airframe,3)
        self.instruments.setMinimumHeight(160)
        self.instruments.setMaximumHeight(500)
        layout.addWidget(self.instruments,4)

        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumHeight(100)
        body=QtWidgets.QWidget();body.setObjectName('stationStatusBody')
        grid=QtWidgets.QGridLayout(body)
        grid.setContentsMargins(0,0,0,0);grid.setHorizontalSpacing(0);grid.setVerticalSpacing(2)
        self.values={}
        self._observations={}
        self._numeric_display={}
        self._connection_window=StatusWindow()
        self._device=None
        self._transport=None
        self._execution=False
        rows=[(('mode','모드'),('armed','ARM')), (('battery','배터리'),('gps','GPS')),
              (('speed','지상 속도'),('motors','모터 / ESC')), (('system','FC 상태'),),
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
        self.scroll.setWidget(body);layout.addWidget(self.scroll,4)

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
        self.home_metrics.setMinimumHeight(80);self.home_metrics.setMaximumHeight(180)
        layout.addWidget(self.home_metrics,1)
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
        device=packet.get('device') if isinstance(packet,dict) else None
        transport=packet.get('transport') if isinstance(packet,dict) else None
        if (execution != self._execution
                or device and self._device and device != self._device
                or transport and self._transport and transport != self._transport):
            self._observations.clear()
            self._numeric_display.clear()
            self._connection_window.clear()
            self.horizon.clear()
            self.airframe.clear_history()
        self._execution=execution
        if device: self._device=device
        if transport: self._transport=transport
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
            held = not link and (raw_values[key] == '—' and value != '—' or '이전' in value)
            text = re.sub(r'\s*·?\s*\d+(?:\.\d+)?초 전', '', value)
            text = re.sub(r'\s+\d+(?:\.\d+)?초', '', text)
            text = text.replace('이전 · ', '').replace(' · 이전', '').removeprefix('이전 ')
            if key == 'gps' and text == '—':
                text = '미수신 · 위성 — · HDOP —'
            if label.text()!=text: label.setText(text)
            if label.property('observationHeld') != held:
                label.setProperty('observationHeld', held)
                label.style().unpolish(label);label.style().polish(label)
            label.setToolTip(('10초 구간 수신 점검 · 정상 응답 1회 이상이면 정상\n' if link else '')+tooltips[key])
        self.title.setText('기체 · 실행기 RF 상태' if execution else
                          '기체 · MAVLink / '+('SSH' if self._transport=='ssh' else 'RF')
                          +(' · 조회 종료 대기' if '종료 대기' in detail else ''))
        self.setToolTip('<qt>'+html.escape(tooltip+('\n'+detail if detail else '')).replace('\n','<br>')+'</qt>')

    def _connection_display(self, packet, received_at, raw):
        now = time.monotonic()
        p = packet if isinstance(packet, dict) and _number(received_at) and 0 <= now-received_at <= 5. else {}
        rf = p.get('transport') == 'telemetry'
        proof = _rf_received(p) and p.get('radio_session_confirmed') is True
        bridge_failed = p.get('remote_bridge_state') == 'fail'
        port_failed = p.get('fc_port_state') == 'fail'
        states = {}
        for key, ok, failed, normal, waiting in (
            ('pi', proof if rf else p.get('ssh_state') == 'pass',
             bridge_failed if rf else p.get('ssh_state') == 'fail', '정상 · 중계 응답', '수신 대기'),
            ('usb', p.get('fc_port_state') in ('pass','skip'), port_failed, '정상 · 인식', '미확인'),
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
        return self._connection_window.update(states, now=now, observation_ids=observation_ids)

    def _interpolate_values(self, values, raw, packet, received_at):
        """Only presentation values; predictions never go back into FC/path state.

        A Kalman display filter bridges RF gaps up to PREDICTION_HORIZON_SEC; such values
        are prefixed 'EST' and shown dimmed. Longer gaps fall back to the held '이전' value.
        """
        from .station_display_filter import KalmanDisplayValue
        p = packet if isinstance(packet, dict) else {}
        now = time.monotonic()
        specs = {   # key: (source, fields, format, unit, (accel_sigma, meas_sigma, max_rate))
            'attitude': ('attitude', ('roll_deg','pitch_deg','yaw_deg'), '.1f', '°', ATTITUDE_FILTER),
            'position': ('position', ('xyz_m',), '.2f', 'm', POSITION_FILTER),
            'velocity': ('position', ('velocity_m_s',), '.2f', 'm/s', VELOCITY_FILTER),
            'home_distance': ('home_relative', ('horizontal_distance_m',), '.1f', 'm', POSITION_FILTER),
            'home_altitude': ('home_relative', ('altitude_m',), '+.1f', 'm', POSITION_FILTER),
            'speed': ('global_position', ('ground_speed_m_s',), '.1f', 'm/s', VELOCITY_FILTER),
        }
        for key, (source, fields, fmt, unit, tuning) in specs.items():
            item = p.get(source)
            item = item if isinstance(item, dict) else {}
            sample = [item.get(field) for field in fields]
            if len(sample) == 1 and isinstance(sample[0], (list, tuple)):
                sample = list(sample[0])
            age = item.get('age_sec')
            fresh = raw[key] != '—' and all(_number(v) for v in sample)
            if fresh and _number(age) and _number(received_at) and 0 <= age <= 5.:
                axes = self._numeric_display.setdefault(key, [
                    KalmanDisplayValue(angular=key == 'attitude' and index != 1, accel_sigma=tuning[0],
                                       meas_sigma=tuning[1], max_rate=tuning[2])
                    for index in range(len(sample))])
                for axis, value in zip(axes, sample):
                    axis.observe(value, received_at-age, now=now)
            axes = self._numeric_display.get(key)
            if not axes:
                continue
            samples = [axis.sample(now) for axis in axes]
            shown = [item['value'] for item in samples]
            if any(value is None for value in shown):
                continue
            text = ' / '.join(format(value, fmt) for value in shown)+' '+unit
            estimated = any(item['state'] in ('tracking', 'predicted') for item in samples)
            values[key] = text if fresh else ('EST · ' if estimated else '이전 · ')+text

    def _show_observations(self, values, packet, received_at):
        """Keep display-only history; never put it back into monitor/flight data."""
        now=time.monotonic()
        p=packet if isinstance(packet,dict) else {}
        elapsed=now-received_at if _number(received_at) else math.inf
        current=p if 0<=elapsed<=5. else {}
        ssh=current.get('ssh_state')
        if ssh is None and current.get('transport')=='ssh' and current.get('fc_port_state') in ('pass','skip'):
            ssh='pass'
        link_results={
            'pi':{'pass':'SSH 응답','fail':'SSH 조회 실패'}.get(ssh),
            'usb':{'pass':'USB 확인','skip':'USB 확인 · 사용 중',
                   'fail':'FC 확인 실패'}.get(current.get('fc_port_state'))}
        if current.get('transport') == 'telemetry' and ssh == 'disabled':
            link_results['pi'] = 'RF 중계 응답' if current.get('radio_session_confirmed') is True else None
        for key,result in link_results.items():
            if result:
                self._observations[key]=(result,received_at)
            else:
                previous=self._observations.get(key)
                if previous and now>=previous[1]:
                    values[key]=f'이전 {previous[0]} · {now-previous[1]:.1f}초 전'
        if _rf_received(current):
            self._observations['radio']=(f"RF 조회 수신 {current['radio_rx_bytes']} B",received_at)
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
            item=p.get(source)
            ages[key]=item.get('age_sec') if isinstance(item,dict) else None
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
        if ((p.get('transport')=='ssh' or _rf_received(p) and p.get('radio_session_confirmed') is True)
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
        self.packet=dict(packet);self.received_at=time.monotonic();self._received_current=True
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
