"""Cached user airframe drawing and evidence-based, read-only component states."""
from functools import lru_cache
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from .station_display_filter import StatusWindow, display_source
from .station_live_status import battery_notice, rf_reply_current
from .stl_airframe import ASSET_NAMES, _mesh_bounds


COLORS = {'ok': '#4f9a78', 'fault': '#ff4136', 'unknown': '#c9a75a'}
MUTED = '#aaaaaa'
SURFACE = '#26292d'
TEXT = '#f5f5f5'
ROWS = (('fc', 'FC'), ('pi', 'Pi'), ('radio', 'RF'), ('gps', 'GPS'),
        ('battery', '배터리'), ('imu', 'IMU'), ('rc', 'RC'), ('motor_outputs', 'FC 출력'))
# Exploded schematic boxes, not measured physical board positions. In the source
# model battery/ESC/FC/Pi occupy different depths and overlap in the top view.
INTERNAL_BOXES = (('battery', 'BAT'), ('esc', 'ESC'), ('fc', 'FC'),
                  ('pi', 'Pi'), ('radio', 'RF'), ('gps', 'GPS'))
# Source STL axes -> FC body FRD axes (rows: FC body x/forward, y/right, z/down in STL coordinates).
# The FC is mounted pitched 90 deg: in hover it reads level, its yaw (heading) axis is the
# fuselage axis, and the STL nose (+Y) points along FC -z (up). FC +x is the STL -Z side
# (the face that leads when the aircraft pitches over into forward flight).
# Check on the aircraft: roll it right and the right side must go down on screen.
MESH_TO_BODY = ((0., 0., -1.), (1., 0., 0.), (0., -1., 0.))
MESH_NOSE = (0., 1., 0.)   # STL nose / thrust direction
ATTITUDE_MESH_CELLS = 30   # decimation grid for the live 3-D attitude view (higher = finer, slower)
PODS = {f'M{i}': point for i, point in enumerate(
    ((0., 1049., 120.), (120., 1049., 0.), (0., 1049., -120.), (-120., 1049., 0.)), 1)}


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def component_states(packet, received_at, *, now=None):
    """Report received evidence, never infer individual motor health from ARM/PWM."""
    now = time.monotonic() if now is None else now
    states = {key: dict(state='unknown', text='미확인', reason='최신 수신 근거 없음')
              for key in ('fc', 'pi', 'radio', 'gps', 'battery', 'gyro', 'accel', 'mag',
                          'baro', 'imu', 'rc', 'motor_outputs', 'camera', 'esc', *PODS)}
    for key in PODS:
        states[key]['reason'] = '도면 위치와 FC 모터 번호 매핑 미설정 · 개별 ESC 실측 없음'
    states['camera']['reason'] = '온보드 카메라·HEF 상태 미수신'
    states['esc']['reason'] = 'ESC 실측 상태 미수신 · FC 출력 health와 별개'
    elapsed = now-received_at if _number(now) and _number(received_at) else math.inf
    if not isinstance(packet, dict) or not 0 <= elapsed <= 5.:
        return states
    p = packet

    def set_state(key, state, text, reason):
        states[key] = dict(state=state, text=text, reason=reason)

    def fresh(age, limit):
        return _number(age) and 0 <= age and age+elapsed <= limit

    rf = p.get('transport') == 'telemetry'
    proof = rf_reply_current(p, elapsed)
    ssh = p.get('transport') == 'ssh' and p.get('ssh_state') == 'pass'
    if proof:
        set_state('pi', 'ok', '응답', '이번 RF 세션의 Pi 중계 nonce 응답 수신')
        set_state('radio', 'ok', '수신', '확인된 RF 세션에서 데이터 수신 · 무손실 보장 아님')
    elif rf and p.get('remote_bridge_state') == 'fail':
        set_state('radio', 'fault', '실패', '현재 RF 중계 검사 실패 · Pi 전원 고장 판정 아님')
    elif ssh:
        set_state('pi', 'ok', '응답', 'SSH 상태 응답 수신 · RF 확인과 별개')
    if p.get('transport') == 'ssh' and p.get('ssh_state') == 'fail':
        set_state('pi', 'fault', '조회 실패', '현재 SSH 조회 실패 · Pi 하드웨어 고장 판정 아님')
    trusted = proof or ssh
    live = (trusted and p.get('fc_port_state') == 'pass' and p.get('connected') is True
            and fresh(p.get('heartbeat_age_sec'), 2.))
    if live:
        set_state('fc', 'ok', '수신', '선택한 FC의 최신 HEARTBEAT 수신 · 비행 준비 판정 아님')
    elif trusted and p.get('fc_port_state') == 'fail':
        set_state('fc', 'fault', '조회 실패', 'FC 수신/조회 실패 보고 · 포트 고장 원인 미확정')
    if not live:
        return states

    health = p.get('sensor_health')
    gps_disabled = False
    if isinstance(health, dict) and fresh(health.get('age_sec'), 5.):
        items = health.get('components')
        if isinstance(items, dict):
            for key in ('gyro', 'accel', 'mag', 'baro', 'gps', 'rc', 'battery', 'motor_outputs'):
                item = items.get(key)
                if not isinstance(item, dict):
                    continue
                if item.get('present') is False or item.get('enabled') is False:
                    set_state(key, 'unknown', '미확인' if item.get('present') is False else '비활성',
                              'FC SYS_STATUS: 존재 비트 미보고 또는 비활성 · 물리 단선 판정 아님')
                    gps_disabled = gps_disabled or key == 'gps'
                    continue
                if item.get('present') is not True or item.get('enabled') is not True:
                    continue
                if item.get('healthy') is False:
                    set_state(key, 'fault', '이상', 'FC SYS_STATUS: 활성 부품의 health 비트 이상')
                elif item.get('healthy') is True:
                    set_state(key, 'ok', '정상', 'FC SYS_STATUS: 감지·활성·health 정상 보고')
    battery = p.get('battery')
    notice = battery_notice(p, elapsed)
    if notice and (notice[0] == 'fault' or states['battery']['state'] != 'fault'):
        set_state('battery', *notice, '주 배터리 BATTERY_STATUS · '+notice[1])
    elif states['battery']['state'] == 'ok':
        if 'battery' not in p:
            set_state('battery', 'ok', '센서 정상', 'SYS_STATUS 센서 보고만 수신')
        elif not isinstance(battery, dict) or not fresh(battery.get('age_sec'), 5.):
            set_state('battery', 'unknown', '미확인', '최신 배터리 수치 미수신')
        elif not ((_number(battery.get('voltage_v')) and battery['voltage_v'] >= 0)
                  or _number(battery.get('current_a'))
                  or (_number(battery.get('remaining_pct')) and 0 <= battery['remaining_pct'] <= 100)):
            set_state('battery', 'unknown', '미측정', '배터리 전압·전류·잔량 미제공')
        else:
            set_state('battery', 'ok', '센서 정상', 'SYS_STATUS 센서 정상 · 배터리 수치 수신')
    imu = [states[key]['state'] for key in ('gyro', 'accel')]
    if 'fault' in imu:
        set_state('imu', 'fault', '이상', 'FC 자이로/가속도 중 health 이상 보고')
    elif all(value == 'ok' for value in imu):
        set_state('imu', 'ok', '정상', 'FC 자이로·가속도 health 정상 보고')

    gps = p.get('gps')
    gps_health = states['gps']
    # A healthy GPS device without a position fix is not a valid navigation fix.
    if gps_disabled:
        pass  # Explicit current absent/disabled report takes precedence over a GPS fix.
    elif isinstance(gps, dict) and fresh(gps.get('age_sec'), 2.):
        fix = gps.get('fix_type')
        if type(fix) is int and 0 <= fix < 3:
            set_state('gps', 'fault', 'FIX 없음', '최신 GPS_RAW_INT: 3D 위치 FIX 없음')
        elif gps.get('valid') is True and type(fix) is int and 3 <= fix <= 8:
            if gps_health['state'] != 'fault':
                set_state('gps', 'ok', 'FIX 수신', '최신 GPS 3D 이상 FIX 수신 · 위치 정확도 보장 아님')
        elif gps_health['state'] != 'fault':
            set_state('gps', 'unknown', '미확인', 'GPS 좌표 유효성 미확인')
    elif gps_health['state'] != 'fault':
        set_state('gps', 'unknown', '미확인', '최신 GPS FIX 미수신')
    return states


def _mesh_directory():
    relative = Path('share/balloon_locator/meshes/stl_airframe')
    candidates = [Path(__file__).resolve().parent.parent/'meshes/stl_airframe']
    candidates.extend(Path(prefix)/relative for prefix in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep)
                      if prefix)
    candidates.append(Path(sys.prefix)/relative)
    return next((p for p in candidates if all((p/(name+'.stl')).is_file() for name in ASSET_NAMES)), candidates[0])


def _load_faces(directory):
    """All airframe triangles (N, 3, 3) in source STL millimetres."""
    dtype = np.dtype([('normal', '<f4', (3,)), ('v', '<f4', (3, 3)), ('attribute', '<u2')])
    parts = []
    for name in ASSET_NAMES:
        path = Path(directory)/(name+'.stl')
        _mesh_bounds(path, [0., 0., 0.], 1.)  # Reuse the existing binary/finite validation.
        parts.append(np.frombuffer(path.read_bytes()[84:], dtype=dtype)['v'].astype(float))
    return np.concatenate(parts)


@lru_cache(maxsize=2)
def attitude_mesh(directory, cells=ATTITUDE_MESH_CELLS):
    """Decimated airframe for the live 3-D attitude view, in FC body FRD axes.

    Vertex clustering on a cells^3 grid keeps the silhouette while cutting the
    ~85k source triangles to a few thousand. Returns (vertices (V,3), triangles (F,3)),
    centred and scaled so the longest side is 1.
    """
    faces = _load_faces(directory)
    points = faces.reshape(-1, 3)
    lo, hi = points.min(axis=0), points.max(axis=0)
    size = float(max(hi-lo))
    cell = size/cells
    index = np.floor((points-lo)/cell).astype(np.int64)
    key = (index[:, 0]*(cells+1)+index[:, 1])*(cells+1)+index[:, 2]
    unique, inverse = np.unique(key, return_inverse=True)
    vertices = np.zeros((len(unique), 3))
    np.add.at(vertices, inverse, points)
    vertices /= np.bincount(inverse)[:, None]
    triangles = inverse.reshape(-1, 3)
    keep = ((triangles[:, 0] != triangles[:, 1]) & (triangles[:, 1] != triangles[:, 2])
            & (triangles[:, 0] != triangles[:, 2]))
    triangles = np.unique(np.sort(triangles[keep], axis=1), axis=0)
    vertices = (vertices-(lo+hi)*.5)/size
    return vertices @ np.asarray(MESH_TO_BODY, float).T, triangles


@lru_cache(maxsize=2)
def _render_airframe(directory):
    """One fixed orthographic raster per asset directory, shared across widgets."""
    faces = _load_faces(directory)
    # Fixed upper oblique view: 40 degrees from the source +Y nose/top axis,
    # azimuth 45 degrees. All four pods stay separate; this is not FC attitude.
    tilt, diagonal = math.radians(40.), math.sqrt(.5)
    right = np.array([diagonal, 0., -diagonal])
    up = np.array([-math.cos(tilt)*diagonal, math.sin(tilt), -math.cos(tilt)*diagonal])
    depth = np.array([math.sin(tilt)*diagonal, math.cos(tilt), math.sin(tilt)*diagonal])
    projection = np.stack((right, -up), axis=1)
    xy = faces @ projection
    lo, hi = xy.min(axis=(0, 1)), xy.max(axis=(0, 1))
    scale = 440./float(max(hi-lo))
    offset = np.array([256., 256.])-(lo+hi)*.5*scale
    xy = xy*scale+offset
    normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(lengths, 1.e-12)[:, None]
    light = np.abs(normals @ np.array([.3, -.5, .81]))
    image = QtGui.QImage(512, 512, QtGui.QImage.Format_ARGB32_Premultiplied)
    image.fill(QtCore.Qt.transparent)
    painter = QtGui.QPainter(image)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtCore.Qt.NoPen)
    # Reuse the 86 possible grey brushes and convert a triangle to native floats in one pass.
    brushes = {v: QtGui.QBrush(QtGui.QColor(v, v+2, v+4)) for v in range(65, 151)}
    shades = (65+85*light).astype(int)
    for index in np.argsort(faces.mean(axis=1) @ depth):
        painter.setBrush(brushes[shades[index]])
        painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*point) for point in xy[index].tolist()]))
    painter.end()
    anchors = {name: tuple(np.asarray(point) @ projection*scale+offset) for name, point in PODS.items()}
    return image, anchors


class AirframeStatusWidget(QtWidgets.QWidget):
    """Fixed user STL view; existing station refresh calls update_status."""
    def __init__(self, parent=None, mesh_dir=None):
        super().__init__(parent)
        self.setMinimumSize(250, 160)
        self.setAccessibleName('기체 도면과 부품 수신 상태')
        self.states = component_states(None, None)
        self._status_window = StatusWindow()
        self._source = self._last_update = None
        self.image, self.anchors, self.mesh_error = None, {}, None
        try:
            self.image, self.anchors = _render_airframe(str(mesh_dir or _mesh_directory()))
        except (OSError, ValueError) as error:
            self.mesh_error = str(error)
        self.update_status(None, None)

    def sizeHint(self):
        return QtCore.QSize(280, 210)

    def clear_history(self):
        self._status_window.clear()
        self._source = self._last_update = None

    def update_status(self, packet, received_at, live=None, *, now=None):
        now = time.monotonic() if now is None else now
        p = packet if isinstance(packet, dict) and live is not False else {}
        source = display_source(p)
        if (live is False or not _number(now)
                or self._last_update is not None and now < self._last_update
                or source and self._source is not None and source != self._source
                or _number(received_at) and received_at > now):
            self.clear_history()
        if source:
            self._source = source
        self._last_update = now
        states = component_states(p, received_at, now=now)
        elapsed = now-received_at if _number(received_at) and _number(now) else math.inf
        fresh_packet = 0 <= elapsed <= 5.
        explicit_failure = fresh_packet and (p.get('remote_bridge_state') == 'fail'
                                             or p.get('fc_port_state') == 'fail'
                                             or p.get('ssh_state') == 'fail')
        # A timeout is an unknown sample within this display window. Explicit
        # failures revoke old success immediately, without changing raw gates.
        invalidate = {key for key, item in states.items()
                      if explicit_failure and item['state'] == 'unknown'}
        if fresh_packet and (battery_notice(p, elapsed) or
                             states['fc']['state'] == 'ok' and 'battery' in p
                             and states['battery']['state'] == 'unknown'):
            invalidate.add('battery')
        health = p.get('sensor_health') or {}
        health = health if isinstance(health, dict) else {}
        health_age = health.get('age_sec')
        items = health.get('components') or {}
        items = items if isinstance(items, dict) else {}
        gps = p.get('gps')
        relative = p.get('home_relative')
        gps_rejected = fresh_packet and (
            isinstance(relative, dict) and relative.get('reason') == 'fc_restart_unconfirmed'
            or isinstance(gps, dict) and _number(gps.get('age_sec')) and 0 <= gps['age_sec'] <= 2.-elapsed
            and (gps.get('valid') is False or type(gps.get('fix_type')) is not int
                 or not 3 <= gps['fix_type'] <= 8))
        gps_health_revoked = False
        for key in states:
            component_keys = ('gyro', 'accel') if key == 'imu' else (key,)
            disabled = (fresh_packet and _number(health_age) and 0 <= health_age+elapsed <= 5.
                        and any(isinstance(items.get(k), dict)
                                and (items[k].get('present') is False or items[k].get('enabled') is False)
                                for k in component_keys))
            reported_fault = (fresh_packet and _number(health_age) and 0 <= health_age+elapsed <= 5.
                              and any(isinstance(items.get(k), dict)
                                      and items[k].get('present') is True
                                      and items[k].get('enabled') is True
                                      and items[k].get('healthy') is False for k in component_keys))
            if key == 'gps':
                gps_health_revoked = disabled or (reported_fault and not gps_rejected)
            revoked = disabled or reported_fault or (key == 'gps' and gps_rejected)
            if revoked:
                invalidate.add(key)
        # Source tokens are equality-only IDs, never clocks shared across hosts.
        # A repackaged SYS_STATUS must not count again in the next display window.
        raw_ids = p.get('observation_ids')
        raw_ids = raw_ids if isinstance(raw_ids, dict) else {}
        observation_ids = {key: ('receipt', received_at) for key in states}
        # Negative sensor-health evidence has its own source; healthy SYS_STATUS
        # updates alone must never count as another positive GPS fix.
        sources = dict(fc='HEARTBEAT', gps='SYS_STATUS' if gps_health_revoked else 'GPS_RAW_INT',
                       **dict.fromkeys(('battery', 'gyro', 'accel', 'mag', 'baro',
                                        'imu', 'rc', 'motor_outputs'), 'SYS_STATUS'))
        for key, kind in sources.items():
            if kind in raw_ids:
                observation_ids[key] = (kind, raw_ids[kind])
        if 'BATTERY_STATUS' in raw_ids and 'battery' in invalidate:
            observation_ids['battery'] = ('BATTERY_STATUS', raw_ids['BATTERY_STATUS'])
        if p.get('transport') == 'telemetry' and 'radio_observation_id' in p:
            for key in ('pi', 'radio'):
                observation_ids[key] = ('RF', p['radio_observation_id'])
        self.states = self._status_window.update(states, now=now, invalidate=invalidate,
                                                 observation_ids=observation_ids)
        # The previous window can contain valid samples while the current link is silent.
        for key, item in self.states.items():
            if item['state'] == 'ok' and states[key]['state'] == 'unknown':
                item.update(held=True, text='구간 수신', reason='10초 구간 수신 이력 · 현재 미확인')
        lines = [f'{label}: {self.states[key]["text"]} — {self.states[key]["reason"]}' for key, label in ROWS]
        lines += [f'{key}: {self.states[key]["text"]} — {self.states[key]["reason"]}'
                  for key in ('gyro', 'accel', 'mag', 'baro', 'camera', 'esc')]
        lines += ['M1–M4는 STL 도면 위치이며 FC 모터 번호와 아직 매핑되지 않았습니다.',
                  '표시 상태는 10초 구간의 유효 수신을 집계하며, 명시 이상·비활성은 즉시 반영합니다.',
                  'FC 출력 health는 개별 모터 연결/RPM 실측이 아닙니다.',
                  '기수(+Y) 상단 축에서 40° 기울여 내려다본 고정 상부 사선 도면입니다.',
                  'BAT=배터리 · ESC=전자변속기 · FC=비행제어기 · Pi=온보드 컴퓨터 · RF=텔레메트리.',
                  '내부 6개 박스는 투시 배치 개략도이며 실물 위치·크기를 나타내지 않습니다.']
        if self.mesh_error:
            lines.append('도면 없음: '+self.mesh_error)
        detail = '\n'.join(lines)
        if detail != self.toolTip():
            self.setToolTip(detail)
            self.setAccessibleDescription(detail)
            self.update()

    def _color(self, key):
        item = self.states[key]
        return QtGui.QColor(COLORS['unknown' if item.get('held') else item['state']])

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor(SURFACE))
        text_size = max(11, min(24, round(self.width()/28.), int((self.height()-40)/10.5)))
        footer_size = max(10, min(16, round(text_size*.8)))
        font = painter.font()
        font.setPixelSize(text_size)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(TEXT))
        painter.drawText(QtCore.QRectF(8, 0, self.width()*.6-8, text_size+10),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, '기체 · 상부 사선')
        painter.setPen(QtGui.QColor(MUTED))
        painter.drawText(QtCore.QRectF(self.width()*.6, 0, self.width()*.4-8, text_size+10),
                         QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, '내부 배치 개략')
        # Keep the cached drawing beside its rows when the parent grows vertically.
        content_top = text_size+11
        footer_space = 2*footer_size+16
        content_height = min(self.height()-content_top-footer_space,
                             max(128., self.width()*.53-4.))
        diagram = QtCore.QRectF(4., content_top, self.width()*.53-4., content_height)
        side = min(diagram.width(), diagram.height())
        image_rect = QtCore.QRectF(diagram.center().x()-side/2., diagram.center().y()-side/2., side, side)
        if self.image is not None:
            painter.drawImage(image_rect, self.image)
            painter.fillRect(QtCore.QRectF(image_rect.left()+side*.35, image_rect.top()+side*.29,
                                          side*.30, side*.43), QtGui.QColor(38, 41, 45, 210))
            box_font = painter.font()
            box_font.setPixelSize(max(6, min(text_size, round(side*.04))))
            painter.setFont(box_font)
            for index, (key, label) in enumerate(INTERNAL_BOXES):
                box = QtCore.QRectF(image_rect.left()+side*(.36+.15*(index % 2)),
                                   image_rect.top()+side*(.32+.14*(index//2)), side*.13, side*.105)
                color = self._color(key)
                painter.setPen(QtGui.QPen(color, max(1., text_size*.07)))
                painter.setBrush(QtGui.QColor(color.red(), color.green(), color.blue(), 65))
                painter.drawRect(box)
                painter.setPen(QtGui.QColor(TEXT))
                painter.drawText(box, QtCore.Qt.AlignCenter, label)
            for key, (x, y) in self.anchors.items():
                point = QtCore.QPointF(image_rect.left()+x/512.*side, image_rect.top()+y/512.*side)
                color = self._color(key)
                painter.setPen(QtGui.QPen(color, max(1.5, text_size*.12)))
                painter.setBrush(QtGui.QColor(SURFACE))
                radius = max(7., side*.052)
                painter.drawEllipse(point, radius, radius)
                pod_font = painter.font()
                pod_font.setPixelSize(max(8, min(text_size, round(radius*1.15))))
                painter.setFont(pod_font)
                painter.drawText(QtCore.QRectF(point.x()-radius, point.y()-radius, 2*radius, 2*radius),
                                 QtCore.Qt.AlignCenter, key)
            painter.setFont(font)
        else:
            painter.drawText(diagram, QtCore.Qt.AlignCenter, '도면 없음')
        row_x = int(self.width()*.54)
        step = min(max(16., text_size*1.65), content_height/len(ROWS))
        metrics = painter.fontMetrics()
        label_x = row_x+max(10, text_size*.9)
        column_gap = max(6., text_size*.5)
        value_x = label_x+max(metrics.horizontalAdvance(label) for _, label in ROWS)+column_gap
        for index, (key, label) in enumerate(ROWS):
            item = self.states[key]
            row = QtCore.QRectF(row_x-4., content_top+index*step, self.width()-row_x-2., step)
            painter.fillRect(row, QtGui.QColor('#2c3b48' if index % 2 == 0 else SURFACE))
            y = row.center().y()
            painter.setBrush(self._color(key))
            painter.setPen(QtCore.Qt.NoPen)
            radius = max(2.5, text_size*.2)
            painter.drawEllipse(QtCore.QPointF(row_x+3., y), radius, radius)
            painter.setPen(QtGui.QColor(TEXT))
            label_rect = QtCore.QRectF(label_x, row.top(), value_x-label_x-column_gap, step)
            painter.drawText(label_rect, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, label)
            painter.setPen(self._color(key))
            value_rect = QtCore.QRectF(value_x, row.top(), max(0., self.width()-value_x-8), step)
            value = metrics.elidedText(item['text'], QtCore.Qt.ElideRight, int(value_rect.width()))
            painter.drawText(value_rect, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, value)
        font.setPixelSize(footer_size)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(MUTED))
        footer_y = int(min(self.height()-footer_size-13, content_top+content_height+footer_size+3))
        painter.drawText(7, footer_y, 'M1–M4 · FC 모터 번호 매핑 미설정')
        painter.setPen(QtGui.QColor(COLORS['unknown']))
        painter.drawText(7, footer_y+footer_size+3, '카메라·HEF 미확인')
        for index, (state, text) in enumerate((('ok', '정상'), ('fault', '이상'), ('unknown', '미확인'))):
            painter.setPen(QtGui.QColor(COLORS[state]))
            painter.drawText(int(self.width()-footer_size*(10.8-index*3.4)),
                             footer_y+footer_size+3, text)
