"""One Qt layout for sensor simulation, USB and Ethernet observation.

Aircraft execution is opt-in through a separate Pi process and FC checks.
Ethernet buttons request coordinate broadcast approval/cancellation only.
"""
import argparse
from collections import deque
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

from PyQt5 import QtCore, QtGui, QtWidgets
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection2DArray

from jol_perception.experiment_ui import Dashboard, ExperimentNode, finite, number, path_canvas, source_age, vector
from .camera_display import (
    camera_dashboard, camera_node, coordinate_status_text, current_frame, image_stamp, valid_image_layout,
)
from .station_live_status import RF_REPLY_MAX_AGE_SEC, rf_reply_current
from .station_preflight import airframe_issue, video_age_issue
from .station_video_recorder import StationVideoRecorder


USB_ACTIONS = {'static_start_acquisition': 'patrol', 'static_abort': 'stop',
               'static_lock': 'lock', 'static_unlock': 'unlock', 'static_preview': 'prepare'}
APP_NAME = 'Hummingbird'   # window / header title
UI_FONT = 'Pretendard'          # bundled in ../fonts (Hangul + Latin UI text)
NUMBER_FONT = 'JetBrains Mono'  # bundled in ../fonts (fixed-width live numbers)
PLOT_FONTS = [UI_FONT, 'Noto Sans CJK KR', 'Noto Sans CJK JP', 'DejaVu Sans']
XYZ_TICKS = 4       # tick labels per axis before a path is set
XYZ_GRID_CELLS = 5  # 3-D path space is a cube of N x N x N grid cells
XYZ_MARGIN = 1.2    # cube side = largest path extent x margin
XYZ_MIN_SIDE_M = 5. # smallest cube side [m]
XYZ_VIEW = (24, -60)  # default 3-D view (elevation, azimuth); double-click restores it
ATTITUDE_OVERLAY_PX = (220, 185)  # initial/minimum size, including the 20px resize grip row
STATUS_STRIP = (('mode', '모드'), ('armed', 'ARM'), ('battery', '배터리'), ('gps', 'GPS'),
                ('radio', 'RF'), ('home_altitude', '고도'), ('speed', '속도'), ('home_distance', 'HOME'))
XYZ_ZOOM = 1.0       # 3-D path box zoom inside its canvas (higher clips markers/labels)
XYZ_OVERSCAN = (.08, 0., 0.)   # 3-D axes extend past the canvas edge: left, bottom, right (fraction)


def _fc_warning(current, checked, *, expect_tailsitter=False):
    """Keep a live FC warning separate from the last RF check."""
    status = current if current is not None else checked
    if status is None:
        return '', ''
    state = status.get('system_status')
    alert = {'MAV_STATE_CRITICAL': '위험', 'MAV_STATE_EMERGENCY': '비상',
             'MAV_STATE_POWEROFF': '전원 종료', 'MAV_STATE_FLIGHT_TERMINATION': '비행 종료'}.get(str(state))
    issue = airframe_issue(status)
    # The legacy executor recognizes multicopters. That does not make one
    # the expected four-rotor tailsitter on the field dashboard.
    mismatch = expect_tailsitter and (not issue or status.get('mavtype') in (
        'MAV_TYPE_VTOL_DUOROTOR', 'MAV_TYPE_VTOL_TAILSITTER_DUOROTOR'))
    if mismatch:
        issue = '기종 불일치 · ' + (issue or '일반 멀티콥터 수신')
    if alert:
        caption = alert
        issue = 'FC ' + alert + (' · ' + issue if issue else '')
    elif mismatch:
        caption = '기종 불일치'
    elif issue:
        caption = '미지원' if '미지원' in issue else '미확인'
    elif checked is not None and any(status.get(k) != checked.get(k) for k in ('firmware', 'mavtype')):
        return '재점검', '점검 후 기체 형식 변경 · 재점검'
    else:
        return '', ''
    return (caption, issue) if current is not None else ('재점검', '점검 당시 ' + issue)


def _font_directory():
    relative = Path('share/balloon_locator/fonts')
    candidates = [Path(__file__).resolve().parent.parent/'fonts']
    candidates.extend(Path(prefix)/relative for prefix in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep)
                      if prefix)
    candidates.append(Path(sys.prefix)/relative)
    return next((path for path in candidates if path.is_dir()), None)


def load_fonts():
    """Register the bundled UI fonts with Qt and matplotlib; missing files fall back to system fonts."""
    directory = _font_directory()
    if directory is None:
        return []
    files = sorted(list(directory.glob('*.otf')) + list(directory.glob('*.ttf')))
    for path in files:
        QtGui.QFontDatabase.addApplicationFont(str(path))
    try:
        import matplotlib
        from matplotlib import font_manager
        for path in files:
            font_manager.fontManager.addfont(str(path))
        matplotlib.rcParams['font.family'] = PLOT_FONTS
    except ImportError:
        pass
    return files


def _tracking(widget, pixels):
    """Letter spacing (Qt style sheets cannot set it): tight for display, open for captions."""
    font = widget.font()
    font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, pixels)
    widget.setFont(font)


CONNECTION_CHECKS = {'video': '영상', 'wifi': '네트워크', 'ssh': 'SSH', 'clock': '시간차',
                     'telemetry': '텔레메트리', 'fc': 'FC 준비'}
MISSION_INPUT_GUIDANCE = {
    'camera_calibration': ('카메라 교정', '현재 카메라의 실측 교정 파일을 적용하세요.'),
    'calibration_at_current_zoom': ('현재 줌 교정', '현재 5.5× 배율과 해상도에 맞는 교정을 적용하세요.'),
    'mission_context': ('실측 임무 설정', '현장 좌표계·출발점·경로 제한을 입력하세요.'),
    'world_frame': ('좌표계 기준', '현장 World Z-up 좌표계를 확인하세요.'),
    'home_world': ('기체 시작 위치', '수동 출발점 또는 확인된 FC 위치를 현장 좌표로 입력하세요.'),
    'vehicle_home_world': ('기체 시작 위치', '수동 출발점 또는 확인된 FC 위치를 현장 좌표로 입력하세요.'),
    'target_world': ('실측 표적 좌표', '교정된 실제 풍선 관측을 확보하세요.'),
    'calibrated_world_target': ('실측 표적 좌표', '교정된 실제 풍선 관측을 확보하세요.'),
    'target_covariance': ('표적 위치 오차', '좌표 추정기의 유효 공분산을 확인하세요.'),
    'ned_reference': ('현장 NED 기준', '카메라 회전중심과 북쪽 방향을 확인하세요.'),
    'station_pose': ('카메라 설치 위치', '카메라 높이·방향·설치 위치를 입력하세요.'),
    'real_balloon_measurement': ('실제 풍선 관측', '휴대폰 사진 시험을 종료하고 실제 풍선을 관측하세요.'),
    'fresh_locked_observation': ('5.5× 관측 락', '풍선을 추적한 뒤 좌표 락과 새 관측을 확인하세요.'),
    'command_context': ('좌표 전송 기준값', '전송용 GPS 기준과 실제 FC 식별 정보를 확인하세요.'),
    'command_context.valid': ('좌표 추정 유효성', '좌표 추정기의 거절 이유와 새 관측을 확인하세요.'),
    'command_context.frame_id': ('관측 좌표계', '관측이 현장 기준 local_ned인지 확인하세요.'),
    'command_context.pose_source': ('짐벌 자세 출처', '실제 짐벌 자세가 좌표 추정기에 전달되는지 확인하세요.'),
    'command_context.calibration_valid': ('현장 교정 검증', '카메라 교정과 설치 축·방향 검증을 완료하세요.'),
    'command_context.calibration_revision': ('교정 버전', 'USB 관측과 좌표 추정기의 교정 버전을 맞추세요.'),
    'command_context.station_offset_ned': ('관측 원점', 'NED 원점을 카메라 회전중심에 맞추세요.'),
    'command_context.cam_lat_deg': ('카메라 위도', '측량한 카메라 기준 위도를 입력하세요.'),
    'command_context.cam_lon_deg': ('카메라 경도', '측량한 카메라 기준 경도를 입력하세요.'),
    'command_context.cam_height_above_home_m': ('카메라·HOME 높이차', '카메라와 실제 FC HOME의 높이차를 입력하세요.'),
    'command_context.declination_deg': ('북쪽 방향 보정', '현장 진북·자북 기준과 편각을 확인하세요.'),
    'command_context.target_system': ('기체 시스템 ID', '실제 FC 응답에서 MAVLink 시스템 ID를 확인하세요.'),
    'command_context.target_component': ('기체 컴포넌트 ID', '실제 FC 응답에서 MAVLink 컴포넌트 ID를 확인하세요.'),
    'command_context.n': ('관측 수', '유효 관측을 30회 이상 축적하세요.'),
    'command_context.sigma_m': ('위치 불확실도', '위치 불확실도가 2 m 이하인지 확인하세요.'),
    'command_context.measurement_stamp': ('관측 시각', '좌표 추정기의 유효 관측 시각을 확인하세요.'),
    'command_context.current_stamp': ('관측 시간차', '현재 시각과 관측 시각의 동기화를 확인하세요.'),
    'command_context.measurement_wall_age': ('관측 수신 지연', '새 관측 수신과 처리 지연을 확인하세요.'),
    'observation.freshness': ('관측 신선도', '0.5초 이내의 새 관측을 기다리세요.'),
    'observation.accepted_frame_stamp': ('교정 영상 일치', '현재 줌에서 교정한 영상의 관측을 기다리세요.'),
    'observation.confirmed_zoom': ('줌 확인', '실제 5.5× 줌 응답과 새 관측을 기다리세요.'),
    'observation.ground_truth_used': ('실측 출처', '시뮬 정답값을 사용하지 않은 실제 관측인지 확인하세요.'),
    'observation.ned': ('NED 표적 좌표', '좌표 추정기의 유효 NED 좌표를 기다리세요.'),
    'observation.covariance': ('관측 공분산', '좌표 추정기의 유효 공분산을 확인하세요.'),
    'plan_options': ('비행 경로 설정', '기체 프로필과 속도·상승·접근 제한을 입력하세요.'),
    'plan_options.controller_profile': ('기체 경로 프로필', '사용할 기체 프로필을 명시하세요.'),
    'plan_options.max_speed': ('최대 속도', '경로의 최대 속도를 입력하세요.'),
    'plan_options.max_acceleration': ('최대 가속도', '경로의 최대 가속도를 입력하세요.'),
    'plan_options.max_jerk': ('가속도 변화 제한', '경로의 최대 jerk를 입력하세요.'),
    'plan_options.takeoff_height': ('상승 높이', '출발점 기준 상승 높이를 입력하세요.'),
    'plan_options.standoff': ('표적 접근 거리', '표적 앞 정지 또는 통과에 사용할 거리를 입력하세요.'),
    'plan_options.target_is_virtual_waypoint': ('표적 통과 방식', '가상 경유점 사용 여부를 명시하세요.'),
    'plan_options.target_is_pass_through_gate': ('풍선 통과 방식', '풍선 통과 목표 사용 여부를 명시하세요.'),
    'path': ('경로 계산', '표시된 계산 거절 이유와 경로 제한을 확인하세요.'),
    'global_coordinate': ('전역 좌표 범위', '카메라 GPS 기준과 좌표 변환을 확인하세요.'),
}
MISSION_INPUT_LABELS = {key: value[0] for key, value in MISSION_INPUT_GUIDANCE.items()}


def display_path_geometry(packet):
    """Copy bounded display samples; this is not an execution-plan validator."""
    plan, target = packet.get('path'), packet.get('target_world')
    samples = plan.get('samples') if isinstance(plan, dict) else None
    if ((target is None or vector(target)) and isinstance(samples, list) and 2 <= len(samples) <= 10000
            and all(isinstance(row, dict) and vector(row.get('position')) for row in samples)):
        return dict(plan, samples=[dict(row) for row in samples],
                    home=plan.get('home') if vector(plan.get('home')) else None,
                    goal=plan.get('goal') if vector(plan.get('goal')) else None), target
    return {}, None


class CameraViewport(QtWidgets.QWidget):
    """Fit the existing preview label to 16:9 without stretching its pixels."""
    def __init__(self, label, timing):
        super().__init__()
        self.label = label
        self.display_fps = timing.display_fps
        label.setParent(self)
        label.setMinimumSize(0, 0)
        self.setMinimumSize(280, 158)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def resizeEvent(self, event):
        width = min(self.width(), int(self.height() * 16 / 9))
        height = int(width * 9 / 16)
        self.label.setGeometry((self.width()-width)//2, (self.height()-height)//2, width, height)
        super().resizeEvent(event)


class AttitudeOverlay(QtWidgets.QWidget):
    """Keep the attitude in the map corner, resized with Qt's native corner grip."""
    resized = QtCore.pyqtSignal(int)

    def __init__(self, horizon, parent):
        super().__init__(parent, QtCore.Qt.SubWindow)
        self._size = QtCore.QSize(*ATTITUDE_OVERLAY_PX)
        self.setMinimumSize(self._size)
        layout = QtWidgets.QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(horizon, 0, 0)
        self.grip = QtWidgets.QSizeGrip(self)
        self.grip.setFixedSize(20, 20)
        self.grip.setToolTip('드론 자세 크기 조절 · 왼쪽 아래 모서리를 드래그하세요')
        self.grip.setAccessibleName('드론 자세 크기 조절')
        grip_label = QtWidgets.QLabel('↙', self.grip)
        grip_label.setGeometry(self.grip.rect())
        grip_label.setAlignment(QtCore.Qt.AlignCenter)
        grip_label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        layout.addWidget(self.grip, 1, 0, QtCore.Qt.AlignLeft)  # keep R/P/Y text unobscured
        parent.installEventFilter(self)

    def sizeHint(self):
        return self._size

    def eventFilter(self, watched, event):
        if watched is self.parentWidget() and event.type() == QtCore.QEvent.Resize:
            # Leave the left half of the path and its bottom legend available.
            self.setMaximumSize(max(ATTITUDE_OVERLAY_PX[0], watched.width() // 2),
                                max(ATTITUDE_OVERLAY_PX[1], watched.height() - 85))
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        self._size = event.size()
        self.updateGeometry()
        self.resized.emit(self.width())
        super().resizeEvent(event)


def camera_view_xyz(point):
    """Display camera-base forward/left/up as right/forward/up; never command data."""
    return [0. if point[1] == 0 else -point[1], point[0], point[2]]


def _reported_count(value, unit=''):
    return f'{value}{unit}' if type(value) is int and value >= 0 else '미확인'


def _reported_view(packet):
    """화면 배율과 검출기가 보고한 최근 검사 크기를 구분한다."""
    if (packet.get('video') != 'live' or packet.get('processing_state') == 'processing_stale'
            or type(packet.get('result_source_sequence')) is not int or packet['result_source_sequence'] < 0
            or 'focus_roi' not in packet):
        return ''
    roi = packet['focus_roi']
    if roi is None:
        return ' · 전용 ROI 없음'
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return ''
    x, y, w, h = roi
    width, height = packet.get('width'), packet.get('height')
    if (not all(type(n) is int for n in (x, y, w, h, width, height))
            or min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height):
        return ''
    return f' · 최근 검사 {w}×{h}'


def current_camera_observation(packet, received_ns):
    """Only a fresh camera-base observation may appear beside the held path."""
    observation = packet.get('rough_observation')
    if not isinstance(observation, dict) or received_ns is None:
        return None
    age = observation.get('age_sec')
    elapsed = (time.monotonic_ns() - received_ns) * 1e-9
    if (observation.get('display_only') is not True
            or observation.get('frame') != 'camera_base_z_up'
            or not vector(observation.get('target_world'))
            or type(age) not in (int, float) or not math.isfinite(age)
            or age < 0 or elapsed < 0 or age + elapsed > .5):
        return None
    return observation


class PathOverview(QtWidgets.QWidget):
    """Show one display-only path in XY, distance/Z and fixed XYZ views."""
    def __init__(self):
        super().__init__()
        from matplotlib.font_manager import FontProperties
        from matplotlib.ticker import MaxNLocator
        from matplotlib import font_manager
        installed = {entry.name for entry in font_manager.fontManager.ttflist}
        korean_font = FontProperties(family=[name for name in PLOT_FONTS if name in installed] or 'sans-serif', size=9)
        axis_font = korean_font.copy()
        axis_font.set_size(6.5)
        self.canvas = path_canvas((6, 6), '#26292d')
        self.canvas.setMinimumSize(360, 300)
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        # The 3-D path fills the canvas. The XY and distance-altitude views are kept
        # (their data stays updated) but hidden, so the 3-D view gets all the space.
        self.xy = self.canvas.figure.add_axes([0., 0., 1e-3, 1e-3])
        self.altitude = self.canvas.figure.add_axes([0., 0., 1e-3, 1e-3])
        self.xy.set_visible(False)
        self.altitude.set_visible(False)
        self.xyz = self.canvas.figure.add_subplot(1, 1, 1, projection='3d')
        self.xy.set(xlabel='X [m]', ylabel='Y [m]')
        self.xy.set_title('위에서 본 경로 · XY', fontproperties=korean_font, loc='left', pad=4, color='#aaaaaa')
        self.xy.set_aspect('equal', adjustable='datalim')
        self.altitude.set_xlabel('경로 거리 [m]', fontproperties=korean_font)
        self.altitude.set_ylabel('Z [m]')
        self.altitude.set_title('이동거리–고도', fontproperties=korean_font, loc='left', pad=4, color='#aaaaaa')
        self.xyz.set(xlabel='X [m]', ylabel='Y [m]', zlabel='Z [m]')
        self.xyz.set_title('입체 경로 · XYZ', loc='left', visible=False)  # the tab names the view
        self.xyz.set_proj_type('ortho')
        self.xyz.view_init(elev=XYZ_VIEW[0], azim=XYZ_VIEW[1])
        # Left-drag rotates the view; pan/zoom stay off so the grid cube keeps its size.
        self.xyz.mouse_init(rotate_btn=1, zoom_btn=[])
        self.canvas.mpl_connect('button_press_event', self._reset_view_on_double_click)
        self._xyz_ranges = None
        for axes in (self.xy, self.altitude, self.xyz):
            axes.set_facecolor('#26292d')
            axes.tick_params(colors='#aaaaaa', labelsize=7, pad=2, length=2)
            for spine in axes.spines.values():
                spine.set_color('#45484d')
            axes.grid(color='#45484d', linewidth=.6, alpha=.6)
            for axis in (axes.xaxis, axes.yaxis):
                axis.label.set_color('#aaaaaa')
                axis.label.set_fontsize(8)
                axis.set_major_locator(MaxNLocator(nbins=4))
                axis.get_offset_text().set_color('#aaaaaa')
        self.xyz.zaxis.label.set_color('#aaaaaa')
        for axes in (self.xy, self.xyz):
            axes.set_xlabel('X [m]', fontproperties=axis_font)
            axes.set_ylabel('Y [m]', fontproperties=axis_font)
        for axis in (self.xyz.xaxis, self.xyz.yaxis, self.xyz.zaxis):
            axis.label.set_fontsize(6.5)
            axis._axinfo['grid'].update(color='#3a3d42', linewidth=.5)
            axis._axinfo['axisline']['color'] = '#5a5e64'
        self.xyz.tick_params(labelsize=6, colors='#8a8f96', pad=0, length=0)
        for axis in (self.xyz.xaxis, self.xyz.yaxis, self.xyz.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=XYZ_TICKS, steps=[1, 2, 5, 10]))
            axis.pane.set_facecolor('#222529')
            axis.pane.set_edgecolor('#3a3d42')
            axis.labelpad = -2
        self.xy_line, = self.xy.plot([], [], color='#f5f5f5', linewidth=1.6)
        self.altitude_line, = self.altitude.plot([], [], color='#f5f5f5', linewidth=1.6)
        self.xyz_line, = self.xyz.plot([], [], [], color='#f5f5f5', linewidth=1.6)
        self.markers, self.altitude_markers = [], []
        # Small ringed letters like the map: H = HOME (drone start), G = goal, C = camera.
        # The ring artist holds the data; a letter artist on top follows it (see _sync_letters).
        self._letters = []

        def ring_style(color, zorder):
            return dict(marker='o', linestyle='None', color=color, markersize=9, markeredgewidth=1.1,
                        markerfacecolor='#1e2124', zorder=zorder)

        def lettered(axes, letter, color, zorder, **kwargs):
            ring = axes.plot(*([[]]*(3 if axes is self.xyz else 2)), **ring_style(color, zorder), **kwargs)[0]
            if axes is self.xyz:
                mark = axes.plot([], [], [], marker=f'$\\mathbf{{{letter}}}$', linestyle='None', color=color,
                                 markersize=4.5, markeredgewidth=0, zorder=zorder+.5)[0]
                self._letters.append((ring, mark))
            return ring
        self.xyz.computed_zorder = False  # markers draw above the path line in a fixed order
        for letter, color, label in (('H', '#69b1ff', '드론 출발점'), ('G', '#ff8c91', '풍선 목표'), (None, '#72d6aa', '경로 끝')):
            zorder = 5 if letter == 'G' else 4
            if letter:
                self.markers.append((lettered(self.xy, letter, color, zorder, label=label),
                                     lettered(self.xyz, letter, color, zorder)))
                self.altitude_markers.append(self.altitude.plot([], [], **ring_style(color, zorder))[0])
            else:
                # Path end: a larger thin ring that circles G when the path reaches the goal.
                style = dict(marker='o', linestyle='None', color=color, markersize=13, markeredgewidth=1.,
                             markerfacecolor='none', zorder=zorder)
                self.markers.append((self.xy.plot([], [], label=label, **style)[0], self.xyz.plot([], [], [], **style)[0]))
                self.altitude_markers.append(self.altitude.plot([], [], **style)[0])
        self.camera_markers = (lettered(self.xy, 'C', '#c6a0f6', 3, label='카메라 원점'),
                               lettered(self.xyz, 'C', '#c6a0f6', 3))  # under H when they overlap
        observation_style = dict(marker='o', color='#68d5df', markersize=7,
                                  markerfacecolor='none', markeredgewidth=1.2, linestyle='None', zorder=7)
        self.observation_markers = (self.xy.plot([], [], **observation_style)[0],
                                     self.xyz.plot([], [], [], **observation_style)[0])
        self.canvas.mpl_connect('resize_event', self._fit_axes)
        self._fit_axes()
        self.summary = QtWidgets.QLabel('경로 입력 대기')
        self.summary.setTextFormat(QtCore.Qt.PlainText)
        self.summary.setWordWrap(True)
        self.summary.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._path_legend = ('<span style="color:#69b1ff"><b>H</b> 출발점</span>　'
            '<span style="color:#ff8c91"><b>G</b> 목표</span>　'
            '<span style="color:#72d6aa">○ 경로 끝</span>')
        self.legend = QtWidgets.QLabel(self._path_legend)
        self.legend.setWordWrap(True)
        self.legend.setToolTip('드래그: 회전 · 더블클릭: 시점 초기화 · 카메라 축: X 오른쪽 / Y 정면 / Z 위')
        self.legend.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.canvas, 1)
        for label in (self.legend, self.summary):
            label.setStyleSheet('font-size:11px; color:#aaaaaa;')
        layout.addWidget(self.legend)
        layout.addWidget(self.summary)
        self.planned, self.actual, self.target = [], [], None
        self._geometry_key = self._summary_key = self._grid_key = None
        self._observation = None

    def showEvent(self, event):
        super().showEvent(event)
        # A hidden plot receives new samples and clears, but never schedules a draw.
        if self._geometry_key is not None:
            self._fit_axes()
            self.canvas.draw_idle()

    def _fit_axes(self, event=None):
        # Keep text-sized margins when opening details reduces the plot height.
        height = max(self.canvas.height(), 240)
        # Let the 3-D box use matplotlib's large built-in padding: overscan left/right/bottom,
        # keep the title row at the top.
        left, bottom, right = XYZ_OVERSCAN
        width = max(self.canvas.width(), 1)
        reserve = min(getattr(self, 'reserve_right_px', 0), width/2)/width  # e.g. an overlay in the corner
        if height-6 > width*(1+right-left-reserve):
            # Narrow canvas: the centred square 3-D box is width-bound, so overscan would push it off-canvas.
            left = bottom = right = 0.
        self.xyz.set_position([-left, -bottom, 1+left+right-reserve, 1+bottom-6/height])
        self._fit_xyz_zoom()
        self._fit_3d_ticks()

    def _canvas_ready(self):
        # A hidden tab has no real size; fitting there costs redraws and is redone on resize/show.
        return self.canvas.isVisible() and self.canvas.width() >= 80 and self.canvas.height() >= 80

    def _fit_xyz_zoom(self):
        """Largest box zoom (<= XYZ_ZOOM) whose ticks and labels stay inside the canvas."""
        if self._xyz_ranges is None or not self._canvas_ready():
            return
        renderer = self.canvas.get_renderer()
        bounds = self.canvas.figure.bbox
        zoom = XYZ_ZOOM
        for _ in range(12):
            self.xyz.set_box_aspect((1., 1., 1.), zoom=zoom)
            self.canvas.draw()  # tick/label positions depend on the zoom just set
            box = self.xyz.get_tightbbox(renderer)
            right = bounds.width - min(getattr(self, 'reserve_right_px', 0), bounds.width/2)
            if box is None or (box.x0 >= 0 and box.y0 >= 0 and box.x1 <= right and box.y1 <= bounds.height):
                return
            zoom *= .9

    def _fit_3d_ticks(self):
        """Keep every grid line; blank only tick labels that would overlap (within or across axes)."""
        from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
        if self._xyz_ranges is None or not self._canvas_ready():
            return
        axes = (self.xyz.xaxis, self.xyz.yaxis, self.xyz.zaxis)
        step = getattr(self, '_xyz_step', None)

        def text(value):
            return format(round(value, 6), 'g').replace('-', '\u2212')
        for axis in axes:
            low, high = axis.get_view_interval()
            values = ([low + i*step for i in range(XYZ_GRID_CELLS+1)] if step else
                      [value for value in MaxNLocator(nbins=XYZ_TICKS, steps=[1, 2, 5, 10]).tick_values(low, high)
                       if low <= value <= high])
            axis.set_major_locator(FixedLocator(values))
            axis.set_major_formatter(FuncFormatter(lambda value, _pos: text(value)))
        self.canvas.draw()  # real label positions after projection
        renderer = self.canvas.get_renderer()
        kept = []
        for axis in axes:
            low, high = axis.get_view_interval()
            shown = set()
            for tick in axis.get_major_ticks():
                loc = tick.get_loc()
                if (not low-1e-9 <= loc <= high+1e-9 or not tick.label1.get_visible()
                        or not tick.label1.get_text()):
                    continue
                box = tick.label1.get_window_extent(renderer)
                if any(box.overlaps(other) for other in kept):
                    continue
                kept.append(box)
                shown.add(round(loc, 6))
            axis.set_major_formatter(FuncFormatter(
                lambda value, _pos, shown=shown: text(value) if round(value, 6) in shown else ''))

    def _sync_letters(self):
        for ring, mark in self._letters:
            mark.set_data_3d(*ring.get_data_3d())

    def _reset_view_on_double_click(self, event):
        # Matplotlib 3.5 hard-codes middle-button pan and has no pan_btn option.
        if event.inaxes is self.xyz and event.button != 1:
            self.xyz.button_pressed = None
            return
        if event.dblclick and event.inaxes is self.xyz:
            self.xyz.view_init(elev=XYZ_VIEW[0], azim=XYZ_VIEW[1])
            self.canvas.draw_idle()

    def set_path(self, plan, target=None, state='', *, show_camera=False, camera_axes=False, observation=None):
        points = [row['position'] for row in plan.get('samples', [])]
        times = tuple(row.get('time_s') for row in plan.get('samples', []))
        elapsed = plan.get('planning_ms')
        show_camera = show_camera is True and bool(points)
        observation = camera_view_xyz(observation) if camera_axes and points and vector(observation) else None
        geometry = (tuple(map(tuple, points)), tuple(target or ()), show_camera, camera_axes)
        changed = geometry != self._geometry_key
        if changed:
            self._path_text, self._off_path = self._update_geometry(points, target, show_camera, camera_axes)
            self._geometry_key = geometry
        if changed or observation != self._observation:
            self._update_observation(observation, show_camera)
            if self.canvas.isVisible():
                self.canvas.draw_idle()
        timing = (times, elapsed, state)
        if not changed and timing == self._summary_key:
            return
        self._summary_key = timing
        if not points:
            self.summary.setText(state or '경로 입력 대기')
        else:
            summary = self._path_text
            if all(type(t) in (int, float) and math.isfinite(t) for t in times):
                summary += f' · 예상 이동 {times[-1] - times[0]:.1f} s'
            if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                summary += f' · 계산 {elapsed:.1f} ms'
            if self._off_path:
                summary += ' · 표적은 경로 밖 (고도도에 투영 표시)'
            self.summary.setText(summary + (' · ' + state if state else ''))
        self.summary.setToolTip(self.summary.text() + '\n경로 거리는 3D 샘플의 누적 길이입니다. '
            '고도도의 풍선 위치는 경로의 가장 가까운 지점에 투영하며, Z는 입력 좌표계의 높이입니다.')

    def _update_geometry(self, points, target, show_camera, camera_axes):
        self.planned, self.target = points, target
        # Keep the source plan untouched: only the camera-frame view changes axes.
        if camera_axes:
            points = [camera_view_xyz(point) for point in points]
            target = camera_view_xyz(target) if vector(target) else None
        self.xy_line.set_data([p[0] for p in points], [p[1] for p in points])
        distances = [0.] if points else []
        for a, b in zip(points, points[1:]):
            distances.append(distances[-1] + math.dist(a, b))
        self.altitude_line.set_data(distances, [p[2] for p in points])
        self.xyz_line.set_data_3d(*zip(*points) if points else ([], [], []))
        target_distance, projection_error = None, 0.
        if points and vector(target):
            projections = [(math.dist(points[0], target), 0.)]
            for i, (a, b) in enumerate(zip(points, points[1:])):
                delta = [q-p for p, q in zip(a, b)]
                norm2 = sum(d*d for d in delta)
                fraction = max(0., min(1., sum((t-p)*d for t, p, d in zip(target, a, delta)) / norm2)) if norm2 else 0.
                projected = [p+fraction*d for p, d in zip(a, delta)]
                projections.append((math.dist(projected, target), distances[i]+fraction*math.sqrt(norm2)))
            projection_error, target_distance = min(projections)
        marker_points = (points[0], target, points[-1]) if points else (None, None, None)
        marker_distances = (0., target_distance, distances[-1]) if points else (None, None, None)
        for (xy, xyz), altitude, point, along in zip(self.markers, self.altitude_markers, marker_points, marker_distances):
            valid = vector(point)
            xy.set_data([point[0]], [point[1]]) if valid else xy.set_data([], [])
            xyz.set_data_3d([point[0]], [point[1]], [point[2]]) if valid else xyz.set_data_3d([], [], [])
            altitude.set_data([along], [point[2]]) if valid else altitude.set_data([], [])
        camera_xy, camera_xyz = self.camera_markers
        camera_xy.set_data([0.], [0.]) if show_camera else camera_xy.set_data([], [])
        camera_xyz.set_data_3d([0.], [0.], [0.]) if show_camera else camera_xyz.set_data_3d([], [], [])
        self._sync_letters()
        if not points:
            self._path_ranges = self._xyz_ranges = self._grid_key = None
            return '', False
        self.altitude.relim()
        self.altitude.autoscale_view()
        self.altitude.margins(.12)
        visible = points + ([target] if vector(target) else []) + ([[0., 0., 0.]] if show_camera else [])
        self._path_ranges = [(min(axis), max(axis)) for axis in zip(*visible)]
        z = [point[2] for point in points]
        summary = f'경로 길이 {distances[-1]:.1f} m · 고도 {min(z):.1f}–{max(z):.1f} m'
        return summary, projection_error > .05

    def _update_observation(self, observation, show_camera):
        # A moving point changes neither the held path nor its distance profile.
        self._observation = observation
        observed_xy, observed_xyz = self.observation_markers
        observed_xy.set_data([observation[0]], [observation[1]]) if observation is not None else observed_xy.set_data([], [])
        observed_xyz.set_data_3d(*[[value] for value in observation]) if observation is not None else observed_xyz.set_data_3d([], [], [])
        self.legend.setText(self._path_legend +
            ('　<span style="color:#c6a0f6"><b>C</b> 카메라</span>' if show_camera else '') +
            ('　<span style="color:#68d5df">○ 관측</span>' if observation is not None else ''))
        if self._path_ranges is None:
            return
        ranges = self._path_ranges
        if observation is not None:
            ranges = [(min(low, value), max(high, value)) for (low, high), value in zip(ranges, observation)]
        if ranges != self._xyz_ranges:
            self._xyz_ranges = ranges
            self.xy.relim()
            self.xy.autoscale_view()
            self.xy.margins(.12)
        # One grid cube for all axes, with a rounded step in metres.
        span = max(max(high-low for low, high in ranges)*XYZ_MARGIN, XYZ_MIN_SIDE_M)
        raw = span/XYZ_GRID_CELLS
        magnitude = 10.**math.floor(math.log10(raw))
        step = next(m*magnitude for m in (1., 2., 2.5, 5., 10.) if m*magnitude >= raw-1e-9)
        limits = []
        for axis, (low, high) in enumerate(ranges):
            # X/Y centred on the path, Z starts at the lowest point.
            start = (math.floor(low/step)*step if axis == 2 else
                     math.floor(((low+high)/2-step*XYZ_GRID_CELLS/2)/step)*step)
            if start > low:
                start -= step
            if start+step*XYZ_GRID_CELLS < high:
                start += step
            limits.append((start, start+step*XYZ_GRID_CELLS))
        # Projected labels depend on the grid and view, not the path inside it.
        grid = (limits, self.xyz.elev, self.xyz.azim)
        if grid != self._grid_key:
            self._xyz_step = step
            for setter, bounds in zip((self.xyz.set_xlim, self.xyz.set_ylim, self.xyz.set_zlim), limits):
                setter(*bounds)
            self._fit_xyz_zoom()
            self._fit_3d_ticks()
            self._grid_key = grid



# ── Satellite map (QGC-style XYZ web-mercator tiles with a local disk cache) ──────────
def _real(value):
    """True for a finite int/float (not bool)."""
    return type(value) in (int, float) and math.isfinite(value)


MAP_TILE_URL = os.environ.get(
    'HUMMINGBIRD_TILE_URL',
    'https://api.vworld.kr/req/wmts/1.0.0/{key}/Satellite/{z}/{y}/{x}.jpeg')   # VWorld satellite
MAP_TILE_KEY_ENV = 'VWORLD_API_KEY'          # API key comes from the environment, never from code
MAP_TILE_ATTRIBUTION = '© VWorld (국토교통부)'
MAP_CACHE_DIR = Path(os.environ.get('HUMMINGBIRD_TILE_CACHE', Path.home()/'.cache/hummingbird/tiles/vworld_satellite'))
MAP_MIN_ZOOM, MAP_MAX_ZOOM = 6, 19
MAP_DEFAULT_ZOOM = 17
MAP_TRACK_POINTS = 400        # estimated-target history kept on the map
MAP_TRACK_MIN_STEP_M = .3     # skip estimates closer than this to the previous track point
TILE_PX = 256


def lonlat_to_world_px(lat, lon, zoom):
    """Web-mercator global pixel coordinates at an integer or fractional zoom."""
    scale = TILE_PX * 2.**zoom
    lat = max(-85.05112878, min(85.05112878, lat))
    x = (lon + 180.)/360.*scale
    s = math.sin(math.radians(lat))
    y = (.5 - math.log((1.+s)/(1.-s))/(4.*math.pi))*scale
    return x, y


def world_px_to_lonlat(x, y, zoom):
    scale = TILE_PX * 2.**zoom
    lon = x/scale*360. - 180.
    n = math.pi - 2.*math.pi*y/scale
    return math.degrees(math.atan(math.sinh(n))), lon


def meters_per_pixel(lat, zoom):
    return 156543.03392804097*math.cos(math.radians(lat))/2.**zoom


def tile_url(z, x, y, key=None):
    key = key if key is not None else os.environ.get(MAP_TILE_KEY_ENV, '')
    return MAP_TILE_URL.format(z=z, x=x, y=y, key=key) if key or '{key}' not in MAP_TILE_URL else None


def map_reference_from_config(path):
    """Camera rotation-centre latitude/longitude/declination from the mavlink bridge parameters."""
    try:
        import yaml
        data = yaml.safe_load(Path(path).read_text(encoding='utf-8')) or {}
        params = (data.get('mavlink_bridge_node') or {}).get('ros__parameters') or {}
        lat, lon = float(params.get('cam_lat_deg')), float(params.get('cam_lon_deg'))
        declination = float(params.get('declination_deg', 0.) or 0.)
    except (OSError, ValueError, TypeError, AttributeError, ImportError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and -90. < lat < 90. and -180. <= lon <= 180.):
        return None
    return dict(lat=lat, lon=lon, declination_deg=declination if math.isfinite(declination) else 0.)


class SatelliteMap(QtWidgets.QWidget):
    """Display-only map: GCS camera, HOME, drone (GPS + heading) and the estimated-target track.

    Wheel zooms, left-drag pans, double-click re-centres (drone, else camera). Tiles load in the
    background and are cached on disk, so an area fetched once (or pre-fetched) works offline.
    Nothing drawn here feeds flight or path logic.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        from PyQt5 import QtNetwork
        self.setMinimumSize(240, 180)
        self.setMouseTracking(True)
        self.zoom = MAP_DEFAULT_ZOOM
        self.center = None            # (lat, lon); None until the first position is known
        self.follow = True            # keep the drone (or camera) centred until the operator pans
        self.reference = None         # camera lat/lon/declination for NED estimates
        self.drone = self.home = None
        self.track, self.estimate = deque(maxlen=MAP_TRACK_POINTS), None
        self._tiles, self._pending = {}, set()
        self._drag = None
        self._network = QtNetwork.QNetworkAccessManager(self)
        self._network.finished.connect(self._tile_loaded)
        self._missing_key = tile_url(0, 0, 0) is None

    # ── data ──
    def set_reference(self, reference):
        self.reference = reference
        if self.center is None and reference:
            self.center = (reference['lat'], reference['lon'])
        self.update()

    def set_vehicle(self, drone=None, home=None):
        """drone: dict(lat, lon, heading_deg or None); home: dict(lat, lon)."""
        self.drone, self.home = drone, home
        if self.follow and drone:
            self.center = (drone['lat'], drone['lon'])
        elif self.center is None and (drone or home):
            point = drone or home
            self.center = (point['lat'], point['lon'])
        self.update()

    def add_estimate_ned(self, ned, sigma_m=None):
        """Append one camera-relative NED estimate (needs the surveyed camera reference)."""
        if self.reference is None or not vector(ned):
            self.estimate = None
            self.update()
            return False
        from .geo import ned_to_global
        lat, lon, _ = ned_to_global(*ned, self.reference['lat'], self.reference['lon'], 0.,
                                    self.reference['declination_deg'])
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return False
        point = (lat, lon)
        if not self.track or self._distance_m(self.track[-1], point) >= MAP_TRACK_MIN_STEP_M:
            self.track.append(point)
        self.estimate = dict(lat=lat, lon=lon, sigma_m=sigma_m if _real(sigma_m) else None)
        self.update()
        return True

    def clear_track(self):
        self.track.clear()
        self.estimate = None
        self.update()

    @staticmethod
    def _distance_m(a, b):
        mean = math.radians((a[0]+b[0])/2.)
        return math.hypot(math.radians(b[0]-a[0])*6371000., math.radians(b[1]-a[1])*6371000.*math.cos(mean))

    # ── tiles ──
    def _tile_path(self, z, x, y):
        return MAP_CACHE_DIR/str(z)/str(x)/f'{y}.jpeg'

    def _cache_tile(self, key, image):
        self._tiles[key] = image
        if len(self._tiles) > 600:
            for old in list(self._tiles)[:200]:
                self._tiles.pop(old, None)

    def _tile(self, z, x, y):
        key = (z, x, y)
        if key in self._tiles:
            return self._tiles[key]
        path = self._tile_path(z, x, y)
        if path.is_file():
            image = QtGui.QImage(str(path))
            if not image.isNull():
                self._cache_tile(key, image)
                return image
        if key not in self._pending and len(self._pending) < 24:
            url = tile_url(z, x, y)
            if url:
                from PyQt5 import QtNetwork
                request = QtNetwork.QNetworkRequest(QtCore.QUrl(url))
                request.setRawHeader(b'User-Agent', b'Hummingbird-GCS/1.0')
                request.setAttribute(QtNetwork.QNetworkRequest.User, key)
                self._pending.add(key)
                self._network.get(request)
        return None

    def _tile_loaded(self, reply):
        from PyQt5 import QtNetwork
        key = reply.request().attribute(QtNetwork.QNetworkRequest.User)
        data = bytes(reply.readAll())
        ok = reply.error() == QtNetwork.QNetworkReply.NoError
        reply.deleteLater()
        if key is None:
            return
        key = tuple(key)
        self._pending.discard(key)
        image = QtGui.QImage.fromData(data) if ok and data else QtGui.QImage()
        if image.isNull():
            return
        self._cache_tile(key, image)
        path = self._tile_path(*key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        except OSError:
            pass
        self.update()

    # ── interaction ──
    def wheelEvent(self, event):
        step = 1 if event.angleDelta().y() > 0 else -1
        self.zoom = max(MAP_MIN_ZOOM, min(MAP_MAX_ZOOM, self.zoom+step))
        self.update()

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.center is not None:
            self._drag = (event.pos(), lonlat_to_world_px(*self.center, self.zoom))

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            start, (cx, cy) = self._drag
            delta = event.pos()-start
            self.center = world_px_to_lonlat(cx-delta.x(), cy-delta.y(), self.zoom)
            self.follow = False
            self.update()

    def mouseReleaseEvent(self, event):
        self._drag = None

    def mouseDoubleClickEvent(self, event):
        self.follow = True
        point = self.drone or self.home or (dict(lat=self.reference['lat'], lon=self.reference['lon'])
                                            if self.reference else None)
        if point:
            self.center = (point['lat'], point['lon'])
        self.update()

    # ── drawing ──
    def _screen(self, lat, lon, origin):
        x, y = lonlat_to_world_px(lat, lon, self.zoom)
        return QtCore.QPointF(x-origin[0], y-origin[1])

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(self.rect())
        painter.fillRect(rect, QtGui.QColor('#1e2124'))
        if self.center is None:
            painter.setPen(QtGui.QColor('#aaaaaa'))
            painter.drawText(rect, QtCore.Qt.AlignCenter, '위치 수신 대기 · FC GPS 또는 카메라 기준 좌표 필요')
            return
        cx, cy = lonlat_to_world_px(*self.center, self.zoom)
        origin = (cx-rect.width()/2., cy-rect.height()/2.)
        z = int(self.zoom)
        first_x, first_y = int(origin[0]//TILE_PX), int(origin[1]//TILE_PX)
        last_x, last_y = int((origin[0]+rect.width())//TILE_PX), int((origin[1]+rect.height())//TILE_PX)
        count = 2**z
        painter.setPen(QtGui.QPen(QtGui.QColor('#2f3236'), 1.))
        for tx in range(first_x, last_x+1):
            for ty in range(first_y, last_y+1):
                target = QtCore.QRectF(tx*TILE_PX-origin[0], ty*TILE_PX-origin[1], TILE_PX, TILE_PX)
                image = self._tile(z, tx % count, ty) if 0 <= ty < count else None
                if image is not None:
                    painter.drawImage(target, image)
                else:
                    painter.drawRect(target)
        # Estimated-target track and current estimate.
        if len(self.track) >= 2:
            painter.setPen(QtGui.QPen(QtGui.QColor('#ff8c91'), 2.))
            painter.drawPolyline(QtGui.QPolygonF([self._screen(lat, lon, origin) for lat, lon in self.track]))
        if self.estimate:
            point = self._screen(self.estimate['lat'], self.estimate['lon'], origin)
            if self.estimate['sigma_m']:
                radius = self.estimate['sigma_m']/meters_per_pixel(self.estimate['lat'], self.zoom)
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 140, 145, 200), 1.))
                painter.setBrush(QtGui.QColor(255, 140, 145, 45))
                painter.drawEllipse(point, radius, radius)
            self._draw_letter(painter, point, 'G', '#ff8c91')
        if self.reference:
            self._draw_letter(painter, self._screen(self.reference['lat'], self.reference['lon'], origin), 'C', '#c6a0f6')
        if self.home:
            self._draw_letter(painter, self._screen(self.home['lat'], self.home['lon'], origin), 'H', '#69b1ff')
        if self.drone:
            point = self._screen(self.drone['lat'], self.drone['lon'], origin)
            heading = self.drone.get('heading_deg')
            painter.save()
            painter.translate(point)
            painter.rotate(heading if _real(heading) else 0.)
            painter.setPen(QtGui.QPen(QtGui.QColor('#1e2124'), 1.5))
            painter.setBrush(QtGui.QColor('#f5f5f5' if _real(heading) else '#aaaaaa'))
            painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(0, -11), QtCore.QPointF(7, 8),
                                                 QtCore.QPointF(0, 4), QtCore.QPointF(-7, 8)]))
            painter.restore()
        self._draw_overlay(painter, rect)

    @staticmethod
    def _draw_letter(painter, point, letter, color):
        """Map mark: a letter in a ring (H = HOME, G = goal estimate, C = camera)."""
        painter.setPen(QtGui.QPen(QtGui.QColor(color), 2.))
        painter.setBrush(QtGui.QColor(30, 33, 36, 200))
        painter.drawEllipse(point, 8., 8.)
        font = QtGui.QFont(UI_FONT); font.setPixelSize(11); font.setBold(True); painter.setFont(font)
        painter.drawText(QtCore.QRectF(point.x()-8, point.y()-8, 16, 16), QtCore.Qt.AlignCenter, letter)

    def _draw_overlay(self, painter, rect):
        font = QtGui.QFont(UI_FONT); font.setPixelSize(11); painter.setFont(font)
        # Scale bar.
        mpp = meters_per_pixel(self.center[0], self.zoom)
        target = 120.*mpp
        magnitude = 10.**math.floor(math.log10(target))
        length_m = max(m*magnitude for m in (1., 2., 5.) if m*magnitude <= target)
        length_px = length_m/mpp
        x0, y0 = 12., rect.height()-14.
        painter.setPen(QtGui.QPen(QtGui.QColor('#f5f5f5'), 2.))
        painter.drawLine(QtCore.QPointF(x0, y0), QtCore.QPointF(x0+length_px, y0))
        painter.drawLine(QtCore.QPointF(x0, y0-4), QtCore.QPointF(x0, y0))
        painter.drawLine(QtCore.QPointF(x0+length_px, y0-4), QtCore.QPointF(x0+length_px, y0))
        label = f'{length_m:g} m' if length_m < 1000 else f'{length_m/1000:g} km'
        painter.drawText(QtCore.QPointF(x0, y0-6), label)
        # North arrow (bottom-right: the attitude overlay sits top-right).
        nx, ny = rect.width()-22., rect.height()-30.
        painter.setBrush(QtGui.QColor('#f5f5f5'))
        painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(nx, ny-14), QtCore.QPointF(nx+6, ny+2),
                                             QtCore.QPointF(nx, ny-2), QtCore.QPointF(nx-6, ny+2)]))
        painter.drawText(QtCore.QRectF(nx-10, ny+4, 20, 14), QtCore.Qt.AlignCenter, 'N')
        # Status / attribution.
        painter.setPen(QtGui.QColor('#aaaaaa'))
        notes = [MAP_TILE_ATTRIBUTION]
        if self._missing_key:
            notes.insert(0, f'위성 타일 키 없음 ({MAP_TILE_KEY_ENV}) · 캐시만 표시')
        if self.reference is None:
            notes.insert(0, '카메라 기준 좌표 없음 · 추정 경로 미표시')
        painter.drawText(rect.adjusted(8, 6, -40, -6), QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft, '\n'.join(notes))


def prefetch_map_tiles(lat, lon, radius_m, zoom_min, zoom_max, *, key=None, log=print):
    """Download the tiles around one point into the map cache (QGC 'Offline Maps')."""
    import urllib.request
    fetched = skipped = failed = 0
    for zoom in range(zoom_min, zoom_max+1):
        mpp = meters_per_pixel(lat, zoom)
        cx, cy = lonlat_to_world_px(lat, lon, zoom)
        span = radius_m/mpp
        for tx in range(int((cx-span)//TILE_PX), int((cx+span)//TILE_PX)+1):
            for ty in range(int((cy-span)//TILE_PX), int((cy+span)//TILE_PX)+1):
                path = MAP_CACHE_DIR/str(zoom)/str(tx)/f'{ty}.jpeg'
                if path.is_file():
                    skipped += 1
                    continue
                url = tile_url(zoom, tx, ty, key)
                if url is None:
                    raise SystemExit(f'{MAP_TILE_KEY_ENV} 환경변수에 지도 API 키를 넣어주세요.')
                try:
                    request = urllib.request.Request(url, headers={'User-Agent': 'Hummingbird-GCS/1.0'})
                    with urllib.request.urlopen(request, timeout=20) as response:
                        data = response.read()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    fetched += 1
                except OSError as error:
                    failed += 1
                    log(f'z{zoom} {tx}/{ty}: {error}')
        log(f'zoom {zoom}: 누적 받기 {fetched} · 캐시 {skipped} · 실패 {failed}')
    return dict(fetched=fetched, skipped=skipped, failed=failed)


def prefetch_main(argv=None):
    parser = argparse.ArgumentParser(description='현장 위성지도 타일을 미리 받아 캐시에 저장 (오프라인 사용)')
    parser.add_argument('--lat', type=float, required=True)
    parser.add_argument('--lon', type=float, required=True)
    parser.add_argument('--radius-m', type=float, default=500.)
    parser.add_argument('--zoom-min', type=int, default=14)
    parser.add_argument('--zoom-max', type=int, default=19)
    args = parser.parse_args(argv)
    result = prefetch_map_tiles(args.lat, args.lon, args.radius_m, args.zoom_min, args.zoom_max)
    print(f'완료 · 저장 위치 {MAP_CACHE_DIR} · {result}')
    return 0 if not result['failed'] else 1


class ConnectionCheck(QtCore.QObject):
    """Bounded JSONL reader; network/serial work never runs on the GUI thread."""
    changed = QtCore.pyqtSignal()
    stopped = QtCore.pyqtSignal()
    timeout_ms = 45000
    stop_timeout_ms = 2000
    accept_release_after_stop = False

    def __init__(self, parent=None, command=None):
        super().__init__(parent)
        self.command = command or [sys.executable, '-m', 'balloon_locator.station_preflight']
        self.results = {}
        self.completed_at = None
        self.connection_ready = False
        self.checked_config_hash = None
        self.process = QtCore.QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._error)
        self.deadline = QtCore.QTimer(self)
        self.deadline.setSingleShot(True)
        self.deadline.timeout.connect(lambda: self.stop('시간 초과 · 다시 점검하세요'))
        self.kill_timer = QtCore.QTimer(self)
        self.kill_timer.setSingleShot(True)
        self.kill_timer.timeout.connect(self.kill)
        self._buffer, self._stderr = b'', b''
        self._complete = self._aborted = self._stopping = False

    @property
    def running(self):
        return self.process.state() != QtCore.QProcess.NotRunning

    def start(self):
        if self.running:
            return False
        self.results, self.completed_at, self.connection_ready = {}, None, False
        self.checked_config_hash = None
        self._buffer, self._stderr = b'', b''
        self._complete = self._aborted = self._stopping = False
        self.deadline.start(self.timeout_ms)
        self.process.start(self.command[0], self.command[1:])
        self.changed.emit()
        return True

    def _read_stdout(self):
        while self.process.bytesAvailable():
            capacity = 65536 - len(self._buffer)
            if capacity <= 0:
                self._buffer = b''
                self.stop('점검 응답이 너무 큽니다')
                return
            self._buffer += bytes(self.process.read(capacity))
            while b'\n' in self._buffer:
                line, self._buffer = self._buffer.split(b'\n', 1)
                try:
                    packet = json.loads(line, parse_constant=lambda _: None)
                except (ValueError, UnicodeDecodeError):
                    continue
                if (not isinstance(packet, dict) or self._aborted and not
                        (self.accept_release_after_stop and packet.get('event') == 'released')):
                    continue
                self._handle_packet(packet)

    def _handle_packet(self, packet):
        key, state = packet.get('check'), packet.get('state')
        if key in CONNECTION_CHECKS and state in ('running', 'pass', 'fail', 'skip'):
            self.results[key] = dict(state=state, detail=str(packet.get('detail', ''))[:512],
                metrics=packet.get('metrics') if isinstance(packet.get('metrics'), dict) else {},
                checked_at=time.monotonic())
            self.changed.emit()
        elif packet.get('event') == 'complete':
            self._complete = (packet.get('flight_ready') is False
                              and packet.get('connection_ready') is True)
            value = packet.get('config_sha256')
            self.checked_config_hash = (value if isinstance(value, str) and len(value) == 64
                and all(char in '0123456789abcdef' for char in value) else None)

    def _read_stderr(self):
        self._stderr = (self._stderr + bytes(self.process.readAllStandardError()))[-4096:]

    def _finish_results(self, detail):
        now = time.monotonic()
        for key in CONNECTION_CHECKS:
            if self.results.get(key, {}).get('state') in (None, 'running'):
                self.results[key] = dict(state='fail', detail=detail, metrics={}, checked_at=now)
        self.completed_at = now
        self.changed.emit()

    def _finished(self, exit_code, exit_status):
        self._read_stdout()
        self._read_stderr()
        self.deadline.stop()
        self.kill_timer.stop()
        self.connection_ready = (not self._aborted and self._complete and exit_code == 0
            and exit_status == QtCore.QProcess.NormalExit
            and all(self.results.get(key, {}).get('state') == 'pass'
                or (key in ('wifi', 'ssh', 'clock')
                    and self.results.get(key, {}).get('state') == 'skip'
                    and self.results[key].get('metrics', {}).get('required') is False)
                for key in CONNECTION_CHECKS))
        self._finish_results('점검이 완료되지 않았습니다 · 다시 점검하세요')
        self.stopped.emit()

    def _error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.deadline.stop()
            self.connection_ready = False
            self._finish_results('점검 프로그램을 시작할 수 없습니다')
            self.stopped.emit()

    def stop(self, detail='점검 종료'):
        self._aborted = True
        self.connection_ready = False
        self._finish_results(detail)
        self.deadline.stop()
        if self.running and not self._stopping:
            self._stopping = True
            self.process.terminate()
            # Allow the RF runner to close its exclusive serial descriptor.
            self.kill_timer.start(self.stop_timeout_ms)

    def kill(self):
        if self.running:
            self.process.kill()

    def shutdown_after_event_loop(self):
        """Final cleanup only after app.exec_ returns; never on an active GUI."""
        if self.running:
            self.stop()
            if not self.process.waitForFinished(self.stop_timeout_ms):
                self.kill()
                self.process.waitForFinished(1000)


class RehearsalCheck(ConnectionCheck):
    """Reuse the bounded process lifetime; test data never enters mission state."""
    timeout_ms = 75000

    def __init__(self, parent=None, command=None):
        super().__init__(parent, command or [sys.executable, '-m', 'balloon_locator.station_rehearsal',
                                           '--wait-for-start'])
        self.result, self.preview, self.success = None, None, False
        self.detail = '시험 대기'
        self._candidate = None
        self.ready_hash = None
        self.start_sent = False

    def start(self):
        if self.running:
            return False
        self.result, self.preview, self._candidate, self.success = None, None, None, False
        self.ready_hash, self.start_sent = None, False
        self.detail = '시험 시작'
        return super().start()

    @staticmethod
    def _point(value):
        return (isinstance(value, (list, tuple)) and len(value) == 3
                and all(type(item) in (int, float) and math.isfinite(item) for item in value))

    @classmethod
    def valid_preview(cls, packet):
        path = packet.get('path')
        if not isinstance(path, dict):
            return False
        samples = path.get('samples')
        digest = packet.get('plan_sha256')
        return (packet.get('test_only') is True and packet.get('flight_ready') is False
            and packet.get('vehicle_source') == 'synthetic_test'
            and packet.get('frame_id') == 'world_z_up_test'
            and packet.get('actual_fc_position_observed') is False
            and isinstance(samples, list) and 2 <= len(samples) <= 10000
            and all(isinstance(row, dict) and cls._point(row.get('position')) for row in samples)
            and all(cls._point(value) for value in
                    (packet.get('home_world'), packet.get('target_world'), path.get('home'), path.get('goal')))
            and isinstance(digest, str) and len(digest) == 64
            and all(char in '0123456789abcdef' for char in digest))

    @classmethod
    def valid_transport(cls, packet):
        points = packet.get('transport_points')
        if not isinstance(points, list) or len(points) != 32:
            return False
        if not all(isinstance(point, list) and len(point) == 4 and cls._point(point[1:])
                   and type(point[0]) in (int, float) and math.isfinite(point[0]) and point[0] >= 0
                   for point in points):
            return False
        return (all(b[0] > a[0] for a, b in zip(points, points[1:]))
                and hashlib.sha256(json.dumps(points, separators=(',', ':'), sort_keys=True,
                                              allow_nan=False).encode()).hexdigest() == packet.get('plan_sha256'))

    @classmethod
    def valid_result(cls, packet):
        if not cls.valid_preview(packet) or not cls.valid_transport(packet):
            return False
        points = packet['transport_points']
        sent, received = packet.get('transmitted_points'), packet.get('acknowledged_points')
        remote = packet.get('remote_positions')
        return (packet.get('success') is True
            and all(packet.get(key) is True for key in
                    ('start_requested', 'start_acknowledged', 'hold_acknowledged'))
            and type(sent) is int and sent == len(points) and type(received) is int and sent == received
            and isinstance(remote, list) and 1 <= len(remote) <= len(points)
            and all(isinstance(row, dict) and cls._point(row.get('position'))
                    and type(row.get('index')) is int and 0 <= row['index'] < len(points)
                    and type(row.get('time_s')) in (int, float)
                    and [row['time_s'], *row['position']] == points[row['index']] for row in remote))

    def request_start(self):
        if not self.running or self.ready_hash is None or self.start_sent or self._aborted:
            return False
        payload = (json.dumps(dict(action='start', plan_sha256=self.ready_hash)) + '\n').encode()
        if self.process.write(payload) != len(payload):
            self.stop('모의 출발 요청을 전달하지 못했습니다')
            return False
        self.start_sent = True
        self.ready_hash = None
        self.detail = '모의 출발 요청 · Pi ACK 대기'
        self.changed.emit()
        return True

    def _handle_packet(self, packet):
        if packet.get('event') == 'progress':
            self.detail = str(packet.get('detail', '시험 중'))[:512]
            self.changed.emit()
        elif packet.get('event') == 'plan':
            if self.start_sent:
                self.stop('출발 요청 이후 경로 변경 · 시험 취소')
                return
            self.ready_hash = None
            self.preview = packet if self.valid_preview(packet) else None
            self.detail = (f"모의 경로 {len(packet['path']['samples'])}점 · Pi 수신 대기"
                           if self.preview is not None else '모의 경로 형식 확인 필요')
            self.changed.emit()
        elif packet.get('event') == 'ready':
            candidate = dict(packet)
            if self.preview:
                candidate.update({key: self.preview[key] for key in ('path', 'home_world', 'target_world')})
            expected = self.preview.get('plan_sha256') if self.preview else None
            valid = (not self.start_sent and expected is not None
                     and packet.get('plan_sha256') == expected and self.valid_preview(candidate)
                     and self.valid_transport(packet) and type(packet.get('acknowledged_points')) is int
                     and packet['acknowledged_points'] == 32 and type(packet.get('transmitted_points')) is int
                     and packet['transmitted_points'] == 32)
            self.ready_hash = expected if valid else None
            self.detail = ('경로 32/32 수신 · 30초 안에 모의 출발' if valid else '경로 수신 응답 불일치 · 출발 차단')
            self.changed.emit()
        elif packet.get('event') == 'complete':
            same_plan = self.preview is not None and all(packet.get(key) == self.preview.get(key)
                for key in ('plan_sha256', 'path', 'home_world', 'target_world'))
            self._candidate = packet if same_plan and self.valid_result(packet) else None
            self._complete = self._candidate is not None
            self.detail = str(packet.get('detail', '시험 응답 형식 확인 필요'))[:512]

    def _finish_results(self, detail):
        self.completed_at = time.monotonic()
        self.result, self.preview, self.success = None, None, False
        self.ready_hash, self.start_sent = None, False
        self.detail = detail
        self.changed.emit()

    def _finished(self, exit_code, exit_status):
        self._read_stdout()
        self._read_stderr()
        self.deadline.stop()
        self.kill_timer.stop()
        self.success = (not self._aborted and self._complete and self.start_sent and exit_code == 0
                        and exit_status == QtCore.QProcess.NormalExit)
        self.result = self._candidate if self.success else None
        self.preview = None
        self.ready_hash, self.start_sent = None, False
        self.completed_at = time.monotonic()
        if self.success:
            self.detail = (f"경로 {self.result['acknowledged_points']}/{self.result['transmitted_points']}"
                           ' · 모의 출발 ACK · 정지 ACK')
        elif not self._aborted:
            self.detail = '시험 미완료 · ' + self.detail
        self.changed.emit()
        self.stopped.emit()


class PrepareCheck(ConnectionCheck):
    """Verify the exact local plan in Pi memory, without any flight approval."""
    timeout_ms = 125000
    stop_timeout_ms = 3500  # RF cancel ACK plus bounded local runner cleanup.
    accept_release_after_stop = True
    hold_ack_timeout_s = 3.5

    def __init__(self, parent=None, command=None):
        super().__init__(parent, command or [sys.executable, '-m', 'balloon_locator.station_prepare', '--hold'])
        self.request = self.envelope = self.result = self._candidate = None
        self.expected_hash = None
        self.success = False
        self.detail = 'Pi 경로 확인 대기 · 비행 미준비'
        self._payload = b''
        self.held = False
        self.release = None
        self._held_at = None
        self._heartbeat_seq = 0
        self._hold_requested = False
        self._hold_link_lost = False
        self.deadline.timeout.disconnect()
        self.deadline.timeout.connect(self._timeout)
        self.process.started.connect(self._send_request)

    def start(self, request):
        if self.running:
            return False
        from .station_prepare import MAX_INPUT, compact, digest, normalize
        self.request = self.envelope = self.result = self._candidate = None
        self.expected_hash, self.success = None, False
        self.held, self.release, self._held_at, self._heartbeat_seq = False, None, None, 0
        self._hold_requested = '--hold' in self.command
        self._hold_link_lost = False
        try:
            self.envelope = normalize(request)
            self._payload = (compact(self.envelope) + '\n').encode()
            if len(self._payload) > MAX_INPUT:
                raise ValueError('prepared_input_too_large')
            self.request = json.loads(self._payload)
            self.expected_hash = digest(self.envelope)
            self.expected_bytes = len(compact(self.envelope).encode())
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self._finish_results('경로 형식 확인 필요 · ' + str(exc))
            return False
        self.detail = '고정 경로 전달 확인 중 · 비행 미준비'
        return super().start()

    def _send_request(self):
        if self._aborted:
            return
        if self.process.write(self._payload) != len(self._payload):
            self.stop('경로를 점검 프로그램에 전달하지 못했습니다')
            return
        if not self._hold_requested:
            self.process.closeWriteChannel()

    def _timeout(self):
        self._hold_link_lost = self._hold_link_lost or self.held
        self.stop('Pi 보관 응답 끊김 · 해제 미확인' if self.held else '시간 초과 · 다시 점검하세요')

    def check_hold(self):
        if self.held and (self._held_at is None or
                          time.monotonic() - self._held_at >= self.hold_ack_timeout_s):
            self._timeout()

    def stop(self, detail='Pi 경로 보관 종료 요청'):
        was_held = self.held
        super().stop(detail + (' · 해제 미확인' if was_held and '해제 미확인' not in detail else ''))

    def _valid_release(self, packet):
        return (self.expected_hash is not None and packet.get('state') == 'released'
                and packet.get('plan_sha256') == self.expected_hash
                and packet.get('held') is False and type(packet.get('remote_cleared')) is bool
                and packet.get('reason') in ('cancelled', 'hold_expired', 'link_lost', 'failed')
                and all(packet.get(key) is False for key in
                        ('flight_ready', 'actual_fc_position_observed', 'execution_enabled', 'retained_after_exit')))

    def _release_detail(self):
        reason = {'cancelled': '취소', 'hold_expired': '30초 대기 종료',
                  'link_lost': '연결 유실', 'failed': '오류'}[self.release['reason']]
        if self._hold_link_lost:
            reason = 'Pi 보관 응답 끊김'
        return ('Pi 경로 보관 종료 · ' + reason + ' · '
                + ('Pi 폐기 확인' if self.release['remote_cleared'] else '해제 미확인')
                + ' · 비행 미준비')

    def _valid_result(self, packet):
        if self.envelope is None:
            return False
        valid = (packet.get('success') is True and packet.get('state') == 'preview_staged'
            and packet.get('curve_validation') == 'finite_pvaj_c2_v1'
            and all(packet.get(key) is False for key in
                    ('flight_ready', 'actual_fc_position_observed', 'execution_enabled', 'retained_after_exit'))
            and packet.get('plan_sha256') == self.expected_hash
            and type(packet.get('acknowledged_segments')) is int
            and packet['acknowledged_segments'] == len(self.envelope['plan']['segments'])
            and type(packet.get('acknowledged_bytes')) is int
            and packet['acknowledged_bytes'] == self.expected_bytes
            and all(packet.get(key) == self.envelope[key] for key in
                    ('field_profile_revision', 'home_source', 'frame_id', 'target_source',
                     'target_stamp_sec', 'home_world', 'target_world')))
        if not valid:
            return False
        elapsed, byte_rate, bit_rate = (packet.get(key) for key in
            ('upload_elapsed_s', 'payload_bytes_per_sec', 'payload_bits_per_sec'))
        try:
            return (all(type(value) in (int, float) and math.isfinite(value) and value > 0
                        for value in (elapsed, byte_rate, bit_rate))
                    and math.isclose(byte_rate, self.expected_bytes / elapsed, rel_tol=1e-9, abs_tol=1e-9)
                    and math.isclose(bit_rate, 8 * byte_rate, rel_tol=1e-9, abs_tol=1e-9))
        except OverflowError:
            return False

    def _handle_packet(self, packet):
        event = packet.get('event')
        if event == 'released':
            if self.release is None and self._valid_release(packet):
                self.held, self._held_at = False, None
                self.release = packet
                if packet['reason'] != 'hold_expired' or not packet['remote_cleared']:
                    self.success, self.result = False, None
                self.deadline.start(self.stop_timeout_ms)  # Await the runner's bounded serial cleanup.
                self.detail = self._release_detail()
                self.changed.emit()
            return
        if self._aborted or self.release is not None:
            return
        if event == 'held':
            self.check_hold()
            if self._aborted:
                return
            remaining, sequence = packet.get('hold_remaining_s'), packet.get('heartbeat_seq')
            if (not self._valid_result(packet) or packet.get('held') is not True
                    or type(packet.get('lease_seconds')) not in (int, float) or packet['lease_seconds'] != 4.
                    or type(remaining) not in (int, float) or not 0 <= remaining <= 30.
                    or type(sequence) is not int or sequence <= self._heartbeat_seq):
                self.stop('Pi 보관 응답 검증 실패 · 해제 미확인')
                return
            self._candidate = self.result = packet
            self._complete = self.success = self.held = True
            self._heartbeat_seq, self._held_at = sequence, time.monotonic()
            self.deadline.start(int(self.hold_ack_timeout_s * 1000))
            self.detail = (f'Pi 경로 보관 · 곡선 검사 통과 · 비행 미준비 · {math.ceil(remaining)}초'
                           f" · 경로 {packet['payload_bytes_per_sec']:.0f} B/s"
                           f" · 업로드 {packet['upload_elapsed_s']:.2f} s")
            self.changed.emit()
        elif event == 'progress':
            if packet.get('plan_sha256', self.expected_hash) != self.expected_hash:
                self.stop('전달 중 경로 해시 불일치 · 확인 취소')
                return
            stage = {'connect': 'Pi 연결 확인 중', 'prepare': '고정 경로 전달 확인 중'}.get(
                packet.get('stage'), 'Pi 경로 확인 중')
            self.detail = stage + ' · 비행 미준비'
            self.changed.emit()
        elif event == 'complete':
            if self._hold_requested or self.held:
                # Hold completion requires a verified release first. An early
                # failure may contain the only useful port/relay startup error.
                failed = (packet.get('success') is False and packet.get('state') in ('failed', 'cancelled')
                          and all(packet.get(key) is False for key in
                                  ('flight_ready', 'actual_fc_position_observed', 'execution_enabled',
                                   'retained_after_exit')))
                detail = (str(packet.get('detail', '준비 프로그램 실패'))[:512] if failed else
                          'Pi 해제 확인 없는 완료 응답')
                self.stop('Pi 경로 준비 실패 · ' + detail)
                return
            self._candidate = packet if self._valid_result(packet) else None
            self._complete = self._candidate is not None
            self.detail = str(packet.get('detail', '완료 응답과 경로 일치 확인 필요'))[:512]

    def _finish_results(self, detail):
        self.completed_at = time.monotonic()
        self.result = self._candidate = None
        self.success = False
        self.held, self._held_at = False, None
        self.detail = detail
        self.changed.emit()

    def _finished(self, exit_code, exit_status):
        self._read_stdout()
        self._read_stderr()
        self.deadline.stop()
        self.kill_timer.stop()
        was_holding = self._hold_requested or self._heartbeat_seq > 0
        self.held, self._held_at = False, None
        self.success = (not self._aborted and self._complete and exit_code == 0
                        and exit_status == QtCore.QProcess.NormalExit
                        and (not was_holding or self.release is not None
                             and self.release['reason'] == 'hold_expired' and self.release['remote_cleared']))
        self.result = self._candidate if self.success else None
        self.completed_at = time.monotonic()
        if self.release is not None:
            self.detail = self._release_detail()
            if self.success:
                self.detail += ' · 경로 수신 확인 이력 유지'
        elif was_holding:
            self.detail += ' · 보관 종료' + (' · 해제 미확인' if '해제 미확인' not in self.detail else '')
        elif self.success:
            self.detail = ('Pi 수신·경로 일치 확인 · 비행 미준비 / 종료 후 보관 안 함'
                           f" · 경로 {self.result['payload_bytes_per_sec']:.0f} B/s"
                           f" · 업로드 {self.result['upload_elapsed_s']:.2f} s")
        elif not self._aborted:
            self.detail = 'Pi 경로 확인 미완료 · ' + self.detail
        self.changed.emit()
        self.stopped.emit()


def clear_opencv_qt_environment():
    """Remove cv2 wheel Qt paths, including those inherited from the parent."""
    cv2_file = getattr(sys.modules.get('cv2'), '__file__', None)
    if not cv2_file:
        # The viewer can inherit cv2's environment without importing cv2 itself.
        spec = importlib.util.find_spec('cv2')
        cv2_file = spec.origin if spec is not None else None
        if not cv2_file:
            return
    qt_root = os.path.join(os.path.dirname(os.path.realpath(cv2_file)), 'qt')
    for key, folder in (('QT_QPA_PLATFORM_PLUGIN_PATH', 'plugins'), ('QT_QPA_FONTDIR', 'fonts')):
        value = os.environ.get(key)
        if value and os.path.realpath(value) == os.path.join(qt_root, folder):
            del os.environ[key]


def arguments(argv=None):
    parser = argparse.ArgumentParser(description='카메라 관측 UI · 명시적 실행 설정 시에만 Pi 비행 제어')
    parser.add_argument('--mode', choices=('usb', 'ethernet', 'sensor-sim'), required=True)
    parser.add_argument('--execution-config', help='검증한 현장 기준·FC 포트 실행 설정 (기본 비활성)')
    parser.add_argument('--image-topic')
    parser.add_argument('--preview-topic', help='Ethernet 원본 미리보기: 보정 영상이 없을 때만 표시')
    parser.add_argument('--aiming-topic', default='/balloon/aiming_target')
    parser.add_argument('--mirror-view', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--pi-host', default=os.environ.get('BALLOON_PI_HOST', 'balloon-pi'))
    parser.add_argument('--telemetry-device', default=os.environ.get('BALLOON_TELEMETRY_DEVICE',
        '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'))
    parser.add_argument('--telemetry-baud', type=int,
                        default=os.environ.get('BALLOON_TELEMETRY_BAUD', '57600'))
    parser.add_argument('--status-transport', choices=('telemetry',), default='telemetry',
                        help='FC 상태: Pi 상시 중계 → RF 수신 (SSH 사용 안 함)')
    parser.add_argument('--map-config', default=os.environ.get('BALLOON_MAP_CONFIG', str(_default_map_config() or '')),
                        help='지도에 추정 경로를 그릴 카메라 기준 좌표(mavlink_bridge_node cam_lat_deg/cam_lon_deg)가 있는 YAML')
    return parser.parse_args(argv)


def _default_map_config():
    relative = Path('share/balloon_locator/config/balloon_locator.yaml')
    candidates = [Path(__file__).resolve().parent.parent/'config/balloon_locator.yaml']
    candidates.extend(Path(prefix)/relative for prefix in os.environ.get('AMENT_PREFIX_PATH', '').split(os.pathsep) if prefix)
    return next((path for path in candidates if path.is_file()), None)


def _file_sha256(filename):
    if not filename:
        return None
    digest = hashlib.sha256()
    try:
        path = Path(filename).expanduser()
        if not path.is_file():
            return None
        with path.open('rb') as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
    except (OSError, RuntimeError):
        return None
    return digest.hexdigest()


class StationNode(camera_node(ExperimentNode)):
    def __init__(self, mode, image_topic=None, mirror_view=True, aiming_topic='/balloon/aiming_target',
                 preview_topic=None, **kwargs):
        self.station_mode, self.mirror_view = mode, mirror_view
        self.expected_airframe = ('quadtailsitter' if mode != 'sensor-sim'
                                  and os.environ.get('BALLOON_FIELD_AIRFRAME') == 'quadtailsitter' else None)
        self.recording_sources = dict(
            expected_airframe=self.expected_airframe,
            station_ui_sha256=_file_sha256(__file__),
            code_commit=os.environ.get('BALLOON_RECORD_COMMIT') or None,
            model_sha256=_file_sha256(os.environ.get('BALLOON_RECORD_MODEL')) if mode == 'usb' else None,
            calibration_sha256=_file_sha256(os.environ.get('BALLOON_RECORD_CALIBRATION')) if mode == 'usb' else None)
        self.usb_status, self.usb_received = {}, None
        self._usb_display_from_ns = 0  # None while an explicit video fault is unresolved.
        self.recorded_station_key = None
        self.video_recorder = StationVideoRecorder()
        self.sensor_detections = None
        self.sensor_tracking_targets = None
        self.yolo_proposals = None
        self.visual_target = None
        self.preview_image = self.preview_received = None
        self.preview_fallback_active = False
        self.image_format_error = False
        self.approval_pending = False
        self.pending_broadcast_request = None
        self.broadcast_request_stamp = None
        self.usb_command_sequence = 0
        self.usb_pending = None
        overrides = list(kwargs.pop('parameter_overrides', []))
        if mode != 'sensor-sim' and not any(value.name == 'record_dir' for value in overrides):
            overrides.append(Parameter('record_dir', value=str(Path.home() / 'Videos' / 'balloon-station')))
        overrides += [Parameter('static_flight_mode', value=True),
                      Parameter('use_sim_time', value=mode == 'sensor-sim'),
                      Parameter('mirror_view', value=mirror_view)]
        super().__init__(parameter_overrides=overrides, **kwargs)
        unused_images = {'/jol/camera/annotated'}
        if mode != 'sensor-sim':
            unused_images.update(('/jol/onboard_camera/image_raw', '/jol/onboard_camera/annotated'))
        for subscription in list(self.subscriptions):
            if subscription.topic_name in unused_images:
                self.destroy_subscription(subscription)
        self.image_history = deque(maxlen=3)
        # Inherited layout expects these clients, but this adapter never calls
        # their send_command path, including shortcuts and direct requests.
        self.command_message = '영상·좌표 관측 전용 · 기체 경로 및 비행 제어 연결 안 됨'
        self.image_topic = image_topic or ('/jol/camera/image_raw' if mode == 'sensor-sim' else '/camera/image_raw')
        self.create_subscription(Image, self.image_topic, self.receive_image, qos_profile_sensor_data)
        self.preview_topic = preview_topic or '/camera/preview'
        if mode == 'ethernet' and self.preview_topic != self.image_topic:
            self.create_subscription(Image, self.preview_topic, self.receive_preview, qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, '/balloon/detections', self.receive_detections, 1)
        if mode == 'usb':
            self.create_subscription(Detection2DArray, '/balloon/tracking_target', self.receive_tracking_targets, 1)
            self.create_subscription(Detection2DArray, '/balloon/yolo_proposals', self.receive_yolo_proposals, 1)
            self.create_subscription(Detection2DArray, '/balloon/visual_target', self.receive_visual_target, 1)
        elif mode == 'ethernet':
            self.create_subscription(Detection2DArray, aiming_topic, self.receive_visual_target, 1)
        self.create_subscription(String, '/balloon/usb_status', self.receive_usb_status, 1)
        self.approve_pub = self.create_publisher(Bool, '/balloon/launch_approved', 1) if mode == 'ethernet' else None
        self.usb_command_pub = self.create_publisher(String, '/balloon/usb_command', 1) if mode == 'usb' else None

    def receive_detections(self, message):
        self.sensor_detections = message

    def check_clock(self):
        reset = super().check_clock()
        if reset:
            self.preview_image = self.preview_received = None
            if self._usb_display_from_ns is not None:
                self._usb_display_from_ns = 0
        return reset

    def _store_image(self, message):
        # Wait for a fresh reader status after both streams went quiet.
        # A status-only outage must not hide a continuing local preview.
        if self.station_mode == 'usb' and 'capture_session' in self.usb_status:
            last = self.received.get('image')
            if (last is None or time.monotonic_ns() - last > 500_000_000) and not self.current_usb_status():
                self._usb_display_from_ns = None
        super()._store_image(message)
        self.video_recorder.submit(message)

    def receive_preview(self, message):
        self.check_clock()
        if self._new_camera_frame(message, self.preview_image, min(.5, self.stale_timeout)):
            self.preview_image, self.preview_received = message, time.monotonic_ns()

    def receive_tracking_targets(self, message):
        self.sensor_tracking_targets = message

    def receive_yolo_proposals(self, message):
        # Display only: never enter display_detections, coordinate or control paths.
        self.yolo_proposals = message

    def receive_visual_target(self, message):
        # USB predictions or Ethernet observations: display-only in this UI.
        self.visual_target = message
        if self.station_mode in ('usb', 'ethernet'):
            self.received['aiming'] = time.monotonic_ns()

    def display_visual_target(self, image):
        target = self.visual_target if self.station_mode in ('usb', 'ethernet') else None
        if (image is None or target is None or len(target.detections) != 1
                or target.header.frame_id != image.header.frame_id):
            return None
        delay = image_stamp(image) - image_stamp(target)
        # Keep a display box through brief inference jitter, without changing
        # its observation time or the coordinate/control freshness checks.
        if not (-1e-6 <= delay <= .25 + 1e-6 if self.station_mode == 'usb' else abs(delay) < 1e-6):
            return None
        if not current_frame(
                target, self.received.get('aiming'), self.clocks()['sim_stamp'], min(.5, self.stale_timeout)):
            return None
        detection = target.detections[0]
        box = detection.bbox
        cx, cy, width, height = box.center.position.x, box.center.position.y, box.size_x, box.size_y
        allowed_ids = (('yolo_observed', 'opencv_observed') if self.station_mode == 'ethernet'
                       else ('yolo_detected', 'yolo_predicted'))
        if (detection.id not in allowed_ids or not detection.results
                or not all(math.isfinite(v) for v in (cx, cy, width, height))
                or min(width, height) <= 0 or cx - width / 2 < 0 or cy - height / 2 < 0
                or cx + width / 2 > image.width or cy + height / 2 > image.height):
            return None
        score = detection.results[0].hypothesis.score
        return detection if math.isfinite(score) and 0 <= score <= 1 else None

    def display_detections(self):
        """Tracking boxes may aid the preview but never supply metric observations."""
        measured, tracked = self.sensor_detections, self.sensor_tracking_targets
        if self.station_mode == 'usb' and tracked is not None and (
                measured is None or image_stamp(tracked) >= image_stamp(measured)):
            measured_now = (measured is not None and bool(measured.detections)
                            and measured.header.frame_id == tracked.header.frame_id
                            and abs(image_stamp(measured) - image_stamp(tracked)) < 1e-6)
            return tracked, not measured_now
        return measured, False

    def receive_usb_status(self, message):
        try:
            packet = json.loads(message.data, parse_constant=lambda _: None)
            if not isinstance(packet, dict):
                raise ValueError('status must be an object')
            previous_control = self.usb_status.get('gimbal_control')
            current_control = packet.get('gimbal_control')
            if self.station_mode == 'usb':
                session = self.usb_status.get('usb_session_id')
                reader = self.usb_status.get('capture_session')
                changed = (session is not None and session != packet.get('usb_session_id')
                           or reader is not None and reader != packet.get('capture_session'))
                if changed or (isinstance(previous_control, dict) and isinstance(current_control, dict)
                        and previous_control.get('zoom_generation') is not None
                        and previous_control.get('zoom_generation') != current_control.get('zoom_generation')):
                    self.visual_target = None
                # USB frames carry this laptop's capture time. Discard buffered frames
                # from before recovery even when callbacks arrive out of order.
                video = packet.get('video')
                if (video not in (None, 'live') or packet.get('capture') not in (None, 'streaming')
                        or changed and video != 'live'):
                    self._usb_display_from_ns = None
                elif changed or self._usb_display_from_ns is None and video == 'live':
                    self._usb_display_from_ns = self.get_clock().now().nanoseconds
                    self.camera_epoch += 1
            self.usb_status, self.usb_received = packet, time.monotonic_ns()
            if self.station_mode == 'usb' and self.usb_pending is not None:
                pending, ack = self.usb_pending, packet.get('usb_command_ack')
                if packet.get('usb_session_id') != pending['session_id']:
                    self.usb_pending = None
                    self.command_message = '카메라 앱 세션 변경 · 이전 요청 결과 미확인'
                elif (isinstance(ack, dict) and type(ack.get('sequence')) is int
                      and ack['sequence'] == pending['sequence']):
                    self.usb_pending = None
                    self.command_message = ('카메라 앱 요청 수락 · ' if ack.get('accepted') is True
                                            else '카메라 앱 요청 거부 · ') + str(ack.get('reason', ''))
            if self.recorder.active:
                self.recorder.write('telemetry.jsonl', dict(self.clocks(), topic='/balloon/usb_status', data=packet))
        except (ValueError, TypeError):
            if self.station_mode == 'usb' and 'capture_session' in self.usb_status:
                self._usb_display_from_ns = None
            self.usb_status, self.usb_received = {}, None

    def current_usb_status(self):
        if self.usb_received is None:
            return {}
        elapsed = (time.monotonic_ns() - self.usb_received) * 1e-9
        if not 0 <= elapsed <= self.stale_timeout:
            return {}
        packet = self.usb_status
        age = packet.get('result_age_sec')
        # Transport/status liveness is separate from the USB measurement's
        # 500 ms lifetime. Keep video and diagnostics when only coordinates expire.
        if self.station_mode == 'usb' and packet.get('coordinate_valid') is True and not (
                type(age) in (int, float) and math.isfinite(age) and age >= 0
                and age + elapsed <= .5):
            return dict(packet, coordinate_valid=False, coordinate_reason='measurement_stale',
                        optical_xyz_m=None, range_m=None)
        return packet

    def current_photo_range(self, image):
        packet = self.current_usb_status()
        photo = packet.get('photo_range')
        visual = self.display_visual_target(image)
        return photo if (packet.get('photo_test') is True and isinstance(photo, dict)
            and visual is not None and visual.id == 'yolo_detected'
            and self.visual_target.header == image.header
            and photo.get('basis') == 'assumed_size_and_fov_photo_test'
            and photo.get('frame_id') == image.header.frame_id
            and type(photo.get('stamp')) in (int, float) and math.isfinite(photo['stamp'])
            and abs(photo['stamp'] - image_stamp(image)) < 1e-6
            and type(photo.get('range_m')) in (int, float)
            and math.isfinite(photo['range_m']) and photo['range_m'] > 0) else None

    def recording_context(self):
        context = super().recording_context()
        context.update(self.recording_sources, trial_id=os.environ.get('BALLOON_TRIAL_ID') or None,
            run_kind='simulation' if self.station_mode == 'sensor-sim' else 'unverified',
            gzip_telemetry=os.environ.get('BALLOON_LOG_GZIP') == '1',
            metadata_origin='ROS reports and file digests at UI startup. Git HEAD does not include local edits. '
                            'File identity does not verify calibration accuracy or hardware use.')
        context['telemetry_topics']['usb'] = '/balloon/usb_status'
        context['telemetry_topics'].update(fc_monitor='local/fc_status', execution='local/execution_status',
                                           rtl='local/rtl_status')
        context.update(station_mode=self.station_mode,
            aircraft_control_source='separate execution process; connection evidence in local/execution_status',
            local_status_topics='local/* names are UI child protocol records, not ROS subscriptions',
            gimbal_video=self.video_recorder.context() if self.video_recorder.directory else None,
            station_csv='Optical XYZ and NED are separate; invalid/stale coordinates are blank. '
                        'Photo range is an assumed-size/FOV estimate, never a flight coordinate. '
                        'CSV samples changed displayed observations/status at up to 10 Hz; '
                        'JSONL retains decoded source packets, including invalid candidates; nonfinite JSON numbers become null.')
        return context

    def start_recording(self, directory, method='qt_button'):
        self.recorded_station_key = None
        self.video_recorder.close()
        self.video_recorder = StationVideoRecorder()
        return super().start_recording(directory, method)

    def stop_recording(self, method='qt_button'):
        self.video_recorder.close()
        self.recorder.update_context(self.recording_context())
        return super().stop_recording(method)

    def destroy_node(self):
        self.video_recorder.close()
        if self.recorder.active:
            self.stop_recording(method='node_destroy')
        return super().destroy_node()

    @staticmethod
    def _recorded_position(flag, xyz, reason, frame):
        if flag is not True:
            return False, reason or ('invalid_unreported' if flag is False else 'status_stale_or_waiting')
        if not vector(xyz):
            return False, frame + ('_missing' if xyz is None else '_invalid')
        return True, reason or 'valid'

    def station_recording_row(self, usb, observation, image):
        """Use the display's freshness gates without treating predictions as observations."""
        row = dict(self.clocks(), mode=self.station_mode, position_observed=False,
                   coordinate_valid=False, image_stamp=image_stamp(image) if image is not None else None)
        if self.station_mode == 'usb':
            valid, reason = self._recorded_position(usb.get('coordinate_valid'), usb.get('optical_xyz_m'),
                                                    usb.get('coordinate_reason'), 'optical_xyz')
            row.update(coordinate_frame=usb.get('coordinate_frame', 'camera_optical'),
                       coordinate_valid=valid, coordinate_reason=reason,
                       position_observed=valid, result_source_sequence=usb.get('result_source_sequence'))
            if valid:
                row.update(zip(('optical_x_m', 'optical_y_m', 'optical_z_m'), usb['optical_xyz_m']))
                # A newer preview may already be on screen while inference finishes.
                received = usb.get('result_received_ns')
                if (usb.get('timestamp_basis') == 'host_receive'
                        and type(received) is int and 0 < received < 2**63):
                    row['position_stamp'] = received * 1e-9
                distance = usb.get('range_m')
                if type(distance) in (int, float) and math.isfinite(distance) and distance > 0:
                    row['range_m'] = distance
            photo = self.current_photo_range(image)
            if photo is not None:
                row.update(photo_range_m=photo['range_m'], photo_range_basis=photo['basis'])
            source = (usb.get('result_source_sequence'), photo.get('stamp') if photo else None)
        else:
            stamp = observation.get('measurement_stamp')
            measurement_current = (type(stamp) in (int, float) and math.isfinite(stamp)
                                   and -.05 <= row['sim_stamp'] - stamp <= self.stale_timeout)
            valid, reason = self._recorded_position(observation.get('valid'), observation.get('ned'),
                                                    observation.get('reason'), 'ned')
            if self.preview_fallback_active:
                valid, reason = False, 'uncalibrated_preview'
            elif valid and not measurement_current:
                valid, reason = False, 'measurement_stale_or_invalid'
            row.update(coordinate_frame='NED', coordinate_valid=valid, position_observed=valid,
                       coordinate_reason=reason,
                       status_stamp=observation.get('stamp'), position_stamp=observation.get('measurement_stamp'))
            if valid:
                row.update(zip(('ned_x_m', 'ned_y_m', 'ned_z_m'), observation['ned']))
            source = observation.get('measurement_stamp', observation.get('stamp'))
        # Clocks and live preview frames do not turn an old measurement into a new one.
        key = (source, tuple((key, value) for key, value in row.items() if key not in
               ('wall_time', 'monotonic_ns', 'sim_stamp', 'image_stamp', 'status_stamp')))
        if valid:
            row['position_source_age_s'] = source_age(row['sim_stamp'], row.get('position_stamp'))
        return row, key

    def video_issue(self):
        """Short, current diagnostics only. Do not render arbitrary device log text."""
        if self.image_format_error:
            return '영상 형식 오류'
        if self.station_mode != 'usb':
            return ''
        packet = self.current_usb_status()
        if packet.get('video') == 'repeated_image':
            return '반복 영상 / 검출 중지'
        capture = packet.get('capture')
        if not isinstance(capture, str):
            return ''
        status = capture.lower()
        for keyword, label in (
                ('device or resource busy', '다른 앱에서 카메라 사용 중'),
                ('permission denied', '카메라 접근 권한 없음'),
                ('operation not permitted', '카메라 접근 권한 없음'),
                ('input/output error', 'USB 영상 입출력 오류'),
                ('identity changed', '캡처 장치 변경 · 기존 장치와 포트 확인'),
                ('identity unavailable', '캡처 장치 정보 미확인'),
                ('native source size', '영상 원본 해상도 확인 필요'),
                ('native-size metadata', '영상 원본 해상도 정보 오류'),
                ('disconnected', 'USB 연결 끊김'),
                ('no such device', 'USB 연결 끊김'),
                ('frame stale', '영상 수신 지연'),
                ('eof', 'USB 영상 입력 종료'),
                ('stalled', '영상 수신 정지'),
                ('invalid argument', '영상 입력 설정 오류'),
                ('operation not supported', '영상 입력 방식 미지원'),
                ('no space left on device', 'USB 자원 부족')):
            if keyword in status:
                return label
        return ''

    def display_image(self):
        self.preview_fallback_active = False
        self.image_format_error = False
        msg = self.latest_image
        if self.station_mode == 'usb':
            if self._usb_display_from_ns is None or msg is None:
                return None
            stamp = msg.header.stamp
            if stamp.sec * 1_000_000_000 + stamp.nanosec < self._usb_display_from_ns:
                return None
        timeout = self.stale_timeout if self.station_mode == 'sensor-sim' else min(.5, self.stale_timeout)
        detection, _ = self.display_detections()
        if (self.station_mode in ('usb', 'ethernet') and self.visual_target is not None
                and self.visual_target.detections and (detection is None
                or image_stamp(self.visual_target) >= image_stamp(detection))):
            detection = self.visual_target
        # USB inference completes after newer raw frames arrive. Never rewind the
        # live image to match it; only the display-only visual box may lag briefly.
        now = self.clocks()['sim_stamp']
        if (self.station_mode != 'usb' and msg is not None and detection is not None
                and -.05 <= image_stamp(msg) - image_stamp(detection) <= .25):
            msg = next((image for image, received in reversed(self.image_history)
                if image.header.frame_id == detection.header.frame_id
                and abs(image_stamp(image) - image_stamp(detection)) < 1e-6
                and current_frame(image, received, now, timeout)), msg)
        if current_frame(msg, self.image_received_ns(msg), now, timeout):
            if valid_image_layout(msg):
                return msg
            self.image_format_error = True
        if self.station_mode == 'ethernet' and current_frame(
                self.preview_image, self.preview_received, now, timeout):
            self.image_format_error = not valid_image_layout(self.preview_image)
            if not self.image_format_error:
                self.preview_fallback_active = True
                return self.preview_image
        return None

    def static_lock_annotation(self):
        return None

    def static_action_allowed(self, action):
        if self.station_mode == 'usb':
            packet = self.current_usb_status()
            control, session = packet.get('gimbal_control'), packet.get('usb_session_id')
            if (action not in USB_ACTIONS or not isinstance(control, dict)
                    or not isinstance(session, str) or not session
                    or packet.get('gimbal') not in ('waiting', 'ready', 'tracking', 'idle',
                        'patrolling', 'centering', 'zooming', 'locked', 'blocked',
                        'lock_lost', 'reacquiring')):
                return False
            if action == 'static_abort':
                return True  # A stop can supersede an unacknowledged camera request.
            if self.usb_pending is not None:
                return False
            if action == 'static_start_acquisition':
                return control.get('lock_requested') is not True
            if action == 'static_lock':
                return control.get('can_lock') is True and control.get('lock_requested') is not True
            return control.get('lock_requested') is True
        if self.station_mode != 'ethernet':
            return False
        _, bridge = self.station_packets()
        if action == 'static_unlock':
            return True  # Revocation remains available even after a link loss.
        self.display_image()  # Approval must not depend on the last UI refresh.
        return (action == 'static_lock' and self.pending_broadcast_request is None
                and not self.preview_fallback_active
                and bridge.get('coordinate_valid') is True
                and bridge.get('approval_state') in ('waiting', 'cancelled'))

    def request_command(self, action):
        if not self.static_action_allowed(action):
            self.command_message = ('요청 차단 · 최신 짐벌 상태와 관측 락 조건을 확인하세요' if
                self.station_mode == 'usb' and action in USB_ACTIONS else
                '요청 차단 · 좌표 송신 취소 확인 후 재승인하세요' if
                self.station_mode == 'ethernet' and action == 'static_lock' else
                '요청 차단 · 센서 UI에는 기체 비행 제어가 연결되어 있지 않습니다')
            return
        if self.station_mode == 'usb':
            self._send_usb_request(USB_ACTIONS[action])
            return
        approved = action == 'static_lock'
        self.broadcast_request_stamp = self.get_clock().now().nanoseconds * 1e-9
        self.pending_broadcast_request = 'approve' if approved else 'cancel'
        self.approve_pub.publish(Bool(data=approved))
        self.approval_pending = approved
        self.command_message = ('좌표 송신 승인 요청 · 브리지 수락 대기' if approved else
                                '좌표 송신 취소 요청 · 브리지 취소 확인 후 재승인 가능 · 기체 비행 중단 명령은 아님')

    def _send_usb_request(self, action, **values):
        packet = self.current_usb_status()
        ack = packet.get('usb_command_ack')
        acknowledged = ack.get('sequence', 0) if isinstance(ack, dict) else 0
        self.usb_command_sequence = max(self.usb_command_sequence,
            acknowledged if type(acknowledged) is int else 0) + 1
        request = dict(session_id=packet['usb_session_id'], sequence=self.usb_command_sequence,
                       stamp=self.get_clock().now().nanoseconds * 1e-9, action=action, **values)
        self.usb_command_pub.publish(String(data=json.dumps(request, allow_nan=False)))
        self.usb_pending = dict(request, deadline=time.monotonic() + 3.)
        self.command_message = '카메라 앱 요청 중 · 수락 응답 대기 · 기체 명령 전송 없음'

    def request_diameter(self, diameter_m):
        packet = self.current_usb_status()
        if (self.station_mode != 'usb' or packet.get('diameter_editable') is not True
                or not isinstance(packet.get('usb_session_id'), str) or not packet['usb_session_id']
                or self.usb_pending is not None or type(diameter_m) not in (int, float)
                or not math.isfinite(diameter_m) or not .01 <= diameter_m <= 5.):
            self.command_message = '지름 변경 불가 · 연결 상태 또는 교정 프로필 확인'
            return False
        self._send_usb_request('set_diameter', diameter_m=float(diameter_m))
        return True

    def send_command(self, action):
        # Explicitly block inherited direct entrypoints as well as UI buttons.
        self.request_command(action)

    def poll_command(self):
        if self.station_mode != 'usb':
            return super().poll_command()
        if self.usb_pending is not None and time.monotonic() >= self.usb_pending['deadline']:
            self.usb_pending = None
            self.command_message = '카메라 앱 응답 시간 초과 · 적용 여부 미확인 · 기체 명령 전송 없음'

    def station_packets(self):
        if self.station_mode == 'usb':
            return {}, {}
        observation, bridge = self.coordinate_status()
        if self.station_mode == 'sensor-sim':
            return observation, {}
        if 'approval_state' not in bridge:
            bridge = {}
        state = bridge.get('approval_state')
        if self.pending_broadcast_request and bridge.get('stamp', -math.inf) >= self.broadcast_request_stamp:
            acknowledged = (state == 'cancelled' if self.pending_broadcast_request == 'cancel' else
                            state not in (None, 'waiting', 'cancelled', 'not_required'))
            if acknowledged:
                self.pending_broadcast_request = None
                self.approval_pending = False
                self.command_message = ('브리지 취소 확인 · 유효 좌표를 다시 승인할 수 있습니다' if state == 'cancelled' else
                                        '브리지 승인 확인 · 좌표 전송 상태를 확인하세요' if state == 'approved' else
                                        '브리지 승인 해제 · 좌표 송신 취소 확인 후 재승인하세요')
        return observation, bridge


class StationDashboard(camera_dashboard(Dashboard)):
    def __init__(self, node, start_timer=True, preflight_command=None, rehearsal_command=None, prepare_command=None,
                 execution_config=None, execution_command=None, monitor_command=None):
        self._launch_recording_pending = None
        self._recorded_status_session = None
        self._recorded_status_keys = {}
        super().__init__(node, start_timer=start_timer)
        label = {'usb': 'USB 실물', 'ethernet': 'Ethernet 실물', 'sensor-sim': '센서 시뮬레이션'}[node.station_mode]
        self.setWindowTitle(APP_NAME + ' · ' + label)
        self.findChild(QtWidgets.QLabel, 'titleLabel').setText(APP_NAME + ' / ' + label)
        self.static_buttons['static_lock'].setText('좌표 송신 승인')
        self.static_buttons['static_unlock'].setText('좌표 송신 취소')
        self.static_buttons['static_lock'].setToolTip('현재 유효 NED 좌표를 고정하여 전송하도록 요청합니다. 기체 이륙 명령이 아닙니다.')
        self.static_buttons['static_unlock'].setToolTip('좌표 전송 승인을 취소합니다. 기체 비행 중단 명령이 아닙니다.')
        for action in ('static_launch', 'static_abort', 'static_preview', 'static_reset', 'static_start_acquisition'):
            self.static_buttons[action].setToolTip('이 관측 UI에는 해당 기체 제어 기능이 연결되어 있지 않습니다.')
        if node.station_mode == 'usb':
            for action, label in [('static_start_acquisition', '순찰 시작'), ('static_abort', '짐벌 정지'),
                                  ('static_lock', '좌표 락 · 5.5×'), ('static_unlock', '락 해제'),
                                  ('static_preview', '경로 준비')]:
                self.static_buttons[action].setText(label)
                self.static_buttons[action].setToolTip(label + ' 요청 · 실제 기체 명령 전송 없음')
            self.static_buttons['static_lock'].setToolTip('5.5× 관측 락 요청 · 실측 좌표는 보정 검증 후 별도 확정')
        self.target_card.layout().itemAt(0).widget().setText('입력 영상')
        self.speed_card.layout().itemAt(0).widget().setText('좌표 상태')
        self.distance_card.layout().itemAt(0).widget().setText('고정점 편차')
        self.observation_card.layout().itemAt(0).widget().setText('좌표 전송')
        if node.station_mode in ('usb', 'ethernet'):
            self._build_field_layout(preflight_command, rehearsal_command, prepare_command,
                                     execution_config, execution_command, monitor_command)
            if start_timer and node.station_mode == 'usb':
                self._auto_check_deadline = time.monotonic() + 10.
                self._auto_check_timer.start(250)
        self.refresh()

    def _build_field_layout(self, preflight_command, rehearsal_command, prepare_command,
                            execution_config=None, execution_command=None, monitor_command=None):
        self.setWindowTitle(APP_NAME)
        self.setMinimumSize(960, 700)
        self.resize(1440, 900)
        # Dark operational theme: near-black canvas, gray ladder, hairline rules, small radii.
        # Green only marks a passed check; red only marks failures and stop/return actions.
        self.setStyleSheet(self.styleSheet() + '''
            QWidget { background:#1e2124; color:#f5f5f5; font-family:"Pretendard"; font-size:14px; }
            QFrame[role="panel"] { background:#26292d; border:1px solid #45484d; border-radius:2px; }
            QLabel { background:transparent; }
            QLabel[role="muted"] { color:#aaaaaa; }
            QLabel[role="sectionTitle"] { background:transparent; color:#aaaaaa; padding:6px 2px; font-size:13px; font-weight:600;
                                          border-bottom:1px solid #45484d; }
            QLabel[role="linkBadge"] { background:transparent; color:#aaaaaa; border:1px solid #45484d; border-radius:4px;
                                       padding:5px 8px; font-size:12px; font-weight:600; }
            QLabel#titleLabel { font-size:28px; font-weight:400; color:#f5f5f5; }
            QLabel[role="caption"] { color:#aaaaaa; font-size:11px; font-weight:600; padding-bottom:5px; }
            QLabel[checkState="pass"] { color:#f5f5f5; }
            QLabel[checkState="fail"] { color:#ff4136; }
            QLabel[checkState="stale"], QLabel[checkState="skip"] { color:#c9a75a; }
            QLabel[checkState="running"] { color:#aaaaaa; }
            QLabel[role="linkBadge"][checkState="pass"] { border-left:4px solid #2b5945; }
            QLabel[role="linkBadge"][checkState="fail"] { border-color:#ff4136; }
            QPushButton { background:transparent; color:#f5f5f5; border:1px solid #5c5f64; border-radius:4px;
                          padding:8px 14px; font-weight:600; }
            QPushButton:hover { background:#2f3236; border-color:#aaaaaa; }
            QPushButton:pressed { background:#383b40; }
            QPushButton:focus { border:2px solid #f5f5f5; }
            QPushButton:checked { background:#2f3236; border-color:#f5f5f5; }
            QPushButton:disabled { background:transparent; color:#767676; border-color:#34373b; }
            QPushButton#staticLaunchButton, QPushButton#resumeAutoButton { background:#f5f5f5; color:#1e2124; border-color:#f5f5f5; }
            QPushButton#staticLaunchButton:hover, QPushButton#resumeAutoButton:hover { background:#ffffff; }
            QPushButton#staticLaunchButton:disabled, QPushButton#resumeAutoButton:disabled {
                background:transparent; color:#767676; border-color:#34373b; }
            QPushButton#staticAbortButton { color:#ff4136; border-color:#ff4136; }
            QPushButton#staticAbortButton:hover { background:rgba(255,65,54,0.12); }
            QPushButton#staticAbortButton:disabled { color:#767676; border-color:#34373b; background:transparent; }
            QAbstractSpinBox, QPlainTextEdit { background:#2f3236; color:#f5f5f5; border:1px solid #45484d; border-radius:4px; padding:4px 6px; }
            QAbstractSpinBox:focus, QPlainTextEdit:focus { border:1px solid #f5f5f5; }
            QScrollArea { background:transparent; border:none; }
            QTabWidget::pane { background:#26292d; border:1px solid #45484d; border-radius:2px; }
            QTabBar::tab { background:transparent; color:#aaaaaa; border:none; border-bottom:2px solid transparent;
                           padding:8px 12px; font-weight:600; }
            QTabBar::tab:selected { color:#f5f5f5; border-bottom:2px solid #f5f5f5; }
            QTabBar::tab:hover { color:#f5f5f5; }
            QSplitter::handle { background:#45484d; }
            QSplitter::handle:hover { background:#aaaaaa; }
            QToolTip { background:#2f3236; color:#f5f5f5; border:1px solid #45484d; padding:4px 6px; }
            QToolBar#fieldToolbar { background:#26292d; border:1px solid #45484d; border-radius:2px; padding:4px 6px; spacing:6px; }
            QToolBar#fieldToolbar::separator { background:#45484d; width:1px; margin:4px 8px; }
            QWidget#toolbarSpacer { background:transparent; }
            QLabel[role="toolbarGroup"] { color:#767676; font-size:11px; font-weight:600; padding:0 4px 0 2px; }
            QFrame#statusStrip { background:#26292d; border:1px solid #45484d; border-radius:2px; }
            QLabel[role="stripName"] { color:#767676; font-size:11px; font-weight:600; }
            QLabel[role="stripValue"] { color:#f5f5f5; font-size:13px; }
            QLabel[role="stripValue"][observationHeld="true"] { color:#8d8d8d; }
            QTabWidget#pathTabs::pane { border:none; }
        ''')
        # Reuse the existing feed widgets and command buttons. The old dashboard
        # remains hidden so its diagnostics/recording and safety gates stay intact.
        self._legacy_central = self.takeCentralWidget()
        self._legacy_central.setParent(self)
        self._legacy_central.hide()
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        header = QtWidgets.QHBoxLayout()
        title = self.findChild(QtWidgets.QLabel, 'titleLabel')
        title.setText(APP_NAME)
        _tracking(title, -0.6)
        header.addWidget(title)
        self._tailsitter_station = self.node.expected_airframe == 'quadtailsitter'
        subtitle = QtWidgets.QLabel('기준 기체 · 4로터 테일시터' if self._tailsitter_station
                                    else 'GROUND CONTROL STATION')
        subtitle.setTextFormat(QtCore.Qt.RichText)
        if self._tailsitter_station:
            subtitle.setToolTip('실험 기준 기종입니다. 현재 수신 기종은 기체 상태의 FC 보고 기종에서 확인하세요.')
        subtitle.setProperty('role', 'caption')
        _tracking(subtitle, 1.5)
        header.addSpacing(10)
        header.addWidget(subtitle, 0, QtCore.Qt.AlignBottom)
        header.addStretch()
        self.connection_labels = {}
        for key, label in CONNECTION_CHECKS.items():
            widget = QtWidgets.QLabel(label + ' 대기')
            widget.setObjectName('connection_' + key)
            widget.setProperty('role', 'linkBadge')
            widget.setAlignment(QtCore.Qt.AlignCenter)
            widget.setMinimumWidth(110 if key != 'telemetry' else 154)
            self.connection_labels[key] = widget
            header.addWidget(widget)
        layout.addLayout(header)

        old_panels = self.content_splitter.widget(0)
        gimbal_panel, world_panel = old_panels.widget(0), old_panels.widget(2)
        box = gimbal_panel.layout()
        box.setContentsMargins(8, 4, 8, 4)
        box.setSpacing(4)
        video_title = box.itemAt(0).widget()
        video_title.setText('짐벌 카메라')
        video_title.setProperty('role', 'sectionTitle')
        _tracking(video_title, .4)
        self.field_video_meta = box.itemAt(1).widget()
        self.field_video_meta.setText('미연결')
        self.field_video_meta.setWordWrap(False)
        box.removeWidget(video_title)
        box.removeWidget(self.field_video_meta)
        video_header = QtWidgets.QHBoxLayout()
        video_header.addWidget(video_title)
        video_header.addWidget(self.field_video_meta, 1, QtCore.Qt.AlignRight)
        box.insertLayout(0, video_header)
        self.camera_summary.hide()
        box.removeWidget(self.camera_label)
        self.camera_viewport = CameraViewport(self.camera_label, self.preview_timing)
        box.insertWidget(1, self.camera_viewport, 1)
        diameter_controls = QtWidgets.QWidget()
        diameter_row = QtWidgets.QHBoxLayout(diameter_controls)
        diameter_row.setContentsMargins(0, 0, 0, 0)
        diameter_row.addWidget(QtWidgets.QLabel('풍선 지름'))
        self.diameter_input = QtWidgets.QDoubleSpinBox()
        self.diameter_input.setObjectName('balloonDiameterCm')
        self.diameter_input.setAccessibleName('풍선 가로 지름 센티미터')
        self.diameter_input.setRange(1., 500.)
        self.diameter_input.setDecimals(1)
        self.diameter_input.setSuffix(' cm')
        self.diameter_input.setValue(20.)
        self.diameter_input.setMaximumWidth(115)
        self.diameter_apply = QtWidgets.QPushButton('적용')
        self.diameter_apply.clicked.connect(self.apply_diameter)
        self.diameter_applied = QtWidgets.QLabel('미확인')
        self.diameter_applied.setProperty('role', 'muted')
        self._diameter_status_key = None
        for widget in (self.diameter_input, self.diameter_apply, self.diameter_applied):
            diameter_row.addWidget(widget)
        diameter_row.addStretch()
        box.insertWidget(2, diameter_controls)
        diameter_controls.setVisible(self.node.station_mode == 'usb')
        self.onboard_preview_label = QtWidgets.QLabel('드론 내부 영상 · RF 실시간 영상 전송 없음')
        self.onboard_preview_label.setTextFormat(QtCore.Qt.PlainText)
        self.onboard_preview_label.setProperty('role', 'muted')
        box.addWidget(self.onboard_preview_label)
        self.field_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.field_splitter.setChildrenCollapsible(False)
        self.field_splitter.setHandleWidth(6)
        path_panel = QtWidgets.QFrame()
        path_panel.setProperty('role', 'panel')
        path_layout = QtWidgets.QVBoxLayout(path_panel)
        # Leave room for all three plot axes and FC instruments on 768px screens.
        path_layout.setContentsMargins(8, 2, 8, 2)
        path_layout.setSpacing(3)
        path_title = QtWidgets.QLabel('지도 · 경로')
        path_title.setProperty('role', 'sectionTitle')
        _tracking(path_title, .4)
        path_layout.addWidget(path_title)
        self.field_path = PathOverview()
        self.field_path.canvas.setMinimumHeight(200)
        self.field_map = SatelliteMap()
        self.path_tabs = QtWidgets.QTabWidget()
        self.path_tabs.setObjectName('pathTabs')
        self.path_tabs.addTab(self.field_map, '지도')
        self.path_tabs.addTab(self.field_path, '3D 경로')
        from .station_status_ui import LiveStatusMonitor, StationStatusPanel
        self.station_status = StationStatusPanel()
        self.station_status.setMinimumHeight(244)
        # The attitude starts compact and can grow from its bottom-left corner.
        path_view = QtWidgets.QWidget()
        overlay = QtWidgets.QGridLayout(path_view)
        overlay.setContentsMargins(0, 0, 0, 0)
        overlay.addWidget(self.path_tabs, 0, 0)
        self.attitude_overlay = AttitudeOverlay(self.station_status.horizon, path_view)
        self.field_path.reserve_right_px = ATTITUDE_OVERLAY_PX[0] + 8  # 3-D box stays clear of the overlay
        self.attitude_overlay.resized.connect(self._resize_attitude_overlay)
        overlay.addWidget(self.attitude_overlay, 0, 0, QtCore.Qt.AlignRight | QtCore.Qt.AlignTop)
        path_layout.addWidget(path_view, 1)
        # Main view: camera | map, side by side. Everything else opens in the right side panel.
        self.field_media_splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.field_media_splitter.setChildrenCollapsible(False)
        self.field_media_splitter.setHandleWidth(6)
        self.field_media_splitter.addWidget(gimbal_panel)
        self.field_media_splitter.addWidget(path_panel)
        self.field_media_splitter.setStretchFactor(0, 45)
        self.field_media_splitter.setStretchFactor(1, 55)
        self.field_media_splitter.setSizes([630, 770])
        self.field_splitter.addWidget(self.field_media_splitter)
        self.side_panel = QtWidgets.QWidget()
        self.side_panel.setObjectName('sidePanel')
        status_layout = QtWidgets.QVBoxLayout(self.side_panel)
        status_layout.setContentsMargins(0, 0, 0, 0)
        status_layout.setSpacing(6)
        status_layout.addWidget(self.station_status, 1)
        self.field_splitter.addWidget(self.side_panel)
        self.field_splitter.setStretchFactor(0, 65)
        self.field_splitter.setStretchFactor(1, 35)
        self.field_splitter.setSizes([900, 480])
        self.side_panel.hide()
        self.station_status.hide()
        layout.addWidget(self.field_splitter, 1)

        self.field_details = QtWidgets.QTabWidget()
        self.field_details.setObjectName('fieldDetails')
        self.field_details.setMinimumHeight(120)
        checks = QtWidgets.QWidget()
        checks_layout = QtWidgets.QVBoxLayout(checks)
        self.check_summary = QtWidgets.QLabel('연결 점검 대기')
        checks_layout.addWidget(self.check_summary)
        self.check_detail_labels = {}
        for key, label in CONNECTION_CHECKS.items():
            row = QtWidgets.QLabel(label + ': 대기')
            row.setTextFormat(QtCore.Qt.PlainText)
            row.setWordWrap(True)
            checks_layout.addWidget(row)
            self.check_detail_labels[key] = row
        checks_layout.addStretch()
        checks_scroll = QtWidgets.QScrollArea()
        checks_scroll.setWidgetResizable(True)
        checks_scroll.setWidget(checks)
        self.field_details.addTab(checks_scroll, '연결 점검')
        world_panel.layout().itemAt(0).widget().setText('경로 준비 조건')
        world_panel.layout().itemAt(1).widget().hide()
        self.world_views.hide()
        for name in ('world3DButton', 'worldXYButton'):
            world_panel.findChild(QtWidgets.QPushButton, name).hide()
        self.path_requirements = QtWidgets.QPlainTextEdit()
        self.path_requirements.setObjectName('pathRequirements')
        self.path_requirements.setAccessibleName('경로 준비에 필요한 입력과 다음 조치')
        self.path_requirements.setReadOnly(True)
        self.path_requirements.setMinimumHeight(52)
        self.path_requirements.setMaximumHeight(84)
        world_panel.layout().addWidget(self.path_requirements)
        self.path_requirements.hide()
        path_details_scroll = QtWidgets.QScrollArea()
        path_details_scroll.setWidgetResizable(True)
        path_details_scroll.setWidget(world_panel)
        self.path_tab = self.field_details.addTab(path_details_scroll, '경로 조건')
        prepare_actions = QtWidgets.QHBoxLayout()
        self.prepare_button = QtWidgets.QPushButton('Pi 경로 준비')
        self.prepare_button.clicked.connect(self.start_prepare)
        self.prepare_cancel_button = QtWidgets.QPushButton('취소')
        self.prepare_cancel_button.clicked.connect(self.cancel_prepare)
        self.prepare_summary = QtWidgets.QLabel('Pi 경로 확인 대기 · 비행 미준비')
        self.prepare_summary.setWordWrap(True)
        self.prepare_summary.setTextFormat(QtCore.Qt.PlainText)
        self.prepare_summary.setToolTip('전송률은 정규화된 경로 데이터 크기 ÷ 업로드 시작부터 최종 수신 확인까지의 시간입니다. '
                                       '초기화·종료 대기는 제외하며, 물리 RF 모뎀의 설정 속도가 아닙니다.')
        for widget in (self.prepare_button, self.prepare_cancel_button, self.prepare_summary):
            prepare_actions.addWidget(widget)
            widget.setVisible(self.node.station_mode == 'usb')
        world_panel.layout().insertLayout(3, prepare_actions)
        rehearsal_panel = QtWidgets.QWidget()
        self.rehearsal_layout = QtWidgets.QVBoxLayout(rehearsal_panel)
        rehearsal_actions = QtWidgets.QHBoxLayout()
        self.rehearsal_button = QtWidgets.QPushButton('시험 경로 준비')
        self.rehearsal_button.clicked.connect(self.start_rehearsal)
        rehearsal_actions.addWidget(self.rehearsal_button)
        self.rehearsal_start_button = QtWidgets.QPushButton('모의 출발')
        self.rehearsal_start_button.clicked.connect(lambda: self.rehearsal.request_start())
        self.rehearsal_start_button.setEnabled(False)
        rehearsal_actions.addWidget(self.rehearsal_start_button)
        self.rehearsal_cancel_button = QtWidgets.QPushButton('취소')
        self.rehearsal_cancel_button.clicked.connect(self.cancel_rehearsal)
        self.rehearsal_cancel_button.setEnabled(False)
        rehearsal_actions.addWidget(self.rehearsal_cancel_button)
        rehearsal_actions.addWidget(QtWidgets.QLabel('모의 좌표 · 비행 명령 없음'))
        rehearsal_actions.addStretch()
        self.rehearsal_layout.addLayout(rehearsal_actions)
        self.rehearsal_summary = QtWidgets.QLabel('시험 대기')
        self.rehearsal_summary.setTextFormat(QtCore.Qt.PlainText)
        self.rehearsal_layout.addWidget(self.rehearsal_summary)
        self.rehearsal_path = None
        self._shown_rehearsal_result = None
        rehearsal_scroll = QtWidgets.QScrollArea()
        rehearsal_scroll.setWidgetResizable(True)
        rehearsal_scroll.setWidget(rehearsal_panel)
        self.rehearsal_tab = self.field_details.addTab(rehearsal_scroll, '통신 시험')
        diagnostics = QtWidgets.QWidget()
        diagnostics_layout = QtWidgets.QVBoxLayout(diagnostics)
        for widget in (self.camera_status, self.turret_feedback, self.coordinate_summary, self.command_label):
            diagnostics_layout.addWidget(widget)
        diagnostics_layout.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(diagnostics)
        self.field_details.addTab(scroll, '진단')
        recording = self.tabs.widget(4)
        recording.widget().layout().addWidget(self.record_button)
        self.field_details.addTab(recording, '기록')
        status_layout.addWidget(self.field_details)
        self.field_details.hide()

        # All operator actions live in one toolbar under the header, grouped by what they act on.
        self.field_toolbar = QtWidgets.QToolBar('관제 도구')
        self.field_toolbar.setObjectName('fieldToolbar')
        self.field_toolbar.setMovable(False)
        self.field_toolbar.setFloatable(False)

        def toolbar_group(title, first=False):
            if not first:
                self.field_toolbar.addSeparator()
            label = QtWidgets.QLabel(title)
            label.setProperty('role', 'toolbarGroup')
            _tracking(label, 1.)
            self.field_toolbar.addWidget(label)

        self.check_button = QtWidgets.QPushButton('연결 점검')
        self.check_button.clicked.connect(self.start_connection_check)
        toolbar_group('LINK', first=True)
        self.field_toolbar.addWidget(self.check_button)
        groups = {'static_start_acquisition': 'GIMBAL', 'static_preview': 'FLIGHT'}
        for action, label in (('static_start_acquisition', '순찰'), ('static_abort', '정지'),
                              ('static_lock', '좌표 락 · 5.5×'), ('static_unlock', '락 해제'),
                              ('static_preview', '경로 준비'), ('static_launch', '드론 출발')):
            button = self.static_buttons[action]
            if self.node.station_mode == 'usb' or action == 'static_launch':
                button.setText(label)
            if action == 'static_launch':
                button.setToolTip('실행 설정과 교정된 경로·FC 검증이 필요합니다.')
            if action in groups:
                toolbar_group(groups[action])
            self.field_toolbar.addWidget(button)
            button.show()
        self.field_toolbar.addWidget(self.station_status.rtl_button)
        toolbar_group('FC')
        self.level_button = QtWidgets.QPushButton('수평 교정')
        self.level_button.setObjectName('levelCalibrationButton')
        self.level_button.setAccessibleName('FC 가속도계 수평 교정 요청')
        self.level_button.clicked.connect(lambda: self.request_level())
        self.field_toolbar.addWidget(self.level_button)
        self.level_status = QtWidgets.QLabel('')
        self.level_status.setProperty('role', 'muted')
        self.level_status.setTextFormat(QtCore.Qt.PlainText)
        self.field_toolbar.addWidget(self.level_status)
        self.flight_connection = QtWidgets.QLabel('출발 불가 · 실행 설정 없음')
        self.flight_connection.setProperty('role', 'muted')
        self.flight_connection.setTextFormat(QtCore.Qt.PlainText)
        self.flight_connection.setWordWrap(True)
        self.flight_connection.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        spacer = QtWidgets.QWidget()
        spacer.setObjectName('toolbarSpacer')
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.field_toolbar.addWidget(spacer)
        self.fc_button = QtWidgets.QPushButton('기체 상태')
        self.fc_button.setCheckable(True)
        self.fc_button.setToolTip('FC 상세 상태 · 기체 부품 · HOME 거리/고도 패널 열기')
        self.fc_button.toggled.connect(lambda checked: self._toggle_side_panel('fc', checked))
        self.field_toolbar.addWidget(self.fc_button)
        self.details_button = QtWidgets.QPushButton('상세')
        self.details_button.setCheckable(True)
        self.details_button.setToolTip('연결 점검 · 경로 조건 · 통신 시험 · 진단 · 기록 패널 열기')
        self.details_button.toggled.connect(lambda checked: self._toggle_side_panel('details', checked))
        self.field_toolbar.addWidget(self.details_button)
        layout.insertWidget(1, self.field_toolbar)
        # Thin always-visible status strip under the toolbar.
        self.status_strip = QtWidgets.QFrame()
        self.status_strip.setObjectName('statusStrip')
        strip = QtWidgets.QHBoxLayout(self.status_strip)
        strip.setContentsMargins(10, 4, 10, 4)
        strip.setSpacing(18)
        self.strip_values = {}
        for key, label in STATUS_STRIP:
            name = QtWidgets.QLabel(label)
            name.setProperty('role', 'stripName')
            value = QtWidgets.QLabel('—')
            value.setProperty('role', 'stripValue')
            value.setTextFormat(QtCore.Qt.PlainText)
            strip.addWidget(name)
            strip.addWidget(value)
            self.strip_values[key] = value
        strip.addStretch()
        layout.insertWidget(2, self.status_strip)
        footer = QtWidgets.QHBoxLayout()
        self.operation_status = QtWidgets.QLabel('짐벌 대기')
        self.operation_status.setProperty('role', 'muted')
        self.operation_status.setTextFormat(QtCore.Qt.PlainText)
        self.operation_status.setWordWrap(True)
        self.operation_status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        footer.addWidget(self.operation_status, 2)
        footer.addWidget(self.flight_connection, 3)
        self.flight_connection.setToolTip('연결 점검과 경로 준비는 비행 승인이나 이륙 명령이 아닙니다.')
        layout.addLayout(footer)
        self.preflight = ConnectionCheck(self, preflight_command)
        self.preflight.changed.connect(self._refresh_connection_checks)
        self.preflight.stopped.connect(self._preflight_stopped)
        self.rehearsal = RehearsalCheck(self, rehearsal_command)
        self.rehearsal.changed.connect(self._refresh_rehearsal)
        self.rehearsal.stopped.connect(self._preflight_stopped)
        self.prepare = PrepareCheck(self, prepare_command)
        self.prepare.changed.connect(self._refresh_prepare)
        self.prepare.stopped.connect(self._preflight_stopped)
        self.execution = None
        self._execution_binding = None
        self._target_last_stamp = self._target_last_match = self._target_drift_since = None
        if execution_config and self.node.station_mode == 'usb':
            from .station_execution_ui import ExecutionCheck
            self.preflight.command = [*self.preflight.command, '--execution-config', str(execution_config)]
            self.execution = ExecutionCheck(execution_config, self, execution_command)
            self.execution.changed.connect(self._refresh_prepare)
            self.execution.changed.connect(self._record_station_status)
            self.execution.stopped.connect(self._preflight_stopped)
            self.prepare_button.setText('Pi 실행 경로 준비')
            self.static_buttons['static_launch'].setToolTip('현재 고정 경로와 FC 상태를 재확인한 뒤 출발을 요청합니다.')
            self.static_buttons['static_abort'].setToolTip('짐벌 정지와 별도로 Pi 실행 중단을 요청합니다.')
            self.flight_connection.setText('실행 설정 지정 · FC 확인 대기')
        self._prepare_binding = None
        self._close_pending = False
        self._auto_check_deadline = None
        self._auto_check_timer = QtCore.QTimer(self)
        self._auto_check_timer.timeout.connect(self._start_when_video_ready)
        # Only main explicitly opts into RF reads. Test/embedded dashboards do
        # not start any new transport merely by constructing a status panel.
        self.monitor = LiveStatusMonitor(self, monitor_command)
        self.monitor.changed.connect(self._record_station_status)
        self.monitor.stopped.connect(self._preflight_stopped)
        from .station_rtl_ui import RtlCheck
        self.rtl = RtlCheck(self)
        self._rtl_settings = None
        self._rtl_waiting = False
        self._rtl_wait_error = None
        self.rtl.changed.connect(self._refresh_rtl)
        self.rtl.changed.connect(self._record_station_status)
        self.rtl.stopped.connect(self._preflight_stopped)
        from .station_rtl_ui import LevelCheck
        self.level = LevelCheck(self)
        self._level_waiting = False
        self.level.changed.connect(self._refresh_level)
        self.level.changed.connect(self._record_station_status)
        self.level.stopped.connect(self._preflight_stopped)
        self.station_status.rtl_requested.connect(self.request_rtl)
        self._launch_recording_timer = QtCore.QTimer(self)
        self._launch_recording_timer.setInterval(25)
        self._launch_recording_timer.timeout.connect(self._finish_recorded_launch)
        self._station_status_at = 0.
        self._monitor_execution_active = False

    def configure_rtl(self, pi_host, execution_config=None, telemetry_device=None, telemetry_baud=57600):
        # main opts in with the selected target; embedded/test construction is inert.
        self._rtl_settings = dict(pi_host=pi_host, execution_config=execution_config,
                                  device=telemetry_device, baud=telemetry_baud)
        self._refresh_rtl()

    def _refresh_rtl(self):
        execution = getattr(self, 'execution', None)
        busy = any(check.running for check in (self.preflight, self.rehearsal, self.prepare))
        if self._rtl_waiting and not self.monitor.pending and not self.monitor.running:
            self._rtl_waiting = False
            self._rtl_wait_error = 'RF · RTL 미전송 · 상태조회 실패 또는 대기 취소, 다시 요청'
        if self._close_pending:
            enabled, detail = False, '관제 종료 중'
        elif execution and (execution.running or execution.rtl_requested):
            enabled = execution.can_request_rtl()
            detail = execution.detail if execution.rtl_requested else 'RF · 현재 Pi 실행기에 RTL 요청'
        elif self.rtl.running:
            enabled, detail = False, self.rtl.detail
        elif self._rtl_waiting and self.monitor.pending:
            enabled, detail = False, 'FC 조회 종료 후 RF RTL 요청 대기'
        elif busy or self.monitor.pending:
            enabled, detail = False, '포트 점검·경로 준비 종료 대기'
        elif self._rtl_settings is None:
            enabled, detail = False, 'RTL 연결 설정 없음'
        else:
            enabled = True
            detail = self._rtl_wait_error or (self.rtl.detail if self.rtl.completed_at is not None
                                              else 'RF · FC 확인 후 RTL 요청')
        self.station_status.set_rtl_state(enabled, detail)
        self._refresh_level()

    def _fc_armed(self):
        packet = self.monitor.packet if isinstance(self.monitor.packet, dict) else {}
        return packet.get('armed') is True

    def _refresh_level(self):
        if not hasattr(self, 'level'):
            return
        execution = getattr(self, 'execution', None)
        others = [check for check in self._radio_checks() if check is not self.level]
        if self._level_waiting and not self.monitor.pending and not self.level.running:
            self._level_waiting = False  # hand-off finished (request sent) or was cancelled
        if self._close_pending:
            enabled, detail = False, '관제 종료 중'
        elif self.level.running:
            enabled, detail = False, self.level.detail
        elif self._level_waiting and self.monitor.pending:
            enabled, detail = False, 'FC 조회 종료 후 수평 교정 요청 대기'
        elif execution and (execution.running or execution.rtl_requested):
            enabled, detail = False, '비행 실행 중 · 수평 교정 불가'
        elif any(check.running for check in others) or self.monitor.pending:
            enabled, detail = False, '다른 RF 작업 종료 대기'
        elif self._rtl_settings is None:
            enabled, detail = False, 'RF 연결 설정 없음'
        elif self._fc_armed():
            enabled, detail = False, 'FC ARMED · DISARM 후 가능'
        else:
            enabled = True
            detail = self.level.detail if self.level.completed_at is not None else 'FC DISARMED 확인 후 수평 교정'
        self.level_button.setEnabled(enabled)
        self.level_button.setToolTip('FC 가속도계 수평(레벨) 교정. 기체를 기준 자세(호버 자세)로 세워 고정하고, '
                                     'DISARM 상태에서만 실행됩니다.\n'+detail)
        shown = detail if (self.level.running or self.level.completed_at is not None or self._level_waiting) else ''
        if self.level_status.text() != shown:
            self.level_status.setText(shown)

    def request_level(self, confirmed=False):
        """Explicit click only: confirm, wait for the RF status reader to yield, then send once."""
        if self._close_pending or self._rtl_settings is None or self.level.running:
            return False
        execution = self.execution
        if (execution and (execution.running or execution.rtl_requested)
                or any(check.running for check in self._radio_checks()) or self._fc_armed()):
            return False
        if not confirmed:
            answer = QtWidgets.QMessageBox.question(
                self, '수평 교정',
                '기체를 기준 자세(호버 자세)로 세워 고정하고 DISARM 상태인지 확인하세요.\n'
                '교정 중에는 기체를 움직이지 마세요. FC의 수평 오프셋이 새로 저장됩니다.\n\n수평 교정을 시작할까요?',
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return False
        if self.monitor.running:
            queued = self.monitor.wait_for_idle(lambda: self.request_level(confirmed=True))
            self._level_waiting = bool(queued)
            self._refresh_level()
            return queued
        self._level_waiting = False
        result = self.level.start(**self._rtl_settings)
        self._refresh_level()
        return result

    def request_rtl(self):
        if self._close_pending:
            return False
        execution = self.execution
        if execution and execution.running:
            if not execution.can_request_rtl():
                return False
            self._cancel_recorded_launch('RTL 요청')
            self._execution_binding = None
            result = execution.request_rtl()
            self._refresh_rtl()
            return result
        if (self._rtl_settings is None or any(check.running for check in self._radio_checks())
                or execution and execution.rtl_requested):
            return False
        if self.monitor.running:
            queued = self.monitor.wait_for_idle(self.request_rtl)
            if queued:
                self._rtl_waiting = True
                self._rtl_wait_error = None
            self._refresh_rtl()
            return queued
        self._rtl_waiting = False
        self._rtl_wait_error = None
        self._cancel_recorded_launch('RTL 요청')
        self._execution_binding = None
        result = self.rtl.start(**self._rtl_settings)
        self._refresh_rtl()
        return result

    def _resize_attitude_overlay(self, width):
        self.field_path.reserve_right_px = width + 8
        if self.field_path.isVisible():
            self.field_path._fit_axes()
            self.field_path.canvas.draw_idle()

    def _toggle_side_panel(self, page, checked):
        """One side panel at a time: FC status or the details tabs; closed when neither is chosen."""
        other = self.details_button if page == 'fc' else self.fc_button
        if checked and other.isChecked():
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        fc, details = self.fc_button.isChecked(), self.details_button.isChecked()
        self.station_status.setVisible(fc)
        self.field_details.setVisible(details)
        self.side_panel.setVisible(fc or details)

    def _refresh_status_strip(self):
        for key, label in self.strip_values.items():
            source = self.station_status.values.get(key)
            text = source.text() if source is not None else '—'
            if label.text() != text:
                label.setText(text)
            tip = source.toolTip() if source is not None else ''
            if label.toolTip() != tip:
                label.setToolTip(tip)
            held = bool(source is not None and source.property('observationHeld'))
            if label.property('observationHeld') != held:
                label.setProperty('observationHeld', held)
                label.style().unpolish(label)
                label.style().polish(label)

    def configure_map(self, reference):
        """Surveyed camera position for placing camera-relative estimates on the map."""
        if hasattr(self, 'field_map'):
            self.field_map.set_reference(reference)

    def _refresh_map(self, packet, received_at, raw=None):
        if not hasattr(self, 'field_map'):
            return
        packet = packet if isinstance(packet, dict) else {}
        now = time.monotonic()
        elapsed = now-received_at if _real(received_at) else math.inf
        if raw is None:
            from .station_status_ui import status_values
            raw, _ = status_values(packet, received_at, now=now)
        drone = home = None
        if 0. <= elapsed <= 5.:
            position = packet.get('global_position') if isinstance(packet.get('global_position'), dict) else {}
            attitude = packet.get('attitude') if isinstance(packet.get('attitude'), dict) else {}
            age = position.get('age_sec')
            if (raw['fc'].startswith('연결') and position.get('valid') is True
                    and _real(age) and age >= 0. and age+elapsed <= 2.
                    and _real(position.get('latitude_deg'))
                    and _real(position.get('longitude_deg'))):
                heading = attitude.get('yaw_deg') if raw['attitude'] != '—' else None
                drone = dict(lat=position['latitude_deg'], lon=position['longitude_deg'], heading_deg=heading)
            reference = packet.get('home') if isinstance(packet.get('home'), dict) else {}
            if (reference.get('valid') is True and _real(reference.get('latitude_deg'))
                    and _real(reference.get('longitude_deg'))):
                home = dict(lat=reference['latitude_deg'], lon=reference['longitude_deg'])
        self.field_map.set_vehicle(drone, home)
        try:
            observation, _ = self.node.coordinate_status()
        except (AttributeError, TypeError, ValueError):
            return
        if (isinstance(observation, dict) and observation.get('valid') is True
                and observation.get('frame_id', 'local_ned') == 'local_ned' and vector(observation.get('ned'))
                and observation.get('station_offset_ned', [0., 0., 0.]) == [0., 0., 0.]):
            key = (observation.get('measurement_stamp'), tuple(observation['ned']))
            if key != getattr(self, '_map_estimate_key', None):
                self._map_estimate_key = key
                self.field_map.add_estimate_ned(observation['ned'], observation.get('sigma_m'))

    def _refresh_station_status(self):
        now = time.monotonic()
        if now-self._station_status_at < .2:
            return
        self._station_status_at = now
        execution = self.execution if self.execution and self.execution.running else None
        if self._monitor_execution_active != (execution is not None):
            self.monitor.packet = self.monitor.received_at = None
            self._monitor_execution_active = execution is not None
        self.monitor.advance(self._close_pending or any(check.running for check in self._radio_checks()))
        packet = execution.status if execution else self.monitor.packet
        nested = packet.get('fc_status') if execution and isinstance(packet, dict) else None
        shared_fc = isinstance(nested, dict) and nested.get('transport') == 'telemetry'
        fc_packet = nested if shared_fc else packet
        received_at = execution.received_at if execution else self.monitor.received_at
        execution_only = execution is not None and not shared_fc
        # The local checker temporarily owns the radio. Show its observations
        # with their original clock, without feeding the live command monitor.
        metrics = self.preflight.results.get('fc', {}).get('metrics', {})
        sample, stamp = metrics.get('fc_status'), metrics.get('sample_monotonic')
        if (execution is None and isinstance(sample, dict) and sample.get('transport') == 'telemetry'
                and sample.get('tx_bytes') == 0 and _real(stamp) and 0 <= now-stamp <= RF_REPLY_MAX_AGE_SEC
                and (received_at is None or stamp > received_at)):
            fc_packet, received_at = sample, stamp
        raw = self.station_status.update_status(
            fc_packet, received_at,
            radio=self.preflight.results.get('telemetry'), execution=execution_only,
            detail=execution.detail if execution else self.monitor.detail)
        self._live_fc_status = (fc_packet if not execution_only and isinstance(fc_packet, dict)
                                and raw and raw.get('fc', '').startswith('연결') else None)
        self._live_rf = (not execution_only and isinstance(fc_packet, dict) and received_at is not None
                         and rf_reply_current(fc_packet, now - received_at))
        self._refresh_status_strip()
        # 실행기 요약은 FC 수신 상태와 다르게 해석하므로 지도에서 재사용하지 않는다.
        self._refresh_map(fc_packet, received_at, None if execution_only else raw)
        self._refresh_rtl()

    def _radio_checks(self):
        return ((self.preflight, self.rehearsal, self.prepare)
                + ((self.execution,) if self.execution else ())
                + ((self.rtl,) if hasattr(self, 'rtl') else ())
                + ((self.level,) if hasattr(self, 'level') else ()))

    def apply_diameter(self):
        if ((self.execution and self.execution.running) or self.prepare.running
                or self.rehearsal.running or self.monitor.pending):
            return
        if self.node.request_diameter(self.diameter_input.value() / 100.):
            if self.prepare.success:
                self.prepare.stop('풍선 지름 변경 · 이전 경로 확인 취소')
            self._prepare_binding = self._execution_binding = None
        self.refresh()

    def _refresh_diameter(self):
        packet = self.node.current_usb_status()
        diameter = packet.get('balloon_diameter_m')
        valid = type(diameter) in (int, float) and math.isfinite(diameter) and .01 <= diameter <= 5.
        key = (packet.get('usb_session_id'), diameter) if valid else None
        if key is not None and key != self._diameter_status_key:
            self.diameter_input.setValue(diameter * 100.)
            self._diameter_status_key = key
        busy = ((self.execution and self.execution.running) or self.prepare.running
                or self.rehearsal.running or self.monitor.pending)
        session = packet.get('usb_session_id')
        enabled = (self.node.station_mode == 'usb' and isinstance(session, str) and bool(session)
                   and packet.get('diameter_editable') is True and not busy
                   and self.node.usb_pending is None)
        self.diameter_input.setEnabled(enabled)
        self.diameter_apply.setEnabled(enabled)
        pending = self.node.usb_pending or {}
        self.diameter_applied.setText('적용 중' if pending.get('action') == 'set_diameter' else
                                      f'적용 {diameter * 100.:g} cm' if valid else '미확인')
        self.diameter_apply.setToolTip('새 지름으로 거리·경로를 다시 계산합니다. 현재 세션에 적용됩니다.'
            if enabled else '경로 실행/준비를 종료하거나 연결·교정 프로필을 확인하세요.')

    def start_connection_check(self):
        if (hasattr(self, 'preflight') and not self._close_pending
                and not any(check.running for check in self._radio_checks())):
            if self.monitor.running:
                return self.monitor.wait_for_idle(self.start_connection_check)
            # A manual request consumes the startup check as well.
            self._auto_check_timer.stop()
            self._auto_check_deadline = None
            self.preflight.start()

    def command(self, action):
        if action in ('static_abort', 'static_unlock') and hasattr(self, 'monitor'):
            self.monitor.cancel_pending()
        execution = getattr(self, 'execution', None)
        if execution and action == 'static_launch':
            if not self._launch_recording_pending and self._execution_ready() and execution.config_matches():
                evidence = self._execution_observation()
                if evidence and math.dist(evidence[0]['ned'], self._execution_binding['target_ned']) < 1.:
                    self._begin_recorded_launch()
            self._refresh_connection_checks()
            return
        if execution and action in ('static_abort', 'static_unlock'):
            execution.stop('관측 중지 요청 · Pi 실행 정지 확인 중')
            self._execution_binding = None
        if action in ('static_abort', 'static_unlock'):
            self._cancel_recorded_launch('사용자 중지')
        if (self.node.station_mode == 'usb' and action in ('static_abort', 'static_unlock')
                and hasattr(self, 'prepare') and (self.prepare.running or self.prepare.success)):
            # User revocation must not depend on the camera accepting the
            # stop/unlock request or publishing its next status.
            self.prepare.stop('관측 중지 요청 · Pi 경로 확인 취소')
            self._prepare_binding = None
        if action == 'static_preview' and hasattr(self, 'field_details'):
            self.details_button.setChecked(True)
            self.field_details.setCurrentIndex(self.path_tab)
        super().command(action)

    def _record_station_status(self):
        recorder = self.node.recorder
        if not recorder.active:
            return
        if self._recorded_status_session != recorder.directory:
            self._recorded_status_session = recorder.directory
            self._recorded_status_keys.clear()
        for name, owner, packet_name in (('fc_status', getattr(self, 'monitor', None), 'packet'),
                                        ('execution_status', getattr(self, 'execution', None), 'status'),
                                        ('rtl_status', getattr(self, 'rtl', None), 'status')):
            if owner is None:
                continue
            packet = getattr(owner, packet_name, None)
            received = getattr(owner, 'received_at', None)
            detail = getattr(owner, 'detail', '')
            key = (id(packet), received, detail, getattr(owner, 'start_sent', None),
                   getattr(owner, 'stop_requested', None), getattr(owner, 'exit_confirmed', None))
            if self._recorded_status_keys.get(name) == key:
                continue
            self._recorded_status_keys[name] = key
            data = ({k: v for k, v in packet.items() if k != '_display_reader_session'}
                    if name == 'fc_status' and isinstance(packet, dict) else packet)
            recorder.write('telemetry.jsonl', dict(self.node.clocks(), topic='local/' + name,
                received_monotonic_s=received, data=data, detail=detail,
                start_sent=getattr(owner, 'start_sent', None)))

    def _begin_recorded_launch(self):
        node = self.node
        image = node.display_image()
        if image is None:
            self.execution.detail = '출발 보류 · 녹화할 최신 짐벌 영상이 없습니다'
            return
        created = not node.recorder.active
        if created and not node.start_recording(self.directory_input.text(), method='drone_launch'):
            self.execution.detail = '출발 보류 · 기록 폴더 준비 실패'
            return
        self._launch_recording_pending = dict(execution=self.execution, binding=dict(self._execution_binding),
            created=created, video_created=not node.video_recorder.active, deadline=time.monotonic() + 3.)
        node.event('static_launch', 'recording_prepare', method='drone_launch',
                   binding=self._execution_binding, success=None)
        node.recorder.write('telemetry.jsonl', dict(node.clocks(), topic='/balloon/usb_status',
            data=node.current_usb_status(), snapshot_at_launch=True))
        self._record_station_status()
        if not node.video_recorder.start(node.recorder.directory, image, wait=False):
            self._cancel_recorded_launch('영상 녹화 준비 실패 · ' + node.video_recorder.error)
            return
        node.recorder.update_context(node.recording_context())
        self.execution.detail = '짐벌 영상 녹화 준비 중 · 출발 요청 전'
        self._launch_recording_timer.start()
        self.refresh_recording()

    def _finish_recorded_launch(self):
        pending = self._launch_recording_pending
        if pending is None:
            return
        node, execution = self.node, self.execution
        video = node.video_recorder
        if (not node.recorder.active or video.error or not video.active
                or time.monotonic() > pending['deadline']):
            self._cancel_recorded_launch('영상 녹화 준비 실패 · ' + (video.error or '기록 종료 또는 시간 초과'))
            return
        if not video.prepared:
            return
        # Qt/ROS callbacks keep running during encoder startup. Re-read every gate.
        evidence = self._execution_observation()
        valid = (execution is pending['execution'] and not self._close_pending
            and self._execution_binding == pending['binding'] and self._execution_ready()
            and execution.config_matches() and evidence is not None
            and math.dist(evidence[0]['ned'], pending['binding']['target_ned']) < 1.)
        if not valid:
            self._cancel_recorded_launch('녹화 준비 후 출발 조건 변경 · 다시 확인하세요')
            return
        self._target_last_stamp = evidence[0]['measurement_stamp']
        self._target_last_match = evidence[1]
        self._target_drift_since = None
        accepted = execution.request_start()
        node.event('static_launch', 'request_result', method='drone_launch', success=bool(accepted),
                   binding=pending['binding'], recording_directory=str(node.recorder.directory))
        self._record_station_status()
        if not accepted:
            self._cancel_recorded_launch('출발 요청 전달 실패')
            return
        self._launch_recording_pending = None
        self._launch_recording_timer.stop()
        node.recorder.update_context(node.recording_context())
        self._refresh_connection_checks()

    def _cancel_recorded_launch(self, reason):
        pending = self._launch_recording_pending
        if pending is None:
            return
        self._launch_recording_pending = None
        self._launch_recording_timer.stop()
        self.node.event('static_launch', 'recording_cancelled', method='drone_launch',
                        success=False, reason=reason)
        if pending['created']:
            self.node.stop_recording(method='launch_not_sent')
        elif pending['video_created']:
            self.node.video_recorder.close()
            self.node.recorder.update_context(self.node.recording_context())
        pending['execution'].detail = '출발 보류 · ' + reason
        self.refresh_recording()

    def refresh_recording(self):
        if self.node.station_mode == 'usb':
            # CSV sampling uses the full refresh while recording.
            interval = 33 if self.node.recorder.active else 100
            if self.refresh_timer.interval() != interval:
                self.refresh_timer.setInterval(interval)
        if not self.node.recorder.active and self.node.video_recorder.active:
            self.node.video_recorder.close()
        super().refresh_recording()

    def _recording_status(self, recorder):
        video = self.node.video_recorder
        if video.error:
            detail = '영상 기록 오류 · ' + video.error
            if recorder.error:
                detail += '\nUI 기록 오류 · ' + recorder.error
            return '영상 기록 오류', detail, detail, 'error'
        if recorder.error or not video.active:
            return super()._recording_status(recorder)
        ready = video.prepared
        badge = '● 짐벌 영상 · 상태 기록 중' if ready else '영상 기록 준비 중'
        detail = f'기록 중 · {recorder.directory} · 원본 영상 MKV / CSV / JSONL'
        tip = '원본 짐벌 영상, 최대 15fps · 프레임 간격 보존\n' + str(video.directory)
        return badge, detail, tip, 'good' if ready else 'warning'

    def start_rehearsal(self):
        if self._close_pending or any(check.running for check in self._radio_checks()):
            return False
        if self.monitor.running:
            return self.monitor.wait_for_idle(self.start_rehearsal)
        self._auto_check_timer.stop()
        self._auto_check_deadline = None
        self.details_button.setChecked(True)
        self.field_details.setCurrentIndex(self.rehearsal_tab)
        return self.rehearsal.start()

    def cancel_rehearsal(self):
        self.monitor.cancel_pending()
        self.rehearsal.stop('시험 취소')

    def _prepare_input(self):
        if (self.node.usb_pending or {}).get('action') == 'set_diameter':
            return None  # The old-size path cannot be prepared before the change is acknowledged.
        packet = self.node.current_usb_status()
        mission = packet.get('mission')
        if self.node.station_mode != 'usb' or not isinstance(mission, dict):
            return None
        control = packet.get('gimbal_control')
        if (not isinstance(control, dict) or control.get('lock_requested') is not True
                or control.get('phase') not in ('locked', 'reacquiring')
                or packet.get('video') != 'live' or packet.get('capture') != 'streaming'):
            return None
        plan, revision = mission.get('path'), packet.get('field_profile_revision')
        if (not isinstance(plan, dict) or not isinstance(revision, str) or not revision.strip()
                or not isinstance(packet.get('usb_session_id'), str) or not packet['usb_session_id'].strip()
                or mission.get('home_source') != 'manual_user'
                or mission.get('field_profile_revision', revision) != revision
                or mission.get('state') not in ('preview_only', 'prepared', 'expired')
                or mission.get('geometry_ready') is not True
                or not isinstance(mission.get('calibration_revision'), str)
                or not mission['calibration_revision'].strip()):
            return None
        stamp = mission.get('measurement_stamp')
        if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
            return None
        return dict(action='prepare', field_profile_revision=revision, home_source='manual_user',
                    frame_id='world_z_up', target_source='usb_ukf',
                    target_stamp_sec=stamp, home_world=plan.get('home'),
                    target_world=mission.get('target_world'), local_geometry_ready=True,
                    command_ready=mission.get('command_ready'), plan=plan)

    def _current_prepare_binding(self):
        request = self._prepare_input()
        if request is None:
            return None
        from .station_prepare import normalize
        try:
            # Display samples/diagnostics and observation expiry do not change
            # the exact fixed curve being checked. Never refresh its timestamp.
            request = normalize(dict(request, command_ready=False))
        except (ValueError, TypeError, KeyError, OverflowError):
            return None
        packet = self.node.current_usb_status()
        control = packet.get('gimbal_control') if isinstance(packet.get('gimbal_control'), dict) else {}
        mission = packet['mission']
        if not vector(mission.get('target_ned')):
            return None
        return dict(request=request,
                    session=packet.get('usb_session_id'),
                    target_ned=list(mission['target_ned']),
                    calibration_revision=mission.get('calibration_revision'),
                    zoom_generation=control.get('zoom_generation'),
                    lock_requested=control.get('lock_requested'))

    def start_prepare(self):
        if self._close_pending or any(check.running for check in self._radio_checks()):
            return False
        if self.monitor.running:
            return self.monitor.wait_for_idle(self.start_prepare)
        request = self._prepare_input()
        binding = self._current_prepare_binding()
        if request is None or binding is None:
            (self.execution or self.prepare).detail = '로컬 경로와 현장 설정을 준비한 뒤 Pi 경로 확인을 누르세요'
            self._refresh_prepare()
            return False
        self._auto_check_timer.stop()
        self._auto_check_deadline = None
        self.details_button.setChecked(True)
        self.field_details.setCurrentIndex(self.path_tab)
        if self.execution:
            if self.node.current_usb_status().get('field_calibration_valid') is not True:
                self.execution.detail = '현장 카메라 교정 설정 확인 필요'
                self._refresh_prepare()
                return False
            self._execution_binding = binding
            return self.execution.start(request)
        self._prepare_binding = binding
        return self.prepare.start(request)

    def cancel_prepare(self):
        self.monitor.cancel_pending()
        if self.execution:
            self.execution.stop('사용자 취소 · Pi 정지 확인 중')
        else:
            self.prepare.stop('Pi 경로 확인 취소')

    def _execution_observation(self):
        """Fresh optical/UKF evidence and conservative host measurement time."""
        binding = self._execution_binding
        packet = self.node.current_usb_status()
        control = packet.get('gimbal_control')
        if (binding is None or not isinstance(control, dict) or control.get('phase') != 'locked'
                or packet.get('target_confirmed') is not True
                or packet.get('coordinate_valid') is not True):
            return None
        observation, _ = self.node.coordinate_status()
        if (observation.get('valid') is not True or observation.get('calibration_valid') is not True
                or observation.get('calibration_revision') != binding['calibration_revision']
                or observation.get('field_profile_revision') != binding['request']['field_profile_revision']
                or observation.get('frame_id') != 'local_ned' or observation.get('pose_source') != 'gimbal'
                or observation.get('ground_truth_used') is not False
                or not vector(observation.get('station_offset_ned'))
                or observation.get('station_offset_ned') != [0., 0., 0.]
                or not vector(observation.get('ned'))
                or control.get('zoom_confirmed') is not True):
            return None
        zoom, observed_zoom = control.get('zoom'), observation.get('zoom')
        stamp, age = observation.get('measurement_stamp'), observation.get('measurement_wall_age')
        if not all(type(value) in (int, float) and finite(value)
                   for value in (zoom, observed_zoom, stamp, age)):
            return None
        received_ns = self.node.coordinate_packets['observation'][1]
        received = received_ns * 1e-9
        now = time.monotonic()
        elapsed = (time.monotonic_ns() - received_ns) * 1e-9
        ros_age = self.node.get_clock().now().nanoseconds*1e-9 - stamp
        if (not math.isclose(zoom, 5.5, abs_tol=.11)
                or not math.isclose(observed_zoom, zoom, abs_tol=.11)
                or not 0 <= ros_age <= .5
                or not (elapsed >= 0 and age >= 0 and age + elapsed <= .5)):
            return None
        # Receipt/ROS ages are bounds available locally, not measured exposure UTC.
        return observation, now - max(ros_age, age + elapsed), received

    def _execution_ready(self):
        execution = self.execution
        now = time.monotonic()
        if not execution or self._close_pending or not execution.ready(now):
            return False
        packet = self.node.current_usb_status()
        if (self._execution_binding is None or self._execution_binding != self._current_prepare_binding()
                or packet.get('field_calibration_valid') is not True
                or self.node.display_image() is None or not self.preflight.connection_ready
                or not self._camera_check_matches()):
            return False
        if (self.preflight.checked_config_hash is None
                or self.preflight.checked_config_hash != execution.config_hash):
            return False
        evidence = self._execution_observation()
        # Same surveyed camera NED, never FC home/world. Keep the standard
        # bridge/simulation's strict 1 m consistency (not accuracy) boundary.
        if not evidence or math.dist(evidence[0]['ned'], self._execution_binding['target_ned']) >= 1.:
            return False
        for key in CONNECTION_CHECKS:
            result = self.preflight.results.get(key, {})
            stamp = result.get('checked_at')
            if (result.get('state') != 'pass' or type(stamp) not in (int, float)
                    or not math.isfinite(stamp) or not 0 <= stamp <= now):
                return False
        return not any(check.running for check in (self.preflight, self.rehearsal, self.prepare))

    def _watch_execution_target(self):
        # Check expiry before accepting a late recovery. This also bounds gaps
        # where optics still track but the world UKF stops producing coordinates.
        now = time.monotonic()
        if self._target_last_match is None or not 0 <= now - self._target_last_match < 2.:
            self.execution.stop('유효 목표 좌표 2초 유실 · Pi 정지 요청')
            return
        evidence = self._execution_observation()
        if evidence is None:
            self._target_drift_since = None
            return
        observation, measured, received = evidence
        stamp = observation['measurement_stamp']
        if stamp <= self._target_last_stamp:
            return  # Replayed/out-of-order measurements cannot reset either guard.
        self._target_last_stamp = stamp
        if math.dist(observation['ned'], self._execution_binding['target_ned']) < 1.:
            if measured >= self._target_last_match:
                self._target_last_match = measured
                self._target_drift_since = None
            return
        if self._target_drift_since is None:
            self._target_drift_since = (received, stamp)
        since, first_stamp = self._target_drift_since
        # Legacy drift confirmation: both distinct measurement and receipt time
        # must advance. Repaints/duplicate packets are not sustained motion.
        if received - since >= .5 and stamp - first_stamp >= .5:
            self.execution.stop('고정 목표에서 1m 이상 지속 이탈 · Pi 정지 요청')

    def _refresh_prepare(self):
        if not hasattr(self, 'prepare'):
            return
        detail = self.execution.detail if self.execution else self.prepare.detail
        if (self.execution and self.execution.ready()
                and self.preflight.checked_config_hash != self.execution.config_hash):
            detail = '실행 설정의 연결 점검 필요 · 준비 취소 후 재점검하세요'
        self.prepare_summary.setText(detail)
        self._refresh_connection_checks()

    def _validate_prepare_binding(self):
        self.prepare.check_hold()
        if (self.execution and self.execution.running and not self.execution.stop_requested
                and not self.execution.exit_confirmed):
            execution = self.execution
            status, received = execution.status or {}, execution.received_at
            returning = (execution.start_sent and received is not None
                and 0 <= time.monotonic() - received <= execution.status_timeout_s
                and status.get('phase') in ('braking', 'returning', 'landing', 'stopping',
                                            'completed', 'cancelled', 'failed'))
            # The immutable return/LAND no longer uses the balloon. Explicit
            # STOP, FC feedback and execution-config watchdogs remain active.
            if not returning:
                if (self._execution_binding != self._current_prepare_binding()
                        or self.node.current_usb_status().get('field_calibration_valid') is not True):
                    execution.stop('세션·교정·관측 락 또는 경로 변경 · Pi 정지 요청')
                elif execution.start_sent:
                    self._watch_execution_target()
        if ((self.prepare.running or self.prepare.success) and not self.prepare._aborted
                and self._prepare_binding != self._current_prepare_binding()):
            self.prepare.stop('세션·설정·관측 락 또는 경로 변경 · Pi 경로 확인 취소')

    def _refresh_rehearsal(self):
        self.rehearsal_summary.setText(self.rehearsal.detail)
        result = self.rehearsal.result or self.rehearsal.preview
        if result is not self._shown_rehearsal_result:
            self._shown_rehearsal_result = result
            if result is not None:
                if self.rehearsal_path is None:
                    self.rehearsal_path = PathOverview()
                    self.rehearsal_path.setObjectName('rehearsalPathOverview')
                    self.rehearsal_layout.addWidget(self.rehearsal_path, 1)
                self.rehearsal_path.set_path(result['path'], result['target_world'], '모의 좌표 · 실제 비행 경로 아님')
            elif self.rehearsal_path is not None:
                self.rehearsal_path.set_path({}, state='모의 경로 대기')
        self._refresh_connection_checks()

    def _start_when_video_ready(self):
        if self._auto_check_deadline is None or self._close_pending:
            return
        status = self.node.current_usb_status()
        received = self.node.usb_received
        video_ready = (status.get('video') == 'live' and status.get('capture') == 'streaming'
                       and received is not None
                       and not video_age_issue(status, (time.monotonic_ns() - received) * 1e-9)
                       and self.node.display_image() is not None)
        if video_ready or time.monotonic() >= self._auto_check_deadline:
            self.start_connection_check()

    def _camera_check_matches(self):
        checked = self.preflight.results.get('video', {}).get('metrics', {})
        if self.node.station_mode != 'usb' or 'usb_session_id' not in checked:
            return True  # Older status-only diagnostics have no reader identity.
        live = self.node.current_usb_status()
        reader = live.get('capture_session', 0)
        return (live.get('usb_session_id') == checked['usb_session_id']
                and type(reader) is int and reader == checked.get('capture_session'))

    def _refresh_connection_checks(self):
        if not hasattr(self, 'preflight'):
            return
        live = self.node.display_image() is not None
        report = self.preflight.results.get('fc', {}).get('metrics', {}).get('fc_status')
        rf_checked = isinstance(report, dict) and report.get('connected') is True
        current = getattr(self, '_live_fc_status', None)
        warning, issue = _fc_warning(current, report if rf_checked else None,
                                     expect_tailsitter=self._tailsitter_station)
        displayed_states = []
        for key, title in CONNECTION_CHECKS.items():
            result = self.preflight.results.get(key, {})
            state, detail = result.get('state', 'waiting'), result.get('detail', '점검 대기')
            format_error = key == 'video' and self.node.image_format_error
            if format_error:
                state, detail = 'fail', '영상 형식 오류'
            elif key == 'video' and state == 'pass' and not live:
                state, detail = 'fail', '현재 영상 미수신 · 과거 프레임 숨김'
            elif key == 'video' and state == 'pass' and not self._camera_check_matches():
                reason = '카메라 연결 변경' if self.node.current_usb_status() else '카메라 상태 미수신'
                state, detail = 'stale', reason + ' · 연속 수신 재점검 필요'
            displayed_states.append(state)
            caption = {'waiting': '대기', 'running': '점검 중', 'pass': '확인',
                       'fail': '실패', 'skip': '미확인', 'stale': '재점검'}[state]
            optional = (key in ('wifi', 'ssh', 'clock') and state == 'skip'
                        and result.get('metrics', {}).get('required') is False)
            if optional:
                caption = '사용 안 함'
            if key == 'fc' and state == 'fail':
                caption = '미완료'  # Readiness can fail while USB and heartbeat remain connected.
            label_state = state
            if key == 'video' and live and state != 'stale':
                caption, label_state = '수신', 'pass'
            tooltip = ('마지막 점검 결과 · ' + detail
                       if result and state not in ('running', 'stale') and not format_error else detail)
            if key == 'telemetry' and state in ('pass', 'waiting'):
                checked = result.get('checked_at')
                if getattr(self, '_live_rf', False):
                    caption, label_state = '수신', 'pass'
                    tooltip = '현재 RF 중계 응답 수신 · FC 상태 별도 확인\n' + tooltip
                elif state == 'pass' and not (
                        _real(checked) and 0 <= time.monotonic() - checked <= RF_REPLY_MAX_AGE_SEC):
                    caption, label_state = '점검 이력', 'waiting'
                    tooltip = '현재 RF 응답 미확인\n' + tooltip
            if key == 'fc' and (issue or current is not None or state == 'pass'):
                title = 'FC'
                if issue:
                    caption, label_state = warning, 'fail'
                elif current is not None and state in ('waiting', 'pass'):
                    caption, label_state = '수신', 'pass'
                elif state == 'pass':
                    caption, label_state = ('수신 이력' if rf_checked else '점검 이력'), 'waiting'
                if current is not None:
                    tooltip = '현재 수신 · ' + (issue or 'FC heartbeat') + '\n' + tooltip
                else:
                    tooltip = '현재 수신 미확인\n' + tooltip
                detail = tooltip
            label = self.connection_labels[key]
            label.setText(title + ' ' + caption)
            label.setToolTip(('현재 영상 수신 중\n' if key == 'video' and live else '') + tooltip)
            if label.property('checkState') != label_state:
                label.setProperty('checkState', label_state)
                label.style().unpolish(label)
                label.style().polish(label)
            self.check_detail_labels[key].setText(title + ': ' + detail)
        radio_busy = any(check.running for check in self._radio_checks()) or self.monitor.pending
        self.check_button.setEnabled(not radio_busy)
        self.rehearsal_button.setEnabled(not radio_busy)
        self.prepare_button.setEnabled(not radio_busy and self._prepare_input() is not None)
        self.prepare_button.setToolTip('관측 시각을 유지한 고정 경로를 Pi 메모리에 30초 보관합니다. 비행 명령은 보내지 않습니다.'
                                      if self.prepare_button.isEnabled() else '로컬 경로와 현장 설정·연결을 확인하세요.')
        owner = self.execution or self.prepare
        self.prepare_cancel_button.setEnabled(owner.running and not owner._stopping or self.monitor.pending)
        if self.execution:
            self.prepare_button.setToolTip('고정 경로·현장 기준·실제 FC 상태를 확인합니다. 출발은 별도 클릭입니다.')
            self.static_buttons['static_launch'].setEnabled(
                not issue and self._execution_ready() and not self._launch_recording_pending)
            if self.execution.running:
                # STOP remains reachable even when the camera has disappeared.
                self.static_buttons['static_abort'].setEnabled(True)
        self._refresh_flight_status(displayed_states, issue)
        self.rehearsal_button.setText('시험 중' if self.rehearsal.running else '시험 경로 준비')
        self.rehearsal_start_button.setEnabled(self.rehearsal.running and self.rehearsal.ready_hash is not None
                                              and not self.rehearsal.start_sent)
        self.rehearsal_cancel_button.setEnabled(self.rehearsal.running and not self.rehearsal._stopping or self.monitor.pending)
        self.check_button.setText('점검 중' if self.preflight.running else
                                  '재점검' if self.preflight.completed_at is not None else '연결 점검')
        if self.preflight.running:
            summary = '연결 점검 중'
        elif issue:
            summary = issue
        elif self.preflight.connection_ready and all(
                state == 'pass' or (key in ('wifi', 'ssh', 'clock') and state == 'skip'
                    and self.preflight.results.get(key, {}).get('metrics', {}).get('required') is False)
                for key, state in zip(CONNECTION_CHECKS, displayed_states)):
            summary = '마지막 연결 점검 · 수신 확인, 비행 미검증'
        else:
            summary = '마지막 점검 결과 · 미완료' if self.preflight.completed_at is not None else '연결 점검 대기'
        self.check_summary.setText(summary)

    def _refresh_flight_status(self, check_states, issue=''):
        """Explain the existing gates; this display never grants START permission."""
        blockers, details = [], []
        if issue:
            blockers.append(issue)
        if self.execution is None:
            blockers.append('실행 설정 없음' if self.node.station_mode == 'usb' else '관측 전용 모드')
        else:
            details.append(self.execution.detail)
        if self.node.station_mode == 'usb' and self.node.current_usb_status().get('field_calibration_valid') is not True:
            blockers.append('카메라 교정 미완료')
        for (key, title), state in zip(CONNECTION_CHECKS.items(), check_states):
            result = self.preflight.results.get(key, {})
            if state != 'pass':
                details.append(self.check_detail_labels[key].text())
            if state in ('fail', 'stale'):
                reasons = result.get('metrics', {}).get('reasons', [])
                blockers.append('실행기 기체 형식 미지원' if key == 'fc' and state == 'fail'
                                and isinstance(reasons, list) and 'multicopter' in reasons else
                                'Pi 시간차 확인 필요' if key == 'clock' and state == 'fail' else title + ' 재점검')
        if self.execution and self.execution.running and self.execution.start_sent:
            text = (issue + ' · ' if issue else '') + self.execution.detail
        elif not issue and self.static_buttons['static_launch'].isEnabled():
            text = '출발 가능 · 경로·FC 검증됨'
        else:
            text = '출발 불가 · ' + (' · '.join(blockers) if blockers else
                '교정된 경로·관측 락 대기' if self._prepare_input() is None else self.execution.detail)
        self.flight_connection.setText(text)
        detail = '\n'.join([text, *details])
        self.flight_connection.setToolTip(detail)
        self.static_buttons['static_launch'].setToolTip(detail)

    def _refresh_field(self, image, control):
        meta = (f'{image.width} × {image.height}' if image is not None else
                self.node.video_issue() or '미연결')
        fps = self.camera_viewport.display_fps(image is not None)
        if fps is not None:
            meta += f' · 표시 {fps:.0f} FPS'
        self.field_video_meta.setText(meta)
        phase = {'idle': '대기', 'patrolling': '순찰', 'centering': '중앙 정렬', 'tracking': '추적',
                 'zooming': '줌 전환', 'locked': '좌표 락', 'reacquiring': '재탐색',
                 'lock_lost': '표적 유실 · 락 해제 필요', 'blocked': '상세 확인'}.get(control.get('phase'), '대기')
        zoom = control.get('zoom')
        zoom_text = (f' · {zoom:g}×' if control.get('zoom_confirmed') is True
                     and type(zoom) in (int, float) and math.isfinite(zoom) and zoom > 0 else '')
        status = '짐벌 ' + phase + zoom_text
        pending = self.node.usb_pending
        confirmed = (control.get('phase') == 'locked' and control.get('zoom_confirmed') is True
                     and type(zoom) in (int, float) and math.isfinite(zoom)
                     and math.isclose(zoom, 5.5, abs_tol=.11))
        if pending is not None and pending.get('action') == 'lock':
            status += ' · 락 요청 중 · 응답 대기'
        elif confirmed:
            status += ' · 관측 락 확인'
        elif any(word in self.node.command_message for word in ('요청 거부', '응답 시간 초과', '세션 변경')):
            status += ' · ' + self.node.command_message
        elif control.get('lock_requested') is True:
            progress = {'blocked': '락 중단 · 상세 사유 확인', 'lock_lost': '표적 유실 · 락 해제 필요',
                'waiting': '짐벌 응답 대기', 'tracking': '락 수락 · 중앙 정렬 대기',
                'centering': '락 수락 · 중앙 정렬 대기', 'zooming': '락 수락 · 5.5× 줌 확인 대기',
                'reacquiring': '표적 재탐색'}.get(control.get('phase'), '락 상태 확인 대기')
            status += ' · ' + progress
        self.operation_status.setText(status)
        self.operation_status.setToolTip('\n'.join(str(item) for item in
            (self.node.command_message, control.get('reason', ''), self.turret_feedback.text()) if item))
        self._refresh_station_status()
        self._refresh_connection_checks()

    def _preflight_stopped(self):
        if self._close_pending:
            self.close()

    def closeEvent(self, event):
        if hasattr(self, 'preflight'):
            self._auto_check_timer.stop()
            self._auto_check_deadline = None
            self._close_pending = True
            self.monitor.close()
            for check in self._radio_checks():
                if check.running:
                    check.stop()
        # Request flight/transport stop before a bounded encoder flush can wait on IO.
        self._cancel_recorded_launch('화면 닫기')
        self.node.video_recorder.close()
        if hasattr(self, 'preflight') and any(check.running for check in self._radio_checks()):
            event.ignore()
            return
        if hasattr(self, 'monitor') and self.monitor.running:
            event.ignore()
            return
        super().closeEvent(event)

    def refresh(self):
        node = self.node
        node.check_clock()
        if hasattr(self, 'prepare'):
            self._validate_prepare_binding()
            self._refresh_diameter()
        observation, lock = node.station_packets()
        usb = node.current_usb_status()
        control = usb.get('gimbal_control') if isinstance(usb.get('gimbal_control'), dict) else {}
        mission = usb.get('mission') if isinstance(usb.get('mission'), dict) else {}
        rough = usb.get('rough_preview') if isinstance(usb.get('rough_preview'), dict) else None
        rough_display = False
        prepared_plan, prepared_world = {}, None
        local_preview = (mission.get('state') == 'preview_only'
                         and mission.get('geometry_ready') is True)
        path_needs_revalidation = (mission.get('state') == 'expired'
                                   or mission.get('command_ready') is not True
                                   or usb.get('coordinate_valid') is not True)
        # Incoming JSON is replaced on receipt, never mutated by the display.
        # Validate/copy its path once, not at the 30 Hz video repaint rate.
        cached = getattr(self, '_display_path_cache', None)
        if cached is not None and cached[0] is mission and cached[1] is rough:
            prepared_plan, prepared_world, rough_display = cached[2:]
        else:
            if node.station_mode == 'usb' and (mission.get('state') in ('prepared', 'expired') or local_preview):
                prepared_plan, prepared_world = display_path_geometry(mission)
            if (node.station_mode == 'usb' and not prepared_plan and isinstance(rough, dict)
                    and rough.get('state') == 'rough_preview'
                    and rough.get('geometry_ready') is True and rough.get('calibration_valid') is False
                    and rough.get('command_ready') is False and vector(rough.get('target_world'))
                    and vector(rough.get('home_world')) and type(rough.get('fresh')) is bool
                    and type(rough.get('frozen')) is bool and isinstance(rough.get('assumptions'), dict)
                    and type(rough.get('range_m')) in (int, float)
                    and math.isfinite(rough['range_m']) and rough['range_m'] > 0):
                prepared_plan, prepared_world = display_path_geometry(rough)
                rough_display = bool(prepared_plan)
            self._display_path_cache = mission, rough, prepared_plan, prepared_world, rough_display
        camera_axes = rough_display and rough.get('frame') == 'camera_base_z_up'
        camera_observation = current_camera_observation(usb, node.usb_received) if camera_axes else None
        path_state = ('실측 경로 입력 대기' if not prepared_plan else
                      '로컬 경로 초안 · 기체 전송 미준비' if local_preview else
                      '경로 초안 유지 · 재검증 필요 · 기체 명령 전송 없음'
                      if path_needs_revalidation else
                      '준비 경로 미리보기 · 기체 명령 전송 없음')
        execution = getattr(self, 'execution', None)
        if execution:
            path_state = execution.detail
        if prepared_plan and not rough_display and mission.get('home_source') == 'manual_user':
            path_state += ' · 수동 출발점 · FC 위치 아님'
        if rough_display:
            path_state = (f"추정 경로 · 카메라 기준 {rough['range_m']:.2f}m · 미교정 · 전송 불가"
                          + (' · 5m 이내 유지' if rough['frozen'] else '')
                          + (' · 관측 유실' if not rough['fresh'] else ''))
        elif (not prepared_plan and isinstance(rough, dict)
              and rough.get('calibration_valid') is False and rough.get('command_ready') is False
              and rough.get('reason') == 'target_too_low_for_preview_ascent'):
            path_state = '추정 목표 높이가 상승 경로 조건보다 낮음 · 미교정'
        image = node.display_image()
        for action, button in self.static_buttons.items():
            button.setEnabled(node.static_action_allowed(action))
        self.command_label.setText(node.command_message)
        video_issue = node.video_issue() if image is None else ''
        self.mode_label.setText('실시간 영상 수신' if image is not None else video_issue or '영상 수신 대기 / 두절')
        self.clock_label.setText(f"ROS {node.clocks()['sim_stamp']:.2f} s")
        displayed_topic = node.preview_topic if node.preview_fallback_active else node.image_topic
        self.target_card.update_value(f'{image.width} × {image.height}' if image is not None else '—', displayed_topic)
        coordinate_valid = usb.get('coordinate_valid') is True if node.station_mode == 'usb' else observation.get('valid') is True
        reason = usb.get('coordinate_reason', '수신 대기') if node.station_mode == 'usb' else observation.get('reason', '수신 대기')
        if node.preview_fallback_active:
            coordinate_valid, reason = False, '원본 미리보기 · 보정 영상/줌 일치 대기'
        self.speed_card.update_value('유효' if coordinate_valid else '대기', reason)
        self.distance_card.update_value(number(lock.get('target_drift_m'), 3) + ' m', '고정 목표와 현재 관측 차이')
        reapprove = lock.get('approval_state') not in (None, 'waiting', 'cancelled', 'approved', 'not_required')
        self.observer_summary.setText('좌표 송신 취소 → 브리지 취소 확인 → 재승인이 필요합니다.' if reapprove else
            '관측 좌표와 경로 목표를 분리합니다. 작은 측정 흔들림으로 고정 목표를 갱신하지 않습니다.')
        if node.station_mode == 'usb':
            xyz = usb.get('optical_xyz_m')
            optical_valid = coordinate_valid and vector(xyz)
            optical = ', '.join(f'{v:.3f}' for v in xyz) + ' m' if optical_valid else '미설정 / 유효하지 않음'
            distance = usb.get('range_m')
            calibrated_range = '미확인'
            if (optical_valid and usb.get('coordinate_basis') == 'supplied_calibration_and_balloon_diameter'
                    and type(distance) in (int, float) and finite(distance) and distance > 0):
                calibrated_range = f'≈ {distance:.2f} m'
            detail = ('카메라 광학 XYZ(오른쪽·아래·전방): ' + optical
                      + '\n최근 교정 관측 거리 ' + calibrated_range
                      + ('\n' + execution.detail if execution else
                         '\n경로 미리보기 준비 · 실제 기체 미연결' if prepared_plan else '\nNED 및 경로: 실측 입력 검증 대기'))
            if mission:
                detail += '\n경로 준비: ' + str(mission.get('reason', '상태 대기'))
                missing = mission.get('missing')
                if isinstance(missing, list) and missing:
                    detail += '\n필요 조건: ' + ', '.join(str(item) for item in missing)
                if prepared_plan and not rough_display and vector(mission.get('target_ned')):
                    detail += '\n준비 목표 NED: ' + ', '.join(f'{value:.3f}' for value in mission['target_ned']) + ' m'
                if mission.get('home_source') == 'manual_user':
                    detail += '\n수동 출발점 · FC 위치 아님'
                detail += '\n' + (execution.detail if execution else '기체 명령 전송 없음')
            self.observer_policy.setText('짐벌 순찰 · 3× 추적 → 5.5× 관측 락 → 좌표 검증 → 경로 준비\n'
                                         + ('Pi·FC 검증 후 별도 출발 요청' if execution else '실제 기체 명령 전송 없음'))
            self.observer_detail.setText(self.observer_policy.text() + '\n' + detail)
            card_state = ('미교정 추정 경로' if rough_display else
                          '로컬 경로 초안' if local_preview and prepared_plan else
                          '경로 재검증 필요' if prepared_plan and path_needs_revalidation else
                          '경로 준비됨' if prepared_plan else '경로 대기')
            self.observation_card.update_value(card_state,
                                               str(mission.get('reason', '실측 좌표·기체 위치 검증 대기')))
            path_reason = str(mission.get('reason', '카메라 교정·FC 위치 입력 확인'))
            missing = mission.get('missing')
            requirements = []
            if isinstance(missing, list) and missing:
                keys = list(dict.fromkeys(map(str, missing)))
                labels = [MISSION_INPUT_LABELS.get(key, key) for key in keys]
                path_reason += ' · 필요: ' + ', '.join(labels[:3])
                if len(labels) > 3:
                    path_reason += f' 외 {len(labels)-3}개'
                requirements = [': '.join(MISSION_INPUT_GUIDANCE.get(key, (key, '입력값과 상태를 확인하세요.')))
                                for key in keys]
            configuration = []
            revision = usb.get('field_profile_revision')
            if isinstance(revision, str) and revision.strip():
                configuration.append('현장 설정 ' + revision)
            if type(usb.get('locator_enabled')) is bool:
                configuration.append('좌표 추정 사용 설정' if usb['locator_enabled'] else '좌표 추정 꺼짐')
            if configuration:
                detail += '\n' + ' · '.join(configuration)
            if hasattr(self, 'path_requirements'):
                text = '\n'.join(requirements)
                if text != self.path_requirements.toPlainText():
                    self.path_requirements.setPlainText(text)
                self.path_requirements.setVisible(bool(requirements))
            summary = (path_state if prepared_plan else
                       '영상·관측 상태 미수신 · 연결 점검 필요' if not usb else '실측 경로 대기 · ' + path_reason)
            if rough_display:
                assumptions = rough['assumptions']
                zoom = assumptions.get('zoom')
                zoom_text = f'{zoom:g}' if type(zoom) in (int, float) and math.isfinite(zoom) else '—'
                reference = assumptions.get('range_reference_distance_m')
                reference_text = (f' · 단일거리 보정({reference:g}m 기준)'
                    if assumptions.get('zoom_reference_applied') is True
                    and assumptions.get('range_reference_basis') == 'single_distance_reference'
                    and type(reference) in (int, float) and math.isfinite(reference) and reference > 0 else '')
                home_offset = ' · '.join(f'{positive if value >= 0 else negative} {abs(value):g} m'
                    for value, (positive, negative) in zip(rough['home_world'],
                        (('앞', '뒤'), ('왼쪽', '오른쪽'), ('위', '아래'))) if value != 0) or '원점'
                display_target = camera_view_xyz(prepared_world) if camera_axes else prepared_world
                display_home = camera_view_xyz(rough['home_world']) if camera_axes else rough['home_world']
                summary += ('\n경로 목표 XYZ ' + ', '.join(f'{value:.0f}' for value in display_target)
                            + f" m · 경로 기준 거리 {rough['range_m']:.2f} m"
                            + f" · 지름 {number(assumptions.get('diameter_m'), 2)} m"
                            + f" · HFOV {number(assumptions.get('hfov_deg'), 0)}°"
                            + f' · {zoom_text}× 가정' + reference_text
                            + '\n수동 출발점 ' + ', '.join(f'{value:g}' for value in display_home)
                            + ' m · 카메라 ' + home_offset + ' · 수동 가정, FC 위치 아님')
                if camera_axes:
                    summary += ('\n현재 관측 XYZ ' + ', '.join(f'{value:.2f}' for value in
                        camera_view_xyz(camera_observation['target_world'])) + ' m' if camera_observation else
                        '\n현재 관측 없음 · 경로 목표만 유지')
                detail += '\n' + summary + '\n' + str(rough.get('reason', ''))
                detail += '\n수동 출발점은 입력한 카메라 상대 위치이며 SSH·텔레메트리로 측정한 위치가 아닙니다.'
                detail += ('\n경로 기준 거리는 마지막 채택 경로의 카메라–목표 직선거리입니다. '
                           '5m 이내 경로 유지 중에는 실시간 관측 거리와 다를 수 있습니다. '
                           '경로 길이는 드론 출발점부터의 누적 이동거리입니다.')
            if (isinstance(rough, dict) and rough.get('frame') == 'camera_base_z_up'
                    and rough.get('calibration_valid') is False and rough.get('command_ready') is False
                    and (not prepared_plan or rough_display)):
                camera_reference = ('카메라 원점 (0, 0, 0) m · 화면 X 오른쪽 / Y 정면 / Z 위 · FC·GPS 위치 아님')
                summary += '\n' + camera_reference
                detail += '\n' + camera_reference
            self.world_summary.setText(summary + ('\n' + ' · '.join(configuration) if configuration else ''))
            if self.world_summary.toolTip() != detail:
                self.world_summary.setToolTip(detail)
            if usb.get('photo_test') is True:
                diameter, hfov = usb.get('photo_test_diameter_m'), usb.get('photo_test_hfov_deg')
                valid_assumptions = all(type(v) in (int, float) and math.isfinite(v)
                                        for v in (diameter, hfov))
                assumptions = (f'사진 시험 · 지름 {diameter:.2f} m · HFOV {hfov:g}° 가정'
                               if valid_assumptions else '사진 시험 · 크기·화각 가정 미제공')
                photo = node.current_photo_range(image)
                detail += '\n' + assumptions + '\n' + (f"가정 거리 ≈ {photo['range_m']:.2f} m"
                    if photo is not None else '가정 거리: 새 검출 대기')
                detail += '\n가정 지름의 실제 풍선에 해당하는 거리 · 휴대폰까지의 실측 거리 아님 · 비행 좌표 사용 안 함'
        else:
            self.observation_card.update_value('전송 중' if lock.get('broadcasting') is True else '전송 없음',
                                               lock.get('approval_state', '브리지 연결 안 됨'))
            self.observer_policy.setText('기체 경로·비행 제어 연결 안 됨\n좌표 송신 승인은 Ethernet 브리지에서만 제공')
            self.world_summary.setText('NED 추정 목표 표시 · 드론 경로/비행 이력 없음')
            detail = (reason + '\n보정된 좌표 관측 대기' if node.preview_fallback_active
                      else coordinate_status_text(observation, lock))
            self.observer_detail.setText(self.observer_policy.text() + '\n' + detail)
        self.target_label.setText(detail)
        self.status_detail.setText(detail)
        backend = usb.get('detector_backend') if node.station_mode == 'usb' else None
        method = '검출 방식 미확인'
        if backend == 'opencv':
            method = 'OpenCV 색상·형상 검출'
        elif backend == 'yolo_opencv':
            # 처리 개수만 보고된다. 0개여도 ROI 설정이 꺼졌다고 볼 수 없다.
            method = f"YOLO + OpenCV · 색상 ROI {_reported_count(usb.get('color_roi_count'), '개')}"
        camera_status = f"{method} · {reason}\n입력: {displayed_topic}"
        if node.station_mode == 'usb' and 'processing_state' in usb:
            camera_status += f"\n처리 {usb['processing_state']} · {number(usb.get('processing_ms'), 1)} ms"
            if backend == 'yolo_opencv':
                camera_status += f" · YOLO {_reported_count(usb.get('inference_calls'), '회')}"
        self.camera_status.setText(camera_status)
        self.camera_summary.setText(('영상 수신 중' if image is not None else video_issue or '영상 수신 대기 / 과거 프레임 숨김')
            + (' · 좌우반전 표시' if node.mirror_view else ' · 원본 방향 표시')
            + '\n검출·좌표·제어는 원본 방향 기준'
            + (f"\nYOLO 후보 {_reported_count(usb.get('yolo_proposals'))} · 윤곽 측정 "
               f"{len(node.sensor_detections.detections) if node.sensor_detections is not None else '미확인'}"
               if backend == 'yolo_opencv' else ''))
        if node.station_mode == 'usb':
            gimbal = {'disabled': '영상만 · 짐벌 제어 꺼짐', 'waiting': '짐벌 제어 대기',
                      'ready': '짐벌 제어 연결 · 새 표적 대기',
                      'tracking': '풍선 조준 명령 중'}.get(usb.get('gimbal'),
                '짐벌 제어 연결' if usb.get('gimbal') in ('idle', 'patrolling', 'centering',
                    'zooming', 'locked', 'blocked', 'lock_lost', 'reacquiring') else '짐벌 상태 수신 대기')
            gimbal_reason = usb.get('gimbal_reason')
            if gimbal_reason == 'attitude received; physical tracking not verified':
                gimbal_reason = '자세 수신 · 실제 중앙 정렬은 영상으로 확인'
            if isinstance(gimbal_reason, str) and gimbal_reason:
                gimbal += '\n' + gimbal_reason
            if control:
                phase = {'idle': '정지 / 표적 대기', 'patrolling': '순찰 이동', 'centering': '표적 중앙 조준',
                         'tracking': '추적', 'locked': '관측 락', 'zooming': '줌 전환 대기',
                         'reacquiring': '근처 재탐색', 'lock_lost': '락 표적 유실 · 락 해제 필요',
                         'waiting': '상태 대기', 'blocked': '진행 차단'}.get(control.get('phase'), '상태 대기')
                gimbal += '\n' + phase
                requested = number(control.get('zoom_requested'), 1)
                zoom = number(control.get('zoom'), 1)
                if (control.get('zoom_confirmed') is True and type(control.get('zoom')) in (int, float)
                        and math.isfinite(control['zoom']) and control['zoom'] > 0):
                    gimbal += f'\n실제 줌 {zoom}× 확인' + _reported_view(usb)
                else:
                    gimbal += f'\n{requested}× 요청 · 실제 줌 확인 대기'
                if control.get('lock_requested') is True:
                    gimbal += '\n관측 락 요청됨 · 실측 좌표 검증 후 경로 준비'
            self.turret_feedback.setText(gimbal + '\n화면 반전은 제어축을 바꾸지 않음')
        else:
            self.turret_feedback.setText('짐벌 자세는 별도 피드백 필요 · 화면 반전은 제어축을 바꾸지 않음')
        self.table.setRowCount(0)
        for key, label in self.health_labels.items():
            label.setText({'camera': '● 영상' if image is not None else '○ 영상 대기',
                           'tracks': '● 좌표' if coordinate_valid else '○ 좌표 대기',
                           'background': ('● Pi 실행 상태 수신' if execution and execution.status
                                          else '○ Pi 실행 상태 대기' if execution else '○ 기체 경로 미연결')}.get(key, '○ 상태 미연결'))
        ned = observation.get('ned') if coordinate_valid and node.station_mode != 'usb' else None
        world = [ned[1], ned[0], -ned[2]] if vector(ned) else None
        if node.station_mode == 'usb':
            world = prepared_world
        if hasattr(self, 'field_path'):
            self.field_path.set_path(prepared_plan, world, path_state,
                show_camera=camera_axes, camera_axes=camera_axes,
                observation=camera_observation['target_world'] if camera_observation else None)
        else:
            self.flight_3d.set_path(prepared_plan, [], world, stale=not (prepared_plan or coordinate_valid))
        if node.station_mode == 'usb' and not hasattr(self, 'field_path'):
            self.flight_3d.summary.setText(f"World XYZ [m] · 준비 경로 {len(prepared_plan.get('samples', []))}점 · 기체 명령 전송 없음")
        self.plot.tracks = [dict(id=1, position=world, observed=not bool(prepared_plan))] if world else []
        self.plot.actual_path = []
        self.plot.observation_path = [row['position'] for row in prepared_plan.get('samples', [])]
        if not hasattr(self, 'field_path'):
            self.plot.update()
        self.render_image()
        if hasattr(self, 'preview_timing'):
            self.preview_timing.update_tooltip()
        if node.station_mode == 'sensor-sim' and hasattr(self, 'onboard_panel'):
            self.onboard_panel.update_feed(*node.onboard_display())
        if hasattr(self, 'coordinate_summary'):
            self.coordinate_summary.setText(detail)
        if hasattr(self, 'preflight'):
            self._refresh_field(image, control)
        if node.recorder.active:
            row, key = node.station_recording_row(usb, observation, image)
            if key != node.recorded_station_key and row['monotonic_ns'] - self.last_csv_write >= 100_000_000:
                node.recorder.write('selected_target.csv', row)
                node.recorded_station_key = key
                self.last_csv_write = row['monotonic_ns']
        self.refresh_recording()

    def render_image(self):
        self.tracking_only_box_drawn = False
        self.yolo_proposal_box_drawn = False
        self.visual_target_box_drawn = False
        self.visual_target_label = ''
        msg = self.node.display_image()
        if msg is None:
            self._clear_preview(self.node.video_issue() or '영상 수신 대기 / 과거 프레임 숨김')
            return
        scaled = self.scaled_camera_image(msg)
        if self.node.preview_fallback_active:
            self.camera_label.setPixmap(scaled)
            return  # Uncalibrated preview must not inherit metric/aiming overlays.
        proposals = self.node.yolo_proposals if self.node.station_mode == 'usb' else None
        visual_target = self.node.display_visual_target(msg)
        if (visual_target is None and proposals is not None and proposals.header.frame_id == msg.header.frame_id
                and abs(image_stamp(proposals) - image_stamp(msg)) < 1e-6):
            painter = QtGui.QPainter(scaled)
            painter.setPen(QtGui.QPen(QtGui.QColor('#66b8ff'), 2))
            for detection in proposals.detections:
                box = detection.bbox
                cx, cy, width, height = box.center.position.x, box.center.position.y, box.size_x, box.size_y
                if (not all(math.isfinite(v) for v in (cx, cy, width, height))
                        or width <= 0 or height <= 0 or not detection.results):
                    continue
                hypothesis = detection.results[0].hypothesis
                if not math.isfinite(hypothesis.score) or not 0 <= hypothesis.score <= 1:
                    continue
                x = msg.width - cx - width / 2 if self.node.mirror_view else cx - width / 2
                sx, sy = scaled.width() / msg.width, scaled.height() / msg.height
                painter.drawRect(QtCore.QRectF(x * sx, (cy - height / 2) * sy, width * sx, height * sy))
                painter.drawText(QtCore.QPointF(max(2., x * sx), max(14., (cy - height / 2) * sy - 3)),
                                 f'ballon {hypothesis.score:.1%} / NO RANGE')
                self.yolo_proposal_box_drawn = True
            painter.end()
        detections, tracking_only = self.node.display_detections()
        if (detections is not None and detections.header.frame_id == msg.header.frame_id
                and abs(image_stamp(detections) - image_stamp(msg)) < 1e-6):
            painter = QtGui.QPainter(scaled)
            painter.setPen(QtGui.QPen(QtGui.QColor('#ffca28' if tracking_only else '#72d6aa'), 2))
            for detection in detections.detections:
                box = detection.bbox
                cx, cy, width, height = box.center.position.x, box.center.position.y, box.size_x, box.size_y
                if not all(math.isfinite(v) for v in (cx, cy, width, height)) or width <= 0 or height <= 0:
                    continue
                x = msg.width - cx - width / 2 if self.node.mirror_view else cx - width / 2
                sx, sy = scaled.width() / msg.width, scaled.height() / msg.height
                painter.drawRect(QtCore.QRectF(x * sx, (cy - height / 2) * sy, width * sx, height * sy))
                if tracking_only:
                    painter.drawText(QtCore.QPointF(max(2., x*sx), max(14., (cy-height/2)*sy-3)),
                                     'TRACK ONLY / NO RANGE')
                    self.tracking_only_box_drawn = True
            painter.end()
        if visual_target is not None:
            box = visual_target.bbox
            cx, cy, width, height = box.center.position.x, box.center.position.y, box.size_x, box.size_y
            predicted = visual_target.id == 'yolo_predicted'
            painter = QtGui.QPainter(scaled)
            pen = QtGui.QPen(QtGui.QColor('#ffca28' if predicted else '#72d6aa'), 2)
            if predicted:
                pen.setStyle(QtCore.Qt.DashLine)
            painter.setPen(pen)
            x = msg.width - cx - width / 2 if self.node.mirror_view else cx - width / 2
            sx, sy = scaled.width() / msg.width, scaled.height() / msg.height
            painter.drawRect(QtCore.QRectF(x * sx, (cy - height / 2) * sy, width * sx, height * sy))
            metric_current = (detections is not None and bool(detections.detections) and not tracking_only
                              and detections.header.frame_id == msg.header.frame_id
                              and abs(image_stamp(detections) - image_stamp(msg)) < 1e-6)
            self.visual_target_label = (f'ballon {visual_target.results[0].hypothesis.score:.1%} / '
                                        + ('OBSERVED / ' + ('AIMING' if metric_current else 'NO RANGE')
                                           if self.node.station_mode == 'ethernet'
                                           else '박스 예측' if predicted else '영상 관측'))
            delay = image_stamp(msg) - image_stamp(self.node.visual_target)
            if self.node.station_mode == 'usb' and delay > 1e-6:
                self.visual_target_label += f' / +{delay * 1000:.0f} ms'
            painter.drawText(QtCore.QPointF(max(2., x * sx), max(14., (cy - height / 2) * sy - 3)),
                             self.visual_target_label)
            painter.end()
            self.visual_target_box_drawn = True
        self.camera_label.setPixmap(scaled)


def main(argv=None):
    args = arguments(argv)
    clear_opencv_qt_environment()
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([sys.argv[0]])
    load_fonts()
    node = StationNode(args.mode, args.image_topic, args.mirror_view, args.aiming_topic, args.preview_topic)
    command = [sys.executable, '-m', 'balloon_locator.station_preflight',
               '--pi-host', args.pi_host, '--telemetry-device', args.telemetry_device,
               '--telemetry-baud', str(args.telemetry_baud)]
    if args.mode == 'ethernet':
        command += ['--image-topic', node.preview_topic if args.preview_topic else node.image_topic]
    rehearsal_command = [sys.executable, '-m', 'balloon_locator.station_rehearsal',
                         '--pi-host', args.pi_host, '--telemetry-device', args.telemetry_device,
                         '--telemetry-baud', str(args.telemetry_baud), '--wait-for-start']
    prepare_command = [sys.executable, '-m', 'balloon_locator.station_prepare',
                       '--pi-host', args.pi_host, '--telemetry-device', args.telemetry_device,
                       '--telemetry-baud', str(args.telemetry_baud), '--hold']
    execution_command = ([sys.executable, '-m', 'balloon_locator.station_ground',
                          '--config', args.execution_config, '--execute', '--pi-host', args.pi_host,
                          '--telemetry-device', args.telemetry_device,
                          '--telemetry-baud', str(args.telemetry_baud)] if args.execution_config else None)
    monitor_command = [sys.executable, '-m', 'balloon_locator.station_live_status',
                       '--transport', args.status_transport, '--watch',
                       '--pi-host', args.pi_host, '--telemetry-device', args.telemetry_device,
                       '--telemetry-baud', str(args.telemetry_baud)]
    if args.execution_config:
        monitor_command += ['--execution-config', args.execution_config]
    window = StationDashboard(node, preflight_command=command, rehearsal_command=rehearsal_command,
                              prepare_command=prepare_command, execution_config=args.execution_config,
                              execution_command=execution_command, monitor_command=monitor_command)
    if hasattr(window, 'rtl'):
        window.configure_rtl(args.pi_host, args.execution_config, args.telemetry_device, args.telemetry_baud)
    window.configure_map(map_reference_from_config(args.map_config) if args.map_config else None)
    if hasattr(window, 'preflight'):
        app.aboutToQuit.connect(window.preflight.stop)
        app.aboutToQuit.connect(window.rehearsal.stop)
        app.aboutToQuit.connect(window.prepare.stop)
        app.aboutToQuit.connect(window.monitor.close)
        app.aboutToQuit.connect(window.rtl.stop)
        app.aboutToQuit.connect(window.level.stop)
        if window.execution:
            app.aboutToQuit.connect(window.execution.stop)
    previous = {sig: signal.signal(sig, lambda *_: window.close()) for sig in (signal.SIGINT, signal.SIGTERM)}
    if args.mode in ('usb', 'ethernet'):
        window.showMaximized()
    else:
        window.show()
    try:
        return app.exec_()
    finally:
        # Direct app.quit / exceptions also give the runner time to release RF.
        # The event loop has stopped here, so hide before bounded final cleanup.
        window.hide()
        if hasattr(window, 'preflight'):
            window.preflight.shutdown_after_event_loop()
            window.rehearsal.shutdown_after_event_loop()
            window.prepare.shutdown_after_event_loop()
            window.monitor.shutdown_after_event_loop()
            window.rtl.shutdown_after_event_loop()
            window.level.shutdown_after_event_loop()
            if window.execution:
                window.execution.shutdown_after_event_loop()
        window.close()
        node.stop_recording(method='application_exit')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
