"""Passive camera views; image/status subscriptions never issue flight commands."""
from collections import deque
import json
import math
from sys import float_info
import time


COORDINATE_TOPICS = {'observation': '/balloon/status', 'lock': '/balloon/bridge_status'}
DISPLAY_CHANNELS = {'rgb8': 3, 'bgr8': 3, 'mono8': 1}


def _display_number(value):
    # JSON integers can overflow both math.isfinite() and fixed-point formatting.
    return type(value) in (int, float) and abs(value) <= float_info.max


def valid_image_layout(message):
    """Check the pixel format, dimensions and row storage accepted by the preview."""
    channels = DISPLAY_CHANNELS.get(message.encoding, 0)
    return (channels > 0 and 0 < message.width <= 8192 and 0 < message.height <= 8192
            and message.step >= message.width * channels
            and len(message.data) >= message.step * message.height)


def coordinate_status_text(observation, lock):
    """Keep current measurements and the immutable mission target visibly distinct."""
    def xyz(value):
        if (not isinstance(value, (list, tuple)) or len(value) != 3
                or not all(_display_number(v) for v in value)):
            return None
        return ', '.join(f'{v:.3f}' for v in value) + ' m'
    drift = lock.get('target_drift_m')
    drift_text = f'{drift:.3f} m' if _display_number(drift) else '미제공'
    filtered = xyz(observation.get('ned'))
    if 'locked_ned' in lock:
        frozen = '경로 고정 NED: ' + (xyz(lock['locked_ned']) or '미제공')
    else:
        target = lock.get('target_ned') if lock.get('locked') else None
        frozen = '경로 고정 기체 EKF NED: ' + (xyz(target) or '미제공')
    return ('원시 관측 NED: ' + (xyz(observation.get('raw_ned')) or '미제공')
            + '\n필터 관측 NED: ' + (filtered or '미제공')
            + (' · 유효' if filtered and observation.get('valid') is True else ' · 유효하지 않은 후보 / 대기')
            + '\n' + frozen
            + '\n고정점 편차: ' + drift_text + ' · 상태: '
            + str(lock.get('target_lock_state', 'locked' if lock.get('locked') else 'unlocked')))


def image_stamp(message):
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def current_exposure(message, now, timeout):
    return -.05 <= now - image_stamp(message) <= timeout


def current_frame(message, received, now, timeout):
    """Both exposure time and receipt time must be current, including paused sim."""
    return (message is not None and received is not None
            and current_exposure(message, now, timeout)
            and 0 <= time.monotonic_ns() - received <= timeout * 1e9)


def camera_node(base):
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    class CameraNode(base):
        def __init__(self, **kwargs):
            self.camera_epoch = 0
            self.onboard_frames = {}
            self.onboard_observation = {}
            self.onboard_observation_received = None
            self.coordinate_packets = {}
            super().__init__(**kwargs)
            self.mirror_view = bool(self.declare_parameter('mirror_view', True).value)
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            for kind, suffix in (('raw', 'image_raw'), ('annotated', 'annotated')):
                self.create_subscription(Image, '/jol/onboard_camera/' + suffix,
                    lambda msg, kind=kind: self.receive_onboard_image(kind, msg), qos)
            self.create_subscription(String, '/jol/onboard_camera/observation',
                                     self.receive_onboard_observation, 1)
            for kind, topic in COORDINATE_TOPICS.items():
                self.create_subscription(String, topic,
                    lambda msg, kind=kind: self.receive_coordinate_status(kind, msg), 1)

        def recording_context(self):
            context = super().recording_context()
            context['telemetry_topics'] = dict(context.get('telemetry_topics', {}), **COORDINATE_TOPICS)
            return context

        def receive_coordinate_status(self, kind, message):
            if self.simulation_display:
                self.check_clock()
            try:
                packet = json.loads(message.data, parse_constant=lambda _: None)
                stamp = packet.get('stamp') if isinstance(packet, dict) else None
                if not _display_number(stamp):
                    raise ValueError('invalid_status_stamp')
                prior = self.coordinate_packets.get(kind) if self.simulation_display else None
                if not self.simulation_display or (stamp - self.last_ros_stamp <= .05
                                                   and (not prior or stamp >= prior[0]['stamp'])):
                    received = prior[1] if prior and stamp == prior[0]['stamp'] else time.monotonic_ns()
                    self.coordinate_packets[kind] = (packet, received)
                if self.recorder.active:
                    self.recorder.write('telemetry.jsonl', dict(self.clocks(),
                        topic=COORDINATE_TOPICS[kind], data=packet))
            except (ValueError, TypeError, OverflowError, RecursionError):
                self.coordinate_packets.pop(kind, None)

        def coordinate_status(self):
            current = {}
            now = self.clocks()['sim_stamp']
            for kind, (packet, received) in self.coordinate_packets.items():
                if (-.05 <= now - packet['stamp'] <= self.stale_timeout
                        and 0 <= time.monotonic_ns() - received <= self.stale_timeout * 1e9):
                    current[kind] = packet
            mission = self.packets.get('static_status', {}) if self.display_fresh('static_status') else {}
            return current.get('observation', {}), current.get('lock', mission)

        def check_clock(self):
            previous = self.last_ros_stamp
            super().check_clock()
            if previous is not None and self.last_ros_stamp < previous:
                self.camera_epoch += 1
                self.onboard_frames.clear()
                self.onboard_observation = {}
                self.onboard_observation_received = None
                self.coordinate_packets.clear()
                return True
            return False

        def _new_camera_frame(self, message, previous, timeout):
            if not current_exposure(message, self.last_ros_stamp, timeout):
                return False
            if previous is None or message.header.frame_id != previous.header.frame_id:
                return True
            stamp, prior = message.header.stamp, previous.header.stamp
            if stamp == prior:
                # Accept a repaired image without extending a valid frame's lifetime.
                return not valid_image_layout(previous) and valid_image_layout(message)
            return (stamp.sec, stamp.nanosec) > (prior.sec, prior.nanosec)

        def receive_image(self, message):
            self.check_clock()
            if self._new_camera_frame(message, self.latest_image, self.stale_timeout):
                self._store_image(message)

        def receive_onboard_image(self, kind, message):
            self.check_clock()
            previous, _ = self.onboard_frames.get(kind, (None, None))
            if self._new_camera_frame(message, previous, self.stale_timeout):
                self.onboard_frames[kind] = (message, time.monotonic_ns())

        def receive_onboard_observation(self, message):
            self.check_clock()
            try:
                packet = json.loads(message.data)
                stamp = packet.get('observation_stamp') if isinstance(packet, dict) else None
                if not _display_number(stamp):
                    raise ValueError('invalid_observation_stamp')
                self.onboard_observation = packet
                self.onboard_observation_received = time.monotonic_ns()
            except (ValueError, TypeError, RecursionError):
                self.onboard_observation = {}
                self.onboard_observation_received = None

        def onboard_display(self):
            now = self.clocks()['sim_stamp']
            raw, raw_received = self.onboard_frames.get('raw', (None, None))
            raw_ready = current_frame(raw, raw_received, now, self.stale_timeout) and valid_image_layout(raw)
            for kind in ('annotated', 'raw'):
                message, received = self.onboard_frames.get(kind, (None, None))
                if current_frame(message, received, now, self.stale_timeout):
                    # Prefer live raw video when annotated processing falls >250ms behind.
                    if (kind == 'annotated' and raw_ready
                            and (not valid_image_layout(message) or image_stamp(raw) - image_stamp(message) > .25)):
                        continue
                    observation = self.onboard_observation
                    age = time.monotonic_ns() - (self.onboard_observation_received or 0)
                    if not (kind == 'annotated' and observation.get('frame_fresh') is True
                            and abs(image_stamp(message) - observation.get('observation_stamp', -math.inf)) < 1e-6
                            and 0 <= age <= self.stale_timeout * 1e9):
                        observation = {}
                    return message, kind, observation
            return None, 'stale' if self.onboard_frames else 'waiting', {}

    return CameraNode


def camera_dashboard(base):
    from PyQt5 import QtCore, QtWidgets
    from jol_perception.experiment_ui import camera_pixmap

    class PreviewTiming(QtCore.QObject):
        """최근 2초의 화면 갱신율과 같은 프레임의 수신→첫 그리기 시간."""
        def __init__(self, window):
            super().__init__(window)
            self.label = window.camera_label
            self.label.installEventFilter(self)
            self.camera_epoch = window.node.camera_epoch
            # 재표시를 구별하되 큰 원본 영상은 붙잡아 두지 않는다.
            self.painted = deque(maxlen=window.node.image_history.maxlen + 1)
            self.paint_times = deque(maxlen=121)
            self.delays = deque(maxlen=121)

        def _reset_fps(self):
            self.paint_times.clear()
            self.delays.clear()
            if self.label.toolTip():
                self.label.setToolTip('')

        def eventFilter(self, watched, event):
            if event.type() == QtCore.QEvent.Hide:
                self._reset_fps()
            elif event.type() == QtCore.QEvent.Paint:
                window = self.parent()
                if self.camera_epoch != window.node.camera_epoch:
                    self.camera_epoch = window.node.camera_epoch
                    self.painted.clear()
                    self._reset_fps()
                frame = window.rendered_image if not self.label.text() else None
                received = window.rendered_received_ns
                key = (id(frame), received)
                if frame is None:
                    self._reset_fps()
                elif received is not None and key not in self.painted:
                    self.painted.append(key)
                    now = time.monotonic()
                    self.paint_times.append(now)
                    delay = time.monotonic_ns() - received
                    if delay >= 0:
                        self.delays.append((now, delay / 1e6))
            return super().eventFilter(watched, event)

        def latencies_ms(self):
            cutoff = time.monotonic() - 2.
            while self.delays and self.delays[0][0] <= cutoff:
                self.delays.popleft()
            return [value for _, value in self.delays]

        def update_tooltip(self):
            if self.label.text() or not self.label.isVisible():
                self._reset_fps()
                return
            values = sorted(self.latencies_ms())
            n = len(values)
            tip = (
                f'최근 2초 · {n}장 · ROS 수신 → Qt 첫 그리기\n'
                f'중앙값 {(values[(n-1)//2]+values[n//2])/2:.1f} ms · P95 {values[math.ceil(.95*n)-1]:.1f} ms'
                if n else '')
            if self.label.toolTip() != tip:
                self.label.setToolTip(tip)

        def display_fps(self, image_available):
            if not image_available or not self.label.isVisible():
                self._reset_fps()
                return None
            now = time.monotonic()
            cutoff = now - 2.
            # Keep the paint at or before the window boundary as an interval anchor.
            while len(self.paint_times) > 1 and self.paint_times[1] <= cutoff:
                self.paint_times.popleft()
            if len(self.paint_times) >= 2:
                span = now - max(cutoff, self.paint_times[0])
                if span >= .5:
                    return (len(self.paint_times) - 1) / span
            return None

    class CameraPanel(QtWidgets.QFrame):
        def __init__(self):
            super().__init__()
            self.setObjectName('onboardCameraPanel')
            self.setProperty('role', 'panel')
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(10, 6, 10, 6)
            layout.setSpacing(4)
            title = QtWidgets.QLabel('드론 탑재 카메라 · 영상 모니터')
            title.setProperty('role', 'heading')
            layout.addWidget(title)
            subtitle = QtWidgets.QLabel('고정 기수 카메라 / 원본 비율')
            subtitle.setProperty('role', 'muted')
            layout.addWidget(subtitle)
            self.image = QtWidgets.QLabel()
            self.image.setObjectName('onboardCameraPreview')
            self.image.setAlignment(QtCore.Qt.AlignCenter)
            self.image.setMinimumSize(300, 135)
            self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
            self.image.setStyleSheet('background:#252a31; color:#d6dde6;')
            layout.addWidget(self.image, 1)
            self.summary = QtWidgets.QLabel()
            self.summary.setObjectName('onboardCameraSummary')
            self.summary.setTextFormat(QtCore.Qt.PlainText)
            self.summary.setWordWrap(True)
            layout.addWidget(self.summary)
            self.message = self.pixmap = None

        def update_feed(self, message, kind, observation):
            if message is None:
                self.message = self.pixmap = None
                self.image.setText('영상 수신 대기' if kind == 'waiting' else '영상 두절 / 과거 프레임 숨김')
                self.summary.setText('검출 상태 미확인 · 영상 모니터 전용')
                return
            resized = self.image.size()
            if message is not self.message:
                try:
                    self.pixmap = camera_pixmap(message)
                    self._shown_size = None
                    self.message = message
                except (ValueError, TypeError):
                    self.message = self.pixmap = None
                    self.image.setText('영상 형식 오류')
                    self.summary.setText('검출 상태 미확인 · 영상 모니터 전용')
                    return
            if resized != self._shown_size:
                self.image.setPixmap(self.pixmap.scaled(resized, QtCore.Qt.KeepAspectRatio,
                                                        QtCore.Qt.FastTransformation))
                self._shown_size = resized
            detected = ('풍선 후보 검출' if observation.get('detected') is True else
                        '풍선 미검출' if observation.get('detected') is False else '검출 상태 미확인')
            source = '기존 검출 주석' if kind == 'annotated' else '원본 영상'
            self.summary.setText(f'{source} · 노출 {image_stamp(message):.2f}s\n{detected} · 영상 모니터 전용')

    class CameraDashboard(base):
        def __init__(self, node, start_timer=True):
            super().__init__(node, start_timer=start_timer)
            self.preview_timing = PreviewTiming(self)
            self.camera_label.setMinimumWidth(300)
            self.onboard_panel = CameraPanel()
            panels = self.content_splitter.widget(0)
            panels.insertWidget(1, self.onboard_panel)
            panels.setSizes([400, 400, 480])
            self.coordinate_summary = QtWidgets.QLabel()
            self.coordinate_summary.setObjectName('coordinateStabilitySummary')
            self.coordinate_summary.setWordWrap(True)
            self.coordinate_summary.setTextFormat(QtCore.Qt.PlainText)
            self.world_summary.parentWidget().layout().addWidget(self.coordinate_summary)
            self.refresh()

        def pump_ros(self):
            # 상태창과 별도로, 한 번의 ROS 처리에서 마지막에 받은 영상만 표시한다.
            node = self.node
            main, preview = node.latest_image, getattr(node, 'preview_image', None)
            raw = node.onboard_frames.get('raw')
            annotated = node.onboard_frames.get('annotated')
            super().pump_ros()
            if getattr(node, 'station_mode', None) == 'usb' and node.recorder.active:
                return  # USB 녹화 중에는 기존 33 ms 기록 화면 주기를 유지한다.
            if main is not node.latest_image or preview is not getattr(node, 'preview_image', None):
                self.render_image()
            if (raw is not node.onboard_frames.get('raw')
                    or annotated is not node.onboard_frames.get('annotated')):
                self.onboard_panel.update_feed(*node.onboard_display())

        def _preview_frame(self):
            # Reject a stale preview before conversion, without changing the recorded sample.
            image = super()._preview_frame()
            if current_frame(image, self.node.image_received_ns(image),
                             self.node.clocks()['sim_stamp'], self.node.stale_timeout):
                return image

        def refresh(self):
            super().refresh()
            if not hasattr(self, 'onboard_panel'):
                return
            self.onboard_panel.update_feed(*self.node.onboard_display())
            self.coordinate_summary.setText(coordinate_status_text(*self.node.coordinate_status()))
            if self.rendered_image is None:
                reason = '형식 오류' if self._preview_format_error else '미수신 / 두절'
                self.camera_summary.setText(f'짐벌 영상 {reason} · 검출 상태 미확인')
            self.preview_timing.update_tooltip()

    return CameraDashboard
