"""Bounded, passive recording of the existing ROS camera stream."""
import csv
import math
from pathlib import Path
import shutil
import subprocess
import threading
import time


class StationVideoRecorder:
    """Keep one pending original frame; FFmpeg preserves elapsed arrival gaps."""
    fps_limit = 15.
    formats = {'rgb8': ('rgb24', 3), 'bgr8': ('bgr24', 3),
               'rgba8': ('rgba', 4), 'bgra8': ('bgra', 4), 'mono8': ('gray', 1)}

    def __init__(self):
        self.error = ''
        self.directory = None
        self.frames = self.dropped = self.throttled = 0
        self._thread = self._process = self._pending = None
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._last_submit = -math.inf
        self._geometry = None

    @property
    def active(self):
        return self._thread is not None and self._thread.is_alive() and not self.error

    @property
    def prepared(self):
        return self.active and self._ready.is_set() and self.frames > 0

    def context(self):
        return dict(file='gimbal_video.mkv', frame_times='gimbal_frames.csv',
                    source='original camera Image; no display mirror or overlay',
                    timing='VFR encoder input wallclock; source ROS and local receipt/write clocks are separate',
                    max_fps=self.fps_limit, frames=self.frames, queue_dropped=self.dropped,
                    rate_limited=self.throttled, error=self.error or None)

    def _frame(self, message):
        width, height, step = message.width, message.height, message.step
        pixel_format, channels = self.formats.get(message.encoding, (None, 0))
        stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
        if (not pixel_format or not 0 < width <= 4096 or not 0 < height <= 2160
                or width % 2 or height % 2 or step < width * channels
                or len(message.data) < height * step or not math.isfinite(stamp)):
            raise ValueError('지원하지 않는 영상 형식 또는 크기')
        geometry = width, height, pixel_format, channels
        if self._geometry is not None and geometry != self._geometry:
            raise ValueError('녹화 중 영상 크기·형식 변경')
        return message, time.monotonic(), stamp, geometry

    def start(self, directory, image, *, wait=True):
        if self.active:
            return True
        self.close()
        self.error = ''
        self.frames = self.dropped = self.throttled = 0
        self._geometry = None
        try:
            item = self._frame(image)
            self.directory = Path(directory)
            if not shutil.which('ffmpeg'):
                raise OSError('FFmpeg 실행 파일 없음')
            if any((self.directory / name).exists() for name in
                   ('gimbal_video.mkv', 'gimbal_frames.csv', 'gimbal_encoder.log')):
                raise OSError('기존 영상 파일 보존: 새 기록 세션이 필요합니다')
            self._geometry = item[3]
            self._pending = item
            self._last_submit = item[1]
            self._stop.clear()
            self._ready.clear()
            self._thread = threading.Thread(target=self._run, name='gimbal-video-recorder', daemon=True)
            self._thread.start()
            if wait and not self._ready.wait(3.):
                self.error = self.error or '영상 녹화 준비 시간 초과'
                self.close()
            return self.active and (self._ready.is_set() or not wait)
        except (OSError, ValueError, AttributeError) as error:
            self.error = str(error)
            return False

    def submit(self, image):
        if not self.active or self._stop.is_set():
            return
        try:
            item = self._frame(image)
        except (ValueError, AttributeError) as error:
            self.error = str(error)
            self._stop.set()
            return
        with self._condition:
            if item[1] - self._last_submit < 1. / self.fps_limit:
                self.throttled += 1
                return
            self._last_submit = item[1]
            self.dropped += self._pending is not None
            self._pending = item
            self._condition.notify()

    def _run(self):
        process = None
        try:
            width, height, pixel_format, channels = self._geometry
            command = ['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'error', '-n',
                '-f', 'rawvideo', '-pixel_format', pixel_format, '-video_size', f'{width}x{height}',
                '-framerate', '1000', '-use_wallclock_as_timestamps', '1', '-probesize', '32',
                '-analyzeduration', '0', '-i', 'pipe:0', '-vf', 'setpts=PTS-STARTPTS',
                '-vsync', 'vfr', '-enc_time_base', '1:1000', '-c:v', 'libx264',
                '-preset', 'ultrafast', '-tune', 'zerolatency', '-threads', '2',
                '-pix_fmt', 'yuv420p', '-flush_packets', '1', str(self.directory / 'gimbal_video.mkv')]
            with (self.directory / 'gimbal_encoder.log').open('xb') as log, \
                    (self.directory / 'gimbal_frames.csv').open('x', newline='', buffering=1) as stream:
                writer = csv.writer(stream)
                writer.writerow(('frame', 'source_ros_stamp_s', 'source_frame_id',
                    'received_monotonic_s', 'write_monotonic_s', 'repeat_at_stop',
                    'queue_dropped_total', 'rate_limited_total'))
                process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                           stderr=log, bufsize=0)
                self._process = process
                last = None
                while True:
                    with self._condition:
                        self._condition.wait_for(lambda: self._pending is not None or self._stop.is_set(), .1)
                        stopping = self._stop.is_set()
                        item, self._pending = self._pending, None
                    repeat = stopping and item is None
                    if repeat:
                        item = last  # Extend a final camera gap to recording stop, explicitly labelled.
                    if item is None:
                        if stopping:
                            break
                        if process.poll() is not None:
                            raise OSError('영상 인코더 종료 · gimbal_encoder.log 확인')
                        continue
                    message, received, stamp, _ = item
                    data = memoryview(message.data).cast('B')
                    row_bytes = width * channels
                    if message.step != row_bytes:
                        data = memoryview(b''.join(data[y * message.step:y * message.step + row_bytes]
                                                 for y in range(height)))
                    else:
                        data = data[:row_bytes * height]
                    written_at = time.monotonic()
                    while data:
                        count = process.stdin.write(data)
                        if not count:
                            raise OSError('영상 인코더 입력 중단')
                        data = data[count:]
                    self.frames += 1
                    writer.writerow((self.frames, stamp, message.header.frame_id, received,
                                     written_at, repeat, self.dropped, self.throttled))
                    last = item
                    if not self._ready.is_set():
                        deadline = time.monotonic() + 2.
                        output = self.directory / 'gimbal_video.mkv'
                        while not (output.exists() and output.stat().st_size > 0):
                            if process.poll() is not None or time.monotonic() >= deadline:
                                raise OSError('영상 파일 준비 실패 · gimbal_encoder.log 확인')
                            time.sleep(.01)
                        self._ready.set()
                    if repeat:
                        break
        except (OSError, ValueError) as error:
            self.error = self.error or str(error)
        finally:
            if process is not None:
                # Give FFmpeg EOF even on CSV errors so it can finish the MKV trailer.
                try:
                    process.stdin.close()
                    if process.wait(timeout=3.) != 0:
                        self.error = self.error or '영상 저장 실패 · gimbal_encoder.log 확인'
                except (OSError, subprocess.TimeoutExpired) as error:
                    self.error = self.error or str(error)
                    if process.poll() is None:
                        process.kill()
                    process.wait()
            self._process = None
            self._ready.set()

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify()
        thread = self._thread
        if thread is not None:
            thread.join(4.)
            if thread.is_alive():
                self.error = self.error or '영상 녹화 종료 시간 초과'
                process = self._process
                if process is not None and process.poll() is None:
                    process.kill()
                thread.join(1.)
        self._pending = None
