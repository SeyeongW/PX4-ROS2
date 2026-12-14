"""Latest-frame HDMI/USB capture; timestamps are local receipt, not exposure.

Open the selected by-id device, or a built-in camera's interface-specific
by-path link in laptop test mode. A lost source is never replaced.
"""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import select
import subprocess
import threading
import time

import numpy as np


INPUT_FORMATS = ('mjpeg', 'nv12', 'yuv420p', 'yuyv422', 'bgr24')
_DEVICE_ERROR = re.compile(
    rb'Device or resource busy|Permission denied|Operation not permitted|Input/output error|'
    rb'Invalid argument|No such device|No space left on device|Operation not supported', re.I)


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray  # Read-only uint8 BGR; copy before drawing an overlay.
    sequence: int
    received_monotonic: float
    received_ns: int
    native_size: tuple = None  # Verified FFmpeg input dimensions, only in strict mode.
    capture_session: int = 0  # Reader instance within this process, not a hardware identifier.


def _device_path(device, *, allow_integrated_camera=False):
    path = Path(device)
    if allow_integrated_camera and path.parent == Path('/dev/v4l/by-path'):
        return path
    if path.parent != Path('/dev/v4l/by-id') or not path.name:
        raise ValueError('Use the explicit /dev/v4l/by-id/... device path')
    compact = path.name.lower().replace('_', '').replace('-', '')
    if not allow_integrated_camera and any(name in compact for name in ('hptruevision', 'hpwidevision', 'integratedcamera')):
        raise ValueError('The built-in laptop camera is not an allowed input')
    return path


def _check_connected_device(path, *, allow_integrated_camera=False):
    """Check the selected camera's identity on every open, including reconnects."""
    if not path.is_char_device():
        raise OSError('Selected USB capture device is disconnected')
    entry = Path('/sys/class/video4linux') / path.resolve().name
    name = (entry / 'name').read_text().strip().lower()
    integrated = any(label in name for label in ('hp true vision','hp wide vision','integrated camera'))
    if integrated and not allow_integrated_camera:
        raise ValueError('The built-in laptop camera is not an allowed input')
    for parent in entry.resolve().parents:
        vendor, product = parent / 'idVendor', parent / 'idProduct'
        if vendor.exists() and product.exists():
            ids = (vendor.read_text().strip().lower(), product.read_text().strip().lower())
            if ids == ('30c9', '00d9'):
                if not allow_integrated_camera:
                    raise ValueError('The built-in HP camera is not an allowed input')
                integrated = True
            if not integrated and path.parent == Path('/dev/v4l/by-path'):
                raise ValueError('A by-path input must identify a built-in laptop camera')
            # Serial-less dongles can share a by-id alias. In that case only
            # reconnect on the original physical USB route, even if videoN changes.
            serial_file = parent / 'serial'
            serial = serial_file.read_text().strip() if serial_file.exists() else ''
            return ids + (('serial', serial) if serial.strip('0') else ('port', parent.name))
    if integrated:
        return ('integrated', name)
    if path.parent == Path('/dev/v4l/by-path'):
        raise ValueError('A by-path input must identify a built-in laptop camera')
    raise OSError('USB capture identity unavailable')


class UsbCapture:
    """One FFmpeg reader, one latest frame, and bounded reconnect/shutdown waits.

    ``latest()`` returns the same sequence until another complete frame arrives;
    callers must not re-stamp or publish that sequence as a new observation.
    Receipt freshness cannot establish that the camera sensor itself is live.
    Output is fitted/padded to width x height without stretching; the device's
    negotiated native resolution may differ from that requested output size.
    With require_native_size, resizing is disabled and matching input dimensions
    must be observed in this FFmpeg session before any frame can be returned.
    """
    FRESHNESS_SECONDS = .5
    STALL_SECONDS = 2.
    RETRY_SECONDS = 1.
    POLL_SECONDS = .1

    def __init__(self, device, width=1920, height=1080, input_fps=30, process_fps=10,
                 *, input_format='mjpeg', require_native_size=False, allow_integrated_camera=False):
        self.allow_integrated_camera = bool(allow_integrated_camera)
        self.device = _device_path(device,allow_integrated_camera=self.allow_integrated_camera)
        if (isinstance(width, bool) or isinstance(height, bool)
                or int(width) != width or int(height) != height
                or not 0 < width <= 4096 or not 0 < height <= 2160):
            raise ValueError('Invalid USB capture image dimensions')
        if (not math.isfinite(input_fps) or not math.isfinite(process_fps)
                or not 0 < process_fps <= input_fps <= 60):
            raise ValueError('Require 0 < process_fps <= input_fps <= 60')
        self.width, self.height = int(width), int(height)
        self.input_fps, self.process_fps = float(input_fps), float(process_fps)
        if input_format not in INPUT_FORMATS:
            raise ValueError('Unsupported USB capture input format')
        self.input_format = input_format
        self.require_native_size = bool(require_native_size)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._process = None
        self._latest = None
        self._sequence = 0
        self._capture_session = 0
        self._identity = None
        self._opened_node = None
        self._status = 'stopped'

    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        if self._process is not None:
            raise RuntimeError('Previous USB capture cleanup failed; close it before restarting')
        self._stop.clear()
        self._set_status('waiting for USB capture')
        self._thread = threading.Thread(target=self._run, name='usb_capture', daemon=True)
        self._thread.start()

    def latest(self):
        with self._lock:
            frame = self._latest
            if frame is not None:
                try:
                    connected = self.device.exists()
                except OSError as error:
                    self._latest, self._status = None, f'USB capture unavailable: {error}'
                    return None
                if not connected:
                    self._latest, self._status = None, 'USB capture disconnected'
                elif time.monotonic() - frame.received_monotonic > self.FRESHNESS_SECONDS:
                    self._latest, self._status = None, 'USB capture frame stale'
            return self._latest

    @property
    def status(self):
        self.latest()  # Report stale/removal even between reader iterations.
        with self._lock:
            return self._status

    def close(self):
        self._stop.set()
        self._set_status('stopping')
        if self._thread is not None:
            self._thread.join(timeout=3.)
            if self._thread.is_alive():
                raise RuntimeError('USB capture reader did not stop within 3 seconds')
        if self._process is not None:
            try:
                self._reap(self._process)
            except (OSError, subprocess.TimeoutExpired) as error:
                self._set_status(f'USB capture cleanup failed: {error}')
                raise RuntimeError(self.status) from error
            self._process = None
        self._set_status('stopped')

    def _set_status(self, status):
        with self._lock:
            self._latest, self._status = None, status

    def _command(self):
        # Select original frames only. A constant-rate fps filter fills a camera
        # outage with duplicates, which the raw pipe would stamp as new arrivals.
        filters = []
        if self.process_fps < self.input_fps:
            rate = self.process_fps
            # Centre each input sample before assigning it to an output interval.
            offset = .5 * rate / self.input_fps
            filters.append(f"select='isnan(prev_selected_t)+gt(floor((t-start_t)*{rate:g}+{offset:g}),"
                           f"floor((prev_selected_t-start_t)*{rate:g}+{offset:g}))'")
        if not self.require_native_size:
            filters.extend((f'scale={self.width}:{self.height}:force_original_aspect_ratio=decrease',
                            f'pad={self.width}:{self.height}:(ow-iw)/2:(oh-ih)/2'))
        return ['ffmpeg', '-hide_banner', '-nostdin', '-nostats', '-loglevel',
                'info' if self.require_native_size else 'error',
                '-f', 'v4l2', '-input_format', self.input_format,
                '-video_size', f'{self.width}x{self.height}',
                '-framerate', f'{self.input_fps:g}', '-i', str(self.device),
                '-an', '-vsync', '0', '-vf', ','.join(filters) or 'null', '-pix_fmt', 'bgr24',
                '-f', 'rawvideo', 'pipe:1']

    def _read(self, process):
        self._capture_session += 1
        frame_size = self.width * self.height * 3
        offset = 0
        diagnostic = bytearray()
        input_header, native_size = False, None
        error_pipe = process.stderr
        error_tail = b''
        last_complete = time.monotonic()
        next_check = last_complete
        while not self._stop.is_set():
            now = time.monotonic()
            # A single raw frame can span hundreds of pipe reads.
            if now >= next_check:
                if not self.device.exists():
                    raise OSError('USB capture disconnected')
                if self._opened_node is not None and self.device.resolve() != self._opened_node:
                    raise OSError('USB capture disconnected: device link changed')
                next_check = now + self.POLL_SECONDS
            if now - last_complete > self.STALL_SECONDS:
                raise OSError('USB capture stalled: no complete frame')
            streams = [process.stdout] + ([error_pipe] if error_pipe is not None else [])
            ready, _, _ = select.select(streams, [], [], self.POLL_SECONDS)
            if not ready:
                continue
            if error_pipe in ready:
                chunk = os.read(error_pipe.fileno(),4096)
                if not chunk:
                    error_pipe = None
                error_tail = (error_tail + chunk)[-4096:]
                if self.require_native_size:
                    diagnostic.extend(chunk)
                if len(diagnostic) > 8192:
                    raise OSError('FFmpeg native-size metadata exceeds bounded buffer')
                while b'\n' in diagnostic:
                    line,_,rest = diagnostic.partition(b'\n')
                    diagnostic = bytearray(rest)
                    text = line.decode('utf-8',errors='replace').strip()
                    if text.startswith('Input #0,'):
                        input_header = True
                    elif text.startswith('Output #'):
                        input_header = False
                    if input_header and 'Stream #0:0' in text and 'Video:' in text:
                        found = re.search(r'Video:.*?,\s*(\d{1,5})x(\d{1,5})(?:[,\s\[])',text)
                        if found:
                            native_size = tuple(map(int,found.groups()))
                            if native_size != (self.width,self.height):
                                raise OSError(f'native source size {native_size} does not match calibration '
                                              f'{(self.width,self.height)}')
                if self.require_native_size and chunk and native_size is None:
                    # FFmpeg's input header may take several reads while stdout is already ready.
                    continue
            if process.stdout not in ready:
                continue
            if offset == 0:
                started = time.monotonic()
                image = np.empty((self.height, self.width, 3), dtype=np.uint8)
                pending = memoryview(image).cast('B')
            # Popen uses unbuffered stdout. One read cannot cross a frame boundary.
            count = process.stdout.readinto(pending[offset:])
            if not count:
                # stdout EOF may race a fragmented diagnostic. Drain only ready
                # bytes, bounded even if another process holds stderr open.
                for _ in range(8):
                    if error_pipe is None or not select.select([error_pipe], [], [], 0)[0]:
                        break
                    part = os.read(error_pipe.fileno(), 4096)
                    if not part:
                        break
                    error_tail = (error_tail + part)[-4096:]
                reason = _DEVICE_ERROR.search(error_tail)
                if reason:
                    raise OSError('USB capture: ' + reason.group().decode('ascii'))
                if process.poll() is not None:
                    raise OSError(f'FFmpeg exited with code {process.returncode}')
                raise OSError('USB capture EOF before a new complete frame')
            offset += count
            if offset != frame_size:
                continue
            offset = 0
            pending.release()
            if self.require_native_size and native_size != (self.width,self.height):
                raise OSError('native source size not verified; calibrated capture blocked')
            received_monotonic, received_ns = time.monotonic(), time.time_ns()
            if received_monotonic - started > self.FRESHNESS_SECONDS:
                self._set_status('USB capture frame stale')
                continue
            image.setflags(write=False)
            with self._lock:
                if self._stop.is_set():
                    return
                self._sequence += 1
                self._latest = CapturedFrame(image, self._sequence, received_monotonic, received_ns,
                                             native_size, self._capture_session)
                self._status = 'streaming'
            error_tail = b''
            last_complete = received_monotonic

    @staticmethod
    def _reap(process):
        try:
            if process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass  # It exited between poll() and terminate().
            try:
                process.wait(timeout=.5)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                process.wait(timeout=.5)
        finally:
            if process.stdout is not None:
                process.stdout.close()
            if getattr(process,'stderr',None) is not None:
                process.stderr.close()

    def _run(self):
        while not self._stop.is_set():
            process = None
            try:
                self._opened_node = self.device.resolve()
                identity = _check_connected_device(self.device, allow_integrated_camera=self.allow_integrated_camera)
                if self._sequence and identity != self._identity:
                    raise OSError('USB capture identity changed')
                self._identity = identity
                self._set_status('opening USB capture')
                process = subprocess.Popen(self._command(), stdin=subprocess.DEVNULL,
                                           stdout=subprocess.PIPE,
                                           stderr=subprocess.PIPE,
                                           bufsize=0)
                self._process = process
                self._read(process)
            except (OSError, ValueError) as error:
                self._set_status(str(error))
            finally:
                # No frame from a failed session may survive into a reconnect.
                with self._lock:
                    self._latest = None
                if process is not None:
                    try:
                        self._reap(process)
                    except (OSError, subprocess.TimeoutExpired) as error:
                        self._set_status(f'USB capture cleanup failed: {error}')
                        # Keep the handle for close(); do not start a competing reader.
                        return
                self._process = None
            if self._stop.wait(self.RETRY_SECONDS):
                break
