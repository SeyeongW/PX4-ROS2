"""Pipe/reconnect checks and an in-memory FFmpeg check; never open a camera."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import pytest

from balloon_locator import usb_capture


DEVICE = '/dev/v4l/by-id/usb-MACROSILICON_USB_Video-video-index0'


@pytest.mark.parametrize('pixel_format', ['mjpeg', 'nv12', 'yuv420p', 'yuyv422', 'bgr24'])
def test_explicit_capture_format_is_used_without_changing_bgr_output(pixel_format):
    camera = usb_capture.UsbCapture(DEVICE, input_format=pixel_format)
    command = camera._command()
    assert command[command.index('-input_format') + 1] == pixel_format
    assert command[command.index('-pix_fmt') + 1] == 'bgr24'


def test_unsupported_capture_format_is_rejected():
    with pytest.raises(ValueError, match='input format'):
        usb_capture.UsbCapture(DEVICE, input_format='unknown')


class FakeProcess:
    def __init__(self, command, **kwargs):
        self.command, self.options = command, kwargs
        read_fd, self.write_fd = os.pipe()
        self.stdout = os.fdopen(read_fd, 'rb', buffering=0)
        self.stderr = None
        self.error_fd = None
        if kwargs.get('stderr') == subprocess.PIPE:
            read_error,self.error_fd = os.pipe()
            self.stderr = os.fdopen(read_error,'rb',buffering=0)
        self.returncode = None
        self.terminated = self.killed = self.waited = False
        self._pipe_lock = threading.Lock()

    def write(self, data):
        os.write(self.write_fd, data)

    def log(self, data):
        os.write(self.error_fd,data)

    def eof(self):
        with self._pipe_lock:
            if self.write_fd is not None:
                os.close(self.write_fd)
                self.write_fd = None
            if self.error_fd is not None:
                os.close(self.error_fd)
                self.error_fd = None

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15
        self.eof()

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.eof()

    def wait(self, timeout):
        self.waited = True
        if self.returncode is None:
            raise subprocess.TimeoutExpired(self.command, timeout)
        return self.returncode


def wait_for(predicate):
    deadline = time.monotonic() + 2.
    while time.monotonic() < deadline:
        result = predicate()
        if result:
            return result
        time.sleep(.002)
    raise AssertionError('capture condition did not become true')


@pytest.fixture
def capture(monkeypatch):
    processes, connected = [], [True]
    original_exists = Path.exists
    monkeypatch.setattr(Path, 'exists', lambda path: connected[0]
                        if str(path) == DEVICE else original_exists(path))

    def check(path,*,allow_integrated_camera=False):
        assert str(path) == DEVICE
        assert allow_integrated_camera is camera.allow_integrated_camera
        if not connected[0]:
            raise OSError('USB capture disconnected')

    def launch(*args, **kwargs):
        process = FakeProcess(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(usb_capture, '_check_connected_device', check)
    monkeypatch.setattr(usb_capture.subprocess, 'Popen', launch)
    camera = usb_capture.UsbCapture(DEVICE, width=2, height=1)
    camera.RETRY_SECONDS = .01
    camera.POLL_SECONDS = .01
    camera.start()
    wait_for(lambda: processes)
    try:
        yield camera, processes, connected
    finally:
        camera.close()
        assert not camera._thread.is_alive()
        assert camera.latest() is None
        assert all(process.stdout.closed and process.waited for process in processes)


def test_partial_reads_form_one_frame_and_latest_slot_replaces_old(capture):
    camera, processes, _ = capture
    first = processes[0]
    first.write(b'\x01\x02')
    time.sleep(.02)
    assert camera.latest() is None
    first.write(b'\x03\x04\x05\x06')
    frame = wait_for(camera.latest)
    np.testing.assert_array_equal(frame.image, [[[1, 2, 3], [4, 5, 6]]])
    assert frame.sequence == 1 and frame.received_ns > 0
    assert 0 <= time.monotonic() - frame.received_monotonic < .5
    assert not frame.image.flags.writeable
    first.write(bytes(range(6)))
    second = wait_for(lambda: camera.latest() if camera.latest().sequence == 2 else None)
    assert camera.latest() is second
    assert second.received_monotonic >= frame.received_monotonic
    assert camera.status == 'streaming'
    command = first.command
    assert command[command.index('-i') + 1] == DEVICE
    assert command[command.index('-input_format') + 1] == 'mjpeg'
    assert command[command.index('-vf') + 1].startswith('fps=10,')
    assert command[-3:] == ['-f', 'rawvideo', 'pipe:1']
    assert first.options['stderr'] == subprocess.DEVNULL


def test_partial_eof_discards_frame_and_reconnect_preserves_sequence(capture):
    camera, processes, _ = capture
    processes[0].write(bytes(6))
    assert wait_for(camera.latest).sequence == 1
    processes[0].write(b'\x09\x09')
    processes[0].eof()
    wait_for(lambda: len(processes) == 2)
    assert camera.latest() is None
    assert processes[0].terminated and processes[0].waited and processes[0].stdout.closed
    processes[1].write(bytes([7] * 6))
    frame = wait_for(camera.latest)
    assert frame.sequence == 2 and np.all(frame.image == 7)
    assert all(process.command[process.command.index('-i') + 1] == DEVICE for process in processes)


def test_old_receipt_is_not_returned_as_new_observation(capture):
    camera, processes, _ = capture
    processes[0].write(bytes(6))
    frame = wait_for(camera.latest)
    with camera._lock:
        camera._latest = replace(frame, received_monotonic=time.monotonic() - 1.)
    assert camera.latest() is None
    assert 'stale' in camera.status


def test_usb_removal_clears_latest_and_retries_only_selected_path(capture):
    camera, processes, connected = capture
    processes[0].write(bytes(6))
    wait_for(camera.latest)
    connected[0] = False
    assert camera.latest() is None
    wait_for(lambda: processes[0].stdout.closed)
    time.sleep(.03)
    assert len(processes) == 1
    connected[0] = True
    wait_for(lambda: len(processes) == 2)
    assert processes[1].command[processes[1].command.index('-i') + 1] == DEVICE


def test_stall_reaps_child_and_reconnects(capture):
    camera, processes, _ = capture
    camera.STALL_SECONDS = .04
    processes[0].write(b'\x01')  # Incomplete frames do not refresh the stall timer.
    wait_for(lambda: len(processes) >= 2)
    assert processes[0].terminated and processes[0].stdout.closed
    assert camera.latest() is None


def test_close_interrupts_idle_pipe_and_is_idempotent(capture):
    camera, processes, _ = capture
    camera.start()  # An already running reader is not duplicated.
    started = time.monotonic()
    camera.close()
    camera.close()
    assert time.monotonic() - started < 1.
    assert len(processes) == 1 and processes[0].terminated
    assert camera.status == 'stopped'


@pytest.mark.parametrize('device', ['/dev/video0', '/dev/video5', '',
                                   '/dev/v4l/by-id/usb-HP_True_Vision_FHD_Camera-video-index0'])
def test_unstable_or_known_builtin_device_is_rejected(device):
    with pytest.raises(ValueError):
        usb_capture.UsbCapture(device)


@pytest.mark.parametrize('allow',[False,True])
def test_builtin_usb_id_requires_opt_in_even_with_external_alias(monkeypatch, tmp_path,allow):
    device = tmp_path / 'video0'
    sys = tmp_path / 'sys'
    usb = sys / 'usb'
    entry = usb / 'video0'
    entry.mkdir(parents=True)
    (entry / 'name').write_text('Renamed camera')
    (usb / 'idVendor').write_text('30c9')
    (usb / 'idProduct').write_text('00d9')
    monkeypatch.setattr(Path, 'is_char_device', lambda _: True)
    monkeypatch.setattr(usb_capture, 'Path', lambda value:
                        usb if str(value) == '/sys/class/video4linux' else Path(value))
    if allow:
        usb_capture._check_connected_device(device,allow_integrated_camera=True)
    else:
        with pytest.raises(ValueError, match='built-in HP'):
            usb_capture._check_connected_device(device)


def test_integrated_opt_in_keeps_explicit_path_and_does_not_allow_numbered_fallback():
    path='/dev/v4l/by-id/usb-HP_True_Vision_FHD_Camera-video-index0'
    camera=usb_capture.UsbCapture(path,allow_integrated_camera=True)
    assert str(camera.device)==path and camera.allow_integrated_camera
    assert camera._command()[camera._command().index('-i')+1]==path
    with pytest.raises(ValueError,match='by-id'):
        usb_capture.UsbCapture('/dev/video0',allow_integrated_camera=True)


def test_opt_in_is_forwarded_to_reconnect_validation_without_changing_selected_device(capture):
    camera,processes,_=capture
    camera.close()
    camera.allow_integrated_camera=True
    camera.start()
    wait_for(lambda:len(processes)==2)
    assert processes[-1].command[processes[-1].command.index('-i')+1]==DEVICE


def test_reap_kills_child_that_ignores_terminate():
    process = FakeProcess(['fake'])
    process.terminate = lambda: None
    usb_capture.UsbCapture._reap(process)
    assert process.killed and process.stdout.closed and process.waited


def test_reap_handles_child_exiting_between_poll_and_terminate():
    process = FakeProcess(['fake'])

    def just_exited():
        process.returncode = 0
        process.eof()
        raise ProcessLookupError()

    process.terminate = just_exited
    usb_capture.UsbCapture._reap(process)
    assert process.stdout.closed and process.waited


def test_negotiated_size_difference_is_letterboxed_to_exact_frame_size():
    camera = usb_capture.UsbCapture(DEVICE, width=8, height=8, input_fps=10)
    command = camera._command()
    # Stand in for a device delivering 16x8 when 8x8 was requested. Feed only
    # memory bytes through the exact production output filter, not V4L2.
    source = np.zeros((3, 8, 16, 3), dtype=np.uint8)
    source[:, :, :, 2] = 255
    output = subprocess.run(
        ['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'error',
         '-f', 'rawvideo', '-pixel_format', 'bgr24', '-video_size', '16x8',
         '-framerate', '10', '-i', 'pipe:0'] + command[command.index('-i') + 2:],
        input=source.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        timeout=5., check=True)
    assert len(output.stdout) == 3 * 8 * 8 * 3
    frames = np.frombuffer(output.stdout, dtype=np.uint8).reshape(3, 8, 8, 3)
    assert np.all(frames[:, :2] == 0) and np.all(frames[:, 6:] == 0)
    assert np.all(frames[:, 2:6, :, :2] == 0)
    assert np.all(frames[:, 2:6, :, 2] == 255)


def test_cleanup_failure_is_reported_without_spawning_competing_reader(capture, monkeypatch):
    camera, processes, _ = capture
    reap = camera._reap

    def fail_cleanup(_):
        raise OSError('child cleanup failed')

    monkeypatch.setattr(camera, '_reap', fail_cleanup)
    try:
        processes[0].eof()
        wait_for(lambda: not camera._thread.is_alive())
        assert 'cleanup failed' in camera.status and camera.latest() is None
        assert camera._process is processes[0] and len(processes) == 1
        with pytest.raises(RuntimeError, match='cleanup failed'):
            camera.start()
        with pytest.raises(RuntimeError, match='cleanup failed'):
            camera.close()
    finally:
        monkeypatch.setattr(camera, '_reap', reap)
    camera.close()
    assert processes[0].stdout.closed and camera._process is None


def start_strict(capture):
    camera,processes,_=capture
    camera.close()
    camera.require_native_size=True
    camera.RETRY_SECONDS=1.
    camera.start()
    wait_for(lambda:len(processes)==2)
    return camera,processes[-1]


def test_native_size_is_verified_from_input_metadata_before_a_frame_is_released(capture):
    camera,process=start_strict(capture)
    process.log(b"Input #0, video4linux2,v4l2, from '/dev/test':\n"
                b"  Stream #0:0: Video: mjpeg, yuvj422p(pc), 2x1, 30 fps\n")
    process.write(bytes(6))
    frame=wait_for(camera.latest)
    assert frame.native_size==(2,1)
    assert process.command[process.command.index('-vf')+1]=='fps=10'
    camera.close()
    assert process.stderr.closed


@pytest.mark.parametrize('metadata',[
    b"Input #0, video4linux2,v4l2, from '/dev/test':\n  Stream #0:0: Video: mjpeg, yuvj422p(pc), 4x1, 30 fps\n",
    b"Output #0, rawvideo, to 'pipe:1':\n  Stream #0:0: Video: rawvideo, bgr24, 2x1, 10 fps\n",
    b'Unrecognized metadata\n',
])
def test_mismatching_or_unverified_native_dimensions_never_release_frame(capture,metadata):
    camera,process=start_strict(capture)
    process.log(metadata)
    process.write(bytes(6))
    wait_for(lambda:process.stdout.closed)
    assert camera.latest() is None
    assert 'native source size' in camera.status


def test_installed_ffmpeg_input_metadata_matches_strict_size_parser():
    camera=usb_capture.UsbCapture(DEVICE,width=8,height=8,process_fps=10,require_native_size=True)
    command=camera._command()
    output=subprocess.run(
        ['ffmpeg','-hide_banner','-nostdin','-loglevel','info',
         '-f','rawvideo','-pixel_format','bgr24','-video_size','16x8',
         '-framerate','10','-i','pipe:0']+command[command.index('-i')+2:],
        input=np.zeros((3,8,16,3),np.uint8).tobytes(),stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,timeout=5.,check=True)
    # Strict mode leaves native pixels untouched; these cannot be packed as 8x8.
    assert len(output.stdout)==3*8*16*3
    input_section=output.stderr.decode().split('Output #')[0]
    import re
    match=re.search(r'Video:.*?,\s*(\d{1,5})x(\d{1,5})(?:[,\s\[])',input_section)
    assert match and tuple(map(int,match.groups()))==(16,8)
