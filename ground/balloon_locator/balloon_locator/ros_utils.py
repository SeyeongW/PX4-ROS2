import array
from contextlib import ExitStack
import signal

import cv2
import numpy as np
import rclpy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image


def image_to_bgr(msg: Image) -> np.ndarray:
    if msg.encoding not in ('bgr8', 'rgb8'):
        raise ValueError(f'지원하지 않는 인코딩: {msg.encoding}')
    if (msg.height <= 0 or msg.width <= 0 or msg.step < msg.width * 3
            or len(msg.data) != msg.height * msg.step):
        raise ValueError('invalid_image_layout')
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    arr = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else arr


def bgr_to_image(frame: np.ndarray, stamp, frame_id: str) -> Image:
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) <= 0):
        raise ValueError('expected_nonempty_bgr8_frame')
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = 'bgr8'
    msg.step = msg.width * 3
    # Copy directly into the message's owned buffer. Avoid a full-size bytes
    # temporary on every contiguous camera frame, including read-only frames.
    pixels = array.array('B')
    pixels.frombytes(memoryview(frame).cast('B') if frame.flags.c_contiguous else frame.tobytes())
    msg.data = pixels
    return msg


def spin_node(factory, args=None):
    """Close a standalone ROS context between callbacks, including on a paused simulation clock."""
    # Let take_message and the current callback finish before closing the context.
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    with ExitStack() as cleanup:
        for sig, handler in previous.items():
            cleanup.callback(signal.signal, sig, handler)
        cleanup.callback(rclpy.try_shutdown)
        node = factory()
        cleanup.callback(node.destroy_node)
        executor = rclpy.get_global_executor()
        cleanup.callback(executor.shutdown)
        executor.add_node(node)
        try:
            while not stopping and rclpy.ok():
                executor.spin_once(timeout_sec=0.1)
        finally:
            # Drop the node and the executor's pending callbacks before ROS handles.
            node.executor = None
