#!/usr/bin/env python3
"""SIYI A8 mini 짐벌 제어/상태 노드 (UDP SDK).

발행: /gimbal/attitude (Vector3Stamped, x=yaw y=pitch z=roll [deg], 짐벌 보고값 그대로)
      /gimbal/zoom (Float32)
구독: /gimbal/cmd_rate (Vector3, x=yaw y=pitch 속도 -100..100), /gimbal/cmd_zoom (Float32, 절대 줌 배율)
서비스: /gimbal/center (Trigger)
"""
import math
import socket
import time
from collections import deque

import rclpy
from geometry_msgs.msg import Vector3, Vector3Stamped
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from std_msgs.msg import Float32
from std_srvs.srv import Trigger

from . import siyi_protocol as sp

REPLY_TIMEOUT_SEC = 0.3
MAX_DATAGRAMS_PER_POLL = 32
REPLY_SEQUENCE_HISTORY = 1024
TELEMETRY_COMMANDS = (sp.CMD_ATTITUDE, sp.CMD_CURRENT_ZOOM)
MOTION_COMMANDS = (sp.CMD_ROTATE, sp.CMD_CENTER, sp.CMD_MANUAL_ZOOM,
                   sp.CMD_ABSOLUTE_ZOOM)


class SiyiGimbalNode(Node):
    def __init__(self, **node_kwargs):
        super().__init__('siyi_gimbal_node', **node_kwargs)
        # Endpoint, timers and timing values are cached for this node's lifetime.
        self.declare_parameter('ip', '192.168.144.25', ParameterDescriptor(read_only=True))
        self.declare_parameter('port', 37260, ParameterDescriptor(read_only=True))
        self.declare_parameter('poll_hz', 20.0, ParameterDescriptor(read_only=True))
        self.declare_parameter('cmd_timeout_sec', 0.3, ParameterDescriptor(read_only=True))
        self.declare_parameter('attitude_latency_sec', 0.0, ParameterDescriptor(read_only=True))
        self.declare_parameter('enable_control', False,
                               ParameterDescriptor(read_only=True))

        self.enable_control = self.get_parameter('enable_control').value
        self.addr = (self.get_parameter('ip').value, int(self.get_parameter('port').value))
        self.latency = float(self.get_parameter('attitude_latency_sec').value)
        self.cmd_timeout = float(self.get_parameter('cmd_timeout_sec').value)
        hz = float(self.get_parameter('poll_hz').value)
        if (not all(math.isfinite(v) for v in (self.latency, self.cmd_timeout, hz))
                or self.latency < 0 or self.cmd_timeout <= 0 or hz <= 0):
            raise ValueError('invalid_gimbal_timing_configuration')

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.seq = 0
        self.rate_cmd = (0.0, 0.0)
        self.rate_cmd_time = 0.0
        self.rate_active = False
        self.stop_pending = False
        self._pending_requests = {}
        # SDK documents a frame SEQ, not an echo of the request's SEQ. Keep a
        # bounded duplicate history without assuming monotonic device counters.
        # Device reboot/old packets beyond this window need real-device checks.
        self._reply_sequences = {cmd: deque(maxlen=REPLY_SEQUENCE_HISTORY)
                                 for cmd in TELEMETRY_COMMANDS}

        self.pub_att = self.create_publisher(Vector3Stamped, '/gimbal/attitude', 10)
        self.pub_zoom = self.create_publisher(Float32, '/gimbal/zoom', 10)
        self.create_subscription(Vector3, '/gimbal/cmd_rate', self._on_rate, 10)
        self.create_subscription(Float32, '/gimbal/cmd_zoom', self._on_zoom, 10)
        self.create_service(Trigger, '/gimbal/center', self._on_center)

        self.create_timer(1.0 / hz, self._poll)
        self.create_timer(0.5, lambda: self._send(sp.CMD_CURRENT_ZOOM))
        self.get_logger().info(f'SIYI gimbal -> {self.addr[0]}:{self.addr[1]}')

    def _send(self, cmd, data=b''):
        if cmd in MOTION_COMMANDS and not self.enable_control:
            return False
        if cmd in TELEMETRY_COMMANDS:
            sent_at = time.monotonic()
            pending = self._pending_requests.get(cmd)
            if pending and 0 <= sent_at - pending[0] <= REPLY_TIMEOUT_SEC:
                return False  # Do not extend an outstanding request's lifetime.
            self._pending_requests.pop(cmd, None)
            request_stamp = self.get_clock().now().nanoseconds
        self.seq = (self.seq + 1) & 0xFFFF
        try:
            frame = sp.build_frame(cmd, data, self.seq)
            if self.sock.sendto(frame, self.addr) != len(frame):
                raise OSError('incomplete UDP datagram send')
            if cmd in TELEMETRY_COMMANDS:
                self._pending_requests[cmd] = (sent_at, request_stamp)
            return True  # Local UDP send only; not acknowledgement of device motion.
        except OSError as e:
            self.get_logger().warn(f'send 실패: {e}', throttle_duration_sec=2.0)
            return False

    def _on_rate(self, msg: Vector3):
        if not self.enable_control or not math.isfinite(msg.x) or not math.isfinite(msg.y):
            return
        if self.stop_pending:
            return  # Retry the failed stop at the bounded poll rate first.
        self.rate_cmd = (msg.x, msg.y)
        self.rate_cmd_time = time.monotonic()
        sent = self._send(sp.CMD_ROTATE, sp.encode_rotate(msg.x, msg.y))
        self.rate_active = not sent or msg.x != 0. or msg.y != 0.
        self.stop_pending = not sent

    def _on_zoom(self, msg: Float32):
        if (not self.enable_control or not math.isfinite(msg.data)
                or not 1. <= msg.data <= 255.9):
            return
        self._send(sp.CMD_ABSOLUTE_ZOOM, sp.encode_absolute_zoom(msg.data))

    def _on_center(self, _req, resp):
        resp.success = (self.enable_control and not getattr(self, 'stop_pending', False)
                        and self._send(sp.CMD_CENTER, b'\x01'))
        resp.message = ('Center datagram sent; physical position unconfirmed' if resp.success
                        else 'Center datagram not sent; physical position unconfirmed')
        return resp

    def _poll(self):
        if (self.enable_control and (getattr(self, 'stop_pending', False)
                or self.rate_active and time.monotonic() - self.rate_cmd_time > self.cmd_timeout)):
            sent = self._send(sp.CMD_ROTATE, sp.encode_rotate(0, 0))
            self.rate_active = self.stop_pending = not sent
            if sent:
                self.rate_cmd = (0., 0.)
            else:
                self.get_logger().warn(
                    '정지 송신 실패; 다음 poll에서 재시도. 실제 짐벌 정지 미확인.',
                    throttle_duration_sec=2.0)
        # Drain only a bounded batch before issuing the next request. A packet
        # already queued after an expired request cannot gain a new timestamp.
        for _ in range(MAX_DATAGRAMS_PER_POLL):
            try:
                buf, peer = self.sock.recvfrom(1024)
            except BlockingIOError:
                break
            except OSError as e:
                self.get_logger().warn(f'receive 실패: {e}', throttle_duration_sec=2.0)
                break
            if peer != self.addr:
                continue
            try:
                fr = sp.parse_frame(buf)
                pending = self._pending_requests.get(fr.cmd_id)
                if (not fr.ctrl & 2 or pending is None
                        or not 0 <= time.monotonic() - pending[0] <= REPLY_TIMEOUT_SEC
                        or fr.seq in self._reply_sequences[fr.cmd_id]):
                    continue
                if fr.cmd_id == sp.CMD_ATTITUDE:
                    yaw, pitch, roll = sp.decode_attitude(fr.data)
                    m = Vector3Stamped()
                    # Request-time bound, not a sensor capture timestamp. Repeated
                    # host receipt must not make the same attitude look newer.
                    t = pending[1] - int(self.latency * 1e9)
                    if t <= 0:
                        continue
                    m.header.stamp = rclpy.time.Time(nanoseconds=t).to_msg()
                    m.header.frame_id = 'gimbal'
                    m.vector.x, m.vector.y, m.vector.z = yaw, pitch, roll
                    self.pub_att.publish(m)
                elif fr.cmd_id == sp.CMD_CURRENT_ZOOM:
                    zoom = sp.decode_zoom(fr.data)
                    if zoom >= 1.:
                        self.pub_zoom.publish(Float32(data=zoom))
                self._reply_sequences[fr.cmd_id].append(fr.seq)
                del self._pending_requests[fr.cmd_id]
            except sp.ProtocolError as e:
                self.get_logger().warn(f'프레임 오류: {e}', throttle_duration_sec=2.0)
                continue
        else:
            return  # Drain the remaining queued packets before a new request.
        self._send(sp.CMD_ATTITUDE)


def main(args=None):
    rclpy.init(args=args)
    node = SiyiGimbalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._send(sp.CMD_ROTATE, sp.encode_rotate(0, 0))
        node.sock.close()
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__ == '__main__':
    main()
