"""Gazebo의 영상 한 채널만 읽어 화면과 프레임별 판정 건수를 보여 준다."""
import argparse
import time

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from .gazebo_scene import GROUND_CAMERA_PROFILES
from .ros_utils import image_to_bgr
from .zoom_review import PROFILES, add_review_profile, inspect_frame, review_detector


PERIOD_NS = round(1e9 / GROUND_CAMERA_PROFILES['a8_mini_1080p']['rate_hz'])
LONG_GAP_NS = PERIOD_NS * 3 // 2


class ImageReview:
    def __init__(self, detector, display, profile):
        self.detector, self.display, self.profile = detector, display, profile
        self.frames = self.candidates = self.confirmed = self.rejected = 0
        self.first_stamp = self.first_delay_ns = None
        self.last_stamp = self.max_gap_ns = 0
        self.started = self.updated = None
        self.processing_sum = self.processing_max = 0.
        self.overruns = self.long_gaps = 0
        self.closed = False

    def receive(self, msg):
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        if stamp <= self.last_stamp:
            self.rejected += 1
            return
        received = time.monotonic()
        frame = image_to_bgr(msg)
        panel, found, confirmed = inspect_frame(frame, 1., self.detector, profile=self.profile, display=self.display)
        self.updated = time.monotonic()
        duration = self.updated - received
        self.processing_sum += duration
        self.processing_max = max(self.processing_max, duration)
        self.overruns += round(duration * 1e9) > PERIOD_NS
        if self.first_stamp is None:
            self.first_stamp = stamp
        else:
            gap = stamp - self.last_stamp
            self.max_gap_ns = max(self.max_gap_ns, gap)
            self.long_gaps += gap > LONG_GAP_NS
        if confirmed and self.first_delay_ns is None:
            self.first_delay_ns = stamp - self.first_stamp
        self.last_stamp = stamp
        if self.started is None:
            self.started = self.updated
            minimum = PROFILES[self.profile]['min_diameter_px']
            print(f'영상 수신 시작 · {msg.width}×{msg.height} · 윤곽 기준 {self.profile} · 최소 지름 {minimum:g}px',
                  flush=True)
        self.frames += 1
        self.candidates += int(found)
        self.confirmed += int(confirmed)
        if self.display:
            name = 'Gazebo | Camera'
            cv2.imshow(name, panel)
            self.closed = ((cv2.waitKey(1) & 255) in (27, ord('q'))
                           or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1)

    def report(self):
        elapsed = self.updated - self.started if self.frames > 1 else 0.
        rate = f'{(self.frames-1)/elapsed:.1f} fps' if elapsed > 0 else '주기 측정 대기'
        first = '미검출' if self.frames else '미수신'
        if self.first_delay_ns is not None:
            first = f'{self.first_delay_ns/1e6:.3f} ms'
        gap = f'{self.max_gap_ns/1e6:.3f} ms' if self.frames > 1 else '측정 불가'
        processing = (f'평균 {1000*self.processing_sum/self.frames:.3f} ms · 최대 {1000*self.processing_max:.3f} ms'
                      if self.frames else '측정 불가')
        print(f'수신·처리 {self.frames}장 · YOLO 후보 {self.candidates}장 · '
              f'윤곽 통과 {self.confirmed}장 · 중복·역순 제외 {self.rejected}장 · {rate}\n'
              f'호스트 프레임 처리 {processing} · {PERIOD_NS/1e6:g} ms 초과 {self.overruns}장\n'
              f'시뮬 노출 시각 기준 · 첫 수신→첫 윤곽 통과 {first} · 최대 프레임 간격 {gap}'
              f' · {LONG_GAP_NS/1e6:g} ms 초과 {self.long_gaps}구간', flush=True)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--model', required=True)
    p.add_argument('--device', required=True)
    p.add_argument('--seconds', type=float)
    p.add_argument('--topic', required=True)
    add_review_profile(p)
    p.add_argument('--headless', action='store_true')
    args = p.parse_args()
    cv2.setNumThreads(1)
    detector = review_detector(args.model, args.device)
    started = time.monotonic()
    detector.warmup()
    print(f'영상 구독 전 모델 준비 {time.monotonic()-started:.3f}초', flush=True)
    review = ImageReview(detector, not args.headless, args.profile)
    rclpy.init(args=[])
    node = Node('sim_camera_review', use_global_arguments=False)
    try:
        node.create_subscription(Image, args.topic, review.receive,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        waiting = last_report = time.monotonic()
        while rclpy.ok() and not review.closed:
            rclpy.spin_once(node, timeout_sec=.1)
            now = time.monotonic()
            if review.started is None:
                if now-waiting > 25.:
                    print('카메라 첫 프레임 수신 실패', flush=True)
                    return 2
                continue
            if now-review.updated > 3.:
                print('새 영상 수신 중단', flush=True)
                return 2
            if args.seconds is not None and now-review.started >= args.seconds:
                break
            if now-last_report >= 5.:
                review.report()
                last_report = now
        if not rclpy.ok():
            return 130
        return 0 if review.frames else 2
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    finally:
        review.report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if review.display:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
