#!/usr/bin/env python3
"""온보드: 위방향 카메라로 풍선 검출 → (detected, dx_px, dy_px, radius_px) UDP 송신.

검출기: 기본은 Hailo-8 YOLO(--hef, 기본 ~/balloon.hef). --hsv를 주면 아래 HSV 색 검출 사용.

색 지정 방법 (--hsv-ranges):
  [lo_H lo_S lo_V hi_H hi_S hi_V] 6개씩, 여러 범위는 붙여서 12개·18개···
  빨강처럼 H=0/180 갈라진 색은 범위 두 쌍(12개) 사용.

  ── OpenCV HSV 값 (H: 0-180, S: 0-255, V: 0-255) ──────────────────────
  빨강   (lo)  0  120  70  (hi) 10 255 255  +  (lo) 170 120 70 (hi) 180 255 255
  주황        10  150  80       25 255 255
  노랑        25  150  80       35 255 255
  연두        35  100  60       65 255 255
  초록        65   80  50       85 255 255
  하늘        85   80  50      100 255 255
  파랑       100   80  50      130 255 255
  남색/보라  130   80  50      160 255 255
  분홍       160   80  50      170 255 255
  흰색         0    0 180      180  30 255   (채도 낮고 밝음)
  ──────────────────────────────────────────────────────────────────────

물리적 풍선 직경(m) 불필요 — 드론 유도에는 픽셀 오프셋만 사용.
최소/최대 반지름(px)은 너무 작은 잡음 / 너무 큰 오검출 제거용.

송신 포맷 (UDP, 4×float32 little-endian 16 바이트):
  [detected(0/1), dx_px, dy_px, radius_px]
  dx_px: 이미지 중심 기준 오른쪽 양수
  dy_px: 이미지 중심 기준 위가 양수 (이미지 y 반전)

수신 측: onboard/offboard_follower.py
"""
import argparse
import socket
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from balloon_detector import Detection, detect_balloons, parse_hsv_ranges


# Camera Module 3(imx708) 전체 화각 센서 모드. 이 모드로 고정해야 출력 해상도별 fx가 정해진다.
# 640x360 출력이면 fx = fy ≈ 470 px (4.74 mm / 1.4 um / 2304*2 * 640, 데이터시트 기준 근사).
PICAM_SENSOR_SIZE = (2304, 1296)


class Picamera2Capture:
    """cv2.VideoCapture와 같은 read()/release()를 제공하는 Picamera2 래퍼 (Pi 5 CSI 카메라용)."""

    def __init__(self, width, height, fps):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={'size': (width, height), 'format': 'RGB888'},   # RGB888 = 메모리상 BGR 순서 (OpenCV와 동일)
            sensor={'output_size': PICAM_SENSOR_SIZE, 'bit_depth': 10},
            controls={'FrameRate': float(fps)},
        )
        self.cam.configure(cfg)
        self.cam.start()

    def read(self):
        return True, self.cam.capture_array('main')

    def release(self):
        self.cam.stop()
        self.cam.close()


def run(args):
    yolo = None
    if not args.hsv:
        if not Path(args.hef).expanduser().is_file():
            sys.exit(f'모델 파일 없음: {args.hef} (--hef로 경로 지정, HSV로 돌리려면 --hsv)')
        from hailo_detector import HailoYolo
        yolo = HailoYolo(str(Path(args.hef).expanduser()), conf=args.conf, classes=args.classes)

    if args.picamera2:
        cap = Picamera2Capture(args.width, args.height, args.fps)
    else:
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            sys.exit(f'카메라 열기 실패: {args.device}')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_FPS, args.fps)

    ranges = parse_hsv_ranges(args.hsv_ranges)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dst = (args.host, args.port)

    t_log = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue

        h, w = frame.shape[:2]
        cx0, cy0 = w / 2.0, h / 2.0

        if yolo is not None:
            dets = []
            for x0, y0, x1, y1, sc, _ in yolo.detect(frame):     # score 내림차순
                d = ((x1 - x0) + (y1 - y0)) / 2.0                # 풍선: 가로/세로 평균을 지름으로
                if args.min_radius * 2 <= d <= args.max_radius * 2:
                    dets.append(Detection((x0 + x1) / 2, (y0 + y1) / 2, d, 1.0, sc,
                                          (x0, y0, x1 - x0, y1 - y0)))
        else:
            dets = detect_balloons(
                frame, ranges,
                min_diameter_px=args.min_radius * 2,
                max_diameter_px=args.max_radius * 2,
                min_circularity=args.min_circularity,
                min_fill=args.min_fill,
            )

        if dets:
            best = dets[0]                          # score 기준 가장 신뢰도 높은 것
            dx = best.cx - cx0
            dy = -(best.cy - cy0)                   # 이미지 y 아래 양수 → 반전
            r = best.diameter_px / 2.0
            payload = struct.pack('<4f', 1.0, dx, dy, r)

            if args.display:
                if yolo is not None:
                    bx, by, bw, bh = (int(v) for v in best.bbox)
                    cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                    cv2.putText(frame, f'{best.score:.2f}', (bx, max(by - 5, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                else:
                    cv2.circle(frame, (int(best.cx), int(best.cy)), int(r), (0, 255, 0), 2)
                cv2.putText(frame, f'r={r:.0f}px dx={dx:.0f} dy={dy:.0f}',
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            payload = struct.pack('<4f', 0.0, 0.0, 0.0, 0.0)

        sock.sendto(payload, dst)

        now = time.monotonic()
        if now - t_log > 2.0:
            if dets:
                print(f'[detector] 검출: r={dets[0].diameter_px/2:.0f}px  '
                      f'dx={dets[0].cx-cx0:.0f}  dy={-(dets[0].cy-cy0):.0f}', flush=True)
            else:
                print('[detector] 미검출', flush=True)
            t_log = now

        if args.display:
            cv2.imshow('balloon detector', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if yolo is not None:
        yolo.close()
    if args.display:
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__)
    ap.add_argument('--device', default='/dev/video0')
    ap.add_argument('--picamera2', action='store_true',
                    help='Pi CSI 카메라(Camera Module 3 등)를 Picamera2로 읽음. --device 무시. '
                         '640x360 권장 (interceptor --fx 470 --fy 470)')
    ap.add_argument('--width',  type=int, default=640)
    ap.add_argument('--height', type=int, default=480)
    ap.add_argument('--fps',    type=int, default=30)
    ap.add_argument('--host',   default='127.0.0.1')
    ap.add_argument('--port',   type=int, default=15760)

    # 빨강 풍선 기본값 (0-10 + 170-180)
    ap.add_argument(
        '--hsv-ranges', type=int, nargs='+',
        default=[0, 120, 70, 10, 255, 255, 170, 120, 70, 180, 255, 255],
        metavar='INT',
        help='HSV 범위, 6개씩 [lo_H lo_S lo_V hi_H hi_S hi_V ...]. 독스트링 색상표 참고.')

    ap.add_argument('--min-radius',      type=float, default=10.0,
                    help='최소 반지름 [px] — 잡음 제거')
    ap.add_argument('--max-radius',      type=float, default=400.0,
                    help='최대 반지름 [px] — 오검출 제거')
    ap.add_argument('--min-circularity', type=float, default=0.6,
                    help='원형도 하한 [0-1]')
    ap.add_argument('--min-fill',        type=float, default=0.55,
                    help='채움비 하한 [0-1]')
    ap.add_argument('--hef', default=str(Path.home() / 'balloon.hef'),
                    help='Hailo-8 YOLO 모델(.hef, NMS 포함) 경로. 기본 검출기 (기본값: ~/balloon.hef)')
    ap.add_argument('--hsv', action='store_true',
                    help='YOLO 대신 HSV 색 검출 사용 (--hsv-ranges, --min-circularity, --min-fill 적용)')
    ap.add_argument('--conf', type=float, default=0.3, help='YOLO 신뢰도 하한 [0-1]')
    ap.add_argument('--classes', type=int, nargs='+', default=None, metavar='ID',
                    help='YOLO에서 풍선으로 볼 클래스 ID (기본: 전부)')
    ap.add_argument('--display', action='store_true',
                    help='디버그 창 (헤드리스 환경에서는 끌 것)')

    run(ap.parse_args())


if __name__ == '__main__':
    main()
