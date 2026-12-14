#!/usr/bin/env python3
"""온보드: 위방향 카메라로 풍선 검출 → (detected, dx_px, dy_px, radius_px) UDP 송신.

기본: Raspberry Pi Camera Module 3(picamera2) + Hailo-8 YOLO(.hef). 모델 경로는 아래 HEF_PATH.
--detector hsv 로 아래 HSV 색 검출, --camera v4l2 로 USB 카메라(/dev/video*) 사용.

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

수신 측: drone/tailsitter_onboard.py (또는 interceptor.py). 기본은 설정검사이며 --execute에서만 카메라/UDP를 연다.
"""
import argparse
import math
import socket
import struct
import time
from contextlib import ExitStack
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from balloon_detector import Detection, detect_balloons, parse_hsv_ranges


# ── 파라미터 ───────────────────────────────────────────────────────────
# 여기 값을 고치면 기본값이 바뀐다. 실행 옵션(--이름)으로 주면 그 값이 우선한다.
CAMERA = 'picamera2'                                                  # picamera2: Pi CSI 카메라(Camera Module 3), v4l2: USB 카메라(--device)
DEVICE = '/dev/video0'                                                # v4l2 카메라 장치
WIDTH = 640
HEIGHT = 360
FPS = 30
HOST = '127.0.0.1'
PORT = 15760
HSV_RANGES = [0, 120, 70, 10, 255, 255, 170, 120, 70, 180, 255, 255]  # HSV 범위, 6개씩 [lo_H lo_S lo_V hi_H hi_S hi_V ...]. 독스트링 색상표 참고.
MIN_RADIUS = 10.0                                                     # 최소 반지름 [px] — 잡음 제거
MAX_RADIUS = 400.0                                                    # 최대 반지름 [px] — 오검출 제거
MIN_CIRCULARITY = 0.6                                                 # 원형도 하한 [0-1]
MIN_FILL = 0.55                                                       # 채움비 하한 [0-1]
DETECTOR = 'yolo'                                                     # yolo: Hailo-8 .hef 모델, hsv: 색 검출(--hsv-ranges 등)
HEF_PATH = str(Path.home() / 'balloon.hef')                           # Hailo-8 YOLO 모델(.hef, NMS 포함) 경로
CONF = 0.3                                                            # YOLO 신뢰도 하한 [0-1]
IOU = 0.45                                                            # NMS IoU 기준 [0-1] (NMS 없는 HEF일 때)
CLASSES = None                                                        # YOLO에서 표적으로 볼 클래스 ID (기본: 전부)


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


# ── Hailo-8 YOLO (.hef) ─────────────────────────────────────────────────
# 출력 1개(HailoRT NMS 포함 HEF)와 원본 출력 6개(YOLOv8/YOLO11 DFL 또는 YOLO26, CPU에서 디코딩+NMS) 지원.
# NMS 출력 (FLOAT32, by-class): results[name][배치][클래스] = (N, 5) [y_min, x_min, y_max, x_max, score],
# 좌표는 모델 입력(레터박스 포함) 기준 0~1 정규화.
# (x0, y0, x1, y1, score, class_id) 원본 프레임 픽셀 좌표
Box = Tuple[float, float, float, float, float, int]


def letterbox(img: np.ndarray, out_w: int, out_h: int):
    """비율 유지 리사이즈 + 회색(114) 패딩. (패딩된 이미지, scale, pad_x, pad_y) 반환."""
    h, w = img.shape[:2]
    s = min(out_w / w, out_h / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    px, py = (out_w - nw) // 2, (out_h - nh) // 2
    out = np.full((out_h, out_w, 3), 114, np.uint8)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s, px, py


def decode_nms(by_class, in_w: int, in_h: int, s: float, px: int, py: int,
               conf: float, classes: Optional[Sequence[int]]) -> List[Box]:
    """by-class NMS 출력(한 이미지분) -> 원본 프레임 좌표 박스 목록 (score 내림차순)."""
    out: List[Box] = []
    for cid, dets in enumerate(by_class):
        if classes is not None and cid not in classes:
            continue
        for d in np.asarray(dets, dtype=np.float32).reshape(-1, 5):
            y0, x0, y1, x1, sc = (float(v) for v in d)
            if sc < conf:
                continue
            out.append(((x0 * in_w - px) / s, (y0 * in_h - py) / s,
                        (x1 * in_w - px) / s, (y1 * in_h - py) / s, sc, cid))
    out.sort(key=lambda b: b[4], reverse=True)
    return out


def decode_raw_yolo(outs, in_w: int, in_h: int, s: float, px: int, py: int, conf: float,
                    classes: Optional[Sequence[int]], iou: float, reg_max: int = 16) -> List[Box]:
    """NMS 없는 YOLO HEF 원본 출력(스케일별 박스 + 클래스 (H,W,nc)) -> 원본 프레임 박스.

    박스 채널 4*reg_max(64): YOLOv8/YOLO11, DFL(16칸 softmax 기댓값)로 l,t,r,b 거리.
    박스 채널 4: YOLO26 (DFL 없음), 값이 곧 l,t,r,b 거리(격자 단위).
    클래스 점수가 0~1 밖이면 sigmoid를 적용한다. YOLO26은 NMS가 필요 없지만 적용해도 결과는 같다.
    """
    groups = {}
    for a in outs:
        a = np.asarray(a, dtype=np.float32)
        a = a.reshape(a.shape[-3:])
        groups.setdefault(a.shape[:2], []).append(a)
    xyxy, scores, cids = [], [], []
    for (gh, gw), arrs in groups.items():
        box = [a for a in arrs if a.shape[2] in (4, 4 * reg_max)]
        cls = [a for a in arrs if a.shape[2] not in (4, 4 * reg_max)]
        if len(arrs) != 2 or len(box) != 1 or len(cls) != 1:
            raise RuntimeError(f'YOLO 출력 형식을 알 수 없음: {[a.shape for a in arrs]}')
        stride = in_w / gw
        c = cls[0].reshape(-1, cls[0].shape[2])
        if c.min() < 0 or c.max() > 1:
            c = 1.0 / (1.0 + np.exp(-c))
        if classes is not None:
            keep_cls = np.zeros(c.shape[1], bool)
            keep_cls[[k for k in classes if k < c.shape[1]]] = True
            c = np.where(keep_cls, c, 0.0)
        cid = c.argmax(1)
        sc = c[np.arange(len(c)), cid]
        idx = np.nonzero(sc >= conf)[0]
        if idx.size == 0:
            continue
        if box[0].shape[2] == 4:                                   # YOLO26: 거리 직접 출력
            d = box[0].reshape(-1, 4)[idx]
        else:                                                      # YOLOv8/11: DFL
            d = box[0].reshape(-1, 4, reg_max)[idx]
            d = np.exp(d - d.max(2, keepdims=True))
            d = (d / d.sum(2, keepdims=True)) @ np.arange(reg_max, dtype=np.float32)   # (n, 4) l,t,r,b
        ax = (idx % gw + 0.5) * stride
        ay = (idx // gw + 0.5) * stride
        xyxy.append(np.stack([ax - d[:, 0] * stride, ay - d[:, 1] * stride,
                              ax + d[:, 2] * stride, ay + d[:, 3] * stride], 1))
        scores.append(sc[idx])
        cids.append(cid[idx])
    if not xyxy:
        return []
    xyxy, scores, cids = np.concatenate(xyxy), np.concatenate(scores), np.concatenate(cids)
    b = xyxy + cids[:, None] * 4096.0                         # 클래스별 NMS (클래스마다 좌표를 떨어뜨림)
    keep = cv2.dnn.NMSBoxes(np.c_[b[:, :2], b[:, 2:] - b[:, :2]].tolist(), scores.tolist(), conf, iou)
    out: List[Box] = []
    for k in np.asarray(keep).reshape(-1):
        x0, y0, x1, y1 = xyxy[k]
        out.append(((x0 - px) / s, (y0 - py) / s, (x1 - px) / s, (y1 - py) / s, float(scores[k]), int(cids[k])))
    out.sort(key=lambda bx: bx[4], reverse=True)
    return out


class HailoYolo:
    def __init__(self, hef_path: str, conf: float = 0.3, classes: Optional[Sequence[int]] = None,
                 iou: float = 0.45):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice)
        self.conf, self.classes, self.iou = conf, (set(classes) if classes else None), iou
        self._stack = ExitStack()
        hef = HEF(hef_path)
        self._dev = self._stack.enter_context(VDevice())
        ng = self._dev.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
        in_info = hef.get_input_vstream_infos()[0]
        out_infos = hef.get_output_vstream_infos()
        self.in_name, self.out_names = in_info.name, [o.name for o in out_infos]
        self.nms_in_hef = len(out_infos) == 1          # 1개: HailoRT NMS 포함, 여러 개: 원본 출력 -> CPU에서 디코딩+NMS
        self.in_h, self.in_w = int(in_info.shape[0]), int(in_info.shape[1])
        self._pipe = self._stack.enter_context(InferVStreams(
            ng,
            InputVStreamParams.make(ng, format_type=FormatType.UINT8),
            OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)))
        self._stack.enter_context(ng.activate(ng.create_params()))
        mode = 'NMS 포함' if self.nms_in_hef else f'원본 출력 {len(out_infos)}개, CPU 디코딩+NMS'
        print(f'[hailo] {hef_path} 입력 {self.in_w}x{self.in_h}, {mode}', flush=True)

    def detect(self, bgr: np.ndarray) -> List[Box]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # YOLO 학습 입력은 RGB
        img, s, px, py = letterbox(rgb, self.in_w, self.in_h)
        res = self._pipe.infer({self.in_name: img[np.newaxis]})
        if self.nms_in_hef:
            return decode_nms(res[self.out_names[0]][0], self.in_w, self.in_h, s, px, py, self.conf, self.classes)
        return decode_raw_yolo([res[n] for n in self.out_names], self.in_w, self.in_h, s, px, py,
                               self.conf, self.classes, self.iou)

    def close(self):
        self._stack.close()



def detection_payload(measurement, shape):
    """현재 관측만 기존 16바이트 UDP 형식으로 변환한다."""
    if measurement is None:
        return struct.pack('<4f', 0., 0., 0., 0.)
    height, width = shape[:2]
    return struct.pack('<4f', 1., measurement.cx-width/2,
                       height/2-measurement.cy, measurement.diameter_px/2)


def draw_roi_overlay(frame, result):
    """광류 계산 이후에만 호출한다: 청록 검색 영역, 초록 관측, 노랑 예측."""
    cyan, green, yellow = (255, 255, 0), (0, 255, 0), (0, 255, 255)
    if result.search_roi is not None:
        x, y, width, height = result.search_roi
        cv2.rectangle(frame, (x, y), (x+width-1, y+height-1), cyan, 1)
    for detection in result.observations:
        x, y, width, height = map(int, detection.bbox)
        cv2.rectangle(frame, (x, y), (x+width, y+height), green, 2)
        cv2.putText(frame, f'{detection.score:.2f}', (x, max(y-5, 60)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, green, 1)
    if result.target is not None and result.target.source == 'predicted':
        x, y, width, height = map(int, result.target.bbox)
        cv2.rectangle(frame, (x, y), (x+width, y+height), yellow, 2)
        cv2.putText(frame, 'PREDICT', (x, max(y-5, 60)),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, yellow, 1)
    search = 'ROI' if result.search_roi is not None else 'FULL SEARCH'
    state = 'TRACKING' if result.state == 'detected' else result.state.upper()
    status = f'{search} | {state}'
    cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, 28), (20, 20, 20), -1)
    cv2.putText(frame, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .52,
                yellow if result.measurement is None else cyan, 1)


def run(args):
    yolo = None
    if args.detector == 'yolo':
        hef = Path(args.hef).expanduser()
        if not hef.is_file():
            raise RuntimeError(f'모델 파일 없음: {hef} (HEF_PATH 또는 --hef로 지정, HSV는 --detector hsv)')
        yolo = HailoYolo(str(hef), conf=args.conf, classes=args.classes, iou=args.iou)
    if args.camera == 'picamera2':
        try:
            cap = Picamera2Capture(args.width, args.height, args.fps)
        except Exception:
            if yolo is not None:yolo.close()
            raise
    else:
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            if yolo is not None:yolo.close()
            raise RuntimeError(f'카메라 열기 실패: {args.device}')
    sock = None
    try:
        if args.camera != 'picamera2':
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            cap.set(cv2.CAP_PROP_FPS, args.fps)

        ranges = parse_hsv_ranges(args.hsv_ranges)

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        dst = (args.host, args.port)

        roi_pipeline = None
        if args.roi_tracking:
            from roi_tracking import OnboardRoiTracker
            roi_pipeline = OnboardRoiTracker(yolo, confidence=args.conf,
                                            min_radius=args.min_radius, max_radius=args.max_radius)
        if args.display:
            cv2.namedWindow('balloon detector', cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow('balloon detector', 960, 540)

        t_log = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]
            cx0, cy0 = w / 2.0, h / 2.0

            roi_result = None
            if roi_pipeline is not None:
                roi_result = roi_pipeline.process(frame, time.monotonic())
                dets = list(roi_result.observations)
            elif yolo is not None:
                dets = []
                for x0, y0, x1, y1, sc, _ in yolo.detect(frame):     # score 내림차순
                    d = ((x1 - x0) + (y1 - y0)) / 2.0                # 가로/세로 평균을 지름으로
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

            best = (roi_result.measurement if roi_result is not None else
                    dets[0] if dets else None)
            payload = detection_payload(best, frame.shape)
            if best is not None:
                dx = best.cx - cx0
                dy = -(best.cy - cy0)                   # 이미지 y 아래 양수 → 반전
                r = best.diameter_px / 2.0

                if args.display and roi_result is None:
                    if yolo is not None:
                        bx, by, bw, bh = (int(v) for v in best.bbox)
                        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
                        cv2.putText(frame, f'{best.score:.2f}', (bx, max(by - 5, 15)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    else:
                        cv2.circle(frame, (int(best.cx), int(best.cy)), int(r), (0, 255, 0), 2)
                    cv2.putText(frame, f'r={r:.0f}px dx={dx:.0f} dy={dy:.0f}',
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if args.display and roi_result is not None:
                draw_roi_overlay(frame, roi_result)

            sock.sendto(payload, dst)

            now = time.monotonic()
            if now - t_log > 2.0:
                if best is not None:
                    print(f'[detector] 검출: r={best.diameter_px/2:.0f}px  '
                          f'dx={best.cx-cx0:.0f}  dy={-(best.cy-cy0):.0f}', flush=True)
                else:
                    print('[detector] 미검출', flush=True)
                if roi_result is not None:
                    search = 'ROI' if roi_result.search_roi is not None else 'FULL SEARCH'
                    print(f'[roi] {search} state={roi_result.state} roi={roi_result.search_roi} '
                          f'udp_detected={int(best is not None)} '
                          f'gmc={roi_result.camera_motion.get("reason", "unknown")}', flush=True)
                t_log = now

            if args.display:
                cv2.imshow('balloon detector', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    finally:
        cap.release()
        if yolo is not None:yolo.close()
        if sock is not None:sock.close()
        if args.display:cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,allow_abbrev=False)
    ap.add_argument('--execute',action='store_true',help='명시적으로 실제 카메라/UDP 실행; 기본은 설정검사')
    ap.add_argument('--camera', choices=['picamera2', 'v4l2'], default=CAMERA,
                    help='picamera2: Pi CSI 카메라(Camera Module 3), v4l2: USB 카메라(--device)')
    ap.add_argument('--device', default=DEVICE, help='v4l2 카메라 장치')
    ap.add_argument('--width',  type=int, default=WIDTH)
    ap.add_argument('--height', type=int, default=HEIGHT)
    ap.add_argument('--fps',    type=int, default=FPS)
    ap.add_argument('--host',   default=HOST)
    ap.add_argument('--port',   type=int, default=PORT)

    # 빨강 풍선 기본값 (0-10 + 170-180)
    ap.add_argument(
        '--hsv-ranges', type=int, nargs='+',
        default=HSV_RANGES,
        metavar='INT',
        help='HSV 범위, 6개씩 [lo_H lo_S lo_V hi_H hi_S hi_V ...]. 독스트링 색상표 참고.')

    ap.add_argument('--min-radius',      type=float, default=MIN_RADIUS,
                    help='최소 반지름 [px] — 잡음 제거')
    ap.add_argument('--max-radius',      type=float, default=MAX_RADIUS,
                    help='최대 반지름 [px] — 오검출 제거')
    ap.add_argument('--min-circularity', type=float, default=MIN_CIRCULARITY,
                    help='원형도 하한 [0-1]')
    ap.add_argument('--min-fill',        type=float, default=MIN_FILL,
                    help='채움비 하한 [0-1]')
    ap.add_argument('--detector', choices=['yolo', 'hsv'], default=DETECTOR,
                    help='yolo: Hailo-8 .hef 모델, hsv: 색 검출(--hsv-ranges 등)')
    ap.add_argument('--hef', default=HEF_PATH,
                    help='Hailo-8 YOLO 모델(.hef, NMS 포함) 경로')
    ap.add_argument('--conf', type=float, default=CONF, help='YOLO 신뢰도 하한 [0-1]')
    ap.add_argument('--iou', type=float, default=IOU, help='NMS IoU 기준 [0-1] (NMS 없는 HEF일 때)')
    ap.add_argument('--classes', type=int, nargs='+', default=CLASSES, metavar='ID',
                    help='YOLO에서 표적으로 볼 클래스 ID (기본: 전부)')
    ap.add_argument('--roi-tracking', action='store_true',
                    help='Hailo YOLO에 지상국 ROI/시간 추적 적용; 예측은 표시 전용')
    ap.add_argument('--display', action='store_true',
                    help='디버그 창 (헤드리스 환경에서는 끌 것)')

    args=ap.parse_args(argv)
    if args.roi_tracking and args.detector != 'yolo':
        ap.error('--roi-tracking requires --detector yolo')
    if (min(args.width,args.height,args.fps)<=0 or not 1<=args.port<=65535
            or not all(math.isfinite(v) for v in (args.min_radius,args.max_radius,args.min_circularity,args.min_fill))
            or not 0<args.min_radius<args.max_radius
            or not 0<args.min_circularity<=1 or not 0<args.min_fill<=1
            or not 0<args.conf<=1 or not 0<args.iou<=1):
        ap.error('invalid_detector_configuration')
    try:parse_hsv_ranges(args.hsv_ranges)
    except ValueError as error:ap.error(str(error))
    if not args.execute:
        if args.detector=='yolo' and not Path(args.hef).expanduser().is_file():
            print(f'경고: 모델 파일 없음 {args.hef} (--execute 시 실패)')
        print('오프라인 설정검사 통과. 카메라/UDP는 열지 않았습니다. 실제 검출은 --execute가 필요합니다.')
        return 0
    run(args)


if __name__ == '__main__':
    raise SystemExit(main())
