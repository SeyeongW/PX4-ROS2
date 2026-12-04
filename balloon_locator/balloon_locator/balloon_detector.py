import math
from contextlib import ExitStack
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

HsvRange = Tuple[Tuple[int, int, int], Tuple[int, int, int]]


@dataclass
class Detection:
    cx: float
    cy: float
    diameter_px: float
    circularity: float
    score: float


def parse_hsv_ranges(flat: Sequence[int]) -> List[HsvRange]:
    """[h0,s0,v0,h1,s1,v1, ...] -> [((h0,s0,v0),(h1,s1,v1)), ...]. 빨강은 색상이 0/180에서 갈라지므로 범위 2개."""
    if len(flat) % 6 != 0 or not flat:
        raise ValueError('hsv_ranges 길이는 6의 배수(범위당 lo3+hi3)여야 함')
    v = [int(x) for x in flat]
    return [((v[i], v[i + 1], v[i + 2]), (v[i + 3], v[i + 4], v[i + 5])) for i in range(0, len(v), 6)]


def detect_balloons(bgr: np.ndarray, ranges: Sequence[HsvRange], *, min_diameter_px=6.0,
                    max_diameter_px=1000.0, min_circularity=0.6, min_fill=0.55,
                    scale=1.0, morph_px=3) -> List[Detection]:
    """색 마스크 -> 윤곽 -> 원형도/채움비 필터. 좌표와 지름은 원본 해상도 기준으로 돌려준다."""
    img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else bgr
    hsv = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    if morph_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_px, morph_px))
        mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[Detection] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 1.0:
            continue
        diameter = math.sqrt(4.0 * area / math.pi) / scale
        if not (min_diameter_px <= diameter <= max_diameter_px):
            continue
        perim = cv2.arcLength(c, True)
        circ = 4.0 * math.pi * area / (perim * perim) if perim > 0 else 0.0
        (_, _), radius = cv2.minEnclosingCircle(c)
        fill = area / (math.pi * radius * radius) if radius > 0 else 0.0
        if circ < min_circularity or fill < min_fill:
            continue
        m = cv2.moments(c)
        if m['m00'] <= 0:
            continue
        out.append(Detection(m['m10'] / m['m00'] / scale, m['m01'] / m['m00'] / scale,
                             diameter, circ, circ * fill))
    out.sort(key=lambda d: d.score * d.diameter_px, reverse=True)
    return out


# ── Hailo-8 YOLO (.hef) ─────────────────────────────────────────────────
# HailoRT NMS가 HEF에 포함된 모델(Hailo Model Zoo/DFC 기본 YOLO 컴파일) 전용.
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


class HailoYolo:
    def __init__(self, hef_path: str, conf: float = 0.3, classes: Optional[Sequence[int]] = None):
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface,
                                    InferVStreams, InputVStreamParams, OutputVStreamParams, VDevice)
        self.conf, self.classes = conf, (set(classes) if classes else None)
        self._stack = ExitStack()
        hef = HEF(hef_path)
        self._dev = self._stack.enter_context(VDevice())
        ng = self._dev.configure(hef, ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe))[0]
        in_info = hef.get_input_vstream_infos()[0]
        out_infos = hef.get_output_vstream_infos()
        if len(out_infos) != 1:
            raise RuntimeError(f'HEF 출력이 {len(out_infos)}개: NMS가 포함된 HEF가 필요함 '
                               f'({[o.name for o in out_infos]})')
        self.in_name, self.out_name = in_info.name, out_infos[0].name
        self.in_h, self.in_w = int(in_info.shape[0]), int(in_info.shape[1])
        self._pipe = self._stack.enter_context(InferVStreams(
            ng,
            InputVStreamParams.make(ng, format_type=FormatType.UINT8),
            OutputVStreamParams.make(ng, format_type=FormatType.FLOAT32)))
        self._stack.enter_context(ng.activate(ng.create_params()))
        print(f'[hailo] {hef_path} 입력 {self.in_w}x{self.in_h}, 출력 {self.out_name}', flush=True)

    def detect(self, bgr: np.ndarray) -> List[Box]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)          # YOLO 학습 입력은 RGB
        img, s, px, py = letterbox(rgb, self.in_w, self.in_h)
        res = self._pipe.infer({self.in_name: img[np.newaxis]})
        return decode_nms(res[self.out_name][0], self.in_w, self.in_h, s, px, py, self.conf, self.classes)

    def close(self):
        self._stack.close()
