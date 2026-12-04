"""Hailo-8 (.hef) YOLO 검출기. HailoRT NMS가 HEF에 포함된 모델(Hailo Model Zoo/DFC 기본 YOLO 컴파일) 전용.

NMS 출력 형식 (FLOAT32, by-class): results[name][배치][클래스] = (N, 5) 배열 [y_min, x_min, y_max, x_max, score],
좌표는 모델 입력(레터박스 포함) 기준 0~1 정규화.
"""
from contextlib import ExitStack
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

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
