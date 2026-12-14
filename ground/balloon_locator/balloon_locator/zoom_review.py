"""저장된 사진·영상의 확대 화면만 검사한다. 장치와 ROS에는 연결하지 않는다."""
import argparse
import csv
from contextlib import closing
from pathlib import Path

import cv2

from .balloon_detector import RED_HSV_RANGES, parse_hsv_ranges
from .detector_backend import DetectionPipeline


ZOOMS = {ord('1'): 1., ord('3'): 3., ord('5'): 5.5}
RED = parse_hsv_ranges(RED_HSV_RANGES)
# 정지 화면의 윤곽 검사 기본값만 비교한다. 시간 추적과 거리 환산은 사용하지 않는다.
PROFILES = {'sim': dict(min_diameter_px=6., scale=1.), 'usb': dict(min_diameter_px=24., scale=.5)}
DEFAULT_PROFILE = 'usb'
STILLS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
WINDOW = 'Balloon | 1x  3x  5.5x'


def add_review_profile(parser):
    parser.add_argument('--profile', choices=tuple(PROFILES), default=DEFAULT_PROFILE,
                        help='단일 프레임 윤곽 기준. 기본 %(default)s, 이전 영상 비교 sim')


def review_detector(model, device):
    return DetectionPipeline('yolo_opencv', yolo_model_path=model, yolo_device=device,
        yolo_class_id=0, color_candidate_rois=True, visual_color_min_fraction=.1,
        batch_rois=device != 'cpu')


def _recording_index(path):
    """녹화기는 마지막에만 종료 시각을 위한 반복 프레임을 한 번 쓸 수 있다."""
    path = path.resolve()
    index = path.with_name('gimbal_frames.csv')
    if path.name != 'gimbal_video.mkv' or not index.exists():
        return None, False
    count, repeat = 0, False
    with index.open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream, strict=True)
        fields = rows.fieldnames or []
        if not {'frame', 'repeat_at_stop'}.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError('영상 색인 열이 올바르지 않습니다.')
        for count, row in enumerate(rows, 1):
            if (None in row or None in row.values() or row['frame'] != str(count)
                    or repeat or row['repeat_at_stop'] not in ('True', 'False')):
                raise ValueError(f'영상 색인 {count}번 프레임의 순서 또는 반복 표식 오류')
            repeat = row['repeat_at_stop'] == 'True'
    if not count or (count == 1 and repeat):
        raise ValueError('영상 색인에 원본 프레임이 없습니다.')
    return count, repeat


def frames(path):
    path = path.resolve()
    suffix = path.suffix.lower()
    if not path.is_file() or suffix not in STILLS | {'.mkv', '.mp4', '.avi', '.mov'} or not path.stat().st_size:
        raise ValueError('저장된 사진 또는 영상 파일을 지정하세요.')
    if suffix in STILLS:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('사진을 읽을 수 없습니다.')
        yield image
        return
    video = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        ok, image = video.read()
        if not ok:
            raise ValueError('첫 영상 프레임을 읽을 수 없습니다.')
        while ok:
            yield image
            ok, image = video.read()
    finally:
        video.release()


def inspect_frame(frame, zoom, detector, *, profile=DEFAULT_PROFILE, display=True):
    # Crop before either colour inspection or inference. No fallback sees the outer pixels.
    height, width = frame.shape[:2]
    w, h = round(width/zoom), round(height/zoom)
    if min(w, h) < 2:
        raise ValueError('확대할 수 없는 크기의 영상입니다.')
    x, y = (width-w)//2, (height-h)//2
    # The detector reads pixels and overlays are drawn on a resized panel.
    # Keep cropped and padded inputs contiguous without copying a full 1× frame.
    view = (frame if (w, h) == (width, height) and frame.flags.c_contiguous
            else frame[y:y+h, x:x+w].copy())
    contours = detector.detect(view, RED, **PROFILES[profile])
    boxes = detector.last_aiming_proposals
    if not display:
        return None, bool(boxes), bool(contours)
    scale = min(1280/width, 720/height, 1.)
    panel = cv2.resize(view, (max(1, round(width*scale)), max(1, round(height*scale))))
    sx, sy = panel.shape[1]/w, panel.shape[0]/h
    for items, color in ((boxes, (20, 200, 255)), (contours, (60, 230, 110))):
        for item in items:
            left, top, bw, bh = item.bbox
            cv2.rectangle(panel, (round(left*sx), round(top*sy)),
                          (round((left+bw)*sx), round((top+bh)*sy)), color, 2)
    cv2.putText(panel, f'{profile}  {zoom:g}x   {w} x {h}   YOLO {len(boxes)}   contour {len(contours)}',
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
    return panel, bool(boxes), bool(contours)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='balloon-station view', description=__doc__)
    parser.add_argument('file', type=Path, help='사진 또는 영상 파일')
    parser.add_argument('--zoom', type=float, choices=tuple(ZOOMS.values()), default=1.,
                        help='파일 기준 디지털 배율. 이미 확대된 원본은 1을 선택하세요.')
    add_review_profile(parser)
    parser.add_argument('--check', action='store_true', help='창 없이 후보와 윤곽 통과 프레임 수 집계')
    parser.add_argument('--model', type=str, required=True, help=argparse.SUPPRESS)
    parser.add_argument('--device', type=str, default='cpu', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    zoom, paused = args.zoom, args.file.suffix.lower() in STILLS
    decoded = total = found = matched = 0
    opened = False
    try:
        expected, repeat = _recording_index(args.file) if args.check else (None, False)
        with closing(frames(args.file)) as source:
            for decoded, frame in enumerate(source, 1):
                if repeat and decoded == expected:
                    continue
                if total == 0:
                    detector = review_detector(args.model, args.device)
                    if not args.check:
                        print('1 · 3 · 5 키로 1배 · 3배 · 5.5배 전환, 스페이스로 일시정지, Q로 종료')
                panel, positive, contour = inspect_frame(frame, zoom, detector, profile=args.profile,
                                                         display=not args.check)
                total += 1
                found += int(positive)
                matched += int(contour)
                if args.check:
                    continue
                while True:
                    cv2.imshow(WINDOW, panel)
                    opened = True
                    key = cv2.waitKey(50 if paused else 1) & 255
                    if key in (27, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        return 0
                    if key in ZOOMS and ZOOMS[key] != zoom:
                        zoom = ZOOMS[key]
                        panel, _, _ = inspect_frame(frame, zoom, detector, profile=args.profile)
                        continue
                    if key == 32:
                        paused = not paused
                    if not paused:
                        break
        if args.check:
            if expected is not None and decoded != expected:
                parser.error(f'영상 불완전 · 색인 {expected}프레임 · 읽은 영상 {decoded}프레임')
            basis = f'색인 일치 · 종료 반복 {int(repeat)}프레임 제외' if expected is not None else '읽은 프레임 기준'
            print(f'{args.profile} · 화면 {zoom:g}배 · YOLO 후보 {found}/{total}프레임 · '
                  f'윤곽 통과 {matched}/{total}프레임 · {basis} · 정답 대조 없음')
        return 0
    except (OSError, ValueError, RuntimeError, csv.Error, cv2.error) as exc:
        parser.error(str(exc))
    finally:
        if opened:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    raise SystemExit(main())
