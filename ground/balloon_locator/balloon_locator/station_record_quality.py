"""관제 세션의 CSV와 사건 기록을 읽어 값이 아닌 건수만 집계한다."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from sys import float_info

MAX_LINE = 2 * 1024 * 1024
_REASONS = {
    'optical_xyz_missing': '광학 좌표 누락', 'optical_xyz_invalid': '광학 좌표 오류',
    'ned_missing': 'NED 누락', 'ned_invalid': 'NED 오류',
    'status_stale_or_waiting': '상태 만료·대기', 'measurement_stale': '측정 만료',
    'measurement_stale_or_invalid': '측정 만료·무효', 'calibration_missing': '교정 누락',
}


def _coordinate(row):
    flag = row.get('coordinate_valid')
    if flag == 'False':
        return '좌표 무효'
    if flag != 'True':
        return '좌표 미상'
    prefix = {'usb': 'optical_', 'ethernet': 'ned_', 'sensor-sim': 'ned_', 'static_flight': ''}.get(row.get('mode'))
    if prefix is None:
        return '좌표 미상'
    frozen = False
    frame = row.get('coordinate_frame')
    if row['mode'] == 'static_flight':
        frozen = row.get('coordinate_reason') == 'locked_snapshot'
        observed = 'False' if frozen else 'True'
        if frame != 'world' or row.get('position_observed') != observed:
            return '좌표 불일치'
    elif row.get('position_observed', 'True') != 'True':
        return '좌표 불일치'
    elif frame:  # 이전 파일에는 좌표계 열이 없을 수 있다.
        if prefix == 'ned_' and frame != 'NED':
            return '좌표 불일치'
        if prefix == 'optical_' and not frame.endswith(('_optical', '_optical_frame')):
            return '좌표 불일치'
    try:
        # 미리보기 영상의 시각은 좌표를 계산한 원본 시각과 다를 수 있다.
        if row.get('position_source_age_s'):
            age = float(row['position_source_age_s'])
            expected = float(row['sim_stamp']) - float(row['position_stamp'])
            if not math.isfinite(age) or not math.isclose(age, expected, abs_tol=1e-6, rel_tol=0.):
                return '좌표 불일치'
        if all(math.isfinite(float(row[f'{prefix}{axis}_m'])) for axis in 'xyz'):
            return '좌표 고정' if frozen else '좌표 유효'
    except (KeyError, ValueError, TypeError):
        pass
    return '좌표 불일치'


def _csv(stream, frames, counts, station_mode):
    rows = csv.DictReader(stream, strict=True)
    headers = rows.fieldnames or []
    expected = {'frame', 'repeat_at_stop'} if frames else {'mode', 'coordinate_valid'}
    if not expected.issubset(headers) or len(set(headers)) != len(headers):
        raise ValueError
    counts['색인 파일' if frames else '좌표 파일'] += 1
    for row in rows:
        if None in row or None in row.values():  # 열 개수 불일치
            counts['동반 오류'] += 1
            continue
        if frames:
            counts['영상 색인'] += 1
            if row['frame'] != str(counts['영상 색인']):
                counts['색인 순서 오류'] += 1
                counts['동반 오류'] += 1
            flag = row.get('repeat_at_stop')
            if flag in ('True', 'False'):
                counts['종료 반복' if flag == 'True' else '반복 제외'] += 1
            else:
                counts['반복 미상'] += 1
        else:
            counts['좌표 행'] += 1
            if station_mode and row['mode'] != station_mode:
                counts['모드 불일치'] += 1
                counts['좌표 미상'] += 1
                counts['동반 오류'] += 1
                continue
            key = _coordinate(row)
            counts[key] += 1
            if key == '좌표 불일치':
                counts['동반 오류'] += 1
            elif key == '좌표 무효':
                counts[_REASONS.get(row.get('coordinate_reason'), '기타')] += 1


def reject_constant(value):
    raise ValueError


def jsonl_rows(stream, limit):
    """한 행당 (값, 오류 종류)를 한 번 내보낸다. JSON null과 손상된 행을 구분한다."""
    decoder = json.JSONDecoder(parse_constant=reject_constant)
    while line := stream.readline(limit + 1):
        if len(line) > limit:
            # 나머지를 읽다가 압축 오류가 나더라도 확인한 초과 행은 집계한다.
            yield None, '길이 초과'
            while line and not line.endswith(b'\n'):
                line = stream.readline(limit + 1)
            continue
        try:
            row = decoder.decode(line.decode('utf-8'))
        except (ValueError, RecursionError):
            yield None, 'JSON 오류'
        else:
            yield row, None


def _events(stream, counts):
    counts['이벤트 파일'] += 1
    for row, _ in jsonl_rows(stream, MAX_LINE):
        if isinstance(row, dict) and isinstance(row.get('action'), str) and row['action']:
            counts['이벤트'] += 1
            if row['action'] == 'recording' and row.get('phase') in ('start', 'stop'):
                counts['기록 종료 미확인'] = int(row['phase'] == 'start')
            elif (row['action'] == 'clock_reset' and row.get('phase') == 'observed'
                  and row.get('method') == 'ros_clock'):
                before, after = row.get('previous_stamp'), row.get('current_stamp')
                if 'previous_stamp' not in row and 'current_stamp' not in row:
                    counts['시계 초기화 시각 미기록'] += 1
                elif not (type(before) in (int, float) and type(after) in (int, float)
                          and 0 <= after < before <= float_info.max):
                    counts['시계 초기화 시각 오류'] += 1
                    counts['동반 오류'] += 1
                    continue
                counts['시계 초기화 이벤트'] += 1
        else:
            counts['동반 오류'] += 1


def scan_companions(directory: Path, manifest=None) -> Counter:
    """동반 파일이 없는 단독 로그와 영상 미사용 세션을 허용한다."""
    counts = Counter()
    context = (manifest or {}).get('context')
    video = context.get('gimbal_video') if isinstance(context, dict) else None
    station_mode = context.get('station_mode') if isinstance(context, dict) else None
    for name in ('selected_target.csv', 'events.jsonl', 'gimbal_frames.csv'):
        path = directory / name
        frames = name == 'gimbal_frames.csv'
        try:
            if name == 'events.jsonl':
                with path.open('rb') as stream:
                    _events(stream, counts)
            else:
                with path.open(encoding='utf-8-sig', newline='') as stream:
                    _csv(stream, frames, counts, station_mode)
        except FileNotFoundError:
            if manifest is not None and (not frames or video is not None):
                counts['동반 누락'] += 1
        except (ValueError, csv.Error, OSError):
            counts['동반 오류'] += 1

    if isinstance(video, dict):
        if video.get('error'):
            counts['동반 오류'] += 1
        # The frame index keeps growing before the final manifest is written.
        if counts['기록 종료 미확인']:
            return counts
        if video.get('file'):
            media = directory/'gimbal_video.mkv'
            if not media.is_file():
                counts['동반 누락'] += 1
            elif not media.stat().st_size and (counts['영상 색인'] or video.get('frames')):
                counts['영상 불일치'] += 1
                counts['동반 오류'] += 1
        counts['영상 보고'] += 1
        for key, label in (('frames', '보고 프레임'), ('queue_dropped', '큐 누락'),
                           ('rate_limited', '기록 속도 제한')):
            value = video.get(key)
            if type(value) is int and value >= 0:
                counts[label] += value
                counts[label+' 보고'] += 1
                if key == 'frames' and counts['색인 파일'] and value != counts['영상 색인']:
                    counts['영상 불일치'] += 1
                    counts['동반 오류'] += 1
            elif value is not None:
                counts['동반 오류'] += 1
    elif video is not None:
        counts['동반 오류'] += 1
    return counts


def quality_lines(counts: Counter) -> list[str]:
    lines = []
    if counts['좌표 파일']:
        lines.append(' · '.join(f'{k} {counts[k]}' for k in
                               ('좌표 행', '좌표 유효', '좌표 무효', '좌표 미상', '좌표 불일치', '좌표 고정')))
    if counts['모드 불일치']:
        lines.append(f"좌표 미상 중 세션·CSV 모드 불일치 {counts['모드 불일치']}행")
    if counts['좌표 무효']:
        lines.append('무효 사유  ' + ' · '.join(
            f'{k} {counts[k]}' for k in (*_REASONS.values(), '기타') if counts[k]))
    if counts['색인 파일']:
        lines.append(' · '.join(f'{k} {counts[k]}' for k in
                               ('영상 색인', '반복 제외', '종료 반복', '반복 미상')))
    if counts['영상 보고']:
        totals = []
        for label in ('보고 프레임', '기록 속도 제한', '큐 누락'):
            known = counts[label+' 보고']
            value = str(counts[label]) if known else '미상'
            if known and known < counts['영상 보고']:
                value += f" ({known}/{counts['영상 보고']}개 보고)"
            totals.append(f'{label} {value}')
        lines.append(' · '.join(totals))
    if counts['이벤트 파일']:
        lines.append(f"이벤트 {counts['이벤트']}건")
    if counts['시계 초기화 시각 미기록']:
        lines.append(f"시계 초기화 시각 미기록 {counts['시계 초기화 시각 미기록']}건 · 횟수만 대조 가능")
    if counts['시계 초기화 시각 오류']:
        lines.append(f"시계 초기화 시각 오류 {counts['시계 초기화 시각 오류']}건 · 해당 파일은 구간 집계 제외")
    if counts['기록 종료 미확인']:
        lines.append(f"기록 종료 미확인 {counts['기록 종료 미확인']}개 · 최종 영상 통계에서 제외")
    if counts['동반 오류'] or counts['동반 누락']:
        lines.append(f"동반 누락 {counts['동반 누락']} · 동반 오류 {counts['동반 오류']}" +
                     (f" · 영상 불일치 {counts['영상 불일치']}" if counts['영상 불일치'] else '') +
                     (f" · 색인 순서 오류 {counts['색인 순서 오류']}" if counts['색인 순서 오류'] else ''))
    return lines
