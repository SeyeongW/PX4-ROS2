"""장치에 연결하지 않고 관제 기록의 출처·좌표·영상·수신 품질을 집계한다."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from sys import float_info
import zlib

from .station_live_status import RF_REPLY_MAX_AGE_SEC, reported_airframe, rf_reply_current
from .station_record_quality import MAX_LINE, jsonl_rows, quality_lines, reject_constant, scan_companions
from .stl_runtime import SIM_AIRFRAMES, sim_airframe

SOURCES = {'local/fc_status': '일반', 'local/execution_status': '중첩'}
GPS_KEYS = ('GPS=null', 'GPS 누락', 'GPS 유효', 'GPS 무효', '유효성 미상')
RF_KEYS = ('최근 응답', '응답 만료', '판정 불가', '만료 전환', '복구 전환')
ERRORS = ('JSON 오류', '구조 오류', '길이 초과')
LOG_NAMES = ('telemetry.jsonl', 'telemetry.jsonl.gz')
RETURN_REPORTS = ('귀환 실패', '요청 거부', '착륙 위치 미확인 보고')


def _marker(data):
    mission = data.get('mission') if isinstance(data, dict) else None
    if not isinstance(mission, dict) or mission.get('calibration_revision') != 'cal-test':
        return False
    path = mission.get('path')
    samples = path.get('samples') if isinstance(path, dict) else None
    return (mission.get('field_profile_revision') == 'field_test_01'
            and isinstance(samples, list) and len(samples) == 41)


def _category(data, nested):
    if data is None:
        return 'data=null'
    if not isinstance(data, dict):
        return '구조 오류'
    if nested:
        if 'fc_status' not in data:
            return 'FC 누락'
        data = data['fc_status']
        if data is None:
            return 'FC=null'
        if not isinstance(data, dict):
            return '구조 오류'
    if 'gps' not in data:
        return 'GPS 누락'
    gps = data['gps']
    if gps is None:
        return 'GPS=null'
    if not isinstance(gps, dict):
        return '구조 오류'
    valid = gps.get('valid')
    if type(valid) is not bool:
        return '유효성 미상'
    return 'GPS 유효' if valid else 'GPS 무효'


def _reply(packet):
    """저장 시점에 확인한 응답만 분류한다. 누적 바이트와 세션 이력은 제외한다."""
    age = packet.get('radio_session_age_sec')
    if packet.get('transport') == 'telemetry' and type(age) in (int, float) and 0 <= age < math.inf:
        if age > RF_REPLY_MAX_AGE_SEC:
            return '응답 만료'
        if rf_reply_current(packet, 0.):
            return '최근 응답'
    return '판정 불가'


def _valid_xyz(value):
    return (isinstance(value, list) and len(value) == 3
            and all(type(v) in (float, int) and abs(v) <= float_info.max for v in value))


def _remember_type(counts, source, label):
    # Retain one label per file. Repacked heartbeats cannot multiply the session count.
    if label and label != '미확인':
        counts[source, label] = 1


def _label(counts, source):
    labels = [k[1] for k in counts if isinstance(k, tuple) and k[0] == source]
    return labels[0] if len(labels) == 1 else ('혼재' if labels else '미확인')


def _simulation_report(counts, data):
    _remember_type(counts, '모의 표본', SIM_AIRFRAMES.get(sim_airframe(data)))
    if data.get('phase') == 'aborted':
        counts['중단 보고'] = 1
    # 도달과 시동 해제만으로 착륙 위치를 추정하지 않는다.
    landed = data.get('return_landed_at_home')
    if type(landed) is bool:
        counts['착륙 위치 표본', '출발점' if landed else '그 외'] = 1
    if data.get('phase') in ('autopilot_landing', 'aborted'):
        stage, reason = data.get('return_stage'), data.get('reason')
        # 요청 거부 코드는 귀환 단계가 시작되기 전에 사유 끝에 붙는다.
        rejected = isinstance(reason, str) and reason.endswith('; return_rejected_emergency_local_landing')
        if rejected:
            counts['요청 거부'] = 1
        if rejected or stage == 'failed_emergency_landing' or (stage == 'landed_away_from_takeoff' and landed is False):
            counts['귀환 실패'] = 1
        if stage == 'landing_position_unknown' and landed is None:
            counts['착륙 위치 미확인 보고'] = 1


def _seconds(value):
    # JSON integers can be smaller than infinity but overflow when subtracting a float.
    return type(value) in (int, float) and 0 <= value <= float_info.max


def scan(stream, declared=None, *, counts=None):
    """파일 끝의 모의 표식도 앞선 행에 적용한다. 원본 행은 보관하지 않는다."""
    if counts is None:
        counts = Counter()
    previous = {}
    last_ns = None
    last_clock = last_published = None
    segment = Counter()
    rows = jsonl_rows(stream, MAX_LINE)
    while True:
        try:
            row, error = next(rows)
        except StopIteration:
            break
        except (EOFError, gzip.BadGzipFile, zlib.error):
            # A damaged footer still allows a summary of the rows already read.
            if not counts['행']:
                raise
            counts['압축 검증 실패'] = 1
            break
        counts['행'] += 1
        if error:
            counts[error] += 1
            previous.clear()
            continue
        if (not isinstance(row, dict) or not isinstance(row.get('topic'), str)
                or not row['topic'] or 'data' not in row):
            counts['구조 오류'] += 1
            previous.clear()
            continue
        topic, data = row['topic'], row['data']
        clock = row.get('sim_stamp')
        # 기록기 ROS 시계는 모든 토픽에 공통이다. 지연된 발행 시각만으로 구간을 나누지 않는다.
        if _seconds(clock):
            if counts['모의 비행 상태'] and last_clock is not None and clock < last_clock:
                counts['시뮬 시각 역행'] += 1
                counts['역행 파일'] = 1
                segment.clear()
                last_published = None
            last_clock = clock
        stamp = row.get('monotonic_ns')
        if type(stamp) is int and stamp >= 0:
            if last_ns is not None and stamp < last_ns:
                counts['기록 시각 역전'] += 1
                previous.clear()
            last_ns = stamp
        else:
            counts['기록 시각 미상'] += 1
        if declared is not None and topic not in declared:
            counts['미선언 행'] += 1
        if topic == '/balloon/usb_status' and isinstance(data, dict):
            if _marker(data):
                counts['모의 표식'] = 1
            elif isinstance(data.get('mission'), dict) and data['mission'].get('calibration_revision'):
                counts['다른 표식'] = 1
            # A snapshot copies the last received status. It is not a new sensor sample.
            if row.get('snapshot_at_launch') is True:
                counts['별도 스냅샷'] += 1
            else:
                counts['USB 상태'] += 1
                if data.get('coordinate_valid') is True:
                    counts['USB 유효 표시'] += 1
                    if not _valid_xyz(data.get('optical_xyz_m')):
                        counts['광학 좌표 결손'] += 1
        elif topic == '/balloon/status' and isinstance(data, dict):
            counts['NED 상태'] += 1
            if data.get('valid') is True and _valid_xyz(data.get('ned')):
                counts['NED 유효 표시'] += 1
        elif topic == '/jol/static_flight/status' and isinstance(data, dict) and data.get('simulation_only') is True:
            counts['모의 모드'] = 1
            counts['모의 비행 상태'] = 1
            _simulation_report(counts, data)
            published = data.get('stamp')
            if not (_seconds(clock) and _seconds(published)):
                counts['모의 시각 미상'] += 1
            elif round(published - clock, 9) > .05:  # ROS 시계의 ns 단위에서 50 ms 초과만 제외
                counts['발행 시각 선행'] += 1
            elif last_published is not None and published < last_published:
                counts['발행 시각 역행'] += 1
            else:
                if published == last_published:
                    counts['발행 시각 반복'] += 1
                last_published = published
                if counts['시뮬 시각 역행']:
                    _simulation_report(segment, data)
        if topic in SOURCES:
            source = SOURCES[topic]
            nested = topic == 'local/execution_status'
            packet = data.get('fc_status') if nested and isinstance(data, dict) else data
            if isinstance(packet, dict) and packet.get('connected') is True:
                age = packet.get('heartbeat_age_sec')
                label = reported_airframe(packet.get('mavtype'))
                if type(age) in (int, float) and 0 <= age <= 2. and label != '미확인':
                    counts[source, '기종 기록'] += 1
                    _remember_type(counts, 'FC 표본', label)
            key = _category(data, nested)
            counts[source, key] += 1
            if key == '구조 오류':
                counts[key] += 1
            if key not in GPS_KEYS:
                previous.pop(source, None)
                continue
            current = _reply(packet)
            counts[source, current] += 1
            prior, last_id = previous.get(source, (None, None))
            # One radio observation may be displayed in many consecutive status rows.
            obs = packet.get('radio_observation_id')
            if type(obs) not in (int, float) or not 0 <= obs < math.inf:
                obs = None
                counts[source, 'ID 미상'] += 1
            elif obs == last_id:
                counts[source, '연속 반복'] += 1
            if prior == '최근 응답' and current == '응답 만료':
                counts[source, '만료 전환'] += 1
            elif prior == '응답 만료' and current == '최근 응답':
                counts[source, '복구 전환'] += 1
            previous[source] = current, obs
    if counts['모의 비행 상태'] and counts['이벤트 파일']:
        counts['시계 대조 파일'] = 1
        counts['대조한 초기화 이벤트'] = counts['시계 초기화 이벤트']
        counts['대조한 시각 역행'] = counts['시뮬 시각 역행']
        if counts['시계 초기화 이벤트'] != counts['시뮬 시각 역행']:
            counts['시각 역행 횟수 불일치'] = 1
        if counts['시각 역행 횟수 불일치'] or counts['시계 초기화 시각 오류']:
            return counts
    if counts['역행 파일']:
        counts['구간 집계 파일'] = 1
        counts['마지막 구간 기종', _label(segment, '모의 표본')] = 1
        counts['마지막 구간 착륙', _label(segment, '착륙 위치 표본')] = 1
        counts['마지막 구간 중단 보고'] = segment['중단 보고']
        for key in RETURN_REPORTS:
            counts['마지막 구간 '+key] = segment[key]
    return counts


def _read_session(path, *, auto=False):
    session = path.name in LOG_NAMES
    manifest = declared = None
    counts = Counter()
    if session:
        try:
            with path.with_name('manifest.json').open('rb') as stream:
                blob = stream.read(MAX_LINE + 1)
            meta = json.loads(blob, parse_constant=reject_constant)
            if len(blob) > MAX_LINE or not isinstance(meta, dict) or not isinstance(meta.get('context', {}), dict):
                raise ValueError
            topics = meta.get('telemetry_topics')
            if isinstance(topics, dict):
                declared = {v for v in topics.values() if isinstance(v, str)}
            manifest = meta
        except FileNotFoundError:
            counts['목록 없음'] = 1
        except (OSError, ValueError, RecursionError):
            counts['동반 오류'] = 1
    if auto and manifest is not None:
        # The recorder owns this name. Never follow arbitrary paths from a manifest.
        if 'telemetry_file' in manifest:
            name = manifest['telemetry_file']
            if name not in LOG_NAMES or not path.with_name(name).is_file():
                raise OSError('기록 목록에 지정된 텔레메트리 파일을 확인할 수 없습니다.')
            path = path.with_name(name)
        elif not path.stat().st_size and path.with_name(LOG_NAMES[1]).is_file():
            path = path.with_name(LOG_NAMES[1])
    if session:
        counts.update(scan_companions(path.parent, manifest))
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as stream:
        scan(stream, declared, counts=counts)
    if not counts['행']:
        counts['빈 기록'] = 1
    if manifest is not None:
        context = manifest.get('context', {})
        mode = context.get('station_mode')
        if mode == 'sensor-sim' or context.get('run_kind') == 'simulation':
            counts['모의 모드'] = 1
        if counts['모의 모드'] and mode in ('usb', 'ethernet'):
            counts['출처 충돌'] = 1
        if context.get('expected_airframe') == 'quadtailsitter':
            counts['기준 기종', '4로터 테일시터'] = 1
        profile = context.get('sim_airframe')
        if counts['모의 모드'] and isinstance(profile, str):
            _remember_type(counts, '모의 표본', '혼재' if profile == 'mixed' else SIM_AIRFRAMES.get(profile))
        counts['목록'] = 1
        counts['기록 ID'] = int(bool(manifest.get('recording_id')))
        counts['실험 ID'] = int(bool(manifest.get('trial_id')))
        for key, label in (('code_commit', '코드 버전'), ('model_sha256', '모델 해시'),
                           ('calibration_sha256', '교정 해시')):
            value = context.get(key)
            lengths = (40, 64) if key == 'code_commit' else (64,)
            if isinstance(value, str) and len(value) in lengths and all(c in '0123456789abcdef' for c in value):
                counts[label] = 1
        counts['교정 출처'] = int(bool(context.get('reported_calibration_source') or counts['교정 해시']))
    for source, title in (('FC 표본', 'FC 보고 기종'), ('모의 표본', '모의 기종'),
                          ('착륙 위치 표본', '착륙 위치 보고')):
        if source == '모의 표본' and not counts['모의 모드']:
            continue
        if source == '착륙 위치 표본' and not counts['모의 비행 상태']:
            continue
        counts[title, _label(counts, source)] = 1
    return counts


def _label_lines(counts, titles):
    for title in titles:
        items = sorted((k[1], v) for k, v in counts.items() if isinstance(k, tuple) and k[0] == title)
        if items:
            yield title + '  ' + ' · '.join(f'{label} {n}개' for label, n in items)


def _return_report(counts, prefix=''):
    failed, rejected, unknown = (counts[prefix+key] for key in RETURN_REPORTS)
    return f'{prefix}귀환 실패 {failed}개 · 그중 요청 거부 {rejected}개 · 착륙 위치 미확인 보고 {unknown}개'


def _quality(counts):
    yield from _label_lines(counts, ('기준 기종', '모의 기종', 'FC 보고 기종'))
    if any(counts[source, '기종 기록'] for source in SOURCES.values()):
        yield ' · '.join(f"{source} 기종 기록 {counts[source, '기종 기록']}행" for source in SOURCES.values())
    if counts['모의 비행 상태']:
        yield f"파일 전체 · 모의 비행 상태 {counts['모의 비행 상태']}개 · 중단 보고 {counts['중단 보고']}개"
        yield _return_report(counts)
        yield '착륙 위치 보고  ' + ' · '.join(
            f"{key} {counts['착륙 위치 보고', key]}개" for key in ('출발점', '그 외', '혼재', '미확인'))
        yield ' · '.join(f'{k} {counts[k]}행' for k in
                         ('발행 시각 반복', '발행 시각 역행', '발행 시각 선행', '모의 시각 미상'))
    if counts['역행 파일'] or counts['시각 역행 횟수 불일치']:
        yield f"시뮬 시각 역행 {counts['시뮬 시각 역행']}회 · 해당 파일 {counts['역행 파일']}개"
        if counts['시계 대조 파일']:
            if counts['시계 대조 파일'] < counts['모의 비행 상태']:
                yield f"시계 대조 가능 파일 {counts['시계 대조 파일']}개 · 해당 파일 역행 {counts['대조한 시각 역행']}회"
            yield (f"시계 초기화 이벤트 {counts['대조한 초기화 이벤트']}건 · "
                   f"시각 역행 횟수 불일치 {counts['시각 역행 횟수 불일치']}개 · 불일치 파일은 구간 집계 제외")
    if counts['구간 집계 파일']:
        yield from _label_lines(counts, ('마지막 구간 기종', '마지막 구간 착륙'))
        yield f"마지막 구간 중단 보고 {counts['마지막 구간 중단 보고']}개 · 구간 집계 파일 {counts['구간 집계 파일']}개"
        yield _return_report(counts, '마지막 구간 ')
    if counts['기록 시각 역전'] or counts['기록 시각 미상']:
        yield f"기록 시각 역전 {counts['기록 시각 역전']}행 · 기록 시각 미상 {counts['기록 시각 미상']}행"
    if counts['압축 검증 실패']:
        yield f"압축 검증 실패 {counts['압축 검증 실패']}개 · 기록 중이거나 손상됨 · 읽힌 행만 포함"
    if counts['목록'] or counts['목록 없음']:
        yield ' · '.join(f'{"검출 모델 해시" if k == "모델 해시" else k} {counts[k]}' for k in
                         ('목록', '목록 없음', '기록 ID', '실험 ID', '코드 버전', '모델 해시', '교정 출처', '미선언 행'))
    if counts['USB 상태'] or counts['별도 스냅샷']:
        yield (f"USB 상태 {counts['USB 상태']}행 · 유효 표시 {counts['USB 유효 표시']}행 중 "
               f"광학 좌표 결손 {counts['광학 좌표 결손']}행 · 별도 스냅샷 {counts['별도 스냅샷']}행")
    if counts['NED 상태']:
        yield f"NED 상태 {counts['NED 상태']}행 · 좌표가 있는 유효 표시 {counts['NED 유효 표시']}행"
    yield from quality_lines(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', metavar='telemetry.jsonl', nargs='*', type=Path,
                        help='생략하면 ~/Videos/balloon-station 아래 각 세션을 읽습니다.')
    files = parser.parse_args(argv).files
    auto = not files
    if auto:
        root = Path.home()/'Videos'/'balloon-station'
        # Select one candidate per session even when the declared log is unreadable.
        sessions = {}
        for name in LOG_NAMES:
            for path in root.glob('*/'+name):
                sessions.setdefault(path.parent, path)
        # Do not silently skip a session whose entire telemetry file is missing.
        for path in root.glob('*/manifest.json'):
            sessions.setdefault(path.parent, path.with_name(LOG_NAMES[0]))
        files = sorted(sessions.values())
        if not files:
            print('기본 폴더 ~/Videos/balloon-station 에 저장된 기록이 없습니다.')
            return 1
    groups = {'모의 표식 일치': Counter(), '모의 모드': Counter(), '표식 혼재': Counter(), '출처 미확정': Counter()}
    failed = 0
    seen = set()
    for path in files:
        try:
            if not path.is_file():
                failed += 1
                continue
            # When a plain file and its archive coexist, count companions only once.
            identity = path.parent.resolve() if path.name in LOG_NAMES else path.resolve()
            if identity in seen:
                continue
            counts = _read_session(path, auto=auto)
            seen.add(identity)
        except (OSError, EOFError, zlib.error, RuntimeError):
            failed += 1
            continue
        name = '모의 모드' if counts['모의 모드'] else '출처 미확정'
        if (counts['모드 불일치'] or counts['출처 충돌']
                or counts['모의 표식'] and (counts['다른 표식'] or counts['모의 모드'])):
            name = '표식 혼재'
        elif counts['모의 표식']:
            name = '모의 표식 일치'
        group = groups[name]
        group.update(counts)
        group['파일'] += 1
    total = sum(groups.values(), Counter())
    print(f"읽은 파일 {total['파일']}개 · 읽기 실패 {failed}개 · 전체 {total['행']}행")
    if total['빈 기록']:
        print(f"빈 기록 {total['빈 기록']}개 · 수신 여부 판정 불가")
    if total['파일'] and total['파일'] == groups['모의 표식 일치']['파일']:
        print('모든 파일에 모의 시험 표식이 있습니다. 실제 장비 수신 여부는 미확인입니다.')
    for name, counts in groups.items():
        if not counts['파일']:
            continue
        print(f"{name} {counts['파일']}개 · {counts['행']}행 · " +
              ' · '.join(f'{key} {counts[key]}' for key in ERRORS))
        for source in SOURCES.values():
            nested = ('FC 누락', 'FC=null') if source == '중첩' else ()
            keys = ('data=null', *nested, *GPS_KEYS, '구조 오류')
            print(f"  {source}  " + ' · '.join(f'{key} {counts[source, key]}' for key in keys))
            if any(counts[source, key] for key in RF_KEYS):
                print(f"  {source} RF 상태 행  " + ' · '.join(f'{key} {counts[source, key]}' for key in RF_KEYS))
                print(f"  {source} RF 관측 ID  연속 반복 {counts[source, '연속 반복']} · "
                      f"ID 미상 {counts[source, 'ID 미상']}")
        for line in _quality(counts):
            print('  ' + line)
    return int(bool(failed or any(total[key] for key in (*ERRORS, '빈 기록', '압축 검증 실패', '동반 오류', '동반 누락'))))


if __name__ == '__main__':
    raise SystemExit(main())
