"""장치 없이 시뮬레이션 착륙 로그의 시간축과 종료 증거를 검증한다."""
import hashlib
import json
import math
from types import SimpleNamespace

import pytest

from balloon_locator import sim_landing_review as review


@pytest.mark.parametrize('defect,code,text', [
    ('', 0, '원시 12행'), ('missing_tail', 2, '행 수 불일치'),
    ('empty', 2, '원시 표본 없음'), ('lost_all', 2, '행 수 불일치'),
    ('attitude', 0, '자세·기수축 대조 2/12행'), ('attitude_gap', 0, '자세·기수축 대조 1/12행'),
    ('attitude_axis', 2, '기수축 불일치'), ('attitude_norm', 2, '쿼터니언'),
    ('attitude_type', 2, '쿼터니언'), ('attitude_vector', 2, '기수축'),
    ('curve', 0, 'EKF−계획 +8.625 m/s'),
    ('curve_missing', 2, '계획 교차'), ('curve_speed', 2, '계획 교차'),
    ('curve_missing_all', 2, '계획 교차'),
    ('curve_time', 2, '계획 교차'), ('curve_offset', 2, '계획 교차'),
    ('curve_type', 2, '계획 교차'), ('curve_reverse', 2, '계획 교차 방향'),
    ('event_before', 2, '교차 판정 시각'), ('event_late', 2, '교차 판정 시각'),
    ('event_type', 2, '교차 판정 시각'), ('event_valid', 0, '검사면 통과'),
    ('stale_tail', 2, '종료 상태 불일치'), ('truncated', 2, 'JSON 오류'),
    ('future', 2, '위치 시각'), ('gap', 2, '표본 간격'),
    ('duplicate', 2, '표본 간격'), ('no_fc', 2, 'FC 상태'),
    ('same_measurement', 0, '원시 13행'), ('changed_velocity', 2, '같은 측정 시각'),
    ('feedback', 0, '추종 오차 대조 8행'), ('feedback_wrong', 2, '추종 오차'),
    ('feedback_missing', 2, '추종 오차'), ('feedback_empty', 2, '추종 오차'),
    ('bad_home_flag', 2, '종료 상태'), ('lost_link', 2, 'FC 연결'),
    ('wrong_home_range', 2, '귀환 거리'), ('away_from_home', 2, '귀환 거리'),
    ('missing_origin', 2, '귀환 원점'), ('unknown_link', 2, 'FC 연결'),
    ('changed_origin', 2, '귀환 원점'), ('bad_earlier_origin', 2, '귀환 원점'),
    ('orphan_distance', 2, '귀환 원점'), ('invalid_report_origin', 2, '귀환 원점'),
    ('missing_return_fix', 2, '귀환 원점'), ('interrupted_return_fix', 2, '귀환 원점'),
    ('conflicting_duplicate', 2, '귀환 거리'),
    ('earlier_distance', 2, '귀환 거리'), ('time_skew', 0, '귀환 위치 시각차 1행'),
    ('legacy_time_skew', 0, '거리 대조 보류 1행'), ('wrong_timed_position', 2, '귀환 거리'),
    ('wrong_timed_end', 2, '귀환 거리'),
    ('at_limit_timed_end', 2, '귀환 거리'), ('past_limit_timed_end', 0, '귀환 위치 시각차 1행'),
    ('valid_timed_end', 0, '귀환 위치 시각차 1행'), ('missing_timed_end', 2, '귀환 거리 근거'),
    ('away_timed_end', 2, '귀환 거리'),
    ('conflict_timed_end', 2, '같은 시각에 귀환 위치 변경'),
    ('agree_timed_end', 0, '귀환 위치 시각차 1행'),
    ('cross_timed_end', 2, '같은 시각에 귀환 위치 변경'),
    ('link_gap', 2, '1행 FC 연결'), ('future_control', 2, '1행 FC 상태'),
    ('stale_control', 2, '1행 FC 상태'), ('stale_fc', 2, '1행 FC 상태'),
    ('reverse_fc', 2, '2행 FC 상태'), ('reverse_control', 2, '2행 FC 상태'),
    ('emergency', 1, '귀환 미완료'), ('missing_event', 2, '검사면 기록 불일치'),
    ('local_event', 1, '현지 비상착륙 전환'), ('local_reason', 1, '현지 비상착륙 전환'),
    ('return_rejected', 1, '현지 비상착륙 전환'),
    ('local_flag', 1, '현지 비상착륙 전환'),
    ('wrong_speed', 2, '검사면 원시 표본'), ('wrong_side', 2, '검사면 원시 표본'),
    ('crossing_early_ns', 2, '검사면 원시 표본'),
    ('on_plane_late_ns', 2, '검사면 원시 표본'),
    ('crossing_roundoff', 0, '검사면 통과'),
    ('wrong_elapsed_ns', 2, '검사면 수치'),
    ('missing_radius', 2, '기체 반경'), ('zero_radius', 2, '기체 반경'),
    ('segment_full', 0, '검사면 통과'), ('segment_partial', 2, '교차 선분'),
    ('segment_point', 2, '교차 선분'), ('segment_fraction', 2, '교차 선분'),
    ('segment_length', 2, '교차 선분'),
    ('reversed_lateral', 2, '검사면 축 방향'), ('reversed_up', 2, '검사면 축 방향'),
    ('false_arrival', 2, '출구 도달 기록'), ('false_fw', 2, '고정익 기록'),
    ('event_only', 1, '출구 정지 미확인'), ('exit_fast', 1, '출구 정지 미확인'),
    ('exit_near_limit', 0, '최대 속력 <0.200 m/s'),
    ('exit_far', 1, '출구 정지 미확인'), ('exit_fw', 1, '출구 정지 미확인'),
    ('exit_stale', 1, '출구 정지 미확인'), ('exit_short', 1, '출구 정지 미확인'),
    ('exit_lag', 1, '출구 정지 미확인'), ('exit_pending', 1, '출구 정지 미확인'),
    ('exit_missing_reply', 1, '출구 정지 미확인'),
    ('exit_before_end', 1, '출구 정지 미확인'), ('exit_no_clock', 1, '출구 정지 미확인'),
    ('exit_invalid_clock', 1, '출구 정지 미확인'), ('exit_no_duration', 1, '출구 정지 미확인'),
    ('wrong_goal', 1, '출구 정지 미확인'), ('missing_goal', 1, '출구 정지 미확인'),
    ('early_arrival', 1, '출구 정지 미확인'),
    ('no_return_request', 1, '귀환 이동 미확인'), ('early_request', 1, '귀환 이동 미확인'),
    ('no_return_stage', 1, '귀환 이동 미확인'), ('return_away', 1, '귀환 이동 미확인'),
    ('old_return_fixes', 1, '귀환 이동 미확인'),
    ('end_high', 1, '착륙 높이 확인 필요'), ('end_low', 1, '착륙 높이 확인 필요'),
    ('end_at_limit', 0, '종료 시 추정 높이차 +0.500 m'),
    ('mixed_raw_pose', 2, '기체 위치 출처'), ('lost_raw_pose', 2, '기체 위치 출처'),
    ('mixed_backend', 2, '비행 환경'), ('old_raw_pose', 0, '위치 출처 기록 3/12행'),
    ('deleted_raw_pose', 2, '기체 위치 출처'), ('deleted_return_pose', 2, '기체 위치 출처'),
    ('deleted_first_pose', 2, '기체 위치 출처'),
    ('pending_end', 1, '종료 시 명령 처리 미확인'),
    ('pending_mismatch', 2, '종료 상태 불일치'),
    ('pending_legacy', 1, '종료 시 명령 처리 미확인'),
    ('return_timeout', 1, '출구 도달 후 시간 초과'),
    ('PX4_landing_timeout', 1, '착륙 확인 시간 초과'),
    ('PX4_landing_timeout_unverified', 1, '착륙 확인 시간 초과'),
    ('rearmed', 2, '시동 해제 후 재시동'),
    ('unknown_armed', 2, '시동 상태'),
    ('same_fc_disarm', 2, '같은 FC 시각'),
    ('repeat_disarmed', 0, '착륙·시동 해제 보고'),
    ('missing_source', 2, 'source_snapshot.json'), ('truth', 2, '카메라 관측'),
    ('pose_truth', 2, '기체 위치 출처'), ('pose_missing', 2, '기체 위치 출처'),
    ('pose_feedback', 2, '기체 위치 출처'), ('pose_report', 2, '기체 위치 출처'),
    ('pose_hardware', 2, '기체 위치 출처'), ('pose_crossing', 2, '기체 위치 출처'),
    ('contact_flag', 2, '비접촉'), ('coarse_policy', 2, '비접촉'),
    ('crossing_flag', 2, '검사면 원시 표본'), ('crossing_flag_type', 2, '검사면 원시 표본'),
    ('lidar', 2, '카메라 관측'), ('unknown_lidar', 2, '카메라 관측'),
    ('wrong_center', 2, '카메라 관측'), ('stale_lock', 2, '카메라 관측'),
    ('wrong_exposure', 2, '카메라 관측'), ('bad_covariance', 2, '카메라 관측'),
    ('plan_source', 2, '경로 출처'), ('plan_target', 2, '경로 출처'),
    ('plan_id', 2, '경로 출처'), ('plan_frame', 2, '경로 출처'),
    ('plan_home', 2, '경로 출처'), ('plan_before_lock', 2, '경로 출처'),
    ('plan_after_takeoff', 2, '경로 출처'), ('delayed_preview', 0, '카메라 락'),
    ('preview_retry', 0, '카메라 락'), ('retry_only', 2, '좌표 락'),
    ('on_plane', 0, '검사면 통과'), ('on_plane_no_exit', 2, '검사면 원시 표본'),
    ('on_plane_outside', 2, '검사면 원시 표본'), ('on_plane_dwell', 2, '검사면 원시 표본'),
    ('on_plane_wrong_speed', 2, '검사면 원시 표본'), ('on_plane_actual', 0, '검사면 통과'),
    ('no_lock', 2, '좌표 락'), ('unverified_truth', 2, '카메라 관측'),
    ('missing_end', 2, '종료 사건'), ('old_end', 2, '종료 사건'),
    ('wrong_end_reason', 2, '종료 사건'), ('old_report', 2, '종료 사건'),
    ('not_crossed', 2, '검사면 원시 표본'),
    ('not_sim', 2, 'SITL'), ('bad_speed', 2, '검사면 수치')])
def test_cli_checks_raw_sitl_mission_before_cleanup(tmp_path, capsys, defect, code, text):
    write_mission(tmp_path, defect)
    assert review.main([str(tmp_path)])==code
    out=capsys.readouterr().out
    assert text in out
    if not defect:
        assert '14.25 m/s' in out and '횡 +0.080 m' in out and '착륙·시동 해제' in out
        assert '횡 양수는 진행 기준 왼쪽' in out
        assert 'FC 상태 최대 경과 100 ms' in out
        assert '위치 측정 최대 간격 200 ms' in out
        assert '출구 정지 대조 1.200초' in out
        assert '귀환 요청부터 경로 진입 0.000초' in out
        assert '귀환 중 수평거리 1.087→0.287 m' in out
        # 최대 반경은 귀환 원점이 처음 기록되기 전의 표본에서 발생한다.
        assert '출발점 기준 최대 추정 수평 반경 1.427 m' in out


def write_mission(tmp_path, defect=''):
    checkpoint = dict(outcome='passed', stamp=10.05, elapsed_since_takeoff_s=.05, speed_m_s=14.25,
                      source='mavros_px4_ekf_segment_plane_intersection',
                      valid=True, crossed=True, passed=True, missed=False,
                      lateral_offset_m=.08, vertical_offset_m=-.02)
    if defect=='pose_crossing':checkpoint['source']='simulation_truth'
    if defect=='crossing_flag':checkpoint['missed']=True
    if defect=='crossing_flag_type':checkpoint['passed']=1
    if defect=='bad_speed':checkpoint['speed_m_s']=True
    if defect=='wrong_speed':checkpoint['speed_m_s']=12.
    if defect in ('crossing_early_ns', 'on_plane_late_ns', 'crossing_roundoff'):
        delta = {'crossing_early_ns': -1e-9, 'on_plane_late_ns': 1e-9, 'crossing_roundoff': -1e-14}[defect]
        checkpoint.update(stamp=10.05+delta, elapsed_since_takeoff_s=.05+delta)
    if defect=='wrong_elapsed_ns':checkpoint['elapsed_since_takeoff_s']+=1e-9
    if defect=='wrong_side':checkpoint['lateral_offset_m']=-.08
    if defect.startswith('segment_'):
        checkpoint.update(previous_plane_distance_m=-.7125,current_plane_distance_m=.7125,
                          measured_segment_length_m=1.425,fraction=.5,intersection_world=[0.,.08,1.98])
        if defect=='segment_partial':checkpoint.pop('fraction')
        if defect=='segment_point':checkpoint['intersection_world'][1]=-.08
        if defect=='segment_fraction':checkpoint['fraction']=True
        if defect=='segment_length':checkpoint['measured_segment_length_m']=1.2
    complete=defect!='emergency'
    end=dict(fcu_state_stamp=11.9,controller_stamp=12.,landed_state=1,armed=False,
             pending_control_command=False,
             autopilot_connected=True,return_home_reached=complete,return_landed_at_home=complete,
             launch_home_world=[.7125,0.,0.],return_home_error_m=.08,
             return_stage='complete' if complete else 'failed_emergency_landing')
    report=dict(end,simulation_only=defect!='not_sim',flight_backend='mavros_px4',
                own_pose_source='mavros_px4_ekf',coarse_range_experiment=False,contact_valid=False,
                arrived=True,checkpoint=checkpoint,fixed_wing_observed=True)
    if defect=='pose_report':report['own_pose_source']='simulation_truth'
    if defect=='coarse_policy':report['coarse_range_experiment']=True
    rows=[dict(stamp=10.,own_stamp=10.,armed=True,vtol_state=4,position=[-.7125,.08,1.98],velocity=[14.,0.,0.],
               autopilot_connected=True,controller_stamp=10.,fcu_state_stamp=10.),
          dict(stamp=10.1,own_stamp=10.1,armed=True,vtol_state=4,position=[.7125,.08,1.98],velocity=[14.5,0.,0.],
               autopilot_connected=True,controller_stamp=10.1,fcu_state_stamp=10.)]
    goal=[1.8,.08,1.98]
    for tick in range(103,116,2):
        t=tick/10
        arrived=tick==115 and defect!='event_only'
        rows.append(dict(stamp=t,own_stamp=t,armed=True,landed_state=2,vtol_state=3,vtol_stage='multicopter',
                         pending_control_command=False,reference_time_s=2.,
                         position=goal,velocity=[0.,0.,0.],autopilot_connected=True,controller_stamp=t,
                         fcu_state_stamp=t,phase='arrived' if arrived else 'spline_tracking',
                         desired_position_at_feedback_stamp=goal,tracking_error_m=0.))
    if defect=='exit_fast':rows[5]['velocity']=[0.,0.,.20]
    if defect=='exit_near_limit':rows[5]['velocity']=[.19978780349356584,0.,0.]
    if defect=='exit_far':rows[5].update(position=[1.8,.08,2.23],tracking_error_m=.25)
    if defect=='exit_fw':rows[5]['vtol_state']=4
    if defect=='exit_stale':rows[5]['own_stamp']=rows[4]['own_stamp']
    if defect=='exit_lag':
        for row,lag in zip(rows[2:],(0.,.08,.16,.24,.16,.08,0.)):
            row['own_stamp']-=lag
    if defect=='exit_pending':rows[5]['pending_control_command']=True
    if defect=='exit_missing_reply':rows[5].pop('pending_control_command')
    if defect=='exit_before_end':rows[2].update(reference_time_s=1.99,trajectory_time_s=2.)
    if defect=='exit_no_clock':rows[5].pop('reference_time_s')
    if defect=='exit_invalid_clock':rows[5]['reference_time_s']='2'
    if defect=='exit_short':rows[2]['velocity']=[.21,0.,0.]
    for t,x in ((11.6,1.8),(11.8,1.)):
        rows.append(dict(stamp=t,own_stamp=t,armed=True,landed_state=2,vtol_state=3,position=[x,0.,1.98],
                         velocity=[-1.,0.,0.],autopilot_connected=True,controller_stamp=t,fcu_state_stamp=t,
                         phase='autopilot_landing',return_stage='returning',launch_home_world=end['launch_home_world'],
                         return_home_error_m=x-.7125))
    rows.append(dict(end,stamp=12.,own_stamp=12.,vtol_state=3,phase='autopilot_landing',
                     position=[.7125,.08,0.],velocity=[0.,0.,0.]))
    if defect=='rearmed':
        rows.insert(-2, dict(rows[-3],stamp=11.7,own_stamp=11.7,controller_stamp=11.7,
                            fcu_state_stamp=11.7,armed=False))
    if defect=='unknown_armed':rows[4]['armed']=1
    if defect=='same_fc_disarm':rows[-2]['fcu_state_stamp']=rows[-1]['fcu_state_stamp']=report['fcu_state_stamp']=11.8
    if defect=='repeat_disarmed':
        rows.insert(-1,dict(rows[-1],stamp=11.9,own_stamp=11.9,controller_stamp=11.9))
    if defect=='no_return_stage':rows[-2]['return_stage']='landing'
    if defect=='old_return_fixes':
        for row,t in zip(rows[-3:-1], (11.55,11.59)):
            row.update(own_stamp=t,controller_stamp=t)
    if defect in ('end_high','end_low','end_at_limit'):
        rows[-1]['position'][2]={'end_high':10.,'end_low':-.501,'end_at_limit':.5}[defect]
    if defect=='return_away':rows[-2].update(position=[2.,0.,1.98],return_home_error_m=2.-.7125)
    report['samples']=len(rows)
    if defect=='false_fw':rows[0]['vtol_state']=rows[1]['vtol_state']=3
    if defect.startswith('attitude'):
        rows[0].update(attitude_quaternion_world=[0., 2**-.5, 0., 2**-.5], nose_axis_world=[1.,0.,0.])
        if defect != 'attitude_gap':
            rows[1].update(attitude_quaternion_world=[0.,0.,0.,-1.], nose_axis_world=[0.,0.,1.])
        if defect=='attitude_axis': rows[1]['nose_axis_world'][2]=-1.
        if defect=='attitude_norm': rows[1]['attitude_quaternion_world'][3]=0.
        if defect=='attitude_type': rows[1]['attitude_quaternion_world'][3]=True
        if defect=='attitude_vector': rows[1]['nose_axis_world']=[]
    if defect in ('same_measurement', 'changed_velocity'):
        rows.insert(1, dict(rows[0], stamp=10.01))
        report['samples']=len(rows)
        if defect=='changed_velocity':rows[1]['velocity']=[0.,0.,0.]
    if defect.startswith('feedback'):
        rows[0].update(phase='spline_tracking', desired_position=[0.,0.,0.])
        if defect!='feedback_empty':
            rows[0]['desired_position_at_feedback_stamp']=[-.7125,.08,2.98]
            if defect!='feedback_missing':
                rows[0]['tracking_error_m']=2. if defect=='feedback_wrong' else 1.
    if defect=='not_crossed':rows[0]['position'][0]=.5
    if defect.startswith('on_plane'):
        rows.insert(1, dict(rows[0], stamp=10.05, own_stamp=10.05, position=[0.,.08,1.98],
                            velocity=[14.25,0.,0.]))
        if defect=='on_plane_outside':rows[1]['position'][1]=.312
        if defect=='on_plane_wrong_speed':rows[1]['velocity'][0]=14.
        if defect=='on_plane_dwell':rows.insert(2,dict(rows[1],stamp=10.08,own_stamp=10.08))
        if defect=='on_plane_actual':
            rows[1].update(own_stamp=10.04,position=[0.,.2,1.98],velocity=[9.,0.,0.])
            checkpoint.update(stamp=10.04,elapsed_since_takeoff_s=.04,speed_m_s=9.,lateral_offset_m=.2,
                              previous_plane_distance_m=-.7125,current_plane_distance_m=.7125,
                              measured_segment_length_m=1.425,fraction=.4,intersection_world=[0.,.2,1.98])
        report['samples']=len(rows)
        if defect=='on_plane_no_exit':
            rows[2]['position'][0]=0.
            rows[3].update(position=[0.,.08,1.98],tracking_error_m=1.8)
    if defect=='missing_tail':rows.pop()
    if defect=='stale_tail':rows[-1]['armed']=True
    if defect=='no_fc':
        for item in (rows[-1],report):item.pop('fcu_state_stamp')
    if defect=='bad_home_flag':rows[-1]['return_landed_at_home']=False
    if defect=='lost_link':rows[-1]['autopilot_connected']=report['autopilot_connected']=False
    if defect=='unknown_link':rows[-1]['autopilot_connected']=report['autopilot_connected']=1
    if defect=='link_gap':rows[0]['autopilot_connected']=False
    if defect=='future_control':rows[0]['controller_stamp']=10.01
    if defect=='stale_control':rows[0]['controller_stamp']=9.69
    if defect=='stale_fc':rows[0]['fcu_state_stamp']=7.99
    if defect=='reverse_fc':rows[1]['fcu_state_stamp']=9.99
    if defect=='reverse_control':rows[1]['controller_stamp']=9.99
    if defect=='wrong_home_range':rows[-1]['return_home_error_m']=report['return_home_error_m']=.02
    if defect=='away_from_home':
        rows[-1]['launch_home_world']=report['launch_home_world']=[.7125,-1.,0.]
        rows[-1]['return_home_error_m']=report['return_home_error_m']=1.08
        for row in rows[-3:-1]:
            row.update(launch_home_world=report['launch_home_world'],
                       return_home_error_m=((row['position'][0]-.7125)**2+1.)**.5)
    if defect=='missing_origin':rows[-1]['launch_home_world']=report['launch_home_world']=None
    if defect=='changed_origin':rows[0].update(launch_home_world=[-.7125,.08,0.],return_home_error_m=0.)
    if defect=='bad_earlier_origin':rows[0]['launch_home_world']=[.7125,False,0.]
    if defect=='orphan_distance':rows[0]['return_home_error_m']=1.
    if defect=='missing_return_fix':rows[0]['return_stage']='returning'
    if defect=='interrupted_return_fix':
        rows.insert(0, dict(rows[0], stamp=9.99, own_stamp=9.99, controller_stamp=9.99,
            fcu_state_stamp=9.99, launch_home_world=end['launch_home_world'],
            return_home_error_m=(1.425**2+.08**2)**.5))
        report['samples']=len(rows)
    if defect=='conflicting_duplicate':rows[-1]['controller_position_world']=[-3.,2.,0.]
    if defect=='invalid_report_origin':report['launch_home_world']=[.7125,False,0.]
    if defect in ('earlier_distance','time_skew','legacy_time_skew','wrong_timed_position'):
        rows[0].update(launch_home_world=end['launch_home_world'],return_home_error_m=1.)
        for row in rows[1:9]:
            row.update(launch_home_world=end['launch_home_world'],
                       return_home_error_m=((row['position'][0]-.7125)**2+.08**2)**.5)
        if defect!='earlier_distance':
            rows[0]['controller_stamp']=9.968
            if defect!='legacy_time_skew':
                rows[0]['controller_position_world']=[-.2875,0.,2.] if defect=='time_skew' else [0.,0.,2.]
    if defect.endswith('_timed_end'):
        delay_ns = {'at_limit_timed_end': 1_000, 'past_limit_timed_end': 1_001}.get(defect, 32_000_000)
        rows[-1]['controller_stamp']=report['controller_stamp']=12.-delay_ns/1e9
        if defect!='missing_timed_end':
            offset=.4 if defect=='away_timed_end' else .12
            rows[-1]['controller_position_world']=[.7125,offset,2.]
            if defect!='wrong_timed_end':
                rows[-1]['return_home_error_m']=report['return_home_error_m']=offset
    if defect=='conflict_timed_end':
        rows[-2].update(position=[1.5,0.,1.98], return_home_error_m=.7875)
        rows[-1]['controller_stamp']=report['controller_stamp']=11.8
    if defect in ('agree_timed_end', 'cross_timed_end'):
        # 직전 Odometry의 위치를 그 다음 행의 제어 상태가 늦게 보고한다.
        rows[-2].update(position=[.7125,.12,2.],return_home_error_m=.12)
        rows[-1]['controller_stamp']=report['controller_stamp']=11.8
        if defect=='cross_timed_end':
            rows[-2].update(controller_stamp=11.76,controller_position_world=[.7125,-.12,2.],
                            position=[.7125,-.12,2.])
    if defect=='gap':rows[0].update(stamp=9.5,own_stamp=9.5,controller_stamp=9.5,fcu_state_stamp=9.5)
    if defect=='duplicate':rows[0]['stamp']=10.1
    if defect=='future':rows[0]['own_stamp']=10.05
    if defect=='stale':rows[0]['own_stamp']=9.699
    events=[dict(phase='takeoff',stamp=10.)]
    if defect not in ('no_lock','retry_only'):
        events.insert(0,dict(phase='locked',stamp=9. if defect=='preview_retry' else 9.9))
    if defect in ('preview_retry','retry_only'):
        events.insert(-1,dict(phase='locked',stamp=9.9,reason='ground_reference_preparation_pending'))
    report['target_source']='camera_monocular_size'
    stamp=8. if defect=='stale_lock' else 9.8
    if defect=='preview_retry':stamp=8.9
    obs=dict(valid=True,frame_id='world',source=report['target_source'],stamp=stamp,
             position=[0.,0.,2.1 if defect=='wrong_center' else 2.],
             covariance=[[.01,0.,0.],[0.,.01,0.],[0.,0.,.01]],
             evidence=dict(ground_truth_used=defect=='truth',lidar_used=defect=='lidar',camera_tf_stamp=stamp,
                           image_source_stamp=stamp,exposure_stamp=stamp))
    if defect=='unverified_truth':obs['evidence'].pop('ground_truth_used')
    if defect=='unknown_lidar':obs['evidence'].pop('lidar_used')
    if defect=='wrong_exposure':obs['evidence']['camera_tf_stamp']-=.04
    if defect=='bad_covariance':obs['covariance'][0][0]=-.01
    if defect!='missing_source':
        controller=dict(simulation_only=True,own_pose_source='mavros_px4_ekf',feedback_source='mavros_px4_ekf')
        if defect=='pose_truth':controller['own_pose_source']='simulation_truth'
        if defect=='pose_feedback':controller['feedback_source']='ideal_gazebo_self_odometry'
        if defect=='pose_missing':controller.pop('own_pose_source')
        if defect=='pose_hardware':controller['simulation_only']=False
        (tmp_path/'source_snapshot.json').write_text(json.dumps(dict(
            estimate=obs, own=dict(position=[-.7125,.08,0.]),controller=controller)))
    if defect!='missing_event':events.append(dict(checkpoint=checkpoint))
    if defect in ('event_before', 'event_late', 'event_type', 'event_valid'):
        events[-1]['stamp']={'event_before':9.99, 'event_late':10.15,
                             'event_type':True, 'event_valid':10.1}[defect]
    if defect!='false_arrival':events.append(dict(phase='arrived',stamp=10.08 if defect=='early_arrival' else 11.5))
    reason='arrival_timeout' if defect=='return_timeout' else 'user_abort'
    if defect=='local_event':
        events.append(dict(stamp=11.54,action='emergency_local_landing'))
    if defect=='local_flag':report['emergency_local_landing']=True
    if defect=='local_reason':reason='own_or_controller_lost_watchdog_descent'
    if defect=='return_rejected':reason+='; return_rejected_emergency_local_landing'
    if defect!='no_return_request':
        events.append(dict(action='return_to_takeoff',stamp=11.4 if defect=='early_request' else 11.6,reason=reason))
    if defect.startswith('PX4_landing_timeout'):reason=defect
    report.update(phase='aborted', reason=reason)
    if defect!='missing_end':
        events.append(dict(phase='aborted', reason=reason, stamp=12.))
    if defect=='old_end':events[-1]['stamp']=10.09
    if defect=='wrong_end_reason':events[-1]['reason']='lost_link'
    if defect=='old_report':report['phase']='autopilot_landing'
    gate=dict(center_world=[0.,0.,2.],normal_world=[1.,0.,0.],right_world=[0.,1.,0.],up_world=[0.,0.,1.],
              width_m=1.2,height_m=1.2,body_radius_m=.3,center_source='locked_sensor_estimate')
    if defect=='missing_radius':gate.pop('body_radius_m')
    if defect=='zero_radius':gate['body_radius_m']=0.
    if defect == 'reversed_lateral':
        gate['right_world'][1] = -1.
        checkpoint['lateral_offset_m'] = -.08
    if defect == 'reversed_up':
        gate['up_world'][2] = -1.
        checkpoint['vertical_offset_m'] = .02
    plan=dict(gate=gate, frame_id='world', source=obs['source'], target_id=1,
              coarse_range_experiment=False,contact_valid=defect=='contact_flag',
              stamp=9.9, target_world=gate['center_world'], home=[-.7125,.08,0.])
    if defect!='exit_no_duration':plan['duration_s']=2.
    if defect!='missing_goal':plan['goal']=[2.8,.08,1.98] if defect=='wrong_goal' else goal
    if defect.startswith('curve'):
        from jol_perception.observation_path import MODEL
        segment = dict(duration_s=2., start_time_s=0., phase='spline_tracking',
                       control_points=[[x, 0., 2.] for x in (-3., -1., 1., 3.)])
        plan.update(model=MODEL, duration_s=2., segments=[segment])
        gate.update(planned_crossing_time_s=1., planned_crossing_world=[0.,0.,2.],
                    planned_crossing_speed_m_s=5.625)
        if defect == 'curve_missing': del gate['planned_crossing_world']
        if defect == 'curve_missing_all':
            plan['target_is_pass_through_gate'] = True
            for key in ('planned_crossing_time_s', 'planned_crossing_world', 'planned_crossing_speed_m_s'):
                del gate[key]
        if defect == 'curve_speed': gate['planned_crossing_speed_m_s'] = 14.25
        if defect == 'curve_time': gate['planned_crossing_time_s'] = .9
        if defect == 'curve_type': gate['planned_crossing_time_s'] = True
        if defect == 'curve_reverse': segment['control_points'].reverse()
        if defect == 'curve_offset': gate['planned_crossing_world'][1] = 1.
    if defect=='plan_source':plan['source']='simulation_truth'
    if defect=='plan_target':plan['target_world']=[0.,0.,3.]
    if defect=='plan_id':plan['target_id']=True
    if defect=='plan_frame':plan['frame_id']='local_ned'
    if defect=='plan_home':plan['home'][0]=1.
    if defect=='plan_before_lock':plan['stamp']=9.8
    if defect=='plan_after_takeoff':plan['stamp']=10.01
    if defect=='delayed_preview':plan['stamp']=9.97
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    (tmp_path/'events.json').write_text(json.dumps(events))
    if defect in ('empty', 'lost_all'):
        rows.clear()
        if defect == 'empty':
            report['samples'] = 0
    for row in rows:
        if defect!='old_raw_pose' or row.get('phase')=='autopilot_landing':
            row['own_pose_source']='mavros_px4_ekf'
    if defect=='deleted_raw_pose':del rows[4]['own_pose_source']
    if defect=='deleted_first_pose':del rows[0]['own_pose_source']
    if defect=='deleted_return_pose':del rows[-1]['own_pose_source']
    if defect=='mixed_raw_pose':rows[3]['own_pose_source']='ideal_gazebo_self_odometry'
    if defect=='lost_raw_pose':rows[4]['own_pose_source']=None
    if defect=='mixed_backend':rows[-2]['flight_backend']='native'
    if defect=='pending_end':rows[-1]['pending_control_command']=report['pending_control_command']=True
    if defect=='pending_mismatch':report['pending_control_command']=True
    if defect=='pending_legacy':
        for record in (report,rows[-1]):record.pop('pending_control_command')
    (tmp_path/'report.json').write_text(json.dumps(report))
    (tmp_path/'telemetry.jsonl').write_text('\n'.join(map(json.dumps,rows))+('\n{' if defect=='truncated' else ''))


@pytest.mark.parametrize('source', ['stage', 'event'])
def test_emergency_before_checkpoint_is_reported(tmp_path, source):
    write_mission(tmp_path, 'emergency' if source=='stage' else 'local_event')
    path = tmp_path/'report.json'
    report = json.loads(path.read_text())
    report.update(checkpoint=dict(outcome='pending'), arrived=False)
    path.write_text(json.dumps(report))
    label, complete = review.review_mission(tmp_path)
    assert not complete and '현지 비상착륙 전환' in label


@pytest.mark.parametrize('field,offset', [
    ('controller_stamp', 9.7), ('stamp', 10.4), ('own_stamp', 10.7),
])
@pytest.mark.parametrize('late_ns', [0, 1])
def test_ros_limits_use_nanosecond_resolution(tmp_path, field, offset, late_ns):
    write_mission(tmp_path)
    path = tmp_path/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    if field == 'own_stamp':
        # 10.9 - 10.7은 이진 부동소수점에서 0.2보다 약간 크다.
        for row, stamp in zip(rows[3:9], (10.45, 10.55, offset-late_ns*1e-9, 10.95, 11.2, 11.45)):
            row[field] = stamp
    elif field == 'stamp':
        rows[2][field] = offset+late_ns*1e-9
    else:
        rows[0][field] = offset-late_ns*1e-9
    path.write_text('\n'.join(map(json.dumps, rows)))
    if late_ns and field != 'own_stamp':
        with pytest.raises(ValueError, match='표본 간격|FC 상태 시각'):
            review.review_mission(tmp_path)
    else:
        assert review.review_mission(tmp_path)[1] is (not late_ns)


@pytest.mark.parametrize('defect', ['', 'distance', 'hold', 'origin', 'goal', 'end', 'missing'])
def test_exit_matches_locked_direction_and_path_endpoint(tmp_path, defect):
    write_mission(tmp_path)
    path=tmp_path/'plan.json'
    plan=json.loads(path.read_text())
    snapshot=tmp_path/'source_snapshot.json'
    src=json.loads(snapshot.read_text())
    src['own']['position'][1]=plan['home'][1]=.1 if defect=='origin' else 0.
    snapshot.write_text(json.dumps(src))
    goal=[1.8,0.,2.]
    plan['goal']=goal.copy()
    gate=plan['gate']
    gate.update(exit_distance_m=1.8,hold_world=goal.copy())
    plan['segments']=[dict(control_points=[plan['home'],goal.copy()])]
    if defect=='distance':gate['exit_distance_m']=1.9
    if defect=='hold':gate['hold_world'][0]+=1.
    if defect=='goal':plan['goal'][0]+=.01
    if defect=='end':plan['segments'][-1]['control_points'][-1][0]+=.01
    if defect=='missing':gate.pop('hold_world')
    path.write_text(json.dumps(plan))
    if defect:
        with pytest.raises(ValueError,match='출구'):
            review.review_mission(tmp_path)
    else:
        assert review.review_mission(tmp_path)[1]


@pytest.mark.parametrize('reserve,speed,fault,ok', [
    (None,.125,None,True), (1.,.125,None,False), (1.,.12,None,True),
    (False,.125,None,False), (.1,.125,None,False), (1.,.12,'desired_position',False),
    (1.,.12,'desired_velocity',False), (1.,.12,'desired_acceleration',False),
    (1.,.12,'missing',False), (1.,.12,'boolean',False),
])
def test_exit_reserve_applies_to_each_measured_pair(tmp_path, reserve, speed, fault, ok):
    write_mission(tmp_path)
    path = tmp_path/'plan.json'
    plan = json.loads(path.read_text())
    if reserve is not None:
        plan['exit_motion_reserve_s'] = reserve
    rows = list(map(json.loads, (tmp_path/'telemetry.jsonl').read_text().splitlines()))
    samples = rows[:next(i for i,r in enumerate(rows) if r.get('phase')=='arrived')+1]
    if reserve is not None:
        for row in samples[2:]:
            row.update(desired_position=plan['goal'].copy(), desired_velocity=[0.]*3,
                       desired_acceleration=[0.]*3)
    if fault == 'missing':
        del samples[3]['desired_velocity']
    elif fault == 'boolean':
        samples[3]['desired_velocity'][0] = False
    elif fault:
        samples[3][fault][0] += .1
    samples[4]['position'][0] += .125
    samples[4]['velocity'][1] = -speed
    samples[5]['velocity'][0] = .19
    label = review._exit_stop(samples, plan, samples[-1]['stamp'])
    assert bool(label) is ok
    if ok and reserve:
        assert '이격과 1초 이동거리 합 최대 0.245 m' in label


@pytest.mark.parametrize('changes, expected', [
    ({}, '진행 구간 거리 5.235 m · 한계 5.000 m · 진행량 상한 도달'),
    ({'advance_capped': False}, '진행 구간 거리 5.235 m · 한계 5.000 m'),
    ({'metric': 'command_point'}, '명령점 거리 5.235 m · 한계 5.000 m'),
    ({'limit_m': True}, '거리 미확인'),
    ({'distance_m': 5.}, '거리 미확인'),
    ({'advance_capped': 'false'}, '거리 미확인'),
])
def test_landing_notes_preserve_trigger_distance_after_switch(changes, expected):
    event = dict(action='tracking_error_exceeded', distance_m=5.23486, limit_m=5.,
                 metric='path_window', advance_capped=True)
    event.update(changes)
    assert review._landing_notes([event]) == ['추종 오차 중단 · '+expected]


def reference_mission(tmp_path, side=.297):
    mission = tmp_path/'mission'
    mission.mkdir()
    write_mission(mission)
    (tmp_path/'balloon.world').write_text(
        '<sdf><world><model name="stl_pacer_quad"><pose>-2 0 0.2 0 0 0</pose></model></world></sdf>')
    digest = hashlib.sha256((tmp_path/'balloon.world').read_bytes()).hexdigest()
    log = tmp_path/'ros_log/session/launch.log'
    log.parent.mkdir(parents=True)
    log.write_text(f'1.2 [INFO] [launch.user]: SITL 모델 입력 tailsitter 2kg p.json world_sha256={digest}\n')
    # NED의 동쪽 이동이 월드의 +X이고 기체는 이륙점보다 1.8m 위로 지난다.
    ts = list(range(9_000_000, 11_600_000, 20_000))
    truth = dict(timestamp=ts, x=[100. if t<10_000_000 else 100.+side for t in ts],
                 y=[5. if t<10_000_000 else 7.+(t-10_050_000)*1e-5 for t in ts],
                 z=[8. if t<10_000_000 else 6.2 for t in ts])
    for j,t in enumerate(ts):
        if t>=10_300_000:
            truth['x'][j],truth['y'][j],truth['z'][j]=100.08,8.8,6.22
    for key in ('vx','vy','vz','vxy_reset_counter','vz_reset_counter','xy_reset_counter','z_reset_counter'):
        truth[key]=[0]*len(ts)
    for key in ('v_xy_valid','v_z_valid','xy_valid','z_valid'):
        truth[key]=[1]*len(ts)
    return mission, truth


@pytest.mark.parametrize('case, expected', [
    ('peak', (3., 1.99)), ('delayed_peak', (3., 1.989)), ('last', (2., 6.)), ('fall', (0., 0.)),
    ('gap', None), ('measurement_gap', None), ('truncated', None), ('end_reset', None),
    ('end_invalid', None), ('later_reset', (3., 1.99)), ('wrong_world', None),
])
def test_early_return_rise_clips_both_ends_and_validates_support(tmp_path, case, expected):
    _, truth = reference_mission(tmp_path)
    times = truth['timestamp']
    extra = list(range(times[-1]+20_000, 17_100_000, 20_000))
    for key, values in truth.items():
        values.extend(extra if key == 'timestamp' else [values[-1]]*len(extra))
    # 요청은 11.01초다. 양 끝에서 구간 밖의 높이를 최고점으로 쓰면 안 된다.
    truth['z'] = [8.]*len(times)
    truth['z'][times.index(11_000_000)] = 6.
    if case not in ('fall', 'last'):
        truth['z'][times.index(13_000_000)] = 4.
    if case == 'last':
        truth['z'][times.index(17_020_000)] = 2.
    if case in ('gap', 'truncated'):
        i = times.index(14_000_000 if case == 'gap' else 17_020_000)
        for values in truth.values():
            del values[i:i+1 if case == 'gap' else None]
    if case in ('end_reset', 'later_reset'):
        truth['z_reset_counter'][times.index(17_020_000 if case == 'end_reset' else 17_040_000)] = 1
    if case == 'end_invalid':
        truth['z_valid'][times.index(17_020_000)] = 0
    if case == 'measurement_gap':
        truth['timestamp_sample'] = times.copy()
        truth['timestamp_sample'][times.index(14_000_000)] -= 4_001
    if case == 'delayed_peak':
        truth['timestamp_sample'] = times.copy()
        truth['timestamp_sample'][times.index(13_000_000)] -= 1_000
    world = tmp_path/'balloon.world'
    if case == 'wrong_world':
        world.write_text(world.read_text()+' ')
    result = review._early_return_rise(world, truth, 10., 11.01)
    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


@pytest.mark.parametrize('request_at, truncated, observed', [
    (11.55, False, True), (11.50, False, True), (11.60, False, True),
    (11.50-1e-9, False, False), (11.60+1e-9, False, False), (11.60, True, False),
])
def test_early_return_time_must_match_landing_switch(tmp_path, request_at, truncated, observed):
    mission, truth = reference_mission(tmp_path)
    events = [dict(phase='takeoff', stamp=10.), dict(action='return_to_takeoff', stamp=request_at)]
    (mission/'events.json').write_text(json.dumps(events))
    path = mission/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    # 마지막 비행 주기는 11.5초, 최초 자동 착륙 주기는 11.6초다.
    if truncated:
        rows = rows[-3:]  # 이미 귀환 중인 표본만 남아 전환 시각을 알 수 없다.
    rows[-1:-1] = [dict(rows[-2], stamp=t/10, own_stamp=t/10, controller_stamp=t/10,
                       fcu_state_stamp=t/10) for t in range(120, 180, 2)]
    rows[-1].update(stamp=18., own_stamp=18., controller_stamp=18., fcu_state_stamp=17.9)
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    report = json.loads((mission/'report.json').read_text())
    report.update(checkpoint=dict(outcome='pending'), arrived=False, samples=len(rows),
                  controller_stamp=18., fcu_state_stamp=17.9)
    (mission/'report.json').write_text(json.dumps(report))
    for key, values in truth.items():
        values.extend(range(11_600_000, 18_000_000, 20_000) if key=='timestamp' else [values[-1]]*320)
    truth['z'][truth['timestamp'].index(13_000_000)] -= 2.
    summary, complete = review.review_mission(mission, truth=truth)
    assert not complete
    assert '귀환 요청 후 6초간 모의 상승 '+('2.000 m' if observed else '대조 보류') in summary


@pytest.mark.parametrize('takeoff,usable', [(10.-1e-9, False), (10., False), (10.+1e-9, True)])
def test_preflight_reference_excludes_reset_before_one_second_window(tmp_path, takeoff, usable):
    _, truth = reference_mission(tmp_path)
    truth['xy_reset_counter'][0] = 1
    position = review._reference_position(tmp_path/'balloon.world', truth, takeoff)
    assert (position is not None) is usable


@pytest.mark.parametrize('defect', ['changed', 'duplicate', 'no_log', 'no_world', 'alias'])
def test_mission_checks_world_used_at_launch(tmp_path, defect):
    mission, truth = reference_mission(tmp_path)
    world = tmp_path/'balloon.world'
    log = tmp_path/'ros_log/session/launch.log'
    if defect == 'changed':
        world.write_bytes(world.read_bytes()+b'\n')
    elif defect == 'duplicate':
        log.write_text(log.read_text()*2)
    elif defect == 'no_log':
        log.unlink()
    elif defect == 'no_world':
        world.unlink()
    else:
        alias = tmp_path/'other/mission'
        alias.parent.mkdir()
        alias.symlink_to(mission, target_is_directory=True)
        mission = alias
    summary, complete = review.review_mission(mission, truth=truth)
    assert complete is (defect == 'alias')
    assert ('모의 기준 대조 보류' in summary) == (not complete)
    assert ('모의 기준 통과' in summary) == complete


@pytest.mark.parametrize('side,output,ok', [
    (.297, '모의 기준 통과', True), (.312, '판정 불일치', False),
    (None, '모의 기준 대조 보류', False),
])
def test_postrun_check_measures_simulated_motion_independently(tmp_path, side, output, ok):
    mission, truth = reference_mission(tmp_path, side or 0.)
    summary, complete = review.review_mission(mission, truth=truth if side is not None else {})
    assert complete is ok
    assert 'EKF 검사면 통과' in summary and output in summary
    if side is not None:
        assert f'횡 +{side:.3f} m' in summary
    if ok:
        assert '모의 출구 정지 확인' in summary


@pytest.mark.parametrize('offset,expected', [
    (.734, '0.734 m'), (.0004, '>0.000 m'), (-.6, '0.000 m'), (None, '대조 보류'),
])
def test_exit_overrun_is_axial_before_first_stop_and_separate_from_hold(tmp_path, offset, expected):
    mission, truth = reference_mission(tmp_path)
    truth['y'] = [min(y, 8.8) for y in truth['y']]
    i = truth['timestamp'].index(10_180_000)
    if offset is None:
        for values in truth.values():
            del values[i]
    else:
        # NED y가 경로 방향이고 NED x는 옆 방향이다. 도달 뒤의 극값도 제외한다.
        truth['y'][i], truth['x'][i] = 8.8 + offset, 103.
    truth['y'][-1] = 14.
    summary, _ = review.review_mission(mission, truth=truth)
    assert '첫 도달 전 출구 초과 '+expected in summary
    assert '모의 출구 정지 확인' in summary


def test_exit_overrun_includes_first_arrival_but_no_later_sample():
    position = [[.2,0.,0.], [.9,0.,0.], [3.,0.,0.]]
    assert review._exit_overrun(position.__getitem__, [10_000,30_000,50_000],
                                [.5,0.,0.], [1.,0.,0.], .01, .03) == pytest.approx(.4)


@pytest.mark.parametrize('fault', ['large_origin', 'first_frame', 'reset', 'invalid', 'nonfinite', 'missing',
                                   'exit_spacing_xy', 'exit_spacing_z', 'z_reset', 'z_invalid', 'no_z',
                                   'z_nan', 'base_gap', 'base_reversal'])
def test_direct_review_never_certifies_unusable_simulated_position(tmp_path, fault):
    mission, truth = reference_mission(tmp_path)
    if fault == 'large_origin':
        truth['x'] = [5286006.+x for x in truth['x']]
    elif fault == 'first_frame':
        truth['y'][0] = -4194304.
    elif fault == 'nonfinite':
        truth['x'][1] = float('nan')
    elif fault == 'missing':
        del truth['xy_valid'], truth['xy_reset_counter']
    elif fault.startswith('exit_spacing'):
        axis = 'z' if fault.endswith('_z') else 'x'
        truth[axis] = [2**21+value for value in truth[axis]]
    elif fault == 'z_reset':
        truth['z_reset_counter'][10] = 1
    elif fault == 'z_invalid':
        truth['z_valid'][10] = 0
    elif fault == 'no_z':
        del truth['z_valid']
    elif fault == 'z_nan':
        truth['z'][10] = float('nan')
    elif fault == 'base_gap':
        for values in truth.values():
            del values[1:49]
    elif fault == 'base_reversal':
        truth['timestamp'][10] = truth['timestamp'][9]-1
    else:
        key = 'xy_valid' if fault == 'invalid' else 'xy_reset_counter'
        truth[key][10] = 1-truth[key][10]
    summary, accepted = review.review_mission(mission, truth=truth)
    assert not accepted and '모의 기준 대조 보류' in summary
    assert '모의 출구 정지 확인' not in summary
    assert 'EKF 검사면 통과' in summary and '착륙·시동 해제 보고' in summary


@pytest.mark.parametrize('change', ['velocity', 'earlier', 'disarmed'])
def test_same_ros_timestamp_cannot_hide_conflicting_feedback(tmp_path, change):
    write_mission(tmp_path, 'same_fc_disarm' if change == 'disarmed' else 'same_measurement')
    path = tmp_path/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    if change == 'disarmed':
        rows[-2]['fcu_state_stamp'] = math.nextafter(rows[-1]['fcu_state_stamp'], 0.)
    else:
        rows[1]['own_stamp'] = math.nextafter(rows[0]['own_stamp'], 0. if change == 'earlier' else math.inf)
        if change == 'velocity':
            rows[1]['velocity'] = [0., 0., 0.]
    path.write_text('\n'.join(map(json.dumps, rows)))
    if change == 'earlier':
        assert review.review_mission(tmp_path)[1]
    else:
        with pytest.raises(ValueError, match='같은 FC 시각|같은 측정 시각'):
            review.review_mission(tmp_path)


@pytest.mark.parametrize('defect', ['', 'repeated', 'rounded', 'gap', 'future'])
def test_exit_position_difference_uses_measurement_time(tmp_path, defect):
    mission, truth = reference_mission(tmp_path)
    # 0.01초 늦게 기록된 관제 위치는 양옆 모의 위치의 중간값과 비교한다.
    path = mission/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows[2:9]:
        row['own_stamp'] -= .01
    if defect in ('repeated', 'rounded'):
        rows.insert(5, dict(rows[4], stamp=10.71))
        if defect == 'rounded':
            rows[5]['own_stamp'] = math.nextafter(rows[4]['own_stamp'], math.inf)
        report = mission/'report.json'
        report.write_text(json.dumps(dict(json.loads(report.read_text()), samples=len(rows))))
    path.write_text('\n'.join(map(json.dumps, rows)))
    for t in range(10_500_000,11_500_001,200_000):
        i = truth['timestamp'].index(t)
        truth['y'][i] += .12
        truth['x'][i] -= .08
        truth['z'][i] += .04
    # 한 시각만 추가 변위를 줘서 중복 측정의 가중치 증가를 검출한다.
    truth['y'][truth['timestamp'].index(10_500_000)] += .06
    if defect=='gap':
        i = truth['timestamp'].index(10_700_000)
        for series in truth.values():
            del series[i]
    if defect=='future':
        truth['timestamp'][truth['timestamp'].index(11_500_000)] += 1_000
    summary, ok = review.review_mission(mission, truth=truth)
    if defect in ('gap','future'):
        assert '출구 동시각 위치차 미확인' in summary
        assert '동시각 출구 최대 이격' not in summary
    else:
        assert ok and '출구 동시각 위치차 XYZ 평균 (-0.065, +0.040, +0.020) m · 6표본' in summary
        assert '동시각 출구 최대 이격 관제 0.000 m · 모의 0.100 m' in summary


def test_synchronized_exit_diagnostic_does_not_hide_between_sample_excursion(tmp_path):
    mission, truth = reference_mission(tmp_path)
    # 관제 측정 사이에만 기준을 벗어난 모의 표본이 있다.
    truth['y'][truth['timestamp'].index(11_040_000)] += .251
    summary, ok = review.review_mission(mission, truth=truth)
    assert '동시각 출구 최대 이격 관제 0.000 m · 모의 0.000 m' in summary
    assert not ok and '모의 출구 정지 미충족 · 최대 이격 0.251 m' in summary
    assert '도달 후 모의 관측 0.100초 · 조건 내 최장 0.080초 · 마지막 연속 0.080초' in summary


@pytest.mark.parametrize('last_speed,tail', [(.2, '마지막 표본 조건 밖'), (0., '마지막 연속 0.000초')])
def test_longest_hold_does_not_imply_still_stopped_at_return(tmp_path, last_speed, tail):
    mission, truth = reference_mission(tmp_path)
    truth['vx'][truth['timestamp'].index(11_560_000)] = .2
    truth['vx'][truth['timestamp'].index(11_580_000)] = last_speed
    summary, passed = review.review_mission(mission, truth=truth)
    assert not passed and '모의 출구 정지 확인' in summary
    assert '귀환 요청 전 정지 유지 미충족' in summary
    assert '조건 내 최장 0.040초 · '+tail in summary


@pytest.mark.parametrize('stamp,same_tick', [(math.nextafter(12., 0.), True), (12.-1e-9, False)])
def test_terminal_event_must_match_last_ros_tick(tmp_path, stamp, same_tick):
    write_mission(tmp_path)
    path = tmp_path/'events.json'
    events = json.loads(path.read_text())
    events[-1]['stamp'] = stamp
    path.write_text(json.dumps(events))
    if same_tick:
        assert review.review_mission(tmp_path)[1]
    else:
        with pytest.raises(ValueError, match='종료 사건'):
            review.review_mission(tmp_path)


@pytest.mark.parametrize('stamp,valid', [(math.nextafter(11.6, math.inf), True), (11.6+1e-9, False)])
def test_return_request_must_not_follow_first_return_measurement(tmp_path, stamp, valid):
    write_mission(tmp_path)
    path = tmp_path/'events.json'
    events = json.loads(path.read_text())
    request, = (e for e in events if e.get('action') == 'return_to_takeoff')
    request['stamp'] = stamp
    path.write_text(json.dumps(events))
    summary, ok = review.review_mission(tmp_path)
    assert ok is valid
    assert ('귀환 요청부터 경로 진입 0.000초' in summary) is valid


@pytest.mark.parametrize('reply,stamp,expected,valid', [
    ('accepted',math.nextafter(11.6, 0.),'귀환 수락 응답 확인 0 ms',True),
    ('accepted',math.nextafter(12., math.inf),'귀환 수락 응답 확인 400 ms',True),
    ('accepted',11.6-1e-9,'귀환 응답 기록 불일치',False),
    ('accepted',12.+1e-9,'귀환 응답 기록 불일치',False),
    ('accepted',11.65,'귀환 수락 응답 확인 50 ms',True),
    ('rejected',11.65,'귀환 거절',False),
    ('error',11.65,'귀환 응답 오류',False),
    ('accepted',11.55,'귀환 응답 기록 불일치',False),
    ('accepted',12.1,'귀환 응답 기록 불일치',False),
    ('duplicate',11.65,'귀환 응답 기록 불일치',False),
])
def test_return_response_is_separate_from_return_motion(tmp_path,reply,stamp,expected,valid):
    mission,truth=reference_mission(tmp_path)
    path=mission/'events.json'
    events=json.loads(path.read_text())
    response=dict(action='return_response',stamp=stamp,result=reply if reply!='duplicate' else 'accepted')
    events[-1:-1]=[response]*(2 if reply=='duplicate' else 1)
    path.write_text(json.dumps(events))
    summary,ok=review.review_mission(mission,truth=truth)
    assert expected in summary and ok is valid


@pytest.mark.parametrize('request_case', ['valid', 'early', 'late', 'duplicate', 'missing'])
def test_stop_evidence_survives_emergency_before_return_motion(tmp_path, request_case):
    mission, truth = reference_mission(tmp_path)
    write_mission(mission, 'emergency')
    stream = mission/'telemetry.jsonl'
    rows = list(map(json.loads, stream.read_text().splitlines()))
    for row in rows:
        if row.get('return_stage') == 'returning':
            row['return_stage'] = 'braking'
    stream.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    path = mission/'events.json'
    events = json.loads(path.read_text())
    event, = [e for e in events if e.get('action') == 'return_to_takeoff']
    if request_case == 'missing':
        events.remove(event)
    elif request_case == 'duplicate':
        events.insert(events.index(event), event.copy())
    elif request_case != 'valid':
        event['stamp'] = 11.4 if request_case == 'early' else 12.1
    else:
        events.insert(-1,dict(action='return_response',stamp=11.65,result='accepted'))
    events.insert(-1, dict(action='emergency_local_landing', stamp=11.81,
                           reason='own_or_controller_lost_watchdog_descent',
                           feedback=dict(checked_at=11.81, own=dict(state='stale',age_s=.203),
                                         controller=dict(state='current',age_s=.203))))
    path.write_text(json.dumps(events))
    summary, ok = review.review_mission(mission, truth=truth)
    assert not ok and '귀환 이동 미확인' in summary and '귀환 미완료' in summary
    assert ('귀환 수락 응답 확인 50 ms' in summary) == (request_case == 'valid')
    assert ('귀환 요청 전 정지 유지 확인' in summary) == (request_case == 'valid')
    assert '비상착륙 판단 당시 기체 위치 203 ms 경과' in summary
    assert '제어기 상태 203 ms 경과' not in summary


@pytest.mark.parametrize('defect', ['xy', 'z', 'precision', 'reset', 'request'])
def test_late_position_fault_keeps_first_stop_evidence(tmp_path, defect):
    mission, truth = reference_mission(tmp_path)
    if defect == 'request':
        for series in truth.values():
            series.append(series[-1])
        truth['timestamp'][-1] = 11_600_000
        truth['xy_valid'][-1] = 0
    elif defect == 'reset':
        i = truth['timestamp'].index(11_500_000)
        truth['timestamp'][i] += 4_000
        truth['z_reset_counter'][i:] = [1]*(len(truth['timestamp'])-i)
    elif defect == 'precision':
        truth['x'][-1] = 2**21
    else:
        truth[defect+'_valid'][-1] = 0
    summary, complete = review.review_mission(mission, truth=truth)
    assert '모의 기준 통과' in summary and '모의 출구 정지 확인' in summary
    assert complete is (defect == 'request')
    assert ('귀환 요청 전 정지 유지 확인' if complete else '도달 후 모의 관측 보류') in summary


def test_exit_windows_preserve_ros_nanosecond_boundaries(tmp_path):
    _, truth = reference_mission(tmp_path)
    truth['vx'][truth['timestamp'].index(11_580_000)] = .2
    def position(i):
        return [0.,0.,0.]
    args = position, truth, [0.,0.,0.]
    assert review._post_arrival_hold(*args, 11.5, 11.58) == (.06, .06, True)
    assert review._post_arrival_hold(*args, 11.5, 11.580000001) == (.06, None, False)
    assert review._reference_stop(*args, 11.579999999, 10.) == (0., 0.)
    assert review._reference_stop(*args, 11.58, 10.) == (0., .2)


@pytest.mark.parametrize('defect', ['gap', 'counter', 'before', 'after', 'distance', 'at_limit'])
def test_continuous_stop_checks_across_arrival_and_reports_each_window(tmp_path, defect):
    mission, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(11_500_000)
    if defect == 'gap':
        # 경계 양쪽이 각각 20ms여도 두 표본 사이는 40ms다.
        for values in truth.values():
            del values[i]
    elif defect in ('counter', 'at_limit'):
        truth['timestamp'][i] += 4_000
        if defect == 'counter':
            truth['vxy_reset_counter'][i:] = [1]*(len(truth['timestamp'])-i)
    elif defect == 'distance':
        truth['y'][i+1] += .26
    else:
        truth['v_xy_valid'][i-3 if defect=='before' else i+2] = 0
    summary, complete = review.review_mission(mission, truth=truth)
    assert complete is (defect == 'at_limit')
    assert ('모의 출구 정지 대조 보류' if defect=='before' else '모의 출구 정지 확인') in summary
    if defect in ('gap', 'counter', 'after'):
        assert '도달 후 모의 관측 보류' in summary
    else:
        assert '귀환 요청 전 정지 유지 '+('미충족' if defect=='distance' else '확인') in summary


@pytest.mark.parametrize('defect', ['', 'gap', 'reset', 'invalid', 'nan', 'end_gap', 'same_time'])
def test_after_arrival_dwell_ends_before_request_and_resets_outside_limits(tmp_path, defect):
    _, truth = reference_mission(tmp_path)
    # 10.30~11.58초 중 10.70초의 속력만 정확히 경계에 걸린다.
    t = truth['timestamp']
    truth['vx'][t.index(10_700_000)] = .2
    truth['vy'][t.index(11_500_000)] = float('nan')  # 요청과 같은 시각은 제외
    index = t.index(11_000_000)
    if defect in ('gap', 'end_gap'):
        remove = index if defect == 'gap' else t.index(11_480_000)
        for values in truth.values():
            values.pop(remove)
    if defect == 'reset':truth['vz_reset_counter'][index] = 1
    if defect == 'invalid':truth['v_xy_valid'][index] = 0
    if defect == 'nan':truth['vz'][index] = float('nan')
    request = 10.3 if defect == 'same_time' else 11.5
    result = review._post_arrival_hold(lambda i: [0.,0.,0.], truth, [0.,0.,0.], 10.3, request)
    assert result == (None if defect else (.76, .76, False))


@pytest.mark.parametrize('key,value,result', [
    ('y',9.1,'미충족'), ('z',6.6,'미충족'), ('vz',.2,'미충족'),
    ('v_xy_valid',0,'대조 보류'), ('v_z_valid',0,'대조 보류'),
    ('vz_reset_counter',1,'대조 보류'), ('vx',float('nan'),'대조 보류'),
    ('gap',None,'대조 보류'), ('truncated',None,'대조 보류'),
])
def test_simulated_exit_requires_valid_position_and_speed(tmp_path, key, value, result):
    mission, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(11_000_000)
    if key in ('gap','truncated'):
        cut = slice(i, i+1 if key=='gap' else None)
        for values in truth.values():
            del values[cut]
    else:
        truth[key][i] = value
    label, accepted = review.review_mission(mission, truth=truth)
    assert not accepted and '모의 기준 통과' in label and '모의 출구 정지 '+result in label


@pytest.mark.parametrize('stamp,valid', [
    (10.05-1e-9, False), (10.049999999999999, True), (10.05+1e-9, True),
    (10.07-1e-9, True), (10.069999999999999, False), (10.07+1e-9, False),
])
def test_fixed_wing_crossing_includes_only_first_boundary_at_ros_resolution(stamp, valid):
    _, ok = review._review_reference(None, None, (10., 10.05, 10.07, 10.28), {},
                                     {'stamp': stamp}, 10., 11.5, [], [], None)
    assert ok is valid


@pytest.mark.parametrize('arrival, valid', [(32.02, False), (32.020000001, True)])
def test_recovery_to_arrival_requires_more_than_one_second(arrival, valid):
    _, ok = review._review_reference(None, None, (28., 29., 30., 31.02), {}, {'stamp': 29.5},
                                     20., arrival, [], [], None)
    assert ok is valid


@pytest.mark.parametrize('cycle,valid', [
    ((10., 10.01, 10.07, 10.28), True),
    ((10., 10.06, 10.07, 10.28), False),
    ((10., 10.01, 10.05, 10.28), False),
    ((10., 10.01, 10.07, 11.), False),
    ((10., 10.01, 10.07, 11.6), False),
])
def test_mode_timing_is_separate_from_position_agreement(tmp_path, cycle, valid):
    mission, truth = reference_mission(tmp_path)
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=cycle)
    assert complete is valid
    assert ('천이와 관제 단계 시각 불일치' in summary) is not valid
    assert 'EKF와 모의 기준 판정 불일치' not in summary


@pytest.mark.parametrize('side, expected', [(.297, '통과'), (.312, '미통과'), (None, '대조 보류')])
def test_reference_uses_observed_point_on_plane_and_requires_unique_time(tmp_path, side, expected):
    mission, truth = reference_mission(tmp_path)
    # 앞·뒤 두 표본의 횡위치는 모두 +0.297m지만 면 위의 관측점은 다를 수 있다.
    j = truth['timestamp'].index(10_060_000)
    for col in truth.values():
        col.insert(j, col[j])
    truth['timestamp'][j] = 10_048_000
    truth['y'][j] = 7.
    truth['x'][j] = 100.+(side or .297)
    truth['vx'][j] = 7.
    if side is None:
        truth['y'][j+1] = 7.
    summary, complete = review.review_mission(mission, truth=truth)
    assert complete is (expected == '통과')
    assert '모의 기준 '+expected in summary
    if side is not None:
        assert f'횡 +{side:.3f} m' in summary and '모의 교차 0.048초' in summary
        assert '모의 3축 속력 7.000 m/s' in summary


@pytest.mark.parametrize('start,shift_ns,valid', [
    (9_700_000, 0, True), (9_700_000, 1, False),
    (10_280_000, 0, True), (10_280_000, -1, False),
])
def test_reference_crossing_includes_both_window_edges(tmp_path, start, shift_ns, valid):
    mission, _ = reference_mission(tmp_path)
    gate = json.loads((mission/'plan.json').read_text())['gate']
    points = [(-.1, 0., 2.), (.1, 0., 2.)]
    truth = dict(timestamp=[start, start+20_000])
    hit = review._reference_crossing(points.__getitem__, truth, gate, 9., 10.+shift_ns*1e-9)
    if valid:
        assert hit and hit['passed']
        assert hit['stamp'] == pytest.approx((start+10_000)/1e6)
    else:
        assert hit is None


@pytest.mark.parametrize('lag_us, expected_us', [
    ([0, 0], 10_050_000), ([4_000, 0], 10_048_000), ([4_001, 0], None),
    ([12_000, 12_000], 10_038_000), ([12_001, 12_001], None),
    ([0, -1], None), ([0, 10_060_000], None),
])
def test_crossing_uses_measurement_time_and_rejects_bad_support(tmp_path, lag_us, expected_us):
    mission, _ = reference_mission(tmp_path)
    gate = json.loads((mission/'plan.json').read_text())['gate']
    points = [(-.1, 0., 2.), (.1, 0., 2.)]
    ticks = [10_040_000, 10_060_000]
    truth = dict(timestamp=ticks, timestamp_sample=[t-lag for t, lag in zip(ticks, lag_us)])
    hit = review._reference_crossing(points.__getitem__, truth, gate, 10., 10.05)
    if expected_us is None:
        assert hit is None
    else:
        assert hit['passed'] and hit['stamp'] == expected_us/1e6


@pytest.mark.parametrize('middle,valid', [
    ([(0., 0.), (0., 0.), (-.1, 0.)],False),
    ([(0., 1.85), (-.1, -.25)],False),
    ([(0., .1), (-.1, -.25)],True),
])
def test_reference_crossing_does_not_erase_dwell_or_jump_on_retreat(tmp_path,middle,valid):
    mission, _ = reference_mission(tmp_path)
    gate=json.loads((mission/'plan.json').read_text())['gate']
    points=[(x,y,2.) for x,y in [(-.1,0.),*middle,(.1,.25)]]
    truth=dict(timestamp=[10_000_000+20_000*i for i in range(len(points))])
    hit=review._reference_crossing(points.__getitem__,truth,gate,10.,10.05)
    if valid:
        assert hit and hit['passed']
    else:
        assert hit is None


@pytest.mark.parametrize('fault, label', [
    ('', '관제 최고 15.000'), ('missing', '관제 미확인'), ('gap', '관제 공백'),
    ('exceeded', '관제 초과'), ('exceeded_gap', '관제 초과'), ('truth', '모의 초과'),
    ('lost', '모의 미확인'), ('smaller', '관제 기록 불일치'), ('flag', '관제 기록 불일치'),
    ('time', '관제 기록 불일치'), ('limit', '관제 기록 불일치'),
    ('ulog', '모의 최고 15.000'), ('tail', '모의 미확인'),
    ('initial', '관제 최고 15.000'), ('prelaunch', '관제 기록 불일치'),
    ('conflict', '관제 기록 불일치'), ('matching', '관제 최고 14.500'),
    ('between', '관제 최고 15.000'),
    ('same_tick', '관제 최고 15.000'),
    ('same', '관제 기록 불일치'), ('later', '관제 기록 불일치'), ('unconfirmed', '관제 기록 불일치'),
])
def test_braking_speed_check_preserves_crossing_and_requires_evidence(tmp_path, fault, label):
    mission, truth = reference_mission(tmp_path)
    plan = json.loads((mission/'plan.json').read_text())
    plan['dynamics_validation'] = {'post_gate_reserve': {'speed_m_s': 15.}}
    (mission/'plan.json').write_text(json.dumps(plan))
    report = json.loads((mission/'report.json').read_text())
    events = json.loads((mission/'events.json').read_text())
    at = next(i for i,e in enumerate(events) if e.get('phase') == 'takeoff')
    stamp = {'same_tick': math.nextafter(10., math.inf), 'later': 10.+1e-9}.get(fault, 10.)
    events.insert(at, dict(action='launch', stamp=stamp, success=fault!='unconfirmed'))
    if fault == 'initial':
        rows = [json.loads(line) for line in (mission/'telemetry.jsonl').read_text().splitlines()]
        rows[0]['velocity'][0], rows[1]['velocity'][0] = 16., 12.5  # 교차 속력은 그대로 유지
        (mission/'telemetry.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    (mission/'events.json').write_text(json.dumps(events))
    check = dict(assumed_m_s=15., peak_horizontal_m_s=15., peak_own_stamp=10.06,
                 coverage_gap=False, exceeded=False)
    if fault == 'gap':check.update(coverage_gap=True, exceeded=None)
    if fault.startswith('exceeded'):check.update(peak_horizontal_m_s=16., exceeded=True, coverage_gap=fault.endswith('gap'))
    if fault == 'smaller':check['peak_horizontal_m_s'] = 14.
    if fault == 'flag':check['exceeded'] = 0
    if fault == 'time':check['peak_own_stamp'] = 12.1
    if fault == 'conflict':check['peak_own_stamp'] = 11.5  # 정지 표본
    if fault == 'matching':check.update(peak_own_stamp=10.1, peak_horizontal_m_s=14.5)
    if fault == 'between':check['peak_own_stamp'] = 11.5-1e-9
    if fault == 'prelaunch':check['peak_own_stamp'] = 0.
    if fault == 'same':check['peak_own_stamp'] = 10.
    if fault == 'limit':check['assumed_m_s'] = 35.
    if fault != 'missing':report['braking_speed_check'] = check
    (mission/'report.json').write_text(json.dumps(report))
    for key, col in truth.items():
        col.extend(range(11_600_000, 12_000_001, 20_000) if key=='timestamp' else [col[-1]]*21)
    j = truth['timestamp'].index(10_040_000)
    truth['vx'][j], truth['vy'][j] = 9., (13. if fault=='truth' else 12.)
    truth['vz'][j] = 6.  # 수평 속력에 포함하지 않는다.
    if fault == 'lost':truth['v_xy_valid'][j] = 0
    if fault == 'ulog':
        import numpy as np
        truth = {key:np.asarray(col, dtype=np.uint64 if key=='timestamp' else np.float32)
                 for key,col in truth.items()}
    if fault == 'tail':
        for col in truth.values():
            del col[-10:]
    summary, ok = review.review_mission(mission, truth=truth)
    assert '모의 기준 통과' in summary and '감속 가정 15.000 m/s' in summary
    assert label in summary
    assert ok is (fault in ('', 'ulog', 'initial', 'matching', 'between', 'same_tick'))


@pytest.mark.parametrize('fault', [
    '', 'exact', 'roundoff', 'legacy', 'clock_swap', 'false_zero', 'rewritten_feedback', 'command_time',
    'position', 'velocity', 'acceleration', 'clamped', 'missing',
])
def test_gate_checks_command_and_delayed_feedback_against_progress_clock(tmp_path, fault):
    from jol_perception.observation_path import sample_plan

    tmp_path, truth = reference_mission(tmp_path)
    write_mission(tmp_path, 'curve')
    path = tmp_path/'plan.json'
    plan = json.loads(path.read_text())
    plan.update(target_is_pass_through_gate=True, reference_clock_policy='measured_EKF_path_progress')
    path.write_text(json.dumps(plan))
    path = tmp_path/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    # 측정은 10.0, 10.1초로 고정하고 지령은 최대 40ms 뒤에 보낸다.
    delay = 0. if fault in ('exact', 'roundoff') else .04
    for i, row in enumerate(rows[:2]):
        measured = .9+.15*i
        command = measured+1.5*delay
        row.update(phase='spline_tracking', stamp=row['own_stamp']+delay,
                   reference_time_s=command, trajectory_time_s=measured)
        sample = sample_plan(plan, command)
        for key in ('position', 'velocity', 'acceleration'):
            row['desired_'+key] = sample[key]
        ref = sample_plan(plan, measured)['position']
        row.update(desired_position_at_feedback_stamp=ref, tracking_error_m=math.dist(row['position'], ref))
    row = rows[1]
    if fault == 'roundoff': row['stamp'] = math.nextafter(row['stamp'], 0.)
    if fault == 'legacy':
        for entry in rows:
            if entry.get('phase') != 'autopilot_landing':
                del entry['own_pose_source']
        rows[0]['trajectory_time_s'] = rows[0]['reference_time_s']
    if fault in ('legacy', 'clock_swap', 'rewritten_feedback'):
        row['trajectory_time_s'] = row['reference_time_s']
    if fault in ('false_zero', 'rewritten_feedback'):
        ref = row['position'] if fault == 'false_zero' else row['desired_position']
        row.update(desired_position_at_feedback_stamp=ref, tracking_error_m=math.dist(row['position'], ref))
    if fault == 'command_time': row['reference_time_s'] += .02
    if fault in ('position', 'velocity', 'acceleration'): row['desired_'+fault][1] += .5
    if fault == 'clamped': row['trajectory_time_s'] = plan['duration_s']+1.
    if fault == 'missing': del row['reference_time_s']
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    if fault in ('', 'exact', 'roundoff', 'legacy'):
        summary, complete = review.review_mission(tmp_path, truth=truth)
        assert complete
        if fault == 'legacy':
            assert '관제 주기 지령' not in summary
        else:
            # 모의 교차 시각은 10.05초다. 지연된 명령은 10.04~10.14초를 보간한다.
            fraction = .1 if delay else .5
            a, b = (r['desired_velocity'][0] for r in rows[:2])
            speed = a + fraction*(b-a)
            assert f'관제 주기 지령 {speed:.3f} m/s' in summary
            assert f'모의−관제 {-speed:+.3f} m/s' in summary
            if not fault:
                truth['timestamp_sample'] = [t-10_000 for t in truth['timestamp']]
                corrected, ok = review.review_mission(tmp_path, truth=truth)
                assert ok and '모의 교차 0.040초' in corrected
                assert f'관제 주기 지령 {a:.3f} m/s' in corrected
    else:
        with pytest.raises(ValueError, match='검사면 경로'):
            review.review_mission(tmp_path)


@pytest.mark.parametrize('second_feedback, valid', [(.90, True), (.89, False), (.91, False)])
def test_repeated_measurement_before_first_command_keeps_same_progress(tmp_path, second_feedback, valid):
    from jol_perception.observation_path import sample_plan

    mission, _ = reference_mission(tmp_path)
    write_mission(mission, 'curve')
    plan = json.loads((mission/'plan.json').read_text())
    plan['reference_clock_policy'] = 'measured_EKF_path_progress'
    def tick(stamp, clock, feedback):
        command = sample_plan(plan, clock)
        return dict(phase='spline_tracking', stamp=stamp, own_stamp=10., reference_time_s=clock,
                    trajectory_time_s=feedback, desired_position=command['position'],
                    desired_velocity=command['velocity'], desired_acceleration=command['acceleration'],
                    desired_position_at_feedback_stamp=sample_plan(plan, feedback)['position'])
    rows = [tick(10.04, .96, .9), tick(10.045, .9675, second_feedback)]
    if valid:
        assert review._check_crossing_clock(plan, rows, 10.045)
    else:
        with pytest.raises(ValueError, match='검사면 경로 시각'):
            review._check_crossing_clock(plan, rows, 10.045)


@pytest.mark.parametrize('shift_ns, gap_ns, expected', [
    (0, 100_000_001, 3.), (50_000_000, 100_000_000, 2.5),
    (50_000_000, 100_000_001, None), (-1, 100_000_000, None),
    (100_000_001, 100_000_000, None), (100_000_000, 100_000_000, 4.),
])
def test_command_speed_uses_bracketing_control_ticks(shift_ns, gap_ns, expected):
    ticks = [10_000_000_000, 10_000_000_000+gap_ns]
    commands = [dict(desired_velocity=v) for v in ([0., 0., 3.], [0., 4., 0.])]
    assert review._command_speed((ticks, commands), 10.+shift_ns/1e9) == expected


@pytest.mark.parametrize('fault', [
    '', 'gap', 'late', 'missing', 'measurement_gap', 'after_back',
    'command_before_fw', 'command_after_fw', 'sample_before_fw', 'publication_after_fw',
])
def test_gate_motion_compares_displacements_over_same_interval(fault):
    offsets = [-125, -50, 50, 125] if fault.startswith('command') else [-125, -100, 0, 100, 125]
    ticks = [10_000_000_000+dt*1_000_000 for dt in offsets]
    commands = [dict(desired_velocity=[1., 0., 0.], desired_position=[.003*dt,.004*dt,2.])
                for dt in offsets]
    # 속력을 지령값에서 복사하면 1, 양 끝의 변위를 비교하면 5m/s다.
    if fault == 'gap': ticks[2] += 1
    if fault == 'late': ticks, commands = ticks[2:], commands[2:]
    samples = list(range(9_890_000, 10_110_001, 20_000))
    truth = dict(timestamp=[t+10_000 for t in samples], timestamp_sample=samples)
    if fault == 'missing':
        for values in truth.values(): values.pop()
    if fault == 'measurement_gap': samples[6] += 4_001
    def position(i):
        return [0., 0., 8.*(samples[i]/1e6-10.)]
    start = {'command_before_fw':9.88, 'sample_before_fw':9.9}.get(fault, 9.8)
    end = {'after_back':10.1, 'command_after_fw':10.125, 'publication_after_fw':10.12}.get(fault, 10.2)
    actual = review._crossing_motion(position, truth, (ticks, commands), 10., start, end)
    if fault:
        assert actual is None
    else:
        assert actual == pytest.approx((5., 8.))
        assert review._command_speed((ticks, commands), 10.) == 1.


@pytest.mark.parametrize('gap_ns, fault, available', [
    (50_000_000, '', True), (100_000_000, '', True), (100_000_001, '', False),
    (50_000_000, 'phase', False), (50_000_000, 'velocity', False),
    (50_000_000, 'clock', False), (50_000_000, 'missing', False),
    (50_000_000, 'interrupted', False), (50_000_000, 'later_error', True),
])
def test_sim_crossing_after_ekf_decision_uses_contiguous_commands(tmp_path, gap_ns, fault, available):
    from jol_perception.observation_path import sample_plan

    mission, truth = reference_mission(tmp_path)
    write_mission(mission, 'curve')
    path = mission/'plan.json'
    plan = json.loads(path.read_text())
    plan.update(target_is_pass_through_gate=True, reference_clock_policy='measured_EKF_path_progress')
    path.write_text(json.dumps(plan))
    # 관제는 10.1초에 교차를 판정하지만 모의 위치는 10.12초에 면을 지난다.
    for i, t in enumerate(truth['timestamp']):
        if 10_000_000 <= t < 10_300_000:
            truth['y'][i] = 7.+(t-10_120_000)*1e-5
    path = mission/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    times = [10.1+gap_ns/1e9]
    if fault == 'interrupted':
        times = [10.11, 10.115, 10.15]
    if fault == 'later_error':
        times.append(10.2)
    for i, stamp in enumerate(times, 2):
        rows.insert(i, dict(rows[i], stamp=stamp, own_stamp=stamp, controller_stamp=stamp, fcu_state_stamp=stamp))
    report = mission/'report.json'
    report.write_text(json.dumps(dict(json.loads(report.read_text()), samples=len(rows))))
    for row in rows[:2+len(times)]:
        clock = row['stamp']-9.
        sample = sample_plan(plan, clock)
        row.update(phase='spline_tracking', reference_time_s=clock, trajectory_time_s=clock,
                   desired_position_at_feedback_stamp=sample['position'],
                   tracking_error_m=math.dist(row['position'], sample['position']))
        for key in ('position', 'velocity', 'acceleration'):
            row['desired_'+key] = sample[key]
    if fault == 'phase': rows[2]['phase'] = 'takeoff'
    if fault == 'velocity': rows[2]['desired_velocity'][0] += 1.
    if fault == 'clock': rows[2]['trajectory_time_s'] = 1.
    if fault == 'missing': del rows[2]['desired_acceleration']
    if fault in ('interrupted', 'later_error'): del rows[3]['desired_acceleration']
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    summary, complete = review.review_mission(mission, truth=truth)
    assert complete and '모의 교차 0.120초' in summary
    if available:
        a, b = (row['desired_velocity'][0] for row in rows[1:3])
        speed = a+(b-a)*20_000_000/gap_ns
        assert f'관제 주기 지령 {speed:.3f} m/s' in summary
    else:
        assert '관제 주기 지령 미확인' in summary


@pytest.mark.parametrize('defect', ['', 'reset', 'invalid', 'nonfinite', 'missing'])
def test_reference_speed_interpolates_three_axes_without_changing_position_result(tmp_path, defect):
    mission, truth = reference_mission(tmp_path)
    write_mission(mission, 'curve')
    j = truth['timestamp'].index(10_060_000)
    truth['vx'][j-1], truth['vz'][j] = 6., 8.
    if defect=='reset':truth['vxy_reset_counter'][j] = 1
    if defect=='invalid':truth['v_z_valid'][j-1] = 0
    if defect=='nonfinite':truth['vy'][j] = float('nan')
    if defect=='missing':del truth['vy']
    summary, complete = review.review_mission(mission, truth=truth)
    assert '모의 기준 통과' in summary and '모의 교차 0.050초' in summary
    if not defect:
        assert complete and '모의 3축 속력 5.000 m/s' in summary
        assert '모의−계획 -0.625 m/s' in summary
    else:
        assert '모의 3축 속력 미확인' in summary
        assert '모의−계획' not in summary
        # 전체 속도 열이 없으면 출구 정지도 확인할 수 없다.
        assert complete is (defect!='missing')


@pytest.mark.parametrize('side,expected', [(.20,'+0.100'),(-.20,'-0.100')])
def test_front_transition_lateral_change_uses_mode_times_and_signed_gate_axis(tmp_path, side, expected):
    mission, truth = reference_mission(tmp_path, side)
    truth['x'][truth['timestamp'].index(10_000_000)] = 100.
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.01,10.07,10.28))
    assert complete and f'전방 천이 중 횡변위 {expected} m' in summary


@pytest.mark.parametrize('fault', ['', 'reset', 'invalid', 'missing', 'nan', 'outside'])
def test_front_transition_speed_uses_vector_at_mode_times(tmp_path, fault):
    mission, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(10_000_000)
    truth['vx'][i], truth['vz'][i+1] = 6., 8.
    if fault == 'reset': truth['vxy_reset_counter'][i+1] = 1
    if fault == 'invalid': truth['v_z_valid'][i+1] = 0
    if fault == 'missing': del truth['vz']
    if fault == 'nan': truth['vy'][i] = float('nan')
    if fault == 'outside': truth['v_z_valid'][i-1] = 0
    summary, _ = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.01,10.07,10.28))
    expected = '6.000 → 5.000 m/s' if fault in ('', 'outside') else '미확인'
    assert f'전방 천이 모의 3축 속력 {expected}' in summary
    assert '전방 천이 중 횡변위 +0.000 m' in summary


@pytest.mark.parametrize('axis, bad_value', [
    ('vx', float('nan')), ('vy', float('inf')), ('vz', float('-inf')), ('v_z_valid', 0),
])
def test_invalid_interior_velocity_preserves_independent_crossing(tmp_path, axis, bad_value):
    mission, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(10_020_000)
    truth[axis][i] = bad_value
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.04,10.07,10.28))
    assert complete and '모의 기준 통과' in summary
    assert '전방 천이 모의 3축 속력 미확인' in summary
    assert '모의 3축 속력 0.000 m/s' in summary


@pytest.mark.parametrize('lag, expected', [(1_000, '+0.190 m'), (4_001, '미확인')])
def test_front_lateral_change_uses_measurement_stamps(tmp_path, lag, expected):
    mission, truth = reference_mission(tmp_path, .2)
    i = truth['timestamp'].index(10_000_000)
    truth['x'][i] = 100.
    truth['timestamp_sample'] = truth['timestamp'].copy()
    truth['timestamp_sample'][i] -= lag
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.04,10.07,10.28))
    assert complete and '전방 천이 중 횡변위 '+expected in summary


@pytest.mark.parametrize('gap_us, usable', [(24_000, True), (24_001, False)])
def test_front_speed_requires_continuous_samples_even_at_exact_endpoints(tmp_path, gap_us, usable):
    _, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(10_000_000)
    truth['timestamp'][i+1] = 10_000_000+gap_us
    truth['vy'][i-1] = float('nan')  # 시각이 일치할 때 직전 속도값은 사용하지 않는다.
    truth['vx'][i], truth['vy'][i+2] = 3., 4.
    expected = '3.000 → 4.000 m/s' if usable else '미확인'
    assert review._front_transition_speeds(truth, 10., 10.04) == expected


@pytest.mark.parametrize('lag_us, usable', [(None, True), (4_000, True), (4_001, False), (-1, False)])
def test_front_speed_checks_measurement_gap_with_regular_publications(tmp_path, lag_us, usable):
    _, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(10_000_000)
    truth['vx'][i], truth['vy'][i+2] = 3., 4.
    truth['timestamp_sample'] = truth['timestamp'].copy()
    if lag_us is None:
        truth['timestamp_sample'] = [0]*len(truth['timestamp'])
    else:
        truth['timestamp_sample'][i+1] -= lag_us
    expected = '3.000 → 4.000 m/s' if usable else '미확인'
    assert review._front_transition_speeds(truth, 10., 10.04) == expected


@pytest.mark.parametrize('fault', ['', 'missing_end', 'invalid_next', 'reset_next'])
def test_front_speed_interpolates_on_measurement_clock_at_both_boundaries(tmp_path, fault):
    _, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(10_000_000)
    truth['timestamp_sample'] = truth['timestamp'].copy()
    truth['timestamp_sample'][i] -= 1_000
    truth['timestamp_sample'][i+2] -= 1_000
    truth['vx'][i], truth['vy'][i+2] = 3., 4.
    if fault == 'missing_end':
        for column in truth.values():
            del column[i+3:]
    if fault == 'invalid_next':
        truth['v_xy_valid'][i+3] = 0
    if fault == 'reset_next':
        truth['vxy_reset_counter'][i+3] = 1
    # 두 경계에서 발행된 표본은 1ms 전 값이다. 각 속도 벡터의 20/21만 남는다.
    expected = '미확인' if fault else '2.857 → 3.810 m/s'
    assert review._front_transition_speeds(truth, 10., 10.04) == expected


@pytest.mark.parametrize('event', ['front', 'crossing'])
@pytest.mark.parametrize('counter', ['vxy_reset_counter', 'vz_reset_counter'])
@pytest.mark.parametrize('offset', [-1, 0])
def test_speed_reset_on_exact_event_keeps_independent_position_result(tmp_path, event, counter, offset):
    mission, truth = reference_mission(tmp_path)
    i = truth['timestamp'].index(10_040_000 if event == 'crossing' else 10_000_000)
    if event == 'crossing':
        truth['y'][i] = 7.  # 검사면 위에 측정값이 정확히 한 개 있다.
    truth['vx'][i] = 6.
    first = i + offset
    truth[counter][first:] = [1] * (len(truth['timestamp']) - first)
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.01,10.07,10.28))
    assert complete and '모의 기준 통과' in summary
    if event == 'crossing':
        expected = '6.000 m/s' if offset else '미확인'
        assert '모의 교차 0.040초' in summary and '모의 3축 속력 '+expected in summary
    else:
        expected = '6.000 → 3.000 m/s' if offset else '미확인'
        assert '전방 천이 모의 3축 속력 '+expected in summary


def test_no_interpolation_across_missing_front_transition_position(tmp_path):
    mission, truth = reference_mission(tmp_path)
    i=truth['timestamp'].index(10_020_000)
    for col in truth.values():
        del col[i]
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.01,10.07,10.28))
    assert not complete and '전방 천이 중 횡변위 미확인' in summary
    assert '전방 천이 모의 3축 속력 미확인' in summary


@pytest.mark.parametrize('shift,expected', [
    (.47, '고정익 진입 보고 기준 모의 -7.0 ms, 관제 +40.0 ms'),
    (-.7, '후방 천이 보고 기준 모의 +50.0 ms, 관제 -20.0 ms'),
])
def test_simulated_crossing_outside_fixed_wing_reports_mode_timing(tmp_path, shift, expected):
    mission, truth = reference_mission(tmp_path)
    truth['y'] = [y+shift if 10_000_000<=t<10_300_000 else y
                  for y,t in zip(truth['y'],truth['timestamp'])]
    summary, complete = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.01,10.07,10.28))
    assert not complete and '모의 교차 시각이 고정익 구간 밖' in summary
    assert expected in summary
    assert '모의 기준 통과' in summary


@pytest.fixture
def local_run_paths(tmp_path):
    root = tmp_path/'px4_balloon_autorun'
    mission = root/'mission'
    mission.mkdir(parents=True)
    (root/'balloon.world').touch()
    log = root/'px4_rootfs_step/log/date/test.ulg'
    log.parent.mkdir(parents=True)
    log.touch()
    return log, mission


def test_pairing_requires_exactly_one_local_log_and_its_own_mission(tmp_path, local_run_paths):
    log, mission = local_run_paths
    assert review._same_run([log, mission])
    assert review._same_run([mission, log])
    assert not review._same_run([log, mission, log])
    assert not review._same_run([log, tmp_path/'mission'])
    assert not review._same_run([mission.parent/'foreign.ulg', mission])
    assert not review._same_run([mission])
    (mission.parent/'balloon.world').unlink()
    assert review._same_run([log, mission])
    (log.parent/'another.ulg').touch()
    assert not review._same_run([log, mission])
    assert not review._same_run([mission, log])


@pytest.mark.parametrize('previous, times, expected', [
    (11.8, range(11_600_000, 12_008_000, 8_000), None),
    (11.799999999, range(11_600_000, 12_008_000, 8_000), '8 ms'),
    (11.7, [11_699_000, 11_707_000, 12_001_000], '294 ms (경계에 걸친 간격 포함)'),
    (11.7, [11_701_000, 12_000_000], '미확인'),
    (11.7, [11_700_000, 11_999_999], '미확인'),
])
def test_gap_compares_only_px4_estimate_intervals_covering_logged_poses(tmp_path, previous, times, expected):
    write_mission(tmp_path)
    path = tmp_path/'telemetry.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[-2].update(own_stamp=previous, controller_stamp=previous)
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    standalone, before = review.review_mission(tmp_path)
    summary, after = review.review_mission(tmp_path, px4_times=times)
    assert before == after
    label = '해당 구간 PX4 위치 기록 최대 간격'
    assert label not in standalone
    if expected is None:
        assert label not in summary
    else:
        assert f'{label} {expected}' in summary


@pytest.mark.parametrize('defect, error, span', [
    ('gap', '표본 간격', '9.500~10.100'),
    ('stale', '위치 시각', '9.699~10.000'),
    ('future', '위치 시각', None),
])
def test_px4_interval_context_keeps_the_original_time_error(tmp_path, defect, error, span):
    write_mission(tmp_path, defect)
    with pytest.raises(ValueError, match=error) as caught:
        review.review_mission(tmp_path, px4_times=range(9_000_000, 12_000_000, 8_000))
    if span:
        assert f'{span}초 · 해당 구간 PX4 위치 기록 최대 간격 8 ms' in str(caught.value)
    else:
        assert '해당 구간' not in str(caught.value)


@pytest.mark.parametrize('defect', ['stale','gap'])
@pytest.mark.parametrize('accepted',[True,False])
def test_timing_error_retains_emergency_evidence(tmp_path,defect,accepted):
    write_mission(tmp_path,defect)
    path=tmp_path/'events.json'
    events=json.loads(path.read_text())
    if accepted:
        events.insert(-1,dict(action='return_response',stamp=11.65,result='accepted'))
    events.insert(-1,dict(action='emergency_local_landing',stamp=11.81,
        reason='own_or_controller_lost_watchdog_descent',return_response_pending=not accepted,
        feedback=dict(own=dict(state='stale',age_s=.209),controller=dict(state='current',age_s=.209))))
    path.write_text(json.dumps(events))
    with pytest.raises(ValueError,match='위치 시각|표본 간격') as caught:
        review.review_mission(tmp_path,px4_times=range(9_000_000,12_000_000,8_000))
    detail=str(caught.value)
    assert '비상착륙 판단 당시 기체 위치 209 ms 경과' in detail
    assert ('당시 귀환 응답 대기' in detail) is not accepted
    assert ('귀환 수락 응답 확인 50 ms' in detail) is accepted
    assert '제어기 상태 209' not in detail
    assert 'PX4 위치 기록 최대 간격 8 ms' in detail


def test_paired_cli_checks_ground_truth_in_both_orders(local_run_paths, monkeypatch):
    log_path, mission = local_run_paths
    log = tailsitter_log()
    expected = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(expected['timestamp'])
    expected.update(x=[0.]*n, y=[0.]*n, xy_valid=[1]*n, xy_reset_counter=[0]*n)
    monkeypatch.setattr(review, '_open_ulog', lambda _: log)

    def check(path, *, truth, **kwargs):
        assert path == mission and truth is expected
        assert kwargs['px4_times'] is log.get_dataset('vehicle_local_position').data['timestamp']
        return '모의 기준 판정 불일치', False

    monkeypatch.setattr(review, 'review_mission', check)
    for paths in ((log_path, mission), (mission, log_path)):
        assert review.main(list(map(str, paths))) == 1


def airborne_cycle_log():
    log = tailsitter_log()
    log.get_dataset(review.VTOL_TOPIC).data.update(
        timestamp=[2_100_000, 2_600_000, 2_800_000, 3_200_000, 3_300_000, 3_700_000, 4_400_000, 5_300_000],
        vehicle_vtol_state=[4, 3, 1, 4, 4, 2, 3, 3], fixed_wing_system_failure=[0]*8)
    return log


@pytest.mark.parametrize('complete', [True, False])
def test_paired_cli_distinguishes_mission_evidence_from_log_warnings(
        local_run_paths, monkeypatch, capsys, complete):
    log_path, mission = local_run_paths
    log = airborne_cycle_log()
    xyz = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(xyz['timestamp'])
    xyz.update(x=[0.]*n, y=[0.]*n, xy_valid=[1]*n, xy_reset_counter=[0]*n)
    log.logged_messages.append(SimpleNamespace(timestamp=200,
        message='[logger] Too many subscriptions, failed to add: vehicle_mocap_odometry 0'))
    monkeypatch.setattr(review, '_open_ulog', lambda _: log)
    monkeypatch.setattr(review, 'review_mission', lambda *a, **kw: ('관제 대조', complete))
    assert review.main([str(mission), str(log_path)]) == 1
    output = capsys.readouterr().out
    assert ('모의 임무 단계 충족' if complete else '모의 임무 단계 미충족 또는 근거 부족') in output
    assert 'ULog 경고 있음' in output and 'vehicle_mocap_odometry[0]' in output


def test_hover_alone_cannot_confirm_a_paired_tailsitter_mission(local_run_paths, monkeypatch, capsys):
    log_path, mission = local_run_paths
    monkeypatch.setattr(review, '_open_ulog', lambda _: tailsitter_log())
    monkeypatch.setattr(review, 'review_mission', lambda *a, **kw: ('관제 단독 확인', True))
    assert review.main([str(log_path), str(mission)]) == 1
    output = capsys.readouterr().out
    assert '공중 천이 순서 미확인' in output and '모의 임무 단계 충족' not in output


@pytest.mark.parametrize('defect', ['', 'wrong_order', 'missing_fw', 'ground', 'gap', 'extra_cycle'])
def test_ulog_transition_window_only_counts_one_airborne_cycle(defect):
    log = airborne_cycle_log()
    vtol = log.get_dataset('vtol_vehicle_status').data
    times, states = vtol['timestamp'], vtol['vehicle_vtol_state']
    if defect=='ground':times[2]=2_400_000;times[1]=2_300_000
    if defect=='wrong_order':states[2],states[3]=4,1
    if defect=='missing_fw':states[3:5]=[1,1]
    if defect=='gap':times[6]=4_900_000
    if defect=='extra_cycle':states[-1]=1
    assert review.read_log(log).airborne_cycle == (None if defect else (2.8, 3.2, 3.7, 4.4))


def sample():
    # 시동 2초, 착륙 모드 4초, 착륙 6초, 시동 해제 7초. 두 위치의 영점은 다르다.
    ts = list(range(0, 8_000_001, 20_000))
    height = [float(2_500_000 <= t < 5_000_000) for t in ts]
    def position(offset):
        return dict(timestamp=ts.copy(), z=[offset-h for h in height],
                    z_valid=[1]*len(ts), z_reset_counter=[1]*len(ts))
    return {
        'vehicle_status': dict(timestamp=ts.copy(), arming_state=[2 if 2_000_000 <= t < 7_000_000 else 1 for t in ts],
            nav_state=[18 if 4_000_000 <= t < 7_000_000 else 4 for t in ts], failsafe=[0]*len(ts),
            latest_disarming_reason=[6 if t >= 7_000_000 else 0 for t in ts],
            failure_detector_status=[0]*len(ts), failsafe_and_user_took_over=[0]*len(ts),
            failsafe_defer_state=[0]*len(ts)),
        'vehicle_land_detected': dict(timestamp=ts.copy(), freefall=[0]*len(ts),
                                      landed=[int(t < 2_500_000 or t >= 6_000_000) for t in ts]),
        'vehicle_local_position': dict(position(42.), timestamp_sample=ts.copy()),
        'vehicle_local_position_groundtruth': position(-10.),
    }


def sitl_log(streams, messages=((0, 'landing'),)):
    info = dict(ver_hw='PX4_SITL', metadata_events_sha256=
                '3e07d215b9591c01d9014acff13d780e310b058438b0d7f0423b23bc9fc1f59d')
    return SimpleNamespace(msg_info_dict=info, file_corruption=False, dropouts=[],
        get_dataset=lambda topic: SimpleNamespace(data=streams[topic]),
        logged_messages=[SimpleNamespace(timestamp=7_000_000+dt, message='[commander] Disarmed by '+text)
                         for dt, text in messages])


def tailsitter_log():
    streams = sample()
    status = streams['vehicle_status']
    n = len(status['timestamp'])
    status.update(is_vtol=[1]*n, is_vtol_tailsitter=[1]*n, system_type=[20]*n)
    # 시동 전과 해제 시각 이후의 전환·고정익 표본은 제외한다.
    streams['vtol_vehicle_status'] = dict(timestamp=list(range(1_000_000, 8_000_000, 1_000_000)),
        vehicle_vtol_state=[1, 3, 3, 3, 3, 3, 4], fixed_wing_system_failure=[0]*7)
    log = sitl_log(streams)
    log.initial_parameters = dict(SYS_AUTOSTART=1045, CA_AIRFRAME=4, CA_ROTOR_COUNT=4)
    return log


@pytest.mark.parametrize('defect', ['', 'missing','first_true','lost','late','order','invalid','duplicate'])
def test_only_observed_prearm_ekf_alignment_is_printed(defect,monkeypatch,capsys):
    data=sample()
    flags=dict(timestamp=[500_000,850_000,1_780_000,1_990_000,2_040_000],
               cs_tilt_align=[0,1,1,1,1],cs_yaw_align=[0,0,1,1,1])
    if defect!='missing':data['estimator_status_flags']=flags
    if defect=='first_true':flags['cs_tilt_align'][0]=1
    if defect=='lost':flags['cs_yaw_align'][3]=0
    if defect=='late':flags['cs_yaw_align']=[0,0,0,0,1]
    if defect=='order':flags['cs_tilt_align'],flags['cs_yaw_align']=flags['cs_yaw_align'],flags['cs_tilt_align']
    if defect=='invalid':flags['cs_tilt_align'][2]=2
    if defect=='duplicate':flags['timestamp'][1]=flags['timestamp'][0]
    result=review.read_log(sitl_log(data))
    assert result.warnings==review.read_log(sitl_log(sample())).warnings
    monkeypatch.setattr(review,'load_log',lambda _:result)
    review.main(['alignment.ulg'])
    output=capsys.readouterr().out
    if defect:
        assert 'EKF 정렬 첫 보고' not in output
    else:
        assert 'EKF 정렬 첫 보고' in output and '기울기 0.850초 · 기수 방향 1.780초' in output


def test_hover_has_no_transition_evidence_or_project_identity(monkeypatch, capsys):
    log = tailsitter_log()
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['hover.ulg']) == 0
    output = capsys.readouterr().out
    assert '4로터 테일시터 근거 확인' in output and '호버 표본만' in output
    assert '천이 미검증' in output and '고정익 표본' not in output and 'STL' not in output
    assert '프로젝트 기체' in output and '귀환 여부' in output
    assert '모델 출처 미확인' in next(line for line in output.splitlines() if 'hover.ulg' in line)
    assert '정지비행 별도 확인' in output and '착륙 모드 직전 5초 기준 고도폭 미확인' in output
    assert '시동 지면 대비 최고 고도 1.000 m' in output
    assert '비행 중 최대 수평 반경 미확인' in output
    assert '수평 이격 미확인' in output and '고도·해제만 대조' in output


@pytest.mark.parametrize('missing', [None, 'vehicle_command', 'param3', 'truncated', 'reversed'])
def test_sitl_landing_requests_are_counted_separately_from_mode_entry(monkeypatch, capsys, missing):
    streams = sample()
    commands = dict(timestamp=[1_000_000, 3_990_000, 4_000_000, 4_010_000, 4_010_000, 4_010_000, 7_000_000],
                    command=[176, 176, 176, 176, 400, 176, 176],
                    param2=[4, 4, 4, 4, 4, 6, 4], param3=[6, 6, 6, 6, 6, 6, 6])
    if missing != 'vehicle_command':
        if missing == 'truncated':
            commands['command'].pop()
        elif missing == 'reversed':
            commands['timestamp'][3] = 3_999_000
        elif missing:
            del commands[missing]
        streams['vehicle_command'] = commands
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(sitl_log(streams)))
    assert review.main(['landing.ulg']) == 1  # This fixture lacks airframe identity.
    out = capsys.readouterr().out
    label = ('자동 착륙 요청 미확인' if missing else
             '자동 착륙 요청 3건 · 모드 진입 후 1건 · 진입 보고와 같은 시각 1건(선후 미확인)')
    assert label in out


def test_vertical_mode_does_not_prove_the_aircraft_held_height():
    streams = sample()
    # Insert four seconds in flight. The last five seconds before landing include a climb.
    for topic, data in streams.items():
        for name, values in data.items():
            if name in ('timestamp', 'timestamp_sample'):
                data[name] = list(range(0, 12_000_001, 20_000))
            else:
                values[185:185] = [values[185]]*200
    for name in ('vehicle_local_position_groundtruth', 'vehicle_local_position'):
        heights = streams[name]['z']
        heights[150] -= 3.25
        heights[149] -= 5.0  # outside the five-second window
    result = review.analyze(streams)
    assert result.preland_span_m == pytest.approx(3.25)
    assert result.peak_height_m == pytest.approx(6.)


def test_peak_height_uses_truth_and_excludes_disarm_sample():
    streams = sample()
    truth = streams['vehicle_local_position_groundtruth']
    truth['z'][truth['timestamp'].index(4_200_000)] -= 7.
    truth['z'][truth['timestamp'].index(7_000_000)] -= 90.
    assert review.analyze(streams).peak_height_m == pytest.approx(8.)


def test_ground_error_starts_at_truth_near_ground_before_landed_and_stops_at_disarm():
    streams = sample()
    pos = streams['vehicle_local_position']
    for stamp, bias in [(4_980_000, .45), (5_000_000, .12), (5_900_000, .08), (7_000_000, .9)]:
        pos['z'][pos['timestamp'].index(stamp)] += bias
    result = review.analyze(streams)
    assert result.error_m == pytest.approx(.45)
    assert result.ground_error_m == pytest.approx(.12)


@pytest.mark.parametrize('fault', [None, 'missing', 'reset', 'invalid', 'nan'])
def test_ground_speed_uses_only_valid_armed_horizontal_samples(monkeypatch, capsys, fault):
    log = tailsitter_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(truth['timestamp'])
    truth.update(vx=[0.]*n, vy=[0.]*n, vz=[90.]*n, v_xy_valid=[1]*n, vxy_reset_counter=[0]*n)
    truth['vx'][99] = truth['vx'][350] = 100.
    truth['vx'][150], truth['vy'][150] = -3., 4.
    if fault == 'missing':del truth['vy']
    if fault == 'reset':truth['vxy_reset_counter'][240] = 1
    if fault == 'invalid':truth['v_xy_valid'][240] = 0
    if fault == 'nan':truth['vy'][240] = float('nan')
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['speed.ulg']) == 0
    output = capsys.readouterr().out
    assert '모의 기준 최고 수평속도 ' + ('미확인' if fault else '5.000 m/s') in output


@pytest.mark.parametrize('observed', [False, True])
def test_incomplete_record_distinguishes_land_mode_from_missing_disarm(observed):
    streams = sample()
    status = streams['vehicle_status']
    status['arming_state'][350:] = [2]*51
    if not observed:
        status['nav_state'] = [4]*len(status['timestamp'])
    with pytest.raises(ValueError) as error:
        review.analyze(streams)
    assert '시동 해제 표본 없음' in str(error.value)
    assert ('자동 착륙 모드 표본 있음' if observed else '자동 착륙 모드 표본 없음') in str(error.value)


def test_missing_disarm_keeps_observed_faults_without_reusing_disarm_reason(monkeypatch, capsys):
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status['arming_state'][350:] = [2]*51
    status['latest_disarming_reason'][-1] = 8
    status['nav_state'][99] = review.NAV_TERMINATION
    status['failsafe'][-1] = 1
    status['failure_detector_status'][330] = 32
    log.get_dataset('vehicle_land_detected').data['freefall'][331] = 1
    log.get_dataset('vtol_vehicle_status').data['fixed_wing_system_failure'][-1] = 1
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['incomplete.ulg']) == 2
    text = capsys.readouterr().out
    for label in ('시동 해제 표본 없음', '자동 착륙 모드 표본 있음', '자유낙하 신호',
                  '비상 상태', '고장 감지 신호', '고정익 계통 이상 신호'):
        assert label in text
    assert '강제 해제' not in text and '비행 종료 모드' not in text


@pytest.mark.parametrize('failure,reason', [('nav', '연속 자동 착륙'), ('position', '위치 원자료'),
                                            ('deferred', 'failsafe_defer_state')])
def test_inconclusive_landing_keeps_observed_warnings(monkeypatch, capsys, failure, reason):
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status['latest_disarming_reason'][350] = 8
    status['failsafe'][210] = 1
    log.get_dataset('vehicle_land_detected').data['freefall'][140] = 1
    if failure == 'nav':
        status['nav_state'][347] = review.NAV_TERMINATION
    elif failure == 'position':
        log.get_dataset('vehicle_local_position').data['timestamp_sample'][317] = 0
    else:
        status['failsafe_defer_state'][347] = 3
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['inconclusive.ulg']) == 2
    text = capsys.readouterr().out
    for label in ('판정 불가', reason, '자유낙하 신호', '비상 상태', '강제 해제'):
        assert label in text


@pytest.mark.parametrize('topic', review.TOPICS[:2])
@pytest.mark.parametrize('index,stamp', [(0, 0), (-1, 15_000_000)])
def test_status_and_land_coverage_ignore_gaps_outside_flight(topic, index, stamp):
    data = sample()
    # 시동 전 지면 표본과 해제 시각은 그대로 두고 기록의 양 끝에만 공백을 둔다.
    for stream in data.values():
        for key in ('timestamp', 'timestamp_sample'):
            if key in stream:
                stream[key] = [t+3_000_000 for t in stream[key]]
    data[topic]['timestamp'][index] = stamp
    assert not review.read_log(sitl_log(data, messages=((3_000_000, 'landing'),))).warnings


@pytest.mark.parametrize('topic,gap', [('vehicle_status', slice(103, 170)),
                                       ('vehicle_status', slice(20, 100)),
                                       ('vehicle_land_detected', slice(103, 218)),
                                       ('vehicle_land_detected', slice(42, 154))])
def test_status_and_land_gaps_during_flight_are_rejected(topic, gap):
    data = sample()
    for values in data[topic].values():
        del values[gap]
    with pytest.raises(ValueError, match='표본 공백'):
        review.analyze(data)


@pytest.mark.parametrize('system_type,label', [(None, '미확인'), (0, '미확인'), (19, '불일치')])
def test_cli_warns_about_missing_or_conflicting_type_even_with_clean_landing(
        monkeypatch, capsys, system_type, label):
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    if system_type is None:
        del status['system_type']
    else:
        status['system_type'][200] = system_type
    result = review.read_log(log)
    assert result.airframe == label and not result.warnings
    monkeypatch.setattr(review, 'load_log', lambda _: result)
    assert review.main(['unverified.ulg']) == 1
    output = capsys.readouterr().out
    assert f'4로터 테일시터 근거 {label}' in output and '최대 고도 차이 0.000 m' in output
    assert '기록 대조 완료' not in output


def test_different_or_unknown_aircraft_does_not_erase_landing_comparison():
    log = tailsitter_log()
    del log.initial_parameters['CA_ROTOR_COUNT']
    assert review.read_log(log).airframe == '미확인'
    log.initial_parameters['CA_ROTOR_COUNT'] = 2
    result = review.read_log(log)
    assert result.airframe == '불일치' and result.error_m == 0. and result.disarmed_s == 3.
    log.initial_parameters['CA_ROTOR_COUNT'] = 4
    log.get_dataset('vehicle_status').data['is_vtol_tailsitter'][200] = 0
    assert review.read_log(log).airframe == '불일치'
    result = review.read_log(sitl_log(sample()))
    assert result.airframe == '미확인' and '천이 미검증' in result.vtol


def test_only_matching_observations_during_arming_support_the_initial_profile():
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status['is_vtol'][99] = status['is_vtol'][350] = 0
    log.changed_parameters = [(7_000_000, 'CA_ROTOR_COUNT', 2)]
    assert review.read_log(log).airframe == '확인'
    log.changed_parameters = [(6_999_999, 'CA_ROTOR_COUNT', 2)]
    assert review.read_log(log).airframe == '불일치'
    log.changed_parameters = []
    del status['is_vtol']
    assert review.read_log(log).airframe == '미확인'


@pytest.mark.parametrize('field,value', [('MAV_TYPE', 19), ('VT_TYPE', 2)])
def test_explicit_inconsistent_type_overrides_matching_rotor_count(field, value):
    log = tailsitter_log()
    log.initial_parameters[field] = value
    assert review.read_log(log).airframe == '불일치'


def test_in_flight_system_type_must_match_quadtailsitter():
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status['system_type'][99] = status['system_type'][350] = 19
    assert review.read_log(log).airframe == '확인'
    status['system_type'][100] = 19
    assert review.read_log(log).airframe == '불일치'
    status['system_type'][100] = 0
    assert review.read_log(log).airframe == '미확인'


@pytest.mark.parametrize('field,default,value,label', [
    ('in_transition_mode', 0, 1, '천이'), ('in_transition_to_fw', 0, 1, '천이'),
    ('vehicle_type', 1, 2, '고정익'),
])
def test_vehicle_status_can_rule_out_hover_only(field, default, value, label):
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status[field] = [default]*len(status['timestamp'])
    status[field][99] = status[field][350] = value
    assert '호버 표본만' in review.read_log(log).vtol
    status[field][349] = value
    result = review.read_log(log)
    assert result.airframe == '확인'
    assert '호버 표본만' not in result.vtol and '천이 미검증' in result.vtol
    assert f'기체 상태의 {label} 표본' in result.vtol


def test_fixed_wing_status_survives_sparse_transition_samples():
    log = tailsitter_log()
    log.get_dataset('vtol_vehicle_status').data['vehicle_vtol_state'][2] = 1
    status = log.get_dataset('vehicle_status').data
    status['vehicle_type'] = [1]*len(status['timestamp'])
    status['vehicle_type'][249] = 2
    result = review.read_log(log)
    assert '전방 천이 표본' in result.vtol and '기체 상태의 고정익 표본' in result.vtol
    assert '미관측' not in result.vtol and '성공' not in result.vtol


def test_disarmed_status_never_counts_as_hover_or_landing(monkeypatch, capsys):
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status['arming_state'] = [1]*len(status['timestamp'])
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['ground.ulg']) == 2
    assert '판정 불가' in capsys.readouterr().out


def test_invalid_optional_mode_times_do_not_invalidate_the_landing():
    log = tailsitter_log()
    log.get_dataset('vtol_vehicle_status').data['timestamp'][2] = 0
    result = review.read_log(log)
    assert result.error_m == 0. and '표본 미확인' in result.vtol
    assert '고정익 계통 상태 미확인' in result.warnings


@pytest.mark.parametrize('damage', ['reversed', 'missing', 'short'])
def test_bad_vtol_timing_must_not_silence_a_recorded_failure(damage):
    log = tailsitter_log()
    vtol = log.get_dataset('vtol_vehicle_status').data
    vtol['fixed_wing_system_failure'][3] = 1
    if damage == 'reversed':
        vtol['timestamp'][2] = 0
    elif damage == 'missing':
        del vtol['timestamp']
    else:
        vtol['fixed_wing_system_failure'].pop()
    result = review.read_log(log)
    assert result.error_m == 0.
    assert '고정익 계통 이상 신호' in result.warnings and '구간 미확인' in result.warnings


@pytest.mark.parametrize('values,labels', [
    ([3, 1, 4, 2, 3], ('전방 천이', '후방 천이', '고정익 표본')),
    ([3, 1, 3, 3, 3], ('전방 천이', '고정익 미관측')),
    ([3, 3, 4, 3, 3], ('천이 미검증', '고정익 표본')),
    ([0, 3, 3, 3, 3], ('미확인', '천이 미검증')),
])
def test_mode_samples_are_not_proof_of_success(values, labels):
    log = tailsitter_log()
    log.get_dataset('vtol_vehicle_status').data['vehicle_vtol_state'][1:6] = values
    result = review.read_log(log)
    assert all(label in result.vtol for label in labels)
    assert '성공' not in result.vtol


def test_vtol_failure_is_separate_from_which_modes_were_seen():
    log = tailsitter_log()
    status = log.get_dataset('vtol_vehicle_status').data
    status['fixed_wing_system_failure'][0] = 1
    assert not review.read_log(log).warnings
    status['fixed_wing_system_failure'][3] = 1
    assert '고정익 계통 이상' in review.read_log(log).warnings


def test_logger_capacity_message_survives_even_if_required_land_topics_are_complete():
    log = tailsitter_log()
    unrelated = 'Too many subscriptions, failed to add: obstacle_distance 0'
    log.logged_messages.append(SimpleNamespace(timestamp=100, message='[other] '+unrelated))
    assert not review.read_log(log).warnings
    for topic in ('obstacle_distance', 'vehicle_mocap_odometry'):
        log.logged_messages.append(SimpleNamespace(timestamp=200,
            message='[logger] Too many subscriptions, failed to add: '+topic+' 0'))
    result = review.read_log(log)
    assert result.landed_s == 2. and result.disarmed_s == 3.
    assert result.warnings.count('기록기 구독 한도') == 1


@pytest.mark.parametrize('corrupt', [True, False])
def test_unusable_log_still_reports_logger_messages(corrupt):
    log = tailsitter_log()
    log.file_corruption = corrupt
    log.dropouts = [] if corrupt else [object()]
    log.logged_messages.append(SimpleNamespace(timestamp=200,
        message='[logger] Too many subscriptions, failed to add: obstacle_distance 0'))
    with pytest.raises(ValueError, match=r'로그 손상 또는 누락 표식.*obstacle_distance\[0\]'):
        review.read_log(log)


def test_sitl_poll_timeout_survives_other_warnings_without_claiming_data_loss():
    log = tailsitter_log()
    log.logged_messages.append(SimpleNamespace(timestamp=150, message='[other] poll timeout 0, 22'))
    assert not review.read_log(log).warnings
    log.logged_messages.append(SimpleNamespace(timestamp=200,
        message='[logger] Too many subscriptions, failed to add: obstacle_distance 0'))
    for t in (2_501_000, 2_613_000):
        log.logged_messages.append(SimpleNamespace(timestamp=t, message='[simulator_mavlink] poll timeout 0, 22'))
    result = review.read_log(log)
    assert result.landed_s == 2. and result.disarmed_s == 3.
    assert '기록기 구독 한도' in result.warnings
    assert 'SITL 통신 대기 시간 초과 2건 · 첫 기록 모의 시각 2.501초' in result.warnings
    assert '자료 누락' not in result.warnings


def transition_log():
    log = tailsitter_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    vtol['vehicle_vtol_state'][1:6] = [3, 1, 4, 2, 3]
    vtol['timestamp'] = [1_000_000, 2_000_000, 2_500_000, 2_600_000, 2_700_000, 3_700_000, 7_000_000]
    for key, rise in [('vehicle_local_position_groundtruth', 2.), ('vehicle_local_position', 1.8)]:
        pos = log.get_dataset(key).data
        pos['z'][pos['timestamp'].index(3_800_000)] -= rise
        pos['z'][pos['timestamp'].index(2_680_000)] -= 12.
    # The first and last rows are outside the half-open transition interval.
    allocator = dict(timestamp=list(range(2_500_000, 3_700_001, 200_000)),
                     thrust_setpoint_achieved=[0, 0, 0, 1, 1, 1, 0])
    allocator['unallocated_thrust[0]'] = [0.]*7
    allocator['unallocated_thrust[1]'] = [0.]*7
    allocator['unallocated_thrust[2]'] = [.3, .1, -.02, 0., 0., 0., .4]
    for i in range(4):
        allocator[f'actuator_saturation[{i}]'] = [0]*7
    allocator['actuator_saturation[3]'] = [-2, -2, 0, -2, 0, 0, -2]
    allocator['actuator_saturation[4]'] = [-2]*7  # unused channel
    original = log.get_dataset
    log.get_dataset = lambda key: SimpleNamespace(data=allocator) if key == 'control_allocator_status' else original(key)
    return log, allocator


@pytest.mark.parametrize('case,expected', [
    ('dense', '모터 명령 첫 50ms 5행 · NaN 2행 · 마지막 +8ms · 이후 4채널 유한 +12ms'),
    ('sparse', '모터 명령 첫 50ms 1행 · NaN 1행 · 마지막 +0ms · 이후 4채널 유한 미확인'),
    ('outside', '모터 명령 첫 50ms 0행'),
    ('unused', '모터 명령 첫 50ms 5행 · NaN 0행'),
    ('missing', '모터 명령 미확인'),
    ('inf', '모터 명령 미확인'),
    ('reversed', '모터 명령 미확인'),
])
def test_motor_commands_use_publication_time_and_only_the_four_rotors(case, expected):
    log, _ = transition_log()
    status = log.get_dataset('vehicle_status').data
    status['in_transition_mode'] = [int(2_720_000 <= t < 3_700_000) for t in status['timestamp']]
    status['in_transition_to_fw'] = [0]*len(status['timestamp'])
    offsets = [-4, 0, 4, 8, 12, 48, 50]
    if case == 'sparse':
        offsets = [-100, 0, 100]
    elif case == 'outside':
        offsets = [-50, 50]
    elif case == 'reversed':
        offsets[3] = 2
    commands = dict(timestamp=[2_700_000+dt*1000 for dt in offsets], timestamp_sample=[1]*len(offsets))
    for channel in range(5):
        commands[f'control[{channel}]'] = [
            math.nan if channel == 4 or case != 'unused' and channel in (2, 3) and dt in (-4, 0, 8, 50)
            else 0. for dt in offsets]
    if case == 'missing':
        del commands['control[1]']
    if case == 'inf':
        commands['control[1]'][1] = math.inf
    original = log.get_dataset
    log.get_dataset = lambda key: SimpleNamespace(data=commands) if key == 'actuator_motors' else original(key)
    result = review.read_log(log)
    assert expected in result.back_transition
    assert 'FC 후방 천이 첫 표본 +20ms' in result.back_transition
    if case in ('dense', 'unused', 'sparse'):
        hits = int(case == 'dense')
        assert f'직전 고정익 NaN {hits}/1행 · 진입 50ms부터 복귀 전 NaN {hits}/1행' in result.back_transition
    assert '후방 천이 추력 배분 불일치' in result.warnings
    assert result.disarmed_s == 3.


def test_sparse_motor_sample_does_not_indicate_coverage_at_mode_change():
    data = sample()
    status = data['vehicle_status']
    status['in_transition_mode'] = [1]*len(status['timestamp'])
    status['in_transition_to_fw'] = [1]*len(status['timestamp'])
    data['actuator_motors'] = dict(timestamp=[2_699_999, 2_748_000, 2_750_000],
                                   **{f'control[{i}]': [math.nan, 0., math.nan] for i in range(4)})
    detail = review._motor_entry(data, 2_700_000, 3_700_000)
    assert 'FC 후방 천이 첫 표본 미확인' in detail
    assert '첫 50ms 1행 · NaN 0행 · 첫 명령 표본 +48ms' in detail
    assert '마지막' not in detail
    assert '첫 50ms 0행' in review._motor_entry(data, 2_700_000, 2_748_000)


@pytest.mark.parametrize('fault', ['none', 'before', 'early', 'later', 'unknown_fw'])
def test_motor_windows_exclude_adjacent_modes_and_keep_independent_counts(fault):
    data = sample()
    motors = dict(timestamp=[99, 100, 149, 150, 50_149, 50_150, 60_000, 60_001])
    for i in range(4):
        motors[f'control[{i}]'] = [math.nan, 0., 0., math.nan, 0., 0., math.nan, math.nan]
    if fault in ('before', 'early', 'later'):
        motors['control[1]'][{'before': 2, 'early': 3, 'later': 5}[fault]] = math.inf
    data['actuator_motors'] = motors
    text = review._motor_entry(data, 150, 60_001, fw_start=None if fault == 'unknown_fw' else 100)
    assert '직전 고정익 ' + ('미확인' if fault in ('before', 'unknown_fw') else 'NaN 0/2행') in text
    assert '모터 명령 ' + ('미확인' if fault == 'early' else '첫 50ms 2행 · NaN 1행') in text
    assert '진입 50ms부터 복귀 전 ' + ('미확인' if fault == 'later' else 'NaN 1/2행') in text
    assert '진입 50ms부터 복귀 전 표본 없음' in review._motor_entry(data, 150, 50_150)


@pytest.mark.parametrize('fault', ['', 'overshoot', 'exact_gap', 'missing_start', 'gap', 'missing_tail',
                                   'truth_gap', 'between_plan_samples'])
def test_climb_does_not_imply_positive_altitude_error(fault):
    # 모의 고도는 1m에서 2m로 회복하지만 기준 고도 2.1m보다 계속 낮다.
    times = list(range(1_000_000, 10_000_001, 20_000))
    def position(i):
        return [0., 0., min(2., times[i]/1e6)]
    samples = [(i/100, 2.1) for i in range(101, 1000, 10)]
    if fault=='overshoot':samples[-1]=(samples[-1][0], 1.8)
    if fault=='exact_gap':del samples[1::2]
    if fault=='missing_start':del samples[:4]
    if fault=='gap':del samples[3:6]
    if fault=='missing_tail':del samples[-4:]
    if fault=='truth_gap':times.remove(1_200_000)
    if fault=='between_plan_samples':times.remove(1_140_000)
    heights = {}
    window = review._back_altitude_window(1., 2.)
    for stamp, height in samples:
        review._record_height(heights, window, round(stamp*1e9), height)
    actual = review._back_altitude_error(position, {'timestamp': times}, heights, 1., 2., 10.)
    if fault in ('', 'overshoot', 'exact_gap'):
        maximum = .2 if fault=='overshoot' else -.1
        assert actual == pytest.approx((-1.09, maximum, -.990, 7.910 if fault=='overshoot' else .010))
    else:
        assert actual is None


@pytest.mark.parametrize('fault', ['', 'reset', 'missing', 'duplicate', 'early', 'late',
                                   'delayed_repeat', 'delayed_conflict', 'curve_ok',
                                   'curve_missing_time', 'curve_wrong_time', 'curve_wrong_height'])
def test_altitude_error_includes_hold_after_early_arrival(tmp_path, fault):
    mission, truth = reference_mission(tmp_path)
    # 11.5초에 도착하고 18.28초에 고도 비교가 끝난다. 귀환은 18.6초에 요청한다.
    path = mission/'telemetry.jsonl'
    rows = list(map(json.loads, path.read_text().splitlines()))
    for row in rows[-3:]:
        for key in ('stamp', 'own_stamp', 'controller_stamp', 'fcu_state_stamp'):
            row[key] += 7.
    rows[1].update(phase='spline_tracking', desired_position_at_feedback_stamp=rows[1]['position'],
                   tracking_error_m=0.)
    rows[-3:-3] = [dict(rows[-4], stamp=t, own_stamp=t, controller_stamp=t, fcu_state_stamp=t)
                   for t in (i/10 for i in range(117, 186, 2))]
    if fault.startswith('curve_'):
        from jol_perception.observation_path import MODEL
        plan_file = mission/'plan.json'
        plan = json.loads(plan_file.read_text())
        segment = dict(start_time_s=0., duration_s=2., phase='spline_tracking',
                       control_points=[rows[1]['position'], [1., 0., 1.], [1.5, 0., 1.], plan['goal']])
        plan.update(model=MODEL, segments=[segment])
        plan_file.write_text(json.dumps(plan))
        rows[1].update(trajectory_time_s=0., reference_time_s=.1)
        for row in rows[2:-3]:
            row['trajectory_time_s'] = 2.
        if fault == 'curve_missing_time':
            del rows[3]['trajectory_time_s']
        elif fault == 'curve_wrong_time':
            rows[3]['trajectory_time_s'] = 1.
        elif fault == 'curve_wrong_height':
            rows[3].update(desired_position_at_feedback_stamp=[1.8, .08, 2.98], tracking_error_m=1.)
    if fault.startswith('delayed_'):
        # 같은 18.1초 측정값이 210ms 뒤에 다시 기록된다.
        index = next(i for i, row in enumerate(rows) if row['own_stamp'] == 18.1)
        repeat = dict(rows[index], stamp=18.31)
        if fault == 'delayed_conflict':
            repeat.update(desired_position_at_feedback_stamp=[1.8, .08, 2.98], tracking_error_m=1.)
        rows[index+1]['stamp'] = 18.32
        rows.insert(index+1, repeat)
    path.write_text('\n'.join(map(json.dumps, rows)))
    report = mission/'report.json'
    report.write_text(json.dumps(dict(json.loads(report.read_text()), samples=len(rows),
                                      controller_stamp=19., fcu_state_stamp=18.9)))
    events = mission/'events.json'
    data = json.loads(events.read_text())
    for event in data[-2:]:
        event['stamp'] += 7.
    if fault == 'missing':
        del data[-2]
    elif fault == 'duplicate':
        data.insert(-1, data[-2].copy())
    elif fault in ('early', 'late'):
        data[-2]['stamp'] = 11.4 if fault == 'early' else 19.1
    events.write_text(json.dumps(data))
    extra = list(range(11_600_000, 18_600_000, 20_000))
    for key, values in truth.items():
        values.extend(extra if key == 'timestamp' else [values[-1]]*len(extra))
    i = truth['timestamp'].index(18_100_000)
    truth['z'][i] -= .15
    if fault == 'reset':
        truth['z_reset_counter'][i:] = [1]*(len(truth['timestamp'])-i)
    text, _ = review.review_mission(mission, truth=truth, airborne_cycle=(10.,10.01,10.07,10.28))
    assert '모의 기준 통과' in text
    valid = fault in ('', 'delayed_repeat', 'curve_ok')
    assert ('모의−계획 고도 +0.000~+0.150 m' if valid else '모의−계획 고도 대조 보류') in text
    if valid:
        assert '최소·최대 시각(복귀 기준) +0.020초 / +7.820초' in text


@pytest.mark.parametrize('elapsed,progress,expected', [
    (-.1, False, None), (0., True, 1.), (2., True, 2.),
    (2.1, True, None), (2.1, False, 2.),
])
def test_invalid_clock_cannot_pass_by_clamping_to_curve_endpoint(elapsed, progress, expected):
    from jol_perception.observation_path import MODEL
    plan = dict(model=MODEL, frame_id='world', duration_s=2., segments=[
        dict(start_time_s=0., duration_s=2., phase='spline_tracking',
             control_points=[[0., 0., z] for z in (1., 1., 2., 2.)])])
    if progress:
        plan['reference_clock_policy'] = 'measured_EKF_path_progress'
    heights = {}
    review._record_height(heights, range(10), 1, 1. if elapsed <= 0. else 2.,
                          plan=plan, trajectory_time=elapsed)
    assert heights == {1: expected}


@pytest.mark.parametrize('duplicate', [None, 2., 3.])
def test_altitude_limits_use_unique_instants_and_exclude_end(duplicate):
    # 30.001 + 8.0과 38.001은 같은 마이크로초지만 초 단위 실수 비교가 다르다.
    times = list(range(29_001_000, 38_001_001, 20_000))
    samples = [(t/1e6, 2.) for t in times[::10]]
    samples[-1] = (38.001, 8.)
    if duplicate is not None:
        samples.insert(2, (samples[1][0], duplicate))
    heights = {}
    window = review._back_altitude_window(29.001, 30.001)
    for stamp, height in samples:
        review._record_height(heights, window, round(stamp*1e9), height)
    assert list(heights) == [t*1000 for t in times[:-1:10]]
    result = review._back_altitude_error(lambda _: [0.,0.,2.], {'timestamp': times}, heights, 29.001, 30.001, 38.001)
    assert result == (None if duplicate == 3. else (0., 0., -1., -1.))


def test_back_altitude_boundaries_keep_ros_nanoseconds():
    window = review._back_altitude_window(29.001, 30.001)
    heights = {}
    for ns in (-1, 0, 1, 8_999_999_999, 9_000_000_000):
        review._record_height(heights, window, 29_001_000_000 + ns, ns)
    assert list(heights.values()) == [0, 1, 8_999_999_999]


@pytest.mark.parametrize('cutoff, valid', [(None, True), (9.999, False), (10., True)])
def test_altitude_uses_measurement_time_but_honours_publication_cutoff(cutoff, valid):
    times = list(range(1_000_000, 10_000_001, 20_000))
    truth = dict(timestamp=times, timestamp_sample=[t-1_000 for t in times])
    heights = {t*1000: t/1e6 for t in range(1_000_000, 10_000_000, 100_000)}
    heights[9_999_000_000] = 9.999
    def position(i):
        return [0., 0., truth['timestamp_sample'][i]/1e6]
    actual = review._back_altitude_error(position, truth, heights, 1., 2., 10., request=cutoff)
    if valid:
        assert actual[:2] == pytest.approx((0., 0.))
    else:
        assert actual is None


@pytest.mark.parametrize('return_time, valid', [(9.995, False), (10., True), (None, True)])
def test_back_altitude_never_interpolates_through_return_request(return_time, valid):
    times = list(range(1_000_000, 10_000_001, 20_000))
    truth = dict(timestamp=times)
    for key in ('x','y','z','xy_reset_counter','z_reset_counter','xy_valid','z_valid'):
        truth[key] = [int(key.endswith('valid'))]*len(times)
    heights = {}
    window = review._back_altitude_window(1., 2.)
    for t in range(109, 1000, 10):
        review._record_height(heights, window, t*10_000_000, 1.)
    # 마지막 9.99초 위치는 9.98초와 10.00초 표본이 모두 있어야 한다.
    result = review._back_altitude_error(lambda _: [0.,0.,2.], truth, heights, 1., 2., 9.98,
                                         request=return_time)
    assert (result is not None) is valid


@pytest.mark.parametrize('gap', [1_100_000, 1_100_001, None])
def test_recovery_mode_gap_limits_height_and_climb_even_if_hover_returns(gap):
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    continuation = [] if gap is None else [3_700_000+gap, 5_800_000, 6_800_000, 7_700_000]
    vtol['timestamp'][6:] = continuation
    vtol['vehicle_vtol_state'][6:] = [3]*len(continuation)
    stamps = list(range(2_600_000, 8_000_000, 20_000))
    n = len(stamps)
    truth = dict(timestamp=stamps, z=[0.]*n, vz=[0.]*n, v_z_valid=[1]*n, vz_reset_counter=[0]*n)
    for stamp, value in [(4_780_000, -1.), (4_800_000, -7.), (7_680_000, -8.)]:
        truth['z'][stamps.index(stamp)] = truth['vz'][stamps.index(stamp)] = value
    warnings = []
    summary = review._back_transition({review.VTOL_TOPIC: vtol}, 2_000_000, 8_000_000, truth, truth, warnings)
    if gap == 1_100_000:
        assert '후방 천이 상승 8.000 m' in summary and '최대 상승속도 8.00 m/s' in summary
        assert not warnings
    else:
        assert '후방 천이 상승 1.000 m' in summary and '최대 상승속도 1.00 m/s' in summary
        assert '관측 단축' in summary and '회전익 복귀 후 모드 기록 공백' in warnings


@pytest.mark.parametrize('delayed', [False, True])
def test_later_height_peak_does_not_replace_the_four_second_comparison(delayed):
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    # Synthetic continuation of the hover samples after MC at t=3.7 s.
    vtol['timestamp'][6:] = list(range(4_700_000, 11_700_001, 1_000_000))
    vtol['vehicle_vtol_state'][6:] = [3]*8
    times = list(range(2_600_000, 12_000_001, 20_000))
    truth = dict(timestamp=times, z=[0.]*len(times))
    truth['z'][times.index(7_680_000)] = -1.13
    truth['z'][times.index(7_700_000)] = -1.14
    if delayed:
        truth['timestamp_sample'] = times.copy()
        truth['timestamp_sample'][times.index(7_700_000)] -= 1
        truth['timestamp_sample'][times.index(10_540_000)] -= 3_000
        truth['z'][times.index(7_700_000)] = -1.5  # 4초 전에 측정해 4초 시각에 발행
    truth['z'][times.index(10_540_000)] = -1.197
    truth['z'][times.index(11_700_000)] = -8.0
    estimate = dict(timestamp=times, timestamp_sample=times, z=[0.]*len(times))
    data = {review.VTOL_TOPIC: vtol}
    summary = review._back_transition(data, 2_000_000, 12_000_000, truth, estimate, [])
    assert '후방 천이 상승 1.130 m' in summary
    assert '최고점은 회전익 복귀 3.980초 후' in summary
    assert '복귀 4~8초 구간 최고 고도 변화 +1.197 m' in summary
    assert ('복귀 6.837초 후' if delayed else '복귀 6.840초 후') in summary
    assert '8.000 m' not in summary
    # No use of samples after disarming or after an early switch out of MC.
    early = review._back_transition(data, 2_000_000, 10_000_000, truth, estimate, [])
    assert '복귀 4~8초 구간 미확인' in early
    vtol['vehicle_vtol_state'][-2] = 1
    other = review._back_transition(data, 2_000_000, 12_000_000, truth, estimate, [])
    assert '복귀 4~8초 구간 미확인' in other
    vtol['vehicle_vtol_state'][-2] = 3
    del vtol['timestamp'][-3], vtol['vehicle_vtol_state'][-3]
    gap = review._back_transition(data, 2_000_000, 12_000_000, truth, estimate, [])
    assert '복귀 4~8초 구간 미확인' in gap


def test_back_transition_distinguishes_height_from_estimate_and_signed_allocation(monkeypatch, capsys):
    log, _ = transition_log()
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['transition.ulg']) == 1
    text = capsys.readouterr().out
    assert '직전 고정익 모드 0.100초' in text
    assert '후방 천이 상승 2.000 m' in text and '같은 시각 추정 변화 +1.800 m' in text
    assert '최고점은 회전익 복귀 0.100초 후' in text
    assert '추력 배분 불일치 2/5' in text and '출력 하한 동시 1건' in text
    assert '기체 Z 잔차 양수 1건·음수 1건' in text
    assert '후방 천이 추력 배분 불일치' in text and '기록 대조 완료' not in text
    assert '하한 동시 표본(채널 0~3) 0/0/0/1' in text
    assert '첫·마지막 추력 불일치 표본은 회전익 복귀 1.000초·0.800초 전' in text
    assert '정규화 추력 잔차 최대 0.1 (복귀 1.000초 전)' in text
    assert '토크 배분 미확인' in text


@pytest.mark.parametrize('delay_us, expected', [
    (0, '1개 · 첫 기록 +0ms'),
    (49_999, '1개 · 첫 기록 +49.999ms'),
    (50_000, '0개 · 첫 기록 +50ms'),
    (144_000, '0개 · 첫 기록 +144ms'),
])
def test_transition_first_50ms_reports_sampling_even_when_thrust_achieved(delay_us, expected):
    log, data = transition_log()
    data['timestamp'][1] += delay_us
    data['thrust_setpoint_achieved'][1:3] = [1, 1]
    data['unallocated_thrust[2]'][1:3] = [0., 0.]
    result = review.read_log(log)
    assert '천이 보고 후 첫 50ms 표본 ' + expected in result.back_transition
    assert '추력 배분 불일치 0/5' in result.back_transition
    assert '추력 잔차 최대' not in result.back_transition
    assert '후방 천이 추력 배분 불일치' not in result.warnings


def test_transition_early_samples_stop_at_mc_and_count_only_allocator_zero():
    _, data = transition_log()
    data['timestamp'][1:4] = [2_708_000, 2_716_000, 2_724_000]
    summary = review._allocation_summary(data, 2_700_000, 2_724_000, [])
    assert '천이 보고 후 첫 50ms 표본 2개 · 첫 기록 +8ms' in summary
    assert '표본' not in review._allocation_summary(data, 2_700_000, 2_724_000, [], surfaces=True)


@pytest.mark.parametrize('indices', [(2,), (2, 4)])
def test_peak_thrust_uses_all_axes_and_earliest_maximum(indices):
    log, rotors = transition_log()
    for i in range(1, 6):
        rotors['thrust_setpoint_achieved'][i] = int(i not in indices)
        rotors['unallocated_thrust[0]'][i] = .003 if i in indices else 0.
        rotors['unallocated_thrust[1]'][i] = -.004 if i in indices else 0.
        rotors['unallocated_thrust[2]'][i] = 0.
    summary = review.read_log(log).back_transition
    assert '정규화 추력 잔차 최대 0.005 (복귀 0.800초 전)' in summary
    assert ('첫·마지막 추력 불일치 표본' in summary) == (len(indices) > 1)


def test_new_transition_excluded_from_both_height_and_vertical_speed():
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    vtol['timestamp'][6:] = [4_700_000, 5_700_000]
    vtol['vehicle_vtol_state'][6:] = [1, 4]
    stamps = list(range(2_600_000, 8_000_000, 20_000))
    n = len(stamps)
    truth = dict(timestamp=stamps, z=[0.]*n, vz=[0.]*n, v_z_valid=[1]*n, vz_reset_counter=[0]*n)
    for stamp, value in [(4_680_000, -1.), (4_700_000, -5.), (7_680_000, -8.)]:
        truth['z'][stamps.index(stamp)] = truth['vz'][stamps.index(stamp)] = value
    summary = review._back_transition({review.VTOL_TOPIC: vtol}, 2_000_000, 8_000_000, truth, truth, [])
    assert '후방 천이 상승 1.000 m' in summary and '최대 상승속도 1.00 m/s' in summary
    assert '회전익 이탈' in summary and '복귀 4~8초 구간 미확인' in summary


@pytest.mark.parametrize('peak, stamps, heights, expected', [
    (4_680_000, [2_699_000, 4_680_000], [9., 1.], '미확인'),  # 천이 시작 전
    (4_680_000, [2_700_000, 4_690_000], [2., 9.], '미확인'),  # 다음 모드 시작
    (4_680_000, [2_699_000, 2_705_000, 4_668_000, 4_690_000], [9., 2., 1., 9.], '+1.000 m'),
    (2_720_000, [2_710_000], [1.], '미확인'),  # 두 시각에 같은 추정 표본
])
def test_transition_height_pairs_only_distinct_estimates_inside_window(peak, stamps, heights, expected):
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    vtol['timestamp'][6] = 4_690_000
    vtol['vehicle_vtol_state'][6] = 1
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    truth['z'][truth['timestamp'].index(peak)] -= 3.
    estimate = dict(timestamp=stamps, z=heights)
    summary = review._back_transition({review.VTOL_TOPIC: vtol}, 2_000_000, 7_000_000,
                                      truth, estimate, [])
    assert '후방 천이 상승 3.000 m' in summary
    assert f'같은 시각 추정 변화 {expected}' in summary


@pytest.mark.parametrize('topic, boundary, summary', [
    ('vehicle_local_position_groundtruth', 2_700_000, '후방 천이 상승 2.000 m'),
    ('vehicle_local_position_groundtruth', 3_700_000, '복귀 시 고도 변화 +0.000 m'),
    ('vehicle_local_position', 2_700_000, '같은 시각 추정 변화 미확인'),
])
def test_transition_skips_pre_mode_sample_published_at_boundary(topic, boundary, summary):
    log, _ = transition_log()
    pos = log.get_dataset(topic).data
    pos['timestamp_sample'] = list(pos['timestamp'])
    i = pos['timestamp'].index(boundary)
    pos['timestamp_sample'][i] -= 1
    pos['z'][i] += .1
    if topic == 'vehicle_local_position_groundtruth':
        size = len(pos['timestamp'])
        pos.update(vx=[3.]*size, vy=[4.]*size, v_xy_valid=[1]*size, vxy_reset_counter=[0]*size)
        pos['vx'][i] = 30.
    actual = review.read_log(log).back_transition
    assert summary in actual
    if topic == 'vehicle_local_position_groundtruth':
        assert '진입 수평속도 5.00 m/s' in actual


@pytest.mark.parametrize('lag_us, label', [(1, '0.001초 미만 전'), (1000, '0.001초 전')])
def test_recovery_peak_measured_before_mode_change_but_published_at_change(lag_us, label):
    log, _ = transition_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    i = truth['timestamp'].index(3_700_000)
    truth['timestamp_sample'] = truth['timestamp'].copy()
    truth['timestamp_sample'][i] -= lag_us
    truth['z'][i] -= 4.
    summary = review.read_log(log).back_transition
    assert '복귀 시 고도 변화 +0.000 m' in summary
    assert '최고점은 회전익 복귀 ' + label in summary


@pytest.mark.parametrize('raw_skew, expected', [(12_000, '+1.800 m'), (12_001, '미확인')])
def test_transition_height_checks_original_sample_times(raw_skew, expected):
    log, _ = transition_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    estimate = log.get_dataset('vehicle_local_position').data
    truth['timestamp_sample'] = list(truth['timestamp'])
    estimate['timestamp_sample'] = list(estimate['timestamp'])
    peak = estimate['timestamp'].index(3_800_000)
    estimate['timestamp'][peak] -= 9_000
    estimate['timestamp_sample'][peak] -= raw_skew
    result = review.read_log(log)
    assert '후방 천이 상승 2.000 m' in result.back_transition
    assert f'같은 시각 추정 변화 {expected}' in result.back_transition


@pytest.mark.parametrize('fault', ['', 'missing', 'gap', 'invalid', 'changed', 'outside'])
def test_secondary_torque_is_not_counted_as_rotor_failure(fault):
    log, rotors = transition_log()
    rotors['torque_setpoint_achieved'] = [1]*7
    log.initial_parameters['CA_SV_CS_COUNT'] = 0
    if fault == 'changed':
        log.changed_parameters = [(3_000_000, 'CA_SV_CS_COUNT', 2)]
    surface = dict(timestamp=rotors['timestamp'].copy(), torque_setpoint_achieved=[0,1,0,1,1,1,0])
    if fault == 'gap':
        for col in surface.values():
            del col[4]
    if fault == 'invalid':
        surface['torque_setpoint_achieved'][1] = 2
    if fault == 'outside':
        surface['torque_setpoint_achieved'][2] = 1
    log.data_list = [SimpleNamespace(name=review.ALLOCATOR_TOPIC, multi_id=0, data=rotors)]
    if fault != 'missing':
        log.data_list.append(SimpleNamespace(name=review.ALLOCATOR_TOPIC, multi_id=1, data=surface))
    result = review.read_log(log)
    assert '토크 배분 불일치 0/5' in result.back_transition
    assert '후방 천이 토크 배분 불일치' not in result.warnings
    label = '조종면 수 미확인' if fault=='changed' else '조종면 설정 0개'
    status = ('토크 배분 미확인' if fault in ('gap','missing','invalid') else
              '토크 배분 불일치 0/5' if fault=='outside' else '토크 배분 불일치 1/5')
    assert label+' · 배분기 1 '+status in result.back_transition
    assert ('후방 천이 배분기 1 토크 배분 불일치' in result.warnings) is (fault in ('','gap','invalid','changed'))
    assert '후방 천이 조종면 토크 배분 불일치' not in result.warnings


@pytest.mark.parametrize('secondary', [False, True])
@pytest.mark.parametrize('case', ['valid', 'false_ok', 'false_miss', 'partial', 'nan', 'legacy'])
def test_torque_residuals_use_their_own_allocator_and_keep_raw_warnings(secondary, case):
    log, rotors = transition_log()
    data = dict(timestamp=rotors['timestamp']) if secondary else rotors
    if secondary:
        log.data_list = [SimpleNamespace(name=review.ALLOCATOR_TOPIC, multi_id=1, data=data)]
    flags = data['torque_setpoint_achieved'] = [1]*7
    flags[2] = int(case == 'false_ok')
    if case != 'legacy':
        for k, value in enumerate((.0008, .0007, 0.)):
            data[f'unallocated_torque[{k}]'] = [1., 0., value, 0., 0., 0., 1.]
    if case == 'false_miss':
        data['unallocated_torque[0]'][2] = 0.
    elif case == 'partial':
        del data['unallocated_torque[2]']
    elif case == 'nan':
        data['unallocated_torque[2]'][3] = float('nan')
    result = review.read_log(log)
    label = '배분기 1 토크' if secondary else '토크'
    assert (f'후방 천이 {label} 배분 불일치' in result.warnings) == (flags[2] == 0)
    assert (f'후방 천이 {label} 판정과 3축 잔차 불일치' in result.warnings) == case.startswith('false')
    expected = '배분 불일치 1/5' if case in ('legacy', 'valid') else '배분 미확인'
    primary, _, surfaces = result.back_transition.partition('배분기 1 ')
    assert f'토크 {expected}' in (surfaces if secondary else primary)
    assert ('판정값만' in (surfaces if secondary else primary)) == (case == 'legacy')
    assert '추력 배분 불일치 2/5' in result.back_transition


@pytest.mark.parametrize('upper,row,joint', [(2, 2, True), (4, 2, False), (2, 3, False)])
@pytest.mark.parametrize('broken_thrust', [False, True])
def test_rotor_torque_timing_and_coincident_limits(upper, row, joint, broken_thrust):
    log, rotors = transition_log()
    if broken_thrust:
        rotors['unallocated_thrust[2]'][3] = float('nan')
    rotors['torque_setpoint_achieved'] = [0, 1, 0, 1, 1, 1, 0]
    rotors['actuator_saturation[3]'][2] = -2
    rotors[f'actuator_saturation[{upper}]'][row] = 2
    result = review.read_log(log)
    assert '토크 배분 불일치 1/5' in result.back_transition
    assert '첫 로터 토크 불일치 +200ms' in result.back_transition
    assert ('토크 불일치 중 상·하한 동시 1행' in result.back_transition) == joint
    assert ('추력 배분 미확인' in result.back_transition) == broken_thrust


@pytest.mark.parametrize('fault', ['duplicate_end', 'reversed', 'outside_only', 'short'])
def test_unordered_allocation_keeps_only_time_matched_warnings(fault):
    _, data = transition_log()
    data['torque_setpoint_achieved'] = [0, 1, 0, 1, 1, 1, 0]
    if fault == 'reversed':
        data['timestamp'][2:4] = data['timestamp'][2:4][::-1]
    else:
        for col in data.values():
            col.append(col[-1])  # 회전익 복귀 시각은 비교 구간에서 제외
    if fault == 'outside_only':
        for field in ('thrust_setpoint_achieved', 'torque_setpoint_achieved'):
            data[field][1:3] = [1, 1]
    elif fault == 'short':
        data['torque_setpoint_achieved'].pop()
    for surfaces in (False, True):
        warnings = []
        text = review._allocation_summary(data, 2_700_000, 3_700_000, warnings, surfaces=surfaces)
        assert '토크 배분 미확인' in text and '표본' not in text
        expected = []
        if not surfaces and fault != 'outside_only':
            expected.append('후방 천이 추력 배분 불일치')
        if fault in ('duplicate_end', 'reversed'):
            expected.append('후방 천이 배분기 1 토크 배분 불일치' if surfaces else '후방 천이 토크 배분 불일치')
        assert warnings == expected


@pytest.mark.parametrize('damaged', ['unallocated_thrust[2]', 'actuator_saturation[3]',
                                      'thrust_setpoint_achieved', 'torque_setpoint_achieved'])
def test_damage_to_one_allocation_column_preserves_independent_warnings(damaged):
    log, allocator = transition_log()
    allocator['torque_setpoint_achieved'] = [1, 0, 1, 1, 1, 1, 1]
    if 'saturation' in damaged or 'torque' in damaged:
        allocator[damaged].pop()
    else:
        allocator[damaged][2] = float('nan')
    result = review.read_log(log)
    if 'torque' in damaged:
        assert '토크 배분 미확인' in result.back_transition
        assert '추력 배분 불일치 2/5' in result.back_transition
    else:
        assert '추력 배분 미확인' in result.back_transition
        assert '토크 배분 불일치 1/5' in result.back_transition and '후방 천이 토크 배분 불일치' in result.warnings
    assert '후방 천이 추력 배분 불일치' in result.warnings


@pytest.mark.parametrize('topic', ['vehicle_local_position', 'vehicle_local_position_groundtruth'])
def test_altitude_failure_retains_observed_allocation_warnings(topic):
    log, rotors = transition_log()
    pos = log.get_dataset(topic).data
    pos['z_valid'][pos['timestamp'].index(2_700_000)] = 0
    surfaces = dict(timestamp=rotors['timestamp'], torque_setpoint_achieved=[1, 0, 1, 1, 1, 1, 1])
    log.data_list = [SimpleNamespace(name=review.ALLOCATOR_TOPIC, multi_id=1, data=surfaces)]
    with pytest.raises(ValueError, match='고도 미확인.*후방 천이 추력 배분 불일치.*후방 천이 배분기 1 토크 배분 불일치'):
        review.read_log(log)


@pytest.mark.parametrize('xyz,achieved', [
    ((.0006, .0007, 0.), True),
    ((0., 0., .001), False),
    ((.0008, .0007, 0.), False),
    ((0., -.1, 0.), False),
    # PX4 Vector3f 결과. float64로만 제곱합을 구하면 판정이 각각 뒤집힌다.
    ((.0006776244845241308, -.0007134168408811092, .00017849782307166606), True),
    ((.0006780763505958021, -.0004678127006627619, -.0005668894737027586), False),
])
@pytest.mark.parametrize('corrupt', [False,True])
def test_thrust_flag_checks_all_axes_and_keeps_observed_miss(xyz,achieved,corrupt):
    log, data = transition_log()
    data['torque_setpoint_achieved'] = [1]*7
    data['thrust_setpoint_achieved'] = [1]*7
    data['thrust_setpoint_achieved'][2] = int(achieved != corrupt)
    for axis,value in enumerate(xyz):
        data[f'unallocated_thrust[{axis}]'] = [1.,0.,value,0.,0.,0.,1.]
    result = review.read_log(log)
    assert '토크 배분 불일치 0/5' in result.back_transition
    assert ('후방 천이 추력 배분 불일치' in result.warnings) == (achieved == corrupt)
    assert ('추력 판정과 3축 잔차 불일치' in result.warnings) == corrupt
    if corrupt:
        assert '추력 배분 미확인' in result.back_transition
        assert '추력 배분 불일치 0/5' not in result.back_transition
    else:
        assert f'추력 배분 불일치 {int(not achieved)}/5' in result.back_transition


@pytest.mark.parametrize('damage', ['missing', 'nan', 'short'])
def test_thrust_residual_unavailable_preserves_landing_and_raw_flags(damage):
    log, data = transition_log()
    field = 'unallocated_thrust[1]'
    if damage=='missing':
        del data[field]
    elif damage=='nan':
        data[field][1]=float('nan')
    else:
        data[field].pop()
    result = review.read_log(log)
    assert '후방 천이 추력 배분 불일치' in result.warnings
    assert '추력 배분 미확인' in result.back_transition
    assert '추력 판정과 3축 잔차 불일치' not in result.warnings
    assert result.landed_s == 2.


@pytest.mark.parametrize('damage', ['channel', 'gap', 'another_row'])
def test_independent_thrust_contradiction_survives_other_damage(damage):
    log, data = transition_log()
    data['thrust_setpoint_achieved'][1] = 1  # Z 잔차 0.1과 모순
    if damage == 'channel':
        del data['actuator_saturation[3]']
    elif damage == 'gap':
        for column in data.values():
            del column[4]
    else:
        data['unallocated_thrust[1]'][3] = float('nan')
    result = review.read_log(log)
    assert '추력 판정과 3축 잔차 불일치' in result.warnings
    assert '후방 천이 추력 배분 불일치' in result.warnings
    assert '추력 배분 미확인' in result.back_transition


def test_invalid_flag_before_a_valid_miss_does_not_suppress_the_warning():
    log, allocator = transition_log()
    allocator['torque_setpoint_achieved'] = [1, 2, 0, 1, 1, 1, 1]
    result = review.read_log(log)
    assert '토크 배분 미확인' in result.back_transition
    assert '후방 천이 토크 배분 불일치' in result.warnings


@pytest.mark.parametrize('achieved,expect', [(1, '토크 배분 불일치 0/5'), (0, '토크 배분 불일치 1/5'), (2, '토크 배분 미확인')])
def test_saturation_alone_is_not_a_motor_or_torque_failure(achieved,expect):
    log, allocator = transition_log()
    allocator['thrust_setpoint_achieved'] = [1]*7
    allocator['unallocated_thrust[2]'] = [0.]*7
    allocator['torque_setpoint_achieved'] = [1,achieved,1,1,1,1,0]
    result = review.read_log(log)
    assert expect in result.back_transition and '추력 배분 불일치 0/5' in result.back_transition
    assert '후방 천이 추력 배분 불일치' not in result.warnings
    assert ('후방 천이 토크 배분 불일치' in result.warnings) == (achieved==0)
    assert '모터 고장' not in result.warnings


@pytest.mark.parametrize('bad,stamp', [
    (None, 2_700_000), ('vx', 2_700_000),
    ('vxy_reset_counter', 2_700_000), ('vxy_reset_counter', 3_900_000),
    ('v_z_valid', 2_700_000), ('vz_reset_counter', 2_700_000), ('vz', 2_700_000),
    ('v_z_valid', 3_900_000), ('vz_reset_counter', 3_900_000), ('vz', 3_900_000),
])
def test_transition_speed_separates_entry_and_climb_without_hiding_height(bad, stamp):
    log, _ = transition_log()
    g = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(g['timestamp'])
    g.update(vx=[3.]*n, vy=[4.]*n, vz=[0.]*n, v_xy_valid=[1]*n, v_z_valid=[1]*n,
             vxy_reset_counter=[0]*n, vz_reset_counter=[0]*n)
    g['vz'][g['timestamp'].index(2_680_000)] = -20.  # before transition
    g['vz'][g['timestamp'].index(2_700_000)] = 7.  # down in NED
    g['vz'][g['timestamp'].index(3_300_000)] = -2.
    g['z'][g['timestamp'].index(2_900_000)] += .375
    g['z'][g['timestamp'].index(3_700_000)] -= 1.5
    g['z'][g['timestamp'].index(3_900_000)] += .75  # A dip after the peak is not its starting height.
    index = g['timestamp'].index(stamp)
    if bad in ('vxy_reset_counter', 'vz_reset_counter'):
        g[bad][index:] = [1]*(n-index)
    elif bad:
        g[bad][index] = {'v_z_valid': 0, 'vz': float('nan'), 'vx': float('inf')}[bad]
    summary = review.read_log(log).back_transition
    assert '후방 천이 1.000초' in summary and '최대 하강 0.375 m' in summary
    assert '저점부터 최고점까지 2.375 m' in summary
    horizontal_fault = bad in ('vx', 'vxy_reset_counter') and stamp == 2_700_000
    vertical_fault = bad in ('v_z_valid', 'vz_reset_counter', 'vz')
    entry_ok = not vertical_fault or stamp > 2_700_000
    assert ('진입 수직속도 -7.00 m/s' if entry_ok else '진입 수직속도 미확인') in summary
    assert '복귀 시 고도 변화 +1.500 m' in summary
    assert ('진입 수평속도 미확인' if horizontal_fault else '진입 수평속도 5.00 m/s') in summary
    assert ('최대 상승속도 미확인' if vertical_fault else '최대 상승속도 2.00 m/s') in summary


@pytest.mark.parametrize('delay_us', [0, 1, 12_000])
def test_transition_reports_first_position_offset_only_when_delayed(delay_us):
    log, _ = transition_log()
    log.get_dataset(review.VTOL_TOPIC).data['timestamp'][4] -= delay_us
    summary = review.read_log(log).back_transition
    assert '후방 천이 상승 2.000 m' in summary
    if delay_us:
        assert f'진입 기준 표본 +{delay_us/1000:g}ms' in summary
    else:
        assert '진입 기준 표본' not in summary


@pytest.mark.parametrize('delay_us', [0, 1, 80_000])
def test_recovery_height_reports_first_position_after_mode_change(delay_us):
    log, _ = transition_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    i = truth['timestamp'].index(3_700_000)
    if delay_us == 80_000:
        for values in truth.values():
            del values[i:i+4]
    elif delay_us:
        log.get_dataset(review.VTOL_TOPIC).data['timestamp'][5] -= delay_us
    truth['z'][i] -= 1.5
    result = review.read_log(log)
    assert '복귀 시 고도 변화 +1.500 m' in result.back_transition
    assert '후방 천이 상승 2.000 m' in result.back_transition
    if delay_us:
        assert f'복귀 기준 표본 +{delay_us/1000:g}ms' in result.back_transition
    else:
        assert '복귀 기준 표본' not in result.back_transition


def test_no_sample_during_transition_cannot_use_the_next_mode_as_baseline():
    log, _ = transition_log()
    log.get_dataset(review.VTOL_TOPIC).data['timestamp'][4:6] = [2_700_001, 2_700_002]
    assert review.read_log(log).back_transition == '후방 천이 구간 미확인'


def test_peak_before_mc_recovery_is_not_reported_as_a_delayed_climb():
    log, _ = transition_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    truth['z'][truth['timestamp'].index(3_200_000)] -= 4.
    assert '최고점은 회전익 복귀 0.500초 전' in review.read_log(log).back_transition


def test_fixed_wing_gap_leaves_duration_unknown_and_preserves_landing():
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    vtol['vehicle_vtol_state'][1:3] = [1, 4]
    vtol['timestamp'][3:6] = [3_620_000, 3_720_000, 4_720_000]
    result = review.read_log(log)
    assert '직전 고정익 모드 미확인' in result.back_transition
    assert '후방 천이 상승 2.000 m' in result.back_transition
    assert result.landed_s == 2.


@pytest.mark.parametrize('mode, expected', [(1, '0.200초'), (3, '미확인')])
def test_fixed_wing_duration_requires_observed_entry_without_losing_recovery(mode, expected):
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    vtol['vehicle_vtol_state'][1:3] = [mode, 4]
    result = review.read_log(log)
    assert f'직전 고정익 모드 {expected}' in result.back_transition
    assert '후방 천이 상승 2.000 m' in result.back_transition


@pytest.mark.parametrize('defect', ['wrong_airframe', 'missing_fw', 'not_mc', 'two_events', 'gap'])
def test_ambiguous_transition_cannot_be_reported_as_a_single_maneuver(defect):
    log, _ = transition_log()
    vtol = log.get_dataset(review.VTOL_TOPIC).data
    if defect == 'wrong_airframe': log.initial_parameters['CA_ROTOR_COUNT'] = 6
    elif defect == 'missing_fw': vtol['vehicle_vtol_state'][3] = 3
    elif defect == 'not_mc': vtol['vehicle_vtol_state'][5] = 1
    elif defect == 'two_events': vtol['vehicle_vtol_state'][2] = 2
    else: vtol['timestamp'][5] += 400_000
    result = review.read_log(log)
    assert '후방 천이 상승' not in result.back_transition
    assert result.error_m == 0.


@pytest.mark.parametrize('index, inside', [(0, False), (1, True), (5, True), (6, False)])
def test_allocation_gap_preserves_only_observed_misses_within_transition(index, inside):
    log, allocator = transition_log()
    for key in ('thrust_setpoint_achieved', 'torque_setpoint_achieved'):
        allocator[key] = [1]*7
        allocator[key][index] = 0
    for column in allocator.values():
        del column[2]  # 2.7~3.1초 공백, 천이 구간은 [2.7, 3.7)초
    result = review.read_log(log)
    assert '추력 배분 미확인 · 토크 배분 미확인' in result.back_transition
    assert ('후방 천이 추력 배분 불일치' in result.warnings) == inside
    assert ('후방 천이 토크 배분 불일치' in result.warnings) == inside


@pytest.mark.parametrize('damage', ['gap', 'invalid', 'missing', 'nan', 'duplicate', 'bad_channel'])
def test_bad_allocation_never_reports_zero_mismatch_or_erases_landing(damage):
    log, allocator = transition_log()
    if damage == 'gap':
        for col in allocator.values(): del col[2]
    elif damage == 'invalid': allocator['thrust_setpoint_achieved'][2] = 2
    elif damage == 'missing': del allocator['unallocated_thrust[2]']
    elif damage == 'nan': allocator['unallocated_thrust[2]'][2] = float('nan')
    elif damage == 'duplicate': allocator['timestamp'][3] = allocator['timestamp'][2]
    else: allocator['actuator_saturation[2]'][2] = 10
    result = review.read_log(log)
    assert result.landed_s == 2.
    assert '추력 배분 미확인' in result.back_transition
    assert '추력 배분 불일치' not in result.back_transition


@pytest.mark.parametrize('missing', [True, False])
def test_missing_or_short_vtol_modes_do_not_hide_failure(monkeypatch, capsys, missing):
    log = tailsitter_log()
    status = log.get_dataset('vtol_vehicle_status').data
    if missing:
        del status['vehicle_vtol_state']
    else:
        status['vehicle_vtol_state'].pop()
    flags = status['fixed_wing_system_failure']
    flags[0] = flags[-1] = 1
    assert not review.read_log(log).warnings
    flags[3] = 1
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['incomplete.ulg']) == 1
    output = capsys.readouterr().out
    assert review.VTOL_UNKNOWN in output and '고정익 계통 이상 신호' in output


@pytest.mark.parametrize('flags', [None, [0]*6, [0, 0, 2, 0, 0, 0, 0]])
def test_incomplete_failure_flags_are_unknown_without_losing_modes(flags):
    log = tailsitter_log()
    status = log.get_dataset('vtol_vehicle_status').data
    if flags is None:
        del status['fixed_wing_system_failure']
    else:
        status['fixed_wing_system_failure'] = flags
    result = review.read_log(log)
    assert '고정익 계통 상태 미확인' in result.warnings
    assert '호버 표본만' in result.vtol and '천이 미검증' in result.vtol


@pytest.mark.parametrize('reason', [6, 7])
def test_bare_numeric_reason_is_not_enough_to_prove_automatic_disarm(reason):
    streams = sample()
    streams['vehicle_status']['latest_disarming_reason'][350] = reason
    assert '코드표 미확인' in review.analyze(streams).warnings


def test_different_origins_and_small_timestamp_skew_are_allowed():
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    truth['timestamp'] = [t+4000 for t in truth['timestamp']]
    result = review.read_log(sitl_log(data))
    assert result.error_m == result.rise_m == 0.
    assert result.landed_s == 2. and result.disarmed_s == 3.
    assert result.skew_ms == 4. and not result.warnings


def test_landed_and_disarmed_can_still_have_a_large_altitude_error_and_rise():
    data = sample()
    data['vehicle_local_position_groundtruth']['z'][275] -= .83
    data['vehicle_local_position']['z'][275] += 2.72
    result = review.analyze(data)
    assert result.error_m == pytest.approx(3.55)
    assert result.rise_m == pytest.approx(.83)
    assert result.landed_s == 2. and result.disarmed_s == 3.
    assert '고도' in result.warnings and '재상승' in result.warnings
    assert result.estimate_change_m == pytest.approx(-2.72)
    assert '추정 고도 하강' in result.warnings


@pytest.mark.parametrize('change,code', [(-.34,1), (.18,0)])
def test_small_rise_reports_direction_without_lowering_rise_threshold(monkeypatch, capsys, change, code):
    log = tailsitter_log()
    log.get_dataset('vehicle_local_position_groundtruth').data['z'][275] -= .203
    log.get_dataset('vehicle_local_position').data['z'][275] -= change
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['rise.ulg']) == code
    output = capsys.readouterr().out
    assert f'같은 구간 추정 고도 변화 {change:+.3f} m' in output
    assert ('재상승 중 추정 고도 하강' in output) == (change < 0)


def test_rise_uses_the_last_low_before_the_peak_and_aligned_estimate():
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    truth['timestamp'] = [t+4000 for t in truth['timestamp']]
    truth['z'][260] -= .2
    truth['z'][270] -= .75
    estimate = data['vehicle_local_position']['z']
    estimate[250] -= 2.
    estimate[269] -= .1
    estimate[270] -= .8
    result = review.analyze(data)
    assert result.rise_m == pytest.approx(.75)
    assert result.estimate_change_m == pytest.approx(.7)
    assert '추정 고도 하강' not in result.warnings


def test_single_estimate_cannot_prove_the_direction_of_a_short_rise():
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    for values in truth.values():
        values.insert(251, values[250])
    truth['timestamp'][251] += 8000
    truth['z'][251] -= .7
    result = review.analyze(data)
    assert result.rise_m == pytest.approx(.7)
    assert result.estimate_change_m is None
    assert '재상승' in result.warnings


def test_disarm_boundary_only_matches_altitude_and_cannot_infer_direction():
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    for values in truth.values():
        values.insert(350, values[349])
    truth['timestamp'][350] = 6_996_000
    truth['z'][350] -= .7
    data['vehicle_local_position']['z'][350] += 1.
    result = review.analyze(data)
    assert result.error_m == pytest.approx(1.7)
    assert result.estimate_change_m is None
    assert '재상승' in result.warnings and '추정 고도 하강' not in result.warnings


@pytest.mark.parametrize('offset,code', [(0., 0), (.35, 0), (.351, 1), (119.475, 1)])
def test_ground_displacement_is_separate_from_disarm_and_return(monkeypatch, capsys, offset, code):
    log = tailsitter_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(truth['timestamp'])
    truth.update(x=[0.]*n, y=[-42.]*n, xy_valid=[1]*n, xy_reset_counter=[0]*n)
    truth['x'][300:350] = [offset]*50
    truth['x'][350] = 500.  # 시동 해제부터의 위치는 제외한다.
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['sim.ulg']) == code
    output = capsys.readouterr().out
    assert f'시동 전 대비 수평 이격 {offset:.3f} m' in output
    assert '귀환 성공' not in output and '시동 해제 3.00초' in output
    assert ('수평 이격 기준 초과' in output) == bool(code)


def test_flight_radius_is_separate_from_landing_error(monkeypatch, capsys):
    log = tailsitter_log()
    p = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(p['timestamp'])
    p.update(x=[31.]*n, y=[-10.]*n, xy_valid=[1]*n, xy_reset_counter=[2]*n)
    p['x'][49] += 200.  # 시동 전 1초 기준 구간보다 이른 표본
    p['x'][50] += 1.
    p['x'][99] -= 1.  # 시동 직전 한 점이 아닌 1초 평균을 쓴다.
    p['x'][150] += 48.
    p['y'][150] -= 64.
    p['x'][350] += 300.  # 해제 시각
    result = review.read_log(log)
    assert result.max_flight_radius_m == pytest.approx(80.)
    assert result.max_landed_displacement_m == result.displacement_m == 0.
    monkeypatch.setattr(review, 'load_log', lambda _: result)
    assert review.main(['flight.ulg']) == 0
    output = capsys.readouterr().out
    assert '비행 중 최대 수평 반경 80.000 m' in output
    assert '착륙 구간 최대 고도 차이 0.000 m' in output


def test_landed_excursion_is_not_hidden_by_one_final_point(monkeypatch, capsys):
    log = tailsitter_log()
    p = log.get_dataset('vehicle_local_position_groundtruth').data
    n = len(p['timestamp'])
    p.update(x=[31.]*n, y=[-10.]*n, xy_valid=[1]*n, xy_reset_counter=[2]*n)
    p['x'][299] += 30.  # 착륙 감지 전
    p['x'][300:349] = [34.]*49
    p['y'][300] -= 4.
    p['x'][350] += 30.  # 해제 시각
    result = review.read_log(log)
    assert result.displacement_m == 0.
    assert result.max_landed_displacement_m == pytest.approx(5.)
    monkeypatch.setattr(review, 'load_log', lambda _: result)
    assert review.main(['excursion.ulg']) == 1
    text = capsys.readouterr().out
    assert '착륙 후 최대 수평 이격 5.000 m' in text and '수평 이격 기준 초과' in text


def test_horizontal_reference_is_relative_and_unreliable_xy_cannot_hide_altitude():
    data = sample()
    p = data['vehicle_local_position_groundtruth']
    n = len(p['timestamp'])
    p.update(x=[31.]*n, y=[-10.]*n, xy_valid=[1]*n, xy_reset_counter=[2]*n)
    p['x'][349] += 3.
    p['y'][349] -= 4.
    assert review.analyze(data).displacement_m == pytest.approx(5.)
    for key, index, bad in [('x', 349, float('nan')), ('y', 50, float('inf')),
                            ('y', 315, float('nan')), ('x', 230, float('inf')),
                            ('xy_valid', 349, 0), ('xy_reset_counter', 250, 3)]:
        old = p[key][index]
        p[key][index] = bad
        result = review.analyze(data)
        assert result.displacement_m is None and result.landed_s == 2.
        assert result.max_landed_displacement_m is None
        assert result.max_flight_radius_m is None
        p[key][index] = old


@pytest.mark.parametrize('x,y', [(5286006., 722342.0625), (0., -4194304.)])
def test_distant_float32_reference_cannot_certify_landing_xy(x, y):
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    n = len(truth['timestamp'])
    truth.update(x=[x]*n, y=[y]*n, xy_valid=[1]*n, xy_reset_counter=[0]*n,
                 vx=[3.]*n, vy=[4.]*n, v_xy_valid=[1]*n, vxy_reset_counter=[0]*n)
    result = review.analyze(data)
    assert result.displacement_m is None and result.max_landed_displacement_m is None
    assert result.max_flight_radius_m is None
    assert result.landed_s == 2. and result.peak_horizontal_speed_m_s == 5.
    assert 'XY' in result.warnings and '0.5 m' in result.warnings


@pytest.mark.parametrize('time_us,coarse', [
    (980_000, False), (1_000_000, True), (3_000_000, True),
    (6_980_000, True), (7_000_000, False),
])
def test_float32_spacing_checks_full_review_window(time_us, coarse):
    log = tailsitter_log()
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    times = truth['timestamp']
    n = len(times)
    truth.update(x=[0.]*n, y=[-4194303.75]*n, xy_valid=[1]*n, xy_reset_counter=[0]*n)
    truth['y'][times.index(time_us)] = -4194304.
    result = review.read_log(log)
    assert (result.displacement_m is None) is coarse
    assert ('0.5 m' in result.warnings) is coarse
    assert result.landed_s == 2.


def test_rise_is_measured_from_preceding_minimum_and_keeps_failsafe_separate():
    data = sample()
    for name in ('vehicle_local_position_groundtruth', 'vehicle_local_position'):
        data[name]['z'][250] -= .019
        data[name]['z'][260] -= .51
        data[name]['z'][280] += .04
    data['vehicle_status']['failsafe'][259] = 1
    result = review.analyze(data)
    assert result.rise_m == pytest.approx(.51)
    assert '재상승' in result.warnings and '비상 상태' in result.warnings
    assert '고도 차이' not in result.warnings


def test_missing_ground_truth_has_an_explicit_reason():
    streams = sample()
    del streams['vehicle_local_position_groundtruth']
    log = SimpleNamespace(msg_info_dict={'ver_hw': 'PX4_SITL'}, file_corruption=False, dropouts=[],
                          get_dataset=lambda topic: SimpleNamespace(data=streams[topic]))
    with pytest.raises(ValueError, match='vehicle_local_position_groundtruth'):
        review.read_log(log)


def test_missing_topic_keeps_independent_logger_warning(monkeypatch, capsys):
    streams = sample()
    del streams['vehicle_local_position_groundtruth']
    log = sitl_log(streams)
    log.logged_messages.append(SimpleNamespace(timestamp=100,
        message='[logger] Too many subscriptions, failed to add: obstacle_distance 0'))
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['broken.ulg']) == 2
    out = capsys.readouterr().out
    assert 'vehicle_local_position_groundtruth 자료 없음' in out
    assert out.count('기록기 구독 한도') == 1


@pytest.mark.parametrize('code,messages,expected', [
    (4, [(0, 'external command\t')], '외부 명령으로 시동 해제'),
    (4, [(-1, 'external command')], '착륙 자동 해제 미확인'),
    (4, [(0, 'landing')], '착륙 자동 해제 미확인'),
    (6, [(0, 'landing\t')], ''),
    (6, [], '해제 이벤트'),
    (6, [(-1, 'landing')], '해제 이벤트'),
    (6, [(0, 'landing'), (0, 'kill-switch')], '해제 이벤트'),
    (6, [(0, 'landing failed')], '해제 이벤트'),
    (7, [(0, 'landing')], '이륙 전'),
    (8, [(0, 'kill-switch')], '강제 해제'),
    (9, [(0, 'lockdown')], '잠금'),
    (10, [(0, 'failure detector')], '고장 감지'),
    (11, [(0, 'shutdown request')], '종료 요청'),
])
def test_sitl_disarm_code_agrees_with_commander_at_the_transition(code, messages, expected):
    streams = sample()
    streams['vehicle_status']['latest_disarming_reason'][350] = code
    log = sitl_log(streams, messages)
    warnings = review.read_log(log).warnings
    if expected:
        assert expected in warnings
    else:
        assert not warnings
        del log.msg_info_dict['metadata_events_sha256']
        assert '코드표 미확인' in review.read_log(log).warnings


@pytest.mark.parametrize('field,index,value,reason', [
    ('latest_disarming_reason', 350, 8, '강제 해제'),
    ('latest_disarming_reason', 350, 9, '잠금'),
    ('latest_disarming_reason', 350, 10, '고장 감지'),
    ('latest_disarming_reason', 350, 0, '착륙 자동 해제 미확인'),
    ('nav_state', 350, 13, '비행 종료 모드'),
    ('failure_detector_status', 349, 32, '고장 감지'),
    ('failure_detector_status', 350, 128, '고장 감지'),
    ('failsafe_and_user_took_over', 349, 1, '조종자 인계'),
    ('failsafe_defer_state', 349, 2, '비상 대응 보류'),
])
def test_termination_evidence_cannot_pass_as_routine_landing(field, index, value, reason):
    data = sample()
    data['vehicle_status'][field][index] = value
    assert reason in review.read_log(sitl_log(data)).warnings


def test_previous_failure_or_enabled_deferral_is_not_a_failure_in_this_flight():
    data = sample()
    status = data['vehicle_status']
    status['latest_disarming_reason'][349] = 11
    status['failure_detector_status'][99] = status['failure_detector_status'][351] = 32
    status['failsafe_defer_state'][349] = 1
    assert not review.read_log(sitl_log(data)).warnings


@pytest.mark.parametrize('field,invalid', [('failsafe_defer_state', 3), ('failsafe_and_user_took_over', 2)])
def test_invalid_extended_status_is_not_valid_landing_evidence(field, invalid):
    data = sample()
    data['vehicle_status'][field][350] = invalid
    with pytest.raises(ValueError, match=field):
        review.analyze(data)


@pytest.mark.parametrize('field', ['latest_disarming_reason', 'failure_detector_status',
                                   'failsafe_and_user_took_over', 'failsafe_defer_state'])
def test_missing_status_evidence_is_reported_without_hiding_other_warnings(field, capsys, monkeypatch):
    data = sample()
    del data['vehicle_status'][field]
    data['vehicle_status']['failsafe'][350] = 1
    result = review.read_log(sitl_log(data))
    assert '미확인' in result.warnings and '비상 상태' in result.warnings
    data['vehicle_status']['failsafe'][350] = 0
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(sitl_log(data)))
    assert review.main(['incomplete.ulg']) == 1
    assert '기록 대조 완료' not in capsys.readouterr().out


def test_simultaneous_missing_samples_cannot_be_masked_by_matching_timestamps():
    data = sample()
    for key in ('vehicle_local_position', 'vehicle_local_position_groundtruth'):
        for values in data[key].values():
            del values[225:228]
    with pytest.raises(ValueError, match='표본 공백'):
        review.analyze(data)


@pytest.mark.parametrize('gap', [slice(96, 104), slice(200, 201)])
def test_gap_crossing_arm_or_start_is_not_split_into_two_short_gaps(gap):
    data = sample()
    for key in review.TOPICS[2:]:
        for values in data[key].values():
            del values[gap]
    with pytest.raises(ValueError, match='표본 공백'):
        review.analyze(data)


def test_prelanding_gap_ending_at_start_uses_the_prelanding_limit():
    data = sample()
    for key in review.TOPICS[2:]:
        for values in data[key].values():
            del values[199]
    assert not review.read_log(sitl_log(data)).warnings


@pytest.mark.parametrize('mode', ['already_airborne', 'no_baseline'])
def test_ground_reference_requires_ground_evidence_before_arm(mode):
    data = sample()
    land = data['vehicle_land_detected']
    if mode == 'already_airborne':
        land['landed'][:125] = [0]*125
    else:
        for values in land.values():
            del values[:101]
    with pytest.raises(ValueError, match='시동.*지면'):
        review.analyze(data)


def test_crossing_below_ground_before_entering_band_is_not_zero_rise():
    data = sample()
    for topic in review.TOPICS[2:]:
        data[topic]['z'][250] += 1.
    result = review.read_log(sitl_log(data))
    assert result.error_m == 0. and result.rise_m == pytest.approx(1.)
    assert '재상승' in result.warnings and '지면 아래' in result.warnings


@pytest.mark.parametrize('lag', [0, 3000, 3001, 12000])
def test_publication_matches_must_also_agree_on_raw_time_when_known(lag):
    data = sample()
    est, truth = (data[topic] for topic in review.TOPICS[2:])
    est['timestamp_sample'] = [t-lag for t in est['timestamp']]
    truth['timestamp'] = [t+9000 for t in truth['timestamp']]
    truth['timestamp_sample'] = truth['timestamp'].copy()
    if lag > 3000:
        with pytest.raises(ValueError, match='원자료.*시각'):
            review.analyze(data)
    else:
        result = review.read_log(sitl_log(data))
        assert result.skew_ms == 9. and result.sample_skew_ms == 9.+lag/1000


def test_missing_estimate_must_not_hide_a_ground_truth_excursion():
    data = sample()
    data['vehicle_local_position_groundtruth']['z'][225] -= 2.
    assert review.analyze(data).error_m == pytest.approx(2.)
    for values in data['vehicle_local_position'].values():
        del values[225]
    with pytest.raises(ValueError, match='표본 공백|시각'):
        review.analyze(data)


def test_secondary_ground_truth_sample_still_contributes_to_peak():
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    for field, values in truth.items():
        values.insert(226, values[225])
    truth['timestamp'][226] += 8_000
    truth['z'][226] -= 2.
    result = review.analyze(data)
    assert result.skew_ms == 8.
    assert result.error_m == pytest.approx(2.)
    assert '고도 차이' in result.warnings


@pytest.mark.parametrize('index', [215, 350])
def test_landed_before_near_ground_or_at_disarm_is_not_confirmation(index):
    data = sample()
    landed = data['vehicle_land_detected']['landed']
    landed[125:] = [int(i >= index) for i in range(125, len(landed))]
    with pytest.raises(ValueError, match='순서'):
        review.analyze(data)


def test_landing_signal_reversal_and_freefall_are_reported_until_final_landing():
    data = sample()
    land = data['vehicle_land_detected']
    land['freefall'][170] = 1
    land['landed'][310] = 0
    result = review.analyze(data)
    assert result.landed_s == pytest.approx(2.22)
    assert '착륙 신호 해제' in result.warnings
    assert '자유낙하' in result.warnings


@pytest.mark.parametrize('failure', ['flat', 'below_ground', 'late_event'])
def test_landing_requires_descent_and_ground_observation_before_disarm(failure):
    data = sample()
    for key in ('vehicle_local_position', 'vehicle_local_position_groundtruth'):
        z = data[key]['z']
        if failure == 'flat':
            z[:] = [z[0]]*len(z)
        elif failure == 'below_ground':
            z[250:] = [z[0]+1.]*(len(z)-250)
    if failure == 'late_event':
        land = data['vehicle_land_detected']
        land['landed'][300:349] = [0]*49
        land['timestamp'][349] = 6_999_000
    with pytest.raises(ValueError):
        review.analyze(data)


def test_return_to_ground_is_not_inferred_from_one_early_near_sample():
    data = sample()
    for key in ('vehicle_local_position', 'vehicle_local_position_groundtruth'):
        z = data[key]['z']
        z[305:350] = [z[0]-.3]*45
    result = review.analyze(data)
    assert result.rise_m == pytest.approx(.3)
    assert '착륙 후 지면 높이 불일치' in result.warnings


@pytest.mark.parametrize('topic, field', [('vehicle_status', 'failsafe'),
                                         ('vehicle_land_detected', 'landed'),
                                         ('vehicle_land_detected', 'freefall'),
                                         ('vehicle_local_position', 'z_valid'),
                                         ('vehicle_local_position_groundtruth', 'z_valid')])
def test_non_binary_flags_are_invalid(topic, field):
    data = sample()
    data[topic][field][321] = 2
    with pytest.raises(ValueError):
        review.analyze(data)


def test_status_after_disarm_cannot_fill_missing_landing_window():
    data = sample()
    for values in data['vehicle_land_detected'].values():
        del values[215:351]
    with pytest.raises(ValueError):
        review.analyze(data)


def test_disarm_boundary_can_match_a_sample_just_before_disarm():
    data = sample()
    pos = data['vehicle_local_position']
    for values in pos.values():
        values.insert(350, values[349])
    pos['timestamp'][350] = 6_996_000
    pos['timestamp_sample'][350] = 6_996_000
    assert review.analyze(data).skew_ms == 4.
    # 시동 해제 이후의 표본을 끌어와 공백을 메우지 않는다.
    data['vehicle_local_position_groundtruth']['timestamp'][350] += 4_000
    with pytest.raises(ValueError, match='시각'):
        review.analyze(data)


def test_sitl_truth_can_lack_a_separate_raw_sample_clock():
    data = sample()
    truth = data['vehicle_local_position_groundtruth']
    truth['timestamp_sample'] = [0]*len(truth['timestamp'])
    result = review.read_log(sitl_log(data))
    assert not result.warnings and result.sample_skew_ms is None


@pytest.mark.parametrize('defect', ['', 'gap', 'already_high', 'late'])
def test_ground_departure_flag_and_first_height_are_independent(monkeypatch, capsys, defect):
    log = tailsitter_log()
    land = log.get_dataset('vehicle_land_detected').data
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    for i, t in enumerate(land['timestamp']):
        if 2_200_000 <= t < 2_500_000:
            land['landed'][i] = 0
    if defect == 'gap':
        index = truth['timestamp'].index(2_480_000)
        for column in truth.values():
            del column[index]
    if defect == 'already_high':
        truth['z'][truth['timestamp'].index(2_000_000)] -= .3
    if defect == 'late':
        for i,t in enumerate(truth['timestamp']):
            if 2_500_000 <= t < 4_000_000:
                truth['z'][i] = -10.
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    review.main(['timing.ulg'])
    line = capsys.readouterr().out
    assert '시동 후 착륙 신호 해제 0.200초' in line
    assert ('모의 지면 +2 cm 첫 초과 ' + ('미확인' if defect else '0.500초')) in line
    assert '자동 착륙 모드부터 착륙 2.00초 · 시동 해제 3.00초' in line
    assert '착륙 후 해제 1.000초' in line


def test_cli_distinguishes_missing_raw_time_from_equal_clocks(monkeypatch, capsys):
    log = tailsitter_log()
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main(['without.ulg']) == 0
    assert '기준 원자료 시각 없음' in capsys.readouterr().out
    truth = log.get_dataset('vehicle_local_position_groundtruth').data
    truth['timestamp_sample'] = truth['timestamp'].copy()
    assert review.main(['equal.ulg']) == 0
    assert '최대 원자료 시각 차이 0 ms' in capsys.readouterr().out


@pytest.mark.parametrize('kind', ['frozen', 'late', 'future', 'zero', 'partial_truth'])
def test_raw_position_clock_cannot_be_hidden_by_fresh_publications(kind):
    data = sample()
    pos = data['vehicle_local_position']
    stamps = pos['timestamp_sample']
    if kind == 'frozen':
        stamps[225:250] = [stamps[224]]*25
    elif kind == 'late':
        pos['timestamp_sample'] = [t-500_000 for t in stamps]
    elif kind == 'future':
        stamps[225] += 1000
    elif kind == 'zero':
        pos['timestamp_sample'] = [0]*len(stamps)
    elif kind == 'partial_truth':
        truth = data['vehicle_local_position_groundtruth']
        truth['timestamp_sample'] = truth['timestamp'].copy()
        truth['timestamp_sample'][225] = 0
    with pytest.raises(ValueError, match='원자료'):
        review.analyze(data)


def test_repeated_status_is_visible_and_conflicting_values_are_rejected():
    data = sample()
    status = data['vehicle_status']
    status['timestamp'][221] = status['timestamp'][220]
    result = review.analyze(data)
    assert result.repeated_status == 1
    assert result.landed_s == 2. and result.disarmed_s == 3.
    status['failsafe'][221] = 1
    with pytest.raises(ValueError, match='시각'):
        review.analyze(data)


def test_same_timestamp_filenames_are_distinguishable(tmp_path, capsys, monkeypatch):
    log = tailsitter_log()
    status = log.get_dataset('vehicle_status').data
    status['timestamp'][221] = status['timestamp'][220]
    monkeypatch.setattr(review, 'load_log', lambda _: review.read_log(log))
    assert review.main([str(tmp_path/case/'same.ulg') for case in ('case01', 'case02')]) == 0
    output = capsys.readouterr().out
    assert 'case01' in output and 'case02' in output and '중복 1건' in output


@pytest.mark.parametrize('failure', ['airborne', 'landed', 'disarm', 'land_mode', 'reset', 'gap',
                                     'clock', 'invalid', 'nan', 'baseline', 'rearm', 'skew', 'late_land'])
def test_incomplete_or_unaligned_records_have_no_verdict(failure):
    data = sample()
    status = data['vehicle_status']
    pos = data['vehicle_local_position']
    land = data['vehicle_land_detected']['landed']
    if failure == 'airborne':
        land[:] = [1]*len(land)
    elif failure == 'landed':
        land[300:] = [0]*len(land[300:])
    elif failure == 'late_land':
        land[300:355] = [0]*55
    elif failure == 'disarm':
        status['arming_state'][350:] = [2]*len(land[350:])
    elif failure == 'land_mode':
        status['nav_state'][:] = [4]*len(land)
    elif failure == 'reset':
        pos['z_reset_counter'][205] += 1
    elif failure == 'gap':
        for values in pos.values():
            del values[210:245]
    elif failure == 'clock':
        status['timestamp'][220] -= 100_000
    elif failure == 'invalid':
        pos['z_valid'][201] = 0
    elif failure == 'nan':
        pos['z'][260] = float('nan')
    elif failure == 'baseline':
        for values in pos.values():
            del values[:96]
    elif failure == 'rearm':
        status['arming_state'][-1] = 2
    elif failure == 'skew':
        for values in data['vehicle_local_position_groundtruth'].values():
            del values[251]
    with pytest.raises(ValueError):
        review.analyze(data)


@pytest.mark.parametrize('hw,corrupt,dropouts', [('other', False, []), ('PX4_SITL', True, []),
                                                 ('PX4_SITL', False, [object()])])
def test_requires_sitl_and_intact_log(hw, corrupt, dropouts):
    log = SimpleNamespace(msg_info_dict={'ver_hw': hw}, file_corruption=corrupt, dropouts=dropouts)
    with pytest.raises(ValueError):
        review.read_log(log)


def test_invalid_log_does_not_hide_a_second_valid_input(tmp_path, capsys, monkeypatch):
    def load_log(path):
        if path.name == 'empty.ulg':
            raise ValueError('빈 로그')
        return review.read_log(sitl_log(sample()))
    monkeypatch.setattr(review, 'load_log', load_log)
    assert review.main([str(tmp_path/'empty.ulg'), str(tmp_path/'valid.ulg')]) == 2
    text = capsys.readouterr().out
    assert '판정 불가' in text and '시동 해제 3.00초' in text
