#!/usr/bin/env python3
"""Comprehensive flight data plotter for STL balloon SITL missions.

Auto-finds the latest /tmp/px4_balloon_* directory, extracts telemetry,
and generates multi-panel analysis plots saved to ground/plots/.

Usage:
  python3 tools/plot_flight_data.py                    # latest run
  python3 tools/plot_flight_data.py --mission /path/to/mission  # specific run
"""
import argparse
import json
import math
from glob import glob
from pathlib import Path

import numpy as np


def load_mission(mission_dir):
    mission_dir = Path(mission_dir)
    plan = json.loads((mission_dir / 'plan.json').read_text())
    rows = []
    with (mission_dir / 'telemetry.jsonl').open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    events = json.loads((mission_dir / 'events.json').read_text()) if (mission_dir / 'events.json').exists() else []
    report_path = mission_dir / 'report.json'
    report = None
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if not isinstance(report, dict):
            raise ValueError('report.json 형식 오류')
    return plan, rows, events, report


def report_fields(report):
    """보고된 중단과 착륙 위치를 별도로 보존한다. 미보고 값은 null로 둔다."""
    data = report or {}
    fields = dict(report_present=report is not None, report_phase=data.get('phase'),
                  report_outcome=data.get('outcome'), report_reason=data.get('reason'))
    for key in ('return_home_reached', 'return_landed_at_home'):
        value = data.get(key)
        fields[key] = value if type(value) is bool else None
    return fields


def _distance(row, key):
    value = row.get(key)
    if value is None:
        return np.nan
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{key} 거리 오류')
    return value


def extract_arrays(rows):
    t, pos, vel, des_pos, des_vel, des_acc, err, phase = [], [], [], [], [], [], [], []
    heading_t, attitude_indices, quaternions = [], [], []
    cross_track, desired_t, masks = [], [], []
    for r in rows:
        stamp = r.get('own_stamp', r.get('stamp'))
        if stamp is None:
            continue
        t.append(float(stamp))
        # Attitude is sampled in the controller packet, velocity in odometry.
        heading_t.append(r.get('controller_stamp', stamp))
        desired_t.append(r.get('return_setpoint_stamp', r.get('stamp', stamp)))
        mask = r.get('return_setpoint_type_mask')
        if mask is not None and (type(mask) is not int or not 0 <= mask <= 65535):
            raise ValueError('return_setpoint_type_mask 형식 오류')
        masks.append(mask or 0)
        p = r.get('position', [np.nan]*3)
        v = r.get('velocity')
        dp = r.get('desired_position', [np.nan]*3)
        dv = r.get('desired_velocity')
        da = r.get('desired_acceleration', [np.nan]*3)
        pos.append(p)
        vel.append(v if v is not None and len(v) else [np.nan]*3)
        des_pos.append(dp if dp else [np.nan]*3)
        des_vel.append(dv if dv is not None and len(dv) else [np.nan]*3)
        des_acc.append(da if da else [np.nan]*3)
        err.append(_distance(r, 'tracking_error_m'))
        cross_track.append(_distance(r, 'path_cross_track_error_m'))
        phase.append(r.get('phase', ''))
        q = r.get('attitude_quaternion_world')
        if q and len(q) == 4:
            attitude_indices.append(len(t)-1)
            quaternions.append(q)
    heading = np.full(len(t), np.nan)
    if quaternions:
        from scipy.spatial.transform import Rotation
        heading[attitude_indices] = Rotation.from_quat(quaternions).as_euler('xyz', degrees=True)[:, 2]
    vel = np.asarray(vel, dtype=float).reshape(len(t), 3)
    des_pos, des_vel, des_acc = (np.asarray(v, dtype=float).reshape(len(t), 3)
                                 for v in (des_pos, des_vel, des_acc))
    # mavros_msgs/PositionTarget.msg 2.16.0의 위치·속도·가속도 무시 비트.
    # 원본은 그대로 두고 명령이 없는 축을 그래프와 속력 계산에서 제외한다.
    ignored = np.asarray(masks, dtype=np.uint16)[:, None] & (1 << np.arange(9, dtype=np.uint16))
    for i, values in enumerate((des_pos, des_vel, des_acc)):
        values[ignored[:, 3*i:3*i+3] != 0] = np.nan
    horizontal = np.hypot(vel[:, 0], vel[:, 1])
    moving = np.isfinite(horizontal) & (horizontal > 0.5)
    velocity_heading = np.full(len(t), np.nan)
    velocity_heading[moving] = np.degrees(np.arctan2(vel[moving, 1], vel[moving, 0]))
    return dict(
        t=np.array(t), pos=np.array(pos), vel=vel,
        desired_t=np.asarray(desired_t, dtype=float), des_pos=des_pos, des_vel=des_vel, des_acc=des_acc,
        err=np.array(err), cross_track=np.asarray(cross_track, dtype=float), phase=np.array(phase),
        speed=np.linalg.norm(vel, axis=1), des_speed=np.linalg.norm(des_vel, axis=1),
        heading=heading, heading_t=np.asarray(heading_t, dtype=float),
        velocity_heading=velocity_heading)


def plot_series(times, values, *, angular=False, max_gap_s=1.):
    """원시 행을 보존하며 시각 역행·측정 공백·각도 표시 경계에서 선을 끊는다."""
    dt = np.diff(times)
    gap = (dt < 0.) | (dt > max_gap_s + 1e-9)
    if angular:
        gap |= np.abs(np.diff(values)) > 180.
    breaks = np.flatnonzero(gap) + 1
    if not breaks.size:
        return times, values
    return np.insert(times, breaks, np.nan), np.insert(values, breaks, np.nan, axis=0)


def find_latest_mission():
    dirs = sorted(glob('/tmp/px4_balloon_*/mission'), key=lambda d: Path(d).stat().st_mtime, reverse=True)
    if not dirs:
        raise FileNotFoundError('No /tmp/px4_balloon_*/mission found. Run SITL first.')
    return Path(dirs[0])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mission', type=Path, help='mission directory (default: latest)')
    parser.add_argument('--output', type=Path, help='output directory (default: ground/plots/)')
    args = parser.parse_args(argv)

    mission_dir = args.mission or find_latest_mission()
    plan, rows, _, report = load_mission(mission_dir)
    d = extract_arrays(rows)
    if not d['t'].size:
        parser.error('시각이 있는 비행 표본이 없습니다.')

    output_dir = args.output or Path(__file__).resolve().parent.parent / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    style = {'font.family': 'DejaVu Sans', 'font.size': 9,
             'axes.unicode_minus': False, 'axes.spines.top': False,
             'axes.spines.right': False, 'savefig.facecolor': 'white'}

    t0 = d['t'][0]
    t = d['t'] - t0
    desired_t = d['desired_t'] - t0

    plan_samples = plan.get('samples', [])
    plan_pos = np.array([s['position'] for s in plan_samples])

    home = np.array(plan['home'])
    goal = np.array(plan['goal'])
    target = np.array(plan.get('target_world', goal))

    # STL 임무의 위치·제어 상태 유효시간을 각 측정 시계에 적용한다.
    def measured(values, *, angular=False):
        return plot_series(t, values, angular=angular, max_gap_s=.2)

    position_t, position = measured(d['pos'])
    with plt.rc_context(style):
        fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)

        # 1) 3D trajectory
        ax = fig.add_subplot(3, 2, 1, projection='3d')
        axes[0, 0].set_visible(False)
        if plan_pos.size:
            ax.plot(*plan_pos.T, 'k--', lw=1, alpha=0.5, label='Planned')
        ax.plot(*position.T, 'b-', lw=1.5, label='Actual')
        ax.scatter(*home, c='green', s=60, marker='o', label='Home', depthshade=False)
        ax.scatter(*target, c='red', s=80, marker='*', label='Target', depthshade=False)
        ax.scatter(*goal, c='purple', s=60, marker='s', label='Goal', depthshade=False)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
        ax.set_title('3D Trajectory')
        ax.legend(fontsize=7, loc='upper left')

        # 2) XYZ position vs time
        ax2 = axes[0, 1]
        labels_xyz = ['X','Y','Z']
        colors_xyz = ['#e41a1c','#377eb8','#4daf4a']
        for i, (lab, col) in enumerate(zip(labels_xyz, colors_xyz)):
            ax2.plot(position_t, position[:,i], color=col, lw=1.2, label=f'{lab} actual')
            if d['des_pos'].shape == d['pos'].shape:
                ax2.plot(*plot_series(desired_t, d['des_pos'][:,i]), color=col, lw=0.8, ls='--', alpha=0.6)
        ax2.set_xlabel('Time (s)'); ax2.set_ylabel('Position (m)')
        ax2.set_title('Position vs Time (solid=actual, dashed=desired)')
        ax2.legend(fontsize=7); ax2.grid(True, alpha=0.3)

        # 3) Speed profile
        ax3 = axes[1, 0]
        ax3.plot(*measured(d['speed']), 'b-', lw=1.3, label='Actual speed')
        ax3.plot(*plot_series(desired_t, d['des_speed']), 'r--', lw=1, alpha=0.7, label='Desired speed')
        command_speed = plan.get('command_limits', {}).get('speed_m_s')
        if command_speed:
            ax3.axhline(command_speed, color='gray', ls=':', lw=0.8, label=f'Command limit {command_speed:.1f} m/s')
        elif plan.get('limits', {}).get('max_speed_m_s'):
            ax3.axhline(plan['limits']['max_speed_m_s'], color='gray', ls=':', lw=0.8, label='Plan limit')
        ax3.set_xlabel('Time (s)'); ax3.set_ylabel('Speed (m/s)')
        ax3.set_title('Speed Profile')
        ax3.legend(fontsize=7); ax3.grid(True, alpha=0.3)

        # 4) Tracking error
        ax4 = axes[1, 1]
        for key, label, style in [('err', 'Time-matched reference', 'b-'),
                                  ('cross_track', 'Projected path', 'g--')]:
            if np.isfinite(d[key]).any():
                ax4.plot(*measured(d[key]), style, lw=1.2,
                         label=f'{label} (max {np.nanmax(d[key]):.2f} m)')
        ax4.set_title('Tracking error' if ax4.lines else 'Tracking error (no data)')
        if ax4.lines:
            ax4.legend(fontsize=7)
        ax4.set_xlabel('Time (s)'); ax4.set_ylabel('Error (m)')
        ax4.set_ylim(bottom=0); ax4.grid(True, alpha=0.3)

        # 5) Heading vs time
        ax5 = axes[2, 0]
        has_yaw = (np.isfinite(d['heading_t']) & np.isfinite(d['heading'])).any()
        has_course = np.isfinite(d['velocity_heading']).any()
        if has_yaw:
            ax5.plot(*plot_series(d['heading_t'] - t0, d['heading'], angular=True, max_gap_s=.3), 'b-', lw=1.2, label='Yaw')
        if has_course:
            ax5.plot(*measured(d['velocity_heading'], angular=True), 'r--', lw=0.8, alpha=0.6, label='Velocity heading')
        if has_yaw or has_course:
            ax5.set_title('Heading')
            ax5.legend(fontsize=7)
        else:
            ax5.set_title('Heading (no data)')
        ax5.set_xlabel('Time (s)'); ax5.set_ylabel('Angle (deg)')
        ax5.grid(True, alpha=0.3)

        # 6) Velocity components
        ax6 = axes[2, 1]
        for i, (lab, col) in enumerate(zip(['Vx','Vy','Vz'], colors_xyz)):
            ax6.plot(*measured(d['vel'][:,i]), color=col, lw=1.2, label=lab)
        ax6.set_xlabel('Time (s)'); ax6.set_ylabel('Velocity (m/s)')
        ax6.set_title('Velocity Components')
        ax6.legend(fontsize=7); ax6.grid(True, alpha=0.3)

        # Phase annotations on all time-axis plots
        phases_seen = set()
        for i in range(len(d['phase'])):
            if d['phase'][i] and d['phase'][i] not in phases_seen:
                phases_seen.add(d['phase'][i])
                for ax_t in [ax2, ax3, ax4, ax5, ax6]:
                    ax_t.axvline(t[i], color='gray', ls=':', lw=0.5, alpha=0.5)

        duration = plan.get('duration_s', 0)
        motion = plan.get('motion_validation', {})
        peaks = motion.get('sampled_peaks', {})
        title = (f'Plan — {plan.get("path_kind","?")} | '
                 f'Distance {plan.get("sampled_length_m",0):.1f}m | '
                 f'Duration {duration:.1f}s | '
                 f'Peak Speed {peaks.get("speed_m_s",0):.1f}m/s | '
                 f'Peak Accel {peaks.get("acceleration_m_s2",0):.1f}m/s²')
        fig.suptitle(title, fontsize=12)

        stem = output_dir / f'flight_{mission_dir.parent.name}'
        for ext in ('.png', '.svg'):
            fig.savefig(str(stem) + ext, dpi=150)
        plt.close(fig)

    print(f'Saved: {stem}.png, {stem}.svg')

    summary = dict(
        mission=str(mission_dir),
        path_kind=plan.get('path_kind'),
        duration_s=plan.get('duration_s'),
        sampled_length_m=plan.get('sampled_length_m'),
        motion_validation=motion,
        tracking_error_max_m=float(np.nanmax(d['err'])) if np.isfinite(d['err']).any() else None,
        tracking_error_mean_m=float(np.nanmean(d['err'][np.isfinite(d['err'])])) if np.isfinite(d['err']).any() else None,
        tracking_error_samples=int(np.isfinite(d['err']).sum()),
        path_cross_track_error_max_m=float(np.nanmax(d['cross_track'])) if np.isfinite(d['cross_track']).any() else None,
        path_cross_track_error_samples=int(np.isfinite(d['cross_track']).sum()),
        max_speed_actual_m_s=float(np.nanmax(d['speed'])) if np.isfinite(d['speed']).any() else None,
        phases=list(dict.fromkeys(d['phase'])),
        **report_fields(report),
    )
    summary_path = str(stem) + '_summary.json'
    Path(summary_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'Summary: {summary_path}')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
